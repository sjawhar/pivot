from __future__ import annotations

import contextlib
import contextvars
import inspect
import itertools
import logging
import logging.handlers
import sys
import threading
import types
from typing import TYPE_CHECKING, Any, TextIO, TypedDict, cast

from pivot import display
from pivot.cli import _terminal_values

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable


# The collectors of the collecting calls that run in this context, outermost first: one handler's
# call can log to another handler whose call logs back to the first.
_active_collectors: contextvars.ContextVar[tuple[_StreamCollector, ...]] = contextvars.ContextVar(
    "active_collectors", default=()
)
_descriptor_lock = threading.RLock()
_IMMUTABLE_TYPE = 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE
# The collecting and own-handle calls in progress: their sequence numbers, by id of their
# handler. Such a call holds no lock that the TUI's takeover could wait on, so takeover waits on
# these numbers instead. The count's lock is never held across a counted call; it is an RLock
# only so that a log run while a thread holds it (a count update, or takeover's first phase)
# cannot deadlock that thread.
_calls_changed = threading.Condition(threading.RLock())
_call_numbers = itertools.count()
_calls_in_progress = dict[int, set[int]]()
# Marks printed the key that its console deferral's filter passed in a handle_record call that
# has written its record.
type WriteListener = Callable[[tuple[object, ...]], None]
# The listeners for each handler's writes, by the handler's id, so that finding them reads no
# attribute of the handler. A tuple is replaced whole under the lock and read without it.
_listeners_changed = threading.Lock()
_write_listeners = dict[int, tuple[WriteListener, ...]]()


class _WriteCall(TypedDict):
    """One handle_record call of a handler that has write listeners."""

    handler: logging.Handler
    passed: dict[WriteListener, tuple[object, ...]]  # The key each listener's filter passed.
    filtering: bool  # Whether the call's filter chain still runs.
    failed: bool  # Whether the call's write failed.


# The handle_record call of a handler with write listeners that runs in this context. A call
# nested in it, as record code that logs through the same handler makes, has its own.
_write_call: contextvars.ContextVar[_WriteCall | None] = contextvars.ContextVar(
    "write_call", default=None
)


class _LockHolds(threading.local):
    """The ids of the handlers whose lock handle_record holds on this thread, innermost last."""

    ids: list[int]

    def __init__(self) -> None:
        self.ids = list[int]()


_lock_holds = _LockHolds()


def collection_for(handler: object) -> _StreamCollector | None:
    """The collector of this handler's collecting call in the current context, while it runs,
    for deciding whether a write is collected (left for the collector to escape).

    A context copied during the call can run on another thread. There the call counts only while
    handle_record has joined it (_joining); any other writer on that thread decides as on any
    other thread.
    """
    collector = _open_collector(handler)
    if collector is None or collector.thread == threading.get_ident():
        return collector
    return collector if collector.joined_here() else None


def _open_collector(handler: object) -> _StreamCollector | None:
    """The open collecting call of this handler that the current context holds, on any thread:
    the current thread's own call first, else one whose context this one copied."""
    ident = threading.get_ident()
    copied: _StreamCollector | None = None
    for collector in _active_collectors.get():
        # A context copied during a call still holds its collector after the call has ended.
        if collector.bound_handler is not handler or not collector.collects_here():
            continue
        if collector.thread == ident:
            return collector
        if copied is None:
            copied = collector
    return copied


def _context_collector(handler: object) -> _StreamCollector | None:
    """The collecting call of this handler that a write in the current context belongs to: the
    open one (_open_collector), else the latest one the context holds that has ended but whose
    stand-in has not yet gone back, whose final write that write must follow."""
    collector = _open_collector(handler)
    if collector is not None:
        return collector
    for ended in reversed(_active_collectors.get()):
        if ended.bound_handler is handler and ended.stands_in:
            return ended
    return None


@contextlib.contextmanager
def _joining(handler: logging.Handler, record: logging.LogRecord) -> Generator[None]:
    """For one handle_record call, join the still-open collecting call of another thread that the
    current context holds: its writes count as part of that call (collection_for), and it keeps
    the call's stand-in in place until it leaves, so that a write it left for the collector
    reaches it. Leaving puts this thread's joins back as they were, after an interrupt too."""
    collector = _open_collector(handler)
    if collector is None or collector.thread == threading.get_ident():
        yield
        return
    depth = collector.depth_here()
    try:
        swap = None
        if collector.join():
            swap = _stream_swap(cast("logging.StreamHandler[TextIO]", handler), collector)
        with swap if swap is not None else contextlib.nullcontext():
            yield
    finally:
        collector.leave(depth, record)


def listen_for_writes(handler: logging.Handler, listener: WriteListener) -> None:
    """Have ``listener`` mark printed what handle_record writes on ``handler``."""
    key = id(handler)
    with _listeners_changed:
        _write_listeners[key] = (*_write_listeners.get(key, ()), listener)


def stop_listening_for_writes(handler: logging.Handler, listener: WriteListener) -> None:
    """Stop ``listener`` marking printed what handle_record writes on ``handler``."""
    key = id(handler)
    with _listeners_changed:
        remaining = tuple(other for other in _write_listeners.get(key, ()) if other != listener)
        if remaining:
            _write_listeners[key] = remaining
        else:
            _write_listeners.pop(key, None)


def note_passed(listener: WriteListener, key: tuple[object, ...]) -> None:
    """Note that the filter of ``listener``'s console deferral passed a warning under ``key`` in
    the handle_record call whose filter chain runs in this context; outside one, do nothing."""
    call = _write_call.get()
    if call is not None and call["filtering"]:
        call["passed"][listener] = key


def _open_write_call(handler: logging.Handler) -> _WriteCall | None:
    """The handle_record call open for ``handler`` in this context whose write runs now."""
    call = _write_call.get()
    # A write while the call's filters run is another record's, logged from a filter.
    if call is not None and call["handler"] is handler and not call["filtering"]:
        return call
    return None


def note_write_failed(handler: logging.Handler) -> None:
    """Note that the write of the handle_record call open for ``handler`` in this context failed,
    so that its warning is not marked printed. Pivot notes it where it writes."""
    call = _open_write_call(handler)
    if call is not None:
        call["failed"] = True


def _mark_written(call: _WriteCall, listeners: tuple[WriteListener, ...]) -> None:
    """Have each listener mark printed the key its filter noted in ``call``, unless the call's
    write failed. Where this context's text is still held, in a collecting call's collection or
    queued behind its final write, the collector runs the mark once that text is written
    (_StreamCollector.mark_after_write); otherwise the mark runs now."""
    if call["failed"]:
        return
    collector = _context_collector(call["handler"])
    for listener in listeners:
        if (key := call["passed"].get(listener)) is None:
            continue
        if collector is None or not collector.mark_after_write(call, listener, key):
            listener(key)


@contextlib.contextmanager
def hidden_write_call() -> Generator[None]:
    """Hide the handle_record call open in this context, so that a nested call's notes and failed
    writes stay out of that outer call's slot. _HoldWhileTuiRuns.handle_with hides it around the
    handle it wraps, and _dispatch_handle around a route's call."""
    token = _write_call.set(None)
    try:
        yield
    finally:
        _write_call.reset(token)


def process_stream(handler: logging.Handler) -> TextIO | None:
    """The handler's process stream, using the original stream during a collecting call.

    A collector in place of the stream, another overlapping call's or one the handler kept,
    stands for the stream it is bound to, so a call that starts meanwhile, and a native emit on
    another thread, decide on the real stream.
    """
    if not isinstance(handler, logging.StreamHandler):
        return None
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    active = collection_for(stream_handler)
    stream = _stood_for(active.bound_stream if active is not None else stream_handler.stream)
    for process in (sys.stderr, sys.stdout, sys.__stderr__, sys.__stdout__):
        if stream is process:
            return process
    return None


def _stood_for(stream: object) -> object:
    """The stream that a collector in its place stands for, else ``stream`` itself."""
    # An object parameter: typeshed's TextIO for a handler's stream has no room for a collector.
    return stream.bound_stream if type(stream) is _StreamCollector else stream


@contextlib.contextmanager
def counted_call(handler: logging.Handler) -> Generator[None]:
    """Count one call of the handler, under the next sequence number, until it returns or raises."""
    key = id(handler)
    with _calls_changed:
        number = next(_call_numbers)
        numbers = _calls_in_progress.get(key)
        if numbers is None:
            numbers = _calls_in_progress[key] = set[int]()
        numbers.add(number)
    try:
        yield
    finally:
        with _calls_changed:
            numbers.remove(number)
            if not numbers:
                del _calls_in_progress[key]
            _calls_changed.notify_all()


def start_after(action: Callable[[], object]) -> int:
    """Run ``action`` under the count's lock and return the cutoff it makes: every counted call
    that started before it has a lower number, and every later one a higher number."""
    with _calls_changed:
        action()
        return next(_call_numbers)


def _calls_before(handlers: Collection[logging.Handler], cutoff: int) -> bool:
    """Whether one of the handlers has a counted call numbered below ``cutoff``; the caller holds
    the count's lock."""
    return any(
        number < cutoff
        for handler in handlers
        for number in _calls_in_progress.get(id(handler), ())
    )


def wait_for_calls_before(handlers: Collection[logging.Handler], cutoff: int) -> None:
    """Wait, holding no other lock, until none of the handlers has a counted call numbered below
    ``cutoff``; calls that start later are not waited for."""
    with _calls_changed:
        while _calls_before(handlers, cutoff):
            _calls_changed.wait()


type _Mark = tuple[WriteListener, tuple[object, ...]]
# A write waiting behind a call's final write: the handle_record call that queued it, if one is
# open for the handler, the text, the marks to run once that text is written, and whether they
# are the marks of writers who joined the call, which a failed final write drops too, since part
# of those writers' text was in it.
type _Queued = tuple[_WriteCall | None, str, list[_Mark], bool]


def _collected_text(parts: list[str]) -> str:
    """A collection's text as it is written: escaped whole once, with one final LF kept raw."""
    text = "".join(parts)
    body = text.removesuffix("\n")
    return display.escape_control(body) + text[len(body) :]


class _StreamCollector:
    """Collect into a call of this handler on this stream, otherwise write to the bound stream.

    A write from a context copied during the call is collected on any thread while the call
    runs, and so is one from a handle_record call that joined it, until that call leaves. After
    that, such a write goes to the bound stream unchanged, once the call's final write is done. A
    collector saved by an emit remains usable after that call. Every other attribute, including
    flush, belongs to the real stream.

    The locks, stated here once. Pivot takes no lock of the handler's for a collecting call;
    handle_record holds it, where logging does, around its joins and its emit.

    - ``_state`` guards ``in_call``, ``_joined``, the parts, the marks, the queue,
      ``_final_done`` and ``_final_failed``. It is held only for that bookkeeping, never across
      user code (a written ``str`` subclass's ``__len__`` runs before it is taken), and nothing
      waits under it; finish and leave take the parts out under it.
    - ``_order`` is held by finish from ending the call through its final write and the writes
      queued behind it, and by a write outside handle_record that finds the call ended, so that
      write follows them. It is reentrant because a stream's code that runs under it may write
      through this collector again on the same thread.
    - A thread that holds the handler's lock never waits for ``_order``: a handle_record write
      that finds the call ended is queued behind the final write while that is not done, and so
      are the parts that writers who joined the call collected after it ended.
    - Order: the handler's lock, then ``_state``; ``_order``, then ``_state``. The final write
      runs the stream's code under ``_order``, and that code may take the handler's lock.
    """

    # Until finish ends the call (after the call itself has returned or raised); read without
    # the lock as a hint, and checked again under _state.
    in_call: bool
    # Whether the call's stand-in context has not yet exited, so that a context holding the
    # ended call still writes through it. Set and read without a lock: it only turns False, and a
    # stale True only sends a write through _order.
    stands_in: bool
    thread: int  # The ident of the thread that runs the call.
    _handler: logging.Handler
    _stream: TextIO
    _state: threading.Lock
    _order: threading.RLock
    _joined: dict[int, int]  # Per other thread, how deep its handle_record calls have joined.
    _parts: list[str]
    _marks: list[_Mark]  # The marks handed over, to run once the text holding them is written.
    _queued: list[_Queued]  # Writes waiting behind the final write, oldest first.
    _final_done: bool  # Whether the final write and the writes queued behind it are done.
    _final_failed: bool  # Whether the final write failed; set before _final_done.

    def __init__(self, handler: logging.Handler, stream: TextIO) -> None:
        self.in_call = True
        self.stands_in = True
        self.thread = threading.get_ident()
        self._handler = handler
        self._stream = stream
        self._state = threading.Lock()
        self._order = threading.RLock()
        self._joined = dict[int, int]()
        self._parts = list[str]()
        self._marks = list[_Mark]()
        self._queued = list[_Queued]()
        self._final_done = False
        self._final_failed = False

    @property
    def bound_handler(self) -> logging.Handler:
        """The handler whose collecting calls this collector writes into."""
        return self._handler

    @property
    def bound_stream(self) -> TextIO:
        """The stream read at the start of the call, which this collector stands for."""
        return self._stream

    def joined_here(self) -> bool:
        """Whether handle_record on this thread, not the call's, has joined the call and not
        yet left it."""
        return threading.get_ident() in self._joined

    def collects_here(self) -> bool:
        """Whether a write on this thread goes into this call's collection: while the call runs,
        and after it while this thread's handle_record that joined it has not left."""
        return self.in_call or self.joined_here()

    def write(self, text: object) -> int:
        """Collect a write that belongs to the call; queue a handle_record write behind the final
        write of a call that has ended; write any other to the bound stream unchanged, after
        that final write."""
        call = _context_collector(self._handler)
        if call is None or call.bound_stream is not self._stream:
            return self._stream.write(cast("str", text))
        in_handle_record = id(self._handler) in _lock_holds.ids
        if call.collects_here() or in_handle_record:
            # Match a text stream's refusal inside emit, where the subclass can see it.
            if not isinstance(text, str):
                raise TypeError(f"write() argument must be str, not {type(text).__name__}")
            size = len(text)
            writer = _open_write_call(self._handler)
            with call._state:
                if call.collects_here():
                    call._parts.append(text)
                    return size
                if in_handle_record and not call._final_done:
                    call._queued.append((writer, text, list[_Mark](), False))
                    return size
            if in_handle_record:
                return self._stream.write(text)
        with call._order:
            return self._stream.write(cast("str", text))

    def writelines(self, lines: Iterable[object]) -> None:
        for text in lines:
            self.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def mark_after_write(
        self, writer: _WriteCall, listener: WriteListener, key: tuple[object, ...]
    ) -> bool:
        """Have ``listener`` mark ``key`` printed once the text that the handle_record call
        ``writer`` wrote here is written: with the call's collection, or behind the final write
        where it was queued. True when the collector takes the mark, or drops it because a
        queued write of ``writer`` failed; False when it is to run now, as the final write and
        the writes queued behind it are done."""
        with self._state:
            if writer["failed"]:
                return True
            if self.collects_here():
                self._marks.append((listener, key))
                return True
            if self._final_done:
                return False
            for queued_writer, _, marks, _ in reversed(self._queued):
                if queued_writer is writer:
                    marks.append((listener, key))
                    return True
            self._queued.append((writer, "", [(listener, key)], False))
            return True

    def depth_here(self) -> int:
        """How deep this thread's handle_record calls have joined the call."""
        return self._joined.get(threading.get_ident(), 0)

    def join(self) -> bool:
        """Count one more handle_record call of this thread, not the call's, as part of the call;
        False once the call has ended."""
        ident = threading.get_ident()
        with self._state:
            if not self.in_call:
                return False
            self._joined[ident] = self._joined.get(ident, 0) + 1
            return True

    def leave(self, depth: int, record: logging.LogRecord) -> None:
        """Put this thread's joins back to ``depth``, as they were before its handle_record call
        joined; do nothing if that call never joined. The last joined writer to leave an ended
        call takes what the joined writers collected and marked after the end: it queues it
        behind the final write while that is not done, and otherwise writes it, escaped, then
        runs its marks, with handleError given ``record`` if the write fails. A failed final
        write drops those marks, since part of the joined writers' text was in it."""
        ident = threading.get_ident()
        with self._state:
            if self._joined.get(ident, 0) == depth:
                return
            if depth:
                self._joined[ident] = depth
            else:
                del self._joined[ident]
            if self.in_call or self._joined or not (self._parts or self._marks):
                return
            text = _collected_text(self._parts)
            marks, self._parts, self._marks = self._marks, list[str](), list[_Mark]()
            if not self._final_done:
                self._queued.append((None, text, marks, True))
                return
        try:
            self._write_then_mark(text, marks, joined=True)
            if text:
                self._stream.flush()
        except RecursionError:
            raise
        except Exception:
            self._handler.handleError(record)

    def finish(self) -> None:
        """End the call and write what it collected, then flush.

        Under _order: end the call, taking out the parts and marks collected so far under
        _state; write the text, escaped once with one final LF raw, then run its marks; then write
        what was queued behind it, each queued write's marks once it is written, until the queue
        stays empty, after which later writes go to the stream at once. Writers still joined keep
        collecting, and the last to leave takes the rest (leave): nothing waits for them. A failed
        write leaves its marks unrun, and drops the marks that joined writers add after the end,
        and is raised once the queue is written; a failed flush after a successful write does not
        unrun them.
        """
        with self._order:
            with self._state:
                self.in_call = False
                text = _collected_text(self._parts)
                marks, self._parts, self._marks = self._marks, list[str](), list[_Mark]()
            try:
                try:
                    self._write_then_mark(text, marks)
                except Exception:
                    with self._state:
                        self._final_failed = True
                    # The collected emit of an open handle_record call must not mark its warning.
                    note_write_failed(self._handler)
                    raise
            finally:
                wrote_queued = self._write_queued()
        if text or wrote_queued:
            self._stream.flush()

    def _write_then_mark(
        self,
        text: str,
        marks: list[_Mark],
        writer: _WriteCall | None = None,
        *,
        joined: bool = False,
    ) -> None:
        """Write ``text``, if any, to the bound stream, then run ``marks``.

        A failed write raises and leaves them unrun, and notes ``writer``, the handle_record call
        that queued the text, failed. The marks are dropped too once ``writer`` has failed in an
        earlier queued write, and, for ``joined`` writers' marks, once the final write has.
        """
        try:
            if text:
                self._stream.write(text)
        except Exception:
            if writer is not None:
                with self._state:
                    writer["failed"] = True
            raise
        with self._state:
            if (writer is not None and writer["failed"]) or (joined and self._final_failed):
                return
        for listener, key in marks:
            listener(key)

    def _write_queued(self) -> bool:
        """Write the writes queued behind the final write, oldest first, until the queue stays
        empty, then let later writes go to the stream at once; return whether any text was
        written, and raise the first failure once the queue is written."""
        failure: Exception | None = None
        wrote = False
        while True:
            with self._state:
                queued, self._queued = self._queued, list[_Queued]()
                if not queued:
                    self._final_done = True
                    break
            for writer, text, marks, joined in queued:
                try:
                    self._write_then_mark(text, marks, writer, joined=joined)
                except Exception as error:
                    failure = error if failure is None else failure
                wrote = wrote or bool(text)
        if failure is not None:
            raise failure
        return wrote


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
        # While the wrapper is in place, a context that holds a call of the handler, open or
        # ended, writes through that call's collector, which orders it after the final write.
        call = _context_collector(instance)
        if call is not None:
            return call
        return self.original.__get__(instance, owner)

    def __set__(self, instance: object, value: object) -> None:
        if isinstance(value, _StreamCollector):
            value = value.bound_stream
        self.original.__set__(instance, value)

    def __delete__(self, instance: object) -> None:
        self.original.__delete__(instance)


_ABSENT = object()  # The value of a stream attribute that the handler does not have.


class _SwappedStream(TypedDict):
    """A handler's stream attribute while its overlapping collecting calls stand collectors in."""

    first: object  # What the first collector replaced, or _ABSENT.
    replaced: dict[_StreamCollector, object]  # What each collector that Pivot put in replaced.
    calls: int


# The handlers whose stream attribute a collector stands in for, by id; _descriptor_lock guards it.
_swapped_streams = dict[int, _SwappedStream]()


@contextlib.contextmanager
def _swap_stream_attribute(
    handler: logging.StreamHandler[TextIO], collector: _StreamCollector
) -> Generator[None]:
    """Stand a collector in for the stream attribute while any collecting call of the handler runs.

    Overlapping calls share one count. Every collector of the handler routes a write by the
    writing context, so whichever stands in serves each call's collection, and a write from no
    collecting call goes to the bound stream. When the last call ends, a collector that Pivot put
    in gives back what it replaced, any other collector gives back what the first collector
    replaced, and a stream the subclass set stays.
    """
    key = id(handler)
    fields = vars(handler)
    # Pivot takes no lock of the handler's here, as logging's route takes none before
    # Handler.handle: the install and the restore are bookkeeping under _descriptor_lock, which
    # runs no user code but a dict subclass's item methods, where the handler's __dict__ is one.
    # Without the handler's lock, a setStream on another thread that lands between the read that
    # decided the call and the install, or during the restore, can be undone by the install or the
    # restore. That is outside R1, in Decision 6's case for a stream another thread replaces during
    # the call (dispatch://BET-2498/comment/a145c649-dcb1-4337-9e27-89e078ef2f02). The call itself
    # runs with no lock.
    with _descriptor_lock:
        current = fields.get("stream", _ABSENT)
        swapped = _swapped_streams.get(key)
        if swapped is None:
            swapped = _SwappedStream(
                first=current, replaced=dict[_StreamCollector, object](), calls=0
            )
            _swapped_streams[key] = swapped
        # The first call puts its collector in, and so does one that finds the subclass's stream.
        if swapped["calls"] == 0 or type(current) is not _StreamCollector:
            swapped["replaced"][collector] = current
            fields["stream"] = collector
        swapped["calls"] += 1
    try:
        yield
    finally:
        with _descriptor_lock:
            swapped["calls"] -= 1
            if swapped["calls"] == 0:
                del _swapped_streams[key]
                standing = fields.get("stream", _ABSENT)
                if type(standing) is _StreamCollector:
                    restore = swapped["replaced"].get(standing, swapped["first"])
                    if restore is _ABSENT:
                        del fields["stream"]
                    else:
                        fields["stream"] = restore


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


def _is_native_handle(function: object) -> bool:
    """Whether the function is Handler.handle as logging defines it, or Pivot's hook."""
    if function is handle_record:
        return True
    return type(function) is types.FunctionType and _terminal_values.is_logging_function(
        function, "Handler.handle"
    )


def is_own_handle(handler: logging.Handler, handle: object) -> bool:
    """Whether ``handle``, as the handler's instance handle, runs a handle of its own.

    A method bound to the handler counts as that method's function, as when the TUI's console
    deferral saves the handle and puts it back: Handler.handle as logging defines it, and Pivot's
    hook, installed or not, are not its own. Any other object, an unrelated partial included, is.
    """
    # Exact types, here and in _is_native_handle: isinstance, inspect.ismethod and
    # inspect.isfunction follow a forwarded __class__, and neither type can be subclassed, so
    # the check reads no user attribute
    # (uv run pytest packages/pivot/tests/cli/test_cli_log_handles.py).
    if not (type(handle) is types.MethodType and handle.__self__ is handler):
        return True
    return not _is_native_handle(handle.__func__)


def _runs_own_handle(handler: logging.Handler) -> bool:
    """Whether a route's call of the handler's handle runs a handle of its own.

    A class's handle is its own unless it is logging's Handler.handle or Pivot's hook; an
    instance handle is classified by ``is_own_handle``. Only the TUI's console deferral's wrapper
    is read through, to the handle that it saved, so the wrapper alone is not an own handle.
    """
    fields = vars(handler)
    if "handle" not in fields:
        return not _is_native_handle(type(handler).handle)
    # Only _run_common makes the wrapper. Importing it here would make an import cycle and load
    # the engine at startup, so it is read from sys.modules.
    beneath: Callable[[logging.Handler, object], object] | None = getattr(
        sys.modules.get("pivot.cli._run_common"), "beneath_deferral", None
    )
    handle: object = fields["handle"] if beneath is None else beneath(handler, fields["handle"])
    return is_own_handle(handler, handle)


def _emit_collected(
    handler: logging.StreamHandler[TextIO],
    record: logging.LogRecord,
    collector: _StreamCollector,
    swap: contextlib.AbstractContextManager[None],
    call: Callable[[logging.LogRecord], object],
) -> None:
    """Run emit or an own handle with collection, then apply the deferred-sink error rules.

    The call runs with ``swap``'s stand-in in place. Once it has returned or raised, finish ends
    it and writes what it collected (the locks are stated on _StreamCollector), and the stand-in
    goes back after that, so a write that still reaches it follows the final write. A failed
    final write or flush goes to handleError; RecursionError propagates. When the call already
    raised, preserve that error and suppress any Exception from handleError instead. A failed
    restore then propagates, with the call's own error as its context.
    """
    call_error: BaseException | None = None
    try:
        with swap:
            token = _active_collectors.set((*_active_collectors.get(), collector))
            try:
                call(record)
            except BaseException as error:
                call_error = error
                raise
            finally:
                _active_collectors.reset(token)
                try:
                    collector.finish()
                except RecursionError:
                    raise
                except Exception:
                    if call_error is not None:
                        with contextlib.suppress(Exception):
                            handler.handleError(record)
                    else:
                        handler.handleError(record)
    finally:
        collector.stands_in = False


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
    StreamHandler is read further. Pivot takes no lock of the handler's here, as logging's route
    takes none before Handler.handle: the read of the stream that decides the call, through a
    stream property where it has one, and its isatty run unlocked; a nonterminal's call then
    runs unchanged, and a terminal's stand-in is put in place under Pivot's own bookkeeping
    lock. The call itself then runs as its route runs it: an emit under the lock that
    handle_record holds, a whole handle with none, so calls of one handler can overlap, each
    with its own collection. Once the call has returned or raised, its end makes the final write
    and puts the stand-in back (_emit_collected). The call is counted for the TUI's takeover to
    wait on. A call that two immutable classes decline runs unchanged. A call in a context whose
    open collecting call of the handler counts it (collection_for: the call's own thread, or
    handle_record that joined it) runs inside that call, with no set-up of its own; any other
    call, a route call on another thread in a copied context included, opens its own, so a
    write it makes after the open call has ended is still collected.
    """
    if (
        not issubclass(type(handler), logging.StreamHandler)
        or collection_for(handler) is not None
        or not (_runs_own_emit(handler) or (whole_handle and _runs_own_handle(handler)))
    ):
        call(record)
        return
    stream_handler = cast("logging.StreamHandler[TextIO]", handler)
    stream = process_stream(stream_handler)
    if stream is not None and _terminal_values.is_terminal(stream):
        collector = _StreamCollector(stream_handler, stream)
        swap = _stream_swap(stream_handler, collector)
        if swap is not None:
            with counted_call(stream_handler):
                _emit_collected(stream_handler, record, collector, swap, call)
            return
    call(record)


def collect_handle(
    handler: logging.Handler,
    record: logging.LogRecord,
    handle: Callable[[logging.LogRecord], object],
) -> None:
    """Call an own handle of the handler with collection, as a route's call of its handle would."""
    _collect_call(handler, record, handle, whole_handle=True)


def _dispatch_handle(handler: logging.Handler, record: logging.LogRecord) -> None:
    """Collect the entire own handle; the base handle hook collects just its accepted emit.

    Logging takes any object with level and handle, one with slots or a Mock included, and a Mock
    with a StreamHandler spec passes isinstance; only a handler whose own type is a StreamHandler
    has its handle read, and every other one is just given its record. A handle_record call open
    in this context is hidden, so that a failed final write of this route call's own collecting
    call cannot mark that outer call failed.
    """
    hidden = hidden_write_call() if _write_call.get() is not None else contextlib.nullcontext()
    with hidden:
        if issubclass(type(handler), logging.StreamHandler) and (
            "handle" in vars(handler) or type(handler).handle is not vars(logging.Handler)["handle"]
        ):
            _collect_call(handler, record, handler.handle, whole_handle=True)
        else:
            handler.handle(record)


def handle_record(self: logging.Handler, record: logging.LogRecord) -> bool | logging.LogRecord:
    """Handler.handle: filter and emit under its lock, collecting an own emit on a terminal.

    This hook is where the TUI's console deferral marks a warning printed. For a handler with
    write listeners, the call opens a slot in which the deferral's filter notes the key that it
    passed; once emit has returned, and its write did not fail, each listener marks its own
    noted key printed, now or once a collector has written the text it holds
    (``_mark_written``). The key is the one the filter compared, however the record changes
    after it; an own emit that returns without writing is taken as written. Without Pivot's
    logging hooks, nothing is marked printed. In a context copied during another thread's
    collecting call of the handler, it joins that call while it emits (_joining).
    """
    listeners = _write_listeners.get(id(self), ())
    call: _WriteCall | None = None
    token: contextvars.Token[_WriteCall | None] | None = None
    if listeners:
        call = _WriteCall(
            handler=self,
            passed=dict[WriteListener, tuple[object, ...]](),
            filtering=True,
            failed=False,
        )
        token = _write_call.set(call)
    try:
        accepted = self.filter(record)
        if call is not None:
            call["filtering"] = False
        if isinstance(accepted, logging.LogRecord):
            record = accepted
        if accepted:
            self.acquire()
            try:
                # While this lock is held, a write that finds a collecting call ended queues
                # behind its final write instead of waiting for it (_StreamCollector).
                holds = _lock_holds.ids
                holds.append(id(self))
                try:
                    with _joining(self, record):
                        _collect_call(self, record, self.emit, whole_handle=False)
                        if call is not None:
                            _mark_written(call, listeners)
                finally:
                    holds.pop()
            finally:
                self.release()
        return accepted
    finally:
        if token is not None:
            _write_call.reset(token)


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
