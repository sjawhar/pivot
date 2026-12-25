from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import inspect
import itertools
import logging
import logging.handlers
import sys
import threading
import time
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
# The TUI deferral's wrappers of each handler's handle, by the handler's id: each wrapper, in the
# order its deferral attached, with the handle it saved. A tuple is replaced whole under the lock
# and read without it.
_wrappers_changed = threading.Lock()
_deferral_wrappers = dict[int, tuple[tuple[object, object], ...]]()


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


def collection_for(handler: object) -> _StreamCollector | None:
    """Find this context's collection; copied threads count only while handle_record has joined
    the call, leaving other threads to apply the normal escaping rule."""
    collector = _open_collector(handler)
    if collector is None or collector.thread == threading.get_ident():
        return collector
    return collector if threading.get_ident() in collector.joins else None


def _open_collector(handler: object) -> _StreamCollector | None:
    """Find this context's open call, preferring the current thread's own over a copied call."""
    ident = threading.get_ident()
    copied: _StreamCollector | None = None
    for collector in _active_collectors.get():
        # A context copied during a call still holds its collector after the call has ended.
        if collector.bound_handler is not handler or not (
            collector.in_call or ident in collector.joins
        ):
            continue
        if collector.thread == ident:
            return collector
        if copied is None:
            copied = collector
    return copied


def _context_collector(handler: object) -> _StreamCollector | None:
    """The collecting call of this handler that a write in the current context belongs to: the
    open one (_open_collector), else the latest one the context holds that has ended but whose
    writes are not all written, which that write must follow."""
    collector = _open_collector(handler)
    if collector is not None:
        return collector
    for ended in reversed(_active_collectors.get()):
        if ended.bound_handler is handler:
            with ended.writes.lock:  # Ending a call and queueing its final write are one step.
                if ended.in_call or not ended.writes.idle():
                    return ended
    return None


@contextlib.contextmanager
def _joining(handler: logging.Handler, record: logging.LogRecord) -> Generator[None]:
    """Join another thread's open call and retain its stand-in. Restore this thread's depth
    inline before calling leave, so interruption at that call cannot leak the join; leave is
    given the error that the joined call raised."""
    collector = _open_collector(handler)
    ident = threading.get_ident()
    if collector is None or collector.thread == ident:
        yield
        return
    joins = collector.joins
    depth = joins.get(ident, 0)
    joined = False
    call_error: BaseException | None = None
    with contextlib.ExitStack() as stand_in:
        try:
            try:
                joined = collector.join()
                if joined:
                    stand_in.enter_context(counted_call(collector.bound_handler))
                    if swap := _stream_swap(collector.bound_handler, collector):
                        stand_in.enter_context(swap)
                yield
            except BaseException as error:
                call_error = error
                raise
            finally:
                if depth:
                    joins[ident] = depth
                else:
                    joins.pop(ident, None)
                collector.leave(record, call_error)
        finally:  # After leave queued its late parts, so takeover also waits for their drain.
            if joined:
                collector.writes.keep_stand_in(stand_in, sys.exception())
            collector.writes.restore()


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


def register_deferral_wrapper(handler: logging.Handler, wrapper: object, saved: object) -> None:
    """Have ``is_own_handle`` read ``wrapper``, the TUI deferral's wrapper of ``handler``'s
    handle, as ``saved``, the handle that it wraps."""
    key = id(handler)
    with _wrappers_changed:
        _deferral_wrappers[key] = (*_deferral_wrappers.get(key, ()), (wrapper, saved))


def unregister_deferral_wrapper(handler: logging.Handler, wrapper: object) -> None:
    """Stop ``is_own_handle`` reading ``wrapper`` as the handle that it wraps."""
    key = id(handler)
    with _wrappers_changed:
        remaining = tuple(
            pair for pair in _deferral_wrappers.get(key, ()) if pair[0] is not wrapper
        )
        if remaining:
            _deferral_wrappers[key] = remaining
        else:
            _deferral_wrappers.pop(key, None)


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
    """Mark each listener's noted key printed once its text is written, unless writing failed."""
    collector = _context_collector(call["handler"])
    # Read after the collector: a queued write's failure is noted before its writes go idle.
    if call["failed"]:
        return
    for listener in listeners:
        if (key := call["passed"].get(listener)) is None:
            continue
        if collector is None or not collector.mark_after_write(call, listener, key):
            listener(key)


@contextlib.contextmanager
def hidden_write_call() -> Generator[None]:
    """Hide an outer handle_record slot so nested calls track their own notes and failures."""
    token = _write_call.set(None)
    try:
        yield
    finally:
        _write_call.reset(token)


def process_stream(handler: logging.Handler) -> TextIO | None:
    """The handler's process stream, resolving any stand-in collector to its bound stream."""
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
    """Whether a handler has a counted call numbered below ``cutoff``; the count's lock is held."""
    return any(
        number < cutoff
        for handler in handlers
        for number in _calls_in_progress.get(id(handler), ())
    )


def wait_for_calls_before(handlers: Collection[logging.Handler], cutoff: int) -> None:
    """Wait, holding no other lock, until no handler has a counted call below ``cutoff``."""
    with _calls_changed:
        while _calls_before(handlers, cutoff):
            _calls_changed.wait()


type _Mark = tuple[WriteListener, tuple[object, ...]]


class _Queued(TypedDict):
    """A write that follows the writes queued before it (_Writes)."""

    writer: _WriteCall | None  # A failed write marks it failed; its later marks are then dropped.
    text: str | None  # Escaped collected text, or None while it is prepared outside the lock.
    marks: tuple[_Mark, ...]  # Run once the text is written.
    collection: _StreamCollector | None  # Its collecting call: a failed write fails it, as writer.


def _collected_text(parts: list[str]) -> str:
    """A collection's text as it is written: escaped whole once, with one final LF kept raw."""
    text = "".join(parts)
    body = text.removesuffix("\n")
    return display.escape_control(body) + text[len(body) :]


def _report_failed_write(error: BaseException, *, pending: BaseException | None) -> None:
    """Report as Python 3.13's Handler.handleError does, escaping outside traceback text.

    As logging's report does, it checks that stderr is there and gives up only on an OSError from
    its writes. While an interrupt is pending, it gives up on any Exception from the whole
    report, that check included, so a diagnostic cannot replace that interrupt.
    """
    # By the actual type, as an except clause tells an interrupt, not a forwarded __class__.
    interrupted = pending is not None and not issubclass(type(pending), Exception)
    try:
        if logging.raiseExceptions and sys.stderr:
            with contextlib.suppress(OSError):
                sys.stderr.write("--- Logging error ---\n")
                sys.stderr.write(
                    _terminal_values.shown_traceback(error, error.__traceback__) + "\n"
                )
    except Exception:
        if not interrupted:
            raise


_HANDED_OVER = 0  # An owner of writes that no thread is yet: thread idents are nonzero.


class _Writes:
    """Ordered writes shared by calls on the same handler and stream. One thread drains; others
    queue without waiting. Handling calls and direct writes are present until they return, so
    the owner hands off after a write to a present producer rather than draining its backlog."""

    lock: threading.RLock  # Guards the queue and the state of every call that shares it.
    stream: TextIO
    queued: collections.deque[_Queued]
    owner: int | None  # The ident of the thread that writes the queue, _HANDED_OVER, or None.
    present: dict[int, int]  # Per thread: calls that can take over before returning.
    producers: set[int]  # Threads that queued since drain last reached the last queued entry.
    restores: list[tuple[contextlib.ExitStack, BaseException | None]]

    def __init__(self, stream: TextIO) -> None:
        self.lock = threading.RLock()
        self.stream = stream
        self.queued = collections.deque[_Queued]()
        self.owner = None
        self.present = dict[int, int]()
        self.producers = set[int]()
        self.restores = list[tuple[contextlib.ExitStack, BaseException | None]]()

    def idle(self) -> bool:
        """Whether nothing is queued and no thread owns the writes; takes the lock."""
        with self.lock:
            return self.owner is None and not self.queued

    def queue(self, entry: _Queued, ident: int) -> bool:
        """Queue ``entry`` under the lock; True when ``ident`` takes the unowned writes to drain."""
        self.queued.append(entry)
        self.producers.add(ident)
        if self.owner is not None:
            return False
        self.owner = ident
        return True

    def arrive(self, *, direct: bool = False) -> bool:
        """Register a call until take_turn; direct writes reuse their thread's handling slot."""
        ident = threading.get_ident()
        with self.lock:
            if self.idle() or (direct and ident in self.present):
                return False
            self.present[ident] = self.present.get(ident, 0) + 1
            return True

    def keep_stand_in(self, stand_in: contextlib.ExitStack, error: BaseException | None) -> None:
        """Retain the stand-in and its originating error until queued writes finish."""
        with self.lock:
            if not self.idle():
                self.restores.append((stand_in.pop_all(), error))

    def drain(self, report: Callable[[BaseException], None] | None = None) -> bool:
        """Drain in order, handing over to present producers. Continue after errors, then raise
        the first error that is no Exception, an interrupt such as KeyboardInterrupt, or else the
        first Exception; failed entries leave their marks unrun. An Exception that an interrupt
        keeps from being raised, whether it came before or after that interrupt, is reported
        (_report_failed_write) instead of dropped. With ``report``, each Exception that a write
        raises goes to ``report`` inside its except block instead, and only an interrupt is
        raised. An interrupt between writes propagates in place of the Exception kept to be
        raised, which is reported first. Before it propagates, hand over to a present producer or
        resume draining; the resumed drain reports each failed write or flush. Reporting errors
        cannot replace a pending interrupt (_report_failed_write)."""
        failure: Exception | None = None  # The first Exception a write raised, if no interrupt.
        interrupt: BaseException | None = None  # The first write error that is no Exception.
        wrote = handing = False
        try:
            while True:
                with self.lock:
                    if not self.queued or (handing and self._producer_present()):
                        self.owner = _HANDED_OVER if self.queued else None
                        break
                    if self.queued[0]["text"] is None:
                        self.owner = _HANDED_OVER  # Its preparer takes over once it is ready.
                        break
                    entry = self.queued[0]  # Queued until its write starts (_write_then_mark).
                    if len(self.queued) == 1:
                        self.producers.clear()
                handing = True
                try:
                    wrote = self._write_then_mark(entry) or wrote
                except Exception as error:
                    if report is not None:
                        report(error)
                    elif interrupt is not None:
                        _report_failed_write(error, pending=interrupt)
                    elif failure is None:
                        failure = error
                except BaseException as error:
                    if interrupt is None:
                        interrupt = error
                        if failure is not None:
                            _report_failed_write(failure, pending=interrupt)
                            failure = None
        except BaseException:
            if failure is not None:  # What escapes this loop is raised in its place.
                _report_failed_write(failure, pending=sys.exception())
            raise
        finally:
            with self.lock:
                left = self.owner == threading.get_ident()  # Interrupted between two writes.
                if left and (not self.queued or self._producer_present()):
                    self.owner = _HANDED_OVER if self.queued else None
                    left = False
            if left:
                pending = sys.exception()
                try:
                    if self.drain(report=functools.partial(_report_failed_write, pending=pending)):
                        self.stream.flush()
                except Exception as error:
                    _report_failed_write(error, pending=pending)
        if interrupt is not None:
            raise interrupt
        if failure is not None:
            raise failure
        return wrote

    def _producer_present(self) -> bool:
        """Whether a present call is one of the producers; the lock is held."""
        return not self.present.keys().isdisjoint(self.producers)

    def restore(self) -> None:
        """Restore outside sink-error handlers, supplying each originating exception."""
        pending = list[tuple[contextlib.ExitStack, BaseException | None]]()
        with self.lock:
            if not self.idle():
                return
            pending, self.restores = self.restores, pending
        failure: BaseException | None = None
        for stack, error in pending:
            try:
                stack.__exit__(
                    type(error) if error is not None else None,
                    error,
                    error.__traceback__ if error is not None else None,
                )
            except BaseException as raised:
                failure = raised if failure is None else failure
        if failure is not None:
            raise failure

    def take_turn(
        self,
        handler: logging.Handler,
        record: logging.LogRecord | None,
        call_error: BaseException | None,
    ) -> None:
        """Leave a presence slot and drain if handed over; restore errors always propagate.

        A failed write goes to handleError with ``record``. ``call_error``, the error of the call
        that takes this turn, takes precedence over that report's error, as in _emit_collected.
        With no record, the failure is reported (_report_failed_write) while ``call_error`` is
        raised in its place, and otherwise propagates."""
        ident = threading.get_ident()
        with self.lock:
            depth = self.present[ident] - 1
            if depth:
                self.present[ident] = depth
            else:
                del self.present[ident]
            if self.owner not in (None, _HANDED_OVER) or not self.queued:
                return
            self.owner = ident
        try:
            if self.drain():
                self.stream.flush()
        except RecursionError:
            raise
        except Exception as error:
            if record is None and call_error is None:
                raise
            with contextlib.suppress(*(() if call_error is None else (Exception,))):
                if record is None:
                    _report_failed_write(error, pending=call_error)
                else:
                    handler.handleError(record)
        finally:
            self.restore()

    def _write_then_mark(self, entry: _Queued) -> bool:
        """Pop the head entry, write any text, then run its marks unless its writer or collection
        has failed; return whether text was written. A failed write raises and marks both failed."""
        writer, collection, text = entry["writer"], entry["collection"], entry["text"]
        assert text is not None  # drain leaves reserved entries to their preparer.
        started = False
        try:
            write = self.stream.write if text else None  # Before the pop: it can run stream code.
            with self.lock:
                self.queued.popleft()
            started = True  # No eval-breaker check from here until write runs.
            if write is not None:
                write(text)
        except BaseException as error:
            with self.lock:
                if not started and not isinstance(error, Exception):  # Interrupted: keep it queued.
                    if not self.queued or self.queued[0] is not entry:
                        self.queued.appendleft(entry)
                else:  # Its write or a lookup failed: drop it, so that drain moves on.
                    if self.queued and self.queued[0] is entry:
                        self.queued.popleft()
                    if writer is not None:
                        writer["failed"] = True
                    if collection is not None:
                        collection.final_failed = True
            raise
        with self.lock:
            failed = writer is not None and writer["failed"]
            failed = failed or (collection is not None and collection.final_failed)
        if not failed:
            for listener, key in entry["marks"]:
                listener(key)
        return bool(text)


class _StreamCollector:
    """Collect into a call of this handler on this stream, otherwise write to the bound stream.

    A copied-context write collects while the call runs or its handle_record remains joined;
    later writes follow the final write (_Writes). Saved collectors stay bound to their stream.
    Other attributes, including flush, belong to that stream.

    A collecting call takes no handler lock; handle_record holds it around joins, emit and marks.
    The writes' RLock serializes joining with call ending and guards parts, marks and the queue.
    Each thread restores its join depth unlocked, inline before leave (_joining). Sizes,
    escaping, stream code and listeners run outside the writes lock. Lock order: handler, then
    writes; listeners take the deferral lock outside the writes lock, as handle_with requires.
    """

    # Until finish ends the call; read without the lock as a hint, and checked again under it.
    in_call: bool
    thread: int  # The ident of the thread that runs the call.
    writes: _Writes
    joins: dict[int, int]  # Per other thread, how deep its handle_record calls have joined.
    final_failed: bool  # Whether a write of the call's collected text failed.
    _handler: logging.StreamHandler[TextIO]
    _stream: TextIO
    _parts: list[str]
    _marks: list[_Mark]  # The marks handed over, to run once the text holding them is written.

    def __init__(
        self, handler: logging.StreamHandler[TextIO], stream: TextIO, after: _StreamCollector | None
    ) -> None:
        self.in_call = True
        self.thread = threading.get_ident()
        self.writes = _Writes(stream) if after is None else after.writes
        self.joins = dict[int, int]()
        self.final_failed = False
        self._handler = handler
        self._stream = stream
        self._parts = list[str]()
        self._marks = list[_Mark]()

    @property
    def bound_handler(self) -> logging.StreamHandler[TextIO]:
        """The handler whose collecting calls this collector writes into."""
        return self._handler

    @property
    def bound_stream(self) -> TextIO:
        """The stream read at the start of the call, which this collector stands for."""
        return self._stream

    def write(self, text: object) -> int:
        """Collect this call's writes; order ended-context writes through _Writes."""
        call = _context_collector(self._handler)
        if call is None or call.bound_stream is not self._stream:
            return self._stream.write(cast("str", text))
        writes = call.writes
        present = writes.arrive(direct=True)
        call_error: BaseException | None = None
        try:
            if not isinstance(text, str):
                raise TypeError(f"write() argument must be str, not {type(text).__name__}")
            size = len(text)
            entry = _Queued(
                writer=_open_write_call(self._handler), text=text, marks=(), collection=None
            )
            ident = threading.get_ident()
            with writes.lock:
                if call.in_call or ident in call.joins:
                    call._parts.append(text)
                    return size
                direct = writes.owner == ident or writes.idle()
                own = not direct and writes.queue(entry, ident)
            if direct:
                return self._stream.write(text)
            if own:
                try:
                    if writes.drain():
                        writes.stream.flush()
                finally:
                    writes.restore()
            elif present:
                time.sleep(0)  # Let the owner hand over, without waiting while holding a lock.
            return size
        except BaseException as error:
            call_error = error
            raise
        finally:
            if present:
                writes.take_turn(self._handler, None, call_error)

    def writelines(self, lines: Iterable[object]) -> None:
        for text in lines:
            self.write(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def mark_after_write(
        self, writer: _WriteCall, listener: WriteListener, key: tuple[object, ...]
    ) -> bool:
        """Have ``listener`` mark ``key`` printed once the text that the handle_record call
        ``writer`` wrote here is written: with the call's collection, or behind the writes it
        queued. False when the mark is to run now, as nothing ``writer`` wrote is held."""
        entry = _Queued(writer=writer, text="", marks=((listener, key),), collection=None)
        ident = threading.get_ident()
        writes = self.writes
        with writes.lock:
            if writer["failed"]:
                return True
            if self.in_call or ident in self.joins:
                self._marks.append((listener, key))
                return True
            if writes.owner == ident or writes.idle():
                return False
            writes.queued.append(entry)
        return True

    def join(self) -> bool:
        """Count one more handle_record call of this thread, not the call's, as part of the call;
        False once the call has ended. _joining puts the count back."""
        ident = threading.get_ident()
        with self.writes.lock:
            if not self.in_call:
                return False
            self.joins[ident] = self.joins.get(ident, 0) + 1
            return True

    def leave(self, record: logging.LogRecord, call_error: BaseException | None) -> None:
        """Once a handle_record call has put this thread's joins back (_joining): if it left the
        ended call last of its joined writers, write what they collected after the end, with
        handleError given ``record`` if a write fails (_write_collection). ``call_error``, the
        joined call's error, takes precedence over that report's error, as in _emit_collected."""
        try:
            self._write_collection(None, ending=False)
        except RecursionError:
            raise
        except Exception:
            with contextlib.suppress(*(() if call_error is None else (Exception,))):
                self._handler.handleError(record)
        finally:
            self.writes.restore()

    def finish(self) -> None:
        """End the call and write what it collected (_write_collection). Writers still joined
        keep collecting, and the last to leave writes the rest (leave)."""
        self._write_collection(_open_write_call(self._handler), ending=True)

    def _write_collection(self, writer: _WriteCall | None, *, ending: bool) -> None:
        """Reserve the final or last joined write, then escape it outside the lock and drain
        when owned. The reservation keeps later writes behind the text while it is escaped."""
        entry = _Queued(writer=writer, text=None, marks=(), collection=self)
        parts, marks = list[str](), list[_Mark]()
        with self.writes.lock:
            if ending:
                self.in_call = False
            elif self.in_call or self.joins or not (self._parts or self._marks):
                return
            parts, self._parts = self._parts, parts
            entry["marks"], self._marks = tuple(self._marks), marks
            own = self.writes.queue(entry, threading.get_ident())
        try:
            entry["text"] = _collected_text(parts)
        finally:
            with self.writes.lock:
                if entry["text"] is None:
                    entry["text"], self.final_failed = "", True
                if self.writes.owner in (None, _HANDED_OVER):
                    self.writes.owner, own = threading.get_ident(), True
            if own and self.writes.drain():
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
        # While the wrapper is in place, a context that holds a call of the handler, open or with
        # writes still to come, writes through that call's collector, which orders those writes.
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

    Overlapping calls share one stand-in and count. It routes each context to its collection,
    and other writes to the bound stream. Once the last call ends and its queue is idle, a
    collector Pivot installed restores what it replaced; another collector restores the first
    replaced value. A stream set by the subclass stays.
    """
    key = id(handler)
    fields = vars(handler)
    # No lock of the handler's is taken (_StreamCollector states the locks): the install and the
    # restore are bookkeeping under _descriptor_lock, which runs no user code but a dict
    # subclass's item methods, where the handler's __dict__ is one. A setStream on another thread
    # that lands between the read that decided the call and the install, or during the restore,
    # can be undone by the install or the restore. That is one of the cases outside the output
    # rule: a stream that another thread replaces during the call.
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
    """Count one call's use of the holder's wrapper; first installs it, last restores it."""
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
    """Return the stand-in manager for ``handler``, or None if two immutable classes decline."""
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
    """Whether ``handle`` as an instance handle is custom rather than Handler.handle or Pivot's,
    read through each TUI deferral wrapper registered for ``handler`` to the handle it saved."""
    # Latest first: a wrapper saved a handle in place before it, so one pass reads through nested
    # deferrals. An identity test finds a wrapper, which reads no user attribute.
    for wrapper, saved in reversed(_deferral_wrappers.get(id(handler), ())):
        if handle is wrapper:
            handle = saved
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
    return is_own_handle(handler, fields["handle"])


def _emit_collected(
    handler: logging.StreamHandler[TextIO],
    record: logging.LogRecord,
    collector: _StreamCollector,
    swap: contextlib.AbstractContextManager[None],
    call: Callable[[logging.LogRecord], object],
) -> None:
    """Run emit or an own handle with collection, then apply the deferred-sink error rules. The
    collector is installed inside the try that ends it; its stand-in and counted-call slot remain
    until the queue is idle. A sink error goes to handleError at once, the call still counted; the
    stream is put back first only if the shared write queue is idle. RecursionError propagates; a
    call error takes precedence over handleError errors. A restore error propagates, retaining
    the originating call error even when another thread restores."""
    call_error: BaseException | None = None
    restore_error: BaseException | None = None
    with contextlib.ExitStack() as stand_in:
        stand_in.enter_context(counted_call(handler))
        swapped = stand_in.enter_context(contextlib.ExitStack())
        swapped.enter_context(swap)
        token: contextvars.Token[tuple[_StreamCollector, ...]] | None = None
        try:
            token = _active_collectors.set((*_active_collectors.get(), collector))
            call(record)
        except BaseException as error:
            call_error = error
            raise
        finally:
            if token is not None:
                _active_collectors.reset(token)
            try:
                try:
                    collector.finish()
                except RecursionError:
                    raise
                except Exception:
                    try:  # handleError sees the stream unless queued writes need the stand-in.
                        if collector.writes.idle():
                            swapped.close()
                    except BaseException as raised:
                        restore_error = raised  # Raised below, outside this handler.
                    with contextlib.suppress(*(() if call_error is None else (Exception,))):
                        handler.handleError(record)
            finally:
                origin = call_error if call_error is not None else sys.exception()
                collector.writes.keep_stand_in(stand_in, origin)
                collector.writes.restore()
                if restore_error is not None:
                    raise restore_error


def _collect_call(
    handler: logging.Handler,
    record: logging.LogRecord,
    call: Callable[[logging.LogRecord], object],
    *,
    whole_handle: bool,
) -> None:
    """Set up collection once across routes; ordinary handlers and nonterminals run unchanged.

    Routes collect an own handle or emit; the accepted-emit hook collects only an own emit.
    Only actual StreamHandler subclasses are inspected. Stream lookup, isatty and collection
    follow _StreamCollector's lock contract; nonterminals run unchanged, and two immutable
    classes can decline collection. Calls can overlap with separate collections, unless this
    context already counts inside an open collection (collection_for). A new call shares any
    ended call's pending writes on the same handler and stream. Its count lasts until those
    writes drain, including a direct writer's turn, so TUI takeover still waits for them.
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
        after = _context_collector(stream_handler)
        if after is not None and after.bound_stream is not stream:
            after = None
        collector = _StreamCollector(stream_handler, stream, after)
        swap = _stream_swap(stream_handler, collector)
        if swap is not None:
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

    A listener's filter notes its key in the call slot; _mark_written marks it only after the
    text is written successfully (a silent emit counts as written). Record changes do not
    change that key. Copied-context handling joins an open collection, or registers presence
    on an ended call's queue and takes its turn before releasing the handler lock; the turn is
    given the error that the call raised.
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
            # Python 3.13's Handler.handle takes the lock with a with statement and calls no
            # acquire or release (/usr/lib/python3.13/logging/__init__.py).
            with self.lock:  # pyright: ignore[reportOptionalContextManager] - Python 3.13's body.
                ended = _context_collector(self)
                writes = None if ended is None or ended.in_call else ended.writes
                if writes is not None and not writes.arrive():
                    writes = None
                call_error: BaseException | None = None
                try:
                    with _joining(self, record):
                        _collect_call(self, record, self.emit, whole_handle=False)
                        if call is not None:
                            _mark_written(call, listeners)
                except BaseException as error:
                    call_error = error
                    raise
                finally:
                    if writes is not None:
                        writes.take_turn(self, record, call_error)
        return accepted
    finally:
        if token is not None:
            _write_call.reset(token)


def call_handlers(self: logging.Logger, record: logging.LogRecord) -> None:
    """Python 3.13 Logger.callHandlers, changing only dispatch to each handler's handle and the
    logger's name, outside text, escaped in the warning that no handler was found. Keep its
    parameters named ``self`` and ``record``: ``library_logs._handing`` finds this frame by them."""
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
            name = display.escape_control(self.name)
            sys.stderr.write('No handlers could be found for logger "%s"\n' % name)  # noqa: UP031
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
