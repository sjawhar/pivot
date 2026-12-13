from __future__ import annotations

import pytest

from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

_VISIBLE = cases.VISIBLE_FRAGMENT
_RAW = cases.FRAGMENT


# =============================================================================
# A StreamHandler subclass's own handle with no emit of its own, which
# writes to its stream and then lets the base handle emit (the class-defined handle on a terminal
# is test_terminal_handler_collects_an_own_handle_that_writes_to_its_stream, in
# test_cli_diagnostic_lifetime.py), and the bounds of what counts as an own handle
# =============================================================================

_CLASS_HANDLE = r"""
import logging, sys

class WritesInHandle(logging.StreamHandler):
    def handle(self, record):
        self.stream.write('HD:' + record.getMessage() + '\n')
        return super().handle(record)

handler = WritesInHandle(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
"""
# The same handle, bound on a plain StreamHandler, whose class inherits both base methods.
_INSTANCE_HANDLE = r"""
import logging, sys, types

def writes_in_handle(self, record):
    self.stream.write('HD:' + record.getMessage() + '\n')
    return logging.Handler.handle(self, record)

handler = logging.StreamHandler(sys.stderr)
handler.handle = types.MethodType(writes_in_handle, handler)
handler.setFormatter(logging.Formatter('E:%(message)s'))
"""
# The same handle as a class's callable object, no function, which raises when its __class__ or
# any attribute that it lacks is read.
_CALLABLE_HANDLE = r"""
import logging, sys

class WritesWhenCalled:
    @property
    def __class__(self):
        raise RuntimeError('probed __class__')

    def __getattr__(self, name):
        raise RuntimeError('probed ' + name)

    def __call__(self, record):
        handler.stream.write('HD:' + record.getMessage() + '\n')
        return logging.Handler.handle(handler, record)

class CallsAnObject(logging.StreamHandler):
    handle = WritesWhenCalled()

handler = CallsAnObject(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
"""
# A callable object that stands in for its target and raises when its __class__ is read; the
# last argument of each call is the record.
_REFUSES = r"""
import functools, logging, sys

class Refuses:
    def __init__(self, target):
        self.target = target

    @property
    def __class__(self):
        raise RuntimeError('probed __class__')

    def __call__(self, *args):
        handler.stream.write('HD:' + args[-1].getMessage() + '\n')
        return self.target(*args)
"""
# An instance handle that stands in for the handler's own handle.
_CLASS_REFUSING_HANDLE = (
    _REFUSES
    + r"""
handler = logging.StreamHandler(sys.stderr)
handler.handle = Refuses(handler.handle)
handler.setFormatter(logging.Formatter('E:%(message)s'))
"""
)
_PLAIN_HANDLER = r"""
import logging, sys

handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter('F\t%(message)s'))
"""
# A partial of the base handle, on the instance: the handler's own handle, not read through.
_PARTIAL_HANDLE = r"""
import functools, logging, sys

handler = logging.StreamHandler(sys.stderr)
handler.handle = functools.partial(logging.Handler.handle, handler)
handler.setFormatter(logging.Formatter('F\t%(message)s'))
"""
_LOGGED_ALONE = r"""
logger = logging.getLogger('own-handle-writes')
logger.propagate = False
logger.handlers[:] = [handler]
logger.warning(RAW)
"""
# Code other than the four routes calls the own handle itself, which lets the base handle emit.
_CALLED_DIRECTLY = r"""
handler.setFormatter(logging.Formatter('F\t%(message)s'))
handler.handle(logging.makeLogRecord({'msg': RAW, 'levelno': logging.WARNING}))
"""
_DEFERRAL = "_run_common.defer_console_logging(hold_now=False)"
# Root's only handler, logged once inside the TUI's console deferral; with hold_now=False the
# deferral lets each record through, as it does before the TUI starts.
_LOGGED_THROUGH = r"""
from pivot.cli import _run_common

root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [handler]
try:
    with {}:
        root.warning(RAW)
finally:
    root.handlers[:] = saved
"""
_LOGGED_THROUGH_DEFERRAL = _LOGGED_THROUGH.format(_DEFERRAL)
_LOGGED_THROUGH_NESTED_DEFERRALS = _LOGGED_THROUGH.format(f"{_DEFERRAL}, {_DEFERRAL}")
# An embedder binds logging's own Handler.handle on its handler's instance before its call of the
# CLI installs Pivot's hooks; pipeline.py logs through that handler during the call.
_SAVED_BEFORE_HOOKS = r"""
import logging, sys
from pivot import cli

handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter('F\t%(message)s'))
handler.handle = handler.handle
logger = logging.getLogger('saved-before-hooks')
logger.propagate = False
logger.handlers[:] = [handler]
cli.cli.main(args=['--quiet', 'list'], prog_name='pivot', standalone_mode=False)
"""
# An object proxy of a handle: it forwards its target's __class__ and every other attribute,
# binds as a class's attribute, and writes to the handler's stream before it delegates, so
# inspect.isfunction and inspect.ismethod take it for its target. The last argument of each call
# is the record.
_PROXY = r"""
import functools, logging, sys, types

class Proxies:
    def __init__(self, target):
        self.target = target

    @property
    def __class__(self):
        return self.target.__class__

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __get__(self, instance, owner=None):
        return self if instance is None else types.MethodType(self, instance)

    def __call__(self, *args):
        handler.stream.write('HD:' + args[-1].getMessage() + '\n')
        return self.target(*args)
"""
# An embedder's class whose handle proxies logging's own Handler.handle, and an embedder's
# instance handle that proxies it bound to the handler, both taken before the embedded call
# installs Pivot's hooks.
_PROXIED_CLASS_FUNCTION = r"""
class ProxiedHandle(logging.StreamHandler):
    handle = Proxies(logging.Handler.handle)

handler = ProxiedHandle(sys.stderr)
"""
_PROXIED_INSTANCE_METHOD = r"""
handler = logging.StreamHandler(sys.stderr)
handler.handle = Proxies(handler.handle)
"""
_PROXIED_THROUGH_EMBEDDED_CALL = r"""
from pivot import cli

handler.setFormatter(logging.Formatter('E:%(message)s'))
logger = logging.getLogger('proxied-handle')
logger.propagate = False
logger.handlers[:] = [handler]
cli.cli.main(args=['--quiet', 'list'], prog_name='pivot', standalone_mode=False)
"""
# Inside the TUI's console deferral, a user's partial of a stand-in for the deferral wrapper's own
# bound handle_with, with the wrapper's arguments; the placeholder names the stand-in's class.
_WRAPPED_IN_DEFERRAL = r"""
from pivot.cli import _run_common

handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [handler]
try:
    with _run_common.defer_console_logging(hold_now=False):
        wrapper = handler.handle
        handler.handle = functools.partial({}(wrapper.func), *wrapper.args)
        root.warning(RAW)
finally:
    root.handlers[:] = saved
"""
# The whole handle call on a terminal, escaped once except its final LF; on a pipe, the HD: line
# as written and the E: line by the native path.
_HANDLE_PTY = f"HD:{_VISIBLE}\\x0aE:{_VISIBLE}\n"
_HANDLE_PIPE = f"HD:{_RAW}\nE:{_VISIBLE}\n"
# The native path's line for F, on a terminal and a pipe alike: the format's own TAB stays raw.
_NATIVE_LINE = f"F\t{_VISIBLE}\n"


def test_pipe_handler_prints_an_own_handles_writes_as_written(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A class-defined own ``handle`` with no emit of its own, on a pipe: its write prints as
    written, and the record that the base ``handle`` emits takes the native path."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-class-pipe", _CLASS_HANDLE + _LOGGED_ALONE
    )

    result = probe.run(root, "--quiet", "list")

    assert result == terminal_probe.Capture(0, b"", _HANDLE_PIPE.encode()), result


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(_INSTANCE_HANDLE, id="instance"),
        pytest.param(_CALLABLE_HANDLE, id="callable-object"),
        pytest.param(_CLASS_REFUSING_HANDLE, id="instance-refusing-its-class"),
    ),
)
def test_terminal_handler_collects_an_instance_or_callable_object_handle(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """An own ``handle`` with no emit of its own, bound on the instance through
    ``types.MethodType``, as a class's callable object whose missing attributes raise, and as an
    instance's callable object whose ``__class__`` raises, neither of which is read: on a terminal
    the whole ``handle`` call shows escaped once, and on a pipe each write prints as the
    class-defined handle's does."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle", source + _LOGGED_ALONE)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _HANDLE_PTY.encode(), pty_result
    assert pipe_result.stderr == _HANDLE_PIPE.encode(), pipe_result


def test_terminal_handler_collects_an_unrelated_partial_handle_as_its_own(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A ``functools.partial`` of the base ``handle`` on the instance is not read through: it is
    the handler's own ``handle``, so on a terminal its whole call, the native formatter's own TAB
    included, shows escaped, and on a pipe the native path's line prints."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-partial", _PARTIAL_HANDLE + _LOGGED_ALONE
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == f"F\\x09{_VISIBLE}\n".encode(), pty_result
    assert pipe_result.stderr == _NATIVE_LINE.encode(), pipe_result


@pytest.mark.parametrize(
    "source",
    (pytest.param(_CLASS_HANDLE, id="class"), pytest.param(_INSTANCE_HANDLE, id="instance")),
)
def test_own_handle_called_outside_the_routes_keeps_its_native_emit(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """An own ``handle`` that other code calls directly, outside the four routes, writes as it
    writes, and the base ``handle`` it delegates to emits the native path's line, its format's
    TAB raw, on a terminal and a pipe alike."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-direct", source + _CALLED_DIRECTLY)

    probe_helpers._helper_assert_matching_pair(probe, root, f"HD:{_RAW}\n{_NATIVE_LINE}".encode())


def test_embedded_handle_saved_before_the_hooks_stays_native(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An embedder's handler whose instance ``handle`` is logging's own, bound before the
    embedded call installs Pivot's hooks, is no own ``handle``: its native formatter's TAB prints
    raw on a terminal and a pipe alike."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-saved-before-hooks",
        "import logging\nlogging.getLogger('saved-before-hooks').warning(RAW)\n",
    )

    pty_result = probe.python_code(root, _SAVED_BEFORE_HOOKS, terminal=True)
    pipe_result = probe.python_code(root, _SAVED_BEFORE_HOOKS)

    expected = terminal_probe.Capture(0, b"", _NATIVE_LINE.encode())
    assert pty_result == expected, pty_result
    assert pipe_result == expected, pipe_result


@pytest.mark.parametrize(
    "host",
    (
        pytest.param(_PROXIED_CLASS_FUNCTION, id="class-function-proxy"),
        pytest.param(_PROXIED_INSTANCE_METHOD, id="instance-method-proxy"),
    ),
)
def test_embedded_proxy_of_logging_handle_is_an_own_handle(
    terminal_probe_driver: terminal_probe.Probe, host: str
) -> None:
    """An object proxy of logging's own ``handle``, taken before the embedded call installs
    Pivot's hooks, is no function or method by its actual type, so, as a class's ``handle`` or
    on the instance, it is the handler's own: on a terminal its whole call shows escaped once,
    and on a pipe each write prints as the class-defined handle's does."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-proxy",
        "import logging\nlogging.getLogger('proxied-handle').warning(RAW)\n",
    )
    code = _PROXY + host + _PROXIED_THROUGH_EMBEDDED_CALL

    pty_result = probe.python_code(root, code, terminal=True)
    pipe_result = probe.python_code(root, code)

    assert pty_result == terminal_probe.Capture(0, b"", _HANDLE_PTY.encode()), pty_result
    assert pipe_result == terminal_probe.Capture(0, b"", _HANDLE_PIPE.encode()), pipe_result


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(_PROXY + _WRAPPED_IN_DEFERRAL.format("Proxies"), id="method-proxy"),
        pytest.param(_REFUSES + _WRAPPED_IN_DEFERRAL.format("Refuses"), id="refusing-its-class"),
    ),
)
def test_console_deferral_collects_a_user_partial_of_a_stand_in(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """A user's ``functools.partial`` of a stand-in for the console deferral's own bound method,
    with the wrapper's arguments, whether an object proxy that forwards the method's
    ``__class__`` or an object whose ``__class__`` raises, is not that wrapper by its actual
    type: it is the handler's own ``handle``, so on a terminal its whole call shows escaped once,
    and on a pipe each write prints as the class-defined handle's does."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-stand-in", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _HANDLE_PTY.encode(), pty_result
    assert pipe_result.stderr == _HANDLE_PIPE.encode(), pipe_result


@pytest.mark.parametrize(
    "logged",
    (
        pytest.param(_LOGGED_THROUGH_DEFERRAL, id="single"),
        pytest.param(_LOGGED_THROUGH_NESTED_DEFERRALS, id="nested"),
    ),
)
def test_console_deferral_alone_keeps_a_plain_handlers_native_line(
    terminal_probe_driver: terminal_probe.Probe, logged: str
) -> None:
    """Deferral control for own handles: the TUI's console deferral wrapper on a plain root
    ``StreamHandler``, alone or inside another, starts no collection, so the native formatter's
    own TAB prints raw on a terminal and a pipe alike, once."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-deferral-plain", _PLAIN_HANDLER + logged
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _NATIVE_LINE.encode())


@pytest.mark.parametrize(
    ("source", "logged"),
    (
        pytest.param(_CLASS_HANDLE, _LOGGED_THROUGH_DEFERRAL, id="class"),
        pytest.param(_INSTANCE_HANDLE, _LOGGED_THROUGH_DEFERRAL, id="instance"),
        pytest.param(_CLASS_HANDLE, _LOGGED_THROUGH_NESTED_DEFERRALS, id="class-nested"),
        pytest.param(_INSTANCE_HANDLE, _LOGGED_THROUGH_NESTED_DEFERRALS, id="instance-nested"),
    ),
)
def test_console_deferral_collects_the_own_handle_that_it_wraps(
    terminal_probe_driver: terminal_probe.Probe, source: str, logged: str
) -> None:
    """Deferral control for own handles: beneath the TUI's console deferral wrapper on root,
    alone or inside another, an own ``handle``, class-defined or bound on the instance, is still
    collected for its whole call on a terminal, and prints as written on a pipe, once."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral", source + logged)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _HANDLE_PTY.encode(), pty_result
    assert pipe_result.stderr == _HANDLE_PIPE.encode(), pipe_result


# =============================================================================
# No lock across a StreamHandler subclass's own handle: overlapping calls of one handler, the TUI's
# takeover beside a running own handle, and the console deferral's release of an own handle's
# held record
# =============================================================================

# An own handle, no emit of its own, whose call for a record named N (its message's text before
# the first colon) writes N1: and the fragment, waits at N's gate, then writes 2 and a LF. Its
# wait outlasts each of the main thread's, so a lock held across a call fails the main thread's.
_TWO_PART_HANDLE = r"""
import logging, sys, threading

# By record name: the event its call sets after its first write, and the gate it waits at.
inside = {'A': threading.Event(), 'B': threading.Event()}
gates = {'A': threading.Event(), 'B': threading.Event()}


class WritesInTwoParts(logging.StreamHandler):
    def handle(self, record):
        name = record.getMessage().partition(':')[0]
        self.stream.write(name + '1:' + RAW)
        inside[name].set()
        assert gates[name].wait(60), 'the gate of ' + name + ' was never opened'
        self.stream.write('2\n')
        return True
"""
# Overlapping's stream is the instance attribute that StreamHandler.__init__ sets.
_ATTRIBUTE_STREAM = r"""
Overlapping = WritesInTwoParts


def _assert_stream_restored(handler):
    assert vars(handler)['stream'] is sys.stderr, vars(handler).get('stream')
"""
# Overlapping's stream is its class's property over an instance field, which
# StreamHandler.__init__ sets through the setter.
_PROPERTY_STREAM = r"""
class Overlapping(WritesInTwoParts):
    @property
    def stream(self):
        return self._target

    @stream.setter
    def stream(self, value):
        self._target = value


def _assert_stream_restored(handler):
    assert 'stream' not in vars(handler), sorted(vars(handler))
    assert vars(handler)['_target'] is sys.stderr, vars(handler)['_target']
"""
# A's call writes its first part and waits; B's call on the same handler, from another thread,
# writes its first part and waits; A's call ends; the main thread writes X, the fragment and a LF
# through the handler's stream, outside every collecting call; B's call ends. Then the handler's
# stream is as before, and its class's __dict__ has the same keys and values as before.
_OVERLAPPING_CALLS = r"""
handler = Overlapping(sys.stderr)
logger = logging.getLogger('own-handle-overlap')
logger.propagate = False
logger.handlers[:] = [handler]
entries = dict(vars(Overlapping))
errors = []


def _log_from_thread(message):
    try:
        logger.warning(message)
    except BaseException as error:
        errors.append(error)


threads = {
    name: threading.Thread(target=_log_from_thread, args=(name + ':' + RAW,), daemon=True)
    for name in ('A', 'B')
}
try:
    threads['A'].start()
    assert inside['A'].wait(30), ('A never wrote its first part', errors)
    threads['B'].start()
    assert inside['B'].wait(30), ('B never wrote its first part while A ran', errors)
    gates['A'].set()
    threads['A'].join(30)
    assert not threads['A'].is_alive(), 'A did not end'
    handler.stream.write('X' + RAW + '\n')
    handler.stream.flush()
finally:
    for name, thread in threads.items():
        gates[name].set()
        if thread.ident is not None:
            thread.join(30)
assert not any(thread.is_alive() for thread in threads.values()), 'a thread did not end'
assert errors == [], errors
_assert_stream_restored(handler)
after = dict(vars(Overlapping))
assert set(after) == set(entries), (sorted(after), sorted(entries))
changed = [key for key, value in entries.items() if after[key] is not value]
assert not changed, changed
"""
# On a terminal, each call escaped once as a whole when it returns, and the main thread's write
# between them as written; on a pipe, every write as written, in the order written.
_OVERLAP_PTY = f"A1:{_VISIBLE}2\nX{_RAW}\nB1:{_VISIBLE}2\n"
_OVERLAP_PIPE = f"A1:{_RAW}B1:{_RAW}2\nX{_RAW}\n2\n"


@pytest.mark.parametrize(
    "stream_kind",
    (
        pytest.param(_ATTRIBUTE_STREAM, id="attribute"),
        pytest.param(_PROPERTY_STREAM, id="property"),
    ),
)
def test_overlapping_own_handle_calls_of_one_handler_each_keep_their_collection(
    terminal_probe_driver: terminal_probe.Probe, stream_kind: str
) -> None:
    """Two calls of one handler's own ``handle``, from two threads, overlap, whether its stream
    is an instance attribute or a class's property: Pivot holds no lock across either call. On a
    terminal each call is collected and escaped once, as a whole, when it returns; the main
    thread's write between them, outside every collecting call, reaches the real stream as
    written while the second call still collects; and only after the last call are the
    handler's stream and its class's ``__dict__`` as before. On a pipe each write prints as
    written."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-overlap", _TWO_PART_HANDLE + stream_kind + _OVERLAPPING_CALLS
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _OVERLAP_PTY.encode(), pty_result
    assert pipe_result.stderr == _OVERLAP_PIPE.encode(), pipe_result


# A handler's RLock, or a console deferral's, that the cases below wrap, forwarding each use to it,
# through acquire and a with statement alike; a subclass adds a case's signal or pause. A wait for
# the lock longer than timeout, 30 seconds unless a case sets its own, raises, so a lock held
# across a call, or two locks taken in opposite orders, fails the case instead of hanging it.
_FORWARDING_LOCK = r"""
class ForwardingLock:
    timeout = 30

    def __init__(self, lock):
        self.lock = lock

    def acquire(self):
        if not self.lock.acquire(timeout=self.timeout):
            raise RuntimeError(f'waited {self.timeout} seconds for the lock')
        return True

    def release(self):
        self.lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *details):
        self.release()

    def __getattr__(self, name):
        return getattr(self.lock, name)
"""
# wrap_deferral_lock puts wrapper(lock, *args) in place of the lock of the TUI's console deferral
# on handler, the only lock that takeover takes. A case calls it inside the deferral, before
# another thread logs.
_WRAP_DEFERRAL_LOCK = r"""
from pivot.cli import _run_common


def wrap_deferral_lock(handler, wrapper, *args):
    hold = next(f for f in handler.filters if isinstance(f, _run_common._HoldWhileTuiRuns))
    hold._lock = wrapper(hold.filter_lock, *args)
"""
# Root's only handler, beneath the TUI's console deferral with hold_now=False, in two scenarios,
# each with its own handler, process stderr and events. Takeover starts in a thread named
# takeover while the record passing-<name> is still in a call of the handler. Once takeover has
# marked the TUI started and let the deferral's lock go, it has still not returned two seconds
# later, since it waits for the running call; probe-<name>, logged then, is held. Takeover ends
# only after the passing record's collected write and flush; held-<name>, logged after takeover,
# is held too, and both held records print at release. (a) passing-a waits inside its own handle.
# (b) On a terminal only, where a call writes its collection after its own handle returns:
# passing-b waits after its own handle has returned, as its collected final write reaches the
# process's stderr, before that write goes through.
_TAKEOVER_BESIDE_OWN_HANDLE = (
    _FORWARDING_LOCK
    + _WRAP_DEFERRAL_LOCK
    + r"""
import logging, sys, threading
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()


class Steps:
    # The events that order one scenario's threads; each wait on one is bounded.
    def __init__(self):
        self.inside = threading.Event()  # passing-a's own handle has written and waits
        self.gate = threading.Event()  # lets passing-a's own handle return
        self.handled = threading.Event()  # passing-b's own handle returns
        self.paused = threading.Event()  # passing-b's collected final write waits to go through
        self.resume = threading.Event()  # lets that write go through
        self.takeover_released = threading.Event()  # takeover has let the deferral's lock go


class Recording:
    # The process's stderr for a scenario: it keeps each write and passes it on to the real
    # stream, and notes in order each write and flush of a thread named passing-*. Once its own
    # handle has returned, a write of the thread named passing-b, its collected final write,
    # sets paused and waits for resume before it goes through.
    def __init__(self, target, steps):
        self.target = target
        self.steps = steps
        self.writes = []
        self.order = []

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if threading.current_thread().name == 'passing-b' and self.steps.handled.is_set():
            self.steps.paused.set()
            assert self.steps.resume.wait(60), 'passing-b was never resumed'
        self._note('write')
        self.writes.append(text)
        return self.target.write(text)

    def flush(self):
        self._note('flush')
        self.target.flush()

    def _note(self, kind):
        if threading.current_thread().name.startswith('passing-'):
            self.order.append(kind)


class StepLock(ForwardingLock):
    # The deferral's lock: the thread named takeover sets takeover_released each time it lets the
    # lock go. A wait of 60 seconds raises; it outlasts each of the main thread's waits, so a lock
    # held across a call fails the main one.
    timeout = 60

    def __init__(self, lock, steps):
        super().__init__(lock)
        self.steps = steps

    def release(self):
        super().release()
        if threading.current_thread().name == 'takeover':
            self.steps.takeover_released.set()


class WritesWhenPassing(logging.StreamHandler):
    # An own handle, no emit of its own: once its filters pass a record, it writes HD: and the
    # message to its stream; passing-a's call then waits at the gate, passing-b's returns.
    def __init__(self, stream, steps):
        super().__init__(stream)
        self.steps = steps

    def handle(self, record):
        if not self.filter(record):
            return False
        message = record.getMessage()
        self.stream.write('HD:' + message + '\n')
        if message.startswith('passing-a'):
            self.steps.inside.set()
            assert self.steps.gate.wait(60), 'the gate was never opened'
        elif message.startswith('passing-b'):
            self.steps.handled.set()
        return True


root = logging.getLogger()
saved = root.handlers[:]
previous = sys.stderr
errors = []


def _started(name, target, *args):
    thread = threading.Thread(target=target, args=args, name=name, daemon=True)
    thread.start()
    return thread


def _log(message):
    try:
        root.warning(message)
    except BaseException as error:
        errors.append(error)


def _take_over(console, sink):
    try:
        console.start_holding()
        sink.order.append('takeover')
    except BaseException as error:
        errors.append(error)


def _line(name):
    # The line of the record named name: escaped on a terminal, as written on a pipe.
    return 'HD:' + name + ':' + (VISIBLE if TERMINAL else RAW) + '\n'


def _scenario(name, steps, reached, resume):
    # reached is set where passing-<name>'s call waits, and resume lets it go on.
    sink = sys.stderr = Recording(previous, steps)
    handler = WritesWhenPassing(sink, steps)
    root.handlers[:] = [handler]
    with _run_common.defer_console_logging(hold_now=False) as console:
        wrap_deferral_lock(handler, StepLock, steps)
        passing = _started('passing-' + name, _log, 'passing-' + name + ':' + RAW)
        takeover = None
        try:
            assert reached.wait(30), ('passing-' + name + ' never reached its wait', errors)
            takeover = _started('takeover', _take_over, console, sink)
            assert steps.takeover_released.wait(30), ('takeover kept the deferral lock', errors)
            takeover.join(2)
            assert takeover.is_alive(), ('takeover returned while passing-' + name + ' ran', errors)
            root.warning('probe-' + name + ':' + RAW)
            assert _line('probe-' + name) not in sink.writes, ('probe not held', sink.writes)
        finally:
            resume.set()
            passing.join(30)
            if takeover is not None:
                takeover.join(30)
        assert not passing.is_alive(), 'passing-' + name + ' did not end'
        assert takeover is not None and not takeover.is_alive(), 'takeover did not end'
        assert errors == [], errors
        expected = ['write', 'flush', 'takeover'] if TERMINAL else ['write', 'takeover']
        assert sink.order == expected, sink.order
        root.warning('held-' + name + ':' + RAW)
        assert _line('held-' + name) not in sink.writes, ('printed during the TUI', sink.writes)


try:
    steps = Steps()
    _scenario('a', steps, steps.inside, steps.gate)
    if TERMINAL:
        steps = Steps()
        _scenario('b', steps, steps.paused, steps.resume)
finally:
    root.handlers[:] = saved
    sys.stderr = previous
"""
)
# Each line in the order it prints. On a terminal: (a) passing-a's collection once its own handle
# returns, then probe-a and held-a at release; (b) the same. On a pipe, (a) alone: passing-a's
# write as its own handle writes it, then probe-a and held-a at release.
_TAKEOVER_PTY = (
    f"HD:passing-a:{_VISIBLE}\nHD:probe-a:{_VISIBLE}\nHD:held-a:{_VISIBLE}\n"
    f"HD:passing-b:{_VISIBLE}\nHD:probe-b:{_VISIBLE}\nHD:held-b:{_VISIBLE}\n"
)
_TAKEOVER_PIPE = f"HD:passing-a:{_RAW}\nHD:probe-a:{_RAW}\nHD:held-a:{_RAW}\n"


def test_console_takeover_waits_for_an_own_handle_that_holds_no_lock(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Beneath the TUI's console deferral, an own ``handle`` runs with no lock held, and the
    TUI's takeover waits for its call. (a) While the own ``handle`` runs, takeover takes the
    deferral's lock, marks the TUI started, lets the lock go and waits: it has not returned two
    seconds later, a record logged then is held, and takeover ends only after the running
    call's collected write and flush. (b) On a terminal, in the gap between the own
    ``handle``'s return and its collected write, takeover also waits for the collecting call,
    not only for the ``handle`` it wraps, and ends after that write and flush. In both, the
    records logged after takeover marked the TUI started, before and after it returned, are
    held and print once each, at release, in the order logged."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-takeover", _TAKEOVER_BESIDE_OWN_HANDLE)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _TAKEOVER_PTY.encode(), pty_result
    assert pipe_result.stderr == _TAKEOVER_PIPE.encode(), pipe_result


# Root's only handler, inside the TUI's console deferral with hold_now=True: _log_held logs a
# warning inside, which is held, and printed as the block ends, once, through the handler's own
# handle, which notes in passed each record that its filters pass.
_HELD_AT_EXIT = r"""
import logging, sys
from pivot.cli import _run_common

passed = []  # each handler whose own handle passed a record, once per record


def _log_held(handler):
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging():
            root.warning(RAW)
            assert passed == [], ('the record was not held', passed)
        assert passed == [handler], passed
    finally:
        root.handlers[:] = saved
"""
# An own handle, no emit of its own, that writes HD: and the message to its stream once its
# filters pass the record.
_HELD_WRITES = r"""
class WritesWhenPassing(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        passed.append(self)
        self.stream.write('HD:' + record.getMessage() + '\n')
        return True


_log_held(WritesWhenPassing(sys.stderr))
"""
# An own handle that gives a record its filters pass to the base handle on a one-thread pool and
# waits at most 30 seconds for it, so a lock held across the call raises a timeout.
_HELD_OFFLOADS = r"""
import concurrent.futures

pool = concurrent.futures.ThreadPoolExecutor(1)


class Offloads(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        passed.append(self)
        return pool.submit(super().handle, record).result(timeout=30)


offloads = Offloads(sys.stderr)
offloads.setFormatter(logging.Formatter('E:%(message)s'))
try:
    _log_held(offloads)
finally:
    pool.shutdown(wait=True)
"""
# An own handle that gives the record to the base handle, which holds it during the TUI, and
# returns True whatever the base handle did.
_HELD_RETURNS_TRUE = r"""
class ReturnsTrue(logging.StreamHandler):
    def handle(self, record):
        if super().handle(record):
            passed.append(self)
        return True


handler = ReturnsTrue(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_log_held(handler)
"""
# writes: collected and escaped once on a terminal, as written on a pipe. offloads and
# returns-true: the native line, on a terminal and a pipe alike.
_HELD_WRITES_PTY = f"HD:{_VISIBLE}\n"
_HELD_WRITES_PIPE = f"HD:{_RAW}\n"
_HELD_NATIVE_LINE = f"E:{_VISIBLE}\n"


@pytest.mark.parametrize(
    ("handler_source", "expected_pty", "expected_pipe"),
    (
        pytest.param(_HELD_WRITES, _HELD_WRITES_PTY, _HELD_WRITES_PIPE, id="writes"),
        pytest.param(_HELD_OFFLOADS, _HELD_NATIVE_LINE, _HELD_NATIVE_LINE, id="offloads"),
        pytest.param(_HELD_RETURNS_TRUE, _HELD_NATIVE_LINE, _HELD_NATIVE_LINE, id="returns-true"),
    ),
)
def test_console_deferral_release_collects_an_own_handles_held_record_without_a_lock(
    terminal_probe_driver: terminal_probe.Probe,
    handler_source: str,
    expected_pty: str,
    expected_pipe: str,
) -> None:
    """The TUI's console deferral holds a warning logged while it holds, and as it ends prints
    the record once through the handler's own ``handle``, collected, with no lock held.
    ``writes``: an own ``handle`` that writes to its stream: on a terminal its whole write shows
    escaped once, and on a pipe it prints as written. ``offloads``: an own ``handle`` that hands
    the record to the base ``handle`` on a worker thread and waits for it: the worker takes the
    handler's lock, which the release does not hold, and prints the native line on a terminal
    and a pipe alike. ``returns-true``: an own ``handle`` that returns true although the base
    ``handle`` held the record: nothing was written, so nothing was marked printed, and the
    native line prints at release, on a terminal and a pipe alike. Owner:
    ``_HoldWhileTuiRuns.release``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-held-at-exit", _HELD_AT_EXIT + handler_source
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


# Replay raises before the later plain handler's turn. Its held record must not print, but
# cleanup must remove both handlers' filters, listeners and wrapper registrations. Weakrefs to
# the unreplayed record and its filter catch retention by a stale write listener, which need not
# keep the handler itself alive.
_REPLAY_FAILS = r"""
import gc, logging, sys, weakref
from pivot.cli import _run_common

raised = []
record_refs = []


class ObservesReplay(logging.Filter):
    def __init__(self, fail=False):
        super().__init__()
        self.calls = 0
        self.fail = fail

    def filter(self, record):
        if record.getMessage().startswith('held:'):
            self.calls += 1
            record_refs.append(weakref.ref(record))
            if self.fail and self.calls == 2:
                error = RuntimeError('native replay failed')
                raised.append(error)
                raise error
        return True


class FailsOnReplay(logging.StreamHandler):
    calls = 0

    def handle(self, record):
        self.calls += 1
        if self.calls == 2:
            error = RuntimeError('own replay failed')
            raised.append(error)
            raise error
        return super().handle(record)


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    first = FailsOnReplay(sys.stderr) if MODE == 'own-handle' else logging.StreamHandler(sys.stderr)
    later = logging.StreamHandler(sys.stderr)
    first.setFormatter(logging.Formatter('first:%(message)s'))
    later.setFormatter(logging.Formatter('later:%(message)s'))
    first_filter = ObservesReplay(fail=MODE == 'native-handle')
    later_filter = ObservesReplay()
    first.addFilter(first_filter)
    later.addFilter(later_filter)
    handles = (first.handle, later.handle)
    handler_refs = (weakref.ref(first), weakref.ref(later))
    root.handlers[:] = [first, later]
    try:
        try:
            with _run_common.defer_console_logging() as console:
                # The filters are public; retaining just their weakrefs also detects a listener
                # that survives after the filter and wrapper have been removed.
                hold_refs = tuple(
                    weakref.ref(item)
                    for handler in (first, later)
                    for item in handler.filters
                    if item not in (first_filter, later_filter)
                )
                root.warning('held:' + RAW)
        except RuntimeError as error:
            assert len(raised) == 1 and error is raised[0], 'replay exception was replaced'
        else:
            raise AssertionError('replay did not raise')
        # Never keep an exception or its traceback through the weakref checks below.
        raised.clear()
        assert first.handle == handles[0] and later.handle == handles[1], 'handle not restored'
        assert first.filters == [first_filter], 'first filter not restored'
        assert later.filters == [later_filter], 'later filter not restored'
        # Both restored handlers get NEW records, even the one whose replay was never reached.
        # Equal new warnings must both print: a stale filter must not deduplicate either one.
        root.warning('after:' + RAW)
        root.warning('after:' + RAW)
    finally:
        root.handlers[:] = saved
    del console, handles, first, later
    gc.collect()
    assert all(ref() is None for ref in handler_refs), 'a wrapper registration retained a handler'
    assert all(ref() is None for ref in hold_refs), 'a write listener retained a deferral filter'
    assert record_refs and all(ref() is None for ref in record_refs), 'an unreplayed record survived'
    sys.stderr.write('restored and collected\n')


_scenario()
"""
_REPLAY_FAILS_LINES = (
    f"first:after:{_VISIBLE}\nlater:after:{_VISIBLE}\n"
    f"first:after:{_VISIBLE}\nlater:after:{_VISIBLE}\nrestored and collected\n"
)


@pytest.mark.parametrize(
    "mode",
    (
        pytest.param("own-handle", id="own-handle"),
        pytest.param("native-handle", id="native-handle"),
    ),
)
def test_console_deferral_restores_handlers_after_replay_fails(
    terminal_probe_driver: terminal_probe.Probe, mode: str
) -> None:
    """A failing own-handle or native-filter replay stops held replay, preserves its exception,
    and still restores every handler. New records print through both, and neither wrappers nor
    write listeners retain the handlers, filters or held records. Owner: ``_ConsoleDeferral.release``."""
    probe = terminal_probe_driver
    source = f"MODE = {mode!r}\n" + _REPLAY_FAILS
    root = probe_helpers.pipeline_project(probe, "deferral-failed-replay", source)

    probe_helpers._helper_assert_matching_pair(probe, root, _REPLAY_FAILS_LINES.encode())


# Root's only handler, a plain StreamHandler whose class's acquire and release note each call.
# Python 3.13's Handler.handle takes the handler's lock with a with statement and calls neither;
# only logging.shutdown does. A warning is logged before the TUI's console deferral, one beneath it
# with hold_now=False, then takeover runs, and a warning logged after it is held and prints at
# release. Then the case writes how many acquire and release calls there were.
_COUNTS_ACQUIRE_AND_RELEASE = r"""
import logging, sys
from pivot.cli import _run_common

calls = []  # each acquire or release call, in order


class CountsAcquireAndRelease(logging.StreamHandler):
    def acquire(self):
        calls.append('acquire')
        super().acquire()

    def release(self):
        calls.append('release')
        super().release()


handler = CountsAcquireAndRelease(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [handler]
try:
    root.warning('before:' + RAW)
    with _run_common.defer_console_logging(hold_now=False) as console:
        root.warning('beneath:' + RAW)
        console.start_holding()
        root.warning('held:' + RAW)
finally:
    root.handlers[:] = saved
sys.stderr.write('acquire and release calls: ' + str(len(calls)) + '\n')
"""
# Each warning's native line, on a terminal and a pipe alike, held: at release; then no call.
_COUNTS_ACQUIRE_AND_RELEASE_LINES = (
    f"E:before:{_VISIBLE}\nE:beneath:{_VISIBLE}\nE:held:{_VISIBLE}\nacquire and release calls: 0\n"
)


def test_handler_lock_is_taken_as_logging_takes_it_with_no_acquire_or_release(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A handler whose class overrides ``acquire`` and ``release`` sees neither called while
    Pivot handles its records, as Python 3.13's ``Handler.handle`` calls neither: before the
    TUI's console deferral, beneath it, through takeover, and through its release, which prints
    the held warning. Each warning prints its native line once, on a terminal and a pipe alike.
    Owners: ``_own_emit.handle_record``, ``_HoldWhileTuiRuns.handle_with`` and
    ``_HoldWhileTuiRuns.release``, and ``_ConsoleDeferral.start_holding``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "handler-lock-without-acquire", _COUNTS_ACQUIRE_AND_RELEASE
    )

    probe_helpers._helper_assert_matching_pair(
        probe, root, _COUNTS_ACQUIRE_AND_RELEASE_LINES.encode()
    )


# An own handle, no emit of its own, on a logger of its own; the case's stdout is the pipeline's
# own, a terminal exactly when stderr is one. A's call writes A1: on its stream, sets the stream to
# stdout with setStream, writes A2: there and waits at the gate. B's call starts while stdout is
# in place, writes B: on the stream as it finds it and ends. A's call sets the stream back to what
# setStream returned, writes A3: and ends. Then the handler's stream is stderr, its __dict__ has
# the same keys and values as before, and the main thread writes stdout's text to stderr as
# written.
_SETS_STREAM_AWAY_AND_BACK = r"""
import io, logging, sys, threading

TERMINAL = sys.stderr.isatty()


class Away(io.StringIO):
    def isatty(self):
        return TERMINAL


inside = threading.Event()  # A's call has set its stream to stdout and written there
gate = threading.Event()  # lets A's call set its stream back


class SetsAwayAndBack(logging.StreamHandler):
    def handle(self, record):
        if record.getMessage() != 'A':
            self.stream.write('B:' + RAW + '\n')
            return True
        self.stream.write('A1:' + RAW + '\n')
        old = self.setStream(sys.stdout)
        self.stream.write('A2:' + RAW + '\n')
        inside.set()
        assert gate.wait(60), 'the gate was never opened'
        self.setStream(old)
        self.stream.write('A3:' + RAW + '\n')
        return True


handler = SetsAwayAndBack(sys.stderr)
logger = logging.getLogger('own-handle-away-and-back')
logger.propagate = False
logger.handlers[:] = [handler]
entries = dict(vars(handler))
errors = []


def _log_from_thread(message):
    try:
        logger.warning(message)
    except BaseException as error:
        errors.append(error)


threads = {
    name: threading.Thread(target=_log_from_thread, args=(name,), daemon=True)
    for name in ('A', 'B')
}
previous = sys.stdout
away = sys.stdout = Away()
try:
    threads['A'].start()
    assert inside.wait(30), ('A never set its stream to stdout', errors)
    threads['B'].start()
    threads['B'].join(30)
    assert not threads['B'].is_alive(), 'B did not end while A waited'
finally:
    gate.set()
    for thread in threads.values():
        if thread.ident is not None:
            thread.join(30)
    sys.stdout = previous
assert not any(thread.is_alive() for thread in threads.values()), 'a thread did not end'
assert errors == [], errors
after = dict(vars(handler))
assert after.get('stream') is sys.stderr, ('the handler ends on', after.get('stream'))
assert set(after) == set(entries), (sorted(after), sorted(entries))
changed = [key for key, value in entries.items() if after[key] is not value]
assert not changed, changed
sys.stderr.write(away.getvalue())
"""
# On a terminal, A's writes on stderr collected and escaped once as a whole, then stdout's text:
# A's write there as written, since A set that stream itself, and B's call collected and escaped
# on it. On a pipe, every write as written.
_AWAY_AND_BACK_PTY = f"A1:{_VISIBLE}\\x0aA3:{_VISIBLE}\nA2:{_RAW}\nB:{_VISIBLE}\n"
_AWAY_AND_BACK_PIPE = f"A1:{_RAW}\nA3:{_RAW}\nA2:{_RAW}\nB:{_RAW}\n"


def test_overlapping_calls_restore_the_stream_that_an_own_handle_sets_away_and_back(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A call of a handler's own ``handle`` sets the handler's stream to another process stream
    with ``setStream``, and later back to the stream that ``setStream`` returned, while a second
    call of the same handler starts on the other stream and ends. After both calls the handler's
    stream is the one it started on, and its ``__dict__`` is as before. On a terminal the first
    call's writes on that stream are collected and escaped once as a whole, its write on the other
    stream prints as written, and the second call's collection goes to the other stream; on a
    pipe each write prints as written."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-away-and-back", _SETS_STREAM_AWAY_AND_BACK
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _AWAY_AND_BACK_PTY.encode(), pty_result
    assert pipe_result.stderr == _AWAY_AND_BACK_PIPE.encode(), pipe_result


# Pieces of the deferral cases below. _THREAD_HELPERS: the errors raised on a case's threads, and
# a named thread that notes what its target raises.
_THREAD_HELPERS = r"""
import threading

errors = []


def _started(name, target, *args):
    thread = threading.Thread(target=_noting, args=(target, *args), name=name, daemon=True)
    thread.start()
    return thread


def _noting(target, *args):
    try:
        target(*args)
    except BaseException as error:
        errors.append(error)
"""
# The process's stderr for a case: it keeps each write and passes it on to the real stream.
_RECORDING = r"""
class Recording:
    def __init__(self, target):
        self.target = target
        self.writes = []

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        self.writes.append(text)
        return self.target.write(text)

    def flush(self):
        self.target.flush()
"""
# A ForwardingLock whose release the thread named takeover signals: it sets released as it lets
# the lock go, once it has marked the TUI started. A case puts it in place of the deferral's lock
# with wrap_deferral_lock.
_SIGNALS_RELEASE = (
    _FORWARDING_LOCK
    + _WRAP_DEFERRAL_LOCK
    + r"""
released = threading.Event()


class SignalsRelease(ForwardingLock):
    def release(self):
        super().release()
        if threading.current_thread().name == 'takeover':
            released.set()
"""
)
# _log_once makes a handler root's only handler and logs one warning, NAME: and the fragment,
# beneath the TUI's console deferral with hold_now=False, before the TUI starts.
_LOG_ONCE = r"""
import concurrent.futures, copy, logging, sys
from pivot.cli import _run_common


def _log_once(handler, name):
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False):
            root.warning(name + ':' + RAW)
    finally:
        root.handlers[:] = saved
"""
# Each own handle below filters its record and gives it to the base handle, which filters it
# again. here: both on the logging thread.
_FILTERED_HERE = (
    _LOG_ONCE
    + r"""
class FiltersThenHandles(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(record)


_log_once(FiltersThenHandles(sys.stderr), 'here')
"""
)
# pooled: the base handle on a one-thread pool, waited for at most 30 seconds.
_FILTERED_THEN_POOLED = (
    _LOG_ONCE
    + r"""
pool = concurrent.futures.ThreadPoolExecutor(1)


class FiltersThenPools(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return pool.submit(super().handle, record).result(timeout=30)


try:
    _log_once(FiltersThenPools(sys.stderr), 'pooled')
finally:
    pool.shutdown(wait=True)
"""
)
# whole-on-pool: both filter runs on a one-thread pool, waited for at most 30 seconds.
_FILTERED_ON_POOL = (
    _LOG_ONCE
    + r"""
pool = concurrent.futures.ThreadPoolExecutor(1)


class FiltersOnPool(logging.StreamHandler):
    def _filter_then_handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(record)

    def handle(self, record):
        return pool.submit(self._filter_then_handle, record).result(timeout=30)


try:
    _log_once(FiltersOnPool(sys.stderr), 'whole-on-pool')
finally:
    pool.shutdown(wait=True)
"""
)
# replacing-filter: as here, behind a first filter that returns a copy of the record, which stands
# in for it (Python 3.12+), so each of the two filter runs sees a new copy.
_FILTERED_THROUGH_A_REPLACING_FILTER = (
    _LOG_ONCE
    + r"""
class ReplacesRecord(logging.Filter):
    def filter(self, record):
        return copy.copy(record)


class FiltersThenHandles(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(record)


handler = FiltersThenHandles(sys.stderr)
handler.addFilter(ReplacesRecord())
_log_once(handler, 'replaced')
"""
)
# copying-handle: the base handle is given a copy of the record that the filters passed.
_FILTERED_THEN_COPIED = (
    _LOG_ONCE
    + r"""
class CopiesThenHandles(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(copy.copy(record))


_log_once(CopiesThenHandles(sys.stderr), 'copied')
"""
)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param(_FILTERED_HERE, f"E:here:{_VISIBLE}\n", id="here"),
        pytest.param(_FILTERED_THEN_POOLED, f"E:pooled:{_VISIBLE}\n", id="pooled"),
        pytest.param(_FILTERED_ON_POOL, f"E:whole-on-pool:{_VISIBLE}\n", id="whole-on-pool"),
        pytest.param(
            _FILTERED_THROUGH_A_REPLACING_FILTER, f"E:replaced:{_VISIBLE}\n", id="replacing-filter"
        ),
        pytest.param(_FILTERED_THEN_COPIED, f"E:copied:{_VISIBLE}\n", id="copying-handle"),
    ),
)
def test_console_deferral_prints_a_warning_filtered_twice_in_its_call_once(
    terminal_probe_driver: terminal_probe.Probe, source: str, expected: str
) -> None:
    """Beneath the TUI's console deferral, before the TUI starts, an own ``handle`` filters its
    warning and gives it to the base ``handle``, which filters it again. A warning is marked
    printed only where logging's ``Handler.handle`` writes it, so the first filter run marks
    nothing and the second accepts it, whether it runs on the logging thread, on a pool thread
    that the call waits on, with the first one on that pool thread too, on a replacing filter's
    copy or on a copy that the ``handle`` makes: each prints its warning once, on a terminal and
    a pipe alike. Owner: ``_HoldWhileTuiRuns.mark_printed``, called from the slot that
    ``_own_emit.handle_record`` opens for each call."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-filtered-twice", source)

    probe_helpers._helper_assert_matching_pair(probe, root, expected.encode())


# Root's only handler, beneath the TUI's console deferral with hold_now=False; the process's
# stderr keeps each write, and the deferral's lock is a SignalsRelease. On the thread named first,
# the own handle's filters accept the record before takeover, then the handle waits until
# takeover has marked the TUI started and let the lock go, and gives the record to the base
# handle, which filters it again: super, the record; copy, a copy of it; pool, the record on a
# one-thread pool, waited for at most 30 seconds. Nothing prints before release.
_REFILTER_STEPS = (
    _THREAD_HELPERS
    + _RECORDING
    + _SIGNALS_RELEASE
    + r"""
import concurrent.futures, copy, logging, sys
from pivot.cli import _run_common

pool = concurrent.futures.ThreadPoolExecutor(1)
filtered = threading.Event()  # first's own filter run has accepted its record


def _filtered_before_takeover(handler, record):
    if not handler.filter(record):
        return False
    if threading.current_thread().name == 'first':
        filtered.set()
        assert released.wait(30), 'takeover never let the deferral lock go'
    return True


def _refiltered_after_takeover(handler_class):
    previous = sys.stderr
    sink = sys.stderr = Recording(previous)
    handler = handler_class(sink)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            wrap_deferral_lock(handler, SignalsRelease)
            threads = [_started('first', root.warning, 'refiltered:' + RAW)]
            try:
                assert filtered.wait(30), ('first never passed its own filter', errors)
                threads.append(_started('takeover', console.start_holding))
                for thread in threads:
                    thread.join(30)
            finally:
                released.set()
                for thread in threads:
                    thread.join(30)
            assert not any(thread.is_alive() for thread in threads), 'a thread did not end'
            assert errors == [], errors
            assert sink.writes == [], ('printed during the TUI', sink.writes)
    finally:
        root.handlers[:] = saved
        sys.stderr = previous
        pool.shutdown(wait=True)
"""
)
_REFILTERED_BY_SUPER = (
    _REFILTER_STEPS
    + r"""
class Refilters(logging.StreamHandler):
    def handle(self, record):
        if not _filtered_before_takeover(self, record):
            return False
        return super().handle(record)


_refiltered_after_takeover(Refilters)
"""
)
_REFILTERED_AS_A_COPY = (
    _REFILTER_STEPS
    + r"""
class Refilters(logging.StreamHandler):
    def handle(self, record):
        if not _filtered_before_takeover(self, record):
            return False
        return super().handle(copy.copy(record))


_refiltered_after_takeover(Refilters)
"""
)
_REFILTERED_ON_A_POOL = (
    _REFILTER_STEPS
    + r"""
class Refilters(logging.StreamHandler):
    def handle(self, record):
        if not _filtered_before_takeover(self, record):
            return False
        return pool.submit(super().handle, record).result(timeout=30)


_refiltered_after_takeover(Refilters)
"""
)
# The held record at release: the native line, on a terminal and a pipe alike.
_REFILTERED_LINE = f"E:refiltered:{_VISIBLE}\n"


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(_REFILTERED_BY_SUPER, id="super"),
        pytest.param(_REFILTERED_AS_A_COPY, id="copy"),
        pytest.param(_REFILTERED_ON_A_POOL, id="pool"),
    ),
)
def test_console_deferral_holds_a_warning_filtered_again_after_takeover_and_prints_it_once(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """Beneath the TUI's console deferral, an own ``handle``'s filters accept a warning before
    takeover, and the base ``handle`` filters it again after takeover has marked the TUI
    started, given the record, a copy of it, or the record on a pool thread: nothing was written
    before the TUI, so nothing was marked printed, the second filter run holds the warning, and
    it prints once, at release, on a terminal and a pipe alike. Owner:
    ``_HoldWhileTuiRuns.mark_printed``, which marks only a written warning, then
    ``_HoldWhileTuiRuns.release``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-refiltered", source)

    probe_helpers._helper_assert_matching_pair(probe, root, _REFILTERED_LINE.encode())


# Root's only handler, beneath the TUI's console deferral with hold_now=False, before the TUI
# starts: an own handle that puts the base handle's call for its record on a new thread, not yet
# started, and returns True at once; _ran starts and joins such a thread. _direct calls the base
# handle with a record equal to the logged one, outside every wrapped call. After the scenario,
# takeover runs and the deferral ends.
_SCHEDULING_STEPS = r"""
import contextvars, logging, sys, threading
from pivot.cli import _run_common

MESSAGE = 'scheduled:' + RAW
later = []  # each scheduled handling's thread, not yet started


class SchedulesHandling(logging.StreamHandler):
    def handle(self, record):
        later.append(_schedule(self, record))
        return True


def _ran(thread):
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), 'a handling did not end'


def _direct(handler):
    record = logging.makeLogRecord({'name': 'root', 'levelno': logging.WARNING, 'msg': MESSAGE})
    logging.StreamHandler.handle(handler, record)


def _in_deferral(scenario):
    handler = SchedulesHandling(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            scenario(root, handler)
            assert len(later) == 1, later
            console.start_holding()
    finally:
        root.handlers[:] = saved
"""
# copied-context: the scheduled handling runs in a copy of the wrapped call's context; then a
# direct handling runs on another thread.
_SCHEDULED_IN_A_COPIED_CONTEXT = (
    _SCHEDULING_STEPS
    + r"""
def _schedule(handler, record):
    context = contextvars.copy_context()
    handle = logging.StreamHandler.handle
    return threading.Thread(target=context.run, args=(handle, handler, record), daemon=True)


def _scenario(root, handler):
    root.warning(MESSAGE)
    _ran(later[0])
    _ran(threading.Thread(target=_direct, args=(handler,), daemon=True))


_in_deferral(_scenario)
"""
)
# direct-then-scheduled: a direct handling runs on the main thread; then the wrapped call
# schedules its handling of an equal warning, which runs on a new thread.
_SCHEDULED_AFTER_A_DIRECT_HANDLING = (
    _SCHEDULING_STEPS
    + r"""
def _schedule(handler, record):
    handle = logging.StreamHandler.handle
    return threading.Thread(target=handle, args=(handler, record), daemon=True)


def _scenario(root, handler):
    _direct(handler)
    root.warning(MESSAGE)
    _ran(later[0])


_in_deferral(_scenario)
"""
)
# filtered-then-scheduled: the own handle's filters pass the record on the logging thread
# before it schedules the base handle's call.
_SCHEDULED_AFTER_ITS_FILTERS = (
    _SCHEDULING_STEPS
    + r"""
def _schedule(handler, record):
    assert handler.filter(record), 'the filters rejected the record'
    handle = logging.StreamHandler.handle
    return threading.Thread(target=handle, args=(handler, record), daemon=True)


def _scenario(root, handler):
    root.warning(MESSAGE)
    _ran(later[0])


_in_deferral(_scenario)
"""
)
# The warning's native line once, before the TUI, on a terminal and a pipe alike.
_SCHEDULED_ONCE = f"E:scheduled:{_VISIBLE}\n"


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(_SCHEDULED_IN_A_COPIED_CONTEXT, id="copied-context"),
        pytest.param(_SCHEDULED_AFTER_A_DIRECT_HANDLING, id="direct-then-scheduled"),
        pytest.param(_SCHEDULED_AFTER_ITS_FILTERS, id="filtered-then-scheduled"),
    ),
)
def test_console_deferral_marks_a_scheduled_or_direct_handling_printed_where_it_writes(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """Beneath the TUI's console deferral, before the TUI starts, a warning is marked printed
    where logging's ``Handler.handle`` writes it, on whichever thread and in whichever context,
    whatever the own ``handle`` around it returns, so an own ``handle`` that schedules the base
    ``handle`` on another thread and returns true at once neither loses the warning nor prints
    it twice. (a) The scheduled handling, run in a copy of the call's context, prints, and a
    later direct handling of an equal record on another thread is a repeat. (b) A direct
    handling prints, and the wrapped call's scheduled handling of an equal warning is a repeat.
    (c) An own ``handle`` whose filters pass the record before it schedules the base ``handle``
    marks nothing itself, since its filter run is in no ``Handler.handle`` call, and the
    scheduled handling prints. Each prints the warning once, before the TUI, on a terminal and
    a pipe alike. Owner: ``_HoldWhileTuiRuns.mark_printed``, called from the slot that
    ``_own_emit.handle_record`` opens for each call."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-scheduled", source)

    probe_helpers._helper_assert_matching_pair(probe, root, _SCHEDULED_ONCE.encode())


# A plain StreamHandler, root's only handler, whose stream is the case's stderr, a Recording:
# _with_plain_handler runs a scenario with it.
_PLAIN_HANDLER_STEPS = (
    _RECORDING
    + r"""
import logging, sys
from pivot.cli import _run_common


def _with_plain_handler(scenario):
    previous = sys.stderr
    sink = sys.stderr = Recording(previous)
    handler = logging.StreamHandler(sink)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        scenario(root, handler, sink)
    finally:
        root.handlers[:] = saved
        sys.stderr = previous
"""
)
# late-filter: beneath the TUI's console deferral with hold_now=False, a filter added to the
# handler after the deferral attached drops the first record it sees, as a rate limiter or a gate
# not yet open might; then two equal warnings.
_DROPPED_BY_A_LATE_FILTER = (
    _PLAIN_HANDLER_STEPS
    + r"""
class DropsFirst(logging.Filter):
    def __init__(self):
        super().__init__()
        self.seen = 0

    def filter(self, record):
        self.seen += 1
        return self.seen > 1


def _scenario(root, handler, sink):
    with _run_common.defer_console_logging(hold_now=False):
        handler.addFilter(DropsFirst())
        root.warning('late:' + RAW)
        root.warning('late:' + RAW)


_with_plain_handler(_scenario)
"""
)
# nested-deferral: two console deferrals with hold_now=False, one inside the other; once the
# inner one's takeover has run, a warning is logged, which the inner one holds until it ends.
_HELD_BY_AN_INNER_DEFERRAL = (
    _PLAIN_HANDLER_STEPS
    + r"""
def _scenario(root, handler, sink):
    with _run_common.defer_console_logging(hold_now=False):
        with _run_common.defer_console_logging(hold_now=False) as inner:
            inner.start_holding()
            root.warning('nested:' + RAW)
            assert sink.writes == [], ('printed during the inner TUI', sink.writes)
        assert sink.writes != [], 'the inner release printed nothing'


_with_plain_handler(_scenario)
"""
)


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param(_DROPPED_BY_A_LATE_FILTER, f"E:late:{_VISIBLE}\n", id="late-filter"),
        pytest.param(_HELD_BY_AN_INNER_DEFERRAL, f"E:nested:{_VISIBLE}\n", id="nested-deferral"),
    ),
)
def test_console_deferral_prints_once_a_warning_whose_first_handling_did_not_print(
    terminal_probe_driver: terminal_probe.Probe, source: str, expected: str
) -> None:
    """On a plain root ``StreamHandler`` beneath the TUI's console deferral, a warning whose
    first handling the deferral accepted but that wrote nothing is not marked printed, so it
    still prints, once: (a) a filter added after the deferral attached drops the first of two
    equal warnings, and the second prints; (b) inside a nested deferral whose takeover has run,
    the inner deferral holds the warning, and it prints at the inner release, through the outer
    deferral, which had accepted it. On a terminal and a pipe alike. Owner:
    ``_HoldWhileTuiRuns.mark_printed``, called from the slot that ``_own_emit.handle_record``
    opens for each call."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "plain-handler-deferral-unprinted", source)

    probe_helpers._helper_assert_matching_pair(probe, root, expected.encode())


# Root's only handler, beneath the TUI's console deferral with hold_now=False; its deferral's lock
# is a SignalsRelease, and its formatter writes HD: and the message. An own handle gives the record
# to the base handle, which filters and writes it; on the thread named first, the handle then
# waits until takeover has marked the TUI started and let the lock go, and only then returns.
_SEQUENTIAL_STEPS = (
    _THREAD_HELPERS
    + _SIGNALS_RELEASE
    + r"""
import logging, sys
from pivot.cli import _run_common

MESSAGE = 'sequential:' + RAW
inside = threading.Event()  # first's call has written its record


class PassesThenWaits(logging.StreamHandler):
    def handle(self, record):
        handled = super().handle(record)
        if threading.current_thread().name == 'first':
            inside.set()
            assert released.wait(30), 'takeover never let the deferral lock go'
        return handled


def _in_deferral(scenario):
    handler = PassesThenWaits(sys.stderr)
    handler.setFormatter(logging.Formatter('HD:%(message)s'))
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            wrap_deferral_lock(handler, SignalsRelease)
            scenario(root, console)
            assert errors == [], errors
    finally:
        root.handlers[:] = saved
"""
)
# before-takeover: the warning, then an equal one, then takeover.
_EQUAL_BEFORE_TAKEOVER = (
    _SEQUENTIAL_STEPS
    + r"""
def _scenario(root, console):
    root.warning(MESSAGE)
    root.warning(MESSAGE)
    console.start_holding()


_in_deferral(_scenario)
"""
)
# across-takeover: first's call writes its record before takeover and returns after takeover's
# first phase; once takeover has returned, an equal warning is logged during the TUI.
_EQUAL_AFTER_A_CALL_ACROSS_TAKEOVER = (
    _SEQUENTIAL_STEPS
    + r"""
def _scenario(root, console):
    threads = [_started('first', root.warning, MESSAGE)]
    try:
        assert inside.wait(30), ('first never wrote its record', errors)
        threads.append(_started('takeover', console.start_holding))
        for thread in threads:
            thread.join(30)
    finally:
        released.set()
        for thread in threads:
            thread.join(30)
    assert not any(thread.is_alive() for thread in threads), 'a thread did not end'
    root.warning(MESSAGE)


_in_deferral(_scenario)
"""
)
# The warning's native line once, before the TUI, on a terminal and a pipe alike.
_SEQUENTIAL_LINE = f"HD:sequential:{_VISIBLE}\n"


@pytest.mark.parametrize(
    "source",
    (
        pytest.param(_EQUAL_BEFORE_TAKEOVER, id="before-takeover"),
        pytest.param(_EQUAL_AFTER_A_CALL_ACROSS_TAKEOVER, id="across-takeover"),
    ),
)
def test_console_deferral_prints_an_equal_warning_after_a_written_one_only_once(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """Beneath the TUI's console deferral, a warning that logging's ``Handler.handle`` writes is
    marked printed once its emit returns, so an equal warning after it does not print again:
    (a) logged again before takeover; (b) logged during the TUI, after a first call that wrote
    its warning before takeover returned only once takeover had marked the TUI started: the
    write is still marked, the equal warning is not held, and it does not print at release
    either. The warning prints once, before the TUI, on a terminal and a pipe alike. Owner:
    ``_HoldWhileTuiRuns.mark_printed``, called from ``_own_emit.handle_record``, beside
    ``_ConsoleDeferral.start_holding``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-sequential", source)

    probe_helpers._helper_assert_matching_pair(probe, root, _SEQUENTIAL_LINE.encode())


# Root's only handler, beneath the TUI's console deferral with hold_now=False: _in_deferral runs
# a scenario with it. _twice_then_in_the_tui's scenario logs a warning twice before takeover and
# once during the TUI. PassesThrough, an own handle, returns the base handle's answer; Redacts, a
# filter, returns a replacement record (Python 3.12+) with its secret redacted; Prefixing, a
# formatter, edits the record's msg in place as it formats it.
_MARKED_WHERE_WRITTEN = r"""
import copy, logging, sys
from pivot.cli import _run_common


def _in_deferral(handler, scenario):
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            scenario(root, console)
    finally:
        root.handlers[:] = saved


def _twice_then_in_the_tui(message):
    def scenario(root, console):
        root.warning(message)
        root.warning(message)
        console.start_holding()
        root.warning(message)

    return scenario


class PassesThrough(logging.StreamHandler):
    def handle(self, record):
        return super().handle(record)


class Redacts(logging.Filter):
    def filter(self, record):
        record = copy.copy(record)
        record.msg = str(record.msg).replace('secret', '***')
        return record


class Prefixing(logging.Formatter):
    def format(self, record):
        if not str(record.msg).startswith('[app] '):
            record.msg = '[app] ' + str(record.msg)
        return super().format(record)
"""
# file-only-then-console: an own filter drops a record marked file-only once the filter list has
# passed it, and an own handle returns True whatever the base handle did; a file-only warning,
# then an equal console one, then takeover. Nothing was written for the first, so nothing is
# marked, and the console warning prints once.
_DROPPED_AS_FILE_ONLY = (
    _MARKED_WHERE_WRITTEN
    + r"""
class DropsFileOnlyRecords(logging.StreamHandler):
    def filter(self, record):
        passed = super().filter(record)
        return passed if getattr(record, 'console', True) else False

    def handle(self, record):
        super().handle(record)
        return True


def _file_only_then_console(root, console):
    root.warning('w:' + RAW, extra={'console': False})
    root.warning('w:' + RAW)
    console.start_holding()


handler = DropsFileOnlyRecords(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _file_only_then_console)
"""
)
# redacting-filter, redacting-filter-own-handle: Redacts, added before the deferral attached, on a
# plain handler and on PassesThrough. The warning prints once, redacted, before the TUI, and
# nothing prints at release.
_REDACTED_BY_A_FILTER = r"""
handler.addFilter(Redacts())
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _twice_then_in_the_tui('token secret:' + RAW))
"""
_REDACTED_ON_A_PLAIN_HANDLER = (
    _MARKED_WHERE_WRITTEN
    + "\nhandler = logging.StreamHandler(sys.stderr)\n"
    + _REDACTED_BY_A_FILTER
)
_REDACTED_ON_AN_OWN_HANDLE = (
    _MARKED_WHERE_WRITTEN + "\nhandler = PassesThrough(sys.stderr)\n" + _REDACTED_BY_A_FILTER
)
# redacting-filter-after-attach: Redacts, added once the deferral has attached, so that it runs
# after the deferral's filter. The warning prints once, redacted, before the TUI, and nothing
# prints at release.
_REDACTED_AFTER_THE_DEFERRAL = (
    _MARKED_WHERE_WRITTEN
    + r"""
def _redacted_after_attach(root, console):
    handler.addFilter(Redacts())
    _twice_then_in_the_tui('token secret:' + RAW)(root, console)


handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _redacted_after_attach)
"""
)
# redacting-own-filter: an own filter runs the filter list, the deferral's filter included, then
# returns Redacts' copy. The warning prints once, redacted, before the TUI, and nothing prints at
# release.
_REDACTED_BY_AN_OWN_FILTER = (
    _MARKED_WHERE_WRITTEN
    + r"""
class RedactsAfterItsFilters(logging.StreamHandler):
    def filter(self, record):
        if not super().filter(record):
            return False
        return Redacts().filter(record)


handler = RedactsAfterItsFilters(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _twice_then_in_the_tui('token secret:' + RAW))
"""
)
# tagging-own-filter: an own filter runs the filter list, then edits the message in place. The
# warning prints once, tagged [console], before the TUI, and nothing prints at release.
_TAGGED_BY_AN_OWN_FILTER = (
    _MARKED_WHERE_WRITTEN
    + r"""
class TagsAfterItsFilters(logging.StreamHandler):
    def filter(self, record):
        if not super().filter(record):
            return False
        if not str(record.msg).startswith('[console] '):
            record.msg = '[console] ' + str(record.msg)
        return True


handler = TagsAfterItsFilters(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _twice_then_in_the_tui('tagged:' + RAW))
"""
)
# tagging-filter-after-attach: a filter, added once the deferral has attached, that edits the
# message in place. The warning prints once, tagged [later], before the TUI, and nothing prints
# at release.
_TAGGED_AFTER_THE_DEFERRAL = (
    _MARKED_WHERE_WRITTEN
    + r"""
class TagsInPlace(logging.Filter):
    def filter(self, record):
        if not str(record.msg).startswith('[later] '):
            record.msg = '[later] ' + str(record.msg)
        return True


def _tagged_after_attach(root, console):
    handler.addFilter(TagsInPlace())
    _twice_then_in_the_tui('tagged:' + RAW)(root, console)


handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _tagged_after_attach)
"""
)
# prefixing-own-filter: an own filter runs the filter list, then returns a copy prefixed with
# [x] ; W:, then [x] W:, a different warning, then takeover. Both print, each as its copy:
# [x] W: and [x] [x] W:.
_PREFIXED_BY_AN_OWN_FILTER = (
    _MARKED_WHERE_WRITTEN
    + r"""
class PrefixesAfterItsFilters(logging.StreamHandler):
    def filter(self, record):
        if not super().filter(record):
            return False
        replaced = copy.copy(record)
        replaced.msg = '[x] ' + str(replaced.msg)
        return replaced


def _plain_then_prefixed(root, console):
    root.warning('W:' + RAW)
    root.warning('[x] W:' + RAW)
    console.start_holding()


handler = PrefixesAfterItsFilters(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _plain_then_prefixed)
"""
)
# returns-none: an own handle that gives the record to the base handle and returns nothing. The
# warning prints once, before the TUI, and nothing prints at release.
_RETURNS_NONE = (
    _MARKED_WHERE_WRITTEN
    + r"""
class ReturnsNothing(logging.StreamHandler):
    def handle(self, record):
        super().handle(record)


handler = ReturnsNothing(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _twice_then_in_the_tui('none:' + RAW))
"""
)
# mutating-formatter, mutating-formatter-own-handle: Prefixing on a plain handler and on
# PassesThrough. The warning prints once, prefixed [app], before the TUI, and nothing prints at
# release.
_PREFIXED_BY_THE_FORMATTER = r"""
handler.setFormatter(Prefixing('E:%(message)s'))
_in_deferral(handler, _twice_then_in_the_tui('prefixed:' + RAW))
"""
_PREFIXED_ON_A_PLAIN_HANDLER = (
    _MARKED_WHERE_WRITTEN
    + "\nhandler = logging.StreamHandler(sys.stderr)\n"
    + _PREFIXED_BY_THE_FORMATTER
)
_PREFIXED_ON_AN_OWN_HANDLE = (
    _MARKED_WHERE_WRITTEN + "\nhandler = PassesThrough(sys.stderr)\n" + _PREFIXED_BY_THE_FORMATTER
)
# emit-raises: an own emit raises before it writes on its first call, then lets the base emit
# write; the warning that raised, then an equal one, then takeover. The warning that raised is
# not marked, so the equal one prints, once.
_RAISED_IN_EMIT = (
    _MARKED_WHERE_WRITTEN
    + r"""
class RaisesOnce(logging.StreamHandler):
    raised = False

    def emit(self, record):
        if not RaisesOnce.raised:
            RaisesOnce.raised = True
            raise OSError('the first write failed')
        super().emit(record)


def _raises_then_prints(root, console):
    try:
        root.warning('raised:' + RAW)
    except OSError:
        pass
    else:
        raise AssertionError('the first emit did not raise')
    root.warning('raised:' + RAW)
    console.start_holding()


handler = RaisesOnce(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _raises_then_prints)
"""
)
# The case's stderr, FailsOnce: once fail(name) has armed it, the next write or flush raises, as a
# full non-blocking pipe can; every other call passes on to the real stream. _reported_aside makes
# a handler's handleError write Python's logging error report to report instead of stderr.
# _on_failing_stderr makes the handler on that stream and runs a scenario with it beneath the
# deferral; _fails_once_then_twice's scenario arms the failure, logs W: twice and takes over,
# then checks how many logging error reports were written.
_FAILING_STDERR = r"""
import io

report = io.StringIO()


class FailsOnce:
    def __init__(self, target):
        self.target = target
        self.failing = None

    def fail(self, name):
        self.failing = name

    def isatty(self):
        return self.target.isatty()

    def _passed_on(self, name, *args):
        if self.failing == name:
            self.failing = None
            raise BlockingIOError(11, 'Resource temporarily unavailable')
        return getattr(self.target, name)(*args)

    def write(self, text):
        return self._passed_on('write', text)

    def flush(self):
        return self._passed_on('flush')


def _reported_aside(handler):
    handle_error = handler.handleError

    def handle_error_aside(record):
        saved = sys.stderr
        sys.stderr = report
        try:
            handle_error(record)
        finally:
            sys.stderr = saved

    handler.handleError = handle_error_aside
    return handler


def _on_failing_stderr(make_handler, scenario):
    previous = sys.stderr
    sink = sys.stderr = FailsOnce(previous)
    try:
        handler = make_handler(sink)
        handler.setFormatter(logging.Formatter('E:%(message)s'))
        _in_deferral(handler, lambda root, console: scenario(root, console, sink))
    finally:
        sys.stderr = previous


def _fails_once_then_twice(name, reports):
    def scenario(root, console, sink):
        sink.fail(name)
        root.warning('W:' + RAW)
        root.warning('W:' + RAW)
        console.start_holding()
        assert report.getvalue().count('--- Logging error ---') == reports, report.getvalue()

    return scenario
"""
# failed-write: a plain handler's first write fails, so logging's emit hands the failure to
# handleError; the warning whose write failed, then an equal one, then takeover, then an equal
# one during the TUI. The failed warning is not marked: the equal one prints, once, before the
# TUI, and the logging error report goes aside.
_FAILED_WRITE = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
def _fails_then_prints(root, console, sink):
    sink.fail('write')
    root.warning('transient:' + RAW)
    assert report.getvalue().startswith('--- Logging error ---\n'), report.getvalue()
    assert 'BlockingIOError: [Errno 11] Resource temporarily unavailable' in report.getvalue()
    _twice_then_in_the_tui('transient:' + RAW)(root, console)


_on_failing_stderr(lambda sink: _reported_aside(logging.StreamHandler(sink)), _fails_then_prints)
"""
)
# tqdm-emit-write-fails: an own emit, as tqdm's logging handler has, writes to its stream, flushes
# and hands a failure to handleError itself; the first write to the case's stderr fails. On a
# terminal the call is collected and its collected final write fails: nothing is marked, and the
# equal warning prints once. On a pipe it writes directly and hands its own failure to
# handleError, which is taken as written: the equal warning is a repeat, and nothing prints. One
# logging error report goes aside.
_TQDM_EMIT_WRITE_FAILS = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
class WritesLikeTqdm(logging.StreamHandler):
    def emit(self, record):
        try:
            self.stream.write(self.format(record) + '\n')
            self.flush()
        except Exception:
            self.handleError(record)


_on_failing_stderr(
    lambda sink: _reported_aside(WritesLikeTqdm(sink)), _fails_once_then_twice('write', 1)
)
"""
)
# base-handle-write-fails: PassesThrough, an own handle that hands the record to the base handle;
# the first write to the case's stderr fails: the collected call's final write on a terminal, the
# native write on a pipe. Nothing is marked, the equal warning prints once, and one logging error
# report goes aside.
_BASE_HANDLE_WRITE_FAILS = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
_on_failing_stderr(
    lambda sink: _reported_aside(PassesThrough(sink)), _fails_once_then_twice('write', 1)
)
"""
)
# swallowing-handle-error: a plain emit with an own handleError that reports nothing; the first
# write to the case's stderr fails. Nothing is marked, the equal warning prints once, and no
# logging error report is written.
_SWALLOWED_WRITE_FAILURE = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
class SwallowsErrors(logging.StreamHandler):
    def handleError(self, record):
        pass


_on_failing_stderr(SwallowsErrors, _fails_once_then_twice('write', 0))
"""
)
# flush-fails: a plain handler whose first flush fails once its write has gone through. The
# warning is marked: it prints once, the equal one is a repeat, and one logging error report goes
# aside.
_FLUSH_FAILS = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
_on_failing_stderr(
    lambda sink: _reported_aside(logging.StreamHandler(sink)), _fails_once_then_twice('flush', 1)
)
"""
)
# nested-notes: an own handle that runs its filters and then hands the record to the base handle,
# and an own filter that, once the filter list has passed W:, logs note N through root, the next
# N each time, except while it is logging one: the own handle's filter run and logging's
# Handler.handle each log one. Each nested call notes into its own slot, so W:, logged twice
# before takeover and once during the TUI, prints once, after notes 1 and 2, collected with them
# on a terminal.
_NOTES_LOGGED_BY_AN_OWN_FILTER = (
    _MARKED_WHERE_WRITTEN
    + r"""
import itertools


class FiltersThenLogsNotes(logging.StreamHandler):
    notes = itertools.count(1)
    busy = False

    def handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(record)

    def filter(self, record):
        passed = super().filter(record)
        if passed and record.getMessage() == 'W:' + RAW and not FiltersThenLogsNotes.busy:
            FiltersThenLogsNotes.busy = True
            try:
                logging.getLogger().warning('note %d', next(FiltersThenLogsNotes.notes))
            finally:
                FiltersThenLogsNotes.busy = False
        return passed


handler = FiltersThenLogsNotes(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _twice_then_in_the_tui('W:' + RAW))
"""
)
# nested-declined: as nested-notes, but the nested record is X:, marked skip, which the own handle
# declines once its filters have passed it; W:, then X: unmarked, then takeover. The declined X:
# is not marked, so W: prints, and the X: logged later prints too.
_NESTED_RECORD_DECLINED = (
    _MARKED_WHERE_WRITTEN
    + r"""
class DeclinesANestedRecord(logging.StreamHandler):
    busy = False

    def handle(self, record):
        if not self.filter(record):
            return False
        if getattr(record, 'skip', False):
            return False
        return super().handle(record)

    def filter(self, record):
        passed = super().filter(record)
        if passed and record.getMessage() == 'W:' + RAW and not DeclinesANestedRecord.busy:
            DeclinesANestedRecord.busy = True
            try:
                logging.getLogger().warning('X:' + RAW, extra={'skip': True})
            finally:
                DeclinesANestedRecord.busy = False
        return passed


def _w_then_x(root, console):
    root.warning('W:' + RAW)
    root.warning('X:' + RAW)
    console.start_holding()


handler = DeclinesANestedRecord(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _w_then_x)
"""
)
# scheduled-final-write-fails: an own handle, whose stream is its class's property, starts the
# base handle on a worker thread in a copy of its context and returns. On a terminal, where the
# call collects, the first call is forced so that the worker's write is in the collection before
# the call ends: the own handle returns only once the worker, inside its emit, which joined the
# call, has written and reached its flush, so the worker's mark is held with the collection, or,
# if the worker leaves only after the call has ended, with the joined writers' late marks. The
# call's final write, the first write to the case's stderr after it is armed, fails, and the mark
# is dropped either way. Then W: is logged again, unforced. Each worker is joined. On a pipe the
# worker's own write fails. Either way nothing is marked, so the second W: prints, once, and one
# logging error report goes aside.
_SCHEDULED_FINAL_WRITE_FAILS = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
import contextvars, threading

errors = []
in_flush = threading.Event()  # the forced call's worker has written and is in its flush


class SchedulesItsBaseHandle(logging.StreamHandler):
    forced = sys.stderr.isatty()
    worker = None

    @property
    def stream(self):
        return self.__dict__['real_stream']

    @stream.setter
    def stream(self, value):
        self.__dict__['real_stream'] = value

    def handle(self, record):
        context = contextvars.copy_context()
        self.worker = threading.Thread(target=context.run, args=(super().handle, record), daemon=True)
        self.worker.start()
        if self.forced:
            if not in_flush.wait(30):
                errors.append('the worker never reached its flush')
        return True

    def flush(self):
        super().flush()
        if self.forced and threading.current_thread() is self.worker:
            in_flush.set()


def _joined(handler):
    handler.worker.join(30)
    assert not handler.worker.is_alive(), 'a worker did not end'


def _scheduled_then_logged(root, console, sink):
    handler = root.handlers[0]
    sink.fail('write')
    root.warning('W:' + RAW)
    _joined(handler)
    handler.forced = False
    root.warning('W:' + RAW)
    _joined(handler)
    console.start_holding()
    assert errors == [], errors
    assert report.getvalue().count('--- Logging error ---') == 1, report.getvalue()


_on_failing_stderr(
    lambda sink: _reported_aside(SchedulesItsBaseHandle(sink)), _scheduled_then_logged
)
"""
)
# nested-final-write-fails: PassesThrough handles W: itself, outside every route call, with a
# formatter that, the first time it formats, logs inner: through root before it formats W:; that
# nested route call's write, the first to the case's stderr after it is armed, fails. Then W: is
# logged again. The nested failure stays in the nested call's slot: the outer W: is marked and the
# equal one is a repeat, so W: prints once, and one logging error report goes aside.
# LogsInnerOnFirstFormat is no native formatter: its line shows escaped on a terminal and as
# written on a pipe.
_NESTED_FINAL_WRITE_FAILS = (
    _MARKED_WHERE_WRITTEN
    + _FAILING_STDERR
    + r"""
class LogsInnerOnFirstFormat(logging.Formatter):
    logged = False

    def format(self, record):
        if not self.logged:
            self.logged = True
            logging.getLogger().warning('inner:' + RAW)
        return super().format(record)


def _handled_then_logged(root, console, sink):
    handler = root.handlers[0]
    handler.setFormatter(LogsInnerOnFirstFormat('E:%(message)s'))
    record = root.makeRecord('root', logging.WARNING, 'pipeline.py', 1, 'W:' + RAW, (), None)
    sink.fail('write')
    handler.handle(record)
    root.warning('W:' + RAW)
    console.start_holding()
    assert report.getvalue().count('--- Logging error ---') == 1, report.getvalue()


_on_failing_stderr(lambda sink: _reported_aside(PassesThrough(sink)), _handled_then_logged)
"""
)
# silent-emit: an own emit returns without writing on its first call, then lets the base emit
# write; the warning, an equal one, then another warning, then takeover. The silent emit is taken
# as written: the equal warning is a repeat, and only the other warning prints.
_SILENT_IN_EMIT = (
    _MARKED_WHERE_WRITTEN
    + r"""
class SilentOnce(logging.StreamHandler):
    silenced = False

    def emit(self, record):
        if not SilentOnce.silenced:
            SilentOnce.silenced = True
            return
        super().emit(record)


def _silent_then_another(root, console):
    root.warning('silent:' + RAW)
    root.warning('silent:' + RAW)
    root.warning('after:' + RAW)
    console.start_holding()


handler = SilentOnce(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
_in_deferral(handler, _silent_then_another)
"""
)
# Each printed warning once, in the order logged: the native line, on a terminal and a pipe
# alike, except that Prefixing and LogsInnerOnFirstFormat, no native formatters, show their line
# escaped on a terminal and as written on a pipe.
_MARKED_W_LINE = f"E:w:{_VISIBLE}\n"
_MARKED_REDACTED_LINE = f"E:token ***:{_VISIBLE}\n"
_MARKED_CONSOLE_TAGGED_LINE = f"E:[console] tagged:{_VISIBLE}\n"
_MARKED_LATER_TAGGED_LINE = f"E:[later] tagged:{_VISIBLE}\n"
_MARKED_X_PREFIXED_LINES = f"E:[x] W:{_VISIBLE}\nE:[x] [x] W:{_VISIBLE}\n"
_MARKED_NONE_LINE = f"E:none:{_VISIBLE}\n"
_MARKED_PREFIXED_PTY = f"E:[app] prefixed:{_VISIBLE}\n"
_MARKED_PREFIXED_PIPE = f"E:[app] prefixed:{_RAW}\n"
_MARKED_RAISED_LINE = f"E:raised:{_VISIBLE}\n"
_MARKED_TRANSIENT_LINE = f"E:transient:{_VISIBLE}\n"
_MARKED_AFTER_LINE = f"E:after:{_VISIBLE}\n"
_MARKED_W_ONCE = f"E:W:{_VISIBLE}\n"
_MARKED_W_ONCE_PIPE = f"E:W:{_RAW}\n"
_MARKED_NOTES_PTY = f"E:note 1\\x0aE:note 2\\x0aE:W:{_VISIBLE}\n"
_MARKED_NOTES_PIPE = f"E:note 1\nE:note 2\nE:W:{_VISIBLE}\n"
_MARKED_W_THEN_X = f"E:W:{_VISIBLE}\nE:X:{_VISIBLE}\n"


@pytest.mark.parametrize(
    ("source", "expected_pty", "expected_pipe"),
    (
        pytest.param(
            _DROPPED_AS_FILE_ONLY, _MARKED_W_LINE, _MARKED_W_LINE, id="file-only-then-console"
        ),
        pytest.param(
            _REDACTED_ON_A_PLAIN_HANDLER,
            _MARKED_REDACTED_LINE,
            _MARKED_REDACTED_LINE,
            id="redacting-filter",
        ),
        pytest.param(
            _REDACTED_ON_AN_OWN_HANDLE,
            _MARKED_REDACTED_LINE,
            _MARKED_REDACTED_LINE,
            id="redacting-filter-own-handle",
        ),
        pytest.param(
            _REDACTED_AFTER_THE_DEFERRAL,
            _MARKED_REDACTED_LINE,
            _MARKED_REDACTED_LINE,
            id="redacting-filter-after-attach",
        ),
        pytest.param(
            _REDACTED_BY_AN_OWN_FILTER,
            _MARKED_REDACTED_LINE,
            _MARKED_REDACTED_LINE,
            id="redacting-own-filter",
        ),
        pytest.param(
            _TAGGED_BY_AN_OWN_FILTER,
            _MARKED_CONSOLE_TAGGED_LINE,
            _MARKED_CONSOLE_TAGGED_LINE,
            id="tagging-own-filter",
        ),
        pytest.param(
            _TAGGED_AFTER_THE_DEFERRAL,
            _MARKED_LATER_TAGGED_LINE,
            _MARKED_LATER_TAGGED_LINE,
            id="tagging-filter-after-attach",
        ),
        pytest.param(
            _PREFIXED_BY_AN_OWN_FILTER,
            _MARKED_X_PREFIXED_LINES,
            _MARKED_X_PREFIXED_LINES,
            id="prefixing-own-filter",
        ),
        pytest.param(_RETURNS_NONE, _MARKED_NONE_LINE, _MARKED_NONE_LINE, id="returns-none"),
        pytest.param(
            _PREFIXED_ON_A_PLAIN_HANDLER,
            _MARKED_PREFIXED_PTY,
            _MARKED_PREFIXED_PIPE,
            id="mutating-formatter",
        ),
        pytest.param(
            _PREFIXED_ON_AN_OWN_HANDLE,
            _MARKED_PREFIXED_PTY,
            _MARKED_PREFIXED_PIPE,
            id="mutating-formatter-own-handle",
        ),
        pytest.param(_RAISED_IN_EMIT, _MARKED_RAISED_LINE, _MARKED_RAISED_LINE, id="emit-raises"),
        pytest.param(
            _FAILED_WRITE, _MARKED_TRANSIENT_LINE, _MARKED_TRANSIENT_LINE, id="failed-write"
        ),
        pytest.param(_SILENT_IN_EMIT, _MARKED_AFTER_LINE, _MARKED_AFTER_LINE, id="silent-emit"),
        pytest.param(_TQDM_EMIT_WRITE_FAILS, _MARKED_W_ONCE, "", id="tqdm-emit-write-fails"),
        pytest.param(
            _BASE_HANDLE_WRITE_FAILS, _MARKED_W_ONCE, _MARKED_W_ONCE, id="base-handle-write-fails"
        ),
        pytest.param(
            _SWALLOWED_WRITE_FAILURE,
            _MARKED_W_ONCE,
            _MARKED_W_ONCE,
            id="swallowing-handle-error",
        ),
        pytest.param(_FLUSH_FAILS, _MARKED_W_ONCE, _MARKED_W_ONCE, id="flush-fails"),
        pytest.param(
            _NOTES_LOGGED_BY_AN_OWN_FILTER,
            _MARKED_NOTES_PTY,
            _MARKED_NOTES_PIPE,
            id="nested-notes",
        ),
        pytest.param(
            _NESTED_RECORD_DECLINED, _MARKED_W_THEN_X, _MARKED_W_THEN_X, id="nested-declined"
        ),
        pytest.param(
            _SCHEDULED_FINAL_WRITE_FAILS,
            _MARKED_W_ONCE,
            _MARKED_W_ONCE,
            id="scheduled-final-write-fails",
        ),
        pytest.param(
            _NESTED_FINAL_WRITE_FAILS,
            _MARKED_W_ONCE,
            _MARKED_W_ONCE_PIPE,
            id="nested-final-write-fails",
        ),
    ),
)
def test_console_deferral_marks_printed_the_warning_that_logging_writes(
    terminal_probe_driver: terminal_probe.Probe, source: str, expected_pty: str, expected_pipe: str
) -> None:
    """Beneath the TUI's console deferral, logging's ``Handler.handle``, Pivot's hook, opens a
    slot for each call, in which the deferral's filter notes the key that it compared and
    passed; once the write has gone through, that key is marked printed, whatever the record
    became after the filter and whatever the ``handle`` around it returns. The comment above
    each case's source names its id, what it logs and what prints. Owner:
    ``_HoldWhileTuiRuns.mark_printed``, called from the slot that ``_own_emit.handle_record``
    opens, where ``_own_emit.note_passed`` notes the filter's key and
    ``_own_emit._mark_written`` marks it; ``_own_emit.note_write_failed``, from
    ``cli._emit_record`` and ``_own_emit._StreamCollector.finish``, notes a failed write;
    ``_StreamCollector.mark_after_write`` holds a mark until the text holding it is written,
    by the call's final write, which ``_own_emit._emit_collected`` starts with no lock of the
    handler's, or behind it;
    ``_own_emit.hidden_write_call``, from ``_HoldWhileTuiRuns.handle_with`` and
    ``_own_emit._dispatch_handle``, keeps a nested call's notes and failures out of an outer
    call's slot."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "deferral-marked-where-written", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


# Root's only handler, beneath the TUI's console deferral with hold_now=False, before the TUI.
# in-flight: two calls of an own handle that gives its record to the base handle log equal
# warnings; a filter added after the deferral's makes the call on the thread named first wait,
# past the deferral's filter, until the call on the thread named second has written its warning.
_TWO_CALLS_IN_FLIGHT = (
    _THREAD_HELPERS
    + r"""
import logging, sys
from pivot.cli import _run_common

MESSAGE = 'same:' + RAW
inside = threading.Event()  # first's record has passed the deferral's filter
written = threading.Event()  # second's call has written its warning


class WaitsAfterTheDeferral(logging.Filter):
    def filter(self, record):
        if threading.current_thread().name == 'first':
            inside.set()
            if not written.wait(30):
                errors.append('second never wrote its warning')
        return True


class PassesThrough(logging.StreamHandler):
    def handle(self, record):
        return super().handle(record)


handler = PassesThrough(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [handler]
try:
    with _run_common.defer_console_logging(hold_now=False):
        handler.addFilter(WaitsAfterTheDeferral())
        threads = [_started('first', root.warning, MESSAGE)]
        try:
            assert inside.wait(30), ("first's record never passed the deferral's filter", errors)
            threads.append(_started('second', root.warning, MESSAGE))
            threads[1].join(30)
            assert not threads[1].is_alive(), 'second did not end while first waited'
        finally:
            written.set()
            for thread in threads:
                thread.join(30)
        assert not any(thread.is_alive() for thread in threads), 'a call did not end'
        assert errors == [], errors
finally:
    root.handlers[:] = saved
"""
)
# written-by-the-handle: an own handle writes W: and the message to its stream itself once its
# filters pass the record, with no Handler.handle; the warning is logged twice.
_WRITTEN_BY_THE_HANDLE = r"""
import logging, sys
from pivot.cli import _run_common


class WritesItself(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        self.stream.write('W:' + record.getMessage() + '\n')
        return True


root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [WritesItself(sys.stderr)]
try:
    with _run_common.defer_console_logging(hold_now=False):
        root.warning('self:' + RAW)
        root.warning('self:' + RAW)
finally:
    root.handlers[:] = saved
"""
# in-flight: the native line twice, on a terminal and a pipe alike. written-by-the-handle: the
# handle's write twice, collected and escaped on a terminal, as written on a pipe.
_IN_FLIGHT_TWICE = f"E:same:{_VISIBLE}\nE:same:{_VISIBLE}\n"


@pytest.mark.parametrize(
    ("source", "expected_pty", "expected_pipe"),
    (
        pytest.param(_TWO_CALLS_IN_FLIGHT, _IN_FLIGHT_TWICE, _IN_FLIGHT_TWICE, id="in-flight"),
        pytest.param(
            _WRITTEN_BY_THE_HANDLE,
            f"W:self:{_VISIBLE}\nW:self:{_VISIBLE}\n",
            f"W:self:{_RAW}\nW:self:{_RAW}\n",
            id="written-by-the-handle",
        ),
    ),
)
def test_console_deferral_prints_each_of_its_two_named_repeats_twice(
    terminal_probe_driver: terminal_probe.Probe, source: str, expected_pty: str, expected_pipe: str
) -> None:
    """The two repeats that the TUI's console deferral keeps, before the TUI starts. (1) Two
    calls of an own ``handle`` in flight at once, both past the deferral's filter before either
    writes, each print an equal warning: the native line twice, on a terminal and a pipe alike.
    (2) A warning that an own ``handle`` writes to its stream itself, without logging's
    ``Handler.handle``, is not marked printed, so logged twice it prints twice: collected and
    escaped on a terminal, as written on a pipe. Owner: ``_HoldWhileTuiRuns.mark_printed``,
    called only from the slot that ``_own_emit.handle_record`` opens once that call has
    written."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-repeats", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


# A handler on a logger of its own, whose stream is the case's stderr, Gated. The call on the
# thread named decider reads the stream that decides the call; the first time decider asks the
# stream's isatty, it waits to be let go, which happens once the thread named setter has called
# setStream with an io.StringIO and returned. Decider's own handle then waits at the gate; a third
# thread logs C: and ends, and the gate opens. Then the handler's stream is the new one, and the
# main thread writes "-- new stream:" and the new stream's text to stderr as written.
_SET_WHILE_DECIDING = r"""
import io, logging, sys, threading

errors = []


class Gated:
    # The process's stderr for the case: it passes each write and flush on to the real stream.
    def __init__(self, target):
        self.target = target
        self.asked = threading.Event()
        self.let_go = threading.Event()

    def isatty(self):
        if threading.current_thread().name == 'decider' and not self.asked.is_set():
            self.asked.set()
            if not self.let_go.wait(60):
                errors.append('the decider was never let go')
        return self.target.isatty()

    def write(self, text):
        return self.target.write(text)

    def flush(self):
        self.target.flush()


inside = threading.Event()  # decider's own handle runs
gate = threading.Event()  # lets decider's own handle return


class WaitsWhenDeciding(logging.StreamHandler):
    # An own handle: decider's call waits at the gate; any other call goes to the base handle.
    def handle(self, record):
        if threading.current_thread().name == 'decider':
            inside.set()
            assert gate.wait(60), 'the gate was never opened'
            return True
        return super().handle(record)


def _started(name, target, *args):
    thread = threading.Thread(target=target, args=args, name=name, daemon=True)
    thread.start()
    return thread


def _log(message):
    try:
        logger.warning(message)
    except BaseException as error:
        errors.append(error)


def _set_stream(stream):
    try:
        handler.setStream(stream)
    except BaseException as error:
        errors.append(error)


previous = sys.stderr
gated = sys.stderr = Gated(previous)
log_file = io.StringIO()
threads = {}
try:
    handler = WaitsWhenDeciding(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-set-while-deciding')
    logger.propagate = False
    logger.handlers[:] = [handler]
    try:
        threads['decider'] = _started('decider', _log, 'D')
        assert gated.asked.wait(30), ('the decider never asked its stream', errors)
        threads['setter'] = _started('setter', _set_stream, log_file)
        threads['setter'].join(30)
        assert not threads['setter'].is_alive(), 'setStream did not return'
        gated.let_go.set()
        assert inside.wait(30), ("the decider's own handle never ran", errors)
        threads['third'] = _started('third', _log, 'C:' + RAW)
        threads['third'].join(30)
        assert not threads['third'].is_alive(), 'the third call did not end'
    finally:
        gated.let_go.set()
        gate.set()
        for thread in threads.values():
            thread.join(30)
finally:
    sys.stderr = previous
assert not any(thread.is_alive() for thread in threads.values()), 'a thread did not end'
assert errors == [], errors
assert vars(handler)['stream'] is log_file, ('the handler ends on', vars(handler)['stream'])
sys.stderr.write('-- new stream:\n' + log_file.getvalue())
"""
# On a terminal the third call's line goes to the stream that the decider's call read, the case's
# stderr, escaped once, and the new stream holds nothing. On a pipe it goes to the new stream,
# the formatter's text as written, since that stream is no process stream.
_SET_WHILE_DECIDING_PTY = f"E:C:{_VISIBLE}\n-- new stream:\n"
_SET_WHILE_DECIDING_PIPE = f"-- new stream:\nE:C:{_RAW}\n"


def test_set_stream_while_an_own_handle_call_decides_leaves_the_call_on_the_stream_it_read(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A call of a handler's own ``handle`` reads the stream that decides it and asks its
    ``isatty`` with no lock, as logging takes none outside ``Handler.handle``, so a
    ``setStream`` from another thread made meanwhile is one of the cases outside the output rule.
    On a terminal the call's stand-in stands for the stream that it read: a record that a third
    thread logs while the call runs goes to that stream, escaped once, and the new stream gets
    nothing; once the call has ended, the handler's stream is the new one. On a pipe the call
    runs unchanged, and the third record goes to the new stream as written. Owner:
    ``_own_emit._collect_call`` and ``_own_emit._swap_stream_attribute``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-set-while-deciding", _SET_WHILE_DECIDING
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _SET_WHILE_DECIDING_PTY.encode(), pty_result
    assert pipe_result.stderr == _SET_WHILE_DECIDING_PIPE.encode(), pipe_result


# An own handle, no emit of its own, that starts the base handle on a thread named worker, in a
# copy of its context, writes A: to its stream and returns; the worker first waits at the gate.
# Two seams let the worker go first once the own handle has returned, where a preemption at a
# collecting call's end could let it in: the case's stderr, StopsTheFinalWrite, at the write of
# A:, on a terminal the call's final write; and the handler's lock, a LetsTheWorkerFirst, the
# first time a thread other than the worker tries it with the handler's own stream back in place,
# as a product that ends the call under that lock does. Whichever comes first opens the gate and
# waits up to 30 seconds for the worker to end. _stand_in_gone, from the stream kind, reads in
# the instance's or the class's __dict__ whether the handler's own stream is back.
_SCHEDULING_HANDLE = (
    _FORWARDING_LOCK
    + r"""
import contextvars, logging, sys, threading

TERMINAL = sys.stderr.isatty()
errors = []
armed = threading.Event()  # the own handle has started its worker and is about to return
gate = threading.Event()  # lets the worker give the record to the base handle


def _let_the_worker_go_first():
    if armed.is_set():
        armed.clear()
        gate.set()
        handler.worker.join(30)


class StopsTheFinalWrite:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text.startswith('A:'):
            _let_the_worker_go_first()
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class SchedulesItsBaseHandle(logging.StreamHandler):
    worker = None

    def handle(self, record):
        context = contextvars.copy_context()
        self.worker = threading.Thread(
            target=context.run, args=(self._after_the_gate, record), name='worker', daemon=True
        )
        self.worker.start()
        self.stream.write('A:\n')
        armed.set()
        return True

    def _after_the_gate(self, record):
        if not gate.wait(30):
            errors.append('the gate was never opened')
        super().handle(record)


class LetsTheWorkerFirst(ForwardingLock):
    def acquire(self):
        if threading.current_thread().name != 'worker' and _stand_in_gone():
            _let_the_worker_go_first()
        return super().acquire()
"""
)
# Scheduling's stream is the instance attribute that StreamHandler.__init__ sets, which a
# collecting call's stand-in replaces.
_SCHEDULING_ATTRIBUTE_STREAM = r"""
Scheduling = SchedulesItsBaseHandle


def _stand_in_gone():
    return vars(handler)['stream'] is sys.stderr
"""
# Scheduling's stream is its class's property over an instance field, which a collecting call's
# stand-in wraps on the class.
_SCHEDULING_PROPERTY_STREAM = r"""
class Scheduling(SchedulesItsBaseHandle):
    @property
    def stream(self):
        return self._target

    @stream.setter
    def stream(self, value):
        self._target = value


OWN_STREAM = vars(Scheduling)['stream']


def _stand_in_gone():
    return vars(Scheduling)['stream'] is OWN_STREAM
"""
# A Scheduling on the case's stderr, a StopsTheFinalWrite, a logger's only handler, logs S: and
# the fragment; then the gate opens, if a seam has not opened it, and the worker is joined.
_LOGGED_BESIDE_A_CALLS_END = r"""
previous = sys.stderr
sys.stderr = StopsTheFinalWrite(previous)
try:
    handler = Scheduling(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    handler.lock = LetsTheWorkerFirst(handler.lock)
    logger = logging.getLogger('own-handle-scheduled-beside-end')
    logger.propagate = False
    logger.handlers[:] = [handler]
    try:
        logger.warning('S:' + RAW)
    finally:
        armed.clear()
        gate.set()
        if handler.worker is not None:
            handler.worker.join(30)
finally:
    sys.stderr = previous
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# The handle's line, then the worker's native line, escaped once, on a terminal and a pipe alike.
_SCHEDULED_BESIDE_END_LINES = f"A:\nE:S:{_VISIBLE}\n"


@pytest.mark.parametrize(
    "stream_kind",
    (
        pytest.param(_SCHEDULING_ATTRIBUTE_STREAM, id="attribute"),
        pytest.param(_SCHEDULING_PROPERTY_STREAM, id="property"),
    ),
)
def test_base_handle_scheduled_beside_a_collecting_calls_end_writes_its_line_escaped_once(
    terminal_probe_driver: terminal_probe.Probe, stream_kind: str
) -> None:
    """An own ``handle`` gives the record to the base ``handle`` on a worker, in a copy of its
    context, writes and returns. On a terminal the worker is let go where the collecting call's
    end could let it in, whichever comes first: the call's final write reaching the stream, or,
    on a product that ends the call under the handler's lock, the logging thread's try of that
    lock with the handler's own stream back in place; for a stream that is an instance attribute
    and one that is a class's property. The call has ended by its final write, so the worker's
    emit writes outside it, escaped, behind that write: it never finds the call still open with
    the real stream in place, which would write its text unescaped as collected. The handle's
    line, then the worker's, escaped once, on a terminal and a pipe alike. Owner:
    ``_own_emit._emit_collected``, and ``_own_emit._StreamCollector.write``, which queues a
    ``handle_record`` write that finds the call ended behind its final write."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-scheduled-beside-end",
        _SCHEDULING_HANDLE + stream_kind + _LOGGED_BESIDE_A_CALLS_END,
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _SCHEDULED_BESIDE_END_LINES.encode())


# An own handle that filters and emits itself, without Handler.handle and so without the
# handler's lock. On the logging thread it starts a thread named worker, in a copy of its
# context, and waits until the worker's emit has decided how it writes, which
# WaitsForTheCallsEnd signals as it formats; then it returns. On the worker the formatter then
# waits until the logging call has returned, so the worker writes only after that call has ended.
# _on_the_worker, from the writer kind, is what the worker runs; Unlocked, from the stream kind,
# is the handler's class.
_UNLOCKED_WRITER = r"""
import contextvars, logging, sys, threading

errors = []
decided = threading.Event()  # the worker's emit has decided how it writes and is formatting
returned = threading.Event()  # the logging call has returned


class WaitsForTheCallsEnd(logging.Formatter):
    def format(self, record):
        text = super().format(record)
        if threading.current_thread().name == 'worker':
            decided.set()
            if not returned.wait(30):
                errors.append('the logging call never returned')
        return text


class EmitsItself(logging.StreamHandler):
    worker = None

    def handle(self, record):
        if threading.current_thread().name == 'worker':
            if self.filter(record):
                self.emit(record)
            return True
        context = contextvars.copy_context()
        self.worker = threading.Thread(
            target=context.run, args=(_on_the_worker, self, record), name='worker', daemon=True
        )
        self.worker.start()
        if not decided.wait(30):
            errors.append("the worker's emit never decided")
        return True
"""
# Unlocked's stream is the instance attribute that StreamHandler.__init__ sets.
_UNLOCKED_ATTRIBUTE_STREAM = r"""
Unlocked = EmitsItself
"""
# Unlocked's stream is its class's property over an instance field.
_UNLOCKED_PROPERTY_STREAM = r"""
class Unlocked(EmitsItself):
    @property
    def stream(self):
        return self._target

    @stream.setter
    def stream(self, value):
        self._target = value
"""
# direct-emit: the worker filters the record and emits it itself.
_UNLOCKED_DIRECT_EMIT = r"""
def _on_the_worker(handler, record):
    if handler.filter(record):
        handler.emit(record)
"""
# route-call: the worker logs the record's message again through the same logger, whose call of
# the own handle, on the worker, filters and emits it.
_UNLOCKED_ROUTE_CALL = r"""
def _on_the_worker(handler, record):
    logger.warning(record.getMessage())
"""
# An Unlocked on the case's stderr, a logger's only handler, logs U: and the fragment; then the
# worker is let go, if the logging call has not let it go, and joined.
_LOGGED_BY_AN_UNLOCKED_WRITER = r"""
handler = Unlocked(sys.stderr)
handler.setFormatter(WaitsForTheCallsEnd('E:%(message)s'))
logger = logging.getLogger('own-handle-unlocked-writer')
logger.propagate = False
logger.handlers[:] = [handler]
try:
    logger.warning('U:' + RAW)
finally:
    returned.set()
    if handler.worker is not None:
        handler.worker.join(30)
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# The worker's line once: escaped on a terminal and as written on a pipe, since
# WaitsForTheCallsEnd is no native formatter.
_UNLOCKED_PTY = f"E:U:{_VISIBLE}\n"
_UNLOCKED_PIPE = f"E:U:{_RAW}\n"


@pytest.mark.parametrize(
    ("stream_kind", "writer"),
    (
        pytest.param(_UNLOCKED_ATTRIBUTE_STREAM, _UNLOCKED_DIRECT_EMIT, id="attribute-direct-emit"),
        pytest.param(_UNLOCKED_ATTRIBUTE_STREAM, _UNLOCKED_ROUTE_CALL, id="attribute-route-call"),
        pytest.param(_UNLOCKED_PROPERTY_STREAM, _UNLOCKED_DIRECT_EMIT, id="property-direct-emit"),
        pytest.param(_UNLOCKED_PROPERTY_STREAM, _UNLOCKED_ROUTE_CALL, id="property-route-call"),
    ),
)
def test_unlocked_writer_in_a_copied_context_writes_its_line_escaped_once(
    terminal_probe_driver: terminal_probe.Probe, stream_kind: str, writer: str
) -> None:
    """An own ``handle`` that filters and emits itself starts a worker in a copy of its context
    and returns once the worker's emit has decided how it writes; the worker, holding no handler
    lock, writes only after the logging call has returned, by a direct emit or by a route call
    through the same logger, whether the stream is an instance attribute or a class's property.
    On another thread a copied context counts as inside the collecting call only while
    ``handle_record`` has joined it there, so the worker's emit decides as outside the call: a
    direct emit escapes its text itself, and the route call, which the open call does not count,
    opens its own collecting call. The line shows once, escaped on a terminal, never left
    unescaped as collected for a call that has ended, and as written on a pipe. Owner:
    ``_own_emit.collection_for``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-unlocked-writer",
        _UNLOCKED_WRITER + stream_kind + writer + _LOGGED_BY_AN_UNLOCKED_WRITER,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _UNLOCKED_PTY.encode(), pty_result
    assert pipe_result.stderr == _UNLOCKED_PIPE.encode(), pipe_result


# An own handle that writes H: and the message to its stream, then raises ValueError. Once armed,
# the handler's __dict__, a RefusesRestore, refuses to have the case's stderr put back as its
# stream, so on a terminal, where a collecting call stands a stand-in in for the stream attribute,
# Pivot's restore of that attribute raises RuntimeError. The handler, a logger's only handler,
# logs R: and the fragment; the case writes the error that leaves the logging call, and that
# error's __context__, to stderr.
_RESTORE_REFUSED = r"""
import logging, sys


class RefusesRestore(dict):
    armed = False

    def __setitem__(self, key, value):
        if key == 'stream' and value is sys.stderr and self.armed:
            raise RuntimeError('restore refused')
        super().__setitem__(key, value)


class WritesThenRaises(logging.StreamHandler):
    def handle(self, record):
        self.stream.write('H:' + record.getMessage() + '\n')
        raise ValueError("the call's own error")


def _named(error):
    return 'None' if error is None else type(error).__name__ + ': ' + str(error)


handler = WritesThenRaises(sys.stderr)
fields = RefusesRestore(vars(handler))
handler.__dict__ = fields
logger = logging.getLogger('own-handle-restore-refused')
logger.propagate = False
logger.handlers[:] = [handler]
fields.armed = True
try:
    logger.warning('R:' + RAW)
except Exception as error:
    sys.stderr.write(_named(error) + '; context: ' + _named(error.__context__) + '\n')
finally:
    fields.armed = False
"""
# On a terminal the handle's collected write, escaped once, then the restore's error with the
# handle's own error as its context; on a pipe, with no collecting call, the handle's write as
# written, then its own error.
_RESTORE_REFUSED_PTY = (
    f"H:R:{_VISIBLE}\nRuntimeError: restore refused; context: ValueError: the call's own error\n"
)
_RESTORE_REFUSED_PIPE = f"H:R:{_RAW}\nValueError: the call's own error; context: None\n"


def test_failed_stream_restore_keeps_the_own_handles_error_as_its_context(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An own ``handle`` writes to its stream and raises, and on a terminal Pivot's restore of
    the stream attribute, for which its collecting call stood a stand-in in, then fails too. The
    call still ends and its collected write prints, escaped once, and the restore's error leaves
    the logging call with the handle's own error as its ``__context__``, so neither error is
    lost. On a pipe, with no collecting call and so no restore, the handle's write prints as
    written and its own error leaves the call. Owner: ``_own_emit._emit_collected``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-restore-refused", _RESTORE_REFUSED)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _RESTORE_REFUSED_PTY.encode(), pty_result
    assert pipe_result.stderr == _RESTORE_REFUSED_PIPE.encode(), pipe_result


# An own handle, no emit of its own, that writes A:, hands the record to a worker in a copy of its
# context and waits for it, then writes Z:. The worker writes W: and the message straight to the
# handler's stream, without the handler's lock. The kind of worker: a thread started in
# contextvars.copy_context(), with the handler's stream an instance attribute or a class's
# property; that thread calling an own emit that writes so; or asyncio.to_thread's thread, which
# runs in a copy of the context.
_WAITS_FOR_ITS_WORKER = r"""
import asyncio, contextvars, logging, sys, threading


class WaitsForItsWorker(logging.StreamHandler):
    def handle(self, record):
        self.stream.write('A:\n')
        self.run_on_a_worker(record)
        self.stream.write('Z:\n')
        return True

    def run_on_a_worker(self, record):
        worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.on_the_worker, record), daemon=True
        )
        worker.start()
        worker.join(60)
        assert not worker.is_alive(), 'the worker did not end'

    def on_the_worker(self, record):
        self.stream.write('W:' + record.getMessage() + '\n')
"""
_WAITED_ATTRIBUTE_STREAM = r"""
Waiting = WaitsForItsWorker
"""
_WAITED_PROPERTY_STREAM = r"""
class Waiting(WaitsForItsWorker):
    @property
    def stream(self):
        return self._target

    @stream.setter
    def stream(self, value):
        self._target = value
"""
_WAITED_OWN_EMIT = r"""
class Waiting(WaitsForItsWorker):
    def on_the_worker(self, record):
        self.emit(record)

    def emit(self, record):
        self.stream.write('W:' + record.getMessage() + '\n')
"""
_WAITED_TO_THREAD = r"""
class Waiting(WaitsForItsWorker):
    def run_on_a_worker(self, record):
        asyncio.run(asyncio.to_thread(self.on_the_worker, record))
"""
# A Waiting on the case's stderr, a logger's only handler, logs the fragment.
_LOGGED_TO_A_WAITING_HANDLER = r"""
logger = logging.getLogger('own-handle-waited-worker')
logger.propagate = False
logger.handlers[:] = [Waiting(sys.stderr)]
logger.warning(RAW)
"""
# On a terminal the call's one final write: A:, the worker's line and Z:, escaped once as a
# whole; on a pipe each write as written.
_WAITED_PTY = f"A:\\x0aW:{_VISIBLE}\\x0aZ:\n"
_WAITED_PIPE = f"A:\nW:{_RAW}\nZ:\n"


@pytest.mark.parametrize(
    "waiting",
    (
        pytest.param(_WAITED_ATTRIBUTE_STREAM, id="attribute"),
        pytest.param(_WAITED_PROPERTY_STREAM, id="property"),
        pytest.param(_WAITED_OWN_EMIT, id="own-emit"),
        pytest.param(_WAITED_TO_THREAD, id="to-thread"),
    ),
)
def test_waited_worker_in_a_copied_context_writes_inside_the_open_call(
    terminal_probe_driver: terminal_probe.Probe, waiting: str
) -> None:
    """An own ``handle`` writes, hands the record to a worker in a copy of its context and waits
    for it, then writes again; the worker writes straight to the handler's stream without its
    lock: through a stream attribute or a class's property, through an own ``emit``, or on
    ``asyncio.to_thread``'s thread. While the call is open, a write from a context copied during
    it goes into the call on any thread, so on a terminal the worker's line is escaped once,
    inside the call's one final write, between the handle's two writes; on a pipe each write
    prints as written. Owner: ``_own_emit._context_collector``, which
    ``_StreamCollector.write`` and ``_StreamDescriptor.__get__`` ask."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-waited-worker",
        _WAITS_FOR_ITS_WORKER + waiting + _LOGGED_TO_A_WAITING_HANDLER,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _WAITED_PTY.encode(), pty_result
    assert pipe_result.stderr == _WAITED_PIPE.encode(), pipe_result


# _returned_or_exit runs a logging call on a thread named caller and waits for it at most 30
# seconds, only to guard against a hang: a call that has not returned by then writes "the logging
# call did not return" and ends the process at once, since a call that still runs may hold a lock
# that the process's exit needs; a call that has returned writes "returned".
_WATCHDOG = r"""
import os, sys, threading


def _returned_or_exit(log, *args):
    caller = threading.Thread(target=log, args=args, name='caller', daemon=True)
    caller.start()
    caller.join(30)
    if caller.is_alive():
        sys.stderr.write('the logging call did not return\n')
        sys.stderr.flush()
        os._exit(1)
    sys.stderr.write('returned\n')
"""
# A logger's only handler, with an own handle and an own emit. The own handle writes D: and the
# fragment for a record named direct and returns; any other record goes to the base handle, whose
# emit, under the handler's lock that handle_record holds, has a worker log direct through the
# same logger, waits for it with no bound, then emits the record. The kind of worker: a thread in
# a copy of the emit's context, or a one-thread pool's thread, which runs in no copy of it. The
# case logs outer under _returned_or_exit.
_EMIT_WAITS_ON_A_ROUTE_CALL = (
    _WATCHDOG
    + r"""
import concurrent.futures, contextvars, logging


class EmitWaitsOnARouteCall(logging.StreamHandler):
    def handle(self, record):
        if record.getMessage() == 'direct':
            self.stream.write('D:' + RAW + '\n')
            return True
        return super().handle(record)

    def emit(self, record):
        _logged_on_a_worker(logger.warning, 'direct')
        super().emit(record)
"""
)
_ON_A_COPIED_CONTEXT_THREAD = r"""
def _logged_on_a_worker(log, message):
    context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(log, message), daemon=True)
    worker.start()
    worker.join()
"""
_ON_A_THREAD_POOL = r"""
pool = concurrent.futures.ThreadPoolExecutor(1)


def _logged_on_a_worker(log, message):
    pool.submit(log, message).result()
"""
_LOGGED_BY_A_WAITING_EMIT = r"""
handler = EmitWaitsOnARouteCall(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
logger = logging.getLogger('own-handle-emit-waits-on-a-route-call')
logger.propagate = False
logger.handlers[:] = [handler]
_returned_or_exit(logger.warning, 'outer')
"""
# The worker's line first, in a write of its own, escaped once on a terminal and as written on a
# pipe; then the emit's line; then returned.
_WAITING_EMIT_PTY = f"D:{_VISIBLE}\nE:outer\nreturned\n"
_WAITING_EMIT_PIPE = f"D:{_RAW}\nE:outer\nreturned\n"


@pytest.mark.parametrize(
    "worker",
    (
        pytest.param(_ON_A_COPIED_CONTEXT_THREAD, id="copied-context"),
        pytest.param(_ON_A_THREAD_POOL, id="thread-pool"),
    ),
)
def test_emit_that_waits_for_a_route_call_through_its_handler_returns_with_both_lines(
    terminal_probe_driver: terminal_probe.Probe, worker: str
) -> None:
    """An own ``emit``, under the handler's lock that ``handle_record`` holds, waits with no
    bound for a worker that logs through the same logger, whose own ``handle`` writes the record
    directly: a thread in a copy of the emit's context, or a thread pool's. Pivot takes no
    handler lock to set up a route call, so the worker's call never waits for the lock that the
    emit holds, on a pipe or a terminal, and the logging call returns, under a watchdog that only
    guards against a hang. A route call joins an open collecting call only where
    ``collection_for`` counts its thread, otherwise it opens its own: on a terminal the worker's
    line shows escaped once, in a write of its own, before the emit's line. On a pipe each line
    prints as its call writes it. Owner: ``_own_emit._collect_call``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-emit-waits-on-a-route-call",
        _EMIT_WAITS_ON_A_ROUTE_CALL + worker + _LOGGED_BY_A_WAITING_EMIT,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _WAITING_EMIT_PTY.encode(), pty_result
    assert pipe_result.stderr == _WAITING_EMIT_PIPE.encode(), pipe_result


# An own handle, no emit of its own, that writes A: and the message to its stream, starts a worker
# in a copy of its context with the stream that it reads, the stand-in on a terminal, and returns.
# Once the logging call has returned, the worker writes late:, a TAB and unchanged to that stream.
_WRITES_AFTER_THE_CALL = r"""
import contextvars, logging, sys, threading

errors = []
returned = threading.Event()  # the logging call has returned


class WritesAfterTheCall(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.stream.write('A:' + record.getMessage() + '\n')
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.late, self.stream), daemon=True
        )
        self.worker.start()
        return True

    def late(self, stream):
        if not returned.wait(60):
            errors.append('the logging call never returned')
        stream.write('late:\tunchanged\n')


handler = WritesAfterTheCall(sys.stderr)
logger = logging.getLogger('own-handle-write-after-the-call')
logger.propagate = False
logger.handlers[:] = [handler]
try:
    logger.warning(RAW)
finally:
    returned.set()
    if handler.worker is not None:
        handler.worker.join(60)
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# The call's own write, escaped once on a terminal and as written on a pipe; then the late write,
# its TAB unchanged, on both.
_AFTER_THE_CALL_PTY = f"A:{_VISIBLE}\nlate:\tunchanged\n"
_AFTER_THE_CALL_PIPE = f"A:{_RAW}\nlate:\tunchanged\n"


def test_write_from_a_copied_context_after_the_call_passes_unchanged(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A worker in a copy of an own ``handle``'s context keeps the stream that the handle read,
    on a terminal the collector standing in for it, and writes to it once the logging call has
    returned. The call has ended, so the write passes unchanged to the bound stream, once, after
    the call's own output, on a terminal and a pipe alike. Owner:
    ``_own_emit._StreamCollector.write``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-write-after-the-call", _WRITES_AFTER_THE_CALL
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _AFTER_THE_CALL_PTY.encode(), pty_result
    assert pipe_result.stderr == _AFTER_THE_CALL_PIPE.encode(), pipe_result


# A logger's only handler, an own handle with no emit of its own. For the record named outer it
# writes A:outer, starts a worker in a copy of its context that logs inner through the same
# logger, and returns once the worker's base handle has emitted. For inner, on the worker, it
# writes HD:inner and gives the record to the base handle, which takes the handler's lock in
# handle_record and emits E:inner; then it waits until the logging call of outer has returned and
# writes HD2:inner.
_WORKER_LOGS_BESIDE_THE_CALL = r"""
import contextvars, logging, sys, threading

errors = []
emitted = threading.Event()  # the worker's base handle has emitted
returned = threading.Event()  # the logging call of outer has returned


class LogsOnAWorker(logging.StreamHandler):
    worker = None

    def handle(self, record):
        if record.getMessage() == 'outer':
            self.stream.write('A:outer\n')
            self.worker = threading.Thread(
                target=contextvars.copy_context().run, args=(logger.warning, 'inner'), daemon=True
            )
            self.worker.start()
            if not emitted.wait(60):
                errors.append("the worker's base handle never emitted")
            return True
        self.stream.write('HD:' + record.getMessage() + '\n')
        result = super().handle(record)
        emitted.set()
        if not returned.wait(60):
            errors.append('the logging call never returned')
        self.stream.write('HD2:' + record.getMessage() + '\n')
        return result


handler = LogsOnAWorker(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
logger = logging.getLogger('own-handle-worker-logs-beside-the-call')
logger.propagate = False
logger.handlers[:] = [handler]
try:
    logger.warning('outer')
finally:
    returned.set()
    if handler.worker is not None:
        handler.worker.join(60)
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# On a terminal the outer call's write, A:outer; then the worker's call's one final write, its
# three lines in the order written, escaped once as a whole, HD2:inner, written after the outer
# call, included. On a pipe each line in the order written.
_IN_ORDER_PTY = "A:outer\nHD:inner\\x0aE:inner\\x0aHD2:inner\n"
_IN_ORDER_PIPE = "A:outer\nHD:inner\nE:inner\nHD2:inner\n"


def test_worker_route_call_beside_the_open_call_keeps_its_lines_in_its_own_call(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An own ``handle`` writes, then waits while a worker in a copy of its context logs
    through the same logger: the worker's own ``handle`` writes, its base ``handle``, which
    takes the handler's lock in ``handle_record``, emits, and once the outer logging call has
    returned the own ``handle`` writes again. A route call joins an open collecting call only
    where ``collection_for`` counts its thread, otherwise it opens its own; the worker's opens
    its own, and each of its writes, the base ``handle``'s emit included, finds that call first,
    the current thread's, so on a terminal its three lines show in that call's one final write,
    in the order written, after the outer call's line. On a pipe each line prints in the order
    written. Owner: ``_own_emit._collect_call``, through ``_own_emit.collection_for`` and
    ``_own_emit._open_collector``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-worker-logs-beside-the-call", _WORKER_LOGS_BESIDE_THE_CALL
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _IN_ORDER_PTY.encode(), pty_result
    assert pipe_result.stderr == _IN_ORDER_PIPE.encode(), pipe_result


# The case's stderr, LogsDuringItsWrite: the first write that starts with H:, the own call's
# final write on a terminal and the own handle's write on a pipe, logs nested through the same
# logger before it goes through. A logger's only handler, with an own handle that writes H:own
# for a record named own and gives any other record to the base handle. The thread named other
# calls that handle directly, outside the routes, with a record named other, whose formatter,
# inside handle_record and so under the handler's lock, waits at most 60 seconds for that write
# to start. Once other holds the lock, the case logs own under _returned_or_exit.
_FINAL_WRITE_LOGS = (
    _WATCHDOG
    + r"""
import logging

errors = []
writing = threading.Event()  # the write that starts with H: has started
holds_lock = threading.Event()  # the thread named other formats other, under the handler's lock


class LogsDuringItsWrite:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text.startswith('H:') and not writing.is_set():
            writing.set()
            logger.warning('nested')
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class WaitsForTheWrite(logging.Formatter):
    def format(self, record):
        if record.getMessage() == 'other':
            holds_lock.set()
            if not writing.wait(60):
                errors.append('the write that starts with H: never started')
        return super().format(record)


class WritesOwnRecord(logging.StreamHandler):
    def handle(self, record):
        if record.getMessage() == 'own':
            self.stream.write('H:own\n')
            return True
        return super().handle(record)


def _handled_directly():
    record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1, 'other', (), None)
    try:
        handler.handle(record)
    except BaseException as error:
        errors.append(error)


previous = sys.stderr
sys.stderr = LogsDuringItsWrite(previous)
try:
    handler = WritesOwnRecord(sys.stderr)
    handler.setFormatter(WaitsForTheWrite('E:%(message)s'))
    logger = logging.getLogger('own-handle-final-write-logs')
    logger.propagate = False
    logger.handlers[:] = [handler]
    other = threading.Thread(target=_handled_directly, name='other', daemon=True)
    other.start()
    assert holds_lock.wait(60), ('the thread named other never formatted', errors)
    _returned_or_exit(logger.warning, 'own')
    other.join(60)
    assert not other.is_alive(), 'the thread named other did not end'
finally:
    sys.stderr = previous
assert errors == [], errors
"""
)
# Each line once, in this order, on a terminal and a pipe alike: other's line, which it writes
# under the handler's lock, then nested's, once other has let the lock go, then H:own, whose write
# logged nested, then returned.
_FINAL_WRITE_LOGS_LINES = "E:other\nE:nested\nH:own\nreturned\n"


def test_stream_that_logs_during_a_final_write_beside_a_held_handler_lock_returns(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """The case's stderr logs through the same handler from inside the write of an own
    ``handle``'s collected text, its call's final write, while another thread holds the handler's
    lock in ``handle_record`` and waits for that write to start. The final write takes no handler
    lock, only the collector's own, so it starts; the nested record waits for the handler's lock
    until the other thread lets it go; and the logging call returns, under a watchdog that only
    guards against a hang, with every line printed once, on a terminal and a pipe alike. Owner:
    ``_own_emit._StreamCollector.finish``, from ``_own_emit._emit_collected``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-final-write-logs", _FINAL_WRITE_LOGS)

    probe_helpers._helper_assert_matching_pair(probe, root, _FINAL_WRITE_LOGS_LINES.encode())


# An own handle, no emit of its own. For the record named outer it starts a worker in a copy of
# its context that logs inner: and the fragment through the same logger, waits until the
# worker's own handle has started, and returns. For inner, on the worker, it waits until the
# logging call of outer has returned, then writes D: and the message to its stream. Late, from
# the stream kind, is the handler's class.
_ROUTE_CALL_OUTLIVES_THE_CALL = r"""
import contextvars, logging, sys, threading

errors = []
entered = threading.Event()  # the worker's own handle has started
returned = threading.Event()  # the logging call of outer has returned


class WritesLate(logging.StreamHandler):
    worker = None

    def handle(self, record):
        if record.getMessage() == 'outer':
            self.worker = threading.Thread(
                target=contextvars.copy_context().run,
                args=(logger.warning, 'inner:' + RAW),
                daemon=True,
            )
            self.worker.start()
            if not entered.wait(60):
                errors.append("the worker's own handle never started")
            return True
        entered.set()
        if not returned.wait(60):
            errors.append('the logging call never returned')
        self.stream.write('D:' + record.getMessage() + '\n')
        return True
"""
_LATE_ATTRIBUTE_STREAM = r"""
Late = WritesLate
"""
_LATE_PROPERTY_STREAM = r"""
class Late(WritesLate):
    @property
    def stream(self):
        return self._target

    @stream.setter
    def stream(self, value):
        self._target = value
"""
# A Late on the case's stderr, a logger's only handler, logs outer; then the worker is let go, if
# the logging call has not let it go, and joined.
_LOGGED_BY_A_LATE_ROUTE_CALL = r"""
handler = Late(sys.stderr)
logger = logging.getLogger('own-handle-late-route-call')
logger.propagate = False
logger.handlers[:] = [handler]
try:
    logger.warning('outer')
finally:
    returned.set()
    if handler.worker is not None:
        handler.worker.join(60)
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# The worker's line once: escaped on a terminal, as written on a pipe.
_LATE_ROUTE_CALL_PTY = f"D:inner:{_VISIBLE}\n"
_LATE_ROUTE_CALL_PIPE = f"D:inner:{_RAW}\n"


@pytest.mark.parametrize(
    "stream_kind",
    (
        pytest.param(_LATE_ATTRIBUTE_STREAM, id="attribute"),
        pytest.param(_LATE_PROPERTY_STREAM, id="property"),
    ),
)
def test_route_call_from_a_copied_context_that_outlives_the_call_writes_escaped(
    terminal_probe_driver: terminal_probe.Probe, stream_kind: str
) -> None:
    """A route call made on a worker in a copy of an own ``handle``'s context, while that call
    is open, writes its record directly only after the outer logging call has returned, whether
    the stream is an instance attribute or a class's property. The open call does not count a
    route call on another thread, so the worker's call opens a collecting call of its own and
    its late write is collected there: on a terminal it shows escaped once, never as written
    into a call that has ended. On a pipe it prints as written. Owner:
    ``_own_emit._collect_call``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-late-route-call",
        _ROUTE_CALL_OUTLIVES_THE_CALL + stream_kind + _LOGGED_BY_A_LATE_ROUTE_CALL,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _LATE_ROUTE_CALL_PTY.encode(), pty_result
    assert pipe_result.stderr == _LATE_ROUTE_CALL_PIPE.encode(), pipe_result


# A logger's only handler, with an own emit that writes its formatted line and a LF; for the
# record named outer it writes them as a LogsInItsLength, a str whose __len__, the first time it
# runs, logs from __len__ through the same logger. The case logs outer under _returned_or_exit.
_LENGTH_LOGS = (
    _WATCHDOG
    + r"""
import logging


class LogsInItsLength(str):
    logged = False

    def __len__(self):
        if not LogsInItsLength.logged:
            LogsInItsLength.logged = True
            logger.warning('from __len__')
        return str.__len__(self)


class WritesItsLine(logging.StreamHandler):
    def emit(self, record):
        text = self.format(record) + '\n'
        self.stream.write(LogsInItsLength(text) if record.getMessage() == 'outer' else text)


handler = WritesItsLine(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
logger = logging.getLogger('own-handle-length-logs')
logger.propagate = False
logger.handlers[:] = [handler]
_returned_or_exit(logger.warning, 'outer')
"""
)
# On a terminal the call's one final write, the nested line first, escaped once as a whole, then
# returned. On a pipe the stream takes the text with no call of __len__: outer's line as written,
# then returned.
_LENGTH_LOGS_PTY = "E:from __len__\\x0aE:outer\nreturned\n"
_LENGTH_LOGS_PIPE = "E:outer\nreturned\n"


def test_written_text_whose_length_logs_through_the_handler_returns(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An own ``emit`` writes, inside its collecting call, a ``str`` subclass whose ``__len__``
    logs through the same handler. The collector sizes the text before it takes its own lock,
    since ``__len__`` is user code, so the nested record's write into the same call does not
    wait for that lock, and the logging call returns, under a watchdog that only guards against
    a hang: on a terminal both lines show in the call's one final write, the nested one first.
    On a pipe the stream takes the text without a call of ``__len__``. Owner:
    ``_own_emit._StreamCollector.write``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-length-logs", _LENGTH_LOGS)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _LENGTH_LOGS_PTY.encode(), pty_result
    assert pipe_result.stderr == _LENGTH_LOGS_PIPE.encode(), pipe_result


# The case's stderr, HoldsTheFinalWrite: on a terminal, the write that holds both D1 and A, the
# call's final write, says it has started, waits at most 60 seconds until the worker is about to
# write D2, then at most one more second for D2 to arrive first, as it would on a product that
# let D2 pass the final write, and then goes through. An own handle, no emit of its own, starts
# a worker in a copy of its context, waits until the worker has written D1 to its stream, writes
# A, and returns. Once A is written, and on a terminal once the final write has started, the
# worker writes D2.
_WRITES_BESIDE_THE_CALLS_END = r"""
import contextvars, logging, sys, threading

TERMINAL = sys.stderr.isatty()
errors = []
d1_written = threading.Event()  # the worker has written D1
final_write = threading.Event()  # the call's final write has started
writing_d2 = threading.Event()  # the worker is about to write D2
d2_arrived = threading.Event()  # D2 has reached the case's stderr
a_written = threading.Event()  # the own handle has written A


class HoldsTheFinalWrite:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and 'D1' in text and 'A' in text:
            final_write.set()
            if not writing_d2.wait(60):
                errors.append('the worker never came to write D2')
            d2_arrived.wait(1)
        written = self.target.write(text)
        if text.startswith('D2'):
            d2_arrived.set()
        return written

    def flush(self):
        self.target.flush()


class WritesBesideItsEnd(logging.StreamHandler):
    worker = None

    def handle(self, record):
        context = contextvars.copy_context()
        self.worker = threading.Thread(target=context.run, args=(self.write_twice,), daemon=True)
        self.worker.start()
        if not d1_written.wait(60):
            errors.append('the worker never wrote D1')
        self.stream.write('A\n')
        a_written.set()
        return True

    def write_twice(self):
        self.stream.write('D1\n')
        d1_written.set()
        if not a_written.wait(60):
            errors.append('the own handle never wrote A')
        if TERMINAL and not final_write.wait(60):
            errors.append("the call's final write never started")
        writing_d2.set()
        self.stream.write('D2\n')


previous = sys.stderr
sys.stderr = HoldsTheFinalWrite(previous)
try:
    handler = WritesBesideItsEnd(sys.stderr)
    logger = logging.getLogger('own-handle-writes-beside-the-calls-end')
    logger.propagate = False
    logger.handlers[:] = [handler]
    try:
        logger.warning('x')
    finally:
        if handler.worker is not None:
            handler.worker.join(60)
finally:
    sys.stderr = previous
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# On a terminal the call's one final write, D1 and A, escaped once as a whole, then D2, which the
# worker wrote once the call had ended. On a pipe each line in the order written.
_BESIDE_THE_CALLS_END_PTY = "D1\\x0aA\nD2\n"
_BESIDE_THE_CALLS_END_PIPE = "D1\nA\nD2\n"


def test_copied_context_writes_beside_the_calls_end_stay_in_order(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A worker in a copy of an own ``handle``'s context writes D1 while the call is open and
    D2 once the call has ended and its final write, which holds D1, has started. A write that
    finds its call ended waits for that final write before it goes to the stream, so on a
    terminal D2 follows the call's one final write, D1 and A escaped once as a whole, even with
    the final write held back to let D2 pass. On a pipe each line prints in the order written.
    Owner: ``_own_emit._StreamCollector.write``, which queues the late write, and
    ``_own_emit._Writes.drain``, which writes it after the call's final write."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-writes-beside-the-calls-end", _WRITES_BESIDE_THE_CALLS_END
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _BESIDE_THE_CALLS_END_PTY.encode(), pty_result
    assert pipe_result.stderr == _BESIDE_THE_CALLS_END_PIPE.encode(), pipe_result


# A logger's only handler, with an own handle that schedules the base handle in a copy of its
# context, by the worker kind's _scheduled, and returns only once the worker formats the job. The
# case logs job %s, a Job, under the job's lock, which the job's __str__ takes too, so the worker,
# which on a terminal has joined the call by then, waits for that lock until the logging call has
# returned; the case then waits at most 20 seconds for the worker's base handle to return. All of
# that runs under _returned_or_exit; then the worker kind's _stopped ends what it started.
_JOINED_WRITER_NEEDS_THE_CALLERS_LOCK = (
    _WATCHDOG
    + r"""
import asyncio, contextvars, logging

errors = []
handled = threading.Event()  # the worker's base handle has returned


class Job:
    def __init__(self):
        self.lock = threading.RLock()
        self.formatting = threading.Event()

    def __str__(self):
        self.formatting.set()
        with self.lock:
            return 'Job(' + RAW + ')'


class HandsTheJobOn(logging.StreamHandler):
    def handle(self, record):
        _scheduled(self.handled_elsewhere, record)
        if not job.formatting.wait(20):
            errors.append('the worker never formatted the job')
        return True

    def handled_elsewhere(self, record):
        try:
            super().handle(record)
        finally:
            handled.set()


def _logged_under_the_jobs_lock():
    with job.lock:
        logger.warning('job %s', job)
    if not handled.wait(20):
        errors.append("the worker's base handle never returned")
"""
)
_SCHEDULED_ON_A_THREAD = r"""
def _scheduled(function, *args):
    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(function, *args), daemon=True).start()


def _stopped():
    pass
"""
_SCHEDULED_ON_AN_EVENT_LOOP = r"""
loop = asyncio.new_event_loop()
runner = threading.Thread(target=loop.run_forever, daemon=True)
runner.start()


def _scheduled(function, *args):
    loop.call_soon_threadsafe(function, *args)


def _stopped():
    loop.call_soon_threadsafe(loop.stop)
    runner.join(20)
    assert not runner.is_alive(), 'the event loop did not stop'
    loop.close()
"""
_LOGGED_WHILE_HOLDING_THE_JOBS_LOCK = r"""
job = Job()
handler = HandsTheJobOn(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
logger = logging.getLogger('own-handle-joined-writer-needs-the-callers-lock')
logger.propagate = False
logger.handlers[:] = [handler]
_returned_or_exit(_logged_under_the_jobs_lock)
_stopped()
assert errors == [], errors
"""
# The worker's line once, escaped, on a terminal and a pipe alike; then returned.
_JOB_LINES = f"E:job Job({_VISIBLE})\nreturned\n"


@pytest.mark.parametrize(
    "worker",
    (
        pytest.param(_SCHEDULED_ON_A_THREAD, id="thread"),
        pytest.param(_SCHEDULED_ON_AN_EVENT_LOOP, id="event-loop"),
    ),
)
def test_joined_writer_waiting_for_a_lock_the_logging_thread_holds_does_not_hang_the_call(
    terminal_probe_driver: terminal_probe.Probe, worker: str
) -> None:
    """An own ``handle`` schedules the base ``handle`` in a copy of its context, on a thread or
    through an event loop's ``call_soon_threadsafe``, and returns once the worker formats the
    record, which the logging thread logged under a lock that the record's ``__str__`` takes
    too: on a terminal the worker has joined the open call and waits for that lock, which the
    logging thread holds until its call returns. The call's end does not wait for writers that
    joined it, so the call returns, under a watchdog that only guards against a hang; the worker
    then formats, and the last joined writer to leave writes what it collected after the end.
    The line shows once, escaped, on a terminal and a pipe alike. Owner:
    ``_own_emit._StreamCollector.finish`` and ``_own_emit._StreamCollector.leave``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-joined-writer-needs-the-callers-lock",
        _JOINED_WRITER_NEEDS_THE_CALLERS_LOCK + worker + _LOGGED_WHILE_HOLDING_THE_JOBS_LOCK,
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _JOB_LINES.encode())


# The case's stderr, HoldsTheALine: on a terminal, the write that holds A:, the call's final
# write, says it has started and waits at most 60 seconds until the worker's base handle has
# returned, then goes through. A logger's only handler, with an own handle that writes A: and the
# message, starts a worker in a copy of its context and returns; the worker, on a terminal once
# the final write has started, gives the record to the base handle, with its native or own emit.
_EMIT_BESIDE_THE_FINAL_WRITE = r"""
import contextvars, logging, sys, threading

TERMINAL = sys.stderr.isatty()
errors = []
final_write = threading.Event()  # the call's final write has started
handled = threading.Event()  # the worker's base handle has returned


class HoldsTheALine:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text.startswith('A:'):
            final_write.set()
            if not handled.wait(60):
                errors.append("the worker's base handle never returned")
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class WritesThenHandsOn(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.stream.write('A:' + record.getMessage() + '\n')
        context = contextvars.copy_context()
        self.worker = threading.Thread(
            target=context.run, args=(self.handled_beside_the_end, record), daemon=True
        )
        self.worker.start()
        return True

    def handled_beside_the_end(self, record):
        if TERMINAL and not final_write.wait(60):
            errors.append("the call's final write never started")
        try:
            super().handle(record)
        finally:
            handled.set()

"""
_NATIVE_EMIT_BESIDE_THE_FINAL_WRITE = r"""
Ordering = WritesThenHandsOn
"""
_OWN_EMIT_BESIDE_THE_FINAL_WRITE = r"""
class Ordering(WritesThenHandsOn):
    def emit(self, record):
        self.stream.write(self.format(record) + self.terminator)
        self.flush()
"""
_LOGGED_BESIDE_THE_FINAL_WRITE = r"""
previous = sys.stderr
sys.stderr = HoldsTheALine(previous)
try:
    handler = Ordering(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-emit-beside-the-final-write')
    logger.propagate = False
    logger.handlers[:] = [handler]
    try:
        logger.warning(RAW)
    finally:
        if handler.worker is not None:
            handler.worker.join(60)
finally:
    sys.stderr = previous
assert handler.worker is not None and not handler.worker.is_alive(), 'the worker did not end'
assert errors == [], errors
"""
# The handle's A: line, then the worker's native line, each once: on a terminal A: in the call's
# final write, escaped once, on a pipe as written.
_EMIT_BESIDE_THE_FINAL_WRITE_PTY = f"A:{_VISIBLE}\nE:{_VISIBLE}\n"
_EMIT_BESIDE_THE_FINAL_WRITE_PIPE = f"A:{_RAW}\nE:{_VISIBLE}\n"


@pytest.mark.parametrize(
    "emit_kind",
    (
        pytest.param(_NATIVE_EMIT_BESIDE_THE_FINAL_WRITE, id="native"),
        pytest.param(_OWN_EMIT_BESIDE_THE_FINAL_WRITE, id="own"),
    ),
)
def test_base_handle_emit_arriving_during_the_final_write_prints_after_it(
    terminal_probe_driver: terminal_probe.Probe, emit_kind: str
) -> None:
    """An own ``handle`` writes its A: line, then gives the record to the base ``handle`` on a
    worker in a copy of its context and returns. On a terminal the worker's native or own emit
    arrives while the call's final write, which holds the A: line, waits for that emit to return.
    The native emit queues its write; an own emit opens a collecting call whose final write
    follows the pending writes of the ended call in its context. Neither waits for that final
    write while holding the handler's lock. A: prints before E:, each once, escaped. On a pipe
    each line prints as its call writes it. Owner: ``_own_emit._collect_call`` and
    ``_own_emit._StreamCollector.write``, through the shared ``_own_emit._Writes`` queue."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-emit-beside-the-final-write",
        _EMIT_BESIDE_THE_FINAL_WRITE + emit_kind + _LOGGED_BESIDE_THE_FINAL_WRITE,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _EMIT_BESIDE_THE_FINAL_WRITE_PTY.encode(), pty_result
    assert pipe_result.stderr == _EMIT_BESIDE_THE_FINAL_WRITE_PIPE.encode(), pipe_result


# A logger's only handler, with an own handle that writes H: and the message, starts a worker in
# a copy of its context, waits at most 20 seconds for it to end, and returns. The worker sets a
# trace function that raises KeyboardInterrupt as the collecting call's join step returns True
# on that thread, right after the base handle has joined the call, as a Ctrl-C there would; on a
# pipe there is no call to join. The worker gives the record to the base handle, notes the
# interrupt that it catches, and stops tracing. The case logs the fragment under
# _returned_or_exit.
_INTERRUPTED_AFTER_THE_JOIN = (
    _WATCHDOG
    + r"""
import contextvars, logging

errors = []
interrupts = []


def _interrupting_after_the_join(frame, event, arg):
    code = frame.f_code
    if code.co_name == 'join' and code.co_filename.endswith(os.path.join('cli', '_own_emit.py')):
        return _raising_as_it_returns_true
    return None


def _raising_as_it_returns_true(frame, event, arg):
    if event == 'return' and arg is True:
        raise KeyboardInterrupt
    return _raising_as_it_returns_true


class InterruptedWorker(logging.StreamHandler):
    def handle(self, record):
        self.stream.write('H:' + record.getMessage() + '\n')
        context = contextvars.copy_context()
        worker = threading.Thread(
            target=context.run, args=(self.handled_on_the_worker, record), daemon=True
        )
        worker.start()
        worker.join(20)
        if worker.is_alive():
            errors.append('the worker did not end')
        return True

    def handled_on_the_worker(self, record):
        sys.settrace(_interrupting_after_the_join)
        try:
            super().handle(record)
        except KeyboardInterrupt:
            interrupts.append('after the join')
        finally:
            sys.settrace(None)


handler = InterruptedWorker(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
logger = logging.getLogger('own-handle-interrupted-after-the-join')
logger.propagate = False
logger.handlers[:] = [handler]
_returned_or_exit(logger.warning, RAW)
assert interrupts == (['after the join'] if sys.stderr.isatty() else []), interrupts
assert errors == [], errors
"""
)
# On a terminal the handle's H: line in the call's final write, escaped once, and nothing from
# the interrupted worker; on a pipe H: as written, then the worker's native line. Then returned.
_INTERRUPTED_AFTER_THE_JOIN_PTY = f"H:{_VISIBLE}\nreturned\n"
_INTERRUPTED_AFTER_THE_JOIN_PIPE = f"H:{_RAW}\nE:{_VISIBLE}\nreturned\n"


def test_interrupt_right_after_a_copied_context_writer_joins_the_call_leaves_it(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A worker in a copy of an own ``handle``'s context gives the record to the base
    ``handle``, and on a terminal a ``KeyboardInterrupt``, injected by a trace function, arrives
    as the join step returns, right after its ``handle_record`` has joined the open call; the
    worker catches it. The join happens inside the ``try`` whose ``finally`` leaves, so the
    interrupt still leaves the call, and the logging thread's call returns, under a watchdog that
    only guards against a hang, with its own line printed once, escaped. On a pipe there is no
    call to join, and both lines print. Owner: ``_own_emit._joining``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-interrupted-after-the-join", _INTERRUPTED_AFTER_THE_JOIN
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _INTERRUPTED_AFTER_THE_JOIN_PTY.encode(), pty_result
    assert pipe_result.stderr == _INTERRUPTED_AFTER_THE_JOIN_PIPE.encode(), pipe_result


# A logger's only handler writes A:first and starts a copied-context producer. On a terminal
# the final write waits until the producer has queued w0 and is formatting w1; that formatter
# holds w1 until the first logging call has returned. The stream holds w0 until the same event.
# The ending thread must therefore hand the remaining queue to the producer rather than drain
# w0 itself. The producer then emits the rest of its ten records, and the case joins it before
# _returned_or_exit writes returned. On a pipe neither stream gate is needed.
_PRODUCER_TAKES_THE_DRAIN = (
    _WATCHDOG
    + r"""
import contextvars, logging

TERMINAL = sys.stderr.isatty()
errors = []
final_started = threading.Event()
producer_present = threading.Event()
first_returned = threading.Event()


class HoldsTheProducersFirstLine:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text.startswith('A:'):
            final_started.set()
            if not producer_present.wait(60):
                errors.append('the producer never formatted w1')
        if TERMINAL and text.startswith('E:w0'):
            if not first_returned.wait(60):
                errors.append('the first logging call never returned')
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class HoldsTheSecondRecord(logging.Formatter):
    def format(self, record):
        if TERMINAL and record.getMessage() == 'w1':
            producer_present.set()
            if not first_returned.wait(60):
                errors.append('the first logging call never returned')
        return super().format(record)


class StartsAProducer(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.stream.write('A:' + record.getMessage() + '\n')
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), daemon=True
        )
        self.worker.start()
        return True

    def produce(self):
        if TERMINAL and not final_started.wait(60):
            errors.append('the final write never started')
        for index in range(10):
            record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1,
                                       'w%d', (index,), None)
            logging.Handler.handle(self, record)


def _logged_then_joined():
    logger.warning('first')
    first_returned.set()
    handler.worker.join(20)
    assert not handler.worker.is_alive(), 'the producer did not end'
    assert errors == [], errors


previous = sys.stderr
sys.stderr = HoldsTheProducersFirstLine(previous)
try:
    handler = StartsAProducer(sys.stderr)
    handler.setFormatter(HoldsTheSecondRecord('E:%(message)s'))
    logger = logging.getLogger('own-handle-producer-takes-the-drain')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_logged_then_joined)
finally:
    sys.stderr = previous
"""
)
_PRODUCER_LINES = "A:first\n" + "".join(f"E:w{index}\n" for index in range(10)) + "returned\n"


def test_ending_call_hands_the_drain_to_a_producer_before_the_producer_finishes(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An own handle starts a copied-context producer that emits ten records through
    ``Handler.handle``. On a terminal, w0 is queued behind the held final write and the producer
    holds w1 until the first logging call has returned; the stream also holds w0 until then.
    The ending thread must hand over the remaining drain and return while the producer is
    still emitting, rather than write w0 and wait on itself. Under a watchdog, with no duration
    assertion, the call returns and every producer line prints once in order. On a pipe every
    line prints directly, also in order. Owner: ``_own_emit._Writes.drain`` and ``take_turn``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-producer-takes-the-drain", _PRODUCER_TAKES_THE_DRAIN
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _PRODUCER_LINES.encode())


# The terminal's final BODY write waits until a copied-context worker holds the handler's lock,
# then takes that lock itself. The worker writes late through its stream while holding the lock
# manually, outside Handler.handle. It must queue and release the lock, not wait for the final
# write. On a pipe the worker waits until BODY has reached the stream, then writes directly.
_MANUAL_LOCK_HOLDER_WRITES_LATE = (
    _WATCHDOG
    + r"""
import contextvars, logging

TERMINAL = sys.stderr.isatty()
errors = []
body_written = threading.Event()
final_started = threading.Event()
worker_holds = threading.Event()


class TakesTheHandlerLock:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text.startswith('BODY'):
            final_started.set()
            if not worker_holds.wait(60):
                errors.append('the worker never took the handler lock')
            with handler.lock:
                pass
        written = self.target.write(text)
        if text.startswith('BODY'):
            body_written.set()
        return written

    def flush(self):
        self.target.flush()


class WritesUnderItsLock(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.late,), daemon=True
        )
        self.worker.start()
        self.stream.write('BODY\n')
        return True

    def late(self):
        reached = final_started if TERMINAL else body_written
        if not reached.wait(60):
            errors.append('the BODY write never reached the stream')
        with self.lock:
            worker_holds.set()
            self.stream.write('late\n')


def _logged_then_joined():
    logger.warning('x')
    handler.worker.join(20)
    assert not handler.worker.is_alive(), 'the worker did not end'
    assert errors == [], errors


previous = sys.stderr
sys.stderr = TakesTheHandlerLock(previous)
try:
    handler = WritesUnderItsLock(sys.stderr)
    logger = logging.getLogger('own-handle-manual-lock-holder-writes-late')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_logged_then_joined)
finally:
    sys.stderr = previous
"""
)
_MANUAL_LOCK_HOLDER_LINES = "BODY\nlate\nreturned\n"


def test_manual_handler_lock_holder_writing_after_the_call_queues_without_waiting(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A copied-context worker holds the handler's lock manually and writes after the call
    ended, while the final write's stream code tries that lock. No writer waits for the final
    write: the worker queues its text and releases the lock, so the final write can finish.
    Under a watchdog the call returns, BODY prints before late, and each prints once, on a
    terminal and a pipe. Owner: ``_own_emit._StreamCollector.write`` and ``_own_emit._Writes``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-manual-lock-holder-writes-late", _MANUAL_LOCK_HOLDER_WRITES_LATE
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _MANUAL_LOCK_HOLDER_LINES.encode())


# Two copied-context writers, C1 then C2, call Handler.handle while the terminal's final A:
# write waits for both to return, so both records queue behind it. No producer is still inside
# Handler.handle when A: proceeds, so the ending thread drains both. The stream interrupts C1's
# write on that thread; C2 must still print. After catching the interrupt the caller logs after
# through the same handler. On a pipe A:, C1 and C2 write directly, without an interrupt.
_INTERRUPTED_DRAIN_CONTINUES = (
    _WATCHDOG
    + r"""
import contextvars, logging

TERMINAL = sys.stderr.isatty()
errors = []
interrupts = []
final_started = threading.Event()
c1_done = threading.Event()
c2_done = threading.Event()


class InterruptsTheFirstQueuedLine:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text.startswith('A:'):
            final_started.set()
            if not c2_done.wait(60):
                errors.append('both writers never returned')
        if TERMINAL and text.startswith('E:C1') and threading.current_thread().name == 'caller':
            raise KeyboardInterrupt
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class StartsTwoWriters(logging.StreamHandler):
    def handle(self, record):
        if record.getMessage() == 'after':
            self.stream.write('B:after\n')
            return True
        self.stream.write('A:first\n')
        self.workers = []
        for name in ('C1', 'C2'):
            worker = threading.Thread(
                target=contextvars.copy_context().run, args=(self.write_late, name), daemon=True
            )
            self.workers.append(worker)
            worker.start()
        return True

    def write_late(self, name):
        if TERMINAL and not final_started.wait(60):
            errors.append('the final write never started')
        if name == 'C2' and not c1_done.wait(60):
            errors.append('C1 never returned')
        record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1, name, (), None)
        logging.Handler.handle(self, record)
        (c1_done if name == 'C1' else c2_done).set()


def _logged_then_reused():
    try:
        logger.warning('first')
    except KeyboardInterrupt:
        interrupts.append('during drain')
        sys.stderr.write('interrupted\n')
    for worker in handler.workers:
        worker.join(20)
        assert not worker.is_alive(), 'a writer did not end'
    assert interrupts == (['during drain'] if TERMINAL else []), interrupts
    assert errors == [], errors
    logger.warning('after')


previous = sys.stderr
sys.stderr = InterruptsTheFirstQueuedLine(previous)
try:
    handler = StartsTwoWriters(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-interrupted-drain-continues')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_logged_then_reused)
finally:
    sys.stderr = previous
"""
)
_INTERRUPTED_DRAIN_PTY = "A:first\nE:C2\ninterrupted\nB:after\nreturned\n"
_INTERRUPTED_DRAIN_PIPE = "A:first\nE:C1\nE:C2\nB:after\nreturned\n"


def test_interrupt_during_drain_writes_the_rest_and_leaves_the_stream_usable(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Two records queue behind a held final write. The stream raises ``KeyboardInterrupt``
    before writing C1 on the ending thread. The drain keeps writing after a per-entry
    ``BaseException``: C2 prints once, then the interrupt reaches the caller, which can log a
    later record through the same handler. A watchdog guards hangs. On a pipe no line queues
    and neither writer is interrupted. Owner: ``_own_emit._Writes.drain``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-interrupted-drain-continues", _INTERRUPTED_DRAIN_CONTINUES
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _INTERRUPTED_DRAIN_PTY.encode(), pty_result
    assert pipe_result.stderr == _INTERRUPTED_DRAIN_PIPE.encode(), pipe_result


# A copied-context producer writes straight to the stream, not through Handler.handle. The
# terminal's final A write waits until W0 is queued and the producer is sizing W1. W1's str
# subclass holds __len__ until the first logging call has returned; the stream holds W0 until
# the same event. A direct writer must register presence before sizing its text, so the ending
# thread hands over instead of draining W0 and waiting on its own return. The handover case
# takes the handler lock around each direct write. The takeover case takes no handler lock and
# pauses W0 during the producer's drain, then starts TUI takeover while the queue is still busy.
_DIRECT_PRODUCER_HANDOVER = (
    _WATCHDOG
    + r"""
import contextlib, contextvars, logging
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()
errors = []
final_started = threading.Event()
sizing_w1 = threading.Event()
first_returned = threading.Event()
drain_paused = threading.Event()
release_drain = threading.Event()
takeover_boundary = threading.Event()
takeover_waiting = threading.Event()
takeover_done = threading.Event()


class HoldsTheDirectDrain:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text == 'A\n':
            final_started.set()
            if not sizing_w1.wait(60):
                errors.append('the direct producer never sized W1')
        if TERMINAL and text == 'W0\n':
            if not first_returned.wait(60):
                errors.append('the first logging call never returned')
            if CHECK_TAKEOVER:
                drain_paused.set()
                if not release_drain.wait(60):
                    errors.append('the direct drain was never released')
        written = self.target.write(text)
        if not TERMINAL and text == 'A\n':
            final_started.set()
        return written

    def flush(self):
        self.target.flush()


class HoldsWhileSizingW1(str):
    def __len__(self):
        if TERMINAL:
            sizing_w1.set()
            if not first_returned.wait(60):
                errors.append('the first logging call never returned')
        return str.__len__(self)


class StartsADirectProducer(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), daemon=True
        )
        self.worker.start()
        self.stream.write('A\n')
        return True

    def produce(self):
        if not final_started.wait(60):
            errors.append('A never reached the stream')
        for index in range(COUNT):
            text = 'W' + str(index) + '\n'
            with self.lock if LOCKED else contextlib.nullcontext():
                self.stream.write(HoldsWhileSizingW1(text) if index == 1 else text)


def _first_call(root):
    root.warning('start')
    first_returned.set()


def _trace_takeover_wait(frame, event, arg):
    # Observe the actual count wait, not a duration: an early return signals the same boundary
    # in _take_over's finally, but never sets takeover_waiting.
    if event == 'call' and frame.f_code.co_name == 'wait':
        parent = frame.f_back
        if parent is not None and parent.f_code.co_name == 'wait_for_calls_before':
            if parent.f_code.co_filename.endswith(os.path.join('cli', '_own_emit.py')):
                takeover_waiting.set()
                takeover_boundary.set()
    return None


def _take_over(console):
    sys.settrace(_trace_takeover_wait)
    try:
        console.start_holding()
        takeover_done.set()
    except BaseException as error:
        errors.append(error)
    finally:
        sys.settrace(None)
        takeover_boundary.set()


def _direct_scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    taker = None
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            ender = threading.Thread(target=_first_call, args=(root,), daemon=True)
            ender.start()
            try:
                assert first_returned.wait(60), 'the first logging call did not return'
                if TERMINAL and CHECK_TAKEOVER:
                    assert drain_paused.wait(60), 'the direct drain never paused'
                    taker = threading.Thread(target=_take_over, args=(console,), daemon=True)
                    taker.start()
                    assert takeover_boundary.wait(20), 'takeover reached no boundary'
                    assert takeover_waiting.is_set(), 'takeover passed the unfinished direct drain'
                    assert not takeover_done.is_set(), 'takeover returned while the drain was paused'
            finally:
                release_drain.set()
            ender.join(20)
            handler.worker.join(20)
            assert not ender.is_alive() and not handler.worker.is_alive(), 'a writer did not end'
            if taker is not None:
                taker.join(20)
                assert not taker.is_alive() and takeover_done.is_set(), 'takeover did not end'
    finally:
        root.handlers[:] = saved
    assert errors == [], errors


previous = sys.stderr
sys.stderr = HoldsTheDirectDrain(previous)
try:
    handler = StartsADirectProducer(sys.stderr)
    _returned_or_exit(_direct_scenario)
finally:
    sys.stderr = previous
"""
)
_DIRECT_HANDOVER = "LOCKED = True\nCHECK_TAKEOVER = False\nCOUNT = 10\n"
_TAKEOVER_DIRECT_DRAIN = "LOCKED = False\nCHECK_TAKEOVER = True\nCOUNT = 2\n"
_DIRECT_HANDOVER_LINES = "A\n" + "".join(f"W{index}\n" for index in range(10)) + "returned\n"
_TAKEOVER_DIRECT_DRAIN_LINES = "A\nW0\nW1\nreturned\n"


@pytest.mark.parametrize(
    ("scenario", "expected"),
    (
        pytest.param(_DIRECT_HANDOVER, _DIRECT_HANDOVER_LINES, id="handover"),
        pytest.param(_TAKEOVER_DIRECT_DRAIN, _TAKEOVER_DIRECT_DRAIN_LINES, id="takeover"),
    ),
)
def test_direct_copied_context_producer_hands_over_and_takeover_waits_for_its_drain(
    terminal_probe_driver: terminal_probe.Probe, scenario: str, expected: str
) -> None:
    """A copied-context producer writes directly to the stream. On a terminal its next write
    waits until the ending logging call returns; direct writes register presence so the ending
    thread hands over and returns rather than draining the producer's backlog. The handover
    case takes the handler's lock around each write. The takeover case pauses the producer's
    drain with no handler lock held and observes takeover enter its count wait, without a
    duration assertion. The call stays counted until the queue is idle, so takeover returns
    only after that drain is released. Under a watchdog every line prints once in order, on a
    terminal and a pipe. Owner: ``_own_emit._StreamCollector.write`` and ``_own_emit._Writes``,
    with the counted-call slot retained by ``_own_emit._emit_collected``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-direct-producer-handover", scenario + _DIRECT_PRODUCER_HANDOVER
    )

    probe_helpers._helper_assert_matching_pair(probe, root, expected.encode())


# An own handle starts a copied-context native producer, writes A, then raises call-error. The
# terminal's final A write waits until W is queued and the producer pauses in its flush, which
# keeps the producer present for handover. Once the ender propagates its error, a second copy of
# the call's context writes D directly; the producer is released, drains W then D, and restores
# the deferred stand-in. The handler's instance dict refuses that restore. On a pipe no
# stand-in is installed, so the writes go directly to the stream and only call-error propagates.
_DEFERRED_RESTORE_ERROR = (
    _WATCHDOG
    + r"""
import contextvars, logging

TERMINAL = sys.stderr.isatty()
errors = []
handle_errors = []
final_started = threading.Event()
producer_paused = threading.Event()
release_producer = threading.Event()
ender_done = threading.Event()
producer_done = threading.Event()


def _error(origin, error):
    return (origin, type(error).__name__, str(error), repr(error.__context__))


class PausesTheNativeProducer:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if TERMINAL and text == 'A\n':
            final_started.set()
            assert producer_paused.wait(60), 'the producer never paused in flush'
        written = self.target.write(text)
        if not TERMINAL and text == 'A\n':
            final_started.set()
        return written

    def flush(self):
        if threading.current_thread().name == 'producer' and not producer_paused.is_set():
            producer_paused.set()
            assert release_producer.wait(60), 'the producer was never released'
        self.target.flush()


class RefusesDeferredRestore(dict):
    armed = True

    def __setitem__(self, key, value):
        if self.armed and key == 'stream' and value is sys.stderr:
            raise RuntimeError('restore-error')
        super().__setitem__(key, value)


class RaisesAndHandsOver(logging.StreamHandler):
    def handle(self, record):
        self.direct_context = contextvars.copy_context()
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), name='producer',
            daemon=True,
        )
        self.worker.start()
        self.stream.write('A\n')
        raise ValueError('call-error')

    def produce(self):
        try:
            assert final_started.wait(60), 'A never reached the stream'
            record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1, 'W', (), None)
            logging.Handler.handle(self, record)
        except BaseException as error:
            errors.append(_error('producer', error))
        finally:
            producer_done.set()

    def handleError(self, record):
        handle_errors.append(_error('handleError', sys.exception()))


def _ender():
    try:
        logger.warning('start')
    except BaseException as error:
        errors.append(_error('ender', error))
    finally:
        ender_done.set()


def _restore_scenario():
    ender = threading.Thread(target=_ender, name='ender', daemon=True)
    ender.start()
    assert producer_paused.wait(60), 'the producer never paused'
    assert ender_done.wait(60), 'the ender did not hand over'
    try:
        handler.direct_context.run(lambda: handler.stream.write('D\n'))
    finally:
        release_producer.set()
    assert producer_done.wait(60), 'the producer did not return'
    ender.join(20)
    handler.worker.join(20)
    assert not ender.is_alive() and not handler.worker.is_alive(), 'a writer did not end'
    sys.stderr.write(repr(errors) + '\nhandleError: ' + repr(handle_errors) + '\n')


previous = sys.stderr
sys.stderr = PausesTheNativeProducer(previous)
try:
    handler = RaisesAndHandsOver(sys.stderr)
    handler.setFormatter(logging.Formatter('%(message)s'))
    fields = RefusesDeferredRestore(vars(handler))
    handler.__dict__ = fields
    logger = logging.getLogger('own-handle-deferred-restore-error')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_restore_scenario)
finally:
    fields.armed = False
    sys.stderr = previous
"""
)
_DEFERRED_RESTORE_PTY = (
    "A\nW\nD\n"
    + repr(
        [
            ("ender", "ValueError", "call-error", "None"),
            ("producer", "RuntimeError", "restore-error", "ValueError('call-error')"),
        ]
    )
    + "\nhandleError: []\nreturned\n"
)
_DEFERRED_RESTORE_PIPE = (
    "A\nW\nD\n"
    + repr([("ender", "ValueError", "call-error", "None")])
    + "\nhandleError: []\nreturned\n"
)


def test_deferred_restore_failure_propagates_with_the_originating_call_error(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An own handle raises ValueError after writing A and starting a copied-context native
    producer. On a terminal the ender hands the queue to that producer, which drains W and a
    direct writer's D before the handler's dict refuses the deferred restore. RuntimeError
    reaches the producer with the originating ValueError as its context, and handleError is
    never called: restore errors are not sink errors. On a pipe no restore occurs and only the
    original ValueError propagates. Under a watchdog, A, W and D each print once in order and
    the reported errors identify both threads. Owner: ``_own_emit._Writes.keep_stand_in`` and
    ``restore``, called outside the sink-error handling in ``take_turn``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-deferred-restore-error", _DEFERRED_RESTORE_ERROR
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _DEFERRED_RESTORE_PTY.encode(), pty_result
    assert pipe_result.stderr == _DEFERRED_RESTORE_PIPE.encode(), pipe_result


# Mode A: Call 2 shares Call 1's queue and defers its stand-in while Call 1's final A1 write waits.
# Call 1 then drains A2, which raises RecursionError or OSError (whose handleError raises
# RuntimeError). Mode B: single-call handover with RecursionError on A while a copied-context
# direct writer has queued W0 and is sizing W1; the handed-over W0 drain pauses while takeover
# starts and must wait. On a pipe no stand-in is installed, so errors occur directly on the writer.
_DRAIN_ERROR_STAND_IN_MODE_A = (
    _WATCHDOG
    + r"""
import contextvars, logging
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()
a1_started = threading.Event()
call2_done = threading.Event()
caught = []
worker_caught = []


class FailingSecondWrite:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A1\n':
            if TERMINAL:
                a1_started.set()
                assert call2_done.wait(60), 'call 2 never ended'
                return self.target.write(text)
            written = self.target.write(text)
            a1_started.set()
            return written
        if text == 'A2\n':
            if MODE == 'recursion':
                raise RecursionError('sink recursion')
            raise OSError('sink fail')
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class ChainedOwn(logging.StreamHandler):
    worker = None

    def handle(self, record):
        if record.getMessage() == 'first':
            self.worker = threading.Thread(
                target=contextvars.copy_context().run, args=(self.second,), daemon=True
            )
            self.worker.start()
            self.stream.write('A1\n')
        else:
            self.stream.write('A2\n')
        return True

    def second(self):
        assert a1_started.wait(60), 'A1 never started'
        try:
            logger.warning('second')
        except BaseException as error:
            worker_caught.append(type(error).__name__)
        finally:
            call2_done.set()

    def handleError(self, record):
        if MODE == 'handle-error-raises':
            raise RuntimeError('handleError failed')
        super().handleError(record)


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                logger.warning('first')
            except BaseException as error:
                caught.append(type(error).__name__)
            handler.worker.join(20)
            assert not handler.worker.is_alive(), 'call 2 did not end'
            assert handler.stream is sys.stderr, 'stream was not restored'
            console.start_holding()
    finally:
        root.handlers[:] = saved
    sys.stderr.write('caught: ' + repr(caught) + '\nworker: ' + repr(worker_caught) + '\n')


previous = sys.stderr
sys.stderr = FailingSecondWrite(previous)
try:
    handler = ChainedOwn(sys.stderr)
    logger = logging.getLogger('own-handle-drain-error-stand-in')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
_DRAIN_ERROR_HANDOVER_RECURSION = (
    _WATCHDOG
    + r"""
import contextvars, logging
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()
errors = []
caught = []
a_started = threading.Event()
w1_sizing = threading.Event()
ender_done = threading.Event()
draining_w0 = threading.Event()
release_w0 = threading.Event()
takeover_boundary = threading.Event()
takeover_waiting = threading.Event()
takeover_done = threading.Event()


class SizingW1(str):
    def __len__(self):
        if TERMINAL:
            w1_sizing.set()
            if not ender_done.wait(60):
                errors.append('ender never finished')
        return str.__len__(self)


class RecursingHandoverStream:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            a_started.set()
            if TERMINAL and not w1_sizing.wait(60):
                errors.append('direct writer never sized W1')
            raise RecursionError('sink recursion on A')
        if TERMINAL and text == 'W0\n':
            draining_w0.set()
            if not release_w0.wait(60):
                errors.append('W0 drain never released')
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class HandoverOnRecursion(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), daemon=True
        )
        self.worker.start()
        self.stream.write('A\n')
        return True

    def produce(self):
        if not a_started.wait(60):
            errors.append('A never started')
        self.stream.write('W0\n')
        self.stream.write(SizingW1('W1\n'))


def _trace_takeover_wait(frame, event, arg):
    if event == 'call' and frame.f_code.co_name == 'wait':
        parent = frame.f_back
        if parent is not None and parent.f_code.co_name == 'wait_for_calls_before':
            if parent.f_code.co_filename.endswith(os.path.join('cli', '_own_emit.py')):
                takeover_waiting.set()
                takeover_boundary.set()
    return None


def _take_over(console):
    sys.settrace(_trace_takeover_wait)
    try:
        console.start_holding()
        takeover_done.set()
    except BaseException as error:
        errors.append(error)
    finally:
        sys.settrace(None)
        takeover_boundary.set()


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    taker = None
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                try:
                    root.warning('x')
                except RecursionError as error:
                    caught.append(type(error).__name__)
                finally:
                    ender_done.set()
                if TERMINAL:
                    assert draining_w0.wait(60), 'W0 drain never started'
                    assert vars(handler)['stream'] is not sys.stderr, 'stream restored early'
                    taker = threading.Thread(target=_take_over, args=(console,), daemon=True)
                    taker.start()
                    assert takeover_boundary.wait(20), 'takeover reached no boundary'
                    assert takeover_waiting.is_set(), 'takeover bypassed handed-over drain'
                    assert not takeover_done.is_set(), 'takeover finished before W0 released'
            finally:
                release_w0.set()
            handler.worker.join(20)
            assert not handler.worker.is_alive(), 'direct writer did not end'
            if taker is not None:
                taker.join(20)
                assert not taker.is_alive() and takeover_done.is_set(), 'takeover did not finish'
            assert handler.stream is sys.stderr, 'stream not restored after drain'
    finally:
        root.handlers[:] = saved
    assert errors == [], errors
    sys.stderr.write('caught: ' + repr(caught) + '\n')


previous = sys.stderr
sys.stderr = RecursingHandoverStream(previous)
try:
    handler = HandoverOnRecursion(sys.stderr)
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
_DRAIN_ERROR_RECURSION_PTY = "A1\ncaught: ['RecursionError']\nworker: []\nreturned\n"
_DRAIN_ERROR_RECURSION_PIPE = "A1\ncaught: []\nworker: ['RecursionError']\nreturned\n"
_DRAIN_ERROR_HANDLE_ERROR_PTY = "A1\ncaught: ['RuntimeError']\nworker: []\nreturned\n"
_DRAIN_ERROR_HANDLE_ERROR_PIPE = "A1\ncaught: []\nworker: ['OSError']\nreturned\n"
_DRAIN_ERROR_HANDOVER_LINES = "W0\nW1\ncaught: ['RecursionError']\nreturned\n"


@pytest.mark.parametrize(
    ("source", "expected_pty", "expected_pipe"),
    (
        pytest.param(
            "MODE = 'recursion'\n" + _DRAIN_ERROR_STAND_IN_MODE_A,
            _DRAIN_ERROR_RECURSION_PTY,
            _DRAIN_ERROR_RECURSION_PIPE,
            id="recursion",
        ),
        pytest.param(
            "MODE = 'handle-error-raises'\n" + _DRAIN_ERROR_STAND_IN_MODE_A,
            _DRAIN_ERROR_HANDLE_ERROR_PTY,
            _DRAIN_ERROR_HANDLE_ERROR_PIPE,
            id="handle-error-raises",
        ),
        pytest.param(
            _DRAIN_ERROR_HANDOVER_RECURSION,
            _DRAIN_ERROR_HANDOVER_LINES,
            _DRAIN_ERROR_HANDOVER_LINES,
            id="handover-recursion",
        ),
    ),
)
def test_emit_collected_keeps_and_restores_deferred_stand_ins_on_drain_errors(
    terminal_probe_driver: terminal_probe.Probe,
    source: str,
    expected_pty: str,
    expected_pipe: str,
) -> None:
    """``_emit_collected`` runs ``keep_stand_in`` and ``restore`` in a ``finally`` around
    ``finish()`` and ``handleError()``. When a shared drain raises ``RecursionError`` or a
    raising ``handleError``, a deferred stand-in and ``counted_call`` from Call 2 are still
    restored and TUI takeover completes. When ``RecursionError`` hits during single-call
    handover, the stand-in and ``counted_call`` stay alive until the handed-over direct drain
    finishes, and takeover waits for it. Owner: ``_own_emit._emit_collected``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-drain-error-stand-in", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


# A copied-context Handler.handle caller H pauses inside emit() waiting for D0 to reach the
# stream, while a copied-context direct writer D writes D0. On a terminal, A's final write waits
# until H is in emit() and D's write('D0\n') has returned (so D0 is queued and H is present in
# the queue, but H is not in producers). A's drain must not hand off to H or starve D0: D0
# reaches the stream, H unblocks and prints E:H.
_DIRECT_WRITER_NOT_STARVED = (
    _WATCHDOG
    + r"""
import contextvars, logging

TERMINAL = sys.stderr.isatty()
errors = []
a_in = threading.Event()
h_in_emit = threading.Event()
d0_returned = threading.Event()
d_written = threading.Event()


class SignalsD0:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL:
                a_in.set()
                assert h_in_emit.wait(60), 'H never entered emit'
                assert d0_returned.wait(60), 'D never queued D0'
                return self.target.write(text)
            written = self.target.write(text)
            a_in.set()
            return written
        written = self.target.write(text)
        if text == 'D0\n':
            d_written.set()
        return written

    def flush(self):
        self.target.flush()


class PausedEmitWithDirect(logging.StreamHandler):
    def handle(self, record):
        self.threads = [
            threading.Thread(
                target=contextvars.copy_context().run, args=(target,), daemon=True
            )
            for target in (self.run_h, self.run_d)
        ]
        for thread in self.threads:
            thread.start()
        self.stream.write('A\n')
        return True

    def emit(self, record):
        h_in_emit.set()
        if not d_written.wait(60):
            errors.append('paused handle_record starved the direct writer')
        super().emit(record)

    def run_h(self):
        assert a_in.wait(60), 'A never started'
        record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1, 'H', (), None)
        logging.Handler.handle(self, record)

    def run_d(self):
        assert h_in_emit.wait(60), 'H never entered emit'
        self.stream.write('D0\n')
        d0_returned.set()


def _scenario():
    logger.warning('x')
    for thread in handler.threads:
        thread.join(20)
        assert not thread.is_alive(), 'a worker did not end'
    assert errors == [], errors


previous = sys.stderr
sys.stderr = SignalsD0(previous)
try:
    handler = PausedEmitWithDirect(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-direct-not-starved')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
_DIRECT_NOT_STARVED_LINES = "A\nD0\nE:H\nreturned\n"


def test_direct_writer_beside_a_paused_handle_record_caller_is_not_starved(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A copied-context ``Handler.handle`` caller pauses in ``emit()`` waiting for a direct
    writer's ``D0`` line. Because ``_Writes.drain`` hands off only to present threads that have
    queued entries (``producers``) and direct writers no longer defer to unrelated ``present``
    callers in ``take_turn``, ``D0`` reaches the stream, ``H`` unblocks and writes ``E:H``.
    Under a 30 s watchdog both lines print in order on a terminal and a pipe. Owner:
    ``_own_emit._Writes.drain`` and ``take_turn``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-direct-not-starved", _DIRECT_WRITER_NOT_STARVED
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _DIRECT_NOT_STARVED_LINES.encode())


# Call 1 ends and goes idle while a joined Handler.handle worker (wj) is still inside _joining.
# When wj writes J:from-joined and leaves, leave() drains J:from-joined and hands the remaining
# queue off to a direct writer (wd) that queued D0 and is sizing D1. wd pauses on D0 while TUI
# takeover starts; _joining retains counted_call until after leave()'s handed-off queue is idle,
# so takeover enters its count wait rather than returning early.
_JOINED_LEAVE_HANDOVER_TAKEOVER = (
    _WATCHDOG
    + r"""
import contextvars, logging
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()
errors = []
wj_in_emit = threading.Event()
call1_done = threading.Event()
j_writing = threading.Event()
d1_sizing = threading.Event()
d0_paused = threading.Event()
release_d0 = threading.Event()
wj_done = threading.Event()
takeover_boundary = threading.Event()
takeover_waiting = threading.Event()
takeover_done = threading.Event()


class SizingD1(str):
    def __len__(self):
        if TERMINAL:
            d1_sizing.set()
            if not wj_done.wait(60):
                errors.append('wj never finished leaving')
        return str.__len__(self)


class JoinedHandoverStream:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            assert wj_in_emit.wait(60), 'wj never joined and entered emit'
        if text == 'J:from-joined\n':
            if TERMINAL:
                j_writing.set()
                assert d1_sizing.wait(60), 'wd never queued D0 and entered D1'
            else:
                written = self.target.write(text)
                j_writing.set()
                return written
        if TERMINAL and text == 'D0\n':
            d0_paused.set()
            if not release_d0.wait(60):
                errors.append('D0 drain never released')
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class JoinedThenDirect(logging.StreamHandler):
    wj = None
    wd = None

    def handle(self, record):
        self.wj = threading.Thread(
            target=contextvars.copy_context().run, args=(self.run_wj,), daemon=True
        )
        self.wd = threading.Thread(
            target=contextvars.copy_context().run, args=(self.run_wd, self.stream), daemon=True
        )
        self.wj.start()
        self.wd.start()
        self.stream.write('A\n')
        return True

    def emit(self, record):
        wj_in_emit.set()
        assert call1_done.wait(60), 'Call 1 never ended'
        self.stream.write('J:from-joined\n')

    def run_wj(self):
        record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1, 'J', (), None)
        logging.Handler.handle(self, record)
        wj_done.set()

    def run_wd(self, stand_in):
        assert j_writing.wait(60), 'J never started writing'
        stand_in.write('D0\n')
        stand_in.write(SizingD1('D1\n'))


def _trace_takeover_wait(frame, event, arg):
    if event == 'call' and frame.f_code.co_name == 'wait':
        parent = frame.f_back
        if parent is not None and parent.f_code.co_name == 'wait_for_calls_before':
            if parent.f_code.co_filename.endswith(os.path.join('cli', '_own_emit.py')):
                takeover_waiting.set()
                takeover_boundary.set()
    return None


def _take_over(console):
    sys.settrace(_trace_takeover_wait)
    try:
        console.start_holding()
        takeover_done.set()
    except BaseException as error:
        errors.append(error)
    finally:
        sys.settrace(None)
        takeover_boundary.set()


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    taker = None
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                root.warning('x')
                call1_done.set()
                assert wj_done.wait(60), 'wj never finished leaving'
                if TERMINAL:
                    assert d0_paused.wait(60), 'wd never paused draining D0'
                    taker = threading.Thread(target=_take_over, args=(console,), daemon=True)
                    taker.start()
                    assert takeover_boundary.wait(20), 'takeover reached no boundary'
                    assert takeover_waiting.is_set(), 'takeover bypassed leave handed-off drain'
                    assert not takeover_done.is_set(), 'takeover finished before D0 released'
            finally:
                release_d0.set()
            handler.wj.join(20)
            handler.wd.join(20)
            assert not handler.wj.is_alive() and not handler.wd.is_alive(), 'a worker did not end'
            if taker is not None:
                taker.join(20)
                assert not taker.is_alive() and takeover_done.is_set(), 'takeover did not finish'
    finally:
        root.handlers[:] = saved
    assert errors == [], errors


previous = sys.stderr
sys.stderr = JoinedHandoverStream(previous)
try:
    handler = JoinedThenDirect(sys.stderr)
    logger = logging.getLogger('own-handle-joined-leave-handover')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
_JOINED_LEAVE_HANDOVER_LINES = "A\nJ:from-joined\nD0\nD1\nreturned\n"


def test_takeover_waits_for_a_direct_drain_handed_off_from_a_joined_writer_leaving(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Call 1 ends and goes idle while a joined ``Handler.handle`` worker is still inside
    ``_joining``. When that worker leaves, ``leave()`` queues its post-end text and hands the
    drain off to a direct writer paused on ``D0``. Because ``_joining`` enters ``counted_call``
    and calls ``keep_stand_in`` after ``leave()``, TUI takeover waits for that direct drain
    (observed via ``_trace_takeover_wait``) rather than returning early. Under a watchdog every
    line prints once in order on a terminal and a pipe. Owner: ``_own_emit._joining``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-joined-leave-handover", _JOINED_LEAVE_HANDOVER_TAKEOVER
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _JOINED_LEAVE_HANDOVER_LINES.encode())


# A copied-context producer queues W1 and W2 behind Call 1's held A write and pauses in W2's
# flush. Call 1 hands off and releases the producer, which arms a line trace on _Writes.drain
# (matched by function name and module suffix, no line numbers) to raise KeyboardInterrupt right
# after W1 is written. drain()'s finally must still finish W2 and restore stand-in and
# counted_call so TUI takeover completes.
_INTERRUPT_BETWEEN_DRAIN_WRITES = (
    _WATCHDOG
    + r"""
import contextvars, logging
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()
a_in = threading.Event()
w2_paused = threading.Event()
release_p = threading.Event()
w1_written = threading.Event()
injected = []
p_errors = []
flushes = [0]


def _trace_between_writes(frame, event, arg):
    code = frame.f_code
    if code.co_name == 'drain' and code.co_filename.endswith(os.path.join('cli', '_own_emit.py')):
        if event == 'line' and w1_written.is_set() and not injected:
            injected.append(True)
            sys.settrace(None)
            raise KeyboardInterrupt('ctrl-c between W1 and W2')
        return _trace_between_writes
    return _trace_between_writes


class InterruptBetweenWritesStream:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL:
                a_in.set()
                assert w2_paused.wait(60), 'producer never paused in W2 flush'
                return self.target.write(text)
            written = self.target.write(text)
            a_in.set()
            return written
        written = self.target.write(text)
        if text == 'E:W1\n':
            w1_written.set()
        return written

    def flush(self):
        if TERMINAL and threading.current_thread().name == 'p-f3':
            flushes[0] += 1
            if flushes[0] == 2 and not w2_paused.is_set():
                w2_paused.set()
                assert release_p.wait(60), 'producer never released'
                sys.settrace(_trace_between_writes)
        self.target.flush()


class TwoQueuedForProducer(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), name='p-f3', daemon=True
        )
        self.worker.start()
        self.stream.write('A\n')
        return True

    def produce(self):
        assert a_in.wait(60), 'A never started'
        try:
            for name in ('W1', 'W2'):
                record = logger.makeRecord(
                    logger.name, logging.WARNING, 'pipeline.py', 1, name, (), None
                )
                logging.Handler.handle(self, record)
        except BaseException as error:
            p_errors.append(type(error).__name__)
        finally:
            sys.settrace(None)


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                root.warning('x')
            finally:
                release_p.set()
            handler.worker.join(20)
            assert not handler.worker.is_alive(), 'producer did not end'
            assert bool(injected) is TERMINAL, (injected, TERMINAL)
            assert handler.stream is sys.stderr, 'stream not restored after interrupt'
            console.start_holding()
    finally:
        root.handlers[:] = saved
    sys.stderr.write('p_errors: ' + repr(p_errors) + '\n')


previous = sys.stderr
sys.stderr = InterruptBetweenWritesStream(previous)
try:
    handler = TwoQueuedForProducer(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-interrupt-between-writes')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
_INTERRUPT_BETWEEN_WRITES_PTY = "A\nE:W1\nE:W2\np_errors: ['KeyboardInterrupt']\nreturned\n"
_INTERRUPT_BETWEEN_WRITES_PIPE = "A\nE:W1\nE:W2\np_errors: []\nreturned\n"


def test_interrupt_between_writes_in_drain_finishes_the_queue_and_restores(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A copied-context producer queues W1 and W2 behind Call 1's held A write and pauses in
    W2's flush so Call 1 hands off. Once released, a trace function on ``_Writes.drain`` raises
    ``KeyboardInterrupt`` on the line after W1 is written. ``drain()``'s ``finally`` still
    writes W2 when no other present producer remains, leaves the queue idle, and restores the
    stand-in and ``counted_call`` so TUI takeover completes. On a pipe no interrupt is injected
    and all lines print directly. Owner: ``_own_emit._Writes.drain``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-interrupt-between-writes", _INTERRUPT_BETWEEN_DRAIN_WRITES
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _INTERRUPT_BETWEEN_WRITES_PTY.encode(), pty_result
    assert pipe_result.stderr == _INTERRUPT_BETWEEN_WRITES_PIPE.encode(), pipe_result


# As _INTERRUPT_BETWEEN_DRAIN_WRITES, but on a terminal W2's write raises OSError, its message
# holding the fragment, once, in the drain that drain()'s finally resumes after the interrupt.
# From that failure on, the case's stderr keeps what the producer's thread writes instead of
# passing it on, and the case writes a summary of it: its first two lines and its last, or nothing.
_FAILED_WRITE_IN_RESUMED_DRAIN = (
    _WATCHDOG
    + r"""
import contextvars, logging
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()
a_in = threading.Event()
w2_paused = threading.Event()
release_p = threading.Event()
w1_written = threading.Event()
injected = []
p_errors = []
flushes = [0]
reported = []  # what the producer's thread writes once W2's write has failed


def _trace_between_writes(frame, event, arg):
    code = frame.f_code
    if code.co_name == 'drain' and code.co_filename.endswith(os.path.join('cli', '_own_emit.py')):
        if event == 'line' and w1_written.is_set() and not injected:
            injected.append(True)
            sys.settrace(None)
            raise KeyboardInterrupt('ctrl-c between W1 and W2')
        return _trace_between_writes
    return _trace_between_writes


class FailsW2AfterTheInterrupt:
    def __init__(self, target):
        self.target = target
        self.failed = False

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL:
                a_in.set()
                assert w2_paused.wait(60), 'producer never paused in W2 flush'
                return self.target.write(text)
            written = self.target.write(text)
            a_in.set()
            return written
        if self.failed and threading.current_thread().name == 'p-f3':
            reported.append(text)
            return len(text)
        if text == 'E:W2\n' and injected and not self.failed:
            self.failed = True
            raise OSError('w2 failed:' + RAW)
        written = self.target.write(text)
        if text == 'E:W1\n':
            w1_written.set()
        return written

    def flush(self):
        if TERMINAL and threading.current_thread().name == 'p-f3':
            flushes[0] += 1
            if flushes[0] == 2 and not w2_paused.is_set():
                w2_paused.set()
                assert release_p.wait(60), 'producer never released'
                sys.settrace(_trace_between_writes)
        self.target.flush()


class TwoQueuedForProducer(logging.StreamHandler):
    worker = None

    def handle(self, record):
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), name='p-f3', daemon=True
        )
        self.worker.start()
        self.stream.write('A\n')
        return True

    def produce(self):
        assert a_in.wait(60), 'A never started'
        try:
            for name in ('W1', 'W2'):
                record = logger.makeRecord(
                    logger.name, logging.WARNING, 'pipeline.py', 1, name, (), None
                )
                logging.Handler.handle(self, record)
        except BaseException as error:
            p_errors.append(type(error).__name__)
        finally:
            sys.settrace(None)


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                root.warning('x')
            finally:
                release_p.set()
            handler.worker.join(20)
            assert not handler.worker.is_alive(), 'producer did not end'
            assert bool(injected) is TERMINAL, (injected, TERMINAL)
            assert handler.stream is sys.stderr, 'stream not restored after interrupt'
            console.start_holding()
    finally:
        root.handlers[:] = saved
    lines = ''.join(reported).splitlines()
    summary = ' | '.join(lines[:2] + lines[-1:]) if lines else 'nothing'
    sys.stderr.write('p_errors: ' + repr(p_errors) + '\n')
    sys.stderr.write('reported: ' + summary + '\n')


previous = sys.stderr
sys.stderr = FailsW2AfterTheInterrupt(previous)
try:
    handler = TwoQueuedForProducer(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-failed-write-in-resumed-drain')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
# On a terminal: A and W1, then no W2, whose write failed; the interrupt reached the producer, and
# the failure was reported once as Pivot's handleError hook reports one, the error's message
# escaped. On a pipe there is no collection, no interrupt and no failure: every line prints
# directly and nothing is reported.
_FAILED_WRITE_IN_RESUMED_DRAIN_PTY = (
    "A\nE:W1\np_errors: ['KeyboardInterrupt']\n"
    "reported: --- Logging error --- | Traceback (most recent call last): | "
    f"OSError: w2 failed:{_VISIBLE}\nreturned\n"
)
_FAILED_WRITE_IN_RESUMED_DRAIN_PIPE = "A\nE:W1\nE:W2\np_errors: []\nreported: nothing\nreturned\n"


def test_failed_write_in_a_drain_resumed_after_an_interrupt_is_reported(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """As in ``test_interrupt_between_writes_in_drain_finishes_the_queue_and_restores``, a
    ``KeyboardInterrupt`` arrives in ``_Writes.drain`` right after W1 is written, and
    ``drain()``'s ``finally`` resumes the drain; there W2's write raises ``OSError`` once, its
    message holding control characters. The failure is reported on stderr as Pivot's
    ``Handler.handleError`` hook reports an error, each outside text escaped, not dropped; the
    interrupt still reaches the producer, the stream is restored, and TUI takeover returns under
    a watchdog that only guards against a hang. On a pipe no collection, interrupt or failure
    occurs, and every line prints directly. Owner: ``_own_emit._Writes.drain``, reporting
    through ``_own_emit._report_failed_write``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-failed-write-in-resumed-drain", _FAILED_WRITE_IN_RESUMED_DRAIN
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _FAILED_WRITE_IN_RESUMED_DRAIN_PTY.encode(), pty_result
    assert pipe_result.stderr == _FAILED_WRITE_IN_RESUMED_DRAIN_PIPE.encode(), pipe_result


# As _FAILED_WRITE_IN_RESUMED_DRAIN, but on a terminal W1's write raises OSError, its message
# holding the fragment, and then an interrupt reaches the producer's drain: the object that MODE
# names, raised once. In between-writes a line trace raises KeyboardInterrupt at the top of
# drain's loop, the line found in the function's code object, once W1's write has failed and
# before W2's starts; in w2-keyboard-interrupt and w2-system-exit W2's write raises it. The case
# keeps the error that the producer's logging call raised, with whether it is that object, and the
# message of each record whose failure reached the handler's handleError. From W1's failure on, it
# keeps what the producer's thread writes other than a record's line, and writes the number of
# logging error reports in it and a summary of it: its first two lines and its last, or nothing.
# Once takeover has returned and the deferral has ended, it logs next, which the handler's own
# handle writes as it is.
_INTERRUPT_AFTER_A_FAILED_WRITE = (
    _WATCHDOG
    + r"""
import contextvars, dis, logging
from pivot.cli import _own_emit, _run_common

TERMINAL = sys.stderr.isatty()
INTERRUPT = {
    'between-writes': KeyboardInterrupt('ctrl-c between W1 and W2'),
    'w2-keyboard-interrupt': KeyboardInterrupt('ctrl-c in W2'),
    'w2-system-exit': SystemExit('exit in W2'),
}[MODE]
a_in = threading.Event()
w2_paused = threading.Event()
release_p = threading.Event()
w1_failed = threading.Event()
injected = []
p_errors = []
handled = []  # the message of each record whose failure reached handleError
flushes = [0]
reported = []  # what the producer's thread writes, other than a record's line, once W1 failed

drain_code = _own_emit._Writes.drain.__code__
# The line that takes the writes' lock at the top of drain's loop: the first read of a lock
# attribute in the order of the function's code object.
loop_top = next(
    ins.positions.lineno for ins in dis.get_instructions(drain_code) if ins.argval == 'lock'
)


def _trace_between_writes(frame, event, arg):
    if frame.f_code is drain_code and event == 'line' and frame.f_lineno == loop_top:
        if w1_failed.is_set() and not injected:
            injected.append(True)
            sys.settrace(None)
            raise INTERRUPT
    return _trace_between_writes


class FailsW1ThenInterrupts:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL:
                a_in.set()
                assert w2_paused.wait(60), 'producer never paused in W2 flush'
                return self.target.write(text)
            written = self.target.write(text)
            a_in.set()
            return written
        if TERMINAL and text == 'E:W1\n':
            w1_failed.set()
            raise OSError('w1 failed:' + RAW)
        if TERMINAL and text == 'E:W2\n' and MODE != 'between-writes':
            injected.append(True)
            raise INTERRUPT
        on_producer = threading.current_thread().name == 'p-f3'
        if w1_failed.is_set() and on_producer and not text.startswith('E:'):
            reported.append(text)
            return len(text)
        return self.target.write(text)

    def flush(self):
        if TERMINAL and threading.current_thread().name == 'p-f3':
            flushes[0] += 1
            if flushes[0] == 2 and not w2_paused.is_set():
                w2_paused.set()
                assert release_p.wait(60), 'producer never released'
                if MODE == 'between-writes':
                    sys.settrace(_trace_between_writes)
        self.target.flush()


class TwoQueuedForProducer(logging.StreamHandler):
    worker = None

    def handle(self, record):
        if record.getMessage() == 'next':
            self.stream.write('next\n')
            return True
        self.worker = threading.Thread(
            target=contextvars.copy_context().run, args=(self.produce,), name='p-f3', daemon=True
        )
        self.worker.start()
        self.stream.write('A\n')
        return True

    def handleError(self, record):
        handled.append(record.getMessage())
        super().handleError(record)

    def produce(self):
        assert a_in.wait(60), 'A never started'
        try:
            for name in ('W1', 'W2'):
                record = logger.makeRecord(
                    logger.name, logging.WARNING, 'pipeline.py', 1, name, (), None
                )
                logging.Handler.handle(self, record)
        except BaseException as error:
            p_errors.append((type(error).__name__, str(error), error is INTERRUPT))
        finally:
            sys.settrace(None)


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                root.warning('x')
            finally:
                release_p.set()
            handler.worker.join(20)
            assert not handler.worker.is_alive(), 'producer did not end'
            assert bool(injected) is TERMINAL, (injected, TERMINAL)
            assert handler.stream is sys.stderr, 'stream not restored after the interrupt'
            console.start_holding()
    finally:
        root.handlers[:] = saved
    lines = ''.join(reported).splitlines()
    summary = ' | '.join(lines[:2] + lines[-1:]) if lines else 'nothing'
    sys.stderr.write('p_errors: ' + repr(p_errors) + '\n')
    sys.stderr.write('handleError: ' + repr(handled) + '\n')
    sys.stderr.write('reports: ' + str(lines.count('--- Logging error ---')) + '\n')
    sys.stderr.write('reported: ' + summary + '\n')
    logger.warning('next')


previous = sys.stderr
sys.stderr = FailsW1ThenInterrupts(previous)
try:
    handler = TwoQueuedForProducer(sys.stderr)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-interrupt-after-a-failed-write')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
# On a terminal, after each case's own lines: no failure reached handleError, and W1's failure was
# reported once, as Pivot's handleError hook reports one, its message escaped. Then next printed.
_W1_REPORTED_THEN_NEXT = (
    "handleError: []\nreports: 1\n"
    "reported: --- Logging error --- | Traceback (most recent call last): | "
    f"OSError: w1 failed:{_VISIBLE}\nnext\nreturned\n"
)
# On a pipe there is no collection, failure or interrupt: every line prints directly and nothing
# is reported.
_INTERRUPT_AFTER_A_FAILED_WRITE_PIPE = (
    "A\nE:W1\nE:W2\np_errors: []\nhandleError: []\nreports: 0\nreported: nothing\nnext\nreturned\n"
)


# Each case's own lines on a terminal: A, then E:W2 only where the interrupt came between the
# writes, and the very interrupt raised, which reached the producer's logging call.
@pytest.mark.parametrize(
    ("mode", "expected_pty"),
    (
        pytest.param(
            "between-writes",
            "A\nE:W2\np_errors: [('KeyboardInterrupt', 'ctrl-c between W1 and W2', True)]\n",
            id="interrupt-between-writes",
        ),
        pytest.param(
            "w2-keyboard-interrupt",
            "A\np_errors: [('KeyboardInterrupt', 'ctrl-c in W2', True)]\n",
            id="w2-write-raises-keyboard-interrupt",
        ),
        pytest.param(
            "w2-system-exit",
            "A\np_errors: [('SystemExit', 'exit in W2', True)]\n",
            id="w2-write-raises-system-exit",
        ),
    ),
)
def test_failed_write_before_an_interrupt_in_drain_is_reported_and_the_interrupt_propagates(
    terminal_probe_driver: terminal_probe.Probe, mode: str, expected_pty: str
) -> None:
    """A copied-context producer queues W1 and W2 behind Call 1's held A and takes over the
    drain, as in ``test_failed_write_in_a_drain_resumed_after_an_interrupt_is_reported``. W1's
    write raises ``OSError``, its message holding control characters. Then an interrupt arrives:
    a line trace raises ``KeyboardInterrupt`` at the top of ``_Writes.drain``'s loop, found in
    its code object, before W2's write starts, or W2's write raises ``KeyboardInterrupt`` or
    ``SystemExit``. The earlier ``OSError`` neither goes unreported nor stands in for the
    interrupt: it is reported once on stderr as Pivot's ``Handler.handleError`` hook reports an
    error, each outside text escaped, and never reaches ``handleError``, while the interrupt
    raised, the same object, reaches the producer's logging call. Between the writes W2 still
    prints. The stream is restored, TUI takeover returns under a watchdog that only guards
    against a hang, and a next record logged through the handler prints. On a pipe no
    collection, failure or interrupt occurs, and every line prints directly. Owners:
    ``_own_emit._Writes.drain``, reporting through ``_own_emit._report_failed_write``, and
    ``_own_emit._Writes.take_turn``."""
    probe = terminal_probe_driver
    source = f"MODE = {mode!r}\n" + _INTERRUPT_AFTER_A_FAILED_WRITE
    root = probe_helpers.pipeline_project(probe, "own-handle-interrupt-after-failed-write", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == (expected_pty + _W1_REPORTED_THEN_NEXT).encode(), pty_result
    assert pipe_result.stderr == _INTERRUPT_AFTER_A_FAILED_WRITE_PIPE.encode(), pipe_result


# Four orders of ordinary failure and interrupt, while the handler's real destination remains
# open and sys.stderr is changed to a genuinely closed reporting stream. A third queued record
# proves drain completion after the failures; the resumed case also fails its final flush. In
# the between-write case W1's retained failure is reported as the interrupt escapes drain's loop,
# and the resumed drain then writes W2 and W3. KIND names the interrupt and the reporting stream:
# a closed one, or one whose truth check raises (check-fails); a disguised interrupt is a real
# KeyboardInterrupt or SystemExit subclass whose __class__ reads as Exception.
_FAILED_REPORT_DURING_INTERRUPT = (
    _WATCHDOG
    + r"""
import contextvars, dis, io, logging
from pivot.cli import _own_emit, _run_common

TERMINAL = sys.stderr.isatty()
a_in = threading.Event()
queued = threading.Event()
release_p = threading.Event()
w1_finished = threading.Event()
injected = []
p_errors = []
handled = []
report_attempts = []
truth_checks = []  # each truth check of a reporting stream whose check raises
flushes = [0]


class ClosedReporter(io.StringIO):
    def write(self, text):
        report_attempts.append(text)
        return super().write(text)


class CheckFails(ClosedReporter):
    def __bool__(self):
        truth_checks.append(True)
        raise ValueError('reporter truth check failed')


class DisguisedKeyboardInterrupt(KeyboardInterrupt):
    def __getattribute__(self, name):
        return Exception if name == '__class__' else super().__getattribute__(name)


class DisguisedSystemExit(SystemExit):
    def __getattribute__(self, name):
        return Exception if name == '__class__' else super().__getattribute__(name)


INTERRUPT_CLASS, REPORTER_CLASS = {
    'keyboard-interrupt': (KeyboardInterrupt, ClosedReporter),
    'system-exit': (SystemExit, ClosedReporter),
    'keyboard-interrupt-check-fails': (KeyboardInterrupt, CheckFails),
    'system-exit-check-fails': (SystemExit, CheckFails),
    'disguised-keyboard-interrupt': (DisguisedKeyboardInterrupt, ClosedReporter),
    'disguised-system-exit': (DisguisedSystemExit, ClosedReporter),
}[KIND]
INTERRUPT = INTERRUPT_CLASS('pending interrupt')
closed_reporter = REPORTER_CLASS()
closed_reporter.close()
drain_code = _own_emit._Writes.drain.__code__
loop_top = next(
    ins.positions.lineno for ins in dis.get_instructions(drain_code) if ins.argval == 'lock'
)


def _trace_between_writes(frame, event, arg):
    if frame.f_code is drain_code and event == 'line' and frame.f_lineno == loop_top:
        if w1_finished.is_set() and not injected:
            injected.append(True)
            sys.settrace(None)
            sys.stderr = closed_reporter
            raise INTERRUPT
    return _trace_between_writes


class OpenDestination:
    failed_flush = False

    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL:
                a_in.set()
                assert queued.wait(60), 'producer never queued its records'
                return self.target.write(text)
            written = self.target.write(text)
            a_in.set()
            return written
        if TERMINAL and text == 'E:W1\n':
            w1_finished.set()
            if ORDER in ('failure-before-interrupt', 'failure-before-between-write-interrupt'):
                sys.stderr = closed_reporter
                raise OSError('first write failed')
            if ORDER == 'failure-after-interrupt':
                sys.stderr = closed_reporter
                injected.append(True)
                raise INTERRUPT
        if TERMINAL and text == 'E:W2\n':
            if ORDER == 'failure-before-interrupt':
                injected.append(True)
                raise INTERRUPT
            if ORDER in ('failure-after-interrupt', 'failure-in-resumed-drain'):
                raise OSError('second write failed')
        return self.target.write(text)

    def flush(self):
        if TERMINAL and threading.current_thread().name == 'failed-report-producer':
            flushes[0] += 1
            if flushes[0] == 3 and not queued.is_set():
                queued.set()
                assert release_p.wait(60), 'producer never released'
                if ORDER in ('failure-in-resumed-drain', 'failure-before-between-write-interrupt'):
                    sys.settrace(_trace_between_writes)
            elif ORDER == 'failure-in-resumed-drain' and injected and not self.failed_flush:
                self.failed_flush = True
                raise OSError('resumed flush failed')
        self.target.flush()


class ThreeQueuedForProducer(logging.StreamHandler):
    worker = None

    def handle(self, record):
        if record.getMessage() == 'next':
            self.stream.write('next:' + RAW + '\n')
            return True
        self.worker = threading.Thread(
            target=contextvars.copy_context().run,
            args=(self.produce,),
            name='failed-report-producer',
            daemon=True,
        )
        self.worker.start()
        self.stream.write('A\n')
        return True

    def handleError(self, record):
        handled.append(record.getMessage())
        super().handleError(record)

    def produce(self):
        assert a_in.wait(60), 'A never started'
        try:
            for name in ('W1', 'W2', 'W3'):
                record = logger.makeRecord(
                    logger.name, logging.WARNING, 'pipeline.py', 1, name, (), None
                )
                logging.Handler.handle(self, record)
        except BaseException as error:
            p_errors.append((type(error).__name__, error is INTERRUPT))
        finally:
            sys.settrace(None)
            sys.stderr = destination


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                root.warning('outer')
            finally:
                release_p.set()
            handler.worker.join(20)
            assert not handler.worker.is_alive(), 'producer did not end'
            assert bool(injected) is TERMINAL, (injected, TERMINAL)
            assert handler.stream is destination, 'stream not restored after failed report'
            console.start_holding()
    finally:
        root.handlers[:] = saved
    sys.stderr.write('p_errors: ' + repr(p_errors) + '\n')
    sys.stderr.write('handleError: ' + repr(handled) + '\n')
    sys.stderr.write('report attempts: ' + str(len(report_attempts)) + '\n')
    if truth_checks:
        sys.stderr.write('reporter checks: ' + str(len(truth_checks)) + '\n')
    assert all(text == '--- Logging error ---\n' for text in report_attempts), report_attempts
    logger.warning('next')


previous = sys.stderr
destination = sys.stderr = OpenDestination(previous)
try:
    handler = ThreeQueuedForProducer(destination)
    handler.setFormatter(logging.Formatter('E:%(message)s'))
    logger = logging.getLogger('own-handle-failed-report-during-interrupt')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
)
_FAILED_REPORT_PIPE = f"A\nE:W1\nE:W2\nE:W3\np_errors: []\nhandleError: []\nreport attempts: 0\nnext:{_RAW}\nreturned\n"


@pytest.mark.parametrize(
    ("order", "prefix", "reports"),
    (
        pytest.param("failure-before-interrupt", "A\nE:W3\n", 1, id="failure-before-interrupt"),
        pytest.param("failure-after-interrupt", "A\nE:W3\n", 1, id="failure-after-interrupt"),
        pytest.param(
            "failure-in-resumed-drain", "A\nE:W1\nE:W3\n", 2, id="failure-in-resumed-drain"
        ),
        pytest.param(
            "failure-before-between-write-interrupt",
            "A\nE:W2\nE:W3\n",
            1,
            id="failure-before-between-write-interrupt",
        ),
    ),
)
@pytest.mark.parametrize(
    ("kind", "exception_name"),
    (
        pytest.param("keyboard-interrupt", "KeyboardInterrupt", id="keyboard-interrupt"),
        pytest.param("system-exit", "SystemExit", id="system-exit"),
    ),
)
def test_interrupt_in_drain_survives_a_failed_error_report(
    terminal_probe_driver: terminal_probe.Probe,
    order: str,
    prefix: str,
    reports: int,
    kind: str,
    exception_name: str,
) -> None:
    """A closed stderr cannot replace the same pending interrupt in any of the four error
    orders. Actual queued writes and the resumed flush fail against an otherwise open handler
    destination; a failure retained before an interrupt between writes is reported as that
    interrupt escapes the loop. Later writes, stream restoration and console takeover still
    finish. A pipe collects nothing and raises nothing. Owner: ``_Writes.drain`` and
    ``_report_failed_write``."""
    probe = terminal_probe_driver
    source = f"ORDER = {order!r}\nKIND = {kind!r}\n" + _FAILED_REPORT_DURING_INTERRUPT
    root = probe_helpers.pipeline_project(probe, "own-handle-failed-report", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    expected_pty = (
        prefix
        + f"p_errors: [({exception_name!r}, True)]\nhandleError: []\n"
        + f"report attempts: {reports}\nnext:{_VISIBLE}\nreturned\n"
    )
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == _FAILED_REPORT_PIPE.encode(), pipe_result


# The failed-report scenario's failure-before-interrupt order, with the two other reporting
# boundaries: the report's check that stderr is there raises while an interrupt is pending, and
# an interrupt whose __class__ reads as Exception. W1's failure is reported once either way.
@pytest.mark.parametrize(
    ("kind", "exception_name", "reported"),
    (
        pytest.param(
            "keyboard-interrupt-check-fails",
            "KeyboardInterrupt",
            "report attempts: 0\nreporter checks: 1\n",
            id="keyboard-interrupt-check-fails",
        ),
        pytest.param(
            "system-exit-check-fails",
            "SystemExit",
            "report attempts: 0\nreporter checks: 1\n",
            id="system-exit-check-fails",
        ),
        pytest.param(
            "disguised-keyboard-interrupt",
            "DisguisedKeyboardInterrupt",
            "report attempts: 1\n",
            id="disguised-keyboard-interrupt",
        ),
        pytest.param(
            "disguised-system-exit",
            "DisguisedSystemExit",
            "report attempts: 1\n",
            id="disguised-system-exit",
        ),
    ),
)
def test_interrupt_in_drain_survives_a_failing_reporter_check_or_a_disguised_interrupt(
    terminal_probe_driver: terminal_probe.Probe, kind: str, exception_name: str, reported: str
) -> None:
    """As ``test_interrupt_in_drain_survives_a_failed_error_report``'s failure-before-interrupt
    order, while an interrupt is pending: a reporting stream whose truth check raises
    ``ValueError`` cannot replace that ``KeyboardInterrupt`` or ``SystemExit``, and neither can a
    closed stderr when the interrupt's ``__class__`` reads as ``Exception``, since its actual type
    decides, as an except clause does. The same interrupt reaches the producer, W3 still prints,
    the stream is restored, takeover returns and next prints. A pipe collects nothing and raises
    nothing. Owner: ``_report_failed_write``."""
    probe = terminal_probe_driver
    source = (
        f"ORDER = 'failure-before-interrupt'\nKIND = {kind!r}\n" + _FAILED_REPORT_DURING_INTERRUPT
    )
    root = probe_helpers.pipeline_project(probe, "own-handle-failed-report-boundary", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    expected_pty = (
        f"A\nE:W3\np_errors: [({exception_name!r}, True)]\nhandleError: []\n"
        + reported
        + f"next:{_VISIBLE}\nreturned\n"
    )
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == _FAILED_REPORT_PIPE.encode(), pipe_result


# Pieces of the deferred-write error cases below. A worker started in a copy of the main call's
# context makes a call whose error is ERROR, or makes it while handling an unrelated LookupError
# when ERROR is None. Root's only handler, beneath the TUI's console deferral with hold_now=False,
# writes to OpenDestination, which stays open: on a terminal it refuses REFUSED, a write queued
# behind the main call's final write of A, after it puts in sys.stderr a closed file that keeps
# each report tried on it. A_GATE, when set, is what that final write of A waits for. A thread
# named in gates pauses at its first call of _Writes.take_turn, found by code object, until its
# release event is set. The case writes the refused text, each list in NOTED and the number of
# reports tried, then logs next, which the handler's own handle writes.
_DEFERRED_ERROR_STEPS = (
    _WATCHDOG
    + r"""
import contextvars, io, logging
from pivot.cli import _own_emit, _run_common

TERMINAL = sys.stderr.isatty()
ERROR = {
    'keyboard-interrupt': KeyboardInterrupt('call interrupted'),
    'system-exit': SystemExit('call exited'),
    'runtime-error': RuntimeError('call failed'),
    'none-in-outer-except': None,
}[ERROR_KIND]
take_turn_code = _own_emit._Writes.take_turn.__code__
gates = {}  # thread name: (set as it reaches take_turn, lets that take_turn run)
a_in = threading.Event()  # the main call's final write of A has started
m_returned = threading.Event()  # the main logging call has returned
refused = []
report_attempts = []


class ClosedReporter(io.StringIO):
    def write(self, text):
        report_attempts.append(text)
        return super().write(text)


closed_reporter = ClosedReporter()
closed_reporter.close()


def _pause_at_turn(frame, event, arg):
    if frame.f_code is take_turn_code and event == 'call':
        sys.settrace(None)
        reached, release = gates[threading.current_thread().name]
        reached.set()
        assert release.wait(60), 'a paused turn was never released'
    return None


def _in_call(call, *args):
    if ERROR is not None:
        return call(*args)
    try:
        raise LookupError('unrelated handled error')
    except LookupError:
        return call(*args)


def _started(name, target):
    worker = threading.Thread(
        target=contextvars.copy_context().run, args=(target,), name=name, daemon=True
    )
    worker.start()
    return worker


class OpenDestination:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL and A_GATE is not None:
                a_in.set()
                assert A_GATE.wait(60), 'a paused worker never reached its turn'
                return self.target.write(text)
            written = self.target.write(text)
            a_in.set()
            return written
        if TERMINAL and text == REFUSED and not refused:
            refused.append(text)
            sys.stderr = closed_reporter
            raise OSError('queued write refused')
        return self.target.write(text)

    def flush(self):
        self.target.flush()


def _scenario():
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            try:
                root.warning('outer')
            finally:
                m_returned.set()
            for worker in handler.workers:
                worker.join(20)
                assert not worker.is_alive(), 'a worker did not end'
            assert handler.stream is destination, 'stream not restored after the failed write'
            console.start_holding()
    finally:
        root.handlers[:] = saved
    sys.stderr.write('refused: ' + repr(refused) + '\n')
    for name, noted in NOTED:
        sys.stderr.write(name + ': ' + repr(noted) + '\n')
    sys.stderr.write('report attempts: ' + str(len(report_attempts)) + '\n')
    assert all(text.startswith('--- Logging error ---\n') for text in report_attempts), report_attempts
    logger.warning('next')
"""
)
# The end of each deferred-write error case: Handler, on the case's destination, is root's only
# handler for the scenario and the only handler of the case's own logger.
_DEFERRED_ERROR_RUN = r"""
previous = sys.stderr
destination = sys.stderr = OpenDestination(previous)
try:
    handler = Handler(destination)
    logger = logging.getLogger('own-handle-deferred-write-error')
    logger.propagate = False
    logger.handlers[:] = [handler]
    _returned_or_exit(_scenario)
finally:
    sys.stderr = previous
"""
# Handler has an own handle and an own emit. The main call's own handle starts the worker and
# writes A, holding no handler lock. take-turn: once the main call has ended and its final write
# of A has started, the worker logs W through logging's Handler.handle, so its own emit is
# collected in a call of its own whose final write, E:W, queues behind A; the worker pauses at its
# turn until the main logging call, which hands the queue over to it, has returned. leave: the
# main own handle waits until the worker has joined its open call, and the worker's own emit
# waits until the main logging call has returned, then writes L:W late into the ended call. The
# own emit then raises ERROR, and the worker's turn, or its leaving the call, writes the queued
# text, which is refused, so the handler's handleError is given W, and its report fails.
_DEFERRED_RECORD_WRITE = (
    _DEFERRED_ERROR_STEPS
    + r"""
REFUSED = {'take-turn': 'E:W\n', 'leave': 'L:W\n'}[ROUTE]
at_turn = threading.Event()
joined = threading.Event()
A_GATE = at_turn if ROUTE == 'take-turn' else None
gates['worker'] = (at_turn, m_returned)
p_errors = []
handled = []
NOTED = (('p_errors', p_errors), ('handleError', handled))


class Handler(logging.StreamHandler):
    workers = ()

    def handle(self, record):
        if record.getMessage() == 'next':
            self.stream.write('next:' + RAW + '\n')
            return True
        self.workers = (_started('worker', self.produce),)
        self.stream.write('A\n')
        if ROUTE == 'leave':
            assert joined.wait(60), 'the worker never joined the open call'
        return True

    def emit(self, record):
        if ROUTE == 'leave':
            joined.set()
            assert m_returned.wait(60), 'the main logging call never returned'
        self.stream.write(REFUSED)
        if ERROR is not None:
            raise ERROR

    def handleError(self, record):
        handled.append(record.getMessage())
        super().handleError(record)

    def produce(self):
        try:
            if ROUTE == 'take-turn':
                assert a_in.wait(60), 'A never started'
                if TERMINAL:
                    sys.settrace(_pause_at_turn)
            record = logger.makeRecord(logger.name, logging.WARNING, 'pipeline.py', 1, 'W', (), None)
            _in_call(logging.Handler.handle, self, record)
        except BaseException as error:
            p_errors.append((type(error).__name__, error is ERROR))
        finally:
            sys.settrace(None)
            sys.stderr = destination
"""
    + _DEFERRED_ERROR_RUN
)


# On a pipe nothing is collected or queued: A and the own emit's line print as written, and the
# own emit's own error, or none, reaches the worker's logging call as logging gives it.
@pytest.mark.parametrize(
    ("kind", "pty_errors", "pipe_errors"),
    (
        pytest.param(
            "keyboard-interrupt",
            "[('KeyboardInterrupt', True)]",
            "[('KeyboardInterrupt', True)]",
            id="keyboard-interrupt",
        ),
        pytest.param(
            "system-exit", "[('SystemExit', True)]", "[('SystemExit', True)]", id="system-exit"
        ),
        pytest.param(
            "runtime-error",
            "[('RuntimeError', True)]",
            "[('RuntimeError', True)]",
            id="runtime-error",
        ),
        pytest.param(
            "none-in-outer-except", "[('ValueError', False)]", "[]", id="none-in-outer-except"
        ),
    ),
)
@pytest.mark.parametrize(
    ("route", "refused"),
    (
        pytest.param("take-turn", "E:W\n", id="take-turn"),
        pytest.param("leave", "L:W\n", id="leave"),
    ),
)
def test_own_emit_error_survives_a_failed_deferred_write_report(
    terminal_probe_driver: terminal_probe.Probe,
    route: str,
    refused: str,
    kind: str,
    pty_errors: str,
    pipe_errors: str,
) -> None:
    """A worker's own ``emit`` collects text whose write is deferred, then raises
    ``KeyboardInterrupt``, ``SystemExit`` or ``RuntimeError``. The worker's turn on the queue
    (``take-turn``), or its leaving the main call it joined (``leave``), then writes that text,
    which the open destination refuses, and ``handleError``'s report fails on a closed stderr.
    The same error object still reaches the worker's logging call, as when the call writes its
    own text. With no error of its own, made while the worker handles an unrelated exception,
    the report's ``ValueError`` propagates. The stream is restored, takeover returns and next
    prints. Owners: ``_Writes.take_turn``, ``_StreamCollector.leave``, ``handle_record`` and
    ``_joining``."""
    probe = terminal_probe_driver
    source = f"ROUTE = {route!r}\nERROR_KIND = {kind!r}\n" + _DEFERRED_RECORD_WRITE
    root = probe_helpers.pipeline_project(probe, "own-emit-deferred-write-error", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    expected_pty = (
        f"A\nrefused: [{refused!r}]\np_errors: {pty_errors}\nhandleError: ['W']\n"
        f"report attempts: 1\nnext:{_VISIBLE}\nreturned\n"
    )
    expected_pipe = (
        f"A\n{refused}refused: []\np_errors: {pipe_errors}\nhandleError: []\n"
        f"report attempts: 0\nnext:{_RAW}\nreturned\n"
    )
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


# Handler has an own handle, which starts two writers and writes A, holding no handler lock. Once
# the main call has ended and its final write of A has started, queued-producer writes P to the
# handler's stream, which queues P behind A, and pauses at its turn. Then direct-writer writes to
# that stream: with ERROR, text whose length, read before anything is queued, raises ERROR;
# without, W, which queues behind P. It pauses at its turn until the main logging call, which
# hands the queue to the present queued producer, has returned. Then direct-writer's turn takes the
# queue and writes P, which is refused; queued-producer's turn runs once direct-writer has ended.
_DEFERRED_DIRECT_WRITE = (
    _DEFERRED_ERROR_STEPS
    + r"""
REFUSED = 'P\n'
p_at_turn = threading.Event()
p_wrote = threading.Event()
w_at_turn = threading.Event()
w_done = threading.Event()
A_GATE = w_at_turn
gates['queued-producer'] = (p_at_turn, w_done)
gates['direct-writer'] = (w_at_turn, m_returned)
p_errors = []
w_errors = []
NOTED = (('p_errors', p_errors), ('w_errors', w_errors))


class LengthRaises(str):
    def __len__(self):
        raise ERROR


class Handler(logging.StreamHandler):
    workers = ()

    def handle(self, record):
        if record.getMessage() == 'next':
            self.stream.write('next:' + RAW + '\n')
            return True
        self.workers = (
            _started('queued-producer', self.queue_p),
            _started('direct-writer', self.write_w),
        )
        self.stream.write('A\n')
        return True

    def queue_p(self):
        try:
            assert a_in.wait(60), 'A never started'
            if TERMINAL:
                sys.settrace(_pause_at_turn)
            self.stream.write('P\n')
        except BaseException as error:
            p_errors.append((type(error).__name__, error is ERROR))
        finally:
            sys.settrace(None)
            p_wrote.set()

    def write_w(self):
        try:
            assert (p_at_turn if TERMINAL else p_wrote).wait(60), 'P was never written'
            if TERMINAL:
                sys.settrace(_pause_at_turn)
            _in_call(self.stream.write, 'W\n' if ERROR is None else LengthRaises('W\n'))
        except BaseException as error:
            w_errors.append((type(error).__name__, error is ERROR))
        finally:
            sys.settrace(None)
            sys.stderr = destination
            w_done.set()
"""
    + _DEFERRED_ERROR_RUN
)
# On a pipe nothing is collected or queued, and the stream takes the text with no call of
# __len__: A, P and W print as written, and no writer raises.
_DEFERRED_DIRECT_PIPE = (
    f"A\nP\nW\nrefused: []\np_errors: []\nw_errors: []\nreport attempts: 0\nnext:{_RAW}\nreturned\n"
)


@pytest.mark.parametrize(
    ("kind", "written", "w_errors", "reports"),
    (
        pytest.param(
            "keyboard-interrupt", "", "[('KeyboardInterrupt', True)]", 1, id="keyboard-interrupt"
        ),
        pytest.param("system-exit", "", "[('SystemExit', True)]", 1, id="system-exit"),
        pytest.param("runtime-error", "", "[('RuntimeError', True)]", 1, id="runtime-error"),
        pytest.param(
            "none-in-outer-except", "W\n", "[('OSError', False)]", 0, id="none-in-outer-except"
        ),
    ),
)
def test_direct_write_error_survives_a_failed_queued_write(
    terminal_probe_driver: terminal_probe.Probe,
    kind: str,
    written: str,
    w_errors: str,
    reports: int,
) -> None:
    """A direct write to an ended call's collector, made by a worker in a copy of its context,
    raises ``KeyboardInterrupt``, ``SystemExit`` or ``RuntimeError`` while it sizes its text, then
    its turn on the queue, which the main call handed to another present producer, writes that
    producer's queued text, which the open destination refuses. The same error object reaches the
    worker's write; the refused write, which has no record, is reported once as a failed write,
    and that report's failure on a closed stderr does not replace the error. With no error of its
    own, made while the worker handles an unrelated exception, the write queues W, and the
    refused write's ``OSError`` propagates unreported. The stream is restored, takeover returns,
    the other producer's write returns, and next prints. Owners: ``_StreamCollector.write`` and
    ``_Writes.take_turn``."""
    probe = terminal_probe_driver
    source = f"ERROR_KIND = {kind!r}\n" + _DEFERRED_DIRECT_WRITE
    root = probe_helpers.pipeline_project(probe, "direct-write-deferred-error", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    expected_pty = (
        f"A\n{written}refused: ['P\\n']\np_errors: []\nw_errors: {w_errors}\n"
        f"report attempts: {reports}\nnext:{_VISIBLE}\nreturned\n"
    )
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == _DEFERRED_DIRECT_PIPE.encode(), pipe_result


# Two copied-context direct writers queue W1 and W2 behind the outer call's held A. The trace
# interrupts W1 at _write_then_mark's call event, before its pop, or parks main at the line that
# takes its dequeue lock, found in the function's code object, while a helper holds that lock and
# delivers SIGINT. Recovery must keep W1 as well as W2, propagate the interrupt and restore the
# stream. Then the TUI's console deferral on root takes over under _returned_or_exit, and once it
# is released a next record logged through the handler prints.
_INTERRUPT_BEFORE_DRAIN_WRITE = (
    _WATCHDOG
    + r"""
import _thread, contextvars, dis, logging, time
from pivot.cli import _own_emit, _run_common

TERMINAL = sys.stderr.isatty()
a_started = threading.Event()
w1_done = threading.Event()
w2_done = threading.Event()
parked = threading.Event()
holding = threading.Event()
injected = []
producer_errors = []
returned = []
caught = []
workers = []

write_code = _own_emit._Writes._write_then_mark.__code__
if MODE == 'after-pop-sigint':
    # The line that takes the dequeue lock: the last read of a lock attribute before the first
    # popleft, in the order of the function's code object.
    instructions = list(dis.get_instructions(write_code))
    pop_index = next(index for index, ins in enumerate(instructions) if ins.argval == 'popleft')
    lock_line = next(
        ins.positions.lineno for ins in reversed(instructions[:pop_index]) if ins.argval == 'lock'
    )


def _interrupt_before_write(frame, event, arg):
    if frame.f_code is write_code and frame.f_locals['entry']['text'] == 'W1\n':
        if MODE == 'before-pop' and event == 'call':
            injected.append(True)
            sys.settrace(None)
            raise KeyboardInterrupt
        if MODE == 'after-pop-sigint' and event == 'line' and frame.f_lineno == lock_line:
            sys.settrace(None)
            parked.set()
            assert holding.wait(20), 'the helper never acquired the dequeue lock'
            return None
    return _interrupt_before_write


def _hold_dequeue_lock():
    try:
        assert parked.wait(20), 'the drain never reached the dequeue lock'
        with handler.collector.writes.lock:
            holding.set()
            time.sleep(0.15)  # Let main block inside RLock.__enter__ before setting its SIGINT flag.
            injected.append(True)
            _thread.interrupt_main()
            time.sleep(0.05)  # Deliver at the lock exit after popleft, not inside the trace.
    except BaseException as error:
        producer_errors.append(repr(error))


class HoldsOuterWrite:
    def __init__(self, target):
        self.target = target

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        if text == 'A\n':
            if TERMINAL:
                a_started.set()
                assert w2_done.wait(20), 'the direct producers never finished queueing'
                return self.target.write(text)
            written = self.target.write(text)
            a_started.set()
            return written
        return self.target.write(text)

    def flush(self):
        self.target.flush()


class TwoDirectProducers(logging.StreamHandler):
    # The record named outer starts the two producers and writes A; any other record writes its
    # message.
    def handle(self, record):
        if record.getMessage() != 'outer':
            self.stream.write(record.getMessage() + '\n')
            return True
        self.collector = _own_emit.collection_for(self)
        for index in (1, 2):
            worker = threading.Thread(
                target=contextvars.copy_context().run, args=(self.produce, index), daemon=True
            )
            workers.append(worker)
            worker.start()
        self.stream.write('A\n')
        return True

    def produce(self, index):
        try:
            assert a_started.wait(20), 'A never reached the stream'
            if index == 2:
                assert w1_done.wait(20), 'W1 never returned'
            self.stream.write('W' + str(index) + '\n')
            returned.append(index)
        except BaseException as error:
            producer_errors.append(repr(error))
        finally:
            (w1_done if index == 1 else w2_done).set()


def _take_over():
    # Takeover waits for each call of root's handlers that is still counted.
    root = logging.getLogger()
    saved = root.handlers[:]
    root.handlers[:] = [handler]
    try:
        with _run_common.defer_console_logging(hold_now=False) as console:
            console.start_holding()
    finally:
        root.handlers[:] = saved


previous = sys.stderr
sys.stderr = HoldsOuterWrite(previous)
try:
    handler = TwoDirectProducers(sys.stderr)
    logger = logging.getLogger('own-handle-interrupt-before-drain-write')
    logger.propagate = False
    logger.handlers[:] = [handler]
    if TERMINAL and MODE == 'after-pop-sigint':
        helper = threading.Thread(target=_hold_dequeue_lock, daemon=True)
        workers.append(helper)
        helper.start()
    try:
        sys.settrace(_interrupt_before_write)
        logger.warning('outer')
    except KeyboardInterrupt as error:
        caught.append(type(error).__name__)
    finally:
        sys.settrace(None)
    for worker in workers:
        worker.join(20)
        assert not worker.is_alive(), 'a producer or the lock holder did not end'
    assert producer_errors == [], producer_errors
    assert returned == [1, 2], returned
    sys.stderr.write('injected: ' + repr(bool(injected)) + '\n')
    sys.stderr.write('caught: ' + repr(caught) + '\n')
    sys.stderr.write('restored: ' + repr(handler.stream is sys.stderr) + '\n')
    _returned_or_exit(_take_over)
    logger.warning('next')
finally:
    sys.stderr = previous
"""
)
# A, W1 and W2 once each, in order; on a terminal the interrupt reached the caller, on a pipe there
# was none. Then the stream is restored, takeover returned, and the next record printed at once.
_INTERRUPT_BEFORE_DRAIN_WRITE_PTY = (
    "A\nW1\nW2\ninjected: True\ncaught: ['KeyboardInterrupt']\nrestored: True\nreturned\nnext\n"
)
_INTERRUPT_BEFORE_DRAIN_WRITE_PIPE = (
    "A\nW1\nW2\ninjected: False\ncaught: []\nrestored: True\nreturned\nnext\n"
)


@pytest.mark.parametrize(
    "source",
    (
        pytest.param("MODE = 'before-pop'\n" + _INTERRUPT_BEFORE_DRAIN_WRITE, id="before-pop"),
        pytest.param(
            "MODE = 'after-pop-sigint'\n" + _INTERRUPT_BEFORE_DRAIN_WRITE, id="after-pop-sigint"
        ),
    ),
)
def test_interrupt_before_write_starts_in_drain_keeps_entry_and_restores(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """Two copied-context direct producers queue W1 and W2 behind the outer call's held A.
    A trace raises ``KeyboardInterrupt`` on ``_write_then_mark``'s call event before its pop,
    or parks main at the line that takes its dequeue lock, found in the function's code object,
    while a helper holds that lock and uses ``_thread.interrupt_main()``. In the latter case the
    trace is removed before real SIGINT arrives just after the pop. A, W1 and W2 each print once
    in order, the interrupt reaches the caller, and the handler's stream is restored. Then the
    TUI's console deferral on root takes over and returns under a watchdog that only guards
    against a hang, so the interrupted call is no longer counted; once the deferral is released,
    a next record logged through the handler prints at once, so no write is left queued. On a
    pipe no collection or interrupt occurs. Owners: ``_own_emit._Writes._write_then_mark`` and
    ``_own_emit._Writes.drain``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-interrupt-before-drain-write", source)

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _INTERRUPT_BEFORE_DRAIN_WRITE_PTY.encode(), pty_result
    assert pipe_result.stderr == _INTERRUPT_BEFORE_DRAIN_WRITE_PIPE.encode(), pipe_result


# Root's only handler, beneath the TUI's console deferral with hold_now=False: an own handle, no
# emit of its own, that gives the record to the base handle, whose formatter writes HD: and the
# message. The threads named chain-a and chain-b log one warning again and again, their calls in
# a chain: a call begins, which lets the call before it, on the other thread, return; it hands
# its record on only once that call has returned to its thread; and it returns only once the
# next call has begun. So a chained call runs at every moment, and only the first one's record
# is written: every later one is a repeat. Once 100 calls have begun, takeover starts in a
# thread named takeover and must return within 30 seconds while the chain still runs. Then the
# chain stops, and held:, logged after takeover, is held and prints at release.
_TAKEOVER_BESIDE_CHAINED_CALLS = (
    _THREAD_HELPERS
    + r"""
import logging, sys
from pivot.cli import _run_common

chain = threading.Condition()  # guards begun and returned; notified whenever either grows
begun = 0  # chained calls whose handle has begun
returned = 0  # chained calls that have returned to their thread
running = threading.Event()  # 100 chained calls have begun
stop = threading.Event()  # lets the chain stop
written = []  # each message that the own handle wrote, in order


def _wait_for(predicate, what):
    # With chain held: wait at most 30 seconds until predicate holds or stop is set.
    if not chain.wait_for(lambda: predicate() or stop.is_set(), 30):
        errors.append('waited 30 seconds for ' + what)


class Chained(logging.StreamHandler):
    def handle(self, record):
        global begun
        chained = threading.current_thread().name.startswith('chain-')
        if chained:
            with chain:
                index = begun
                begun += 1
                if begun == 100:
                    running.set()
                chain.notify_all()
                _wait_for(lambda: returned >= index, 'the call before ' + str(index))
        passed = super().handle(record)
        if passed:
            written.append(record.getMessage())
        if chained:
            with chain:
                _wait_for(lambda: begun > index + 1, 'the call after ' + str(index))
        return bool(passed)


def _keep_logging(root):
    global returned
    while not stop.is_set():
        root.warning('same:' + RAW)
        with chain:
            returned += 1
            chain.notify_all()


handler = Chained(sys.stderr)
handler.setFormatter(logging.Formatter('HD:%(message)s'))
root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [handler]
try:
    with _run_common.defer_console_logging(hold_now=False) as console:
        chain_threads = [_started(name, _keep_logging, root) for name in ('chain-a', 'chain-b')]
        takeover = None
        try:
            assert running.wait(30), ('the chain never reached 100 calls', errors)
            takeover = _started('takeover', console.start_holding)
            takeover.join(30)
            assert not takeover.is_alive(), 'takeover did not return while the chain ran'
            assert all(thread.is_alive() for thread in chain_threads), ('chain stopped', errors)
        finally:
            with chain:
                stop.set()
                chain.notify_all()
            for thread in chain_threads:
                thread.join(30)
            if takeover is not None:
                takeover.join(30)
        assert not any(thread.is_alive() for thread in chain_threads), 'the chain did not end'
        assert errors == [], errors
        assert written == ['same:' + RAW], written
        root.warning('held:' + RAW)
        assert written == ['same:' + RAW], ('printed during the TUI', written)
finally:
    root.handlers[:] = saved
"""
)
# The first warning, then held: at release: the native line, on a terminal and a pipe alike.
_CHAINED_LINES = f"HD:same:{_VISIBLE}\nHD:held:{_VISIBLE}\n"


def test_console_takeover_returns_while_chained_calls_keep_an_own_handle_running(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Beneath the TUI's console deferral, two threads log through the root handler's own
    ``handle`` in a chain: each call returns only once the next call, on the other thread, has
    begun, so a call runs at every moment. Takeover marks the TUI started and waits only for
    the calls that were running then, which end as the chain goes on, so it returns within 30
    seconds while the chain still runs. The repeated warning prints once, before the TUI, and a
    warning logged after takeover is held and prints at release, each the native line, on a
    terminal and a pipe alike. Owner: ``_ConsoleDeferral.start_holding``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-chained-takeover", _TAKEOVER_BESIDE_CHAINED_CALLS
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _CHAINED_LINES.encode())


# =============================================================================
# Logger.callHandlers' own warning when no handler and no lastResort take a record
# =============================================================================

# A logger whose name holds the fragment, with no handler and propagate off, logs two warnings
# while logging.lastResort is None. Logger.callHandlers then writes its own warning that names the
# logger, once for the logger's manager, so the second record writes nothing.
_NO_HANDLER_AND_NO_LAST_RESORT = r"""
import logging

unhandled = logging.getLogger('unhandled:' + RAW)
unhandled.propagate = False
previous = logging.lastResort
logging.lastResort = None
try:
    unhandled.warning('first')
    unhandled.warning('second')
finally:
    logging.lastResort = previous
"""
# The warning once, the logger's name escaped, on a terminal and a pipe alike.
_NO_HANDLER_LINE = f'No handlers could be found for logger "unhandled:{_VISIBLE}"\n'


def test_warning_that_no_handler_was_found_escapes_the_loggers_name(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """With ``logging.lastResort`` None, a warning on a logger that has no handler and does not
    propagate makes ``Logger.callHandlers`` write its own warning naming the logger, once. The
    name is outside text that the pipeline chose, so its control characters show escaped, on a
    terminal and a pipe alike. Owner: ``_own_emit.call_handlers``."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "no-handler-warning", _NO_HANDLER_AND_NO_LAST_RESORT
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _NO_HANDLER_LINE.encode())
