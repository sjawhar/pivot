from __future__ import annotations

import pytest

from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

_VISIBLE = cases.VISIBLE_FRAGMENT
_RAW = cases.FRAGMENT


# =============================================================================
# c-log-custom row i (22): a StreamHandler subclass's own handle with no emit of its own, which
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
    """c-log-custom row i (22), class-defined, on a pipe: the own ``handle``'s write prints as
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
    """c-log-custom row i (22), bound on the instance through ``types.MethodType``, as a class's
    callable object whose missing attributes raise, and as an instance's callable object whose
    ``__class__`` raises, neither of which is read: on a terminal the whole ``handle`` call shows
    escaped once, and on a pipe each write prints as the class-defined handle's does."""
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
    """c-log-custom row i (22), deferral control: the TUI's console deferral wrapper on a plain
    root ``StreamHandler``, alone or inside another, starts no collection, so the native
    formatter's own TAB prints raw on a terminal and a pipe alike, once."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-deferral-plain", _PLAIN_HANDLER + logged
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _NATIVE_LINE.encode())


@pytest.mark.parametrize(
    "source",
    (pytest.param(_CLASS_HANDLE, id="class"), pytest.param(_INSTANCE_HANDLE, id="instance")),
)
def test_console_deferral_collects_the_own_handle_that_it_wraps(
    terminal_probe_driver: terminal_probe.Probe, source: str
) -> None:
    """c-log-custom row i (22), deferral control: beneath the TUI's console deferral wrapper on
    root, an own ``handle``, class-defined or bound on the instance, is still collected for its
    whole call on a terminal, and prints as written on a pipe, once."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-deferral", source + _LOGGED_THROUGH_DEFERRAL
    )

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


# Root's only handler, beneath the TUI's console deferral with hold_now=False, in two scenarios,
# each with its own handler, process stderr and events. Takeover starts in a thread named
# takeover while the record passing-<name> is still in a call of the handler. Once takeover has
# marked the TUI started and let the handler's lock go, it has still not returned two seconds
# later, since it waits for the running call; probe-<name>, logged then, is held. Takeover ends
# only after the passing record's collected write and flush; held-<name>, logged after takeover,
# is held too, and both held records print at release. (a) passing-a waits inside its own handle.
# (b) On a terminal only, where a call writes its collection after its own handle returns:
# passing-b waits after its own handle has returned, as it next takes the handler's lock, before
# its collected write.
_TAKEOVER_BESIDE_OWN_HANDLE = r"""
import logging, sys, threading
from pivot.cli import _run_common

TERMINAL = sys.stderr.isatty()


class Steps:
    # The events that order one scenario's threads; each wait on one is bounded.
    def __init__(self):
        self.inside = threading.Event()  # passing-a's own handle has written and waits
        self.gate = threading.Event()  # lets passing-a's own handle return
        self.handled = threading.Event()  # passing-b's own handle returns
        self.paused = threading.Event()  # passing-b waits before it takes the handler's lock
        self.resume = threading.Event()  # lets passing-b take it
        self.takeover_released = threading.Event()  # takeover has let the handler's lock go


class Recording:
    # The process's stderr for a scenario: it keeps each write and passes it on to the real
    # stream, and notes in order each write and flush of a thread named passing-*.
    def __init__(self, target):
        self.target = target
        self.writes = []
        self.order = []

    def isatty(self):
        return self.target.isatty()

    def write(self, text):
        self._note('write')
        self.writes.append(text)
        return self.target.write(text)

    def flush(self):
        self._note('flush')
        self.target.flush()

    def _note(self, kind):
        if threading.current_thread().name.startswith('passing-'):
            self.order.append(kind)


class StepLock:
    # A handler's RLock, forwarding each use to it, through acquire and a with statement alike.
    # The thread named takeover sets takeover_released each time it lets the lock go. Once its
    # own handle has returned, the thread named passing-b sets paused and waits for resume before
    # it takes the lock. A wait of 60 seconds raises, so a missed signal fails the case; it
    # outlasts each of the main thread's waits, so a lock held across a call fails the main one.
    def __init__(self, lock, steps):
        self.lock = lock
        self.steps = steps

    def acquire(self):
        if threading.current_thread().name == 'passing-b' and self.steps.handled.is_set():
            self.steps.paused.set()
            assert self.steps.resume.wait(60), 'passing-b was never resumed'
        if not self.lock.acquire(timeout=60):
            raise RuntimeError('waited 60 seconds for the handler lock')
        return True

    def release(self):
        self.lock.release()
        if threading.current_thread().name == 'takeover':
            self.steps.takeover_released.set()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *details):
        self.release()

    def __getattr__(self, name):
        return getattr(self.lock, name)


class WritesWhenPassing(logging.StreamHandler):
    # An own handle, no emit of its own: once its filters pass a record, it writes HD: and the
    # message to its stream; passing-a's call then waits at the gate, passing-b's returns.
    def __init__(self, stream, steps):
        super().__init__(stream)
        self.lock = StepLock(self.lock, steps)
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
    sink = sys.stderr = Recording(previous)
    handler = WritesWhenPassing(sink, steps)
    root.handlers[:] = [handler]
    with _run_common.defer_console_logging(hold_now=False) as console:
        passing = _started('passing-' + name, _log, 'passing-' + name + ':' + RAW)
        takeover = None
        try:
            assert reached.wait(30), ('passing-' + name + ' never reached its wait', errors)
            takeover = _started('takeover', _take_over, console, sink)
            assert steps.takeover_released.wait(30), ('takeover kept the handler lock', errors)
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
    handler's lock, marks the TUI started, lets the lock go and waits: it has not returned two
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
# writes: collected and escaped once on a terminal, as written on a pipe. offloads: the native
# line, on a terminal and a pipe alike.
_HELD_WRITES_PTY = f"HD:{_VISIBLE}\n"
_HELD_WRITES_PIPE = f"HD:{_RAW}\n"
_HELD_OFFLOADS_LINE = f"E:{_VISIBLE}\n"


@pytest.mark.parametrize(
    ("handler_source", "expected_pty", "expected_pipe"),
    (
        pytest.param(_HELD_WRITES, _HELD_WRITES_PTY, _HELD_WRITES_PIPE, id="writes"),
        pytest.param(_HELD_OFFLOADS, _HELD_OFFLOADS_LINE, _HELD_OFFLOADS_LINE, id="offloads"),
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
    and a pipe alike."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-held-at-exit", _HELD_AT_EXIT + handler_source
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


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


# Root's only handler, beneath the TUI's console deferral with hold_now=False, one deferral for
# each of two handlers. Each own handle filters its record, then gives it to the base handle,
# which filters it again: on the logging thread for here:, and on a one-thread pool for pooled:,
# waited for at most 30 seconds.
_FILTERED_TWICE = r"""
import concurrent.futures, logging, sys
from pivot.cli import _run_common

pool = concurrent.futures.ThreadPoolExecutor(1)


class FiltersHere(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(record)


class FiltersThenPools(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return pool.submit(super().handle, record).result(timeout=30)


root = logging.getLogger()
saved = root.handlers[:]
try:
    for name, handler_class in (('here', FiltersHere), ('pooled', FiltersThenPools)):
        handler = handler_class(sys.stderr)
        handler.setFormatter(logging.Formatter('E:%(message)s'))
        root.handlers[:] = [handler]
        with _run_common.defer_console_logging(hold_now=False):
            root.warning(name + ':' + RAW)
finally:
    root.handlers[:] = saved
    pool.shutdown(wait=True)
"""
# Root's only handler, beneath the TUI's console deferral with hold_now=False: its own handle lets
# the base handle filter and emit the record, and then the call on the thread named first waits
# at the gate. The thread named second logs an equal warning, a record of its own, while first's
# call waits.
_OVERLAPPING_EQUAL_WARNINGS = r"""
import logging, sys, threading
from pivot.cli import _run_common

inside = threading.Event()  # first's call has emitted its record and waits
gate = threading.Event()  # lets first's call return


class WaitsAfterEmitting(logging.StreamHandler):
    def handle(self, record):
        handled = super().handle(record)
        if threading.current_thread().name == 'first':
            inside.set()
            assert gate.wait(60), 'the gate was never opened'
        return handled


handler = WaitsAfterEmitting(sys.stderr)
handler.setFormatter(logging.Formatter('E:%(message)s'))
root = logging.getLogger()
saved = root.handlers[:]
errors = []


def _log_from_thread():
    try:
        root.warning('same:' + RAW)
    except BaseException as error:
        errors.append(error)


threads = {
    name: threading.Thread(target=_log_from_thread, name=name, daemon=True)
    for name in ('first', 'second')
}
root.handlers[:] = [handler]
try:
    with _run_common.defer_console_logging(hold_now=False):
        try:
            threads['first'].start()
            assert inside.wait(30), ('first never emitted its record', errors)
            threads['second'].start()
            threads['second'].join(30)
            assert not threads['second'].is_alive(), 'second did not end while first waited'
        finally:
            gate.set()
            for thread in threads.values():
                if thread.ident is not None:
                    thread.join(30)
finally:
    root.handlers[:] = saved
assert not any(thread.is_alive() for thread in threads.values()), 'a thread did not end'
assert errors == [], errors
"""
# Each warning once, on a terminal and a pipe alike.
_FILTERED_TWICE_LINES = f"E:here:{_VISIBLE}\nE:pooled:{_VISIBLE}\n"
_EQUAL_WARNING_LINE = f"E:same:{_VISIBLE}\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param(_FILTERED_TWICE, _FILTERED_TWICE_LINES, id="filtered-twice"),
        pytest.param(_OVERLAPPING_EQUAL_WARNINGS, _EQUAL_WARNING_LINE, id="overlapping-equal"),
    ),
)
def test_console_deferral_prints_a_twice_filtered_or_overlapping_equal_warning_once(
    terminal_probe_driver: terminal_probe.Probe, source: str, expected: str
) -> None:
    """Beneath the TUI's console deferral, before the TUI starts, a warning that its filter
    accepts is claimed for its record there and then. (a) An own ``handle`` that filters its
    record and then lets the base ``handle`` filter it again, on the same thread or on a
    one-thread pool, prints the warning once: the second filter accepts the claiming record
    itself. (b) Two overlapping calls of the handler's own ``handle``, from two threads, with
    two distinct but equal warning records: the first call emits and waits, and the second
    call's record, filtered while the first call still runs, is a repeat, so the warning prints
    once. On a terminal and a pipe alike."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "own-handle-deferral-claims", source)

    probe_helpers._helper_assert_matching_pair(probe, root, expected.encode())


# A handler on a logger of its own, whose stream is the case's stderr, Gated, and whose lock is a
# SignalingLock. The call on the thread named decider takes the handler's lock to read the stream
# that decides the call; the first time decider asks the stream's isatty, it waits to be let go,
# which happens once the thread named setter, calling setStream with an io.StringIO, has started
# to take the handler's lock. Decider's own handle then waits at the gate; once setStream has
# returned, a third thread logs C: and ends, and the gate opens. Then the handler's stream is the
# new one, and the main thread writes the new stream's text to stderr as written.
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


class SignalingLock:
    # A handler's RLock, forwarding each use to it, through acquire and a with statement alike.
    # The thread named setter sets attempted as it starts to take the lock. A wait of 30 seconds
    # raises, so two threads that take two locks in opposite orders fail the case, not hang it.
    def __init__(self, lock):
        self.lock = lock
        self.attempted = threading.Event()

    def acquire(self):
        if threading.current_thread().name == 'setter':
            self.attempted.set()
        if not self.lock.acquire(timeout=30):
            raise RuntimeError('waited 30 seconds for the handler lock')
        return True

    def release(self):
        self.lock.release()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *details):
        self.release()

    def __getattr__(self, name):
        return getattr(self.lock, name)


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
    handler.lock = SignalingLock(handler.lock)
    logger = logging.getLogger('own-handle-set-while-deciding')
    logger.propagate = False
    logger.handlers[:] = [handler]
    try:
        threads['decider'] = _started('decider', _log, 'D')
        assert gated.asked.wait(30), ('the decider never asked its stream', errors)
        threads['setter'] = _started('setter', _set_stream, log_file)
        assert handler.lock.attempted.wait(30), ('setStream never tried the lock', errors)
        gated.let_go.set()
        assert inside.wait(30), ("the decider's own handle never ran", errors)
        threads['setter'].join(30)
        assert not threads['setter'].is_alive(), 'setStream did not return'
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
sys.stderr.write(log_file.getvalue())
"""
# The new stream's text, on a terminal and a pipe alike: the third call's line, the formatter's
# text as written, since that stream is no process stream. The old stream gets nothing.
_SET_WHILE_DECIDING_LINE = f"E:C:{_RAW}\n"


def test_set_stream_made_while_an_own_handle_call_decides_on_its_stream_is_kept(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A call of a handler's own ``handle`` reads the stream that decides the call, makes its
    collector and puts its stand-in in place in one step under the handler's lock, so a
    ``setStream`` from another thread, made while that read runs the stream's ``isatty``, waits
    for the lock and lands after the stand-in is in place. It is not lost: a record that a third
    thread logs while the call still runs goes to the new stream, not the old one, and the
    handler ends on the new stream, on a terminal and a pipe alike."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-set-while-deciding", _SET_WHILE_DECIDING
    )

    probe_helpers._helper_assert_matching_pair(probe, root, _SET_WHILE_DECIDING_LINE.encode())


# An own-handle handler whose own handle gives a record that its filters passed to the base
# handle, which filters it again. A filter may return a LogRecord to stand in for the one it was
# given (Python 3.12+). (a) Its first filter returns a copy of the record, so each of the two
# filter runs sees a new copy.
_REPLACING_FILTER = r"""
import copy, logging, sys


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
name = 'replaced'
"""
# (b) Its own handle gives the base handle a copy of the record that its filters passed.
_COPYING_HANDLE = r"""
import copy, logging, sys


class CopiesThenHandles(logging.StreamHandler):
    def handle(self, record):
        if not self.filter(record):
            return False
        return super().handle(copy.copy(record))


handler = CopiesThenHandles(sys.stderr)
name = 'copied'
"""
# The handler as root's only handler, a warning logged once beneath the TUI's console deferral
# with hold_now=False.
_LOGGED_ONCE_THROUGH_DEFERRAL = r"""
from pivot.cli import _run_common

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
# Each warning once, on a terminal and a pipe alike.
_REPLACED_LINE = f"E:replaced:{_VISIBLE}\n"
_COPIED_LINE = f"E:copied:{_VISIBLE}\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        pytest.param(_REPLACING_FILTER, _REPLACED_LINE, id="replacing-filter"),
        pytest.param(_COPYING_HANDLE, _COPIED_LINE, id="copying-handle"),
    ),
)
def test_console_deferral_claim_admits_a_replaced_or_copied_record_of_the_same_call(
    terminal_probe_driver: terminal_probe.Probe, source: str, expected: str
) -> None:
    """Beneath the TUI's console deferral, before the TUI starts, a warning that its filter
    accepts is claimed for the wrapped call that runs, not for one record object, so the same
    call's filter accepts it again in another record: (a) a filter that returns a copy in the
    record's place, so that the own ``handle``'s filter and the base ``handle``'s each see a
    new copy, and (b) an own ``handle`` that gives the base ``handle`` a copy of the record its
    filters passed. Each prints its warning once, on a terminal and a pipe alike."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-deferral-copies", source + _LOGGED_ONCE_THROUGH_DEFERRAL
    )

    probe_helpers._helper_assert_matching_pair(probe, root, expected.encode())


# Root's only handler, beneath the TUI's console deferral with hold_now=False: an own handle, no
# emit of its own, that writes HD: and the message to its stream once its filters pass the
# record, and then, in every call, waits up to a millisecond for stop, holding no lock, as a
# handle that waits on I/O does. The thread named logger logs one warning again and again, with
# no gap between calls, until stop is set: only the first passes the filters, and every later one
# is a repeat. Once logger has logged 100, takeover starts in a thread named takeover and must
# return within 30 seconds while logger still logs. Then logger stops, and held:, logged after
# takeover, is held and prints at release.
_TAKEOVER_BESIDE_SUSTAINED_LOGGING = r"""
import logging, sys, threading
from pivot.cli import _run_common

running = threading.Event()  # logger has logged 100 records
stop = threading.Event()  # lets logger stop
written = []  # each message that the own handle wrote, in order
errors = []


class WritesThenWaits(logging.StreamHandler):
    def handle(self, record):
        passed = self.filter(record)
        if passed:
            written.append(record.getMessage())
            self.stream.write('HD:' + record.getMessage() + '\n')
        # Each call blocks briefly with no lock held, as a handle doing I/O does, so calls
        # follow each other with none free between them; takeover must not wait for that.
        stop.wait(0.001)
        return bool(passed)


def _keep_logging():
    try:
        logged = 0
        while not stop.is_set():
            root.warning('same:' + RAW)
            logged += 1
            if logged == 100:
                running.set()
    except BaseException as error:
        errors.append(error)


def _take_over(console):
    try:
        console.start_holding()
    except BaseException as error:
        errors.append(error)


def _started(name, target, *args):
    thread = threading.Thread(target=target, args=args, name=name, daemon=True)
    thread.start()
    return thread


root = logging.getLogger()
saved = root.handlers[:]
root.handlers[:] = [WritesThenWaits(sys.stderr)]
try:
    with _run_common.defer_console_logging(hold_now=False) as console:
        logger = _started('logger', _keep_logging)
        takeover = None
        try:
            assert running.wait(30), ('logger never logged 100 records', errors)
            takeover = _started('takeover', _take_over, console)
            takeover.join(30)
            assert not takeover.is_alive(), 'takeover did not return while logger kept logging'
            assert logger.is_alive(), ('logger stopped before takeover returned', errors)
        finally:
            stop.set()
            logger.join(30)
            if takeover is not None:
                takeover.join(30)
        assert not logger.is_alive(), 'logger did not end'
        assert errors == [], errors
        assert written == ['same:' + RAW], written
        root.warning('held:' + RAW)
        assert written == ['same:' + RAW], ('printed during the TUI', written)
finally:
    root.handlers[:] = saved
"""
# The first warning, then held: at release: collected and escaped once on a terminal, as
# written on a pipe.
_SUSTAINED_PTY = f"HD:same:{_VISIBLE}\nHD:held:{_VISIBLE}\n"
_SUSTAINED_PIPE = f"HD:same:{_RAW}\nHD:held:{_RAW}\n"


def test_console_takeover_returns_while_a_thread_keeps_logging_through_an_own_handle(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Beneath the TUI's console deferral, takeover returns within 30 seconds while another
    thread keeps logging through the root handler's own ``handle``, with no gap between calls,
    each call waiting with no lock held: takeover waits only for the calls that started before
    it marked the TUI started, and every later call's filter sees the TUI started. The repeated
    warning prints once, before the TUI, and a warning logged after takeover is held and prints
    at release: on a terminal each is collected and escaped once, and on a pipe each prints as
    written."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "own-handle-sustained-takeover", _TAKEOVER_BESIDE_SUSTAINED_LOGGING
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)

    assert pty_result.stderr == _SUSTAINED_PTY.encode(), pty_result
    assert pipe_result.stderr == _SUSTAINED_PIPE.encode(), pipe_result
