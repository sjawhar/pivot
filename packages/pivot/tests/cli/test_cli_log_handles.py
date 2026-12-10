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
