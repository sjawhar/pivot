from __future__ import annotations

import copy
import io
import logging
import sys
import textwrap
import threading
from typing import override

import pytest

from pivot import cli
from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

# =============================================================================
# A native stack on the wire
# =============================================================================

# Logs one native stack from a frame whose file, function and source line hold controls, to a
# terminal handler, a terminal handler whose filter deep-copies the record, a raw recorder and a
# socket handler, then leaves the socket's actual wire bytes for a receiver.
_SOCKET_SENDER = r"""
import copy, json, linecache, logging, logging.handlers, pathlib, sys, traceback, types
logger = logging.getLogger('socket-stack')
logger.setLevel(logging.WARNING)
logger.propagate = False
sent, originals = [], []
filename, function = 'source' + RAW + '.py', 'emit' + RAW

class Unsent(logging.handlers.SocketHandler):
    # What makePickle returns is what a receiver reads; nothing connects.
    def send(self, data):
        sent.append(data)

class Recorded(logging.Handler):
    def emit(self, record):
        originals.append(record)

class DeepCopy(logging.Filter):
    def filter(self, record):
        return copy.deepcopy(record)

direct = logging.StreamHandler(sys.stderr)
copied = logging.StreamHandler(sys.stderr)
copied.addFilter(DeepCopy())
for handler in (direct, copied):
    handler.setFormatter(logging.Formatter('%(funcName)s:%(message)s'))
logger.handlers[:] = [direct, copied, Recorded(), Unsent('127.0.0.1', 9)]
source = (
    "def emit():\n"
    "    frames = traceback.format_stack(); "
    "logger.warning('socket=%s', RAW, stack_info=True)  # source\t\x1b\u202e\n"
    "    return frames\n"
)
linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
namespace = dict(globals())
exec(compile(source, filename, 'exec'), namespace)
emit = types.FunctionType(
    namespace['emit'].__code__.replace(co_name=function, co_qualname=function), namespace
)
expected = 'Stack (most recent call last):\n' + ''.join(emit()).removesuffix('\n')
(original,), (payload,) = originals, sent
assert original.stack_info == expected, original.stack_info
assert (original.pathname, original.lineno, original.funcName) == (filename, 2, function)
pathlib.Path('socket-record.bin').write_bytes(payload)
pathlib.Path('socket-expected.json').write_text(json.dumps(
    {'stack': expected, 'msg': 'socket=' + RAW, 'caller': [filename, 2, function]}
))
"""

# A receiver with only the standard library: `-I -S` leaves Pivot off its path.
_SOCKET_RECEIVER = textwrap.dedent(
    r"""
    import importlib.util, json, logging, pathlib, pickle, struct
    assert importlib.util.find_spec('pivot') is None, 'the receiver must run without Pivot'
    payload = pathlib.Path('socket-record.bin').read_bytes()
    (length,) = struct.unpack('>L', payload[:4])
    assert length == len(payload) - 4, (length, len(payload))
    record = logging.makeLogRecord(pickle.loads(payload[4:]))
    expected = json.loads(pathlib.Path('socket-expected.json').read_text())
    assert type(record.stack_info) is str, type(record.stack_info)
    assert record.stack_info == expected['stack'], record.stack_info
    assert (record.msg, record.args) == (expected['msg'], None), record.__dict__
    assert [record.pathname, record.lineno, record.funcName] == expected['caller'], record.__dict__
    print('plain stack received')
    """
)


def test_native_stack_reaches_a_receiver_without_pivot_as_plain_text(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A socket record's native stack unpickles as Python's plain text where Pivot cannot be
    imported, while each terminal handler, one fed a deep copy included, keeps the stack's
    layout with its outside fields escaped."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(probe, "socket-stack", _SOCKET_SENDER)

    sent = probe.run(root, "--quiet", "list")
    received = probe.run(root, "-I", "-S", "-c", _SOCKET_RECEIVER, executable=probe.python)

    assert received == terminal_probe.Capture(0, b"plain stack received\n", b""), received
    assert sent.status == 0 and sent.stdout == b"", sent
    shown = sent.stderr[: len(sent.stderr) // 2]
    assert sent.stderr == shown * 2, "a deep-copied record must show the same native stack"
    visible = cases.VISIBLE_FRAGMENT
    header = "emit" + visible + ":socket=" + visible + "\nStack (most recent call last):\n"
    frame = '  File "source' + visible + '.py", line 2, in emit' + visible + "\n"
    assert shown.startswith(header.encode()), sent
    assert frame.encode() in shown, sent
    assert shown.endswith(b"# source\\x09\\x1b\\u202e\n"), sent
    assert not any(control in sent.stderr for control in (b"\r", b"\t", b"\x1b")), sent
    assert "\u202e".encode() not in sent.stderr, sent


# =============================================================================
# A message conversion fails
# =============================================================================

# Accepted records whose message conversion fails (arguments that do not convert, an
# argument's or a message's __str__ that raises, one whose __repr__ raises too), each logged from
# a frame whose file, function and source line hold controls, and whose errors carry them. One
# terminal handler reports with Python's default handleError, one with its own; a raw handler
# follows. A RecursionError, then a well-formed record, then lastResort and Pivot's root handler.
_CONVERSION = r"""
import linecache, logging, sys, types
logging.raiseExceptions = RAISE
logger = logging.getLogger('conversion')
logger.setLevel(logging.WARNING)
logger.propagate = False
filtered, reported, raw = [], [], []
filename, function = 'source' + RAW + '.py', 'emit' + RAW
source = (
    "class Unprintable:\n"
    "    def __str__(self):\n"
    "        raise ValueError(RAW)  # str\t\x1b\u202e\n"
    "class Unrepresentable(Unprintable):\n"
    "    def __repr__(self):\n"
    "        raise ValueError(RAW)\n"
    "class Recursive:\n"
    "    def __str__(self):\n"
    "        raise RecursionError(RAW)\n"
    "def emit(target, message, *args):\n"
    "    target.warning(message, *args)  # emit\t\x1b\u202e\n"
)
linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
namespace = dict(globals())
exec(compile(source, filename, 'exec'), namespace)
emit = types.FunctionType(
    namespace['emit'].__code__.replace(co_name=function, co_qualname=function), namespace
)

class Filtered(logging.Filter):
    def filter(self, record):
        filtered.append((record, record.__dict__.copy()))
        return True

class Reporting(logging.StreamHandler):
    def handleError(self, record):
        reported.append((record, sys.exception()))

class Raw(logging.Handler):
    def emit(self, record):
        raw.append((record, record.__dict__.copy()))

default = logging.StreamHandler(sys.stderr)
default.setFormatter(logging.Formatter('default:%(message)s'))
custom = Reporting(sys.stderr)
custom.setFormatter(logging.Formatter('custom:%(message)s'))
for handler in (default, custom):
    handler.addFilter(Filtered())
logger.handlers[:] = [default, custom, Raw()]
unprintable, unrepresentable = namespace['Unprintable'](), namespace['Unrepresentable']()
calls = (
    ('count=%d', (RAW,)),
    ('value=%s', (unprintable,)),
    (unprintable, ()),
    (unrepresentable, ()),
)
for message, args in calls:
    emit(logger, message, *args)
records = [record for record, _ in raw]
assert [(record.msg, record.args) for record in records] == list(calls), records
assert [record for record, _ in filtered] == [record for record in records for _ in (1, 2)]
assert all(record.__dict__ == snapshot for record, snapshot in filtered + raw)
assert [(record, type(error)) for record, error in reported] == [
    (records[0], TypeError), (records[1], ValueError),
    (records[2], ValueError), (records[3], ValueError),
], reported
assert all(error.args == (RAW,) for _, error in reported[1:]), reported

try:
    emit(logger, 'value=%s', namespace['Recursive']())
except RecursionError as error:
    assert error.args == (RAW,), error.args
else:
    raise AssertionError('a RecursionError was reported instead of raised')
assert (len(reported), len(raw)) == (4, 4), 'a RecursionError must end the handler chain'

emit(logger, 'after=%s', RAW)
fallback = logging.getLogger('conversion-fallback')
fallback.propagate = False
emit(fallback, 'fallback=%d', RAW)
emit(logging.getLogger('conversion-root'), 'root=%d', RAW)
"""

_VISIBLE = cases.VISIBLE_FRAGMENT
_SHOWN_ARGS = repr(cases.FRAGMENT)
_CALLER = (
    f'  File "source{_VISIBLE}.py", line 11, in emit{_VISIBLE}\n'
    "    target.warning(message, *args)  # emit\\x09\\x1b\\u202e\n"
)
# Each fragment of Python's default report, with the number of times it shows when
# logging.raiseExceptions is on: the six default reports' headers, their errors, the frames of a
# raising __str__, each report's call stack ending at the logging caller, and the messages and
# arguments of each record.
_REPORT_FRAGMENTS = (
    ("--- Logging error ---\nTraceback (most recent call last):\n", 6),
    ("\nTypeError: ", 3),
    ("\nCall stack:\n", 6),
    ("\nValueError: " + _VISIBLE + "\nCall stack:\n", 3),
    ('  File "source' + _VISIBLE + '.py", line 3, in __str__\n', 3),
    ("\n    raise ValueError(RAW)  # str\\x09\\x1b\\u202e\n", 3),
    (_CALLER + "Message: ", 5),
    (_CALLER, 6),
    ("Message: 'count=%d'\nArguments: (" + _SHOWN_ARGS + ",)\n", 1),
    ("Message: 'value=%s'\nArguments: (<", 1),
    ("\nArguments: ()\n", 1),
    ("Message: 'fallback=%d'\nArguments: (" + _SHOWN_ARGS + ",)\n", 1),
    ("Message: 'root=%d'\nArguments: (" + _SHOWN_ARGS + ",)\n", 1),
)


@pytest.mark.parametrize(
    ("raise_exceptions", "reports"),
    (
        pytest.param(False, 0, id="raise-exceptions-off"),
        pytest.param(True, 1, id="raise-exceptions-on"),
    ),
)
def test_message_conversion_failure_follows_the_handler_error_path(
    terminal_probe_driver: terminal_probe.Probe, raise_exceptions: bool, reports: int
) -> None:
    """A terminal record whose message cannot be formatted goes to its handler's error path: its own
    handleError gets the raw original, Python's default report shows on the terminal only with
    logging.raiseExceptions on, with its outside text escaped, and the command and every later
    handler go on. A RecursionError propagates."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe, "conversion-errors", f"RAISE = {raise_exceptions!r}\n" + _CONVERSION
    )

    result = probe.run(root, "--quiet", "list")

    assert result.status == 0 and result.stdout == b"", result
    for fragment, count in _REPORT_FRAGMENTS:
        assert result.stderr.count(fragment.encode()) == count * reports, (fragment, result)
    after = "default:after=" + _VISIBLE + "\ncustom:after=" + _VISIBLE + "\n"
    assert result.stderr.count(after.encode()) == 1, result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result
    assert b"a\nb" not in result.stderr, result


# =============================================================================
# A handler's own formatter fails inside StreamHandler.emit
# =============================================================================

_FORMATTER_FAILURES = r"""
import io, linecache, logging, pathlib, sys, threading, types
from pivot import cli
filename, function = 'formatter' + RAW + '.py', 'format' + RAW
source = (
    "def fail(self, record):\n"
    "    raise ValueError(RAW)  # formatter\t\x1b\u202e\n"
    "def recursive(self, record):\n"
    "    raise RecursionError(RAW)\n"
    "def emit(target):\n"
    "    target.warning('accepted=%s', RAW, extra={'path': RAW})  # caller\t\x1b\u202e\n"
)
linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
namespace = dict(globals())
exec(compile(source, filename, 'exec'), namespace)
fail = types.FunctionType(
    namespace['fail'].__code__.replace(co_name=function, co_qualname=function), namespace
)
emit = namespace['emit']

class Broken(logging.Formatter):
    format = fail

class Recursive(logging.Formatter):
    format = namespace['recursive']

def _helper_run():
    if AFTER_MAIN:
        threading.main_thread().join()
        assert not threading.main_thread().is_alive()
    logging.raiseExceptions = RAISE
    originals, snapshots, custom_errors, delegated_errors, raw = [], [], [], [], []

    class Remember(logging.Filter):
        def filter(self, record):
            originals.append(record)
            snapshots.append(record.__dict__.copy())
            return True

    class Raw(logging.Handler):
        def emit(self, record):
            raw.append(record)

    class Custom(logging.StreamHandler):
        def handleError(self, record):
            custom_errors.append((record, sys.exception()))

    class Delegating(logging.StreamHandler):
        def handleError(self, record):
            delegated_errors.append((record, sys.exception()))
            super().handleError(record)

    class Raising(logging.StreamHandler):
        def handleError(self, record):
            assert sys.exception().args == (RAW,)
            raise LookupError('custom failure')

    logger = logging.getLogger('formatter-emission')
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    logger.addFilter(Remember())
    stored = io.StringIO()
    default, custom, delegated = (
        logging.StreamHandler(sys.stderr), Custom(sys.stderr), Delegating(sys.stderr)
    )
    for handler in (default, custom, delegated):
        handler.setFormatter(Broken())
    memory = logging.StreamHandler(stored)
    memory.setFormatter(logging.Formatter('memory:%(path)s:%(message)s'))
    handlers = [default, custom, delegated, Raw(), memory]
    logger.handlers[:] = handlers
    emit(logger)
    (original,), (before,) = originals, snapshots
    assert raw == [original]
    assert original.__dict__ == before | {'message': 'accepted=' + RAW}
    assert stored.getvalue() == 'memory:' + RAW + ':accepted=' + RAW + '\n'
    for errors in (custom_errors, delegated_errors):
        (shown, error), = errors
        assert shown is original
        assert shown.msg == 'accepted=%s' and shown.args == (RAW,)
        assert shown.path == RAW and shown.pathname.endswith('formatter' + RAW + '.py')
        assert isinstance(error, ValueError) and error.args == (RAW,)

    # A nonterminal formatter's default error report also goes to the process's stderr.
    failed_memory = logging.StreamHandler(io.StringIO())
    failed_memory.setFormatter(Broken())
    logger.handlers[:] = [failed_memory, Raw()]
    emit(logger)
    assert raw[-1] is originals[-1]
    assert originals[-1].__dict__ == snapshots[-1]
    assert failed_memory.stream.getvalue() == ''

    recursive = logging.StreamHandler(sys.stderr)
    recursive.setFormatter(Recursive())
    logger.handlers[:] = [recursive, Raw()]
    try:
        emit(logger)
    except RecursionError as error:
        assert error.args == (RAW,)
    else:
        raise AssertionError('a formatter RecursionError was swallowed')
    assert len(raw) == 2

    raising = Raising(sys.stderr)
    raising.setFormatter(Broken())
    logger.handlers[:] = [raising, Raw()]
    try:
        emit(logger)
    except LookupError as error:
        assert error.args == ('custom failure',)
    else:
        raise AssertionError('custom handleError stopped propagating')
    assert len(raw) == 2

    previous_fallback = logging.lastResort
    fallback = logging.StreamHandler(sys.stderr)
    fallback.setFormatter(Broken())
    logging.lastResort = fallback
    try:
        handlerless = logging.getLogger('formatter-fallback')
        handlerless.propagate = False
        emit(handlerless)
    finally:
        logging.lastResort = previous_fallback

    root = logging.getLogger()
    root_handler, = root.handlers
    previous_formatter = root_handler.formatter
    root.addHandler(Raw())
    root_handler.setFormatter(Broken())
    try:
        emit(root)
        assert raw[-1].msg == 'accepted=%s' and raw[-1].args == (RAW,)
        assert raw[-1].path == RAW
    finally:
        root.handlers[:] = [root_handler]
        root_handler.setFormatter(previous_formatter)

    logger.handlers[:] = handlers
    for label, handler in (
        ('default', default), ('custom', custom), ('delegated', delegated)
    ):
        handler.setFormatter(logging.Formatter(label + ':%(message)s'))
    logger.warning('after=%s', RAW, extra={'path': RAW})
    assert (len(custom_errors), len(delegated_errors)) == (1, 1)
    pathlib.Path('formatter-complete').write_text('continued')

if AFTER_MAIN:
    threading.Thread(target=_helper_run, daemon=False).start()
else:
    _helper_run()
"""


@pytest.mark.parametrize(
    ("raise_exceptions", "reports"),
    (
        pytest.param(False, 0, id="raise-exceptions-off"),
        pytest.param(True, 5, id="raise-exceptions-on"),
    ),
)
@pytest.mark.parametrize("after_main", (False, True), ids=("during-main", "after-main"))
def test_accepted_formatter_failures_use_safe_default_reports_and_keep_custom_error_handlers(
    terminal_probe_driver: terminal_probe.Probe,
    raise_exceptions: bool,
    reports: int,
    after_main: bool,
) -> None:
    """A non-daemon thread emits formatter failures after main-thread shutdown in the late
    case; the child process stays alive until that thread finishes."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "formatter-errors",
        f"RAISE = {raise_exceptions!r}\nAFTER_MAIN = {after_main!r}\n" + _FORMATTER_FAILURES,
    )

    result = probe.run(root, "--quiet", "list")

    assert result.status == 0 and result.stdout == b"", result
    assert (root / "formatter-complete").read_text() == "continued", result
    assert result.stderr.count(b"--- Logging error ---\n") == reports, result
    details = f"Message: 'accepted=%s'\nArguments: ({_SHOWN_ARGS},)\n".encode()
    assert result.stderr.count(details) == reports, result
    error_tail = ("\nValueError: " + _VISIBLE + "\nCall stack:\n").encode()
    assert result.stderr.count(error_tail) == reports, result
    frame = f'  File "formatter{_VISIBLE}.py", line 2, in format{_VISIBLE}\n'
    assert result.stderr.count(frame.encode()) == reports, result
    source = b"raise ValueError(RAW)  # formatter\\x09\\x1b\\u202e\n"
    assert result.stderr.count(source) == reports, result
    for label in ("default", "custom", "delegated"):
        assert result.stderr.count((label + ":after=" + _VISIBLE + "\n").encode()) == 1, result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result
    assert b"a\nb" not in result.stderr, result


class _HelperUnwritable:
    def __init__(self) -> None:
        self.attempts: list[str] = list[str]()

    def write(self, text: str) -> int:
        self.attempts.append(text)
        raise OSError("stream closed")


class _HelperRecursiveRepr:
    @override
    def __repr__(self) -> str:
        raise RecursionError("repr")


def _helper_record(message: object, args: tuple[object, ...]) -> logging.LogRecord:
    return logging.LogRecord(
        "ext", logging.WARNING, "source" + cases.FRAGMENT + ".py", 7, message, args, None
    )


def test_python_report_without_a_caller_frame_names_the_record_file(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no frame outside logging to start the call stack at, Python's report names the
    record's file and line, as Python's own does, escaped like the rest."""
    monkeypatch.setattr(logging, "raiseExceptions", True)
    record = _helper_record("count=%d", (cases.FRAGMENT,))

    cli._report_logging_error(record, ValueError(cases.FRAGMENT))

    assert capsys.readouterr().err == (
        f"--- Logging error ---\nValueError: {_VISIBLE}\nCall stack:\n"
        f"Logged from file source{_VISIBLE}.py, line 7\n"
        f"Message: 'count=%d'\nArguments: ({_SHOWN_ARGS},)\n"
    )


def test_python_report_gives_up_on_a_stream_it_cannot_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal that raises OSError ends the report at its first write without raising, as
    Python's report does."""
    monkeypatch.setattr(logging, "raiseExceptions", True)
    stream = _HelperUnwritable()
    monkeypatch.setattr(sys, "stderr", stream)

    cli._report_logging_error(_helper_record("count=%d", (cases.FRAGMENT,)), ValueError("x"))

    assert [text.startswith("--- Logging error ---\n") for text in stream.attempts] == [True]


def test_python_report_lets_a_recursion_error_from_the_message_propagate(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A message whose repr raises RecursionError ends the report with it, after the error and
    the call stack, as Python's report does."""
    monkeypatch.setattr(logging, "raiseExceptions", True)

    with pytest.raises(RecursionError, match="repr"):
        cli._report_logging_error(_helper_record(_HelperRecursiveRepr(), ()), ValueError("x"))

    assert capsys.readouterr().err == (
        "--- Logging error ---\nValueError: x\nCall stack:\n"
        f"Logged from file source{_VISIBLE}.py, line 7\n"
    )


class _HelperFailingFormatter(logging.Formatter):
    @override
    def format(self, record: logging.LogRecord) -> str:
        raise ValueError("formatter failed")


class _HelperNestedFormatter(_HelperFailingFormatter):
    def __init__(self, inner: logging.Logger) -> None:
        super().__init__()
        self.inner: logging.Logger = inner

    @override
    def format(self, record: logging.LogRecord) -> str:
        self.inner.warning("inner=%s", "inner\n")
        return super().format(record)


class _HelperReplacement(logging.Filter):
    @override
    def filter(self, record: logging.LogRecord) -> logging.LogRecord:
        accepted = copy.copy(record)
        accepted.msg = "filtered=%s"
        accepted.args = ("filtered\n",)
        return accepted


class _HelperRecords(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = list[logging.LogRecord]()

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _helper_logger(name: str, formatter: logging.Formatter) -> logging.Logger:
    logger = logging.Logger(name, logging.WARNING)
    logger.propagate = False
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def test_default_report_recovers_the_post_filter_call_after_reentrant_logging(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each report uses its own post-filter record, including a nested nonterminal failure."""
    monkeypatch.setattr(logging, "raiseExceptions", True)
    inner = _helper_logger("inner-report", _HelperFailingFormatter())
    nonterminal = logging.StreamHandler(io.StringIO())
    nonterminal.setFormatter(_HelperFailingFormatter())
    inner.addHandler(nonterminal)
    outer = _helper_logger("outer-report", _HelperNestedFormatter(inner))
    outer.handlers[0].addFilter(_HelperReplacement())
    raw = _HelperRecords()
    outer.addHandler(raw)

    with cli._plain_logs():
        outer.warning("outer=%s", "outer\n")

    stderr = capsys.readouterr().err
    assert stderr.count("--- Logging error ---\n") == 3, stderr
    for message, arguments, count in (
        ("filtered=%s", ("filtered\n",), 1),
        ("inner=%s", ("inner\n",), 2),
    ):
        details = f"Message: {message!r}\nArguments: {arguments!s}\n"
        assert stderr.count(details) == count, stderr
    assert [(item.msg, item.args) for item in raw.records] == [("outer=%s", ("outer\n",))]


class _HelperBlockingFormatter(_HelperFailingFormatter):
    def __init__(self, entered: threading.Event, release: threading.Event) -> None:
        super().__init__()
        self.entered: threading.Event = entered
        self.release: threading.Event = release

    @override
    def format(self, record: logging.LogRecord) -> str:
        self.entered.set()
        if not self.release.wait(10):
            raise RuntimeError("thread handoff timed out")
        return super().format(record)


class _HelperInterleavingFormatter(_HelperFailingFormatter):
    def __init__(self, begin: threading.Event, entered: threading.Event) -> None:
        super().__init__()
        self.begin: threading.Event = begin
        self.entered: threading.Event = entered

    @override
    def format(self, record: logging.LogRecord) -> str:
        self.begin.set()
        if not self.entered.wait(10):
            raise RuntimeError("thread handoff timed out")
        return super().format(record)


def _helper_thread_log(logger: logging.Logger, begin: threading.Event) -> None:
    assert begin.wait(10), "the other formatter did not start"
    logger.warning("thread=%s", "thread\n")


def test_default_reports_keep_original_records_separate_across_overlapping_threads(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One emit returns while another thread's emit remains active; neither borrows its record."""
    monkeypatch.setattr(logging, "raiseExceptions", True)
    begin, entered, release = threading.Event(), threading.Event(), threading.Event()
    held = _helper_logger("held-report", _HelperBlockingFormatter(entered, release))
    fast = _helper_logger("fast-report", _HelperInterleavingFormatter(begin, entered))
    thread = threading.Thread(target=_helper_thread_log, args=(held, begin))

    with cli._plain_logs():
        thread.start()
        try:
            fast.warning("fast=%s", "fast\n")
        finally:
            begin.set()
            release.set()
            thread.join(10)
        assert not thread.is_alive(), "the held formatter did not finish"

    stderr = capsys.readouterr().err
    assert stderr.count("--- Logging error ---\n") == 2, stderr
    assert stderr.count("\nValueError: formatter failed\n") == 2, stderr
    for label in ("thread", "fast"):
        message, arguments = label + "=%s", (label + "\n",)
        details = f"Message: {message!r}\nArguments: {arguments!s}\n"
        assert stderr.count(details) == 1, stderr


class _HelperAsciiStream(io.TextIOWrapper):
    def __init__(self, buffer: io.BytesIO) -> None:
        super().__init__(buffer, encoding="ascii", errors="strict")
        self.attempts: list[str] = list[str]()

    @override
    def write(self, text: str, /) -> int:
        self.attempts.append(text)
        return super().write(text)


def test_default_report_falls_back_when_its_details_write_cannot_encode_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A strict ASCII stderr accepts the report header, rejects the details and accepts the
    fallback; the later raw handler and the next logging call still run."""
    monkeypatch.setattr(logging, "raiseExceptions", True)
    buffer = io.BytesIO()
    with _HelperAsciiStream(buffer) as stream:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stderr", stream)
            logger = _helper_logger("ascii-report", _HelperFailingFormatter())
            raw = _HelperRecords()
            logger.addHandler(raw)
            message = "caf" + chr(0xE9) + "=%s"
            with cli._plain_logs():
                logger.warning(message, "value")
                logger.handlers[0].setFormatter(logging.Formatter("%(message)s"))
                logger.warning("after=%s", "ok")
        stream.flush()
        assert len(stream.attempts) == 4, stream.attempts
        header, rejected, fallback, following = stream.attempts
        assert header.startswith("--- Logging error ---\n")
        assert "\nValueError: formatter failed\nCall stack:\n" in header
        assert rejected == f"Message: {message!r}\nArguments: ('value',)\n"
        assert not rejected.isascii()
        assert fallback and fallback.isascii()
        assert following == "after=ok\n"
        assert buffer.getvalue() == (header + fallback + following).encode("ascii")
        assert [(item.msg, item.args) for item in raw.records] == [
            (message, ("value",)),
            ("after=%s", ("ok",)),
        ]


# =============================================================================
# An embedded call nested inside the console command
# =============================================================================

# Runs during the console command's pipeline discovery. A quiet embedded call through the real
# group callback (success, nonzero, exception) and the real group (a usage error) must each give
# back the console command's logging and warning state, process ownership included. A late thread
# logs and warns after the main thread exits. "nested" as the program name keeps a completion
# request's environment variable from answering the nested calls.
_NESTED = (
    "import functools, logging, logging.handlers, threading, warnings\nimport click\n"
    + "from pivot import cli\n"
    + terminal_probe.PROBE_GROUP
    + r"""
root = logging.getLogger()
outer = logging.getLogger('outer')
nested = logging.getLogger('nested')
watchfiles = logging.getLogger('watchfiles')

def _helper_state():
    loggers = (root, outer, nested, watchfiles)
    return (
        cli.is_standalone_invocation(), logging.Handler.handle, logging.Handler.format,
        logging.StreamHandler.emit, logging.Logger.findCaller,
        logging.Logger.callHandlers, logging.handlers.QueueListener.handle,
        logging.handlers.MemoryHandler.flush,
        warnings.formatwarning, warnings.showwarning, logging.lastResort,
        tuple((logger, logger.level, logger.disabled, logger.propagate,
               id(logger.handlers), tuple(logger.handlers)) for logger in loggers),
        tuple((handler, handler.level, handler.formatter, tuple(handler.filters))
              for handler in root.handlers),
        logging.Handler.handleError,
    )

def _helper_nested(outcome):
    assert cli.is_standalone_invocation()
    nested.debug('nested-hidden=%s', RAW)
    nested.warning('nested=%s', RAW)
    if outcome == 'nonzero':
        raise click.ClickException(RAW)
    if outcome == 'exception':
        raise RuntimeError('nested failure')

def _helper_after_main():
    # join() returns once the main thread has shut down; this non-daemon thread keeps
    # the child process alive until it finishes.
    threading.main_thread().join()
    assert not threading.main_thread().is_alive()
    outer.warning('late=%s', RAW)
    warnings.warn_explicit(RAW, UserWarning, 'late' + RAW + '.py', 7)

group = ProbeGroup(name='nested', callback=cli.cli.callback, params=list(cli.cli.params))
for outcome in ('success', 'nonzero', 'exception'):
    group.add_command(click.Command(outcome, callback=functools.partial(_helper_nested, outcome)))
before = _helper_state()
assert cli.is_standalone_invocation()
outer.debug('outer-before=%s', RAW)
for command, arguments, expected in (
    (group, ['--quiet', 'success'], None),
    (group, ['--quiet', 'nonzero'], click.ClickException),
    (group, ['--quiet', 'exception'], RuntimeError),
    (cli.cli, ['--quiet', 'list', '--bad'], click.UsageError),
):
    try:
        returned = command.main(args=arguments, prog_name='nested', standalone_mode=False)
    except Exception as error:
        assert isinstance(error, expected), (arguments, error)
    else:
        assert returned == expected, (arguments, returned)
    assert _helper_state() == before, (arguments, 'the nested call leaked into the console')
outer.debug('outer-after=%s', RAW)
threading.Thread(target=_helper_after_main, daemon=False).start()
"""
)
_LATE = f"late={_VISIBLE}\nlate{_VISIBLE}.py:7: UserWarning: {_VISIBLE}\n".encode()


def test_nested_quiet_call_keeps_the_verbose_console_command_logging(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    """A non-daemon thread logs after main-thread shutdown; the child process stays alive until
    that thread finishes."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(probe, "nested-verbose", _NESTED)

    result = probe.run(root, "--verbose", "list", extra_env={"PYTHONPATH": path} if path else None)

    assert result.status == 0, result
    assert b"  p/produce\n" in result.stdout, result
    for line in ("outer-before=", "outer-after=", "nested="):
        assert (line + _VISIBLE + "\n").encode() in result.stderr, (line, result)
    assert result.stderr.count(("nested=" + _VISIBLE + "\n").encode()) == 3, result
    assert b"nested-hidden" not in result.stderr, result
    assert _LATE in result.stderr, result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result


@pytest.mark.parametrize("mode", ("bash", "zsh", "fish"))
def test_nested_quiet_call_during_console_completion_keeps_candidate_bytes(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A non-daemon thread logs after main-thread shutdown; the child process stays alive until
    that thread finishes."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(probe, "nested-completion", _NESTED)

    result = terminal_probe.completion_capture(
        probe, root, mode, ("checkout",), "p/", {"PYTHONPATH": path} if path else None
    )

    expected = ("nested=" + _VISIBLE + "\n").encode() * 3 + _LATE
    assert result == terminal_probe.Capture(
        0, terminal_probe.protocol_bytes(mode, ("p/produce",)), expected
    ), result


# =============================================================================
# The default logging error hook belongs to the invocation or console process
# =============================================================================

_ERROR_HOOK_LIFETIME = r"""
import functools, io, logging, logging.handlers, sys, warnings
import unittest.mock
import click, click.testing
custom_errors = []

def _helper_host_error(self, record):
    custom_errors.append((record, sys.exception()))

if CUSTOM_WHEN == 'before-import':
    logging.Handler.handleError = _helper_host_error
from pivot import cli
if CUSTOM_WHEN == 'after-import':
    logging.Handler.handleError = _helper_host_error
"""

_ERROR_HOOK_COMMANDS = r"""
root = logging.getLogger()
logger = logging.getLogger('embedded-errors')
watchfiles = logging.getLogger('watchfiles')
raw, snapshots = [], []

class Broken(logging.Formatter):
    def format(self, record):
        raise ValueError(RAW)

class Remember(logging.Filter):
    def filter(self, record):
        snapshots.append((record, record.__dict__.copy()))
        return True

class Raw(logging.Handler):
    def emit(self, record):
        raw.append(record)

terminal = cli._StderrHandler()
terminal.setFormatter(Broken())
logger.handlers[:] = [terminal, Raw()]
logger.setLevel(logging.WARNING)
logger.propagate = False
logger.addFilter(Remember())
root.handlers[:] = [logging.StreamHandler(io.StringIO())]
root.setLevel(logging.ERROR)
watchfiles.setLevel(logging.ERROR)
original_error = logging.Handler.handleError

def _helper_state():
    return (
        logging.Handler.handleError, logging.Handler.handle, logging.Handler.format,
        logging.StreamHandler.emit, logging.Logger.findCaller,
        logging.Logger.callHandlers, logging.handlers.QueueListener.handle,
        logging.handlers.MemoryHandler.flush,
        warnings.formatwarning, warnings.showwarning, logging.lastResort,
        tuple((item, id(item.handlers), tuple(item.handlers), item.level)
              for item in (root, logger, watchfiles)),
    )

def _helper_report():
    if CUSTOM_WHEN != 'native':
        assert logging.Handler.handleError is _helper_host_error
    logger.warning('accepted=%s', RAW)
    assert raw[-1] is snapshots[-1][0]
    assert raw[-1].__dict__ == snapshots[-1][1]

inner = ProbeGroup(name='inner', callback=cli.cli.callback, params=list(cli.cli.params))
inner.add_command(click.Command('report', callback=_helper_report))

def _helper_command(outcome):
    _helper_report()
    before = _helper_state()
    inner.main(args=['--quiet', 'report'], prog_name='inner', standalone_mode=False)
    assert _helper_state() == before, 'nested main lost the error hook'
    _helper_report()
    if outcome == 'nonzero':
        raise click.ClickException(RAW)
    if outcome == 'exception':
        raise RuntimeError('unhandled')

group = ProbeGroup(name='outer', callback=cli.cli.callback, params=list(cli.cli.params))
for outcome in ('success', 'nonzero', 'exception'):
    group.add_command(click.Command(outcome, callback=functools.partial(_helper_command, outcome)))
logging.raiseExceptions = True
runner = click.testing.CliRunner()
before = _helper_state()
for repeat in range(2):
    for outcome, status in (('success', 0), ('nonzero', 1), ('exception', 1)):
        result = runner.invoke(group, ['--verbose', outcome])
        assert result.exit_code == status, result
        assert result.stdout == '', result
        assert _helper_state() == before, (outcome, 'embedded error hook leaked')
        assert result.stderr.count('--- Logging error ---\n') == REPORTS * 3, result
        assert result.stderr.count('\nValueError: ' + VISIBLE + '\n') == REPORTS * 3, result
        assert not any(control in result.stderr for control in '\r\t\x1b\u202e'), result
        assert 'a\nb' not in result.stderr, result
    for arguments, status in ((['--quiet', 'list'], 0), (['--quiet', 'list', '--bad'], 2)):
        result = runner.invoke(cli.cli, arguments)
        assert result.exit_code == status, result
        assert _helper_state() == before, (arguments, 'real CLI error hook leaked')
    for request, status in (('bash_source', 0), ('missing_complete', 1)):
        result = runner.invoke(cli.cli, [], prog_name='pivot', env={'_PIVOT_COMPLETE': request})
        assert result.exit_code == status and result.stderr == '', result
        assert _helper_state() == before, (request, 'completion error hook leaked')
assert logging.Handler.handleError is original_error
assert len(raw) == 18
assert len(custom_errors) == CUSTOM_COUNT
assert all(error.args == (RAW,) for record, error in custom_errors)
assert all(record.msg == 'accepted=%s' and record.args == (RAW,)
           for record, error in custom_errors)

with runner.isolation() as (stdout, stderr, _combined):
    with unittest.mock.patch.object(sys, 'argv', ['pivot', '--quiet', 'list']):
        try:
            cli._console_main()
        except SystemExit as error:
            assert error.code == 0
        else:
            raise AssertionError('console main did not exit')
    _helper_report()
    sys.stderr.flush()
    assert stderr.getvalue().count(b'--- Logging error ---\n') == REPORTS
    assert stdout.getvalue() == b''
if CUSTOM_WHEN != 'native':
    assert logging.Handler.handleError is _helper_host_error, 'custom console hook changed'
print('error hook lifecycle preserved')
"""


@pytest.mark.parametrize(
    ("custom_when", "reports", "custom_count"),
    (
        pytest.param("native", 1, 0, id="native"),
        pytest.param("before-import", 0, 18, id="custom-before-import"),
        pytest.param("after-import", 0, 18, id="custom-after-import"),
    ),
)
def test_logging_error_hook_restores_embedders_and_preserves_custom_base_handlers(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    custom_when: str,
    reports: int,
    custom_count: int,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(probe, "error-hook-lifetime", "")
    script = root / "error-hook-lifetime.py"
    script.write_text(
        probe_helpers.FIELD_SOURCE
        + f"CUSTOM_WHEN = {custom_when!r}\nREPORTS = {reports}\nCUSTOM_COUNT = {custom_count}\n"
        + textwrap.dedent(_ERROR_HOOK_LIFETIME)
        + terminal_probe.PROBE_GROUP
        + textwrap.dedent(_ERROR_HOOK_COMMANDS)
    )

    result = probe.run(
        root, str(script), executable=probe.python, extra_env={"PYTHONPATH": path} if path else None
    )

    assert result == terminal_probe.Capture(0, b"error hook lifecycle preserved\n", b""), result
