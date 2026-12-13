from __future__ import annotations

import json
import textwrap
from typing import TYPE_CHECKING, Any

import pytest
import rich.console
import rich.file_proxy

from pivot import display
from pivot.cli import _terminal_values
from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

if TYPE_CHECKING:
    import pathlib

_VISIBLE = cases.VISIBLE_FRAGMENT
_RAW = cases.FRAGMENT


# =============================================================================
# Custom formatters and StreamHandler subclasses, on a terminal and on a pipe (more custom
# formatter cases live in test_cli_diagnostic_lifetime.py)
# =============================================================================


def test_log_custom_row_b_escapes_whole_text_and_keeps_terminator(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Custom colour/tab/LF escaped on terminal, raw on pipe; terminator raw."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-b",
        r"""
        import logging, pathlib, sys

        class StyledFormatter(logging.Formatter):
            def format(self, record):
                return '\x1b[31m' + record.getMessage() + '\x1b[0m\n\tdetail\n'

        logger = logging.getLogger('custom')
        logger.propagate = False
        h1 = logging.StreamHandler(sys.stderr)
        h1.setFormatter(StyledFormatter())
        h2 = logging.StreamHandler(sys.stderr)
        h2.terminator = '\t<END>\n'
        h2.setFormatter(StyledFormatter())
        fh = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        fh.setFormatter(StyledFormatter())
        logger.handlers[:] = [h1, h2, fh]
        logger.warning('hello')
        fh.flush()
        fh.close()
        assert pathlib.Path('raw.log').read_bytes() == (
            '\x1b[31mhello\x1b[0m\n\tdetail\n\n'
        ).encode()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    escaped_body = r"\x1b[31mhello\x1b[0m\x0a\x09detail\x0a"
    raw_body = "\x1b[31mhello\x1b[0m\n\tdetail\n"
    assert pty_result.stderr == f"{escaped_body}\n{escaped_body}\t<END>\n".encode(), pty_result
    assert pipe_result.stderr == f"{raw_body}\n{raw_body}\t<END>\n".encode(), pipe_result


def test_log_custom_row_c_custom_traceback_readers(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Custom formatters reading traceback print escaped on one line on pty."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-c",
        r"""
        import linecache, logging, pathlib, sys, traceback

        class FormatTbFormatter(logging.Formatter):
            def format(self, record):
                return super().format(record) + ''.join(traceback.format_tb(record.exc_info[2]))

        class ExtractTbFormatter(logging.Formatter):
            def format(self, record):
                names = '|'.join(frame.filename for frame in traceback.extract_tb(record.exc_info[2]))
                return 'EXTRACT:' + names

        filename = 'tb_' + RAW + '.py'
        source = 'raise ValueError(RAW)  # src a b c\td\x1b[31mRED\u202e\n'
        linecache.cache[filename] = (len(source), None, [source], filename)
        try:
            exec(compile(source, filename, 'exec'))
        except ValueError:
            info = sys.exc_info()

        logger = logging.getLogger('custom')
        logger.propagate = False
        h1 = logging.StreamHandler(sys.stderr)
        h1.setFormatter(FormatTbFormatter('%(message)s'))
        h2 = logging.StreamHandler(sys.stderr)
        h2.setFormatter(ExtractTbFormatter())
        fh1 = logging.FileHandler('raw1.log', mode='w', encoding='utf-8')
        fh1.setFormatter(FormatTbFormatter('%(message)s'))
        fh2 = logging.FileHandler('raw2.log', mode='w', encoding='utf-8')
        fh2.setFormatter(ExtractTbFormatter())
        logger.handlers[:] = [h1, h2, fh1, fh2]
        logger.warning('err', exc_info=info)
        for fh in (fh1, fh2):
            fh.flush()
            fh.close()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    raw1 = (root / "raw1.log").read_bytes().decode("utf-8").removesuffix("\n")
    raw2 = (root / "raw2.log").read_bytes().decode("utf-8").removesuffix("\n")
    assert pipe_result.stderr == f"{raw1}\n{raw2}\n".encode(), pipe_result
    expected_pty = f"{display.escape_control(raw1)}\n{display.escape_control(raw2)}\n".encode()
    assert pty_result.stderr == expected_pty, pty_result
    assert pty_result.stderr.count(b"\n") == 2, pty_result


def test_log_custom_row_d_structured_json_matches_on_terminal_and_pipe(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """JSON formatter with ensure_ascii=True prints identical lines on pty and pipe."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-d",
        r"""
        import dataclasses, datetime, decimal, enum, json, logging, pathlib, sys, uuid

        class Color(enum.Enum):
            RED = 'red'

        @dataclasses.dataclass
        class Point:
            x: int
            y: int

        class TypedEncoder(json.JSONEncoder):
            def default(self, o):
                if isinstance(o, (datetime.date, datetime.time)):
                    return o.isoformat()
                if isinstance(o, enum.Enum):
                    return o.value
                if dataclasses.is_dataclass(o) and not isinstance(o, type):
                    return dataclasses.asdict(o)
                return str(o)

        names = ('when', 'day', 'color', 'point', 'ident', 'amount')

        class StructuredJson(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                if isinstance(record.msg, dict):
                    payload = dict(record.msg)
                else:
                    payload = {'message': record.getMessage()}
                payload.update(
                    (name, record.__dict__[name]) for name in names if name in record.__dict__
                )
                return json.dumps(payload, cls=TypedEncoder, sort_keys=True)

        values = {
            'when': datetime.datetime(2026, 1, 2, 3, 4, 5),
            'day': datetime.date(2026, 1, 2),
            'color': Color.RED,
            'point': Point(1, 2),
            'ident': uuid.UUID('12345678-1234-5678-1234-567812345678'),
            'amount': decimal.Decimal('1.50'),
        }
        logger = logging.getLogger('custom')
        logger.propagate = False
        terminal = logging.StreamHandler(sys.stderr)
        terminal.setFormatter(StructuredJson())
        fh = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        fh.setFormatter(StructuredJson())
        logger.handlers[:] = [terminal, fh]
        logger.warning('plain', extra=values)
        logger.warning({'event': 'hello', **values})
        fh.flush()
        fh.close()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    expected = (root / "raw.log").read_bytes()
    assert pty_result.stderr == expected, pty_result
    assert pipe_result.stderr == expected, pipe_result


def test_log_custom_row_e_1_stdout_pipe_stderr_pty_same_run(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Stdout pipe stays raw while stderr pseudo-terminal escapes."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-e1",
        r"""
        import logging, sys

        class Custom(logging.Formatter):
            def format(self, record):
                return 'C\t' + record.getMessage()

        logger = logging.getLogger('custom')
        logger.propagate = False
        h_out = logging.StreamHandler(sys.stdout)
        h_out.setFormatter(Custom())
        h_err = logging.StreamHandler(sys.stderr)
        h_err.setFormatter(Custom())
        logger.handlers[:] = [h_out, h_err]
        logger.warning(RAW)
        """,
    )

    result = probe.run(root, "--quiet", "list", terminal=True, stdout_pipe=True)
    assert result.status == 0, result
    assert result.stdout == f"C\t{_RAW}\n".encode(), result
    assert result.stderr == f"C\\x09{_VISIBLE}\n".encode(), result


def test_log_custom_row_e_2_file_proxy_follows_wrapped_stream(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Rich FileProxy around sys.__stderr__ escapes on pty, raw on pipe."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-e2",
        r"""
        import json, logging, pathlib, sys
        import rich.console, rich.file_proxy

        class RecordingProxy(rich.file_proxy.FileProxy):
            def __init__(self, console, file):
                super().__init__(console, file)
                self.recorded = []

            def write(self, text):
                self.recorded.append(text)
                return super().write(text)

        class Custom(logging.Formatter):
            def format(self, record):
                return 'P\t' + record.getMessage()

        previous = sys.stderr
        console = rich.console.Console(file=sys.__stderr__)
        proxy = RecordingProxy(console, sys.__stderr__)
        sys.stderr = proxy
        try:
            logger = logging.getLogger('custom')
            logger.propagate = False
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(Custom())
            logger.handlers[:] = [handler]
            logger.warning(RAW)
        finally:
            sys.stderr = previous
        pathlib.Path('proxy-recorded.json').write_text(json.dumps(proxy.recorded))
        """,
    )

    pty_result = probe.run(root, "--quiet", "list", terminal=True)
    assert pty_result.status == 0, pty_result
    pty_recorded: list[str] = json.loads((root / "proxy-recorded.json").read_text())
    assert "".join(pty_recorded) == f"P\\x09{_VISIBLE}\n", pty_recorded

    pipe_result = probe.run(root, "--quiet", "list", terminal=False)
    assert pipe_result.status == 0, pipe_result
    pipe_recorded: list[str] = json.loads((root / "proxy-recorded.json").read_text())
    assert "".join(pipe_recorded) == f"P\t{_RAW}\n", pipe_recorded


def test_log_custom_row_e_3_and_6_missing_or_raising_isatty_and_fileno_wrapper(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """No isatty / raising isatty (with or without fileno) stays raw."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-e36",
        r"""
        import logging, sys

        class Custom(logging.Formatter):
            def format(self, record):
                return 'W\t' + record.getMessage()

        class NoIsatty:
            def write(self, text):
                return sys.__stderr__.write(text)
            def flush(self):
                sys.__stderr__.flush()

        class RaisingIsatty(NoIsatty):
            def isatty(self):
                raise ValueError('closed')

        class FilenoNoIsatty(NoIsatty):
            def fileno(self):
                return sys.__stderr__.fileno()

        class FilenoRaisingIsatty(FilenoNoIsatty):
            def isatty(self):
                raise ValueError('closed')

        logger = logging.getLogger('custom')
        logger.propagate = False
        previous = sys.stderr
        try:
            for label, wrapper in (
                ('no-isatty', NoIsatty()),
                ('raising', RaisingIsatty()),
                ('fileno-no-isatty', FilenoNoIsatty()),
                ('fileno-raising', FilenoRaisingIsatty()),
            ):
                sys.stderr = wrapper
                handler = logging.StreamHandler(sys.stderr)
                handler.setFormatter(Custom())
                logger.handlers[:] = [handler]
                logger.warning(label + ':' + RAW)
        finally:
            sys.stderr = previous
        """,
    )

    expected = "".join(
        f"W\t{label}:{_RAW}\n"
        for label in ("no-isatty", "raising", "fileno-no-isatty", "fileno-raising")
    ).encode()
    probe_helpers._helper_assert_matching_pair(probe, root, expected)


def test_log_custom_row_e_4_stderr_redirected_to_file_stays_raw(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Stderr redirected to a real file prints custom text raw."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-e4",
        r"""
        import logging, sys

        class Custom(logging.Formatter):
            def format(self, record):
                return '\x1b[31m' + record.getMessage() + '\x1b[0m\tEND'

        logger = logging.getLogger('custom')
        logger.propagate = False
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(Custom())
        logger.handlers[:] = [handler]
        logger.warning(RAW)
        """,
    )
    redirect_file = root / "redirected.err"
    runner = root / "run_redirect.py"
    runner.write_text(
        textwrap.dedent(
            f"""
            import subprocess
            with open({str(redirect_file)!r}, 'wb') as out:
                proc = subprocess.run(
                    [{probe.pivot!r}, '--quiet', 'list'],
                    cwd={str(root)!r},
                    stderr=out,
                    stdout=subprocess.PIPE,
                    check=False,
                )
            assert proc.returncode == 0 and proc.stdout == b'', proc
            """
        )
    )

    result = probe.run(root, str(runner), executable=probe.python, terminal=True)
    assert result.status == 0, result
    assert redirect_file.read_bytes() == f"\x1b[31m{_RAW}\x1b[0m\tEND\n".encode()


def test_log_custom_row_e_5_dynamic_stream_reassigned_between_calls(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Dynamic stream property re-evaluates sys.stderr at each call."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-e5",
        r"""
        import logging, pathlib, sys

        class DynamicStderr(logging.StreamHandler):
            @property
            def stream(self):
                return sys.stderr

            @stream.setter
            def stream(self, _value):
                pass

        class Custom(logging.Formatter):
            def format(self, record):
                return 'D\t' + record.getMessage()

        logger = logging.getLogger('custom')
        logger.propagate = False
        handler = DynamicStderr()
        handler.setFormatter(Custom())
        logger.handlers[:] = [handler]

        logger.warning('first:' + RAW)
        saved = sys.stderr
        try:
            with open('scratch.log', 'w', encoding='utf-8') as scratch:
                sys.stderr = scratch
                logger.warning('second:' + RAW)
        finally:
            sys.stderr = saved
        logger.warning('third:' + RAW)
        assert pathlib.Path('scratch.log').read_bytes() == f'D\tsecond:{RAW}\n'.encode()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == f"D\\x09first:{_VISIBLE}\nD\\x09third:{_VISIBLE}\n".encode(), (
        pty_result
    )
    assert pipe_result.stderr == f"D\tfirst:{_RAW}\nD\tthird:{_RAW}\n".encode(), pipe_result


def test_log_custom_row_f_raw_transports_unchanged(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """FileHandler and StreamHandler(StringIO) stay raw on pty and pipe."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-f",
        r"""
        import io, logging, pathlib

        class StyledFormatter(logging.Formatter):
            def format(self, record):
                return '\x1b[31m' + record.getMessage() + '\x1b[0m\n\tdetail\n'

        logger = logging.getLogger('custom')
        logger.propagate = False
        buf = io.StringIO()
        fh = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        fh.setFormatter(StyledFormatter())
        mh = logging.StreamHandler(buf)
        mh.setFormatter(StyledFormatter())
        logger.handlers[:] = [fh, mh]
        logger.warning('hello')
        fh.flush()
        fh.close()
        wanted = '\x1b[31mhello\x1b[0m\n\tdetail\n\n'
        assert pathlib.Path('raw.log').read_bytes() == wanted.encode()
        assert buf.getvalue() == wanted
        """,
    )

    probe_helpers._helper_assert_matching_pair(probe, root, b"")


def test_log_custom_row_g_tqdm_style_emit_calling_self_format(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """StreamHandler subclass calling self.format and self.stream.write."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-g",
        r"""
        import logging, pathlib, sys

        class StyledFormatter(logging.Formatter):
            def format(self, record):
                return '\x1b[31m' + record.getMessage() + '\x1b[0m\n\tdetail\n'

        class TqdmLikeHandler(logging.StreamHandler):
            def emit(self, record):
                text = self.format(record)
                self.stream.write(text + self.terminator)
                self.flush()

        logger = logging.getLogger('custom')
        logger.propagate = False
        h1 = TqdmLikeHandler(sys.stderr)
        h1.setFormatter(StyledFormatter())
        fh = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        fh.setFormatter(StyledFormatter())
        logger.handlers[:] = [h1, fh]
        logger.warning('hello')
        fh.flush()
        fh.close()
        assert pathlib.Path('raw.log').read_bytes() == (
            '\x1b[31mhello\x1b[0m\n\tdetail\n\n'
        ).encode()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    escaped_body = r"\x1b[31mhello\x1b[0m\x0a\x09detail\x0a"
    raw_body = "\x1b[31mhello\x1b[0m\n\tdetail\n"
    assert pty_result.stderr == f"{escaped_body}\n".encode(), pty_result
    assert pipe_result.stderr == f"{raw_body}\n".encode(), pipe_result


def test_log_custom_row_h_handler_own_format_and_super_format(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Unchanged base format stays native; own and appended text are custom."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-h",
        r"""
        import logging, sys

        class OwnFormatHandler(logging.StreamHandler):
            def format(self, record):
                return 'H\t' + record.getMessage()

        class SuperFormatHandler(logging.StreamHandler):
            def format(self, record):
                return super().format(record)

        class AppendingFormatHandler(logging.StreamHandler):
            def format(self, record):
                return super().format(record) + record.path

        logger = logging.getLogger('custom')
        logger.propagate = False
        h1 = OwnFormatHandler(sys.stderr)
        h2 = SuperFormatHandler(sys.stderr)
        h2.setFormatter(logging.Formatter('X\t%(message)s'))
        h3 = AppendingFormatHandler(sys.stderr)
        h3.setFormatter(logging.Formatter('A\t%(message)s'))
        logger.handlers[:] = [h1, h2, h3]
        logger.warning(RAW, extra={'path': RAW})
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert (
        pty_result.stderr
        == (f"H\\x09{_VISIBLE}\nX\t{_VISIBLE}\nA\\x09{_VISIBLE}{_VISIBLE}\n").encode()
    ), pty_result
    assert pipe_result.stderr == (f"H\t{_RAW}\nX\t{_VISIBLE}\nA\t{_VISIBLE}{_RAW}\n").encode(), (
        pipe_result
    )


# What the pipeline.py of each case below runs before its own case: F, the subclasses Own and
# OwnHandle, a record with message M, checks that a handler and its classes are unchanged after
# its calls, a recording process stderr, a handler lock that shows when a thread tries it, and a
# class's immutable-type flag. A failed assertion makes `pivot list` exit non-zero.
_ROW_I_SOURCE = r"""
import contextlib, ctypes, inspect, io, logging, logging.handlers, queue, sys, threading

REAL = sys.stderr
TERMINAL = REAL.isatty()
F = logging.Formatter('F\t%(message)s')


def _record(message):
    return logging.LogRecord('c', logging.WARNING, 'f.py', 1, message, (), None)


@contextlib.contextmanager
def _unchanged(handler, own=()):
    # After the call, the handler's stream is the one from before (no case here sets a stream
    # of its own), its class is the same, each attribute named in own, which the handler set
    # itself, stays, and every other entry of its __dict__ is the same object as before.
    stream, cls, fields = handler.stream, type(handler), dict(vars(handler))
    yield
    after = dict(vars(handler))
    assert handler.stream is stream, (handler.stream, stream)
    assert type(handler) is cls, (type(handler), cls)
    assert set(after) == set(fields) | set(own), (sorted(after), sorted(fields), own)
    changed = [key for key, value in fields.items() if key not in own and after[key] is not value]
    assert not changed, changed


@contextlib.contextmanager
def _classes_unchanged(*classes):
    # Each class's __dict__, its keys with the identity of each value read through vars, is
    # the same after the last call as before the first.
    before = [(cls, dict(vars(cls))) for cls in classes]
    yield
    for cls, entries in before:
        after = dict(vars(cls))
        assert set(after) == set(entries), (cls, sorted(after), sorted(entries))
        changed = [key for key, value in entries.items() if after[key] is not value]
        assert not changed, (cls, changed)


def _log_checked(handler, record, *, name='row-i', own=(), expect_error=False):
    logger = logging.getLogger(name)
    logger.propagate = False
    logger.handlers[:] = [handler]
    with _unchanged(handler, own):
        try:
            logger.handle(record)
        except RuntimeError:
            if not expect_error:
                raise
        else:
            assert not expect_error, 'expected RuntimeError from emit'


class Own(logging.StreamHandler):
    # The stream is an instance attribute; emit writes OWN, a TAB, the message and a LF in
    # one write.
    def emit(self, record):
        self.stream.write('OWN\t' + record.getMessage() + '\n')
        self.flush()


class OwnHandle(Own):
    # Its own handle filters the record and runs emit under the handler's lock; after emit
    # returns, it notes how many writes reached the process's stderr (a Recording) during this
    # call, then writes AFTER and a TAB to its stream.
    def __init__(self, stream=None):
        super().__init__(stream)
        self.reached = []

    def handle(self, record):
        accepted = self.filter(record)
        if accepted:
            start = len(sys.stderr.writes)
            with self.lock:
                self.emit(record)
            self.reached.append(len(sys.stderr.writes) - start)
            self.stream.write('AFTER\t\n')
        return accepted


class Recording:
    # The process's stderr for a case: it keeps each write and passes it on to the real stream.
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


@contextlib.contextmanager
def _recorded_stderr():
    previous = sys.stderr
    sink = sys.stderr = Recording(previous)
    try:
        yield sink
    finally:
        sys.stderr = previous


class SignalingLock:
    # A handler's RLock, forwarding each use to it, through acquire and a with statement alike.
    # The thread named watch sets attempted as it starts to take the lock. A wait of 30 seconds
    # raises, so two threads that take two locks in opposite orders fail the case, not hang it.
    def __init__(self, lock, watch):
        self.lock = lock
        self.watch = watch
        self.attempted = threading.Event()

    def acquire(self):
        if threading.current_thread().name == self.watch:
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


_IMMUTABLE = 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE


def _flags_cell(cls):
    # tp_flags of the class's type object, found by its value as the measured case finds it:
    # Python code cannot make an immutable class; a C extension's PyType_FromSpec class can be one.
    for offset in range(0, 400, ctypes.sizeof(ctypes.c_ulong)):
        cell = ctypes.c_ulong.from_address(id(cls) + offset)
        if cell.value == cls.__flags__:
            return cell
    raise AssertionError('tp_flags not found')


@contextlib.contextmanager
def _immutable(*classes):
    cells = [_flags_cell(cls) for cls in classes]
    for cell in cells:
        cell.value |= _IMMUTABLE
    try:
        assert all(cls.__flags__ & _IMMUTABLE for cls in classes), classes
        yield
    finally:
        for cell in cells:
            cell.value &= ~_IMMUTABLE
"""
# The line of Own's emit for a record with message M: escaped on a terminal, as written on a pipe.
_OWN_ESCAPED = f"OWN\\x09{_VISIBLE}\n"
_OWN_RAW = f"OWN\t{_RAW}\n"


def _row_i_project(probe: terminal_probe.Probe, name: str, source: str) -> pathlib.Path:
    """A probe project whose ``pipeline.py`` runs the shared helpers, then ``source`` (dedented)."""
    return probe_helpers.pipeline_project(probe, name, _ROW_I_SOURCE + textwrap.dedent(source))


def test_log_custom_row_i_emit_subclass_collector_cases_1_to_11(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """StreamHandler subclasses with own emit, cases (1) to (10) below, each with its handler and
    classes checked unchanged after its call."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i",
        r"""
        # (1) Stream as instance attribute; single write.
        h1 = Own(sys.stderr)
        _log_checked(h1, _record(RAW))

        # (2) Read-only stream property returning sys.stderr.
        class Case2(logging.StreamHandler):
            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        h2 = Case2()
        with _classes_unchanged(Case2):
            _log_checked(h2, _record(RAW))

        # (3) self.format(record) + '\t<END>\n' with URL credential field.
        class Case3(logging.StreamHandler):
            def emit(self, record):
                self.stream.write(self.format(record) + '\t<END>\n')
                self.flush()

        h3 = Case3(sys.stderr)
        h3.setFormatter(logging.Formatter('F\t%(message)s|%(url)s'))
        r3 = _record(RAW)
        r3.url = 'https://user:' + 'secret' + '@host/x'
        _log_checked(h3, r3)

        # (4) Formatted text written twice in one write.
        class Case4(logging.StreamHandler):
            def emit(self, record):
                text = self.format(record)
                self.stream.write(text + '|' + text + '\n')
                self.flush()

        h4 = Case4(sys.stderr)
        h4.setFormatter(F)
        _log_checked(h4, _record(RAW))

        # (5) Formatted text split across two writes.
        class Case5(logging.StreamHandler):
            def emit(self, record):
                text = self.format(record)
                self.stream.write(text[:2])
                self.stream.write(text[2:] + '\n')
                self.flush()

        h5 = Case5(sys.stderr)
        h5.setFormatter(F)
        _log_checked(h5, _record(RAW))

        # (6) Two writes with internal line feed.
        class Case6(logging.StreamHandler):
            def emit(self, record):
                self.stream.write('HEAD\n')
                self.stream.write('TAIL\n')
                self.flush()

        h6 = Case6(sys.stderr)
        _log_checked(h6, _record(RAW))

        # (7) Outside value equal to F's text alongside self.format(record).
        class Case7(logging.StreamHandler):
            def emit(self, record):
                outside = 'F\t' + record.getMessage()
                formatted = self.format(record)
                self.stream.write(outside + '|' + formatted + '\n')
                self.flush()

        h7 = Case7(sys.stderr)
        h7.setFormatter(F)
        _log_checked(h7, _record(RAW))

        # (8) writelines.
        class Case8(logging.StreamHandler):
            def emit(self, record):
                self.stream.writelines(['RAW\t', 'VALUE\n'])
                self.flush()

        h8 = Case8(sys.stderr)
        _log_checked(h8, _record(RAW))

        # (9) super().emit(record) with a styled formatter and a tab terminator.
        class StyledFormatter(logging.Formatter):
            def format(self, record):
                return '\x1b[31m' + record.getMessage() + '\x1b[0m\n\tdetail\n'

        class Case9(logging.StreamHandler):
            def emit(self, record):
                super().emit(record)

        h9 = Case9(sys.stderr)
        h9.terminator = '\t<END>\n'
        h9.setFormatter(StyledFormatter())
        _log_checked(h9, _record('hello'))

        # (10) Partial write followed by RuntimeError.
        class Case10(logging.StreamHandler):
            def emit(self, record):
                self.stream.write('PART\t')
                raise RuntimeError('emit failed')

        h10 = Case10(sys.stderr)
        _log_checked(h10, _record(RAW), expect_error=True)
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    escaped_styled = r"\x1b[31mhello\x1b[0m\x0a\x09detail\x0a"
    raw_styled = "\x1b[31mhello\x1b[0m\n\tdetail\n"
    synthetic_url = "https://user:" + "secret" + "@host/x"
    expected_pty = (
        f"OWN\\x09{_VISIBLE}\n"
        f"OWN\\x09{_VISIBLE}\n"
        f"F\\x09{_VISIBLE}|{synthetic_url}\\x09<END>\n"
        f"F\\x09{_VISIBLE}|F\\x09{_VISIBLE}\n"
        f"F\\x09{_VISIBLE}\n"
        "HEAD\\x0aTAIL\n"
        f"F\\x09{_VISIBLE}|F\\x09{_VISIBLE}\n"
        "RAW\\x09VALUE\n"
        f"{escaped_styled}\\x09<END>\n"
        "PART\\x09"
    ).encode()
    expected_pipe = (
        f"OWN\t{_RAW}\n"
        f"OWN\t{_RAW}\n"
        f"F\t{_VISIBLE}|https://***@host/x\t<END>\n"
        f"F\t{_VISIBLE}|F\t{_VISIBLE}\n"
        f"F\t{_VISIBLE}\n"
        "HEAD\nTAIL\n"
        f"F\t{_RAW}|F\t{_VISIBLE}\n"
        "RAW\tVALUE\n"
        f"{raw_styled}\t<END>\n"
        "PART\t"
    ).encode()
    assert pty_result.stderr == expected_pty, pty_result
    assert pipe_result.stderr == expected_pipe, pipe_result


def test_log_custom_row_i_case_12_own_handle_collects_until_handle_returns(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An own ``handle`` that writes AFTER once ``emit`` returns; on the terminal the whole call
    is written once, escaped, when ``handle`` returns."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-12",
        r"""
        with _recorded_stderr() as sink:
            handler = OwnHandle(sys.stderr)
            _log_checked(handler, _record(RAW))
        if TERMINAL:
            # Nothing reached the stream while handle ran; then one write of the whole call.
            assert handler.reached == [0], handler.reached
            assert sink.writes == ['OWN\\x09' + VISIBLE + '\\x0aAFTER\\x09\n'], sink.writes
        else:
            assert handler.reached == [1], handler.reached
            assert sink.writes == ['OWN\t' + RAW + '\n', 'AFTER\t\n'], sink.writes
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == f"OWN\\x09{_VISIBLE}\\x0aAFTER\\x09\n".encode(), pty_result
    assert pipe_result.stderr == f"OWN\t{_RAW}\nAFTER\t\n".encode(), pipe_result


def test_log_custom_row_i_case_13_kept_stream_stays_bound_to_the_first_stream(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An ``emit`` that keeps the stream of its first call shows three records; after
    ``setStream(B)`` the kept stream still writes to the first stream, as natively, and B holds
    nothing."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-13",
        r"""
        class Keeps(logging.StreamHandler):
            def emit(self, record):
                if 'kept' not in vars(self):
                    self.kept = self.stream
                self.kept.write('KEPT\t' + record.getMessage() + '\n')
                self.kept.flush()

        handler = Keeps(sys.stderr)
        _log_checked(handler, _record(RAW), own=('kept',))
        _log_checked(handler, _record(RAW))
        _log_checked(handler, _record(RAW))
        other = io.StringIO()
        handler.setStream(other)
        _log_checked(handler, _record(RAW))
        assert other.getvalue() == '', other.getvalue()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    escaped = f"KEPT\\x09{_VISIBLE}\n"
    raw = f"KEPT\t{_RAW}\n"
    assert pty_result.stderr == (escaped * 3 + raw).encode(), pty_result
    assert pipe_result.stderr == (raw * 4).encode(), pipe_result


def test_log_custom_row_i_case_13_kept_stream_written_from_a_copied_context_after_the_call(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An ``emit`` that keeps the stream of its first call, and a context copied during that call:
    after the call, a write through the kept stream from the copied context goes on to the first
    stream as written, never lost; a call made in the copied context, and a later call, each
    collect anew."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-13-copied-context",
        r"""
        import contextvars

        class Copies(logging.StreamHandler):
            # Its first call keeps the stream and a copy of the call's context; each call writes
            # its record through the kept stream.
            def emit(self, record):
                if 'kept' not in vars(self):
                    self.kept = self.stream
                    self.copied = contextvars.copy_context()
                self.kept.write('KEPT\t' + record.getMessage() + '\n')
                self.kept.flush()

        handler = Copies(sys.stderr)
        _log_checked(handler, _record('first:' + RAW), own=('kept', 'copied'))
        handler.copied.run(handler.kept.write, 'LATER\t' + RAW + '\n')
        handler.copied.run(_log_checked, handler, _record('copied:' + RAW))
        _log_checked(handler, _record('again:' + RAW))
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    later = f"LATER\t{_RAW}\n"
    escaped = [f"KEPT\\x09{name}:{_VISIBLE}\n" for name in ("first", "copied", "again")]
    raw = [f"KEPT\t{name}:{_RAW}\n" for name in ("first", "copied", "again")]
    assert pty_result.stderr == (escaped[0] + later + escaped[1] + escaped[2]).encode(), pty_result
    assert pipe_result.stderr == (raw[0] + later + raw[1] + raw[2]).encode(), pipe_result


def test_log_custom_row_i_case_14_stream_property_setter_keeps_the_real_stream(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """``self.stream = self.stream`` through a settable ``stream`` property raises nothing, the
    backing field keeps the real stream and the class keeps its original descriptor."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-14",
        r"""
        class Settable(logging.StreamHandler):
            @property
            def stream(self):
                return self._target

            @stream.setter
            def stream(self, value):
                self._target = value

            def emit(self, record):
                self.stream = self.stream
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        original = vars(Settable)['stream']
        handler = Settable(sys.stderr)
        with _classes_unchanged(Settable):
            for _ in range(2):
                _log_checked(handler, _record(RAW))
                assert vars(handler)['_target'] is REAL, vars(handler)['_target']
                assert vars(Settable)['stream'] is original, vars(Settable)['stream']
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == (_OWN_ESCAPED * 2).encode(), pty_result
    assert pipe_result.stderr == (_OWN_RAW * 2).encode(), pipe_result


def test_log_custom_row_i_case_15_no_subclass_of_the_handler_class(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Classes whose ``__init_subclass__`` raises or records each subclass, each with a read-only
    ``stream`` property: no error and no subclass is made."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-15",
        r"""
        refused, created = [], []

        class Refuses(logging.StreamHandler):
            def __init_subclass__(cls, **kwargs):
                refused.append(cls)
                raise TypeError(cls.__name__ + ': Refuses takes no subclass')

            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        class Records(logging.StreamHandler):
            def __init_subclass__(cls, **kwargs):
                super().__init_subclass__(**kwargs)
                created.append(cls)

            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        class Recorded(Records):  # made before the calls, so the record holds one entry
            pass

        record_before = list(created)
        assert record_before == [Recorded], record_before
        handlers = (Refuses(), Records())
        with _classes_unchanged(Refuses, Records):
            for _ in range(3):
                for handler in handlers:
                    _log_checked(handler, _record(RAW))
        assert refused == [], refused
        assert created == record_before, created
        assert Refuses.__subclasses__() == [], Refuses.__subclasses__()
        assert Records.__subclasses__() == [Recorded], Records.__subclasses__()
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == (_OWN_ESCAPED * 6).encode(), pty_result
    assert pipe_result.stderr == (_OWN_RAW * 6).encode(), pipe_result


def test_log_custom_row_i_case_16_wrapper_stays_until_the_last_overlapping_call(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Two instances of one class with a read-only ``stream`` property logged from two threads;
    the class shows the wrapper until the last of their calls ends."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-16",
        r"""
        class Shared(logging.StreamHandler):
            def __init__(self, gate=None):
                logging.Handler.__init__(self)
                self.gate = gate
                self.waiting = threading.Event()

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                if self.gate is not None:
                    self.waiting.set()
                    assert self.gate.wait(30), 'the event was never set'
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        class SharedChild(Shared):
            pass

        original = vars(Shared)['stream']
        gate = threading.Event()
        a, b, c = Shared(), Shared(gate), Shared()
        errors = []

        def _log_from_thread(handler, message, name):
            try:
                _log_checked(handler, _record(message), name=name)
            except BaseException as error:
                errors.append(error)

        thread_b = threading.Thread(target=_log_from_thread, args=(b, 'B:' + RAW, 'row-i-b'))
        thread_a = threading.Thread(target=_log_from_thread, args=(a, 'A:' + RAW, 'row-i-a'))
        with _classes_unchanged(Shared, SharedChild):
            try:
                thread_b.start()
                assert b.waiting.wait(30), ('B never reached its emit', errors)
                thread_a.start()
                thread_a.join(30)
                assert not thread_a.is_alive(), 'A did not end while B waits'
                assert errors == [], errors
                # B waits and A's call has ended: the class, and a subclass that inherits the
                # property, still show the wrapper.
                held = vars(Shared)['stream']
                if TERMINAL:
                    assert held is not original, held
                else:
                    assert held is original, held
                assert inspect.getattr_static(Shared, 'stream') is held
                assert inspect.getattr_static(SharedChild, 'stream') is held
                assert 'stream' not in vars(SharedChild), vars(SharedChild)
                assert c.stream is REAL, c.stream
            finally:
                gate.set()
                thread_b.join(30)
            assert not thread_b.is_alive(), 'B did not end'
            assert errors == [], errors
            assert vars(Shared)['stream'] is original, vars(Shared)['stream']
            assert inspect.getattr_static(Shared, 'stream') is original
            assert inspect.getattr_static(SharedChild, 'stream') is original
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == f"OWN\\x09A:{_VISIBLE}\nOWN\\x09B:{_VISIBLE}\n".encode(), pty_result
    assert pipe_result.stderr == f"OWN\tA:{_RAW}\nOWN\tB:{_RAW}\n".encode(), pipe_result


def test_log_custom_row_i_case_16_same_handler_from_two_threads_collects_both_calls(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """One handler with its own ``handle`` logged from two threads. B tries the handler's lock,
    through ``acquire`` or a ``with`` statement, while A's call waits inside ``emit``; on the
    terminal both lines show escaped, each collected whole, and B's never as written. Pivot holds
    no lock across an own ``handle``, so on the terminal, once A's ``handle`` lets the lock go,
    B's ``emit`` and A's collected final write race for it: the two lines can print in either
    order. On a pipe nothing is collected, so A's line, which its ``emit`` writes under the lock
    that B waits for, prints first."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-16-same-handler",
        r"""
        class Racing(Own):
            # Own's emit and an own handle that takes the lock through acquire. A's emit
            # waits on the gate; B's attempt at the lock, however it is taken, signals first.
            def __init__(self, stream):
                super().__init__(stream)
                self.inside = threading.Event()
                self.gate = threading.Event()
                self.lock = SignalingLock(self.lock, 'race-b')

            def handle(self, record):
                accepted = self.filter(record)
                if accepted:
                    self.acquire()
                    try:
                        self.emit(record)
                    finally:
                        self.release()
                return accepted

            def emit(self, record):
                if record.getMessage().startswith('A:'):
                    self.inside.set()
                    assert self.gate.wait(30), 'the gate was never opened'
                super().emit(record)

        handler = Racing(sys.stderr)
        logger = logging.getLogger('row-i-race')
        logger.propagate = False
        logger.handlers[:] = [handler]
        errors = []

        def _log_from_thread(message):
            try:
                logger.handle(_record(message))
            except BaseException as error:
                errors.append(error)

        thread_a = threading.Thread(target=_log_from_thread, args=('A:' + RAW,), name='race-a')
        thread_b = threading.Thread(target=_log_from_thread, args=('B:' + RAW,), name='race-b')
        with _unchanged(handler):
            try:
                thread_a.start()
                assert handler.inside.wait(30), ('A never reached its emit', errors)
                thread_b.start()
                assert handler.lock.attempted.wait(30), ('B never tried the lock', errors)
            finally:
                handler.gate.set()
                for thread in (thread_a, thread_b):
                    if thread.ident is not None:
                        thread.join(30)
            assert not thread_a.is_alive() and not thread_b.is_alive(), 'a thread did not end'
            assert errors == [], errors
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    a_pty, b_pty = f"OWN\\x09A:{_VISIBLE}\n", f"OWN\\x09B:{_VISIBLE}\n"
    assert pty_result.stderr in {(a_pty + b_pty).encode(), (b_pty + a_pty).encode()}, pty_result
    assert pipe_result.stderr == f"OWN\tA:{_RAW}\nOWN\tB:{_RAW}\n".encode(), pipe_result


def test_log_custom_row_i_case_16_console_deferral_takes_the_handler_lock_first(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """The TUI's console deferral on a root handler. (a) A handler with its own ``emit``: the
    deferral's release prints its held records while a live call from another thread waits for
    the handler's lock, then the live record prints. (b) A plain ``StreamHandler`` whose lock the
    main thread holds while the deferral ends: a live call from another thread waits for that
    lock before it takes the deferral's, so the release takes the handler's lock again, then the
    deferral's, and ends. Held and live records print once."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-16-deferral",
        r"""
        from pivot.cli import _run_common

        here = threading.current_thread()
        logger = logging.getLogger('row-i-deferral')
        saved = logging.getLogger().handlers[:]
        errors = []

        def _log_from_thread(message):
            try:
                logger.handle(_record(message))
            except BaseException as error:
                errors.append(error)

        # (a) The release holds the handler's lock, then the deferral's, while the live call tries
        # the handler's lock, which the hooks take before they call the deferral's wrapper.
        own = Own(sys.stderr)
        own.lock = SignalingLock(own.lock, 'deferral-own')
        own_live = threading.Thread(
            target=_log_from_thread, args=('live:' + RAW,), name='deferral-own'
        )

        class StartLiveInRelease(logging.Filter):
            releasing = False

            def filter(self, record):
                if self.releasing and threading.current_thread() is here and not own_live.ident:
                    own_live.start()
                    assert own.lock.attempted.wait(30), ('live never tried the lock', errors)
                return True

        start_live = StartLiveInRelease()
        own.addFilter(start_live)
        logging.getLogger().handlers[:] = [own]
        try:
            with _run_common.defer_console_logging():
                for name in ('held-1:', 'held-2:'):
                    logger.handle(_record(name + RAW))
                start_live.releasing = True
        finally:
            if own_live.ident is not None:
                own_live.join(30)
            logging.getLogger().handlers[:] = saved
        assert not own_live.is_alive(), 'the live call did not end'
        assert errors == [], errors

        # (b) The main thread holds the handler's lock, then ends the deferral. The live call waits
        # for the handler's lock before the deferral's, so the release, which takes the handler's
        # lock again, takes the deferral's and ends; the live record prints after the main thread
        # lets the handler's lock go.
        plain = logging.StreamHandler(sys.stderr)
        plain.setFormatter(F)
        plain.lock = SignalingLock(plain.lock, 'deferral-plain')
        plain_live = threading.Thread(
            target=_log_from_thread, args=('plain:' + RAW,), name='deferral-plain'
        )
        logging.getLogger().handlers[:] = [plain]
        try:
            with plain.lock, _run_common.defer_console_logging(hold_now=False):
                plain_live.start()
                assert plain.lock.attempted.wait(30), ('live never tried the lock', errors)
        finally:
            if plain_live.ident is not None:
                plain_live.join(30)
            logging.getLogger().handlers[:] = saved
        assert not plain_live.is_alive(), 'the live call did not end'
        assert errors == [], errors
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    names = ("held-1", "held-2", "live")
    plain_line = f"F\tplain:{_VISIBLE}\n"
    expected_pty = "".join(f"OWN\\x09{name}:{_VISIBLE}\n" for name in names) + plain_line
    expected_pipe = "".join(f"OWN\t{name}:{_RAW}\n" for name in names) + plain_line
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


def test_log_custom_row_i_case_16_takeover_waits_for_passing_write_and_flush(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A passing own-emit record reaches the consumer before TUI takeover, including its flush.

    Gate the real forwarding stream's write, then its flush, with the busy handler first and
    last among two console handlers. On a pipe the gated write runs under the handler's lock and
    its deferral's lock, so takeover's attempt to take the deferral's lock contends, whether it
    blocks on that lock or only tries it; synchronize on that contention. On a terminal the
    collected final write holds neither lock, so takeover takes the deferral's lock, marks the
    TUI started, lets the lock go and waits for the counted call; synchronize on that release,
    then check that takeover has still not returned two seconds later, while the write is held.
    No sleep: a takeover that does not wait for the passing write fails either check, and the
    order of write, flush and takeover is asserted once both are released.
    """
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-16-takeover",
        r"""
        from pivot.cli import _run_common

        class GatedStream(Recording):
            def __init__(self, target):
                super().__init__(target)
                self.writing = threading.Event()
                self.allow_write = threading.Event()
                self.flushing = threading.Event()
                self.allow_flush = threading.Event()
                self.order = []

            def write(self, text):
                if threading.current_thread().name == 'passing':
                    self.writing.set()
                    assert self.allow_write.wait(10), 'write gate was not released'
                    result = super().write(text)
                    self.order.append('write')
                    return result
                return super().write(text)

            def flush(self):
                # On a terminal, emit's own flush reaches this stream through the collector
                # before the collector's final write; gate only a flush that follows a write.
                if threading.current_thread().name == 'passing' and self.writes:
                    self.flushing.set()
                    assert self.allow_flush.wait(10), 'flush gate was not released'
                    super().flush()
                    self.order.append('flush')
                else:
                    super().flush()

        class TakeoverLock(SignalingLock):
            # The busy handler's deferral lock, the only lock takeover takes. The thread named
            # takeover sets boundary when it finds the lock held, whether it blocks on it or only
            # tries it, and each time it lets the lock go, which on a terminal is once it has
            # marked the TUI started. acquire takes an RLock's arguments, as takeover tries each
            # deferral lock but its first without blocking; only a blocking wait is bounded.
            def __init__(self, lock, boundary):
                super().__init__(lock, 'takeover')
                self.boundary = boundary

            def acquire(self, blocking=True, timeout=-1):
                if threading.current_thread().name == self.watch:
                    if self.lock.acquire(blocking=False):
                        return True
                    self.boundary.set()
                if not blocking:
                    return self.lock.acquire(blocking=False)
                if not self.lock.acquire(timeout=10):
                    raise RuntimeError('deferral lock did not become available')
                return True

            def release(self):
                self.lock.release()
                if threading.current_thread().name == self.watch:
                    self.boundary.set()

        logger = logging.getLogger('row-i-takeover')
        root_logger = logging.getLogger()
        saved = root_logger.handlers[:]
        previous = sys.stderr
        try:
            for active_index in (0, 1):
                sink = sys.stderr = GatedStream(previous)
                boundary = threading.Event()
                takeover_done = threading.Event()
                errors = []
                active = Own(sink)
                idle = logging.StreamHandler(sink)
                idle.setLevel(logging.CRITICAL)
                handlers = [idle]
                handlers.insert(active_index, active)
                root_logger.handlers[:] = handlers
                passing = _record('passing-' + str(active_index) + ':' + RAW)
                held = _record('held-' + str(active_index) + ':' + RAW)

                def _pass_record():
                    try:
                        logger.handle(passing)
                    except BaseException as error:
                        errors.append(error)

                def _take_over():
                    try:
                        console.start_holding()
                        sink.order.append('takeover')
                        takeover_done.set()
                    except BaseException as error:
                        errors.append(error)
                    finally:
                        # On a terminal, takeover that skips the busy handler's deferral lock
                        # returns at once, then signals the boundary here.
                        boundary.set()

                writer = threading.Thread(target=_pass_record, name='passing')
                starter = threading.Thread(target=_take_over, name='takeover')
                with _run_common.defer_console_logging(hold_now=False) as console:
                    hold = next(
                        f for f in active.filters if isinstance(f, _run_common._HoldWhileTuiRuns)
                    )
                    hold._lock = TakeoverLock(hold.filter_lock, boundary)
                    try:
                        writer.start()
                        assert sink.writing.wait(10), ('write never started', errors)
                        starter.start()
                        assert boundary.wait(10), ('takeover made no attempt', errors)
                        assert not takeover_done.is_set(), 'takeover preceded the stream write'
                        if TERMINAL:
                            # Takeover has let the lock go and waits for the held write's call.
                            starter.join(2)
                            assert starter.is_alive(), ('takeover returned before the write', errors)
                        sink.allow_write.set()
                        assert sink.flushing.wait(10), ('flush never started', errors)
                        assert not takeover_done.is_set(), 'takeover preceded the stream flush'
                    finally:
                        sink.allow_write.set()
                        sink.allow_flush.set()
                        if writer.ident is not None:
                            writer.join(15)
                        if starter.ident is not None:
                            starter.join(15)
                    assert not writer.is_alive() and not starter.is_alive(), 'threads did not end'
                    assert errors == [], errors
                    assert sink.order == ['write', 'flush', 'takeover'], sink.order
                    expected = (
                        'OWN\\x09passing-' + str(active_index) + ':' + VISIBLE + '\n'
                        if TERMINAL else 'OWN\tpassing-' + str(active_index) + ':' + RAW + '\n'
                    )
                    assert sink.writes == [expected], sink.writes
                    logger.handle(passing)
                    logger.handle(held)
                    logger.handle(held)
                    assert sink.writes == [expected], 'held or repeated record escaped takeover'
                assert len(sink.writes) == 2, sink.writes
        finally:
            root_logger.handlers[:] = saved
            sys.stderr = previous
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    names = ("passing-0", "held-0", "passing-1", "held-1")
    expected_pty = "".join(f"OWN\\x09{name}:{_VISIBLE}\n" for name in names)
    expected_pipe = "".join(f"OWN\t{name}:{_RAW}\n" for name in names)
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


def test_log_custom_row_i_case_17_refusing_metaclass_still_collects(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A handler class whose metaclass refuses ``__setattr__`` and ``__delattr__``, with a
    read-only ``stream`` property: collected like ``Own``, class ``__dict__`` as before."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-17",
        r"""
        class Refusing(type):
            def __setattr__(cls, name, value):
                raise AttributeError(cls.__name__ + ' is frozen')

            def __delattr__(cls, name):
                raise AttributeError(cls.__name__ + ' is frozen')

        class Frozen(logging.StreamHandler, metaclass=Refusing):
            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        handler = Frozen()
        with _classes_unchanged(Frozen):
            _log_checked(handler, _record(RAW))
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == _OWN_ESCAPED.encode(), pty_result
    assert pipe_result.stderr == _OWN_RAW.encode(), pipe_result


def test_log_custom_row_i_case_18_logger_queue_listener_and_memory_handler_routes(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """``OwnHandle`` and ``Own`` reached through ``Logger.callHandlers``, a ``QueueListener`` and
    a ``MemoryHandler``'s ``flush``."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-18",
        r"""
        with _recorded_stderr():
            own_handle, own = OwnHandle(sys.stderr), Own(sys.stderr)
            handlers = (own_handle, own)
            for handler in handlers:
                _log_checked(handler, _record('logger:' + RAW))
            for handler in handlers:
                listener = logging.handlers.QueueListener(queue.SimpleQueue(), handler)
                with _unchanged(handler):
                    listener.start()
                    listener.queue.put(_record('queue:' + RAW))
                    listener.stop()
            for handler in handlers:
                memory = logging.handlers.MemoryHandler(
                    10, logging.CRITICAL + 1, handler, flushOnClose=False
                )
                memory.handle(_record('memory:' + RAW))
                with _unchanged(handler):
                    memory.flush()
                memory.close()
        # On the terminal, nothing reached the stream while the own handle ran, on each route.
        assert own_handle.reached == [0 if TERMINAL else 1] * 3, own_handle.reached
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    routes = ("logger", "queue", "memory")
    expected_pty = "".join(
        f"OWN\\x09{route}:{_VISIBLE}\\x0aAFTER\\x09\nOWN\\x09{route}:{_VISIBLE}\n"
        for route in routes
    )
    expected_pipe = "".join(
        f"OWN\t{route}:{_RAW}\nAFTER\t\nOWN\t{route}:{_RAW}\n" for route in routes
    )
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


def test_log_custom_row_i_case_18_duck_handlers_get_the_logged_record_on_every_route(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Handlers that logging takes with only ``level`` and ``handle``, a plain class, one with
    ``__slots__``, a ``Mock`` and a ``Mock`` with a ``StreamHandler`` spec, reached through
    ``Logger.callHandlers``, a ``QueueListener`` and a ``MemoryHandler``'s ``flush``: each gets
    the logged record itself, and its own writes to the process's stderr print as written. They
    stay attached through an embedded call that attaches more of them and a real
    ``logging.Handler`` and logs a typed record: its end closes only the real handler and gives
    the logger back its own handler list and level, ducks still in it."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-18-duck",
        r"""
        import unittest.mock
        import click
        from pivot import cli

        received, closed = [], []

        def _write(prefix, record):
            received.append(record)
            sys.stderr.write(prefix + '\t' + record.getMessage() + '\n')

        class Duck:
            level = 0

            def __init__(self, prefix):
                self.prefix = prefix

            def handle(self, record):
                _write(self.prefix, record)

        class Slotted:
            __slots__ = ('level', 'prefix')

            def __init__(self, prefix):
                self.level = 0
                self.prefix = prefix

            def handle(self, record):
                _write(self.prefix, record)

        def _mock(prefix, **spec):
            handler = unittest.mock.Mock(**spec)
            handler.level = 0
            handler.handle.side_effect = lambda record: _write(prefix, record)
            handler.close.side_effect = lambda: closed.append(handler)
            return handler

        handlers = (
            Duck('DUCK'), Slotted('SLOT'), _mock('MOCK'), _mock('SPEC', spec=logging.StreamHandler)
        )
        routes = ('logger', 'queue', 'memory')
        records = {route: _record(route + ':' + RAW) for route in routes}
        logger = logging.getLogger('row-i-duck')
        logger.propagate = False
        logger.handlers[:] = handlers
        logger.handle(records['logger'])
        listener = logging.handlers.QueueListener(queue.SimpleQueue(), *handlers)
        listener.start()
        listener.queue.put(records['queue'])
        listener.stop()
        for handler in handlers:
            memory = logging.handlers.MemoryHandler(
                10, logging.CRITICAL + 1, handler, flushOnClose=False
            )
            memory.handle(records['memory'])
            memory.flush()
            memory.close()
        sent = [records[route] for route in routes for _ in handlers]
        assert len(received) == len(sent), received
        assert all(got is record for got, record in zip(received, sent)), received

        # The four stay attached while an embedded call, through its own Pivot group, attaches two
        # more and a real Handler in a new list, sets the logger's level, logs a record whose
        # message is an object, and returns with all of them attached.
        class Nested(cli.PivotGroup):
            def get_command(self, ctx, cmd_name):
                return self.commands.get(cmd_name) or super().get_command(ctx, cmd_name)

        class Real(logging.Handler):
            def emit(self, record):
                _write('REAL', record)

            def close(self):
                closed.append(self)
                super().close()

        class Typed:
            def __str__(self):
                return 'typed:%s'

        typed = Typed()
        embedded = logging.LogRecord('c', logging.WARNING, 'f.py', 1, typed, (RAW,), None)
        fields = dict(vars(embedded))
        late = (Duck('LATE'), _mock('LATE-SPEC', spec=logging.StreamHandler))

        def _attach():
            real = Real()
            logger.setLevel(logging.DEBUG)
            logger.handlers = [*handlers, *late, real]
            logger.handle(embedded)
            return real

        group = Nested(name='nested')
        group.add_command(click.Command('attach', callback=_attach))
        prior = logger.handlers
        received.clear()
        real = group.main(args=['attach'], prog_name='nested', standalone_mode=False)
        assert type(real) is Real, real
        assert closed == [real], closed
        assert logger.handlers is prior and len(prior) == len(handlers), logger.handlers
        assert all(got is handler for got, handler in zip(prior, handlers)), prior
        assert logger.level == logging.NOTSET, logger.level
        assert len(received) == len(handlers) + 3, received
        assert all(got is embedded for got in received), received
        assert embedded.msg is typed and embedded.args[0] is RAW, (embedded.msg, embedded.args)
        assert vars(embedded) == fields, vars(embedded)
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    expected = "".join(
        f"{prefix}\t{route}:{_RAW}\n"
        for route in ("logger", "queue", "memory")
        for prefix in ("DUCK", "SLOT", "MOCK", "SPEC")
    ) + "".join(
        f"{prefix}\ttyped:{_RAW}\n"
        for prefix in ("DUCK", "SLOT", "MOCK", "SPEC", "LATE", "LATE-SPEC", "REAL")
    )
    assert pty_result.stderr == expected.encode(), pty_result
    assert pipe_result.stderr == expected.encode(), pipe_result


def test_log_custom_row_i_case_18_reentry_through_another_own_emit_stays_collected(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Handler A's own ``emit`` logs to handler B, whose own ``emit`` logs back to A. On the
    terminal, A's second record is collected into A's first call and B's call is collected on its
    own: no control character prints raw, and each record reaches its handler's ``emit`` once."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-18-reentry",
        r"""
        class Outer(logging.StreamHandler):
            # Its first record's emit logs to a Bridge, which logs back to this handler.
            def __init__(self, stream):
                super().__init__(stream)
                self.seen = []

            def emit(self, record):
                self.seen.append(record.getMessage())
                if record.getMessage().startswith('outer:'):
                    self.stream.write('O1\t')
                    logging.getLogger('row-i-bridge').handle(_record('bridge:' + RAW))
                    self.stream.write('O2\n')
                else:
                    self.stream.write('RE\t' + record.getMessage() + '\n')
                self.flush()

        class Bridge(Outer):
            def emit(self, record):
                self.seen.append(record.getMessage())
                self.stream.write('B1\t' + record.getMessage() + '\t')
                logging.getLogger('row-i-back').handle(_record('back:' + RAW))
                self.stream.write('B2\n')
                self.flush()

        outer, bridge = Outer(sys.stderr), Bridge(sys.stderr)
        for name, handler in (('row-i-bridge', bridge), ('row-i-back', outer)):
            route = logging.getLogger(name)
            route.propagate = False
            route.handlers[:] = [handler]
        with _unchanged(bridge):
            _log_checked(outer, _record('outer:' + RAW))
        assert outer.seen == ['outer:' + RAW, 'back:' + RAW], outer.seen
        assert bridge.seen == ['bridge:' + RAW], bridge.seen
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    expected_pty = f"B1\\x09bridge:{_VISIBLE}\\x09B2\nO1\\x09RE\\x09back:{_VISIBLE}\\x0aO2\n"
    expected_pipe = f"O1\tB1\tbridge:{_RAW}\tRE\tback:{_RAW}\nB2\nO2\n"
    assert pty_result.stderr == expected_pty.encode(), pty_result
    assert pipe_result.stderr == expected_pipe.encode(), pipe_result


def test_log_custom_row_i_case_19_immutable_property_class_runs_unchanged(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An immutable handler class with a read-only ``stream`` property runs its ``emit``
    unchanged; a mutable class with the same property beside it is covered."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-19",
        r"""
        class Immutable(logging.StreamHandler):
            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        during = []

        class Mutable(logging.StreamHandler):
            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                # What the class shows during its call, through vars and inspect.getattr_static
                during.append((vars(Mutable)['stream'], inspect.getattr_static(Mutable, 'stream')))
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        immutable_property = vars(Immutable)['stream']
        mutable_property = vars(Mutable)['stream']
        immutable, mutable = Immutable(), Mutable()
        logger = logging.getLogger('row-i-19')
        logger.propagate = False
        logger.handlers[:] = [immutable, mutable]
        with _immutable(Immutable), _classes_unchanged(Immutable, Mutable):
            with _unchanged(immutable), _unchanged(mutable):
                logger.handle(_record(RAW))
        [(held, static)] = during
        assert static is held, (static, held)
        if TERMINAL:
            assert held is not mutable_property, held
        else:
            assert held is mutable_property, held
        assert vars(Immutable)['stream'] is immutable_property, vars(Immutable)['stream']
        assert vars(Mutable)['stream'] is mutable_property, vars(Mutable)['stream']
        assert inspect.getattr_static(Mutable, 'stream') is mutable_property
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == (_OWN_RAW + _OWN_ESCAPED).encode(), pty_result
    assert pipe_result.stderr == (_OWN_RAW * 2).encode(), pipe_result


def test_log_custom_row_i_case_20_immutable_class_with_stream_attribute_is_covered(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An immutable handler class whose stream is an instance attribute: collected like ``Own``."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-20",
        r"""
        class ImmutableAttribute(logging.StreamHandler):
            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        handler = ImmutableAttribute(sys.stderr)
        with _immutable(ImmutableAttribute), _classes_unchanged(ImmutableAttribute):
            _log_checked(handler, _record(RAW))
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == _OWN_ESCAPED.encode(), pty_result
    assert pipe_result.stderr == _OWN_RAW.encode(), pipe_result


def test_log_custom_row_i_case_21_mutable_subclass_of_immutable_property_class(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """A mutable subclass that inherits its read-only ``stream`` property from an immutable
    class: collected like ``Own``, the wrapper on the subclass during the call, both classes'
    ``__dict__`` as before after it."""
    probe = terminal_probe_driver
    root = _row_i_project(
        probe,
        "custom-row-i-21",
        r"""
        during = []

        class ImmutableBase(logging.StreamHandler):
            def __init__(self):
                logging.Handler.__init__(self)

            @property
            def stream(self):
                return sys.stderr

            def emit(self, record):
                # What both classes show during the call
                cls = type(self)
                during.append((
                    vars(cls).get('stream'),
                    inspect.getattr_static(cls, 'stream'),
                    vars(ImmutableBase)['stream'],
                ))
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        class MutableChild(ImmutableBase):
            pass

        original = vars(ImmutableBase)['stream']
        handler = MutableChild()
        with _immutable(ImmutableBase), _classes_unchanged(ImmutableBase, MutableChild):
            _log_checked(handler, _record(RAW))
        [(shadow, static, base_entry)] = during
        assert base_entry is original, base_entry
        if TERMINAL:
            assert shadow is not None and shadow is not original, shadow
            assert static is shadow, (static, shadow)
        else:
            assert shadow is None, shadow
            assert static is original, static
        assert 'stream' not in vars(MutableChild), vars(MutableChild)
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    assert pty_result.stderr == _OWN_ESCAPED.encode(), pty_result
    assert pipe_result.stderr == _OWN_RAW.encode(), pipe_result


_FAILING_SINK_SOURCE = r"""
import logging, sys

class FailingStream:
    def __init__(self, operation, error):
        self.operation = operation
        self.error = error
        self.written = False

    def isatty(self):
        return sys.__stderr__.isatty()

    def write(self, text):
        if self.operation == 'write':
            raise self.error
        self.written = True
        return len(text)

    def flush(self):
        # super().emit's flush before any real write succeeds; only the final flush fails.
        if self.operation == 'flush' and self.written:
            raise self.error

seen, errors = [], []

class Recorder(logging.Handler):
    def emit(self, record):
        seen.append(record)

logger = logging.getLogger('deferred-sink')
logger.propagate = False
"""


@pytest.mark.parametrize(
    ("operation", "failure"),
    (
        pytest.param("write", "UnicodeEncodeError('ascii', 'é', 0, 1, 'strict')", id="encoding"),
        pytest.param("write", "OSError('write failed')", id="write"),
        pytest.param("flush", "OSError('flush failed')", id="flush"),
    ),
)
@pytest.mark.parametrize(
    ("handler_class", "error_count"),
    (
        pytest.param("SuperEmit", 0, id="default-policy"),
        pytest.param("NotifyingEmit", 1, id="custom-policy"),
    ),
)
def test_log_custom_row_i_deferred_sink_failure_uses_handler_error_policy(
    terminal_probe_driver: terminal_probe.Probe,
    operation: str,
    failure: str,
    handler_class: str,
    error_count: int,
) -> None:
    """Deferred write/flush failures reach handleError and let later handlers continue."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "deferred-sink-failure",
        _FAILING_SINK_SOURCE
        + textwrap.dedent(
            f"""
            class SuperEmit(logging.StreamHandler):
                def emit(self, record):
                    super().emit(record)

            class NotifyingEmit(SuperEmit):
                def handleError(self, record):
                    assert self.stream is sink, 'sink failure was not deferred'
                    errors.append(sys.exception())

            sink_failure = {failure}
            sink = FailingStream({operation!r}, sink_failure)
            handler = {handler_class}(sink)
            logger.handlers[:] = [handler, Recorder()]
            original = logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None)
            previous, previous_raise = sys.stderr, logging.raiseExceptions
            sys.stderr, logging.raiseExceptions = sink, False
            try:
                logger.handle(original)
                assert handler.stream is sink
                assert seen == [original], seen
                assert errors == [sink_failure] * {error_count}, errors
            finally:
                sys.stderr, logging.raiseExceptions = previous, previous_raise
                handler.stream = previous
                logger.handlers.clear()
            """
        ),
    )

    result = probe.run(root, "--quiet", "list", terminal=True)

    assert result == terminal_probe.Capture(0, b"", b""), result


@pytest.mark.parametrize("operation", ("write", "flush"))
@pytest.mark.parametrize(
    "error_hook",
    (
        pytest.param("errors.append(sys.exception())", id="reporting-hook"),
        pytest.param(
            "errors.append(sys.exception()); raise ValueError('error hook failed')",
            id="raising-hook",
        ),
    ),
)
def test_log_custom_row_i_deferred_sink_failure_preserves_emit_error(
    terminal_probe_driver: terminal_probe.Probe, operation: str, error_hook: str
) -> None:
    """A failing final write/flush or error hook must not replace the exception from emit."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "emit-and-sink-failure",
        _FAILING_SINK_SOURCE
        + textwrap.dedent(
            f"""
            emit_failure = RuntimeError('emit failed')
            sink_failure = OSError('sink failed')

            class PartialEmit(logging.StreamHandler):
                def emit(self, record):
                    self.stream.write('PART\\t')
                    raise emit_failure

                def handleError(self, record):
                    {error_hook}

            sink = FailingStream({operation!r}, sink_failure)
            handler = PartialEmit(sink)
            logger.handlers[:] = [handler, Recorder()]
            previous = sys.stderr
            sys.stderr = sink
            try:
                try:
                    logger.warning(RAW)
                except RuntimeError as error:
                    assert error is emit_failure, error
                else:
                    raise AssertionError('emit failure did not propagate')
                assert handler.stream is sink
                assert seen == [], seen
                assert errors == [sink_failure], errors
            finally:
                sys.stderr = previous
                handler.stream = previous
                logger.handlers.clear()
            """
        ),
    )

    result = probe.run(root, "--quiet", "list", terminal=True)

    assert result == terminal_probe.Capture(0, b"", b""), result


def test_log_custom_row_i_empty_emit_does_not_write_or_flush(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """An empty collected emission must not touch its underlying sink."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "empty-emit",
        _FAILING_SINK_SOURCE
        + textwrap.dedent(
            """
            class UntouchedStream(FailingStream):
                def flush(self):
                    raise AssertionError('empty emission flushed')

            class EmptyEmit(logging.StreamHandler):
                def emit(self, record):
                    pass

                def handleError(self, record):
                    raise AssertionError('empty emission touched sink')

            sink = UntouchedStream('write', AssertionError('empty emission wrote'))
            handler = EmptyEmit(sink)
            logger.handlers[:] = [handler, Recorder()]
            previous = sys.stderr
            sys.stderr = sink
            try:
                logger.warning(RAW)
                assert len(seen) == 1, seen
            finally:
                sys.stderr = previous
                handler.stream = previous
                logger.handlers.clear()
            """
        ),
    )

    result = probe.run(root, "--quiet", "list", terminal=True)

    assert result == terminal_probe.Capture(0, b"", b""), result


# =============================================================================
# Unit test: nested FileProxy around a terminal
# =============================================================================


class _StubStream:
    def __init__(self, tty: bool) -> None:
        self._tty: bool = tty

    def isatty(self) -> bool:
        return self._tty

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


@pytest.mark.parametrize(
    ("inner_tty", "expected"),
    (
        pytest.param(True, True, id="nested-proxy-around-terminal"),
        pytest.param(False, False, id="nested-proxy-around-pipe"),
    ),
)
def test_is_terminal_follows_nested_file_proxy(inner_tty: bool, expected: bool) -> None:
    """FileProxy around a FileProxy around a terminal (or non-terminal) answers as the file."""
    inner: Any = _StubStream(inner_tty)
    console = rich.console.Console(file=inner)
    first_proxy: Any = rich.file_proxy.FileProxy(console, inner)
    outer_proxy = rich.file_proxy.FileProxy(console, first_proxy)

    assert _terminal_values.is_terminal(outer_proxy) is expected
