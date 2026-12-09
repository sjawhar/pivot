from __future__ import annotations

import json
import pathlib
import textwrap
from typing import Any

import pytest
import rich.console
import rich.file_proxy

from pivot import display
from pivot.cli import _terminal_values
from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

_VISIBLE = cases.VISIBLE_FRAGMENT
_RAW = cases.FRAGMENT

# Common setup for c-log-readers: logger `native`, propagation off, two filters (fixed created/msecs
# so asctime matches across terminal and pipe runs, and pre-handler record snapshot), a StreamHandler
# on sys.stderr, a recorder checking record identity and attributes, and a raw FileHandler.
_READER_PRELUDE = r"""
import json, logging, pathlib, sys
from pivot import display

kept = []
recorded = []

class FixedTime(logging.Filter):
    def filter(self, record):
        record.created = 1700000000.0
        record.msecs = 123.0
        return True

class KeepRecord(logging.Filter):
    def filter(self, record):
        kept.append((record, record.__dict__.copy(), {k: type(v) for k, v in record.__dict__.items()}))
        return True

class Recorder(logging.Handler):
    def emit(self, record):
        original, before, types = kept[-1]
        assert record is original, 'recorder did not receive original record'
        assert record.__dict__.keys() == before.keys(), (record.__dict__.keys(), before.keys())
        for key, value in before.items():
            assert record.__dict__[key] is value, (key, record.__dict__[key], value)
            assert type(record.__dict__[key]) is types[key], (key, type(record.__dict__[key]), types[key])
        recorded.append(record)

logger = logging.getLogger('native')
logger.propagate = False
logger.setLevel(logging.WARNING)
logger.addFilter(FixedTime())
logger.addFilter(KeepRecord())
stderr_handler = logging.StreamHandler(sys.stderr)
recorder = Recorder()
file_handler = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
logger.handlers[:] = [stderr_handler, recorder, file_handler]
"""


def _helper_native_project(probe: terminal_probe.Probe, name: str, body: str) -> pathlib.Path:
    return probe_helpers.pipeline_project(probe, name, _READER_PRELUDE + textwrap.dedent(body))


def _helper_run_pair(
    probe: terminal_probe.Probe, root: pathlib.Path
) -> tuple[terminal_probe.Capture, terminal_probe.Capture]:
    """Run installed ``pivot --quiet list`` on a real pseudo-terminal and on a pipe."""
    pty_result = probe.run(root, "--quiet", "list", terminal=True)
    pipe_result = probe.run(root, "--quiet", "list", terminal=False)
    assert pty_result.status == 0 and pty_result.stdout == b"", pty_result
    assert pipe_result.status == 0 and pipe_result.stdout == b"", pipe_result
    return pty_result, pipe_result


def _helper_assert_native_pair(
    probe: terminal_probe.Probe, root: pathlib.Path, expected: bytes
) -> tuple[terminal_probe.Capture, terminal_probe.Capture]:
    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pty_result.stderr == expected, pty_result
    assert pipe_result.stderr == expected, pipe_result
    return pty_result, pipe_result


# =============================================================================
# c-log-readers: spec Decision 6, native formatter (rows a to l)
# =============================================================================


def test_log_readers_row_a_preserves_format_controls_and_escapes_fields(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row a: format's own ESC codes and TAB print raw; message and p escape."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-a",
        r"""
        fmt = '\x1b[1m%(levelname)s\x1b[0m\t%(name)s:%(message)s|%(p)s'
        stderr_handler.setFormatter(logging.Formatter(fmt))
        file_handler.setFormatter(logging.Formatter(fmt))
        logger.warning(RAW, extra={'path': RAW, 'p': pathlib.Path(RAW)})
        file_handler.flush()
        file_handler.close()
        assert len(recorded) == 1
        assert pathlib.Path('raw.log').read_bytes() == (
            f'\x1b[1mWARNING\x1b[0m\tnative:{RAW}|{RAW}\n'
        ).encode()
        """,
    )

    expected = f"\x1b[1mWARNING\x1b[0m\tnative:{_VISIBLE}|{_VISIBLE}\n".encode()
    _helper_assert_native_pair(probe, root, expected)


def test_log_readers_row_b_width_precision_and_numeric_across_styles(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row b: precision cuts raw text before escape; width pads escaped text."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-b",
        r"""
        specs = (
            ('%', '%(lineno)05d|%(p)80s|%(p)80r|%(p).3s'),
            ('{', '{lineno:05d}|{p!s:>80}|{p!r:>80}|{p!s:.3}'),
            ('$', '$lineno|$p'),
        )
        linenos = []
        for style, fmt in specs:
            stderr_handler.setFormatter(logging.Formatter(fmt, style=style))
            file_handler.setFormatter(logging.Formatter(fmt, style=style))
            logger.warning(RAW, extra={'path': RAW, 'p': pathlib.Path(RAW)})
            linenos.append(recorded[-1].lineno)
        file_handler.flush()
        file_handler.close()
        pathlib.Path('linenos.json').write_text(json.dumps(linenos))
        raw_p = pathlib.Path(RAW)
        expected_raw = (
            f'{linenos[0]:05d}|{str(raw_p):>80}|{repr(raw_p):>80}|{str(raw_p):.3}\n'
            f'{linenos[1]:05d}|{str(raw_p):>80}|{repr(raw_p):>80}|{str(raw_p):.3}\n'
            f'{linenos[2]}|{raw_p}\n'
        )
        assert pathlib.Path('raw.log').read_bytes() == expected_raw.encode()
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    linenos: list[int] = json.loads((root / "linenos.json").read_text())
    escaped_repr = display.safe_line(repr(pathlib.Path(_RAW)))
    expected = (
        f"{linenos[0]:05d}|{_VISIBLE:>80}|{escaped_repr:>80}|a\\x0ab\n"
        f"{linenos[1]:05d}|{_VISIBLE:>80}|{escaped_repr:>80}|a\\x0ab\n"
        f"{linenos[2]}|{_VISIBLE}\n"
    ).encode()
    assert pty_result.stderr == expected, pty_result
    assert pipe_result.stderr == expected, pipe_result


def test_log_readers_row_c_unplaced_extra_is_never_converted(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row c: extra field not placed by format never runs __str__/__repr__/__format__."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-c",
        r"""
        class Unused:
            def __str__(self):
                raise AssertionError('unused __str__ called')
            def __repr__(self):
                raise AssertionError('unused __repr__ called')
            def __format__(self, spec):
                raise AssertionError('unused __format__ called')

        fmt = '%(levelname)s:%(message)s'
        stderr_handler.setFormatter(logging.Formatter(fmt))
        file_handler.setFormatter(logging.Formatter(fmt))
        logger.warning(RAW, extra={'path': RAW, 'p': pathlib.Path(RAW), 'unused': Unused()})
        file_handler.flush()
        file_handler.close()
        assert len(recorded) == 1
        assert pathlib.Path('raw.log').read_bytes() == f'WARNING:{RAW}\n'.encode()
        """,
    )

    _helper_assert_native_pair(probe, root, f"WARNING:{_VISIBLE}\n".encode())


def test_log_readers_row_d_custom_dunder_format_called_once_with_spec(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row d: custom __format__ is called once with '>20' and result escaped."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-d",
        r"""
        class Once:
            def __init__(self):
                self.calls = []
            def __format__(self, spec):
                self.calls.append(spec)
                if not spec:
                    raise ValueError('empty spec refused')
                return RAW + spec

        once = Once()
        stderr_handler.setFormatter(logging.Formatter('{once:>20}', style='{'))
        file_handler.setFormatter(logging.Formatter('%(levelname)s'))
        logger.warning(RAW, extra={'path': RAW, 'p': pathlib.Path(RAW), 'once': once})
        assert once.calls == ['>20'], once.calls
        file_handler.flush()
        file_handler.close()
        assert len(recorded) == 1
        """,
    )

    _helper_assert_native_pair(probe, root, f"{_VISIBLE}>20\n".encode())


def test_log_readers_row_e_preserves_original_record_identity_and_factory_getter(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row e: no message/asctime/exc_text mutation; factory getMessage gets original."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-e",
        r"""
        getter_calls = []

        class FactoryRecord(logging.LogRecord):
            def getMessage(self):
                getter_calls.append((self, type(self), type(self.p)))
                return super().getMessage()

        previous_factory = logging.getLogRecordFactory()
        logging.setLogRecordFactory(FactoryRecord)
        try:
            fmt = '%(asctime)s %(message)s'
            stderr_handler.setFormatter(logging.Formatter(fmt))
            file_handler.setFormatter(logging.Formatter(fmt))
            logger.warning(RAW, extra={'path': RAW, 'p': pathlib.Path(RAW)})
            first_orig, first_before, _ = kept[0]
            assert 'message' not in first_before and 'asctime' not in first_before
            assert first_before['exc_text'] is None
            assert getter_calls[0] == (first_orig, FactoryRecord, type(pathlib.Path(RAW)))
            assert issubclass(getter_calls[0][2], pathlib.Path)
            # First call is stderr_handler, second call is file_handler.
            assert len(getter_calls) == 2 and getter_calls[1][0] is first_orig

            try:
                raise ValueError(RAW)
            except ValueError:
                logger.warning(RAW, exc_info=True, extra={'path': RAW, 'p': pathlib.Path(RAW)})
            second_orig, second_before, _ = kept[1]
            assert 'message' not in second_before and 'asctime' not in second_before
            assert second_before['exc_text'] is None
            assert getter_calls[2] == (second_orig, FactoryRecord, type(pathlib.Path(RAW)))
            assert issubclass(getter_calls[2][2], pathlib.Path)
            assert len(getter_calls) == 4 and getter_calls[3][0] is second_orig
        finally:
            logging.setLogRecordFactory(previous_factory)
        file_handler.flush()
        file_handler.close()
        raw_bytes = pathlib.Path('raw.log').read_bytes()
        assert RAW.encode() in raw_bytes and ('ValueError: ' + RAW).encode() in raw_bytes
        asctime = logging.Formatter(fmt).formatTime(kept[0][0])
        pathlib.Path('asctime.txt').write_text(asctime)
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pty_result.stderr == pipe_result.stderr
    asctime = (root / "asctime.txt").read_text()
    lines = pty_result.stderr.decode().splitlines()
    assert lines[0] == f"{asctime} {_VISIBLE}", lines
    assert lines[1] == f"{asctime} {_VISIBLE}", lines
    assert lines[2] == "Traceback (most recent call last):", lines
    assert lines[-1] == f"ValueError: {_VISIBLE}", lines
    assert not any(c in pty_result.stderr for c in (b"\r", b"\t", b"\x1b")), pty_result
    assert "\u202e".encode() not in pty_result.stderr, pty_result


def test_log_readers_row_f_safe_formatter_composed_messages_and_tracebacks(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row f: _SafeFormatter composed layout, %s args, no-args %%, instance getter, tb."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "readers-row-f",
        r"""
        import linecache, logging
        from pivot import display

        root_logger = logging.getLogger()
        root_logger.warning(display.compose('Refused:\n  {path}\nTip: keep the layout', path=RAW))

        class Counted:
            def __init__(self):
                self.calls = 0
            def __str__(self):
                self.calls += 1
                return RAW

        counted = Counted()
        root_logger.warning(display.compose('Line one\nval=%s'), counted)
        assert counted.calls == 1, counted.calls

        # Plain '%s' template with a composed argument keeps the argument's authored line break;
        # the same template with a plain string escapes its line break.
        root_logger.warning('%s', display.compose('Refused:\n  {path}', path=RAW))
        root_logger.warning('%s', 'x\ny')

        # With no arguments, plain and composed messages keep literal %% and %s without applying %.
        root_logger.warning('literal %% and %s')
        root_logger.warning(display.compose('keep %%\n  {path}', path=RAW))

        # Native LogRecord instance with its own instance-level getMessage: called once, escaped whole.
        instance_calls = []
        instance_record = logging.LogRecord(
            'root', logging.WARNING, 'f.py', 1, 'unused', (), None
        )

        def _instance_get_message():
            instance_calls.append(1)
            return 'instance\n' + RAW

        instance_record.getMessage = _instance_get_message
        root_logger.handle(instance_record)
        assert len(instance_calls) == 1, instance_calls

        filename = 'source_' + RAW + '.py'
        source = 'raise ValueError(RAW)  # line a b c\td\x1b[31mRED\u202e\n'
        linecache.cache[filename] = (len(source), None, [source], filename)
        try:
            exec(compile(source, filename, 'exec'))
        except ValueError:
            root_logger.warning('boom', exc_info=True)
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pty_result.stderr == pipe_result.stderr
    text = pty_result.stderr.decode()
    expected_prefix = (
        f"Refused:\n  {_VISIBLE}\nTip: keep the layout\n"
        f"Line one\nval={_VISIBLE}\n"
        f"Refused:\n  {_VISIBLE}\n"
        "x\\x0ay\n"
        "literal %% and %s\n"
        f"keep %%\n  {_VISIBLE}\n"
        f"instance\\x0a{_VISIBLE}\n"
        "boom\n"
        "Traceback (most recent call last):\n"
    )
    assert text.startswith(expected_prefix), repr(text)
    assert f'  File "source_{_VISIBLE}.py", line 1, in <module>\n' in text, repr(text)
    assert "    raise ValueError(RAW)  # line a b c\\x09d\\x1b[31mRED\\u202e\n" in text, repr(text)
    assert text.endswith(f"ValueError: {_VISIBLE}\n"), repr(text)
    assert not any(c in pty_result.stderr for c in (b"\r", b"\t", b"\x1b")), pty_result
    assert "\u202e".encode() not in pty_result.stderr, pty_result


def test_log_readers_row_g_message_getter_called_once_and_spec_cuts_raw(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row g: getMessage runs once even when unplaced; %.6s cuts raw then escapes."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-g",
        r"""
        calls = []

        class CountingRecord(logging.LogRecord):
            def getMessage(self):
                calls.append(self)
                return super().getMessage()

        previous_factory = logging.getLogRecordFactory()
        logging.setLogRecordFactory(CountingRecord)
        try:
            logger.handlers[:] = [stderr_handler, recorder]
            stderr_handler.setFormatter(logging.Formatter('%(levelname)s'))
            logger.warning(RAW)
            assert len(calls) == 1, calls

            calls.clear()
            stderr_handler.setFormatter(logging.Formatter('%(message)s|%(message).6s|%(message)r'))
            logger.warning(RAW)
            assert len(calls) == 1, calls
        finally:
            logging.setLogRecordFactory(previous_factory)

        # Composed message with %.6s is cut from its raw text and escaped whole.
        stderr_handler.setFormatter(logging.Formatter('%(message).6s'))
        logger.warning(display.compose('ab\n{v}', v='cd\nef'))
        file_handler.close()
        """,
    )

    expected = (
        f"WARNING\n{_VISIBLE}|a\\x0ab\\x0dc\\x09|{display.safe_line(repr(_RAW))}\nab\\x0acd\\x0a\n"
    ).encode()
    _helper_assert_native_pair(probe, root, expected)


def test_log_readers_row_h_defaults_nested_spec_attr_and_index(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row h: defaults fallback, record precedence, nested spec ESC fill, q.name, m[k]."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-h",
        r"""
        class Holder:
            def __init__(self, name):
                self.name = name

        brace_fmt = '{d}|{p}|{p!s:>{w}}|{p!s:{f}}|{q.name}|{m[k]}'
        stderr_handler.setFormatter(
            logging.Formatter(brace_fmt, style='{', defaults={'d': RAW, 'p': 'default', 'w': 10})
        )
        file_handler.setFormatter(
            logging.Formatter(brace_fmt, style='{', defaults={'d': RAW, 'p': 'default', 'w': 10})
        )
        extra = {
            'p': RAW, 'w': 80, 'f': '\x1b<85', 'q': Holder(RAW), 'm': {'k': RAW},
        }
        logger.warning('ignored', extra=extra)

        pct_fmt = '%(d)s'
        stderr_handler.setFormatter(logging.Formatter(pct_fmt, defaults={'d': RAW}))
        file_handler.setFormatter(logging.Formatter(pct_fmt, defaults={'d': RAW}))
        logger.warning('ignored')
        file_handler.flush()
        file_handler.close()
        assert len(recorded) == 2
        """,
    )

    nested_w = display.safe_line(format(_RAW, ">80"))
    nested_f = display.safe_line(format(_RAW, "\x1b<85"))
    expected = (
        f"{_VISIBLE}|{_VISIBLE}|{nested_w}|{nested_f}|{_VISIBLE}|{_VISIBLE}\n{_VISIBLE}\n"
    ).encode()
    _helper_assert_native_pair(probe, root, expected)


def test_log_readers_row_i_asctime_tab_stays_raw(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row i: datefmt TAB prints raw while message shows escaped."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-i",
        r"""
        fmt = '%(asctime)s|%(message)s'
        stderr_handler.setFormatter(logging.Formatter(fmt, datefmt='%Y\t%m'))
        file_handler.setFormatter(logging.Formatter(fmt, datefmt='%Y\t%m'))
        logger.warning(RAW)
        file_handler.flush()
        file_handler.close()
        asctime = logging.Formatter(fmt, datefmt='%Y\t%m').formatTime(kept[0][0], '%Y\t%m')
        pathlib.Path('asctime.txt').write_text(asctime)
        assert pathlib.Path('raw.log').read_bytes() == f'{asctime}|{RAW}\n'.encode()
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    asctime = (root / "asctime.txt").read_text()
    assert "\t" in asctime
    expected = f"{asctime}|{_VISIBLE}\n".encode()
    assert pty_result.stderr == expected, pty_result
    assert pipe_result.stderr == expected, pipe_result


def test_log_readers_row_j_exc_text_stack_info_and_trailing_newline(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row j: cases (1)-(5) for live exc_info, exc_text, stack_info and trailing LF."""
    probe = terminal_probe_driver
    root = _helper_native_project(
        probe,
        "readers-row-j",
        r"""
        import linecache

        logger.handlers[:] = [stderr_handler, recorder]
        stderr_handler.setFormatter(logging.Formatter('%(message)s|%(exc_text)s'))

        filename = 'exc_' + RAW + '.py'
        source = 'raise ValueError(RAW)\n'
        linecache.cache[filename] = (len(source), None, [source], filename)
        try:
            exec(compile(source, filename, 'exec'))
        except ValueError:
            info = sys.exc_info()

        # (1) Live exc_info, no exc_text.
        r1 = logger.makeRecord(logger.name, logging.WARNING, filename, 1, 'case1', (), info)
        logger.handle(r1)

        # (2) Live exc_info with stale exc_text set beforehand.
        r2 = logger.makeRecord(logger.name, logging.WARNING, filename, 1, 'case2', (), info)
        r2.exc_text = 'CACHED' + RAW
        logger.handle(r2)

        # (3) Cached exc_text with no exc_info.
        r3 = logger.makeRecord(logger.name, logging.WARNING, filename, 1, 'case3', (), None)
        r3.exc_text = 'CACHED\n' + RAW
        logger.handle(r3)

        # (4a) Live stack_info=True through logger.warning.
        stderr_handler.setFormatter(logging.Formatter('CASE4A:%(message)s'))
        logger.warning(RAW, stack_info=True)

        # (4b) Opaque stack_info on makeLogRecord.
        stderr_handler.setFormatter(logging.Formatter('CASE4B:%(message)s'))
        r4b = logging.makeLogRecord({
            'name': logger.name, 'levelno': logging.WARNING, 'levelname': 'WARNING',
            'msg': 'opaque', 'args': (), 'stack_info': RAW,
        })
        logger.handle(r4b)

        # (5) Format ending in LF with exc_info adds no second LF before traceback.
        stderr_handler.setFormatter(logging.Formatter('CASE5:%(message)s\n'))
        r5 = logger.makeRecord(logger.name, logging.WARNING, filename, 1, 'case5', (), info)
        logger.handle(r5)
        file_handler.close()
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pty_result.stderr == pipe_result.stderr
    text = pty_result.stderr.decode()
    assert text.startswith("case1|None\nTraceback (most recent call last):\n"), repr(text)
    case2_marker = f"case2|CACHED{_VISIBLE}\n"
    assert case2_marker in text, repr(text)
    tb_block = text[len("case1|None\n") : text.index(case2_marker)]
    assert tb_block.endswith(
        f'  File "exc_{_VISIBLE}.py", line 1, in <module>\n'
        + "    raise ValueError(RAW)\n"
        + f"ValueError: {_VISIBLE}\n"
    ), repr(tb_block)
    assert f"{case2_marker}{tb_block}" in text, repr(text)
    assert f"case3|CACHED\\x0a{_VISIBLE}\nCACHED\\x0a{_VISIBLE}\n" in text, repr(text)
    assert f"CASE4A:{_VISIBLE}\nStack (most recent call last):\n" in text, repr(text)
    assert f"CASE4B:opaque\n{_VISIBLE}\n" in text, repr(text)
    assert text.endswith(f"CASE5:case5\n{tb_block}"), repr(text)
    assert "CASE5:case5\n\n" not in text, repr(text)
    assert not any(c in pty_result.stderr for c in (b"\r", b"\t", b"\x1b")), pty_result
    assert "\u202e".encode() not in pty_result.stderr, pty_result


def test_log_readers_row_k_last_resort_default_native_and_custom(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row k: lastResort with None, native Formatter, and custom Formatter."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "readers-row-k",
        r"""
        import logging

        class CustomFormatter(logging.Formatter):
            def format(self, record):
                return 'C\t' + record.getMessage()

        quiet = logging.getLogger('quiet')
        quiet.propagate = False
        assert not quiet.handlers
        previous = logging.lastResort.formatter
        try:
            logging.lastResort.setFormatter(None)
            quiet.warning(RAW)
            logging.lastResort.setFormatter(logging.Formatter('%(levelname)s\t%(message)s'))
            quiet.warning(RAW)
            logging.lastResort.setFormatter(CustomFormatter())
            quiet.warning(RAW)
        finally:
            logging.lastResort.setFormatter(previous)
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    expected_pty = f"{_VISIBLE}\nWARNING\t{_VISIBLE}\nC\\x09{_VISIBLE}\n".encode()
    expected_pipe = f"{_VISIBLE}\nWARNING\t{_VISIBLE}\nC\t{_RAW}\n".encode()
    assert pty_result.stderr == expected_pty, pty_result
    assert pipe_result.stderr == expected_pipe, pipe_result


def test_log_readers_row_l_formatter_classification_six_custom_cases(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-readers row l: cases (1)-(6) classify as custom; exact logging.Formatter is native."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "readers-row-l",
        r"""
        import logging, sys

        logger = logging.getLogger('classify')
        logger.propagate = False
        logger.setLevel(logging.WARNING)
        handler = logging.StreamHandler(sys.stderr)
        logger.handlers[:] = [handler]

        # (1) Instance-replaced format on logging.Formatter.
        f1 = logging.Formatter('X1\t%(message)s')
        f1.format = lambda record: 'X1\t' + record.getMessage()
        handler.setFormatter(f1)
        logger.warning(RAW)

        # (2) Instance-replaced style.format.
        f2 = logging.Formatter('X2\t%(message)s')
        f2._style.format = lambda record: 'X2\t' + record.getMessage()
        handler.setFormatter(f2)
        logger.warning(RAW)

        # (3) Subclass of PercentStyle.
        class CustomPercentStyle(logging.PercentStyle):
            pass

        f3 = logging.Formatter('X3\t%(message)s')
        f3._style = CustomPercentStyle('X3\t%(message)s')
        handler.setFormatter(f3)
        logger.warning(RAW)

        # (4) Subclass of logging.Formatter with empty body.
        class Sub(logging.Formatter):
            pass

        handler.setFormatter(Sub('X4\t%(message)s'))
        logger.warning(RAW)

        # (5) Replaced logging.StringTemplateStyle._format.
        orig_tpl_format = logging.StringTemplateStyle._format
        try:
            logging.StringTemplateStyle._format = lambda self, record: (
                'X5\t' + record.getMessage()
            )
            handler.setFormatter(logging.Formatter('X5\t$message', style='$'))
            logger.warning(RAW)
        finally:
            logging.StringTemplateStyle._format = orig_tpl_format

        # (6) logging.Formatter.formatTime swapped to another logging function (formatMessage).
        orig_format_time = logging.Formatter.formatTime
        try:
            logging.Formatter.formatTime = logging.Formatter.formatMessage
            handler.setFormatter(logging.Formatter('X6\t%(message)s'))
            logger.warning(RAW)
        finally:
            logging.Formatter.formatTime = orig_format_time

        # Native control: exact logging.Formatter prints TAB raw on both runs.
        handler.setFormatter(logging.Formatter('X\t%(message)s'))
        logger.warning(RAW)
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    expected_pty = (
        "".join(f"X{i}\\x09{_VISIBLE}\n" for i in range(1, 7)) + f"X\t{_VISIBLE}\n"
    ).encode()
    expected_pipe = ("".join(f"X{i}\t{_RAW}\n" for i in range(1, 7)) + f"X\t{_VISIBLE}\n").encode()
    assert pty_result.stderr == expected_pty, pty_result
    assert pipe_result.stderr == expected_pipe, pipe_result


# =============================================================================
# c-log-custom: spec Decision 6, custom formatter and handler subclasses (rows b to i)
# (row a lives in test_cli_diagnostic_lifetime.py)
# =============================================================================


def test_log_custom_row_b_escapes_whole_text_and_keeps_terminator(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row b: custom colour/tab/LF escaped on terminal, raw on pipe; terminator raw."""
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

    pty_result, pipe_result = _helper_run_pair(probe, root)
    escaped_body = r"\x1b[31mhello\x1b[0m\x0a\x09detail\x0a"
    raw_body = "\x1b[31mhello\x1b[0m\n\tdetail\n"
    assert pty_result.stderr == f"{escaped_body}\n{escaped_body}\t<END>\n".encode(), pty_result
    assert pipe_result.stderr == f"{raw_body}\n{raw_body}\t<END>\n".encode(), pipe_result


def test_log_custom_row_c_custom_traceback_readers(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row c: custom formatters reading traceback print escaped on one line on pty."""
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

    pty_result, pipe_result = _helper_run_pair(probe, root)
    raw1 = (root / "raw1.log").read_bytes().decode("utf-8").removesuffix("\n")
    raw2 = (root / "raw2.log").read_bytes().decode("utf-8").removesuffix("\n")
    assert pipe_result.stderr == f"{raw1}\n{raw2}\n".encode(), pipe_result
    expected_pty = f"{display.escape_control(raw1)}\n{display.escape_control(raw2)}\n".encode()
    assert pty_result.stderr == expected_pty, pty_result
    assert pty_result.stderr.count(b"\n") == 2, pty_result


def test_log_custom_row_d_structured_json_matches_on_terminal_and_pipe(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row d: JSON formatter with ensure_ascii=True prints identical lines on pty and pipe."""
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

    pty_result, pipe_result = _helper_run_pair(probe, root)
    expected = (root / "raw.log").read_bytes()
    assert pty_result.stderr == expected, pty_result
    assert pipe_result.stderr == expected, pipe_result


def test_log_custom_row_e_1_stdout_pipe_stderr_pty_same_run(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row e (1): stdout pipe stays raw while stderr pseudo-terminal escapes."""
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

    result = probe.run(root, "--quiet", "list", terminal="stderr")
    assert result.status == 0, result
    assert result.stdout == f"C\t{_RAW}\n".encode(), result
    assert result.stderr == f"C\\x09{_VISIBLE}\n".encode(), result


def test_log_custom_row_e_2_file_proxy_follows_wrapped_stream(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row e (2): Rich FileProxy around sys.__stderr__ escapes on pty, raw on pipe."""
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
    """c-log-custom row e (3) and (6): no isatty / raising isatty (with or without fileno) stays raw."""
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
    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pipe_result.stderr == expected, pipe_result
    assert pty_result.stderr == expected, pty_result


def test_log_custom_row_e_4_stderr_redirected_to_file_stays_raw(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row e (4): stderr redirected to a real file prints custom text raw."""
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
    """c-log-custom row e (5): dynamic stream property re-evaluates sys.stderr at each call."""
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

    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pty_result.stderr == f"D\\x09first:{_VISIBLE}\nD\\x09third:{_VISIBLE}\n".encode(), (
        pty_result
    )
    assert pipe_result.stderr == f"D\tfirst:{_RAW}\nD\tthird:{_RAW}\n".encode(), pipe_result


def test_log_custom_row_f_raw_transports_unchanged(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row f: FileHandler and StreamHandler(StringIO) stay raw on pty and pipe."""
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

    _helper_assert_native_pair(probe, root, b"")


def test_log_custom_row_g_tqdm_style_emit_calling_self_format(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row g: StreamHandler subclass calling self.format and self.stream.write."""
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

    pty_result, pipe_result = _helper_run_pair(probe, root)
    escaped_body = r"\x1b[31mhello\x1b[0m\x0a\x09detail\x0a"
    raw_body = "\x1b[31mhello\x1b[0m\n\tdetail\n"
    assert pty_result.stderr == f"{escaped_body}\n".encode(), pty_result
    assert pipe_result.stderr == f"{raw_body}\n".encode(), pipe_result


def test_log_custom_row_h_handler_own_format_and_super_format(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row h: own format escapes as custom; super().format with exact Formatter stays native."""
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

        logger = logging.getLogger('custom')
        logger.propagate = False
        h1 = OwnFormatHandler(sys.stderr)
        h2 = SuperFormatHandler(sys.stderr)
        h2.setFormatter(logging.Formatter('X\t%(message)s'))
        logger.handlers[:] = [h1, h2]
        logger.warning(RAW)
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
    assert pty_result.stderr == f"H\\x09{_VISIBLE}\nX\t{_VISIBLE}\n".encode(), pty_result
    assert pipe_result.stderr == f"H\t{_RAW}\nX\t{_VISIBLE}\n".encode(), pipe_result


def test_log_custom_row_i_emit_subclass_collector_cases_1_to_11(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row i: StreamHandler subclasses with own emit, cases (1) to (11)."""
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-row-i",
        r"""
        import logging, sys

        def _snapshot(handler):
            return (
                handler.stream,
                type(handler),
                [(key, id(value)) for key, value in sorted(vars(handler).items())],
            )

        def _log_checked(handler, record, *, expect_error=False):
            before = _snapshot(handler)
            logger = logging.getLogger('custom-i')
            logger.propagate = False
            logger.handlers[:] = [handler]
            if expect_error:
                try:
                    logger.handle(record)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('expected RuntimeError from emit')
            else:
                logger.handle(record)
            after = _snapshot(handler)
            assert after == before, (after, before)

        F = logging.Formatter('F\t%(message)s')

        # (1) Stream as instance attribute; single write.
        class Case1(logging.StreamHandler):
            def emit(self, record):
                self.stream.write('OWN\t' + record.getMessage() + '\n')
                self.flush()

        h1 = Case1(sys.stderr)
        _log_checked(h1, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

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
        _log_checked(h2, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

        # (3) self.format(record) + '\t<END>\n' with URL credential field.
        class Case3(logging.StreamHandler):
            def emit(self, record):
                self.stream.write(self.format(record) + '\t<END>\n')
                self.flush()

        h3 = Case3(sys.stderr)
        h3.setFormatter(logging.Formatter('F\t%(message)s|%(url)s'))
        r3 = logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None)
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
        _log_checked(h4, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

        # (5) Formatted text split across two writes.
        class Case5(logging.StreamHandler):
            def emit(self, record):
                text = self.format(record)
                self.stream.write(text[:2])
                self.stream.write(text[2:] + '\n')
                self.flush()

        h5 = Case5(sys.stderr)
        h5.setFormatter(F)
        _log_checked(h5, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

        # (6) Two writes with internal line feed.
        class Case6(logging.StreamHandler):
            def emit(self, record):
                self.stream.write('HEAD\n')
                self.stream.write('TAIL\n')
                self.flush()

        h6 = Case6(sys.stderr)
        _log_checked(h6, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

        # (7) Outside value equal to F's text alongside self.format(record).
        class Case7(logging.StreamHandler):
            def emit(self, record):
                outside = 'F\t' + record.getMessage()
                formatted = self.format(record)
                self.stream.write(outside + '|' + formatted + '\n')
                self.flush()

        h7 = Case7(sys.stderr)
        h7.setFormatter(F)
        _log_checked(h7, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

        # (8) writelines.
        class Case8(logging.StreamHandler):
            def emit(self, record):
                self.stream.writelines(['RAW\t', 'VALUE\n'])
                self.flush()

        h8 = Case8(sys.stderr)
        _log_checked(h8, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None))

        # (9) super().emit(record) with row b's second handler formatter and terminator.
        class StyledFormatter(logging.Formatter):
            def format(self, record):
                return '\x1b[31m' + record.getMessage() + '\x1b[0m\n\tdetail\n'

        class Case9(logging.StreamHandler):
            def emit(self, record):
                super().emit(record)

        h9 = Case9(sys.stderr)
        h9.terminator = '\t<END>\n'
        h9.setFormatter(StyledFormatter())
        _log_checked(h9, logging.LogRecord('c', logging.WARNING, 'f.py', 1, 'hello', (), None))

        # (10) Partial write followed by RuntimeError.
        class Case10(logging.StreamHandler):
            def emit(self, record):
                self.stream.write('PART\t')
                raise RuntimeError('emit failed')

        h10 = Case10(sys.stderr)
        _log_checked(
            h10, logging.LogRecord('c', logging.WARNING, 'f.py', 1, RAW, (), None),
            expect_error=True,
        )
        """,
    )

    pty_result, pipe_result = _helper_run_pair(probe, root)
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


# =============================================================================
# Unit test for plan D11 step 4 table row: nested FileProxy around a terminal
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
    """Plan D11 step 4: FileProxy around a FileProxy around a terminal (or non-terminal)."""
    inner: Any = _StubStream(inner_tty)
    console = rich.console.Console(file=inner)
    first_proxy: Any = rich.file_proxy.FileProxy(console, inner)
    outer_proxy = rich.file_proxy.FileProxy(console, first_proxy)

    assert _terminal_values.is_terminal(outer_proxy) is expected
