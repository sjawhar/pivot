from __future__ import annotations

import json
import pathlib
import textwrap

from pivot import display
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
    probe_helpers._helper_assert_matching_pair(probe, root, expected)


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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    probe_helpers._helper_assert_matching_pair(probe, root, f"WARNING:{_VISIBLE}\n".encode())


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

    probe_helpers._helper_assert_matching_pair(probe, root, f"{_VISIBLE}>20\n".encode())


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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

        composed_record = logging.LogRecord(
            'root', logging.WARNING, 'f.py', 1, 'unused', (), None
        )
        composed_calls = []

        def _composed_get_message():
            composed_calls.append(1)
            return display.compose('header\n{value}', value=RAW)

        composed_record.getMessage = _composed_get_message
        root_logger.handle(composed_record)
        assert len(composed_calls) == 1, composed_calls

        filename = 'source_' + RAW + '.py'
        source = 'raise ValueError(RAW)  # line a b c\td\x1b[31mRED\u202e\n'
        linecache.cache[filename] = (len(source), None, [source], filename)
        try:
            exec(compile(source, filename, 'exec'))
        except ValueError:
            root_logger.warning('boom', exc_info=True)
        """,
    )

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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
        f"header\\x0a{_VISIBLE}\n"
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

        class ComposedRecord(logging.LogRecord):
            def getMessage(self):
                calls.append(self)
                return display.compose('header\n{value}', value=RAW)

        logging.setLogRecordFactory(ComposedRecord)
        try:
            calls.clear()
            stderr_handler.setFormatter(logging.Formatter('%(message)s'))
            logger.warning('unused')
            assert len(calls) == 1, calls
        finally:
            logging.setLogRecordFactory(previous_factory)
        file_handler.close()
        """,
    )

    expected = (
        f"WARNING\n{_VISIBLE}|a\\x0ab\\x0dc\\x09|{display.safe_line(repr(_RAW))}\n"
        f"ab\\x0acd\\x0a\nheader\\x0a{_VISIBLE}\n"
    ).encode()
    probe_helpers._helper_assert_matching_pair(probe, root, expected)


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
    probe_helpers._helper_assert_matching_pair(probe, root, expected)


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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    expected_pty = (
        "".join(f"X{i}\\x09{_VISIBLE}\n" for i in range(1, 7)) + f"X\t{_VISIBLE}\n"
    ).encode()
    expected_pipe = ("".join(f"X{i}\t{_RAW}\n" for i in range(1, 7)) + f"X\t{_VISIBLE}\n").encode()
    assert pty_result.stderr == expected_pty, pty_result
    assert pipe_result.stderr == expected_pipe, pipe_result
