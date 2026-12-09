from __future__ import annotations

import json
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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    result = probe.run(root, "--quiet", "list", terminal=True, stdout_pipe=True)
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
    probe_helpers._helper_assert_matching_pair(probe, root, expected)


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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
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

    probe_helpers._helper_assert_matching_pair(probe, root, b"")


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

    pty_result, pipe_result = probe_helpers.run_pty_and_pipe(probe, root)
    escaped_body = r"\x1b[31mhello\x1b[0m\x0a\x09detail\x0a"
    raw_body = "\x1b[31mhello\x1b[0m\n\tdetail\n"
    assert pty_result.stderr == f"{escaped_body}\n".encode(), pty_result
    assert pipe_result.stderr == f"{raw_body}\n".encode(), pipe_result


def test_log_custom_row_h_handler_own_format_and_super_format(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """c-log-custom row h: unchanged base format stays native; own and appended text are custom."""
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
