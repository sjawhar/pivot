from __future__ import annotations

import json
import textwrap
from typing import TYPE_CHECKING

import pytest

from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

if TYPE_CHECKING:
    import pathlib


def _helper_invoke(
    probe: terminal_probe.Probe, root: pathlib.Path, mode: str, click_path: str
) -> tuple[terminal_probe.Capture, bytes]:
    env = {"PYTHONPATH": click_path} if click_path else None
    if mode == "ordinary":
        return probe.run(root, "--quiet", "list", extra_env=env), b""
    return (
        terminal_probe.completion_capture(probe, root, mode, ("checkout",), "p/", env),
        terminal_probe.protocol_bytes(mode, ("p/produce",)),
    )


def _helper_invoke_on_terminal(
    probe: terminal_probe.Probe, root: pathlib.Path, mode: str, click_path: str
) -> tuple[terminal_probe.Capture, bytes]:
    env = {"PYTHONPATH": click_path} if click_path else None
    if mode == "ordinary":
        return probe.run(root, "--quiet", "list", extra_env=env, terminal=True), b""
    return (
        terminal_probe.completion_capture(
            probe, root, mode, ("checkout",), "p/", env, terminal=True
        ),
        terminal_probe.protocol_bytes(mode, ("p/produce",)),
    )


def test_ordinary_root_composed_log_keeps_layout_once(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "composed-root",
        r"""
        import logging
        from pivot import display
        message = display.compose("Refused:\n  {path}\nTip: keep the layout", path=RAW)
        logging.getLogger().warning(message)
        """,
    )

    result = probe.run(root, "--quiet", "list")

    assert result == terminal_probe.Capture(
        0, b"", ("Refused:\n  " + cases.VISIBLE_FRAGMENT + "\nTip: keep the layout\n").encode()
    ), result


@pytest.mark.parametrize("propagate", (False, True), ids=("independent", "propagating"))
def test_ordinary_terminal_handler_preserves_its_logger_layout(
    terminal_probe_driver: terminal_probe.Probe, propagate: bool
) -> None:
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "external-layout",
        "import logging, sys\n"
        + "external = logging.getLogger('ext')\n"
        + f"external.propagate = {propagate!r}\n"
        + "handler = logging.StreamHandler(sys.stderr)\n"
        + "handler.setFormatter(logging.Formatter('%(levelname)s:%(name)s:%(message)s'))\n"
        + "external.addHandler(handler)\nexternal.warning(RAW)\n",
    )
    root_line = (cases.VISIBLE_FRAGMENT + "\n") * int(propagate)

    result = probe.run(root, "--quiet", "list")

    assert result == terminal_probe.Capture(
        0, b"", ("WARNING:ext:" + cases.VISIBLE_FRAGMENT + "\n" + root_line).encode()
    ), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_file_handler_redirected_to_stderr_uses_terminal_stream_identity(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "redirected-file-handler",
        r"""
        import logging, pathlib, sys
        logger = logging.getLogger('redirected-file')
        logger.propagate = False
        handler = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        handler.setFormatter(logging.Formatter('file:%(levelname)s:%(message)s'))
        logger.addHandler(handler)
        original_stream = handler.stream
        try:
            logger.warning('before=%s', RAW)
            previous_stream = handler.setStream(sys.stderr)
            assert previous_stream is original_stream
            logger.warning('redirected=%s', RAW)
        finally:
            handler.setStream(original_stream)
            logger.removeHandler(handler)
            handler.close()
        assert original_stream.closed
        assert not sys.stderr.closed
        assert pathlib.Path('raw.log').read_bytes() == (
            'file:WARNING:before=' + RAW + '\n'
        ).encode()
        """,
    )

    result, stdout = _helper_invoke(probe, root, mode, path)

    assert result == terminal_probe.Capture(
        0, stdout, ("file:WARNING:redirected=" + cases.VISIBLE_FRAGMENT + "\n").encode()
    ), result


def test_ordinary_nonpropagating_handlerless_logger_uses_safe_last_resort(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "ordinary-last-resort",
        """
        import logging
        external = logging.getLogger('handlerless')
        external.propagate = False
        assert not external.handlers
        external.warning(RAW)
        """,
    )

    result = probe.run(root, "--quiet", "list")

    assert result == terminal_probe.Capture(0, b"", (cases.VISIBLE_FRAGMENT + "\n").encode()), (
        result
    )


def test_terminal_handler_and_formatter_subclasses_receive_originals_after_filters(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "custom-formatters",
        r"""
        import logging, sys
        original = logging.getLogger('ext').makeRecord(
            'ext', logging.WARNING, RAW, 17, 'accepted=%s', (RAW,), None, extra={'path': RAW}
        )
        before = original.__dict__.copy()
        seen = []

        class Unprintable:
            def __str__(self):
                raise AssertionError('a rejected record was formatted')

        dropped = logging.LogRecord('ext', logging.WARNING, RAW, 17, '%s', (Unprintable(),), None)

        class Accept(logging.Filter):
            def filter(self, record):
                if record is dropped:
                    seen.append('drop')
                    return False
                assert record is original
                assert record.__dict__ == before
                seen.append('filter')
                return True

        class Handler(logging.StreamHandler):
            def format(self, record):
                assert record.lineno == 17 and isinstance(record.lineno, int)
                seen.append('handler')
                return 'handler<' + super().format(record) + '>'

        class Formatter(logging.Formatter):
            def format(self, record):
                seen.append('formatter')
                return 'formatter<' + super().format(record) + '>'

        first = Handler(sys.stderr)
        first.setFormatter(logging.Formatter('%(levelname)s:%(path)s:%(lineno)d:%(message)s'))
        second = logging.StreamHandler(sys.stderr)
        second.setFormatter(Formatter('%(name)s:%(path)s:%(lineno)d:%(message)s'))
        for handler in (first, second):
            handler.setLevel(logging.WARNING)
            handler.addFilter(Accept())
        logger = logging.getLogger('ext')
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        logger.handlers[:] = [first, second]
        logger.handle(original)
        assert seen == ['filter', 'handler', 'filter', 'formatter'], seen
        logger.debug('%s', Unprintable())
        logger.handle(dropped)
        assert seen == ['filter', 'handler', 'filter', 'formatter', 'drop', 'drop'], seen
        """,
    )

    result = probe.run(root, "--quiet", "list")

    visible = cases.VISIBLE_FRAGMENT
    expected = (
        f"handler<WARNING:{visible}:17:accepted={visible}>\n"
        f"formatter<ext:{cases.FRAGMENT}:17:accepted={cases.FRAGMENT}>\n"
    )
    assert result == terminal_probe.Capture(0, b"", expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_tracebacks_leave_file_queue_socket_and_memory_raw(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "traceback-transports",
        r"""
        import io, linecache, logging, logging.handlers, pathlib, pickle, queue, sys
        logger = logging.getLogger('transport')
        logger.propagate = False
        logger.setLevel(logging.WARNING)
        queued, sent, originals = queue.Queue(), [], []
        stored = io.StringIO()
        filename = 'source' + RAW + '.py'
        source = "raise ValueError(RAW)  # source\t\x1b\u202e\n"
        linecache.cache[filename] = (len(source), None, [source], filename)
        try:
            exec(compile(source, filename, 'exec'))
        except ValueError:
            info = sys.exc_info()
        else:
            raise AssertionError('traceback fixture did not raise')
        original = logging.LogRecord('transport', logging.ERROR, filename, 17,
                                     'failed=%s', (RAW,), info)
        original.path = RAW
        before = original.__dict__.copy()

        class Unsent(logging.handlers.SocketHandler):
            def send(self, data):
                sent.append(data)

        class Unchanged(logging.Handler):
            def emit(self, record):
                assert record is original
                assert record.__dict__ == before, record.__dict__
                assert record.exc_info is info
                originals.append(record)

        terminal = logging.StreamHandler(sys.stderr)
        terminal.setFormatter(logging.Formatter('%(path)s:%(lineno)d:%(message)s'))
        file_handler = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        file_handler.setFormatter(logging.Formatter('file:%(path)s:%(lineno)d:%(message)s'))
        queue_handler = logging.handlers.QueueHandler(queued)
        queue_handler.setFormatter(logging.Formatter('queue:%(message)s'))
        memory_handler = logging.StreamHandler(stored)
        memory_handler.setFormatter(logging.Formatter('memory:%(message)s'))
        socket_handler = Unsent('127.0.0.1', 9)
        logger.handlers[:] = [terminal, Unchanged(), file_handler, socket_handler,
                              queue_handler, memory_handler]
        logger.handle(original)
        file_handler.flush()
        assert originals == [original]
        assert (original.msg, original.args, original.path) == ('failed=%s', (RAW,), RAW)
        assert original.exc_info is info and original.exc_info[1].args == (RAW,)
        trace = original.exc_text
        assert trace.startswith('Traceback (most recent call last):\n'), trace
        assert filename in trace and source.strip() in trace, trace
        assert trace.endswith('\nValueError: ' + RAW), trace
        assert pathlib.Path('raw.log').read_bytes() == (
            'file:' + RAW + ':17:failed=' + RAW + '\n' + trace + '\n'
        ).encode()
        assert stored.getvalue() == 'memory:failed=' + RAW + '\n' + trace + '\n'
        item = queued.get_nowait()
        assert queued.empty()
        assert item.msg == item.message == 'queue:failed=' + RAW + '\n' + trace
        assert (item.args, item.exc_info, item.exc_text) == (None, None, None)
        assert item.path == RAW and item.lineno == 17
        (payload,) = sent
        received = logging.makeLogRecord(pickle.loads(payload[4:]))
        assert received.msg == 'failed=' + RAW and received.args is None
        assert (received.exc_info, received.exc_text) == (None, trace)
        assert received.path == RAW and received.pathname == filename and received.lineno == 17
        file_handler.close()
        """,
    )
    result, stdout = _helper_invoke(probe, root, mode, path)

    assert result.status == 0, result
    assert result.stdout == stdout, result
    assert result.stderr.startswith(
        (cases.VISIBLE_FRAGMENT + ":17:failed=" + cases.VISIBLE_FRAGMENT + "\nTraceback ").encode()
    ), result
    assert ("source" + cases.VISIBLE_FRAGMENT + ".py").encode() in result.stderr, result
    assert b"# source\\x09\\x1b\\u202e" in result.stderr, result
    assert result.stderr.endswith(("ValueError: " + cases.VISIBLE_FRAGMENT + "\n").encode()), result
    assert b"\nb\r" not in result.stderr, result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
@pytest.mark.parametrize("after_main", (False, True), ids=("during-main", "after-main"))
def test_native_stack_info_keeps_layout_caller_and_raw_transports(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
    after_main: bool,
) -> None:
    """In the after-main case a non-daemon thread logs after main-thread shutdown; the child
    process stays alive until that thread finishes."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "native-stack-transports",
        f"AFTER_MAIN = {after_main!r}\n"
        + textwrap.dedent(
            r"""
            import io, json, linecache, logging, logging.handlers, pathlib, pickle
            import queue, sys, threading, traceback, types

            logger = logging.getLogger('native-stack')
            logger.setLevel(logging.WARNING)
            logger.propagate = False
            queued, sent, originals, rendered_stacks, snapshots = queue.Queue(), [], [], [], []
            stored = io.StringIO()
            filename, function = 'source' + RAW + '.py', 'emit' + RAW

            class Remember(logging.Filter):
                def filter(self, record):
                    originals.append(record)
                    snapshots.append(record.__dict__.copy())
                    return True

            class Terminal(logging.StreamHandler):
                def format(self, record):
                    rendered = super().format(record)
                    rendered_stacks.append(rendered.split('\n', 1)[1])
                    return rendered

            class Unsent(logging.handlers.SocketHandler):
                def send(self, data):
                    sent.append(data)

            class Unchanged(logging.Handler):
                def emit(self, record):
                    assert record is originals[-1]
                    assert record.__dict__ == snapshots[-1], record.__dict__

            terminal = Terminal(sys.stderr)
            terminal.setFormatter(logging.Formatter(
                '%(levelname)s:%(pathname)s:%(lineno)d:%(funcName)s:%(message)s'
            ))
            written = logging.FileHandler('raw-stack.log', mode='w', encoding='utf-8')
            written.setFormatter(logging.Formatter('file:%(message)s'))
            queue_handler = logging.handlers.QueueHandler(queued)
            queue_handler.setFormatter(logging.Formatter('queue:%(message)s'))
            memory = logging.StreamHandler(stored)
            memory.setFormatter(logging.Formatter('memory:%(message)s'))
            logger.addFilter(Remember())
            logger.handlers[:] = [
                terminal, Unchanged(), written, Unsent('127.0.0.1', 9), queue_handler, memory
            ]

            def _helper_check(expected_frames):
                (original,), (shown,), (before,) = originals, rendered_stacks, snapshots
                expected = 'Stack (most recent call last):\n' + ''.join(
                    expected_frames
                ).removesuffix('\n')
                assert original.stack_info.encode() == expected.encode()
                assert (original.pathname, original.lineno, original.funcName) == (
                    filename, 3, function
                ), original.__dict__
                assert (original.msg, original.args) == ('native=%s', (RAW,))
                assert original.__dict__ == before | {'message': 'native=' + RAW}
                assert '\n' in expected and RAW in expected
                lines = shown.split('\n')
                assert lines[0] == 'Stack (most recent call last):', lines
                assert lines[-2] == (
                    '  File "source' + VISIBLE + '.py", line 3, in emit' + VISIBLE
                ), lines
                assert lines[-1].startswith('    expected_frames = traceback.format_stack(); ')
                assert lines[-1].endswith('# source\\x09\\x1b\\u202e'), lines
                assert len(lines) == 3 + sum(
                    part.count('\n') for part in expected_frames[:-1]
                ), lines
                assert not any(control in shown for control in '\r\t\x1b\u202e')
                written.flush()
                assert pathlib.Path('raw-stack.log').read_bytes() == (
                    'file:native=' + RAW + '\n' + expected + '\n'
                ).encode()
                assert stored.getvalue().encode() == (
                    'memory:native=' + RAW + '\n' + expected + '\n'
                ).encode()
                item = queued.get_nowait()
                assert queued.empty()
                assert item.msg == item.message == 'queue:native=' + RAW + '\n' + expected
                assert (item.args, item.exc_info, item.exc_text, item.stack_info) == (
                    None, None, None, None
                )
                (payload,) = sent
                received = logging.makeLogRecord(pickle.loads(payload[4:]))
                assert received.msg == 'native=' + RAW and received.args is None
                assert received.stack_info.encode() == expected.encode()
                assert (received.pathname, received.lineno, received.funcName) == (
                    filename, 3, function
                )
                assert received.__dict__.keys() == original.__dict__.keys() - {'message'}
                pathlib.Path('shown-stack.json').write_text(json.dumps(shown))
                written.close()

            source = (
                "def emit():\n"
                "    if AFTER_MAIN: threading.main_thread().join()\n"
                "    expected_frames = traceback.format_stack(); "
                "logger.warning('native=%s', RAW, stack_info=True)  # source\t\x1b\u202e\n"
                "    _helper_check(expected_frames)\n"
            )
            linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
            namespace = dict(globals())
            exec(compile(source, filename, 'exec'), namespace)
            emit = types.FunctionType(
                namespace['emit'].__code__.replace(co_name=function, co_qualname=function), namespace
            )
            if AFTER_MAIN:
                threading.Thread(target=emit, daemon=False).start()
            else:
                emit()
            """
        ),
    )

    result, stdout = _helper_invoke(probe, root, mode, path)

    assert result.status == 0, result
    assert result.stdout == stdout, result
    shown = json.loads((root / "shown-stack.json").read_text())
    prefix = (
        "WARNING:source"
        + cases.VISIBLE_FRAGMENT
        + ".py:3:emit"
        + cases.VISIBLE_FRAGMENT
        + ":native="
        + cases.VISIBLE_FRAGMENT
        + "\n"
    )
    assert result.stderr == (prefix + shown + "\n").encode(), result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result


@pytest.mark.parametrize("stacklevel", (1, 2, 3), ids=("caller", "one-wrapper", "two-wrappers"))
def test_native_stack_info_preserves_stacklevel_across_two_wrappers(
    terminal_probe_driver: terminal_probe.Probe, stacklevel: int
) -> None:
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "native-stacklevel",
        f"STACKLEVEL = {stacklevel}\n"
        + textwrap.dedent(
            r"""
            import linecache, logging, sys, traceback
            logger = logging.getLogger('stacklevel')
            logger.propagate = False
            originals, references = [], []
            filename = 'wrapper' + RAW + '.py'

            class Recorded(logging.Handler):
                def emit(self, record):
                    originals.append(record)

            terminal = logging.StreamHandler(sys.stderr)
            terminal.setFormatter(logging.Formatter('%(funcName)s:%(lineno)d:%(message)s'))
            logger.handlers[:] = [terminal, Recorded()]
            source = (
                "def inner():\n"
                "    frame = sys._getframe(STACKLEVEL - 1)\n"
                "    references.append((frame.f_code.co_name, frame.f_lineno, "
                "traceback.format_stack(frame))); "
                "logger.warning('selected', stack_info=True, stacklevel=STACKLEVEL)\n"
                "def outer():\n"
                "    inner()\n"
                "def top():\n"
                "    outer()\n"
            )
            linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
            namespace = dict(globals())
            exec(compile(source, filename, 'exec'), namespace)
            namespace['top']()
            (record,), ((function, lineno, frames),) = originals, references
            assert (function, lineno) == {
                1: ('inner', 3), 2: ('outer', 5), 3: ('top', 7)
            }[STACKLEVEL], (function, lineno)
            assert (record.pathname, record.lineno, record.funcName) == (
                filename, lineno, function
            ), record.__dict__
            assert record.stack_info.encode() == (
                'Stack (most recent call last):\n' + ''.join(frames).removesuffix('\n')
            ).encode()
            assert record.__dict__.keys() == logging.LogRecord(
                'stacklevel', logging.WARNING, filename, lineno, 'selected', (), None,
                function, record.stack_info
            ).__dict__.keys()
            """
        ),
    )

    result = probe.run(root, "--quiet", "list")

    function, lineno = {1: ("inner", 3), 2: ("outer", 5), 3: ("top", 7)}[stacklevel]
    assert result.status == 0 and result.stdout == b"", result
    assert result.stderr.startswith(
        f"{function}:{lineno}:selected\nStack (most recent call last):\n".encode()
    ), result
    assert (
        '  File "wrapper' + cases.VISIBLE_FRAGMENT + f'.py", line {lineno}, in {function}\n'
    ).encode() in result.stderr, result


def test_custom_logger_opaque_stack_and_cached_exception_text_stay_outside_text(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    probe = terminal_probe_driver
    root = probe_helpers.pipeline_project(
        probe,
        "opaque-stack",
        r"""
        import io, logging, sys
        opaque = 'Stack (most recent call last):\n  File "' + RAW + '", line 7, in fake\n    ' + RAW
        calls, records = [], []
        stored = io.StringIO()

        class CustomLogger(logging.Logger):
            def findCaller(self, stack_info=False, stacklevel=1):
                calls.append((stack_info, stacklevel))
                return RAW, 7, RAW, opaque if stack_info else None

        class Recorded(logging.Handler):
            def emit(self, record):
                records.append(record)

        logger = CustomLogger('custom', logging.WARNING)
        logger.propagate = False
        terminal = logging.StreamHandler(sys.stderr)
        terminal.setFormatter(logging.Formatter('%(funcName)s:%(lineno)d:%(message)s'))
        memory = logging.StreamHandler(stored)
        logger.handlers[:] = [terminal, Recorded(), memory]
        logger.warning('opaque', stack_info=True, stacklevel=3)
        assert calls == [(True, 3)], calls
        (record,) = records
        assert (record.pathname, record.lineno, record.funcName, record.stack_info) == (
            RAW, 7, RAW, opaque
        )
        assert stored.getvalue() == 'opaque\n' + opaque + '\n'
        cached = logging.LogRecord('custom', logging.WARNING, RAW, 7, 'cached', (), None, RAW)
        cached.exc_text = 'Traceback (most recent call last):\n' + RAW
        before = cached.__dict__.copy()
        logger.handle(cached)
        assert cached.__dict__ == before | {'message': 'cached'}
        assert stored.getvalue() == (
            'opaque\n' + opaque + '\ncached\nTraceback (most recent call last):\n' + RAW + '\n'
        )
        """,
    )

    result = probe.run(root, "--quiet", "list")

    visible = cases.VISIBLE_FRAGMENT
    expected = (
        f'{visible}:7:opaque\nStack (most recent call last):\\x0a  File "{visible}", '
        f"line 7, in fake\\x0a    {visible}\n"
        f"{visible}:7:cached\nTraceback (most recent call last):\\x0a{visible}\n"
    )
    assert result == terminal_probe.Capture(0, b"", expected.encode()), result


@pytest.mark.parametrize("before_import", (False, True), ids=("after-import", "before-import"))
def test_custom_base_caller_keeps_its_behavior_and_embedded_lifetime(
    terminal_probe_driver: terminal_probe.Probe, before_import: bool
) -> None:
    probe = terminal_probe_driver
    root = probe.project("custom-base-caller")
    script = root / "custom-caller.py"
    script.write_text(
        "import functools, io, logging, logging.handlers, sys, warnings\n"
        + "import click, click.testing\n"
        + probe_helpers.FIELD_SOURCE
        + f"BEFORE_IMPORT = {before_import!r}\n"
        + textwrap.dedent(
            r"""
            opaque = 'Stack (most recent call last):\n' + RAW
            calls, records = [], []

            def _helper_caller(self, stack_info=False, stacklevel=1):
                calls.append((stack_info, stacklevel))
                return RAW, 17, RAW, opaque if stack_info else None

            if BEFORE_IMPORT:
                logging.Logger.findCaller = _helper_caller
            from pivot import cli
            if not BEFORE_IMPORT:
                logging.Logger.findCaller = _helper_caller
            """
        )
        + terminal_probe.PROBE_GROUP
        + textwrap.dedent(
            r"""
            stored = io.StringIO()
            logger = logging.getLogger('custom-base')
            logger.setLevel(logging.WARNING)
            logger.propagate = False

            class Recorded(logging.Handler):
                def emit(self, record):
                    records.append(record)
                    assert (record.pathname, record.lineno, record.funcName) == (RAW, 17, RAW)
                    assert record.stack_info == opaque

            terminal = cli._StderrHandler()
            terminal.setFormatter(logging.Formatter('%(funcName)s:%(lineno)d:%(message)s'))
            logger.handlers[:] = [terminal, Recorded(), logging.StreamHandler(stored)]

            def _helper_state():
                return (
                    logging.Logger.findCaller, logging.Handler.handle, logging.Handler.format,
                    logging.StreamHandler.emit, logging.Handler.handleError, warnings.formatwarning,
                    logging.Logger.callHandlers, logging.handlers.QueueListener.handle,
                    logging.handlers.MemoryHandler.flush,
                    id(logger.handlers), tuple(logger.handlers), logger.level
                )

            def _helper_log():
                assert logging.Logger.findCaller is _helper_caller
                logger.warning('custom', stack_info=True, stacklevel=3)

            nested = ProbeGroup(name='nested')
            nested.add_command(click.Command('log', callback=_helper_log))

            def _helper_command(outcome):
                _helper_log()
                before = _helper_state()
                nested.main(args=['log'], prog_name='nested', standalone_mode=False)
                assert _helper_state() == before
                if outcome == 'nonzero':
                    raise click.exceptions.Exit(7)
                if outcome == 'exception':
                    raise RuntimeError('custom caller failure')

            group = ProbeGroup(name='embedded')
            for outcome in ('success', 'nonzero', 'exception'):
                group.add_command(click.Command(
                    outcome, callback=functools.partial(_helper_command, outcome)
                ))
            before = _helper_state()
            expected = (
                VISIBLE + ':17:custom\nStack (most recent call last):\\x0a' + VISIBLE + '\n'
            ) * 2
            for outcome, status in (('success', 0), ('nonzero', 7), ('exception', 1)):
                result = click.testing.CliRunner().invoke(group, [outcome])
                assert result.exit_code == status, result
                assert result.stdout == '' and result.stderr == expected, result
                assert _helper_state() == before
            assert calls == [(True, 3)] * 6
            assert len(records) == 6
            assert stored.getvalue() == ('custom\n' + opaque + '\n') * 6
            print('custom caller preserved')
            """
        )
    )

    result = probe.run(root, str(script), executable=probe.python)

    assert result == terminal_probe.Capture(0, b"custom caller preserved\n", b""), result


@pytest.mark.parametrize(
    ("mode", "root_prefix"),
    (
        ("ordinary", ""),
        ("bash", "WARNING:root:"),
        ("zsh", "WARNING:root:"),
        ("fish", "WARNING:root:"),
    ),
)
def test_console_diagnostics_remain_protected_after_main_thread_exits(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
    root_prefix: str,
) -> None:
    """A non-daemon thread logs and warns after main-thread shutdown; the child process stays
    alive until that thread finishes."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "late-diagnostics",
        r"""
        import logging, sys, threading, warnings
        external = logging.getLogger('ext')
        external.propagate = False
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter('%(levelname)s:%(name)s:%(message)s'))
        external.addHandler(handler)
        fallback = logging.getLogger('handlerless')
        fallback.propagate = False
        assert not fallback.handlers

        def _helper_after_main():
            # join() returns once the main thread has shut down; this non-daemon thread keeps
            # the child process alive until it finishes.
            threading.main_thread().join()
            assert not threading.main_thread().is_alive()
            logging.warning('root=%s', RAW)
            external.warning('external=%s', RAW)
            fallback.warning('fallback=%s', RAW)
            warnings.warn_explicit(RAW, UserWarning, 'source' + RAW + '.py', 7)

        threading.Thread(target=_helper_after_main, daemon=False).start()
        """,
    )
    result, stdout = _helper_invoke(probe, root, mode, path)

    visible = cases.VISIBLE_FRAGMENT
    expected = (
        f"{root_prefix}root={visible}\n"
        f"WARNING:ext:external={visible}\n"
        f"fallback={visible}\n"
        f"source{visible}.py:7: UserWarning: {visible}\n"
    ).encode()
    assert result == terminal_probe.Capture(0, stdout, expected), result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert b"\nb\r" not in result.stderr, result
    assert "\u202e".encode() not in result.stderr, result


def test_embedded_ordinary_commands_restore_diagnostic_hooks_and_handler_state(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(probe, "embedded-state", "")
    script = root / "embedded-state.py"
    script.write_text(
        "import functools, logging, logging.handlers, os, pathlib, sys, warnings\n"
        + "import unittest.mock\nimport click, click.testing\nfrom pivot import cli\n"
        + terminal_probe.PROBE_GROUP
        + probe_helpers.FIELD_SOURCE
        + textwrap.dedent(
            r"""
            root = logging.getLogger()
            library = logging.getLogger('embedded')
            watchfiles = logging.getLogger('watchfiles')
            closed = []

            class Drop(logging.Filter):
                def filter(self, record):
                    return record.msg != 'handler-filtered'

            class Held(logging.FileHandler):
                def close(self):
                    closed.append(self)
                    super().close()

            held = Held('embedder.log', mode='w', encoding='utf-8')
            terminal = cli._StderrHandler()
            terminal.setFormatter(logging.Formatter('terminal:%(message)s'))
            terminal.setLevel(logging.WARNING)
            terminal.addFilter(Drop())
            root.handlers[:] = [held, terminal]
            root.setLevel(logging.ERROR)
            library.setLevel(logging.DEBUG)
            library.propagate = True
            library.addFilter(logging.Filter())
            watchfiles.setLevel(logging.ERROR)
            warnings.simplefilter('always')
            previous_handle = logging.Handler.handle
            previous_warning = warnings.formatwarning

            def _helper_host_handle(self, record):
                return previous_handle(self, record)

            def _helper_host_warning(*args, **kwargs):
                return previous_warning(*args, **kwargs)

            logging.Handler.handle = _helper_host_handle
            warnings.formatwarning = _helper_host_warning

            def _helper_state():
                loggers = (root, library, watchfiles)
                handlers = [held, terminal, logging.lastResort]
                return (
                    logging.Handler.handle, logging.Handler.format, logging.StreamHandler.emit,
                    logging.Logger.findCaller, logging.Handler.handleError,
                    logging.Logger.callHandlers, logging.handlers.QueueListener.handle,
                    logging.handlers.MemoryHandler.flush,
                    warnings.formatwarning, warnings.showwarning, tuple(warnings.filters),
                    logging.root.manager.disable, logging.lastResort,
                    tuple((logger, logger.level, logger.disabled, logger.propagate,
                           id(logger.handlers), tuple(logger.handlers),
                           id(logger.filters), tuple(logger.filters)) for logger in loggers),
                    tuple((handler, handler.level, handler.formatter,
                           id(handler.filters), tuple(handler.filters)) for handler in handlers),
                )

            def _helper_command(outcome):
                library.debug('hidden-debug')
                library.warning('handler-filtered')
                library.warning('accepted=%s', RAW, stack_info=True)
                warnings.warn_explicit(RAW, UserWarning, 'source.py', 7)
                before = _helper_state()
                cli.cli.main(args=['--quiet', 'list'], prog_name='pivot', standalone_mode=False)
                assert _helper_state() == before, 'nested ordinary invocation leaked state'
                with unittest.mock.patch.dict(os.environ, {'_PIVOT_COMPLETE': 'missing_complete'}):
                    try:
                        cli.cli.main(args=[], prog_name='pivot')
                    except SystemExit as error:
                        assert error.code == 1
                    else:
                        raise AssertionError('nested completion did not exit')
                assert _helper_state() == before, 'nested completion leaked state'
                library.warning('after-nested=%s', RAW, stack_info=True)
                if outcome == 'nonzero':
                    raise click.ClickException(RAW)
                if outcome == 'exception':
                    raise RuntimeError('unhandled failure')

            group = ProbeGroup(name='embedded')
            for outcome in ('success', 'nonzero', 'exception'):
                group.add_command(click.Command(outcome, callback=functools.partial(
                    _helper_command, outcome
                )))
            before = _helper_state()
            environment = os.environ.copy()
            for repeat in range(2):
                for outcome in ('success', 'nonzero', 'exception'):
                    result = click.testing.CliRunner().invoke(group, [outcome])
                    assert result.exit_code == {'success': 0, 'nonzero': 1, 'exception': 1}[outcome]
                    assert 'terminal:accepted=' + VISIBLE + '\n' in result.stderr, result
                    assert 'terminal:after-nested=' + VISIBLE + '\n' in result.stderr, result
                    assert 'source.py:7: UserWarning: ' + VISIBLE + '\n' in result.stderr, result
                    assert result.stderr.count('Stack (most recent call last):\n') == 2
                    assert 'hidden-debug' not in result.stderr, result
                    assert 'handler-filtered' not in result.stderr, result
                    assert '\x1b' not in result.stderr and '\u202e' not in result.stderr
                    assert _helper_state() == before, (outcome, 'diagnostic state leaked')
                    assert os.environ == environment
                    assert held.stream is not None and not held.stream.closed
                    assert not closed, closed
                for arguments, status in ((['--quiet', 'list'], 0), (['list', '--bad'], 2)):
                    result = click.testing.CliRunner().invoke(cli.cli, arguments)
                    assert result.exit_code == status, result
                    assert _helper_state() == before, (arguments, 'ordinary state leaked')
                    assert held.stream is not None and not held.stream.closed
                    assert not closed, closed
                with unittest.mock.patch.object(sys, 'argv', ['pivot', '--quiet', 'list']):
                    with click.testing.CliRunner().isolation():
                        try:
                            cli.main()
                        except SystemExit as error:
                            assert error.code == 0
                        else:
                            raise AssertionError('public entry point did not exit')
                assert _helper_state() == before, 'public entry point leaked state'
                with click.testing.CliRunner().isolation() as (stdout, stderr, _combined):
                    library.warning('host=%s', RAW)
                    warnings.warn_explicit(RAW, UserWarning, 'host.py', 7)
                    sys.stdout.flush()
                    sys.stderr.flush()
                    assert stdout.getvalue() == b''
                    assert stderr.getvalue() == (
                        'terminal:host=' + RAW + '\n'
                        + 'host.py:7: UserWarning: ' + RAW + '\n'
                    ).encode(), stderr.getvalue()
                assert _helper_state() == before, 'host diagnostics changed restored state'
            held.flush()
            raw = pathlib.Path('embedder.log').read_bytes().decode()
            assert 'accepted=' + RAW + '\n' in raw, repr(raw)
            assert 'after-nested=' + RAW + '\n' in raw, repr(raw)
            held.close()
            print('ordinary diagnostic state restored')
            """
        )
    )

    result = probe.run(
        root, str(script), executable=probe.python, extra_env={"PYTHONPATH": path} if path else None
    )

    assert result == terminal_probe.Capture(0, b"ordinary diagnostic state restored\n", b""), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_escapes_non_string_extra_values(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "non-string-extra",
        r"""
        import logging, pathlib, sys

        class Outside:
            def __str__(self) -> str:
                return RAW

        seen = []

        class RawRecorder(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                assert isinstance(record.path, pathlib.Path), type(record.path)
                assert str(record.path) == RAW, repr(record.path)
                assert isinstance(record.obj, Outside), type(record.obj)
                assert record.count == 17 and type(record.count) is int
                seen.append(record)

        logger = logging.getLogger('non-string-extra')
        logger.propagate = False
        for style, fmt in (
            ('%', 'PCT:%(path)s:%(obj)s:%(count)d:%(message)s'),
            ('{', 'BRACE:{path}:{obj}:{count:d}:{message}'),
            ('$', 'DOLLAR:$path:$obj:$count:$message'),
        ):
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter(fmt, style=style))
            logger.addHandler(handler)
        file_handler = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        file_handler.setFormatter(
            logging.Formatter('FILE:%(path)s:%(obj)s:%(count)d:%(message)s')
        )
        logger.addHandler(file_handler)
        logger.addHandler(RawRecorder())
        logger.warning('plain', extra={'path': pathlib.Path(RAW), 'obj': Outside(), 'count': 17})
        file_handler.flush()
        file_handler.close()
        assert len(seen) == 1
        assert pathlib.Path('raw.log').read_bytes() == (
            f'FILE:{RAW}:{RAW}:17:plain\n'
        ).encode()
        """,
    )

    result, stdout = _helper_invoke(probe, root, mode, path)

    visible = cases.VISIBLE_FRAGMENT
    expected = (
        f"PCT:{visible}:{visible}:17:plain\n"
        f"BRACE:{visible}:{visible}:17:plain\n"
        f"DOLLAR:{visible}:{visible}:17:plain\n"
    )
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


def _helper_structured_project(probe: terminal_probe.Probe) -> pathlib.Path:
    return probe_helpers.pipeline_project(
        probe,
        "dict-message-formatter",
        r"""
        import logging, pathlib, sys
        kept = []

        class Remember(logging.Filter):
            def filter(self, record):
                kept.append(record)
                return True

        class StructuredFormatter(logging.Formatter):
            def format(self, record: logging.LogRecord) -> str:
                assert record is kept[-1]
                assert record.msg is current
                assert isinstance(record.msg, dict), type(record.msg)
                assert type(record.msg['count']) is int
                payload = record.msg.copy()
                return (
                    f"event={payload['event']} count={payload['count']} path={payload['path']}"
                )

        logger = logging.getLogger('structured-dict')
        logger.propagate = False
        logger.addFilter(Remember())
        terminal = logging.StreamHandler(sys.stderr)
        terminal.setFormatter(StructuredFormatter())
        file_handler = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        file_handler.setFormatter(StructuredFormatter())
        logger.handlers[:] = [terminal, file_handler]
        plain = {'event': 'hello', 'count': 1, 'path': 'plain.txt'}
        hostile = {'event': 'hello', 'count': 2, 'path': RAW}
        for current in (plain, hostile):
            logger.warning(current)
        file_handler.flush()
        file_handler.close()
        assert plain == {'event': 'hello', 'count': 1, 'path': 'plain.txt'}
        assert hostile == {'event': 'hello', 'count': 2, 'path': RAW}
        assert pathlib.Path('raw.log').read_bytes() == (
            f'event=hello count=1 path=plain.txt\nevent=hello count=2 path={RAW}\n'
        ).encode()
        """,
    )


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_escapes_structured_dict_formatter_output(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = _helper_structured_project(probe)

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    expected = (
        f"event=hello count=1 path=plain.txt\nevent=hello count=2 path={cases.VISIBLE_FRAGMENT}\n"
    )
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_pipe_handler_preserves_structured_dict_formatter_output(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = _helper_structured_project(probe)

    result, stdout = _helper_invoke(probe, root, mode, path)

    expected = f"event=hello count=1 path=plain.txt\nevent=hello count=2 path={cases.FRAGMENT}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_keeps_typed_values_for_structured_encoders(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A JSON formatter that picks a value's form by its type, as python-json-logger's
    ``JsonEncoder`` does, prints plain-ASCII datetime, enum, dataclass, UUID and Decimal values
    in extra fields and in a dict message as it prints them on a file handler."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "typed-structured-values",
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
        logger = logging.getLogger('typed-structured')
        logger.propagate = False
        terminal = logging.StreamHandler(sys.stderr)
        terminal.setFormatter(StructuredJson())
        file_handler = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        file_handler.setFormatter(StructuredJson())
        logger.handlers[:] = [terminal, file_handler]
        logger.warning('plain', extra=values)
        logger.warning({'event': 'hello', **values})
        file_handler.flush()
        file_handler.close()
        typed = (
            '"amount": "1.50", "color": "red", "day": "2026-01-02", '
            '"ident": "12345678-1234-5678-1234-567812345678", '
            '"point": {"x": 1, "y": 2}, "when": "2026-01-02T03:04:05"'
        )
        assert pathlib.Path('raw.log').read_text() == (
            '{' + typed[: typed.index('"point"')] + '"message": "plain", '
            + typed[typed.index('"point"') :] + '}\n'
            '{' + typed[: typed.index('"ident"')] + '"event": "hello", '
            + typed[typed.index('"ident"') :] + '}\n'
        )
        """,
    )

    result, stdout = _helper_invoke(probe, root, mode, path)

    typed = (
        '"amount": "1.50", "color": "red", "day": "2026-01-02", '
        '"ident": "12345678-1234-5678-1234-567812345678", '
        '"point": {"x": 1, "y": 2}, "when": "2026-01-02T03:04:05"'
    )
    extra_line = (
        "{"
        + typed[: typed.index('"point"')]
        + '"message": "plain", '
        + typed[typed.index('"point"') :]
        + "}\n"
    )
    dict_line = (
        "{"
        + typed[: typed.index('"ident"')]
        + '"event": "hello", '
        + typed[typed.index('"ident"') :]
        + "}\n"
    )
    assert result == terminal_probe.Capture(0, stdout, (extra_line + dict_line).encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_collects_own_emit_of_a_subclass_with_its_own_handle(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A ``StreamHandler`` subclass with its own ``handle`` and its own ``emit`` writes to its
    terminal stream: the emission shows escaped once, as for any subclass's own ``emit``."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-own-emit",
        r"""
        import logging, sys

        class OwnHandle(logging.StreamHandler):
            def handle(self, record):
                if self.filter(record):
                    self.acquire()
                    try:
                        self.emit(record)
                    finally:
                        self.release()
                return True

            def emit(self, record):
                self.stream.write('HE:' + record.getMessage() + '\n')
                self.flush()

        logger = logging.getLogger('own-handle')
        logger.propagate = False
        logger.handlers[:] = [OwnHandle(sys.stderr)]
        logger.warning(RAW)
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    expected = f"HE:{cases.VISIBLE_FRAGMENT}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_shows_every_record_of_an_emit_that_keeps_its_stream(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A subclass's own ``emit`` that keeps the stream it saw first, as a lazy wrapper does,
    still shows each later record on the terminal, escaped; none is lost."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "kept-stream",
        r"""
        import logging, sys

        class KeepsStream(logging.StreamHandler):
            kept = None

            def emit(self, record):
                if self.kept is None:
                    self.kept = self.stream
                self.kept.write(f'KEPT{record.levelno}:' + self.format(record) + '\n')
                self.kept.flush()

        logger = logging.getLogger('kept-stream')
        logger.propagate = False
        logger.handlers[:] = [KeepsStream(sys.stderr)]
        for level in (logging.WARNING, logging.ERROR, logging.CRITICAL):
            logger.log(level, RAW)
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    visible = cases.VISIBLE_FRAGMENT
    expected = f"KEPT30:{visible}\nKEPT40:{visible}\nKEPT50:{visible}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_keeps_the_setter_of_a_stream_property(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A subclass's own ``emit`` that sets its settable ``stream`` property after it writes:
    the set works, the log call does not raise, the line shows escaped, and the stream it set
    stays."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "stream-setter",
        r"""
        import logging, sys

        class SettableStream(logging.StreamHandler):
            @property
            def stream(self):
                return self.__dict__.get('_target', sys.stderr)

            @stream.setter
            def stream(self, value):
                self.__dict__['_target'] = value

            def emit(self, record):
                self.stream.write('SET:' + record.getMessage() + '\n')
                self.flush()
                self.stream = sys.stderr

        handler = SettableStream(sys.stderr)
        logger = logging.getLogger('stream-setter')
        logger.propagate = False
        logger.handlers[:] = [handler]
        logger.warning(RAW)
        assert handler.stream is sys.stderr
        assert type(handler) is SettableStream
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    expected = f"SET:{cases.VISIBLE_FRAGMENT}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_runs_no_subclass_hook_of_the_handler_class(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A handler class with a ``stream`` property whose ``__init_subclass__`` refuses any
    subclass: each log call shows its line escaped, and Pivot makes no subclass of it."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "final-handler",
        r"""
        import logging, sys

        subclassed = []

        class Final(logging.StreamHandler):
            def __init_subclass__(cls, **kwargs):
                super().__init_subclass__(**kwargs)
                subclassed.append(cls.__name__)
                raise TypeError(f'{cls.__name__}: Final takes no subclass')

            @property
            def stream(self):
                return sys.stderr

            @stream.setter
            def stream(self, value):
                pass

            def emit(self, record):
                self.stream.write('FINAL:' + record.getMessage() + '\n')
                self.flush()

        logger = logging.getLogger('final-handler')
        logger.propagate = False
        logger.handlers[:] = [Final()]
        logger.warning(RAW)
        logger.warning(RAW)
        assert subclassed == [], subclassed
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    visible = cases.VISIBLE_FRAGMENT
    expected = f"FINAL:{visible}\nFINAL:{visible}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_collects_an_own_handle_that_writes_to_its_stream(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A ``StreamHandler`` subclass with its own ``handle`` but no ``emit`` of its own writes the
    record to its terminal stream itself, then lets the base ``handle`` emit it: the whole
    ``handle`` call is collected and shows escaped once, as with an own ``emit``."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-writes-itself",
        r"""
        import logging, sys

        class WritesInHandle(logging.StreamHandler):
            def handle(self, record):
                self.stream.write('HD:' + record.getMessage() + '\n')
                return super().handle(record)

        handler = WritesInHandle(sys.stderr)
        handler.setFormatter(logging.Formatter('E:%(message)s'))
        logger = logging.getLogger('own-handle-writes')
        logger.propagate = False
        logger.handlers[:] = [handler]
        logger.warning(RAW)
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    visible = cases.VISIBLE_FRAGMENT
    expected = f"HD:{visible}\\x0aE:{visible}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_own_handle_that_waits_on_another_thread_does_not_deadlock(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """A ``StreamHandler`` subclass whose own ``handle`` hands the record to a worker thread
    and waits for it: Python's logging holds no handler lock around ``handle``, so the worker's
    ``super().handle`` runs, and the line shows escaped on the terminal. The wait has a bound, so
    a held lock fails the command instead of hanging it."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "own-handle-offload",
        r"""
        import concurrent.futures, logging, sys

        pool = concurrent.futures.ThreadPoolExecutor(1)

        class Offload(logging.StreamHandler):
            def handle(self, record):
                return pool.submit(super().handle, record).result(timeout=2)

        handler = Offload(sys.stderr)
        handler.setFormatter(logging.Formatter('E:%(message)s'))
        logger = logging.getLogger('own-handle-offload')
        logger.propagate = False
        logger.handlers[:] = [handler]
        try:
            logger.warning(RAW)
        finally:
            pool.shutdown(wait=True)
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    expected = f"E:{cases.VISIBLE_FRAGMENT}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_console_deferral_own_handle_that_waits_on_another_thread_does_not_deadlock(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    """The handler of the test above as a root handler beneath the TUI's console deferral, as
    ``pivot run --tui`` wraps it before Textual starts: the worker's ``super().handle`` runs,
    and the line shows escaped on the terminal."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "deferral-own-handle-offload",
        r"""
        import concurrent.futures, logging, sys
        from pivot.cli import _run_common

        pool = concurrent.futures.ThreadPoolExecutor(1)

        class Offload(logging.StreamHandler):
            def handle(self, record):
                return pool.submit(super().handle, record).result(timeout=2)

        handler = Offload(sys.stderr)
        handler.setFormatter(logging.Formatter('E:%(message)s'))
        root_logger = logging.getLogger()
        saved = root_logger.handlers[:]
        root_logger.handlers[:] = [handler]
        try:
            with _run_common.defer_console_logging(hold_now=False):
                logging.getLogger('deferral-offload').warning(RAW)
        finally:
            root_logger.handlers[:] = saved
            pool.shutdown(wait=True)
        """,
    )

    result, stdout = _helper_invoke_on_terminal(probe, root, mode, path)

    expected = f"E:{cases.VISIBLE_FRAGMENT}\n"
    assert result == terminal_probe.Capture(0, stdout, expected.encode()), result
