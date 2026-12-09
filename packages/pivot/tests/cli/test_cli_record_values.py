from __future__ import annotations

import json
import textwrap

import pytest

from tests.cli import probe_helpers, terminal_probe
from tests.cli import test_cli_diagnostic_lifetime as diagnostic_lifetime


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_preserves_extra_value_contract(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "extra-value-contract",
        r"""
        import enum, json, logging, pathlib, sys
        from pivot import cli, display

        class Outside:
            def __init__(self, text):
                self.text = text

            def __str__(self):
                return self.text

            def __repr__(self):
                return 'Outside(' + self.text + ')'

            def __format__(self, spec):
                return format(self.text, spec)

        class SafeStr(Outside):
            def __str__(self):
                return 'safe'

        class Unused:
            def __str__(self):
                raise AssertionError('unused str:' + RAW)

            def __repr__(self):
                raise AssertionError('unused repr:' + RAW)
            def __format__(self, spec):
                raise AssertionError('unused format:' + RAW)

        class RequestedFormat:
            def __init__(self, text):
                self.text, self.calls = text, []

            def __format__(self, spec):
                self.calls.append(spec)
                if spec != '>12':
                    raise ValueError('only the requested spec is supported:' + RAW)
                return format(self.text, spec)

        class DirectFailure(Exception):
            def __str__(self):
                return RAW

            def __repr__(self):
                return 'Failure(' + RAW + ')'


        class FailedStr:
            def __str__(self):
                raise ValueError('failed str:' + RAW)

        class FailedRepr:
            def __repr__(self):
                raise ValueError('failed repr:' + RAW)

        class FailedFormat:
            def __init__(self):
                self.calls = []

            def __format__(self, spec):
                self.calls.append(spec)
                raise ValueError('failed format:' + RAW)

        class IndexOnly:
            def __index__(self):
                return 17

        class IntOnly:
            def __int__(self):
                return 19

        class FloatOnly:
            def __float__(self):
                return 1.25

        class Numeric(IndexOnly, IntOnly, FloatOnly):
            pass

        class Count(enum.IntEnum):
            VALUE = 23

        class HostileInt(int):
            def __str__(self):
                return RAW

            def __repr__(self):
                return RAW

        seen, expected, raw_expected, failures = [], [], [], []
        logger = logging.getLogger('extra-value-contract:' + RAW)
        logger.setLevel(logging.WARNING)
        logger.propagate = False

        class RawRecorder(logging.Handler):
            def emit(self, record):
                assert record is original
                assert record.__dict__ == before
                for name, value in extra.items():
                    assert record.__dict__[name] is value
                seen.append(record)

        class ContractFormatter(cli._SafeFormatter):
            def format(self, record):
                assert record is not original
                assert record.__dict__.keys() == before.keys()
                if 'count' in extra:
                    assert type(record.count) is int and record.count == 17
                    assert type(record.ratio) is float and record.ratio == 1.25
                    assert record.yes is True and record.no is False
                    assert record.nothing is None
                    assert type(record.empty) is str and record.empty == ''
                    assert record._logger.name == display.safe_line(logger.name)
                    assert not record._logger.disabled
                    assert record._logger.getEffectiveLevel() == logging.WARNING
                    assert record._logger.isEnabledFor(logging.WARNING)
                    assert record._name == 'warning'
                return super().format(record)

        terminal = logging.StreamHandler(sys.stderr)
        written = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        recorder = RawRecorder()
        logger.handlers[:] = [terminal, recorder, written]
        plain = {
            'path': pathlib.Path('plain.txt'), 'obj': Outside('plain'), 'count': 17,
            'ratio': 1.25, 'yes': True, 'no': False, 'nothing': None, 'empty': '',
            '_logger': logger, '_name': 'warning', 'unused': Unused(),
        }
        hostile = plain | {'path': pathlib.Path(RAW), 'obj': Outside(RAW)}
        safe_str = plain | {'obj': SafeStr(RAW)}
        visible = {
            'path': VISIBLE, 'obj': VISIBLE, 'repr_path': display.safe_line(repr(pathlib.Path(RAW))),
            'repr_obj': 'Outside(' + VISIBLE + ')', 'message': 'plain',
        }
        formats = [
            ('%', 'PCT:%(path)20s|%(path)r|%(obj)s|%(obj)r|%(count)d|%(ratio).2f|'
                  '%(yes)d|%(no)d|%(nothing)s|%(empty)s|%(message)s', plain, None),
            ('{', 'BRACE:{path}|{path!r:>30}|{obj}|{obj!r}|{obj:>12}|{count:d}|{ratio:.2f}|'
                  '{yes:d}|{no:d}|{nothing}|{empty}|{message}', plain, None),
            ('$', 'DOLLAR:$path|$obj|$count|$ratio|$yes|$no|$nothing|$empty|$message', plain, None),
            ('%', 'HOSTILE:%(path)80s|%(path)80r|%(obj)80s|%(obj)80r|%(message)s',
             hostile, 'HOSTILE:' + '|'.join(
                 format(visible[name], '>80') for name in ('path', 'repr_path', 'obj', 'repr_obj')
             ) + '|plain'),
            ('{', 'HOSTILE:{path!s:>80}|{path!r:>80}|{obj:*>80}|{obj!r:>80}|{message}',
             hostile, 'HOSTILE:' + '|'.join((
                 format(VISIBLE, '>80'), format(visible['repr_path'], '>80'),
                 display.safe_line(format(RAW, '*>80')), format(visible['repr_obj'], '>80'),
             )) + '|plain'),
            ('$', 'HOSTILE:$path|$obj|$message', hostile, f'HOSTILE:{VISIBLE}|{VISIBLE}|plain'),
            ('%', 'SAFE-STR:%(obj)s|%(obj)r', safe_str, f'SAFE-STR:safe|Outside({VISIBLE})'),
            ('{', 'SAFE-STR:{obj!s}|{obj!r}', safe_str, f'SAFE-STR:safe|Outside({VISIBLE})'),
            ('%', 'LOGGER:%(_logger)s|%(_logger)r', plain,
             'LOGGER:' + display.safe_line(str(logger)) + '|' + display.safe_line(repr(logger))),
            ('{', 'LOGGER:{_logger}', plain, 'LOGGER:' + display.safe_line(str(logger))),
        ]
        for text in ('plain', RAW):
            once = RequestedFormat(text)
            formats.append(('{', 'ONCE:{once:>12}', {'once': once},
                            'ONCE:' + display.safe_line(format(text, '>12'))))
        failure = DirectFailure()
        for style, fmt in (
            ('%', 'FAILURE:%(failure)s|%(failure)r'),
            ('{', 'FAILURE:{failure!s}|{failure!r}'),
        ):
            formats.append((style, fmt, {'failure': failure},
                            'FAILURE:' + VISIBLE + '|Failure(' + VISIBLE + ')'))
        for number in (IndexOnly(), IntOnly(), FloatOnly(), Numeric(), Count.VALUE, HostileInt(29)):
            for kind in ('d', 'f'):
                fmt = 'NUMBER:%(number)' + kind
                try:
                    native = fmt % {'number': number}
                except TypeError:
                    failures.append(('%', fmt, {'number': number}, 'TypeError'))
                else:
                    formats.append(('%', fmt, {'number': number}, native))
        for number, fmt in ((Count.VALUE, 'ENUM:{number:04d}'), (HostileInt(29), 'INT:{number:d}')):
            formats.append(('{', fmt, {'number': number}, fmt.format(number=number)))
        formats.extend((
            ('%', '%(message)s', None, 'absent'),
            ('%', '%(message)s', {}, 'empty-extra'),
            ('%', '%(empty)s%(message)s', {'empty': ''}, 'empty-field'),
        ))
        for style, fmt, fields, wanted in formats:
            extra = fields or {}
            message = wanted if wanted in ('absent', 'empty-extra', 'empty-field') else 'plain'
            original = logger.makeRecord(
                logger.name, logging.WARNING, 'source.py', 17, message, (), None, extra=fields
            )
            before = original.__dict__.copy()
            reference = logging.Formatter(fmt, style=style)
            native = reference.format(logging.makeLogRecord(before))
            expected.append((native if wanted is None else wanted) + '\n')
            raw_expected.append(native + '\n')
            terminal.setFormatter(ContractFormatter(fmt, style=style))
            written.setFormatter(reference)
            if 'once' in extra:
                extra['once'].calls.clear()
            logger.handle(original)
            if 'once' in extra:
                assert extra['once'].calls == ['>12', '>12'], extra['once'].calls
            assert original.__dict__ == before | {'message': message}

        written.flush()
        written.close()
        assert pathlib.Path('raw.log').read_bytes() == ''.join(raw_expected).encode()
        logger.handlers[:] = [terminal, recorder]
        requested_failure = FailedFormat()
        failures.extend((
            ('%', '%(bad)s', {'bad': FailedStr()}, 'ValueError: failed str:' + VISIBLE),
            ('%', '%(bad)r', {'bad': FailedRepr()}, 'ValueError: failed repr:' + VISIBLE),
            ('{', '{bad:>80}', {'bad': requested_failure}, 'ValueError: failed format:' + VISIBLE),
        ))
        diagnostics = []
        for style, fmt, extra, error in failures:
            original = logger.makeRecord(
                logger.name, logging.WARNING, 'source.py', 17, 'failed:\n' + RAW + '=%s',
                (17,), None, extra=extra
            )
            before = original.__dict__.copy()
            terminal.setFormatter(ContractFormatter(fmt, style=style))
            logger.handle(original)
            assert original.__dict__ == before
            diagnostics.append((
                error,
                'Message: ' + display.safe_line(repr(original.msg)) + '\n',
                'Arguments: ' + display.safe_line(str(original.args)) + '\n',
            ))
        assert requested_failure.calls == ['>80'], requested_failure.calls
        assert len(seen) == len(formats) + len(failures)
        pathlib.Path('expected.json').write_text(json.dumps({
            'lines': expected, 'diagnostics': diagnostics,
        }))
        """,
    )

    result, stdout = diagnostic_lifetime._helper_invoke(probe, root, mode, path)
    assert result.status == 0, result

    expected = json.loads((root / "expected.json").read_text())
    assert result.stdout == stdout, result
    assert result.stderr.startswith("".join(expected["lines"]).encode()), result
    assert result.stderr.count(b"--- Logging error ---\n") == len(expected["diagnostics"]), result
    for error, message, arguments in expected["diagnostics"]:
        assert error.encode() in result.stderr, result
        assert message.encode() in result.stderr, result
        assert arguments.encode() in result.stderr, result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_sanitizes_nested_and_cyclic_containers(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "nested-and-cyclic-containers",
        r"""
        import enum, json, logging, pathlib, sys
        from pivot import display

        class Outside:
            def __str__(self):
                return RAW

            def __repr__(self):
                return 'Outside(' + RAW + ')'

        class Unused:
            def __str__(self):
                raise AssertionError('unused cyclic str')

            def __repr__(self):
                raise AssertionError('unused cyclic repr')

        class Count(enum.IntEnum):
            VALUE = 23

        class HostileInt(int):
            def __str__(self):
                return RAW

            def __repr__(self):
                return RAW

            def __format__(self, spec):
                return RAW if not spec else int.__format__(self, spec)

            def __int__(self):
                return 101

            def __float__(self):
                return 102.5

        class HostileFloat(float):
            def __str__(self):
                return RAW

            def __repr__(self):
                return RAW

            def __format__(self, spec):
                return RAW if not spec else float.__format__(self, spec)

            def __int__(self):
                return 103

            def __float__(self):
                return 104.5

        numbers = {
            Count.VALUE: Count.VALUE,
            HostileInt(29): HostileFloat(1.25),
            HostileFloat(2.5): HostileInt(31),
        }
        native_numbers = json.dumps(numbers)
        assert json.loads(native_numbers) == {'23': 23, '29': 1.25, '2.5': 31}

        shared = {'path': RAW}
        cycle_dict = {'path': RAW, 'unused': Unused()}
        cycle_dict['self'] = cycle_dict
        cycle_list = [RAW]
        cycle_list.append(cycle_list)
        tuple_list = []
        cycle_tuple = (RAW, tuple_list)
        tuple_list.append(cycle_tuple)
        payload = {
            RAW: [RAW, {'inner': (RAW, pathlib.Path(RAW), Outside(), 17, 1.25, True, None)}],
            'left': shared, 'right': shared, 'dict': cycle_dict, 'list': cycle_list,
            'tuple': cycle_tuple, 'set': {RAW, 'plain'}, 'frozen': frozenset((RAW, 'plain')),
            'numbers': numbers,
        }
        seen, expected, raw_expected = [], [], []

        class RawRecorder(logging.Handler):
            def emit(self, record):
                assert record is original and record.__dict__ == before
                assert record.payload is payload
                assert payload[RAW][0] == RAW and payload[RAW][1]['inner'][0] == RAW
                assert payload['left'] is payload['right'] is shared
                assert cycle_dict['self'] is cycle_dict and cycle_dict['path'] == RAW
                assert cycle_list[1] is cycle_list and cycle_list[0] == RAW
                assert cycle_tuple[1][0] is cycle_tuple
                assert payload['set'] == payload['frozen'] == {RAW, 'plain'}
                assert record.payload['numbers'] is numbers
                assert json.dumps(numbers) == native_numbers
                seen.append(record)

        class StructuredFormatter(logging.Formatter):
            def format(self, record):
                containers = [record.payload]
                if isinstance(record.msg, dict):
                    containers.append(record.msg)
                for shown in containers:
                    assert type(shown) is dict and shown is not payload
                    assert type(shown[RAW]) is list
                    assert shown[RAW][0] == VISIBLE
                    inner = shown[RAW][1]['inner']
                    assert type(inner) is tuple
                    assert inner[0] == str(inner[1]) == str(inner[2]) == VISIBLE
                    assert repr(inner[1]) == display.safe_line(repr(pathlib.Path(RAW)))
                    assert repr(inner[2]) == 'Outside(' + VISIBLE + ')'
                    assert type(inner[3]) is int and inner[3] == 17
                    assert type(inner[4]) is float and inner[4] == 1.25
                    assert inner[5] is True and inner[6] is None
                    assert shown['left'] == shown['right'] == {'path': VISIBLE}
                    assert shown['left'] is not shared and shown['right'] is not shared
                    assert shown['dict'] is not cycle_dict and shown['dict']['path'] == VISIBLE
                    assert shown['dict']['self'] == '...'
                    assert shown['list'] == [VISIBLE, '...']
                    assert shown['tuple'] == (VISIBLE, ['...'])
                    assert type(shown['set']) is set and type(shown['frozen']) is frozenset
                    assert RAW in shown['set'] and RAW in shown['frozen']
                    assert {str(item) for item in shown['set']} == {VISIBLE, 'plain'}
                    assert {str(item) for item in shown['frozen']} == {VISIBLE, 'plain'}
                    numeric = shown['numbers']
                    assert len(numeric) == len(numbers)
                    assert json.dumps(numeric) == native_numbers
                    assert json.loads(json.dumps(numeric)) == json.loads(native_numbers)
                    for key, value in numbers.items():
                        assert numeric[key] == value and hash(numeric[key]) == hash(value)
                        assert isinstance(numeric[key], int if isinstance(value, int) else float)
                        for fmt in ('%s', '%r', '%d', '%f'):
                            assert fmt % numeric[key] == display.safe_line(fmt % value)
                        assert format(numeric[key]) == display.safe_line(format(value))
                        for spec in ('d', '.2f', '>12', 'bad'):
                            try:
                                wanted = format(value, spec)
                            except (TypeError, ValueError) as native_error:
                                try:
                                    format(numeric[key], spec)
                                except type(native_error):
                                    pass
                                else:
                                    raise AssertionError('numeric format unexpectedly succeeded')
                            else:
                                assert format(numeric[key], spec) == display.safe_line(wanted)
                    for key in numeric:
                        raw_key = next(raw for raw in numbers if raw == key)
                        assert key in numbers and hash(key) == hash(raw_key)
                        assert isinstance(key, int if isinstance(raw_key, int) else float)
                shown = record.payload
                # Serialize a JSON-compatible nested portion without using default=str.
                serialized = json.dumps({key: value for key, value in shown['left'].items()},
                                        ensure_ascii=False)
                return 'NESTED:' + '|'.join((
                    shown[RAW][0], str(shown[RAW][1]['inner'][1]),
                    repr(shown[RAW][1]['inner'][2]), serialized,
                    repr(shown['list']), repr(shown['tuple']),
                    json.dumps(shown['numbers']),
                ))

        class RawFormatter(logging.Formatter):
            def format(self, record):
                assert record is original and record.payload is payload
                return 'RAW:' + record.payload[RAW][0]

        logger = logging.getLogger('nested-and-cyclic')
        logger.propagate = False
        terminal = logging.StreamHandler(sys.stderr)
        terminal.setFormatter(StructuredFormatter())
        written = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        written.setFormatter(RawFormatter())
        logger.handlers[:] = [terminal, RawRecorder(), written]
        for message in (payload, 'extra-only'):
            original = logger.makeRecord(
                logger.name, logging.WARNING, 'source.py', 17, message, (), None,
                extra={'payload': payload}
            )
            before = original.__dict__.copy()
            logger.handle(original)
            assert original.__dict__ == before and original.msg is message
            expected.append('NESTED:' + '|'.join((
                VISIBLE, VISIBLE, 'Outside(' + VISIBLE + ')',
                json.dumps({'path': VISIBLE}, ensure_ascii=False),
                repr([VISIBLE, '...']), repr((VISIBLE, ['...'])),
                native_numbers,
            )) + '\n')
            raw_expected.append('RAW:' + RAW + '\n')
        assert len(seen) == 2
        written.flush()
        written.close()
        assert pathlib.Path('raw.log').read_bytes() == ''.join(raw_expected).encode()
        pathlib.Path('expected.json').write_text(json.dumps(expected))
        """,
    )

    result, stdout = diagnostic_lifetime._helper_invoke(probe, root, mode, path)
    assert result.status == 0, result

    expected = json.loads((root / "expected.json").read_text())
    assert result == terminal_probe.Capture(0, stdout, "".join(expected).encode()), result
    assert result.stderr.count(b"\n") == len(expected), result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result


@pytest.mark.parametrize("mode", ("ordinary", "bash", "zsh", "fish"))
def test_terminal_handler_preserves_structured_dict_edge_cases(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    mode: str,
) -> None:
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe_helpers.pipeline_project(
        probe,
        "structured-dict-edge-cases",
        r"""
        import contextlib, copy, io, json, linecache, logging, pathlib, sys, traceback
        from pivot import cli, display

        class Dictionary(dict):
            pass

        class NoText(dict):
            def __str__(self):
                raise AssertionError('a structured formatter never requests getMessage')

        logger = logging.getLogger('structured-edge-cases')
        logger.propagate = False
        seen, expected, raw_expected = [], [], []

        class RawRecorder(logging.Handler):
            def emit(self, record):
                assert record is original and record.__dict__ == before
                assert record.msg is message and record.args is arguments
                if 'members' in message:
                    assert message['members'] == {'\n', '\\x0a'}
                seen.append(record)

        class StructuredFormatter(logging.Formatter):
            def format(self, record):
                assert type(record) is logging.LogRecord
                assert isinstance(record.msg, dict) and record.msg is not message
                assert type(record.msg) is dict
                assert record.args == arguments
                assert record.__dict__.keys() == before.keys()
                payload = record.msg.copy()
                assert len(payload) == len(message)
                if 'members' in payload:
                    members = payload['members']
                    assert type(members) is type(message['members'])
                    assert len(members) == 2 and '\n' in members and '\\x0a' in members
                    for member in members:
                        if member == '\n':
                            assert member == '\n' and not member != '\n'
                            assert '\n' == member and not '\n' != member
                            assert member != '\\x0a' and '\\x0a' != member
                        assert str(member) == '\\x0a'
                    return 'MEMBERS:' + json.dumps(sorted(str(item) for item in members))
                for key, value in message.items():
                    assert payload[key] == (display.safe_line(value)
                                            if isinstance(value, str) else value)
                for key in payload:
                    if type(key) is not str:
                        raw = next(raw for raw in message if key == raw)
                        assert key == raw and raw == key and not key != raw and not raw != key
                        assert str(key) == display.safe_line(raw)
                    else:
                        assert key in message
                serialized = json.dumps(payload, ensure_ascii=False)
                expected_pairs = ', '.join(
                    json.dumps(display.safe_line(key), ensure_ascii=False) + ': ' +
                    json.dumps(display.safe_line(value) if isinstance(value, str) else value,
                               ensure_ascii=False)
                    for key, value in message.items()
                )
                assert serialized == '{' + expected_pairs + '}'
                assert not any(control in serialized for control in ('\r', '\t', '\x1b', '\u202e'))
                return 'DICT:' + '|'.join(str(key) for key in payload) + ':' + serialized

        class RawFormatter(logging.Formatter):
            def format(self, record):
                assert record is original and record.msg is message
                if 'members' in message:
                    return 'RAW-MEMBERS:' + '|'.join(sorted(message['members']))
                return 'RAW:' + '|'.join(message) + ':' + json.dumps(message, ensure_ascii=False)

        terminal = logging.StreamHandler(sys.stderr)
        written = logging.FileHandler('raw.log', mode='w', encoding='utf-8')
        recorder = RawRecorder()
        logger.handlers[:] = [terminal, recorder, written]
        structured = [
            ({}, ()), (Dictionary(), ()),
            ({'event': 'hello', 'count': 17, 'ratio': 1.25, 'yes': True, 'nothing': None}, ()),
            ({'event': '%s', 'percent': '%'}, ()), ({'event': RAW, 'count': 17}, ()),
            ({'\n': 1}, ()), ({RAW: 1}, ()),
            ({'\n': 1, '\\x0a': 2}, ()), ({'\\x0a': 2, '\n': 1}, ()),
            ({'members': {'\n', '\\x0a'}}, ()),
            ({'members': frozenset(('\\x0a', '\n'))}, ()),
            ({'event': 'no placeholders', 'path': RAW}, (17,)),
            (NoText(event=RAW), (17,)),
        ]
        for message, arguments in structured:
            original = logger.makeRecord(
                logger.name, logging.WARNING, 'source.py', 17, message, arguments, None
            )
            before = original.__dict__.copy()
            terminal.setFormatter(StructuredFormatter())
            written.setFormatter(RawFormatter())
            if 'members' in message:
                expected.append('MEMBERS:' + json.dumps(['\\x0a', '\\x0a']) + '\n')
                raw_expected.append('RAW-MEMBERS:' + '|'.join(sorted(message['members'])) + '\n')
            else:
                pairs = ', '.join(
                    json.dumps(display.safe_line(key), ensure_ascii=False) + ': ' +
                    json.dumps(display.safe_line(value) if isinstance(value, str) else value,
                               ensure_ascii=False)
                    for key, value in message.items()
                )
                expected.append('DICT:' + '|'.join(display.safe_line(key) for key in message) +
                                ':{' + pairs + '}\n')
                raw_expected.append('RAW:' + '|'.join(message) + ':' +
                                    json.dumps(message, ensure_ascii=False) + '\n')
            logger.handle(original)
            assert original.__dict__ == before
            assert original.msg is message and original.args is arguments
        standard = [
            ({}, ()), ({'event': '%s', 'percent': '%'}, ()),
            ({'k': '%s'}, (RAW,)), ({'k': '%(field)s'}, {'field': RAW}),
        ]
        for message, arguments in standard:
            # LogRecord unwraps a single nonempty mapping argument.
            supplied = (arguments,) if isinstance(arguments, dict) else arguments
            original = logger.makeRecord(
                logger.name, logging.WARNING, 'source.py', 17, message, supplied, None
            )
            arguments = original.args
            before = original.__dict__.copy()
            formatter = logging.Formatter('%(message)s')
            native = formatter.format(logging.makeLogRecord(before))
            expected.append(display.safe_line(native) + '\n')
            raw_expected.append(native + '\n')
            terminal.setFormatter(formatter)
            written.setFormatter(formatter)
            logger.handle(original)
            assert original.__dict__ == before | {'message': native}
            assert original.msg is message and original.args is arguments
        assert len(seen) == len(structured) + len(standard)
        logger.handlers[:] = [terminal, written]
        written.setFormatter(logging.Formatter('%(message)s'))
        for formatter in (logging.Formatter('%(message)s'), cli._SafeFormatter('%(message)s')):
            terminal.setFormatter(formatter)
            for code, visible in ((10, '\\x0a'), (27, '\\x1b')):
                logger.warning({'k': '%c'}, code)
                expected.append("{'k': '" + visible + "'}\n")
                raw_expected.append("{'k': '" + chr(code) + "'}\n")
            for char, visible in (('\n', '\\x0a'), ('\x1b', '\\x1b')):
                logger.warning({'k': '%c'}, char)
                expected.append("{'k': '" + visible + "'}\n")
                raw_expected.append("{'k': '" + char + "'}\n")
            logger.warning({'k': '%(ch)c'}, {'ch': '\n'})
            expected.append("{'k': '\\x0a'}\n")
            raw_expected.append("{'k': '\n'}\n")
        layout_cases = (
            ({'k': '%c'}, ('\n',), '{args[0]}|{message}', '\n', '\\x0a'),
            ({'k': '%c'}, ('\x1b',), '{args[0]}|{message}', '\x1b', '\\x1b'),
            ({'k': '%(ch)c'}, ({'ch': '\n'},), '{args[ch]}|{message}', '\n', '\\x0a'),
        )
        for formatter_type in (logging.Formatter, cli._SafeFormatter):
            for message, supplied, fmt, char, visible in layout_cases:
                terminal.setFormatter(formatter_type(fmt, style='{'))
                written.setFormatter(logging.Formatter(fmt, style='{'))
                logger.warning(message, *supplied)
                expected.append(visible + "|{'k': '" + visible + "'}\n")
                raw_expected.append(char + "|{'k': '" + char + "'}\n")
        written.flush()
        written.close()
        assert pathlib.Path('raw.log').read_bytes() == ''.join(raw_expected).encode()

        def _run_mutations():
            class RedactingFormatter(cli._SafeFormatter):
                def format(self, record):
                    assert isinstance(record.msg, dict)
                    assert record.__dict__.keys() == before.keys()
                    if operation == 'nested':
                        record.msg['nested']['token'] = '[redacted]'
                    elif operation == 'message':
                        record.msg = {'replacement': '[redacted]'}
                    elif operation == 'arguments':
                        record.args = ('[redacted]',)
                    else:
                        record.msg = {'replacement': '%s'}
                        record.args = ('[redacted]',)
                    if own_copy:
                        record = logging.makeLogRecord(record.__dict__)
                    return super().format(record)

            class MutationRecorder(logging.Handler):
                def emit(self, record):
                    assert record is original and record.__dict__ == before
                    assert record.msg is message and record.args is arguments

            mutations = [
                ('nested', {'nested': {'token': 'secret-not-for-terminal', 'path': RAW}}, (),
                 str({'nested': {'token': '[redacted]', 'path': VISIBLE}})),
                ('message', {'token': 'secret-not-for-terminal'}, (),
                 str({'replacement': '[redacted]'})),
                ('arguments', {'event': '%s'}, ('secret-not-for-terminal',),
                 str({'event': '[redacted]'})),
                ('both', {'event': '%s'}, ('secret-not-for-terminal',),
                 str({'replacement': '[redacted]'})),
            ]
            mutation_file = logging.FileHandler('mutation-raw.log', mode='w', encoding='utf-8')
            mutation_file.setFormatter(logging.Formatter('%(message)s'))
            mutation_raw = []
            logger.handlers[:] = [terminal, MutationRecorder(), mutation_file]
            for operation, message, arguments, wanted in mutations:
                untouched = copy.deepcopy(message)
                for own_copy in (False, True):
                    original = logger.makeRecord(
                        logger.name, logging.WARNING, 'source.py', 17, message, arguments, None
                    )
                    before = original.__dict__.copy()
                    native = str(message) % arguments if arguments else str(message)
                    terminal.setFormatter(RedactingFormatter())
                    logger.handle(original)
                    assert original.__dict__ == before | {'message': native}
                    assert message == untouched and original.msg is message
                    expected.append(wanted + '\n')
                    mutation_raw.append(native + '\n')
            mutation_file.flush()
            mutation_file.close()
            assert pathlib.Path('mutation-raw.log').read_bytes() == ''.join(mutation_raw).encode()

        _run_mutations()

        credential_logger = logging.getLogger('traceback-credentials')
        credential_logger.propagate = False
        credential_terminal = logging.StreamHandler(sys.stderr)
        credential_file = logging.FileHandler('credential-raw.log', mode='w', encoding='utf-8')
        for handler in (credential_terminal, credential_file):
            handler.setFormatter(logging.Formatter('%(message)s'))
        credential_logger.handlers[:] = [credential_terminal, credential_file]
        credential_token = 'secret-url-token'
        credential_url = 'https://user:' + credential_token + '@host/repo'
        credential_logger.error('cred', exc_info=(ValueError, ValueError(credential_url), None))
        credential_file.flush()
        credential_file.close()
        expected.append('cred\nValueError: https://***@host/repo\n')

        def _run_factory():
            class FactoryBase(logging.LogRecord):
                __slots__ = ('inherited', 'shadowed', '__private', 'vacant')

                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.inherited = 'inherited:' + RAW
                    FactoryBase.shadowed.__set__(self, 'base:' + RAW)
                    self.__private = 'base-private:' + RAW

                def base_fields(self):
                    return FactoryBase.shadowed.__get__(self) + '|' + self.__private

            class FactoryRecord(FactoryBase):
                __slots__ = ('payload', 'shadowed', '__private')

                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.payload = {'path': RAW}
                    self.shadowed = 'child:' + RAW
                    self.__private = 'child-private:' + RAW

                @property
                def detail(self):
                    return self.payload['path']

                @property
                def unused(self):
                    raise AssertionError('unused record property evaluated')

                def fields(self):
                    return '|'.join((
                        self.inherited, self.base_fields(), self.shadowed, self.__private
                    ))

                def getMessage(self):
                    return 'factory:' + super().getMessage()

            class AliasingRecord(FactoryRecord):
                def __copy__(self):
                    return self

            non_delegating_calls = []

            class NonDelegatingRecord(logging.LogRecord):
                def getMessage(self):
                    non_delegating_calls.append(self)
                    return str(self.msg) % self.args if self.args else str(self.msg)

            class DirectGetterFormatter(logging.Formatter):
                def format(self, record):
                    assert isinstance(record, NonDelegatingRecord)
                    assert record is not original
                    assert record.__dict__.keys() == before.keys()
                    saved_args = record.args
                    before_calls = len(non_delegating_calls)
                    rendered = 'DIRECT:' + record.getMessage()
                    assert len(non_delegating_calls) == before_calls + 1
                    assert record.args is saved_args
                    return rendered

            class FactoryFormatter(logging.Formatter):
                def format(self, record):
                    if isinstance(record.msg, dict):
                        assert isinstance(record, FactoryRecord)
                    else:
                        assert type(record) is FactoryRecord
                    assert record.__dict__.keys() == before.keys()
                    assert not hasattr(record, 'vacant')
                    return (
                        'FACTORY:' + record.detail + '|' + record.fields() + '|' + record.getMessage()
                    )

            factory_raw = []

            class FactoryRecorder(logging.Handler):
                def emit(self, record):
                    assert record is original and record.__dict__ == before
                    assert record.payload == {'path': RAW}
                    assert record.detail == RAW
                    assert record.fields() == '|'.join((
                        'inherited:' + RAW, 'base:' + RAW, 'base-private:' + RAW,
                        'child:' + RAW, 'child-private:' + RAW,
                    ))
                    factory_raw.append(record.fields())

            factory_calls = []

            def _helper_factory(*args, **kwargs):
                factory_calls.append((args, kwargs))
                return factory_type(*args, **kwargs)

            previous_factory = logging.getLogRecordFactory()
            try:
                logging.setLogRecordFactory(_helper_factory)
                factory_type = FactoryRecord
                terminal.setFormatter(FactoryFormatter())
                logger.handlers[:] = [terminal, FactoryRecorder()]
                for message in ('plain', {'event': 'plain'}):
                    original = logger.makeRecord(
                        logger.name, logging.WARNING, 'source.py', 17, message, (), None
                    )
                    before = original.__dict__.copy()
                    logger.handle(original)
                    assert original.__dict__ == before
                    expected.append('FACTORY:' + VISIBLE + '|' + '|'.join((
                        'inherited:' + VISIBLE, 'base:' + VISIBLE, 'base-private:' + VISIBLE,
                        'child:' + VISIBLE, 'child-private:' + VISIBLE, 'factory:' + str(message),
                    )) + '\n')
                assert len(factory_calls) == 2
                factory_type = AliasingRecord
                original = logger.makeRecord(
                    logger.name, logging.WARNING, 'source.py', 17, {'token': RAW}, (), None
                )
                before = original.__dict__.copy()
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    alias_terminal = logging.StreamHandler(sys.stderr)
                    alias_terminal.setFormatter(FactoryFormatter())
                    logger.handlers[:] = [alias_terminal, FactoryRecorder()]
                    logger.handle(original)
                assert len(factory_calls) == 3
                assert original.__dict__ == before and original.msg == {'token': RAW}
                report = errors.getvalue()
                assert '--- Logging error ---\n' in report
                assert 'ValueError: LogRecord copy must be independent and preserve its type' in report
                assert 'Message: ' + display.safe_line(repr(original.msg)) + '\n' in report
                assert not any(control in report for control in ('\r', '\t', '\x1b', '\u202e'))
                assert len(factory_raw) == 3
                pathlib.Path('factory-raw.log').write_text('\n'.join(factory_raw))
                factory_type = NonDelegatingRecord
                non_delegating_file = logging.FileHandler(
                    'non-delegating-raw.log', mode='w', encoding='utf-8'
                )
                non_delegating_raw = []
                try:
                    non_delegating_file.setFormatter(logging.Formatter('%(message)s'))
                    logger.handlers[:] = [terminal, non_delegating_file]
                    for formatter in (
                        logging.Formatter('%(message)s'), cli._SafeFormatter('%(message)s')
                    ):
                        terminal.setFormatter(formatter)
                        for arg, visible in (
                            (10, '\\x0a'), (27, '\\x1b'), ('\n', '\\x0a'), ('\x1b', '\\x1b')
                        ):
                            original = logger.makeRecord(
                                logger.name, logging.WARNING, 'source.py', 17, {'k': '%c'},
                                (arg,), None
                            )
                            assert type(original) is NonDelegatingRecord
                            before_calls = len(non_delegating_calls)
                            logger.handle(original)
                            assert len(non_delegating_calls) == before_calls + 2
                            expected.append("{'k': '" + visible + "'}\n")
                            raw = chr(arg) if isinstance(arg, int) else arg
                            non_delegating_raw.append("{'k': '" + raw + "'}\n")
                        original = logger.makeRecord(
                            logger.name, logging.WARNING, 'source.py', 17, {'k': '%(ch)c'},
                            ({'ch': '\n'},), None
                        )
                        assert type(original) is NonDelegatingRecord
                        before_calls = len(non_delegating_calls)
                        logger.handle(original)
                        assert len(non_delegating_calls) == before_calls + 2
                        expected.append("{'k': '\\x0a'}\n")
                        non_delegating_raw.append("{'k': '\n'}\n")
                    terminal.setFormatter(DirectGetterFormatter())
                    for message, supplied in (
                        ({'k': '%c'}, ('\n',)),
                        ({'k': '%(ch)c'}, ({'ch': '\n'},)),
                    ):
                        original = logger.makeRecord(
                            logger.name, logging.WARNING, 'source.py', 17, message, supplied, None
                        )
                        before = original.__dict__.copy()
                        before_calls = len(non_delegating_calls)
                        logger.handle(original)
                        assert len(non_delegating_calls) == before_calls + 2
                        assert non_delegating_calls[-1] is original
                        assert original.__dict__ == before | {'message': "{'k': '\n'}"}
                        expected.append("DIRECT:{'k': '\\x0a'}\n")
                        non_delegating_raw.append("{'k': '\n'}\n")
                    assert len(factory_calls) == 15
                finally:
                    non_delegating_file.flush()
                    non_delegating_file.close()
                assert (
                    pathlib.Path('non-delegating-raw.log').read_bytes()
                    == ''.join(non_delegating_raw).encode()
                )
            finally:
                logging.setLogRecordFactory(previous_factory)
            assert logging.getLogRecordFactory() is previous_factory

        _run_factory()

        class Outside:
            def __repr__(self):
                return RAW

        class OnceError(Exception):
            def __init__(self):
                super().__init__('saved')
                self.calls = 0

            def __str__(self):
                self.calls += 1
                return RAW

        filename = 'snapshot' + RAW + '.py'
        source = "def fail():\n    local = Outside()\n    raise OnceError()  # source\t\x1b\u202e\n"
        pathlib.Path(filename).write_text(source)
        namespace = {'Outside': Outside, 'OnceError': OnceError}
        exec(compile(source, filename, 'exec'), namespace)
        function = namespace['fail']
        function.__code__ = function.__code__.replace(co_name='function' + RAW)
        original_code = function.__code__
        try:
            function()
        except OnceError as caught:
            saved = caught
        else:
            raise AssertionError('snapshot fixture did not raise')
        saved.add_note('note:' + RAW)
        saved.__cause__ = ValueError('cause:' + RAW)
        saved.__context__ = LookupError('hidden-context:' + RAW)
        saved.__suppress_context__ = False
        syntax = SyntaxError('syntax:' + RAW, (filename, 1, 2, 'syntax' + RAW + '\n', 1, 5))
        contextual = RuntimeError('outer:' + RAW)
        contextual.__context__ = LookupError('context:' + RAW)
        group = ExceptionGroup('group:' + RAW, [saved, syntax, contextual])
        baseline = traceback.TracebackException.from_exception(
            saved, capture_locals=True, lookup_lines=False
        )
        native_frame = next(frame for frame in baseline.stack if frame.name == 'function' + RAW)
        positions = (native_frame.lineno, native_frame.end_lineno,
                     native_frame.colno, native_frame.end_colno)
        assert positions[2] is not None and positions[3] is not None
        assert native_frame.locals['local'] == RAW
        original_trace, original_notes = saved.__traceback__, saved.__notes__
        saved.calls = 0
        nested_text = io.StringIO()
        nested = logging.StreamHandler(nested_text)

        def _helper_nodes(snapshot):
            pending = [snapshot]
            while pending:
                node = pending.pop()
                yield node
                if node.__cause__ is not None:
                    pending.append(node.__cause__)
                if node.__context__ is not None:
                    pending.append(node.__context__)
                pending.extend(node.exceptions or ())

        class RawSnapshotFormatter(logging.Formatter):
            def format(self, record):
                kind, error, trace = record.exc_info
                before_calls = saved.calls
                snapshot = traceback.TracebackException(
                    kind, error, trace, capture_locals=True, lookup_lines=False
                )
                if error is saved or error is group:
                    assert saved.calls == before_calls + 1
                for node in _helper_nodes(snapshot):
                    if any(frame.name == 'function' + RAW for frame in node.stack):
                        frame = next(f for f in node.stack if f.name == 'function' + RAW)
                        assert frame.filename == filename and frame.locals['local'] == RAW
                        assert (frame.lineno, frame.end_lineno, frame.colno, frame.end_colno) == positions
                return ''.join(snapshot.format())

        nested.setFormatter(RawSnapshotFormatter())

        class MetadataRecorder(logging.Handler):
            def emit(self, record):
                assert record is original and record.__dict__ == before
                assert record.msg is message and record.exc_info is info
                if isinstance(message, dict) and 'exc_info' in message:
                    assert record.msg['exc_info'] is message['exc_info']

        class ExceptionFormatter(logging.Formatter):
            def format(self, record):
                assert record.__dict__.keys() == before.keys()
                if isinstance(record.msg, dict):
                    if 'exc_info' not in record.msg:
                        return 'METADATA:absent'
                    metadata = record.msg['exc_info']
                    assert metadata is message['exc_info']
                else:
                    metadata = record.exc_info
                    assert metadata is info and record.exc_text is None
                assert sys.exc_info() == (None, None, None)
                if isinstance(metadata, BaseException):
                    error, trace = metadata, metadata.__traceback__
                    kind = type(error)
                else:
                    kind, error, trace = metadata
                    assert isinstance(kind, type) and issubclass(kind, BaseException)
                    assert isinstance(error, BaseException)
                before_calls = saved.calls
                if render_kind == 'print':
                    output = io.StringIO()
                    if isinstance(metadata, BaseException):
                        traceback.print_exception(metadata, file=output)
                    else:
                        traceback.print_exception(*metadata, file=output)
                    rendered = output.getvalue()
                else:
                    snapshot = traceback.TracebackException(
                        kind, error, trace, capture_locals=True, lookup_lines=False
                    )
                    for node in _helper_nodes(snapshot):
                        assert not any(c in str(node) for c in ('\n', '\r', '\t', '\x1b', '\u202e'))
                        for frame in node.stack:
                            assert not any(c in frame.filename + frame.name
                                           for c in ('\n', '\r', '\t', '\x1b', '\u202e'))
                            if frame.name == 'function' + VISIBLE:
                                assert frame.filename == 'snapshot' + VISIBLE + '.py'
                                assert frame.locals['local'] == VISIBLE
                                assert (frame.lineno, frame.end_lineno,
                                        frame.colno, frame.end_colno) == positions
                                assert '# source\\x09\\x1b\\u202e' in frame.line
                        if node.__cause__ is not None:
                            assert str(node.__cause__) == 'cause:' + VISIBLE
                            assert str(node.__context__) == 'hidden-context:' + VISIBLE
                        if node.__notes__ is not None:
                            assert node.__notes__ == ['note:' + VISIBLE]
                        if node.exc_type_str == 'SyntaxError':
                            assert node.filename == 'snapshot' + VISIBLE + '.py'
                            assert node.msg == 'syntax:' + VISIBLE
                            assert node.text == 'syntax' + VISIBLE + '\n'
                            assert (node.lineno, node.end_lineno, node.offset, node.end_offset) == (
                                '1', '1', 2, 5
                            )
                    rendered = ''.join(snapshot.format())
                if error is saved or error is group:
                    assert saved.calls == before_calls + 1
                assert not any(c in rendered for c in ('\r', '\t', '\x1b', '\u202e'))
                assert RAW not in rendered
                nested_record = logging.LogRecord(
                    'nested', logging.ERROR, filename, 1, 'nested', (), (kind, error, trace)
                )
                nested.handle(nested_record)
                return 'METADATA:' + rendered.rstrip('\n')

        terminal.setFormatter(ExceptionFormatter())
        logger.handlers[:] = [terminal, MetadataRecorder()]
        for render_kind in ('snapshot', 'print'):
            for metadata in (saved, (type(saved), saved, original_trace),
                             (type(saved), saved, None), syntax, contextual, group):
                message, info = {'event': 'saved', 'exc_info': metadata}, None
                original = logger.makeRecord(
                    logger.name, logging.ERROR, filename, 17, message, (), info
                )
                before = original.__dict__.copy()
                logger.handle(original)
                assert original.__dict__ == before
        message, info = {'event': 'no exception'}, None
        original = logger.makeRecord(logger.name, logging.ERROR, filename, 17, message, (), info)
        before = original.__dict__.copy()
        logger.handle(original)
        def _run_foreign():
            global render_kind, message, info
            render_kind = 'snapshot'
            message, info = 'foreign', (type(saved), saved, original_trace)

            class ForeignRecorder(logging.Handler):
                def emit(self, record):
                    assert record is foreign_original and record.__dict__ == foreign_before
                    assert record.msg is message and record.exc_info is info

            logger.handlers[:] = [terminal, ForeignRecorder()]
            try:
                for formatter in (ExceptionFormatter(), logging.Formatter('FOREIGN:%(message)s')):
                    foreign_original = logger.makeRecord(
                        logger.name, logging.ERROR, filename, 17, message, (), info
                    )
                    foreign_original.exc_text = 'STALE:' + RAW
                    foreign_before = foreign_original.__dict__.copy()
                    terminal.setFormatter(formatter)
                    logger.handle(foreign_original)
                    assert foreign_original.__dict__ == foreign_before
            finally:
                logger.handlers[:] = [terminal, MetadataRecorder()]

        _run_foreign()
        class ComposedFormatter(logging.Formatter):
            def format(self, record):
                snapshot = traceback.TracebackException(*record.exc_info)
                assert str(snapshot) == 'authored\nfield=' + VISIBLE
                assert snapshot.__notes__ == ['composed note\nfield=' + VISIBLE]
                return 'COMPOSED:' + ''.join(snapshot.format()).rstrip('\n')

        composed = ValueError(display.compose('authored\nfield={field}', field=RAW))
        composed.add_note(display.compose('composed note\nfield={field}', field=RAW))
        message, info = 'composed', (type(composed), composed, None)
        original = logger.makeRecord(
            logger.name, logging.ERROR, filename, 17, message, (), info
        )
        before = original.__dict__.copy()
        terminal.setFormatter(ComposedFormatter())
        logger.handle(original)
        assert original.__dict__ == before
        assert syntax.filename == filename and syntax.msg == 'syntax:' + RAW
        assert syntax.text == 'syntax' + RAW + '\n'
        assert (syntax.lineno, syntax.end_lineno, syntax.offset, syntax.end_offset) == (1, 1, 2, 5)
        assert group.exceptions == (saved, syntax, contextual)
        assert function.__code__ is original_code
        assert saved.__traceback__ is original_trace and saved.__notes__ is original_notes
        assert saved.args == ('saved',) and saved.__notes__ == ['note:' + RAW]
        assert saved.__cause__.args == ('cause:' + RAW,)
        assert saved.__context__.args == ('hidden-context:' + RAW,)
        assert function.__code__.co_filename == filename and function.__code__.co_name == 'function' + RAW
        assert pathlib.Path(filename).read_text() == source
        assert ''.join(linecache.getlines(filename)) == source
        assert filename in nested_text.getvalue() and 'note:' + RAW in nested_text.getvalue()
        assert 'source\t\x1b\u202e' in nested_text.getvalue()
        pathlib.Path('nested-raw.log').write_text(nested_text.getvalue())
        pathlib.Path('snapshots.json').write_text(json.dumps([
            'Traceback (most recent call last):\n',
            'OnceError: ' + VISIBLE,
            'snapshot' + VISIBLE + '.py',
            'function' + VISIBLE,
            '# source\\x09\\x1b\\u202e',
            'note:' + VISIBLE,
            'ValueError: cause:' + VISIBLE,
            'During handling of the above exception, another exception occurred:\n',
            'LookupError: context:' + VISIBLE,
            'SyntaxError: syntax:' + VISIBLE,
            'ExceptionGroup: group:' + VISIBLE,
            'METADATA:absent\n',
            'FOREIGN:foreign\n',
            'COMPOSED:ValueError: authored\nfield=' + VISIBLE + '\ncomposed note\nfield=' + VISIBLE + '\n',
        ]))
        pathlib.Path('expected.json').write_text(json.dumps(expected))
        """,
    )

    result, stdout = diagnostic_lifetime._helper_invoke(probe, root, mode, path)
    assert result.status == 0, result

    expected = json.loads((root / "expected.json").read_text())
    assert result.stdout == stdout, result
    assert result.stderr.startswith("".join(expected).encode()), result
    assert b"{'k': '\\x0a'}\n" in result.stderr, result
    assert b"{'k': '\\x1b'}\n" in result.stderr, result
    assert result.stderr[: len("".join(expected).encode())].count(b"\n") == sum(
        line.count("\n") for line in expected
    ), result
    raw = (root / "raw.log").read_bytes()
    assert b"{'k': '\n'}\n" in raw and b"{'k': '\x1b'}\n" in raw
    assert (root / "non-delegating-raw.log").read_bytes() == (
        b"{'k': '\n'}\n{'k': '\x1b'}\n{'k': '\n'}\n{'k': '\x1b'}\n{'k': '\n'}\n" * 2
        + b"{'k': '\n'}\n" * 2
    )
    assert b"https://***@host/repo" in result.stderr, result
    assert b"secret-url-token" not in result.stderr, result
    assert b"secret-url-token" in (root / "credential-raw.log").read_bytes()
    for fragment in json.loads((root / "snapshots.json").read_text()):
        assert fragment.encode() in result.stderr, result
    assert b"secret-not-for-terminal" not in result.stderr, result
    assert b"STALE:" not in result.stderr and b"--- Logging error ---" not in result.stderr, result
    assert not any(control in result.stderr for control in (b"\r", b"\t", b"\x1b")), result
    assert "\u202e".encode() not in result.stderr, result

    script = root / "embedded-snapshot-state.py"
    script.write_text(
        "import functools, gc, logging, traceback, unittest.mock, weakref\n"
        + "import click, click.testing\nfrom pivot import cli\n"
        + terminal_probe.PROBE_GROUP
        + probe_helpers.FIELD_SOURCE
        + textwrap.dedent(
            r"""
            previous_init = traceback.TracebackException.__init__
            previous_get_message = logging.LogRecord.getMessage
            previous_formatter_format = logging.Formatter.format
            previous_format_message = logging.Formatter.formatMessage
            for arg, visible in ((10, '\\x0a'), (27, '\\x1b'), ('\n', '\\x0a'), ('\x1b', '\\x1b')):
                original = logging.LogRecord('standalone', logging.WARNING, 'source.py', 1,
                                             {'k': '%c'}, (arg,), None)
                before = original.__dict__.copy()
                rendered = cli._SafeFormatter('%(message)s').format(original)
                assert rendered == "{'k': '" + visible + "'}"
                assert not any(c in rendered for c in ('\n', '\x1b'))
                assert original.__dict__ == before
                assert logging.LogRecord.getMessage is previous_get_message
                assert logging.Formatter.format is previous_formatter_format
                assert logging.Formatter.formatMessage is previous_format_message
            for message, supplied, fmt, visible in (
                ({'k': '%c'}, ('\n',), '{args[0]}|{message}', '\\x0a'),
                ({'k': '%c'}, ('\x1b',), '{args[0]}|{message}', '\\x1b'),
                ({'k': '%(ch)c'}, ({'ch': '\n'},), '{args[ch]}|{message}', '\\x0a'),
            ):
                original = logging.LogRecord(
                    'standalone', logging.WARNING, 'source.py', 1, message, supplied, None
                )
                before = original.__dict__.copy()
                rendered = cli._SafeFormatter(fmt, style='{').format(original)
                assert rendered == visible + "|{'k': '" + visible + "'}"
                assert not any(c in rendered for c in ('\n', '\x1b'))
                assert original.__dict__ == before
                assert logging.LogRecord.getMessage is previous_get_message
                assert logging.Formatter.format is previous_formatter_format
                assert logging.Formatter.formatMessage is previous_format_message
            mapped_char = logging.LogRecord(
                'standalone', logging.WARNING, 'source.py', 1, {'k': '%(ch)c'}, ({'ch': '\n'},), None
            )
            mapped_before = mapped_char.__dict__.copy()
            assert cli._SafeFormatter('%(message)s').format(mapped_char) == "{'k': '\\x0a'}"
            assert mapped_char.__dict__ == mapped_before
            bad_char = logging.LogRecord(
                'standalone', logging.WARNING, 'source.py', 1, {'k': '%c'}, ('ab',), None
            )
            bad_before = bad_char.__dict__.copy()
            try:
                cli._SafeFormatter('%(message)s').format(bad_char)
            except TypeError:
                pass
            else:
                raise AssertionError('expected TypeError for multi-character %c argument')
            assert bad_char.__dict__ == bad_before

            class StandaloneFactoryRecord(logging.LogRecord):
                calls = 0

                def getMessage(self):
                    StandaloneFactoryRecord.calls += 1
                    return 'factory:' + super().getMessage()

            factory_record = StandaloneFactoryRecord(
                'standalone', logging.WARNING, 'source.py', 1, {'event': 'plain'}, (), None
            )
            factory_before = factory_record.__dict__.copy()
            assert (
                cli._SafeFormatter('%(message)s').format(factory_record)
                == "factory:{'event': 'plain'}"
            )
            assert StandaloneFactoryRecord.calls == 1
            assert factory_record.__dict__ == factory_before
            factory_char = StandaloneFactoryRecord(
                'standalone', logging.WARNING, 'source.py', 1, {'k': '%c'}, ('\n',), None
            )
            factory_char_before = factory_char.__dict__.copy()
            assert cli._SafeFormatter('%(message)s').format(factory_char) == "factory:{'k': '\\x0a'}"
            assert StandaloneFactoryRecord.calls == 2
            assert factory_char.__dict__ == factory_char_before
            factory_mapped = StandaloneFactoryRecord(
                'standalone', logging.WARNING, 'source.py', 1, {'k': '%(ch)c'}, ({'ch': '\n'},), None
            )
            factory_mapped_before = factory_mapped.__dict__.copy()
            assert cli._SafeFormatter('%(message)s').format(factory_mapped) == "factory:{'k': '\\x0a'}"
            assert StandaloneFactoryRecord.calls == 3

            def _helper_transient_ref():
                class TransientFactoryRecord(logging.LogRecord):
                    def getMessage(self):
                        return str(self.msg) % self.args if self.args else str(self.msg)

                record = TransientFactoryRecord(
                    'standalone', logging.WARNING, 'source.py', 1, {'k': '%c'}, ('\n',), None
                )
                assert cli._SafeFormatter('%(message)s').format(record) == "{'k': '\\x0a'}"
                return weakref.ref(TransientFactoryRecord)

            transient_ref = _helper_transient_ref()
            gc.collect()
            assert transient_ref() is None
            assert factory_mapped.__dict__ == factory_mapped_before
            assert logging.Formatter.format is previous_formatter_format
            calls = []

            def _helper_prior(self, *args, **kwargs):
                calls.append((args, kwargs))
                previous_init(self, *args, **kwargs)
                self.host_marker = 'preserved'

            logger = logging.getLogger('embedded-snapshot')
            logger.propagate = False
            logger.setLevel(logging.WARNING)
            terminal = cli._StderrHandler()

            class SnapshotFormatter(logging.Formatter):
                def format(self, record):
                    snapshot = traceback.TracebackException(*record.exc_info)
                    assert snapshot.host_marker == 'preserved'
                    assert str(snapshot) == VISIBLE
                    if record.msg == 'formatter-failure':
                        raise ValueError(RAW)
                    return 'HOST:' + ''.join(snapshot.format()).rstrip('\n')

            terminal.setFormatter(SnapshotFormatter())
            logger.handlers[:] = [terminal]
            group = ProbeGroup(name='embedded-snapshot')

            def _helper_command(outcome):
                before = traceback.TracebackException.__init__
                before_get_message = logging.LogRecord.getMessage
                assert logging.Formatter.format is previous_formatter_format
                before_format_message = logging.Formatter.formatMessage
                logger.warning(outcome, exc_info=(ValueError, ValueError(RAW), None))
                assert str(traceback.TracebackException.from_exception(ValueError(RAW))) == RAW
                if outcome != 'nested':
                    group.main(args=['nested'], prog_name='embedded-snapshot', standalone_mode=False)
                    assert traceback.TracebackException.__init__ is before
                    assert logging.LogRecord.getMessage is before_get_message
                    assert logging.Formatter.format is previous_formatter_format
                    assert logging.Formatter.formatMessage is before_format_message
                if outcome == 'callback-failure':
                    raise RuntimeError('callback failed')

            for outcome in ('success', 'nested', 'callback-failure', 'formatter-failure'):
                group.add_command(click.Command(
                    outcome, callback=functools.partial(_helper_command, outcome)
                ))
            previous_handlers, previous_level = logger.handlers, logger.level
            with unittest.mock.patch.object(traceback.TracebackException, '__init__', _helper_prior):
                for outcome in ('success', 'callback-failure', 'formatter-failure'):
                    result = click.testing.CliRunner().invoke(group, [outcome])
                    assert result.exit_code == (1 if outcome == 'callback-failure' else 0), result
                    assert 'HOST:ValueError: ' + VISIBLE + '\n' in result.stderr, result
                    if outcome == 'formatter-failure':
                        assert '--- Logging error ---\n' in result.stderr, result
                        assert 'ValueError: ' + VISIBLE + '\n' in result.stderr, result
                    assert not any(c in result.stderr for c in ('\r', '\t', '\x1b', '\u202e'))
                    assert traceback.TracebackException.__init__ is _helper_prior
                    assert logging.LogRecord.getMessage is previous_get_message
                    assert logging.Formatter.format is previous_formatter_format
                    assert logging.Formatter.formatMessage is previous_format_message
                    assert logger.handlers is previous_handlers and logger.level == previous_level
                    assert logger.handlers == [terminal]
                    snapshot = traceback.TracebackException.from_exception(ValueError(RAW))
                    assert snapshot.host_marker == 'preserved' and str(snapshot) == RAW
            assert traceback.TracebackException.__init__ is previous_init
            assert logging.LogRecord.getMessage is previous_get_message
            assert logging.Formatter.format is previous_formatter_format
            assert logging.Formatter.formatMessage is previous_format_message
            assert str(traceback.TracebackException.from_exception(ValueError(RAW))) == RAW
            assert calls
            print('embedded snapshot state restored')
            """
        )
    )
    embedded = probe.run(
        root, str(script), executable=probe.python, extra_env={"PYTHONPATH": path} if path else None
    )
    assert embedded == terminal_probe.Capture(0, b"embedded snapshot state restored\n", b""), (
        embedded
    )
