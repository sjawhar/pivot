from __future__ import annotations

import concurrent.futures
import copy
import io
import json
import logging
import pathlib
import pickle
import queue
import sys
from typing import TYPE_CHECKING, Any, cast, override

import anyio
import pytest
import rich.console

from pivot import cli, display, exceptions, run_history
from pivot.cli import _run_common, console
from pivot.engine import agent_rpc, engine, sinks
from pivot.engine import types as engine_types
from pivot.executor import worker
from pivot.storage import restore, state
from pivot.types import StageExplanation, StageResult, StageStatus, TransferResult, TransferSummary
from tests import helpers
from tests.cli import terminal_cases as cases
from tests.cli import terminal_probe

if TYPE_CHECKING:
    from collections.abc import Mapping


def _helper_fixture() -> dict[str, Any]:
    path = pathlib.Path(__file__).parents[1] / "fixtures/raw_reason_guard.json"
    return json.loads(path.read_text())


def _helper_probe(tmp_path: pathlib.Path) -> terminal_probe.Probe:
    return terminal_probe.Probe(
        helpers.PIVOT,
        tmp_path / "probe",
        tmp_path / "evidence.json",
        env=helpers.cli_env(tmp_path / "home"),
    )


@pytest.mark.parametrize("row", cases.MESSAGE_CASES, ids=lambda row: row.id)
def test_terminal_message_contract(row: cases.MessageCase) -> None:
    original = row.raw
    assert display.safe_message(row.raw) == row.terminal
    assert display.safe_message(row.raw) == row.terminal
    assert row.raw == original
    assert json.loads(display.to_json({"nested": [row.raw]})) == {"nested": [original]}


@pytest.mark.parametrize("row", cases.LAYOUT_CASES, ids=lambda row: "M1-" + row.id)
def test_terminal_message_layout(tmp_path: pathlib.Path, row: cases.LayoutCase) -> None:
    terminal_probe.layout_case(_helper_probe(tmp_path), row)


@pytest.mark.parametrize("row", cases.DIAGNOSTIC_CASES, ids=lambda row: row[0])
def test_terminal_error_fragments(
    tmp_path: pathlib.Path,
    row: tuple[str, tuple[str, ...], tuple[bytes, ...]],
) -> None:
    terminal_probe.diagnostic_case(_helper_probe(tmp_path), row)


@pytest.mark.parametrize(
    ("label", "raised", "expected"),
    [
        ("E3-library", "ValueError(field)", cases.VISIBLE_FRAGMENT),
        ("E3-os-error", "OSError(field)", cases.VISIBLE_FRAGMENT),
    ],
    ids=lambda value: value if isinstance(value, str) and value.startswith("E") else None,
)
def test_terminal_discovery_error_fragments(
    tmp_path: pathlib.Path,
    label: str,
    raised: str,
    expected: str,
) -> None:
    probe = _helper_probe(tmp_path)
    root = probe.project(label)
    (root / "pipeline.py").write_text(
        "from pivot import exceptions\n" + f"field = {cases.FRAGMENT!r}\nraise {raised}\n"
    )
    result = probe.run(root, "list")
    assert result.status == 1, result
    assert result.stdout == b"", result
    assert expected.encode() in result.stderr, result
    assert b"\nb\r" not in result.stderr, result


def _helper_record(
    message: object,
    args: tuple[object, ...] | Mapping[str, object] | None = (),
) -> logging.LogRecord:
    return logging.LogRecord("terminal.guard", logging.WARNING, "plain.py", 17, message, args, None)


@pytest.mark.parametrize(
    ("message", "arguments", "expected"),
    [
        ("value=%s", (cases.FRAGMENT,), "value=" + cases.VISIBLE_FRAGMENT),
        ("value=%r", ("a\nb",), "value='a\\nb'"),
        (
            "value=%(path)s count=%(count)04d",
            {"path": "a\nb", "count": 7},
            "value=a\\x0ab count=0007",
        ),
        ("%.3s %8.2f", ("a\nbcd", 2.5), "a\\x0ab     2.50"),
        ("", (), ""),
        ("plain %d", (7,), "plain 7"),
    ],
    ids=("L1-positional", "L1-repr", "L1-mapping", "L1-format", "L1-empty", "L1-numeric"),
)
def test_terminal_log_fragments(
    message: str,
    arguments: tuple[object, ...] | Mapping[str, object] | None,
    expected: str,
) -> None:
    record = _helper_record(message, arguments)
    before = record.__dict__.copy()
    formatter = cli._SafeFormatter("%(message)s")
    assert formatter.format(record) == expected
    assert formatter.format(record) == expected
    assert record.__dict__ == before
    assert record.msg is message
    assert record.args is arguments


def test_terminal_composed_log_keeps_layout_and_raw_record() -> None:
    reason = exceptions.TrackedFileMissingError([cases.FRAGMENT]).args[0]
    record = _helper_record(reason)
    before = record.__dict__.copy()
    fixture = _helper_fixture()
    assert cli._SafeFormatter("%(message)s").format(record) == fixture["terminal"]
    assert record.__dict__ == before
    assert logging.Formatter("%(message)s").format(record) == fixture["raw"]


def _helper_exception() -> Exception:
    try:
        raise ValueError(cases.FRAGMENT)
    except ValueError as cause:
        outer = RuntimeError("outer\nforged")
        outer.add_note("note\nforged\x1b")
        outer.__cause__ = cause
        return outer


@pytest.mark.parametrize(
    "case", ("L3-exc-info", "L3-group", "L4-exc-text", "L5-stack", "L6-repeat")
)
def test_terminal_traceback_fragments(case: str) -> None:
    record = _helper_record("failed")
    if case in {"L3-exc-info", "L3-group", "L6-repeat"}:
        error = _helper_exception()
        if case == "L3-group":
            error = ExceptionGroup("group\nforged", [error, ValueError("leaf\tforged")])
        record.exc_info = (type(error), error, error.__traceback__)
        record.exc_text = "cached\nraw\x1b"
    elif case == "L4-exc-text":
        record.exc_text = "cached\nraw\x1b"
    else:
        record.stack_info = "stack\nraw\x1b"
    before = record.__dict__.copy()
    formatter = cli._SafeFormatter("%(message)s")
    shown = formatter.format(record)
    assert formatter.format(record) == shown
    assert record.__dict__ == before
    assert "\x1b" not in shown, repr(shown)
    if case == "L4-exc-text":
        assert shown == "failed\ncached\\x0araw\\x1b"
    elif case == "L5-stack":
        assert shown == "failed\nstack\\x0araw\\x1b"
    else:
        assert "RuntimeError: outer\\x0aforged" in shown, repr(shown)
        assert "note\\x0aforged\\x1b" in shown, repr(shown)
        assert "ValueError: " + cases.VISIBLE_FRAGMENT in shown, repr(shown)
        assert "\nforged" not in shown
        assert "cached" not in shown


def test_terminal_traceback_escapes_frame_and_source_fields() -> None:
    namespace: dict[str, object] = {}
    try:
        exec(compile("raise ValueError('bad\\nfield')", "source\nforged\x1b.py", "exec"), namespace)
    except ValueError:
        info = sys.exc_info()
    else:
        raise AssertionError("the frame fixture did not raise")
    record = _helper_record("failed")
    record.exc_info = info
    before = record.__dict__.copy()
    shown = cli._SafeFormatter("%(message)s").format(record)
    assert "source\\x0aforged\\x1b.py" in shown, repr(shown)
    assert shown.endswith("ValueError: bad\\x0afield"), repr(shown)
    assert "\nforged" not in shown
    assert record.__dict__ == before


def test_terminal_warning_fragments(tmp_path: pathlib.Path) -> None:
    terminal_probe.warning_case(_helper_probe(tmp_path))


def _helper_event(reason: str) -> engine_types.StageCompleted:
    return engine_types.StageCompleted(
        type="stage_completed",
        stage="demo/fail",
        status=StageStatus.FAILED,
        reason=reason,
        display_reason=reason,
        duration_ms=12.5,
        index=1,
        total=1,
        input_hash=None,
    )


def _helper_worker_project(probe: terminal_probe.Probe) -> pathlib.Path:
    fixture = _helper_fixture()
    root = probe.project("shared-reason")
    (root / "pipeline.py").write_text(
        "import pivot\nfrom pivot import exceptions\n"
        + "@pivot.stage\ndef fail() -> str:\n"
        + f"    raise exceptions.TrackedFileMissingError([{fixture['outside']!r}])\n"
        + "with pivot.Pipeline('demo') as pipeline:\n    fail()\n"
    )
    return root


@pytest.mark.parametrize(
    "case", ("S1-plain-cli", "S2-worker-and-record", "S3-json-jsonl-rpc", "S4-rich-baseline")
)
def test_shared_reason_preservation(tmp_path: pathlib.Path, case: str) -> None:
    fixture = _helper_fixture()
    error = exceptions.TrackedFileMissingError([fixture["outside"]])
    raw = error.args[0]
    assert raw == fixture["raw"]
    if case == "S1-plain-cli":
        assert display.safe_message(raw) == fixture["terminal"]
        probe = _helper_probe(tmp_path)
        root = probe.project("shared-plain")
        script = root / "reason.py"
        script.write_text(
            "import click\nfrom pivot import cli, exceptions\n"
            + f"reason = exceptions.TrackedFileMissingError([{fixture['outside']!r}]).args[0]\n"
            + "def fail():\n    raise click.ClickException(reason)\n"
            + "group = cli.PivotGroup(name='pivot')\n"
            + "group.add_command(click.Command('fail', callback=fail))\n"
            + "group.main(args=['fail'], prog_name='pivot')\n"
        )
        result = probe.run(root, str(script), executable=probe.python)
        assert result == terminal_probe.Capture(
            1, b"", ("Error: " + fixture["terminal"] + "\n").encode()
        ), result
    elif case == "S2-worker-and-record":
        probe = _helper_probe(tmp_path)
        root = _helper_worker_project(probe)
        result = probe.run(root, "repro", "--jsonl")
        assert result.status == 1, result
        records = [json.loads(line) for line in result.stdout.split(b"\n") if line]
        reasons = [record["reason"] for record in records if record["type"] == "stage_complete"]
        assert reasons == [fixture["raw"]], records
        history = probe.run(root, "history", "--json")
        assert history.status == 0, history
        runs = json.loads(history.stdout)
        assert len(runs) == 1, runs
        assert runs[0]["stages"]["demo/fail"]["reason"] == fixture["raw"]
        show = probe.run(root, "show", "--json")
        assert show.status == 0, show
        assert json.loads(show.stdout)["stages"]["demo/fail"]["reason"] == fixture["raw"]
    elif case == "S3-json-jsonl-rpc":
        assert display.to_json(raw) == fixture["json_raw"]
        records = list[dict[str, object]]()
        event = _helper_event(raw)
        anyio.run(_run_common.JsonlSink(records.append).handle, event)
        assert json.loads(display.to_json(records))[0]["reason"] == fixture["raw"]
        reply = anyio.run(_helper_rpc_reason, tmp_path / "shared.sock", raw)
        assert reply["result"]["events"][0]["event"]["reason"] == fixture["raw"]
        assert reply["result"]["events"][0]["event"]["display_reason"] == fixture["raw"]
        assert event["reason"] == fixture["raw"]
    else:
        detail = sinks._format_error_detail(raw, total=1)
        assert [line.plain for line in detail] == fixture["rich_detail_plain"]
        assert all(
            any(span.style == "dim red" for span in line.spans)
            for line in detail
            if line.plain.strip()
        )
        output = io.StringIO()
        sink = sinks.StaticConsoleSink(
            console=rich.console.Console(file=output, width=1000, color_system=None)
        )
        anyio.run(sink.handle, _helper_event(raw))
        anyio.run(sink.close)
        lines = output.getvalue().split("\n")
        assert lines[-6:-1] == [
            "          The following tracked files are missing:",
            "            - a",
            r"          b\x0dc\x09d\x1b[31mRED\u202e",
            "          ",
            "          These files are tracked by Pivot but don't exist on disk.",
        ], repr(output.getvalue())


@pytest.mark.parametrize(
    "case",
    (
        "R1-exception",
        "R2-pickle",
        "R3-stage-result",
        "R4-events",
        "R5-jsonl",
        "R6-rpc",
        "R7-history",
        "R8-transfer",
        "R9-record-identity",
    ),
)
def test_diagnostic_raw_readers(tmp_path: pathlib.Path, case: str) -> None:
    fixture = _helper_fixture()
    error = exceptions.TrackedFileMissingError([fixture["outside"]])
    reason = error.args[0]
    if case == "R1-exception":
        assert str(error) == fixture["raw"]
        assert exceptions.describe_error(error) == fixture["raw"]
        assert error.__reduce__()[1][0] == [fixture["outside"]]
    elif case == "R2-pickle":
        roundtrip = pickle.loads(pickle.dumps(error))
        assert str(roundtrip) == fixture["raw"]
        assert display.safe_message(roundtrip.args[0]) == fixture["terminal"]
        assert roundtrip.__reduce__()[1] == error.__reduce__()[1]
    elif case == "R3-stage-result":
        result = StageResult(
            status=StageStatus.FAILED,
            reason=reason,
            display_reason=reason,
            input_hash=None,
            output_lines=[],
        )
        restored = pickle.loads(pickle.dumps(result))
        assert restored == result
        assert restored["reason"] == fixture["raw"]
        assert display.safe_message(restored["reason"]) == fixture["terminal"]
    elif case == "R4-events":
        event = _helper_event(reason)
        snapshot = copy.deepcopy(event)
        buffer = agent_rpc.EventBuffer()
        buffer.handle_sync(event)
        assert buffer.events_since(0)["events"][0]["event"]["reason"] == fixture["raw"]
        assert event == snapshot
        raw_queue = queue.Queue[Any]()
        handler = worker._QueueLoggingHandler("demo/fail", cast("Any", raw_queue))
        handler.emit(_helper_record(reason))
        message = raw_queue.get_nowait()
        assert message["line"] == "WARNING: " + fixture["raw"]
        assert message["stage"] == "demo/fail"
    elif case == "R5-jsonl":
        records = list[dict[str, object]]()
        anyio.run(_run_common.JsonlSink(records.append).handle, _helper_event(reason))
        assert json.loads(display.to_json(records))[0]["reason"] == fixture["raw"]
    elif case == "R6-rpc":
        reply = anyio.run(_helper_rpc_reason, tmp_path / "reader.sock", reason)
        assert reply["result"]["events"][0]["event"]["reason"] == fixture["raw"]
    elif case == "R7-history":
        manifest = run_history.RunManifest(
            run_id="20260101_000000_guard001",
            started_at="2026-01-01T00:00:00",
            ended_at="2026-01-01T00:00:01",
            targeted_stages=["demo/fail"],
            execution_order=["demo/fail"],
            stages={
                "demo/fail": run_history.StageRunRecord(
                    input_hash=None,
                    status=StageStatus.FAILED,
                    reason=reason,
                    duration_ms=1000,
                )
            },
        )
        directory = tmp_path / "state"
        directory.mkdir()
        with state.StateDB(directory) as db:
            db.write_run(manifest)
            assert db.read_run(manifest["run_id"]) == manifest
        restored = run_history.deserialize_run_manifest(run_history.serialize_to_bytes(manifest))
        assert restored["stages"]["demo/fail"]["reason"] == fixture["raw"]
    elif case == "R8-transfer":
        result = TransferResult(hash="0123456789abcdef", success=False, error=reason)
        assert "error" in result
        summary = TransferSummary(transferred=0, skipped=0, failed=1, errors=[result["error"]])
        before = pickle.dumps(summary)
        assert json.loads(display.to_json(summary))["errors"] == [fixture["raw"]]
        assert pickle.dumps(summary) == before
        assert restore._reason(exceptions.PivotError(reason)) == fixture["raw"]
    else:
        first = _helper_record(reason)
        second = _helper_record(fixture["terminal"])
        first_key = _run_common._record_key(first)
        second_key = _run_common._record_key(second)
        assert first_key != second_key
        before = first.__dict__.copy()
        cli._SafeFormatter().format(first)
        assert _run_common._record_key(first) == first_key
        assert first.__dict__ == before


@pytest.mark.parametrize("reader", ("status", "list", "metrics", "params", "gc", "check-ignore"))
def test_terminal_json_is_unchanged(tmp_path: pathlib.Path, reader: str) -> None:
    probe = _helper_probe(tmp_path)
    root = probe.project("json-" + reader)
    name = cases.HOSTILE_NAME
    if reader == "metrics":
        (root / "plain.txt").write_text("input")
        (root / "pipeline.py").write_text(terminal_probe.pipeline_code("plain.txt"))
        filename = name + ".json"
        (root / filename).write_text(json.dumps({name: 1}))
        result = probe.run(root, "metrics", "show", filename, "--json")
        assert result.status == 0, result
        assert json.loads(result.stdout) == {filename: {name: 1}}
    elif reader == "gc":
        terminal_probe.write_config(probe, root, {"cache": {"dir": name}})
        result = probe.run(root, "gc", "--json", "--dry-run")
        assert result.status == 0, result
        assert json.loads(result.stdout)["cache"] == str(root / name)
    elif reader == "check-ignore":
        (root / ".pivotignore").write_text("*\n")
        result = probe.run(root, "check-ignore", name, "--json")
        assert result.status == 0, result
        assert [entry["path"] for entry in json.loads(result.stdout)] == [name]
    else:
        (root / name).write_text("input")
        (root / "pipeline.py").write_text(terminal_probe.pipeline_code(name))
        tracked = probe.run(root, "track", name)
        assert tracked.status == 0, tracked
        command = ("params", "show", "--json") if reader == "params" else (reader, "--json")
        result = probe.run(root, *command)
        assert result.status == 0, result
        document = json.loads(result.stdout)
        if reader == "params":
            assert document == {"demo/read": {"value": name}}
        elif reader == "list":
            assert document["stages"][0]["deps"] == [name], document
        else:
            assert [entry["path"] for entry in document["tracked_files"]] == [name], document
    assert b"\x1b" not in result.stdout
    assert b"\\u001b" in result.stdout, result
    assert b"\\u202e" in result.stdout, result


@pytest.mark.parametrize("row", cases.OUTPUT_CASES, ids=lambda row: row.id)
def test_terminal_plain_text_is_unchanged(tmp_path: pathlib.Path, row: cases.OutputCase) -> None:
    terminal_probe.output_case(_helper_probe(tmp_path), row, "plain.txt", "plain.txt")


@pytest.mark.parametrize("owner", cases.COMMAND_LAYOUT_CASES, ids=lambda value: "M1-" + value)
def test_terminal_command_message_layout(tmp_path: pathlib.Path, owner: str) -> None:
    probe = _helper_probe(tmp_path)
    root = probe.project("command-layout")
    field, visible = cases.FRAGMENT, cases.VISIBLE_FRAGMENT
    if owner == "cli.track._track_single_path":
        output_dir = root / "data/demo/produce"
        output_dir.mkdir(parents=True)
        tracked_file = output_dir / (field + ".txt")
        tracked_file.write_bytes(b"value\n")
        rel = f"data/demo/produce/{field}.txt"
        rel_visible = f"data/demo/produce/{visible}.txt"
        assert probe.run(root, "track", rel).status == 0
        (root / "pipeline.py").write_text(
            "from typing import Annotated\nimport pivot\n@pivot.stage\n"
            + "def produce() -> Annotated[dict[str, str], pivot.directory]:\n    return {}\n"
            + "with pivot.Pipeline('demo') as pipeline:\n    produce()\n"
        )
        (root / ".gitignore").write_text("*.pvt\n")
        result = probe.run(root, "track", "--force", rel)
        assert result.status == 0, result
        expected = (
            f"Warning: '{rel_visible}' is tracked inside a stage output: "
            + "it is inside output 'data/demo/produce' of stage 'demo/produce'. Move it and "
            + "its .pvt sidecar outside every stage output (for example under data/raw/); "
            + "until then Pivot refuses to replace that output.\n"
            + f"Warning: git ignores {rel_visible}.pvt; commit it "
            + "with the data path's other tracking files (un-ignore them, or `git add -f`)\n"
        )
        assert result.stderr.endswith(expected.encode()), result
        assert tracked_file.read_bytes() == b"value\n"
        (root / "real").mkdir()
        (root / "real/link.txt").write_bytes(b"link\n")
        (root / field).symlink_to(root / "real", target_is_directory=True)
        link_result = probe.run(root, "track", field + "/link.txt")
        assert link_result.status == 0, link_result
        assert link_result.stderr.endswith(
            (
                f"Warning: '{visible}/link.txt' is inside a symlinked directory. "
                + "Tracked path may not be portable across environments.\n"
            ).encode()
        ), link_result
    elif owner == "cli.repro.repro":
        (root / "plain.txt").write_text("input")
        (root / "pipeline.py").write_text(terminal_probe.pipeline_code("plain.txt"))
        result = probe.run(root, "repro", "--dry-run", field)
        assert result.status == 1, result
        expected = (
            f"Error: Unknown target(s): '{visible}'\n"
            "  Targets can be stage names or output file paths.\n"
            "  Available stages: demo/read\n"
            "  Run 'pivot list' to see all stages.\n"
        )
        assert result.stderr.endswith(expected.encode()), result
        assert result.stdout == b"", result
    else:
        raw_file = root / "raw.json"
        script = root / "checkout-layout.py"
        script.write_text(
            "import asyncio, json, pathlib\nimport click\nfrom pivot import cli, types\n"
            + "from pivot.cli import checkout\nfrom pivot.storage import cache\n"
            + f"field = {field!r}\n"
            + "paths = [pathlib.Path(field).absolute(), pathlib.Path('other').absolute()]\n"
            + "for path in paths:\n    path.write_bytes(b'changed')\n"
            + "files = {str(path): checkout.Expected(types.FileHash(hash='0123456789abcdef')) for path in paths}\n"
            + "targets = checkout._restore_targets(files, {}, {}, checkout.CheckoutBehavior.ERROR)\n"
            + "async def restored():\n"
            + "    return await checkout._checkout_files_async(files, pathlib.Path('.pivot/cache/files'), [cache.CheckoutMode.COPY], checkout.CheckoutBehavior.ERROR, targets=targets)\n"
            + "try:\n    asyncio.run(restored())\n"
            + "except click.ClickException as error:\n    message = error.message\n"
            + "else:\n    raise AssertionError('checkout accepted different bytes')\n"
            + f"pathlib.Path({str(raw_file)!r}).write_text(json.dumps(message))\n"
            + "def diagnostic():\n    raise click.ClickException(message)\n"
            + "group = cli.PivotGroup(name='pivot')\n"
            + "group.add_command(click.Command('diagnostic', callback=diagnostic))\n"
            + "group.main(args=['diagnostic'], prog_name='pivot')\n"
        )
        result = probe.run(root, str(script), executable=probe.python)
        assert result.status == 1, result
        raw = json.loads(raw_file.read_text())
        suffix = " already exists with different content. Use --force to overwrite or --only-missing to skip existing files."
        raw_messages = [f"'{field}'" + suffix, "'other'" + suffix]
        assert raw in ("\n".join(raw_messages), "\n".join(reversed(raw_messages))), raw
        expected = raw.replace(field, visible)
        assert result.stderr == ("Error: " + expected + "\n").encode(), result
        assert (root / field).read_bytes() == b"changed"
        assert (root / "other").read_bytes() == b"changed"


async def _helper_rpc_reason(socket_path: pathlib.Path, reason: str) -> dict[str, Any]:
    buffer = agent_rpc.EventBuffer()
    buffer.handle_sync(_helper_event(reason))
    handler = agent_rpc.AgentRpcHandler(engine=engine.Engine(), event_buffer=buffer)
    source = agent_rpc.AgentRpcSource(socket_path=socket_path, handler=handler)
    send, receive = anyio.create_memory_object_stream[engine_types.InputEvent](1)
    reply: dict[str, Any] | None = None
    async with send, receive, anyio.create_task_group() as group:
        group.start_soon(source.run, send)
        try:
            await helpers.wait_for_socket(socket_path)
            async with await anyio.connect_unix(socket_path) as connection:
                await connection.send(
                    b'{"jsonrpc":"2.0","method":"events_since","params":{"version":0},"id":1}\n'
                )
                wire = bytearray()
                with anyio.fail_after(10):
                    while b"\n" not in wire:
                        wire.extend(await connection.receive(65536))
                reply = json.loads(wire)
        finally:
            group.cancel_scope.cancel()
    assert reply is not None
    return reply


class _ConvertedText:
    @override
    def __str__(self) -> str:
        return "a\nb"

    @override
    def __repr__(self) -> str:
        return "<a\nb>"


class _FailedConversion:
    @override
    def __str__(self) -> str:
        raise ValueError("conversion failed")


@pytest.mark.parametrize(
    ("template", "value", "expected"),
    [
        ("%s", _ConvertedText(), r"a\x0ab"),
        ("%r", _ConvertedText(), r"<a\x0ab>"),
        ("%08d", 7, "00000007"),
        ("%s", None, "None"),
    ],
    ids=("D4-custom-str", "D4-custom-repr", "D4-number", "D5-none"),
)
def test_terminal_message_existing_conversions(
    template: str,
    value: object,
    expected: str,
) -> None:
    record = _helper_record(template, (value,))
    assert cli._SafeFormatter("%(message)s").format(record) == expected


def test_terminal_message_failed_conversion_is_not_an_empty_success() -> None:
    record = _helper_record("%s", (_FailedConversion(),))
    before = record.__dict__.copy()
    with pytest.raises(ValueError, match="^conversion failed$"):
        cli._SafeFormatter("%(message)s").format(record)
    assert record.__dict__ == before


def test_terminal_message_empty_nested_list_and_missing_reason_keep_their_markers() -> None:
    output = io.StringIO()
    writer = console.Console(stream=output, color=False)
    writer.explain_stage(
        StageExplanation(
            stage_name="demo/read",
            will_run=False,
            is_forced=False,
            reason="",
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=[],
        )
    )
    assert output.getvalue() == "\nStage: demo/read\n  Status: SKIP\n"
    assert (
        exceptions.MultipleDependencyError([]).format_user_message()
        == "0 missing dependency error(s):"
    )
    assert (
        str(exceptions.TargetsLeftOutError({})) == "The run left out 0 targets for a missing input:"
    )


def test_terminal_json_keeps_control_and_literal_escape_keys_distinct() -> None:
    value = {"a\nb": ["a\nb", r"a\x0ab"], r"a\x0ab": {"reason": "a\nb"}}
    encoded = display.to_json(value)
    assert encoded == '{"a\\nb": ["a\\nb", "a\\\\x0ab"], "a\\\\x0ab": {"reason": "a\\nb"}}'
    assert json.loads(encoded) == value


def test_terminal_missing_tracked_tip_keeps_its_authored_lines(tmp_path: pathlib.Path) -> None:
    probe = _helper_probe(tmp_path)
    root = probe.project("tracked-tip")
    field = "a\tc\x1b[31mRED\u202e.txt"
    visible = r"a\x09c\x1b[31mRED\u202e.txt"
    (root / field).write_bytes(b"tracked\n")
    (root / "pipeline.py").write_text(terminal_probe.pipeline_code(field))
    tracked = probe.run(root, "track", field)
    assert tracked.status == 0, tracked
    (root / field).unlink()
    result = probe.run(root, "repro", "--dry-run")
    assert result.status == 1, result
    expected = (
        f"Error: Stage 'demo/read' depends on input '{visible}' "
        + f"(path {visible}), which does not exist\n\n"
        + "Tip: Ensure the file exists or is produced by another stage\n"
    )
    assert result.stderr.endswith(expected.encode()), result


def test_terminal_transfer_errors_keep_list_layout_and_raw_input(tmp_path: pathlib.Path) -> None:
    probe = _helper_probe(tmp_path)
    result = probe.python_code(
        probe.work,
        (
            "from pivot.cli import helpers\n"
            f"errors = [{cases.FRAGMENT!r}, 'other', 'hidden']\n"
            "before = errors.copy()\nhelpers.print_transfer_errors(errors, max_shown=2)\n"
            "assert errors == before\n"
        ),
    )
    assert result == terminal_probe.Capture(
        0,
        b"",
        (
            "  Error: "
            + cases.VISIBLE_FRAGMENT
            + "\n  Error: other\n"
            + "  ... and 1 more errors\n"
        ).encode(),
    ), result


def test_warning_formatter_scope_and_independent_processes(tmp_path: pathlib.Path) -> None:
    first = _helper_probe(tmp_path / "first")
    second = _helper_probe(tmp_path / "second")
    first_root = terminal_probe.warning_case(first)
    second_root = terminal_probe.warning_case(second)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first_run = pool.submit(first.run, first_root, "list")
        second_run = pool.submit(second.run, second_root, "list")
        for root, result in ((first_root, first_run.result()), (second_root, second_run.result())):
            expected = (
                f"Discovered {root}/pipeline.py\n"
                + "source\\x0aforged\\x1b.py:7: UserWarning: "
                + cases.VISIBLE_FRAGMENT
                + "\n"
            ).encode()
            assert result.status == 0, result
            assert result.stderr == expected, result
    script = first_root / "warning-scope.py"
    script.write_text(
        "import contextlib, io, warnings\nfrom pivot import cli\n"
        + "original = warnings.formatwarning\n"
        + "for invocation in range(2):\n"
        + "    output, diagnostic = io.StringIO(), io.StringIO()\n"
        + "    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(diagnostic):\n"
        + "        cli.cli.main(args=['list'], prog_name='pivot', standalone_mode=False)\n"
        + "    assert warnings.formatwarning is original, 'warning formatter escaped its invocation'\n"
        + f"    assert {cases.VISIBLE_FRAGMENT!r} in diagnostic.getvalue(), diagnostic.getvalue()\n"
        + "print('scope preserved')\n"
    )
    result = first.run(first_root, str(script), executable=first.python)
    assert result == terminal_probe.Capture(0, b"scope preserved\n", b""), result
