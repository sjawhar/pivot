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
import textwrap
from typing import TYPE_CHECKING, Any, cast, final

import anyio
import click
import click.testing
import pytest
import rich.console

from pivot import (
    cli,
    compose,
    decision_inputs,
    discovery,
    display,
    exceptions,
    expansion,
    fingerprint,
    run_history,
    status,
)
from pivot.cli import _run_common, console
from pivot.cli import status as status_cli
from pivot.engine import agent_rpc, engine, sinks
from pivot.engine import types as engine_types
from pivot.executor import worker
from pivot.storage import ownership, restore, state
from pivot.types import (
    ArtifactIdentity,
    StageExplanation,
    StageResult,
    StageStatus,
    TransferResult,
    TransferSummary,
)
from tests import helpers
from tests.cli import probe_helpers, terminal_probe
from tests.cli import terminal_cases as cases

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pytest_mock import MockerFixture


def _helper_fixture() -> dict[str, Any]:
    path = pathlib.Path(__file__).parents[1] / "fixtures/raw_reason_guard.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("row", cases.MESSAGE_CASES, ids=lambda row: row.id)
def test_terminal_message_contract(row: cases.MessageCase) -> None:
    original = row.raw
    assert display.terminal_message(row.raw) == row.terminal
    assert display.terminal_message(row.raw) == row.terminal
    assert row.raw == original
    assert json.loads(display.to_json({"nested": [row.raw]})) == {"nested": [original]}


@pytest.mark.parametrize("row", cases.LAYOUT_CASES, ids=lambda row: "M1-" + row.id)
def test_terminal_message_layout(
    terminal_probe_driver: terminal_probe.Probe, row: cases.LayoutCase
) -> None:
    terminal_probe.layout_case(terminal_probe_driver, row)


@pytest.mark.parametrize("row", cases.DIAGNOSTIC_CASES, ids=lambda row: row[0])
def test_terminal_error_fragments(
    terminal_probe_driver: terminal_probe.Probe,
    row: tuple[str, tuple[str, ...], tuple[bytes, ...]],
) -> None:
    terminal_probe.diagnostic_case(terminal_probe_driver, row)


@pytest.mark.parametrize(
    ("label", "raised", "expected"),
    [
        ("E3-library", "ValueError(field)", cases.VISIBLE_FRAGMENT),
        ("E3-os-error", "OSError(field)", cases.VISIBLE_FRAGMENT),
    ],
    ids=lambda value: value if isinstance(value, str) and value.startswith("E") else None,
)
def test_terminal_discovery_error_fragments(
    terminal_probe_driver: terminal_probe.Probe,
    label: str,
    raised: str,
    expected: str,
) -> None:
    probe = terminal_probe_driver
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


def _helper_ownership_error() -> exceptions.OutputOwnershipError:
    root = pathlib.Path("/project")
    replacement = ownership.stage_output(root / cases.FRAGMENT, "p/s")
    overlap = ownership.SidecarOverlap(
        tracked_path=root / cases.FRAGMENT / "tracked",
        pvt_path=root / cases.FRAGMENT / "tracked.pvt",
        replacement=replacement,
    )
    return ownership.ownership_error(root, [overlap])


_OWNERSHIP_TERMINAL = (
    "Refusing to replace a stage output that holds user-owned files:\n"
    + f"  - tracked path '{cases.VISIBLE_FRAGMENT}/tracked' (sidecar "
    + f"'{cases.VISIBLE_FRAGMENT}/tracked.pvt') is inside output '{cases.VISIBLE_FRAGMENT}' of "
    + "stage 'p/s'\n"
    + "Move each tracked path and its sidecar outside every stage output (for example under "
    + "data/raw/), then rerun."
)


@pytest.mark.parametrize(
    ("error", "terminal"),
    [
        pytest.param(
            lambda: exceptions.TrackedFileMissingError([cases.FRAGMENT]),
            _helper_fixture()["terminal"],
            id="M1-tracked-missing",
        ),
        pytest.param(_helper_ownership_error, _OWNERSHIP_TERMINAL, id="M1-ownership"),
    ],
)
def test_terminal_log_keeps_layout_of_a_composed_exception_argument(
    error: Callable[[], Exception], terminal: str
) -> None:
    """An exception whose message is composed, passed to a logger as a bare ``%s`` argument (as
    ``storage.cache`` logs a refusal; ``executor.commit`` passes the exception's
    ``display.text_of``, which shows the same), keeps its own line breaks; each outside value, in
    the template's other arguments and inside the message, is escaped."""
    raised = error()
    record = _helper_record("Keeping %s: %s", (cases.FRAGMENT, raised))
    before = record.__dict__.copy()
    shown = cli._SafeFormatter("%(message)s").format(record)
    assert shown == "Keeping " + cases.VISIBLE_FRAGMENT + ": " + terminal, repr(shown)
    assert record.__dict__ == before
    raw = logging.Formatter("%(message)s").format(record)
    assert raw == f"Keeping {cases.FRAGMENT}: {raised}"


@pytest.mark.parametrize(
    ("error_type", "template"),
    [
        (
            exceptions.PivotError,
            "cannot expand over the files of '{source}': {message}",
        ),
        (
            exceptions.ListingMissingError,
            "the listing of '{source}' is missing ({message}): `pivot pull` fetches it from a "
            + "remote that holds it, and `pivot repro --force demo/plan` writes it again",
        ),
    ],
    ids=("refused-instance", "missing-listing"),
)
def test_nested_mapping_refusal_keeps_layout_and_raw_reason(
    error_type: type[exceptions.PivotError], template: str
) -> None:
    fixture = _helper_fixture()
    original = exceptions.TrackedFileMissingError([fixture["outside"]])
    error = error_type(display.text_of(original))
    source = ArtifactIdentity("demo/plan", cases.FRAGMENT)
    reason = expansion.refusal_reason(source, error)
    raw = template.format(source="demo/plan:" + cases.FRAGMENT, message=fixture["raw"])
    shown = template.format(
        source="demo/plan:" + cases.VISIBLE_FRAGMENT, message=fixture["terminal"]
    )

    assert reason == raw
    assert display.terminal_message(reason) == shown
    assert str(error) == str(original) == fixture["raw"]
    assert json.loads(display.to_json({"reason": reason})) == {"reason": raw}
    restored = pickle.loads(pickle.dumps(reason))
    assert restored == raw
    assert display.terminal_message(restored) == shown

    result = expansion.empty_expansion()
    result["not_expanded"]["demo/cut"] = reason
    result["refused"].add("demo/cut")
    row = status.not_expanded_status(compose.Pipeline("demo"), result)[0]
    assert row["reason"] == "Not yet expanded: " + raw
    assert display.terminal_message(row["reason"]) == "Not yet expanded: " + shown
    output = io.StringIO()
    console.Console(stream=output, color=False).explain_row(
        console.ExplainRow(status_cli.NOT_EXPANDED_ROW, "demo/cut", row["reason"])
    )
    assert output.getvalue() == (
        "\nStage: demo/cut\n  Status: NOT YET EXPANDED\n  Reason: Not yet expanded: " + shown + "\n"
    )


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
        assert shown.startswith(_TRACEBACK_HEADS[case]), repr(shown)
        assert "Traceback (most recent call last):\n" in shown, repr(shown)
        assert "RuntimeError: outer\\x0aforged" in shown, repr(shown)
        assert "note\\x0aforged\\x1b" in shown, repr(shown)
        assert "ValueError: " + cases.VISIBLE_FRAGMENT in shown, repr(shown)
        assert "\nforged" not in shown
        assert "cached" not in shown


# How a formatted traceback begins after the record's message: Python's own line breaks, kept
_TRACEBACK_HEADS = {
    "L3-exc-info": "failed\nTraceback (most recent call last):\n",
    "L3-group": "failed\n  | ExceptionGroup: group\\x0aforged (2 sub-exceptions)\n  +-+",
    "L6-repeat": "failed\nTraceback (most recent call last):\n",
}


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
    assert shown.startswith("failed\nTraceback (most recent call last):\n"), repr(shown)
    assert "source\\x0aforged\\x1b.py" in shown, repr(shown)
    assert shown.endswith("ValueError: bad\\x0afield"), repr(shown)
    assert "\nforged" not in shown
    assert record.__dict__ == before


def test_terminal_warning_fragments(terminal_probe_driver: terminal_probe.Probe) -> None:
    terminal_probe.warning_case(terminal_probe_driver)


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
def test_shared_reason_preservation(
    tmp_path: pathlib.Path, terminal_probe_driver: terminal_probe.Probe, case: str
) -> None:
    fixture = _helper_fixture()
    error = exceptions.TrackedFileMissingError([fixture["outside"]])
    raw = error.args[0]
    assert raw == fixture["raw"]
    if case == "S1-plain-cli":
        assert display.terminal_message(raw) == fixture["terminal"]
        probe = terminal_probe_driver
        root = probe.project("shared-plain")
        script = root / "reason.py"
        script.write_text(
            "import click\nfrom pivot import cli, exceptions\n"
            + f"reason = exceptions.TrackedFileMissingError([{fixture['outside']!r}]).args[0]\n"
            + "def fail():\n    raise click.ClickException(reason)\n"
            + terminal_probe.PROBE_GROUP
            + "group = ProbeGroup(name='pivot')\n"
            + "group.add_command(click.Command('fail', callback=fail))\n"
            + "group.main(args=['fail'], prog_name='pivot')\n"
        )
        result = probe.run(root, str(script), executable=probe.python)
        assert result == terminal_probe.Capture(
            1, b"", ("Error: " + fixture["terminal"] + "\n").encode()
        ), result
    elif case == "S2-worker-and-record":
        probe = terminal_probe_driver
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
        assert display.terminal_message(roundtrip.args[0]) == fixture["terminal"]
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
        assert display.terminal_message(restored["reason"]) == fixture["terminal"]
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
def test_terminal_json_is_unchanged(
    terminal_probe_driver: terminal_probe.Probe, reader: str
) -> None:
    probe = terminal_probe_driver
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
def test_terminal_plain_text_is_unchanged(
    terminal_probe_driver: terminal_probe.Probe, row: cases.OutputCase
) -> None:
    terminal_probe.output_case(terminal_probe_driver, row, "plain.txt", "plain.txt")


@pytest.mark.parametrize("terminal", (False, True), ids=("pipe", "pty"))
def test_verify_tracked_directory_result_name_is_escaped(
    terminal_probe_driver: terminal_probe.Probe, terminal: bool
) -> None:
    """`cli.verify._output_text` escapes tracked result names, keeping JSON and files raw."""
    probe = terminal_probe_driver
    root = probe.project("verify-tracked-directory")
    (root / "plain.txt").write_text("input")
    (root / "pipeline.py").write_text(terminal_probe.pipeline_code("plain.txt"))
    reproduced = probe.run(root, "repro")
    assert reproduced.status == 0, reproduced

    name = "assets-" + cases.FRAGMENT + "\n  ✓ forged: passed\n"
    visible = "assets-" + cases.VISIBLE_FRAGMENT + r"\x0a  ✓ forged: passed\x0a"
    directory = root / name
    directory.mkdir()
    (directory / "a.txt").write_bytes(b"first member\n")
    (directory / "b.txt").write_bytes(b"second member\x00\xff\n")
    tracked = probe.run(root, "track", name)
    assert tracked.status == 0, tracked

    pvt_path = root / (name + ".pvt")
    listing_path = root / (name + ".pvt.listing")
    pvt_before = pvt_path.read_bytes()
    good_listing = listing_path.read_bytes()
    corrupt_listing = good_listing.splitlines(keepends=True)[0]
    assert corrupt_listing != good_listing
    listing_path.write_bytes(corrupt_listing)
    members_before = {member.name: member.read_bytes() for member in directory.iterdir()}

    verified = probe.run(root, "verify", terminal=terminal)
    assert verified.status == 1, verified
    lines = verified.stdout.splitlines()
    expected_row = f"  ✗ {visible}: failed".encode()
    assert lines.count(expected_row) == 1, verified
    assert "  ✓ demo/read: passed".encode() in lines, verified
    forged_row = "  ✓ forged: passed".encode()
    assert forged_row not in (verified.stdout + verified.stderr).splitlines(), verified

    serialized = probe.run(root, "verify", "--json", terminal=terminal)
    assert serialized.status == 1, serialized
    document = json.loads(serialized.stdout)
    assert document["passed"] is False, document
    failed_names = [row["name"] for row in document["stages"] if row["status"] == "failed"]
    assert failed_names == [name], document

    quiet = probe.run(root, "--quiet", "verify", terminal=terminal)
    assert quiet.status == 1, quiet
    assert quiet.stdout == quiet.stderr == b"", quiet
    assert pvt_path.read_bytes() == pvt_before
    assert listing_path.read_bytes() == corrupt_listing
    assert {member.name: member.read_bytes() for member in directory.iterdir()} == members_before


@pytest.mark.parametrize("owner", cases.COMMAND_LAYOUT_CASES, ids=lambda value: "M1-" + value)
def test_terminal_command_message_layout(
    terminal_probe_driver: terminal_probe.Probe, owner: str
) -> None:
    probe = terminal_probe_driver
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
            + "from pivot.cli import _checkout_restore, checkout\nfrom pivot.storage import cache\n"
            + f"field = {field!r}\n"
            + "paths = [pathlib.Path(field).absolute(), pathlib.Path('other').absolute()]\n"
            + "for path in paths:\n    path.write_bytes(b'changed')\n"
            + "files = {str(path): _checkout_restore.Expected(types.FileHash(hash='0123456789abcdef', isexec=False)) for path in paths}\n"
            + "targets = _checkout_restore._restore_targets(files, {}, {}, _checkout_restore.CheckoutBehavior.ERROR, cache_dir=pathlib.Path('.pivot/cache/files'))\n"
            + "async def restored():\n"
            + "    return await _checkout_restore._checkout_files_async(files, pathlib.Path('.pivot/cache/files'), [cache.CheckoutMode.COPY], _checkout_restore.CheckoutBehavior.ERROR, targets=targets)\n"
            + "outcomes = asyncio.run(restored())\n"
            + "try:\n    checkout._raise_failures(outcomes)\n"
            + "except click.ClickException as error:\n    message = error.message\n"
            + "else:\n    raise AssertionError('checkout accepted different bytes')\n"
            + f"pathlib.Path({str(raw_file)!r}).write_text(json.dumps(message))\n"
            + "def diagnostic():\n    raise click.ClickException(message)\n"
            + terminal_probe.PROBE_GROUP
            + "group = ProbeGroup(name='pivot')\n"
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


@pytest.mark.parametrize(
    ("template", "value", "expected"),
    [
        ("%s", helpers.MultilineText(), r"a\x0ab"),
        ("%r", helpers.MultilineText(), r"<a\x0ab>"),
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
    record = _helper_record("%s", (helpers.FailedConversion(),))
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


def test_terminal_missing_tracked_tip_keeps_its_authored_lines(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    probe = terminal_probe_driver
    root = probe.project("tracked-tip")
    field = "a\tc\x1b[31mRED\u202e.txt"
    visible = r"a\x09c\x1b[31mRED\u202e.txt"
    (root / field).write_bytes(b"tracked\n")
    (root / "pipeline.py").write_text(terminal_probe.pipeline_code(field))
    tracked = probe.run(root, "track", field)
    assert tracked.status == 0, tracked
    (root / field).unlink()
    predicted = probe.run(root, "repro", "--dry-run")
    ran = probe.run(root, "repro")
    assert (predicted.status, ran.status) == (1, 1), (predicted, ran)
    # The dry run refuses with the run's own error and tip
    error = ran.stderr[ran.stderr.rindex(b"Error: ") :]
    assert predicted.stderr.endswith(error), (predicted, ran)
    assert error.startswith(b"Error: The following tracked files are missing:\n"), ran
    assert f"  - {root}/{visible}\n".encode() in error, ran
    assert f"Tip: Run 'pivot checkout {root}/{visible}' to restore".encode() in error, ran
    assert field.encode() not in error, ran


def test_terminal_transfer_errors_keep_list_layout_and_raw_input(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    probe = terminal_probe_driver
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


def test_terminal_failed_explanation_keeps_warning_and_reason_layout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fixture = _helper_fixture()
    error = exceptions.TrackedFileMissingError([cases.FRAGMENT])
    with caplog.at_level(logging.WARNING, logger="pivot.status"):
        explanation = status._failed_explanation(
            cases.FRAGMENT,
            decision_inputs.failed_decision(cases.FRAGMENT, error, None),
        )
    record = caplog.records[-1]
    assert logging.Formatter("%(message)s").format(record) == (
        "Failed to get explanation for " + cases.FRAGMENT + ": " + fixture["raw"]
    )
    before = record.__dict__.copy()
    assert cli._SafeFormatter("%(message)s").format(record) == (
        "Failed to get explanation for " + cases.VISIBLE_FRAGMENT + ": " + fixture["terminal"]
    )
    assert record.__dict__ == before
    assert explanation == StageExplanation(
        stage_name=cases.FRAGMENT,
        will_run=True,
        is_forced=False,
        reason=fixture["raw"],
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
        outcome="cannot_run",
        run_key=None,
        waits_on=[],
    )
    restored = pickle.loads(pickle.dumps(explanation))
    assert json.loads(display.to_json(restored)) == explanation
    output = io.StringIO()
    console.Console(stream=output, color=False).explain_stage(restored)
    assert output.getvalue() == (
        "\nStage: "
        + cases.VISIBLE_FRAGMENT
        + "\n  Status: WILL FAIL\n  Reason: "
        + fixture["terminal"]
        + "\n"
    )
    assert str(error) == fixture["raw"]


@pytest.mark.parametrize("options", ((), ("--dry-run",)), ids=("pull", "dry-run"))
def test_terminal_pull_failed_explanation_keeps_nested_layout(
    terminal_probe_driver: terminal_probe.Probe, options: tuple[str, ...]
) -> None:
    probe = terminal_probe_driver
    root = probe.project("pull-layout")
    (root / "input.txt").write_text("input")
    (root / "pipeline.py").write_text(terminal_probe.pipeline_code("input.txt"))
    (root / ".pivot/config.yaml").write_text("remotes:\n  origin: s3://bucket/cache\n")
    script = root / "pull-layout.py"
    script.write_text(
        "import os, pathlib, unittest.mock\nfrom pivot import cli, exceptions\n"
        + f"field = {cases.FRAGMENT!r}\n"
        + "opened = os.open\n"
        + "def open_file(path, flags, mode=0o777, *, dir_fd=None):\n"
        + "    if isinstance(path, (str, bytes, os.PathLike)) and pathlib.Path(os.fsdecode(path)).name == 'input.txt':\n"
        + "        raise ValueError(exceptions.TrackedFileMissingError([field]).args[0])\n"
        + "    return opened(path, flags, mode, dir_fd=dir_fd)\n"
        + "with unittest.mock.patch.object(os, 'open', autospec=True, side_effect=open_file):\n"
        + "    cli.cli()\n"
    )
    result = probe.run(
        root,
        str(script),
        "pull",
        "--remote-run-cache",
        *options,
        "demo/read",
        executable=probe.python,
    )
    fixture = _helper_fixture()
    assert result.status == 0, result
    assert result.stdout.endswith(
        ("  demo/read: Unexpected ValueError: " + fixture["terminal"] + "\n").encode()
    ), result
    assert (
        "Failed to get explanation for demo/read: Unexpected ValueError: " + fixture["terminal"]
    ).encode() in result.stderr, result
    assert cases.FRAGMENT.encode() not in result.stdout + result.stderr, result
    assert not (root / "data/demo/read.txt").exists()
    assert not (root / ".pivot/stages/demo/read.lock").exists()


def test_warning_formatter_scope_and_independent_processes(
    tmp_path: pathlib.Path, make_terminal_probe: Callable[[pathlib.Path], terminal_probe.Probe]
) -> None:
    first = make_terminal_probe(tmp_path / "first")
    second = make_terminal_probe(tmp_path / "second")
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


@compose.stage
def _helper_first() -> str:
    return "first"


@compose.stage
def _helper_second() -> str:
    return "second"


def test_declared_outputs_refusal_keeps_header_and_list_layout(
    mock_discovery: compose.Pipeline, mocker: MockerFixture
) -> None:
    """The refusal for stage outputs that cannot be resolved keeps its header and one line per
    output; the filesystem's error text in each is outside text, and the raw message is the
    text it was before."""
    with mock_discovery:
        _helper_first()
        _helper_second()
    outputs = {
        mock_discovery.root / "data/test" / f"{name}.txt"
        for name in ("_helper_first", "_helper_second")
    }
    resolve = pathlib.Path.resolve

    def refuse_outputs(path: pathlib.Path, strict: bool = False) -> pathlib.Path:
        if path in outputs:
            raise OSError(cases.FRAGMENT)
        return resolve(path, strict)

    mocker.patch.object(pathlib.Path, "resolve", autospec=True, side_effect=refuse_outputs)
    with pytest.raises(exceptions.ValidationError) as raised:
        discovery.declared_outputs(mock_discovery.root)
    first, second = sorted(str(path) for path in outputs)
    item = "  - {path}: Filesystem error for stage output '{path}': {error}"
    assert raised.value.args[0] == (
        "Cannot resolve stage outputs (fix these first):\n"
        + item.format(path=first, error=cases.FRAGMENT)
        + "\n"
        + item.format(path=second, error=cases.FRAGMENT)
    )
    assert display.terminal_message(raised.value.args[0]) == (
        "Cannot resolve stage outputs (fix these first):\n"
        + item.format(path=first, error=cases.VISIBLE_FRAGMENT)
        + "\n"
        + item.format(path=second, error=cases.VISIBLE_FRAGMENT)
    )


def test_plain_refusal_line_breaks_are_outside_text() -> None:
    """A refusal built as a plain string (``loaded_source``'s, naming a file and a failure) is
    outside text: its line feeds are escaped, and only the reach lines added after it are laid
    out."""
    shown = fingerprint._with_reach("Stage 'p/s': " + cases.FRAGMENT, [("at:x",)])
    assert display.terminal_message(shown) == (
        "Stage 'p/s': " + cases.VISIBLE_FRAGMENT + "\nReached through: attribute 'x'."
    )


@final
class _ExitSeven(click.ClickException):
    exit_code = 7


def _helper_exit_seven() -> None:
    raise _ExitSeven(cases.FRAGMENT)


def test_terminal_error_with_its_own_exit_code_is_escaped(
    runner: click.testing.CliRunner,
) -> None:
    group = probe_helpers.ProbeGroup(name="pivot")
    group.add_command(click.Command("refuse", callback=_helper_exit_seven))
    result = runner.invoke(group, ["refuse"])
    assert result.exit_code == 7, result.output
    assert result.stderr == "Error: " + cases.VISIBLE_FRAGMENT + "\n", repr(result.stderr)


@click.command("pick")
@click.argument("shell", type=click.Choice(["bash", "a\x1b[31mb"]))
def _helper_pick(shell: str) -> None:
    raise AssertionError(f"a missing argument ran the command with {shell!r}")


@click.command("hinted")
@click.argument("shell", type=click.Choice(["bash", "zsh"]), required=False)
@click.pass_context
def _helper_hinted(ctx: click.Context, shell: str | None) -> None:
    raise click.MissingParameter(
        cases.FRAGMENT, ctx=ctx, param=ctx.command.params[0], param_hint=cases.FRAGMENT
    )


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        pytest.param(
            _helper_pick,
            "Error: Missing argument '{bash|a\\x1b[31mb}'. Choose from:\n\tbash,\n\ta\\x1b[31mb\n",
            id="M3-choice-values",
        ),
        pytest.param(
            _helper_hinted,
            f"Error: Missing argument {cases.VISIBLE_FRAGMENT}. {cases.VISIBLE_FRAGMENT}. "
            + "Choose from:\n\tbash,\n\tzsh\n",
            id="M3-message-and-hint",
        ),
    ],
)
def test_terminal_missing_parameter_keeps_clicks_choice_list(
    runner: click.testing.CliRunner, command: click.Command, expected: str
) -> None:
    """Click's list of choices for a missing parameter keeps its own line breaks and tabs; each
    choice, the parameter's hint and the error's own message are outside text."""
    group = probe_helpers.ProbeGroup(name="pivot")
    group.add_command(command)
    result = runner.invoke(group, [command.name or ""])
    assert result.exit_code == 2, result.output
    assert result.stderr.endswith(expected), repr(result.stderr)


def test_completion_without_a_shell_keeps_clicks_choice_list(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    """``pivot completion`` with no shell prints Click's error and its list of shells, one per
    line, under each supported Click release."""
    _version, path = completion_click_path
    probe = terminal_probe_driver
    root = probe.project("completion-missing-shell")
    result = probe.run(root, "completion", extra_env={"PYTHONPATH": path} if path else None)
    assert result.status == 2, result
    assert result.stdout == b"", result
    assert result.stderr.endswith(
        b"Error: Missing argument '{bash|zsh|fish}'. Choose from:\n\tbash,\n\tzsh,\n\tfish\n"
    ), result


@pytest.mark.parametrize("terminal", (False, True), ids=("pipe", "pty"))
@pytest.mark.parametrize(
    ("arguments", "status"),
    ((("--bad",), 2), (("--help",), 0)),
    ids=("usage-error", "help"),
)
def test_executable_name_controls_cannot_split_click_usage(
    terminal_probe_driver: terminal_probe.Probe,
    terminal: bool,
    arguments: tuple[str, ...],
    status: int,
) -> None:
    probe = terminal_probe_driver
    executable = probe.work / "pivot\nforged\x1b[31m\u202e"
    executable.symlink_to(probe.pivot)

    result = probe.run(probe.work, *arguments, executable=str(executable), terminal=terminal)

    assert result.status == status, result
    output = result.stdout + result.stderr
    assert b"\x1b" not in output and "\u202e".encode() not in output, result
    assert b"\nforged" not in output, result
    assert b"Usage: pivot\\x0aforged\\x1b[31m\\u202e [OPTIONS]" in output, result


# The source of a completion script's request helpers. Each runs ``cli.cli`` once with a
# completion request in the environment, which it puts back afterwards, and checks how the
# request ended. The script imports ``os``, ``unittest.mock`` and ``cli``.
_COMPLETION_REQUEST_SOURCE = textwrap.dedent(
    """
    def _helper_request(request):
        return unittest.mock.patch.dict(
            os.environ,
            {"_PIVOT_COMPLETE": request, "COMP_WORDS": "pivot", "COMP_CWORD": "1"},
        )

    def _helper_exit(request, status):
        with _helper_request(request):
            try:
                cli.cli.main(args=[], prog_name="pivot")
            except SystemExit as error:
                assert error.code == status, (request, error.code)
            else:
                raise AssertionError("completion did not exit")

    def _helper_raises(request, message):
        with _helper_request(request):
            try:
                cli.cli.main(args=[], prog_name="pivot")
            except RuntimeError as error:
                assert str(error) == message, (request, error)
            else:
                raise AssertionError("completion did not raise")
    """
)


def test_loaded_list_command_keeps_traceback_and_completion_diagnostics(
    terminal_probe_driver: terminal_probe.Probe,
) -> None:
    """Lazy command imports cannot replace the builtins used by later diagnostics."""
    probe = terminal_probe_driver
    script = probe.work / "list-then-diagnostics.py"
    script.write_text(
        "import logging, os, sys\nimport unittest.mock\nimport click.testing\n"
        + "from click import shell_completion\nfrom pivot import cli\n"
        + _COMPLETION_REQUEST_SOURCE
        + f"RAW = {cases.FRAGMENT!r}\nVISIBLE = {cases.VISIBLE_FRAGMENT!r}\n"
        + textwrap.dedent(
            r"""
            loaded = click.testing.CliRunner().invoke(cli.cli, ["list", "--help"])
            assert loaded.exit_code == 0, loaded.output
            error = RuntimeError(RAW)
            error.__cause__ = ValueError(RAW)
            error.add_note(RAW)
            group = ExceptionGroup(RAW, [error])
            record = logging.LogRecord(
                "after.list", logging.WARNING, "plain.py", 1, "failed=%s", (RAW,),
                (type(group), group, group.__traceback__),
            )
            before = record.__dict__.copy()
            formatter = cli._SafeFormatter("%(message)s")
            shown = formatter.format(record)
            assert formatter.format(record) == shown
            assert "ExceptionGroup: " + VISIBLE in shown, repr(shown)
            assert "RuntimeError: " + VISIBLE in shown, repr(shown)
            assert "ValueError: " + VISIBLE in shown, repr(shown)
            assert "\x1b" not in shown, repr(shown)

            class AfterListCompletion(shell_completion.BashComplete):
                name = "afterlist"

                def get_completions(self, args, incomplete):
                    logging.getLogger("after.list").handle(record)
                    return []

            shell_completion.add_completion_class(AfterListCompletion)
            with click.testing.CliRunner().isolation() as (stdout, stderr, _combined):
                _helper_exit("afterlist_complete", 0)
                sys.stdout.flush()
                sys.stderr.flush()
                assert stdout.getvalue() == b"\n", stdout.getvalue()
                assert stderr.getvalue() == (shown + "\n").encode(), stderr.getvalue()
            assert record.__dict__ == before, record.__dict__
            assert error.args == (RAW,) and error.__notes__ == [RAW]
            assert error.__cause__.args == (RAW,)
            assert group.args == (RAW, [error]), group.args
            print("list diagnostics preserved")
            """
        )
    )
    result = probe.run(probe.work, str(script), executable=probe.python)
    assert result == terminal_probe.Capture(0, b"list diagnostics preserved\n", b""), result


def test_completion_restores_diagnostic_state(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    """Repeated completion exits restore an embedder's diagnostics, including nested requests."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    script = probe.work / "completion-diagnostic-state.py"
    script.write_text(
        "import functools, io, logging, os, sys, warnings\n"
        + "import unittest.mock\n"
        + "import click, click.testing\nfrom click import shell_completion\nfrom pivot import cli\n"
        + terminal_probe.PROBE_GROUP
        + _COMPLETION_REQUEST_SOURCE
        + f"RAW = {cases.FRAGMENT!r}\nVISIBLE = {cases.VISIBLE_FRAGMENT!r}\n"
        + textwrap.dedent(
            r"""
            root = logging.getLogger()
            library = logging.getLogger("thirdparty.completion")
            watchfiles = logging.getLogger("watchfiles")
            local_output, root_output = io.StringIO(), io.StringIO()
            records, events, closed = [], [], []
            warning = UserWarning(RAW)

            class Drop(logging.Filter):
                def __init__(self, message):
                    super().__init__()
                    self.message = message

                def filter(self, record):
                    return record.msg != self.message

            class RawHandler(logging.Handler):
                def emit(self, record):
                    assert record.msg == "accepted=%s", record.__dict__
                    assert record.args == (RAW,), record.__dict__
                    records.append((record, record.__dict__.copy()))

                def close(self):
                    closed.append(self)
                    super().close()

            local = logging.StreamHandler(local_output)
            stored = logging.StreamHandler(root_output)
            # Writes to whatever sys.stderr is, so CliRunner's isolation captures it.
            terminal = cli._StderrHandler()
            raw = RawHandler()
            for label, handler in (
                ("local", local), ("root", stored), ("terminal", terminal), ("raw", raw)
            ):
                handler.setLevel(logging.WARNING)
                handler.setFormatter(logging.Formatter(label + ":%(message)s"))
                handler.addFilter(Drop("handler-filtered"))
            root.handlers[:] = [stored, terminal]
            root.setLevel(logging.WARNING)
            root.addFilter(logging.Filter())
            library.handlers[:] = [local, raw]
            library.propagate = True
            library.addFilter(Drop("logger-filtered"))
            watchfiles.setLevel(logging.ERROR)
            watchfiles.addFilter(logging.Filter())

            def _helper_state():
                loggers = (root, library, watchfiles)
                handlers = [handler for logger in loggers for handler in logger.handlers]
                if logging.lastResort is not None:
                    handlers.append(logging.lastResort)
                return (
                    logging.Handler.handle, logging.Handler.format,
                    logging.Logger.findCaller,
                    vars(logging.StreamHandler).get("format"),
                    warnings.formatwarning, warnings.showwarning, tuple(warnings.filters),
                    logging.root.manager.disable, logging.lastResort,
                    tuple(
                        (logger, logger.level, logger.disabled, logger.propagate,
                         id(logger.handlers), tuple(logger.handlers),
                         id(logger.filters), tuple(logger.filters))
                        for logger in loggers
                    ),
                    tuple(
                        (handler, handler.level, handler.formatter,
                         id(handler.filters), tuple(handler.filters),
                         getattr(handler, "stream", None))
                        for handler in handlers
                    ),
                )

            def _helper_diagnostic(phase):
                assert logging.Logger.findCaller is cli._find_caller
                events.append(phase)
                library.debug("hidden-debug")
                library.info("hidden-info")
                library.warning("logger-filtered")
                library.warning("handler-filtered")
                library.warning("accepted=%s", RAW)
                warnings.warn_explicit(warning, UserWarning, "source\nforged\x1b.py", 7)
                if phase == DiagnosticCompletion.fail_at:
                    raise RuntimeError("completion failed at " + phase)

            class DiagnosticCompletion(shell_completion.BashComplete):
                name = "diagnostic"
                fail_at = None
                nested = False

                def __init__(self, *args, **kwargs):
                    _helper_diagnostic("construct")
                    super().__init__(*args, **kwargs)

                def get_completion_args(self):
                    _helper_diagnostic("args")
                    return super().get_completion_args()

                def get_completions(self, args, incomplete):
                    assert (args, incomplete) == ([], ""), (args, incomplete)
                    _helper_diagnostic("discover")
                    if self.nested:
                        DiagnosticCompletion.nested = False
                        before = _helper_state()
                        _helper_exit("diagnostic_bad", 1)
                        assert _helper_state() == before, "nested completion leaked state"
                        _helper_diagnostic("after-nested")
                    return [shell_completion.CompletionItem("keep\r\x1b[31m\u202e")]

                def format_completion(self, item):
                    _helper_diagnostic("format")
                    return super().format_completion(item)

                def source(self):
                    _helper_diagnostic("source")
                    return super().source()

            shell_completion.add_completion_class(DiagnosticCompletion)

            def _helper_fail(phase, request):
                DiagnosticCompletion.fail_at = phase
                try:
                    _helper_raises(request, "completion failed at " + phase)
                finally:
                    DiagnosticCompletion.fail_at = None

            def _helper_nested():
                DiagnosticCompletion.nested = True
                _helper_exit("diagnostic_complete", 0)

            source = shell_completion.BashComplete(
                cli.cli, {}, "pivot", "_PIVOT_COMPLETE"
            ).source().encode()
            candidate = b"plain,keep\r\x1b[31m\xe2\x80\xae\n"
            rows = (
                ("success", functools.partial(_helper_exit, "diagnostic_complete", 0),
                 ("construct", "args", "discover", "format"), candidate),
                ("source", functools.partial(_helper_exit, "diagnostic_source", 0),
                 ("construct", "source"), source),
                ("nonzero", functools.partial(_helper_exit, "diagnostic_bad", 1),
                 ("construct",), b""),
                ("unknown-shell", functools.partial(_helper_exit, "missing_complete", 1),
                 (), b""),
                ("construct-error", functools.partial(
                    _helper_fail, "construct", "diagnostic_complete"),
                 ("construct",), b""),
                ("args-error", functools.partial(_helper_fail, "args", "diagnostic_complete"),
                 ("construct", "args"), b""),
                ("discover-error", functools.partial(
                    _helper_fail, "discover", "diagnostic_complete"),
                 ("construct", "args", "discover"), b""),
                ("format-error", functools.partial(
                    _helper_fail, "format", "diagnostic_complete"),
                 ("construct", "args", "discover", "format"), b""),
                ("source-error", functools.partial(_helper_fail, "source", "diagnostic_source"),
                 ("construct", "source"), b""),
                ("nested", _helper_nested,
                 ("construct", "args", "discover", "construct", "after-nested", "format"),
                 candidate),
            )
            environment = os.environ.copy()
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                for level, disabled in (
                    (logging.NOTSET, logging.NOTSET),
                    (logging.DEBUG, logging.NOTSET),
                    (logging.DEBUG, logging.INFO),
                ):
                    library.setLevel(level)
                    logging.disable(disabled)
                    before = _helper_state()
                    for label, invoke, phases, expected_stdout in rows:
                        events.clear()
                        records.clear()
                        for stream in (local_output, root_output):
                            stream.seek(0)
                            stream.truncate()
                        with click.testing.CliRunner().isolation() as (stdout, stderr, _combined):
                            invoke()
                            # A Python warning is written to sys.stderr without a flush; read
                            # what the request wrote, as CliRunner.invoke does.
                            sys.stdout.flush()
                            sys.stderr.flush()
                            assert stdout.getvalue() == expected_stdout, (label, stdout.getvalue())
                            # Each phase's accepted record, shown safely by the terminal
                            # handler, then its warning.
                            expected_stderr = (
                                "terminal:accepted=" + VISIBLE + "\n"
                                + "source\\x0aforged\\x1b.py:7: UserWarning: " + VISIBLE + "\n"
                            ).encode()
                            assert stderr.getvalue() == expected_stderr * len(phases), (
                                label, stderr.getvalue()
                            )
                        assert tuple(events) == phases, (label, events)
                        assert _helper_state() == before, (label, "diagnostic state leaked")
                        assert os.environ == environment, (label, "environment leaked")
                        # The handlers writing elsewhere keep their own formatters and raw text.
                        assert local_output.getvalue() == (
                            "local:accepted=" + RAW + "\n"
                        ) * len(phases), (label, local_output.getvalue())
                        assert root_output.getvalue() == (
                            "root:accepted=" + RAW + "\n"
                        ) * len(phases), (label, root_output.getvalue())
                        assert len(records) == len(phases), (label, records)
                        for record, snapshot in records:
                            assert record.__dict__ == snapshot, (label, record.__dict__)
                        assert warning.args == (RAW,), warning.args
                        assert closed == [], (label, "a handler held before was closed")

                for stream in (local_output, root_output):
                    stream.seek(0)
                    stream.truncate()
                group = ProbeGroup(name="ordinary")
                ordinary = logging.getLogger("ordinary")
                ordinary.handlers[:] = [local]
                # No level of its own: the root's WARNING lets the callback's warning through.
                assert ordinary.level == logging.NOTSET, ordinary.level
                assert ordinary.getEffectiveLevel() == root.level == logging.WARNING
                group.add_command(click.Command(
                    "diagnostic",
                    callback=functools.partial(ordinary.warning, "accepted=%s", RAW),
                ))
                with click.testing.CliRunner().isolation() as (_stdout, stderr, _combined):
                    group.main(args=["diagnostic"], prog_name="ordinary", standalone_mode=False)
                    sys.stderr.flush()
                    assert stderr.getvalue() == ("terminal:accepted=" + VISIBLE + "\n").encode(), (
                        stderr.getvalue()
                    )
                assert local_output.getvalue() == "local:accepted=" + RAW + "\n", (
                    local_output.getvalue()
                )
                assert root_output.getvalue() == "root:accepted=" + RAW + "\n", (
                    root_output.getvalue()
                )
                assert _helper_state() == before, "ordinary command inherited completion state"
                assert os.environ == environment, "ordinary command inherited completion request"
            print("completion diagnostic state restored")
            """
        )
    )
    result = probe.run(
        probe.work,
        str(script),
        executable=probe.python,
        extra_env={"PYTHONPATH": path} if path else None,
    )
    assert result == terminal_probe.Capture(0, b"completion diagnostic state restored\n", b""), (
        result
    )


def test_completion_preserves_fallback_logging_semantics(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    """Safe completion formatting neither bypasses lastResort nor creates another destination."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    script = probe.work / "completion-logging-fallback.py"
    script.write_text(
        "import logging, os, warnings\nimport unittest.mock\nimport click.testing\n"
        + "from click import shell_completion\nfrom pivot import cli\n"
        + _COMPLETION_REQUEST_SOURCE
        + f"RAW = {cases.FRAGMENT!r}\nVISIBLE = {cases.VISIBLE_FRAGMENT!r}\n"
        + textwrap.dedent(
            r"""
            root = logging.getLogger()
            root.setLevel(logging.DEBUG)
            library = logging.getLogger("thirdparty.fallback")
            library.setLevel(logging.DEBUG)
            fallback = logging.lastResort
            assert fallback is not None and fallback.level == logging.WARNING
            logging.raiseExceptions = False
            handler_format = logging.Handler.format
            handler_handle = logging.Handler.handle
            logger_find_caller = logging.Logger.findCaller
            stream_format = vars(logging.StreamHandler).get("format")

            class FallbackCompletion(shell_completion.BashComplete):
                name = "fallback"

                def get_completions(self, args, incomplete):
                    library.debug("hidden-debug")
                    library.info("hidden-info")
                    library.warning("warning=%s", RAW)
                    library.error("error=%s", RAW)
                    return []

            shell_completion.add_completion_class(FallbackCompletion)
            warning_and_error = ("warning=" + VISIBLE + "\nerror=" + VISIBLE + "\n").encode()
            rows = (
                ("default", fallback, [], [], True, logging.WARNING, warning_and_error),
                ("higher-threshold", fallback, [], [], True, logging.ERROR,
                 ("error=" + VISIBLE + "\n").encode()),
                ("no-fallback", None, [], [], True, logging.WARNING, b""),
                ("root-handler", fallback, [logging.NullHandler()], [], True,
                 logging.WARNING, b""),
                ("independent-handler", fallback, [], [logging.NullHandler()], False,
                 logging.WARNING, b""),
                ("nonpropagating-handlerless", fallback, [], [], False,
                 logging.WARNING, warning_and_error),
            )
            environment = os.environ.copy()
            for label, last_resort, root_handlers, local_handlers, propagate, level, expected in rows:
                logging.lastResort = last_resort
                root.handlers[:] = root_handlers
                library.handlers[:] = local_handlers
                library.propagate = propagate
                fallback.setLevel(level)
                previous_formatter = fallback.formatter
                previous_warning_formatter = warnings.formatwarning
                previous_filters = tuple(fallback.filters)
                with click.testing.CliRunner().isolation() as (stdout, stderr, _combined):
                    _helper_exit("fallback_complete", 0)
                    assert stdout.getvalue() == b"\n", label
                    assert stderr.getvalue() == expected, (label, stderr.getvalue())
                assert root.handlers == root_handlers, label
                assert library.handlers == local_handlers, label
                assert library.propagate is propagate, label
                assert root.level == library.level == logging.DEBUG, label
                assert logging.lastResort is last_resort, label
                assert fallback.level == level, label
                assert fallback.formatter is previous_formatter, label
                assert tuple(fallback.filters) == previous_filters, label
                assert warnings.formatwarning is previous_warning_formatter, label
                assert logging.Handler.format is handler_format, label
                assert logging.Handler.handle is handler_handle, label
                assert logging.Logger.findCaller is logger_find_caller, label
                assert vars(logging.StreamHandler).get("format") is stream_format, label
                assert os.environ == environment, (label, "environment leaked")
            print("completion fallback semantics preserved")
            """
        )
    )
    result = probe.run(
        probe.work,
        str(script),
        executable=probe.python,
        extra_env={"PYTHONPATH": path} if path else None,
    )
    expected = terminal_probe.Capture(0, b"completion fallback semantics preserved\n", b"")
    assert result == expected, result


def test_completion_restores_handlers_configured_during_request(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    """Handlers and levels configured by completion do not outlast any completion exit; a
    handler it added is closed."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    script = probe.work / "completion-configured-logging.py"
    log = probe.work / "completion-configured.log"
    script.write_text(
        "import functools, io, logging, os, pathlib, sys, warnings\nimport unittest.mock\n"
        + "import click.testing\nfrom click import shell_completion\nfrom pivot import cli\n"
        + _COMPLETION_REQUEST_SOURCE
        + f"RAW = {cases.FRAGMENT!r}\nVISIBLE = {cases.VISIBLE_FRAGMENT!r}\nLOG = {str(log)!r}\n"
        + textwrap.dedent(
            r"""
            root = logging.getLogger()
            library = logging.getLogger("thirdparty.configured")
            added_output = io.StringIO()
            unattached = logging.FileHandler(LOG + ".preexisting", mode="w", encoding="utf-8")
            created = []
            assert not root.handlers and not library.handlers, (root.handlers, library.handlers)

            def _helper_state():
                fallback = logging.lastResort
                state = {
                    "Handler.format": logging.Handler.format,
                    "Handler.handle": logging.Handler.handle,
                    "Logger.findCaller": logging.Logger.findCaller,
                    "StreamHandler.format": vars(logging.StreamHandler).get("format"),
                    "warnings.formatwarning": warnings.formatwarning,
                    "warnings.showwarning": warnings.showwarning,
                    "warnings.filters": tuple(warnings.filters),
                    "logging.disable": logging.root.manager.disable,
                    "lastResort": fallback,
                    "lastResort.level": fallback.level,
                    "lastResort.formatter": fallback.formatter,
                    "lastResort.filters": tuple(fallback.filters),
                }
                for name, logger in (("root", root), ("library", library)):
                    state.update({
                        name + ".level": logger.level,
                        name + ".disabled": logger.disabled,
                        name + ".propagate": logger.propagate,
                        name + ".filters": tuple(logger.filters),
                        name + ".handlers identity": id(logger.handlers),
                        name + ".handlers": tuple(logger.handlers),
                    })
                return state

            class ConfiguringCompletion(shell_completion.BashComplete):
                name = "configuring"
                fail = False

                def __init__(self, *args, **kwargs):
                    # The root logger has no handler, so logging.warning adds one through
                    # logging.basicConfig, writing to the sys.stderr of the moment.
                    logging.warning("accepted=%s", RAW)
                    # Configuring again with a level, as a pipeline's own setup may, replaces
                    # that handler and sets the root's level.
                    logging.basicConfig(level=logging.INFO, force=True)
                    # Replacing a handler list must restore its identity too, on every Python.
                    library.handlers = [logging.StreamHandler(added_output)]
                    library.addHandler(unattached)
                    written = logging.FileHandler(LOG, mode="w", encoding="utf-8")
                    created.append(written)
                    library.addHandler(written)
                    library.warning("accepted=%s", RAW)
                    super().__init__(*args, **kwargs)

                def get_completions(self, args, incomplete):
                    if self.fail:
                        raise RuntimeError("completion failed")
                    return []

            shell_completion.add_completion_class(ConfiguringCompletion)

            def _helper_fail():
                ConfiguringCompletion.fail = True
                try:
                    _helper_raises("configuring_complete", "completion failed")
                finally:
                    ConfiguringCompletion.fail = False

            rows = (
                ("success", functools.partial(_helper_exit, "configuring_complete", 0), b"\n"),
                ("nonzero", functools.partial(_helper_exit, "configuring_bad", 1), b""),
                ("exception", _helper_fail, b""),
            )
            during = (
                "WARNING:root:accepted=" + VISIBLE + "\n"
                + "WARNING:thirdparty.configured:accepted=" + VISIBLE + "\n"
            )
            environment = os.environ.copy()
            before = _helper_state()
            for label, invoke, expected_stdout in rows:
                added_output.seek(0)
                added_output.truncate()
                with click.testing.CliRunner().isolation() as (stdout, stderr, _combined):
                    invoke()
                    after = _helper_state()
                    assert after == before, (
                        label, "logging state leaked",
                        {
                            field: (value, after[field])
                            for field, value in before.items() if value != after[field]
                        },
                    )
                    assert os.environ == environment, (label, "environment leaked")
                    assert not root.handlers and not library.handlers, label
                    assert unattached.stream is not None and not unattached.stream.closed, label
                    library.warning("after=%s", RAW)
                    sys.stdout.flush()
                    sys.stderr.flush()
                    assert stdout.getvalue() == expected_stdout, (label, stdout.getvalue())
                    assert stderr.getvalue() == (
                        during + "after=" + RAW + "\n"
                    ).encode(), (label, stderr.getvalue())
                # The handlers writing elsewhere keep their raw text; the request's file closes.
                raw = "accepted=" + RAW + "\n"
                assert added_output.getvalue() == raw, (label, added_output.getvalue())
                assert pathlib.Path(LOG).read_bytes() == raw.encode(), label
                assert [handler.stream for handler in created] == [None], (label, created)
                created.clear()
            unattached.close()
            print("completion configured logging restored")
            """
        )
    )
    result = probe.run(
        probe.work,
        str(script),
        executable=probe.python,
        extra_env={"PYTHONPATH": path} if path else None,
    )
    expected = terminal_probe.Capture(0, b"completion configured logging restored\n", b"")
    assert result == expected, result


def test_completion_keeps_log_transports_raw(
    terminal_probe_driver: terminal_probe.Probe, completion_click_path: tuple[str, str]
) -> None:
    """During completion, a queue, a socket and a stream other than the terminal get each
    handler's own formatting of the raw record, traceback included, and another thread's record
    on the terminal is shown safely, as the request's own is."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    script = probe.work / "completion-log-transports.py"
    script.write_text(
        "import io, logging, logging.handlers, os, pickle, queue, sys, threading\n"
        + "import unittest.mock\nimport click.testing\n"
        + "from click import shell_completion\nfrom pivot import cli\n"
        + _COMPLETION_REQUEST_SOURCE
        + f"RAW = {cases.FRAGMENT!r}\nVISIBLE = {cases.VISIBLE_FRAGMENT!r}\n"
        + textwrap.dedent(
            r"""
            transport = logging.getLogger("thirdparty.transport")
            shown = logging.getLogger("thirdparty.shown")
            queued, sent, records = queue.Queue(), [], []
            stored = io.StringIO()
            handler_handle = logging.Handler.handle
            logger_find_caller = logging.Logger.findCaller

            class Unsent(logging.handlers.SocketHandler):
                # What makePickle returns is what a receiver reads; nothing connects.
                def send(self, s):
                    sent.append(s)

            class Recorded(logging.Handler):
                def emit(self, record):
                    records.append(record)

            queue_handler = logging.handlers.QueueHandler(queued)
            queue_handler.setFormatter(logging.Formatter("queue:%(message)s"))
            stored_handler = logging.StreamHandler(stored)
            stored_handler.setFormatter(logging.Formatter("stored:%(message)s"))
            # Writes to whatever sys.stderr is, so CliRunner's isolation captures it.
            terminal = cli._StderrHandler()
            terminal.setFormatter(logging.Formatter("terminal:%(message)s"))
            transport.handlers[:] = [
                Unsent("127.0.0.1", 9), queue_handler, stored_handler, Recorded()
            ]
            shown.handlers[:] = [terminal]
            transport.propagate = shown.propagate = False

            def _helper_failure():
                try:
                    raise ValueError(RAW)
                except ValueError:
                    transport.exception("failed=%s", RAW)

            class TransportCompletion(shell_completion.BashComplete):
                name = "transport"

                def get_completions(self, args, incomplete):
                    _helper_failure()
                    shown.warning("accepted=%s", RAW)
                    thread = threading.Thread(target=shown.warning, args=("thread=%s", RAW))
                    thread.start()
                    thread.join()
                    return []

            shell_completion.add_completion_class(TransportCompletion)
            with click.testing.CliRunner().isolation() as (stdout, stderr, _combined):
                _helper_exit("transport_complete", 0)
                sys.stdout.flush()
                sys.stderr.flush()
                assert stdout.getvalue() == b"\n", stdout.getvalue()
                assert stderr.getvalue() == (
                    "terminal:accepted=" + VISIBLE + "\nterminal:thread=" + VISIBLE + "\n"
                ).encode(), stderr.getvalue()
            assert "format" not in vars(logging.StreamHandler), vars(logging.StreamHandler)
            assert logging.Handler.handle is handler_handle
            assert logging.Logger.findCaller is logger_find_caller

            (record,) = records
            assert (record.msg, record.args) == ("failed=%s", (RAW,)), record.__dict__
            trace = record.exc_text
            assert trace.startswith("Traceback (most recent call last):\n"), trace
            assert trace.endswith("\nValueError: " + RAW), trace

            (pickled,) = sent
            received = logging.makeLogRecord(pickle.loads(pickled[4:]))
            assert received.getMessage() == "failed=" + RAW, received.__dict__
            assert (received.exc_info, received.exc_text) == (None, trace), received.__dict__
            assert logging.Formatter("socket:%(message)s").format(received) == (
                "socket:failed=" + RAW + "\n" + trace
            ), received.__dict__

            item = queued.get_nowait()
            assert queued.empty()
            assert item.msg == item.message == "queue:failed=" + RAW + "\n" + trace, item.__dict__
            assert (item.args, item.exc_info, item.exc_text) == (None, None, None), item.__dict__

            assert stored.getvalue() == "stored:failed=" + RAW + "\n" + trace + "\n", (
                stored.getvalue()
            )
            print("completion log transports kept raw")
            """
        )
    )
    result = probe.run(
        probe.work,
        str(script),
        executable=probe.python,
        extra_env={"PYTHONPATH": path} if path else None,
    )
    expected = terminal_probe.Capture(0, b"completion log transports kept raw\n", b"")
    assert result == expected, result


@pytest.mark.parametrize("shell", cases.SHELLS)
def test_completion_escapes_root_convenience_logging(
    terminal_probe_driver: terminal_probe.Probe,
    completion_click_path: tuple[str, str],
    shell: str,
) -> None:
    """``logging.warning`` in a pipeline a completion request loads, with no root handler yet,
    adds one through ``logging.basicConfig``; the record it shows there is escaped too."""
    probe = terminal_probe_driver
    _version, path = completion_click_path
    root = probe.project("completion-root-logging")
    (root / "pipeline.py").write_text(
        "import pivot\n"
        + f"import logging\nlogging.warning({cases.FRAGMENT!r})\n"
        + "@pivot.stage\ndef produce() -> str:\n    return 'value'\n"
        + "with pivot.Pipeline('p') as pipeline:\n    produce()\n"
    )

    result = terminal_probe.completion_capture(
        probe,
        root,
        shell,
        ("checkout",),
        "p/",
        {"PYTHONPATH": path} if path else None,
    )

    assert result == terminal_probe.Capture(
        0,
        terminal_probe.protocol_bytes(shell, ("p/produce",)),
        ("WARNING:root:" + cases.VISIBLE_FRAGMENT + "\n").encode(),
    ), result
