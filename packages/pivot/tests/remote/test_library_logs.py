"""The log records of the libraries Pivot's S3 requests call while a run reads its remote's rows in
Pivot's own process (`library_logs`): none reaches the CLI's stderr, at any level; each WARNING
shows under the run's stage as a stage's worker process shows it (the human report, the
`--show-output` stream), and nothing below WARNING shows anywhere; a prediction's read, its
own, still shows its libraries' lines on stderr."""

from __future__ import annotations

import asyncio
import getpass
import io
import json
import logging
import logging.handlers
import re
import selectors
import sys
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, override

import aioboto3
import aiobotocore.session
import pytest

from pivot import cli, library_logs, skip
from pivot.executor import settle
from pivot.remote import run_cache
from tests import buckets, conftest, helpers
from tests.remote import moto_remote

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping
    from types import TracebackType

    import click.testing


def _helper_settle_read(
    url: str, root: pathlib.Path, _runner: click.testing.CliRunner, verbose: bool
) -> list[str]:
    """A run's settle reads p/first's row on the remote at `url` in Pivot's own process
    (`settle._RemoteRows`), under the stderr handler a command sets up (`cli._setup_logging`):
    the lines its read keeps for the stage's output."""
    stage = skip.DecisionStage(
        name="p/first",
        fingerprint={},
        params_instance=None,
        overrides=None,
        deps={},
        outs=[],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    logger = logging.getLogger()
    level = logger.level
    logged = list[str]()
    try:
        cli._setup_logging(verbose=verbose, quiet=False)
        rows = settle._RemoteRows(
            run_cache.RemoteRef("origin", url), threading.Event(), root / "objects", None, logged
        )
        found, _ = rows.row(stage, "0" * 64)
    finally:
        logger.setLevel(level)
    assert isinstance(found, run_cache.RowMiss), found
    assert found.kind == "no_row", found
    return logged


def _helper_status_read(
    url: str, root: pathlib.Path, runner: click.testing.CliRunner, verbose: bool
) -> list[str]:
    """`pivot status --remote-run-cache` reads p/first's row on the remote at `url`, in a
    project under `root`; a prediction keeps no line for a stage's output."""
    with conftest.isolated_pivot_dir(runner, root) as project:
        moto_remote.one_stage_project(project, url)
        arguments = ["--verbose"] if verbose else []
        result = runner.invoke(cli.cli, [*arguments, "status", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    return []


@pytest.mark.parametrize(
    ("read", "profile", "verbose", "libraries_shown"),
    [
        pytest.param(_helper_settle_read, "pivot-mfa", False, False, id="settle-mfa"),
        pytest.param(_helper_settle_read, "pivot-mfa", True, False, id="settle-mfa-verbose"),
        pytest.param(_helper_settle_read, "pivot-source", False, False, id="settle-keys"),
        pytest.param(_helper_settle_read, "pivot-source", True, False, id="settle-keys-verbose"),
        pytest.param(_helper_status_read, "pivot-source", False, True, id="status-keys"),
    ],
)
def test_a_runs_settle_read_of_its_remote_shows_no_library_line(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    read: Callable[[str, pathlib.Path, click.testing.CliRunner, bool], list[str]],
    profile: str,
    verbose: bool,
    libraries_shown: bool,
) -> None:
    """A run's settle reads its stage's row on the remote in Pivot's own process, its MFA
    prompt answered or its profile's keys in the config: no record of a library, at any level,
    reaches the stderr handler a command sets up, at the default level or with `--verbose`, as
    a stage's worker process sends none to stderr; the library's WARNING is kept, as the line a
    worker makes of it, for the stage's output. Pivot's own records still reach the handler.
    `pivot status --remote-run-cache`, whose read is no run's, still shows the libraries' lines,
    a WARNING and those below it."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, profile)
    url = moto_remote.s3(moto_services, monkeypatch).url
    shown = list[tuple[str, int, str]]()

    def answered(_prompt: str) -> str:
        return "123456"

    def recorded(_handler: logging.Handler, record: logging.LogRecord) -> None:
        shown.append((record.name, record.levelno, record.getMessage()))

    monkeypatch.setattr(getpass, "getpass", answered)
    resolve = aiobotocore.session.AioSession.get_credentials

    async def logging_as_it_resolves(session: aiobotocore.session.AioSession) -> object:
        logging.getLogger("botocore.pivot_row").warning("a library's warning")
        logging.getLogger("pivot.pivot_row").warning("Pivot's own line")
        return await resolve(session)

    monkeypatch.setattr(cli._StderrHandler, "emit", recorded)
    monkeypatch.setattr(aiobotocore.session.AioSession, "get_credentials", logging_as_it_resolves)
    monkeypatch.setattr(logging.getLogger(), "handlers", [])

    kept = read(url, tmp_path, runner, verbose)
    libraries = [entry for entry in shown if entry[0].partition(".")[0] != "pivot"]
    warned = ("botocore.pivot_row", logging.WARNING, "a library's warning") in libraries

    assert ("pivot.pivot_row", logging.WARNING, "Pivot's own line") in shown, shown
    assert (warned, any(level < logging.WARNING for _, level, _ in libraries)) == (
        libraries_shown,
        libraries_shown,
    ), libraries
    assert libraries_shown or not libraries, libraries
    assert sorted(set(kept)) == ([] if libraries_shown else ["WARNING: a library's warning"]), kept


# The packages Pivot's S3 requests log through
_S3_LIBRARIES = frozenset(
    {"aioboto3", "aiobotocore", "aiohttp", "boto3", "botocore", "s3transfer", "urllib3"}
)


def _helper_written(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, str]]:
    """Each record the stderr handler a command sets up (`cli._setup_logging`) writes from now
    on, by logger, level and message; each is still written to stderr."""
    written = list[tuple[str, int, str]]()

    def recorded(handler: cli._StderrHandler, record: logging.LogRecord) -> None:
        written.append((record.name, record.levelno, record.getMessage()))
        logging.StreamHandler.emit(handler, record)

    monkeypatch.setattr(cli._StderrHandler, "emit", recorded)
    return written


def _helper_libraries(written: list[tuple[str, int, str]]) -> set[tuple[str, int, str]]:
    """The records of a library, a logger outside `pivot`, among `written`, which it empties."""
    libraries = {entry for entry in written if entry[0].partition(".")[0] != "pivot"}
    written.clear()
    return libraries


@pytest.mark.parametrize("options", [[], ["--verbose"]], ids=["default", "verbose"])
def test_a_repro_that_restores_its_stage_from_the_remote_run_cache_prints_pivots_lines_only(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    options: list[str],
) -> None:
    """`pivot repro --remote-run-cache`, at the default level and with `--verbose`, in a clone
    whose one stage restores only from the row another clone pushed, with plain keys in the
    environment and no MFA profile: the stage is restored from the remote row, and its stderr
    holds no library line that the same command does not print where it reads no row (run
    again once the stage is restored), so the row read adds Pivot's own lines only.
    `pivot status --remote-run-cache` with the same options, in a third clone, reads the row in
    its own process, so the INFO lines of the libraries that read it still show on its stderr."""
    bucket = buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, bucket.remote.url)
        for command in (["repro"], ["push", "--remote-run-cache"]):
            pushed = runner.invoke(cli.cli, command)
            assert pushed.exit_code == 0, pushed.output
    written = _helper_written(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, bucket.remote.url)
        restored = runner.invoke(cli.cli, [*options, "repro", "--remote-run-cache", "--json"])
        restoring = _helper_libraries(written)
        again = runner.invoke(cli.cli, [*options, "repro", "--remote-run-cache", "--json"])
        reading_none = _helper_libraries(written)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, bucket.remote.url)
        status = runner.invoke(cli.cli, [*options, "status", "--remote-run-cache", "--json"])
    shown = {
        message
        for name, level, message in _helper_libraries(written)
        if name.partition(".")[0] in _S3_LIBRARIES and level == logging.INFO
    }

    assert [run.exit_code for run in (restored, again, status)] == [0, 0, 0], (
        restored.output + again.output + status.output
    )
    events = [helpers.completed_stages(run.stdout)["p/first"] for run in (restored, again)]
    assert [event["outcome"] for event in events] == ["run_cache", "skip"], events
    assert events[0]["reason"] == "remote run cache", events
    assert sorted(restoring - reading_none) == [], restored.stderr
    assert [line for line in restored.stderr.splitlines() if line in shown] == [], restored.stderr
    assert "Found credentials in environment variables." in shown, status.stderr
    assert [message for message in shown if message not in status.stderr] == [], status.stderr


# A `credential_process` that counts its calls in the file named by its first argument. With
# `warning` as its second, its first credentials expire in 12 minutes, inside botocore's
# 15-minute advisory refresh window, its second call fails, so aiobotocore logs a WARNING and
# keeps the first credentials, and its later calls give credentials for 10 hours; with `info`,
# every call gives those, so a read logs only INFO records.
_CREDENTIAL_PROCESS = """\
import datetime
import json
import pathlib
import sys

calls = pathlib.Path(sys.argv[1])
count = len(calls.read_text()) + 1 if calls.exists() else 1
calls.write_text("x" * count)
if sys.argv[2] == "warning" and count == 2:
    sys.exit("the credential process refused once")
minutes = 12 if sys.argv[2] == "warning" and count == 1 else 600
expiry = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=minutes)
print(json.dumps({"Version": 1, "AccessKeyId": "x", "SecretAccessKey": "x",
                  "Expiration": expiry.isoformat()}))
"""


class _Restoring(NamedTuple):
    """A clone whose one stage, p/first, restores only from the row another clone pushed, and
    the environment its commands read that row in, with credentials from `_CREDENTIAL_PROCESS`."""

    clone: pathlib.Path
    home: pathlib.Path
    env: dict[str, str | None]
    calls: pathlib.Path


def _helper_restoring(tmp_path: pathlib.Path, endpoint: str, credentials: str) -> _Restoring:
    """A project committed with one remote, a fresh bucket on the moto server at `endpoint`
    (`buckets.s3_bucket`), whose clone at `tmp_path`/project runs p/first and pushes its row
    with plain keys; the clone at `tmp_path`/b/project then reads it through a profile whose
    credentials come from `_CREDENTIAL_PROCESS` with `credentials` (`warning` or `info`). Each
    command's report is 1,000 columns wide, so no line wraps."""
    bucket = buckets.s3_bucket(endpoint)
    base = {"AWS_ENDPOINT_URL": endpoint, "AWS_DEFAULT_REGION": "us-east-1", "COLUMNS": "1000"}
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(moto_remote.ONE_STAGE)
    (root / ".gitignore").write_text("/data/p/\n__pycache__/\n")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    url = bucket.remote.url
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", url))
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "project"))
    clone = tmp_path / "b" / "project"
    clone.parent.mkdir(parents=True)
    helpers.ok(helpers.run_cli(clone.parent, home, "git", "clone", "-q", str(root), str(clone)))
    keys = {
        **bucket.remote.env,
        "COLUMNS": "1000",
        "AWS_CONFIG_FILE": str(tmp_path / "no-config"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
    }
    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env=keys))
    helpers.ok(helpers.run_pivot(root, home, "push", "--remote-run-cache", extra_env=keys))
    script, calls, config = tmp_path / "credentials.py", tmp_path / "calls", tmp_path / "aws"
    script.write_text(_CREDENTIAL_PROCESS)
    config.write_text(
        f"[profile lw]\ncredential_process = {sys.executable} {script} {calls} {credentials}\n"
    )
    env: dict[str, str | None] = {
        **base,
        "AWS_PROFILE": "lw",
        "AWS_CONFIG_FILE": str(config),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_ACCESS_KEY_ID": None,
        "AWS_SECRET_ACCESS_KEY": None,
        "AWS_SESSION_TOKEN": None,
    }
    return _Restoring(clone, home, env, calls)


def _helper_lines(text: str, tmp_path: pathlib.Path) -> list[str]:
    """The lines of `text`, a command's output, with `tmp_path` as `<tmp>` and each duration as
    `<t>`. A log line that carries a traceback (its line breaks shown as `\\x0a`) is its first
    line and the line of the exception raised last, joined by ` … `: the frames between are
    the libraries'."""
    lines = list[str]()
    for line in text.replace(str(tmp_path), "<tmp>").splitlines():
        first, *rest = re.sub(r"\d+(\.\d+)?(ms|s)\b", "<t>", line).split("\\x0a")
        raised = [
            part
            for part in rest
            if part and not part[0].isspace() and not part.startswith(("Traceback", "During"))
        ]
        lines.append(f"{first} … {raised[-1]}" if raised else first)
    return lines


def _helper_reproduced(
    made: _Restoring,
    tmp_path: pathlib.Path,
    arguments: list[str],
    changed: bool,
    *,
    verbose: bool = False,
) -> tuple[list[str], list[str]]:
    """`pivot repro --remote-run-cache` with `arguments`, and `--verbose` where `verbose`, in
    the restoring clone, from a clean checkout, with `in.txt` changed where `changed` (so
    p/first's row read finds no row and the stage runs): its stdout lines, each JSON event as
    its type, and its stderr lines (`_helper_lines`)."""
    helpers.ok(helpers.run_cli(made.clone, made.home, "git", "clean", "-xdfq"))
    helpers.ok(helpers.run_cli(made.clone, made.home, "git", "checkout", "-q", "--", "."))
    if changed:
        (made.clone / "data" / "raw" / "in.txt").write_text("changed\n")
    made.calls.unlink(missing_ok=True)
    options = ["--verbose"] if verbose else []
    proc = helpers.run_pivot(
        made.clone,
        made.home,
        *options,
        "repro",
        "--remote-run-cache",
        *arguments,
        extra_env=made.env,
    )
    helpers.ok(proc)
    if "--json" in arguments:
        stdout = [event["type"] for event in helpers.jsonl_events(proc.stdout)]
    else:
        stdout = _helper_lines(proc.stdout, tmp_path)
    return stdout, _helper_lines(proc.stderr, tmp_path)


# The line a stage's worker process gives the WARNING aiobotocore logs where a refresh in the
# advisory window fails, as `_helper_lines` shows it
_ADVISORY_WARNING = (
    "WARNING: Refreshing temporary credentials failed during advisory refresh period. … "
    + "botocore.exceptions.CredentialRetrievalError: Error when retrieving credentials from "
    + "custom-process: the credential process refused once"
)
_DISCOVERED = "Discovered <tmp>/b/project/pipeline.py"
_CACHED, _RAN = "  [1/1] ○ p/first cached", "  [1/1] ✓ p/first done <t>"
_RESTORED_SUMMARY = [_DISCOVERED, "", "Summary: 0 ran, 1 cached, 0 blocked, 0 failed [<t> total]"]
_RAN_SUMMARY = [_DISCOVERED, "", "Summary: 1 ran, 0 cached, 0 blocked, 0 failed [<t> total]"]
_EVENTS = ["schema_version", "engine_state_changed", "stage_complete", "engine_state_changed"]
_RESTORED_EVENTS = [*_EVENTS, "execution_result"]
_RAN_EVENTS = [*_EVENTS[:2], "stage_start", *_EVENTS[2:], "execution_result"]
# Each `pivot repro` of `_helper_reproduced`: its options, and whether `in.txt` changed
_RUNS = {
    "restored": ([], False),
    "restored --show-output": (["--show-output"], False),
    "restored --json": (["--json"], False),
    "runs": ([], True),
    "runs --show-output": (["--show-output"], True),
    "runs --json": (["--json"], True),
}


def test_a_library_warning_of_a_runs_row_read_shows_under_its_stage_as_main_shows_it(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str]
) -> None:
    """A run's settle reads p/first's row through credentials whose advisory refresh fails
    once, so aiobotocore logs a WARNING and the read goes on: the stage restores from the row,
    or, with its input changed, finds none and runs. The stage shows the WARNING as `main`
    showed it, where the row read ran in the stage's worker process: streamed under the
    stage's name with `--show-output`, under the stage's line in the report of a stage that
    ran, never in the report of a restored stage, and in no JSON event, and none of it on
    stderr. Each output is the lines `main` gives for the same runs, but for the JSON events
    `main` gives a restored stage (a `stage_start` too) and the tracebacks, whose frames are
    the libraries' (`_helper_lines`)."""
    made = _helper_restoring(tmp_path, moto_services["s3"], "warning")

    shown = {
        name: _helper_reproduced(made, tmp_path, arguments, changed)
        for name, (arguments, changed) in _RUNS.items()
    }

    assert shown == {
        "restored": ([_CACHED], _RESTORED_SUMMARY),
        "restored --show-output": ([f"[p/first] {_ADVISORY_WARNING}", _CACHED], _RESTORED_SUMMARY),
        "restored --json": (_RESTORED_EVENTS, [_DISCOVERED]),
        "runs": ([_RAN, f"          {_ADVISORY_WARNING}"], _RAN_SUMMARY),
        "runs --show-output": ([f"[p/first] {_ADVISORY_WARNING}", _RAN], _RAN_SUMMARY),
        "runs --json": (_RAN_EVENTS, [_DISCOVERED]),
    }


def test_a_library_info_of_a_runs_row_read_shows_on_no_stream(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str]
) -> None:
    """A run's settle reads p/first's row through credentials that need no refresh, so the read
    logs only INFO records of its libraries, among them botocore's line naming the endpoint
    (`_helper_opening_logs`), which `pivot status --remote-run-cache` shows on stderr, its read
    its own. The run shows none of them, in the report, the `--show-output` stream, the JSON
    events or on stderr: each output is the lines `main` gives for the same runs, but for the
    JSON events `main` gives a restored stage (a `stage_start` too)."""
    made = _helper_restoring(tmp_path, moto_services["s3"], "info")
    _, endpoint_line = _helper_opening_logs(moto_services["s3"])
    status = helpers.run_pivot(
        made.clone, made.home, "status", "--remote-run-cache", extra_env=made.env
    )

    shown = {
        name: _helper_reproduced(made, tmp_path, arguments, changed)
        for name, (arguments, changed) in _RUNS.items()
    }

    assert endpoint_line in status.stderr, (endpoint_line, status.stderr)
    assert shown == {
        "restored": ([_CACHED], _RESTORED_SUMMARY),
        "restored --show-output": ([_CACHED], _RESTORED_SUMMARY),
        "restored --json": (_RESTORED_EVENTS, [_DISCOVERED]),
        "runs": ([_RAN], _RAN_SUMMARY),
        "runs --show-output": ([_RAN], _RAN_SUMMARY),
        "runs --json": (_RAN_EVENTS, [_DISCOVERED]),
    }


def _helper_opening_logs(endpoint: str) -> tuple[list[str], str]:
    """The DEBUG lines the libraries log in this process as a command opens an S3 session, and
    the INFO line botocore logs naming the endpoint as a client of it opens at `endpoint`, as the
    botocore that runs words them, so a row compares a command's stderr with them, not with a
    copy of one botocore's text. The environment is put back before a command runs."""
    root = logging.getLogger()
    kept = logging.handlers.BufferingHandler(capacity=100_000)
    level = root.level
    with pytest.MonkeyPatch.context() as patched:
        for name, value in (
            ("AWS_ENDPOINT_URL", endpoint),
            ("AWS_ACCESS_KEY_ID", "testing"),
            ("AWS_SECRET_ACCESS_KEY", "testing"),
            ("AWS_DEFAULT_REGION", "us-east-1"),
        ):
            patched.setenv(name, value)
        root.addHandler(kept)
        root.setLevel(logging.DEBUG)
        try:
            session = aioboto3.Session()
            opened = len(kept.buffer)

            async def open_client() -> None:
                async with session.client("s3"):
                    pass

            asyncio.run(open_client())
        finally:
            root.setLevel(level)
            root.removeHandler(kept)
    session_lines = [
        record.getMessage() for record in kept.buffer[:opened] if record.levelno == logging.DEBUG
    ]
    endpoint_line = next(
        record.getMessage()
        for record in kept.buffer[opened:]
        if record.levelno == logging.INFO and record.name == "botocore.configprovider"
    )
    return session_lines, endpoint_line


def test_a_verbose_repro_prints_the_lines_main_prints(
    tmp_path: pathlib.Path, moto_services: Mapping[str, str]
) -> None:
    """`pivot --verbose repro --remote-run-cache`, and the same with `--show-output`, restores
    p/first from the row another clone pushed, through credentials whose advisory refresh fails
    once. Each prints the lines `main` gives for the same run: on stdout the stage, and the
    library's WARNING streamed under the stage's name with `--show-output`; on stderr the
    libraries' DEBUG lines of opening the remote as the command starts (`_helper_opening_logs`)
    and of the run's event loop, and none of the row read, whose credential providers, the IMDS
    endpoint botocore chooses among them, are built as its client opens. Pivot's own line that
    the state directory's filesystem keeps no walk memo shows only where the test runs on such a
    filesystem, so it is left out."""
    made = _helper_restoring(tmp_path, moto_services["s3"], "warning")
    session_lines, _ = _helper_opening_logs(moto_services["s3"])
    stderr = [
        "Project root: <tmp>/b/project",
        _DISCOVERED,
        *session_lines,
        f"Using selector: {selectors.DefaultSelector.__name__}",
        "",
        "Summary: 0 ran, 1 cached, 0 blocked, 0 failed [<t> total]",
    ]

    shown = {
        name: _helper_reproduced(made, tmp_path, arguments, False, verbose=True)
        for name, arguments in (("-v", []), ("-v --show-output", ["--show-output"]))
    }

    assert {
        name: (stdout, [line for line in lines if not line.startswith("No .pvt walk memo: ")])
        for name, (stdout, lines) in shown.items()
    } == {
        "-v": ([_CACHED], stderr),
        "-v --show-output": ([f"[p/first] {_ADVISORY_WARNING}", _CACHED], stderr),
    }


class _Shown(logging.Handler):
    """A root handler that filters as the CLI's stderr handler does (`library_logs.shown`): the
    messages of the records it shows."""

    def __init__(self) -> None:
        super().__init__()
        self.addFilter(library_logs.shown)
        self.messages: list[str] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class _Ending(logging.Handler):
    """A root handler of the program's that, as it handles the record whose message is `message`,
    lets another read's block end (`leave`) and waits until it has (`left`)."""

    def __init__(self, message: str, leave: threading.Event, left: threading.Event) -> None:
        super().__init__()
        self._message: str = message
        self._leave: threading.Event = leave
        self._left: threading.Event = left

    @override
    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == self._message:
            self._leave.set()
            assert self._left.wait(10), "the other read's block did not end"


def test_a_library_warning_of_a_settle_read_keeps_its_line_while_another_reads_block_ends(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two settle reads at once. Read B's library WARNING is handled first by a handler of the
    program's on the root, ahead of the one the reads add there; while it runs, read A's block
    ends. B's warning still gives B its line, once, and A none, as nothing a block's end does
    makes Python skip the root's next handler for B's record; a handler that filters as the
    CLI's does shows neither read's library record."""
    root = logging.getLogger()
    a_in, a_leave, a_left = threading.Event(), threading.Event(), threading.Event()
    shown = _Shown()
    monkeypatch.setattr(root, "handlers", [shown, _Ending("B: a library warning", a_leave, a_left)])
    caplog.set_level(logging.INFO)
    kept: dict[str, list[str]] = {}

    def read_a() -> None:
        with library_logs.kept_for_stage() as lines:
            a_in.set()
            a_leave.wait(10)
        kept["a"] = lines
        a_left.set()

    def read_b() -> None:
        with library_logs.kept_for_stage() as lines:
            logging.getLogger("botocore.credentials").warning("B: a library warning")
        kept["b"] = lines

    a = threading.Thread(target=read_a, daemon=True)
    a.start()
    assert a_in.wait(10), "read A's block did not open"
    b = threading.Thread(target=read_b, daemon=True)
    b.start()
    b.join(10)
    a_leave.set()
    a.join(10)

    assert kept == {"a": [], "b": ["WARNING: B: a library warning"]}
    assert shown.messages == []


def _helper_pythons_last_resort(monkeypatch: pytest.MonkeyPatch, err: io.StringIO) -> None:
    """`logging.lastResort` as Python made it, writing to `sys.stderr`, which is `err`."""
    monkeypatch.setattr(sys, "stderr", err)


def _helper_programs_last_resort(monkeypatch: pytest.MonkeyPatch, err: io.StringIO) -> None:
    """A last resort of the program's own, of WARNING, writing to `err`, put in place once a
    read has ended, so after the process's first read."""
    with library_logs.kept_for_stage():
        pass
    resort = logging.StreamHandler(err)
    resort.setLevel(logging.WARNING)
    monkeypatch.setattr(logging, "lastResort", resort)


@pytest.mark.parametrize(
    "last_resort",
    [
        pytest.param(_helper_pythons_last_resort, id="pythons"),
        pytest.param(_helper_programs_last_resort, id="programs"),
    ],
)
def test_a_program_with_no_logging_set_up_prints_every_record_but_a_reads_library_lines(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    last_resort: Callable[[pytest.MonkeyPatch, io.StringIO], None],
) -> None:
    """A program that runs the engine in its own process and set up no logging (no root handler,
    root at WARNING): the last resort, Python's or one the program put in place after a read,
    prints Pivot's and a library's warnings logged with no read open, before a settle read's
    block and once it ended, and, while that block is open on another thread, the engine's
    warning for another stage, a library's warning logged on another thread, and Pivot's own
    warning inside the block, as `main` printed them; the library's warning inside the block it
    does not print, and the block keeps that warning's line. The library's loggers hold no
    handler (botocore's hold a `NullHandler`, so the last resort never takes their records)."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.WARNING)
    err = io.StringIO()
    last_resort(monkeypatch, err)
    logging.getLogger("pivot.remote.run_cache").warning("own, before the block")
    logging.getLogger("library.reads").warning("library, before the block")
    inside, logged = threading.Event(), threading.Event()
    kept: list[str] = []

    def read() -> None:
        with library_logs.kept_for_stage() as lines:
            inside.set()
            assert logged.wait(10), "the other thread's records were not logged"
            logging.getLogger("pivot.remote.run_cache").warning("own, inside the block")
            logging.getLogger("library.reads").warning("library, inside the block")
        kept.extend(lines)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert inside.wait(10), "the read's block did not open"
    logging.getLogger("pivot.engine.engine").warning("p/other: remote run cache miss")
    other = threading.Thread(
        target=lambda: logging.getLogger("library.other").warning("library, another thread"),
        daemon=True,
    )
    other.start()
    other.join(10)
    logged.set()
    reader.join(10)
    logging.getLogger("pivot.remote.run_cache").warning("own, after the block")
    logging.getLogger("library.reads").warning("library, after the block")

    assert err.getvalue().splitlines() == [
        "own, before the block",
        "library, before the block",
        "p/other: remote run cache miss",
        "library, another thread",
        "own, inside the block",
        "own, after the block",
        "library, after the block",
    ]
    assert kept == ["WARNING: library, inside the block"]


def _helper_filtered(monkeypatch: pytest.MonkeyPatch, logger: logging.Logger) -> None:
    """`logger` with a filter of the program's that passes only another logger's records, so it
    drops each of `logger`'s."""
    monkeypatch.setattr(logger, "filters", [logging.Filter(f"{logger.name}_elsewhere")])


def _helper_unpropagated(monkeypatch: pytest.MonkeyPatch, logger: logging.Logger) -> None:
    """`logger` passing no record on to its parents."""
    monkeypatch.setattr(logger, "propagate", False)


@pytest.mark.parametrize(
    ("never_at_the_root", "printed"),
    [
        pytest.param(_helper_filtered, [], id="filtered"),
        pytest.param(_helper_unpropagated, ["a library's warning"], id="unpropagated"),
    ],
)
def test_a_library_record_that_never_reaches_the_root_gives_its_stage_no_line(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    never_at_the_root: Callable[[pytest.MonkeyPatch, logging.Logger], None],
    printed: list[str],
) -> None:
    """Inside a settle read's block, a library logs a WARNING through a logger with no handler
    whose own filter drops it, or that passes no record to its parents. Neither reaches the
    root, whose handler in a stage's worker never saw such a record: the stage gets no line, a
    root handler that filters as the CLI's does shows nothing, and Python handles the record as
    it would outside the block, its last resort printing the one that does not propagate."""
    root = logging.getLogger()
    shown = _Shown()
    monkeypatch.setattr(root, "handlers", [shown])
    caplog.set_level(logging.INFO)
    err = io.StringIO()
    resort = logging.StreamHandler(err)
    resort.setLevel(logging.WARNING)
    monkeypatch.setattr(logging, "lastResort", resort)
    library = logging.getLogger("library.reads")
    monkeypatch.setattr(library, "handlers", [])
    never_at_the_root(monkeypatch, library)

    with library_logs.kept_for_stage() as lines:
        library.warning("a library's warning")

    assert (lines, shown.messages, err.getvalue().splitlines()) == ([], [], printed)


def test_a_record_a_program_makes_by_hand_inside_a_read_raises_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inside a settle read's block, a program makes a WARNING record with
    `logging.makeLogRecord`, which names no logger, and hands it to the root logger. Neither call
    raises; the record, which no Pivot logger made, gives the stage its line and does not show
    through a handler that filters as the CLI's does."""
    root = logging.getLogger()
    shown = _Shown()
    monkeypatch.setattr(root, "handlers", [shown])

    with library_logs.kept_for_stage() as lines:
        made = logging.makeLogRecord(
            {"msg": "made by hand", "levelno": logging.WARNING, "levelname": "WARNING"}
        )
        root.handle(made)

    assert (lines, shown.messages) == (["WARNING: made by hand"], [])


class _OwnTraceback(logging.Formatter):
    """A formatter of the program's own that writes each traceback as one line of its own."""

    @override
    def formatException(
        self,
        ei: tuple[type[BaseException], BaseException, TracebackType | None]
        | tuple[None, None, None],
    ) -> str:
        return "the program's own traceback"


def test_a_reads_line_leaves_a_library_records_traceback_to_the_programs_own_formatter(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Inside a settle read's block, the program adds a handler of its own to the root, after
    the one the read added there, and a library logs a WARNING with its error's traceback. The
    stage's line carries Python's traceback, and the program's handler, which comes after, still
    writes the traceback its own formatter gives."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    caplog.set_level(logging.INFO)
    written = io.StringIO()
    own = logging.StreamHandler(written)
    own.setFormatter(_OwnTraceback("%(message)s"))

    with library_logs.kept_for_stage() as lines:
        root.addHandler(own)
        try:
            raise ValueError("the library's error")
        except ValueError:
            logging.getLogger("library.reads").warning("a library's warning", exc_info=True)

    assert written.getvalue().splitlines() == ["a library's warning", "the program's own traceback"]
    assert [(line.splitlines()[0], line.splitlines()[-1]) for line in lines] == [
        ("WARNING: a library's warning", "ValueError: the library's error")
    ], lines


# A program that sets up the CLI's stderr handler (`cli._setup_logging`) and makes two settle
# reads, each printing its lines as one JSON list on stdout, with `{between}` run between them;
# each read logs a library's WARNING and INFO and Pivot's own WARNING
_TWO_READS = """\
import json
import logging

from pivot import cli, library_logs

saved = logging.getLogRecordFactory()
cli._setup_logging(verbose=False, quiet=False)


def read(name):
    with library_logs.kept_for_stage() as lines:
        logging.getLogger("botocore.credentials").warning("%s: a library's warning", name)
        logging.getLogger("botocore.credentials").info("%s: a library's info", name)
        logging.getLogger("pivot.remote.run_cache").warning("%s: Pivot's own warning", name)
    print(json.dumps(lines))


read("first")
{between}
read("second")
"""


@pytest.mark.parametrize(
    "between",
    [
        pytest.param(
            "logging.setLogRecordFactory(lambda *a, **k: logging.LogRecord(*a, **k))",
            id="factory-replaced",
        ),
        pytest.param("logging.setLogRecordFactory(saved)", id="factory-put-back"),
        pytest.param("logging.getLogger().handlers.clear()", id="root-handlers-cleared"),
    ],
)
def test_what_a_program_changes_after_a_read_leaves_the_next_reads_capture_on(
    tmp_path: pathlib.Path, between: str
) -> None:
    """A program, in a process of its own, sets up the CLI's stderr handler and makes two settle
    reads; between them it sets a record factory that calls none it replaced, puts back the
    factory it saved before its first read, or takes every handler off the root logger. The
    second read keeps its library WARNING's line as the first does, and stderr shows Pivot's own
    warning of each read and no library line: the CLI's handler shows the first, and the
    second's where it still stands, else Python's last resort."""
    (tmp_path / "home").mkdir()
    program = _TWO_READS.replace("{between}", between)

    proc = helpers.run_cli(tmp_path, tmp_path / "home", sys.executable, "-c", program, timeout=60)

    assert proc.returncode == 0, proc.stderr
    assert [json.loads(line) for line in proc.stdout.splitlines()] == [
        ["WARNING: first: a library's warning"],
        ["WARNING: second: a library's warning"],
    ], proc.stdout
    assert proc.stderr.splitlines() == [
        "first: Pivot's own warning",
        "second: Pivot's own warning",
    ], proc.stderr


def test_a_library_record_its_message_cannot_take_raises_into_no_row_read(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
) -> None:
    """As `pivot status` and then `pivot repro` read p/first's row through the profile's keys,
    a library logs a WARNING whose arguments its message cannot take, then one it can. The
    library's call returns, as where a stage's worker read the row (its handler drops a record
    it cannot format): the run finds no row and runs the stage as the prediction says, with
    the prediction's reason, and exits 0; the stage keeps the line of the WARNING that formats,
    and none of the other."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-source")
    remote = moto_remote.s3(moto_services, monkeypatch)
    resolve = aiobotocore.session.AioSession.get_credentials
    real = settle.settle_stage
    kept = dict[str, list[str]]()

    async def logging_as_it_resolves(session: aiobotocore.session.AioSession) -> object:
        logging.getLogger("botocore.pivot_row").warning("two arguments %s %s", "only one")
        logging.getLogger("botocore.pivot_row").warning("a library's warning")
        return await resolve(session)

    def settling(stage_name: str, *args: Any, **kwargs: Any) -> settle.Settled:
        try:
            return real(stage_name, *args, **kwargs)
        finally:
            kept[stage_name] = list(kwargs["remote_logs"])

    monkeypatch.setattr(aiobotocore.session.AioSession, "get_credentials", logging_as_it_resolves)
    monkeypatch.setattr(settle, "settle_stage", settling)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        status = runner.invoke(cli.cli, ["status", "--remote-run-cache", "--json"])
        repro = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--json"])

    assert (status.exit_code, repro.exit_code) == (0, 0), (status.output, repro.output)
    predicted = {
        row["name"]: (row["outcome"], row["reason"]) for row in json.loads(status.stdout)["stages"]
    }
    ran = {
        name: (event["outcome"], event["reason"])
        for name, event in helpers.completed_stages(repro.stdout).items()
    }
    assert predicted.get("p/first", (None, None))[0] == "run", predicted
    assert ran.get("p/first") == predicted["p/first"], (ran, predicted)
    assert kept == {"p/first": ["WARNING: a library's warning"]}, kept
