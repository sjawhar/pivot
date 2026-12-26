"""The log records of the libraries Pivot's S3 requests call while a run reads its remote's rows in
Pivot's own process (`library_logs`): none reaches the CLI's stderr, at any level; each WARNING
shows under the run's stage as a stage's worker process shows it (the human report, the
`--show-output` stream), and nothing below WARNING shows anywhere; a prediction's read, its
own, still shows its libraries' lines on stderr."""

from __future__ import annotations

import asyncio
import functools
import getpass
import json
import logging
import logging.handlers
import re
import selectors
import sys
import threading
from typing import TYPE_CHECKING, NamedTuple

import aioboto3
import aiobotocore.session
import pytest

from pivot import cli, skip
from pivot.executor import settle
from pivot.remote import run_cache
from tests import buckets, conftest, helpers
from tests.remote import moto_remote

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping

    import click.testing

# aiobotocore's own lookup of a session's credentials, which the rows' stand-ins for it call once
# they have logged
_GET_CREDENTIALS = aiobotocore.session.AioSession.get_credentials


def _helper_settle_read(
    url: str, root: pathlib.Path, _runner: click.testing.CliRunner, verbose: bool
) -> list[str]:
    """A run's settle reads p/first's row on the remote at `url` in Pivot's own process
    (`settle._RemoteRows`), under the stderr handler a command sets up (`cli._setup_logging`),
    which sets the root's level: the lines its read keeps for the stage's output."""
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
    logged = list[str]()
    cli._setup_logging(verbose=verbose, quiet=False)
    rows = settle._RemoteRows(
        run_cache.RemoteRef("origin", url), threading.Event(), root / "objects", None, logged
    )
    found, _ = rows.row(stage, "0" * 64)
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


def _helper_answered(_prompt: str) -> str:
    """The MFA code a prompt's user types."""
    return "123456"


async def _helper_logging_as_it_resolves(session: aiobotocore.session.AioSession) -> object:
    """`session`'s credentials, looked up once a library and Pivot have each logged a WARNING."""
    logging.getLogger("botocore.pivot_row").warning("a library's warning")
    logging.getLogger("pivot.pivot_row").warning("Pivot's own line")
    return await _GET_CREDENTIALS(session)


def _helper_noting(
    handler: cli._StderrHandler,
    noted: list[tuple[str, int, str]],
    write: bool,
    record: logging.LogRecord,
) -> None:
    """`cli._StderrHandler.emit` as a row stands it in: note `record` on `noted`, by logger,
    level and message, and, where `write`, write it to stderr as the handler does."""
    noted.append((record.name, record.levelno, record.getMessage()))
    if write:
        logging.StreamHandler.emit(handler, record)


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
    caplog: pytest.LogCaptureFixture,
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
    monkeypatch.setattr(getpass, "getpass", _helper_answered)
    monkeypatch.setattr(
        cli._StderrHandler, "emit", functools.partialmethod(_helper_noting, shown, False)
    )
    monkeypatch.setattr(
        aiobotocore.session.AioSession, "get_credentials", _helper_logging_as_it_resolves
    )
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    # Puts back, after the row, the root level `cli._setup_logging` sets
    caplog.set_level(logging.WARNING)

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
    monkeypatch.setattr(
        cli._StderrHandler, "emit", functools.partialmethod(_helper_noting, written, True)
    )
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


async def _helper_open_client(session: aioboto3.Session) -> None:
    """Open, and close, a client of `session` for S3."""
    async with session.client("s3"):
        pass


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
            asyncio.run(_helper_open_client(session))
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


async def _helper_logging_unformattable_as_it_resolves(
    session: aiobotocore.session.AioSession,
) -> object:
    """`session`'s credentials, looked up once a library has logged a WARNING whose arguments its
    message cannot take, then one it can."""
    logging.getLogger("botocore.pivot_row").warning("two arguments %s %s", "only one")
    logging.getLogger("botocore.pivot_row").warning("a library's warning")
    return await _GET_CREDENTIALS(session)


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
    the prediction's reason, and exits 0. `pivot repro --show-output`, in a project of its own
    on the same remote, streams under the stage the line of the WARNING that formats, and none
    of the other."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-source")
    remote = moto_remote.s3(moto_services, monkeypatch)
    monkeypatch.setattr(
        aiobotocore.session.AioSession,
        "get_credentials",
        _helper_logging_unformattable_as_it_resolves,
    )
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        status = runner.invoke(cli.cli, ["status", "--remote-run-cache", "--json"])
        repro = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--json"])
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        streamed = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--show-output"])

    assert (status.exit_code, repro.exit_code, streamed.exit_code) == (0, 0, 0), (
        status.output,
        repro.output,
        streamed.output,
    )
    predicted = {
        row["name"]: (row["outcome"], row["reason"]) for row in json.loads(status.stdout)["stages"]
    }
    ran = {
        name: (event["outcome"], event["reason"])
        for name, event in helpers.completed_stages(repro.stdout).items()
    }
    assert predicted.get("p/first", (None, None))[0] == "run", predicted
    assert ran.get("p/first") == predicted["p/first"], (ran, predicted)
    assert [line for line in streamed.stdout.splitlines() if "WARNING" in line] == [
        "[p/first] WARNING: a library's warning"
    ], streamed.stdout
