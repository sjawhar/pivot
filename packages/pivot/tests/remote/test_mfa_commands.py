"""Pivot's commands at an S3 remote whose profile asks an MFA code: a remote row read whose code
cannot be read, on every surface that reads one; what `pivot repro` and a prediction print on
stderr around that prompt; and one Ctrl-C at the prompt of a `pivot repro` whose two settles
each read a row."""

from __future__ import annotations

import asyncio
import getpass
import json
import logging
import os
import signal
import subprocess
import sys
from typing import TYPE_CHECKING

import aiobotocore.session
import pytest
import yaml

from pivot import api, cli, discovery
from tests import buckets, conftest, helpers
from tests.remote import moto_remote, pseudo_terminal

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping

    import click.testing


type _Decided = tuple[object, object, list[str]]
"""p/first's outcome and reason on a surface, and each line it gives naming a remote row's miss."""


def _helper_missed(lines: list[str]) -> list[str]:
    """Each of `lines` that names a remote row's miss."""
    return [line for line in lines if "remote run cache miss" in line]


def _helper_status(
    runner: click.testing.CliRunner, _root: pathlib.Path, _caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot status --remote-run-cache --json`, its miss lines on its stderr."""
    result = runner.invoke(cli.cli, ["status", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)["stages"]
    (row,) = [row for row in rows if row["name"] == "p/first"]
    return row["outcome"], row["reason"], _helper_missed(result.stderr.splitlines())


def _helper_dry_run(
    runner: click.testing.CliRunner, _root: pathlib.Path, _caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot repro --dry-run --remote-run-cache --json`, its miss lines on its stderr."""
    result = runner.invoke(cli.cli, ["repro", "--dry-run", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    row = json.loads(result.stdout)["stages"]["p/first"]
    return row["outcome"], row["reason"], _helper_missed(result.stderr.splitlines())


def _helper_stage_decisions(
    _runner: click.testing.CliRunner, root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot.api.stage_decisions(remote_run_cache=True)`, its miss lines logged."""
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None
    rows = api.stage_decisions(pipeline, remote_run_cache=True)
    (row,) = [row for row in rows if row["stage"] == "p/first"]
    logged = [record.getMessage() for record in caplog.records]
    return row["outcome"], row["reason"], _helper_missed(logged)


def _helper_repro(
    runner: click.testing.CliRunner, _root: pathlib.Path, _caplog: pytest.LogCaptureFixture
) -> _Decided:
    """`pivot repro --remote-run-cache --json`, which exits 0 once the stage ran, in a worker
    process, its miss lines on its stderr."""
    result = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--json"])
    assert result.exit_code == 0, result.output
    event = helpers.completed_stages(result.stdout)["p/first"]
    return event["outcome"], event["reason"], _helper_missed(result.stderr.splitlines())


@pytest.mark.filterwarnings("ignore::getpass.GetPassWarning")
@pytest.mark.parametrize(
    "decided",
    [
        pytest.param(_helper_status, id="status"),
        pytest.param(_helper_dry_run, id="dry-run"),
        pytest.param(_helper_stage_decisions, id="stage-decisions"),
        pytest.param(_helper_repro, id="repro"),
    ],
)
def test_an_mfa_code_unreadable_at_the_end_of_input_is_a_row_miss_that_names_its_cause(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
    decided: Callable[[click.testing.CliRunner, pathlib.Path, pytest.LogCaptureFixture], _Decided],
) -> None:
    """A remote row read whose profile asks an MFA code that `getpass` cannot read (no
    terminal, stdin at the end of its input) fails as a read of the remote row: the stage is a
    miss that runs, not a failed stage, in `pivot status`, the dry run, `stage_decisions` and
    `pivot repro`, which exits 0 with the stage run. The reason, and the one line each gives
    the miss, name the cause, `getpass`'s `EOFError`, whose own text is empty."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    remote = moto_remote.s3(moto_services, monkeypatch)
    pseudo_terminal.without_terminal(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        outcome, reason, missed = decided(runner, root, caplog)
    cause = f"Cannot set up S3 access for {remote.url}: EOFError"

    assert (outcome, reason) == ("run", f"No previous run; remote run cache: {cause}")
    assert [line.endswith(f": {cause}. The stage runs.") for line in missed] == [True], missed


@pytest.mark.filterwarnings("ignore::getpass.GetPassWarning")
@pytest.mark.parametrize("arguments", [["--json"], []], ids=["json", "human"])
def test_a_repro_whose_mfa_code_is_unreadable_prints_only_its_miss_line_after_the_prompt(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    arguments: list[str],
) -> None:
    """`pivot repro --remote-run-cache`, in its JSON and its human form, reads its stage's row
    through a profile whose MFA code `getpass` cannot read (no terminal, stdin at the end of its
    input). Its stderr holds, before the prompt, the line naming the pipeline it found and
    `getpass`'s warning that input may be echoed; after the prompt, the one line that names the
    miss, and in the human form the run's summary. No record of a library shows there, at any
    level: neither the credentials botocore finds as resolution starts nor the warning
    aiobotocore logs for the failed refresh, as a stage's worker process sends none to stderr."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    remote = moto_remote.s3(moto_services, monkeypatch)
    pseudo_terminal.without_terminal(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        result = runner.invoke(cli.cli, ["repro", "--remote-run-cache", *arguments])
    before, prompt, after = result.stderr.partition(moto_remote.MFA_PROMPT)
    shown = [line for line in after.splitlines() if line]
    cause = f"Cannot set up S3 access for {remote.url}: EOFError"

    assert (result.exit_code, prompt) == (0, moto_remote.MFA_PROMPT), result.output
    assert before.splitlines() == [
        f"Discovered {root / 'pipeline.py'}",
        "Warning: Password input may be echoed.",
    ], result.stderr
    assert [line.endswith(f": {cause}. The stage runs.") for line in shown[:1]] == [True], shown
    assert [
        line.startswith("Summary: 1 ran, 0 cached, 0 blocked, 0 failed") for line in shown[1:]
    ] == ([] if arguments else [True]), shown


def _helper_found_lines(caplog: pytest.LogCaptureFixture) -> tuple[list[str], list[str]]:
    """The INFO lines the libraries log in this process as a session finds the keys of the
    profile `pivot-source` in the AWS config file in use, then those they log as a client of it
    opens at the endpoint in use, as the botocore that runs words them, so a row compares a
    command's lines with them, not with a copy of one botocore's text. The profile in use is put
    back before a command runs; `caplog` puts back the root's level after the row."""
    caplog.set_level(logging.INFO)
    begun = len(caplog.records)
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("AWS_PROFILE", "pivot-source")
        session = aiobotocore.session.get_session()

        async def open_client() -> int:
            await session.get_credentials()
            resolved = len(caplog.records)
            async with session.create_client("s3"):
                pass
            return resolved

        resolved = asyncio.run(open_client())
    records = caplog.records
    return (
        [
            record.getMessage()
            for record in records[begun:resolved]
            if record.levelno == logging.INFO
        ],
        [record.getMessage() for record in records[resolved:] if record.levelno == logging.INFO],
    )


@pytest.mark.parametrize("command", [["status"], ["repro", "--dry-run"]], ids=["status", "dry-run"])
def test_a_predictions_s3_client_opens_before_its_mfa_prompt_shows(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    runner: click.testing.CliRunner,
    command: list[str],
) -> None:
    """`pivot status` and the dry run read the stage's row in their own process through a
    profile that asks an MFA code, answered: on stderr, the libraries' lines of that read show
    as `main` shows them, the credentials found in the config, then the S3 client's endpoint,
    then the prompt, as the read's first client opens before its credentials resolve."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    remote = moto_remote.s3(moto_services, monkeypatch)
    found_keys, found_endpoint = _helper_found_lines(caplog)
    shown = list[str]()

    def recorded(_handler: logging.Handler, record: logging.LogRecord) -> None:
        if record.name.partition(".")[0] != "pivot":
            shown.append(record.getMessage())

    def answered(prompt: str) -> str:
        shown.append(prompt)
        return "123456"

    monkeypatch.setattr(cli._StderrHandler, "emit", recorded)
    monkeypatch.setattr(getpass, "getpass", answered)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        result = runner.invoke(cli.cli, [*command, "--remote-run-cache", "--json"])

    assert result.exit_code == 0, result.output
    assert (shown[:1], shown[1:2], shown[2:3]) == (
        found_keys[:1],
        found_endpoint[:1],
        [moto_remote.MFA_PROMPT],
    ), (shown, found_keys, found_endpoint)


@pytest.mark.filterwarnings("ignore::getpass.GetPassWarning")
@pytest.mark.parametrize("command", [["status"], ["repro", "--dry-run"]], ids=["status", "dry-run"])
def test_a_prediction_whose_mfa_code_is_unreadable_logs_its_failed_refresh_as_it_happened(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    command: list[str],
) -> None:
    """`pivot status` and the dry run read the stage's row in their own process, so the warning
    aiobotocore logs for a refresh whose MFA code `getpass` cannot read shows on stderr with its
    traceback: the errors that left no code, and none of the check `reads.run_async` makes for a
    running event loop, which the read's errors do not come from."""
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    remote = moto_remote.s3(moto_services, monkeypatch)
    pseudo_terminal.without_terminal(monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        moto_remote.one_stage_project(root, remote.url)
        result = runner.invoke(cli.cli, [*command, "--remote-run-cache", "--json"])

    assert result.exit_code == 0, result.output
    assert "Refreshing temporary credentials failed" in result.stderr, result.stderr
    assert "no running event loop" not in result.stderr, result.stderr


_TWO_STAGES = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def second(text: str) -> str:
    return text.lower()


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    first(text)
    second(text)
"""


def _helper_two_stage_project(root: pathlib.Path, url: str) -> None:
    """A project at `root` whose two stages, p/first and p/second, each read `in.txt` alone,
    with one remote at `url` and two workers, so a run settles both stages at once."""
    (root / "pipeline.py").write_text(_TWO_STAGES)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": url}, "core": {"max_workers": 2}})
    )


# The program a `pivot repro` subprocess runs: Pivot's CLI, in a session with no terminal, so a
# run's prompt reads through `getpass`, which here writes each prompt to stderr, as `getpass` does
# with no terminal, and adds the name of the thread that reads it to the file `asked`. The user
# presses no key, so each prompt reads on, and presses Ctrl-C once, 2 s into the first prompt, as
# a SIGINT to the process: by then the run's other settle has started its own row read.
_INTERRUPTED_PROMPT = """\
import getpass
import os
import signal
import sys
import threading
import time

from pivot import cli

shown = []


def interrupted(prompt="Password: ", stream=None):
    shown.append(threading.current_thread().name)
    with open({asked!r}, "a") as asked:
        asked.write(shown[-1] + "\\n")
    sys.stderr.write(prompt)
    sys.stderr.flush()
    if len(shown) == 1:
        time.sleep(2)
        os.kill(os.getpid(), signal.SIGINT)
    while True:
        time.sleep(60)


getpass.getpass = interrupted
cli._console_main()
"""
# The seconds `pivot repro` has, from its start, to end after the Ctrl-C at its prompt
_BOUND = 60


def _helper_interrupted_repro(
    root: pathlib.Path, scratch: pathlib.Path, arguments: list[str]
) -> tuple[int | None, list[str], str, str]:
    """`pivot repro --remote-run-cache` with `arguments` in `root`, in a session of its own, its
    `getpass` that of `_INTERRUPTED_PROMPT`, with the AWS profile `pivot-mfa`: its exit code,
    `None` where it still ran `_BOUND` seconds after it started and was killed with its process
    group; the thread each prompt showed on, in order; and its stdout and stderr."""
    asked, out, err = scratch / "asked", scratch / "repro.out", scratch / "repro.err"
    program = _INTERRUPTED_PROMPT.format(asked=str(asked))
    home = scratch / "home"
    home.mkdir()
    with out.open("wb") as stdout, err.open("wb") as stderr:
        proc = subprocess.Popen(
            [sys.executable, "-P", "-c", program, "repro", "--remote-run-cache", *arguments],
            cwd=root,
            env=helpers.cli_env(home, AWS_PROFILE="pivot-mfa"),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    try:
        ended = proc.wait(timeout=_BOUND)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        ended = None
    shown = asked.read_text().splitlines() if asked.exists() else []
    return ended, shown, out.read_text(errors="replace"), err.read_text(errors="replace")


@pytest.mark.parametrize(
    ("arguments", "cancelled"),
    [pytest.param(["--json"], [], id="json"), pytest.param([], ["Cancelled."], id="human")],
)
def test_one_ctrl_c_at_a_runs_mfa_prompt_ends_both_its_settles_with_no_other_prompt(
    tmp_path: pathlib.Path,
    moto_services: Mapping[str, str],
    monkeypatch: pytest.MonkeyPatch,
    runner: click.testing.CliRunner,
    arguments: list[str],
    cancelled: list[str],
) -> None:
    """`pivot repro --remote-run-cache`, run as the CLI in a process and session of its own, in
    a project whose two independent stages each restore only from the row another clone pushed,
    through a profile that assumes its role with an MFA code: the run settles both stages at
    once, and each settle's row read opens its own session, which asks its own code. The first
    prompt reads on the run's prompt thread, and one Ctrl-C, which reaches the main thread, ends
    the run within the bound with no other prompt shown: exit 0, `Cancelled.` in the human form,
    no stage run, and nothing on stderr after the prompt."""
    bucket = buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_two_stage_project(root, bucket.remote.url)
        for command in (["repro"], ["push", "--remote-run-cache"]):
            pushed = runner.invoke(cli.cli, command)
            assert pushed.exit_code == 0, pushed.output
    rows = bucket.client.list_objects_v2(Bucket=bucket.name, Prefix="cache/ac/p/")
    assert len(rows["Contents"]) == 2, rows
    (tmp_path / "aws").mkdir()
    moto_remote.use_profile(tmp_path / "aws", monkeypatch, moto_remote.MFA_PROFILES, "pivot-mfa")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _helper_two_stage_project(root, bucket.remote.url)
        ended, shown, stdout, stderr = _helper_interrupted_repro(root, tmp_path, arguments)
        outputs = [str(path.relative_to(root)) for path in (root / "data" / "p").rglob("*")]
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    ran = [event["stage"] for event in events if event.get("status") == "ran"]
    _, prompt, after = stderr.partition(moto_remote.MFA_PROMPT)

    assert ended is not None, (
        f"`pivot repro` still ran {_BOUND} s after it started and was killed; its prompts "
        + f"showed on {shown}:\n{stderr}"
    )
    assert (ended, shown, prompt) == (0, ["pivot-credential-prompt"], moto_remote.MFA_PROMPT), (
        stderr
    )
    assert after.strip() == "", stderr
    assert [line for line in stdout.splitlines() if line == "Cancelled."] == cancelled, stdout
    assert (ran, outputs) == ([], []), stdout
