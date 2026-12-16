"""`pivot repro --push`: the run's coordinator (``Engine``) pushes each stage it finishes, the rows
of Table B that an engine run shows (B16-B18, B45, B49), and the bound on the requests its
pushes make at once.

Each test runs `pivot repro` in this process (``CliRunner``) on the chain project of
``test_shared_run_cache`` (p/first -> p/second -> p/third, each stage function adding its name to
a log), whose one remote is a fresh bucket on moto (S3) or on fake-gcs-server (GCS, which needs
Docker: skipped without it, run in CI). The pushes run in this process, so a recorder
(``test_remote_run_cache._record``) sees each call they make, and a patch on a backend method
changes what the remote answers them; the stages run in worker processes. B12's `pivot repro
--push` half is in ``test_remote_run_cache``.
"""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import cli, exceptions
from pivot.remote import protocol, run_cache
from tests import conftest, helpers
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    import pathlib

    import click.testing
    from pytest_mock import MockerFixture

type _Remote = restores._Remote

_REMOTE = restores._REMOTE
_CHAIN = shared._CHAIN


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> _Remote:
    """A remote on a fresh bucket (``test_remote_run_cache.open_test_remote``)."""
    return restores.open_test_remote(request, request.param)


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


def _row_key(remote: _Remote, stage: str, run_key: str) -> str:
    """The name of ``stage``'s row on ``remote`` at ``run_key``."""
    return f"{remote.prefix}ac/{stage}/{run_key}.json"


def _reported_keys(runner: click.testing.CliRunner, *targets: str) -> dict[str, str]:
    """The run key each stage reports in `pivot repro --jsonl` of ``targets`` (every stage, with
    none). A text-mode run names no key; this run, after it, skips each stage that run finished,
    at that run's key."""
    return helpers.run_keys(_ok(runner.invoke(cli.cli, ["repro", "--jsonl", *targets])).stdout)


def _failure(stage: str, detail: str) -> str:
    """The line that names a failed push."""
    return f"Run-cache push failed for {stage}: {detail}"


def test_repro_push_does_not_push_a_stage_restored_from_the_remote(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """B16: one clone ran the chain and pushed its rows. A second clone's `pivot repro
    --remote-run-cache --push` restores every stage from the remote and pushes none of them: it
    reads the rows it restores and writes nothing to the remote, and its push line counts
    nothing."""
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url)
        _ok(runner.invoke(cli.cli, ["repro"]))
        _ok(runner.invoke(cli.cli, ["push", "--remote-run-cache"]))
    rows_before = restores._row_names(remote)
    calls = restores._record(mocker, remote)

    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url)
        result = _ok(runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--push"]))

    assert shared._ran(log) == list(_CHAIN), "the second clone ran no stage"
    assert result.stdout.splitlines()[-1] == shared.pushed_line(_REMOTE)
    writes = {"put_run_cache_entry", "replace_run_cache_entry", "upload_batch", "upload_file"}
    written = [call for call in calls if call.method in writes]
    assert written == [], "nothing restored from the remote is pushed"
    assert {call.method for call in calls} >= {"get_run_cache_body"}, calls
    assert restores._row_names(remote) == rows_before


def test_repro_push_pushes_no_blocked_stage(
    remote: _Remote, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """B17: p/second fails, so p/third is blocked. `pivot repro --push` pushes p/first alone:
    neither the failed stage nor the blocked one; the run exits 1 for the failed stage."""
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url)
        pipeline = (root / "pipeline.py").read_text()
        failing = pipeline.replace(
            '    return first + "!"\n', '    raise RuntimeError("p/second fails")\n', 1
        )
        assert failing != pipeline
        (root / "pipeline.py").write_text(failing)
        result = runner.invoke(cli.cli, ["repro", "--push"])
        assert result.exit_code == 1, result.output
        first_row = _row_key(remote, "p/first", _reported_keys(runner, "p/first")["p/first"])

    assert shared._ran(log) == ["p/first", "p/second"]
    assert result.stdout.splitlines()[-1] == shared.pushed_line(_REMOTE, created=1)
    assert restores._row_names(remote) == [first_row]


@pytest.mark.parametrize(
    "flags", [pytest.param(("--keep-going",), id="keep-going"), pytest.param((), id="fail-fast")]
)
def test_a_failed_repro_push_is_named_and_exits_non_zero(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    flags: tuple[str, ...],
) -> None:
    """B18: the remote refuses p/first's row (403). Every stage still runs, under --keep-going
    and under --fail-fast alike: a push failure is no stage failure. The failure is logged at
    ERROR as it happens and named again after the summary, with the stage and the cause, and the
    command exits 1."""
    backend = type(remote)
    create = backend.put_run_cache_entry
    refusal = exceptions.RemoteAccessDeniedError("Access denied (403): storage.objects.create")

    async def refuse_first(self: _Remote, stage_name: str, run_key: str, body: bytes) -> bool:
        if stage_name == "p/first":
            raise refusal
        return await create(self, stage_name, run_key, body)  # pyright: ignore[reportArgumentType] - self is the backend's instance

    mocker.patch.object(backend, "put_run_cache_entry", refuse_first)
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url)
        result = runner.invoke(cli.cli, ["repro", "--push", *flags])
        assert result.exit_code == 1, result.output
        run_keys = _reported_keys(runner)
        key = run_keys["p/first"]
        later_rows = sorted(_row_key(remote, stage, run_keys[stage]) for stage in _CHAIN[1:])

    assert shared._ran(log) == list(_CHAIN)
    assert result.stdout.splitlines()[-1] == shared.pushed_line(_REMOTE, created=2, failed=1)
    failure = _failure(
        "p/first",
        f"the row {remote.url}/ac/p/first/{key}.json could not be written: "
        + exceptions.describe_error(refusal),
    )
    stderr = result.stderr.splitlines()
    assert stderr[-1] == failure
    assert stderr.count(failure) == 2, "logged as it happened, and named after the summary"
    assert restores._row_names(remote) == later_rows


_PUSH_EXCEPTION_PROBE = r"""
import sys
import unittest.mock

from pivot import cli
from pivot.remote import protocol

url = sys.argv.pop(1)
with unittest.mock.patch.object(
    type(protocol.open_remote(url)),
    "bulk_exists",
    autospec=True,
    side_effect=ValueError("bad path q/\ud800\nat https://example.com/object"),
):
    cli.cli()
"""


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param((), id="plain"),
        pytest.param(("--json",), id="json"),
        pytest.param(("--jsonl",), id="jsonl"),
    ],
)
def test_an_unexpected_push_failure_with_a_lone_surrogate_stays_printable(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    flags: tuple[str, ...],
) -> None:
    """Even a strict UTF-8 terminal receives printable unexpected push failures."""
    home = tmp_path / "push-home"
    home.mkdir()
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url)
        result = helpers.run_cli(
            root,
            home,
            sys.executable,
            "-c",
            _PUSH_EXCEPTION_PROBE,
            remote.url,
            "repro",
            "--push",
            *flags,
            extra_env={"PYTHONIOENCODING": "utf-8:strict"},
        )

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert shared._ran(log) == list(_CHAIN), "a failed push must not stop stage execution"
    failures = [line for line in result.stderr.splitlines() if "Run-cache push failed for " in line]
    assert len(failures) == 2 * len(_CHAIN), result.stderr
    for stage in _CHAIN:
        named = [line for line in failures if f"for {stage}:" in line]
        assert len(named) == 2, result.stderr
        assert all("q/\\ud800" in line for line in named), named
        assert all("example.com/object" in line for line in named), named
    assert "Traceback" not in output
    # run_cli decodes the child's bytes with errors="replace": any that are not UTF-8 show as
    # U+FFFD
    assert "\ufffd" not in output, output
    if flags:
        assert set(shared._outcomes(result.stdout)) == set(_CHAIN)
    assert restores._row_names(remote) == []


def test_no_commit_push_sends_only_committed_stages(
    remote: _Remote, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """B45: p/first ran before, so `pivot repro --push --no-commit` skips it on its matching lock
    and pushes its objects and row; p/second and p/third run, commit nothing, and are counted
    not committed. The command exits 0."""
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url)
        ran_first = _ok(runner.invoke(cli.cli, ["repro", "--jsonl", "p/first"]))
        result = _ok(runner.invoke(cli.cli, ["repro", "--push", "--no-commit"]))
        first_row = _row_key(remote, "p/first", helpers.run_keys(ran_first.stdout)["p/first"])
        objects = shared._output_hashes(root, "p/first")

    assert shared._ran(log) == list(_CHAIN)
    assert result.stdout.splitlines()[-1] == shared.pushed_line(_REMOTE, created=1, not_committed=2)
    assert restores._row_names(remote) == [first_row]
    assert restores._on_remote(remote, objects) == objects


def _unreachable_detail(url: str, objects: set[str]) -> str:
    """The cause a push names when the backend at ``url`` cannot be reached to ask for
    ``objects``: the backend's own message (a ``RemoteConnectionError`` once its retries are
    spent), on one line."""
    try:
        asyncio.run(protocol.open_remote(url).bulk_exists(sorted(objects)))
    except exceptions.RemoteConnectionError as error:
        why = " ".join(exceptions.describe_error(error).split()).rstrip(".")
        return f"the remote could not say which of the stage's objects it holds: {why}"
    raise AssertionError(f"{url} answered")


@pytest.mark.parametrize(
    ("url", "env"),
    [
        pytest.param(
            "s3://unreachable-bucket/cache",
            {"AWS_ENDPOINT_URL": restores._REFUSED, **restores._AWS_KEYS},
            id="s3",
        ),
        pytest.param(
            "gs://unreachable-bucket/cache", {"STORAGE_EMULATOR_HOST": restores._REFUSED}, id="gcs"
        ),
    ],
)
def test_repro_push_to_an_unreachable_remote_names_each_failed_push(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    env: dict[str, str],
) -> None:
    """B49: the remote refuses every connection, and a failed request is not retried. Every
    stage runs; each stage's push tries and fails, each named after the summary (the
    once-per-run rule is for row reads alone), and the command exits 1."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, url)
        result = runner.invoke(cli.cli, ["repro", "--push"])
        assert result.exit_code == 1, result.output
        expected = [
            _failure(stage, _unreachable_detail(url, shared._output_hashes(root, stage)))
            for stage in sorted(_CHAIN)
        ]

    assert shared._ran(log) == list(_CHAIN)
    assert result.stdout.splitlines()[-1] == shared.pushed_line(_REMOTE, failed=3)
    assert result.stderr.splitlines()[-3:] == expected
    for text in restores._CLIENT_TEXTS:
        assert text not in result.output, text


def test_repro_push_keeps_its_requests_at_once_within_remote_jobs(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """With ``remote.jobs`` 4, the chain ran before without pushing, so `pivot repro --push` skips
    each stage on its lock in quick succession and pushes each: two stages at once, each asking
    the backend for 2 requests at once (``run_cache.push_slots``), so no more than 4 requests are
    ever in flight, not 4 stages of 4 requests each."""
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, log, remote.url, jobs=4)
        _ok(runner.invoke(cli.cli, ["repro"]))
        load = restores._track_load(mocker, remote, "put_run_cache_entry")
        calls = restores._record(mocker, remote)
        result = _ok(runner.invoke(cli.cli, ["repro", "--push"]))

    assert shared._ran(log) == list(_CHAIN), "the second run ran no stage"
    assert result.stdout.splitlines()[-1] == shared.pushed_line(_REMOTE, created=3)
    assert load.peak_held == 2, "two stages' rows were written at once"
    assert load.peak <= 4
    assert {call.arguments["concurrency"] for call in calls if "concurrency" in call.arguments} == {
        2
    }, "each stage's push asks for 2 requests at once"


def test_push_slots_share_remote_jobs() -> None:
    """``run_cache.push_slots`` gives the stage pushes at once and the requests at once of each:
    their product never exceeds ``remote.jobs`` and falls short of it by less than its square
    root, each at least 1."""
    for jobs in range(1, 401):
        slots = run_cache.push_slots(jobs)
        assert min(slots) >= 1, (jobs, slots)
        assert jobs - jobs**0.5 < slots.stages * slots.jobs <= jobs, (jobs, slots)
    assert run_cache.push_slots(20) == run_cache.PushSlots(4, 5), "remote.jobs' default"


def test_push_sends_rows_of_two_stages_at_once_within_remote_jobs(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """A clone ran the chain, with ``remote.jobs`` 4. `pivot push --remote-run-cache` sends the
    objects (4 requests at once), then the three stages' rows, two stages at once, each asking
    the backend for 2 requests at once (``run_cache.push_slots``): never more than 4 requests in
    flight. The row line counts the three rows created."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        restores._chain_project(root, tmp_path / "stage-runs.log", remote.url, jobs=4)
        _ok(runner.invoke(cli.cli, ["repro"]))
        load = restores._track_load(mocker, remote, "put_run_cache_entry")
        calls = restores._record(mocker, remote)
        result = _ok(runner.invoke(cli.cli, ["push", "--remote-run-cache"]))

    assert load.peak_held == 2, "two stages' rows were written at once"
    assert load.peak <= 4
    assert [call.arguments["concurrency"] for call in calls if call.method == "bulk_exists"] == [
        4,
        2,
        2,
        2,
    ], "the objects' check, then each stage's"
    assert result.stdout.splitlines()[-1] == shared.rows_line(_REMOTE, created=3)
