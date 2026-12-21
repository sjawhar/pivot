"""`pivot repro --push` pushes a stage it finished without writing into the cache, so the push
of one stage cannot change what a later stage of the same run decides.

p/tree writes a directory whose a.txt differs on each run; p/keep copies x.txt, which holds the
bytes of a listing of p/tree's directory, so p/keep's output is that listing's cache object. A
push reads such a listing in two ways: from the remote, where another clone's row at p/tree's
key names it, to check that row; and from the listing file committed beside p/tree's lock, when
the cache lacks it, to send it. Each test runs `pivot repro` in this process (``CliRunner``),
with one worker: the pushes and each stage's settle run here, the stages in worker processes.
The remote is a fresh bucket on moto (S3) or on fake-gcs-server (GCS, which needs Docker:
skipped without it, run in CI).
"""

from __future__ import annotations

import asyncio
import functools
import json
import threading
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from pivot import cli
from pivot.executor import settle
from pivot.remote import run_cache
from pivot.storage import cache
from tests import conftest, helpers
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    import pathlib

    import click.testing
    from pytest_mock import MockerFixture

    from pivot.remote import protocol

type _Remote = restores._Remote

_REMOTE = restores._REMOTE
# How long a held settle waits for the push it waits on
_PUSH_SECONDS = 120.0

_PIPELINE = """\
import uuid
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree(text: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": text.upper() + uuid.uuid4().hex, "b.txt": text.lower()}


@stage
def keep(a: str, blob: str) -> str:
    return blob


with Pipeline("p") as pipeline:
    keep(tree(pipeline.input("in.txt", t=str))["a.txt"], pipeline.input("x.txt", t=str))
"""


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> _Remote:
    """A remote on a fresh bucket (``test_remote_run_cache.open_test_remote``)."""
    return restores.open_test_remote(request, request.param)


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


def _project(root: pathlib.Path, url: str, blob: bytes) -> None:
    """Make ``root`` the project: its pipeline, in.txt, x.txt holding ``blob``, one worker, and
    its one remote, ``origin``, at ``url``, whose failed requests are not retried."""
    (root / "pipeline.py").write_text(_PIPELINE)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "in.txt").write_text("hello\n")
    (raw / "x.txt").write_bytes(blob)
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump(
            {"core": {"max_workers": 1}, "remotes": {_REMOTE: url}, "remote": {"retries": 0}}
        )
    )


def _settle_after_push(
    mocker: MockerFixture, pushed_stage: str, held_stage: str
) -> dict[str, run_cache.RowPush]:
    """Hold the settle of ``held_stage`` until the run's push of ``pushed_stage`` has ended, so
    every read of that push comes before that stage's decision whatever the threads' timing.
    Returns what each push of the run did, by stage, filled in as each push ends."""
    ended = threading.Event()
    pushes = dict[str, run_cache.RowPush]()
    push_stage = run_cache.push_stage
    settle_stage = settle.settle_stage

    @functools.wraps(push_stage)
    async def push_then_note(
        remote: protocol.RemoteStorage,
        cache_dir: pathlib.Path,
        stage_name: str,
        row: run_cache.StageRow | run_cache.RowPush,
        *,
        jobs: int,
    ) -> run_cache.RowPush:
        try:
            pushes[stage_name] = await push_stage(remote, cache_dir, stage_name, row, jobs=jobs)
        finally:
            if stage_name == pushed_stage:
                ended.set()
        return pushes[stage_name]

    @functools.wraps(settle_stage)
    def settle_after_push(stage_name: str, *args: Any, **kwargs: Any) -> settle.Settled:  # noqa: ANN401 - forwards settle_stage's own arguments
        if stage_name == held_stage:
            if kwargs.get("inline", False):
                # The push runs on the event loop's thread, which this settle must not hold
                raise settle.MustWait(f"{held_stage} waits for the push of {pushed_stage}")
            assert ended.wait(_PUSH_SECONDS), f"the push of {pushed_stage} did not end"
        return settle_stage(stage_name, *args, **kwargs)

    mocker.patch.object(run_cache, "push_stage", push_then_note)
    mocker.patch.object(settle, "settle_stage", settle_after_push)
    return pushes


type _Seen = dict[str, tuple[object, object, object]]  # each stage's outcome, run key and reason


def _outcomes(dry_run: click.testing.Result, pushed: click.testing.Result) -> tuple[_Seen, _Seen]:
    """What `pivot repro --dry-run --json` predicted for each stage, and what the run's
    `--jsonl` then reported for it."""
    seen = {
        name: (row["outcome"], row["run_key"], row["reason"])
        for name, row in json.loads(dry_run.stdout)["stages"].items()
    }
    ran = {
        name: (event["outcome"], event["run_key"], event["reason"])
        for name, event in helpers.completed_stages(pushed.stdout).items()
    }
    return seen, ran


def test_a_push_that_reads_another_writers_listing_leaves_a_later_stage_as_predicted(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """Clone A's row of p/tree is on the remote. In clone B, p/tree's lock matches its outputs, so
    `pivot repro --push` skips p/tree and pushes it: the push finds clone A's row at p/tree's key
    and reads clone A's listing, which clone B's cache lacks, to check the files that row names.
    p/keep's lock matches its inputs, and its output, the object of that listing, is gone from
    the workspace and the cache. p/keep is settled only once p/tree's push has ended. The push
    writes nothing into the cache, so p/keep runs, as `pivot repro --dry-run` predicted: a push
    that downloaded the listing into the cache would let p/keep restore its output from it."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as clone_a:
        _project(clone_a, remote.url, b"")
        _ok(runner.invoke(cli.cli, ["repro", "--push", "p/tree"]))
        (record,) = shared._lock_data(clone_a, "p/tree")["output_hashes"].values()
        listed = cache.get_cache_path(clone_a / ".pivot" / "cache" / "files", record["hash"])
        listing_bytes = listed.read_bytes()
    with conftest.isolated_pivot_dir(runner, tmp_path) as clone_b:
        _project(clone_b, remote.url, listing_bytes)
        _ok(runner.invoke(cli.cli, ["repro"]))
        assert shared._output_hashes(clone_b, "p/tree") != {record["hash"]}
        assert shared._output_hashes(clone_b, "p/keep") == {record["hash"]}
        (clone_b / "data" / "p" / "keep.txt").unlink()
        cache.get_cache_path(clone_b / ".pivot" / "cache" / "files", record["hash"]).unlink()
        dry_run = _ok(runner.invoke(cli.cli, ["repro", "--dry-run", "--json"]))
        calls = restores._record(mocker, remote)
        pushes = _settle_after_push(mocker, "p/tree", "p/keep")
        pushed = _ok(runner.invoke(cli.cli, ["repro", "--push", "--jsonl"]))

    seen, ran = _outcomes(dry_run, pushed)
    assert record["hash"] in restores._downloaded(calls), "p/tree's push read clone A's listing"
    assert pushes["p/tree"].outcome == "already", pushes
    assert seen["p/keep"][0] == "run", seen
    assert ran == seen


def test_a_push_that_sends_a_listing_the_cache_lacks_leaves_a_later_stage_as_predicted(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """p/tree's lock matches its outputs and the listing file committed beside it; neither the
    cache nor the remote holds that listing. `pivot repro --push` skips p/tree, settled before
    p/keep, and pushes it, reading the listing from its committed file to send it. p/keep's lock
    matches its inputs, and its output, the object of that listing, is gone from the workspace
    and the cache. p/keep is settled only once p/tree's push has ended. The push sends the
    listing from memory, so the remote holds exactly its bytes, and writes nothing into the
    cache, so p/keep runs, as `pivot repro --dry-run` predicted: a push that stored the listing
    in the cache to send it would let p/keep restore its output from it."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _project(root, remote.url, b"")
        _ok(runner.invoke(cli.cli, ["repro", "p/tree"]))
        (record,) = shared._lock_data(root, "p/tree")["output_hashes"].values()
        listed = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
        listing_bytes = listed.read_bytes()
        (root / "data" / "raw" / "x.txt").write_bytes(listing_bytes)
        _ok(runner.invoke(cli.cli, ["repro"]))
        assert shared._output_hashes(root, "p/keep") == {record["hash"]}
        (root / "data" / "p" / "keep.txt").unlink()
        listed.unlink()
        dry_run = _ok(runner.invoke(cli.cli, ["repro", "--dry-run", "--json"]))
        pushes = _settle_after_push(mocker, "p/tree", "p/keep")
        pushed = _ok(runner.invoke(cli.cli, ["repro", "--push", "--jsonl"]))

    asyncio.run(remote.download_file(record["hash"], tmp_path / "sent"))
    seen, ran = _outcomes(dry_run, pushed)
    assert pushes["p/tree"].outcome == "created", pushes
    assert (tmp_path / "sent").read_bytes() == listing_bytes
    assert seen["p/keep"][0] == "run", seen
    assert ran == seen
