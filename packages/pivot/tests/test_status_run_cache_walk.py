"""The walk of the run-cache tiers that `pivot status`, `status --explain`, `repro --explain` and
`repro --dry-run` take under `--remote-run-cache` (``status.walk_run_cache``): the in-process rows
of Table C (C1-C23), L11 (`pivot pull --remote-run-cache` of a mapped stage whose listing it
fetches to expand it walks each producer once), and the renderings inventory; and the table of a
stage whose step fails after its decision, from its lock or from a remote row, on every surface
(``test_a_step_that_fails_after_its_decision_ends_alike_on_every_surface``).

Each test runs in this process. A project here is the chain of ``test_shared_run_cache``
(p/first -> p/second -> p/third over in.txt), or a project of its own, with one remote, ``origin``,
a fresh bucket on the in-process moto server. Clone A runs the project with `pivot repro --push`
(``CliRunner``), which sends each stage's objects and row to the remote as the stage finishes;
clone B, at another path, holds the project alone: no lock, cache or state. A test then asks
`pivot status --remote-run-cache` (and the other commands) in a clone, or calls
``status.walk_run_cache`` there. ``test_remote_run_cache._record`` records every call the S3
backend receives from then on, so a test sees which rows were read (``get_run_cache_body``)
and what was downloaded.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import json
import os
import re
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import xxhash
import yaml

from pivot import api, cli, discovery, registry, skip, status, types
from pivot.engine import agent_rpc
from pivot.engine import engine as engine_mod
from pivot.engine import graph as engine_graph
from pivot.remote import keys, run_cache, storage
from pivot.storage import cache, listing, lock, state
from tests import conftest, helpers, xxh64_forge
from tests.cli import keep_going_agreement
from tests.cli import test_remote_run_cache_options as options
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores
from tests.remote import test_run_cache_rows as rows

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable, Iterator, Mapping

    import click.testing
    import networkx as nx
    from pytest_mock import MockerFixture

    from pivot.registry import PipelineLike, RegistryStageInfo

_REMOTE = restores._REMOTE
_CHAIN = shared._CHAIN
# How a miss other than an unreachable remote ends, and how an unreachable remote's ends
_MISS_TAIL = restores._MISS_TAIL
_UNREACHABLE_TAIL = restores._UNREACHABLE_TAIL
# The walk's reason for a stage the remote's row resolves
_REMOTE_REASON = "remote run cache"

# A project of two independent stages over one input
_PAIR_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def left(text: str) -> str:
    return text.upper()


@stage
def right(text: str) -> str:
    return text.lower()


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    left(text)
    right(text)
"""

# A project whose p/plan writes a directory output; p/pick reads one file of it, and p/cut is
# mapped over it (``Pipeline.map``)
_TREE_PIPELINE = shared._MAPPED_PIPELINE
_TREE_FILES = shared._MAPPED_FILES
# Other values for each file of p/plan's directory: a run on them leaves every lock below stale
_OTHER_TREE_FILES = {"data/raw/plan.yaml": "a: 7\nb: 8\n"}
# Two producers that write identical directories (same directory hash) and two mapped templates
_TWIN_PRODUCERS_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan_a(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def plan_b(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut_a(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def cut_b(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 3}


with Pipeline("p") as pipeline:
    source = pipeline.input("plan.yaml", t=dict[str, int])
    cut_a(pipeline.map(plan_a(source)))
    cut_b(pipeline.map(plan_b(source)))
"""

# A stage with a metric output
_METRIC_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, metric, stage


@stage
def score(text: str) -> Annotated[dict[str, int], metric]:
    return {"length": len(text)}


with Pipeline("p") as pipeline:
    score(pipeline.input("in.txt", t=str))
"""

# A stage with an incremental output
_INCREMENTAL_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, incremental, stage


@stage
def grow(text: str, previous: str) -> Annotated[str, incremental]:
    return previous + text


with Pipeline("p") as pipeline:
    grow(pipeline.input("in.txt", t=str), previous=pipeline.previous())
"""
_IN_FILES = {"data/raw/in.txt": "hello\n"}


# =============================================================================
# The remote, the clones and what they hold
# =============================================================================


@pytest.fixture
def bucket(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> shared._Bucket:
    """A fresh bucket on the in-process moto server, as the remote ``s3://<bucket>/cache``; this
    process's environment reaches it, and so do the worker processes a run here starts."""
    made = shared._s3_bucket(moto_services["s3"])
    for name, value in made.remote.env.items():
        monkeypatch.setenv(name, value)
    return made


def _ref(url: str) -> run_cache.RemoteRef:
    """The remote at ``url``, the project's one remote, as a command names it to the walk."""
    return run_cache.RemoteRef(_REMOTE, url)


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


def _write_project(
    root: pathlib.Path,
    remotes: Mapping[str, str],
    pipeline: str,
    files: Mapping[str, str],
) -> None:
    """Make ``root`` a project of ``pipeline``, ``files`` beside it, with ``remotes`` and no
    retry of a failed request."""
    (root / "pipeline.py").write_text(pipeline)
    for relpath, text in files.items():
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(text)
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": dict(remotes), "remote": {"retries": 0}})
    )


@contextlib.contextmanager
def _clone(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    url: str,
    pipeline: str | None = None,
    files: Mapping[str, str] = _IN_FILES,
) -> Iterator[pathlib.Path]:
    """A clone of the project, at a path of its own and the working directory while it is open:
    the chain (``pipeline`` None) or ``pipeline`` with ``files``, whose one remote is ``url``."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        text = shared._pipeline(tmp_path / "stage-runs.log") if pipeline is None else pipeline
        _write_project(root, {_REMOTE: url}, text, files)
        yield root


def _pushed_clone(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    url: str,
    pipeline: str | None = None,
    files: Mapping[str, str] = _IN_FILES,
) -> pathlib.Path:
    """Clone A: a clone that ran the project with `pivot repro --push`."""
    with _clone(runner, tmp_path, url, pipeline, files) as root:
        _ok(runner.invoke(cli.cli, ["repro", "--push"]))
    return root


def _invoke(runner: click.testing.CliRunner, *argv: str) -> click.testing.Result:
    return _ok(runner.invoke(cli.cli, list(argv)))


def _status_rows(runner: click.testing.CliRunner, *argv: str) -> list[dict[str, Any]]:
    """The stage rows of `pivot status --json` with ``argv``."""
    return json.loads(_invoke(runner, "status", "--json", *argv).stdout)["stages"]


def _walk_rows(runner: click.testing.CliRunner) -> list[dict[str, Any]]:
    """The stage rows of `pivot status --remote-run-cache --json`."""
    return _status_rows(runner, "--remote-run-cache")


def _hit(stage: str, run_key: str) -> dict[str, Any]:
    """The status row of a stage the remote's row at ``run_key`` resolves (design item 10)."""
    return {
        "name": stage,
        "status": "cached",
        "reason": _REMOTE_REASON,
        "upstream_stale": [],
        "outcome": "run_cache",
        "run_key": run_key,
        "source": "remote",
    }


def _stale(
    stage: str, reason: str, run_key: str | None, upstream: list[str] | None = None
) -> dict[str, Any]:
    """The status row of a run or a stage waiting for its producer, with no source."""
    return {
        "name": stage,
        "status": "stale",
        "reason": reason,
        "upstream_stale": upstream or [],
        "outcome": "waits" if upstream else "run",
        "run_key": run_key,
    }


def _chain_stale_below(first_reason: str, run_key: str) -> list[dict[str, Any]]:
    """The first stage runs; each downstream stage waits for its direct producer."""
    return [
        _stale("p/first", first_reason, run_key),
        _stale("p/second", "Upstream stale (p/first)", None, ["p/first"]),
        _stale("p/third", "Upstream stale (p/second)", None, ["p/second"]),
    ]


def _record(mocker: MockerFixture, url: str) -> list[restores._Call]:
    """Record every call the S3 backend receives from now on (``restores._record``)."""
    return restores._record(mocker, storage.S3Remote(url))


# Each StateDB method that reads local run-cache rows
_LOCAL_ROW_READS = ("lookup_run_cache", "lookup_run_cache_many", "list_run_cache_rows")


def _record_local_rows(mocker: MockerFixture) -> Callable[[], dict[str, int]]:
    """Count, from now on, the calls of each StateDB method that reads local run-cache rows
    (``_LOCAL_ROW_READS``), as ``_record`` records the remote's: the counts so far, by method,
    each time the result is called."""
    spies = {name: mocker.spy(state.StateDB, name) for name in _LOCAL_ROW_READS}
    return lambda: {name: spy.call_count for name, spy in spies.items()}


def _row_key(stage: str, run_key: str) -> str:
    """The bucket key of the row of ``stage`` at ``run_key``."""
    return keys.run_cache_key(shared._PREFIX, stage, run_key)


def _pushed_keys(bucket: shared._Bucket) -> dict[str, str]:
    """The 64-hex run key of each row on the remote, by stage, from the bucket's own listing."""
    pushed = dict[str, str]()
    for name in shared._bucket_keys(bucket, f"{shared._PREFIX}ac/"):
        stage, run_key = name.removeprefix(f"{shared._PREFIX}ac/").rsplit("/", 1)
        pushed[stage] = run_key.removesuffix(".json")
    return pushed


def _loaded(root: pathlib.Path) -> tuple[PipelineLike, dict[str, RegistryStageInfo]]:
    """The pipeline of the clone at ``root``, discovered as a command discovers it, and its
    stages."""
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None
    return pipeline, {name: pipeline.get_stage(name) for name in pipeline.list_stages()}


def _stage_dag(all_stages: dict[str, RegistryStageInfo]) -> nx.DiGraph[str]:
    """The stage graph of ``all_stages``, as a command that walks builds it."""
    return engine_graph.get_stage_dag(engine_graph.build_graph(all_stages))


def _miss_line(url: str, stage: str, run_key: str, detail: str) -> str:
    """The warning a miss other than an unreachable remote logs (``run_cache.describe_miss``)."""
    return (
        f"Stage '{stage}': remote run cache miss at {url}/ac/{stage}/{run_key}.json: {detail}"
        + (_MISS_TAIL)
    )


def _miss_lines(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if "remote run cache miss" in line]


# =============================================================================
# The lock and the local row decide first (C1, C2, C3, C22)
# =============================================================================


def test_walk_a_matching_lock_is_cached_locally(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C1: in clone A, whose locks match, each stage is ``cached`` with ``source: local`` and
    the reason `pivot status` gives without the option; the remote receives no call."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url):
        _invoke(runner, "repro", "--push")
        plain = _status_rows(runner)
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == [{**row, "source": "local"} for row in plain]
    assert [(row["name"], row["status"], row["reason"]) for row in walked] == [
        (stage, "cached", "unchanged") for stage in _CHAIN
    ]
    assert calls == []


def _stale_locks(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """The clone ran on another input, then is given the first again: each lock is stale."""
    shared._set_input(root, "other input\n")
    _invoke(runner, "repro")
    shared._set_input(root, "hello\n")


def _no_locks(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    shared._lose_locks(root)


@pytest.mark.parametrize(
    "arrange",
    [pytest.param(_stale_locks, id="stale-lock"), pytest.param(_no_locks, id="no-lock")],
)
def test_walk_a_local_row_is_cached_locally(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    arrange: Callable[[click.testing.CliRunner, pathlib.Path], None],
) -> None:
    """C2: no lock matches (each is stale, or there is none), and the local run cache holds a
    row at each stage's current key whose objects the cache holds: each stage is ``cached`` with
    ``source: local`` and the reason ``local run cache``, from the local row it reads; the
    remote, which holds each row too, receives no call."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url) as root:
        pushed = _invoke(runner, "repro", "--push", "--jsonl")
        expected_keys = helpers.run_keys(pushed.stdout)
        arrange(runner, root)
        calls = _record(mocker, url)
        local_reads = _record_local_rows(mocker)
        walked = _walk_rows(runner)

    assert walked == [
        {
            "name": stage,
            "status": "cached",
            "reason": "local run cache",
            "upstream_stale": [],
            "outcome": "run_cache",
            "run_key": expected_keys[stage],
            "source": "local",
        }
        for stage in _CHAIN
    ]
    assert calls == []
    assert local_reads()["lookup_run_cache"] > 0, "the walk reads the local rows"


def test_walk_a_local_row_whose_objects_are_gone_is_stale(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C3: clone A lost its locks, its outputs and its cache; its local rows stay. p/first has a
    local row whose object the cache lacks: it is stale with its own reason, and the remote,
    which holds its row and object, is not read, as the run reads it not (A24)."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url) as root:
        pushed = _invoke(runner, "repro", "--push", "--jsonl")
        run_key = helpers.run_keys(pushed.stdout)["p/first"]
        _no_locks(runner, root)
        shared._lose_outputs_and_cache(root)
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == _chain_stale_below("No previous run", run_key)
    assert calls == []


def test_walk_a_matching_lock_whose_outputs_are_gone_reads_no_remote_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C22: clone A's locks match, and its outputs and cache are gone; the remote holds each
    stage's row at that lock's key. As without the option: p/first is stale, ``Outputs missing
    from cache``, with the recovery ``pull_outputs``; the remote is not read (A26)."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url) as root:
        pushed = _invoke(runner, "repro", "--push", "--jsonl")
        shared._lose_outputs_and_cache(root)
        plain = _status_rows(runner)
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == plain
    assert walked[0] == {
        "name": "p/first",
        "status": "stale",
        "reason": "Outputs missing from cache",
        "upstream_stale": [],
        "outcome": "run",
        "run_key": helpers.run_keys(pushed.stdout)["p/first"],
        "recovery": types.Recovery.PULL_OUTPUTS.value,
    }
    assert calls == []


def test_walk_a_matching_lock_with_no_local_row_whose_outputs_are_gone_reads_no_remote_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C22 (without a local row, as in a fresh clone that checked out committed locks before
    `pivot pull`): locks match, outputs, cache and local state are absent, and the remote holds
    each stage's row at that lock's key. The walk must not read the remote row (A26): p/first is
    stale with ``Outputs missing from cache`` and recovery ``pull_outputs``."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url) as root:
        pushed = _invoke(runner, "repro", "--push", "--jsonl")
        shared._lose_outputs_and_cache(root)
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        plain = _status_rows(runner)
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == plain
    assert walked[0] == {
        "name": "p/first",
        "status": "stale",
        "reason": "Outputs missing from cache",
        "upstream_stale": [],
        "outcome": "run",
        "run_key": helpers.run_keys(pushed.stdout)["p/first"],
        "recovery": types.Recovery.PULL_OUTPUTS.value,
    }
    assert calls == []


# =============================================================================
# The remote's row (C4-C11)
# =============================================================================


def test_walk_a_remote_row_is_a_remote_hit(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C4: clone B has no lock, local row or cache, and the remote holds each stage's row and
    objects. The walk calls each stage ``cached`` from the remote, with the lock a restore would
    write: clone A's, its output hashes among it; it reads each row at clone A's key, asks the
    remote whether each object is there, and downloads nothing into the cache."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url)
    pushed = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url) as root:
        pipeline, all_stages = _loaded(root)
        calls = _record(mocker, url)
        walked = status.walk_run_cache(
            list(_CHAIN),
            all_stages,
            pipeline,
            _ref(url),
            stage_dag=_stage_dag(all_stages),
            force=False,
            known=None,
        )

    assert walked.explanations == {
        stage: types.StageExplanation(
            stage_name=stage,
            will_run=False,
            is_forced=False,
            reason=_REMOTE_REASON,
            code_changes=[],
            param_changes=[],
            dep_changes=[],
            upstream_stale=[],
            outcome="run_cache",
            run_key=pushed[stage],
            waits_on=[],
            source="remote",
        )
        for stage in _CHAIN
    }
    assert walked.restored_locks == {stage: shared._lock_data(clone_a, stage) for stage in _CHAIN}
    assert walked.listings == {}
    assert restores._rows_read(calls) == [(stage, pushed[stage]) for stage in _CHAIN]
    assert restores._downloaded(calls) == []
    assert shared._cache_objects(root) == set()


def test_walk_no_row_is_stale(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C5: clone A ran the chain and pushed nothing. In clone B p/first is stale with its own
    reason, and the stages below it for their upstream; only p/first's row is read, at its key,
    and no warning is logged."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url):
        run_key = helpers.run_keys(_invoke(runner, "repro", "--jsonl").stdout)["p/first"]
    with _clone(runner, tmp_path, url):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")

    assert json.loads(result.stdout)["stages"] == _chain_stale_below("No previous run", run_key)
    assert restores._rows_read(calls) == [("p/first", run_key)]
    assert "remote run cache" not in result.stderr


def _not_json(bucket: shared._Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=b"not json")
    return ("cannot be read", re.escape(shared._json_error(b"not json")))


def _newer_pivot(bucket: shared._Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    body = restores._json({**entry, "signature": "0123456789abcdef"})
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    return (r"\bsignature\b",)


def _other_outputs(bucket: shared._Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    (output,) = entry["output_hashes"]
    body = restores._json({**entry, "output_hashes": [{**output, "path": "p/other"}]})
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    return (re.escape("p/other"), re.escape("p/first"))


def _object_lost(bucket: shared._Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    (output,) = entry["output_hashes"]
    lost = keys.hash_to_key(shared._PREFIX, output["hash"])
    bucket.client.delete_object(Bucket=bucket.name, Key=lost)
    return (re.escape(output["hash"]),)


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(_not_json, id="unreadable"),
        pytest.param(_newer_pivot, id="other-version"),
        pytest.param(_other_outputs, id="other-outputs"),
        pytest.param(_object_lost, id="object-missing"),
    ],
)
def test_walk_a_bad_remote_row_is_stale_and_named(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
    spoil: Callable[[shared._Bucket, str, dict[str, Any]], tuple[str, ...]],
) -> None:
    """C6: the remote's row of p/first is not JSON, holds a field this pivot does not read,
    names other outputs, or names an object the remote lost (A8-A12). In clone B p/first is
    stale: its own reason, then ``; remote run cache: `` and the cause; one warning on stderr
    names the row and that cause; the stages below are stale for their upstream."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url)
    run_key = _pushed_keys(bucket)["p/first"]
    row = _row_key("p/first", run_key)
    named = spoil(bucket, row, json.loads(shared._local_row(clone_a, "p/first")))
    with _clone(runner, tmp_path, url):
        result = _invoke(runner, "status", "--remote-run-cache", "--json")

    walked = json.loads(result.stdout)["stages"]
    head = "No previous run; remote run cache: "
    reason = walked[0]["reason"]
    assert reason.startswith(head), reason
    detail = reason.removeprefix(head)
    for pattern in named:
        assert re.search(pattern, detail), (pattern, detail)
    assert walked == _chain_stale_below(reason, run_key)
    assert _miss_lines(result.stderr) == [_miss_line(url, "p/first", run_key, detail)]


def test_text_status_names_a_row_whose_output_path_holds_a_lone_surrogate(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """C6, text mode: the remote's row of p/first names an output path with a lone surrogate,
    which JSON's ``\\ud800`` escape can hold. `pivot status --remote-run-cache` prints p/first
    as stale with the miss, the path escaped, and exits 0: the miss's text encodes."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url)
    row = _row_key("p/first", _pushed_keys(bucket)["p/first"])
    entry = json.loads(shared._local_row(clone_a, "p/first"))
    (output,) = entry["output_hashes"]
    body = restores._json({**entry, "output_hashes": [{**output, "path": "q/\ud800"}]})
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    with _clone(runner, tmp_path, url):
        result = runner.invoke(cli.cli, ["status", "--remote-run-cache"])

    assert result.exit_code == 0, (result.output, result.exception)
    assert "p/first" in result.stdout, result.stdout
    assert "q/\\ud800" in result.stdout, result.stdout


def test_walk_an_unreachable_remote_is_named_once(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C7: two independent stages, and a remote that refuses every connection. The first stage
    the walk reaches is stale, its reason naming the cause; one warning names the remote and its
    URL; the other stage reads no row and is stale with its own reason alone. Each row holds the
    key `pivot repro` then reports."""
    url = "s3://unreachable-bucket/cache"
    for name, value in {"AWS_ENDPOINT_URL": restores._REFUSED, **restores._AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    with _clone(runner, tmp_path, url, _PAIR_PIPELINE):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")
        (read,) = restores._rows_read(calls)
        run_keys = helpers.run_keys(_invoke(runner, "repro", "--jsonl").stdout)

    reached = read[0]
    other = next(stage for stage in ("p/left", "p/right") if stage != reached)
    walked = {row["name"]: row for row in json.loads(result.stdout)["stages"]}
    head = "No previous run; remote run cache: "
    reason = walked[reached]["reason"]
    assert reason.startswith(head), reason
    detail = reason.removeprefix(head)
    assert walked[reached] == _stale(reached, reason, run_keys[reached])
    assert walked[other] == _stale(other, "No previous run", run_keys[other])
    warnings = [line for line in result.stderr.splitlines() if "cannot be reached" in line]
    assert warnings == [
        f"Remote '{_REMOTE}' ({url}) cannot be reached: {detail}{_UNREACHABLE_TAIL}"
    ]
    for text in restores._CLIENT_TEXTS:
        assert text not in result.output, text


async def _helper_decided_in_a_loop(pipeline: PipelineLike) -> list[types.StageDecision]:
    """`stage_decisions` with the remote tier on, called from a coroutine: on a thread that runs
    an event loop, as a notebook cell's or one under ``asyncio.run`` does."""
    return status.stage_decisions(
        pipeline, None, single_stage=False, force=False, remote_run_cache=True
    )


def test_stage_decisions_reads_the_remote_from_inside_a_running_event_loop(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """`pivot.api.stage_decisions` with the remote tier on, called where the thread runs an event
    loop, reads p/first's row as it does outside one, and names each stage alike: p/first runs,
    with its run key, as the remote holds no row for it, and the stages below wait."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url) as root:
        pipeline, _ = _loaded(root)
        calls = _record(mocker, url)
        outside = status.stage_decisions(
            pipeline, None, single_stage=False, force=False, remote_run_cache=True
        )
        inside = asyncio.run(_helper_decided_in_a_loop(pipeline))

    assert [(row["stage"], row["outcome"]) for row in outside] == [
        ("p/first", "run"),
        ("p/second", "waits"),
        ("p/third", "waits"),
    ]
    assert inside == outside
    run_key = outside[0]["run_key"]
    assert run_key is not None, outside
    assert restores._rows_read(calls) == [("p/first", run_key)] * 2


def test_status_of_a_target_names_an_unreachable_remote_once_and_reads_it_once(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C7 with a target: `pivot status --remote-run-cache p/left` walks the target's stages,
    then the whole pipeline for its orphan reports. The remote refuses every connection: p/left's
    row is the one row read, and one warning names the remote; the second walk reads no remote
    and warns about nothing."""
    url = "s3://unreachable-bucket/cache"
    for name, value in {"AWS_ENDPOINT_URL": restores._REFUSED, **restores._AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    with _clone(runner, tmp_path, url, _PAIR_PIPELINE):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json", "p/left")

    assert [stage for stage, _ in restores._rows_read(calls)] == ["p/left"]
    warnings = [line for line in result.stderr.splitlines() if "cannot be reached" in line]
    assert len(warnings) == 1, result.stderr
    assert [row["name"] for row in json.loads(result.stdout)["stages"]] == ["p/left"]


# A mapped stage's producer, and a stage beside it that reads another input
_TREE_BESIDE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def shout(text: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    shout(pipeline.input("in.txt", t=str))
"""


def test_walk_after_an_unreachable_producer_reads_the_remote_no_more(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C7 with a mapped stage: `pivot status` walks the mapped stage's producer first, to expand
    it, then every stage from what that walk decided. The producer's row read finds the remote
    unreachable; one warning names the remote, and the second walk reads no row: p/shout,
    beside the producer, is stale with its own reason alone, and the key `pivot repro` then
    reports."""
    url = "s3://unreachable-bucket/cache"
    for name, value in {"AWS_ENDPOINT_URL": restores._REFUSED, **restores._AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    files = {**_TREE_FILES, **_IN_FILES}
    with _clone(runner, tmp_path, url, _TREE_BESIDE_PIPELINE, files):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")
        read = restores._rows_read(calls)
        run_keys = helpers.run_keys(_invoke(runner, "repro", "--jsonl").stdout)

    assert [stage for stage, _ in read] == ["p/plan"]
    warnings = [line for line in result.stderr.splitlines() if "cannot be reached" in line]
    assert len(warnings) == 1, result.stderr
    walked = {row["name"]: row for row in json.loads(result.stdout)["stages"]}
    assert walked["p/shout"] == _stale("p/shout", "No previous run", run_keys["p/shout"])


def test_walk_a_refused_remote_is_named(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C8: the remote answers 403 to the row read. p/first is stale, its reason and the one
    warning naming what the remote refused (S3's ``AccessDenied``), with the key `pivot repro`
    then reports."""
    url = "s3://row-bucket/test-prefix"
    for name, value in restores._AWS_KEYS.items():
        monkeypatch.setenv(name, value)
    restores._s3_reads_raise(mocker, monkeypatch, rows._s3_error("AccessDenied", 403, "GetObject"))
    with _clone(runner, tmp_path, url):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")
        ((stage, run_key),) = restores._rows_read(calls)
        run_keys = helpers.run_keys(_invoke(runner, "repro", "--jsonl").stdout)

    walked = json.loads(result.stdout)["stages"]
    head = "No previous run; remote run cache: "
    reason = walked[0]["reason"]
    assert reason.startswith(head), reason
    detail = reason.removeprefix(head)
    assert re.search(r"(?i)access ?denied", detail), detail
    assert stage == "p/first"
    assert walked == _chain_stale_below(reason, run_keys["p/first"])
    assert _miss_lines(result.stderr) == [_miss_line(url, "p/first", run_key, detail)]


def test_walk_below_a_stale_stage_is_stale_and_reads_nothing(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C9: clone B's input differs, so the remote holds no row at p/first's key, and its
    workspace holds the output clone A's p/first wrote, which hashes to the key of clone A's
    p/second row. p/first is stale; p/second and p/third are stale for their upstream, with no
    key computed and no row read: only p/first's row is read, at its own key, the key `pivot
    repro` then reports."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url)
    pushed = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url, files={"data/raw/in.txt": "bye\n"}) as root:
        (root / "data" / "p").mkdir(parents=True)
        (root / "data" / "p" / "first.txt").write_bytes(shared._outputs(clone_a)["p/first"])
        calls = _record(mocker, url)
        walked = _walk_rows(runner)
        ((stage, run_key),) = restores._rows_read(calls)
        ran = helpers.run_keys(_invoke(runner, "repro", "--jsonl").stdout)

    assert walked == _chain_stale_below("No previous run", ran["p/first"])
    assert stage == "p/first"
    assert run_key == ran["p/first"]
    assert run_key != pushed["p/first"]


def test_walk_a_chain_of_remote_rows_is_three_remote_hits(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C10: in clone B each stage computes its key from the output hashes of the row above, the
    key clone A pushed its row at, and is a remote hit."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    pushed = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url):
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == [_hit(stage, pushed[stage]) for stage in _CHAIN]
    assert restores._rows_read(calls) == [(stage, pushed[stage]) for stage in _CHAIN]


def test_walk_a_changed_middle_stage_stales_it_and_below(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C11: clone B changed p/second's code. p/first is a remote hit; p/second has no row at its
    new key and is stale, with the key `pivot repro --remote-run-cache` then reports; p/third is
    stale for its upstream and reads no row."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    pushed = _pushed_keys(bucket)
    changed = shared._pipeline(tmp_path / "stage-runs.log").replace(
        'return first + "!"', 'return first + "?"'
    )
    assert changed != shared._pipeline(tmp_path / "stage-runs.log")
    with _clone(runner, tmp_path, url, changed):
        calls = _record(mocker, url)
        walked = _walk_rows(runner)
        read = restores._rows_read(calls)
        ran = _invoke(runner, "repro", "--remote-run-cache", "--jsonl")

    assert walked == [
        _hit("p/first", pushed["p/first"]),
        _stale("p/second", "No previous run", helpers.run_keys(ran.stdout)["p/second"]),
        _stale("p/third", "Upstream stale (p/second)", None, ["p/second"]),
    ]
    assert [stage for stage, _ in read] == ["p/first", "p/second"]
    assert read[0][1] == pushed["p/first"]
    assert read[1][1] != pushed["p/second"]


@pytest.mark.parametrize(
    ("suffix", "will_run", "plan_reason", "pick_reason", "read_stages", "listing_count"),
    [
        pytest.param(
            b"",
            False,
            r"^remote run cache$",
            r"^remote run cache$",
            ("p/plan", "p/pick"),
            1,
            id="checked-listing",
        ),
        pytest.param(
            b"tampered\n",
            True,
            r"Hash mismatch: expected",
            r"^Upstream stale \(p/plan\)$",
            ("p/plan",),
            0,
            id="corrupt-listing",
        ),
    ],
)
def test_walk_a_file_of_a_remote_directory_gets_its_hash_from_the_remote_listing(  # noqa: PLR0913 - listing outcomes
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    suffix: bytes,
    will_run: bool,
    plan_reason: str,
    pick_reason: str,
    read_stages: tuple[str, ...],
    listing_count: int,
) -> None:
    """A missing listing is verified outside the cache and removed, whether intact or corrupt.

    Only an intact listing supplies p/pick's dependency hash and permits its row lookup.
    """
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES)
    pushed = _pushed_keys(bucket)
    (record,) = shared._lock_data(clone_a, "p/plan")["output_hashes"].values()
    assert types.is_dir_hash(record)
    members = listing.read(None, record, clone_a / ".pivot" / "cache" / "files")
    bucket.client.put_object(
        Bucket=bucket.name,
        Key=keys.hash_to_key(shared._PREFIX, record["hash"]),
        Body=listing.encode(members) + suffix,
    )
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as root:
        pipeline, all_stages = _loaded(root)
        calls = _record(mocker, url)
        walked = status.walk_run_cache(
            ["p/plan", "p/pick"],
            all_stages,
            pipeline,
            _ref(url),
            stage_dag=_stage_dag(all_stages),
            force=False,
            known=None,
        )

    assert walked.explanations["p/plan"]["will_run"] is will_run
    assert walked.explanations["p/pick"]["will_run"] is will_run
    assert re.search(plan_reason, walked.explanations["p/plan"]["reason"])
    assert re.search(pick_reason, walked.explanations["p/pick"]["reason"])
    assert walked.listings == dict.fromkeys([record["hash"]] * listing_count, members)
    assert restores._rows_read(calls) == [(stage, pushed[stage]) for stage in read_stages]
    assert restores._downloaded(calls) == [record["hash"]]
    assert shared._cache_objects(root) == set()
    ((downloaded_hash, temporary),) = [
        item
        for call in calls
        if call.method == "download_batch"
        for item in call.arguments["items"]
    ]
    assert downloaded_hash == record["hash"], "no member's file bytes may be downloaded"
    assert not temporary.is_relative_to(root / ".pivot" / "cache"), temporary
    assert not temporary.exists(), temporary
    assert not temporary.parents[1].exists(), "lookup must remove its whole temporary directory"


def test_pull_walks_the_run_cache_tiers_once(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """Clone A ran the chain with `pivot repro --push`. In clone B, with no lock, `pivot pull
    --remote-run-cache` walks the run-cache tiers once (``status.walk_run_cache``): the walk that
    decided every stage gives their explanations too, with no second walk. It reads each stage's
    row once and fetches each."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    pushed = _pushed_keys(bucket)
    walk = mocker.spy(status, "walk_run_cache")
    with _clone(runner, tmp_path, url):
        calls = _record(mocker, url)
        result = _invoke(runner, "pull", "--remote-run-cache")

    assert walk.call_count == 1, "the explanations take the walk's"
    assert restores._rows_read(calls) == [(stage, pushed[stage]) for stage in _CHAIN]
    lines = result.stdout.splitlines()
    assert shared._row_counts(3, 0, 0) in lines, result.stdout
    assert [line for line in lines if line.startswith("  ")] == [
        shared._fetched_note(stage) for stage in _CHAIN
    ]


# Two mapped stages over plan.yaml's entries, each over the directory of a producer of its own:
# p/cut over p/plan's, and p/trim over p/other's, whose files hold other values
_TWO_TREES_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def other(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value + 10} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def trim(entry: dict[str, int]) -> dict[str, int]:
    return {"trim": entry["value"] - 10}


with Pipeline("p") as pipeline:
    entries = pipeline.input("plan.yaml", t=dict[str, int])
    cut(pipeline.map(plan(entries)))
    trim(pipeline.map(other(entries)))
"""


def _plan_lock_alone(clone_a: pathlib.Path, root: pathlib.Path) -> None:
    """Give the clone at ``root`` p/plan's lock from ``clone_a`` and nothing else of p/plan: no
    listing file beside it, no cache object and no output, as if its listing was never
    committed. p/plan is then current by its lock, its outputs left to a pull, and a pull of
    p/cut fetches p/plan's listing to expand p/cut."""
    held = shared._stage_lock_path(root, "p/plan")
    held.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(shared._stage_lock_path(clone_a, "p/plan"), held)


def _rows_as_pushed(bucket: shared._Bucket, pushed: Mapping[str, str]) -> None:
    """Leave the remote's rows as clone A pushed them."""


def _other_row_not_json(bucket: shared._Bucket, pushed: Mapping[str, str]) -> None:
    """Make the remote's row of p/other, at the key clone A pushed it at (``pushed``), not
    JSON."""
    bucket.client.put_object(
        Bucket=bucket.name, Key=_row_key("p/other", pushed["p/other"]), Body=b"not json"
    )


def test_pull_dry_run_names_the_walked_row_when_its_downloaded_listing_metadata_mismatches(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """A dry-run pull walks p/plan from its local row, its lock and the cache's listing gone, and
    downloads that listing from the bucket to expand p/cut. The bytes there hash to p/plan's
    directory hash (``xxh64_forge.forge_listing``), so the S3 backend's digest check passes, but
    list one file of 4 bytes where the row records p/plan's two files. The expansion's refusal
    names the run-cache row, and the outputs, the cache and the row stay as they were."""
    with _clone(runner, tmp_path, bucket.remote.url, _TREE_PIPELINE, _TREE_FILES) as root:
        _invoke(runner, "repro", "p/plan")
        (record,) = shared._lock_data(root, "p/plan")["output_hashes"].values()
        assert types.is_dir_hash(record)
        assert record["nfiles"] == 2, record
        forged = xxh64_forge.forge_listing(record["hash"], files=[])
        assert xxhash.xxh64(forged).hexdigest() == record["hash"]
        decoded = listing.decode(forged)
        assert [entry["size"] for entry in decoded["files"]] == [4], decoded
        assert decoded["empty_dirs"] == [], decoded
        bucket.client.put_object(
            Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, record["hash"]), Body=forged
        )
        files_dir = root / ".pivot" / "cache" / "files"
        held = shared._stage_lock_path(root, "p/plan")
        cached_listing = cache.get_cache_path(files_dir, record["hash"])
        held.unlink()
        cached_listing.unlink()

        output = root / "data" / "p" / "plan"
        assert output.is_dir()
        assert {path.name for path in output.iterdir()} == {"a.yaml", "b.yaml"}
        data_paths = set((root / "data").rglob("*"))
        data_before = {path: path.read_bytes() for path in data_paths if path.is_file()}
        cache_before = {
            hash_: cache.get_cache_path(files_dir, hash_).read_bytes()
            for hash_ in shared._cache_objects(root)
        }
        with state.StateDB(root / ".pivot", readonly=True) as db:
            rows_before = db.list_run_cache_rows()
        assert len(rows_before) == 1, rows_before

        result = runner.invoke(cli.cli, ["pull", "--dry-run", "--remote-run-cache", "p/cut"])

        assert result.exit_code == 1, result.output
        refusal = (
            f"cache object {record['hash']}: lists 1 files of 4 bytes, but its run-cache row "
            + f"records {record['nfiles']} files of {record['size']} bytes"
        )
        errors = [line for line in result.stderr.splitlines() if line.startswith("  Error: ")]
        assert errors == [f"  Error: {refusal}"], result.output
        assert "its lock or .pvt records" not in result.output
        assert "'p/cut' cannot expand" in result.stderr
        assert f"({record['hash']}) could not be fetched from the remote" in result.stderr
        assert not held.exists()
        assert not cached_listing.exists()
        assert output.is_dir()
        assert set((root / "data").rglob("*")) == data_paths
        assert {path: path.read_bytes() for path in data_before} == data_before
        assert {
            hash_: cache.get_cache_path(files_dir, hash_).read_bytes()
            for hash_ in shared._cache_objects(root)
        } == cache_before
        with state.StateDB(root / ".pivot", readonly=True) as db:
            assert db.list_run_cache_rows() == rows_before


@pytest.mark.parametrize(
    ("spoil", "misses"),
    [
        pytest.param(_rows_as_pushed, 0, id="hit"),
        pytest.param(_other_row_not_json, 1, id="miss"),
    ],
)
def test_pull_that_fetches_a_listing_to_expand_reads_each_producer_row_once(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    spoil: Callable[[shared._Bucket, Mapping[str, str]], None],
    misses: int,
) -> None:
    """L11: clone A ran ``_TWO_TREES_PIPELINE`` with `pivot repro --push`; the remote's row of
    p/other is as pushed, or not JSON. Clone B holds p/plan's lock alone (``_plan_lock_alone``)
    and no lock of p/other. `pivot pull --remote-run-cache p/cut` walks the producers to expand
    p/cut, fetches p/plan's listing, which that expansion lacks, and expands p/cut over it from
    what that walk decided: it reads p/other's row once, and no row twice, and names a miss of
    that row once on stderr."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url, _TWO_TREES_PIPELINE, _TREE_FILES)
    (record,) = shared._lock_data(clone_a, "p/plan")["output_hashes"].values()
    pushed = _pushed_keys(bucket)
    other = ("p/other", pushed["p/other"])
    spoil(bucket, pushed)
    with _clone(runner, tmp_path, url, _TWO_TREES_PIPELINE, _TREE_FILES) as root:
        _plan_lock_alone(clone_a, root)
        calls = _record(mocker, url)
        result = _invoke(runner, "pull", "--remote-run-cache", "p/cut")

    read = restores._rows_read(calls)
    assert other in read, read
    assert len(read) == len(set(read)), f"a row was read twice: {read}"
    assert len(_miss_lines(result.stderr)) == misses, result.stderr
    assert record["hash"] in restores._downloaded(calls), "the pull fetched p/plan's listing"
    for instance in ("p/cut@a", "p/cut@b"):
        assert f"  {instance}: " in result.stdout, result.stdout


def test_pull_that_fetches_a_listing_to_expand_asks_an_unreachable_remote_once(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    bucket: shared._Bucket,
) -> None:
    """L11, an unreachable remote: as above, and then the remote refuses every connection. `pivot
    pull --remote-run-cache p/cut` reads p/other's row once, which finds the remote unreachable,
    and names the remote once on stderr; it cannot fetch p/plan's listing either, so p/cut
    cannot expand, and it exits 1."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url, _TWO_TREES_PIPELINE, _TREE_FILES)
    pushed = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url, _TWO_TREES_PIPELINE, _TREE_FILES) as root:
        _plan_lock_alone(clone_a, root)
        monkeypatch.setenv("AWS_ENDPOINT_URL", restores._REFUSED)
        calls = _record(mocker, url)
        result = runner.invoke(cli.cli, ["pull", "--remote-run-cache", "p/cut"])

    assert restores._rows_read(calls) == [("p/other", pushed["p/other"])]
    head = f"Remote '{_REMOTE}' ({url}) cannot be reached: "
    warnings = [line for line in result.stderr.splitlines() if line.startswith(head)]
    assert len(warnings) == 1, result.stderr
    assert result.exit_code == 1, result.output


def test_pull_decides_again_a_producer_its_first_walk_left_stale_for_a_missing_listing(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """L11, a stage the expansion decides again: clone A ran the tree project with `pivot repro
    --push`. Clone B holds p/plan's lock alone (``_plan_lock_alone``) and the cache objects of
    p/plan's files, not its listing. The first walk of `pivot pull --remote-run-cache p/cut`
    finds p/plan's outputs unavailable, as no listing names its files, and calls it stale, its
    outputs left to the pull. Once the pull fetched that listing, the expansion's second walk
    decides p/plan again (``WalkResult.settled`` keeps no stale stage), cached now that the cache
    holds its listing and its files, so each instance of p/cut is keyed below it: the pull reads
    each instance's row once and fetches it."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES)
    pushed = _pushed_keys(bucket)
    (record,) = shared._lock_data(clone_a, "p/plan")["output_hashes"].values()
    assert types.is_dir_hash(record)
    files_a = clone_a / ".pivot" / "cache" / "files"
    members = listing.read(None, record, files_a)
    instances = ["p/cut@a", "p/cut@b"]
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as root:
        _plan_lock_alone(clone_a, root)
        for member in members["files"]:
            held = cache.get_cache_path(root / ".pivot" / "cache" / "files", member["hash"])
            held.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache.get_cache_path(files_a, member["hash"]), held)
        assert record["hash"] not in shared._cache_objects(root)
        calls = _record(mocker, url)
        result = _invoke(runner, "pull", "--remote-run-cache", "p/cut")

    lines = result.stdout.splitlines()
    assert shared._row_counts(2, 0, 0) in lines, result.stdout
    assert sorted(line for line in lines if line.startswith("  ")) == [
        shared._fetched_note(stage) for stage in instances
    ], result.stdout
    assert sorted(restores._rows_read(calls)) == [(stage, pushed[stage]) for stage in instances]


@pytest.mark.parametrize("tracked", [False, True], ids=["plain", "tracked"])
def test_walk_a_missing_input_is_stale_as_today(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    tracked: bool,
) -> None:
    """C13: clone A ran the chain on its input, a plain or a tracked file, and pushed; the input
    is then missing. The walk gives what `pivot status` gives without the option: p/first
    stale, ``Missing deps``; it reads no row."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url) as root:
        if tracked:
            _invoke(runner, "track", "data/raw/in.txt")
        _invoke(runner, "repro", "--push")
        (root / "data" / "raw" / "in.txt").unlink()
        plain = _status_rows(runner)
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == plain
    assert walked[0]["status"] == "stale"
    assert walked[0]["reason"].startswith("Missing deps: "), walked[0]
    assert restores._rows_read(calls) == []


# =============================================================================
# A stage the run cache never restores (C14), forced (C18)
# =============================================================================


def _unsafe(all_stages: dict[str, RegistryStageInfo], pipeline: PipelineLike) -> None:
    """Make p/first's fingerprint one computed with a refusal downgraded to a warning, as
    ``core.unsafe_fingerprinting`` makes it (``RegistryStageInfo.unsafe_fingerprint``)."""
    pipeline.ensure_fingerprint("p/first")
    all_stages["p/first"]["unsafe_fingerprint"] = True


def _marked(root: pathlib.Path, all_stages: dict[str, RegistryStageInfo]) -> None:
    """Give p/first the lock a run that imported a module its fingerprint does not cover
    writes: its lock, with a rerun mark in its code manifest."""
    stage_lock = lock.StageLock("p/first", lock.get_stages_dir(root / ".pivot"))
    locked = stage_lock.read()
    assert locked is not None
    locked["code_manifest"] = {
        **locked["code_manifest"],
        f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}company.local": "",
    }
    stage_lock.write(locked, outs=all_stages["p/first"]["outs"])


@pytest.mark.parametrize(
    ("pipeline_text", "cause"),
    [
        pytest.param(_METRIC_PIPELINE, None, id="metric"),
        pytest.param(_INCREMENTAL_PIPELINE, None, id="incremental"),
        pytest.param(None, "unsafe", id="unsafe"),
        pytest.param(None, "rerun-mark", id="rerun-mark"),
    ],
)
def test_walk_a_stage_the_run_cache_never_restores_is_decided_as_today(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
    pipeline_text: str | None,
    cause: str | None,
) -> None:
    """C14: a stage with a metric output, an incremental output, an unsafe fingerprint, or a lock
    with a rerun mark (in the clone that ran it, whose local row sits at its key): the walk
    explains every stage as `pivot status` does without the option, and reads no row, local or
    remote."""
    url = bucket.remote.url
    if cause != "rerun-mark":
        _pushed_clone(runner, tmp_path, url, pipeline_text)
    with _clone(runner, tmp_path, url, pipeline_text) as root:
        if cause == "rerun-mark":
            _invoke(runner, "repro", "--push")
        pipeline, all_stages = _loaded(root)
        if cause == "unsafe":
            _unsafe(all_stages, pipeline)
        if cause == "rerun-mark":
            _marked(root, all_stages)
        _, plain_walk = status.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )
        plain = status.explanations_shown(pipeline, plain_walk, None, None)
        calls = _record(mocker, url)
        local_reads = _record_local_rows(mocker)
        remote = _ref(url)
        _, remote_walk = status.walk_decisions(
            pipeline, None, None, remote, single_stage=False, force=False
        )
        walked = status.explanations_shown(pipeline, remote_walk, None, remote)

    assert walked == plain
    assert plain[0]["will_run"] is True
    assert calls == []
    assert local_reads() == dict.fromkeys(_LOCAL_ROW_READS, 0), "the walk reads no local row"


def test_walk_forced_reads_no_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C18: `pivot repro --dry-run --force` and `--explain --force` under the option, in clone B
    with every row on the remote, print what they print without it: every stage forced, p/first
    with the key `pivot repro --force` then reports; no row is read."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    with _clone(runner, tmp_path, url):
        plain_dry = _invoke(runner, "repro", "--dry-run", "--force", "--json").stdout
        plain_explain = _invoke(runner, "repro", "--explain", "--force").stdout
        calls = _record(mocker, url)
        dry = _invoke(runner, "repro", "--dry-run", "--force", "--json", "--remote-run-cache")
        explain = _invoke(runner, "repro", "--explain", "--force", "--remote-run-cache")
        read = list(calls)
        forced = helpers.run_keys(_invoke(runner, "repro", "--force", "--jsonl").stdout)

    assert (dry.stdout, explain.stdout) == (plain_dry, plain_explain)
    assert json.loads(dry.stdout) == {
        "stages": {
            "p/first": {
                "would_run": True,
                "reason": "forced",
                "outcome": "run",
                "run_key": forced["p/first"],
            },
            "p/second": {
                "would_run": True,
                "reason": "Upstream stale (p/first)",
                "outcome": "waits",
                "run_key": None,
            },
            "p/third": {
                "would_run": True,
                "reason": "Upstream stale (p/second)",
                "outcome": "waits",
                "run_key": None,
            },
        }
    }
    assert read == []


# =============================================================================
# Mapped stages (C15, C16, C23)
# =============================================================================


def test_walk_expands_a_template_whose_producer_is_a_remote_hit(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C15: in clone B the remote's row resolves p/plan; p/cut, mapped over its directory,
    expands from the lock that row restores and the listing read from the remote (its one
    download, into a temporary directory), and each instance computes its key from p/plan's
    row: every stage, the instances included, is a remote hit, each row read once, at the key
    clone A pushed it under."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as clone_a:
        _invoke(runner, "repro", "--push")
        names = [row["name"] for row in _status_rows(runner)]
    (record,) = shared._lock_data(clone_a, "p/plan")["output_hashes"].values()
    pushed = _pushed_keys(bucket)
    assert sorted(pushed) == sorted(names)
    assert [name for name in names if name.startswith("p/cut@")] != []
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as root:
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == [_hit(name, pushed[name]) for name in names]
    assert sorted(restores._rows_read(calls)) == sorted(pushed.items())
    assert restores._downloaded(calls) == [record["hash"]]
    assert shared._cache_objects(root) == set()


def test_walk_takes_the_remote_listing_over_an_older_committed_one(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """C23: clone B ran the tree on other values, so the listing file of p/plan's older lock is on
    disk, and then took clone A's values. The remote's row resolves p/plan; the walk takes the
    listing it read from the remote over that file, whose bytes do not hash to the record of the
    lock the restore writes. p/pick keys on its file of p/plan's directory as the restore writes
    it, not as it stands on disk, and p/cut expands over the remote's listing: every stage, each
    instance included, is a remote hit."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as clone_a:
        _invoke(runner, "repro", "--push")
        names = [row["name"] for row in _status_rows(runner)]
    ((identity, record),) = shared._lock_data(clone_a, "p/plan")["output_hashes"].items()
    pushed = _pushed_keys(bucket)
    assert [name for name in names if name.startswith("p/cut@")] != []
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _OTHER_TREE_FILES) as root:
        _invoke(runner, "repro")
        older = listing.output_listing_path(lock.get_stages_dir(root / ".pivot"), identity)
        assert listing.digest(older.read_bytes()) != record["hash"]
        for relpath, text in _TREE_FILES.items():
            (root / relpath).write_text(text)
        walked = _walk_rows(runner)

    assert walked == [_hit(name, pushed[name]) for name in names]


def test_repro_runs_after_a_remote_row_with_an_inline_directory(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """The remote's row at p/plan's run key lists its directory's files inline, as an older
    pivot's rows do, and the remote holds those files. No pivot files such a row at a key this
    one computes, so no restore reads it: `pivot repro --remote-run-cache` names the miss and runs
    the stage."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as pushed:
        _invoke(runner, "repro", "--push", "p/plan")
    ((identity, record),) = shared._lock_data(pushed, "p/plan")["output_hashes"].items()
    assert types.is_dir_hash(record)
    members = listing.read(None, record, pushed / ".pivot" / "cache" / "files")
    path = types.identity_key(identity)
    key = _pushed_keys(bucket)["p/plan"]
    bucket.client.put_object(
        Bucket=bucket.name,
        Key=_row_key("p/plan", key),
        Body=restores._json(
            {
                "run_id": "inline-directory",
                "output_hashes": [
                    {"path": path, "hash": record["hash"], "manifest": members["files"]}
                ],
            }
        ),
    )
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as root:
        result = _invoke(runner, "repro", "--remote-run-cache", "p/plan")
        assert (root / "data" / "p" / "plan" / "a.yaml").read_text() == "value: 1\n"

    detail = f"the row cannot be read: the directory {path} lists its files inline"
    assert _miss_lines(result.stderr) == [_miss_line(url, "p/plan", key, detail)]


def test_walk_does_not_use_another_producers_listing_for_the_same_hash(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    url = bucket.remote.url
    pushed = _pushed_clone(runner, tmp_path, url, _TWIN_PRODUCERS_PIPELINE, _TREE_FILES)
    (record_a,) = shared._lock_data(pushed, "p/plan_a")["output_hashes"].values()
    pushed_keys = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url, _TWIN_PRODUCERS_PIPELINE, _TREE_FILES) as root:
        _invoke(runner, "repro", "p/plan_b")
        ((identity_b, record_b),) = shared._lock_data(root, "p/plan_b")["output_hashes"].items()
        assert record_a == record_b
        listing.output_listing_path(lock.get_stages_dir(root / ".pivot"), identity_b).write_bytes(
            b"0000000000000000 1 - stale.yaml\n"
        )
        cache.get_cache_path(root / ".pivot" / "cache" / "files", record_b["hash"]).unlink()
        assert (root / "data" / "p" / "plan_b" / "a.yaml").is_file()
        plain = {row["name"]: row for row in _status_rows(runner)}
        walked = {row["name"]: row for row in _walk_rows(runner)}
        assert record_b["hash"] not in shared._cache_objects(root)

    assert walked["p/plan_a"] == _hit("p/plan_a", pushed_keys["p/plan_a"])
    assert walked["p/plan_b"]["status"] == "cached"
    assert walked["p/plan_b"]["source"] == "local"
    assert {name for name in walked if name.startswith("p/cut_a@")} == {
        "p/cut_a@a",
        "p/cut_a@b",
    }
    assert plain["p/cut_b"]["status"] == "not_expanded"
    assert walked.get("p/cut_b") == plain["p/cut_b"]
    assert not any(name.startswith("p/cut_b@") for name in walked)


def test_optionless_pull_dry_run_refuses_stale_listing_when_same_hash_is_fetched(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """Two targeted templates whose producers' locks record the same directory hash, with the
    cache empty: one producer's committed listing is missing and the other's is stale. Under
    optionless `pivot pull --dry-run`, fetching the missing listing into scratch does not bypass
    the stale committed listing: the stale target is refused, matching main."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _TWIN_PRODUCERS_PIPELINE, _TREE_FILES) as root:
        _invoke(runner, "repro")
        _invoke(runner, "push")
        ((id_a, rec_a),) = shared._lock_data(root, "p/plan_a")["output_hashes"].items()
        ((id_b, rec_b),) = shared._lock_data(root, "p/plan_b")["output_hashes"].items()
        assert rec_a == rec_b, "both producers must record the same directory hash"
        stages_dir = lock.get_stages_dir(root / ".pivot")
        listing_a = listing.output_listing_path(stages_dir, id_a)
        listing_b = listing.output_listing_path(stages_dir, id_b)
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        listing_a.unlink()
        listing_b.write_bytes(b"0000000000000000 1 - stale.yaml\n")

        refused = runner.invoke(cli.cli, ["pull", "--dry-run", "p/cut_a", "p/cut_b"])
        missing_only = runner.invoke(cli.cli, ["pull", "--dry-run", "p/cut_a"])

    assert refused.exit_code != 0, refused.output
    assert "p/cut_b" in refused.output
    assert missing_only.exit_code == 0, missing_only.output


def test_walk_a_remote_producer_whose_listing_cannot_be_read_leaves_the_template_unexpanded(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """C16: the remote lost p/plan's directory listing. In clone B p/plan is stale, its reason
    naming the listing; p/cut stays not expanded, waiting for p/plan with that reason."""
    url = bucket.remote.url
    clone_a = _pushed_clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES)
    pushed = _pushed_keys(bucket)
    (record,) = shared._lock_data(clone_a, "p/plan")["output_hashes"].values()
    bucket.client.delete_object(
        Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, record["hash"])
    )
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES):
        walked = {row["name"]: row for row in _walk_rows(runner)}

    reason = walked["p/plan"]["reason"]
    assert reason.startswith("No previous run; remote run cache: "), reason
    assert record["hash"] in reason
    assert walked["p/plan"] == _stale("p/plan", reason, pushed["p/plan"])
    assert walked["p/cut"] == {
        "name": "p/cut",
        "status": "not_expanded",
        "reason": f"{status.NOT_EXPANDED_REASON_PREFIX}: waits for 'p/plan': {reason}",
        "upstream_stale": [],
        "outcome": "waits",
        "run_key": None,
    }


# =============================================================================
# Leave-out mode (C17), the option off (C19), no usable remote (C20), quiet (C21)
# =============================================================================


def test_leave_out_dry_run_takes_the_walk(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """C17: `pivot repro --all --keep-going --dry-run --remote-run-cache` (leave-out mode) gives
    the walk's results, as `repro --dry-run --remote-run-cache` does: in clone B, whose p/second
    changed, p/first would skip from the remote's row, and the others would run, each decided
    stage with the key `pivot repro --remote-run-cache` then reports."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    changed = shared._pipeline(tmp_path / "stage-runs.log").replace(
        'return first + "!"', 'return first + "?"'
    )
    with _clone(runner, tmp_path, url, changed):
        plain = _invoke(runner, "repro", "--dry-run", "--json", "--remote-run-cache")
        left_out = _invoke(
            runner, "repro", "--all", "--keep-going", "--dry-run", "--json", "--remote-run-cache"
        )
        ran = helpers.run_keys(_invoke(runner, "repro", "--remote-run-cache", "--jsonl").stdout)

    assert (
        json.loads(left_out.stdout)
        == json.loads(plain.stdout)
        == {
            "stages": {
                "p/first": {
                    "would_run": False,
                    "reason": _REMOTE_REASON,
                    "outcome": "run_cache",
                    "run_key": ran["p/first"],
                    "source": "remote",
                },
                "p/second": {
                    "would_run": True,
                    "reason": "No previous run",
                    "outcome": "run",
                    "run_key": ran["p/second"],
                },
                "p/third": {
                    "would_run": True,
                    "reason": "Upstream stale (p/second)",
                    "outcome": "waits",
                    "run_key": None,
                },
            }
        }
    )


_OPTION_OFF = [
    ("status",),
    ("status", "--json"),
    ("status", "--explain"),
    ("status", "--explain", "--json"),
    ("repro", "--explain"),
    ("repro", "--dry-run"),
    ("repro", "--dry-run", "--json"),
]


def test_without_the_option_status_explain_and_dry_run_read_no_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    bucket: shared._Bucket,
) -> None:
    """C19 (also Table H): without the option, in clone B, `pivot status` (text, --json,
    --explain, --explain --json), `repro --explain` and `repro --dry-run` (text, --json) print
    the same bytes and exit the same with every row on the remote as with none; no JSON holds
    ``source``, and the remote receives no call."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    assert shared._bucket_keys(bucket, f"{shared._PREFIX}ac/") != []
    with _clone(runner, tmp_path, url):
        calls = _record(mocker, url)
        with_rows = [runner.invoke(cli.cli, list(argv)) for argv in _OPTION_OFF]
        for name in shared._bucket_keys(bucket, f"{shared._PREFIX}ac/"):
            bucket.client.delete_object(Bucket=bucket.name, Key=name)
        without_rows = [runner.invoke(cli.cli, list(argv)) for argv in _OPTION_OFF]

    assert [(result.exit_code, result.stdout) for result in with_rows] == [
        (result.exit_code, result.stdout) for result in without_rows
    ]
    for argv, result in zip(_OPTION_OFF, with_rows, strict=True):
        assert result.exit_code == 0, (argv, result.output)
        assert '"source"' not in result.stdout, argv
    assert calls == []


@pytest.mark.parametrize(("remotes", "shadowed", "message"), options._UNUSABLE[:2])
@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(("status", "--remote-run-cache"), id="status"),
        pytest.param(("repro", "--dry-run", "--remote-run-cache"), id="dry-run"),
    ],
)
def test_walk_with_no_usable_remote_is_refused(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    argv: tuple[str, ...],
    remotes: dict[str, str],
    shadowed: tuple[str, ...],
    message: str,
) -> None:
    """C20: `pivot status --remote-run-cache` or `repro --dry-run --remote-run-cache` with no
    remote configured, or several and no ``default_remote``, is refused, exit 1, naming the
    option and the setting to fix, as A23; nothing runs."""
    assert shadowed == ()
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _write_project(root, remotes, shared._pipeline(log), _IN_FILES)
        result = runner.invoke(cli.cli, list(argv))

    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines()[-1] == (
        f"Error: --remote-run-cache needs a usable remote: {message}"
    )
    assert shared._ran(log) == []


def test_walk_hits_count_as_current_for_quiet_and_suggestions(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
) -> None:
    """C21: in clone B every stage is a remote hit: `pivot -q status --remote-run-cache` exits 0,
    as quiet status does when nothing is stale, where `pivot -q status` exits 1; and the
    suggestions hold no `pivot repro` line, where they hold one without the option."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    with _clone(runner, tmp_path, url):
        quiet_walked = runner.invoke(cli.cli, ["-q", "status", "--remote-run-cache"])
        quiet_plain = runner.invoke(cli.cli, ["-q", "status"])
        walked = json.loads(_invoke(runner, "status", "--remote-run-cache", "--json").stdout)
        plain = json.loads(_invoke(runner, "status", "--json").stdout)

    assert (quiet_walked.exit_code, quiet_walked.stdout) == (0, "")
    assert quiet_plain.exit_code == 1
    assert "suggestions" not in walked, walked
    assert plain["suggestions"] == ["Run `pivot repro` to execute 3 stale stages"]


# =============================================================================
# The renderings of a remote hit, on every surface
# =============================================================================


def _explain_text(result: click.testing.Result, pushed: Mapping[str, str]) -> None:
    """The explanations' text, which the console writes to stderr (``console.Console``)."""
    explained = helpers.explained_stages(result.stderr)
    for stage in _CHAIN:
        block = explained.get(stage, {})
        assert {label: block.get(label) for label in ("Status", "Run key", "Reason")} == {
            "Status": f"RESTORE ({_REMOTE_REASON})",
            "Run key": pushed[stage],
            "Reason": _REMOTE_REASON,
        }, result.stderr


def _dry_run_text(result: click.testing.Result, _pushed: Mapping[str, str]) -> None:
    assert result.stdout.splitlines() == [
        "Would run:",
        *(f"  {stage}: would restore ({_REMOTE_REASON})" for stage in _CHAIN),
    ]


def _dry_run_json(result: click.testing.Result, pushed: Mapping[str, str]) -> None:
    assert json.loads(result.stdout) == {
        "stages": {
            stage: {
                "would_run": False,
                "reason": _REMOTE_REASON,
                "outcome": "run_cache",
                "run_key": pushed[stage],
                "source": "remote",
            }
            for stage in _CHAIN
        }
    }


def _status_text(result: click.testing.Result, _pushed: Mapping[str, str]) -> None:
    assert result.stdout.splitlines()[:3] == [
        "Pipeline Status",
        "  3 stages: 3 cached, 0 stale",
        "  \u21e3 3 stages in the remote run cache: p/first, p/second, p/third",
    ]


def _status_json(result: click.testing.Result, pushed: Mapping[str, str]) -> None:
    stages = json.loads(result.stdout)["stages"]
    assert stages == [_hit(stage, pushed[stage]) for stage in _CHAIN]


def _explain_json(result: click.testing.Result, pushed: Mapping[str, str]) -> None:
    stages = json.loads(result.stdout)["stages"]
    assert stages == [
        {
            "name": stage,
            "status": "cached",
            "reason": _REMOTE_REASON,
            "will_run": False,
            "is_forced": False,
            "code_changes": [],
            "param_changes": [],
            "dep_changes": [],
            "upstream_stale": [],
            "outcome": "run_cache",
            "run_key": pushed[stage],
            "source": "remote",
        }
        for stage in _CHAIN
    ]


@pytest.mark.parametrize(
    ("argv", "check"),
    [
        pytest.param(("status",), _status_text, id="status-text"),
        pytest.param(("status", "--json"), _status_json, id="status-json"),
        pytest.param(("status", "--explain"), _explain_text, id="status-explain-text"),
        pytest.param(("status", "--explain", "--json"), _explain_json, id="status-explain-json"),
        pytest.param(("repro", "--explain"), _explain_text, id="repro-explain"),
        pytest.param(("repro", "--dry-run"), _dry_run_text, id="repro-dry-run-text"),
        pytest.param(("repro", "--dry-run", "--json"), _dry_run_json, id="repro-dry-run-json"),
        pytest.param(
            ("repro", "--all", "--keep-going", "--dry-run"), _dry_run_text, id="leave-out-text"
        ),
        pytest.param(
            ("repro", "--all", "--keep-going", "--dry-run", "--json"),
            _dry_run_json,
            id="leave-out-json",
        ),
    ],
)
def test_every_explanation_surface_names_a_remote_hit(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: shared._Bucket,
    argv: tuple[str, ...],
    check: Callable[[click.testing.Result, Mapping[str, str]], None],
) -> None:
    """The renderings inventory: in clone B, where the remote's rows resolve the whole chain
    (C4), each surface of a walk result names each stage as a remote hit, in the words of the
    plan's "Renderings of a walk result" list, each with the key clone A pushed its row at."""
    url = bucket.remote.url
    _pushed_clone(runner, tmp_path, url)
    with _clone(runner, tmp_path, url):
        result = _invoke(runner, *argv, "--remote-run-cache")

    check(result, _pushed_keys(bucket))


# =============================================================================
# A step that fails after its decision, on every surface
# =============================================================================


class _Arranged(NamedTuple):
    """A project of the table, arranged (``_Input.arrange``)."""

    root: pathlib.Path
    named: str | None
    """The path the error of the producer's failing step names; None where none fails."""
    remote: bool
    """Whether the project has a remote, whose rows a command reads with ``--remote-run-cache``."""


@contextlib.contextmanager
def _edited_producer(
    fault: Callable[[pathlib.Path, pytest.MonkeyPatch], str],
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> Iterator[_Arranged]:
    """``helpers.edited_producer``'s project, with no remote, under ``fault``, which makes the
    restore of p/make's locked output fail after its decision."""
    del url
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        helpers.edited_producer(runner, root)
        yield _Arranged(root, fault(root, monkeypatch), remote=False)


@contextlib.contextmanager
def _remote_clone(  # noqa: PLR0913 - the clone's project beside the fixtures
    pipeline: str | None,
    files: Mapping[str, str],
    arrange: Callable[[pathlib.Path, pathlib.Path, pytest.MonkeyPatch], str | None],
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> Iterator[_Arranged]:
    """Clone B of ``pipeline`` with ``files`` (``_clone``), after clone A pushed it, under
    ``arrange`` (given clone A, clone B and ``monkeypatch``)."""
    clone_a = _pushed_clone(runner, tmp_path, url, pipeline, files)
    with _clone(runner, tmp_path, url, pipeline, files) as root:
        yield _Arranged(root, arrange(clone_a, root, monkeypatch), remote=True)


def _copy_cache(clone_a: pathlib.Path, root: pathlib.Path) -> None:
    """Give the clone at ``root`` every object, and every listing, of clone A's cache."""
    shutil.copytree(clone_a / ".pivot" / "cache", root / ".pivot" / "cache", dirs_exist_ok=True)


def _read_only_output(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Make p/first's output directory a read-only mount, so the restore of its row raises
    EROFS: the run downloads the row's objects first, which clone B's cache lacks. The path the
    error names."""
    del clone_a
    output_dir = root / "data" / "p"
    output_dir.mkdir(parents=True)
    helpers.mount_read_only(monkeypatch, output_dir)
    return str(output_dir / "first.txt")


def _read_only_output_with_cached_objects(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """``_read_only_output``, with clone A's cache in clone B, so the restore downloads nothing."""
    _copy_cache(clone_a, root)
    return _read_only_output(clone_a, root, monkeypatch)


def _unrecorded_empty_directory(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give clone B clone A's cache, and p/plan's output as clone A's run wrote it with an empty
    directory the row's listing does not record, which a restore of the row would delete: the
    run's restore refuses the row, so the run forgets it and decides again, and no step fails."""
    del monkeypatch
    _copy_cache(clone_a, root)
    pipeline, _ = _loaded(root)
    output = helpers.get_output_path("p/plan", pipeline=pipeline)
    shutil.copytree(clone_a / output.relative_to(root), output)
    (output / "unrecorded").mkdir()


def _readlink_failing(
    real: Callable[..., str | bytes],
    link: str,
    path: str | os.PathLike[str],
    *,
    dir_fd: int | None = None,
) -> str | bytes:
    """``real``'s ``os.readlink``, failing with EIO for ``link``, a link Pivot then cannot
    classify."""
    if dir_fd is None and os.path.abspath(path) == link:
        raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(path))
    return real(path, dir_fd=dir_fd)


def _unclassifiable_link(
    clone_a: pathlib.Path, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Put in p/plan's output directory a link Pivot cannot classify (its read fails with EIO),
    so the restore of the row raises ``UnreadableLinkError``. The link's path."""
    del clone_a
    pipeline, _ = _loaded(root)
    output = helpers.get_output_path("p/plan", pipeline=pipeline)
    output.mkdir(parents=True)
    link = output / "a.yaml"
    link.symlink_to(root / "data" / "raw" / "plan.yaml")
    monkeypatch.setattr(
        os, "readlink", functools.partial(_readlink_failing, os.readlink, str(link))
    )
    return str(link)


class _Command(NamedTuple):
    """A command of the table, as a project runs it."""

    argv: tuple[str, ...]
    rows: bool
    """Whether it reads the remote's rows: given ``--remote-run-cache`` in a project with a
    remote. `pivot run`, `verify` and the RPC `explain` read none."""
    targets: bool = False
    """Whether it names each stage (no mapped stage) as a target, as `pivot run` takes them."""


_KEPT_GOING = _Command(("repro", "--all", "--keep-going", "--jsonl"), rows=True)
_REPRO = _Command(("repro", "--jsonl"), rows=True)
_RUN = _Command(("run", "--jsonl"), rows=False, targets=True)


class _Producer(NamedTuple):
    """What the run decides for the producer of an input: its outcome and source, and whether
    its step then fails with the input's error."""

    outcome: str
    source: str | None
    fails: bool


class _Input(NamedTuple):
    """A row of the table: a project and what the run decides there."""

    arrange: Callable[
        [click.testing.CliRunner, pathlib.Path, pytest.MonkeyPatch, str],
        contextlib.AbstractContextManager[_Arranged],
    ]
    producer: str
    waiting: Mapping[str, tuple[str, ...]]
    """Each stage and mapped stage below the producer, with the stages it waits on."""
    mapped: tuple[str, ...]
    """The mapped stages among ``waiting``."""
    with_rows: _Producer
    """The producer's decision where the command reads the remote's rows."""
    without_rows: _Producer
    """The producer's decision where the command reads none."""
    runs: tuple[_Command, ...]
    """The runs, in their order: each but the last changes nothing in the project."""


# Restored from its lock, whose restore fails after the decision
_RESTORE_FAILS = _Producer("restore", "local", fails=True)
# Restored from the remote's row, whose restore fails after the decision
_ROW_FAILS = _Producer("run_cache", "remote", fails=True)
# Run: no lock, no local row, and no row read or kept
_RUNS = _Producer("run", None, fails=False)

_CHAIN_WAITING = {"p/second": ("p/first",), "p/third": ("p/second",)}
_TREE_WAITING = {"p/pick": ("p/plan",), "p/cut": ("p/plan",)}

# Each input of finding 4 (a matching lock whose restore fails), D (a remote row a prediction
# passed whatever its restore met) and E (a remote row whose step fails after its decision)
_INPUTS = [
    pytest.param(
        _Input(
            functools.partial(_edited_producer, helpers.unreadable_object),
            "p/make",
            {"p/use": ("p/make",)},
            (),
            _RESTORE_FAILS,
            _RESTORE_FAILS,
            (_KEPT_GOING, _REPRO, _RUN),
        ),
        id="unreadable-object",
        marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 object"),
    ),
    pytest.param(
        _Input(
            functools.partial(_edited_producer, helpers.read_only_output_directory),
            "p/make",
            {"p/use": ("p/make",)},
            (),
            _RESTORE_FAILS,
            _RESTORE_FAILS,
            (_KEPT_GOING, _REPRO, _RUN),
        ),
        id="read-only-mount",
    ),
    pytest.param(
        _Input(
            functools.partial(_remote_clone, None, _IN_FILES, _read_only_output),
            "p/first",
            _CHAIN_WAITING,
            (),
            _ROW_FAILS,
            _RUNS,
            (_KEPT_GOING, _REPRO, _RUN),
        ),
        id="remote-row-read-only-output",
    ),
    pytest.param(
        _Input(
            functools.partial(
                _remote_clone, _TREE_PIPELINE, _TREE_FILES, _unrecorded_empty_directory
            ),
            "p/plan",
            _TREE_WAITING,
            ("p/cut",),
            _RUNS,
            _RUNS,
            (_KEPT_GOING,),
        ),
        id="remote-row-unrecorded-empty-directory",
    ),
    pytest.param(
        _Input(
            functools.partial(_remote_clone, _TREE_PIPELINE, _TREE_FILES, _unclassifiable_link),
            "p/plan",
            _TREE_WAITING,
            ("p/cut",),
            _ROW_FAILS,
            _RUNS,
            (_KEPT_GOING, _REPRO, _RUN),
        ),
        id="remote-row-unclassifiable-link",
    ),
    pytest.param(
        _Input(
            functools.partial(
                _remote_clone, None, _IN_FILES, _read_only_output_with_cached_objects
            ),
            "p/first",
            _CHAIN_WAITING,
            (),
            _ROW_FAILS,
            _RUNS,
            (_KEPT_GOING, _REPRO, _RUN),
        ),
        id="remote-row-read-only-output-objects-cached",
    ),
]


# What a surface does not show of a stage
_UNSHOWN: Any = ...


class _Said(NamedTuple):
    """What one surface says of one stage, ``_UNSHOWN`` for what it does not show."""

    outcome: object = _UNSHOWN
    run_key: object = _UNSHOWN
    source: object = _UNSHOWN
    reason: object = _UNSHOWN
    current: object = _UNSHOWN
    """Whether it counts the stage as current: cached, not stale and not failed."""
    waits_on: object = _UNSHOWN


class _Asked(NamedTuple):
    """What a surface is asked in one project of the table."""

    runner: click.testing.CliRunner
    pipeline: PipelineLike
    remote: bool
    stages: tuple[str, ...]
    """Each stage, but the mapped stages, in the order a run takes them."""
    mapped: tuple[str, ...]

    def argv(self, command: _Command) -> list[str]:
        """``command`` as this project runs it."""
        flag = ["--remote-run-cache"] if command.rows and self.remote else []
        return [*command.argv, *flag, *(self.stages if command.targets else ())]


class _Shown(NamedTuple):
    """What one surface showed: what it says of each stage it names, its counts, and the result
    of its command."""

    stages: dict[str, _Said]
    counts: dict[str, int] | None
    result: click.testing.Result | None


def _invoked(asked: _Asked, command: _Command, exit_code: int = 0) -> click.testing.Result:
    result = asked.runner.invoke(cli.cli, asked.argv(command))
    assert result.exit_code == exit_code, (command, result.output)
    return result


def _source(row: Mapping[str, Any], command: _Command, asked: _Asked) -> object:
    """The source a JSON row names, which a command shows only with ``--remote-run-cache``."""
    if not (command.rows and asked.remote):
        return _UNSHOWN
    return row["source"] if "source" in row else None


def _decided_surface(asked: _Asked) -> _Shown:
    """``pivot.api.stage_decisions``, reading the remote's rows where the project has one."""
    rows = api.stage_decisions(asked.pipeline, remote_run_cache=asked.remote)
    stages = {
        row["stage"]: _Said(
            row["outcome"], row["run_key"], row["source"], row["reason"], waits_on=row["waits_on"]
        )
        for row in rows
    }
    return _Shown(stages, None, None)


def _status_json_surface(asked: _Asked, explain: tuple[str, ...] = ()) -> _Shown:
    """`pivot status --json`, or with ``explain`` its `--explain --json`: a mapped stage not yet
    expanded names no stage in ``upstream_stale``. Under ``--explain`` each row's ``will_run``
    says what its ``status`` says."""
    command = _Command(("status", "--json", *explain), rows=True)
    stages = dict[str, _Said]()
    for row in json.loads(_invoked(asked, command).stdout)["stages"]:
        current: object = row["status"] == "cached"
        if "will_run" in row and row["will_run"] is current:
            current = f"status {row['status']} beside will_run {row['will_run']}"
        stages[row["name"]] = _Said(
            row["outcome"],
            row["run_key"],
            _source(row, command, asked),
            row["reason"],
            current,
            _UNSHOWN if row["status"] == "not_expanded" else row["upstream_stale"],
        )
    return _Shown(stages, None, None)


def _status_text_surface(asked: _Asked) -> _Shown:
    """`pivot status`'s Pipeline Status section: each stage's icon (the check mark of a cached
    stage) and reason, its counts, and how many stages its note names in the remote run cache."""
    section = helpers.pipeline_section(_invoked(asked, _Command(("status",), rows=True)).stdout)
    stages = {
        name: _Said(reason=line.reason, current=line.icon == "\u2713")
        for name, line in section.stages.items()
    }
    hits = [re.match(r"\s*\u21e3 (\d+) ", note) for note in section.notes]
    in_remote = sum(int(hit[1]) for hit in hits if hit is not None)
    return _Shown(stages, {**section.counts, "in the remote run cache": in_remote}, None)


def _explain_text_surface(asked: _Asked, command: _Command) -> _Shown:
    """``command`` with ``--explain``: each stage's run key and reason, and its summary."""
    result = _invoked(asked, command._replace(argv=(*command.argv, "--explain")))
    stages = {
        name: _Said(
            run_key=block["Run key"] if "Run key" in block else None, reason=block["Reason"]
        )
        for name, block in helpers.explained_stages(result.stderr).items()
    }
    return _Shown(stages, helpers.explain_summary(result.stderr), None)


def _dry_run_surface(asked: _Asked, command: _Command) -> _Shown:
    """The JSON document of ``command``, a dry run."""
    result = _invoked(asked, command)
    stages = {
        name: _Said(
            row["outcome"],
            row["run_key"],
            _source(row, command, asked),
            row["reason"],
            not row["would_run"],
            _UNSHOWN,
        )
        for name, row in json.loads(result.stdout)["stages"].items()
    }
    return _Shown(stages, None, result)


async def _rpc_explained(
    pipeline: PipelineLike, stages: Iterable[str]
) -> dict[str, types.StageExplanation]:
    """Each of ``stages`` as the RPC `explain` query of a session serving ``pipeline`` answers
    it, in this process, by stage."""
    async with engine_mod.Engine(pipeline=pipeline) as served:
        handler = agent_rpc.AgentRpcHandler(engine=served)
        return {
            stage: cast(
                "types.StageExplanation", await handler.handle_query("explain", {"stage": stage})
            )
            for stage in stages
        }


def _rpc_surface(asked: _Asked) -> _Shown:
    """The RPC `explain` answer of each stage, each mapped stage and its instance of key a. The
    serving session reads no remote row and names no source."""
    names = (*asked.stages, *asked.mapped, *(f"{name}@a" for name in asked.mapped))
    answered = anyio.run(_rpc_explained, asked.pipeline, names)
    stages = {
        name: _Said(
            answer["outcome"] if "outcome" in answer else None,
            answer["run_key"] if "run_key" in answer else None,
            _UNSHOWN,
            answer["reason"],
            not answer["will_run"],
            answer["waits_on"] if "waits_on" in answer else None,
        )
        for name, answer in answered.items()
    }
    return _Shown(stages, None, None)


def _verify_surface(asked: _Asked) -> _Shown:
    """`pivot verify --json`, which fails: whether it passes each stage, and its reason."""
    verified = json.loads(_invoked(asked, _Command(("verify", "--json"), rows=False), 1).stdout)
    stages = {
        row["name"]: _Said(reason=row["reason"], current=row["status"] == "passed")
        for row in verified["stages"]
    }
    return _Shown(stages, {"passed": int(verified["passed"])}, None)


def _pull_surface(asked: _Asked) -> _Shown:
    """`pivot pull --remote-run-cache`: the counts of its row line, and why it fetches no row of
    each stage it names."""
    lines = _invoked(asked, _Command(("pull",), rows=True)).stdout.splitlines()
    (counted,) = [line for line in lines if line.startswith("Run-cache rows from ")]
    counts = {label: int(number) for number, label in re.findall(r"(\d+) ([a-z ]+)", counted)}
    named = (re.fullmatch(r"  (\S+): (.*)", line) for line in lines)
    stages = {found[1]: _Said(reason=found[2]) for found in named if found is not None}
    return _Shown(stages, counts, None)


class _Surface(NamedTuple):
    """A surface of the table: how it is read, whether it reads the remote's rows, which stages
    it names (``"stages"``, ``"mapped"``, ``"instances"``), and its counts for an input."""

    read: Callable[[_Asked], _Shown]
    rows: bool
    names: tuple[str, ...]
    counts: Callable[[_Input], dict[str, int]] | None = None
    remote_only: bool = False


def _plain(case: _Input) -> list[str]:
    """The stages of ``case``'s project, no mapped stage among them, in the order a run takes
    them."""
    return [case.producer, *(name for name in case.waiting if name not in case.mapped)]


def _status_counts(case: _Input) -> dict[str, int]:
    """`pivot status`'s counts in ``case``'s project: no stage is current, and the remote run
    cache resolves none."""
    stages = len(_plain(case))
    return {"stages": stages, "cached": 0, "stale": stages, "in the remote run cache": 0}


def _summary(case: _Input) -> dict[str, int]:
    """An explanations' summary in ``case``'s project: every stage will run, and each mapped
    stage is not yet expanded."""
    shown = {"will run": len(_plain(case)), "unchanged": 0}
    return shown | ({"not yet expanded": len(case.mapped)} if case.mapped else {})


def _run_summary(case: _Input) -> dict[str, int]:
    """`pivot run --explain`'s summary in ``case``'s project, which names no mapped stage."""
    return {"will run": len(_plain(case)), "unchanged": 0}


def _verify_counts(case: _Input) -> dict[str, int]:
    """`pivot verify` passes no project of the table."""
    del case
    return {"passed": 0}


def _pull_counts(case: _Input) -> dict[str, int]:
    """`pivot pull --remote-run-cache` fetches no row: each stage has no lock and none it can
    fetch."""
    return {"fetched": 0, "without a row": len(_plain(case)), "failed": 0}


_EVERY = ("stages", "mapped")
_LEFT_OUT = _Command((*helpers.DRY_RUN_KEEP_GOING,), rows=True)


_SURFACES = {
    "stage_decisions": _Surface(_decided_surface, True, _EVERY),
    "status --json": _Surface(_status_json_surface, True, _EVERY),
    "status --explain --json": _Surface(
        functools.partial(_status_json_surface, explain=("--explain",)), True, _EVERY
    ),
    "status": _Surface(_status_text_surface, True, _EVERY, _status_counts),
    "status --explain": _Surface(
        functools.partial(_explain_text_surface, command=_Command(("status",), rows=True)),
        True,
        _EVERY,
        _summary,
    ),
    "repro --explain": _Surface(
        functools.partial(_explain_text_surface, command=_Command(("repro",), rows=True)),
        True,
        _EVERY,
        _summary,
    ),
    "run --explain": _Surface(
        functools.partial(
            _explain_text_surface, command=_Command(("run",), rows=False, targets=True)
        ),
        False,
        ("stages",),
        _run_summary,
    ),
    "repro --dry-run --json": _Surface(
        functools.partial(
            _dry_run_surface, command=_Command(("repro", "--dry-run", "--json"), rows=True)
        ),
        True,
        _EVERY,
    ),
    "run --dry-run --json": _Surface(
        functools.partial(
            _dry_run_surface,
            command=_Command(("run", "--dry-run", "--json"), rows=False, targets=True),
        ),
        False,
        ("stages",),
    ),
    "the leave-out dry run": _Surface(
        functools.partial(_dry_run_surface, command=_LEFT_OUT), True, _EVERY
    ),
    "the RPC explain": _Surface(_rpc_surface, False, ("stages", "mapped", "instances")),
    "verify": _Surface(_verify_surface, False, _EVERY, _verify_counts),
    "pull --remote-run-cache": _Surface(
        _pull_surface, True, ("stages",), _pull_counts, remote_only=True
    ),
}


def _named(case: _Input, names: tuple[str, ...]) -> list[str]:
    """The stages a surface that names ``names`` names in ``case``'s project."""
    found = list[str]()
    for kind in names:
        match kind:
            case "stages":
                found += _plain(case)
            case "mapped":
                found += case.mapped
            case _:
                found += [f"{name}@a" for name in case.mapped]
    return found


def _expected(
    case: _Input, name: str, decided: _Producer, run_key: str
) -> tuple[_Said, list[str], bool | None]:
    """What every surface says of stage ``name`` (an instance as its mapped stage), where the
    producer is decided ``decided`` at ``run_key``: its fields, the stages its reason names, and
    whether its reason names the arranged error (None for a stage below the producer, whose
    reason may give why the producer is not current)."""
    stage = registry.template_of(name, case.mapped) or name
    if stage == case.producer:
        said = _Said(decided.outcome, run_key, decided.source, current=False, waits_on=[])
        return said, [], decided.fails
    waits_on = list(case.waiting[stage])
    return _Said("waits", None, None, current=False, waits_on=waits_on), waits_on, None


def _surface_departures(
    case: _Input, arranged: _Arranged, label: str, shown: _Shown, run_key: str
) -> list[str]:
    """Each way surface ``label``'s ``shown`` departs from the row ``case`` gives it."""
    surface = _SURFACES[label]
    decided = case.with_rows if surface.rows and arranged.remote else case.without_rows
    names = _named(case, surface.names)
    found = list[str]()
    if sorted(shown.stages) != sorted(names):
        found.append(f"{label} names {sorted(shown.stages)}, not {sorted(names)}")
    if surface.counts is not None and shown.counts != surface.counts(case):
        found.append(f"{label} counts {shown.counts}, not {surface.counts(case)}")
    for name in names:
        said = shown.stages.get(name)
        if said is None:
            continue
        expected, waited, names_error = _expected(case, name, decided, run_key)
        for field in _Said._fields:
            value = getattr(said, field)
            if field != "reason" and value is not _UNSHOWN and value != getattr(expected, field):
                found.append(
                    f"{label}: {name}'s {field} is {value!r}, not {getattr(expected, field)!r}"
                )
        if said.reason is _UNSHOWN:
            continue
        reason = str(said.reason)
        found += [
            f"{label}: {name}'s reason names no {each}: {reason!r}"
            for each in waited
            if each not in reason
        ]
        if names_error is True and str(arranged.named) not in reason:
            found.append(f"{label}: {name}'s reason names no {arranged.named}: {reason!r}")
        if names_error is False and arranged.named is not None and arranged.named in reason:
            found.append(f"{label}: {name}'s reason names {arranged.named}: {reason!r}")
    return found


def _run_departures(
    case: _Input, arranged: _Arranged, command: _Command, result: click.testing.Result, run_key: str
) -> list[str]:
    """Each way ``result``, the run ``command``, departs from the row ``case`` gives it: it ends
    the producer as decided, failing it with the error where its step fails, and blocks each
    stage below it there, else blocks none."""
    decided = case.with_rows if command.rows and arranged.remote else case.without_rows
    completed = helpers.completed_stages(result.stdout)
    label = " ".join(command.argv)
    made = completed[case.producer] if case.producer in completed else {}
    ended = {field: made[field] if field in made else None for field in ("status", "outcome")}
    expected = {"status": "failed" if decided.fails else "ran", "outcome": decided.outcome}
    found = [f"{label}: {case.producer} ends {ended}, not {expected}"] if ended != expected else []
    if "run_key" not in made or made["run_key"] != run_key:
        found.append(f"{label}: {case.producer}'s run key is not {run_key}: {made}")
    if decided.fails and str(arranged.named) not in str(made["reason"] if "reason" in made else ""):
        found.append(f"{label}: {case.producer}'s reason names no {arranged.named}: {made}")
    if result.exit_code != int(decided.fails):
        found.append(f"{label} exits {result.exit_code}\n{result.output}")
    for name in case.waiting:
        event = completed[name] if name in completed else None
        blocked = event is not None and event["status"] == "blocked" and "outcome" not in event
        if decided.fails and not blocked:
            found.append(f"{label} does not block {name}: {event}")
        if not decided.fails and event is not None and event["status"] == "blocked":
            found.append(f"{label} blocks {name}: {event}")
    return found


def _completed(
    argv: Iterable[str], result: click.testing.Result
) -> subprocess.CompletedProcess[str]:
    """``result`` of ``argv``, a command run in this process, as the installed `pivot`'s."""
    return subprocess.CompletedProcess(list(argv), result.exit_code, result.stdout, result.stderr)


def _read_surfaces(asked: _Asked) -> dict[str, _Shown]:
    """What each surface shows in ``asked``'s project, but the pull in a project with no remote."""
    return {
        label: surface.read(asked)
        for label, surface in _SURFACES.items()
        if asked.remote or not surface.remote_only
    }


def _key_departures(
    asked: _Asked, bucket: shared._Bucket, producer: str, run_key: str
) -> list[str]:
    """In a project with a remote, ``producer``'s ``run_key`` is the key of its row there."""
    if not asked.remote:
        return []
    pushed = _pushed_keys(bucket)[producer]
    return [] if pushed == run_key else [f"the run key {run_key} is not the remote's {pushed}"]


@pytest.mark.parametrize("case", _INPUTS)
def test_a_step_that_fails_after_its_decision_ends_alike_on_every_surface(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    bucket: shared._Bucket,
    case: _Input,
) -> None:
    """The table of a step that fails after its decision: each input (``_INPUTS``) on each
    surface (``_SURFACES``), then its runs (``_Input.runs``). Each surface names the producer
    with the outcome, run key and source the run decides, and the error its step fails with,
    where it fails, or no such error; each stage and mapped stage below it waits on the stages
    above it, with no run key; every surface counts each stage as not current, where it counts
    one that cannot run (a stage whose step failed is not current). A surface that reads no
    remote row decides the producer as the run that reads none (``_Input.without_rows``). Each
    run fails the producer with that error and blocks the stages below it, or runs it and blocks
    none; the leave-out dry run agrees with its run (``keep_going_agreement.disagreements``)."""
    with case.arrange(runner, tmp_path, monkeypatch, bucket.remote.url) as arranged:
        pipeline, all_stages = _loaded(arranged.root)
        asked = _Asked(
            runner,
            pipeline,
            arranged.remote,
            tuple(_plain(case)),
            case.mapped,
        )
        assert set(all_stages) == set(asked.stages), all_stages
        shown = _read_surfaces(asked)
        producers = keep_going_agreement.discovered_producers(arranged.root)
        runs = [runner.invoke(cli.cli, asked.argv(command)) for command in case.runs]

    run_key = str(helpers.completed_stages(runs[0].stdout)[case.producer]["run_key"])
    found = _key_departures(asked, bucket, case.producer, run_key)
    for label, seen in shown.items():
        found += _surface_departures(case, arranged, label, seen, run_key)
    for command, result in zip(case.runs, runs, strict=True):
        found += _run_departures(case, arranged, command, result, run_key)
    left_out = shown["the leave-out dry run"].result
    assert left_out is not None, "the leave-out dry run keeps its result"
    found += keep_going_agreement.disagreements(
        _completed(asked.argv(_LEFT_OUT), left_out),
        _completed(asked.argv(_KEPT_GOING), runs[0]),
        roots=(arranged.root,),
        mapped=case.mapped,
        producers=producers,
    )
    assert found == [], "\n".join(found)
