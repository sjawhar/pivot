"""The walk of the run-cache tiers that `pivot status`, `status --explain`, `repro --explain` and
`repro --dry-run` take under `--remote-run-cache` (``status.walk_run_cache``): the in-process rows
of Table C (C1-C23), L11 (`pivot pull --remote-run-cache` of a mapped stage whose listing it
fetches to expand it walks each producer once), and the renderings inventory.

Each test runs in this process. A project here is the chain of ``test_shared_run_cache``
(p/first -> p/second -> p/third over in.txt), or a project of its own, with one remote, ``origin``,
a bucket on the in-process moto server. Clone A runs the project with `pivot repro --push`
(``CliRunner``), which sends each stage's objects and row to the remote as the stage finishes;
clone B, at another path, holds the project alone: no lock, cache or state. A test then asks
`pivot status --remote-run-cache` (and the other commands) in a clone, or calls
``status.walk_run_cache`` there. ``test_remote_run_cache._record`` records every call the S3
backend receives from then on, so a test sees which rows were read (``get_run_cache_body``)
and what was downloaded.

A clone A that several tests start from is a seed (``_seed_builds``): built once a session for
every xdist worker, its bucket kept beside it, and copied, with its bucket made again on the
worker's moto server, for each test (``_Seeds.pushed``).

Each case of ``_PARTS`` reads, in the normal test job, a part of the predictions of
``_helper_every_outcome``, or of the checks of a target's status (the targeted command, the
untargeted one, the run), that its test can read (``_EVERY``); between them the parts read each
one (``test_status_run_cache_walk_parts_cover_every_surface``). ``PIVOT_DIFFERENTIAL_SEEDS=N``
reads everything in cases 0 to N-1 of the full grid (``_FULL``), and ``=A:B`` in cases A to B-1.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import json
import os
import pathlib
import re
import shutil
from typing import TYPE_CHECKING, Any, NamedTuple

import click.testing
import pytest
import xxhash
import yaml
from aiobotocore import client as aiobotocore_client
from botocore import exceptions as botocore_exc

from pivot import api, cli, discovery, exceptions, loaders, project, skip, status, types
from pivot.engine import graph as engine_graph
from pivot.remote import batch, keys, run_cache, storage
from pivot.storage import cache, listing, lock, state, workspace
from tests import buckets, conftest, helpers, xxh64_forge
from tests import test_orphan_removal as orphan_removal
from tests.cli import map_removal_project
from tests.cli import test_remote_run_cache_options as options
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores
from tests.remote import test_run_cache_rows as rows
from tests.remote import test_s3_remote

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Mapping
    from unittest import mock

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
def bucket(moto_services: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> buckets.S3Bucket:
    """A fresh bucket on the in-process moto server (``buckets.reached_s3_bucket``), as the
    remote ``s3://<bucket>/cache``."""
    return buckets.reached_s3_bucket(moto_services["s3"], monkeypatch)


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


def _pushed_keys(bucket: buckets.S3Bucket) -> dict[str, str]:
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
# Seeds: the clones tests start from, each built once a session
# =============================================================================


class _Pushed(NamedTuple):
    """A test's copy of a seed's clone, the seed's bucket on this process's moto server holding
    again what the seed's build left there, and the run key of each stage the build's `--jsonl`
    run reported."""

    root: pathlib.Path
    bucket: buckets.S3Bucket
    run_keys: dict[str, str]


def _seed_bucket(name: str) -> str:
    """The bucket the remote of the seed ``name`` names: the tree seed's for ``tree-three``,
    whose clone is a copy of that seed's, else one of its own."""
    return "walk-tree" if name == "tree-three" else f"walk-{name}"


def _seed_url(bucket: str) -> str:
    return f"s3://{bucket}/cache"


def _refill(client: buckets.S3Client, bucket: str, objects: Mapping[str, str]) -> None:
    """Make the bucket ``bucket`` on the server ``client`` reaches hold ``objects`` alone: each
    body, in base64, by key."""
    client.create_bucket(Bucket=bucket)
    for item in client.list_objects_v2(Bucket=bucket).get("Contents", []):
        client.delete_object(Bucket=bucket, Key=item["Key"])
    for key, body in objects.items():
        client.put_object(Bucket=bucket, Key=key, Body=base64.b64decode(body))


@contextlib.contextmanager
def _inside(root: pathlib.Path) -> Iterator[pathlib.Path]:
    """The clone at ``root`` as the working directory and the project root while the block
    runs."""
    with contextlib.chdir(root), project.bound_root(root):
        yield root


def _invoked_in(root: pathlib.Path, *argv: str) -> click.testing.Result:
    """`pivot <argv>`, run in this process in the clone at ``root``; it must exit 0."""
    with _inside(root):
        return _invoke(click.testing.CliRunner(), *argv)


class _Seeds:
    """The clones this module's tests start from (``_seed_builds``), each built once in
    ``base``, the first time a test asks for it, for every xdist worker that shares ``base``
    (``helpers.built_once``), and copied for each test. Each xdist worker serves moto of its own
    at ``endpoint``, so a test gets there the bucket its seed's remote names, holding again what
    the build left in it."""

    _base: pathlib.Path
    _endpoint: str
    _reach: buckets.S3Bucket | None

    def __init__(self, base: pathlib.Path, endpoint: str) -> None:
        self._base = base
        self._endpoint = endpoint
        self._reach = None

    @property
    def chain(self) -> str:
        """The chain (``shared._pipeline``), logging its runs beside the seeds: a clone a test
        makes holds the pipeline of the seed's clone, so each stage keys alike in both."""
        return shared._pipeline(self._base / "stage-runs.log")

    def _client(self) -> buckets.S3Bucket:
        """A client of this process's moto server, and the environment that reaches it."""
        if self._reach is None:
            self._reach = buckets.s3_bucket(self._endpoint)
        return self._reach

    def record(self, name: str) -> dict[str, Any]:
        """What the build of the seed ``name`` recorded, built first in this process's
        environment of the moto server where no worker has built it yet."""
        with pytest.MonkeyPatch.context() as scoped:
            for variable, value in self._client().remote.env.items():
                scoped.setenv(variable, value)
            return helpers.built_once(self._base / name, functools.partial(self._build, name))

    def _build(self, name: str, root: pathlib.Path) -> dict[str, Any]:
        root.mkdir()
        return _seed_builds()[name](self, root, _seed_bucket(name))

    def run_keys(self, name: str) -> dict[str, str]:
        """The run key of each stage the `--jsonl` run of the build of seed ``name`` reported."""
        return dict(self.record(name)["run_keys"])

    def copy(self, name: str, root: pathlib.Path) -> None:
        """Copy into ``root`` the clone of the seed ``name``, as its build left it."""
        self.record(name)
        helpers.copy_tree(self._base / name, root)

    def fill(self, bucket: str, objects: Mapping[str, str]) -> None:
        """Make the bucket ``bucket`` here hold ``objects`` alone (``_refill``)."""
        _refill(self._client().client, bucket, objects)

    def objects(self, bucket: str) -> dict[str, str]:
        """Each object the bucket ``bucket`` here holds, in base64, by key."""
        client = self._client().client
        listed = client.list_objects_v2(Bucket=bucket).get("Contents", [])
        return {
            str(item["Key"]): base64.b64encode(
                client.get_object(Bucket=bucket, Key=item["Key"])["Body"].read()
            ).decode()
            for item in listed
        }

    def pushed(self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, name: str) -> _Pushed:
        """A copy at ``tmp_path``/a of the clone of the seed ``name``, its bucket here holding
        again what the build left there, which this process's environment reaches from now on,
        and the run keys the build recorded."""
        record = self.record(name)
        reach = self._client()
        bucket = _seed_bucket(name)
        self.fill(bucket, record["objects"])
        for variable, value in reach.remote.env.items():
            monkeypatch.setenv(variable, value)
        root = tmp_path / "a"
        helpers.copy_tree(self._base / name, root)
        remote = buckets.Remote(_seed_url(bucket), reach.remote.env)
        return _Pushed(
            root, buckets.S3Bucket(remote, reach.client, bucket), dict(record.get("run_keys", {}))
        )

    def fresh_bucket(self, monkeypatch: pytest.MonkeyPatch) -> buckets.S3Bucket:
        """A fresh bucket on this process's moto server, which this process's environment
        reaches from now on (``buckets.reached_s3_bucket``)."""
        return buckets.reached_s3_bucket(self._endpoint, monkeypatch)


@pytest.fixture(scope="module")
def seeds(tmp_path_factory: pytest.TempPathFactory, moto_services: dict[str, str]) -> _Seeds:
    return _Seeds(
        helpers.shared_directory(tmp_path_factory, "status-run-cache-walk-seeds"),
        moto_services["s3"],
    )


def _seed_run(  # noqa: PLR0913 - what a seed's clone holds and runs
    seeds: _Seeds,
    root: pathlib.Path,
    bucket: str,
    *,
    pipeline: str | None,
    files: Mapping[str, str],
    argv: tuple[str, ...],
    configure: Callable[[pathlib.Path, str], None] | None = None,
) -> dict[str, Any]:
    """A clone at ``root``, laid out as ``_clone`` lays one out, of ``pipeline`` (the chain
    where None) with ``files``, whose remote is the empty bucket ``bucket``; its config then
    written by ``configure`` where given, as the tests that start from it write it; then run
    with `pivot <argv>`. Recorded: the run key of each stage a `--jsonl` run reports, and the
    bucket after the run."""
    seeds.fill(bucket, {})
    for name in (".pivot", ".git"):
        (root / name).mkdir()
    url = _seed_url(bucket)
    _write_project(root, {_REMOTE: url}, seeds.chain if pipeline is None else pipeline, files)
    if configure is not None:
        configure(root, url)
    ran = _invoked_in(root, *argv)
    run_keys = helpers.run_keys(ran.stdout) if "--jsonl" in argv else {}
    return {"run_keys": run_keys, "objects": seeds.objects(bucket)}


def _second_changed(chain: str) -> str:
    """The chain ``chain`` with p/second's code changed."""
    changed = chain.replace('return first + "!"', 'return first + "?"')
    assert changed != chain
    return changed


def _seed_chain_changed(seeds: _Seeds, root: pathlib.Path, bucket: str) -> dict[str, Any]:
    """A clone of the chain with p/second's code changed (``_second_changed``), whose remote
    holds what the chain seed's push left there, run with `pivot repro --remote-run-cache
    --jsonl`: the run a clone B of that chain makes."""
    seeds.fill(bucket, seeds.record("chain")["objects"])
    for name in (".pivot", ".git"):
        (root / name).mkdir()
    _write_project(root, {_REMOTE: _seed_url(bucket)}, _second_changed(seeds.chain), _IN_FILES)
    ran = _invoked_in(root, "repro", "--remote-run-cache", "--jsonl")
    return {"run_keys": helpers.run_keys(ran.stdout), "objects": seeds.objects(bucket)}


def _seed_tree_three(seeds: _Seeds, root: pathlib.Path, bucket: str) -> dict[str, Any]:
    """The tree seed's clone, given one worker (``_helper_config``), run over a, b and c, and
    then its input back to a and b: p/cut@c is left from that run, and p/plan's lock no longer
    matches. Its remote is the tree seed's, holding what that seed's push left there."""
    seeds.copy("tree", root)
    _helper_config(root, _seed_url(bucket))
    plan = root / "data" / "raw" / "plan.yaml"
    plan.write_text(shared._THREE_MAPPED_FILES["data/raw/plan.yaml"])
    _invoked_in(root, "repro")
    assert (root / "data" / "p" / "cut@c.yaml").exists(), "the run over a, b and c made p/cut@c"
    plan.write_text(_TREE_FILES["data/raw/plan.yaml"])
    return {"objects": seeds.record("tree")["objects"]}


def _seed_linked(seeds: _Seeds, root: pathlib.Path, bucket: str) -> dict[str, Any]:
    """A clone of ``_LINKED_INPUT_BESIDE_PIPELINE`` where p/first, p/use and p/zlater ran and
    pushed and p/early and p/also never ran; tree's one file is then a link to p/first's object
    in the cache, which the cache lost with p/first's lock (``_helper_lose_first``), so only the
    remote can size that object; p/zlater's lock is gone too, so a walk reads its row."""
    files = {**_IN_FILES, "data/raw/tree/m.txt": _IN_FILES["data/raw/in.txt"]}
    record = _seed_run(
        seeds,
        root,
        bucket,
        pipeline=_LINKED_INPUT_BESIDE_PIPELINE,
        files=files,
        argv=("repro", "--push", "p/use", "p/zlater"),
    )
    (first_object,) = shared._output_hashes(root, "p/first")
    member = root / "data" / "raw" / "tree" / "m.txt"
    member.unlink()
    objects = pathlib.Path(os.path.realpath(root / ".pivot" / "cache" / "files"))
    member.symlink_to(cache.get_cache_path(objects, first_object))
    shared._stage_lock_path(root, "p/zlater").unlink()
    _helper_lose_first(root)
    return record


def _seed_builds() -> dict[str, Callable[[_Seeds, pathlib.Path, str], dict[str, Any]]]:
    """The build of each seed, by name: each makes the clone at the root it is given, whose
    remote is the bucket it is given, and returns what it records."""
    push = ("repro", "--push")
    return {
        # Clone A of the chain: it ran with `pivot repro --push`
        "chain": functools.partial(
            _seed_run, pipeline=None, files=_IN_FILES, argv=(*push, "--jsonl")
        ),
        # A clone of the chain that ran with `pivot repro` and pushed nothing
        "chain-ran": functools.partial(
            _seed_run, pipeline=None, files=_IN_FILES, argv=("repro", "--jsonl")
        ),
        "chain-changed": _seed_chain_changed,
        "tree": functools.partial(_seed_run, pipeline=_TREE_PIPELINE, files=_TREE_FILES, argv=push),
        "tree-three": _seed_tree_three,
        "two-trees": functools.partial(
            _seed_run, pipeline=_TWO_TREES_PIPELINE, files=_TREE_FILES, argv=push
        ),
        "pair": functools.partial(_seed_run, pipeline=_PAIR_PIPELINE, files=_IN_FILES, argv=push),
        "wide": functools.partial(
            _seed_run,
            pipeline=_WIDE_DIRECTORY_AND_FILE_PIPELINE,
            files=_IN_FILES,
            argv=push,
            configure=_helper_config,
        ),
        "twin-dirs": functools.partial(
            _seed_run,
            pipeline=_TWIN_DIRECTORIES_PIPELINE,
            files=_TREE_FILES,
            argv=(*push, "--jsonl"),
            configure=_helper_config,
        ),
        "file-in-dir": functools.partial(
            _seed_run,
            pipeline=_FILE_IN_DIRECTORY_PIPELINE,
            files=_IN_FILES,
            argv=push,
            configure=_helper_symlink_checkout,
        ),
        "dir": functools.partial(
            _seed_run,
            pipeline=_DIRECTORY_PIPELINE,
            files=_TREE_FILES,
            argv=push,
            configure=_helper_symlink_checkout,
        ),
        "linked": _seed_linked,
    }


# =============================================================================
# The lock and the local row decide first (C1, C2, C3, C22)
# =============================================================================


def test_walk_a_matching_lock_is_cached_locally(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C1: in clone A, whose locks match, each stage is ``cached`` with ``source: local`` and
    the reason `pivot status` gives without the option; the remote receives no call."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    with _inside(clone_a.root):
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
def test_walk_a_local_row_is_cached_locally(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    arrange: Callable[[click.testing.CliRunner, pathlib.Path], None],
) -> None:
    """C2: no lock matches (each is stale, or there is none), and the local run cache holds a
    row at each stage's current key whose objects the cache holds: each stage is ``cached`` with
    ``source: local`` and the reason ``local run cache``, from the local row it reads; the
    remote, which holds each row too, receives no call."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    expected_keys = clone_a.run_keys
    with _inside(clone_a.root) as root:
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C3: clone A lost its locks, its outputs and its cache; its local rows stay. p/first has a
    local row whose object the cache lacks: it is stale with its own reason, and the remote,
    which holds its row and object, is not read, as the run reads it not (A24)."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    run_key = clone_a.run_keys["p/first"]
    with _inside(clone_a.root) as root:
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C22: clone A's locks match, and its outputs and cache are gone; the remote holds each
    stage's row at that lock's key. As without the option: p/first is stale, ``Outputs missing
    from cache``, with the recovery ``pull_outputs``; the remote is not read (A26)."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    with _inside(clone_a.root) as root:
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
        "run_key": clone_a.run_keys["p/first"],
        "recovery": types.Recovery.PULL_OUTPUTS.value,
    }
    assert calls == []


def test_walk_a_matching_lock_with_no_local_row_whose_outputs_are_gone_reads_no_remote_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C22 (without a local row, as in a fresh clone that checked out committed locks before
    `pivot pull`): locks match, outputs, cache and local state are absent, and the remote holds
    each stage's row at that lock's key. The walk must not read the remote row (A26): p/first is
    stale with ``Outputs missing from cache`` and recovery ``pull_outputs``."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    with _inside(clone_a.root) as root:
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
        "run_key": clone_a.run_keys["p/first"],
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C4: clone B has no lock, local row or cache, and the remote holds each stage's row and
    objects. The walk calls each stage ``cached`` from the remote, with the lock a restore would
    write: clone A's, its output hashes among it; it reads each row at clone A's key, asks the
    remote whether each object is there, and downloads nothing into the cache."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    with _clone(runner, tmp_path, url, seeds.chain) as root:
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
    assert walked.restored_locks == {
        stage: shared._lock_data(clone_a.root, stage) for stage in _CHAIN
    }
    assert walked.listings == {}
    assert restores._rows_read(calls) == [(stage, pushed[stage]) for stage in _CHAIN]
    assert restores._downloaded(calls) == []
    assert shared._cache_objects(root) == set()


def test_walk_no_row_is_stale(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C5: clone A ran the chain and pushed nothing (the seed ``chain-ran``). In clone B p/first
    is stale with its own reason, and the stages below it for their upstream; only p/first's row
    is read, at its key, and no warning is logged."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain-ran")
    url = clone_a.bucket.remote.url
    run_key = clone_a.run_keys["p/first"]
    with _clone(runner, tmp_path, url, seeds.chain):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")

    assert json.loads(result.stdout)["stages"] == _chain_stale_below("No previous run", run_key)
    assert restores._rows_read(calls) == [("p/first", run_key)]
    assert "remote run cache" not in result.stderr


def _not_json(bucket: buckets.S3Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=b"not json")
    return ("cannot be read", re.escape(shared._json_error(b"not json")))


def _newer_pivot(bucket: buckets.S3Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    body = restores._json({**entry, "signature": "0123456789abcdef"})
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    return (r"\bsignature\b",)


def _other_outputs(bucket: buckets.S3Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
    (output,) = entry["output_hashes"]
    body = restores._json({**entry, "output_hashes": [{**output, "path": "p/other"}]})
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    return (re.escape("p/other"), re.escape("p/first"))


def _object_lost(bucket: buckets.S3Bucket, row: str, entry: dict[str, Any]) -> tuple[str, ...]:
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    spoil: Callable[[buckets.S3Bucket, str, dict[str, Any]], tuple[str, ...]],
) -> None:
    """C6: the remote's row of p/first is not JSON, holds a field this pivot does not read,
    names other outputs, or names an object the remote lost (A8-A12). In clone B p/first is
    stale: its own reason, then ``; remote run cache: `` and the cause; one warning on stderr
    names the row and that cause; the stages below are stale for their upstream."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    bucket = clone_a.bucket
    url = bucket.remote.url
    run_key = _pushed_keys(bucket)["p/first"]
    row = _row_key("p/first", run_key)
    named = spoil(bucket, row, json.loads(shared._local_row(clone_a.root, "p/first")))
    with _clone(runner, tmp_path, url, seeds.chain):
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C6, text mode: the remote's row of p/first names an output path with a lone surrogate,
    which JSON's ``\\ud800`` escape can hold. `pivot status --remote-run-cache` prints p/first
    as stale with the miss, the path escaped, and exits 0: the miss's text encodes."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    bucket = clone_a.bucket
    url = bucket.remote.url
    row = _row_key("p/first", _pushed_keys(bucket)["p/first"])
    entry = json.loads(shared._local_row(clone_a.root, "p/first"))
    (output,) = entry["output_hashes"]
    body = restores._json({**entry, "output_hashes": [{**output, "path": "q/\ud800"}]})
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    with _clone(runner, tmp_path, url, seeds.chain):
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
    bucket: buckets.S3Bucket,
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
    then the whole pipeline for its orphan reports, which reads the remote's rows of the stages
    the first walk never reached through that walk's reads of the remote. The remote refuses every
    connection: p/left's row is the one row read, and one warning names the remote; the second
    walk takes on the first's unreachable finding, so it reads no row of p/right and warns about
    nothing."""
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
    """C7 with a mapped stage: `pivot status` walks the run of every stage once, the mapped
    stage's producer before p/shout. The producer's row read finds the remote unreachable; one
    warning names the remote, and the walk reads no other row: p/shout, beside the producer, is
    stale with its own reason alone, and the key `pivot repro` then reports."""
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
    seeds: _Seeds,
) -> None:
    """C8: the remote answers 403 to the row read. p/first is stale, its reason and the one
    warning naming what the remote refused (S3's ``AccessDenied``), with the key `pivot repro`
    reports in a fresh clone of the chain (the seed ``chain-ran``)."""
    run_keys = seeds.run_keys("chain-ran")
    url = "s3://row-bucket/test-prefix"
    for name, value in restores._AWS_KEYS.items():
        monkeypatch.setenv(name, value)
    restores._s3_reads_raise(mocker, monkeypatch, rows._s3_error("AccessDenied", 403, "GetObject"))
    with _clone(runner, tmp_path, url, seeds.chain):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")
        ((stage, run_key),) = restores._rows_read(calls)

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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C9: clone B's input differs, so the remote holds no row at p/first's key, and its
    workspace holds the output clone A's p/first wrote, which hashes to the key of clone A's
    p/second row. p/first is stale; p/second and p/third are stale for their upstream, with no
    key computed and no row read: only p/first's row is read, at its own key, the key `pivot
    repro` then reports."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    files = {"data/raw/in.txt": "bye\n"}
    with _clone(runner, tmp_path, url, seeds.chain, files) as root:
        (root / "data" / "p").mkdir(parents=True)
        (root / "data" / "p" / "first.txt").write_bytes(shared._outputs(clone_a.root)["p/first"])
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C10: in clone B each stage computes its key from the output hashes of the row above, the
    key clone A pushed its row at, and is a remote hit."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    with _clone(runner, tmp_path, url, seeds.chain):
        calls = _record(mocker, url)
        walked = _walk_rows(runner)

    assert walked == [_hit(stage, pushed[stage]) for stage in _CHAIN]
    assert restores._rows_read(calls) == [(stage, pushed[stage]) for stage in _CHAIN]


def test_walk_a_changed_middle_stage_stales_it_and_below(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C11: clone B changed p/second's code. p/first is a remote hit; p/second has no row at its
    new key and is stale, with the key `pivot repro --remote-run-cache` then reports (the seed
    ``chain-changed``, that run in a clone B alike); p/third is stale for its upstream and reads
    no row."""
    ran = seeds.run_keys("chain-changed")
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    with _clone(runner, tmp_path, url, _second_changed(seeds.chain)):
        calls = _record(mocker, url)
        walked = _walk_rows(runner)
        read = restores._rows_read(calls)

    assert walked == [
        _hit("p/first", pushed["p/first"]),
        _stale("p/second", "No previous run", ran["p/second"]),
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    suffix: bytes,
    will_run: bool,
    plan_reason: str,
    pick_reason: str,
    read_stages: tuple[str, ...],
    listing_count: int,
) -> None:
    """A missing listing is read from the remote into memory and verified there, whether intact
    or corrupt: nothing of it reaches the cache or the disk.

    Only an intact listing supplies p/pick's dependency hash and permits its row lookup.
    """
    clone_a = seeds.pushed(monkeypatch, tmp_path, "tree")
    bucket = clone_a.bucket
    url = bucket.remote.url
    pushed = _pushed_keys(bucket)
    (record,) = shared._lock_data(clone_a.root, "p/plan")["output_hashes"].values()
    assert types.is_dir_hash(record)
    members = listing.read(
        None,
        record,
        clone_a.root / ".pivot" / "cache" / "files",
        view=workspace.DISK,
        published=None,
    )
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
    assert "download_batch" not in restores._methods(calls), "the walk downloads no object"


def test_pull_walks_the_run_cache_tiers_once(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """Clone A ran the chain with `pivot repro --push`. In clone B, with no lock, `pivot pull
    --remote-run-cache` walks the run-cache tiers once (``status.walk_run_cache``): the walk that
    decided every stage gives their explanations too, with no second walk. It reads each stage's
    row once and fetches each."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    walk = mocker.spy(status, "walk_run_cache")
    with _clone(runner, tmp_path, url, seeds.chain):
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


def _rows_as_pushed(bucket: buckets.S3Bucket, pushed: Mapping[str, str]) -> None:
    """Leave the remote's rows as clone A pushed them."""


def _other_row_not_json(bucket: buckets.S3Bucket, pushed: Mapping[str, str]) -> None:
    """Make the remote's row of p/other, at the key clone A pushed it at (``pushed``), not
    JSON."""
    bucket.client.put_object(
        Bucket=bucket.name, Key=_row_key("p/other", pushed["p/other"]), Body=b"not json"
    )


def test_pull_dry_run_names_the_walked_row_when_its_downloaded_listing_metadata_mismatches(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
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
def test_pull_that_fetches_a_listing_to_expand_reads_each_producer_row_once(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    spoil: Callable[[buckets.S3Bucket, Mapping[str, str]], None],
    misses: int,
) -> None:
    """L11: clone A ran ``_TWO_TREES_PIPELINE`` with `pivot repro --push`; the remote's row of
    p/other is as pushed, or not JSON. Clone B holds p/plan's lock alone (``_plan_lock_alone``)
    and no lock of p/other. `pivot pull --remote-run-cache p/cut` walks the producers to expand
    p/cut, fetches p/plan's listing, which that expansion lacks, and expands p/cut over it from
    what that walk decided: it reads p/other's row once, and no row twice, and names a miss of
    that row once on stderr."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "two-trees")
    bucket = clone_a.bucket
    url = bucket.remote.url
    (record,) = shared._lock_data(clone_a.root, "p/plan")["output_hashes"].values()
    pushed = _pushed_keys(bucket)
    other = ("p/other", pushed["p/other"])
    spoil(bucket, pushed)
    with _clone(runner, tmp_path, url, _TWO_TREES_PIPELINE, _TREE_FILES) as root:
        _plan_lock_alone(clone_a.root, root)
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
    seeds: _Seeds,
) -> None:
    """L11, an unreachable remote: as above, and then the remote refuses every connection. `pivot
    pull --remote-run-cache p/cut` reads p/other's row once, which finds the remote unreachable,
    and names the remote once on stderr; it cannot fetch p/plan's listing either, so p/cut
    cannot expand, and it exits 1."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "two-trees")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    with _clone(runner, tmp_path, url, _TWO_TREES_PIPELINE, _TREE_FILES) as root:
        _plan_lock_alone(clone_a.root, root)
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """L11, a stage the expansion decides again: clone A ran the tree project with `pivot repro
    --push`. Clone B holds p/plan's lock alone (``_plan_lock_alone``) and the cache objects of
    p/plan's files, not its listing. The first walk of `pivot pull --remote-run-cache p/cut`
    finds p/plan's outputs unavailable, as no listing names its files, and calls it stale, its
    outputs left to the pull. Once the pull fetched that listing, the expansion's second walk
    decides p/plan again (``WalkResult.settled`` keeps no stale stage), cached now that the cache
    holds its listing and its files, so each instance of p/cut is keyed below it: the pull reads
    each instance's row once and fetches it."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "tree")
    url = clone_a.bucket.remote.url
    pushed = _pushed_keys(clone_a.bucket)
    (record,) = shared._lock_data(clone_a.root, "p/plan")["output_hashes"].values()
    assert types.is_dir_hash(record)
    files_a = clone_a.root / ".pivot" / "cache" / "files"
    members = listing.read(None, record, files_a, view=workspace.DISK, published=None)
    instances = ["p/cut@a", "p/cut@b"]
    with _clone(runner, tmp_path, url, _TREE_PIPELINE, _TREE_FILES) as root:
        _plan_lock_alone(clone_a.root, root)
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


# A clone a test reads, from the runner, the test's temporary directory, its monkeypatch and the
# seeds: the working directory while it is open, and its remote's URL
type _CloneOf = Callable[
    [click.testing.CliRunner, pathlib.Path, pytest.MonkeyPatch, _Seeds],
    contextlib.AbstractContextManager[tuple[pathlib.Path, str]],
]


@contextlib.contextmanager
def _helper_chain_clone_a(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> Iterator[tuple[pathlib.Path, str]]:
    """Clone A of the chain, its input a plain file, which ran with `pivot repro --push`: a copy
    of the chain seed's clone."""
    del runner
    clone_a = seeds.pushed(monkeypatch, tmp_path, "chain")
    with _inside(clone_a.root) as root:
        yield root, clone_a.bucket.remote.url


@contextlib.contextmanager
def _helper_tracked_chain_clone_a(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> Iterator[tuple[pathlib.Path, str]]:
    """Clone A of the chain, its input tracked, which then ran with `pivot repro --push` to a
    fresh bucket."""
    url = seeds.fresh_bucket(monkeypatch).remote.url
    with _clone(runner, tmp_path, url) as root:
        _invoke(runner, "track", "data/raw/in.txt")
        _invoke(runner, "repro", "--push")
        yield root, url


@contextlib.contextmanager
def _helper_chain_clone_b(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> Iterator[tuple[pathlib.Path, str]]:
    """Clone B of the chain, beside the chain seed's clone A, which ran with `pivot repro
    --push`."""
    url = seeds.pushed(monkeypatch, tmp_path, "chain").bucket.remote.url
    with _clone(runner, tmp_path, url, seeds.chain) as root:
        yield root, url


@contextlib.contextmanager
def _helper_clone_b_of(
    pipeline: str,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> Iterator[tuple[pathlib.Path, str]]:
    """Clone B of ``pipeline``, beside its clone A, which ran with `pivot repro --push` to a
    fresh bucket."""
    url = seeds.fresh_bucket(monkeypatch).remote.url
    _pushed_clone(runner, tmp_path, url, pipeline)
    with _clone(runner, tmp_path, url, pipeline) as root:
        yield root, url


@pytest.mark.parametrize(
    "pushed",
    [
        pytest.param(_helper_chain_clone_a, id="plain"),
        pytest.param(_helper_tracked_chain_clone_a, id="tracked"),
    ],
)
def test_walk_a_missing_input_is_stale_as_today(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    pushed: _CloneOf,
) -> None:
    """C13: clone A ran the chain on its input, a plain or a tracked file, and pushed; the input
    is then missing. The walk gives what `pivot status` gives without the option: p/first
    stale, ``Missing deps``; it reads no row."""
    with pushed(runner, tmp_path, monkeypatch, seeds) as (root, url):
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
    locked = stage_lock.read(foresee=None)
    assert locked is not None
    locked["code_manifest"] = {
        **locked["code_manifest"],
        f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}company.local": "",
    }
    stage_lock.write(locked, outs=all_stages["p/first"]["outs"])


@pytest.mark.parametrize(
    ("clone", "cause"),
    [
        pytest.param(functools.partial(_helper_clone_b_of, _METRIC_PIPELINE), None, id="metric"),
        pytest.param(
            functools.partial(_helper_clone_b_of, _INCREMENTAL_PIPELINE), None, id="incremental"
        ),
        pytest.param(_helper_chain_clone_b, "unsafe", id="unsafe"),
        pytest.param(_helper_chain_clone_a, "rerun-mark", id="rerun-mark"),
    ],
)
def test_walk_a_stage_the_run_cache_never_restores_is_decided_as_today(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    clone: _CloneOf,
    cause: str | None,
) -> None:
    """C14: a stage with a metric output, an incremental output, an unsafe fingerprint, or a lock
    with a rerun mark (in the clone that ran it, whose local row sits at its key): the walk
    explains every stage as `pivot status` does without the option, and reads no row, local or
    remote."""
    with clone(runner, tmp_path, monkeypatch, seeds) as (root, url):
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C18: `pivot repro --dry-run --force` and `--explain --force` under the option, in clone B
    with every row on the remote, print what they print without it: every stage forced, p/first
    with the key `pivot repro --force` then reports; no row is read."""
    url = seeds.pushed(monkeypatch, tmp_path, "chain").bucket.remote.url
    with _clone(runner, tmp_path, url, seeds.chain):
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C15: in clone B the remote's row resolves p/plan; p/cut, mapped over its directory,
    expands from the lock that row restores and the listing read from the remote (its one
    download, into a temporary directory), and each instance computes its key from p/plan's
    row: every stage, the instances included, is a remote hit, each row read once, at the key
    clone A pushed it under."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "tree")
    url = clone_a.bucket.remote.url
    with _inside(clone_a.root):
        names = [row["name"] for row in _status_rows(runner)]
    (record,) = shared._lock_data(clone_a.root, "p/plan")["output_hashes"].values()
    pushed = _pushed_keys(clone_a.bucket)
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C23: clone B ran the tree on other values, so the listing file of p/plan's older lock is on
    disk, and then took clone A's values. The remote's row resolves p/plan; the walk takes the
    listing it read from the remote over that file, whose bytes do not hash to the record of the
    lock the restore writes. p/pick keys on its file of p/plan's directory as the restore writes
    it, not as it stands on disk, and p/cut expands over the remote's listing: every stage, each
    instance included, is a remote hit."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "tree")
    url = clone_a.bucket.remote.url
    with _inside(clone_a.root):
        names = [row["name"] for row in _status_rows(runner)]
    ((identity, record),) = shared._lock_data(clone_a.root, "p/plan")["output_hashes"].items()
    pushed = _pushed_keys(clone_a.bucket)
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
    bucket: buckets.S3Bucket,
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
    members = listing.read(
        None, record, pushed / ".pivot" / "cache" / "files", view=workspace.DISK, published=None
    )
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


def test_walk_expands_over_a_listing_another_producers_row_brought_as_the_run_does(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
) -> None:
    """p/plan_a and p/plan_b write the same directory, one listing object X. p/plan_b ran here,
    then its committed listing went stale and the cache lost X; p/plan_a has only its remote
    row. With one worker the run restores p/plan_a first, which downloads X, and then expands
    p/cut_b over p/plan_b's directory from that cache copy past the stale file. The walk under
    `--remote-run-cache` reads X as that download leaves it and expands p/cut_b alike; without
    the remote no read brings X, so plain `pivot status` leaves p/cut_b unexpanded."""
    url = bucket.remote.url
    pushed = _pushed_clone(runner, tmp_path, url, _TWIN_PRODUCERS_PIPELINE, _TREE_FILES)
    (record_a,) = shared._lock_data(pushed, "p/plan_a")["output_hashes"].values()
    pushed_keys = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url, _TWIN_PRODUCERS_PIPELINE, _TREE_FILES) as root:
        _helper_config(root, url)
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
        ran = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl"])
        completed = helpers.completed_stages(ran.stdout)

    assert walked["p/plan_a"] == _hit("p/plan_a", pushed_keys["p/plan_a"])
    assert walked["p/plan_b"]["status"] == "cached"
    assert walked["p/plan_b"]["source"] == "local"
    cut_b = sorted(name for name in completed if name.startswith("p/cut_b@"))
    assert cut_b == ["p/cut_b@a", "p/cut_b@b"], completed
    assert {name: walked[name]["outcome"] for name in cut_b} == {
        name: completed[name]["outcome"] for name in cut_b
    }
    assert plain["p/cut_b"]["status"] == "not_expanded"


def test_optionless_pull_dry_run_refuses_stale_listing_when_same_hash_is_fetched(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C16: the remote lost p/plan's directory listing. In clone B p/plan is stale, its reason
    naming the listing; p/cut stays not expanded, waiting for p/plan with that reason."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, "tree")
    bucket = clone_a.bucket
    url = bucket.remote.url
    pushed = _pushed_keys(bucket)
    (record,) = shared._lock_data(clone_a.root, "p/plan")["output_hashes"].values()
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C17: `pivot repro --all --keep-going --dry-run --remote-run-cache` (leave-out mode) gives
    the walk's results, as `repro --dry-run --remote-run-cache` does: in clone B, whose p/second
    changed, p/first would skip from the remote's row, and the others would run, each decided
    stage with the key `pivot repro --remote-run-cache` then reports (the seed
    ``chain-changed``, that run in a clone B alike)."""
    ran = seeds.run_keys("chain-changed")
    url = seeds.pushed(monkeypatch, tmp_path, "chain").bucket.remote.url
    with _clone(runner, tmp_path, url, _second_changed(seeds.chain)):
        plain = _invoke(runner, "repro", "--dry-run", "--json", "--remote-run-cache")
        left_out = _invoke(
            runner, "repro", "--all", "--keep-going", "--dry-run", "--json", "--remote-run-cache"
        )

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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C19 (also Table H): without the option, in clone B, `pivot status` (text, --json,
    --explain, --explain --json), `repro --explain` and `repro --dry-run` (text, --json) print
    the same bytes and exit the same with every row on the remote as with none; no JSON holds
    ``source``, and the remote receives no call."""
    bucket = seeds.pushed(monkeypatch, tmp_path, "chain").bucket
    url = bucket.remote.url
    assert shared._bucket_keys(bucket, f"{shared._PREFIX}ac/") != []
    with _clone(runner, tmp_path, url, seeds.chain):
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
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """C21: in clone B every stage is a remote hit: `pivot -q status --remote-run-cache` exits 0,
    as quiet status does when nothing is stale, where `pivot -q status` exits 1; and the
    suggestions hold no `pivot repro` line, where they hold one without the option."""
    url = seeds.pushed(monkeypatch, tmp_path, "chain").bucket.remote.url
    with _clone(runner, tmp_path, url, seeds.chain):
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
def test_every_explanation_surface_names_a_remote_hit(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    argv: tuple[str, ...],
    check: Callable[[click.testing.Result, Mapping[str, str]], None],
) -> None:
    """The renderings inventory: in clone B, where the remote's rows resolve the whole chain
    (C4), each surface of a walk result names each stage as a remote hit, in the words of the
    plan's "Renderings of a walk result" list, each with the key clone A pushed its row at."""
    bucket = seeds.pushed(monkeypatch, tmp_path, "chain").bucket
    with _clone(runner, tmp_path, bucket.remote.url, seeds.chain):
        result = _invoke(runner, *argv, "--remote-run-cache")

    check(result, _pushed_keys(bucket))


# =============================================================================
# What the run's downloads publish, foreseen against the run
# =============================================================================

# p/second reads p/first's output by the hash pin.txt holds
_READ_BY_HASH_PIPELINE = """\
import pivot
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def second(first: str, pin: str) -> str:
    return first + pivot.read_by_hash(pin.strip()).read_text()


with Pipeline("p") as pipeline:
    second(first(pipeline.input("in.txt", t=str)), pipeline.input("pin.txt", t=str))
"""
# p/second's output holds p/first's bytes, so both outputs are one object
_SAME_OBJECT_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def second(first: str) -> str:
    return first


with Pipeline("p") as pipeline:
    second(first(pipeline.input("in.txt", t=str)))
"""
# One stage whose output is a directory
_DIRECTORY_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


with Pipeline("p") as pipeline:
    plan(pipeline.input("plan.yaml", t=dict[str, int]))
"""
# A prediction's word for each stage beside the run's
_RUN_STATUS = {"cached": "cached", "stale": "ran"}


def _helper_predicted_and_ran(
    runner: click.testing.CliRunner,
) -> tuple[dict[str, tuple[str, object]], dict[str, tuple[object, object]]]:
    """What `pivot status --remote-run-cache` says of each stage, in the run's words
    (``_RUN_STATUS``), with its reason; then what `pivot repro --remote-run-cache` does to it,
    with its reason."""
    predicted = {
        row["name"]: (_RUN_STATUS[row["status"]], row["reason"]) for row in _walk_rows(runner)
    }
    completed = helpers.completed_stages(
        _invoke(runner, "repro", "--remote-run-cache", "--jsonl").stdout
    )
    ran = {stage: (event["status"], event["reason"]) for stage, event in completed.items()}
    return predicted, ran


def _helper_lose_first(root: pathlib.Path) -> None:
    """Remove p/first's lock and output, every cache object and the local rows: the run reads
    p/first's row from the remote, whose download brings p/first's object back into the cache."""
    shared._stage_lock_path(root, "p/first").unlink()
    (root / "data" / "p" / "first.txt").unlink()
    shutil.rmtree(root / ".pivot" / "cache" / "files")
    shutil.rmtree(root / ".pivot" / "state.lmdb")


def test_a_later_stage_reads_by_hash_the_object_an_earlier_row_download_brings(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
) -> None:
    """p/second's lock matches, and records that its run read p/first's object by hash; the
    cache has lost that object and p/first has no lock. The run reads p/first's row from the
    remote, whose download brings the object back before p/second is decided, so p/second skips:
    a prediction says so too, rather than naming the object unavailable."""
    url = bucket.remote.url
    pin = {"data/raw/pin.txt": ""}
    with _clone(runner, tmp_path, url, _READ_BY_HASH_PIPELINE, {**_IN_FILES, **pin}) as root:
        _invoke(runner, "repro", "p/first")
        (first_object,) = shared._output_hashes(root, "p/first")
        (root / "data" / "raw" / "pin.txt").write_text(first_object + "\n")
        _invoke(runner, "repro")
        _invoke(runner, "push", "--remote-run-cache")
        second_lock = shared._lock_data(root, "p/second")
        assert "reads" in second_lock
        assert second_lock["reads"] == [first_object]
        _helper_lose_first(root)
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran == {"p/first": ("cached", _REMOTE_REASON), "p/second": ("cached", "unchanged")}
    assert predicted == ran


def test_a_later_stage_restores_from_its_lock_the_object_an_earlier_row_download_brings(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
) -> None:
    """p/second's lock matches, its output is gone and the cache has lost its object, which is
    p/first's too; p/first has no lock. The run reads p/first's row from the remote, whose
    download brings the object back, so the run restores p/second from its lock: a prediction
    says so too, rather than naming p/second's output missing from the cache."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _SAME_OBJECT_PIPELINE) as root:
        _invoke(runner, "repro", "--push")
        assert shared._output_hashes(root, "p/first") == shared._output_hashes(root, "p/second")
        (root / "data" / "p" / "second.txt").unlink()
        _helper_lose_first(root)
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran == {
        "p/first": ("cached", _REMOTE_REASON),
        "p/second": ("cached", "restore outputs from cache"),
    }
    assert predicted == ran


def _helper_symlink_checkout(root: pathlib.Path, url: str) -> None:
    """Give the clone at ``root`` the symlink checkout mode alone, beside its remote ``url``."""
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "remotes": {_REMOTE: url},
                "remote": {"retries": 0},
                "cache": {"checkout_mode": ["symlink"]},
            }
        )
    )


def _helper_restored_file_by_file(root: pathlib.Path, members: listing.DirListing) -> None:
    """Make p/plan's output what a file-by-file symlink checkout of ``members`` leaves: a
    directory whose each file is a link to its object in the cache."""
    output = root / "data" / "p" / "plan"
    if output.is_symlink():
        output.unlink()
    else:
        shutil.rmtree(output)
    output.mkdir()
    objects = pathlib.Path(os.path.realpath(root / ".pivot" / "cache" / "files"))
    for entry in members["files"]:
        (output / entry["relpath"]).symlink_to(cache.get_cache_path(objects, entry["hash"]))


@pytest.mark.parametrize("listing_kept", [False, True], ids=["listing-lost", "listing-kept"])
def test_a_prediction_hashes_a_directory_output_as_the_run_finds_it_after_its_download(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    listing_kept: bool,
) -> None:
    """Under a symlink checkout, p/plan's output was restored file by file, each file a link to
    its object; the cache has since lost those objects (its listing too, or not), an empty
    directory was added by hand, and p/plan has no lock and no local row. The run reads the
    remote's row, whose download brings the objects back: its check of the output then finds the
    row's files plus a directory the row's listing does not record, so it runs the stage. A
    prediction hashes the output as that download leaves it, each link counting as its object's
    file, and says the stage runs too."""
    with _inside(seeds.pushed(monkeypatch, tmp_path, "dir").root) as root:
        (record,) = shared._lock_data(root, "p/plan")["output_hashes"].values()
        assert types.is_dir_hash(record)
        files = root / ".pivot" / "cache" / "files"
        listing_object = cache.get_cache_path(files, record["hash"])
        listing_bytes = listing_object.read_bytes()
        _helper_restored_file_by_file(
            root, listing.read(None, record, files, view=workspace.DISK, published=None)
        )
        (root / "data" / "p" / "plan" / "added").mkdir()
        shutil.rmtree(files)
        if listing_kept:
            listing_object.parent.mkdir(parents=True)
            listing_object.write_bytes(listing_bytes)
        shared._stage_lock_path(root, "p/plan").unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran == {"p/plan": ("ran", "No previous run")}
    assert predicted == ran


# p/plan's one file holds p/first's bytes, so p/first's row names that file's object as its
# own output, with no listing to record its size
_FILE_IN_DIRECTORY_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def first(text: str) -> str:
    return text


@stage
def plan(first: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": first}


with Pipeline("p") as pipeline:
    plan(first(pipeline.input("in.txt", t=str)))
"""


def test_a_prediction_sizes_a_published_file_object_from_the_listing_its_check_reads(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """Under a symlink checkout, p/plan's output was restored file by file, its one file a link
    to an object the cache has since lost; that object is p/first's output too, and p/first has
    no lock. The run reads p/first's row from the remote, whose download brings the object back,
    so p/plan's matching lock finds its output whole and skips it. The row records no size for a
    file output; a prediction takes the size from p/plan's listing, which its check reads, hashes
    the link as that object's file, and skips p/plan too."""
    with _inside(seeds.pushed(monkeypatch, tmp_path, "file-in-dir").root) as root:
        (record,) = shared._lock_data(root, "p/plan")["output_hashes"].values()
        assert types.is_dir_hash(record)
        files = root / ".pivot" / "cache" / "files"
        members = listing.read(None, record, files, view=workspace.DISK, published=None)
        assert [entry["hash"] for entry in members["files"]] == sorted(
            shared._output_hashes(root, "p/first")
        )
        _helper_restored_file_by_file(root, members)
        _helper_lose_first(root)
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran == {"p/first": ("cached", _REMOTE_REASON), "p/plan": ("cached", "unchanged")}
    assert predicted == ran


# p/left and p/right write the same directory, so one listing records both outputs
_TWIN_DIRECTORIES_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def left(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def right(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


with Pipeline("p") as pipeline:
    source = pipeline.input("plan.yaml", t=dict[str, int])
    left(source)
    right(source)
"""


def test_a_row_that_misses_on_its_listing_leaves_that_listing_for_a_later_stage(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """p/left and p/right write one directory, whose listing the cache has lost (its files stay);
    one worker settles one stage at a time, p/left first. p/left has no lock and no local row,
    and the remote's row records its directory with a wrong file count: the run's read of that
    row downloads the listing into the cache, then misses on the count, so p/left runs. p/right's
    lock matches, its output is gone and its committed listing too: its check reads the listing
    from the cache, where p/left's read left it, so the run restores p/right. A prediction counts
    the listing that read downloaded though its check failed, and restores p/right too."""
    seed = seeds.pushed(monkeypatch, tmp_path, "twin-dirs")
    bucket = seed.bucket
    run_key = seed.run_keys["p/left"]
    with _inside(seed.root) as root:
        ((identity, record),) = shared._lock_data(root, "p/right")["output_hashes"].items()
        assert types.is_dir_hash(record)
        assert list(shared._lock_data(root, "p/left")["output_hashes"].values()) == [record]
        row_key = _row_key("p/left", run_key)
        entry = json.loads(bucket.client.get_object(Bucket=bucket.name, Key=row_key)["Body"].read())
        (output,) = entry["output_hashes"]
        bucket.client.put_object(
            Bucket=bucket.name,
            Key=row_key,
            Body=restores._json(
                {**entry, "output_hashes": [{**output, "nfiles": record["nfiles"] + 1}]}
            ),
        )
        listing_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
        listing_object.chmod(0o644)
        listing_object.unlink()
        right_lock = lock.StageLock("p/right", lock.get_stages_dir(root / ".pivot"))
        right_lock.output_listing_path(identity).unlink()
        shared._stage_lock_path(root, "p/left").unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        for stage in ("left", "right"):
            shutil.rmtree(root / "data" / "p" / stage)
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran["p/right"] == ("cached", "restore outputs from cache")
    assert ran["p/left"][0] == "ran"
    assert predicted == ran


# p/use reads p/first's output and the directory tree, whose one file holds p/first's bytes
_LINKED_INPUT_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text


@stage
def use(first: str, tree: pathlib.Path) -> str:
    return first + "".join(sorted(path.name for path in tree.iterdir()))


with Pipeline("p") as pipeline:
    use(first(pipeline.input("in.txt", t=str)), pipeline.input("tree", t=pathlib.Path))
"""


def test_a_prediction_sizes_a_published_object_a_dependency_links_from_the_remote(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
) -> None:
    """The input directory tree's one file is a link to its object in the cache, as a symlink
    checkout leaves it, and that object is p/first's output too; the cache has lost it and
    p/first has no lock. The run reads p/first's row from the remote, whose download brings the
    object back, so p/use hashes tree with that file, its lock matches, and it skips. No listing
    records the object's size: a prediction reads it from the remote, hashes the link as the
    object's file, and skips p/use too."""
    url = bucket.remote.url
    files = {**_IN_FILES, "data/raw/tree/m.txt": _IN_FILES["data/raw/in.txt"]}
    with _clone(runner, tmp_path, url, _LINKED_INPUT_PIPELINE, files) as root:
        _invoke(runner, "repro", "--push")
        (first_object,) = shared._output_hashes(root, "p/first")
        member = root / "data" / "raw" / "tree" / "m.txt"
        member.unlink()
        objects = pathlib.Path(os.path.realpath(root / ".pivot" / "cache" / "files"))
        member.symlink_to(cache.get_cache_path(objects, first_object))
        assert _status_rows(runner)[1]["status"] == "cached", "the link is the object's file"
        _helper_lose_first(root)
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran == {"p/first": ("cached", _REMOTE_REASON), "p/use": ("cached", "unchanged")}
    assert predicted == ran


def _helper_config(root: pathlib.Path, url: str, **more: object) -> None:
    """Give the clone at ``root`` its remote ``url``, no retries, one worker and ``more``."""
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "remotes": {_REMOTE: url},
                "remote": {"retries": 0},
                "core": {"max_workers": 1},
                **more,
            }
        )
    )


# The predictions ``_helper_every_outcome`` reads, and the argv of each dry run among them
_PREDICTIONS = ("status", "dry_run", "leave_out", "api")
_DRY_RUNS = {
    "dry_run": ("repro", "--dry-run"),
    "leave_out": ("repro", "--all", "--keep-going", "--dry-run"),
}


def _helper_every_outcome(
    runner: click.testing.CliRunner,
    root: pathlib.Path,
    *run_options: str,
    surfaces: tuple[str, ...],
    fields: tuple[str, ...] = ("outcome", "run_key"),
) -> tuple[dict[str, dict[str, tuple[object, ...]]], dict[str, tuple[object, ...]]]:
    """The ``fields`` (outcome and run key unless given) each prediction of ``surfaces`` gives
    each stage under `--remote-run-cache`: `status --explain --json` (``status``), `repro
    --dry-run --json` (``dry_run``), the leave-out dry run (``leave_out``) and
    ``api.stage_decisions`` (``api``); then the run's, `repro --remote-run-cache` with
    ``run_options`` (a stage the run blocks behind a failure is never decided, and is left
    out)."""
    predicted = dict[str, dict[str, tuple[object, ...]]]()
    if "status" in surfaces:
        predicted["status"] = {
            row["name"]: tuple(row[field] for field in fields)
            for row in _status_rows(runner, "--explain", "--remote-run-cache")
            if row["status"] != "orphaned"
        }
    for surface, argv in _DRY_RUNS.items():
        if surface in surfaces:
            shown = _invoke(runner, *argv, "--json", "--remote-run-cache").stdout
            predicted[surface] = {
                name: tuple(row[field] for field in fields)
                for name, row in json.loads(shown)["stages"].items()
            }
    if "api" in surfaces:
        pipeline, _ = _loaded(root)
        predicted["api"] = {
            row["stage"]: tuple(dict(row)[field] for field in fields)
            for row in api.stage_decisions(pipeline, remote_run_cache=True)
        }
    ran = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl", *run_options])
    completed = helpers.completed_stages(ran.stdout)
    return predicted, {
        stage: tuple(event[field] for field in fields)
        for stage, event in completed.items()
        if event["status"] != "blocked"
    }


def _helper_assert_every_agrees(
    predicted: dict[str, dict[str, tuple[object, ...]]], ran: dict[str, tuple[object, ...]]
) -> None:
    for surface, shown in predicted.items():
        assert {stage: shown.get(stage) for stage in ran} == ran, surface


# The checks of a test of a target's status: of the targeted command, of the untargeted one, and
# of the run, each on its own (none compares with another's output)
_TARGET_CHECKS = ("targeted", "untargeted", "run")

# What each test that reads several predictions, or makes several checks of a target's status,
# can read, by test: the predictions of ``_helper_every_outcome``, and the rows of `status
# --remote-run-cache --json` (``status_json``), each compared with the test's own run, which
# always runs; or the checks of ``_TARGET_CHECKS``
_EVERY: dict[str, tuple[str, ...]] = {
    "test_a_missed_row_publishes_each_object_whose_own_transfer_lands": _PREDICTIONS,
    "test_a_missed_row_publishes_a_non_listing_object_at_a_listing_hash": _PREDICTIONS,
    "test_a_listed_object_whose_head_fails_leaves_the_rows_other_downloads_foreseen": _PREDICTIONS,
    "test_each_rows_check_is_answered_as_the_run_asks_it": _PREDICTIONS,
    "test_a_row_whose_objects_cannot_be_reached_ends_every_read_of_the_remote": _PREDICTIONS,
    "test_a_downloaded_listing_is_checked_against_the_record_that_reads_it": _PREDICTIONS,
    "test_listing_readers_take_the_listing_a_missed_row_downloaded": _PREDICTIONS,
    "test_index_entries_count_only_once_the_restore_that_records_them_succeeds": _PREDICTIONS,
    "test_a_damaged_object_an_earlier_row_names_leaves_a_later_row_readable": (
        *_PREDICTIONS,
        "status_json",
    ),
    "test_status_of_a_target_reports_the_expansion_a_producers_remote_row_allows": _TARGET_CHECKS,
    "test_status_of_targets_reports_the_removal_a_rows_own_downloads_allow": _TARGET_CHECKS,
    "test_status_of_a_target_decides_it_again_after_an_earlier_unordered_stages_row_download": (
        _TARGET_CHECKS
    ),
}

# The part each case of those tests reads in the normal test job, by its node name
_PARTS: dict[str, tuple[str, ...]] = {
    "test_a_missed_row_publishes_each_object_whose_own_transfer_lands": ("api",),
    "test_a_missed_row_publishes_a_non_listing_object_at_a_listing_hash": ("status",),
    "test_a_listed_object_whose_head_fails_leaves_the_rows_other_downloads_foreseen": ("api",),
    "test_each_rows_check_is_answered_as_the_run_asks_it[a-failed-check-names-another-rows-object]": (
        "api",
    ),
    "test_each_rows_check_is_answered_as_the_run_asks_it[a-listing-answered-another-rows-object]": (
        "api",
    ),
    "test_a_row_whose_objects_cannot_be_reached_ends_every_read_of_the_remote[checked-by-head]": (
        "leave_out",
    ),
    "test_a_row_whose_objects_cannot_be_reached_ends_every_read_of_the_remote[checked-by-listing]": (
        "api",
    ),
    "test_a_downloaded_listing_is_checked_against_the_record_that_reads_it": ("api",),
    "test_listing_readers_take_the_listing_a_missed_row_downloaded": ("api",),
    "test_index_entries_count_only_once_the_restore_that_records_them_succeeds": ("api",),
    "test_a_damaged_object_an_earlier_row_names_leaves_a_later_row_readable": (
        "status_json",
        "dry_run",
    ),
    "test_status_of_a_target_reports_the_expansion_a_producers_remote_row_allows": (
        "targeted",
        "run",
    ),
    "test_status_of_targets_reports_the_removal_a_rows_own_downloads_allow[reads-the-old-instances-output]": (
        "run",
    ),
    "test_status_of_targets_reports_the_removal_a_rows_own_downloads_allow[matches-its-lock-once-it-is-removed]": (
        "untargeted",
    ),
    "test_status_of_targets_reports_the_removal_a_rows_own_downloads_allow[has-no-row-once-it-is-removed]": (
        "targeted",
    ),
    "test_status_of_a_target_decides_it_again_after_an_earlier_unordered_stages_row_download": (
        "targeted",
        "run",
    ),
}

_FULL = list(_PARTS)
"""Each case of those tests, by its node name, each reading everything its test can read."""

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read everything their test can
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """What the case of ``request`` reads: everything its test can read (``_EVERY``) where the
    range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return _EVERY[case.partition("[")[0]] if case in _SEEDED else _PARTS[case]


def test_status_run_cache_walk_parts_cover_every_surface() -> None:
    """Each part (``_PARTS``) names a case of a test of this module and is a part of what that
    test can read (``_EVERY``), never empty; each test of ``_EVERY`` has a case in ``_PARTS``;
    between them the parts read each prediction and each check. A range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names is one of the full grid (``_FULL``)."""
    outside = helpers.seeded_range_outside(_FULL)

    for case, part in _PARTS.items():
        test = case.partition("[")[0]
        assert test in _EVERY and callable(globals().get(test)), case
        assert part and set(part) <= set(_EVERY[test]), case
    assert {case.partition("[")[0] for case in _PARTS} == set(_EVERY)
    assert {surface for part in _PARTS.values() for surface in part} == {
        surface for every in _EVERY.values() for surface in every
    }
    assert outside is None, outside


# p/a writes two files; p/y reads the second by the hash pin.txt holds; p/z writes the second's
# bytes. None of them reads another's output.
_TWO_OBJECTS_PIPELINE = """\
from typing import TypedDict

import pivot
from pivot import Pipeline, stage


class Pair(TypedDict):
    one: str
    two: str


@stage
def a(text: str) -> Pair:
    return {"one": text + "one\\n", "two": text + "two\\n"}


@stage
def y(pin: str) -> str:
    return pivot.read_by_hash(pin.strip()).read_text()


@stage
def z(text: str) -> str:
    return text + "two\\n"


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    a(text)
    y(pipeline.input("pin.txt", t=str))
    z(text)
"""


def _helper_outputs(root: pathlib.Path, stage: str) -> dict[str, tuple[str, pathlib.Path]]:
    """Each output of ``stage``'s lock, by its key: its hash and its workspace path."""
    locked = shared._lock_data(root, stage)
    assert "output_paths" in locked
    paths = locked["output_paths"]
    return {
        identity.key or "": (record["hash"], root / paths[identity])
        for identity, record in locked["output_hashes"].items()
    }


def _helper_reads(root: pathlib.Path, stage: str) -> list[str]:
    """The objects ``stage``'s lock records that its run read by hash."""
    locked = shared._lock_data(root, stage)
    assert "reads" in locked
    return locked["reads"]


def _helper_outcome(explanation: types.StageExplanation) -> object:
    """``explanation``'s outcome."""
    assert "outcome" in explanation
    return explanation["outcome"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_a_missed_row_publishes_each_object_whose_own_transfer_lands(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """p/a's row names O1 and O2; the cache lost both, and O1's prefix directory there cannot
    be written, so the run's download of the row's objects stages O1 in vain and the row misses
    (p/a runs), while O2's own transfer lands. p/y's lock records reading O2 and p/z's output is
    O2: with one worker the run settles them after p/a's download, so p/y skips and p/z
    restores. Each prediction the test reads (``_PARTS``) publishes O2 as that download lands it
    and agrees."""
    url = bucket.remote.url
    with _clone(
        runner, tmp_path, url, _TWO_OBJECTS_PIPELINE, {**_IN_FILES, "data/raw/pin.txt": ""}
    ) as root:
        _helper_config(root, url)
        _invoke(runner, "repro", "p/a")
        outputs = _helper_outputs(root, "p/a")
        first, second = outputs["one"][0], outputs["two"][0]
        (root / "data" / "raw" / "pin.txt").write_text(second + "\n")
        _invoke(runner, "repro", "--push")
        assert _helper_reads(root, "p/y") == [second]
        assert {hash_ for hash_, _ in _helper_outputs(root, "p/z").values()} == {second}
        files = root / ".pivot" / "cache" / "files"
        first_object, second_object = (cache.get_cache_path(files, h) for h in (first, second))
        assert first_object.parent != second_object.parent
        shared._stage_lock_path(root, "p/a").unlink()
        for _, path in [*outputs.values(), *_helper_outputs(root, "p/z").values()]:
            path.unlink()
        for object_path in (first_object, second_object):
            object_path.parent.chmod(0o755)
            object_path.unlink()
        first_object.parent.chmod(0o555)
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        predicted, ran = _helper_every_outcome(
            runner, root, "--keep-going", surfaces=_surfaces(request)
        )
        first_object.parent.chmod(0o755)

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/a": "run",
        "p/y": "skip",
        "p/z": "restore",
    }
    _helper_assert_every_agrees(predicted, ran)


# p/a writes a directory; p/b writes a file
_DIRECTORY_AND_FILE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def a(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def b(entries: dict[str, int]) -> str:
    return str(sorted(entries)) + "\\n"


with Pipeline("p") as pipeline:
    source = pipeline.input("plan.yaml", t=dict[str, int])
    a(source)
    b(source)
"""


def test_a_missed_row_publishes_a_non_listing_object_at_a_listing_hash(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """p/a's row was edited to record its directory at h, the hash of p/b's file object, which
    the remote holds and whose bytes are no listing. The run downloads h as the row's listing,
    then misses on it (p/a runs), and h stays in the cache: p/b, whose lock matches and whose
    output and object are gone, is restored. Each prediction the test reads (``_PARTS``)
    publishes h and agrees."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _DIRECTORY_AND_FILE_PIPELINE, _TREE_FILES) as root:
        _helper_config(root, url)
        pushed = _invoke(runner, "repro", "--push", "--jsonl")
        ((b_hash, b_path),) = _helper_outputs(root, "p/b").values()
        row_key = _row_key("p/a", helpers.run_keys(pushed.stdout)["p/a"])
        entry = json.loads(bucket.client.get_object(Bucket=bucket.name, Key=row_key)["Body"].read())
        (output,) = entry["output_hashes"]
        bucket.client.put_object(
            Bucket=bucket.name,
            Key=row_key,
            Body=restores._json({**entry, "output_hashes": [{**output, "hash": b_hash}]}),
        )
        shared._stage_lock_path(root, "p/a").unlink()
        shutil.rmtree(root / "data" / "p" / "a")
        b_path.unlink()
        b_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", b_hash)
        b_object.chmod(0o644)
        b_object.unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        predicted, ran = _helper_every_outcome(
            runner, root, "--keep-going", surfaces=_surfaces(request)
        )

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/a": "run",
        "p/b": "restore",
    }
    _helper_assert_every_agrees(predicted, ran)


# p/a writes a directory of 60 files, enough that a check of its objects lists the remote
# (``batch.BULK_EXISTS_LIST_THRESHOLD``); p/b writes the bytes of its file f07.txt
_WIDE_DIRECTORY_AND_FILE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(text: str) -> Annotated[dict[str, str], directory]:
    return {f"f{index:02d}.txt": f"{text.strip()} {index}\\n" for index in range(60)}


@stage
def b(text: str) -> str:
    return f"{text.strip()} 7\\n"


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    a(text)
    b(text)
"""


async def _helper_refuse_reads_of(
    real: Callable[..., Awaitable[object]],
    key: str,
    client: object,
    operation: str,
    params: dict[str, object],
) -> object:
    """An S3 API call (``AioBaseClient._make_api_call``, ``real``) under a bucket policy that
    denies reading the object at ``key`` alone: its HEAD and GET are refused (403), and every
    other call goes to the remote."""
    if operation in ("HeadObject", "GetObject") and params.get("Key") == key:
        raise rows._s3_error("AccessDenied", 403, operation)
    return await real(client, operation, params)


def test_a_listed_object_whose_head_fails_leaves_the_rows_other_downloads_foreseen(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    request: pytest.FixtureRequest,
) -> None:
    """p/a's row names 60 objects, so a prediction's check of them lists the remote and HEADs
    each whose class a listing does not answer for (``batch.bulk_readable``): X, of f03.txt, in
    Intelligent-Tiering, whose HEAD and GET the remote refuses (403). The cache lost every
    object, p/a has no lock, and p/b's lock matches while its output, the object Y of f07.txt, is
    gone. With one worker the run downloads each of the row's objects on its own: X's fails, so
    the row misses and p/a runs, and Y lands, so p/b restores. Each prediction the test reads
    (``_PARTS``) takes X's refused HEAD as X's alone, foresees Y's download, and agrees."""
    seed = seeds.pushed(monkeypatch, tmp_path, "wide")
    bucket = seed.bucket
    with _inside(seed.root) as root:
        made = root / "data" / "p" / "a"
        refused = keys.hash_to_key(shared._PREFIX, cache.hash_file(made / "f03.txt", None)[0])
        ((b_hash, b_path),) = _helper_outputs(root, "p/b").values()
        assert cache.hash_file(made / "f07.txt", None)[0] == b_hash
        bucket.client.put_object(
            Bucket=bucket.name,
            Key=refused,
            Body=(made / "f03.txt").read_bytes(),
            StorageClass="INTELLIGENT_TIERING",
        )
        shared._stage_lock_path(root, "p/a").unlink()
        shutil.rmtree(made)
        b_path.unlink()
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        real = vars(aiobotocore_client.AioBaseClient)["_make_api_call"]
        mocker.patch.object(
            aiobotocore_client.AioBaseClient,
            "_make_api_call",
            autospec=True,
            side_effect=functools.partial(_helper_refuse_reads_of, real, refused),
        )
        predicted, ran = _helper_every_outcome(
            runner, root, "--keep-going", surfaces=_surfaces(request)
        )

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/a": "run",
        "p/b": "restore",
    }
    _helper_assert_every_agrees(predicted, ran)


# p/x writes two files, one and two; p/y writes the bytes of p/x's two. Neither reads the other's
# output, and p/x comes first in the order
_SHARED_SECOND_PIPELINE = """\
from typing import TypedDict

from pivot import Pipeline, stage


class Pair(TypedDict):
    one: str
    two: str


@stage
def x(text: str) -> Pair:
    return {"one": text + "one\\n", "two": text + "two\\n"}


@stage
def y(text: str) -> str:
    return text + "two\\n"


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    x(text)
    y(text)
"""
# p/x writes a directory of 60 files, enough that a check of its objects lists the remote
# (``batch.BULK_EXISTS_LIST_THRESHOLD``); p/y writes two files, one the bytes of p/x's f07.txt.
# Neither reads the other's output, and p/x comes first in the order
_LISTED_BESIDE_HEADED_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Pair(TypedDict):
    one: str
    two: str


@stage
def x(text: str) -> Annotated[dict[str, str], directory]:
    return {f"f{index:02d}.txt": f"{text.strip()} {index}\\n" for index in range(60)}


@stage
def y(text: str) -> Pair:
    return {"one": f"{text.strip()} 7\\n", "two": f"{text.strip()} y\\n"}


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    x(text)
    y(text)
"""


def _helper_refuse_x_one(root: pathlib.Path) -> tuple[str, list[str]]:
    """Refuse the object of p/x's file one, and lose none."""
    return _helper_outputs(root, "p/x")["one"][0], []


def _helper_refuse_y_one_lose_x_f03(root: pathlib.Path) -> tuple[str, list[str]]:
    """Refuse the object of p/y's file one (p/x's f07.txt), and lose p/x's f03.txt's."""
    lost = cache.hash_file(root / "data" / "p" / "x" / "f03.txt", None)[0]
    return _helper_outputs(root, "p/y")["one"][0], [lost]


@pytest.mark.parametrize(
    ("pipeline", "arrange", "outcomes"),
    [
        pytest.param(
            _SHARED_SECOND_PIPELINE,
            _helper_refuse_x_one,
            {"p/x": "run", "p/y": "run_cache"},
            id="a-failed-check-names-another-rows-object",
        ),
        pytest.param(
            _LISTED_BESIDE_HEADED_PIPELINE,
            _helper_refuse_y_one_lose_x_f03,
            {"p/x": "run", "p/y": "run"},
            id="a-listing-answered-another-rows-object",
        ),
    ],
)
def test_each_rows_check_is_answered_as_the_run_asks_it(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    mocker: MockerFixture,
    request: pytest.FixtureRequest,
    pipeline: str,
    arrange: Callable[[pathlib.Path], tuple[str, list[str]]],
    outcomes: dict[str, str],
) -> None:
    """p/x and p/y pushed their rows; this clone has neither lock, output, object nor local row,
    and the remote refuses a HEAD and a GET of one object A (403). The run, with two workers,
    checks each row's objects by its own request, as the size of that request picks its
    strategy: a HEAD each below ``batch.BULK_EXISTS_LIST_THRESHOLD``, a listing from there up.
    Either p/x's row names A beside B and p/y's names B alone: p/x's check HEADs A and fails
    whole, so p/x runs, and p/y's HEADs B alone, so p/y restores from its row. Or p/x's row names
    60 objects, A among them, and the remote lost another of them: p/x's check lists the remote,
    finds A and misses the lost one, so p/x runs; p/y's row names A and another object, so its
    check HEADs A and fails, and p/y runs. Each prediction the test reads (``_PARTS``) asks each
    row's check as the run does, taking no answer another request gave, and agrees."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, pipeline) as root:
        _helper_config(root, url, core={"max_workers": 2})
        _invoke(runner, "repro", "--push")
        refused, lost = arrange(root)
        for content_hash in lost:
            bucket.client.delete_object(
                Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, content_hash)
            )
        for stage in outcomes:
            shared._stage_lock_path(root, stage).unlink()
        shutil.rmtree(root / "data" / "p")
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        real = vars(aiobotocore_client.AioBaseClient)["_make_api_call"]
        mocker.patch.object(
            aiobotocore_client.AioBaseClient,
            "_make_api_call",
            autospec=True,
            side_effect=functools.partial(
                _helper_refuse_reads_of, real, keys.hash_to_key(shared._PREFIX, refused)
            ),
        )
        predicted, ran = _helper_every_outcome(runner, root, surfaces=_surfaces(request))

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == outcomes
    _helper_assert_every_agrees(predicted, ran)


def _helper_object_keys(root: pathlib.Path, stage: str) -> frozenset[str]:
    """The bucket key of the object of each file ``stage``'s outputs hold in the workspace, a
    directory's listing object left out."""
    files = list[pathlib.Path]()
    for _, path in _helper_outputs(root, stage).values():
        files.extend(sorted(path.iterdir()) if path.is_dir() else [path])
    return frozenset(
        keys.hash_to_key(shared._PREFIX, cache.hash_file(file, None)[0]) for file in files
    )


async def _helper_unreachable_for(
    real: Callable[..., Awaitable[object]],
    unreached: frozenset[str],
    client: object,
    operation: str,
    params: dict[str, object],
) -> object:
    """An S3 API call (``AioBaseClient._make_api_call``, ``real``) where no connection can be
    made for a HEAD or a GET of the object at a key of ``unreached``, as botocore reports a
    refused connection; every other call goes to the remote."""
    if operation in ("HeadObject", "GetObject") and params.get("Key") in unreached:
        raise botocore_exc.EndpointConnectionError(endpoint_url=restores._REFUSED)
    return await real(client, operation, params)


def _helper_archive_f03(bucket: buckets.S3Bucket, root: pathlib.Path) -> None:
    """Store p/a's object of f03.txt again in Intelligent-Tiering, whose tier no listing shows,
    so a prediction's check of p/a's row HEADs it (``batch.bulk_readable``)."""
    made = root / "data" / "p" / "a" / "f03.txt"
    bucket.client.put_object(
        Bucket=bucket.name,
        Key=keys.hash_to_key(shared._PREFIX, cache.hash_file(made, None)[0]),
        Body=made.read_bytes(),
        StorageClass="INTELLIGENT_TIERING",
    )


def _helper_keep_classes(bucket: buckets.S3Bucket, root: pathlib.Path) -> None:
    """Leave each object in the class its push stored it in."""
    del bucket, root


@pytest.mark.parametrize(
    ("seed", "stages", "arrange"),
    [
        pytest.param("pair", ("p/left", "p/right"), _helper_keep_classes, id="checked-by-head"),
        pytest.param("wide", ("p/a", "p/b"), _helper_archive_f03, id="checked-by-listing"),
    ],
)
def test_a_row_whose_objects_cannot_be_reached_ends_every_read_of_the_remote(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    request: pytest.FixtureRequest,
    seed: str,
    stages: tuple[str, str],
    arrange: Callable[[buckets.S3Bucket, pathlib.Path], None],
) -> None:
    """Two independent stages pushed their rows (the seed ``pair``, or ``wide``); this clone has
    neither lock, output, object nor local row. The remote answers each row read and listing,
    but no connection can be made for any request of an object a stage wrote. The first stage's
    row is read; its objects are checked by a HEAD each (one object), or by a listing (p/a's 60),
    where the run asks no HEAD and each prediction HEADs the object in Intelligent-Tiering.
    Either way the run (its HEAD, or its downloads) and each prediction the test reads
    (``_PARTS``, its HEAD) find the remote unreachable: the row is an `unreachable` miss, the
    stage runs, and no command reads the second stage's row, which runs too."""
    clone_a = seeds.pushed(monkeypatch, tmp_path, seed)
    bucket = clone_a.bucket
    url = bucket.remote.url
    first, second = stages
    with _inside(clone_a.root) as root:
        _helper_config(root, url)
        unreached = _helper_object_keys(root, first) | _helper_object_keys(root, second)
        arrange(bucket, root)
        for stage in stages:
            shared._stage_lock_path(root, stage).unlink()
        shutil.rmtree(root / "data" / "p")
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        real = vars(aiobotocore_client.AioBaseClient)["_make_api_call"]
        mocker.patch.object(
            aiobotocore_client.AioBaseClient,
            "_make_api_call",
            autospec=True,
            side_effect=functools.partial(_helper_unreachable_for, real, unreached),
        )
        calls = _record(mocker, url)
        missed = mocker.spy(run_cache, "describe_miss")
        predicted, ran = _helper_every_outcome(runner, root, surfaces=_surfaces(request))

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == dict.fromkeys(stages, "run")
    _helper_assert_every_agrees(predicted, ran)
    assert {stage for stage, _ in restores._rows_read(calls)} == {first}
    assert {(call.args[0], call.args[3].kind) for call in missed.call_args_list} == {
        (first, "unreachable")
    }


def test_a_downloaded_listing_is_checked_against_the_record_that_reads_it(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    request: pytest.FixtureRequest,
) -> None:
    """p/left and p/right write one directory, at hash H. p/left has no lock: its remote row's
    read downloads H's listing into the cache. p/right's lock was edited to record H with one
    more file than the listing holds; its output, its committed listing and the cache's copy are
    gone. The run's check of p/right reads the downloaded listing against that record, refuses
    it, and runs p/right. Each prediction the test reads (``_PARTS``) checks the downloaded
    listing so and agrees."""
    with _inside(seeds.pushed(monkeypatch, tmp_path, "twin-dirs").root) as root:
        ((identity, record),) = shared._lock_data(root, "p/right")["output_hashes"].items()
        lock_path = shared._stage_lock_path(root, "p/right")
        document = yaml.safe_load(lock_path.read_text())
        (out,) = document["records"]["outs"]
        assert types.is_dir_hash(record)
        assert out["nfiles"] == record["nfiles"]
        out["nfiles"] += 1
        lock_path.write_text(yaml.safe_dump(document, sort_keys=False))
        lock.StageLock("p/right", lock.get_stages_dir(root / ".pivot")).output_listing_path(
            identity
        ).unlink()
        listing_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
        listing_object.chmod(0o644)
        listing_object.unlink()
        shared._stage_lock_path(root, "p/left").unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        for stage in ("left", "right"):
            shutil.rmtree(root / "data" / "p" / stage)
        predicted, ran = _helper_every_outcome(
            runner, root, "--keep-going", surfaces=_surfaces(request)
        )

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/left": "run_cache",
        "p/right": "run",
    }
    _helper_assert_every_agrees(predicted, ran)


# The twin directories, p/use reading p/right's a.yaml, and p/cut mapped over p/right's
_TWIN_CONSUMERS_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def left(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def right(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def use(entry: dict[str, int]) -> dict[str, int]:
    return {"used": entry["value"]}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


with Pipeline("p") as pipeline:
    source = pipeline.input("plan.yaml", t=dict[str, int])
    left(source)
    planned = right(source)
    use(planned["a.yaml"])
    cut(pipeline.map(planned))
"""


def test_listing_readers_take_the_listing_a_missed_row_downloaded(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """p/left and p/right write one directory, whose listing the cache, the committed files and
    the workspace lost; p/left has no lock and its remote row records the directory with a wrong
    file count, so the run's read of that row downloads the listing, then misses. With one worker
    the run restores p/right from its lock by that listing, hashes p/use's file of p/right's
    output from it (p/use skips), and expands p/cut over it (its instances skip). Each
    prediction the test reads (``_PARTS``) reads the downloaded listing where it reads the
    cache's, and agrees."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _TWIN_CONSUMERS_PIPELINE, _TREE_FILES) as root:
        _helper_config(root, url)
        pushed = _invoke(runner, "repro", "--push", "--jsonl")
        ((identity, record),) = shared._lock_data(root, "p/right")["output_hashes"].items()
        row_key = _row_key("p/left", helpers.run_keys(pushed.stdout)["p/left"])
        entry = json.loads(bucket.client.get_object(Bucket=bucket.name, Key=row_key)["Body"].read())
        (output,) = entry["output_hashes"]
        bucket.client.put_object(
            Bucket=bucket.name,
            Key=row_key,
            Body=restores._json(
                {**entry, "output_hashes": [{**output, "nfiles": output["nfiles"] + 1}]}
            ),
        )
        listing_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
        listing_object.chmod(0o644)
        listing_object.unlink()
        right_lock = lock.StageLock("p/right", lock.get_stages_dir(root / ".pivot"))
        right_lock.output_listing_path(identity).unlink()
        shared._stage_lock_path(root, "p/left").unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        for stage in ("left", "right"):
            shutil.rmtree(root / "data" / "p" / stage)
        predicted, ran = _helper_every_outcome(
            runner, root, "--keep-going", surfaces=_surfaces(request)
        )

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/left": "run",
        "p/right": "restore",
        "p/use": "skip",
        "p/cut@a": "skip",
        "p/cut@b": "skip",
    }
    _helper_assert_every_agrees(predicted, ran)


def test_a_link_to_an_object_the_legacy_cache_holds_is_not_counted_as_downloaded(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """`core.state_dir` names a new state directory, so the configured cache is empty and
    `.pivot/cache/files` is the legacy one, which holds p/first's object X. p/plan's output was
    restored file by file under a symlink checkout, its one file a link to X's path in the
    configured cache. p/first has no lock: the run reads its remote row, and downloads nothing,
    since the legacy cache holds X, so p/plan's link stays a link to nothing and the run restores
    p/plan from its lock. A prediction counts the link as X's file only where the run's download
    fetches X, and agrees."""
    seed = seeds.pushed(monkeypatch, tmp_path, "file-in-dir")
    url = seed.bucket.remote.url
    with _inside(seed.root) as root:
        (record,) = shared._lock_data(root, "p/plan")["output_hashes"].values()
        assert types.is_dir_hash(record)
        members = listing.read(
            None, record, root / ".pivot" / "cache" / "files", view=workspace.DISK, published=None
        )
        shared._stage_lock_path(root, "p/first").unlink()
        (root / "data" / "p" / "first.txt").unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "remotes": {_REMOTE: url},
                    "remote": {"retries": 0},
                    "cache": {"checkout_mode": ["symlink"]},
                    "core": {"state_dir": "altstate"},
                }
            )
        )
        configured = root / "altstate" / "cache" / "files"
        configured.mkdir(parents=True)
        output = root / "data" / "p" / "plan"
        _helper_restored_file_by_file(root, listing.DirListing(files=[], empty_dirs=[]))
        objects = pathlib.Path(os.path.realpath(configured))
        for entry in members["files"]:
            (output / entry["relpath"]).symlink_to(cache.get_cache_path(objects, entry["hash"]))
        predicted, ran = _helper_predicted_and_ran(runner)

    assert ran == {
        "p/first": ("cached", _REMOTE_REASON),
        "p/plan": ("cached", "restore outputs from cache"),
    }
    assert predicted == ran


# p/a writes a file; p/b reads by hash the object pin.txt names
_INDEXED_READ_PIPELINE = """\
import pivot
from pivot import Pipeline, stage


@stage
def a(text: str) -> str:
    return text.upper()


@stage
def b(pin: str) -> str:
    return pivot.read_by_hash(pin.strip()).read_text()


with Pipeline("p") as pipeline:
    a(pipeline.input("in.txt", t=str))
    b(pipeline.input("pin.txt", t=str))
"""


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
def test_index_entries_count_only_once_the_restore_that_records_them_succeeds(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """A directory stands at the configured cache path of R, p/a's output, which is on disk and
    matches p/a's row; p/a has no lock, and its stages directory cannot be written, so its
    restore from the row fails at the lock write and the run drops the remote index entries that
    restore records. p/b's lock records reading R, which the cache does not hold: with one worker
    the run then finds R neither in the cache nor in the index, and runs p/b. Each prediction the
    test reads (``_PARTS``) counts R's index entry only once p/a's step succeeds, and agrees."""
    url = bucket.remote.url
    with _clone(
        runner, tmp_path, url, _INDEXED_READ_PIPELINE, {**_IN_FILES, "data/raw/pin.txt": ""}
    ) as root:
        _helper_config(root, url)
        _invoke(runner, "repro", "p/a")
        (read,) = shared._output_hashes(root, "p/a")
        (root / "data" / "raw" / "pin.txt").write_text(read + "\n")
        _invoke(runner, "repro", "--push")
        assert _helper_reads(root, "p/b") == [read]
        a_lock = shared._stage_lock_path(root, "p/a")
        a_lock.unlink()
        read_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", read)
        read_object.chmod(0o644)
        read_object.unlink()
        read_object.mkdir()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        a_lock.parent.chmod(0o555)
        try:
            predicted, ran = _helper_every_outcome(
                runner, root, "--keep-going", surfaces=_surfaces(request)
            )
        finally:
            a_lock.parent.chmod(0o755)

    assert {stage: outcome for stage, (outcome, _) in ran.items()} == {
        "p/a": "run_cache",
        "p/b": "run",
    }
    _helper_assert_every_agrees(predicted, ran)


# p/b and p/z write one directory; p/cut maps over p/b's; p/z comes last in the order
_KEPT_LATER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def b(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


@stage
def z(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


with Pipeline("p") as pipeline:
    source = pipeline.input("plan.yaml", t=dict[str, int])
    cut(pipeline.map(b(source)))
    z(source)
"""


def test_status_of_a_target_counts_an_unreached_instance_by_the_listing_its_run_downloads(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
) -> None:
    """p/z has a remote row naming its directory's listing X, which the cache, the committed
    files and the workspace lost; p/b writes the same directory, comes earlier in the order and
    outside p/z's closure, and p/cut maps over it, with an old instance p/cut@c whose lock names
    p/cut@a's output. `pivot status p/z` walks the run of p/z, which restores p/z from its row,
    downloading X, and reaches neither p/b nor p/cut: it leaves p/b's lock, whose listing X now
    stands in the cache without c, so the report counts p/cut@c's lock, which names p/cut. The
    plain status after that run counts it too: p/b restores, p/cut expands over X's keys and its
    removal of p/cut@c is refused. The run of every stage settles p/b before p/z's download,
    finds its listing nowhere, runs it, expands p/cut and refuses to remove p/cut@c, and so does
    the next run; a status after it names no orphan row of p/cut@c and counts its lock."""
    url = bucket.remote.url
    with _clone(runner, tmp_path, url, _KEPT_LATER_PIPELINE, _TREE_FILES) as root:
        _helper_config(root, url)
        _invoke(runner, "repro", "--push")
        ((identity, record),) = shared._lock_data(root, "p/b")["output_hashes"].items()
        assert list(shared._lock_data(root, "p/z")["output_hashes"].values()) == [record]
        stages = lock.get_stages_dir(root / ".pivot")
        old = shared._stage_lock_path(root, "p/cut@c")
        old.write_bytes(shared._stage_lock_path(root, "p/cut@a").read_bytes())
        lock.StageLock("p/b", stages).output_listing_path(identity).unlink()
        z_lock = lock.StageLock("p/z", stages)
        z_lock.output_listing_path(
            next(iter(shared._lock_data(root, "p/z")["output_hashes"]))
        ).unlink()
        z_lock.path.unlink()
        listing_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
        listing_object.chmod(0o644)
        listing_object.unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        for stage in ("b", "z"):
            shutil.rmtree(root / "data" / "p" / stage)
        pipeline, _ = _loaded(root)
        resolved = status.decision_targets(pipeline, ["p/z"], single_stage=False)
        _, walked = status.walk_decisions(
            pipeline, ["p/z"], resolved, _ref(url), single_stage=False, force=False
        )
        shown = _invoke(runner, "status", "p/z", "--remote-run-cache", "--json")
        b_lock = lock.StageLock("p/b", stages).path
        b_bytes = b_lock.read_bytes()
        copy = tmp_path / "target-run"
        target_run, left = _helper_targets_run(
            root, copy, ("p/z",), {"p/cut@c": map_removal_project.instance_files(root, "p/cut@c")}
        )
        b_left = (copy / b_lock.relative_to(root)).read_bytes()
        restored = sorted(path.stem for path in (copy / "data" / "p" / "z").iterdir())
        after_target = _invoked_in(copy, "status", "--json")
        ran = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl", "--keep-going"])
        completed = helpers.completed_stages(ran.stdout)
        kept = old.exists()
        after = _invoke(runner, "status", "--json")
        again = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--keep-going"])
        kept_again = old.exists()

    assert _helper_outcome(walked.explanations["p/z"]) == "run_cache"
    assert completed["p/b"]["outcome"] == "run"
    assert "p/cut" not in walked.mapped["expanded"]
    assert kept, "the run that expands p/cut refuses to remove its orphaned instance"
    assert again.exit_code == 0, again.output
    assert kept_again, "the next run refuses it too"
    after_statuses = {row["name"]: row["status"] for row in json.loads(after.stdout)["stages"]}
    assert "p/cut@c" not in after_statuses, after_statuses
    assert list(helpers.completed_stages(target_run.stdout)) == ["p/z"], target_run.output
    assert (b_left, restored) == (b_bytes, ["a", "b"]), "the run of p/z leaves p/b's lock and X"
    assert left["p/cut@c"] != [], "the run of p/z keeps p/cut@c's lock"
    lock_reports = [
        [line for line in json.loads(result.stdout).get("suggestions", []) if "lock" in line]
        for result in (shown, after_target, after)
    ]
    assert lock_reports == [[map_removal_project.removed_stage_report(1)]] * 3, lock_reports


def _helper_drop_local_rows(root: pathlib.Path) -> None:
    """Drop the clone's local run-cache rows (its state database), so only the remote has them."""
    shutil.rmtree(root / ".pivot" / "state.lmdb")


def _helper_keep_local_rows(_root: pathlib.Path) -> None:
    """Keep the clone's local run-cache rows."""


@pytest.mark.parametrize(
    "rows_at",
    [
        pytest.param(_helper_drop_local_rows, id="remote-row"),
        pytest.param(_helper_keep_local_rows, id="local-row"),
    ],
)
def test_status_names_the_orphan_a_run_removes_after_restoring_the_producer_from_a_row(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    rows_at: Callable[[pathlib.Path], None],
) -> None:
    """p/cut is mapped over p/plan's directory. A run over a and b pushed its rows; a run over a,
    b and c made p/cut@c; p/plan's input is back to a and b, so its lock no longer matches and
    its row (a remote one where the local rows are gone) restores it (the seed
    ``tree-three``). The run restores p/plan from that row, expands p/cut over a and b and
    removes p/cut@c. `pivot status` names p/cut@c orphaned and reports no lock file of it: its
    one walk of that run reads the command's remote as the run reads it
    (``cli.status._left_by_the_run``)."""
    with _inside(seeds.pushed(monkeypatch, tmp_path, "tree-three").root) as root:
        old = root / "data" / "p" / "cut@c.yaml"
        assert old.exists(), "the run over a, b and c made p/cut@c"
        rows_at(root)
        shown = _invoke(runner, "status", "--remote-run-cache", "--json")
        ran = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl", "--keep-going"])
        completed = helpers.completed_stages(ran.stdout)
        kept = old.exists()

    assert ran.exit_code == 0, ran.output
    assert completed["p/plan"]["outcome"] == "run_cache"
    assert not kept, "the run removes p/cut@c"
    document = json.loads(shown.stdout)
    orphaned = [row["name"] for row in document["stages"] if row["status"] == "orphaned"]
    assert orphaned == ["p/cut@c"]
    assert [line for line in document.get("suggestions", []) if "lock" in line] == []


def _helper_reports(result: click.testing.Result) -> tuple[list[str], list[str]]:
    """The orphan rows and the lock-file report of `pivot status --json`'s ``result``."""
    document = json.loads(result.stdout)
    return (
        [row["name"] for row in document["stages"] if row["status"] == "orphaned"],
        [line for line in document.get("suggestions", []) if "lock" in line],
    )


def _helper_targets_run(
    root: pathlib.Path,
    copy: pathlib.Path,
    targets: tuple[str, ...],
    instances: Mapping[str, list[str]],
) -> tuple[click.testing.Result, dict[str, list[str]]]:
    """`pivot repro <targets> --remote-run-cache --jsonl` in a copy of the clone at ``root``, made
    at ``copy``, so the clone stays as the command after it reads it: the run's result, whatever
    its exit, and the files each instance of ``instances`` keeps beside its lock after it."""
    shutil.copytree(root, copy, symlinks=True)
    with _inside(copy):
        ran = click.testing.CliRunner().invoke(
            cli.cli, ["repro", *targets, "--remote-run-cache", "--jsonl"]
        )
    return ran, {
        instance: map_removal_project.instance_files(copy, instance) for instance in instances
    }


def test_status_of_a_target_reports_the_expansion_a_producers_remote_row_allows(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    mocker: MockerFixture,
    request: pytest.FixtureRequest,
) -> None:
    """p/cut is mapped over p/plan's directory, and p/shout reads another input. A run over a and
    b pushed its rows; a run over a, b and c made p/cut@c; p/plan's input is back to a and b, and
    only the remote holds p/plan's row. `pivot status p/shout` walks the run of p/shout alone,
    which reaches neither p/plan nor p/cut: it reads no row of p/plan, and p/cut@c, whose lock
    names p/cut, a mapped stage that run never expands, is no orphan and no lock file of a
    removed stage there. `pivot repro p/shout` keeps p/cut@c's files. The run of every stage
    restores p/plan from its remote row and removes p/cut@c, so `pivot status` names it
    orphaned. The test makes the checks of the targeted command, the untargeted one and the run
    of p/shout that its case holds (``_PARTS``)."""
    url = bucket.remote.url
    plan = pathlib.Path("data/raw/plan.yaml")
    files = {**_TREE_FILES, **_IN_FILES}
    with _clone(runner, tmp_path, url, _TREE_BESIDE_PIPELINE, files) as root:
        _helper_config(root, url)
        _invoke(runner, "repro", "--push")
        plan.write_text(shared._THREE_MAPPED_FILES["data/raw/plan.yaml"])
        _invoke(runner, "repro")
        plan.write_text(_TREE_FILES["data/raw/plan.yaml"])
        _helper_drop_local_rows(root)
        old = map_removal_project.instance_files(root, "p/cut@c")
        assert old != []
        checks = _surfaces(request)
        if "targeted" in checks:
            calls = _record(mocker, url)
            targeted = _invoke(runner, "status", "p/shout", "--remote-run-cache", "--json")
            read = [stage for stage, _ in restores._rows_read(calls)]
            assert _helper_reports(targeted) == ([], [])
            assert read == []
        if "untargeted" in checks:
            untargeted = _invoke(runner, "status", "--remote-run-cache", "--json")
            assert _helper_reports(untargeted) == (["p/cut@c"], [])
        if "run" in checks:
            _invoke(runner, "repro", "p/shout", "--remote-run-cache")
            kept = map_removal_project.instance_files(root, "p/cut@c")
            assert kept == old, "a run of p/shout keeps p/cut@c"


# ``test_orphan_removal._COUNTED`` with p/count registered again under the same name with no map,
# reading p/plan's whole directory; p/split reads what p/count@a wrote and writes a directory, over
# which p/part is mapped
_SPLIT_OVER_AN_OLD_INSTANCE_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"count": len(files)}


@stage
def split(
    held: pathlib.Path,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"y.yaml": {"value": len(held.read_text())}}


@stage
def part(entry: dict[str, int]) -> dict[str, int]:
    return {"part": entry["value"]}


with Pipeline("p") as pipeline:
    count(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    part(pipeline.map(split(pipeline.input("held", path="data/p/count@a.yaml", t=pathlib.Path))))
"""


def test_status_of_a_target_counts_a_key_its_lock_no_longer_lists_below_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """p/count was mapped over p/plan's directory, and p/count@a keeps its lock and output; it
    is now a plain stage. p/split reads p/count@a's output alone and writes a directory over y,
    and p/part is mapped over it: p/part@z's key has left it, and its lock and output remain.
    Every lock matches (`pivot commit`, which runs nothing). The run of every stage removes
    p/count@a before any stage, so p/split cannot run: the run fails it, leaves its lock listing
    y alone and never expands p/part, so it keeps p/part@z's lock, which names p/part. `pivot
    status` names p/count@a orphaned and counts p/part@z's files among those of removed stages,
    judged by p/split's lock as it stands, and says so again after a run of p/split, which
    changes nothing it reads; the run of every stage, in a copy, leaves those files. A run of
    p/split removes nothing, skips p/split and reaches no p/part, so it leaves p/split's lock
    listing y alone and p/part@z's lock: `pivot status p/split` counts p/count@a's files and
    p/part@z's among those of removed stages, judged on the disk the run of p/split leaves."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(orphan_removal._COUNTED)
        orphan_removal._plan_files(root, ("a",))
        (root / "data" / "p" / "count@a.yaml").write_text("count: 1\n")
        for target in ("p/plan", "p/count"):
            _invoke(runner, "commit", target)
        (root / "pipeline.py").write_text(_SPLIT_OVER_AN_OLD_INSTANCE_PIPELINE)
        split = root / "data" / "p" / "split"
        split.mkdir()
        for key in ("y", "z"):
            (split / f"{key}.yaml").write_text("value: 1\n")
            (root / "data" / "p" / f"part@{key}.yaml").write_text("part: 1\n")
        for target in ("p/split", "p/part"):
            _invoke(runner, "commit", target)
        (split / "z.yaml").unlink()
        _invoke(runner, "commit", "p/split")
        old = map_removal_project.instance_files(root, "p/count@a")
        dropped = map_removal_project.instance_files(root, "p/part@z")
        untargeted = _invoke(runner, "status", "--json")
        targeted = _invoke(runner, "status", "p/split", "--json")
        copy = tmp_path / "target-run"
        shutil.copytree(root, copy, symlinks=True)
        whole = tmp_path / "whole-run"
        shutil.copytree(root, whole, symlinks=True)
        target_run = _invoked_in(copy, "repro", "p/split", "--jsonl")
        with _inside(whole):
            whole_run = click.testing.CliRunner().invoke(cli.cli, ["repro", "--jsonl"])
        whole_left = {
            instance: map_removal_project.instance_files(whole, instance)
            for instance in ("p/count@a", "p/part@z")
        }
        producer = {
            name: tuple(
                (base / ".pivot" / "stages" / name).read_bytes() for base in (root, copy, whole)
            )
            for name in map_removal_project.instance_files(root, "p/split")
        }
        listed = sorted(path.stem for path in (copy / "data" / "p" / "split").iterdir())
        left = map_removal_project.instance_files(copy, "p/part@z")
        after_target = _invoked_in(copy, "status", "--json")

    assert old != []
    assert dropped != []
    completed = helpers.completed_stages(target_run.stdout)
    assert {name: event["outcome"] for name, event in completed.items()} == {"p/split": "skip"}
    assert len(producer) == 2, producer
    assert all(len(set(read)) == 1 for read in producer.values()), producer
    assert (listed, left) == (["y"], dropped), "the run of p/split leaves z out and p/part@z"
    assert [name for name in helpers.completed_stages(whole_run.stdout) if "@" in name] == [], (
        whole_run.stdout
    )
    assert whole_left == {"p/count@a": [], "p/part@z": dropped}, (
        "the run of every stage removes p/count@a and keeps p/part@z"
    )
    assert {
        "targeted": _helper_reports(targeted),
        "untargeted": _helper_reports(untargeted),
        "after the run of p/split": _helper_reports(after_target),
    } == {
        "targeted": ([], [map_removal_project.removed_stage_report(len(old) + len(dropped))]),
        "untargeted": (["p/count@a"], [map_removal_project.removed_stage_report(len(dropped))]),
        "after the run of p/split": (
            ["p/count@a"],
            [map_removal_project.removed_stage_report(len(dropped))],
        ),
    }
    outcomes = {
        surface: {row["name"]: row.get("outcome") for row in json.loads(result.stdout)["stages"]}
        for surface, result in (("targeted", targeted), ("untargeted", untargeted))
    }
    assert (outcomes["targeted"]["p/split"], outcomes["untargeted"]["p/split"]) == (
        "skip",
        "cannot_run",
    ), outcomes


# p/plan writes a directory; p/a reads the directory plots/p and writes a directory, over which
# p/m is mapped. p/s comes and goes beside them: ``_PLOTS_READ_WITHOUT_S`` has none
_PLOTS_READ_COMMON = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def a(
    held: pathlib.Path,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"k1.yaml": {"value": len(list(held.iterdir()))}}


@stage
def m(entry: dict[str, int]) -> dict[str, int]:
    return {"m": entry["value"]}

"""
_PLOTS_READERS = '    m(pipeline.map(a(pipeline.input("held", path="plots/p", t=pathlib.Path))))\n'
_PLOTS_READ_WITHOUT_S = (
    _PLOTS_READ_COMMON
    + '\nwith Pipeline("p") as pipeline:\n'
    + '    plan(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + _PLOTS_READERS
)
# p/s mapped over p/plan's directory, each instance writing a plot under plots/p
_S_MAPPED_INTO_PLOTS = (
    _PLOTS_READ_COMMON
    + """
@stage
def s(entry: dict[str, int]) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"s": entry["value"]}


with Pipeline("p") as pipeline:
    s(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""
)
# p/s registered again under the same name with no map, reading p/plan's whole directory and
# writing no plot, beside p/a and p/m
_S_PLAIN_BESIDE_PLOTS_READ = (
    _PLOTS_READ_COMMON
    + """
@stage
def s(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"s": len(files)}


with Pipeline("p") as pipeline:
    s(plan(pipeline.input("plan.yaml", t=dict[str, int])))
"""
    + _PLOTS_READERS
)


def test_status_of_a_target_counts_the_orphan_a_start_removal_lets_an_expansion_decide(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """p/a's lock records the directory plots/p holding notes.txt alone, and its output over
    keys k1 and k2 shrank to k1, so p/m@k2's key left it while its lock and output remain. Then
    p/s, mapped over p/plan's directory, left p/s@a's plot plots/p/s@a.yaml, and p/s is now a
    plain stage outside p/a's closure. The run of every stage removes p/s@a before any stage, so
    p/a skips, p/m expands over k1 and the run removes p/m@k2: `pivot status` names both
    orphaned and reports no lock file. The run of p/a runs p/a alone, which reads p/s@a's plot:
    it removes neither instance and expands no p/m. `pivot status p/a` counts p/s@a's files,
    a removed stage's, and not p/m@k2's, whose lock names p/m, which that run never expands."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_PLOTS_READ_WITHOUT_S)
        orphan_removal._plan_files(root, ("a",))
        plots = root / "plots" / "p"
        plots.mkdir(parents=True)
        (plots / "notes.txt").write_text("mine\n")
        made = root / "data" / "p" / "a"
        made.mkdir()
        for key in ("k1", "k2"):
            (made / f"{key}.yaml").write_text("value: 1\n")
            (root / "data" / "p" / f"m@{key}.yaml").write_text("m: 1\n")
        for target in ("p/plan", "p/a", "p/m"):
            _invoke(runner, "commit", target)
        (made / "k2.yaml").unlink()
        _invoke(runner, "commit", "p/a")
        (root / "pipeline.py").write_text(_S_MAPPED_INTO_PLOTS)
        (plots / "s@a.yaml").write_text("s: 1\n")
        _invoke(runner, "commit", "p/s")
        (root / "pipeline.py").write_text(_S_PLAIN_BESIDE_PLOTS_READ)
        old = {
            instance: map_removal_project.instance_files(root, instance)
            for instance in ("p/m@k2", "p/s@a")
        }
        untargeted = _invoke(runner, "status", "--json")
        targeted = _invoke(runner, "status", "p/a", "--json")
        ran = _invoke(runner, "repro", "p/a", "--jsonl")
        left = {
            instance: map_removal_project.instance_files(root, instance)
            for instance in ("p/m@k2", "p/s@a")
        }

    assert list(helpers.completed_stages(ran.stdout)) == ["p/a"], ran.stdout
    assert left == old, "the run of p/a removes neither instance"
    assert {"targeted": _helper_reports(targeted), "untargeted": _helper_reports(untargeted)} == {
        "targeted": ([], [map_removal_project.removed_stage_report(len(old["p/s@a"]))]),
        "untargeted": (["p/m@k2", "p/s@a"], []),
    }
    outcomes = {
        surface: {row["name"]: row.get("outcome") for row in json.loads(result.stdout)["stages"]}
        for surface, result in (("targeted", targeted), ("untargeted", untargeted))
    }
    assert (outcomes["targeted"]["p/a"], outcomes["untargeted"]["p/a"]) == ("run", "skip"), outcomes


# ``_S_PLAIN_BESIDE_PLOTS_READ``'s p/plan and p/s, with p/a reading HELD (plots/p, or p/s@a's plot
# in it) and p/t reading in.txt: each writes value 1, whatever it reads, p/t as the directory
# k1.yaml and p/a as A_OUTPUT says (that directory, or the one file), so p/t's row and p/a's name
# one object, and one listing where both write the directory; p/m is mapped over p/t's directory,
# and p/a comes before p/t in the order
_TWIN_READERS_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def s(files: dict[str, dict[str, int]]) -> dict[str, int]:
    return {"s": len(files)}


@stage
def a(held: pathlib.Path) -> A_OUTPUT:
    return A_VALUE


@stage
def t(
    text: str,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"k1.yaml": {"value": 1}}


@stage
def m(entry: dict[str, int]) -> dict[str, int]:
    return {"m": entry["value"]}


with Pipeline("p") as pipeline:
    s(plan(pipeline.input("plan.yaml", t=dict[str, int])))
    a(pipeline.input("held", path="HELD", t=pathlib.Path))
    m(pipeline.map(t(pipeline.input("in.txt", t=str))))
"""
# What p/a writes: the directory p/t writes, or one file holding the bytes of its one member
_A_DIRECTORY = (
    "Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]",
    '{"k1.yaml": {"value": 1}}',
)
_A_FILE = ("dict[str, int]", '{"value": 1}')


@pytest.mark.parametrize(
    ("held", "writes", "made", "committed"),
    [
        pytest.param(
            "plots/p/s@a.yaml",
            _A_DIRECTORY,
            {},
            ("p/plan", "p/t", "p/m"),
            id="reads-the-old-instances-output",
        ),
        pytest.param(
            "plots/p",
            _A_DIRECTORY,
            {"data/p/a/k1.yaml": "value: 1\n"},
            ("p/plan", "p/a", "p/t", "p/m"),
            id="matches-its-lock-once-it-is-removed",
        ),
        pytest.param(
            "plots/p", _A_FILE, {}, ("p/plan", "p/t", "p/m"), id="has-no-row-once-it-is-removed"
        ),
    ],
)
def test_status_of_targets_reports_the_removal_a_rows_own_downloads_allow(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
    held: str,
    writes: tuple[str, str],
    made: dict[str, str],
    committed: tuple[str, ...],
) -> None:
    """Clone A ran every stage with p/s@a's plot in plots/p and pushed its rows and objects: p/a's
    row and p/t's name one object O, and one listing L where p/a writes p/t's directory. In clone
    B, p/s was mapped into plots/p and p/s@a keeps its lock and plot while p/s is now a plain
    stage; p/m@k1 and p/m@z keep theirs, committed over a p/t directory holding k1 and z; p/t has
    no lock, p/a has none or one that records plots/p without p/s@a's plot, and the cache and the
    local rows are gone. `pivot status p/a p/t --remote-run-cache` walks its targets, whose plan
    keeps p/s@a: p/a's row read foresees O's download (and L's), so p/t's foresees none of them.
    The run of those targets keeps p/s@a, as its plan does, restores p/t from its row, whose
    listing holds k1 alone, and reaches no p/m, which is mapped over p/t's directory below the
    targets: it leaves the files of both p/s@a and p/m@z, and the report counts both, p/s@a's a
    removed stage's and p/m@z's an instance whose key left p/t's listing as that run leaves it.
    The run of every stage removes p/s@a first, restores p/t from its row and removes p/m@z, the
    two instances the untargeted command names orphaned. The test makes the checks of the
    targeted command, the untargeted one and the run that its case holds (``_PARTS``)."""
    url = bucket.remote.url
    output, value = writes
    pipeline = (
        _TWIN_READERS_PIPELINE.replace("HELD", held)
        .replace("A_OUTPUT", output)
        .replace("A_VALUE", value)
    )
    files = {**_IN_FILES, "data/raw/plan.yaml": "a: 1\n", "plots/p/notes.txt": "mine\n"}
    _pushed_clone(runner, tmp_path, url, pipeline, {**files, "plots/p/s@a.yaml": "s: 1\n"})
    pushed = _pushed_keys(bucket)
    with _clone(runner, tmp_path, url, pipeline, files) as root:
        _helper_config(root, url)
        orphan_removal._plan_files(root, ("a",))
        outputs = {
            **made,
            "data/p/t/k1.yaml": "value: 1\n",
            "data/p/t/z.yaml": "value: 1\n",
            "data/p/m@k1.yaml": "m: 1\n",
            "data/p/m@z.yaml": "m: 1\n",
        }
        for relpath, text in outputs.items():
            (root / relpath).parent.mkdir(parents=True, exist_ok=True)
            (root / relpath).write_text(text)
        for target in committed:
            _invoke(runner, "commit", target)
        (root / "pipeline.py").write_text(_S_MAPPED_INTO_PLOTS)
        (root / "plots" / "p" / "s@a.yaml").write_text("s: 1\n")
        _invoke(runner, "commit", "p/s")
        (root / "pipeline.py").write_text(pipeline)
        for name in map_removal_project.instance_files(root, "p/t"):
            (root / ".pivot" / "stages" / name).unlink()
        shutil.rmtree(root / "data" / "p" / "t")
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        _helper_drop_local_rows(root)
        kept = {
            instance: map_removal_project.instance_files(root, instance)
            for instance in ("p/m@z", "p/s@a")
        }
        checks = _surfaces(request)
        if "targeted" in checks:
            targeted = _invoke(runner, "status", "p/a", "p/t", "--remote-run-cache", "--json")
            shown = {
                row["name"]: row
                for row in json.loads(targeted.stdout)["stages"]
                if row["name"] in ("p/a", "p/t")
            }
            assert shown == {stage: _hit(stage, pushed[stage]) for stage in ("p/a", "p/t")}
            copy = tmp_path / "targets-run"
            ran, left = _helper_targets_run(root, copy, ("p/a", "p/t"), kept)
            assert sorted(helpers.completed_stages(ran.stdout)) == ["p/a", "p/t"], ran.output
            assert left == kept, "the run of p/a and p/t removes neither instance"
            restored = sorted(path.stem for path in (copy / "data" / "p" / "t").iterdir())
            assert restored == ["k1"], "the run restores p/t's directory without z"
            counted = len(kept["p/m@z"]) + len(kept["p/s@a"])
            removed_report = [map_removal_project.removed_stage_report(counted)]
            assert _helper_reports(targeted) == ([], removed_report)
        if "untargeted" in checks:
            untargeted = _invoke(runner, "status", "--remote-run-cache", "--json")
            assert _helper_reports(untargeted) == (["p/m@z", "p/s@a"], [])
        if "run" in checks:
            ran = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl", "--keep-going"])
            completed = helpers.completed_stages(ran.stdout)
            left = map_removal_project.instance_files(root, "p/m@z")
            assert (completed["p/t"]["outcome"], left) == ("run_cache", []), ran.output


# p/w writes in.txt upper-cased; p/t reads by hash the object pin.txt names and writes it under each
# name names.txt lists, as a directory; p/m is mapped over p/t's directory. p/w comes before p/t in
# the order, and neither reads the other's output
_READ_BESIDE_PIPELINE = """\
from typing import Annotated

import pivot
from pivot import Pipeline, directory, stage


@stage
def w(text: str) -> str:
    return text.upper()


@stage
def t(pin: str, names: str) -> Annotated[dict[str, str], directory]:
    held = pivot.read_by_hash(pin.strip()).read_text()
    return {f"{name}.txt": held for name in names.split()}


@stage
def m(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    w(pipeline.input("in.txt", t=str))
    m(pipeline.map(t(pipeline.input("pin.txt", t=str), pipeline.input("names.txt", t=str))))
"""


def test_status_of_a_target_decides_it_again_after_an_earlier_unordered_stages_row_download(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """p/t's lock matches and records that its run read p/w's object O by hash; p/m, mapped over
    p/t's directory, keeps p/m@z from a run over names k and z, and p/t's last run, alone, was over
    k. The remote holds p/w's row and no row of p/t; p/w has no lock, and the cache and the local
    rows are gone. The run of every stage reads p/w's row first, whose download brings O back, so
    p/t skips, p/m expands over k and p/m@z is removed. The walk of p/t's closure never reaches
    p/w, so `pivot status p/t` shows p/t run, as the run of p/t, which never reads p/w's row,
    decides it. That run reaches no p/m, which is mapped over p/t's directory below the target,
    so it leaves p/m@z's files, whose lock names p/m, a mapped stage it never expands: the report
    counts none of them. The untargeted command names p/m@z orphaned. The test makes the checks
    of the targeted command, the untargeted one and the run that its case holds (``_PARTS``)."""
    url = bucket.remote.url
    files = {**_IN_FILES, "data/raw/pin.txt": "", "data/raw/names.txt": "k z\n"}
    with _clone(runner, tmp_path, url, _READ_BESIDE_PIPELINE, files) as root:
        _helper_config(root, url)
        _invoke(runner, "repro", "p/w")
        (read,) = shared._output_hashes(root, "p/w")
        (root / "data" / "raw" / "pin.txt").write_text(read + "\n")
        _invoke(runner, "repro")
        (root / "data" / "raw" / "names.txt").write_text("k\n")
        _invoke(runner, "repro", "p/t")
        _invoke(runner, "push", "--remote-run-cache")
        for key in shared._bucket_keys(bucket, f"{shared._PREFIX}ac/p/t/"):
            bucket.client.delete_object(Bucket=bucket.name, Key=key)
        shared._stage_lock_path(root, "p/w").unlink()
        (root / "data" / "p" / "w.txt").unlink()
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        _helper_drop_local_rows(root)
        kept = {"p/m@z": map_removal_project.instance_files(root, "p/m@z")}
        assert kept["p/m@z"] != []
        checks = _surfaces(request)
        if "targeted" in checks:
            targeted = _invoke(runner, "status", "p/t", "--remote-run-cache", "--json")
            shown = {row["name"]: row["outcome"] for row in json.loads(targeted.stdout)["stages"]}
            assert shown["p/t"] == "run", shown
            ran, left = _helper_targets_run(root, tmp_path / "target-run", ("p/t",), kept)
            completed = helpers.completed_stages(ran.stdout)
            assert [name for name in completed if name.startswith("p/m@")] == [], ran.output
            assert left == kept, "the run of p/t removes no instance of p/m"
            assert _helper_reports(targeted) == ([], [])
        if "untargeted" in checks:
            untargeted = _invoke(runner, "status", "--remote-run-cache", "--json")
            assert _helper_reports(untargeted) == (["p/m@z"], [])
        if "run" in checks:
            ran = runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl"])
            completed = helpers.completed_stages(ran.stdout)
            left = map_removal_project.instance_files(root, "p/m@z")
            outcomes = {stage: completed[stage]["outcome"] for stage in ("p/w", "p/t")}
            assert (outcomes, left) == ({"p/w": "run_cache", "p/t": "skip"}, []), ran.output


def _helper_row_kept(bucket: buckets.S3Bucket, stage: str, run_key: str) -> None:
    """Leave the remote's row of ``stage`` as clone A pushed it, at ``run_key``: a hit."""


def _helper_row_gone(bucket: buckets.S3Bucket, stage: str, run_key: str) -> None:
    """Delete the remote's row of ``stage`` at ``run_key``: no row."""
    bucket.client.delete_object(Bucket=bucket.name, Key=_row_key(stage, run_key))


def _helper_object_gone(bucket: buckets.S3Bucket, stage: str, run_key: str) -> None:
    """Delete the object of the output the remote's row of ``stage`` at ``run_key`` names: a miss
    other than no row (``object_missing``), after which the remote is read again."""
    body = bucket.client.get_object(Bucket=bucket.name, Key=_row_key(stage, run_key))["Body"]
    (output,) = json.loads(body.read())["output_hashes"]
    bucket.client.delete_object(
        Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, output["hash"])
    )


@pytest.mark.parametrize(
    ("spoil", "missed"),
    [
        pytest.param(_helper_row_kept, 0, id="hit"),
        pytest.param(_helper_row_gone, 0, id="no-row"),
        pytest.param(_helper_object_gone, 1, id="object-missing"),
    ],
)
def test_status_of_a_target_reads_each_row_its_targets_walk_read_once(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    spoil: Callable[[buckets.S3Bucket, str, str], None],
    missed: int,
) -> None:
    """Clone A pushed p/left's and p/right's rows; clone B has no lock, local row or cache, and
    the remote's row of p/left is a hit, gone, or names an object the remote lost. `pivot status
    p/left --remote-run-cache` reads p/left's row in its one walk, the run of p/left, which never
    reaches p/right, as `pivot repro p/left` reads p/left's row alone. A miss is named once."""
    bucket = seeds.pushed(monkeypatch, tmp_path, "pair").bucket
    url = bucket.remote.url
    pushed = _pushed_keys(bucket)
    spoil(bucket, "p/left", pushed["p/left"])
    with _clone(runner, tmp_path, url, _PAIR_PIPELINE):
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "p/left", "--remote-run-cache", "--json")

    assert restores._rows_read(calls) == [("p/left", pushed["p/left"])]
    assert len(_miss_lines(result.stderr)) == missed, result.stderr


# p/early and p/late each write their input upper-cased, one object, and neither reads the other's
# output; p/early comes first in the order
_SAME_BYTES_PAIR_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def early(text: str) -> str:
    return text.upper()


@stage
def late(text: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    early(text)
    late(text)
"""


def test_a_walk_takes_a_row_answer_through_its_own_model_of_the_cache(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, bucket: buckets.S3Bucket
) -> None:
    """Clone A pushed p/early's and p/late's rows, which name one object O; clone B has no lock,
    local row or cache. The walk of every stage reads p/early's row first, which foresees O's
    download, then p/late's, checked against the walk's own model of the cache: the run's read of
    p/late's row there finds O in the cache, so the walk foresees no download of O by p/late and
    records no remote index entry of it for p/late: O is downloaded, and indexed, once."""
    url = bucket.remote.url
    pushed = _pushed_clone(runner, tmp_path, url, _SAME_BYTES_PAIR_PIPELINE)
    (record,) = shared._lock_data(pushed, "p/late")["output_hashes"].values()
    with _clone(runner, tmp_path, url, _SAME_BYTES_PAIR_PIPELINE) as root:
        pipeline, _ = _loaded(root)
        _, everything = status.walk_decisions(
            pipeline, None, None, _ref(url), single_stage=False, force=False
        )

    downloads = {
        stage: (
            everything.effects[stage].objects,
            sorted(h for entries in everything.effects[stage].indexed for h in entries["hashes"]),
        )
        for stage in ("p/early", "p/late")
    }
    assert downloads == {"p/early": ([record["hash"]], [record["hash"]]), "p/late": ([], [])}
    assert {stage: _helper_outcome(everything.explanations[stage]) for stage in downloads} == {
        "p/early": "run_cache",
        "p/late": "run_cache",
    }


# p/a writes the directory data/p/a, holding the text of data/raw/lock.txt as t@x.lock; p/p reads
# it and data/raw/extra.txt and writes a directory listing y, over which p/t is mapped; p/l is
# mapped over p/names' directory, each instance reading data/p/t@x.yaml, the output p/t@x's lock
# names. An instance joins the run's order behind every mapped stage, so p/l@k comes after p/t
_WAITING_BEHIND_A_ROW_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def a(text: str) -> Annotated[dict[str, str], directory]:
    return {"t@x.lock": text}


@stage
def p(
    held: dict[str, str], extra: str
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"y.yaml": {"value": len(held) + len(extra)}}


@stage
def t(entry: dict[str, int]) -> dict[str, int]:
    return entry


@stage
def names(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def l(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    t(pipeline.map(p(a(pipeline.input("lock.txt", t=str)), pipeline.input("extra.txt", t=str))))
    l(
        pipeline.map(names(pipeline.input("names.yaml", t=dict[str, int]))),
        pipeline.input("seen", path="data/p/t@x.yaml", t=pathlib.Path),
    )
"""


def _helper_instance_lock_text(scratch: pathlib.Path) -> str:
    """The text of a lock of p/t@x, an instance of p/t, whose output is data/p/t@x.yaml."""
    identity = types.ArtifactIdentity("p/t@x", None)
    stage_lock = lock.StageLock("p/t@x", scratch)
    stage_lock.write(
        types.LockData(
            code_manifest={},
            params={},
            dep_hashes={},
            output_hashes={identity: types.FileHash(hash="0123456789abcdef", isexec=False)},
            output_paths={identity: "data/p/t@x.yaml"},
            instance_of="p/t",
        )
    )
    return stage_lock.path.read_text()


def _helper_objects_remote_only(pushed: pathlib.Path, root: pathlib.Path) -> None:
    """Clone B's cache holds none of clone A's objects: only a download of the run publishes
    them."""
    del pushed, root


def _helper_objects_local(pushed: pathlib.Path, root: pathlib.Path) -> None:
    """Clone B's cache holds every object clone A's does."""
    files = pathlib.Path(".pivot", "cache", "files")
    shutil.copytree(pushed / files, root / files, dirs_exist_ok=True)


@pytest.mark.parametrize(
    "objects",
    [
        pytest.param(_helper_objects_remote_only, id="remote-row"),
        pytest.param(_helper_objects_local, id="local-cache-control"),
    ],
)
def test_a_waiting_mapped_stages_instance_a_remote_rows_restore_holds_is_waited_on(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    objects: Callable[[pathlib.Path, pathlib.Path], None],
) -> None:
    """Clone A pushed every row; clone B has no lock or local row, and p/p's other input differs,
    so p/p runs and p/t waits on it. .pivot/stages/p/t@x.lock is a user's symlink to
    data/p/a/t@x.lock, which p/a's remote row restores: a lock of p/t@x, whose output is
    data/p/t@x.yaml, which p/l@k reads. The run restores p/a from its row, downloading its
    objects where the cache lacks them, so p/t@x is an existing instance whose removal at p/t's
    expansion can delete that path before p/l@k, behind p/t in the run's order, settles: p/l@k
    waits on p/t. The walk reads p/t@x's lock through a model of the cache that starts from its
    own, which holds that download, and decides p/l@k so; in the control the cache holds the
    objects already."""
    url = bucket.remote.url
    text = _helper_instance_lock_text(tmp_path / "scratch")
    pipeline_text = _WAITING_BEHIND_A_ROW_PIPELINE
    # p/t@x's output stands, as a run of p/t@x left it, so the run's start finds p/l's input
    files = {
        "data/raw/lock.txt": text,
        "data/raw/extra.txt": "a\n",
        "data/raw/names.yaml": "k: 1\n",
        "data/p/t@x.yaml": "value: 1\n",
    }
    pushed = _pushed_clone(runner, tmp_path, url, pipeline_text, files)
    other = {**files, "data/raw/extra.txt": "b\n"}
    with _clone(runner, tmp_path, url, pipeline_text, other) as root:
        objects(pushed, root)
        entry = lock.get_stages_dir(root / ".pivot") / "p" / "t@x.lock"
        entry.parent.mkdir(parents=True)
        entry.symlink_to(os.path.relpath(root / "data" / "p" / "a" / "t@x.lock", entry.parent))
        pipeline, _ = _loaded(root)
        _, walked = status.walk_decisions(
            pipeline, None, None, _ref(url), single_stage=False, force=False
        )

    assert [_helper_outcome(walked.explanations[stage]) for stage in ("p/a", "p/p")] == [
        "run_cache",
        "run",
    ]
    waiting = walked.explanations["p/l@k"]
    assert _helper_outcome(waiting) == "waits", waiting
    assert "waits_on" in waiting, waiting
    assert waiting["waits_on"] == ["p/t"]


# p/one writes one file, the object _ONE_OBJECT; its row is at _ONE_KEY
_ONE_OBJECT = "4" * 16
_ONE_KEY = "5" * 64
_ONE_ROW = json.dumps(
    {"run_id": "r", "output_hashes": [{"path": "p/one", "hash": _ONE_OBJECT, "isexec": False}]}
).encode()


def _helper_one_stage() -> skip.DecisionStage:
    """p/one, whose one output is a file."""
    return skip.DecisionStage(
        name="p/one",
        fingerprint={},
        params_instance=None,
        overrides=None,
        deps={},
        outs=[
            types.ArtifactRef(
                identity=types.ArtifactIdentity("p/one", None),
                format=loaders.Text(),
                python_type=str,
                tag=types.ArtifactTag.DATA,
            )
        ],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )


def _helper_readable(held: bool, hashes: list[str], concurrency: int) -> dict[str, batch.Held]:
    """A backend's ``bulk_readable`` whose answer for each object of ``hashes`` is ``held``."""
    del concurrency
    return dict.fromkeys(hashes, held)


def _helper_one_read(
    remote_reads: status.RemoteReads,
    cache_dir: pathlib.Path,
    held: list[str],
    view: workspace.Foreseen,
) -> tuple[str, list[str]]:
    """What a walk whose model of the cache at ``cache_dir`` holds ``held`` finds reading p/one's
    row through ``remote_reads`` (``status._WalkRows``, foreseeing the run's downloads through
    ``view``, its view of the workspace): ``hit`` or the miss's kind, and each object the run's
    read of the row downloads."""
    published = cache.Published(cache_dir)
    published.add_row(held, {})
    rows = status._WalkRows(
        remote_reads,
        cache_dir,
        jobs=1,
        listings={},
        effects={},
        published=published,
        prediction=view,
    )
    found, landed = rows.row(_helper_one_stage(), _ONE_KEY)
    assert found is not None
    return ("hit" if isinstance(found, run_cache.RowHit) else found.kind), landed


def _helper_one_remote(mocker: MockerFixture, remote_holds: bool) -> mock.Mock:
    """The remote of p/one's row, which holds the object it names where ``remote_holds``, opened
    by every read of the command (``protocol.open_remote``)."""
    remote = mocker.Mock(spec=storage.S3Remote)
    remote.get_run_cache_body = mocker.AsyncMock(return_value=_ONE_ROW)
    remote.bulk_readable = mocker.AsyncMock(
        side_effect=functools.partial(_helper_readable, remote_holds)
    )
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    return remote


@pytest.mark.parametrize(
    ("remote_holds", "first_held", "second_held", "expected"),
    [
        pytest.param(
            True,
            [_ONE_OBJECT],
            list[str](),
            [("hit", list[str]()), ("hit", [_ONE_OBJECT])],
            id="later-model-lacks-what-the-first-held",
        ),
        pytest.param(
            False,
            list[str](),
            [_ONE_OBJECT],
            [("object_missing", list[str]()), ("hit", list[str]())],
            id="later-model-holds-what-the-remote-lacks",
        ),
    ],
)
def test_each_walk_checks_a_row_against_its_own_model_through_the_commands_answers(  # noqa: PLR0913 - the fixtures beside the case
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    remote_holds: bool,
    first_held: list[str],
    second_held: list[str],
    expected: list[tuple[str, list[str]]],
) -> None:
    """Two walks of one command read p/one's row, which names one object O, through one record
    of the remote's answers (``status.RemoteReads``), as `pivot pull` walks again once it fetched
    the listings its first walk lacked (``WalkResult.settled``), each with its own model of the
    cache. Each checks the row against its own model: a walk whose model lacks the O the other's
    held foresees O's download, and one whose model holds an O the remote lacks finds the row a
    hit where the other found O missing. The remote is asked for the row once and about O
    once."""
    remote = _helper_one_remote(mocker, remote_holds)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)
    cache_dir = tmp_path / "files"
    cache_dir.mkdir()

    found = [
        _helper_one_read(remote_reads, cache_dir, held, workspace.Foreseen.empty())
        for held in (first_held, second_held)
    ]

    assert found == expected
    remote.get_run_cache_body.assert_awaited_once()
    remote.bulk_readable.assert_awaited_once()


def _helper_bit_set(prefix_dir: pathlib.Path) -> workspace.Foreseen:
    """The view of a walk whose run's chmod set the write bit of ``prefix_dir`` before."""
    return workspace.Foreseen.with_bits([prefix_dir])


def _helper_no_bit(prefix_dir: pathlib.Path) -> workspace.Foreseen:
    """The view of a walk whose run's writes set no write bit."""
    del prefix_dir
    return workspace.Foreseen.empty()


_STAGED_HIT = ("hit", [_ONE_OBJECT])
_STAGED_MISS = ("error", list[str]())


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
@pytest.mark.parametrize(
    ("views", "expected"),
    [
        pytest.param(
            (_helper_bit_set, _helper_no_bit), [_STAGED_HIT, _STAGED_MISS], id="bit-then-none"
        ),
        pytest.param(
            (_helper_no_bit, _helper_bit_set), [_STAGED_MISS, _STAGED_HIT], id="none-then-bit"
        ),
    ],
)
def test_each_walk_stages_a_rows_download_through_its_own_view(
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    views: tuple[Callable[[pathlib.Path], workspace.Foreseen], ...],
    expected: list[tuple[str, list[str]]],
) -> None:
    """Two walks of one command read p/one's row, which names one object O the remote holds,
    through one record of the remote's answers (``status.RemoteReads``), each lacking O in its
    model of the cache. O's prefix directory in the cache is read-only, and a chmod of one walk's
    run set its write bit (its view holds that bit): that walk's read stages O's download there
    and finds the row a hit; the other's staging meets EACCES, as its run's download does, so the
    row misses (``error``). Each stages through its own view, whatever the other found; the
    remote is asked for the row once and about O once."""
    remote = _helper_one_remote(mocker, remote_holds=True)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)
    cache_dir = tmp_path / "files"
    prefix_dir = cache.get_cache_path(cache_dir, _ONE_OBJECT).parent
    prefix_dir.mkdir(parents=True)
    prefix_dir.chmod(0o555)

    found = [_helper_one_read(remote_reads, cache_dir, [], view(prefix_dir)) for view in views]

    assert found == expected
    remote.get_run_cache_body.assert_awaited_once()
    remote.bulk_readable.assert_awaited_once()


@pytest.mark.parametrize(
    ("first_held", "second_held", "expected", "named"),
    [
        pytest.param(
            list[str](),
            [_ONE_OBJECT],
            [("object_missing", list[str]()), ("hit", list[str]())],
            1,
            id="the-first-walk-misses",
        ),
        pytest.param(
            [_ONE_OBJECT],
            list[str](),
            [("hit", list[str]()), ("object_missing", list[str]())],
            0,
            id="a-later-walk-misses",
        ),
    ],
)
def test_a_row_miss_is_named_by_the_first_walk_that_reads_the_row(  # noqa: PLR0913 - the fixtures beside the case
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    tmp_path: pathlib.Path,
    first_held: list[str],
    second_held: list[str],
    expected: list[tuple[str, list[str]]],
    named: int,
) -> None:
    """Two walks of one command read p/one's row, which names one object O the remote lacks,
    through one record of the remote's answers (``status.RemoteReads``), each with its own model
    of the cache. The miss is named where the first walk meets it, as the run that walk predicts
    names it; where only the later walk meets it, through a model that lacks the O the first
    walk's held, no walk names it, since that run found the row a hit."""
    _helper_one_remote(mocker, remote_holds=False)
    url = "s3://bucket/cache"
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", url), 1)
    cache_dir = tmp_path / "files"
    cache_dir.mkdir()

    found = [
        _helper_one_read(remote_reads, cache_dir, held, workspace.Foreseen.empty())
        for held in (first_held, second_held)
    ]

    line = _miss_line(
        url, "p/one", _ONE_KEY, f"the remote lacks the object {_ONE_OBJECT} that the row names"
    )
    assert found == expected
    assert [record.getMessage() for record in caplog.records] == [line] * named


def _helper_orphaned_cut(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """In a clone of ``_TREE_BESIDE_PIPELINE`` at ``root``: p/plan and p/cut committed over a, b
    and c (`pivot commit`, which runs nothing), then p/plan committed over a and b alone, so
    p/cut@c is orphaned; p/shout never ran."""
    orphan_removal._plan_files(root, ("a", "b", "c"))
    for key in ("a", "b", "c"):
        (root / "data" / "p" / f"cut@{key}.yaml").write_text("cut: 2\n")
    for target in ("p/plan", "p/cut"):
        _invoke(runner, "commit", target)
    orphan_removal._plan_files(root, ("a", "b"))
    _invoke(runner, "commit", "p/plan")


def test_status_reads_no_row_of_a_remote_its_walk_found_unreachable_for_its_orphan_report(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """p/cut@c is orphaned and p/shout never ran (``_helper_orphaned_cut``). The remote refuses
    every connection. `pivot status --remote-run-cache` reads p/shout's row once, which finds
    the remote unreachable. The orphan report comes from that one walk
    (``cli.status._left_by_the_run``), which sends the remote no other request, and it still
    names p/cut@c orphaned."""
    url = "s3://unreachable-bucket/cache"
    for name, value in {"AWS_ENDPOINT_URL": restores._REFUSED, **restores._AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    with _clone(runner, tmp_path, url, _TREE_BESIDE_PIPELINE) as root:
        _helper_orphaned_cut(runner, root)
        calls = _record(mocker, url)
        result = _invoke(runner, "status", "--remote-run-cache", "--json")

    assert [call.method for call in calls] == ["get_run_cache_body", "get_run_cache_entry"], calls
    assert [stage for stage, _ in restores._rows_read(calls)] == ["p/shout"]
    warnings = [line for line in result.stderr.splitlines() if "cannot be reached" in line]
    assert len(warnings) == 1, result.stderr
    rows = json.loads(result.stdout)["stages"]
    assert [row["name"] for row in rows if row["status"] == "orphaned"] == ["p/cut@c"], rows


def _helper_refused() -> exceptions.RemoteAccessDeniedError:
    """A row read the remote refuses (403): a miss other than no row, after which the remote is
    read again."""
    return exceptions.RemoteAccessDeniedError("Access denied reading the row")


def _helper_answer(
    answers: dict[str, list[bytes | None | exceptions.RemoteError]],
    _remote: storage.S3Remote,
    stage_name: str,
    _run_key: str,
) -> bytes | None:
    """A stub of ``S3Remote.get_run_cache_body``: the next of ``answers``' replies to a read of
    ``stage_name``'s row, raised where it is an error."""
    answer = answers[stage_name].pop(0)
    if isinstance(answer, exceptions.RemoteError):
        raise answer
    return answer


# ``_TREE_BESIDE_PIPELINE`` with p/whisper beside p/shout, reading in.txt too
_TREE_BESIDE_TWO_PIPELINE = """\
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


@stage
def whisper(text: str) -> str:
    return text.lower()


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
    text = pipeline.input("in.txt", t=str)
    shout(text)
    whisper(text)
"""


@pytest.mark.parametrize(
    ("pipeline", "targets", "answers", "named", "orphaned"),
    [
        pytest.param(
            _TREE_BESIDE_PIPELINE,
            (),
            {"p/shout": (_helper_refused(),)},
            ["p/shout"],
            ["p/cut@c"],
            id="one-row",
        ),
        pytest.param(
            _TREE_BESIDE_TWO_PIPELINE,
            (),
            {"p/shout": (_helper_refused(),), "p/whisper": (_helper_refused(),)},
            ["p/shout", "p/whisper"],
            ["p/cut@c"],
            id="two-rows",
        ),
        pytest.param(
            _TREE_BESIDE_TWO_PIPELINE,
            ("p/shout",),
            {"p/shout": (_helper_refused(),)},
            ["p/shout"],
            [],
            id="a-target-whose-run-reaches-neither-p-whisper-nor-p-cut",
        ),
    ],
)
def test_status_names_a_row_miss_of_its_orphan_reports_walk_once(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    pipeline: str,
    targets: tuple[str, ...],
    answers: dict[str, tuple[bytes | None | exceptions.RemoteError, ...]],
    named: list[str],
    orphaned: list[str],
) -> None:
    """p/cut@c is orphaned, and each stage of ``answers`` never ran (``_helper_orphaned_cut``).
    `pivot status --remote-run-cache` of ``targets`` walks the run of ``targets`` once, from which
    its orphan report comes too. The remote refuses each row read, and the command reads each row
    that run reads once: with the target p/shout, not p/whisper's, outside its closure, which
    `pivot repro p/shout` never reads either. The command names each refusal once. The orphan
    report names p/cut@c where the run of ``targets`` removes it: a run of every stage expands
    p/cut and removes p/cut@c; a run of p/shout never reaches p/cut."""
    url = "s3://row-bucket/cache"
    for name, value in {"AWS_ENDPOINT_URL": restores._REFUSED, **restores._AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    replies = {stage: list(answer) for stage, answer in answers.items()}
    with _clone(runner, tmp_path, url, pipeline) as root:
        _helper_orphaned_cut(runner, root)
        body = mocker.patch.object(
            storage.S3Remote,
            "get_run_cache_body",
            autospec=True,
            side_effect=functools.partial(_helper_answer, replies),
        )
        result = _invoke(runner, "status", *targets, "--remote-run-cache", "--json")

    read = [call.args[1] for call in body.call_args_list]
    assert sorted(read) == sorted(stage for stage, answer in answers.items() for _ in answer)
    run_keys = {call.args[1]: call.args[2] for call in body.call_args_list}
    detail = run_cache.request_miss(_helper_refused()).detail
    lines = sorted(_miss_line(url, stage, run_keys[stage], detail) for stage in named)
    assert sorted(_miss_lines(result.stderr)) == lines, result.stderr
    rows = json.loads(result.stdout)["stages"]
    assert [row["name"] for row in rows if row["status"] == "orphaned"] == orphaned, rows


# p/early reads in.txt alone and never ran; p/use reads p/first's output and the directory tree;
# p/also reads them too and never ran; p/zlater reads in.txt alone, last in the order
_LINKED_INPUT_BESIDE_PIPELINE = """\
import pathlib

from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text


@stage
def early(text: str) -> str:
    return text.upper()


@stage
def use(first: str, tree: pathlib.Path) -> str:
    return first + "".join(sorted(path.name for path in tree.iterdir()))


@stage
def also(first: str, tree: pathlib.Path) -> str:
    return first + str(len(list(tree.iterdir())))


@stage
def zlater(text: str) -> str:
    return text.lower()


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    tree = pipeline.input("tree", t=pathlib.Path)
    done = first(text)
    early(text)
    use(done, tree)
    also(done, tree)
    zlater(text)
"""


@contextlib.contextmanager
def _helper_linked_beside(
    seeds: _Seeds, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> Iterator[tuple[pathlib.Path, str]]:
    """A copy of the clone of the seed ``linked`` (``_seed_linked``), the working directory while
    it is open, and its remote's URL."""
    seed = seeds.pushed(monkeypatch, tmp_path, "linked")
    with _inside(seed.root) as root:
        yield root, seed.bucket.remote.url


@pytest.mark.parametrize(
    ("error_type", "batches", "unreachable"),
    [
        pytest.param(
            exceptions.RemoteUnreachableError, [["1" * 16, "2" * 16]], True, id="unreachable"
        ),
        pytest.param(
            exceptions.RemoteAccessDeniedError,
            [["1" * 16, "2" * 16], ["3" * 16]],
            False,
            id="refused",
        ),
    ],
)
def test_a_size_batch_failure_does_not_blame_the_first_object(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    error_type: type[exceptions.RemoteError],
    batches: list[list[str]],
    unreachable: bool,
) -> None:
    """A size batch that fails before it asks for any object (its client cannot start, say)
    names the backend's failure once, never the first object it asked for. One that finds the
    remote unreachable stops every later read of that remote, a size read of another object
    included; a refusal is that batch's alone, so a later size read of another object asks the
    remote again, and is named again."""
    first, failed, later = "1" * 16, "2" * 16, "3" * 16
    remote = mocker.Mock(spec=storage.S3Remote)
    remote.object_sizes = mocker.AsyncMock(
        side_effect=error_type(f"metadata lookup failed for {failed}")
    )
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)

    sized = status._object_sizes(remote_reads, [first, failed])
    repeated = status._object_sizes(remote_reads, [first, failed, later])

    assert sized == {first: None, failed: None}
    assert repeated == {first: None, failed: None, later: None}
    assert remote.object_sizes.await_args_list == [mocker.call(asked, 1) for asked in batches]
    assert remote_reads.unreachable.is_set() is unreachable
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == len(batches), warnings
    assert all(failed in warning and first not in warning for warning in warnings), warnings
    assert [("reads no more run-cache rows" in warning) for warning in warnings] == [
        unreachable
    ] * len(batches), warnings


def test_one_objects_failed_size_read_leaves_the_others_sized_and_the_remote_readable(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """One size batch asks S3 for objects X and Y; S3 refuses X's HEAD (403) and answers Y's. Y
    keeps its size, X is left unsized, and one failure names X alone: a refusal is that object's
    own, so the remote stays readable. A second read of both asks the remote nothing."""
    refused, answered = "1" * 16, "2" * 16
    remote = storage.S3Remote("s3://bucket/cache")
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(
        side_effect=functools.partial(
            test_s3_remote._helper_head_refusing, keys.hash_to_key(remote.prefix, refused)
        )
    )
    test_s3_remote._helper_patch_s3_client(mocker, remote, client)
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)

    sized = status._object_sizes(remote_reads, [refused, answered])
    again = status._object_sizes(remote_reads, [refused, answered])

    assert sized == again == {refused: None, answered: 12}
    assert client.head_object.await_count == 2, "each object is asked once"
    assert not remote_reads.unreachable.is_set()
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert refused in warnings[0], warnings
    assert answered not in warnings[0], warnings
    assert "reads no more run-cache rows" not in warnings[0], warnings


def test_a_size_batch_that_finds_the_remote_unreachable_names_it_once(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """One size batch asks S3 for objects X and Y, and no connection to S3 can be made for
    either: both are left unsized, and the remote is named once, as unreachable, from X's
    failure, as the run reads no row of it after its first such failure. A later size read of
    another object asks the remote nothing."""
    first, second, later = "1" * 16, "2" * 16, "3" * 16
    remote = storage.S3Remote("s3://bucket/cache")
    client = mocker.AsyncMock()
    client.head_object = mocker.AsyncMock(
        side_effect=botocore_exc.EndpointConnectionError(endpoint_url="http://127.0.0.1:9/b/files")
    )
    test_s3_remote._helper_patch_s3_client(mocker, remote, client)
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)

    sized = status._object_sizes(remote_reads, [first, second])
    later_sized = status._object_sizes(remote_reads, [later])

    assert (sized, later_sized) == ({first: None, second: None}, {later: None})
    assert client.head_object.await_count == 2, "the later read asks nothing"
    assert remote_reads.unreachable.is_set()
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert first in warnings[0], warnings
    assert second not in warnings[0], warnings
    assert "reads no more run-cache rows" in warnings[0], warnings


def _helper_sizes_failing(
    error: exceptions.RemoteError, hashes: list[str], concurrency: int
) -> tuple[list[types.TransferResult], dict[str, int | None]]:
    """A backend's size read (``RemoteStorage.object_sizes``) whose request for each object of
    ``hashes`` raised ``error``: each object's failed result, as the backend reports it
    (``batch._failed``), and no size."""
    del concurrency
    return [batch._failed(content_hash, error) for content_hash in hashes], {}


# The object the walk's byte read asks for, its bytes, and another object a size read asks for
_READ_KEY = "1" * 16
_READ_BYTES = b"path: out\n"
_SIZED_KEY = "2" * 16
# A backend's answer to a size read of _SIZED_KEY alone: its request succeeded, 3 bytes
_SIZED_ANSWER = ([types.TransferResult(hash=_SIZED_KEY, success=True)], {_SIZED_KEY: 3})


async def _helper_read_the_object(
    readings: dict[str, keys.Reading[bytes]], concurrency: int
) -> tuple[list[types.TransferResult], dict[str, bytes]]:
    """A backend's read of one object into memory whose bytes come whole
    (``RemoteStorage.read_batch``)."""
    del concurrency
    ((key, reading),) = readings.items()
    reading.start()
    reading.received(_READ_BYTES)
    return [types.TransferResult(hash=key, success=True)], {key: reading.result()}


@pytest.mark.parametrize(
    ("answer", "expected", "unreachable", "warned"),
    [
        pytest.param(
            _helper_read_the_object,
            (_READ_BYTES, _READ_BYTES, {_SIZED_KEY: 3}),
            False,
            [],
            id="no-failure",
        ),
        pytest.param(
            exceptions.RemoteUnreachableError("cannot read the object"),
            (None, None, {_SIZED_KEY: None}),
            True,
            [True],
            id="raises-unreachable",
        ),
        pytest.param(
            [
                (
                    [
                        types.TransferResult(
                            hash=_READ_KEY,
                            success=False,
                            error="cannot read the object",
                            connection_failed=True,
                        )
                    ],
                    dict[str, bytes](),
                )
            ],
            (None, None, {_SIZED_KEY: None}),
            True,
            [True],
            id="reports-connection-failed",
        ),
        pytest.param(
            exceptions.RemoteConnectionError("cannot read the object"),
            (None, None, {_SIZED_KEY: 3}),
            False,
            [False],
            id="raises-request-failed",
        ),
        pytest.param(
            [
                (
                    [
                        types.TransferResult(
                            hash=_READ_KEY, success=False, error="cannot read the object"
                        )
                    ],
                    dict[str, bytes](),
                )
            ],
            (None, None, {_SIZED_KEY: 3}),
            False,
            [False],
            id="reports-error",
        ),
    ],
)
def test_the_walks_byte_read_reads_an_object_once_and_names_a_failure_once(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    answer: object,
    expected: tuple[bytes | None, bytes | None, dict[str, int | None]],
    unreachable: bool,
    warned: list[bool],
) -> None:
    """The walk reads a linked ``.pvt``'s object from the remote once per command, whatever the
    read meets. A failed read, whether the request raises or the batch reports the object's
    failure as a backend does, gives no bytes and is named once with the backend's error. One
    that found the remote unreachable (``RemoteUnreachableError``, ``connection_failed``) stops
    every later read of that remote, a size read included; any other is that object's alone, and
    the size read of another object is still made and answered."""
    remote = mocker.Mock(spec=storage.S3Remote)
    remote.read_batch = mocker.AsyncMock(side_effect=answer)
    remote.object_sizes = mocker.AsyncMock(return_value=_SIZED_ANSWER)
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)

    first = status._object_bytes(remote_reads, _READ_KEY)
    again = status._object_bytes(remote_reads, _READ_KEY)
    sized = status._object_sizes(remote_reads, [_SIZED_KEY])

    assert (first, again, sized) == expected
    remote.read_batch.assert_awaited_once()
    assert remote_reads.unreachable.is_set() is unreachable
    warnings = [record.getMessage() for record in caplog.records]
    assert [("reads no more run-cache rows" in warning) for warning in warnings] == warned
    assert all(
        f"could not read object {_READ_KEY}: cannot read the object" in warning
        for warning in warnings
    ), warnings


def test_a_byte_read_that_brings_no_bytes_is_that_objects_failure_alone(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """The batch reports no failure and brings no bytes for the object: the walk gives none,
    reads it once and names that read's failure once, and the remote stays readable, so the size
    read of another object is still made and answered."""
    remote = mocker.Mock(spec=storage.S3Remote)
    remote.read_batch = mocker.AsyncMock(return_value=([], dict[str, bytes]()))
    remote.object_sizes = mocker.AsyncMock(return_value=_SIZED_ANSWER)
    mocker.patch("pivot.remote.protocol.open_remote", return_value=remote)
    remote_reads = status.RemoteReads.of(run_cache.RemoteRef("origin", "s3://bucket/cache"), 1)

    first = status._object_bytes(remote_reads, _READ_KEY)
    again = status._object_bytes(remote_reads, _READ_KEY)
    sized = status._object_sizes(remote_reads, [_SIZED_KEY])

    assert (first, again, sized) == (None, None, {_SIZED_KEY: 3})
    remote.read_batch.assert_awaited_once()
    assert not remote_reads.unreachable.is_set()
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert _READ_KEY in warnings[0], warnings


@pytest.mark.parametrize(
    ("error_type", "detail", "ends_reads"),
    [
        pytest.param(
            exceptions.RemoteUnreachableError, "cannot reach the remote", True, id="unreachable"
        ),
        pytest.param(
            exceptions.RemoteConnectionError,
            "cannot read object metadata",
            False,
            id="request-failed",
        ),
    ],
)
def test_a_failed_size_read_keeps_earlier_hits_and_ends_the_remote_reads_only_when_unreachable(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    error_type: type[exceptions.RemoteError],
    detail: str,
    ends_reads: bool,
) -> None:
    """A metadata request cannot size p/use's link after p/first's row already succeeded. The
    failure is named once, as a failed size read and not as a miss of the retained hit. A request
    that found the remote unreachable ends the walk's reads of that remote, so it reads no later
    row (p/zlater's), as the run reads none after such a failure; any other failure is that
    object's alone, and the walk still reads p/zlater's row."""
    with _helper_linked_beside(seeds, monkeypatch, tmp_path):
        mocker.patch.object(
            storage.S3Remote,
            "object_sizes",
            side_effect=functools.partial(_helper_sizes_failing, error_type(detail)),
        )
        looked_up = mocker.spy(run_cache, "lookup_row")
        shown = _invoke(runner, "status", "--remote-run-cache", "--json")

    read_stages = [call.args[1] for call in looked_up.call_args_list]
    assert "p/first" in read_stages
    assert ("p/zlater" not in read_stages) is ends_reads, read_stages
    outcomes = {row["name"]: row["outcome"] for row in json.loads(shown.stdout)["stages"]}
    assert outcomes["p/first"] == "run_cache", outcomes
    failures = [line for line in shown.stderr.splitlines() if detail in line]
    assert len(failures) == 1, shown.stderr
    assert "size" in failures[0]
    assert "remote run cache miss" not in failures[0]
    assert "stage runs" not in failures[0]
    assert ("reads no more run-cache rows" in failures[0]) is ends_reads


@pytest.mark.parametrize("target", ["p/first", "p/also"])
def test_a_size_failure_is_named_once_by_the_walk_of_status_that_meets_it(  # noqa: PLR0913 - the fixtures beside the case
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
    target: str,
) -> None:
    """`pivot status <target>` walks the run of the target alone. That run restores p/first from
    its remote row, downloading p/first's object, which the cache lost (``_seed_linked``); the
    walk, which downloads nothing, asks the remote for that object's size in its place, once
    (p/also's closure sizes p/use's link, the same object, from that read), meets the failure,
    and stderr names it once, as that object's alone: the line does not end the remote's reads.
    The run of the target, made once the size read works again, restores p/first from the row,
    and its lock records that object."""
    with _helper_linked_beside(seeds, monkeypatch, tmp_path) as (root, _):
        sized = mocker.patch.object(
            storage.S3Remote,
            "object_sizes",
            side_effect=functools.partial(
                _helper_sizes_failing,
                exceptions.RemoteConnectionError("cannot read object metadata"),
            ),
        )
        shown = _invoke(runner, "status", target, "--remote-run-cache")
        asked = [sorted(call.args[0]) for call in sized.call_args_list]
        mocker.stop(sized)
        ran = _invoke(runner, "repro", target, "--remote-run-cache", "--jsonl")
        downloaded = shared._output_hashes(root, "p/first")

    assert helpers.completed_stages(ran.stdout)["p/first"]["outcome"] == "run_cache", ran.stdout
    assert asked == [sorted(downloaded)]
    failures = [line for line in shown.stderr.splitlines() if "cannot read object metadata" in line]
    assert len(failures) == 1, shown.stderr
    assert "reads no more run-cache rows" not in failures[0]


# p/a writes its input's text as a file; p/b writes a directory, as
# ``test_published_ownership``'s p/b does; p/c, which reads neither, comes last in the order
_DAMAGED_BESIDE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(text: str) -> str:
    return text


@stage
def b(tree: dict[str, str]) -> Annotated[dict[str, str], directory]:
    return tree


@stage
def c(text: str) -> str:
    return text.lower()


with Pipeline("p") as pipeline:
    a(pipeline.input("a.txt", t=str))
    b(pipeline.input("b.yaml", t=dict[str, str]))
    c(pipeline.input("c.txt", t=str))
"""


def test_a_damaged_object_an_earlier_row_names_leaves_a_later_row_readable(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    request: pytest.FixtureRequest,
) -> None:
    """p/a's remote row names its object K, whose bytes on the remote no longer hash to K; p/b's
    output is missing and its sidecar `data/p/b.pvt` is a symlink to K in the cache, which lacks
    K; p/c has no lock and a usable remote row. With one worker, the run's download of K fails
    its hash check, an error miss, so p/a runs, and p/c is restored from its row. A prediction
    confirms K without reading its bytes, so it may foresee p/a restored (the one difference the
    skip decision allows), and then reads K's bytes for p/b's sidecar: that read fails its hash
    check too, which is K's failure alone and leaves the remote readable. Each prediction the
    test reads (``_PARTS``) then reads p/c's row and decides p/c as the run does."""
    url = bucket.remote.url
    files = {
        "data/raw/a.txt": "path: other.txt\nhash: 0123456789abcdef\nsize: 1\n",
        "data/raw/b.yaml": yaml.safe_dump({"value.txt": "v\n"}),
        "data/raw/c.txt": "C\n",
    }
    with _clone(runner, tmp_path, url, _DAMAGED_BESIDE_PIPELINE, files) as root:
        _helper_config(root, url, cache={"checkout_mode": ["copy"]})
        _invoke(runner, "repro", "--push")
        objects = root / ".pivot" / "cache" / "files"
        ((damaged, a_path),) = _helper_outputs(root, "p/a").values()
        ((_, c_path),) = _helper_outputs(root, "p/c").values()
        a_path.unlink()
        shared._stage_lock_path(root, "p/a").unlink()
        cache.get_cache_path(objects, damaged).unlink()
        bucket.client.put_object(
            Bucket=bucket.name, Key=keys.hash_to_key(shared._PREFIX, damaged), Body=b"damaged\n"
        )
        output = root / "data" / "p" / "b"
        shutil.rmtree(output)
        output.with_name("b.pvt").symlink_to(cache.get_cache_path(objects, damaged))
        c_path.unlink()
        shared._stage_lock_path(root, "p/c").unlink()
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        surfaces = _surfaces(request)
        shown = dict[str, dict[str, tuple[object, ...]]]()
        if "status_json" in surfaces:
            shown["status_json"] = {
                row["name"]: (row["outcome"], row["run_key"]) for row in _walk_rows(runner)
            }
        predicted, ran = _helper_every_outcome(runner, root, surfaces=surfaces)

    assert ran["p/a"][0] == "run", ran
    assert ran["p/c"][0] == "run_cache", ran
    read = {**shown, **predicted}
    assert {surface: decided.get("p/c") for surface, decided in read.items()} == dict.fromkeys(
        read, ran["p/c"]
    )


def _helper_cache_walk(
    pipeline: PipelineLike,
    all_stages: dict[str, RegistryStageInfo],
    url: str,
    order: list[str],
    known: status.WalkResult | None,
) -> status.WalkResult:
    """``status.walk_run_cache`` of ``order`` over the remote at ``url``, keeping ``known``."""
    return status.walk_run_cache(
        order,
        all_stages,
        pipeline,
        _ref(url),
        stage_dag=_stage_dag(all_stages),
        force=False,
        known=known,
    )


def test_a_later_walk_takes_on_the_earlier_walks_size_read_and_its_unreachable_finding(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    seeds: _Seeds,
) -> None:
    """A later walk of a command takes on the reads of the remote of the earlier walk whose
    decisions it keeps (``walk_run_cache``'s ``known``, as `pivot pull` walks again once it
    fetched the listings it lacked). Sizes: the first walk (p/also's closure) reads p/first's
    row and sizes p/first's object from the remote for p/also; the later walk of every stage
    sizes p/use's link from that read, which asks the remote once in all. An unreachable
    finding: where the first walk's size read finds the remote unreachable, the later walk reads
    no row (neither p/early's nor p/zlater's)."""
    with _helper_linked_beside(seeds, monkeypatch, tmp_path) as (root, url):
        sized = mocker.spy(storage.S3Remote, "object_sizes")
        pipeline, all_stages = _loaded(root)
        stage_dag = _stage_dag(all_stages)
        closure = engine_graph.get_execution_order(stage_dag, ["p/also"])
        every = engine_graph.get_execution_order(stage_dag)
        walked = _helper_cache_walk(pipeline, all_stages, url, closure, None)
        _helper_cache_walk(pipeline, all_stages, url, every, walked.settled())
        asked = sized.call_count
        mocker.patch.object(
            storage.S3Remote,
            "object_sizes",
            side_effect=functools.partial(
                _helper_sizes_failing, exceptions.RemoteUnreachableError("cannot reach the remote")
            ),
        )
        unreached = _helper_cache_walk(pipeline, all_stages, url, closure, None)
        bodies = mocker.spy(storage.S3Remote, "get_run_cache_body")
        _helper_cache_walk(pipeline, all_stages, url, every, unreached.settled())
        read_after = [call.args[1] for call in bodies.call_args_list]

    assert asked == 1
    assert read_after == []
