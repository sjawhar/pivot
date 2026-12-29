"""A stage restored from a run-cache row on the remote, and a stage's row pushed there: the
in-process rows of Table A (A1-A20, A22, A24, A26, A27, A29) and Table B (``run_cache.push_row``: B1,
B2, B4-B8, B12, B24-B26, B28-B35, B37, B38).

Most tests settle a stage in this process, then run a worker only when its decision says run.
The settle receives the run's remote explicitly. A clone
runs the stage, and the test puts on the remote what a push of that run sends: each object the
run's row names (``upload_file``), then the row's bytes at the stage's 64-hex run key
(``put_run_cache_entry``). Clone B, at another path and depth, holds the stage's input and no
lock, cache object or state unless the test gives it one. Each stage function adds a line to
``stage-runs.log`` in its project, so a test sees whether it ran and which output files were
there when it started. ``_record`` records every call a remote backend receives from then on,
the worker's included, so a test sees which rows were read and which objects were downloaded.

A15 and A22 run `pivot repro` (``CliRunner``) on the chain project of
``test_shared_run_cache``; a spy on ``settle.settle_stage`` gives the remote each stage read and
its decision. A27 and A29 run `pivot repro` (``CliRunner``) on
projects of their own, and their remote's server records each request it receives, the worker
processes' included.

The remote is a fresh bucket on moto (S3) or on fake-gcs-server (GCS, which needs Docker: skipped
without it, run in CI). A14-A16, A27 and A29 need no bucket: their remote refuses, fails or cannot
be reached.

A push test runs the stage in clone A (and, for a row another clone pushed first, in clone B), then
pushes its row as `pivot push --remote-run-cache` and `pivot repro --push` do, with
``_record`` logging every backend call in order. A test that has another writer change the row
between two of the push's calls does it from a hook on the row read, with the backend's own
client, so the push's own calls alone are recorded. ``_track_load`` counts the requests in flight
at once, for the pushes of many stages, which share ``remote.jobs`` (``run_cache.push_slots``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import functools
import inspect
import json
import os
import pathlib
import re
import shutil
import socket
import struct
import tempfile
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import aioboto3
import aiohttp
import anyio
import pytest
import yaml
from gcloud.aio import storage as gcloud_storage

import pivot
from pivot import api, cli, config, discovery, exceptions, loaders, run_history, skip, types
from pivot.engine import engine as engine_mod
from pivot.engine import sources
from pivot.engine.types import EngineState
from pivot.executor import settle, worker
from pivot.remote import batch, blobs, gcs, keys, protocol, run_cache, storage
from pivot.storage import artifact_lock, cache, disk, listing, lock, naming, state, workspace
from tests import conftest, helpers, test_reads
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_gcs_remote
from tests.remote import test_run_cache_rows as rows

if TYPE_CHECKING:
    import multiprocessing as mp
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping

    import click.testing
    from anyio.streams.memory import MemoryObjectSendStream
    from pytest_mock import MockerFixture, MockType

    from pivot.engine.types import InputEvent, OutputEvent

type _Remote = storage.S3Remote | gcs.GCSRemote

_STAGE = helpers.WORKER_STAGE
# A second stage of the same pipeline, for two stages that restore one object
_TWIN = "skip/twin"
# The name every project here gives its remote
_REMOTE = "origin"
# What a stage restored from a remote row reports
_REMOTE_HIT = (types.StageStatus.CACHED, "remote run cache")
# What a stage reports when it runs with no lock
_FIRST_RUN = (types.StageStatus.RAN, "No previous run")
# The run id a row restored from the remote is filed with
_REMOTE_RUN_ID = "__remote__"
# How a miss other than an unreachable remote ends, and how an unreachable remote's ends
_MISS_TAIL = ". The stage runs."
_UNREACHABLE_TAIL = ". Pivot reads no more run-cache rows from it in this run; each stage runs."
# Text of an HTTP client's exception, which no message may hold
_CLIENT_TEXTS = ("Traceback", "botocore", "aiohttp", "ClientError", "RequestInfo")
# A local port nothing listens on: a connection to it is refused at once
_REFUSED = "http://127.0.0.1:9"
_AWS_KEYS = {
    "AWS_ACCESS_KEY_ID": "x",
    "AWS_SECRET_ACCESS_KEY": "x",
    "AWS_DEFAULT_REGION": "us-east-1",
}
# Each stage function adds a line to this file in its project
_RUNS = "stage-runs.log"


# =============================================================================
# The stages
# =============================================================================


def _log_run() -> None:
    """Add a line to the run log of the project the stage runs in (a worker's working
    directory): the files under ``data/`` when the stage function started, so a restore that
    wrote outputs before the function ran shows."""
    data = pathlib.Path("data")
    present = sorted(
        path.relative_to(data).as_posix() for path in data.rglob("*") if path.is_file()
    )
    with open(_RUNS, "a") as log:
        log.write(",".join(present) + "\n")


def _shout(data: str) -> str:
    _log_run()
    return data.upper()


def _both(data: str) -> dict[str, str]:
    _log_run()
    return {"upper": data.upper(), "lower": data.lower()}


def _tree(data: str) -> dict[str, str]:
    _log_run()
    return {"a.txt": data.upper(), "sub/b.txt": data.lower()}


def _pinned(data: str) -> str:
    _log_run()
    return pivot.read_by_hash(data.strip()).read_text().upper()


def _fixed() -> str:
    _log_run()
    return "FIXED"


def _scored(data: str) -> dict[str, str]:
    _log_run()
    return {"table": data.upper(), "score": "accuracy: 1\n"}


def _count(data: str, previous: dict[str, int]) -> dict[str, int]:
    _log_run()
    return {"count": previous.get("count", 0) + 1}


class _Stage(NamedTuple):
    """A stage of pipeline ``skip``: its function and its outputs. It reads the project's
    ``raw.txt`` as ``data`` unless ``deps`` says otherwise, and its own last output as
    ``previous`` when ``incremental_inputs`` names it."""

    func: Callable[..., object]
    outs: list[types.ArtifactRef]
    deps: dict[str, types.ArtifactRef] | None = None
    incremental_inputs: dict[str, types.ArtifactIdentity] | None = None


_COUNTED_OUT = helpers.artifact_ref(
    _STAGE, tag=types.ArtifactTag.INCREMENTAL, loader=loaders.JSON[dict[str, int]]()
)

# One file output
_SHOUT = _Stage(_shout, [helpers.artifact_ref(_STAGE)])
# Two file outputs
_BOTH = _Stage(
    _both, [helpers.artifact_ref(_STAGE, "upper"), helpers.artifact_ref(_STAGE, "lower")]
)
# One directory output holding two files
_TREE = _Stage(_tree, [helpers.artifact_ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)])
# One file output, made from the object whose hash raw.txt holds (`pivot.read_by_hash`)
_PINNED = _Stage(_pinned, [helpers.artifact_ref(_STAGE)])
# One file output and no dependency
_FIXED = _Stage(_fixed, [helpers.artifact_ref(_STAGE)], deps={})
# A file output and a metric output
_SCORED = _Stage(
    _scored,
    [
        helpers.artifact_ref(_STAGE, "table"),
        helpers.artifact_ref(_STAGE, "score", tag=types.ArtifactTag.METRIC),
    ],
)
# An incremental output, which each run continues from
_COUNTED = _Stage(_count, [_COUNTED_OUT], incremental_inputs={"previous": _COUNTED_OUT.identity})


def _stamped(data: str) -> str:
    _log_run()
    return data.upper() + uuid.uuid4().hex


def _stamped_tree(data: str) -> dict[str, str]:
    _log_run()
    return {"a.txt": data.upper() + uuid.uuid4().hex, "sub/b.txt": data.lower()}


def _stamped_two_trees(data: str) -> dict[str, dict[str, str]]:
    _log_run()
    return {
        "left": {"a.txt": data.upper() + uuid.uuid4().hex},
        "right": {"b.txt": data.lower() + uuid.uuid4().hex},
    }


def _wide(data: str) -> dict[str, str]:
    _log_run()
    return {f"f{index:02d}.txt": f"file {index}\n" for index in range(int(data))}


# One file output whose bytes differ on each run (a fresh random token ends them)
_STAMPED = _Stage(_stamped, [helpers.artifact_ref(_STAGE)])
# One directory output whose a.txt differs on each run, and whose sub/b.txt does not
_STAMPED_TREE = _Stage(
    _stamped_tree, [helpers.artifact_ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)]
)
# Two directory outputs whose bytes differ on each run
_STAMPED_TWO_TREES = _Stage(
    _stamped_two_trees,
    [
        helpers.artifact_ref(_STAGE, "left", tag=types.ArtifactTag.DIRECTORY),
        helpers.artifact_ref(_STAGE, "right", tag=types.ArtifactTag.DIRECTORY),
    ],
)
# One directory output of as many files as raw.txt says
_WIDE = _Stage(_wide, [helpers.artifact_ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)])


# =============================================================================
# The remote
# =============================================================================


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> _Remote:
    """A remote under ``test-prefix/`` of a fresh bucket: S3 on moto, or GCS on fake-gcs-server
    (skipped without Docker). The environment reaches it too, for the worker processes a
    `pivot repro` in this process starts."""
    return open_test_remote(request, request.param)


def open_test_remote(request: pytest.FixtureRequest, kind: str) -> _Remote:
    """The ``remote`` fixture's remote of ``kind`` (``s3`` or ``gcs``), made as ``tests/remote``'s
    ``s3_remote`` and ``gcs_remote`` make theirs, for a module outside ``tests/remote`` that
    parametrizes its own."""
    if kind == "gcs":
        gcs_bucket: str = request.getfixturevalue("gcs_bucket")
        return gcs.GCSRemote(f"gs://{gcs_bucket}/test-prefix/")
    monkeypatch: pytest.MonkeyPatch = request.getfixturevalue("monkeypatch")
    moto_services: dict[str, str] = request.getfixturevalue("moto_services")
    for name, value in {"AWS_ENDPOINT_URL": moto_services["s3"], **_AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    moto_s3_bucket: str = request.getfixturevalue("moto_s3_bucket")
    return storage.S3Remote(f"s3://{moto_s3_bucket}/test-prefix/")


def _ref(remote: _Remote) -> run_cache.RemoteRef:
    """``remote`` as a run names it to its workers."""
    return run_cache.RemoteRef(_REMOTE, remote.url)


class _Call(NamedTuple):
    """One call of a method of a remote backend."""

    method: str
    arguments: dict[str, Any]  # by parameter name, ``self`` left out


def _recorded(
    name: str, method: Callable[..., Awaitable[object]], calls: list[_Call]
) -> Callable[..., Awaitable[object]]:
    signature = inspect.signature(method)

    @functools.wraps(method)
    async def recorded(*args: object, **kwargs: object) -> object:
        arguments = dict(signature.bind(*args, **kwargs).arguments)
        del arguments["self"]
        calls.append(_Call(name, arguments))
        return await method(*args, **kwargs)

    return recorded


def _record(mocker: MockerFixture, remote: _Remote) -> list[_Call]:
    """Record, from now on and in call order, every call of a public coroutine method of the
    backend class of ``remote``. A worker opens a remote of its own for the same URL, an
    instance of that class, so its calls are recorded too."""
    calls = list[_Call]()
    backend = type(remote)
    for name, method in inspect.getmembers(backend, inspect.iscoroutinefunction):
        if not name.startswith("_"):
            mocker.patch.object(backend, name, _recorded(name, method, calls))
    return calls


@dataclasses.dataclass
class _Load:
    """What ``_track_load`` saw of a backend's calls. A call that takes a ``concurrency`` makes
    at most that many requests at once; any other call makes one."""

    requests: int = 0  # the requests in flight now
    peak: int = 0  # the most requests in flight at once
    held: int = 0  # the calls of the held method in flight now
    peak_held: int = 0  # the most calls of the held method in flight at once


# How long ``_track_load`` holds a call of its held method for another to start beside it
_HOLD_SECONDS = 10.0


def _loaded(
    method: Callable[..., Awaitable[object]], load: _Load, together: asyncio.Event | None
) -> Callable[..., Awaitable[object]]:
    signature = inspect.signature(method)

    @functools.wraps(method)
    async def loaded(*args: object, **kwargs: object) -> object:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        weight: int = bound.arguments.get("concurrency", 1)
        load.requests += weight
        load.peak = max(load.peak, load.requests)
        try:
            if together is None:
                return await method(*args, **kwargs)
            load.held += 1
            load.peak_held = max(load.peak_held, load.held)
            if load.held > 1:
                together.set()
            try:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(together.wait(), _HOLD_SECONDS)
                return await method(*args, **kwargs)
            finally:
                load.held -= 1
        finally:
            load.requests -= weight

    return loaded


def _track_load(mocker: MockerFixture, remote: _Remote, held: str) -> _Load:
    """Count, from now on, the requests in flight on the backend class of ``remote`` (``_Load``)
    for every call of a public coroutine method. Until two calls of its method ``held`` are in
    flight at once, each such call waits for that, at most ``_HOLD_SECONDS``: two pushes that
    may run at once then do. Installed before ``_record``, every call is still recorded."""
    load = _Load()
    together = asyncio.Event()
    backend = type(remote)
    for name, method in inspect.getmembers(backend, inspect.iscoroutinefunction):
        if not name.startswith("_"):
            mocker.patch.object(
                backend, name, _loaded(method, load, together if name == held else None)
            )
    return load


def _rows_read(calls: list[_Call]) -> list[tuple[str, str]]:
    """The stage name and run key of each row a restore or a walk read (``get_run_cache_body``,
    the bytes alone), in call order."""
    return [
        (call.arguments["stage_name"], call.arguments["run_key"])
        for call in calls
        if call.method == "get_run_cache_body"
    ]


def _downloaded(calls: list[_Call]) -> list[str]:
    """Each object whose bytes a download, or a read into memory (``read_batch``), asked the
    remote for, in call order."""
    hashes = list[str]()
    for call in calls:
        if call.method == "download_batch":
            hashes.extend(content_hash for content_hash, _ in call.arguments["items"])
        elif call.method == "read_batch":
            hashes.extend(call.arguments["readings"])
        elif call.method == "download_file":
            hashes.append(call.arguments["cache_hash"])
    return hashes


def _interleaved(
    method: Callable[..., Awaitable[object]], pending: list[Callable[[], None]]
) -> Callable[..., Awaitable[object]]:
    @functools.wraps(method)
    async def interleaved(*args: object, **kwargs: object) -> object:
        if pending:
            await asyncio.to_thread(pending.pop())
        return await method(*args, **kwargs)

    return interleaved


def _before_first_download(
    mocker: MockerFixture, remote: _Remote, during: Callable[[], None]
) -> None:
    """Run ``during`` to its end, on another thread, when the first download from the backend
    of ``remote`` starts: after its caller found that the cache lacks the object, and before the
    download writes anything."""
    backend = type(remote)
    pending = [during]
    for name in ("download_batch", "download_file"):
        mocker.patch.object(backend, name, _interleaved(getattr(backend, name), pending))


def _s3_reads_raise(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Give every S3 remote opened from now on a client whose reads raise ``error``, as
    ``test_run_cache_rows`` gives one remote."""
    client = mocker.AsyncMock()
    client.get_object = mocker.AsyncMock(side_effect=error)
    client.head_object = mocker.AsyncMock(side_effect=error)
    entered = mocker.AsyncMock()
    entered.__aenter__.return_value = client
    mocker.patch.object(aioboto3.Session, "client", return_value=entered)


def _gcs_reads_raise(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Make every read of a GCS object raise ``error`` from now on, as ``test_run_cache_rows``
    does, after one retry that waits for nothing. No server is asked, so none is needed."""
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", _REFUSED)
    monkeypatch.setattr(gcs, "_RETRY_BASE_DELAY", 0)
    mocker.patch.object(config, "get_remote_retries", autospec=True, return_value=1)
    for read in ("download_metadata", "download", "download_stream"):
        mocker.patch.object(gcloud_storage.Storage, read, new=mocker.AsyncMock(side_effect=error))


# =============================================================================
# The clones, and what a worker does in one
# =============================================================================


class _Clone(NamedTuple):
    """A project: its root and its cache root (``.pivot/cache``)."""

    root: pathlib.Path
    cache: pathlib.Path

    @property
    def files(self) -> pathlib.Path:
        """The cache's object root."""
        return self.cache / "files"


def _clone(root: pathlib.Path) -> _Clone:
    """A project at ``root`` that holds the stage's input, raw.txt (``hello``), and an empty
    cache: no lock, no cache object and no state."""
    (root / ".pivot" / "cache" / "files").mkdir(parents=True)
    (root / "raw.txt").write_text("hello")
    return _Clone(root, root / ".pivot" / "cache")


@pytest.fixture
def clone_a(tmp_path: pathlib.Path) -> _Clone:
    """The clone that runs the stage and whose run is pushed."""
    return _clone(tmp_path / "a" / "project")


@pytest.fixture
def clone_b(tmp_path: pathlib.Path) -> _Clone:
    """A clone at another path and depth."""
    return _clone(tmp_path / "b" / "elsewhere" / "project")


def _info(
    clone: _Clone,
    stage: _Stage = _SHOUT,
    *,
    no_commit: bool = False,
    force: bool = False,
    unsafe_fingerprint: bool = False,
) -> worker.WorkerStageInfo:
    """The worker's execution inputs for ``stage`` in ``clone``."""
    info = helpers.worker_stage_info(
        stage.func,
        clone.root,
        clone.cache,
        deps=stage.deps,
        outs=stage.outs,
        no_commit=no_commit,
        force=force,
        unsafe_fingerprint=unsafe_fingerprint,
    )
    if stage.incremental_inputs is not None:
        info["incremental_inputs"] = stage.incremental_inputs
    return info


def _execute(
    clone: _Clone,
    info: worker.WorkerStageInfo,
    output_queue: mp.Queue[types.OutputMessage],
    stage_name: str = _STAGE,
    *,
    remote: run_cache.RemoteRef | None = None,
) -> tuple[types.StageResult, settle.Settled]:
    """Settle the stage and run it under its coordinator-held locks when required."""
    return helpers.settle_and_execute(stage_name, info, clone.cache, output_queue, remote=remote)


def _produce(
    clone: _Clone,
    info: worker.WorkerStageInfo,
    output_queue: mp.Queue[types.OutputMessage],
    stage_name: str = _STAGE,
) -> types.StageResult:
    """``_execute``, for a run in which the stage function must run."""
    result, _ = _execute(clone, info, output_queue, stage_name)
    assert result["status"] == types.StageStatus.RAN, result["reason"]
    return result


def _deferred(result: types.StageResult) -> types.DeferredWrites:
    assert "deferred_writes" in result, result["reason"]
    return result["deferred_writes"]


def _row(result: types.StageResult) -> run_history.RunCacheEntry:
    """The run-cache row a finished run hands the coordinator to file."""
    deferred = _deferred(result)
    assert "run_cache_entry" in deferred, "the run files a row"
    return deferred["run_cache_entry"]


def _filed(entry: run_history.RunCacheEntry) -> run_history.RunCacheEntry:
    """``entry`` as a restore from the remote files it: with the run id ``__remote__``."""
    filed = entry.copy()
    filed["run_id"] = _REMOTE_RUN_ID
    return filed


def _apply(clone: _Clone, _info: worker.WorkerStageInfo, writes: types.DeferredWrites) -> None:
    """Apply a worker's deferred writes to ``clone``'s state, as the coordinator does."""
    with state.StateDB(clone.root / ".pivot") as db:
        db.apply_deferred_writes(_STAGE, writes)


def _stage_lock(clone: _Clone, stage_name: str = _STAGE) -> lock.StageLock:
    return lock.StageLock(stage_name, lock.get_stages_dir(clone.root / ".pivot"))


def _lock(clone: _Clone, stage_name: str = _STAGE) -> types.LockData | None:
    """The stage's lock in ``clone``, or None when it has none."""
    return _stage_lock(clone, stage_name).read(foresee=None)


def _output(clone: _Clone, stage_name: str = _STAGE) -> pathlib.Path:
    """Where a stage's one unnamed file output is in ``clone``."""
    return clone.root / "data" / f"{stage_name}.txt"


def _tree_files(clone: _Clone) -> dict[str, str]:
    """The text of each file of the stage's directory output in ``clone``, by relative path."""
    directory = clone.root / "data" / _STAGE
    return {
        path.relative_to(directory).as_posix(): path.read_text()
        for path in directory.rglob("*")
        if path.is_file()
    }


def _runs(clone: _Clone) -> list[str]:
    """One entry per run of a stage function in ``clone``: the files under ``data/`` when it
    started, comma-separated (``_log_run``)."""
    log = clone.root / _RUNS
    return log.read_text().splitlines() if log.exists() else []


def _lose_lock_and_outputs(clone: _Clone) -> None:
    """Remove the stage's lock and its one file output from ``clone``, as a fresh checkout of a
    commit without them has neither."""
    _stage_lock(clone).path.unlink()
    _output(clone).unlink()


def _lose_objects(clone: _Clone, hashes: Iterable[str]) -> None:
    for content_hash in hashes:
        cache.get_cache_path(clone.files, content_hash).unlink()


# =============================================================================
# What a push sends
# =============================================================================


def _run_key(clone: _Clone, info: worker.WorkerStageInfo) -> str:
    """The 64-hex run key of the stage ``info`` describes on the input ``clone`` holds: the
    key of its fingerprint, its (empty) params, the hash of raw.txt for each dependency, and
    its outputs."""
    raw_hash, _ = cache.hash_file(clone.root / "raw.txt")
    dep_hashes = dict[types.ArtifactIdentity, types.HashInfo](
        (ref.identity, types.FileHash(hash=raw_hash, isexec=False)) for ref in info["deps"].values()
    )
    return run_history.stage_run_key(
        info["fingerprint"], {}, info["deps"].values(), dep_hashes, info["outs"]
    )


def _objects(entry: run_history.RunCacheEntry, clone: _Clone) -> list[str]:
    """Every object ``entry`` names, sorted: each output, a directory's listing (read from
    ``clone``'s cache) and its members, and each read."""
    named = set[str](entry["reads"] if "reads" in entry else [])
    for output in entry["output_hashes"]:
        named.add(output["hash"])
        record = run_history.entry_to_output_hash(output)
        if record is not None and types.is_dir_hash(record):
            members = listing.read(None, record, clone.files, view=disk.DISK, published=None)
            named.update(member["hash"] for member in members["files"])
    return sorted(named)


def _upload(remote: _Remote, clone: _Clone, hashes: Iterable[str]) -> None:
    """Send each of ``hashes`` from ``clone``'s cache to ``remote``."""

    async def upload() -> None:
        for content_hash in hashes:
            await remote.upload_file(cache.get_cache_path(clone.files, content_hash), content_hash)

    asyncio.run(upload())


def _put_row(remote: _Remote, run_key: str, body: bytes, stage_name: str = _STAGE) -> None:
    """Create the row of ``stage_name`` at ``run_key`` on ``remote``, holding ``body``."""
    created = asyncio.run(remote.put_run_cache_entry(stage_name, run_key, body))
    assert created is True, "no row was at the key"


def _json(document: object) -> bytes:
    """``document`` as a row's bytes are written (``run_history.serialize_to_bytes``)."""
    return json.dumps(document, sort_keys=True, separators=(",", ":")).encode()


class _Pushed(NamedTuple):
    """What a push of one run put on the remote."""

    key: str  # the stage's 64-hex run key, where its row is
    entry: run_history.RunCacheEntry  # the row
    objects: list[str]  # every object the row names, sorted


def _push(
    remote: _Remote,
    clone: _Clone,
    info: worker.WorkerStageInfo,
    result: types.StageResult,
    *,
    stage_name: str = _STAGE,
    objects: Iterable[str] | None = None,
) -> _Pushed:
    """Put on ``remote`` what a push of the run ``result`` of ``clone`` sends: each object the
    run's row names (only ``objects``, when given), then the row at the stage's run key."""
    entry = _row(result)
    named = _objects(entry, clone)
    key = _run_key(clone, info)
    assert result["input_hash"] == key[:16], "the local key is the run key's first 16 characters"
    _upload(remote, clone, named if objects is None else objects)
    _put_row(remote, key, run_history.serialize_to_bytes(entry), stage_name)
    return _Pushed(key, entry, named)


def _miss_detail(result: settle.Settled, url: str, run_key: str) -> str:
    """The cause in the miss ``result`` names: its text is ``describe_miss``'s one line, naming
    the stage, the remote's URL and the row's key, then the cause, then that the stage runs."""
    missed = result.remote_miss
    assert missed is not None, "the coordinator returns the miss"
    head = f"Stage '{_STAGE}': remote run cache miss at {url}/ac/{_STAGE}/{run_key}.json: "
    assert missed.startswith(head), missed
    assert missed.endswith(_MISS_TAIL), missed
    detail = missed.removeprefix(head).removesuffix(_MISS_TAIL)
    assert "\n" not in detail, "the miss is one line"
    return detail


def _ran_after_a_miss(result: types.StageResult, settled: settle.Settled, clone: _Clone) -> None:
    """Check that ``result`` is of a stage that ran in ``clone`` for the first time, with
    nothing restored before its function started, and that the remote was reached."""
    assert result["status"] == types.StageStatus.RAN
    assert result["reason"] == settled.decision.reason
    assert result["reason"].startswith("No previous run; remote run cache: "), result
    assert settled.remote_unreachable is False
    assert _runs(clone) == [""], "the stage function ran once, with no output restored before it"


# =============================================================================
# A lock or a local row decides first: the remote is not read (A1, A26, A2, A24)
# =============================================================================


@pytest.mark.parametrize(
    ("stage", "reason"),
    [
        pytest.param(_SHOUT, "unchanged", id="lock"),
        pytest.param(_FIXED, "unchanged", id="no-deps"),
    ],
)
def test_a_matching_lock_reads_no_remote_row(
    remote: _Remote,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    stage: _Stage,
    reason: str,
) -> None:
    """A1: matching locks, with and without dependencies, skip without reading the remote."""
    plain = _info(clone_b, stage)
    _push(remote, clone_b, plain, _produce(clone_b, plain, output_queue))
    calls = _record(mocker, remote)

    again, settled = _execute(clone_b, _info(clone_b, stage), output_queue, remote=_ref(remote))

    assert (again["status"], again["reason"]) == (types.StageStatus.CACHED, reason)
    assert calls == [], "a stage whose lock matches reads nothing from the remote"
    assert settled.remote_miss is None
    assert settled.remote_unreachable is False
    assert _runs(clone_b) == [""], "the stage function ran in the first run alone"


def test_a_matching_lock_whose_outputs_are_gone_reads_no_remote_row(
    remote: _Remote,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A26: the stage's lock matches, but its output is gone from the workspace and its object
    from the cache, and no local row is filed. The remote holds a row at the stage's key, with
    its object, that would restore it. The remote is read only when no lock matches, so it
    receives no call and the stage runs, as at v0.11.3, for the reason that names the outputs."""
    plain = _info(clone_b)
    pushed = _push(remote, clone_b, plain, _produce(clone_b, plain, output_queue))
    _output(clone_b).unlink()
    _lose_objects(clone_b, pushed.objects)
    calls = _record(mocker, remote)

    again, settled = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    assert (again["status"], again["reason"]) == (
        types.StageStatus.RAN,
        "Outputs missing from cache",
    )
    assert calls == [], "a stage whose lock matches reads nothing from the remote"
    assert settled.remote_miss is None
    assert settled.remote_unreachable is False
    assert _runs(clone_b) == ["", ""], "the stage function ran again, with no output restored"


def test_a_local_row_reads_no_remote_row(
    remote: _Remote,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A2: no lock, a local row at the 16-hex key whose object the cache holds, and a row at
    the 64-hex key on the remote. The stage is restored from the local row as at v0.11.3 and
    the remote receives no call."""
    plain = _info(clone_b)
    first = _produce(clone_b, plain, output_queue)
    _push(remote, clone_b, plain, first)
    _apply(clone_b, plain, _deferred(first))
    _lose_lock_and_outputs(clone_b)
    calls = _record(mocker, remote)

    again, _ = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    assert (again["status"], again["reason"]) == (
        types.StageStatus.CACHED,
        "local run cache",
    )
    assert calls == [], "a stage with a local row reads nothing from the remote"
    assert _output(clone_b).read_text() == "HELLO"
    assert _runs(clone_b) == [""], "the stage function ran in the first run alone"


def test_a_local_row_whose_objects_are_gone_runs_and_reads_no_remote_row(
    remote: _Remote,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A24: no lock, and a local row at the 16-hex key whose object the cache lacks. The remote
    holds a row at the 64-hex key, with its object, that would restore the stage. The remote is
    read only when the local run cache has no row, so it receives no call and the stage runs,
    as at v0.11.3."""
    plain = _info(clone_b)
    first = _produce(clone_b, plain, output_queue)
    pushed = _push(remote, clone_b, plain, first)
    _apply(clone_b, plain, _deferred(first))
    _lose_lock_and_outputs(clone_b)
    _lose_objects(clone_b, pushed.objects)
    calls = _record(mocker, remote)

    again, settled = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    assert (again["status"], again["reason"]) == _FIRST_RUN
    assert calls == [], "a stage with a local row reads nothing from the remote"
    assert settled.remote_miss is None
    assert settled.remote_unreachable is False
    assert _runs(clone_b) == ["", ""], "the stage function ran again, with no output restored"


# =============================================================================
# No row, and a row that restores (A3-A7, A18-A20)
# =============================================================================


def test_no_remote_row_runs_the_stage(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A3: the remote holds the stage's row for another input, and none at the key of clone
    B's input. Clone B asks the remote for the row at its own 64-hex key, once, downloads
    nothing and runs the stage; its result names the run reason and no miss."""
    (clone_a.root / "raw.txt").write_text("another input")
    other = _info(clone_a)
    _push(remote, clone_a, other, _produce(clone_a, other, output_queue))
    info = _info(clone_b)
    key = _run_key(clone_b, info)
    calls = _record(mocker, remote)

    result, settled = _execute(clone_b, info, output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _FIRST_RUN
    assert settled.remote_miss is None, "a key with no row is no warning"
    assert settled.remote_unreachable is False
    assert _rows_read(calls) == [(_STAGE, key)]
    assert _downloaded(calls) == []
    assert result["input_hash"] == key[:16], "the local key is the run key's first 16 characters"
    assert _runs(clone_b) == [""]


def test_a_remote_row_restores_the_stage_without_running_it(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A4: clone A ran the stage and its row and object are on the remote. Clone B, with no
    lock, cache object or state, reads the row at the stage's 64-hex key, once, restores the
    output without running the stage function, writes the lock clone A wrote, and hands the
    coordinator the row to file at the 16-hex key with the run id ``__remote__`` and the object
    it fetched for the remote index."""
    plain = _info(clone_a)
    pushed = _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    calls = _record(mocker, remote)

    result, settled = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _runs(clone_b) == [], "the stage function never ran in clone B"
    assert _output(clone_b).read_text() == "HELLO"
    assert _lock(clone_b) == _lock(clone_a)
    assert _lock(clone_b) is not None
    assert result["input_hash"] == pushed.key[:16]
    assert settled.remote_miss is None
    assert settled.remote_unreachable is False
    assert _rows_read(calls) == [(_STAGE, pushed.key)]
    deferred = _deferred(result)
    assert "run_cache_input_hash" in deferred
    assert deferred["run_cache_input_hash"] == pushed.key[:16]
    assert _row(result) == _filed(pushed.entry)
    assert "remote_hashes" in deferred
    assert deferred["remote_hashes"] == [
        types.RemoteHashes(name=_REMOTE, url=remote.url, hashes=pushed.objects)
    ]


@pytest.mark.parametrize("source", ["local", "remote"])
def test_a_run_cache_restore_writes_its_lock_inside_its_naming_unit(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """A restore from a run-cache row, the local run cache's or the remote's, holds one naming
    unit from its existence checks until the lock that names the restored objects is on disk
    (``storage/AGENTS.md``), as v0.11.3 holds it: a `pivot gc` waiting on the unit then reads that
    lock and keeps the objects. Spies on the unit and on the lock write give their order."""
    plain = _info(clone_a)
    first = _produce(clone_a, plain, output_queue)
    if source == "local":
        restoring = clone_a
        _apply(clone_a, plain, _deferred(first))
        _lose_lock_and_outputs(clone_a)
        info = _info(clone_a)
        expected = (types.StageStatus.CACHED, "local run cache")
    else:
        restoring = clone_b
        _push(remote, clone_a, plain, first)
        info = _info(clone_b)
        expected = _REMOTE_HIT
    events = list[str]()
    unit = naming.naming_unit
    write = lock.StageLock.write

    @contextlib.contextmanager
    def watched_unit(*args: Any, **kwargs: Any) -> Iterator[None]:
        with unit(*args, **kwargs):
            events.append("unit opened")
            try:
                yield
            finally:
                events.append("unit closed")

    def watched_write(self: lock.StageLock, *args: Any, **kwargs: Any) -> None:
        events.append("lock written")
        write(self, *args, **kwargs)

    monkeypatch.setattr(naming, "naming_unit", watched_unit)
    monkeypatch.setattr(lock.StageLock, "write", watched_write)

    result, _ = _execute(
        restoring, info, output_queue, remote=_ref(remote) if source == "remote" else None
    )

    assert (result["status"], result["reason"]) == expected
    assert events == ["unit opened", "lock written", "unit closed"], (
        "the restore's lock is written while its naming unit is held"
    )
    assert _lock(restoring) == _lock(clone_a)
    assert _output(restoring).read_text() == "HELLO"


def test_a_restore_downloads_only_the_objects_its_row_names(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A4: the stage has two outputs. The remote holds its row for clone B's input with both
    objects, its row and objects for another input, and an object no row names. Clone B's cache
    already holds one of the two objects its row names. The restore downloads the other one and
    nothing else."""
    plain = _info(clone_a, _BOTH)
    pushed = _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    (clone_a.root / "raw.txt").write_text("Another Input")
    _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    _upload(remote, clone_a, [test_reads._helper_put(clone_a.files, b"no row names this\n")])
    cached = test_reads._helper_put(clone_b.files, b"hello")
    (lacking,) = set(pushed.objects) - {cached}
    calls = _record(mocker, remote)

    result, _ = _execute(clone_b, _info(clone_b, _BOTH), output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _downloaded(calls) == [lacking]
    assert shared._cached(clone_b.root) == {cached, lacking}
    deferred = _deferred(result)
    assert "remote_hashes" in deferred
    assert deferred["remote_hashes"] == [
        types.RemoteHashes(name=_REMOTE, url=remote.url, hashes=[lacking])
    ]
    assert _runs(clone_b) == []


def test_a_remote_row_restores_a_directory_output(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A5: the stage's output is a directory of two files, one in a subdirectory. Clone B
    downloads the directory's listing first, then the files the listing names, and nothing
    else, and restores as A4."""
    plain = _info(clone_a, _TREE)
    pushed = _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    (directory,) = pushed.entry["output_hashes"]
    assert len(pushed.objects) == 3, "the listing and two files"
    calls = _record(mocker, remote)

    result, _ = _execute(clone_b, _info(clone_b, _TREE), output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    downloaded = _downloaded(calls)
    assert downloaded[0] == directory["hash"], "the listing is downloaded before its files"
    assert set(downloaded) == set(pushed.objects)
    assert _tree_files(clone_b) == {"a.txt": "HELLO", "sub/b.txt": "hello"}
    assert _lock(clone_b) == _lock(clone_a)
    assert _lock(clone_b) is not None
    assert _row(result) == _filed(pushed.entry)
    deferred = _deferred(result)
    assert "remote_hashes" in deferred
    assert deferred["remote_hashes"] == [
        types.RemoteHashes(name=_REMOTE, url=remote.url, hashes=pushed.objects)
    ]
    assert _runs(clone_b) == []


def test_a_lookup_reads_a_directory_listing_the_cache_holds_from_the_cache(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """The walk's read of a row (``lookup_row``) whose directory listing the cache holds reads
    the directory's files from that listing: the row is a hit that names the listing and its
    files, nothing is downloaded, and no listing is given as one read from the remote."""
    first = _ran(clone_a, output_queue, _TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    info = _info(clone_a, _TREE)
    listings = dict[str, listing.DirListing]()
    calls = _record(mocker, remote)

    hit = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            first.key,
            info["outs"],
            clone_a.files,
            published=cache.Published(clone_a.files),
            listings=listings,
            prediction=None,
        )
    )

    assert isinstance(hit, run_cache.RowHit), hit
    assert hit.objects == first.objects
    assert listings == {}
    assert _downloaded(calls) == []


def _helper_walk_foresight() -> None:
    """The walk's lookup foresees no write."""


@pytest.mark.parametrize(
    "foresight", [_helper_walk_foresight, workspace.Foreseen.empty], ids=["walk", "prediction"]
)
def test_a_lookup_without_a_usable_temporary_directory_reads_its_listing_into_memory(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    monkeypatch: pytest.MonkeyPatch,
    foresight: Callable[[], workspace.Foreseen | None],
) -> None:
    """Where no temporary directory can be made (``tempfile``'s directory is a file, as a full or
    unusable TMPDIR leaves it), a lookup (``lookup_row``) of a row whose directory listing the
    cache lacks still reads that listing from the remote: the row is a hit that names the listing
    and its files, the listing is given as read from the remote, the cache holds nothing, and it
    names each object the run's read (``fetch_row``) then downloads."""
    first = _ran(clone_a, output_queue, _TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    (output,) = first.entry["output_hashes"]
    record = run_history.entry_to_output_hash(output)
    assert record is not None
    assert types.is_dir_hash(record)
    outs = _info(clone_b, _TREE)["outs"]
    not_a_directory = clone_b.root.parent / "unusable-tmpdir"
    not_a_directory.write_text("")
    monkeypatch.setattr(tempfile, "tempdir", str(not_a_directory))
    listings = dict[str, listing.DirListing]()
    foreseen = list[str]()

    found = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            first.key,
            outs,
            clone_b.files,
            published=cache.Published(clone_b.files),
            listings=listings,
            prediction=foresight(),
            downloaded=foreseen,
        )
    )
    cached_after_lookup = shared._cached(clone_b.root)
    fetched, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, first.key, outs, clone_b.files)
    )

    assert isinstance(found, run_cache.RowHit), found
    assert found.objects == first.objects
    assert listings == {
        record["hash"]: listing.read(None, record, clone_a.files, view=disk.DISK, published=None)
    }
    assert cached_after_lookup == set()
    assert fetched == found
    assert foreseen == downloaded
    assert downloaded[0] == record["hash"], "the listing is downloaded first"


def _helper_miscounted(
    remote: _Remote, clone: _Clone, ran: _Ran, tmp_path: pathlib.Path, *, extra: int = 1
) -> None:
    """Put on ``remote`` each object of ``ran`` and its row, the row's first directory recorded
    with ``extra`` files more than its listing lists (fewer for a negative ``extra``): both
    listings arrive, and the first fails its row's count."""
    _upload(remote, clone, ran.objects)
    row = json.loads(ran.body)
    first, *rest = row["output_hashes"]
    miscounted = {**first, "nfiles": first["nfiles"] + extra}
    _put_row(remote, ran.key, _json({**row, "output_hashes": [miscounted, *rest]}))


def _helper_corrupted(remote: _Remote, clone: _Clone, ran: _Ran, tmp_path: pathlib.Path) -> None:
    """Put on ``remote`` ``ran``'s row and each of its objects, the first directory's listing as
    bytes that hash to another key: that listing's download fails, and the other's arrives."""
    corrupt = ran.entry["output_hashes"][0]["hash"]
    _upload(
        remote, clone, [content_hash for content_hash in ran.objects if content_hash != corrupt]
    )
    tampered = tmp_path / "tampered"
    tampered.write_bytes(b"tampered")
    asyncio.run(remote.upload_file(tampered, corrupt))
    _put_row(remote, ran.key, ran.body)


type _ReadAnswer = tuple[list[types.TransferResult], dict[str, object]]


def _helper_each_read_fails(hashes: list[str]) -> _ReadAnswer:
    """The answer to a read of ``hashes`` whose every object failed, its connection reset."""
    failed = [
        types.TransferResult(
            hash=content_hash,
            success=False,
            error="the connection was reset",
            connection_failed=True,
        )
        for content_hash in hashes
    ]
    return failed, {}


def _helper_no_read_starts(hashes: list[str]) -> _ReadAnswer:
    """A read of ``hashes`` that fails before it reads anything: its client could not start."""
    raise exceptions.RemoteConnectionError("the client could not start")


def _helper_later_reads(
    mocker: MockerFixture, remote: _Remote, later: Callable[[list[str]], _ReadAnswer]
) -> None:
    """Answer each ``read_batch`` call of the backend of ``remote`` after its first as ``later``
    answers it, the first as the backend reads it."""
    backend = type(remote)
    real = cast("Callable[..., Awaitable[_ReadAnswer]]", backend.read_batch)
    calls = list[list[str]]()

    async def read_batch(
        self: _Remote,
        readings: Mapping[str, keys.Reading[object]],
        concurrency: int = batch.DEFAULT_CONCURRENCY,
    ) -> _ReadAnswer:
        calls.append(list(readings))
        if len(calls) > 1:
            return later(list(readings))
        return await real(self, readings, concurrency)

    mocker.patch.object(backend, "read_batch", read_batch)


_OVERCOUNTED = functools.partial(_helper_miscounted, extra=-1)


@pytest.mark.parametrize(
    ("spoil", "later"),
    [
        pytest.param(_helper_miscounted, _helper_each_read_fails, id="listing-miscounted"),
        pytest.param(_helper_corrupted, _helper_each_read_fails, id="listing-corrupt"),
        pytest.param(
            _OVERCOUNTED, _helper_each_read_fails, id="listing-overcounted-later-read-fails"
        ),
        pytest.param(
            _OVERCOUNTED, _helper_no_read_starts, id="listing-overcounted-later-request-fails"
        ),
    ],
)
def test_a_lookup_that_misses_gives_each_listing_the_fetch_brings_into_the_cache(  # noqa: PLR0913 - the clones, the queue and the case
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    spoil: Callable[[_Remote, _Clone, _Ran, pathlib.Path], None],
    later: Callable[[list[str]], _ReadAnswer],
) -> None:
    """A row of two directory outputs misses once its listings are fetched: the first directory's
    listing fails the row's file count (the row records more files than it lists, or fewer), or
    its download fails its hash. Every read of the remote's objects after the first fails
    (``later``), each object or the whole request, as the run's read downloads each listing
    once. A prediction's lookup (``lookup_row`` with ``prediction``) misses as the run's read
    (``fetch_row``) does, names each object that read downloads, and gives each listing that
    read brings into the cache, so the prediction reads the cache as the run's read leaves it
    for a later stage."""
    ran = _ran(clone_a, output_queue, _STAMPED_TWO_TREES)
    spoil(remote, clone_a, ran, tmp_path)
    _helper_later_reads(mocker, remote, later)
    outs = _info(clone_b, _STAMPED_TWO_TREES)["outs"]
    listings = dict[str, listing.DirListing]()
    foreseen = list[str]()

    looked_up = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            ran.key,
            outs,
            clone_b.files,
            published=cache.Published(clone_b.files),
            listings=listings,
            prediction=workspace.Foreseen.empty(),
            downloaded=foreseen,
        )
    )
    fetched, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, ran.key, outs, clone_b.files)
    )

    assert isinstance(fetched, run_cache.RowMiss), fetched
    assert looked_up == fetched
    assert downloaded != [], "the run's read brought a listing into the cache"
    assert foreseen == downloaded
    assert listings == {
        content_hash: listing.decode(cache.get_cache_path(clone_b.files, content_hash).read_bytes())
        for content_hash in downloaded
    }


type _Seen = tuple[object, object, object]  # a stage's outcome, run key and reason


def _predictions(
    runner: click.testing.CliRunner, root: pathlib.Path
) -> dict[str, dict[str, _Seen]]:
    """What each prediction of `pivot repro --remote-run-cache` in the project at ``root`` gives
    each stage, by surface."""
    status_rows = json.loads(
        _ok(runner.invoke(cli.cli, ["status", "--remote-run-cache", "--json"])).stdout
    )["stages"]
    dry_run_rows = json.loads(
        _ok(runner.invoke(cli.cli, ["repro", "--dry-run", "--json", "--remote-run-cache"])).stdout
    )["stages"]
    explained = helpers.explained_stages(
        _ok(runner.invoke(cli.cli, ["repro", "--explain", "--remote-run-cache"])).stderr
    )
    pipeline = discovery.discover_pipeline(root)
    assert pipeline is not None
    decisions = api.stage_decisions(pipeline, remote_run_cache=True)
    return {
        "status": {
            row["name"]: (row["outcome"], row["run_key"], row["reason"]) for row in status_rows
        },
        "dry_run": {
            name: (row["outcome"], row["run_key"], row["reason"])
            for name, row in dry_run_rows.items()
        },
        "explain": {
            name: (
                helpers.EXPLAINED_OUTCOMES[block["Status"]],
                block["Run key"] if "Run key" in block else None,
                block["Reason"],
            )
            for name, block in explained.items()
        },
        "stage_decisions": {
            row["stage"]: (row["outcome"], row["run_key"], row["reason"]) for row in decisions
        },
    }


def test_every_prediction_reads_a_rows_listing_without_a_usable_temporary_directory(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remote holds each stage's row and objects; p/tree's lock, its listing file, its
    directory output, every cache object and the local rows are gone, so the run restores p/tree
    from its row before p/pick, which reads p/tree's a.txt, is decided. Where no temporary
    directory can be made for the predictions (``tempfile``'s directory is a file, as a full or
    unusable TMPDIR leaves it), `pivot status`, `pivot repro --dry-run --json`, `pivot repro
    --explain` and ``stage_decisions``, each with the remote run cache, still read p/tree's
    listing from the remote, and give each stage the outcome, run key and reason that `pivot
    repro --remote-run-cache` then gives it."""
    not_a_directory = tmp_path / "unusable-tmpdir"
    not_a_directory.write_text("")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_KEYED_PIPELINE)
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("hello\n")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: remote.url}})
        )
        _ok(runner.invoke(cli.cli, ["repro", "--push"]))
        (identity,) = shared._lock_data(root, "p/tree")["output_hashes"]
        listing.output_listing_path(lock.get_stages_dir(root / ".pivot"), identity).unlink()
        shared._stage_lock_path(root, "p/tree").unlink()
        shutil.rmtree(root / "data" / "p" / "tree")
        shutil.rmtree(root / ".pivot" / "cache" / "files")
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        with monkeypatch.context() as unusable:
            unusable.setattr(tempfile, "tempdir", str(not_a_directory))
            predicted = _predictions(runner, root)
        completed = helpers.completed_stages(
            _ok(runner.invoke(cli.cli, ["repro", "--remote-run-cache", "--jsonl"])).stdout
        )

    ran = {
        stage: (event["outcome"], event["run_key"], event["reason"])
        for stage, event in completed.items()
    }
    assert (ran["p/tree"][0], ran["p/tree"][2]) == ("run_cache", "remote run cache"), ran
    for surface, seen in predicted.items():
        assert seen == ran, surface


def _helper_listing_kept(remote: _Remote, content_hash: str, tmp_path: pathlib.Path) -> None:
    """Leave the listing at ``content_hash`` on ``remote`` as pushed."""


def _helper_listing_tampered(remote: _Remote, content_hash: str, tmp_path: pathlib.Path) -> None:
    """Put at ``content_hash`` on ``remote`` bytes that hash to another key."""
    tampered = tmp_path / "tampered"
    tampered.write_bytes(b"tampered")
    _lose_on_remote(remote, [content_hash])
    asyncio.run(remote.upload_file(tampered, content_hash))


def _helper_previews_nothing(pushed: run_cache.RowPush) -> None:
    """A push that keeps, repairs or replaces a row is named by no dry run."""


def _helper_previews_the_failure(pushed: run_cache.RowPush) -> run_cache.RowPush:
    """A failed push is named by its dry run with the same detail, nothing sent."""
    return pushed._replace(objects_sent=0)


@pytest.mark.parametrize(
    ("spoil", "outcome", "preview"),
    [
        pytest.param(_helper_listing_kept, "already", _helper_previews_nothing, id="listing"),
        pytest.param(
            _helper_listing_tampered, "failed", _helper_previews_the_failure, id="tampered"
        ),
    ],
)
def test_a_push_dry_run_without_a_usable_temporary_directory_reads_a_listing_into_memory(  # noqa: PLR0913 - the clones, the queue and the case
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    spoil: Callable[[_Remote, str, pathlib.Path], None],
    outcome: str,
    preview: Callable[[run_cache.RowPush], run_cache.RowPush | None],
) -> None:
    """Clone A pushed the row of a directory output; clone B's run, at the same key, made other
    bytes, so its cache lacks clone A's listing, which the remote holds as pushed or tampered.
    Where no temporary directory can be made (``tempfile``'s directory is a file, as a full or
    unusable TMPDIR leaves it), clone B's push dry run (``preview_stage``) still reads that
    listing from the remote, and names what clone B's push (``push_stage``) then does: nothing
    for a push that keeps clone A's row, the push's own failure for a tampered listing."""
    first = _ran(clone_a, output_queue, _STAMPED_TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    (output,) = first.entry["output_hashes"]
    second = _ran(clone_b, output_queue, _STAMPED_TREE)
    assert output["hash"] not in shared._cached(clone_b.root)
    spoil(remote, output["hash"], tmp_path)
    row = run_cache.StageRow(second.key, second.entry, second.objects, "", dict[str, bytes]())
    not_a_directory = tmp_path / "unusable-tmpdir"
    not_a_directory.write_text("")

    with monkeypatch.context() as unusable:
        unusable.setattr(tempfile, "tempdir", str(not_a_directory))
        previewed = asyncio.run(
            run_cache.preview_stage(remote, clone_b.files, _STAGE, row, jobs=_JOBS)
        )
    cached_after_preview = shared._cached(clone_b.root)
    pushed = asyncio.run(run_cache.push_stage(remote, clone_b.files, _STAGE, row, jobs=_JOBS))

    assert output["hash"] not in cached_after_preview, "the dry run writes no listing"
    assert pushed.outcome == outcome, pushed
    assert previewed == preview(pushed)


class _StreamedRemote:
    """A remote whose object at each hash streams the chunks ``bodies`` makes for it, its n-th
    entry for the n-th read (its last for every later one), given to each reading as a backend
    gives them (``batch.read_batch``, ``keys.stream_to_reading``) and checked against the hash.
    ``reads`` holds the hashes of each ``read_batch`` call. ``later``, when given, is raised by
    each ``read_batch`` call after the first before any read, as a backend raises a request that
    fails before it reads anything."""

    url: str = "s3://streamed/cache"

    def __init__(
        self,
        bodies: Mapping[str, list[Callable[[], Iterator[bytes]]]],
        *,
        later: Exception | None = None,
    ) -> None:
        self._bodies: Mapping[str, list[Callable[[], Iterator[bytes]]]] = bodies
        self._later: Exception | None = later
        self.reads: list[list[str]] = []

    async def read_batch[T](
        self, readings: Mapping[str, keys.Reading[T]], concurrency: int = 1
    ) -> tuple[list[types.TransferResult], dict[str, T]]:
        self.reads.append(list(readings))
        if self._later is not None and len(self.reads) > 1:
            raise self._later
        return await batch.read_batch(
            readings,
            concurrency,
            open_client=contextlib.nullcontext,
            read_one=self._read_one,
            metric="streamed.read_batch",
        )

    async def _read_one[T](self, _client: None, hash_: str, reading: keys.Reading[T]) -> T:
        bodies = self._bodies[hash_]
        chunks = bodies[min(len(self.reads), len(bodies)) - 1]()

        async def read_chunk() -> bytes:
            return next(chunks, b"")

        digest = await keys.stream_to_reading(read_chunk, reading)
        keys.check_digest(hash_, digest, f"streamed/{hash_}")
        return reading.result()


def _helper_chunks(data: bytes, size: int) -> Callable[[], Iterator[bytes]]:
    """``data`` streamed ``size`` bytes at a time."""
    return lambda: (data[start : start + size] for start in range(0, len(data), size))


def _helper_reset() -> Iterator[bytes]:
    """A body whose read fails before its first chunk, as a connection reset fails it."""
    raise exceptions.RemoteUnreachableError("the connection was reset")


def _helper_read_listings(
    remote: _StreamedRemote, *records: types.DirHash
) -> tuple[list[types.TransferResult], dict[str, run_cache.ListingRead]]:
    return asyncio.run(
        run_cache.read_listings(
            cast("protocol.RemoteStorage", cast("object", remote)),
            {record["hash"]: [record] for record in records},
            {record["hash"]: listing.RUN_CACHE_ROW_RECORDS for record in records},
            _JOBS,
        )
    )


def _helper_files_listing(nfiles: int, empty_dirs: list[str]) -> tuple[bytes, listing.DirListing]:
    """The bytes of a listing of ``nfiles`` one-byte files and ``empty_dirs``, and its members."""
    members = listing.DirListing(
        files=[
            types.DirManifestEntry(relpath=f"f{i}", hash=f"{i:016x}", size=1, isexec=False)
            for i in range(nfiles)
        ],
        empty_dirs=empty_dirs,
    )
    return listing.encode(members), members


def test_a_listing_that_lists_more_files_than_its_record_is_read_once_whole() -> None:
    """A listing whose bytes hash to its key but list more files than its record is read once,
    whole, as the run's read downloads it once: its record refuses it as a read of the same bytes
    in the cache refuses it, and its members are known, as that download leaves it in the cache.
    A second read of the object would fail, and none is made."""
    data, members = _helper_files_listing(3, [])
    record = types.DirHash(hash=listing.digest(data), size=1, nfiles=1)
    remote = _StreamedRemote({record["hash"]: [_helper_chunks(data, 8), _helper_reset]})
    source = f"cache object {record['hash']}"
    words = listing.RUN_CACHE_ROW_RECORDS
    with pytest.raises(exceptions.CorruptListingError) as refusal:
        listing.parse(
            listing.check(data, record, source, recorded_by=words),
            record,
            source,
            recorded_by=words,
        )

    results, read = _helper_read_listings(remote, record)

    assert remote.reads == [[record["hash"]]]
    assert results == [types.TransferResult(hash=record["hash"], success=True)]
    assert str(read[record["hash"]].members(record)) == str(refusal.value)
    assert read[record["hash"]].decoded == members


def test_a_listing_read_keeps_each_listing_its_one_request_read() -> None:
    """One read of two listings, the first of which lists more files than its record, where
    every request after the first fails before it reads anything: both listings come from that
    one request, the first's members known though its record refuses it, as the run's one
    download of each leaves them in the cache."""
    over, over_members = _helper_files_listing(3, [])
    fits, fits_members = _helper_files_listing(1, ["e"])
    over_record = types.DirHash(hash=listing.digest(over), size=1, nfiles=1)
    fits_record = types.DirHash(hash=listing.digest(fits), size=1, nfiles=1)
    remote = _StreamedRemote(
        {
            over_record["hash"]: [_helper_chunks(over, 8)],
            fits_record["hash"]: [_helper_chunks(fits, 8)],
        },
        later=exceptions.RemoteConnectionError("the client could not start"),
    )

    results, read = _helper_read_listings(remote, over_record, fits_record)

    assert results == [
        types.TransferResult(hash=over_record["hash"], success=True),
        types.TransferResult(hash=fits_record["hash"], success=True),
    ]
    over_read = read[over_record["hash"]]
    assert isinstance(over_read.members(over_record), exceptions.CorruptListingError)
    assert over_read.decoded == over_members
    assert read[fits_record["hash"]].members(fits_record) == fits_members


def test_fetch_row_downloads_only_the_objects_its_checked_read_confirmed(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """``fetch_row`` downloads the exact list of objects its checked read confirmed on the remote:
    a local object removed from the cache after ``bulk_exists`` (never asked about on the remote)
    is not downloaded by a second cache scan."""
    first = _ran(clone_a, output_queue, _TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    (output,) = first.entry["output_hashes"]
    listing_hash = output["hash"]
    cached_file, remote_file = sorted(h for h in first.objects if h != listing_hash)
    for h in (listing_hash, cached_file):
        src = cache.get_cache_path(clone_a.files, h)
        dst = cache.get_cache_path(clone_b.files, h)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    cached_copy = cache.get_cache_path(clone_b.files, cached_file)

    calls = _record(mocker, remote)
    real_bulk_exists = remote.bulk_exists
    checked = list[list[str]]()

    async def drop_cached_after_check(hashes: list[str], concurrency: int = 20) -> dict[str, bool]:
        checked.append(list(hashes))
        held = await real_bulk_exists(hashes, concurrency=concurrency)
        cached_copy.unlink(missing_ok=True)
        return held

    mocker.patch.object(remote, "bulk_exists", drop_cached_after_check)

    hit, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, first.key, _info(clone_b, _TREE)["outs"], clone_b.files)
    )

    assert isinstance(hit, run_cache.RowHit), hit
    assert checked == [[remote_file]], "bulk_exists was asked only for the uncached file"
    assert downloaded == [remote_file]
    assert _downloaded(calls) == [remote_file]


def _helper_lock_a_directory(path: pathlib.Path) -> None:
    path.parent.mkdir()
    helpers.occupy(path.parent / cache.PREFIX_LOCK, "directory")


def _helper_fifo_at_the_object(path: pathlib.Path) -> None:
    path.parent.mkdir()
    helpers.occupy(path, "fifo")


def _helper_other_bytes_at_the_object(path: pathlib.Path) -> None:
    path.parent.mkdir()
    path.write_bytes(b"not the object's bytes")


# Each fault made where a read of a row downloads an object into the cache, at the object's path
_DOWNLOAD_FAULTS: dict[str, Callable[[pathlib.Path], object]] = {
    "a file at the prefix": lambda path: helpers.occupy(path.parent, "regular_file"),
    "a symlink loop at the prefix": lambda path: helpers.occupy(path.parent, "symlink_loop"),
    "an object root this user cannot write": lambda path: path.parent.parent.chmod(0o555),
    "a directory at the prefix's lock": _helper_lock_a_directory,
    "a FIFO at the object": _helper_fifo_at_the_object,
    "other bytes at the object": _helper_other_bytes_at_the_object,
}


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into any directory")
@pytest.mark.parametrize("stage", [_SHOUT, _TREE], ids=["file", "directory"])
@pytest.mark.parametrize("fault", list(_DOWNLOAD_FAULTS))
def test_a_foreseen_lookup_ends_as_the_fetch_under_each_cache_fault(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    stage: _Stage,
    fault: str,
) -> None:
    """A prediction reads a row downloading nothing into the cache (``lookup_row``, with
    ``prediction``), and meets each fault where the run's read (``fetch_row``) downloads its first
    object into the cache, a file or a directory's listing, as that read meets it: the same
    miss, naming the same error, or the same hit where the download keeps what stands at the
    object's path and the restore then finds no object, or replaces a file of other bytes; and it
    names each object that read downloads. A lookup that does not foresee the downloads finds a
    hit."""
    ran = _ran(clone_a, output_queue, stage)
    assert _push_row(remote, clone_a, ran).outcome == "created"
    outs = _info(clone_b, stage)["outs"]
    (output,) = ran.entry["output_hashes"]
    _DOWNLOAD_FAULTS[fault](cache.get_cache_path(clone_b.files, output["hash"]))
    foreseen_downloads = list[str]()

    looked_up = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            ran.key,
            outs,
            clone_b.files,
            published=cache.Published(clone_b.files),
            prediction=None,
        )
    )
    foreseen = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            ran.key,
            outs,
            clone_b.files,
            published=cache.Published(clone_b.files),
            prediction=workspace.Foreseen.empty(),
            downloaded=foreseen_downloads,
        )
    )
    fetched, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, ran.key, outs, clone_b.files)
    )

    assert isinstance(looked_up, run_cache.RowHit), looked_up
    assert foreseen == fetched
    assert foreseen_downloads == downloaded
    assert isinstance(fetched, run_cache.RowHit) == (
        fault == "other bytes at the object"
        or (fault == "a FIFO at the object" and stage is _SHOUT)
    ), fetched


async def _helper_archive(remote: storage.S3Remote, content_hash: str) -> None:
    """Store the cache object ``content_hash`` on ``remote`` again in GLACIER, its bytes kept, as
    an S3 lifecycle rule archives an object; no restore of it is asked for."""
    key = keys.hash_to_key(remote.prefix, content_hash)
    async with aioboto3.Session().client("s3", region_name="us-east-1") as client:
        response = await client.get_object(Bucket=remote.bucket, Key=key)
        body = await response["Body"].read()
        await client.put_object(Bucket=remote.bucket, Key=key, Body=body, StorageClass="GLACIER")


def test_a_row_whose_object_is_archived_misses_alike_in_a_prediction_and_the_run(
    request: pytest.FixtureRequest,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """The row's one object is archived in GLACIER with no restore: S3 (moto) answers its HEAD
    and refuses its GET (403 ``InvalidObjectState``). The run's read (``fetch_row``) confirms it
    by HEAD, and its download is refused: an ``error`` miss naming the object, nothing
    downloaded. A prediction's read (``lookup_row`` with ``prediction``), which downloads nothing,
    meets the same kind of miss for the same object, from the storage class the HEAD reports,
    and names no download. A read that does not foresee the downloads finds a hit, as a pull's
    own download then meets the refusal."""
    remote = open_test_remote(request, "s3")
    assert isinstance(remote, storage.S3Remote)
    ran = _ran(clone_a, output_queue)
    assert _push_row(remote, clone_a, ran).outcome == "created"
    (archived,) = ran.objects
    asyncio.run(_helper_archive(remote, archived))
    outs = _info(clone_b)["outs"]
    foreseen_downloads = list[str]()

    looked_up = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            ran.key,
            outs,
            clone_b.files,
            published=cache.Published(clone_b.files),
            prediction=None,
        )
    )
    foreseen = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            ran.key,
            outs,
            clone_b.files,
            published=cache.Published(clone_b.files),
            prediction=workspace.Foreseen.empty(),
            downloaded=foreseen_downloads,
        )
    )
    fetched, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, ran.key, outs, clone_b.files)
    )

    assert isinstance(looked_up, run_cache.RowHit), looked_up
    assert isinstance(foreseen, run_cache.RowMiss), foreseen
    assert isinstance(fetched, run_cache.RowMiss), fetched
    named = f"object {archived} could not be downloaded: "
    assert [(miss.kind, miss.detail.startswith(named)) for miss in (foreseen, fetched)] == [
        ("error", True),
        ("error", True),
    ], (foreseen, fetched)
    assert foreseen_downloads == downloaded == []


def test_a_remote_row_brings_the_objects_its_run_read(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A6: clone A's run read an object by hash (``pivot.read_by_hash``), so its row lists it
    under ``reads``. Clone B downloads that object beside the output, and the lock it writes
    lists it under ``reads``, as clone A's does."""
    snapshot = test_reads._helper_put(clone_a.files, b"snapshot\n")
    for clone in (clone_a, clone_b):
        (clone.root / "raw.txt").write_text(f"{snapshot}\n")
    plain = _info(clone_a, _PINNED)
    pushed = _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    assert "reads" in pushed.entry
    assert pushed.entry["reads"] == [snapshot]
    assert len(pushed.objects) == 2, "the output and the object the run read"
    calls = _record(mocker, remote)

    result, _ = _execute(clone_b, _info(clone_b, _PINNED), output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert sorted(_downloaded(calls)) == pushed.objects
    assert shared._cached(clone_b.root) == set(pushed.objects)
    locked = _lock(clone_b)
    assert locked is not None
    assert "reads" in locked
    assert locked["reads"] == [snapshot]
    assert locked == _lock(clone_a)
    assert _row(result) == _filed(pushed.entry)
    assert _output(clone_b).read_text() == "SNAPSHOT\n"
    assert _runs(clone_b) == []


def test_a_remote_row_whose_objects_are_cached_downloads_nothing(
    remote: _Remote,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A7: clone B's cache holds the object the remote row names, and clone B has no lock and
    no local row. The stage is restored from the remote row as A4, and nothing is downloaded."""
    plain = _info(clone_b)
    pushed = _push(remote, clone_b, plain, _produce(clone_b, plain, output_queue))
    locked = _lock(clone_b)
    _lose_lock_and_outputs(clone_b)
    calls = _record(mocker, remote)

    result, _ = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _rows_read(calls) == [(_STAGE, pushed.key)]
    assert _downloaded(calls) == []
    assert "remote_hashes" not in _deferred(result), "nothing was fetched"
    assert _row(result) == _filed(pushed.entry)
    assert _output(clone_b).read_text() == "HELLO"
    assert locked is not None
    assert _lock(clone_b) == locked
    assert _runs(clone_b) == [""], "the stage function ran in the first run alone"


def test_a_no_commit_run_restores_from_the_remote_and_keeps_the_row(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """A18: under ``--no-commit`` the remote row restores the output and no lock is written.
    What the coordinator applies of the worker's result (``_deferred_writes_to_apply``) is the
    row, filed at the 16-hex key with the run id ``__remote__``, the fetched object for the
    remote index, and the ``nocommit:`` record every ``--no-commit`` run-cache restore files (the
    outputs restored and the inputs that chose them): no generation. The file hashes it saves are
    the dependency's and the restored output's, as after a local ``--no-commit`` restore. The
    cache holds the fetched object and no other."""
    plain = _info(clone_a)
    pushed = _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    info = _info(clone_b, no_commit=True)
    (output_hash,) = pushed.objects
    raw_hash, _ = cache.hash_file(clone_b.root / "raw.txt")

    result, _ = _execute(clone_b, info, output_queue, remote=_ref(remote))

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _runs(clone_b) == [], "the stage function never ran in clone B"
    assert _output(clone_b).read_text() == "HELLO"
    assert _lock(clone_b) is None, "a --no-commit run writes no lock"
    assert shared._cached(clone_b.root) == {output_hash}
    writes, file_hashes = engine_mod._deferred_writes_to_apply(result, no_commit=True)
    record = types.NoCommitRun(
        code_manifest=info["fingerprint"],
        dep_hashes={"raw": raw_hash},
        dep_isexec={"raw": False},
        params={},
        output_hashes={_STAGE: output_hash},
        output_isexec={_STAGE: False},
        output_paths={_STAGE: _output(clone_b).relative_to(clone_b.root).as_posix()},
    )
    assert writes == types.DeferredWrites(
        run_cache_input_hash=pushed.key[:16],
        run_cache_entry=_filed(pushed.entry),
        remote_hashes=[types.RemoteHashes(name=_REMOTE, url=remote.url, hashes=[output_hash])],
        no_commit_record=record,
    )
    root = clone_b.root.resolve()
    assert sorted(
        (pathlib.Path(entry[0]).relative_to(root).as_posix(), entry[-1]) for entry in file_hashes
    ) == [
        (_output(clone_b).relative_to(clone_b.root).as_posix(), output_hash),
        ("raw.txt", raw_hash),
    ]
    assert writes is not None
    _apply(clone_b, info, writes)
    with state.StateDB(clone_b.root / ".pivot", readonly=True) as db:
        assert db.lookup_run_cache(_STAGE, pushed.key[:16]) == _filed(pushed.entry)
        assert db.get_no_commit_record(_STAGE) == record
        assert db.remote_hashes_intersection(_REMOTE, {output_hash}) == {output_hash}


def test_two_stages_restoring_one_object_both_restore(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A19: two stages of clone B have rows on the remote that name one object, which clone
    B's cache lacks. While the first stage's download of it is starting, the second stage
    restores to its end: it downloads the object and publishes it. The first stage's download
    then checks its own bytes and keeps the file the second published, and both restore."""
    twin = _Stage(_shout, [helpers.artifact_ref(_TWIN)])
    pushed = dict[str, _Pushed]()
    for stage_name, stage in ((_STAGE, _SHOUT), (_TWIN, twin)):
        plain = _info(clone_a, stage)
        produced = _produce(clone_a, plain, output_queue, stage_name)
        pushed[stage_name] = _push(remote, clone_a, plain, produced, stage_name=stage_name)
    (shared_object,) = {*pushed[_STAGE].objects, *pushed[_TWIN].objects}
    published = cache.get_cache_path(clone_b.files, shared_object)
    twin_restores = list[tuple[types.StageResult, int]]()

    def restore_twin() -> None:
        twin_info = _info(clone_b, twin)
        restored, _ = _execute(clone_b, twin_info, output_queue, _TWIN, remote=_ref(remote))
        twin_restores.append((restored, published.stat().st_ino))

    calls = _record(mocker, remote)
    _before_first_download(mocker, remote, restore_twin)

    result, _ = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    ((twin_result, first_file),) = twin_restores
    assert (twin_result["status"], twin_result["reason"]) == _REMOTE_HIT
    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _downloaded(calls) == [shared_object, shared_object], "each stage downloaded it"
    assert published.stat().st_ino == first_file, "the second publish keeps the first file"
    assert published.read_bytes() == b"HELLO"
    assert _output(clone_b).read_text() == "HELLO"
    assert _output(clone_b, _TWIN).read_text() == "HELLO"
    assert _runs(clone_b) == [], "neither stage function ran in clone B"


def test_a_remote_row_with_an_inline_directory_is_a_named_unreadable_miss(
    remote: _Remote, clone_b: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """The row at the stage's run key records its directory output as an older pivot's rows do,
    its files inline under ``manifest``, and the remote holds those files. No pivot files such a
    row at a key this one computes, so no restore reads it: looking it up and fetching it are an
    unreadable miss naming the directory, and the stage runs."""
    info = _info(clone_b, _TREE)
    key = _run_key(clone_b, info)
    path = types.identity_key(_TREE.outs[0].identity)
    source = clone_b.root / "raw.txt"
    content_hash, file_stat = cache.hash_file(source)
    asyncio.run(remote.upload_file(source, content_hash))
    _put_row(
        remote,
        key,
        _json(
            {
                "run_id": "an-older-pivots-run",
                "output_hashes": [
                    {
                        "path": path,
                        "hash": "0" * 16,
                        "manifest": [
                            {"relpath": "a.txt", "hash": content_hash, "size": file_stat.st_size}
                        ],
                    }
                ],
            }
        ),
    )
    detail = f"the row cannot be read: the directory {path} lists its files inline"
    miss = run_cache.RowMiss("unreadable", detail)

    looked_up = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            key,
            info["outs"],
            clone_b.files,
            published=cache.Published(clone_b.files),
            prediction=None,
        )
    )
    assert looked_up == miss
    assert asyncio.run(run_cache.fetch_row(remote, _STAGE, key, info["outs"], clone_b.files)) == (
        miss,
        [],
    )
    result, settled = _execute(clone_b, info, output_queue, remote=_ref(remote))
    _ran_after_a_miss(result, settled, clone_b)
    assert _miss_detail(settled, remote.url, key) == detail


# =============================================================================
# A row that cannot restore is a miss the result names (A8-A13)
# =============================================================================


def _empty(row: dict[str, Any]) -> bytes:
    return b""


def _not_json(row: dict[str, Any]) -> bytes:
    return b"not json"


def _in_a_list(row: dict[str, Any]) -> bytes:
    return _json([row])


def _without_run_id(row: dict[str, Any]) -> bytes:
    return _json({"output_hashes": row["output_hashes"]})


def _with(row: dict[str, Any], **keys: object) -> bytes:
    """``row`` with each of ``keys`` set at its top level."""
    return _json({**row, **keys})


def _with_output(row: dict[str, Any], **keys: object) -> bytes:
    """``row`` with each of ``keys`` set in its one output entry."""
    (output,) = row["output_hashes"]
    return _json({**row, "output_hashes": [{**output, **keys}]})


def _misses(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mangle: Callable[[dict[str, Any]], bytes],
    named: tuple[str, ...],
) -> None:
    """Clone A runs the stage and its object goes to the remote; the row at the stage's key
    holds what ``mangle`` makes of the run's row. Check that clone B then runs the stage and
    returns a miss whose cause matches each pattern of ``named``."""
    plain = _info(clone_a)
    entry = _row(_produce(clone_a, plain, output_queue))
    _upload(remote, clone_a, _objects(entry, clone_a))
    key = _run_key(clone_a, plain)
    _put_row(remote, key, mangle(json.loads(run_history.serialize_to_bytes(entry))))

    result, settled = _execute(clone_b, _info(clone_b), output_queue, remote=_ref(remote))

    _ran_after_a_miss(result, settled, clone_b)
    detail = _miss_detail(settled, remote.url, key)
    for pattern in named:
        assert re.search(pattern, detail), (pattern, detail)


@pytest.mark.parametrize(
    ("mangle", "named"),
    [
        pytest.param(_empty, ("cannot be read", re.escape(shared._json_error(b""))), id="empty"),
        pytest.param(
            _not_json,
            ("cannot be read", re.escape(shared._json_error(b"not json"))),
            id="not-json",
        ),
        pytest.param(
            _in_a_list,
            ("cannot be read", re.escape("its JSON is list, not an object")),
            id="not-object",
        ),
        pytest.param(_without_run_id, (r"\brun_id\b",), id="missing-key"),
        pytest.param(
            functools.partial(_with, reads=["not-a-content-hash"]), (r"\breads\b",), id="bad-read"
        ),
        pytest.param(
            functools.partial(_with_output, hash="not-a-content-hash"),
            (r"\bhash\b",),
            id="bad-hash",
        ),
    ],
)
def test_an_unreadable_remote_row_is_a_named_miss(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mangle: Callable[[dict[str, Any]], bytes],
    named: tuple[str, ...],
) -> None:
    """A8 and A10: the row's bytes are empty, not JSON or a JSON list (the miss says the row
    cannot be read, and gives the parse error); or the row lacks ``run_id``, or a ``reads``
    item or an output's ``hash`` is no content hash (the miss names the field). The stage runs."""
    _misses(remote, clone_a, clone_b, output_queue, mangle, named)


@pytest.mark.parametrize(
    ("mangle", "named"),
    [
        pytest.param(
            functools.partial(_with, signature="0123456789abcdef"),
            (r"\bsignature\b",),
            id="top-level",
        ),
        pytest.param(
            functools.partial(_with_output, checksum="0123456789abcdef"),
            (r"\bchecksum\b",),
            id="output-entry",
        ),
    ],
)
def test_a_row_from_another_pivot_version_is_a_named_miss(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mangle: Callable[[dict[str, Any]], bytes],
    named: tuple[str, ...],
) -> None:
    """A9: the row is clone A's with one more key, at the top level or in its output entry, as
    a newer pivot might write. This pivot restores nothing from a row that holds a field it does
    not read: the miss names the field, and the stage runs."""
    _misses(remote, clone_a, clone_b, output_queue, mangle, named)


@pytest.mark.parametrize(
    ("mangle", "named"),
    [
        pytest.param(
            functools.partial(_with_output, path="skip/other"),
            (re.escape("skip/other"), re.escape(_STAGE)),
            id="other",
        ),
        pytest.param(functools.partial(_with, output_hashes=[]), (re.escape(_STAGE),), id="none"),
    ],
)
def test_a_row_for_other_outputs_is_a_named_miss(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mangle: Callable[[dict[str, Any]], bytes],
    named: tuple[str, ...],
) -> None:
    """A11: the row names an output the stage does not declare, or no output. The miss names
    the outputs the row holds and the outputs the stage declares, and the stage runs."""
    _misses(remote, clone_a, clone_b, output_queue, mangle, named)


def test_a_row_whose_object_the_remote_lacks_is_a_named_miss(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """A12: the stage has two outputs, and the remote holds its row and one of the two objects
    the row names. Nothing is restored, not the output whose object the remote holds either:
    the stage runs, and the miss names the object the remote lacks."""
    plain = _info(clone_a, _BOTH)
    produced = _produce(clone_a, plain, output_queue)
    lacking, held = _objects(_row(produced), clone_a)
    pushed = _push(remote, clone_a, plain, produced, objects=[held])

    result, settled = _execute(clone_b, _info(clone_b, _BOTH), output_queue, remote=_ref(remote))

    _ran_after_a_miss(result, settled, clone_b)
    assert lacking in _miss_detail(settled, remote.url, pushed.key)


def test_a_corrupt_remote_object_is_a_named_miss(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """A13: the stage has two outputs, and the remote holds its row, one object as pushed and,
    at the other's key, bytes that hash to another key. The download is discarded and nothing
    is restored: the stage runs, the miss names the object's hash, the hash its bytes on the
    remote have, and its delete, and the cache holds at that hash what the stage wrote."""
    plain = _info(clone_a, _BOTH)
    produced = _produce(clone_a, plain, output_queue)
    corrupt, sound = _objects(_row(produced), clone_a)
    pushed = _push(remote, clone_a, plain, produced, objects=[sound])
    tampered = tmp_path / "tampered"
    tampered.write_bytes(b"tampered")
    asyncio.run(remote.upload_file(tampered, corrupt))

    result, settled = _execute(clone_b, _info(clone_b, _BOTH), output_queue, remote=_ref(remote))

    _ran_after_a_miss(result, settled, clone_b)
    detail = _miss_detail(settled, remote.url, pushed.key)
    assert corrupt in detail
    assert test_reads._helper_hash(b"tampered") in detail
    assert "delete" in detail.lower()
    in_cache, _ = cache.hash_file(cache.get_cache_path(clone_b.files, corrupt))
    assert in_cache == corrupt, "the cache object is the stage's own output"


def test_a_restore_reports_a_later_connection_failure_before_a_corrupt_object(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    plain = _info(clone_a, _BOTH)
    pushed = _push(remote, clone_a, plain, _produce(clone_a, plain, output_queue))
    first, second = pushed.objects
    mocker.patch.object(
        remote,
        "download_batch",
        autospec=True,
        return_value=[
            types.TransferResult(hash=first, success=False, error="Hash mismatch"),
            types.TransferResult(
                hash=second, success=False, error="cannot connect", connection_failed=True
            ),
        ],
    )

    hit, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, pushed.key, plain["outs"], clone_b.files)
    )

    assert hit == run_cache.RowMiss(
        "unreachable", f"object {second} could not be downloaded: cannot connect"
    )
    assert downloaded == []


def test_a_row_whose_directory_listing_cannot_be_read_is_a_named_miss(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """The row names the stage's directory output by an object the remote holds whose bytes hash
    to its key but are no listing. The object is downloaded, and its listing cannot be read:
    nothing else is fetched, the stage runs, and the miss names the listing and why."""
    plain = _info(clone_a, _TREE)
    (output,) = _row(_produce(clone_a, plain, output_queue))["output_hashes"]
    not_a_listing = test_reads._helper_put(clone_a.files, b"not a listing\n")
    _upload(remote, clone_a, [not_a_listing])
    key = _run_key(clone_a, plain)
    row = {"run_id": "clone-a-run", "output_hashes": [{**output, "hash": not_a_listing}]}
    _put_row(remote, key, _json(row))

    result, settled = _execute(clone_b, _info(clone_b, _TREE), output_queue, remote=_ref(remote))

    _ran_after_a_miss(result, settled, clone_b)
    detail = _miss_detail(settled, remote.url, key)
    head = f"the listing {not_a_listing} of a directory the row names cannot be read: "
    assert detail.startswith(head), detail
    assert shared._cached(clone_b.root) == {not_a_listing, *_objects(_row(result), clone_b)}


# =============================================================================
# A remote that refuses, fails or cannot be reached (A14-A16)
# =============================================================================


def _row_read_fails(
    clone: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    url: str,
    named: tuple[str, ...],
) -> None:
    """Run the stage in ``clone`` with the remote at ``url``, whose reads fail. Check that the
    stage runs and returns a miss whose cause matches each pattern of ``named`` and holds no
    text of an HTTP client's exception."""
    info = _info(clone)
    key = _run_key(clone, info)

    result, settled = _execute(clone, info, output_queue, remote=run_cache.RemoteRef(_REMOTE, url))

    _ran_after_a_miss(result, settled, clone)
    detail = _miss_detail(settled, url, key)
    for pattern in named:
        assert re.search(pattern, detail), (pattern, detail)
    for text in _CLIENT_TEXTS:
        assert text not in detail, detail


@pytest.mark.parametrize(
    ("url", "reads_raise", "error", "named"),
    [
        pytest.param(
            "s3://row-bucket/test-prefix",
            _s3_reads_raise,
            rows._s3_error("AccessDenied", 403, "GetObject"),
            (r"(?i)access ?denied",),
            id="s3",
        ),
        pytest.param(
            "gs://row-bucket/test-prefix",
            _gcs_reads_raise,
            test_gcs_remote._response_error(403, rows._GCS_GET_DENIED),
            (r"storage\.objects\.get",),
            id="gcs",
        ),
    ],
)
def test_a_refused_row_read_is_a_named_miss(
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    reads_raise: Callable[[MockerFixture, pytest.MonkeyPatch, Exception], None],
    error: Exception,
    named: tuple[str, ...],
) -> None:
    """A14: the remote answers 403 to the row read. The stage runs, and the miss names what
    the remote refused: S3's ``AccessDenied``, the permission Google names."""
    reads_raise(mocker, monkeypatch, error)

    _row_read_fails(clone_b, output_queue, url, named)


@pytest.mark.parametrize(
    ("url", "reads_raise", "error", "named"),
    [
        pytest.param(
            "s3://row-bucket/test-prefix",
            _s3_reads_raise,
            rows._s3_error("InternalError", 500, "GetObject"),
            (r"InternalError|\b500\b",),
            id="s3",
        ),
        pytest.param(
            "gs://row-bucket/test-prefix",
            _gcs_reads_raise,
            test_gcs_remote._response_error(503, "Backend Error"),
            (r"\b503\b|Backend Error",),
            id="gcs",
        ),
    ],
)
def test_a_remote_error_on_the_row_read_is_a_named_miss(
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    reads_raise: Callable[[MockerFixture, pytest.MonkeyPatch, Exception], None],
    error: Exception,
    named: tuple[str, ...],
) -> None:
    """A16: the remote answers the row read with a server error, to the last retry. The stage
    runs, and the miss names the error."""
    reads_raise(mocker, monkeypatch, error)

    _row_read_fails(clone_b, output_queue, url, named)


@pytest.mark.parametrize(
    ("url", "reads_raise", "error", "kind"),
    [
        pytest.param(
            "s3://row-bucket/test-prefix",
            _s3_reads_raise,
            rows._s3_error("AccessDenied", 403, "GetObject"),
            "refused",
            id="s3-403",
        ),
        pytest.param(
            "s3://row-bucket/test-prefix",
            _s3_reads_raise,
            rows._s3_error("InternalError", 500, "GetObject"),
            "error",
            id="s3-500",
        ),
        pytest.param(
            "gs://row-bucket/test-prefix",
            _gcs_reads_raise,
            test_gcs_remote._response_error(403, rows._GCS_GET_DENIED),
            "refused",
            id="gcs-403",
        ),
        pytest.param(
            "gs://row-bucket/test-prefix",
            _gcs_reads_raise,
            test_gcs_remote._response_error(503, "Backend Error"),
            "error",
            id="gcs-503",
        ),
    ],
)
def test_a_failed_row_read_is_a_miss_of_its_kind(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    reads_raise: Callable[[MockerFixture, pytest.MonkeyPatch, Exception], None],
    error: Exception,
    kind: str,
) -> None:
    """A14 and A16 by the miss's kind: ``fetch_row`` calls a row read the remote refused (403)
    ``refused`` and one that failed otherwise ``error``, names the row, and downloads nothing.
    Neither is ``unreachable``, which would stop the run reading the remote."""
    reads_raise(mocker, monkeypatch, error)
    run_key = "0" * 64

    hit, downloaded = asyncio.run(
        run_cache.fetch_row(
            protocol.open_remote(url), _STAGE, run_key, [helpers.artifact_ref(_STAGE)], tmp_path
        )
    )

    assert isinstance(hit, run_cache.RowMiss)
    assert (hit.kind, downloaded) == (kind, [])
    assert f"/ac/{_STAGE}/{run_key}.json" in hit.detail, hit.detail


def test_a_row_body_that_breaks_off_is_a_named_miss(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """C8 (R5): S3 answers the row's get, then the body stream breaks off with an error
    botocore does not wrap (aiohttp's payload error). The backend turns it into its own error,
    so ``fetch_row`` names a miss of kind ``error`` (a connection was made) and downloads
    nothing; no exception reaches the worker."""
    stream = mocker.Mock()
    stream.read = mocker.AsyncMock(
        side_effect=aiohttp.ClientPayloadError("Response payload is not completed")
    )
    client = mocker.AsyncMock()
    client.get_object = mocker.AsyncMock(
        return_value={"Body": stream, "ContentLength": 64, "ETag": '"e"'}
    )
    entered = mocker.AsyncMock()
    entered.__aenter__.return_value = client
    mocker.patch.object(aioboto3.Session, "client", return_value=entered)
    url = "s3://row-bucket/test-prefix"
    run_key = "0" * 64

    hit, downloaded = asyncio.run(
        run_cache.fetch_row(
            protocol.open_remote(url), _STAGE, run_key, [helpers.artifact_ref(_STAGE)], tmp_path
        )
    )

    assert hit == run_cache.RowMiss(
        "error",
        f"S3 read error for {url}/ac/{_STAGE}/{run_key}.json: Response payload is not completed",
    )
    assert downloaded == []


def test_a_row_over_the_size_limit_is_unreadable(
    remote: _Remote, clone_b: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """C7: the remote holds, at the stage's key, an object one byte over the size a row may
    hold (``keys.MAX_ROW_BYTES``). The backend refuses it by the size it reports before the
    bytes are read, and the stage runs after a miss of kind ``unreadable`` naming that size."""
    info = _info(clone_b)
    key = _run_key(clone_b, info)
    limit = keys.MAX_ROW_BYTES
    _put_row(remote, key, b" " * (limit + 1))

    hit = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            key,
            info["outs"],
            clone_b.files,
            published=cache.Published(clone_b.files),
            prediction=None,
        )
    )
    result, settled = _execute(clone_b, info, output_queue, remote=_ref(remote))

    detail = (
        f"the row cannot be read: {_row_url(remote, key)} holds {limit + 1} bytes, more than "
        + f"the {limit} bytes a run-cache row may hold"
    )
    assert hit == run_cache.RowMiss("unreadable", detail)
    _ran_after_a_miss(result, settled, clone_b)
    assert _miss_detail(settled, remote.url, key) == detail


class _Submitted(NamedTuple):
    """The remote and decision of a stage the coordinator settled."""

    remote: run_cache.RemoteRef | None
    result: settle.Settled


def _submitted(submit: MockType) -> dict[str, _Submitted]:
    """Each stage's settle, paired with the remote it was asked to read. Settles run at once and
    return in the order they end, so each returned settle is joined to its call by its stage."""
    remotes = {call.args[0]: call.kwargs["remote"] for call in submit.call_args_list}
    settled = {
        result.decision.explanation["stage_name"]: result for result in submit.spy_return_list
    }
    assert len(remotes) == len(submit.call_args_list), "a stage was settled twice"
    assert remotes.keys() == settled.keys(), "a settle returned nothing for its stage"
    assert len(settled) == len(submit.spy_return_list), "a stage's settle returned twice"
    return {name: _Submitted(remote, settled[name]) for name, remote in remotes.items()}


def _chain_project(
    root: pathlib.Path, log: pathlib.Path, url: str, *, jobs: int | None = None
) -> None:
    """Make ``root`` the chain project of ``test_shared_run_cache``: p/first -> p/second ->
    p/third over in.txt, each stage function adding its stage's name to ``log``. Its one remote,
    ``origin``, is ``url``, and a failed request to it is not retried; ``jobs``, when given, is
    its ``remote.jobs``."""
    (root / "pipeline.py").write_text(shared._pipeline(log))
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    transfer = {"retries": 0} if jobs is None else {"retries": 0, "jobs": jobs}
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {_REMOTE: url}, "remote": transfer})
    )


@pytest.mark.parametrize(
    ("url", "env"),
    [
        pytest.param(
            "s3://unreachable-bucket/cache", {"AWS_ENDPOINT_URL": _REFUSED, **_AWS_KEYS}, id="s3"
        ),
        pytest.param(
            "gs://unreachable-bucket/cache", {"STORAGE_EMULATOR_HOST": _REFUSED}, id="gcs"
        ),
    ],
)
def test_an_unreachable_remote_is_named_once_and_every_stage_runs(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    url: str,
    env: dict[str, str],
) -> None:
    """A15: `pivot repro --remote-run-cache` on a chain of three stages whose remote refuses
    every connection. The first stage is sent to its worker with the remote; its worker cannot
    reach it, says so in its result and runs the stage. The coordinator logs the worker's line,
    which names the remote and its URL, once, and sends the two later stages with no remote:
    neither reads it, and each runs. No output holds an HTTP client's exception text. The line
    hides a URL's credentials."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    log = tmp_path / "stage-runs.log"
    submit = mocker.spy(settle, "settle_stage")

    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(root, log, url)
        result = runner.invoke(cli.cli, ["repro", "--remote-run-cache"])

    assert result.exit_code == 0, result.output
    assert shared._ran(log) == list(shared._CHAIN), "every stage ran"
    sent = _submitted(submit)
    assert {stage: submitted.remote for stage, submitted in sent.items()} == {
        "p/first": run_cache.RemoteRef(_REMOTE, url),
        "p/second": None,
        "p/third": None,
    }
    assert {
        stage: submitted.result.decision.outcome for stage, submitted in sent.items()
    } == dict.fromkeys(shared._CHAIN, "run")
    first = sent["p/first"].result
    assert first.remote_unreachable is True
    unreachable = first.remote_miss
    assert unreachable is not None
    assert unreachable.startswith(f"Remote '{_REMOTE}' ({url}) cannot be reached: "), unreachable
    assert unreachable.endswith(_UNREACHABLE_TAIL), unreachable
    assert "\n" not in unreachable
    for later in ("p/second", "p/third"):
        assert sent[later].result.remote_unreachable is False
        assert sent[later].result.remote_miss is None
    stderr = result.stderr.splitlines()
    assert [line for line in stderr if "cannot be reached" in line] == [unreachable]
    assert [line for line in stderr if "remote run cache miss" in line] == []
    for text in _CLIENT_TEXTS:
        assert text not in result.output, text
    credentialed = run_cache.RemoteRef(_REMOTE, "s3://user:secret@bucket/cache")
    assert run_cache.describe_miss(
        "p/first", credentialed, "0" * 64, run_cache.RowMiss("unreachable", "no route to host")
    ) == (
        "Remote 'origin' (s3://***@bucket/cache) cannot be reached: no route to host. "
        + "Pivot reads no more run-cache rows from it in this run; each stage runs."
    )


@contextlib.contextmanager
def _resetting_server(
    *, before_first_reset: Callable[[], None] | None = None
) -> Iterator[tuple[str, list[str]]]:
    """A local server that reads the head of each request, records its request line, then resets
    the connection (``SO_LINGER`` 1, 0, then close), as a remote whose connections break does.
    aiobotocore reports the reset (an aiohttp ``ClientConnectionError``) as botocore's
    ``EndpointConnectionError`` (``AIOHTTPSession.send``, read with ``inspect.getsource``), so an
    S3 row read of it is an ``unreachable`` miss, in a worker process too, which no patch of this
    process reaches. aiohttp sends an idempotent request once more after a reset, so each read is
    recorded twice (``ClientSession._request`` of aiohttp 3.13, read with ``inspect.getsource``).
    Optional ``before_first_reset`` gates the first reset. Yields its URL and request lines
    in the order they came."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    server.settimeout(0.2)
    stop = threading.Event()
    requests = list[str]()

    def serve() -> None:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            with connection:
                connection.settimeout(5)
                head = b""
                with contextlib.suppress(OSError):
                    while b"\r\n\r\n" not in head and (chunk := connection.recv(65536)):
                        head += chunk
                requests.append(head.partition(b"\r\n")[0].decode())
                if len(requests) == 1 and before_first_reset is not None:
                    before_first_reset()
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.getsockname()[1]}", requests
    finally:
        stop.set()
        thread.join()
        server.close()


# Three stages over in.txt: p/slow, and p/scored -> p/after. p/slow marks that it runs, then waits
# until p/after has run; p/scored, whose metric output no row restores, waits until p/slow runs,
# sleeps 2 s and marks that it ran; p/after marks that it ran. A mark is a file in ``marks``.
_OVERLAP_PIPELINE = """\
from __future__ import annotations

import os
import time
from typing import Annotated, TypedDict

from pivot import Pipeline, metric, stage

_MARKS = {marks!r}


def _mark(name: str) -> None:
    with open(os.path.join(_MARKS, name), "w"):
        pass


def _wait_for(name: str) -> None:
    deadline = time.monotonic() + 120
    while not os.path.exists(os.path.join(_MARKS, name)) and time.monotonic() < deadline:
        time.sleep(0.05)


class Scored(TypedDict):
    output: str
    score: Annotated[dict[str, float], metric]


@stage
def slow(text: str) -> str:
    _mark("slow")
    _wait_for("after")
    return text.upper()


@stage
def scored(text: str) -> Scored:
    _wait_for("slow")
    time.sleep(2)
    _mark("scored")
    return Scored(output=text.lower(), score={{"length": float(len(text))}})


@stage
def after(output: str) -> str:
    _mark("after")
    return output + "!"


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    slow(text)
    after(scored(text)["output"])
"""


def test_no_stage_started_after_the_remote_is_found_unreachable_reads_it(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A27: `pivot repro --remote-run-cache` with two workers, on an S3 remote whose every
    connection is reset (``_resetting_server``) and ``remote.retries`` 0. p/slow's settle reads
    its row and finds the remote unreachable, and p/slow runs until p/after has run, so its
    result comes last. p/scored reads no row (a metric output); it ends 2 s after p/slow's
    function started, and p/slow's settle had the finding before p/slow was dispatched, so the
    coordinator has had it for 2 s when p/scored's end starts p/after. p/after's settle reads no
    row: the remote is asked for p/slow's row alone, every stage runs, and the remote is named
    once on stderr, with p/slow's read."""
    url = "s3://unreachable-bucket/cache"
    marks = tmp_path / "marks"
    marks.mkdir()

    with (
        _resetting_server() as (endpoint, requests),
        conftest.isolated_pivot_dir(runner, tmp_path) as root,
    ):
        for name, value in {"AWS_ENDPOINT_URL": endpoint, **_AWS_KEYS}.items():
            monkeypatch.setenv(name, value)
        (root / "pipeline.py").write_text(_OVERLAP_PIPELINE.format(marks=str(marks)))
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("hello\n")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump(
                {"remotes": {_REMOTE: url}, "remote": {"retries": 0}, "core": {"max_workers": 2}}
            )
        )
        result = runner.invoke(cli.cli, ["repro", "--remote-run-cache"])
        assert result.exit_code == 0, result.output
        reported = runner.invoke(cli.cli, ["repro", "--jsonl"])
        assert reported.exit_code == 0, reported.output
        slow_row = keys.run_cache_key(
            "cache/", "p/slow", helpers.run_keys(reported.stdout)["p/slow"]
        )

    assert sorted(mark.name for mark in marks.iterdir()) == ["after", "scored", "slow"]
    assert set(requests) == {f"GET /unreachable-bucket/{slow_row} HTTP/1.1"}, requests
    stderr = result.stderr.splitlines()
    named = [line for line in stderr if "cannot be reached" in line]
    assert len(named) == 1, named
    assert named[0].startswith(
        f"Remote '{_REMOTE}' ({url}) cannot be reached: "
        + f"Cannot reach S3 to read s3://unreachable-bucket/{slow_row}: "
    ), named
    assert named[0].endswith(_UNREACHABLE_TAIL), named
    assert [line for line in stderr if "remote run cache miss" in line] == []


_LOCKED_PIPELINE = """\
from pathlib import Path
from typing import TypedDict

from pivot import Pipeline, stage

_MARKS = {marks!r}


@stage
def first() -> str:
    Path(_MARKS, "first").touch()
    return "first"


class Outputs(TypedDict):
    ready: str
    waiting: str


@stage
def second() -> Outputs:
    Path(_MARKS, "second").touch()
    return Outputs(ready="ready", waiting="waiting")


with Pipeline("p") as pipeline:
    first()
    second()
"""


def _stop_lock_probe(key: str, _mode: artifact_lock.LockMode, _elapsed: float) -> None:
    raise BlockingIOError(key)


def _wait_for_held_lock(
    service: artifact_lock.LocalFlockLockService, key: str, observed: threading.Event
) -> None:
    """Wait for the second stage's settle to hold its first output lock."""
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            with service.acquire_many(
                [artifact_lock.LockRequest(key=key, mode=artifact_lock.LockMode.WRITE)],
                on_status=_stop_lock_probe,
            ):
                pass
        except BlockingIOError:
            observed.set()
            return
        time.sleep(0.05)


def _release_after_mark(held: artifact_lock.LockHandle, mark: pathlib.Path) -> bool:
    """Release the second stage's settle after the first stage starts, even if the test must time
    out."""
    deadline = time.monotonic() + 30
    try:
        while time.monotonic() < deadline:
            if mark.exists():
                return True
            time.sleep(0.05)
        return False
    finally:
        held.release()


def test_a_dispatched_stage_waiting_for_a_lock_reads_no_row_after_the_finding(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A29: The first row read is in flight while the second stage's settle waits for its output
    lock. The second settle gets the lock only after the first read found the remote unreachable.
    Only the first stage reads a row; both stages run and stderr names the remote once."""
    url = "s3://unreachable-bucket/cache"
    marks = tmp_path / "marks"
    marks.mkdir()
    second_dispatched = threading.Event()

    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        service = artifact_lock.LocalFlockLockService(root / ".pivot" / "locks")
        # The second settle acquires its two output locks in key order: it holds "ready" and
        # waits for "waiting", so it reads no row until the first stage runs.
        wait_for_second = functools.partial(
            _wait_for_held_lock, service, "p/second:ready", second_dispatched
        )
        with (
            _resetting_server(before_first_reset=wait_for_second) as (endpoint, requests),
            service.acquire_many(
                [
                    artifact_lock.LockRequest(
                        key="p/second:waiting", mode=artifact_lock.LockMode.WRITE
                    )
                ]
            ) as held,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as threads,
        ):
            for name, value in {"AWS_ENDPOINT_URL": endpoint, **_AWS_KEYS}.items():
                monkeypatch.setenv(name, value)
            (root / "pipeline.py").write_text(_LOCKED_PIPELINE.format(marks=str(marks)))
            (root / ".pivot" / "config.yaml").write_text(
                yaml.safe_dump(
                    {
                        "remotes": {_REMOTE: url},
                        "remote": {"retries": 0},
                        "core": {"max_workers": 2},
                    }
                )
            )
            released = threads.submit(_release_after_mark, held, marks / "first")
            result = runner.invoke(cli.cli, ["repro", "--remote-run-cache"])
            assert result.exit_code == 0, result.output
            assert released.result(), (result.output, requests)
        reported = runner.invoke(cli.cli, ["repro", "--jsonl"])
        assert reported.exit_code == 0, reported.output
        first_row = keys.run_cache_key(
            "cache/", "p/first", helpers.run_keys(reported.stdout)["p/first"]
        )

    assert second_dispatched.is_set(), "the second settle did not take its first output lock"
    assert sorted(mark.name for mark in marks.iterdir()) == ["first", "second"], "both stages ran"
    assert set(requests) == {f"GET /unreachable-bucket/{first_row} HTTP/1.1"}, requests
    named = [line for line in result.stderr.splitlines() if "cannot be reached" in line]
    assert len(named) == 1 and f"Remote '{_REMOTE}' ({url})" in named[0], named
    assert "remote run cache miss" not in result.stderr, result.stderr


class _ConsecutiveRemoteRuns:
    """Send one request at a time, wait for each run to go idle, and keep the run key each
    stage's completion reports."""

    remote: run_cache.RemoteRef
    idle: tuple[anyio.Event, anyio.Event]
    run_keys: dict[str, str]
    _finished: int

    def __init__(self, remote: run_cache.RemoteRef) -> None:
        self.remote = remote
        self.idle = (anyio.Event(), anyio.Event())
        self.run_keys = {}
        self._finished = 0

    async def run(self, send: MemoryObjectSendStream[InputEvent]) -> None:
        for stage, idle in zip(("p/first", "p/second"), self.idle, strict=True):
            await sources.OneShotSource(
                stages=[stage],
                force=False,
                reason="test",
                max_workers=1,
                remote_run_cache=self.remote,
            ).run(send)
            await idle.wait()

    async def handle(self, event: OutputEvent) -> None:
        if event["type"] == "stage_completed" and "run_key" in event:
            run_key = event["run_key"]
            if run_key is not None:
                self.run_keys[event["stage"]] = run_key
        if event["type"] == "engine_state_changed" and event["state"] == EngineState.IDLE:
            self.idle[self._finished].set()
            self._finished += 1

    async def close(self) -> None:
        pass


@pytest.mark.anyio
async def test_a_second_run_of_one_engine_reads_the_remote_again(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed read in one run does not prevent a different stage from reading in the next."""
    url = "s3://unreachable-bucket/cache"
    log = tmp_path / "stage-runs.log"
    with (
        _resetting_server() as (endpoint, requests),
        conftest.isolated_pivot_dir(runner, tmp_path) as root,
    ):
        for name, value in {"AWS_ENDPOINT_URL": endpoint, **_AWS_KEYS}.items():
            monkeypatch.setenv(name, value)
        _chain_project(root, log, url)
        pipeline = discovery.discover_pipeline(root)
        assert pipeline is not None, "the test project should define a pipeline"
        runs = _ConsecutiveRemoteRuns(run_cache.RemoteRef(_REMOTE, url))
        async with engine_mod.Engine(pipeline=pipeline) as eng:
            eng.add_source(runs)
            eng.add_sink(runs)
            async with anyio.create_task_group() as tg:
                tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
                with anyio.move_on_after(45):
                    await runs.idle[-1].wait()
                tg.cancel_scope.cancel()
        assert runs.idle[-1].is_set(), "the second run did not finish"
        rows = (
            keys.run_cache_key("cache/", stage, runs.run_keys[stage])
            for stage in ("p/first", "p/second")
        )
        expected = {f"GET /unreachable-bucket/{row} HTTP/1.1" for row in rows}

    assert shared._ran(log) == ["p/first", "p/second"], "both stages ran in the same engine"
    assert set(requests) == expected, requests


def test_each_project_scope_reads_rows_with_its_own_remote_retries(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two projects read in one process, each inside ``api.project_scope`` as ``pivot.api``
    reads a project: A with ``remote.retries: 1``, then B with ``remote.retries: 0``. A row
    read's S3 client takes the retries of the project read at that moment. Every connection is
    reset (``_resetting_server``), so botocore sends A's get twice and B's once, and aiohttp sends
    each of those once more: four request lines for A, then two more for B. Both phases are
    asserted, so S3 settings this process built before the test cannot pass it."""
    roots = dict[int, pathlib.Path]()
    for retries in (1, 0):
        root = tmp_path / f"retries-{retries}"
        (root / ".pivot").mkdir(parents=True)
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remote": {"retries": retries}})
        )
        roots[retries] = root
    remote = storage.S3Remote("s3://reset-bucket/cache/")
    row = f"GET /reset-bucket/{keys.run_cache_key('cache/', _STAGE, '0' * 64)} HTTP/1.1"
    seen = list[int]()
    with _resetting_server() as (endpoint, requests):
        for name, value in {"AWS_ENDPOINT_URL": endpoint, **_AWS_KEYS}.items():
            monkeypatch.setenv(name, value)
        for retries in (1, 0):
            with (
                api.project_scope(roots[retries]),
                pytest.raises(exceptions.RemoteUnreachableError, match="^Cannot reach S3 to read "),
            ):
                asyncio.run(remote.get_run_cache_entry(_STAGE, "0" * 64))
            seen.append(len(requests))

    assert seen[0] == 4, f"retries 1 sends the get twice, each twice: {requests}"
    assert seen[1] - seen[0] == 2, f"retries 0 sends the get once, twice: {requests}"
    assert set(requests) == {row}, requests


class _Silent(NamedTuple):
    """A server that accepts each connection and never answers (``_silent_server``)."""

    url: str
    hang_up: Callable[[], None]
    """Closes each connection it accepted, as a server that goes away does."""


def _helper_close_each(connections: list[socket.socket]) -> None:
    for connection in connections:
        connection.close()


@contextlib.contextmanager
def _silent_server(on_request: Callable[[], None] | None = None) -> Iterator[_Silent]:
    """A local server that accepts each connection, reads the head of its request and never
    answers, as a hung server or a proxy whose upstream is gone does. ``on_request`` is called
    once the head of each request has arrived."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    server.settimeout(0.2)
    stop = threading.Event()
    held = list[socket.socket]()

    def accept() -> None:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            held.append(connection)
            connection.settimeout(5)
            head = b""
            with contextlib.suppress(OSError):
                while b"\r\n\r\n" not in head and (chunk := connection.recv(65536)):
                    head += chunk
            if b"\r\n\r\n" in head and on_request is not None:
                on_request()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        yield _Silent(
            f"http://127.0.0.1:{server.getsockname()[1]}",
            functools.partial(_helper_close_each, held),
        )
    finally:
        stop.set()
        thread.join()
        _helper_close_each(held)
        server.close()


@pytest.mark.parametrize("kind", ["s3", "gcs"])
def test_a_remote_that_never_answers_a_row_read_is_unreachable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, kind: str
) -> None:
    """A remote that accepts each connection and never answers: once its row read times out
    after ``remote.retries``, the read is an ``unreachable`` miss, as a refused connection is
    (A15), in the worker (``fetch_row``) and in the walk (``lookup_row``) alike, so a run names
    the remote once and reads no more rows from it (design item 7: an outage costs one ask). Read
    as an ``error`` miss, each stage of a run asks it again and waits out every read (found by
    the tester on GCS: `pivot repro --remote-run-cache` took 61 s a stage at ``remote.retries``
    0, and one row read took 717 s at the default 10). The read timeout is cut to 1 s here."""
    monkeypatch.setattr(gcs, "STREAM_READ_TIMEOUT", 1)
    monkeypatch.setattr(storage, "STREAM_READ_TIMEOUT", 1)
    mocker.patch.object(config, "get_remote_retries", return_value=0)
    clone = _clone(tmp_path / "project")
    outs = _info(clone)["outs"]
    with _silent_server() as silent:
        url = silent.url
        remote: _Remote
        if kind == "s3":
            for name, value in {"AWS_ENDPOINT_URL": url, **_AWS_KEYS}.items():
                monkeypatch.setenv(name, value)
            remote = storage.S3Remote("s3://silent-bucket/cache/")
        else:
            monkeypatch.setenv("STORAGE_EMULATOR_HOST", url)
            remote = gcs.GCSRemote("gs://silent-bucket/cache/")
        fetched, downloaded = asyncio.run(
            run_cache.fetch_row(remote, _STAGE, "0" * 64, outs, clone.files)
        )
        looked_up = asyncio.run(
            run_cache.lookup_row(
                remote,
                _STAGE,
                "0" * 64,
                outs,
                clone.files,
                published=cache.Published(clone.files),
                prediction=None,
            )
        )

    assert downloaded == []
    for miss in (fetched, looked_up):
        assert isinstance(miss, run_cache.RowMiss)
        assert miss.kind == "unreachable", miss
        for text in _CLIENT_TEXTS:
            assert text not in miss.detail, text


def _helper_locks_free(info: worker.WorkerStageInfo) -> bool:
    """Whether every artifact lock the stage of ``info`` takes can be taken at once: none is
    held. A set stop flag ends the attempt where one is held."""
    taken = threading.Event()
    taken.set()
    service = artifact_lock.LocalFlockLockService(info["state_dir"] / "locks")
    requests = artifact_lock.expand_lock_requests(info["deps"], info["outs"], info["project_root"])
    try:
        service.acquire_many(requests, stop=taken).release()
    except exceptions.RunStopped:
        return False
    return True


# A read timeout no run of this test waits out: only the stop flag can end the settle's read
_NEVER_ANSWERED = 3600


def test_a_stopped_run_ends_a_settles_row_read_the_remote_never_answers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A remote that accepts each connection and never answers, whose row read times out only
    after an hour: a settle reading the stage's row there ends with ``RunStopped`` once its
    run's stop flag is set, which the remote sets once the read's request reaches it, and holds
    no artifact lock. A settle that the flag does not end waits out that hour, so
    ``helpers.call_without_waiting`` hangs up the remote's connections and fails the test."""
    monkeypatch.setattr(storage, "STREAM_READ_TIMEOUT", _NEVER_ANSWERED)
    mocker.patch.object(config, "get_remote_retries", return_value=0)
    clone = _clone(tmp_path / "project")
    info = _info(clone)
    stop = threading.Event()
    with _silent_server(on_request=stop.set) as silent:
        for name, value in {"AWS_ENDPOINT_URL": silent.url, **_AWS_KEYS}.items():
            monkeypatch.setenv(name, value)
        remote = run_cache.RemoteRef(_REMOTE, storage.S3Remote("s3://silent-bucket/cache/").url)
        settling = functools.partial(
            settle.settle_stage,
            _STAGE,
            helpers.settle_request(info, _STAGE),
            clone.cache,
            remote=remote,
            remote_unreachable=threading.Event(),
            stop=stop,
        )
        with pytest.raises(exceptions.RunStopped):
            helpers.call_without_waiting(settling, silent.hang_up)

    assert _helper_locks_free(info), "the stopped settle left an artifact lock held"


# =============================================================================
# A stage the run cache never restores, and the option off (A17, A22)
# =============================================================================


def _nothing(clone: _Clone, output_queue: mp.Queue[types.OutputMessage]) -> None:
    """Leave ``clone`` with no lock."""


def _marked_lock(clone: _Clone, output_queue: mp.Queue[types.OutputMessage]) -> None:
    """Give ``clone`` the lock that a run which imported a module its fingerprint does not
    cover writes: the lock of a run, with a rerun mark in its code manifest."""
    plain = _info(clone)
    _produce(clone, plain, output_queue)
    stage_lock = _stage_lock(clone)
    locked = stage_lock.read(foresee=None)
    assert locked is not None
    locked["code_manifest"] = {
        **locked["code_manifest"],
        f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}company.local": "",
    }
    stage_lock.write(locked, outs=plain["outs"])


@pytest.mark.parametrize(
    ("stage", "flags", "arrange", "reason", "runs"),
    [
        pytest.param(_SCORED, {}, _nothing, "No previous run", [""], id="metric-output"),
        pytest.param(_COUNTED, {}, _nothing, "No previous run", [""], id="incremental-output"),
        pytest.param(
            _SHOUT,
            {"unsafe_fingerprint": True},
            _nothing,
            "No previous run",
            [""],
            id="unsafe-fingerprint",
        ),
        pytest.param(
            _SHOUT,
            {},
            _marked_lock,
            "Previous run imported modules its fingerprint does not cover: company.local",
            ["", "skip/consume.txt"],
            id="rerun-mark",
        ),
        pytest.param(_SHOUT, {"force": True}, _nothing, "forced", [""], id="force"),
    ],
)
def test_a_stage_the_run_cache_never_restores_reads_no_remote_row(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    stage: _Stage,
    flags: dict[str, bool],
    arrange: Callable[[_Clone, mp.Queue[types.OutputMessage]], None],
    reason: str,
    runs: list[str],
) -> None:
    """A17: the stage has a metric output, an incremental output, an unsafe fingerprint, a lock
    with a rerun mark, or is forced. Clone A ran it plainly, and the remote holds at its key a
    row that names every output of clone A's lock, with each of those objects clone A's cache
    holds. The run cache never restores such a stage, so the remote receives no call and the
    stage runs for its run reason."""
    plain = _info(clone_a, stage)
    _produce(clone_a, plain, output_queue)
    locked = _lock(clone_a)
    assert locked is not None
    row = run_history.RunCacheEntry(
        run_id="clone-a-run",
        output_hashes=[
            run_history.output_hash_to_entry(types.identity_key(identity), output_hash)
            for identity, output_hash in locked["output_hashes"].items()
        ],
    )
    _upload(remote, clone_a, shared._cached(clone_a.root).intersection(_objects(row, clone_a)))
    _put_row(remote, _run_key(clone_a, plain), run_history.serialize_to_bytes(row))
    arrange(clone_b, output_queue)
    calls = _record(mocker, remote)

    result, settled = _execute(
        clone_b, _info(clone_b, stage, **flags), output_queue, remote=_ref(remote)
    )

    assert (result["status"], result["reason"]) == (types.StageStatus.RAN, reason)
    assert calls == [], "the remote is not read for a stage the run cache never restores"
    assert settled.remote_miss is None
    assert settled.remote_unreachable is False
    assert _runs(clone_b) == runs


def _push_chain_stage(remote: _Remote, clone: _Clone, stage_name: str, run_key: str) -> None:
    """Put on ``remote`` what a push of ``stage_name`` of the chain project at ``clone`` sends,
    once a `pivot repro` ran there and reported ``run_key`` for it: each object its local row
    names, then that row's bytes at that 64-hex run key."""
    with state.StateDB(clone.root / ".pivot", readonly=True) as db:
        body = dict(db.list_run_cache_rows())[f"{stage_name}:{run_key[:16]}"]
    _upload(remote, clone, _objects(run_history.deserialize_run_cache_entry(body), clone))
    _put_row(remote, run_key, body, stage_name)


def test_without_the_option_repro_reads_no_remote_row(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """A22: one clone ran the chain, and the remote, the project's default, holds each stage's
    row and objects. In a second clone, with no lock, cache object or state, `pivot repro`
    without the option (``remote.run_cache`` unset) sends each stage to its worker with no
    remote and calls no remote method itself: every stage runs, at the keys the remote holds
    rows for."""
    log = tmp_path / "stage-runs.log"
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(root, log, remote.url)
        ran = runner.invoke(cli.cli, ["repro", "--jsonl"])
        assert ran.exit_code == 0, ran.output
        clone = _Clone(root, root / ".pivot" / "cache")
        pushed = {stage: helpers.run_keys(ran.stdout)[stage] for stage in shared._CHAIN}
        for stage, run_key in pushed.items():
            _push_chain_stage(remote, clone, stage, run_key)
    submit = mocker.spy(settle, "settle_stage")
    calls = _record(mocker, remote)

    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(root, log, remote.url)
        result = runner.invoke(cli.cli, ["repro", "--jsonl"])
        assert result.exit_code == 0, result.output
        keys_run = helpers.run_keys(result.stdout)

    assert keys_run == pushed, "the remote holds a row at each stage's key"
    assert shared._ran(log) == [*shared._CHAIN, *shared._CHAIN], "every stage ran again"
    sent = _submitted(submit)
    assert {stage: submitted.remote for stage, submitted in sent.items()} == dict.fromkeys(
        shared._CHAIN
    )
    assert {
        stage: submitted.result.decision.outcome for stage, submitted in sent.items()
    } == dict.fromkeys(shared._CHAIN, "run")
    for submitted in sent.values():
        assert submitted.result.remote_miss is None
        assert submitted.result.remote_unreachable is False
    assert calls == [], "the command's own process reads nothing from the remote"
    assert "remote run cache" not in result.output


# =============================================================================
# Table B: pushing a stage's row (run_cache.push_row)
# =============================================================================

# The concurrency each push here asks of the backend
_JOBS = 4


class _Ran(NamedTuple):
    """A run of the stage in a clone, filed as the coordinator files it, and what a push of it
    sends."""

    key: str  # the stage's 64-hex run key
    entry: run_history.RunCacheEntry  # the local row
    body: bytes  # the row's bytes (``serialize_to_bytes``)
    objects: list[str]  # the stage's objects (``blobs.stage_objects`` of its lock), sorted


def _ran(
    clone: _Clone, output_queue: mp.Queue[types.OutputMessage], stage: _Stage = _SHOUT
) -> _Ran:
    """Run ``stage`` in ``clone`` and file its deferred writes: its lock, its objects and its
    local row."""
    info = _info(clone, stage)
    result = _produce(clone, info, output_queue)
    _apply(clone, info, _deferred(result))
    entry = _row(result)
    locked = _lock(clone)
    assert locked is not None
    objects = blobs.stage_objects(locked, info["outs"], _stage_lock(clone), clone.files)
    assert objects == _objects(entry, clone), "the stage's objects are the ones its row names"
    return _Ran(_run_key(clone, info), entry, run_history.serialize_to_bytes(entry), objects)


def _push_row(remote: _Remote, clone: _Clone, ran: _Ran) -> run_cache.RowPush:
    """Push ``ran``'s objects and row from ``clone``'s cache (``run_cache.push_row``), each
    listing they name in that cache."""
    return asyncio.run(
        run_cache.push_row(
            remote,
            clone.files,
            _STAGE,
            ran.key,
            ran.entry,
            ran.objects,
            jobs=_JOBS,
            unstored=dict[str, bytes](),
        )
    )


def _row_url(remote: _Remote, run_key: str) -> str:
    """The row of the stage at ``run_key`` on ``remote``, as a message names it."""
    return f"{remote.url}/ac/{_STAGE}/{run_key}.json"


def _stored(remote: _Remote, run_key: str) -> bytes | None:
    """The bytes of the stage's row at ``run_key`` on ``remote``, or None when it has none."""
    row = asyncio.run(remote.get_run_cache_entry(_STAGE, run_key))
    return None if row is None else row.body


def _on_remote(remote: _Remote, hashes: Iterable[str]) -> set[str]:
    """Which of ``hashes`` ``remote`` holds."""
    held = asyncio.run(remote.bulk_exists(sorted(hashes)))
    return {content_hash for content_hash, present in held.items() if present}


def _methods(calls: list[_Call]) -> list[str]:
    return [call.method for call in calls]


def _uploaded(calls: list[_Call]) -> list[str]:
    """Each object an upload sent, in call order."""
    return [
        content_hash
        for call in calls
        if call.method == "upload_batch"
        for _, content_hash in call.arguments["items"]
    ]


class _Bucket(NamedTuple):
    """The backend's own client on a remote's bucket (``test_run_cache_rows``), and a write that
    asks no precondition."""

    backend: rows._Backend
    put: Callable[[str, bytes], Awaitable[object]]


@contextlib.asynccontextmanager
async def _bucket(remote: _Remote) -> AsyncIterator[_Bucket]:
    """``remote``'s bucket through the backend's own client, to see and change what it holds
    apart from the calls under test (the environment names the server)."""
    if isinstance(remote, storage.S3Remote):
        async with aioboto3.Session().client("s3", region_name="us-east-1") as client:
            s3 = remote

            async def put_s3(name: str, body: bytes) -> object:
                return await client.put_object(Bucket=s3.bucket, Key=name, Body=body)

            yield _Bucket(rows._s3_backend(remote, client), put_s3)
        return
    async with aiohttp.ClientSession() as session:
        client = gcloud_storage.Storage(session=session)
        bucket_name = remote.bucket

        async def put_gcs(name: str, body: bytes) -> object:
            return await client.upload(bucket_name, name, body)

        yield _Bucket(rows._gcs_backend(remote, client), put_gcs)


def _row_name(remote: _Remote, run_key: str, stage_name: str = _STAGE) -> str:
    return keys.run_cache_key(remote.prefix, stage_name, run_key)


async def _overwrite_row(remote: _Remote, run_key: str, body: bytes) -> None:
    """Another writer puts ``body`` at the stage's row at ``run_key``, whatever is there."""
    async with _bucket(remote) as bucket:
        await bucket.put(_row_name(remote, run_key), body)


async def _delete_row(remote: _Remote, run_key: str) -> None:
    async with _bucket(remote) as bucket:
        await bucket.backend.delete(_row_name(remote, run_key))


def _lose_on_remote(remote: _Remote, hashes: Iterable[str]) -> None:
    """Delete each object of ``hashes`` from ``remote``, as a hand on the bucket would."""

    async def lose() -> None:
        async with _bucket(remote) as bucket:
            for content_hash in hashes:
                await bucket.backend.delete(keys.hash_to_key(remote.prefix, content_hash))

    asyncio.run(lose())


def _row_names(remote: _Remote) -> list[str]:
    """Every object name under the remote's ``ac/``, sorted."""

    async def names() -> list[str]:
        async with _bucket(remote) as bucket:
            return await bucket.backend.names(f"{remote.prefix}ac/")

    return asyncio.run(names())


def _around_row_reads(
    mocker: MockerFixture,
    remote: _Remote,
    *,
    before: list[Callable[[], Awaitable[None]]] | None = None,
    after: list[Callable[[], Awaitable[None]]] | None = None,
) -> None:
    """Run the next hook of ``before`` as each row read (``get_run_cache_entry``) of the
    backend of ``remote`` starts, and the next of ``after`` once it has read: another writer
    acting between the push's calls. Installed after ``_record``, the read is still recorded."""
    backend = type(remote)
    read = backend.get_run_cache_entry
    pending_before = list(before or [])
    pending_after = list(after or [])

    async def reading(self: _Remote, stage_name: str, run_key: str) -> keys.RowVersion | None:
        if pending_before:
            await pending_before.pop(0)()
        row = await read(self, stage_name, run_key)  # pyright: ignore[reportArgumentType] - self is the backend's instance
        if pending_after:
            await pending_after.pop(0)()
        return row

    mocker.patch.object(backend, "get_run_cache_entry", reading)


def _rewritten(entry: run_history.RunCacheEntry, run_id: str) -> bytes:
    """``entry``'s bytes, as another writer's run ``run_id`` made them."""
    return run_history.serialize_to_bytes({**entry, "run_id": run_id})


def test_a_push_writes_the_row_after_the_backend_confirms_its_objects(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B1: the remote holds every object of the stage. The push asks the backend for each of
    them, uploads nothing, and creates the row at the stage's 64-hex run key: created."""
    ran = _ran(clone_a, output_queue)
    _upload(remote, clone_a, ran.objects)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush("created", 0, "")
    assert _methods(calls) == ["bulk_exists", "put_run_cache_entry"]
    assert calls[0].arguments["hashes"] == ran.objects
    assert calls[1].arguments == {"stage_name": _STAGE, "run_key": ran.key, "body": ran.body}
    assert _stored(remote, ran.key) == ran.body


def test_a_push_uploads_missing_objects_before_the_row(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B2: the stage has two outputs and the remote holds one. The push uploads the other, and
    writes the row only after that upload."""
    ran = _ran(clone_a, output_queue, _BOTH)
    held, missing = ran.objects
    _upload(remote, clone_a, [held])
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush("created", 1, "")
    assert _methods(calls) == ["bulk_exists", "upload_batch", "put_run_cache_entry"]
    assert _uploaded(calls) == [missing]
    assert _on_remote(remote, ran.objects) == set(ran.objects)
    assert _stored(remote, ran.key) == ran.body


def test_a_push_whose_object_is_nowhere_writes_no_row_and_fails(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B4: the stage's object is in neither the local cache nor the remote, and another row is
    at the key. The push fails naming the object, writes no row and leaves that row as it
    was."""
    ran = _ran(clone_a, output_queue)
    (lost,) = ran.objects
    _lose_objects(clone_a, ran.objects)
    other = _rewritten(ran.entry, "another-run")
    _put_row(remote, ran.key, other)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush(
        "failed", 0, f"object {lost} is in neither the local cache nor the remote"
    )
    assert _methods(calls) == ["bulk_exists"]
    assert _stored(remote, ran.key) == other


# The method that uploads one object, per backend
_UPLOAD_ONE = {storage.S3Remote: "_upload_one", gcs.GCSRemote: "_upload"}


def test_a_failed_object_upload_writes_no_row_and_fails(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B5: the remote refuses the upload of the stage's object (403). The push fails naming the
    object and the error, and writes no row."""
    ran = _ran(clone_a, output_queue)
    (missing,) = ran.objects
    refusal = exceptions.RemoteAccessDeniedError("Access denied (403): storage.objects.create")
    mocker.patch.object(type(remote), _UPLOAD_ONE[type(remote)], side_effect=refusal)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush(
        "failed",
        0,
        f"object {missing} could not be uploaded: {exceptions.describe_error(refusal)}",
    )
    assert _methods(calls) == ["bulk_exists", "upload_batch"]
    assert _stored(remote, ran.key) is None


def test_a_failed_row_put_fails_the_push(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B6: the remote refuses the row's create (403). The push fails naming the row and the
    error."""
    ran = _ran(clone_a, output_queue)
    _upload(remote, clone_a, ran.objects)
    refusal = exceptions.RemoteAccessDeniedError("Access denied (403): storage.objects.create")
    mocker.patch.object(type(remote), "put_run_cache_entry", side_effect=refusal)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush(
        "failed",
        0,
        f"the row {_row_url(remote, ran.key)} could not be written: "
        + exceptions.describe_error(refusal),
    )
    assert _stored(remote, ran.key) is None


def test_a_second_push_of_one_key_keeps_the_row(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B7: a second push of the same run finds its own row at the key (the create answers
    False), reads it, finds the same bytes, and replaces nothing: already on the remote."""
    ran = _ran(clone_a, output_queue)
    assert _push_row(remote, clone_a, ran) == run_cache.RowPush("created", 1, "")
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush("already", 0, "")
    assert _methods(calls) == ["bulk_exists", "put_run_cache_entry", "get_run_cache_entry"]
    assert _stored(remote, ran.key) == ran.body


def test_a_second_push_with_other_outputs_keeps_a_complete_first_row(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B8: a stage that writes other bytes on each run. Clone A pushed its row; clone B's run, at
    the same key, sends its own object, then finds clone A's row there, with other bytes, and
    every object it names on the remote: clone A's row stays byte for byte, already."""
    first = _ran(clone_a, output_queue, _STAMPED)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    second = _ran(clone_b, output_queue, _STAMPED)
    assert (second.key, second.objects != first.objects) == (first.key, True)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush("already", 1, "")
    assert _methods(calls) == [
        "bulk_exists",
        "upload_batch",
        "put_run_cache_entry",
        "get_run_cache_entry",
        "bulk_exists",
    ]
    assert calls[-1].arguments["hashes"] == first.objects
    assert _stored(remote, first.key) == first.body


@pytest.mark.parametrize("stage", [_SHOUT, _TREE], ids=["file", "directory"])
def test_a_push_asks_the_remote_once_for_objects_another_writers_row_shares(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    stage: _Stage,
) -> None:
    """Another writer's row is at the stage's key, with clone A's outputs and another run id
    (as a row restored from the remote is filed with another), and the remote holds its objects.
    Clone A's push asks the backend once for its objects, which are that row's too, finds that
    row, and asks nothing more before it keeps it: already on the remote, nothing sent."""
    ran = _ran(clone_a, output_queue, stage)
    _upload(remote, clone_a, ran.objects)
    theirs = _rewritten(ran.entry, "other-writer")
    assert theirs != ran.body
    _put_row(remote, ran.key, theirs)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush("already", 0, "")
    assert _methods(calls) == ["bulk_exists", "put_run_cache_entry", "get_run_cache_entry"]
    assert _stored(remote, ran.key) == theirs


def test_a_push_resends_the_lost_object_of_an_existing_row(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    tmp_path: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """B28: clone A pushed its row; the remote then lost the object it names. Clone B's run made
    the same bytes, so its cache holds that object: its push sends it again and keeps the row
    byte for byte (repaired, one object sent), and a fresh clone then restores from it."""
    first = _ran(clone_a, output_queue)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    _lose_on_remote(remote, first.objects)
    second = _ran(clone_b, output_queue)
    assert second.objects == first.objects

    pushed = _push_row(remote, clone_b, second)
    fresh = _clone(tmp_path / "c" / "project")
    restored, _ = _execute(fresh, _info(fresh), output_queue, remote=_ref(remote))

    assert pushed == run_cache.RowPush("repaired", 1, "")
    assert _stored(remote, first.key) == first.body
    assert (restored["status"], restored["reason"]) == _REMOTE_HIT


def test_a_push_resends_an_existing_rows_lost_object_that_this_run_did_not_produce(
    remote: _Remote,
    clone_a: _Clone,
    tmp_path: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """B28 (repair): clone A pushed a row whose object the remote later lost, then forced a
    rerun at the same key that produced other bytes; clone A's cache still holds the existing
    row's object alongside the new run's. Because the two runs produced different objects, the
    initial object send uploads only the new run's object, and ``push_row``'s repair must
    re-send the existing row's lost object from the local cache: outcome ``repaired``, two
    objects sent, the existing row stays byte for byte, and a fresh clone restores its bytes."""
    first = _ran(clone_a, output_queue, _STAMPED)
    first_bytes = _output(clone_a).read_bytes()
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    _lose_on_remote(remote, first.objects)
    second_info = _info(clone_a, _STAMPED, force=True)
    second_result = _produce(clone_a, second_info, output_queue)
    _apply(clone_a, second_info, _deferred(second_result))
    second_entry = _row(second_result)
    second_objects = _objects(second_entry, clone_a)
    assert second_objects != first.objects
    second = _Ran(
        first.key, second_entry, run_history.serialize_to_bytes(second_entry), second_objects
    )

    pushed = _push_row(remote, clone_a, second)
    fresh = _clone(tmp_path / "c" / "project")
    restored, _ = _execute(fresh, _info(fresh, _STAMPED), output_queue, remote=_ref(remote))

    assert pushed == run_cache.RowPush("repaired", 2, "")
    assert _stored(remote, first.key) == first.body
    assert _on_remote(remote, first.objects) == set(first.objects)
    assert (restored["status"], restored["reason"]) == _REMOTE_HIT
    assert _output(fresh).read_bytes() == first_bytes


def test_a_push_replaces_a_row_whose_object_is_lost_for_good(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    tmp_path: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """B29: clone A pushed its row; the remote then lost its object. Clone B's run at the same
    key made other bytes, so no cache can send that object again: clone B's push sends its own
    object and replaces the row with its own (replaced), and a fresh clone then restores clone
    B's bytes."""
    first = _ran(clone_a, output_queue, _STAMPED)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    _lose_on_remote(remote, first.objects)
    second = _ran(clone_b, output_queue, _STAMPED)

    pushed = _push_row(remote, clone_b, second)
    fresh = _clone(tmp_path / "c" / "project")
    restored, _ = _execute(fresh, _info(fresh, _STAMPED), output_queue, remote=_ref(remote))

    assert pushed == run_cache.RowPush("replaced", 1, "")
    assert _stored(remote, first.key) == second.body
    assert (restored["status"], restored["reason"]) == _REMOTE_HIT
    assert _output(fresh).read_bytes() == _output(clone_b).read_bytes()


@pytest.mark.parametrize("meanwhile", ["complete", "still-lost"])
def test_a_replace_that_lost_the_race_reads_again(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    meanwhile: str,
) -> None:
    """B30: as B29, and another writer rewrites the row between the push's read and its replace,
    so the replace answers False and the push reads again. A row whose objects the remote now
    all holds stays (already); one that still names a lost object is replaced at the version
    read the second time."""
    first = _ran(clone_a, output_queue, _STAMPED)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    _lose_on_remote(remote, first.objects)
    second = _ran(clone_b, output_queue, _STAMPED)
    _upload(remote, clone_b, second.objects)
    written = _rewritten(second.entry if meanwhile == "complete" else first.entry, "other-writer")
    calls = _record(mocker, remote)
    _around_row_reads(mocker, remote, after=[lambda: _overwrite_row(remote, first.key, written)])

    pushed = _push_row(remote, clone_b, second)

    replaces = _methods(calls).count("replace_run_cache_entry")
    if meanwhile == "complete":
        assert (pushed, replaces) == (run_cache.RowPush("already", 0, ""), 1)
        assert _stored(remote, first.key) == written
    else:
        assert (pushed, replaces) == (run_cache.RowPush("replaced", 0, ""), 2)
        assert _stored(remote, first.key) == second.body


def test_a_row_deleted_after_the_create_conflict_is_created_again(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B31: a row is at the key when the push's create is answered, and is deleted before its
    read: the read finds no row, and the push creates its own."""
    first = _ran(clone_a, output_queue, _STAMPED)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    second = _ran(clone_b, output_queue, _STAMPED)
    calls = _record(mocker, remote)
    _around_row_reads(mocker, remote, before=[lambda: _delete_row(remote, first.key)])

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush("created", 1, "")
    assert _methods(calls) == [
        "bulk_exists",
        "upload_batch",
        "put_run_cache_entry",
        "get_run_cache_entry",
        "put_run_cache_entry",
    ]
    assert _stored(remote, first.key) == second.body


def _rewrites(remote: _Remote, ran: _Ran, count: int) -> list[Callable[[], Awaitable[None]]]:
    """``count`` hooks, each another writer's row at ``ran``'s key that still names its object
    (lost), each with a run id of its own."""

    def rewrite(index: int) -> Callable[[], Awaitable[None]]:
        return lambda: _overwrite_row(remote, ran.key, _rewritten(ran.entry, f"writer-{index}"))

    return [rewrite(index) for index in range(count)]


def test_a_row_that_keeps_changing_fails_the_push_after_three_replaces(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B32: as B29, and another writer rewrites the row, still naming the lost object, after each
    of the push's reads: each of three replaces answers False, and the push fails naming the
    row."""
    first = _ran(clone_a, output_queue, _STAMPED)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    _lose_on_remote(remote, first.objects)
    second = _ran(clone_b, output_queue, _STAMPED)
    calls = _record(mocker, remote)
    _around_row_reads(mocker, remote, after=_rewrites(remote, first, 3))

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush(
        "failed",
        1,
        f"the row {_row_url(remote, first.key)} was rewritten by another writer before each of "
        + "3 attempts to write it",
    )
    assert _methods(calls).count("replace_run_cache_entry") == 3
    assert _stored(remote, first.key) == _rewritten(first.entry, "writer-2")


def test_a_push_that_wins_on_its_third_replace_replaces(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """B38: the row is rewritten after the push's first and second reads, not its third: the
    third replace writes (replaced)."""
    first = _ran(clone_a, output_queue, _STAMPED)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 1, "")
    _lose_on_remote(remote, first.objects)
    second = _ran(clone_b, output_queue, _STAMPED)
    calls = _record(mocker, remote)
    _around_row_reads(mocker, remote, after=_rewrites(remote, first, 2))

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush("replaced", 1, "")
    assert _methods(calls).count("replace_run_cache_entry") == 3
    assert _stored(remote, first.key) == second.body


# The command that deletes an object, per backend, as the warning names it
_DELETE_COMMAND = {storage.S3Remote: "aws s3 rm", gcs.GCSRemote: "gcloud storage rm"}


@pytest.mark.parametrize(
    "unreadable",
    ["empty", "not-json", "not-row", "newer", "inline-directory", "directory-without-size"],
)
def test_a_push_leaves_an_unreadable_row_and_names_it(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    unreadable: str,
) -> None:
    """B33: the row at the key is empty, not JSON, not a row, or a newer pivot's row with a field this
    pivot does not know; or it parses and its objects cannot be named, as a restore cannot read
    it either: a directory that an older pivot's row lists inline, or a directory record without
    its size. Its objects cannot be known, so the push leaves it as it is (unreadable), naming
    the row's URL, why it cannot be read, and the command that deletes it; this is not a
    failure."""
    ran = _ran(clone_a, output_queue)
    (output,) = ran.entry["output_hashes"]
    body, why = {
        "empty": (b"", shared._json_error(b"")),
        "not-json": (b"not json", shared._json_error(b"not json")),
        "not-row": (
            _json({"run_id": "x"}),
            "its keys are run_id, not output_hashes and run_id (and optionally reads)",
        ),
        "newer": (
            _json({**ran.entry, "newer": 1}),
            "its keys are newer, output_hashes, run_id, not output_hashes and run_id (and "
            + "optionally reads)",
        ),
        "inline-directory": (
            _json(
                {
                    **ran.entry,
                    "output_hashes": [
                        {"path": output["path"], "hash": output["hash"], "manifest": list[object]()}
                    ],
                }
            ),
            f"the directory {output['path']} lists its files inline",
        ),
        "directory-without-size": (
            _json({**ran.entry, "output_hashes": [{**output, "nfiles": 2}]}),
            f"the directory {output['path']} has no size",
        ),
    }[unreadable]
    _put_row(remote, ran.key, body)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    url = _row_url(remote, ran.key)
    assert pushed == run_cache.RowPush(
        "unreadable",
        1,
        f"the row cannot be read: {why} at {url}, so this push leaves it; delete it with "
        + f"'{_DELETE_COMMAND[type(remote)]} {url}' and push again",
    )
    assert "replace_run_cache_entry" not in _methods(calls)
    assert _stored(remote, ran.key) == body


def test_a_push_leaves_a_row_for_other_outputs_and_names_it(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """The row at the stage's key names other outputs than the stage declares, and the remote
    holds every object it names. No restore reads it (A11: a miss, ``other_outputs``, and the
    stage runs), so the push, which reads another writer's row as a restore reads it, leaves it
    and names it with the command that deletes it (unreadable, as B33), never counting it as
    already on the remote: a push that keeps it silently leaves every later restore of the stage
    a miss, with nothing that names the delete that clears it (found by the tester on real GCS:
    each clone ran the stage, and each push printed ``already on the remote`` and exit 0)."""
    ran = _ran(clone_a, output_queue)
    _upload(remote, clone_a, ran.objects)
    (output,) = ran.entry["output_hashes"]
    body = _json({**ran.entry, "output_hashes": [{**output, "path": "skip/other"}]})
    _put_row(remote, ran.key, body)
    info = _info(clone_a)
    restore = asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            ran.key,
            info["outs"],
            clone_a.files,
            published=cache.Published(clone_a.files),
            prediction=None,
        )
    )
    assert isinstance(restore, run_cache.RowMiss)
    assert restore.kind == "other_outputs", "no restore reads the row"
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    url = _row_url(remote, ran.key)
    assert pushed.outcome == "unreadable", pushed
    assert url in pushed.detail
    assert f"'{_DELETE_COMMAND[type(remote)]} {url}'" in pushed.detail
    assert "replace_run_cache_entry" not in _methods(calls)
    assert _stored(remote, ran.key) == body


def test_a_push_resends_a_lost_member_of_an_existing_rows_directory(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """B34: clone A pushed the row of a directory output; the remote then lost a member while
    keeping the listing. Clone B's run made the same bytes: its push sends the member again
    and keeps the row (repaired)."""
    first = _ran(clone_a, output_queue, _TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    member = cache.hash_file(clone_a.root / "data" / _STAGE / "a.txt")[0]
    _lose_on_remote(remote, [member])
    second = _ran(clone_b, output_queue, _TREE)

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush("repaired", 1, "")
    assert _stored(remote, first.key) == first.body
    assert _on_remote(remote, first.objects) == set(first.objects)


def test_a_push_replaces_a_row_whose_listing_is_lost(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
) -> None:
    """B35: clone A pushed the row of a directory output; the remote then lost its listing, which
    clone B's run, at the same key with other bytes, does not hold either: the row's members
    cannot be known, so it names a lost object and clone B's push replaces it. Clone B sends its
    own listing and its a.txt; sub/b.txt, the same bytes in both runs, is already there."""
    first = _ran(clone_a, output_queue, _STAMPED_TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    (output,) = first.entry["output_hashes"]
    _lose_on_remote(remote, [output["hash"]])
    second = _ran(clone_b, output_queue, _STAMPED_TREE)

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush("replaced", 2, "")
    assert _stored(remote, first.key) == second.body


def test_a_push_reads_another_writers_directory_from_its_listing_on_the_remote(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """Clone A pushed the row of a directory output. Clone B's run, at the same key, made other
    bytes, so its cache lacks clone A's listing, which the remote holds: clone B's push reads
    that listing from the remote into memory to know the files of clone A's directory, writing
    nothing into its cache, finds each on the remote, and keeps clone A's row (already: clone B
    sent only its own objects)."""
    first = _ran(clone_a, output_queue, _STAMPED_TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    (output,) = first.entry["output_hashes"]
    second = _ran(clone_b, output_queue, _STAMPED_TREE)
    cached_before_push = shared._cached(clone_b.root)
    assert output["hash"] not in cached_before_push
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_b, second)

    assert pushed == run_cache.RowPush("already", 2, "")
    assert _downloaded(calls) == [output["hash"]]
    assert "download_batch" not in _methods(calls), "the push downloads nothing into the cache"
    assert shared._cached(clone_b.root) == cached_before_push
    assert _stored(remote, first.key) == first.body


@pytest.mark.parametrize("failure", ["corrupt", "request"])
def test_a_push_that_cannot_download_another_writers_listing_fails(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    failure: str,
) -> None:
    """As above, and clone A's listing cannot be read: the bytes at its key hash to another key
    (``corrupt``), or the read's request fails before any object is read (``request``). Clone B's
    push fails, naming the listing, or the row's listings, and why, and leaves clone A's row."""
    first = _ran(clone_a, output_queue, _STAMPED_TREE)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 3, "")
    (output,) = first.entry["output_hashes"]
    second = _ran(clone_b, output_queue, _STAMPED_TREE)
    if failure == "corrupt":
        tampered = tmp_path / "tampered"
        tampered.write_bytes(b"tampered")
        _lose_on_remote(remote, [output["hash"]])
        asyncio.run(remote.upload_file(tampered, output["hash"]))
        head = f"listing {output['hash']} could not be downloaded: "
    else:
        error = exceptions.RemoteConnectionError("the client could not start")
        mocker.patch.object(type(remote), "read_batch", new=mocker.AsyncMock(side_effect=error))
        head = "the row's directory listings could not be downloaded: the client could not start"

    pushed = _push_row(remote, clone_b, second)

    assert (pushed.outcome, pushed.objects_sent) == ("failed", 2)
    assert pushed.detail.startswith(head), pushed.detail
    assert _stored(remote, first.key) == first.body


def test_a_repair_batch_names_a_corrupt_listing_before_a_later_connection_failure(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
) -> None:
    """In a push's repair batch with a corrupt listing first and a connection failure second,
    the push reports the corrupt first listing in batch order rather than letting the later
    connection failure hide it."""
    first = _ran(clone_a, output_queue, _STAMPED_TWO_TREES)
    assert _push_row(remote, clone_a, first) == run_cache.RowPush("created", 4, "")
    first_hash, second_hash = sorted(output["hash"] for output in first.entry["output_hashes"])
    tampered = tmp_path / "tampered"
    tampered.write_bytes(b"tampered")
    _lose_on_remote(remote, [first_hash])
    asyncio.run(remote.upload_file(tampered, first_hash))
    second = _ran(clone_b, output_queue, _STAMPED_TWO_TREES)

    real_read_batch = remote.read_batch

    async def corrupt_then_connection_failed(
        readings: Mapping[str, keys.Reading[object]],
        concurrency: int = batch.DEFAULT_CONCURRENCY,
    ) -> _ReadAnswer:
        assert list(readings) == [first_hash, second_hash]
        first_results, first_read = await real_read_batch(
            {first_hash: readings[first_hash]}, concurrency=concurrency
        )
        failed = types.TransferResult(
            hash=second_hash, success=False, error="cannot connect", connection_failed=True
        )
        return [*first_results, failed], first_read

    mocker.patch.object(remote, "read_batch", corrupt_then_connection_failed)

    pushed = _push_row(remote, clone_b, second)

    assert (pushed.outcome, pushed.objects_sent) == ("failed", 4)
    assert pushed.detail.startswith(
        f"listing {first_hash} could not be downloaded: Hash mismatch: "
    ), pushed.detail
    assert _stored(remote, first.key) == first.body


def test_the_remote_names_a_row_by_the_full_run_key(
    remote: _Remote, clone_a: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """B24: the pushed row is the one object under ``ac/``, at ``ac/<stage>/<k>.json``, where
    ``k`` is the stage's 64-hex run key and its first 16 characters the local key."""
    ran = _ran(clone_a, output_queue)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush("created", 1, "")
    assert re.fullmatch(r"[0-9a-f]{64}", ran.key)
    with state.StateDB(clone_a.root / ".pivot", readonly=True) as db:
        local_keys = [name for name, _ in db.list_run_cache_rows()]
    assert local_keys == [f"{_STAGE}:{ran.key[:16]}"]
    assert _row_names(remote) == [f"{remote.prefix}ac/{_STAGE}/{ran.key}.json"]


def test_the_pushed_row_holds_the_local_row_bytes(
    remote: _Remote, clone_a: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """B25: the push reads the stage's row from the local run cache, at its lock's key, and the
    remote then holds the bytes the state database holds."""
    info = _info(clone_a)
    ran = _ran(clone_a, output_queue)
    with state.StateDB(clone_a.root / ".pivot", readonly=True) as db:
        local = dict(db.list_run_cache_rows())[f"{_STAGE}:{ran.key[:16]}"]
    row = run_cache.stage_row(
        _STAGE, info["deps"].values(), info["outs"], clone_a.root / ".pivot", clone_a.files
    )
    assert isinstance(row, run_cache.StageRow)

    pushed = asyncio.run(run_cache.push_stage(remote, clone_a.files, _STAGE, row, jobs=_JOBS))

    assert pushed == run_cache.RowPush("created", 1, "")
    assert _stored(remote, ran.key) == local


def _entries(root: pathlib.Path) -> set[str]:
    """Every entry under ``root``, files and directories, by its path relative to it."""
    return {path.relative_to(root).as_posix() for path in root.rglob("*")}


def test_a_push_sends_a_listing_the_cache_lacks_from_memory(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    tmp_path: pathlib.Path,
) -> None:
    """The cache and the remote lack the listing of the stage's directory, which the listing
    file committed beside its lock holds. A push of the stage, as `pivot repro --push` pushes a
    stage it finished (``stage_row``, then ``push_stage``), sends that listing from memory: the
    remote then holds exactly its bytes, and the cache holds the entries it held before and no
    other, so no later stage of the run finds a listing the push put there."""
    info = _info(clone_a, _TREE)
    ran = _ran(clone_a, output_queue, _TREE)
    (output,) = ran.entry["output_hashes"]
    listed = cache.get_cache_path(clone_a.files, output["hash"])
    data = listed.read_bytes()
    listed.unlink()
    before = _entries(clone_a.files)
    row = run_cache.stage_row(
        _STAGE, info["deps"].values(), info["outs"], clone_a.root / ".pivot", clone_a.files
    )
    assert isinstance(row, run_cache.StageRow)

    pushed = asyncio.run(run_cache.push_stage(remote, clone_a.files, _STAGE, row, jobs=_JOBS))

    asyncio.run(remote.download_file(output["hash"], tmp_path / "sent"))
    assert pushed == run_cache.RowPush("created", 3, "")
    assert (tmp_path / "sent").read_bytes() == data
    assert _entries(clone_a.files) == before, "the push writes nothing into the cache"


def test_a_push_names_a_lock_a_newer_pivot_wrote(
    clone_a: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """The stage's lock was written by a newer pivot (its ``schema_version`` is above this
    pivot's), so this pivot reads it as missing (``StageLock.read``). The push of the stage
    fails, saying the lock was written by a newer pivot, as the read decides it, not naming the
    field ``schema_version`` as a field this pivot does not read."""
    info = _info(clone_a)
    _ran(clone_a, output_queue)
    path = _stage_lock(clone_a).path
    document = yaml.safe_load(path.read_text())
    document["schema_version"] = lock.SCHEMA_VERSION + 1
    path.write_text(yaml.safe_dump(document))

    row = run_cache.stage_row(
        _STAGE, info["deps"].values(), info["outs"], clone_a.root / ".pivot", clone_a.files
    )

    assert row == run_cache.RowPush("failed", 0, f"the lock {path} was written by a newer pivot")


# An object no run of the stage in clone A wrote
_OTHER_OBJECT = "0123456789abcdef"


@pytest.mark.parametrize(
    ("named", "cause"),
    [
        pytest.param(
            "outputs", "the local row at the lock's run key names other outputs than the lock"
        ),
        pytest.param(
            "reads", "the local row at the lock's run key names other reads than the lock"
        ),
    ],
)
def test_a_local_row_naming_other_objects_than_the_lock_pushes_no_row(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    named: str,
    cause: str,
) -> None:
    """C2 (R1): the local row at the lock's run key names an output or a read the lock does not,
    as when a stage whose bytes differ between runs filed a row at the key, then the clone took
    another clone's lock for the same key. The push confirms and sends the lock's objects, and
    writes no row: that row would name an object the push never confirmed (``no_row``, with the
    cause)."""
    info = _info(clone_a)
    ran = _ran(clone_a, output_queue)
    other = ran.entry.copy()
    if named == "outputs":
        other["output_hashes"] = [{**ran.entry["output_hashes"][0], "hash": _OTHER_OBJECT}]
    else:
        other["reads"] = [_OTHER_OBJECT]
    _apply(
        clone_a,
        info,
        types.DeferredWrites(run_cache_input_hash=ran.key[:16], run_cache_entry=other),
    )
    with state.StateDB(clone_a.root / ".pivot", readonly=True) as db:
        assert db.lookup_run_cache(_STAGE, ran.key[:16]) == other
    row = run_cache.stage_row(
        _STAGE, info["deps"].values(), info["outs"], clone_a.root / ".pivot", clone_a.files
    )
    assert isinstance(row, run_cache.StageRow)

    pushed = asyncio.run(run_cache.push_stage(remote, clone_a.files, _STAGE, row, jobs=_JOBS))

    assert pushed == run_cache.RowPush("no_row", len(ran.objects), cause)
    assert _stored(remote, ran.key) is None
    assert _on_remote(remote, ran.objects) == set(ran.objects)


def test_a_local_row_whose_output_bits_differ_from_the_lock_pushes_no_row(
    remote: _Remote, clone_a: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """The local row at the lock's run key names the lock's output bytes with the executable
    bit, and the lock records that output (written by the stage, not executable) without it.
    The output identities differ, so the push sends the lock's objects and no row: a restore
    from that row would give the output another bit than the lock's (``no_row``, with the
    cause)."""
    info = _info(clone_a)
    ran = _ran(clone_a, output_queue)
    other = ran.entry.copy()
    other["output_hashes"] = [{**ran.entry["output_hashes"][0], "isexec": True}]
    _apply(
        clone_a,
        info,
        types.DeferredWrites(run_cache_input_hash=ran.key[:16], run_cache_entry=other),
    )
    with state.StateDB(clone_a.root / ".pivot", readonly=True) as db:
        assert db.lookup_run_cache(_STAGE, ran.key[:16]) == other
    row = run_cache.stage_row(
        _STAGE, info["deps"].values(), info["outs"], clone_a.root / ".pivot", clone_a.files
    )
    assert isinstance(row, run_cache.StageRow)

    pushed = asyncio.run(run_cache.push_stage(remote, clone_a.files, _STAGE, row, jobs=_JOBS))

    assert pushed == run_cache.RowPush(
        "no_row",
        len(ran.objects),
        "the local row at the lock's run key names other outputs than the lock",
    )
    assert _row_names(remote) == []
    assert _on_remote(remote, ran.objects) == set(ran.objects)


def test_a_lock_without_bits_pushes_no_row_and_says_why(
    remote: _Remote, clone_a: _Clone, output_queue: mp.Queue[types.OutputMessage]
) -> None:
    """The stage's lock records its single files by their hashes alone, as Pivot 0.14.0 writes
    a lock, so its next run runs the stage. The push sends the lock's objects and no row, and
    its cause says that the lock records no executable bits."""
    info = _info(clone_a)
    ran = _ran(clone_a, output_queue)
    path = _stage_lock(clone_a).path
    document = yaml.safe_load(path.read_text())
    for entry in (*document["deps"], *document["outs"]):
        entry.pop("isexec", None)
    path.write_text(yaml.safe_dump(document))
    row = run_cache.stage_row(
        _STAGE, info["deps"].values(), info["outs"], clone_a.root / ".pivot", clone_a.files
    )
    assert isinstance(row, run_cache.StageRow)

    pushed = asyncio.run(run_cache.push_stage(remote, clone_a.files, _STAGE, row, jobs=_JOBS))

    assert (pushed.outcome, pushed.objects_sent) == ("no_row", len(ran.objects)), pushed
    assert "records no executable bits" in pushed.detail, pushed.detail
    assert _row_names(remote) == []
    assert _on_remote(remote, ran.objects) == set(ran.objects)


@pytest.mark.parametrize("count", [49, 50, 51])
def test_a_row_push_confirms_every_object_at_the_list_threshold(
    remote: _Remote,
    clone_a: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    count: int,
) -> None:
    """B26: a row naming 49, 50 and 51 objects (a directory and its members), around the count at
    which the backend lists instead of asking for each object (``BULK_EXISTS_LIST_THRESHOLD``).
    The remote holds all but one: the push asks for every object at once, uploads that one
    alone, and creates the row."""
    (clone_a.root / "raw.txt").write_text(str(count - 1))
    ran = _ran(clone_a, output_queue, _WIDE)
    assert len(ran.objects) == count
    *held, missing = ran.objects
    _upload(remote, clone_a, held)
    calls = _record(mocker, remote)

    pushed = _push_row(remote, clone_a, ran)

    assert pushed == run_cache.RowPush("created", 1, "")
    assert [call.arguments["hashes"] for call in calls if call.method == "bulk_exists"] == [
        ran.objects
    ]
    assert _uploaded(calls) == [missing]
    assert _stored(remote, ran.key) == ran.body


# =============================================================================
# Table B through the commands: no row to push (B12), and the key from a lock (B37)
# =============================================================================

_INCREMENTAL_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, incremental, stage


@stage
def grow(row: str, previous: str) -> Annotated[str, incremental]:
    return previous + row


with Pipeline("p") as pipeline:
    grow(pipeline.input("row.txt"), previous=pipeline.previous())
"""

_UNSAFE_PIPELINE = """\
from pivot import Pipeline, stage

SUFFIXES = ["!"]


@stage
def shout(text: str) -> str:
    return text.strip().upper() + SUFFIXES[0]


with Pipeline("p") as pipeline:
    shout(pipeline.input("in.txt", t=str))
"""

_ONE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def first(text: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    first(pipeline.input("in.txt", t=str))
"""

_MIXED_PIPELINE = """\
from __future__ import annotations

from typing import Annotated, TypedDict

from pivot import Pipeline, metric, stage


class Mixed(TypedDict):
    output: str
    metrics: Annotated[dict[str, float], metric]


@stage
def mixed(text: str) -> Mixed:
    return {"output": text.upper(), "metrics": {"length": float(len(text))}}


with Pipeline("p") as pipeline:
    mixed(pipeline.input("in.txt", t=str))
"""

# Why a stage has no row to push: no local row at its lock's key, or a metric output
_NO_LOCAL_ROW = "the local run cache holds no row at its lock's run key"
_METRIC_OUTPUT = "the stage has a metric output, and no restore reads the row of such a stage"


def _no_row_project(root: pathlib.Path, url: str, cause: str) -> tuple[str, str]:
    """Make ``root`` a project whose one remote, ``origin``, is ``url`` and whose one stage has
    no row to push for ``cause``: its stage's name, and why it has none."""
    settings: dict[str, object] = {"remotes": {_REMOTE: url}}
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "in.txt").write_text("hello\n")
    match cause:
        case "incremental":
            (root / "pipeline.py").write_text(_INCREMENTAL_PIPELINE)
            (raw / "row.txt").write_text("a row\n")
            stage, why = "p/grow", _NO_LOCAL_ROW
        case "unsafe":
            (root / "pipeline.py").write_text(_UNSAFE_PIPELINE)
            settings["core"] = {"unsafe_fingerprinting": True}
            stage, why = "p/shout", _NO_LOCAL_ROW
        case "rerun-mark":
            flag = root.parent / "import-the-helper"
            flag.write_text("")
            (root / "pipeline.py").write_text(shared._FLAGGED_PIPELINE.format(flag=str(flag)))
            (root / "helpers").mkdir()
            (root / "helpers" / "__init__.py").write_text("")
            (root / "helpers" / "lib.py").write_text("VALUE = 1\n")
            stage, why = "p/first", _NO_LOCAL_ROW
        case "pruned":
            (root / "pipeline.py").write_text(_ONE_PIPELINE)
            stage, why = "p/first", _NO_LOCAL_ROW
        case _:
            (root / "pipeline.py").write_text(_MIXED_PIPELINE)
            stage, why = "p/mixed", _METRIC_OUTPUT
    (root / ".pivot" / "config.yaml").write_text(yaml.safe_dump(settings))
    return stage, why


def _cached_outputs(root: pathlib.Path, stage_name: str) -> set[str]:
    """The object of each output of ``stage_name``'s lock in ``root`` but a metric."""
    locked = lock.StageLock(stage_name, lock.get_stages_dir(root / ".pivot")).read(foresee=None)
    assert locked is not None
    return {
        output["hash"]
        for identity, output in locked["output_hashes"].items()
        if identity.key != "metrics"
    }


def _ok(result: click.testing.Result) -> click.testing.Result:
    assert result.exit_code == 0, result.output
    return result


@pytest.mark.parametrize("cause", ["incremental", "unsafe", "rerun-mark", "pruned", "metric"])
@pytest.mark.parametrize("command", ["push", "repro"])
def test_a_stage_without_a_row_pushes_its_objects_and_no_row(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    command: str,
    cause: str,
) -> None:
    """B12: the stage has no row to push: no local row at its lock's key (an incremental output,
    an unsafe fingerprint, a rerun mark, a pruned row), or a metric output, whose row no restore
    reads. `pivot push --remote-run-cache` (after a run) and `pivot repro --push` alike push
    its objects and no row: without a row, with the cause, and not a failure. `pivot repro
    --push` sends the objects itself; `pivot push` has sent them in its object transfer."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        stage, why = _no_row_project(root, remote.url, cause)
        if command == "push" or cause == "pruned":
            _ok(runner.invoke(cli.cli, ["repro"]))
        if cause == "pruned":
            with state.StateDB(root / ".pivot") as db:
                db.prune_run_cache(frozenset[str]())
        pushes = mocker.spy(run_cache, "push_stage")
        argv = ["push", "--remote-run-cache"] if command == "push" else ["repro", "--push"]
        result = _ok(runner.invoke(cli.cli, argv))
        objects = _cached_outputs(root, stage)

    sent = 0 if command == "push" else len(objects)
    assert pushes.spy_return_list == [run_cache.RowPush("no_row", sent, why)]
    last = (
        shared.rows_line(_REMOTE, no_row=1)
        if command == "push"
        else shared.pushed_line(_REMOTE, no_row=1)
    )
    assert result.stdout.splitlines()[-1] == last
    assert _on_remote(remote, objects) == objects
    assert _row_names(remote) == []


# _ONE_PIPELINE's stage, given a second input after the run that wrote its lock
_ADDED_DEPENDENCY_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def first(text: str, extra: str) -> str:
    return text.upper()


with Pipeline("p") as pipeline:
    first(pipeline.input("in.txt", t=str), pipeline.input("extra.txt", t=str))
"""


def test_a_lock_without_a_declared_dependency_pushes_its_objects_and_no_row(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """A dependency was added to the stage after the run that wrote its lock, and the push comes
    before a rerun: the lock records no hash of that dependency, so no run key can be rebuilt
    from it. `pivot push --remote-run-cache` sends the stage's objects and no row, naming the
    cause, and exits 0; its dry run, before it, would push no row either."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        raw = root / "data" / "raw"
        raw.mkdir(parents=True)
        (raw / "in.txt").write_text("hello\n")
        (root / "pipeline.py").write_text(_ONE_PIPELINE)
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: remote.url}})
        )
        _ok(runner.invoke(cli.cli, ["repro"]))
        (root / "pipeline.py").write_text(_ADDED_DEPENDENCY_PIPELINE)
        (raw / "extra.txt").write_text("more\n")
        dry_run = _ok(runner.invoke(cli.cli, ["push", "--remote-run-cache", "--dry-run"]))
        pushes = mocker.spy(run_cache, "push_stage")
        result = _ok(runner.invoke(cli.cli, ["push", "--remote-run-cache"]))
        objects = _cached_outputs(root, "p/first")

    assert dry_run.stdout.splitlines()[-1] == f"Would push no run-cache rows to '{_REMOTE}'"
    why = "its lock records no hash of the dependency extra.txt"
    assert pushes.spy_return_list == [run_cache.RowPush("no_row", 0, why)]
    assert result.stdout.splitlines()[-1] == shared.rows_line(_REMOTE, no_row=1)
    assert _on_remote(remote, objects) == objects
    assert _row_names(remote) == []


_KEYED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def tree(text: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": text.upper(), "sub/b.txt": text.lower()}


@stage
def pick(a: str) -> str:
    return a + "!"


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    first(text)
    pick(tree(text)["a.txt"])
"""


@pytest.mark.parametrize(
    "stage",
    [
        pytest.param("p/first", id="file"),
        pytest.param("p/tree", id="dir"),
        pytest.param("p/pick", id="dir-file"),
    ],
)
def test_the_push_key_from_a_lock_equals_the_runs_key(
    remote: _Remote,
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    stage: str,
) -> None:
    """B37: the key `pivot push --remote-run-cache <stage>` rebuilds from the stage's lock (its
    code manifest, params and dependency hashes, with the registry's dependencies and outputs)
    is the run key the worker computed in the run that wrote that lock: for a file output, a
    directory output, and a stage that reads one file of a directory."""
    submit = mocker.spy(settle, "settle_stage")
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_KEYED_PIPELINE)
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("hello\n")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: remote.url}})
        )
        _ok(runner.invoke(cli.cli, ["repro"]))
        _ok(runner.invoke(cli.cli, ["push", "--remote-run-cache", stage]))

    result = _submitted(submit)[stage].result
    (name,) = _row_names(remote)
    head = f"{remote.prefix}ac/{stage}/"
    assert name.startswith(head), name
    run_key = name.removeprefix(head).removesuffix(".json")
    assert re.fullmatch(r"[0-9a-f]{64}", run_key), name
    assert run_key == result.decision.run_key, "the pushed key is the coordinator's run key"


@pytest.mark.parametrize("dry_run", [False, True], ids=["push", "dry-run"])
def test_a_push_with_nothing_to_push_prints_its_row_line(
    remote: _Remote, runner: click.testing.CliRunner, tmp_path: pathlib.Path, dry_run: bool
) -> None:
    """C6: `pivot push --remote-run-cache` in a project that ran nothing has no file and no row
    to push. It says so for the files, then prints its row line: on --dry-run that it would push
    no row, otherwise the count line, every count 0."""
    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        (root / "pipeline.py").write_text(_KEYED_PIPELINE)
        (root / "data" / "raw").mkdir(parents=True)
        (root / "data" / "raw" / "in.txt").write_text("hello\n")
        (root / ".pivot" / "config.yaml").write_text(
            yaml.safe_dump({"remotes": {_REMOTE: remote.url}})
        )
        argv = ["push", "--remote-run-cache", *(["--dry-run"] if dry_run else [])]
        result = _ok(runner.invoke(cli.cli, argv))

    row_line = (
        f"Would push no run-cache rows to '{_REMOTE}'" if dry_run else shared.rows_line(_REMOTE)
    )
    assert result.stdout.splitlines() == ["No files to push", row_line]
    assert _row_names(remote) == []


# =============================================================================
# A prediction's row read reads the cache as the run's earlier row reads leave it
# =============================================================================


def _helper_as_run(row: dict[str, Any]) -> bytes:
    """``row`` as the run filed it."""
    return _json(row)


def _helper_one_file_more(row: dict[str, Any]) -> bytes:
    """``row`` with its one directory recorded with one file more than its listing lists: the
    listing arrives, then fails the row's file count."""
    (output,) = row["output_hashes"]
    return _with_output(row, nfiles=output["nfiles"] + 1)


def _helper_objects_asked(calls: list[_Call]) -> set[str]:
    """Each object whose existence (``bulk_exists``, ``bulk_readable``, ``exists``) or bytes
    (``_downloaded``) a call asked the remote for."""
    asked = set(_downloaded(calls))
    for call in calls:
        if call.method in ("bulk_exists", "bulk_readable"):
            asked.update(call.arguments["hashes"])
        elif call.method == "exists":
            asked.add(call.arguments["cache_hash"])
    return asked


@pytest.mark.parametrize(
    "first_row",
    [
        pytest.param(_helper_as_run, id="first-hit"),
        pytest.param(_helper_one_file_more, id="first-miss"),
    ],
)
def test_a_prediction_reads_a_listing_an_earlier_row_read_brings_in_as_the_run_does(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
    first_row: Callable[[dict[str, Any]], bytes],
) -> None:
    """Two stages' rows name one directory listing, which clone B's cache lacks. A prediction
    reads the first stage's row (``lookup_row`` with ``prediction``): it reads the listing in, and
    the row then hits, or misses on its directory's file count. What that read downloads goes
    into the prediction's model of the cache (``cache.Published``), as the walk puts it there.
    Its read of the second stage's row then takes the listing from that model: it asks the
    remote nothing about the listing and names no download of it, and it ends and downloads as
    the run's read of the second row (``fetch_row``) does after its read of the first."""
    twin = _Stage(_tree, [helpers.artifact_ref(_TWIN, tag=types.ArtifactTag.DIRECTORY)])
    twin_info = _info(clone_a, twin)
    pushed = _push(
        remote,
        clone_a,
        twin_info,
        _produce(clone_a, twin_info, output_queue, _TWIN),
        stage_name=_TWIN,
    )
    first_info = _info(clone_a, _TREE)
    first_entry = _row(_produce(clone_a, first_info, output_queue))
    assert _objects(first_entry, clone_a) == pushed.objects, "both rows name one listing"
    first_key = _run_key(clone_a, first_info)
    _put_row(remote, first_key, first_row(json.loads(run_history.serialize_to_bytes(first_entry))))
    (directory,) = pushed.entry["output_hashes"]
    outs = _info(clone_b, _TREE)["outs"]
    twin_outs = _info(clone_b, twin)["outs"]
    published = cache.Published(clone_b.files)
    first_listings = dict[str, listing.DirListing]()
    first_landed = list[str]()
    asyncio.run(
        run_cache.lookup_row(
            remote,
            _STAGE,
            first_key,
            outs,
            clone_b.files,
            published=published,
            listings=first_listings,
            prediction=workspace.Foreseen.empty(),
            downloaded=first_landed,
        )
    )
    published.add_row(first_landed, first_listings)
    calls = _record(mocker, remote)
    landed = list[str]()

    foreseen = asyncio.run(
        run_cache.lookup_row(
            remote,
            _TWIN,
            pushed.key,
            twin_outs,
            clone_b.files,
            published=published,
            prediction=workspace.Foreseen.empty(),
            downloaded=landed,
        )
    )
    asked = _helper_objects_asked(calls)
    _, first_downloaded = asyncio.run(
        run_cache.fetch_row(remote, _STAGE, first_key, outs, clone_b.files)
    )
    fetched, downloaded = asyncio.run(
        run_cache.fetch_row(remote, _TWIN, pushed.key, twin_outs, clone_b.files)
    )

    assert first_downloaded == first_landed
    assert directory["hash"] in first_downloaded, "the run's first row read brings the listing"
    assert directory["hash"] not in asked, "the second lookup asks nothing about the listing"
    assert directory["hash"] not in landed
    assert foreseen == fetched
    assert landed == downloaded
