"""A stage restored from a run-cache row on the remote: the in-process rows of Table A (A1-A20,
A22, A24, A26) of BET-1792's plan.

Most tests call the worker (``worker.execute_stage``) in this process, as an engine's worker
process does, for a stage whose ``WorkerStageInfo.remote_run_cache`` names the remote. A clone
runs the stage, and the test puts on the remote what a push of that run sends: each object the
run's row names (``upload_file``), then the row's bytes at the stage's 64-hex run key
(``put_run_cache_entry``). Clone B, at another path and depth, holds the stage's input and no
lock, cache object or state unless the test gives it one. Each stage function adds a line to
``stage-runs.log`` in its project, so a test sees whether it ran and which output files were
there when it started. ``_record`` records every call a remote backend receives from then on,
the worker's included, so a test sees which rows were read and which objects were downloaded.

A15 and A22 run `pivot repro` (``CliRunner``) on the chain project of
``test_shared_run_cache``; a spy on ``WorkerPool.submit`` gives the remote each stage was sent to
a worker with and the result its worker returned.

The remote is a fresh bucket on moto (S3) or on fake-gcs-server (GCS, which needs Docker: skipped
without it, run in CI). A14-A16 need no bucket: their remote refuses, fails or cannot be reached.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import pathlib
import re
from typing import TYPE_CHECKING, Any, NamedTuple

import aioboto3
import pytest
import yaml
from gcloud.aio import storage as gcloud_storage

import pivot
from pivot import cli, config, loaders, run_history, skip, types
from pivot.engine import engine as engine_mod
from pivot.engine import worker_pool
from pivot.executor import worker
from pivot.remote import gcs, protocol, run_cache, storage
from pivot.storage import cache, listing, lock, state
from tests import conftest, test_reads
from tests.cli import test_shared_run_cache as shared
from tests.execution import test_worker_contracts as contracts
from tests.remote import test_gcs_remote
from tests.remote import test_run_cache_rows as rows

if TYPE_CHECKING:
    import multiprocessing as mp
    from collections.abc import Awaitable, Callable, Iterable

    import click.testing
    from pytest_mock import MockerFixture, MockType

type _Remote = storage.S3Remote | gcs.GCSRemote

_STAGE = contracts._STAGE
# A second stage of the same pipeline, for two stages that restore one object
_TWIN = "skip/twin"
# The name every project here gives its remote
_REMOTE = "origin"
# What a stage restored from a remote row reports
_REMOTE_HIT = (types.StageStatus.CACHED, "unchanged (remote run cache)")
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


_COUNTED_OUT = contracts._ref(
    _STAGE, tag=types.ArtifactTag.INCREMENTAL, loader=loaders.JSON[dict[str, int]]()
)

# One file output
_SHOUT = _Stage(_shout, [contracts._ref(_STAGE)])
# Two file outputs
_BOTH = _Stage(_both, [contracts._ref(_STAGE, "upper"), contracts._ref(_STAGE, "lower")])
# One directory output holding two files
_TREE = _Stage(_tree, [contracts._ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)])
# One file output, made from the object whose hash raw.txt holds (`pivot.read_by_hash`)
_PINNED = _Stage(_pinned, [contracts._ref(_STAGE)])
# One file output and no dependency
_FIXED = _Stage(_fixed, [contracts._ref(_STAGE)], deps={})
# A file output and a metric output
_SCORED = _Stage(
    _scored,
    [
        contracts._ref(_STAGE, "table"),
        contracts._ref(_STAGE, "score", tag=types.ArtifactTag.METRIC),
    ],
)
# An incremental output, which each run continues from
_COUNTED = _Stage(_count, [_COUNTED_OUT], incremental_inputs={"previous": _COUNTED_OUT.identity})


# =============================================================================
# The remote
# =============================================================================


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> _Remote:
    """A remote under ``test-prefix/`` of a fresh bucket: S3 on moto, or GCS on fake-gcs-server
    (skipped without Docker). The environment reaches it too, for the worker processes a
    `pivot repro` in this process starts."""
    if request.param == "gcs":
        gcs_remote: gcs.GCSRemote = request.getfixturevalue("gcs_remote")
        return gcs_remote
    monkeypatch: pytest.MonkeyPatch = request.getfixturevalue("monkeypatch")
    moto_services: dict[str, str] = request.getfixturevalue("moto_services")
    for name, value in {"AWS_ENDPOINT_URL": moto_services["s3"], **_AWS_KEYS}.items():
        monkeypatch.setenv(name, value)
    s3_remote: storage.S3Remote = request.getfixturevalue("s3_remote")
    return s3_remote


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


def _rows_read(calls: list[_Call]) -> list[tuple[str, str]]:
    """The stage name and run key of each row read (``get_run_cache_entry``), in call order."""
    return [
        (call.arguments["stage_name"], call.arguments["run_key"])
        for call in calls
        if call.method == "get_run_cache_entry"
    ]


def _downloaded(calls: list[_Call]) -> list[str]:
    """Each object a download asked the remote for, in call order."""
    hashes = list[str]()
    for call in calls:
        if call.method == "download_batch":
            hashes.extend(content_hash for content_hash, _ in call.arguments["items"])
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
    remote: run_cache.RemoteRef | None = None,
    no_commit: bool = False,
    force: bool = False,
    unsafe_fingerprint: bool = False,
) -> worker.WorkerStageInfo:
    """What the coordinator sends a worker to run ``stage`` in ``clone``, with ``remote`` as the
    run's remote run cache (None: the option is off)."""
    info = contracts._stage_info(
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
    info["remote_run_cache"] = remote
    return info


def _execute(
    clone: _Clone,
    info: worker.WorkerStageInfo,
    output_queue: mp.Queue[types.OutputMessage],
    stage_name: str = _STAGE,
) -> types.StageResult:
    """Run the stage in this process, as a worker process of ``clone``'s engine does."""
    return worker.execute_stage(stage_name, info, clone.cache, output_queue)


def _produce(
    clone: _Clone,
    info: worker.WorkerStageInfo,
    output_queue: mp.Queue[types.OutputMessage],
    stage_name: str = _STAGE,
) -> types.StageResult:
    """``_execute``, for a run in which the stage function must run."""
    result = _execute(clone, info, output_queue, stage_name)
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


def _apply(clone: _Clone, info: worker.WorkerStageInfo, writes: types.DeferredWrites) -> None:
    """Apply a worker's deferred writes to ``clone``'s state, as the coordinator does."""
    with state.StateDB(clone.root / ".pivot") as db:
        db.apply_deferred_writes(
            _STAGE, [types.identity_key(out.identity) for out in info["outs"]], writes
        )


def _stage_lock(clone: _Clone, stage_name: str = _STAGE) -> lock.StageLock:
    return lock.StageLock(stage_name, lock.get_stages_dir(clone.root / ".pivot"))


def _lock(clone: _Clone, stage_name: str = _STAGE) -> types.LockData | None:
    """The stage's lock in ``clone``, or None when it has none."""
    return _stage_lock(clone, stage_name).read()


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
        (ref.identity, types.FileHash(hash=raw_hash)) for ref in info["deps"].values()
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
            members = listing.read(None, record, clone.files)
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


def _miss_detail(result: types.StageResult, url: str, run_key: str) -> str:
    """The cause in the miss ``result`` names: its text is ``describe_miss``'s one line, naming
    the stage, the remote's URL and the row's key, then the cause, then that the stage runs."""
    assert "remote_miss" in result, "the worker returns the miss"
    missed = result["remote_miss"]
    head = f"Stage '{_STAGE}': remote run cache miss at {url}/ac/{_STAGE}/{run_key}.json: "
    assert missed.startswith(head), missed
    assert missed.endswith(_MISS_TAIL), missed
    detail = missed.removeprefix(head).removesuffix(_MISS_TAIL)
    assert "\n" not in detail, "the miss is one line"
    return detail


def _ran_after_a_miss(result: types.StageResult, clone: _Clone) -> None:
    """Check that ``result`` is of a stage that ran in ``clone`` for the first time, with
    nothing restored before its function started, and that the remote was reached."""
    assert (result["status"], result["reason"]) == _FIRST_RUN
    assert "remote_unreachable" not in result
    assert _runs(clone) == [""], "the stage function ran once, with no output restored before it"


# =============================================================================
# A lock or a local row decides first: the remote is not read (A1, A26, A2, A24)
# =============================================================================


@pytest.mark.parametrize(
    ("stage", "reason"),
    [
        pytest.param(_SHOUT, "unchanged", id="lock"),
        pytest.param(_FIXED, "unchanged (generation)", id="generation"),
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
    """A1: the stage's lock matches, by the lock comparison (a stage with a dependency) or by
    the generation tier (a stage with none), and the remote holds a row at the stage's key that
    would restore it. The stage is restored as at v0.11.3 and the remote receives no call."""
    plain = _info(clone_b, stage)
    _push(remote, clone_b, plain, _produce(clone_b, plain, output_queue))
    calls = _record(mocker, remote)

    again = _execute(clone_b, _info(clone_b, stage, remote=_ref(remote)), output_queue)

    assert (again["status"], again["reason"]) == (types.StageStatus.CACHED, reason)
    assert calls == [], "a stage whose lock matches reads nothing from the remote"
    assert "remote_miss" not in again
    assert "remote_unreachable" not in again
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

    again = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

    assert (again["status"], again["reason"]) == (
        types.StageStatus.RAN,
        "outputs missing from cache",
    )
    assert calls == [], "a stage whose lock matches reads nothing from the remote"
    assert "remote_miss" not in again
    assert "remote_unreachable" not in again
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

    again = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

    assert (again["status"], again["reason"]) == (
        types.StageStatus.CACHED,
        "unchanged (run cache)",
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

    again = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

    assert (again["status"], again["reason"]) == _FIRST_RUN
    assert calls == [], "a stage with a local row reads nothing from the remote"
    assert "remote_miss" not in again
    assert "remote_unreachable" not in again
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
    info = _info(clone_b, remote=_ref(remote))
    key = _run_key(clone_b, info)
    calls = _record(mocker, remote)

    result = _execute(clone_b, info, output_queue)

    assert (result["status"], result["reason"]) == _FIRST_RUN
    assert "remote_miss" not in result, "a key with no row is no warning"
    assert "remote_unreachable" not in result
    assert _rows_read(calls) == [(_STAGE, key)]
    assert _downloaded(calls) == []
    assert "run_key" in result
    assert (result["input_hash"], result["run_key"]) == (key[:16], key)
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

    result = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _runs(clone_b) == [], "the stage function never ran in clone B"
    assert _output(clone_b).read_text() == "HELLO"
    assert _lock(clone_b) == _lock(clone_a)
    assert _lock(clone_b) is not None
    assert "run_key" in result
    assert (result["input_hash"], result["run_key"]) == (pushed.key[:16], pushed.key)
    assert "remote_miss" not in result
    assert "remote_unreachable" not in result
    assert _rows_read(calls) == [(_STAGE, pushed.key)]
    deferred = _deferred(result)
    assert "run_cache_input_hash" in deferred
    assert deferred["run_cache_input_hash"] == pushed.key[:16]
    assert _row(result) == _filed(pushed.entry)
    assert "remote_hashes" in deferred
    assert deferred["remote_hashes"] == [
        types.RemoteHashes(name=_REMOTE, url=remote.url, hashes=pushed.objects)
    ]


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

    result = _execute(clone_b, _info(clone_b, _BOTH, remote=_ref(remote)), output_queue)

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

    result = _execute(clone_b, _info(clone_b, _TREE, remote=_ref(remote)), output_queue)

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

    result = _execute(clone_b, _info(clone_b, _PINNED, remote=_ref(remote)), output_queue)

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

    result = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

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
    info = _info(clone_b, remote=_ref(remote), no_commit=True)
    (output_hash,) = pushed.objects
    raw_hash, _ = cache.hash_file(clone_b.root / "raw.txt")

    result = _execute(clone_b, info, output_queue)

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _runs(clone_b) == [], "the stage function never ran in clone B"
    assert _output(clone_b).read_text() == "HELLO"
    assert _lock(clone_b) is None, "a --no-commit run writes no lock"
    assert shared._cached(clone_b.root) == {output_hash}
    writes, file_hashes = engine_mod._deferred_writes_to_apply(result, no_commit=True)
    record = types.NoCommitRun(
        code_manifest=info["fingerprint"],
        dep_hashes={"raw": raw_hash},
        params={},
        output_hashes={_STAGE: output_hash},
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
        (pathlib.Path(entry[0]).relative_to(root).as_posix(), entry[5]) for entry in file_hashes
    ) == [
        (_output(clone_b).relative_to(clone_b.root).as_posix(), output_hash),
        ("raw.txt", raw_hash),
    ]
    assert writes is not None
    _apply(clone_b, info, writes)
    with state.StateDB(clone_b.root / ".pivot", readonly=True) as db:
        assert db.lookup_run_cache(_STAGE, pushed.key[:16]) == _filed(pushed.entry)
        assert db.get_generation(_STAGE) is None, "a --no-commit run moves no generation"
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
    twin = _Stage(_shout, [contracts._ref(_TWIN)])
    pushed = dict[str, _Pushed]()
    for stage_name, stage in ((_STAGE, _SHOUT), (_TWIN, twin)):
        plain = _info(clone_a, stage)
        produced = _produce(clone_a, plain, output_queue, stage_name)
        pushed[stage_name] = _push(remote, clone_a, plain, produced, stage_name=stage_name)
    (shared_object,) = {*pushed[_STAGE].objects, *pushed[_TWIN].objects}
    published = cache.get_cache_path(clone_b.files, shared_object)
    twin_restores = list[tuple[types.StageResult, int]]()

    def restore_twin() -> None:
        twin_info = _info(clone_b, twin, remote=_ref(remote))
        restored = _execute(clone_b, twin_info, output_queue, _TWIN)
        twin_restores.append((restored, published.stat().st_ino))

    calls = _record(mocker, remote)
    _before_first_download(mocker, remote, restore_twin)

    result = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

    ((twin_result, first_file),) = twin_restores
    assert (twin_result["status"], twin_result["reason"]) == _REMOTE_HIT
    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert _downloaded(calls) == [shared_object, shared_object], "each stage downloaded it"
    assert published.stat().st_ino == first_file, "the second publish keeps the first file"
    assert published.read_bytes() == b"HELLO"
    assert _output(clone_b).read_text() == "HELLO"
    assert _output(clone_b, _TWIN).read_text() == "HELLO"
    assert _runs(clone_b) == [], "neither stage function ran in clone B"


def test_a_remote_row_with_an_inline_directory_restores(
    remote: _Remote,
    clone_a: _Clone,
    clone_b: _Clone,
    output_queue: mp.Queue[types.OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A20: the remote row records the stage's directory output as an older pivot's rows do:
    the hash that pivot gave the directory, and its files inline under ``manifest``. The remote
    holds the files and no listing object. The row is read as a local one is
    (``_run_cache_output_hash``): the listing is made from the row, the files are downloaded,
    and the stage is restored with the lock clone A's run wrote."""
    plain = _info(clone_a, _TREE)
    (output,) = _row(_produce(clone_a, plain, output_queue))["output_hashes"]
    record = run_history.entry_to_output_hash(output)
    assert record is not None
    assert types.is_dir_hash(record)
    members = listing.read(None, record, clone_a.files)
    files = sorted(member["hash"] for member in members["files"])
    inline = {
        "run_id": "an-older-pivots-run",
        "output_hashes": [
            {
                "path": output["path"],
                "hash": listing.legacy_digest(members),
                "manifest": members["files"],
            }
        ],
    }
    _upload(remote, clone_a, files)
    key = _run_key(clone_a, plain)
    _put_row(remote, key, _json(inline))
    calls = _record(mocker, remote)

    result = _execute(clone_b, _info(clone_b, _TREE, remote=_ref(remote)), output_queue)

    assert (result["status"], result["reason"]) == _REMOTE_HIT
    assert sorted(_downloaded(calls)) == files
    assert _tree_files(clone_b) == {"a.txt": "HELLO", "sub/b.txt": "hello"}
    assert _lock(clone_b) == _lock(clone_a)
    assert _lock(clone_b) is not None
    deferred = _deferred(result)
    assert "run_cache_input_hash" in deferred
    assert deferred["run_cache_input_hash"] == key[:16]
    assert _row(result)["run_id"] == _REMOTE_RUN_ID
    assert _runs(clone_b) == []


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

    result = _execute(clone_b, _info(clone_b, remote=_ref(remote)), output_queue)

    _ran_after_a_miss(result, clone_b)
    detail = _miss_detail(result, remote.url, key)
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
            functools.partial(_with_output, isexec=False), (r"\bisexec\b",), id="output-entry"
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

    result = _execute(clone_b, _info(clone_b, _BOTH, remote=_ref(remote)), output_queue)

    _ran_after_a_miss(result, clone_b)
    assert lacking in _miss_detail(result, remote.url, pushed.key)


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

    result = _execute(clone_b, _info(clone_b, _BOTH, remote=_ref(remote)), output_queue)

    _ran_after_a_miss(result, clone_b)
    detail = _miss_detail(result, remote.url, pushed.key)
    assert corrupt in detail
    assert test_reads._helper_hash(b"tampered") in detail
    assert "delete" in detail.lower()
    in_cache, _ = cache.hash_file(cache.get_cache_path(clone_b.files, corrupt))
    assert in_cache == corrupt, "the cache object is the stage's own output"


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

    result = _execute(clone_b, _info(clone_b, _TREE, remote=_ref(remote)), output_queue)

    _ran_after_a_miss(result, clone_b)
    detail = _miss_detail(result, remote.url, key)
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
    info = _info(clone, remote=run_cache.RemoteRef(_REMOTE, url))
    key = _run_key(clone, info)

    result = _execute(clone, info, output_queue)

    _ran_after_a_miss(result, clone)
    detail = _miss_detail(result, url, key)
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
            protocol.open_remote(url), _STAGE, run_key, [contracts._ref(_STAGE)], tmp_path
        )
    )

    assert isinstance(hit, run_cache.RowMiss)
    assert (hit.kind, downloaded) == (kind, [])
    assert f"/ac/{_STAGE}/{run_key}.json" in hit.detail, hit.detail


class _Submitted(NamedTuple):
    """A stage a run sent to a worker."""

    remote: run_cache.RemoteRef | None  # its ``WorkerStageInfo.remote_run_cache``
    result: types.StageResult  # what the worker returned


def _submitted(submit: MockType) -> dict[str, _Submitted]:
    """Each stage the `pivot repro` runs of this process sent to a worker
    (``WorkerPool.submit``, spied on): the remote it was sent with, and its worker's result."""
    sent = dict[str, _Submitted]()
    for call, future in zip(submit.call_args_list, submit.spy_return_list, strict=True):
        _, function, stage_name, info, *_ = call.args
        assert function is worker.execute_stage
        sent[stage_name] = _Submitted(info["remote_run_cache"], future.result())
    return sent


def _chain_project(root: pathlib.Path, log: pathlib.Path, url: str) -> None:
    """Make ``root`` the chain project of ``test_shared_run_cache``: p/first -> p/second ->
    p/third over in.txt, each stage function adding its stage's name to ``log``. Its one remote,
    ``origin``, is ``url``, and a failed request to it is not retried."""
    (root / "pipeline.py").write_text(shared._pipeline(log))
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "in.txt").write_text("hello\n")
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {_REMOTE: url}, "remote": {"retries": 0}})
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
    submit = mocker.spy(worker_pool.WorkerPool, "submit")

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
        stage: (submitted.result["status"], submitted.result["reason"])
        for stage, submitted in sent.items()
    } == dict.fromkeys(shared._CHAIN, _FIRST_RUN)
    first = sent["p/first"].result
    assert "remote_unreachable" in first
    assert first["remote_unreachable"] is True
    assert "remote_miss" in first
    unreachable = first["remote_miss"]
    assert unreachable.startswith(f"Remote '{_REMOTE}' ({url}) cannot be reached: "), unreachable
    assert unreachable.endswith(_UNREACHABLE_TAIL), unreachable
    assert "\n" not in unreachable
    for later in ("p/second", "p/third"):
        assert "remote_unreachable" not in sent[later].result
        assert "remote_miss" not in sent[later].result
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
    locked = stage_lock.read()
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
        pytest.param(_SHOUT, {"force": True}, _nothing, "No previous run", [""], id="force"),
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

    result = _execute(clone_b, _info(clone_b, stage, remote=_ref(remote), **flags), output_queue)

    assert (result["status"], result["reason"]) == (types.StageStatus.RAN, reason)
    assert calls == [], "the remote is not read for a stage the run cache never restores"
    assert "remote_miss" not in result
    assert "remote_unreachable" not in result
    assert _runs(clone_b) == runs


def _push_chain_stage(remote: _Remote, clone: _Clone, stage_name: str) -> str:
    """Put on ``remote`` what a push of ``stage_name`` of the chain project at ``clone`` sends,
    once a `pivot repro` ran there: each object its local row names, then that row's bytes at
    the stage's 64-hex run key, which is returned."""
    key = shared._run_key(clone.root, stage_name)
    with state.StateDB(clone.root / ".pivot", readonly=True) as db:
        body = dict(db.list_run_cache_rows())[f"{stage_name}:{key[:16]}"]
    _upload(remote, clone, _objects(run_history.deserialize_run_cache_entry(body), clone))
    _put_row(remote, key, body, stage_name)
    return key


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
        ran = runner.invoke(cli.cli, ["repro"])
        assert ran.exit_code == 0, ran.output
        clone = _Clone(root, root / ".pivot" / "cache")
        pushed = {stage: _push_chain_stage(remote, clone, stage) for stage in shared._CHAIN}
    submit = mocker.spy(worker_pool.WorkerPool, "submit")
    calls = _record(mocker, remote)

    with conftest.isolated_pivot_dir(runner, tmp_path) as root:
        _chain_project(root, log, remote.url)
        result = runner.invoke(cli.cli, ["repro"])
        assert result.exit_code == 0, result.output
        keys_run = {stage: shared._run_key(root, stage) for stage in shared._CHAIN}

    assert keys_run == pushed, "the remote holds a row at each stage's key"
    assert shared._ran(log) == [*shared._CHAIN, *shared._CHAIN], "every stage ran again"
    sent = _submitted(submit)
    assert {stage: submitted.remote for stage, submitted in sent.items()} == dict.fromkeys(
        shared._CHAIN
    )
    assert {
        stage: (submitted.result["status"], submitted.result["reason"])
        for stage, submitted in sent.items()
    } == dict.fromkeys(shared._CHAIN, _FIRST_RUN)
    for submitted in sent.values():
        assert "remote_miss" not in submitted.result
        assert "remote_unreachable" not in submitted.result
    assert calls == [], "the command's own process reads nothing from the remote"
    assert "remote run cache" not in result.output
