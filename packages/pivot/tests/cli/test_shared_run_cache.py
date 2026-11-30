"""Two clones of one project share run-cache rows through the remote: the subprocess rows of
Tables A (A21, A23, A25) and G (a restored row's run id and prune) of BET-1792's plan.

Each test drives the installed ``pivot`` (``helpers.run_pivot``) as a user does. The project is
committed with its remote (``.pivot/config.yaml``) and no lock, cache or state; clone A, at one
path, runs it and pushes its objects and run-cache rows (``pivot push --remote-run-cache``);
clone B, at another path and depth, starts from the commit alone. The remote is a bucket on the
in-process moto server (``moto_services``), or on fake-gcs-server (``gcs_bucket``, which needs
Docker: skipped without it, run in CI). Each stage function appends its name to a log outside
both clones, so a test sees which stages ran.

This module imports no module that v0.11.3 lacks (``pivot.remote.run_cache`` is new): there it
collects, and each test fails on the option, the row layout or the restore it names. Keys are
computed inside test bodies (``run_history.stage_run_key``, ``keys.run_cache_key``).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import uuid
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

import boto3
import pytest

from pivot import loaders, run_history, skip, types
from pivot.remote import keys
from pivot.storage import cache, lock, state
from tests import helpers

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Iterable, Mapping

# The project's chain, in the order it runs; each stage reads the output of the one before
_CHAIN = ("p/first", "p/second", "p/third")
# What `pivot repro --jsonl` reports for a stage restored from a remote row
_REMOTE_HIT = ("cached", "unchanged (remote run cache)")
# The prefix of the remote in every bucket these tests make (`<bucket>/cache`)
_PREFIX = "cache/"


def _pipeline(log: pathlib.Path, gate: pathlib.Path | None = None) -> str:
    """A pipeline of three stages, p/first -> p/second -> p/third, over the input in.txt. Each
    stage appends its name to ``log``, a path outside every clone, so every clone of one commit
    logs there. With ``gate``, each stage, once it has logged, waits until ``gate`` exists."""
    return f'''\
import os
import time

from pivot import Pipeline, stage

_LOG = {str(log)!r}
_GATE = {None if gate is None else str(gate)!r}


def _log_run(name: str) -> None:
    with open(_LOG, "a") as log:
        log.write(name + "\\n")
    deadline = time.monotonic() + 300
    while _GATE is not None and not os.path.exists(_GATE) and time.monotonic() < deadline:
        time.sleep(0.05)


@stage
def first(text: str) -> str:
    _log_run("p/first")
    return text.upper()


@stage
def second(first: str) -> str:
    _log_run("p/second")
    return first + "!"


@stage
def third(second: str) -> str:
    _log_run("p/third")
    return second * 2


with Pipeline("p") as pipeline:
    third(second(first(pipeline.input("in.txt", t=str))))
'''


def _ran(log: pathlib.Path) -> list[str]:
    """Each stage whose function ran, in the order it ran, by the stage log."""
    return log.read_text().splitlines() if log.exists() else []


# =============================================================================
# The remote
# =============================================================================


class _Remote(NamedTuple):
    """A remote as a `pivot` process reaches it."""

    url: str  # as pivot normalizes it (``RemoteStorage.url``)
    env: dict[str, str]  # the environment that reaches it
    endpoint_var: str  # the variable of ``env`` that names the server's endpoint


class _S3Client(Protocol):
    """The boto3 S3 client calls these tests make; boto3 ships no stubs."""

    def create_bucket(self, **kwargs: object) -> object: ...

    def put_object(self, **kwargs: object) -> object: ...

    def get_object(self, **kwargs: object) -> dict[str, Any]: ...

    def delete_object(self, **kwargs: object) -> object: ...

    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...


class _Bucket(NamedTuple):
    """A moto bucket that is a project's remote, and a client for what it holds."""

    remote: _Remote
    client: _S3Client
    name: str


def _s3_bucket(endpoint: str) -> _Bucket:
    """A fresh bucket on the moto server at ``endpoint``, as the remote ``s3://<bucket>/cache``."""
    client = cast(
        "_S3Client",
        boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    name = f"shared-{uuid.uuid4().hex[:8]}"
    client.create_bucket(Bucket=name)
    env = {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    return _Bucket(_Remote(f"s3://{name}/cache", env, "AWS_ENDPOINT_URL"), client, name)


def _bucket_keys(bucket: _Bucket, prefix: str) -> list[str]:
    """Every object name under ``prefix`` in ``bucket``, sorted."""
    listed = bucket.client.list_objects_v2(Bucket=bucket.name, Prefix=prefix)
    return sorted(str(item["Key"]) for item in listed.get("Contents", []))


def _bucket_read(bucket: _Bucket, key: str) -> bytes:
    body = bucket.client.get_object(Bucket=bucket.name, Key=key)["Body"]
    return cast("bytes", body.read())


def _remote_for(request: pytest.FixtureRequest, kind: str) -> _Remote:
    """The remote of kind ``kind``: a moto bucket (``s3``) or a fake-gcs-server bucket (``gcs``,
    skipped without Docker)."""
    if kind == "s3":
        return _s3_bucket(request.getfixturevalue("moto_services")["s3"]).remote
    server: str = request.getfixturevalue("fake_gcs_server")
    name: str = request.getfixturevalue("gcs_bucket")
    return _Remote(
        f"gs://{name}/cache", {"STORAGE_EMULATOR_HOST": server}, "STORAGE_EMULATOR_HOST"
    )


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> _Remote:
    return _remote_for(request, request.param)


# =============================================================================
# The project and its clones
# =============================================================================


class _Clones(NamedTuple):
    """One commit of a project, cloned twice."""

    home: pathlib.Path
    a: pathlib.Path  # the clone that runs the pipeline and pushes
    b: pathlib.Path  # a clone at another path and depth, holding the commit alone
    log: pathlib.Path  # each stage run appends its stage's name here


def _project(
    tmp_path: pathlib.Path, remote_url: str | None, pipeline: str, files: Mapping[str, str]
) -> tuple[pathlib.Path, pathlib.Path]:
    """A committed pivot project in a git repository (``helpers.git_project``): ``pipeline`` as
    its pipeline.py, ``files`` beside it, and ``remote_url``, when given, as its one remote,
    ``origin``, the default. Returns its root and the home its commands run with."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(pipeline)
    (root / ".gitignore").write_text("/data/p/\n__pycache__/\n")
    for relpath, text in files.items():
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(text)
    if remote_url is not None:
        helpers.ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", remote_url))
        helpers.ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "project"))
    return root, home


def _clones(
    tmp_path: pathlib.Path,
    remote: _Remote,
    pipeline: str | None = None,
    files: Mapping[str, str] | None = None,
) -> _Clones:
    """The chain project (``_pipeline``, in.txt holding ``hello``), or ``pipeline`` with
    ``files``, committed with ``remote`` and cloned at two paths of different depths."""
    log = tmp_path / "stage-runs.log"
    origin, home = _project(
        tmp_path,
        remote.url,
        _pipeline(log) if pipeline is None else pipeline,
        {"data/raw/in.txt": "hello\n"} if files is None else files,
    )
    a = tmp_path / "a" / "project"
    b = tmp_path / "b" / "elsewhere" / "project"
    for clone in (a, b):
        clone.parent.mkdir(parents=True)
        helpers.ok(
            helpers.run_cli(clone.parent, home, "git", "clone", "-q", str(origin), str(clone))
        )
    return _Clones(home, a, b, log)


def _run_and_push(made: _Clones, remote: _Remote) -> None:
    """Clone A runs the pipeline, then pushes its objects and run-cache rows."""
    helpers.ok(helpers.run_pivot(made.a, made.home, "repro", extra_env=remote.env))
    helpers.ok(
        helpers.run_pivot(made.a, made.home, "push", "--remote-run-cache", extra_env=remote.env)
    )


def _repro(
    clone: pathlib.Path, made: _Clones, remote: _Remote, *args: str
) -> subprocess.CompletedProcess[str]:
    """`pivot repro --jsonl` with ``args`` in ``clone``, which must exit 0."""
    proc = helpers.run_pivot(clone, made.home, "repro", "--jsonl", *args, extra_env=remote.env)
    helpers.ok(proc)
    return proc


def _outcomes(stdout: str) -> dict[str, tuple[object, object]]:
    """The status and reason a `--jsonl` run reports for each stage."""
    return {
        stage: (event["status"], event["reason"])
        for stage, event in helpers.completed_stages(stdout).items()
    }


# =============================================================================
# What a clone holds
# =============================================================================


def _lock_data(clone: pathlib.Path, stage: str) -> types.LockData:
    locked = lock.StageLock(stage, lock.get_stages_dir(clone / ".pivot")).read()
    assert locked is not None, f"{stage} has no lock in {clone}"
    return locked


def _refs(identities: Iterable[types.ArtifactIdentity]) -> list[types.ArtifactRef]:
    """Artifact references for ``identities``, none a metric, as the registry declares them."""
    return [
        types.ArtifactRef(
            identity=identity, format=loaders.Text(), python_type=str, tag=types.ArtifactTag.DATA
        )
        for identity in identities
    ]


def _run_key(clone: pathlib.Path, stage: str) -> str:
    """The 64-hex run key of the run of ``stage`` that its lock in ``clone`` records."""
    locked = _lock_data(clone, stage)
    return run_history.stage_run_key(
        locked["code_manifest"],
        locked["params"],
        _refs(locked["dep_hashes"]),
        locked["dep_hashes"],
        _refs(locked["output_hashes"]),
    )


def _output_hashes(clone: pathlib.Path, stage: str) -> set[str]:
    """The hash of each output the lock of ``stage`` in ``clone`` records."""
    return {output["hash"] for output in _lock_data(clone, stage)["output_hashes"].values()}


def _rows(clone: pathlib.Path) -> dict[str, dict[str, object]]:
    """Each local run-cache row of ``clone``, parsed, by its key (``<stage>:<16-hex key>``)."""
    with state.StateDB(clone / ".pivot", readonly=True) as db:
        stored = db.list_run_cache_rows()
    return {name: json.loads(body) for name, body in stored}


def _runs(clone: pathlib.Path) -> list[run_history.RunManifest]:
    """The run history of ``clone``, newest first."""
    with state.StateDB(clone / ".pivot", readonly=True) as db:
        return db.list_runs(limit=1000)


def _cached(clone: pathlib.Path) -> set[str]:
    """Every object the cache of ``clone`` holds."""
    files = clone / ".pivot" / "cache" / "files"
    return {
        prefix.name + entry.name
        for prefix in files.iterdir()
        if len(prefix.name) == 2
        for entry in prefix.iterdir()
        if cache.is_valid_hash(prefix.name + entry.name)
    }


def _outputs(clone: pathlib.Path) -> dict[str, bytes]:
    """The bytes of the output file of each stage of the chain that ``clone`` holds."""
    return {
        stage: (clone / "data" / f"{stage}.txt").read_bytes()
        for stage in _CHAIN
        if (clone / "data" / f"{stage}.txt").exists()
    }


def _set_input(clone: pathlib.Path, text: str) -> None:
    (clone / "data" / "raw" / "in.txt").write_text(text)


def _lines_starting(stderr: str, head: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith(head)]


# =============================================================================
# Table A: a whole chain restores in a clone at another path (A21)
# =============================================================================


def test_clone_at_another_path_reuses_results_another_clone_pushed(
    tmp_path: pathlib.Path, remote: _Remote
) -> None:
    """A21 (BET-36 Task 4.2's test, on this design): clone B, at another path, with no lock,
    cache or state, restores p/first from the remote; p/second computes its key from that
    restored output and restores, and so does p/third. No stage function runs, and each output
    equals clone A's by hash."""
    made = _clones(tmp_path, remote)
    _run_and_push(made, remote)
    assert _ran(made.log) == list(_CHAIN)

    restored = _repro(made.b, made, remote, "--remote-run-cache")

    assert _outcomes(restored.stdout) == dict.fromkeys(_CHAIN, _REMOTE_HIT), restored.stderr
    assert _ran(made.log) == list(_CHAIN), "no stage function ran in clone B"
    for stage in _CHAIN:
        assert (
            _lock_data(made.b, stage)["output_hashes"] == _lock_data(made.a, stage)["output_hashes"]
        ), stage
    assert _outputs(made.b) == _outputs(made.a)
    assert set(_outputs(made.b)) == set(_CHAIN)


# =============================================================================
# Table A: no usable remote (A23)
# =============================================================================


@pytest.mark.parametrize(
    ("remotes", "shadowed", "message"),
    [
        pytest.param(
            {},
            (),
            "No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one.",
            id="none",
        ),
        pytest.param(
            {"origin": "s3://origin-bucket/cache", "backup": "s3://backup-bucket/cache"},
            (),
            "No default remote set and multiple remotes configured. Pass --remote <name> to "
            + "push, pull, fetch or get, or run 'pivot config set default_remote <name>' to set "
            + "a default.",
            id="several",
        ),
        pytest.param(
            {"origin": "s3://origin-bucket/cache"},
            ("aioboto3",),
            "aioboto3 is required for S3 remote storage. Install with: pip install pivot[s3]",
            id="no-extra",
        ),
    ],
)
def test_remote_run_cache_with_no_usable_remote_is_refused(
    tmp_path: pathlib.Path, remotes: dict[str, str], shadowed: tuple[str, ...], message: str
) -> None:
    """A23: `pivot repro --remote-run-cache` with no remote configured, with several and no
    `default_remote`, or without the backend's extra installed, is refused before any stage
    runs, exit 1, naming the option and the setting to fix (``remote_config.get_remote_url``'s
    messages, and the backend's own when its library is missing). The extra is missing as it is
    for a user without it: a directory first on ``PYTHONPATH`` whose ``aioboto3`` package raises
    the ``ModuleNotFoundError`` Python raises for a package that is not installed."""
    log = tmp_path / "stage-runs.log"
    root, home = _project(tmp_path, None, _pipeline(log), {"data/raw/in.txt": "hello\n"})
    for name, url in remotes.items():
        helpers.ok(helpers.run_pivot(root, home, "config", "set", f"remotes.{name}", url))
    shadow = tmp_path / "shadow"
    shadow.mkdir()
    for module in shadowed:
        (shadow / module).mkdir()
        (shadow / module / "__init__.py").write_text(
            f"raise ModuleNotFoundError(\"No module named '{module}'\", name={module!r})\n"
        )
    search_path = [str(shadow), *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]

    refused = helpers.run_pivot(
        root,
        home,
        "repro",
        "--remote-run-cache",
        extra_env={"PYTHONPATH": os.pathsep.join(search_path)},
    )

    out = refused.stdout + refused.stderr
    assert refused.returncode == 1, out
    assert "--remote-run-cache" in refused.stderr, out
    assert message in refused.stderr, out
    assert _ran(log) == [], "refused before any stage"
    assert not (root / ".pivot" / "stages" / "p").exists(), "no stage wrote a lock"


# =============================================================================
# Table A: a miss is named on stderr in every output mode (A25)
# =============================================================================

_TIMING_KEYS = frozenset({"duration_ms", "total_duration_ms", "timestamp"})


def _events_without_timing(stdout: str) -> list[dict[str, object]]:
    """Each JSONL event of ``stdout`` (every line must parse), without its wall-clock fields."""
    return [
        {key: value for key, value in event.items() if key not in _TIMING_KEYS}
        for event in helpers.jsonl_events(stdout)
    ]


def _report_without_timing(stdout: str) -> list[str]:
    """The lines of the plain report, each duration replaced by ``<t>``."""
    return [re.sub(r"\d+(\.\d+)?(ms|s)\b", "<t>", line) for line in stdout.splitlines()]


def _json_error(body: bytes) -> str:
    """What ``json`` says of ``body``, which must not parse as JSON."""
    try:
        json.loads(body)
    except json.JSONDecodeError as error:
        return str(error)
    raise AssertionError(f"{body!r} parses as JSON")


@pytest.mark.parametrize(
    ("args", "normalized"),
    [
        pytest.param((), _report_without_timing, id="plain"),
        pytest.param(("--json",), _events_without_timing, id="json"),
        pytest.param(("--jsonl",), _events_without_timing, id="jsonl"),
    ],
)
def test_a_miss_is_named_on_stderr_in_every_output_mode(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    args: tuple[str, ...],
    normalized: Callable[[str], object],
) -> None:
    """A25: the remote's row of p/first is not JSON. The stdout of clone B's `pivot repro
    --remote-run-cache` is what the same run prints with no row at that key (p/first runs,
    p/second and p/third restore from their rows), wall-clock values aside; its stderr holds one
    warning naming the stage, the remote URL, the row key and the cause; neither stream holds an
    HTTP client's exception text."""
    bucket = _s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _run_and_push(made, bucket.remote)
    key = _run_key(made.a, "p/first")
    row = keys.run_cache_key(_PREFIX, "p/first", key)
    assert row in _bucket_keys(bucket, f"{_PREFIX}ac/"), "clone A pushed the row of p/first"
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=b"not json")
    command = ("repro", "--remote-run-cache", *args)

    missed = helpers.run_pivot(made.b, made.home, *command, extra_env=bucket.remote.env)
    helpers.ok(helpers.run_cli(made.b, made.home, "git", "clean", "-xdfq"))
    bucket.client.delete_object(Bucket=bucket.name, Key=row)
    unmissed = helpers.run_pivot(made.b, made.home, *command, extra_env=bucket.remote.env)

    helpers.ok(missed)
    helpers.ok(unmissed)
    assert normalized(missed.stdout) == normalized(unmissed.stdout), missed.stdout
    head = f"Stage 'p/first': remote run cache miss at {bucket.remote.url}/ac/p/first/{key}.json: "
    (warning,) = _lines_starting(missed.stderr, head)
    assert warning.endswith(". The stage runs."), warning
    detail = warning.removeprefix(head).removesuffix(". The stage runs.")
    assert "cannot be read" in detail, warning
    assert _json_error(b"not json") in detail, warning
    assert _lines_starting(unmissed.stderr, "Stage 'p/first': remote run cache miss") == []
    for text in ("Traceback", "botocore", "aiohttp", "ClientError", "RequestInfo"):
        assert text not in missed.stdout + missed.stderr, text


# =============================================================================
# Table G: a restored row's run id and prune
# =============================================================================


def _restored(made: _Clones, bucket: _Bucket) -> None:
    """Clone A runs and pushes; clone B restores the whole chain from the remote's rows."""
    _run_and_push(made, bucket.remote)
    restored = _repro(made.b, made, bucket.remote, "--remote-run-cache")
    assert _outcomes(restored.stdout) == dict.fromkeys(_CHAIN, _REMOTE_HIT), restored.stderr


def _remote_rows(made: _Clones, bucket: _Bucket) -> dict[str, dict[str, object]]:
    """Each stage's row as clone B files it from the remote: the row clone A pushed at the 64-hex
    key, at that key's first 16 characters, the local key, with the run id ``__remote__``."""
    expected = dict[str, dict[str, object]]()
    for stage in _CHAIN:
        key = _run_key(made.a, stage)
        pushed = json.loads(_bucket_read(bucket, keys.run_cache_key(_PREFIX, stage, key)))
        expected[f"{stage}:{key[:16]}"] = {**pushed, "run_id": "__remote__"}
    return expected


def test_a_remote_restore_files_its_row_as_remote(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """G1: each stage restored from the remote is filed locally at its 16-hex key, the key clone
    A filed its own row at, with the bytes clone A pushed and the run id ``__remote__``."""
    bucket = _s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)

    _restored(made, bucket)

    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == sorted(
        keys.run_cache_key(_PREFIX, stage, _run_key(made.a, stage)) for stage in _CHAIN
    )
    assert _rows(made.b) == _remote_rows(made, bucket)
    assert set(_rows(made.b)) == set(_rows(made.a)), "the local key is the one clone A filed at"


@pytest.mark.parametrize("later_runs", [0, 1, 2])
def test_a_remote_row_outlives_run_history_retention(
    tmp_path: pathlib.Path, moto_services: dict[str, str], later_runs: int
) -> None:
    """G2: with `core.run_history_retention` at 1, each run prunes the history to one run and
    drops the rows of the runs it removes; after 0, 1 and 2 more runs, the rows restored from
    the remote stay, filed as ``__remote__``."""
    bucket = _s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    helpers.ok(
        helpers.run_pivot(made.b, made.home, "config", "set", "core.run_history_retention", "1")
    )
    _restored(made, bucket)
    expected = _remote_rows(made, bucket)

    for _ in range(later_runs):
        _repro(made.b, made, bucket.remote)

    assert len(_runs(made.b)) == 1, "each run pruned the history to the retention"
    assert _rows(made.b) == expected


def test_gc_keeps_a_remote_rows_objects(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """G3: clone B restores the chain from the remote, then runs it on two other inputs, so its
    locks name the last run's objects and the first input's objects are named only by the rows
    restored from the remote. `pivot gc`, with the retention now 1, prunes the history to the
    last run, which drops the second run's rows, and removes the second run's objects, which
    nothing names; the rows restored from the remote stay, and gc keeps their objects."""
    bucket = _s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _restored(made, bucket)
    restored_rows = _remote_rows(made, bucket)
    restored_objects = {key for stage in _CHAIN for key in _output_hashes(made.a, stage)}
    _set_input(made.b, "second input\n")
    _repro(made.b, made, bucket.remote)
    second_objects = {key for stage in _CHAIN for key in _output_hashes(made.b, stage)}
    _set_input(made.b, "third input\n")
    _repro(made.b, made, bucket.remote)
    third_objects = {key for stage in _CHAIN for key in _output_hashes(made.b, stage)}
    assert len(_runs(made.b)) == 3
    helpers.ok(
        helpers.run_pivot(made.b, made.home, "config", "set", "core.run_history_retention", "1")
    )

    collected = helpers.run_pivot(
        made.b, made.home, "gc", "--yes", "--grace-hours", "0", extra_env=bucket.remote.env
    )

    out = helpers.ok(collected)
    assert "Pruned 2 runs beyond the retention of 1" in out, out
    current = _rows(made.b)
    assert {name: current[name] for name in restored_rows if name in current} == restored_rows
    assert _cached(made.b) == restored_objects | third_objects, out
    assert second_objects.isdisjoint(_cached(made.b)), "gc removed what nothing names"


def test_a_local_restore_from_a_remote_row_keeps_its_run_id(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """G4: clone B restores the chain from the remote (input A), runs it on input B, and is then
    given input A again: each stage restores from its local row (tier 3), and the row keeps the
    run id ``__remote__``."""
    bucket = _s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _restored(made, bucket)
    expected = _remote_rows(made, bucket)
    _set_input(made.b, "other input\n")
    _repro(made.b, made, bucket.remote)
    ran_before = _ran(made.log)
    _set_input(made.b, "hello\n")

    back = _repro(made.b, made, bucket.remote)

    assert _outcomes(back.stdout) == dict.fromkeys(_CHAIN, ("cached", "unchanged (run cache)"))
    assert _ran(made.log) == ran_before, "no stage function ran"
    current = _rows(made.b)
    assert {name: current[name] for name in expected if name in current} == expected


def test_a_local_restore_from_a_local_row_is_as_today(tmp_path: pathlib.Path) -> None:
    """G5, as at v0.11.3: a project runs the chain on input A, then on input B, and is then given
    input A again. Each stage restores from the row its first run filed, and that row is filed
    again under the run id of the run that restored it."""
    log = tmp_path / "stage-runs.log"
    root, home = _project(tmp_path, None, _pipeline(log), {"data/raw/in.txt": "hello\n"})
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    _set_input(root, "other input\n")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    ran_before = _ran(log)
    _set_input(root, "hello\n")

    back = helpers.run_pivot(root, home, "repro", "--jsonl")

    helpers.ok(back)
    assert _outcomes(back.stdout) == dict.fromkeys(_CHAIN, ("cached", "unchanged (run cache)"))
    assert _ran(log) == ran_before, "no stage function ran"
    (restoring,) = [
        run for run in _runs(root) if run["stages"]["p/first"]["reason"] == "unchanged (run cache)"
    ]
    current = _rows(root)
    for stage in _CHAIN:
        input_hash = restoring["stages"][stage]["input_hash"]
        assert current[f"{stage}:{input_hash}"]["run_id"] == restoring["run_id"], stage


_FLAGGED_PIPELINE = '''\
import os

from pivot import Pipeline, stage

_FLAG = {flag!r}


@stage
def first(text: str) -> str:
    if os.path.exists(_FLAG):
        scope = {{}}
        exec("import helpers.lib as loaded", scope)
    return text.upper()


with Pipeline("p") as pipeline:
    first(pipeline.input("in.txt", t=str))
'''


def test_a_flagged_run_deletes_a_remote_row_at_its_key(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """G6: p/first imports a user module its fingerprint does not cover only while a flag file
    outside the project exists. Clone A runs it without the flag and pushes; clone B restores it
    from the remote, filed as ``__remote__``; then, with the flag, a forced run at the same key
    imports the module, so its result is not reusable, and it deletes the row at its key, the
    ``__remote__`` row too, as it deletes any row there (``worker.py:3100-3104``)."""
    flag = tmp_path / "import-the-helper"
    bucket = _s3_bucket(moto_services["s3"])
    made = _clones(
        tmp_path,
        bucket.remote,
        _FLAGGED_PIPELINE.format(flag=str(flag)),
        {"data/raw/in.txt": "hello\n", "helpers/__init__.py": "", "helpers/lib.py": "VALUE = 1\n"},
    )
    _run_and_push(made, bucket.remote)
    key = _run_key(made.a, "p/first")
    restored = _repro(made.b, made, bucket.remote, "--remote-run-cache")
    assert _outcomes(restored.stdout) == {"p/first": _REMOTE_HIT}, restored.stderr
    assert _rows(made.b)[f"p/first:{key[:16]}"]["run_id"] == "__remote__"
    flag.write_text("")

    flagged = _repro(made.b, made, bucket.remote, "--force", "p/first")

    assert _outcomes(flagged.stdout) == {"p/first": ("ran", "forced")}, flagged.stderr
    marks = [
        name
        for name in _lock_data(made.b, "p/first")["code_manifest"]
        if name.startswith(skip.UNCOVERED_IMPORT_KEY_PREFIX)
    ]
    assert marks == [f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}helpers, helpers.lib"], "flagged"
    assert _rows(made.b) == {}, "the row at the flagged run's key is gone"
