"""Two clones of one project share run-cache rows through the remote: the subprocess rows of
Tables A (A21, A23, A25, A28), B (pushing a stage's row: B3, B9's command half, B13-B15, B19-B23,
B27-B29's end-to-end halves, B36, B46-B48, and P19-P21, a dry run that names each row push that
would fail and checks the row already on the remote), C (``pivot status --remote-run-cache``
agrees with the run it predicts, and C24, warns of no listing file that a producer's restore from
a local row replaces), D (``pivot pull --remote-run-cache``, with L10, the requests at once of its
walk and downloads, L12, its count of a row whose objects failed to download, and U4, a URL
credential in its line for a stage it fetches no row for), G (a restored row's run id and prune)
and U5 (a URL credential with a control character in its password, in a row miss and in a
completion push's failure).

Each test drives the installed ``pivot`` (``helpers.run_pivot``) as a user does. The project is
committed with its remote (``.pivot/config.yaml``) and no lock, cache or state; clone A, at one
path, runs it and pushes its objects and run-cache rows (``pivot push --remote-run-cache``);
clone B, at another path and depth, starts from the commit alone. The remote is a bucket on the
in-process moto server (``moto_services``), or on fake-gcs-server (``gcs_bucket``, which needs
Docker: skipped without it, run in CI). Each stage function appends its name to a log outside
both clones, so a test sees which stages ran. L10, U4, U5 and P21 drive the same command through
a probe (``python -c``) that runs ``pivot``'s CLI: L10's logs each HTTP request its S3 client
sends, U4's makes its S3 backend's row read fail, U5's does both, failing the backend methods it
names, and P21's probes log each request and fail either the backend methods they name or the
filesystem lookup of one stage's absent directory-listing cache object. The probes that log
requests share one HTTP recorder.

This module imports no module that v0.11.3 lacks (``pivot.remote.run_cache`` is new): there it
collects, and each test fails on the option, the row layout or the restore it names. A run key
is one a run reports (``helpers.run_keys``); a row's name is computed inside a test body
(``keys.run_cache_key``). B15 stops a `pivot repro --push` it started; B9's command half needs
fake-gcs-server.
"""

from __future__ import annotations

import asyncio
import collections
import functools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import aiohttp
import moto.s3.responses
import pytest
import yaml
from gcloud.aio import storage as gcloud_storage

from pivot import run_history, skip, types
from pivot.remote import keys
from pivot.storage import cache, listing, lock, state, workspace
from tests import buckets, deep_input_support, helpers
from tests.cli import keep_going_agreement, map_removal_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterable, Mapping

    from pytest_mock import MockerFixture

# The project's chain, in the order it runs; each stage reads the output of the one before
_CHAIN = ("p/first", "p/second", "p/third")
# What `pivot repro --jsonl` reports for a stage restored from a remote row
_REMOTE_HIT = ("cached", "remote run cache")
# The prefix of the remote in every bucket these tests make (`<bucket>/cache`)
_PREFIX = "cache/"


def _pipeline(log: pathlib.Path, gate: pathlib.Path | None = None) -> str:
    """A pipeline of three stages, p/first -> p/second -> p/third, over the input in.txt. Each
    stage appends its name to ``log``, a path outside every clone, so every clone of one commit
    logs there. With ``gate``, p/third, once it has logged, waits until ``gate`` exists, so a run
    can be stopped while it runs."""
    return f"""\
import os
import time

from pivot import Pipeline, stage

_LOG = {str(log)!r}
_GATE = {None if gate is None else str(gate)!r}


def _log_run(name: str) -> None:
    with open(_LOG, "a") as log:
        log.write(name + "\\n")
    deadline = time.monotonic() + 300
    while _GATE is not None and name == "p/third" and not os.path.exists(_GATE):
        if time.monotonic() > deadline:
            break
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
"""


def _ran(log: pathlib.Path) -> list[str]:
    """Each stage whose function ran, in the order it ran, by the stage log."""
    return log.read_text().splitlines() if log.exists() else []


# =============================================================================
# The remote
# =============================================================================


def _bucket_keys(bucket: buckets.S3Bucket, prefix: str) -> list[str]:
    """Every object name under ``prefix`` in ``bucket``, sorted."""
    listed = bucket.client.list_objects_v2(Bucket=bucket.name, Prefix=prefix)
    return sorted(str(item["Key"]) for item in listed.get("Contents", []))


def _bucket_read(bucket: buckets.S3Bucket, key: str) -> bytes:
    body = bucket.client.get_object(Bucket=bucket.name, Key=key)["Body"]
    return cast("bytes", body.read())


def _remote_for(request: pytest.FixtureRequest, kind: str) -> buckets.Remote:
    """The remote of kind ``kind``: a moto bucket (``s3``) or a fake-gcs-server bucket (``gcs``,
    skipped without Docker)."""
    if kind == "s3":
        return buckets.s3_bucket(request.getfixturevalue("moto_services")["s3"]).remote
    server: str = request.getfixturevalue("fake_gcs_server")
    name: str = request.getfixturevalue("gcs_bucket")
    return buckets.Remote(f"gs://{name}/cache", {"STORAGE_EMULATOR_HOST": server})


@pytest.fixture(params=["s3", "gcs"])
def remote(request: pytest.FixtureRequest) -> buckets.Remote:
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
    remote: buckets.Remote,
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


def _run_and_push(made: _Clones, remote: buckets.Remote) -> dict[str, str]:
    """Clone A runs the pipeline, then pushes its objects and run-cache rows. Returns the run key
    each stage's run reports."""
    ran = helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=remote.env)
    helpers.ok(ran)
    helpers.ok(
        helpers.run_pivot(made.a, made.home, "push", "--remote-run-cache", extra_env=remote.env)
    )
    return helpers.run_keys(ran.stdout)


def _repro(
    clone: pathlib.Path, made: _Clones, remote: buckets.Remote, *args: str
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
    locked = lock.StageLock(stage, lock.get_stages_dir(clone / ".pivot")).read(foresee=None)
    assert locked is not None, f"{stage} has no lock in {clone}"
    return locked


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
    tmp_path: pathlib.Path, remote: buckets.Remote
) -> None:
    """A21: clone B, at another path, with no lock, cache or state, restores p/first from the
    remote; p/second computes its key from that restored output and restores, and so does
    p/third. No stage function runs, and each output equals clone A's by hash."""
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
    p/second and p/third restore from their rows), wall-clock values aside, except that the
    JSON result of p/first ends its reason with the miss, as every decision does; its stderr
    holds one warning naming the stage, the remote URL, the row key and the cause; neither stream
    holds an HTTP client's exception text."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    key = _run_and_push(made, bucket.remote)["p/first"]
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
    head = f"Stage 'p/first': remote run cache miss at {bucket.remote.url}/ac/p/first/{key}.json: "
    (warning,) = _lines_starting(missed.stderr, head)
    assert warning.endswith(". The stage runs."), warning
    detail = warning.removeprefix(head).removesuffix(". The stage runs.")
    assert "cannot be read" in detail, warning
    assert _json_error(b"not json") in detail, warning
    assert _lines_starting(unmissed.stderr, "Stage 'p/first': remote run cache miss") == []
    expected = normalized(unmissed.stdout)
    if args:
        for event in cast("list[dict[str, object]]", expected):
            if event["type"] == "stage_complete" and event["stage"] == "p/first":
                event["reason"] = f"{event['reason']}; remote run cache: {detail}"
    assert normalized(missed.stdout) == expected, missed.stdout
    for text in ("Traceback", "botocore", "aiohttp", "ClientError", "RequestInfo"):
        assert text not in missed.stdout + missed.stderr, text


# =============================================================================
# Table A: a mapped instance restored from the remote records its membership (A28)
# =============================================================================


def test_a_mapped_instance_restored_from_the_remote_records_its_membership(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """A28: clone A runs a mapped pipeline with `pivot repro --push`; clone B, at another path
    with no lock, cache or state, restores every stage, each mapped instance included, from the
    remote's row with no run. Each restored instance's lock records `instance_of` from clone B's
    registration, while the remote row JSON holds no `instance_of` key. Once clone B unmaps the
    stage in `pipeline.py`, `pivot repro` removes the restored instances' locks and outputs."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _MAPPED_PIPELINE, _MAPPED_FILES)
    run_keys = _pushed(made, bucket)

    restored = _repro(made.b, made, bucket.remote, "--remote-run-cache")

    assert _outcomes(restored.stdout) == dict.fromkeys(_MAPPED_STAGES, _REMOTE_HIT), restored.stderr
    instances = ("p/cut@a", "p/cut@b")
    for instance in instances:
        locked = _lock_data(made.b, instance)
        assert "instance_of" in locked and locked["instance_of"] == "p/cut", (instance, locked)
        assert (made.b / "data" / f"{instance}.yaml").is_file(), instance
    for stage in ("p/plan", "p/pick"):
        assert "instance_of" not in _lock_data(made.b, stage), stage
    for stage in _MAPPED_STAGES:
        row = json.loads(_bucket_read(bucket, _row_on_remote(run_keys, stage)))
        assert "instance_of" not in row, (stage, row)

    pipeline = made.b / "pipeline.py"
    unmapped = pipeline.read_text().replace("cut(pipeline.map(planned))", 'cut(planned["a.yaml"])')
    assert unmapped != pipeline.read_text()
    pipeline.write_text(unmapped)

    ran = helpers.run_pivot(made.b, made.home, "repro", extra_env=bucket.remote.env)
    helpers.ok(ran)
    output = ran.stdout + ran.stderr
    assert "p/cut: no longer mapped; removed p/cut@a, p/cut@b" in output, output
    stages_dir = lock.get_stages_dir(made.b / ".pivot")
    for instance in instances:
        assert not lock.StageLock(instance, stages_dir).path.exists(), instance
        assert not (made.b / "data" / f"{instance}.yaml").exists(), instance
    status = helpers.run_pivot(
        made.b, made.home, "status", "--stages-only", extra_env=bucket.remote.env
    )
    helpers.ok(status)
    assert "orphaned" not in status.stdout + status.stderr, status.stdout + status.stderr


def test_predictions_of_an_instance_its_remote_expansion_lacks_agree_with_the_run(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Clone B, with no lock, cache or state, finds p/plan current only by the remote's row, so
    before that row no expansion of p/cut is known and p/cut@zzz is no unknown stage. `pivot
    repro --remote-run-cache --keep-going p/cut@zzz p/pick` restores p/plan and p/pick from their
    rows, expands p/cut, whose files have no key zzz, and fails p/cut alone, exit 1. Its dry run
    agrees with it row by row (``keep_going_agreement.disagreements``): p/cut is a mapped stage
    the run would fail, with the run's reason, which `--explain` shows too, exit 0."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _MAPPED_PIPELINE, _MAPPED_FILES)
    _pushed(made, bucket)
    command = ("repro", "--remote-run-cache", "--keep-going")
    targets = ("p/cut@zzz", "p/pick")
    env = bucket.remote.env

    dry = helpers.run_pivot(
        made.b, made.home, *command, "--dry-run", "--jsonl", *targets, extra_env=env
    )
    explain = helpers.run_pivot(made.b, made.home, *command, "--explain", *targets, extra_env=env)
    ran = helpers.run_pivot(made.b, made.home, *command, "--jsonl", *targets, extra_env=env)

    shown = (
        f"{dry.stdout}{dry.stderr}\n--- --explain\n{explain.stdout}{explain.stderr}"
        + f"\n--- the run\n{ran.stdout}{ran.stderr}"
    )
    found = keep_going_agreement.disagreements(
        dry,
        ran,
        roots=(made.b,),
        mapped=("p/cut",),
        producers=keep_going_agreement.discovered_producers(made.b),
    )
    assert found == [], f"{found}\n{shown}"
    outcomes = _outcomes(ran.stdout)
    assert (ran.returncode, outcomes["p/plan"], outcomes["p/pick"]) == (
        1,
        _REMOTE_HIT,
        _REMOTE_HIT,
    ), shown
    assert outcomes["p/cut"][0] == "failed", shown
    assert explain.returncode == 0, shown
    assert str(outcomes["p/cut"][1]) in explain.stdout + explain.stderr, shown


_MOVED_STAGES = ("p/plan", "p/cut@a", "p/cut@c", "p/pack@a", "p/pack@c")
_MOVED_PLAN = {"a": 1, "c": 3}


def _local_rows_for_moved_map(
    root: pathlib.Path, home: pathlib.Path, bucket: buckets.S3Bucket
) -> None:
    """Seed .state with real local rows, keeping the locks, listings and cache in .pivot."""
    map_removal_project.write_plan(root, _MOVED_PLAN)
    ran = helpers.run_pivot(root, home, "repro", "--jsonl", "p/cut")
    helpers.ok(ran)
    run_keys = helpers.run_keys(ran.stdout)
    with (
        state.StateDB(root / ".pivot", readonly=True) as old_db,
        state.StateDB(root / ".state") as new_db,
    ):
        for stage in _MOVED_STAGES[:3]:
            input_hash = run_history.local_run_cache_key(run_keys[stage])
            entry = old_db.lookup_run_cache(stage, input_hash)
            assert entry is not None, stage
            new_db.apply_deferred_writes(
                stage,
                types.DeferredWrites(
                    run_cache_input_hash=input_hash,
                    run_cache_entry=entry,
                ),
            )
    map_removal_project.write_plan(root, {"a": 1, "b": 2, "c": 3})
    helpers.ok(helpers.run_pivot(root, home, "repro", "p/plan"))


def _remote_rows_for_moved_map(
    root: pathlib.Path, home: pathlib.Path, bucket: buckets.S3Bucket
) -> None:
    """Only a second project's remote holds the desired producer and instance rows."""
    seed_dir = root.parent / "seed"
    seed_dir.mkdir()
    seed, seed_home = map_removal_project.project(
        seed_dir, map_removal_project.PIPELINE, plan=_MOVED_PLAN
    )
    for args in (
        ("config", "set", "remotes.origin", bucket.remote.url),
        ("push", "--remote-run-cache", "p/plan", "p/cut"),
    ):
        helpers.ok(helpers.run_pivot(seed, seed_home, *args, extra_env=bucket.remote.env))
    with state.StateDB(root / ".pivot") as db:
        db.delete_raw_many(
            [
                key
                for stage in ("p/cut@a", "p/cut@c")
                for key, _ in db.iter_prefix(f"runcache:{stage}:".encode())
            ]
        )


@pytest.mark.parametrize(
    ("arrange", "restore_reason"),
    [
        pytest.param(_local_rows_for_moved_map, "local run cache", id="local"),
        pytest.param(_remote_rows_for_moved_map, "remote run cache", id="remote"),
    ],
)
@pytest.mark.parametrize(
    ("commit_args", "committed_stages"),
    [
        pytest.param((), _MOVED_STAGES, id="commit"),
        pytest.param(("--no-commit",), (), id="no-commit"),
    ],
)
def test_row_restore_after_state_dir_move_expands_and_pushes_current_members(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    arrange: Callable[[pathlib.Path, pathlib.Path, buckets.S3Bucket], None],
    restore_reason: str,
    commit_args: tuple[str, ...],
    committed_stages: tuple[str, ...],
) -> None:
    """Restored producers select current listings before expansion and completion publication."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    root, home = map_removal_project.project(tmp_path, map_removal_project.PIPELINE)
    arrange(root, home, bucket)
    # Force the first mapped level through its row, and the second through execution.
    with state.StateDB(root / ".pivot") as db:
        db.delete_raw_many(
            [
                key
                for stage in ("p/pack@a", "p/pack@c")
                for key, _ in db.iter_prefix(f"runcache:{stage}:".encode())
            ]
        )
    for stage in _MOVED_STAGES[1:]:
        _stage_lock_path(root, stage).unlink()
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", bucket.remote.url))
    map_removal_project.move_state_dir(root, home)
    map_removal_project.write_plan(root, _MOVED_PLAN)
    old_stages = root / ".pivot" / "stages"
    before_locks = map_removal_project.files_under(old_stages)
    before_rows = {key: _bucket_read(bucket, key) for key in _bucket_keys(bucket, f"{_PREFIX}ac/")}

    restored = helpers.run_pivot(
        root,
        home,
        "repro",
        "--jsonl",
        "--remote-run-cache",
        "--push",
        *commit_args,
        extra_env=bucket.remote.env,
    )

    helpers.ok(restored)
    assert _outcomes(restored.stdout) == {
        **dict.fromkeys(_MOVED_STAGES[:3], ("cached", restore_reason)),
        **dict.fromkeys(_MOVED_STAGES[3:], ("ran", "No previous run")),
    }, restored.stdout + restored.stderr
    expansions = [
        event
        for event in helpers.jsonl_events(restored.stdout)
        if event["type"] == "stages_expanded"
    ]
    assert {event["template"]: sorted(event["stages"]) for event in expansions} == {
        "p/cut": ["p/cut@a", "p/cut@c"],
        "p/pack": ["p/pack@a", "p/pack@c"],
    }
    assert all(not event.get("removed") for event in expansions)
    assert map_removal_project.files_under(old_stages) == before_locks
    assert set(map_removal_project.files_under(root / "data" / "p" / "plan")) == {
        "a.yaml",
        "c.yaml",
    }
    stages_dir = root / ".state" / "stages"
    written = {stage for stage in _MOVED_STAGES if (stages_dir / f"{stage}.lock").exists()}
    assert written == set(committed_stages)
    after_rows = {key: _bucket_read(bucket, key) for key in _bucket_keys(bucket, f"{_PREFIX}ac/")}
    assert {key: after_rows[key] for key in before_rows} == before_rows
    restored_keys = helpers.run_keys(restored.stdout)
    assert set(after_rows) == set(before_rows) | {
        _row_on_remote(restored_keys, stage) for stage in committed_stages
    }, "only committed work may add remote rows"
    with state.StateDB(root / ".state", readonly=True) as db:
        records = {
            stage: record
            for stage in _MOVED_STAGES
            if (record := db.get_no_commit_record(stage)) is not None
        }
    assert set(records) == set(_MOVED_STAGES).difference(committed_stages)
    for stage, record in records.items():
        if "@" in stage:
            assert "instance_of" in record and record["instance_of"] == stage.split("@")[0]
    committed_listings = list(stages_dir.glob("p/plan=.listing"))
    assert len(committed_listings) == int("p/plan" in committed_stages)
    for committed_listing in committed_listings:
        current_listing = committed_listing.read_bytes()
        assert [entry["relpath"] for entry in listing.decode(current_listing)["files"]] == [
            "a.yaml",
            "c.yaml",
        ]
        producer = lock.StageLock("p/plan", stages_dir).read(foresee=None)
        assert producer is not None
        (directory,) = producer["output_hashes"].values()
        assert _bucket_read(bucket, keys.hash_to_key(_PREFIX, directory["hash"])) == current_listing
    for stage in set(committed_stages).difference({"p/plan"}):
        locked = lock.StageLock(stage, stages_dir).read(foresee=None)
        assert locked is not None
        assert "instance_of" in locked and locked["instance_of"] == stage.split("@")[0]


# =============================================================================
# Table G: a restored row's run id and prune
# =============================================================================


def _restored(made: _Clones, bucket: buckets.S3Bucket) -> dict[str, str]:
    """Clone A runs and pushes; clone B restores the whole chain from the remote's rows. Returns
    the run key each stage of clone A's run reports."""
    run_keys = _run_and_push(made, bucket.remote)
    restored = _repro(made.b, made, bucket.remote, "--remote-run-cache")
    assert _outcomes(restored.stdout) == dict.fromkeys(_CHAIN, _REMOTE_HIT), restored.stderr
    return run_keys


def test_a_remote_restore_files_its_row_as_remote(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """G1: each stage restored from the remote is filed locally at its 16-hex key, the key clone
    A filed its own row at, with the bytes clone A pushed and the run id ``__remote__``."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)

    run_keys = _restored(made, bucket)

    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(run_keys, _CHAIN)
    assert _rows(made.b) == _filed_as_remote(bucket, run_keys, _CHAIN)
    assert set(_rows(made.b)) == set(_rows(made.a)), "the local key is the one clone A filed at"


@pytest.mark.parametrize("later_runs", [0, 1, 2])
def test_a_remote_row_outlives_run_history_retention(
    tmp_path: pathlib.Path, moto_services: dict[str, str], later_runs: int
) -> None:
    """G2: with `core.run_history_retention` at 1, each run prunes the history to one run and
    drops the rows of the runs it removes; after 0, 1 and 2 more runs, the rows restored from
    the remote stay, filed as ``__remote__``."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    helpers.ok(
        helpers.run_pivot(made.b, made.home, "config", "set", "core.run_history_retention", "1")
    )
    run_keys = _restored(made, bucket)
    expected = _filed_as_remote(bucket, run_keys, _CHAIN)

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
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _restored(made, bucket)
    restored_rows = _filed_as_remote(bucket, run_keys, _CHAIN)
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
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _restored(made, bucket)
    expected = _filed_as_remote(bucket, run_keys, _CHAIN)
    _set_input(made.b, "other input\n")
    _repro(made.b, made, bucket.remote)
    ran_before = _ran(made.log)
    _set_input(made.b, "hello\n")

    back = _repro(made.b, made, bucket.remote)

    assert _outcomes(back.stdout) == dict.fromkeys(_CHAIN, ("cached", "local run cache"))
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
    assert _outcomes(back.stdout) == dict.fromkeys(_CHAIN, ("cached", "local run cache"))
    assert _ran(log) == ran_before, "no stage function ran"
    (restoring,) = [
        run for run in _runs(root) if run["stages"]["p/first"]["reason"] == "local run cache"
    ]
    current = _rows(root)
    for stage in _CHAIN:
        input_hash = restoring["stages"][stage]["input_hash"]
        assert current[f"{stage}:{input_hash}"]["run_id"] == restoring["run_id"], stage


_FLAGGED_PIPELINE = """\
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
"""


def test_a_flagged_run_deletes_a_remote_row_at_its_key(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """G6: p/first imports a user module its fingerprint does not cover only while a flag file
    outside the project exists. Clone A runs it without the flag and pushes; clone B restores it
    from the remote, filed as ``__remote__``; then, with the flag, a forced run at the same key
    imports the module, so its result is not reusable, and it deletes the row at its key, the
    ``__remote__`` row too, as it deletes any row there (``worker._build_deferred_writes``'s
    ``run_cache_delete_input_hashes``)."""
    flag = tmp_path / "import-the-helper"
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(
        tmp_path,
        bucket.remote,
        _FLAGGED_PIPELINE.format(flag=str(flag)),
        {"data/raw/in.txt": "hello\n", "helpers/__init__.py": "", "helpers/lib.py": "VALUE = 1\n"},
    )
    key = _run_and_push(made, bucket.remote)["p/first"]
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


# =============================================================================
# Table B: pushing a stage's row (`pivot push --remote-run-cache`, `pivot repro --push`)
# =============================================================================

_ROW_COUNTS = re.compile(
    r"(\d+) created, (\d+) already on the remote, (\d+) repaired, (\d+) replaced, "
    + r"(\d+) unreadable, (\d+) without a row, (\d+) failed$"
)


def rows_line(  # noqa: PLR0913 - one count per outcome
    name: str,
    *,
    created: int = 0,
    already: int = 0,
    repaired: int = 0,
    replaced: int = 0,
    unreadable: int = 0,
    no_row: int = 0,
    failed: int = 0,
) -> str:
    """The line `pivot push --remote-run-cache` prints after its object line."""
    return (
        f"Run-cache rows to '{name}': {created} created, {already} already on the remote, "
        + f"{repaired} repaired, {replaced} replaced, {unreadable} unreadable, "
        + f"{no_row} without a row, {failed} failed"
    )


def pushed_line(  # noqa: PLR0913 - one count per outcome
    name: str,
    *,
    created: int = 0,
    already: int = 0,
    repaired: int = 0,
    replaced: int = 0,
    unreadable: int = 0,
    no_row: int = 0,
    not_committed: int = 0,
    failed: int = 0,
) -> str:
    """The line `pivot repro --push` prints after its summary."""
    return (
        f"Run-cache rows pushed to '{name}': {created} created, {already} already on the remote, "
        + f"{repaired} repaired, {replaced} replaced, {unreadable} unreadable, "
        + f"{no_row} without a row, {not_committed} not committed, {failed} failed"
    )


def _objects_line(transferred: int, skipped: int = 0) -> str:
    """The object line of `pivot push` (v0.11.3's)."""
    return f"Pushed to 'origin': {transferred} transferred, {skipped} skipped, 0 failed"


def _row_keys(run_keys: Mapping[str, str], stages: Iterable[str]) -> list[str]:
    """The bucket key of the row of each of ``stages`` at the run key a run reported for it
    (``run_keys``), sorted."""
    return sorted(_row_on_remote(run_keys, stage) for stage in stages)


def _object_keys(hashes: Iterable[str]) -> list[str]:
    """The bucket key of each object of ``hashes``, sorted."""
    return sorted(keys.hash_to_key(_PREFIX, content_hash) for content_hash in hashes)


def _local_row(clone: pathlib.Path, stage: str) -> bytes:
    """The bytes of the one local run-cache row of ``stage`` that ``clone`` filed, as the state
    database holds them."""
    with state.StateDB(clone / ".pivot", readonly=True) as db:
        (body,) = [
            body for name, body in db.list_run_cache_rows() if name.rpartition(":")[0] == stage
        ]
    return body


def _push(clone: pathlib.Path, made: _Clones, env: dict[str, str], *args: str) -> list[str]:
    """`pivot push` with ``args`` in ``clone``, which must exit 0; its stdout lines."""
    pushed = helpers.run_pivot(clone, made.home, "push", *args, extra_env=env)
    helpers.ok(pushed)
    return pushed.stdout.splitlines()


def _ran_chain(
    bucket: buckets.S3Bucket, tmp_path: pathlib.Path, pipeline: str | None = None
) -> tuple[_Clones, dict[str, str]]:
    """The chain project (or ``pipeline``) on ``bucket``, cloned twice; clone A ran it. Returns
    the clones and the run key each stage of clone A's run reports."""
    made = _clones(tmp_path, bucket.remote, pipeline)
    ran = helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran)
    return made, helpers.run_keys(ran.stdout)


def _another_clone(made: _Clones, name: str) -> pathlib.Path:
    """A third clone of the commit, at ``<tmp>/<name>/project``, holding the commit alone."""
    clone = made.log.parent / name / "project"
    clone.parent.mkdir(parents=True)
    helpers.ok(
        helpers.run_cli(clone.parent, made.home, "git", "clone", "-q", str(made.a), str(clone))
    )
    return clone


def _stamped_pipeline(log: pathlib.Path) -> str:
    """The chain (``_pipeline``) whose p/first writes other bytes on each run: a fresh random
    token ends its output, so two runs at one run key leave two rows that name other objects."""
    plain = _pipeline(log)
    stamped = plain.replace("import os\n", "import os\nimport uuid\n", 1).replace(
        "    return text.upper()\n", "    return text.upper() + uuid.uuid4().hex\n", 1
    )
    assert stamped.count("uuid") == 3, stamped
    return stamped


_FOUR_PIPELINE = """\
from pivot import Pipeline, stage

_LOG = {log!r}


def _log_run(name: str) -> None:
    with open(_LOG, "a") as log:
        log.write(name + "\\n")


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


@stage
def fourth(third: str) -> str:
    _log_run("p/fourth")
    raise RuntimeError("the fourth stage fails")


with Pipeline("p") as pipeline:
    fourth(third(second(first(pipeline.input("in.txt", t=str)))))
"""


def test_repro_push_pushes_each_stage_as_it_finishes(
    tmp_path: pathlib.Path, remote: buckets.Remote
) -> None:
    """B14 (the c-two-clones case): clone A's `pivot repro --push` on a chain of four stages whose
    fourth fails exits 1 for that stage, after pushing the three that finished; clone B's
    `pivot repro --remote-run-cache` then restores those three from the remote with no run, and
    runs the fourth, which has no row there."""
    made = _clones(tmp_path, remote, _FOUR_PIPELINE.format(log=str(tmp_path / "stage-runs.log")))

    pushed = helpers.run_pivot(made.a, made.home, "repro", "--push", extra_env=remote.env)
    restored = helpers.run_pivot(
        made.b, made.home, "repro", "--jsonl", "--remote-run-cache", extra_env=remote.env
    )

    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    assert pushed.stdout.splitlines()[-1] == pushed_line("origin", created=3), pushed.stdout
    assert restored.returncode == 1, restored.stdout + restored.stderr
    outcomes = _outcomes(restored.stdout)
    assert {stage: outcomes[stage] for stage in _CHAIN} == dict.fromkeys(_CHAIN, _REMOTE_HIT)
    assert outcomes["p/fourth"][0] == "failed"
    assert _ran(made.log) == [*_CHAIN, "p/fourth", "p/fourth"], "clone B ran the fourth alone"
    assert _outputs(made.b) == _outputs(made.a)


def test_repro_push_keeps_each_finished_stage_when_the_run_is_killed(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B15 (it stops a process it started): `pivot repro --push` on the chain, p/third held at a
    gate. While p/third runs, the rows of p/first and p/second reach the remote; the run is
    then stopped with SIGTERM, and those two rows stay, the only rows there."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    gate = tmp_path / "gate"
    made = _clones(tmp_path, bucket.remote, _pipeline(tmp_path / "stage-runs.log", gate))
    run = subprocess.Popen(
        [helpers.PIVOT, "repro", "--push", "--jsonl"],
        cwd=made.a,
        env=helpers.cli_env(made.home, **bucket.remote.env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and (
            _ran(made.log) != list(_CHAIN) or len(_bucket_keys(bucket, f"{_PREFIX}ac/")) < 2
        ):
            time.sleep(0.1)
        assert _ran(made.log) == list(_CHAIN), "p/third started before the deadline"
        during = _bucket_keys(bucket, f"{_PREFIX}ac/")
        assert run.poll() is None, "p/third still runs"
        run.send_signal(signal.SIGTERM)
        stdout, _ = run.communicate(timeout=120)
    finally:
        if run.poll() is None:
            run.kill()
            run.communicate()

    rows = _row_keys(helpers.run_keys(stdout), _CHAIN[:2])
    assert during == rows, "the rows of p/first and p/second reached the remote while p/third runs"
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == rows


@pytest.mark.parametrize(
    ("option", "message"),
    [
        pytest.param(
            "--dry-run", "--push cannot be used with --dry-run: a dry run finishes no stage"
        ),
        pytest.param("--explain", "--push cannot be used with --explain: it finishes no stage"),
    ],
    ids=["dry-run", "explain"],
)
def test_repro_push_refuses_modes_that_run_nothing(
    tmp_path: pathlib.Path, moto_services: dict[str, str], option: str, message: str
) -> None:
    """B19: `pivot repro --push` with --dry-run or --explain is refused before any stage, exit
    2, as a usage error with the refusal text; nothing reaches the remote."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)

    refused = helpers.run_pivot(
        made.a, made.home, "repro", "--push", option, extra_env=bucket.remote.env
    )

    assert refused.returncode == 2, refused.stdout + refused.stderr
    assert refused.stderr.splitlines()[-1] == f"Error: {message}", refused.stderr
    assert refused.stdout == ""
    assert _ran(made.log) == []
    assert _bucket_keys(bucket, _PREFIX) == []


@pytest.mark.parametrize("option", ["--dry-run", "--explain"], ids=["dry-run", "explain"])
def test_push_on_repro_is_ignored_with_a_note_where_push_is_refused(
    tmp_path: pathlib.Path, moto_services: dict[str, str], option: str
) -> None:
    """B20: with `remote.push_on_repro: true`, `pivot repro --dry-run` (or --explain) goes on and
    prints what it prints with the key off, and one note on stderr besides; nothing reaches the
    remote."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    plain = helpers.run_pivot(made.a, made.home, "repro", option, extra_env=bucket.remote.env)
    helpers.ok(
        helpers.run_pivot(made.a, made.home, "config", "set", "remote.push_on_repro", "true")
    )

    noted = helpers.run_pivot(made.a, made.home, "repro", option, extra_env=bucket.remote.env)

    helpers.ok(plain)
    helpers.ok(noted)
    assert noted.stdout == plain.stdout
    note = f"remote.push_on_repro does not apply to {option}: it pushes nothing"
    stderr = noted.stderr.splitlines()
    assert stderr.count(note) == 1, noted.stderr
    stderr.remove(note)
    assert stderr == plain.stderr.splitlines()
    assert _ran(made.log) == []
    assert _bucket_keys(bucket, _PREFIX) == []


# A project whose p/plan writes a directory output; p/pick reads one file of it, and p/cut is
# mapped over it (``Pipeline.map``), one instance per file
_MAPPED_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def pick(entry: dict[str, int]) -> dict[str, int]:
    return {"picked": entry["value"]}


@stage
def cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"] * 2}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    pick(planned["a.yaml"])
    cut(pipeline.map(planned))
"""
_MAPPED_FILES = {"data/raw/plan.yaml": "a: 1\nb: 2\n"}
_MAPPED_STAGES = ("p/plan", "p/pick", "p/cut@a", "p/cut@b")


@pytest.mark.parametrize(
    ("pipeline", "files", "stages"),
    [
        pytest.param(None, None, _CHAIN, id="chain"),
        pytest.param(_MAPPED_PIPELINE, _MAPPED_FILES, _MAPPED_STAGES, id="mapped"),
    ],
)
def test_untargeted_push_sends_every_stage_row(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    pipeline: str | None,
    files: dict[str, str] | None,
    stages: tuple[str, ...],
) -> None:
    """B21: `pivot push --remote-run-cache` with no targets sends every cached object, as
    v0.11.3 does, and the row of each stage with a lock and a local row, holding that row's
    bytes: with a mapped stage (``Pipeline.map``), the row of each of its instances, which the
    push expands as `pivot pull` and `pivot repro` do."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, pipeline, files)
    ran = helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran)
    run_keys = helpers.run_keys(ran.stdout)
    cached = _cached(made.a)

    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache")

    assert lines == [_objects_line(len(cached)), rows_line("origin", created=len(stages))]
    assert _bucket_keys(bucket, f"{_PREFIX}files/") == _object_keys(cached)
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(run_keys, stages)
    for stage in stages:
        row = _row_on_remote(run_keys, stage)
        assert _bucket_read(bucket, row) == _local_row(made.a, stage), stage


def test_a_tracked_file_target_pushes_no_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B22: `pivot push --remote-run-cache <tracked file>` sends the file's object, as v0.11.3
    does, and no row: a tracked file has none."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, _ = _ran_chain(bucket, tmp_path)
    (made.a / "notes.txt").write_text("notes\n")
    helpers.ok(helpers.run_pivot(made.a, made.home, "track", "notes.txt"))
    notes_hash, _ = cache.hash_file(made.a / "notes.txt")

    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache", "notes.txt")

    assert lines == [_objects_line(1), rows_line("origin")]
    assert _bucket_keys(bucket, _PREFIX) == _object_keys([notes_hash])


def test_push_dry_run_names_the_rows_it_would_push(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B23: `pivot push --remote-run-cache --dry-run` prints today's object line, then the stages
    whose rows it would push, in target order, or that it would push none (a tracked file); it
    writes nothing on the remote, and nothing in the state: the run-cache rows and the remote
    index stay as they were."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, _ = _ran_chain(bucket, tmp_path)
    cached = _cached(made.a)
    (made.a / "notes.txt").write_text("notes\n")
    helpers.ok(helpers.run_pivot(made.a, made.home, "track", "notes.txt"))
    rows_before = _rows(made.a)
    # Neither the stages' alphabetical order nor the order they run in
    targets = ("p/third", "p/first", "p/second")

    named = _push(made.a, made, bucket.remote.env, "--remote-run-cache", "--dry-run", *targets)
    tracked = _push(made.a, made, bucket.remote.env, "--remote-run-cache", "--dry-run", "notes.txt")

    assert named == [
        f"Would push {len(cached)} file(s) to 'origin'",
        "Would push run-cache rows to 'origin': p/third, p/first, p/second",
    ]
    assert tracked == [
        "Would push 1 file(s) to 'origin'",
        "Would push no run-cache rows to 'origin'",
    ]
    assert _bucket_keys(bucket, _PREFIX) == []
    assert _rows(made.a) == rows_before
    with state.StateDB(made.a / ".pivot", readonly=True) as db:
        assert db.remote_hashes_intersection("origin", _cached(made.a)) == set()


def test_without_the_option_push_writes_no_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B27 (also Table H): without --remote-run-cache and with `remote.run_cache` unset, `pivot
    push --dry-run` and `pivot push` print what v0.11.3 prints, exit 0, send every cached object
    and write no key under ``ac/``."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, _ = _ran_chain(bucket, tmp_path)
    cached = _cached(made.a)

    dry = helpers.run_pivot(made.a, made.home, "push", "--dry-run", extra_env=bucket.remote.env)
    pushed = helpers.run_pivot(made.a, made.home, "push", extra_env=bucket.remote.env)

    assert (dry.returncode, dry.stdout) == (0, f"Would push {len(cached)} file(s) to 'origin'\n")
    assert (pushed.returncode, pushed.stdout) == (0, _objects_line(len(cached)) + "\n")
    assert _bucket_keys(bucket, _PREFIX) == _object_keys(cached)


def test_push_sends_only_the_row_of_the_stage_s_current_lock(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B36: clone A ran p/first on two inputs, so its local run cache holds a row at the older
    run key and one at its lock's; `pivot push --remote-run-cache p/first` sends the second
    alone."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path)
    older = run_keys["p/first"]
    _set_input(made.a, "other input\n")
    again = helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(again)
    current = helpers.run_keys(again.stdout)["p/first"]
    assert {f"p/first:{older[:16]}", f"p/first:{current[:16]}"} <= set(_rows(made.a))

    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache", "p/first")

    assert lines[-1] == rows_line("origin", created=1)
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == [
        keys.run_cache_key(_PREFIX, "p/first", current)
    ]


def test_a_push_with_no_files_still_pushes_rows(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B46 (and P20e): clone A pushed its objects, then lost its local cache; `pivot push
    --remote-run-cache` has no file to push, says so, and still pushes each stage's row, whose
    objects the remote holds. Its dry run before it, with those objects on the remote alone,
    would push each stage's row, exits 0 and writes no row."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path)
    _push(made.a, made, bucket.remote.env)
    shutil.rmtree(made.a / ".pivot" / "cache" / "files")

    dry = _push(made.a, made, bucket.remote.env, "--remote-run-cache", "--dry-run")
    rows_after_dry = _bucket_keys(bucket, f"{_PREFIX}ac/")
    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache")

    assert "No files to push" in dry, dry
    assert [line for line in dry if line.startswith("Would push ")] == [
        "Would push run-cache rows to 'origin': " + ", ".join(_CHAIN)
    ], dry
    assert rows_after_dry == [], "the dry run writes no row"
    assert lines == ["No files to push", rows_line("origin", created=3)]
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(run_keys, _CHAIN)


_SPLIT_PIPELINE = """\
from typing import TypedDict

from pivot import Pipeline, stage


class Split(TypedDict):
    upper: str
    lower: str


@stage
def first(text: str) -> str:
    return text.upper()


@stage
def split(text: str) -> Split:
    return {"upper": text.upper() + "!", "lower": text.lower()}


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    first(text)
    split(text)
"""


@pytest.mark.parametrize(
    ("target", "stage"),
    [
        pytest.param("data/p/first.txt", "p/first", id="path"),
        pytest.param("p/split:upper", "p/split", id="identity"),
    ],
)
def test_push_of_an_output_target_sends_its_stages_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str], target: str, stage: str
) -> None:
    """B47: `pivot push --remote-run-cache <output path or output identity>` sends that output's
    object, as v0.11.3 does, and the row of the stage that produces it, alone."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path, _SPLIT_PIPELINE)

    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache", target)

    assert lines == [_objects_line(1), rows_line("origin", created=1)]
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(run_keys, [stage])


def test_a_push_sends_again_an_object_the_index_lists_but_the_remote_lost(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B3: clone A pushed its objects, so its `remote:` index lists them; the remote then lost
    p/first's output (deleted by hand). `pivot push --remote-run-cache`'s object transfer asks
    the remote itself about every object, whatever the index lists, and sends the lost one
    again; the row push then finds every object there and creates the rows."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path)
    cached = _cached(made.a)
    _push(made.a, made, bucket.remote.env)
    (lost,) = _output_hashes(made.a, "p/first")
    bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, lost))

    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache")

    assert lines == [_objects_line(1, len(cached) - 1), rows_line("origin", created=3)]
    assert _bucket_keys(bucket, f"{_PREFIX}files/") == _object_keys(cached)
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(run_keys, _CHAIN)


def test_a_stage_without_a_lock_pushes_no_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B13: clone A ran p/first alone. `pivot push --remote-run-cache p/second` (no lock) has
    nothing to push, as v0.11.3, and its row line counts no row (C6); an untargeted push sends
    p/first's row alone."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    ran = helpers.run_pivot(
        made.a, made.home, "repro", "--jsonl", "p/first", extra_env=bucket.remote.env
    )
    helpers.ok(ran)

    unlocked = _push(made.a, made, bucket.remote.env, "--remote-run-cache", "p/second")
    untargeted = _push(made.a, made, bucket.remote.env, "--remote-run-cache")

    assert unlocked == ["No files to push", rows_line("origin")]
    assert untargeted[-1] == rows_line("origin", created=1)
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(
        helpers.run_keys(ran.stdout), ["p/first"]
    )


def _yaml_problem(text: str) -> str:
    """The first line of what YAML says of ``text``, which must not parse."""
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as error:
        return str(error).strip().splitlines()[0]
    raise AssertionError(f"{text!r} parses as YAML")


def _helper_deep_params_yaml(depth: int) -> str:
    """YAML ``params:`` block nesting ``x`` ``depth`` lists deep via anchors."""
    lines = ["params:\n  x: &a0 [0]\n"]
    lines.extend(f"  x: &a{i} [*a{i - 1}]\n" for i in range(1, depth))
    return "".join(lines)


def _helper_spoil_unparseable_lock(clone: pathlib.Path, _key: str) -> str:
    lock_path = _stage_lock_path(clone, "p/second")
    lock_path.write_text("outs: [unclosed\n")
    return f"the lock {lock_path} does not parse as YAML: {_yaml_problem('outs: [unclosed')}"


def _helper_spoil_non_json_row(clone: pathlib.Path, key: str) -> str:
    with state.StateDB(clone / ".pivot") as db:
        db.put_raw(f"runcache:p/second:{key}".encode(), b"not json")
    return f"the local run-cache row p/second:{key} cannot be read: " + _json_error(b"not json")


def _helper_spoil_deep_row(clone: pathlib.Path, key: str) -> str:
    payload = b"[" * 15000 + b"0" + b"]" * 15000
    with state.StateDB(clone / ".pivot") as db:
        db.put_raw(f"runcache:p/second:{key}".encode(), payload)
    return (
        f"the local run-cache row p/second:{key} cannot be read: "
        + "run-cache entry is nested too deep to parse"
    )


def _helper_spoil_deep_lock_params(clone: pathlib.Path, _key: str) -> str:
    lock_path = _stage_lock_path(clone, "p/second")
    lock_text = lock_path.read_text()
    assert "params: {}\n" in lock_text
    lock_path.write_text(lock_text.replace("params: {}\n", _helper_deep_params_yaml(10005), 1))
    return f"the lock {lock_path} for stage 'p/second' has parameters nested too deep to hash"


@pytest.mark.parametrize(
    ("spoil", "resent"),
    [
        pytest.param(_helper_spoil_unparseable_lock, False, id="lock"),
        pytest.param(_helper_spoil_non_json_row, True, id="row"),
        pytest.param(_helper_spoil_deep_row, True, id="deep-row"),
        pytest.param(_helper_spoil_deep_lock_params, True, id="deep-lock-params"),
    ],
)
def test_a_push_whose_lock_or_row_cannot_be_read_fails_that_stage(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    spoil: Callable[[pathlib.Path, str], str],
    resent: bool,
) -> None:
    """B48: clone A pushed its objects, then p/second's lock no longer parses, its lock has
    parameters nested too deep to hash, or its local row is not JSON or nested too deep; the
    remote has lost p/second's output. `pivot push --remote-run-cache` of the chain pushes the
    rows of p/first and p/third, fails p/second's push naming the file or the row key and the
    error without generic reports, leaves failed local and remote data intact, and exits 1. With
    the lock unparseable, the push reads it as no lock and names none of p/second's objects, so
    the lost one stays off the remote. Otherwise the lock still names that object: the object
    transfer asks the remote, which lacks it, and sends it again; the row push still fails."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path)
    _push(made.a, made, bucket.remote.env)
    second_run_key = run_keys["p/second"]
    key = run_history.local_run_cache_key(second_run_key)
    row_db_key = f"runcache:p/second:{key}".encode()
    (lost,) = _output_hashes(made.a, "p/second")
    lost_key = keys.hash_to_key(_PREFIX, lost)
    healthy_stages = ("p/first", "p/third")
    healthy_row_keys = {stage: _row_on_remote(run_keys, stage) for stage in healthy_stages}
    healthy_local_rows = {stage: _local_row(made.a, stage) for stage in healthy_stages}
    detail = spoil(made.a, key)
    bucket.client.delete_object(Bucket=bucket.name, Key=lost_key)
    locks_before = {stage: _stage_lock_path(made.a, stage).read_bytes() for stage in _CHAIN}
    cache_dir = made.a / ".pivot" / "cache" / "files"
    local_cache_before = {
        content_hash: cache.get_cache_path(cache_dir, content_hash).read_bytes()
        for content_hash in _cached(made.a)
    }
    with state.StateDB(made.a / ".pivot", readonly=True) as db:
        second_row_before = db.get_raw(row_db_key)
        rows_before = db.list_run_cache_rows()
    assert second_row_before is not None
    remote_files_before = {
        object_key: _bucket_read(bucket, object_key)
        for object_key in _bucket_keys(bucket, f"{_PREFIX}files/")
    }
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == []

    pushed = helpers.run_pivot(
        made.a, made.home, "push", "--remote-run-cache", *_CHAIN, extra_env=bucket.remote.env
    )

    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    deep_input_support.assert_no_generic_report(pushed.stdout + pushed.stderr)
    assert pushed.stdout.splitlines()[-1] == rows_line("origin", created=2, failed=1)
    assert _lines_starting(pushed.stderr, "  Error: ") == [f"  Error: p/second: {detail}"], (
        pushed.stderr
    )
    assert pushed.stderr.splitlines()[-1] == f"  Error: p/second: {detail}", pushed.stderr
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == sorted(healthy_row_keys.values())
    assert keys.run_cache_key(_PREFIX, "p/second", second_run_key) not in _bucket_keys(
        bucket, f"{_PREFIX}ac/"
    )
    for stage in healthy_stages:
        assert _bucket_read(bucket, healthy_row_keys[stage]) == healthy_local_rows[stage], stage
    expected_remote_files = (
        {**remote_files_before, lost_key: local_cache_before[lost]}
        if resent
        else remote_files_before
    )
    assert {
        object_key: _bucket_read(bucket, object_key)
        for object_key in _bucket_keys(bucket, f"{_PREFIX}files/")
    } == expected_remote_files
    assert {stage: _stage_lock_path(made.a, stage).read_bytes() for stage in _CHAIN} == locks_before
    assert {
        content_hash: cache.get_cache_path(cache_dir, content_hash).read_bytes()
        for content_hash in _cached(made.a)
    } == local_cache_before
    with state.StateDB(made.a / ".pivot", readonly=True) as db:
        assert db.get_raw(row_db_key) == second_row_before
        assert db.list_run_cache_rows() == rows_before


# A chain of six stages, p/one -> ... -> p/six, over the input in.txt
_SIX_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def one(text: str) -> str:
    return text.upper()


@stage
def two(one: str) -> str:
    return one + "2"


@stage
def three(two: str) -> str:
    return two + "3"


@stage
def four(three: str) -> str:
    return three + "4"


@stage
def five(four: str) -> str:
    return four + "5"


@stage
def six(five: str) -> str:
    return five + "6"


with Pipeline("p") as pipeline:
    six(five(four(three(two(one(pipeline.input("in.txt", t=str)))))))
"""
_SIX_STAGES = ("p/one", "p/two", "p/three", "p/four", "p/five", "p/six")


def test_a_push_names_each_stage_whose_row_push_fails(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B48, past five: clone A ran a chain of six stages, and the local row of each is not JSON.
    `pivot push --remote-run-cache` of the six fails each one's row push and names every one on
    stderr, a line per stage in target order, none left out, and exits 1."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path, _SIX_PIPELINE)
    local_keys = {stage: run_keys[stage][:16] for stage in _SIX_STAGES}
    with state.StateDB(made.a / ".pivot") as db:
        for stage, key in local_keys.items():
            db.put_raw(f"runcache:{stage}:{key}".encode(), b"not json")

    pushed = helpers.run_pivot(
        made.a, made.home, "push", "--remote-run-cache", *_SIX_STAGES, extra_env=bucket.remote.env
    )

    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    assert pushed.stdout.splitlines()[-1] == rows_line("origin", failed=6)
    assert _lines_starting(pushed.stderr, "  ") == [
        f"  Error: {stage}: the local run-cache row {stage}:{key} cannot be read: "
        + _json_error(b"not json")
        for stage, key in local_keys.items()
    ], pushed.stderr
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == []


def _newer_pivot_lock(made: _Clones, _run_keys: Mapping[str, str]) -> str:
    """Make p/second's lock in clone A one a newer pivot wrote (its ``schema_version`` above
    this pivot's); returns why a push of p/second's row fails."""
    path = _stage_lock_path(made.a, "p/second")
    document = yaml.safe_load(path.read_text())
    document["schema_version"] = lock.SCHEMA_VERSION + 1
    path.write_text(yaml.safe_dump(document))
    return f"the lock {path} was written by a newer pivot"


def _unreadable_local_row(made: _Clones, run_keys: Mapping[str, str]) -> str:
    """Make p/second's local run-cache row in clone A, at the key its run reported
    (``run_keys``), not JSON; returns why a push of p/second's row fails."""
    key = run_keys["p/second"][:16]
    with state.StateDB(made.a / ".pivot") as db:
        db.put_raw(f"runcache:p/second:{key}".encode(), b"not json")
    return f"the local run-cache row p/second:{key} cannot be read: " + _json_error(b"not json")


@pytest.mark.parametrize(
    "spoil",
    [
        pytest.param(_newer_pivot_lock, id="newer-pivot-lock"),
        pytest.param(_unreadable_local_row, id="unreadable-row"),
    ],
)
def test_push_dry_run_names_each_stage_whose_row_push_would_fail(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    spoil: Callable[[_Clones, Mapping[str, str]], str],
) -> None:
    """P19: clone A ran the chain; then a newer pivot wrote p/second's lock, or p/second's local
    row at its run's key is not JSON. `pivot push --remote-run-cache --dry-run` of the chain
    names p/second on stderr with the detail the push of the chain that follows it gives, still
    names p/first and p/third as the stages whose rows it would push, writes nothing on the
    remote, and exits 1, as that push does."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path)
    error = f"  Error: p/second: {spoil(made, run_keys)}"
    would_push = "Would push run-cache rows to 'origin': p/first, p/third"

    dry = helpers.run_pivot(
        made.a,
        made.home,
        "push",
        "--remote-run-cache",
        "--dry-run",
        *_CHAIN,
        extra_env=bucket.remote.env,
    )
    after_dry = _bucket_keys(bucket, _PREFIX)
    pushed = helpers.run_pivot(
        made.a, made.home, "push", "--remote-run-cache", *_CHAIN, extra_env=bucket.remote.env
    )

    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    assert _lines_starting(pushed.stdout, "Run-cache rows to ") == [
        rows_line("origin", created=2, failed=1)
    ], pushed.stdout
    assert _lines_starting(pushed.stderr, "  Error: ") == [error], pushed.stderr
    assert after_dry == [], "the dry run writes nothing on the remote"
    assert _lines_starting(dry.stdout, "Would push run-cache rows to ") == [would_push], dry.stdout
    assert dry.returncode == 1, dry.stdout + dry.stderr
    assert _lines_starting(dry.stderr, "  Error: ") == [error], dry.stderr


@pytest.mark.parametrize(
    ("targets", "remove_rows", "pushed_stages"),
    [
        pytest.param((), (), ("p/first",), id="P20a-untargeted-row-present"),
        pytest.param((), ("p/split",), ("p/first",), id="P20b-untargeted-row-absent"),
        pytest.param(("p/split:lower",), (), (), id="P20c-output-row-present"),
        pytest.param(("p/split:lower",), ("p/split",), (), id="P20d-output-row-absent"),
    ],
)
def test_push_dry_run_refuses_a_stage_object_missing_locally_and_remotely(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    targets: tuple[str, ...],
    remove_rows: tuple[str, ...],
    pushed_stages: tuple[str, ...],
) -> None:
    """P20a-d: an untargeted push or a push of p/split:lower fails on its missing upper object,
    with or without a local row; its dry run fails with the same cause and writes nothing."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made, run_keys = _ran_chain(bucket, tmp_path, _SPLIT_PIPELINE)
    lost = _lock_data(made.a, "p/split")["output_hashes"][
        types.ArtifactIdentity("p/split", "upper")
    ]["hash"]
    cache.get_cache_path(made.a / ".pivot" / "cache" / "files", lost).unlink()
    with state.StateDB(made.a / ".pivot") as db:
        assert db.lookup_run_cache("p/split", run_keys["p/split"][:16]) is not None
        for stage in remove_rows:
            key = run_keys[stage][:16]
            db.delete_raw_many([f"runcache:{stage}:{key}".encode()])
            assert db.lookup_run_cache(stage, key) is None
    error = f"  Error: p/split: object {lost} is in neither the local cache nor the remote"

    dry = helpers.run_pivot(
        made.a,
        made.home,
        "push",
        "--remote-run-cache",
        "--dry-run",
        *targets,
        extra_env=bucket.remote.env,
    )
    after_dry = _bucket_keys(bucket, _PREFIX)
    pushed = helpers.run_pivot(
        made.a, made.home, "push", "--remote-run-cache", *targets, extra_env=bucket.remote.env
    )

    assert dry.returncode == 1, dry.stdout + dry.stderr
    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    assert after_dry == [], "the dry run writes nothing on the remote"
    assert _lines_starting(dry.stderr, "  Error: ") == [error], dry.stderr
    assert _lines_starting(pushed.stderr, "  Error: ") == [error], pushed.stderr
    assert _lines_starting(pushed.stdout, "Run-cache rows to ") == [
        rows_line("origin", created=len(pushed_stages), failed=1)
    ], pushed.stdout
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == _row_keys(run_keys, pushed_stages)
    assert keys.hash_to_key(_PREFIX, lost) not in _bucket_keys(bucket, f"{_PREFIX}files/")


def test_a_lost_object_is_resent_and_the_next_clone_restores(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B28, end to end: clone A pushed its objects and rows; the remote then lost p/first's
    output. Clone A's next `pivot push --remote-run-cache` asks the remote about every object in
    its object transfer, whatever the index lists, and sends the lost one again from its cache.
    Its row push asks the remote again for its rows' objects, right before it would write a row:
    it finds them all there, so every row is already there and kept byte for byte. Clone B then
    restores the whole chain from the remote."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _run_and_push(made, bucket.remote)
    cached = _cached(made.a)
    (lost,) = _output_hashes(made.a, "p/first")
    bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, lost))
    rows_before = {key: _bucket_read(bucket, key) for key in _row_keys(run_keys, _CHAIN)}

    lines = _push(made.a, made, bucket.remote.env, "--remote-run-cache")
    restored = _repro(made.b, made, bucket.remote, "--remote-run-cache")

    assert lines == [_objects_line(1, len(cached) - 1), rows_line("origin", already=3)]
    assert {key: _bucket_read(bucket, key) for key in rows_before} == rows_before
    assert _outcomes(restored.stdout) == dict.fromkeys(_CHAIN, _REMOTE_HIT), restored.stderr
    assert _outputs(made.b) == _outputs(made.a)


def test_a_row_naming_lost_bytes_is_replaced_and_the_next_clone_restores(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """B29, end to end: p/first writes other bytes on each run. Clone A ran and pushed; the
    remote then lost clone A's p/first output. Clone B runs at the same run key, makes other
    bytes, and its `pivot push --remote-run-cache` replaces the row naming the lost object with
    its own (the downstream stages, keyed on its output, are created). A third clone then
    restores the whole chain from the remote, with clone B's bytes."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _stamped_pipeline(tmp_path / "stage-runs.log"))
    a_keys = _run_and_push(made, bucket.remote)
    (lost,) = _output_hashes(made.a, "p/first")
    bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, lost))
    ran_b = helpers.run_pivot(made.b, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran_b)
    b_keys = helpers.run_keys(ran_b.stdout)
    assert b_keys["p/first"] == a_keys["p/first"]
    assert _output_hashes(made.b, "p/first") != {lost}

    lines = _push(made.b, made, bucket.remote.env, "--remote-run-cache")
    third = _another_clone(made, "c")
    restored = _repro(third, made, bucket.remote, "--remote-run-cache")

    assert lines[-1] == rows_line("origin", created=2, replaced=1)
    row = _row_on_remote(b_keys, "p/first")
    assert _bucket_read(bucket, row) == _local_row(made.b, "p/first")
    assert _outcomes(restored.stdout) == dict.fromkeys(_CHAIN, _REMOTE_HIT), restored.stderr
    assert _outputs(third) == _outputs(made.b)


def _gcs_rows(bucket_name: str) -> dict[str, bytes]:
    """Every object under ``cache/ac/`` of fake-gcs-server bucket ``bucket_name``, by name
    (``STORAGE_EMULATOR_HOST`` names the server)."""

    async def read() -> dict[str, bytes]:
        async with aiohttp.ClientSession() as session:
            client = gcloud_storage.Storage(session=session)
            listed = await client.list_objects(bucket_name, params={"prefix": f"{_PREFIX}ac/"})
            names = sorted(str(item["name"]) for item in listed.get("items", []))
            return {name: await client.download(bucket_name, name) for name in names}

    return asyncio.run(read())


def test_two_pushes_of_one_key_at_once_keep_one_row(
    tmp_path: pathlib.Path, fake_gcs_server: str, gcs_bucket: str
) -> None:
    """B9, the command half (fake-gcs-server only, which checks a create's precondition under its
    lock): clones A and B ran the chain, at the same run keys, and two `pivot push
    --remote-run-cache`, started together, push their rows at once. Both exit 0; for each stage
    one creates the row and the other finds it there; the remote holds one row per stage,
    with one clone's bytes."""
    remote = buckets.Remote(f"gs://{gcs_bucket}/cache", {"STORAGE_EMULATOR_HOST": fake_gcs_server})
    made = _clones(tmp_path, remote)
    run_keys = list[dict[str, str]]()
    for clone in (made.a, made.b):
        ran = helpers.run_pivot(clone, made.home, "repro", "--jsonl", extra_env=remote.env)
        helpers.ok(ran)
        run_keys.append(helpers.run_keys(ran.stdout))
    assert run_keys[0] == run_keys[1], "the clones ran at the same run keys"
    pushes = list[subprocess.Popen[str]]()
    try:
        for clone in (made.a, made.b):
            pushes.append(
                subprocess.Popen(
                    [helpers.PIVOT, "push", "--remote-run-cache"],
                    cwd=clone,
                    env=helpers.cli_env(made.home, **remote.env),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        outputs = [push.communicate(timeout=300) for push in pushes]
    finally:
        for push in pushes:
            if push.poll() is None:
                push.kill()
                push.communicate()

    assert [push.returncode for push in pushes] == [0, 0], outputs
    counts = list[tuple[int, ...]]()
    for stdout, _ in outputs:
        matched = _ROW_COUNTS.search(stdout.splitlines()[-1])
        assert matched is not None, stdout
        counts.append(tuple(int(count) for count in matched.groups()))
    assert [sum(column) for column in zip(*counts, strict=True)] == [3, 3, 0, 0, 0, 0, 0]
    stored = _gcs_rows(gcs_bucket)
    assert sorted(stored) == _row_keys(run_keys[0], _CHAIN)
    for stage in _CHAIN:
        row = _row_on_remote(run_keys[0], stage)
        assert stored[row] in (_local_row(made.a, stage), _local_row(made.b, stage)), stage


# =============================================================================
# Table C: `pivot status --remote-run-cache` agrees with the run it predicts
# =============================================================================

# What a stage's status row predicts the run does with it, and what the run then did: restore it
# from its matching lock, from a local run-cache row, from a remote run-cache row, or run it
_LOCK = "lock"
_LOCAL_ROW = "local row"
_REMOTE_ROW = "remote row"
_RUNS = "runs"


def _predicted(row: dict[str, object]) -> object:
    """What the status row ``row`` (`pivot status --remote-run-cache --json`) predicts: design
    item 10's shapes, ``stale`` (with no ``source``) for a stage that runs; the row itself when it
    is none of them."""
    match (row["status"], row.get("source"), row["reason"]):
        case ("cached", "remote", "remote run cache"):
            return _REMOTE_ROW
        case ("cached", "local", "local run cache"):
            return _LOCAL_ROW
        case ("cached", "local", _):
            return _LOCK
        case ("stale", None, _):
            return _RUNS
        case _:
            return row


def _observed(outcome: tuple[object, object]) -> object:
    """What `pivot repro --remote-run-cache --jsonl` did with a stage, by its status and reason;
    the outcome itself when it is none of them."""
    match outcome:
        case ("cached", "remote run cache"):
            return _REMOTE_ROW
        case ("cached", "local run cache"):
            return _LOCAL_ROW
        case ("cached", "unchanged" | "restore outputs from cache"):
            return _LOCK
        case ("ran", _):
            return _RUNS
        case _:
            return outcome


def _pushed(made: _Clones, bucket: buckets.S3Bucket) -> dict[str, str]:
    """Clone A runs the chain with `pivot repro --push`: each stage's objects, then its row, go to
    the remote as the stage finishes. Returns the run key each stage's run reports."""
    ran = helpers.run_pivot(
        made.a, made.home, "repro", "--push", "--jsonl", extra_env=bucket.remote.env
    )
    helpers.ok(ran)
    return helpers.run_keys(ran.stdout)


def _stage_lock_path(clone: pathlib.Path, stage: str) -> pathlib.Path:
    return lock.StageLock(stage, lock.get_stages_dir(clone / ".pivot")).path


def _lose_locks(clone: pathlib.Path) -> None:
    for stage in _CHAIN:
        _stage_lock_path(clone, stage).unlink()


def _lose_outputs_and_cache(clone: pathlib.Path) -> None:
    """Remove each output of the chain from the workspace of ``clone``, and every cache object."""
    for stage in _CHAIN:
        (clone / "data" / f"{stage}.txt").unlink()
    shutil.rmtree(clone / ".pivot" / "cache" / "files")


def _walk_lock(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C1: clone A, whose locks match."""
    _pushed(made, bucket)
    return made.a


def _walk_local_row(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C2, stale lock: clone A ran on in.txt ``hello``, then on another input, and is given
    ``hello`` again: each lock is stale, and the local rows of the first run match."""
    _pushed(made, bucket)
    _set_input(made.a, "other input\n")
    helpers.ok(helpers.run_pivot(made.a, made.home, "repro", extra_env=bucket.remote.env))
    _set_input(made.a, "hello\n")
    return made.a


def _walk_local_row_no_lock(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C2, no lock: clone A lost its locks; its local rows and cache stay."""
    _pushed(made, bucket)
    _lose_locks(made.a)
    return made.a


def _walk_local_row_objects_gone(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C3: clone A lost its locks, its outputs and its cache; its local rows stay, and the remote
    holds every row and object."""
    _pushed(made, bucket)
    _lose_locks(made.a)
    _lose_outputs_and_cache(made.a)
    return made.a


def _walk_remote_rows(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C4 and C10: clone B, with no lock, cache or state, and every row on the remote."""
    _pushed(made, bucket)
    return made.b


def _walk_no_row(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C5: clone A ran the chain and pushed nothing; clone B has no row anywhere."""
    helpers.ok(helpers.run_pivot(made.a, made.home, "repro", extra_env=bucket.remote.env))
    return made.b


def _walk_bad_row(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C6: clone B, and the remote's row of p/third is not JSON."""
    row = _row_on_remote(_pushed(made, bucket), "p/third")
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=b"not json")
    return made.b


def _walk_below_a_stale_stage(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C9: clone B's input differs, so p/first has no row at its key; its workspace holds the
    output clone A's p/first wrote, which a run replaces."""
    _pushed(made, bucket)
    _set_input(made.b, "bye\n")
    (made.b / "data" / "p").mkdir(parents=True)
    (made.b / "data" / "p" / "first.txt").write_bytes(_outputs(made.a)["p/first"])
    return made.b


def _walk_changed_middle(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C11: clone B, whose p/second's code changed."""
    _pushed(made, bucket)
    pipeline = made.b / "pipeline.py"
    changed = pipeline.read_text().replace('return first + "!"', 'return first + "?"')
    assert changed != pipeline.read_text()
    pipeline.write_text(changed)
    return made.b


def _walk_outputs_gone(made: _Clones, bucket: buckets.S3Bucket) -> pathlib.Path:
    """C22: clone A's locks match, and its outputs and cache are gone; the remote holds every
    row and object."""
    _pushed(made, bucket)
    _lose_outputs_and_cache(made.a)
    return made.a


@pytest.mark.parametrize(
    ("arrange", "expected"),
    [
        pytest.param(_walk_lock, dict.fromkeys(_CHAIN, _LOCK), id="C1-lock"),
        pytest.param(_walk_local_row, dict.fromkeys(_CHAIN, _LOCAL_ROW), id="C2-stale-lock"),
        pytest.param(_walk_local_row_no_lock, dict.fromkeys(_CHAIN, _LOCAL_ROW), id="C2-no-lock"),
        pytest.param(_walk_local_row_objects_gone, dict.fromkeys(_CHAIN, _RUNS), id="C3"),
        pytest.param(_walk_remote_rows, dict.fromkeys(_CHAIN, _REMOTE_ROW), id="C4-C10"),
        pytest.param(_walk_no_row, dict.fromkeys(_CHAIN, _RUNS), id="C5"),
        pytest.param(
            _walk_bad_row,
            {"p/first": _REMOTE_ROW, "p/second": _REMOTE_ROW, "p/third": _RUNS},
            id="C6",
        ),
        pytest.param(_walk_below_a_stale_stage, dict.fromkeys(_CHAIN, _RUNS), id="C9"),
        pytest.param(
            _walk_changed_middle,
            {"p/first": _REMOTE_ROW, "p/second": _RUNS, "p/third": _RUNS},
            id="C11",
        ),
        pytest.param(_walk_outputs_gone, dict.fromkeys(_CHAIN, _RUNS), id="C22"),
    ],
)
def test_status_and_repro_agree_on_every_walk_row(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    arrange: Callable[[_Clones, buckets.S3Bucket], pathlib.Path],
    expected: dict[str, str],
) -> None:
    """Table C's preamble: in each row's project, `pivot status --remote-run-cache --json`, then
    `pivot repro --remote-run-cache --jsonl`. A stage the status calls ``cached`` with ``source:
    remote`` is one the run restores as ``remote run cache``; ``cached`` with
    ``source: local`` and reason ``local run cache``, one it restores from a local row;
    ``cached`` with ``source: local`` and another reason, one its lock skips; and a
    ``stale`` stage, one that runs. Each row's project gives the stated outcome for each stage,
    and status and run agree on each."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    clone = arrange(made, bucket)

    predicted = helpers.run_pivot(
        clone, made.home, "status", "--remote-run-cache", "--json", extra_env=bucket.remote.env
    )
    helpers.ok(predicted)
    ran = _repro(clone, made, bucket.remote, "--remote-run-cache")

    stages: list[dict[str, object]] = json.loads(predicted.stdout)["stages"]
    assert {str(row["name"]): _predicted(row) for row in stages} == expected, predicted.stdout
    observed = {stage: _observed(outcome) for stage, outcome in _outcomes(ran.stdout).items()}
    assert observed == expected, ran.stdout


def test_reporting_predicts_a_remote_hit_for_corrupt_file_bytes_then_repro_names_the_miss(
    tmp_path: pathlib.Path, moto_services: dict[str, str], mocker: MockerFixture
) -> None:
    """Reporting checks existence, but repro checks bytes and runs after a named corrupt miss."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _run_and_push(made, bucket.remote)
    (corrupt,) = _object_corrupt(made, bucket, run_keys)
    requests = mocker.spy(moto.s3.responses.S3Response, "_key_response_get")
    predicted = helpers.run_pivot(
        made.b, made.home, "status", "--remote-run-cache", "--json", extra_env=bucket.remote.env
    )
    helpers.ok(predicted)
    stages = json.loads(predicted.stdout)["stages"]
    assert {row["name"]: _predicted(row) for row in stages} == dict.fromkeys(_CHAIN, _REMOTE_ROW)

    explained = helpers.run_pivot(
        made.b,
        made.home,
        "status",
        "--explain",
        "--remote-run-cache",
        "--json",
        extra_env=bucket.remote.env,
    )
    helpers.ok(explained)
    assert {
        row["name"]: (row["will_run"], row["source"], row["reason"])
        for row in json.loads(explained.stdout)["stages"]
    } == dict.fromkeys(_CHAIN, (False, "remote", "remote run cache"))
    dry_run = helpers.run_pivot(
        made.b,
        made.home,
        "repro",
        "--dry-run",
        "--remote-run-cache",
        "--json",
        extra_env=bucket.remote.env,
    )
    helpers.ok(dry_run)
    assert json.loads(dry_run.stdout)["stages"] == {
        stage: {
            "would_run": False,
            "reason": "remote run cache",
            "outcome": "run_cache",
            "run_key": run_keys[stage],
            "source": "remote",
        }
        for stage in _CHAIN
    }
    assert requests.call_count > 0, "the HTTP recorder must see the run-cache row reads"
    assert [
        call.args[2]
        for call in requests.call_args_list
        if call.args[2].startswith(f"{_PREFIX}files/")
    ] == [], "reporting must not download file bytes, even into temporary storage"
    assert _cache_objects(made.b) == set()
    assert _outputs(made.b) == {}
    assert _ran(made.log) == list(_CHAIN)

    restored = _repro(made.b, made, bucket.remote, "--remote-run-cache")

    assert keys.hash_to_key(_PREFIX, corrupt) in [
        call.args[2] for call in requests.call_args_list
    ], "repro must download the corrupt object before rejecting it"
    assert {stage: _observed(result) for stage, result in _outcomes(restored.stdout).items()} == {
        "p/first": _RUNS,
        "p/second": _REMOTE_ROW,
        "p/third": _REMOTE_ROW,
    }
    (warning,) = _lines_starting(restored.stderr, "Stage 'p/first': remote run cache miss at ")
    assert _row_on_remote(run_keys, "p/first") in warning
    assert f"Hash mismatch: expected {corrupt}" in warning
    assert warning.endswith(". The stage runs.")
    assert _ran(made.log) == [*_CHAIN, "p/first"]
    assert _outputs(made.b) == _outputs(made.a), "corrupt remote bytes must never be restored"


def test_status_and_repro_agree_when_an_older_listing_of_a_remote_producer_is_on_disk(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Table C's preamble for C23, on the mapped project, as the chain of the test above writes
    no directory: clone A ran it with `pivot repro --push`; clone B ran it on other values, which
    leaves the listing file of p/plan's older lock on disk, and then took clone A's values.
    `pivot status --remote-run-cache --json`, then `pivot repro --remote-run-cache --jsonl` in
    clone B: the status calls p/plan, p/pick and each instance of p/cut remote hits, and the run
    restores each from its remote row, p/pick included; none runs."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _MAPPED_PIPELINE, _MAPPED_FILES)
    _pushed(made, bucket)
    values = made.b / "data" / "raw" / "plan.yaml"
    values.write_text("a: 7\nb: 8\n")
    helpers.ok(helpers.run_pivot(made.b, made.home, "repro", extra_env=bucket.remote.env))
    values.write_text(_MAPPED_FILES["data/raw/plan.yaml"])

    predicted = helpers.run_pivot(
        made.b, made.home, "status", "--remote-run-cache", "--json", extra_env=bucket.remote.env
    )
    helpers.ok(predicted)
    ran = _repro(made.b, made, bucket.remote, "--remote-run-cache")

    expected = dict.fromkeys(_MAPPED_STAGES, _REMOTE_ROW)
    stages: list[dict[str, object]] = json.loads(predicted.stdout)["stages"]
    assert {str(row["name"]): _predicted(row) for row in stages} == expected, predicted.stdout
    observed = {stage: _observed(outcome) for stage, outcome in _outcomes(ran.stdout).items()}
    assert observed == expected, ran.stdout


# What the warning says that a read passed over a committed listing file, which does not hash to
# its lock's record, for the cache's copy (``listing._warn_stale``), before it prescribes a rewrite
_STALE_LISTING = "using the cache's copy of that listing"


def _stale_listing_warnings(stderr: str) -> list[str]:
    """Each line of ``stderr`` that warns of a committed listing file passed over."""
    return [line for line in stderr.splitlines() if _STALE_LISTING in line]


def test_reporting_warns_of_no_listing_file_a_local_row_restore_of_its_producer_replaces(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """C24, a producer a local row restores: clone A ran the mapped project, then p/plan alone on
    other values, which left p/plan's lock and listing file of that run, and then took the first
    values again. p/plan's lock is stale and its local row of the first run restores it, that
    run's listing in the cache; p/pick and each instance of p/cut key on their files of p/plan's
    directory as that restore writes it, so their locks match. `pivot status --remote-run-cache
    --json`, `status --explain` and `repro --dry-run` with it predict as much, and none warns
    that p/plan's listing file on disk hashes to another record than the restored lock's: the
    restore replaces that file, and none of them reads it. `pivot repro --remote-run-cache` then
    does what they predicted, with no such warning either."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _MAPPED_PIPELINE, _MAPPED_FILES)
    values = made.a / "data" / "raw" / "plan.yaml"
    helpers.ok(helpers.run_pivot(made.a, made.home, "repro", extra_env=bucket.remote.env))
    values.write_text("a: 7\nb: 8\n")
    helpers.ok(helpers.run_pivot(made.a, made.home, "repro", "p/plan", extra_env=bucket.remote.env))
    values.write_text(_MAPPED_FILES["data/raw/plan.yaml"])

    reports = [
        helpers.run_pivot(
            made.a, made.home, *command, "--remote-run-cache", "--json", extra_env=bucket.remote.env
        )
        for command in (("status",), ("status", "--explain"), ("repro", "--dry-run"))
    ]
    ran = _repro(made.a, made, bucket.remote, "--remote-run-cache")

    for report in reports:
        helpers.ok(report)
        assert _stale_listing_warnings(report.stderr) == [], report.stderr
    assert _stale_listing_warnings(ran.stderr) == [], ran.stderr
    expected = {"p/plan": _LOCAL_ROW, "p/pick": _LOCK, "p/cut@a": _LOCK, "p/cut@b": _LOCK}
    status, explained, dry_run = (json.loads(report.stdout)["stages"] for report in reports)
    assert {str(row["name"]): _predicted(row) for row in status} == expected, reports[0].stdout
    assert {str(row["name"]): _predicted(row) for row in explained} == expected, reports[1].stdout
    run_keys = helpers.run_keys(ran.stdout)
    assert dry_run == {
        "p/plan": {
            "would_run": False,
            "reason": "local run cache",
            "outcome": "run_cache",
            "run_key": run_keys["p/plan"],
            "source": "local",
        },
        **{
            name: {**helpers.unchanged_row(run_keys[name]), "source": "local"}
            for name in ("p/pick", "p/cut@a", "p/cut@b")
        },
    }, reports[2].stdout
    observed = {stage: _observed(outcome) for stage, outcome in _outcomes(ran.stdout).items()}
    assert observed == expected, ran.stdout


# =============================================================================
# Table D: `pivot pull --remote-run-cache <stage>`
# =============================================================================

# The object line of a pull that fetched nothing (v0.11.3's)
_FETCHED_NOTHING = "Fetched from 'origin': 0 transferred, 0 skipped, 0 failed"


def _row_counts(fetched: int, without: int, failed: int) -> str:
    """The line `pivot pull --remote-run-cache` prints after its object line: how many stages it
    fetched the row of, how many have no row it can fetch, and how many have a row it found whose
    fetch failed."""
    return (
        f"Run-cache rows from 'origin': {fetched} fetched, {without} without a row, "
        + f"{failed} failed"
    )


def _fetched_note(stage: str) -> str:
    """The line that names a stage whose row a pull fetched."""
    return f"  {stage}: row fetched; pivot repro restores it with no run"


def _pull(
    clone: pathlib.Path, made: _Clones, bucket: buckets.S3Bucket, *args: str
) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(clone, made.home, "pull", *args, extra_env=bucket.remote.env)


def _cache_objects(clone: pathlib.Path) -> set[str]:
    """``_cached``, or nothing for a clone with no cache."""
    return _cached(clone) if (clone / ".pivot" / "cache" / "files").exists() else set()


def _filed_rows(clone: pathlib.Path) -> dict[str, dict[str, object]]:
    """``_rows``, or none for a clone with no state database."""
    return _rows(clone) if (clone / ".pivot" / "state.lmdb").exists() else {}


def _row_on_remote(run_keys: Mapping[str, str], stage: str) -> str:
    """The bucket key of the row of ``stage`` at the run key a run reported for it
    (``run_keys``)."""
    return keys.run_cache_key(_PREFIX, stage, run_keys[stage])


def _filed_as_remote(
    bucket: buckets.S3Bucket, run_keys: Mapping[str, str], stages: Iterable[str]
) -> dict[str, dict[str, object]]:
    """Each of ``stages`` as a clone files its row from the remote, by a restore or a pull: the
    bytes clone A pushed at the 64-hex key its run reported (``run_keys``), at that key's first
    16 characters, the local key, with the run id ``__remote__``."""
    filed = dict[str, dict[str, object]]()
    for stage in stages:
        pushed = json.loads(_bucket_read(bucket, _row_on_remote(run_keys, stage)))
        filed[f"{stage}:{run_keys[stage][:16]}"] = {**pushed, "run_id": "__remote__"}
    return filed


def test_pull_of_a_stage_with_a_lock_is_as_today(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D1: clone B holds clone A's locks, as a commit of them gives, and every row on the remote
    is not JSON. `pivot pull --remote-run-cache p/first` prints, exits and restores what `pivot
    pull p/first` does in a third clone with the same locks: it reads, names and files no row."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)
    for stage in _CHAIN:
        row = _row_on_remote(run_keys, stage)
        bucket.client.put_object(Bucket=bucket.name, Key=row, Body=b"not json")
    third = _another_clone(made, "c")
    for clone in (made.b, third):
        for stage in _CHAIN:
            locked = _stage_lock_path(clone, stage)
            locked.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_stage_lock_path(made.a, stage), locked)

    with_option = _pull(made.b, made, bucket, "--remote-run-cache", "p/first")
    without = _pull(third, made, bucket, "p/first")

    helpers.ok(without)
    assert (with_option.returncode, with_option.stdout) == (without.returncode, without.stdout)
    assert with_option.stderr.replace(str(made.b), "<clone>") == without.stderr.replace(
        str(third), "<clone>"
    )
    assert _outputs(made.b) == _outputs(third) == {"p/first": _outputs(made.a)["p/first"]}
    assert _filed_rows(made.b) == {}


def test_pull_of_a_stage_with_no_lock_fetches_its_row_and_objects(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D2 (and G7): clone B has no lock. `pivot pull --remote-run-cache p/first` fetches the row
    of p/first at its current key and the object it names, files the row at the 16-hex key with
    the run id ``__remote__``, writes no lock and checks out nothing, and says so; `pivot repro
    p/first` without the option then restores p/first from that row with no run."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)

    pulled = _pull(made.b, made, bucket, "--remote-run-cache", "p/first")

    helpers.ok(pulled)
    assert pulled.stdout.splitlines() == [
        _FETCHED_NOTHING,
        _row_counts(1, 0, 0),
        _fetched_note("p/first"),
    ]
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, ["p/first"])
    assert _cache_objects(made.b) == _output_hashes(made.a, "p/first")
    assert not _stage_lock_path(made.b, "p/first").exists(), "no lock is written"
    assert _outputs(made.b) == {}, "nothing is checked out"

    restored = _repro(made.b, made, bucket.remote, "p/first")

    assert _outcomes(restored.stdout) == {"p/first": ("cached", "local run cache")}
    assert _ran(made.log) == list(_CHAIN), "no stage function ran in clone B"
    assert _outputs(made.b) == {"p/first": _outputs(made.a)["p/first"]}


def test_pull_of_a_downstream_stage_fetches_only_its_own_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D3: clone B has no lock for any stage. `pivot pull --remote-run-cache p/third` takes
    p/third's key through the walk, from the rows of p/first and p/second, and fetches and files
    p/third's row and object alone."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)

    pulled = _pull(made.b, made, bucket, "--remote-run-cache", "p/third")

    helpers.ok(pulled)
    assert pulled.stdout.splitlines() == [
        _FETCHED_NOTHING,
        _row_counts(1, 0, 0),
        _fetched_note("p/third"),
    ]
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, ["p/third"])
    assert _cache_objects(made.b) == _output_hashes(made.a, "p/third")


@pytest.mark.parametrize(
    ("push", "target", "line"),
    [
        pytest.param(False, "p/first", "  p/first: No previous run", id="no-row"),
        pytest.param(True, "p/second", "  p/second: Upstream stale (p/first)", id="stale"),
    ],
)
def test_pull_with_no_row_names_the_stage_and_fetches_nothing(
    tmp_path: pathlib.Path, moto_services: dict[str, str], push: bool, target: str, line: str
) -> None:
    """D4: clone B has no lock, and the remote holds no row at the stage's key (clone A pushed
    nothing), or the walk calls the stage stale (the remote lost p/first's row, so p/second's key
    cannot be known). The pull fetches and files nothing, names the stage and why, and exits 0."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    if push:
        first_row = _row_on_remote(_pushed(made, bucket), "p/first")
        bucket.client.delete_object(Bucket=bucket.name, Key=first_row)
    else:
        helpers.ok(helpers.run_pivot(made.a, made.home, "repro", extra_env=bucket.remote.env))

    pulled = _pull(made.b, made, bucket, "--remote-run-cache", target)

    helpers.ok(pulled)
    assert pulled.stdout.splitlines() == [_FETCHED_NOTHING, _row_counts(0, 1, 0), line]
    assert _filed_rows(made.b) == {}
    assert _cache_objects(made.b) == set()


def _row_not_json(
    made: _Clones, bucket: buckets.S3Bucket, run_keys: Mapping[str, str]
) -> tuple[str, ...]:
    bucket.client.put_object(
        Bucket=bucket.name, Key=_row_on_remote(run_keys, "p/first"), Body=b"not json"
    )
    return ("cannot be read", _json_error(b"not json"))


def _object_lost(
    made: _Clones, bucket: buckets.S3Bucket, _run_keys: Mapping[str, str]
) -> tuple[str, ...]:
    (lost,) = _output_hashes(made.a, "p/first")
    bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, lost))
    return (lost,)


def _object_corrupt(
    made: _Clones, bucket: buckets.S3Bucket, _run_keys: Mapping[str, str]
) -> tuple[str, ...]:
    (corrupt,) = _output_hashes(made.a, "p/first")
    bucket.client.put_object(
        Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, corrupt), Body=b"tampered"
    )
    return (corrupt,)


@pytest.mark.parametrize(
    ("spoil", "head", "exit_code", "row_line"),
    [
        pytest.param(
            _row_not_json,
            "  p/first: No previous run; remote run cache: ",
            0,
            _row_counts(0, 1, 0),
            id="unreadable",
        ),
        pytest.param(
            _object_lost,
            "  p/first: No previous run; remote run cache: ",
            0,
            _row_counts(0, 1, 0),
            id="object-missing",
        ),
        pytest.param(
            _object_corrupt,
            "  p/first: remote run cache: ",
            1,
            _row_counts(0, 0, 1),
            id="object-corrupt",
        ),
    ],
)
def test_pull_of_a_bad_row_files_nothing(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    spoil: Callable[[_Clones, buckets.S3Bucket, Mapping[str, str]], tuple[str, ...]],
    head: str,
    exit_code: int,
    row_line: str,
) -> None:
    """D5: clone B has no lock, and the remote's row of p/first is not JSON, or names an object
    the remote lost, or one whose bytes on the remote hash to another key. The pull files no row
    and names the cause on the stage's line; the walk saw the first two, so the row line counts
    p/first without a row, and the pull exits 0 as a pull that fetches nothing; the third fails
    its download, so the row line counts p/first failed (L12), and the pull exits 1, as a pull
    whose download failed."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)
    named = spoil(made, bucket, run_keys)

    pulled = _pull(made.b, made, bucket, "--remote-run-cache", "p/first")

    assert pulled.returncode == exit_code, pulled.stdout + pulled.stderr
    lines = pulled.stdout.splitlines()
    assert lines[:2] == [_FETCHED_NOTHING, row_line], pulled.stdout
    (line,) = lines[2:]
    assert line.startswith(head), line
    for text in named:
        assert text in line, (text, line)
    assert _filed_rows(made.b) == {}


def test_pull_counts_a_row_whose_object_fails_to_download_as_failed(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """L12: clone B has no lock; the remote's object of p/first holds bytes that hash to another
    key, and the remote lost p/third's row. `pivot pull --remote-run-cache` of the chain finds
    the rows of p/first and p/second, whose objects the remote holds, and none of p/third. It
    fetches and files p/second's row, fails p/first's download, naming the object, and names
    p/third, which has no row; its row line counts one stage fetched, one without a row and one
    failed, and it exits 1, as a pull whose download failed."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)
    (corrupt,) = _object_corrupt(made, bucket, run_keys)
    bucket.client.delete_object(Bucket=bucket.name, Key=_row_on_remote(run_keys, "p/third"))

    pulled = _pull(made.b, made, bucket, "--remote-run-cache", *_CHAIN)

    assert pulled.returncode == 1, pulled.stdout + pulled.stderr
    assert _FETCHED_NOTHING in pulled.stdout.splitlines(), pulled.stdout
    assert _lines_starting(pulled.stdout, "Run-cache rows from ") == [_row_counts(1, 1, 1)], (
        pulled.stdout
    )
    (failed_line,) = _lines_starting(pulled.stdout, "  p/first: ")
    assert failed_line.startswith("  p/first: remote run cache: "), pulled.stdout
    assert corrupt in failed_line, pulled.stdout
    assert _lines_starting(pulled.stdout, "  p/second: ") == [_fetched_note("p/second")], (
        pulled.stdout
    )
    assert _lines_starting(pulled.stdout, "  p/third: ") == ["  p/third: No previous run"], (
        pulled.stdout
    )
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, ["p/second"])


def test_pull_dry_run_names_the_row_it_would_fetch(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D6: the remote lost p/third's row. `pivot pull --remote-run-cache --dry-run p/second
    p/third` in clone B prints today's dry-run line, the row it would fetch for p/second with the
    number of objects, and why it would fetch none for p/third; it writes nothing."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)
    bucket.client.delete_object(Bucket=bucket.name, Key=_row_on_remote(run_keys, "p/third"))

    dry = _pull(made.b, made, bucket, "--remote-run-cache", "--dry-run", "p/second", "p/third")

    helpers.ok(dry)
    assert dry.stdout.splitlines() == [
        "Would pull 0 file(s) from 'origin'",
        "Would fetch the run-cache row of p/second from 'origin' (1 objects)",
        "  p/third: No previous run",
    ]
    assert _filed_rows(made.b) == {}
    assert _cache_objects(made.b) == set()


def test_without_the_option_pull_reads_no_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D7 (also Table H): without the option, `pivot pull p/first` of a stage with no lock does
    what v0.11.3 does, whatever rows the remote holds: it transfers nothing, then the checkout
    refuses the stage, which has no cached outputs, exit 1; it files no row and caches
    nothing."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _pushed(made, bucket)

    pulled = _pull(made.b, made, bucket, "p/first")

    assert pulled.returncode == 1, pulled.stdout + pulled.stderr
    assert pulled.stdout.splitlines() == [_FETCHED_NOTHING]
    assert pulled.stderr.splitlines()[-1] == (
        "Error: Stage 'p/first' has no cached outputs. Run 'pivot repro p/first' first."
    )
    assert _filed_rows(made.b) == {}
    assert _cache_objects(made.b) == set()


def test_untargeted_pull_files_the_rows_of_every_stage_without_a_lock(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D8: `pivot pull --remote-run-cache` with no targets fetches what `pivot pull` with no
    targets fetches (only the objects the clone references: none here, as clone B has no lock
    and no ``.pvt`` file), then walks every stage: each, with no lock, has its row filed
    and the objects it names downloaded; the row line counts them. `pivot repro` then restores
    the chain from those rows with no run."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _pushed(made, bucket)

    pulled = _pull(made.b, made, bucket, "--remote-run-cache")

    helpers.ok(pulled)
    assert pulled.stdout.splitlines() == [
        "Fetched from 'origin': 0 transferred, 0 skipped, 0 failed",
        _row_counts(3, 0, 0),
        *(_fetched_note(stage) for stage in _CHAIN),
    ]
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, _CHAIN)
    assert _cache_objects(made.b) == set[str]().union(
        *(_output_hashes(made.a, stage) for stage in _CHAIN)
    )

    restored = _repro(made.b, made, bucket.remote)

    assert _outcomes(restored.stdout) == dict.fromkeys(_CHAIN, ("cached", "local run cache"))
    assert _ran(made.log) == list(_CHAIN), "no stage function ran in clone B"


def test_pull_of_a_tracked_file_reads_no_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D9: `pivot pull --remote-run-cache notes.txt`, a tracked file, prints, exits and restores
    what `pivot pull notes.txt` does in a third clone: no row line, no row filed."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _pushed(made, bucket)
    (made.a / "notes.txt").write_text("notes\n")
    helpers.ok(helpers.run_pivot(made.a, made.home, "track", "notes.txt"))
    helpers.ok(helpers.run_pivot(made.a, made.home, "push", extra_env=bucket.remote.env))
    third = _another_clone(made, "c")
    for clone in (made.b, third):
        shutil.copyfile(made.a / "notes.txt.pvt", clone / "notes.txt.pvt")

    with_option = _pull(made.b, made, bucket, "--remote-run-cache", "notes.txt")
    without = _pull(third, made, bucket, "notes.txt")

    helpers.ok(without)
    assert (with_option.returncode, with_option.stdout) == (without.returncode, without.stdout)
    assert (made.b / "notes.txt").read_text() == (third / "notes.txt").read_text() == "notes\n"
    assert _filed_rows(made.b) == {}


@pytest.mark.parametrize(
    ("target", "stage"),
    [
        pytest.param("data/p/first.txt", "p/first", id="path"),
        pytest.param("p/split:upper", "p/split", id="identity"),
    ],
)
def test_pull_of_an_output_of_a_stage_with_no_lock_fetches_its_stages_row(
    tmp_path: pathlib.Path, moto_services: dict[str, str], target: str, stage: str
) -> None:
    """D10: `pivot pull --remote-run-cache <output path or output identity>` of a stage with no
    lock fetches and files the row of the stage that produces it, as D2 does for the stage."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _SPLIT_PIPELINE)
    run_keys = _pushed(made, bucket)

    pulled = _pull(made.b, made, bucket, "--remote-run-cache", target)

    helpers.ok(pulled)
    assert pulled.stdout.splitlines() == [
        _FETCHED_NOTHING,
        _row_counts(1, 0, 0),
        _fetched_note(stage),
    ]
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, [stage])
    assert _cache_objects(made.b) == _output_hashes(made.a, stage)


def test_pull_from_an_unreachable_remote_files_nothing_and_fails(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """D11: the remote refuses every connection. `pivot pull --remote-run-cache p/first` in clone
    B (no lock) names the remote it cannot reach, fails as a pull on an unreachable remote does,
    exit 1, with the cause, and files nothing."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _pushed(made, bucket)
    helpers.ok(helpers.run_pivot(made.b, made.home, "config", "set", "remote.retries", "0"))
    refused = {**bucket.remote.env, "AWS_ENDPOINT_URL": "http://127.0.0.1:9"}

    pulled = helpers.run_pivot(
        made.b, made.home, "pull", "--remote-run-cache", "p/first", extra_env=refused
    )

    assert pulled.returncode == 1, pulled.stdout + pulled.stderr
    assert pulled.stdout.splitlines() == [_FETCHED_NOTHING]
    head = f"Remote 'origin' ({bucket.remote.url}) cannot be reached: "
    tail = ". Pivot reads no more run-cache rows from it in this run; each stage runs."
    (warning,) = _lines_starting(pulled.stderr, head)
    assert warning.endswith(tail), warning
    detail = warning.removeprefix(head).removesuffix(tail)
    assert f"Error: {detail}" in pulled.stderr.splitlines(), pulled.stderr
    assert _filed_rows(made.b) == {}
    assert _cache_objects(made.b) == set()


# A project of two stages that read in.txt and not each other: p/flat writes three file outputs,
# and p/trees three directory outputs of two files each. No two of its files hold the same bytes.
_WIDE_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Flat(TypedDict):
    one: str
    two: str
    three: str


class Trees(TypedDict):
    left: Annotated[dict[str, str], directory]
    middle: Annotated[dict[str, str], directory]
    right: Annotated[dict[str, str], directory]


@stage
def flat(text: str) -> Flat:
    return Flat(one=text + "one", two=text + "two", three=text + "three")


@stage
def trees(text: str) -> Trees:
    return Trees(
        left={"a.txt": text + "left a", "b.txt": text + "left b"},
        middle={"a.txt": text + "middle a", "b.txt": text + "middle b"},
        right={"a.txt": text + "right a", "b.txt": text + "right b"},
    )


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    flat(text)
    trees(text)
"""
_WIDE_STAGES = ("p/flat", "p/trees")

# The shared HTTP recorder: each request its S3 client sends (aiobotocore's
# ``AIOHTTPSession.send``, the network boundary) is logged to <log> as it starts and as it ends,
# one JSON line ``[number, started, method, url]`` each; the request goes to the server unchanged.
# Each probe takes <log> as its first argument.
_REQUEST_RECORDER = r"""
import functools
import itertools
import json
import sys
import unittest.mock

from aiobotocore import httpsession

from pivot import cli

log = open(sys.argv.pop(1), "a", buffering=1)
numbers = itertools.count()
send = httpsession.AIOHTTPSession.send


@functools.wraps(send)
async def logged(self, request):
    number = next(numbers)
    log.write(json.dumps([number, True, request.method, request.url]) + "\n")
    try:
        return await send(self, request)
    finally:
        log.write(json.dumps([number, False, request.method, request.url]) + "\n")


"""

# `python -c _REQUEST_LOG_PROBE <log> <pivot argument>...` runs `pivot` with the shared recorder.
_REQUEST_LOG_PROBE = (
    _REQUEST_RECORDER
    + r"""
with unittest.mock.patch.object(httpsession.AIOHTTPSession, "send", logged):
    cli.cli()
"""
)


class _Sent(NamedTuple):
    """One line the shared HTTP recorder logged: a request, as it started or as it ended."""

    number: int  # the request's place among those the command sent
    started: bool  # logged as it started, else as it ended
    method: str
    url: str


def _sent(log: pathlib.Path) -> list[_Sent]:
    """Each line the shared HTTP recorder logged to ``log``, in order."""
    return [_Sent(*json.loads(line)) for line in log.read_text().splitlines()]


def _request_kind(sent: _Sent, listings: frozenset[str]) -> str:
    """What ``sent`` asked the remote for: whether objects exist (``exists``: a HEAD of one, or the
    names under a prefix), a stage's row (``row``), or the bytes of an object, a directory's
    listing of ``listings`` (``listing``) or any other (``file``). Any other request is named by
    its method and path."""
    url = urllib.parse.urlsplit(sent.url)
    path = urllib.parse.unquote(url.path)
    key = path.partition(f"/{_PREFIX}")[2]
    if sent.method == "HEAD" or "list-type" in urllib.parse.parse_qs(url.query):
        return "exists"
    if key.startswith("ac/"):
        return "row"
    if key.startswith("files/"):
        return "listing" if key.removeprefix("files/").replace("/", "") in listings else "file"
    return f"{sent.method} {path}"


def _peaks(sent: list[_Sent], listings: frozenset[str]) -> dict[str, int]:
    """The most requests of each kind (``_request_kind``) that ``sent``, a probe's log, held in
    flight at once."""
    held = collections.Counter[str]()
    peaks = dict[str, int]()
    for entry in sent:
        kind = _request_kind(entry, listings)
        held[kind] += 1 if entry.started else -1
        peaks[kind] = max(peaks.get(kind, 0), held[kind])
    return peaks


# The most requests of each kind a pull of the wide project holds in flight at once: one at a
# time, two at a time, or each batch whole. Its rows are read one at a time. Its largest batches
# are p/trees's: whether its 6 files exist, its 3 listings, and its 9 objects (3 listings, 6
# files). p/flat's 3 objects are files alone, so a limit of 2 holds two files at once even when
# p/trees's 9 objects pair a listing with a file. Each batch is above 2 and below `remote.jobs`'
# default (20).
_ONE_AT_ONCE = {"row": 1, "exists": 1, "listing": 1, "file": 1}
_TWO_AT_ONCE = {"row": 1, "exists": 2, "listing": 2, "file": 2}
_EACH_BATCH_WHOLE = {"row": 1, "exists": 6, "listing": 3, "file": 6}


@pytest.mark.parametrize(
    ("settings", "options", "peaks"),
    [
        pytest.param({}, ("-j", "1"), _ONE_AT_ONCE, id="explicit-1"),
        pytest.param({}, ("-j", "2"), _TWO_AT_ONCE, id="explicit-2"),
        pytest.param({"remote.jobs": "1"}, (), _ONE_AT_ONCE, id="config-1"),
        pytest.param({"remote.jobs": "2"}, (), _TWO_AT_ONCE, id="config-2"),
        pytest.param(
            {"remote.jobs": "1"}, ("-j", "2"), _TWO_AT_ONCE, id="explicit-2-over-config-1"
        ),
        pytest.param(
            {"remote.jobs": "2"}, ("-j", "1"), _ONE_AT_ONCE, id="explicit-1-over-config-2"
        ),
        pytest.param({}, (), _EACH_BATCH_WHOLE, id="default"),
    ],
)
def test_row_enabled_pull_honors_the_download_jobs_limit(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    settings: dict[str, str],
    options: tuple[str, ...],
    peaks: dict[str, int],
) -> None:
    """L10: clone A ran the wide project with `pivot repro --push`; clone B, with ``settings`` in
    its config, has no lock. `pivot pull --remote-run-cache` in clone B, with ``options``, holds
    no more requests of each kind in flight at once than its download limit: --jobs, else
    `remote.jobs`, else that key's default. That bounds the walk's existence checks and listing
    downloads as it bounds the objects the pull then downloads. The pull still files each row
    and caches every object the rows name."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _WIDE_PIPELINE)
    run_keys = _pushed(made, bucket)
    for key, value in settings.items():
        helpers.ok(helpers.run_pivot(made.b, made.home, "config", "set", key, value))
    log = tmp_path / "requests.jsonl"

    pulled = helpers.run_cli(
        made.b,
        made.home,
        sys.executable,
        "-c",
        _REQUEST_LOG_PROBE,
        str(log),
        "pull",
        "--remote-run-cache",
        *options,
        extra_env=bucket.remote.env,
    )

    helpers.ok(pulled)
    out = pulled.stdout
    assert _lines_starting(out, "Fetched from ") == [_FETCHED_NOTHING], out
    assert _lines_starting(out, "Run-cache rows from ") == [_row_counts(2, 0, 0)], out
    for stage in _WIDE_STAGES:
        assert _lines_starting(out, f"  {stage}: ") == [_fetched_note(stage)], out
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, _WIDE_STAGES)
    assert _object_keys(_cache_objects(made.b)) == _bucket_keys(bucket, f"{_PREFIX}files/")
    listings = frozenset(_output_hashes(made.a, "p/trees"))
    assert _peaks(_sent(log), listings) == peaks


# The most requests of each kind the dry run of a pull of the wide project holds in flight at
# once: its walk reads each row, asks whether its objects exist and reads p/trees's 3 listings,
# and it downloads no file
_DRY_ONE_AT_ONCE = {"row": 1, "exists": 1, "listing": 1}
_DRY_TWO_AT_ONCE = {"row": 1, "exists": 2, "listing": 2}
_DRY_EACH_BATCH_WHOLE = {"row": 1, "exists": 6, "listing": 3}


@pytest.mark.parametrize(
    ("settings", "options", "peaks"),
    [
        pytest.param({}, ("-j", "1"), _DRY_ONE_AT_ONCE, id="explicit-1"),
        pytest.param({"remote.jobs": "2"}, (), _DRY_TWO_AT_ONCE, id="config-2"),
        pytest.param(
            {"remote.jobs": "2"}, ("-j", "1"), _DRY_ONE_AT_ONCE, id="explicit-1-over-config-2"
        ),
        pytest.param({}, (), _DRY_EACH_BATCH_WHOLE, id="default"),
    ],
)
def test_row_enabled_pull_dry_run_honors_the_download_jobs_limit(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    settings: dict[str, str],
    options: tuple[str, ...],
    peaks: dict[str, int],
) -> None:
    """L10, the dry run: as in L10, `pivot pull --remote-run-cache --dry-run` in clone B, with
    ``options``, holds no more requests of each kind in flight at once than its download limit
    (--jobs, else `remote.jobs`, else that key's default) while its walk asks whether each row's
    objects exist and reads p/trees's listings. It names the row it would fetch for each stage
    with the number of objects the clone lacks, and files and caches nothing."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _WIDE_PIPELINE)
    _pushed(made, bucket)
    for key, value in settings.items():
        helpers.ok(helpers.run_pivot(made.b, made.home, "config", "set", key, value))
    log = tmp_path / "requests.jsonl"

    dry = helpers.run_cli(
        made.b,
        made.home,
        sys.executable,
        "-c",
        _REQUEST_LOG_PROBE,
        str(log),
        "pull",
        "--remote-run-cache",
        "--dry-run",
        *options,
        extra_env=bucket.remote.env,
    )

    helpers.ok(dry)
    out = dry.stdout
    assert _lines_starting(out, "Would pull ") == ["Would pull 0 file(s) from 'origin'"], out
    assert sorted(_lines_starting(out, "Would fetch the run-cache row of ")) == [
        "Would fetch the run-cache row of p/flat from 'origin' (3 objects)",
        "Would fetch the run-cache row of p/trees from 'origin' (9 objects)",
    ], out
    assert _filed_rows(made.b) == {}
    assert _cache_objects(made.b) == set()
    listings = frozenset(_output_hashes(made.a, "p/trees"))
    assert _peaks(_sent(log), listings) == peaks


# The mapped project (``_MAPPED_PIPELINE``) with three entries in p/plan's directory, and the
# instances of p/cut, one per entry
_THREE_MAPPED_FILES = {"data/raw/plan.yaml": "a: 1\nb: 2\nc: 3\n"}
_THREE_CUTS = ("p/cut@a", "p/cut@b", "p/cut@c")

# The most requests of each kind a pull of p/cut in the three-entry mapped project holds in flight
# at once. Its largest batch is its expansion's check that p/plan's three files exist; it reads
# p/plan's one listing, and each instance's row names one object.
_MAPPED_ONE_AT_ONCE = {"row": 1, "exists": 1, "listing": 1, "file": 1}
_MAPPED_TWO_AT_ONCE = {"row": 1, "exists": 2, "listing": 1, "file": 1}
_MAPPED_EACH_BATCH_WHOLE = {"row": 1, "exists": 3, "listing": 1, "file": 1}


@pytest.mark.parametrize(
    ("settings", "options", "peaks"),
    [
        pytest.param({}, ("-j", "1"), _MAPPED_ONE_AT_ONCE, id="explicit-1"),
        pytest.param({"remote.jobs": "2"}, (), _MAPPED_TWO_AT_ONCE, id="config-2"),
        pytest.param({}, (), _MAPPED_EACH_BATCH_WHOLE, id="default"),
    ],
)
def test_row_enabled_pull_of_a_mapped_stage_honors_the_download_jobs_limit_in_its_expansion(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    settings: dict[str, str],
    options: tuple[str, ...],
    peaks: dict[str, int],
) -> None:
    """L10, the expansion: clone A ran the mapped project, p/plan writing three files, with
    `pivot repro --push`; clone B, with ``settings`` in its config, has no lock. `pivot pull
    --remote-run-cache p/cut`, with ``options``, expands p/cut from p/plan's row, which its
    expansion's walk reads: it asks whether p/plan's listing and its three files exist, the
    largest batch of the pull, and reads the listing. That walk holds no more requests of each
    kind in flight at once than the download limit (--jobs, else `remote.jobs`, else that key's
    default), as the pull's own walk and downloads of each instance's row and object do. The
    pull files the row of each instance and caches its object, and nothing of p/plan's."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _MAPPED_PIPELINE, _THREE_MAPPED_FILES)
    run_keys = _pushed(made, bucket)
    for key, value in settings.items():
        helpers.ok(helpers.run_pivot(made.b, made.home, "config", "set", key, value))
    log = tmp_path / "requests.jsonl"

    pulled = helpers.run_cli(
        made.b,
        made.home,
        sys.executable,
        "-c",
        _REQUEST_LOG_PROBE,
        str(log),
        "pull",
        "--remote-run-cache",
        *options,
        "p/cut",
        extra_env=bucket.remote.env,
    )

    helpers.ok(pulled)
    out = pulled.stdout
    assert _lines_starting(out, "Fetched from ") == [_FETCHED_NOTHING], out
    assert _lines_starting(out, "Run-cache rows from ") == [_row_counts(3, 0, 0)], out
    for stage in _THREE_CUTS:
        assert _lines_starting(out, f"  {stage}: ") == [_fetched_note(stage)], out
    assert _filed_rows(made.b) == _filed_as_remote(bucket, run_keys, _THREE_CUTS)
    assert _cache_objects(made.b) == set[str]().union(
        *(_output_hashes(made.a, stage) for stage in _THREE_CUTS)
    )
    listings = frozenset(_output_hashes(made.a, "p/plan"))
    assert _peaks(_sent(log), listings) == peaks


# A password, a URL whose user-info holds it, and the URL as output shows it (the dummy values
# of ``test_cli_output_safety``)
_SECRET = "SECRETTOKEN123"
_CREDENTIAL_URL = f"https://user:{_SECRET}@host.example/repo.git"
_REDACTED_URL = "https://***@host.example/repo.git"

# `python -c _ROW_READ_FAILURE_PROBE <cause> <pivot argument>...` runs `pivot` with each row read
# of its S3 backend (``S3Remote.get_run_cache_body``) failing with ``ConnectionError(<cause>)``,
# an error the backend does not name as its own, as the push probe of
# ``tests/engine/test_push_on_completion`` makes the backend's existence check fail
_ROW_READ_FAILURE_PROBE = r"""
import sys
import unittest.mock

from pivot import cli
from pivot.remote import storage

cause = sys.argv.pop(1)
with unittest.mock.patch.object(
    storage.S3Remote, "get_run_cache_body", autospec=True, side_effect=ConnectionError(cause)
):
    cli.cli()
"""


@pytest.mark.parametrize(
    "options", [pytest.param((), id="pull"), pytest.param(("--dry-run",), id="dry-run")]
)
def test_pull_row_miss_explanations_hide_url_credentials(
    tmp_path: pathlib.Path, moto_services: dict[str, str], options: tuple[str, ...]
) -> None:
    """U4: clone A ran the chain with `pivot repro --push`; clone B has no lock. In clone B,
    `pivot pull --remote-run-cache p/first`, or its dry run, reads p/first's row, and the read
    fails with a connection error the backend does not name, whose second line names a URL with
    a password in it. The walk explains p/first with that cause. The pull names p/first on one
    line that gives the cause, its output shows the URL with its user-info hidden, and no output
    holds the password. The pull exits 0, runs no stage, and files and caches nothing."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    _pushed(made, bucket)

    pulled = helpers.run_cli(
        made.b,
        made.home,
        sys.executable,
        "-c",
        _ROW_READ_FAILURE_PROBE,
        f"the connection was reset\nwhile reading {_CREDENTIAL_URL}",
        "pull",
        "--remote-run-cache",
        *options,
        "p/first",
        extra_env=bucket.remote.env,
    )

    helpers.ok(pulled)
    (named,) = _lines_starting(pulled.stdout, "  p/first: ")
    assert "the connection was reset" in named, pulled.stdout
    assert f"while reading {_REDACTED_URL}" in pulled.stdout, pulled.stdout
    assert _SECRET not in pulled.stdout + pulled.stderr
    assert _ran(made.log) == list(_CHAIN), "no stage ran in clone B"
    assert _filed_rows(made.b) == {}
    assert _cache_objects(made.b) == set()


# =============================================================================
# Table U: a URL credential with a control character in its password (U5)
# =============================================================================

# ``_CREDENTIAL_URL`` with a tab, and with a carriage return, in its password. A cause whose
# whitespace is folded into spaces before its user-info is hidden shows both halves of the
# password: the authority of a URL ends at the first space (``display.redact_url_credentials``)
_TAB_URL = f"https://user:{_SECRET[:8]}\t{_SECRET[8:]}@host.example/repo.git"
_CR_URL = f"https://user:{_SECRET[:8]}\r{_SECRET[8:]}@host.example/repo.git"
# What no output may hold of these URLs and ``_CREDENTIAL_URL``: the user, and each half of the
# password
_HIDDEN = ("user:", _SECRET[:8], _SECRET[8:])

# `python -c _FAILING_BACKEND_PROBE <log> <methods> <error> <cause> <pivot argument>...` runs
# `pivot` with each HTTP request its S3 client sends logged to <log>, as ``_REQUEST_LOG_PROBE``
# logs it, and each method of its S3 backend (``S3Remote``) that <methods> names, comma-separated
# (none when empty), failing with ``<error>(<cause>)``, as ``_ROW_READ_FAILURE_PROBE`` fails a row
# read. <error> names an exception class of ``pivot.exceptions``, else a built-in one; <cause> is
# a JSON string, so it can hold a lone surrogate, which an argument cannot
_FAILING_BACKEND_PROBE = (
    _REQUEST_RECORDER
    + r"""
import builtins
import contextlib

from pivot import exceptions
from pivot.remote import storage

methods = [name for name in sys.argv.pop(1).split(",") if name]
kind = sys.argv.pop(1)
error = getattr(exceptions, kind, None) or getattr(builtins, kind)
cause = json.loads(sys.argv.pop(1))


with contextlib.ExitStack() as patches:
    patches.enter_context(unittest.mock.patch.object(httpsession.AIOHTTPSession, "send", logged))
    for method in methods:
        patches.enter_context(
            unittest.mock.patch.object(
                storage.S3Remote, method, autospec=True, side_effect=error(cause)
            )
        )
    cli.cli()
"""
)

# The environment of a command whose output must be UTF-8 that a strict terminal takes
_STRICT_UTF8 = {"PYTHONIOENCODING": "utf-8:strict"}


def _row_naming_output(
    made: _Clones,
    bucket: buckets.S3Bucket,
    run_keys: Mapping[str, str],
    text: str,
    log: pathlib.Path,
) -> tuple[str, ...]:
    """Make the remote's row of p/first name its output at the path ``text``, so no restore reads
    it (``other_outputs``, whose cause names the row's paths). JSON escapes each control
    character and lone surrogate of ``text``, so the row's bytes are ASCII. Returns the command
    that runs `pivot`: the installed one."""
    entry = json.loads(_local_row(made.a, "p/first"))
    (output,) = entry["output_hashes"]
    body = json.dumps({**entry, "output_hashes": [{**output, "path": text}]}).encode()
    bucket.client.put_object(Bucket=bucket.name, Key=_row_on_remote(run_keys, "p/first"), Body=body)
    return (helpers.PIVOT,)


def _row_read_failing(
    made: _Clones,
    bucket: buckets.S3Bucket,
    _run_keys: Mapping[str, str],
    text: str,
    log: pathlib.Path,
) -> tuple[str, ...]:
    """Leave the remote's rows as they are. Returns the command that runs `pivot` with each row
    read of its S3 backend failing with ``RemoteConnectionError(text)``, an error the backend
    names as its own (``_FAILING_BACKEND_PROBE``, logging to ``log``)."""
    return (
        sys.executable,
        "-c",
        _FAILING_BACKEND_PROBE,
        str(log),
        "get_run_cache_body",
        "RemoteConnectionError",
        json.dumps(text),
    )


# The commands that name a row miss: a run (its worker reads the row), and the walk of
# `pivot status` and of `pivot pull` (in the command's own process)
_MISS_RUN = ("repro", "--remote-run-cache", "--jsonl")
_MISS_STATUS = ("status", "--remote-run-cache", "--json")
_MISS_PULL = ("pull", "--remote-run-cache", "p/first")


@pytest.mark.parametrize(
    ("source", "text", "shown", "command"),
    [
        pytest.param(_row_naming_output, _TAB_URL, (_REDACTED_URL,), _MISS_RUN, id="row-tab-repro"),
        pytest.param(
            _row_naming_output,
            _CR_URL,
            (_REDACTED_URL,),
            _MISS_STATUS,
            id="row-carriage-return-status",
        ),
        pytest.param(_row_naming_output, _TAB_URL, (_REDACTED_URL,), _MISS_PULL, id="row-tab-pull"),
        pytest.param(
            _row_naming_output,
            f"q/\ud800 {_CR_URL}",
            ("q/\\ud800", _REDACTED_URL),
            _MISS_RUN,
            id="row-lone-surrogate-repro",
        ),
        pytest.param(
            _row_naming_output,
            _CREDENTIAL_URL,
            (_REDACTED_URL,),
            _MISS_PULL,
            id="row-plain-credential-pull",
        ),
        pytest.param(
            _row_naming_output, "p/other", ("p/other",), _MISS_STATUS, id="row-no-url-status"
        ),
        pytest.param(
            _row_read_failing,
            f"the connection was reset while reading {_TAB_URL}",
            ("the connection was reset", _REDACTED_URL),
            _MISS_STATUS,
            id="read-tab-status",
        ),
        pytest.param(
            _row_read_failing,
            f"the connection was reset while reading {_CR_URL}",
            ("the connection was reset", _REDACTED_URL),
            _MISS_PULL,
            id="read-carriage-return-pull",
        ),
        pytest.param(
            _row_read_failing,
            f"bad path q/\ud800 while reading {_TAB_URL}",
            ("q/\\ud800", _REDACTED_URL),
            _MISS_PULL,
            id="read-lone-surrogate-pull",
        ),
        pytest.param(
            _row_read_failing,
            f"the connection was reset while reading {_CREDENTIAL_URL}",
            ("the connection was reset", _REDACTED_URL),
            _MISS_STATUS,
            id="read-plain-credential-status",
        ),
        pytest.param(
            _row_read_failing, "", ("RemoteConnectionError",), _MISS_PULL, id="read-empty-pull"
        ),
    ],
)
def test_row_miss_masks_control_characters_in_url_credentials(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    source: Callable[
        [_Clones, buckets.S3Bucket, Mapping[str, str], str, pathlib.Path], tuple[str, ...]
    ],
    text: str,
    shown: tuple[str, ...],
    command: tuple[str, ...],
) -> None:
    """U5a: clone A ran the chain and pushed its objects and rows. In clone B, p/first's row
    restores nothing: it names an output at a path that holds ``text``, or each row read fails
    with a connection error the backend names, whose message is ``text``. A run, `pivot status`
    or `pivot pull` in clone B names the miss on one warning line whose cause keeps ``shown``:
    a URL whose password holds a tab or a carriage return shows with its whole user-info hidden,
    a lone surrogate as its escape, and text with no URL, or none, as it is. No output holds the
    URL's user or any part of its password, every byte of it is UTF-8 that a strict terminal
    takes, and the command exits 0."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)
    run_keys = _run_and_push(made, bucket.remote)
    key = run_keys["p/first"]
    program = source(made, bucket, run_keys, text, tmp_path / "requests.jsonl")

    missed = helpers.run_cli(
        made.b, made.home, *program, *command, extra_env={**bucket.remote.env, **_STRICT_UTF8}
    )

    output = missed.stdout + missed.stderr
    for hidden in _HIDDEN:
        assert hidden not in output, output
    helpers.ok(missed)
    head = f"Stage 'p/first': remote run cache miss at {bucket.remote.url}/ac/p/first/{key}.json: "
    (warning,) = _lines_starting(missed.stderr, head)
    for piece in shown:
        assert piece in warning, warning
    assert "Traceback" not in output, output
    # run_cli decodes the child's bytes with errors="replace": any that are not UTF-8 show as
    # U+FFFD
    assert "\ufffd" not in output, output


@pytest.mark.parametrize(
    "error",
    [
        pytest.param("RemoteConnectionError", id="remote-error"),
        pytest.param("ValueError", id="unexpected"),
    ],
)
@pytest.mark.parametrize(
    ("cause", "shown", "flags"),
    [
        pytest.param(f"cannot reach {_TAB_URL}", (_REDACTED_URL,), (), id="tab"),
        pytest.param(
            f"cannot reach {_CR_URL}", (_REDACTED_URL,), ("--jsonl",), id="carriage-return"
        ),
        pytest.param(
            f"bad path q/\ud800 at {_TAB_URL}",
            ("q/\\ud800", _REDACTED_URL),
            ("--json",),
            id="lone-surrogate",
        ),
        pytest.param(
            f"cannot reach {_CREDENTIAL_URL}", (_REDACTED_URL,), ("--jsonl",), id="plain-credential"
        ),
        pytest.param("the connection was reset", ("the connection was reset",), (), id="no-url"),
    ],
)
def test_completion_push_masks_control_characters_in_url_credentials(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    error: str,
    cause: str,
    shown: tuple[str, ...],
    flags: tuple[str, ...],
) -> None:
    """U5b: `pivot repro --push` on the chain, with ``flags``, while its S3 backend's check of
    which objects the remote holds (``bulk_exists``) fails with ``<error>(cause)``: an error the
    backend names as its own, which the push reports, or one it does not, which the engine
    reports as unexpected. Every stage runs. Each stage's push fails, named on stderr as it
    happens and again after the summary, with a cause that keeps ``shown``: a URL whose password
    holds a tab or a carriage return shows with its whole user-info hidden, a lone surrogate as
    its escape. No output holds the URL's user or any part of its password, every byte of it is
    UTF-8 that a strict terminal takes, no row reaches the remote, and the command exits 1."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote)

    pushed = helpers.run_cli(
        made.a,
        made.home,
        sys.executable,
        "-c",
        _FAILING_BACKEND_PROBE,
        str(tmp_path / "requests.jsonl"),
        "bulk_exists",
        error,
        json.dumps(cause),
        "repro",
        "--push",
        *flags,
        extra_env={**bucket.remote.env, **_STRICT_UTF8},
    )

    output = pushed.stdout + pushed.stderr
    for hidden in _HIDDEN:
        assert hidden not in output, output
    assert pushed.returncode == 1, output
    assert _ran(made.log) == list(_CHAIN), "a failed push stops no stage"
    for stage in _CHAIN:
        failed = [
            line
            for line in pushed.stderr.splitlines()
            if f"Run-cache push failed for {stage}: " in line
        ]
        assert len(failed) == 2, pushed.stderr
        for line in failed:
            for piece in shown:
                assert piece in line, line
    assert "Traceback" not in output, output
    # run_cli decodes the child's bytes with errors="replace": any that are not UTF-8 show as
    # U+FFFD
    assert "\ufffd" not in output, output
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == []


# =============================================================================
# Table P: a push's dry run checks the row already on the remote (P21)
# =============================================================================

# A project of two stages over in.txt that write other bytes on each run (as
# ``_stamped_pipeline``), so two runs at one run key leave two rows that name other objects:
# p/first writes a file, and p/tree a directory of a.txt, stamped, and b.txt, the same bytes in
# every run
_STAMPED_PAIR_PIPELINE = """\
import uuid
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Tree(TypedDict):
    tree: Annotated[dict[str, str], directory]


@stage
def first(text: str) -> str:
    return text.upper() + uuid.uuid4().hex


@stage
def tree(text: str) -> Tree:
    return Tree(tree={"a.txt": text + uuid.uuid4().hex, "b.txt": text + "b"})


with Pipeline("p") as pipeline:
    text = pipeline.input("in.txt", t=str)
    first(text)
    tree(text)
"""

# What the remote says of a request it refuses (403), as ``_FAILING_BACKEND_PROBE`` raises it
_DENIAL = "Access denied (403): s3:GetObject"
# The backend's reads of a row: with its version, as a push reads it, and its bytes alone, as a
# read that writes nothing back reads it
_ROW_READS = ("get_run_cache_entry", "get_run_cache_body")
_ROWS_ON = ("--remote-run-cache",)
# The requests a push's dry run may send, by ``_request_kind``: whether objects exist, a row, and
# a directory's listing; without the option, whether objects exist alone
_PREVIEW_READS = frozenset({"exists", "row", "listing"})
_OBJECT_READS = frozenset({"exists"})
_NO_ROW_PLAN = ["Would push no run-cache rows to 'origin'"]


def _plan(stage: str) -> list[str]:
    """The line of a push's dry run that would push the row of ``stage`` alone."""
    return [f"Would push run-cache rows to 'origin': {stage}"]


def _row_plan(stdout: str) -> list[str]:
    """The line of a push's dry run that names the stages whose rows it would push, or none."""
    return [
        line
        for line in stdout.splitlines()
        if line.startswith("Would push ") and "run-cache rows" in line
    ]


class _Existing(NamedTuple):
    """A clone that pushes one stage's row, and what the push leaves and names."""

    clone: pathlib.Path  # the clone that pushes
    stage: str  # the stage whose row it pushes
    run_key: str  # the run key that clone's run reported for the stage
    row: bytes  # the bytes its push leaves at the row's key
    named: tuple[str, ...]  # what the push's error line for the stage holds, when it prints one
    restored: tuple[str, ...]  # each object the remote lost that the push sends again


class _Expected(NamedTuple):
    """What a push of an ``_Existing`` stage's row, and its dry run before it, print and exit
    with."""

    plan: list[str]  # the dry run's line for the rows it would push
    rows: list[str]  # the push's row line
    errors: int  # the error lines each command prints for the stage
    code: int  # each command's exit code
    reads: frozenset[str] = _PREVIEW_READS  # the kinds of request the dry run may send


def _row_named(bucket: buckets.S3Bucket, stage: str, run_key: str) -> str:
    """The row of ``stage`` at ``run_key`` as a message names it (``run_cache.row_url``)."""
    return f"{bucket.remote.url}/ac/{stage}/{run_key}.json"


def _listed_files(clone: pathlib.Path, stage: str) -> set[str]:
    """The object of each file that the listing of ``stage``'s one directory output, as its lock
    in ``clone`` records it, names, read from the cache of ``clone``."""
    (record,) = _lock_data(clone, stage)["output_hashes"].values()
    assert types.is_dir_hash(record), record
    listed = listing.read(
        None, record, clone / ".pivot" / "cache" / "files", view=workspace.DISK, published=None
    )
    return {member["hash"] for member in listed["files"]}


def _lose(bucket: buckets.S3Bucket, hashes: Iterable[str]) -> None:
    """Delete each object of ``hashes`` from the remote, as by hand."""
    for content_hash in hashes:
        bucket.client.delete_object(Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, content_hash))


def _give(made: _Clones, hashes: Iterable[str]) -> None:
    """Copy each object of ``hashes`` from the cache of clone A into the cache of clone B."""
    for content_hash in hashes:
        target = cache.get_cache_path(made.b / ".pivot" / "cache" / "files", content_hash)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            cache.get_cache_path(made.a / ".pivot" / "cache" / "files", content_hash), target
        )


def _remote_state(bucket: buckets.S3Bucket) -> dict[str, bytes]:
    """The bytes of every object of the remote, rows and cache objects, by name."""
    return {key: _bucket_read(bucket, key) for key in _bucket_keys(bucket, _PREFIX)}


def _local_state(
    clone: pathlib.Path, remote_keys: Iterable[str]
) -> tuple[dict[str, bytes], dict[str, dict[str, object]], set[str]]:
    """What a push's dry run in ``clone`` leaves as it is: the bytes of each object its cache
    holds, its local run-cache rows, and which objects of its cache and of ``remote_keys`` (the
    names of the remote's objects) its remote index lists for 'origin'."""
    files = clone / ".pivot" / "cache" / "files"
    held = _cached(clone)
    on_remote = {
        key.removeprefix(f"{_PREFIX}files/").replace("/", "")
        for key in remote_keys
        if key.startswith(f"{_PREFIX}files/")
    }
    with state.StateDB(clone / ".pivot", readonly=True) as db:
        indexed = db.remote_hashes_intersection("origin", held | on_remote)
    objects = {held_hash: cache.get_cache_path(files, held_hash).read_bytes() for held_hash in held}
    return objects, _rows(clone), indexed


def _listings(made: _Clones) -> frozenset[str]:
    """The listing of p/tree's directory that the lock of each clone that ran it records, for
    ``_request_kind``."""
    return frozenset(
        content_hash
        for clone in (made.a, made.b)
        if _stage_lock_path(clone, "p/tree").exists()
        for content_hash in _output_hashes(clone, "p/tree")
    )


def _no_row(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """Clone A ran the project and pushed nothing; it pushes p/first, whose key holds no row, and
    its push creates the row."""
    ran = helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran)
    run_key = helpers.run_keys(ran.stdout)["p/first"]
    return _Existing(made.a, "p/first", run_key, _local_row(made.a, "p/first"), (), ())


def _own_row(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """Clone A ran the project and pushed its objects and rows; it pushes p/first again, whose
    row on the remote holds its own bytes, and its push keeps that row."""
    run_keys = _run_and_push(made, bucket.remote)
    row = _bucket_read(bucket, _row_on_remote(run_keys, "p/first"))
    return _Existing(made.a, "p/first", run_keys["p/first"], row, (), ())


def _denied_row(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """As ``_own_row``, and the backend refuses each read of a row (``_ROW_READS``, which the
    probe fails): the push names the row, that it could not be read, and the refusal."""
    existing = _own_row(made, bucket)
    return existing._replace(
        named=(_row_named(bucket, "p/first", existing.run_key), "could not be read", _DENIAL)
    )


def _empty_body(entry: dict[str, Any]) -> tuple[bytes, str]:
    """No bytes at all."""
    return b"", _json_error(b"")


def _not_json_body(entry: dict[str, Any]) -> tuple[bytes, str]:
    """Bytes that are not JSON."""
    return b"not json", _json_error(b"not json")


def _newer_body(entry: dict[str, Any]) -> tuple[bytes, str]:
    """A newer pivot's row: a field this pivot does not know."""
    return json.dumps({**entry, "signature": "0123456789abcdef"}).encode(), "signature"


def _oversized_body(entry: dict[str, Any]) -> tuple[bytes, str]:
    """One byte over the most a row may hold (``keys.MAX_ROW_BYTES``)."""
    return b" " * (keys.MAX_ROW_BYTES + 1), f"holds {keys.MAX_ROW_BYTES + 1} bytes"


def _other_outputs_body(entry: dict[str, Any]) -> tuple[bytes, str]:
    (output,) = entry["output_hashes"]
    body = json.dumps({**entry, "output_hashes": [{**output, "path": "p/other"}]}).encode()
    return body, "p/other"


def _unreadable_row(
    spoil: Callable[[dict[str, Any]], tuple[bytes, str]], made: _Clones, bucket: buckets.S3Bucket
) -> _Existing:
    """As ``_own_row``; then p/first's row on the remote holds the bytes ``spoil`` makes of clone
    A's row, which no restore reads. The push leaves them, naming the row, the cause ``spoil``
    names and the command that deletes the row."""
    run_keys = _run_and_push(made, bucket.remote)
    body, cause = spoil(json.loads(_local_row(made.a, "p/first")))
    bucket.client.put_object(Bucket=bucket.name, Key=_row_on_remote(run_keys, "p/first"), Body=body)
    url = _row_named(bucket, "p/first", run_keys["p/first"])
    return _Existing(
        made.a, "p/first", run_keys["p/first"], body, (url, cause, f"'aws s3 rm {url}'"), ()
    )


def _other_writer(made: _Clones, bucket: buckets.S3Bucket) -> dict[str, str]:
    """Clone A ran the project and pushed its objects and rows; clone B then ran it, at the same
    run keys, its outputs other bytes. Returns the run key each stage of clone B's run reports."""
    a_keys = _run_and_push(made, bucket.remote)
    ran = helpers.run_pivot(made.b, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran)
    b_keys = helpers.run_keys(ran.stdout)
    for stage in ("p/first", "p/tree"):
        assert b_keys[stage] == a_keys[stage], stage
        assert _output_hashes(made.b, stage) != _output_hashes(made.a, stage), stage
    return b_keys


def _complete_other(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """``_other_writer``: clone B pushes p/first, whose row on the remote is clone A's, every
    object of it there; its push keeps that row."""
    b_keys = _other_writer(made, bucket)
    row = _bucket_read(bucket, _row_on_remote(b_keys, "p/first"))
    return _Existing(made.b, "p/first", b_keys["p/first"], row, (), ())


def _repair_object(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """``_other_writer``; the remote then lost clone A's p/first object, which clone B's cache
    holds (copied there). Clone B's push of p/first sends it again and keeps clone A's row."""
    b_keys = _other_writer(made, bucket)
    lost = sorted(_output_hashes(made.a, "p/first"))
    _give(made, lost)
    _lose(bucket, lost)
    row = _bucket_read(bucket, _row_on_remote(b_keys, "p/first"))
    return _Existing(made.b, "p/first", b_keys["p/first"], row, (), tuple(lost))


def _repair_member(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """``_other_writer``; the remote then lost clone A's a.txt of p/tree, which clone B's cache
    holds (copied there), and kept its listing, which clone B's cache lacks. Clone B's push of
    p/tree reads that listing from the remote, sends a.txt again and keeps clone A's row."""
    b_keys = _other_writer(made, bucket)
    lost = sorted(_listed_files(made.a, "p/tree") - _listed_files(made.b, "p/tree"))
    assert len(lost) == 1, "the runs share b.txt alone"
    _give(made, lost)
    _lose(bucket, lost)
    row = _bucket_read(bucket, _row_on_remote(b_keys, "p/tree"))
    return _Existing(made.b, "p/tree", b_keys["p/tree"], row, (), tuple(lost))


def _shared_unstored_listing(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """Clone A pushes p/tree with its committed listing absent from both object stores; clone A's
    index still lists it from its first push. The remote row names the same output as its local
    row but has another writer's run id. The push reads the listing from its committed file and
    sends it from memory, writing nothing into the cache: its object transfer asks the remote,
    which lacks it, and sends it again; the row push then checks that row, finds every object
    there and keeps the row's bytes."""
    run_keys = _run_and_push(made, bucket.remote)
    local_row = _local_row(made.a, "p/tree")
    entry = json.loads(local_row)
    body = json.dumps({**entry, "run_id": "__other_writer__"}).encode()
    assert body != local_row, "the existing row must not take the same-bytes fast path"
    bucket.client.put_object(Bucket=bucket.name, Key=_row_on_remote(run_keys, "p/tree"), Body=body)

    ((identity, record),) = _lock_data(made.a, "p/tree")["output_hashes"].items()
    assert types.is_dir_hash(record), record
    listed = record["hash"]
    files_dir = made.a / ".pivot" / "cache" / "files"
    cached = cache.get_cache_path(files_dir, listed)
    cached.unlink()
    _lose(bucket, (listed,))
    committed = listing.output_listing_path(lock.get_stages_dir(made.a / ".pivot"), identity)
    assert listing.read(committed, record, files_dir, view=workspace.DISK, published=None)[
        "files"
    ], "the committed listing stays readable"
    assert not cached.exists(), "the listing is absent from the local cache before either push"
    assert keys.hash_to_key(_PREFIX, listed) not in _bucket_keys(bucket, f"{_PREFIX}files/"), (
        "the listing is absent from the remote before either push"
    )
    return _Existing(made.a, "p/tree", run_keys["p/tree"], body, (), (listed,))


def _shared_unstored_bad_metadata(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """As ``_shared_unstored_listing``, but the existing row records one extra directory member.
    Both pushes fail on that mismatch and keep the existing row."""
    existing = _shared_unstored_listing(made, bucket)
    entry = json.loads(existing.row)
    (output,) = entry["output_hashes"]
    body = json.dumps(
        {**entry, "output_hashes": [{**output, "nfiles": output["nfiles"] + 1}]}
    ).encode()
    row = keys.run_cache_key(_PREFIX, "p/tree", existing.run_key)
    bucket.client.put_object(Bucket=bucket.name, Key=row, Body=body)
    (listed,) = existing.restored
    return existing._replace(row=body, named=(listed, "but its run-cache row records"), restored=())


def _replace_object(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """``_other_writer``; the remote then lost clone A's p/first object, which clone B's cache
    lacks too. Clone B's push of p/first replaces clone A's row with its own."""
    b_keys = _other_writer(made, bucket)
    _lose(bucket, _output_hashes(made.a, "p/first"))
    return _Existing(made.b, "p/first", b_keys["p/first"], _local_row(made.b, "p/first"), (), ())


def _replace_listing(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """``_other_writer``; the remote then lost the listing of clone A's p/tree, which clone B's
    cache lacks too. Clone B's push of p/tree replaces clone A's row with its own."""
    b_keys = _other_writer(made, bucket)
    _lose(bucket, _output_hashes(made.a, "p/tree"))
    return _Existing(made.b, "p/tree", b_keys["p/tree"], _local_row(made.b, "p/tree"), (), ())


def _remote_listing(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """``_other_writer``: clone B pushes p/tree, whose row on the remote is clone A's. Clone B's
    cache lacks the listing that row names, which the remote holds with each file it lists;
    the push reads it and keeps clone A's row."""
    b_keys = _other_writer(made, bucket)
    assert not _output_hashes(made.a, "p/tree") & _cached(made.b), "clone B lacks A's listing"
    row = _bucket_read(bucket, _row_on_remote(b_keys, "p/tree"))
    return _Existing(made.b, "p/tree", b_keys["p/tree"], row, (), ())


def _denied_listing(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """As ``_remote_listing``, and the backend refuses the listing's read (``read_batch``, for the
    push and its dry run alike, which the probe fails): the push names the refusal."""
    return _remote_listing(made, bucket)._replace(named=(_DENIAL,))


def _corrupt_listing(made: _Clones, bucket: buckets.S3Bucket) -> _Existing:
    """As ``_remote_listing``; the bytes at that listing's key on the remote then hash to another
    key. The push names the listing and the mismatch."""
    existing = _remote_listing(made, bucket)
    (listed,) = _output_hashes(made.a, "p/tree")
    bucket.client.put_object(
        Bucket=bucket.name, Key=keys.hash_to_key(_PREFIX, listed), Body=b"tampered"
    )
    return existing._replace(named=(listed, "Hash mismatch"))


@pytest.mark.parametrize(
    ("arrange", "options", "failing", "expected"),
    [
        pytest.param(
            _denied_row,
            _ROWS_ON,
            _ROW_READS,
            _Expected(_NO_ROW_PLAN, [rows_line("origin", failed=1)], 1, 1),
            id="denied",
        ),
        pytest.param(
            _no_row,
            _ROWS_ON,
            (),
            _Expected(_plan("p/first"), [rows_line("origin", created=1)], 0, 0),
            id="absent",
        ),
        pytest.param(
            _own_row,
            _ROWS_ON,
            (),
            _Expected(_plan("p/first"), [rows_line("origin", already=1)], 0, 0),
            id="same",
        ),
        pytest.param(
            _complete_other,
            _ROWS_ON,
            (),
            _Expected(_plan("p/first"), [rows_line("origin", already=1)], 0, 0),
            id="complete-other",
        ),
        pytest.param(
            functools.partial(_unreadable_row, _empty_body),
            _ROWS_ON,
            (),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", unreadable=1)], 1, 0),
            id="empty",
        ),
        pytest.param(
            functools.partial(_unreadable_row, _not_json_body),
            _ROWS_ON,
            (),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", unreadable=1)], 1, 0),
            id="malformed",
        ),
        pytest.param(
            functools.partial(_unreadable_row, _newer_body),
            _ROWS_ON,
            (),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", unreadable=1)], 1, 0),
            id="newer",
        ),
        pytest.param(
            functools.partial(_unreadable_row, _oversized_body),
            _ROWS_ON,
            (),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", unreadable=1)], 1, 0),
            id="oversized",
        ),
        pytest.param(
            functools.partial(_unreadable_row, _other_outputs_body),
            _ROWS_ON,
            (),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", unreadable=1)], 1, 0),
            id="other-outputs",
        ),
        pytest.param(
            _repair_object,
            _ROWS_ON,
            (),
            _Expected(_plan("p/first"), [rows_line("origin", repaired=1)], 0, 0),
            id="repair-object",
        ),
        pytest.param(
            _repair_member,
            _ROWS_ON,
            (),
            _Expected(_plan("p/tree"), [rows_line("origin", repaired=1)], 0, 0),
            id="repair-member",
        ),
        pytest.param(
            _shared_unstored_listing,
            _ROWS_ON,
            (),
            _Expected(
                _plan("p/tree"),
                [rows_line("origin", already=1)],
                0,
                0,
                _PREVIEW_READS - {"listing"},
            ),
            id="shared-unstored-listing",
        ),
        pytest.param(
            _shared_unstored_bad_metadata,
            _ROWS_ON,
            (),
            _Expected(
                _NO_ROW_PLAN,
                [rows_line("origin", failed=1)],
                1,
                1,
                _PREVIEW_READS - {"listing"},
            ),
            id="shared-unstored-bad-metadata",
        ),
        pytest.param(
            _replace_object,
            _ROWS_ON,
            (),
            _Expected(_plan("p/first"), [rows_line("origin", replaced=1)], 0, 0),
            id="replace-object",
        ),
        pytest.param(
            _replace_listing,
            _ROWS_ON,
            (),
            _Expected(_plan("p/tree"), [rows_line("origin", replaced=1)], 0, 0),
            id="replace-listing",
        ),
        pytest.param(
            _remote_listing,
            _ROWS_ON,
            (),
            _Expected(_plan("p/tree"), [rows_line("origin", already=1)], 0, 0),
            id="remote-listing",
        ),
        pytest.param(
            _denied_listing,
            _ROWS_ON,
            ("read_batch",),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", failed=1)], 1, 1),
            id="denied-listing",
        ),
        pytest.param(
            _corrupt_listing,
            _ROWS_ON,
            (),
            _Expected(_NO_ROW_PLAN, [rows_line("origin", failed=1)], 1, 1),
            id="corrupt-listing",
        ),
        pytest.param(
            _own_row, (), _ROW_READS, _Expected([], [], 0, 0, _OBJECT_READS), id="option-off"
        ),
    ],
)
def test_push_dry_run_checks_existing_row_without_writing(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    arrange: Callable[[_Clones, buckets.S3Bucket], _Existing],
    options: tuple[str, ...],
    failing: tuple[str, ...],
    expected: _Expected,
) -> None:
    """P21: a clone of the stamped project pushes one stage, and can send every object of it. At
    the stage's row key the remote holds (``arrange``): no row; the clone's own row; another
    writer's row whose objects are all there; a row no restore reads; another writer's row that
    names an object or a file that the remote lost and this cache holds, or that is lost for
    good, or that names a listing this cache lacks, which the remote holds, refuses to send or
    holds tampered; or the clone's own row, with each read of a row refused. The probe makes each
    backend method of ``failing`` refuse its request (403). The clone runs `pivot push` of that
    stage with ``options`` and ``--dry-run``, then without ``--dry-run``.

    The dry run reads the row as the push does and decides as the push decides: it names on
    stderr the same error for the stage as the push (a refused read or listing, a tampered
    listing, or an unreadable row with the command that deletes it), exits as the push does, and
    names the stage as one whose row it would push only where the push neither fails it nor
    leaves its row unreadable. It writes nothing: the remote's objects keep their bytes, the
    clone's cache, local rows and remote index are as they were, and every request it sends is a
    read of whether objects exist, of a row or of a listing (without the option, of whether
    objects exist alone). The push then prints its row line, leaves the row's bytes it should
    (the existing row's, or its own where it creates or replaces the row), and sends again each
    lost object it repairs, writing no object into the clone's cache: a listing it reads from the
    remote or from a committed file stays in memory."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _STAMPED_PAIR_PIPELINE)
    existing = arrange(made, bucket)
    clone, stage = existing.clone, existing.stage
    row = keys.run_cache_key(_PREFIX, stage, existing.run_key)
    remote_before = _remote_state(bucket)
    local_before = _local_state(clone, remote_before)
    probe = (sys.executable, "-c", _FAILING_BACKEND_PROBE)
    failure = (",".join(failing), "RemoteAccessDeniedError", json.dumps(_DENIAL))
    log = tmp_path / "dry-run-requests.jsonl"

    dry = helpers.run_cli(
        clone,
        made.home,
        *probe,
        str(log),
        *failure,
        "push",
        *options,
        "--dry-run",
        stage,
        extra_env=bucket.remote.env,
    )
    remote_after_dry = _remote_state(bucket)
    local_after_dry = _local_state(clone, remote_before)
    pushed = helpers.run_cli(
        clone,
        made.home,
        *probe,
        str(tmp_path / "push-requests.jsonl"),
        *failure,
        "push",
        *options,
        stage,
        extra_env=bucket.remote.env,
    )

    head = f"  Error: {stage}: "
    pushed_errors = _lines_starting(pushed.stderr, head)
    assert _lines_starting(dry.stderr, head) == pushed_errors, (dry.stderr, pushed.stderr)
    assert len(pushed_errors) == expected.errors, pushed.stderr
    for line in pushed_errors:
        for piece in existing.named:
            assert piece in line, line
    assert (dry.returncode, pushed.returncode) == (expected.code, expected.code), (
        dry.stdout + dry.stderr,
        pushed.stdout + pushed.stderr,
    )
    assert _row_plan(dry.stdout) == expected.plan, dry.stdout
    assert remote_after_dry == remote_before, "the dry run writes nothing on the remote"
    assert local_after_dry == local_before, "the dry run writes no object, row or index entry"
    sent = _sent(log)
    listings = _listings(made)
    assert {entry.method for entry in sent} <= {"GET", "HEAD"}, sent
    assert {_request_kind(entry, listings) for entry in sent} <= expected.reads, sent
    assert _lines_starting(pushed.stdout, "Run-cache rows to ") == expected.rows, pushed.stdout
    assert _bucket_read(bucket, row) == existing.row, "the push leaves the row's bytes it should"
    assert set(_object_keys(existing.restored)) <= set(_bucket_keys(bucket, f"{_PREFIX}files/"))
    assert _cached(clone) == set(local_before[0]), "the push writes no object into the cache"


# =============================================================================
# Table P: a push and its dry run take a listing another stage commits (P21)
# =============================================================================

# A project of two stages that each write a directory. p/first, from in.txt, writes a.txt,
# stamped as ``_STAMPED_PAIR_PIPELINE``'s p/tree stamps it, and b.txt, the same bytes in every
# run; p/tree writes each file files.json names, with the text files.json gives it. Either stage
# can be registered first.
_TWO_DIRECTORIES = """\
import uuid
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def first(text: str) -> Annotated[dict[str, str], directory]:
    return {"a.txt": text + uuid.uuid4().hex, "b.txt": text + "b"}


@stage
def tree(files: dict[str, str]) -> Annotated[dict[str, str], directory]:
    return files


with Pipeline("p") as pipeline:
"""
_FIRST_REGISTERED = '    first(pipeline.input("in.txt", t=str))\n'
_TREE_REGISTERED = '    tree(pipeline.input("files.json", t=dict[str, str]))\n'
_FIRST_REGISTERED_FIRST = _TWO_DIRECTORIES + _FIRST_REGISTERED + _TREE_REGISTERED
_TREE_REGISTERED_FIRST = _TWO_DIRECTORIES + _TREE_REGISTERED + _FIRST_REGISTERED
# The inputs as committed: files.json names one file, of p/tree's own
_TWO_DIRECTORIES_FILES = {
    "data/raw/in.txt": "hello\n",
    "data/raw/files.json": json.dumps({"seed.txt": "seed"}),
}
_BOTH_TARGETS = ("p/first", "p/tree")
# The line of a push's dry run that would push the rows of both stages, in the order it names
# them: its targets' order, or, with none, the order the pipeline registers them in
_FIRST_THEN_TREE_PLAN = ["Would push run-cache rows to 'origin': p/first, p/tree"]
_TREE_THEN_FIRST_PLAN = ["Would push run-cache rows to 'origin': p/tree, p/first"]
# The row line of a push that creates p/tree's row and keeps the first writer's p/first row,
# sending none of the objects that row names (the remote held them, or the command sent them
# before it reached that row) or sending the listing it names that the remote lost; or that fails
# p/first
_KEPT_ROWS = [rows_line("origin", created=1, already=1)]
_REPAIRED_ROWS = [rows_line("origin", created=1, repaired=1)]
_FAILED_ROWS = [rows_line("origin", created=1, failed=1)]
# The requests a dry run that takes each listing from the cache or a committed file may send
_NO_LISTING_READS = _PREVIEW_READS - {"listing"}
# What the error of a listing that disagrees with its directory's record names
_RECORD_MISMATCH = "but its run-cache row records"


def _listing_from_another_stage(
    made: _Clones, bucket: buckets.S3Bucket
) -> tuple[str, dict[str, str]]:
    """Clone A runs the project and pushes its objects and rows. Clone B runs it with files.json
    naming each file of clone A's p/first directory, with its text: its p/first runs at clone A's
    run key and writes another directory, and its p/tree writes clone A's p/first directory, so
    the listing p/tree commits is the one clone A's p/first row names. That listing is then lost
    from clone B's cache and from the remote, so only p/tree's committed listing file holds it.
    Returns its hash and the run key each stage of clone B's run reports."""
    a_keys = _run_and_push(made, bucket.remote)
    (record,) = _lock_data(made.a, "p/first")["output_hashes"].values()
    assert types.is_dir_hash(record), record
    a_files = made.a / ".pivot" / "cache" / "files"
    written = {
        member["relpath"]: cache.get_cache_path(a_files, member["hash"]).read_bytes().decode()
        for member in listing.read(None, record, a_files, view=workspace.DISK, published=None)[
            "files"
        ]
    }
    (made.b / "data" / "raw" / "files.json").write_text(json.dumps(written))
    ran = helpers.run_pivot(made.b, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran)
    b_keys = helpers.run_keys(ran.stdout)
    listed = record["hash"]
    assert b_keys["p/first"] == a_keys["p/first"], "p/first keeps its key"
    assert _output_hashes(made.b, "p/first") != {listed}, "p/first writes another directory"
    assert _output_hashes(made.b, "p/tree") == {listed}, "p/tree writes A's p/first directory"

    ((identity, tree),) = _lock_data(made.b, "p/tree")["output_hashes"].items()
    assert types.is_dir_hash(tree), tree
    b_files = made.b / ".pivot" / "cache" / "files"
    cache.get_cache_path(b_files, listed).unlink()
    _lose(bucket, (listed,))
    committed = listing.output_listing_path(lock.get_stages_dir(made.b / ".pivot"), identity)
    assert listing.read(committed, tree, b_files, view=workspace.DISK, published=None)["files"], (
        "p/tree's listing stays readable"
    )
    lost = keys.hash_to_key(_PREFIX, listed)
    assert lost not in _bucket_keys(bucket, _PREFIX), "the remote lacks the listing"
    return listed, b_keys


def _one_more_file(bucket: buckets.S3Bucket, key: str) -> None:
    """Make the directory the remote's row at ``key`` names record one file more than its listing
    holds: a count a row may hold, which the listing's check against that record refuses."""
    entry = json.loads(_bucket_read(bucket, key))
    (output,) = entry["output_hashes"]
    body = json.dumps(
        {**entry, "output_hashes": [{**output, "nfiles": output["nfiles"] + 1}]}
    ).encode()
    bucket.client.put_object(Bucket=bucket.name, Key=key, Body=body)


@pytest.mark.parametrize(
    ("targets", "pipeline", "metadata", "expected"),
    [
        pytest.param(
            _BOTH_TARGETS,
            _FIRST_REGISTERED_FIRST,
            None,
            _Expected(_FIRST_THEN_TREE_PLAN, _KEPT_ROWS, 0, 0, _NO_LISTING_READS),
            id="explicit-first-valid",
        ),
        pytest.param(
            _BOTH_TARGETS,
            _FIRST_REGISTERED_FIRST,
            _one_more_file,
            _Expected(_plan("p/tree"), _FAILED_ROWS, 1, 1, _NO_LISTING_READS),
            id="explicit-first-bad-metadata",
        ),
        pytest.param(
            _BOTH_TARGETS,
            _TREE_REGISTERED_FIRST,
            None,
            _Expected(_FIRST_THEN_TREE_PLAN, _KEPT_ROWS, 0, 0, _NO_LISTING_READS),
            id="explicit-reverse-valid",
        ),
        pytest.param(
            _BOTH_TARGETS,
            _TREE_REGISTERED_FIRST,
            _one_more_file,
            _Expected(_plan("p/tree"), _FAILED_ROWS, 1, 1, _NO_LISTING_READS),
            id="explicit-reverse-bad-metadata",
        ),
        pytest.param(
            (),
            _FIRST_REGISTERED_FIRST,
            None,
            _Expected(_FIRST_THEN_TREE_PLAN, _REPAIRED_ROWS, 0, 0, _NO_LISTING_READS),
            id="untargeted-first-valid",
        ),
        pytest.param(
            (),
            _FIRST_REGISTERED_FIRST,
            _one_more_file,
            _Expected(_plan("p/tree"), _FAILED_ROWS, 1, 1, _NO_LISTING_READS),
            id="untargeted-first-bad-metadata",
        ),
        pytest.param(
            (),
            _TREE_REGISTERED_FIRST,
            None,
            _Expected(_TREE_THEN_FIRST_PLAN, _KEPT_ROWS, 0, 0, _NO_LISTING_READS),
            id="untargeted-reverse-valid",
        ),
        pytest.param(
            (),
            _TREE_REGISTERED_FIRST,
            _one_more_file,
            _Expected(_plan("p/tree"), _FAILED_ROWS, 1, 1, _NO_LISTING_READS),
            id="untargeted-reverse-bad-metadata",
        ),
    ],
)
def test_row_preview_uses_another_targets_committed_listing(
    tmp_path: pathlib.Path,
    moto_services: dict[str, str],
    targets: tuple[str, ...],
    pipeline: str,
    metadata: Callable[[buckets.S3Bucket, str], None] | None,
    expected: _Expected,
) -> None:
    """P21, a listing another stage commits: clone A ran the two-directory project and pushed
    its objects and rows. In clone B, p/first runs at clone A's run key and writes another
    directory, and p/tree writes clone A's p/first directory, whose listing only p/tree's
    committed listing file holds: clone B's cache and the remote lack it
    (``_listing_from_another_stage``). At p/first's key the remote holds clone A's row as it
    pushed it, or with its directory recording one file more than the listing holds
    (``metadata``). Clone B runs `pivot push --remote-run-cache --jobs 1` of ``targets`` (both
    stages, p/first first, or none), the pipeline registering either stage first: with
    ``--dry-run``, then without.

    The dry run and the push decide p/first's row with that listing, whichever stage they read
    first. With the row as pushed, both keep it; with the extra file, both fail p/first on the
    listing's check against the row's record, naming the listing, exit 1 and keep the row.
    Either way p/tree's row goes: the dry run names it as a row it would push, and the push
    creates it and sends the listing from memory, writing no object into the clone's cache. The
    dry run writes nothing (the remote's objects, the clone's cache, local rows and remote index
    are as they were), and sends only reads of whether objects exist and of rows: it downloads
    no listing. Whether the command sends the lost listing before it reaches p/first's row
    (``already``) or p/first's row push sends it (``repaired``) depends on the targets and the
    order the stages are registered in, so each case names its own row line; in every case the
    first writer's row is kept."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, pipeline, _TWO_DIRECTORIES_FILES)
    listed, b_keys = _listing_from_another_stage(made, bucket)
    first_row = _row_on_remote(b_keys, "p/first")
    tree_row = _row_on_remote(b_keys, "p/tree")
    if metadata is not None:
        metadata(bucket, first_row)
    remote_before = _remote_state(bucket)
    local_before = _local_state(made.b, remote_before)
    assert tree_row not in remote_before, "the remote holds no row at clone B's p/tree key"
    probe = (sys.executable, "-c", _FAILING_BACKEND_PROBE)
    # No backend method fails: the probe only logs each request
    logged = ("", "RemoteAccessDeniedError", json.dumps(_DENIAL))
    command = ("push", *_ROWS_ON, "--jobs", "1")
    log = tmp_path / "dry-run-requests.jsonl"

    dry = helpers.run_cli(
        made.b,
        made.home,
        *probe,
        str(log),
        *logged,
        *command,
        "--dry-run",
        *targets,
        extra_env=bucket.remote.env,
    )
    remote_after_dry = _remote_state(bucket)
    local_after_dry = _local_state(made.b, remote_before)
    pushed = helpers.run_cli(
        made.b,
        made.home,
        *probe,
        str(tmp_path / "push-requests.jsonl"),
        *logged,
        *command,
        *targets,
        extra_env=bucket.remote.env,
    )

    # The dry run
    head = "  Error: "
    dry_errors = _lines_starting(dry.stderr, head)
    assert len(dry_errors) == expected.errors, dry.stderr
    for line in dry_errors:
        assert line.startswith(f"{head}p/first: "), line
        for piece in (listed, _RECORD_MISMATCH):
            assert piece in line, line
    assert dry.returncode == expected.code, dry.stdout + dry.stderr
    assert _row_plan(dry.stdout) == expected.plan, dry.stdout
    assert remote_after_dry == remote_before, "the dry run writes nothing on the remote"
    assert local_after_dry == local_before, "the dry run writes no object, row or index entry"
    sent = _sent(log)
    listings = frozenset(
        content_hash
        for clone in (made.a, made.b)
        for stage in ("p/first", "p/tree")
        for content_hash in _output_hashes(clone, stage)
    )
    assert {entry.method for entry in sent} <= {"GET", "HEAD"}, sent
    assert {_request_kind(entry, listings) for entry in sent} <= expected.reads, sent
    # The push
    assert _lines_starting(pushed.stderr, head) == dry_errors, (dry.stderr, pushed.stderr)
    assert pushed.returncode == expected.code, pushed.stdout + pushed.stderr
    kept = _bucket_read(bucket, first_row)
    assert kept == remote_before[first_row], "the push keeps the first writer's p/first row"
    created = _bucket_read(bucket, tree_row)
    assert created == _local_row(made.b, "p/tree"), "the push creates clone B's p/tree row"
    assert _lines_starting(pushed.stdout, "Run-cache rows to ") == expected.rows, pushed.stdout
    sent_listing = keys.hash_to_key(_PREFIX, listed)
    assert sent_listing in _bucket_keys(bucket, _PREFIX), "the push sends the listing"
    assert _cached(made.b) == set(local_before[0]), "the push writes no object into the cache"


# `python -c _FAILING_LISTING_LOOKUP_PROBE <log> <path> <cause> <pivot argument>...` runs
# `pivot` with the shared HTTP recorder and ``os.lstat`` of exactly <path>, an absent listing
# cache object, raising ``PermissionError(EACCES, <cause>, <path>)``. All other lookups and the
# full row discovery chain stay real. The cache resolver propagates this lookup error, unlike
# an unreadable listing object, which ``listing._read_cached`` wraps as a handled row failure.
_FAILING_LISTING_LOOKUP_PROBE = (
    _REQUEST_RECORDER
    + r"""
import errno
import os

failing = sys.argv.pop(1)
cause = sys.argv.pop(1)
lstat = os.lstat


@functools.wraps(lstat)
def looked_up(path, *args, **kwargs):
    if isinstance(path, (str, bytes, os.PathLike)) and os.fsdecode(path) == failing:
        raise PermissionError(errno.EACCES, cause, failing)
    return lstat(path, *args, **kwargs)


with (
    unittest.mock.patch.object(httpsession.AIOHTTPSession, "send", logged),
    unittest.mock.patch.object(os, "lstat", autospec=True, side_effect=looked_up),
):
    cli.cli()
"""
)
# The cause ``_FAILING_LISTING_LOOKUP_PROBE`` fails p/first's cache-object lookup with
_DISCOVERY_FAILURE = "cannot look up the directory-listing cache object"


def test_row_push_discovery_error_does_not_prevent_another_stage_push(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """P21, a stage whose listing-cache lookup fails: clone A ran the two-directory project,
    which registers p/first first, and pushed nothing. Only p/first's directory-listing cache
    object is removed; its committed listing remains. The probe raises ``PermissionError`` at
    ``os.lstat`` of that absent cache object, leaving row discovery real. Clone A runs
    `pivot push --remote-run-cache --jobs 1` with no targets, with ``--dry-run``, then without.

    The dry run raises the error at once: it names it, exits 1, reads no row, and writes nothing
    (the remote's objects, the clone's cache, local rows and remote index are as they were). The
    push fails p/first alone: with one stage pushed at a time, p/first's error stops no push of
    p/tree, which creates p/tree's row; the push then names p/first's error and exits 1, and the
    remote holds no row of p/first."""
    bucket = buckets.s3_bucket(moto_services["s3"])
    made = _clones(tmp_path, bucket.remote, _FIRST_REGISTERED_FIRST, _TWO_DIRECTORIES_FILES)
    ran = helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=bucket.remote.env)
    helpers.ok(ran)
    (listed,) = _output_hashes(made.a, "p/first")
    missing_listing = cache.get_cache_path(made.a / ".pivot" / "cache" / "files", listed)
    missing_listing.unlink()
    tree_row = _row_on_remote(helpers.run_keys(ran.stdout), "p/tree")
    remote_before = _remote_state(bucket)
    local_before = _local_state(made.a, remote_before)
    probe = (sys.executable, "-c", _FAILING_LISTING_LOOKUP_PROBE)
    failure = (str(missing_listing), _DISCOVERY_FAILURE)
    command = ("push", *_ROWS_ON, "--jobs", "1")
    log = tmp_path / "dry-run-requests.jsonl"

    dry = helpers.run_cli(
        made.a,
        made.home,
        *probe,
        str(log),
        *failure,
        *command,
        "--dry-run",
        extra_env=bucket.remote.env,
    )
    remote_after_dry = _remote_state(bucket)
    local_after_dry = _local_state(made.a, remote_before)
    pushed = helpers.run_cli(
        made.a,
        made.home,
        *probe,
        str(tmp_path / "push-requests.jsonl"),
        *failure,
        *command,
        extra_env=bucket.remote.env,
    )

    # The dry run
    assert dry.returncode == 1, dry.stdout + dry.stderr
    (named,) = _lines_starting(dry.stderr, "Error: ")
    assert _DISCOVERY_FAILURE in named, dry.stderr
    assert str(missing_listing) in named, dry.stderr
    assert remote_after_dry == remote_before, "the dry run writes nothing on the remote"
    assert local_after_dry == local_before, "the dry run writes no object, row or index entry"
    sent = _sent(log)
    assert {entry.method for entry in sent} <= {"GET", "HEAD"}, sent
    assert {_request_kind(entry, frozenset[str]()) for entry in sent} <= _OBJECT_READS, sent
    # The push
    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    (raised,) = _lines_starting(pushed.stderr, "Error: ")
    assert _DISCOVERY_FAILURE in raised, pushed.stderr
    assert str(missing_listing) in raised, pushed.stderr
    assert _bucket_keys(bucket, f"{_PREFIX}ac/") == [tree_row], "p/tree's row alone is pushed"
    created = _bucket_read(bucket, tree_row)
    assert created == _local_row(made.a, "p/tree"), "p/tree's row holds its local row"
