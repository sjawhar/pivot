"""A stage reads an object by the content hash a declared input names (`pivot.read_by_hash`).

Each test drives the installed `pivot` binary in a fresh project, the way a user does. In most,
the project's one stage, `p/plan`, reads its pipeline input `counted.pin`, a file of content hashes,
and reads each object the pin names by its hash. The objects reach the cache through
`pivot track`, as a snapshot another project pushed would reach it through `pivot pull`, or sit
only on a moto S3 remote, as such a snapshot does before anything fetches it.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import uuid
from typing import Protocol, cast

import boto3
import pytest
import xxhash
import yaml

_PIVOT = str(pathlib.Path(sys.executable).parent / "pivot")
# `python -c _UNUSABLE_TMPDIR_PROBE <path> <pivot argument>...` runs pivot's CLI with ``tempfile``'s
# directory at <path>, a file, so no temporary directory can be made, as a full or unusable
# TMPDIR leaves it; an environment variable alone cannot, since ``tempfile`` falls back to /tmp
_UNUSABLE_TMPDIR_PROBE = """\
import sys
import tempfile

tempfile.tempdir = sys.argv.pop(1)

from pivot import cli

cli.cli()
"""

_PIPELINE = """\
import pivot
from pivot import Pipeline, stage


@stage
def plan(pin: str) -> dict:
    rows = list[str]()
    for content_hash in pin.split():
        rows.append(pivot.read_by_hash(content_hash).read_text().strip())
    return {"rows": rows}


with Pipeline("p") as pipeline:
    plan(pipeline.input("counted.pin", t=str))
"""

_LOCK = pathlib.Path(".pivot/stages/p/plan.lock")
_OUTPUT = pathlib.Path("data/p/plan.yaml")
_PIN = pathlib.Path("data/raw/counted.pin")

JsonObject = dict[str, object]


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env.update(extra)
    return env


def _pivot(
    cwd: pathlib.Path, *args: str, env: dict[str, str] | None = None, timeout: float = 300
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_PIVOT, *args],
        cwd=cwd,
        env=env or _env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _ok(proc: subprocess.CompletedProcess[str]) -> str:
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    return out


def _project(root: pathlib.Path) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    _ok(_pivot(root, "init"))
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "data/raw").mkdir(parents=True)
    return root


def _helper_object(root: pathlib.Path, text: str) -> str:
    """Put ``text`` in the project's cache as one object (`pivot track`) and return its hash."""
    path = root / "store" / f"{uuid.uuid4().hex}.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    _ok(_pivot(root, "track", str(path.relative_to(root))))
    return xxhash.xxh64(text.encode()).hexdigest()


def _helper_cache_object(root: pathlib.Path, content_hash: str) -> pathlib.Path:
    return root / ".pivot/cache/files" / content_hash[:2] / content_hash[2:]


def _helper_pin(root: pathlib.Path, *hashes: str) -> None:
    (root / _PIN).write_text("".join(f"{content_hash}\n" for content_hash in hashes))


def _helper_lock_reads(root: pathlib.Path) -> list[str] | None:
    lock = yaml.safe_load((root / _LOCK).read_text())
    return lock["reads"] if "reads" in lock else None


def _helper_rows(root: pathlib.Path) -> list[str]:
    return yaml.safe_load((root / _OUTPUT).read_text())["rows"]


def _helper_completed(proc: subprocess.CompletedProcess[str]) -> dict[str, tuple[str, str]]:
    """Each stage `pivot repro --json` completed, with its status and reason."""
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    return {
        event["stage"]: (event["status"], event["reason"])
        for event in events
        if event["type"] == "stage_complete"
    }


def _helper_status_document(root: pathlib.Path, env: dict[str, str] | None = None) -> JsonObject:
    """What `pivot status --json` reports."""
    proc = _pivot(root, "status", "--json", env=env)
    _ = _ok(proc)
    return json.loads(proc.stdout)


def _helper_plan(document: JsonObject) -> JsonObject:
    """`p/plan`'s entry in a `pivot status --json` document."""
    (stage,) = [s for s in cast("list[JsonObject]", document["stages"]) if s["name"] == "p/plan"]
    return stage


def _helper_status(root: pathlib.Path, env: dict[str, str] | None = None) -> tuple[str, str]:
    """`p/plan`'s status and reason as `pivot status --json` reports them."""
    stage = _helper_plan(_helper_status_document(root, env))
    return cast("str", stage["status"]), cast("str", stage["reason"])


def _helper_git(cwd: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True)


def _helper_remove_object(root: pathlib.Path, content_hash: str) -> None:
    path = _helper_cache_object(root, content_hash)
    assert path.is_file(), f"{content_hash} should be in the cache"
    path.unlink()


# =============================================================================
# Reading, recording and rerunning
# =============================================================================


def test_repro_hands_the_stage_the_object_and_records_its_hash_in_the_lock(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)

    first = _pivot(root, "repro", "--json")

    assert _helper_completed(first)["p/plan"][0] == "ran", first.stdout + first.stderr
    assert _helper_rows(root) == ["taken: lemma_a"]
    assert _helper_lock_reads(root) == [snapshot], "the lock should name the object read"
    second = _pivot(root, "repro", "--json")
    assert _helper_completed(second)["p/plan"][0] == "cached", second.stdout + second.stderr
    assert _helper_status(root) == ("cached", "unchanged")


def test_a_changed_pin_reruns_the_stage_and_the_lock_names_the_new_object(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path / "p")
    old = _helper_object(root, "taken: lemma_a\n")
    new = _helper_object(root, "taken: lemma_b\n")
    _helper_pin(root, old)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, new)

    assert _helper_status(root) == ("stale", "Input dependencies changed")
    proc = _pivot(root, "repro", "--json")

    assert _helper_completed(proc)["p/plan"] == ("ran", "Input dependencies changed"), proc.stdout
    assert _helper_rows(root) == ["taken: lemma_b"]
    assert _helper_lock_reads(root) == [new], "the lock should name only what this run read"


def test_the_lock_lists_each_object_read_once_in_hash_order_and_is_stable(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path / "p")
    first = _helper_object(root, "one\n")
    second = _helper_object(root, "two\n")
    _helper_pin(root, second, first, second)
    _ok(_pivot(root, "repro"))
    written = (root / _LOCK).read_bytes()

    _ok(_pivot(root, "repro", "--force"))

    assert _helper_lock_reads(root) == sorted({first, second})
    assert (root / _LOCK).read_bytes() == written, "the same reads should give the same lock"


def test_a_stage_that_reads_nothing_by_hash_writes_no_reads_key(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path / "p")
    _helper_pin(root)

    _ok(_pivot(root, "repro"))

    assert _helper_lock_reads(root) is None, (root / _LOCK).read_text()


# =============================================================================
# Objects missing from the cache and the remote
# =============================================================================


def test_status_reports_stale_when_a_read_object_is_missing_and_no_remote_is_configured(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro"))
    _helper_remove_object(root, snapshot)

    status, reason = _helper_status(root)

    assert status == "stale"
    assert snapshot in reason and "no remote is configured" in reason, reason
    repro = _pivot(root, "repro")
    out = repro.stdout + repro.stderr
    assert repro.returncode != 0, out
    assert f"Object {snapshot} is not in the cache" in out, out
    assert _helper_lock_reads(root) == [snapshot], "a failed run should leave the lock as it was"


def test_a_stage_whose_object_is_corrupt_in_the_cache_fails_its_read(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    path = _helper_cache_object(root, snapshot)
    path.chmod(0o644)
    path.write_text("taken: something else\n")

    repro = _pivot(root, "repro")

    out = repro.stdout + repro.stderr
    assert repro.returncode != 0, out
    assert f"Object {snapshot}" in out and "hashes to" in out, out
    assert not (root / _LOCK).exists(), "a failed read should write no lock"


def test_a_pin_that_holds_no_content_hash_fails_the_read(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path / "p")
    (root / _PIN).write_text("../../etc/passwd\n")

    repro = _pivot(root, "repro")

    out = repro.stdout + repro.stderr
    assert repro.returncode != 0, out
    assert "is not a content hash" in out, out


_OUTPUT_HASH_IN_STAGE = """\
import pivot
from pivot import Pipeline, stage


@stage
def count(src: str) -> str:
    return src


@stage
def plan(other: str) -> dict:
    return {"rows": [pivot.read_by_hash(pivot.output_hash("p/count")).read_text()]}


with Pipeline("p") as pipeline:
    count(pipeline.input("src.txt", t=str))
    plan(pipeline.input("other.txt", t=str))
"""


def test_a_stage_that_asks_another_stages_lock_for_a_hash_fails_naming_the_pin_to_declare(
    tmp_path: pathlib.Path,
) -> None:
    """`p/plan` takes its hash from `p/count`'s lock, which is not one of its inputs: a new
    `p/count` output would leave `p/plan` cached on the old object, and `pivot status` would say
    nothing. The run fails instead, saying to pin the hash in a declared input."""
    root = _project(tmp_path / "p")
    (root / "pipeline.py").write_text(_OUTPUT_HASH_IN_STAGE)
    (root / "data/raw/src.txt").write_text("v1\n")
    (root / "data/raw/other.txt").write_text("nothing here\n")

    repro = _pivot(root, "repro")

    out = repro.stdout + repro.stderr
    assert repro.returncode != 0, out
    assert "write the hash into a pin file" in out, out
    assert not (root / _LOCK).exists(), "the stage that failed should write no lock"


# =============================================================================
# The remote
# =============================================================================


class _MotoS3Client(Protocol):
    """The boto3 S3 client calls these tests make; boto3 ships no stubs."""

    def create_bucket(self, **kwargs: object) -> object: ...

    def delete_object(self, **kwargs: object) -> object: ...

    def put_object(self, **kwargs: object) -> object: ...


def _helper_remote(root: pathlib.Path, endpoint: str) -> tuple[dict[str, str], _MotoS3Client, str]:
    """Point the project at a fresh bucket on the moto server at ``endpoint`` as its one remote.
    Returns the env that reaches it, a client for the bucket, and the bucket's name."""
    env = _env(
        AWS_ENDPOINT_URL=endpoint,
        AWS_ACCESS_KEY_ID="x",
        AWS_SECRET_ACCESS_KEY="x",
        AWS_DEFAULT_REGION="us-east-1",
    )
    bucket = f"reads-{uuid.uuid4().hex[:8]}"
    s3 = cast(
        "_MotoS3Client",
        boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    s3.create_bucket(Bucket=bucket)
    _ok(_pivot(root, "config", "set", "remotes.origin", f"s3://{bucket}/cache", env=env))
    return env, s3, bucket


def _helper_put_remote(s3: _MotoS3Client, bucket: str, data: bytes) -> str:
    """Put ``data`` on the remote as the object another project pushed; return its hash."""
    content_hash = xxhash.xxh64(data).hexdigest()
    s3.put_object(
        Bucket=bucket, Key=f"cache/files/{content_hash[:2]}/{content_hash[2:]}", Body=data
    )
    return content_hash


def _helper_clone(
    tmp_path: pathlib.Path, root: pathlib.Path, env: dict[str, str], bucket: str
) -> pathlib.Path:
    """A fresh git clone of the committed project at ``root``, pointed at the same remote."""
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(root), str(clone)], check=True)
    _ok(_pivot(clone, "config", "set", "remotes.origin", f"s3://{bucket}/cache", env=env))
    return clone


def _helper_fetched_project(
    tmp_path: pathlib.Path, endpoint: str
) -> tuple[pathlib.Path, dict[str, str], str, str]:
    """A project whose stage `p/plan` read, by hash, a snapshot another project pushed to the
    remote: the read fetched it, so the run fetched it from that remote. Committed, so it can be
    cloned. Returns the root, the env, the bucket and the snapshot's hash."""
    root = _project(tmp_path / "p")
    env, s3, bucket = _helper_remote(root, endpoint)
    snapshot = _helper_put_remote(s3, bucket, b"taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _helper_git(root, "add", "-A")
    _helper_git(root, "commit", "-qm", "run")
    return root, env, bucket, snapshot


def test_a_read_fetches_the_object_from_the_remote_when_the_cache_lacks_it(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    root = _project(tmp_path / "p")
    env, _, _ = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _ok(_pivot(root, "push", env=env))
    _helper_remove_object(root, snapshot)

    assert _helper_status(root, env) == ("cached", "unchanged"), "the remote holds the object"
    proc = _pivot(root, "repro", "--force", "--json", env=env)

    assert _helper_completed(proc)["p/plan"][0] == "ran", proc.stdout + proc.stderr
    assert _helper_rows(root) == ["taken: lemma_a"]
    assert _helper_cache_object(root, snapshot).read_text() == "taken: lemma_a\n"


def test_status_reports_stale_when_neither_the_cache_nor_the_remote_holds_a_read_object(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    root = _project(tmp_path / "p")
    env, s3, bucket = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _ok(_pivot(root, "push", env=env))
    _helper_remove_object(root, snapshot)
    s3.delete_object(Bucket=bucket, Key=f"cache/files/{snapshot[:2]}/{snapshot[2:]}")
    shutil.rmtree(root / ".pivot/state.lmdb")  # forget that the push put it on the remote

    status, reason = _helper_status(root, env)

    assert status == "stale"
    assert snapshot in reason and "remote 'origin'" in reason, reason
    repro = _pivot(root, "repro", env=env)
    out = repro.stdout + repro.stderr
    assert repro.returncode != 0, out
    assert f"Object {snapshot}" in out and "origin" in out, out


def test_an_object_a_read_fetched_from_the_remote_counts_as_on_it(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """The stage's read fetched the snapshot from remote `origin`, which the run records in the
    remote index, as `pivot pull` records what it downloads. So when the cache later loses the
    object (a cache cleanup, gc), the stage stays cached: the remote is known to hold it."""
    root, env, _, snapshot = _helper_fetched_project(tmp_path, moto_services["s3"])
    _helper_remove_object(root, snapshot)

    stage = _helper_plan(_helper_status_document(root, env))

    assert stage["status"] == "cached", stage


def test_status_suggests_pull_for_stages_stale_only_for_missing_read_objects(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """In a fresh clone the stage is stale only because the object it read is not in the cache.
    `pivot pull` fetches it without rerunning the stage, so the suggestions name it, as they do
    for missing outputs, rather than only `pivot repro`."""
    root, env, bucket, _ = _helper_fetched_project(tmp_path, moto_services["s3"])
    clone = _helper_clone(tmp_path, root, env, bucket)

    document = _helper_status_document(clone, env)

    assert _helper_plan(document)["status"] == "stale"
    suggestions = cast("list[str]", document["suggestions"])
    assert any("pivot pull" in suggestion for suggestion in suggestions), suggestions


def test_status_json_says_pull_fetches_what_a_stage_read(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """The stage's recovery is a field of its JSON entry, with and without `--explain`, so a
    script can act on it without reading the reason's text; the suggestion comes from it."""
    root, env, bucket, _ = _helper_fetched_project(tmp_path, moto_services["s3"])
    clone = _helper_clone(tmp_path, root, env, bucket)

    plain = _helper_status_document(clone, env)
    explain = _pivot(clone, "status", "--explain", "--json", env=env)

    assert _helper_plan(plain)["recovery"] == "pull_reads", plain
    assert cast("list[str]", plain["suggestions"])[0] == (
        "Run `pivot pull` to fetch the objects 1 stage read by hash from the remote"
    ), plain
    _ = _ok(explain)
    explained = _helper_plan(json.loads(explain.stdout))
    assert explained["recovery"] == "pull_reads", explained


def test_a_targeted_pull_fetches_the_objects_the_stage_read(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot pull <stage>` fetches the objects the stage's lock lists under `reads`, beside its
    outputs, so the stage can run again from the clone."""
    root = _project(tmp_path / "p")
    env, _, bucket = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _ok(_pivot(root, "push", env=env))
    _helper_git(root, "add", "-A")
    _helper_git(root, "commit", "-qm", "run")
    clone = _helper_clone(tmp_path, root, env, bucket)

    _ok(_pivot(clone, "pull", "p/plan", env=env))

    assert _helper_cache_object(clone, snapshot).is_file(), (
        "the object p/plan read should be pulled"
    )


def test_an_untargeted_pull_fetches_an_object_only_a_lock_reads(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """No .pvt file tracks the snapshot p/plan read by hash: only its lock's `reads` names it.
    `pivot pull` with no targets fetches it beside the stage's output, and the stage is
    current."""
    root, env, bucket, snapshot = _helper_fetched_project(tmp_path, moto_services["s3"])
    _ok(_pivot(root, "push", env=env))
    clone = _helper_clone(tmp_path, root, env, bucket)
    assert not list(clone.rglob("*.pvt")), "no .pvt file should track the snapshot"

    pulled = _ok(_pivot(clone, "pull", env=env))

    assert "2 transferred, 0 skipped, 0 failed" in pulled, pulled
    assert _helper_cache_object(clone, snapshot).is_file(), pulled
    assert _helper_status(clone, env) == ("cached", "unchanged")


# =============================================================================
# Targeted remote synchronization
# =============================================================================


def test_targeted_push_supplies_every_object_targeted_pull_needs(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot push p/plan` sends what `pivot pull p/plan` fetches: the stage's outputs and the
    object its lock lists under `reads`. In a fresh clone the pull succeeds, the stage is
    current, and a rerun reads the pulled object."""
    root = _project(tmp_path / "source")
    env, _, bucket = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _helper_git(root, "add", "-A")
    _helper_git(root, "commit", "-qm", "record run")
    _ok(_pivot(root, "push", "p/plan", env=env))
    clone = _helper_clone(tmp_path, root, env, bucket)

    pulled = _pivot(clone, "pull", "p/plan", env=env)

    assert pulled.returncode == 0, pulled.stdout + pulled.stderr
    assert _helper_rows(clone) == ["taken: lemma_a"]
    assert _helper_cache_object(clone, snapshot).is_file(), "the read object should be pulled"
    assert _helper_status(clone, env) == ("cached", "unchanged")
    rerun = _pivot(clone, "repro", "--force", "--json", "p/plan", env=env)
    assert _helper_completed(rerun)["p/plan"][0] == "ran", rerun.stdout + rerun.stderr
    assert _helper_rows(clone) == ["taken: lemma_a"]


@pytest.mark.parametrize("command", ["push", "fetch", "pull"])
def test_sync_commands_reject_an_unknown_target(
    tmp_path: pathlib.Path, moto_services: dict[str, str], command: str
) -> None:
    """Each sync command rejects a target that is neither a stage nor a tracked file."""
    root = _project(tmp_path / command)
    env, _, _ = _helper_remote(root, moto_services["s3"])

    result = _pivot(root, command, "not-a-target", env=env)
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "not-a-target" in output
    assert "Fetched from" not in output


def test_push_fails_when_a_targeted_object_is_missing_locally(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Push of a tracked file whose object the cache lost and the remote lacks fails, naming
    the object, rather than counting it skipped."""
    root = _project(tmp_path / "source")
    env, _, _ = _helper_remote(root, moto_services["s3"])
    (root / "store").mkdir()
    (root / "store" / "snapshot.txt").write_text("taken: lemma_a\n")
    _ok(_pivot(root, "track", "store/snapshot.txt"))
    snapshot = xxhash.xxh64(b"taken: lemma_a\n").hexdigest()
    _helper_remove_object(root, snapshot)

    pushed = _pivot(root, "push", "store/snapshot.txt", env=env)

    assert pushed.returncode == 1, pushed.stdout + pushed.stderr
    assert snapshot in pushed.stdout + pushed.stderr
    assert "1 failed" in pushed.stdout, pushed.stdout


def test_status_remote_counts_objects_a_fresh_clone_can_pull(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Remote status counts, in a fresh clone, every object an untargeted pull downloads: the
    tracked snapshot the stage read and the stage's output."""
    root = _project(tmp_path / "source")
    env, _, bucket = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _ok(_pivot(root, "push", env=env))
    _helper_git(root, "add", "-A")
    _helper_git(root, "commit", "-qm", "record run")
    clone = _helper_clone(tmp_path, root, env, bucket)

    status = _pivot(clone, "status", "--remote", "--json", env=env)

    assert status.returncode == 0, status.stdout + status.stderr
    assert json.loads(status.stdout)["remote"]["pull_count"] == 2


def test_push_dry_run_counts_only_objects_a_push_would_transfer(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Push dry-run excludes objects already on the remote, as a following push does."""
    root = _project(tmp_path / "source")
    env, _, _ = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _ok(_pivot(root, "push", env=env))

    dry_run = _pivot(root, "push", "--dry-run", env=env)
    pushed = _pivot(root, "push", env=env)

    assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
    assert "Would push 0 file(s)" in dry_run.stdout
    assert "0 transferred" in pushed.stdout + pushed.stderr


def test_pull_dry_run_counts_the_files_of_a_listing_only_the_remote_holds(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """In a clone without a tracked directory's committed listing, the pull fetches the listing
    from the remote and then the files it names. The dry run counts both, as the pull does, also
    where no temporary directory can be made: it reads the listing into memory."""
    root = _project(tmp_path / "source")
    env, _, bucket = _helper_remote(root, moto_services["s3"])
    (root / "store").mkdir()
    (root / "store" / "a.txt").write_text("a\n")
    (root / "store" / "b.txt").write_text("b\n")
    _ok(_pivot(root, "track", "store"))
    _ok(_pivot(root, "push", "store", env=env))
    _helper_git(root, "add", "-A")
    _helper_git(root, "commit", "-qm", "track store")
    clone = _helper_clone(tmp_path, root, env, bucket)
    (clone / "store.pvt.listing").unlink()  # as if the listing was never committed
    not_a_directory = tmp_path / "unusable-tmpdir"
    not_a_directory.write_text("")

    dry_run = subprocess.run(
        [sys.executable, "-c", _UNUSABLE_TMPDIR_PROBE, str(not_a_directory)]
        + ["pull", "--dry-run", "store"],
        cwd=clone,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    pulled = _pivot(clone, "pull", "store", env=env)

    assert dry_run.returncode == 0, dry_run.stdout + dry_run.stderr
    assert "Would pull 3 file(s)" in dry_run.stdout, dry_run.stdout
    assert pulled.returncode == 0, pulled.stdout + pulled.stderr
    assert "3 transferred" in pulled.stdout, pulled.stdout


# A plain `pivot status` answers from local state. With the default retries (remote.retries 10,
# botocore's legacy backoff), asking a remote that refuses connections about a read object would
# take minutes; this bound is far above the seconds a local answer takes.
_STATUS_BUDGET_SECONDS = 60


def test_status_with_an_unreachable_remote_answers_promptly(tmp_path: pathlib.Path) -> None:
    """A stage's lock records an object the cache no longer holds, and the remote refuses
    connections (a laptop offline, a CI job without network credentials). Plain `pivot status`
    contacts no remote for read objects, as for outputs, and answers within a minute: the stage
    is stale because pivot has not seen the object on the remote."""
    env = _env(
        AWS_ENDPOINT_URL="http://127.0.0.1:9",
        AWS_ACCESS_KEY_ID="x",
        AWS_SECRET_ACCESS_KEY="x",
        AWS_DEFAULT_REGION="us-east-1",
    )
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", env=env))
    _helper_remove_object(root, snapshot)
    _ok(_pivot(root, "config", "set", "remotes.origin", "s3://unreachable/cache", env=env))

    try:
        proc = _pivot(root, "status", "--json", env=env, timeout=_STATUS_BUDGET_SECONDS)
    except subprocess.TimeoutExpired as error:
        raise AssertionError(
            f"`pivot status` gave no answer within {_STATUS_BUDGET_SECONDS} s with the remote "
            + "unreachable"
        ) from error

    (stage,) = json.loads(proc.stdout)["stages"]
    assert stage["status"] == "stale", stage
    assert snapshot in stage["reason"] and "remote 'origin'" in stage["reason"], stage


# =============================================================================
# The run cache and `pivot commit`
# =============================================================================


def test_a_run_cache_restore_records_what_the_restored_run_read(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path / "p")
    first = _helper_object(root, "taken: lemma_a\n")
    second = _helper_object(root, "taken: lemma_b\n")
    _helper_pin(root, first)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, second)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, first)

    proc = _pivot(root, "repro", "--json")

    assert _helper_completed(proc)["p/plan"] == ("cached", "local run cache"), proc.stdout
    assert _helper_lock_reads(root) == [first]
    assert _helper_rows(root) == ["taken: lemma_a"]


def test_the_run_cache_restores_nothing_whose_read_object_is_gone(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path / "p")
    first = _helper_object(root, "taken: lemma_a\n")
    second = _helper_object(root, "taken: lemma_b\n")
    _helper_pin(root, first)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, second)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, first)
    _helper_remove_object(root, first)

    repro = _pivot(root, "repro")

    out = repro.stdout + repro.stderr
    assert repro.returncode != 0, out
    assert f"Object {first} is not in the cache" in out, out
    assert _helper_lock_reads(root) == [second], "nothing should replace the lock"


def test_commit_after_a_no_commit_run_records_what_that_run_read(tmp_path: pathlib.Path) -> None:
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", "--no-commit"))
    assert not (root / _LOCK).exists()

    _ok(_pivot(root, "commit"))

    assert _helper_lock_reads(root) == [snapshot]
    assert _helper_status(root) == ("cached", "unchanged")


def test_commit_after_a_no_commit_run_the_run_cache_served_records_what_that_run_read(
    tmp_path: pathlib.Path,
) -> None:
    """A `--no-commit` run that the run cache serves records what the restored run read, so
    `pivot commit` writes it into the lock, as a committing restore does."""
    root = _project(tmp_path / "p")
    first = _helper_object(root, "taken: lemma_a\n")
    second = _helper_object(root, "taken: lemma_b\n")
    _helper_pin(root, first)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, second)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, first)
    proc = _pivot(root, "repro", "--no-commit", "--json")
    assert _helper_completed(proc)["p/plan"] == ("cached", "local run cache"), proc.stdout

    _ok(_pivot(root, "commit", "p/plan"))

    assert _helper_lock_reads(root) == [first]
    assert _helper_status(root) == ("cached", "unchanged")


def test_committing_a_stage_whose_outputs_are_unchanged_keeps_what_its_run_read(
    tmp_path: pathlib.Path,
) -> None:
    """`pivot commit <stage>` with no `--no-commit` run to record records the outputs on disk.
    When the lock already records those outputs from the same code, params and inputs, they came
    from the objects that lock lists, so its `reads` stay, in the lock and in the run-cache entry
    the commit files: a later restore from that entry still records them."""
    root = _project(tmp_path / "p")
    first = _helper_object(root, "taken: lemma_a\n")
    second = _helper_object(root, "taken: lemma_b\n")
    _helper_pin(root, first)
    _ok(_pivot(root, "repro"))

    _ok(_pivot(root, "commit", "p/plan"))

    assert _helper_lock_reads(root) == [first]
    _helper_pin(root, second)
    _ok(_pivot(root, "repro"))
    _helper_pin(root, first)
    proc = _pivot(root, "repro", "--json")
    assert _helper_completed(proc)["p/plan"] == ("cached", "local run cache"), proc.stdout
    assert _helper_lock_reads(root) == [first], "the entry the commit filed keeps the reads"


def test_committing_edited_outputs_records_no_reads(tmp_path: pathlib.Path) -> None:
    """Outputs edited by hand came from no read, so the commit that records them lists none."""
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro"))
    (root / _OUTPUT).unlink()  # it may be a link to the read-only cache object
    (root / _OUTPUT).write_text("rows:\n- edited by hand\n")

    _ok(_pivot(root, "commit", "p/plan"))

    assert _helper_lock_reads(root) is None


@pytest.mark.parametrize(
    ("edited", "kept"), [(False, True), (True, False)], ids=["same-output", "edited-output"]
)
def test_committing_over_a_lock_without_executable_bits_keeps_its_reads(
    tmp_path: pathlib.Path, edited: bool, kept: bool
) -> None:
    """The lock as Pivot 0.14.0 writes it: with `reads`, and no executable bit for any file. The
    commit that adds the bits keeps the list while the code, the params and the bytes of every
    input and output are the lock's. With the list gone, `pivot status` would call the stage
    cached while the object it read is gone."""
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro"))
    lock = yaml.safe_load((root / _LOCK).read_text())
    for entry in (*lock["deps"], *lock["outs"]):
        del entry["isexec"]
    (root / _LOCK).write_text(yaml.safe_dump(lock))
    if edited:
        (root / _OUTPUT).unlink()  # it may be a link to the read-only cache object
        (root / _OUTPUT).write_text("rows:\n- edited by hand\n")

    _ok(_pivot(root, "commit", "p/plan"))

    written = yaml.safe_load((root / _LOCK).read_text())
    assert [entry["isexec"] for entry in (*written["deps"], *written["outs"])] == [False, False]
    assert _helper_lock_reads(root) == ([snapshot] if kept else None)
    _helper_remove_object(root, snapshot)
    assert (_helper_status(root)[0] == "cached") is not kept


_COUNTING_PIPELINE = """\
import pivot
from pivot import Pipeline, stage


@stage
def plan(pin: str) -> dict:
    return {"count": len([pivot.read_by_hash(h).read_bytes() for h in pin.split()])}


with Pipeline("p") as pipeline:
    plan(pipeline.input("counted.pin", t=str))
"""


def test_committing_unchanged_outputs_after_the_pin_changed_records_no_reads(
    tmp_path: pathlib.Path,
) -> None:
    """The pin moved from A to B, and the stage's output does not depend on which object it reads,
    so its bytes are the same. The lock's `reads` name what a run with pin A read; nothing read B.
    Carrying `[A]` into a lock that records pin B would make status check A, and call the stage
    cached while B is gone. So the commit records no `reads`, and only a fresh run (or a matching
    `--no-commit` record) records what this pin's run reads."""
    root = _project(tmp_path / "p")
    (root / "pipeline.py").write_text(_COUNTING_PIPELINE)
    first = _helper_object(root, "taken: lemma_a\n")
    second = _helper_object(root, "taken: lemma_b\n")
    _helper_pin(root, first)
    _ok(_pivot(root, "repro"))
    assert _helper_lock_reads(root) == [first]
    output = (root / _OUTPUT).read_bytes()
    _helper_pin(root, second)

    _ok(_pivot(root, "commit", "p/plan"))

    assert (root / _OUTPUT).read_bytes() == output, "the output should not depend on the object"
    assert _helper_lock_reads(root) is None


def test_an_object_a_no_commit_run_fetched_counts_as_on_the_remote(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """A `--no-commit` run's read records what it fetched in the remote index, as a committed
    run's does: the remote holds the object whether or not the outputs are committed. So once
    `pivot commit` records the run and the cache loses the object, the stage is still cached."""
    root = _project(tmp_path / "p")
    env, s3, bucket = _helper_remote(root, moto_services["s3"])
    snapshot = _helper_put_remote(s3, bucket, b"taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro", "--no-commit", env=env))
    _ok(_pivot(root, "commit", env=env))
    _helper_remove_object(root, snapshot)

    assert _helper_lock_reads(root) == [snapshot]
    assert _helper_status(root, env) == ("cached", "unchanged")


# =============================================================================
# A team that mixes this pivot with 0.6.3
# =============================================================================


def _released(version: str) -> list[str]:
    uv = os.environ.get("PIVOT_TEST_UV") or shutil.which("uv")
    assert uv is not None, "this test runs released pivots with `uv tool run`"
    return [uv, "tool", "run", "--quiet", "--from", f"pivot=={version}", "pivot"]


def _helper_run(cwd: pathlib.Path, argv: list[str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*argv, *args], cwd=cwd, env=_env(), capture_output=True, text=True, timeout=600
    )


def test_pivot_0_6_3_reads_a_lock_that_records_reads_and_reruns_nothing(
    tmp_path: pathlib.Path,
) -> None:
    root = _project(tmp_path / "p")
    snapshot = _helper_object(root, "taken: lemma_a\n")
    _helper_pin(root, snapshot)
    _ok(_pivot(root, "repro"))
    written = (root / _LOCK).read_bytes()
    old = _released("0.6.3")

    status = _helper_run(root, old, "status", "--json")
    explain = _helper_run(root, old, "status", "--explain", "--json")
    repro = _helper_run(root, old, "repro")

    assert status.returncode == 0, status.stdout + status.stderr
    (stage,) = json.loads(status.stdout)["stages"]
    assert stage["status"] == "cached", stage
    assert explain.returncode == 0, explain.stdout + explain.stderr
    (explained,) = json.loads(explain.stdout)["stages"]
    assert explained["will_run"] is False, explained
    assert repro.returncode == 0, repro.stdout + repro.stderr
    assert (root / _LOCK).read_bytes() == written, "0.6.3 should leave the lock as it was"


def test_this_pivot_runs_a_lock_pivot_0_6_3_wrote_once_then_caches_it(
    tmp_path: pathlib.Path,
) -> None:
    """Pivot 0.6.3's lock records the pin, a single file, with no executable bit. This pivot runs
    `p/plan` once, with the reason that names a lock written before Pivot recorded executable
    bits, and the lock it writes records the pin's bit (``isexec: false``); the next `pivot
    repro` and `pivot status` find the stage cached."""
    root = _project(tmp_path / "p")
    _helper_pin(root, "0123456789abcdef")
    plain = _PIPELINE.replace(
        "pivot.read_by_hash(content_hash).read_text().strip()", "content_hash"
    )
    (root / "pipeline.py").write_text(plain)
    _ok(_helper_run(root, _released("0.6.3"), "repro"))
    pin_hash = xxhash.xxh64((root / _PIN).read_bytes()).hexdigest()

    first = _pivot(root, "repro", "--json")
    deps = yaml.safe_load((root / _LOCK).read_text())["deps"]
    second = _pivot(root, "repro", "--json")

    assert _helper_completed(first)["p/plan"] == (
        "ran",
        "Lock written before Pivot recorded executable bits",
    ), first.stdout + first.stderr
    assert {entry["hash"]: entry.get("isexec") for entry in deps} == {pin_hash: False}, deps
    assert _helper_completed(second)["p/plan"][0] == "cached", second.stdout + second.stderr
    assert _helper_status(root) == ("cached", "unchanged")


# `plan` imports a module its fingerprint does not cover only when its pin names two objects.
_MARKED_BY_PIN_PIPELINE = """\
import pivot
from pivot import Pipeline, stage


@stage
def plan(pin: str) -> dict:
    hashes = pin.split()
    if len(hashes) > 1:
        exec("import helpers.lib", {})
    return {"rows": [pivot.read_by_hash(hashes[0]).read_text().strip()], "n": len(hashes)}


with Pipeline("p") as pipeline:
    plan(pipeline.input("counted.pin", t=str))
"""


def test_a_hand_commit_keeps_the_locks_reads_when_a_left_record_adds_a_mark(
    tmp_path: pathlib.Path,
) -> None:
    """A `--no-commit` run on another pin imports a module the fingerprint does not cover; back on
    the first pin, a run skips the stage from its lock and leaves that record. `pivot commit` then
    records the lock's outputs with the record's mark (the same static code), and keeps the
    objects the lock records its run read, so `pivot gc` still keeps them."""
    root = _project(tmp_path / "project")
    (root / "pipeline.py").write_text(_MARKED_BY_PIN_PIPELINE)
    (root / "helpers").mkdir()
    (root / "helpers" / "__init__.py").write_text("")
    (root / "helpers" / "lib.py").write_text("VALUE = 1\n")
    content_hash = _helper_object(root, "alpha\n")
    _helper_pin(root, content_hash)
    _ok(_pivot(root, "repro"))
    assert _helper_lock_reads(root) == [content_hash]
    _helper_pin(root, content_hash, "second")
    flagged = _ok(_pivot(root, "repro", "--no-commit"))
    assert "its fingerprint does not cover" in " ".join(flagged.split()), flagged
    _helper_pin(root, content_hash)
    skipped = _pivot(root, "repro", "--json")
    _ = _ok(skipped)
    assert _helper_completed(skipped)["p/plan"][0] == "cached", skipped.stdout

    committed = _ok(_pivot(root, "commit"))

    assert "Committed 1 stage(s)" in committed, committed
    lock = yaml.safe_load((root / _LOCK).read_text())
    assert any(key.startswith("uncovered-import:") for key in lock["code_manifest"]), lock
    assert _helper_lock_reads(root) == [content_hash]
