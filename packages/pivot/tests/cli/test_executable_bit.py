"""A single file's executable bit, the owner's (``stat.S_IXUSR``), is part of its identity: in
the lock entry of a stage input or output, in a tracked file's ``.pvt``, in a run-cache row's
output entry, and in the local run-cache key and the key of a row on a remote. A change of that
bit alone makes a stage stale, so no lock, local row or remote row of the other bit settles it; a
restore gives a file the bit its record holds; and a change of the group or other bits changes
nothing. A lock, a ``.pvt``, a local row or a remote row an older Pivot wrote holds no bit, so it
never counts as current for a file that is executable now. Under a checkout mode order with no
``copy``, a file that needs another bit than its cache object has (an object downloaded from a
remote has none) is not linked to it: Pivot refuses with ``CacheModeCollisionError``, naming the
file, and a refused restore leaves the workspace path as it stood. The leave-out dry run (`pivot
repro --all --keep-going --checkout-missing --dry-run`) predicts that refusal for a missing
tracked file, alone or a directory's member, as the run meets it, and predicts the restore where
the checkout mode order or the object gives the file its bit.

Each test drives the installed ``pivot`` (``helpers.run_pivot``) as a user does, on the projects
and clones of ``tests/cli/test_shared_run_cache.py``. A test with a remote runs on the moto server
(``s3``) and on fake-gcs-server (``gcs``, which needs Docker: skipped without it, run in CI). The
tests of records an older Pivot wrote run Pivot 0.14.0 from PyPI, as
``tests/cli/test_format_compatibility.py`` runs older releases, and need uv (``PIVOT_TEST_UV``)
and network access; the one that pushes a row runs 0.14.0 with its ``s3`` or ``gcs`` extra, one
environment per extra.
"""

from __future__ import annotations

import collections
import functools
import json
import os
import pathlib
import shutil
import stat
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest
import yaml

from pivot.remote import keys
from pivot.storage import cache, state, track, workspace
from tests import buckets, helpers
from tests.cli import test_format_compatibility as compat
from tests.cli import test_shared_run_cache as shared

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Mapping

# The remote of a test that takes it: a moto bucket (``s3``), then a fake-gcs-server bucket
# (``gcs``), as the shared run-cache tests make them
remote = shared.remote

# p/make reads the input tool.sh and writes, as its one output, tool.sh's text upper-cased with
# the mode mode.txt holds (octal); p/read and p/size each read that output. Each stage appends its
# name to a log outside every clone, so a test sees which stages ran.
_PIPELINE = """\
import pathlib
import tempfile

from pivot import Pipeline, stage

_LOG = {log!r}


def _log_run(name: str) -> None:
    with open(_LOG, "a") as log:
        log.write(name + "\\n")


@stage
def make(tool: pathlib.Path, mode: str) -> pathlib.Path:
    _log_run("p/make")
    out = pathlib.Path(tempfile.mkdtemp()) / "run.sh"
    out.write_text(tool.read_text().upper())
    out.chmod(int(mode, 8))
    return out


@stage
def read(script: pathlib.Path) -> str:
    _log_run("p/read")
    return script.read_text().lower()


@stage
def size(script: pathlib.Path) -> str:
    _log_run("p/size")
    return str(len(script.read_bytes()))


with Pipeline("p") as pipeline:
    made = make(pipeline.input("tool.sh", t=pathlib.Path), pipeline.input("mode.txt", t=str))
    read(made)
    size(made)
"""
_STAGES = ("p/make", "p/read", "p/size")
_TOOL = pathlib.Path("data/raw/tool.sh")
_MODE = pathlib.Path("data/raw/mode.txt")
_TOOL_TEXT = "#!/bin/sh\necho tool\n"
_FILES = {str(_TOOL): _TOOL_TEXT, str(_MODE): "755\n"}
# p/make's output, as Pivot names a `pathlib.Path` output
_SCRIPT = pathlib.Path("data/p/make.dat")
# The tracked file of the tests that track one, at the project root, and its .pvt
_NOTES = pathlib.Path("notes.sh")
_NOTES_PVT = pathlib.Path("notes.sh.pvt")
# The reason a lock written before Pivot recorded executable bits gives, when nothing else differs
_NO_BITS_REASON = "Lock written before Pivot recorded executable bits"
_DEFAULT_ORDER = "hardlink,symlink,copy"
_GROUP_AND_OTHER_EXECUTE = stat.S_IXGRP | stat.S_IXOTH

# p/tree writes a directory of a.sh, with the mode mode.txt holds, and b.sh, executable; p/first
# reads a.sh and p/second reads b.sh, each by its member handle, and p/each is mapped over the
# directory, one instance per file (p/each@a, p/each@b).
_MEMBERS_PIPELINE = """\
import pathlib
import tempfile
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree(mode: str) -> Annotated[dict[str, pathlib.Path], directory]:
    scratch = pathlib.Path(tempfile.mkdtemp())
    (scratch / "a.sh").write_text("echo a\\n")
    (scratch / "a.sh").chmod(int(mode, 8))
    (scratch / "b.sh").write_text("echo b\\n")
    (scratch / "b.sh").chmod(0o755)
    return {{"a.sh": scratch / "a.sh", "b.sh": scratch / "b.sh"}}


@stage
def first(member: pathlib.Path) -> str:
    return member.read_text()


@stage
def second(member: pathlib.Path) -> str:
    return member.read_text()


@stage
def each(member: pathlib.Path) -> str:
    return member.read_text()


with Pipeline("p") as pipeline:
    made = tree(pipeline.input("mode.txt", t=str))
    first(made["a.sh"])
    second(made["b.sh"])
    each(pipeline.map(made))
"""
_MEMBER_STAGES = ("p/tree", "p/first", "p/second", "p/each@a", "p/each@b")

# p/first writes an executable file; p/second, which runs after it, writes the same bytes without
# the executable bit, so both outputs name one cache object.
_SAME_BYTES_PIPELINE = """\
import pathlib
import tempfile

from pivot import Pipeline, stage


@stage
def first() -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp()) / "run.sh"
    out.write_text("#!/bin/sh\\necho same\\n")
    out.chmod(0o755)
    return out


@stage
def second(script: pathlib.Path) -> pathlib.Path:
    out = pathlib.Path(tempfile.mkdtemp()) / "run.sh"
    out.write_bytes(script.read_bytes())
    out.chmod(0o644)
    return out


with Pipeline("p") as pipeline:
    second(first())
"""


# =============================================================================
# Projects, and what they hold
# =============================================================================


def _local_project(
    tmp_path: pathlib.Path, pipeline: str = _PIPELINE, files: Mapping[str, str] = _FILES
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A committed project with no remote (``shared._project``): ``pipeline``, given the stage
    log's path, and ``files``. Returns its root, the home its commands run with and the log."""
    log = tmp_path / "stage-runs.log"
    root, home = shared._project(tmp_path, None, pipeline.format(log=str(log)), files)
    return root, home, log


def _made(tmp_path: pathlib.Path, on: buckets.Remote) -> shared._Clones:
    """The project of ``_PIPELINE``, committed with the remote ``on`` and cloned twice
    (``shared._clones``)."""
    return shared._clones(
        tmp_path, on, _PIPELINE.format(log=str(tmp_path / "stage-runs.log")), _FILES
    )


def _commit(clone: pathlib.Path, home: pathlib.Path) -> None:
    """Commit everything in ``clone`` that git does not ignore, its locks and config included."""
    helpers.ok(helpers.run_cli(clone, home, "git", "add", "-A"))
    helpers.ok(
        helpers.run_cli(
            clone,
            home,
            "git",
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "run",
        )
    )


def _status(
    clone: pathlib.Path, home: pathlib.Path, *args: str, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """What `pivot status --json` with ``args`` in ``clone``, which must exit 0, reports."""
    proc = helpers.run_pivot(clone, home, "status", "--json", *args, extra_env=env)
    helpers.ok(proc)
    return json.loads(proc.stdout)


def _stage_rows(status: dict[str, Any]) -> dict[str, tuple[object, object]]:
    """The status and reason of each stage a `pivot status --json` report names, by stage."""
    return {str(row["name"]): (row["status"], row["reason"]) for row in status["stages"]}


def _write_notes(root: pathlib.Path, mode: int) -> pathlib.Path:
    """Write the file a test tracks, with ``mode``; returns its path."""
    notes = root / _NOTES
    notes.write_text("#!/bin/sh\necho notes\n")
    notes.chmod(mode)
    return notes


def _pvt(root: pathlib.Path) -> object:
    """The ``.pvt`` of the tracked file in ``root``, parsed."""
    return yaml.safe_load((root / _NOTES_PVT).read_text())


def _tracked_record(path: pathlib.Path, isexec: bool) -> dict[str, object]:
    """The ``.pvt`` `pivot track` writes for the file at ``path`` when its owner execute bit is
    ``isexec``."""
    return {
        "path": path.name,
        "hash": cache.hash_file(path)[0],
        "size": path.stat().st_size,
        "isexec": isexec,
    }


def _lock_bits(clone: pathlib.Path, stage: str) -> dict[str, dict[object, object]]:
    """The ``isexec`` each single-file entry of the lock file of ``stage`` in ``clone`` holds
    (None where it holds none), by entry: a dependency by its producer and key, an output by its
    path. A directory's entry (``listing``) is left out."""
    document = yaml.safe_load(shared._stage_lock_path(clone, stage).read_text())
    entries = document.get("records", document)
    return {
        "deps": {
            (entry["producer"], entry["key"]): entry.get("isexec")
            for entry in entries["deps"]
            if "listing" not in entry
        },
        "outs": {
            entry["path"]: entry.get("isexec")
            for entry in entries["outs"]
            if "listing" not in entry
        },
    }


def _row_bits(rows: Mapping[str, dict[str, Any]]) -> dict[str, dict[object, object]]:
    """The ``isexec`` each single-file output entry of each run-cache row of ``rows`` holds (None
    where it holds none), by the entry's path, by row."""
    return {
        name: {
            entry["path"]: entry.get("isexec")
            for entry in row["output_hashes"]
            if "nfiles" not in entry
        }
        for name, row in rows.items()
    }


def _owner_exec(path: pathlib.Path) -> bool:
    """Whether the file at ``path`` (symlinks followed) has its owner execute bit."""
    return bool(path.stat().st_mode & stat.S_IXUSR)


def _masked_mode(path: pathlib.Path, mask: int) -> int | None:
    """The permission bits of the file at ``path`` (symlinks followed) that ``mask`` keeps, or
    None when no file is there."""
    return stat.S_IMODE(path.stat().st_mode) & mask if path.exists() else None


def _entry(path: pathlib.Path) -> tuple[int, int, bytes] | None:
    """What stands at ``path``, a symlink not followed: its file type, its permission bits and,
    for a regular file, its bytes; None for no entry at all."""
    if not os.path.lexists(path):
        return None
    found = path.lstat()
    held = path.read_bytes() if stat.S_ISREG(found.st_mode) else b""
    return stat.S_IFMT(found.st_mode), stat.S_IMODE(found.st_mode), held


def _refusals(output: str, relpath: pathlib.Path, needs: bool) -> list[str]:
    """Each line of ``output`` in which ``CacheModeCollisionError`` refuses to link the file at
    ``relpath`` (relative to its project) to a cache object whose executable bit is not the one
    the file needs (``needs``)."""
    return [
        line
        for line in output.splitlines()
        if "Cache object " in line and f"{relpath} needs isexec={needs}" in line
    ]


# =============================================================================
# Every record of a single file holds its bit
# =============================================================================


def _s3_rows(bucket: buckets.S3Bucket) -> dict[str, bytes]:
    """Every run-cache row of the moto bucket ``bucket``, by object name."""
    prefix = f"{shared._PREFIX}ac/"
    return {key: shared._bucket_read(bucket, key) for key in shared._bucket_keys(bucket, prefix)}


def _s3_remote(
    request: pytest.FixtureRequest,
) -> tuple[buckets.Remote, Callable[[], dict[str, bytes]]]:
    """A moto bucket as the remote, and what reads its run-cache rows."""
    bucket = buckets.s3_bucket(request.getfixturevalue("moto_services")["s3"])
    return bucket.remote, functools.partial(_s3_rows, bucket)


def _gcs_remote(
    request: pytest.FixtureRequest,
) -> tuple[buckets.Remote, Callable[[], dict[str, bytes]]]:
    """A fake-gcs-server bucket as the remote (skipped without Docker), and what reads its
    run-cache rows."""
    on = shared._remote_for(request, "gcs")
    return on, functools.partial(shared._gcs_rows, request.getfixturevalue("gcs_bucket"))


@pytest.mark.parametrize(
    "opened", [pytest.param(_s3_remote, id="s3"), pytest.param(_gcs_remote, id="gcs")]
)
def test_every_record_of_a_single_file_holds_its_bit(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    opened: Callable[
        [pytest.FixtureRequest], tuple[buckets.Remote, Callable[[], dict[str, bytes]]]
    ],
) -> None:
    """A project whose input tool.sh is executable, whose p/make writes an executable output,
    with an executable tracked file, a `--no-commit` run of p/read and pushed rows. Each lock's
    single-file entries, the ``.pvt``, each local run-cache row's file output entry, the
    ``nocommit:`` record's bit maps and each remote row's file output entry hold the bit of the
    file they name. Then tool.sh loses its owner execute bit alone: p/make's run files its row at
    another local key and pushes it at another remote key, beside the rows it filed before."""
    on, remote_rows = opened(request)
    made = _made(tmp_path, on)
    root = made.a
    (root / _TOOL).chmod(0o755)
    notes = _write_notes(root, 0o755)
    first = helpers.run_pivot(root, made.home, "repro", "--jsonl", "p/size", extra_env=on.env)
    helpers.ok(first)
    run_keys = helpers.run_keys(first.stdout)
    helpers.ok(
        helpers.run_pivot(root, made.home, "repro", "--no-commit", "p/read", extra_env=on.env)
    )
    helpers.ok(helpers.run_pivot(root, made.home, "track", str(_NOTES)))
    shared._push(root, made, on.env, "--remote-run-cache")
    local_keys = {stage: run_keys[stage][:16] for stage in ("p/make", "p/size")}
    remote_keys = {
        stage: keys.run_cache_key(shared._PREFIX, stage, run_keys[stage])
        for stage in ("p/make", "p/size")
    }

    assert {stage: _lock_bits(root, stage) for stage in ("p/make", "p/size")} == {
        "p/make": {
            "deps": {("mode.txt", None): False, ("tool.sh", None): True},
            "outs": {str(_SCRIPT): True},
        },
        "p/size": {"deps": {("p/make", None): True}, "outs": {"data/p/size.txt": False}},
    }
    assert _pvt(root) == _tracked_record(notes, True)
    assert _row_bits(shared._rows(root)) == {
        f"p/make:{local_keys['p/make']}": {"p/make": True},
        f"p/size:{local_keys['p/size']}": {"p/size": False},
    }
    with state.StateDB(root / ".pivot", readonly=True) as db:
        record = db.get_no_commit_record("p/read")
    assert record is not None, "the --no-commit run of p/read left no record"
    assert (record.get("dep_isexec"), record.get("output_isexec")) == (
        {"p/make": True},
        {"p/read": False},
    ), record
    pushed = {name: json.loads(body) for name, body in remote_rows().items()}
    assert _row_bits(pushed) == {
        remote_keys["p/make"]: {"p/make": True},
        remote_keys["p/size"]: {"p/size": False},
    }

    (root / _TOOL).chmod(0o644)
    flipped = helpers.run_pivot(root, made.home, "repro", "--jsonl", "p/make", extra_env=on.env)
    helpers.ok(flipped)
    flipped_key = helpers.run_keys(flipped.stdout)["p/make"]
    shared._push(root, made, on.env, "--remote-run-cache", "p/make")
    flipped_local = flipped_key[:16]
    flipped_remote = keys.run_cache_key(shared._PREFIX, "p/make", flipped_key)

    assert flipped_local != local_keys["p/make"], "the local key does not hold the input's bit"
    assert flipped_remote != remote_keys["p/make"], "the remote key does not hold the input's bit"
    assert sorted(shared._rows(root)) == sorted(
        [
            f"p/make:{local_keys['p/make']}",
            f"p/make:{flipped_local}",
            f"p/size:{local_keys['p/size']}",
        ]
    )
    assert sorted(remote_rows()) == sorted(
        [remote_keys["p/make"], flipped_remote, remote_keys["p/size"]]
    )


# =============================================================================
# A stage input's bit
# =============================================================================


@pytest.mark.parametrize(
    ("before", "after"),
    [pytest.param(0o644, 0o755, id="0644-to-0755"), pytest.param(0o755, 0o644, id="0755-to-0644")],
)
def test_an_input_mode_change_reruns_its_stage(
    tmp_path: pathlib.Path, before: int, after: int
) -> None:
    """tool.sh, p/make's input, changes its owner execute bit alone, its bytes the same, while
    the hash cache holds its hash (a `pivot status` read it after the run). `pivot status
    --json` names p/make stale with `Input dependencies changed`, and `pivot repro --jsonl` runs
    it. Each direction runs in a project of its own, so no run-cache row of the other mode
    exists."""
    root, home, log = _local_project(tmp_path)
    (root / _TOOL).chmod(before)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    assert _stage_rows(_status(root, home))["p/make"][0] == "cached"
    (root / _TOOL).chmod(after)

    stale = _stage_rows(_status(root, home))
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)

    assert stale["p/make"] == ("stale", "Input dependencies changed"), stale
    assert shared._outcomes(ran.stdout)["p/make"] == ("ran", "Input dependencies changed"), (
        ran.stdout
    )
    assert collections.Counter(shared._ran(log))["p/make"] == 2


@pytest.mark.parametrize(
    ("a_mode", "b_mode"),
    [pytest.param(0o644, 0o755, id="0644-to-0755"), pytest.param(0o755, 0o644, id="0755-to-0644")],
)
def test_a_shared_row_of_another_input_mode_is_not_restored(
    tmp_path: pathlib.Path, remote: buckets.Remote, a_mode: int, b_mode: int
) -> None:
    """Clone A runs the project with tool.sh of one owner execute bit and pushes its rows; clone
    B's tool.sh has the same bytes and the other bit. `pivot status --remote-run-cache --json` in
    clone B predicts that p/make runs, and `pivot repro --remote-run-cache --jsonl` runs it: it is
    not restored from clone A's row."""
    made = _made(tmp_path, remote)
    (made.a / _TOOL).chmod(a_mode)
    shared._run_and_push(made, remote)
    (made.b / _TOOL).chmod(b_mode)

    predicted = _status(made.b, made.home, "--remote-run-cache", env=remote.env)
    ran = shared._repro(made.b, made, remote, "--remote-run-cache")

    rows = {str(row["name"]): row for row in predicted["stages"]}
    assert shared._predicted(rows["p/make"]) == shared._RUNS, predicted
    assert shared._outcomes(ran.stdout)["p/make"] == ("ran", "No previous run"), ran.stdout
    assert collections.Counter(shared._ran(made.log))["p/make"] == 2, "clone B ran p/make"


def test_an_unchanged_owner_bit_keeps_the_stage_cached_and_restores_the_row(
    tmp_path: pathlib.Path, remote: buckets.Remote
) -> None:
    """Clone A runs under umask 0002 with tool.sh 0674, clone B under umask 0022 with tool.sh
    0641: the same bytes and owner bits, other group and other bits. Each stage has the same
    local and remote run keys in both clones, a second run in clone A finds each stage cached by
    its lock, and clone B restores each from clone A's row with no run."""
    made = _made(tmp_path, remote)
    with helpers.umask(0o002):
        (made.a / _TOOL).chmod(0o674)
        a_keys = shared._run_and_push(made, remote)
        again = shared._repro(made.a, made, remote)
    with helpers.umask(0o022):
        (made.b / _TOOL).chmod(0o641)
        restored = shared._repro(made.b, made, remote, "--remote-run-cache")

    assert {
        stage: shared._observed(outcome)
        for stage, outcome in shared._outcomes(again.stdout).items()
    } == dict.fromkeys(_STAGES, shared._LOCK), again.stdout
    assert shared._outcomes(restored.stdout) == dict.fromkeys(_STAGES, shared._REMOTE_HIT), (
        restored.stdout
    )
    assert collections.Counter(shared._ran(made.log)) == collections.Counter(_STAGES)
    assert helpers.run_keys(restored.stdout) == a_keys, restored.stdout


def test_a_symlinked_input_takes_its_targets_bit(tmp_path: pathlib.Path) -> None:
    """tool.sh is a symlink to vendor/tool.sh. A `chmod` of the target that sets its owner
    execute bit makes p/make stale (`pivot status --json`, `Input dependencies changed`), and
    `pivot repro --jsonl` runs it."""
    files = {str(_MODE): "755\n", "vendor/tool.sh": _TOOL_TEXT}
    root, home, log = _local_project(tmp_path, files=files)
    (root / _TOOL).symlink_to(pathlib.Path("..", "..", "vendor", "tool.sh"))
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    assert _stage_rows(_status(root, home))["p/make"][0] == "cached"
    (root / "vendor" / "tool.sh").chmod(0o755)

    stale = _stage_rows(_status(root, home))
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)

    assert stale["p/make"] == ("stale", "Input dependencies changed"), stale
    assert shared._outcomes(ran.stdout)["p/make"] == ("ran", "Input dependencies changed"), (
        ran.stdout
    )
    assert collections.Counter(shared._ran(log))["p/make"] == 2


def test_group_or_other_execute_bits_change_nothing(tmp_path: pathlib.Path) -> None:
    """Only the group and other execute bits change, on the input tool.sh, on p/make's output
    and on a tracked file. `pivot status --json` names every stage cached and the tracked file
    clean, `pivot repro --jsonl` runs no stage, and a forced run, which records each input as it
    is now, gives each stage the run key (``run_history.stage_run_key``) it had before."""
    root, home, log = _local_project(tmp_path)
    notes = _write_notes(root, 0o644)
    helpers.ok(helpers.run_pivot(root, home, "track", str(_NOTES)))
    first = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(first)
    for path in (root / _TOOL, root / _SCRIPT, notes):
        path.chmod(stat.S_IMODE(path.stat().st_mode) ^ _GROUP_AND_OTHER_EXECUTE)

    status = _status(root, home)
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)
    forced = helpers.run_pivot(root, home, "repro", "--force", "--jsonl")
    helpers.ok(forced)

    assert {stage: row[0] for stage, row in _stage_rows(status).items()} == dict.fromkeys(
        _STAGES, "cached"
    ), status
    assert status["tracked_files"] == [
        {"path": str(_NOTES), "status": "clean", "size": notes.stat().st_size}
    ]
    assert helpers.stage_statuses(ran.stdout) == dict.fromkeys(_STAGES, "cached"), ran.stdout
    assert collections.Counter(shared._ran(log)) == collections.Counter(dict.fromkeys(_STAGES, 2))
    assert helpers.run_keys(forced.stdout) == helpers.run_keys(first.stdout), forced.stdout


# =============================================================================
# A stage output's bit
# =============================================================================


def _repro_after_removal(
    made: shared._Clones, on: buckets.Remote
) -> tuple[pathlib.Path, subprocess.CompletedProcess[str]]:
    """Clone A loses p/make's output; `pivot repro --jsonl` restores it."""
    path = made.a / _SCRIPT
    path.unlink()
    return path, helpers.run_pivot(made.a, made.home, "repro", "--jsonl", extra_env=on.env)


def _checkout_force(
    made: shared._Clones, on: buckets.Remote
) -> tuple[pathlib.Path, subprocess.CompletedProcess[str]]:
    """Clone A's output of p/make is replaced with other bytes; `pivot checkout --force` of its
    path restores it."""
    path = made.a / _SCRIPT
    path.unlink()
    path.write_text("edited\n")
    return path, helpers.run_pivot(
        made.a, made.home, "checkout", "--force", str(_SCRIPT), extra_env=on.env
    )


def _cold_pull(
    made: shared._Clones, on: buckets.Remote
) -> tuple[pathlib.Path, subprocess.CompletedProcess[str]]:
    """Clone A commits its locks and config; `pivot pull` in a fresh clone of that commit, whose
    cache is empty and which has no output, restores the output from its downloaded object."""
    _commit(made.a, made.home)
    cold = shared._another_clone(made, "cold")
    return cold / _SCRIPT, helpers.run_pivot(cold, made.home, "pull", extra_env=on.env)


def _shared_row(
    made: shared._Clones, on: buckets.Remote
) -> tuple[pathlib.Path, subprocess.CompletedProcess[str]]:
    """Clone B, with no lock, cache or output, restores p/make from clone A's row."""
    return made.b / _SCRIPT, helpers.run_pivot(
        made.b, made.home, "repro", "--jsonl", "--remote-run-cache", extra_env=on.env
    )


# What a restore gives: its exit code, the permission bits of the restored file that the case's
# mask keeps (None for no file), and whether it refused to link the file to an object without the
# executable bit
_BIT_RESTORED = (0, stat.S_IXUSR, False)
_RESTORED_0755 = (0, 0o755, False)
_REFUSED = (1, None, True)


@pytest.mark.parametrize(
    ("order", "restore", "mask", "expected"),
    [
        pytest.param(
            _DEFAULT_ORDER, _repro_after_removal, stat.S_IXUSR, _BIT_RESTORED, id="default-repro"
        ),
        pytest.param(
            _DEFAULT_ORDER, _checkout_force, stat.S_IXUSR, _BIT_RESTORED, id="default-checkout"
        ),
        pytest.param(_DEFAULT_ORDER, _cold_pull, stat.S_IXUSR, _BIT_RESTORED, id="default-pull"),
        pytest.param(
            _DEFAULT_ORDER, _shared_row, stat.S_IXUSR, _BIT_RESTORED, id="default-shared-row"
        ),
        pytest.param("copy", _repro_after_removal, 0o777, _RESTORED_0755, id="copy-repro"),
        pytest.param("copy", _checkout_force, 0o777, _RESTORED_0755, id="copy-checkout"),
        pytest.param("copy", _cold_pull, 0o777, _RESTORED_0755, id="copy-pull"),
        pytest.param("copy", _shared_row, 0o777, _RESTORED_0755, id="copy-shared-row"),
        pytest.param(
            "symlink", _repro_after_removal, stat.S_IXUSR, _BIT_RESTORED, id="symlink-repro"
        ),
        pytest.param(
            "symlink", _checkout_force, stat.S_IXUSR, _BIT_RESTORED, id="symlink-checkout"
        ),
        pytest.param("symlink", _cold_pull, stat.S_IXUSR, _REFUSED, id="symlink-pull"),
    ],
)
def test_an_executable_output_keeps_its_bit(
    tmp_path: pathlib.Path,
    remote: buckets.Remote,
    order: str,
    restore: Callable[
        [shared._Clones, buckets.Remote], tuple[pathlib.Path, subprocess.CompletedProcess[str]]
    ],
    mask: int,
    expected: tuple[int, int | None, bool],
) -> None:
    """p/make writes its output with mode 0755, under the checkout mode order ``order``. Right
    after the run the workspace file has its owner execute bit (mode 0755 under ``copy``) and
    the lock's entry records ``isexec: true``. Each restore then gives the file the bit: from the
    local cache, which holds the object published executable, by a `pivot repro` after the
    file's removal and by `pivot checkout --force`; and from an object downloaded from the remote,
    which has no executable bit, by a cold-cache `pivot pull` and by a restore from clone A's row,
    copying it. Under ``symlink`` alone, the cold-cache pull cannot link the file to that object:
    it refuses with ``CacheModeCollisionError``, naming the file, and writes no file."""
    made = _made(tmp_path, remote)
    for clone in (made.a, made.b):
        helpers.ok(
            helpers.run_pivot(clone, made.home, "config", "set", "cache.checkout_mode", order)
        )
    shared._run_and_push(made, remote)

    assert _masked_mode(made.a / _SCRIPT, mask) == 0o755 & mask
    assert _lock_bits(made.a, "p/make")["outs"] == {str(_SCRIPT): True}

    path, proc = restore(made, remote)

    out = proc.stdout + proc.stderr
    restored = (proc.returncode, _masked_mode(path, mask), bool(_refusals(out, _SCRIPT, True)))
    assert restored == expected, out


def test_an_output_written_with_another_bit_reruns_its_readers(tmp_path: pathlib.Path) -> None:
    """p/make writes its output executable; then, its mode input changed, it writes the same
    bytes with mode 0644. The lock's entry records ``isexec: false``, and p/read and p/size, which
    read the output, run (`Input dependencies changed`)."""
    root, home, _ = _local_project(tmp_path)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    written = (root / _SCRIPT).read_bytes()
    (root / _MODE).write_text("644\n")

    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)

    assert shared._outcomes(ran.stdout) == dict.fromkeys(
        _STAGES, ("ran", "Input dependencies changed")
    ), ran.stdout
    assert (root / _SCRIPT).read_bytes() == written
    assert _lock_bits(root, "p/make")["outs"] == {str(_SCRIPT): False}


def test_a_hand_chmod_of_an_output_is_restored_and_its_readers_stay_cached(
    tmp_path: pathlib.Path,
) -> None:
    """A person clears the owner execute bit of p/make's output, which p/make wrote executable.
    A full `pivot repro --jsonl` gives the output its recorded bit back and runs no stage: p/read
    and p/size, which read the output, stay cached."""
    root, home, log = _local_project(tmp_path)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    (root / _SCRIPT).chmod(0o644)

    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)

    assert _owner_exec(root / _SCRIPT), "the full run did not restore the recorded bit"
    assert helpers.stage_statuses(ran.stdout) == dict.fromkeys(_STAGES, "cached"), ran.stdout
    assert collections.Counter(shared._ran(log)) == collections.Counter(_STAGES)


def test_a_reader_run_alone_after_a_hand_chmod_runs(tmp_path: pathlib.Path) -> None:
    """A person clears the owner execute bit of p/make's output; `pivot run p/read`, which runs
    p/read alone and restores nothing, runs it (`Input dependencies changed`), as after an edit
    of the output's bytes."""
    root, home, _ = _local_project(tmp_path)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    (root / _SCRIPT).chmod(0o644)

    ran = helpers.run_pivot(root, home, "run", "p/read", "--jsonl")
    helpers.ok(ran)

    assert shared._outcomes(ran.stdout) == {"p/read": ("ran", "Input dependencies changed")}, (
        ran.stdout
    )


def test_a_directory_members_bit_change_reruns_only_its_reader(tmp_path: pathlib.Path) -> None:
    """p/tree writes a directory of a.sh and b.sh, both executable; p/first reads a.sh and
    p/second b.sh by member handle, and p/each is mapped over the directory. p/tree runs again
    (`pivot repro p/tree`) and writes a.sh with the same bytes and no owner execute bit.
    `pivot status --json` then names p/first and p/each@a stale and p/second and p/each@b cached,
    and `pivot repro --jsonl` runs p/first and p/each@a alone."""
    root, home, _ = _local_project(tmp_path, _MEMBERS_PIPELINE, {str(_MODE): "755\n"})
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    (root / _MODE).write_text("644\n")
    helpers.ok(helpers.run_pivot(root, home, "repro", "p/tree"))

    predicted = {stage: row[0] for stage, row in _stage_rows(_status(root, home)).items()}
    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)
    observed = helpers.stage_statuses(ran.stdout)

    assert {stage: predicted.get(stage) for stage in _MEMBER_STAGES} == {
        "p/tree": "cached",
        "p/first": "stale",
        "p/second": "cached",
        "p/each@a": "stale",
        "p/each@b": "cached",
    }, predicted
    assert {stage: observed.get(stage) for stage in _MEMBER_STAGES} == {
        "p/tree": "cached",
        "p/first": "ran",
        "p/second": "cached",
        "p/each@a": "ran",
        "p/each@b": "cached",
    }, ran.stdout


@pytest.mark.parametrize("order", ["hardlink", "symlink"])
def test_a_mode_collision_without_copy_fails_the_stage_naming_the_file(
    tmp_path: pathlib.Path, order: str
) -> None:
    """Under a checkout mode order with no ``copy``, p/first writes an executable file and
    p/second, after it, the same bytes without the executable bit. p/second's output cannot be
    linked to the object p/first published executable: `pivot repro --jsonl` exits 1, p/second
    fails, and ``CacheModeCollisionError`` names its output."""
    root, home, _ = _local_project(tmp_path, _SAME_BYTES_PIPELINE, {})
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "cache.checkout_mode", order))

    ran = helpers.run_pivot(root, home, "repro", "--jsonl")

    out = ran.stdout + ran.stderr
    assert ran.returncode == 1, out
    assert helpers.stage_statuses(ran.stdout) == {"p/first": "ran", "p/second": "failed"}, out
    assert _refusals(out, pathlib.Path("data/p/second.dat"), False), out


# =============================================================================
# A tracked file's bit
# =============================================================================


@pytest.mark.parametrize(
    ("before", "after", "isexec"),
    [
        pytest.param(0o644, 0o755, True, id="0644-to-0755"),
        pytest.param(0o755, 0o644, False, id="0755-to-0644"),
    ],
)
def test_a_tracked_file_mode_change_reads_modified_until_tracked_again(
    tmp_path: pathlib.Path, before: int, after: int, isexec: bool
) -> None:
    """A tracked file changes its owner execute bit alone. `pivot status --json` names it
    modified; `pivot track --force` writes the new bit into its ``.pvt``, and `pivot status
    --json` then names it clean."""
    root, home, _ = _local_project(tmp_path)
    notes = _write_notes(root, before)
    helpers.ok(helpers.run_pivot(root, home, "track", str(_NOTES)))
    notes.chmod(after)

    modified = _status(root, home)["tracked_files"]
    helpers.ok(helpers.run_pivot(root, home, "track", "--force", str(_NOTES)))
    clean = _status(root, home)["tracked_files"]

    size = notes.stat().st_size
    assert modified == [{"path": str(_NOTES), "status": "modified", "size": size}]
    assert _pvt(root) == _tracked_record(notes, isexec)
    assert clean == [{"path": str(_NOTES), "status": "clean", "size": size}]


def _checkout_removed(
    made: shared._Clones, on: buckets.Remote
) -> tuple[pathlib.Path, subprocess.CompletedProcess[str]]:
    """Clone A loses the tracked file; `pivot checkout` of it restores it from the local cache."""
    (made.a / _NOTES).unlink()
    return made.a / _NOTES, helpers.run_pivot(
        made.a, made.home, "checkout", str(_NOTES), extra_env=on.env
    )


def _pull_into_a_fresh_clone(
    made: shared._Clones, on: buckets.Remote
) -> tuple[pathlib.Path, subprocess.CompletedProcess[str]]:
    """Clone B, whose cache is empty, gets clone A's ``.pvt`` alone; `pivot pull` of the tracked
    file downloads its object and restores it."""
    shutil.copyfile(made.a / _NOTES_PVT, made.b / _NOTES_PVT)
    return made.b / _NOTES, helpers.run_pivot(
        made.b, made.home, "pull", str(_NOTES), extra_env=on.env
    )


@pytest.mark.parametrize(
    ("mode", "isexec"),
    [pytest.param(0o755, True, id="executable"), pytest.param(0o644, False, id="not-executable")],
)
@pytest.mark.parametrize(
    "restore",
    [
        pytest.param(_checkout_removed, id="checkout"),
        pytest.param(_pull_into_a_fresh_clone, id="pull"),
    ],
)
def test_a_tracked_file_comes_back_with_the_bit_its_pvt_records(
    tmp_path: pathlib.Path,
    remote: buckets.Remote,
    restore: Callable[
        [shared._Clones, buckets.Remote], tuple[pathlib.Path, subprocess.CompletedProcess[str]]
    ],
    mode: int,
    isexec: bool,
) -> None:
    """Clone A tracks a file of mode ``mode`` and pushes it, so its ``.pvt`` records ``isexec``.
    The file, restored by `pivot checkout` after its removal, or by `pivot pull` into a fresh
    clone with an empty cache, has its owner execute bit exactly when the ``.pvt`` records
    ``isexec: true``."""
    made = _made(tmp_path, remote)
    notes = _write_notes(made.a, mode)
    helpers.ok(helpers.run_pivot(made.a, made.home, "track", str(_NOTES)))
    helpers.ok(helpers.run_pivot(made.a, made.home, "push", extra_env=remote.env))
    assert _pvt(made.a) == _tracked_record(notes, isexec)

    path, proc = restore(made, remote)

    helpers.ok(proc)
    assert _owner_exec(path) is isexec


def test_a_stage_that_reads_a_tracked_file_reruns_on_its_owner_bit(tmp_path: pathlib.Path) -> None:
    """p/make reads tool.sh, a tracked file. A `chmod` that sets only its owner execute bit
    makes `pivot repro --jsonl` run p/make (`Input dependencies changed`), and the next run finds
    every stage cached; a `chmod` of only its group execute bit then runs nothing."""
    root, home, _ = _local_project(tmp_path)
    helpers.ok(helpers.run_pivot(root, home, "track", str(_TOOL)))
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    tool = root / _TOOL
    tool.chmod(0o744)

    owner = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(owner)
    settled = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(settled)
    tool.chmod(0o754)
    group = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(group)

    assert shared._outcomes(owner.stdout)["p/make"] == ("ran", "Input dependencies changed"), (
        owner.stdout
    )
    assert helpers.stage_statuses(settled.stdout) == dict.fromkeys(_STAGES, "cached"), (
        settled.stdout
    )
    assert helpers.stage_statuses(group.stdout) == dict.fromkeys(_STAGES, "cached"), group.stdout


# =============================================================================
# A link-only checkout of an executable file from a downloaded object
# =============================================================================


class _Before(NamedTuple):
    """The workspace path as it stands before a restore, and the `pivot pull` options that make
    the restore of a tracked file reach it (a plain pull leaves an existing file alone)."""

    put: Callable[[pathlib.Path], None]
    pull_args: tuple[str, ...]


def _absent(path: pathlib.Path) -> None:
    assert not os.path.lexists(path), f"{path} is there before the restore"


def _older_bytes(path: pathlib.Path) -> None:
    """A regular file of other bytes, mode 0644, at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho older\n")
    path.chmod(0o644)


_ABSENT = _Before(_absent, ())
_OLDER = _Before(_older_bytes, ("--force",))


def _output_from_a_shared_row(
    made: shared._Clones, on: buckets.Remote, before: _Before
) -> tuple[pathlib.Path, tuple[int, int, bytes] | None, subprocess.CompletedProcess[str]]:
    """Clone A runs the project (p/make's output executable) and pushes its rows; clone B, with
    no lock or cache, restores p/make from its row (`pivot repro --remote-run-cache`). Returns
    the output's path in clone B, what stood there before, and the run."""
    shared._run_and_push(made, on)
    path = made.b / _SCRIPT
    before.put(path)
    stood = _entry(path)
    return (
        path,
        stood,
        helpers.run_pivot(
            made.b, made.home, "repro", "--jsonl", "--remote-run-cache", extra_env=on.env
        ),
    )


def _tracked_file_by_a_cold_pull(
    made: shared._Clones, on: buckets.Remote, before: _Before
) -> tuple[pathlib.Path, tuple[int, int, bytes] | None, subprocess.CompletedProcess[str]]:
    """Clone A tracks an executable file and pushes it; clone B, whose cache is empty, gets the
    ``.pvt`` and pulls the file. Returns its path in clone B, what stood there before, and the
    pull."""
    _write_notes(made.a, 0o755)
    helpers.ok(helpers.run_pivot(made.a, made.home, "track", str(_NOTES)))
    helpers.ok(helpers.run_pivot(made.a, made.home, "push", extra_env=on.env))
    shutil.copyfile(made.a / _NOTES_PVT, made.b / _NOTES_PVT)
    path = made.b / _NOTES
    before.put(path)
    stood = _entry(path)
    return (
        path,
        stood,
        helpers.run_pivot(
            made.b, made.home, "pull", *before.pull_args, str(_NOTES), extra_env=on.env
        ),
    )


@pytest.mark.parametrize(
    "before", [pytest.param(_ABSENT, id="absent"), pytest.param(_OLDER, id="older-bytes")]
)
@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_output_from_a_shared_row, id="shared-row"),
        pytest.param(_tracked_file_by_a_cold_pull, id="tracked-pull"),
    ],
)
@pytest.mark.parametrize("order", ["hardlink", "symlink"])
def test_a_link_only_restore_of_an_executable_file_refuses_and_keeps_the_path(
    tmp_path: pathlib.Path,
    remote: buckets.Remote,
    order: str,
    source: Callable[
        [shared._Clones, buckets.Remote, _Before],
        tuple[pathlib.Path, tuple[int, int, bytes] | None, subprocess.CompletedProcess[str]],
    ],
    before: _Before,
) -> None:
    """Clone B's checkout mode order is ``order`` alone, and it restores an executable file
    from an object downloaded from the remote, which has no executable bit: a stage output from
    clone A's row, or a tracked file by a cold-cache `pivot pull` (with ``--force`` where a file
    stands at its path). The command exits 1 and ``CacheModeCollisionError`` names the file; the
    path stays as it stood: absent stays absent, and an older file keeps its bytes and mode."""
    made = _made(tmp_path, remote)
    helpers.ok(helpers.run_pivot(made.b, made.home, "config", "set", "cache.checkout_mode", order))

    path, stood, proc = source(made, remote, before)

    out = proc.stdout + proc.stderr
    assert proc.returncode == 1, out
    assert _refusals(out, path.relative_to(made.b), True), out
    assert _entry(path) == stood, out


# =============================================================================
# Records an older Pivot wrote
# =============================================================================


@pytest.mark.parametrize(
    "old_mode",
    [
        pytest.param(0o644, id="made-0755-at-the-head"),
        pytest.param(0o755, id="0755-when-0.14.0-ran"),
    ],
)
def test_a_lock_pivot_0_14_0_wrote_never_settles_an_executable_input(
    tmp_path: pathlib.Path, old_mode: int
) -> None:
    """Pivot 0.14.0 runs the project with tool.sh of mode ``old_mode``, so its locks record no
    bit; tool.sh is then mode 0755. `pivot status --json` names p/make stale, as a lock written
    before Pivot recorded executable bits, `pivot repro --jsonl` runs it, and the next run finds
    every stage cached."""
    root, home, _ = _local_project(tmp_path)
    (root / _TOOL).chmod(old_mode)
    helpers.ok(helpers.run_cli(root, home, *compat._released("0.14.0"), "repro"))
    (root / _TOOL).chmod(0o755)

    stale = _stage_rows(_status(root, home))
    first = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(first)
    second = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(second)

    assert stale["p/make"] == ("stale", _NO_BITS_REASON), stale
    assert shared._outcomes(first.stdout)["p/make"] == ("ran", _NO_BITS_REASON), first.stdout
    assert {
        stage: shared._observed(outcome)
        for stage, outcome in shared._outcomes(second.stdout).items()
    } == dict.fromkeys(_STAGES, shared._LOCK), second.stdout


def test_a_local_row_pivot_0_14_0_filed_never_restores_an_executable_input(
    tmp_path: pathlib.Path,
) -> None:
    """Pivot 0.14.0 runs p/make on tool.sh v1 (mode 0644), then on v2, filing a run-cache row
    for each; v1's bytes are then put back with mode 0755. `pivot repro --jsonl` runs p/make
    (`Input dependencies changed`): 0.14.0's row of v1 does not restore it."""
    root, home, log = _local_project(tmp_path)
    old = compat._released("0.14.0")
    tool = root / _TOOL
    helpers.ok(helpers.run_cli(root, home, *old, "repro"))
    tool.write_text("#!/bin/sh\necho tool v2\n")
    helpers.ok(helpers.run_cli(root, home, *old, "repro"))
    tool.write_text(_TOOL_TEXT)
    tool.chmod(0o755)

    ran = helpers.run_pivot(root, home, "repro", "--jsonl")
    helpers.ok(ran)

    assert shared._outcomes(ran.stdout)["p/make"] == ("ran", "Input dependencies changed"), (
        ran.stdout
    )
    assert collections.Counter(shared._ran(log))["p/make"] == 3


@pytest.mark.parametrize(
    "b_mode", [pytest.param(0o755, id="made-0755"), pytest.param(0o644, id="mode-unchanged")]
)
@pytest.mark.parametrize("kind", ["s3", "gcs"])
def test_a_shared_row_pivot_0_14_0_pushed_never_restores(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, kind: str, b_mode: int
) -> None:
    """Pivot 0.14.0 (with its ``kind`` extra) runs the project in clone A and pushes its rows
    (`pivot push --remote-run-cache`). Clone B, whose tool.sh has mode ``b_mode``, runs p/make:
    `pivot repro --remote-run-cache --jsonl` does not restore it from 0.14.0's row."""
    on = shared._remote_for(request, kind)
    released = compat._released("0.14.0", extra=kind)
    made = _made(tmp_path, on)
    helpers.ok(helpers.run_cli(made.a, made.home, *released, "repro", extra_env=on.env))
    helpers.ok(
        helpers.run_cli(
            made.a, made.home, *released, "push", "--remote-run-cache", extra_env=on.env
        )
    )
    (made.b / _TOOL).chmod(b_mode)

    ran = shared._repro(made.b, made, on, "--remote-run-cache")

    assert shared._outcomes(ran.stdout)["p/make"] == ("ran", "No previous run"), ran.stdout
    assert collections.Counter(shared._ran(made.log))["p/make"] == 2, "clone B ran p/make"


@pytest.mark.parametrize(
    "old_mode",
    [
        pytest.param(0o644, id="made-0755-at-the-head"),
        pytest.param(0o755, id="0755-when-0.14.0-tracked-it"),
    ],
)
def test_a_pvt_pivot_0_14_0_wrote_never_reads_unchanged_for_an_executable_file(
    tmp_path: pathlib.Path, old_mode: int
) -> None:
    """Pivot 0.14.0 tracks a file of mode ``old_mode``, so its ``.pvt`` records no bit; the
    file is then mode 0755. `pivot status --json` names it modified; `pivot track --force`
    records ``isexec: true``, and the file then reads clean."""
    root, home, _ = _local_project(tmp_path)
    notes = _write_notes(root, old_mode)
    helpers.ok(helpers.run_cli(root, home, *compat._released("0.14.0"), "track", str(_NOTES)))
    notes.chmod(0o755)

    modified = _status(root, home)["tracked_files"]
    helpers.ok(helpers.run_pivot(root, home, "track", "--force", str(_NOTES)))
    clean = _status(root, home)["tracked_files"]

    size = notes.stat().st_size
    assert modified == [{"path": str(_NOTES), "status": "modified", "size": size}]
    assert _pvt(root) == _tracked_record(notes, True)
    assert clean == [{"path": str(_NOTES), "status": "clean", "size": size}]


# =============================================================================
# A leave-out dry run's prediction of a tracked file's bit
# =============================================================================


def _reader_pipeline(name: str) -> str:
    """Pipeline t, whose stage t/run reads data/raw/``name`` and returns a file's text
    upper-cased, or a directory's entry names, sorted and joined with commas. Its output is never
    the bytes of the file it reads: an output of those bytes, which needs no executable bit,
    could not be linked to their object published executable under a checkout mode order with
    no ``copy``."""
    return f"""\
import pathlib

from pivot import Pipeline, stage


@stage
def run(data: pathlib.Path) -> str:
    if data.is_dir():
        return ",".join(sorted(entry.name for entry in data.iterdir()))
    return data.read_text().upper()


with Pipeline("t") as pipeline:
    run(pipeline.input("{name}", t=pathlib.Path))
"""


# Pipeline p, whose stage p/tree writes the directory output data/p/tree/, holding run.sh alone,
# with ``_TOOL_TEXT`` and mode 0755: the listing of the tracked directory data/raw/tools
_TREE_PIPELINE = f"""\
import pathlib
import tempfile
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree() -> Annotated[dict[str, pathlib.Path], directory]:
    run = pathlib.Path(tempfile.mkdtemp()) / "run.sh"
    run.write_text({_TOOL_TEXT!r})
    run.chmod(0o755)
    return {{"run.sh": run}}


with Pipeline("p") as pipeline:
    tree()
"""


class _MissingTracked(NamedTuple):
    """A project whose tracked path, which t/run reads, is missing: its root, the home its
    commands run with, the tracked path, and the file in it that needs its owner execute bit,
    both relative to the root."""

    root: pathlib.Path
    home: pathlib.Path
    tracked: pathlib.Path
    needs_bit: pathlib.Path


def _missing_tracked(
    tmp_path: pathlib.Path, kind: str, object_bit: bool, order: str, *, whole_tree: bool = False
) -> _MissingTracked:
    """The project of ``_reader_pipeline`` whose t/run reads a tracked path: the file
    data/raw/notes.sh (``kind`` ``file``), or the directory data/raw/tools holding run.sh
    (``member``). The file that needs its bit holds ``_TOOL_TEXT`` with mode 0755, and its
    record (the ``.pvt``, or the directory's listing) holds ``isexec: true``. With
    ``object_bit`` False, data/raw/same.sh, of the same bytes and mode 0644, is tracked first,
    so the cache object of those bytes is published without the owner execute bit and keeps it;
    with True, the object is published executable. `pivot track` runs under the default
    checkout mode order; then the tracked path is removed and the order set to ``order``.

    With ``whole_tree`` (``kind`` ``member``), the cache then gets the whole tree of
    data/raw/tools, which only a stage's commit publishes (`pivot track` publishes none): p/tree
    of ``_TREE_PIPELINE``, run in place of pipeline t under a symlink-first checkout mode order,
    writes a directory of the same listing, and its commit makes the tree's run.sh a private
    executable copy of the object, which keeps its mode. Pipeline t is then put back, and the
    link to the tree that the commit left at p/tree's output is removed, the tree kept."""
    name = "notes.sh" if kind == "file" else "tools"
    root, home, _ = _local_project(tmp_path, _reader_pipeline(name), {})
    tracked = pathlib.Path("data/raw") / name
    needs_bit = tracked if kind == "file" else tracked / "run.sh"
    if not object_bit:
        same = root / "data" / "raw" / "same.sh"
        same.parent.mkdir(parents=True, exist_ok=True)
        same.write_text(_TOOL_TEXT)
        same.chmod(0o644)
        helpers.ok(helpers.run_pivot(root, home, "track", "data/raw/same.sh"))
    script = root / needs_bit
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(_TOOL_TEXT)
    script.chmod(0o755)
    helpers.ok(helpers.run_pivot(root, home, "track", str(tracked)))

    record = track.read_pvt_file(track.get_pvt_path(root / tracked))
    assert record is not None, f"pivot track wrote no .pvt for {tracked}"
    cache_dir = root / ".pivot" / "cache" / "files"
    if kind == "file":
        isexec, object_hash = record.get("isexec"), record["hash"]
    else:
        members = track.tracked_members(
            root / tracked,
            record,
            cache_dir,
            published=cache.Published(cache_dir),
            view=workspace.DISK,
        )["files"]
        entry = next(entry for entry in members if entry["relpath"] == "run.sh")
        isexec, object_hash = entry["isexec"], entry["hash"]
    cache_object = cache.get_cache_path(cache_dir, object_hash)
    assert (isexec, _owner_exec(cache_object)) == (True, object_bit), (
        f"{needs_bit}'s recorded isexec, and the owner execute bit of its object {cache_object}"
    )
    if whole_tree:
        pipeline = root / "pipeline.py"
        reader = pipeline.read_text()
        pipeline.write_text(_TREE_PIPELINE)
        helpers.ok(
            helpers.run_pivot(
                root, home, "config", "set", "cache.checkout_mode", "symlink,hardlink,copy"
            )
        )
        helpers.ok(helpers.run_pivot(root, home, "repro"))
        pipeline.write_text(reader)
        tree = cache.tree_path(cache_dir, record["hash"])
        made = root / "data" / "p" / "tree"
        assert made.is_symlink() and made.resolve() == tree.resolve(), (
            f"p/tree's commit did not link {made} to the tree {tree}"
        )
        member = tree / "run.sh"
        assert _owner_exec(member) and not member.samefile(cache_object), (
            f"{member} is not a private executable copy of {cache_object}"
        )
        assert not _owner_exec(cache_object), f"p/tree's commit gave {cache_object} the bit"
        made.unlink()

    cache.remove_output(root / tracked)
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "cache.checkout_mode", order))
    return _MissingTracked(root, home, tracked, needs_bit)


def _dry_run_and_run(
    case: _MissingTracked,
) -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str]]:
    """The leave-out dry run in ``case``'s project, after which the tracked path must still be
    absent, then the leave-out run."""
    dry_run = helpers.run_pivot(
        case.root, case.home, *helpers.DRY_RUN_KEEP_GOING, "--checkout-missing"
    )
    assert not os.path.lexists(case.root / case.tracked), "the dry run restored the tracked path"
    ran, _ = helpers.run_keep_going(case.root, case.home, "--checkout-missing")
    return dry_run, ran


def _assert_nothing_left_out(*procs: subprocess.CompletedProcess[str]) -> None:
    """No command of ``procs`` leaves a stage out (a `Skipping:` line) or warns that it cannot
    restore a tracked path (`Cannot restore`)."""
    for proc in procs:
        out = proc.stdout + proc.stderr
        assert helpers.skipping_lines(out) == [], out
        assert helpers.restore_warnings(proc.stderr) == [], out


@pytest.mark.parametrize("order", ["hardlink", "symlink"])
@pytest.mark.parametrize("kind", ["file", "member"])
def test_a_leave_out_dry_run_refuses_the_link_only_restore_the_run_refuses(
    tmp_path: pathlib.Path, kind: str, order: str
) -> None:
    """t/run reads a missing tracked path: a file that needs its owner execute bit (``file``),
    or a directory whose member run.sh needs it (``member``). The cache object of the file's
    bytes, published first for another file without the bit, lacks it, and the checkout mode
    order is ``order`` alone, with no ``copy``. The leave-out run (`pivot repro --all
    --keep-going --checkout-missing --jsonl`) cannot link the file to that object: it exits 1
    with one ``CacheModeCollisionError`` line naming the file, and completes no stage. Its dry
    run (``--dry-run``) predicts that: it exits 1 with the same line and prints no document.
    Neither prints a `Skipping:` line or a `Cannot restore` warning, and the path stays absent."""
    case = _missing_tracked(tmp_path, kind, False, order)

    dry_run, ran = _dry_run_and_run(case)

    dry_out = dry_run.stdout + dry_run.stderr
    run_out = ran.stdout + ran.stderr
    refused = _refusals(run_out, case.needs_bit, True)
    assert ran.returncode == 1, run_out
    assert len(refused) == 1, run_out
    assert helpers.completed_stages(ran.stdout) == {}, run_out
    assert dry_run.returncode == 1, dry_out
    assert _refusals(dry_out, case.needs_bit, True) == refused, dry_out
    assert dry_run.stdout == "", dry_out
    _assert_nothing_left_out(dry_run, ran)
    assert not os.path.lexists(case.root / case.tracked), "the refused run left an entry"


@pytest.mark.parametrize(
    ("order", "object_bit"),
    [
        pytest.param(_DEFAULT_ORDER, False, id="default-order"),
        pytest.param("hardlink", True, id="hardlink-executable-object"),
        pytest.param("symlink", True, id="symlink-executable-object"),
    ],
)
@pytest.mark.parametrize("kind", ["file", "member"])
def test_a_leave_out_dry_run_predicts_the_restore_that_gives_the_file_its_bit(
    tmp_path: pathlib.Path, kind: str, order: str, object_bit: bool
) -> None:
    """t/run reads a missing tracked path whose file needs its owner execute bit, alone
    (``file``) or as a directory's member (``member``), and the restore can give it the bit:
    the default checkout mode order copies it from an object without the bit, and ``hardlink``
    or ``symlink`` alone links it to an object published executable. The leave-out dry run
    exits 0, predicting that t/run would run, and leaves the path absent; the leave-out run
    exits 0 and runs t/run, and the restored file has its owner execute bit. Neither prints a
    `Skipping:` line or a `Cannot restore` warning."""
    case = _missing_tracked(tmp_path, kind, object_bit, order)

    dry_run, ran = _dry_run_and_run(case)

    dry_out = dry_run.stdout + dry_run.stderr
    run_out = ran.stdout + ran.stderr
    assert dry_run.returncode == 0, dry_out
    assert json.loads(dry_run.stdout) == {
        "stages": {"t/run": helpers.run_row(helpers.run_keys(ran.stdout)["t/run"])}
    }, dry_out
    assert ran.returncode == 0, run_out
    assert helpers.stage_statuses(ran.stdout) == {"t/run": "ran"}, run_out
    _assert_nothing_left_out(dry_run, ran)
    assert _owner_exec(case.root / case.needs_bit), "the restored file lacks its bit"


def test_a_leave_out_dry_run_predicts_the_restore_that_links_the_whole_tree(
    tmp_path: pathlib.Path,
) -> None:
    """t/run reads the missing tracked directory data/raw/tools, whose member run.sh needs its
    owner execute bit. The cache object of run.sh's bytes, published first for another file
    without the bit, lacks it, and the cache holds the whole tree of data/raw/tools, which a
    stage's commit under a symlink-first checkout mode order published: the tree's run.sh is a
    private executable copy of that object. Under ``symlink`` alone the restore links that tree
    as it is and links no file to the object. The leave-out dry run exits 0, predicting that
    t/run would run, and leaves the path absent; the leave-out run exits 0, runs t/run, and
    leaves data/raw/tools a symlink to the tree, whose run.sh has its owner execute bit.
    Neither prints a `Skipping:` line or a `Cannot restore` warning."""
    case = _missing_tracked(tmp_path, "member", False, "symlink", whole_tree=True)

    dry_run, ran = _dry_run_and_run(case)

    dry_out = dry_run.stdout + dry_run.stderr
    run_out = ran.stdout + ran.stderr
    assert dry_run.returncode == 0, dry_out
    assert json.loads(dry_run.stdout) == {
        "stages": {"t/run": helpers.run_row(helpers.run_keys(ran.stdout)["t/run"])}
    }, dry_out
    assert ran.returncode == 0, run_out
    assert helpers.stage_statuses(ran.stdout) == {"t/run": "ran"}, run_out
    _assert_nothing_left_out(dry_run, ran)
    record = track.read_pvt_file(track.get_pvt_path(case.root / case.tracked))
    assert record is not None, f"the run removed the .pvt of {case.tracked}"
    tree = cache.tree_path(case.root / ".pivot" / "cache" / "files", record["hash"])
    restored = case.root / case.tracked
    assert restored.is_symlink() and restored.resolve() == tree.resolve(), (
        f"the run did not link {case.tracked} to its whole tree {tree}"
    )
    assert _owner_exec(case.root / case.needs_bit), "the restored file lacks its bit"
