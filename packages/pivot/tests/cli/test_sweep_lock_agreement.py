"""Each prediction of a `pivot repro --checkout-missing` run decides each stage as that run does
where a lock the run opens is a symlink to a tracked file the run's start restores, so the run
opens it through the restored file.

A cache prefix lock (``.pivot/cache/files/<prefix>/.pivot_cache.lock``) links to data/lock-owner,
and the run, with `--remote-run-cache`, downloads p/first's object from its remote row into that
prefix. The restored owner holds its fresh object's mtime (a copy keeps it, a hard link shares
it, a symlink reaches it): the lock records a sweep within the hour, and the run sweeps nothing.

An artifact lock (``.pivot/locks/<sha>``) links to data/raw/own.txt, and the run's settle of p/s
opens it to read and write: a restored copy keeps the owner write bit, and a restored hard link
shares its object's read-only mode, so that open is refused.

The owner is deleted before the commands, its .pvt and cache object kept; each control leaves
it in place. The predictions are `pivot repro`, `repro --keep-going` and the leave-out form
(`--all --keep-going`), each with `--dry-run --json` and with `--explain` and the run's options,
each against the run it predicts in a copy of the project made before any of them. `pivot status`,
``pivot.api.stage_decisions`` and the RPC take no `--checkout-missing`, and `pivot run` reads no
remote row: none predicts these runs.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import stat
import subprocess
from typing import TYPE_CHECKING, NamedTuple

import pytest
import xxhash

from pivot.storage import cache, track
from tests import helpers
from tests.cli import keep_going_agreement
from tests.cli import test_checkout_missing_predictions as checkout
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_CHECKOUT = ("--checkout-missing",)
_MISS = ": remote run cache miss at "
_KEEP_GOING_RUN = ("repro", "--keep-going", "--json")
# `pivot run --dry-run` reads no remote row
_SURFACES = {
    **{
        name: surface
        for name, surface in checkout._surfaces("p/first").items()
        if name != "run_dry_run"
    },
    "keep_going_dry_run": checkout._Surface(
        ("repro", "--keep-going", "--dry-run", "--json"), _KEEP_GOING_RUN
    ),
    "keep_going_explain": checkout._Surface(
        ("repro", "--keep-going", "--explain"), _KEEP_GOING_RUN, text=True
    ),
}
# Each checkout mode under test, by the order that puts it first
_ORDERS = {"copy": ["copy"], "symlink": ["symlink", "copy"], "hardlink": ["hardlink", "copy"]}
_AS_A_USER = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes any file")


class _Prediction(NamedTuple):
    predicted: dict[str, subprocess.CompletedProcess[str]]
    """Each of ``_SURFACES``, by name."""
    ran: dict[tuple[str, ...], subprocess.CompletedProcess[str]]
    """Each run they predict, by its command."""


def _helper_files(root: pathlib.Path) -> pathlib.Path:
    return root / ".pivot" / "cache" / "files"


def _helper_copies(
    predicting: pathlib.Path, tmp_path: pathlib.Path
) -> dict[tuple[str, ...], pathlib.Path]:
    """A copy of the project at ``predicting`` for each run ``_SURFACES`` predict, by its command:
    the root of each."""
    runs = dict.fromkeys(surface.run for surface in _SURFACES.values())
    copies = dict[tuple[str, ...], pathlib.Path]()
    for index, run in enumerate(runs):
        helpers.copy_tree(predicting.parent, tmp_path / f"run-{index}")
        copies[run] = tmp_path / f"run-{index}" / "project"
    return copies


def _helper_names(directory: pathlib.Path) -> list[str]:
    """The names ``directory`` holds; one this user cannot list is listed with its owner read bit
    set for the listing alone."""
    mode = stat.S_IMODE(os.lstat(directory).st_mode)
    if mode & stat.S_IRUSR:
        return sorted(os.listdir(directory))
    directory.chmod(mode | stat.S_IRUSR)
    try:
        return sorted(os.listdir(directory))
    finally:
        directory.chmod(mode)


def _helper_entries(root: pathlib.Path) -> dict[str, tuple[str, int, bytes | str | None]]:
    """Each entry of the workspace at project root ``root``, of its cache and of its locks, by its
    path relative to ``root`` (``.git`` and the rest of ``.pivot`` left out), symlinks not
    followed: its mode, its mtime, and the bytes of a file or the text of a symlink."""
    found = dict[str, tuple[str, int, bytes | str | None]]()
    pending = [root, *(root / ".pivot" / name for name in ("cache", "locks"))]
    while pending:
        directory = pending.pop()
        if not directory.is_dir():
            continue
        for name in _helper_names(directory):
            path = directory / name
            if path in (root / ".git", root / ".pivot"):
                continue
            info = os.lstat(path)
            content: bytes | str | None = None
            if stat.S_ISREG(info.st_mode):
                content = path.read_bytes()
            elif stat.S_ISLNK(info.st_mode):
                content = os.readlink(path)
            elif stat.S_ISDIR(info.st_mode):
                pending.append(path)
            found[str(path.relative_to(root))] = (
                stat.filemode(info.st_mode),
                info.st_mtime_ns,
                content,
            )
    return found


def _helper_measure(
    predicting: pathlib.Path,
    runs: Mapping[tuple[str, ...], pathlib.Path],
    home: pathlib.Path,
    options: Sequence[str],
    env: Mapping[str, str],
) -> _Prediction:
    """Each prediction of ``_SURFACES`` with ``options`` in ``predicting``, each of which must
    leave its workspace, cache and locks as they were, then each run they predict with
    ``options`` in its root of ``runs``."""
    before = _helper_entries(predicting)
    predicted = dict[str, subprocess.CompletedProcess[str]]()
    for name, surface in _SURFACES.items():
        proc = helpers.run_pivot(
            predicting,
            home,
            *surface.prediction,
            *options,
            extra_env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert _helper_entries(predicting) == before, f"{name}\n{proc.stdout}{proc.stderr}"
        predicted[name] = proc
    ran = {
        run: helpers.run_pivot(root, home, *run, *options, extra_env=env)
        for run, root in runs.items()
    }
    return _Prediction(predicted, ran)


def _helper_form(path: pathlib.Path, cache_object: pathlib.Path) -> str:
    """How the file at ``path`` holds the bytes of ``cache_object``: as a symlink, a hard link of
    it or a copy."""
    if path.is_symlink():
        return "symlink"
    return "hardlink" if path.stat().st_ino == cache_object.stat().st_ino else "copy"


def _helper_ran(proc: subprocess.CompletedProcess[str]) -> dict[str, tuple[object, object, object]]:
    """Each stage's outcome, run key and reason, as a run's events give them."""
    return {
        stage: (event["outcome"], event["run_key"], event["reason"])
        for stage, event in helpers.completed_stages(proc.stdout).items()
    }


def _helper_predicted(
    surface: checkout._Surface, proc: subprocess.CompletedProcess[str]
) -> dict[str, tuple[object, object, object]]:
    """Each stage's outcome, run key and reason, as a prediction that exited 0 gives them."""
    if proc.returncode != 0:
        return {}
    if surface.text:
        return {
            name: (
                helpers.EXPLAINED_OUTCOMES[block["Status"]],
                block.get("Run key"),
                block.get("Reason"),
            )
            for name, block in helpers.explained_stages(proc.stderr).items()
        }
    return {
        name: (row["outcome"], row["run_key"], row["reason"])
        for name, row in json.loads(proc.stdout)["stages"].items()
    }


def _helper_seen(
    proc: subprocess.CompletedProcess[str],
    stages: dict[str, tuple[object, object, object]],
    roots: Sequence[pathlib.Path],
) -> tuple[str, dict[str, tuple[object, object, str]], list[str]]:
    """What a command decides: the error it ends with, each of ``stages`` and each line naming a
    remote row's miss, each root read as ``<root>``. A run that fails a stage exits 1 where its
    prediction, which runs none, exits 0: the run's exit code is its own check."""
    return (
        keep_going_agreement._error(proc.stderr, roots),
        {
            stage: (outcome, run_key, keep_going_agreement._normal(str(reason), roots))
            for stage, (outcome, run_key, reason) in stages.items()
        },
        [
            keep_going_agreement._normal(line, roots)
            for line in proc.stderr.splitlines()
            if _MISS in line
        ],
    )


def _helper_disagreements(
    predicting: pathlib.Path,
    runs: Mapping[tuple[str, ...], pathlib.Path],
    measured: _Prediction,
) -> list[str]:
    """Each prediction that decides otherwise than the run it predicts (``_helper_seen``), with
    what each gives and the prediction's output."""
    found = list[str]()
    for name, surface in _SURFACES.items():
        proc, done = measured.predicted[name], measured.ran[surface.run]
        roots = (predicting, runs[surface.run])
        seen = _helper_seen(proc, _helper_predicted(surface, proc), roots)
        expected = _helper_seen(done, _helper_ran(done), roots)
        if seen != expected:
            found.append(
                f"{name} gives {seen}\nits run gives {expected}\n{proc.stdout}{proc.stderr}"
            )
    return found


# =============================================================================
# A cache prefix lock that reaches a restored file
# =============================================================================

_LOCK_OWNER = "data/lock-owner"
_SWEEP_OPTIONS = (*_CHECKOUT, "--remote-run-cache")
# A sweep removes every entry so named, whatever its age; nothing else removes it
_KILLED = f"{cache._CACHE_TEMP_PREFIX}killed0123"
# Each row by its owner's deletion, the killed temporaries left in the lock's prefix and the
# prefix's mode; 0o300 lets this user write and search the prefix but not list it
_SWEEP_ROWS = {
    "restored": (True, (), 0o755),
    "killed-temporary": (True, (_KILLED,), 0o755),
    "unreadable-prefix": (True, (_KILLED,), 0o300),
    "owner-present-control": (False, (_KILLED,), 0o300),
}


class _Pushed(NamedTuple):
    """The chain project (``shared._clones``) whose clone A ran and pushed its rows and objects:
    the directory holding clone B, which holds no lock, row or object of a run and tracks
    data/lock-owner (copied), and what the remote and the owner hold."""

    template: pathlib.Path
    home: pathlib.Path
    remote: helpers.Remote
    keys: dict[str, str]
    """Clone A's run key of each stage."""
    target: str
    """The hash of p/first's output object, which its row downloads under the lock's prefix."""
    owner: bytes
    owner_hash: str


class _SweepCase(NamedTuple):
    order: list[str]
    """``cache.checkout_mode``, the mode under test first."""
    removed: bool
    """Whether data/lock-owner is deleted before the commands."""
    left: tuple[str, ...]
    prefix_mode: int
    owner_form: str
    """How data/lock-owner holds its object's bytes after the run (``_helper_form``)."""


_SWEEP_CASES = [
    pytest.param(
        _SweepCase(order, removed, left, prefix_mode, mode if removed else "copy"),
        id=f"{mode}-{row}",
        marks=() if prefix_mode & stat.S_IRUSR else _AS_A_USER,
    )
    for mode, order in _ORDERS.items()
    for row, (removed, left, prefix_mode) in _SWEEP_ROWS.items()
]


@pytest.fixture(scope="module")
def pushed(tmp_path_factory: pytest.TempPathFactory, moto_services: dict[str, str]) -> _Pushed:
    base = tmp_path_factory.mktemp("sweep-lock-agreement")
    remote = helpers.s3_bucket(moto_services["s3"]).remote
    made = shared._clones(base, remote)
    keys = shared._run_and_push(made, remote)
    (target,) = shared._output_hashes(made.a, "p/first")
    owner = next(
        body
        for body in (f"prefix lock owner {index}\n".encode() for index in range(256))
        if xxhash.xxh64(body).hexdigest()[:2] != target[:2]
    )
    agreement._configure(made.b, {"cache.checkout_mode": ["copy"]})
    (made.b / _LOCK_OWNER).write_bytes(owner)
    helpers.ok(helpers.run_pivot(made.b, made.home, "track", _LOCK_OWNER))
    record = track.read_pvt_file(track.get_pvt_path(made.b / _LOCK_OWNER))
    assert record is not None and record["hash"] == xxhash.xxh64(owner).hexdigest(), record
    return _Pushed(made.b.parent, made.home, remote, keys, target, owner, record["hash"])


def _helper_prefix(root: pathlib.Path, pushed: _Pushed) -> pathlib.Path:
    return _helper_files(root) / pushed.target[:2]


def _helper_sweep_project(
    pushed: _Pushed, case: _SweepCase, directory: pathlib.Path
) -> pathlib.Path:
    """A copy of clone B at ``directory``, checked out in ``case.order``, whose p/first object's
    prefix holds the lock, a symlink to data/lock-owner, and ``case.left``; its root."""
    helpers.copy_tree(pushed.template, directory)
    root = directory / "project"
    agreement._configure(root, {"cache.checkout_mode": case.order})
    owner = root / _LOCK_OWNER
    # The restore leaves the owner its object's mtime: under an hour old, the lock's sweep waits
    for path in (owner, cache.get_cache_path(_helper_files(root), pushed.owner_hash)):
        os.utime(path)
    prefix = _helper_prefix(root, pushed)
    prefix.mkdir()
    (prefix / cache.PREFIX_LOCK).symlink_to(owner)
    for name in case.left:
        (prefix / name).write_bytes(b"half a download\n")
    if case.removed:
        owner.unlink()
    return root


def _helper_assert_swept(
    pushed: _Pushed, case: _SweepCase, root: pathlib.Path, ran: subprocess.CompletedProcess[str]
) -> None:
    """The run in ``root`` restored every stage from its row at clone A's key, data/lock-owner as
    ``case.owner_form`` says, and p/first's object into the lock's prefix, the lock left as it
    was and ``case.left`` kept, with no staging file left."""
    shown = ran.stdout + ran.stderr
    owner = root / _LOCK_OWNER
    prefix = _helper_prefix(root, pushed)
    assert ran.returncode == 0, shown
    assert _helper_ran(ran) == {
        stage: ("run_cache", pushed.keys[stage], "remote run cache") for stage in shared._CHAIN
    }, shown
    assert owner.read_bytes() == pushed.owner
    owner_object = cache.get_cache_path(_helper_files(root), pushed.owner_hash)
    assert _helper_form(owner, owner_object) == case.owner_form
    assert os.readlink(prefix / cache.PREFIX_LOCK) == str(owner)
    target = cache.get_cache_path(_helper_files(root), pushed.target)
    assert stat.S_ISREG(os.lstat(target).st_mode), "the run downloaded p/first's object"
    left = [name for name in _helper_names(prefix) if name.startswith(cache._CACHE_TEMP_PREFIX)]
    assert left == list(case.left)


@pytest.mark.parametrize("case", _SWEEP_CASES)
def test_predictions_agree_where_a_prefix_lock_reaches_a_file_the_run_restores(
    tmp_path: pathlib.Path, pushed: _Pushed, case: _SweepCase
) -> None:
    """The run restores data/lock-owner before any stage, then downloads p/first's object through
    the lock that reaches it; it keeps a killed temporary in the prefix, and a prefix it can write
    and search but not list refuses nothing. It restores every stage from its row. Each prediction
    writes nothing and decides each stage as its run does, with the same outcome, run key and
    reason, the same error and the same row misses."""
    predicting = _helper_sweep_project(pushed, case, tmp_path / "predicting")
    runs = _helper_copies(predicting, tmp_path)
    for root in (predicting, *runs.values()):
        _helper_prefix(root, pushed).chmod(case.prefix_mode)

    measured = _helper_measure(predicting, runs, pushed.home, _SWEEP_OPTIONS, pushed.remote.env)

    for run, root in runs.items():
        _helper_assert_swept(pushed, case, root, measured.ran[run])
    disagreements = _helper_disagreements(predicting, runs, measured)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# An artifact lock that reaches a restored file
# =============================================================================

_ARTIFACT_OWNER = "data/raw/own.txt"
_ARTIFACT_OWNER_BYTES = b"lock owner\n"
_ARTIFACT_CODE = """\
from pivot import Pipeline, stage


@stage
def s() -> str:
    return "s"


with Pipeline("p") as pipeline:
    s()
"""


class _Owned(NamedTuple):
    """The project of ``_ARTIFACT_CODE`` after its run, with data/raw/own.txt tracked (copied) and
    committed: the directory holding it and its home, p/s's run key, the name of p/s's artifact
    lock in .pivot/locks and own.txt's hash."""

    template: pathlib.Path
    home: pathlib.Path
    key: str
    lock: str
    owner_hash: str


class _ArtifactCase(NamedTuple):
    order: list[str]
    """``cache.checkout_mode``, the mode under test first."""
    removed: bool
    """Whether data/raw/own.txt is deleted before the commands."""
    owner_form: str
    """How data/raw/own.txt holds its object's bytes after the run (``_helper_form``)."""
    refused: bool
    """Whether the run's open of the lock to read and write is refused, failing p/s."""


_ARTIFACT_CASES = [
    pytest.param(_ArtifactCase(_ORDERS["copy"], True, "copy", False), id="copy-restored"),
    pytest.param(
        _ArtifactCase(_ORDERS["hardlink"], True, "hardlink", True),
        id="hardlink-restored",
        marks=_AS_A_USER,
    ),
    pytest.param(_ArtifactCase(_ORDERS["copy"], False, "copy", False), id="owner-present-control"),
]


@pytest.fixture(scope="module")
def owned(tmp_path_factory: pytest.TempPathFactory) -> _Owned:
    base = tmp_path_factory.mktemp("artifact-lock-agreement")
    root, home = helpers.git_project(base)
    (root / "pipeline.py").write_text(_ARTIFACT_CODE)
    keys = agreement._seed(root)
    (lock,) = [
        name for name in os.listdir(root / ".pivot" / "locks") if re.fullmatch("[0-9a-f]{64}", name)
    ]
    agreement._configure(root, {"cache.checkout_mode": ["copy"]})
    owner = root / _ARTIFACT_OWNER
    owner.parent.mkdir(parents=True, exist_ok=True)
    owner.write_bytes(_ARTIFACT_OWNER_BYTES)
    helpers.ok(helpers.run_pivot(root, home, "track", _ARTIFACT_OWNER))
    for args in (("git", "add", "-A"), ("git", "commit", "-qm", "tracked lock owner")):
        helpers.ok(helpers.run_cli(root, home, *args))
    record = track.read_pvt_file(track.get_pvt_path(owner))
    assert record is not None
    return _Owned(base, home, keys["p/s"], lock, record["hash"])


def _helper_artifact_project(
    owned: _Owned, case: _ArtifactCase, directory: pathlib.Path
) -> pathlib.Path:
    """A copy of the project at ``directory``, checked out in ``case.order``, whose artifact lock
    of p/s is a symlink to data/raw/own.txt; its root."""
    helpers.copy_tree(owned.template, directory)
    root = directory / "project"
    agreement._configure(root, {"cache.checkout_mode": case.order})
    owner = root / _ARTIFACT_OWNER
    lock = root / ".pivot" / "locks" / owned.lock
    lock.unlink()
    lock.symlink_to(owner)
    if case.removed:
        owner.unlink()
    return root


def _helper_assert_settled(
    owned: _Owned, case: _ArtifactCase, root: pathlib.Path, ran: subprocess.CompletedProcess[str]
) -> None:
    """The run in ``root`` restored data/raw/own.txt as ``case.owner_form`` says, then skipped
    p/s, or failed it where its open of the lock through own.txt is refused; the lock is left as
    it was."""
    shown = ran.stdout + ran.stderr
    owner = root / _ARTIFACT_OWNER
    lock = root / ".pivot" / "locks" / owned.lock
    decided = (
        ("cannot_run", None, f"Permission denied: {lock}")
        if case.refused
        else ("skip", owned.key, "unchanged")
    )
    assert (ran.returncode, _helper_ran(ran)) == (1 if case.refused else 0, {"p/s": decided}), shown
    assert owner.read_bytes() == _ARTIFACT_OWNER_BYTES
    owner_object = cache.get_cache_path(_helper_files(root), owned.owner_hash)
    assert _helper_form(owner, owner_object) == case.owner_form
    assert os.readlink(lock) == str(owner)


@pytest.mark.parametrize("case", _ARTIFACT_CASES)
def test_predictions_agree_where_an_artifact_lock_reaches_a_file_the_run_restores(
    tmp_path: pathlib.Path, owned: _Owned, case: _ArtifactCase
) -> None:
    """The run restores data/raw/own.txt before any stage; p/s's settle then opens its artifact
    lock to read and write through it. A restored copy keeps the owner write bit, so p/s skips; a
    restored hard link shares its object's read-only mode, so the open is refused and p/s fails.
    Each prediction writes nothing and decides p/s as its run does, with the same outcome, run key
    and reason and the same error."""
    predicting = _helper_artifact_project(owned, case, tmp_path / "predicting")
    runs = _helper_copies(predicting, tmp_path)

    measured = _helper_measure(predicting, runs, owned.home, _CHECKOUT, {})

    for run, root in runs.items():
        _helper_assert_settled(owned, case, root, measured.ran[run])
    disagreements = _helper_disagreements(predicting, runs, measured)
    assert disagreements == [], "\n\n".join(disagreements)
