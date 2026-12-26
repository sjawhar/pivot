"""Each prediction of a run decides each stage as that run does where the run reaches, through a
cache prefix lock, a cache prefix directory or an artifact lock, a path it writes itself earlier:
a tracked path `--checkout-missing` restores at its start, an object it downloads, or a temporary
its sweep removes. Each family is one test, its rows named by the family's prefix:

- ``sweep-*``: a cache prefix lock (``.pivot/cache/files/<prefix>/.pivot_cache.lock``) links to
  a tracked file, or to a file of a tracked directory (``sweep-tree-*``), and the run, with
  `--checkout-missing --remote-run-cache`, downloads a remote row's object into that prefix
  through the lock. The restored file holds its object's mtime (a copy keeps it, a hard link
  shares it, a symlink reaches it), so the lock records a sweep within the hour unless that
  object is older (``-aged-``). Each checkout mode has a plain row, one with a killed temporary
  in the prefix and one whose prefix this user can write and search but not list.
- ``inode-*``: two prefix locks reach one restored inode. The first lock's sweep touches it; the
  later stage's staging opens the second lock, in a prefix this user can write and search but
  not list, through a hard link of that inode or a copy restored after the touch, finds the
  touch and sweeps nothing.
- ``prefix-dir-*``: a cache prefix directory is a link to a tracked directory the run restores,
  and the run stages a downloaded object in it: a restored copy takes it, and a link to the
  cache's read-only whole tree refuses it.
- ``artifact-*``: an artifact lock (``.pivot/locks/<sha>``) links to a tracked file, or to a lock
  or a member of a tracked directory restored as a link to the cache's read-only whole tree
  (``artifact-tree-*``), and the run's settle of p/s opens it to read and write. The
  ``artifact-link-limit-*`` rows restore as a hard link a file whose object already has 127
  links, or a directory of 130 files of one object: the kernel still makes the link, so the
  restored file is read-only and the open is refused.
- ``temp-lock-*``: with `--remote-run-cache` alone, the prefix lock of p/first's object links to
  a pivot temporary in that prefix (a file, or a file in a temporary directory). When the
  temporary is two hours old, the run's sweep removes it.
- ``output-lock-object-*``: with `--remote-run-cache` alone and hard links first among the
  checkout modes, the prefix lock of p/second's object links to p/first's output, which the run
  restores as a hard link of the object it downloads earlier in the run.
- ``tree-*``: p/d's output is deleted, and the run restores it as a link to its whole tree. An
  unmarked tree the run checks and marks, staging the marker in the tree's prefix, whose lock
  links to a temporary there; when that temporary is two hours old, the sweep removes it. Each
  row has a twin with `--checkout-missing` (``-checkout-missing``).

In the sweep, inode, prefix-dir and artifact families the tracked path is deleted before the
commands, with its .pvt and cache objects kept, except in the controls that keep it in place.
Each ``-control`` row changes the state its family's regression rows need (the path in place, a
fresh object or temporary, a second file with its own object, the object already in the cache,
the tree marked, few links) and must agree as well. The predictions are `pivot repro`,
`repro --keep-going` and the leave-out form (`--all --keep-going`), each with `--dry-run --json`
and with `--explain`, and for the families that read no remote row also `pivot run p/s` (or
`p/n`) with both. Each takes the run's options and is held to the run it predicts in a copy of
the project made before any of them. `pivot status`, ``pivot.api.stage_decisions`` and the
RPC are not compared: they take no `--checkout-missing`, which most rows run with.

The fixed cases (``_FIXED``) run in the normal test job: each row but those of ``_SEEDED_ONLY``,
each of whose values of its family's fields the other rows hold, with the two predictions of one
run command, the commands of its family taken in turn down its regression rows, then its other
rows; a family with fewer regression rows than run commands gives its regression rows the rest
in turn, so that some regression row meets each of its predictions. Each case also makes the run
that restores every missing tracked path, whose form it checks. ``PIVOT_DIFFERENTIAL_SEEDS=N``
runs, beside the fixed cases, cases 0 to N-1 of the full grid (``_FULL``, each row with each of
its family's predictions), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that is
empty or reaches past the grid fails
``test_sweep_lock_agreement_fixed_cases_cover_every_field_value_and_prediction``.
"""

from __future__ import annotations

import functools
import json
import os
import pathlib
import re
import stat
import subprocess
import time
from typing import TYPE_CHECKING, Any, NamedTuple, cast, override

import pytest
import xxhash

from pivot.storage import cache, removal, track
from tests import buckets, helpers
from tests.cli import keep_going_agreement
from tests.cli import test_checkout_missing_predictions as checkout
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from _pytest.mark import ParameterSet

_SEEDS = "sweep-lock-agreement-seeds"
_CHECKOUT = ("--checkout-missing",)
_REMOTE_OPTIONS = (*_CHECKOUT, "--remote-run-cache")
_MISS = ": remote run cache miss at "
_AGED = 2 * 3600
_KEEP_GOING_RUN = ("repro", "--keep-going", "--json")
# The runs that restore every missing tracked path, whose form each row checks
_FORMED_RUNS = (checkout._RESTORING_RUN, _KEEP_GOING_RUN, checkout._LEAVE_OUT_RUN)
# `pivot run --dry-run` reads no remote row
_REMOTE_SURFACES = {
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


def _helper_with_single(stage: str) -> dict[str, checkout._Surface]:
    """``_REMOTE_SURFACES`` and the predictions of `pivot run <stage>`, which reads no remote
    row, for a family whose runs read none."""
    return {
        **_REMOTE_SURFACES,
        "run_dry_run": checkout._surfaces(stage)["run_dry_run"],
        "run_explain": checkout._Surface(
            ("run", stage, "--explain"), ("run", stage, "--json"), text=True
        ),
    }


_ARTIFACT_SURFACES = _helper_with_single("p/s")
_TREE_SURFACES = _helper_with_single("p/n")
# Each checkout mode under test, by the order that puts it first
_ORDERS = {"copy": ["copy"], "symlink": ["symlink", "copy"], "hardlink": ["hardlink", "copy"]}
# A sweep removes every entry so named, whatever its age; nothing else removes it
_KILLED = f"{cache._CACHE_TEMP_PREFIX}killed0123"


class _Prediction(NamedTuple):
    predicted: dict[str, subprocess.CompletedProcess[str]]
    """Each prediction made, by name."""
    ran: dict[tuple[str, ...], subprocess.CompletedProcess[str]]
    """Each run they predict, by its command."""


def _helper_bytes(avoid: set[str], tag: str) -> bytes:
    """Bytes whose xxhash64, pivot's cache key, starts with none of the prefixes ``avoid``."""
    return next(
        body
        for body in (f"{tag} {index}\n".encode() for index in range(256))
        if xxhash.xxh64(body).hexdigest()[:2] not in avoid
    )


def _helper_files(root: pathlib.Path) -> pathlib.Path:
    return root / ".pivot" / "cache" / "files"


def _helper_copies(
    predicting: pathlib.Path,
    tmp_path: pathlib.Path,
    surfaces: Mapping[str, checkout._Surface],
) -> dict[tuple[str, ...], pathlib.Path]:
    """A copy of the project at ``predicting`` for each run ``surfaces`` predict, by its command,
    and for `pivot repro` where none of those restores every missing tracked path, so that each
    case checks the form of a run that does: the root of each."""
    runs = list(dict.fromkeys(surface.run for surface in surfaces.values()))
    if not set(runs) & set(_FORMED_RUNS):
        runs.append(checkout._RESTORING_RUN)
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
    surfaces: Mapping[str, checkout._Surface],
) -> _Prediction:
    """Each prediction of ``surfaces`` with ``options`` in ``predicting``, each of which must
    leave its workspace, cache and locks as they were, then each run they predict with
    ``options`` in its root of ``runs``."""
    before = _helper_entries(predicting)
    predicted = dict[str, subprocess.CompletedProcess[str]]()
    for name, surface in surfaces.items():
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


def _helper_form(root: pathlib.Path, relpath: str, object_hash: str) -> str:
    """How the tracked path ``relpath`` stands in the project at ``root``: in or as a link to the
    cache's whole tree of a directory, a symlink, a directory, a hard link of its cache object
    ``object_hash`` or a copy."""
    path = root / relpath
    trees = os.path.realpath(root / ".pivot" / "cache" / "trees") + os.sep
    if any(
        link.is_symlink() and os.path.realpath(link).startswith(trees)
        for link in (path, path.parent)
    ):
        return "tree"
    if path.is_symlink():
        return "symlink"
    if path.is_dir():
        return "directory"
    cache_object = cache.get_cache_path(_helper_files(root), object_hash)
    return "hardlink" if path.stat().st_ino == cache_object.stat().st_ino else "copy"


# The last line of a traceback that ends in an OSError of a path
_REFUSAL = re.compile(r"\w+Error: \[Errno \d+\] (?P<why>[^:]+): '(?P<path>.+)'")


def _helper_refusal(failure: str) -> str:
    """The refusal a stage's failure in a run ends with, as ``<strerror>: <path>``, the form in
    which a prediction names an OSError (``exceptions.describe_error``), read from the
    traceback's last line; that line itself where it is no OSError of a path."""
    lines = failure.strip().splitlines()
    last = lines[-1] if lines else ""
    found = _REFUSAL.fullmatch(last)
    return last if found is None else f"{found['why']}: {found['path']}"


def _helper_ran(proc: subprocess.CompletedProcess[str]) -> dict[str, tuple[object, object, object]]:
    """Each stage a run decides, by its outcome, run key and reason: one it blocks behind a
    failure waits; one it starts and then fails, whose reason is its failure's traceback, by the
    refusal that failure ends with (``_helper_refusal``); one fail-fast cancels, never decided,
    is left out."""
    found = dict[str, tuple[object, object, object]]()
    for stage, event in helpers.completed_stages(proc.stdout).items():
        if event["status"] == "blocked":
            found[stage] = ("waits", None, None)
        elif event["status"] == "failed" and event.get("outcome") == "run":
            refusal = _helper_refusal(str(event.get("reason", "")))
            found[stage] = ("run", event.get("run_key"), refusal)
        elif event["status"] != "cancelled":
            found[stage] = (event.get("outcome"), event.get("run_key"), event.get("reason"))
    return found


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
) -> tuple[str, dict[str, tuple[object, object, str | None]], list[str]]:
    """What a command decides: the error it ends with, each of ``stages`` (a waiting stage by its
    outcome alone, as a run gives one it blocks no reason of its waiting) and each line naming a
    remote row's miss, each root read as ``<root>``. A run that fails a stage exits 1 where its
    prediction, which runs none, exits 0: the run's exit code is its own check."""
    return (
        keep_going_agreement._error(proc.stderr, roots),
        {
            stage: ("waits", None, None)
            if outcome == "waits"
            else (outcome, run_key, keep_going_agreement._normal(str(reason), roots))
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
    surfaces: Mapping[str, checkout._Surface],
) -> list[str]:
    """Each prediction that decides otherwise than the run it predicts (``_helper_seen``), with
    what each gives and the prediction's output. A stage the run cancels is no stage of either.
    The state before the run fixes the refusal a stage the run starts and then fails on, so the
    prediction's reason for it must name that refusal (``_helper_ran``), as its miss of the
    stage's row names the refusal the row's download meets."""
    found = list[str]()
    for name, surface in surfaces.items():
        proc, done = measured.predicted[name], measured.ran[surface.run]
        events = helpers.completed_stages(done.stdout)
        decided = _helper_ran(done)
        failing = {
            stage
            for stage, event in events.items()
            if event["status"] == "failed" and event.get("outcome") == "run"
        }
        cancelled = set(events) - set(decided)
        roots = (predicting, runs[surface.run])
        stages = dict[str, tuple[object, object, object]]()
        for stage, (outcome, run_key, reason) in _helper_predicted(surface, proc).items():
            if stage in cancelled:
                continue
            refusal = decided[stage][2] if stage in failing else None
            named = refusal is not None and keep_going_agreement._normal(
                str(refusal), roots
            ) in keep_going_agreement._normal(str(reason), roots)
            stages[stage] = (outcome, run_key, refusal if named else reason)
        seen = _helper_seen(proc, stages, roots)
        expected = _helper_seen(done, decided, roots)
        if seen != expected:
            found.append(
                f"{name} gives {seen}\nits run gives {expected}\n{proc.stdout}{proc.stderr}"
            )
    return found


def _helper_formed(
    runs: Mapping[tuple[str, ...], pathlib.Path], measured: _Prediction
) -> list[tuple[pathlib.Path, subprocess.CompletedProcess[str]]]:
    """The root and the run of each of ``runs`` that restores every missing tracked path."""
    return [(root, measured.ran[run]) for run, root in runs.items() if run in _FORMED_RUNS]


# =============================================================================
# The rows and the cases each test runs
# =============================================================================


class _SweepCase(NamedTuple):
    order: list[str]
    """``cache.checkout_mode``, the mode under test first."""
    owner: str
    """The tracked file the prefix lock's open reaches."""
    link: str
    """The lock's link text; ``{root}`` is the project root."""
    removed: str
    """The tracked path deleted before the commands, or nothing."""
    linked: bool
    """Whether the owner stands as the symlink to its object a SYMLINK restore makes."""
    aged: bool
    """Whether the owner's object is two hours old, so that a lock through it is due a sweep."""
    left: tuple[str, ...]
    """The temporaries a killed process left in the lock's prefix."""
    prefix_mode: int
    owner_form: str
    """How the owner holds its object's bytes after the run (``_helper_form``)."""


_LOCK_OWNER = "data/lock-owner"
_DIR_OWNER = "data/d/lock"


def _helper_sweep_rows() -> dict[str, _SweepCase]:
    owned = (_LOCK_OWNER, "{root}/" + _LOCK_OWNER)
    # 0o300 lets this user write and search the prefix but not list it
    rows = {
        f"sweep-{mode}-{row}": _SweepCase(
            order, *owned, removed, False, False, left, prefix_mode, form
        )
        for mode, order in _ORDERS.items()
        for row, removed, left, prefix_mode, form in (
            ("restored", _LOCK_OWNER, (), 0o755, mode),
            ("killed-temporary", _LOCK_OWNER, (_KILLED,), 0o755, mode),
            ("unreadable-prefix", _LOCK_OWNER, (_KILLED,), 0o300, mode),
            ("owner-present-control", "", (_KILLED,), 0o300, "copy"),
        )
    }
    symlink = _ORDERS["symlink"]
    rows["sweep-symlink-aged-restored"] = _SweepCase(
        symlink, *owned, _LOCK_OWNER, False, True, (_KILLED,), 0o755, "symlink"
    )
    rows["sweep-symlink-aged-owner-present-control"] = _SweepCase(
        symlink, *owned, "", True, True, (_KILLED,), 0o755, "symlink"
    )
    tree = (_DIR_OWNER, "../../../../" + _DIR_OWNER)
    rows["sweep-tree-owner-restored"] = _SweepCase(
        symlink, *tree, "data/d", False, False, (_KILLED,), 0o755, "tree"
    )
    rows["sweep-tree-owner-present-control"] = _SweepCase(
        symlink, *tree, "", False, False, (_KILLED,), 0o755, "copy"
    )
    return rows


_SWEEP_ROWS = _helper_sweep_rows()


class _InodeCase(NamedTuple):
    order: list[str]
    second: str
    """What the second lock reaches: data/b holding data/a's bytes (``same``) or its own
    (``own``), or p/second's output, which the run restores after its first staging
    (``output``), data/a then holding that output's bytes."""
    aged: bool
    """Whether data/a's object is two hours old, so that the first lock is due a sweep."""
    later: str
    """The stage whose output's prefix the second lock is in."""
    second_form: str
    """How the second lock's file holds its object's bytes after the run (``_helper_form``)."""


_INODE_ROWS = {
    "inode-shared-aged": _InodeCase(["hardlink"], "same", True, "p/second", "hardlink"),
    "inode-copied-after-touch": _InodeCase(["hardlink", "copy"], "output", True, "p/third", "copy"),
    "inode-own-object-control": _InodeCase(["hardlink"], "own", True, "p/second", "hardlink"),
    "inode-fresh-control": _InodeCase(["hardlink"], "same", False, "p/second", "hardlink"),
}


class _ArtifactCase(NamedTuple):
    order: list[str]
    target: str
    """The artifact lock's link text; ``{root}`` is the project root."""
    removed: str
    """The tracked path deleted before the commands, or nothing."""
    refused: bool
    """Whether the run's open of the lock to read and write is refused, failing p/s."""
    checked: str
    """The tracked path whose form the run leaves (``form``)."""
    checked_bytes: bytes
    """The bytes of ``checked``, a file, whose object its form and links are read against."""
    form: str
    """How ``checked`` stands after the run (``_helper_form``)."""
    links: int = 0
    """The link count ``checked``'s object is raised to before the commands, by hard links beside
    the project; 0 leaves it as tracked."""
    restored: int = 0
    """The hard links of that object the run's restore makes, which its link count gains."""


_OWN = "data/raw/own.txt"
_OWN_BYTES = b"lock owner\n"
_OWN_LINK = "{root}/" + _OWN
_LINKED = "data/b"
_LINKED_BYTES = b"pivot hard-link limit owner\n"
# 130 and 10 empty files: one object, which each member's restore links again
_MANY = {f"data/e/f{index:03d}": b"" for index in range(130)}
_FEW = {f"data/e10/f{index:03d}": b"" for index in range(10)}
# glibc answers PC_LINK_MAX with 127 on a filesystem it does not know (tmpfs among them), whose
# kernel makes more links: these rows' objects reach and pass that count
_LINK_MAX = 127
_ARTIFACT_ROWS = {
    "artifact-copy-restored": _ArtifactCase(
        _ORDERS["copy"], _OWN_LINK, _OWN, False, _OWN, _OWN_BYTES, "copy"
    ),
    "artifact-hardlink-restored": _ArtifactCase(
        _ORDERS["hardlink"], _OWN_LINK, _OWN, True, _OWN, _OWN_BYTES, "hardlink", restored=1
    ),
    "artifact-owner-present-control": _ArtifactCase(
        _ORDERS["copy"], _OWN_LINK, "", False, _OWN, _OWN_BYTES, "copy"
    ),
    "artifact-tree-lock-restored": _ArtifactCase(
        _ORDERS["symlink"], "../../data/d/x.lock", "data/d", True, "data/d", b"", "tree"
    ),
    "artifact-tree-member-restored": _ArtifactCase(
        _ORDERS["symlink"], "../../data/d/f.txt", "data/d", True, "data/d", b"", "tree"
    ),
    "artifact-tree-present-control": _ArtifactCase(
        _ORDERS["symlink"], "../../data/d/x.lock", "", False, "data/d", b"", "directory"
    ),
    "artifact-link-limit-restored": _ArtifactCase(
        ["hardlink"],
        "{root}/" + _LINKED,
        _LINKED,
        True,
        _LINKED,
        _LINKED_BYTES,
        "hardlink",
        links=_LINK_MAX,
        restored=1,
    ),
    "artifact-link-limit-control": _ArtifactCase(
        ["hardlink"],
        "{root}/" + _LINKED,
        _LINKED,
        True,
        _LINKED,
        _LINKED_BYTES,
        "hardlink",
        links=1,
        restored=1,
    ),
    "artifact-link-limit-members-restored": _ArtifactCase(
        ["hardlink"],
        "{root}/data/e/f129",
        "data/e",
        True,
        "data/e/f129",
        b"",
        "hardlink",
        restored=len(_MANY),
    ),
    "artifact-link-limit-members-control": _ArtifactCase(
        ["hardlink"],
        "{root}/data/e10/f009",
        "data/e10",
        True,
        "data/e10/f009",
        b"",
        "hardlink",
        restored=len(_FEW),
    ),
}


class _PrefixDirCase(NamedTuple):
    order: list[str]
    removed: bool
    """Whether the tracked directory the prefix links to is deleted before the commands."""
    whole_tree: bool
    """Whether the cache holds its whole tree, which a SYMLINK restore links, read-only."""
    form: str
    """How the tracked directory stands after the run (``_helper_form``)."""
    staged: bool
    """Whether the run stages p/first's object in it and restores every stage from its row."""


_PREFIX_DIR_ROWS = {
    "prefix-dir-copy-restored": _PrefixDirCase(_ORDERS["copy"], True, False, "directory", True),
    "prefix-dir-tree-restored": _PrefixDirCase(_ORDERS["symlink"], True, True, "tree", False),
    "prefix-dir-present-control": _PrefixDirCase(_ORDERS["copy"], False, False, "directory", True),
}


class _TempLockCase(NamedTuple):
    shape: str
    """What the lock links to: the file .pivot_tmp_y (``file``) or the file lock in the
    directory .pivot_tmp_d (``directory``), both pivot temporaries in the lock's prefix."""
    aged: bool
    """Whether the temporary is two hours old, so that the lock is due a sweep, which removes it."""


_TEMP_LOCK_ROWS = {
    "temp-lock-file-aged": _TempLockCase("file", True),
    "temp-lock-directory-aged": _TempLockCase("directory", True),
    "temp-lock-fresh-control": _TempLockCase("file", False),
}


class _OutputLockCase(NamedTuple):
    held: bool
    """Whether p/first's output object is in the cache before the commands, not only on the
    remote."""


_OUTPUT_LOCK_ROWS = {
    "output-lock-object-downloaded": _OutputLockCase(False),
    "output-lock-object-held-control": _OutputLockCase(True),
}


class _TreeCase(NamedTuple):
    options: tuple[str, ...]
    marked: bool
    """Whether p/d's whole tree keeps its completion marker, so the run links it unchecked."""
    aged: bool
    """Whether the tree's prefix lock reaches a temporary two hours old, due a sweep."""


_TREE_ROWS = {
    f"tree-{row}{suffix}": _TreeCase(options, marked, aged)
    for suffix, options in (("", ()), ("-checkout-missing", _CHECKOUT))
    for row, marked, aged in (
        ("unmarked-aged", False, True),
        ("marked-control", True, True),
        ("fresh-control", False, False),
    )
}

# Each family's rows, each the case of its family's fields, with the predictions it takes
_FAMILIES: tuple[tuple[Mapping[str, tuple[object, ...]], Mapping[str, checkout._Surface]], ...] = (
    (_SWEEP_ROWS, _REMOTE_SURFACES),
    (_INODE_ROWS, _REMOTE_SURFACES),
    (_ARTIFACT_ROWS, _ARTIFACT_SURFACES),
    (_PREFIX_DIR_ROWS, _REMOTE_SURFACES),
    (_TEMP_LOCK_ROWS, _REMOTE_SURFACES),
    (_OUTPUT_LOCK_ROWS, _REMOTE_SURFACES),
    (_TREE_ROWS, _TREE_SURFACES),
)
# The rows a defect was shown on; between them, their fixed cases meet each prediction of a family
_REGRESSIONS = frozenset(
    {
        "sweep-copy-unreadable-prefix",
        "sweep-hardlink-unreadable-prefix",
        "sweep-symlink-restored",
        "sweep-symlink-killed-temporary",
        "sweep-symlink-unreadable-prefix",
        "sweep-symlink-aged-restored",
        "sweep-tree-owner-restored",
        "inode-shared-aged",
        "inode-copied-after-touch",
        "artifact-copy-restored",
        "artifact-hardlink-restored",
        "artifact-tree-lock-restored",
        "artifact-tree-member-restored",
        "artifact-link-limit-restored",
        "artifact-link-limit-members-restored",
        "prefix-dir-copy-restored",
        "prefix-dir-tree-restored",
        "temp-lock-file-aged",
        "temp-lock-directory-aged",
        "output-lock-object-downloaded",
        "tree-unmarked-aged",
        "tree-unmarked-aged-checkout-missing",
    }
)
# The rows that run only where the range PIVOT_DIFFERENTIAL_SEEDS names them: the rows of the
# normal test job hold between them each value each of these takes of its family's fields
# (``_values``)
_SEEDED_ONLY = frozenset(
    {
        "sweep-copy-restored",
        "sweep-copy-killed-temporary",
        "sweep-copy-owner-present-control",
        "sweep-hardlink-restored",
        "sweep-hardlink-killed-temporary",
        "sweep-hardlink-owner-present-control",
        "sweep-symlink-owner-present-control",
        "sweep-tree-owner-present-control",
        "artifact-owner-present-control",
        "tree-marked-control-checkout-missing",
        "tree-fresh-control-checkout-missing",
    }
)
# The rows whose form needs a user the filesystem refuses: an unlistable prefix, a read-only
# lock or tree
_AS_A_USER = frozenset(
    {
        *(row for row, case in _SWEEP_ROWS.items() if not case.prefix_mode & stat.S_IRUSR),
        *_INODE_ROWS,
        *(row for row, case in _ARTIFACT_ROWS.items() if case.refused),
        "prefix-dir-tree-restored",
    }
)


class _Pair(NamedTuple):
    """A case of the full grid: a row and one of its family's predictions, both by name."""

    row: str
    surface: str

    @override
    def __str__(self) -> str:
        return f"{self.row}:{self.surface}"


_FULL = [
    _Pair(row, surface) for rows, surfaces in _FAMILIES for row in rows for surface in surfaces
]


def _values(case: tuple[object, ...]) -> set[str]:
    """Each value ``case``, a row's case, takes of its family's fields, by the field's place."""
    return {f"{index} {value!r}" for index, value in enumerate(case)}


def _fixed() -> list[_Pair]:
    """Each row but those of ``_SEEDED_ONLY`` with the two predictions of one run command, the
    commands of its family taken in turn down its regression rows, then down its other rows;
    where a family has fewer regression rows than run commands, its regression rows take the rest
    in turn, so some regression row meets each of its predictions."""
    pairs = list[_Pair]()
    for rows, surfaces in _FAMILIES:
        commands = list(dict.fromkeys(surface.run for surface in surfaces.values()))
        regressions = [row for row in rows if row in _REGRESSIONS]
        others = [row for row in rows if row not in _REGRESSIONS | _SEEDED_ONLY]
        taken = [
            (regressions[index % len(regressions)], commands[index % len(commands)])
            for index in range(max(len(regressions), len(commands)))
        ]
        taken += [
            (row, commands[(len(taken) + index) % len(commands)])
            for index, row in enumerate(others)
        ]
        pairs += [
            _Pair(row, name)
            for row, run in taken
            for name, surface in surfaces.items()
            if surface.run == run
        ]
    return pairs


_FIXED = _fixed()


def _params(rows: Mapping[str, object]) -> list[ParameterSet]:
    """Each of ``rows`` the cases (``helpers.seeded_cases``) hold, with the predictions they make
    on it."""
    chosen = dict[str, list[str]]()
    for pair in helpers.seeded_cases(_FULL, _FIXED):
        if pair.row in rows:
            chosen.setdefault(pair.row, []).append(pair.surface)
    marked = pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes any file")
    return [
        pytest.param(row, tuple(names), id=row, marks=[marked] if row in _AS_A_USER else [])
        for row, names in chosen.items()
    ]


# =============================================================================
# The chain whose clone A pushed its rows, and its clone B
# =============================================================================


class _Pushed(NamedTuple):
    """The chain project (``shared._clones``) whose clone A ran and pushed its rows and objects:
    the directory holding clone B, which holds no lock, row or stage output, and its home; the
    remote, on this process's moto server; clone A's run key of each stage, the hash and bytes of
    each stage's output; the bytes of each tracked file of clone B (``_helper_pushed_seed``) and
    the hash of its directory data/d."""

    template: pathlib.Path
    home: pathlib.Path
    remote: buckets.Remote
    keys: dict[str, str]
    outputs: dict[str, str]
    produced: dict[str, bytes]
    owners: dict[str, bytes]
    tree: str


def _helper_whole_tree(root: pathlib.Path, tracked: pathlib.Path) -> str:
    """Put in the cache of the project at ``root`` the whole tree of tracked directory
    ``tracked``, as a SYMLINK commit of a stage output with the same files leaves it
    (``helpers.cache_whole_tree``), its root read-only (0o555); return the directory's hash."""
    helpers.cache_whole_tree(root, tracked)
    record = track.read_pvt_file(track.get_pvt_path(tracked))
    assert record is not None
    tree = cache.tree_path(_helper_files(root), record["hash"])
    assert stat.S_IMODE(tree.stat().st_mode) == 0o555, tree
    return record["hash"]


def _helper_pushed_seed(base: pathlib.Path, endpoint: str) -> dict[str, Any]:
    """The chain committed and cloned twice under ``base`` with a fresh bucket on the moto server
    at ``endpoint`` as its remote; clone A ran it and pushed its objects and rows there. Clone B
    tracks (copied) data/lock-owner and the directory data/d holding the file lock, each object in
    a prefix no stage's output object is in, and the cache holds data/d's whole tree, as a SYMLINK
    commit leaves it. Recorded as clone B's directory and home relative to ``base``, the run keys,
    the outputs, the tracked bytes, data/d's hash and the bucket (``agreement._bucket_record``)."""
    base.mkdir()
    bucket = buckets.s3_bucket(endpoint)
    made = shared._clones(base, bucket.remote)
    keys = shared._run_and_push(made, bucket.remote)
    outputs = {
        stage: content_hash
        for stage in shared._CHAIN
        for content_hash in shared._output_hashes(made.a, stage)
    }
    stage_prefixes = {content_hash[:2] for content_hash in outputs.values()}
    taken = set(stage_prefixes)
    owners = dict[str, str]()
    for relpath in (_LOCK_OWNER, _DIR_OWNER):
        body = _helper_bytes(taken, relpath)
        taken.add(xxhash.xxh64(body).hexdigest()[:2])
        owners[relpath] = body.decode()
        (made.b / relpath).parent.mkdir(parents=True, exist_ok=True)
        (made.b / relpath).write_bytes(body)
    agreement._configure(made.b, {"cache.checkout_mode": ["copy"]})
    helpers.ok(helpers.run_pivot(made.b, made.home, "track", _LOCK_OWNER, "data/d"))
    tree = _helper_whole_tree(made.b, made.b / "data" / "d")
    files = _helper_files(made.b)
    assert [prefix for prefix in stage_prefixes if (files / prefix).exists()] == []
    return {
        "template": str(made.b.parent.relative_to(base)),
        "home": str(made.home.relative_to(base)),
        "keys": keys,
        "outputs": outputs,
        "produced": {
            stage: (made.a / "data" / f"{stage}.txt").read_text() for stage in shared._CHAIN
        },
        "owners": owners,
        "tree": tree,
        **agreement._bucket_record(bucket),
    }


@pytest.fixture(scope="module")
def pushed(tmp_path_factory: pytest.TempPathFactory, moto_services: dict[str, str]) -> _Pushed:
    base = helpers.shared_directory(tmp_path_factory, _SEEDS) / "pushed"
    record = helpers.built_once(
        base, functools.partial(_helper_pushed_seed, endpoint=moto_services["s3"])
    )
    bucket, _ = agreement._RemoteSeeds(base, moto_services["s3"])._bucket(record)
    return _Pushed(
        base / record["template"],
        base / record["home"],
        bucket.remote,
        record["keys"],
        record["outputs"],
        {stage: text.encode() for stage, text in record["produced"].items()},
        {relpath: text.encode() for relpath, text in record["owners"].items()},
        record["tree"],
    )


def _helper_pushed_project(
    pushed: _Pushed, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy of clone B under ``tmp_path / "predicting"`` and of its home: their paths."""
    helpers.copy_tree(pushed.template, tmp_path / "predicting")
    helpers.copy_tree(pushed.home, tmp_path / "home")
    return tmp_path / "predicting" / "project", tmp_path / "home"


def _helper_object(root: pathlib.Path, body: bytes) -> pathlib.Path:
    return cache.get_cache_path(_helper_files(root), xxhash.xxh64(body).hexdigest())


def _helper_temporaries(prefix: pathlib.Path) -> list[str]:
    return [name for name in _helper_names(prefix) if name.startswith(cache._CACHE_TEMP_PREFIX)]


def _helper_assert_restored(pushed: _Pushed, ran: subprocess.CompletedProcess[str]) -> None:
    """The run exited 0 and restored every stage from its row at clone A's key."""
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _helper_ran(ran) == {
        stage: ("run_cache", pushed.keys[stage], "remote run cache") for stage in shared._CHAIN
    }, ran.stdout + ran.stderr


# =============================================================================
# A cache prefix lock that reaches a restored file
# =============================================================================


def _helper_prefix(root: pathlib.Path, pushed: _Pushed) -> pathlib.Path:
    return _helper_files(root) / pushed.outputs["p/first"][:2]


def _helper_sweep_project(
    pushed: _Pushed, case: _SweepCase, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy of clone B and its home (``_helper_pushed_project``), checked out in
    ``case.order``, whose p/first object's prefix holds the lock, linked as ``case.link`` says,
    and ``case.left``."""
    root, home = _helper_pushed_project(pushed, tmp_path)
    agreement._configure(root, {"cache.checkout_mode": case.order})
    owner = root / case.owner
    owner_object = _helper_object(root, pushed.owners[case.owner])
    if case.linked:
        owner.unlink()
        owner.symlink_to(owner_object)
    # The lock records the mtime of the file its open reaches, which the run's restore of the
    # owner takes from its object or the tree's member: fresh, or over an hour old with ``aged``
    for path in (owner, owner_object, cache.tree_path(_helper_files(root), pushed.tree) / "lock"):
        os.utime(path)
    if case.aged:
        aged = time.time() - _AGED
        os.utime(owner_object, (aged, aged))
    prefix = _helper_prefix(root, pushed)
    prefix.mkdir()
    (prefix / cache.PREFIX_LOCK).symlink_to(case.link.format(root=root))
    for name in case.left:
        (prefix / name).write_bytes(b"half a download\n")
    if case.removed:
        removal.clear_path(root / case.removed)
    return root, home


def _helper_assert_swept(
    pushed: _Pushed, case: _SweepCase, root: pathlib.Path, ran: subprocess.CompletedProcess[str]
) -> None:
    """The run in ``root`` restored every stage from its row at clone A's key, the owner as
    ``case.owner_form`` says, and p/first's object into the lock's prefix, through the lock, left
    as it was; it swept the prefix's killed temporaries where the owner's object is over an hour
    old, and left no staging file."""
    owner = root / case.owner
    prefix = _helper_prefix(root, pushed)
    body = pushed.owners[case.owner]
    _helper_assert_restored(pushed, ran)
    assert owner.read_bytes() == body
    assert _helper_form(root, case.owner, xxhash.xxh64(body).hexdigest()) == case.owner_form
    assert os.readlink(prefix / cache.PREFIX_LOCK) == case.link.format(root=root)
    target = cache.get_cache_path(_helper_files(root), pushed.outputs["p/first"])
    assert stat.S_ISREG(os.lstat(target).st_mode), "the run downloaded p/first's object"
    assert _helper_temporaries(prefix) == ([] if case.aged else list(case.left))
    assert stat.S_IMODE(os.lstat(prefix).st_mode) == case.prefix_mode


@pytest.mark.parametrize(("row", "chosen"), _params(_SWEEP_ROWS))
def test_predictions_agree_where_a_prefix_lock_reaches_a_file_the_run_restores(
    tmp_path: pathlib.Path, pushed: _Pushed, row: str, chosen: tuple[str, ...]
) -> None:
    """The run restores the owner before any stage, then downloads p/first's object through the
    lock that reaches it: it sweeps the prefix only where the owner's object is over an hour old,
    keeping a killed temporary otherwise, and a prefix it can write and search but not list
    refuses nothing where it sweeps nothing. It restores every stage from its row. Each
    prediction writes nothing and decides each stage as its run does, with the same outcome, run
    key and reason, the same error and the same row misses."""
    case = _SWEEP_ROWS[row]
    surfaces = {name: _REMOTE_SURFACES[name] for name in chosen}
    predicting, home = _helper_sweep_project(pushed, case, tmp_path)
    runs = _helper_copies(predicting, tmp_path, surfaces)
    for root in (predicting, *runs.values()):
        _helper_prefix(root, pushed).chmod(case.prefix_mode)

    measured = _helper_measure(predicting, runs, home, _REMOTE_OPTIONS, pushed.remote.env, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_swept(pushed, case, root, ran)
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# Two prefix locks that reach one inode, which the first's sweep touches
# =============================================================================


class _Inodes(NamedTuple):
    """The prefixes of an inode row's two locks, the file the second reaches, and the hashes of
    data/a's object and of that file's."""

    first: str
    second: str
    second_path: str
    a_hash: str
    second_hash: str


def _helper_inode_project(
    pushed: _Pushed, case: _InodeCase, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path, _Inodes]:
    """A copy of clone B and its home (``_helper_pushed_project``), checked out in
    ``case.order``, tracking data/a and, unless ``case.second`` is ``output``, data/b, both
    deleted; p/first's object's prefix holds a lock linked to data/a, and the prefix of
    ``case.later``'s object one linked to what ``case.second`` names; each prefix holds a killed
    temporary."""
    root, home = _helper_pushed_project(pushed, tmp_path)
    agreement._configure(root, {"cache.checkout_mode": case.order})
    taken = {content_hash[:2] for content_hash in pushed.outputs.values()}
    first, second = pushed.outputs["p/first"][:2], pushed.outputs[case.later][:2]
    assert first != second
    a_bytes = (
        pushed.produced["p/second"] if case.second == "output" else _helper_bytes(taken, "inode a")
    )
    a_hash = xxhash.xxh64(a_bytes).hexdigest()
    data_a = root / "data" / "a"
    data_a.write_bytes(a_bytes)
    # data/a's record and object are executable, so a hard link restores it; p/second's output,
    # not executable, its restore copies
    data_a.chmod(0o755 if case.second == "output" else 0o644)
    helpers.ok(helpers.run_pivot(root, home, "track", "data/a"))
    b_bytes = {
        "same": a_bytes,
        "own": _helper_bytes(taken | {a_hash[:2]}, "inode b"),
        "output": b"",
    }[case.second]
    second_path = "data/p/second.txt" if case.second == "output" else "data/b"
    if b_bytes:
        (root / "data" / "b").write_bytes(b_bytes)
        helpers.ok(helpers.run_pivot(root, home, "track", "data/b"))
    files = _helper_files(root)
    for prefix, owner in ((first, data_a), (second, root / second_path)):
        (files / prefix).mkdir(exist_ok=True)
        (files / prefix / cache.PREFIX_LOCK).symlink_to(owner)
        (files / prefix / _KILLED).write_bytes(b"half a download\n")
    for path in (data_a, root / "data" / "b"):
        path.unlink(missing_ok=True)
    if case.aged:
        aged = time.time() - _AGED
        os.utime(cache.get_cache_path(files, a_hash), (aged, aged))
    second_hash = xxhash.xxh64(b_bytes).hexdigest() if b_bytes else a_hash
    return root, home, _Inodes(first, second, second_path, a_hash, second_hash)


def _helper_assert_touched(
    pushed: _Pushed,
    case: _InodeCase,
    root: pathlib.Path,
    inodes: _Inodes,
    ran: subprocess.CompletedProcess[str],
) -> None:
    """The run in ``root`` restored every stage from its row at clone A's key, data/a as a hard
    link of its object and the second lock's file as ``case.second_form`` says; it swept the first
    prefix only where data/a's object is over an hour old, and the second never, its sweep's touch
    of that object reaching every hard link of it."""
    files = _helper_files(root)
    _helper_assert_restored(pushed, ran)
    assert _helper_temporaries(files / inodes.first) == ([] if case.aged else [_KILLED])
    assert _helper_temporaries(files / inodes.second) == [_KILLED]
    assert stat.S_IMODE(os.lstat(files / inodes.second).st_mode) == 0o300
    assert _helper_form(root, "data/a", inodes.a_hash) == "hardlink"
    assert _helper_form(root, inodes.second_path, inodes.second_hash) == case.second_form


@pytest.mark.parametrize(("row", "chosen"), _params(_INODE_ROWS))
def test_predictions_agree_where_two_prefix_locks_reach_one_restored_inode(
    tmp_path: pathlib.Path, pushed: _Pushed, row: str, chosen: tuple[str, ...]
) -> None:
    """The run restores data/a (and data/b) before any stage. p/first's staging opens its prefix
    lock through data/a: over an hour old, the object is swept and the sweep touches its inode.
    The later stage's staging opens the other lock, in a prefix this user can write and search
    but not list, through a hard link of the same inode, or a copy restored after the touch: it
    finds the touch and sweeps nothing. Each prediction writes nothing and decides each stage as
    its run does."""
    case = _INODE_ROWS[row]
    surfaces = {name: _REMOTE_SURFACES[name] for name in chosen}
    predicting, home, inodes = _helper_inode_project(pushed, case, tmp_path)
    runs = _helper_copies(predicting, tmp_path, surfaces)
    for root in (predicting, *runs.values()):
        (_helper_files(root) / inodes.second).chmod(0o300)

    measured = _helper_measure(predicting, runs, home, _REMOTE_OPTIONS, pushed.remote.env, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_touched(pushed, case, root, inodes, ran)
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# A cache prefix directory that is a link to a restored tracked directory
# =============================================================================


def _helper_prefix_dir_project(
    pushed: _Pushed, case: _PrefixDirCase, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy of clone B and its home (``_helper_pushed_project``), checked out in
    ``case.order``, tracking the directory data/<prefix> of p/first's object, whose prefix
    directory in the cache is a link to it."""
    root, home = _helper_pushed_project(pushed, tmp_path)
    agreement._configure(root, {"cache.checkout_mode": case.order})
    first = pushed.outputs["p/first"][:2]
    tracked = root / "data" / first
    tracked.mkdir()
    taken = {content_hash[:2] for content_hash in pushed.outputs.values()}
    (tracked / "m.txt").write_bytes(_helper_bytes(taken, "prefix directory member"))
    helpers.ok(helpers.run_pivot(root, home, "track", f"data/{first}"))
    if case.whole_tree:
        _helper_whole_tree(root, tracked)
    prefix = _helper_prefix(root, pushed)
    assert not os.path.lexists(prefix), "the track left an object in p/first's object's prefix"
    prefix.symlink_to(f"../../../data/{first}")
    if case.removed:
        removal.clear_path(tracked)
    return root, home


def _helper_assert_linked(
    pushed: _Pushed,
    case: _PrefixDirCase,
    root: pathlib.Path,
    ran: subprocess.CompletedProcess[str],
) -> None:
    """The run in ``root`` left the tracked directory as ``case.form`` says. Where
    ``case.staged``, it restored every stage from its row, staging p/first's object in that
    directory; elsewhere the directory refuses the staging of p/first's object, so p/first runs,
    then fails on the open of the prefix lock to stage its own output there, blocking the later
    stages."""
    first = pushed.outputs["p/first"][:2]
    assert _helper_form(root, f"data/{first}", "") == case.form
    if case.staged:
        _helper_assert_restored(pushed, ran)
        target = cache.get_cache_path(_helper_files(root), pushed.outputs["p/first"])
        assert stat.S_ISREG(os.lstat(target).st_mode), "the run staged p/first's object"
    else:
        refused = f"Permission denied: {_helper_prefix(root, pushed) / cache.PREFIX_LOCK}"
        waits = ("waits", None, None)
        assert (ran.returncode, _helper_ran(ran)) == (
            1,
            {
                "p/first": ("run", pushed.keys["p/first"], refused),
                "p/second": waits,
                "p/third": waits,
            },
        ), ran.stdout + ran.stderr


@pytest.mark.parametrize(("row", "chosen"), _params(_PREFIX_DIR_ROWS))
def test_predictions_agree_where_a_cache_prefix_is_a_link_to_a_directory_the_run_restores(
    tmp_path: pathlib.Path, pushed: _Pushed, row: str, chosen: tuple[str, ...]
) -> None:
    """The run restores the tracked directory before any stage, then stages p/first's object in
    the prefix directory that links to it: a restored copy takes it; a link to the cache's
    read-only whole tree refuses it. Each prediction writes nothing and decides each stage as its
    run does."""
    case = _PREFIX_DIR_ROWS[row]
    surfaces = {name: _REMOTE_SURFACES[name] for name in chosen}
    predicting, home = _helper_prefix_dir_project(pushed, case, tmp_path)
    runs = _helper_copies(predicting, tmp_path, surfaces)

    measured = _helper_measure(predicting, runs, home, _REMOTE_OPTIONS, pushed.remote.env, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_linked(pushed, case, root, ran)
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# A cache prefix lock that reaches a temporary the run's sweep removes
# =============================================================================

# These rows restore no tracked path: the run reads the remote's rows alone
_ROWS_ONLY = ("--remote-run-cache",)


def _helper_stale_lock(prefix: pathlib.Path, shape: str, aged: bool) -> pathlib.Path:
    """Make the lock of ``prefix`` a relative link to a temporary of pivot's own name in it (the
    file .pivot_tmp_y, or the file lock in the directory .pivot_tmp_d, as ``shape`` says), two
    hours old where ``aged``; return the temporary, which a sweep removes."""
    lock = prefix / cache.PREFIX_LOCK
    lock.unlink(missing_ok=True)
    temporary = prefix / f"{cache._CACHE_TEMP_PREFIX}{'y' if shape == 'file' else 'd'}"
    target = temporary
    if shape == "directory":
        temporary.mkdir()
        target = temporary / "lock"
    target.write_text("stale\n")
    lock.symlink_to(target.relative_to(prefix))
    if aged:
        then = time.time() - _AGED
        for path in (target, temporary):
            os.utime(path, (then, then))
    return temporary


@pytest.mark.parametrize(("row", "chosen"), _params(_TEMP_LOCK_ROWS))
def test_predictions_agree_where_a_prefix_lock_reaches_a_temporary_its_sweep_removes(
    tmp_path: pathlib.Path, pushed: _Pushed, row: str, chosen: tuple[str, ...]
) -> None:
    """p/first's object's prefix lock links to a temporary in that prefix. Two hours old, the
    run's download sweeps the prefix, removing the temporary the lock reaches, and sets the
    sweep's time through the lock it holds open; fresh, it sweeps nothing. It restores every
    stage from its row. Each prediction writes nothing and decides each stage as its run does."""
    case = _TEMP_LOCK_ROWS[row]
    surfaces = {name: _REMOTE_SURFACES[name] for name in chosen}
    predicting, home = _helper_pushed_project(pushed, tmp_path)
    prefix = _helper_prefix(predicting, pushed)
    prefix.mkdir()
    temporary = _helper_stale_lock(prefix, case.shape, case.aged).relative_to(predicting)
    runs = _helper_copies(predicting, tmp_path, surfaces)

    measured = _helper_measure(predicting, runs, home, _ROWS_ONLY, pushed.remote.env, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_restored(pushed, ran)
        assert os.path.lexists(root / temporary) != case.aged, "the run sweeps where it is due"
        target = cache.get_cache_path(_helper_files(root), pushed.outputs["p/first"])
        assert stat.S_ISREG(os.lstat(target).st_mode), "the run downloaded p/first's object"
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# A cache prefix lock that reaches a hard link of an object the run downloads
# =============================================================================

_FIRST_OUTPUT = "data/p/first.txt"


def _helper_output_lock_project(
    pushed: _Pushed, case: _OutputLockCase, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """A copy of clone B and its home (``_helper_pushed_project``), hard links first among its
    checkout modes, whose p/second object's prefix holds a lock linked to p/first's output, and
    whose cache holds p/first's object where ``case.held``."""
    root, home = _helper_pushed_project(pushed, tmp_path)
    agreement._configure(root, {"cache.checkout_mode": _ORDERS["hardlink"]})
    first, second = pushed.outputs["p/first"], pushed.outputs["p/second"]
    assert first[:2] != second[:2]
    prefix = _helper_files(root) / second[:2]
    prefix.mkdir()
    (prefix / cache.PREFIX_LOCK).symlink_to(root / _FIRST_OUTPUT)
    if case.held:
        first_object = cache.get_cache_path(_helper_files(root), first)
        first_object.parent.mkdir()
        first_object.write_bytes(pushed.produced["p/first"])
        first_object.chmod(0o444)
    return root, home


@pytest.mark.parametrize(("row", "chosen"), _params(_OUTPUT_LOCK_ROWS))
def test_predictions_agree_where_a_prefix_lock_reaches_an_output_linked_to_a_downloaded_object(
    tmp_path: pathlib.Path, pushed: _Pushed, row: str, chosen: tuple[str, ...]
) -> None:
    """With hard links first among the checkout modes, the run downloads p/first's object from
    its row and restores p/first's output as a hard link of it; p/second's download then stages
    in its own object's prefix, whose lock links to that output. Each prediction, made before
    the object is in the cache (or, in the control, with it there), writes nothing and decides
    each stage as its run does."""
    case = _OUTPUT_LOCK_ROWS[row]
    surfaces = {name: _REMOTE_SURFACES[name] for name in chosen}
    predicting, home = _helper_output_lock_project(pushed, case, tmp_path)
    first, second = pushed.outputs["p/first"], pushed.outputs["p/second"]
    runs = _helper_copies(predicting, tmp_path, surfaces)

    measured = _helper_measure(predicting, runs, home, _ROWS_ONLY, pushed.remote.env, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_restored(pushed, ran)
        assert _helper_form(root, _FIRST_OUTPUT, first) == "hardlink"
        target = cache.get_cache_path(_helper_files(root), second)
        assert stat.S_ISREG(os.lstat(target).st_mode), "the run downloaded p/second's object"
        lock = _helper_files(root) / second[:2] / cache.PREFIX_LOCK
        assert os.readlink(lock) == str(root / _FIRST_OUTPUT)
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# An artifact lock that reaches a restored file
# =============================================================================

_ARTIFACT_CODE = """\
from pivot import Pipeline, stage


@stage
def s() -> str:
    return "s"


with Pipeline("p") as pipeline:
    s()
"""


class _Owned(NamedTuple):
    """The project of ``_ARTIFACT_CODE`` after its run (``_helper_owned_seed``): the directory
    holding it and its home, p/s's run key and the name of p/s's artifact lock in .pivot/locks."""

    base: pathlib.Path
    key: str
    lock: str


def _helper_owned_seed(base: pathlib.Path) -> dict[str, Any]:
    """The project of ``_ARTIFACT_CODE`` under ``base`` after its run, tracking (copied)
    data/raw/own.txt, data/b, the directory data/d (f.txt, g.txt), whose whole tree the cache
    holds (``_helper_whole_tree``), and the directories data/e and data/e10 of empty files,
    committed. Recorded as p/s's run key and its artifact lock's name, the one file of
    .pivot/locks a sha256 names."""
    base.mkdir()
    root, home = helpers.git_project(base)
    (root / "pipeline.py").write_text(_ARTIFACT_CODE)
    key = agreement._seed(root)["p/s"]
    (lock,) = [
        name for name in os.listdir(root / ".pivot" / "locks") if re.fullmatch("[0-9a-f]{64}", name)
    ]
    agreement._configure(root, {"cache.checkout_mode": ["copy"]})
    for relpath, body in (
        (_OWN, _OWN_BYTES),
        (_LINKED, _LINKED_BYTES),
        ("data/d/f.txt", b"member f\n"),
        ("data/d/g.txt", b"member g\n"),
        *_MANY.items(),
        *_FEW.items(),
    ):
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_bytes(body)
    tracked = (_OWN, _LINKED, "data/d", "data/e", "data/e10")
    helpers.ok(helpers.run_pivot(root, home, "track", *tracked))
    _helper_whole_tree(root, root / "data" / "d")
    for args in (("git", "add", "-A"), ("git", "commit", "-qm", "tracked lock owners")):
        helpers.ok(helpers.run_cli(root, home, *args))
    return {"key": key, "lock": lock}


@pytest.fixture(scope="module")
def owned(tmp_path_factory: pytest.TempPathFactory) -> _Owned:
    base = helpers.shared_directory(tmp_path_factory, _SEEDS) / "owned"
    record = helpers.built_once(base, _helper_owned_seed)
    return _Owned(base, record["key"], record["lock"])


def _helper_artifact_project(
    owned: _Owned, case: _ArtifactCase, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path, int]:
    """A copy of the project and its home under ``tmp_path``, checked out in ``case.order``,
    whose artifact lock of p/s is linked as ``case.target`` says, and whose ``case.checked``
    object has ``case.links`` links; its root, its home and that object's link count."""
    (tmp_path / "predicting").mkdir()
    helpers.copy_tree(owned.base / "project", tmp_path / "predicting" / "project")
    helpers.copy_tree(owned.base / "home", tmp_path / "home")
    root = tmp_path / "predicting" / "project"
    agreement._configure(root, {"cache.checkout_mode": case.order})
    lock = root / ".pivot" / "locks" / owned.lock
    lock.unlink()
    lock.symlink_to(case.target.format(root=root))
    if case.removed:
        removal.clear_path(root / case.removed)
    cache_object = _helper_object(root, case.checked_bytes)
    links = tmp_path / "predicting" / "links"
    links.mkdir()
    for index in range(case.links - cache_object.stat().st_nlink):
        os.link(cache_object, links / f"l{index:03d}")
    found = cache_object.stat().st_nlink
    assert case.links in (0, found), found
    return root, tmp_path / "home", found


def _helper_assert_settled(
    owned: _Owned,
    case: _ArtifactCase,
    root: pathlib.Path,
    links: int,
    ran: subprocess.CompletedProcess[str],
) -> None:
    """The run in ``root`` restored the tracked path, leaving ``case.checked`` as ``case.form``
    says and its object, which had ``links`` links, with ``case.restored`` more, then skipped
    p/s, or failed it where its open of the lock is refused; the lock is left as it was."""
    lock = root / ".pivot" / "locks" / owned.lock
    decided = (
        ("cannot_run", None, f"Permission denied: {lock}")
        if case.refused
        else ("skip", owned.key, "unchanged")
    )
    shown = ran.stdout + ran.stderr
    assert (ran.returncode, _helper_ran(ran)["p/s"]) == (1 if case.refused else 0, decided), shown
    assert (root / _OWN).read_bytes() == _OWN_BYTES
    object_hash = xxhash.xxh64(case.checked_bytes).hexdigest()
    assert _helper_form(root, case.checked, object_hash) == case.form
    cache_object = _helper_object(root, case.checked_bytes)
    assert cache_object.stat().st_nlink == links + case.restored
    assert os.readlink(lock) == case.target.format(root=root)


@pytest.mark.parametrize(("row", "chosen"), _params(_ARTIFACT_ROWS))
def test_predictions_agree_where_an_artifact_lock_reaches_a_path_the_run_restores(
    tmp_path: pathlib.Path, owned: _Owned, row: str, chosen: tuple[str, ...]
) -> None:
    """The run restores the tracked path before any stage; p/s's settle then opens its artifact
    lock to read and write through it. A restored copy keeps the owner write bit, so p/s skips; a
    restored hard link shares its object's read-only mode, whatever that object's link count, and
    a directory restored as a link to the cache's read-only whole tree neither takes a new file
    nor opens a member to write, so the open is refused and p/s fails. Each prediction writes
    nothing and decides p/s as its run does, with the same outcome, run key and reason and the
    same error."""
    case = _ARTIFACT_ROWS[row]
    surfaces = {name: _ARTIFACT_SURFACES[name] for name in chosen}
    predicting, home, links = _helper_artifact_project(owned, case, tmp_path)
    runs = _helper_copies(predicting, tmp_path, surfaces)

    measured = _helper_measure(predicting, runs, home, _CHECKOUT, {}, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_settled(owned, case, root, links, ran)
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


# =============================================================================
# A whole tree whose check stages in a prefix whose lock reaches a temporary
# =============================================================================

# p/n's fingerprint reads a file of p/d's output, which the run restores before deciding p/n
_TREE_CODE = """\
from typing import Annotated

from pivot import Pipeline, directory, no_fingerprint, stage


@stage
def d(raw: str) -> Annotated[dict[str, str], directory]:
    return {'member.txt': raw + 'd\\n'}


@stage
@no_fingerprint(code_deps=['data/p/d/member.txt'])
def n(raw: object) -> str:
    return 'consumer\\n'


with Pipeline('p') as pipeline:
    n(d(pipeline.input('seed.txt')))
"""


class _Trees(NamedTuple):
    """The project of ``_TREE_CODE`` after its run (``_helper_trees_seed``): the directory
    holding it and its home, each stage's run key and the hash of p/d's output, whose whole tree
    the cache holds, marked."""

    base: pathlib.Path
    keys: dict[str, str]
    tree: str


def _helper_trees_seed(base: pathlib.Path) -> dict[str, Any]:
    """The project of ``_TREE_CODE`` under ``base``, run with SYMLINK first among its checkout
    modes, so the cache holds p/d's whole tree, marked complete, and data/p/d links to it.
    Recorded as each stage's run key and p/d's output hash."""
    base.mkdir()
    root, _ = helpers.git_project(base)
    (root / "pipeline.py").write_text(_TREE_CODE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    agreement._configure(root, {"cache.checkout_mode": ["symlink", "hardlink", "copy"]})
    keys = agreement._seed(root)
    (tree,) = shared._output_hashes(root, "p/d")
    path = cache.tree_path(_helper_files(root), tree)
    assert path.is_dir() and cache._tree_layout_marker(path).is_file(), path
    return {"keys": keys, "tree": tree}


@pytest.fixture(scope="module")
def trees(tmp_path_factory: pytest.TempPathFactory) -> _Trees:
    base = helpers.shared_directory(tmp_path_factory, _SEEDS) / "trees"
    record = helpers.built_once(base, _helper_trees_seed)
    return _Trees(base, record["keys"], record["tree"])


def _helper_tree_project(
    trees: _Trees, case: _TreeCase, tmp_path: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A copy of the project and its home under ``tmp_path`` without data/p/d, its tree's marker
    removed unless ``case.marked``, and the tree's prefix lock a link to a temporary
    (``_helper_stale_lock``); its root, its home and the temporary, relative to the root."""
    (tmp_path / "predicting").mkdir()
    helpers.copy_tree(trees.base / "project", tmp_path / "predicting" / "project")
    helpers.copy_tree(trees.base / "home", tmp_path / "home")
    root = tmp_path / "predicting" / "project"
    removal.clear_path(root / "data" / "p" / "d")
    tree = cache.tree_path(_helper_files(root), trees.tree)
    if not case.marked:
        cache._tree_layout_marker(tree).unlink()
    temporary = _helper_stale_lock(tree.parent, "file", case.aged)
    return root, tmp_path / "home", temporary.relative_to(root)


def _helper_assert_marked(
    trees: _Trees,
    case: _TreeCase,
    root: pathlib.Path,
    temporary: pathlib.Path,
    ran: subprocess.CompletedProcess[str],
) -> None:
    """The run in ``root`` restored p/d as a link to its whole tree, which it left marked, and
    skipped p/n; it swept the tree's prefix only where it checked and marked an unmarked tree
    under a lock due a sweep."""
    decided = {stage: seen[:2] for stage, seen in _helper_ran(ran).items()}
    assert (ran.returncode, decided) == (
        0,
        {"p/d": ("restore", trees.keys["p/d"]), "p/n": ("skip", trees.keys["p/n"])},
    ), ran.stdout + ran.stderr
    assert _helper_form(root, "data/p/d", "") == "tree"
    tree = cache.tree_path(_helper_files(root), trees.tree)
    assert cache._tree_layout_marker(tree).is_file(), "the run leaves the tree marked"
    swept = case.aged and not case.marked
    assert os.path.lexists(root / temporary) != swept, "the run sweeps where it marks and is due"


@pytest.mark.parametrize(("row", "chosen"), _params(_TREE_ROWS))
def test_predictions_agree_where_a_restored_tree_is_marked_in_a_prefix_its_sweep_reaches(
    tmp_path: pathlib.Path, trees: _Trees, row: str, chosen: tuple[str, ...]
) -> None:
    """The run restores p/d as a link to its whole tree; an unmarked tree it checks and marks,
    staging the marker in the tree's prefix, whose lock links to a temporary there: two hours
    old, the sweep removes it. p/n, whose fingerprint reads a file of p/d's output, then skips.
    Each prediction writes nothing and decides each stage as its run does."""
    case = _TREE_ROWS[row]
    surfaces = {name: _TREE_SURFACES[name] for name in chosen}
    predicting, home, temporary = _helper_tree_project(trees, case, tmp_path)
    runs = _helper_copies(predicting, tmp_path, surfaces)

    measured = _helper_measure(predicting, runs, home, case.options, {}, surfaces)

    for root, ran in _helper_formed(runs, measured):
        _helper_assert_marked(trees, case, root, temporary, ran)
    disagreements = _helper_disagreements(predicting, runs, measured, surfaces)
    assert disagreements == [], "\n\n".join(disagreements)


def test_sweep_lock_agreement_fixed_cases_cover_every_field_value_and_prediction() -> None:
    """The fixed cases (``_FIXED``) are cases of the full grid and hold between them each row of
    each family but those of ``_SEEDED_ONLY``, which are no regression rows, each value each row
    of the family takes of its fields (``_values``), and each prediction of the family, each
    prediction also in a regression row's case; the cases this run takes (``_params``) hold each
    fixed case; and a range ``PIVOT_DIFFERENTIAL_SEEDS`` names is cases of the full grid, at least
    one."""
    taken = {
        (param.values[0], surface)
        for rows, _ in _FAMILIES
        for param in _params(rows)
        for surface in cast("tuple[str, ...]", param.values[1])
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert [str(pair) for pair in _FIXED if pair not in _FULL] == []
    for rows, surfaces in _FAMILIES:
        fixed = {pair.row for pair in _FIXED if pair.row in rows}
        every = {value for case in rows.values() for value in _values(case)}
        assert {pair.surface for pair in _FIXED if pair.row in rows} == set(surfaces)
        assert {pair.surface for pair in _FIXED if pair.row in _REGRESSIONS & set(rows)} == set(
            surfaces
        )
        assert fixed == set(rows) - _SEEDED_ONLY
        assert sorted(every - {value for row in fixed for value in _values(rows[row])}) == []
    assert sorted(_REGRESSIONS - {row for rows, _ in _FAMILIES for row in rows}) == []
    assert sorted(_SEEDED_ONLY - {row for rows, _ in _FAMILIES for row in rows}) == []
    assert _SEEDED_ONLY.isdisjoint(_REGRESSIONS)
    assert [str(pair) for pair in _FIXED if (pair.row, pair.surface) not in taken] == []
    assert outside is None, outside
