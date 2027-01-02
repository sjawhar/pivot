"""Test helpers shared by test modules: pipelines built with the compositional API or written as
pipeline.py text, tracked files with no data or removed once tracked, a cache's whole-directory
trees, a directory or a cache register as a read-only mount, a directory another user owns, an
``os.access`` that answers at one path as a setuid program's, a committed producer and consumer
whose producer's restore then fails, the explanations' text, its summary, its Status labels'
outcomes and `pivot status`'s Pipeline Status section read by field,
git projects that the installed `pivot` runs in, projects built once a session and copied for
each test, the output of `pivot repro --jsonl` and its restore warnings, the warnings the
pre-flight's modules log in a block, the dry run and the run of `pivot repro
--all --keep-going`, the CLI's logging set up in this process and put back, sockets, a call that
must not wait on a FIFO or a lock, an entry of each kind where a path belongs, a cache object
swapped once its lookup found it, a path removed before a call reads it, a copy that must not go
through userspace, hard links to one cache object refused, failed or filled to the filesystem's
limit, a directory made writable for a block, a tree member or every member of a tree made a
private copy, a tree marked for another listing, the commands that delete a project or a tree a
commit refused, values that fail the test when they are turned into text, values whose text
holds a line feed or whose conversion raises, a YAML alias chain that doubles at each level, the
characters that reorder or break a line, a module imported before Pivot's import recorder is
installed, venvs that CI-only tests install with uv, a stage's registry entry with one JSON
dependency, what the coordinator sends a worker to run a stage on raw.txt and that run with its
deferred writes applied, an edit a file watcher sees as one change, and the cases of a test's
full grid that ``PIVOT_DIFFERENTIAL_SEEDS`` names."""

# pyright: reportMissingImports=false, reportImplicitRelativeImport=false

from __future__ import annotations

import contextlib
import errno
import fcntl
import functools
import gc
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import logging
import os
import pathlib
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import typing
import uuid
from typing import TYPE_CHECKING, Any, NoReturn, Self, override

import anyio
import pytest
import xxhash

from pivot import (
    cli,
    compose,
    config,
    discovery,
    exceptions,
    loaders,
    project,
    registry,
    skip,
    stage_code,
    stage_def,
    types,
)
from pivot import names as stage_names
from pivot.executor import core as executor_core
from pivot.executor import settle, tracked_restore, worker
from pivot.storage import cache, disk, listing, lock, naming, state, store, track
from pivot.storage import mounts as mounts_module
from tests import owner_access, shell_isolation

if TYPE_CHECKING:
    import multiprocessing as mp
    import types as stdlib_types
    from collections.abc import (
        Callable,
        Generator,
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )
    from multiprocessing.synchronize import Event

    import click.testing

    from pivot.registry import PipelineLike
    from pivot.remote import run_cache
    from pivot.storage import ownership

DepValue = compose.ArtifactHandle | str | list[compose.ArtifactHandle]

# The `pivot` command installed beside the interpreter running the tests. CI runs the suite
# without uv on PATH, so tests start this path, never `uv run pivot`.
PIVOT = str(pathlib.Path(sys.executable).parent / "pivot")

# The head of a script run in a fresh interpreter: an audit hook that counts the process's opens
# of /proc/self/mountinfo in `opens`, armed before any pivot import so it counts what the kernel
# was asked for, not calls of one function. The script's own imports and body follow it.
COUNT_MOUNTINFO_OPENS = """\
import os
import sys

opens = []


def count(event, args):
    if (
        event == "open"
        and not isinstance(args[0], int)
        and os.fsdecode(args[0]) == "/proc/self/mountinfo"
    ):
        opens.append(args[0])


sys.addaudithook(count)
"""

# Pipeline p's stage p/plan writes the directory output data/p/plan/, holding a.txt and b.txt
PRODUCER_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


with Pipeline("p") as pipeline:
    plan()
"""

# PRODUCER_PIPELINE with p/cut, mapped over p/plan's files: instance p/cut@<key> writes the file
# data/p/cut@<key>.txt
MAPPED_FILE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


@stage
def cut(entry: str) -> str:
    return entry


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""


def commit_output(
    workspace: store.WorkspaceStore,
    ref: types.ArtifactRef,
    path: pathlib.Path,
    *,
    written: ownership.StageMembers | None = None,
) -> types.HashInfo:
    """Commit the output ``ref`` written at ``path`` as a stage run does, outside any naming
    unit: ``prepare_commit``, then ``finish_commit``; returns the record its lock keeps."""
    hashed = workspace.prepare_commit(ref, path, written=written)
    return workspace.finish_commit(ref, path, hashed, written=written)


def track_without_data(data_path: pathlib.Path) -> pathlib.Path:
    """Write the ``.pvt`` of ``data_path`` alone, as ``pivot track`` names it, with no data on disk
    and no object in any cache: a tracked file that is missing and that ``--checkout-missing``
    cannot restore. Makes the directory that holds the ``.pvt``; returns the ``.pvt``'s path."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    pvt_path = track.get_pvt_path(data_path)
    track.write_pvt_file(
        pvt_path, track.PvtData(path=data_path.name, hash="0123456789abcdef", size=10)
    )
    return pvt_path


def track_then_remove(runner: click.testing.CliRunner, root: pathlib.Path, name: str) -> None:
    """Track ``root / name`` with the real ``pivot track`` (its objects go to the cache), then
    remove it from the workspace."""
    assert runner.invoke(cli.cli, ["track", name]).exit_code == 0
    cache.remove_output(root / name)


def links_refused(root: pathlib.Path) -> dict[str, str]:
    """The caches whose links a run's registration in the project at ``root`` refuses this
    process, as a start finds them without registering (``naming.register_refuses_links``):
    what a test that calls ``executor_core.verify_tracked_files`` outside a start passes it."""
    return naming.register_refuses_links(
        lambda: (config.locate_state_dir(), config.locate_cache_dir()),
        root,
        config.get_checkout_mode_order(),
    )


def cache_whole_tree(root: pathlib.Path, tracked: pathlib.Path) -> listing.DirListing:
    """Put in the cache of the project at ``root`` the whole-directory tree of tracked directory
    ``tracked``, complete and marked, as a SYMLINK commit of a stage output with the same files
    leaves it: the files its ``.pvt`` record lists, built from their cache objects, which hash to
    that record. Returns the record's listing."""
    files = root / ".pivot" / "cache" / "files"
    record = track.read_pvt_file(track.get_pvt_path(tracked))
    assert record is not None
    members = track.tracked_members(
        tracked, record, files, published=cache.Published(files), view=disk.DISK
    )
    twin = root / "twin"
    twin.mkdir()
    for entry in members["files"]:
        member = twin / entry["relpath"]
        member.parent.mkdir(parents=True, exist_ok=True)
        member.write_bytes(cache.get_cache_path(files, entry["hash"]).read_bytes())
        member.chmod(0o755 if entry["isexec"] else 0o644)
    for relpath in members["empty_dirs"]:
        (twin / relpath).mkdir(parents=True)
    saved = cache.save_to_cache(
        twin, files, checkout_modes=[cache.CheckoutMode.SYMLINK, cache.CheckoutMode.COPY]
    )
    assert saved == track.pvt_to_hash_info(record), "the tree is the tracked directory's"
    twin.unlink()
    return members


def cache_whole_tree_lacking(root: pathlib.Path, tracked: pathlib.Path, relpath: str) -> str:
    """``cache_whole_tree`` of tracked directory ``tracked`` in the project at ``root``, then the
    cache object of its member ``relpath`` removed. Returns that object's hash."""
    members = cache_whole_tree(root, tracked)
    member_hash = next(entry["hash"] for entry in members["files"] if entry["relpath"] == relpath)
    cache.get_cache_path(root / ".pivot" / "cache" / "files", member_hash).unlink()
    return member_hash


def _statvfs_read_only(
    real: Callable[[str | os.PathLike[str]], os.statvfs_result],
    mount: str,
    path: str | os.PathLike[str],
) -> os.statvfs_result:
    """``real``'s figures for ``path``, with ``ST_RDONLY`` at or below ``mount``."""
    found = real(path)
    resolved = os.path.realpath(path)
    if resolved != mount and not resolved.startswith(mount + os.sep):
        return found
    return os.statvfs_result((*found[:8], found.f_flag | os.ST_RDONLY, *found[9:]))


def mount_read_only(monkeypatch: pytest.MonkeyPatch, mount: pathlib.Path) -> None:
    """Make the directory ``mount`` behave, in this process, as a filesystem mounted read-only
    there, which this user cannot make: ``os.statvfs`` at or below it reports ``ST_RDONLY``
    beside its real figures."""
    monkeypatch.setattr(
        os, "statvfs", functools.partial(_statvfs_read_only, os.statvfs, os.path.realpath(mount))
    )


# The named fields among the first ten of an ``os.stat_result`` (the last three are unnamed)
_STAT_SEQUENCE_NAMES = frozenset(
    ("st_mode", "st_ino", "st_dev", "st_nlink", "st_uid", "st_gid", "st_size")
)


def _stat_owned_by_another(
    real: Callable[..., os.stat_result],
    directory: str,
    path: str | os.PathLike[str] | int,
    *args: Any,
    **kwargs: Any,
) -> os.stat_result:
    """``real``'s ``os.stat`` of ``path``, naming another user as the owner of ``directory``."""
    found = real(path, *args, **kwargs)
    if isinstance(path, int) or kwargs.get("dir_fd") is not None:
        return found
    if os.path.abspath(path) != directory:
        return found
    fields = list(found)
    fields[stat.ST_UID] = found.st_uid + 1
    # The fields past the first ten (the float and nanosecond times) are given by name
    hidden = {
        name: getattr(found, name)
        for name in dir(found)
        if name.startswith("st_") and name not in _STAT_SEQUENCE_NAMES
    }
    return os.stat_result(fields, hidden)


def _access_owned_by_another(
    real: Callable[..., bool],
    directory: str,
    path: str | os.PathLike[str] | int,
    mode: int,
    *args: Any,
    **kwargs: Any,
) -> bool:
    """``real``'s ``os.access``, granting no write of ``directory``."""
    if isinstance(path, int) or kwargs.get("dir_fd") is not None or not mode & os.W_OK:
        return real(path, mode, *args, **kwargs)
    return os.path.abspath(path) != directory and real(path, mode, *args, **kwargs)


def owned_by_another_user(
    monkeypatch: pytest.MonkeyPatch, directory: pathlib.Path, mode: int
) -> None:
    """Make ``directory`` behave, in this process, as a directory of mode ``mode`` that another
    user owns, which this user cannot make: it takes ``mode``, ``os.stat`` of it names another
    owner, and ``os.access`` of it grants no write, as such a directory grants this user none."""
    directory.chmod(mode)
    target = os.path.abspath(directory)
    monkeypatch.setattr(os, "stat", functools.partial(_stat_owned_by_another, os.stat, target))
    monkeypatch.setattr(
        os, "access", functools.partial(_access_owned_by_another, os.access, target)
    )


def stat_names_another_owner(monkeypatch: pytest.MonkeyPatch, *paths: pathlib.Path) -> None:
    """Make ``os.stat`` and ``os.lstat`` of exactly ``paths``, in this process, name another user
    as their owner, which this user cannot make; their modes and what ``os.access`` grants stay
    as they are. A sticky directory refuses to let this user remove or rename an entry that
    neither it nor the directory's owner owns (``removal.swap_problem`` reads both owners, the
    entry's through ``os.lstat``), while this user may still write in the directory: a test of
    that refusal fakes both owners and no write refusal, which ``owned_by_another_user`` would
    add."""
    for path in paths:
        target = os.path.abspath(path)
        for name in ("stat", "lstat"):
            monkeypatch.setattr(
                os, name, functools.partial(_stat_owned_by_another, getattr(os, name), target)
            )


def _access_of_a_setuid_process(
    access: Callable[..., bool],
    marker: pathlib.Path,
    rights: int,
    effective_may: bool,
    path: str | os.PathLike[str],
    mode: int,
    *,
    dir_fd: int | None = None,
    effective_ids: bool = False,
    follow_symlinks: bool = True,
) -> bool:
    """``access``'s ``os.access``, but an ask of ``marker`` for one of ``rights``: granted to the
    effective user alone where ``effective_may`` holds, else to the real user alone."""
    if os.path.realpath(path) == os.path.realpath(marker) and mode & rights:
        return effective_may == effective_ids
    return access(
        path, mode, dir_fd=dir_fd, effective_ids=effective_ids, follow_symlinks=follow_symlinks
    )


def access_as_a_setuid_process(
    monkeypatch: pytest.MonkeyPatch, marker: pathlib.Path, rights: int, *, effective_may: bool
) -> None:
    """Make ``os.access``, in this process, answer as in a setuid program whose real and
    effective users differ at ``marker``: an ask there for one of ``rights`` (``os.R_OK``,
    ``os.W_OK``, ``os.X_OK``) is granted to the effective user, the one its opens and writes
    take, alone where ``effective_may`` holds, and to the real user alone where it does not;
    every other answer is the disk's. Only root can give a test process two such users."""
    monkeypatch.setattr(
        os,
        "access",
        functools.partial(_access_of_a_setuid_process, os.access, marker, rights, effective_may),
    )


def register_on_a_read_only_mount(
    monkeypatch: pytest.MonkeyPatch, cache_root: pathlib.Path
) -> None:
    """Make the register of the cache at ``cache_root`` behave, in this process, as on a
    filesystem mounted read-only (``mount_read_only``): opening a naming lock file there also
    fails with EROFS, as it does on such a mount (``naming.naming_unit`` then refuses this
    process's links into the cache). The links a registration refuses go to a table of this
    test's own."""
    register = naming.register_root(cache_root)
    real_open_cache_lock = cache.open_cache_lock
    resolved = os.path.realpath(register)

    def open_cache_lock(path: pathlib.Path, *, dir_fd: int | None = None) -> int:
        if dir_fd is None and os.path.realpath(path.parent) == resolved:
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(path))
        return real_open_cache_lock(path, dir_fd=dir_fd)

    monkeypatch.setattr(cache, "_UNREGISTERED_ROOTS", dict[str, str]())
    monkeypatch.setattr(cache, "open_cache_lock", open_cache_lock)
    mount_read_only(monkeypatch, register)


# p/make writes the file p/use reads
MAKE_USE_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def make(text: str) -> str:
    return text.upper()


@stage
def use(made: str) -> str:
    return made + "!"


with Pipeline("p") as pipeline:
    use(make(pipeline.input("in.txt")))
"""


def edited_producer(runner: click.testing.CliRunner, root: pathlib.Path) -> None:
    """``MAKE_USE_PIPELINE`` at project root ``root``, both stages committed (`pivot commit`,
    which runs nothing) over the outputs their run writes, then p/make's output edited by hand:
    p/make's lock matches, so a run restores that output from the cache, and p/use's lock
    matches p/make's lock."""
    _made_and_used(root)
    committed = runner.invoke(cli.cli, ["commit"])
    assert committed.exit_code == 0, committed.output
    _make_edited(root)


def edited_producer_installed(root: pathlib.Path, home: pathlib.Path) -> None:
    """``edited_producer``'s project, committed by the installed `pivot` (``run_pivot``) with
    ``home``."""
    _made_and_used(root)
    ok(run_pivot(root, home, "commit"))
    _make_edited(root)


def _made_and_used(root: pathlib.Path) -> None:
    (root / "pipeline.py").write_text(MAKE_USE_PIPELINE)
    for relative, text in (
        ("data/raw/in.txt", "text"),
        ("data/p/make.txt", "TEXT"),
        ("data/p/use.txt", "TEXT!"),
    ):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)


def _make_edited(root: pathlib.Path) -> None:
    made = root / "data" / "p" / "make.txt"
    made.unlink()  # the committed output can be a read-only link of its cache object
    made.write_text("HAND EDITED")


def store_bytes(files_dir: pathlib.Path, content: bytes) -> str:
    """Put a file of ``content`` in the cache at ``files_dir`` as a plain write; its hash."""
    key = xxhash.xxh64(content).hexdigest()
    held = cache.get_cache_path(files_dir, key)
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(content)
    return key


def write_in_place(path: pathlib.Path, content: bytes, *, hidden: bool) -> None:
    """Write ``content`` over the bytes of the file at ``path``, through every link of it, as a
    program that makes a checked-out file writable does. ``hidden``: the program then puts the
    mode and the modification time back, so ``written_since.look`` doesn't see the write."""
    before = path.stat()
    path.chmod(0o644)
    with path.open("r+b") as handle:
        handle.truncate(0)
        handle.write(content)
    if hidden:
        path.chmod(stat.S_IMODE(before.st_mode))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def locked_object(root: pathlib.Path) -> pathlib.Path:
    """The cache object of p/make's locked output in ``edited_producer``'s project at ``root``."""
    cache_dir = root / ".pivot" / "cache" / "files"
    lock_data = lock.StageLock("p/make", lock.get_stages_dir(root / ".pivot")).read(
        cache_dir=cache_dir, foresee=None
    )
    assert lock_data is not None, "p/make is committed"
    (locked,) = lock_data["output_hashes"].values()
    return cache.get_cache_path(cache_dir, locked["hash"])


def unreadable_object(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Take this user's read of the cache object of p/make's locked output in
    ``edited_producer``'s project at ``root`` (``locked_object``), which every checkout mode
    opens to restore it. The path the restore's error names."""
    del monkeypatch
    held = locked_object(root)
    held.chmod(0)
    return str(held)


def read_only_output_directory(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make p/make's output directory in ``edited_producer``'s project at ``root`` a read-only
    mount (``mount_read_only``), whose ``ST_RDONLY`` the restore reads before it writes. The
    path the restore's error names."""
    mount_read_only(monkeypatch, root / "data" / "p")
    return str(root / "data" / "p" / "make.txt")


# Each way p/make's restore in ``edited_producer``'s project fails after its decision, by
# project root: the path its error names
RESTORE_FAULTS = [
    pytest.param(
        unreadable_object,
        id="unreadable-object",
        marks=pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 object"),
    ),
    pytest.param(read_only_output_directory, id="read-only-mount"),
]


def explained_stages(stderr: str) -> dict[str, dict[str, str]]:
    """Each stage's explanation in ``stderr`` (``console.Console.explain_stage``), by stage: the
    value of each ``  <label>: <value>`` line under its ``Stage: <stage>`` heading, by label."""
    blocks = dict[str, dict[str, str]]()
    block = dict[str, str]()
    for line in stderr.splitlines():
        if line.startswith("Stage: "):
            block = blocks.setdefault(line.removeprefix("Stage: "), {})
        elif line.startswith("  ") and ": " in line:
            label, _, value = line.strip().partition(": ")
            block.setdefault(label, value)
    return blocks


def explain_summary(stderr: str) -> dict[str, int]:
    """The counts of the one summary line of explanations' text in ``stderr``
    (``console.Console.explain_summary``), by what each counts (``will run``, ``unchanged``)."""
    (line,) = [line for line in stderr.splitlines() if line.startswith("Summary: ")]
    counted = (part.split(" ", 1) for part in line.removeprefix("Summary: ").split(", "))
    return {label: int(number) for number, label in counted}


# The outcome of each Status label of an explanation's text (``console.Console.explain_stage``,
# ``console.Console.explain_row``)
EXPLAINED_OUTCOMES = {
    "SKIP": "skip",
    "RESTORE": "restore",
    "RESTORE (local run cache)": "run_cache",
    "RESTORE (remote run cache)": "run_cache",
    "WILL RUN": "run",
    "WILL RUN (forced)": "run",
    "WILL FAIL": "cannot_run",
    "WAITS": "waits",
    "NOT YET EXPANDED": "waits",
    "WILL BE BLOCKED": "waits",
}

# The word of each outcome on a stage's line of a dry run's text (``_run_common.output_dry_run``),
# as its label in an explanation's text follows the outcome too; a mapped stage's row reads by its
# kind instead (``cli.status.DRY_RUN_SHOWN``)
DRY_RUN_WORDS = {
    "skip": "would skip",
    "restore": "would restore",
    "run_cache": "would restore",
    "run": "would run",
    "cannot_run": "would fail",
    "waits": "would wait",
}


class StatusLine(typing.NamedTuple):
    """A stage's line in the Pipeline Status section of `pivot status`'s text."""

    icon: str
    reason: str


_STATUS_LINE = re.compile(r"  (?P<icon>\S) (?P<name>\S+) +(?P<reason>.*)")


class PipelineSection(typing.NamedTuple):
    """The Pipeline Status section of `pivot status`'s text (``pipeline_section``)."""

    counts: dict[str, int]
    """The counts of its first line, by what each counts (``stages``, ``cached``, ``stale``)."""
    notes: list[str]
    """Each line between its first line and its first blank line."""
    stages: dict[str, StatusLine]
    """Each stage line below its first blank line, by stage name."""


def pipeline_section(stdout: str) -> PipelineSection:
    """The Pipeline Status section of `pivot status`'s text ``stdout``, read by field."""
    lines = stdout.splitlines()
    section = list[str]()
    for line in lines[lines.index("Pipeline Status") + 1 :]:
        if line and not line.startswith("  "):
            break
        section.append(line)
    counts = {label: int(number) for number, label in re.findall(r"(\d+) (\w+)", section[0])}
    blank = section.index("")
    shown = (_STATUS_LINE.fullmatch(line) for line in section[blank + 1 :])
    stages = {
        found["name"]: StatusLine(found["icon"], found["reason"])
        for found in shown
        if found is not None
    }
    return PipelineSection(counts, section[1:blank], stages)


# The line `TrackedFileMissingError` ends with when a file it lists overlaps a stage output
OVERLAP_STOPS = (
    "Pivot does not run a stage whose output overlaps a file above. "
    + "That stage replaces its output when it runs."
)


# `pivot repro --all --keep-going --dry-run --jsonl`: its one JSON document on stdout
DRY_RUN_KEEP_GOING = ["repro", "--all", "--keep-going", "--dry-run", "--jsonl"]


def unchanged_row(run_key: str) -> dict[str, object]:
    """The dry-run row for a stage whose workspace outputs match its lock."""
    return {
        "would_run": False,
        "reason": "unchanged",
        "outcome": "skip",
        "run_key": run_key,
    }


def run_row(run_key: str, reason: str = "No previous run") -> dict[str, object]:
    """The dry-run row of a stage that would run with ``run_key``."""
    return {
        "would_run": True,
        "reason": reason,
        "outcome": "run",
        "run_key": run_key,
    }


def refused_row(reason: str) -> dict[str, object]:
    """The dry-run row of a mapped stage the run fails with ``reason``: ``cannot_run``, as
    ``stage_decisions`` names it, with no run key."""
    return {"would_run": True, "reason": reason, "outcome": "cannot_run", "run_key": None}


def blocked_row(refused: str, waits_on: list[str]) -> dict[str, object]:
    """The dry-run row of a mapped stage the run blocks behind ``refused``, a mapped stage it
    fails: ``waits`` on ``waits_on``, as ``stage_decisions`` names it, with no run key."""
    return {
        "would_run": True,
        "reason": f"upstream '{refused}' would fail",
        "outcome": "waits",
        "run_key": None,
        "waits_on": waits_on,
    }


@contextlib.contextmanager
def caught_warnings(caplog: pytest.LogCaptureFixture) -> Generator[list[str]]:
    """The message of each warning the pre-flight's modules (``executor.core`` and the restore's,
    ``executor.tracked_restore``) log in the block, filled in when the block ends. `pivot track`
    sets up the CLI's logging, which takes every handler off the root logger, caplog's among
    them, so the block puts caplog's back on for its length when it is not there."""
    root = logging.getLogger()
    added = caplog.handler not in root.handlers
    if added:
        root.addHandler(caplog.handler)
    caught = list[str]()
    try:
        with caplog.at_level(logging.WARNING):
            caplog.clear()
            yield caught
    finally:
        if added:
            root.removeHandler(caplog.handler)
    caught.extend(
        record.getMessage()
        for record in caplog.records
        if record.name in (executor_core.logger.name, tracked_restore.logger.name)
    )


def ok(proc: subprocess.CompletedProcess[str]) -> str:
    """The output of ``proc``, a command that must exit 0: its stdout, then its stderr."""
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    return out


@contextlib.contextmanager
def umask(value: int) -> Generator[None]:
    """The process umask set to ``value`` inside the block, and the previous umask back after it."""
    previous = os.umask(value)
    try:
        yield
    finally:
        os.umask(previous)


@contextlib.contextmanager
def collector_paused() -> Iterator[None]:
    """The cyclic garbage collector off inside the block, and back on after it if it was on.

    It keeps a collection over the objects that earlier tests left out of a timed window. The
    window counts the route's own computation, but no automatic collection, including one the
    route's own allocations would trigger.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def git_project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """An initialized pivot project in a git repository under ``tmp_path``, and the home its
    commands run with (``run_pivot``)."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        ok(run_cli(root, home, *args))
    ok(run_pivot(root, home, "init"))
    return root, home


def git_project_with_config(
    tmp_path: pathlib.Path, files: Mapping[str, bytes]
) -> tuple[pathlib.Path, pathlib.Path, dict[str, pathlib.Path]]:
    """A ``git_project`` whose project (``"local"``) and global (``"global"``) config files hold
    ``files``, by scope, with no file for a scope ``files`` leaves out; its root, its home and
    each config file's path, by scope."""
    root, home = git_project(tmp_path)
    paths = {
        "local": root / ".pivot" / "config.yaml",
        "global": home / ".config" / "pivot" / "config.yaml",
    }
    for scope, raw_config in files.items():
        paths[scope].parent.mkdir(parents=True, exist_ok=True)
        paths[scope].write_bytes(raw_config)
    return root, home, paths


def copy_tree(source: pathlib.Path, target: pathlib.Path) -> None:
    """Copy ``source`` to ``target`` as the same tree: modes and times kept, each set of hard
    links inside it linked again inside ``target`` (a checked-out output shares its cache object's
    inode), and each symlink copied as a link with its target's text, a trailing ``/`` included,
    pointing into ``target`` where it pointed into ``source``. Each file of ``target`` is a new
    inode, never a link to one of ``source``, so a write in place to the copy leaves ``source`` as
    it was. ``target`` may be an empty directory."""
    linked = dict[tuple[int, int], pathlib.Path]()
    directories = list[tuple[pathlib.Path, pathlib.Path]]()
    for top, names, files in os.walk(source):
        here = pathlib.Path(top)
        there = target / here.relative_to(source)
        there.mkdir(exist_ok=here == source)
        directories.append((here, there))
        for name in [*names, *files]:
            entry = here / name
            info = entry.lstat()
            if stat.S_ISLNK(info.st_mode):
                text = os.readlink(entry)
                pointed = pathlib.Path(text)
                if pointed.is_absolute() and pointed.is_relative_to(source):
                    text = str(target / pointed.relative_to(source)) + "/" * text.endswith("/")
                (there / name).symlink_to(text)
            elif stat.S_ISREG(info.st_mode):
                identity = (info.st_dev, info.st_ino)
                if identity in linked:
                    (there / name).hardlink_to(linked[identity])
                else:
                    shutil.copy2(entry, there / name)
                    linked[identity] = there / name
            else:
                assert stat.S_ISDIR(info.st_mode), f"{entry} is no file, directory or symlink"
        # A symlink to a directory is copied as a link above, not walked
        names[:] = [name for name in names if not (here / name).is_symlink()]
    for here, there in reversed(directories):
        shutil.copystat(here, there)


def shared_directory(tmp_path_factory: pytest.TempPathFactory, name: str) -> pathlib.Path:
    """The directory ``name`` that every xdist worker of this session shares: in the session's
    base temporary directory, which holds each worker's, else in this process's."""
    base = tmp_path_factory.getbasetemp()
    shared = (base.parent if "PYTEST_XDIST_WORKER" in os.environ else base) / name
    shared.mkdir(exist_ok=True)
    return shared


def built_once(
    root: pathlib.Path, build: Callable[[pathlib.Path], Mapping[str, Any]]
) -> dict[str, Any]:
    """What ``build`` recorded of the directory ``root`` it built. The first call of any xdist
    worker builds it while holding ``root``'s lock; each other call waits on the lock, then
    reads the record (``root``.json). A failed build is discarded before another can start."""
    record = root.with_name(f"{root.name}.json")
    pending = root.with_name(f"{root.name}.json.tmp")
    with root.with_name(f"{root.name}.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        if not record.exists():
            _discard_build(root)
            try:
                pending.write_text(json.dumps(build(root)))
                pending.replace(record)
            except BaseException:
                with contextlib.suppress(OSError):
                    _discard_build(root)
                with contextlib.suppress(OSError):
                    pending.unlink(missing_ok=True)
                raise
        return json.loads(record.read_text())


def _discard_build(root: pathlib.Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        owner_access.restore_owner_access(root)
        shutil.rmtree(root)


def _filled(root: pathlib.Path, build: Callable[[pathlib.Path], object]) -> dict[str, Any]:
    root.mkdir()
    build(root)
    return {}


def _isolated_built(
    root: pathlib.Path, build: Callable[[pathlib.Path, pathlib.Path], object]
) -> None:
    with tempfile.TemporaryDirectory(
        prefix=f"{root.name}-home-", dir=root.parent, ignore_cleanup_errors=True
    ) as directory:
        for name in (".pivot", ".git"):
            (root / name).mkdir()
        build(root, pathlib.Path(directory))


class SharedProjects:
    """The projects tests start from: each built once by its build, the first time a test asks
    for it, for every xdist worker of the session (``built_once``), and copied for each test
    (``copy_tree``), so a test writes its copy alone."""

    _base: pathlib.Path

    def __init__(self, tmp_path_factory: pytest.TempPathFactory, name: str) -> None:
        self._base = shared_directory(tmp_path_factory, name)

    def copy(
        self, key: str, build: Callable[[pathlib.Path], object], directory: pathlib.Path
    ) -> None:
        """Copy into the empty ``directory`` what ``build`` made in the directory it was given,
        built once under ``key``."""
        source = self._base / key
        built_once(source, functools.partial(_filled, build=build))
        copy_tree(source, directory)

    def git_project(
        self, key: str, build: Callable[[pathlib.Path], object], tmp_path: pathlib.Path
    ) -> tuple[pathlib.Path, pathlib.Path]:
        """``copy`` of a project that ``build`` makes as ``git_project`` lays it out, into
        ``tmp_path``: its root and home."""
        self.copy(key, build, tmp_path)
        return tmp_path / "project", tmp_path / "home"

    def isolated_project(
        self,
        key: str,
        build: Callable[[pathlib.Path, pathlib.Path], object],
        root: pathlib.Path,
    ) -> None:
        """``copy`` into ``root``, the empty project ``conftest.isolated_pivot_dir`` made, of the
        project ``build`` makes at the root it is given, laid out as that project (an empty
        `.pivot` and `.git`), with the home it is given for its `pivot` commands (``run_pivot``),
        which is no part of the copy."""
        for name in (".pivot", ".git"):
            (root / name).rmdir()
        self.copy(key, functools.partial(_isolated_built, build=build), root)


def dry_run_keep_going(
    root: pathlib.Path, home: pathlib.Path, *args: str
) -> tuple[dict[str, Any], str]:
    """``DRY_RUN_KEEP_GOING`` with ``args`` in project ``root``, which must exit 0: its
    document, parsed from its stdout alone, and its stderr."""
    proc = run_pivot(root, home, *DRY_RUN_KEEP_GOING, *args)
    ok(proc)
    return json.loads(proc.stdout), proc.stderr


def run_keep_going(
    root: pathlib.Path, home: pathlib.Path, *args: str
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    """The run ``dry_run_keep_going`` with ``args`` predicts, `pivot repro --all --keep-going
    --jsonl` in project ``root``, and its JSONL events (``jsonl_events``)."""
    proc = run_pivot(root, home, "repro", "--all", "--keep-going", "--jsonl", *args)
    return proc, jsonl_events(proc.stdout)


def jsonl_events(stdout: str) -> list[dict[str, Any]]:
    """The events a `--jsonl` run's ``stdout`` holds, one JSON object a line."""
    return [json.loads(line) for line in stdout.splitlines()]


def stage_statuses(stdout: str) -> dict[str, object]:
    """The status of each stage a `--jsonl` run's ``stdout`` reports (``completed_stages``), by
    stage."""
    return {stage: event["status"] for stage, event in completed_stages(stdout).items()}


def refused_mapped_project(tmp_path: pathlib.Path, code: str) -> tuple[pathlib.Path, pathlib.Path]:
    """A ``git_project`` whose p/plan (``PRODUCER_PIPELINE``) is current, and where
    data/p/cut@a.txt, the output p/cut@a would write, is a missing tracked file; then ``code``
    declares p/cut. The file is tracked before p/cut is declared, since `pivot track` refuses a
    path an output the pipeline declares holds."""
    root, home = git_project(tmp_path)
    (root / "pipeline.py").write_text(PRODUCER_PIPELINE)
    ok(run_pivot(root, home, "repro"))
    tracked = root / "data" / "p" / "cut@a.txt"
    tracked.write_text("tracked bytes")
    ok(run_pivot(root, home, "track", "data/p/cut@a.txt"))
    tracked.unlink()
    (root / "pipeline.py").write_text(code)
    return root, home


def uncached_incremental_project(
    tmp_path: pathlib.Path, code: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """A ``git_project`` where every stage of ``code``, whose p/cut instances keep an
    incremental output, ran; then p/cut@a's lock is gone, so its output data/p/cut@a.txt is on
    disk but not in the cache."""
    root, home = git_project(tmp_path)
    (root / "pipeline.py").write_text(code)
    ok(run_pivot(root, home, "repro"))
    (root / ".pivot" / "stages" / "p" / "cut@a.lock").unlink()
    return root, home


def one_stage_pipeline_code(name: str, stage_name: str) -> str:
    """Return a complete compositional pipeline.py with one value-returning stage."""
    return f'''\
from pivot.compose import Pipeline, stage


@stage
def {stage_name}() -> str:
    return "{stage_name} output"


with Pipeline("{name}") as pipeline:
    {stage_name}()
'''


def write_pipeline(root: pathlib.Path, name: str, code: str) -> None:
    """Write pipeline.py ``code`` into the new directory ``root / name``."""
    (root / name).mkdir()
    (root / name / "pipeline.py").write_text(code)


def publish_file(
    target: pathlib.Path,
    text: str,
    *,
    staging: pathlib.Path,
    times_ns: tuple[int, int] | None = None,
) -> None:
    """Put ``text`` at ``target`` in one rename, which a file watcher reports as one change.

    A ``write_text`` of a watched path creates or truncates the file, then writes it, and a real
    watcher can report the two in separate batches, so a test that counts what the watcher starts
    could see two reloads or runs. The whole text goes first to ``staging / (target.name +
    ".next")``: ``staging`` is a directory outside every root the watcher watches, on ``target``'s
    file system, so the watcher sees only the ``os.replace``. With ``times_ns``, the staged file
    takes those access and modification times (``os.utime``) before the rename."""
    staged = staging / f"{target.name}.next"
    staged.write_text(text)
    if times_ns is not None:
        os.utime(staged, ns=times_ns)
    os.replace(staged, target)


def skipping_lines(output: str) -> list[str]:
    """Each `Skipping:` line of ``output``: a stage a run leaves out, with why."""
    return [line for line in output.splitlines() if "Skipping:" in line]


def restore_warnings(stderr: str) -> list[str]:
    """Each `Cannot restore` warning line of ``stderr``: a tracked path a restore left missing."""
    return [line for line in stderr.splitlines() if line.startswith("Cannot restore ")]


def call_without_waiting[T](
    call: Callable[[], T], release: Callable[[], None], timeout: float = 120
) -> T:
    """``call()``, run in a thread, and what it returns or raises. When it is still running
    after ``timeout`` seconds, as an open of a FIFO for reading waits for a writer or a lock
    waits for its holder, ``release()`` frees what it waits on (``free_fifo`` for a FIFO), the
    thread has ``timeout`` seconds more to end, and the test fails instead of hanging."""
    outcome = list[T | BaseException]()

    def _run() -> None:
        try:
            outcome.append(call())
        except BaseException as error:  # re-raised in the test's thread below
            outcome.append(error)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout)
    waited = thread.is_alive()
    if waited:
        release()
        thread.join(timeout)
    assert not waited, f"the call was still running after {timeout} s"
    (result,) = outcome
    if isinstance(result, BaseException):
        raise result
    return result


def free_fifo(path: pathlib.Path) -> None:
    """Free each open for reading that waits on the FIFO ``path`` leads to (symlinks followed),
    and put an empty regular file in its place, so that no later open waits either (a stage's
    worker hashes an input, then opens it again to load it). Nothing where ``path`` leads to no
    FIFO: a call that waits elsewhere fails its test all the same."""
    fifo = pathlib.Path(os.path.realpath(path))
    try:
        if not stat.S_ISFIFO(os.lstat(fifo).st_mode):
            return
    except FileNotFoundError:
        return
    try:
        # A writer frees each open for reading that waits
        writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
    except OSError as e:
        if e.errno != errno.ENXIO:  # ENXIO: no open for reading waits
            raise
        writer = None
    try:
        fifo.unlink()
        fifo.touch()
    finally:
        if writer is not None:
            os.close(writer)


def occupy(path: pathlib.Path, kind: str) -> None:
    """Put an entry of ``kind`` at ``path``, where none is, and check with ``os.lstat`` that it
    is there, of its type (for "nothing", that no entry is), so no test passes on an entry made
    elsewhere: "nothing"; a "regular_file"; a "directory" (mode 0o700); a "socket", whose file
    stays once the socket is closed; a "fifo" (mode 0o600); a symlink to the file target.txt
    ("symlink_to_file"), the directory somedir ("symlink_to_directory") or the FIFO pipe
    ("symlink_to_fifo"), each made beside it; a symlink to ``/dev/null`` ("symlink_to_device"),
    a device that a read takes for an empty file, checked with ``os.stat`` too; a symlink to
    nothing ("dangling_symlink"); or a symlink to itself ("symlink_loop"). The modes are fixed,
    so a test may name them (``stat.filemode``).
    """
    match kind:
        case "nothing":
            assert not os.path.lexists(path), path
            return
        case "regular_file":
            path.write_text("data")
            made = stat.S_IFREG
        case "directory":
            path.mkdir(mode=0o700)
            made = stat.S_IFDIR
        case "socket":
            # Bound by its name from its directory: an address holds at most 108 bytes, which an
            # absolute path under a test's temporary directory may pass
            with contextlib.chdir(path.parent), socket.socket(socket.AF_UNIX) as bound:
                bound.bind(path.name)
            made = stat.S_IFSOCK
        case "fifo":
            os.mkfifo(path, 0o600)
            made = stat.S_IFIFO
        case "symlink_to_file":
            (path.parent / "target.txt").write_text("target")
            path.symlink_to("target.txt")
            made = stat.S_IFLNK
        case "symlink_to_directory":
            (path.parent / "somedir").mkdir()
            path.symlink_to("somedir")
            made = stat.S_IFLNK
        case "symlink_to_fifo":
            os.mkfifo(path.parent / "pipe", 0o600)
            path.symlink_to("pipe")
            made = stat.S_IFLNK
        case "symlink_to_device":
            path.symlink_to(os.devnull)
            assert stat.S_ISCHR(os.stat(path).st_mode), f"{os.devnull} is no device"
            made = stat.S_IFLNK
        case "dangling_symlink":
            path.symlink_to("nowhere")
            made = stat.S_IFLNK
        case "symlink_loop":
            path.symlink_to(path.name)
            made = stat.S_IFLNK
        case _:
            raise ValueError(f"no entry kind {kind!r}")
    assert stat.S_IFMT(os.lstat(path).st_mode) == made, f"{path} is no {kind}"


def swap_cache_object_after_lookup(
    monkeypatch: pytest.MonkeyPatch, cache_object: pathlib.Path, kind: str
) -> None:
    """Make ``cache.resolve_cache_object_path`` find ``cache_object`` as it does, then put an
    entry of ``kind`` (``occupy``) in its place before returning it: an object swapped once the
    lookup found it, which only the open of the object itself can meet. The lookup must find
    ``cache_object`` and no other path."""
    lookup = cache.resolve_cache_object_path

    def _swap_after_lookup(
        objects: pathlib.Path, file_hash: str, *, directory: bool = False, notice: bool = True
    ) -> pathlib.Path | None:
        found = lookup(objects, file_hash, directory=directory, notice=notice)
        assert found == cache_object, found
        cache_object.unlink()
        occupy(cache_object, kind)
        return cache_object

    monkeypatch.setattr(cache, "resolve_cache_object_path", _swap_after_lookup)


def no_userspace_copy(*args: object, **kwargs: object) -> None:
    """Stands for ``shutil.copyfileobj`` where a copy must go through the kernel
    (``storage.regular_file.copy_regular_file``): a call fails the test."""
    raise AssertionError("the bytes were copied through userspace")


def refuse_links_to(
    monkeypatch: pytest.MonkeyPatch, cache_path: pathlib.Path, link_errno: int
) -> None:
    """Make os.link refuse, with link_errno, every new link to the cache object at cache_path,
    naming that object and the link as os.link names them."""
    real_link = os.link

    def _link(source: str, dest: str, **kwargs: Any) -> None:
        if pathlib.Path(source) == cache_path:
            raise OSError(link_errno, os.strerror(link_errno), source, None, dest)
        real_link(source, dest, **kwargs)

    monkeypatch.setattr(os, "link", _link)


def remove_before(
    monkeypatch: pytest.MonkeyPatch, owner: object, name: str, path: pathlib.Path
) -> list[pathlib.Path]:
    """Wrap ``owner.name`` so its first call whose first argument is ``path`` records and
    removes it, then makes the real call: a path removed after the caller found it.
    Every other call, a later one with ``path`` included, is the real function's alone.
    Return the record."""
    real = getattr(owner, name)
    removed = list[pathlib.Path]()

    def _remove_then_call(first: str | os.PathLike[str], *args: Any, **kwargs: Any) -> Any:
        if not removed and pathlib.Path(first) == path:
            removed.append(path)
            path.unlink()
        return real(first, *args, **kwargs)

    monkeypatch.setattr(owner, name, _remove_then_call)
    return removed


# Above ext4's limit of 65,000 hard links per file.
_LINK_LIMIT_PROBE = 70_000


def fill_hard_links(target: pathlib.Path, scratch: pathlib.Path) -> None:
    """Hard-link ``target`` from ``scratch`` until the filesystem refuses another link with
    EMLINK; skip the test on a filesystem that allows more than _LINK_LIMIT_PROBE links."""
    scratch.mkdir()
    for i in range(_LINK_LIMIT_PROBE):
        try:
            os.link(target, scratch / str(i))
        except OSError as e:
            if e.errno != errno.EMLINK:
                raise
            return
    pytest.skip(f"{target}'s filesystem allows more than {_LINK_LIMIT_PROBE} hard links")


@contextlib.contextmanager
def writable_directory(directory: pathlib.Path) -> Generator[None]:
    """Give the owner write on ``directory`` for the block, a cache tree's read-only one
    included, then put its mode back. Directories only: a file there may be a hard link of a
    cache object, which a chmod would change too."""
    mode = stat.S_IMODE(os.lstat(directory).st_mode)
    os.chmod(directory, mode | stat.S_IWUSR)
    try:
        yield
    finally:
        os.chmod(directory, mode)


def copy_tree_member(member: pathlib.Path, mode: int) -> None:
    """Make the file ``member`` of a whole-directory cache tree a private copy with ``mode``, as
    pivot 0.12.8's ``copytree`` left every member: its bytes copied beside it, given ``mode``,
    and renamed over it (``writable_directory``). A member that was a hard link of its cache
    object no longer shares it, and the object keeps its mode and bytes."""
    staged = member.with_name(f".{member.name}.private-copy")
    with writable_directory(member.parent):
        shutil.copyfile(member, staged)
        os.chmod(staged, mode)
        os.replace(staged, member)


def copy_tree_members(tree: pathlib.Path, hashed: listing.HashedDirectory) -> None:
    """Give the whole-directory cache tree ``tree`` of ``hashed`` the form pivot 0.12.8
    published: each member a private copy with the mode of its listed bit
    (``copy_tree_member``)."""
    for entry in hashed["listing"]["files"]:
        copy_tree_member(tree / entry["relpath"], 0o555 if entry["isexec"] else 0o444)


def mark_for_another_listing(tree: pathlib.Path) -> listing.DirListing:
    """Overwrite the marker of the marked whole-directory cache tree ``tree`` with the bytes of
    another listing, as a listing whose hash is the same leaves it; return that listing."""
    marker = cache._tree_layout_marker(tree)
    other = listing.DirListing(
        files=[
            types.DirManifestEntry(
                relpath="other.txt", hash="0123456789abcdef", size=6, isexec=False
            )
        ],
        empty_dirs=[],
    )
    other_bytes = listing.encode(other)
    assert other_bytes != marker.read_bytes()
    cache._mark_tree(tree, other_bytes)
    assert marker.read_bytes() == other_bytes
    return other


# The page, and the section of it, whose one ``sh`` block ``delete_commands`` reads
_CACHING_DOC = pathlib.Path(__file__).parents[3] / "docs" / "concepts" / "caching.md"
_DELETE_HEADING = re.compile(r"^(#+) Deleting a project\n", re.MULTILINE)
_SH_BLOCK = re.compile(r"^```sh\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def delete_commands(path: pathlib.Path) -> list[str]:
    """Each command of the one ``sh`` block in the section "Deleting a project" of
    ``docs/concepts/caching.md``, in order, with ``<project>`` replaced by ``path`` quoted for
    ``sh`` (``shlex.quote``)."""
    text = _CACHING_DOC.read_text()
    heading = _DELETE_HEADING.search(text)
    assert heading is not None, f'{_CACHING_DOC} has no heading "Deleting a project"'
    section = text[heading.end() :]
    following = re.search(rf"^#{{1,{len(heading[1])}}} ", section, re.MULTILINE)
    if following is not None:
        section = section[: following.start()]
    blocks = _SH_BLOCK.findall(section)
    assert len(blocks) == 1, f'"Deleting a project" in {_CACHING_DOC} holds {len(blocks)} sh blocks'
    quoted = shlex.quote(str(path))
    return [line.replace("<project>", quoted) for line in blocks[0].splitlines() if line.strip()]


def run_commands(commands: list[str]) -> None:
    """Run each of ``commands`` with ``sh -c``, in order: each exits 0."""
    for command in commands:
        proc = subprocess.run(["sh", "-c", command], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, (command, proc.stderr)


def run_refusal_commands(message: str, tree: pathlib.Path) -> None:
    """Run (``run_commands``) the commands a commit refused at the tree ``tree`` gives, which
    must be the first ``message`` gives in backticks once its whitespace is joined (the CLI's
    output wraps): the commands of "Deleting a project" given the tree (``delete_commands``),
    then an ``rm -f`` of its marker. The tree and its marker are then gone."""
    marker = cache._tree_layout_marker(tree)
    expected = [*delete_commands(tree), f"rm -f {shlex.quote(str(marker))}"]
    spans = re.findall(r"`([^`]+)`", " ".join(message.split()))
    assert spans[: len(expected)] == expected, message
    run_commands(expected)
    assert not os.path.lexists(tree)
    assert not os.path.lexists(marker)


# The 11 characters Pivot treats as control characters besides Unicode category Cc: the
# bidirectional embedding, override and isolate controls reorder the text after them, and the line
# and paragraph separators break its line.
LAYOUT_CONTROLS = [
    pytest.param("\u202a", id="lre"),
    pytest.param("\u202b", id="rle"),
    pytest.param("\u202c", id="pdf"),
    pytest.param("\u202d", id="lro"),
    pytest.param("\u202e", id="rlo"),
    pytest.param("\u2066", id="lri"),
    pytest.param("\u2067", id="rli"),
    pytest.param("\u2068", id="fsi"),
    pytest.param("\u2069", id="pdi"),
    pytest.param("\u2028", id="line-separator"),
    pytest.param("\u2029", id="paragraph-separator"),
]


class MultilineText:
    """A value whose ``str()`` and ``repr()`` each hold a line feed: outside text that a
    conversion makes before its control characters are escaped."""

    @override
    def __str__(self) -> str:
        return "a\nb"

    @override
    def __repr__(self) -> str:
        return "<a\nb>"


class FailedConversion:
    """A value whose ``str()`` raises ``ValueError("conversion failed")``."""

    @override
    def __str__(self) -> str:
        raise ValueError("conversion failed")


def _converted(calls: list[str], conversion: str) -> NoReturn:
    """Record in ``calls`` that a trap was turned into text by ``conversion``, and fail."""
    calls.append(conversion)
    raise AssertionError(f"{conversion}() of a value the code must not turn into text")


class TrapMapping(dict[object, object]):
    """A mapping whose ``str()``, ``repr()`` and ``format()`` each append their name to
    ``calls``, a list the test owns, and then raise ``AssertionError``. The test asserts ``calls``
    is empty: ``logging`` catches what a lazy ``%s`` argument raises in its handler and prints it,
    so the raise alone would not fail the test."""

    calls: list[str]

    def __init__(self, calls: list[str], items: Mapping[object, object]) -> None:
        super().__init__(items)
        self.calls = calls

    @override
    def __str__(self) -> str:
        return _converted(self.calls, "str")

    @override
    def __repr__(self) -> str:
        return _converted(self.calls, "repr")

    @override
    def __format__(self, format_spec: str) -> str:
        return _converted(self.calls, "format")


class TrapList(list[object]):
    """A list that records and fails its conversion to text, as ``TrapMapping`` does."""

    calls: list[str]

    def __init__(self, calls: list[str], items: Iterable[object]) -> None:
        super().__init__(items)
        self.calls = calls

    @override
    def __str__(self) -> str:
        return _converted(self.calls, "str")

    @override
    def __repr__(self) -> str:
        return _converted(self.calls, "repr")

    @override
    def __format__(self, format_spec: str) -> str:
        return _converted(self.calls, "format")


class TrapKey(tuple[object, ...]):
    """A hashable sequence, as YAML reads a sequence used as a mapping key, that records and
    fails its conversion to text, as ``TrapMapping`` does."""

    calls: list[str]

    def __new__(cls, calls: list[str], items: Iterable[object]) -> Self:
        return super().__new__(cls, items)

    def __init__(self, calls: list[str], items: Iterable[object]) -> None:
        super().__init__()
        self.calls = calls

    @override
    def __str__(self) -> str:
        return _converted(self.calls, "str")

    @override
    def __repr__(self) -> str:
        return _converted(self.calls, "repr")

    @override
    def __format__(self, format_spec: str) -> str:
        return _converted(self.calls, "format")


def doubling_alias_chain(levels: int, leaf: str) -> str:
    """YAML text of a top-level ``chain`` sequence of ``levels`` anchored lists: ``&l0`` holds the
    scalar ``leaf`` twice, and each later ``&l<n>`` holds ``*l<n-1>`` twice. An alias of the last,
    ``*l<levels-1>``, is a list of ``2**levels`` leaves in a text that grows by one line a level;
    ``str()`` of it writes every leaf."""
    lines = [f"chain:\n  - &l0 ['{leaf}', '{leaf}']\n"]
    lines.extend(f"  - &l{level} [*l{level - 1}, *l{level - 1}]\n" for level in range(1, levels))
    return "".join(lines)


def completed_stages(stdout: str) -> dict[str, dict[str, object]]:
    """The `stage_complete` event of each stage a `--jsonl` run reports, by stage."""
    events = jsonl_events(stdout)
    return {event["stage"]: event for event in events if event["type"] == "stage_complete"}


def run_keys(stdout: str) -> dict[str, str]:
    """The run key each stage a `--jsonl` run reports one for (``completed_stages``), by stage."""
    keys = dict[str, str]()
    for stage, event in completed_stages(stdout).items():
        key = event["run_key"] if "run_key" in event else None
        if isinstance(key, str):
            keys[stage] = key
    return keys


def decision_of(explanation: types.StageExplanation) -> skip.Decision:
    """Wrap an explanation for tests that replace the shared decision boundary. It names the
    decision's ``outcome``, ``run_key`` and ``waits_on``, as the one ``skip.decide`` gives does."""
    assert "outcome" in explanation, explanation
    assert "run_key" in explanation, explanation
    assert "waits_on" in explanation, explanation
    return skip.Decision(
        outcome=explanation["outcome"],
        reason=explanation["reason"],
        source=explanation["source"] if "source" in explanation else None,
        run_key=explanation["run_key"],
        waits_on=explanation["waits_on"],
        explanation=explanation,
        params={},
        dep_hashes={},
        to_restore=[],
        row=None,
        miss=None,
    )


def cli_env(home: pathlib.Path, **extra: str | None) -> dict[str, str]:
    """The environment an installed-CLI test starts a command in.

    This process's environment without any ``PIVOT*`` variable (a developer's
    ``PIVOT_CACHE_DIR`` or ``PIVOT_UNSAFE_FINGERPRINTING`` never reaches the command, nor do the
    suite inputs the test process keeps), without the names in
    ``shell_isolation.SHELL_VARIABLES_REMOVED``, and with ``HOME`` set to ``home`` so the
    developer's global config does not apply. Then ``extra``: a string value sets its variable, and
    ``None`` removes it (a variable already absent stays absent).
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PIVOT") and key not in shell_isolation.SHELL_VARIABLES_REMOVED
    }
    env["HOME"] = str(home)
    for key, value in extra.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def run_cli(
    cwd: pathlib.Path,
    home: pathlib.Path,
    *argv: str,
    extra_env: Mapping[str, str | None] | None = None,
    stdin: int | None = None,
    timeout: float = 300,
) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` (``pivot`` or a setup command such as ``git``) in ``cli_env(home)``.

    ``extra_env`` goes to ``cli_env``: a string value sets its variable, ``None`` removes it.
    ``stdin`` is the command's standard input (``None`` inherits this process's, or pass
    ``subprocess.DEVNULL``); a command still running after ``timeout`` seconds is killed and
    ``subprocess.TimeoutExpired`` raised. Output is captured as text, with undecodable bytes
    replaced; the exit code is not checked.
    """
    return subprocess.run(
        argv,
        cwd=cwd,
        env=cli_env(home, **(extra_env or {})),
        stdin=stdin,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )


def run_pivot(
    cwd: pathlib.Path,
    home: pathlib.Path,
    *args: str,
    extra_env: Mapping[str, str | None] | None = None,
    stdin: int | None = None,
    timeout: float = 300,
) -> subprocess.CompletedProcess[str]:
    """Run the installed ``pivot`` with ``args`` in ``cwd``, as ``run_cli`` runs a command."""
    return run_cli(cwd, home, PIVOT, *args, extra_env=extra_env, stdin=stdin, timeout=timeout)


@contextlib.contextmanager
def restored_cli_logging() -> Iterator[None]:
    """Temporarily detach root handlers for a block that configures logging.

    The block may change the root's handlers and level and the ``watchfiles`` logger's level.
    Restore those saved handlers and levels when the block ends.
    """
    root = logging.getLogger()
    watchfiles_logger = logging.getLogger("watchfiles")
    saved_handlers = root.handlers[:]
    saved_level = root.level
    saved_watchfiles_level = watchfiles_logger.level
    for handler in saved_handlers:
        root.removeHandler(handler)
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)
        watchfiles_logger.setLevel(saved_watchfiles_level)


async def wait_for_socket(socket_path: pathlib.Path, timeout: float = 5.0) -> None:
    """Wait for Unix socket to be created and connectable.

    Args:
        socket_path: Path to the Unix socket file.
        timeout: Maximum time to wait in seconds.

    Raises:
        TimeoutError: If socket is not created within timeout.
    """
    deadline = anyio.current_time() + timeout
    while anyio.current_time() < deadline:
        if socket_path.exists():
            try:
                mode = socket_path.stat().st_mode
                if stat.S_ISSOCK(mode):
                    connection = await anyio.connect_unix(str(socket_path))
                    await connection.aclose()
                    return
            except (OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
                pass
        await anyio.sleep(0.05)
    msg = f"Socket {socket_path} not created and connectable within {timeout}s"
    raise TimeoutError(msg)


def clean_env() -> dict[str, str]:
    """Return ``os.environ`` without the workspace's ``VIRTUAL_ENV*`` and ``PYTHONPATH*``."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("VIRTUAL_ENV", "PYTHONPATH"))}


def uv_executable() -> str:
    """The uv executable ``PIVOT_TEST_UV`` names. CI runs the suite without uv on PATH and sets
    it; a test that needs uv runs only in CI (``CI`` set), and fails here if it is unset."""
    uv = os.environ.get("PIVOT_TEST_UV", "")
    if not (pathlib.Path(uv).is_file() and os.access(uv, os.X_OK)):
        pytest.fail(f"PIVOT_TEST_UV must name the uv executable; it is {uv!r}", pytrace=False)
    return uv


def venv_pivot(venv: pathlib.Path, *specs: str) -> str:
    """Make a Python 3.13 venv at ``venv`` with ``uv_executable()``, install ``specs`` into it
    (a wheel path, ``pivot==<version>``, other requirements), and return its ``pivot``. An install
    that builds ``incremental-python`` from its source (``engine_requirements``) takes minutes
    where uv's cache does not hold that build yet."""
    uv = uv_executable()
    commands = (
        [uv, "venv", "--python", "3.13", str(venv)],
        [uv, "pip", "install", "--python", str(venv / "bin" / "python"), *specs],
    )
    for command in commands:
        ran = subprocess.run(
            command,
            cwd=venv.parent,
            env=clean_env(),
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr
    return str(venv / "bin" / "pivot")


@functools.cache
def engine_requirements() -> tuple[str, ...]:
    """What an install of this tree's pivot into a new venv takes beside it. Pivot requires the
    version of ``incremental-python`` that ``packages/incremental-python`` holds, which a pull
    request can raise before PyPI has it: until then, the wheel that ``PIVOT_TEST_INCREMENTAL_PYTHON``
    names (CI builds it once for the run), else that folder, which the install builds
    (``scripts/build_recorder_wheel.py published``)."""
    root = pathlib.Path(__file__).resolve().parents[3]
    asked = subprocess.run(
        [sys.executable, str(root / "scripts" / "build_recorder_wheel.py"), "published"],
        env={key: value for key, value in os.environ.items() if key != "GITHUB_OUTPUT"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert asked.returncode == 0, asked.stdout + asked.stderr
    if "published=true" in asked.stdout.split():
        return ()
    if wheel := os.environ.get("PIVOT_TEST_INCREMENTAL_PYTHON"):
        return (wheel,)
    return (f"incremental-python @ {(root / 'packages' / 'incremental-python').as_uri()}",)


@functools.cache
def git_version() -> tuple[int, int]:
    """The major and minor version of the ``git`` on PATH, which the git-oracle tests run."""
    out = subprocess.run(["git", "--version"], capture_output=True, text=True, check=True).stdout
    found = re.search(r"(\d+)\.(\d+)", out)
    assert found is not None, out
    return int(found[1]), int(found[2])


def git_differs_before_2_52(line: bytes) -> bool:
    """Whether a git older than 2.52 matches the ignore-file line ``line`` otherwise than 2.52
    and Pivot do: a pattern holding a ``/`` whose first wildcard is a ``**`` right after a byte
    that is not ``/``. git 2.52 gives wildmatch the literal prefix's last byte, so that ``**``
    is a ``*``; before it, git dropped the whole prefix and the ``**`` spanned directories (git
    commit 1940a02dc1, "match_pathname(): give fnmatch one char of prefix context")."""
    pattern = line.removesuffix(b"\r").partition(b"\0")[0].rstrip(b" ")
    if not pattern or pattern.startswith(b"#"):
        return False
    pattern = pattern.removeprefix(b"!").removesuffix(b"/")
    if b"/" not in pattern:
        return False
    pattern = pattern.removeprefix(b"/")
    first = next((i for i, byte in enumerate(pattern) if byte in b"*?[\\"), len(pattern))
    return first > 0 and pattern[first : first + 2] == b"**" and pattern[first - 1] != ord("/")


def incremental_stop(output: str, stage: str) -> str | None:
    """How a released pivot's ``repro`` left ``stage``, an incremental stage, without running it.

    ``"refused"`` when it printed its cache-missing refusal for the stage; ``"blocked"`` when it
    marked the stage blocked behind another stage's failure; ``None`` otherwise (the stage ran,
    or the output does not name it). Which of two independent incremental stages refuses and
    which is blocked depends on which one a worker reaches first, so a test asserts that each
    stopped and that one refused, never the order.
    """
    flat = " ".join(output.split())
    if f"Cache missing for incremental output '{stage}'" in flat:
        return "refused"
    if re.search(rf"(?<!\S){re.escape(stage)} blocked(?!\S)", flat):
        return "blocked"
    return None


# Default pipeline for register_test_stage(). The conftest fixture
# bind_test_pipeline_helper sets it to the test_pipeline fixture's Pipeline for
# every test that uses test_pipeline (directly or via mock_discovery etc.).
_test_pipeline: PipelineLike | None = None


def get_test_pipeline() -> PipelineLike:
    """Get the current test pipeline.

    Raises RuntimeError if no test pipeline is set.
    """
    if _test_pipeline is None:
        raise RuntimeError(
            "No test pipeline available. Use the 'test_pipeline' fixture or call "
            + "set_test_pipeline() before registering stages."
        )
    return _test_pipeline


def set_test_pipeline(pipeline: PipelineLike | None) -> None:
    """Set the module-level test pipeline."""
    global _test_pipeline
    _test_pipeline = pipeline


def _original_func(func: Callable[..., Any]) -> Callable[..., Any]:
    """Return the undecorated function behind an @stage wrapper."""
    return inspect.unwrap(func)


def _param_types(func: Callable[..., Any]) -> dict[str, object]:
    """Resolve parameter type hints, unwrapping Annotated[T, ...] to T."""
    hints = typing.get_type_hints(_original_func(func), include_extras=True)
    result = dict[str, object]()
    for param_name, hint in hints.items():
        if param_name == "return":
            continue
        if typing.get_origin(hint) is typing.Annotated:
            hint = typing.get_args(hint)[0]
        result[param_name] = hint
    return result


def _params_class(hint: object) -> type[stage_def.StageParams] | None:
    if isinstance(hint, type) and issubclass(hint, stage_def.StageParams):
        return hint
    return None


def _annotation_params_class(
    func: Callable[..., Any], param: inspect.Parameter
) -> type[stage_def.StageParams] | None:
    """Resolve a parameter's StageParams class without evaluating other annotations.

    String annotations are looked up by name in the function's module globals; a
    name defined only in the generated file (``extra_code``) resolves to None.
    """
    annotation = param.annotation
    if isinstance(annotation, str):
        annotation = getattr(func, "__globals__", {}).get(annotation.strip())
    return _params_class(annotation)


def register_test_stage(
    func: Callable[..., Any],
    name: str | None = None,
    params: type[stage_def.StageParams] | stage_def.StageParams | None = None,
    resources: dict[str, int | str] | None = None,
    *,
    deps: Mapping[str, DepValue] | None = None,
    pipeline: PipelineLike | None = None,
) -> compose.ArtifactHandle:
    """Register a stage for testing and return its output handle.

    The stage is recorded with the compositional API (``with Pipeline(...)`` and
    an ``@stage`` call) and merged into the target pipeline, so it is registered
    as ``<pipeline name>/<name>``. Outputs come from the function's return type;
    pivot chooses their paths (see ``get_output_path``).

    Args:
        func: The stage function, plain or already decorated with ``@stage``.
        name: Stage name (defaults to the function name).
        params: StageParams class or instance. ``None`` instantiates the
            function's StageParams parameter type with its defaults.
        resources: Scheduler resources written into the registered stage info.
        deps: Value for each dependency parameter: an ArtifactHandle (another
            stage's output, e.g. a previous ``register_test_stage`` return value,
            or ``pipeline.input(...)``), a list of handles, or a ``str`` naming an
            input file relative to the project root.
        pipeline: Pipeline to register with. Defaults to the test pipeline set
            via ``set_test_pipeline`` (the ``test_pipeline`` fixture binds it).

    Raises:
        ValidationError: If a stage with the same name is already registered.
        TypeError: If ``params`` is given but the function has no StageParams parameter.
    """
    target = pipeline or get_test_pipeline()
    stage_func = func if hasattr(func, "__wrapped__") else compose.stage(func)
    param_types = _param_types(func)
    params_arg = next(
        (n for n, hint in param_types.items() if _params_class(hint) is not None), None
    )
    if params is not None and params_arg is None:
        raise TypeError(
            f"register_test_stage: {_original_func(func).__name__} has no StageParams "
            + "parameter, but params was given"
        )

    with compose.Pipeline(target.name, root=target.root) as builder:
        kwargs = dict[str, object]()
        for param_name, value in (deps or {}).items():
            if isinstance(value, str):
                hint = param_types.get(param_name)
                input_type = hint if isinstance(hint, type) else None
                if input_type is None:
                    kwargs[param_name] = builder.input(value, path=value)
                else:
                    kwargs[param_name] = builder.input(value, t=input_type, path=value)
            else:
                kwargs[param_name] = value
        if params_arg is not None:
            if isinstance(params, stage_def.StageParams):
                kwargs[params_arg] = params
            elif params is not None:
                kwargs[params_arg] = params()
            else:
                params_cls = _params_class(param_types[params_arg])
                assert params_cls is not None
                kwargs[params_arg] = params_cls()
        handle = typing.cast("compose.ArtifactHandle", stage_func(**kwargs))
        node = handle._source
        if name is not None and isinstance(node, compose._StageNode):
            node.name = name

    stage_name = name or _original_func(func).__name__
    qualified_name = f"{target.name}/{stage_name}"
    if qualified_name in target.list_stages():
        raise exceptions.ValidationError(f"Stage '{qualified_name}' already registered")
    target.include(builder)
    if resources:
        target.get_stage(qualified_name)["resources"] = dict(resources)
    return handle


def get_output_path(
    stage_name: str, key: str | None = None, *, pipeline: PipelineLike | None = None
) -> pathlib.Path:
    """Return the workspace path pivot writes a registered stage's output to.

    Args:
        stage_name: Stage name, bare (``"train"``) or qualified (``"test/train"``).
        key: Output key for TypedDict-returning stages; ``None`` for single outputs.
        pipeline: Pipeline holding the stage. Defaults to the test pipeline.
    """
    target = pipeline or get_test_pipeline()
    (qualified_name,) = stage_names.resolve_targets(
        [stage_name], dict.fromkeys(target.list_stages()), ()
    )
    outs = target.get_stage(qualified_name)["outs"]
    ref = next((out for out in outs if out.identity.key == key), None)
    if ref is None:
        available = [out.identity.key for out in outs]
        raise KeyError(f"Stage '{qualified_name}' has no output {key!r}. Available: {available}")
    workspace = store.WorkspaceStore(
        project_root=project.get_project_root(),
        pipeline_name=target.name,
        input_bindings=target.input_bindings,
    )
    return workspace.resolve_display_path(ref)


def create_pipeline_py(
    stages: Sequence[Callable[..., Any]],
    *,
    path: pathlib.Path | None = None,
    extra_imports: str = "",
    extra_code: str = "",
    names: Mapping[str, str] | None = None,
    args: Mapping[str, Mapping[str, str]] | None = None,
) -> pathlib.Path:
    """Create a pipeline.py file that defines the given stages in a ``Pipeline("test")``.

    This is useful for CLI tests that use runner.isolated_filesystem()
    and need discover_pipeline() to find stages.

    The file holds each stage function's source, wraps it in ``@stage`` if needed,
    and calls the stages in order inside ``with Pipeline("test") as pipeline:``,
    binding each call's handle to ``<stage name>_out`` so later stages can use it.

    Args:
        stages: Stage functions to include, in call order. Their source code
            is copied into the generated file.
        path: Directory to create pipeline.py in. Defaults to current directory.
        extra_imports: Additional import statements to include at the top.
        extra_code: Additional code to include (e.g., StageParams classes).
        names: Mapping of function names to stage names; the copied function
            is renamed, e.g. {"_helper_process": "process"} defines ``process``.
        args: Mapping of stage name to {parameter: Python expression} for the
            stage call, e.g. {"process": {"data": "pipeline.input('in.csv', path='in.csv')"}}
            or {"train": {"data": "process_out"}}. A StageParams parameter
            without an expression gets ``ParamsType()``; a parameter with a default
            may be omitted; any other parameter must have an expression.

    Returns:
        Path to the created pipeline.py file.

    Raises:
        ValueError: If a dependency parameter has no expression in ``args``.
    """
    target_dir = path or pathlib.Path.cwd()
    pipeline_path = target_dir / "pipeline.py"
    names = names or {}
    args = args or {}

    lines = [
        "from __future__ import annotations",
        "",
        "import pathlib",
        "from typing import Annotated, TypedDict",
        "",
        "from pivot import compose, loaders, stage_def",
        "from pivot.compose import Pipeline, stage",
    ]
    if extra_imports:
        lines.append(extra_imports)
    lines.append("")
    if extra_code:
        lines.append(extra_code)
        lines.append("")

    calls = list[str]()
    for func in stages:
        original = _original_func(func)
        func_name = original.__name__
        stage_name = names.get(func_name, func_name)
        source = textwrap.dedent(inspect.getsource(original))
        if stage_name != func_name:
            source = re.sub(
                rf"^(\s*(?:async\s+)?def\s+){re.escape(func_name)}\(",
                rf"\g<1>{stage_name}(",
                source,
                count=1,
                flags=re.MULTILINE,
            )
        lines.append(source)
        if not hasattr(func, "__wrapped__"):
            lines.append(f"{stage_name} = stage({stage_name})")
        lines.append("")

        stage_args = args.get(stage_name, {})
        call_args = list[str]()
        for param_name, param in inspect.signature(original).parameters.items():
            if param_name in stage_args:
                call_args.append(f"{param_name}={stage_args[param_name]}")
                continue
            params_cls = _annotation_params_class(original, param)
            if params_cls is not None:
                call_args.append(f"{param_name}={params_cls.__name__}()")
                continue
            if param.default is not inspect.Parameter.empty:
                continue
            raise ValueError(
                f"create_pipeline_py: stage {stage_name!r} parameter {param_name!r} "
                + "needs an expression in args"
            )
        calls.append(f"    {stage_name}_out = {stage_name}({', '.join(call_args)})")

    lines.append('with Pipeline("test") as pipeline:')
    lines.extend(calls or ["    pass"])
    lines.append("")

    pipeline_path.write_text("\n".join(lines))
    return pipeline_path


def discover_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: Mapping[str, str],
    pipeline: str,
) -> PipelineLike:
    """Write a project at `tmp_path/project`: `files` (each path relative to its root, with its
    text), `pipeline` as its `pipeline.py`, and `.git` and `.pivot` directories. Make it the
    project root and return the pipeline discovery finds there."""
    root = tmp_path / "project"
    for rel_path, text in {**files, "pipeline.py": pipeline}.items():
        (root / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (root / rel_path).write_text(text)
    (root / ".git").mkdir(exist_ok=True)
    (root / ".pivot").mkdir(exist_ok=True)
    monkeypatch.setattr(project, "_project_root_cache", root)
    loaded = discovery.discover_pipeline(project_root=root)
    assert loaded is not None, "the project must define a pipeline"
    return loaded


class _ProjectSourceFinder(importlib.abc.MetaPathFinder):
    root: pathlib.Path

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root.resolve()

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: stdlib_types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        for entry in (str(self.root),) if path is None else path:
            directory = pathlib.Path(entry).resolve()
            if directory.is_relative_to(self.root):
                spec = discovery._project_finder_for(str(directory)).find_spec(fullname, target)
                if spec is not None:
                    return spec
        return None


@contextlib.contextmanager
def project_imports(root: pathlib.Path) -> Iterator[None]:
    """Load only this temporary project's modules through Pivot, before pytest's rewrite hook."""
    discovery.install_user_code_loader(str(root))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "meta_path", [_ProjectSourceFinder(root), *sys.meta_path])
        yield


def project_module(root: pathlib.Path, text: str, name: str = "stages") -> stdlib_types.ModuleType:
    """Write ``text`` as ``root/<name>.py``, import it, and return the module.

    A ``@no_fingerprint`` stage hashes the file that defines it, which must be a file of the
    project (``code_files.code_files``), so a test whose project root is a temporary directory
    defines its stages here instead of in the test module. Two stages that must share one
    function object come from one call.
    """
    path = root / f"{name}.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(
        name, path, loader=discovery._ProjectSourceLoader(name, str(path))
    )
    assert spec is not None and spec.loader is not None, f"no spec for {path}"
    module = importlib.util.module_from_spec(spec)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


def import_before_recorder(
    path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> stdlib_types.ModuleType:
    """Import `path` as a plain `sys.path` import does, with CPython's source file loader and no
    recorder installed: what `sitecustomize` or a `.pth` import line does before Pivot starts."""
    name = f"unseen_{uuid.uuid4().hex}"
    spec = discovery._original_spec_from_file_location(name, path)
    assert spec is not None and type(spec.loader) is importlib.machinery.SourceFileLoader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def mount_table(
    monkeypatch: pytest.MonkeyPatch,
    path: pathlib.Path,
    mount_entries: Sequence[tuple[int, str, str] | tuple[int, str, str, str]],
) -> None:
    """Point the shared mount parser at mountinfo entries, with an empty memo of the table.

    Each entry is ``(device, mount point, filesystem type[, super options])``; options default
    to ``rw``. Tests use ``tmpfs,inode32`` and ``tmpfs,inode64`` to exercise tmpfs's inode rule.
    """
    lines = list[str]()
    for mount_id, entry in enumerate(mount_entries, 90):
        device, point, fstype, *rest = entry
        super_options = rest[0] if rest else "rw"
        escaped = point.replace("\\", "\\134").replace(" ", "\\040")
        lines.append(
            f"{mount_id} 1 {os.major(device)}:{os.minor(device)} / {escaped} "
            + f"rw,relatime shared:{mount_id} - {fstype} /dev/fake{mount_id} {super_options}\n"
        )
    path.write_text("".join(lines))
    monkeypatch.setattr(mounts_module, "_MOUNTINFO", path)
    monkeypatch.setattr(mounts_module, "_MOUNTS_MEMO", mounts_module._MountsMemo())


def hold_write_lock(state_dir: str, held: Event, release: Event) -> None:
    """Hold the state database's write lock in ``state_dir`` until ``release`` is set; the
    target of a spawned process, so it lives in this importable module."""
    db = state.StateDB(pathlib.Path(state_dir))
    with db, db._write_transaction(timeout=10.0):
        held.set()
        release.wait(120)


# The stage the worker builders below run, in pipeline `skip`
WORKER_STAGE = "skip/consume"
# The code manifest WORKER_STAGE runs with
WORKER_FINGERPRINT = {"self:consume": "0123456789abcdef"}


def registry_stage_info(func: object) -> registry.RegistryStageInfo:
    """The registry entry of stage ``api/use``, which runs ``func`` on one JSON dependency,
    ``data``."""
    data = types.ArtifactRef(
        identity=types.ArtifactIdentity(producer="upstream", key="data"),
        format=loaders.JSON[dict[str, int]](),
        python_type=dict,
        tag=types.ArtifactTag.DATA,
    )
    assert callable(func)
    return registry.RegistryStageInfo(
        func=func,
        name="api/use",
        deps={"data": data},
        outs=[],
        incremental_inputs={},
        params=None,
        resources={},
        variant=None,
        signature=inspect.signature(func),
        fingerprint=None,
        params_arg_name=None,
        state_dir=None,
        collection_params={},
        no_fingerprint=False,
        code_deps=[],
        input_paths={},
        unsafe_fingerprint=False,
    )


def artifact_ref(
    producer: str,
    key: str | None = None,
    *,
    tag: types.ArtifactTag = types.ArtifactTag.DATA,
    loader: loaders.Reader[object]
    | loaders.Writer[object]
    | loaders.Loader[object, object]
    | None = None,
) -> types.ArtifactRef:
    """The ``str`` artifact ``key`` of ``producer``, read and written by ``loader`` (None: by
    ``loaders.Text()``)."""
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=producer, key=key),
        format=loaders.Text() if loader is None else loader,
        python_type=str,
        tag=tag,
    )


def worker_stage_info(
    func: Callable[..., object],
    root: pathlib.Path,
    worker_env: pathlib.Path,
    *,
    deps: dict[str, types.ArtifactRef] | None = None,
    outs: list[types.ArtifactRef] | None = None,
    bindings: dict[str, str] | None = None,
    no_commit: bool = True,
    force: bool = False,
    unsafe_fingerprint: bool = False,
) -> worker.WorkerStageInfo:
    """What the coordinator sends a worker to run ``func`` as WORKER_STAGE in the project at
    ``root`` with the cache of ``worker_env``. By default the stage reads raw.txt as its
    dependency ``data`` and writes one text output."""
    return worker.WorkerStageInfo(
        func=func,
        fingerprint=dict(WORKER_FINGERPRINT),
        deps={"data": artifact_ref("raw", tag=types.ArtifactTag.INPUT)} if deps is None else deps,
        outs=[artifact_ref(WORKER_STAGE)] if outs is None else outs,
        store_spec=typing.cast(
            "store.StoreSpec",
            typing.cast(
                "object",
                {
                    "cache_dir": str(worker_env / "files"),
                    "project_root": str(root),
                    "pipeline_name": "skip",
                    "input_bindings": {"raw": "raw.txt"} if bindings is None else bindings,
                    "checkout_modes": cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
                },
            ),
        ),
        signature=None,
        params=None,
        variant=None,
        overrides={},
        run_id="test_run",
        force=force,
        no_commit=no_commit,
        params_arg_name=None,
        project_root=root,
        state_dir=root / ".pivot",
        state_dir_resolution=root / ".pivot",
        collection_params={},
        incremental_inputs={},
        unsafe_fingerprint=unsafe_fingerprint,
        no_fingerprint=False,
        declared_code_files=(),
        loaded_sources_token="",
    )


def worker_output_path(root: pathlib.Path) -> pathlib.Path:
    """The path of WORKER_STAGE's one text output in the project at ``root``."""
    return root / "data" / f"{WORKER_STAGE}.txt"


def upper(data: str) -> str:
    """A stage function: its text dependency in upper case."""
    return data.upper()


def _helper_prepared(info: worker.WorkerStageInfo, stage_name: str) -> stage_code.Prepared:
    """The stage ``info`` sends a worker, as the run's settle builds it from the registry entry
    (``stage_code.prepare``): ``info``'s code, with the marks of modules edited or unreadable
    since they loaded."""
    code = stage_code.StageCode(
        manifest=info["fingerprint"],
        effective=worker.effective_source_fingerprint(info, info["fingerprint"]),
        sources_token=info["loaded_sources_token"],
        sources=info["loaded_sources"] if "loaded_sources" in info else None,
        declared_code_files=info["declared_code_files"],
        unsafe_fingerprint=info["unsafe_fingerprint"],
        read_submodules=(),
    )
    stage = skip.DecisionStage(
        name=stage_name,
        fingerprint=code.effective,
        params_instance=info["params"],
        overrides=info["overrides"],
        deps=info["deps"],
        outs=info["outs"],
        incremental=bool(info["incremental_inputs"]),
        unsafe_fingerprint=info["unsafe_fingerprint"],
        instance_of=info["instance_of"] if "instance_of" in info else None,
    )
    return stage_code.Prepared(stage, code)


def settle_request(
    info: worker.WorkerStageInfo, stage_name: str = WORKER_STAGE
) -> settle.SettleRequest:
    """The settle request of the stage ``info`` sends a worker, ``stage_name``: what the run's
    settle takes for it (``settle.settle_stage``)."""
    return settle.SettleRequest(
        prepare=functools.partial(_helper_prepared, info, stage_name),
        run_id=info["run_id"],
        force=info["force"],
        no_commit=info["no_commit"],
        project_root=info["project_root"],
        state_dir=info["state_dir"],
        store_spec=info["store_spec"],
    )


def settle_and_execute(
    stage_name: str,
    info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    *,
    remote: run_cache.RemoteRef | None = None,
    between: Callable[[worker.WorkerStageInfo], None] | None = None,
) -> tuple[types.StageResult, settle.Settled]:
    """Settle the stage as the coordinator does (``settle.settle_stage``), then, when it must
    run, run it in the worker under the artifact locks the settle holds for it, with the
    decision that sent it and the file hashes the settle read, and let the locks go. ``between``
    changes the workspace or the stage the worker gets after the decision and before the run.
    The stage's result, the settle's or the worker's, with the settle's file hashes it does not
    carry ahead of its own, as the coordinator's completion saves them; and the settle."""
    settled = settle.settle_stage(
        stage_name,
        settle_request(info, stage_name),
        cache_dir,
        remote=remote,
        remote_unreachable=threading.Event(),
    )
    if settled.result is not None:
        return settle.with_file_hashes(settled.result, settled.file_hash_entries), settled
    assert settled.held is not None, "a stage the settle sends to run has its locks held"
    run_info = info.copy()
    run_info["artifact_locks_held"] = True
    run_info["decided"] = worker.DecidedRun(
        reason=settled.decision.reason, run_key=settled.decision.run_key
    )
    run_info["known_file_hashes"] = settled.file_hash_entries
    with settled.held:
        if between is not None:
            between(run_info)
        result = worker.execute_stage(stage_name, run_info, cache_dir, output_queue)
    return settle.with_file_hashes(result, settled.file_hash_entries), settled


def run_and_apply(
    info: worker.WorkerStageInfo,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[types.OutputMessage],
    stage: str = WORKER_STAGE,
) -> types.StageResult:
    """Settle and run the stage (``settle_and_execute``) and apply its deferred writes, as the
    coordinator does."""
    result, _ = settle_and_execute(stage, info, worker_env, output_queue)
    if "deferred_writes" in result:
        with state.StateDB(info["state_dir"]) as db:
            db.apply_deferred_writes(stage, result["deferred_writes"])
    return result


def workspace_store(root: pathlib.Path, bindings: dict[str, str]) -> store.WorkspaceStore:
    """The workspace of pipeline ``skip`` in the project at ``root``, with input ``bindings`` and
    its cache under ``.pivot/cache/files``."""
    return store.WorkspaceStore(
        project_root=root,
        pipeline_name="skip",
        input_bindings=bindings,
        cache_dir=root / ".pivot" / "cache" / "files",
    )


def wait_for_child(pid: int, timeout: float, hung: str) -> int:
    """The wait status of the fork child ``pid``, waited for at most ``timeout`` seconds. A child
    still running then fails the test with ``hung``; on any way out it is killed and reaped, so
    no child outlives the test."""
    reaped = False
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            waited, status = os.waitpid(pid, os.WNOHANG)
            if waited == pid:
                reaped = True
                return status
            time.sleep(0.01)
        pytest.fail(hung)
    finally:
        if not reaped:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)


SEEDS_VARIABLE = "PIVOT_DIFFERENTIAL_SEEDS"
"""Names a range of each full grid of the agreement and guard tests (``seeded_cases``), which a
long run takes beside the fixed cases the normal test job runs."""


def seeded_range() -> tuple[int, int] | None:
    """The range ``PIVOT_DIFFERENTIAL_SEEDS`` names, ``N`` as (0, N) and ``A:B`` as (A, B), or
    None where it is not set; a value of neither form raises ``ValueError``."""
    value = os.environ.get(SEEDS_VARIABLE)
    if value is None:
        return None
    first, colon, last = value.partition(":")
    return (int(first), int(last)) if colon else (0, int(value))


def seeded_cases[Case](full: Sequence[Case], fixed: Sequence[Case]) -> list[Case]:
    """``fixed``, then each case of ``full`` in the range ``PIVOT_DIFFERENTIAL_SEEDS`` names
    (``seeded_range``), cut to ``full``, that ``fixed`` does not hold: a range of any width
    leaves every fixed case in. A test module that imports another takes that module's cases
    too, under a range made for its own grid, so a range past ``full`` is refused by the
    coverage test of the module being run (``seeded_range_outside``), not here."""
    named = seeded_range()
    if named is None:
        return list(fixed)
    begin, end = named
    return [*fixed, *(case for case in full[max(begin, 0) : max(end, 0)] if case not in fixed)]


def seeded_range_outside(full: Sequence[object]) -> str | None:
    """Why the range ``PIVOT_DIFFERENTIAL_SEEDS`` names is no range of ``full``: it names no
    case, or one past ``full``; None where it is one, or the variable is not set."""
    named = seeded_range()
    if named is None or 0 <= named[0] < named[1] <= len(full):
        return None
    return (
        f"{SEEDS_VARIABLE}={os.environ[SEEDS_VARIABLE]} names cases outside the full grid, "
        + f"cases 0 to {len(full) - 1}, or none"
    )
