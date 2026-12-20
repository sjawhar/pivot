"""The start of a run (``engine.start.plan``) with its writes (``writes=True``) and as each
prediction of the run starts it (``writes=False``), compared fault by fault on one project.

Each mode runs on a copy of its own of the same project, so nothing this process keeps by path
carries from one mode to the other; the register entries the copy's root keys are named alike in
both (``_helper_entries``). ``_Recorder`` patches the I/O entry points (``os.open``,
``open``, ``os.stat``, ``os.lstat``, ``os.access``, ``os.statvfs``, ``os.scandir`` with the
type and status reads of each entry it yields (``_ScannedEntry``), ``os.listdir``,
``os.readlink``, ``lmdb.open`` and each call that writes) and records each path under the copy
that either mode touches. On each such path ``_FAULTS`` makes a fault that a read shows, as this
user can make it on the filesystem itself: a permission error, a directory in place of a file, a
file in place of a directory, other bytes of the same size, a missing parent below a directory
that cannot be written, a FIFO, a socket or a symlink to a FIFO in a file's place, a symlink
loop, a directory whose listing cannot be read. A read-only mount, which this user cannot make,
is simulated on a directory (a filesystem is mounted at a directory): ``os.statvfs`` of each path
at or below it reports ``ST_RDONLY``, ``os.access`` for writing refuses, each write there fails
with ``EROFS`` and each LMDB open with ``lmdb.Error``, as on such a mount. An open that would wait
on a FIFO with no writer ends the mode (``_Blocked``) instead of holding the test. A process whose
real and effective ids differ, which this user cannot make either, is simulated on a directory:
``os.access`` without ``effective_ids`` refuses each path at or below it, while with them it
answers as the filesystem does, as for real ids that own nothing there and effective ids that
own it all.

For each fault both modes end alike: the same error class and whole message, the stages it names
among them, or the same plan (``_Outcome``). The prediction writes nothing, and both read the
same paths in the same order (``_Recorder.reads``), outside the steps at which the run reads
only to decide its writes and the prediction reads to check them (``_REGIONS``): the making of
the state directory and the cache's (``state_dir.ensure_state_dir``, ``config.get_cache_dir``),
the open of the state database and its check (``state.open_state_database``), the registration
in the cache and its foresight (``naming.register_use``, ``naming.check_use``,
``naming.register_refuses_links``),
the walk memo's root, open and write (``track._memo_root``, ``track._open_memo``,
``track._write_memo``), the restore of each path the plan brings back
(``tracked_restore.restore_tracked``) and the save of the hashes read
(``state.save_file_hashes``). Their faults are compared by outcome. A prediction's walk of a
path through its record of restores is a region too (``workspace.restored_resolution``): it
decides whether that record is involved, a read of the prediction's model the run never makes.
An entry the run's restores write or its start removes, a path that resolves into one through a
link, and the listing of a directory that holds one, are compared by what each read of them
returns, a read of the disk or of a view (``_Recorder.compared``, ``_helper_answer``; a
prediction lists a directory through its view, ``restore_record.listed_names``), not by the order of
the disk reads behind that answer: the run reads the entry on the disk its restore changed, while
the prediction, which makes no restore, answers from its record of it. A symlink answers with
what it holds, relative to the copy's root, so that each copy's link to its own cache reads alike.
An entry another region makes or deletes (the run's registration in the cache, for one) is the
run's own: the prediction checks that write and never makes it, so a later read of it is
compared by neither order nor answer (``_Recorder.owned``).

A fault that only the attempted write tells (``ENOSPC``, ``EIO``, a cache object gone between
the plan and the restore) is made at the run's write and recorded as the run's own failure; the
prediction, which makes no write, ends as without it. A fault a read shows, a read-only mount and
a directory this user cannot write in included, is compared wherever the run meets it.

The full grid (``_FULL``) holds each mode, plain, targeted and leave-out, with each set of flags
(``_FLAGS``): ``--allow-uncached-incremental`` alone, with each of ``--checkout-missing``,
``--force`` and a lowered resource, and without it. Each of its cases makes each fault at each
path. The normal test job runs the fixed cases (``_FIXED``, and ``_WRITE_FIXED`` for the faults
only the write tells), each mode and each set of flags once, each with a covering set of its
faults (``_helper_covering``): one at each path, and each fault at least once.
``PIVOT_DIFFERENTIAL_SEEDS=N`` runs, beside the fixed cases, cases 0 to N-1 of the full grid, and
``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1, each case of the range making each fault at
each path; a range that is empty or reaches past the grid fails
``test_start_writes_fixed_cases_cover_every_path_fault_mode_and_flag``.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import dataclasses
import errno
import functools
import io
import operator
import os
import pathlib
import shutil
import stat
import time
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple, cast

import click.testing
import lmdb
import pytest

from pivot import api, cli, compose, config
from pivot import state_dir as state_dir_mod
from pivot.engine import start
from pivot.executor import tracked_restore
from pivot.storage import cache, naming, restore_record, track, workspace
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import OnError
from tests import helpers, owner_access

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator

    from _pytest.mark import ParameterSet

_INPUT = "data/raw/input.txt"
_IMAGES = "data/raw/images"
_PLAIN = "data/raw/plain.txt"
_EXTRA = "data/raw/extra.txt"
_GONE = "data/raw/gone.txt"
_READ = "test/_helper_read"
_CACHE = ".pivot/cache"


@compose.stage
def _helper_first() -> str:
    return "first"


@compose.stage
def _helper_read(raw: str) -> str:
    return raw.upper()


@compose.stage
def _helper_tree(images: str) -> str:
    return images


@compose.stage
def _helper_plain(raw: str) -> str:
    return raw


@compose.stage
def _helper_grow(raw: str, previous: str) -> Annotated[str, compose.incremental]:
    return previous + raw


@compose.stage(resources={"gpu": 1})
def _helper_gpu() -> str:
    return "gpu"


@compose.stage
def _helper_gone(raw: str) -> str:
    return raw


def _helper_pipeline(root: pathlib.Path) -> compose.Pipeline:
    """The project's pipeline: test/_helper_read reads the tracked file ``_INPUT``,
    test/_helper_tree the tracked directory ``_IMAGES``, test/_helper_plain and
    test/_helper_grow (incremental) the untracked ``_PLAIN``, test/_helper_gpu asks for one unit
    of ``gpu``, test/_helper_first reads nothing, and test/_helper_gone reads the tracked
    ``_GONE``, which ``--checkout-missing`` restores. No stage reads ``_EXTRA``."""
    with compose.Pipeline("test", root=root) as pipeline:
        plain = pipeline.input(_PLAIN, path=_PLAIN, t=str)
        _helper_first()
        _helper_read(pipeline.input(_INPUT, path=_INPUT, t=str))
        _helper_tree(pipeline.input(_IMAGES, path=_IMAGES, t=str))
        _helper_plain(plain)
        _helper_grow(plain, pipeline.previous())
        _helper_gpu()
        _helper_gone(pipeline.input(_GONE, path=_GONE, t=str))
    return pipeline


@contextlib.contextmanager
def _helper_in(root: pathlib.Path) -> Iterator[None]:
    """Work in the project at ``root``: its root, its configuration and its directory."""
    with api.project_scope(root), contextlib.chdir(root):
        yield


def _helper_project(root: pathlib.Path) -> pathlib.Path:
    """The project the faults are made in: ``_INPUT``, ``_IMAGES``, ``_EXTRA`` and ``_GONE``
    tracked with the real ``pivot track`` (their objects in the project's cache, the project
    registered there), ``_PLAIN`` untracked, and test/_helper_grow's incremental output on disk
    with no lock, so the cache does not hold it. Each stage is fingerprinted once here, so both
    modes, which share this process, start the fingerprint step equally warm, as two processes
    of the same project start it equally cold: the first walk of a stage's code in a process
    reads its sources, and caches keyed by the stage functions serve each later walk. Without
    it the mode that runs first reads more, a difference of this process's caches, not of disk."""
    root.mkdir()
    (root / ".pivot").mkdir()
    (root / ".git").mkdir()
    (root / _IMAGES / "sub").mkdir(parents=True)
    (root / _INPUT).write_text("input")
    (root / _IMAGES / "a.png").write_text("a")
    (root / _IMAGES / "sub" / "b.png").write_text("b")
    (root / _PLAIN).write_text("plain")
    (root / _EXTRA).write_text("extra")
    (root / _GONE).write_text("gone")
    root = root.resolve()
    with _helper_in(root):
        tracked = click.testing.CliRunner().invoke(
            cli.cli, ["track", _INPUT, _IMAGES, _EXTRA, _GONE]
        )
        assert tracked.exit_code == 0, tracked.output
        pipeline = _helper_pipeline(root)
        for name in pipeline.list_stages():
            pipeline.ensure_fingerprint(name)
        workspace = store_mod.WorkspaceStore(
            project_root=root, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
        )
        output = workspace.resolve_display_path(pipeline.get_stage("test/_helper_grow")["outs"][0])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("grown before")
    return root


@pytest.fixture(scope="module")
def built_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pathlib.Path, list[pathlib.Path]]:
    """The module's directory for ``built``, and the project made there once made."""
    return tmp_path_factory.mktemp("built"), list[pathlib.Path]()


@pytest.fixture
def built(built_store: tuple[pathlib.Path, list[pathlib.Path]]) -> pathlib.Path:
    """``_helper_project``'s project, made once for the module by the first test that asks for
    it. A test's own fixtures make it, not a module-scoped one: conftest records this module's
    rewritten source for each test (``_record_assertion_rewritten_test_source``), and before that
    record pivot cannot read the source of the stages defined here, so ``_helper_project`` would
    fingerprint them as unreadable and warm nothing for the modes."""
    root, made = built_store
    if not made:
        made.append(_helper_project(root / "project"))
    return made[0]


def _helper_copy(built: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    """A copy at ``root`` of the project ``built``, for a test to change."""
    shutil.copytree(built, root, symlinks=True, copy_function=shutil.copy)
    return root


class _Flags(NamedTuple):
    checkout_missing: bool = False
    allow_uncached_incremental: bool = True
    force: bool = False
    lowered_resource: bool = False


# Each flag on and off: the first allows the uncached incremental output, so a plain run reaches
# every step; each other turns one flag over
_FLAGS = {
    "base": _Flags(),
    "checkout_missing": _Flags(checkout_missing=True),
    "uncached_incremental_refused": _Flags(allow_uncached_incremental=False),
    "force": _Flags(force=True),
    "lowered_resource": _Flags(lowered_resource=True),
}


class _Mode(NamedTuple):
    stages: list[str] | None
    single_stage: bool
    on_error: OnError
    all_pipelines: bool


_MODES = {
    "plain": _Mode(None, False, OnError.FAIL, False),
    "targeted": _Mode([_READ], True, OnError.FAIL, False),
    "leave_out": _Mode(None, False, OnError.KEEP_GOING, True),
}


class _Blocked(Exception):  # noqa: N818 - a mode's end, not an error it gives
    """An open that would wait on a FIFO with no writer."""


# The steps at which the run reads only to decide its writes, and the prediction reads only to
# check them, by module and function: their reads are compared by the outcome of each fault. The
# restore of each tracked path the plan brings back is one too (``_Recorder.restore``).
_REGIONS = (
    (state_dir_mod, "ensure_state_dir"),
    (config, "get_cache_dir"),
    (state_mod, "open_state_database"),
    (naming, "register_use"),
    (naming, "check_use"),
    (naming, "register_refuses_links"),
    (track, "_memo_root"),
    (track, "_open_memo"),
    (track, "_write_memo"),
    (state_mod, "save_file_hashes"),
)

# Each read of a view (``state_dir.View``): the disk reads behind one at an entry the run's
# restores write or remove leave the order compared, and the answer of each but
# ``_UNANSWERED``'s is compared in their place (``_Recorder.compared``). A listing through a view
# (``restore_record.listed_names``) is one too, the view's ``scandir`` (``_helper_listing``).
_VIEW_READS = (
    "removed",
    "lexists",
    "lstat",
    "stat",
    "access",
    "writable",
    "skipped",
    "resolve",
    "resolve_problem",
    "restored",
    "restored_in",
    "standing",
)
# The view reads whose answer differs by design: the run's view records no restore and no
# removal (``restored``, ``restored_in``, ``removed``, ``skipped``), and an entry a prediction's
# view projects does not stand on the disk (``standing``)
_UNANSWERED = frozenset({"removed", "skipped", "restored", "restored_in", "standing"})

# What an I/O entry point takes as its path: a descriptor names no path
type _PathArgument = str | bytes | os.PathLike[str] | int | None

# The errors of a write that only the attempt tells
_WRITE_ONLY = frozenset({errno.ENOSPC, errno.EIO})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_WRITES = ("mkdir", "unlink", "remove", "rmdir", "chmod", "utime", "truncate", "mkfifo")
# The writes that remove the entry they name
_REMOVALS = frozenset({"unlink", "remove", "rmdir"})
_MOVES = ("rename", "replace")
# An answer gives an entry's modification time only as whether it is older than this. Each mode
# runs on a copy of its own, whose files take the time of the copy (``shutil.copy``), and the
# checks of the start that read the time of an entry the run's restores write or its start
# removes ask only this (the sweep of a cache prefix directory, a restore's stale temporaries).
# Three checks compare a time more finely, and none reads such an entry here:
# ``state._match_cached_hash`` (a file's exact time, with its size, device and inode) serves the
# tracked-file pass (``track.hash_tracked``), which runs before the restore and stats each path
# first, so the path the restore brings back, missing then, raises before any lookup;
# ``track._times_trusted`` (a 2-second settle) reads only the directories that the walk for
# ``.pvt`` files visits (``track._walk``), and that walk, too, runs before the restore, so it
# never meets the lock directory a restore makes, the one directory a restore here writes;
# ``naming._listed_caches`` (a 2-second settle) reads only the register's directory below the
# state directory, inside the registration (``naming.register_use``, ``naming.check_use``:
# ``_REGIONS``).
_AGE_DECIDED = cache._CACHE_SWEEP_INTERVAL

# The entries the disk's resolution of a path looks up, in order, each symlink followed
# (``_Recorder.walk``), relative to the copy's root
type _Walk = tuple[str, ...]
# A view read under way: its read, the entry it reads, relative to the copy's root, and the walk
# of that entry then
type _Viewed = tuple[str, str, _Walk]
_REAL: dict[str, Any] = {
    name: getattr(os, name)
    for name in (
        "open",
        "stat",
        "lstat",
        "access",
        "statvfs",
        "scandir",
        "listdir",
        "readlink",
        "link",
        "symlink",
        *_WRITES,
        *_MOVES,
    )
}
_REAL_OPEN = io.open
_REAL_LMDB_OPEN = lmdb.open


@dataclasses.dataclass
class _Recorder:
    """What one mode does on its copy at ``root``, each path relative to ``root``: its reads
    outside ``_REGIONS``, in order (``reads``), each with the entries the disk's resolution of its
    path looks up (``walks``) and the outermost view read (``_VIEW_READS``) it serves, with the
    entry that reads, if any (``contexts``); what each outermost view read and each read outside one
    returned, in order (``answers``); every path it reads (``read_paths``); its writes, those its
    restores make (``restored``), the entries it removes outside a region other than a restore
    (``removed``), the directory of each of those (``holding``) and the entries a region other
    than a restore writes or removes (``owned``); and every path under ``root`` it touches.
    ``read_only`` holds the directories mounted read-only (simulated),
    ``real_ids_refused`` the directories at and below which an access read with the real ids is
    refused (simulated), and ``write_faults`` the error number a write meets at each path, by
    absolute path. Its methods stand in for the I/O entry points (``_recording``)."""

    root: str
    entries: dict[str, str] = dataclasses.field(default_factory=dict[str, str])
    read_only: tuple[str, ...] = ()
    real_ids_refused: tuple[str, ...] = ()
    write_faults: dict[str, int] = dataclasses.field(default_factory=dict[str, int])
    reads: list[tuple[str, str]] = dataclasses.field(default_factory=list[tuple[str, str]])
    walks: list[_Walk] = dataclasses.field(default_factory=list[_Walk])
    contexts: list[_Viewed | None] = dataclasses.field(default_factory=list[_Viewed | None])
    answers: list[tuple[str, str, _Walk, object]] = dataclasses.field(
        default_factory=list[tuple[str, str, _Walk, object]]
    )
    viewing: list[_Viewed | None] = dataclasses.field(default_factory=list[_Viewed | None])
    restoring: int = 0
    restored: set[str] = dataclasses.field(default_factory=set[str])
    removed: set[str] = dataclasses.field(default_factory=set[str])
    holding: set[str] = dataclasses.field(default_factory=set[str])
    # The entries the run's registration in the cache and its other write regions make or delete:
    # the run's own, which a prediction checks (``_REGIONS``) and never makes or models, so a read
    # of one after the region is compared by neither order nor answer
    owned: set[str] = dataclasses.field(default_factory=set[str])
    # Held while the recorder reads the disk or a view for itself (``walk``, ``held``): its reads
    # go to the real calls, reported nowhere, so no subclass's ``read`` sees them either
    quiet: int = 0
    # The paths ``os.lstat`` is given while ``walk`` resolves a path
    walking: list[str] | None = None
    read_paths: set[str] = dataclasses.field(default_factory=set[str])
    writes: list[tuple[str, str]] = dataclasses.field(default_factory=list[tuple[str, str]])
    touched: set[str] = dataclasses.field(default_factory=set[str])
    faulted: list[tuple[str, str]] = dataclasses.field(default_factory=list[tuple[str, str]])
    suspended: int = 0
    write_errors: list[OSError] = dataclasses.field(default_factory=list[OSError])
    # Set where the error a start raises was caused by one a real write met that only the
    # attempt tells (``_WRITE_ONLY``: a full disk, an I/O error; a change between the check and
    # the write is made at the restore, ``test_a_fault_only_the_write_tells_is_the_runs_own``).
    # Every fault a read shows, a read-only mount and a directory this user cannot write
    # included, is compared.
    raised_by_write: bool = False

    def attempt(self, call: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """``call``, a real write, keeping the error it meets: a failure that error causes is
        one only the write tells (``_helper_start``)."""
        try:
            return call(*args, **kwargs)
        except OSError as error:
            self.write_errors.append(error)
            raise

    def where(self, path: _PathArgument, dir_fd: int | None = None) -> str | None:
        """``path`` as an absolute path, or None for a descriptor or a path outside ``root``."""
        if path is None or isinstance(path, int):
            return None
        text = os.fsdecode(os.fspath(path))
        if dir_fd is not None and not os.path.isabs(text):
            text = os.path.join(_REAL["readlink"](f"/proc/self/fd/{dir_fd}"), text)
        absolute = os.path.normpath(os.path.join(os.getcwd(), text))
        if absolute != self.root and not absolute.startswith(self.root + os.sep):
            return None
        return absolute

    def relative(self, absolute: str) -> str:
        """``absolute`` relative to ``root``, this copy's register entries named as in every
        copy (``_helper_entries``)."""
        return _helper_unkeyed(os.path.relpath(absolute, self.root), self.entries)

    def walk(self, absolute: str) -> _Walk:
        """Each entry the disk's resolution of ``absolute`` looks up now, in order, each symlink
        followed (``os.path.realpath``), relative to ``root``, those outside it left out; through
        the real ``os.lstat`` (``quiet``), which keeps each path it is given (``walking``)."""
        self.quiet += 1
        self.walking = []
        try:
            os.path.realpath(absolute)
            looked = self.walking
        finally:
            self.quiet -= 1
            self.walking = None
        inside = (self.where(path) for path in looked)
        return tuple(self.relative(entry) for entry in inside if entry is not None)

    def named(self, text: str | bytes) -> str:
        """``text``, what a symlink holds, relative to ``root`` where it is an absolute path at
        or below it: the link each copy makes to its own entry holds the same relative path."""
        decoded = os.fsdecode(text)
        inside = self.where(decoded) if os.path.isabs(decoded) else None
        return decoded if inside is None else self.relative(inside)

    def held(self, absolute: str, view: state_dir_mod.View | None) -> object:
        """What the symlink at ``absolute`` holds (``named``): the link a restore that ``view``
        records writes there (``_helper_restored_link``), else the disk's, or the number of the
        error its read meets; read through the real calls (``quiet``)."""
        self.quiet += 1
        try:
            target = None if view is None else _helper_restored_link(view, pathlib.Path(absolute))
            text = os.fspath(target) if target is not None else _REAL["readlink"](absolute)
        except OSError as error:
            return ("raised", error.errno)
        finally:
            self.quiet -= 1
        return self.named(text)

    def mounted_read_only(self, absolute: str) -> bool:
        return _helper_below(absolute, self.read_only)

    def read(self, op: str, path: _PathArgument, dir_fd: int | None = None) -> str | None:
        absolute = self.where(path, dir_fd)
        if absolute is None:
            return absolute
        relative = self.relative(absolute)
        self.touched.add(relative)
        self.read_paths.add(relative)
        if not self.suspended:
            self.reads.append((op, relative))
            self.walks.append(self.walk(absolute))
            self.contexts.append(self.viewing[0] if self.viewing else None)
        return absolute

    def answered(
        self, op: str, absolute: str | None, found: object, view: state_dir_mod.View | None = None
    ) -> None:
        """Keep what a read at ``absolute`` outside every view read and region returned
        (``_helper_answer``), through ``view`` where it is a view read."""
        if absolute is None or self.suspended or self.viewing or self.quiet:
            return
        self.answers.append(
            (
                op,
                self.relative(absolute),
                self.walk(absolute),
                _helper_answer(found, self, absolute, view),
            )
        )

    def answering(
        self,
        op: str,
        absolute: str | None,
        call: Callable[[], Any],
        summary: Callable[[Any], object] | None = None,
    ) -> Any:
        """``call``, the real read ``op`` at ``absolute``: what it returns (``summary`` of it,
        where given) or the error it raises joins ``answers`` (``answered``)."""
        try:
            found = call()
        except OSError as error:
            self.answered(op, absolute, ("raised", error.errno))
            raise
        self.answered(op, absolute, found if summary is None else summary(found))
        return found

    def write(self, op: str, path: _PathArgument, dir_fd: int | None = None) -> str | None:
        """Raise what a write at ``path`` meets: its ``write_faults`` error, or ``EROFS`` at or
        below a read-only mount (``EEXIST`` for a directory that is there, which the kernel
        answers first). Returns its absolute path for ``wrote``."""
        absolute = self.where(path, dir_fd)
        if absolute is None:
            return None
        relative = self.relative(absolute)
        self.touched.add(relative)
        if absolute in self.write_faults:
            self.faulted.append((op, relative))
            number = self.write_faults[absolute]
            raise OSError(number, os.strerror(number), absolute)
        if self.mounted_read_only(absolute):
            if op == "mkdir" and os.path.lexists(absolute):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), absolute)
            raise OSError(errno.EROFS, os.strerror(errno.EROFS), absolute)
        return absolute

    def wrote(self, op: str, absolute: str | None) -> None:
        """Record a write at ``absolute`` once it is done, among ``restored`` where a restore
        makes it and ``owned`` where another region does."""
        if absolute is not None:
            relative = self.relative(absolute)
            self.writes.append((op, relative))
            if self.restoring:
                self.restored.add(relative)
                self.holding.add(self.relative(os.path.dirname(absolute)))
            elif self.suspended:
                self.owned.add(relative)

    def removed_entry(self, absolute: str | None) -> None:
        """Record the removal of the entry at ``absolute`` once it is done: in ``owned`` where a
        region other than a restore makes it, else in ``removed``."""
        if absolute is None:
            return
        relative = self.relative(absolute)
        if self.suspended and not self.restoring:
            self.owned.add(relative)
        else:
            self.removed.add(relative)
            self.holding.add(self.relative(os.path.dirname(absolute)))

    def blocks(self, absolute: str | None, flags: int) -> None:
        """Raise ``_Blocked`` where opening ``absolute`` with ``flags`` would wait for a writer:
        a FIFO, symlinks followed, opened to read without ``O_NONBLOCK``."""
        if absolute is None or flags & os.O_NONBLOCK:
            return
        try:
            mode = _REAL["stat"](absolute).st_mode
        except OSError:
            return
        if stat.S_ISFIFO(mode):
            raise _Blocked(absolute)

    def os_open(
        self, path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if not flags & _WRITE_FLAGS:
            absolute = self.read("open", path, dir_fd)
            self.blocks(absolute, flags)
            return self.answering(
                "open",
                absolute,
                functools.partial(_REAL["open"], path, flags, mode, dir_fd=dir_fd),
                _helper_opened,
            )
        absolute = self.write("open", path, dir_fd)
        descriptor = self.attempt(_REAL["open"], path, flags, mode, dir_fd=dir_fd)
        self.wrote("open", absolute)
        return descriptor

    def file_open(self, file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if not any(letter in mode for letter in "wax+"):
            absolute = self.read("open", file)
            self.blocks(absolute, os.O_RDONLY)
            return self.answering(
                "open",
                absolute,
                functools.partial(_REAL_OPEN, file, mode, *args, **kwargs),
                _helper_opened,
            )
        absolute = self.write("open", file)
        opened = self.attempt(_REAL_OPEN, file, mode, *args, **kwargs)
        self.wrote("open", absolute)
        return opened

    def os_stat(self, path: Any, *, dir_fd: int | None = None, follow_symlinks: bool = True) -> Any:
        if self.quiet:
            return _REAL["stat"](path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        op = "stat" if follow_symlinks else "lstat"
        return self.answering(
            op,
            self.read(op, path, dir_fd),
            functools.partial(_REAL["stat"], path, dir_fd=dir_fd, follow_symlinks=follow_symlinks),
        )

    def os_lstat(self, path: Any, *, dir_fd: int | None = None) -> Any:
        if self.quiet:
            if self.walking is not None:
                self.walking.append(os.fsdecode(path))
            return _REAL["lstat"](path, dir_fd=dir_fd)
        return self.answering(
            "lstat",
            self.read("lstat", path, dir_fd),
            functools.partial(_REAL["lstat"], path, dir_fd=dir_fd),
        )

    def os_readlink(self, path: Any, *, dir_fd: int | None = None) -> Any:
        if self.quiet:
            return _REAL["readlink"](path, dir_fd=dir_fd)
        return self.answering(
            "readlink",
            self.read("readlink", path, dir_fd),
            functools.partial(_REAL["readlink"], path, dir_fd=dir_fd),
            self.named,
        )

    def os_access(self, path: Any, mode: int, **kwargs: Any) -> bool:
        if self.quiet:
            return _REAL["access"](path, mode, **kwargs)
        absolute = self.read("access", path, kwargs.get("dir_fd"))
        if absolute is not None and (
            (mode & os.W_OK and self.mounted_read_only(absolute))
            or (
                not kwargs.get("effective_ids", False)
                and _helper_below(absolute, self.real_ids_refused)
            )
        ):
            self.answered("access", absolute, False)
            return False
        return self.answering(
            "access", absolute, functools.partial(_REAL["access"], path, mode, **kwargs)
        )

    def os_statvfs(self, path: Any) -> os.statvfs_result:
        absolute = self.read("statvfs", path)
        try:
            found = _REAL["statvfs"](path)
        except OSError as error:
            self.answered("statvfs", absolute, ("raised", error.errno))
            raise
        if absolute is not None and self.mounted_read_only(absolute):
            found = os.statvfs_result((*found[:8], found.f_flag | os.ST_RDONLY, *found[9:]))
        self.answered("statvfs", absolute, ("read-only", bool(found.f_flag & os.ST_RDONLY)))
        return found

    def os_scandir(self, path: Any = ".") -> Any:
        absolute = self.read("scandir", path)
        scan = self.answering(
            "scandir",
            absolute,
            functools.partial(_REAL["scandir"], path),
            functools.partial(_helper_listed, path),
        )
        if absolute is None:
            return scan
        with scan:
            entries: list[os.DirEntry[Any]] = sorted(scan, key=operator.attrgetter("name"))
        return _Scan(iter(entries), absolute, self)

    def os_listdir(self, path: Any = ".") -> list[Any]:
        return sorted(
            self.answering(
                "scandir", self.read("scandir", path), functools.partial(_REAL["listdir"], path)
            )
        )

    def entry_read(self, op: str, absolute: str, call: Callable[[], Any]) -> Any:
        """``call``, the read ``op`` of the entry at ``absolute`` that a scan yielded
        (``_ScannedEntry``), recorded as each read is (``answering``)."""
        return self.answering(op, self.read(op, absolute), call)

    def os_write(self, name: str, path: Any, *args: Any, **kwargs: Any) -> Any:
        absolute = self.write(name, path, kwargs.get("dir_fd"))
        done = self.attempt(_REAL[name], path, *args, **kwargs)
        self.wrote(name, absolute)
        if name in _REMOVALS:
            self.removed_entry(absolute)
        return done

    def os_move(self, name: str, source: Any, destination: Any, **kwargs: Any) -> Any:
        moved = self.write(name, source, kwargs.get("src_dir_fd"))
        absolute = self.write(name, destination, kwargs.get("dst_dir_fd"))
        done = self.attempt(_REAL[name], source, destination, **kwargs)
        self.wrote(name, moved)
        self.removed_entry(moved)
        self.wrote(name, absolute)
        return done

    def os_link(self, source: Any, destination: Any, **kwargs: Any) -> Any:
        self.read("lstat", source, kwargs.get("src_dir_fd"))
        absolute = self.write("link", destination, kwargs.get("dst_dir_fd"))
        done = self.attempt(_REAL["link"], source, destination, **kwargs)
        self.wrote("link", absolute)
        return done

    def os_symlink(self, target: Any, path: Any, *args: Any, **kwargs: Any) -> Any:
        absolute = self.write("symlink", path, kwargs.get("dir_fd"))
        done = self.attempt(_REAL["symlink"], target, path, *args, **kwargs)
        self.wrote("symlink", absolute)
        return done

    def lmdb_open(self, path: str, *args: Any, **kwargs: Any) -> Any:
        absolute = self.read("lmdb", path)
        if absolute is not None and self.mounted_read_only(absolute):
            self.answered("lmdb", absolute, ("raised", errno.EROFS))
            raise lmdb.Error(f"{path}: {os.strerror(errno.EROFS)}")
        for name in ("data.mdb", "lock.mdb"):
            # LMDB opens its files in C, past ``os.open``, and waits on a FIFO there
            self.blocks(os.path.join(path, name), os.O_RDONLY)
        opened = _REAL_LMDB_OPEN(path, *args, **kwargs)
        self.answered("lmdb", absolute, "opened")
        return opened

    def region(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        self.suspended += 1
        try:
            return function(*args, **kwargs)
        finally:
            self.suspended -= 1

    def restore(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """``function``, a restore: a ``region`` whose writes join ``restored``."""
        self.restoring += 1
        try:
            return self.region(function, *args, **kwargs)
        finally:
            self.restoring -= 1

    def view_read(
        self,
        op: str,
        method: Callable[..., Any],
        view: state_dir_mod.View,
        path: pathlib.Path,
        *args: Any,
    ) -> Any:
        """``method``, the view read ``op`` of ``view`` at ``path``; where no view read is under
        way and no region holds the reads, what it returns or raises joins ``answers``
        (``answered``) unless ``op`` is ``_UNANSWERED``."""
        absolute = self.where(path)
        viewed = None if absolute is None else (op, self.relative(absolute), self.walk(absolute))
        answers = not self.viewing and op not in _UNANSWERED
        self.viewing.append(viewed)
        try:
            found = method(view, path, *args)
        except OSError as error:
            if answers:
                self.answered(op, absolute, ("raised", error.errno), view)
            raise
        finally:
            self.viewing.pop()
        if answers:
            self.answered(op, absolute, found, view)
        return found

    def compared(
        self, touched: frozenset[str], holders: frozenset[str], owned: frozenset[str]
    ) -> tuple[list[tuple[str, str]], dict[str, list[tuple[str, object]]]]:
        """The reads compared by their order, and, by entry, the answers compared in their place
        (``_helper_compared``): of each entry of ``touched`` (one the run's restores write or its
        start removes) and each below one, read directly or through a link on the way, and of each
        listing of a directory of ``holders``, which holds one, in order. Their disk reads, those of
        the view reads that give them, and each read of an entry of ``owned``
        (``_Recorder.owned``) leave the order."""
        order = [
            read
            for read, walk, context in zip(self.reads, self.walks, self.contexts, strict=True)
            if not _helper_compared(*read, walk, touched, holders)
            and not _helper_passes(read[1], walk, owned)
            and not (context is not None and _helper_compared(*context, touched, holders))
        ]
        answers = dict[str, list[tuple[str, object]]]()
        for op, relative, walk, answer in self.answers:
            if _helper_compared(op, relative, walk, touched, holders):
                answers.setdefault(relative, []).append((op, answer))
        return order, answers


@dataclasses.dataclass(frozen=True, slots=True)
class _ScannedEntry:
    """The entry at ``absolute`` that a scan yields (``entry``, an ``os.DirEntry``, whose
    methods run in C and cannot be patched), its type and status reads reported to ``recorder``
    (``_Recorder.entry_read``)."""

    entry: os.DirEntry[Any]
    absolute: str
    recorder: _Recorder

    @property
    def name(self) -> Any:
        return self.entry.name

    @property
    def path(self) -> Any:
        return self.entry.path

    def __fspath__(self) -> Any:
        return self.entry.__fspath__()

    def inode(self) -> int:
        return self.entry.inode()

    def is_junction(self) -> bool:
        return self.entry.is_junction()

    def is_symlink(self) -> bool:
        return self.recorder.entry_read("is_symlink", self.absolute, self.entry.is_symlink)

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self.recorder.entry_read(
            "is_dir" if follow_symlinks else "is_dir nofollow",
            self.absolute,
            functools.partial(self.entry.is_dir, follow_symlinks=follow_symlinks),
        )

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self.recorder.entry_read(
            "is_file" if follow_symlinks else "is_file nofollow",
            self.absolute,
            functools.partial(self.entry.is_file, follow_symlinks=follow_symlinks),
        )

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        return self.recorder.entry_read(
            "stat" if follow_symlinks else "lstat",
            self.absolute,
            functools.partial(self.entry.stat, follow_symlinks=follow_symlinks),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class _Scan:
    """A scan (``os.scandir``) of the directory at ``absolute``, which read every entry when it
    opened and yields each by name (``entries``) as a ``_ScannedEntry`` reporting to
    ``recorder``: a filesystem lists a directory in an order of its own, which the two copies of
    one need not share."""

    entries: Iterator[os.DirEntry[Any]]
    absolute: str
    recorder: _Recorder

    def __iter__(self) -> _Scan:
        return self

    def __next__(self) -> _ScannedEntry:
        entry = next(self.entries)
        absolute = os.path.join(self.absolute, os.fsdecode(entry.name))
        return _ScannedEntry(entry, absolute, self.recorder)

    def __enter__(self) -> _Scan:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Nothing: the scan closed once it read its entries."""


def _helper_compared(
    op: str, relative: str, walk: _Walk, touched: frozenset[str], holders: frozenset[str]
) -> bool:
    """Whether the read ``op`` of ``relative``, whose resolution looks up the entries of
    ``walk``, is compared by its answer: it reads an entry of ``touched`` (``_helper_passes``),
    or lists a directory of ``holders``, which holds one, by its name or the one it resolves to
    (the last of ``walk``)."""
    landed = walk[-1] if walk else relative
    return _helper_passes(relative, walk, touched) or (
        op == "scandir" and (relative in holders or landed in holders)
    )


def _helper_passes(relative: str, walk: _Walk, entries: frozenset[str]) -> bool:
    """Whether a read of ``relative``, whose resolution looks up the entries of ``walk``, reads an
    entry of ``entries`` or one below it, by its name or through a symlink on the way."""
    return any(_helper_touches(entry, entries) for entry in (relative, *walk))


def _helper_touches(relative: str, touched: frozenset[str]) -> bool:
    """Whether ``relative`` is an entry of ``touched`` or lies below one."""
    return any(relative == entry or relative.startswith(entry + os.sep) for entry in touched)


def _helper_answer(
    found: object, recorder: _Recorder, absolute: str, view: state_dir_mod.View | None
) -> object:
    """What the read at ``absolute`` that returned ``found`` says: an entry's type, permission
    bits, the size of a regular file or what a symlink holds (``_Recorder.held``, through
    ``view`` for a view read) and whether it is older than ``_AGE_DECIDED``; a path, relative to
    the copy's root where it lies there; an error's number; a listing's names, sorted; else the
    value itself (a bool, a summary the read gave, or None)."""
    if isinstance(found, os.stat_result):
        if stat.S_ISLNK(found.st_mode):
            content = recorder.held(absolute, view)
        else:
            content = found.st_size if stat.S_ISREG(found.st_mode) else None
        return (
            stat.S_IFMT(found.st_mode),
            stat.S_IMODE(found.st_mode),
            content,
            time.time() - found.st_mtime >= _AGE_DECIDED,
        )
    if isinstance(found, pathlib.Path):
        inside = recorder.where(found)
        return str(found) if inside is None else recorder.relative(inside)
    if isinstance(found, OSError):
        return ("problem", found.errno)
    if isinstance(found, list):
        names = (os.fsdecode(name) for name in cast("list[str | bytes]", found))
        return sorted(_helper_unkeyed(name, recorder.entries) for name in names)
    return found


def _helper_restored_link(view: state_dir_mod.View, path: pathlib.Path) -> pathlib.Path | None:
    """The real path that the symlink a restore ``view`` records writes at ``path`` names
    (``restore_record.Checkout``), or None where it records no symlink there: the checkout of the
    entry at ``path`` itself, read from the restore of its directory or the restore of ``path``,
    neither of which resolves ``path``'s own link."""
    above = view.restored(path.parent)
    if above is not None:
        relpath = f"{above.relpath}/{path.name}" if above.relpath else path.name
        checkout = above.entry.checkout(relpath)
    else:
        checkout = next(
            (
                entry.checkout("")
                for relpath, entry in view.restored_in(path.parent)
                if relpath == path.name
            ),
            None,
        )
    if checkout is None or checkout.mode is not config.CheckoutMode.SYMLINK:
        return None
    return checkout.target


def _helper_opened(found: object) -> str:
    """What an open that succeeded says, whatever it opened."""
    del found
    return "opened"


def _helper_listed(path: Any, found: object) -> object:
    """The names the directory ``path`` holds, once a scan of it (``found``) opened."""
    del found
    try:
        return _REAL["listdir"](path)
    except OSError as error:
        return ("raised", error.errno)


def _helper_view_read(
    view: state_dir_mod.View,
    recorder: _Recorder,
    op: str,
    method: Callable[..., Any],
    path: pathlib.Path,
    *args: Any,
) -> Any:
    """A view read ``op`` of ``view``, reported to ``recorder`` (``_Recorder.view_read``)."""
    return recorder.view_read(op, method, view, path, *args)


def _helper_listing(
    recorder: _Recorder,
    listed: Callable[[pathlib.Path, state_dir_mod.View], list[str]],
    directory: pathlib.Path,
    view: state_dir_mod.View,
) -> list[str]:
    """``restore_record.listed_names`` (``listed``) of ``directory`` through ``view``, a view read
    reported to ``recorder`` as the view's ``scandir`` of it: the names an ``os.scandir`` of it
    gives once the run's earlier writes ran."""

    def listing(through: state_dir_mod.View, path: pathlib.Path) -> list[str]:
        return listed(path, through)

    return recorder.view_read("scandir", listing, view, directory)


def _helper_below(absolute: str, directories: tuple[str, ...]) -> bool:
    """Whether ``absolute`` is one of ``directories`` or lies below one."""
    return any(
        absolute == directory or absolute.startswith(directory + os.sep)
        for directory in directories
    )


@contextlib.contextmanager
def _recording(recorder: _Recorder) -> Generator[None]:
    """Patch the I/O entry points, ``_REGIONS``, a prediction's walk through its record of
    restores (``workspace.restored_resolution``), the restore of a tracked path and each view
    read (``_VIEW_READS``, of the disk and of a prediction's view, and a listing through a view,
    ``_helper_listing``) to report to ``recorder``."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "open", recorder.os_open)
        patch.setattr(io, "open", recorder.file_open)
        patch.setattr(builtins, "open", recorder.file_open)
        patch.setattr(os, "stat", recorder.os_stat)
        patch.setattr(os, "lstat", recorder.os_lstat)
        patch.setattr(os, "readlink", recorder.os_readlink)
        patch.setattr(os, "access", recorder.os_access)
        patch.setattr(os, "statvfs", recorder.os_statvfs)
        patch.setattr(os, "scandir", recorder.os_scandir)
        patch.setattr(os, "listdir", recorder.os_listdir)
        for name in _WRITES:
            patch.setattr(os, name, functools.partial(recorder.os_write, name))
        for name in _MOVES:
            patch.setattr(os, name, functools.partial(recorder.os_move, name))
        patch.setattr(os, "link", recorder.os_link)
        patch.setattr(os, "symlink", recorder.os_symlink)
        patch.setattr(lmdb, "open", recorder.lmdb_open)
        for module, name in _REGIONS:
            patch.setattr(module, name, functools.partial(recorder.region, getattr(module, name)))
        patch.setattr(
            workspace,
            "restored_resolution",
            functools.partial(recorder.region, workspace.restored_resolution),
        )
        patch.setattr(
            restore_record,
            "listed_names",
            functools.partial(_helper_listing, recorder, restore_record.listed_names),
        )
        patch.setattr(
            tracked_restore,
            "restore_tracked",
            functools.partial(recorder.restore, tracked_restore.restore_tracked),
        )
        for view in (workspace.Disk, workspace.Foreseen):
            for name in _VIEW_READS:
                patch.setattr(
                    view,
                    name,
                    functools.partialmethod(_helper_view_read, recorder, name, getattr(view, name)),
                )
        yield


class _Outcome(NamedTuple):
    """How a start ended: ``kind`` "started", "raised" or "blocks"; for "raised", the error's
    class and whole message; for "started", the plan's execution order, the tracked files it
    keeps going with as missing, the stages and targets it leaves out, and its targets. Paths
    are relative to the copy's root."""

    kind: str
    detail: tuple[object, ...]


def _helper_start(  # noqa: PLR0913 - the case: copy, mode, flags, recorder, writes, pipeline
    root: pathlib.Path,
    mode: _Mode,
    flags: _Flags,
    recorder: _Recorder,
    *,
    writes: bool,
    pipeline: Callable[[pathlib.Path], compose.Pipeline] = _helper_pipeline,
) -> _Outcome:
    """``start.plan`` of the project at ``root`` in ``mode`` with ``flags``, ``pipeline`` loaded
    in the same project first, as each command loads it. Where an error that a real write met
    (``_Recorder.attempt``) causes the error it raises, ``recorder.raised_by_write`` is set."""
    text = str(root)
    try:
        with _helper_in(root):
            started = start.plan(
                pipeline(root),
                mode.stages,
                single_stage=mode.single_stage,
                force=flags.force,
                on_error=mode.on_error,
                all_pipelines=mode.all_pipelines,
                allow_uncached_incremental=flags.allow_uncached_incremental,
                checkout_missing=flags.checkout_missing,
                resource_capacity={"gpu": 0} if flags.lowered_resource else {},
                cpu_capacity=2,
                cache_dir=root / _CACHE,
                writes=writes,
            )
    except _Blocked as blocked:
        return _Outcome("blocks", (recorder.relative(str(blocked)),))
    except Exception as error:  # noqa: BLE001 - each mode's error is compared whole
        cause: BaseException | None = error
        while cause is not None and not recorder.raised_by_write:
            recorder.raised_by_write = any(
                cause is met and met.errno in _WRITE_ONLY for met in recorder.write_errors
            )
            cause = cause.__cause__ or cause.__context__
        message = _helper_unkeyed(str(error).replace(text, "<root>"), recorder.entries)
        return _Outcome("raised", (type(error).__name__, message))
    return _Outcome(
        "started",
        (
            started.execution_order,
            [os.path.relpath(path, text) for path in started.found.missing.paths],
            sorted(started.left_out),
            sorted(started.left_out_targets),
            started.targets,
        ),
    )


class _Ran(NamedTuple):
    outcome: _Outcome
    recorder: _Recorder


def _helper_run(  # noqa: PLR0913 - the case: project, copy, mode, flags, writes and faults
    project: pathlib.Path,
    where: pathlib.Path,
    mode: _Mode,
    flags: _Flags,
    *,
    writes: bool,
    fault: Callable[[pathlib.Path], tuple[str, ...]] | None = None,
    write_faults: dict[str, int] | None = None,
    real_ids_refused: tuple[str, ...] = (),
    pipeline: Callable[[pathlib.Path], compose.Pipeline] = _helper_pipeline,
) -> _Ran:
    """One mode's start of ``pipeline`` on a fresh copy of ``project`` at ``where``, with
    ``fault`` made there first (it returns the directories it mounts read-only), ``write_faults``
    (by path relative to the root) at its writes, and the access reads with the real ids refused
    at and below ``real_ids_refused`` (relative to the root). With ``--checkout-missing``,
    ``_GONE`` is missing, for the restore to bring back."""
    shutil.copytree(project, where, symlinks=True, copy_function=shutil.copy)
    entries = _helper_entries(where)
    # A restore's lock is named by a hash of the absolute path it restores, so each copy names
    # the lock of each tracked path differently
    for tracked in track.discover_pvt_files(where):
        relative = os.path.relpath(tracked, where)
        entries[cache._restore_target_token(pathlib.Path(tracked))] = f"<lock of {relative}>"
    if flags.checkout_missing:
        (where / _GONE).unlink()
    read_only = fault(where) if fault is not None else ()
    recorder = _Recorder(
        str(where),
        entries,
        read_only=tuple(str(where / path) for path in read_only),
        real_ids_refused=tuple(os.path.normpath(where / path) for path in real_ids_refused),
        write_faults={
            str(where / _helper_keyed(path, entries)): number
            for path, number in (write_faults or {}).items()
        },
    )
    with _recording(recorder):
        outcome = _helper_start(where, mode, flags, recorder, writes=writes, pipeline=pipeline)
    return _Ran(outcome, recorder)


def _helper_source(project: pathlib.Path) -> pathlib.Path:
    """The copy of ``project`` beside it, made the first time it is asked for, that each mode's
    copy is made from. A run's registration in the cache records its copy's root in each cache
    the project lists, ``project``'s own among them, which lies outside the copy; a later copy
    of ``project`` at the run's root would hold that record as its own entry, and the
    prediction's copy as another's."""
    source = project.with_name(f"{project.name}-source")
    if not source.exists():
        shutil.copytree(project, source, symlinks=True, copy_function=shutil.copy)
    return source


def _helper_entries(root: pathlib.Path) -> dict[str, str]:
    """The names of the copy at ``root``'s register entries, which its root keys, each by the
    name every copy's entry of its kind is given here: with the project id, and without."""
    view_key = naming.view_key_of(*naming.this_view())
    project_id = naming.read_project_id(root / ".pivot")
    return {
        naming.register_path(root / _CACHE, root, key, view_key).stem: name
        for key, name in ((project_id, "<entry>"), ("", "<entry without id>"))
    }


def _helper_unkeyed(text: str, entries: dict[str, str]) -> str:
    for key, name in entries.items():
        text = text.replace(key, name)
    return text


def _helper_keyed(relative: str, entries: dict[str, str]) -> str:
    for key, name in entries.items():
        relative = relative.replace(name, key)
    return relative


def _helper_discard(*roots: pathlib.Path) -> None:
    for root in roots:
        owner_access.restore_owner_access(root)
        shutil.rmtree(root)


# =============================================================================
# The faults a read shows
# =============================================================================


def _helper_gone_below_unwritable(path: pathlib.Path) -> tuple[str, ...]:
    shutil.rmtree(path)
    path.parent.chmod(0o555)
    return ()


def _helper_replaced(kind: str, path: pathlib.Path) -> tuple[str, ...]:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        path.unlink()
    helpers.occupy(path, kind)
    return ()


def _helper_mode(mode: int, path: pathlib.Path) -> tuple[str, ...]:
    path.chmod(mode)
    return ()


def _helper_other_bytes(path: pathlib.Path) -> tuple[str, ...]:
    """Other bytes of the same size at ``path``, its mode kept (a cache object is read-only)."""
    found = path.stat()
    path.chmod(found.st_mode | stat.S_IWUSR)
    path.write_bytes((b"\xa5\x00" * (found.st_size // 2 + 1))[: max(found.st_size, 1)])
    path.chmod(stat.S_IMODE(found.st_mode))
    return ()


def _helper_file_in_place(path: pathlib.Path) -> tuple[str, ...]:
    shutil.rmtree(path)
    path.write_text("a file")
    return ()


def _helper_read_only_mount(path: pathlib.Path) -> tuple[str, ...]:
    return (str(path),)


class _Fault(NamedTuple):
    """A fault a read shows, made at a path of a kind ``on`` names: "file", "directory", or
    "nothing" in a directory that is there."""

    on: frozenset[str]
    make: Callable[[pathlib.Path], tuple[str, ...]]


_FILE = frozenset({"file"})
_DIRECTORY = frozenset({"directory"})
_NOTHING = frozenset({"nothing"})
_FAULTS = {
    "permission": _Fault(_FILE | _DIRECTORY, functools.partial(_helper_mode, 0)),
    "directory_for_file": _Fault(
        _FILE | _NOTHING, functools.partial(_helper_replaced, "directory")
    ),
    "file_for_directory": _Fault(_DIRECTORY, _helper_file_in_place),
    "other_bytes": _Fault(_FILE, _helper_other_bytes),
    # Each path below the directory loses its parent
    "gone_below_unwritable": _Fault(_DIRECTORY, _helper_gone_below_unwritable),
    "fifo": _Fault(_FILE | _NOTHING, functools.partial(_helper_replaced, "fifo")),
    "socket": _Fault(_FILE, functools.partial(_helper_replaced, "socket")),
    "symlink_to_fifo": _Fault(_FILE, functools.partial(_helper_replaced, "symlink_to_fifo")),
    "symlink_loop": _Fault(
        _FILE | _DIRECTORY | _NOTHING, functools.partial(_helper_replaced, "symlink_loop")
    ),
    "unreadable_listing": _Fault(_DIRECTORY, functools.partial(_helper_mode, 0o300)),
    "read_only_mount": _Fault(_DIRECTORY, _helper_read_only_mount),
}


def _helper_kind(path: pathlib.Path) -> str:
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return "nothing" if path.parent.is_dir() else "unreachable"
    if stat.S_ISDIR(mode):
        return "directory"
    return "file" if stat.S_ISREG(mode) else "other"


def _helper_parting(run: list[tuple[str, str]], predicted: list[tuple[str, str]]) -> str:
    """Where two read orders part, with the reads around it, for a failure message."""
    index = next(
        (at for at, pair in enumerate(zip(run, predicted, strict=False)) if pair[0] != pair[1]),
        min(len(run), len(predicted)),
    )
    around = slice(max(index - 3, 0), index + 6)
    return (
        f"the reads part at {index} of {len(run)} (run) and {len(predicted)} (prediction): "
        + f"run {run[around]}, prediction {predicted[around]}"
    )


class _Compared(NamedTuple):
    """Each way the prediction departs from the run, with both modes' starts, and the answers of
    the run's reads compared by their answers (``_Recorder.compared``), by entry."""

    departures: list[str]
    run: _Ran
    predicted: _Ran
    answers: dict[str, list[tuple[str, object]]]


def _helper_compare(  # noqa: PLR0913 - the case: project, copies, mode, flags and its faults
    project: pathlib.Path,
    scratch: pathlib.Path,
    mode: _Mode,
    flags: _Flags,
    fault: Callable[[pathlib.Path], tuple[str, ...]] | None = None,
    *,
    real_ids_refused: tuple[str, ...] = (),
    pipeline: Callable[[pathlib.Path], compose.Pipeline] = _helper_pipeline,
) -> _Compared:
    """The run's start and the prediction's of ``pipeline`` on copies of ``project``
    (``_helper_source``) under ``fault`` and ``real_ids_refused`` (``_helper_run``): they must
    end alike and read alike (the entries the run's restores write or remove, and the listings of
    the directories that hold them, by the answer each read gives, ``_Recorder.compared``), and
    the prediction must write nothing."""
    source = _helper_source(project)
    run = _helper_run(
        source,
        scratch / "run",
        mode,
        flags,
        writes=True,
        fault=fault,
        real_ids_refused=real_ids_refused,
        pipeline=pipeline,
    )
    predicted = _helper_run(
        source,
        scratch / "predicted",
        mode,
        flags,
        writes=False,
        fault=fault,
        real_ids_refused=real_ids_refused,
        pipeline=pipeline,
    )
    _helper_discard(scratch / "run", scratch / "predicted")
    touched = frozenset(run.recorder.restored | run.recorder.removed)
    compared = (touched, frozenset(run.recorder.holding), frozenset(run.recorder.owned))
    run_order, run_answers = run.recorder.compared(*compared)
    predicted_order, predicted_answers = predicted.recorder.compared(*compared)
    departures = list[str]()
    if predicted.outcome != run.outcome:
        # A run whose error a real write met that only the attempt tells (a full disk, an I/O
        # error) fails as only that write tells
        if not run.recorder.raised_by_write:
            departures.append(f"run {run.outcome}, prediction {predicted.outcome}")
    elif predicted_order != run_order:
        departures.append(_helper_parting(run_order, predicted_order))
    elif predicted_answers != run_answers:
        differing = sorted(
            entry
            for entry in run_answers.keys() | predicted_answers.keys()
            if run_answers.get(entry) != predicted_answers.get(entry)
        )
        departures.extend(
            f"the reads of {entry} answer: run {run_answers.get(entry)}, prediction "
            + f"{predicted_answers.get(entry)}"
            for entry in differing
        )
    if predicted.recorder.writes:
        departures.append(f"the prediction wrote {predicted.recorder.writes}")
    return _Compared(departures, run, predicted, run_answers)


def _helper_cases(
    project: pathlib.Path, fault_free: _Compared, flags: _Flags
) -> list[tuple[str, str]]:
    """Each (fault, path relative to the root) to make, each path judged as the modes start
    from it: a read-only mount at each directory either mode touches, and each other fault of
    ``_FAULTS`` at each path the prediction reads or the run reads outside ``_REGIONS``. A path
    that only the run's writes, and its reads to decide them, touch (a file it stages) meets only
    what the write tells (``test_a_fault_only_the_write_tells_is_the_runs_own``)."""
    run, predicted = fault_free.run.recorder, fault_free.predicted.recorder
    read = predicted.read_paths | {relative for _, relative in run.reads}
    cases = set[tuple[str, str]]()
    for relative in (run.touched | predicted.touched) - {"."}:
        gone = flags.checkout_missing and relative == _GONE
        kind = "nothing" if gone else _helper_kind(project / relative)
        cases.update(
            (name, relative)
            for name, fault in _FAULTS.items()
            if kind in fault.on and (relative in read or name == "read_only_mount")
        )
    return sorted(cases)


def _helper_at(fault: _Fault, relative: str, root: pathlib.Path) -> tuple[str, ...]:
    return fault.make(root / _helper_keyed(relative, _helper_entries(root)))


# =============================================================================
# The cases
# =============================================================================

type _Case = tuple[str, str]
"""A mode of ``_MODES`` and a set of flags of ``_FLAGS``, by name."""

_FULL: list[_Case] = [(mode, flags) for mode in _MODES for flags in _FLAGS]

_FIXED: list[_Case] = [
    ("plain", "checkout_missing"),
    ("targeted", "base"),
    ("leave_out", "uncached_incremental_refused"),
    ("plain", "force"),
    ("targeted", "lowered_resource"),
]

# The sets of flags the faults only the write tells are made with
_WRITE_FLAG_SETS = ("base", "checkout_missing")

_WRITE_FIXED: list[_Case] = [
    ("plain", "checkout_missing"),
    ("targeted", "base"),
    ("leave_out", "checkout_missing"),
]

_WRITE_ONLY_BY_NAME = {errno.errorcode[number]: number for number in _WRITE_ONLY}


def _helper_covering(
    cases: Iterable[tuple[str, str]], kept: Iterable[tuple[str, str]] = ()
) -> list[tuple[str, str]]:
    """A covering set of ``cases``, each the name of a fault and the path it is made at:
    ``kept``, then each other path once, with the fault of its cases made least often so far
    (the first by name on a tie), then each fault none of those make, at its first path."""
    ordered = sorted(cases)
    chosen = set(kept)
    made = collections.Counter(name for name, _ in chosen)
    faults = collections.defaultdict[str, list[str]](list)
    for name, relative in ordered:
        faults[relative].append(name)
    for relative in sorted(faults.keys() - {relative for _, relative in chosen}):
        name = min(faults[relative], key=lambda fault: (made[fault], fault))
        made[name] += 1
        chosen.add((name, relative))
    for name, relative in ordered:
        if not made[name]:
            made[name] += 1
            chosen.add((name, relative))
    return sorted(chosen)


def _helper_to_make(
    cases: Iterable[tuple[str, str]], kept: Iterable[tuple[str, str]] = (), *, whole: bool
) -> list[tuple[str, str]]:
    """Each of ``cases`` where ``whole``, else their covering set with ``kept``
    (``_helper_covering``)."""
    if whole:
        return sorted(cases)
    return _helper_covering(cases, kept)


def _helper_write_cases(written: Iterable[str]) -> list[tuple[str, str]]:
    """Each fault only the write tells (``_WRITE_ONLY``, by name) at each path of ``written``."""
    return sorted((name, relative) for relative in set(written) for name in _WRITE_ONLY_BY_NAME)


def _helper_params(cases: Iterable[_Case]) -> list[ParameterSet]:
    """Each case of ``cases`` as the parameters ``mode``, ``flags`` and ``whole``: whether it is
    a case of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, which makes each fault at each path."""
    return [
        pytest.param(_MODES[mode], _FLAGS[flags], (mode, flags) in _SEEDED, id=f"{mode}-{flags}")
        for mode, flags in cases
    ]


_CASES = helpers.seeded_cases(_FULL, _FIXED)

_WRITE_CASES = [
    case for case in helpers.seeded_cases(_FULL, _WRITE_FIXED) if case[1] in _WRITE_FLAG_SETS
]

_SEEDED = helpers.seeded_cases(_FULL, [])


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize(("mode", "flags", "whole"), _helper_params(_CASES))
def test_a_prediction_starts_as_the_run_starts_under_each_read_fault(
    tmp_path: pathlib.Path, mode: _Mode, flags: _Flags, whole: bool
) -> None:
    """Under each fault a read shows, at each path either mode touches (``_helper_to_make``:
    unless the case is ``whole``, a covering set of them), ``start.plan`` with the run's writes
    and without them ends alike and reads alike, and without them writes nothing (the module
    docstring). With ``--checkout-missing`` the restored ``_GONE``, which test/_helper_gone
    reads, is compared by its reads' answers."""
    # A project of its own, not ``built``: these cases run measurably slower on copies of that one
    project = _helper_project(tmp_path / "project")
    fault_free = _helper_compare(project, tmp_path, mode, flags)
    assert fault_free.departures == []
    if flags.checkout_missing:
        assert _GONE in fault_free.answers, fault_free.answers
    cases = _helper_to_make(_helper_cases(project, fault_free, flags), whole=whole)
    departures = list[str]()
    for name, relative in cases:
        fault = functools.partial(_helper_at, _FAULTS[name], relative)
        compared = _helper_compare(project, tmp_path, mode, flags, fault)
        departures.extend(f"{name} at {relative}: {departure}" for departure in compared.departures)
    assert {name for name, _ in cases} == set(_FAULTS), "each fault was made"
    assert departures == [], "\n".join(departures)


# =============================================================================
# The faults only the attempted write tells
# =============================================================================


def _helper_object_gone(
    restore: Callable[..., tracked_restore.Outcome],
    cache_object: pathlib.Path,
    *args: Any,
    **kwargs: Any,
) -> tracked_restore.Outcome:
    """``restore`` once ``cache_object`` went, after the plan that found it."""
    cache_object.unlink(missing_ok=True)
    return restore(*args, **kwargs)


# A write of every start's registration in the cache: its failure ends the run's start,
# whichever paths the covering set takes
_PINNED_WRITE = ("ENOSPC", ".pivot/cache/naming.lock")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize(("mode", "flags", "whole"), _helper_params(_WRITE_CASES))
def test_a_fault_only_the_write_tells_is_the_runs_own(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: _Mode,
    flags: _Flags,
    whole: bool,
) -> None:
    """``ENOSPC`` and ``EIO`` at each path the run writes (``_helper_to_make``: unless the case
    is ``whole``, a covering set of them) and, with ``--checkout-missing``, the cache object of
    ``_GONE`` gone between the plan and the restore: each is the run's own failure, recorded in
    ``own``, and the prediction, which makes no write, ends as it ends without it. A lock file
    this user cannot open is read-visible, so ``permission`` in ``_FAULTS`` covers it.
    ``_PINNED_WRITE`` is made in every case: the run's start refuses with the cache's naming
    lock it cannot open."""
    # A project of its own, not ``built``: these cases run measurably slower on copies of that one
    project = _helper_project(tmp_path / "project")
    fault_free = _helper_compare(project, tmp_path, mode, flags)
    assert fault_free.departures == []
    own = dict[tuple[str, str], _Outcome]()
    written = (relative for _, relative in fault_free.run.recorder.writes)
    for name, relative in _helper_to_make(
        _helper_write_cases(written), [_PINNED_WRITE], whole=whole
    ):
        faults = {relative: _WRITE_ONLY_BY_NAME[name]}
        run = _helper_run(project, tmp_path / "run", mode, flags, writes=True, write_faults=faults)
        predicted = _helper_run(
            project, tmp_path / "predicted", mode, flags, writes=False, write_faults=faults
        )
        _helper_discard(tmp_path / "run", tmp_path / "predicted")
        assert predicted.outcome == fault_free.predicted.outcome, (relative, name)
        assert predicted.recorder.faulted == []
        if run.recorder.faulted:
            own[name, relative] = run.outcome
    if flags.checkout_missing:
        record = track.read_pvt_file(track.get_pvt_path(project / _GONE))
        assert record is not None
        monkeypatch.setattr(
            tracked_restore,
            "restore_tracked",
            functools.partial(
                _helper_object_gone,
                tracked_restore.restore_tracked,
                cache.get_cache_path(tmp_path / "run" / _CACHE / "files", record["hash"]),
            ),
        )
        changed = _helper_compare(project, tmp_path, mode, flags)
        own["gone after the plan", _GONE] = changed.run.outcome
        assert changed.predicted.outcome == fault_free.predicted.outcome
    pinned = own.get(_PINNED_WRITE)
    assert pinned is not None and pinned.kind == "raised", own
    error_class, message = pinned.detail
    assert error_class == "CacheError", pinned
    assert isinstance(message, str), pinned
    assert f"<root>/{_PINNED_WRITE[1]} ({os.strerror(errno.ENOSPC)})" in message, pinned


# =============================================================================
# The forms of the testing round, each alone
# =============================================================================


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
def test_a_damaged_state_database_stops_both_starts_alike(
    tmp_path: pathlib.Path, built: pathlib.Path
) -> None:
    """The state database's data file holds other bytes of its size, and ``params.yaml`` names a
    stage that does not exist, a refusal at the last step: the run's start, at its open of the
    database to write, and the prediction's, at its read of the database for the tracked files,
    stop with the same error."""
    project = _helper_copy(built, tmp_path / "project")
    (project / "params.yaml").write_text("test/nosuchstage:\n  value: 1\n")
    damaged = functools.partial(_helper_at, _FAULTS["other_bytes"], ".pivot/state.lmdb/data.mdb")

    compared = _helper_compare(project, tmp_path, _MODES["plain"], _FLAGS["base"], damaged)

    assert compared.departures == []
    assert compared.run.outcome.kind == "raised"
    assert compared.run.outcome.detail[0] not in ("ParamsError", "PipelineConfigError")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize(
    ("fault", "relative"),
    [
        pytest.param(
            _Fault(_FILE, functools.partial(_helper_mode, 0o444)),
            ".pivot/state.lmdb/data.mdb",
            id="data-file-not-writable",
        ),
        pytest.param(_FAULTS["gone_below_unwritable"], ".pivot/state.lmdb", id="cannot-be-made"),
    ],
)
def test_a_state_database_this_user_cannot_open_to_write_stops_both_starts_alike(
    tmp_path: pathlib.Path, built: pathlib.Path, fault: _Fault, relative: str
) -> None:
    """A state database whose data file is readable and not writable, which a read of the
    database does not mind, or none in a state directory this user cannot write in: the run's
    start refuses before it opens the database to write, which would make it, and the
    prediction's start, which reads the same, refuses with the same error."""
    compared = _helper_compare(
        built,
        tmp_path,
        _MODES["plain"],
        _FLAGS["base"],
        functools.partial(_helper_at, fault, relative),
    )

    assert compared.departures == []
    assert compared.run.outcome.kind == "raised", compared.run.outcome
    assert compared.run.outcome.detail[0] == "PermissionError", compared.run.outcome


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
def test_a_state_directory_below_an_unwritable_parent_stops_both_starts_alike(
    tmp_path: pathlib.Path, built: pathlib.Path
) -> None:
    """The configured state directory does not exist, below a directory this user cannot write
    in: the run's start, which would make it, and the prediction's, which reads that it cannot
    be made, refuse with the same error, the state-directory check's that every surface makes
    first (``exceptions.StateDirTargetError``), and neither makes anything there."""
    project = _helper_copy(built, tmp_path / "project")
    (project / "outer").mkdir()
    (project / ".pivot" / "config.yaml").write_text("core:\n  state_dir: outer/state\n")
    locked = functools.partial(
        _helper_at, _Fault(_DIRECTORY, functools.partial(_helper_mode, 0o555)), "outer"
    )

    compared = _helper_compare(project, tmp_path, _MODES["plain"], _FLAGS["base"], locked)

    assert compared.departures == []
    assert compared.run.outcome.kind == "raised", compared.run.outcome
    assert compared.run.outcome.detail[0] == "StateDirTargetError", compared.run.outcome


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
def test_a_read_only_register_below_a_writable_cache_root_refuses_links_in_both_starts(
    tmp_path: pathlib.Path, built: pathlib.Path
) -> None:
    """The register (``projects/``) on a read-only mount below a writable cache root, and no
    COPY among the checkout modes: the run's registration meets ``EROFS`` at the entry's nonce
    and refuses links, so its ``--checkout-missing`` restore of ``_GONE`` refuses to link; the
    prediction foresees that write and refuses alike."""
    project = _helper_copy(built, tmp_path / "project")
    (project / ".pivot" / "config.yaml").write_text(
        "cache:\n  checkout_mode: [hardlink, symlink]\n"
    )
    mounted = functools.partial(_helper_at, _FAULTS["read_only_mount"], ".pivot/cache/projects")

    compared = _helper_compare(
        project, tmp_path, _MODES["plain"], _FLAGS["checkout_missing"], mounted
    )

    assert compared.departures == []
    assert compared.run.outcome.kind == "raised", compared.run.outcome


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
def test_a_prediction_makes_no_state_directory(tmp_path: pathlib.Path, built: pathlib.Path) -> None:
    """A project whose configured state directory does not exist yet: the prediction's start
    makes nothing, and ends as the run's start, which makes the directory."""
    project = _helper_copy(built, tmp_path / "project")
    (project / ".pivot" / "config.yaml").write_text("core:\n  state_dir: elsewhere\n")

    predicted = _helper_run(
        project, tmp_path / "predicted", _MODES["plain"], _FLAGS["base"], writes=False
    )
    run = _helper_run(project, tmp_path / "run", _MODES["plain"], _FLAGS["base"], writes=True)

    assert not (tmp_path / "predicted" / "elsewhere").exists()
    assert predicted.recorder.writes == []
    assert (tmp_path / "run" / "elsewhere").is_dir(), "the run makes the state directory"
    assert predicted.outcome == run.outcome


def _helper_restored_before(root: pathlib.Path) -> tuple[str, ...]:
    """The lock file an earlier restore of ``_GONE`` left in the copy at ``root``
    (``cache.restore_lock``), which a restore of it opens again."""
    with cache.restore_lock(root / _GONE, root / ".pivot"):
        pass
    return ()


@pytest.mark.parametrize(
    "flags", [_FLAGS["base"], _FLAGS["checkout_missing"]], ids=["base", "checkout_missing"]
)
@pytest.mark.parametrize("mode", list(_MODES.values()), ids=list(_MODES))
def test_both_starts_read_access_as_the_effective_ids_their_opens_use(
    tmp_path: pathlib.Path, built: pathlib.Path, mode: _Mode, flags: _Flags
) -> None:
    """A process whose real ids may open nothing in the project and whose effective ids, which
    its opens and writes use, hold this user's rights there: ``os.access`` without
    ``effective_ids`` refuses every path in it. With the lock file an earlier restore of
    ``_GONE`` left in place, the run's start and the prediction's read alike and end as both end
    without that refusal, since each access read asks with the effective ids."""
    fault_free = _helper_compare(built, tmp_path, mode, flags, _helper_restored_before)
    compared = _helper_compare(
        built, tmp_path, mode, flags, _helper_restored_before, real_ids_refused=(".",)
    )

    assert fault_free.departures == []
    assert compared.departures == []
    assert (compared.run.outcome, compared.predicted.outcome) == (
        fault_free.run.outcome,
        fault_free.predicted.outcome,
    )


# A symlink to ``_GONE`` by its name, which sorts after it, so ``--checkout-missing`` restores
# ``_GONE`` first
_LINK = "data/raw/link.txt"


@compose.stage
def _helper_linked(raw: str) -> str:
    return raw


def _helper_link_pipeline(root: pathlib.Path) -> compose.Pipeline:
    """A pipeline of one stage, test/_helper_linked, which reads ``_LINK``."""
    with compose.Pipeline("test", root=root) as pipeline:
        _helper_linked(pipeline.input(_LINK, path=_LINK, t=str))
    return pipeline


# Each mode of ``_MODES``, the targeted one aimed at test/_helper_linked
_LINK_MODES = {**_MODES, "targeted": _MODES["targeted"]._replace(stages=["test/_helper_linked"])}


def _helper_link_project(built: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    """A copy at ``root`` of ``built`` with ``_LINK`` tracked with the real ``pivot track``,
    SYMLINK the cache's one checkout mode, and ``_helper_link_pipeline``'s stage fingerprinted
    once, as ``_helper_project`` fingerprints its own."""
    project = _helper_copy(built, root)
    (project / _LINK).symlink_to(os.path.basename(_GONE))
    with _helper_in(project):
        tracked = click.testing.CliRunner().invoke(cli.cli, ["track", _LINK])
        assert tracked.exit_code == 0, tracked.output
        pipeline = _helper_link_pipeline(project)
        for name in pipeline.list_stages():
            pipeline.ensure_fingerprint(name)
    (project / ".pivot" / "config.yaml").write_text("cache:\n  checkout_mode: [symlink]\n")
    return project


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize("mode", list(_LINK_MODES.values()), ids=list(_LINK_MODES))
def test_a_read_through_a_link_into_the_restored_entry_is_compared_by_its_answer(
    tmp_path: pathlib.Path, built: pathlib.Path, mode: _Mode
) -> None:
    """``_LINK``, a tracked symlink to ``_GONE`` that test/_helper_linked reads, with
    ``--checkout-missing`` and SYMLINK checkouts: the run's restore makes ``_GONE`` a symlink to
    its copy's cache object, and then finds the link, which resolves to that object, checked out
    already and leaves it. Both starts end and read alike, and the check of the stage's input,
    which reads the link once the restore ran, is compared by its answer, a regular file, though
    no write of the run touches the link: its resolution passes the restored entry."""
    project = _helper_link_project(built, tmp_path / "project")

    compared = _helper_compare(
        project, tmp_path, mode, _FLAGS["checkout_missing"], pipeline=_helper_link_pipeline
    )

    assert compared.departures == [], "\n".join(compared.departures)
    assert _GONE in compared.run.recorder.restored
    assert _LINK not in compared.run.recorder.restored | compared.run.recorder.removed
    stats = [
        cast("tuple[object, ...]", answer) for op, answer in compared.answers[_LINK] if op == "stat"
    ]
    assert any(found[0] == stat.S_IFREG for found in stats), compared.answers[_LINK]


# =============================================================================
# The fixed cases
# =============================================================================


def test_start_writes_fixed_cases_cover_every_path_fault_mode_and_flag(
    tmp_path: pathlib.Path,
) -> None:
    """A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid. The fixed cases are cases
    of the full grid, and the cases this run takes (``_CASES``, ``_WRITE_CASES``) hold them. Those
    of the read faults hold each mode and each set of flags, and their covering sets make each
    fault of ``_FAULTS``, and one at each path a case of the full grid makes one at. Those of the
    faults only the write tells hold each mode and each set of ``_WRITE_FLAG_SETS``, and their
    covering sets make each such fault, and one at each path a case of the full grid with those
    flags writes; each case of the full grid with those flags writes ``_PINNED_WRITE``'s path."""
    outside = helpers.seeded_range_outside(_FULL)
    assert outside is None, outside
    project = _helper_project(tmp_path / "project")
    reads = dict[_Case, list[tuple[str, str]]]()
    writes = dict[_Case, list[tuple[str, str]]]()
    for mode, flags in _FULL:
        scratch = tmp_path / f"{mode}-{flags}"
        scratch.mkdir()
        fault_free = _helper_compare(project, scratch, _MODES[mode], _FLAGS[flags])
        reads[mode, flags] = _helper_cases(project, fault_free, _FLAGS[flags])
        written = (relative for _, relative in fault_free.run.recorder.writes)
        writes[mode, flags] = _helper_write_cases(written)
    write_full = [case for case in _FULL if case[1] in _WRITE_FLAG_SETS]
    made = [pair for case in _FIXED for pair in _helper_covering(reads[case])]
    made_writes = [
        pair for case in _WRITE_FIXED for pair in _helper_covering(writes[case], [_PINNED_WRITE])
    ]

    assert sorted(set(_FIXED) - set(_FULL)) == []
    assert sorted(set(_WRITE_FIXED) - set(write_full)) == []
    assert sorted(set(_FIXED) - set(_CASES)) == []
    assert sorted(set(_WRITE_FIXED) - set(_WRITE_CASES)) == []
    assert [case for case in write_full if _PINNED_WRITE not in writes[case]] == []
    assert {mode for mode, _ in _FIXED} == set(_MODES)
    assert {flags for _, flags in _FIXED} == set(_FLAGS)
    assert {mode for mode, _ in _WRITE_FIXED} == set(_MODES)
    assert {flags for _, flags in _WRITE_FIXED} == set(_WRITE_FLAG_SETS)
    assert {name for name, _ in made} == set(_FAULTS)
    read_paths = {relative for case in _FULL for _, relative in reads[case]}
    assert sorted(read_paths - {relative for _, relative in made}) == []
    assert {name for name, _ in made_writes} == set(_WRITE_ONLY_BY_NAME)
    write_paths = {relative for case in write_full for _, relative in writes[case]}
    assert sorted(write_paths - {relative for _, relative in made_writes}) == []
