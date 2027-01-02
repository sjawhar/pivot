"""The content-addressed cache and each write of the workspace from it: hashing, publishing
objects, and checking out, restoring and removing outputs in every checkout mode. Each write
has a prediction beside it (`restore_problem`, `remove_output_problem`, `_staging_in_problem`,
`restore_preflight_problem`) that reads through a view the checks the write makes, and the writes
share one protocol of staging and backup names (`restore_staging_path`, `_backup_path`,
`_rename_aside`, `_put_back_checked`); a write and its prediction stay in one module so that a
change to either is made to both."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import fcntl
import functools
import hashlib
import itertools
import logging
import mmap
import operator
import os
import pathlib
import posixpath
import secrets
import shlex
import shutil
import signal
import stat
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Literal, NamedTuple, NewType, TypedDict, overload, override

import lmdb
import xxhash

from pivot import config, exceptions, gc_guard, ignore, metrics, read_warnings
from pivot import state_dir as state_dir_mod
from pivot.config import CheckoutMode as CheckoutMode
from pivot.storage import (
    artifact_lock,
    bytecode,
    disk,
    listing,
    mounts,
    regular_file,
    removal,
    restore_record,
    run_writes,
)
from pivot.storage import workspace as workspace_mod
from pivot.types import (
    DirHash,
    DirManifestEntry,
    FileHash,
    FileHashEntry,
    HashInfo,
    is_dir_hash,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping

    from pivot.storage import state as state_mod
    from pivot.types import RemoteHashes

CHUNK_SIZE = 1024 * 1024  # 1MB chunks for hashing
MMAP_THRESHOLD = 10 * 1024 * 1024  # 10MB - use mmap for files larger than this
XXHASH64_HEX_LENGTH = 16  # xxhash64 produces 64-bit hash = 16 hex characters
# Linux stamps files with this clock, which moves once per kernel tick; `time` has no name for it.
_CLOCK_REALTIME_COARSE = 5
_LONGEST_TICK_NS = 10_000_000  # CONFIG_HZ=100, the slowest Linux tick
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH

_RESTORE_TEMP_PREFIX = ".pivot_restore_"
_BACKUP_TEMP_PREFIX = ".pivot_backup_"
_RESTORE_LOCK_PREFIX = ".pivot_restore_lock_"
_RESTORE_TEMP_MAX_AGE = 3600  # 1 hour
# How often a wait for a lock that a stop flag can end tries the lock again: another thread's flag
# cannot end a blocking flock.
_LOCK_POLL_SECONDS = 0.1


def _restore_target_token(target_path: pathlib.Path) -> str:
    """Return a stable token identifying the logical workspace target, as the run names it
    (``_target_token`` through the disk).

    ``os.fsencode`` keeps a name that is not UTF-8; for every UTF-8 path it gives the bytes
    ``str.encode`` did, so no existing token changes.
    """
    return _target_token(target_path, disk.DISK)


def _target_token(target_path: pathlib.Path, view: state_dir_mod.View) -> str:
    """The token of ``target_path`` with its directory resolved through ``view``
    (``View.resolve``) and its own name kept: a prediction's names the lock and the leftovers of
    a restore by where that directory resolves once the run's earlier writes ran."""
    logical_path = view.resolve(target_path.parent) / target_path.name
    return hashlib.sha256(os.fsencode(logical_path)).hexdigest()[:32]


def restore_staging_path(path: pathlib.Path, token: str | None = None) -> pathlib.Path:
    """Return the deterministic staging path for a file restore."""
    return path.parent / f"{_RESTORE_TEMP_PREFIX}{token or _restore_target_token(path)}.file"


def is_restore_staging_name(name: str) -> bool:
    """Whether ``name`` is a restore temporary's name: it starts with ``_RESTORE_TEMP_PREFIX``
    and not with ``_RESTORE_LOCK_PREFIX``, the prefix of a restore lock's name."""
    return name.startswith(_RESTORE_TEMP_PREFIX) and not name.startswith(_RESTORE_LOCK_PREFIX)


def _get_lock_path_from_token(token: str, state_dir: pathlib.Path) -> pathlib.Path:
    """Get a restore lock path from a previously resolved target token."""
    lock_dir = state_dir / "locks"
    config.make_dirs(lock_dir)
    return lock_dir / f"{_RESTORE_LOCK_PREFIX}{token}"


def _get_lock_path(
    target_path: pathlib.Path, state_dir: pathlib.Path, *, token: str | None = None
) -> pathlib.Path:
    """Get lock file path under state_dir/locks/ for a logical restore target.

    The final path component is intentionally not resolved: a restored symlink must
    retain the same lock as the missing workspace path it replaced.
    """
    return _get_lock_path_from_token(token or _restore_target_token(target_path), state_dir)


@contextlib.contextmanager
def restore_lock(
    path: pathlib.Path, state_dir: pathlib.Path | None, *, stop: threading.Event | None = None
) -> Generator[str | None]:
    """Hold the exclusive restore lock for path and yield its target token.

    No lock is taken when state_dir is None. The lock file is never deleted. Unlinking it
    would let a new restorer lock a fresh file while a waiter still holds the old one. Once
    ``stop`` is set, a wait for the lock ends with ``exceptions.RunStopped``. An open that finds
    the lock directory gone, which another process removed after this run made it, makes it again
    and opens once more (``config.again_in_made_dir``).
    """
    if state_dir is None:
        yield None
        return
    token = _restore_target_token(path)
    lock_path = _get_lock_path(path, state_dir, token=token)
    lock_fd = config.again_in_made_dir(
        lock_path.parent, functools.partial(os.open, lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    )
    try:
        take_flock(lock_fd, fcntl.LOCK_EX, stop, f"the restore lock of {path}")
        yield token
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def take_flock(fd: int, operation: int, stop: threading.Event | None, lock: str) -> None:
    """Take ``fd``'s flock ``operation`` (``fcntl.LOCK_SH`` or ``fcntl.LOCK_EX``), waiting while
    another holder keeps it from being taken; once ``stop`` is set, the wait ends with
    ``exceptions.RunStopped``, which names ``lock``."""
    if stop is None:
        fcntl.flock(fd, operation)
        return
    while True:
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if stop.wait(_LOCK_POLL_SECONDS):
                raise exceptions.RunStopped(f"stopped while waiting for {lock}") from None


def atomic_write_file(
    dest: pathlib.Path,
    write_fn: Callable[[int], None],
    mode: int = 0o644,
    *,
    staging_path: pathlib.Path | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
) -> os.stat_result:
    """Atomically write to dest using a temporary file and replacement.

    A caller holding a restore lock can supply its target-tagged staging path so a
    later restore of the same target cleans up a process killed before replacement.

    A create of the temporary file that finds ``dest``'s directory gone, which another process
    removed after this run made it, makes the directory again and creates the file once more
    (``config.again_in_made_dir``); a removal after the create fails the write.

    Args:
        dest: Target file path.
        write_fn: Function that receives the file descriptor and writes content.
                  MUST close fd (typically via os.fdopen which takes ownership).
        mode: File permissions (default 0o644).
        staging_path: Optional deterministic temporary path beside ``dest``.
        before_swap: Checks the entry at ``dest``, once the file is written, just before the
            file replaces it (``restore_from_cache``); not called when nothing is there.

    Returns:
        The written file's stat, taken before it replaced ``dest`` (the same inode), so a
        write after the replacement does not match it.
    """
    directory = dest.parent
    config.make_dirs(directory)
    if staging_path is None:
        fd, tmp_path = config.again_in_made_dir(
            directory, functools.partial(tempfile.mkstemp, dir=directory, suffix=".tmp")
        )
        tmp = pathlib.Path(tmp_path)
    else:
        tmp = staging_path
        removal.clear_path(tmp)
        fd = config.again_in_made_dir(
            directory,
            functools.partial(os.open, tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
        )
    fd_closed = False
    try:
        write_fn(fd)
        fd_closed = True  # write_fn took ownership via os.fdopen
        os.chmod(tmp, mode)
        if before_swap is not None and (dest.exists() or dest.is_symlink()):
            before_swap(dest)
        written = _fstat_staged(tmp)
        tmp.replace(dest)
    except BaseException:
        removal.clear_path(tmp)
        raise
    finally:
        # Only close fd if write_fn didn't (e.g., exception before os.fdopen)
        if not fd_closed:
            with contextlib.suppress(OSError):
                os.close(fd)
    return written


def _hash_contents(
    path: str | os.PathLike[str],
    file_stat: os.stat_result,
    view: state_dir_mod.View,
    recordable: bool,
) -> tuple[str, bool]:
    """Return the xxhash64 hex digest of the file at ``path``, opened through ``view``
    (``View.open_regular``), and whether it may be recorded at ``file_stat``: only if it was
    ``recordable`` and that is the file ``file_stat`` was taken of, unwritten until its first byte
    was read. ``path`` may name another one by then. Not where a process then has it open for
    writing either, as far as that can be told (``_has_writer``)."""
    descriptor = view.open_regular(path)
    try:
        recordable = (
            recordable
            and is_unwritten(os.fstat(descriptor), file_stat)
            and _has_writer(descriptor, path) is not True
        )
        if file_stat.st_size >= MMAP_THRESHOLD:
            try:
                with mmap.mmap(descriptor, 0, access=mmap.ACCESS_READ) as mm:
                    return xxhash.xxh64(mm).hexdigest(), recordable
            except (ValueError, OSError):
                pass  # mmap fails on an empty file or some network filesystems: read instead
        hasher = xxhash.xxh64()
        while chunk := os.read(descriptor, CHUNK_SIZE):
            hasher.update(chunk)
        return hasher.hexdigest(), recordable
    finally:
        os.close(descriptor)


def _has_writer(descriptor: int, path: str | os.PathLike[str]) -> bool | None:
    """Whether a process has the file at ``path``, open as ``descriptor``, open or mapped for
    writing, None where that can't be told. Such a process can change the bytes with no change
    time to show it: the kernel stamps the file when a write call begins, however long the call
    runs, and stamps a write through ``mmap`` only where it wrote the page out since the last one.
    A process that opens the file later stamps it with a later time, but for a write through
    ``mmap`` on tmpfs to a page it read before, or one near it, which stamps none.

    Linux grants a read lease only where nobody has the file open so. It gives none for another
    user's file or on a file system that keeps no leases, and NFS and SMB refuse one for reasons
    of their own, so a refusal counts on a local file system alone: a tmpfs or one that
    ``mounts.device_allowed`` names, and on any where the mount table can't be read.

    Whoever opens the file for writing before the release waits for it, some microseconds (with
    ``O_NONBLOCK`` the open fails with ``EWOULDBLOCK``), and the kernel signals this process: with
    SIGURG, which is ignored by default, for its own choice, SIGIO, would end the process. Where
    this process is stopped just then, the kernel takes the lease back after 45 s
    (``/proc/sys/fs/lease-break-time``), and the release fails with ``EAGAIN``, as the lease does
    where the file is open already."""
    if sys.platform != "linux":
        return None
    try:
        fcntl.fcntl(descriptor, fcntl.F_SETSIG, signal.SIGURG)
        fcntl.fcntl(descriptor, fcntl.F_SETLEASE, fcntl.F_RDLCK)
        fcntl.fcntl(descriptor, fcntl.F_SETLEASE, fcntl.F_UNLCK)
    except OSError as error:
        if error.errno != errno.EAGAIN:
            return None
        table, device = mounts.read_mounts(), os.fstat(descriptor).st_dev
        counts = (
            not table["points"]
            or device in table["tmpfs"]
            or mounts.device_allowed(table, device, path)
        )
        return True if counts else None
    return False


def _change_time_ns(file_stat: os.stat_result) -> int:
    """The change time a file-hash entry holds of a file: its ctime, which no program can set back
    and every write moves as it begins (one through ``mmap`` only where the kernel wrote the page
    out since the last, and on tmpfs only as the process first touches the page or one near it),
    or 0 for a read-only file with two or more links.

    Such a file is a cache object linked into a workspace, and each checkout that links it again
    moves its ctime and no byte of it: with the ctime in its entry, a checkout of a shared cache
    would make every other one read its outputs again. That leaves one edit unseen: a linked
    output made writable, edited in place, and given its mode and mtime back (root's ``cp -p``
    needs no change of mode)."""
    if file_stat.st_nlink > 1 and not file_stat.st_mode & _WRITE_BITS:
        return 0
    return file_stat.st_ctime_ns


def file_hash_fields(file_stat: os.stat_result) -> tuple[int, int, int, int, int]:
    """What a file-hash entry holds of the file its hash was read from: (change time as
    ``_change_time_ns`` gives it, mtime_ns, size, dev, inode). The hash answers only for a file
    whose stat gives the same five."""
    return (
        _change_time_ns(file_stat),
        file_stat.st_mtime_ns,
        file_stat.st_size,
        file_stat.st_dev,
        file_stat.st_ino,
    )


def is_unwritten(found: os.stat_result, read: os.stat_result) -> bool:
    """Whether ``found`` is the file ``read`` was taken of, and neither of its times moved since.
    Unlike a file-hash entry (``file_hash_fields``) this counts a linked file's change time too."""
    return (
        found.st_ctime_ns == read.st_ctime_ns
        and found.st_mtime_ns == read.st_mtime_ns
        and found.st_size == read.st_size
        and os.path.samestat(found, read)
    )


def outlast_change(file_stat: os.stat_result) -> bool:
    """Whether each write that begins from now on gives the file other times than ``file_stat``'s,
    so that a hash read from now on may be recorded at that stat, unless a process has the file
    open for writing (``_has_writer``).

    Files are stamped with a clock that moves in ticks of 1 to 10 ms, and two writes in one tick
    leave the same times, so a file that changed in this tick is waited for until the next. A
    change time that is not past by then gets False: one in whole seconds, as some file systems
    keep it (FAT every second one), until 2 s have passed, or one of a file server whose clock is
    ahead of this host's; one behind goes unnoticed. A linked file's change time counts here too:
    a write stamps the modification time, which is all its entry holds, no later than that."""
    changed_ns = file_stat.st_ctime_ns
    if changed_ns % 1_000_000_000 == 0:
        changed_ns += 2_000_000_000
    while (ahead_ns := changed_ns - _file_clock_ns()) >= 0:
        if ahead_ns > _LONGEST_TICK_NS:
            return False
        time.sleep(0.001)
    return True


def _file_clock_ns() -> int:
    """The time this host would stamp a file with if it were written now."""
    if sys.platform == "linux":
        return time.clock_gettime_ns(_CLOCK_REALTIME_COARSE)
    return time.time_ns()


def hash_file(
    path: pathlib.Path,
    state_db: state_mod.StateDB | None = None,
    *,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
) -> tuple[str, os.stat_result]:
    """``hash_file_through`` of ``path`` on the disk itself (``disk.DISK``): for a read
    outside a prediction, the run's own or a cache object's."""
    return hash_file_through(path, state_db, view=disk.DISK, pending=pending)


def hash_file_through(
    path: pathlib.Path,
    state_db: state_mod.StateDB | None = None,
    *,
    view: state_dir_mod.View,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
) -> tuple[str, os.stat_result]:
    """Compute xxhash64 of file contents, as reads through ``view`` find the file, using state
    cache if available.

    A hash read from the file is saved to a writable ``state_db`` at once, best-effort (a failed
    write is logged, never raised), unless ``pending`` is given: then ``(path, stat, hash)`` is
    appended to it instead, for the caller to save in one transaction, or, when ``state_db`` is
    read-only, to hand to a process that can write. Neither happens where a write could leave the
    file's times as they are (``outlast_change``, ``_has_writer``), nor where the bytes were read
    from another file than the stat (``_hash_contents``).

    Only a regular file is hashed, symlinks followed, by the rule
    ``regular_file.open_regular_file`` states. The ``stat`` (``View.stat``) decides before
    anything else (the state cache included): a directory raises ``IsADirectoryError``, and a
    FIFO, a socket or a device ``exceptions.NotAFileError`` naming its kind, without opening it;
    the read, through ``View.open_regular``, refuses what was swapped in after the ``stat``. A
    missing path raises ``FileNotFoundError``.

    Returns:
        Tuple of (file_hash, file_stat) where file_hash is the xxhash64 hex digest
        and file_stat is the os.stat_result for the file.
    """
    file_stat = view.stat(path)
    regular_file.require_regular_file(path, file_stat.st_mode)

    if state_db is not None:
        cached = state_db.get(path, file_stat)
        if cached is not None:
            return cached, file_stat

    saves = state_db is not None and not state_db.readonly
    recordable = (pending is not None or saves) and outlast_change(file_stat)
    _t = metrics.start()
    file_hash, recordable = _hash_contents(path, file_stat, view, recordable)
    metrics.end("cache.hash_file", _t)

    if recordable and pending is not None:
        pending.append((path, file_stat, file_hash))
    elif recordable and state_db is not None:
        _ = state_db.save_many_best_effort([(path, file_stat, file_hash)])

    return file_hash, file_stat


def hash_file_record(
    path: pathlib.Path,
    state_db: state_mod.StateDB | None = None,
    *,
    view: state_dir_mod.View,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    published: Published | None,
) -> FileHash:
    """The record of the single file at ``path``: its hash (``hash_file_through``, with
    ``state_db`` and ``pending`` as it says) and the owner execute bit (``stat.S_IXUSR``) of the
    stat that hash came from, which follows symlinks. No group or other bit is read. Read through
    ``view``: where the run's earlier writes remove what a read of ``path`` reaches
    (``View.removed``), it is missing, unread. For a prediction, a symlink to an object the cache
    lacks that the run's downloads publish (``published``, ``Published.link_key``) is that object,
    which a download publishes read-only; a caller outside a decision passes None. An entry a
    restore of the run writes there (``View.restored``) gives its record unread; a directory it
    writes there raises ``IsADirectoryError``, as the open does, and one that leaves nothing there
    the lookup's error (``RestoredAt.missing_errno``)."""
    restored = view.restored(path)
    if restored is not None:
        record = restored.opened_file(path)
        if record is None:
            raise state_dir_mod.os_error(restored.missing_errno(), path)
        return FileHash(hash=record["hash"], isexec=bool(record["isexec"]))
    try:
        if view.removed(path):
            raise state_dir_mod.os_error(errno.ENOENT, path)
        file_hash, file_stat = hash_file_through(path, state_db, view=view, pending=pending)
    except FileNotFoundError:
        key = None if published is None else published.link_key(path, view)
        if key is None:
            raise
        return FileHash(hash=key, isexec=False)
    return FileHash(hash=file_hash, isexec=bool(file_stat.st_mode & stat.S_IXUSR))


def known_file_hashes(
    path: pathlib.Path,
    output_hash: HashInfo,
    members: listing.DirListing | None = None,
    *,
    cache_dir: pathlib.Path | None,
    hashed: Mapping[str, os.stat_result],
) -> list[tuple[str, os.stat_result, str]]:
    """StateDB file-hash entries for an output a stage just committed, whose hash is known.

    ``members`` is a directory's listing. Nothing is read, so a file gets an entry only at a stat
    known to be of the bytes its hash came from: the one in ``hashed``, taken before the commit
    read the file (``WorkspaceStore.prepare_commit``), where that file still stands, or the one
    of now, where the file is its object in ``cache_dir`` and nothing wrote to that since it was
    stored. Any other file was edited or replaced since. Call it once the output has its final
    inode: a hardlink checkout replaces the file the stage wrote. A restore records what it staged
    instead (``restore_from_cache``'s ``recorded``).

    This lookup only saves work: a path whose stat (a symlink whose ``readlink`` or target
    ``stat`` raises EIO, ESTALE or EACCES) fails gets no entry, so the next status, explanation
    or run hashes it the normal way. It never fails the command that committed the output.
    """
    if is_dir_hash(output_hash):
        assert members is not None, "a directory's files are named by its listing"
        top = os.fspath(path / "_")[:-1]  # what a Path puts before a member: nothing for "."
        files = [(f"{top}{entry['relpath']}", entry["hash"]) for entry in members["files"]]
    else:
        files = [(os.fspath(path), output_hash["hash"])]
    # Each path is text: a Path per file costs several times the stat it is made for.
    objects = None if cache_dir is None else os.fspath(cache_dir)
    entries = list[tuple[str, os.stat_result, str]]()
    for file_path, file_hash in files:
        try:
            file_stat = os.stat(file_path)
        except OSError as error:
            logger.debug("No known-hash entry for %s; its stat failed: %s", file_path, error)
            continue
        hashed_stat = hashed.get(file_path)
        if hashed_stat is not None and os.path.samestat(hashed_stat, file_stat):
            entries.append((file_path, hashed_stat, file_hash))
        elif (
            cache_dir is not None
            and _is_same_file(file_stat, f"{objects}/{file_hash[:2]}/{file_hash[2:]}", disk.DISK)
            and _is_stored(cache_dir, file_hash)
        ):
            entries.append((file_path, file_stat, file_hash))
    return entries


def deferred_file_hash_entries(
    entries: Iterable[tuple[str | os.PathLike[str], os.stat_result, str]],
) -> list[FileHashEntry]:
    """``entries`` as ``DeferredWrites`` file-hash entries, for a process that cannot write the
    StateDB to hand to one that can.

    Each path is made absolute here, so the writer keys it the same from any working
    directory. The writer leaves out an entry whose key exceeds LMDB's limit.
    """
    return [
        (os.path.abspath(path), *file_hash_fields(file_stat), file_hash)
        for path, file_stat, file_hash in entries
    ]


def hash_read_only[T](
    state_dir: pathlib.Path,
    hash_files: Callable[
        [state_mod.StateDB | None, list[tuple[pathlib.Path, os.stat_result, str]]], T
    ],
) -> T:
    """Hash files against ``state_dir`` read-only, then save what was read best-effort.

    Both production callers locate their state directory without creating it. A damaged cache
    is treated as absent for these workspace comparisons, and no option changes that policy.
    """
    from pivot.storage import state as state_mod

    pending = list[tuple[pathlib.Path, os.stat_result, str]]()
    try:
        with state_mod.open_readonly(state_dir, create=False) as state_db:
            result = hash_files(state_db, pending)
    except lmdb.Error as error:
        logger.debug("Reading files without the state database in %s: %s", state_dir, error)
        return hash_files(None, [])
    state_mod.save_file_hashes(state_dir, pending, create=False)
    return result


# ``os.path.realpath`` of a cache's object root (``<cache.dir>/files``), from
# ``resolve_cache_root``. Every component is real, so ``<root>/XX/NAME`` is its own real path
# unless ``XX`` or ``NAME`` is a symlink (``_is_real_object_path``).
CacheRoot = NewType("CacheRoot", str)


def resolve_cache_root(cache_dir: pathlib.Path) -> CacheRoot:
    """Return ``cache_dir``'s real path, the root the cache-object checks take. A caller checking
    or restoring many links resolves it once per walk or restore, so a cache directory re-pointed
    between commands is seen by the next one."""
    return CacheRoot(os.path.realpath(cache_dir))


def _is_real_object_path(object_path: str, view: state_dir_mod.View) -> bool:
    """Whether ``<cache_root>/XX/NAME`` is its own real path, as ``view`` reads it. Every
    component of ``cache_root`` is real, so only ``XX`` or ``NAME`` can redirect it: two lstats
    replace realpath's walk of every component. Testing the text alone would not do: a link whose
    text lies in the cache still leaves it when ``XX`` or ``NAME`` is a symlink out of it."""
    return not _is_link(os.path.dirname(object_path), view) and not _is_link(object_path, view)


def _is_link(path: str, view: state_dir_mod.View) -> bool:
    """``os.path.islink`` of ``path`` read through ``view``: False where its lstat fails."""
    try:
        return stat.S_ISLNK(view.lstat(path).st_mode)
    except (OSError, ValueError):
        return False


def _resolve_link(
    link: str | os.PathLike[str], cache_root: CacheRoot, view: state_dir_mod.View
) -> str:
    """Return the real path of the symlink ``link`` as ``view`` resolves it (``View.resolve``:
    ``os.path.realpath`` once the run's earlier writes ran); raise OSError when ``link`` is not
    a symlink or is gone, or when ``view`` removes what a read through it reaches
    (``View.removed``): the link, a link or directory on the way, or the link's target, which
    leaves it dangling, so nothing past it is read.

    realpath lstats every component of the link's path and of its target, in Python: at 180,000
    links that was most of the time a status took after a symlink checkout. A checkout link
    holds ``<cache_root>/XX/NAME``, the object's real path (``_stage_checkout``); for that text
    ``_is_real_object_path`` proves the answer. Any other text (relative, with ``..``, a link to
    another link, a path outside the cache) is resolved in full, so the answer is realpath's for
    every link. The link is read again on every call (``View.readlink``).
    """
    path = pathlib.Path(link)
    if view.removed(path):
        raise state_dir_mod.os_error(errno.ENOENT, link)
    target = view.readlink(path)
    prefix = os.path.join(cache_root, "")
    if target.startswith(prefix):
        prefix_dir, sep, name = target[len(prefix) :].partition("/")
        if (
            sep
            and prefix_dir not in ("", ".", "..")
            and name not in ("", ".", "..")
            and "/" not in name
            and _is_real_object_path(target, view)
        ):
            return target
    return os.fspath(view.resolve(path))


def _is_configured_cache_object_path(cache_path: pathlib.Path, cache_root: CacheRoot) -> bool:
    """Whether ``cache_path``'s own object root is ``cache_root`` without resolving every
    component. A #503 fallback can point at legacy ``.pivot/cache/files`` while the configured
    cache root is elsewhere; its path must be resolved in full, not rewritten under ``cache_root``.
    """
    return os.path.abspath(cache_path.parent.parent) == cache_root


def _links_to_object(link: pathlib.Path, cache_path: pathlib.Path, cache_root: CacheRoot) -> bool:
    """Whether the symlink ``link`` resolves where the object path ``cache_path`` resolves, as
    ``link.resolve() == cache_path.resolve()`` answers. ``cache_path`` is
    ``get_cache_path(cache_dir, key)`` for the ``cache_dir`` ``cache_root`` resolves.

    A link whose text is ``<cache_root>/XX/YYYY...``, the text a checkout writes for an object
    whose own root is ``cache_root``, resolves to that text when ``_is_real_object_path`` holds.
    Otherwise the two can resolve apart (an object name linked back to the member stops each
    resolve() at a different link), so that link, like any other, is resolved in full.
    """
    real = os.path.join(cache_root, cache_path.parent.name, cache_path.name)
    try:
        if (
            _is_configured_cache_object_path(cache_path, cache_root)
            and os.readlink(link) == real
            and _is_real_object_path(real, disk.DISK)
        ):
            return True
    except OSError:
        pass
    return link.resolve() == cache_path.resolve()


# What the link checks below read as "no such file" (``state_dir.NO_FILE_ERRNO``), and readlink's
# answer for a path that is not a symlink. Any other error (EACCES, EIO, ESTALE) leaves a link
# unclassified, a readlink error after a good lstat included (non-strict realpath would hide that
# one): the checks raise ``UnreadableLinkError`` rather than call the link a user symlink and
# record a partial hash. It is not an OSError, so a caller that reads an OSError as "missing" or
# "changed" (an output check that would restore over the link) does not catch it.
_NOT_A_LINK_ERRNO = state_dir_mod.NO_FILE_ERRNO | {errno.EINVAL}


def _symlink_cache_key(
    path: str | os.PathLike[str], cache_root: CacheRoot, view: state_dir_mod.View
) -> str | None:
    """Return ``XX + YYYY...`` when the symlink ``path`` resolves to ``<cache_root>/XX/YYYY...``
    as ``view`` reads the workspace (``_resolve_link``) with 16 characters in all, else None
    (``path`` is not a symlink, resolves elsewhere, or dangles in ``view``). Any other error
    reading ``path`` raises ``UnreadableLinkError`` (``_NOT_A_LINK_ERRNO``).
    """
    try:
        target = _resolve_link(path, cache_root, view)
    except OSError as e:
        if e.errno not in _NOT_A_LINK_ERRNO:
            raise exceptions.UnreadableLinkError(os.fspath(path), e.strerror or str(e)) from e
        return None
    except ValueError:
        return None
    prefix = os.path.join(cache_root, "")
    if not target.startswith(prefix):
        return None
    parts = target[len(prefix) :].split("/")
    if len(parts) != 2:
        return None
    key = parts[0] + parts[1]
    return key if len(key) == XXHASH64_HEX_LENGTH else None


def _cache_object_key(
    path: str | os.PathLike[str], cache_root: CacheRoot | None, view: state_dir_mod.View
) -> str | None:
    """Return the key of the cache object the symlink ``path`` stands for, or None.

    A symlink is the cache object ``K`` when following it, through every link on the way, ends at
    a regular file whose real path is ``<cache_root>/K[:2]/K[2:]``, and ``K`` is a cache key. So
    a link to a link to the object, and a relative link, count, as they did when this resolved
    the whole path with ``resolve()``; ``_resolve_link`` gives the same answer cheaply for the
    link a checkout writes. A link that ends outside the cache (its first step inside it or not),
    at another name in it, at a directory, at nothing, or in a loop is a user symlink, even when
    it ends at a file named like a hash. A file-by-file symlink checkout restores each directory
    member as a link to its object. ``cache_root`` is None for no cache. The link is read through
    ``view``: one whose resolution meets an entry the run's earlier writes remove dangles. An
    error that leaves the link unclassified raises ``UnreadableLinkError``
    (``state_dir.NO_FILE_ERRNO``).
    """
    if cache_root is None:
        return None
    key = _symlink_cache_key(path, cache_root, view)
    if key is None or not is_valid_hash(key):
        return None
    try:
        is_file = stat.S_ISREG(view.stat(pathlib.Path(path)).st_mode)
    except OSError as e:
        if e.errno not in state_dir_mod.NO_FILE_ERRNO:
            raise exceptions.UnreadableLinkError(os.fspath(path), e.strerror or str(e)) from e
        return None
    return key if is_file else None


def is_artifact_member_content(
    path: pathlib.Path, file_hash: str, cache_root: CacheRoot | None, view: state_dir_mod.View
) -> bool:
    """Whether a candidate member has the content its cache-object symlink names, read through
    ``view`` (``state_dir.is_symlink``, ``_cache_object_key``); ``cache_root`` is None for no
    cache."""
    return not state_dir_mod.is_symlink(view, path) or file_hash == _cache_object_key(
        path, cache_root, view
    )


class Member(NamedTuple):
    """A file ``walk_artifact_members`` collects."""

    path: str
    linked: bool
    """Whether it is a symlink to a cache object, which counts as that object's file."""
    view: state_dir_mod.View
    """The view its status and bytes are read through: the walk's own for a link, whose target
    may lie anywhere; for a file, the one its directory is read within (``View.within``)."""


def walk_artifact_members(
    directory: str,
    prefix: str,
    cache_root: CacheRoot | None,
    files: list[tuple[str, Member]],
    dirs: list[str],
    left_out: list[pathlib.Path],
    ignored: ignore.MemberFilter | None = None,
    *,
    view: state_dir_mod.View,
    published: Published | None,
    foreseen: list[tuple[str, str]] | None = None,
    _root: bool = True,
    _within: state_dir_mod.View | None = None,
) -> None:
    """Collect every stored file under ``directory`` with its relpath, ``prefix`` + its name.

    A declared directory artifact is cached and restored whole: every file in a directory output
    or a tracked directory survives cache and restore. ``ignored`` is only for a hash that feeds
    neither: the dependency hash of a directory input (``store.WorkspaceStore.hash_artifact``),
    so a file ``.pivotignore`` names never makes the input's consumers stale, and a decision's
    check of a directory, which leaves out each entry a write of the run lands at
    (``state_dir.View.writes_inside``, which ``hash_directory`` adds and applies). An entry it
    names is left out and a directory it names is not entered. Never pass it where the walk
    feeds the cache or a restore: a file left out there is lost on restore.
    A symlink to an object in the cache (left by a symlink checkout; see ``_cache_object_key``)
    counts as the file it points to; any other symlink, a symlinked directory included, is not
    stored and is appended to ``left_out``, except a link to an object the run's downloads
    publish (``published``, read here alone: ``Published.link_key``), which is that object's file
    once they ran and goes to ``foreseen``, whatever link to it a restore of the run makes, since
    the disk holds no object to read; a caller outside a decision passes None, which answers as
    an empty one (the run's) does. Each directory is listed, and each file in it read, through
    the view it is read within (``View.within``, asked once of each directory entered: the disk
    itself below a directory the run's earlier writes neither reach nor write in), and each
    symlink classified through ``view``: one whose resolution meets an entry those writes remove
    (``View.removed``) dangles, so it is left out, as the run leaves it out once they ran. The
    walk never follows a symlink, so every regular file it collects lies inside the directory.
    The listing raises an entry's type-read error (``View.entries_strict``), as ``os.DirEntry``
    does: a member whose type cannot be read fails the hash rather than drop out of it. A FIFO,
    socket or device is left out. An error that leaves a symlink unclassified propagates too
    (``UnreadableLinkError``: EIO, EACCES; see ``state_dir.NO_FILE_ERRNO``).

    Args:
        directory: Directory to scan
        prefix: Relpath of ``directory`` under the artifact root, with a trailing ``/`
            (empty at the root)
        cache_root: The cache object root whose links count as content, resolved once for the
            whole walk, or None for no cache
        files: Collects (relpath, member) for every stored file
        dirs: Collects the relpath of every directory under the root
        left_out: Collects the symlinks that are not part of the artifact
        ignored: Names the entries to leave out, by relpath and whether each is a directory (a
            symlink is not); None leaves out nothing
        view: How the walk reads the workspace: the disk (``disk.DISK``), or a prediction's
            view of it as the run's earlier writes leave it
        published: What the run's downloads publish into the cache, for a decision
        foreseen: With ``published``, collects (relpath, object hash) for each link to an
            object a download publishes
    """
    # Pause GC and translate RecursionError at the root call only, without a wrapper frame that
    # would lower the deepest directory the walk accepts.
    guard = gc_guard.pause_gc() if _root else None
    if guard is not None:
        guard.__enter__()
    try:
        listed = pathlib.Path(directory)
        reader = (view if _within is None else _within).within(listed)
        # os.path.join of a listed name, which holds no separator, built once per directory
        inside = directory if directory.endswith("/") else directory + "/"
        for name, kind in reader.entries_strict(listed):
            relpath = prefix + name
            path = inside + name
            if kind == stat.S_IFLNK:
                if ignored is not None and ignored(relpath, False):
                    continue
                if (
                    published is not None
                    and foreseen is not None
                    and (key := published.link_key(path, view)) is not None
                ):
                    foreseen.append((relpath, key))
                elif _cache_object_key(path, cache_root, view) is not None:
                    files.append((relpath, Member(path, linked=True, view=view)))
                else:
                    left_out.append(pathlib.Path(path))
            elif kind == stat.S_IFREG:
                if ignored is not None and ignored(relpath, False):
                    continue
                files.append((relpath, Member(path, linked=False, view=reader)))
            elif kind == stat.S_IFDIR:
                if ignored is not None and ignored(relpath, True):
                    continue
                dirs.append(relpath)
                walk_artifact_members(
                    path,
                    relpath + "/",
                    cache_root,
                    files,
                    dirs,
                    left_out,
                    ignored,
                    view=view,
                    published=published,
                    foreseen=foreseen,
                    _root=False,
                    _within=reader,
                )
    except RecursionError:
        if not _root:
            raise
        raise exceptions.CacheError(f"Directory '{directory}' is nested too deep to scan") from None
    finally:
        if guard is not None:
            guard.__exit__(None, None, None)


def _parent_dirs(relpaths: Iterable[str]) -> set[str]:
    """Every directory above each relpath, short of the root, as relpaths."""
    return {
        str(parent) for relpath in relpaths for parent in pathlib.PurePath(relpath).parents[:-1]
    }


def _restored_dirs(members: listing.DirListing) -> set[str]:
    """Every directory a restore of ``members`` creates under its root, as relpaths."""
    empty_dirs = members["empty_dirs"]
    file_parents = _parent_dirs(entry["relpath"] for entry in members["files"])
    return file_parents | _parent_dirs(empty_dirs) | set(empty_dirs)


def _empty_dir_path(root: pathlib.Path, relpath: str) -> pathlib.Path:
    """Return where the recorded empty directory ``relpath`` belongs under ``root``.

    ``relpath`` comes from a listing, so one leading outside ``root`` is refused, as the
    file-by-file restore refuses a listed file's.
    """
    target = root / relpath
    if not target.resolve().is_relative_to(root.resolve()):
        raise exceptions.SecurityValidationError(f"Manifest contains path traversal: {relpath!r}")
    return target


def validate_restore_members(path: pathlib.Path, members: listing.DirListing) -> None:
    """Refuse listed members that an in-place restore would reach outside its directory.

    Follow parents, not file leaves: an existing leaf may link to its cache object.
    """
    lexical_base = pathlib.Path(os.path.abspath(path))
    resolved_base = path.resolve()
    for entry in members["files"]:
        relpath = entry["relpath"]
        file_path = path / relpath
        if not pathlib.Path(os.path.abspath(file_path)).is_relative_to(lexical_base) or not (
            file_path.parent.resolve().is_relative_to(resolved_base)
        ):
            raise exceptions.SecurityValidationError(
                f"Manifest contains path traversal: {relpath!r}"
            )
    for relpath in members["empty_dirs"]:
        _empty_dir_path(path, relpath)


def log_left_out_symlinks(path: pathlib.Path, left_out: list[pathlib.Path]) -> None:
    """Log one warning naming every symlink a directory artifact does not store."""
    absolute = path.absolute()
    cwd = pathlib.Path.cwd()
    shown = absolute.relative_to(cwd) if absolute.is_relative_to(cwd) else path
    names = ", ".join(sorted(str(link.relative_to(path)) for link in left_out))
    one = len(left_out) == 1
    logger.warning(
        "Directory artifact %s leaves out %s %s (a symlink inside a directory artifact is not "
        + "stored); replace %s with a real file or directory",
        shown,
        "symlink" if one else "symlinks",
        names,
        "it" if one else "each",
    )


def hash_directory(
    path: pathlib.Path,
    state_db: state_mod.StateDB | None = None,
    *,
    view: state_dir_mod.View,
    cache_dir: pathlib.Path | None = None,
    warn_left_out_symlinks: bool = False,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    ignored: ignore.MemberFilter | None = None,
    published: Published | None,
    listed: Callable[[], listing.DirListing | None] | None = None,
) -> listing.HashedDirectory:
    """Compute a directory's listing and the hash it gives the directory.

    The directory's hash is the hash of its listing's bytes (``storage/listing.py``): one
    line per stored file and one per deepest empty directory.

    Symlink handling:
    - A symlink to an object in ``cache_dir`` is hashed by its target's content under its own
      relpath; the content must match the object's name
    - Any other symlink inside the directory is left out of the listing, and so is one whose
      resolution meets an entry the run's earlier writes remove (``view``, a prediction's), which
      dangles once they ran
    - Base path may be a symlink; the walk below it follows none
    - A symlink to an object the run's downloads publish (``published``, read in one place: the
      link classification, ``Published.link_key``) is hashed as that object's file once they
      ran: its hash, its size (``Published.sizes_of``: a listing's, the one ``listed`` reads
      among them, else the remote's), and no execute bit, since a download publishes the object
      read-only; one whose size none gives is left out. A caller outside a decision passes None,
      which answers as an empty one (the run's) does

    With a ``state_db``, every file's cached hash is looked up in one read transaction. The
    hashes read from files are saved to a writable ``state_db`` in one best-effort write
    transaction, unless ``pending`` is given: then they are appended to it, as ``hash_file`` does.

    Args:
        path: Directory to hash
        state_db: Optional StateDB for caching file hashes
        view: How the walk reads the workspace: the disk (``disk.DISK``), or a prediction's
            view of it as the run's earlier writes leave it (``walk_artifact_members``).
        cache_dir: The configured cache's object root (``<cache.dir>/files``). Pass it
            wherever one exists, so recording and re-hashing agree on symlink checkouts;
            None means no cache, and then no symlink is content.
        warn_left_out_symlinks: Log one warning naming the symlinks left out. Set where a
            listing is recorded (a stage output, a tracked directory), not on every re-hash.
        pending: Receives ``(path, stat, hash)`` for each file whose hash was read, instead of
            ``state_db``.
        ignored: For a hash that is neither cached nor restored only (see
            ``walk_artifact_members``): the members to leave out.
        published: What the run's downloads publish into the cache, for a decision.
        listed: Reads the listing the caller compares the directory with, for the size of an
            object a download publishes; read only where such a link needs one.

    Read through ``view``: one whose resolution the run's earlier writes remove
    (``View.removed``) is missing, unread; a directory a restore of the run writes there
    (``View.restored``) is its listing, unread; else the walk lists the directory through
    ``view``, leaving out unread each entry a write of the run lands at inside it
    (``View.writes_inside``), and all below it. The writes inside it then apply to either
    listing, the shallower first (``restore_record.written_listing``), as each one below another
    came after it: a removal deletes what an earlier restore wrote there, and a restore writes
    again below an earlier removal.
    ``ignored`` leaves members out of every part as out of a walk.
    """
    restored = view.restored(path)
    writes = view.writes_inside(path)
    if restored is not None:
        if not restored.holds():
            raise state_dir_mod.os_error(restored.missing_errno(), path)
        members = restored.directory()
        if members is None:
            raise state_dir_mod.os_error(errno.ENOTDIR, path)
        return filter_listing(
            restore_record.written_listing(members, writes),
            _keeps_every_member if ignored is None else ignored,
        )
    if view.removed(path):
        raise state_dir_mod.os_error(errno.ENOENT, path)
    _t = metrics.start()
    files = list[tuple[str, Member]]()
    dirs = list[str]()
    left_out = list[pathlib.Path]()
    cache_root = None if cache_dir is None else resolve_cache_root(cache_dir)
    foreseen = list[tuple[str, str]]()
    walk_artifact_members(
        os.fspath(path),
        "",
        cache_root,
        files,
        dirs,
        left_out,
        functools.partial(_replaced, frozenset(relpath for relpath, _ in writes), ignored)
        if writes
        else ignored,
        view=view,
        published=published,
        foreseen=foreseen,
    )
    _sort_listing_order(files, operator.itemgetter(0))

    # A member's stat, lookup and read take its path as text: a Path per member costs more CPU
    # than the read and hash of a small file. Only a pending entry and a link take a Path.
    stats = list[tuple[str, Member, os.stat_result]]()
    for relpath, member in files:
        try:
            stats.append((relpath, member, member.view.stat(member.path)))
        except FileNotFoundError:
            continue  # File deleted between scan and hash

    cached = dict[str, str | None]()
    if state_db is not None:
        cached = state_db.get_many([(member.path, file_stat) for _, member, file_stat in stats])

    # The hashes read below go to the caller's ``pending``, or are saved here best-effort.
    saving = pending is None and state_db is not None and not state_db.readonly
    read = list[tuple[pathlib.Path, os.stat_result, str]]() if saving else pending
    manifest = list[DirManifestEntry]()
    for relpath, member, file_stat in stats:
        file_hash = cached.get(member.path)
        if file_hash is None:
            recordable = read is not None and outlast_change(file_stat)
            try:
                file_hash, recordable = _hash_contents(
                    member.path, file_stat, member.view, recordable
                )
            except FileNotFoundError:
                continue  # File deleted between scan and hash
            if recordable and read is not None:
                read.append((pathlib.Path(member.path), file_stat, file_hash))
        # Re-read the link after hashing: a type lookup can fail after the listing, and
        # that error must not turn a partially read artifact into a valid hash.
        if member.linked and not is_artifact_member_content(
            pathlib.Path(member.path), file_hash, cache_root, view
        ):
            left_out.append(pathlib.Path(member.path))
            continue
        manifest.append(
            DirManifestEntry(
                relpath=relpath,
                hash=file_hash,
                size=file_stat.st_size,
                isexec=bool(file_stat.st_mode & stat.S_IXUSR),
            )
        )
    if foreseen:
        assert published is not None, "the walk foresees a link only for what is published"
        sizes = published.sizes_of({key for _, key in foreseen}, listed)
        for relpath, key in foreseen:
            if key in sizes:
                manifest.append(
                    DirManifestEntry(relpath=relpath, hash=key, size=sizes[key], isexec=False)
                )
            else:
                left_out.append(path / relpath)
        _sort_listing_order(manifest, operator.itemgetter("relpath"))

    if saving and read and state_db is not None:
        _ = state_db.save_many_best_effort(read)
    if left_out and warn_left_out_symlinks:
        log_left_out_symlinks(path, left_out)

    hashed = _hashed_tree(manifest, set(dirs))
    if writes:
        hashed = filter_listing(
            restore_record.written_listing(hashed["listing"], writes),
            _keeps_every_member if ignored is None else ignored,
        )
    metrics.end("cache.hash_directory", _t)
    return hashed


def _sort_listing_order[T](items: list[T], relpath: Callable[[T], str]) -> None:
    """Sort ``items`` by their ``relpath`` in a listing's byte order. UTF-8 keeps code point
    order, so a str sort is that order, unless a relpath holds a byte that is not UTF-8."""
    try:
        "\0".join(map(relpath, items)).encode("utf-8")
        items.sort(key=relpath)
    except UnicodeEncodeError:
        items.sort(key=lambda item: os.fsencode(relpath(item)))


def _hashed_tree(manifest: list[DirManifestEntry], found_dirs: set[str]) -> listing.HashedDirectory:
    """The listing of a tree, hashed: ``manifest`` in listing order, and every directory in it."""
    # A deepest empty directory holds no stored file and no other directory.
    file_dirs = {posixpath.dirname(entry["relpath"]) for entry in manifest}
    has_child = {posixpath.dirname(directory) for directory in found_dirs}
    empty_dirs = sorted(
        found_dirs - file_dirs - has_child, key=lambda relpath: os.fsencode(relpath) + b"/"
    )
    members = listing.DirListing(files=manifest, empty_dirs=empty_dirs)
    data = listing.encode(members)
    return listing.HashedDirectory(
        record=listing.record_of(members, data), listing=members, data=data
    )


def _keeps_every_member(relpath: str, is_dir: bool) -> bool:
    """The ``ignore.MemberFilter`` that leaves out no member."""
    del relpath, is_dir
    return False


def _replaced(
    replaced: frozenset[str], ignored: ignore.MemberFilter | None, relpath: str, is_dir: bool
) -> bool:
    """The ``ignore.MemberFilter`` that leaves out each entry at a relpath of ``replaced``, which
    a write of the run lands at (``View.writes_inside``), and each ``ignored`` names."""
    return relpath in replaced or (ignored is not None and ignored(relpath, is_dir))


def filter_listing(
    members: listing.DirListing, ignored: ignore.MemberFilter
) -> listing.HashedDirectory:
    """The directory ``hash_directory(path, ignored=ignored)`` gives the tree ``members`` lists.

    For a directory input whose hash comes from a record instead of a walk: a tracked
    directory's whole listing, when the input is not in the workspace. An entry is left out
    when ``ignored`` names it or a directory above it (``ignore.member_ignored``), which is what
    the walk decides by never entering an ignored directory, and the directories come from the
    listing's files and empty directories, which name every directory the hashed tree held. So
    for the tree ``hash_directory`` listed as ``members``, both give one listing and one hash.
    """
    manifest = [
        entry
        for entry in members["files"]
        if not ignore.member_ignored(ignored, entry["relpath"], is_dir=False)
    ]
    found_dirs = {
        directory
        for directory in _restored_dirs(members)
        if not ignore.member_ignored(ignored, directory, is_dir=True)
    }
    return _hashed_tree(manifest, found_dirs)


_VALID_HASH_CHARS = frozenset("0123456789abcdef")


def is_valid_hash(value: object) -> bool:
    """Whether ``value`` is a cache key: an xxhash64 digest, 16 lowercase hex characters."""
    return (
        isinstance(value, str)
        and len(value) == XXHASH64_HEX_LENGTH
        and all(c in _VALID_HASH_CHARS for c in value)
    )


def get_cache_path(cache_dir: pathlib.Path, file_hash: str) -> pathlib.Path:
    """Get cache path for a hash (XX/XXXX... structure)."""
    if len(file_hash) != XXHASH64_HEX_LENGTH:
        raise exceptions.SecurityValidationError(
            f"Hash must be exactly {XXHASH64_HEX_LENGTH} characters, got {len(file_hash)}"
        )
    # Prevents path traversal via malicious hashes
    if not is_valid_hash(file_hash):
        raise exceptions.SecurityValidationError(f"Hash contains invalid characters: {file_hash!r}")
    return cache_dir / file_hash[:2] / file_hash[2:]


# The errnos for which pathlib treats an object as absent. Other errors, such as EACCES, must
# remain visible to the caller because a cache object may exist but be unusable.
_ABSENT_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP})


def _is_cache_object_path(
    path: pathlib.Path, *, directory: bool = False, any_bytes: bool = False
) -> bool:
    """Whether a resolver may treat a cache file or tree root as present. A cache file that
    something outside Pivot wrote to, and that holds other bytes than its key, is not
    (``_holds``), unless ``any_bytes`` is set."""
    try:
        if directory or any_bytes:
            wanted = stat.S_ISDIR if directory else stat.S_ISREG
            return wanted(disk.DISK.lstat(path).st_mode)
        return _holds(path, path.parent.name + path.name)
    except OSError as e:
        if e.errno in _ABSENT_ERRNOS:
            return False
        raise


def is_damaged_object(cache_path: pathlib.Path) -> bool:
    """Whether a regular file stands at ``cache_path`` that holds other bytes than its key, since
    something outside Pivot wrote to it: a store or a download puts the right one in its place.
    A path that names no key is none."""
    key = cache_path.parent.name + cache_path.name
    if not is_valid_hash(key):
        return False
    try:
        return stat.S_ISREG(disk.DISK.look(cache_path).mode) and not _holds(cache_path, key)
    except OSError:
        return False


def _takes_a_download(cache_path: pathlib.Path) -> bool:
    """Whether a download publishes its object at ``cache_path``: nothing stands there, or a
    changed object, which it replaces (``publish_cache_object``)."""
    return not disk.DISK.lexists(cache_path) or is_damaged_object(cache_path)


def _holds(path: str | os.PathLike[str], key: str) -> bool:
    """Whether the regular file at ``path`` still is the content ``key`` that Pivot stored there:
    nothing wrote to it since (``written_since``), or a read of it gives that hash. A file that
    holds other bytes is named in a warning, once. An ``OSError`` of the look is raised."""
    looked = disk.DISK.look(path)
    if not stat.S_ISREG(looked.mode):
        return False
    if looked.unwritten:
        return True
    found = disk.DISK.stat(pathlib.Path(path))
    try:
        # A hash is kept only where each later write gives the file another change time
        if outlast_change(found):
            now = _hash_at(os.fspath(path), found.st_ctime_ns, found.st_ino)
        else:
            now = hash_file(pathlib.Path(path))[0]
    except PermissionError:
        return True  # As before: whoever needs its bytes meets the refusal, and names it
    if now == key:
        return True
    read_warnings.warn_once(
        logger,
        path,
        found.st_mtime_ns,
        f"Cache file {path} was changed outside Pivot, for example through an output that links "
        + "to it: it holds other bytes than its name says. Pivot doesn't use it. It puts the right "
        + "file in its place when a stage makes it again, or a pull brings it.",
    )
    return False


@functools.lru_cache(maxsize=65536)
def _hash_at(path: str, changed_ns: int, inode: int) -> str:
    """The hash of the cache file at ``path``, read once while it keeps its change time."""
    del changed_ns, inode
    return hash_file(pathlib.Path(path))[0]


def has_cache_object(cache_dir: pathlib.Path, file_hash: str, *, notice: bool = True) -> bool:
    """Whether ``resolve_cache_object_path`` finds the file object ``file_hash``."""
    return (
        _is_stored(cache_dir, file_hash)
        or resolve_cache_object_path(cache_dir, file_hash, notice=notice) is not None
    )


def _is_stored(cache_dir: pathlib.Path, file_hash: str) -> bool:
    """Whether this cache holds the file object ``file_hash`` with nothing written to it since: the
    usual answer for each file of a directory, given without building a ``pathlib.Path``."""
    if not is_valid_hash(file_hash):
        return False
    try:
        looked = disk.DISK.look(f"{os.fspath(cache_dir)}/{file_hash[:2]}/{file_hash[2:]}")
    except OSError:
        return False
    return looked.unwritten and stat.S_ISREG(looked.mode)


def resolve_cache_object_path(
    cache_dir: pathlib.Path,
    file_hash: str,
    *,
    directory: bool = False,
    notice: bool = True,
    any_bytes: bool = False,
) -> pathlib.Path | None:
    """Return a cache object from the configured or legacy state directory.

    Cache writes still use ``get_cache_path``. This resolver is only for reads, so a configured
    state directory never recreates legacy cache paths while it reads migration-era objects. An
    object found only in the legacy directory reports it once (``report_legacy_state_dir``),
    unless ``notice`` is off: a read for a stage the command does not run says nothing.
    ``any_bytes`` also finds an object that something outside Pivot changed: for a caller that
    hashes the bytes it reads, and refuses wrong ones in its own words.
    """
    cache_path = get_cache_path(cache_dir, file_hash)
    if _is_cache_object_path(cache_path, directory=directory, any_bytes=any_bytes):
        return cache_path
    other_files_dir = state_dir_mod.other_cache_files_dir_for(cache_dir)
    if other_files_dir is None:
        return None
    other_path = get_cache_path(other_files_dir, file_hash)
    if not _is_cache_object_path(other_path, directory=directory, any_bytes=any_bytes):
        return None
    if notice:
        state_dir_mod.report_legacy_state_dir(cache_dir.parent.parent)
    return other_path


def resolve_cache_tree_path(cache_dir: pathlib.Path, directory_hash: str) -> pathlib.Path | None:
    """Return a whole-directory symlink tree from either state directory."""
    tree = tree_path(cache_dir, directory_hash)
    if _is_cache_object_path(tree, directory=True):
        return tree
    other_state_dir = state_dir_mod.other_state_dir_for(cache_dir.parent.parent)
    if other_state_dir is None:
        return None
    other_tree = get_cache_path(other_state_dir / "cache" / "trees", directory_hash)
    if not _is_cache_object_path(other_tree, directory=True):
        return None
    state_dir_mod.report_legacy_state_dir(cache_dir.parent.parent)
    return other_tree


def tree_root(cache_dir: pathlib.Path) -> pathlib.Path:
    """The directory holding whole-directory trees beside this object root."""
    return cache_dir.parent / "trees"


def tree_path(cache_dir: pathlib.Path, directory_hash: str) -> pathlib.Path:
    """Where the whole-directory SYMLINK tree of a directory lives: ``<cache root>/trees/XX/
    YYYY...``. The object at the directory's hash under ``cache_dir`` is its listing."""
    return get_cache_path(tree_root(cache_dir), directory_hash)


def cached_listing(
    cache_dir: pathlib.Path,
    record: DirHash,
    *,
    published: Published | None,
    recorded_by: str = listing.LOCK_OR_PVT_RECORDS,
) -> listing.DirListing | None:
    """Return a directory listing from the configured cache or the legacy cache fallback, as
    the run's downloads leave the cache (``published``, ``listing.read``: a listing only a
    download publishes is read from the model; None outside a decision). Hash, count and size
    refusals name ``recorded_by`` (``listing.read``)."""
    try:
        return listing.read(
            None,
            record,
            cache_dir,
            view=disk.DISK,
            published=published,
            recorded_by=recorded_by,
        )
    except exceptions.ListingMissingError:
        other_files_dir = state_dir_mod.other_cache_files_dir_for(cache_dir)
        if other_files_dir is None:
            return None
        try:
            members = listing.read(
                None,
                record,
                other_files_dir,
                view=disk.DISK,
                published=published,
                recorded_by=recorded_by,
            )
        except exceptions.ListingMissingError:
            return None
        state_dir_mod.report_legacy_state_dir(cache_dir.parent.parent)
        return members


def _stale_restore_temps(
    parent_dir: pathlib.Path, view: state_dir_mod.View
) -> Iterator[pathlib.Path]:
    """Each restore temporary in ``parent_dir`` older than ``_RESTORE_TEMP_MAX_AGE``, as reads
    through ``view`` tell, in its listing's order (``View.entries``): a directory by its mtime, a
    regular file by its ctime, nothing else. An entry whose stat fails is passed over, and so is
    a directory no file stands at (``state_dir.NO_FILE_ERRNO``); any other error of its listing
    is raised. An entry a restore of the run writes there is a fresh one."""
    cutoff = time.time() - _RESTORE_TEMP_MAX_AGE
    try:
        listed = view.entries(parent_dir)
    except OSError as error:
        if error.errno in state_dir_mod.NO_FILE_ERRNO:
            return
        raise
    for name, kind in listed:
        if kind not in (stat.S_IFDIR, stat.S_IFREG) or not is_restore_staging_name(name):
            continue
        path = parent_dir / name
        try:
            found = view.lstat(path)
        except OSError as e:
            logger.debug(f"Failed to clean up temp {path}: {e}")
            continue
        if (found.st_mtime if kind == stat.S_IFDIR else found.st_ctime) < cutoff:
            yield path


def _cleanup_stale_restore_temps(parent_dir: pathlib.Path) -> None:
    """Remove stale restore temporaries (staged replacements) older than max age
    (``_stale_restore_temps``), passing over each removal that fails. A prediction foresees the
    entries those removals delete and the chmods they make (``_stale_cleanup_foreseen``).

    It takes no lock, so it never removes a backup (``_BACKUP_TEMP_PREFIX``): a backup is the
    directory (or, for a restore, any entry) a restore or a stage write renamed aside, which keeps
    its own old mtime and may still be under that command's check. Only a command holding the
    same path's restore lock removes a backup a killed one left, once it is checked: the next
    directory restore of the path considers every one (``_cleanup_fresh_restore_orphans``), and
    the next stage write of the path the one at ``_locked_backup_path``.
    """
    for stale in _stale_restore_temps(parent_dir, disk.DISK):
        logger.debug(f"Cleaning up stale temp: {stale}")
        try:
            removal.clear_path(stale)
        except OSError as e:
            logger.debug(f"Failed to clean up temp {stale}: {e}")


def _stale_cleanup_foreseen(
    directory: pathlib.Path, view: workspace_mod.Foreseen
) -> list[pathlib.Path]:
    """Each entry the run's removal of the stale restore temporaries in ``directory`` deletes
    (``_cleanup_stale_restore_temps``), in its order, as reads through ``view`` tell
    (``removal.clear_problem``), with each owner write bit it sets recorded in ``view``: that
    removal passes over every error, so it refuses nothing, but the run keeps what each of its
    unlinks, rmdirs and chmods did. The caller records the deletions where the run makes them
    (``restore_problem``), since ``view`` may be a trial (``workspace.Foreseen.trial``), whose
    record of removals is the view's it was made from. A directory this process cannot list is
    the directory restore's own refusal (``restore_problem``)."""
    removed = list[pathlib.Path]()
    if not state_dir_mod.is_dir_lenient(view, directory) or not view.access(directory, os.R_OK):
        return removed
    for stale in _stale_restore_temps(directory, view):
        with contextlib.suppress(OSError):
            _ = removal.clear_problem(stale, view, removed)
    return removed


def _fresh_restore_orphans(
    path: pathlib.Path, token: str, view: state_dir_mod.View
) -> Iterator[tuple[pathlib.Path, bool]]:
    """Each temporary a killed restore or stage write of ``path`` (with its restore ``token``)
    left beside it, as ``view`` lists its directory (``View.entries``), in that order, with
    whether it is a backup: the entry such a command renamed aside, which may hold a user
    file."""
    restore_prefix = f"{_RESTORE_TEMP_PREFIX}{token}."
    backup_prefix = f"{_BACKUP_TEMP_PREFIX}{token}."
    directory = path.parent
    for name, _ in view.entries(directory):
        if name.startswith(backup_prefix):
            yield directory / name, True
        elif name.startswith(restore_prefix):
            yield directory / name, False


def _cleanup_fresh_restore_orphans(
    path: pathlib.Path,
    token: str,
    before_swap: Callable[[pathlib.Path], None] | None = None,
) -> None:
    """Remove fresh temporaries from a killed restore or stage write under ``path``'s restore lock.

    A backup is the old entry a killed directory restore or stage write had renamed aside; each is
    checked before it is removed (``_remove_backup_left``). A prediction foresees it
    (``_cleanup_problem``).
    """
    for orphan, backup in _fresh_restore_orphans(path, token, disk.DISK):
        if backup:
            _ = _remove_backup_left(orphan, before_swap)
        else:
            removal.clear_path(orphan)


def _backup_refusal(
    backup: pathlib.Path, check: Callable[[pathlib.Path], None] | None
) -> exceptions.OutputOwnershipError | None:
    """The refusal ``check`` (the swap check the pending command would run) gives the backup a
    killed restore or stage write left at ``backup``, where it holds a user file, else None."""
    if check is None:
        return None
    try:
        check(backup)
    except exceptions.OutputOwnershipError as error:
        return error
    return None


def _remove_backup_left(backup: pathlib.Path, check: Callable[[pathlib.Path], None] | None) -> bool:
    """Remove the backup a killed restore or stage write left, once ``check`` proves that it holds
    no user file (``_backup_refusal``); return whether it is gone.

    A refusal keeps the backup and warns with the refusal, which names the user file. A
    prediction keeps it without the warning: a tracked restore's plan reads the backup before its
    run keeps it, and only the run reports what it kept.
    """
    refusal = _backup_refusal(backup, check)
    if refusal is not None:
        logger.warning("Keeping interrupted restore backup %s: %s", backup, refusal)
        return False
    removal.clear_path(backup)
    return True


def _get_symlink_cache_hash(path: pathlib.Path, cache_dir: pathlib.Path) -> str | None:
    """Extract a hash from a symlink into this configured or legacy cache.

    For a caller that checks one path, the configured cache root is resolved once. A caller that
    checks many links resolves it once and calls ``_symlink_cache_key`` directly.
    """
    if not path.is_symlink():
        return None
    try:
        cache_root = resolve_cache_root(cache_dir)
    except OSError:  # a relative cache_dir under a working directory that is gone
        return None
    if (key := _symlink_cache_key(path, cache_root, disk.DISK)) is not None:
        return key
    other_files_dir = state_dir_mod.other_cache_files_dir_for(cache_dir)
    if other_files_dir is None:
        return None
    try:
        other_root = resolve_cache_root(other_files_dir)
    except OSError:
        return None
    key = _symlink_cache_key(path, other_root, disk.DISK)
    if key is not None:
        state_dir_mod.report_legacy_state_dir(cache_dir.parent.parent)
    return key


# link() errors on filesystems without hard links: vfat, exFAT, many SMB and FUSE mounts
# (EPERM, ENOTSUP), and FUSE mounts without a link handler on Linux before 6.15 (ENOSYS).
_NO_HARDLINK_ERRNO = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


def publish_cache_object(
    staged: str | os.PathLike[str], cache_path: str | os.PathLike[str]
) -> bool:
    """Publish the complete file ``staged`` as the cache object ``cache_path`` unless an object
    is already published there; return whether ``staged`` was published.

    Objects are content-addressed, so one already there holds the same bytes, and only one that
    something outside Pivot changed is replaced (``is_damaged_object``). Another is never
    replaced: a checkout hardlinking it has looked ``cache_path`` up and is about to link the
    inode it found, and Linux refuses that link with ENOENT once a rename over ``cache_path``
    has taken the inode's last name, though the name itself never went missing. A symlink
    checkout reads the object's executable bit through the name, so replacing it with a copy
    of another mode would change that checkout's file. link() publishes without replacing.
    The caller removes ``staged`` afterwards.
    """
    try:
        os.link(staged, cache_path)
    except FileExistsError:
        if not is_damaged_object(pathlib.Path(cache_path)):
            return False
        os.replace(staged, cache_path)
    except OSError as exc:
        if exc.errno not in _NO_HARDLINK_ERRNO:
            raise
        # No hard links here, so nothing can be hardlinking the object either:
        # rename unless another process already published it.
        if os.path.exists(cache_path) and not is_damaged_object(pathlib.Path(cache_path)):
            return False
        os.replace(staged, cache_path)
    return True


type SizeReader = Callable[[list[str]], Mapping[str, int | None]]
"""Read object sizes from the remote, with None for an absent object (``status._object_sizes``)."""


type ObjectReader = Callable[[str], bytes | None]
"""Read one object's whole bytes from the remote, None where the read fails
(``status._object_bytes``)."""

_published_serials = itertools.count()


@dataclasses.dataclass(slots=True)
class Published:
    """What the run's downloads put into the cache at ``cache_dir`` (the object root) before the
    reads a prediction foresees: the run's read of a remote run-cache row downloads every
    listing the row names that neither the configured nor the legacy cache holds, then, where
    every listing came and checks and the remote holds the rest, every other such object, each
    transfer apart, so a miss keeps what did transfer (``run_cache.fetch_row``); and the
    coordinator records, for a stage whose restore from that row succeeded, each object the read
    downloaded in the project's remote index (``settle.RowReads.fetched_writes``). The run's read
    of a lock an older pivot wrote stores each listing that lock holds inline the same way
    (``lock.StageLock.read``).

    A walk's row reader writes it (``status._WalkRows``): at each row read, what the run's read of
    that row downloads (``add_row``), and the index entries once the stage's step succeeded
    (``add_index``); the walk's read of a lock an older pivot wrote adds each listing that lock
    holds inline whose object the run's read stores, after that store's own checks: none the
    cache already holds, and none whose staging fails (``lock._foresee_store``, ``add_row``); a
    later walk of the command writes a kept stage's where it reaches that stage
    (``status._Walk.decide``). Each read of it is a presence, hash, listing or byte read the run
    makes of the cache at that point (``holds``, ``link_key``, ``linked_bytes``, ``sizes_of``),
    or the index read (``remote_hashes``, ``reads.unavailable``), so a later stage reads what an
    earlier one's download or lock read leaves, as the run reads it where it settles the earlier
    stage first: for the later one's ancestors, and for every stage with one worker. The run's is
    empty, and then every read gives the cache's own answer."""

    cache_dir: pathlib.Path | None
    read_sizes: SizeReader | None = None
    """The walk's remote size read, for an object no listing sizes; None where it reads no
    remote."""
    read_object: ObjectReader | None = None
    """The walk's remote read of one object's bytes, for a ``.pvt`` that is a symlink to an
    object a download publishes (``linked_bytes``); None where it reads no remote."""
    objects: set[str] = dataclasses.field(default_factory=set[str])
    """Each object a row read downloads into the cache. A download publishes it where nothing
    stands at its path in the cache, or in place of a changed object, and keeps anything else
    that stands there (``publish_cache_object``)."""
    listings: dict[str, listing.DirListing] = dataclasses.field(
        default_factory=dict[str, listing.DirListing]
    )
    """The listing of each directory such a row's read downloaded, or such a lock read stored, by
    directory hash."""
    remote_hashes: dict[tuple[str, str], set[str]] = dataclasses.field(
        default_factory=dict[tuple[str, str], set[str]]
    )
    """By remote name and URL, each object a restore from that remote's row downloaded."""
    _root: CacheRoot | None = dataclasses.field(init=False, default=None)
    serial: int = dataclasses.field(
        init=False, compare=False, repr=False, default_factory=lambda: next(_published_serials)
    )
    """A number no other model of this process has: with ``changes``, it names the state a
    view's kept answers rest on (``workspace.Foreseen.answers``)."""
    changes: int = dataclasses.field(init=False, compare=False, repr=False, default=0)
    """How many times ``add_row`` and ``add_index`` changed the model."""

    def copy(self) -> Published:
        """A model of its own that starts from this one, the same remote reads beside it, which
        nothing either one adds later joins (``lock.ForeseenStores.copy``)."""
        return dataclasses.replace(
            self,
            objects=set(self.objects),
            listings=dict(self.listings),
            remote_hashes={remote: set(hashes) for remote, hashes in self.remote_hashes.items()},
        )

    def add_row(
        self,
        objects: Iterable[str],
        listings: Mapping[str, listing.DirListing],
    ) -> None:
        """Count the ``objects`` and directory ``listings`` (by directory hash) the run puts into
        the cache at this point: a row's downloads, or the inline listings of a lock an older
        pivot wrote, which its read stores."""
        self.objects.update(itertools.chain(objects, listings))
        self.listings.update(listings)
        self.changes += 1

    def add_index(self, entries: RemoteHashes) -> None:
        """Count the remote index entries a restore from a remote's row records (``entries``)."""
        self.remote_hashes.setdefault((entries["name"], entries["url"]), set[str]()).update(
            entries["hashes"]
        )
        self.changes += 1

    def holds(self, content_hash: str, *, notice: bool = False) -> bool:
        """Whether the cache holds the object ``content_hash`` once the run's downloads ran: it
        holds it now (``resolve_cache_object_path``, with ``notice``), or a download publishes it
        (``_takes_a_download``)."""
        cache_dir = self.cache_dir
        return cache_dir is not None and (
            has_cache_object(cache_dir, content_hash, notice=notice)
            or (
                content_hash in self.objects
                and _takes_a_download(get_cache_path(cache_dir, content_hash))
            )
        )

    def _download_publishes(self, key: str) -> bool:
        """Whether a download publishes the object ``key`` where the cache lacks it now: a
        download fetches it (``objects``), neither the configured nor the legacy cache holds it,
        and it can take its path (``_takes_a_download``)."""
        cache_dir = self.cache_dir
        return (
            cache_dir is not None
            and key in self.objects
            and not has_cache_object(cache_dir, key, notice=False)
            and _takes_a_download(get_cache_path(cache_dir, key))
        )

    def link_key(self, path: str | os.PathLike[str], view: state_dir_mod.View) -> str | None:
        """The object the symlink ``path`` names in the configured cache, read through ``view``
        (``_symlink_cache_key``), where a download publishes it there (``_download_publishes``).
        The link is then that object's file once the run's downloads ran, as
        ``_cache_object_key`` finds it; else None, the run's own answer, also for a link whose
        resolution meets an entry the run's earlier writes remove, which dangles once they ran."""
        cache_dir = self.cache_dir
        if cache_dir is None or not self.objects:
            return None
        if self._root is None:
            self._root = resolve_cache_root(cache_dir)
        key = _symlink_cache_key(path, self._root, view)
        return key if key is not None and self._download_publishes(key) else None

    def linked_bytes(self, path: str | os.PathLike[str], view: state_dir_mod.View) -> bytes | None:
        """The bytes the run reads through the symlink ``path`` once its downloads ran, where it
        names an object a download publishes (``link_key``, through ``view``, so no byte is read
        past an entry the run's earlier writes remove), read from the remote (``read_object``);
        else None, as ``object_bytes`` gives."""
        key = self.link_key(path, view)
        return None if key is None or self.read_object is None else self.read_object(key)

    def object_bytes(self, key: str) -> bytes | None:
        """The bytes of the object ``key`` once the run's downloads ran, where a download
        publishes it and the cache lacks it now (``_download_publishes``): read from the remote
        (``read_object``); None where no download publishes it, the cache holds it (read it
        there), the walk reads no remote, or the read fails."""
        if self.read_object is None or not self._download_publishes(key):
            return None
        return self.read_object(key)

    def file_bytes(self, key: str) -> bytes:
        """The bytes of the object ``key`` once the run's downloads ran: those a download
        publishes (``object_bytes``), those of a listing a lock read stores (``listings``), else
        the cache's own object: what a read of a file a restore of the run checks out of the cache
        reads (``workspace.Foreseen.restore``).

        Raises:
            OSError: None gives them: ``FileNotFoundError`` where the cache lacks the object.
        """
        published = self.object_bytes(key)
        if published is not None:
            return published
        if key in self.listings:
            return listing.encode(self.listings[key])
        cache_dir = self.cache_dir
        path = None if cache_dir is None else resolve_cache_object_path(cache_dir, key)
        if path is None:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), key)
        return workspace_mod.read_bytes(disk.DISK, path, None)

    def file_size(self, key: str) -> int:
        """The byte size of cache object ``key`` once the run's downloads ran: the cache's own
        object's size, else ``sizes_of``; 0 where neither gives it."""
        cache_dir = self.cache_dir
        path = None if cache_dir is None else resolve_cache_object_path(cache_dir, key)
        if path is not None:
            with contextlib.suppress(OSError):
                return disk.DISK.stat(path).st_size
        return self.sizes_of([key], None).get(key, 0)

    def sizes_of(
        self, keys: Collection[str], listed: Callable[[], listing.DirListing | None] | None
    ) -> dict[str, int]:
        """The size of each of ``keys``, objects a download publishes: the one a listing records,
        one a row's read downloaded, else the one ``listed`` reads (the listing an output check
        compares with, read only where needed); a listing object a row's read downloads or a
        lock read stores, its bytes' length; else the remote's (``read_sizes``); a key none gives
        is left out. A row records no size for a file output or a read. Sizes are read here, as a
        hash asks for them; nothing keeps them."""
        wanted = set(keys)
        found = dict[str, int]()
        for members in self.listings.values():
            found.update(_sizes_in(members, wanted.difference(found)))
        if listed is not None and len(found) < len(wanted):
            members = listed()
            if members is not None:
                found.update(_sizes_in(members, wanted.difference(found)))
        for key in wanted.difference(found).intersection(self.listings):
            found[key] = len(listing.encode(self.listings[key]))
        rest = sorted(wanted.difference(found))
        if rest and self.read_sizes is not None:
            sized = self.read_sizes(rest)
            found.update((key, size) for key, size in sized.items() if size is not None)
        return found


def _sizes_in(members: listing.DirListing, keys: Collection[str]) -> dict[str, int]:
    """The size ``members`` records for each of ``keys`` it lists."""
    return {entry["hash"]: entry["size"] for entry in members["files"] if entry["hash"] in keys}


# Every temporary entry pivot makes in a cache prefix directory carries this prefix.
_CACHE_TEMP_PREFIX = ".pivot_tmp_"
# Taken shared by every process while its temporary entries exist in the prefix directory, and
# exclusive by the sweep. Never a cache key (cache scans skip it), and never deleted.
_PREFIX_LOCK = ".pivot_cache.lock"
# The sweep of one prefix directory runs at most this often; the lock file's mtime records it.
_CACHE_SWEEP_INTERVAL = 3600
# Opening or creating a lock fails this way in a cache directory this user cannot write.
_CANNOT_WRITE_ERRNO = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _open_cache_lock(path: pathlib.Path, *, dir_fd: int | None = None) -> int:
    """Open the lock file at ``path`` in a cache directory, creating it if needed. With
    ``dir_fd``, ``path`` is a name in the directory open as ``dir_fd``, not a path.

    A cache directory can be shared by several users. The file is created writable by exactly
    those who can write its directory (they could delete it anyway), so each of them can take
    an exclusive lock on it, which NFS allows only on a file opened for writing. A lock file
    this user cannot write is opened read-only: a local filesystem locks it all the same. A new
    lock file's mtime is the epoch: its directory has never been swept.
    """
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644, dir_fd=dir_fd)
    except FileExistsError:
        try:
            return os.open(path, os.O_RDWR, dir_fd=dir_fd)
        except PermissionError:
            return os.open(path, os.O_RDONLY, dir_fd=dir_fd)
    with contextlib.suppress(OSError):
        directory = os.fstat(dir_fd) if dir_fd is not None else path.parent.stat()
        os.fchmod(fd, 0o444 | (directory.st_mode & 0o222))
    with contextlib.suppress(OSError):
        os.utime(fd, (0, 0))
    return fd


def _swept(name: str, read_stat: Callable[[], os.stat_result], cutoff: float) -> bool:
    """Whether the sweep of a prefix directory removes its entry ``name``, whose status
    ``read_stat`` reads without following a symlink: each of pivot's own temporaries, whose
    owner, once the sweep holds the directory's lock exclusively, is dead; and an older pivot's
    (``tmp*.tmp`` files, ``.pivot_download_*``), made without the lock, once untouched since
    ``cutoff``, as a write in progress keeps its ctime current."""
    if name.startswith(_CACHE_TEMP_PREFIX):
        return True
    if (name.startswith("tmp") and name.endswith(".tmp")) or name.startswith(".pivot_download_"):
        # An older pivot renames its temporary file away once its copy is complete.
        return read_stat().st_ctime < cutoff
    return False


def _sweep_cache_temps(prefix_dir: pathlib.Path) -> None:
    """Remove the temporary entries killed processes left in prefix_dir (``_swept``).

    The caller holds prefix_dir's lock exclusively. An entry the sweep cannot remove (another
    user's) is reported and left.
    """
    cutoff = time.time() - _CACHE_SWEEP_INTERVAL
    for entry in os.scandir(prefix_dir):
        try:
            if _swept(entry.name, functools.partial(entry.stat, follow_symlinks=False), cutoff):
                removal.clear_path(pathlib.Path(entry.path))
        except FileNotFoundError:
            continue
        except OSError as e:
            logger.warning(
                "Cannot remove %s, a temporary entry a killed pivot left in the cache (%s); "
                + "remove it by hand",
                entry.path,
                e,
            )


def _sweep_writable(prefix_dir: pathlib.Path, view: workspace_mod.Foreseen) -> OSError | None:
    """Record in ``view`` each entry the sweep of ``prefix_dir`` removes and each owner write bit
    its removals set (``_sweep_cache_temps``), as reads through it tell
    (``removal.clear_problem``): the sweep passes over every error, so it refuses nothing, but
    the run keeps what each removal did. The caller found the sweep's exclusive lock free
    (``_sweep_lock_free``) on a prefix lock untouched for ``_CACHE_SWEEP_INTERVAL``, or no lock,
    which the run makes and no process holds yet, on a filesystem that takes ``flock()``
    (``artifact_lock.flock_refused``), so no live process holds it shared, and the sweep removes
    every one of pivot's own temporaries, whatever its age, as the run's does (``_swept``). The
    directory is listed as the run's earlier writes leave it (``View.listdir``); returns the
    error that listing meets, which the sweep raises."""
    cutoff = time.time() - _CACHE_SWEEP_INTERVAL
    try:
        names = view.listdir(prefix_dir)
    except OSError as error:
        return error
    for name in names:
        path = prefix_dir / name
        try:
            stale = view.lexists(path) and _swept(name, functools.partial(view.lstat, path), cutoff)
        except OSError:
            continue
        if stale:
            removed = list[pathlib.Path]()
            with contextlib.suppress(OSError):
                _ = removal.clear_problem(path, view, removed)
            view.remove(removed)
    return None


def _sweep_lock_free(lock_path: pathlib.Path, view: workspace_mod.Foreseen) -> bool:
    """Whether the sweep's exclusive lock of the prefix lock at ``lock_path``, which stands, is
    taken, as reads through ``view`` tell. Where the inode its open reaches stands on the disk
    (``Foreseen.landing``: the lock itself where the run's earlier writes leave its way
    untouched, a hard link's object, the cache's own entry a restored symlink names), the run's
    own try on it (``artifact_lock.exclusive_try``) decides: the filesystem's refusal skips the
    sweep, as NFS refuses an exclusive lock on a file open read-only, and so does another
    process's lock where those writes leave the lock untouched (``Foreseen.untouched``), while no
    other process holds a lock the run's restore leads to. Where the open ends at an entry only
    the record holds, the sweep runs unless its filesystem refuses ``flock()``
    (``artifact_lock.flock_refused``)."""
    landing = view.landing(lock_path)
    if landing is None:
        return artifact_lock.flock_refused(lock_path, view) is None
    error = artifact_lock.exclusive_try(landing)
    if error is None:
        return True
    return error.errno in artifact_lock.HELD_ERRNO and not view.untouched(lock_path)


@contextlib.contextmanager
def _staging_in(prefix_dir: pathlib.Path, *, made: bool = False) -> Generator[None]:
    """Hold prefix_dir's lock shared, so this process's temporary entries there survive the
    sweep, after sweeping when no other process holds the lock and the last sweep is older than
    ``_CACHE_SWEEP_INTERVAL``. With ``made``, the caller made ``prefix_dir`` (``config.make_dirs``)
    just before: an open of the lock that finds it gone, which another process removed after this
    run made it, makes it again and opens once more (``config.again_in_made_dir``).

    The exclusive lock is only tried, never waited for; a lock the filesystem refuses (NFS on a
    read-only file, or a filesystem that refuses flock() outright) only skips the sweep. Where
    flock() is refused outright the shared lock is skipped too, so this process's temporary
    entries are protected only from processes that are refused as well; a host whose locks do
    work can still sweep them (storage/AGENTS.md).
    The kernel drops a killed process's lock with its file descriptors. Converting the exclusive
    lock to shared may release it first; this process has made no temporary entry yet.
    """
    lock_path = prefix_dir / _PREFIX_LOCK
    fd = (
        config.again_in_made_dir(prefix_dir, functools.partial(_open_cache_lock, lock_path))
        if made
        else _open_cache_lock(lock_path)
    )
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            pass
        else:
            if time.time() - os.fstat(fd).st_mtime >= _CACHE_SWEEP_INTERVAL:
                _sweep_cache_temps(prefix_dir)
                with contextlib.suppress(OSError):
                    os.utime(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
        except OSError as e:
            if e.errno not in artifact_lock.NO_FLOCK_ERRNO:
                raise
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def staged_cache_file(cache_path: pathlib.Path) -> Generator[pathlib.Path]:
    """An empty temporary file beside cache object ``cache_path`` to publish it from
    (``publish_cache_object``), removed on exit. A killed process's is swept (``_staging_in``).
    Its prefix directory is made first, and made again where another process removed it after
    this run made it (``_staging_in``'s ``made``).
    """
    prefix_dir = cache_path.parent  # a new Path at each read
    config.make_dirs(prefix_dir)
    with _staging_in(prefix_dir, made=True):
        fd, name = tempfile.mkstemp(prefix=_CACHE_TEMP_PREFIX, dir=prefix_dir)
        os.close(fd)
        staged = pathlib.Path(name)
        try:
            yield staged
        finally:
            staged.unlink(missing_ok=True)


def staging_problem(cache_path: pathlib.Path, view: workspace_mod.Foreseen) -> OSError | None:
    """The error ``staged_cache_file(cache_path)`` meets before its file holds anything, as reads
    through ``view``, a prediction's, tell, or None: making the prefix directory
    (``config.make_dirs``, which ``state_dir.made_dirs_problem`` foresees); opening its lock
    (``_open_cache_lock``), made where none is, symlinks followed, read-only where this user
    cannot write it, in the kernel's order: the walk to it, a directory or a socket there, a
    read-only filesystem, then this user's access; where the lock records no sweep within
    ``_CACHE_SWEEP_INTERVAL`` (a new one records none) and the sweep's exclusive lock is taken
    (``_sweep_lock_free`` where a lock stands, ``artifact_lock.flock_refused`` where none does),
    the sweep's read of the directory and its removals, each entry it deletes and each write bit
    it sets joining ``view`` (``_sweep_writable``), as the run keeps them; then the temporary
    file, named by the directory, as its own name is random. A download into the cache stages
    each object it brings so (``remote.keys.atomic_download``), and a prediction, which downloads
    nothing, ends where and as the download ends. What only the attempt tells (a full disk, an
    I/O error, a lock another process takes or lets go after this read, a lock that turns an hour
    old after it) is the download's alone."""
    prefix_dir = cache_path.parent
    problem = state_dir_mod.made_dirs_problem(prefix_dir, view) or _staging_in_problem(
        prefix_dir, view
    )
    if problem is not None:
        return problem
    number = state_dir_mod.creation_errno(prefix_dir, view)
    return None if number is None else state_dir_mod.os_error(number, prefix_dir)


def _staging_in_problem(prefix_dir: pathlib.Path, view: workspace_mod.Foreseen) -> OSError | None:
    """The error ``_staging_in(prefix_dir)`` meets before it yields, as reads through ``view``, a
    prediction's, tell, or None: the open of the prefix lock (``_cache_lock_found``); where the
    lock records no sweep within ``_CACHE_SWEEP_INTERVAL`` (a new one records none) and the
    sweep's exclusive lock is taken, the sweep's read of the directory and its removals, each
    entry it deletes and each write bit it sets joining ``view`` (``_sweep_writable``), as the run
    keeps them, then the time the sweep sets on a lock that stands, where this user owns it or
    may write it, as ``os.utime`` requires: on what the lock's open reached before the sweep
    (``Foreseen.time_set``), as the run's ``os.utime`` of the descriptor it opened then lands
    whatever the sweep removes (``Foreseen.set_times``), so a later staging there finds it fresh.
    A lock that stands is tried as ``_sweep_lock_free`` says; where none stands,
    no other process holds the one the run makes, so only its filesystem's refusal of ``flock()``
    tells (``artifact_lock.flock_refused``). What only the attempt tells (a failure of the shared
    lock but the filesystem's refusal, a lock another process takes or lets go after this read)
    is the staging's alone. The error the sweep's listing of the directory meets is returned, as
    the sweep raises it."""
    lock_path = prefix_dir / _PREFIX_LOCK
    try:
        found = _cache_lock_found(lock_path, view)
        if not state_dir_mod.is_dir_lenient(view, prefix_dir):
            return None
        if found is None:
            sweeps = artifact_lock.flock_refused(lock_path, view) is None
        else:
            sweeps = time.time() - found.st_mtime >= _CACHE_SWEEP_INTERVAL and _sweep_lock_free(
                lock_path, view
            )
        if not sweeps:
            return None
        times = (
            view.time_set(lock_path)
            if found is not None
            and (found.st_uid == os.geteuid() or view.access(lock_path, os.W_OK))
            else None
        )
    except OSError as error:
        return error
    if not view.access(prefix_dir, os.R_OK):
        return state_dir_mod.os_error(errno.EACCES, prefix_dir)
    problem = _sweep_writable(prefix_dir, view)
    if problem is not None:
        return problem
    if times is not None:
        view.set_times(times)
    return None


def _cache_lock_found(
    lock_path: pathlib.Path, view: workspace_mod.Foreseen
) -> os.stat_result | None:
    """The status of the lock ``_open_cache_lock(lock_path)`` opens, symlinks followed, as reads
    through ``view``, a prediction's, tell, or None where the open makes it; raise the error the
    open meets, in the kernel's order: the walk to it, a directory or a socket there, a
    read-only filesystem, then this user's access (opened read-only where this user cannot write
    it); where no lock stands, a symlink to nothing there, then the make in its directory."""
    try:
        found = view.stat(lock_path)
    except FileNotFoundError:
        if view.lexists(lock_path):
            # A symlink to nothing: the exclusive create finds the name taken, and the open
            # through it finds nothing
            raise state_dir_mod.os_error(errno.ENOENT, lock_path) from None
        number = state_dir_mod.creation_errno(lock_path.parent, view)
        if number is not None:
            raise state_dir_mod.os_error(number, lock_path) from None
        return None
    if stat.S_ISDIR(found.st_mode):
        raise state_dir_mod.os_error(errno.EISDIR, lock_path)
    if stat.S_ISSOCK(found.st_mode):
        raise state_dir_mod.os_error(errno.ENXIO, lock_path)
    if stat.S_ISREG(found.st_mode) and view.read_only(lock_path):
        raise state_dir_mod.os_error(errno.EROFS, lock_path)
    if not view.access(lock_path, os.R_OK):
        raise state_dir_mod.os_error(errno.EACCES, lock_path)
    return found


def copy_to_cache(
    src: pathlib.Path,
    cache_path: pathlib.Path,
    *,
    executable: bool = False,
    verify: bool = False,
    hashed: os.stat_result | None = None,
) -> None:
    """Atomically copy file to cache with read-only permissions.

    ``executable`` records the source's executable bit on the cache object itself (0o555
    instead of 0o444): a HARDLINK or SYMLINK checkout has no mode of its own, so it reads
    straight through to whatever mode the cache object carries, and only COPY checkout
    re-chmods afterwards (see ``_stage_checkout``).

    The object is published with ``publish_cache_object`` and never changed afterwards, its
    mode included. An object already there is kept whatever executable bit it carries; a file
    needing the other bit is checked out as a copy, or refused where the mode order has no COPY
    (``_checkout_with_fallback``).

    ``verify`` refuses to publish a copy whose bytes do not hash to ``cache_path``'s key. A
    commit and ``pivot track`` set it: ``src`` may have changed since they hashed it, and storing
    new bytes under the old key would hand them to every project whose record names that key. The
    copy is hashed, unless it is certain that nothing wrote to the file it was read from since
    before its hash (``_is_unwritten_since``): ``hashed`` is the stat ``hash_file_through`` put in
    ``pending`` for it.

    The source is opened by ``regular_file.open_regular_file``, however it was hashed before, so
    it is read by the rule that states: what was swapped in since that is no regular file raises
    there, and nothing is published.

    Raises:
        exceptions.CacheError: ``verify`` is set and the copy does not hash to the key.
        exceptions.NotAFileError: ``src`` is a FIFO or a device (a socket's open fails, with
            ``ENXIO``).
    """
    if cache_path.exists() and not is_damaged_object(cache_path):
        return

    before_ns = _file_clock_ns()
    with staged_cache_file(cache_path) as staged:
        with open(regular_file.open_regular_file(src), "rb", buffering=0) as source:
            regular_file.copy_open_file(source, src, staged)
            just_written = os.fstat(source.fileno()).st_mtime_ns >= before_ns
            unwritten = (
                verify and hashed is not None and _is_unwritten_since(source.fileno(), src, hashed)
            )
        if verify and not unwritten:
            key = cache_path.parent.name + cache_path.name
            copied, _ = hash_file(staged)
            if copied != key:
                raise exceptions.CacheError(
                    f"{src} changed after pivot hashed it: it now hashes to {copied}, not "
                    + f"{key}. Pivot recorded nothing for it. If a process that a stage left "
                    + "behind still writes to the file, end it, then run the command again."
                )
        os.chmod(staged, 0o555 if executable else 0o444)
        if just_written:  # Else the copy's time could equal its creation, as a later write's does
            predate(staged)
        _ = publish_cache_object(staged, cache_path)


def _is_unwritten_since(descriptor: int, path: pathlib.Path, hashed: os.stat_result) -> bool:
    """Whether it is certain that nothing wrote to the file open as ``descriptor``, which was
    opened at ``path``, from just before its hash was read until now, when its bytes are copied.
    Its stat still is ``hashed``, the one from before its hash, and it is a file of which a writer
    would have been told (``_has_writer``), or ``hashed`` would not have been recorded. Never on
    tmpfs, where a write through ``mmap`` by a process that opened the file since can move no
    time."""
    table = mounts.read_mounts()
    return (
        hashed.st_dev not in table["tmpfs"]
        and mounts.device_allowed(table, hashed.st_dev, path)
        and _has_writer(descriptor, path) is False
        # Last, for a writer that moved the times only after the bytes, and is gone since.
        and is_unwritten(os.fstat(descriptor), hashed)
    )


# A link the filesystem cannot make (across devices, refused, or unsupported) falls through to
# the next checkout mode. EMLINK is not here: it is one object's limit, not the filesystem's
# (see _checkout_with_fallback).
FALLBACK_ERRNO = _NO_HARDLINK_ERRNO | {errno.EXDEV, errno.EACCES}


# The cache roots a pivot command in this process could not register its project in because
# the cache's filesystem is read-only here (``naming.register_project``), by real path, to the
# cache root as configured. Nothing is linked from them: that cache's collection, run where it
# is writable, reads only its register, so it cannot see this project's links
# (``links_refused``). A checkout copies instead when COPY is among its modes and refuses
# otherwise (``_checkout_with_fallback``). The refusal is per cache: one cache's never touches
# another, and the next registration that succeeds in that cache lifts it
# (``allow_links_from``), so a long-lived process that gains write access lifts it at its next
# naming unit there, which every path that links takes before it links.
_UNREGISTERED_ROOTS = dict[str, str]()


def unregistered_roots(cache_root: pathlib.Path, roots: Iterable[pathlib.Path]) -> dict[str, str]:
    """Each of ``roots`` (the cache root and its register root) by its real path, to
    ``cache_root``: where a project that could not register in ``cache_root`` links nothing, as
    ``refuse_links_from`` keeps it and a prediction of that registration foresees it
    (``naming.check_use``)."""
    return {os.path.realpath(root): str(cache_root) for root in roots}


def refuse_links_from(cache_root: pathlib.Path, roots: Iterable[pathlib.Path]) -> None:
    """Refuse every link into ``roots`` (the cache root and its register root) from now on in
    this process: the project could not register in ``cache_root``."""
    _UNREGISTERED_ROOTS.update(unregistered_roots(cache_root, roots))


def allow_links_from(roots: Iterable[pathlib.Path]) -> None:
    """Lift ``refuse_links_from`` for ``roots``: the project registered there."""
    if _UNREGISTERED_ROOTS:
        for root in roots:
            _ = _UNREGISTERED_ROOTS.pop(os.path.realpath(root), None)


def _refusing_cache(real: str, refused: Mapping[str, str]) -> str | None:
    """The cache root of ``refused`` (``unregistered_roots``) that holds the real path ``real``,
    or None."""
    return next(
        (
            cache_root
            for root, cache_root in refused.items()
            if real == root or real.startswith(root + os.sep)
        ),
        None,
    )


def links_refused(
    target: pathlib.Path | str,
    cache_root: CacheRoot | None = None,
    refused: Mapping[str, str] | None = None,
) -> bool:
    """Whether ``target``, a cache object or tree, is in a cache of ``refused``
    (``unregistered_roots``; None: those this process could not register its project in), so
    that no link to it may be made (``refuse_unregistered_link``). ``cache_root``, where given,
    is the resolved cache directory of the cache object ``target``, whose real path is then read
    without resolving it again (``_object_realpath``), as a restore of many files reads it."""
    refused = _UNREGISTERED_ROOTS if refused is None else refused
    if not refused:
        return False
    real = (
        disk.DISK.realpath(target)
        if cache_root is None
        else _object_realpath(pathlib.Path(target), cache_root)
    )
    return _refusing_cache(real, refused) is not None


def link_refusal(
    target: pathlib.Path | str, link: pathlib.Path, refused: Mapping[str, str]
) -> exceptions.CacheError | None:
    """The refusal to make ``link`` a link to ``target``, a cache object or tree, where
    ``target``'s real path is in a cache of ``refused`` (``unregistered_roots``), naming that
    cache as configured; else None. The one rule ``refuse_unregistered_link`` raises by, and
    each prediction of a restore foresees by with the roots its run's registration refuses."""
    if not refused:
        return None
    cache_root = _refusing_cache(disk.DISK.realpath(target), refused)
    return None if cache_root is None else unregistered_link_error(target, link, cache_root)


def refuse_unregistered_link(target: pathlib.Path | str, link: pathlib.Path) -> None:
    """Refuse to make ``link`` a link (a symlink or a hardlink) to ``target``, a cache object
    or tree, when ``target`` is in a cache this process could not register its project in
    (``link_refusal``).

    A copy is the project's own data and needs no registration; a link names the object, and
    a collection of that cache, which cannot see an unregistered project, would remove it. A
    restore or commit whose checkout modes include COPY copies instead
    (``_checkout_with_fallback``); this refuses only where COPY is not among them.

    Raises:
        exceptions.CacheError: ``target`` is in such a cache.
    """
    refusal = link_refusal(target, link, _UNREGISTERED_ROOTS)
    if refusal is not None:
        raise refusal


def refused_link_modes(checkout_modes: list[CheckoutMode]) -> list[CheckoutMode] | None:
    """The checkout modes a checkout from a cache this process could not register its project
    in (``links_refused``) uses: COPY alone, as a copy is the project's own data and links
    nothing; or None when COPY is not among ``checkout_modes``, where the checkout reaches a
    link and refuses it (``refuse_unregistered_link``). The one rule ``_checkout_with_fallback``,
    the whole-tree checks of a commit and a restore (``_links_whole_tree``), and the dry run's
    prediction of a restore (``executor.tracked_restore.check_tracked``) apply."""
    return [CheckoutMode.COPY] if CheckoutMode.COPY in checkout_modes else None


def _links_whole_tree(
    checkout_modes: list[CheckoutMode],
    tree: pathlib.Path,
    refused: Mapping[str, str] | None = None,
) -> bool:
    """Whether a commit or a restore with ``checkout_modes`` links the whole-directory SYMLINK
    tree ``tree`` of the cache as a whole: SYMLINK is first among them, unless the tree is in a
    cache of ``refused`` (``links_refused``) and COPY is among them, where no link is made and
    the files are copied one by one (``refused_link_modes``). With no COPY among them, such a
    cache's tree is still taken whole, and its link is refused."""
    return (
        bool(checkout_modes)
        and checkout_modes[0] == CheckoutMode.SYMLINK
        and not (
            links_refused(tree, refused=refused) and refused_link_modes(checkout_modes) is not None
        )
    )


def unregistered_link_error(
    target: pathlib.Path | str, link: pathlib.Path, cache_root: pathlib.Path | str
) -> exceptions.CacheError:
    """The refusal to make ``link`` a link to ``target`` in the cache ``cache_root``, which this
    process could not register its project in (``refuse_unregistered_link``), or will not, as a
    dry run predicts (``executor.tracked_restore.check_tracked``)."""
    return exceptions.CacheError(
        f"Refusing to link {link} to {target}: this command could not register the "
        + f"project in the cache {cache_root}, whose filesystem is read-only here, so a "
        + "`pivot gc` of that cache, run where it is writable, cannot see that this "
        + "project uses the object and may remove it; a symlink and a hardlink both "
        + "name it. Restore copies instead: set `cache.checkout_mode: [copy]` (or add copy "
        + "to the list; a copy is this project's own data), or mount the cache read-write."
    )


def _object_realpath(cache_path: pathlib.Path, cache_root: CacheRoot | None) -> str:
    """Return ``os.path.realpath(cache_path)`` for ``cache_path = get_cache_path(cache_dir, key)``.

    ``cache_root`` resolves that ``cache_dir`` once for a caller restoring many files, or is None.
    The text shortcut is valid only when the object's own root is that configured root; a #503
    fallback path under legacy ``.pivot/cache/files`` resolves in full instead.
    """
    if cache_root is not None and _is_configured_cache_object_path(cache_path, cache_root):
        real = os.path.join(cache_root, cache_path.parent.name, cache_path.name)
        if _is_real_object_path(real, disk.DISK):
            return real
    return disk.DISK.realpath(cache_path)


def _fstat_staged(path: pathlib.Path) -> os.stat_result:
    """Stat a staged file through an open descriptor before its rename exposes it.

    Following a staged symlink is intentional: the stat must describe the cache object the
    final workspace path will resolve to.
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.fstat(fd)
    finally:
        os.close(fd)


def predate(staged: pathlib.Path | int) -> None:
    """Set the mtime of a staged file back by 1 ns: pivot just wrote it, or copied it with the
    mtime of a cache object that may be as new. A write after the rename that puts it in place
    then gives it another mtime even in the clock tick of this one, so ``stat_in_place`` tells the
    two apart without waiting for the next tick."""
    written = os.stat(staged)
    os.utime(staged, ns=(written.st_atime_ns, written.st_mtime_ns - 1))


def stat_in_place(path: pathlib.Path, staged: os.stat_result) -> os.stat_result:
    """The stat at which to record the hash of the file ``staged`` describes, once a rename put
    it at ``path``: the rename moved its change time, so the file's stat now, while it has the
    size and mtime it was staged with (``predate``). Else ``staged``, which no longer describes
    what stands there. That leaves one write unseen: one of the same size whose mtime is set back
    before this stat, or within the clock tick of the rename."""
    if _change_time_ns(staged) == 0:
        return staged  # A link: its entry holds no change time
    try:
        placed = path.stat()
    except OSError:
        return staged
    untouched = (
        os.path.samestat(placed, staged)
        and placed.st_size == staged.st_size
        and placed.st_mtime_ns == staged.st_mtime_ns
    )
    return placed if untouched else staged


def _stage_checkout(
    tmp_path: pathlib.Path,
    cache_path: pathlib.Path,
    checkout_mode: CheckoutMode,
    *,
    executable: bool,
    cache_root: CacheRoot | None,
) -> None:
    """Create the link or copy of cache_path at tmp_path.

    A symlink holds the object's real path, so it still works from wherever the workspace is
    reached and the cache-object check settles it from its text (``_resolve_link``).
    """
    if checkout_mode == CheckoutMode.SYMLINK:
        tmp_path.symlink_to(_object_realpath(cache_path, cache_root))
    elif checkout_mode == CheckoutMode.HARDLINK:
        os.link(cache_path, tmp_path)
    else:
        shutil.copy2(cache_path, tmp_path)
        os.chmod(tmp_path, 0o755 if executable else 0o644)
        predate(tmp_path)


def _already_checked_out(
    path: pathlib.Path,
    cache_path: pathlib.Path,
    checkout_mode: CheckoutMode,
    view: state_dir_mod.View,
) -> os.stat_result | None:
    """The stat (following a symlink) of the entry at ``path`` where it already is the
    ``checkout_mode`` checkout of the cache object at ``cache_path``, else None: in SYMLINK mode a
    symlink that resolves to the object, in HARDLINK mode the object's own inode reached through
    no symlink (``_is_same_file``); a COPY is never one. The entry is read through ``view``: one
    the run's earlier writes remove, or a link whose resolution meets one, is no checkout.
    ``_checkout_from_cache`` leaves such an entry as it is, staging, chmodding and renaming
    nothing, and a prediction of the checkout reads the same test (``_checkout_problem``)."""
    if checkout_mode == CheckoutMode.COPY:
        return None
    try:
        found = view.lstat(path)
    except OSError:
        return None
    with contextlib.suppress(OSError):
        if checkout_mode == CheckoutMode.SYMLINK:
            if stat.S_ISLNK(found.st_mode) and view.resolve(path) == view.resolve(cache_path):
                return view.stat(path)
        elif not stat.S_ISLNK(found.st_mode) and _is_same_file(found, cache_path, view):
            return found
    return None


def _checkout_from_cache(
    path: pathlib.Path,
    cache_path: pathlib.Path,
    checkout_mode: CheckoutMode,
    *,
    executable: bool,
    staging_path: pathlib.Path | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    cache_root: CacheRoot | None = None,
) -> os.stat_result:
    """Create link or copy at path atomically, so readers never see a partial file. An entry at
    path that already is that link (``_already_checked_out``) is left as it is.

    Args:
        staging_path: Where to build the link or copy before renaming it over path.
            Defaults to a fresh random name beside path.
        before_swap: Checks the entry at path once the link or copy is built (see
            ``restore_from_cache``): a file or symlink in place, a directory renamed aside.
        cache_root: The cache directory holding ``cache_path``, resolved once by a caller
            restoring many files, so a symlink's target is not resolved per file.

    Returns:
        The stat (following symlinks) of what this put at path (``stat_in_place``), which a
        write after it does not match.
    """
    linked = _already_checked_out(path, cache_path, checkout_mode, disk.DISK)
    if linked is not None:
        return linked

    tmp_path = staging_path or path.parent / f"{_RESTORE_TEMP_PREFIX}{secrets.token_hex(8)}"
    try:
        try:
            _stage_checkout(
                tmp_path, cache_path, checkout_mode, executable=executable, cache_root=cache_root
            )
        except PermissionError:
            # A read-only parent. Replacing an existing entry needs it writable anyway,
            # so make it writable as removal.clear_path does (never chmod the file: it may be
            # a hardlink to the read-only cache), then retry.
            parent_mode = path.parent.stat().st_mode
            if parent_mode & stat.S_IWUSR or not (path.exists() or path.is_symlink()):
                raise
            os.chmod(path.parent, parent_mode | stat.S_IWUSR)
            _stage_checkout(
                tmp_path, cache_path, checkout_mode, executable=executable, cache_root=cache_root
            )
        try:
            staged = _fstat_staged(tmp_path)
        except FileNotFoundError:
            # A symlink is made whether or not its target exists, so a staged symlink that
            # cannot be followed names a cache object that is gone.
            if checkout_mode != CheckoutMode.SYMLINK or not os.path.lexists(tmp_path):
                raise
            raise FileNotFoundError(
                errno.ENOENT, os.strerror(errno.ENOENT), os.fspath(cache_path)
            ) from None
        except PermissionError as error:
            # A link or a symlink opens the cache object through it: the object refuses this
            # user, so the error names it, not the staging name, which is random
            if checkout_mode == CheckoutMode.COPY:
                raise
            raise OSError(error.errno, error.strerror, os.fspath(cache_path)) from None
        if before_swap is None:
            try:
                _replace_staged(tmp_path, path)
            except IsADirectoryError:
                removal.clear_path(path)
                _replace_staged(tmp_path, path)
            return stat_in_place(path, staged)
        # A file or symlink is checked in place and replaced atomically; a directory, there
        # from the start or made after that check, is renamed aside and checked there.
        if not removal.is_real_dir(path):
            if path.exists() or path.is_symlink():
                before_swap(path)
            try:
                _replace_staged(tmp_path, path)
                return stat_in_place(path, staged)
            except IsADirectoryError:
                pass
        _swap_in(tmp_path, path, _backup_path(path, _restore_target_token(path)), before_swap)
    finally:
        # Also covers a replace() that did nothing: POSIX rename is a no-op when both
        # names are hardlinks to the same inode, leaving tmp_path behind.
        tmp_path.unlink(missing_ok=True)
    return stat_in_place(path, staged)


def _cache_object_isexec(cache_path: pathlib.Path) -> bool | None:
    """Whether the cache object at cache_path is stored executable, or None if absent.

    HARDLINK and SYMLINK checkout have no mode of their own: the workspace file shares the
    cache object's permissions directly, so they can only ever produce whatever executable
    bit the cache object itself carries.
    """
    try:
        return bool(cache_path.stat().st_mode & stat.S_IXUSR)
    except FileNotFoundError:
        return None


# A link of a tree member to its cache object that cannot be made, so the member is a private
# copy of the object: the filesystem makes no hard link there (_NO_HARDLINK_ERRNO; EPERM is also
# what protected hard links give for another user's object), the tree is on another device than
# the object (EXDEV), or the object has as many links as its filesystem allows (EMLINK). ENOENT
# while the member's directory stands is the object gone since its lstat: the member is then a
# copy of its source (the output's file in a publish, the member itself in an executable-bit
# repair). Only _repair_tree_dir_files gives no source: it fails with FileNotFoundError naming
# the object (_place_tree_member). Any other errno fails the publish or the repair, EACCES
# included, on which FALLBACK_ERRNO lets a checkout copy.
_TREE_MEMBER_COPY_ERRNO = _NO_HARDLINK_ERRNO | {errno.EXDEV, errno.EMLINK}


def _tree_object_mode(cache_object: pathlib.Path) -> int | None:
    """The ``os.lstat`` mode of a tree member's cache object, a regular file, or None when
    nothing is at its path. Anything else there raises ``exceptions.CacheError``: a tree member
    is never linked to, or copied from, what is not a published object."""
    try:
        mode = os.lstat(cache_object).st_mode
    except FileNotFoundError:
        return None
    if stat.S_ISREG(mode):
        return mode
    if stat.S_ISLNK(mode):
        kind = "a symbolic link"
    elif stat.S_ISDIR(mode):
        kind = "a directory"
    else:
        kind = regular_file.entry_kind(mode)
    raise exceptions.CacheError(
        f"Cache object {cache_object} is {kind}, not a regular file; remove it, and the next "
        + "commit publishes it again"
    )


def _copy_tree_member(source: pathlib.Path, target: pathlib.Path, *, executable: bool) -> None:
    """Make ``target`` a private copy of ``source`` with a tree member's mode: 0o555 or 0o444
    by ``executable``."""
    regular_file.copy_regular_file(source, target)
    os.chmod(target, 0o555 if executable else 0o444)


def _place_from_object(
    target: pathlib.Path,
    cache_object: pathlib.Path,
    *,
    executable: bool,
    expected_hash: str | None,
) -> bool:
    """Place tree member ``target`` from ``cache_object`` (``_place_tree_member``): a hard link
    of it where its executable bit is ``executable``, else a private copy of it, as where the
    link fails with an errno of ``_TREE_MEMBER_COPY_ERRNO``. Return True once ``target`` is
    placed, and False where the object is absent, or gone at its read, its link or its copy (a
    missing name while ``target``'s directory stands), or where ``expected_hash`` is given and
    the object's bytes do not hash to it. ``FileNotFoundError`` is raised where its link or its
    copy finds ``target``'s directory missing, and so is any other error of the read, the link
    or the copy."""
    try:
        object_mode = _tree_object_mode(cache_object)
        if object_mode is None:
            return False
        if expected_hash is not None and hash_file(cache_object)[0] != expected_hash:
            return False
        if bool(object_mode & stat.S_IXUSR) == executable:
            try:
                os.link(cache_object, target, follow_symlinks=False)
                return True
            except OSError as e:
                if e.errno not in _TREE_MEMBER_COPY_ERRNO:
                    raise
        _copy_tree_member(cache_object, target, executable=executable)
        return True
    except FileNotFoundError:
        # A missing name while target's directory stands is the object, gone since its lstat
        # (a collection). The directory is checked, not the object: a concurrent commit or pull
        # of the same key may have stored the object again by now. Before this call,
        # _publish_tree's staged build or a repair under the tree's lock has made target's
        # directory, and nothing makes it again during the call.
        if not os.path.lexists(target.parent):
            raise
        return False


def _place_tree_member(
    target: pathlib.Path,
    cache_object: pathlib.Path | None,
    *,
    executable: bool,
    source: pathlib.Path | None = None,
    expected_hash: str | None = None,
) -> None:
    """Make ``target``, a name that does not exist yet, a member of a whole-directory SYMLINK
    cache tree whose mode is 0o555 or 0o444 by ``executable``, the bit its listing records.

    ``cache_object`` is the member's object, or None where the caller found none. ``target`` is
    a hard link of the object where the object carries that bit, and a private copy of it where
    its bit differs or the link cannot be made (``_TREE_MEMBER_COPY_ERRNO``). It is a private
    copy of ``source`` where ``cache_object`` is None or ``_place_from_object``, given
    ``expected_hash``, returns False. ``FileNotFoundError`` is raised where that copy has no
    ``source``, or where it finds ``target``'s directory missing; ``exceptions.CacheError``
    where anything but a regular file is at the object's path (``_tree_object_mode``); and any
    other error of ``_place_from_object`` or of that copy. The object is never changed, nor is
    the mode of a name it links: that name is the object.
    """
    if cache_object is not None and _place_from_object(
        target, cache_object, executable=executable, expected_hash=expected_hash
    ):
        return
    if source is None:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), cache_object)
    _copy_tree_member(source, target, executable=executable)


def _replace_tree_member(
    member: pathlib.Path,
    cache_object: pathlib.Path | None,
    *,
    executable: bool,
    source: pathlib.Path | None = None,
) -> None:
    """Put a new tree member in ``member``'s place (``_place_tree_member``): placed under a
    temporary name beside it, then renamed over it, so a reader of the tree never sees part of
    one; the temporary name is removed whatever is raised. The caller holds the tree's lock and
    has made ``member``'s directory writable."""
    staged = member.with_name(_CACHE_TEMP_PREFIX + secrets.token_hex(8))
    try:
        _place_tree_member(staged, cache_object, executable=executable, source=source)
        os.replace(staged, member)
    finally:
        staged.unlink(missing_ok=True)


@contextlib.contextmanager
def _writable_directories() -> Generator[dict[pathlib.Path, int]]:
    """Yield the record of the directories a tree repair gives its owner write on
    (``_make_writable``), each with its mode, and put each mode back on exit, whatever was
    raised. A repair that removes one of them drops it from the record first."""
    modes = dict[pathlib.Path, int]()
    try:
        yield modes
    finally:
        for directory, mode in modes.items():
            os.chmod(directory, mode)


def _make_writable(directory: pathlib.Path, modes: dict[pathlib.Path, int]) -> None:
    """Give the owner write on ``directory``, recording its mode in ``modes`` the first time
    (``_writable_directories``). Never a file: a tree member may be a hard link of its cache
    object, which a chmod would change too."""
    if directory not in modes:
        modes[directory] = directory.stat().st_mode
        os.chmod(directory, modes[directory] | stat.S_IWUSR)


def _listed_tree_path(
    root: pathlib.Path, resolved_root: pathlib.Path, relpath: str
) -> pathlib.Path:
    """Join a listed path to its cache tree, refusing one that resolves outside the tree."""
    target = root / relpath
    if not target.resolve().is_relative_to(resolved_root):
        raise exceptions.SecurityValidationError(
            f"The listing of cache tree {root} names {relpath!r}, which resolves outside the tree"
        )
    return target


def _repair_tree_dir_isexec(
    cache_dir_path: pathlib.Path, files: list[DirManifestEntry], cache_dir: pathlib.Path
) -> None:
    """Replace each file of a whole-directory SYMLINK cache tree whose executable bit is not the
    one its listing records (``_replace_tree_member``, ``_place_tree_member``). The file itself
    is the source where its cache object is absent.

    No file is chmod'ed in place: a member may be a hard link of its cache object, which the
    chmod would change too. A member that is missing, or not a regular file, is left to
    ``_repair_tree_dir_files``. The caller holds the tree's lock (``_ensure_tree_complete``).

    ``_listed_tree_path`` refuses a listed path that resolves outside the cache tree.
    """
    resolved_tree = cache_dir_path.resolve()
    with _writable_directories() as modes:
        for entry in files:
            member = _listed_tree_path(cache_dir_path, resolved_tree, entry["relpath"])
            try:
                member_mode = os.lstat(member).st_mode
            except FileNotFoundError:  # _repair_tree_dir_files puts it back
                continue
            if not stat.S_ISREG(member_mode) or bool(member_mode & stat.S_IXUSR) == entry["isexec"]:
                continue
            _make_writable(member.parent, modes)
            _replace_tree_member(
                member,
                resolve_cache_object_path(cache_dir, entry["hash"]),
                executable=entry["isexec"],
                source=member,
            )


# The marker's earlier names, which no pivot trusts: pivot 0.3.4 touched `.layout-checked` after
# checking only a tree's layout, partial trees included, and pivot 0.3.5 to 0.5.11 touched
# `.verified` after checking each file's size, not its content. Every tree so marked is checked
# by content on each restore or commit until it is marked anew, which drops the old markers; a
# user who cannot write its prefix directory cannot mark it.
_TREE_LAYOUT_MARKER_SUFFIX = ".content-checked"
_LEGACY_TREE_MARKER_SUFFIXES = (".layout-checked", ".verified")
# Held exclusively while a tree is checked, marked, or (for a commit) repaired; never deleted.
_TREE_LOCK_SUFFIX = ".lock"

# --- the contract the collector reads this module through -------------------------------
# ``storage/gc.py`` is the one consumer outside this module of the cache's own primitives: it
# takes the same locks, reads the same checkout symlinks and removes the same tree markers.
# These names are that contract, so a change to any of them is type-checked against the
# collector instead of being an untyped reach-in.
PREFIX_LOCK = _PREFIX_LOCK
open_cache_lock = _open_cache_lock
get_symlink_cache_key = _get_symlink_cache_hash
# Every marker beside a whole-directory tree object: the current content-checked one and the
# layout-only/size-only ones older pivot versions wrote. A collected tree takes all of them.
TREE_MARKER_SUFFIXES = (_TREE_LAYOUT_MARKER_SUFFIX, *_LEGACY_TREE_MARKER_SUFFIXES)


def _tree_layout_marker(cache_dir_path: pathlib.Path) -> pathlib.Path:
    """Return the file beside a whole-directory SYMLINK cache tree that holds the canonical
    listing bytes verified when the tree was marked. The name is never a cache key, so cache
    scans skip it."""
    return cache_dir_path.with_name(cache_dir_path.name + _TREE_LAYOUT_MARKER_SUFFIX)


def _read_tree_marker(cache_dir_path: pathlib.Path) -> bytes | None:
    """Return a tree's canonical listing marker, or None when no marker exists.

    An unreadable or empty marker is not trusted. An older Pivot could leave an empty marker;
    an empty directory therefore takes the content-check path rather than trusting that mark.
    """
    try:
        return _tree_layout_marker(cache_dir_path).read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        return b""


def _tree_marker_matches(cache_dir_path: pathlib.Path, canonical: bytes) -> bool:
    """Whether a non-empty marker holds exactly the canonical listing bytes from its mark."""
    return bool(canonical) and _read_tree_marker(cache_dir_path) == canonical


def _mark_tree(cache_dir_path: pathlib.Path, canonical: bytes) -> None:
    """Mark a tree known to hold ``canonical`` listing bytes. The marker only saves a check,
    so a cache the user cannot write still restores without one."""

    def write_marker(fd: int) -> None:
        with os.fdopen(fd, "wb") as f:
            _ = f.write(canonical)

    with contextlib.suppress(OSError), _staging_in(cache_dir_path.parent):
        atomic_write_file(_tree_layout_marker(cache_dir_path), write_marker, mode=0o444)
    for suffix in _LEGACY_TREE_MARKER_SUFFIXES:
        with contextlib.suppress(OSError):
            cache_dir_path.with_name(cache_dir_path.name + suffix).unlink(missing_ok=True)


def _foresee_mark(cache_dir_path: pathlib.Path, view: workspace_mod.Foreseen) -> None:
    """Record in ``view``, a prediction's, what ``_mark_tree`` of the tree ``cache_dir_path``
    leaves, as reads through it tell, writing nothing, in its order: the staging of the marker in
    the tree's prefix directory (``_staging_in_problem``), its sweep's removals and write bits
    joining ``view``, then the removal of each older pivot's marker
    (``removal.plain_unlink_problem``). The mark passes over every error, so this refuses
    nothing. The marker itself is left out: the view records no entry the run makes, and a later
    check of the tree, finding no marker, checks its files again and finds what this one found."""
    _ = _staging_in_problem(cache_dir_path.parent, view)
    for suffix in _LEGACY_TREE_MARKER_SUFFIXES:
        legacy = cache_dir_path.with_name(cache_dir_path.name + suffix)
        if view.lexists(legacy) and removal.plain_unlink_problem(legacy, view) is None:
            view.remove([legacy])


def _tree_file_holds(
    path: pathlib.Path, path_stat: os.stat_result, entry: DirManifestEntry
) -> bool:
    """Whether a tree file, ``path_stat`` its ``os.lstat``, is a regular file holding ``entry``'s
    bytes: its recorded size and content hash. Hashes the file only once the cheap checks pass.
    The size is only that cheap check, so an entry without one is checked by hash alone."""
    return (
        stat.S_ISREG(path_stat.st_mode)
        and ("size" not in entry or path_stat.st_size == entry["size"])
        and hash_file(path)[0] == entry["hash"]
    )


def _tree_matches(
    cache_dir_path: pathlib.Path,
    members: listing.DirListing,
    scanned: tuple[list[str], list[str]],
) -> bool:
    """Whether a whole-directory SYMLINK cache tree holds exactly the files (each regular,
    matching its recorded hash, size and executable bit) and the directories ``members``
    records. ``scanned`` is ``_scan_entries(cache_dir_path)``. ``_listed_tree_path`` refuses
    a listed file or empty directory that resolves outside the cache tree."""
    files = members["files"]
    resolved_tree = cache_dir_path.resolve()
    for entry in files:
        _listed_tree_path(cache_dir_path, resolved_tree, entry["relpath"])
    empty_dirs = members["empty_dirs"]
    for relpath in empty_dirs:
        _listed_tree_path(cache_dir_path, resolved_tree, relpath)
    found_files, found = scanned
    found_dirs = set(found)
    if set(found_files) != {entry["relpath"] for entry in files}:
        return False
    if found_dirs - _restored_dirs(members) or not found_dirs.issuperset(empty_dirs):
        return False
    file_dirs = {posixpath.dirname(entry["relpath"]) for entry in files}
    has_child = {posixpath.dirname(directory) for directory in found_dirs}
    if set(empty_dirs) != found_dirs - file_dirs - has_child:
        return False
    for entry in files:
        tree_file = cache_dir_path / entry["relpath"]
        found_stat = os.lstat(tree_file)
        if bool(found_stat.st_mode & stat.S_IXUSR) != entry["isexec"] or not _tree_file_holds(
            tree_file, found_stat, entry
        ):
            return False
    return True


def _tree_unwritten(cache_dir_path: pathlib.Path, members: listing.DirListing) -> bool:
    """Whether each file of a tree whose marker records ``members`` still is what the marker was
    written for (``_holds``). A file may be a hard link of its cache object, so a write to either
    changes both. A tree this user cannot look into is not: a restore then goes file by file."""
    try:
        return all(
            _holds(f"{cache_dir_path}/{entry['relpath']}", entry["hash"])
            for entry in members["files"]
        )
    except OSError:
        return False


def _ensure_tree_complete(
    cache_dir_path: pathlib.Path,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    *,
    repair: bool,
    prediction: workspace_mod.Foreseen | None,
) -> bool:
    """Return whether a tree holds ``members``: its marker holds their canonical listing bytes,
    or a check of its files (and, for a commit, a repair) finds that it holds them. A tree so
    found is then marked, unless writing the marker fails (``_mark_tree``).

    A tree's XXH64 path is only an index. A non-empty marker for different listing bytes is a
    tree another output already verified, so it is neither trusted nor changed. Only a commit
    passes ``repair=True``: its members came from ``hash_directory`` of real output bytes.
    Restore and cache-missing checks may verify and mark a matching tree, but never repair it
    toward a supplied listing.

    With ``prediction``, a prediction's view (never with ``repair``), it takes the run's path with
    the run's writes off: it foresees the open of the tree's lock, which makes it where none is
    (``_cache_lock_found``), takes no lock (another process's only makes the run wait), and
    foresees the mark (``_foresee_mark``).
    """
    canonical = listing.encode(members)
    marked = _read_tree_marker(cache_dir_path)
    if _tree_marker_matches(cache_dir_path, canonical):
        if _tree_unwritten(cache_dir_path, members):
            return True
    elif marked:
        return False
    lock_path = cache_dir_path.with_name(cache_dir_path.name + _TREE_LOCK_SUFFIX)
    fd: int | None = None
    try:
        if prediction is None:
            fd = _open_cache_lock(lock_path)
        else:
            _ = _cache_lock_found(lock_path, prediction)
    except OSError as e:
        if e.errno not in _CANNOT_WRITE_ERRNO:
            raise
    try:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except OSError:  # NFS refuses an exclusive lock on a file opened read-only
                os.close(fd)
                fd = None
        marked = _read_tree_marker(cache_dir_path)
        if _tree_marker_matches(cache_dir_path, canonical):
            if _tree_unwritten(cache_dir_path, members):
                return True
        elif marked:
            return False
        try:
            scanned = _scan_entries(cache_dir_path)
            if not _tree_matches(cache_dir_path, members, scanned):
                if not repair or fd is None:
                    return False
                _repair_tree_dir_isexec(cache_dir_path, members["files"], cache_dir)
                _repair_tree_dir_layout(cache_dir_path, members, scanned)
                if not _repair_tree_dir_files(cache_dir_path, members["files"], cache_dir):
                    return False
                repaired = hash_directory(
                    cache_dir_path, view=disk.DISK, cache_dir=cache_dir, published=None
                )
                if repaired["data"] != canonical:
                    return False
        # Another user's tree, or a tree file or cache object this user cannot read or look up
        except PermissionError:
            return False
        if prediction is None:
            _mark_tree(cache_dir_path, canonical)
        else:
            _foresee_mark(cache_dir_path, prediction)
        return True
    finally:
        if fd is not None:
            os.close(fd)


def _repair_tree_dir_files(
    cache_dir_path: pathlib.Path, files: list[DirManifestEntry], cache_dir: pathlib.Path
) -> bool:
    """Give a whole-directory SYMLINK cache tree every file its listing records, each placed
    from its own cache object (``_place_tree_member``). Return False, changing nothing, when a
    file is missing or holds the wrong content and its own cache object is absent. This repair
    has no source: an object removed after that check raises ``FileNotFoundError`` naming it.
    ``_listed_tree_path`` refuses a listed path that resolves outside the cache tree.

    Each repaired file is placed beside its name and renamed in (``_replace_tree_member``), so a
    reader of the tree never sees part of one. No file is changed in place: a member may be a
    hard link of its cache object. The caller holds the tree's lock (``_ensure_tree_complete``).
    """
    resolved_tree = cache_dir_path.resolve()
    wrong = list[tuple[DirManifestEntry, pathlib.Path]]()
    for entry in files:
        target = _listed_tree_path(cache_dir_path, resolved_tree, entry["relpath"])
        try:
            target_stat = os.lstat(target)
        except FileNotFoundError:
            pass
        else:
            if _tree_file_holds(target, target_stat, entry):
                continue
        wrong.append((entry, target))
    if not wrong:
        return True
    objects = [resolve_cache_object_path(cache_dir, entry["hash"]) for entry, _ in wrong]
    if not all(obj is not None and obj.is_file() for obj in objects):
        return False
    with _writable_directories() as modes:
        for (entry, target), obj in zip(wrong, objects, strict=True):
            existing = target.parent
            while not existing.exists():
                existing = existing.parent
            _make_writable(existing, modes)
            target.parent.mkdir(parents=True, exist_ok=True)
            _make_writable(target.parent, modes)
            _replace_tree_member(target, obj, executable=entry["isexec"])
    return True


def _repair_tree_dir_layout(
    cache_dir_path: pathlib.Path,
    members: listing.DirListing,
    scanned: tuple[list[str], list[str]],
) -> None:
    """Remove from a whole-directory SYMLINK cache tree each file and directory ``members`` does
    not record, and make each empty directory it records that is missing. ``scanned`` is
    ``_scan_entries(cache_dir_path)``.

    A repair killed midway leaves a temporary file in a tree. The tree's name never changes, so
    neither _store_directory's ``not cache_dir_path.exists()`` branch nor a restore that links
    the tree (``_restore_directory_from_cache``) would otherwise revisit it, and an output
    restored through it would not hash to the hash it was restored for. It only removes and
    makes entries, and never writes or chmods a file, which may be a hard link of its cache
    object. ``_listed_tree_path`` refuses a listed empty directory that resolves outside the
    cache tree. The caller holds the tree's lock.
    """
    found_files, found = scanned
    found_dirs = set(found)
    unlisted = set(found_files) - {entry["relpath"] for entry in members["files"]}
    extra_dirs = found_dirs - _restored_dirs(members)
    resolved_tree = cache_dir_path.resolve()
    missing = [
        _listed_tree_path(cache_dir_path, resolved_tree, relpath)
        for relpath in members["empty_dirs"]
        if relpath not in found_dirs
    ]
    if not unlisted and not extra_dirs and not missing:
        return
    with _writable_directories() as modes:
        for relpath in unlisted:
            target = cache_dir_path / relpath
            _make_writable(target.parent, modes)
            target.unlink(missing_ok=True)
        # Reverse order reaches a directory's children before the directory itself.
        for relpath in sorted(extra_dirs, reverse=True):
            target = cache_dir_path / relpath
            _make_writable(target.parent, modes)
            modes.pop(target, None)
            with contextlib.suppress(FileNotFoundError):  # a concurrent repair got there first
                target.rmdir()
        for target in missing:
            existing = target.parent
            while not existing.exists():
                existing = existing.parent
            _make_writable(existing, modes)
            target.mkdir(parents=True, exist_ok=True)


def _mode_collision_error(
    cache_path: pathlib.Path, display: pathlib.Path, *, cached_isexec: bool, executable: bool
) -> exceptions.CacheModeCollisionError:
    """The refusal to link ``display`` to the cache object ``cache_path``, whose owner execute
    bit (``cached_isexec``) is not the bit ``display`` needs (``executable``), with no COPY
    among the checkout modes to make a private copy (``_checkout_with_fallback``), or as a
    prediction foresees it (``_checkout_problem``)."""
    cached_state = "executable" if cached_isexec else "non-executable"
    return exceptions.CacheModeCollisionError(
        f"Cache object {cache_path} is recorded {cached_state}, but {display} "
        + f"needs isexec={executable}."
    )


def _checkout_with_fallback(
    path: pathlib.Path,
    cache_path: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    *,
    executable: bool,
    staging_path: pathlib.Path | None = None,
    keep_existing_copy: bool = False,
    display_path: pathlib.Path | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    cache_root: CacheRoot | None = None,
) -> os.stat_result:
    """Try each link mode in order until one succeeds.

    With ``keep_existing_copy``, reaching COPY while ``path`` still exists leaves it in place:
    the caller guarantees it already holds the cached bytes. A failed link attempt leaves
    ``path`` as it was, since each mode builds its entry under a staging name and renames it
    over ``path`` only once it is made.

    A hard link refused with EMLINK means ``cache_path`` alone already has as many links as the
    filesystem allows (65,000 on ext4); other objects still link. That entry is copied, as if
    COPY came next, whatever the order holds: a copy is always correct, where a symlink into the
    cache dangles once the workspace is moved or packed without it.

    ``executable`` is the owner execute bit the file needs: a single file's recorded bit, or a
    directory member's from its listing. A HARDLINK or SYMLINK whose cache object's executable
    bit does not match it is skipped rather than attempted: two files with identical content can
    disagree on the executable bit (the cache key is content-only), and a cache object a remote
    pull populated by hash alone is published non-executable. Either way the shared object
    cannot represent two permissions at once, so checkout falls through to the next mode; only
    COPY makes a private copy and can always re-chmod it correctly. With no mode left, the
    checkout raises ``CacheModeCollisionError`` naming the file before it changes ``path``
    (``_mode_collision_error``). Cache objects never change once published, so the object's bit
    is read once, before the first mode, and is the bit a link or symlink made after it keeps.

    ``display_path`` names the file in a raised error when ``path`` is a restore-only staging
    location (a caller checking out into a scratch directory before an atomic swap); it
    defaults to ``path`` for every other caller. ``before_swap`` checks the entry at ``path``
    just before the made entry replaces it (``_checkout_from_cache``).

    ``cache_root`` is the cache directory holding ``cache_path``, resolved once by a caller
    restoring many files: a symlink, and the check below for a cache this process could not
    register in, then read the object's real path without resolving it per file
    (``_object_realpath``). None resolves it.

    A cache this process could not register its project in (its filesystem is read-only here,
    ``links_refused``) gets no link: a link would name its object where that cache's collection
    cannot see the project. Its HARDLINK and SYMLINK modes are skipped when COPY is among the
    modes, so the default order copies; with no COPY, the link is refused
    (``refused_link_modes``, ``refuse_unregistered_link``). A link to ``cache_path`` that ``path``
    is already becomes a copy there too, but for a file that lies in that cache itself: a directory
    output can be a symlink to its tree there.

    Returns:
        The stat of what ``path`` holds (``_checkout_from_cache``).
    """
    if not checkout_modes:
        raise ValueError("checkout_modes cannot be empty")
    display = display_path if display_path is not None else path
    if links_refused(cache_path, cache_root):
        # The register can lie in a directory above the store, where the project is too
        store = cache_path.parent.parent
        in_store = unregistered_roots(store, [store, tree_root(store)])
        if (
            keep_existing_copy
            and path.exists()
            and not links_refused(path.parent, refused=in_store)
        ):
            keep_existing_copy = not path.samefile(cache_path)
        copied = refused_link_modes(checkout_modes)
        if copied is None:
            refuse_unregistered_link(cache_path, display)
        else:
            logger.debug(f"{cache_path} is in a cache this project is not registered in; copying")
            checkout_modes = copied
    link_modes = (CheckoutMode.HARDLINK, CheckoutMode.SYMLINK)
    cached_isexec = (
        _cache_object_isexec(cache_path)
        if any(mode in link_modes for mode in checkout_modes)
        else None
    )
    for i, mode in enumerate(checkout_modes):
        is_last = i == len(checkout_modes) - 1
        if keep_existing_copy and mode == CheckoutMode.COPY and path.exists():
            return path.stat()
        if mode in link_modes and cached_isexec is not None and cached_isexec != executable:
            if is_last:
                raise _mode_collision_error(
                    cache_path, display, cached_isexec=cached_isexec, executable=executable
                )
            logger.debug(
                f"Cache object {cache_path} is executable={cached_isexec}, "
                + f"need {executable}; skipping {mode.value}"
            )
            continue
        try:
            return _checkout_from_cache(
                path,
                cache_path,
                mode,
                executable=executable,
                staging_path=staging_path,
                before_swap=before_swap,
                cache_root=cache_root,
            )
        except OSError as e:
            if mode == CheckoutMode.HARDLINK and e.errno == errno.EMLINK:
                logger.debug(f"Cache object {cache_path} is at the hard-link limit; copying it")
                if keep_existing_copy and path.exists():
                    return path.stat()
                return _checkout_from_cache(
                    path,
                    cache_path,
                    CheckoutMode.COPY,
                    executable=executable,
                    staging_path=staging_path,
                    before_swap=before_swap,
                )
            if e.errno not in FALLBACK_ERRNO or is_last:
                if e.filename2 is not None:
                    # A link names its staging entry, whose name is random: name the path the
                    # entry is staged for, as a prediction of the checkout names it
                    raise OSError(e.errno, e.strerror, e.filename, None, os.fspath(display)) from e
                raise
            logger.debug(f"Checkout mode {mode.value} failed ({e}), trying next mode")
    raise AssertionError("the last checkout mode returns or raises")


DEFAULT_CHECKOUT_MODE_ORDER = [CheckoutMode.HARDLINK, CheckoutMode.SYMLINK, CheckoutMode.COPY]


def _resolve_checkout_modes(
    checkout_mode: CheckoutMode | None,
    checkout_modes: list[CheckoutMode] | None,
) -> list[CheckoutMode]:
    """Resolve effective checkout modes from single mode or list."""
    if checkout_mode is not None:
        return [checkout_mode]
    if checkout_modes is not None:
        if not checkout_modes:
            raise ValueError("checkout_modes cannot be empty")
        return checkout_modes
    return DEFAULT_CHECKOUT_MODE_ORDER.copy()


def _tree_file_stats(tree: pathlib.Path, members: listing.DirListing) -> list[os.stat_result]:
    """The stat of each file of whole-directory SYMLINK tree ``tree`` that ``members`` lists, in
    listing order: what a symlink restore of a directory to that tree records for each file
    (``_restore_directory_from_cache``), and the only read it makes of the tree's files once it
    trusts the tree. An ``OSError`` (a directory of the tree this user cannot search) is raised,
    on which that restore falls back to restoring file by file."""
    return [(tree / entry["relpath"]).stat() for entry in members["files"]]


def restore_tree(
    output_hash: DirHash,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    refused: Mapping[str, str] | None = None,
) -> pathlib.Path | None:
    """The whole-directory SYMLINK tree of directory ``output_hash`` that a restore with
    ``checkout_modes`` starts from (``_restore_directory_from_cache``): the cache holds the tree
    and the restore links it as a whole (``_links_whole_tree``: SYMLINK is first among the
    modes, and the tree is in no cache of ``refused`` or no COPY is among them); None where that
    restore starts file by file. ``refused`` is the caches whose links are refused
    (``unregistered_roots``): None, this process's, as the restore reads them; a prediction
    passes those its run's registration refuses. A restore that starts from the tree makes the
    directory that holds its path before it reads the tree or looks up any member's object, then
    links the tree where ``linked_tree`` finds it, else restores file by file. An ``OSError`` of
    the tree's lookup is raised, as that restore meets it, whatever the modes."""
    tree = resolve_cache_tree_path(cache_dir, output_hash["hash"])
    return tree if tree is not None and _links_whole_tree(checkout_modes, tree, refused) else None


def linked_tree(
    output_hash: DirHash,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
) -> pathlib.Path | None:
    """The whole-directory SYMLINK tree of directory ``output_hash`` that a restore with
    ``checkout_modes`` links as it is (``_restore_directory_from_cache``'s fast path), or None
    where that restore goes file by file. It links the tree it starts from (``restore_tree``)
    when the tree holds ``members``: its marker holds their canonical listing bytes, or a check
    of its files finds them and marks it (``_ensure_tree_complete``, which never repairs it
    here). An ``OSError`` of the tree's lookup is raised, as that restore meets it."""
    tree = restore_tree(output_hash, cache_dir, checkout_modes)
    return (
        None
        if tree is None
        else _complete_tree(tree, members, cache_dir, stat_files=False, prediction=None)
    )


def _complete_tree(
    tree: pathlib.Path,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    *,
    stat_files: bool,
    prediction: workspace_mod.Foreseen | None,
) -> pathlib.Path | None:
    """``tree``, the tree a directory's restore starts from (``restore_tree``), where the restore
    links it as it is, else None. With ``prediction``, a prediction's view, the check of the tree
    writes nothing and foresees its mark in the view; the run passes None. With ``stat_files``,
    each of the tree's files must also stat, as a restore that records what it writes stats
    them (``_tree_file_stats``)."""
    if not _ensure_tree_complete(tree, members, cache_dir, repair=False, prediction=prediction):
        return None
    if stat_files:
        try:
            _ = _tree_file_stats(tree, members)
        except OSError:
            # The restore falls back to restoring file by file
            return None
    return tree


def missing_cache_objects(
    output_hash: HashInfo,
    members: listing.DirListing | None,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
) -> list[str]:
    """Return hashes required to restore an output that are absent from the cache.

    ``members`` is a directory's listing (None for a file). Where a restore with
    ``checkout_modes`` starts from a directory output's whole-directory tree (``restore_tree``:
    SYMLINK first, and links into the cache allowed or no COPY among the modes), the tree is
    checked but never repaired here: a supplied listing must match its canonical mark
    byte-for-byte before the tree is trusted (``linked_tree``). Without a tree it trusts, each
    object is looked up as a restore that links no whole tree looks it up
    (``_missing_objects``): so where links are refused and COPY is among the modes, each
    member is looked up, as the restore that copies it does.
    """
    if is_dir_hash(output_hash):
        assert members is not None, "a directory is restored from its listing"
        if linked_tree(output_hash, members, cache_dir, checkout_modes) is not None:
            return []
    return list(_missing_objects(output_hash, members, cache_dir))


def restore_objects(output_hash: HashInfo, members: listing.DirListing | None) -> list[str]:
    """The cache objects a restore of ``output_hash`` checks out one by one, as it does where
    it links no whole-directory tree, in that restore's order: a file's object, or the object
    of each file of a directory's listing ``members``."""
    if is_dir_hash(output_hash):
        assert members is not None, "a directory is restored from its listing"
        return [entry["hash"] for entry in members["files"]]
    return [output_hash["hash"]]


def _missing_objects(
    output_hash: HashInfo, members: listing.DirListing | None, cache_dir: pathlib.Path
) -> Iterator[str]:
    """Each object of ``restore_objects`` that the cache lacks, in that restore's order. Each is
    looked up as that restore looks it up (``has_cache_object``), one at a time, so a
    restore that returns False at the first one missing looks up no more. An ``OSError`` of a
    lookup is raised."""
    for content_hash in restore_objects(output_hash, members):
        if not has_cache_object(cache_dir, content_hash):
            yield content_hash


def _object_missing(
    output_hash: HashInfo, members: listing.DirListing | None, cache_dir: pathlib.Path
) -> bool:
    """Whether the cache lacks an object a restore of ``output_hash`` checks out one by one,
    looked up as that restore looks them up, up to the first one missing (``_missing_objects``)."""
    return next(_missing_objects(output_hash, members, cache_dir), None) is not None


def _unpublished(
    output_hash: HashInfo, members: listing.DirListing | None, published: Published
) -> bool:
    """Whether an object a restore of ``output_hash`` checks out one by one
    (``restore_objects``) is neither in the cache nor put there by the run's reads before it
    (``Published.holds``): its downloads, and the listings its reads of older locks store."""
    return any(not published.holds(key) for key in restore_objects(output_hash, members))


def save_to_cache(
    path: pathlib.Path,
    cache_dir: pathlib.Path,
    state_db: state_mod.StateDB | None = None,
    checkout_mode: CheckoutMode | None = None,
    checkout_modes: list[CheckoutMode] | None = None,
    state_dir: pathlib.Path | None = None,
    hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
) -> HashInfo:
    """Save file or directory to cache, replace with link, return hash info.

    Args:
        path: File or directory to save
        cache_dir: Cache directory
        state_db: Optional state database for hash caching
        checkout_mode: Single link mode, with no fallback except that a hard link refused with
            EMLINK is copied. Takes precedence over checkout_modes.
        checkout_modes: Ordered list of link modes to try with fallback on failure; a hard link
            refused with EMLINK is copied whatever the order is.
        state_dir: State directory for the workspace target's restore lock.
        hashed_dirs: Receives a saved directory, by its hash, with its listing.
    """
    effective_modes = _resolve_checkout_modes(checkout_mode, checkout_modes)

    if path.is_dir():
        hashed = _save_directory_to_cache(path, cache_dir, state_db, effective_modes, state_dir)
        if hashed_dirs is not None:
            hashed_dirs[hashed["record"]["hash"]] = hashed
        return hashed["record"]
    return _save_file_to_cache(path, cache_dir, state_db, effective_modes, state_dir)


def _save_file_to_cache(
    path: pathlib.Path,
    cache_dir: pathlib.Path,
    state_db: state_mod.StateDB | None,
    checkout_modes: list[CheckoutMode],
    state_dir: pathlib.Path | None,
) -> FileHash:
    """Save single file to cache, with the executable bit of the stat its hash came from.

    A SYMLINK-first save of a path that already links to its cache object records that object's
    bit, which the link has."""
    # Idempotency: check if already a valid cache symlink (cheap check first)
    if checkout_modes and checkout_modes[0] == CheckoutMode.SYMLINK:
        existing_hash = _get_symlink_cache_hash(path, cache_dir)
        if (
            existing_hash is not None
            and resolve_cache_object_path(cache_dir, existing_hash, notice=False) is not None
        ):
            object_isexec = _cache_object_isexec(get_cache_path(cache_dir, existing_hash))
            if object_isexec is not None:
                return FileHash(hash=existing_hash, isexec=object_isexec)

    file_hash, file_stat = hash_file(path, state_db)
    isexec = bool(file_stat.st_mode & stat.S_IXUSR)
    _store_file(
        path,
        file_hash,
        cache_dir,
        checkout_modes,
        executable=isexec,
        keep_existing_copy=False,
        state_dir=state_dir,
    )
    return FileHash(hash=file_hash, isexec=isexec)


def _store_file(
    path: pathlib.Path,
    file_hash: str,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    *,
    executable: bool,
    keep_existing_copy: bool,
    state_dir: pathlib.Path | None = None,
    verify: bool = False,
) -> None:
    cache_path = get_cache_path(cache_dir, file_hash)
    copy_to_cache(path, cache_path, executable=executable, verify=verify)
    with restore_lock(path, state_dir) as lock_token:
        staging_path = restore_staging_path(path, lock_token)
        removal.clear_path(staging_path)
        _checkout_with_fallback(
            path,
            cache_path,
            checkout_modes,
            executable=executable,
            staging_path=staging_path,
            keep_existing_copy=keep_existing_copy,
        )


def _save_directory_to_cache(
    path: pathlib.Path,
    cache_dir: pathlib.Path,
    state_db: state_mod.StateDB | None,
    checkout_modes: list[CheckoutMode],
    state_dir: pathlib.Path | None,
) -> listing.HashedDirectory:
    """Save directory to cache."""
    hashed = hash_directory(path, state_db, view=disk.DISK, cache_dir=cache_dir, published=None)
    record = hashed["record"]
    tree = tree_path(cache_dir, record["hash"])
    # Idempotency check for SYMLINK mode: already linked to the tree its content hashes to
    if (
        checkout_modes
        and checkout_modes[0] == CheckoutMode.SYMLINK
        and path.is_symlink()
        and tree.exists()
        and path.resolve() == tree.resolve()
    ):
        listing.store_object(cache_dir, record["hash"], hashed["data"])
        return hashed

    _store_directory(
        path,
        hashed,
        cache_dir,
        checkout_modes,
        keep_existing_copy=False,
        state_dir=state_dir,
    )
    return hashed


def _refuse_unstored_special_files(path: pathlib.Path) -> None:
    """Refuse a FIFO, a socket or a device anywhere in directory output ``path``: its listing
    leaves each out, so a symlink-first commit, which replaces the output by a link to its
    whole-directory SYMLINK tree, would lose it. Raise ``exceptions.NotAFileError`` naming the
    first one met (``regular_file.require_regular_file``).

    A symbolic link at ``path`` is followed, since the output is listed and published through
    it; below it each directory is walked and no symbolic link is followed: removing the output
    removes a link, never what it leads to. Every OSError the walk meets is raised,
    ``FileNotFoundError`` for a missing ``path`` included, so it never passes over what it
    cannot read.
    """
    pending = [os.fspath(path)]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif not (entry.is_file(follow_symlinks=False) or entry.is_symlink()):
                    regular_file.require_regular_file(
                        entry.path, entry.stat(follow_symlinks=False).st_mode
                    )


def _publish_tree(
    path: pathlib.Path,
    cache_dir_path: pathlib.Path,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
) -> None:
    """Build the whole-directory SYMLINK tree ``cache_dir_path`` of directory output ``path``
    from its listing ``members``: each directory the listing implies, and each file placed from
    its cache object (``_place_tree_member``, given the file's listed hash). The object is read
    first: where it is absent, or its bytes no longer hash to the listed hash (changed outside
    Pivot), the member is a copy of the output's file with its listed mode, and the object is
    left as it is. No member's mode is changed once it is placed: a linked member is its cache
    object. A user symlink is not in the listing, so the tree does not hold it. The output is
    walked first (``_refuse_unstored_special_files``): a FIFO, a socket or a device in it fails
    the publish.

    Each directory below the root takes the permission bits of the output's directory at its
    relpath once every member is in place. Where the output no longer has a directory there (it
    changed after its hash), the tree's keeps the mode ``mkdir`` gives it. The root is 0o555.

    A restore symlinks to a tree as soon as its name exists, so the tree is built under a
    temporary name beside it and renamed into place complete. rename() will not replace a
    directory that holds anything, so a tree another writer published first is kept and this
    build dropped; an empty output's tree, which holds nothing, can replace another writer's,
    which is the same empty tree. A later publish into the same prefix directory removes the
    build a killed publisher left (``_staging_in``), which makes that directory again where
    another process removed it after this run made it.

    The tree is marked only once it is checked to hold what ``members`` records: a sweep on
    another host whose flock is not coherent with this host's can remove files from the build
    while it is made (see storage/AGENTS.md). An unmarked tree is checked by the next restore
    or commit through it. Only the commit can repair it (``_ensure_tree_complete``).
    """
    _refuse_unstored_special_files(path)
    config.make_dirs(cache_dir_path.parent)
    with _staging_in(cache_dir_path.parent, made=True):
        staged = pathlib.Path(
            tempfile.mkdtemp(prefix=_CACHE_TEMP_PREFIX, dir=cache_dir_path.parent)
        )
        try:
            validate_restore_members(staged, members)
            directories = sorted(_restored_dirs(members))
            for relpath in directories:
                (staged / relpath).mkdir()
            for entry in members["files"]:
                relpath = entry["relpath"]
                _place_tree_member(
                    staged / relpath,
                    get_cache_path(cache_dir, entry["hash"]),
                    executable=entry["isexec"],
                    source=path / relpath,
                    expected_hash=entry["hash"],
                )
            # A directory without the owner's search bit refuses every chmod below it, so each
            # directory's mode is set after those of the directories under it: deepest first,
            # once every member is placed.
            for relpath in reversed(directories):
                try:
                    found = os.lstat(path / relpath)
                except (FileNotFoundError, NotADirectoryError):
                    # The output changed after its hash: nothing at the relpath, or a file
                    # where one of its parents was. Any other error leaves the commit.
                    continue
                if stat.S_ISDIR(found.st_mode):
                    os.chmod(staged / relpath, stat.S_IMODE(found.st_mode))
            os.chmod(staged, 0o555)
            try:
                staged.rename(cache_dir_path)
            except OSError as e:
                if e.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
                return
            # Marking belongs to the commit's repair-capable check below. A restore's supplied
            # listing must never make this tree trusted or drive a cache write.
        finally:
            removal.clear_path(staged)


def _store_directory(
    path: pathlib.Path,
    hashed: listing.HashedDirectory,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    *,
    keep_existing_copy: bool,
    state_dir: pathlib.Path | None = None,
    verify: bool = False,
    before_remove: Callable[[pathlib.Path], None] | None = None,
) -> None:
    """Put a directory's files and its listing in the cache, then link it per mode.

    In SYMLINK mode the directory is replaced by a symlink to its cache tree; a FIFO, a socket
    or a device in it, which its listing leaves out, fails the commit before anything is removed
    (``_refuse_unstored_special_files``). With ``before_remove`` (a stage output's swap check)
    the directory is first renamed aside and checked there, and goes back when the check refuses
    (``_remove_checked``); without it, it is removed unchecked."""
    members = hashed["listing"]
    manifest = members["files"]
    # Cache individual files first, then the listing, at the directory's hash
    for entry in manifest:
        if _is_stored(cache_dir, entry["hash"]):
            continue
        file_path = path / entry["relpath"]
        cache_path = get_cache_path(cache_dir, entry["hash"])
        copy_to_cache(file_path, cache_path, executable=entry["isexec"], verify=verify)
    listing.store_object(cache_dir, hashed["record"]["hash"], hashed["data"])

    with restore_lock(path, state_dir) as lock_token:
        cache_dir_path = tree_path(cache_dir, hashed["record"]["hash"])
        if _links_whole_tree(checkout_modes, cache_dir_path):
            # SYMLINK mode: cache entire directory, symlink to it
            if not cache_dir_path.exists():
                _publish_tree(path, cache_dir_path, members, cache_dir)

            # A tree missing files from a copy a publisher was killed in stays so forever
            # otherwise: its name never changes, so this branch never revisits an existing tree.
            # These members came from hash_directory of the real output, so this is the one
            # repair-capable call that may write and mark the canonical listing.
            if not _ensure_tree_complete(
                cache_dir_path, members, cache_dir, repair=True, prediction=None
            ):
                quoted = shlex.quote(str(cache_dir_path))
                quoted_marker = shlex.quote(str(_tree_layout_marker(cache_dir_path)))
                raise exceptions.CacheRestoreError(
                    f"Cache tree {cache_dir_path} differs from what its listing records, or "
                    + "cannot be read, and cannot be repaired (a file's cache object is missing "
                    + "or holds other bytes than its key (changed outside Pivot), or this user "
                    + "cannot write the tree or its prefix directory (another user owns them, or "
                    + "the cache is read-only), or the filesystem refuses the tree's file lock), "
                    + "or it is marked for another listing whose hash is "
                    + "the same; remove the tree and its marker, or have their owner remove them, "
                    + "to let this commit publish the tree again: run "
                    + f"`find {quoted} -type d -exec chmod u+w {{}} +`, then `rm -rf {quoted}`, "
                    + f"then `rm -f {quoted_marker}`. "
                    + "Its root is read-only, so `rm -rf` alone fails, and `find` gives write to "
                    + "its directories alone: its files may be hard links of cache objects, which "
                    + "a chmod would change. The marker is a file beside the tree, which `rm -rf` "
                    + "of the tree leaves: kept, it names the listing the next tree at this path "
                    + "is trusted for"
                )

            # Before the output is removed: a refusal leaves it as the stage wrote it. The output
            # is walked whoever published the tree: a tree published before (by an earlier
            # commit, or by publish_hashed_output) says nothing of what the output holds now.
            try:
                holds_directory = stat.S_ISDIR(os.lstat(path).st_mode)
            except FileNotFoundError:  # nothing to remove: the tree is linked in its place
                holds_directory = False
            if holds_directory:
                _refuse_unstored_special_files(path)
            refuse_unregistered_link(cache_dir_path, path)
            if before_remove is None:
                removal.clear_path(path)
            else:
                _remove_checked(path, before_remove, lock_token)
            path.symlink_to(cache_dir_path.resolve())
        else:
            # HARDLINK/COPY modes: replace each file with link/copy from cache
            for entry in manifest:
                file_path = path / entry["relpath"]
                cache_path = get_cache_path(cache_dir, entry["hash"])
                staging_path = restore_staging_path(file_path)
                removal.clear_path(staging_path)
                _checkout_with_fallback(
                    file_path,
                    cache_path,
                    checkout_modes,
                    executable=entry["isexec"],
                    staging_path=staging_path,
                    keep_existing_copy=keep_existing_copy,
                )


def publish_hashed_output(
    path: pathlib.Path,
    hashed: FileHash | listing.HashedDirectory,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode] | None = None,
    *,
    state_dir: pathlib.Path | None = None,
    hashed_files: Mapping[str, os.stat_result] | None = None,
) -> None:
    """Copy an output whose hash is known into the cache, without linking the workspace path.

    A commit calls this before its naming-lock unit, so reading and copying a large output holds
    no lock a waiting collection could turn into a stall for every other commit. Inside the unit
    it calls ``store_hashed_output``: each object is then present (a cheap check), any a
    collection removed meanwhile is published again, and only then is the output linked and
    named. A file that was written since its hash is refused: ``copy_to_cache``'s ``verify``, with
    the stat ``hashed_files`` holds of it.
    """
    effective_modes = _resolve_checkout_modes(None, checkout_modes)
    stats = hashed_files or {}
    if "listing" not in hashed:
        assert hashed["isexec"] is not None, "a commit publishes a file it hashed"
        copy_to_cache(
            path,
            get_cache_path(cache_dir, hashed["hash"]),
            executable=hashed["isexec"],
            verify=True,
            hashed=stats.get(os.fspath(path)),
        )
        return
    members = hashed["listing"]
    for entry in members["files"]:
        if _is_stored(cache_dir, entry["hash"]):
            continue
        file_path = path / entry["relpath"]
        copy_to_cache(
            file_path,
            get_cache_path(cache_dir, entry["hash"]),
            executable=entry["isexec"],
            verify=True,
            hashed=stats.get(os.fspath(file_path)),
        )
    listing.store_object(cache_dir, hashed["record"]["hash"], hashed["data"])
    if effective_modes and effective_modes[0] == CheckoutMode.SYMLINK:
        cache_dir_path = tree_path(cache_dir, hashed["record"]["hash"])
        if not cache_dir_path.exists():
            with restore_lock(path, state_dir):
                if not cache_dir_path.exists():
                    _publish_tree(path, cache_dir_path, members, cache_dir)


def store_hashed_output(
    path: pathlib.Path,
    hashed: FileHash | listing.HashedDirectory,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode] | None = None,
    *,
    state_dir: pathlib.Path | None = None,
    verify: bool = False,
    before_remove: Callable[[pathlib.Path], None] | None = None,
) -> None:
    """Put an output whose hash is already known into the cache, then link it per mode.

    ``hashed`` must describe ``path``'s current contents; nothing is hashed again. Each file is
    copied into the cache once, a directory's listing beside them, and the workspace path is
    linked to the cache entry with the first checkout mode that works. Reaching COPY leaves the
    workspace file as it is, since it already holds the cached bytes. ``verify`` hashes any file
    it has to copy and refuses on a mismatch (``copy_to_cache``): a naming unit sets it, since
    its hash was taken before the unit and the file may have changed since. ``before_remove``
    checks a directory that SYMLINK mode replaces by a link to its cache tree
    (``_store_directory``); a file, and each file of a directory in the other modes, is replaced
    without it.
    """
    effective_modes = _resolve_checkout_modes(None, checkout_modes)
    if "listing" in hashed:
        _store_directory(
            path,
            hashed,
            cache_dir,
            effective_modes,
            keep_existing_copy=True,
            state_dir=state_dir,
            verify=verify,
            before_remove=before_remove,
        )
    else:
        assert hashed["isexec"] is not None, "a commit stores a file it hashed"
        _store_file(
            path,
            hashed["hash"],
            cache_dir,
            effective_modes,
            executable=hashed["isexec"],
            keep_existing_copy=True,
            state_dir=state_dir,
            verify=verify,
        )


class ForeseenRestores(NamedTuple):
    """What a prediction's restores read beside the disk (``restore_preflight_problem``,
    ``restore_problem``), one for each walk, as what the run's restores do stays for the rest of
    the run."""

    refused: Mapping[str, str]
    """The caches into which the run's registration refuses this process's links, as a
    prediction foresees it (``naming.check_use``, ``unregistered_roots``); empty for none."""
    workspace: workspace_mod.Foreseen
    """The walk's one view of the workspace as the run's writes so far leave it: the paths its
    removals delete, and each directory whose owner write bit a chmod of the run set, in which
    this user can then write: a cleanup's chmod (``removal.clear_problem``) and a file
    checkout's (``_checkout_problem``), each kept from the point the run sets it, whatever that
    restore meets after (``workspace.Foreseen.keep_write_bit``). The tracked restores' plans
    start its bits (``executor.core.MissingTrackedFiles``)."""
    state_dir: pathlib.Path
    """The run's project state directory, whose ``locks`` directory holds the lock of each
    restore the run makes (``restore_lock``): a stage output's, a run-cache row's and a tracked
    path's. A removal of an instance's outputs takes its locks in its stage's state directory
    (``remove_output_problem``)."""


class _Checkout(NamedTuple):
    """One file a restore links or copies out of the cache (``_file_checkouts``)."""

    target: pathlib.Path
    """The cache object it checks out, as the restore looks it up, else where a download
    publishes it (``held`` false)."""
    link: pathlib.Path
    """The workspace path it makes, as the restore's errors name it."""
    executable: bool
    """The owner execute bit the file needs, as its record holds it."""
    held: bool
    """Whether the cache holds ``target`` now."""
    recorded: DirManifestEntry | None
    """For a directory's member, its listing entry, which the restore checks its staged copy
    of the member against (``_directory_restore_mismatch``); None for a file."""


def _file_checkouts(
    path: pathlib.Path,
    output_hash: HashInfo,
    members: listing.DirListing | None,
    cache_dir: pathlib.Path,
) -> Iterator[_Checkout]:
    """Each file a restore of ``output_hash`` at ``path`` checks out one by one, as it does where
    it links no whole-directory tree, in its order: a file's object, with the bit
    ``output_hash`` records, named ``path`` (``_restore_file_from_cache``), or, for a directory,
    the object of each file of its listing ``members`` in listing order, with the bit its entry
    records, named ``path`` joined with its relpath (``_restore_directory_from_cache``). Each
    object is looked up as the restore looks it up (``resolve_cache_object_path``): the one the
    cache holds, else the configured cache's, where a download publishes it first (``held``
    false)."""
    if "nfiles" in output_hash:
        assert members is not None, "a directory is restored from its listing"
        files = (
            (path / entry["relpath"], entry["hash"], entry["isexec"], entry)
            for entry in members["files"]
        )
    else:
        files = iter(((path, output_hash["hash"], bool(output_hash["isexec"]), None),))
    for link, content_hash, executable, recorded in files:
        found = resolve_cache_object_path(cache_dir, content_hash, notice=False)
        target = found if found is not None else get_cache_path(cache_dir, content_hash)
        yield _Checkout(target, link, executable, held=found is not None, recorded=recorded)


def restore_preflight_problem(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    foreseen: ForeseenRestores | None,
    *,
    checkout_modes: list[CheckoutMode] | None = None,
    stale_cleanup: workspace_mod.Effects | None = None,
) -> OSError | None:
    """The checks a stage's restore makes before it calls ``restore_from_cache``, as reads tell,
    or the error the first one meets: the run makes them itself (``store.WorkspaceStore``'s
    ``_restore_target``, called by its ``restore_from_cache``) and a prediction makes the same
    call; a tracked file's restore makes none of them. The make of the directory ``path`` goes
    in (``_parent_dirs_problem``); the make of an entry beside ``path`` (``_write_problem``);
    then, for a single file, a cache object this user cannot read, where a checkout mode opens it
    (``_fstat_staged`` opens a link or a symlink, a copy reads it; a link mode whose object's
    owner execute bit is not the one the record holds is skipped unopened, ``_opens_object``),
    named by the object. A directory's restore removes the stale restore temporaries beside
    ``path`` once its whole tree is looked up, and the write check reads their chmods
    (``_stale_cleanup_foreseen``). Every check reads the workspace through ``foreseen``'s view,
    a prediction's (``ForeseenRestores.workspace``), on a trial of its write bits
    (``workspace.Foreseen.trial``), so ``stale_cleanup`` gains those bits, with the stale
    removal's chmods, and the entries that removal deletes, only where every check passes:
    ``restore_problem`` records them at the point of the call that removes them, so a tree lookup
    that fails first leaves none. The run's own call (``foreseen`` None) reads the disk through
    an empty view.
    """
    trial = workspace_mod.Foreseen.empty() if foreseen is None else foreseen.workspace.trial()
    problem = _parent_dirs_problem(path.parent, trial)
    if problem is not None:
        return problem
    stale = _stale_cleanup_foreseen(path.parent, trial) if "nfiles" in output_hash else []
    problem = _write_problem(path, trial, replaces="nfiles" not in output_hash)
    if problem is not None:
        return problem
    if "nfiles" not in output_hash:
        cache_path = resolve_cache_object_path(cache_dir, output_hash["hash"])
        if (
            cache_path is not None
            and not disk.DISK.access(cache_path, os.R_OK)
            and _opens_object(
                cache_path,
                bool(output_hash["isexec"]),
                _resolve_checkout_modes(None, checkout_modes),
            )
        ):
            return state_dir_mod.os_error(errno.EACCES, cache_path)
    if stale_cleanup is not None:
        stale_cleanup.writes.extend(trial.removal(path) for path in stale)
        stale_cleanup.writable.update(trial.bits())
    return None


class UnwritableDirectoryError(PermissionError):
    """``EACCES`` where a restore makes a directory, or an entry, in an existing directory this
    user cannot write in and search: ``filename`` names that directory, not what the restore
    would make there, which does not exist."""

    @override
    def __str__(self) -> str:
        return f"this user cannot write in {self.filename}"


def _parent_dirs_problem(directory: pathlib.Path, view: state_dir_mod.View) -> OSError | None:
    """The error a restore's make of ``directory``, with each missing directory above it, meets
    (``state_dir.made_dirs_problem``), as reads through ``view`` tell, or None. Where it cannot
    make one in the existing directory above it, which this user cannot write in and search,
    that directory is named (``UnwritableDirectoryError``), as ``_write_problem`` names it."""
    problem = state_dir_mod.made_dirs_problem(directory, view)
    if problem is None or problem.errno != errno.EACCES or problem.filename is None:
        return problem
    made = pathlib.Path(problem.filename)
    if view.lexists(made) or not state_dir_mod.is_dir_lenient(view, made.parent):
        return problem
    return UnwritableDirectoryError(errno.EACCES, os.strerror(errno.EACCES), os.fspath(made.parent))


def _write_problem(
    path: pathlib.Path, view: workspace_mod.Foreseen, *, replaces: bool
) -> OSError | None:
    """The error a restore's make of its entry beside ``path`` meets, as reads through ``view``
    tell, or None: a filesystem mounted read-only where that entry, and the rename onto ``path``,
    land (``EROFS``, named by ``path``): for a symlink at ``path``, the directory holding it, not
    the link's target (``state_dir.entry_on_read_only``); a directory this user cannot write in
    and search (``View.writable``; ``UnwritableDirectoryError``, named by the directory, since
    the entry, a staging name, does not exist), but where a file's restore ``replaces`` an entry
    and may make the directory writable (``_checkout_from_cache``,
    ``removal.chmod_makes_writable``). A directory still to be made is the restore's own to
    write in."""
    directory = path.parent
    if not state_dir_mod.is_dir_lenient(view, directory):
        return None
    if state_dir_mod.entry_on_read_only(view, path):
        return state_dir_mod.os_error(errno.EROFS, path)
    if view.writable(directory) or (
        replaces and view.lexists(path) and removal.chmod_makes_writable(directory, view)
    ):
        return None
    return UnwritableDirectoryError(errno.EACCES, os.strerror(errno.EACCES), os.fspath(directory))


@overload
def restore_problem(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    foreseen: ForeseenRestores,
    *,
    published: Published,
    members: listing.DirListing | None = None,
    checkout_modes: list[CheckoutMode] | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    held_only: Literal[False] = False,
    stale_cleanup: workspace_mod.Effects | None = None,
) -> restore_record.Restored | OSError | exceptions.CacheError: ...


@overload
def restore_problem(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    foreseen: ForeseenRestores,
    *,
    published: Published,
    members: listing.DirListing | None = None,
    checkout_modes: list[CheckoutMode] | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    held_only: Literal[True],
    stale_cleanup: workspace_mod.Effects | None = None,
) -> restore_record.Restored | OSError | exceptions.CacheError | Literal[False]: ...


def restore_problem(  # noqa: PLR0913 - the output beside how its restore checks it out
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    foreseen: ForeseenRestores,
    *,
    published: Published,
    members: listing.DirListing | None = None,
    checkout_modes: list[CheckoutMode] | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    held_only: bool = False,
    stale_cleanup: workspace_mod.Effects | None = None,
) -> restore_record.Restored | OSError | exceptions.CacheError | Literal[False]:
    """What ``restore_from_cache`` of ``output_hash`` at ``path``, with its lock in
    ``foreseen.state_dir``, meets before it writes, as reads tell, in its order: the error it
    raises, False where it returns False, or the entry it writes (``restore_record.Restored``,
    with each symlink its checkout makes and the real path it names; ``unchanged`` where a
    file's entry already is its checkout, which it leaves as it stands): the one predictor of
    that call, for a stage's restore and a tracked file's alike. A stage's restore makes its own
    checks before the call (``restore_preflight_problem``).

    For a directory, the lookup of the cache's whole tree of it (``restore_tree``, with
    ``foreseen.refused``), an ``OSError`` of which comes first. Then the make of the directory
    ``path`` goes in (``_parent_dirs_problem``); for a directory, the read of that directory for
    its stale temporaries, and their removal, which refuses nothing: ``stale_cleanup`` gives the
    entries it deletes and the directories it makes writable, as a stage's checks before the
    call foresaw them (``restore_preflight_problem``), and without it (a tracked restore, which
    makes no such checks) the removal is foreseen here; the make of the lock's directory and the
    open of its lock (``restore_lock``). Then the removal of what a killed restore left
    (``_cleanup_problem``).
    Then each link or copy it checks out with ``checkout_modes``, in its order, and the rename of
    the entry at ``path`` aside before the staged entry takes its place (``_checkouts_problem``,
    ``removal.swap_problem``); a file whose entry at ``path`` already is the checkout of a mode it
    tries is left as it is, with no staged entry and no rename (``_already_checked_out``). An
    object the cache does not hold yet is foreseen as the run's download publishes it, read-only
    and not executable. Then the removal of the bytecode an import cached of a module source it
    restores (``bytecode.of_source``; of a directory's, only outside it, ``bytecode.outside``),
    whose failure fails the call once its entry is written, so ``foreseen.workspace`` then
    records that entry too. Each entry the call deletes is gone, and each directory it makes
    writable stays writable, for the rest of the run, so ``foreseen.workspace`` records it where
    the call does so, whatever the call meets after: in the stale temporaries' removal
    (``_stale_cleanup_foreseen``), in its cleanup (``_cleanup_problem``), in the sweep of the
    prefix directory where it marks the whole tree it checks (``_foresee_mark``), in the removal
    of the bytecode and, a write bit only, at a file's first staged entry (``_checkout_problem``).

    ``held_only`` says that only the objects the cache holds, and those the run's reads before
    it put there (``published``: its downloads and the listings its reads of older locks store),
    are available (a tracked restore's, which downloads nothing): an object missing where the
    call looks it up gives False, before the make of the directory for a file's object or a
    directory's members where no whole tree is looked up, and, where one is, as the call falls
    back from that tree to its members. Without it the caller has found every object available
    (a stage's, ``store.cache_contains``), so no presence is read and False never comes."""
    modes = _resolve_checkout_modes(None, checkout_modes)
    directory = path.parent
    try:
        tree = (
            restore_tree(output_hash, cache_dir, modes, foreseen.refused)
            if "nfiles" in output_hash
            else None
        )
        if held_only and tree is None and _unpublished(output_hash, members, published):
            return False
    except OSError as error:
        return error
    view = foreseen.workspace
    problem = _parent_dirs_problem(directory, view)
    if problem is not None:
        return problem
    if (
        "nfiles" in output_hash
        and state_dir_mod.is_dir_lenient(view, directory)
        and not view.access(directory, os.R_OK)
    ):
        # A directory restore lists the directory for its stale temporaries before it locks
        return state_dir_mod.os_error(errno.EACCES, directory)
    if "nfiles" in output_hash:
        if stale_cleanup is None:
            view.remove(_stale_cleanup_foreseen(directory, view))
        else:
            view.apply(stale_cleanup)
    problem = _restore_lock_problem(path, foreseen.state_dir, view) or _cleanup_problem(
        path, output_hash, before_swap, foreseen
    )
    if problem is not None:
        return problem
    try:
        found = _checkouts_problem(
            path,
            output_hash,
            cache_dir,
            members,
            modes,
            foreseen,
            tree,
            published,
            held_only=held_only,
        )
    except OSError as error:
        # A read of the whole tree (its lock file, its entries), which the restore raises
        return error
    if found is None:
        size = published.file_size(output_hash["hash"])
        restored = restore_record.Restored(output_hash, None, size=size, unchanged=True)
        compiled = bytecode.of_source(path)
    elif not isinstance(found, dict):
        return found
    elif "nfiles" in output_hash:
        problem = removal.swap_problem(path, view)
        if problem is not None:
            return problem
        assert members is not None, "a directory is restored from its listing"
        restored = restore_record.Restored(output_hash, members, checkouts=found)
        compiled = bytecode.outside(path, (entry["relpath"] for entry in members["files"]))
    else:
        size = published.file_size(output_hash["hash"])
        restored = restore_record.Restored(output_hash, None, size=size, checkouts=found)
        compiled = bytecode.of_source(path)
    removed = list[pathlib.Path]()
    problem = bytecode.removal_problem(compiled, view, removed)
    if problem is not None:
        # The restore wrote its entry before its removal of the bytecode failed
        view.restore(path, restored)
    view.remove(removed)
    return restored if problem is None else problem


class _CheckedOut(NamedTuple):
    """The mode in which one file's checkout leaves it (``_checkout_problem``)."""

    mode: CheckoutMode
    held: os.stat_result | None
    """The status of the cache object it checks out, where the cache holds it now."""
    unchanged: bool = False
    """Whether the entry already is that checkout, which the restore leaves as it stands
    (``_already_checked_out``)."""


def _cleanup_problem(
    path: pathlib.Path,
    output_hash: HashInfo,
    before_swap: Callable[[pathlib.Path], None] | None,
    foreseen: ForeseenRestores,
) -> OSError | None:
    """The error the restore of ``output_hash`` at ``path`` meets as it removes, under its lock,
    what a killed restore left beside ``path``, as reads tell (``removal.clear_problem``), or
    None: a file's staging entry (``restore_staging_path``, ``_restore_file_from_cache``); a
    directory's target-tagged temporaries, as the view lists its directory (``View.entries``),
    keeping each backup ``before_swap`` refuses (``_cleanup_fresh_restore_orphans``,
    ``_backup_refusal``), where the disk's directory is the one the restore lists
    (``Foreseen.untouched``): one a restore of the run makes or writes holds none. Each entry a
    removal deletes, also before it fails, and each chmod of a directory it makes, stay in
    ``foreseen.workspace``, whatever the restore meets after it."""
    directory = path.parent
    if not state_dir_mod.is_dir_lenient(foreseen.workspace, directory):
        return None
    token = _target_token(path, foreseen.workspace)
    if "nfiles" not in output_hash:
        orphans = iter(((restore_staging_path(path, token), False),))
    elif foreseen.workspace.untouched(directory):
        orphans = _fresh_restore_orphans(path, token, foreseen.workspace)
    else:
        return None
    for orphan, backup in orphans:
        if backup and _backup_refusal(orphan, before_swap) is not None:
            continue
        removed = list[pathlib.Path]()
        try:
            problem = removal.clear_problem(orphan, foreseen.workspace, removed)
        finally:
            foreseen.workspace.remove(removed)
        if problem is not None:
            return problem
    return None


def _opens_object(
    cache_path: pathlib.Path,
    executable: bool,
    checkout_modes: list[CheckoutMode],
) -> bool:
    """Whether ``_checkout_with_fallback`` with ``checkout_modes`` opens the object at
    ``cache_path`` for a file whose record holds ``executable``: a copy does, and so does a link
    mode where the object's owner execute bit is the record's; where every mode is a link mode
    and the bit differs, it refuses the collision unopened (``_mode_collision_error``)."""
    try:
        cached_isexec = bool(disk.DISK.stat(cache_path).st_mode & stat.S_IXUSR)
    except OSError:
        return True
    return cached_isexec == executable or any(mode is CheckoutMode.COPY for mode in checkout_modes)


def _restore_lock_problem(
    path: pathlib.Path, state_dir: pathlib.Path, view: state_dir_mod.View
) -> OSError | None:
    """The error the restore of ``path`` meets taking its lock in ``state_dir`` (``restore_lock``),
    as reads through ``view`` tell: the make of the ``locks`` directory, the open of the lock
    file (``artifact_lock.open_problem``, the same open), then the filesystem's refusal of its
    ``flock()`` (``artifact_lock.flock_refused``, through ``view`` where that open lands), the
    error ``take_flock`` raises. A lock another process holds only waits."""
    lock_dir = state_dir / "locks"
    problem = state_dir_mod.made_dirs_problem(lock_dir, view)
    if problem is not None:
        return problem
    lock_file = lock_dir / f"{_RESTORE_LOCK_PREFIX}{_target_token(path, view)}"
    return artifact_lock.open_problem(lock_file, view) or artifact_lock.flock_refused(
        lock_file, view
    )


def _checkouts_problem(  # noqa: PLR0913 - the output beside how its restore checks it out
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    members: listing.DirListing | None,
    checkout_modes: list[CheckoutMode],
    foreseen: ForeseenRestores,
    tree: pathlib.Path | None,
    published: Published,
    *,
    held_only: bool,
) -> dict[str, restore_record.Checkout] | OSError | exceptions.CacheError | Literal[False] | None:
    """The first refusal ``_checkout_with_fallback`` meets checking out each of the restore's
    links and copies, before it writes, as reads tell; see ``restore_problem``. Else how the
    checkout leaves each file (``restore_record.Checkout``), by its relpath in the restored entry
    (empty for the entry itself): its mode, its object (the real path a symlink names), and the
    time a copy keeps. ``tree`` is the whole tree a directory's
    restore starts from (``restore_tree``). Where the restore links it as it is
    (``_complete_tree``, whose check of an unmarked tree, and its mark, are foreseen in
    ``foreseen.workspace``), it is refused where its cache's links are (``link_refusal``), else
    opens no object and makes the one symlink to the tree's real path. Where the symlink to it
    cannot be made in the directory (``_write_problem``) or its swap fails
    (``removal.swap_problem``), the restore goes file by file, as
    ``_restore_directory_from_cache`` falls back: with ``held_only``, a member's object neither
    held nor published (``_unpublished``) then gives False, where the restore returns False. A
    directory restored file by file then makes its staging directory beside ``path``
    (``tempfile.mkdtemp``); a file's restore makes its staged entry there for each mode
    (``_write_problem``) and renames it over ``path``, except where the entry at ``path`` already
    is that mode's checkout (``_checkout_problem``). Each file is checked out in the restore's
    order (``_file_checkouts``), a SYMLINK checkout naming its object's real path. Where the
    restore makes hard links, the place they land is read once (``_link_place``). None where a
    file's entry at ``path`` already is its checkout, which the restore leaves as it stands. A
    directory restored file by file then checks its staging against the listing
    (``_directory_restore_mismatch``): each member's object's size, as the cache holds it now,
    then its content hash where an output check of the walk found a file that is the object's
    inode changed (``workspace.Foreseen.changed_hash``, the hash it read), as an edit through a
    hard link of the object leaves it; an object changed any other way only the restore's own
    read tells. An ``OSError`` of a read of the tree is raised."""
    if tree is not None:
        assert members is not None, "a directory is restored from its listing"
        complete = _complete_tree(
            tree, members, cache_dir, stat_files=True, prediction=foreseen.workspace
        )
        if complete is not None:
            refusal = link_refusal(tree, path, foreseen.refused)
            if refusal is not None:
                return refusal
            if (
                _write_problem(path, foreseen.workspace, replaces=False) is None
                and removal.swap_problem(path, foreseen.workspace) is None
            ):
                return {
                    "": restore_record.Checkout(
                        CheckoutMode.SYMLINK, pathlib.Path(disk.DISK.realpath(complete))
                    )
                }
        if held_only and _unpublished(output_hash, members, published):
            return False
    staging = _write_problem(path, foreseen.workspace, replaces="nfiles" not in output_hash)
    if staging is not None and "nfiles" in output_hash:
        return staging
    # A file's checkout chmods a directory it may not write in, at its first staged entry
    rescued = (
        path.parent
        if staging is None
        and "nfiles" not in output_hash
        and state_dir_mod.is_dir_lenient(foreseen.workspace, path.parent)
        and not foreseen.workspace.writable(path.parent)
        else None
    )
    place: _LinkPlace | None = None
    checkouts = dict[str, restore_record.Checkout]()
    mismatch: str | None = None
    for checkout in _file_checkouts(path, output_hash, members, cache_dir):
        modes = checkout_modes
        refusal = link_refusal(checkout.target, checkout.link, foreseen.refused)
        if refusal is not None:
            copied = refused_link_modes(checkout_modes)
            if copied is None:
                return refusal
            modes = copied
        if place is None and CheckoutMode.HARDLINK in modes:
            place = _link_place(path.parent, foreseen.workspace)
        chosen = _checkout_problem(
            checkout,
            modes,
            place,
            staging,
            rescued,
            foreseen.workspace,
            in_place="nfiles" not in output_hash,
        )
        if not isinstance(chosen, _CheckedOut):
            return chosen
        if chosen.unchanged:
            return None
        if mismatch is None and checkout.recorded is not None and chosen.held is not None:
            mismatch = _member_mismatch(
                checkout.recorded,
                chosen.held.st_size,
                functools.partial(foreseen.workspace.changed_hash, chosen.held),
            )
        relpath = "" if checkout.link == path else checkout.link.relative_to(path).as_posix()
        if chosen.mode is CheckoutMode.SYMLINK:
            target = pathlib.Path(disk.DISK.realpath(checkout.target))
        else:
            target = checkout.target
        kept = (
            chosen.held.st_mtime
            if chosen.mode is CheckoutMode.COPY and chosen.held is not None
            else None
        )
        checkouts[relpath] = restore_record.Checkout(chosen.mode, target, kept)
    if mismatch is not None:
        return exceptions.CacheRestoreError(
            f"Cannot restore {path}: staged directory does not match its recorded listing: "
            + mismatch
        )
    return checkouts


def _checkout_problem(  # noqa: PLR0913 - the checkout beside where its staged entry lands
    checkout: _Checkout,
    checkout_modes: list[CheckoutMode],
    place: _LinkPlace | None,
    staging: OSError | None,
    rescued: pathlib.Path | None,
    workspace: workspace_mod.Foreseen,
    *,
    in_place: bool,
) -> _CheckedOut | OSError | exceptions.CacheError:
    """The checkout mode ``_checkout_with_fallback`` of ``checkout`` with ``checkout_modes``
    leaves the file in, with the status of the object where the cache holds it, or the refusal
    it meets, as
    reads tell, mode by mode, as it falls back from a mode that fails with ``FALLBACK_ERRNO`` and
    raises the last one's: a link mode skipped where the object's owner execute bit is not the
    one its record holds, the last one refused (``_mode_collision_error``); a hard link into
    ``place`` across devices or mount points (``EXDEV``) or refused by the kernel's protected
    hard links (``EPERM``, ``_hardlink_problem``), named by the object and the link; the make of
    its staged entry, ``staging`` (a single file's, ``_write_problem``); the open of the object
    every mode makes (``regular_file.open_regular_file``: a link's staged entry is opened through
    it, a copy reads it), named by the object. Where a mode's staged entry meets a permission
    error in ``rescued``, the directory a file's restore may make writable, the checkout makes it
    writable there (``_checkout_from_cache``), and ``workspace`` keeps that bit. An object the
    cache does not hold yet is read as the run's download publishes it: read-only, not
    executable, in the cache's own directory. What only the attempt tells (a filesystem that
    makes no hard link, an object at its filesystem's link limit, a full disk) is the run's
    alone.

    ``in_place`` says that the checkout's link is the restored path itself, a single file's,
    whose staged entry the mode that makes it renames over that path: each mode it tries first
    reads whether the entry there already is its checkout, which it then leaves as it is, staging
    nothing and setting no bit (``_already_checked_out``, the run's own test), and the mode that
    makes its entry meets the rename's swap (``removal.swap_problem``), whose refusal (``EPERM``)
    falls back to the next mode as the run's does. Without it the link names a directory's
    member, which the restore stages in a fresh directory of its own."""
    try:
        found = disk.DISK.stat(checkout.target) if checkout.held else None
    except OSError as error:
        return error
    cached_isexec = found is not None and bool(found.st_mode & stat.S_IXUSR)
    for i, mode in enumerate(checkout_modes):
        is_last = i == len(checkout_modes) - 1
        if mode in (CheckoutMode.HARDLINK, CheckoutMode.SYMLINK) and (
            cached_isexec != checkout.executable
        ):
            if is_last:
                return _mode_collision_error(
                    checkout.target,
                    checkout.link,
                    cached_isexec=cached_isexec,
                    executable=checkout.executable,
                )
            continue
        if (
            in_place
            and _already_checked_out(checkout.link, checkout.target, mode, workspace) is not None
        ):
            return _CheckedOut(mode, found, unchanged=True)
        problem = (
            _hardlink_problem(checkout, found, place)
            if mode == CheckoutMode.HARDLINK and place is not None
            else None
        ) or staging
        if rescued is not None and (problem is None or problem.errno == errno.EPERM):
            workspace.keep_write_bit(rescued)
        if problem is None and found is not None:
            try:
                os.close(disk.DISK.open_regular(checkout.target))
            except OSError as error:
                problem = error
        if problem is None and in_place:
            problem = removal.swap_problem(checkout.link, workspace)
        if problem is None:
            return _CheckedOut(mode, found)
        if problem.errno not in FALLBACK_ERRNO or is_last:
            return problem
    raise AssertionError("the last checkout mode returns or raises")


class _LinkPlace(NamedTuple):
    """Where a restore's hard links land (``_link_place``): the device and the mount point of the
    nearest existing directory at or above the directory they go in; None for one no read tells."""

    device: int | None
    point: bytes | None


def _link_place(directory: pathlib.Path, view: state_dir_mod.View) -> _LinkPlace:
    """Where hard links into ``directory`` land, read once for a restore's links, through
    ``view``: at the nearest directory at or above it that stands once the run's earlier writes
    ran, on its device and by the mount point of where it resolves (``View.resolve``), so a
    symlink those writes remove, which the restore makes a directory in its place, never
    stands for that directory."""
    nearest = _nearest_existing(directory, view)
    try:
        device: int | None = view.stat(nearest).st_dev
    except OSError:
        device = None
    return _LinkPlace(device, mounts.mount_point(mounts.read_mounts(), view.resolve(nearest)))


def _hardlink_problem(
    checkout: _Checkout, found: os.stat_result | None, place: _LinkPlace
) -> OSError | None:
    """The error ``os.link`` of ``checkout``'s object to ``place`` meets, as reads tell: another
    device, or another mount point, as the kernel refuses a link between two mounts even of one
    filesystem (bind mounts share a device; ``mounts.mount_point``), than the object's
    (``EXDEV``); an object another user owns that this user cannot read and write, where the
    kernel protects hard links (``EPERM``, ``fs.protected_hardlinks``). Named by the object and
    the link, as the checkout names it (``_checkout_with_fallback``)."""
    source = checkout.target if found is not None else _nearest_existing(checkout.target, disk.DISK)
    try:
        target_dev: int | None = (
            found.st_dev if found is not None else disk.DISK.stat(source).st_dev
        )
    except OSError:
        # No read tells the device; the run's own link does
        target_dev = None
    target_point = mounts.mount_point(mounts.read_mounts(), source)
    crossed = (
        target_dev is not None and place.device is not None and target_dev != place.device
    ) or (target_point is not None and place.point is not None and target_point != place.point)
    if crossed:
        number = errno.EXDEV
    elif (
        found is not None
        and found.st_uid != os.geteuid()
        and os.geteuid() != 0
        and _protected_hardlinks()
        and not disk.DISK.access(checkout.target, os.R_OK | os.W_OK)
    ):
        number = errno.EPERM
    else:
        return None
    return OSError(
        number, os.strerror(number), os.fspath(checkout.target), None, os.fspath(checkout.link)
    )


def _nearest_existing(path: pathlib.Path, view: state_dir_mod.View) -> pathlib.Path:
    """``path``, or the nearest directory above it that stands, as ``view`` reads it."""
    while not view.lexists(path) and path.parent != path:
        path = path.parent
    return path


@functools.cache
def _protected_hardlinks() -> bool:
    """Whether the kernel refuses a hard link to a file another user owns that the linking user
    cannot read and write (``/proc/sys/fs/protected_hardlinks``); False where that cannot be
    read."""
    try:
        return pathlib.Path("/proc/sys/fs/protected_hardlinks").read_text().strip() == "1"
    except OSError:
        return False


def restore_from_cache(
    path: pathlib.Path,
    output_hash: HashInfo,
    cache_dir: pathlib.Path,
    checkout_mode: CheckoutMode | None = None,
    checkout_modes: list[CheckoutMode] | None = None,
    state_dir: pathlib.Path | None = None,
    *,
    lock_token: str | None = None,
    members: listing.DirListing | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    recorded: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    stop: threading.Event | None = None,
) -> bool:
    """Restore file or directory from cache. Returns True if successful.

    A module source it restores loses the bytecode an import cached of it (``bytecode.remove``):
    a file's at each place, a directory member's outside the directory (``bytecode.outside``).
    A removal of it that fails raises, once the entry is restored.

    Args:
        path: Target path to restore to
        output_hash: Hash info for the cached output
        cache_dir: Cache directory
        checkout_mode: Single link mode, with no fallback except that a hard link refused with
            EMLINK is copied. Takes precedence over checkout_modes.
        checkout_modes: Ordered list of link modes to try with fallback on failure; a hard link
            refused with EMLINK is copied whatever the order is.
        state_dir: State directory for restore locks and crash cleanup.
        lock_token: Target token yielded by an already-held restore_lock for path.
        members: A directory's listing, already read (a committed listing file); None reads
            the cache's listing object, and a directory whose listing the cache lacks is not
            restored.
        before_swap: Checks the entry the restore removes once the replacement is built, just
            before it takes ``path``. It is passed where that entry is: renamed aside, beside
            ``path``, when a directory replaces it or it is a directory, so no writer that names
            files by path can add one to it after the check; else ``path`` itself, which a file
            replaces atomically. When it raises, the entry is left at ``path`` and the error
            propagates. Not called when nothing is at ``path``.
        recorded: Receives ``(path, stat, hash)`` for each file restored, for the caller to
            record in a StateDB. A write after the restore does not match its stat
            (``stat_in_place``).
        stop: Once set, a wait for ``path``'s restore lock ends with ``exceptions.RunStopped``.
    """
    effective_modes = _resolve_checkout_modes(checkout_mode, checkout_modes)
    if lock_token is not None and state_dir is None:
        raise ValueError("state_dir is required when lock_token is set")

    if "nfiles" in output_hash:
        if members is None:
            members = cached_listing(cache_dir, output_hash, published=None)
            if members is None:
                return False
        return _restore_directory_from_cache(
            path,
            output_hash,
            members,
            cache_dir,
            effective_modes,
            state_dir,
            lock_token=lock_token,
            before_swap=before_swap,
            recorded=recorded,
            stop=stop,
        )
    return _restore_file_from_cache(
        path,
        output_hash,
        cache_dir,
        effective_modes,
        state_dir,
        lock_token=lock_token,
        before_swap=before_swap,
        recorded=recorded,
        stop=stop,
    )


def _restore_file_from_cache(
    path: pathlib.Path,
    output_hash: FileHash,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    state_dir: pathlib.Path | None = None,
    *,
    lock_token: str | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    recorded: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    stop: threading.Event | None = None,
) -> bool:
    """Restore single file from cache, with the executable bit ``output_hash`` records; a record
    written before Pivot recorded the bit (``isexec`` None) restores non-executable. Then remove
    the bytecode an import cached of it, where it is a module source (``bytecode.remove``).

    With a state_dir, holds path's restore lock (a wait for it ends with
    ``exceptions.RunStopped`` once ``stop`` is set) and stages the file under one name tagged
    with path's token, so the next restore removes what a killed one left.
    """
    cache_path = resolve_cache_object_path(cache_dir, output_hash["hash"])
    if cache_path is None:
        return False

    executable = bool(output_hash["isexec"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if state_dir is None:
        staged = _checkout_with_fallback(
            path, cache_path, checkout_modes, executable=executable, before_swap=before_swap
        )
        bytecode.remove(bytecode.of_source(path))
        if recorded is not None:
            recorded.append((path, staged, output_hash["hash"]))
        return True

    if lock_token is None:
        with restore_lock(path, state_dir, stop=stop) as held_token:
            return _restore_file_from_cache(
                path,
                output_hash,
                cache_dir,
                checkout_modes,
                state_dir,
                lock_token=held_token,
                before_swap=before_swap,
                recorded=recorded,
            )

    staging_path = restore_staging_path(path, lock_token)
    removal.clear_path(staging_path)
    staged = _checkout_with_fallback(
        path,
        cache_path,
        checkout_modes,
        executable=executable,
        staging_path=staging_path,
        before_swap=before_swap,
    )
    bytecode.remove(bytecode.of_source(path))
    if recorded is not None:
        recorded.append((path, staged, output_hash["hash"]))
    return True


def _directory_restore_mismatch(path: pathlib.Path, members: listing.DirListing) -> str | None:
    found = set[str]()
    found_dirs = set[str]()
    pending = [path]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                child = pathlib.Path(entry.path)
                relpath = str(child.relative_to(path))
                if entry.is_dir(follow_symlinks=False):
                    found_dirs.add(relpath)
                    pending.append(child)
                else:
                    found.add(relpath)
    expected = {entry["relpath"] for entry in members["files"]}
    count = f"expected {len(expected)} file(s), found {len(found)}"
    missing = expected - found
    if missing:
        return f"missing file {min(missing, key=os.fsencode)!r} ({count})"
    unexpected = found - expected
    if unexpected:
        return f"unexpected file {min(unexpected, key=os.fsencode)!r} ({count})"
    expected_dirs = _restored_dirs(members)
    missing_dirs = expected_dirs - found_dirs
    if missing_dirs:
        return f"missing directory {min(missing_dirs, key=os.fsencode)!r}"
    unexpected_dirs = found_dirs - expected_dirs
    if unexpected_dirs:
        return f"unexpected directory {min(unexpected_dirs, key=os.fsencode)!r}"
    for entry in members["files"]:
        member = path / entry["relpath"]
        member_stat = member.stat()
        if not stat.S_ISREG(member_stat.st_mode):
            return f"file {entry['relpath']!r} is not a regular file"
        if bool(member_stat.st_mode & stat.S_IXUSR) != entry["isexec"]:
            return f"file {entry['relpath']!r} has a different executable bit"
        mismatch = _member_mismatch(
            entry, member_stat.st_size, lambda member=member: hash_file(member)[0]
        )
        if mismatch is not None:
            return mismatch
    return None


def _member_mismatch(
    entry: DirManifestEntry, size: int, content_hash: Callable[[], str | None]
) -> str | None:
    """What a directory restore's check of its staging (``_directory_restore_mismatch``) finds
    unlike the listing ``entry`` in the staged member: its size ``size``, then its content hash,
    as ``content_hash`` reads it (None where no read tells it), else None."""
    if "size" in entry and size != entry["size"]:
        return f"file {entry['relpath']!r} has size {size}, expected {entry['size']}"
    actual = content_hash()
    if actual is not None and actual != entry["hash"]:
        return f"file {entry['relpath']!r} has content hash {actual}, expected {entry['hash']}"
    return None


def _restore_directory_from_cache(
    path: pathlib.Path,
    output_hash: DirHash,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    state_dir: pathlib.Path | None = None,
    *,
    lock_token: str | None = None,
    before_swap: Callable[[pathlib.Path], None] | None = None,
    recorded: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    stop: threading.Event | None = None,
) -> bool:
    """Restore a directory atomically. ``recorded`` and ``stop`` are as ``restore_from_cache``
    says: each file's stat is taken in the tree or staging directory, before the swap puts it in
    place. Then remove the bytecode an import cached of each module source it holds outside the
    directory (``bytecode.outside``)."""
    cache_dir_path = restore_tree(output_hash, cache_dir, checkout_modes)
    if cache_dir_path is None and _object_missing(output_hash, members, cache_dir):
        return False

    path.parent.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_restore_temps(path.parent)

    if state_dir is not None and lock_token is None:
        with restore_lock(path, state_dir, stop=stop) as held_token:
            return _restore_directory_from_cache(
                path,
                output_hash,
                members,
                cache_dir,
                checkout_modes,
                state_dir,
                lock_token=held_token,
                before_swap=before_swap,
                recorded=recorded,
            )

    target_token = lock_token or _restore_target_token(path)
    if lock_token is not None:
        _cleanup_fresh_restore_orphans(path, target_token, before_swap)
    restore_prefix = f"{_RESTORE_TEMP_PREFIX}{target_token}."

    if cache_dir_path is not None:
        marker = _tree_layout_marker(cache_dir_path)
        if _ensure_tree_complete(cache_dir_path, members, cache_dir, repair=False, prediction=None):
            # A whole tree shows the problem named before gone, so it is named again if it comes
            # back while the marker keeps its state (missing again, as it was).
            read_warnings.forget(logger, marker)
        else:
            # This is the same content check as _store_directory, but a restore never repairs.
            # A tree that does not match its canonical marker is restored file by file when its
            # individual objects are available.
            read_warnings.warn_once(
                logger,
                marker,
                read_warnings.mtime_ns(marker),
                f"Cache tree {cache_dir_path} does not match its canonical listing marker, or "
                + f"cannot be read; a restore never repairs it, restoring {path} file by file",
            )
            cache_dir_path = None
            if _object_missing(output_hash, members, cache_dir):
                return False

    if cache_dir_path is not None:
        temp_symlink = path.parent / f"{restore_prefix}symlink_{secrets.token_hex(4)}"
        linked = False
        try:
            tree_files = (
                [
                    (path / entry["relpath"], file_stat, entry["hash"])
                    for entry, file_stat in zip(
                        members["files"], _tree_file_stats(cache_dir_path, members), strict=True
                    )
                ]
                if recorded is not None
                else []
            )
            refuse_unregistered_link(cache_dir_path, path)
            temp_symlink.symlink_to(cache_dir_path.resolve())
            if before_swap is None:
                removal.clear_path(path)
                temp_symlink.replace(path)
            else:
                _swap_in(temp_symlink, path, _backup_path(path, target_token), before_swap)
            if recorded is not None:
                recorded.extend(tree_files)
            linked = True
        except OSError as error:
            logger.debug(f"Symlink creation failed, will try file-by-file: {error}")
            if _object_missing(output_hash, members, cache_dir):
                return False
        finally:
            if temp_symlink.is_symlink():
                temp_symlink.unlink()
        if linked:
            # Outside the try: a failed removal fails the restore, whose link stands, rather
            # than restoring the directory again file by file
            bytecode.remove(bytecode.outside(path, (e["relpath"] for e in members["files"])))
            return True

    temp_path = pathlib.Path(tempfile.mkdtemp(prefix=restore_prefix, dir=path.parent))
    restored = list[tuple[pathlib.Path, os.stat_result, str]]()
    try:
        resolved_temp = temp_path.resolve()
        cache_root = resolve_cache_root(cache_dir)
        for file_count, entry in enumerate(members["files"], start=1):
            file_cache_path = resolve_cache_object_path(cache_dir, entry["hash"])
            if file_cache_path is None:
                return False
            file_path = temp_path / entry["relpath"]
            if not file_path.resolve().is_relative_to(resolved_temp):
                raise exceptions.SecurityValidationError(
                    f"Manifest contains path traversal: {entry['relpath']!r}"
                )
            file_path.parent.mkdir(parents=True, exist_ok=True)
            staged = _checkout_with_fallback(
                file_path,
                file_cache_path,
                checkout_modes,
                executable=entry["isexec"],
                display_path=path / entry["relpath"],
                cache_root=cache_root,
            )
            restored.append((path / entry["relpath"], staged, entry["hash"]))
            if file_count % 100 == 0:
                try:
                    os.utime(temp_path, None)
                except OSError as e:
                    logger.debug(f"mtime refresh failed (may be NFS with root_squash): {e}")

        for relpath in members["empty_dirs"]:
            _empty_dir_path(temp_path, relpath).mkdir(parents=True, exist_ok=True)

        try:
            os.utime(temp_path, None)
        except OSError as e:
            logger.debug(f"mtime refresh failed (may be NFS with root_squash): {e}")

        if CheckoutMode.COPY in checkout_modes:
            try:
                os.chmod(temp_path, 0o755)
                for item in temp_path.rglob("*"):
                    if item.is_dir() and not item.is_symlink():
                        os.chmod(item, 0o755)
            except OSError as e:
                logger.debug(f"chmod failed (may be NFS with root_squash): {e}")

        mismatch = _directory_restore_mismatch(temp_path, members)
        if mismatch is not None:
            raise exceptions.CacheRestoreError(
                f"Cannot restore {path}: staged directory does not match its recorded listing: "
                + mismatch
            )

        _swap_in(temp_path, path, _backup_path(path, target_token), before_swap)
        bytecode.remove(bytecode.outside(path, (e["relpath"] for e in members["files"])))
        if recorded is not None:
            recorded.extend(restored)
        return True
    finally:
        if temp_path.exists():
            removal.clear_path(temp_path)


def _backup_path(path: pathlib.Path, token: str) -> pathlib.Path:
    """A fresh name beside ``path`` to rename it to while a restore swaps in its replacement (or
    a stage write removes it without ``_locked_backup_path``), tagged with ``path``'s restore
    token so the next directory restore of ``path`` removes an orphan. No file restore or stage
    write looks for it: a killed one's backup stays beside ``path`` until a directory restore."""
    return path.parent / f"{_BACKUP_TEMP_PREFIX}{token}.{secrets.token_hex(4)}"


def _locked_backup_path(path: pathlib.Path, token: str) -> pathlib.Path:
    """The one name beside ``path`` that a stage write holding ``path``'s restore lock renames an
    old directory output to (``_remove_checked``), so the next stage write of ``path`` finds a
    killed one's backup with one ``lstat``. It carries the restore token too, so a directory
    restore of ``path`` considers it like any other backup."""
    return path.parent / f"{_BACKUP_TEMP_PREFIX}{token}.old"


# rename() errors from a filesystem that cannot give this entry another name in its directory:
# overlayfs with redirect_dir off (the default on many kernels) for a directory on a lower layer
# (EXDEV), and filesystems that do not rename it at all (ENOTSUP, EOPNOTSUPP).
_NO_RENAME_ERRNO = frozenset({errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP})


def _rename_aside(path: pathlib.Path, backup_path: pathlib.Path) -> bool:
    """Rename the entry at ``path`` to ``backup_path``; return False, renaming nothing, where
    the filesystem cannot rename it (``_NO_RENAME_ERRNO``).

    The caller then checks the entry in place and removes it, as before renames aside existed:
    there a file copied into it after the check is removed with it. Every other error propagates
    (FileNotFoundError when nothing is at ``path``, EBUSY when it is a mount point, EPERM in a
    sticky directory), named by ``path`` alone: ``backup_path`` is a random name, which a
    prediction of the rename cannot give (``removal.swap_problem``).
    """
    try:
        path.rename(backup_path)
    except OSError as error:
        if error.errno is None:
            raise
        if error.errno not in _NO_RENAME_ERRNO:
            raise OSError(error.errno, error.strerror, error.filename) from error
        logger.debug("Cannot rename %s aside (%s); checking and removing it in place", path, error)
        return False
    return True


def _replace_staged(staged: pathlib.Path, path: pathlib.Path) -> None:
    """Rename the staged entry ``staged`` over ``path``. A kernel error names ``path`` alone, as
    a prediction of the swap names it (``removal.swap_problem``): ``staged`` is a random name.
    Its class stays the one its number gives (``IsADirectoryError`` where a directory stands at
    ``path``).
    """
    try:
        staged.replace(path)
    except OSError as error:
        if error.errno is None:
            raise
        raise OSError(error.errno, error.strerror, os.fspath(path)) from error


def _swap_in(
    staged: pathlib.Path,
    path: pathlib.Path,
    backup_path: pathlib.Path,
    before_swap: Callable[[pathlib.Path], None] | None,
) -> None:
    """Rename ``staged`` to ``path``, removing the entry there only once ``staged`` took its place.

    The entry is first renamed to ``backup_path`` and checked there by ``before_swap``
    (``restore_from_cache``): when the check raises, the entry goes back (``_put_back_checked``).
    When ``staged`` cannot take its place, the entry goes back if ``path`` is still free. Either
    way the error propagates and ``staged`` is left for the caller to remove. Where the
    filesystem cannot rename the entry (``_rename_aside``), ``before_swap`` checks it in place
    and it is removed before ``staged`` takes its place, so it cannot go back.
    """
    try:
        renamed = _rename_aside(path, backup_path)
    except FileNotFoundError:
        # Nothing at path: nothing to check or remove
        _replace_staged(staged, path)
        return
    if not renamed:
        if before_swap is not None:
            before_swap(path)
        removal.clear_path(path)
        _replace_staged(staged, path)
        return
    if before_swap is not None:
        try:
            before_swap(backup_path)
        except BaseException:
            _put_back_checked(backup_path, path)
            raise
    try:
        _replace_staged(staged, path)
    except BaseException:
        _put_back_checked(backup_path, path)
        raise
    try:
        removal.clear_path(backup_path)
    except OSError as e:
        logger.debug(f"Backup cleanup failed (non-critical): {e}")


def kept_path(path: pathlib.Path) -> pathlib.Path:
    """A fresh name beside ``path`` to keep an entry Pivot moved aside or staged and cannot put
    back or remove: no restore or stage write removes it and no reader takes it for ``path``."""
    return path.with_name(f"{path.name}.pivot-kept-{secrets.token_hex(4)}")


def _put_back_checked(moved: pathlib.Path, path: pathlib.Path) -> None:
    """Rename the entry a restore moved from ``path`` to ``moved`` back, after its check refused
    it or failed: it may hold a user's file.

    A directory's rename replaces at most an empty directory made at ``path`` since; any other
    entry goes back only while ``path`` is free. One that cannot go back is never left under its
    backup name, which a later restore removes: it is renamed to a name no restore removes
    (``kept_path``), and a warning names it.
    """
    reason: OSError
    try:
        free = not (path.exists() or path.is_symlink())
        if free or (moved.is_dir() and not moved.is_symlink()):
            moved.rename(path)
            return
        reason = FileExistsError(errno.EEXIST, "a new entry took its place", str(path))
    except OSError as e:
        reason = e
    kept = kept_path(path)
    try:
        moved.rename(kept)
    except OSError as e:
        logger.warning("Could not put %s back (%s), nor keep it at %s: %s", path, reason, kept, e)
        return
    logger.warning("Could not put %s back (%s); it is at %s", path, reason, kept)


def remove_output_checked(
    path: pathlib.Path,
    before_remove: Callable[[pathlib.Path], None],
    state_dir: pathlib.Path | None = None,
) -> None:
    """Remove the entry at ``path`` once ``before_remove`` has checked it (``_remove_checked``),
    holding ``path``'s restore lock when ``state_dir`` is given."""
    with restore_lock(path, state_dir) as token:
        _remove_checked(path, before_remove, token)


def _remove_checked(
    path: pathlib.Path, before_remove: Callable[[pathlib.Path], None], token: str | None
) -> None:
    """Remove the entry at ``path`` once ``before_remove`` has checked it.

    A file or symlink is checked in place and unlinked, as a restore checks a file it replaces:
    a file moved over it in the instant between the check and the unlink is removed. Renaming it
    aside would close only that instant, and on overlayfs renaming a lower-layer file first copies
    all of it up into the writable layer. The unlink never removes a directory that took the path
    after the check; it fails instead.

    A directory is first renamed beside ``path``: once renamed, no writer that names its files by
    path can add one to it, so ``before_remove`` sees every file the removal deletes. When the
    check raises, the directory goes back (``_put_back_checked``) and the error propagates.
    Otherwise the backup is removed; if that fails, what is left of it goes back and the error
    propagates. Where the filesystem cannot rename it (``_rename_aside``), ``before_remove``
    checks it in place and it is removed there.

    ``token`` is ``path``'s restore token when the caller holds its restore lock, else None. Under
    the lock the backup is ``_locked_backup_path``. The backup a killed removal left there is
    checked first and removed (``_remove_backup_left``), even when nothing is at ``path``; if it
    holds a user's file it is kept, with a warning, and this removal takes a fresh
    ``_backup_path``, as it does without the lock. A process killed between the rename and the
    removal leaves the backup beside ``path``, for the next stage write or directory restore of
    ``path``.
    """
    backup_path = None
    if token is not None:
        backup_path = _locked_backup_path(path, token)
        if os.path.lexists(backup_path) and not _remove_backup_left(backup_path, before_remove):
            backup_path = _backup_path(path, token)
    try:
        mode = os.lstat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        # Nothing at path, the common case of a first run: one lstat answers it
        return
    if not stat.S_ISDIR(mode):
        before_remove(path)
        with contextlib.suppress(FileNotFoundError):
            removal.unlink(path)
        return
    if backup_path is None:
        backup_path = _backup_path(path, _restore_target_token(path))
    # The rename takes the directory from `path` and the clearing deletes it at the backup's name,
    # so the run notes the write under the output's own path, where its readers read it.
    with run_writes.noting([path]):
        try:
            try:
                renamed = _rename_aside(path, backup_path)
            except PermissionError as perm_err:
                # As removal.unlink does: make the parent directory writable, never the entry
                removal.make_parent_writable(path, perm_err)
                renamed = _rename_aside(path, backup_path)
        except FileNotFoundError:
            return
        if not renamed:
            before_remove(path)
            removal.clear_path(path)
            return
        try:
            before_remove(backup_path)
            removal.clear_path(backup_path)
        except BaseException:
            _put_back_checked(backup_path, path)
            raise


def remove_output_problem(
    path: pathlib.Path,
    before_remove: Callable[[pathlib.Path], None],
    foreseen: ForeseenRestores,
    removed: list[pathlib.Path],
    *,
    state_dir: pathlib.Path,
) -> OSError | None:
    """The error ``remove_output_checked(path, before_remove, state_dir)`` raises, as reads tell,
    or None, step by step as ``_remove_checked`` takes them: the restore lock in ``state_dir``,
    the state directory of the stage whose output it removes, which need not be the project's
    ``foreseen.state_dir`` (``_restore_lock_problem``); the backup a killed removal left at
    ``_locked_backup_path``, named as the lock is, by where ``path``'s directory resolves once the
    run's earlier writes ran (``_target_token`` through the view), kept where ``before_remove``
    refuses it (``_backup_refusal``), else removed (``removal.clear_problem``); nothing at
    ``path``, which removes nothing; a file or symlink, checked (``before_remove``) and unlinked
    (``removal.clear_problem``, the unlink's chmod of its parent included); a directory, renamed
    aside (``removal.rename_problem``, with that chmod), checked, and removed under its backup name
    (``removal.clear_problem``), what is left going back to ``path`` where that fails partway
    (``_put_back_checked``). Each chmod joins ``foreseen.workspace`` at the point the run makes
    it, whatever the removal meets after, and ``removed`` receives each entry the removal deletes
    before it fails, a directory's named under ``path``, since its backup holds the same entries
    in the same directory. ``before_remove`` raises its refusal. What reads cannot tell (a
    filesystem that cannot rename the directory, which the run removes in place, a mount point, a
    security module's refusal, a backup that cannot go back) is the run's alone
    (``removal.clear_problem``)."""
    view = foreseen.workspace
    problem = _restore_lock_problem(path, state_dir, view)
    if problem is not None:
        return problem
    backup = _locked_backup_path(path, _target_token(path, view))
    if view.lexists(backup) and _backup_refusal(backup, before_remove) is None:
        problem = removal.clear_problem(backup, view, removed)
        if problem is not None:
            return problem
    try:
        mode = view.lstat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return None
    if stat.S_ISDIR(mode):
        problem = removal.rename_problem(path, view)
        if problem is not None:
            return problem
    before_remove(path)
    return removal.clear_problem(path, view, removed)


def remove_output(path: pathlib.Path) -> None:
    """Remove output file or directory before execution."""
    removal.clear_path(path)


class MissingRestore(TypedDict):
    """Outcome of restore_missing_in_directory."""

    restored: int  # missing files restored in place
    missing: int  # missing files left missing: a blob is not in the cache, so nothing is written
    local_changes: list[str]  # changed or extra files whose content the cache lacks
    replace: bool  # directory holds only cached content but not the target: replace it whole


def _is_cached(cache_dir: pathlib.Path, content_hash: str | None) -> bool:
    return (
        content_hash is not None
        and is_valid_hash(content_hash)
        and resolve_cache_object_path(cache_dir, content_hash) is not None
    )


def _scan_entries(path: pathlib.Path) -> tuple[list[str], list[str]]:
    """Return every non-directory entry and every directory under ``path`` as relative paths.

    Symlinked directories count as entries and are not followed. An unlisted special file is an
    entry too: a tree can be trusted only when it holds exactly the regular files a listing names.
    """
    files = list[str]()
    dirs = list[str]()

    def _walk(directory: pathlib.Path) -> None:
        with os.scandir(directory) as entries:
            for entry in entries:
                entry_path = pathlib.Path(entry.path)
                relpath = str(entry_path.relative_to(path))
                if entry.is_symlink() or entry.is_file():
                    files.append(relpath)
                elif entry.is_dir():
                    dirs.append(relpath)
                    _walk(entry_path)
                else:
                    files.append(relpath)

    try:
        with gc_guard.pause_gc():
            _walk(path)
    except RecursionError:
        raise exceptions.CacheError(f"Directory '{path}' is nested too deep to scan") from None
    return files, dirs


def _is_same_file(
    file_stat: os.stat_result, cache_path: str | os.PathLike[str], view: state_dir_mod.View
) -> bool:
    """Whether file_stat is the cache blob itself (a hardlink checkout), the blob read through
    ``view``. Sharing the inode proves the content without a read only where the caller knows
    that nothing wrote to the blob since it was stored (``_holds``): a write through one link
    changes both."""
    try:
        blob_stat = view.stat(cache_path)
    except FileNotFoundError:
        return False
    return (file_stat.st_dev, file_stat.st_ino) == (blob_stat.st_dev, blob_stat.st_ino)


def restore_missing_in_directory(
    path: pathlib.Path,
    members: listing.DirListing,
    cache_dir: pathlib.Path,
    checkout_modes: list[CheckoutMode],
    state_db: state_mod.StateDB | None = None,
    pending: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
    *,
    before_write: Callable[[], None] | None = None,
) -> MissingRestore:
    """Restore missing target files and empty directories without overwriting local changes.

    When every existing file matches the target, missing files and empty directories are
    restored in place, and the bytecode an import cached of a restored module source outside
    the directory is removed (``bytecode.outside``). When a file differs from the target or an
    extra file or directory exists, only a whole-directory swap can restore the target. The swap
    is safe only when every file it removes is in the cache (an extra empty directory removes
    none); otherwise the local changes are returned without writing anything.

    A retained file is read only when nothing else proves its content: a symlink to the
    target's cache path, a hardlink to the target's cache blob, or a matching ``state_db``
    entry each settle it without a read. A link to a blob that something outside Pivot changed
    proves nothing: the file is read, and is a local change.

    ``pending``, when given, receives the StateDB file-hash entry of every file whose content
    this settled without a matching ``state_db`` entry, and of every file it restored, for the
    caller to save.
    """
    validate_restore_members(path, members)
    cache_root = resolve_cache_root(cache_dir)
    expected_paths = set[str]()
    # The object is None where the cache lacks it, or holds a changed one
    missing = list[tuple[DirManifestEntry, pathlib.Path, pathlib.Path | None]]()
    # relpath -> hash of the content on disk (None when it cannot be in the cache)
    changed = dict[str, str | None]()

    for entry in members["files"]:
        relpath = entry["relpath"]
        expected_paths.add(relpath)
        file_path = path / relpath

        resolved_cache_path = resolve_cache_object_path(cache_dir, entry["hash"])
        file_cache_path = resolved_cache_path or get_cache_path(cache_dir, entry["hash"])
        if file_path.is_symlink():
            if resolved_cache_path is not None and _links_to_object(
                file_path, file_cache_path, cache_root
            ):
                if not file_cache_path.exists():
                    missing.append((entry, file_path, None))
                elif pending is not None:
                    pending.append((file_path, file_path.stat(), entry["hash"]))
            else:
                changed[relpath] = _symlink_cache_key(file_path, cache_root, disk.DISK)
            continue
        if file_path.exists():
            if not file_path.is_file():
                changed[relpath] = None
                continue
            file_stat = file_path.stat()
            if resolved_cache_path is not None and _is_same_file(
                file_stat, file_cache_path, disk.DISK
            ):
                if pending is not None:
                    pending.append((file_path, file_stat, entry["hash"]))
                continue
            file_hash, _ = hash_file(file_path, state_db, pending=pending)
            if file_hash != entry["hash"]:
                changed[relpath] = file_hash
            continue
        missing.append((entry, file_path, resolved_cache_path))

    missing_dirs = [
        dir_path
        for dir_path in (_empty_dir_path(path, relpath) for relpath in members["empty_dirs"])
        if not dir_path.exists() and not dir_path.is_symlink()
    ]

    files, dirs = _scan_entries(path)
    for relpath in files:
        if relpath in expected_paths:
            continue
        extra_path = path / relpath
        if extra_path.is_symlink():
            changed[relpath] = _symlink_cache_key(extra_path, cache_root, disk.DISK)
        else:
            changed[relpath], _ = hash_file(extra_path, state_db, pending=pending)
    extra_dirs = set(dirs) - _restored_dirs(members)

    if changed or extra_dirs:
        # Replacing the directory deletes every file it holds; refuse if any is not cached.
        local_changes = sorted(
            rel for rel, content_hash in changed.items() if not _is_cached(cache_dir, content_hash)
        )
        if local_changes:
            return MissingRestore(restored=0, missing=0, local_changes=local_changes, replace=False)
        return MissingRestore(restored=0, missing=0, local_changes=[], replace=True)

    held = [
        (entry, file_path, cached)
        for entry, file_path, cached in missing
        if cached is not None and cached.exists()
    ]
    if len(held) < len(missing):
        return MissingRestore(restored=0, missing=len(missing), local_changes=[], replace=False)

    for entry, file_path, file_cache_path in held:
        if before_write is not None:
            before_write()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        staged = _checkout_with_fallback(
            file_path,
            file_cache_path,
            checkout_modes,
            executable=entry["isexec"],
            cache_root=cache_root,
        )
        if pending is not None:
            pending.append((file_path, staged, entry["hash"]))
    bytecode.remove(bytecode.outside(path, (entry["relpath"] for entry, _, _ in missing)))
    for dir_path in missing_dirs:
        if before_write is not None:
            before_write()
        dir_path.mkdir(parents=True, exist_ok=True)

    return MissingRestore(restored=len(missing), missing=0, local_changes=[], replace=False)


def protect(path: pathlib.Path) -> None:
    """Make file read-only (mode 0o444)."""
    os.chmod(path, 0o444)


def unprotect(path: pathlib.Path) -> None:
    """Restore write permission to file.

    WARNING: Do not use on files that might be hardlinks to the cache.
    Hardlinks share the same inode, so chmod would also change the cache
    file's permissions, corrupting its read-only invariant.
    """
    current = path.stat().st_mode
    os.chmod(path, current | stat.S_IWUSR)
