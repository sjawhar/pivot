"""Artifact lock request modeling for concurrent execution."""

from __future__ import annotations

import contextlib
import enum
import errno
import fcntl
import functools
import hashlib
import os
import pathlib
import stat
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TypedDict, final

import pivot.types as types
from pivot import config, exceptions, inline_settle
from pivot import state_dir as state_dir_mod
from pivot.storage import workspace

if TYPE_CHECKING:
    import threading


class LockMode(enum.IntEnum):
    """Lock strength for an artifact path."""

    READ = 0
    WRITE = 1


StatusCallback = Callable[[str, LockMode, float], None]

# flock() fails this way on a filesystem that refuses it: Lustre mounted without `flock`
# (ENOSYS), NFS when its lock manager does not answer (ENOLCK), some FUSE filesystems.
NO_FLOCK_ERRNO = frozenset({errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP})


class LockRequest(TypedDict):
    """Lock request for an artifact path."""

    key: str
    mode: LockMode


def expand_lock_requests(
    deps: dict[str, types.ArtifactRef],
    outs: list[types.ArtifactRef],
    project_root: pathlib.Path,
    *,
    outs_mode: LockMode = LockMode.WRITE,
) -> list[LockRequest]:
    """Expand deps/outs into lock requests: READ on each dep, ``outs_mode`` on each out.

    A stage that writes its outputs takes WRITE on them. A check that only reads them (the
    coordinator deciding whether a cached stage can skip) takes READ, so it does not wait for
    the runs reading those outputs as their deps.
    """
    _ = project_root
    key_to_mode = dict[str, LockMode]()

    for dep_ref in deps.values():
        key = _lock_key(dep_ref)
        if key in key_to_mode and key_to_mode[key] is LockMode.WRITE:
            continue
        key_to_mode[key] = LockMode.READ

    for out_ref in outs:
        key = _lock_key(out_ref)
        key_to_mode[key] = max(key_to_mode.get(key, LockMode.READ), outs_mode)

    return [LockRequest(key=key, mode=key_to_mode[key]) for key in sorted(key_to_mode)]


def _lock_key(ref: types.ArtifactRef) -> str:
    """One file of a directory output is locked as its directory, the unit its producer writes."""
    return types.identity_key(types.source_identity(ref))


def lock_path(lock_dir: pathlib.Path, key: str) -> pathlib.Path:
    """The file that holds the artifact lock of ``key`` in ``lock_dir``."""
    return lock_dir / _lock_name(key)


def _lock_name(key: str) -> str:
    """The name of the file that holds the artifact lock of ``key`` in its lock directory."""
    return hashlib.sha256(key.encode()).hexdigest()


def acquire_problem(
    lock_dir: pathlib.Path,
    requests: list[LockRequest],
    view: state_dir_mod.View,
) -> OSError | None:
    """The error taking the artifact locks of ``requests`` in ``lock_dir`` meets, as reads
    through ``view`` tell, or None: making ``lock_dir`` and opening each lock file
    (``_opens_problem``), then, for each lock in the order the run takes them (sorted by key),
    the filesystem's refusal of ``flock()`` (``flock_refused``, where the open of its lock file
    lands, resolved through ``view``: a lock file that is a symlink to nothing is made at its
    target, so that directory's filesystem tells), the first refusal ending it. The run's
    ``LocalFlockLockService.acquire_many`` raises the first where its make or one of its opens
    fails (reading the disk, ``workspace.DISK``), and the refusal of the first lock that meets one,
    after taking those before it; a prediction, which takes no lock, raises it where its run would
    take them, reading the workspace as the run's writes before leave it, so both end with the
    same error from this one check, the run keeping an orphan with its warning or failing the
    stage."""
    problem = _opens_problem(lock_dir, requests, view)
    if problem is not None:
        return problem
    for key in sorted({request["key"] for request in requests}):
        refused = flock_refused(lock_path(lock_dir, key), view)
        if refused is not None:
            return refused
    return None


def _opens_problem(
    lock_dir: pathlib.Path,
    requests: list[LockRequest],
    view: state_dir_mod.View,
) -> OSError | None:
    """The error making ``lock_dir`` and opening the lock files of ``requests`` meets, as reads
    through ``view`` tell, or None: making ``lock_dir`` (``config.make_dirs``, as
    ``state_dir.made_dirs_problem`` foresees it), named by ``lock_dir`` whichever directory on
    the way fails, then opening each lock file in the order it takes them, to read and write,
    made where none is, symlinks followed (``open_problem``). A FIFO opened to read and write does
    not wait; what only the attempt tells (a full disk, an I/O error, a change between the read
    and the open) is the run's alone."""
    problem = state_dir_mod.made_dirs_problem(lock_dir, view)
    if problem is not None:
        return OSError(problem.errno, problem.strerror, os.fspath(lock_dir))
    for key in sorted({request["key"] for request in requests}):
        problem = open_problem(lock_path(lock_dir, key), view)
        if problem is not None:
            return problem
    return None


def flock_refused(path: pathlib.Path, view: state_dir_mod.View) -> OSError | None:
    """The refusal of ``flock()`` on the filesystem where opening ``path`` lands through
    ``view`` (``NO_FLOCK_ERRNO``), else None: a shared lock tried without waiting and let go at
    once on that regular file, if it stands unchanged, else a regular file in its nearest
    unchanged ancestor directory. No entry the view removes or projects is opened, including a
    fallback candidate; a disk symlink the run replaces cannot choose the filesystem.
    Without a regular file there it returns None: no refusal was observed, not proof that
    locks work. Only the run's create and flock can tell then. A directory is never flocked:
    NFS and FUSE can lock one locally while refusing file locks. A held lock (``EWOULDBLOCK``),
    another failure, or no file it can open tells nothing of a refusal. This read creates nothing."""
    landing = view.resolve(path)
    fd: int | None = None
    with contextlib.suppress(OSError):
        if view.standing(landing) and stat.S_ISREG(view.stat(landing).st_mode):
            fd = os.open(landing, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW)
    directory = landing.parent
    while fd is None:
        try:
            if not view.standing(directory):
                if directory.parent == directory:
                    return None
                directory = directory.parent
                continue
            entries = os.scandir(directory)
        except (FileNotFoundError, NotADirectoryError):
            if directory.parent == directory:
                return None
            directory = directory.parent
            continue
        except OSError:
            return None
        with entries:
            for entry in entries:
                with contextlib.suppress(OSError):
                    candidate = directory / entry.name
                    if entry.is_file(follow_symlinks=False) and view.standing(candidate):
                        fd = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
                        break
        if fd is None:
            return None
    error = try_flock(fd, fcntl.LOCK_SH)
    return error if error is not None and error.errno in NO_FLOCK_ERRNO else None


def exclusive_refused(path: pathlib.Path) -> OSError | None:
    """The refusal of an exclusive ``flock()`` on the file standing at ``path``, opened as a lock
    is (to read and write where this user may, else read-only), tried without waiting and let go
    at once, else None: NFS refuses an exclusive lock on a file open read-only. A lock another
    process holds (``EWOULDBLOCK``) is no refusal: the filesystem locks. Raises the error the
    open meets."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK | os.O_CLOEXEC)
    except PermissionError:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    error = try_flock(fd, fcntl.LOCK_EX)
    return None if error is None or error.errno in (errno.EWOULDBLOCK, errno.EAGAIN) else error


def try_flock(fd: int, operation: int) -> OSError | None:
    """The error ``fd``'s flock ``operation`` (``fcntl.LOCK_SH`` or ``fcntl.LOCK_EX``) meets,
    tried without waiting, else None; a lock it takes is let go at once, and ``fd`` is closed
    either way."""
    try:
        fcntl.flock(fd, operation | fcntl.LOCK_NB)
    except OSError as error:
        return error
    else:
        # A process forked meanwhile shares the descriptor, which a close alone leaves locked
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
    return None


def open_problem(path: pathlib.Path, view: state_dir_mod.View) -> OSError | None:
    """The error an open of the lock file ``path`` to read and write, made where none is (mode
    0o644, ``LocalFlockLockService.acquire_many``, ``cache.restore_lock``, the state database's
    write lock), meets, as reads through ``view`` tell, in the kernel's order: the walk to it;
    the entry at ``path`` (``lstat``), followed where it is a symlink; then a directory or a
    socket there; then, for a regular file alone, a read-only filesystem (the kernel refuses a
    write open on one only for a regular file, a directory or a link, so a FIFO or a device
    there opens); then this user's access. A new file needs its directory's
    (``state_dir.creation_errno``). A symlink that reaches no entry makes one where its
    resolution through ``view`` ends (``View.resolve``), so it needs that directory, and the
    create's own walk can fail first (``View.resolve_problem``: a missing directory or link on
    the way, one the run's writes before remove included, or a name written as a directory);
    ``stat`` differs from that walk at the last name (``ENOTDIR`` for a body ``f/`` naming a
    file, ``ELOOP`` for a link whose body names itself as a directory), so those go to it too."""
    try:
        mode = view.lstat(path).st_mode
    except FileNotFoundError:
        return _creation_problem(path, path.parent, view)
    except OSError as error:
        return error
    if stat.S_ISLNK(mode):
        try:
            mode = view.stat(path).st_mode
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                return error
            problem = view.resolve_problem(path)
            if problem is not None:
                return problem
            return _creation_problem(path, view.resolve(path).parent, view)
    if stat.S_ISDIR(mode):
        return state_dir_mod.os_error(errno.EISDIR, path)
    if stat.S_ISSOCK(mode):
        return state_dir_mod.os_error(errno.ENXIO, path)
    if stat.S_ISREG(mode):
        try:
            read_only = state_dir_mod.on_read_only(view, path)
        except OSError:
            # A filesystem that gives no statfs: no read tells a read-only mount there
            read_only = False
        if read_only:
            return state_dir_mod.os_error(errno.EROFS, path)
    if view.access(path, os.R_OK | os.W_OK):
        return None
    return state_dir_mod.os_error(errno.EACCES, path)


def _creation_problem(
    path: pathlib.Path, directory: pathlib.Path, view: state_dir_mod.View
) -> OSError | None:
    """The error the open of ``path`` meets making its file in ``directory``
    (``state_dir.creation_errno``), named by ``path``, or None."""
    number = state_dir_mod.creation_errno(directory, view)
    return None if number is None else state_dir_mod.os_error(number, path)


# ---------------------------------------------------------------------------
# Runtime flock-based lock service
# ---------------------------------------------------------------------------

_RETRY_INTERVAL = 0.5


@final
class LockHandle:
    """Context manager holding acquired file descriptors for artifact locks.

    Releases locks in reverse acquisition order on exit.
    """

    __slots__ = ("_fds",)

    def __init__(self, fds: list[tuple[int, str]]) -> None:
        self._fds = fds

    def release(self) -> None:
        """Release all locks in reverse order and close fds."""
        for fd, _key in reversed(self._fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        self._fds = list[tuple[int, str]]()

    def __enter__(self) -> LockHandle:
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()


@final
class LocalFlockLockService:
    """File-system lock service using POSIX flock for artifact coordination."""

    __slots__ = ("_lock_dir",)

    def __init__(self, lock_dir: str | os.PathLike[str]) -> None:
        self._lock_dir = lock_dir

    def acquire_many(
        self,
        requests: list[LockRequest],
        on_status: StatusCallback | None = None,
        stop: threading.Event | None = None,
    ) -> LockHandle:
        """Acquire locks for *requests*, returning a `LockHandle`.

        The lock directory is made and every lock file opened, made where none is, before any lock
        is taken, so a lock file that cannot be opened ends the acquisition before it waits for
        another key's lock; an open that finds the directory gone, which another process removed
        after this run made it, makes it again and opens once more (``config.again_in_made_dir``).
        Any exception there closes what was opened; an ``OSError`` is raised as ``_opens_problem``
        names it, the error the run's predictions foresee (``acquire_problem``), else as it is; the
        lock directory and the lock files opened before it stay, empty, for later runs. Requests
        are normalized to the strongest mode per key (WRITE > READ) and acquired in sorted key
        order to avoid deadlocks. A lock the filesystem refuses raises ``flock()``'s own error
        once every lock taken before it is let go; the predictions foresee it for each lock, in
        the same order (``flock_refused``). A wait for a lock that is not free ends with
        ``exceptions.RunStopped`` once ``stop`` is set, every lock taken let go. A settle on the
        event loop's thread waits for none: a lock that is not free on its first try lets every
        lock taken go and ends that settle (``inline_settle.refuse_wait``), before ``on_status``
        hears of it.
        """
        key_to_mode = dict[str, LockMode]()
        for req in requests:
            key = req["key"]
            mode = req["mode"]
            if key not in key_to_mode or mode > key_to_mode[key]:
                key_to_mode[key] = mode

        fds = list[tuple[int, str]]()
        # Each lock file by the name lock_path gives it: no path object per lock
        prefix = os.path.join(self._lock_dir, "")
        try:
            config.make_dirs(self._lock_dir)
            for key in sorted(key_to_mode):
                fd = config.again_in_made_dir(
                    self._lock_dir,
                    functools.partial(
                        os.open, prefix + _lock_name(key), os.O_CREAT | os.O_RDWR, 0o644
                    ),
                )
                fds.append((fd, key))
        except BaseException as error:
            for fd, _key in fds:
                os.close(fd)
            problem = (
                _opens_problem(pathlib.Path(self._lock_dir), requests, workspace.DISK)
                if isinstance(error, OSError)
                else None
            )
            if problem is None:
                raise
            raise problem from None

        taken = 0
        try:
            for fd, key in fds:
                self._lock_one(fd, key, key_to_mode[key], on_status, stop)
                taken += 1
        except BaseException:
            try:
                LockHandle(fds[:taken]).release()
            finally:
                for fd, _key in fds[taken:]:
                    os.close(fd)
            raise

        return LockHandle(fds)

    def _lock_one(
        self,
        fd: int,
        key: str,
        mode: LockMode,
        on_status: StatusCallback | None,
        stop: threading.Event | None,
    ) -> None:
        op = fcntl.LOCK_SH if mode is LockMode.READ else fcntl.LOCK_EX
        start = time.monotonic()
        while True:
            try:
                fcntl.flock(fd, op | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                inline_settle.refuse_wait(f"the artifact lock of {key}, which another holder keeps")
                elapsed = time.monotonic() - start
                if on_status is not None:
                    on_status(key, mode, elapsed)
                if stop is None:
                    time.sleep(_RETRY_INTERVAL)
                elif stop.wait(_RETRY_INTERVAL):
                    raise exceptions.RunStopped(
                        f"stopped while waiting for the artifact lock of {key}"
                    ) from None
