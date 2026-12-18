import contextlib
import logging
import os
import threading
from collections.abc import Iterator

# The warnings given in this process, by logger name, path and check, each message with the
# state of the file (``mtime_ns``) it was given for: a read warns about a file's state on disk,
# and the process may read that file many times. Only the latest state is kept, so a long-lived
# process's memo grows with the files it warned about, not with their edits.
_given = dict[tuple[str, str, str], dict[str, int]]()
_lock = threading.Lock()
# How many ``held_back`` blocks are open in this process.
_held = 0


def _reset_lock_after_fork() -> None:
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_reset_lock_after_fork)


def warn_once(
    logger: logging.Logger,
    path: str | os.PathLike[str],
    mtime_ns: int,
    message: str,
    *,
    check: str = "",
) -> None:
    """Log ``message``, a warning a read found about the file at ``path``, through ``logger``,
    once per process for each state of that file on disk (``mtime_ns``): a long-lived process
    warns again once the file changes. A file at a git commit never changes: its ``path`` names
    the commit, with ``mtime_ns`` 0.

    ``check`` names the one check of the file that found the problem, where a read can find
    the problem gone while the file is unchanged on disk (a permission put back, a symbolic link
    moved back): a read that runs it and finds another problem replaces the one given before,
    and one that finds none calls ``forget``, so a problem that comes back is given again.

    A warning ``logger`` would not emit now, or one inside ``held_back``, is not counted as
    given, so the next read gives it. The record names the caller as where it was logged.
    """
    if not logger.isEnabledFor(logging.WARNING):
        return
    key = (logger.name, os.fspath(path), check)
    with _lock:
        if _held:
            return
        given = _given.setdefault(key, {})
        if given.get(message) == mtime_ns:
            return
        if check:
            given.clear()
        given[message] = mtime_ns
    logger.warning("%s", message, stacklevel=2)


def forget(logger: logging.Logger, path: str | os.PathLike[str], check: str = "") -> None:
    """A read of the file at ``path`` ran ``check`` and found nothing to warn about: forget the
    warnings ``logger`` gave from it, so a problem that comes back is given again."""
    with _lock:
        _given.pop((logger.name, os.fspath(path), check), None)


@contextlib.contextmanager
def held_back() -> Iterator[None]:
    """Hold back every ``warn_once`` warning in this process inside the block, whatever level
    its logger has: none is emitted or counted as given, so the first read after it gives it."""
    global _held
    with _lock:
        _held += 1
    try:
        yield
    finally:
        with _lock:
            _held -= 1


def reset() -> None:
    """Forget every warning given, so the next read gives each again."""
    with _lock:
        _given.clear()


def mtime_ns(path: str | os.PathLike[str]) -> int:
    """The ``st_mtime_ns`` of the file at ``path``, through symbolic links; -1 when it cannot be
    read."""
    try:
        return os.stat(path).st_mtime_ns
    except (OSError, ValueError):
        return -1
