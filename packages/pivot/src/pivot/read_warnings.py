import contextlib
import contextvars
import logging
import os
import threading
from collections.abc import Iterator
from typing import override

# The warnings given in this process, by logger name, path and check: the state of the file
# (``mtime_ns``) they were given for, and their messages. A warning about another state drops
# the messages of the one before, so a file on disk keeps one entry however often it is edited;
# a file at a git commit is keyed by that commit (``warn_once_at_commit``), so each commit read
# with a problem adds one.
_given = dict[tuple[str, str, str], tuple[int, set[str]]]()
_lock = threading.Lock()
# How many ``held_back`` blocks each thread has open; a warning is held back while any is.
_held = dict[int, int]()
# Set in a context inside ``held_back_in_context``, where each ``holdable_logger`` drops its
# records below ERROR
_held_in_context = contextvars.ContextVar("held_in_context", default=False)


def _reset_after_fork() -> None:
    # Only the forking thread lives on in the child, so only its own blocks still hold back.
    global _lock, _held
    _lock = threading.Lock()
    ident = threading.get_ident()
    depth = _held.get(ident, 0)
    _held = {ident: depth} if depth else dict[int, int]()


os.register_at_fork(after_in_child=_reset_after_fork)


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
    warns again once the file changes. A file at a git commit is warned about through
    ``warn_once_at_commit``.

    A problem can go while the file keeps its state (a permission put back, a symbolic link
    moved back), so each reader shows a read that found it gone: one whose warnings about a
    file can be many calls ``forget`` after a read that gave none, and one that finds one problem
    at a time names that check (``check``), where a read that finds another problem replaces the
    one given before and a read that finds none calls ``forget``. A problem that comes back is
    then given again.

    A warning ``logger`` would not emit now, or one inside ``held_back``, is not counted as
    given, so the next read gives it. The record names the caller as where it was logged.
    """
    if _given_now(logger, os.fspath(path), mtime_ns, message, check):
        logger.warning("%s", message, stacklevel=2)


def warn_once_at_commit(
    logger: logging.Logger, path: str, commit: str, message: str, *, check: str = ""
) -> None:
    """``warn_once`` for the file at ``path`` (a repository-relative path, which may name its
    repository too) at the git commit ``commit``, which never changes: once per process for
    that commit, and again for another commit."""
    if _given_now(logger, f"{path} at commit {commit}", 0, message, check):
        logger.warning("%s", message, stacklevel=2)


def _given_now(logger: logging.Logger, path: str, mtime_ns: int, message: str, check: str) -> bool:
    """Whether ``message`` is to be logged now, recording it as given when it is."""
    if not logger.isEnabledFor(logging.WARNING):
        return False
    key = (logger.name, path, check)
    with _lock:
        if _held:
            return False
        state = _given.get(key)
        if state is None or state[0] != mtime_ns:
            state = (mtime_ns, set[str]())
            _given[key] = state
        messages = state[1]
        if message in messages:
            return False
        if check:
            messages.clear()
        messages.add(message)
    return True


def forget(logger: logging.Logger, path: str | os.PathLike[str], check: str = "") -> None:
    """A read of the file at ``path`` ran ``check`` and found nothing to warn about: forget the
    warnings ``logger`` gave from it, so a problem that comes back is given again."""
    with _lock:
        _given.pop((logger.name, os.fspath(path), check), None)


@contextlib.contextmanager
def held_back() -> Iterator[None]:
    """Hold back every ``warn_once`` warning in this process inside the block, whatever level
    its logger has: none is emitted or counted as given, so the first read after it gives it."""
    ident = threading.get_ident()
    with _lock:
        _held[ident] = _held.get(ident, 0) + 1
    try:
        yield
    finally:
        with _lock:
            depth = _held[ident] - 1
            if depth:
                _held[ident] = depth
            else:
                del _held[ident]


class _HeldInContext(logging.Filter):
    """Drop each record below ERROR logged in a context inside ``held_back_in_context``."""

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR or not _held_in_context.get()


_HELD_IN_CONTEXT = _HeldInContext()


def holdable_logger(name: str) -> logging.Logger:
    """The logger ``name``, which drops each record below ERROR logged inside
    ``held_back_in_context`` in that block's context: one a walk's own warnings go through. Pass
    it to no ``warn_once``: a record it drops would count as given, and never reach the run
    beside the walk."""
    logger = logging.getLogger(name)
    logger.addFilter(_HELD_IN_CONTEXT)
    return logger


@contextlib.contextmanager
def held_back_in_context() -> Iterator[None]:
    """Hold back each record below ERROR that a ``holdable_logger`` logs inside the block, in this
    context alone: a walk's warnings of a stage it does not show, while a run beside it in the
    same process, in another thread or task, keeps its own. ``held_back`` holds a read's warning
    process-wide instead."""
    token = _held_in_context.set(True)
    try:
        yield
    finally:
        _held_in_context.reset(token)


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
