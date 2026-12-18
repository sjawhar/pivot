import logging
import os
import threading

# The warnings given in this process, by logger name, path, mtime_ns and message: a read warns
# about a file's state on disk, and the process may read that file many times.
_given = set[tuple[str, str, int, str]]()
_given_lock = threading.Lock()


def warn_once(
    logger: logging.Logger, path: str | os.PathLike[str], mtime_ns: int, message: str
) -> None:
    """Log ``message``, a warning a read found about the file at ``path``, through ``logger``,
    once per process for each state of that file on disk (``mtime_ns``): a long-lived process
    warns again once the file changes. A warning ``logger`` would not emit now (a command holding
    warnings back raised its level) is not counted as given, so the next read gives it."""
    if not logger.isEnabledFor(logging.WARNING):
        return
    key = (logger.name, os.fspath(path), mtime_ns, message)
    with _given_lock:
        if key in _given:
            return
        _given.add(key)
    logger.warning("%s", message)


def mtime_ns(path: str | os.PathLike[str]) -> int:
    """The ``st_mtime_ns`` of the file at ``path``, through symbolic links; -1 when it cannot be
    read."""
    try:
        return os.stat(path).st_mtime_ns
    except (OSError, ValueError):
        return -1
