"""Owner access given back to a tree a test left read-only (``restore_owner_access``).

It imports the standard library alone: ``tests.helpers`` imports it, and a worker that runs a
stage a test module defines imports that module and ``tests.helpers`` with it. A module that
imports ``tests.conftest`` would bring moto's server and some 850 modules into each such worker,
each imported and judged before its first stage."""

from __future__ import annotations

import contextlib
import os
import stat
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib


def restore_owner_access(root: pathlib.Path) -> None:
    """Give the owner read, write and search on ``root`` and on every directory under it.

    Directories only: removing an entry needs its directory's bits, never its own, and a file can
    be a hardlink to a file outside ``root``, which a chmod would change too. Symlinks are not
    followed, so nothing outside ``root`` changes. A directory a straggling process removed needs
    nothing.
    """
    pending = [str(root)]
    while pending:
        directory = pending.pop()
        with contextlib.suppress(FileNotFoundError):
            mode = os.lstat(directory).st_mode
            if mode & stat.S_IRWXU != stat.S_IRWXU:
                os.chmod(directory, mode | stat.S_IRWXU)
            with os.scandir(directory) as entries:
                pending.extend(
                    entry.path for entry in entries if entry.is_dir(follow_symlinks=False)
                )
