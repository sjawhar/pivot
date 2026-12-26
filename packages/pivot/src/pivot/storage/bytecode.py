"""The bytecode an import caches of a module source, which a restore of that source removes.

An import loads cached bytecode wherever its header holds the source's size and mtime, in whole
seconds, and each checkout leaves an object's own mtime on the file it restores: bytecode of other
content of that size and second would run in place of the restored source. So a restore removes
each file at a place where an import caches that source's bytecode (``of_source``; of a directory's
members, those outside it, ``outside``), as the run does it (``remove``) and as a prediction
foresees it (``removal_problem``). Only a file or a symlink there is bytecode an import loads: a
directory standing there stays. A name the kernel refuses as too long (``ENAMETOOLONG``: the
``.opt-1`` and ``.opt-2`` names of a source whose name is 237 bytes or more pass ``NAME_MAX``)
holds none, since an import's own read of it fails, and CPython ignores any ``OSError`` reading
bytecode.
"""

from __future__ import annotations

import errno
import importlib.machinery
import importlib.util
import os
import pathlib
import stat
import sys
from typing import TYPE_CHECKING

from pivot import state_dir as state_dir_mod
from pivot.storage import removal

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pivot.storage import workspace

_SOURCE_SUFFIXES = tuple(importlib.machinery.SOURCE_SUFFIXES)
_ABSENT_ERRNO = state_dir_mod.NO_FILE_ERRNO | {errno.ENAMETOOLONG}


def of_source(source: pathlib.Path) -> list[pathlib.Path]:
    """Each place an import caches the bytecode it compiles from the module source ``source``
    (``importlib.util.cache_from_source``, unoptimized and at optimization levels 1 and 2), or
    none where ``source``'s name has no source suffix."""
    if not source.name.endswith(_SOURCE_SUFFIXES):
        return []
    text = os.fspath(source)
    return [
        pathlib.Path(importlib.util.cache_from_source(text, optimization=level))
        for level in ("", 1, 2)
    ]


def outside(directory: pathlib.Path, relpaths: Iterable[str]) -> list[pathlib.Path]:
    """``of_source`` of each file at ``relpaths`` a restore writes in the directory
    ``directory`` that lies outside it. Inside, the bytecode went with the tree the restore
    replaced, or is a file the listing holds: a restore in place finds no unlisted file there
    (``cache.restore_missing_in_directory``). Only a bytecode prefix (``sys.pycache_prefix``)
    puts it outside."""
    if sys.pycache_prefix is None:
        return []
    return [
        compiled
        for relpath in relpaths
        for compiled in of_source(directory / relpath)
        if not compiled.is_relative_to(directory)
    ]


def remove(compiled: Iterable[pathlib.Path]) -> None:
    """Unlink each file or symlink standing at a path of ``compiled``, in order, as
    ``removal.unlink`` does; raise the first error but one that finds no bytecode there."""
    for path in compiled:
        try:
            found = os.lstat(path)
        except OSError as error:
            if error.errno in _ABSENT_ERRNO:
                continue
            raise
        if not stat.S_ISDIR(found.st_mode):
            removal.unlink(path)


def removal_problem(
    compiled: Iterable[pathlib.Path], view: workspace.Foreseen, removed: list[pathlib.Path]
) -> OSError | None:
    """The error ``remove(compiled)`` raises, as reads through ``view`` tell, or None:
    ``View.lstat`` of each path, then ``removal.unlink_problem`` of a file or symlink there.
    ``removed`` receives each entry it deletes, also before one that fails."""
    for path in compiled:
        try:
            found = view.lstat(path)
        except OSError as error:
            if error.errno in _ABSENT_ERRNO:
                continue
            return error
        if stat.S_ISDIR(found.st_mode):
            continue
        problem = removal.unlink_problem(path, view, removed)
        if problem is not None:
            return problem
    return None
