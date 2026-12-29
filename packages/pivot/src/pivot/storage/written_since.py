"""Whether a cache object was written after it was stored.

Pivot gives a stored file the modification time of the output it was copied from, which is earlier
than the copy's own creation. No program sets a creation time, and a new link moves neither. So an
object whose modification time is not earlier than its creation was written through one of its
links, or was put there by something else than a store: its bytes have to be read.
"""

from __future__ import annotations

import ctypes
import os
import stat
import struct
import sys
from typing import NamedTuple

_AT_FDCWD = -100
_AT_SYMLINK_NOFOLLOW = 0x100
_STATX_BTIME = 0x800
_STATX_ASKED = 0x1 | 0x2 | 0x40 | _STATX_BTIME  # Type, mode, modification time, creation time
# struct statx: stx_mask, then stx_mode; stx_btime; stx_mtime. A time is seconds and nanoseconds.
_MASK = struct.Struct("=I")
_MODE = struct.Struct("=H")
_TIME = struct.Struct("=qI")
_MODE_AT, _BTIME_AT, _MTIME_AT, _SIZE = 28, 80, 112, 256
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


class Look(NamedTuple):
    mode: int
    unwritten: bool
    """False where the object may have been written: its bytes tell."""


def _load_statx() -> ctypes._NamedFuncPointer | None:  # pyright: ignore[reportPrivateUsage]
    if sys.platform != "linux":
        return None
    try:
        function = ctypes.CDLL(None, use_errno=True).statx
    except (AttributeError, OSError):
        return None
    function.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_char_p,
    )
    return function


_STATX = _load_statx()


def look(path: str | os.PathLike[str]) -> Look:
    """The mode of what is at ``path``, followed through no link, and whether it is unwritten since
    it was stored. Raises the ``OSError`` that ``os.lstat`` would. Where the file system keeps no
    creation time, only the mode tells: pivot stores no file that anybody may write."""
    mode, modified_ns, created_ns = _stat(path)
    return Look(mode, not mode & _WRITE_BITS and (created_ns is None or modified_ns < created_ns))


def sign(path: str | os.PathLike[str]) -> None:
    """Make the file at ``path``, whose bytes were just written or checked, count as unwritten: its
    modification time becomes earlier than its creation, and nobody may write it. Best effort: a
    file this user may not change stays as it is, and is read again each time."""
    try:
        mode, _, created_ns = _stat(path)
        if mode & _WRITE_BITS:
            os.chmod(path, stat.S_IMODE(mode) & ~_WRITE_BITS)
        if created_ns is not None:
            os.utime(path, ns=(os.stat(path).st_atime_ns, created_ns - 1))
    except OSError:
        pass


def _stat(path: str | os.PathLike[str]) -> tuple[int, int, int | None]:
    """The mode, the modification time and the creation time, None where the file system tells
    none."""
    if _STATX is None:
        file_stat = os.lstat(path)
        created = getattr(file_stat, "st_birthtime", None)
        # A float of seconds, which may lose some of the time, and macOS moves it back to a
        # modification time set before it: so a time up to 1 us later counts as earlier
        created_ns = None if created is None else int(created * 1_000_000_000) + 1_000
        return file_stat.st_mode, file_stat.st_mtime_ns, created_ns
    found = ctypes.create_string_buffer(_SIZE)
    if _STATX(_AT_FDCWD, os.fsencode(path), _AT_SYMLINK_NOFOLLOW, _STATX_ASKED, found):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), os.fspath(path))
    mode: int = _MODE.unpack_from(found, _MODE_AT)[0]
    told: int = _MASK.unpack_from(found)[0]
    return (
        mode,
        _nanoseconds(found, _MTIME_AT),
        _nanoseconds(found, _BTIME_AT) if told & _STATX_BTIME else None,
    )


def _nanoseconds(found: ctypes.Array[ctypes.c_char], offset: int) -> int:
    seconds, nanoseconds = _TIME.unpack_from(found, offset)
    return seconds * 1_000_000_000 + nanoseconds
