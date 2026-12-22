"""Disk permission reads with the owner write bits a prediction's earlier chmods set."""

from __future__ import annotations

import os
import pathlib
import stat
from typing import TYPE_CHECKING, cast

from pivot import state_dir as state_dir_mod

if TYPE_CHECKING:
    from collections.abc import Callable


def reached(directory: pathlib.Path) -> pathlib.Path:
    """Where stat, access and chmod of ``directory`` land, by real path. Bind-mount aliases
    retain separate names, as the chmod record does."""
    return pathlib.Path(os.path.realpath(directory))


def with_kept_bit(
    found: os.stat_result, path: pathlib.Path, bit_kept: Callable[[pathlib.Path], bool]
) -> os.stat_result:
    """The disk's status of ``path`` with the owner write bit a recorded chmod set on that
    directory (``bit_kept``). Other fields, including nanosecond timestamps, stay unchanged."""
    if found.st_mode & stat.S_IWUSR or not stat.S_ISDIR(found.st_mode) or not bit_kept(path):
        return found
    fields, extra = cast(
        "tuple[object, tuple[tuple[int, ...], dict[str, float]]]", found.__reduce__()
    )[1]
    return os.stat_result((found.st_mode | stat.S_IWUSR, *fields[1:]), extra)


def access_with_kept_bit(
    path: pathlib.Path, mode: int, bit_kept: Callable[[pathlib.Path], bool]
) -> bool:
    """Effective access after the run's chmod (``bit_kept``). Only a successful owner-write chmod
    is recorded, so it grants write access without granting read or search permission."""
    if state_dir_mod.effective_access(path, mode):
        return True
    return (
        bool(mode & os.W_OK)
        and bit_kept(path)
        and state_dir_mod.effective_access(path, mode & ~os.W_OK)
    )


def mount_read_only(path: pathlib.Path) -> bool | None:
    """Whether the containing filesystem is read-only; None for a missing path.
    Every other statvfs error propagates."""
    try:
        return bool(os.statvfs(path).f_flag & os.ST_RDONLY)
    except FileNotFoundError:
        return None
