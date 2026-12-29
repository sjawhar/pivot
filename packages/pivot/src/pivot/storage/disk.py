"""The run's view of the workspace (``state_dir.View``): the disk itself, each read the disk's own
(``DISK``). A leaf below the restore record and the prediction's view, which both read the disk
through it."""

from __future__ import annotations

import errno
import os
import pathlib
from typing import TYPE_CHECKING

from pivot import state_dir as state_dir_mod
from pivot.storage import dir_entries, regular_file, resolution, view_permissions, written_since

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pivot.storage import restore_record


def _no_bit(directory: pathlib.Path) -> bool:
    """The run's own record of write bits a chmod set before a check: none."""
    del directory
    return False


class Disk:
    """The run's view (``state_dir.View``): each read is the disk's own."""

    def look(self, cache_object: str | os.PathLike[str]) -> written_since.Look:
        """The mode of the cache object, and whether anything wrote to it since Pivot stored it."""
        return written_since.look(cache_object)

    def removed(self, path: pathlib.Path) -> bool:
        del path
        return False

    def lexists(self, path: pathlib.Path) -> bool:
        return os.path.lexists(path)

    def lstat(self, path: str | os.PathLike[str]) -> os.stat_result:
        return os.lstat(path)

    def readlink(self, path: pathlib.Path) -> str:
        return os.readlink(path)

    def stat(self, path: str | os.PathLike[str]) -> os.stat_result:
        return os.stat(path)

    def access(self, path: pathlib.Path, mode: int) -> bool:
        return state_dir_mod.effective_access(path, mode)

    def writable(self, directory: pathlib.Path) -> bool:
        return state_dir_mod.writable(directory, _no_bit)

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        return pathlib.Path(self.realpath(path))

    def realpath(self, path: str | os.PathLike[str]) -> str:
        return os.path.realpath(path)

    def resolve_problem(self, path: pathlib.Path) -> OSError | None:
        return resolution.resolution(path, None, whole=False).made

    def restored(self, path: str | os.PathLike[str]) -> restore_record.RestoredAt | None:
        del path
        return None

    def unrestored_bytes(self, path: str | os.PathLike[str]) -> bytes:
        if isinstance(path, pathlib.Path):
            return path.read_bytes()
        # A string is read as spelled: its pathlib form drops a trailing "/", which the kernel
        # refuses on a file (ENOTDIR)
        with open(path, "rb", buffering=0) as opened:
            return opened.read()

    def writes_inside(self, directory: pathlib.Path) -> restore_record.Written:
        del directory
        return ()

    def listdir(self, directory: str | os.PathLike[str]) -> list[str]:
        with os.scandir(directory) as entries:
            return sorted(entry.name for entry in entries)

    def entries(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        return dir_entries.scandir_entries(directory)

    def entries_strict(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        return dir_entries.scandir_entries_strict(directory)

    def entries_unsorted(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        return dir_entries.scandir_listed(directory)

    def open_regular(self, path: str | os.PathLike[str]) -> int:
        return regular_file.open_regular_file(path)

    def walk(
        self, directory: pathlib.Path, on_error: Callable[[OSError], None] | None = None
    ) -> Iterator[tuple[str, int]]:
        return dir_entries.walk_entries(self, directory, on_error)

    def read_only(self, path: pathlib.Path) -> bool:
        while (found := view_permissions.mount_read_only(path)) is None:
            if path.parent == path:
                raise state_dir_mod.os_error(errno.ENOENT, path)
            path = path.parent
        return found

    def standing(self, path: pathlib.Path) -> bool:
        return os.path.lexists(path)

    def within(self, directory: pathlib.Path) -> Disk:
        del directory
        return self


DISK = Disk()
"""The disk, as the run reads it."""
