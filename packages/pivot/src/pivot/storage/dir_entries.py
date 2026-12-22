"""A directory's entries as the disk lists them, and as a restore leaves them: the one listing
the run's removal walk (``removal._rmtree``) and every view (``state_dir.View.entries``) take."""

from __future__ import annotations

import errno
import os
import stat
from typing import TYPE_CHECKING

from pivot import config
from pivot import state_dir as state_dir_mod

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterator

    from pivot.storage import listing, restore_record


def scandir_entries(directory: int | str | os.PathLike[str]) -> list[tuple[str, int]]:
    """Each entry ``os.scandir(directory)`` lists (a path, or a descriptor of an open directory),
    in sorted name order, with its file type as the listing gives it (``entry_kind``): the one
    listing of a directory on the disk, which the run's removal walk (``removal._rmtree``) and
    every view (``View.entries``) take. Raises the ``OSError`` the listing meets, naming
    ``directory`` as text."""
    found = scandir_listed(directory)
    found.sort()
    return found


def scandir_listed(directory: int | str | os.PathLike[str]) -> list[tuple[str, int]]:
    """``scandir_entries`` in the listing's own order, unsorted: for a reader that keeps
    ``os.walk``'s order (``disk.Disk.entries_unsorted``). Raises the ``OSError`` the listing meets,
    naming ``directory`` as text."""
    with os.scandir(directory if isinstance(directory, int) else os.fspath(directory)) as listed:
        return [(entry.name, entry_kind(entry)) for entry in listed]


def entry_kind(entry: os.DirEntry[str]) -> int:
    """The listing's directory, link or regular-file type, or 0 for another or unreadable type.
    This is the lenient form used by walks that skip failed type reads."""
    try:
        if entry.is_dir(follow_symlinks=False):
            return stat.S_IFDIR
        if entry.is_symlink():
            return stat.S_IFLNK
        return stat.S_IFREG if entry.is_file(follow_symlinks=False) else 0
    except OSError:
        return 0


def entry_kind_strict(entry: os.DirEntry[str]) -> int:
    """The entry's file type, raising an error reading it as ``os.DirEntry`` does; 0 for a
    FIFO, socket or device. A disappeared entry is not a file or directory."""
    if entry.is_symlink():
        return stat.S_IFLNK
    if entry.is_file(follow_symlinks=False):
        return stat.S_IFREG
    return stat.S_IFDIR if entry.is_dir(follow_symlinks=False) else 0


def scandir_entries_strict(directory: pathlib.Path) -> list[tuple[str, int]]:
    """The sorted listing, raising an entry's type-read error rather than losing a hash member."""
    with os.scandir(directory) as listed:
        found = [(entry.name, entry_kind_strict(entry)) for entry in listed]
    found.sort()
    return found


def listed_kinds(
    members: listing.DirListing, restored: restore_record.RestoredAt
) -> dict[str, int]:
    """The file type of each entry at the top of the directory ``members`` lists, which the
    restore ``restored`` leaves, as ``lstat`` reads it once the restore ran: a directory where a
    file or an empty directory lies below the name; a symlink where the restore checks the file
    out as one; else a regular file."""
    inside = f"{restored.relpath}/" if restored.relpath else ""
    kinds = dict[str, int]()
    for member in members["files"]:
        name, below, _ = member["relpath"].partition("/")
        if below:
            kinds[name] = stat.S_IFDIR
            continue
        checkout = restored.entry.checkout(inside + name)
        linked = checkout is not None and checkout.mode is config.CheckoutMode.SYMLINK
        kinds[name] = stat.S_IFLNK if linked else stat.S_IFREG
    for relpath in members["empty_dirs"]:
        kinds[relpath.partition("/")[0]] = stat.S_IFDIR
    return kinds


def restored_kind(entry: restore_record.Restored) -> int:
    """The file type of the entry a restore writes, as ``lstat`` reads it: a symlink where it
    checks the entry out as one (a file's link to its object, a directory's to the cache's whole
    tree); else a regular file or a directory."""
    checkout = entry.checkout("")
    if checkout is not None and checkout.mode is config.CheckoutMode.SYMLINK:
        return stat.S_IFLNK
    return stat.S_IFREG if entry.members is None else stat.S_IFDIR


def walk_entries(
    view: state_dir_mod.View,
    directory: pathlib.Path,
    on_error: Callable[[OSError], None] | None,
) -> Iterator[tuple[str, int]]:
    """``View.walk`` through ``view``: each entry under ``directory``, by its relpath, with its
    type (``View.entries``), top down, each directory of type ``stat.S_IFDIR`` entered in the
    order listed after its entries; a directory whose listing fails, one whose path holds a NUL
    byte among them, is not entered, and its error goes to ``on_error``."""
    pending = [""]
    while pending:
        relpath = pending.pop()
        path = directory / relpath if relpath else directory
        try:
            listed = view.entries(path)
        except OSError as error:
            if on_error is not None:
                on_error(error)
            continue
        except ValueError:  # os.scandir's answer to a NUL byte, which no directory's path holds
            if on_error is not None:
                on_error(state_dir_mod.os_error(errno.EINVAL, path))
            continue
        prefix = f"{relpath}/" if relpath else ""
        entered = list[str]()
        for name, kind in listed:
            yield f"{prefix}{name}", kind
            if kind == stat.S_IFDIR:
                entered.append(f"{prefix}{name}")
        pending.extend(reversed(entered))
