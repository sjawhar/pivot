"""How a path resolves, one entry at a time, as ``os.path.realpath`` and the kernel's lookup
resolve it: on the disk itself, or through a view's record of the run's earlier writes, whose
removed entries are absent and whose restored entries answer from the restore's record
(``path_walk.resolve_path``, given each entry's mode, link and search permission)."""

from __future__ import annotations

import os
import pathlib
import stat
from typing import TYPE_CHECKING, NamedTuple

from pivot import path_walk
from pivot import state_dir as state_dir_mod
from pivot.storage import path_forms

if TYPE_CHECKING:
    import pygtrie

    from pivot.storage import restore_record
    from pivot.storage.workspace import Write


class Resolution(NamedTuple):
    """What resolving a path meets (``resolution``)."""

    path: pathlib.Path
    """The path ``os.path.realpath`` gives (``View.resolve``), where the walk goes on to the end:
    with ``whole``, or where nothing stops the kernel's lookup (``reached``)."""
    removed: bool
    """Whether a removed entry stops the kernel's lookup of the path (``os.stat``) before
    anything on the disk does."""
    reached: bool
    """Whether the kernel's lookup of the path reaches its end, nothing stopping it, so it
    resolves to ``path``."""
    made: OSError | None
    """The error an open that makes the path's entry meets on its way there
    (``View.resolve_problem``)."""
    touched: bool
    """Whether the walk met anything the view records: a removed entry, or an entry a restore
    writes, a directory it makes on the way or a symlink it makes."""


def walked_entries(path: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """Each entry the disk's resolution of ``path`` looks up and finds standing, once each, in
    the order the walk first meets it (``resolution``, which resolves ``path`` as
    ``os.path.realpath`` does): each directory and each symlink on the way, ``path``'s own entry
    included, each named where it stands (its directory resolved, then its name). The kernel's
    resolution of ``path`` that reaches its end passes each of them where it stands, also a
    directory the walk leaves again by ``..``."""
    walked = list[pathlib.Path]()
    resolution(path, None, whole=True, walked=walked)
    return tuple(dict.fromkeys(walked))


def restored_resolution(
    path: pathlib.Path,
    entries: pygtrie.Trie[Write],
    restores: restore_record.Restores,
    *,
    whole: bool,
) -> Resolution:
    """``resolution`` of ``path`` through a record that holds restores: the prediction's
    stand-in for the one lookup the kernel makes on the disk the run's restores wrote. It is a
    function of its own so that a check of the reads a prediction makes can count each such
    walk as that one lookup."""
    return resolution(path, entries, whole=whole, restores=restores)


def resolution_entry(
    path: pathlib.Path,
    entries: pygtrie.Trie[Write] | None,
    restores: restore_record.Restores | None,
) -> tuple[int | None, bool, bool]:
    """The component's mode, removal mark and whether the view decided either."""
    gone = entries is not None and path_forms.enclosing(entries, path) is not None
    try:
        projected = None if restores is None else restores.mode(path, entries, follow=False)
        if projected is not None:
            return projected.mode or None, projected.mode == 0, True
        return None if gone else os.lstat(path).st_mode, gone, gone
    except FileNotFoundError:
        return None, gone, False


def disk_entry(path: str) -> tuple[int | None, bool, bool]:
    """``resolution_entry`` of the disk, which records nothing, for a component the realpath
    walk gives (``path_walk.resolve_path``): an absolute path with no empty, ``.`` or ``..`` part
    and no trailing slash, so ``os.lstat`` of its text reads the entry a path object made of it
    names."""
    try:
        return os.lstat(path).st_mode, False, False
    except FileNotFoundError:
        return None, False, False


def resolution_searchable(
    path: pathlib.Path,
    entries: pygtrie.Trie[Write] | None,
    restores: restore_record.Restores | None,
) -> tuple[bool, bool]:
    """Search permission before `.` or `..`, and whether a restore supplied the mode."""
    projected = None if restores is None else restores.mode(path, entries)
    can_search = (
        bool(projected.mode & stat.S_IXUSR)
        if projected is not None
        else state_dir_mod.effective_access(path, os.X_OK)
    )
    return can_search, projected is not None


def resolution(
    path: pathlib.Path,
    entries: pygtrie.Trie[Write] | None,
    *,
    whole: bool,
    walked: list[pathlib.Path] | None = None,
    restores: restore_record.Restores | None = None,
) -> Resolution:
    """The shared realpath walk, with the view's component and permission projections."""

    def entry(candidate: str) -> tuple[int | None, bool, bool]:
        if entries is None and restores is None:
            return disk_entry(candidate)
        return resolution_entry(pathlib.Path(candidate), entries, restores)

    def link(candidate: str) -> str:
        at = pathlib.Path(candidate)
        return os.readlink(at) if restores is None else restores.link_target(at)

    def searchable(candidate: str) -> tuple[bool, bool]:
        return resolution_searchable(pathlib.Path(candidate), entries, restores)

    def record(candidate: str) -> None:
        if walked is not None:
            walked.append(pathlib.Path(candidate))

    found = path_walk.resolve_path(
        os.fspath(path), whole, entry, link, searchable, None if walked is None else record
    )
    problem = None if found.made is None else state_dir_mod.os_error(found.made, path)
    return Resolution(
        pathlib.Path(found.path), found.removed, found.reached, problem, found.touched
    )
