"""What each input of a stage looked like when it was hashed, and which of them changed while the
stage ran.

A stage's inputs are hashed before it starts, and it reads them later. One that was written in
between may have given the stage other bytes than its recorded hash names, also where the old bytes
are back by the time the stage ends. So the stat of each file and directory the hashes went by is
kept (``InputLooks``), and taken again after the stage (``InputLooks.changed``).
"""

from __future__ import annotations

import operator
import os
import pathlib
import stat
from typing import TYPE_CHECKING, NamedTuple, override

from pivot import exceptions, types
from pivot.storage import cache, disk, track

if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable, Mapping

    from pivot.storage import state
    from pivot.storage import store as store_mod
    from pivot.types import HashInfo


class Changed(NamedTuple):
    paths: list[str]
    """Each file, link or directory that another process wrote, replaced, moved or removed."""
    linked: list[tuple[str, os.stat_result]]
    """Each file that only gained or lost a link, and the stat it was hashed at: its bytes tell."""
    listings: bool
    """Whether an entry came into a directory of an input, or left one: its listing tells."""


class InputLooks(disk.Disk):
    """The disk as the run reads it (``disk.DISK``), keeping the first stat of each path it looks
    at: a later one can be of a file that changed after it was hashed.

    A path is looked at without following a link first, so the stat of a plain file is the one call
    it is on the disk."""

    def __init__(self) -> None:
        self._links: dict[str, os.stat_result] = {}
        self._targets: dict[str, os.stat_result] = {}

    @override
    def stat(self, path: str | os.PathLike[str]) -> os.stat_result:
        name = os.fspath(path)
        found = os.lstat(name)
        if stat.S_ISLNK(found.st_mode):
            _ = self._links.setdefault(name, found)
            found = os.stat(name)
        _ = self._targets.setdefault(name, found)
        return found

    @override
    def entries_strict(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        _ = self.stat(directory)
        return super().entries_strict(directory)

    def outlast_changes(self) -> None:
        """Wait until each change that begins from now on gives a file or directory seen here
        another change time than it had. Files are stamped with a clock that moves in ticks of up
        to 10 ms, so the wait is as short, and only where one changed in this tick, as an output
        another stage has just linked."""
        if self._targets:
            newest = max(self._targets.values(), key=operator.attrgetter("st_ctime_ns"))
            _ = cache.outlast_change(newest)

    def changed(self) -> Changed:
        """What changed since: each path is looked at once more."""
        found = Changed([], [], listings=False)
        for looks, look in ((self._links, os.lstat), (self._targets, os.stat)):
            for name, before in looks.items():
                try:
                    now = look(name)
                except OSError:
                    found.paths.append(name)
                    continue
                if cache.is_unwritten(now, before):
                    continue
                if _only_links_changed(before, now):
                    found.linked.append((name, before))
                elif _only_entries_changed(before, now):
                    found = found._replace(listings=True)
                else:
                    found.paths.append(name)
        return found


def _only_links_changed(before: os.stat_result, now: os.stat_result) -> bool:
    """Whether a read-only file gained or lost a link, which moves its change time, and nothing
    else: each checkout that links a cache object does so. A file that was moved away and back has
    another change time too, but as many links as before."""
    return (
        stat.S_ISREG(now.st_mode)
        and now.st_nlink != before.st_nlink
        and not (before.st_mode | now.st_mode) & 0o222
        and now.st_mtime_ns == before.st_mtime_ns
        and now.st_size == before.st_size
        and os.path.samestat(now, before)
    )


def _only_entries_changed(before: os.stat_result, now: os.stat_result) -> bool:
    """Whether the last change of this directory was an entry that came or left, which sets both of
    its times to one moment. A move, away or back, sets its change time alone."""
    return (
        stat.S_ISDIR(now.st_mode)
        and now.st_mtime_ns == now.st_ctime_ns
        and os.path.samestat(now, before)
    )


def changed_inputs(
    deps: Mapping[str, types.ArtifactRef],
    store: store_mod.WorkspaceStore,
    project_root: pathlib.Path,
    looks: InputLooks,
    dep_hashes: Mapping[str, HashInfo],
    open_hashes: Callable[[], contextlib.AbstractContextManager[state.StateDB]],
) -> list[str]:
    """What changed of the inputs since ``looks`` saw them hashed as ``dep_hashes``: each file and
    directory, by its path from the project root.

    ``open_hashes`` gives the state database with every hash read then. It is opened only where a
    stat does not tell: for a file that only gained or lost a link, which is read again, and for a
    directory that an entry came into or left. One that came and went again is not seen."""
    seen = looks.changed()
    changed = seen.paths
    if seen.linked or seen.listings:
        with open_hashes() as known:
            for name, before in seen.linked:
                path = pathlib.Path(name)
                try:
                    if cache.hash_file(path)[0] == known.get(path, before):
                        continue
                except (OSError, exceptions.NotAFileError):
                    pass
                changed.append(name)
            if seen.listings and not changed:
                for ref in deps.values():
                    before = dep_hashes[types.identity_key(ref.identity)]
                    if not types.is_dir_hash(before):
                        continue
                    try:
                        now = store.hash_artifact(
                            ref, known, pending=[], published=None, view=disk.DISK
                        )
                    except track.UNREADABLE_ERRORS:
                        now = None
                    if now != before:
                        changed.append(
                            store.input_relpath(ref)
                            if ref.tag is types.ArtifactTag.INPUT
                            else os.fspath(store.resolve_display_path(ref))
                        )
    root = os.path.join(project_root.resolve(), "")
    return sorted({name.removeprefix(root) for name in changed})
