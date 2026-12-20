"""The workspace as a check reads it (``state_dir.View``): the disk itself, for the run (``DISK``),
or the disk as the run's earlier writes leave it, for a prediction of the run, which makes none of
them (``Foreseen``): the entries its removals delete and those its restores write, in its order."""

from __future__ import annotations

import contextlib
import errno
import functools
import os
import pathlib
import stat
import time
from typing import TYPE_CHECKING, NamedTuple, final

from pivot import state_dir as state_dir_mod
from pivot import types
from pivot.storage import path_forms

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    import pygtrie

    from pivot.storage import listing

# The links one resolution follows before the kernel refuses it with ``ELOOP`` (Linux's
# ``MAXSYMLINKS``)
_MAX_LINKS = 40


def _no_bit(directory: pathlib.Path) -> bool:
    """The run's own record of write bits a chmod set before a check: none."""
    del directory
    return False


@final
class Disk:
    """The run's view (``state_dir.View``): each read is the disk's own."""

    def removed(self, path: pathlib.Path) -> bool:
        del path
        return False

    def lexists(self, path: pathlib.Path) -> bool:
        return os.path.lexists(path)

    def lstat(self, path: pathlib.Path) -> os.stat_result:
        return os.lstat(path)

    def stat(self, path: pathlib.Path) -> os.stat_result:
        return os.stat(path)

    def access(self, path: pathlib.Path, mode: int) -> bool:
        return state_dir_mod.effective_access(path, mode)

    def writable(self, directory: pathlib.Path) -> bool:
        return state_dir_mod.writable(directory, _no_bit)

    def skipped(self, directory: pathlib.Path) -> Callable[[str, bool], bool] | None:
        del directory
        return None

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        return pathlib.Path(os.path.realpath(path))

    def resolve_problem(self, path: pathlib.Path) -> OSError | None:
        return _resolution(path, None, whole=False).made

    def restored(self, path: pathlib.Path) -> RestoredAt | None:
        del path
        return None

    def restored_in(self, directory: pathlib.Path) -> tuple[tuple[str, Restored], ...]:
        del directory
        return ()

    def standing(self, path: pathlib.Path) -> bool:
        return os.path.lexists(path)


DISK = Disk()
"""The disk, as the run reads it."""


class Restored(NamedTuple):
    """An entry a restore of the run writes (``Foreseen.restore``), as the run's reads after it
    find it until a removal of the run deletes it."""

    record: types.HashInfo | None
    """Its hash and executable bit: a file's, or a directory's, which hashes its listing; None
    for a directory a restore inside it creates, whose hash its listing gives."""
    members: listing.DirListing | None
    """A directory's listing, the files and empty directories the restore writes in it; None
    for a file."""
    size: int = 0
    """A single file's byte size (for hashing a directory holding it); 0 for a directory."""
    symlinks: tuple[tuple[str, pathlib.Path], ...] = ()
    """Each symlink the restore's checkout writes, by its relpath in the entry (empty for the
    entry itself), with the real path it names: the cache's whole tree of a directory, or a file's
    object; none for a copy or a hard link."""
    mtimes: tuple[tuple[str, float], ...] = ()
    """The modification time the checkout leaves on each file it copies or hard-links, by its
    relpath in the entry (empty for the entry itself): its cache object's, which a copy keeps
    and a hard link shares."""
    copies: tuple[str, ...] = ()
    """The relpath in the entry of each file the checkout copies, which it leaves writable by
    its owner (0o644, or 0o755 where executable); a hard link or a symlink reads with its cache
    object's mode (0o444 or 0o555)."""


class RestoredAt(NamedTuple):
    """What the run's restores leave at a path (``View.restored``): the restored entry that is or
    holds it, and the path's relpath inside that entry."""

    entry: Restored
    relpath: str
    """The path's relpath inside ``entry``, ``/``-separated; empty for the entry itself."""

    def file(self) -> types.FileHash | None:
        """The record of the file the restore leaves at the path: the restored file itself, or
        the entry at ``relpath`` of a restored directory's listing; None where it leaves a
        directory there, or nothing."""
        if not self.relpath:
            record = self.entry.record
            return None if record is None or "nfiles" in record else record
        members = self.entry.members
        if members is None:
            return None
        for member in members["files"]:
            if member["relpath"] == self.relpath:
                return types.FileHash(hash=member["hash"], isexec=member["isexec"])
        return None

    def opened_file(self, path: pathlib.Path) -> types.FileHash | None:
        """The record an open of the file ``path`` reads, where the restore leaves this entry
        there: the record of the file it leaves (``file``); ``IsADirectoryError`` where it leaves
        a directory, as the open raises; None where it leaves nothing."""
        record = self.file()
        if record is not None:
            return record
        if self.holds():
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), os.fspath(path))
        return None

    def holds(self) -> bool:
        """Whether the restore leaves an entry at the path: the restored entry itself, or a file,
        an empty directory or a directory on the way to one that its listing holds."""
        if not self.relpath:
            return True
        members = self.entry.members
        if members is None:
            return False
        inside = f"{self.relpath}/"
        listed = (*(member["relpath"] for member in members["files"]), *members["empty_dirs"])
        return any(path == self.relpath or path.startswith(inside) for path in listed)

    def directory(self) -> listing.DirListing | None:
        """The listing of the directory the restore leaves at the path; None for a file."""
        members = self.entry.members
        if members is None or not self.relpath:
            return members
        return sub_listing(members, self.relpath)


def sub_listing(members: listing.DirListing, relpath: str) -> listing.DirListing | None:
    """The listing of the directory ``relpath`` inside the directory that ``members`` lists, as
    hashing it on disk once restored lists it; None when ``members`` holds no such directory."""
    prefix = f"{relpath}/"
    files = list[types.DirManifestEntry]()
    for entry in members["files"]:
        if entry["relpath"].startswith(prefix):
            member = entry.copy()
            member["relpath"] = entry["relpath"].removeprefix(prefix)
            files.append(member)
    empty_dirs = [
        path.removeprefix(prefix) for path in members["empty_dirs"] if path.startswith(prefix)
    ]
    if not files and not empty_dirs and relpath not in members["empty_dirs"]:
        return None
    return {"files": files, "empty_dirs": empty_dirs}


def restored_listing(
    base: listing.DirListing, entries: Iterable[tuple[str, Restored]]
) -> listing.DirListing:
    """The listing ``base`` gives a directory once each restore of ``entries`` (by relpath)
    writes there, replacing whatever stood at or below its path, a deeper one last: a file at its
    record and size, a directory's files and empty directories, and nothing for a directory
    linked as the cache's whole tree, which a directory hash leaves out as a symlink."""
    files = {entry["relpath"]: entry for entry in base["files"]}
    empty = set(base["empty_dirs"])
    for relpath, restored in sorted(entries, key=lambda item: item[0].count("/")):
        inside = f"{relpath}/"
        files = {
            name: entry
            for name, entry in files.items()
            if name != relpath and not name.startswith(inside)
        }
        empty = {name for name in empty if name != relpath and not name.startswith(inside)}
        members = restored.members
        if members is None:
            record = restored.record
            assert record is not None and "nfiles" not in record, "a restored file has its record"
            files[relpath] = types.DirManifestEntry(
                relpath=relpath,
                hash=record["hash"],
                size=restored.size,
                # A .pvt without the bit restores the file without it
                isexec=bool(record["isexec"]),
            )
            continue
        if any(not name for name, _ in restored.symlinks):
            continue
        for member in members["files"]:
            name = f"{inside}{member['relpath']}"
            files[name] = types.DirManifestEntry(
                relpath=name, hash=member["hash"], size=member["size"], isexec=member["isexec"]
            )
        empty.update(f"{inside}{name}" for name in members["empty_dirs"])
        if not members["files"] and not members["empty_dirs"]:
            empty.add(relpath)
    return {
        "files": sorted(files.values(), key=lambda entry: os.fsencode(entry["relpath"])),
        "empty_dirs": sorted(empty, key=os.fsencode),
    }


class Touched(NamedTuple):
    """A touch of the run (``Foreseen.touch``): the time ``os.utime`` sets as an entry's access
    and modification time."""

    mtime: float


class Write(NamedTuple):
    """One removal, restore or touch of the run, as a view records it (``Effects.writes``), with
    where it landed at its turn, so a replay (``Foreseen.apply``) puts it there without reading
    the disk again."""

    path: pathlib.Path
    """The absolute workspace path as the write names it."""
    at: pathlib.Path
    """Where its entry stood at its turn: its directory resolved through the view, then its
    name; for a touch, the entry the path resolves to, each symlink followed."""
    entry: Restored | Touched | None
    """What a restore writes there, or the time a touch sets; None for a removal."""
    disk: pathlib.Path
    """For a removal, its entry as the disk's own resolution of its directory names it, by which
    the view keeps it (``Foreseen.remove``); ``at`` for a restore or a touch."""


class Effects(NamedTuple):
    """What the run's writes for one stage leave in the workspace for the stages after it, as a
    walk models them: one stage's share of a ``Foreseen`` record, which a later walk applies
    where it reaches that stage (``Foreseen.apply``)."""

    writes: list[Write]
    """Each removal, restore and touch, in the run's order (``Write``)."""
    writable: set[pathlib.Path]
    """Each directory whose owner write bit a chmod of the writes set, by the name the chmod
    reached (``Foreseen.keep_write_bit``)."""

    @classmethod
    def none(cls) -> Effects:
        """The effects of writes that changed nothing."""
        return cls(list[Write](), set[pathlib.Path]())

    def extend(self, effects: Effects) -> None:
        """Append ``effects`` after these writes, keeping their order and write bits."""
        self.writes.extend(effects.writes)
        self.writable.update(effects.writable)


class _Restore(NamedTuple):
    """A restore ``Foreseen`` records, under both forms of its path."""

    path: pathlib.Path
    """The path as the restore names it."""
    at: pathlib.Path
    """Where its entry stands: its directory resolved through the view, then its name."""
    entry: Restored
    inside: str = ""
    """For a key at a symlink's target, the relpath in ``entry`` of the link that names it."""
    alias: bool = False
    """Whether the key is where a symlink of the restore leads, not where its entry stands."""


def _named(gone: frozenset[str], relpath: str, is_dir: bool) -> bool:
    """The member filter of the entries ``gone``, by relpath."""
    del is_dir
    return relpath in gone


@final
class Foreseen:
    """A prediction's view (``state_dir.View``): the disk as the run's writes so far leave it, the
    walk's one record of them, read live, so each read sees the writes the run makes before it,
    in the run's order, and none it makes after. An entry the run removes is absent, by its path
    and by where it stands, and so is all below it; a read that resolves a symlink on the way to
    a removed entry, or whose target lies in one, reaches nothing, as the run's read of a link
    left dangling does, and a path resolves (``resolve``) as realpath resolves it once the entry
    is gone. An entry the run restores reads as its restore writes it (``restored``) until a
    later removal deletes it; a restore over a path removed before writes it again. A
    directory's owner write bit a chmod of the run set counts as set, under the name of the
    directory the chmod reached (``keep_write_bit``). An entry the run touches reads with the
    time the touch set (``touch``) until a later removal or restore replaces it. With nothing
    recorded, each read is ``DISK``'s, and resolves no path that ``DISK``'s does not."""

    __slots__ = ("_at", "_bits", "_entries", "_recording", "_removals", "_restores", "_times")

    def __init__(
        self,
        at: pygtrie.Trie[Write],
        entries: pygtrie.Trie[Write],
        bits: set[pathlib.Path],
        restores: pygtrie.Trie[_Restore],
        times: dict[pathlib.Path, float],
    ) -> None:
        self._at: pygtrie.Trie[Write] = at
        """Each removed path, keyed by the parts of both its forms: as given, and where its entry
        stands, its directory resolved, then its name, since a removal deletes the entry, not
        what a symlink there points to."""
        self._entries: pygtrie.Trie[Write] = entries
        """Each removed path, keyed by the parts of where its entry stands alone: the physical
        path a resolution reaches it by, and the one a directory's hash, which follows no
        symlink below the directory, lists it at."""
        self._restores: pygtrie.Trie[_Restore] = restores
        """Each restore no later removal deleted, keyed by the parts of both forms of its path
        (``_Restore.path``, ``_Restore.at``)."""
        self._times: dict[pathlib.Path, float] = times
        """The time each touch no later removal or restore replaced set, by the entry it
        reached (``Write.at``)."""
        self._bits: set[pathlib.Path] = bits
        self._recording: list[Effects] = list[Effects]()
        self._removals: tuple[list[Effects], ...] = (self._recording,)
        """The recordings each removal and restore joins: this view's, then those of each view it
        is a trial of (``trial``), read live, since it records its removals and restores in
        theirs."""

    @classmethod
    def empty(cls) -> Foreseen:
        """The view before the run writes anything."""
        none = list[tuple[pathlib.Path, Write]]()
        return cls(
            path_forms.parts_trie(none),
            path_forms.parts_trie(none),
            set[pathlib.Path](),
            path_forms.parts_trie(list[tuple[pathlib.Path, _Restore]]()),
            dict[pathlib.Path, float](),
        )

    @classmethod
    def with_bits(cls, bits: Iterable[pathlib.Path]) -> Foreseen:
        """The view where the run's writes before it removed nothing and set the write bits
        ``bits`` (``bits``' names, as ``keep_write_bit`` keeps them)."""
        view = cls.empty()
        view.add_bits(bits)
        return view

    def trial(self) -> Foreseen:
        """A view over the same removals and restores whose write bits a foreseen write may add
        to without adding them here: for a write whose bits the run keeps only where it meets
        nothing (``add_bits`` of its ``bits`` then). Each removal and restore it records is this
        view's too, and joins this view's recordings, as the run keeps it whatever the write
        meets after."""
        view = Foreseen(self._at, self._entries, set(self._bits), self._restores, self._times)
        view._removals = (view._recording, *self._removals)
        return view

    def copy(self) -> Foreseen:
        """A view of its own that starts from this view's record, which nothing it records
        joins, and no recording: a walk's view, from the start's (``status._walk``), whose later
        writes the start's own reads never see."""
        return Foreseen(
            self._at.copy(),
            self._entries.copy(),
            set(self._bits),
            self._restores.copy(),
            dict(self._times),
        )

    def bits(self) -> frozenset[pathlib.Path]:
        """Each directory whose owner write bit the record holds set."""
        return frozenset(self._bits)

    def add_bits(self, bits: Iterable[pathlib.Path]) -> None:
        """Record the write bits ``bits``, each named as ``bits`` names them."""
        for bit in bits:
            self._add_bit(bit)

    def keep_write_bit(self, directory: pathlib.Path) -> None:
        """Record that a chmod of the run set the owner write bit of ``directory``: under the name
        of the directory the chmod reached (``_reached``), so the bit holds for every path that
        reaches it."""
        self._add_bit(_reached(directory))

    def bit_kept(self, directory: pathlib.Path) -> bool:
        """Whether a chmod of the run set the owner write bit of the directory ``directory``
        reaches, through whatever path the chmod reached it (``keep_write_bit``)."""
        return bool(self._bits) and _reached(directory) in self._bits

    def remove(self, removed: Iterable[pathlib.Path]) -> None:
        """Record that the run deletes each absolute path of ``removed``, and with it each entry
        a restore of the run wrote there or below it (``restore``)."""
        for path in removed:
            self._write(self.removal(path))

    def removal(self, path: pathlib.Path) -> Write:
        """The run's removal of the absolute path ``path`` at this view's turn, recording
        nothing: what ``remove`` records, and ``apply`` replays."""
        # The disk's resolution keys it, not this view's: a removal the run makes found its
        # entry standing, so none removed before it lies on the way and both agree
        disk = DISK.resolve(path.parent) / path.name
        at = self.resolve(path.parent) / path.name if self._restores else disk
        return Write(path, at, None, disk)

    def restore(self, path: pathlib.Path, entry: Restored) -> None:
        """Record that a restore of the run writes ``entry`` at the absolute path ``path``, in
        place of whatever stood there: a removal or restore of the run there or below it before
        no longer answers for it. Its entry stands where the view resolves its directory, so a
        read through a link to that directory reaches it (``restored``)."""
        at = self.resolve(path.parent) / path.name
        self._write(Write(path, at, entry, at))

    def touch(self, path: pathlib.Path) -> None:
        """Record that the run sets the access and modification time of the entry ``path``
        resolves to, each symlink followed, to now (``os.utime``)."""
        at = self.resolve(path)
        self._write(Write(path, at, Touched(time.time()), at))

    def apply(self, effects: Effects) -> None:
        """Record ``effects`` in the order the run made their removals, restores and touches,
        each where it landed at its turn (``Write``)."""
        self.add_bits(effects.writable)
        for write in effects.writes:
            self._write(write)

    def _write(self, write: Write) -> None:
        """Record ``write`` where it landed, and in each open recording."""
        entry = write.entry
        if isinstance(entry, Touched):
            self._times[write.at] = entry.mtime
        elif entry is None:
            if self._restores:
                self._forget_restores(write.path, write.disk, write.at)
            if self._times:
                self._forget_times(write.disk, write.at)
            self._at[write.path.parts] = write
            self._at[write.disk.parts] = write
            self._entries[write.disk.parts] = write
        else:
            if self._entries:
                self._forget_removals(write.path, write.at)
            if self._restores:
                self._forget_restores(write.path, write.at)
            if self._times:
                self._forget_times(write.at)
            self._restores[write.at.parts] = _Restore(write.path, write.at, entry)
            for relpath, target in entry.symlinks:
                self._restores[target.parts] = _Restore(
                    write.path, write.at, entry, relpath, alias=True
                )
        for recording in self._removals:
            for effects in recording:
                effects.writes.append(write)

    @contextlib.contextmanager
    def recording(self, effects: Effects) -> Iterator[None]:
        """Also record in ``effects``, a stage's, each path removed, restored or touched and each
        write bit newly set inside the block, whatever it raises, as the run keeps what its
        writes did."""
        self._recording.append(effects)
        try:
            yield
        finally:
            # By identity: effects compare by value, and an outer recording can hold equal sets
            index = len(self._recording) - 1
            while self._recording[index] is not effects:
                index -= 1
            del self._recording[index]

    def deletes_entry(self, path: pathlib.Path) -> bool:
        """Whether the record removes the entry at ``path``: it is, or lies inside, a removed path
        by its path; or the kernel's resolution of its directory (``_resolution``) meets a removed
        entry, a link on the way included, which the disk's own resolution of that directory still
        passes; or that resolution ends with nothing stopping it and the entry where it leads is,
        or lies inside, a removed path. The entry, not what a symlink there names, as ``lstat``
        reads it. Where the disk stops that resolution first (a missing component, a file or a
        loop on the way, a directory this user cannot search before ``..``), the disk's own read
        answers."""
        if not self._entries:
            return False
        if path_forms.enclosing(self._at, path) is not None:
            return True
        directory = _resolution(path.parent, self._entries, whole=False)
        return directory.removed or (
            directory.reached
            and path_forms.enclosing(self._at, directory.path / path.name) is not None
        )

    def removed(self, path: pathlib.Path) -> bool:
        if not self._entries and not self._restores:
            return False
        walked = self._walk(path, whole=False)
        # A removal forgets the restore it deletes, and with it the directories that restore
        # made on the way, so the walk can stop at one of those before the removed entry
        return walked.removed or (
            not walked.touched and path_forms.enclosing(self._at, path) is not None
        )

    def lexists(self, path: pathlib.Path) -> bool:
        if not self._entries and not self._restores:
            return os.path.lexists(path)
        try:
            found = self._recorded_lstat(path)
        except OSError:
            return False
        return os.path.lexists(path) if found is None else True

    def lstat(self, path: pathlib.Path) -> os.stat_result:
        found = self._lstat(path)
        return self._timed(found, self.resolve(path.parent) / path.name) if self._times else found

    def _lstat(self, path: pathlib.Path) -> os.stat_result:
        if self._entries or self._restores:
            found = self._recorded_lstat(path)
            if found is not None:
                return found
        return os.lstat(path)

    def stat(self, path: pathlib.Path) -> os.stat_result:
        found = self._stat(path)
        return self._timed(found, self.resolve(path)) if self._times else found

    def _stat(self, path: pathlib.Path) -> os.stat_result:
        if not self._entries and not self._restores:
            return os.stat(path)
        resolved = self._walk(path, whole=False)
        if not resolved.touched:
            return os.stat(path)
        if not resolved.reached:
            raise resolved.made or state_dir_mod.os_error(errno.ENOENT, path)
        projected = _restored_mode(resolved.path, self._entries, self._restores)
        if projected is not None:
            return _projected_stat(path, resolved.path, projected, self._restores)
        return os.stat(resolved.path)

    def _timed(self, found: os.stat_result, at: pathlib.Path) -> os.stat_result:
        """``found``, the status of the entry at ``at``, with the time a touch set there."""
        mtime = self._times.get(at)
        if mtime is None:
            return found
        return os.stat_result((*found[:7], mtime, mtime, mtime))

    def access(self, path: pathlib.Path, mode: int) -> bool:
        if not self._entries and not self._restores:
            return state_dir_mod.effective_access(path, mode)
        resolved = self._walk(path, whole=True)
        if not resolved.touched:
            return state_dir_mod.effective_access(path, mode)
        if not resolved.reached:
            return False
        projected = _restored_mode(resolved.path, self._entries, self._restores)
        if projected is not None:
            if projected == 0 or self.removed(path):
                return False
            return not (
                (mode & os.R_OK and not projected & stat.S_IRUSR)
                or (mode & os.W_OK and not projected & stat.S_IWUSR)
                or (mode & os.X_OK and not projected & stat.S_IXUSR)
            )
        return not self.removed(path) and state_dir_mod.effective_access(resolved.path, mode)

    def writable(self, directory: pathlib.Path) -> bool:
        if not self._entries and not self._restores:
            return state_dir_mod.writable(directory, self.bit_kept)
        resolved = self._walk(directory, whole=True)
        if not resolved.touched:
            return state_dir_mod.writable(directory, self.bit_kept)
        if not resolved.reached:
            return False
        projected = _restored_mode(resolved.path, self._entries, self._restores)
        if projected is not None:
            return stat.S_ISDIR(projected) and self.access(directory, os.W_OK | os.X_OK)
        return not self.removed(directory) and state_dir_mod.writable(resolved.path, self.bit_kept)

    def _walk(self, path: pathlib.Path, *, whole: bool) -> _Resolution:
        """``path`` resolved through the record (``_resolution``): through its restores where it
        holds any (``restored_resolution``)."""
        if self._restores:
            return restored_resolution(path, self._entries, self._restores, whole=whole)
        return _resolution(path, self._entries, whole=whole)

    def _recorded_lstat(self, path: pathlib.Path) -> os.stat_result | None:
        """``lstat`` of ``path`` as the record leaves it, raising as it does, where the resolution
        of its directory or its entry meets anything the record holds; None where it meets
        nothing, for the disk's own ``lstat`` of ``path``."""
        parent = self._walk(path.parent, whole=False)
        at = parent.path / path.name
        projected = (
            _restored_mode(at, self._entries, self._restores, follow=False)
            if parent.reached
            else None
        )
        if not parent.touched and projected is None:
            if self.deletes_entry(path):
                raise state_dir_mod.os_error(errno.ENOENT, path)
            return None
        if not parent.reached:
            raise parent.made or state_dir_mod.os_error(errno.ENOENT, path)
        if projected is not None:
            return _projected_stat(path, at, projected, self._restores)
        if self.deletes_entry(path):
            raise state_dir_mod.os_error(errno.ENOENT, path)
        return os.lstat(at)

    def untouched(self, path: pathlib.Path) -> bool:
        """Whether an open of ``path``, each symlink on the way followed, meets nothing the
        record holds: no removed entry, and no entry, directory or symlink a restore writes, so
        the disk's own open of ``path`` is the one the run makes."""
        if not self._entries and not self._restores:
            return True
        return not self._walk(path, whole=True).touched

    def skipped(self, directory: pathlib.Path) -> Callable[[str, bool], bool] | None:
        if not self._entries:
            return None
        root = self._form(directory).parts
        if not self._entries.has_subtrie(root):
            return None
        gone = frozenset("/".join(parts[len(root) :]) for parts in self._entries.keys(prefix=root))
        return functools.partial(_named, gone)

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        if not self._entries and not self._restores:
            return DISK.resolve(path)
        resolved = self._walk(path, whole=True)
        return resolved.path if resolved.touched else DISK.resolve(path)

    def _form(self, path: pathlib.Path) -> pathlib.Path:
        """``path`` resolved through the record, for a lookup in it (``restored``,
        ``restored_in``, ``skipped``): ``DISK``'s counterparts of those read nothing, so where
        the resolution meets no record this makes no call of the run's, as ``resolve`` does."""
        return self._walk(path, whole=True).path

    def resolve_problem(self, path: pathlib.Path) -> OSError | None:
        if not self._entries and not self._restores:
            return DISK.resolve_problem(path)
        resolved = self._walk(path, whole=False)
        return resolved.made if resolved.touched else DISK.resolve_problem(path)

    def restored(self, path: pathlib.Path) -> RestoredAt | None:
        if not self._restores:
            return None
        form = self._form(path)
        found = _restore_at(self._restores, form)
        if found is None:
            if self._restores.has_subtrie(form.parts) and _restored_mode(
                form, self._entries, self._restores
            ):
                members = restored_listing({"files": [], "empty_dirs": []}, self.restored_in(form))
                return RestoredAt(Restored(None, members), "")
            return None
        if any(form.parts[:end] in self._at for end in range(found.depth + 1, len(form.parts) + 1)):
            return None
        return RestoredAt(found.restore.entry, found.relpath)

    def restored_in(self, directory: pathlib.Path) -> tuple[tuple[str, Restored], ...]:
        if not self._restores:
            return ()
        root = self._form(directory).parts
        if not self._restores.has_subtrie(root):
            return ()
        depth = len(root)
        return tuple(
            ("/".join(key[depth:]), self._restores[key].entry)
            for key in self._restores.keys(prefix=root)
            if len(key) > depth and not self._restores[key].alias
        )

    def standing(self, path: pathlib.Path) -> bool:
        if self.removed(path):
            return False
        if not self._entries and not self._restores:
            return os.path.lexists(path)
        parent = self._walk(path.parent, whole=False)
        at = parent.path / path.name
        found = _restore_at(self._restores, at) if parent.reached else None
        if found is not None and not found.restore.alias:
            return False
        if not parent.touched:
            return os.path.lexists(path)
        return parent.reached and os.path.lexists(at)

    def _forget_restores(self, *forms: pathlib.Path) -> None:
        """Drop each restore at or below a path of ``forms``: a later removal deleted, or a
        later restore replaced, what it wrote. A cache object outside ``forms`` that a dropped
        restore's symlink names stays keyed to another restore that still links to it, if one
        does."""
        gone = dict[pathlib.Path, _Restore]()
        for form in forms:
            if form.parts in self._restores or self._restores.has_subtrie(form.parts):
                gone.update((found.path, found) for found in self._restores.values(form.parts))
        for found in gone.values():
            for key in (found.path.parts, found.at.parts):
                if key in self._restores and not self._restores[key].alias:
                    del self._restores[key]
        for found in gone.values():
            for _, target in found.entry.symlinks:
                key = target.parts
                if (
                    key in self._restores
                    and self._restores[key].alias
                    and self._restores[key].path == found.path
                ):
                    heir = (
                        None
                        if any(target.is_relative_to(form) for form in forms)
                        else self._linking(target)
                    )
                    if heir is None:
                        del self._restores[key]
                    else:
                        self._restores[key] = heir

    def _linking(self, target: pathlib.Path) -> _Restore | None:
        """The alias at ``target`` of a recorded restore one of whose symlinks names it."""
        for stored in self._restores.values():
            if stored.alias:
                continue
            for relpath, linked in stored.entry.symlinks:
                if linked == target:
                    return stored._replace(inside=relpath, alias=True)
        return None

    def _forget_removals(self, *forms: pathlib.Path) -> None:
        """Drop each removal at or below a path of ``forms``, under each of its keys: a later
        restore wrote the path again."""
        gone = dict[pathlib.Path, Write]()
        for form in forms:
            for trie in (self._at, self._entries):
                if form.parts in trie or trie.has_subtrie(form.parts):
                    gone.update((write.path, write) for write in trie.values(form.parts))
        for removed in gone.values():
            for trie, key in (
                (self._at, removed.path.parts),
                (self._at, removed.disk.parts),
                (self._entries, removed.disk.parts),
            ):
                if key in trie:
                    del trie[key]

    def _forget_times(self, *forms: pathlib.Path) -> None:
        """Drop the time of each touched entry at or below a path of ``forms``: a later removal
        deleted it, or a later restore replaced it."""
        for at in [at for at in self._times if any(at.is_relative_to(form) for form in forms)]:
            del self._times[at]

    def _add_bit(self, bit: pathlib.Path) -> None:
        """Record the write bit of the directory named ``bit``, and in each recording where it is
        new."""
        if bit in self._bits:
            return
        self._bits.add(bit)
        for effects in self._recording:
            effects.writable.add(bit)


def _reached(directory: pathlib.Path) -> pathlib.Path:
    """The directory ``os.access``, ``os.stat`` and ``os.chmod`` of ``directory`` reach, named by
    its path with every symlink resolved (``os.path.realpath``): the one name its write bit is
    kept under. A directory a bind mount shows at a second path keeps a second name."""
    return pathlib.Path(os.path.realpath(directory))


def _restored_mode(
    path: pathlib.Path,
    removed: pygtrie.Trie[Write] | None,
    restored: pygtrie.Trie[_Restore],
    *,
    follow: bool = True,
) -> int | None:
    """The type and owner mode a restore leaves at ``path``, zero for a member it does not
    restore, or None where no restore changes the disk entry. A directory restored as a symlink to
    the cache's whole tree reads as a symlink without ``follow`` (``lstat``) and as a directory
    with ``follow`` (``stat``). Directories on the way to a restored entry are made by that
    restore, even below a removed directory."""
    found = _restore_at(restored, path)
    if found is not None:
        if removed is not None and any(
            path.parts[:end] in removed for end in range(found.depth + 1, len(path.parts) + 1)
        ):
            return 0
        stored, relpath = found.restore, found.relpath
        at = RestoredAt(stored.entry, relpath)
        if not at.holds():
            return 0
        if (
            not follow
            and not stored.alias
            and any(name == relpath for name, _ in stored.entry.symlinks)
        ):
            return stat.S_IFLNK | 0o777
        record = at.file()
        if record is not None:
            copied = not stored.alias and relpath in stored.entry.copies
            return stat.S_IFREG | (0o200 if copied else 0) | (0o555 if record["isexec"] else 0o444)
        return stat.S_IFDIR | 0o755
    if restored.has_subtrie(path.parts) and (
        (removed is not None and path_forms.enclosing(removed, path) is not None)
        or not os.path.lexists(path)
    ):
        return stat.S_IFDIR | 0o755
    return None


def _parts(relpath: str) -> tuple[str, ...]:
    """The parts of a ``/``-separated relpath; none for an empty one."""
    return tuple(relpath.split("/")) if relpath else ()


class _StoredAt(NamedTuple):
    """The restore the record keys at a path or nearest above it (``_restore_at``)."""

    restore: _Restore
    depth: int
    """The count of parts of its key."""
    relpath: str
    """The path's relpath inside the restore's entry, through the link that names the key for
    an alias (``_Restore.inside``)."""


def _restore_at(restores: pygtrie.Trie[_Restore], path: pathlib.Path) -> _StoredAt | None:
    """The restore ``restores`` keys at ``path`` or nearest above it, or None."""
    step = restores.longest_prefix(path.parts)
    if step is None or not step.is_set:
        return None
    stored = restores[step.key]
    depth = len(step.key)
    return _StoredAt(stored, depth, "/".join((*_parts(stored.inside), *path.parts[depth:])))


def _link_target(path: pathlib.Path, restores: pygtrie.Trie[_Restore] | None) -> str:
    """What the symlink ``path`` names: a restore's link where one of the run's restores writes
    it there (``Restored.symlinks``), else the disk's."""
    found = None if restores is None else _restore_at(restores, path)
    if found is not None and not found.restore.alias:
        for name, target in found.restore.entry.symlinks:
            if name == found.relpath:
                return os.fspath(target)
    return os.readlink(path)


def _projected_stat(
    path: pathlib.Path, at: pathlib.Path, mode: int, restores: pygtrie.Trie[_Restore]
) -> os.stat_result:
    """Metadata of the restored entry the record keys at ``at``, read as ``path``, for checks of
    its type, size, owner, filesystem and age. A restore creates it as this user on its nearest
    existing ancestor's filesystem, with the size (``_restored_size``) and modification time
    (``_restored_mtime``) its checkout leaves and its inode changed now; no inode of the
    pre-restore entry can identify it as an existing checkout."""
    if mode == 0:
        raise state_dir_mod.os_error(errno.ENOENT, path)
    parent = path.parent
    while True:
        try:
            device = os.stat(parent).st_dev
            break
        except FileNotFoundError:
            parent = parent.parent
    size = _restored_size(at, mode, restores)
    mtime = _restored_mtime(at, restores)
    return os.stat_result(
        (mode, 0, device, 1, os.geteuid(), os.getegid(), size, 0, mtime, time.time())
    )


def _restored_size(path: pathlib.Path, mode: int, restored: pygtrie.Trie[_Restore]) -> int:
    """The size of the entry of type ``mode`` the run's restores leave at ``path``: a file's,
    its record's (``Restored.size``, or its listing entry's in a restored directory), which the
    cache object a restore's symlink names has too; a symlink's, the length of the path it
    holds; zero for a directory."""
    if stat.S_ISLNK(mode):
        return len(os.fsencode(_link_target(path, restored)))
    found = _restore_at(restored, path)
    if not stat.S_ISREG(mode) or found is None:
        return 0
    entry = found.restore.entry
    if not found.relpath:
        return entry.size
    for member in [] if entry.members is None else entry.members["files"]:
        if member["relpath"] == found.relpath:
            return member["size"]
    return 0


def _restored_mtime(path: pathlib.Path, restored: pygtrie.Trie[_Restore]) -> float:
    """The modification time of the entry the run's restores leave at ``path``: for a file a
    checkout copies or hard-links, its cache object's (``Restored.mtimes``); for the cache
    object a restore's symlink names, the object's own, a read the run's makes through that
    link; else the time of this read, as the restore makes a symlink or a directory, or a
    download publishes an object, when it runs."""
    found = _restore_at(restored, path)
    if found is not None:
        if found.restore.alias:
            with contextlib.suppress(OSError):
                return os.stat(path).st_mtime
        else:
            for name, mtime in found.restore.entry.mtimes:
                if name == found.relpath:
                    return mtime
    return time.time()


class _Link(NamedTuple):
    """A symlink the walk (``_resolution``) follows, held on its stack below the parts of its
    target, so the walk knows where that target is resolved: the link, and the count of links
    followed before it."""

    path: pathlib.Path
    links: int


class _Resolution(NamedTuple):
    """What resolving a path meets (``_resolution``)."""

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
    the order the walk first meets it (``_resolution``, which resolves ``path`` as
    ``os.path.realpath`` does): each directory and each symlink on the way, ``path``'s own entry
    included, each named where it stands (its directory resolved, then its name). The kernel's
    resolution of ``path`` that reaches its end passes each of them where it stands, also a
    directory the walk leaves again by ``..``."""
    walked = list[pathlib.Path]()
    _resolution(path, None, whole=True, walked=walked)
    return tuple(dict.fromkeys(walked))


def restored_resolution(
    path: pathlib.Path,
    entries: pygtrie.Trie[Write],
    restores: pygtrie.Trie[_Restore],
    *,
    whole: bool,
) -> _Resolution:
    """``_resolution`` of ``path`` through a record that holds restores: the prediction's
    stand-in for the one lookup the kernel makes on the disk the run's restores wrote. It is a
    function of its own so that a check of the reads a prediction makes can count each such
    walk as that one lookup."""
    return _resolution(path, entries, whole=whole, restores=restores)


def _resolution(
    path: pathlib.Path,
    entries: pygtrie.Trie[Write] | None,
    *,
    whole: bool,
    walked: list[pathlib.Path] | None = None,
    restores: pygtrie.Trie[_Restore] | None = None,
) -> _Resolution:
    """Resolve ``path`` as Python 3.13's ``os.path.realpath`` does, step for step, where each
    entry ``entries`` holds (``Foreseen._entries``) is absent with all below it: realpath goes on
    past an absent component by name. On the way, note where the kernel's resolution stops
    instead, both for a lookup (``os.stat``) and for an open that makes the entry (``O_CREAT``):
    a missing or removed component (for the open, one with more after it), one that is no
    directory with more after it, a directory this user cannot search (``os.lstat``'s error, or
    ``effective_access`` before ``.`` or ``..``), a loop or more than ``_MAX_LINKS`` links; and,
    for the open, a last name written as a directory, which it refuses before looking it up.
    Each resolution stops at the first; unless ``whole``, the walk stops once both have. Each
    component the walk finds standing joins ``walked``, where given, each time the walk meets
    it."""
    text = os.fspath(path)
    current = pathlib.Path("/" if text.startswith("/") else os.getcwd())
    rest = list[str | _Link](reversed(text.split("/")))
    parts = len(rest)
    names = parts - rest.count("")
    seen = dict[pathlib.Path, pathlib.Path | None]()
    inside = dict[pathlib.Path, int]()
    links = 0
    looked: int | None = None
    removed = False
    made: int | None = None
    touched = False
    while parts and (whole or looked is None or made is None):
        part = rest.pop()
        if isinstance(part, _Link):
            seen[part.path] = current
            inside[part.path] = links - part.links
            continue
        parts -= 1
        if not part:
            continue
        names -= 1
        last = not names
        if part in (".", ".."):
            projected = None if restores is None else _restored_mode(current, entries, restores)
            touched = touched or projected is not None
            searchable = (
                bool(projected & stat.S_IXUSR)
                if projected is not None
                else state_dir_mod.effective_access(current, os.X_OK)
            )
            if not (looked and made) and not searchable:
                looked, made = looked or errno.EACCES, made or errno.EACCES
            elif last:
                made = made or errno.EISDIR
            if part == "..":
                current = current.parent
            continue
        candidate = current / part
        gone = entries is not None and path_forms.enclosing(entries, candidate) is not None
        try:
            projected = (
                None
                if restores is None
                else _restored_mode(candidate, entries, restores, follow=False)
            )
            if projected is not None:
                mode = projected or None
                gone = projected == 0
                touched = True
            else:
                mode = None if gone else os.lstat(candidate).st_mode
                touched = touched or gone
        except FileNotFoundError:
            mode = None
        except OSError as error:
            looked, made = looked or error.errno, made or error.errno
            current = candidate
            continue
        # Only empty parts after the last name: a trailing slash writes it as a directory
        as_dir = last and parts > 0
        if as_dir:
            made = made or errno.EISDIR
        if walked is not None and mode is not None:
            walked.append(candidate)
        if mode is None:
            if looked is None:
                looked, removed = errno.ENOENT, gone
            if not last:
                made = made or errno.ENOENT
            current = candidate
        elif not stat.S_ISLNK(mode):
            if not stat.S_ISDIR(mode):
                if not last or as_dir:
                    looked = looked or errno.ENOTDIR
                if not last:
                    made = made or errno.ENOTDIR
            current = candidate
        elif candidate in seen:
            # realpath takes what the link resolved to, or the link itself inside its own
            # resolution, where the kernel follows it again and never ends
            resolved = seen[candidate]
            if resolved is None:
                looked, made = looked or errno.ELOOP, made or errno.ELOOP
                current = candidate
            else:
                links += inside[candidate]
                if links > _MAX_LINKS:
                    looked, made = looked or errno.ELOOP, made or errno.ELOOP
                current = resolved
        else:
            links += 1
            if links > _MAX_LINKS:
                looked, made = looked or errno.ELOOP, made or errno.ELOOP
            try:
                target = _link_target(candidate, restores)
            except OSError as error:
                looked, made = looked or error.errno, made or error.errno
                current = candidate
                continue
            if target.startswith("/"):
                current = pathlib.Path("/")
            seen[candidate] = None
            rest.append(_Link(candidate, links - 1))
            body = target.split("/")
            rest.extend(reversed(body))
            parts += len(body)
            names += len(body) - body.count("")
    problem = None if made is None else state_dir_mod.os_error(made, path)
    return _Resolution(current, removed, looked is None, problem, touched)
