"""The workspace as a check reads it (``state_dir.View``): the disk itself, for the run
(``disk.DISK``), or the disk as the run's earlier writes leave it, for a prediction of the run,
which makes none of them (``Foreseen``): the entries its removals delete and those its restores
write, in its order."""

from __future__ import annotations

import contextlib
import errno
import os
import pathlib
import stat
import time
from typing import TYPE_CHECKING, ClassVar, NamedTuple, final

from pivot import config
from pivot import state_dir as state_dir_mod
from pivot.storage import (
    dir_entries,
    disk,
    path_forms,
    regular_file,
    resolution,
    restore_record,
    view_permissions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from types import TracebackType

    import pygtrie

    from pivot.storage import cache


@final
class _AsGiven:
    """A block whose every ``OSError`` names ``path`` as its caller spelled it, as the kernel's
    call on that spelling names it, whichever path inside the view met the error."""

    __slots__ = ("_text",)

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._text = os.fspath(path)

    def __enter__(self) -> None:
        return None

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if isinstance(error, OSError):
            error.filename = self._text


class TimesSet(NamedTuple):
    """A time the run sets as an entry's access and modification time (``Foreseen.set_times``,
    ``os.utime``)."""

    mtime: float
    inode: tuple[int, int] | None
    """The device and inode numbers of the entry, which each name of it shares, where it stands
    on the disk; None for an entry only the record holds, which ``Write.at`` names."""


class Write(NamedTuple):
    """One removal, restore or time set of the run, as a view records it (``Effects.writes``),
    with where it landed at its turn, so a replay (``Foreseen.apply``) puts it there without
    reading the disk again."""

    path: pathlib.Path
    """The absolute workspace path as the write names it."""
    at: pathlib.Path
    """Where its entry stood at its turn, by which the view keeps it: its directory resolved
    through the view (``Foreseen.resolve``), then its name, since a removal or a restore
    replaces the entry, not what a symlink there names; for a time set, the entry the path
    resolves to, each symlink followed."""
    entry: restore_record.Restored | TimesSet | None
    """What a restore writes there, or the time set there; None for a removal."""


class Effects(NamedTuple):
    """What the run's writes for one stage leave in the workspace for the stages after it, as a
    walk models them: one stage's share of a ``Foreseen`` record, which a later walk applies
    where it reaches that stage (``Foreseen.apply``)."""

    writes: list[Write]
    """Each removal, restore and time set, in the run's order (``Write``)."""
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


class _Times(NamedTuple):
    """The times the run sets on entries (``Foreseen.set_times``)."""

    inodes: dict[tuple[int, int], float]
    """By the device and inode numbers of an entry on the disk, which each name of it shares."""
    entries: pygtrie.Trie[float]
    """By the parts of the path of an entry only the record holds (a copy a restore writes, an
    object only a download publishes), until a later removal or restore there."""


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
    directory's owner write bit a chmod of the run set counts as set, in its status, this user's
    access and ``writable``, under the name of the directory the chmod reached
    (``keep_write_bit``). An entry the run sets a time on (``set_times``) reads with that time:
    an inode on the disk under each of its names, an entry only the record holds until a later
    removal or restore replaces it. With nothing recorded, each read is ``disk.DISK``'s, and
    resolves no path that ``disk.DISK``'s does not. Beside the writes it keeps what the walk's
    output checks read of each file they found unlike its record (``changed_hash``)."""

    __slots__ = (
        "_answers",
        "_answers_stamp",
        "_at",
        "_bits",
        "_changed",
        "_changes",
        "_entries",
        "_recording",
        "_recordings",
        "_restores",
        "_times",
    )

    READ_ONLY: ClassVar[frozenset[str]] = frozenset(
        {
            "access",
            "answers",
            "bit_kept",
            "bits",
            "changed_hash",
            "copy",
            "empty",
            "entries",
            "entries_strict",
            "import_entry",
            "import_link",
            "import_searchable",
            "landing",
            "lexists",
            "listdir",
            "lstat",
            "open_regular",
            "realpath",
            "read_only",
            "readlink",
            "recording",
            "removal",
            "removed",
            "removed_entries",
            "resolve",
            "resolve_problem",
            "restore_records",
            "restored",
            "standing",
            "stat",
            "time_set",
            "trial",
            "untouched",
            "walk",
            "with_bits",
            "within",
            "writable",
            "writes_inside",
        }
    )
    """Each public method that changes nothing a read through the view answers. Every other one
    is a mutator, which drops the answers the view keeps (``answers``); a test lists the public
    methods and fails on one that is in neither group."""

    def __init__(  # noqa: PLR0913 - each store of the record
        self,
        at: pygtrie.Trie[Write],
        entries: pygtrie.Trie[Write],
        bits: set[pathlib.Path],
        restores: restore_record.Restores,
        times: _Times,
    ) -> None:
        self._at: pygtrie.Trie[Write] = at
        """Each removed path, keyed by the parts of both its forms: as given, and where its entry
        stands (``Write.at``), since a removal deletes the entry, not what a symlink there points
        to."""
        self._entries: pygtrie.Trie[Write] = entries
        """Each removed path, keyed by the parts of where its entry stands alone: the physical
        path a resolution reaches it by, and the one a directory's hash, which follows no
        symlink below the directory, lists it at."""
        self._restores: restore_record.Restores = restores
        """Each restore no later removal deleted."""
        self._times: _Times = times
        self._bits: set[pathlib.Path] = bits
        self._recording: list[Effects] = list[Effects]()
        self._recordings: tuple[list[Effects], ...] = (self._recording,)
        """Each list of recordings a write joins: this view's (``_recording``), then that of each
        view it is a trial of (``trial``), read live, since each write a trial records is that
        view's too."""
        self._changed: dict[tuple[int, int], str] = dict[tuple[int, int], str]()
        """The content hash an output check of the walk read of each file it found unlike its
        record, by the device and inode numbers of the file: a cache object that is that inode
        holds those bytes, whichever of the paths naming it the run's writes then remove."""
        self._changes: list[int] = [0]
        """How many times the record or the write bits changed: one count that a view shares with
        each trial of it (``trial``), since a write a trial records is this view's too."""
        self._answers: dict[object, object] = {}
        self._answers_stamp: tuple[int, ...] | None = None

    @classmethod
    def empty(cls) -> Foreseen:
        """The view before the run writes anything."""
        none = list[tuple[pathlib.Path, Write]]()
        return cls(
            path_forms.parts_trie(none),
            path_forms.parts_trie(none),
            set[pathlib.Path](),
            restore_record.Restores.empty(),
            _Times(
                dict[tuple[int, int], float](),
                path_forms.parts_trie(list[tuple[pathlib.Path, float]]()),
            ),
        )

    @classmethod
    def with_bits(cls, bits: Iterable[pathlib.Path]) -> Foreseen:
        """The view where the run's writes before it removed nothing and set the write bits
        ``bits`` (``bits``' names, as ``keep_write_bit`` keeps them)."""
        view = cls.empty()
        view.add_bits(bits)
        return view

    def trial(self) -> Foreseen:
        """A view over the same record of writes whose write bits a foreseen write may add to
        without adding them here: for a write whose bits the run keeps only where it meets nothing
        (``add_bits`` of its ``bits`` then). Each removal, restore and time set it records is this
        view's too, and joins this view's recordings, as the run keeps it whatever the write meets
        after."""
        view = Foreseen(self._at, self._entries, set(self._bits), self._restores, self._times)
        view._recordings = (view._recording, *self._recordings)
        view._changed = self._changed
        view._changes = self._changes
        return view

    def copy(self) -> Foreseen:
        """A view of its own that starts from this view's record, which nothing it records
        joins, and no recording: a walk's view, from the start's (``status._walk``), whose later
        writes the start's own reads never see."""
        view = Foreseen(
            self._at.copy(),
            self._entries.copy(),
            set(self._bits),
            self._restores.copy(),
            _Times(dict(self._times.inodes), self._times.entries.copy()),
        )
        view._changed = dict(self._changed)
        return view

    def bits(self) -> frozenset[pathlib.Path]:
        """Each directory whose owner write bit the record holds set."""
        return frozenset(self._bits)

    def record_changed(self, held: os.stat_result, digest: str) -> None:
        """Record that an output check read ``digest`` of the file whose status is ``held``,
        which it found unlike its record."""
        self._changed[(held.st_dev, held.st_ino)] = digest
        self._changes[0] += 1

    def changed_hash(self, held: os.stat_result) -> str | None:
        """The content hash an output check of the walk read of the file that is the inode whose
        status is ``held``, where it found that file unlike its record (``record_changed``); else
        None."""
        return self._changed.get((held.st_dev, held.st_ino))

    def answers(self, outside: tuple[int, ...]) -> dict[object, object]:
        """The answers kept of reads through this view, by read: the reads asked since the view
        last changed and since ``outside`` last moved, the state of what else the answers rest
        on (``fingerprint._answer``: the run's writes and the walk's cache model). Each mutator
        drops them, and so does a move of ``outside``. The stamp is read before the caller asks
        a read it misses, and a mutator counts its change after it is made, so an answer asked
        while the view changes is kept under a stamp that no longer holds."""
        stamp = (self._changes[0], *outside)
        if stamp != self._answers_stamp:
            self._answers = {}
            self._answers_stamp = stamp
        return self._answers

    def add_bits(self, bits: Iterable[pathlib.Path]) -> None:
        """Record the write bits ``bits``, each named as ``bits`` names them."""
        for bit in bits:
            self._add_bit(bit)

    def keep_write_bit(self, directory: pathlib.Path) -> None:
        """Record that a chmod of the run set the owner write bit of ``directory``: under the
        real path the chmod reached (``view_permissions.reached``), so each path that resolves
        to it sees the bit, and a bind-mount alias of it, which keeps a name of its own, does not."""
        self._add_bit(view_permissions.reached(directory))

    def bit_kept(self, directory: pathlib.Path) -> bool:
        """Whether a chmod of the run set the owner write bit of the directory ``directory``
        reaches, through whatever path the chmod reached it (``keep_write_bit``)."""
        return bool(self._bits) and view_permissions.reached(directory) in self._bits

    def remove(self, removed: Iterable[pathlib.Path]) -> None:
        """Record that the run deletes each absolute path of ``removed``, and with it each entry
        a restore of the run wrote there or below it (``restore``)."""
        for path in removed:
            self._write(self.removal(path))

    def removal(self, path: pathlib.Path) -> Write:
        """The run's removal of the absolute path ``path`` at this view's turn, recording
        nothing: what ``remove`` records, and ``apply`` replays. Its entry stands where the view
        resolves its directory at this turn (``resolve``): past a user's symlink an earlier
        restore replaced with a directory, in that directory, not in the link's old target."""
        return Write(path, self.resolve(path.parent) / path.name, None)

    def restore(self, path: pathlib.Path, entry: restore_record.Restored) -> None:
        """Record that a restore of the run writes ``entry`` at the absolute path ``path``, in
        place of whatever stood there: a removal or restore of the run whose entry stood there or
        below it no longer answers for it. A removal made through a user's symlink there deleted
        what the link named, which the restore, replacing the link alone, leaves deleted
        (``_forget_removals``). Its entry stands where the view resolves its directory, so a read
        through a link to that directory reaches it (``restored``). A restore that leaves the
        entry as it stands (``Restored.unchanged``) writes, and records, nothing."""
        if entry.unchanged:
            return
        at = self.resolve(path.parent) / path.name
        self._write(Write(path, at, entry))

    def time_set(self, path: pathlib.Path) -> Write:
        """The run's setting of the access and modification time of the entry ``path`` resolves
        to, each symlink followed, to now (``os.utime``), as this view reads ``path`` at its turn,
        recording nothing: of its inode where it stands on the disk, which each other name of it
        shares, a hard link a restore makes included, else of the entry the record holds there.
        What ``set_times`` records. Raises what ``stat`` raises."""
        found, key = self._stat(path)
        if key is None:
            at = self.resolve(path)
            return Write(path, at, TimesSet(time.time(), (found.st_dev, found.st_ino)))
        return Write(path, key, TimesSet(time.time(), None))

    def set_times(self, write: Write) -> None:
        """Record the time set ``write`` (``time_set``) where it landed when it was read, as the
        run's ``os.utime`` of a descriptor it opened then lands, whatever the run's writes did to
        the path since."""
        self._write(write)

    def apply(self, effects: Effects) -> None:
        """Record ``effects`` in the order the run made their removals, restores and time sets,
        each where it landed at its turn (``Write``)."""
        self.add_bits(effects.writable)
        for write in effects.writes:
            self._write(write)

    def _write(self, write: Write) -> None:
        """Record ``write`` where it landed, and in each open recording."""
        entry = write.entry
        if isinstance(entry, TimesSet):
            if entry.inode is None:
                self._times.entries[write.at.parts] = entry.mtime
            else:
                self._times.inodes[entry.inode] = entry.mtime
        elif entry is None:
            if self._restores:
                self._forget_restores(write)
            if self._times.entries:
                self._forget_times(write.at)
            self._at[write.path.parts] = write
            self._at[write.at.parts] = write
            self._entries[write.at.parts] = write
        else:
            if self._times.inodes:
                entry = self._copied_after(entry)
                write = write._replace(entry=entry)
            if self._entries:
                self._forget_removals(write.path, write.at)
            if self._restores:
                self._restores.forget(write.path, write.at)
            if self._times.entries:
                self._forget_times(write.at)
            self._restores.add(write.path, write.at, entry)
        for recording in self._recordings:
            for effects in recording:
                effects.writes.append(write)
        self._changes[0] += 1

    def _forget_restores(self, removal: Write) -> None:
        """Drop each restore the removal ``removal`` deletes (``Restores.forget``). The directory
        holding the removed entry, where a restore made it on its way, stays, as the run's removal
        leaves it: where no other restore makes it any more, an empty one is kept there."""
        holder = removal.at.parent
        made = self._restores.mode(holder, self._entries, follow=False)
        self._restores.forget(removal.path, removal.at)
        if made is None or made.found is not None or not made.mode:
            return
        kept = self._restores.mode(holder, self._entries, follow=False)
        if kept is None or not kept.mode:
            self._restores.add(holder, holder, restore_record.MADE_DIRECTORY)

    def _copied_after(self, entry: restore_record.Restored) -> restore_record.Restored:
        """``entry`` with each copy it makes of an object the run set a time on before keeping
        that time, as ``shutil.copy2`` copies it."""
        if not entry.checkouts:
            return entry
        copies = dict(entry.checkouts)
        for relpath, checkout in copies.items():
            if checkout.mode is not config.CheckoutMode.COPY:
                continue
            try:
                found = os.stat(checkout.target)
            except OSError:
                continue
            mtime = self._times.inodes.get((found.st_dev, found.st_ino))
            if mtime is not None:
                copies[relpath] = checkout._replace(mtime=mtime)
        return entry if copies == entry.checkouts else entry._replace(checkouts=copies)

    @contextlib.contextmanager
    def recording(self, effects: Effects) -> Iterator[None]:
        """Also record in ``effects``, a stage's, each path removed or restored, each time set and
        each write bit newly set inside the block, whatever it raises, as the run keeps what its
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

    def _deletes_entry(self, path: pathlib.Path) -> bool:
        """Whether the record removes the entry at ``path``: it is, or lies inside, a removed path
        by its path; or the resolution of its directory through the record (``_walk``) meets a
        removed entry, a link on the way included, which the disk's own resolution of that
        directory still passes; or that resolution ends with nothing stopping it and the entry
        where it leads is, or lies inside, a removed path. The entry, not what a symlink there
        names, as ``lstat`` reads it. Where the disk stops that resolution first (a missing
        component, a file or a loop on the way, a directory this user cannot search before
        ``..``), the disk's own read answers."""
        if not self._entries:
            return False
        if path_forms.enclosing(self._at, path) is not None:
            return True
        directory = self._walk(path.parent, whole=False)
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

    def lstat(self, path: str | os.PathLike[str]) -> os.stat_result:
        text = os.fspath(path)
        if not isinstance(path, pathlib.Path):
            if not text or text.endswith(("/", "/.")):
                # The kernel resolves a name written as a directory to its end, a final symlink
                # included, so its lstat is the stat of that spelling
                return self.stat(text)
            path = pathlib.Path(text)
        with _AsGiven(text):
            return self._timed(*self._lstat(path))

    def readlink(self, path: pathlib.Path) -> str:
        if not self._entries and not self._restores:
            return os.readlink(path)
        with _AsGiven(path):
            found, _ = self._lstat(path)
            if not stat.S_ISLNK(found.st_mode):
                raise state_dir_mod.os_error(errno.EINVAL, path)
            parent = self._walk(path.parent, whole=False)
            return self._restores.link_target(parent.path / path.name)

    def _lstat(self, path: pathlib.Path) -> tuple[os.stat_result, pathlib.Path | None]:
        """``lstat`` of ``path`` and the key of a time set on the entry only the record holds
        there, None for an entry on the disk (``_timed``)."""
        if self._entries or self._restores:
            found = self._recorded_lstat(path)
            if found is not None:
                return found
        return view_permissions.with_kept_bit(os.lstat(path), path, self.bit_kept), None

    def stat(self, path: str | os.PathLike[str]) -> os.stat_result:
        if isinstance(path, pathlib.Path):
            return self._timed(*self._stat(path))
        text = os.fspath(path)
        problem = _spelling_problem(self, text)
        if problem is not None:
            raise problem
        with _AsGiven(text):
            return self._timed(*self._stat(pathlib.Path(text)))

    def _stat(self, path: pathlib.Path) -> tuple[os.stat_result, pathlib.Path | None]:
        """``stat`` of ``path`` and the key of a time set on the entry only the record holds
        there, None for an entry on the disk (``_timed``)."""
        if not self._entries and not self._restores:
            return view_permissions.with_kept_bit(os.stat(path), path, self.bit_kept), None
        resolved = self._walk(path, whole=False)
        if not resolved.touched:
            return view_permissions.with_kept_bit(os.stat(path), path, self.bit_kept), None
        if not resolved.reached:
            raise resolved.made or state_dir_mod.os_error(errno.ENOENT, path)
        projected = self._restores.mode(resolved.path, self._entries)
        if projected is not None:
            return projected.status(path, resolved.path)
        return (
            view_permissions.with_kept_bit(os.stat(resolved.path), resolved.path, self.bit_kept),
            None,
        )

    def _timed(self, found: os.stat_result, key: pathlib.Path | None) -> os.stat_result:
        """``found`` with the time the run set on its entry: on its inode for an entry on the
        disk (``key`` None), else on the entry the record keys at ``key``."""
        times = self._times
        if not times.inodes and not times.entries:
            return found
        if key is None:
            mtime = times.inodes.get((found.st_dev, found.st_ino))
        else:
            mtime = times.entries[key.parts] if key.parts in times.entries else None
        if mtime is None:
            return found
        return restore_record.with_times(found, mtime=mtime, atime=mtime, ctime=mtime)

    def access(self, path: pathlib.Path, mode: int) -> bool:
        if not self._entries and not self._restores:
            return view_permissions.access_with_kept_bit(path, mode, self.bit_kept)
        resolved = self._walk(path, whole=True)
        if not resolved.touched:
            return view_permissions.access_with_kept_bit(path, mode, self.bit_kept)
        if not resolved.reached:
            return False
        projected = self._restores.mode(resolved.path, self._entries)
        if projected is not None:
            if projected.mode == 0 or self.removed(path):
                return False
            linked = projected.linked()
            if linked is not None and projected.held is not None:
                return state_dir_mod.effective_access(linked, mode)
            # Every other entry a restore makes is this user's with the projected bits, and so is
            # a hard link of an object the cache lacks until the run's download publishes it
            return not (
                (mode & os.R_OK and not projected.mode & stat.S_IRUSR)
                or (mode & os.W_OK and not projected.mode & stat.S_IWUSR)
                or (mode & os.X_OK and not projected.mode & stat.S_IXUSR)
            )
        return not self.removed(path) and view_permissions.access_with_kept_bit(
            resolved.path, mode, self.bit_kept
        )

    def writable(self, directory: pathlib.Path) -> bool:
        if not self._entries and not self._restores:
            return state_dir_mod.writable(directory, self.bit_kept)
        resolved = self._walk(directory, whole=True)
        if not resolved.touched:
            return state_dir_mod.writable(directory, self.bit_kept)
        if not resolved.reached:
            return False
        projected = self._restores.mode(resolved.path, self._entries)
        if projected is not None:
            return stat.S_ISDIR(projected.mode) and self.access(directory, os.W_OK | os.X_OK)
        return not self.removed(directory) and state_dir_mod.writable(resolved.path, self.bit_kept)

    def _walk(self, path: pathlib.Path, *, whole: bool) -> resolution.Resolution:
        """``path`` resolved through the record (``resolution.resolution``): through its
        restores where it holds any (``resolution.restored_resolution``)."""
        if self._restores:
            return resolution.restored_resolution(path, self._entries, self._restores, whole=whole)
        return resolution.resolution(path, self._entries, whole=whole)

    def _recorded_lstat(
        self, path: pathlib.Path
    ) -> tuple[os.stat_result, pathlib.Path | None] | None:
        """``lstat`` of ``path`` as the record leaves it, raising as it does, with the key of a
        time set on it (``_lstat``), where the resolution of its directory or its entry meets
        anything the record holds; None where it meets nothing, for the disk's own ``lstat`` of
        ``path``."""
        if path.name == "..":
            # It names the directory the lookup reaches, never a symlink, so it reads as stat
            return self._stat(path)
        parent = self._walk(path.parent, whole=False)
        at = parent.path / path.name
        projected = self._restores.mode(at, self._entries, follow=False) if parent.reached else None
        if not parent.touched and projected is None:
            if self._deletes_entry(path):
                raise state_dir_mod.os_error(errno.ENOENT, path)
            return None
        if not parent.reached:
            raise parent.made or state_dir_mod.os_error(errno.ENOENT, path)
        if projected is not None:
            return projected.status(path, at)
        # The record resolved the directory, so a removal by the path's own name a later restore
        # on the way made again no longer answers: only one where the entry stands does
        if path_forms.enclosing(self._at, at) is not None:
            raise state_dir_mod.os_error(errno.ENOENT, path)
        return view_permissions.with_kept_bit(os.lstat(at), at, self.bit_kept), None

    def untouched(self, path: pathlib.Path) -> bool:
        """Whether an open of ``path``, each symlink on the way followed, meets nothing the
        record holds: no removed entry, and no entry, directory or symlink a restore writes, so
        the disk's own open of ``path`` is the one the run makes."""
        if not self._entries and not self._restores:
            return True
        return not self._walk(path, whole=True).touched

    def landing(self, path: pathlib.Path) -> pathlib.Path | None:
        """Where on the disk the inode an open of ``path``, each symlink followed, reaches stands
        once the run's earlier writes ran: the entry the resolution ends at where it stands on the
        disk, or the cache object a hard link a restore of the run makes there is; None where it
        ends at an entry only the record holds (a copy or a directory a restore makes, an object
        a download publishes) or at nothing."""
        if not self._entries and not self._restores:
            return disk.DISK.resolve(path)
        resolved = self._walk(path, whole=False)
        if not resolved.reached:
            return None
        if not resolved.touched:
            return disk.DISK.resolve(path)
        projected = self._restores.mode(resolved.path, self._entries)
        if projected is None:
            return resolved.path
        return projected.linked() if projected.held is not None else None

    def read_only(self, path: pathlib.Path) -> bool:
        if not self._entries and not self._restores:
            return disk.DISK.read_only(path)
        while True:
            resolved = self._walk(path, whole=False)
            if not resolved.touched:
                if path_forms.enclosing(self._at, path) is None:
                    found = view_permissions.mount_read_only(path)
                    if found is not None:
                        return found
            elif resolved.reached and not resolved.removed:
                if self._restores.mode(resolved.path, self._entries) is None:
                    found = view_permissions.mount_read_only(resolved.path)
                    if found is not None:
                        return found
                else:
                    # A restore stages each entry it writes in the directory that holds it, a
                    # hard link included, so the entry is on that directory's mount
                    path = resolved.path.parent
                    continue
            elif (
                not resolved.removed
                and resolved.made is not None
                and resolved.made.errno != errno.ENOENT
            ):
                raise resolved.made
            if path.parent == path:
                raise state_dir_mod.os_error(errno.ENOENT, path)
            path = path.parent

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        if not self._entries and not self._restores:
            return disk.DISK.resolve(path)
        resolved = self._walk(path, whole=True)
        return resolved.path if resolved.touched else disk.DISK.resolve(path)

    def realpath(self, path: str) -> str:
        if not self._entries and not self._restores:
            return disk.DISK.realpath(path)
        return str(self.resolve(pathlib.Path(path)))

    def _form(self, path: pathlib.Path) -> pathlib.Path:
        """``path`` resolved through the record, for a lookup in it (``restored``,
        ``writes_inside``): ``disk.DISK``'s counterparts of those read nothing, so where the
        resolution meets no record this makes no call of the run's, as ``resolve`` does."""
        return self._walk(path, whole=True).path

    def resolve_problem(self, path: pathlib.Path) -> OSError | None:
        if not self._entries and not self._restores:
            return disk.DISK.resolve_problem(path)
        resolved = self._walk(path, whole=False)
        return resolved.made if resolved.touched else disk.DISK.resolve_problem(path)

    def restored(self, path: str | os.PathLike[str]) -> restore_record.RestoredAt | None:
        if not self._restores:
            return None
        if isinstance(path, pathlib.Path):
            return self._restored_at(self._form(path))
        text = os.fspath(path)
        if _spelling_problem(self, text) is not None:
            return None
        return self._restored_at(self._form(pathlib.Path(text)))

    def _restored_at(self, form: pathlib.Path) -> restore_record.RestoredAt | None:
        """``restored`` of the path the record resolves to ``form``: the restore keyed there or
        nearest above it, where no later removal lies between and, where a later restore lies
        below ``form``, that restore's listing holds ``form``; else a directory a later restore
        below makes on its way, which holds nothing but what the writes inside it leave
        (``writes_inside``), which each reader of its listing applies."""
        found = self._restores.at(form)
        if found is not None and not any(
            form.parts[:end] in self._at for end in range(found.depth + 1, len(form.parts) + 1)
        ):
            at = restore_record.RestoredAt(found.entry, found.relpath)
            if not found.relpath or not self._restores.below(form) or at.holds():
                return at
        projected = self._restores.mode(form, self._entries)
        if projected is None or projected.found is not None:
            return None
        return restore_record.RestoredAt(restore_record.MADE_DIRECTORY, "")

    def writes_inside(self, directory: pathlib.Path) -> restore_record.Written:
        if not self._entries and not self._restores:
            return ()
        return self._writes_inside(self._form(directory))

    def _writes_inside(self, form: pathlib.Path) -> restore_record.Written:
        """``writes_inside`` of the directory the record resolves to ``form``: each removal and
        each restore the record keys strictly below it, the shallower first. A write replaces
        every earlier one at or below its path (``_forget_removals``, ``_forget_restores``), so
        each that stays below another came after it, and two where neither lies below the other
        touch apart, in either order."""
        root = form.parts
        depth = len(root)
        found = list[tuple[str, restore_record.Restored | None]]()
        if self._entries.has_subtrie(root):
            found.extend(
                ("/".join(key[depth:]), None)
                for key in self._entries.keys(prefix=root)
                if len(key) > depth
            )
        if self._restores:
            found.extend(self._restores.inside(form))
        found.sort(key=lambda write: write[0].count("/"))
        return tuple(found)

    def listdir(self, directory: pathlib.Path) -> list[str]:
        return [name for name, _ in self.entries(directory)]

    def entries(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        return self._listed(directory, dir_entries.scandir_entries)

    def entries_strict(self, directory: pathlib.Path) -> list[tuple[str, int]]:
        return self._listed(directory, dir_entries.scandir_entries_strict)

    def _listed(
        self, directory: pathlib.Path, scan: Callable[[pathlib.Path], list[tuple[str, int]]]
    ) -> list[tuple[str, int]]:
        """The entries of ``directory`` once the writes ran, sorted by name, with the disk's
        sorted listing ``scan``, lenient or strict about an entry's type."""
        if not self._entries and not self._restores:
            return scan(directory)
        walked = self._walk(directory, whole=True)
        form = walked.path
        restored = self._restored_at(form) if self._restores else None
        if restored is not None:
            if not restored.holds():
                raise state_dir_mod.os_error(restored.missing_errno(), directory)
            members = restored.directory()
            if members is None:
                raise state_dir_mod.os_error(errno.ENOTDIR, directory)
            kinds = dir_entries.listed_kinds(members, restored)
        else:
            if self.removed(directory):
                raise state_dir_mod.os_error(errno.ENOENT, directory)
            scanned = form if walked.touched else directory
            try:
                kinds = dict(scan(scanned))
            except OSError as error:
                error.filename = _named_as_listed(error.filename, scanned, directory)
                raise
        for relpath, entry in self._writes_inside(form):
            name, below, _ = relpath.partition("/")
            if entry is not None:
                kinds[name] = stat.S_IFDIR if below else dir_entries.restored_kind(entry)
            elif not below:
                kinds.pop(name, None)
        return sorted(kinds.items())

    def open_regular(self, path: str | os.PathLike[str]) -> int:
        if not self._entries and not self._restores:
            return regular_file.open_regular_file(path)
        text = os.fspath(path)
        form = path if isinstance(path, pathlib.Path) else pathlib.Path(text)
        if text and self.untouched(form):
            return regular_file.open_regular_file(path)
        problem = _spelling_problem(self, text)
        if problem is not None:
            raise problem
        with _AsGiven(text):
            resolved = self._walk(form, whole=False)
            if not resolved.reached:
                raise resolved.made or state_dir_mod.os_error(errno.ENOENT, path)
            restored = self._restored_at(resolved.path) if self._restores else None
            if restored is not None:
                record = restored.opened_file(path)
                held = None if record is None else restored.cache_object()
                if held is None:
                    raise state_dir_mod.os_error(errno.ENOENT, path)
                return regular_file.open_regular_file(held)
            if self.removed(form):
                raise state_dir_mod.os_error(errno.ENOENT, path)
            return regular_file.open_regular_file(resolved.path)

    def walk(
        self, directory: pathlib.Path, on_error: Callable[[OSError], None] | None = None
    ) -> Iterator[tuple[str, int]]:
        return dir_entries.walk_entries(self, directory, on_error)

    def removed_entries(self) -> tuple[pathlib.Path, ...]:
        """Each entry the record removes, by where it stands (``Write.at``), in path order, as it
        stands now: a later write at or above an earlier one's path has replaced it. All below it
        is gone too, but for the restores below it (``restore_records``). A snapshot, which no
        later write changes."""
        return tuple(sorted({write.at for write in self._entries.values()}, key=lambda p: p.parts))

    def restore_records(self) -> tuple[tuple[pathlib.Path, restore_record.RestoredAt, bool], ...]:
        """Each final restore key, including symlink-target projections."""
        return self._restores.records()

    def import_entry(self, path: pathlib.Path) -> tuple[int | None, bool, bool]:
        """The no-follow component fact used by the shared import resolver."""
        return resolution.resolution_entry(path, self._entries, self._restores)

    def import_searchable(self, path: pathlib.Path) -> tuple[bool, bool]:
        """Search permission before `.` or `..` in the shared import resolver."""
        return resolution.resolution_searchable(path, self._entries, self._restores)

    def import_link(self, path: pathlib.Path) -> str:
        """The link target used by the shared import resolver."""
        return self._restores.link_target(path)

    def standing(self, path: pathlib.Path) -> bool:
        if self.removed(path):
            return False
        if not self._entries and not self._restores:
            return os.path.lexists(path)
        parent = self._walk(path.parent, whole=False)
        at = parent.path / path.name
        found = self._restores.at(at) if parent.reached else None
        if found is not None and not found.alias:
            return False
        if not parent.touched:
            return os.path.lexists(path)
        return parent.reached and os.path.lexists(at)

    def within(self, directory: pathlib.Path) -> state_dir_mod.View:
        if self._bits and self._bit_at_or_below(directory):
            return self
        if not self._entries and not self._restores:
            return disk.DISK
        resolved = self._walk(directory, whole=True)
        if resolved.touched:
            return self
        for form in (directory, resolved.path):
            if self._at.has_subtrie(form.parts) or self._restores.below(form):
                return self
        return disk.DISK

    def _bit_at_or_below(self, directory: pathlib.Path) -> bool:
        """Whether the record keeps a write bit (``keep_write_bit``) of the directory that
        ``directory`` reaches or of one below it, which a read through ``disk.DISK`` would miss."""
        reached = view_permissions.reached(directory)
        return any(bit.is_relative_to(reached) for bit in self._bits)

    def _forget_removals(self, path: pathlib.Path, at: pathlib.Path) -> None:
        """Drop what a later restore of ``path``, whose entry stands at ``at``, writes again: each
        removal whose entry stood at or below ``at``, under each of its keys, and the name
        (``Write.path``) of each other removal at or below ``path`` or ``at``, which now leads
        into the restored entry. Such a removal was made through a user's symlink that the
        restore replaced: where the link led stays removed."""
        found = dict[pathlib.Path, Write]()
        for form in (path, at):
            for trie in (self._at, self._entries):
                if form.parts in trie or trie.has_subtrie(form.parts):
                    found.update((write.at, write) for write in trie.values(form.parts))
        for removed in found.values():
            named, stood = removed.path.parts, removed.at.parts
            if stood[: len(at.parts)] == at.parts:
                keys = ((self._at, named), (self._at, stood), (self._entries, stood))
            elif named[: len(path.parts)] == path.parts or named[: len(at.parts)] == at.parts:
                keys = ((self._at, named),)
            else:
                continue
            for trie, key in keys:
                if key in trie and trie[key] == removed:
                    del trie[key]

    def _forget_times(self, *forms: pathlib.Path) -> None:
        """Drop the time set on each entry only the record holds at or below a path of
        ``forms``: a later removal deleted it, or a later restore replaced it."""
        entries = self._times.entries
        for form in forms:
            if form.parts in entries or entries.has_subtrie(form.parts):
                for key in list(entries.keys(prefix=form.parts)):
                    del entries[key]

    def _add_bit(self, bit: pathlib.Path) -> None:
        """Record the write bit of the directory named ``bit``, and in each recording where it is
        new."""
        if bit in self._bits:
            return
        self._bits.add(bit)
        for effects in self._recording:
            effects.writable.add(bit)
        self._changes[0] += 1


def _named_as_listed(filename: object, scanned: pathlib.Path, directory: pathlib.Path) -> object:
    """``filename``, the name a listing's error of ``scanned`` gives, as the disk's own listing of
    ``directory``, which the record resolves to ``scanned``, names it: ``directory`` for the
    listing's own error, ``directory``/<name> for an error reading the type of the entry <name>,
    and any other name as it is."""
    if not isinstance(filename, str):
        return filename
    listed = os.fspath(scanned)
    if filename == listed:
        return os.fspath(directory)
    parent, name = os.path.split(filename)
    return os.path.join(os.fspath(directory), name) if parent == listed else filename


def _spelling_problem(view: state_dir_mod.View, text: str) -> OSError | None:
    """The error an open or a ``stat`` of ``text`` meets from its spelling alone, which
    ``pathlib.Path(text)`` hides, as reads through ``view`` tell: ``ENOENT`` for the empty name,
    which ``Path`` reads as ``.``; for a name ending in ``/`` or ``/.``, which ``Path`` drops, the
    error the ``stat`` of its entry meets, else ``ENOTDIR`` where that entry is no directory. Each
    names ``text``."""
    if not text:
        return state_dir_mod.os_error(errno.ENOENT, text)
    if not text.endswith(("/", "/.")):
        return None
    try:
        with _AsGiven(text):
            found = view.stat(pathlib.Path(text))
    except OSError as error:
        return error
    return None if stat.S_ISDIR(found.st_mode) else state_dir_mod.os_error(errno.ENOTDIR, text)


def read_bytes(
    view: state_dir_mod.View, path: str | os.PathLike[str], published: cache.Published | None
) -> bytes:
    """The bytes a read of the file ``path`` gets once the run's earlier writes ran, as reads
    through ``view`` tell: of a file a restore of those writes leaves there (``View.restored``),
    its object's as the run's downloads leave the cache (``published``,
    ``cache.Published.file_bytes``; None reads the cache's own object it checks out,
    ``RestoredAt.cache_object``); none where those writes remove what the read reaches; else the
    disk's own, of ``path`` as spelled. Raises the ``OSError`` the read meets:
    ``IsADirectoryError`` where a restore leaves a directory, ``FileNotFoundError`` where nothing
    stands; for a string the kernel's spelling errors too (``_spelling_problem``), where a
    restore leaves the entry its ``pathlib.Path`` form reaches."""
    text = os.fspath(path)
    if not text:
        raise state_dir_mod.os_error(errno.ENOENT, text)
    form = path if isinstance(path, pathlib.Path) else pathlib.Path(text)
    restored = view.restored(path)
    if restored is None:
        if view.removed(form):
            raise state_dir_mod.os_error(errno.ENOENT, path)
        if form is not path and view.restored(form) is not None:
            problem = _spelling_problem(view, text)
            if problem is not None:
                raise problem
        if form is path:
            return form.read_bytes()
        # A string is read as spelled: its pathlib form drops a trailing "/", which the kernel
        # refuses on a file (ENOTDIR)
        with open(path, "rb", buffering=0) as opened:
            return opened.read()
    record = restored.opened_file(path)
    if record is not None and published is not None:
        return published.file_bytes(record["hash"])
    held = None if record is None else restored.cache_object()
    if held is None:
        raise state_dir_mod.os_error(errno.ENOENT, path)
    return held.read_bytes()
