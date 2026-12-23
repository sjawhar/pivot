"""The record of the entries a prediction's run restores, which its view of the workspace keeps
(``workspace.Foreseen``): each entry as its restore writes it (``Restored``, with how it checks
out each file, ``Checkout``), what the writes inside a directory leave in its listing
(``written_listing``), and the record itself (``Restores``), whose lookups at a path (what stands
there, where a link of a restore leads) the view's resolution of a path takes at each component."""

from __future__ import annotations

import contextlib
import errno
import os
import pathlib
import stat
import time
import types as _stdlib_types
from typing import TYPE_CHECKING, NamedTuple, final

from pivot import config, types
from pivot import state_dir as state_dir_mod
from pivot.storage import disk, path_forms

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    import pygtrie

    from pivot.storage import listing


class Checkout(NamedTuple):
    """How a restore checks one file of its entry, or a directory whole, out of the cache
    (``Restored.checkouts``)."""

    mode: config.CheckoutMode
    """SYMLINK: a symlink naming ``target``; HARDLINK: a name of ``target``'s own inode; COPY: a
    file of its own holding ``target``'s bytes."""
    target: pathlib.Path
    """The cache object it checks out, or the cache's whole tree of a directory it links: for a
    symlink, the real path the link holds."""
    mtime: float | None = None
    """For a copy, the modification time it keeps, its object's when it is made, where the
    cache holds the object; None where a download publishes it then."""


_NO_CHECKOUTS: Mapping[str, Checkout] = _stdlib_types.MappingProxyType({})


class Restored(NamedTuple):
    """An entry a restore of the run writes (``workspace.Foreseen.restore``), as the run's reads
    after it find it until a removal of the run deletes it."""

    record: types.HashInfo | None
    """Its hash and executable bit: a file's, or a directory's, which hashes its listing; None
    for a directory a restore inside it creates, whose hash its listing gives."""
    members: listing.DirListing | None
    """A directory's listing, the files and empty directories the restore writes in it; None
    for a file."""
    size: int = 0
    """A single file's byte size (for hashing a directory holding it); 0 for a directory."""
    checkouts: Mapping[str, Checkout] = _NO_CHECKOUTS
    """How the restore checks out each file, by its relpath in the entry (the empty relpath for
    the entry itself, and for a directory linked as the cache's whole tree); a file it names
    nothing for reads as a link to its object would."""
    unchanged: bool = False
    """Whether the entry at its path already is its checkout (``cache._already_checked_out``),
    which the restore leaves as it stands, writing nothing there: a view records no write for it
    (``workspace.Foreseen.restore``), so reads find the entry that stands."""

    def checkout(self, relpath: str) -> Checkout | None:
        """How the restore checks out the entry at ``relpath`` (``checkouts``), or None."""
        return self.checkouts.get(relpath)

    def links(self) -> Iterator[tuple[str, pathlib.Path]]:
        """Each symlink the restore writes, by its relpath, with the real path it names."""
        for relpath, checkout in self.checkouts.items():
            if checkout.mode is config.CheckoutMode.SYMLINK:
                yield relpath, checkout.target


MADE_DIRECTORY = Restored(None, {"files": [], "empty_dirs": []})
"""An empty directory created on the way to a restored entry."""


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
        member = self._member()
        return (
            None if member is None else types.FileHash(hash=member["hash"], isexec=member["isexec"])
        )

    def size(self) -> int:
        """The byte size of the file the restore leaves at the path; 0 for any other entry."""
        if not self.relpath:
            return self.entry.size
        member = self._member()
        return 0 if member is None else member["size"]

    def _member(self) -> types.DirManifestEntry | None:
        """The entry of the restored directory's listing at ``relpath``, or None."""
        members = self.entry.members
        if members is None:
            return None
        return next((m for m in members["files"] if m["relpath"] == self.relpath), None)

    def opened_file(self, path: str | os.PathLike[str]) -> types.FileHash | None:
        """The record an open of the file ``path`` reads, where the restore leaves this entry
        there: the record of the file it leaves (``file``); ``IsADirectoryError`` where it leaves
        a directory, as the open raises, naming ``path`` as spelled; None where it leaves
        nothing."""
        record = self.file()
        if record is not None:
            return record
        if self.holds():
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), os.fspath(path))
        return None

    def cache_object(self) -> pathlib.Path | None:
        """The cache object, as the cache holds it now, that the file the restore leaves at the
        path is checked out of: its checkout's (``Checkout.target``), or the member at the path
        of the cache's whole tree a directory restore links; None where the restore records no
        checkout of it."""
        checkout = self.entry.checkout(self.relpath)
        if checkout is not None:
            return checkout.target
        linked = self.entry.checkout("")
        if self.relpath and linked is not None and linked.mode is config.CheckoutMode.SYMLINK:
            return linked.target / self.relpath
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

    def missing_errno(self) -> int:
        """The error a lookup of the path meets where the restore leaves nothing there
        (``holds`` False): ``ENOTDIR`` where a file it leaves lies on the way, as the kernel's
        lookup meets that file first; else ``ENOENT``."""
        members = self.entry.members
        if members is None:
            return errno.ENOTDIR
        files = {member["relpath"] for member in members["files"]}
        parts = self.relpath.split("/")
        on_the_way = ("/".join(parts[:end]) for end in range(1, len(parts)))
        return errno.ENOTDIR if any(prefix in files for prefix in on_the_way) else errno.ENOENT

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


type Written = tuple[tuple[str, Restored | None], ...]
"""The writes of the run that land strictly inside a directory and that no later write replaced
(``View.writes_inside``), each by its relpath there, the shallower first, which keeps each one
below another after it, as the run made it: the entry a restore writes there, or None where a
removal deletes what stands there."""


def written_listing(base: listing.DirListing, writes: Written) -> listing.DirListing:
    """The listing ``base`` gives a directory once each of ``writes`` ran, in their order, each
    replacing whatever stood at or below its path: a removal leaves nothing there, a restored
    file its record and size, a restored directory its files and empty directories, and a
    directory linked as the cache's whole tree nothing, which a directory hash leaves out as a
    symlink. The directory holding a write's path stays where it stood before, and a restore
    makes it: one the write leaves holding nothing is an empty one."""
    files = {entry["relpath"]: entry for entry in base["files"]}
    empty = set(base["empty_dirs"])
    for relpath, restored in writes:
        parent = relpath.rpartition("/")[0]
        kept = restored is not None or (parent != "" and _holds(files, empty, parent))
        inside = f"{relpath}/"
        files = {
            name: entry
            for name, entry in files.items()
            if name != relpath and not name.startswith(inside)
        }
        empty = {name for name in empty if name != relpath and not name.startswith(inside)}
        if restored is not None:
            _add_restored(files, empty, relpath, restored)
        if parent and kept and not _holds(files, empty, parent):
            empty.add(parent)
    return {
        "files": sorted(files.values(), key=lambda entry: os.fsencode(entry["relpath"])),
        "empty_dirs": sorted(empty, key=os.fsencode),
    }


def _holds(files: Mapping[str, object], empty: set[str], directory: str) -> bool:
    """Whether the listing of ``files`` and ``empty`` directories holds ``directory``."""
    inside = f"{directory}/"
    return any(name.startswith(inside) for name in files) or any(
        name == directory or name.startswith(inside) for name in empty
    )


def _add_restored(
    files: dict[str, types.DirManifestEntry], empty: set[str], relpath: str, restored: Restored
) -> None:
    """Add to ``files`` and ``empty`` what the restore ``restored`` writes at ``relpath``."""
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
        return
    linked = restored.checkout("")
    if linked is not None and linked.mode is config.CheckoutMode.SYMLINK:
        return
    inside = f"{relpath}/"
    for member in members["files"]:
        name = f"{inside}{member['relpath']}"
        files[name] = types.DirManifestEntry(
            relpath=name, hash=member["hash"], size=member["size"], isexec=member["isexec"]
        )
    empty.update(f"{inside}{name}" for name in members["empty_dirs"])
    if not members["files"] and not members["empty_dirs"]:
        empty.add(relpath)


class _Restore(NamedTuple):
    """A restore the record keeps (``Restores``), under both forms of its path."""

    path: pathlib.Path
    """The path as the restore names it."""
    at: pathlib.Path
    """Where its entry stands: its directory resolved through the view, then its name."""
    entry: Restored
    inside: str = ""
    """For a key at a symlink's target, the relpath in ``entry`` of the link that names it."""
    alias: bool = False
    """Whether the key is where a symlink of the restore leads, not where its entry stands."""


def _parts(relpath: str) -> tuple[str, ...]:
    """The parts of a ``/``-separated relpath; none for an empty one."""
    return tuple(relpath.split("/")) if relpath else ()


class Found(NamedTuple):
    """The restore the record keys at a path or nearest above it (``Restores.at``)."""

    entry: Restored
    alias: bool
    """Whether the key is where a symlink of the restore leads, not where its entry stands."""
    depth: int
    """The count of parts of its key."""
    relpath: str
    """The path's relpath inside ``entry``, through the link that names the key for an alias."""

    def checkout(self) -> Checkout | None:
        """How the restore checks out the entry at the path (``Restored.checkout``); None for
        an alias, whose key is the cache's own entry that a link of the restore names."""
        return None if self.alias else self.entry.checkout(self.relpath)

    def linked(self) -> pathlib.Path | None:
        """The cache object a hard link the restore leaves at the path is, where the restore
        links it there: that entry is the object's own inode."""
        checkout = self.checkout()
        if checkout is None or checkout.mode is not config.CheckoutMode.HARDLINK:
            return None
        return checkout.target


class Projected(NamedTuple):
    """What the record's restores leave at a path (``Restores.mode``)."""

    mode: int
    """Its type and owner mode; zero for a member a restored directory does not hold, or one
    below a later removal that no restore after that removal makes again."""
    found: Found | None
    """The restore keyed at the path or nearest above it; None for a directory a restore makes
    on the way to its entry."""
    held: os.stat_result | None = None
    """For a hard link of an object the cache holds, that object's status, which is the
    entry's."""
    missing: int = errno.ENOENT
    """For a zero ``mode``, the error a lookup of the path meets (``RestoredAt.missing_errno``)."""

    def linked(self) -> pathlib.Path | None:
        """The cache object a hard link the restore leaves at the path is (``Found.linked``)."""
        return None if self.found is None else self.found.linked()

    def status(
        self, path: pathlib.Path, at: pathlib.Path
    ) -> tuple[os.stat_result, pathlib.Path | None]:
        """The status of the restored entry the record keys at ``at``, read as ``path``, with the
        key a time the run sets on it goes by (``workspace.Foreseen._timed``): a hard link of an
        object the cache holds is that object's inode, read on the disk (None); any other entry
        a restore makes as this user on its nearest existing ancestor's filesystem, with the size
        its record gives (a symlink's, the length of the path it holds), the time a copy keeps
        (``Checkout.mtime``) or else the time of this read, and its inode changed now, which no
        inode of the pre-restore entry can identify as an existing checkout (``at``, or the
        object path a hard link of an object a download publishes goes by)."""
        if self.mode == 0:
            raise state_dir_mod.os_error(self.missing, path)
        if self.held is not None:
            return self.held, None
        found = self.found
        checkout = None if found is None else found.checkout()
        now = time.time()
        mtime = now
        if stat.S_ISLNK(self.mode):
            assert checkout is not None, "a restore's symlink has its checkout"
            size = len(os.fsencode(checkout.target))
        elif stat.S_ISREG(self.mode) and found is not None:
            size = RestoredAt(found.entry, found.relpath).size()
            if checkout is not None and checkout.mtime is not None:
                mtime = checkout.mtime
        else:
            size = 0
        # Only the device number is wanted, so a directory the disk cannot stat (missing, a link
        # loop, unsearchable) gives way to the one above it, up to the path's root (`.` for a
        # relative path), whose error is the read's
        parent = path.parent
        while True:
            try:
                device = disk.DISK.stat(parent).st_dev
                break
            except OSError:
                if parent.parent == parent:
                    raise
                parent = parent.parent
        found_stat = os.stat_result(
            (self.mode, 0, device, 1, os.geteuid(), os.getegid(), size, 0, 0, 0)
        )
        return with_times(found_stat, atime=now, mtime=mtime, ctime=now), self.linked() or at


@final
class Restores:
    """The restores of the run a prediction's view records (``workspace.Foreseen``), each until
    a later removal deletes, or a later restore replaces, what it wrote: keyed by the parts of
    both forms of its path (as the restore names it, and where its entry stands), and at the real
    path each of its symlinks names, by the last restore that links there."""

    __slots__ = ("_symlinked", "_trie")

    def __init__(
        self,
        trie: pygtrie.Trie[_Restore],
        symlinked: dict[pathlib.Path, list[_Restore]],
    ) -> None:
        self._trie: pygtrie.Trie[_Restore] = trie
        self._symlinked: dict[pathlib.Path, list[_Restore]] = symlinked
        """For each real path a restore's symlink names, the key of each restore that links
        there, in the run's order."""

    @classmethod
    def empty(cls) -> Restores:
        """The record before the run restores anything."""
        return cls(
            path_forms.parts_trie(list[tuple[pathlib.Path, _Restore]]()),
            dict[pathlib.Path, list[_Restore]](),
        )

    def copy(self) -> Restores:
        """A record of its own that starts from this one."""
        return Restores(
            self._trie.copy(),
            {target: list(aliases) for target, aliases in self._symlinked.items()},
        )

    def __bool__(self) -> bool:
        return bool(self._trie)

    def add(self, path: pathlib.Path, at: pathlib.Path, entry: Restored) -> None:
        """Record that a restore writes ``entry`` at ``path``, whose entry stands at ``at``."""
        stored = _Restore(path, at, entry)
        self._trie[at.parts] = stored
        for relpath, target in entry.links():
            alias = stored._replace(inside=relpath, alias=True)
            self._trie[target.parts] = alias
            self._symlinked.setdefault(target, []).append(alias)

    def forget(self, *forms: pathlib.Path) -> None:
        """Drop each restore at or below a path of ``forms``: a later removal deleted, or a
        later restore replaced, what it wrote. A cache object outside ``forms`` that a dropped
        restore's symlink names stays keyed to the last restore that still links to it, if one
        does."""
        trie = self._trie
        gone = dict[pathlib.Path, _Restore]()
        for form in forms:
            if form.parts in trie or trie.has_subtrie(form.parts):
                gone.update((found.path, found) for found in trie.values(form.parts))
        for found in gone.values():
            for key in (found.path.parts, found.at.parts):
                if key in trie and not trie[key].alias:
                    del trie[key]
        covered = path_forms.parts_trie((form, form) for form in forms)
        symlinked = self._symlinked
        for found in gone.values():
            for _, target in found.entry.links():
                aliases = symlinked.get(target)
                if aliases is None:
                    continue
                left = [alias for alias in aliases if alias.path != found.path]
                if left and path_forms.enclosing(covered, target) is None:
                    symlinked[target] = left
                    trie[target.parts] = left[-1]
                    continue
                del symlinked[target]
                if target.parts in trie and trie[target.parts].alias:
                    del trie[target.parts]

    def at(self, path: pathlib.Path) -> Found | None:
        """The restore keyed at ``path`` or nearest above it, or None."""
        step = self._trie.longest_prefix(path.parts)
        if step is None or not step.is_set:
            return None
        stored = self._trie[step.key]
        depth = len(step.key)
        relpath = "/".join((*_parts(stored.inside), *path.parts[depth:]))
        return Found(stored.entry, stored.alias, depth, relpath)

    def inside(self, directory: pathlib.Path) -> tuple[tuple[str, Restored], ...]:
        """Each restore whose entry stands below ``directory``, by its relpath there."""
        root = directory.parts
        if not self._trie.has_subtrie(root):
            return ()
        depth = len(root)
        return tuple(
            ("/".join(key[depth:]), self._trie[key].entry)
            for key in self._trie.keys(prefix=root)
            if len(key) > depth and not self._trie[key].alias
        )

    def records(self) -> tuple[tuple[pathlib.Path, RestoredAt, bool], ...]:
        """Each final key, its restored entry and whether it is a symlink target's projection."""
        return tuple(
            (
                pathlib.Path(*key),
                RestoredAt(self._trie[key].entry, self._trie[key].inside),
                self._trie[key].alias,
            )
            for key in sorted(self._trie.keys())
        )

    def mode[T](
        self, path: pathlib.Path, removed: pygtrie.Trie[T] | None, *, follow: bool = True
    ) -> Projected | None:
        """What a restore leaves at ``path`` (``Projected``), or None where no restore changes
        the disk entry; ``removed`` keys the paths the run removes. A directory restored as a
        symlink to the cache's whole tree reads as a symlink without ``follow`` (``lstat``) and
        as a directory with ``follow`` (``stat``). Directories on the way to a restored entry are
        made by that restore, even below a removed directory, also where that removal lies below
        another restore, and where the listing of a restore above lacks them: a restore below a
        removed path came after the removal, which would have deleted it otherwise, and one below
        another restore's path after that restore, which would have replaced it otherwise. What a
        restore's symlink names in the cache is the cache's own entry where it stands (None); a
        hard link is its object's inode, with its mode; a copy is its own, writable by its
        owner."""
        found = self.at(path)
        if found is not None:
            if removed is not None and any(
                path.parts[:end] in removed for end in range(found.depth + 1, len(path.parts) + 1)
            ):
                if self._trie.has_subtrie(path.parts):
                    return Projected(stat.S_IFDIR | 0o755, None)
                return Projected(0, found)
            if found.alias and self._stands(path):
                return None
            at = RestoredAt(found.entry, found.relpath)
            if not at.holds():
                if self._trie.has_subtrie(path.parts):
                    return Projected(stat.S_IFDIR | 0o755, None)
                return Projected(0, found, missing=at.missing_errno())
            checkout = found.checkout()
            if not follow and checkout is not None and checkout.mode is config.CheckoutMode.SYMLINK:
                return Projected(stat.S_IFLNK | 0o777, found)
            record = at.file()
            if record is None:
                return Projected(stat.S_IFDIR | 0o755, found)
            linked = found.linked()
            if linked is not None:
                with contextlib.suppress(FileNotFoundError):
                    held = disk.DISK.stat(linked)
                    return Projected(held.st_mode, found, held)
            copied = checkout is not None and checkout.mode is config.CheckoutMode.COPY
            owner = (0o200 if copied else 0) | (0o555 if record["isexec"] else 0o444)
            return Projected(stat.S_IFREG | owner, found)
        if self._trie.has_subtrie(path.parts) and (
            (removed is not None and path_forms.enclosing(removed, path) is not None)
            or not disk.DISK.lexists(path)
        ):
            return Projected(stat.S_IFDIR | 0o755, None)
        return None

    def below(self, path: pathlib.Path) -> bool:
        """Whether the record keys a restore, or where a symlink of one leads, strictly below
        ``path``."""
        return self._trie.has_subtrie(path.parts)

    def link_target(self, path: pathlib.Path) -> str:
        """What the symlink ``path`` names: a restore's link where a restore writes it there
        (``Restored.links``), else the disk's."""
        found = self.at(path)
        checkout = None if found is None else found.checkout()
        if checkout is not None and checkout.mode is config.CheckoutMode.SYMLINK:
            return os.fspath(checkout.target)
        return disk.DISK.readlink(path)

    def _stands(self, path: pathlib.Path) -> bool:
        """Whether the disk's lookup of ``path`` meets more than a missing entry: what stands
        there, or an error the disk's own read of it raises then."""
        try:
            disk.DISK.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError:
            return True
        return True


def with_times(
    found: os.stat_result, *, atime: float, mtime: float, ctime: float
) -> os.stat_result:
    """``found`` with ``atime``, ``mtime`` and ``ctime`` as its times, in seconds and in
    nanoseconds."""
    return os.stat_result(
        (*found[:7], int(atime), int(mtime), int(ctime)),
        {
            "st_atime": atime,
            "st_mtime": mtime,
            "st_ctime": ctime,
            "st_atime_ns": int(atime * 1e9),
            "st_mtime_ns": int(mtime * 1e9),
            "st_ctime_ns": int(ctime * 1e9),
        },
    )
