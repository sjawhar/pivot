"""The workspace as a check reads it (``state_dir.View``): the disk itself, for the run (``DISK``),
or the disk as the run's earlier writes leave it, for a prediction of the run, which makes none of
them (``Foreseen``)."""

from __future__ import annotations

import contextlib
import errno
import functools
import os
import pathlib
import stat
from typing import TYPE_CHECKING, NamedTuple, final

from pivot import state_dir as state_dir_mod
from pivot.storage import path_forms

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    import pygtrie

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


DISK = Disk()
"""The disk, as the run reads it."""


class Effects(NamedTuple):
    """What the run's writes for one stage leave in the workspace for the stages after it, as a
    walk models them: one stage's share of a ``Foreseen`` record, which a later walk applies
    where it reaches that stage (``Foreseen.apply``)."""

    removed: set[pathlib.Path]
    """Each workspace path the writes delete, absolute."""
    writable: set[pathlib.Path]
    """Each directory whose owner write bit a chmod of the writes set, by the name the chmod
    reached (``Foreseen.keep_write_bit``)."""

    @classmethod
    def none(cls) -> Effects:
        """The effects of writes that changed nothing."""
        return cls(set[pathlib.Path](), set[pathlib.Path]())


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
    is gone. A directory's owner write bit a chmod of the run set counts as set, under the name
    of the directory the chmod reached (``keep_write_bit``). With nothing recorded, each read is
    ``DISK``'s, and resolves no path that ``DISK``'s does not."""

    __slots__ = ("_at", "_bits", "_entries", "_recording", "_removals")

    def __init__(
        self,
        at: pygtrie.Trie[pathlib.Path],
        entries: pygtrie.Trie[pathlib.Path],
        bits: set[pathlib.Path],
    ) -> None:
        self._at: pygtrie.Trie[pathlib.Path] = at
        """Each removed path, keyed by the parts of both its forms: as given, and where its entry
        stands, its directory resolved, then its name, since a removal deletes the entry, not
        what a symlink there points to."""
        self._entries: pygtrie.Trie[pathlib.Path] = entries
        """Each removed path, keyed by the parts of where its entry stands alone: the physical
        path a resolution reaches it by, and the one a directory's hash, which follows no
        symlink below the directory, lists it at."""
        self._bits: set[pathlib.Path] = bits
        self._recording: list[Effects] = list[Effects]()
        self._removals: tuple[list[Effects], ...] = (self._recording,)
        """The recordings each removal joins: this view's, then those of each view it is a trial
        of (``trial``), read live, since it records its removals in theirs."""

    @classmethod
    def empty(cls) -> Foreseen:
        """The view before the run writes anything."""
        none = list[tuple[pathlib.Path, pathlib.Path]]()
        return cls(path_forms.parts_trie(none), path_forms.parts_trie(none), set[pathlib.Path]())

    @classmethod
    def with_bits(cls, bits: Iterable[pathlib.Path]) -> Foreseen:
        """The view where the run's writes before it removed nothing and set the write bits
        ``bits`` (``bits``' names, as ``keep_write_bit`` keeps them)."""
        view = cls.empty()
        view.add_bits(bits)
        return view

    def trial(self) -> Foreseen:
        """A view over the same removals whose write bits a foreseen write may add to without
        adding them here: for a write whose bits the run keeps only where it meets nothing
        (``add_bits`` of its ``bits`` then). Each removal it records is this view's too, and
        joins this view's recordings, as the run keeps it whatever the write meets after."""
        view = Foreseen(self._at, self._entries, set(self._bits))
        view._removals = (view._recording, *self._removals)
        return view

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
        """Record that the run deletes each absolute path of ``removed``."""
        for path in removed:
            # The disk's resolution, not this view's: a removal the run makes found its entry
            # standing, so none removed before it lies on the way and both agree, and the disk's
            # keeps a set of removals (``apply``) recorded alike in whatever order it comes
            entry = DISK.resolve(path.parent) / path.name
            self._at[path.parts] = path
            self._at[entry.parts] = path
            self._entries[entry.parts] = path
            for recording in self._removals:
                for effects in recording:
                    effects.removed.add(path)

    def apply(self, effects: Effects) -> None:
        """Record ``effects``, a stage's, as the run has them from that stage on."""
        self.remove(effects.removed)
        self.add_bits(effects.writable)

    @contextlib.contextmanager
    def recording(self, effects: Effects) -> Iterator[None]:
        """Also record in ``effects``, a stage's, each path removed and each write bit newly set
        inside the block, whatever it raises, as the run keeps what its writes did."""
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
        return bool(self._entries) and self._reaches_removed(path)

    def lexists(self, path: pathlib.Path) -> bool:
        return not self.deletes_entry(path) and os.path.lexists(path)

    def lstat(self, path: pathlib.Path) -> os.stat_result:
        if self.deletes_entry(path):
            raise state_dir_mod.os_error(errno.ENOENT, path)
        return os.lstat(path)

    def stat(self, path: pathlib.Path) -> os.stat_result:
        if self.removed(path):
            raise state_dir_mod.os_error(errno.ENOENT, path)
        return os.stat(path)

    def access(self, path: pathlib.Path, mode: int) -> bool:
        return not self.removed(path) and state_dir_mod.effective_access(path, mode)

    def writable(self, directory: pathlib.Path) -> bool:
        return not self.removed(directory) and state_dir_mod.writable(directory, self.bit_kept)

    def skipped(self, directory: pathlib.Path) -> Callable[[str, bool], bool] | None:
        if not self._entries:
            return None
        root = self.resolve(directory).parts
        if not self._entries.has_subtrie(root):
            return None
        gone = frozenset("/".join(parts[len(root) :]) for parts in self._entries.keys(prefix=root))
        return functools.partial(_named, gone)

    def resolve(self, path: pathlib.Path) -> pathlib.Path:
        if not self._entries:
            return DISK.resolve(path)
        return _resolution(path, self._entries, whole=True).path

    def resolve_problem(self, path: pathlib.Path) -> OSError | None:
        if not self._entries:
            return DISK.resolve_problem(path)
        return _resolution(path, self._entries, whole=False).made

    def _add_bit(self, bit: pathlib.Path) -> None:
        """Record the write bit of the directory named ``bit``, and in each recording where it is
        new."""
        if bit in self._bits:
            return
        self._bits.add(bit)
        for effects in self._recording:
            effects.writable.add(bit)

    def _reaches_removed(self, path: pathlib.Path) -> bool:
        """Whether resolving ``path`` as the kernel does, component by component, each symlink
        read on the way, meets a removed entry before anything else stops it (``_resolution``):
        the entry itself, a directory on the way, a link on the way or any part of the link's
        target. Where the disk stops it first (a missing component, a file on the way, a loop),
        the disk's own read answers."""
        return (
            path_forms.enclosing(self._at, path) is not None
            or _resolution(path, self._entries, whole=False).removed
        )


def _reached(directory: pathlib.Path) -> pathlib.Path:
    """The directory ``os.access``, ``os.stat`` and ``os.chmod`` of ``directory`` reach, named by
    its path with every symlink resolved (``os.path.realpath``): the one name its write bit is
    kept under. A directory a bind mount shows at a second path keeps a second name."""
    return pathlib.Path(os.path.realpath(directory))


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


def _resolution(
    path: pathlib.Path,
    entries: pygtrie.Trie[pathlib.Path] | None,
    *,
    whole: bool,
    walked: list[pathlib.Path] | None = None,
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
            if not (looked and made) and not state_dir_mod.effective_access(current, os.X_OK):
                looked, made = looked or errno.EACCES, made or errno.EACCES
            elif last:
                made = made or errno.EISDIR
            if part == "..":
                current = current.parent
            continue
        candidate = current / part
        gone = entries is not None and path_forms.enclosing(entries, candidate) is not None
        try:
            mode = None if gone else os.lstat(candidate).st_mode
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
                target = os.readlink(candidate)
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
    return _Resolution(current, removed, looked is None, problem)
