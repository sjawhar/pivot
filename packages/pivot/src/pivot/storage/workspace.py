"""The workspace as a check reads it (``state_dir.View``): the disk itself, for the run (``DISK``),
or the disk as the run's earlier writes leave it, for a prediction of the run, which makes none of
them (``Foreseen``)."""

from __future__ import annotations

import contextlib
import errno
import functools
import os
import pathlib
from typing import TYPE_CHECKING, NamedTuple, final

from pivot import state_dir as state_dir_mod
from pivot.storage import path_forms

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    import pygtrie

# The links one resolution follows before the kernel refuses it (Linux's ``MAXSYMLINKS``); past
# it the disk's own read gives that refusal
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
    left dangling does. A directory's owner write bit a chmod of the run set counts as set, under
    the name of the directory the chmod reached (``keep_write_bit``). With nothing recorded,
    each read is the disk's own call, with no path resolved."""

    __slots__ = ("_at", "_bits", "_entries", "_recording")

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
        (``add_bits`` of its ``bits`` then)."""
        return Foreseen(self._at, self._entries, set(self._bits))

    def removes_any(self) -> bool:
        """Whether the record removes any path."""
        return bool(self._entries)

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
            entry = path_forms.resolved(path.parent) / path.name
            self._at[path.parts] = path
            self._at[entry.parts] = path
            self._entries[entry.parts] = path
            for effects in self._recording:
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
            self._recording.remove(effects)

    def deletes_entry(self, path: pathlib.Path) -> bool:
        """Whether the record removes the entry at ``path``: it is, or lies inside, a removed path,
        by its path or where its entry stands. The entry, not what a symlink there names, as
        ``lstat`` reads it."""
        return bool(self._entries) and (
            path_forms.enclosing(self._at, path, path_forms.resolved(path.parent) / path.name)
            is not None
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
        root = path_forms.resolved(directory).parts
        if not self._entries.has_subtrie(root):
            return None
        gone = frozenset("/".join(parts[len(root) :]) for parts in self._entries.keys(prefix=root))
        return functools.partial(_named, gone)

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
        read on the way (``os.readlink``), meets a removed entry: the entry itself, a directory
        on the way, a link on the way or any part of the link's target. A component the disk
        cannot read leaves the rest to the disk's own read."""
        if path_forms.enclosing(self._at, path) is not None:
            return True
        if not path.is_absolute():
            path = pathlib.Path.cwd() / path
        current = pathlib.Path(path.anchor)
        pending = list(reversed(path.parts[1:]))
        links = 0
        while pending:
            name = pending.pop()
            if name == "..":
                current = current.parent
                continue
            candidate = current / name
            if path_forms.enclosing(self._entries, candidate) is not None:
                return True
            try:
                target = pathlib.PurePath(os.readlink(candidate))
            except OSError:
                current = candidate
                continue
            links += 1
            if links > _MAX_LINKS:
                return False
            if target.is_absolute():
                current = pathlib.Path(target.anchor)
                pending.extend(reversed(target.parts[1:]))
            else:
                pending.extend(reversed(target.parts))
        return False


def _reached(directory: pathlib.Path) -> pathlib.Path:
    """The directory ``os.access``, ``os.stat`` and ``os.chmod`` of ``directory`` reach, named by
    its path with every symlink resolved (``os.path.realpath``): the one name its write bit is
    kept under. A directory a bind mount shows at a second path keeps a second name."""
    return pathlib.Path(os.path.realpath(directory))
