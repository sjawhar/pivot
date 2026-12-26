"""Reads of the installed distributions through one workspace state, and the answers kept of them
for later states.

Each read is one answer (`Reads.held`), kept at one of three places by the paths it read, each
judged where it resolves, so a path outside the project root that links into it is read under
the root:

- the process's (`Stores.library`): an answer that read nothing at or below the project root,
  where no write of the run or of a prediction lands, kept until `Stores.forget` or a change of
  the root, and, where it depends on the scope (`Lifetime.SCOPE`), until a change of the
  caller's scope;
- the disk's (`Stores.disk`): an answer that read the disk at or below the root, kept until a
  write of the run reaches a path it read (`run_writes.writes_since`), so that after a write
  elsewhere (a stage's output) nothing is read again, and, where it depends on the scope
  (`Lifetime.SCOPE`), until a change of the caller's scope;
- one prediction's (`Reads` for its view state, kept with the view's answers,
  `lock.kept_answers`): an answer a write of that prediction reaches. An answer the disk keeps
  serves a prediction none of whose writes reaches it.

A write at `W` reaches an answer that read a path at or below `W`, or the content of a file or
directory at or above `W` (a directory's listing, a file's bytes), or a path at or above `W`
that it found missing, which a write below it makes, or the metadata directories a directory
holds, where `W` lies in one of them (`_Written`), as `workspace.Foreseen.untouched` and
`writes_inside` take a write.
"""

from __future__ import annotations

import enum
import os
import pathlib
import stat
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, cast, final

import xxhash

from pivot import path_walk
from pivot.storage import cache, lock, run_writes, workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pivot import state_dir as state_dir_mod

# Linux's limit on symbolic links one path lookup follows (MAXSYMLINKS).
MAX_LINK_HOPS = 40

# The names in a path that `os.path.realpath` reads specially: an empty one, `.` and `..`.
_SPECIAL_NAMES = ("", os.curdir, os.pardir)

# The suffixes of the names of the directories distribution metadata lies in, of any case.
_METADATA_SUFFIXES = (".dist-info", ".egg-info")

# An answer `Stores.library` does not hold, where any value, None and False among them, is one.
_MISSING = object()

# PATH_MAX: `os.lstat` refuses a path of this many bytes or more as too long (ENAMETOOLONG), as the
# limit counts the NUL that ends a path in C (4096 on Linux, which looks up a path of 4095 bytes).
_PATH_MAX = os.pathconf("/", "PC_PATH_MAX")


class Lifetime(enum.Enum):
    """How an answer outlives a change of the caller's scope (`Stores.reads`), as the
    `Reads.held` call that makes it says. Every answer goes with `Stores.forget` and a change of
    the root."""

    # It depends on the scope (the worker path or pivot's directories): read again in another.
    SCOPE = enum.auto()
    # It depends on the files it read alone, which no scope changes: kept across scopes.
    FILES = enum.auto()


def is_metadata_name(name: str) -> bool:
    """Whether `name` is that of a distribution's metadata directory (`.dist-info`,
    `.egg-info`, of any case), as `importlib.metadata` finds one."""
    return name.lower().endswith(_METADATA_SUFFIXES)


class _Written(NamedTuple):
    """Writes as the paths an answer read meet them (`_Kept.reached_by`)."""

    at: frozenset[str]  # each written path
    below: frozenset[str]  # each written path and each directory above one
    listed: frozenset[str]  # each directory above one through a metadata directory's name


def _written(paths: Iterable[str]) -> _Written:
    at = frozenset(paths)
    below = set[str]()
    listed = set[str]()
    for path in at:
        while path not in below:
            below.add(path)
            parent = os.path.dirname(path)
            if parent == path:
                break
            if is_metadata_name(os.path.basename(path)):
                listed.add(parent)
            path = parent
    return _Written(at, frozenset(below), frozenset(listed))


@final
class _Paths:
    """The paths a computation read at or below the root, kept with its answer (`_Kept`): made
    at the first such path (`Reads._top`), so a computation that reads none there makes none."""

    __slots__ = ("contents", "listed", "reached", "read")

    def __init__(self) -> None:
        # Plain constructors: a subscripted one (`set[str]()`) costs about ten times as much.
        self.read: set[str] = set()  # each path read
        # Each file whose bytes, or directory whose listing, it read, and each path it found
        # missing: a write at or below one reaches it.
        self.contents: set[str] = set()
        # Each directory whose metadata directories it listed (`Reads.metadata_entries`).
        self.listed: set[str] = set()
        # Whether it used an answer a write of the prediction reaches.
        self.reached = False


@final
class _Local(threading.local):
    """The paths of each computation under way on one thread, innermost last: None until it reads
    a path at or below the root."""

    def __init__(self) -> None:
        super().__init__()
        self.stack = list[_Paths | None]()


@final
class _Kept:
    """An answer and the paths at or below the root it read (`_Paths`), but a path whose child it
    read (a write at or above the child is at or above it) and a path below one whose content or
    metadata listing it read (a write there reaches that read too). `seen` is the generation of
    the run's writes up to which none reaches it. Each path rule stops at `root`, the root it was
    read under, which a computation under way when the store's root changes still holds."""

    __slots__ = ("contents", "lifetime", "listed", "read", "seen", "value")

    def __init__(
        self, value: object, paths: _Paths, seen: int, lifetime: Lifetime, root: str | None
    ) -> None:
        read = paths.read | paths.contents | paths.listed
        contents, listed = paths.contents, paths.listed
        if contents or listed:
            read = {path for path in read if not _covered(path, contents, listed, root)}
            contents = {path for path in contents if path in read}
            listed = {path for path in listed if path in read}
        parents = {os.path.dirname(path) for path in read}
        self.value: object = value
        self.read: frozenset[str] = frozenset(path for path in read if path not in parents)
        self.contents: frozenset[str] = frozenset(contents)
        self.listed: frozenset[str] = frozenset(listed)
        self.seen: int = seen
        self.lifetime: Lifetime = lifetime

    def reached_by(self, written: _Written, root: str | None) -> bool:
        if not (written.below.isdisjoint(self.contents) and written.listed.isdisjoint(self.listed)):
            return True
        return any(_above(path, written.at, root) for path in self.read)


def _above(path: str, written: frozenset[str], root: str | None) -> bool:
    """Whether one of `written` is `path`, at or below `root`, or a directory above it up to
    `root`."""
    while path not in written:
        if path == root or not root:
            return False
        path = path_walk.parent(path)
    return True


def _covered(path: str, contents: set[str], listed: set[str], root: str | None) -> bool:
    """Whether `path`, at or below `root`, lies below one of `contents`, or below one of `listed`
    through a metadata directory's name, up to `root`."""
    while path != root and root:
        parent = path_walk.parent(path)
        if parent in contents or (parent in listed and is_metadata_name(path[len(parent) :])):
            return True
        path = parent
    return False


# What a lookup of a kept answer finds (`Reads._lookup`): the value, the disk's or a prediction's
# record of it, None for the process's, and whether a write of the prediction reaches it.
type _Found = tuple[object, _Kept | None, bool]


@final
class Stores:
    """The answers each `Reads` keeps for later workspace states, for one caller's scope (the
    worker path and pivot's directories its answers depend on beside the reads) and one project
    root at a time, but the answers whose `Lifetime` outlives a change of scope. One lock guards
    them, held only to look an answer up and to publish one, never across a read: a process
    fingerprints a stage on the thread that asks for it, and two threads can ask at once (the
    comment on `fingerprint._hash_function_ast_cache` lists them). The process's answers are
    looked up without it: a change of scope or root puts them in a new dictionary, never
    removing one from the dictionary a reader may hold, and starts a new era. Each `Reads` keeps
    the dictionary of its own era, and takes the disk's answers of a later era only where they
    outlive a change of scope (`Lifetime.FILES`) and the root is still its own, so a computation
    under way when the scope or the root changes takes no answer kept for another: an answer
    kept for another root records no path it read under this one."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.library = dict[tuple[object, ...], object]()
        self.disk = dict[tuple[object, ...], _Kept]()
        # The process's answers that depend on the scope (`Lifetime.SCOPE`), forgotten with it.
        self._scoped = set[tuple[object, ...]]()
        self._key: tuple[tuple[str, ...], frozenset[str], pathlib.Path | None] | None = None
        # The scope and root the process's answers are kept for, beside them, read together.
        self._outside: tuple[object, dict[tuple[object, ...], object]] = (None, self.library)
        self.root: str | None = None
        self.era = object()
        self._disk_reads: Reads | None = None
        # The run's writes after each generation an answer was kept at, up to `_now`.
        self._written = dict[int, _Written | None]()
        self._now = run_writes.disk_writes()
        # How many answers each `Reads` published: a computation whose first lookup missed looks
        # again before it publishes only where another was published since.
        self.publications = 0

    def reads(
        self,
        path: tuple[str, ...],
        pivot_dirs: frozenset[str],
        root: pathlib.Path | None,
        foresee: lock.ForeseenStores | None,
    ) -> Reads:
        """The reads of the workspace state `foresee` (None: the disk) for the absolute worker
        path `path` and pivot's own resolved package directories `pivot_dirs`, with the project
        root `root`: one for the disk, and one for each state of a prediction's view, kept with
        that view's answers. Another root forgets every answer first, and another worker path or
        set of pivot's directories every answer that does not outlive it (`Lifetime`): the worker
        path changes between discovery, which puts the root first on it, and a stage's
        fingerprint."""
        with self.lock:
            if (path, pivot_dirs, root) != self._key:
                if self._key is not None and self._key[2] == root:
                    self.library = {
                        key: value for key, value in self.library.items() if key not in self._scoped
                    }
                    self._scoped = set[tuple[object, ...]]()
                    self.disk = {
                        key: kept
                        for key, kept in self.disk.items()
                        if kept.lifetime is not Lifetime.SCOPE
                    }
                    self.era = object()
                    self._disk_reads = None
                else:
                    self.forget()
                    self.root = None if root is None else os.fspath(root)
                self._key = (path, pivot_dirs, root)
                self._outside = (self._key, self.library)
            if foresee is None:
                if self._disk_reads is None:
                    self._disk_reads = Reads(self, None, self.root, path, pivot_dirs)
                return self._disk_reads
            kept = lock.kept_answers(foresee)
            found = kept.get(self.era)
            if not isinstance(found, Reads):
                found = Reads(self, foresee, self.root, path, pivot_dirs)
                kept[self.era] = found
            return found

    def kept_outside(
        self,
        path: tuple[str, ...],
        pivot_dirs: frozenset[str],
        root: pathlib.Path | None,
        key: tuple[object, ...],
    ) -> tuple[bool, object]:
        """Whether the answer for `key` that read nothing at or below the root is kept for the
        scope and root `reads` would take, and that answer: what `Reads.held` looks up first,
        with no reads built and no lock taken. The process's answers (`library`) go with every
        forgetting of the store."""
        scope, library = self._outside
        if scope == (path, pivot_dirs, root):
            found = library.get(key, _MISSING)
            if found is not _MISSING:
                return True, found
        return False, None

    def forget(self) -> None:
        """Forget every answer kept, so the next reads read again."""
        with self.lock:
            self.library = dict[tuple[object, ...], object]()
            self.disk = {}
            self._scoped = set[tuple[object, ...]]()
            self._key = None
            self._outside = (None, self.library)
            self.root = None
            self.era = object()
            self._disk_reads = None
            self._written = {}

    def keep_library(self, key: tuple[object, ...], value: object, lifetime: Lifetime) -> None:
        self.library[key] = value
        if lifetime is Lifetime.SCOPE:
            self._scoped.add(key)

    def kept(self, key: tuple[object, ...]) -> _Kept | None:
        """The disk's answer for `key`, while no write of the run since it was kept reaches it,
        else None (and it is forgotten)."""
        found = self.disk.get(key)
        if found is None:
            return None
        now = run_writes.disk_writes()
        if found.seen != now:
            if now != self._now:
                self._written = {}
                self._now = now
            if found.seen not in self._written:
                paths = run_writes.writes_since(found.seen)
                self._written[found.seen] = None if paths is None else _written(paths)
            written = self._written[found.seen]
            if written is None or found.reached_by(written, self.root):
                del self.disk[key]
                return None
            found.seen = now
        return found


@final
class Reads:
    """Distribution reads through one workspace state, the disk or a prediction's stores, for one
    worker path (`path`) and set of pivot's own resolved package directories (`pivot_dirs`).

    Where the prediction's writes record nothing, each read through its view is the disk's own.
    On the disk a file is opened at its path, which the kernel resolves; each read is also
    resolved, its directory through the answers kept and its last name with one `lstat`, so the
    paths an answer read where they resolve at or below the root, those it found missing among
    them, are kept with it (`Stores`)."""

    def __init__(
        self,
        stores: Stores,
        foresee: lock.ForeseenStores | None,
        root: str | None,
        path: tuple[str, ...],
        pivot_dirs: frozenset[str],
    ) -> None:
        self.view: state_dir_mod.View = lock.view_of(foresee)
        self.path = path
        self.pivot_dirs = pivot_dirs
        self._stores = stores
        # Made under the store's lock (`Stores.reads`): the era and its process's answers agree.
        self._era = stores.era
        # Every key's answer, each of the type its `held` call gives: typed `Any`, so a hit
        # returns one without the call `cast` costs.
        self._library: dict[tuple[object, ...], Any] = stores.library
        self._published: cache.Published | None = None if foresee is None else foresee.published
        written = () if foresee is None else foresee.view.writes_inside(pathlib.Path("/"))
        # The prediction's writes, where it records any: each read resolves its path through them.
        self._written: _Written | None = (
            _written(os.path.join("/", relpath) for relpath, _ in written) if written else None
        )
        self._root = root
        self._root_prefix = "" if root is None else root.rstrip("/") + "/"
        self._state = dict[tuple[object, ...], _Kept]()
        self._local = _Local()

    def held[*Arguments, T](
        self,
        key: tuple[object, ...],
        compute: Callable[[*Arguments], T],
        lifetime: Lifetime,
        *arguments: *Arguments,
    ) -> T:
        """`compute(*arguments)`, kept for later states by the paths it read (`Stores`), across a
        change of scope as `lifetime` says. It runs outside the store's lock, which only looks
        answers up and publishes them: where two threads compute one key at once, both give the
        answer published first. Where it raises, the paths it read go with the answer that catches
        its error. An answer of the process's, which read no path to keep, is looked up first,
        with no lock. This class's own callers pass the function and `self` among `arguments`:
        `self.method` builds a bound method at every call, a hit's too."""
        found = self._library.get(key, _MISSING)
        if found is not _MISSING:
            return found
        stores = self._stores
        with stores.lock:
            found = self._lookup(key, lifetime)
            publications = stores.publications
        if found is None:
            seen = run_writes.disk_writes()
            stack = self._local.stack
            stack.append(None)
            try:
                value = compute(*arguments)
            except BaseException:
                paths = stack.pop()
                if paths is not None:
                    self._merge(paths.read, paths.contents, paths.listed, paths.reached)
                raise
            paths = stack.pop()
            with stores.lock:
                if stores.publications != publications:
                    found = self._lookup(key, lifetime)
                if found is None:
                    found = self._publish(key, value, paths, seen, lifetime)
        value, kept, reached = found
        if kept is not None:
            self._merge(kept.read, kept.contents, kept.listed, reached)
        return cast("T", value)

    def outside(self, key: tuple[object, ...]) -> bool:
        """Whether the answer kept for `key` read nothing at or below the root."""
        return key in self._library

    def _lookup(self, key: tuple[object, ...], lifetime: Lifetime) -> _Found | None:
        """The answer kept for `key`, looked up under the store's lock: the disk's only while
        this state's era is the store's, or where the answer outlives a change of scope and the
        store keeps this state's root."""
        found = self._library.get(key, _MISSING)
        if found is not _MISSING:
            return found, None, False
        kept = self._state.get(key)
        if kept is not None:
            return kept.value, kept, True
        stores = self._stores
        # Most keys the disk keeps no answer of: a membership test spares the call.
        if key not in stores.disk or (
            self._era is not stores.era
            and (lifetime is not Lifetime.FILES or stores.root != self._root)
        ):
            return None
        kept = stores.kept(key)
        if kept is None or self._reached(kept):
            return None
        return kept.value, kept, False

    def _publish(
        self,
        key: tuple[object, ...],
        value: object,
        paths: _Paths | None,
        seen: int,
        lifetime: Lifetime,
    ) -> _Found:
        """Keep `value`, computed from `paths` (None: it read no path at or below the root),
        under the store's lock: not where the store forgot the scope this state reads since it
        began, whose answers are no longer its own."""
        stores = self._stores
        if paths is None or not (paths.read or paths.contents or paths.listed):
            kept, reached = None, False
            if self._era is not stores.era:
                return value, kept, reached
            stores.keep_library(key, value, lifetime)
        else:
            kept = _Kept(value, paths, seen, lifetime, self._root)
            reached = paths.reached or self._reached(kept)
            if reached:
                self._state[key] = kept
            elif self._era is stores.era:
                stores.disk[key] = kept
            else:
                return value, kept, reached
        stores.publications += 1
        return value, kept, reached

    def _holds(self, key: tuple[object, ...]) -> bool:
        """Whether an answer of `key`, one that outlives a change of scope, is kept."""
        with self._stores.lock:
            return self._lookup(key, Lifetime.FILES) is not None

    def _reached(self, kept: _Kept) -> bool:
        return self._written is not None and kept.reached_by(self._written, self._root)

    def _top(self) -> _Paths | None:
        """The paths of the innermost computation under way on this thread, made here at its
        first path; None outside every computation."""
        stack = self._local.stack
        if not stack:
            return None
        paths = stack[-1]
        if paths is None:
            paths = stack[-1] = _Paths()
        return paths

    def _merge(
        self,
        read: Iterable[str],
        contents: Iterable[str],
        listed: Iterable[str],
        reached: bool,
    ) -> None:
        paths = self._top()
        if paths is not None:
            paths.read.update(read)
            paths.contents.update(contents)
            paths.listed.update(listed)
            paths.reached = paths.reached or reached

    def _record(self, path: str, *, content: bool = False, listed: bool = False) -> None:
        """Keep `path`, read by the computation under way, where it lies at or below the root."""
        if self._root is None or (path != self._root and not path.startswith(self._root_prefix)):
            return
        paths = self._top()
        if paths is not None:
            paths.read.add(path)
            if content:
                paths.contents.add(path)
            if listed:
                paths.listed.add(path)

    def realpath(self, path: str) -> str:
        """`os.path.realpath` of the absolute `path` as this state resolves it: its directory's
        real path (`_real_directory`) joined to its last name, where that is no link (one
        `lstat`); else, and for a name `realpath` reads specially or a path of PATH_MAX bytes or
        more, the walk of the whole path (`_walked`). Only the path asked and its directory are
        kept, so the answers' bytes grow with the paths asked, not with the square of a path's
        depth."""
        return self.held(
            ("realpath", path), Reads._resolved, Lifetime.FILES, self, path, Reads._walked
        )

    def _resolved(self, path: str, whole: Callable[[Reads, str], str]) -> str:
        """`path` with its directory's real path (`_real_directory`) and its last name kept,
        where one `lstat` shows that name is no link (or nothing is there); else, and for a name
        `realpath` reads specially or a path of PATH_MAX bytes or more, `whole(self, path)`."""
        directory, name = _split(path)
        if name in _SPECIAL_NAMES or len(path) >= _PATH_MAX:
            return whole(self, path)
        return self._step(self._real_directory(directory), name) or whole(self, path)

    def _real_directory(self, directory: str) -> str:
        if directory == "/":
            return directory
        return self.held(("realpath", directory), Reads._descended, Lifetime.FILES, self, directory)

    def _descended(self, directory: str) -> str:
        """The real path of `directory` from that of the nearest directory above it kept, a name
        at a time, none of those between kept; the whole walk where it meets a link, a name
        `realpath` reads specially, or a path of PATH_MAX bytes or more."""
        if len(directory) >= _PATH_MAX:
            return self._walked(directory)
        names = list[str]()
        head = directory
        while True:
            head, name = _split(head)
            if name in _SPECIAL_NAMES:
                return self._walked(directory)
            names.append(name)
            if head == "/" or self._holds(("realpath", head)):
                break
        real = head if head == "/" else self.realpath(head)
        for name in reversed(names):
            found = self._step(real, name)
            if found is None:
                return self._walked(directory)
            real = found
        return real

    def _step(self, real: str, name: str) -> str | None:
        """`name` in the real directory `real`, None where it is a link; taken as it is where
        its entry cannot be read, as `os.path.realpath` takes it."""
        joined = path_walk.join(real, name)
        try:
            mode = self._entry(joined)[0]
        except OSError:
            return joined
        return None if mode is not None and stat.S_ISLNK(mode) else joined

    def _walked(self, path: str) -> str:
        """`os.path.realpath` of `path` through this state's view: the repository's port of
        CPython 3.13's walk (`path_walk.resolve_path`), each name read by `_entry`."""
        return path_walk.resolve_path(path, True, self._entry, self._link, _searchable).path

    def _entry(self, path: str) -> tuple[int | None, bool, bool]:
        """The mode of the entry `path` as the walk takes it (`path_walk.resolve_path`), None for
        one that is missing, kept as read before its `lstat`, and as missing where it is."""
        self._record(path)
        try:
            return self.view.lstat(path).st_mode, False, False
        except FileNotFoundError:
            self._record(path, content=True)
            return None, False, False

    def _link(self, path: str) -> str:
        return self.view.readlink(pathlib.Path(path))

    def links(self, path: str) -> tuple[str, tuple[str, ...]]:
        """The real path of the absolute `path` (`realpath`), and its chain of symbolic links:
        `path` with its directory resolved and its last name kept, then the file each link of
        the chain names, joined to the link's directory when relative, its directory resolved
        and its last name kept. The chain ends at a file that is no symbolic link this state can
        read (not a link; missing; unreadable), or after `MAX_LINK_HOPS` links, the most a Linux
        path lookup follows, so a loop of links ends too."""
        return self.held(("links", path), Reads._link_chain, Lifetime.FILES, self, path, _chain_of)

    def held_on_links[T](
        self,
        key: tuple[object, ...],
        path: str,
        decide: Callable[[str, tuple[str, ...]], T],
        lifetime: Lifetime,
    ) -> T:
        """`decide` of the real path of `path` and its chain of links (`links`), kept as one
        answer (`held`) by the paths both read: the chain is no answer of its own, since a worker
        classifies each loaded module's file once (`fingerprint.is_library_file`)."""
        return self.held(key, Reads._link_chain, lifetime, self, path, decide)

    def _link_chain[T](self, path: str, decide: Callable[[str, tuple[str, ...]], T]) -> T:
        directory, name = _split(path)
        file = path_walk.join(self.realpath(directory), name)
        chain = [file]
        resolved = None
        while len(chain) <= MAX_LINK_HOPS:
            if not self._is_link(file):
                # With its directory resolved and a name `realpath` takes as it is, the file is
                # the real path.
                if name not in _SPECIAL_NAMES:
                    resolved = file
                break
            try:
                target = self.view.readlink(pathlib.Path(file))
            except OSError:
                break
            directory, name = os.path.split(os.path.join(os.path.dirname(file), target))
            file = os.path.join(self.realpath(directory), name)
            chain.append(file)
        return decide(self.realpath(path) if resolved is None else resolved, tuple(chain))

    def _is_link(self, path: str) -> bool:
        """`os.path.islink` of `path`, whose directory is resolved, read as the walk reads an
        entry (`_entry`) and kept with the answer that asks: each file of a chain of links is
        asked about by its chain alone."""
        try:
            mode = self._entry(path)[0]
        except (OSError, ValueError):
            return False
        return mode is not None and stat.S_ISLNK(mode)

    def entries(self, path: str) -> list[tuple[str, int]]:
        """The entries of directory `path` and their types, in name order."""
        resolved = self.realpath(path)
        return self.held(("entries", resolved), Reads._entries, Lifetime.FILES, self, resolved)

    def _entries(self, resolved: str) -> list[tuple[str, int]]:
        self._record(resolved, content=True)
        return self.view.entries(pathlib.Path(resolved))

    def metadata_entries(self, path: str) -> list[tuple[str, int]]:
        """The entries of directory `path` that are named as metadata directories
        (`is_metadata_name`), and their types, in name order: a write in the directory under
        any other name changes none of them."""
        resolved = self.realpath(path)
        return self.held(
            ("metadata entries", resolved), Reads._metadata_entries, Lifetime.FILES, self, resolved
        )

    def _metadata_entries(self, resolved: str) -> list[tuple[str, int]]:
        self._record(resolved, listed=True)
        found = [
            (name, kind)
            for name, kind in self.view.entries(pathlib.Path(resolved))
            if is_metadata_name(name)
        ]
        if self._written is None:
            # A listed directory that is no link is its own real path: a venv holds hundreds of
            # metadata directories, each read in, and each `lstat` costs.
            for name, kind in found:
                if kind == stat.S_IFDIR:
                    child = path_walk.join(resolved, name)
                    self.held(("realpath", child), Reads._listed, Lifetime.FILES, self, child)
        return found

    def _listed(self, path: str) -> str:
        self._record(path)
        return path

    def isdir(self, path: str) -> bool:
        """`os.path.isdir` of `path`."""
        return self.held(("isdir", path), Reads._isdir, Lifetime.FILES, self, path)

    def _isdir(self, path: str) -> bool:
        try:
            return stat.S_ISDIR(self.view.stat(pathlib.Path(self.realpath(path))).st_mode)
        except (OSError, ValueError):
            return False

    def _located(self, path: str) -> pathlib.Path:
        """Where a read of `path` opens, kept as its content where that lies at or below the
        root: through a prediction's writes, `path` as they resolve it; on the disk, `path`
        itself, whose kernel follows each link, resolved alike, so a path outside the root whose
        directory or last name links into it is read under the root. On the disk the one `lstat`
        that tells whether the file is a link is kept with the read that asks, not as an answer
        of its own: a venv holds hundreds of metadata files, few of them links."""
        if self._written is not None:
            path = self.realpath(path)
        else:
            path = self._resolved(path, Reads.realpath)
        self._record(path, content=True)
        return pathlib.Path(path)

    def read(self, path: str) -> bytes | OSError | None:
        """The bytes of the file at `path`; None when nothing is there; the error reading met,
        naming `path`, also where a restore leaves a file whose object no store gives."""
        return self.held(("bytes", path), Reads._read, Lifetime.FILES, self, path)

    def _read(self, path: str) -> bytes | OSError | None:
        at = self._located(path)
        try:
            return workspace.read_bytes(self.view, at, self._published)
        except FileNotFoundError as error:
            restored = self.view.restored(at)
            if restored is None or restored.file() is None:
                return None
            return _detached(error, path)
        except OSError as error:
            return _detached(error, path)

    def digest(self, path: str) -> str | None:
        """The xxh64 hex of the regular file at `path`; None for any path or read error, and
        for an entry that is no regular file (a FIFO is never opened)."""
        return self.held(("digest", path), Reads._digest, Lifetime.FILES, self, path)

    def _digest(self, path: str) -> str | None:
        try:
            at = self._located(path)
            if self._written is not None and self.view.restored(at) is not None:
                data = workspace.read_bytes(self.view, at, self._published)
                return xxhash.xxh64(data).hexdigest()
            descriptor = self.view.open_regular(at)
        except (OSError, ValueError):
            return None
        hasher = xxhash.xxh64()
        try:
            while chunk := os.read(descriptor, cache.CHUNK_SIZE):
                hasher.update(chunk)
        except OSError:
            return None
        finally:
            os.close(descriptor)
        return hasher.hexdigest()


def _searchable(_path: str) -> tuple[bool, bool]:
    """Search permission before a `.` or `..` of the walk: `os.path.realpath` reads none."""
    return True, False


def _chain_of(resolved: str, chain: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    return resolved, chain


def _split(path: str) -> tuple[str, str]:
    """`os.path.split` of the str `path` with no checks of its type, which cost more than the
    split: the head keeps its slashes only where it is nothing else."""
    index = path.rfind("/") + 1
    head = path[:index]
    return head.rstrip("/") or head, path[index:]


def _detached(error: OSError, path: str) -> OSError:
    """`error`'s number and words, naming `path`, without the frames that raised it, which an
    answer kept for the process would hold, the prediction's stores in them, until `forget`."""
    found = OSError(*error.args)
    found.filename = path
    return found
