"""Reads of the installed distributions through one workspace state, and the answers kept of them
for later states.

Each read is one answer (`Reads.held`), kept at one of three places by the paths it read:

- the process's (`Stores.library`): an answer that read nothing at or below the project root,
  where no write of the run or of a prediction lands, kept until `Stores.forget` or a change of
  the caller's scope or of the root;
- the disk's (`Stores.disk`): an answer that read the disk at or below the root, kept until a
  write of the run reaches a path it read (`run_writes.writes_since`), so that after a write
  elsewhere (a stage's output) nothing is read again, and, unless it depends on the reads alone
  (`Stores` `unscoped`), until a change of the caller's scope;
- one prediction's (`Reads` for its view state, kept with the view's answers,
  `view_finder.kept_answers`): an answer a write of that prediction reaches. An answer the disk
  keeps serves a prediction none of whose writes reaches it.

A write at `W` reaches an answer that read a path at or below `W`, or the content of a file or
directory at or above `W` (a directory's listing, a file's bytes), or the metadata directories a
directory holds, where `W` lies in one of them (`_Written`), as `workspace.Foreseen.untouched`
and `writes_inside` take a write.
"""

from __future__ import annotations

import functools
import os
import pathlib
import stat
import threading
from typing import TYPE_CHECKING, NamedTuple, cast, final

import xxhash

from pivot import view_finder
from pivot.storage import lock, run_writes, workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pivot import state_dir as state_dir_mod
    from pivot.storage import cache

# Linux's limit on symbolic links one path lookup follows (MAXSYMLINKS).
MAX_LINK_HOPS = 40

# How much of a file is read at a time to hash it.
_CHUNK_SIZE = 1024 * 1024

# The names in a path that `os.path.realpath` reads specially: an empty one, `.` and `..`.
_SPECIAL_NAMES = ("", os.curdir, os.pardir)

# The suffixes of the names of the directories distribution metadata lies in, of any case.
_METADATA_SUFFIXES = (".dist-info", ".egg-info")

# The kinds of answer (the first item of a key) of one read of `Reads`, which depend on the
# workspace state alone, not on the caller's scope.
_READS_ALONE = frozenset(
    {"bytes", "digest", "entries", "isdir", "islink", "links", "metadata entries", "realpath"}
)
_NO_KINDS = frozenset[str]()

# PATH_MAX: `os.lstat` refuses a path of this many bytes or more as too long (ENAMETOOLONG), as the
# limit counts the NUL that ends a path in C (4096 on Linux, which looks up a path of 4095 bytes).
_PATH_MAX = os.pathconf("/", "PC_PATH_MAX")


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
    """The paths a computation read at or below the root, kept with its answer (`_Kept`)."""

    __slots__ = ("contents", "listed", "reached", "read")

    def __init__(self) -> None:
        self.read = set[str]()  # each path read
        # Each file whose bytes, or directory whose listing, it read.
        self.contents = set[str]()
        # Each directory whose metadata directories it listed (`Reads.metadata_entries`).
        self.listed = set[str]()
        # Whether it used an answer a write of the prediction reaches.
        self.reached = False


@final
class _Kept:
    """An answer and the paths at or below the root it read (`_Paths`), but a path whose child it
    read (a write at or above the child is at or above it) and a path below one whose content or
    metadata listing it read (a write there reaches that read too). `seen` is the generation of
    the run's writes up to which none reaches it."""

    __slots__ = ("contents", "listed", "read", "seen", "value")

    def __init__(self, value: object, paths: _Paths, seen: int, stores: Stores) -> None:
        read = paths.read | paths.contents | paths.listed
        contents, listed = paths.contents, paths.listed
        if contents or listed:
            read = {path for path in read if not stores.covered(path, contents, listed)}
            contents = {path for path in contents if path in read}
            listed = {path for path in listed if path in read}
        parents = {os.path.dirname(path) for path in read}
        self.value: object = value
        self.read: frozenset[str] = frozenset(path for path in read if path not in parents)
        self.contents: frozenset[str] = frozenset(contents)
        self.listed: frozenset[str] = frozenset(listed)
        self.seen: int = seen

    def reached_by(self, written: _Written, stores: Stores) -> bool:
        if not (written.below.isdisjoint(self.contents) and written.listed.isdisjoint(self.listed)):
            return True
        return any(stores.above(path, written.at) for path in self.read)


@final
class Stores:
    """The answers each `Reads` keeps for later workspace states, for one caller's scope (what
    its answers depend on beside the reads) and one project root at a time, but the disk's
    answers of the kinds in `unscoped` (the first item of a key), which depend on the reads
    alone, and are kept across scopes. One lock guards them: a process fingerprints a stage on the
    thread that asks for it, and two threads can ask at once (the comment on
    `fingerprint._hash_function_ast_cache` lists them)."""

    def __init__(self, unscoped: frozenset[str] = _NO_KINDS) -> None:
        self.lock = threading.RLock()
        self.library = dict[tuple[object, ...], object]()
        self.disk = dict[tuple[object, ...], _Kept]()
        self._unscoped = _READS_ALONE | unscoped
        self._key: tuple[object, pathlib.Path | None] | None = None
        self._root: str | None = None
        self._era = object()
        self._disk_reads: Reads | None = None
        # Each path's directory, worked out once for the walks up from the paths answers read.
        self._parents = dict[str, str]()
        # The run's writes after each generation an answer was kept at, up to `_now`.
        self._written = dict[int, _Written | None]()
        self._now = run_writes.disk_writes()

    def reads(
        self, scope: object, root: pathlib.Path | None, foresee: lock.ForeseenStores | None
    ) -> Reads:
        """The reads of the workspace state `foresee` (None: the disk) for `scope` with the
        project root `root`: one for the disk, and one for each state of a prediction's view,
        kept with that view's answers. Another root forgets every answer first, and another scope
        every answer but the disk's that depend on the reads alone: the worker path changes
        between discovery, which puts the root first on it, and a stage's fingerprint."""
        with self.lock:
            if (scope, root) != self._key:
                if self._key is not None and self._key[1] == root:
                    self.library = {}
                    self.disk = {
                        key: kept for key, kept in self.disk.items() if key[0] in self._unscoped
                    }
                    self._era = object()
                    self._disk_reads = None
                else:
                    self.forget()
                    self._root = None if root is None else os.fspath(root)
                self._key = (scope, root)
            if foresee is None:
                if self._disk_reads is None:
                    self._disk_reads = Reads(self, None, self._root)
                return self._disk_reads
            kept = view_finder.kept_answers(foresee)
            found = kept.get(self._era)
            if not isinstance(found, Reads):
                found = Reads(self, foresee, self._root)
                kept[self._era] = found
            return found

    def forget(self) -> None:
        """Forget every answer kept, so the next reads read again."""
        with self.lock:
            self.library = {}
            self.disk = {}
            self._key = None
            self._root = None
            self._era = object()
            self._disk_reads = None
            self._parents = {}
            self._written = {}

    def parent(self, path: str) -> str:
        found = self._parents.get(path)
        if found is None:
            found = self._parents[path] = os.path.dirname(path)
        return found

    def above(self, path: str, written: frozenset[str]) -> bool:
        """Whether one of `written` is `path`, at or below the root, or a directory above it up
        to the root."""
        while path not in written:
            if path == self._root or not self._root:
                return False
            path = self.parent(path)
        return True

    def covered(self, path: str, contents: set[str], listed: set[str]) -> bool:
        """Whether `path` lies below one of `contents`, or below one of `listed` through a
        metadata directory's name, up to the root."""
        while path != self._root and self._root:
            parent = self.parent(path)
            if parent in contents or (parent in listed and is_metadata_name(path[len(parent) :])):
                return True
            path = parent
        return False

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
            if written is None or found.reached_by(written, self):
                del self.disk[key]
                return None
            found.seen = now
        return found


@final
class Reads:
    """Distribution reads through one workspace state: the disk, or a prediction's stores.

    Where the prediction's writes record nothing, each read through its view is the disk's own.
    On the disk a file is opened at its path, which the kernel resolves, and a path is resolved
    only where it lies at or below the root, where a caller asks for its real path, or where a
    file a RECORD lists is a link, so the paths an answer read at or below the root are kept with
    it (`Stores`)."""

    def __init__(
        self, stores: Stores, foresee: lock.ForeseenStores | None, root: str | None
    ) -> None:
        self.view: state_dir_mod.View = lock.view_of(foresee)
        self._stores = stores
        self._published: cache.Published | None = None if foresee is None else foresee.published
        written = () if foresee is None else foresee.view.writes_inside(pathlib.Path("/"))
        # The prediction's writes, where it records any: each read resolves its path through them.
        self._written: _Written | None = (
            _written(os.path.join("/", relpath) for relpath, _ in written) if written else None
        )
        self._root = root
        self._root_prefix = "" if root is None else root.rstrip("/") + "/"
        self._state = dict[tuple[object, ...], _Kept]()
        self._collecting = list[_Paths]()

    def held[T](self, key: tuple[object, ...], compute: Callable[[], T]) -> T:
        """`compute()`, kept for later states by the paths it read (`Stores`)."""
        stores = self._stores
        with stores.lock:
            library = stores.library
            if key in library:
                return cast("T", library[key])
            found = self._state.get(key)
            reached = found is not None
            if found is None:
                found = stores.kept(key)
                if found is not None and self._reached(found):
                    found = None
            if found is not None:
                self._merge(found, reached=reached)
                return cast("T", found.value)
            seen = run_writes.disk_writes()
            paths = _Paths()
            self._collecting.append(paths)
            try:
                value = compute()
            finally:
                self._collecting.pop()
            if not (paths.read or paths.contents or paths.listed):
                library[key] = value
                return value
            kept = _Kept(value, paths, seen, stores)
            reached = paths.reached or self._reached(kept)
            (self._state if reached else stores.disk)[key] = kept
            self._merge(kept, reached=reached)
            return value

    def outside(self, key: tuple[object, ...]) -> bool:
        """Whether the answer kept for `key` read nothing at or below the root."""
        with self._stores.lock:
            return key in self._stores.library

    def _holds(self, key: tuple[object, ...]) -> bool:
        stores = self._stores
        with stores.lock:
            if key in stores.library or key in self._state:
                return True
            found = stores.kept(key)
            return found is not None and not self._reached(found)

    def _reached(self, kept: _Kept) -> bool:
        return self._written is not None and kept.reached_by(self._written, self._stores)

    def _merge(self, kept: _Kept, *, reached: bool) -> None:
        if self._collecting:
            paths = self._collecting[-1]
            paths.read |= kept.read
            paths.contents |= kept.contents
            paths.listed |= kept.listed
            paths.reached = paths.reached or reached

    def _record(self, path: str, *, content: bool = False, listed: bool = False) -> None:
        """Keep `path`, read by the computation under way, where it lies at or below the root."""
        if self._collecting and self._inside(path):
            paths = self._collecting[-1]
            paths.read.add(path)
            if content:
                paths.contents.add(path)
            if listed:
                paths.listed.add(path)

    def _inside(self, path: str) -> bool:
        return self._root is not None and (path == self._root or path.startswith(self._root_prefix))

    def realpath(self, path: str) -> str:
        """`os.path.realpath` of the absolute `path` as this state resolves it: a name at a time
        from the real path of the nearest directory above it kept, one `lstat` for each name,
        and whole (`_resolve`) for a name `realpath` reads specially, or a symbolic link, for
        `realpath` keeps what each link it met earlier in a path resolved to (with `a -> b` and
        `b -> a` side by side, it gives `a` for `a/../b` and `b` for `b`). A loop, not a
        recursion: a path shorter than PATH_MAX bytes can hold some 2,000 names on Linux, twice
        Python's default recursion limit. A path of PATH_MAX characters or more is resolved
        whole and keeps none of its directories, which each hold up to PATH_MAX bytes: kept,
        they would cost the square of its length."""
        if len(path) >= _PATH_MAX:
            return self.held(("realpath", path), functools.partial(self._resolve, path))
        walked = list[str]()
        head = path
        while not self._holds(("realpath", head)):
            parent, name = os.path.split(head)
            if name in _SPECIAL_NAMES:
                break
            walked.append(head)
            head = parent
        found = self.held(("realpath", head), functools.partial(self._resolve, head))
        for below in reversed(walked):
            found = self.held(("realpath", below), functools.partial(self._real_child, below))
        return found

    def _real_child(self, path: str) -> str:
        directory, name = os.path.split(path)
        joined = os.path.join(self.realpath(directory), name)
        return self._resolve(path) if self.islink(joined) else joined

    def _resolve(self, path: str) -> str:
        """`os.path.realpath` of the absolute `path` read through this state's view, as CPython
        3.13's `posixpath.realpath` resolves it: a name at a time, each symbolic link's target
        resolved before the names after it, so a `..` after a link leaves the link's target, as
        the kernel opens it."""
        rest: list[str | None] = list(reversed(path.split("/")))
        count = len(rest)
        real = "/"
        seen = dict[str, str | None]()
        while count:
            name = rest.pop()
            if name is None:
                link = rest.pop()
                assert link is not None, "a resolved link's path comes after its marker"
                seen[link] = real
                continue
            count -= 1
            if name in ("", os.curdir):
                continue
            if name == os.pardir:
                real = real[: real.rindex("/")] or "/"
                continue
            entry = real + name if real == "/" else real + "/" + name
            self._record(entry)
            if self._collecting:
                # A write at or above the directory is at or above its entry too
                self._collecting[-1].read.discard(real)
            try:
                if not stat.S_ISLNK(self.view.lstat(entry).st_mode):
                    real = entry
                    continue
                if entry in seen:
                    # A link already resolved, or a loop of links, which stops at the link
                    real = seen[entry] or entry
                    continue
                target = self.view.readlink(pathlib.Path(entry))
            except OSError:
                real = entry
                continue
            if target.startswith("/"):
                real = "/"
            seen[entry] = None
            rest.extend((entry, None))
            parts = list(reversed(target.split("/")))
            rest.extend(parts)
            count += len(parts)
        return real

    def links(self, path: str) -> tuple[str, tuple[str, ...]]:
        """The real path of the absolute `path` (`realpath`), and its chain of symbolic links:
        `path` with its directory resolved and its last name kept, then the file each link of
        the chain names, joined to the link's directory when relative, its directory resolved
        and its last name kept. The chain ends at a file that is no symbolic link this state can
        read (not a link; missing; unreadable), or after `MAX_LINK_HOPS` links, the most a Linux
        path lookup follows, so a loop of links ends too."""
        return self.held(("links", path), functools.partial(self._links, path))

    def _links(self, path: str) -> tuple[str, tuple[str, ...]]:
        directory, name = os.path.split(path)
        chain = [os.path.join(self.realpath(directory), name)]
        resolved = None
        while len(chain) <= MAX_LINK_HOPS:
            if not self.islink(chain[-1]):
                # With its directory resolved and a name `realpath` takes as it is, the file is
                # the real path.
                if os.path.basename(chain[-1]) not in _SPECIAL_NAMES:
                    resolved = chain[-1]
                break
            try:
                target = self.view.readlink(pathlib.Path(chain[-1]))
            except OSError:
                break
            joined = os.path.join(os.path.dirname(chain[-1]), target)
            chain.append(
                os.path.join(self.realpath(os.path.dirname(joined)), os.path.basename(joined))
            )
        return (self.realpath(path) if resolved is None else resolved), tuple(chain)

    def islink(self, path: str) -> bool:
        """`os.path.islink` of `path`, whose directory is resolved."""
        return self.held(("islink", path), functools.partial(self._is_link, path))

    def _is_link(self, path: str) -> bool:
        self._record(path)
        try:
            return stat.S_ISLNK(self.view.lstat(path).st_mode)
        except (OSError, ValueError):
            return False

    def entries(self, path: str) -> list[tuple[str, int]]:
        """The entries of directory `path` and their types, in name order."""
        resolved = self.realpath(path)
        return self.held(("entries", resolved), functools.partial(self._entries, resolved))

    def _entries(self, resolved: str) -> list[tuple[str, int]]:
        self._record(resolved, content=True)
        return self.view.entries(pathlib.Path(resolved))

    def metadata_entries(self, path: str) -> list[tuple[str, int]]:
        """The entries of directory `path` that are named as metadata directories
        (`is_metadata_name`), and their types, in name order: a write in the directory under
        any other name changes none of them."""
        resolved = self.realpath(path)
        return self.held(
            ("metadata entries", resolved), functools.partial(self._metadata_entries, resolved)
        )

    def _metadata_entries(self, resolved: str) -> list[tuple[str, int]]:
        self._record(resolved, listed=True)
        found = [
            (name, kind)
            for name, kind in self.view.entries(pathlib.Path(resolved))
            if is_metadata_name(name)
        ]
        if self._written is None and self._inside(resolved):
            # A listed directory that is no link is its own real path: a venv inside the root
            # holds hundreds of metadata directories, each read in, and each `lstat` costs.
            for name, kind in found:
                if kind == stat.S_IFDIR:
                    child = os.path.join(resolved, name)
                    self.held(("realpath", child), functools.partial(self._listed, child))
        return found

    def _listed(self, path: str) -> str:
        self._record(path)
        return path

    def isdir(self, path: str) -> bool:
        """`os.path.isdir` of `path`."""
        return self.held(("isdir", path), functools.partial(self._isdir, path))

    def _isdir(self, path: str) -> bool:
        try:
            return stat.S_ISDIR(self.view.stat(pathlib.Path(self.realpath(path))).st_mode)
        except (OSError, ValueError):
            return False

    def _located(self, path: str, *, installed_file: bool = False) -> pathlib.Path:
        """Where a read of `path` opens, kept as its content: through a prediction's writes,
        `path` as they resolve it; on the disk, `path` itself, whose kernel follows each link,
        resolved where it lies at or below the root (`_real_file`), or, for an `installed_file`
        (one a RECORD lists, which an installer may link anywhere), where it is a link."""
        if self._written is not None:
            path = self.realpath(path)
        elif self._inside(path):
            path = self._real_file(path)
        elif installed_file and self.islink(path):
            path = self.realpath(path)
        self._record(path, content=True)
        return pathlib.Path(path)

    def _real_file(self, path: str) -> str:
        """`realpath` of the file `path` on the disk, where the one `lstat` that tells whether the
        file is a link is kept with the read that asks, not as an answer of its own: a venv
        inside the root holds hundreds of metadata files, few of them links. Its directory
        resolved and its name kept where it is no link (or nothing is there); else resolved
        whole, so a write at a link's target reaches the read."""
        directory, name = os.path.split(path)
        if name not in _SPECIAL_NAMES:
            joined = os.path.join(self.realpath(directory), name)
            self._record(joined)
            try:
                if not stat.S_ISLNK(self.view.lstat(joined).st_mode):
                    return joined
            except (OSError, ValueError):
                return joined
        return self.realpath(path)

    def read(self, path: str) -> bytes | OSError | None:
        """The bytes of the file at `path`; None when nothing is there; the error reading met,
        naming `path`, also where a restore leaves a file whose object no store gives."""
        return self.held(("bytes", path), functools.partial(self._read, path))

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
        return self.held(("digest", path), functools.partial(self._digest, path))

    def _digest(self, path: str) -> str | None:
        try:
            at = self._located(path, installed_file=True)
            if self._written is not None and self.view.restored(at) is not None:
                data = workspace.read_bytes(self.view, at, self._published)
                return xxhash.xxh64(data).hexdigest()
            descriptor = self.view.open_regular(at)
        except (OSError, ValueError):
            return None
        hasher = xxhash.xxh64()
        try:
            while chunk := os.read(descriptor, _CHUNK_SIZE):
                hasher.update(chunk)
        except OSError:
            return None
        finally:
            os.close(descriptor)
        return hasher.hexdigest()


def _detached(error: OSError, path: str) -> OSError:
    """`error`'s number and words, naming `path`, without the frames that raised it, which an
    answer kept for the process would hold, the prediction's stores in them, until `forget`."""
    found = OSError(*error.args)
    found.filename = path
    return found
