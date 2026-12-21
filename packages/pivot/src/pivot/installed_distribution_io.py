from __future__ import annotations

import functools
import os
import pathlib
import stat
from typing import TYPE_CHECKING, cast, final

import xxhash

from pivot import exceptions, project, view_finder
from pivot.storage import workspace

if TYPE_CHECKING:
    from collections.abc import Callable

    from pivot import restored_load
    from pivot import state_dir as state_dir_mod
    from pivot.storage import lock

# Linux's limit on symbolic links one path lookup follows (MAXSYMLINKS).
MAX_LINK_HOPS = 40

# How much of a file is read at a time to hash it.
_CHUNK_SIZE = 1024 * 1024


@final
class Reads:
    """Distribution reads through one workspace state: the disk, or a prediction's stores.

    A result whose reads all lie outside the project root goes in `library`, which the caller
    shares across states until it forgets it; any other result stays with this state, since a
    restore, removal or run write at or below the root can change it."""

    def __init__(
        self,
        foresee: lock.ForeseenStores | None,
        root: pathlib.Path | None,
        library: dict[object, object],
    ) -> None:
        self.foresee: lock.ForeseenStores | None = foresee
        self.view: state_dir_mod.View = workspace.DISK if foresee is None else foresee.view
        self.library: dict[object, object] = library
        self._root: str | None = None if root is None else os.fspath(root)
        self._state = dict[object, object]()
        self._workspace_reads: int = 0
        self._backend: view_finder.ViewBackend = view_finder.ViewBackend(foresee)
        self._overlay: restored_load.Overlay = view_finder.overlay(foresee, self._seen)

    def held[T](self, key: object, compute: Callable[[], T]) -> T:
        """`compute()`, kept in `library` when it read nothing at or below the root, else for
        this state alone."""
        if key in self.library:
            return cast("T", self.library[key])
        if key in self._state:
            self._workspace_reads += 1
            return cast("T", self._state[key])
        before = self._workspace_reads
        found = compute()
        (self.library if self._workspace_reads == before else self._state)[key] = found
        return found

    def _inside(self, path: str) -> None:
        root = self._root
        if root is not None and (path == root or path.startswith(root.rstrip("/") + "/")):
            self._workspace_reads += 1

    def _seen(self, op: str, path: str, answer: object) -> None:
        del op, answer
        self._inside(path)

    def realpath(self, path: str) -> str:
        """`os.path.realpath` of the absolute `path` as this state resolves it."""
        return self.held(("realpath", path), functools.partial(self._overlay.realpath, path))

    def islink(self, path: str) -> bool:
        """`os.path.islink` of `path`, whose directory is resolved."""
        return self.held(("islink", path), functools.partial(self._is_link, path))

    def _is_link(self, path: str) -> bool:
        self._inside(path)
        try:
            mode = self._backend.entry(path)[0]
        except (OSError, ValueError):
            return False
        return mode is not None and stat.S_ISLNK(mode)

    def entries(self, path: str) -> list[tuple[str, int]]:
        """The entries of directory `path` and their types, in the order the disk lists them."""
        resolved = self.realpath(path)
        return self.held(("entries", resolved), functools.partial(self._entries, resolved))

    def _entries(self, resolved: str) -> list[tuple[str, int]]:
        self._inside(resolved)
        return self.view.entries(pathlib.Path(resolved), sort=False)

    def isdir(self, path: str) -> bool:
        """`os.path.isdir` of `path`."""
        return self.held(("isdir", path), functools.partial(self._isdir, path))

    def _isdir(self, path: str) -> bool:
        resolved = self.realpath(path)
        self._inside(resolved)
        try:
            return stat.S_ISDIR(self.view.stat(pathlib.Path(resolved)).st_mode)
        except (OSError, ValueError):
            return False

    def read(self, path: str) -> bytes | OSError | None:
        """The bytes of the file at `path`; None when nothing is there; the error reading met,
        naming `path`, also where a restore leaves a file whose object no store gives."""
        return self.held(("bytes", path), functools.partial(self._read, path))

    def _read(self, path: str) -> bytes | OSError | None:
        resolved = pathlib.Path(self.realpath(path))
        self._inside(str(resolved))
        published = None if self.foresee is None else self.foresee.published
        try:
            return workspace.read_bytes(self.view, resolved, published)
        except FileNotFoundError as error:
            restored = self.view.restored(resolved)
            if restored is None or restored.file() is None:
                return None
            error.filename = path
            return error
        except OSError as error:
            error.filename = path
            return error

    def digest(self, path: str) -> str | None:
        """The xxh64 hex of the regular file at `path`; None for any path or read error, and
        for an entry that is no regular file (a FIFO is never opened)."""
        return self.held(("digest", path), functools.partial(self._digest, path))

    def _digest(self, path: str) -> str | None:
        try:
            resolved = self.realpath(path)
        except (OSError, ValueError):
            return None
        self._inside(resolved)
        at = pathlib.Path(resolved)
        try:
            if not stat.S_ISREG(self.view.stat(at).st_mode):
                return None
            if self.foresee is not None and self.view.restored(at) is not None:
                data = workspace.read_bytes(self.view, at, self.foresee.published)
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

    def chain(self, file: str) -> tuple[str, ...]:
        """`file`, whose directory is resolved, then each file its chain of symbolic links names,
        each with its directory resolved, as `installed_distributions.link_chain` follows them."""
        chain = [file]
        while len(chain) <= MAX_LINK_HOPS:
            self._inside(chain[-1])
            try:
                target = self._backend.link(chain[-1])
            except OSError:
                break
            joined = os.path.join(os.path.dirname(chain[-1]), target)
            chain.append(
                os.path.join(self.realpath(os.path.dirname(joined)), os.path.basename(joined))
            )
        return tuple(chain)


def project_root() -> pathlib.Path | None:
    """The active project's root; a library caller with no project has none."""
    try:
        return project.get_project_root()
    except exceptions.ProjectNotInitializedError:
        return None
