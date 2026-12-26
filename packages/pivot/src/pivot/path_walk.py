import errno
import sys

# A child interpreter loads this module from its file before it imports filesystem modules, so it
# imports only the built-in `errno` and the already-held `sys`; importing typing would change
# what the child measures. Read as a static condition by the type checkers.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from collections.abc import Callable

_os = sys.modules["_frozen_importlib_external"]._os
# Linux's MAXSYMLINKS, the number of links one lookup follows before it fails with ELOOP.
_MAX_LINKS = 40
# The file type bits of `st_mode` (`stat.S_IFMT` and its types), here because a child cannot import
# `stat`; the import overlay and a child's records take them, `parent` and `join` from this module.
S_IFMT = 0o170000
S_IFDIR = 0o040000
S_IFREG = 0o100000
S_IFLNK = 0o120000


class PathResolution:
    """The resolved path and separate errors of a lookup and an open that makes its entry."""

    __slots__: tuple[str, ...] = ("path", "removed", "reached", "made", "touched", "looked")

    path: str
    removed: bool
    reached: bool
    made: int | None
    touched: bool
    looked: int | None

    def __init__(
        self,
        path: str,
        removed: bool,
        reached: bool,
        made: int | None,
        touched: bool,
        looked: int | None,
    ) -> None:
        self.path = path
        self.removed = removed
        self.reached = reached
        self.made = made
        self.touched = touched
        self.looked = looked


class _PathLink:
    """A link below its target's parts on the stack, with the preceding link count."""

    __slots__: tuple[str, ...] = ("path", "links")

    path: str
    links: int

    def __init__(self, path: str, links: int) -> None:
        self.path = path
        self.links = links


def parent(path: str) -> str:
    """The directory of the absolute path `path`; `/` for `/` itself."""
    return path[: path.rfind("/")] or "/"


def join(directory: str, name: str) -> str:
    return directory + name if directory.endswith("/") else directory + "/" + name


def lies_in(path: str, directory: str) -> bool:
    """Whether `path` is the normalised absolute path `directory` or lies below it, as
    `pathlib.PurePosixPath(path).is_relative_to(directory)` decides for the text of a pure path or
    for an absolute path whose directory is normalised and whose last name is any: `/` holds every
    absolute path but one whose anchor is `//`, which `pathlib` keeps apart."""
    if directory == "/":
        return path.startswith("/") and not path.startswith("//")
    return path == directory or path.startswith(directory + "/")


def resolve_path(
    path: str,
    whole: bool,
    entry: "Callable[[str], tuple[int | None, bool, bool]]",
    link: "Callable[[str], str]",
    searchable: "Callable[[str], tuple[bool, bool]]",
    walked: "Callable[[str], None] | None" = None,
) -> PathResolution:
    """Python 3.13's realpath walk, with each component and search permission read by the caller."""
    current = "/" if path.startswith("/") else _os.getcwd()
    rest = list[str | _PathLink](reversed(path.split("/")))
    parts = len(rest)
    names = parts - rest.count("")
    seen = dict[str, str | None]()
    inside = dict[str, int]()
    links = 0
    looked: int | None = None
    removed = False
    made: int | None = None
    touched = False
    while parts and (whole or looked is None or made is None):
        part = rest.pop()
        if isinstance(part, _PathLink):
            seen[part.path] = current
            inside[part.path] = links - part.links
            continue
        parts -= 1
        if not part:
            continue
        names -= 1
        last = not names
        if part in (".", ".."):
            can_search, projected = searchable(current)
            touched = touched or projected
            if not (looked and made) and not can_search:
                looked, made = looked or errno.EACCES, made or errno.EACCES
            elif last:
                made = made or errno.EISDIR
            if part == "..":
                current = parent(current)
            continue
        candidate = join(current, part)
        gone = False
        try:
            mode, gone, projected = entry(candidate)
            touched = touched or projected
        except FileNotFoundError:
            mode = None
        except OSError as error:
            looked, made = looked or error.errno, made or error.errno
            current = candidate
            continue
        # A trailing slash writes the last name as a directory, which O_CREAT refuses.
        as_dir = last and parts > 0
        if as_dir:
            made = made or errno.EISDIR
        if walked is not None and mode is not None:
            walked(candidate)
        if mode is None:
            if looked is None:
                looked, removed = errno.ENOENT, gone
            if not last:
                made = made or errno.ENOENT
            current = candidate
        elif mode & S_IFMT != S_IFLNK:
            if mode & S_IFMT != S_IFDIR:
                if not last or as_dir:
                    looked = looked or errno.ENOTDIR
                if not last:
                    made = made or errno.ENOTDIR
            current = candidate
        elif candidate in seen:
            # realpath reuses a completed link; inside its own resolution the kernel loops.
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
                target = link(candidate)
            except OSError as error:
                looked, made = looked or error.errno, made or error.errno
                current = candidate
                continue
            if target.startswith("/"):
                current = "/"
            seen[candidate] = None
            rest.append(_PathLink(candidate, links - 1))
            body = target.split("/")
            rest.extend(reversed(body))
            parts += len(body)
            names += len(body) - body.count("")
    return PathResolution(current, removed, looked is None, made, touched, looked)
