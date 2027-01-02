"""Which paths are the project's concern."""

from __future__ import annotations

import errno
import functools
import hashlib
import importlib.machinery
import os
import posix
import re
import stat
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from stat import S_ISDIR
from typing import Any

_SYSTEM = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/var/cache",
)
# The directories into which libraries are installed, wherever these lie
_OF_LIBRARIES = tuple(os.path.join(os.sep, name, "") for name in ("site-packages", "dist-packages"))
_OF_TOOLS = *_OF_LIBRARIES, "/node_modules/"
COMPILED = tuple(importlib.machinery.EXTENSION_SUFFIXES)
# In the order in which Python tries them.
_OF_MODULES = (*COMPILED, *importlib.machinery.SOURCE_SUFFIXES, ".pyc")
_LIKE_PYTHONS = frozenset(
    name + suffix for name in sys.stdlib_module_names for suffix in ("", *_OF_MODULES)
)
PACKAGES = "importlib.metadata"
"""The name under which a look for the installed packages is noted, in place of a module's."""
_OF_A_PACKAGE = re.compile(r"\.(dist-info|egg-info|egg-link|egg)$", re.IGNORECASE)


type _Look = tuple[str, str]


class _Told:
    """What tells the library of a look that is the package's own, or of which it tells itself: the
    library notes each other one of the interpreter, wherever its code lies. Nothing without it."""

    look: Callable[..., Any] = staticmethod(lambda look, *args, **named: look(*args, **named))
    is_listening = False


told = _Told()


def is_told[**P, T](look: Callable[P, T]) -> Callable[P, T]:
    """Only for one look by a function in C, so that nothing else can look meanwhile."""

    @functools.wraps(look)
    def own_look(*args: P.args, **named: P.kwargs) -> T:
        if not told.is_listening:
            return look(*args, **named)
        return told.look(look, *args, **named)

    return own_look


stat_of = is_told(posix.stat)
may = is_told(posix.access)
link_of = is_told(posix.readlink)
stat_of_entry = is_told(posix.DirEntry.stat)
is_dir, is_file = is_told(posix.DirEntry.is_dir), is_told(posix.DirEntry.is_file)
is_link = is_told(posix.DirEntry.is_symlink)


@functools.lru_cache(maxsize=1024)
def _real(path: str) -> str:
    """Each process asks this again and again for the directories of the system."""
    return os.path.realpath(path)


def of_python() -> tuple[str, ...]:
    """Where this Python is installed, by each path under which it looks for its own files.

    `uv` starts Python through a link that leads to the newest patch release, and Python then looks
    beside that link for some of its files. `sys.base_prefix` names where the link leads. Another
    link to the program, as in a person's `~/bin`, makes nothing beside it a part of Python.
    """
    program = getattr(sys, "_base_executable", None) or sys.executable or ""
    started_in = os.path.dirname(os.path.dirname(program))
    if started_in and _real(started_in) == _real(sys.base_prefix):
        return sys.prefix, sys.base_prefix, started_in
    return sys.prefix, sys.base_prefix


def _standard_library() -> tuple[str, ...]:
    """What the code of Python's own library begins with. Its C modules can lie beside the link."""
    own = os.path.join(os.path.dirname(os.__file__), "")
    below = os.path.relpath(own, sys.base_prefix)
    beside = (os.path.join(place, below, "") for place in of_python()[2:])
    return ("<frozen ", *dict.fromkeys((own, *beside)))


STANDARD_LIBRARY = _standard_library()


class Places:
    """What is installed, and what the host keeps for itself. The rest counts.

    A project can lie inside a directory of the system, as `/usr/src/app` does in many containers.
    Below the root only what is installed below the root is left out.
    """

    def __init__(self, root: str, own: Iterable[str], entries: Iterable[str]) -> None:
        """`entries` has the places from which modules are imported."""
        self.root = root.rstrip("/") + "/"
        self.own = tuple(os.path.join(path, "") for path in own)
        found = dict.fromkeys(
            os.path.join(place, "")
            for path in (*_SYSTEM, *of_python(), *self.own)
            for place in (path, _real(path))
        )
        roots = self.root, os.path.join(os.path.realpath(root), "")
        for entry in entries:
            path, leads_to = (os.path.join(one, "") for one in (entry, _real(entry)))
            ways = [(one, root) for one in (path, leads_to) for root in roots]
            if not any(one.startswith(root) or root.startswith(one) for one, root in ways):
                found[path] = None
        self._installed = tuple(found)
        self._below = tuple(place for place in found if place.startswith(self.root))

    def is_installed(self, path: str) -> bool:
        if path.startswith(self.root):
            return path.startswith(self._below)
        return path.startswith(self._installed)

    def installed_from_root(self) -> tuple[str, ...]:
        """The root, and then what `is_installed` compares with, each with a slash at its end."""
        return (self.root, *self._installed)

    def is_above(self, path: str) -> bool:
        """Whether the root lies in this directory."""
        whole_path = path.rstrip("/") + "/"
        return whole_path != self.root and self.root.startswith(whole_path)

    def is_of_tool(self, path: str) -> bool:
        """Whether code at this path is an installed tool's or library's, which asks for the same
        variables whoever uses it. Outside of the project that is also what lies beside the places
        of `PATH`, as `~/.local/lib/tool/run.sh` does where `~/.local/bin` is one."""
        if self.is_installed(path) or any(name in path for name in _OF_TOOLS):
            return True
        return not path.startswith(self.root) and path.startswith(self._beside_programs)

    @functools.cached_property
    def _beside_programs(self) -> tuple[str, ...]:
        found = list[str]()
        places = os.fsdecode(posix.environ.get(b"PATH", b"")).split(os.pathsep)
        for folder in filter(os.path.isabs, places):
            above, name = os.path.split(folder.rstrip("/"))
            above = os.path.join(above, "")
            is_of_one_tool = name in {"bin", "sbin"} and not self.root.startswith(above)
            found.append(above if is_of_one_tool else os.path.join(folder, ""))
        return tuple(found)

    def is_own(self, path: str) -> bool:
        return path.startswith(self.own)

    def short(self, path: str) -> str:
        """The path from the root, where it lies below it."""
        if path.startswith(self.root):
            return path[len(self.root) :]
        return "." if path + "/" == self.root else path


def is_of_library(file: str) -> bool:
    """Whether the file lies where libraries are installed, whatever place that is: `pip install
    --user` has one of its own, and `PYTHONPATH` or a `.pth` file can name others. A link in there
    that leads out of it, as to a library that somebody works on, is none."""
    leads_to = _real(file)
    return any(name in leads_to for name in _OF_LIBRARIES)


def answer_of_names(names: Mapping[str, str]) -> str:
    """What the engine answers to `dir` for a directory with these names, each with its kind."""
    kinds = {kind: _part(kind.encode()) for kind in set(names.values())}
    found = sorted([(os.fsencode(name), kind) for name, kind in names.items()])
    return hashlib.sha256(b"".join([_part(name) + kinds[kind] for name, kind in found])).hexdigest()


def _part(text: bytes) -> bytes:
    return len(text).to_bytes(8, "little") + text


_KINDS = (
    *((stat.S_ISCHR, "character device"), (stat.S_ISBLK, "block device")),
    *((stat.S_ISFIFO, "pipe"), (stat.S_ISSOCK, "socket")),
)


def kind_of(entry: os.DirEntry[Any]) -> str:
    """In the words of the engine. For most it takes no look at the disk."""
    if is_link(entry):
        return "link"
    if is_dir(entry, follow_symlinks=False):
        return "directory"
    if is_file(entry, follow_symlinks=False):
        return "file"
    mode = stat_of_entry(entry, follow_symlinks=False).st_mode
    return next((kind for is_it, kind in _KINDS if is_it(mode)), "file")


def places(root: str, own: Iterable[str] = ()) -> Places:
    given = (entry for entry in sys.path if entry and isinstance(entry, str))
    entries = tuple(map(os.path.abspath, given))
    return _places(root, tuple(own), entries)


# It is the same for each stage of a process, and to find it takes longer than all else at a begin.
_places = functools.lru_cache(maxsize=4)(Places)


# What leads to a file or directory that a process has open.
_OPEN = re.compile(
    r"/(?:proc/(?:self|thread-self|\d+)(?:/task/\d+)?/(?:fd/\d+|cwd|root)"
    r"|dev/(?:fd/\d+|stdin|stdout|stderr))(?=/|$)"
)


def whole(path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> str:
    """The path from the top of the file system, and not by way of what a process has open: where
    that leads is known only now."""
    name = path if type(path) is str else os.fsdecode(path)
    if name[:1] != "/":
        try:
            name = f"{posix.getcwd()}/{name}"
        except OSError:  # the directory was deleted, and nothing can be there
            return name
    while name.startswith(("/proc/", "/dev/")) and (found := _OPEN.match(name)):
        try:
            to = link_of(found[0])
        except OSError:
            break
        if to[:1] != "/" or to.endswith(" (deleted)"):  # a pipe, or a file without a name
            break
        name = f"{to.rstrip('/')}{name[found.end() :]}" or "/"
    return normal(name)


def normal(path: str) -> str:
    """The same path without `.`, `..` and double slashes."""
    if "/.." in path and not _is_plain(path):
        return path
    if "/." in path or "//" in path or path[-1:] == "/":
        return os.path.normpath(path)
    return path


def goes_through(path: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> bool:
    """Whether the kernel goes through a link at this path, whatever the call: the name ends so."""
    return os.fsdecode(path).endswith(("/", "/."))


def _is_plain(path: str) -> bool:
    """Whether each `..` in it leads back to where the text says. The parent of a link is where the
    link points, and there is none of what is not there."""
    before = "/"
    for part in path.split("/"):
        if part == "..":
            try:
                link_of(before)
            except OSError as error:
                if error.errno != errno.EINVAL:
                    return False
            else:
                return False
        before = os.path.normpath(f"{before}/{part}")
    return True


def on_path(program: str) -> str | None:
    """The file that `PATH` gives for this name."""
    for place in posix.environ.get(b"PATH", b"").split(b":"):
        path = os.fsdecode(os.path.join(place, os.fsencode(program)))
        if may(path, os.X_OK) and not os.path.isdir(path):
            return path
    return None


def names_of_modules(looks: Iterable[_Look]) -> Iterator[tuple[_Look, str]]:
    """What Python looks for in a directory for a module, each given as the directory and its whole
    name: the names, up to the one where it is. None for a module of Python itself."""
    names = functools.cache(_names)
    for look in [*looks]:  # another thread can still put one more there
        folder, module = look
        if module in sys.stdlib_module_names:
            continue
        name = module.rpartition(".")[2]
        yield look, name
        if (
            name in names(folder)
            and (found := there(f"{folder}/{name}"))
            and S_ISDIR(found.st_mode)
        ):
            inside = names(f"{folder}/{name}")
            forms = _forms("__init__", inside)
            yield from ((look, f"{name}/{form}") for form in forms)
            if forms[-1] in inside:
                continue
        yield from ((look, form) for form in _forms(name, names(folder)))


def modules_like_pythons(folder: str) -> list[str]:
    """The names in this directory that stand for a module with the name of one of Python's own,
    such as `json.py`: a Python that looks there first takes that one. And those that say which
    package is installed there, which `importlib.metadata` looks for in the same places."""
    names = _names(folder)
    like = {name for name in names & _LIKE_PYTHONS if "." in name or _is_package(folder, name)}
    return sorted({*like, *filter(_OF_A_PACKAGE.search, names)})


def _is_package(folder: str, name: str) -> bool:
    """Not where it holds no code of its own: such a one never goes before another of the name."""
    return any(there(f"{folder}/{name}/__init__{suffix}") for suffix in _OF_MODULES)


def _forms(name: str, names: frozenset[str]) -> list[str]:
    """The names of a file with this module, up to the one that is there."""
    forms = [name + suffix for suffix in _OF_MODULES]
    at = next((at for at, form in enumerate(forms) if form in names), len(forms))
    return forms[: at + 1]


def _names(folder: str) -> frozenset[str]:
    try:
        return frozenset(posix.listdir(folder))
    except OSError:
        return frozenset()


def folder_of(path: str) -> str:
    return path.rpartition("/")[0] or "/"


MOST_LINKS = 40  # by way of which a path can lead, as for the kernel


def behind_links(path: str) -> Iterator[str]:
    """Where the link at this path leads, where a link there leads, and so on. What a look finds at
    the path changes with each of them."""
    for _ in range(MOST_LINKS):
        try:
            to = link_of(path)
        except (OSError, ValueError):
            return
        path = normal(os.path.join(os.path.dirname(path), to))
        yield path


def there(path: str, *, follow: bool = True) -> os.stat_result | None:
    """What is at the path. Nobody is told of this look."""
    try:
        return stat_of(path, follow_symlinks=follow)
    except (OSError, ValueError):
        return None
