"""What Python itself does in this process: files, directories, looks at a path, variables.

Python tells each file that it opens and each directory that it lists (its audit events). It does
not tell who asks what is at a path, or for a variable, so `os.stat` and its like and `os.environ`
get a function of ours before their own, and `os.scandir` gives entries of ours.
"""

from __future__ import annotations

import atexit
import collections
import _collections_abc
import builtins
import functools
import glob
import importlib._bootstrap
import importlib._bootstrap_external
import importlib.machinery
import itertools
import opcode
import operator
import os
import pathlib
import stat
import subprocess  # noqa: F401  # before `_posixsubprocess` gets a function of ours
import sys
import tempfile
import threading
import types
from collections.abc import Callable, Collection, Iterator, Sequence
from typing import Any, Protocol

import incremental_watch._c_code as _c_code
import incremental_watch._places as _places
import incremental_watch._texts as _texts
from incremental_watch._places import (
    PACKAGES,
    STANDARD_LIBRARY,
    Places,
    behind_links,
    folder_of,
    goes_through,
    is_of_library,
    is_told,
    link_of,
    normal,
    there,
    told as _told,
    whole,
)

_PATHS = (str, bytes, os.PathLike)
_names_of = is_told(os.listdir)
_WRITES = os.O_WRONLY | os.O_RDWR
_ANEW = os.O_TRUNC | os.O_EXCL
_MAKES = os.O_CREAT | os.O_TRUNC
RIGHTS = {"read": os.R_OK, "write": os.W_OK, "run": os.X_OK}
IMPORTS = "<frozen importlib"
# Python's own `importlib.metadata`, and the package that came before it.
_OF_PACKAGES = ("/importlib/metadata/__init__.py", "/importlib_metadata/__init__.py")
_SOURCES = (".py", ".pyc", ".so")
_IMPORT_NAME = opcode.opmap["IMPORT_NAME"]
_MESSAGES = ("/warnings.py", "/traceback.py")
_OF_LINES = ("/inspect.py", "/traceback.py")
_LOGGING = os.path.join(os.path.dirname(os.__file__), "logging", "")
_OF_PATHS = (
    *(os.path.dirname(pathlib.__file__), glob.__file__),
    *("<frozen genericpath>", "<frozen posixpath>"),
)
_OF_VARIABLES = {
    "<frozen os>",
    "<frozen _collections_abc>",
    os.__file__,
    _collections_abc.__file__,
}
_ASKS_ALL = {"stat", "lstat", "getsize", "getmtime", "getatime", "getctime"}
_STARTS = {
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.exec",
    "os.fork",
    "os.forkpty",
    "pty.spawn",
}
_Entry = os.DirEntry
# Python's own classes that took functions from `os` when they were made.
_TOOK = [kind for kind in vars(glob).values() if isinstance(kind, type)]
# These fail where nothing is there. With the place in what Python tells of the open directory.
_OF_WHAT_IS_THERE = {
    **{"os.chmod": 2, "os.chown": 3, "os.utime": 3, "os.chdir": 0},
    **dict.fromkeys(("os.getxattr", "os.setxattr", "os.listxattr", "os.removexattr"), 0),
}
_HEARD = {
    *_STARTS,
    *_OF_WHAT_IS_THERE,
    *("open", "os.listdir", "os.scandir", "os.mkdir", "os.rename", "os.link", "os.symlink"),
    *("os.remove", "os.rmdir", "os.truncate"),
    *("import", "ctypes.dlopen", "sqlite3.connect", "socket.connect", "sys._getframe"),
}


Name = str | bytes | os.DirEntry[str] | os.DirEntry[bytes]


class Listener(Protocol):
    """Who is told. Each path is absolute."""

    hears_all: bool
    """Whether it hears imports and what the host's own code uses too."""

    def read(self, path: str) -> None: ...
    def read_if_filled(self, path: str) -> None:
        """Who reads it gives the same where nothing is there and where the file has nothing in it."""

    def load(self, path: str) -> None: ...
    def write(
        self, path: str, *, anew: bool, source: str | None = None, through: str | None = None
    ) -> None:
        """`anew`: what was there goes. `source`: the file of a rename or link that gives the path
        its content. `through`: the link that leads to the path, as far as anybody knows before the
        open. Told before the change, so what is there is what was."""

    def append(self, path: str, *, is_log: bool, through: str | None = None) -> None:
        """It writes at the end of the file and can't read it. `is_log` is for one of `logging`."""

    def hand_on(self, path: str) -> None:
        """What is in the file goes on under another name."""

    def linked(self, source: str, made: str) -> None:
        """From now on these are two names of one file."""

    def list(self, path: str) -> None: ...
    def host_lists(self, path: str) -> None:
        """The host asked, as one of its loaders does: the stage can have got the names from it."""

    def gave(self, path: str, names: Sequence[Name] | None) -> None:
        """What the list gave of which `list` told last. Nobody says it where a program or C code
        lists, or where somebody took the function before it was heard."""

    def ask(self, path: str, *, is_link: bool = False) -> None:
        """`is_link`: it asks for the symbolic link itself, and not for what that leads to."""

    def opens_directory(self, path: str) -> None:
        """Which reads nothing in it: who lists it then is told too."""

    def looks_in(self, folder: str) -> bool:
        """Whether a look for a module in this directory can count."""

    def c_code(self, owner: str) -> None:
        """The process loads C code of this package, or this shared library."""

    def look_for(self, folder: str, module: str, names: Collection[str] | None = None) -> None:
        """`names` are those in the directory, where somebody knows them."""

    def forgets_places(self) -> None:
        """Somebody, the host too, is about to tell the import system to forget where it found no
        place for modules: what `places_nowhere` gives now is known only until then."""

    def found(self, path: str, what: int) -> None:
        """What a look found at a path of which `read` or `ask` told: `NOTHING`, `SOMETHING`, a
        `DIRECTORY`, a `FILE`, or the number of its inode."""

    def is_from_here(self) -> None:
        """The path that it is told next was given from the working directory. Only for one that
        hears all."""

    def make(self, path: str) -> None: ...
    def makes_place(self, path: str) -> None:
        """It was the host that made this directory, for an output of the stage."""

    @property
    def folders(self) -> Collection[str]:
        """The directories that the stage made, for `has_made`. Where there are none nobody asks."""
        ...

    def has_made(self, path: str) -> bool:
        """Whether this is a directory that the stage made, and did not remove. What it asks of one
        need not be told. For a load the same holds for all that lies outside of the project."""
        ...

    def is_of_host(self, path: str) -> bool:
        """Whether this lies where the host keeps its own. That it changes there is told, and
        neither what the change needs nor who makes it."""
        ...

    def makes_inside(self, path: str) -> bool:
        """Of a file that is not there: whether it goes into a directory that the stage made, and
        nothing but that it makes it is to be told. Then it is told with that."""

    def may(self, path: str, right: str) -> None:
        """The stage finds out whether it may do that, by a look or since it does it: one of
        `RIGHTS`, with what is at the path. For a directory `write` is to change the names in it."""

    def may_write(self, path: str) -> None:
        """The stage opens this file to write, and it is there. Were it not, that would make it."""

    def sets_rights(self, path: str) -> None: ...
    def attributes(self) -> None:
        """The path that it was told last is one whose extended attributes somebody asks or sets."""

    def remove(self, path: str) -> None: ...
    def variable(self, name: str, *, by_project: bool) -> None: ...
    def set_variable(self, name: str) -> None: ...
    def imports(self) -> None:
        """The import of a module begins, before anybody looks where it is."""

    def imported(self, module: str) -> None:
        """The import of this module is over: what it holds now, its own code gave it."""

    def named(self, name: str) -> None: ...
    def gives(self, names: set[str]) -> None:
        """To a program that it is about to start: the variables that have another value there."""

    def search(self, program: str) -> None: ...
    def all_variables(self) -> None: ...
    def start(self, program: str) -> None: ...
    def network(self, address: object) -> None: ...
    def line_number(self) -> None: ...
    def unread(self, program: str, why: str) -> None: ...
    def failed(self, error: Exception) -> None: ...


class _Here(threading.local):
    is_quiet = False
    folder: int | None = None  # the open directory from which it opens a path
    lists: str | None = None  # the directory of which it told `Listener.list` last


listener: Listener | None = None
# From the end of a stage until the next one is heard: who hears what the other threads do, and which
# thread is the host's.
of_others: tuple[Listener, int] | None = None
own: tuple[str, ...] = ()
places: Places | None = None  # of the project whose stages run here
_libraries: tuple[str, ...] = ()
# The names that `os.environ` gave to somebody who went through all of them.
_passed: dict[int, str | bytes] = {}
_is_installed = False
_here = _Here()
_looks: dict[str, Callable[..., Any]] = {}
_earlier_looks = collections.defaultdict[str, list[Callable[..., Any]]](list)
_LOOKS = ("stat", "lstat", "access", "readlink", "statvfs", "pathconf")
_kind_of_environment = type(os.environ)
_import_system: Any = importlib._bootstrap_external
_FINDS = importlib.machinery.FileFinder.find_spec.__code__
_path_time: Callable[[str], os.stat_result] | None = None
NOTHING, SOMETHING, DIRECTORY, FILE = 0, -1, -2, -3
FORKED = "a process that it forked"
"""The program that such a process is, in words for the user."""
_OF_LOADERS = {"create_module", "exec_module", "load_module", "get_code", "get_source", "get_data"}
# What SQLite reads with a database, and Python does not announce: the changes that a program made and
# did not put into the database yet, and what it takes back of a change that was not done. Whether
# they are there or not, since a program can leave one at any time and the database stays as it was.
# The file with `-shm` is only an index of the first, and readers write into it.
_BESIDE_A_DATABASE = "-wal", "-journal"
KEEPS_COUNT = "resource_tracker import main"  # in the command of such a process


def install(host: tuple[str, ...]) -> None:
    """Puts everything in its place, once in a process. `host` is where the host's own code lies:
    what that asks is not told."""
    global own, _libraries, _is_installed
    own = host
    installed = os.path.dirname(__file__), *_places.of_python(), "/usr"
    _libraries = (*host, *(os.path.join(path, "") for path in installed))
    if _is_installed:
        return
    _is_installed = True
    _hear_events()
    for name in _LOOKS:
        _put_before(name)
    _put_before_open()
    _put_before_starts()
    _put_before_entries()
    _put_before_names()
    _put_before_modules()
    _put_before_forgetting()
    _put_before_ends_of_imports()
    _put_before_variables()
    # With all it needs, since the names of this module can be gone by then
    atexit.register(
        _imports_take_no_lock_as_python_ends,
        importlib._bootstrap,
        sys.is_finalizing,
        types.SimpleNamespace,
    )


def _hear_events() -> None:
    """A hook of `sys.addaudithook` is called for each event of Python, also for each `id()`. The
    module of the engine calls it for these alone, in a process that has it, as the host that loads
    a project does. A process of stages gets it from nobody: each stage would use its file."""
    module = sys.modules.get("incremental_python")
    if hear_events := getattr(module, "hear_events", None):
        hear_events(_hear, _HEARD)
    else:
        sys.addaudithook(_hear)


def put_back() -> None:
    """A program can put a function of its own in place of one of these, or take one away that was
    there first, between two loads. What stands there now stays, and is heard from now on."""
    for name in _LOOKS:
        if (there_now := getattr(os, name)) is _looks[name]:
            continue
        # One of an earlier time is heard as it is. Else each load would put one more around it.
        if any(one is there_now for one in _earlier_looks[name]):
            _looks[name] = there_now
        else:
            _put_before(name)


def listening() -> Listener | None:
    """Who is told what this thread does now."""
    # Each is taken once: a stage can begin or end in between. It sets the one before it clears the
    # other.
    told = listener
    if (others := of_others) is None:
        told = listener if told is None else told
    elif others[1] != threading.get_ident():
        told = others[0]
    # First whether anybody is told: when Python has ended, no other name here is there.
    return None if told is None or _here.is_quiet else told


_PASSED_ON = (*STANDARD_LIBRARY, listening.__code__.co_filename)
_MANAGERS = os.path.join("", "multiprocessing", "managers.py")


class quiet:
    """What this thread does in it is the watch's own, or the host's. The other threads are heard."""

    _before = False

    def __enter__(self) -> None:
        self._before, _here.is_quiet = _here.is_quiet, True

    def __exit__(self, *_: object) -> None:
        _here.is_quiet = self._before


def forget() -> None:
    """A stage begins: what an earlier one went through is no longer known."""
    _passed.clear()


def caller(depth: int) -> types.FrameType:
    """The frame that is so many calls above the one that asks. Python tells each hook of this
    question too, and here it is not the project that asks it."""
    before, _here.is_quiet = _here.is_quiet, True
    try:
        return sys._getframe(depth + 1)
    finally:
        _here.is_quiet = before


def _asker(depth: int = 2) -> str:
    """The file of the code that asks, without Python's own library and what stands before it."""
    frame: types.FrameType | None = caller(depth)
    is_proxy = False
    while frame is not None:
        code = frame.f_code  # once for each: Python tells its hooks of every look at it
        name = code.co_filename
        if not is_proxy and not name.startswith(_PASSED_ON):
            return name
        # Python makes the methods of a proxy out of a text, and each of them calls only this.
        is_proxy = code.co_name == "_callmethod" and name.endswith(_MANAGERS)
        frame = frame.f_back
    return ""


def _is_of_managers(frame: types.FrameType, *names: str) -> bool:
    code = frame.f_code
    return code.co_name in names and code.co_filename.endswith(_MANAGERS)


def _is_a_count() -> bool:
    """A proxy of `multiprocessing` tells its manager that it is there or gone, and gets no answer.
    Python can throw one away at any moment, also one of the host's while a stage runs."""
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename.startswith(STANDARD_LIBRARY):
        if _is_of_managers(frame, "_incref", "_decref"):
            return True
        frame = frame.f_back
    return False


def behind(frame: types.FrameType) -> types.FrameType | None:
    """The host can stand in the way of each import, as a finder of `sys.meta_path`, as the loader
    of a module, or in the place of `__import__` or `import_module`. For a frame of the host: who
    imports through it, or None where the host does."""
    last = frame
    while frame.f_code.co_filename.startswith(own) and frame.f_back is not None:
        last, frame = frame, frame.f_back
    code, imports = last.f_code, (builtins.__import__, importlib.import_module)
    is_finder = code.co_name == "find_spec" and frame.f_code.co_filename.startswith(IMPORTS)
    is_import = any(code is getattr(one, "__code__", None) for one in imports)
    return frame if is_finder or is_import or code.co_name in _OF_LOADERS else None


def _is_import_of_host(depth: int) -> bool:
    frame: types.FrameType | None = caller(depth)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(own):
            frame = behind(frame)
            if frame is None:
                return True
        elif name.startswith(STANDARD_LIBRARY):
            frame = frame.f_back
        else:
            return False
    return False


def _is_asked_by_project() -> bool:
    """Whether the project's own code names the variable, and no library that it calls."""
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename in _OF_VARIABLES:
        frame = frame.f_back
    return is_of_project("" if frame is None else frame.f_code.co_filename)


def _is_ctypes_own() -> bool:
    """The import of `ctypes` opens the process itself, before anybody can call something there."""
    spec = getattr(sys.modules.get("ctypes"), "__spec__", None)
    return bool(getattr(spec, "_initializing", False))


def is_of_project(file: str) -> bool:
    """Whether the code there is neither Python's, nor a library's, nor the host's."""
    if file.startswith((*STANDARD_LIBRARY, *_libraries)):
        return False
    # Of what does not count as installed, each stage has to say that it used the file.
    if places is None or not places.is_installed(file):
        return True
    with quiet():
        return not is_of_library(file)


def _asks_all(look: str) -> bool:
    """Whether a look at a path is for its size or its time too. In the modules for paths it is
    for what is there alone, except where these hand on all of it."""
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename.startswith(_OF_PATHS):
        look, frame = frame.f_code.co_name, frame.f_back
    return look in _ASKS_ALL


def _is_for_a_message(told: Listener) -> bool:
    """Python opens a source file to print a line of it beside a warning or an error."""
    frame: types.FrameType | None = caller(2)
    message = name = ""
    while frame is not None and (name := frame.f_code.co_filename).startswith(STANDARD_LIBRARY):
        if not message and name.endswith(_MESSAGES):
            message = name
        frame = frame.f_back
    if message.endswith("/traceback.py") and is_of_project(name):
        told.line_number()
    return bool(message)


def _is_for_a_log() -> bool:
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename.startswith(STANDARD_LIBRARY):
        if frame.f_code.co_filename.startswith(_LOGGING):
            return True
        frame = frame.f_back
    return False


def _is_for_a_line() -> bool:
    """Whether the project's own code asks where in its source it is."""
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename.endswith(_OF_LINES):
        frame = frame.f_back
    return frame is not None and is_of_project(frame.f_code.co_filename)


def _is_import(depth: int = 2) -> bool:
    return caller(depth).f_code.co_filename.startswith(IMPORTS)


def _is_import_of_code() -> bool:
    """Whether a statement in the project's own code imports it: the host looks at that code, and so
    at the module. It does not know of one that `runpy` runs, that is given to a loader by hand, or
    that a library or a pickle imports by its name."""
    frame: types.FrameType | None = caller(2)
    is_statement = is_by_name = False
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(own):
            frame = behind(frame)
            if frame is None:
                return True
            continue
        if name.startswith(IMPORTS):
            is_statement |= frame.f_code.co_name == "_find_and_load"
        elif name.startswith(STANDARD_LIBRARY):
            is_by_name = True
        elif not is_of_project(name) or is_by_name or not is_statement or not _is_statement(frame):
            return False
        elif not _is_imported(frame):
            return True
        else:  # who imports that one counts
            is_statement = False
        frame = frame.f_back
    return True


def _is_statement(frame: types.FrameType) -> bool:
    """Whether the code is at an import statement, and not at a call that imports."""
    return frame.f_code.co_code[frame.f_lasti] == _IMPORT_NAME


def _is_imported(frame: types.FrameType) -> bool:
    """Whether it is the code of a whole module that runs, and not one that the project started."""
    outer = frame.f_back
    if outer is None or frame.f_code.co_name != "<module>":
        return False
    return not is_of_project(outer.f_code.co_filename)


def source_of(path: str) -> str:
    try:
        return _import_system.source_from_cache(path) if path.endswith(".pyc") else path
    except ValueError:  # there is no source beside it
        return path


def _is_removal() -> bool:
    """`shutil.rmtree` goes through a directory to empty it: what was in there gives it nothing."""
    frame: types.FrameType | None = caller(2)
    if frame.f_code.co_filename == listening.__code__.co_filename:
        frame = frame.f_back  # what stands before `os.open` and `os.scandir`
    if frame is None or not frame.f_code.co_name.startswith("_rmtree"):
        return False
    return frame.f_code.co_filename.startswith(STANDARD_LIBRARY)


def _is_for_packages() -> bool:
    """It lists each place of `sys.path`, and asks for its time before it takes that list again."""
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename == listening.__code__.co_filename:
        frame = frame.f_back  # what stands before `os.listdir`
    return frame is not None and frame.f_code.co_filename.endswith(_OF_PACKAGES)


def _hear(
    event: str,
    given: tuple[Any, ...],
    heard: Collection[str] = _HEARD,
    listening: Callable[[], Listener | None] = listening,
) -> None:
    # At its very end Python can take the names of this module away, and still tells its hooks.
    if event not in heard or (told := listening()) is None:
        return
    try:
        if event == "open":
            path, mode, flags = given
            if path is None or type(path) is int or (flags & os.O_NONBLOCK and _is_removal()):
                return
            is_itself = flags & os.O_NOFOLLOW and not goes_through(path)
            path = _whole_from(_here.folder, path)
            if path.endswith(_SOURCES) and _is_import():
                if told.hears_all or (is_of_project(path) and not _is_import_of_code()):
                    told.load(source_of(path))
                return
            if not told.hears_all:
                if path.endswith(_SOURCES) and _is_for_a_message(told):
                    return
                if _asker().startswith(own):
                    return
            if is_itself:
                itself = there(path, follow=False)
                if itself is not None or not flags & os.O_CREAT:
                    told.ask(path, is_link=True)
                    told.found(path, NOTHING if itself is None else itself.st_ino)
                    if itself is None or stat.S_ISLNK(itself.st_mode):
                        return  # it fails, or is of the link itself
            if not (flags & _WRITES or (flags & os.O_CREAT and there(path) is None)):
                # `os.open` alone can open a directory, and says no mode.
                at = there(path) if mode is None else None
                if at is not None and stat.S_ISDIR(at.st_mode):
                    told.opens_directory(path)
                else:
                    told.read(path)
                return
            at, through, led = there(path, follow=False), None, path
            if at is None and flags & _MAKES == _MAKES and told.makes_inside(path):
                return
            if at is not None and stat.S_ISLNK(at.st_mode):  # it says which file is written
                *links, led = [path, *behind_links(path)]
                for link in links:
                    told.ask(link, is_link=True)
                through = path
                with quiet():
                    path = os.path.realpath(path)
                at = there(path, follow=False)
            if at is not None and stat.S_ISDIR(at.st_mode):
                # No open changes a directory. `tempfile` names it for its files, as if it opened
                # that to write, and then opens each of them itself.
                if mode is None or caller(1).f_code.co_filename != tempfile.__file__:
                    told.opens_directory(path)
                if flags & os.O_TMPFILE == os.O_TMPFILE:
                    _tell_right(told, path)
                return
            if (reason := _fails_for(led, flags, is_there=at is not None)) is not None:
                told.ask(reason)
            else:
                if at is None:
                    told.may(folder_of(path), "write")
                else:
                    told.may_write(path)
                if flags & os.O_APPEND and not flags & (os.O_RDWR | _ANEW):
                    told.append(path, is_log=_is_for_a_log(), through=through)
                else:
                    # Without any of these it changes a part of what somebody made before.
                    is_part = flags & os.O_RDWR or not flags & os.O_CREAT
                    anew = bool(flags & _ANEW or not is_part)
                    told.write(path, anew=anew, through=through)
        elif event in {"os.listdir", "os.scandir"}:
            path = given[0]
            if type(path) is int:
                if _is_removal():
                    return
                path = link_of(f"/proc/self/fd/{path}")
            if _is_import():
                return
            path = _whole_from(None, path or ".")
            if not told.hears_all and _asker().startswith(own):
                told.host_lists(path)
            else:
                if not _is_for_packages():
                    told.list(path)
                    _here.lists = path
                else:
                    told.look_for(path, PACKAGES)
        elif event == "os.mkdir":
            path = _whole_from(given[2], given[0])
            if told.has_made(path):
                return
            if there(path, follow=False) is not None:
                _fails(told, path)
            elif not _is_folder(folder_of(path)):
                _fails(told, folder_of(path), is_link=False)
            else:
                _tell_right(told, folder_of(path))
                told.make(path)
                if not told.is_of_host(path) and _asker().startswith(own):
                    told.makes_place(path)
        elif event in {"os.rename", "os.link"}:
            source, made = _whole_from(given[2], given[0]), _whole_from(given[3], given[1])
            if (reasons := _fails_to_name(source, made, is_link=event == "os.link")) is not None:
                for reason in reasons:
                    _fails(told, reason, is_link=reason != folder_of(made))
                return
            if (
                event == "os.rename"
                and source != made
                and _is_folder(source, follow=False)
                and _fails_for_names(told, made)
            ):
                told.ask(source, is_link=True)
                return
            if told.hears_all or not (told.is_of_host(source) or _asker().startswith(own)):
                told.hand_on(source)
            _tell_right(told, folder_of(made))
            told.write(made, anew=True, source=source)
            if event == "os.rename":
                _tell_right(told, folder_of(source))
                told.remove(source)
            else:
                told.linked(source, made)
        elif event in {"os.remove", "os.rmdir"}:
            path = _whole_from(given[1], given[0])
            at = there(path, follow=False)
            if at is None or stat.S_ISDIR(at.st_mode) != (event == "os.rmdir"):
                _fails(told, path)
            elif event != "os.rmdir" or not _fails_for_names(told, path):
                _tell_right(told, folder_of(path))
                told.remove(path)
        elif event == "os.symlink":
            path = _whole_from(given[2], given[1])
            if there(path, follow=False) is not None:
                _fails(told, path)
            elif not _is_folder(folder_of(path)):
                _fails(told, folder_of(path), is_link=False)
            else:
                _tell_right(told, folder_of(path))
                told.write(path, anew=True)
        elif event in _OF_WHAT_IS_THERE:
            is_heard = told.hears_all or not _asker().startswith(own)
            if type(given[0]) is not int and is_heard:
                at = _OF_WHAT_IS_THERE[event]
                path = _whole_from(given[at] if at else None, given[0])
                told.ask(path)
                told.found(path, NOTHING if there(path) is None else SOMETHING)
                if event == "os.chmod":
                    told.sets_rights(path)
                elif event.endswith("xattr"):
                    told.attributes()
        elif event == "os.truncate":
            if type(given[0]) is not int:
                path = whole(given[0])
                if (at := there(path)) is None or stat.S_ISDIR(at.st_mode):
                    _fails(told, path, is_link=False)
                else:
                    told.may_write(path)
                    told.write(path, anew=not given[1])
        elif event in {"import", "ctypes.dlopen"}:
            # The shared one: of a module in Python there is no path.
            library = given[event == "import"]
            is_name = isinstance(library, str | bytes)
            if library is None and event != "import" and _is_ctypes_own():
                return
            if event == "import":
                told.imports()
                owner = _c_code.package(given[0], library)
            else:
                owner = os.path.basename(os.fsdecode(library)) if is_name else _c_code.THE_C_LIBRARY
            if owner:
                told.c_code(owner)
            if is_name and os.sep in os.fsdecode(library):
                told.read(whole(library))
        elif event == "sqlite3.connect":
            _hear_database(told, os.fsdecode(given[0]))
        elif event == "socket.connect":
            if (told.hears_all or not _asker().startswith(own)) and not _is_a_count():
                told.network(given[1])
        elif event == "sys._getframe":
            # A load has no use for it, and each import in one asks for some frames
            if not told.hears_all and _is_for_a_line():
                told.line_number()
        elif event in _STARTS:
            if event == "subprocess.Popen":
                given = _with_words(given)
            program = _program(given[0]) if given else FORKED
            if event == "subprocess.Popen" and "/" not in program:
                told.search(program)
            if event == "os.system":
                program = "sh"
                _hear_text(told, (program, (program, "-c", given[0]), None, None))
            elif event == "subprocess.Popen":
                _hear_text(told, given)
            elif event in {"os.exec", "os.posix_spawn"}:
                _hear_text(told, (*given[:2], None, given[2]))
            told.start(program)
    except Exception as error:  # the program that is watched goes on
        told.failed(error)


def _fails(told: Listener, path: str, *, is_link: bool = True) -> None:
    """A change fails for what is at the path, or is not. The host makes each directory of an output
    whether it is there or not, and that is no look of the stage."""
    if not _asker(3).startswith(own):
        told.ask(path, is_link=is_link)
        at = there(path, follow=False)
        told.found(path, NOTHING if at is None else at.st_ino)


def _fails_to_name(source: str, made: str, *, is_link: bool) -> tuple[str, ...] | None:
    """Of a rename or a link that fails for what is at one of the two paths, or is not: where that
    is. None for one that can go on."""
    ats = there(source, follow=False), there(made, follow=False)
    if ats[0] is None:
        return (source,)
    if not _is_folder(folder_of(made)):
        return (folder_of(made),)
    is_folder = stat.S_ISDIR(ats[0].st_mode)
    if is_link:
        return (made,) if ats[1] is not None else (source,) if is_folder else None
    if ats[1] is not None and is_folder != stat.S_ISDIR(ats[1].st_mode):
        return source, made
    return None


def _fails_for_names(told: Listener, folder: str) -> bool:
    """No call takes this folder away, as there is something in it: so it asked for the names."""
    if told.has_made(folder) or not (names := _names_in(folder)):
        return False
    told.list(folder)
    told.gave(folder, names)
    told.ask(folder, is_link=True)
    return True


def _is_folder(path: str, *, follow: bool = True) -> bool:
    at = there(path, follow=follow)
    return at is not None and stat.S_ISDIR(at.st_mode)


def _names_in(folder: str) -> tuple[str, ...]:
    """Nobody is told of this look."""
    try:
        with quiet():
            return tuple(_names_of(folder))
    except OSError:
        return ()


def _tell_right(told: Listener, folder: str) -> None:
    """The stage changes the names in this directory, and not every user may."""
    is_told = told.has_made(folder) or told.is_of_host(folder + "/")
    if not is_told and not _asker(3).startswith(own):
        told.may(folder, "write")


def _fails_for(path: str, flags: int, *, is_there: bool) -> str | None:
    """Of an open to write that fails since something is there or is not: what that is."""
    if is_there:
        return path if flags & os.O_EXCL else None
    folder = path.rpartition("/")[0] or "/"
    if not _is_folder(folder):
        return folder
    return None if flags & os.O_CREAT else path


def _hear_database(told: Listener, name: str) -> None:
    """Whoever opens it can read it and write it. The name can be an address with a mode, such as
    `file:words.db?mode=ro`."""
    mode, is_alone = "rwc", False
    if name.startswith("file:"):
        with quiet():
            from urllib.parse import parse_qs, unquote, urlsplit

            address = urlsplit(name)
            given = parse_qs(address.query)
            name, (mode,) = unquote(address.path), given.get("mode", [mode])
            is_alone = given.get("immutable", ["0"])[-1].lower() in {"1", "true", "yes", "on"}
    if name in {"", ":memory:"} or mode == "memory":
        return
    path = whole(name)
    is_absent = there(path) is None
    is_read = mode == "ro" or (mode == "rw" and is_absent)
    if is_read:
        told.read(path)
    else:
        told.write(path, anew=False)
    if is_alone or (is_read and is_absent):
        return
    at = there(path, follow=False)
    if at is not None and stat.S_ISLNK(at.st_mode):
        with quiet():
            path = os.path.realpath(path)  # beside the database itself, not beside the link
    for end in _BESIDE_A_DATABASE:
        beside = f"{path}{end}"
        found = there(beside)
        if found is None or not found.st_size:
            told.read_if_filled(beside)
        elif is_read:
            told.read(beside)
        if found is not None and not is_read:
            told.write(beside, anew=False)


def _hear_text(told: Listener, given: tuple[Any, ...]) -> None:
    """A started program does not say which variables it takes, but its command or script does."""
    program, words, folder, variables = given
    if isinstance(words, str | bytes):
        words = [words]
    handed = set[str]()
    with quiet():
        try:
            handed = _texts.given_otherwise(variables)
            here = "." if folder is None else _text(folder)
            texts = [_text(word) for word in words]
            words = [word for word in texts if word is not None]
            if here is None or _text(program) is None or len(words) < len(texts):
                text = _texts.Text(set(), None, "a word of its command is an object of the project")
            else:
                text = _texts.look(_program(program), words, whole(here))
        except Exception as error:  # what is wrong with the command, Python says itself
            text = _texts.Text(set(), None, repr(error))
    told.gives(handed)
    if text.file is not None:
        told.read(normal(text.file))
    if _is_text_of_project(text.file):
        for name in sorted(text.names - handed):
            told.named(name)
    if text.missed is not None:
        told.unread(_program(program), text.missed)


def _is_text_of_project(file: str | None) -> bool:
    """Whether the text of a script, or of the command where there is no file, is the project's own,
    and not one that an installed tool or library has."""
    if file is None:
        return is_of_project(_asker())
    return places is None or not places.is_of_tool(normal(file))


def _with_words(given: tuple[Any, ...]) -> tuple[Any, ...]:
    """What `subprocess` starts, with text for each path in the command. It has a list of its own of
    the words and asks each for its path once, which is done here in its place: a program can see how
    often its objects are asked."""
    program, words, *others = given
    first = words[0] if words else None
    for at, word in enumerate(words):
        if isinstance(word, os.PathLike):
            words[at] = os.fspath(word)
    return words[0] if program is first else program, words, *others


def _text(given: Any) -> str | None:
    """A path as text. None where only code of the project can say it."""
    kind = type(given)
    is_plain = issubclass(kind, str | bytes | os.DirEntry) or (
        issubclass(kind, pathlib.PurePath)
        and kind.__fspath__ is pathlib.PurePath.__fspath__
        and kind.__str__ is pathlib.PurePath.__str__
    )
    return os.fsdecode(given) if is_plain else None


def _program(given: object) -> str:
    return _text(given) or f"what an object of the type {type(given).__name__} names"


def _looked_for() -> str | None:
    """The program for which Python goes through `PATH` now, or nothing where it is about to start
    one, which is told then. None where somebody asks for `PATH` itself."""
    frame: types.FrameType | None = caller(2)
    while frame is not None and frame.f_code.co_filename.startswith(STANDARD_LIBRARY):
        if frame.f_code.co_name == "get_exec_path":
            return ""
        if frame.f_code.co_name == "which":
            program = _text(frame.f_locals["cmd"])
            return None if program is None else os.path.basename(program)
        frame = frame.f_back
    return None


AT_ITS_END = "it wrote at the end of {}; where that was, and so what was there, is not compared"
REPLACED = "something else stands for {}; what was asked there is unknown"


def replaced() -> str | None:
    """What the project put something else in the place of, so that it is not heard."""
    for name, look in _looks.items():
        if getattr(os, name) is not look:
            return f"os.{name}"
    if _path_time is None or _import_system._path_stat is not _path_time:
        return "the import system's look at a directory"
    return None if type(os.environ) is _kind_of_environment else "os.environ"


def _whole_from(folder: int | None, path: str | bytes) -> str:
    """The path, where it can be one from an open directory. None is none, and so is a number below
    zero, as Python and the library tell it."""
    if folder is None or folder < 0:
        told = listening()
        if told is not None and told.hears_all and not os.path.isabs(path):
            told.is_from_here()
        return whole(path)
    return whole(os.path.join(link_of(f"/proc/self/fd/{folder}"), os.fsdecode(path)))


def _put_before(name: str) -> None:
    pythons: Callable[..., Any] = getattr(os, name)
    real = is_told(pythons)

    @functools.wraps(pythons)
    def look(path: Any, *args: Any, **named: Any) -> Any:
        # Most looks of a host come after the load, when nobody is told of them.
        if listener is None and of_others is None and not _told.is_listening:
            return pythons(path, *args, **named)
        is_path = type(path) is str
        if not is_path and (is_path := isinstance(path, _PATHS)):
            path = os.fspath(path)
        if (told := listening()) is None:
            return real(path, *args, **named)
        if not is_path or args[1:] or (0 in path if type(path) is bytes else "\0" in path):
            return real(path, *args, **named)  # which fails, but for a file by its number
        place = None
        try:
            folder = named.get("dir_fd")
            is_plain = folder is None and not told.hears_all
            if is_plain and told.folders and told.has_made(whole(path)):
                pass  # whoever asks, and a stage that makes many files asks this for each
            elif told.hears_all or not _asker().startswith(own):
                place = _whole_from(folder, path)
                if told.has_made(place):
                    place = None
                elif _is_for_packages():
                    told.look_for(place, PACKAGES)
                    place = None
                elif told.hears_all or not (place.endswith(".py") and _is_for_a_message(told)):
                    itself = name in ("lstat", "readlink") or named.get("follow_symlinks") is False
                    itself = itself and not goes_through(path)
                    at = there(place, follow=False) if itself else None
                    is_link = itself and (at is None or stat.S_ISLNK(at.st_mode))
                    is_read = _asks_all(name) and not is_link and not _is_removal()
                    if is_read:
                        told.read(place)
                    if itself or not is_read:
                        told.ask(place, is_link=itself)
                else:
                    place = None
        except Exception as error:
            told.failed(error)
        answer: Any = None
        try:
            answer = real(path, *args, **named)
            return answer
        finally:
            if place is not None:
                try:
                    told.found(place, _number(place, answer))
                    if name == "access":
                        mode = args[0] if args else named.get("mode", 0)
                        for right in [one for one, bit in RIGHTS.items() if mode & bit]:
                            told.may(place, right)
                except Exception as error:
                    told.failed(error)

    _stand_in(name, pythons, look)


def _put_before_open() -> None:
    """What Python says of an open leaves out from which open directory the path goes."""
    real = os.open

    @functools.wraps(real)
    def look(path: Any, *args: Any, **named: Any) -> int:
        folder = named.get("dir_fd")
        if type(folder) is not int:
            return real(path, *args, **named)
        if isinstance(path, os.PathLike):
            path = os.fspath(path)
        _here.folder = folder
        try:
            return real(path, *args, **named)
        finally:
            _here.folder = None

    _stand_in("open", real, look)


def _put_before_starts() -> None:
    """Python tells nobody of the processes of `multiprocessing` and its like. Those of
    `subprocess`, which has taken the function already, it tells."""
    try:
        import _posixsubprocess as starts
    except ImportError:
        return
    real = starts.fork_exec

    @functools.wraps(real)
    def fork_exec(words: Any, *args: Any) -> int:
        told = listening()
        if told is not None:
            try:
                texts = [os.fsdecode(word) for word in words]
                if not any(KEEPS_COUNT in text for text in texts):
                    told.start(texts[0])
            except Exception as error:
                told.failed(error)
        return real(words, *args)

    starts.fork_exec = fork_exec


def _put_before_entries() -> None:
    real = os.scandir

    @functools.wraps(real)
    def look(path: Any = None) -> Any:
        _here.lists = None
        try:
            entries = real(path)
        except FileNotFoundError:
            _tell_names(_here.lists, None)
            raise
        told = listening()
        if told is None or (not told.hears_all and _asker().startswith(own)) or _is_removal():
            return _Entries(entries, None, None, _OwnEntry) if _told.is_listening else entries
        folder = link_of(f"/proc/self/fd/{path}") if isinstance(path, int) else None
        return _Entries(entries, folder, None if told.hears_all else _here.lists)

    _stand_in("scandir", real, look)
    os.DirEntry = DirEntry  # type: ignore[misc]


def _put_before_names() -> None:
    real = os.listdir

    @functools.wraps(real)
    def look(path: Any = None) -> Any:
        _here.lists = None
        try:
            names = real(path)
        except FileNotFoundError:
            _tell_names(_here.lists, None)
            raise
        _tell_names(_here.lists, tuple(names))
        return names

    _stand_in("listdir", real, look)


def _tell_names(place: str | None, names: Sequence[Name] | None) -> None:
    """None where there is no directory: somebody can make it and put something there."""
    if place is None or (told := listening()) is None:
        return
    try:
        told.gave(place, names)
    except Exception as error:
        told.failed(error)


class _Entries:
    """What `os.scandir` gives. Where it is told what that was, all of it is read at the first, so
    that who stops early saw no other list than the one that is told."""

    __slots__ = ("_entries", "_folder", "_kind", "_place", "_real")

    def __init__(
        self,
        entries: Any,
        folder: str | None,
        place: str | None,
        kind: Callable[[Any, str | None], DirEntry] | None = None,
    ) -> None:
        self._entries = self._real = entries
        self._kind = kind or DirEntry
        self._folder = folder
        self._place = place

    def _read(self) -> None:
        if (place := self._place) is not None:
            self._place = None
            names = tuple(self._real)
            self._entries = iter(names)
            _tell_names(place, names)

    def __iter__(self) -> Iterator[DirEntry]:
        self._read()
        return map(self._kind, self._entries, itertools.repeat(self._folder))

    def __next__(self) -> DirEntry:
        self._read()
        return self._kind(next(self._entries), self._folder)

    def __enter__(self) -> _Entries:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._place = None
        self._entries = iter(())
        self._real.close()


class _KindOfEntry(type):
    """One that Python made is one too."""

    def __instancecheck__(cls, one: object) -> bool:
        return isinstance(one, _Entry)

    def __subclasscheck__(cls, kind: type) -> bool:
        return kind is cls or issubclass(kind, _Entry)


class DirEntry(metaclass=_KindOfEntry):
    """An entry of `os.scandir` that says what it asks the disk. Python tells nobody of that, and
    lets nobody make or change one of its own. Each function takes one of these too."""

    __slots__ = ("_entry", "_folder")
    __class__ = property(lambda _: _Entry)  # pyright: ignore[reportIncompatibleMethodOverride]
    __class_getitem__ = classmethod(types.GenericAlias)

    def __init__(self, entry: Any, folder: str | None) -> None:
        self._entry = entry
        self._folder = folder  # where the directory was given as the number of an open one

    name = property(operator.attrgetter("_entry.name"))
    path = property(operator.attrgetter("_entry.path"))

    def __fspath__(self) -> Any:
        return self._entry.path

    def __repr__(self) -> str:
        return repr(self._entry)

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        entry = getattr(self, "_entry", self)
        found = None
        try:
            found = _places.stat_of_entry(entry, follow_symlinks=follow_symlinks)
            return found
        finally:
            _hear_entry(self, found, is_file=found is not None and stat.S_ISREG(found.st_mode))

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        entry, found = getattr(self, "_entry", self), False
        try:
            found = _places.is_dir(entry, follow_symlinks=follow_symlinks)
            return found
        finally:
            if follow_symlinks and _places.is_link(entry):
                _hear_entry(self, found)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        entry, found = getattr(self, "_entry", self), False
        try:
            found = _places.is_file(entry, follow_symlinks=follow_symlinks)
            return found
        finally:
            if follow_symlinks and _places.is_link(entry):
                _hear_entry(self, found)

    def is_symlink(self) -> bool:
        return _places.is_link(getattr(self, "_entry", self))

    def is_junction(self) -> bool:
        return getattr(self, "_entry", self).is_junction()

    def inode(self) -> int:
        return getattr(self, "_entry", self).inode()


DirEntry.__module__ = "os"  # where pickle finds it


class _OwnEntry(DirEntry):
    """One of which nobody is told: it is for the host, or for who removes what is there."""

    __slots__ = ()


_OwnEntry.__module__, _OwnEntry.__qualname__ = "os", "DirEntry"


def _hear_entry(entry: DirEntry, answer: object, *, is_file: bool = False) -> None:
    """The list of the names says of all others what they are. Where a link leads, it does not."""
    told = listening()
    if told is None or type(entry) is _OwnEntry:
        return
    if not told.hears_all and _asker().startswith(own):
        return
    try:
        folder = getattr(entry, "_folder", None)
        path = whole(os.path.join(folder or "", os.fsdecode(entry.path)))
        (told.read if is_file else told.ask)(path)
        told.found(path, _number(path, answer))
    except Exception as error:
        told.failed(error)


def _stand_in(name: str, real: Callable[..., Any], look: Callable[..., Any]) -> None:
    look.__module__ = "os"  # where pickle finds it
    setattr(os, name, look)
    _looks[name] = look
    _earlier_looks[name].append(look)
    groups = (
        "supports_dir_fd",
        "supports_fd",
        "supports_follow_symlinks",
        "supports_effective_ids",
    )
    for group in groups:
        # By what it is: a program can have put an object there that has no hash
        if any(one is real for one in getattr(os, group)):
            getattr(os, group).add(look)
    for kind in _TOOK:
        if getattr(vars(kind).get(name), "__func__", None) is real:
            setattr(kind, name, staticmethod(look))


def _number(place: str, answer: object) -> int:
    """For `Listener.found`, from what a look gave, or None or False where it did not find it."""
    if isinstance(answer, os.stat_result):
        return answer.st_ino
    return NOTHING if not answer and there(place) is None else SOMETHING


def _put_before_modules() -> None:
    """The import system lists a directory once and keeps the names, so a later question for a
    module that is not there makes no call. But it asks for the time of each directory in which it
    looks for one."""
    global _path_time
    pythons = getattr(_import_system, "_path_stat", None)
    if pythons is None or {"_path_stat", "fullname"} - {*_FINDS.co_names, *_FINDS.co_varnames}:
        return  # and `replaced` says it
    real = is_told(pythons)

    @functools.wraps(pythons)
    def _path_stat(path: str) -> os.stat_result:
        told = listening()
        if told is None or not _can_count(told, path):
            return real(path)
        module, finder, time = None, None, -1.0  # as the finder has it where nothing is there
        try:
            frame = caller(1)
            if frame.f_code is _FINDS and (told.hears_all or not _is_import_of_host(3)):
                module, finder = frame.f_locals["fullname"], frame.f_locals["self"]
        except Exception as error:
            told.failed(error)
        try:
            found = real(path)
            time = found.st_mtime
            return found
        finally:
            if module is not None:
                try:
                    told.look_for(whole(path), module, _names_for(finder, time))
                except Exception as error:
                    told.failed(error)

    _import_system._path_stat = _path_time = _path_stat


def _put_before_forgetting() -> None:
    finder = importlib.machinery.PathFinder
    real = finder.invalidate_caches

    @functools.wraps(real)
    def invalidate_caches() -> None:
        if (told := listener) is not None:  # also where this thread is the host's
            try:
                told.forgets_places()
            except Exception as error:
                told.failed(error)
        real()

    finder.invalidate_caches = staticmethod(invalidate_caches)


def _imports_take_no_lock_as_python_ends(
    bootstrap: Any, is_ending: Callable[[], bool], space: type[types.SimpleNamespace]
) -> None:
    """Python stops each daemon thread where it stands, also where that has the import lock, which
    nobody can give back then. By what is asked here about the callers, the garbage collection
    knows the frames of an import and can throw away the module locks in them as Python ends, and
    Python takes the import lock for each one. The main thread is alone by then and needs none."""
    real = bootstrap._imp
    acquire, release = real.acquire_lock, real.release_lock
    at_the_end = space(**vars(real))
    at_the_end.acquire_lock = lambda: None if is_ending() else acquire()
    at_the_end.release_lock = lambda: None if is_ending() else release()
    bootstrap._imp = at_the_end


def _put_before_ends_of_imports() -> None:
    """The import system has a word for whoever wants to hear of each import that is over."""
    bootstrap: Any = importlib._bootstrap
    say = getattr(bootstrap, "_verbose_message", None)
    if say is None:
        return

    @functools.wraps(say)
    def _verbose_message(message: str, *args: Any, **named: Any) -> None:
        # Most of what it has to say is something else, some thousand times in one large import
        is_over = message.startswith("import ") and bool(args)
        if is_over and (told := listening()) is not None:
            try:
                told.imported(args[0])
            except Exception as error:
                told.failed(error)
        say(message, *args, **named)

    bootstrap._verbose_message = _verbose_message


def _can_count(told: Listener, folder: str) -> bool:
    """Asked before it is found out who looks, which takes longer than the look itself: the import
    of one large library looks in installed places some hundred times."""
    try:
        return told.looks_in(whole(folder))
    except Exception as error:
        told.failed(error)
        return True


def _names_for(finder: Any, time: float) -> Collection[str] | None:
    """The names in which the import system looks for the module: it lists the directory again
    where this is another time than at its last look. That is done for it here, so that nobody can
    change the directory before it is known what the import system finds."""
    try:
        if finder._path_mtime != time:
            finder._fill_cache()
            finder._path_mtime = time
        return finder._path_cache
    except AttributeError:
        return None


def places_nowhere() -> frozenset[str]:
    """The places of `sys.path` where the import system found no directory. It asks once, and keeps
    that until it is told to forget it (`importlib.invalidate_caches`)."""
    known = sys.path_importer_cache
    places = [one for one in [*sys.path] if isinstance(one, str) and known.get(one, one) is None]
    return frozenset(whole(place or ".") for place in places)


def _is_passed(key: str | bytes) -> bool:
    """Whether the name is one that `os.environ` gave. Python has each string of one letter once,
    so with one of these only the next question counts as that of a copy."""
    address = object.__hash__(key)
    return address in _passed and (len(key) > 1 or _passed.pop(address, None) is not None)


def _put_before_variables() -> None:
    kind: Any = _kind_of_environment
    get, each, put = kind.__getitem__, kind.__iter__, kind.__setitem__

    def __getitem__(self: Any, key: Any) -> Any:
        told = listening()
        if told is not None and isinstance(key, str | bytes) and not _is_passed(key):
            try:
                if key in {"PATH", b"PATH"} and (program := _looked_for()) is not None:
                    if program:
                        told.search(program)
                elif not _asker().startswith(own):
                    told.variable(os.fsdecode(key), by_project=_is_asked_by_project())
            except Exception as error:
                told.failed(error)
        return get(self, key)

    def __iter__(self: Any) -> Iterator[Any]:
        """Whoever takes all of them, such as a copy for a program, asks for no one of them."""
        told = listening()
        if told is None or _asker().startswith(own):
            yield from each(self)
            return
        told.all_variables()
        for key in each(self):
            _passed[object.__hash__(key)] = key
            yield key

    def __setitem__(self: Any, key: Any, value: Any) -> None:
        put(self, key, value)
        if (told := listening()) is not None and _is_asked_by_project():
            told.set_variable(os.fsdecode(key))

    kind.__getitem__, kind.__iter__, kind.__setitem__ = __getitem__, __iter__, __setitem__
