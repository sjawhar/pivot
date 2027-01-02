"""What the load of a project read.

The code of a project can read a file that one of its own stages makes. If a stage of the same run
makes it anew, the stages that got the loaded value had the old one. So the engine compares each of
these files when the stage that makes it ends, and the host loads the project again.

Python keeps a library that it imported. One that read a file when it was imported does not read it
again in the second load, and still has the old value: `asked_by_libraries` says who asked what.
"""

from __future__ import annotations

import os
import stat
import sys
import time
import types
from collections.abc import Callable, Collection, Sequence

import incremental_watch._c_code as _c_code
import incremental_watch._hooks as _hooks
import incremental_watch._library as _library
from incremental_watch._places import (
    PACKAGES,
    STANDARD_LIBRARY,
    behind_links,
    names_of_modules,
    normal,
    places,
    there,
)

_INSTALLED = f"{os.sep}site-packages{os.sep}"
_HERE = os.path.join(os.path.dirname(__file__), "")
# Whose code a source file has, for `_Load._asked_by`
_OF_NOBODY, _OF_IMPORTS, _OF_HOST, _OF_PROJECT, _OF_LIBRARY = range(1, 6)


class _Load:
    """The listener while the load goes on. It hears the imports and the host's own looks too."""

    hears_all = True
    folders = ()

    def __init__(
        self,
        root: str,
        until: str,
        own: tuple[str, ...],
        counts: Callable[[str, str], bool] | None = None,
        makes: Callable[[str, str], bool] | None = None,
    ) -> None:
        self._counts = counts
        self._makes = makes
        self._looked_in: dict[str, bool] = {}  # by the directory: whether a module there can count
        self.under = os.path.join(root, "")
        self._real = os.path.join(os.path.realpath(root), "")
        self._places = places(root)
        self.uses: dict[str, dict[str, None]] = {"file": {}, "dir": {}, "link": {}}
        self.by_libraries: dict[tuple[str, str, str], None] = {}  # each with the library
        # The modules that it looked for, and where, each with the libraries that wanted it.
        self.modules: dict[tuple[str, str], dict[str, None]] = {}
        self.since = time.monotonic_ns(), time.time_ns()
        self.was_relative = False
        self.scratch: str | None = None
        self.notes: str | None = None
        self.began_in: set[types.FrameType] = set()  # the host's calls that go on around it
        self._own = (until, *own)
        self._whose: dict[str, int] = {}  # by the source file
        self._looks_at: tuple[str, str | None] = "", None  # and where that is from the root

    def note(self, kind: str, path: str, *, is_python: bool = True) -> None:
        looks_at, below = self._looks_at
        if looks_at != path:
            below = self._from_root(path)
        self._looks_at = "", None  # the next look can find a link there
        if below is None or (self._counts and not self._counts(kind, below)):
            return
        if is_python:
            if (libraries := self._asked_by()) is None:
                return
            self.by_libraries.update(dict.fromkeys((kind, below, by) for by in libraries))
        if self._makes is None or self._makes(kind, below):
            self.uses[kind][below] = None

    def _from_root(self, path: str) -> str | None:
        """The path below the root, also where a link leads there from another place. No stage makes
        a library, where they lie below the root."""
        inside = path + "/"
        if not inside.startswith(self.under):
            if self._places.is_installed(inside) or self._places.is_above(path):
                return None
            with _hooks.quiet():
                inside = os.path.join(os.path.realpath(path), "")
            if not inside.startswith(self._real):
                return None
            inside = self.under + inside[len(self._real) :]
        is_made = _INSTALLED not in inside and "/__pycache__/" not in inside
        return inside.rstrip("/") if is_made else None

    def _asked_by(self) -> tuple[str, ...] | None:
        """The source files of the libraries whose code asks now, below the import of the project.
        None where the host asks for itself, or a library that it calls does. Where the host only
        runs a module, for an import or as the project's file, or imports one, it asks nothing. Nor
        does it where it calls the project's own code, or code of a library that called it."""
        found, is_for_project, runs_module, is_over = set[str](), False, False, False
        of_host = set[str]()
        began_in, is_after_host = self.began_in, False
        frame: types.FrameType | None = sys._getframe(2)
        while frame is not None and not (is_over := frame in began_in):
            # Once for each: Python tells its hooks of every look at the code of a frame
            code = frame.f_code
            name = code.co_filename
            whose = self._whose.get(name) or self._find_whose(name)
            if is_after_host and whose != _OF_HOST:
                is_after_host = False
                if not (whose == _OF_IMPORTS or runs_module or is_for_project):
                    of_host |= found
                    found.clear()
            if whose == _OF_HOST:
                is_after_host = True
            elif whose == _OF_IMPORTS:
                runs_module = True
            elif whose != _OF_NOBODY:
                if whose == _OF_LIBRARY:
                    found.add(name)
                else:
                    is_for_project = True
                if name in of_host:
                    found |= of_host
                runs_module = code.co_name == "<module>"
            frame = frame.f_back
        if is_after_host and not (runs_module or is_for_project):
            found.clear()
        # Of another thread nobody can tell who started it.
        return tuple(sorted(found)) if is_for_project or found or not is_over else None

    def _find_whose(self, name: str) -> int:
        if name.startswith(self._own):
            whose = _OF_HOST
        elif name.startswith(_hooks.IMPORTS):
            whose = _OF_IMPORTS
        elif name.startswith(("<", _HERE, *STANDARD_LIBRARY)):
            whose = _OF_NOBODY
        elif name.startswith((self.under, self._real)) and _INSTALLED not in name:
            whose = _OF_PROJECT
        else:
            whose = _OF_LIBRARY
        self._whose[name] = whose
        return whose

    def read(self, path: str) -> None:
        self.note("file", path)

    load = hand_on = read_if_filled = read

    def linked(self, source: str, made: str) -> None: ...

    def write(
        self, path: str, *, anew: bool, source: str | None = None, through: str | None = None
    ) -> None:
        self.note("file", path)

    def append(self, path: str, *, is_log: bool, through: str | None = None) -> None:
        if not is_log and self._asked_by() is not None:
            _missed[_hooks.AT_ITS_END.format(self._places.short(path))] = None

    def host_lists(self, path: str) -> None: ...
    def list(self, path: str) -> None:
        self.note("dir", path)

    def gave(self, path: str, names: Sequence[_hooks.Name] | None) -> None: ...

    def ask(self, path: str, *, is_link: bool = False) -> None:
        self.note("link", path)
        for behind in () if is_link else behind_links(path):
            self.note("link", behind)

    opens_directory = ask

    def looks_in(self, folder: str) -> bool:
        if self._counts is None:
            return True
        if (can := self._looked_in.get(folder)) is None:
            can = self._looked_in[folder] = self._counts("link", f"{folder}/module")
        return can

    def look_for(self, folder: str, module: str, names: Collection[str] | None = None) -> None:
        """A new file in the directory is another answer only where it is one of the module."""
        if module == PACKAGES or (below := self._from_root(folder)) is None:
            return
        if (libraries := self._asked_by()) is not None:
            self.modules.setdefault((below, module), {}).update(dict.fromkeys(libraries))

    def forgets_places(self) -> None: ...

    def names_of_modules(self) -> None:
        """Once the load is over, what is there for each is what the import system found."""
        looks = [look for look, by in [*self.modules.items()] if by or self._can_be_made(*look)]
        for look, name in names_of_modules(looks):
            path = f"{look[0]}/{name}"
            self.note("link", path, is_python=False)
            self.by_libraries.update(
                dict.fromkeys(("link", path, by) for by in [*self.modules[look]])
            )
        self.modules.clear()

    def _can_be_made(self, folder: str, module: str) -> bool:
        if self._makes is None:
            return True
        name = module.rpartition(".")[2]
        return any(self._makes("link", f"{folder}/{form}") for form in (name, f"{name}.py"))

    def is_from_here(self) -> None:
        self.was_relative |= self._asked_by() is not None

    def found(self, path: str, what: int) -> None: ...
    def make(self, path: str) -> None: ...
    def makes_place(self, path: str) -> None: ...
    def has_made(self, path: str) -> bool:
        self._looks_at = path, (below := self._from_root(path))
        return below is None

    def is_of_host(self, path: str) -> bool:
        return False

    def makes_inside(self, path: str) -> bool:
        return False

    def may(self, path: str, right: str) -> None: ...
    def may_write(self, path: str) -> None: ...
    def sets_rights(self, path: str) -> None: ...
    def remove(self, path: str) -> None:
        at = there(path, follow=False)
        if at is not None and stat.S_ISDIR(at.st_mode):  # it goes only where nothing is in it
            self.list(path)

    def variable(self, name: str, *, by_project: bool) -> None: ...
    def named(self, name: str) -> None: ...
    def gives(self, names: set[str]) -> None: ...
    def search(self, program: str) -> None: ...
    def all_variables(self) -> None: ...

    def start(self, program: str) -> None:
        if self.scratch is None and self._asked_by() is not None:
            _missed[_library.UNWATCHED.format(program, _library.NO_LIBRARY)] = None

    def network(self, address: object) -> None: ...
    def set_variable(self, name: str) -> None: ...
    def attributes(self) -> None: ...
    def imports(self) -> None: ...

    def imported(self, module: str) -> None: ...

    def line_number(self) -> None: ...

    def c_code(self, owner: str) -> None:
        _c_code.loaded(owner)

    def unread(self, program: str, why: str) -> None: ...

    def failed(self, error: Exception) -> None:
        _missed[f"the watch itself failed, and what was asked then is not known: {error!r}"] = None


_load: _Load | None = None
_held: _library.Library | None = None
_missed: dict[str, None] = {}
_KINDS = {
    "r": "file",
    "h": "file",
    "w": "file",
    "b": "file",
    "d": "dir",
    "D": "dir",
    "s": "link",
    "l": "link",
    "y": "link",
    "z": "link",
}


def load_begins(
    root: str,
    *,
    until: str,
    own: tuple[str, ...] = (),
    counts: Callable[[str, str], bool] | None = None,
    makes: Callable[[str, str], bool] | None = None,
    library: str | None = None,
    scratch: str | None = None,
) -> None:
    """Forgets the load before, and notes from now on what is read below `root`. The host calls it
    in the thread that loads the project: its own calls that go on now ask nothing for the project.
    `until` is a source file of the host's code, and `own` has the directories with more of it.
    `counts` says of a kind of question and a whole path whether a stage can change the answer. It is
    asked before it is found out who looks, which takes longer than most looks. `makes` says the same
    where what a library asks counts all the same: what it says no to is no question of the load
    (`questions`), and `asked_by_libraries` has it. A module counts by a file of its name. With
    `library`, the
    library that `write_library` wrote, C code is heard too, and `scratch` is a directory for its
    notes."""
    global _load, _held
    own = tuple(os.path.join(path, "") for path in own)
    _hooks.install(own)
    _hooks.put_back()
    load_is_over()
    _load = load = _Load(root, until, own, counts, makes)
    _missed.clear()
    if library is not None and scratch is not None:
        try:
            _held = _held or _library.loaded(library)
        except OSError as error:
            _missed[f"nobody watched the C code of the load: {error}"] = None
        else:
            load.scratch = scratch
    load_goes_on()


def load_goes_on() -> None:
    """Notes what is read from now on too, as one more file of the same load is imported."""
    if _load is None:
        raise RuntimeError("no load has begun")
    _hooks.listener = _load
    frame: types.FrameType | None = sys._getframe()
    while frame is not None:
        if frame.f_code.co_filename.startswith(_load._own):
            _load.began_in.add(frame)
        frame = frame.f_back
    if _held is not None and _load.scratch is not None and _load.notes is None:
        try:
            _load.notes = _held.begin(_load.scratch, _load._places)
            if not _held.hears_names:
                _missed[_library.BY_NAME] = None
        except OSError as error:
            _missed[f"nobody watched the C code of the load: {error}"] = None


def load_is_over() -> None:
    if _load is None:
        return
    if _hooks.listener is _load:
        _hooks.listener = None
        if replaced := _hooks.replaced():
            _missed[_hooks.REPLACED.format(replaced)] = None
    _load.began_in.clear()
    _end_notes(_load)
    _load.names_of_modules()
    if (_held is None or _load.scratch is None) and (unheard := _c_code.unheard()):
        _missed[unheard] = None


def _end_notes(load: _Load) -> None:
    if _held is None or load.notes is None:
        return
    _held.end()
    notes, lost = _library.read(load.notes)
    os.unlink(load.notes)
    load.notes = None
    if lost:
        _missed[_library.LOST.format(lost)] = None
    for kind, text in notes:
        if kind == "L":
            _missed[_library.OWN_CALLS.format(load._places.short(normal(text)))] = None
        if kind == "I":
            _missed[_library.MODULES.format(text)] = None
        if kind == "a":
            _missed[_hooks.AT_ITS_END.format(load._places.short(normal(text)))] = None
        if kind in {"i", "j"}:
            folder, _, module = normal(text).rpartition("/")
            load.modules.setdefault((folder, module), {})
        if kind in _KINDS:
            load.note(_KINDS[kind], normal(text), is_python=False)


def questions() -> tuple[list[dict[str, str]], tuple[int, int]]:
    """The engine's questions about what was read, with how long ago the load began, in
    nanoseconds, and when that was by the system's clock."""
    if _load is None:
        raise RuntimeError("no load has begun")
    asked = [
        {kind: path[len(_load.under) :] or "."}
        for kind, paths in [*_load.uses.items()]
        for path in sorted(paths)
    ]
    then, at = _load.since
    return asked, (time.monotonic_ns() - then, at)


def load_missed() -> list[str]:
    """What nobody watched in the load, each in words for the user."""
    return list(_missed)


def load_was_relative() -> bool:
    """Whether the project's code or a library's gave a path from the working directory. Then a load
    from another one can read other files."""
    return _load is not None and _load.was_relative


def asked_by_libraries() -> list[tuple[str, str, str]]:
    """What libraries asked in the load: the kind and the path of a question, and the source file of
    the library whose code asked. One that asked this in an earlier load and not in this one has the
    old answer, or can have it."""
    if _load is None:
        return []
    return [
        (kind, path[len(_load.under) :] or ".", by) for kind, path, by in sorted(_load.by_libraries)
    ]
