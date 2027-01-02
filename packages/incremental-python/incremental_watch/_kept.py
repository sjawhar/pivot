"""Whether a stage left something in its process that a later one can find.

A module of the project can keep what it read, which is in `_reach`, and so can a library. A stage
can leave a variable too, or a class that came without its module.
"""

from __future__ import annotations

import genericpath
import linecache
import os
import sys
import threading
import types
from collections.abc import Callable, Iterable, Mapping, Set
from typing import Any, NamedTuple

from incremental_watch._hooks import IMPORTS, behind
from incremental_watch._places import STANDARD_LIBRARY, whole
from incremental_watch._reach import Left, Reach
from incremental_watch._things import (
    Change,
    Name,
    Space,
    State,
    address,
    change,
    is_being_imported,
    names_in,
    names_of,
    state,
)

# Of each call on the way: the names of its module, the line, and the instruction.
type _Place = tuple[tuple[int, int, int], ...]

_KEEP_NOTHING = (
    *(linecache.__file__, IMPORTS, os.path.join(os.path.dirname(__file__), "")),
    *(os.__file__, os.path.__file__, genericpath.__file__),  # but for the variables
)
# What these modules of Python hold is no answer of a file or a directory: patterns that they
# compiled, which class can do what, or how to write a log.
_HOLD_NO_ANSWER = tuple(
    os.path.join(STANDARD_LIBRARY[1], name)
    for name in (
        *("_collections_abc.py", "_compression.py", "bz2.py", "codecs.py", "configparser.py"),
        *("contextlib.py", "csv.py"),
        *("concurrent/", "encodings/", "fnmatch.py", "functools.py", "glob.py", "gzip.py"),
        *("importlib/resources/", "json/", "logging/", "lzma.py", "pathlib/", "pickle.py", "re/"),
        *("runpy.py", "shutil.py", "sqlite3/", "subprocess.py", "tarfile.py", "tempfile.py"),
        *("threading.py", "tokenize.py", "tomllib/", "xml/", "zipfile/"),
    )
)
# Pillow registers the formats that it knows as it opens its first image.
_LIBRARIES_HOLD_NO_ANSWER = ("-packages/PIL/Image.py",)
# What this one reads is in the loggers from then on, which change with each message too.
_SETS_LOGGERS = os.path.join(STANDARD_LIBRARY[1], "logging/config.py")
_HOST, _LIBRARY, _PROJECT, _PYTHON, _SETS, _OTHER = 1, 2, 3, 4, 5, 6
_NOBODY = frozenset[int]()
# Beside the names of modules: the stage's own code asked too, or nobody can tell who did, which is
# as a module that is gone: each stage reaches it.
_OWN, _ANYBODY = "", "*"


class _Askers(NamedTuple):
    """Who is on the way to a look."""

    libraries: set[int]
    lines: set[tuple[int, int]]  # where each of them is, by the address of its names
    # The project's modules that are being imported, or in another thread whatever an import started.
    imports: set[int]
    # What the innermost of them is called, and each that it called on the way, which can keep it too.
    # Nothing in another thread: who started that, nobody knows.
    importers: set[str]
    kept_for_all: set[int]  # libraries that are being imported, and one that keeps what it reads
    way: list[types.FrameType]


class Kept:
    """`is_of_project` says of a source file whether it is the project's own."""

    def __init__(self, is_of_project: Callable[[str], bool]) -> None:
        self._is_of_project = is_of_project
        self._modules: dict[int, Space] = {}
        self._imported = self._in_place = 0
        self._reach = Reach(self._is_heard_of, self._spaces)
        # Of each library that looked at something: what it held then, or as its import was over.
        # Also of one that only ran in another thread as something was looked at: not `_asking`.
        self._libraries: dict[int, tuple[Space, State | None]] = {}
        self._asking: set[int] = set()
        self._others: dict[int, Change | None] = {}
        self._kept_for_all: set[str] = set()
        self._lines: dict[str, set[tuple[int, int]]] = {}  # of libraries, on the way to each path
        self._ways: set[tuple[int, int]] = set()  # and to anything
        self._askers: dict[str, frozenset[int]] = {}
        self._beside_of: dict[str, set[int]] = {}  # the libraries that ran in other threads then
        self._by_others: dict[str, set[int]] = {}  # those of `_askers` of a look of another thread
        # From where in the code each path was asked for; nothing where that is more than one place.
        self._places: dict[str, set[_Place]] = {}
        self._kinds: dict[int, tuple[int, Space]] = {}
        self._new: dict[int, Space] = {}  # the project's modules that were imported
        self._names_of_new: set[str] = set()
        # What was looked at for that, and by which modules.
        self._for_imports: dict[str, set[str]] = {}
        self._variables_for_imports: dict[str, set[str]] = {}
        self._variables_asked: set[str] = set()
        self._told: set[str] = set()  # what C code or a program used, and nobody knows for whom
        self._thread = 0
        self._threads: Set[int] = _NOBODY  # as the stage began
        self._threads_of_imports: Set[int] = _NOBODY  # which go on
        self._looked: set[int] = set()  # the other threads that looked at something
        self._sent: dict[int, object] = {}
        self._variables: dict[bytes, bytes] = {}
        self._changed: set[bytes] = set()

    def begin(self) -> None:
        """A stage begins."""
        self._variables = dict(_variables())
        self._sent = _of_sent()
        self._libraries.clear()
        self._asking.clear()
        self._others.clear()
        self._askers.clear()
        self._beside_of.clear()
        self._by_others.clear()
        self._kept_for_all.clear()
        self._lines.clear()
        self._ways.clear()
        self._places.clear()
        self._kinds.clear()
        self._new.clear()
        self._names_of_new.clear()
        self._for_imports.clear()
        self._variables_for_imports.clear()
        self._variables_asked.clear()
        self._told.clear()
        self._thread = threading.get_ident()
        self._looked.clear()
        self._threads = sys._current_frames().keys()
        self._threads_of_imports &= self._threads

    def hears(self, *, is_between: bool = False) -> None:
        """The stage's own code runs from now on. Between two stages it can be that of a module
        which is imported for the next one, or none at all."""
        self._reach.begin(is_between=is_between)

    def is_in_a_fork(self) -> None:
        """What is changed here is not what the stage's own process has."""
        self._reach.is_in_a_fork()

    def pause(self, own: tuple[str, ...]) -> None:
        """The stage is over. The host can change variables from here on."""
        self._reach.end(is_open=self._goes_on(own))
        before, now = self._variables, _variables()
        is_same = now == before
        self._changed = set() if is_same else {name for name, _ in now.items() - before.items()}

    def _goes_on(self, own: tuple[str, ...]) -> bool:
        """Whether another thread that looked at something is still in code that can keep it. One
        that waits for work is in the standard library alone."""
        if not self._looked:
            return False
        for thread, frame in sys._current_frames().items():
            while thread in self._looked and frame is not None:
                if self._kind_of(frame, own) in (_LIBRARY, _PROJECT, _SETS):
                    return True
                frame = frame.f_back
        return False

    def asked_by(self, path: str, frame: types.FrameType | None, own: tuple[str, ...]) -> None:
        """A library that looks at a file can keep it too: those on the way to the look count.
        `linecache` does not: who takes a line from there looks first whether the file changed. And
        what the import system gives is in the modules. A function that keeps its answers and runs
        in another thread as the look is made can have it too, through the one that looks."""
        askers = self._on_the_way(frame, own)
        _note_importer(self._for_imports, path, askers, is_first=path not in self._askers)
        self._note_libraries(path, askers, own)
        way = askers.way
        place = tuple((address(one.f_globals), one.f_lineno or 0, one.f_lasti) for one in way)
        known = self._places.setdefault(path, {place})
        if place not in known:
            if known and _is_one_place([*known][0], place, way):
                known.add(place)
            else:
                known.clear()

    def _note_libraries(self, what: str, askers: _Askers, own: tuple[str, ...]) -> None:
        if askers.kept_for_all:
            self._kept_for_all.add(what)
        self._askers[what] = self._askers.get(what, _NOBODY) | askers.libraries
        if askers.lines:
            self._lines.setdefault(what, set()).update(askers.lines)
        if askers.libraries and threading.get_ident() != self._thread:
            self._by_others.setdefault(what, set()).update(askers.libraries)
        if beside := self._beside_the_look(own):
            self._lines.setdefault(what, set()).update(beside)
            self._beside_of.setdefault(what, set()).update(at for at, _ in beside)

    def is_asked_as(self, folder: str, module: str, path: str) -> None:
        """Whoever looked for the module there looked for this file, and the module has that too."""
        name = f"{folder}/{module}"
        if module in self._names_of_new or name in self._for_imports:
            self._for_imports[path] = {_ANYBODY}
        if name in self._askers:
            self._askers[path] = self._askers.get(path, _NOBODY) | self._askers[name]
            self._lines.setdefault(path, set()).update(self._lines.get(name, ()))
            for of in (self._beside_of, self._by_others):
                if name in of:
                    of.setdefault(path, set()).update(of[name])
            if name in self._kept_for_all:
                self._kept_for_all.add(path)

    def asked_for_variable(
        self, name: str, frame: types.FrameType | None, own: tuple[str, ...]
    ) -> None:
        askers, is_first = self._on_the_way(frame, own), name not in self._variables_asked
        self._variables_asked.add(name)
        _note_importer(self._variables_for_imports, name, askers, is_first=is_first)
        if askers.imports:
            self._note_libraries(name, askers, own)

    def _on_the_way(self, frame: types.FrameType | None, own: tuple[str, ...]) -> _Askers:
        kinds, askers = self._kinds, _Askers(set(), set(), set(), set(), set(), [])
        # Who started another thread is not to be seen from there.
        if (thread := threading.get_ident()) != self._thread:
            self._looked.add(thread)
            askers.imports.update(self._threads_of_imports)
            askers.imports.update(
                address(one) for one in self._spaces().values() if is_being_imported(one)
            )
        while frame is not None:
            space = frame.f_globals
            at = address(space)
            if at not in kinds:
                kinds[at] = self._kind_of(frame, own), space
            kind = kinds[at][0]
            if kind == _HOST:
                frame = behind(frame)
                continue
            if kind != _OTHER:
                askers.way.append(frame)
            if kind == _LIBRARY:
                askers.libraries.add(at)
                askers.lines.add((at, frame.f_lineno or 0))
                is_in_import = is_being_imported(space)
                if is_in_import:
                    askers.kept_for_all.add(at)
                if at not in self._libraries:
                    self._libraries[at] = space, None if is_in_import else state(space)
                self._asking.add(at)
            elif kind == _SETS:
                askers.kept_for_all.add(at)
            elif kind == _PROJECT:
                if not askers.imports:  # in another thread there are some from the start
                    askers.importers.add(str(space.get("__name__")))
                if is_being_imported(space):
                    askers.imports.add(at)
            frame = frame.f_back
        self._ways |= askers.lines
        return askers

    def _beside_the_look(self, own: tuple[str, ...]) -> set[tuple[int, int]]:
        """Where the code of libraries runs in the other threads now, by the address of its names.
        What a library holds of which nothing else was looked at is first looked at here."""
        lines, frames = set[tuple[int, int]](), sys._current_frames()
        if len(frames) < 2:
            return lines
        me, kinds = threading.get_ident(), self._kinds
        for thread, frame in frames.items():
            while thread != me and frame is not None:
                space = frame.f_globals
                at = address(space)
                if at not in kinds:
                    kinds[at] = self._kind_of(frame, own), space
                kind = kinds[at][0]
                if kind == _HOST:
                    frame = behind(frame)
                    continue
                if kind == _LIBRARY:
                    lines.add((at, frame.f_lineno or 0))
                    if at not in self._libraries:
                        # Also where it is being imported: what a call that runs now keeps goes
                        # into it only as the call ends.
                        self._libraries[at] = space, state(space)
                frame = frame.f_back
        self._ways |= lines
        return lines

    def is_of_one_place(self, path: str) -> bool:
        """Whether one place in the code asked for it each time, as `while not path.exists()`."""
        return bool(self._places.get(path))

    def _kind_of(self, frame: types.FrameType, own: tuple[str, ...]) -> int:
        """Of the module, also for code that it made itself (`<string>`). Python tells each hook
        when somebody takes the code of a frame, so that is asked once for a module."""
        code = frame.f_code.co_filename
        file = code if code.startswith(IMPORTS) else frame.f_globals.get("__file__")
        if not isinstance(file, str):
            file = code
        if file.startswith(own):
            return _HOST
        if file.startswith(_KEEP_NOTHING):
            return _OTHER
        if file == _SETS_LOGGERS:
            return _SETS
        if file.startswith(_HOLD_NO_ANSWER) or file.endswith(_LIBRARIES_HOLD_NO_ANSWER):
            return _PYTHON
        return _PROJECT if self._is_of_project(file) else _LIBRARY

    def imported(self, name: str) -> None:
        """The import system is done with this module."""
        module: Any = sys.modules.get(name)
        if not issubclass(type(module), types.ModuleType):
            return
        space, at = names_in(module), address(names_in(module))
        if isinstance(file := space.get("__file__"), str) and self._is_of_project(file):
            self._threads_of_imports |= (
                sys._current_frames().keys() - self._threads - {self._thread}
            )
            self._for_imports[whole(file)] = {_ANYBODY}
            self._new[at] = space
            self._names_of_new.add(name)
            self._reach.imported(space)
        elif at in self._libraries and self._libraries[at][1] is None:
            self._libraries[at] = space, state(space)

    def is_for_import(self, variable: str) -> bool:
        """Whether a module of the project asked for it as it was imported."""
        return variable in self._variables_for_imports

    def importers(self, what: str, *, is_left: bool = False) -> Set[str]:
        """The modules of the project whose import alone asked for this path or variable: none where
        somebody else did too, a library can hold it, or nobody can tell. With `is_left`, those for
        whose import it is left to later stages, whether the stage's own code asked too or not."""
        names = self._for_imports.get(what) or self._variables_for_imports.get(what)
        if not names or (_OWN in names and not is_left):
            return frozenset()
        if what in self._told:
            return frozenset()
        return frozenset() if self.is_in_a_library(what) else names - {_OWN}

    def asked_for_imports(self) -> Set[str]:
        return self._for_imports.keys() | self._variables_for_imports.keys()

    def is_told(self, path: str) -> None:
        """By C code or a program."""
        self._told.add(path)

    def reaches(self, modules: Set[str]) -> Set[str]:
        return self._reach.reaches(modules)

    def names_of_new(self) -> set[Name]:
        """The project's modules that the stage imported, each as whatever name in it."""
        return {(at, None) for at in [*self._new]}

    def is_kept(self, path: str) -> bool | None:
        """Whether it was looked at for a module of the project that was imported, or a library
        holds it. None where nobody knows who looked, as for what C code read."""
        return True if path in self._for_imports else self.is_in_a_library(path)

    def is_in_a_library(self, path: str) -> bool | None:
        """Whether one of the libraries that looked at it holds something else now, or did so while
        it was imported. An answer that a function keeps is one of the file only if the look was
        made in that function, which counts its call before it runs: else it is one for what the
        function was given. That function can run in another thread as the look is made. And a
        look of another thread can be for a call that comes later and gets what it found through
        something that holds nothing again by then: there each answer counts that a library on the
        way to the look keeps."""
        if path in self._kept_for_all:
            return True
        if (askers := self._askers.get(path)) is None:
            return None
        lines = self._lines.get(path, set[tuple[int, int]]())
        by_others = self._by_others.get(path, _NOBODY)
        if any(self._holds_other(at, None if at in by_others else lines) for at in askers):
            return True
        return any(self._holds_answer(at, lines) for at in [*self._beside_of.get(path, ())])

    def is_library_other(self, *, is_unknown: bool = False) -> bool:
        """`is_unknown`: whether it can hold what C code read, in whatever function."""
        lines = None if is_unknown else self._ways
        return any(
            self._holds_other(at, lines) if at in self._asking else self._holds_answer(at, lines)
            for at in [*self._libraries]
        )

    def _change(self, at: int) -> Change | None:
        if at not in self._others:
            space, before = self._libraries[at]
            self._others[at] = None if before is None else change(before, state(space))
        return self._others[at]

    def _holds_other(self, at: int, lines: set[tuple[int, int]] | None) -> bool:
        if (other := self._change(at)) is None or not other.is_only_answers:
            return True
        looked = [*(lines or self._ways)]  # another thread can still put one more there
        return (lines is None and other.is_any) or any(
            space == one.space and one.first <= line <= one.last
            for one in other.answers
            for space, line in looked
        )

    def _holds_answer(self, at: int, lines: set[tuple[int, int]] | None) -> bool:
        """Of a library that ran in another thread as something was looked at: whether a function
        of it that ran then keeps another answer now. What else it holds, it did not get from the
        look. Where nobody can tell what it keeps, all of it counts."""
        other = self._change(at)
        looked = [*(self._ways if lines is None else lines)]
        if other is None or not other.is_known:
            return lines is None or any(space == at for space, _ in looked)
        return (lines is None and bool(other.answers)) or any(
            space == one.space and one.first <= line <= one.last
            for one in other.answers
            for space, line in looked
        )

    @property
    def left(self) -> list[Left]:
        """What each earlier stage left that a later one gets by a name."""
        return self._reach.left

    def taken(self) -> list[Left]:
        """What of that the stage could get at."""
        return self._reach.taken()

    def leaves(
        self, variables: Iterable[str], *, is_between: bool = False
    ) -> tuple[set[Name], set[int]] | None:
        """The names and the things by which a later stage gets what this one left. None where that
        can be without one, as for the `variables` that the project's own code set. Where it
        `is_between` two stages, the host fills the classes that it sends, from what it sent."""
        by_name = self._reach.leaves()
        # A class that is gone holds nothing for anybody.
        is_in_sent = not is_between and any(
            self._sent.get(at) != state for at, state in _of_sent().items()
        )
        is_in_variable = not self._changed.isdisjoint(map(os.fsencode, variables))
        return None if is_in_sent or is_in_variable else by_name

    def is_over(self) -> None:
        self._reach.forget()

    def _is_heard_of(self, file: str) -> bool:
        return self._is_of_project(file) and not file.startswith(_KEEP_NOTHING)

    def _spaces(self, *, is_sure: bool = False) -> dict[int, Space]:
        """The names of the project's modules. Where it `is_sure`, also if somebody put a module
        into the place of another one, for which each has to be looked at."""
        is_same = self._imported == len(sys.modules)
        if is_sure:
            now = hash(tuple(map(address, list(sys.modules.values()))))
            is_same, self._in_place = is_same and self._in_place == now, now
        if not is_same:
            self._imported = len(sys.modules)
            modules = [
                (address(module), names_in(module))
                for module in list(sys.modules.values())
                if issubclass(type(module), types.ModuleType)
            ]
            self._modules = {
                at: space
                for at, space in modules
                if isinstance(file := space.get("__file__"), str) and self._is_of_project(file)
            }
        return self._modules


def _note_importer(
    asked: dict[str, set[str]], what: str, askers: _Askers, *, is_first: bool
) -> None:
    """`is_first`: whether nobody in this stage asked for it before."""
    if askers.imports:
        names = asked.setdefault(what, set() if is_first else {_OWN})
        names.update(askers.importers or {_ANYBODY})
    elif what in asked:
        asked[what].add(_OWN)


def _is_one_place(one: _Place, other: _Place, way: list[types.FrameType]) -> bool:
    """Python has the condition of a `while` twice, for its first turn and for all others. `way` has
    the calls of `other`."""
    if [at[:2] for at in one] != [at[:2] for at in other]:
        return False
    for (*_, first), (*_, second), frame in zip(one, other, way, strict=True):
        if first != second:
            where = list(frame.f_code.co_positions())
            if where[first // 2 :][:1] != [where[second // 2]] or None in where[second // 2]:
                return False
    return True


def _of_sent() -> dict[int, object]:
    """The states of the classes that cloudpickle sent without their module. It knows them again,
    and fills them anew each time it takes one out. They must not live longer for this look."""
    pickles = sys.modules.get("cloudpickle.cloudpickle")
    sent: Mapping[Any, Any] = getattr(pickles, "_DYNAMIC_CLASS_TRACKER_BY_ID", {})
    classes = [one for one in list(sent.values()) if isinstance(one, type)]  # or a `TypeVar`
    return {address(one): state(names_of(one)) for one in classes}


def _variables() -> dict[bytes, bytes]:
    return getattr(os.environ, "_data", {})
