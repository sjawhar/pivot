"""What the code of a stage can get at in the modules of the project, and what of that it changed.

A module can keep what it read for the first stage, such as a table that is loaded once. Code gets
at such a thing by a name. So as each piece of the project's code runs for the first time in a
stage, what its names lead to is noted, and it is compared when the stage is over. What a line of
that code assigns counts whatever came out.

A host can send each stage a copy of a module. Nobody else gets what the stage leaves there. But
such a copy leads to things that stay: modules, classes, functions that keep their answers.
"""

from __future__ import annotations

import collections
import importlib.machinery
import inspect
import itertools
import sys
import threading
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Set
from typing import Any, NamedTuple

from incremental_watch._assigns import Target, targets
from incremental_watch._heard import heard
from incremental_watch._hooks import caller
from incremental_watch._things import (
    CACHED,
    Name,
    Space,
    Things,
    TooMuchError,
    address,
    all_in,
    is_being_imported,
    is_part,
    is_shared,
    module_of,
    names_in,
)

# With one of these, code gets at a name that it does not have: in any module, in its own one, and
# in one that it has in its hand.
_IN_ALL = frozenset(
    "__import__ __subclasses__ get_objects getmodule import_module locate modules resolve_name".split()
)
_IN_ITS_OWN = frozenset("__dict__ __globals__ eval exec f_globals globals vars".split())
_IN_ONE = _IN_ITS_OWN.union(
    "__getattribute__ attrgetter delattr getattr getmembers methodcaller setattr".split()
)
# An assignment to `self.x` can be to another object each time. So often a line is heard for that.
_MOST_TIMES = 10
_MOST_CODE = 20_000  # so much is read once for all stages
# So many seconds one thread waits for another here. Python stops a thread for good as it ends, and
# a fork has only one, so that some wait would never end.
_LONGEST_WAIT = 1.0
_C_CODE = tuple(importlib.machinery.EXTENSION_SUFFIXES)


class _Code(NamedTuple):
    """What is the same each time that it runs."""

    asked: frozenset[str]
    tails: frozenset[str]
    is_method: bool
    is_all: bool
    is_all_of_one: bool
    is_all_of_all: bool
    targets: dict[int, list[Target]]


def _read(code: types.CodeType) -> _Code:
    first, _, more = code.co_qualname.partition(".")
    asked = frozenset((*code.co_names, first))
    return _Code(
        asked,
        frozenset(map(_tail, asked)),
        is_method=bool(more and code.co_argcount),
        is_all=not _IN_ITS_OWN.isdisjoint(asked),
        is_all_of_one=not _IN_ONE.isdisjoint(asked),
        is_all_of_all=not _IN_ALL.isdisjoint(asked),
        targets=targets(code),
    )


class Left(NamedTuple):
    """What one stage changed for those after it, and what it used, for whoever gets at that."""

    names: set[Name]
    things: set[int]
    used: Any


class _Own(NamedTuple):
    """Code of the project that ran for the stage itself, and not only as a module was imported."""

    space: Space
    # The classes and modules that it was given, and what it has of the one that made it.
    values: list[Any]
    read: _Code
    is_all: bool


class _Asked:
    """For what the stage looks in a module: for all that is there, where `names` is None."""

    def __init__(self, space: Space) -> None:
        self.space = space
        self.names: set[str] | None = set()
        self.modules: dict[str, Space] = {}  # the project's modules among them


class _Handed(Things):
    """Only which things there are. What they hold can change, and is not compared."""

    def _content(self, value: Any, kind: type) -> object:
        return None

    def _pin(self, value: Any, size: int) -> None:
        pass


class Reach:
    """What a stage can get at. `modules` gives the names of each module of the project."""

    def __init__(
        self, is_of_project: Callable[[str], bool], modules: Callable[..., Mapping[int, Space]]
    ) -> None:
        self._is_of_project, self._modules = is_of_project, modules
        self._files: dict[str, bool] = {}
        self._found: object = None  # what `modules` gave
        self._at_begin: object = None
        self._known: dict[int, Space] = {}  # the same, by the addresses of the names
        self._came: set[int] = set()  # those from before the stage, or that it imported
        self._by_name: dict[object, Space] = {}
        self._by_tail: dict[str, list[Space]] = {}  # and by the last part of their names
        self._not_heard: list[Space] = []  # and those of them that are C code
        self._of_project: set[object] = set()  # how they are called
        # A copy of some code is equal to it.
        self._codes: dict[tuple[types.CodeType, str], _Code] = {}
        self.left: list[Left] = []
        # What one thread is still about to look at, another one would take for looked at, and could
        # change it unseen. A finalizer can run in the midst of this, in the same thread.
        self._turn = threading.RLock()
        self.forget()

    def forget(self) -> None:
        """The stage is over, and what it had in its hands can go."""
        self._is_known = False  # whether it is heard what runs, and some of it was the project's
        self._is_too_much = False
        self._is_open = False  # whether a thread goes on that can still leave something
        self._before = self._things()
        self._after: Things | None = None
        # The code that ran. While it is here, nothing else gets its address.
        self._ran: dict[int, tuple[types.CodeType, _Code]] = {}
        self._inner: set[int] = set()  # and the code that lies in it
        self._own: list[_Own] = []
        # The addresses of what the host or a library handed to it, and not the things: a large table
        # would stay in memory until the end. None if it was too much. And which modules made some.
        self._handed: set[int] | None = set()
        self._handed_by: set[str | None] = set()
        self._for_import: dict[int, types.CodeType] = {}  # what ran only as a module was imported
        self._heard_for_import: list[types.CodeType] = []  # which is not heard when it runs again
        self._being_imported: dict[int, Space] = {}
        self._asked: dict[int, _Asked] = {}  # by the address of the module's names
        self._asked_in_copies: dict[int, _Asked] = {}
        self._in_things: dict[int, Space] = {}  # the modules to which things lead
        self._stay: dict[int, tuple[Space, str]] = {}  # each value of a name there, by its address
        self._values: list[Any] = []
        self._times = collections.Counter[tuple[int, int]]()
        self._assigned_names: set[tuple[int, str | None]] = set()  # None is each name there
        self._assigned_things: set[int] = set()
        self._known_at_import: dict[int, int] = {}  # of each new module: how many things were
        self._imports: list[Things] = []  # and what was there after that, so that it is pinned

    def _things(self) -> Things:
        return Things(self._of_project.__contains__)

    def _takes_its_turn(self) -> bool:
        """Whether no other thread is at this now. If one stays, nobody knows what it had."""
        if self._turn.acquire(timeout=_LONGEST_WAIT):
            return True
        self._is_too_much = True
        return False

    def begin(self, *, is_between: bool = False) -> None:
        """A stage begins, and its code is heard from now on. Where it `is_between` two stages, it
        is no wonder that none of the project's code runs."""
        is_alone = self._takes_its_turn()
        try:
            self.forget()
            if len(self._codes) > _MOST_CODE:
                self._codes.clear()
            self._find_modules(is_sure=True)
            self._at_begin, self._came = self._found, {*self._known}
            self._is_too_much = not is_alone
            if not heard.begin(self):
                return
            if is_between:
                self._is_known = True
            for thread, frame in sys._current_frames().items():
                while thread != threading.get_ident() and frame is not None:
                    self._runs(frame.f_code, frame)
                    frame = frame.f_back
        except Exception:  # as in `starts`
            self._is_too_much = True
        finally:
            if is_alone:
                self._turn.release()

    def end(self, *, is_open: bool) -> None:
        heard.end()
        self._is_open = is_open

    def hears_no_more(self) -> None:
        self._is_too_much = True

    def is_in_a_fork(self) -> None:
        heard.end()
        if self._turn.acquire(blocking=False):
            self._turn.release()
        else:  # it was the turn of a thread that is not here
            self._turn = threading.RLock()

    def is_of_library(self, code: types.CodeType) -> bool:
        """Whether it is so wherever it runs, which nobody can say of code that was made of a text."""
        file = code.co_filename
        if file.startswith("<"):
            return file.startswith("<frozen ")
        if (is_own := self._files.get(file)) is None:
            try:
                is_own = self._files[file] = self._is_of_project(file)
            except Exception:
                self._is_too_much = is_own = True
        return not is_own

    def starts(self, code: types.CodeType) -> None:
        if self._is_too_much or not self._takes_its_turn():
            return
        try:
            if (at := address(code)) not in self._ran or at in self._for_import:
                self._runs(code, caller(2))
        except Exception:  # it would be one of the project's own code
            self._is_too_much = True
        finally:
            self._turn.release()

    def _runs(self, code: types.CodeType, frame: types.FrameType) -> None:
        if self._is_too_much or self.is_of_library(code):
            return
        space = frame.f_globals
        if code.co_filename.startswith("<"):  # made of a text, in the module that it is for
            file = space.get("__file__")
            is_own = file is None or (isinstance(file, str) and self._is_of_project(file))
            if not is_own:
                return
        self._is_known = True
        try:
            self._note(code, frame, space)
        except TooMuchError:
            self._is_too_much = True

    def _runs_for_import(
        self, code: types.CodeType, frame: types.FrameType, space: Space
    ) -> bool:
        if code.co_name == "<module>" and is_being_imported(space):
            self._being_imported[address(space)] = space
            return True
        back = frame.f_back if self._being_imported else None
        while back is not None:
            if back.f_code.co_name == "<module>" and address(back.f_globals) in self._being_imported:
                return True
            back = back.f_back
        return False

    def _note(self, code: types.CodeType, frame: types.FrameType, space: Space) -> None:
        if not self._runs_for_import(code, frame, space):
            self._for_import.pop(address(code), None)
        else:
            self._heard_for_import.append(code)
            if address(code) in self._ran:
                return
            self._for_import[address(code)] = code
        if (read := self._codes.get((code, code.co_qualname))) is None:
            read = self._codes[code, code.co_qualname] = _read(code)
        # Of a function that another one made, and for which nobody who ran had a name.
        is_strange = bool(code.co_freevars) and address(code) not in self._inner
        self._ran[address(code)] = code, read
        self._inner.update(address(one) for one in code.co_consts if type(one) is types.CodeType)
        self._find_modules()
        self._of_project.add(space.get("__name__"))
        if code.co_name == "<module>":
            self._known_at_import[address(space)] = len(self._before.holds)
        if read.is_method:  # it can be that of another class
            one = frame.f_locals.get(code.co_varnames[0])
            kind = one if issubclass(type(one), type) else type(one)
            self._ask_at_home(module_of(kind), _qualified(kind))
        back = frame.f_back
        is_from_outside = back is None or address(back.f_code) not in self._ran
        if is_from_outside:
            # The host or a library calls it, which need not have it by the name in its code.
            if names := {name for name in all_in(space) if _code_of(space.get(name)) is code}:
                read = read._replace(asked=read.asked | names)
        if is_strange and address(space) in self._known:
            values = [frame.f_locals.get(name) for name in code.co_freevars]
            self._values += values
            self._before.follow(values)
        others = [one for tail in read.tails for one in self._by_tail.get(tail, ())]
        if read.is_all_of_all:
            others += self._known.values()
        self._look(space, others, read, is_all=is_strange or read.is_all)
        if address(code) not in self._for_import:
            given = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
            values = [frame.f_locals.get(name) for name in (*given, *code.co_freevars)]
            kinds = [one if issubclass(type(one), type) else type(one) for one in values]
            kinds += [one for one in values if _is_module(one)]
            if is_from_outside and address(space) in self._known:
                flags = inspect.CO_VARARGS, inspect.CO_VARKEYWORDS
                more = sum(bool(code.co_flags & flag) for flag in flags)
                names = code.co_varnames[: len(given) + more]
                self._hand([frame.f_locals.get(name) for name in names])
            values = [*kinds, *(values[len(given) :] if is_strange else ())]
            self._own.append(_Own(space, values, read, is_strange or read.is_all))
        if read.targets:
            heard.hears_lines(code)

    def _hand(self, values: list[Any]) -> None:
        """The host or a library gives it these, and with them all that is in them."""
        if self._handed is None:
            return
        things = _Handed(self._of_project.__contains__)
        things.others = []
        try:
            things.follow(values)
        except TooMuchError:
            self._handed = None
            return
        inner = (at for held in things.holds.values() if type(held) is tuple for at in held[1:])
        self._handed.update(map(address, values), things.holds, inner)
        self._handed_by |= _makers(things)

    def comes_to(self, code: types.CodeType, line: int) -> bool:
        """It is heard before the line runs, and so also if that fails."""
        try:
            if (ran := self._ran.get(address(code))) is None:  # code of a text, for a library here
                return True
            self._times[address(code), line] += 1
            is_same = [self._assigns(one, caller(2)) for one in ran[1].targets.get(line, ())]
            return all(is_same) or self._times[address(code), line] >= _MOST_TIMES
        except Exception:
            self._is_too_much = True
            return True

    def _assigns(self, target: Target, frame: types.FrameType) -> bool:
        """Whether the same is assigned each time."""
        space = frame.f_globals
        if target.root is None:
            if frame.f_code.co_flags & inspect.CO_NEWLOCALS or frame.f_locals is space:
                self._assigned_names.add((address(space), target.name))
            return True
        value = (frame.f_locals if target.is_local else space).get(target.root)
        for name in target.path:
            if (inner := _attribute(value, name)) is None:
                break
            value = inner
        if issubclass(type(value), types.ModuleType):
            self._assigned_names.add((address(names_in(value)), target.name))
        elif type(value) is types.FunctionType:  # to what it gives, and that it names
            named = map(value.__globals__.get, value.__code__.co_names)
            self._assigned_things.update(map(address, named))
        else:
            self._assigned_things.add(address(value))
        return not target.is_local

    def _find_modules(self, *, is_sure: bool = False) -> None:
        if (found := self._modules(is_sure=is_sure)) is self._found:
            return
        self._found, self._not_heard = found, list[Space]()
        self._stay.clear()
        self._known = {address(space): space for space in found.values()}
        self._by_name = {space.get("__name__"): space for space in found.values()}
        self._by_tail = collections.defaultdict(list)
        for space in found.values():
            self._of_project.add(space.get("__name__"))
            self._by_tail[_tail(str(space.get("__name__")))].append(space)
            if str(space.get("__file__")).endswith(_C_CODE):
                self._not_heard.append(space)

    def _look(self, space: Space, others: list[Space], read: _Code, *, is_all: bool) -> None:
        """Also in each module to which a name leads."""
        left = [(one, True) for one in self._not_heard]
        left += [(one, read.is_all_of_one) for one in others]
        left.append((space, is_all))
        done = dict[int, bool]()
        while left:
            space, is_all = left.pop()
            at = address(space)
            if at in done and (done[at] or not is_all):
                continue
            done[at] = is_all
            ask = self._ask if at in self._known else self._ask_in_copy
            left += [
                (one, read.is_all_of_one) for one in ask(space, None if is_all else read.asked)
            ]
            left = left or [
                (one, read.is_all_of_one)
                for where, one in [*self._in_things.items()]
                if where not in done
            ]

    def _ask(self, space: Space, names: Set[str] | None) -> list[Space]:
        """Gives the names of the modules to which these lead."""
        asked = self._asked.setdefault(address(space), _Asked(space))
        # A name for which somebody asked already can have another value by now.
        new: Iterable[str] = ()
        if asked.names is not None and names is None:
            new, asked.names = [one for one in all_in(space) if one not in asked.names], None
        elif asked.names is not None and names is not None:
            new = names - asked.names
            asked.names |= names
        for name, module in self._before.look_at(space, new):
            if address(names_in(module)) in self._known:
                asked.modules[name] = names_in(module)
        for module in self._before.modules:
            if (where := address(names_in(module))) in self._known:
                self._in_things[where] = names_in(module)
        self._before.modules.clear()
        given = [*asked.modules] if names is None else asked.modules.keys() & names
        return [asked.modules[name] for name in given]

    def _ask_in_copy(self, space: Space, names: Set[str] | None) -> list[Space]:
        """What is no copy there is one of those things for which pickle has only a name: each has
        one in a module that stays."""
        asked = self._asked_in_copies.setdefault(address(space), _Asked(space))
        assert asked.names is not None
        names = {*all_in(space)} if names is None else names
        copy = self._things()
        copy.others = []
        for name, module in copy.look_at(space, names - asked.names):
            if address(names_in(module)) in self._known:
                asked.modules[name] = names_in(module)
        asked.names |= names
        for module in copy.modules:
            if (where := address(names_in(module))) in self._known:
                self._in_things[where] = names_in(module)
        for value in copy.others:
            if issubclass(type(value), type):
                self._ask_at_home(module_of(value), _qualified(value))
            elif type(value) is CACHED:
                own = vars(value)
                self._ask_at_home(own.get("__module__"), own.get("__qualname__"))
            elif type(value) is not types.FunctionType:  # and of that the code is heard
                if (found := self._values_that_stay().get(address(value))) is not None:
                    self._ask(found[0], {found[1]})
        return [asked.modules[name] for name in asked.modules.keys() & names]

    def _ask_at_home(self, module: object, name: object) -> None:
        """In the module where it is from, if that stays."""
        if (home := self._by_name.get(module)) is not None:
            self._ask(home, {str(name).partition(".")[0]})

    def _values_that_stay(self) -> dict[int, tuple[Space, str]]:
        if not self._stay:
            self._stay = {
                address(space[name]): (space, name)
                for space in self._known.values()
                for name in all_in(space)
                if name in space
            }
        return self._stay

    def imported(self, space: Space) -> None:
        """The stage imported this module of the project. What the import put there is no change."""
        if not self._takes_its_turn():
            return
        try:
            self._note_import(space)
        finally:
            self._turn.release()

    def _note_import(self, space: Space) -> None:
        self._find_modules()
        where = address(space)
        # Python says that it is over while the module still counts as being imported.
        self._being_imported = {
            at: one
            for at, one in self._being_imported.items()
            if at != where and is_being_imported(one)
        }
        if self._heard_for_import and not self._being_imported:
            again, self._heard_for_import = self._heard_for_import, []
            heard.hears_again(again)
        self._came.add(where)
        for name in [name for name in [*self._before.names] if name[0] == where]:
            del self._before.names[name]
        self._assigned_names = {one for one in [*self._assigned_names] if one[0] != where}
        asked = self._asked.setdefault(where, _Asked(space))
        if asked.names is not None:
            asked.names.update(*(read.asked for _, read in [*self._ran.values()]))
        now = self._things()
        try:
            now.look_at(space, all_in(space) if asked.names is None else [*asked.names])
        except TooMuchError:
            self._is_too_much = True
        self._before.names.update(now.names)
        noted, known = self._before.holds, self._known_at_import.get(where, 0)
        for at in [at for at in [*noted][known:] if at in now.holds]:
            del noted[at]
        for at in now.holds.keys() - noted.keys():
            noted[at] = now.holds[at]
            self._assigned_things.discard(at)
        self._imports.append(now)

    def _is_unknown(self) -> bool:
        if not self._is_known or self._is_too_much:
            return True
        if self._after is None and self._takes_its_turn():
            try:
                self._look_again()
            finally:
                self._turn.release()
        return self._is_too_much

    def _look_again(self) -> None:
        """At all that was looked at, as the stage left it."""
        now = self._modules(is_sure=True)
        if now is not self._at_begin and any(
            address(space) not in self._came for space in now.values()
        ):
            self._is_too_much = True  # somebody put it there without an import
            return
        after = self._after = self._things()
        try:
            after.follow(self._values)
            for one in [*self._asked.values()]:
                names = all_in(one.space) if one.names is None else [*one.names]
                after.look_at(one.space, names)
        except Exception:  # TooMuchError, or a fault here: the stage is none the worse
            self._is_too_much = True
        self._values.clear()

    def taken(self) -> list[Left]:
        """What of that which earlier ones changed the stage could get at."""
        if not self.left or self._is_unknown() or self._after is None:
            return [*self.left]
        things = self._before.holds.keys() | self._after.holds
        return [
            one
            for one in self.left
            if not one.things.isdisjoint(things) or any(itertools.starmap(self._has, one.names))
        ]

    def reaches(self, modules: Set[str]) -> Set[str]:
        """At which of these modules of the project the stage's own code got: by a name, or by
        something that the module made or has. What ran only as a module was imported is left out.
        All of them where nobody knows what ran, and each that is there no more."""
        if self._is_unknown():
            return modules
        try:
            return self._reached(modules)
        except Exception:  # TooMuchError, or a fault here: the stage is none the worse
            return modules

    def _reached(self, modules: Set[str]) -> Set[str]:
        if self._handed is None:
            return modules
        self._find_modules()
        things, found = self._things(), {*self._handed_by}
        things.others = []
        for own in self._own:
            things.follow([*own.values])
        was = list[int]()  # there before the stage's own code could put something else in its place
        for space, names in self._named_by_own():
            found.add(_name_of(space))
            things.look_at(space, names)
            was += [self._before.names.get((address(space), name), 0) for name in names]
            functions = [one for one in map(space.get, names) if type(one) is types.FunctionType]
            found |= {_home_of(one) for one in functions}
        found |= _makers(things)
        by_name = {(name, at) for (_, name), at in things.names.items()}
        got = {at for held in things.holds.values() if type(held) is tuple for at in held[1:]}
        got |= things.holds.keys() | things.names.values() | self._handed
        while was:
            if (at := was.pop()) not in got:
                got.add(at)
                held = self._before.holds.get(at)
                was += held[1:] if type(held) is tuple else ()
        known = {_name_of(space): space for space in self._known.values()}
        libraries = [names_in(one) for one in list(sys.modules.values()) if _is_module(one)]
        libraries = [space for space in libraries if address(space) not in self._known]
        for module in modules & known.keys() - found:
            for name in all_in(known[module]):
                value = known[module].get(name)
                if _is_module(value) or _home_of(value) not in (module, None):
                    continue
                is_got = (name, address(value)) in by_name or (
                    address(value) in got and not is_shared(value)
                )
                if is_got and not _is_lent(name, value, libraries):
                    found.add(module)
                    break
        return modules & found | modules - known.keys()

    def _named_by_own(self) -> Iterator[tuple[Space, list[str]]]:
        """In each module the names by which the stage's own code can have got something there."""
        done = set[tuple[int, int]]()
        for own in self._own:
            of_others = None if own.read.is_all_of_one else own.read.asked
            left = [(one, None) for one in self._not_heard]
            near = (one for tail in own.read.tails for one in self._by_tail.get(tail, ()))
            left += [(one, of_others) for one in near]
            left += [(one, of_others) for one in self._known.values() if own.read.is_all_of_all]
            left.append((own.space, None if own.is_all else own.read.asked))
            while left:
                space, asked = left.pop()
                if (key := (address(space), address(asked))) in done:
                    continue
                done.add(key)
                names = [*asked] if asked is not None else all_in(space)
                yield space, names
                inner = [names_in(one) for one in map(space.get, names) if _is_module(one)]
                left += [(one, of_others) for one in inner if address(one) in self._known]

    def _has(self, at: int, name: str | None) -> bool:
        asked = self._asked.get(at)
        return asked is not None and (name is None or asked.names is None or name in asked.names)

    def _is_part(self, at: int, name: str | None) -> bool:
        """That a module is in its package now is no news: whoever needs it imports it."""
        space = self._asked[at].space if at in self._asked else {}
        value = space.get(name)
        is_module = issubclass(type(value), types.ModuleType)
        return is_module and is_part(value, space.get("__name__"), name)

    def leaves(self) -> tuple[set[Name], set[int]] | None:
        """What the stage changed for those after it. None where nobody knows that."""
        if self._is_open or self._is_unknown() or self._after is None:
            return None
        names, things = self._after.changed_since(self._before)
        names = {one for one in names if not self._is_part(*one)}
        assigned = {one for one in [*self._assigned_names] if one[0] in self._asked}
        whole = {at for at, name in assigned if name is None}
        names |= {one for one in self._before.names.keys() | self._after.names if one[0] in whole}
        names |= {(at, name) for at, name in assigned if name is not None}
        things |= self._assigned_things & self._before.holds.keys()
        # Such a function counts its call before its code runs, so before anybody looks at it.
        things |= {at for at, code in self._after.cached.items() if code in self._ran}
        return names, things


_qualified: Callable[[type], str] = type.__dict__["__qualname__"].__get__


def _name_of(space: Space) -> str:
    return str(space.get("__name__"))


def _home_of(value: Any) -> str | None:
    """The module that made this class or function. None for all else, of which nobody says it."""
    if type(value) is CACHED:
        value = vars(value).get("__wrapped__")
    if type(value) is types.FunctionType:
        return _name_of(value.__globals__)
    return str(module_of(value)) if issubclass(type(value), type) else None


def _is_lent(name: str, value: Any, libraries: list[Space]) -> bool:
    """Whether a library has it under this name, as `os` has `environ`."""
    return any(name in space and space[name] is value for space in libraries)


def _makers(things: Things) -> set[str | None]:
    """The modules that made some of these, and those that are among them."""
    found: set[str | None] = {_name_of(names_in(module)) for module in things.modules}
    for value in things.others or ():
        found |= {_home_of(value), str(module_of(type(value)))}
    return found


def _is_module(value: Any) -> bool:
    return issubclass(type(value), types.ModuleType)


def _tail(name: str) -> str:
    return name.rpartition(".")[2]


def _code_of(value: Any) -> types.CodeType | None:
    """Of a function, or of one that keeps its answers."""
    value = vars(value).get("__wrapped__") if type(value) is CACHED else value
    return value.__code__ if type(value) is types.FunctionType else None


def _attribute(value: Any, name: str) -> Any:
    """None where it is one that code of the class gives."""
    if issubclass(type(value), types.ModuleType):
        return names_in(value).get(name)
    found = inspect.getattr_static(value, name, None)
    if type(found) is types.MemberDescriptorType:
        return found.__get__(value)
    return None if type(found) is property else found
