"""The names and the things that somebody can get at in modules, to be compared with a later state.

By their addresses: none of the project's own code runs for that.
"""

from __future__ import annotations

import abc
import collections
import contextvars
import functools
import gc
import logging
import re
import sys
import time
import types
import weakref
import zlib
from collections.abc import Callable, Iterable, Mapping
from importlib.machinery import ModuleSpec
from typing import Any, NamedTuple

type Space = Mapping[Any, Any]
# A name, in the module at this address, or each name there.
type Name = tuple[int, str | None]

# From so many things on nobody compares, nor what is in arrays of more bytes than these in all.
_MOST = 200_000
_MOST_BYTES = 1 << 26
# As `id`, of which Python tells each audit hook.
address: Callable[[object], int] = object.__hash__
# Of a class, without the code that its own class can put there.
module_of: Callable[[type], object] = type.__dict__["__module__"].__get__
names_of: Callable[[type], Mapping[str, Any]] = type.__dict__["__dict__"].__get__
_all_of: Callable[[type], tuple[type, ...]] = type.__dict__["__mro__"].__get__
names_in: Callable[[types.ModuleType], Space] = vars(types.ModuleType)["__dict__"].__get__
CACHED = type(functools.lru_cache(lambda: None))
# What each such function has of its own, and what all of them have.
_OF_ITSELF = {"__module__", "__name__", "__qualname__", "__doc__", "cache_parameters"}
_OF_EACH = frozenset(
    address(one) for one in gc.get_referents(functools.lru_cache(len)) if type(one) is not dict
)
# What an abstract class knows of others: of which `isinstance` was asked is no news.
_ABSTRACT = type(vars(abc.ABC)["_abc_impl"])
_LEAVES = {
    _ABSTRACT,
    *(str, bytes, int, float, bool, type(None), re.Pattern, types.CodeType),
    *(types.BuiltinFunctionType, types.GetSetDescriptorType, types.MemberDescriptorType),
}
_MANY = {list, tuple, dict, set, frozenset, collections.deque}
_NOTHING = (None,)  # what a thing holds that leads to no other one
_LEADS_ON = 1 << 14  # `Py_TPFLAGS_HAVE_GC`


class TooMuchError(Exception):
    pass


class Things:
    """The names and the things to which somebody can get, as they are now. `is_followed` says of a
    class by its module whether a stage can leave something in it. With `is_of_one_module`, what
    somebody told a class of another module, such as `Sequence`, is no news of this one."""

    def __init__(
        self, is_followed: Callable[[object], bool], *, is_of_one_module: bool = False
    ) -> None:
        self._is_followed = is_followed
        self._is_of_one_module = is_of_one_module
        self.names: dict[Name, int] = {}  # the address of the value, of each that has one
        self.holds: dict[int, object] = {}  # what is in each thing that can change in its place
        self.modules: list[types.ModuleType] = []  # those in things; nobody follows them here
        self.cached: dict[int, int] = {}  # of each function that keeps its answers: its code
        self.lines: dict[int, Lines] = {}
        self.fixed: set[int] = set()  # those into which nobody can put something: tuples, ...
        self.others: list[Any] | None = None  # if somebody asks: each that is no list or the like
        self._pinned: list[object] = []  # while it is here, nothing else gets its address
        self._count = self._size = 0

    def look_at(self, space: Space, names: Iterable[str]) -> list[tuple[str, types.ModuleType]]:
        """Gives the modules among them, which nobody follows here."""
        where, modules, more = address(space), list[tuple[str, types.ModuleType]](), list[Any]()
        for name in names:
            if (value := space.get(name, self)) is self or (key := (where, name)) in self.names:
                continue
            self.names[key] = at = address(value)
            if _is_plain(value):
                self.holds.setdefault(at, _NOTHING)
            elif issubclass(type(value), types.ModuleType):
                modules.append((name, value))
            else:
                more.append(value)
        if more:
            self.follow(more)
        return modules

    def follow(self, left: list[Any]) -> None:
        while left:
            more = list[Any]()
            for value in left:
                kind, at = type(value), address(value)
                if kind is str or kind is bytes:
                    self._pin(value, len(value))
                elif kind in _LEAVES or value is sys.stdout or value is sys.stderr:
                    self._pinned.append(value)
                elif at not in self.holds:
                    content = None
                    if kind in _MANY:
                        found = self._in_many(value, kind)
                        if kind is tuple or kind is frozenset:
                            self.fixed.add(at)
                    else:
                        if self.others is not None:
                            self.others.append(value)
                        content, found = self._content(value, kind), self._held_by(value, kind)
                    self.holds[at] = (content, *map(address, found))
                    more += found
                    self._count += len(found)
            if self._count > _MOST:
                raise TooMuchError
            left = more

    def _pin(self, value: Any, size: int) -> None:
        if self._size + size > _MOST_BYTES:
            self.holds[address(value)] = hash(value)
        else:
            self._size += size
            self._pinned.append(value)

    def _in_many(self, value: Any, kind: type) -> list[Any]:
        if len(value) > _MOST:
            raise TooMuchError
        if kind is dict and ("__builtins__" in value or "__build_class__" in value):
            return []  # the names of a module
        # `gc.get_referents` would tell each audit hook.
        return [*value, *value.values()] if kind is dict else list(value)

    def _held_by(self, value: Any, kind: type) -> list[Any]:
        if kind is types.FunctionType:
            named = value.__kwdefaults__
            own = [*(value.__defaults__ or ()), *(value.__closure__ or ())]
            return [*own, *(named.values() if named else ()), *value.__dict__.values()]
        if issubclass(kind, types.ModuleType):
            self.modules.append(value)
            return []
        if issubclass(kind, logging.Filterer):
            return []  # it leads to all others, and changes with each message
        if issubclass(kind, type):
            if not self._is_followed(module_of(value)):
                self.fixed.add(address(value))
                return []
            bases = [one for one in _all_of(value) if one is not value]
            named = list(names_of(value).items())
            return [*bases, *(one for name, one in named if not str(name).startswith("__"))]
        if kind is CACHED:
            wrapped = vars(value).get("__wrapped__")
            code = getattr(wrapped, "__code__", None)
            self.cached[address(value)] = address(code)
            if type(wrapped) is types.FunctionType:
                lines = [line for *_, line in wrapped.__code__.co_lines() if line is not None]
                first = wrapped.__code__.co_firstlineno
                self.lines[address(value)] = Lines(
                    address(wrapped.__globals__), first, max([first, *lines])
                )
            named = [one for name, one in vars(value).items() if name not in _OF_ITSELF]
            return [*(one for one in named if not _is_plain(one)), *_answers(value)]
        if kind is contextvars.ContextVar:
            return [value.get(None)]
        if issubclass(kind, weakref.ref):
            return [weakref.ref.__call__(value)]
        if kind.__flags__ & _LEADS_ON:
            return gc.get_referents(value)
        base = _of_kind(kind, "base")  # the array of which another one shows a part
        return [base.__get__(value)] if type(base) is types.GetSetDescriptorType else []

    def _content(self, value: Any, kind: type) -> object:
        if kind is CACHED:
            return CACHED.cache_info(value).misses
        if issubclass(kind, type) and type(names_of(value).get("_abc_impl")) is _ABSTRACT:
            if self._is_of_one_module and not self._is_followed(module_of(value)):
                return None
            return frozenset(map(address, abc._get_dump(value)[0]))  # those that it was told
        if type(_of_kind(kind, "__buffer__")) is not types.WrapperDescriptorType:
            if not kind.__flags__ & _LEADS_ON:
                self._pinned.append(value)
            return None
        try:
            view = memoryview(value)
        except (TypeError, ValueError, BufferError):
            return None
        self._size += view.nbytes
        if self._size > _MOST_BYTES:
            return time.time_ns()
        return zlib.crc32(view if view.c_contiguous else view.tobytes())

    def pins(self) -> list[object]:
        """Those that nobody misses if they live for longer: no object in C that can hold a file."""
        return [one for one in self._pinned if type(one) in _LEAVES]

    def changed_since(self, before: Things) -> tuple[set[Name], set[int]]:
        """The names with another value, and the things that hold something else. What is new is
        in one of those."""
        names = {name for name, at in self.names.items() if before.names.get(name) != at}
        names |= before.names.keys() - self.names.keys()
        return names, {at for at, held in self.holds.items() if before.holds.get(at, held) != held}


def _of_kind(kind: type, name: str) -> Any:
    return next((names_of(one)[name] for one in _all_of(kind) if name in names_of(one)), None)


def _is_plain(value: Any) -> bool:
    """Whether it is a function in which nobody can have left something."""
    return type(value) is types.FunctionType and not (
        value.__defaults__ or value.__closure__ or value.__kwdefaults__ or value.__dict__
    )


def _answers(value: Any) -> list[Any]:
    """The answers that such a function keeps, and what each was for."""
    info = CACHED.cache_info(value)
    if not info.currsize:
        return []
    own, found = vars(value), list[Any]()
    for one in gc.get_referents(value):
        if type(one) is dict and one is not own and len(one) == info.currsize:
            if info.maxsize is None:
                return [*one, *one.values()]
            continue  # it leads to the links of a chain, and each answer is in `found`
        if address(one) not in _OF_EACH and one is not own and one is not own.get("__wrapped__"):
            found.append(one)
    return found


def is_being_imported(space: Space) -> bool:
    spec = space.get("__spec__")
    return type(spec) is ModuleSpec and getattr(spec, "_initializing", False)


def is_shared(value: Any) -> bool:
    """Whether Python can have one such thing for many who made it, such as a short text."""
    kind = type(value)
    if kind is str:
        return len(value) < 2 or sys._is_interned(value)
    if kind is int:
        return -5 <= value <= 256
    if kind in (bytes, tuple, frozenset):
        return len(value) < 2
    return value is None or value is ... or kind is bool


def all_in(space: Space) -> list[str]:
    """But for those of the module itself, as `__file__`."""
    return [name for name in list(space) if not (str(name)[:2] == str(name)[-2:] == "__")]


def is_part(module: types.ModuleType, package: object, name: object) -> bool:
    """Whether the import system puts it into its package under this name."""
    return names_in(module).get("__name__") == f"{package}.{name}"


class State(NamedTuple):
    """All that the names of one module or class lead to. Two that hold too much differ."""

    names: dict[Any, int]
    holds: dict[int, object]
    fixed: set[int]
    lines: dict[int, Lines]
    pins: list[object]
    time: int = 0


class Lines(NamedTuple):
    """Where the code of a function lies: the address of the names of its module, and its lines."""

    space: int
    first: int
    last: int


def state(space: Space) -> State:
    """To be compared with a later one. Of the classes only its own ones are followed, and a module
    that the import system put into its package is no change of that."""
    name = space.get("__module__", space.get("__name__"))
    things = Things(lambda module: module == name, is_of_one_module=True)
    try:
        modules = things.look_at(space, all_in(space))
    except TooMuchError:
        return State({}, {}, set(), {}, [], time.time_ns())
    names = {one: at for (_, one), at in things.names.items()}
    for one, module in modules:
        if is_part(module, name, one):
            del names[one]
    return State(names, things.holds, things.fixed, things.lines, things.pins())


class Change(NamedTuple):
    is_any: bool
    is_only_answers: bool  # of functions that keep them, and nobody can put more into those
    answers: list[Lines]  # where those of them lie that keep something else now
    is_known: bool  # whether neither state held too much to be followed


def change(before: State, now: State) -> Change:
    other = {at for at in before.holds.keys() & now.holds if before.holds[at] != now.holds[at]}
    new = now.holds.keys() - before.holds.keys() - now.fixed
    is_same = before.time == now.time and before.names == now.names
    return Change(
        bool(other) or not is_same,
        is_same and not new and other <= now.lines.keys(),
        [lines for at, lines in now.lines.items() if at in other],
        not (before.time or now.time),
    )
