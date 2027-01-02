"""On which lines a piece of code assigns something that others can get at, and where that is.

What a stage read can be what was there before: 5 for 5. Then no comparison finds a change, but the
next time that file can say 6. So an assignment counts whatever came out. One that can only ever
give the same constant says nothing about a file.
"""

from __future__ import annotations

import bisect
import collections
import dis
import types
from typing import NamedTuple


class Target(NamedTuple):
    """`root.path[0].path[1]`, and what of it is assigned: an attribute with this name or, where
    that is None, something in it. Without a root, it is a name of the module, or each of them."""

    root: str | None
    is_local: bool
    path: tuple[str, ...]
    name: str | None


type _Thing = tuple[str, bool, tuple[str, ...], int]


def _numbers(*names: str) -> frozenset[int]:
    # The compiler has some more of its own, which no code has in the end.
    return frozenset(one for name in names if (one := dis.opmap.get(name, 256)) < 256)


_EXTENDED, _CACHE = dis.opmap["EXTENDED_ARG"], dis.opmap["CACHE"]
_TO_NAME = _numbers("STORE_GLOBAL", "DELETE_GLOBAL", "STORE_NAME", "DELETE_NAME")
_TO_ATTRIBUTE = _numbers("STORE_ATTR", "DELETE_ATTR")
# With how many values above the thing itself.
_TO_ITEM = {
    **dict.fromkeys(_numbers("STORE_SUBSCR", "DELETE_SUBSCR"), 1),
    **dict.fromkeys(_numbers("STORE_SLICE"), 2),
}
_ALL = (*_TO_NAME, *_TO_ATTRIBUTE, *_TO_ITEM)
_DELETES = _numbers("DELETE_GLOBAL", "DELETE_NAME", "DELETE_ATTR", "DELETE_SUBSCR")
# These leave no trace in a thing that has it already.
_METHODS = frozenset("__setattr__ __setitem__ add difference_update discard fill update".split())
_SETTERS = frozenset(("setattr", "delattr"))

_ATTRIBUTE = _numbers("LOAD_ATTR", "LOAD_METHOD")
_GLOBAL, _NAME = _numbers("LOAD_GLOBAL"), _numbers("LOAD_NAME")
_LOCAL = _numbers("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_DEREF")
_LOCALS = _numbers("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW")
_LOCAL_LAST = _LOCALS | _numbers("STORE_FAST_LOAD_FAST")
_CONSTANT = _numbers("LOAD_CONST", "LOAD_SMALL_INT", "IMPORT_NAME", "IMPORT_FROM")
_CALL, _SWAP = _numbers("CALL"), _numbers("SWAP")
_JUMPS = tuple(one for one in dis.hasjump if one < 256 and "BACKWARD" not in dis.opname[one])
# After one of these nobody can say by counting which value is which.
_UNCLEAR = frozenset(dis.hasjump) | _numbers("COPY", "SWAP", "END_FOR", "POP_ITER")


class _Code:
    def __init__(self, code: types.CodeType) -> None:
        text = code.co_code
        self._code, self.operations, self._arguments = code, text[::2], text[1::2]
        self._starts, self._lines = list[int](), list[int]()
        for start, _, line in code.co_lines():
            self._starts.append(start // 2)
            self._lines.append(line or 0)
        self._joined: set[int] | None = None  # to where another way leads

    def argument(self, at: int) -> int:
        value, shift = self._arguments[at], 8
        while at and self.operations[at - 1] == _EXTENDED:
            at -= 1
            value |= self._arguments[at] << shift
            shift += 8
        return value

    def before(self, at: int) -> int:
        at -= 1
        while at >= 0 and self.operations[at] in (_CACHE, _EXTENDED):
            at -= 1
        return at

    def after(self, at: int, skipped: tuple[int, ...] = (_CACHE, _EXTENDED)) -> int:
        at += 1
        while at < len(self.operations) and self.operations[at] in skipped:
            at += 1
        return at

    def name(self, at: int) -> str:
        shift = 1 if self.operations[at] in _ATTRIBUTE or self.operations[at] in _GLOBAL else 0
        return self._code.co_names[self.argument(at) >> shift]

    def local(self, number: int) -> str:
        return self._code._varname_from_oparg(number)  # type: ignore[attr-defined]

    def line(self, at: int) -> int:
        return self._lines[bisect.bisect_right(self._starts, at) - 1]

    def constant(self, at: int) -> object:
        """What says which constant this is, if it can be nothing else."""
        if at < 0 or self.operations[at] not in _CONSTANT:
            return None
        if self._joined is None:
            self._joined = {
                self.after(jump, (_CACHE,)) + self.argument(jump)
                for one in _JUMPS
                for jump in self.places(one)
            }
        return None if at + 1 in self._joined else (self.operations[at], self.argument(at))

    def text(self, at: int) -> str | None:
        value = self._code.co_consts[self.argument(at)] if self.constant(at) else None
        return value if type(value) is str else None

    def places(self, one: int) -> list[int]:
        places, at = list[int](), self.operations.find(one)
        while at >= 0:
            places.append(at)
            at = self.operations.find(one, at + 1)
        return places

    def skipped(self, at: int, count: int) -> tuple[int, int] | None:
        """Where the last `count` values before this begin, and how many more are put there."""
        total = 0
        while total < count:
            at = self.before(at)
            if at < 0 or self.operations[at] in _UNCLEAR:
                return None
            argument = self.argument(at) if self.operations[at] >= dis.HAVE_ARGUMENT else None
            total += dis.stack_effect(self.operations[at], argument, jump=False)
        return at, total - count

    def thing(self, end: int, more: int = 0) -> _Thing | None:
        """The names that lead to the last value before this, and where that begins."""
        if more:  # the operation there has it as its first value
            is_known = self.operations[end] in _LOCALS
            return (self.local(self.argument(end) >> 4), True, (), end) if is_known else None
        path, at = list[str](), end
        while (at := self.before(at)) >= 0 and self.operations[at] in _ATTRIBUTE:
            path.append(self.name(at))
        if at < 0:
            return None
        if self.operations[at] in _SWAP:  # `x[k] += …` begins with it
            at = self._starts[bisect.bisect_right(self._starts, at) - 1]
            while at and self.line(at - 1) == self.line(end):
                at -= 1
            return self.thing_from(at)
        if self.operations[at] in _LOCAL_LAST:
            return self.local(self.argument(at) & 15), True, tuple(reversed(path)), at
        if found := self._root(at):
            return *found, tuple(reversed(path)), at
        # What somebody gave, such as a call: it is of the one that was asked.
        skipped = self.skipped(end, 1)
        found = self._root(skipped[0]) if skipped and not skipped[1] else None
        return (*found, (), skipped[0]) if found and skipped else None

    def thing_from(self, at: int) -> _Thing | None:
        """The same for the one that begins there."""
        while at < len(self.operations) and self.operations[at] in (_CACHE, _EXTENDED):
            at += 1
        if self.operations[at] in _LOCALS:
            return self.local(self.argument(at) >> 4), True, (), at
        root, path, end = self._root(at), list[str](), at
        while self.operations[end := self.after(end)] in _ATTRIBUTE:
            path.append(self.name(end))
        return (*root, tuple(path), at) if root else None

    def _root(self, at: int) -> tuple[str, bool] | None:
        operation = self.operations[at]
        if operation in _GLOBAL or operation in _NAME:
            return self.name(at), False
        return (self.local(self.argument(at)), True) if operation in _LOCAL else None


def targets(code: types.CodeType) -> dict[int, list[Target]]:
    """By the line."""
    operations = code.co_code[::2]
    names = [one for one in _ALL if one in operations]
    if not _METHODS.isdisjoint(code.co_names) or not _SETTERS.isdisjoint(code.co_names):
        names += [*_ATTRIBUTE, *_GLOBAL]
    if not names:
        return {}
    text = _Code(code)
    # Of each target: where it is assigned, and which constants it can get.
    all_of = collections.defaultdict[tuple[Target, object], list[tuple[int, object]]](list)
    for at in [at for one in names for at in text.places(one)]:
        if found := _assigned_at(text, at):
            target, item, constant = found
            all_of[target, item].append((text.line(at), constant))
    by_line = collections.defaultdict[int, list[Target]](list)
    for (target, _), places in all_of.items():
        constants = {constant for _, constant in places}
        if len(constants) > 1 or None in constants:
            for line, _ in places:
                by_line[line].append(target)
    return dict(by_line)


def _assigned_at(text: _Code, at: int) -> tuple[Target, object, object] | None:
    """What is assigned there, which of its items if that is a constant, and the value if so."""
    operation, item = text.operations[at], None
    if operation in _TO_NAME:
        value = -1 if operation in _DELETES else text.before(at)
        return Target(None, False, (), text.name(at)), None, text.constant(value)
    if operation in _TO_ATTRIBUTE:
        thing, name = text.thing(at), text.name(at)
    elif operation in _TO_ITEM:
        skipped = text.skipped(at, _TO_ITEM[operation])
        is_swapped = text.operations[text.before(at)] in _SWAP
        thing, name = text.thing(*skipped) if skipped else None, None
        thing = text.thing(at) if is_swapped else thing
        item = text.constant(text.before(at))
        if thing and thing[:3] == ("globals", False, ()):
            return Target(None, False, (), text.text(text.before(at))), None, None
    elif operation in _ATTRIBUTE and text.name(at) in _METHODS:
        if (thing := text.thing(at)) is None:
            return None
        argument = text.after(at)
        is_one = text.operations[text.after(argument)] in _CALL
        item = text.constant(argument) if is_one else None
        return Target(*thing[:3], None), item, item
    elif operation in _GLOBAL and text.name(at) in _SETTERS:
        thing = text.thing_from(text.after(at))
        return (Target(*thing[:3], None), None, None) if thing else None
    else:
        return None
    if thing is None:
        return None
    # A value that is a name in the function can be anything.
    is_unknown = operation in _DELETES or text.operations[thing[3]] in _LOCAL_LAST
    is_unknown |= operation in _TO_ITEM and item is None  # and so can the item be that gets it
    value = -1 if is_unknown else text.before(thing[3])
    return Target(*thing[:3], name), item, text.constant(value)
