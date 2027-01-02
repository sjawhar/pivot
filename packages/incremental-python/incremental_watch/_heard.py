"""Which code runs in this process.

Python prepares each piece of code anew as soon as somebody begins or ends to listen to all code, and
that takes longer than many a stage. So here somebody listens for the whole life of the process: the
code of a library is heard once and never again, and that of the project once in each stage.
"""

from __future__ import annotations

import contextlib
import sys
import types
import weakref
from collections.abc import Callable
from typing import Protocol

from incremental_watch._things import address

# Two of these, of the numbers that Python has for tools. Debuggers, coverage and profilers have
# the others, and Hypothesis the last one here. Whoever else asks for one of the two gets it.
_FREE = (4, 5, 3)
_EVENTS = sys.monitoring.events
_STARTS = _EVENTS.PY_START | _EVENTS.PY_RESUME


class Listener(Protocol):
    """Whoever wants to know what runs. None of this fails."""

    def is_of_library(self, code: types.CodeType) -> bool:
        """Whether it is that of a library wherever it runs."""
        ...

    def starts(self, code: types.CodeType) -> None:
        """The code that starts is two calls above. It can be told twice in its first stage."""

    def comes_to(self, code: types.CodeType, line: int) -> bool:
        """Before a line runs of code for which that was asked: whether that is enough of it."""
        ...

    def hears_no_more(self) -> None:
        """Somebody else has the tools, so until it begins again it is told of nothing that runs."""


class Heard:
    def __init__(self) -> None:
        self._new = self._known = -1  # the tool for all code, and that for the project's
        self._told: Listener | None = None
        self._is_on = self._is_over = False
        # The project's code that ran, so that it is not heard now, by its address: a copy of some
        # code is equal to it.
        self._again: dict[int, weakref.ref[types.CodeType]] = {}
        # All of it that has events of its own, by its address too.
        self._own: dict[int, weakref.ref[types.CodeType]] = {}
        self._use_tool_id: Callable[[int, str], None] | None = None  # that of Python

    def begin(self, told: Listener) -> bool:
        """From now on `told` hears what runs, and not again each time. False where nobody can say
        that, since others have the tools or somebody lets nobody listen."""
        if self._is_over or (self._known < 0 and not self._takes_tools()):
            return False
        if told is not self._told:  # for this one other code can be the project's
            self._told = told
            sys.monitoring.restart_events()
        self._is_on = True  # first, else what runs in another thread meanwhile is heard by nobody
        again, self._again = self._again, {}
        for one in again.values():
            if (code := one()) is not None:
                events = sys.monitoring.get_local_events(self._known, code)
                self._hears(code, 0)
                self._hears(code, events)
        return True

    def end(self) -> None:
        self._is_on = False

    def stops(self) -> None:
        """For good: nobody is told any more, and nothing is held. Python calls what listens until its
        very end, when this module can have no names any more, and then the code that ran fails."""
        self._is_on, self._told, self._again = False, None, {}
        self._is_over = True
        for tool in {self._new, self._known} - {-1}:
            self._calls_nobody(tool)

    def _gives(self, tool: int, name: str, /) -> None:
        """Python's `use_tool_id`. Where nobody listened the tool would be free, so it is given up,
        and the other one with it. The next stage is heard with two that are free then."""
        if tool >= 0 and tool in (self._new, self._known):
            self._gives_up()
        assert self._use_tool_id is not None
        self._use_tool_id(tool, name)

    def _gives_up(self) -> None:
        """Python keeps with the number what was asked for, and where that was heard already, also
        when somebody else has it: nothing of that may stay."""
        if (told := self._told) is not None:
            told.hears_no_more()  # first, since another thread can go on meanwhile
        tools = self._new, self._known
        self._is_on, self._told = False, None
        for one in [*self._own.values()]:
            if (code := one()) is not None:
                self._hears(code, 0)
        self._own, self._again, self._new, self._known = {}, {}, -1, -1
        for tool in tools:
            sys.monitoring.set_events(tool, 0)
            self._calls_nobody(tool)
            sys.monitoring.free_tool_id(tool)
        sys.monitoring.restart_events()

    def _calls_nobody(self, tool: int) -> None:
        for event in (_EVENTS.PY_START, _EVENTS.PY_RESUME, _EVENTS.PY_THROW, _EVENTS.LINE):
            with contextlib.suppress(Exception):  # an audit hook of somebody else refuses it
                sys.monitoring.register_callback(tool, event, None)

    def hears_lines(self, code: types.CodeType) -> None:
        self._hears(code, _STARTS | _EVENTS.LINE)

    def hears_again(self, codes: list[types.CodeType]) -> None:
        """As if they had not run yet in this stage."""
        with contextlib.suppress(ValueError):  # another thread gave the tool up in between
            for code in codes:
                if events := sys.monitoring.get_local_events(self._known, code):
                    self._hears(code, 0)
                    self._hears(code, events)

    def _takes_tools(self) -> bool:
        tools = sys.monitoring
        free = [one for one in _FREE if tools.get_tool(one) is None][:2]
        if len(free) < 2:
            return False
        for tool in free:
            tools.use_tool_id(tool, __name__)
        new, known = free
        try:
            for event in (_EVENTS.PY_START, _EVENTS.PY_RESUME):
                tools.register_callback(new, event, self._starts_first)
                tools.register_callback(known, event, self._starts)
            tools.register_callback(new, _EVENTS.PY_THROW, self._throws)
            tools.register_callback(known, _EVENTS.LINE, self._comes_to)
        except Exception:  # an audit hook of somebody else refuses it
            for tool in free:
                tools.free_tool_id(tool)
            return False
        self._new, self._known = free
        tools.set_events(new, _STARTS | _EVENTS.PY_THROW)
        if self._use_tool_id is None:
            self._use_tool_id, tools.use_tool_id = tools.use_tool_id, self._gives
        return True

    def _hears(self, code: types.CodeType, events: int) -> None:
        if events:
            self._own[address(code)] = weakref.ref(code)
        with contextlib.suppress(ValueError):  # another thread gave the tool up in between
            sys.monitoring.set_local_events(self._known, code, events)

    def _starts_first(self, code: types.CodeType, _: int) -> object:
        """For the first time in this process."""
        if (told := self._told) is not None and not told.is_of_library(code):
            if (own := self._own.get(address(code))) is None or own() is not code:
                self._hears(code, _STARTS)
            if self._is_on:
                told.starts(code)
        return sys.monitoring.DISABLE

    def _starts(self, code: types.CodeType, _: int) -> object:
        self._again[address(code)] = weakref.ref(code)
        if self._is_on and self._told is not None:
            self._told.starts(code)
        return sys.monitoring.DISABLE

    def _throws(self, code: types.CodeType, _: int, __: BaseException) -> None:
        """Into a generator. Python has no way to hear this once, or of some code alone."""
        if self._is_on and self._told is not None and not self._told.is_of_library(code):
            self._told.starts(code)

    def _comes_to(self, code: types.CodeType, line: int) -> object:
        is_enough = not self._is_on or self._told is None or self._told.comes_to(code, line)
        return sys.monitoring.DISABLE if is_enough else None


heard = Heard()
