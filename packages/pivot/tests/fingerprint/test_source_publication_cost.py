from __future__ import annotations

import collections.abc
import contextvars
import dataclasses
import dis
import functools
import gc
import importlib.util
import inspect
import linecache
import pathlib
import sys
import threading
import types
import uuid
from typing import Any, cast, final

import immutables
import pytest
from tests.fingerprint import source_races

from pivot import discovery, loaded_source, source_types

# Opt out of the package-wide bootstrap of rewritten test modules: each sample below installs
# its own empty source state and loads every module through Pivot's real project loader.
_PIVOT_SOURCE_ISOLATION = True

_SOURCE = "def value():\n    return 7\n\n\nclass Worker:\n    VALUE = 7\n"
_FUNCTION = "def value():\n    return 7\n"
_CLASS = "class Worker:\n    VALUE = 7\n"
_SIZES = (0, 128, 1024)
# Fixed budgets for the work one update attempt may do beyond the same attempt beside no
# unrelated record. A bounded retirement step fits within them; one copy or scan of every one
# of 1024 unrelated records, or one probe of every one of 128 unrelated markers, does not.
_ENTRY_ALLOWANCE = 256
_PROBE_ALLOWANCE = 64
# Constructors and builtins that copy every entry of a sized positional argument. The observer
# also counts the copying methods and instructions below, and reports each copy form whose size it
# cannot read (`_Work.unmeasured`) rather than counting it as zero.
_COPYING_BUILTINS = (dict, list, tuple, set, frozenset, sorted, immutables.Map)
# Builtin methods of these collections that copy or visit every entry of each sized positional
# argument: the updating ones into their receiver, the combining ones into a new collection that
# also takes or visits every entry of the receiver.
_COLLECTIONS: tuple[type, ...] = (
    dict,
    list,
    set,
    frozenset,
    immutables.Map,
    type(immutables.Map[object, object]().mutate()),
)
_UPDATING_METHODS = frozenset(
    ("update", "extend", "difference_update", "intersection_update", "symmetric_difference_update")
)
_COMBINING_METHODS = frozenset(("union", "difference", "intersection", "symmetric_difference"))
# Instructions that visit every entry of their sized operands and raise no call event: the set
# and dict operators, and unpacking into a call (`f(**m)`), a dict (`{**m}`), a set (`{*s}`), a
# list or a tuple (`[*x]`, `(*x,)`).
_OPERATORS = frozenset(("|", "-", "&", "^", "|=", "-=", "&=", "^="))
_UNPACKING = frozenset(("DICT_MERGE", "DICT_UPDATE", "SET_UPDATE", "LIST_EXTEND"))
# A mapping view is as long as its mapping, so the observer sizes one without making the call.
_VIEWS = frozenset(("keys", "values", "items"))
# Instructions that pop this many values and push one the model of the stack does not name.
_OPAQUE_RESULTS = {
    "CALL_INTRINSIC_1": 1,
    "CALL_INTRINSIC_2": 2,
    "CONVERT_VALUE": 1,
    "FORMAT_SIMPLE": 1,
    "FORMAT_WITH_SPEC": 2,
    "GET_ITER": 1,
    "LOAD_FAST_AND_CLEAR": 0,
    "UNARY_INVERT": 1,
    "UNARY_NEGATIVE": 1,
}


@dataclasses.dataclass
class _Work:
    """One source update attempt: entries copied, loop entries taken, marker probes, and the copy
    forms whose size the observer could not read."""

    phase: str
    copied: int = 0
    visited: int = 0
    probes: int = 0
    publications: int = 0
    unmeasured: list[str] = dataclasses.field(default_factory=list[str])

    @property
    def entries(self) -> int:
        return self.copied + self.visited


type _Scenario = collections.abc.Callable[[_Environment], tuple[_Work, ...]]


@dataclasses.dataclass(frozen=True, slots=True)
class _Name:
    """A local, cell or free variable (`local`), or else a global or builtin."""

    name: str
    local: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _Constant:
    value: object


@dataclasses.dataclass(frozen=True, slots=True)
class _Attribute:
    base: _Loaded
    name: str


@dataclasses.dataclass(frozen=True, slots=True)
class _Subscript:
    base: _Loaded
    key: _Loaded


@dataclasses.dataclass(frozen=True, slots=True)
class _Slice:
    base: _Loaded
    start: _Loaded
    stop: _Loaded


# A value the observer reads again in the running frame, as the instructions that loaded it did.
type _Loaded = _Name | _Constant | _Attribute | _Subscript | _Slice


@dataclasses.dataclass(frozen=True, slots=True)
class _Display:
    """A list, set, tuple or dict display, as long as its items, which the observer never reads."""

    size: int


@dataclasses.dataclass(frozen=True, slots=True)
class _View:
    """A `keys()`, `values()` or `items()` view of `mapping`."""

    mapping: _Loaded


@dataclasses.dataclass(frozen=True, slots=True)
class _ContextValue:
    """What `variable.get()` returns."""

    variable: _Loaded


@dataclasses.dataclass(frozen=True, slots=True)
class _Unsized:
    """A value with no length: a test's bool, or a generator object, whose steps the observer
    counts as loop steps of its own code."""


type _Operand = _Loaded | _Display | _View | _ContextValue | _Unsized


@dataclasses.dataclass(frozen=True, slots=True)
class _Null:
    """The empty slot after a callable that carries no receiver."""


@dataclasses.dataclass(frozen=True, slots=True)
class _Method:
    """A method load of `name` from `base`. The slot after it holds `base` for a method of
    `base`'s class, and is empty for any other attribute, such as a method read from a class."""

    base: _Loaded | None
    name: str


@dataclasses.dataclass(frozen=True, slots=True)
class _Function:
    """A function the running frame makes from `code`."""

    code: types.CodeType


# A value on the modelled stack; None is one the model cannot name.
type _Entry = _Operand | _Null | _Method | _Function | None


@dataclasses.dataclass(frozen=True, slots=True)
class _Form:
    """A copy instruction that raises no call event, with the operands its block computes."""

    name: str
    operands: tuple[_Operand | None, ...]
    # An in-place operator adds only its right operand's entries to its left one.
    inplace: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _Site:
    """A call: its callable, whether the slot after it is empty, and its positional arguments."""

    function: _Entry
    null: bool
    arguments: tuple[_Operand | None, ...]


def _helper_take(stack: list[_Entry], count: int) -> list[_Entry]:
    """Pop the top `count` entries, lowest first; one from before the block is None."""
    start = len(stack) - count
    if start < 0:
        stack[:0] = [None] * -start
        start = 0
    taken = stack[start:]
    del stack[start:]
    return taken


def _helper_loaded(entry: _Entry) -> _Loaded | None:
    return entry if isinstance(entry, (_Name, _Constant, _Attribute, _Subscript, _Slice)) else None


def _helper_operand(entry: _Entry) -> _Operand | None:
    return None if isinstance(entry, (_Null, _Method, _Function)) else entry


def _helper_result(function: _Entry, arguments: list[_Entry]) -> _Entry:
    """What a call pushes, where the observer can size it without making the call."""
    if isinstance(function, _Function):
        return _Unsized() if function.code.co_flags & inspect.CO_GENERATOR else None
    if not isinstance(function, _Method) or function.base is None or arguments:
        return None
    if function.name in _VIEWS:
        return _View(function.base)
    return _ContextValue(function.base) if function.name == "get" else None


def _helper_copies(
    instructions: collections.abc.Iterable[dis.Instruction],
) -> tuple[dict[int, _Form], dict[int, _Site]]:
    """The copy forms and calls among `instructions`, by offset, each with its operands as its
    basic block computes them: a value from before the block, or from an instruction the model
    does not read, is None.

    A jump target starts a block. An exception handler needs no mark: the instruction before it
    never falls through to it, and its first instruction, PUSH_EXC_INFO, is one the model does
    not read."""
    forms = dict[int, _Form]()
    sites = dict[int, _Site]()
    stack = list[_Entry]()
    for instruction in instructions:
        if instruction.is_jump_target:
            stack.clear()
        opname, arg, argval = instruction.opname, instruction.arg or 0, instruction.argval
        match opname:
            case "NOP" | "RESUME" | "EXTENDED_ARG" | "CACHE":
                pass
            case "LOAD_FAST" | "LOAD_FAST_CHECK" | "LOAD_DEREF":
                stack.append(_Name(argval, local=True))
            case "LOAD_FAST_LOAD_FAST":
                stack.extend(_Name(name, local=True) for name in argval)
            case "LOAD_GLOBAL":
                stack.append(_Name(argval, local=False))
                if arg & 1:
                    stack.append(_Null())
            case "LOAD_CONST":
                stack.append(_Constant(argval))
            case "PUSH_NULL":
                stack.append(_Null())
            case "LOAD_ATTR":
                base = _helper_loaded(_helper_take(stack, 1)[0])
                if arg & 1:
                    stack.extend((_Method(base, argval), None))
                else:
                    stack.append(None if base is None else _Attribute(base, argval))
            case "BINARY_SUBSCR":
                base, key = map(_helper_loaded, _helper_take(stack, 2))
                stack.append(None if base is None or key is None else _Subscript(base, key))
            case "BINARY_SLICE":
                base, start, stop = map(_helper_loaded, _helper_take(stack, 3))
                if base is None or start is None or stop is None:
                    stack.append(None)
                else:
                    stack.append(_Slice(base, start, stop))
            case "BUILD_LIST" | "BUILD_SET" | "BUILD_TUPLE":
                _helper_take(stack, arg)
                stack.append(_Display(arg))
            case "BUILD_MAP":
                _helper_take(stack, 2 * arg)
                stack.append(_Display(arg))
            case "BUILD_CONST_KEY_MAP":
                _helper_take(stack, arg + 1)
                stack.append(_Display(arg))
            case "IS_OP" | "CONTAINS_OP":
                _helper_take(stack, 2)
                stack.append(_Unsized())
            case "COMPARE_OP":
                _helper_take(stack, 2)
                # A rich comparison may return any value unless it is coerced to a bool.
                stack.append(_Unsized() if arg & 16 else None)
            case "TO_BOOL" | "UNARY_NOT":
                _helper_take(stack, 1)
                stack.append(_Unsized())
            case "COPY":
                copied = _helper_take(stack, arg)
                stack.extend((*copied, copied[0]))
            case "SWAP":
                swapped = _helper_take(stack, arg)
                swapped[0], swapped[-1] = swapped[-1], swapped[0]
                stack.extend(swapped)
            case (
                "POP_TOP"
                | "POP_JUMP_IF_FALSE"
                | "POP_JUMP_IF_TRUE"
                | "POP_JUMP_IF_NONE"
                | "POP_JUMP_IF_NOT_NONE"
            ):
                _helper_take(stack, 1)
            case "MAKE_FUNCTION":
                made = _helper_take(stack, 1)[0]
                code = made.value if isinstance(made, _Constant) else None
                stack.append(_Function(code) if isinstance(code, types.CodeType) else None)
            case "SET_FUNCTION_ATTRIBUTE":
                stack.append(_helper_take(stack, 2)[1])
            case "CALL":
                function, null, *arguments = _helper_take(stack, arg + 2)
                operands = tuple(map(_helper_operand, arguments))
                sites[instruction.offset] = _Site(function, isinstance(null, _Null), operands)
                stack.append(_helper_result(function, arguments))
            case "CALL_KW":
                function, null, *arguments, names = _helper_take(stack, arg + 3)
                keywords = names.value if isinstance(names, _Constant) else None
                if isinstance(keywords, collections.abc.Sized):
                    operands = tuple(map(_helper_operand, arguments[: arg - len(keywords)]))
                    sites[instruction.offset] = _Site(function, isinstance(null, _Null), operands)
                stack.append(None)
            case "BINARY_OP":
                operands = tuple(map(_helper_operand, _helper_take(stack, 2)))
                if instruction.argrepr in _OPERATORS:
                    forms[instruction.offset] = _Form(
                        f"{opname} {instruction.argrepr}",
                        operands,
                        inplace=instruction.argrepr.endswith("="),
                    )
                stack.append(None)
            case (
                "DICT_MERGE"
                | "DICT_UPDATE"
                | "SET_UPDATE"
                | "LIST_EXTEND"
                | "LIST_APPEND"
                | "SET_ADD"
                | "MAP_ADD"
            ):
                added = _helper_take(stack, 2 if opname == "MAP_ADD" else 1)
                if opname in _UNPACKING:
                    operands = (_helper_operand(added[0]),)
                    forms[instruction.offset] = _Form(opname, operands, inplace=False)
                # The collection that takes the entries is no longer the display the model named.
                below = _helper_take(stack, arg)
                stack.extend((None, *below[1:]))
            case _ if opname in _OPAQUE_RESULTS:
                _helper_take(stack, _OPAQUE_RESULTS[opname])
                stack.append(None)
            case _:
                # A store, a jump, a return or any other instruction: an empty model leaves every
                # value from before it unknown.
                stack.clear()
    return forms, sites


def _helper_evaluate(value: _Loaded, frame: types.FrameType) -> Any:
    """`value` read in `frame` now, as the instructions before the form read it."""
    match value:
        case _Name(name=name, local=True):
            # A frame's locals hold the contents of its cell and free variables too.
            return frame.f_locals[name]
        case _Name(name=name):
            return frame.f_globals[name] if name in frame.f_globals else frame.f_builtins[name]
        case _Constant(value=constant):
            return constant
        case _Attribute(base=base, name=name):
            return getattr(_helper_evaluate(base, frame), name)
        case _Subscript(base=base, key=key):
            return _helper_evaluate(base, frame)[_helper_evaluate(key, frame)]
        case _Slice(base=base, start=start, stop=stop):
            return _helper_evaluate(base, frame)[
                _helper_evaluate(start, frame) : _helper_evaluate(stop, frame)
            ]


def _helper_length(value: object) -> int | None:
    """The length of a sized collection; None for any other value, strings and bytes included."""
    if isinstance(value, collections.abc.Sized) and not isinstance(value, (str, bytes, bytearray)):
        return len(value)
    return None


def _helper_size(operand: _Operand, frame: types.FrameType) -> int | None:
    """How many entries a copy of `operand` takes in `frame`; None for a value with no length."""
    match operand:
        case _Display(size=size):
            return size
        case _Unsized():
            return None
        case _View(mapping=mapping):
            target = _helper_evaluate(mapping, frame)
            if not isinstance(target, (dict, types.MappingProxyType, immutables.Map)):
                raise TypeError(f"a view of {type(target).__name__} has no known length")
            return len(cast("collections.abc.Sized", target))
        case _ContextValue(variable=variable):
            target = _helper_evaluate(variable, frame)
            if not isinstance(target, contextvars.ContextVar):
                raise TypeError(f"{type(target).__name__} is not a context variable")
            return _helper_length(cast("contextvars.ContextVar[object]", target).get())
        case _:
            return _helper_length(_helper_evaluate(operand, frame))


def _helper_sizes(
    operands: collections.abc.Iterable[_Operand | None], frame: types.FrameType
) -> tuple[list[int | None], bool]:
    """The size in `frame` of each operand the model names and reads (None for a value with no
    length), and whether any operand is unnamed or fails to read."""
    sizes = list[int | None]()
    unknown = False
    for operand in operands:
        if operand is None:
            unknown = True
            continue
        try:
            sizes.append(_helper_size(operand, frame))
        # The program read this value already, so a read that fails here leaves the form
        # unmeasured and changes nothing the program does.
        except Exception:
            unknown = True
    return sizes, unknown


def _helper_merged(
    site: _Site | None, first: object, bound: bool, frame: types.FrameType
) -> tuple[_Operand | None, ...] | None:
    """The positional arguments beside its receiver that a builtin method copies or visits, or
    None where the call does not show which of its values is the receiver.

    A bound method carries its receiver, and its call event carries `first`, its first argument.
    An unbound method's receiver is in the slot after it (`target.update(m)`), or is its first
    argument when it was read from a class (`dict.update(target, m)`), which leaves the slot
    empty."""
    if site is None:
        return None
    if bound:
        return (_Constant(first), *site.arguments[1:]) if site.arguments else ()
    if site.null:
        return site.arguments[1:]
    method = site.function
    if not isinstance(method, _Method) or method.base is None:
        return None
    try:
        read_from_class = isinstance(_helper_evaluate(method.base, frame), type)
    except Exception:
        return None
    return site.arguments[1:] if read_from_class else site.arguments


def _helper_label(code: types.CodeType, offset: int, form: str) -> str:
    line = next((line for start, end, line in code.co_lines() if start <= offset < end), None)
    return f"{pathlib.Path(code.co_filename).name}:{line} {code.co_qualname} {form}"


def _helper_source_codes() -> dict[int, types.CodeType]:
    """The code of Pivot's source-state modules and of their classes' methods, by identity,
    nested code objects included."""
    pending = list[types.CodeType]()
    for name, module in tuple(sys.modules.items()):
        if name != loaded_source.__name__ and not name.startswith("pivot.source_"):
            continue
        members = list(vars(module).values())
        classes = set[int]()
        while members:
            value = members.pop()
            if issubclass(type(value), type):
                if value.__module__ == name and id(value) not in classes:
                    classes.add(id(value))
                    members.extend(cast("dict[str, object]", vars(value)).values())
                continue
            if isinstance(value, property):
                members.extend((value.fget, value.fset, value.fdel))
                continue
            if issubclass(type(value), (staticmethod, classmethod)):
                value = value.__func__
            if not callable(value):
                continue
            function = inspect.unwrap(value)
            if isinstance(function, types.FunctionType) and function.__module__ == name:
                pending.append(function.__code__)
    codes = dict[int, types.CodeType]()
    while pending:
        code = pending.pop()
        if id(code) in codes:
            continue
        codes[id(code)] = code
        pending.extend(value for value in code.co_consts if isinstance(value, types.CodeType))
    return codes


@final
class _Observer:
    """Attribute Pivot's source-state work on this thread to the update attempt that does it.

    An attempt starts when the update generator yields its `_Update` and ends when the caller
    iterating it returns, so it holds the caller's preparation, the publication and the linecache
    reconciliation after it.

    `copied` adds the length of each sized argument that a copying constructor or builtin method
    copies or visits, and of each sized operand of a set or dict operator or of an unpacking,
    which raise no call event: the observer models those operands from the instructions before
    them in their block and reads them again in the running frame. `visited` adds one per loop
    step. A copy form whose operand the model does not name, or whose read fails, goes to
    `unmeasured`, never into a count as zero. The hooks replace no call, argument or result, and
    hold no frame once they return.
    """

    def __init__(self) -> None:
        self.codes = _helper_source_codes()
        self.bodies = dict[int, frozenset[int]]()
        self.forms = dict[int, dict[int, _Form]]()
        self.sites = dict[int, dict[int, _Site]]()
        for key, code in self.codes.items():
            instructions = tuple(dis.get_instructions(code))
            # The instruction after FOR_ITER runs once per entry a loop takes, not on exhaustion.
            self.bodies[key] = frozenset(
                following.offset
                for instruction, following in zip(instructions, instructions[1:], strict=False)
                if instruction.opname == "FOR_ITER"
            )
            self.forms[key], self.sites[key] = _helper_copies(instructions)
        self.thread = threading.get_ident()
        self.update_type = loaded_source._Update
        self.current: _Work | None = None
        self.update: loaded_source._Update | None = None
        self.owner: types.FrameType | None = None
        self.finished = list[_Work]()
        self.outside = _Work("outside updates")
        self.calls = 0

    def profile(self, frame: types.FrameType, event: str, arg: object) -> None:
        if id(frame.f_code) not in self.codes:
            return
        if event == "c_call":
            # A c_call event carries the builtin, not its argument, so `sys.getrefcount` reads
            # the count it reads without this profiler.
            if arg is sys.getrefcount and self.current is not None:
                self.current.probes += 1
            return
        if event != "return":
            return
        if isinstance(arg, self.update_type):
            # A second yield of an update means the previous candidate lost its publication.
            self._close(published=False)
            caller = frame.f_back
            self.current = _Work("<unknown>" if caller is None else caller.f_code.co_name)
            self.update = arg
            self.owner = caller
        elif frame is self.owner:
            self._close(published=self.update is not None and self.update.candidate is not None)

    def _close(self, *, published: bool) -> None:
        if self.current is not None:
            self.current.publications = int(published)
            self.finished.append(self.current)
        self.current = None
        self.update = None
        self.owner = None

    def call(self, code: types.CodeType, offset: int, function: object, argument: object) -> None:
        if threading.get_ident() != self.thread:
            return
        self.calls += 1
        work = self.outside if self.current is None else self.current
        if isinstance(function, types.GenericAlias):
            function = function.__origin__
        if any(function is builtin for builtin in _COPYING_BUILTINS):
            # CPython returns an exact tuple or frozenset passed to its own type unchanged.
            if not (type(argument) is function and function in (tuple, frozenset)):
                work.copied += _helper_length(argument) or 0
            return
        if not isinstance(function, (types.BuiltinFunctionType, types.MethodDescriptorType)):
            return
        bound = getattr(function, "__self__", None)
        receiver = argument if bound is None or isinstance(bound, types.ModuleType) else bound
        name = function.__name__
        if name == "copy" and isinstance(receiver, (dict, list, set)):
            work.copied += len(cast("collections.abc.Sized", receiver))
        elif name == "fromkeys" and receiver is dict:
            work.copied += _helper_length(argument) or 0
        elif name in _UPDATING_METHODS or name in _COMBINING_METHODS:
            if not isinstance(receiver, _COLLECTIONS):
                return
            # The call event fires before the call, so the frame still holds its arguments.
            frame = sys._getframe(1)
            site = self.sites[id(code)].get(offset)
            operands = _helper_merged(site, argument, receiver is bound, frame)
            sizes, unknown = _helper_sizes(operands or (), frame)
            if operands is None or unknown:
                work.unmeasured.append(_helper_label(code, offset, f"CALL {name}"))
                return
            work.copied += sum(size or 0 for size in sizes)
            if name in _COMBINING_METHODS:
                work.copied += len(cast("collections.abc.Sized", receiver))

    def instruction(self, code: types.CodeType, offset: int) -> None:
        if threading.get_ident() != self.thread:
            return
        work = self.outside if self.current is None else self.current
        key = id(code)
        if offset in self.bodies[key]:
            work.visited += 1
        form = self.forms[key].get(offset)
        if form is None:
            return
        # The event fires before the instruction runs, so its operands are still in the frame.
        sizes, unknown = _helper_sizes(form.operands, sys._getframe(1))
        # An operand with no length makes no copy: ints and bools use these operators too.
        if None in sizes:
            return
        if unknown:
            work.unmeasured.append(_helper_label(code, offset, form.name))
            return
        work.copied += sum(size or 0 for size in (sizes[1:] if form.inplace else sizes))


def _helper_measure[T](
    call: collections.abc.Callable[[], T],
    *,
    outside_updates: bool = False,
    expect_calls: bool = True,
) -> tuple[T, tuple[_Work, ...]]:
    """Run `call` once under the observer, with automatic collection paused so that no
    finalizer adds work to the count."""
    gc.collect()
    observer = _Observer()
    tool = next(
        (candidate for candidate in range(6) if sys.monitoring.get_tool(candidate) is None), None
    )
    assert tool is not None, "every sys.monitoring tool id is in use"
    previous = sys.getprofile()
    enabled = gc.isenabled()
    gc.disable()
    sys.monitoring.use_tool_id(tool, "source publication work")
    try:
        # CPython 3.13 raises no INSTRUCTION event in a code object whose local events were set
        # before `sys.setprofile` started, so the profiler starts first.
        sys.setprofile(observer.profile)
        sys.monitoring.register_callback(tool, sys.monitoring.events.CALL, observer.call)
        sys.monitoring.register_callback(
            tool, sys.monitoring.events.INSTRUCTION, observer.instruction
        )
        for key, code in observer.codes.items():
            events = sys.monitoring.events.CALL
            if observer.bodies[key] or observer.forms[key]:
                events |= sys.monitoring.events.INSTRUCTION
            sys.monitoring.set_local_events(tool, code, events)
        result = call()
    finally:
        sys.setprofile(previous)
        for code in observer.codes.values():
            sys.monitoring.set_local_events(tool, code, sys.monitoring.events.NO_EVENTS)
        sys.monitoring.register_callback(tool, sys.monitoring.events.CALL, None)
        sys.monitoring.register_callback(tool, sys.monitoring.events.INSTRUCTION, None)
        sys.monitoring.free_tool_id(tool)
        if enabled:
            gc.enable()
    assert observer.calls > 0 or not expect_calls, (
        "the operation reached no call in Pivot's source-state code"
    )
    assert observer.current is None, "a source update attempt did not end"
    if outside_updates:
        assert not observer.finished, "a bulk read attempted a source update"
        return result, (observer.outside,)
    return result, tuple(observer.finished)


def _helper_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loaded_source, "_state", loaded_source._Publication(source_types.Payload()))


@final
class _Environment:
    """An empty source state beside `count` unrelated modules that Pivot's loader recorded.

    Each unrelated module stays loaded, keeps its class (a live marker) and has a linecache
    pin. A module loaded and read before the state is emptied warms the loader's caches, so
    the state beside no unrelated module does the same target work as the others.
    """

    def __init__(self, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.paths = list[pathlib.Path]()
        self.modules = list[types.ModuleType]()
        self.classes = list[type]()
        root.mkdir()
        _helper_reset(monkeypatch)
        warm = self.load("warm")
        assert loaded_source.getsource(warm.value) == _FUNCTION
        _helper_reset(monkeypatch)
        for index in range(count):
            module = self.load(f"filler_{index}")
            self.modules.append(module)
            self.classes.append(module.Worker)
        for module in self.modules:
            assert loaded_source.getsource(module.value) == _FUNCTION

    def prepare(self, stem: str) -> tuple[types.ModuleType, discovery._ProjectSourceLoader]:
        path = self.root / f"{stem}.py"
        path.write_text(_SOURCE)
        self.paths.append(path)
        name = f"publication_cost_{uuid.uuid4().hex}"
        loader = discovery._ProjectSourceLoader(name, str(path))
        spec = importlib.util.spec_from_file_location(name, path, loader=loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        self.monkeypatch.setitem(sys.modules, name, module)
        return module, loader

    def load(self, stem: str) -> types.ModuleType:
        module, loader = self.prepare(stem)
        loader.exec_module(module)
        return module

    def assert_fillers(self) -> None:
        """Every unrelated record, resident claim, marker and linecache pin is unchanged."""
        records = loaded_source.digests()
        objects = loaded_source.snapshot().objects
        data = _SOURCE.encode()
        lines = _SOURCE.splitlines(keepends=True)
        for module, cls in zip(self.modules, self.classes, strict=True):
            path = cast("str", module.__file__)
            entry = linecache.cache[path]
            assert len(entry) == 4 and entry[2] == lines, f"the pin of {path} changed"
            assert records[module.__name__] == source_races.text(pathlib.Path(path), data)
            assert objects[module.__name__] is module, f"the resident claim of {path} changed"
            assert module.Worker is cls, "an unrelated class must stay alive"
            function_witness = loaded_source.source_witness(module.value)
            class_witness = loaded_source.source_witness(cls)
            assert function_witness is not None and class_witness is not None
            assert str(class_witness.kind) == "marker", f"the marker of {path} was lost"
            assert function_witness.owner is not None
            assert function_witness.owner is class_witness.owner
            assert function_witness.loaded.data == class_witness.loaded.data == data
            assert loaded_source.getsource(module.value) == _FUNCTION
            assert loaded_source.getsource(cls) == _CLASS

    def cleanup(self) -> None:
        for path in self.paths:
            linecache.cache.pop(str(path), None)


def _helper_assert_target(module: types.ModuleType, value: int = 7) -> None:
    """The module's record, source, marker and owner identity are its last execution's."""
    source = _SOURCE.replace("7", str(value))
    path = pathlib.Path(cast("str", module.__file__))
    assert loaded_source.digests()[module.__name__] == source_races.text(path, source.encode())
    assert module.value() == value
    assert value == module.Worker.VALUE
    assert loaded_source.getsource(module.value) == _FUNCTION.replace("7", str(value))
    assert loaded_source.getsource(module.Worker) == _CLASS.replace("7", str(value))
    function_witness = loaded_source.source_witness(module.value)
    class_witness = loaded_source.source_witness(module.Worker)
    assert function_witness is not None and class_witness is not None
    assert str(class_witness.kind) == "marker"
    assert function_witness.owner is not None
    assert function_witness.owner is class_witness.owner
    assert function_witness.loaded.data == class_witness.loaded.data == source.encode()


def _helper_execute(environment: _Environment) -> tuple[_Work, ...]:
    module, loader = environment.prepare("target")
    before = loaded_source.source_revision()
    _, work = _helper_measure(functools.partial(loader.exec_module, module))
    assert loaded_source.source_revision() is not before
    assert loaded_source.snapshot().objects[module.__name__] is module
    published = {item.phase for item in work if item.publications}
    assert {"execution", "_claim", "_finish_execution"}.issubset(published), work
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    assert loaded_source.modules_without_one_run({path}) == set()
    return work


def _helper_reload(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    path = pathlib.Path(cast("str", module.__file__))
    loader = discovery._ProjectSourceLoader(module.__name__, str(path))
    path.write_text(_SOURCE.replace("7", "8"))
    loader.exec_module(module)
    # The first execution's code is dead now, so this claim also decides whether that run's
    # owner is alive before it compacts the run.
    path.write_text(_SOURCE.replace("7", "9"))
    _, work = _helper_measure(functools.partial(loader.exec_module, module))
    _helper_assert_target(module, 9)
    assert loaded_source.modules_without_one_run({str(path)}) == {module.__name__}
    return work


def _helper_transfer(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    replacement = types.ModuleType(module.__name__)
    vars(replacement).update(vars(module))
    environment.monkeypatch.setitem(sys.modules, module.__name__, replacement)
    before = loaded_source.source_revision()
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source.source_revision() is not before
    assert loaded_source.snapshot().objects[module.__name__] is replacement
    _helper_assert_target(replacement)
    return work


def _helper_adopt_ignored(environment: _Environment) -> tuple[_Work, ...]:
    module = types.ModuleType(f"ignored_{uuid.uuid4().hex}")
    environment.monkeypatch.setitem(sys.modules, module.__name__, module)
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source.snapshot().objects[module.__name__] is module
    assert module.__name__ not in loaded_source.digests()
    return work


def _helper_replace_with_ignored(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    assert path in linecache.cache
    replacement = types.ModuleType(module.__name__)
    environment.monkeypatch.setitem(sys.modules, module.__name__, replacement)
    before = loaded_source.source_revision()
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source.source_revision() is not before
    assert loaded_source.snapshot().objects[module.__name__] is replacement
    assert module.__name__ not in loaded_source.digests()
    assert loaded_source.digest(path) is None
    assert path not in linecache.cache, "the replaced record's pin must leave linecache"
    return work


def _helper_pin(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    path = cast("str", module.__file__)
    before = loaded_source.source_revision()
    source, work = _helper_measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    assert loaded_source.source_revision() is before
    assert [item.phase for item in work if item.publications] == ["_pin"], work
    entry = linecache.cache[path]
    assert len(entry) == 4 and entry[2] == _SOURCE.splitlines(keepends=True)
    _helper_assert_target(module)
    return work


def _helper_repair_pin(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    # Another reader of linecache can drop one file's entry; reading the source restores it.
    del linecache.cache[path]
    source, work = _helper_measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    entry = linecache.cache[path]
    assert len(entry) == 4 and entry[2] == _SOURCE.splitlines(keepends=True)
    _helper_assert_target(module)
    return work


def _helper_rescan(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    before = loaded_source.snapshot()
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source.snapshot() is before
    _helper_assert_target(module)
    return work


def _helper_reread(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    before = loaded_source.snapshot()
    source, work = _helper_measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    assert loaded_source.snapshot() is before
    return work


def _helper_serialize(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    records, work = _helper_measure(loaded_source.digests, outside_updates=True)
    path = pathlib.Path(cast("str", module.__file__))
    assert records[module.__name__] == source_races.text(path, _SOURCE.encode())
    assert len(records) == len(environment.modules) + 1
    return work


def _helper_over_budget(empty: _Work, work: _Work) -> bool:
    return (
        work.entries > empty.entries + _ENTRY_ALLOWANCE
        or work.probes > empty.probes + _PROBE_ALLOWANCE
    )


def _helper_samples(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> list[tuple[_Work, ...]]:
    """Run `scenario` once beside each number of unrelated records, each from an empty state."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    samples = list[tuple[_Work, ...]]()
    for size in _SIZES:
        with monkeypatch.context() as patch:
            environment = _Environment(tmp_path / f"size_{size}", patch, size)
            try:
                samples.append(scenario(environment))
                environment.assert_fillers()
            finally:
                environment.cleanup()
    return samples


def _helper_assert_measured(samples: list[tuple[_Work, ...]]) -> None:
    """The observer sized every copy form the operation ran, so no count stands in for one."""
    unmeasured = [
        (size, item.phase, form)
        for size, sample in zip(_SIZES, samples, strict=True)
        for item in sample
        for form in item.unmeasured
    ]
    assert not unmeasured, f"copy forms the observer could not size, by size: {unmeasured}"


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_helper_execute, id="execution-ticket-claim-finish"),
        pytest.param(_helper_reload, id="reload-with-a-dead-run"),
        pytest.param(_helper_transfer, id="same-file-object-transfer"),
        pytest.param(_helper_adopt_ignored, id="new-ignored-resident"),
        pytest.param(_helper_replace_with_ignored, id="recorded-name-becomes-ignored"),
        pytest.param(_helper_pin, id="publish-one-pin"),
        pytest.param(_helper_repair_pin, id="restore-one-evicted-pin"),
    ],
)
def test_one_source_update_does_bounded_work_beside_unrelated_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> None:
    """A real update attempt copies, visits and probes no more beside 128 or 1024 unrelated
    modules, markers and pins than beside none, within a fixed allowance."""
    samples = _helper_samples(tmp_path, monkeypatch, scenario)
    _helper_assert_measured(samples)
    phases = [[item.phase for item in sample] for sample in samples]
    assert phases[0], "the operation must reach a real source update"
    assert phases[1] == phases[0] and phases[2] == phases[0], phases
    over = [
        (size, empty, item)
        for size, sample in zip(_SIZES[1:], samples[1:], strict=True)
        for empty, item in zip(samples[0], sample, strict=True)
        if _helper_over_budget(empty, item)
    ]
    assert not over, (
        "a source update copied or visited entries, or probed markers, per unrelated record: "
        + f"{over}; every attempt by size: {dict(zip(_SIZES, samples, strict=True))}"
    )


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_helper_rescan, id="rescan-a-recorded-resident"),
        pytest.param(_helper_reread, id="reread-pinned-source"),
    ],
)
def test_a_source_operation_that_publishes_nothing_does_the_same_work_at_every_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> None:
    samples = _helper_samples(tmp_path, monkeypatch, scenario)
    _helper_assert_measured(samples)
    assert not any(item.publications for sample in samples for item in sample), samples
    work = [[(item.phase, item.entries, item.probes) for item in sample] for sample in samples]
    assert work[1] == work[0] and work[2] == work[0], work


def test_a_real_loader_execution_publishes_observed_work_at_every_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The observer sees the loader's real publications and their work, so a bounded count is
    not an observer that saw nothing."""
    samples = _helper_samples(tmp_path, monkeypatch, _helper_execute)
    assert all(sum(item.publications for item in sample) >= 3 for sample in samples), samples
    assert all(sum(item.entries for item in sample) > 0 for sample in samples), samples


def test_full_record_serialization_is_counted_per_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serializing every record is output-sized work, and the observer counts it as such."""
    samples = _helper_samples(tmp_path, monkeypatch, _helper_serialize)
    _helper_assert_measured(samples)
    entries = [sum(item.entries for item in sample) for sample in samples]
    assert all(count > size for count, size in zip(entries, _SIZES, strict=True)), entries


# A module of the source-state family whose functions each run one copy form over their
# arguments, so that the observer sees it as it sees Pivot's own code.
_CONTROL_SOURCE = """\
import immutables

ORIGINS = frozenset(range(1024))


class Holder:
    def __init__(self, mapping):
        self.mapping = mapping

    def duplicate(self):
        return dict(self.mapping)

    @staticmethod
    def duplicate_static(mapping):
        return dict(mapping)

    @classmethod
    def duplicate_class(cls, mapping):
        return dict(mapping)

    @property
    def duplicated(self):
        return dict(self.mapping)


def union(a, b):
    return a | b


def difference(a, b):
    return a - b


def intersection(a, b):
    return a & b


def symmetric_difference(a, b):
    return a ^ b


def merge_into(a, b):
    a |= b
    return a


def attribute(state, new_origins):
    return state.origins | new_origins


def closure(a, b):
    def merge():
        return a | b

    return merge()


def global_operand(b):
    return ORIGINS | b


def unpack_mapping(m):
    return {**m}


def unpack_keywords(m):
    return dict(**m)


def unpack_set(s):
    return {*s}


def unpack_list(x):
    return [*x]


def unpack_tuple(x):
    return (*x,)


def unpack_values(m):
    return [*m.values()]


def update(target, source):
    target.update(source)
    return target


def extend(target, source):
    target.extend(source)
    return target


def fromkeys(keys):
    return dict.fromkeys(keys)


def frozen(m):
    return immutables.Map(m)


def frozen_alias(m):
    return immutables.Map[int, None](m)


def frozen_update(m, other):
    return m.update(other)


def method(m):
    return Holder(m).duplicate()


def static_method(m):
    return Holder.duplicate_static(m)


def class_method(m):
    return Holder.duplicate_class(m)


def property_value(m):
    return Holder(m).duplicated


def visit(values):
    for _ in values:
        pass



def make():
    return ORIGINS


def opaque():
    return make() | make()


def opaque_update(target):
    target.update(make())
    return target
"""


def _helper_control_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A throwaway module of the source-state family, observed as Pivot's own modules are."""
    module = types.ModuleType(f"pivot.source_control_{uuid.uuid4().hex}")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(_CONTROL_SOURCE, f"<{module.__name__}>", "exec"), vars(module))
    return module


def _helper_control_inputs() -> dict[str, object]:
    """Fresh arguments for the control forms, by name; each that is not empty has 1024 entries."""
    numbers = frozenset(range(1024))
    return {
        "numbers": numbers,
        "no numbers": frozenset[int](),
        "mapping": dict.fromkeys(numbers),
        "no mapping": dict[int, None](),
        "keywords": dict.fromkeys(map(str, numbers)),
        "state": types.SimpleNamespace(origins=numbers),
        "set": set[int](),
        "list": list[int](),
        "dict": dict[int, None](),
        "map": immutables.Map[int, None](),
    }


def _helper_control_work(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...]
) -> _Work:
    """The work one control function does over the named inputs, outside any update attempt."""
    module = _helper_control_module(monkeypatch)
    inputs = _helper_control_inputs()
    run = functools.partial(getattr(module, function), *(inputs[name] for name in arguments))
    _, (work,) = _helper_measure(run, outside_updates=True, expect_calls=False)
    return work


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        pytest.param("union", ("numbers", "no numbers"), id="frozenset-or"),
        pytest.param("difference", ("numbers", "no numbers"), id="frozenset-minus"),
        pytest.param("intersection", ("numbers", "no numbers"), id="frozenset-and"),
        pytest.param("symmetric_difference", ("numbers", "no numbers"), id="frozenset-xor"),
        pytest.param("merge_into", ("set", "numbers"), id="set-in-place-or"),
        pytest.param("union", ("mapping", "no mapping"), id="dict-or"),
        pytest.param("attribute", ("state", "no numbers"), id="attribute-chain-operand"),
        pytest.param("closure", ("numbers", "no numbers"), id="closure-cell-operand"),
        pytest.param("global_operand", ("no numbers",), id="global-operand"),
        pytest.param("unpack_mapping", ("mapping",), id="dict-unpacking"),
        pytest.param("unpack_keywords", ("keywords",), id="keyword-unpacking"),
        pytest.param("unpack_set", ("numbers",), id="set-unpacking"),
        pytest.param("unpack_list", ("numbers",), id="list-unpacking"),
        pytest.param("unpack_tuple", ("numbers",), id="tuple-unpacking"),
        pytest.param("unpack_values", ("mapping",), id="values-view-unpacking"),
        pytest.param("update", ("dict", "mapping"), id="dict-update"),
        pytest.param("update", ("set", "numbers"), id="set-update"),
        pytest.param("extend", ("list", "numbers"), id="list-extend"),
        pytest.param("fromkeys", ("numbers",), id="dict-fromkeys"),
        pytest.param("frozen", ("mapping",), id="immutable-map"),
        pytest.param("frozen_alias", ("mapping",), id="immutable-map-alias"),
        pytest.param("frozen_update", ("map", "mapping"), id="immutable-map-update"),
        pytest.param("method", ("mapping",), id="method"),
        pytest.param("static_method", ("mapping",), id="static-method"),
        pytest.param("class_method", ("mapping",), id="class-method"),
        pytest.param("property_value", ("mapping",), id="property"),
    ],
)
def test_the_observer_counts_each_copy_form_a_source_module_runs(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...]
) -> None:
    """One copy form over 1024 entries in code of the source-state family counts 1024."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert (work.copied, work.unmeasured) == (1024, []), work


def test_the_observer_counts_each_loop_step_a_source_module_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loop over 1024 entries in code of the source-state family counts 1024 steps, which the
    observer sees only when its profiler starts before its instruction events."""
    work = _helper_control_work(monkeypatch, "visit", ("numbers",))
    assert (work.copied, work.visited, work.unmeasured) == (0, 1024, []), work


@pytest.mark.parametrize(
    ("function", "arguments", "form"),
    [
        pytest.param("opaque", (), "opaque BINARY_OP |", id="operator-on-call-results"),
        pytest.param(
            "opaque_update", ("set",), "opaque_update CALL update", id="update-from-a-call-result"
        ),
    ],
)
def test_the_observer_reports_a_copy_form_whose_operand_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...], form: str
) -> None:
    """A copy form whose operand the observer cannot read is reported, not counted as zero."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert [entry.split(" ", 1)[1] for entry in work.unmeasured] == [form], work
