from __future__ import annotations

import collections.abc
import contextvars
import dataclasses
import dis
import gc
import inspect
import pathlib
import sys
import threading
import types
from typing import Any, cast, final

import immutables

from pivot import loaded_source

# The observer counts the work of Pivot's source-state code in these forms only: calls of the
# copying constructors and builtins below, `copy` of a dict, list or set, `dict.fromkeys`, the
# updating and combining methods, the set and dict operators, unpacking, one visit per step of a
# `for` loop, comprehension or generator expression, and, inside an update attempt, one probe per
# call of `sys.getrefcount`. It neither counts nor reports any other form, such as the steps of a
# `while` loop, sequence concatenation and slicing (`t + (item,)`, `x[:]`), membership and
# equality scans, or another call that copies or scans a collection, such as `sum`, `max`, `min`,
# `any`, `all`, `str.join`, `collections.deque` or `copy.copy`. A string, bytes or bytearray
# argument of a counted form counts as no entries.
#
# Constructors and builtins that copy every entry of a sized positional argument. The observer
# reports each of these copy forms whose size it cannot read (`Work.unmeasured`), such as one that
# takes a builtin iterator's entries, rather than counting it as zero.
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
# list or a tuple (`[*x]`, `(*x,)`). A call that unpacks its positional arguments (`f(*x)`) also
# copies them, into a tuple, before its call event.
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
class Work:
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
    """A list, set or dict display, as long as its items, which the observer never reads."""

    size: int


@dataclasses.dataclass(frozen=True, slots=True)
class _Tuple:
    """A tuple the running frame builds: a display of `size` items, or the positional arguments
    of a call that unpacks some beside others (`f(a, *x)`), whose length the model does not know
    (None)."""

    size: int | None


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
    """A value with no length whose entries no copy takes uncounted: a test's bool, or a
    generator expression's generator, whose entries are steps of its own loop, which the observer
    counts."""


type _Operand = _Loaded | _Display | _Tuple | _View | _ContextValue | _Unsized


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
    """A copy instruction whose copy no call event shows, with the operands its block computes."""

    name: str
    operands: tuple[_Operand | None, ...]
    # An in-place operator adds only its right operand's entries to its left one.
    inplace: bool
    # The type whose exact instance the form takes as it is, without a copy: a tuple, for a call
    # that unpacks its positional arguments (`f(*x)`).
    kept: type | None = None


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


def _helper_counted(code: types.CodeType) -> bool:
    """Whether a generator of `code` yields each entry in a step of a loop of `code`: true of a
    generator expression, not of a generator function, which may yield from a builtin iterator."""
    return code.co_name == "<genexpr>"


def _helper_result(function: _Entry, arguments: list[_Entry]) -> _Entry:
    """What a call pushes, where the observer can size it without making the call."""
    if isinstance(function, _Function):
        return _Unsized() if _helper_counted(function.code) else None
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
            case "BUILD_LIST" | "BUILD_SET":
                _helper_take(stack, arg)
                stack.append(_Display(arg))
            case "BUILD_TUPLE":
                _helper_take(stack, arg)
                stack.append(_Tuple(arg))
            case "CALL_INTRINSIC_1" if instruction.argrepr == "INTRINSIC_LIST_TO_TUPLE":
                _helper_take(stack, 1)
                stack.append(_Tuple(None))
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
            case "CALL_FUNCTION_EX":
                unpacked = _helper_take(stack, 4 if arg & 1 else 3)[2]
                # The call copies its positional arguments into a tuple unless they are one, and
                # its call event, which comes after, carries only the first of them.
                if not isinstance(unpacked, _Tuple):
                    operands = (_helper_operand(unpacked),)
                    forms[instruction.offset] = _Form(opname, operands, inplace=False, kept=tuple)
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


def _helper_length(value: object, codes: collections.abc.Container[int]) -> int | None:
    """The length of a sized collection; None for a value whose entries no copy takes (a string,
    bytes, a value that is not iterable) or that `visited` counts (a generator expression of a
    code in `codes`). Any other iterable raises TypeError: its length is unknown, and the observer
    never takes its entries to count them."""
    if isinstance(value, (str, bytes, bytearray)):
        return None
    if isinstance(value, collections.abc.Sized):
        return len(value)
    if (
        isinstance(value, types.GeneratorType)
        and id(value.gi_code) in codes
        and _helper_counted(value.gi_code)
    ):
        return None
    if isinstance(value, collections.abc.Iterable) or hasattr(type(value), "__getitem__"):
        raise TypeError("iterable has entries but no length")
    return None


def _helper_size(
    operand: _Operand,
    frame: types.FrameType,
    codes: collections.abc.Container[int],
    kept: type | None,
) -> int | None:
    """How many entries a copy of `operand` takes in `frame`: none from an exact `kept`, which
    the copy takes as it is, and otherwise as `_helper_length` says."""
    match operand:
        case _Display(size=size):
            return size
        case _Tuple(size=size):
            if size is None:
                raise TypeError("the model does not know the length of this tuple")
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
            value = cast("contextvars.ContextVar[object]", target).get()
        case _:
            value = _helper_evaluate(operand, frame)
    return 0 if type(value) is kept else _helper_length(value, codes)


def _helper_sizes(
    operands: collections.abc.Iterable[_Operand | None],
    frame: types.FrameType,
    codes: collections.abc.Container[int],
    kept: type | None = None,
) -> tuple[list[int | None], bool]:
    """The size in `frame` of each operand the model names and reads (`_helper_size`), and
    whether any operand is unnamed, fails to read, or has entries but no length."""
    sizes = list[int | None]()
    unknown = False
    for operand in operands:
        if operand is None:
            unknown = True
            continue
        try:
            sizes.append(_helper_size(operand, frame, codes, kept))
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
    copies or visits, and of each sized operand of a set or dict operator, of an unpacking or of
    a call that unpacks its positional arguments, whose copies no call event shows: the observer
    models those operands from the instructions before them in their block and reads them again
    in the running frame. `visited` adds one per step of a `for` loop, comprehension or generator
    expression, so it counts each entry a generator expression yields. A recognized copy form
    whose operand the model does not name, whose read fails, or that takes the entries of any
    other iterable with no length, such as a builtin iterator, goes to `unmeasured`, never into a
    count as zero: the observer takes no entries to count them. An operation the observer does
    not recognize, such as `t + (item,)` or `sum(m)`, is neither counted nor reported. The hooks
    replace no call, argument or result, and hold no frame once they return.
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
        self.current: Work | None = None
        self.update: loaded_source._Update | None = None
        self.owner: types.FrameType | None = None
        self.finished = list[Work]()
        self.outside = Work("outside updates")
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
            self.current = Work("<unknown>" if caller is None else caller.f_code.co_name)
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

    def _copy(
        self, work: Work, code: types.CodeType, offset: int, form: str, value: object
    ) -> None:
        """Count the entries `form` copies from `value`, or report `form` where `value` has
        entries but no length."""
        try:
            work.copied += _helper_length(value, self.codes) or 0
        except TypeError:
            work.unmeasured.append(_helper_label(code, offset, form))

    def call(self, code: types.CodeType, offset: int, function: object, argument: object) -> None:
        if threading.get_ident() != self.thread:
            return
        self.calls += 1
        work = self.outside if self.current is None else self.current
        if isinstance(function, types.GenericAlias):
            function = function.__origin__
        builtin = next((item.__name__ for item in _COPYING_BUILTINS if function is item), None)
        if builtin is not None:
            site = self.sites[id(code)].get(offset)
            # A call event carries the first argument, which is a keyword's value where the call
            # passes none by position. CPython returns an exact tuple or frozenset passed to its
            # own type unchanged.
            unchanged = type(argument) is function and function in (tuple, frozenset)
            if (site is None or site.arguments) and not unchanged:
                self._copy(work, code, offset, f"CALL {builtin}", argument)
            return
        if not isinstance(function, (types.BuiltinFunctionType, types.MethodDescriptorType)):
            return
        bound = getattr(function, "__self__", None)
        receiver = argument if bound is None or isinstance(bound, types.ModuleType) else bound
        name = function.__name__
        if name == "copy" and isinstance(receiver, (dict, list, set)):
            work.copied += len(cast("collections.abc.Sized", receiver))
        elif name == "fromkeys" and receiver is dict:
            self._copy(work, code, offset, "CALL fromkeys", argument)
        elif name in _UPDATING_METHODS or name in _COMBINING_METHODS:
            if not isinstance(receiver, _COLLECTIONS):
                return
            # The call event fires before the call, so the frame still holds its arguments.
            frame = sys._getframe(1)
            site = self.sites[id(code)].get(offset)
            operands = _helper_merged(site, argument, receiver is bound, frame)
            sizes, unknown = _helper_sizes(operands or (), frame, self.codes)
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
        sizes, unknown = _helper_sizes(form.operands, sys._getframe(1), self.codes, form.kept)
        # An operand whose entries no copy takes makes no copy: ints and bools use these
        # operators too. A generator expression's entries are loop steps, which `visited` counts.
        if None in sizes:
            return
        if unknown:
            work.unmeasured.append(_helper_label(code, offset, form.name))
            return
        work.copied += sum(size or 0 for size in (sizes[1:] if form.inplace else sizes))


def measure[T](
    call: collections.abc.Callable[[], T],
    *,
    outside_updates: bool = False,
    expect_calls: bool = True,
) -> tuple[T, tuple[Work, ...]]:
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
