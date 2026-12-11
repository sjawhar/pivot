"""A compilation's final code, prepared from the code, bytes, filename and module name given.

`prepare_code` gives each class body's compiler-generated `__firstlineno__` constant that no
other instruction loads a fresh integer of the same value (a class marker), so a class keeps the
source of the compilation that built it. The same bottom-up walk collects a weak reference to
every final code object, which selects the compilation's bytes. Preparation reads nothing else:
it publishes no source state, inspects no resident module and reserves no execution;
`loaded_source` records what it returns.
"""

from __future__ import annotations

import array
import dis
import marshal
import os
import sys
import types
import weakref
from typing import TYPE_CHECKING, NamedTuple, cast

import xxhash

from pivot import source_types

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


class MarkerConstant(NamedTuple):
    marker: int
    original: int


class _ClassConstant(NamedTuple):
    slot: int
    value: int
    unique: bool


class PreparedCode(NamedTuple):
    code: types.CodeType
    loaded: source_types.Loaded
    codes: Mapping[int, weakref.ReferenceType[types.CodeType]]
    markers: tuple[MarkerConstant, ...]
    shared_lines: frozenset[int]


def digest_of(data: bytes) -> str:
    """The xxhash64 digest of `data`, as source records and their tokens carry it."""
    return xxhash.xxh64(data).hexdigest()


def _fresh_int(value: int) -> int:
    # Marshal's signed long uses base-2**15 digits. Its decoder makes an exact fresh int,
    # bypassing CPython's small-int cache without changing the metadata's numerical value.
    digits = bytearray()
    remaining = value
    while remaining:
        digits.extend((remaining & 0x7FFF).to_bytes(2, "little"))
        remaining >>= 15
    return cast("int", marshal.loads(b"l" + (len(digits) // 2).to_bytes(4, "little") + digits))


def _class_constant_dis(code: types.CodeType) -> _ClassConstant | None:
    """The class marker decision, from the original class body's fully decoded instructions."""
    constants = code.co_consts
    if code.co_name == "<module>" or "__firstlineno__" not in code.co_names:
        return None
    instructions = tuple(dis.get_instructions(code))
    for index, instruction in enumerate(instructions):
        if instruction.opname != "STORE_NAME" or instruction.argval != "__firstlineno__":
            continue
        if index < 5:
            break
        metadata = instructions[index - 5 : index - 1]
        if (
            # Match CPython 3.13's class prologue; never tag a user metadata assignment.
            tuple(item.opname for item in metadata)
            != ("LOAD_NAME", "STORE_NAME", "LOAD_CONST", "STORE_NAME")
            or metadata[0].argval != "__name__"
            or metadata[1].argval != "__module__"
            or metadata[2].argval != code.co_qualname
            or metadata[3].argval != "__qualname__"
        ):
            break
        load = instructions[index - 1]
        if load.opname != "LOAD_CONST" or load.arg is None:
            break
        value = constants[load.arg]
        if type(value) is not int or value <= 0:
            break
        # A shared compiler slot is also a user scalar. Never replace its identity.
        uses = [
            item for item in instructions if item.opcode in dis.hasconst and item.arg == load.arg
        ]
        return _ClassConstant(load.arg, value, len(uses) == 1)
    return None


_STORE_NAME = dis.opmap["STORE_NAME"]
_PROLOGUE = bytes(
    dis.opmap[name]
    for name in ("LOAD_NAME", "STORE_NAME", "LOAD_CONST", "STORE_NAME", "LOAD_CONST")
)


def _unit(opcode: int, arg: int) -> int:
    """One wordcode unit as `array("H")` holds it, in native byte order."""
    return int.from_bytes(bytes((opcode, arg)), sys.byteorder)


def _class_constant_fast(
    code: types.CodeType,
) -> _ClassConstant | None | types.NotImplementedType:
    """`_class_constant_dis`'s decision, read from CPython 3.13 wordcode; NotImplemented
    where the raw units alone cannot prove it."""
    if code.co_name == "<module>" or "__firstlineno__" not in code.co_names:
        return None
    bytecode = code.co_code
    name = code.co_names.index("__firstlineno__")
    # Without EXTENDED_ARG (an aligned opcode byte: an operand byte may equal it) each raw
    # operand is the full argument, so a name past one byte can only be named through it.
    if (
        dis.EXTENDED_ARG in bytecode[::2]
        or name > 255
        or code.co_names.count("__firstlineno__") != 1
    ):
        return NotImplemented
    # co_code zeros every inline CACHE unit, so no cache matches a nonzero opcode, and the
    # aligned units give C-level index and count.
    units = array.array("H", bytecode)
    try:
        index = units.index(_unit(_STORE_NAME, name))
    except ValueError:
        return None
    start = 2 * index
    # The prologue's opcodes take no inline caches in 3.13: these are the 5 instructions before.
    if index < 5 or bytecode[start - 10 : start : 2] != _PROLOGUE:
        return NotImplemented
    module_name, module, qualname, qualname_name, slot = bytecode[start - 9 : start : 2]
    value = code.co_consts[slot]
    if (
        code.co_names[module_name] != "__name__"
        or code.co_names[module] != "__module__"
        or code.co_consts[qualname] != code.co_qualname
        or code.co_names[qualname_name] != "__qualname__"
        or type(value) is not int
        or value <= 0
    ):
        return NotImplemented
    uses = sum(units.count(_unit(opcode, slot)) for opcode in dis.hasconst)
    return _ClassConstant(slot, value, uses == 1)


def _prepare_tree(
    code: types.CodeType,
    markers: list[MarkerConstant],
    shared: set[int],
    refs: dict[int, weakref.ReferenceType[types.CodeType]],
) -> types.CodeType:
    """Mark `code`'s tree bottom-up and return its final node; an unchanged subtree is reused."""
    constants: list[object] | None = None
    for index, value in enumerate(code.co_consts):
        if isinstance(value, types.CodeType):
            child = _prepare_tree(value, markers, shared, refs)
            if child is not value:
                if constants is None:
                    constants = list(code.co_consts)
                constants[index] = child
    decision = _class_constant_fast(code)
    if decision is NotImplemented:
        decision = _class_constant_dis(code)
    if decision is not None:
        if decision.unique:
            marker = _fresh_int(decision.value)
            if constants is None:
                constants = list(code.co_consts)
            constants[decision.slot] = marker
            markers.append(MarkerConstant(marker, decision.value))
        else:
            shared.add(decision.value)
    if constants is not None:
        code = code.replace(co_consts=tuple(constants))
    refs[id(code)] = weakref.ref(code)
    return code


def nested_codes(code: types.CodeType) -> Iterator[types.CodeType]:
    """`code` and each code object nested in its constants."""
    pending = [code]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(value for value in current.co_consts if isinstance(value, types.CodeType))


def code_refs(code: types.CodeType) -> Mapping[int, weakref.ReferenceType[types.CodeType]]:
    """Weak references to `code` and each code object nested in its constants, by identity."""
    refs = {id(current): weakref.ref(current) for current in nested_codes(code)}
    return types.MappingProxyType(refs)


def prepare_code(code: types.CodeType, filename: str, name: str, data: bytes) -> PreparedCode:
    """Prepare the final code tree once, outside publication and its retries."""
    markers = list[MarkerConstant]()
    shared = set[int]()
    refs = dict[int, weakref.ReferenceType[types.CodeType]]()
    code = _prepare_tree(code, markers, shared, refs)
    return PreparedCode(
        code,
        source_types.Loaded(filename, os.path.realpath(filename), name, data, digest_of(data)),
        types.MappingProxyType(refs),
        tuple(markers),
        frozenset(shared),
    )
