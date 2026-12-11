"""A compilation's final code, prepared from the code, bytes, filename and module name given.

`prepare_code` gives each class body's compiler-generated `__firstlineno__` constant that no
other instruction loads a fresh integer of the same value (a class marker), so a class keeps the
source of the compilation that built it, and collects a weak reference to every code object of
the final tree (`code_refs`), which selects the compilation's bytes. Preparation reads nothing
else: it publishes no source state, inspects no resident module and reserves no execution;
`loaded_source` records what it returns.
"""

from __future__ import annotations

import dis
import marshal
import os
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


def _mark_classes(
    code: types.CodeType, markers: list[MarkerConstant], shared: set[int]
) -> types.CodeType:
    constants = list(code.co_consts)
    changed = False
    for index, value in enumerate(constants):
        if isinstance(value, types.CodeType):
            constants[index] = _mark_classes(value, markers, shared)
            changed |= constants[index] is not value
    if code.co_name == "<module>" or "__firstlineno__" not in code.co_names:
        return code.replace(co_consts=tuple(constants)) if changed else code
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
        if len(uses) == 1:
            marker = _fresh_int(value)
            constants[load.arg] = marker
            markers.append(MarkerConstant(marker, value))
            changed = True
        else:
            shared.add(value)
        break
    return code.replace(co_consts=tuple(constants)) if changed else code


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
    code = _mark_classes(code, markers, shared)
    return PreparedCode(
        code,
        source_types.Loaded(filename, os.path.realpath(filename), name, data, digest_of(data)),
        code_refs(code),
        tuple(markers),
        frozenset(shared),
    )
