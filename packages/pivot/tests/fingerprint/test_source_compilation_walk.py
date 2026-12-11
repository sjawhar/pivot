from __future__ import annotations

import ast
import dis
import pathlib
import types
import warnings
from typing import TYPE_CHECKING

import pytest

from pivot import source_compilation

if TYPE_CHECKING:
    from collections.abc import Iterator

_ROOT = pathlib.Path(__file__).resolve().parents[4]
_ORDINARY = {
    "plain": "class Worker:\n    pass\n",
    "shared-slot": "class Worker:\n    VALUE = 1\n",
    "nested": "class Outer:\n    class Inner:\n        pass\n",
    "free-vars": (
        "def factory(value):\n    class Worker:\n        captured = value\n    return Worker\n"
    ),
    "class-cell": (
        "def factory(value):\n"
        "    class Worker:\n"
        "        captured = value\n"
        "        def method(self):\n"
        "            return super().method()\n"
        "    return Worker\n"
    ),
    "generic": "class Worker[T]:\n    value: T\n",
    "decorated": "@decorate\nclass Worker:\n    pass\n",
    "docstring": 'class Worker:\n    "A class docstring."\n',
    "assigned-metadata": (
        "class Worker:\n"
        "    __module__ = 'elsewhere'\n"
        "    __qualname__ = 'Renamed'\n"
        "    __firstlineno__ = 500\n"
    ),
    "mimicked-prologue": (
        "class Worker:\n"
        "    __module__ = __name__\n"
        "    __qualname__ = 'Worker'\n"
        "    __firstlineno__ = 1\n"
    ),
    "cached-instructions": "class Worker:\n    value = external.attr\n    result = external(71)\n",
    "operand-equals-extended": "class Worker:\n"
    + "".join(f"    VALUE_{i} = {i + 1000}\n" for i in range(80)),
}
_EXTENDED = "class Worker:\n" + "".join(f"    VALUE_{i} = {i + 1000}\n" for i in range(300))
# A body that names `__firstlineno__` without storing it: decided without the dis fallback.
_NO_PROLOGUE = {"global-read": "def read():\n    return __firstlineno__\n"}


def _helper_sources() -> Iterator[tuple[str, str | bytes]]:
    yield from _ORDINARY.items()
    yield from _NO_PROLOGUE.items()
    yield "extended-args", _EXTENDED
    for line in (*range(1, 257), 257, 300, 1000):
        yield f"first-line-{line}", "\n" * (line - 1) + "class Worker:\n    pass\n"
    for path in sorted((_ROOT / "packages/pivot/src/pivot").rglob("*.py")):
        yield str(path.relative_to(_ROOT)), path.read_bytes()
    tests = pathlib.Path(__file__).parent
    for name in ("test_reload_class_markers.py", "test_reload_execution.py", "source_races.py"):
        data = (tests / name).read_bytes()
        yield name, data
        # The optimized AST also folds constant concatenations used to build reload sources.
        for optimized in (False, True):
            flags = ast.PyCF_ONLY_AST | (ast.PyCF_OPTIMIZED_AST if optimized else 0)
            tree = compile(data, name, "exec", flags=flags, dont_inherit=True)
            assert isinstance(tree, ast.Module), "Reload test sources must parse as modules"
            for index, node in enumerate(ast.walk(tree)):
                if isinstance(node, ast.Constant) and isinstance(node.value, str | bytes):
                    yield f"{name}-{'folded' if optimized else 'literal'}-{index}", node.value


def _helper_synthetic_modules() -> Iterator[tuple[str, types.CodeType]]:
    module = compile(_ORDINARY["plain"], "synthetic", "exec", dont_inherit=True)
    body = next(item for item in module.co_consts if isinstance(item, types.CodeType))
    instructions = tuple(dis.get_instructions(body))
    store = next(
        item.offset
        for item in instructions
        if item.opname == "STORE_NAME" and item.argval == "__firstlineno__"
    )
    slot = body.co_code[store - 1]
    variants = [
        ("early-firstlineno", body.replace(co_code=body.co_code[4:])),
        ("wrong-qualname", body.replace(co_qualname="NotWorker")),
        (
            "wrong-name",
            body.replace(
                co_names=tuple(
                    "other_name" if name == "__name__" else name for name in body.co_names
                )
            ),
        ),
        (
            "duplicate-firstlineno-name",
            body.replace(co_names=(*body.co_names, "__firstlineno__")),
        ),
        (
            "names-beyond-a-byte",
            body.replace(co_names=(*(f"_unused_{i}" for i in range(256)), *body.co_names)),
        ),
    ]
    for label, value in (
        ("zero", 0),
        ("negative", -1),
        ("bool", True),
        ("not-int", "line"),
    ):
        constants = list(body.co_consts)
        constants[slot] = value
        variants.append((label, body.replace(co_consts=tuple(constants))))
    for label, offset, opcode in (
        ("wrong-line-load", store - 2, dis.opmap["NOP"]),
        ("wrong-metadata-opcode", store - 10, dis.opmap["LOAD_CONST"]),
        ("no-firstlineno-store", store, dis.opmap["NOP"]),
    ):
        bytecode = bytearray(body.co_code)
        bytecode[offset] = opcode
        variants.append((label, body.replace(co_code=bytes(bytecode))))
    for opcode in dis.hasconst:
        bytecode = body.co_code[:-2] + bytes((opcode, slot))
        variants.append((f"shared-by-{dis.opname[opcode]}", body.replace(co_code=bytecode)))
    # A raw bytes.count of LOAD_CONST/slot would count this *unaligned* pair too.
    unaligned = bytes((dis.opmap["NOP"], dis.opmap["LOAD_CONST"], slot, 0))
    variants.append(
        (
            "unaligned-constant-pair",
            body.replace(co_code=body.co_code[:-2] + unaligned + body.co_code[-2:]),
        )
    )
    for name, replacement in variants:
        yield (
            name,
            module.replace(
                co_consts=tuple(replacement if item is body else item for item in module.co_consts)
            ),
        )


def _helper_compiled() -> Iterator[tuple[str, types.CodeType]]:
    for name, source in _helper_sources():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                warnings.simplefilter("ignore", DeprecationWarning)
                code = compile(source, name, "exec", dont_inherit=True)
        except (SyntaxError, ValueError):
            # Literal snippets that are not complete modules cannot contain compiled bodies.
            continue
        yield name, code


_COMPILED = tuple(_helper_compiled())
_CORPUS = (*_COMPILED, *_helper_synthetic_modules())


def _helper_compare_tree(
    original: types.CodeType,
    final: types.CodeType,
    markers: list[source_compilation.MarkerConstant],
    shared: set[int],
) -> bool:
    decision = source_compilation._class_constant_dis(original)
    changed = False
    own_marker: source_compilation.MarkerConstant | None = None
    assert len(final.co_consts) == len(original.co_consts), "Constant slots must not move"
    for slot, (before, after) in enumerate(zip(original.co_consts, final.co_consts, strict=True)):
        if isinstance(before, types.CodeType):
            assert isinstance(after, types.CodeType), "Code children must remain code objects"
            changed |= _helper_compare_tree(before, after, markers, shared)
        elif decision is not None and decision.unique and slot == decision.slot:
            assert type(after) is int and after == before, "Markers must preserve exact int values"
            assert after is not before, "A unique class line must acquire a fresh marker identity"
            own_marker = source_compilation.MarkerConstant(after, decision.value)
            changed = True
        else:
            assert after is before, (
                f"Non-marker constant {original.co_qualname}:{slot} must not change"
            )
    if own_marker is not None:
        markers.append(own_marker)
    if decision is not None and not decision.unique:
        shared.add(decision.value)
    assert (final is not original) == changed, "Only changed subtrees may acquire new code objects"
    return changed


@pytest.mark.parametrize(
    ("name", "code"), [pytest.param(name, code, id=name) for name, code in _CORPUS]
)
def test_fast_decision_matches_dis_or_declines(name: str, code: types.CodeType) -> None:
    for body in source_compilation.nested_codes(code):
        fast = source_compilation._class_constant_fast(body)
        slow = source_compilation._class_constant_dis(body)
        assert fast is NotImplemented or fast == slow, (
            f"Fast decision disagrees with dis for {name}:{body.co_qualname}: {fast} != {slow}"
        )


@pytest.mark.parametrize("name", [pytest.param(name, id=name) for name in _ORDINARY])
def test_ordinary_class_bodies_use_fast_decision(name: str) -> None:
    code = compile(_ORDINARY[name], name, "exec", dont_inherit=True)
    bodies = [
        body
        for body in source_compilation.nested_codes(code)
        if "__firstlineno__" in body.co_names and body.co_name != "<module>"
    ]
    assert bodies, "Each ordinary source must exercise a class body"
    for body in bodies:
        decision = source_compilation._class_constant_fast(body)
        assert decision is not NotImplemented and decision is not None, (
            f"Ordinary class {name}:{body.co_qualname} must not fall back"
        )


def test_extended_arguments_decline_fast_decision() -> None:
    code = compile(_EXTENDED, "extended-args", "exec", dont_inherit=True)
    body = next(body for body in source_compilation.nested_codes(code) if body.co_name == "Worker")
    decision = source_compilation._class_constant_dis(body)
    assert decision is not None, "The large class must still have a dis-recognized prologue"
    instructions = tuple(dis.get_instructions(body))
    assert any(item.opname == "EXTENDED_ARG" for item in instructions), "Exercise extended operands"
    assert any(
        item.opname == "LOAD_CONST"
        and item.arg is not None
        and item.arg > 255
        and item.arg % 256 == decision.slot
        for item in instructions
    ), "An extended LOAD_CONST must alias the prologue slot's low byte"
    assert source_compilation._class_constant_fast(body) is NotImplemented, (
        "Any EXTENDED_ARG must force the exact dis fallback"
    )


@pytest.mark.parametrize(
    ("name", "code"), [pytest.param(name, code, id=name) for name, code in _CORPUS]
)
def test_preparation_preserves_tree_constants_and_final_identities(
    name: str, code: types.CodeType
) -> None:
    prepared = source_compilation.prepare_code(code, name, "walk_corpus", name.encode())
    markers = list[source_compilation.MarkerConstant]()
    shared = set[int]()
    _helper_compare_tree(code, prepared.code, markers, shared)
    assert prepared.markers == tuple(markers), "Markers must follow constant-index postorder"
    for recorded, expected in zip(prepared.markers, markers, strict=True):
        assert recorded.marker is expected.marker, (
            "Record the marker held in the final constant slot"
        )
    assert prepared.shared_lines == frozenset(shared), (
        "Preserve all and only shared class line values"
    )
    final_codes = {id(body): body for body in source_compilation.nested_codes(prepared.code)}
    assert prepared.codes.keys() == final_codes.keys(), "Record exactly the FINAL code identities"
    for address, body in final_codes.items():
        assert prepared.codes[address]() is body, (
            "Each weakref must resolve to its FINAL code object"
        )


@pytest.mark.parametrize(
    "opcode", [pytest.param(opcode, id=dis.opname[opcode]) for opcode in dis.hasconst]
)
def test_every_constant_using_opcode_can_share_the_line_slot(opcode: int) -> None:
    module = dict(_CORPUS)[f"shared-by-{dis.opname[opcode]}"]
    body = next(
        body for body in source_compilation.nested_codes(module) if body.co_name == "Worker"
    )
    decision = source_compilation._class_constant_dis(body)
    assert decision is not None and not decision.unique, "Every dis.hasconst opcode shares its slot"
    assert source_compilation._class_constant_fast(body) == decision, (
        "Aligned unit counts must use the same opcode and argument predicate as dis"
    )


def test_wordcode_assumptions_hold_for_every_corpus_body() -> None:
    caches = 0
    for name, module in _CORPUS:
        for body in source_compilation.nested_codes(module):
            instructions = tuple(dis.get_instructions(body))
            ends = (*(item.offset for item in instructions[1:]), len(body.co_code))
            previous = None
            for instruction, end in zip(instructions, ends, strict=True):
                cached = body.co_code[instruction.offset + 2 : end]
                caches += len(cached)
                assert not any(cached), f"{name}:{body.co_qualname} co_code must zero CACHE units"
                assert instruction.opname not in ("LOAD_NAME", "STORE_NAME", "LOAD_CONST") or (
                    not cached
                ), "Class prologue opcodes must have no inline caches"
                assert (
                    instruction.arg is None
                    or previous == "EXTENDED_ARG"
                    or body.co_code[instruction.offset + 1] == instruction.arg
                ), "Without EXTENDED_ARG the raw operand is the full argument"
                previous = instruction.opname
    assert caches, "Exercise actual inline caches, not only cache-free bodies"


def test_an_operand_byte_equal_to_extended_arg_keeps_the_fast_decision() -> None:
    module = compile(_ORDINARY["operand-equals-extended"], "operand", "exec", dont_inherit=True)
    body = next(
        body for body in source_compilation.nested_codes(module) if body.co_name == "Worker"
    )
    assert dis.EXTENDED_ARG in body.co_code[1::2], "An operand must look like EXTENDED_ARG"
    assert dis.EXTENDED_ARG not in body.co_code[::2], "But no opcode may be EXTENDED_ARG"
    assert source_compilation._class_constant_fast(body) is not NotImplemented, (
        "Only aligned EXTENDED_ARG opcodes require fallback"
    )


def test_unaligned_constant_bytes_are_not_counted_as_uses() -> None:
    module = dict(_CORPUS)["unaligned-constant-pair"]
    body = next(
        body for body in source_compilation.nested_codes(module) if body.co_name == "Worker"
    )
    decision = source_compilation._class_constant_dis(body)
    assert decision is not None and decision.unique, "dis counts aligned instructions only"
    pair = bytes((dis.opmap["LOAD_CONST"], decision.slot))
    offsets = [
        offset for offset in range(len(body.co_code) - 1) if body.co_code.startswith(pair, offset)
    ]
    assert any(offset % 2 for offset in offsets), "Exercise an unaligned LOAD_CONST byte pair"
    assert source_compilation._class_constant_fast(body) == decision, (
        "The fast count must use aligned units, not raw byte pairs"
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, id=name)
        for name in (
            "early-firstlineno",
            "wrong-qualname",
            "wrong-name",
            "zero",
            "negative",
            "bool",
            "not-int",
            "wrong-line-load",
            "wrong-metadata-opcode",
            "duplicate-firstlineno-name",
            "names-beyond-a-byte",
        )
    ],
)
def test_unrecognized_shapes_decline_fast_decision(name: str) -> None:
    module = dict(_CORPUS)[name]
    body = next(
        body for body in source_compilation.nested_codes(module) if body.co_name == "Worker"
    )
    assert source_compilation._class_constant_fast(body) is NotImplemented, (
        f"Unrecognized shape {name} must go through dis"
    )


@pytest.mark.parametrize(
    ("name", "prefixes"),
    [
        pytest.param("free-vars", {"COPY_FREE_VARS"}, id="copy-free-vars"),
        pytest.param("class-cell", {"COPY_FREE_VARS", "MAKE_CELL"}, id="free-vars-and-class-cell"),
    ],
)
def test_closure_class_corpus_exercises_instructions_before_resume(
    name: str, prefixes: set[str]
) -> None:
    code = compile(_ORDINARY[name], name, "exec", dont_inherit=True)
    body = next(body for body in source_compilation.nested_codes(code) if body.co_name == "Worker")
    instructions = tuple(dis.get_instructions(body))
    resume = next(index for index, item in enumerate(instructions) if item.opname == "RESUME")
    assert prefixes <= {item.opname for item in instructions[:resume]}, (
        "Closure classes must exercise their compiler prefixes, not just ordinary RESUME bodies"
    )
