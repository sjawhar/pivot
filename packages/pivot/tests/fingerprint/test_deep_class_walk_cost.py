import ast
import functools
import importlib
import inspect
import json
import pathlib
import sys
import textwrap
import types
from collections.abc import Callable
from typing import Any, ClassVar

import pytest

from pivot import discovery, fingerprint, loaded_source


def test_a_standalone_stage_walk_reuses_each_base_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a surrounding engine pass, each ancestor must not restart its whole base walk."""
    module = types.ModuleType("deep_walk_cost")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(
        'DEEP = type("C0", (), {"marker": "A"})\n'
        + "for index in range(1, 60):\n"
        + '    DEEP = type(f"C{index}", (DEEP,), {})\n'
        + "def use(text):\n"
        + "    return text + DEEP().marker\n",
        vars(module),
    )
    computed = list[type[Any]]()
    original = fingerprint._computed_class_identity

    def counting(cls: type[Any]) -> str:
        computed.append(cls)
        return original(cls)

    monkeypatch.setattr(fingerprint, "_computed_class_identity", counting)
    first = fingerprint.get_stage_fingerprint(module.use)
    assert len(computed) < 3 * 60, len(computed)
    module.DEEP.__mro__[-2].marker = "B"
    second = fingerprint.get_stage_fingerprint(module.use)
    assert second != first, "A new standalone call must see the base's changed state"


def _shared_helper(text: str) -> str:
    return text.upper()


def _first_stage(text: str) -> str:
    return _shared_helper(text)


def _second_stage(text: str) -> str:
    return _shared_helper(text) + "!"


def _make_suffixer(suffix: str) -> Callable[[str], str]:
    def suffixer(text: str) -> str:
        return text + suffix

    return suffixer


_SUFFIX_A = _make_suffixer("a")
_SUFFIX_B = _make_suffixer("b")


def _stage_with_a(text: str) -> str:
    return _SUFFIX_A(text)


def _stage_with_b(text: str) -> str:
    return _SUFFIX_B(text)


@pytest.mark.parametrize(
    ("stages", "helpers"),
    [
        pytest.param((_first_stage, _second_stage), (_shared_helper,), id="one-helper"),
        pytest.param((_stage_with_a, _stage_with_b), (_SUFFIX_A, _SUFFIX_B), id="one-factory"),
    ],
)
def test_two_stages_of_one_pass_that_reach_one_helper_read_its_source_once(
    monkeypatch: pytest.MonkeyPatch,
    stages: tuple[Callable[[str], str], Callable[[str], str]],
    helpers: tuple[Callable[[str], str], ...],
) -> None:
    """The stages of a pipeline reach the same helpers, or closures one factory made, which share
    a code object. Within one pass that source is read and parsed once, not once for each stage
    whose walk reaches it; the tree each helper gets is its own source's, and each manifest is the
    one its stage gets alone."""
    alone = [fingerprint.get_stage_fingerprint(stage) for stage in stages]
    own = [ast.dump(ast.parse(textwrap.dedent(inspect.getsource(helper)))) for helper in helpers]
    reads = list[object]()
    original = loaded_source.getsource

    def counting(obj: Callable[..., Any] | types.CodeType, *, follow_wrapped: bool = True) -> str:
        reads.append(obj)
        return original(obj, follow_wrapped=follow_wrapped)

    monkeypatch.setattr(loaded_source, "getsource", counting)
    with fingerprint.fingerprint_pass():
        together = [fingerprint.get_stage_fingerprint(stage) for stage in stages]
        trees = [fingerprint._source_tree(helper) for helper in helpers]

    code = helpers[0].__code__
    helper_reads = [obj for obj in reads if obj is code or any(obj is h for h in helpers)]
    assert len(helper_reads) == 1, reads
    assert [None if tree is None else ast.dump(tree) for tree in trees] == own
    assert together == alone


class _ExposesCode:
    SUFFIX: ClassVar[str] = "x"

    def apply(self, text: str) -> str:
        return text + self.SUFFIX

    __code__: ClassVar[types.CodeType] = apply.__code__


def _uses_exposed_code(text: str) -> str:
    return _ExposesCode().apply(text)


def test_a_class_that_sets_code_to_its_method_s_keeps_the_method_s_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A class whose `__code__` is its method's code is parsed as the class, apart from the
    method. Given the class's tree, the method would record none of the attributes it reads
    through `self`, and a change to one would not change the manifest."""
    with fingerprint.fingerprint_pass():
        before = fingerprint.get_stage_fingerprint(_uses_exposed_code)
    monkeypatch.setattr(_ExposesCode, "SUFFIX", "y")
    with fingerprint.fingerprint_pass():
        after = fingerprint.get_stage_fingerprint(_uses_exposed_code)

    assert after != before


def test_a_symlink_retargeted_within_a_pass_gives_the_new_file_s_path(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function's source file is resolved on each use, so a module reloaded through a symlink
    retargeted within one pass is recorded at its new target, not at the one the pass saw first."""
    (set_project_root / "first.py").write_text("def helper() -> int:\n    return 1\n")
    (set_project_root / "second.py").write_text("def helper() -> int:\n    return 2\n")
    link = set_project_root / "retargeted_module.py"
    link.symlink_to(set_project_root / "first.py")
    monkeypatch.syspath_prepend(str(set_project_root))
    discovery.install_user_code_loader(str(set_project_root))
    try:
        module = importlib.import_module("retargeted_module")
        with fingerprint.fingerprint_pass():
            first = fingerprint._get_func_source_info(module.helper)
            link.unlink()
            link.symlink_to(set_project_root / "second.py")
            module = importlib.reload(module)
            second = fingerprint._get_func_source_info(module.helper)
    finally:
        sys.modules.pop("retargeted_module", None)

    assert first is not None and first[0] == "first.py", first
    assert second is not None and second[0] == "second.py", second


# --- `_is_user_class` skips class-dict members of builtin types that hold no code ---


class _PlainMember:
    """A plain heap base for a member whose type's bases change during a test."""


class _ListCachedProperty(  # pyright: ignore[reportUnsafeMultipleInheritance] - Both inits run.
    list[int], functools.cached_property[int]
):
    """A builtin-container subclass that holds executable code as a cached property."""

    def __init__(self, function: Callable[[Any], int]) -> None:
        list.__init__(self)
        functools.cached_property.__init__(self, function)


def _helper_user_function(owner: object) -> int:
    return hash(owner)


def _helper_unwrapped(function: Callable[[Any], int]) -> object:
    return function


def _helper_list_cached_property(function: Callable[[Any], int]) -> _ListCachedProperty:
    return _ListCachedProperty(function)


def _helper_library_class(members: dict[str, object]) -> type:
    """A class that holds `members` and whose module label is the standard library's `json`, so
    only its members can show user code."""
    return type("LibraryLike", (), {**members, "__module__": json.__name__})


def _helper_ignored_members() -> dict[str, object]:
    """One member of each builtin type whose members `_is_user_class` skips, by name."""
    return {
        "none_member": None,
        "bool_member": True,
        "int_member": 1,
        "float_member": 1.5,
        "str_member": "text",
        "bytes_member": b"data",
        "complex_member": 1j,
        "list_member": [1],
        "tuple_member": (1,),
        "dict_member": {"key": 1},
        "set_member": {1},
        "frozenset_member": frozenset({1}),
        "getset_descriptor_member": BaseException.__dict__["args"],
        "member_descriptor_member": slice.__dict__["start"],
        "method_descriptor_member": str.upper,
        "wrapper_descriptor_member": object.__init__,
        "classmethod_descriptor_member": dict.__dict__["fromkeys"],
        "method_wrapper_member": (1).__add__,
        "builtin_function_member": len,
    }


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(_helper_unwrapped, id="function"),
        pytest.param(staticmethod, id="staticmethod"),
        pytest.param(classmethod, id="classmethod"),
        pytest.param(property, id="property"),
        pytest.param(functools.partial, id="partial"),
        pytest.param(functools.cache, id="cache"),
        pytest.param(functools.cached_property, id="cached-property"),
        pytest.param(_helper_list_cached_property, id="list-subclass-cached-property"),
        pytest.param(functools.partialmethod, id="partialmethod"),
        pytest.param(functools.singledispatch, id="library-wrapper"),
    ],
)
def test_class_origin_keeps_every_executable_member_form(
    wrap: Callable[[Callable[[Any], int]], object],
) -> None:
    """A library-labelled class is user code when a member can run a test-module function."""
    cls = _helper_library_class({"member": wrap(_helper_user_function)})

    assert fingerprint._is_user_class(cls), "A member that runs user code makes the class user's"


def test_class_origin_ignores_builtin_only_members() -> None:
    cls = _helper_library_class(_helper_ignored_members())

    assert not fingerprint._is_user_class(cls), "Builtin-only members show no user code"


def test_class_origin_rechecks_a_member_after_its_type_changes_bases() -> None:
    """The same member type can gain a descriptor base between classifications."""
    member_type = type("Member", (_PlainMember,), {})
    member = member_type()
    vars(member)["func"] = _helper_user_function
    cls = _helper_library_class({"member": member})
    original_bases = member_type.__bases__

    assert not fingerprint._is_user_class(cls), "A plain instance holds no user code"
    try:
        member_type.__bases__ = (functools.cached_property,)
        assert type(member) is member_type, "Changing bases must preserve the member's real type"
        assert fingerprint._is_user_class(cls), "A cached_property reaches its user function"
    finally:
        member_type.__bases__ = original_bases
