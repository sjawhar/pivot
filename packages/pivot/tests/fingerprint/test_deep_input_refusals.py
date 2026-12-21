from __future__ import annotations

import ast
import functools
import json
import subprocess
import sys
import typing
from typing import TYPE_CHECKING, Any, cast, override

import click.testing
import pydantic
import pytest
from tests import deep_input_support, helpers, recursion_gc_support

from pivot import cli, exceptions, fingerprint, registry
from pivot.storage import state

if TYPE_CHECKING:
    import pathlib
    import types
    from collections.abc import Callable
_PYDANTIC_DEPTH_MESSAGES = (
    "Maximum serialization depth exceeded",
    "Circular reference detected (depth exceeded)",
)

_BASE = """\
import pydantic
from typing import Any


def target() -> None:
    return None
"""

_HINT = """\
_hint: Any = int
for _ in range({depth}):
    _hint = list[_hint]
target.__annotations__["return"] = _hint
"""

_HELPER_HINT = """\
def helper(value: int) -> int:
    return value


_hint: Any = int
for _ in range({depth}):
    _hint = list[_hint]
helper.__annotations__["value"] = _hint


def target() -> None:
    helper(1)
"""

_SCHEMA = """\
def descend(depth: int) -> dict[str, str]:
    if depth:
        return descend(depth - 1)
    return {{"type": "integer"}}


class DeepSchema(pydantic.BaseModel):
    value: int

    @classmethod
    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:
        return descend({depth})


target.__annotations__["return"] = DeepSchema
"""

_SERIALIZED_SCHEMA = """\
class SerializedSchema(pydantic.BaseModel):
    value: int

    @classmethod
    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:
        extra: Any = 1
        for _ in range({depth}):
            extra = [extra]
        return {{"extra": extra}}


target.__annotations__["return"] = SerializedSchema
"""

_FIELDS = """\
class Model(pydantic.BaseModel):
    value: int


_hint: Any = int
for _ in range({depth}):
    _hint = list[_hint]
Model.model_fields["value"].annotation = _hint
target.__annotations__["return"] = Model
"""

_EXTRA = """\
_extra: Any = 1
for _ in range({depth}):
    _extra = [_extra]


class Extra(pydantic.BaseModel):
    value: int = pydantic.Field(json_schema_extra={{"extra": _extra}})


target.__annotations__["return"] = Extra
"""

_CHAIN = """\
Model: Any = pydantic.create_model("Level0", value=(int, ...))
for _idx in range(1, {depth}):
    Model = pydantic.create_model(f"Level{{_idx}}", value=(Model, ...))
target.__annotations__["return"] = Model
"""

_REGISTER = """\
from pivot import Pipeline, stage

with Pipeline("measure") as pipeline:
    stage(target)()
"""


def _helper_source(kind: str, depth: int) -> str:
    if kind == "function":
        terms = " + ".join(["value"] * depth)
        return f"def target() -> None:\n    value = 1\n    _ = {terms}\n"
    if kind == "class":
        annotation = " | ".join(["int"] * depth)
        return (
            f"class DeepClass:\n    value: {annotation}\n\n"
            "def target() -> None:\n    _ = DeepClass()\n"
        )
    if kind == "dynamic_class":
        terms = " + ".join(["value"] * depth)
        return (
            f"def deep_method(self, value: int = 1) -> int:\n    return {terms}\n\n"
            'Dynamic = type("Dynamic", (), {"method": deep_method})\n\n'
            "def target() -> None:\n    _ = Dynamic()\n"
        )
    if kind == "helper":
        terms = " + ".join(["value"] * depth)
        return (
            f"def deep_helper(value: int = 1) -> int:\n    return {terms}\n\n"
            "def target() -> None:\n    deep_helper()\n"
        )
    if kind == "default_factory":
        terms = " + ".join(["value"] * depth)
        return (
            "import pydantic\n\n"
            f"def deep_factory(value: int = 1) -> int:\n    return {terms}\n\n"
            "class WithFactory(pydantic.BaseModel):\n"
            "    value: int = pydantic.Field(default_factory=deep_factory)\n\n"
            "def target(model: WithFactory) -> None:\n"
            "    _ = model\n"
        )
    if kind == "helper_hint":
        return "from typing import Any\n\n" + _HELPER_HINT.format(depth=depth)
    templates = {
        "hint": _HINT,
        "schema": _SCHEMA,
        "serialized_schema": _SERIALIZED_SCHEMA,
        "fields": _FIELDS,
        "extra": _EXTRA,
        "chain": _CHAIN,
    }
    return _BASE + "\n" + templates[kind].format(depth=depth)


def _helper_func(module: types.ModuleType, name: str = "target") -> Callable[..., Any]:
    return cast("Callable[..., Any]", vars(module)[name])


def _helper_refusal(kind: str, depth: int) -> str:
    return {
        "hint": "Type hint on 'target' is nested too deep to fingerprint",
        "helper_hint": (
            "Type hint on 'helper' is nested too deep to fingerprint\n"
            "Reached through: global 'helper'."
        ),
        "schema": (
            "Schema of 'DeepSchema' is nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
        "serialized_schema": (
            "Schema of 'SerializedSchema' is nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
        "fields": (
            "Field annotations on 'Model' are nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
        "extra": (
            "Schema of 'Extra' is nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
        "function": "Source of 'target' is nested too deep to fingerprint",
        "class": (
            "Source of 'DeepClass' is nested too deep to fingerprint\n"
            "Reached through: global 'DeepClass'."
        ),
        "dynamic_class": (
            "Source of 'deep_method' is nested too deep to fingerprint\n"
            "Reached through: global 'Dynamic'.\n"
            "Reached through: global 'Dynamic' -> member 'method'."
        ),
        "helper": (
            "Source of 'deep_helper' is nested too deep to fingerprint\n"
            "Reached through: global 'deep_helper'."
        ),
        "default_factory": (
            "Source of 'deep_factory' is nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
    }[kind]


def _helper_chain_refusal(message: str, depth: int) -> str:
    """The exact refusal of `_CHAIN` at `depth`: each model whose own schema is too deep, from the
    outermost in, each reached through the fields of the models above it. Pydantic overflows the
    stack at a model whose place depends on its release, the recursion limit and the frames below
    the walk (the same for every stage's refusal, `depth_bound.first_at_caller_depth`), so the
    innermost model reported is read from `message`; more than one must be."""
    assert "Schema of 'Level" in message, f"Expected a model of the chain reported: {message!r}"
    innermost = int(message.rsplit("Schema of 'Level", 1)[-1].split("'", 1)[0])
    assert innermost < depth - 1, f"Expected each model too deep to be reported: {message!r}"
    return "\n\n".join(
        f"Schema of 'Level{level}' is nested too deep to fingerprint\n"
        + "Reached through: class 0 of its type hints"
        + " -> class 0 of its field annotations" * (depth - 1 - level)
        + "."
        for level in range(depth - 1, innermost - 1, -1)
    )


def _helper_assert_refusal(call: Callable[[], object], expected: str) -> None:
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        call()
    message = str(caught.value)
    assert message == expected, f"Expected exact refusal {expected!r}, got {message!r}"
    assert "fingerprinting failed:" not in message, (
        f"Direct API leaked registry prefix: {message!r}"
    )
    deep_input_support.assert_no_generic_report(message)


def _helper_snapshot(root: pathlib.Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
        and not path.is_relative_to(root / ".pivot")
    }


def _helper_git_status(root: pathlib.Path) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
    ).stdout


def _helper_init_project(root: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    (root / ".gitignore").write_text(".pivot/\n__pycache__/\n")
    (root / "params.yaml").write_text("{}\n")
    (root / "data.txt").write_text("unchanged\n")
    (root / "metrics.json").write_text('{"score": 1}\n')
    (root / "data.txt.pvt").write_text('path: data.txt\nhash: "0123456789abcdef"\nsize: 10\n')
    (root / ".pivot" / "stages").mkdir(parents=True, exist_ok=True)
    lock = root / ".pivot" / "stages" / "untouched.lock"
    lock.write_text("sentinel lock\n")
    return lock


def _helper_deep_hint(depth: int) -> Any:
    hint: Any = int
    for _ in range(depth):
        hint = list[hint]
    return hint


def _helper_c_json_row9_depth() -> int:
    """Stack-relative C JSON decode depth with a 40-frame margin below CPython's 10,000 C cap.

    Measured at base under pytest (stack=32): nearest accepted depth is 9980 through
    get_stage_fingerprint_cached (W35a) and 9983 through _manifest_references_paths (W35b).
    10 * limit - stack - 40 yields 9928 at stack=32 (52/55 levels below base max).
    """
    return 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40


def _helper_recorded_reads(func: Callable[..., Any]) -> list[object]:
    _, raw_reads = fingerprint._stage_manifest(func, recording=True)
    return [[list(path), token] for path, token in raw_reads]


def _helper_raise_depth_value_error(_cls: object, **_kwargs: Any) -> dict[str, Any]:
    raise ValueError("Maximum serialization depth exceeded")


# ---------------------------------------------------------------------------------------------
# W02: Type hint dependencies (_hint_parts / _process_type_hint_dependencies)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("unsafe", [False, True], ids=["strict", "unsafe"])
def test_type_hint_nested_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unsafe: bool
) -> None:
    """A stage with a deeply nested type hint is refused by name, even under unsafe mode."""
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1" if unsafe else "0")
    module = helpers.project_module(same_stat_project, _helper_source("hint", 1200))
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("hint", 1200),
    )


def test_helper_type_hint_nested_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path,
) -> None:
    """A helper with a deeply nested type hint is refused naming the helper and its reach."""
    module = helpers.project_module(same_stat_project, _helper_source("helper_hint", 1200))
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("helper_hint", 1200),
    )


def test_type_hint_deep_refusal_collected_with_other_refusals(
    same_stat_project: pathlib.Path,
) -> None:
    """Deep type-hint refusal is collected alongside other refusals on the same stage."""
    prefix = "from typing import Any\n\nBAD = [1, 2]\n\ndef target() -> None:\n    _ = BAD\n\n"
    source = prefix + _HINT.format(depth=1200)
    module = helpers.project_module(same_stat_project, source)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(_helper_func(module))
    message = str(caught.value)
    assert "\n\n" in message, f"Expected two collected refusals: {message!r}"
    assert "non-scalar variable 'BAD'" in message, f"Missing sibling refusal: {message!r}"
    assert _helper_refusal("hint", 1200) in message, f"Missing hint refusal: {message!r}"
    deep_input_support.assert_no_generic_report(message)


def test_type_hint_deep_refusal_replays_as_cache_miss(
    same_stat_project: pathlib.Path,
) -> None:
    """Manifest-cache replay treats a deep type hint as a miss without recording a refusal."""
    module = helpers.project_module(same_stat_project, _BASE)
    func = _helper_func(module)
    reads = _helper_recorded_reads(func)
    assert fingerprint._recorded_reads_hold(func, reads), "Baseline reads must hold before mutation"
    fingerprint.get_stage_fingerprint_cached("measure/target", func)
    fingerprint.flush_manifest_cache()

    func.__annotations__["return"] = _helper_deep_hint(1200)
    fingerprint._get_type_hints_cache.pop(func, None)

    assert not fingerprint._recorded_reads_hold(func, reads), "Deep hint must be a replay miss"
    assert fingerprint._read_step(func, "hc:0") is fingerprint._UNREAD, (
        "Deep hc step must be unread"
    )
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
        _helper_refusal("hint", 1200),
    )


def test_type_hint_deep_refusal_not_hidden_by_pass_memo(
    same_stat_project: pathlib.Path,
) -> None:
    """Two stages sharing a deep-hint helper in one pass both receive the refusal."""
    source = (
        "from typing import Any\n\n"
        "def helper(value: int) -> int:\n"
        "    return value\n\n"
        "_hint: Any = int\n"
        "for _ in range(1200):\n"
        "    _hint = list[_hint]\n"
        'helper.__annotations__["value"] = _hint\n\n'
        "def stage_a() -> None:\n"
        "    helper(1)\n\n"
        "def stage_b() -> None:\n"
        "    helper(2)\n"
    )
    module = helpers.project_module(same_stat_project, source)
    expected = _helper_refusal("helper_hint", 1200)
    with fingerprint.fingerprint_pass():
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_a")),
            expected,
        )
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_b")),
            expected,
        )


# ---------------------------------------------------------------------------------------------
# W03: Pydantic model schema (_compute_schema_parts / _process_model_schema)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("unsafe", [False, True], ids=["strict", "unsafe"])
def test_pydantic_schema_nested_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unsafe: bool
) -> None:
    """A model whose model_json_schema recurses too deep is refused by name."""
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1" if unsafe else "0")
    module = helpers.project_module(same_stat_project, _helper_source("schema", 1200))
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("schema", 1200),
    )


def test_nested_model_chain_too_deep_for_schema_refuses_stage_by_name(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A create_model chain deeper than model_json_schema can walk is refused by name: each model
    whose own schema is too deep reports its depth."""
    # Under uv.lock's pydantic 2.14.1, create_model chains fail around 65 models (40 in 2.14.4).
    depth = 100
    module = helpers.project_module(
        same_stat_project, _helper_source("chain", depth), name="chain_stages"
    )
    # create_model classes have no source file of their own, so is_user_code reads sys.modules.
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(_helper_func(module))
    message = str(caught.value)
    assert message == _helper_chain_refusal(message, depth), message
    deep_input_support.assert_no_generic_report(message)


def _helper_at_depth(frames: int, call: Callable[[], object]) -> object:
    """``call()``, made ``frames`` frames deeper than this function's own caller makes it."""
    return call() if frames == 0 else _helper_at_depth(frames - 1, call)


@pytest.mark.parametrize(
    ("kind", "depth", "expected"),
    [
        # pydantic's schema of the chain overflows at a model that the stack below it decides,
        # and the refusal names each model from the outermost to that one
        pytest.param("chain", 100, str, id="chain-refused"),
        # The hint's walk fits the recursion limit from a fresh stack, not 600 frames deeper
        pytest.param("hint", 500, registry.ComputedFingerprint, id="hint-accepted"),
    ],
)
def test_a_stage_fingerprints_alike_from_any_caller_depth(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    depth: int,
    expected: type,
) -> None:
    """`registry.compute_fingerprint` gives a stage the same fingerprint, or the same refusal,
    whatever stack asks for it, as the run's settle, a prediction's walk and `pivot status` each
    ask from another: each part whose depth ``RecursionError`` bounds is met at the same place."""
    module = helpers.project_module(
        same_stat_project, _helper_source(kind, depth), name=f"{kind}_stages"
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    info = helpers.registry_stage_info(_helper_func(module))

    def outcome() -> object:
        try:
            return registry.compute_fingerprint("api/use", info, use_manifest_cache=False)
        except exceptions.PivotError as error:
            return str(error)

    # 600 frames of the default recursion limit of 1000
    shallow, deep = (_helper_at_depth(frames, outcome) for frames in (0, 600))
    assert isinstance(shallow, expected), shallow
    assert deep == shallow, "a deeper caller met a depth bound of the walk at another place"


def test_schema_json_payload_nested_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path,
) -> None:
    module = helpers.project_module(same_stat_project, _helper_source("serialized_schema", 15000))
    before = _helper_snapshot(same_stat_project)
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("serialized_schema", 15000),
    )
    assert _helper_snapshot(same_stat_project) == before, "Refused schema mutated project files"


def test_json_schema_extra_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path,
) -> None:
    """A json_schema_extra past pydantic's 255 serialization limit is refused by name."""
    module = helpers.project_module(same_stat_project, _helper_source("extra", 254))
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("extra", 254),
    )


def test_pydantic_schema_max_serialization_depth_phrase_refuses_stage_by_name(
    same_stat_project: pathlib.Path,
) -> None:
    """Pydantic-core 2.50.5+'s 'Maximum serialization depth exceeded' phrase is also refused."""
    source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "class ExtraNew(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "    @classmethod\n"
        "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
        '        raise ValueError("Maximum serialization depth exceeded")\n\n'
        "def target(model: ExtraNew) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        (
            "Schema of 'ExtraNew' is nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
    )


def test_pydantic_schema_other_value_error_still_propagates(
    same_stat_project: pathlib.Path,
) -> None:
    """Non-depth ValueErrors, including real cyclic references, propagate unchanged."""
    custom_source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "class CustomErr(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "    @classmethod\n"
        "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
        '        raise ValueError("custom schema boom")\n\n'
        "def target(model: CustomErr) -> None:\n"
        "    _ = model\n"
    )
    custom_mod = helpers.project_module(same_stat_project, custom_source, name="custom_err_mod")
    with pytest.raises(ValueError, match=r"^custom schema boom$"):
        fingerprint.get_stage_fingerprint(_helper_func(custom_mod))

    cycle_source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "_cycle: list[Any] = []\n"
        "_cycle.append(_cycle)\n\n"
        "class CyclicExtra(pydantic.BaseModel):\n"
        '    value: int = pydantic.Field(json_schema_extra={"loop": _cycle})\n\n'
        "def target(model: CyclicExtra) -> None:\n"
        "    _ = model\n"
    )
    cycle_mod = helpers.project_module(same_stat_project, cycle_source, name="cyclic_extra_mod")
    with pytest.raises(ValueError, match=r"id repeated"):
        fingerprint.get_stage_fingerprint(_helper_func(cycle_mod))


@pytest.mark.parametrize("phrase", _PYDANTIC_DEPTH_MESSAGES)
def test_compute_schema_parts_longer_message_holding_depth_phrase_propagates(
    tmp_path: pathlib.Path, phrase: str
) -> None:
    """A custom ValueError whose longer message holds a pydantic depth phrase propagates."""
    message = f"custom schema check: {phrase} in field 'value'"
    source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "class LongerPhrase(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "    @classmethod\n"
        "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
        f"        raise ValueError({message!r})\n"
    )
    module = helpers.project_module(tmp_path, source, name="longer_phrase_mod")
    with pytest.raises(ValueError) as caught:
        fingerprint._compute_schema_parts(vars(module)["LongerPhrase"])
    assert type(caught.value) is ValueError, f"Expected the custom error, got {caught.value!r}"
    assert str(caught.value) == message, f"Custom ValueError changed: {caught.value!r}"


def test_pydantic_schema_deep_refusal_collected_with_other_refusals(
    same_stat_project: pathlib.Path,
) -> None:
    """Deep schema refusal is collected alongside other refusals on the same stage."""
    prefix = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "BAD = [1, 2]\n\n"
        "def target() -> None:\n"
        "    _ = BAD\n\n"
    )
    source = prefix + _SCHEMA.format(depth=1200)
    module = helpers.project_module(same_stat_project, source)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(_helper_func(module))
    message = str(caught.value)
    assert "\n\n" in message, f"Expected two collected refusals: {message!r}"
    assert "non-scalar variable 'BAD'" in message, f"Missing sibling refusal: {message!r}"
    assert _helper_refusal("schema", 1200) in message, f"Missing schema refusal: {message!r}"
    deep_input_support.assert_no_generic_report(message)


def test_pydantic_schema_deep_refusal_replays_as_cache_miss(
    same_stat_project: pathlib.Path,
) -> None:
    """Manifest-cache replay treats a deep model schema as a miss without recording a refusal."""
    source = (
        "import pydantic\n\n"
        "class DeepSchema(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "def target(model: DeepSchema) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    func = _helper_func(module)
    reads = _helper_recorded_reads(func)
    assert fingerprint._recorded_reads_hold(func, reads), "Baseline reads must hold before mutation"
    fingerprint.get_stage_fingerprint_cached("measure/target", func)
    fingerprint.flush_manifest_cache()

    model_cls = vars(module)["DeepSchema"]
    model_cls.model_json_schema = classmethod(_helper_raise_depth_value_error)

    assert not fingerprint._recorded_reads_hold(func, reads), "Deep schema must be a replay miss"
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
        _helper_refusal("schema", 1200),
    )


def test_pydantic_schema_deep_refusal_not_hidden_by_pass_memo(
    same_stat_project: pathlib.Path,
) -> None:
    """Two stages sharing a deep-schema model in one pass both receive the refusal."""
    source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "def descend(depth: int) -> dict[str, str]:\n"
        "    if depth:\n"
        "        return descend(depth - 1)\n"
        '    return {"type": "integer"}\n\n'
        "class DeepSchema(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "    @classmethod\n"
        "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
        "        return descend(1200)\n\n"
        "def stage_a(model: DeepSchema) -> None:\n"
        "    _ = model\n\n"
        "def stage_b(model: DeepSchema) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    expected = _helper_refusal("schema", 1200)
    with fingerprint.fingerprint_pass():
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_a")),
            expected,
        )
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_b")),
            expected,
        )


# ---------------------------------------------------------------------------------------------
# W04: Pydantic model field annotations (_model_field_classes / _process_model_schema)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("unsafe", [False, True], ids=["strict", "unsafe"])
def test_model_field_annotation_nested_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unsafe: bool
) -> None:
    """A pydantic model with deeply nested field annotation is refused by name."""
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1" if unsafe else "0")
    module = helpers.project_module(same_stat_project, _helper_source("fields", 1200))
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("fields", 1200),
    )


def test_model_field_annotation_deep_refusal_collected_with_schema_refusal(
    same_stat_project: pathlib.Path,
) -> None:
    """A model with both deep field annotation and deep schema reports both refusals."""
    source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "def descend(depth: int) -> dict[str, str]:\n"
        "    if depth:\n"
        "        return descend(depth - 1)\n"
        '    return {"type": "integer"}\n\n'
        "class BothDeep(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "    @classmethod\n"
        "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
        "        return descend(1200)\n\n"
        "_hint: Any = int\n"
        "for _ in range(1200):\n"
        "    _hint = list[_hint]\n"
        'BothDeep.model_fields["value"].annotation = _hint\n\n'
        "def target(model: BothDeep) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    expected = (
        "Field annotations on 'BothDeep' are nested too deep to fingerprint\n"
        "Reached through: class 0 of its type hints.\n\n"
        "Schema of 'BothDeep' is nested too deep to fingerprint\n"
        "Reached through: class 0 of its type hints."
    )
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        expected,
    )


def test_model_field_annotation_deep_refusal_replays_as_cache_miss(
    same_stat_project: pathlib.Path,
) -> None:
    """Manifest-cache replay treats a deep field annotation as a miss without recording."""
    source = (
        "import pydantic\n\n"
        "class Model(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "def target(model: Model) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    func = _helper_func(module)
    reads = _helper_recorded_reads(func)
    assert fingerprint._recorded_reads_hold(func, reads), "Baseline reads must hold before mutation"
    fingerprint.get_stage_fingerprint_cached("measure/target", func)
    fingerprint.flush_manifest_cache()

    model_cls = vars(module)["Model"]
    model_cls.model_fields["value"].annotation = _helper_deep_hint(1200)

    assert not fingerprint._recorded_reads_hold(func, reads), "Deep field hint must be replay miss"
    assert fingerprint._read_step(model_cls, "fc:0") is fingerprint._UNREAD, (
        "Deep fc step must be unread"
    )
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
        _helper_refusal("fields", 1200),
    )


def test_model_field_annotation_deep_refusal_not_hidden_by_pass_memo(
    same_stat_project: pathlib.Path,
) -> None:
    """Two stages sharing a model with deep field annotations in one pass both get refused."""
    source = (
        "import pydantic\n"
        "from typing import Any\n\n"
        "class Model(pydantic.BaseModel):\n"
        "    value: int\n\n"
        "_hint: Any = int\n"
        "for _ in range(1200):\n"
        "    _hint = list[_hint]\n"
        'Model.model_fields["value"].annotation = _hint\n\n'
        "def stage_a(model: Model) -> None:\n"
        "    _ = model\n\n"
        "def stage_b(model: Model) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    expected = _helper_refusal("fields", 1200)
    with fingerprint.fingerprint_pass():
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_a")),
            expected,
        )
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_b")),
            expected,
        )


# ---------------------------------------------------------------------------------------------
# W05: Function & class source AST (_compute_function_hash / hash_function_ast)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "refused_symbol", "unsafe"),
    [
        pytest.param("function", "target", False, id="function-strict"),
        pytest.param("function", "target", True, id="function-unsafe"),
        pytest.param("class", "DeepClass", False, id="class"),
        pytest.param("dynamic_class", "deep_method", False, id="dynamic-class"),
        pytest.param("helper", "deep_helper", False, id="helper"),
        pytest.param("default_factory", "deep_factory", False, id="default-factory"),
    ],
)
def test_function_source_nested_too_deep_refuses_stage_by_name(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    refused_symbol: str,
    unsafe: bool,
) -> None:
    """Deep function/class/factory source refuses by name and writes no AST cache entry."""
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1" if unsafe else "0")
    module = helpers.project_module(same_stat_project, _helper_source(kind, 1200))
    refused_obj = vars(module)[refused_symbol]
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal(kind, 1200),
    )
    assert refused_obj not in fingerprint._hash_function_ast_cache, (
        "Refused AST hash must never enter the in-memory cache"
    )
    pending = [
        entry
        for entries in fingerprint._pending_ast_writes.values()
        for entry in entries
        if refused_symbol in entry[2]
    ]
    assert pending == [], f"Refused AST hash queued for persistent cache: {pending!r}"
    fingerprint.flush_ast_hash_cache()
    with state.StateDB(same_stat_project / ".pivot", readonly=True) as db:
        entries = db.iter_prefix(b"fp:")
    assert not any(refused_symbol.encode() in key for key, _ in entries), (
        f"Refused AST hash persisted to StateDB: {entries!r}"
    )


@pytest.mark.parametrize("cached", [False, True], ids=["uncached", "cached"])
def test_function_source_deep_refusal_collected_with_sibling_refusals(
    same_stat_project: pathlib.Path, cached: bool
) -> None:
    """Deep source refusals collect with sibling refusals on self and across helpers."""
    terms = " + ".join(["value"] * 1200)
    compute = (
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target")
        if cached
        else fingerprint.get_stage_fingerprint
    )
    self_sibling_source = (
        f"BAD = [1, 2]\n\ndef target() -> None:\n    _ = BAD\n    value = 1\n    _ = {terms}\n"
    )
    mod1 = helpers.project_module(same_stat_project, self_sibling_source, name="self_sib_mod")
    with pytest.raises(exceptions.StageDefinitionError) as caught1:
        compute(_helper_func(mod1))
    msg1 = str(caught1.value)
    assert "\n\n" in msg1, f"Expected both self and sibling refusals: {msg1!r}"
    assert "non-scalar variable 'BAD'" in msg1, f"Missing sibling refusal: {msg1!r}"
    assert "Source of 'target' is nested too deep to fingerprint" in msg1, (
        f"Missing self deep-source refusal: {msg1!r}"
    )
    deep_input_support.assert_no_generic_report(msg1)

    two_helpers_source = (
        f"def helper_a(value: int = 1) -> int:\n    return {terms}\n\n"
        f"def helper_b(value: int = 1) -> int:\n    return {terms}\n\n"
        "def target() -> None:\n"
        "    helper_a()\n"
        "    helper_b()\n"
    )
    mod2 = helpers.project_module(same_stat_project, two_helpers_source, name="two_helpers_mod")
    with pytest.raises(exceptions.StageDefinitionError) as caught2:
        compute(_helper_func(mod2))
    msg2 = str(caught2.value)
    assert "\n\n" in msg2, f"Expected both helper refusals: {msg2!r}"
    assert "Source of 'helper_a' is nested too deep to fingerprint" in msg2, (
        f"Missing helper_a refusal: {msg2!r}"
    )
    assert "Source of 'helper_b' is nested too deep to fingerprint" in msg2, (
        f"Missing helper_b refusal: {msg2!r}"
    )
    deep_input_support.assert_no_generic_report(msg2)


def test_loader_method_deep_source_collects_each_refusal(
    same_stat_project: pathlib.Path,
) -> None:
    terms = " + ".join(["value"] * 1200)
    source = (
        "import dataclasses\nfrom pivot import loaders\n\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class DeepLoader(loaders.Loader[int]):\n"
        f"    def load(self, path):\n        value = 1\n        return {terms}\n\n"
        f"    def save(self, data, path):\n        value = 1\n        return {terms}\n"
    )
    module = helpers.project_module(same_stat_project, source)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_loader_fingerprint(vars(module)["DeepLoader"]())
    message = str(caught.value)
    assert "Source of 'DeepLoader.load' is nested too deep to fingerprint" in message
    assert "Source of 'DeepLoader.save' is nested too deep to fingerprint" in message
    assert "\n\n" in message
    deep_input_support.assert_no_generic_report(message)


def test_loader_config_deep_callables_collect_each_refusal_by_field(
    same_stat_project: pathlib.Path,
) -> None:
    terms = " + ".join(["value"] * 1200)
    source = (
        "import dataclasses\nimport threading\nfrom typing import Any\n"
        "from pivot import loaders\n\n"
        f"def deep_a(value=1):\n    return {terms}\n\n"
        f"def deep_b(value=1):\n    return {terms}\n\n"
        f"def deep_c(value=1):\n    return {terms}\n\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class ConfigLoader(loaders.Loader[int]):\n"
        "    first: Any\n    second: Any\n    guard: Any\n\n"
        "    def load(self, path):\n        return 1\n\n"
        "    def save(self, data, path):\n        return None\n\n"
        "LOADER = ConfigLoader(first=(deep_a, deep_c), second=deep_b, guard=threading.Lock())\n"
    )
    module = helpers.project_module(same_stat_project, source, name="loader_config_deep")
    before = _helper_snapshot(same_stat_project)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_loader_fingerprint(vars(module)["LOADER"])
    message = str(caught.value)
    refusals = message.split("\n\n")
    assert (
        "Source of 'deep_a' is nested too deep to fingerprint\n"
        "Reached through: config field 'first' -> item 0."
    ) in refusals, message
    assert (
        "Source of 'deep_c' is nested too deep to fingerprint\n"
        "Reached through: config field 'first' -> item 1."
    ) in refusals, message
    assert (
        "Source of 'deep_b' is nested too deep to fingerprint\n"
        "Reached through: config field 'second'."
    ) in refusals, message
    assert (
        "bound value 'loader_config_deep.ConfigLoader.guard' keeps state Pivot cannot read "
        "(type: _thread.lock)."
    ) in message, message
    assert "Reached through: config field 'guard'." in message, message
    deep_input_support.assert_no_generic_report(message)
    assert _helper_snapshot(same_stat_project) == before, "Refused loader mutated project files"


@pytest.mark.parametrize(
    ("kind", "source", "reaches"),
    [
        pytest.param(
            "dataclass",
            """\
import dataclasses

@dataclasses.dataclass
class Cfg:
    f: Any = (deep_a, deep_b)

def target() -> None:
    _ = BAD
    _ = Cfg()
""",
            (
                "Reached through: global 'Cfg' -> the default of field 'f' -> item 0.",
                "Reached through: global 'Cfg' -> the default of field 'f' -> item 1.",
            ),
            id="dataclass-default",
        ),
        pytest.param(
            "params_default",
            """\
from pivot import StageParams

class P(StageParams):
    f: Any = None

def target(params: P = P(f=(deep_a, deep_b))) -> None:
    _ = BAD
    _ = params.f
""",
            (
                "Reached through: the default of parameter 'params' -> attribute 'f' -> item 0.",
                "Reached through: the default of parameter 'params' -> attribute 'f' -> item 1.",
            ),
            id="params-default",
        ),
        pytest.param(
            "model_config",
            """\
import pydantic

class M(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(
        alias_generator=pydantic.AliasGenerator(alias=deep_a, validation_alias=deep_b)
    )

    def cfg(self):
        return self.model_config

def target() -> None:
    _ = BAD
    _ = M().cfg()
""",
            (
                "Reached through: global 'M' -> its model_config -> the value at key "
                + '"alias_generator" -> slot 0:AliasGenerator.alias.',
                "Reached through: global 'M' -> its model_config -> the value at key "
                + '"alias_generator" -> slot 0:AliasGenerator.validation_alias.',
            ),
            id="model-config",
        ),
        pytest.param(
            "partial",
            """\
import functools

def use(func, other):
    return func() + other()

BOUND = functools.partial(use, deep_a, deep_b)

def target() -> None:
    _ = BAD
    _ = BOUND()
""",
            (
                "Reached through: global 'BOUND' -> argument 0.",
                "Reached through: global 'BOUND' -> argument 1.",
            ),
            id="partial-args",
        ),
        pytest.param(
            "wrapped",
            """\
class Holder:
    def __init__(self):
        self.func = deep_a
        self.other = deep_b

    def __call__(self):
        return self.func() + self.other()

def plain():
    return 1

plain.__wrapped__ = Holder()

def target() -> None:
    _ = BAD
    _ = plain()
""",
            (
                "Reached through: global 'plain' -> the function it wraps -> attribute 'func'.",
                "Reached through: global 'plain' -> the function it wraps -> attribute 'other'.",
            ),
            id="wrapped-instance",
        ),
        pytest.param(
            "enum_attribute",
            """\
import enum

class Op(enum.Enum):
    ADD = (deep_a, deep_b)

class Holder:
    op = Op.ADD

    def run(self):
        return self.op

def target() -> None:
    _ = BAD
    _ = Holder().run()
""",
            (
                "Reached through: global 'Holder' -> class attribute 'op' -> item 0.",
                "Reached through: global 'Holder' -> class attribute 'op' -> item 1.",
            ),
            id="enum-member-instance-read",
        ),
        pytest.param(
            "enum_class_read",
            """\
import enum

class Op(enum.Enum):
    ADD = (deep_a, deep_b)

class Holder:
    op = Op.ADD

def target() -> None:
    _ = BAD
    _ = Holder.op
""",
            (
                "Reached through: global 'Holder' -> class attribute 'op' -> item 0.",
                "Reached through: global 'Holder' -> class attribute 'op' -> item 1.",
            ),
            id="enum-member-class-read",
        ),
        pytest.param(
            "local_loader",
            """\
import dataclasses
from pivot import loaders

def make():
    @dataclasses.dataclass(frozen=True)
    class LocalLoader(loaders.Loader[int]):
        load = deep_a

        def save(self, data, path):
            return None

    return LocalLoader

@dataclasses.dataclass
class Cfg:
    f: Any = (make()(), deep_b)

def target() -> None:
    _ = BAD
    _ = Cfg()
""",
            (
                "Reached through: global 'Cfg' -> the default of field 'f' -> item 0.",
                "Reached through: global 'Cfg' -> the default of field 'f' -> item 1.",
            ),
            id="local-loader-class-key",
        ),
    ],
)
def test_value_root_deep_sources_collect_each_refusal(
    same_stat_project: pathlib.Path, kind: str, source: str, reaches: tuple[str, str]
) -> None:
    """Two deep functions in one value root are each refused, beside an independent refusal."""
    module = helpers.project_module(
        same_stat_project, _helper_two_deep_source(source), name=f"deep_value_{kind}"
    )
    before = _helper_snapshot(same_stat_project)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(_helper_func(module))
    message = str(caught.value)
    for name, reach in zip(("deep_a", "deep_b"), reaches, strict=True):
        assert reach in _helper_deep_reaches(message, name), message
    assert "captures non-scalar variable 'BAD' (type: list)." in message, message
    deep_input_support.assert_no_generic_report(str(caught.value))
    assert _helper_snapshot(same_stat_project) == before, "Refused stage mutated project files"


def _helper_cold_and_cached_refusals(func: Callable[..., Any]) -> list[str]:
    """The refusal of a cold fingerprint of `func`, then of two cached ones each run as a stage's
    run runs it, inside its scope: a stage the scope does not refuse queues its manifest to be
    written, so a refused one must queue none."""
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(func)
    messages = [str(caught.value)]
    for _ in range(2):
        with (
            pytest.raises(exceptions.StageDefinitionError) as caught,
            fingerprint.stage_fingerprint_scope("measure/target", None),
        ):
            fingerprint.get_stage_fingerprint_cached("measure/target", func)
            queued = [
                e for entries in fingerprint._pending_manifest_writes.values() for e in entries
            ]
            assert queued == [], f"A refused stage queued a manifest write: {queued!r}"
        messages.append(str(caught.value))
    return messages


def _helper_refusal_heads(message: str) -> set[str]:
    """The first line of each refusal in `message`, without the stage name a capture names."""
    return {
        refusal.split("\n", 1)[0].split("': ", 1)[-1]
        if refusal.startswith("Stage '")
        else refusal.split("\n", 1)[0]
        for refusal in message.split("\n\n")
    }


def _helper_deep_reaches(message: str, name: str) -> list[str]:
    """The reach lines of the deep-source refusal of `name` in `message`, or none."""
    head = f"Source of '{name}' is nested too deep to fingerprint"
    for refusal in message.split("\n\n"):
        lines = refusal.split("\n")
        if lines[0] == head:
            return [line for line in lines[1:] if line.startswith("Reached through: ")]
    return []


def _helper_two_deep_source(body: str) -> str:
    terms = " + ".join(["value"] * 1200)
    return (
        "from typing import Any\n\nBAD = [1, 2]\n\n"
        f"def deep_a(value=1):\n    return {terms}\n\n"
        f"def deep_b(value=1):\n    return {terms}\n\n"
        f"{body}"
    )


@pytest.mark.parametrize(
    ("keywords", "expected"),
    [
        pytest.param(
            "second=deep_b",
            "Source of 'deep_b' is nested too deep to fingerprint\n"
            + "Reached through: global 'BOUND' -> keyword argument 'second'.",
            id="deep-keyword",
        ),
        pytest.param(
            "guard=threading.Lock()",
            "bound value 'deep_keyword.BOUND.kwargs[guard]' keeps state Pivot cannot read "
            + "(type: _thread.lock).",
            id="lock-keyword",
        ),
    ],
)
def test_partial_deep_argument_keeps_its_keywords_refusals(
    same_stat_project: pathlib.Path, keywords: str, expected: str
) -> None:
    """A deep argument of a partial leaves its keywords walked; a cached call stores nothing."""
    body = (
        "import functools\nimport threading\n\n"
        "def use(func, **kwargs):\n    return func()\n\n"
        f"BOUND = functools.partial(use, deep_a, {keywords})\n\n"
        "def target() -> None:\n    _ = BOUND()\n"
    )
    module = helpers.project_module(
        same_stat_project, _helper_two_deep_source(body), name="deep_keyword"
    )
    func = _helper_func(module)
    for message in _helper_cold_and_cached_refusals(func):
        reaches = _helper_deep_reaches(message, "deep_a")
        assert "Reached through: global 'BOUND' -> argument 0." in reaches, message
        assert expected in message, message
        deep_input_support.assert_no_generic_report(message)


def test_deep_function_in_a_closure_cell_of_a_value_root_is_refused(
    same_stat_project: pathlib.Path,
) -> None:
    """A deep function reached only through a closure cell of a function a value root holds is
    refused, beside the root's other refusals."""
    body = (
        "import functools\nimport threading\n\n"
        "def make():\n"
        "    inner = deep_a\n"
        "    def outer():\n        return inner()\n"
        "    return outer\n\n"
        "def use(func, guard=None):\n    return func()\n\n"
        "BOUND = functools.partial(use, make(), guard=threading.Lock())\n\n"
        "def target() -> None:\n    _ = BOUND()\n"
    )
    module = helpers.project_module(
        same_stat_project, _helper_two_deep_source(body), name="deep_cell"
    )
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(_helper_func(module))
    message = str(caught.value)
    assert "Source of 'deep_a' is nested too deep to fingerprint\n" in message, message
    assert "bound value 'deep_cell.BOUND.kwargs[guard]' keeps state Pivot cannot read" in message
    deep_input_support.assert_no_generic_report(message)


def test_deep_class_in_a_value_root_beside_a_deep_function_is_refused(
    same_stat_project: pathlib.Path,
) -> None:
    """A class whose statement is too deep to hash, met inside a value (its key is its identity),
    is refused beside a deep function in the same root."""
    terms = " + ".join(["value"] * 1200)
    body = (
        "import functools\n\n"
        "def make():\n"
        "    class Deep:\n"
        f"        def method(self, value=1):\n            return {terms}\n"
        "    return Deep\n\n"
        "def use(cls, func):\n    return cls, func\n\n"
        "BOUND = functools.partial(use, make(), deep_b)\n\n"
        "def target() -> None:\n    _ = BOUND()\n"
    )
    module = helpers.project_module(
        same_stat_project, _helper_two_deep_source(body), name="deep_class"
    )
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_stage_fingerprint(_helper_func(module))
    message = str(caught.value)
    assert "Source of 'make.<locals>.Deep.method' is nested too deep to fingerprint" in message
    reaches = _helper_deep_reaches(message, "deep_b")
    assert "Reached through: global 'BOUND' -> argument 1." in reaches, message
    deep_input_support.assert_no_generic_report(message)


def test_value_root_deep_sources_refuse_each_stage_of_one_pass(
    same_stat_project: pathlib.Path,
) -> None:
    """Two stages sharing one value root with two deep functions are both refused in one pass."""
    body = (
        "import functools\n\n"
        "def use(func, other):\n    return func() + other()\n\n"
        "BOUND = functools.partial(use, deep_a, deep_b)\n\n"
        "def stage_a() -> None:\n    _ = BOUND()\n\n"
        "def stage_b() -> None:\n    _ = BOUND()\n"
    )
    module = helpers.project_module(
        same_stat_project, _helper_two_deep_source(body), name="deep_shared"
    )
    with fingerprint.fingerprint_pass():
        for name in ("stage_a", "stage_b"):
            with pytest.raises(exceptions.StageDefinitionError) as caught:
                fingerprint.get_stage_fingerprint(_helper_func(module, name))
            message = str(caught.value)
            for deep, step in (("deep_a", "argument 0"), ("deep_b", "argument 1")):
                reach = f"Reached through: global 'BOUND' -> {step}."
                assert reach in _helper_deep_reaches(message, deep), message


_REFUSER = """\
BAD = [1, 2]


class Refuser(pydantic.BaseModel):
    x: int = 1

    def read(self):
        return BAD


_hint: Any = int
for _ in range(1100):
    _hint = list[_hint]
"""

_BAD_CAPTURE = "captures non-scalar variable 'BAD' (type: list)."


@pytest.mark.parametrize(
    ("kind", "body", "expected"),
    [
        pytest.param(
            "hints",
            """\
def target() -> None:
    return None


target.__annotations__["a"] = _hint
target.__annotations__["b"] = Refuser
""",
            ["Type hint on 'target' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="type-hints",
        ),
        pytest.param(
            "fields",
            """\
class M(pydantic.BaseModel):
    a: int = 1
    b: Refuser | None = None


M.model_fields["a"].annotation = _hint


def target(model: M) -> None:
    _ = model
""",
            ["Field annotations on 'M' are nested too deep to fingerprint", _BAD_CAPTURE],
            id="field-annotations",
        ),
        pytest.param(
            "schema",
            """\
def descend(depth: int) -> dict[str, str]:
    if depth:
        return descend(depth - 1)
    return {"type": "integer"}


class M(pydantic.BaseModel):
    value: int = 1
    guard: Any = threading.Lock()

    @classmethod
    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:
        return descend(1200)


def target(model: M) -> None:
    _ = model
""",
            [
                "Schema of 'M' is nested too deep to fingerprint",
                "keeps state pivot cannot read (type: _thread.lock).",
            ],
            id="schema",
        ),
        pytest.param(
            "defaults",
            """\
class M(pydantic.BaseModel):
    value: int = 1
    cb: Any = deep_a
    guard: Any = threading.Lock()


def target(model: M) -> None:
    _ = model
""",
            [
                "Source of 'deep_a' is nested too deep to fingerprint\n"
                + "Reached through: class 0 of its type hints -> the default of field 'cb'.",
                "keeps state pivot cannot read (type: _thread.lock).",
            ],
            id="field-defaults",
        ),
        pytest.param(
            "factory",
            """\
class M(pydantic.BaseModel):
    value: int = 1
    items: Any = pydantic.Field(default_factory=deep_a)
    guard: Any = threading.Lock()


def target(model: M) -> None:
    _ = model
""",
            [
                "Source of 'deep_a' is nested too deep to fingerprint",
                "keeps state pivot cannot read (type: _thread.lock).",
            ],
            id="default-factory",
        ),
    ],
)
def test_deep_type_parts_keep_their_siblings_refusals(
    same_stat_project: pathlib.Path, kind: str, body: str, expected: list[str]
) -> None:
    """A deep type hint, field annotation, schema, default or default factory refuses the stage,
    and the parts beside it are still walked; no cached call stores a manifest for it."""
    terms = " + ".join(["value"] * 1200)
    source = (
        "import threading\nimport pydantic\nfrom typing import Any\n\n"
        f"def deep_a(value=1):\n    return {terms}\n\n{_REFUSER}\n{body}"
    )
    module = helpers.project_module(same_stat_project, source, name=f"deep_parts_{kind}")
    func = _helper_func(module)
    for message in _helper_cold_and_cached_refusals(func):
        for part in expected:
            assert part in message, message
        deep_input_support.assert_no_generic_report(message)


_DEEP_EXTRA = """\
_extra: Any = 1
for _ in range(300):
    _extra = [_extra]
"""

_ALIAS_REFUSER = """\
BAD = [1, 2]


class Refuser(pydantic.BaseModel):
    x: int = 1

    def read(self):
        return BAD


RefAlias = Refuser | None
"""


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            "value: int = pydantic.Field(default=1, json_schema_extra={'extra': _extra})",
            id="json-schema-extra",
        ),
        pytest.param(
            "value: int = 1\n\n"
            + "    @classmethod\n"
            + "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
            + "        return descend(1200)",
            id="custom-model-json-schema",
        ),
        pytest.param(
            "value: int = 1\n\n"
            + "    @classmethod\n"
            + "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
            + "        return {'extra': _payload}",
            id="payload-json-dumps",
        ),
    ],
)
def test_too_deep_schema_keeps_the_refusals_of_its_field_classes(
    same_stat_project: pathlib.Path, schema: str
) -> None:
    """A model whose schema is too deep, however it gets so, still walks the classes its field
    annotations name: a refusal reached only through one (a class a type alias names) is
    reported beside the schema's."""
    source = (
        "import pydantic\nfrom typing import Any\n\n"
        "def descend(depth: int) -> dict[str, Any]:\n"
        "    return descend(depth - 1) if depth else {'type': 'integer'}\n\n"
        "_payload: Any = 1\nfor _ in range(15000):\n    _payload = [_payload]\n\n"
        f"{_DEEP_EXTRA}\n{_ALIAS_REFUSER}\n\n"
        f"class M(pydantic.BaseModel):\n    {schema}\n    sub: RefAlias = None\n\n\n"
        "def target(model: M) -> None:\n    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_schema_alias")
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert "Schema of 'M' is nested too deep to fingerprint" in message, message
        assert "captures non-scalar variable 'BAD' (type: list)." in message, message
        deep_input_support.assert_no_generic_report(message)


def test_create_model_chain_too_deep_still_walks_its_inner_models(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a chain of nested models whose schemas are too deep, the models inside are still
    walked: a refusal in the innermost is reported beside the depths."""
    source = (
        "import threading\nimport pydantic\nfrom typing import Any\n\n"
        "Model: Any = pydantic.create_model('Inner', guard=(Any, threading.Lock()))\n"
        "for _idx in range(100):\n"
        "    Model = pydantic.create_model(f'Level{_idx}', value=(Model, ...))\n\n"
        "def target(model: Model) -> None:\n    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_model_chain")
    # create_model classes have no source file of their own, so is_user_code reads sys.modules.
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert "Schema of 'Level99' is nested too deep to fingerprint" in message, message
        assert "keeps state pivot cannot read (type: _thread.lock)." in message, message
        deep_input_support.assert_no_generic_report(message)


def test_nested_schema_depth_is_reported_alike_whichever_edge_reaches_it_first(
    same_stat_project: pathlib.Path,
) -> None:
    """A model too deep that another model too deep names in a field reports its own depth, also
    when the stage names it directly, before or after the outer one."""
    source = (
        "import pydantic\nfrom typing import Any\n\n"
        f"{_DEEP_EXTRA}\nBAD = [1, 2]\n\n\n"
        "class Inner(pydantic.BaseModel):\n"
        "    value: int = pydantic.Field(default=1, json_schema_extra={'extra': _extra})\n\n"
        "    def read(self):\n        return BAD\n\n\n"
        "class Outer(pydantic.BaseModel):\n    inner: Inner | None = None\n\n\n"
        "def outer_first(a: Outer, b: Inner) -> None:\n    _ = a, b\n\n\n"
        "def inner_first(a: Inner, b: Outer) -> None:\n    _ = a, b\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_schema_order")
    expected = {
        "Schema of 'Outer' is nested too deep to fingerprint",
        "Schema of 'Inner' is nested too deep to fingerprint",
        "captures non-scalar variable 'BAD' (type: list).",
    }
    for name in ("outer_first", "inner_first"):
        for message in _helper_cold_and_cached_refusals(_helper_func(module, name)):
            assert _helper_refusal_heads(message) == expected, message


@pytest.mark.parametrize(
    "outer",
    [
        pytest.param(
            "inner: Inner | None = None\n\n"
            + "    @classmethod\n"
            + "    def model_json_schema(cls, **kwargs: Any) -> dict[str, Any]:\n"
            + "        return {'outer': _payload}",
            id="model-json-schema",
        ),
        pytest.param(
            "inner: Inner | None = None\n\n"
            + "    @classmethod\n"
            + "    def __get_pydantic_json_schema__(cls, core_schema: Any, handler: Any) -> Any:\n"
            + "        return {'outer': _payload}",
            id="get-pydantic-json-schema",
        ),
        pytest.param(
            "model_config = pydantic.ConfigDict(json_schema_extra=_replace)\n"
            + "    inner: Inner | None = None",
            id="config-json-schema-extra",
        ),
    ],
)
def test_a_schema_written_apart_from_its_field_models_reports_their_depths(
    same_stat_project: pathlib.Path, outer: str
) -> None:
    """A model whose schema is too deep and a model its fields name, too deep for a reason of its
    own, each report their depth, whatever wrote the outer schema: a user `model_json_schema`,
    pydantic's `__get_pydantic_json_schema__` hook or a callable `json_schema_extra` can each
    leave the field model's schema out of it."""
    source = (
        "import pydantic\nfrom typing import Any\n\n"
        + f"{_DEEP_EXTRA}\n_payload: Any = 1\nfor _ in range(15000):\n    _payload = [_payload]\n\n\n"
        + "def _replace(schema: dict[str, Any]) -> None:\n"
        + "    schema.clear()\n    schema['outer'] = _payload\n\n\n"
        + "class Inner(pydantic.BaseModel):\n"
        + "    value: int = pydantic.Field(default=1, json_schema_extra={'extra': _extra})\n\n\n"
        + f"class Outer(pydantic.BaseModel):\n    {outer}\n\n\n"
        + "def target(model: Outer) -> None:\n    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_schema_apart")
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert "Schema of 'Outer' is nested too deep to fingerprint" in message, message
        assert "Schema of 'Inner' is nested too deep to fingerprint" in message, message
        deep_input_support.assert_no_generic_report(message)


def test_models_too_deep_that_name_each_other_report_each_depth(
    same_stat_project: pathlib.Path,
) -> None:
    """Two models too deep that each name the other in a field are both reported: no model outside
    them reports their depth."""
    source = (
        "import pydantic\nfrom typing import Any\n\n"
        f"{_DEEP_EXTRA}\n\n"
        "class A(pydantic.BaseModel):\n"
        "    value: int = pydantic.Field(default=1, json_schema_extra={'extra': _extra})\n"
        "    b: 'B | None' = None\n\n\n"
        "class B(pydantic.BaseModel):\n"
        "    value: int = pydantic.Field(default=1, json_schema_extra={'extra': _extra})\n"
        "    a: A | None = None\n\n\n"
        "A.model_rebuild()\n\n\n"
        "def target(model: A) -> None:\n    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_schema_cycle")
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert "Schema of 'A' is nested too deep to fingerprint" in message, message
        assert "Schema of 'B' is nested too deep to fingerprint" in message, message


_LATER_REFUSER = """\
BAD = [1, 2]


class Refuser:
    def read(self):
        return BAD


_hint: Any = int
for _ in range(1200):
    _hint = list[_hint]
"""


@pytest.mark.parametrize(
    ("body", "deep"),
    [
        pytest.param(
            "def target(x) -> None:\n    _ = x\n\n\n"
            + "target.__annotations__['x'] = tuple[_hint, Refuser]\n",
            "Type hint on 'target' is nested too deep to fingerprint",
            id="type-hint",
        ),
        pytest.param(
            "class Model(pydantic.BaseModel):\n    value: int\n\n\n"
            + "Model.model_fields['value'].annotation = tuple[_hint, Refuser]\n\n\n"
            + "def target(model: Model) -> None:\n    _ = model\n",
            "Field annotations on 'Model' are nested too deep to fingerprint",
            id="field-annotation",
        ),
        pytest.param(
            "class Holder:\n    value: "
            + " | ".join(["int"] * 1200)
            + " | Refuser\n\n\n"
            + "def target() -> None:\n    _ = Holder()\n",
            "Source of 'Holder' is nested too deep to fingerprint",
            id="class-annotation",
        ),
    ],
)
def test_a_type_too_deep_to_read_whole_still_walks_the_classes_beside_it(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str, deep: str
) -> None:
    """A type hint, field annotation or class statement's annotation nested too deep refuses the
    stage, and a class it names beside the deep part is still walked: a refusal only that class
    reaches is reported too."""
    source = f"import pydantic\nfrom typing import Any\n\n{_LATER_REFUSER}\n\n{body}"
    module = helpers.project_module(same_stat_project, source, name="deep_type_beside")
    # A class statement's annotations are read in its module's namespace (sys.modules).
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert deep in message, message
        assert _BAD_CAPTURE in message, message
        deep_input_support.assert_no_generic_report(message)


@pytest.mark.parametrize(
    ("body", "deep"),
    [
        pytest.param(
            "def target(x) -> None:\n    _ = x\n\n\n"
            + "target.__annotations__['x'] = tuple[_shared, Refuser]\n",
            "Type hint on 'target' is nested too deep to fingerprint",
            id="type-hint",
        ),
        pytest.param(
            "class Model(pydantic.BaseModel):\n    value: int\n\n\n"
            + "Model.model_fields['value'].annotation = tuple[_shared, Refuser]\n\n\n"
            + "def target(model: Model) -> None:\n    _ = model\n",
            "Field annotations on 'Model' are nested too deep to fingerprint",
            id="field-annotation",
        ),
    ],
)
def test_a_type_too_deep_that_reuses_a_part_is_read_once_per_part(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str, deep: str
) -> None:
    """A type too deep whose generic reuses one part at each level (`tuple[h, h]`, 1,200 levels:
    2**1,200 paths over 1,201 objects) is read once per object, so its refusal and the class beside
    it are reported rather than read for ever."""
    source = (
        f"import pydantic\nfrom typing import Any\n\n{_LATER_REFUSER}\n"
        + "_shared: Any = int\nfor _ in range(1200):\n    _shared = tuple[_shared, _shared]\n\n\n"
        + body
    )
    module = helpers.project_module(same_stat_project, source, name="deep_type_shared")
    get_args = typing.get_args
    calls = 0

    def counted(hint: Any) -> tuple[Any, ...]:
        nonlocal calls
        calls += 1
        # A read once per object makes a few thousand calls; one per path would never end.
        assert calls < 100_000, "A type's parts were read once per path"
        return get_args(hint)

    monkeypatch.setattr(typing, "get_args", counted)
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert deep in message, message
        assert _BAD_CAPTURE in message, message
        deep_input_support.assert_no_generic_report(message)


_DEEP_TERMS = " + ".join(["value"] * 1200)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "def inner():\n    return BAD\n\n"
            + f"def deep_helper(value=1):\n    inner()\n    return {_DEEP_TERMS}\n\n"
            + "def target() -> None:\n    deep_helper()\n",
            ["Source of 'deep_helper' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="helper-it-calls",
        ),
        pytest.param(
            f"class Deep:\n    def method(self, value=1):\n        return {_DEEP_TERMS}\n\n"
            + "    def other(self):\n        return BAD\n\n"
            + "def target() -> None:\n    _ = Deep().other()\n",
            ["Source of 'Deep' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="class-other-method",
        ),
        pytest.param(
            f"def deep_a(value=1):\n    return {_DEEP_TERMS}\n\n"
            + "Dyn = type('Dyn', (), {'cb': deep_a, 'guard': threading.Lock()})\n\n"
            + "def target() -> None:\n    _ = Dyn()\n",
            [
                "Source of 'deep_a' is nested too deep to fingerprint",
                "a value whose state pivot cannot read in 'guard' (type: _thread.lock).",
            ],
            id="sourceless-class-entry",
        ),
        pytest.param(
            f"def deep_a(value=1):\n    return {_DEEP_TERMS}\n\n"
            + "def make():\n    @dataclasses.dataclass(frozen=True)\n"
            + "    class LocalLoader(loaders.Loader[int]):\n        load = deep_a\n\n"
            + "        def save(self, data, path):\n            return BAD\n\n"
            + "    return LocalLoader\n\n"
            + "@dataclasses.dataclass\nclass Cfg:\n    f: Any = make()()\n\n"
            + "def target() -> None:\n    _ = Cfg()\n",
            ["Source of 'deep_a' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="loader-key-member",
        ),
        pytest.param(
            "class DeepClass:\n    value: "
            + " | ".join(["int"] * 1200)
            + "\n\n"
            + "def target() -> None:\n    _ = DeepClass()\n    _ = BAD\n",
            ["Source of 'DeepClass' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="class-annotation",
        ),
        pytest.param(
            "def helper():\n    return 1\n\n"
            + "NS = types.SimpleNamespace()\nNS.a = NS\nNS.f = helper\n\n"
            + "def deep_default(x=NS"
            + ".a" * 1200
            + ".f):\n    return BAD\n\n"
            + "def target() -> None:\n    deep_default()\n",
            ["Source of 'deep_default' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="default-expression",
        ),
        pytest.param(
            "def helper():\n    return BAD\n\n"
            + "NS = types.SimpleNamespace()\nNS.a = NS\nNS.f = helper\n\n"
            + "def with_default(x=NS"
            + ".a" * 1200
            + ".f):\n    return 1\n\n"
            + "def target() -> None:\n    with_default()\n",
            ["Source of 'with_default' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="default-object",
        ),
        pytest.param(
            "import functools\n\n"
            + f"def deep_reader(value=1):\n    _ = BAD\n    return {_DEEP_TERMS}\n\n"
            + "def use(func):\n    return func()\n\n"
            + "BOUND = functools.partial(use, deep_reader)\n\n"
            + "def target() -> None:\n    _ = BOUND()\n",
            ["Source of 'deep_reader' is nested too deep to fingerprint", _BAD_CAPTURE],
            id="value-function-reads",
        ),
        pytest.param(
            "_deep: Any = []\nfor _ in range(15000):\n    _deep = [_deep]\n\n"
            + "Dyn = type('Dyn', (), {'deep': _deep, 'guard': threading.Lock()})\n\n"
            + "def target() -> None:\n    _ = Dyn()\n",
            [
                "An entry of class 'Dyn' is nested too deep to fingerprint",
                "holds a value whose state pivot cannot read in 'guard' (type: _thread.lock).",
            ],
            id="class-entry",
        ),
    ],
)
def test_code_too_deep_to_hash_or_key_is_still_walked(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    expected: list[str],
) -> None:
    """A function or class too deep to hash or key is refused and still walked, so a refusal in
    what it reaches (a helper it calls, another member, an entry beside, its loader's methods)
    is reported beside it; the analyses of its own source refuse it by name too."""
    source = (
        "import dataclasses\nimport threading\nimport types\nfrom typing import Any\n"
        + f"from pivot import loaders\n\nBAD = [1, 2]\n\n{body}"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_code_walked")
    # A class statement's annotations are read in its module's namespace (sys.modules).
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        for part in expected:
            assert part in message, message
        deep_input_support.assert_no_generic_report(message)


def test_deep_functions_of_one_name_in_two_modules_keep_each_reach(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two functions of one name in two modules, each too deep to hash, one calling the other,
    are two refusals with one message: each keeps its own reach, so neither hides the other."""
    deep = f"def deep(value=1):\n    return {_DEEP_TERMS}\n"
    child = helpers.project_module(same_stat_project, deep, name="deep_child")
    monkeypatch.setitem(sys.modules, child.__name__, child)
    parent_source = f"import deep_child\n\n\ndef deep(value=1):\n    deep_child.deep()\n    return {_DEEP_TERMS}\n"
    parent = helpers.project_module(same_stat_project, parent_source, name="deep_parent")
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    source = "import deep_parent\n\n\ndef target() -> None:\n    deep_parent.deep()\n"
    module = helpers.project_module(same_stat_project, source, name="deep_one_name")
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert _helper_deep_reaches(message, "deep") == [
            "Reached through: global 'deep_parent' -> module attribute 'deep'.",
            "Reached through: global 'deep_parent' -> module attribute 'deep' -> "
            + "global 'deep_child' -> module attribute 'deep'.",
        ], message
        deep_input_support.assert_no_generic_report(message)


_DEEP_LIST = """\
def _deep_list(depth: int) -> list[Any]:
    value: list[Any] = []
    current = value
    for _ in range(depth):
        current.append([])
        current = current[0]
    return value
"""


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "def _make() -> Any:\n    cell = _deep_list(15000)\n\n"
            + "    def helper() -> int:\n        return len(cell)\n\n    return helper\n\n\n"
            + "helper = _make()\n\n\ndef target() -> None:\n    helper()\n",
            "A closure cell or default of '_make.<locals>.helper' is nested too deep to fingerprint",
            id="read-function-cell",
        ),
        pytest.param(
            "DEEP = _deep_list(15000)\n\n\ndef target(x: Any = DEEP) -> None:\n    _ = x\n",
            "captures non-scalar variable 'DEEP' as the default of parameter 'x' (type: list).",
            id="stage-default",
        ),
    ],
)
def test_a_function_identity_too_deep_to_write_refuses_by_name(
    same_stat_project: pathlib.Path, body: str, expected: str
) -> None:
    """A function whose closure cell or default is too deep to write in its identity is refused by
    name where a cached fingerprint names it: a read token, or the stage's cache key, which a
    cache lookup then treats as a miss, so the walk's own refusals are reported."""
    source = f"from typing import Any\n\n{_DEEP_LIST}\n\n{body}"
    module = helpers.project_module(same_stat_project, source, name="deep_identity")
    cold, *cached = _helper_cold_and_cached_refusals(_helper_func(module))
    deep_input_support.assert_no_generic_report(cold)
    for message in cached:
        assert expected in message, message
        deep_input_support.assert_no_generic_report(message)


_TOO_DEEP_TO_PARSE = "# parsed as nested deeper than the parser's limit"
_PARSE = ast.parse


def _helper_parse_refuses_marked_sources(
    monkeypatch: pytest.MonkeyPatch, *, allowed: int = 0
) -> None:
    """Make each parse of a source holding `_TOO_DEEP_TO_PARSE`, after the first `allowed` of
    them, fail as one nested past CPython's C limit fails. Where a real source hits that limit
    depends on how much C stack the caller holds (the same source imports, then fails to parse
    in the walk), so no fixed length reaches it in every run."""
    remaining = [allowed]

    def refusing(source: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(source, str) and _TOO_DEEP_TO_PARSE in source:
            if remaining[0] == 0:
                raise RecursionError("maximum recursion depth exceeded during ast construction")
            remaining[0] -= 1
        return _PARSE(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", refusing)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "def deep_helper():\n"
            + f"    {_TOO_DEEP_TO_PARSE}\n"
            + "    return 1\n\n"
            + "def target() -> None:\n    deep_helper()\n    _ = BAD\n",
            "Source of 'deep_helper' is nested too deep to fingerprint",
            id="helper",
        ),
        pytest.param(
            "class Holder:\n    op = 1\n\n"
            + "def target(pair=(1, 2)) -> None:\n"
            + f"    {_TOO_DEEP_TO_PARSE}\n"
            + "    _ = Holder.op\n    _ = BAD\n",
            "Source of 'target' is nested too deep to fingerprint",
            id="stage",
        ),
    ],
)
def test_source_too_deep_to_parse_is_refused_beside_other_refusals(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str, expected: str
) -> None:
    """A stage's or helper's source too deep for the parser is refused by name at each place the
    walk parses it (its hash, its dynamic-access check, its default expressions, the attributes
    it reads), and the stage's other refusals are still reported."""
    module = helpers.project_module(
        same_stat_project, f"BAD = [1, 2]\n\n{body}", name="deep_parse_source"
    )
    _helper_parse_refuses_marked_sources(monkeypatch)
    for message in _helper_cold_and_cached_refusals(_helper_func(module)):
        assert expected in message, message
        assert "captures non-scalar variable 'BAD' (type: list)." in message, message
        deep_input_support.assert_no_generic_report(message)


def test_class_source_too_deep_to_parse_after_its_hash_is_refused_beside_other_refusals(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A class whose hash parsed its source, but whose node's later parses of it fail (its dynamic
    access check, its statement's annotations, its methods' reads), as at a deeper stack, is
    refused by name, and the stage's other refusals are still reported."""
    source = (
        "BAD = [1, 2]\n\n"
        "class Holder:\n"
        f"    {_TOO_DEEP_TO_PARSE}\n"
        "    TABLE = 1\n\n"
        "    def read(self):\n"
        f"        {_TOO_DEEP_TO_PARSE}\n"
        "        return self.TABLE\n\n"
        "def target() -> None:\n    _ = Holder().read()\n    _ = BAD\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_parse_class")
    func = _helper_func(module)
    for call in range(3):
        _helper_parse_refuses_marked_sources(monkeypatch, allowed=1)
        if call == 0:
            with pytest.raises(exceptions.StageDefinitionError) as caught:
                fingerprint.get_stage_fingerprint(func)
            message = str(caught.value)
        else:
            with (
                pytest.raises(exceptions.StageDefinitionError) as caught,
                fingerprint.stage_fingerprint_scope("measure/target", None),
            ):
                fingerprint.get_stage_fingerprint_cached("measure/target", func)
            message = str(caught.value)
        assert "Source of 'Holder' is nested too deep to fingerprint" in message, message
        assert "captures non-scalar variable 'BAD' (type: list)." in message, message
        deep_input_support.assert_no_generic_report(message)


def test_loader_member_too_deep_to_parse_walks_every_member(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loader method too deep to parse hides which members it reads: it is refused, and every
    member is walked, so a refusal in a member another method reads is reported."""
    source = (
        "import dataclasses\nfrom pivot import loaders\n\nBAD = [1, 2]\n\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class MarkedLoader(loaders.Loader[int]):\n"
        f"    def load(self, path):\n        {_TOO_DEEP_TO_PARSE}\n        return 1\n\n"
        "    def save(self, data, path):\n        return self.helper()\n\n"
        "    def helper(self):\n        return BAD\n"
    )
    module = helpers.project_module(same_stat_project, source, name="deep_parse_loader")
    _helper_parse_refuses_marked_sources(monkeypatch)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_loader_fingerprint(vars(module)["MarkedLoader"]())
    message = str(caught.value)
    assert "Source of 'MarkedLoader.load' is nested too deep to fingerprint" in message, message
    assert "captures non-scalar variable 'BAD' (type: list)." in message, message
    deep_input_support.assert_no_generic_report(message)


def _helper_at_depth[T](frames: int, call: Callable[[], T]) -> T:
    """`call()`, made `frames` Python frames deeper than the caller."""
    return call() if frames == 0 else _helper_at_depth(frames - 1, call)


def _helper_deepest(accepts: Callable[[int], bool]) -> int:
    """The largest depth in [10, 3000] that `accepts`, which holds below some depth only."""
    low, high = 10, 3000
    assert accepts(low) and not accepts(high)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if accepts(middle) else (low, middle)
    return low


def _helper_depth_reader(kind: str, depth: int) -> Callable[[], bool]:
    """A read of a type hint (`kind` "hints") or a pydantic schema nested `depth` deep, which says
    whether it fingerprints."""
    if kind == "hints":
        hint: Any = int
        for _ in range(depth):
            hint = list[hint]

        def target(value: Any) -> None:
            _ = value

        target.__annotations__["value"] = hint

        def read_hints() -> bool:
            try:
                return not fingerprint._hint_parts(target).too_deep
            except fingerprint._DeepInputRefusal:
                return False

        return read_hints

    def descend(level: int) -> dict[str, Any]:
        return descend(level - 1) if level else {"type": "integer"}

    class Schema(pydantic.BaseModel):
        value: int = 1

        @classmethod
        @override
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return descend(depth)

    return lambda: fingerprint._schema_parts(cast("Any", Schema)).hash is not None


@pytest.mark.parametrize("kind", ["hints", "schema"])
def test_pass_memo_keeps_no_result_too_deep_for_the_stack_it_was_read_at(kind: str) -> None:
    """Within one fingerprint pass, a type hint or schema refused at a deep stack is read again at
    a shallower one, where the depth the base accepts still fingerprints."""
    depth = _helper_deepest(lambda candidate: _helper_depth_reader(kind, candidate)())
    accepted = _helper_depth_reader(kind, depth)
    assert accepted(), f"Depth {depth} must fingerprint at the test's own stack"
    with fingerprint.fingerprint_pass():
        assert not _helper_at_depth(50, accepted), "A deeper stack must refuse the same depth"
        assert accepted(), "The shallow read must not reuse the deep read's refusal"


def test_loader_config_text_refuses_a_deep_field_by_name(same_stat_project: pathlib.Path) -> None:
    """Outside the stage walk, a loader's config text (compose compares loaders by it) refuses a
    deep field rather than naming it by a placeholder."""
    terms = " + ".join(["value"] * 1200)
    source = (
        "import dataclasses\nfrom typing import Any\nfrom pivot import loaders\n\n"
        f"def deep_a(value=1):\n    return {terms}\n\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class ConfigLoader(loaders.Loader[int]):\n"
        "    first: Any\n\n"
        "    def load(self, path):\n        return 1\n\n"
        "    def save(self, data, path):\n        return None\n\n"
        "LOADER = ConfigLoader(first=deep_a)\n"
    )
    module = helpers.project_module(same_stat_project, source, name="loader_text_deep")
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.loader_config_text(vars(module)["LOADER"])
    assert str(caught.value) == "Source of 'deep_a' is nested too deep to fingerprint"


_DEEP_CONFIG = f"""\
import dataclasses
import functools
import threading
from typing import Any

from pivot import loaders

{_DEEP_LIST}

def _deep_tuple(depth: int) -> tuple[Any, ...]:
    value: tuple[Any, ...] = ()
    for _ in range(depth):
        value = (value,)
    return value


def use(first: Any, second: Any) -> Any:
    return first


Dyn = type("Dyn", (), {{"x": _deep_list(15000)}})


@dataclasses.dataclass(frozen=True)
class CfgLoader(loaders.Loader[int]):
    table: Any
    guard: Any

    def load(self, path: Any) -> int:
        return 1

    def save(self, data: Any, path: Any) -> None:
        return None


"""

_DEEP_TABLE = "Config field 'table' of loader 'CfgLoader' is nested too deep to fingerprint"


@pytest.mark.parametrize(
    ("table", "refusal", "reaches"),
    [
        pytest.param("_deep_list(15000)", _DEEP_TABLE, ["config field 'table'"], id="list"),
        pytest.param(
            "[{'a': _deep_list(15000), 'b': 1}]",
            _DEEP_TABLE,
            ["config field 'table' -> item 0"],
            id="dict-value",
        ),
        pytest.param(
            "[{_deep_tuple(15000), (1, 2)}]",
            _DEEP_TABLE,
            ["config field 'table' -> item 0"],
            id="set-member",
        ),
        pytest.param(
            "[{_deep_tuple(15000): 1, (1,): 2}]",
            _DEEP_TABLE,
            ["config field 'table' -> item 0"],
            id="dict-key",
        ),
        pytest.param(
            "[functools.partial(use, first=_deep_list(15000), second=2)]",
            _DEEP_TABLE,
            ["config field 'table' -> item 0"],
            id="partial-keyword",
        ),
        pytest.param(
            "Dyn",
            "An entry of class 'Dyn' is nested too deep to fingerprint",
            ["config field 'table'", "config field 'table' -> entry 'x' of its namespace"],
            id="class-entry",
        ),
    ],
)
def test_a_loader_config_value_too_deep_to_write_is_refused_by_field(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    refusal: str,
    reaches: list[str],
) -> None:
    """A loader config field whose value is too deep to write as text is refused by name, at the
    container where the text failed, and the other fields are still walked: a lock beside it is
    reported too. A loader's config text, which compose compares, refuses it by name."""
    source = _DEEP_CONFIG + f"LOADER = CfgLoader(table={table}, guard=threading.Lock())\n"
    module = helpers.project_module(same_stat_project, source, name="deep_loader_config")
    # A class with no source of its own is user code through its module (sys.modules).
    monkeypatch.setitem(sys.modules, module.__name__, module)
    loader = vars(module)["LOADER"]
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.get_loader_fingerprint(loader)
    message = str(caught.value)
    expected = "\n".join([refusal, *(f"Reached through: {reach}." for reach in reaches)])
    assert expected in message.split("\n\n"), message
    assert "bound value 'deep_loader_config.CfgLoader.guard' keeps state" in message, message
    deep_input_support.assert_no_generic_report(message)
    with pytest.raises(exceptions.StageDefinitionError) as caught:
        fingerprint.loader_config_text(loader)
    assert str(caught.value) == refusal


def test_partial_bound_callable_base_boundary_keeps_manifest(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh partial-bound callable at the base's deepest accepted source keeps its manifest."""
    # Highest passing offset at base 806b3ef, cold, on CPython 3.13.5 and 3.13.18: -26 under
    # `pytest`, `python -m pytest`, `pytest --cov` and CI's `pytest -n auto --cov` (942 terms at
    # stack 32). Zero margin, so a frame the head adds to the walk fails it.
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 26
    terms = " + ".join(["value"] * depth)
    source = (
        "import functools\n\n"
        f"def deep_a(value=1):\n    return {terms}\n\n"
        "def use(func):\n    return func()\n\n"
        "BOUND = functools.partial(use, deep_a)\n\n"
        "def target():\n    return BOUND()\n"
    )
    name = f"bound_callable_ok_{depth}"
    module = helpers.project_module(same_stat_project, source, name=name)
    monkeypatch.setitem(sys.modules, name, module)
    manifest = fingerprint.get_stage_fingerprint(_helper_func(module))
    assert "self:target" in manifest
    assert f"partial:{name}.BOUND.args" in manifest
    assert f"func:{name}.deep_a" in manifest
    assert f"func:{name}.use" in manifest


def test_function_source_deep_refusal_not_hidden_across_two_stages(
    same_stat_project: pathlib.Path,
) -> None:
    """Two stages sharing a deep-source helper in one pass both receive the refusal."""
    terms = " + ".join(["value"] * 1200)
    source = (
        f"def deep_helper(value: int = 1) -> int:\n    return {terms}\n\n"
        "def stage_a() -> None:\n    deep_helper()\n\n"
        "def stage_b() -> None:\n    deep_helper()\n"
    )
    module = helpers.project_module(same_stat_project, source)
    expected = _helper_refusal("helper", 1200)
    with fingerprint.fingerprint_pass():
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_a")),
            expected,
        )
        _helper_assert_refusal(
            functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module, "stage_b")),
            expected,
        )


def test_default_factory_deep_source_replays_as_cache_miss(
    same_stat_project: pathlib.Path,
) -> None:
    """Manifest-cache replay treats a deep default_factory source as a cache miss."""
    terms = " + ".join(["value"] * 1200)
    source = (
        "import pydantic\n\n"
        "def ok_factory() -> int:\n    return 1\n\n"
        f"def deep_factory(value: int = 1) -> int:\n    return {terms}\n\n"
        "class WithFactory(pydantic.BaseModel):\n"
        "    value: int = pydantic.Field(default_factory=ok_factory)\n\n"
        "def target(model: WithFactory) -> None:\n"
        "    _ = model\n"
    )
    module = helpers.project_module(same_stat_project, source)
    func = _helper_func(module)
    reads = _helper_recorded_reads(func)
    assert fingerprint._recorded_reads_hold(func, reads), "Baseline reads must hold before mutation"
    fingerprint.get_stage_fingerprint_cached("measure/target", func)
    fingerprint.flush_manifest_cache()

    model_cls = vars(module)["WithFactory"]
    model_cls.model_fields["value"].default_factory = vars(module)["deep_factory"]

    assert not fingerprint._recorded_reads_hold(func, reads), (
        "Deep default_factory source must be a replay miss"
    )
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
        _helper_refusal("default_factory", 1200),
    )


# ---------------------------------------------------------------------------------------------
# CLI registry surface (pivot --quiet status --json, pivot --quiet repro) for W02, W03, W04, W05
# ---------------------------------------------------------------------------------------------


def _helper_registry_refusal(kind: str, depth: int, message: str) -> str:
    """What a command gives for ``target`` registered as measure/target; for `_CHAIN`, the
    innermost model too deep is read from ``message``, that command's report of it."""
    refusal = (
        _helper_chain_refusal(message.rstrip("\n"), depth)
        if kind == "chain"
        else _helper_refusal(kind, depth)
    )
    return "Stage 'measure/target': fingerprinting failed: " + refusal


@pytest.mark.parametrize(
    ("kind", "depth"),
    [
        pytest.param("hint", 1200, id="w02-hint"),
        pytest.param("schema", 1200, id="w03-schema"),
        pytest.param("chain", 100, id="w03-chain"),
        pytest.param("extra", 254, id="w03-extra"),
        pytest.param("fields", 1200, id="w04-fields"),
        pytest.param("function", 1200, id="w05-function"),
        pytest.param("class", 1200, id="w05-class"),
    ],
)
def test_status_json_deep_fingerprint_refusal_preserves_project(
    pipeline_dir: pathlib.Path, kind: str, depth: int
) -> None:
    """`pivot status --json` names the stage ``cannot_run`` with the registry-prefixed refusal as
    its reason and leaves the project untouched; `pivot repro --dry-run --json` names it so with
    the same reason, word for word, and `pivot repro` fails the stage alone, ``cannot_run``, with
    that reason."""
    lock = _helper_init_project(pipeline_dir)
    source = _helper_source(kind, depth)
    # Register before rebinding target annotations so discovery does not run the deep hint walk.
    registration = source.find("target.__annotations__")
    if registration < 0:
        registration = len(source)
    (pipeline_dir / "pipeline.py").write_text(
        source[:registration] + _REGISTER + source[registration:]
    )
    before = _helper_snapshot(pipeline_dir)
    git_before = _helper_git_status(pipeline_dir)
    lock_before = lock.read_bytes()

    runner = click.testing.CliRunner()
    result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])

    assert result.exit_code == 0, result.output
    rows = {row["name"]: row for row in json.loads(result.stdout)["stages"]}
    row = rows["measure/target"]
    expected = _helper_registry_refusal(kind, depth, row["reason"])
    assert (row["outcome"], row["reason"]) == ("cannot_run", expected), row
    deep_input_support.assert_no_generic_report(result.stderr)
    assert _helper_snapshot(pipeline_dir) == before, "Read-only status mutated project files"
    assert _helper_git_status(pipeline_dir) == git_before, "Read-only status changed git status"
    assert lock.read_bytes() == lock_before, "Read-only status mutated untouched lock file"
    predicted = runner.invoke(cli.cli, ["--quiet", "repro", "--dry-run", "--json"])
    assert predicted.exit_code == 0, predicted.output
    shown = json.loads(predicted.stdout)["stages"]["measure/target"]
    assert (shown["outcome"], shown["reason"]) == ("cannot_run", expected), shown
    ran = runner.invoke(cli.cli, ["--quiet", "repro", "--json"])
    assert ran.exit_code == 1, ran.output
    failed = helpers.completed_stages(ran.stdout)["measure/target"]
    assert (failed["status"], failed["outcome"], failed["reason"]) == (
        "failed",
        "cannot_run",
        expected,
    ), failed
    deep_input_support.assert_no_generic_report(ran.stderr)


# ---------------------------------------------------------------------------------------------
# Row 9 (Kept outcomes, Class 2) for W02, W03, W04, W05
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    ["hint", "schema", "serialized_schema", "fields", "function", "class", "chain", "extra"],
)
def test_stack_allowed_fingerprint_keeps_manifest(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Inputs within Python's stack and pydantic's 254 cap fingerprint and cache cleanly."""
    # The payload reaches C JSON's limit. Highest passing offset at base 806b3ef, the same on
    # CPython 3.13.5 and 3.13.18: +8 under `pytest` and `pytest --cov`, +7 under `python -m pytest`,
    # +6 under CI's `pytest -n auto --cov`. Offset -4 keeps a margin of 10 below the shallowest.
    depth = {
        "chain": 30,
        "extra": 253,
        "serialized_schema": (
            10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 4
        ),
    }.get(kind, sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40)
    module = helpers.project_module(same_stat_project, _helper_source(kind, depth))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    func = _helper_func(module)
    manifest = fingerprint.get_stage_fingerprint(func)
    assert "self:target" in manifest, f"Missing self hash in manifest: {manifest!r}"
    if kind in ("schema", "serialized_schema", "fields", "chain", "extra"):
        assert any(k.startswith("schema:") for k in manifest), (
            f"Expected schema entry for {kind}: {manifest!r}"
        )
    if kind == "class":
        assert any(k.startswith("class:") for k in manifest), (
            f"Expected class entry for {kind}: {manifest!r}"
        )
    cached_miss = fingerprint.get_stage_fingerprint_cached("measure/target", func)
    assert cached_miss == manifest, "Cached miss manifest must match direct manifest"
    fingerprint.flush_manifest_cache()
    cached_hit = fingerprint.get_stage_fingerprint_cached("measure/target", func)
    assert cached_hit == manifest, "Cached hit manifest must match direct manifest"
    deep_input_support.assert_no_generic_report(json.dumps(manifest, sort_keys=True))


# ---------------------------------------------------------------------------------------------
# W35a & W35b: Stored sm: JSON readers (_read_manifest_cache & _manifest_references_paths)
# ---------------------------------------------------------------------------------------------


def test_read_manifest_cache_deep_json_falls_back_to_cache_miss(
    same_stat_project: pathlib.Path,
) -> None:
    """A 15,000-deep stored sm: row falls back to a cache miss and refreshes the cache."""
    module = helpers.project_module(same_stat_project, _BASE)
    func = _helper_func(module)
    expected = fingerprint.get_stage_fingerprint(func)
    key = fingerprint._make_manifest_cache_key("measure/target", func)
    raw = b'{"x":' + b"[" * 15000 + b"0" + b"]" * 15000 + b"}"
    with state.StateDB(same_stat_project / ".pivot") as db:
        db.put_raw(key, raw)
    before = _helper_snapshot(same_stat_project)

    actual = fingerprint.get_stage_fingerprint_cached("measure/target", func)
    assert actual == expected, "Deep sm: cache row must fall back to full walk"
    fingerprint.flush_manifest_cache()

    with state.StateDB(same_stat_project / ".pivot", readonly=True) as db:
        refreshed = db.get_raw(key)
    assert refreshed is not None, "Manifest cache entry should be refreshed after miss"
    assert json.loads(refreshed)["m"] == expected, "Refreshed sm: entry must match manifest"
    assert _helper_snapshot(same_stat_project) == before, "Cache fallback mutated project files"


def test_status_json_deep_manifest_cache_entry_falls_back_cleanly(
    pipeline_dir: pathlib.Path,
) -> None:
    """`pivot status --json` recomputes cleanly when state.lmdb holds a 15,000-deep sm: row."""
    lock = _helper_init_project(pipeline_dir)
    (pipeline_dir / "pipeline.py").write_text(_BASE + "\n" + _REGISTER)
    runner = click.testing.CliRunner()
    seed = runner.invoke(cli.cli, ["--quiet", "status", "--json"])
    assert seed.exit_code == 0, f"Seed status failed: {seed.stderr!r}"

    with state.StateDB(pipeline_dir / ".pivot") as db:
        sm_keys = [key for key, _ in db.iter_prefix(b"sm:")]
        assert len(sm_keys) == 1, f"Expected one seeded sm: key, got {sm_keys!r}"
        deep_raw = b'{"x":' + b"[" * 15000 + b"0" + b"]" * 15000 + b"}"
        db.put_raw(sm_keys[0], deep_raw)

    before = _helper_snapshot(pipeline_dir)
    git_before = _helper_git_status(pipeline_dir)
    lock_before = lock.read_bytes()

    result = runner.invoke(cli.cli, ["--quiet", "status", "--json"])

    assert result.exit_code == 0, (
        f"Expected clean fallback, got {result.exit_code}: {result.stderr!r}"
    )
    assert result.stderr == "", f"Unexpected stderr on sm: fallback: {result.stderr!r}"
    payload = json.loads(result.stdout)
    assert any(stage["name"] == "measure/target" for stage in payload["stages"]), payload
    assert _helper_snapshot(pipeline_dir) == before, "Read-only status mutated project files"
    assert _helper_git_status(pipeline_dir) == git_before, "Read-only status changed git status"
    assert lock.read_bytes() == lock_before, "Read-only status mutated untouched lock file"


def test_read_manifest_cache_row9_accepted_depth_keeps_outcome(
    same_stat_project: pathlib.Path,
) -> None:
    """A valid sm: row whose ignored field nests to the Row 9 depth still parses as a hit."""
    depth = _helper_c_json_row9_depth()
    module = helpers.project_module(same_stat_project, _BASE)
    func = _helper_func(module)
    expected = fingerprint.get_stage_fingerprint_cached("measure/target", func)
    fingerprint.flush_manifest_cache()
    key = fingerprint._make_manifest_cache_key("measure/target", func)
    with state.StateDB(same_stat_project / ".pivot") as db:
        stored = db.get_raw(key)
        assert stored is not None, "Seed walk must store an sm: row"
        # Splice bytes: the reader ignores "x", and encoding it would need the deep walk itself.
        deep = b',"x":' + b"[" * depth + b"0" + b"]" * depth + b"}"
        db.put_raw(key, stored.removesuffix(b"}") + deep)

    hit = fingerprint._try_manifest_cache_hit("measure/target", func)
    assert hit == expected, f"Row 9 sm: depth {depth} must parse and hit, got {hit!r}"


def test_invalidate_manifests_deep_sm_entry_still_invalidates_valid_entries(
    same_stat_project: pathlib.Path,
) -> None:
    """A 15,000-deep sm: row is skipped so valid sibling sm: rows are still invalidated."""
    helper = same_stat_project / "helpers.py"
    helper.write_text("VALUE = 1\n")
    bad = b"[" * 15000 + b"0" + b"]" * 15000
    good = json.dumps({"s": {"helpers.py": "digest"}}).encode()
    with state.StateDB(same_stat_project / ".pivot") as db:
        db.put_raw_many([(b"sm:0_bad", bad), (b"sm:z_good", good)])
    before = _helper_snapshot(same_stat_project)

    fingerprint.invalidate_manifests_for_paths([helper])

    with state.StateDB(same_stat_project / ".pivot", readonly=True) as db:
        assert db.get_raw(b"sm:z_good") is None, "Valid sibling sm: entry must be deleted"
        assert db.get_raw(b"sm:0_bad") == bad, "Unreadable deep sm: entry should remain untouched"
    assert _helper_snapshot(same_stat_project) == before, "Invalidation mutated project files"


def test_invalidate_manifests_row9_accepted_depth_keeps_outcome(
    same_stat_project: pathlib.Path,
) -> None:
    """A matching sm: row whose field nests to the Row 9 depth still parses and is deleted."""
    depth = _helper_c_json_row9_depth()
    helper = same_stat_project / "helpers.py"
    helper.write_text("VALUE = 1\n")
    deep = b'{"s":{"helpers.py":"digest"},"x":' + b"[" * depth + b"0" + b"]" * depth + b"}"
    good = json.dumps({"s": {"helpers.py": "digest"}}).encode()
    with state.StateDB(same_stat_project / ".pivot") as db:
        db.put_raw_many([(b"sm:0_deep", deep), (b"sm:z_good", good)])

    fingerprint.invalidate_manifests_for_paths([helper])

    with state.StateDB(same_stat_project / ".pivot", readonly=True) as db:
        assert db.get_raw(b"sm:0_deep") is None, f"Row 9 depth {depth} must invalidate sm:0_deep"
        assert db.get_raw(b"sm:z_good") is None, "Valid sibling sm:z_good must be deleted"
