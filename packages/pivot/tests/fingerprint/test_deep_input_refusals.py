from __future__ import annotations

import functools
import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any, cast

import click.testing
import pytest
from tests import deep_input_support, helpers, recursion_gc_support

from pivot import cli, exceptions, fingerprint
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
        "chain": (
            f"Schema of 'Level{depth - 1}' is nested too deep to fingerprint\n"
            "Reached through: class 0 of its type hints."
        ),
        "function": "Source of 'target' is nested too deep to fingerprint",
        "class": (
            "Source of 'DeepClass' is nested too deep to fingerprint\n"
            "Reached through: global 'DeepClass'."
        ),
        "dynamic_class": (
            "Source of 'deep_method' is nested too deep to fingerprint\n"
            "Reached through: global 'Dynamic'."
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
    """A create_model chain deeper than model_json_schema can walk is refused by name."""
    # Under uv.lock's pydantic 2.14.1, create_model chains fail around 65 models (40 in 2.14.4).
    depth = 100
    module = helpers.project_module(
        same_stat_project, _helper_source("chain", depth), name="chain_stages"
    )
    # create_model classes have no source file of their own, so is_user_code reads sys.modules.
    monkeypatch.setitem(sys.modules, module.__name__, module)
    _helper_assert_refusal(
        functools.partial(fingerprint.get_stage_fingerprint, _helper_func(module)),
        _helper_refusal("chain", depth),
    )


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
    for call in (
        functools.partial(fingerprint.get_stage_fingerprint, func),
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
    ):
        with pytest.raises(exceptions.StageDefinitionError) as caught:
            call()
        message = str(caught.value)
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
    for call in (
        functools.partial(fingerprint.get_stage_fingerprint, func),
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
        functools.partial(fingerprint.get_stage_fingerprint_cached, "measure/target", func),
    ):
        with pytest.raises(exceptions.StageDefinitionError) as caught:
            call()
        message = str(caught.value)
        for part in expected:
            assert part in message, message
        deep_input_support.assert_no_generic_report(message)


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
# CLI registry surface (pivot --quiet status --json) for W02, W03, W04, W05
# ---------------------------------------------------------------------------------------------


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
    """`pivot status --json` reports registry-prefixed refusal and leaves project untouched."""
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

    result = click.testing.CliRunner().invoke(cli.cli, ["--quiet", "status", "--json"])

    expected = "Stage 'measure/target': fingerprinting failed: " + _helper_refusal(kind, depth)
    deep_input_support.assert_cli_refusal(result, expected)
    deep_input_support.assert_no_generic_report(result.stderr)
    assert _helper_snapshot(pipeline_dir) == before, "Read-only status mutated project files"
    assert _helper_git_status(pipeline_dir) == git_before, "Read-only status changed git status"
    assert lock.read_bytes() == lock_before, "Read-only status mutated untouched lock file"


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
