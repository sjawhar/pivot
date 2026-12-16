# pyright: reportUnusedFunction=false
"""Tests for cross-process fingerprint determinism.

These tests verify that fingerprints are stable across separate Python process
invocations. This is critical because stages may be fingerprinted in different
processes (main process vs worker) and must produce identical results.
"""

import functools
import json
import os
import pathlib
import subprocess
import sys
import typing

import pydantic
import pytest

from pivot import fingerprint


def _schema_key(model: type[object]) -> str:
    return f"schema:{model.__module__}.{model.__qualname__}"


# --- Unit tests for builtin handling ---


def test_builtin_type_deterministic():
    """Builtin types like list, dict, set produce stable hashes."""
    hash1 = fingerprint.hash_function_ast(list)
    hash2 = fingerprint.hash_function_ast(list)
    assert hash1 == hash2, "Builtin type hash should be stable"


def test_builtin_types_have_different_hashes():
    """Different builtin types produce different hashes."""
    hashes = {
        "list": fingerprint.hash_function_ast(list),
        "dict": fingerprint.hash_function_ast(dict),
        "set": fingerprint.hash_function_ast(set),
        "tuple": fingerprint.hash_function_ast(tuple),
        "frozenset": fingerprint.hash_function_ast(frozenset),
        "str": fingerprint.hash_function_ast(str),
        "int": fingerprint.hash_function_ast(int),
        "float": fingerprint.hash_function_ast(float),
        "bool": fingerprint.hash_function_ast(bool),
        "bytes": fingerprint.hash_function_ast(bytes),
    }
    # All hashes should be unique
    assert len(set(hashes.values())) == len(hashes), (
        f"All builtin types should have unique hashes: {hashes}"
    )


def test_builtin_hash_format():
    """Builtin type hashes are valid 16-char hex strings."""
    hash_val = fingerprint.hash_function_ast(list)
    assert len(hash_val) == 16, f"Expected 16-char hash, got {len(hash_val)}"
    assert all(c in "0123456789abcdef" for c in hash_val)


# --- Module attribute fingerprinting tests ---


def test_stdlib_module_attributes_not_in_fingerprint():
    """Non-user-code module attributes (numpy, etc.) should not be fingerprinted; the module is
    named (`byname:numpy`), since a worker imports it by name.

    Uses subprocess to import numpy at module level (how real stages work).
    """
    pytest.importorskip("numpy")
    script = """\
import numpy as np
from pivot import fingerprint

def stage_using_numpy():
    arr = np.linspace(0, 1, 10)
    combined = np.c_[arr, arr]
    return combined

manifest = fingerprint.get_stage_fingerprint(stage_using_numpy)
numpy_keys = [k for k in manifest if not k.startswith(("self:", "byname:"))]
print(f"numpy_keys: {numpy_keys}")
if numpy_keys or manifest.get("byname:numpy") != "":
    print(f"ERROR: Unexpected library module attributes in fingerprint: {manifest}")
    exit(1)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Test failed:\n{result.stdout}\n{result.stderr}"


# --- Cross-process determinism tests ---


@pytest.mark.slow
def test_builtin_default_factory_deterministic_across_processes():
    """Fingerprints with default_factory=list are stable across processes."""
    script = """
import pydantic
from pivot import fingerprint

class Model(pydantic.BaseModel):
    items: list[str] = pydantic.Field(default_factory=list)

def stage(params: Model) -> None: pass

print(next(value for key, value in fingerprint.get_stage_fingerprint(stage).items() if key.startswith("schema:")))
"""
    results = list[str]()
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(result.stdout.strip())

    assert results[0] == results[1], f"Hashes differ across processes: {results}"


@pytest.mark.slow
def test_builtin_dict_factory_deterministic_across_processes():
    """Fingerprints with default_factory=dict are stable across processes."""
    script = """
import pydantic
from pivot import fingerprint

class Model(pydantic.BaseModel):
    data: dict[str, int] = pydantic.Field(default_factory=dict)

def stage(params: Model) -> None: pass

print(next(value for key, value in fingerprint.get_stage_fingerprint(stage).items() if key.startswith("schema:")))
"""
    results = list[str]()
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(result.stdout.strip())

    assert results[0] == results[1], f"Hashes differ across processes: {results}"


@pytest.mark.slow
def test_hash_function_ast_builtin_deterministic_across_processes():
    """hash_function_ast(list) is stable across processes."""
    script = """
from pivot import fingerprint
print(fingerprint.hash_function_ast(list))
"""
    results = list[str]()
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(result.stdout.strip())

    assert results[0] == results[1], f"Hashes differ across processes: {results}"


# Runs a script as `__main__` through Pivot's source loader, which records the bytes it compiles.
# Run directly, a script's source is read only once its file is 2 s older than the process
# (`loaded_source._verified_file`), so a process started just after the test wrote the file hashes
# its functions as unreadable and a later process does not.
_RECORDED_MAIN = """\
import importlib.util
import sys
from pivot import discovery

path = sys.argv[1]
loader = discovery._ProjectSourceLoader("__main__", path)
spec = importlib.util.spec_from_file_location("__main__", path, loader=loader)
module = importlib.util.module_from_spec(spec)
sys.modules["__main__"] = module
sys.argv = sys.argv[1:]
loader.exec_module(module)
"""


_SET_PARAMS_SCRIPT = """\
import json

from pivot import fingerprint, parameters
from pivot.stage_def import StageParams


class Inner(StageParams):
    keys: frozenset[str] = frozenset({"k1", "k2", "k3", "k4", "k5"})


class Params(StageParams):
    tags: frozenset[str] = frozenset({"alpha", "beta", "gamma", "delta", "eps"})
    pairs: set[tuple[str, frozenset[int]]] = {("x", frozenset({1, 2, 3})), ("y", frozenset({4, 5}))}
    inner: Inner = Inner()


def stage(params: Params = Params()) -> int:
    return len(params.tags)


print(json.dumps({
    "manifest": fingerprint.get_stage_fingerprint(stage),
    "params": parameters.get_effective_params(Params(), "s/stage"),
}, sort_keys=True))
"""


def test_set_valued_params_are_deterministic_across_hash_seeds(tmp_path: pathlib.Path) -> None:
    """Set and frozenset StageParams fields hash and record in one order, whatever the seed."""
    (tmp_path / ".pivot").mkdir()
    script = tmp_path / "set_params_stage.py"
    script.write_text(_SET_PARAMS_SCRIPT)
    results = [
        json.loads(
            subprocess.run(
                [sys.executable, "-c", _RECORDED_MAIN, str(script)],
                cwd=tmp_path,
                env={**os.environ, "PYTHONHASHSEED": str(seed)},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        for seed in range(4)
    ]

    assert all(result["params"] == results[0]["params"] for result in results), results
    assert all(result["manifest"] == results[0]["manifest"] for result in results), results
    assert results[0]["params"]["tags"] == ["alpha", "beta", "delta", "eps", "gamma"]


_FROZENSET_CAPTURE_SCRIPT = """\
import json

from pivot import fingerprint

NAMES = frozenset({"tasks", "runs", "models", "jobs", "evals", "agents", "scores", "logs"})


def stage() -> int:
    return len(NAMES)


print(json.dumps({"manifest": fingerprint.get_stage_fingerprint(stage), "repr": repr(NAMES)}))
"""


def test_frozenset_capture_is_deterministic_across_hash_seeds(tmp_path: pathlib.Path) -> None:
    """A captured frozenset of str fingerprints the same whatever order the hash seed gives it."""
    (tmp_path / ".pivot").mkdir()
    script = tmp_path / "frozenset_capture_stage.py"
    script.write_text(_FROZENSET_CAPTURE_SCRIPT)
    results = [
        json.loads(
            subprocess.run(
                [sys.executable, "-c", _RECORDED_MAIN, str(script)],
                cwd=tmp_path,
                env={**os.environ, "PYTHONHASHSEED": str(seed)},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        for seed in range(4)
    ]

    assert len({result["repr"] for result in results}) > 1, "the seeds must reorder the set"
    assert "const:__main__.NAMES" in results[0]["manifest"], results[0]
    assert all(result["manifest"] == results[0]["manifest"] for result in results), results


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(frozenset({"a"}), ("a",), id="frozenset-vs-tuple"),
        pytest.param([set[str]()], ["set([])"], id="empty-set-vs-tag-string"),
        pytest.param([["set", list[str]()]], [set[str]()], id="tag-shaped-list-vs-set"),
        pytest.param({1: "x"}, {"1": "x"}, id="int-key-vs-str-key"),
        pytest.param([b"a"], ["b'a'"], id="bytes-vs-repr-string"),
    ],
)
def test_distinct_partial_arguments_have_distinct_fingerprints(
    first: object, second: object
) -> None:
    """Canonical forms keep collection types apart from look-alike values."""

    def helper(value: object) -> object:
        return value

    first_partial = functools.partial(helper, first)
    second_partial = functools.partial(helper, second)

    def first_stage() -> object:
        return first_partial()

    def second_stage() -> object:
        return second_partial()

    first_args = next(
        value
        for key, value in fingerprint.get_stage_fingerprint(first_stage).items()
        if key.endswith(".args")
    )
    second_args = next(
        value
        for key, value in fingerprint.get_stage_fingerprint(second_stage).items()
        if key.endswith(".args")
    )
    assert first_args != second_args


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param({"alpha": 1, "beta": 2}, {"beta": 2, "alpha": 1}, id="scalar-values"),
        pytest.param(
            {"alpha": [1], "beta": (2, [3])},
            {"beta": (2, [3]), "alpha": [1]},
            id="container-values",
        ),
    ],
)
def test_a_dict_partial_argument_has_one_fingerprint_in_any_insertion_order(
    first: object, second: object
) -> None:
    """A dict is written as its entries sorted by their texts, not in insertion order (a dict
    built from a set follows the hash seed), so the same entries inserted in another order give
    the same fingerprint."""

    def helper(value: object) -> object:
        return value

    first_partial = functools.partial(helper, first)
    second_partial = functools.partial(helper, second)

    def first_stage() -> object:
        return first_partial()

    def second_stage() -> object:
        return second_partial()

    first_args = next(
        value
        for key, value in fingerprint.get_stage_fingerprint(first_stage).items()
        if key.endswith(".args")
    )
    second_args = next(
        value
        for key, value in fingerprint.get_stage_fingerprint(second_stage).items()
        if key.endswith(".args")
    )
    assert first_args == second_args


_FUNCTION_ARGUMENT_SCRIPT = """\
import functools

from pivot import fingerprint


def make_empty():
    return {}


def helper(factory):
    return factory()


bound = functools.partial(helper, make_empty)


def stage():
    return bound()


print(next(v for k, v in fingerprint.get_stage_fingerprint(stage).items() if k.endswith(".args")))
"""


def test_function_argument_hash_is_stable_across_processes(tmp_path: pathlib.Path) -> None:
    """A function value hashes by name and code, not by the address in its repr."""
    (tmp_path / ".pivot").mkdir()
    script = tmp_path / "function_argument_stage.py"
    script.write_text(_FUNCTION_ARGUMENT_SCRIPT)
    results = {
        subprocess.run(
            [sys.executable, "-c", _RECORDED_MAIN, str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for _ in range(3)
    }
    assert len(results) == 1, results


_LIBRARY_NAME_SCRIPT = """\
import functools
import json

import numpy as np

from pivot import fingerprint

agg = np.mean
log = np.log
join = ",".join
reduce_mean = functools.partial(np.median, axis=0)


def stage(x):
    return agg(x) + log(x) + len(join(["a"])) + reduce_mean(x)


manifest = fingerprint.get_stage_fingerprint(stage)
print(json.dumps({k: v for k, v in manifest.items() if k.startswith(("ext:", "partial:"))}))
"""


def test_library_callables_are_named_without_addresses(tmp_path: pathlib.Path) -> None:
    """`ext:` entries name a library callable by definition; every process gets the same text."""
    (tmp_path / ".pivot").mkdir()
    script = tmp_path / "library_stage.py"
    script.write_text(_LIBRARY_NAME_SCRIPT)
    outputs = {
        subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for seed in range(3)
    }

    assert len(outputs) == 1, outputs
    entries = json.loads(outputs.pop())
    assert entries["ext:__main__.agg"] == "numpy.mean", entries
    assert entries["ext:__main__.log"] == "numpy.log", entries
    assert entries["ext:__main__.join"] == "builtins.str.join[',']", entries
    assert entries["ext:__main__.reduce_mean.func"] == "numpy.median", entries
    assert not any("0x" in value for value in entries.values()), entries


_CYCLE_SCRIPT = """\
import json

from pivot import fingerprint


class Node:
    def __init__(self, factor):
        self.me = self
        self.factor = factor


loop = [1]
loop.append(loop)
for value in (Node(2), Node(3), loop):
    print(fingerprint._form(value).text)
"""


def test_self_referencing_values_canonicalise_to_a_stable_cycle_token(
    tmp_path: pathlib.Path,
) -> None:
    """An object or list that holds itself ends in `["cycle", N]`, N the objects up the path to
    it, the same in every process: one for a list that holds itself, and one for an instance
    whose attribute holds it (its attributes are its state, not an object on the path)."""
    (tmp_path / ".pivot").mkdir()
    script = tmp_path / "cycle_values.py"
    script.write_text(_CYCLE_SCRIPT)
    outputs = {
        subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in range(3)
    }

    assert len(outputs) == 1, outputs
    node_two, node_three, loop = (json.loads(line) for line in outputs.pop().splitlines())
    assert node_two != node_three, "the attribute beside the cycle is still hashed"
    assert node_two == ["inst", "__main__.Node", {"d": [["factor", 2], ["me", ["cycle", 1]]]}]
    assert loop == ["list", [1, ["cycle", 1]]], loop


class _Opts:
    depth: int
    tags: set[str]

    def __init__(self, depth: int) -> None:
        self.depth = depth
        self.tags = {"b", "a"}


class _Named:
    name: str

    def __init__(self, name: str) -> None:
        self.name = name

    @typing.override
    def __repr__(self) -> str:
        return f"_Named({self.name!r})"


def test_object_with_default_repr_is_canonicalised_by_class_and_attributes() -> None:
    """The default repr holds a memory address, so two equal objects would hash apart: an
    instance is formed by its class's key and its attributes."""
    assert fingerprint._form(_Opts(2)).text == fingerprint._form(_Opts(2)).text
    assert fingerprint._form(_Opts(2)).text != fingerprint._form(_Opts(3)).text
    assert "0x" not in fingerprint._form(_Opts(2)).text
    assert json.loads(fingerprint._form(_Opts(2)).text) == [
        "inst",
        f"{__name__}._Opts",
        {"d": [["depth", 2], ["tags", ["set", ["a", "b"]]]]},
    ]


def test_object_with_its_own_repr_is_formed_by_its_state() -> None:
    """A user class's own `__repr__` is user code, which the walk never runs: the instance is
    formed by its attributes, as one with the default repr is."""
    assert json.loads(fingerprint._form(_Named("x")).text) == [
        "inst",
        f"{__name__}._Named",
        {"d": [["name", "x"]]},
    ]


class _Item(pydantic.BaseModel):
    name: str = "none"


def test_model_class_partial_argument_is_hashed_as_a_class() -> None:
    """A pydantic model class is a leaf: only an instance has model_dump() to call."""

    def build(model: type[pydantic.BaseModel]) -> pydantic.BaseModel:
        return model()

    bound = functools.partial(build, _Item)

    def stage() -> pydantic.BaseModel:
        return bound()

    manifest = fingerprint.get_stage_fingerprint(stage)

    assert any(key.endswith(".args") for key in manifest)


class _OtherItem(pydantic.BaseModel):
    name: str = "other"


@pytest.mark.filterwarnings("ignore::pydantic.json_schema.PydanticJsonSchemaWarning")
def test_stage_params_field_defaulting_to_a_class_is_hashed() -> None:
    """Pydantic leaves a class default out of the schema; the defaults hash still has it."""

    class ItemParams(pydantic.BaseModel):
        model: type[pydantic.BaseModel] = _Item

    class OtherParams(pydantic.BaseModel):
        model: type[pydantic.BaseModel] = _OtherItem

    def item_stage(params: ItemParams) -> None:
        pass

    def other_stage(params: OtherParams) -> None:
        pass

    item_schema = fingerprint.get_stage_fingerprint(item_stage)[_schema_key(ItemParams)]
    other_schema = fingerprint.get_stage_fingerprint(other_stage)[_schema_key(OtherParams)]
    assert item_schema != other_schema


# --- In-process tests for Pydantic default_factory with builtins ---


def test_default_factory_list_produces_stable_hash():
    """default_factory=list produces a stable hash within the same process."""

    class Model(pydantic.BaseModel):
        items: list[str] = pydantic.Field(default_factory=list)

    def stage(params: Model) -> None:
        pass

    fp1 = fingerprint.get_stage_fingerprint(stage)
    fp2 = fingerprint.get_stage_fingerprint(stage)

    assert fp1[_schema_key(Model)] == fp2[_schema_key(Model)]


def test_default_factory_dict_produces_stable_hash():
    """default_factory=dict produces a stable hash within the same process."""

    class Model(pydantic.BaseModel):
        data: dict[str, int] = pydantic.Field(default_factory=dict)

    def stage(params: Model) -> None:
        pass

    fp1 = fingerprint.get_stage_fingerprint(stage)
    fp2 = fingerprint.get_stage_fingerprint(stage)

    assert fp1[_schema_key(Model)] == fp2[_schema_key(Model)]


def test_different_builtin_factories_have_different_hashes():
    """default_factory=list vs default_factory=dict produce different hashes."""

    class ModelWithList(pydantic.BaseModel):
        items: list[str] = pydantic.Field(default_factory=list)

    class ModelWithDict(pydantic.BaseModel):
        items: dict[str, str] = pydantic.Field(default_factory=dict)

    def stage_list(params: ModelWithList) -> None:
        pass

    def stage_dict(params: ModelWithDict) -> None:
        pass

    fp_list = fingerprint.get_stage_fingerprint(stage_list)
    fp_dict = fingerprint.get_stage_fingerprint(stage_dict)

    assert fp_list[_schema_key(ModelWithList)] != fp_dict[_schema_key(ModelWithDict)], (
        "Different builtin factories should produce different hashes"
    )
