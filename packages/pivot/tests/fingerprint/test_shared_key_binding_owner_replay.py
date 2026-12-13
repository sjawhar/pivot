from __future__ import annotations

import types
from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api, fingerprint

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import pydantic
    import pytest_mock

_MODULE_SOURCE = """import types

from pivot import Pipeline, stage


A = types.ModuleType("cfg")
A.X = 1
B = types.ModuleType("cfg")
B.X = 2
_THIRD = types.ModuleType("cfg")
_THIRD.X = 1
C = {initial_binding}


@stage
def result() -> str:
    return str(A.X) + ":" + str(B.X) + ":" + str(C.X)


with Pipeline("probe") as pipeline:
    result()
"""

_FUNCTION_SOURCE = """import types
from pivot import Pipeline, stage


def _helper(x=1):
    return x

_FIRST = _helper

def _helper(x=2):
    return x

_SECOND = _helper
_THIRD = types.FunctionType(_FIRST.__code__, globals(), "_helper", _FIRST.__defaults__)
A = _FIRST
B = _SECOND
C = {initial}

@stage
def result() -> str:
    return str(A()) + ":" + str(B()) + ":" + str(C())

with Pipeline("probe") as pipeline:
    result()
"""

_MODEL_CONFIG_SOURCE = """import pydantic

from pivot import Pipeline, stage


class C(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(title="1")

    def show(self) -> str:
        return str(self.model_config.get("title"))


_FIRST = C


class C(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(title="2")

    def show(self) -> str:
        return str(self.model_config.get("title"))


_SECOND = C


class C(_FIRST):
    def show(self) -> str:
        return str(self.model_config.get("title"))


{initial_config}


@stage
def result() -> str:
    return _FIRST().show() + ":" + _SECOND().show() + ":" + C().show()


with Pipeline("probe") as pipeline:
    result()
"""

_HELD_LOADER_SOURCE = b"""import functools
import pathlib

from pivot import Pipeline, loaders, stage


class Base(loaders.Reader[str]):
    X = 1

    def load(self, path: pathlib.Path) -> str:
        try:
            second = str(super().X)
        except AttributeError:
            second = "missing"
        return str(self.X) + ":" + second


_FIRST_BASE = Base


class Base(loaders.Reader[str]):
    X = 1


class Reads(_FIRST_BASE, Base):
    pass


def _helper_read(reader: loaders.Reader[str]) -> str:
    return reader.load(pathlib.Path("unused"))


_BOUND = functools.partial(_helper_read, Reads())


@stage
def result() -> str:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""


def _helper_add_own_model_config(
    cls: type[pydantic.BaseModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cls, "model_config", cls.model_config)


def _helper_remove_own_model_config(
    cls: type[pydantic.BaseModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(cls, "model_config")


@pytest.mark.parametrize(
    ("initial_binding", "replacement_binding"),
    [
        pytest.param("_THIRD", "A", id="merge-three-holders-into-two"),
        pytest.param("A", "_THIRD", id="split-two-holders-into-three"),
    ],
)
def test_equal_module_values_keep_replay_equal_to_a_fresh_walk_when_namespace_sharing_changes(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial_binding: str,
    replacement_binding: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _MODULE_SOURCE.format(initial_binding=initial_binding).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    assert module.A is not module.B
    assert module.A is not module._THIRD
    assert module.B is not module._THIRD
    assert module.C is getattr(module, initial_binding)
    assert info["func"]() == "1:2:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert "values:const:cfg.X" in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold
    assert "values:const:cfg.X" in cold, "The cold walk must record the distinct namespaces"

    monkeypatch.setattr(module, "C", getattr(module, replacement_binding))
    assert module.C is getattr(module, replacement_binding)
    assert route.path.read_bytes() == source, "Only live namespace sharing may change"
    assert info["func"]() == "1:2:1"

    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert replayed == fresh, "Equal module values do not preserve namespace-holder sharing"


@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param("_FIRST", "_THIRD", id="split-two-holders-into-three"),
        pytest.param("_THIRD", "_FIRST", id="merge-three-holders-into-two"),
    ],
)
def test_same_definition_function_value_holders_preserve_replay(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: str,
    replacement: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _FUNCTION_SOURCE.format(initial=initial).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:default:pipeline._helper.x"
    assert values_key in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold
    assert info["func"]() == "1:2:1"

    monkeypatch.setattr(module, "C", getattr(module, replacement))
    assert route.path.read_bytes() == source, "Only the live function-holder sharing may change"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert cold[values_key] != fresh[values_key], "The value-holder partition must change"
    assert {key: value for key, value in cold.items() if not key.startswith("values:")} == {
        key: value for key, value in fresh.items() if not key.startswith("values:")
    }, "This case changes no ordinary entry or code hash"
    assert replayed == fresh, "Equal function contents do not preserve default-holder sharing"


@pytest.mark.parametrize(
    ("initial_config", "change_config_owner", "starts_own"),
    [
        pytest.param("del C.model_config", _helper_add_own_model_config, False, id="add-own"),
        pytest.param("", _helper_remove_own_model_config, True, id="remove-own"),
    ],
)
def test_equal_model_config_owner_change_keeps_replay_equal_to_a_fresh_walk(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial_config: str,
    change_config_owner: Callable[[type[pydantic.BaseModel], pytest.MonkeyPatch], None],
    starts_own: bool,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _MODEL_CONFIG_SOURCE.format(initial_config=initial_config).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    config_before = dict(module.C.model_config)
    assert module.C.model_config == module._FIRST.model_config
    assert ("model_config" in vars(module.C)) is starts_own
    assert info["func"]() == "1:2:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert "default:pipeline.C.model_config" in cold, "Receiver reads must reach model config"
    assert "values:default:pipeline.C.model_config" in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold

    change_config_owner(module.C, monkeypatch)
    assert ("model_config" in vars(module.C)) is (not starts_own)
    assert module.C.model_config == config_before
    assert module._FIRST.model_config == config_before
    assert route.path.read_bytes() == source, "Only the live defining config class may change"
    assert info["func"]() == "1:2:1"

    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert "default:pipeline.C.model_config" in fresh
    assert info["func"]() == "1:2:1"
    assert replayed == fresh, "Equal model-config forms do not preserve the defining class"


def test_deleting_an_equal_held_loader_base_value_invalidates_a_row_without_values(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_HELD_LOADER_SOURCE)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    assert module._FIRST_BASE is not module.Base
    assert vars(module._FIRST_BASE)["X"] == vars(module.Base)["X"] == 1
    assert info["func"]() == "1:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert cold["const:pipeline.Base.X"] == "1"
    assert not any(key.startswith("values:") for key in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The equal-value control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.delattr(module.Base, "X")
    assert route.path.read_bytes() == _HELD_LOADER_SOURCE
    assert info["func"]() == "1:missing"
    lookup.reset_mock()
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    lookup.assert_called()
    assert lookup.spy_return is None, "The deleted second MRO owner's value must invalidate the row"
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:missing"
    assert replayed == fresh, "A row without values must detect a newly absent MRO owner"
    assert replayed["const:pipeline.Base.X"] == "1"
    assert "values:const:pipeline.Base.X" in replayed


_GLOBAL_CONFIG_SOURCE = b"""X = 1

def first():
    return X

def third():
    return X
"""

_GLOBAL_NAMESPACES_SOURCE = b"""from pivot import Pipeline, stage

A = None
B = None
C = None

@stage
def result() -> str:
    return str(A()) + ":" + str(B()) + ":" + str(C())

with Pipeline("probe") as pipeline:
    result()
"""

_LOADER_MRO_HOLDERS_SOURCE = """import functools
import pathlib
from pivot import Pipeline, loaders, stage


def _make(value):
    class Base(loaders.Reader[str]):
        X = value

        def load(self, path: pathlib.Path) -> str:
            return str(self.X)

    return Base

_FIRST = _make(1)
_SECOND = _make(2)
_THIRD = _make(1)

class ReadsA(_FIRST):
    pass

class ReadsB(_SECOND):
    pass

class ReadsC({initial}):
    pass


def _read(a, b, c):
    path = pathlib.Path("unused")
    return a.load(path) + ":" + b.load(path) + ":" + c.load(path)

_BOUND = functools.partial(_read, ReadsA(), ReadsB(), ReadsC())

@stage
def result() -> str:
    return _BOUND()

with Pipeline("probe") as pipeline:
    result()
"""

_ROOT_FUNCTION_SOURCE = """import types
from pivot import Pipeline, stage


def result(x: int = 1) -> str:
    return str(x) + ":" + str(B.__defaults__[0]) + ":" + str(C.__defaults__[0])

B = types.FunctionType(result.__code__, globals(), "result", (2,))
THIRD = types.FunctionType(result.__code__, globals(), "result", (1,))
B.__annotations__ = result.__annotations__.copy()
THIRD.__annotations__ = result.__annotations__.copy()
C = {initial}
result = stage(result)

with Pipeline("probe") as pipeline:
    result()
"""


@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param(0, 2, id="split-two-holders-into-three"),
        pytest.param(2, 0, id="merge-three-holders-into-two"),
    ],
)
def test_equal_global_namespaces_keep_replay_equal_to_a_fresh_walk_when_sharing_changes(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: int,
    replacement: int,
) -> None:
    config_route = source_races.Route(same_stat_project, "cfg", "project")
    config_route.write(_GLOBAL_CONFIG_SOURCE)
    generations = [config_route.load(monkeypatch) for _ in range(3)]
    monkeypatch.setattr(generations[1], "X", 2)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_GLOBAL_NAMESPACES_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "A", generations[0].first)
    monkeypatch.setattr(module, "B", generations[1].first)
    monkeypatch.setattr(module, "C", generations[initial].third)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:2:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:const:cfg.X"
    assert values_key in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold

    monkeypatch.setattr(module, "C", generations[replacement].third)
    assert config_route.path.read_bytes() == _GLOBAL_CONFIG_SOURCE
    assert route.path.read_bytes() == _GLOBAL_NAMESPACES_SOURCE
    assert info["func"]() == "1:2:1"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert cold[values_key] != fresh[values_key], "The namespace-holder partition must change"
    assert {key: value for key, value in cold.items() if not key.startswith("values:")} == {
        key: value for key, value in fresh.items() if not key.startswith("values:")
    }, "This case changes no ordinary entry or code hash"
    assert replayed == fresh, "Distinct functions do not preserve their globals' holder sharing"


@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param("_FIRST", "_THIRD", id="split-two-holders-into-three"),
        pytest.param("_THIRD", "_FIRST", id="merge-three-holders-into-two"),
    ],
)
def test_equal_loader_mro_holders_keep_replay_equal_to_a_fresh_walk_when_sharing_changes(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: str,
    replacement: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _LOADER_MRO_HOLDERS_SOURCE.format(initial=initial).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:2:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:const:pipeline._make.<locals>.Base.X"
    assert values_key in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold

    original_bases = module.ReadsC.__bases__
    try:
        module.ReadsC.__bases__ = (getattr(module, replacement),)
        assert route.path.read_bytes() == source, "Only the live MRO-holder sharing may change"
        assert info["func"]() == "1:2:1"
        replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
        assert info["func"]() == "1:2:1"
        assert cold[values_key] != fresh[values_key], "The MRO-holder partition must change"
        assert {key: value for key, value in cold.items() if not key.startswith("values:")} == {
            key: value for key, value in fresh.items() if not key.startswith("values:")
        }, "This case changes no ordinary entry or code hash"
        assert replayed == fresh, "An MRO index does not preserve sharing across loader classes"
    finally:
        module.ReadsC.__bases__ = original_bases


@pytest.mark.parametrize(
    ("initial", "replacement"),
    [
        pytest.param("result", "THIRD", id="split-two-holders-into-three"),
        pytest.param("THIRD", "result", id="merge-three-holders-into-two"),
    ],
)
def test_root_function_holder_alias_keeps_replay_equal_to_a_fresh_walk(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    initial: str,
    replacement: str,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    source = _ROOT_FUNCTION_SOURCE.format(initial=initial).encode()
    route.write(source)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    functions = {"result": info["func"], "THIRD": module.THIRD}
    assert info["func"]() == "1:2:1"

    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    values_key = "values:default:pipeline.result.x"
    assert values_key in cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is None, "A values-bearing manifest must miss the manifest cache"
    assert (
        unchanged == api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    )
    fingerprint.flush_manifest_cache()
    db = fingerprint._get_state_db()
    assert db is not None, "A missing database proves no cache property"
    assert db.get_raw(fingerprint._make_manifest_cache_key("probe/result", info["func"])) is None, (
        "A values-bearing manifest must not have a stored row"
    )
    assert unchanged == cold

    monkeypatch.setattr(module, "C", functions[replacement])
    assert route.path.read_bytes() == source, "Only the live root-holder sharing may change"
    assert info["func"]() == "1:2:1"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert info["func"]() == "1:2:1"
    assert cold[values_key] != fresh[values_key], "The root-holder partition must change"
    assert {key: value for key, value in cold.items() if not key.startswith("values:")} == {
        key: value for key, value in fresh.items() if not key.startswith("values:")
    }, "This case changes no ordinary entry or code hash"
    assert replayed == fresh, "Incoming edges alone do not anchor the root's value-holder identity"


_NO_VALUES_PAIR_SOURCE = b"""from pivot import Pipeline, stage

FIRST = None
SECOND = None


@stage
def result() -> str:
    return str(FIRST()) + ":" + str(SECOND())


with Pipeline("probe") as pipeline:
    result()
"""

_NO_VALUES_GLOBAL_SOURCE = b"""X = 1


def helper():
    return X
"""

_NO_VALUES_MODULE_SOURCE = b"""import types

MOD = types.ModuleType("cfg")
MOD.X = 1


def helper():
    return MOD.X
"""

_NO_VALUES_CLASS_SOURCE = b"""class C:
    X = 1


def helper():
    return C.X
"""

_NO_VALUES_MODEL_SOURCE = b"""import pydantic


class M(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(title="1")

    def show(self) -> str:
        return str(self.model_config.get("title"))


def helper():
    return M().show()
"""

_NO_VALUES_LOADER_SOURCE = b"""import functools
import pathlib
from pivot import loaders


class Base(loaders.Reader[str]):
    X = 1

    def load(self, path: pathlib.Path) -> str:
        return str(self.X)


_FIRST_BASE = Base


class Base(loaders.Reader[str]):
    X = 2

    def load(self, path: pathlib.Path) -> str:
        return str(self.X)


class ReaderA(_FIRST_BASE):
    pass


class ReaderC(_FIRST_BASE):
    pass


def _read(reader):
    return reader.load(pathlib.Path("unused"))


FIRST = functools.partial(_read, ReaderA())
SECOND = functools.partial(_read, ReaderC())
"""

_NO_VALUES_WRAPPER_SOURCE = b"""class Box:
    def __init__(self, v):
        self.v = v

    def __call__(self):
        return self.v


def helper():
    return helper.__wrapped__()


helper.__wrapped__ = Box(1)


def call_helper():
    return helper()
"""

_NO_VALUES_ROOT_SOURCE = b"""from pivot import Pipeline, stage


class Box:
    def __init__(self, v):
        self.v = v

    def __call__(self):
        return str(self.v)


def _wrapped_value(func):
    return func.__wrapped__()


def result(step: int = 0) -> str:
    return _wrapped_value(SECOND) if step else SECOND(1)


result.__qualname__ = "SECOND.<wrapper>"
result.__wrapped__ = Box(1)
SECOND = result
result = stage(result)


with Pipeline("probe") as pipeline:
    result()
"""


def test_no_values_global_namespace_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "cfg", "project")
    config_route.write(_NO_VALUES_GLOBAL_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setattr(second, "X", 2)
    assert fingerprint.function_identity(first.helper) == fingerprint.function_identity(
        second.helper
    )
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PAIR_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "FIRST", first.helper)
    monkeypatch.setattr(module, "SECOND", first.helper)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "SECOND", second.helper)
    assert config_route.path.read_bytes() == _NO_VALUES_GLOBAL_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_PAIR_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:const:cfg.X"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the globals-holder split may change the manifest"
    assert replayed == fresh


def test_no_values_module_attribute_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "held_module", "project")
    config_route.write(_NO_VALUES_MODULE_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setattr(second.MOD, "X", 2)
    assert fingerprint.function_identity(first.helper) == fingerprint.function_identity(
        second.helper
    )
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PAIR_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "FIRST", first.helper)
    monkeypatch.setattr(module, "SECOND", first.helper)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "SECOND", second.helper)
    assert config_route.path.read_bytes() == _NO_VALUES_MODULE_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_PAIR_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:const:cfg.X"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the module-attribute holder split may change the manifest"
    assert replayed == fresh


def test_no_values_class_attribute_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "held_cls", "project")
    config_route.write(_NO_VALUES_CLASS_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setattr(second.C, "X", 2)
    assert fingerprint.function_identity(first.helper) == fingerprint.function_identity(
        second.helper
    )
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PAIR_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "FIRST", first.helper)
    monkeypatch.setattr(module, "SECOND", first.helper)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "SECOND", second.helper)
    assert config_route.path.read_bytes() == _NO_VALUES_CLASS_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_PAIR_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:const:held_cls.C.X"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the class-attribute holder split may change the manifest"
    assert replayed == fresh


def test_no_values_model_config_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "held_model", "project")
    config_route.write(_NO_VALUES_MODEL_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setitem(second.M.model_config, "title", "2")
    assert fingerprint.function_identity(first.helper) == fingerprint.function_identity(
        second.helper
    )
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PAIR_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "FIRST", first.helper)
    monkeypatch.setattr(module, "SECOND", first.helper)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "SECOND", second.helper)
    assert config_route.path.read_bytes() == _NO_VALUES_MODEL_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_PAIR_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:default:held_model.M.model_config"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the model-config holder split may change the manifest"
    assert replayed == fresh


def test_no_values_loader_mro_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "held_loader", "project")
    config_route.write(_NO_VALUES_LOADER_SOURCE)
    held = config_route.load(monkeypatch)
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PAIR_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "FIRST", held.FIRST)
    monkeypatch.setattr(module, "SECOND", held.SECOND)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    original_bases = held.ReaderC.__bases__
    try:
        held.ReaderC.__bases__ = (held.Base,)
        assert config_route.path.read_bytes() == _NO_VALUES_LOADER_SOURCE
        assert route.path.read_bytes() == _NO_VALUES_PAIR_SOURCE
        assert info["func"]() == "1:2"
        replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
        values_key = "values:const:held_loader.Base.X"
        assert values_key not in cold
        assert values_key in fresh
        assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
            k: v for k, v in fresh.items() if not k.startswith("values:")
        }, "Only the loader-MRO holder split may change the manifest"
        assert replayed == fresh
    finally:
        held.ReaderC.__bases__ = original_bases


def test_no_values_function_wrapper_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    config_route = source_races.Route(same_stat_project, "held_wrap", "project")
    config_route.write(_NO_VALUES_WRAPPER_SOURCE)
    first = config_route.load(monkeypatch)
    second = config_route.load(monkeypatch)
    monkeypatch.setattr(second.helper, "__wrapped__", first.Box(2))
    assert fingerprint.function_identity(first.call_helper) == fingerprint.function_identity(
        second.call_helper
    )
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_PAIR_SOURCE)
    module = route.load(monkeypatch)
    monkeypatch.setattr(module, "FIRST", first.call_helper)
    monkeypatch.setattr(module, "SECOND", first.call_helper)
    info = module.pipeline.get_stage("probe/result")
    assert info["func"]() == "1:1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "SECOND", second.call_helper)
    assert config_route.path.read_bytes() == _NO_VALUES_WRAPPER_SOURCE
    assert route.path.read_bytes() == _NO_VALUES_PAIR_SOURCE
    assert info["func"]() == "1:2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:default:held_wrap.helper.<wrapper>.__wrapped__"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the function-wrapper holder split may change the manifest"
    assert replayed == fresh


def test_no_values_root_wrapper_split_invalidates_stored_row(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_NO_VALUES_ROOT_SOURCE)
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    original = info["func"]
    assert isinstance(original, types.FunctionType)
    separate = types.FunctionType(
        original.__code__, original.__globals__, original.__name__, original.__defaults__
    )
    separate.__annotations__ = original.__annotations__.copy()
    separate.__qualname__ = original.__qualname__
    monkeypatch.setattr(separate, "__wrapped__", module.Box(2), raising=False)
    assert fingerprint.function_identity(original) == fingerprint.function_identity(separate)
    assert module.SECOND is original
    assert original() == "1"
    lookup = mocker.spy(fingerprint, "_try_manifest_cache_hit")
    cold = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert not any(k.startswith("values:") or ":values:" in k for k in cold), cold
    fingerprint.flush_ast_hash_cache()
    fingerprint.flush_manifest_cache()
    unchanged = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert lookup.spy_return is not None, "The no-values control must replay a real stored row"
    assert unchanged == cold

    monkeypatch.setattr(module, "SECOND", separate)
    assert route.path.read_bytes() == _NO_VALUES_ROOT_SOURCE
    assert original() == "2"
    replayed = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    values_key = "values:default:pipeline.SECOND.<wrapper>.__wrapped__"
    assert values_key not in cold
    assert values_key in fresh
    assert {k: v for k, v in cold.items() if not k.startswith("values:")} == {
        k: v for k, v in fresh.items() if not k.startswith("values:")
    }, "Only the root-wrapper holder split may change the manifest"
    assert replayed == fresh
