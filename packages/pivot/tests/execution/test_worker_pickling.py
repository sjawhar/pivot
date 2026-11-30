"""How the coordinator pickles a stage's call for its worker, through the ``pivot`` CLI.

Discovery registers with cloudpickle by value each module whose dotted name maps to its path
below the project root (``pipeline.py``, a flat ``helpers.py``), so a class such a module defines
reaches the worker as its whole class dictionary. A pydantic model keeps bound methods of itself
in that dictionary: each classmethod validator, in ``__pydantic_core_schema__``,
``__pydantic_decorators__`` and ``__pydantic_validator__``. A stage whose ``StageParams`` class
has such a validator runs, from ``pipeline.py`` or a flat ``helpers.py``, as it runs from a
``src`` layout, which the worker imports by name, and the worker validates a ``params.yaml``
override with the class it rebuilt. A library classmethod the stage calls still reaches the
worker by name.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING

import cloudpickle
import pandas as pd
import pydantic
import pytest

from pivot.executor import core as executor_core
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

_FIELD_VALIDATOR = """\
import pydantic

from pivot import StageParams


class P(StageParams):
    rate: float = 2.0

    @pydantic.field_validator("rate")
    @classmethod
    def _positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("rate must be positive")
        # Rounds a value it validates; pydantic does not validate the default.
        return round(v, 1)
"""

_MODEL_VALIDATORS = """\
from typing import Self

import pydantic

from pivot import StageParams


class P(StageParams):
    rate: float = 2.0

    # A classmethod validator: pydantic keeps it bound to P, inside P's own dictionary.
    @pydantic.model_validator(mode="before")
    @classmethod
    def _defaults(cls, data: object) -> object:
        return data

    @pydantic.model_validator(mode="after")
    def _positive(self) -> Self:
        if self.rate <= 0:
            raise ValueError("rate must be positive")
        return self
"""

_STAGE = """
from pivot import Pipeline, stage


@stage
def compute(params: P) -> str:
    return str(params.rate)


with Pipeline("demo") as pipeline:
    compute(params=P())
"""

# A stage calling a Cython classmethod, which pickle finds only through its class: of the
# library's class, or of a project class that `pipeline.py` defines and inherits it.
_LIBRARY_CLASSMETHOD = """\
import pandas as pd

from pivot import Pipeline, stage


class Stamp(pd.Timestamp):
    pass


_ordinal = {owner}.fromordinal


@stage
def compute() -> str:
    return str(_ordinal(737791).year)


with Pipeline("demo") as pipeline:
    compute()
"""

# A validator function of a `src` package, which the worker imports by name, attached to a
# `StageParams` class `pipeline.py` defines: pydantic binds it to that class.
_SHARED_VALIDATOR = """\
def normalize(cls: type, v: float) -> float:
    return round(v, 1)
"""

_SHARED_VALIDATOR_PARAMS = """\
import pydantic

import shared
from pivot import StageParams


class P(StageParams):
    rate: float = 2.0

    _normalize = pydantic.field_validator("rate")(shared.normalize)
"""

# A program that defines its stage and params in `__main__` and runs Pivot in its own process.
_MAIN_SCRIPT = (
    _FIELD_VALIDATOR
    + """
from pivot import Pipeline, executor, stage


@stage
def compute(params: P) -> str:
    return str(params.rate)


if __name__ == "__main__":
    with Pipeline("demo") as pipeline:
        compute(params=P())
    print(executor.run(pipeline=pipeline))
"""
)


@pytest.mark.parametrize(
    ("files", "env"),
    [
        pytest.param({"pipeline.py": _FIELD_VALIDATOR + _STAGE}, None, id="field-validator"),
        pytest.param(
            {"helpers.py": _FIELD_VALIDATOR, "pipeline.py": "from helpers import P\n" + _STAGE},
            None,
            id="field-validator-in-flat-helpers",
        ),
        pytest.param({"pipeline.py": _MODEL_VALIDATORS + _STAGE}, None, id="model-validators"),
        pytest.param(
            {
                "src/shared/__init__.py": _SHARED_VALIDATOR,
                "pipeline.py": _SHARED_VALIDATOR_PARAMS + _STAGE,
            },
            {"PYTHONPATH": "src"},
            id="validator-of-a-src-package",
        ),
        pytest.param(
            {
                "src/params_pkg/__init__.py": _FIELD_VALIDATOR,
                "pipeline.py": "from params_pkg import P\n" + _STAGE,
            },
            {"PYTHONPATH": "src"},
            id="control-src-layout",
        ),
    ],
)
def test_stage_params_with_validators_run_in_the_worker(
    tmp_path: pathlib.Path, files: dict[str, str], env: dict[str, str] | None
) -> None:
    root, home = helpers.git_project(tmp_path)
    for rel_path, text in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env=env))

    assert (root / "data" / "demo" / "compute.txt").read_text() == "2.0", (
        "the stage should write its params' rate"
    )


def test_the_worker_validates_a_params_override_with_the_class_it_rebuilt(
    tmp_path: pathlib.Path,
) -> None:
    """The worker applies a ``params.yaml`` override through the class it rebuilt by value, whose
    validator rounds the override."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_FIELD_VALIDATOR + _STAGE)
    (root / "params.yaml").write_text("demo/compute:\n  rate: 3.04\n")

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / "data" / "demo" / "compute.txt").read_text() == "3.0", (
        "the worker's validator should round the override"
    )


@pytest.mark.parametrize(
    "owner",
    [
        pytest.param("pd.Timestamp", id="library-class"),
        pytest.param("Stamp", id="project-subclass-of-a-library-class"),
    ],
)
def test_a_stage_calling_a_library_classmethod_runs_in_the_worker(
    tmp_path: pathlib.Path, owner: str
) -> None:
    """A Cython classmethod reaches the worker as an attribute of its class, which the worker
    imports, or which it rebuilds by value with bases that give it."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_LIBRARY_CLASSMETHOD.format(owner=owner))

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / "data" / "demo" / "compute.txt").read_text() == "2021", (
        "the stage should call the classmethod"
    )


def test_stage_params_a_program_defines_in_main_run_in_the_worker(tmp_path: pathlib.Path) -> None:
    """A program that runs Pivot in its own process defines its ``StageParams`` class, with a
    classmethod validator, in ``__main__``, which cloudpickle sends by value."""
    root, home = helpers.git_project(tmp_path)
    (root / "program.py").write_text(_MAIN_SCRIPT)

    out = helpers.ok(helpers.run_cli(root, home, sys.executable, "program.py"))

    output = root / "data" / "demo" / "compute.txt"
    assert output.is_file(), f"the stage should run:\n{out}"
    assert output.read_text() == "2.0", "the stage should write its params' rate"


# A `src` package that builds a `StageParams` class with a classmethod validator inside a function,
# as a class statement or through `pydantic.create_model`. The worker cannot import such a class by
# name, so cloudpickle sends it by value although its module is not registered by value.
_SRC_FACTORY_CLASS_STATEMENT = """\
import pydantic

from pivot import StageParams


def make_params(default: float) -> type[StageParams]:
    class RateParams(StageParams):
        rate: float = default

        @pydantic.field_validator("rate")
        @classmethod
        def _positive(cls, v: float) -> float:
            if v <= 0:
                raise ValueError("rate must be positive")
            return round(v, 1)

    return RateParams
"""

_SRC_FACTORY_CREATE_MODEL = """\
import pydantic

from pivot import StageParams


def _positive(cls: type, v: float) -> float:
    if v <= 0:
        raise ValueError("rate must be positive")
    return round(v, 1)


def make_params(default: float) -> type[StageParams]:
    return pydantic.create_model(
        "RateParams",
        __base__=StageParams,
        __validators__={"_positive": pydantic.field_validator("rate")(_positive)},
        rate=(float, default),
    )
"""

_SRC_FACTORY_PIPELINE = """\
from factory_pkg import make_params
from pivot import Pipeline, stage

P = make_params(2.0)


@stage
def compute(params: P) -> str:
    return str(params.rate)


with Pipeline("demo") as pipeline:
    compute(params=P())
"""


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_SRC_FACTORY_CLASS_STATEMENT, id="class-statement"),
        pytest.param(_SRC_FACTORY_CREATE_MODEL, id="create-model"),
    ],
)
def test_stage_params_a_src_package_builds_in_a_function_run_in_the_worker(
    tmp_path: pathlib.Path, factory: str
) -> None:
    """A ``StageParams`` class with a classmethod validator that a ``src`` package's function
    builds reaches the worker by value, as a class of ``pipeline.py`` does, and the worker
    validates a ``params.yaml`` override with it."""
    root, home = helpers.git_project(tmp_path)
    (root / "src" / "factory_pkg").mkdir(parents=True)
    (root / "src" / "factory_pkg" / "__init__.py").write_text(factory)
    (root / "pipeline.py").write_text(_SRC_FACTORY_PIPELINE)
    (root / "params.yaml").write_text("demo/compute:\n  rate: 3.04\n")

    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env={"PYTHONPATH": "src"}))

    assert (root / "data" / "demo" / "compute.txt").read_text() == "3.0", (
        "the worker's validator should round the override"
    )


# A base whose dictionary holds its own subclass (an `__init_subclass__` registry): the worker
# rebuilds the subclass on the base's empty skeleton, so the base cannot give the inherited
# validator yet.
_SUBCLASS_REGISTRY = """\
from typing import ClassVar

import pydantic

from pivot import Pipeline, StageParams, stage


class Base(StageParams):
    kinds: ClassVar[dict[str, type]] = {}
    rate: float = 2.0

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        Base.kinds[cls.__name__] = cls

    @pydantic.field_validator("rate")
    @classmethod
    def _positive(cls, v: float) -> float:
        return round(v, 1)


class Fast(Base):
    pass


@stage
def compute(params: Fast) -> str:
    return str(params.rate)


with Pipeline("demo") as pipeline:
    compute(params=Fast())
"""

# A validator function named like a method a library base defines (`BaseModel.validate`),
# attached under another name: the class's own dictionary binds it, not the base.
_VALIDATOR_NAMED_LIKE_A_BASE_METHOD = """\
import pydantic

from pivot import Pipeline, StageParams, stage


def validate(cls: type, v: float) -> float:
    return round(v, 1)


class P(StageParams):
    rate: float = 2.0

    _check = pydantic.field_validator("rate")(validate)


@stage
def compute(params: P) -> str:
    return str(params.rate)


with Pipeline("demo") as pipeline:
    compute(params=P())
"""


@pytest.mark.parametrize(
    ("files", "written"),
    [
        pytest.param(
            {"pipeline.py": _SUBCLASS_REGISTRY, "params.yaml": "demo/compute:\n  rate: 3.04\n"},
            "3.0",
            id="base-registers-its-subclasses",
        ),
        pytest.param(
            {
                "pipeline.py": _VALIDATOR_NAMED_LIKE_A_BASE_METHOD,
                "params.yaml": "demo/compute:\n  rate: 3.04\n",
            },
            "3.0",
            id="validator-named-like-a-base-method",
        ),
    ],
)
def test_a_validator_a_base_also_names_runs_in_the_worker(
    tmp_path: pathlib.Path, files: dict[str, str], written: str
) -> None:
    """A classmethod validator that the class inherits from a base sent by value, or that its own
    dictionary binds under a name a library base also defines, reaches the worker bound to the
    class."""
    root, home = helpers.git_project(tmp_path)
    for rel_path, text in files.items():
        (root / rel_path).write_text(text)

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / "data" / "demo" / "compute.txt").read_text() == written, (
        "the worker should run the class's validator"
    )


# Classes `executor.core._sent_by_value` judges, each made as a stage's code could make it.
class _ModuleLevel:
    pass


def _helper_local_class() -> type:
    class Local:
        pass

    return Local


def _helper_created_model() -> type:
    return pydantic.create_model("Created", rate=(float, 2.0))


def _helper_main_class() -> type:
    return type("InMain", (), {"__module__": "__main__"})


def _helper_module_level() -> type:
    return _ModuleLevel


def _helper_cython_library_class() -> type:
    return pd.Timestamp


def _helper_library_class() -> type:
    return pydantic.BaseModel


def _sent_by_value_by_cloudpickle(cls: type) -> bool:
    """Whether cloudpickle's own pickle of ``cls`` rebuilds it from its dictionary."""
    return b"_make_skeleton_class" in cloudpickle.dumps(cls)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(_helper_module_level, id="module-level"),
        pytest.param(_helper_cython_library_class, id="cython-library-class"),
        pytest.param(_helper_library_class, id="library-class"),
        pytest.param(_helper_local_class, id="local-class"),
        pytest.param(_helper_created_model, id="create-model"),
        pytest.param(_helper_main_class, id="main"),
    ],
)
def test_sent_by_value_agrees_with_what_cloudpickle_sends(make: Callable[[], type]) -> None:
    """The reducer's by-value test gives cloudpickle's verdict, read from cloudpickle's own
    pickle, so a cloudpickle release that changes its rule fails here."""
    cls = make()

    assert executor_core._sent_by_value(cls) is _sent_by_value_by_cloudpickle(cls), cls


def test_sent_by_value_agrees_with_cloudpickle_for_a_registered_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A class of a module registered by value goes by value, though the module holds it."""
    module = types.ModuleType("wp_registered")
    exec("class Registered:\n    pass\n", module.__dict__)  # noqa: S102 - a module made in the test
    monkeypatch.setitem(sys.modules, "wp_registered", module)
    cloudpickle.register_pickle_by_value(module)
    try:
        cls = module.Registered
        assert _sent_by_value_by_cloudpickle(cls), "cloudpickle should send it by value"
        assert executor_core._sent_by_value(cls), "the reducer should agree"
    finally:
        cloudpickle.unregister_pickle_by_value(module)
