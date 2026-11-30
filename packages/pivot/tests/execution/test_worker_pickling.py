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
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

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
