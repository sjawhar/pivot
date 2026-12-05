"""How the coordinator pickles a stage's call for its worker, through the ``pivot`` CLI.

Discovery registers with cloudpickle by value each module whose dotted name maps to its path
below the project root (``pipeline.py``, a flat ``helpers.py``), so a class such a module defines
reaches the worker as its whole class dictionary. A pydantic model keeps bound methods of itself
in that dictionary: each classmethod validator, in ``__pydantic_core_schema__``,
``__pydantic_decorators__`` and ``__pydantic_validator__``. A stage whose ``StageParams`` class
has such a validator runs, from ``pipeline.py`` or a flat ``helpers.py``, as it runs from a
``src`` layout, which the worker imports by name, and the worker validates a ``params.yaml``
override with the class it rebuilt. A library classmethod the stage calls still reaches the
worker by name. A base whose dictionary reaches its subclasses, a subclass of a subclass among
them (a registry, a classmethod, a class variable), reaches the worker whole, with the validators
its subclasses inherit (``executor.core.Pickler``).

In a worker, ``ForkingPickler``, with which a stage's own process pools pickle, sends what
cloudpickle sends by value as the coordinator does, and pickles everything else as it would alone
(``executor.core._forking_reducer_override``); those tests run in this process and start no other.
"""

from __future__ import annotations

import fractions
import io
import math
import os
import pickle
import subprocess
import sys
import types
from multiprocessing import reduction
from typing import TYPE_CHECKING, Any, ClassVar, override

import cloudpickle
import pandas as pd
import pydantic
import pytest

from pivot import stage_def
from pivot import types as pivot_types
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


# A base whose dictionary holds its own subclass (an `__init_subclass__` registry), and whose
# classmethod validator the subclass inherits: a base sent by value, which the worker rebuilds.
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


# A base that registers each subclass as it is created, in a class variable. The registry holds a
# subclass of a subclass, and the class the stage uses inherits a validator for a field the base
# declares: from a middle class, or from the base itself.
_REGISTRY_BASE = """\
from typing import ClassVar

import pydantic

from pivot import StageParams


class Base(StageParams):
    kinds: ClassVar[dict[str, type]] = {}
    value: int = 1
"""

_INIT_SUBCLASS = """
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        Base.kinds[cls.__name__] = cls
"""

_PYDANTIC_INIT_SUBCLASS = """
    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        Base.kinds[cls.__name__] = cls
"""

# A hook that reads a class variable each subclass's body sets, which an empty class lacks.
_INIT_SUBCLASS_BY_KIND = """
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        Base.kinds[cls.kind] = cls
"""

# A hook that takes a keyword of each subclass's class statement, which cloudpickle does not pass.
_INIT_SUBCLASS_BY_KEYWORD = """
    def __init_subclass__(cls, kind: str, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        Base.kinds[kind] = cls
"""

# A registry kept in a list, which only a probe that pickles the list finds holding a subclass.
_LIST_REGISTRY_BASE = """\
from typing import ClassVar

import pydantic

from pivot import StageParams


class Base(StageParams):
    kinds: ClassVar[list[type]] = []
    value: int = 1

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        Base.kinds.append(cls)
"""

_DOUBLE = """
    @pydantic.field_validator("value")
    @classmethod
    def _double(cls, v: int) -> int:
        return v * 2
"""

_MIDDLE_VALIDATOR = f"""

class Middle(Base):
{_DOUBLE}

class Leaf(Middle):
    pass
"""

_MIDDLE_VALIDATOR_BY_KIND = f"""

class Middle(Base):
    kind: ClassVar[str] = "middle"
{_DOUBLE}

class Leaf(Middle):
    kind: ClassVar[str] = "leaf"
"""

_GRANDCHILD = f"""{_DOUBLE}

class Child(Base):
    pass


class Leaf(Child):
    pass
"""

_GRANDCHILD_BY_KEYWORD = f"""{_DOUBLE}

class Child(Base, kind="child"):
    pass


class Leaf(Child, kind="leaf"):
    pass
"""

# A class variable that only the executor's reducer for bound methods pickles: pickle finds the
# Cython function behind it only through its class.
_CYTHON_CLASSMETHOD = """
    ordinal: ClassVar[object] = pd.Timestamp.fromordinal


class Leaf(Base):
    pass
"""

# What a stage writes: its params' value, what each class of the registry makes of 5, and whether
# the registry holds the class of the stage's params.
_DESCRIBE = """
from pivot import Pipeline, stage


def _describe(params) -> str:
    kinds = type(params).kinds
    named = kinds.items() if isinstance(kinds, dict) else [(kind.__name__, kind) for kind in kinds]
    validated = ",".join(
        f"{name}={kind.model_validate({'value': 5}).value}"
        for name, kind in sorted(named, key=lambda pair: pair[0])
    )
    return f"{params.value} [{validated}] {any(kind is type(params) for _, kind in named)}"
"""

_LEAF_STAGE = (
    _DESCRIBE
    + """

@stage
def compute(params: Leaf) -> str:
    return _describe(params)


with Pipeline("demo") as pipeline:
    compute(params=Leaf())
"""
)


@pytest.mark.parametrize(
    ("files", "written"),
    [
        pytest.param(
            {
                "kinds.py": _REGISTRY_BASE + _INIT_SUBCLASS + _MIDDLE_VALIDATOR,
                "pipeline.py": "from kinds import Leaf\n" + _LEAF_STAGE,
            },
            "10 [Leaf=10,Middle=10] True",
            id="middle-validator-in-flat-module",
        ),
        pytest.param(
            {"pipeline.py": _REGISTRY_BASE + _INIT_SUBCLASS + _GRANDCHILD + _LEAF_STAGE},
            "10 [Child=10,Leaf=10] True",
            id="grandchild-in-pipeline",
        ),
        pytest.param(
            {
                "pipeline.py": _REGISTRY_BASE
                + _PYDANTIC_INIT_SUBCLASS
                + _MIDDLE_VALIDATOR
                + _LEAF_STAGE
            },
            "10 [Leaf=10,Middle=10] True",
            id="pydantic-hook-middle-validator",
        ),
        pytest.param(
            {
                "pipeline.py": _REGISTRY_BASE
                + _INIT_SUBCLASS_BY_KIND
                + _MIDDLE_VALIDATOR_BY_KIND
                + _LEAF_STAGE
            },
            "10 [leaf=10,middle=10] True",
            id="registry-keyed-by-a-subclass-attribute",
        ),
        pytest.param(
            {
                "pipeline.py": _REGISTRY_BASE
                + _INIT_SUBCLASS_BY_KEYWORD
                + _GRANDCHILD_BY_KEYWORD
                + _LEAF_STAGE
            },
            "10 [child=10,leaf=10] True",
            id="registry-keyed-by-a-class-keyword",
        ),
        pytest.param(
            {"pipeline.py": _LIST_REGISTRY_BASE + _GRANDCHILD + _LEAF_STAGE},
            "10 [Child=10,Leaf=10] True",
            id="registry-in-a-list",
        ),
        pytest.param(
            {
                "pipeline.py": "import pandas as pd\n"
                + _REGISTRY_BASE
                + _INIT_SUBCLASS
                + _CYTHON_CLASSMETHOD
                + _LEAF_STAGE
            },
            "5 [Leaf=5] True",
            id="registry-base-holding-a-cython-classmethod",
        ),
        pytest.param(
            {"pipeline.py": _REGISTRY_BASE + _MIDDLE_VALIDATOR + _LEAF_STAGE},
            "10 [] False",
            id="control-middle-validator-without-a-registry",
        ),
    ],
)
def test_a_registry_base_sent_by_value_runs_in_the_worker(
    tmp_path: pathlib.Path, files: dict[str, str], written: str
) -> None:
    """A base sent by value whose registry holds its subclasses, a subclass of a subclass among
    them, reaches the worker whole: the worker validates a ``params.yaml`` override with the
    validator the stage's class inherits, and its registry holds the classes the coordinator's
    does, with their validators."""
    root, home = helpers.git_project(tmp_path)
    for rel_path, text in files.items():
        (root / rel_path).write_text(text)
    (root / "params.yaml").write_text("demo/compute:\n  value: 5\n")

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / "data" / "demo" / "compute.txt").read_text() == written, (
        "the worker should validate the override and keep the registry"
    )


_TWO_STAGES = (
    _DESCRIBE
    + """

@stage
def compute(params: Leaf) -> str:
    return _describe(params)


@stage
def again(params: Middle) -> str:
    return _describe(params)


with Pipeline("demo") as pipeline:
    compute(params=Leaf())
    again(params=Middle())
"""
)


def test_a_warm_worker_unpickles_a_registry_base_again(tmp_path: pathlib.Path) -> None:
    """One worker runs both stages, so it unpickles the classes a second time: its registry still
    holds the classes the stages use, and the hook, which reads a class variable each subclass's
    body sets, runs on no class the worker builds and throws away."""
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(
        _REGISTRY_BASE + _INIT_SUBCLASS_BY_KIND + _MIDDLE_VALIDATOR_BY_KIND + _TWO_STAGES
    )
    (root / "params.yaml").write_text("demo/compute:\n  value: 5\ndemo/again:\n  value: 5\n")
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.max_workers", "1"))

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    written = {
        name: (root / "data" / "demo" / f"{name}.txt").read_text() for name in ("compute", "again")
    }
    assert written == {
        "compute": "10 [leaf=10,middle=10] True",
        "again": "10 [leaf=10,middle=10] True",
    }, "each stage should get the registry the coordinator built"


# A base sent by value whose own dictionary reaches a subclass of a subclass with no registry:
# through a classmethod's globals, through a class variable set after the classes, or through a
# hook that records the latest subclass in a class variable.
_REACHING_BASE = """\
from typing import ClassVar

import pydantic

from pivot import StageParams


class Base(StageParams):
    default_kind: ClassVar[type | None] = None
    value: int = 1
"""

_MIDDLE_AND_LEAF = """

class Middle(Base):
    pass


class Leaf(Middle):
    pass
"""

_METHOD_RETURNS_A_GRANDCHILD = (
    _REACHING_BASE
    + _DOUBLE
    + """
    @classmethod
    def fallback(cls) -> "Base":
        return Leaf()
"""
    + _MIDDLE_AND_LEAF
)

_CLASS_VARIABLE_HOLDS_A_GRANDCHILD = (
    _REACHING_BASE + _DOUBLE + _MIDDLE_AND_LEAF + "\n\nBase.default_kind = Leaf\n"
)

_HOOK_RECORDS_THE_LATEST_SUBCLASS = (
    _REACHING_BASE
    + """
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        Base.default_kind = cls

    @pydantic.field_validator("value")
    @classmethod
    def _double(cls, v: int) -> int:
        return v * 2 if issubclass(cls, Leaf) else v


class Leaf(Base):
    pass
"""
)

_FALLBACK = 'f"{params.value} {type(type(params).fallback()) is type(params)}"'

_DEFAULT_KIND = (
    "f\"{params.value} {type(params).default_kind.model_validate({'value': 5}).value} "
    + '{type(params).default_kind is type(params)}"'
)


def _shapes_stage(written: str) -> str:
    """A ``pipeline.py`` whose stage takes ``shapes.Leaf`` params and writes ``written``."""
    return f"""\
from shapes import Leaf
from pivot import Pipeline, stage


@stage
def compute(params: Leaf) -> str:
    return {written}


with Pipeline("demo") as pipeline:
    compute(params=Leaf())
"""


@pytest.mark.parametrize(
    ("shapes", "stage_writes", "written"),
    [
        pytest.param(
            _METHOD_RETURNS_A_GRANDCHILD, _FALLBACK, "10 True", id="method-returns-a-grandchild"
        ),
        pytest.param(
            _CLASS_VARIABLE_HOLDS_A_GRANDCHILD,
            _DEFAULT_KIND,
            "10 10 True",
            id="class-variable-holds-a-grandchild",
        ),
        pytest.param(
            _HOOK_RECORDS_THE_LATEST_SUBCLASS,
            _DEFAULT_KIND,
            "10 10 True",
            id="hook-records-the-latest-subclass",
        ),
    ],
)
def test_a_base_whose_dictionary_reaches_a_subclass_runs_in_the_worker(
    tmp_path: pathlib.Path, shapes: str, stage_writes: str, written: str
) -> None:
    """A base sent by value whose dictionary reaches one of its subclasses with no registry reaches
    the worker whole: the worker validates a ``params.yaml`` override with the validator the
    stage's class inherits, and the subclass the base holds is the class the stage uses, with its
    validator."""
    root, home = helpers.git_project(tmp_path)
    (root / "shapes.py").write_text(shapes)
    (root / "pipeline.py").write_text(_shapes_stage(stage_writes))
    (root / "params.yaml").write_text("demo/compute:\n  value: 5\n")

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / "data" / "demo" / "compute.txt").read_text() == written, (
        "the worker should validate the override and keep the subclass the base holds"
    )


# Classes and functions `executor.core._sent_by_value` judges, each made as a stage's code could
# make it.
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


def _module_level_function(value: int) -> int:
    return 2 * value


def _helper_module_level_function() -> Callable[..., object]:
    return _module_level_function


def _helper_library_function() -> Callable[..., object]:
    return os.path.join


def _helper_lambda() -> Callable[[int], int]:
    return lambda value: 2 * value


def _helper_nested_function() -> Callable[..., object]:
    def nested(value: int) -> int:
        return 2 * value

    return nested


def _helper_main_function() -> Callable[..., object]:
    """A function of ``__main__``, as a program's own functions are."""
    return types.FunctionType(_module_level_function.__code__, {"__name__": "__main__"})


def _helper_function_without_module() -> Callable[..., object]:
    """A function made with globals that lack ``__name__``, so its ``__module__`` is None, which no
    module holds."""
    return types.FunctionType(_module_level_function.__code__, {})


def _sent_by_value_by_cloudpickle(obj: type | types.FunctionType) -> bool:
    """Whether cloudpickle's own pickle of ``obj`` rebuilds it: a class from its dictionary, a
    function from its code."""
    marker = b"_make_skeleton_class" if isinstance(obj, type) else b"_make_function"
    return marker in cloudpickle.dumps(obj)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(_helper_module_level, id="module-level"),
        pytest.param(_helper_cython_library_class, id="cython-library-class"),
        pytest.param(_helper_library_class, id="library-class"),
        pytest.param(_helper_local_class, id="local-class"),
        pytest.param(_helper_created_model, id="create-model"),
        pytest.param(_helper_main_class, id="main"),
        pytest.param(_helper_module_level_function, id="function-module-level"),
        pytest.param(_helper_library_function, id="library-function"),
        pytest.param(_helper_lambda, id="lambda"),
        pytest.param(_helper_nested_function, id="nested"),
        pytest.param(_helper_main_function, id="function-main"),
        pytest.param(_helper_function_without_module, id="no-module"),
    ],
)
def test_sent_by_value_agrees_with_what_cloudpickle_sends(
    make: Callable[[], type | types.FunctionType],
) -> None:
    """The reducer's by-value test gives cloudpickle's verdict on a class or a function, read from
    cloudpickle's own pickle, so a cloudpickle release that changes its rule fails here."""
    obj = make()

    assert executor_core._sent_by_value(obj) is _sent_by_value_by_cloudpickle(obj), obj


@pytest.mark.parametrize(
    "name", [pytest.param("Registered", id="class"), pytest.param("registered", id="function")]
)
def test_sent_by_value_agrees_with_cloudpickle_for_a_registered_module(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A class or a function of a module registered by value goes by value, though the module
    holds it."""
    module = types.ModuleType("wp_registered")
    source = "class Registered:\n    pass\n\n\ndef registered():\n    pass\n"
    exec(source, module.__dict__)  # noqa: S102 - a module made in the test
    monkeypatch.setitem(sys.modules, "wp_registered", module)
    cloudpickle.register_pickle_by_value(module)
    try:
        obj = getattr(module, name)
        assert _sent_by_value_by_cloudpickle(obj), "cloudpickle should send it by value"
        assert executor_core._sent_by_value(obj), "the reducer should agree"
    finally:
        cloudpickle.unregister_pickle_by_value(module)


def test_sent_by_value_agrees_with_cloudpickle_for_a_copy_its_module_does_not_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a function that cloudpickle sent by value, as a worker holds the stage's code,
    goes by value once its module is no longer registered: the module holds the function it
    copies, not the copy."""
    module = types.ModuleType("wp_copied")
    exec("def copied():\n    pass\n", module.__dict__)  # noqa: S102 - a module made in the test
    monkeypatch.setitem(sys.modules, "wp_copied", module)
    cloudpickle.register_pickle_by_value(module)
    try:
        copy = pickle.loads(cloudpickle.dumps(module.copied))
    finally:
        cloudpickle.unregister_pickle_by_value(module)

    assert copy is not module.copied, "cloudpickle should have built a new function"
    assert _sent_by_value_by_cloudpickle(copy), "cloudpickle should send the copy by value"
    assert executor_core._sent_by_value(copy), "the reducer should agree"


def test_sent_by_value_finds_the_module_of_a_function_without_one_as_cloudpickle_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloudpickle looks a function whose ``__module__`` is None up in each imported module: one
    that holds it sends it by reference, unless it is registered by value."""
    module = types.ModuleType("wp_moduleless")
    source = "def moduleless():\n    pass\n\n\nmoduleless.__module__ = None\n"
    exec(source, module.__dict__)  # noqa: S102 - a module made in the test
    monkeypatch.setitem(sys.modules, "wp_moduleless", module)
    function = module.moduleless

    assert not _sent_by_value_by_cloudpickle(function), "cloudpickle should find its module"
    assert not executor_core._sent_by_value(function), "the reducer should find it too"
    cloudpickle.register_pickle_by_value(module)
    try:
        assert _sent_by_value_by_cloudpickle(function), "cloudpickle should send it by value"
        assert executor_core._sent_by_value(function), "the reducer should agree"
    finally:
        cloudpickle.unregister_pickle_by_value(module)


# A project module, which a worker holds as copies: a dataclass whose method reads a function.
_PROJECT_MODULE = """\
import dataclasses


@dataclasses.dataclass
class Point:
    x: int
    y: int

    def doubled(self):
        return Point(double(self.x), double(self.y))


def double(value):
    return 2 * value
"""


# A project module whose function reads a lock its module holds, which cloudpickle cannot pickle.
_LOCKED_MODULE = """\
import threading

LOCK = threading.Lock()


def read_under_lock():
    with LOCK:
        return 1
"""


def _helper_held_copies(
    monkeypatch: pytest.MonkeyPatch, source: str = _PROJECT_MODULE
) -> dict[str, Any]:
    """The namespace of a second run of ``source`` as module ``wp_project``, while that module is
    imported: as in a worker, its functions and classes are copies that no module holds by their
    qualified names."""
    module = types.ModuleType("wp_project")
    monkeypatch.setitem(sys.modules, "wp_project", module)
    exec(source, module.__dict__)  # noqa: S102 - a module made in the test
    copies: dict[str, Any] = {"__name__": "wp_project"}
    exec(source, copies)  # noqa: S102 - a copy of that module's code
    return copies


def _helper_install_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install ``_forking_reducer_override`` on ``ForkingPickler``, as ``_init_worker`` does in a
    worker, until the test ends."""
    monkeypatch.setattr(
        reduction.ForkingPickler,
        "reducer_override",
        executor_core._forking_reducer_override,
        raising=False,
    )


def test_a_stage_pool_sends_the_project_code_the_worker_holds_by_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the override, ``ForkingPickler``, with which a stage's pools pickle, sends a copy of a
    project function, and an instance of a copy of a project dataclass, which it cannot send by
    reference: each loads to working code, and the class loads as the class this process holds,
    through cloudpickle's class tracker."""
    copies = _helper_held_copies(monkeypatch)
    double, point_class = copies["double"], copies["Point"]
    _helper_install_override(monkeypatch)

    loaded_double = pickle.loads(reduction.ForkingPickler.dumps(double))
    loaded_point = pickle.loads(reduction.ForkingPickler.dumps(point_class(1, 2)))

    assert loaded_double(21) == 42, "the function should load and run"
    assert type(loaded_point) is point_class, "the instance should load with the class held here"
    assert loaded_point.doubled() == point_class(2, 4), "its method should run"


def test_a_stage_pool_names_a_copy_it_cannot_send_by_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a project function whose globals hold what cloudpickle cannot pickle (a lock)
    fails to send with a ``PicklingError`` that names the function, caused by cloudpickle's own
    error, rather than with that error alone, which names neither the function nor its module."""
    function = _helper_held_copies(monkeypatch, _LOCKED_MODULE)["read_under_lock"]
    _helper_install_override(monkeypatch)

    with pytest.raises(pickle.PicklingError) as raised:
        reduction.ForkingPickler.dumps(function)

    assert function.__qualname__ in str(raised.value), "the error should name the function"
    cause = raised.value.__cause__
    assert isinstance(cause, TypeError), "the error should come from cloudpickle's own"
    assert "_thread.lock" in str(cause), "cloudpickle's error should name the lock"


# Each value reaches the override, whole or in part: the C pickler pickles an exact `int`, `str`,
# `list` or `dict` itself before it asks the override, but not what such a list or dict holds.
@pytest.mark.parametrize(
    "obj",
    [
        pytest.param(range(7), id="range"),
        pytest.param([fractions.Fraction(1, 7), "seven"], id="list-of-library-instance"),
        pytest.param({"seven": os.path.join}, id="dict-of-library-function"),
        pytest.param(_ModuleLevel(), id="module-level-instance"),
        pytest.param(
            pivot_types.LogMessage(
                kind=pivot_types.OutputMessageKind.LOG, stage="s", line="x", is_stderr=True
            ),
            id="output-queue-log-message",
        ),
        pytest.param(fractions.Fraction, id="library-class"),
        pytest.param(fractions.Fraction(1, 7), id="library-instance"),
        pytest.param(os.path.join, id="library-function"),
        pytest.param(math.factorial, id="builtin-function"),
        pytest.param(type(None), id="none-type"),
        pytest.param(int | None, id="optional-int"),
        pytest.param(type(...), id="ellipsis-type"),
    ],
)
def test_a_stage_pool_pickles_everything_else_as_the_standard_library_does(
    monkeypatch: pytest.MonkeyPatch, obj: object
) -> None:
    """The override leaves to ``ForkingPickler`` all but what cloudpickle sends by value, so a
    class or a function that its module holds by its qualified name (the standard library's, a
    library's, Pivot's or this module's) still goes by reference, alone or inside a value such as
    the worker's output-queue message, and so does a builtin type that no module holds by its
    name (``NoneType``), alone or in a union: the bytes are those it makes without the override."""
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override", raising=False)
    without = bytes(reduction.ForkingPickler.dumps(obj))
    _helper_install_override(monkeypatch)

    assert bytes(reduction.ForkingPickler.dumps(obj)) == without, "the bytes should not change"


def test_loading_project_code_a_pool_sent_installs_the_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool's child, which has not run ``_init_worker``, installs the override as it loads the
    copies a stage's pool sent it, so a pool the child starts sends them by value too."""
    copies = _helper_held_copies(monkeypatch)
    _helper_install_override(monkeypatch)
    sent = reduction.ForkingPickler.dumps(copies["double"])
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override")

    loaded = pickle.loads(sent)

    installed = getattr(reduction.ForkingPickler, "reducer_override", None)
    assert installed is executor_core._forking_reducer_override, "loading should install it"
    resent = pickle.loads(reduction.ForkingPickler.dumps(loaded))
    assert resent(21) == 42, "the loaded copy should go by value again and run"


def test_the_pickler_leaves_a_subclass_the_pickle_never_reaches_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subclass that nothing pickled reaches is not looked up in its module, whose
    ``__getattr__`` raises for it, as cloudpickle alone does not look it up."""
    module = types.ModuleType("wp_lazy")
    source = """\
def __getattr__(name):
    raise ImportError(f"lazy attribute {name} is not available")


class Base:
    pass
"""
    exec(source, module.__dict__)  # noqa: S102 - a module made in the test
    monkeypatch.setitem(sys.modules, "wp_lazy", module)
    cloudpickle.register_pickle_by_value(module)
    buffer = io.BytesIO()
    try:
        unreached = type("Unreached", (module.Base,), {"__module__": "wp_lazy"})
        assert type.__subclasses__(module.Base) == [unreached], "the probe should have one to skip"
        executor_core.Pickler(buffer).dump(module.Base)
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    assert buffer.getvalue(), "the base should pickle"


def _helper_registry_with_a_grandchild() -> type:
    """A base built at run time, so cloudpickle sends it by value, whose registry holds a subclass
    of a subclass that inherits the base's validator; the subclass of the subclass. The validator
    reads the base by name, so the worker builds the subclasses with it only where the probe stops
    at the base, which the stream holds before the base's state."""

    class Base(stage_def.StageParams):
        kinds: ClassVar[dict[str, type]] = {}
        value: int = 1

        @override
        def __init_subclass__(cls) -> None:
            super().__init_subclass__()
            Base.kinds[cls.__name__] = cls

        @pydantic.field_validator("value")
        @classmethod
        def _double(cls, v: int) -> int:
            return v * len(Base.kinds)

    class Child(Base):
        pass

    class Leaf(Child):
        pass

    return Leaf


def _load_in_a_fresh_interpreter(pickler: type[pickle.Pickler]) -> tuple[int, str, str]:
    """Pickle the subclass of the subclass twice with ``pickler``, as two calls, and load both in a
    fresh interpreter, which cannot import the classes, as a warm worker loads its calls. For each
    load, print what its validator makes of 5, its base's registry, and whether the registry holds
    the class loaded: the exit code, the output and the error output."""
    buffer = io.BytesIO()
    leaf = _helper_registry_with_a_grandchild()
    for _ in range(2):
        pickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(leaf)
    load = (
        "import pickle, sys\n"
        "for _ in range(2):\n"
        "    Leaf = pickle.load(sys.stdin.buffer)\n"
        "    validated = Leaf.model_validate({'value': 5}).value\n"
        "    print(validated, sorted(Leaf.kinds), Leaf.kinds['Leaf'] is Leaf)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", load],
        input=buffer.getvalue(),
        capture_output=True,
        check=False,
        cwd="/",
        timeout=60,
    )
    return done.returncode, done.stdout.decode(), done.stderr.decode()


def test_the_pickler_sends_a_registry_of_subclasses_of_subclasses_whole() -> None:
    """The Pivot pickler reads the reduce value cloudpickle's pickler gives a class it sends by
    value, and the class tracker cloudpickle keeps in each process, so a cloudpickle release that
    changes either fails here."""
    returncode, out, err = _load_in_a_fresh_interpreter(executor_core.Pickler)

    assert returncode == 0, err
    assert out == "10 ['Child', 'Leaf'] True\n" * 2, (
        "each load should get the validator and a registry of the classes loaded"
    )


def test_cloudpickle_alone_cannot_send_a_registry_of_subclasses_of_subclasses() -> None:
    """The control: from cloudpickle's own pickle the fresh interpreter cannot build the class, and
    pydantic says why. A cloudpickle release that builds it fails here, and the Pivot pickler's
    split may then go; so does a pydantic release that words the error otherwise."""
    returncode, out, err = _load_in_a_fresh_interpreter(cloudpickle.Pickler)

    assert returncode != 0, out
    assert "_double not found" in err, err


def test_a_cloudpickle_without_the_class_tracker_is_refused_with_the_supported_range() -> None:
    """A cloudpickle that lacks the class tracker ``core`` reads (one an installer let past the
    cap, as pip does for another package's conflicting requirement) is refused as Pivot's
    executor is imported, with a message that names the cloudpickle range Pivot supports, not a
    bare ``AttributeError`` on a private name."""
    load = (
        "import cloudpickle.cloudpickle as module\n"
        "del module._DYNAMIC_CLASS_TRACKER_BY_ID\n"
        "import pivot.executor.core\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", load],
        capture_output=True,
        check=False,
        cwd="/",
        timeout=60,
    )
    err = done.stderr.decode()

    assert done.returncode != 0, "the import should fail without the tracker"
    assert "cloudpickle" in err, err
    assert "<3.2" in err, err
