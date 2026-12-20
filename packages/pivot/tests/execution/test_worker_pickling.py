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
cloudpickle sends by value as the coordinator does, a copy of a ``TypeVar`` among it, sends as
cloudpickle does each object of a type only cloudpickle pickles (a module, a mapping proxy, a code
object, ...), and pickles everything else as it would alone
(``executor.core._forking_reducer_override``). The exceptions: a module copy that has a version
goes by value even where ``sys.modules`` holds another module of its name; a text file open for
update, but a standard stream, is refused, and any other that cloudpickle copies arrives, alone or
inside what goes by value, at the character its sender had read to, as a copy whose ``readline()``
splits its text as the file's own ``readline()`` does from its start and from that character; and
a ``functools.partial`` inside what goes by value keeps its attributes. A function it sends with
one version of its module's code loads, in a pool's child, into the one namespace that process
keeps for that version, and a module it sends with that version loads as that namespace's module.
Each sets only the globals that namespace lacks, so a value set there before, as by a pool's
initializer, stays, and the two read one value whichever of them one message loads first. In a
worker, while a job runs, the function loads into the globals of the job's own code of that
version, found in the stage info the coordinator sent (``executor.core._code_reached``), and the
module as the job's own copy of it, else into a namespace and as a module made for the job, and
the job's end drops them.
Those tests run in this process and start no other.

Unless a stop reached its stage, a job ends only once the process pools and child processes the
worker can still hear from have finished their work; unowned daemon children are terminated,
then joined (``executor.worker._wait_for_stage_pools``). The wait's four limits are documented
in ``docs/architecture/execution.md``. Each ``test_job_end_wait_process_*`` test starts real
pools or processes, bounds each of its waits, and stops what it started when it ends; among them,
the ``test_job_end_wait_process_*_private_records_match_*`` tests read the private records the
wait reads from live executors, pools and managers. The other tests of that wait start no
process: they test where a job runs it, and what it does to records and stand-in children made
in this process.
"""

from __future__ import annotations

import abc
import collections
import concurrent.futures
import concurrent.futures.process
import contextlib
import copyreg
import dataclasses
import fractions
import functools
import gc
import importlib.abc
import importlib.machinery
import importlib.util
import io
import logging
import math
import multiprocessing
import multiprocessing.connection
import multiprocessing.context
import multiprocessing.managers
import multiprocessing.pool
import multiprocessing.popen_fork
import multiprocessing.process
import multiprocessing.util
import os
import pickle
import queue
import signal
import subprocess
import sys
import threading
import time
import types
import weakref
from multiprocessing import reduction
from typing import TYPE_CHECKING, Any, AnyStr, ClassVar, NoReturn, TypeVar, cast, final, override

import cloudpickle
import joblib
import joblib.externals.loky as joblib_loky  # pyright: ignore[reportMissingImports] - joblib-stubs omits its vendored loky
import loky
import loky.backend.process as loky_process
import loky.backend.reduction as loky_reduction
import loky.process_executor
import pandas as pd
import pydantic
import pytest
from cloudpickle import cloudpickle as cloudpickle_module

from pivot import (
    compose,
    exceptions,
    loaded_source,
    parameters,
    project,
    stage_code,
    stage_def,
)
from pivot import types as pivot_types
from pivot.executor import core as executor_core
from pivot.executor import worker
from pivot.storage import store as store_mod
from pivot.storage import workspace
from tests import helpers, shared_wrappers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Generator, Iterable

    from pytest_mock import MockerFixture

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


def _helper_imported_module(
    monkeypatch: pytest.MonkeyPatch, source: str, name: str
) -> types.ModuleType:
    """Module ``name`` run from ``source``, which ``sys.modules`` holds by that name, as an import
    leaves it, until the test ends."""
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    exec(source, module.__dict__)  # noqa: S102 - a module made in the test
    return module


def test_sent_by_value_agrees_with_cloudpickle_for_a_copy_its_module_does_not_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a function that cloudpickle sent by value, as a worker holds the stage's code,
    goes by value once its module is no longer registered: the module holds the function it
    copies, not the copy."""
    module = _helper_imported_module(monkeypatch, "def copied():\n    pass\n", "wp_copied")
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
    source = "def moduleless():\n    pass\n\n\nmoduleless.__module__ = None\n"
    module = _helper_imported_module(monkeypatch, source, "wp_moduleless")
    function = module.moduleless

    assert not _sent_by_value_by_cloudpickle(function), "cloudpickle should find its module"
    assert not executor_core._sent_by_value(function), "the reducer should find it too"
    cloudpickle.register_pickle_by_value(module)
    try:
        assert _sent_by_value_by_cloudpickle(function), "cloudpickle should send it by value"
        assert executor_core._sent_by_value(function), "the reducer should agree"
    finally:
        cloudpickle.unregister_pickle_by_value(module)


@pytest.mark.parametrize(
    ("source", "name", "marker"),
    [
        pytest.param("def held():\n    pass\n", "held", b"_make_function", id="function"),
        pytest.param("class Held:\n    pass\n", "Held", b"_make_skeleton_class", id="class"),
        pytest.param(
            "import typing\n\nT = typing.TypeVar('T')\n", "T", b"_make_typevar", id="typevar"
        ),
    ],
)
def test_sent_by_value_agrees_with_cloudpickle_for_what_mp_main_holds(
    monkeypatch: pytest.MonkeyPatch, source: str, name: str, marker: bytes
) -> None:
    """A function, a class or a ``TypeVar`` of ``__mp_main__``, the name ``multiprocessing`` gives
    a program's own module in a process it starts, that the module holds by its name goes by
    reference, as cloudpickle sends it: cloudpickle rebuilds by value one of ``__main__`` alone,
    and the reducer agrees, read from cloudpickle's own pickle (``marker``, what rebuilds it). An
    object of another type that advertises a function's name and that ``__mp_main__`` holds still
    makes no reference (``test_reference_lookup_and_own_type_fallback``)."""
    module = _helper_imported_module(monkeypatch, source, "__mp_main__")
    held = getattr(module, name)

    found = (held.__module__, marker in cloudpickle.dumps(held), executor_core._sent_by_value(held))

    assert found == ("__mp_main__", False, False), (
        "cloudpickle and the reducer should send it by reference (module, cloudpickle, reducer)"
    )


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
    monkeypatch: pytest.MonkeyPatch, source: str = _PROJECT_MODULE, name: str = "wp_project"
) -> dict[str, Any]:
    """The namespace of a second run of ``source`` as module ``name``, while that module is
    imported: as in a worker, its functions and classes are copies that no module holds by their
    qualified names."""
    _helper_imported_module(monkeypatch, source, name)
    copies: dict[str, Any] = {"__name__": name}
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


# A project module whose function makes one that sends on a connection it captures, as a nested
# process target captures the connections of a stage's queue.
_SENDS_ON_A_CONNECTION = """\
def make(connection):
    def send(value):
        connection.send(value)

    return send
"""


@final
class _DupFdStub:
    """What ``_SpawningPopenStub`` gives for a descriptor it duplicates for the child."""

    def __init__(self, fd: int) -> None:
        self.fd = fd


@final
class _SpawningPopenStub:
    """The process ``multiprocessing`` is starting, which it sets while ``ForkingPickler`` pickles
    what goes to that process (``multiprocessing.context.set_spawning_popen``): it records each
    descriptor a connection pickled meanwhile duplicates for the child."""

    DupFd = _DupFdStub

    def __init__(self) -> None:
        self.duplicated = list[int]()

    def duplicate_for_child(self, fd: int) -> int:
        self.duplicated.append(fd)
        return fd


def _helper_duplicated_while_spawning(obj: object) -> list[int]:
    """The descriptors duplicated for the child while ``ForkingPickler`` pickles ``obj`` as
    ``multiprocessing`` pickles what goes to a process it starts."""
    spawning = _SpawningPopenStub()
    multiprocessing.context.set_spawning_popen(spawning)
    try:
        reduction.ForkingPickler.dumps(obj)
    finally:
        multiprocessing.context.set_spawning_popen(None)
    return spawning.duplicated


def test_a_stage_pool_sends_a_connection_a_copy_captures_as_the_standard_library_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 27: a connection that a copy of a project function captures, as a nested process
    target captures a stage's ``Queue``, goes inside the copy as ``ForkingPickler`` sends it
    alone, its descriptor duplicated for the process being started, not as a number that process
    does not hold."""
    make = _helper_held_copies(monkeypatch, _SENDS_ON_A_CONNECTION, "wp_connection")["make"]
    _helper_install_override(monkeypatch)
    reader, writer = multiprocessing.Pipe(duplex=False)
    with reader, writer:
        alone = _helper_duplicated_while_spawning(writer)
        inside_a_copy = _helper_duplicated_while_spawning(make(writer))
        fd = writer.fileno()

    assert alone == [fd], "ForkingPickler should duplicate the descriptor for the child"
    assert inside_a_copy == alone, "inside a copy the connection should go as it goes alone"


# A project module that holds a `functools.partial` to which `functools.update_wrapper` gave its
# base's name, qualified name and attributes, and a function that returns it.
_NAMED_PARTIAL = """\
import functools


def scale(factor, value):
    return factor * value


scale.unit = "metres"
double = functools.update_wrapper(functools.partial(scale, 2), scale)


def get_double():
    return double
"""


def test_a_stage_pool_sends_a_partial_a_copy_holds_with_its_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 32: a ``functools.partial`` that ``functools.update_wrapper`` made a wrapper of a
    function, held as a global by a copy of a project function, arrives inside the copy with its
    ``__name__`` and the other entries ``update_wrapper`` put in its ``__dict__``, among them the
    function's ``__qualname__`` and an attribute set on the function: inside what goes by value a
    partial goes with pickle's own reduce, which keeps its ``__dict__``, not with the reducer
    ``multiprocessing.reduction`` registers on ``ForkingPickler`` for a partial, which drops it."""
    get_double = _helper_held_copies(monkeypatch, _NAMED_PARTIAL, "wp_partial")["get_double"]
    _helper_install_override(monkeypatch)

    double = pickle.loads(reduction.ForkingPickler.dumps(get_double))()
    kept = {name: getattr(double, name, None) for name in ("__name__", "__qualname__", "unit")}

    assert kept == {"__name__": "scale", "__qualname__": "scale", "unit": "metres"}, (
        "the partial should keep the entries update_wrapper put in its __dict__"
    )
    assert double(3) == 6, "the partial should call its function with its argument"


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
        pytest.param(AnyStr, id="library-typevar"),
    ],
)
def test_a_stage_pool_pickles_everything_else_as_the_standard_library_does(
    monkeypatch: pytest.MonkeyPatch, obj: object
) -> None:
    """The override leaves to ``ForkingPickler`` all but what cloudpickle sends by value and the
    types only cloudpickle pickles, so a class or a function that its module holds by its
    qualified name (the standard library's, a library's, Pivot's or this module's) still goes by
    reference, alone or inside a value such as the worker's output-queue message, and so does a
    builtin type that no module holds by its name (``NoneType``), alone or in a union: the bytes
    are those it makes without the override."""
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override", raising=False)
    without = bytes(reduction.ForkingPickler.dumps(obj))
    _helper_install_override(monkeypatch)

    assert bytes(reduction.ForkingPickler.dumps(obj)) == without, "the bytes should not change"


class _ClassReadRaises:
    """An object whose ``__class__`` read counts itself in ``class_reads``, then raises
    (``_helper_fail_to_load``), as a lazy proxy's does where its target fails to load."""

    def __init__(self) -> None:
        self.class_reads: int = 0

    @property
    @override
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride] - read-only here
        self.class_reads += 1
        _helper_fail_to_load(self)


@final
class _OneWhoseClassReadRaises(_ClassReadRaises):
    """A ``_ClassReadRaises`` that its own ``__reduce__`` pickles as ``1``."""

    @override
    def __reduce__(self) -> tuple[type[int], tuple[int]]:
        return int, (1,)


def test_a_stage_pool_pickles_an_object_whose_class_read_raises_as_the_standard_library_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 38: an object that its own ``__reduce__`` pickles, whose ``__class__`` read raises, as
    a lazy proxy's does where its target fails to load, pickles with the override as plain
    ``ForkingPickler`` pickles it: the override sorts what it sends by value by the object's type
    alone, so the bytes are those ``ForkingPickler`` makes without the override, both load as the
    value the reduce gives, and neither reads the object's ``__class__``."""
    sample = _OneWhoseClassReadRaises()
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override", raising=False)
    without = bytes(reduction.ForkingPickler.dumps(sample))
    _helper_install_override(monkeypatch)

    sent = bytes(reduction.ForkingPickler.dumps(sample))

    assert sent == without, "the bytes should not change"
    assert pickle.loads(without) == pickle.loads(sent) == 1, "both should load as 1"
    assert sample.class_reads == 0, "neither should read its __class__"


class _HashesOnce(type):
    """A metaclass whose classes count each hash of themselves in ``hashes`` and raise
    (``_helper_fail_to_load``) from the second on, as a ``__hash__`` that depends on state can."""

    hashes: int = 0

    @override
    def __hash__(cls) -> int:
        cls.hashes += 1
        if cls.hashes > 1:
            _helper_fail_to_load(cls)
        return type.__hash__(cls)


@final
class _HashedOnce(metaclass=_HashesOnce):
    """A class of this test module, which pickle sends by reference, whose metaclass's
    ``__hash__`` answers once (``_HashesOnce``)."""


def test_a_stage_pool_hashes_the_type_of_what_it_leaves_to_the_standard_library_as_it_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An object whose type's metaclass defines a ``__hash__`` that answers once and then raises
    pickles with the override as plain ``ForkingPickler`` pickles it, which hashes that type once,
    to look it up in its dispatch table: the override sorts what it leaves to ``ForkingPickler``
    without a hash of the type of its own, so the bytes are those ``ForkingPickler`` makes
    without the override and the type is hashed once in each."""
    sample = _HashedOnce()
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override", raising=False)
    monkeypatch.setattr(_HashedOnce, "hashes", 0)
    without = bytes(reduction.ForkingPickler.dumps(sample))
    plain_hashes = _HashedOnce.hashes
    _helper_install_override(monkeypatch)
    monkeypatch.setattr(_HashedOnce, "hashes", 0)

    sent = bytes(reduction.ForkingPickler.dumps(sample))

    assert sent == without, "the bytes should not change"
    assert type(pickle.loads(sent)) is _HashedOnce, "it should load as an instance of its class"
    assert _HashedOnce.hashes == plain_hashes == 1, "each should hash the type once"


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("import typing\n\nT = typing.TypeVar('T', bound=int)\n", id="bound"),
        pytest.param("import typing\n\nT = typing.TypeVar('T', int, str)\n", id="constraints"),
    ],
)
def test_a_stage_pool_sends_a_typevar_no_module_holds_by_value(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A worker's copy of a project ``TypeVar``, which no module holds by its name, fails to
    pickle with plain ``ForkingPickler``, which pickles a ``TypeVar`` only by its name; with the
    override it goes by value, as cloudpickle sends it, and loads with its name, bound and
    constraints."""
    typevar = _helper_held_copies(monkeypatch, source, "wp_typed")["T"]
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override", raising=False)
    with pytest.raises(pickle.PicklingError, match="not the same object"):
        reduction.ForkingPickler.dumps(typevar)
    _helper_install_override(monkeypatch)

    loaded = pickle.loads(reduction.ForkingPickler.dumps(typevar))

    assert (loaded.__name__, loaded.__bound__, loaded.__constraints__) == (
        typevar.__name__,
        typevar.__bound__,
        typevar.__constraints__,
    ), "it should load with its name, bound and constraints"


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

    resent = pickle.loads(reduction.ForkingPickler.dumps(loaded))
    assert resent(21) == 42, "the loaded copy should go by value again and run"


# Two versions of one project module's code: only the first defines `ONLY_V1`.
_VERSION_1 = """\
ONLY_V1 = "v1"


def f1():
    return ONLY_V1
"""

_VERSION_2 = """\
def f2():
    return "v2"
"""

# A project module with a global that one function sets and another reads, as a pool's
# initializer sets one that its tasks read.
_SHARED_GLOBAL = """\
VALUE = 0


def set_value(value):
    global VALUE
    VALUE = value


def get_value():
    return VALUE
"""

# A project module whose global a pool's initializer sets and its tasks read, through the module.
_SHARED_MODULE = """\
MODEL = 0


def get_model():
    return MODEL
"""

# A project module whose functions set and read that global on the module, which their globals
# hold as `wp_shared`, as a stage's functions hold a module of the root they import.
_PIPE_MODULE = """\
def init(model):
    wp_shared.MODEL = model


def read():
    return wp_shared.MODEL
"""

# A module that the sender imported by name holds a nested function as `square`, which goes by
# value since its qualified name, `make.<locals>.square`, is not an attribute of the module; its
# globals are the module's own dictionary.
_MAKES_A_NESTED_FUNCTION = """\
def make():
    def square(value):
        return value * value

    return square


square = make()
"""


@pytest.fixture
def override_with_no_module_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The override installed (``_helper_install_override``) with an empty registry of the modules
    kept per module version (``executor_core._MODULES``) and no job running
    (``executor_core._job``), all restored when the test ends."""
    monkeypatch.setattr(executor_core, "_MODULES", {})
    monkeypatch.setattr(executor_core, "_job", None)
    _helper_install_override(monkeypatch)


def _helper_send(
    monkeypatch: pytest.MonkeyPatch,
    obj: object,
    records: dict[str, str],
    *,
    in_worker: bool = False,
) -> Any:
    """``obj``, a function, a module or a tuple of them, sent through ``ForkingPickler`` by a
    process that holds the coordinator's ``records``, as a worker does, and loaded in this
    process: as a pool's ``spawn`` child loads it, without the coordinator's records, or, where
    ``in_worker``, as the worker loads what a pool's child sends back, with them. The records are
    restored when the test ends."""
    monkeypatch.setattr(
        loaded_source, "_state", loaded_source._Publication(loaded_source.snapshot())
    )
    loaded_source.set_coordinator(records)
    data = reduction.ForkingPickler.dumps(obj)
    if not in_worker:
        loaded_source.set_coordinator(None)
    return pickle.loads(data)


def _helper_held_module(
    monkeypatch: pytest.MonkeyPatch, source: str, name: str
) -> types.ModuleType:
    """A copy of module ``name`` run from ``source``, as a worker holds a module of the root that
    the coordinator sends by value: pickled with ``executor_core.Pickler``, as loky sends a call
    (``_helper_sent_by_the_coordinator``), it is a module object that ``sys.modules`` does not
    hold, and the copy and its functions arrive on one dictionary, the copy's."""
    with _helper_project_module(monkeypatch, source, name) as module:
        copy = _helper_sent_by_the_coordinator(module)
    monkeypatch.delitem(sys.modules, name)
    return copy


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_two_versions_of_a_module_load_into_two_namespaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function sent with one version of its module's code and one sent with another load into
    two namespaces, and each stays: the second lacks a global that only the first version
    defines, and the first function, sent again with its version, loads into the namespace it
    loaded into before."""
    f1 = _helper_held_copies(monkeypatch, _VERSION_1, "wp_versioned")["f1"]
    f1_loaded = _helper_send(monkeypatch, f1, {"wp_versioned": "v1"})
    f2 = _helper_held_copies(monkeypatch, _VERSION_2, "wp_versioned")["f2"]
    f2_loaded = _helper_send(monkeypatch, f2, {"wp_versioned": "v2"})
    f1_again = _helper_send(monkeypatch, f1, {"wp_versioned": "v1"})

    assert f1_loaded() == "v1", "the first version's function should run"
    assert f2_loaded.__globals__ is not f1_loaded.__globals__, "two versions should not share"
    assert "ONLY_V1" not in f2_loaded.__globals__, "the second version defines no ONLY_V1"
    assert f1_again.__globals__ is f1_loaded.__globals__, "the first version's namespace stays"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_functions_sent_apart_with_one_version_share_its_globals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two functions of one module, sent apart with the same version of its code, load into one
    namespace: a global that the first sets is the one the second reads, as a global that a
    pool's initializer sets is the one its tasks read, and the value the second carries for it
    does not replace it."""
    copies = _helper_held_copies(monkeypatch, _SHARED_GLOBAL, "wp_versioned")
    records = {"wp_versioned": "v1"}

    set_value = _helper_send(monkeypatch, copies["set_value"], records)
    set_value(7)
    get_value = _helper_send(monkeypatch, copies["get_value"], records)

    assert get_value.__globals__ is set_value.__globals__, "both should load into one namespace"
    assert get_value() == 7, "the second should read the global the first set"


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    "records",
    [
        pytest.param({}, id="no-records"),
        pytest.param({"wp_other": "v1"}, id="another-module-record"),
    ],
)
def test_a_function_whose_module_the_sender_has_no_record_of_loads_into_a_new_namespace(
    monkeypatch: pytest.MonkeyPatch, records: dict[str, str]
) -> None:
    """Where the sender holds no coordinator record for a function's module, each load of the
    function gets a new namespace, as it does from cloudpickle."""
    get_value = _helper_held_copies(monkeypatch, _SHARED_GLOBAL, "wp_versioned")["get_value"]

    first = _helper_send(monkeypatch, get_value, records)
    second = _helper_send(monkeypatch, get_value, records)

    assert first.__globals__ is not second.__globals__, "each load should get its own namespace"


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    "source",
    [
        pytest.param("square = lambda value: value * value\n", id="lambda"),
        pytest.param(_MAKES_A_NESTED_FUNCTION, id="nested-function"),
    ],
)
def test_a_function_of_a_module_the_sender_imported_by_name_loads_into_a_new_namespace(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A function whose globals are the dictionary of the module ``sys.modules`` holds by its
    name, as a lambda or a nested function of a module the worker imported from its file, has no
    version even where the sender holds a coordinator record of that module, since the file can
    be newer than the record: each load gets its own namespace, as from cloudpickle."""
    module = _helper_imported_module(monkeypatch, source, "wp_imported")
    records = {"wp_imported": "v1"}

    first = _helper_send(monkeypatch, module.square, records)
    second = _helper_send(monkeypatch, module.square, records)

    assert first(3) == 9, "the function should load and run"
    assert first.__globals__ is not second.__globals__, "each load should get its own namespace"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_function_goes_on_with_the_version_it_loaded_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool's ``spawn`` or ``forkserver`` child holds no coordinator records: a function that it
    loaded goes on with the version it came with when the child sends it to a pool of its own, so
    it loads into the namespace it loaded into before."""
    get_value = _helper_held_copies(monkeypatch, _SHARED_GLOBAL, "wp_versioned")["get_value"]
    loaded = _helper_send(monkeypatch, get_value, {"wp_versioned": "v1"})
    loaded_source.set_coordinator(None)

    again = pickle.loads(reduction.ForkingPickler.dumps(loaded))

    assert again.__globals__ is loaded.__globals__, "it should load into the namespace it came with"


def _helper_count_dict_read(reads: list[str], module: types.ModuleType) -> NoReturn:
    """A ``__dict__`` read of ``module`` that counts itself in ``reads``, then raises
    (``_helper_fail_to_load``), as a lazy module's can where its load fails."""
    reads.append(module.__name__)
    _helper_fail_to_load(module)


def _helper_make_dict_read_raise(module: types.ModuleType, reads: list[str]) -> None:
    """Make ``module`` an instance of a ``ModuleType`` subclass, as a pool's task can set its
    ``__class__``, whose ``__dict__`` read counts itself in ``reads``, then raises
    (``_helper_count_dict_read``). An attribute of the module still reads through the module's
    own dictionary."""
    read_dict = property(functools.partial(_helper_count_dict_read, reads))
    module.__class__ = type("Hostile", (types.ModuleType,), {"__dict__": read_dict})


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_function_goes_on_with_its_version_beside_a_kept_module_whose_dict_read_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool's ``spawn`` or ``forkserver`` child keeps the one module of each version it loads
    (``executor_core._MODULES``), which a task it ran can make an instance of a ``ModuleType``
    subclass whose ``__dict__`` read raises: a function that the child loaded still goes on with
    the version it came with when the child sends it, as a task's result, so it loads into the
    namespace it loaded into before, and nothing reads that module's ``__dict__``."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    get_value = _helper_held_copies(monkeypatch, _SHARED_GLOBAL, "wp_versioned")["get_value"]
    kept = _helper_send(monkeypatch, shared, {"wp_shared": "v1"})
    loaded = _helper_send(monkeypatch, get_value, {"wp_versioned": "v1"})
    reads = list[str]()
    _helper_make_dict_read_raise(kept, reads)

    again = pickle.loads(reduction.ForkingPickler.dumps(loaded))

    assert again.__globals__ is loaded.__globals__, "it should load into the namespace it came with"
    assert kept.MODEL == 0, "the module should still read its own values"
    assert reads == [], "nothing should read the kept module's __dict__"


def _helper_no_job(monkeypatch: pytest.MonkeyPatch) -> contextlib.AbstractContextManager[None]:
    """No job, as in a pool's ``spawn`` or ``forkserver`` child, which runs none."""
    return contextlib.nullcontext()


def _helper_job_of_a_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> contextlib.AbstractContextManager[None]:
    """A job whose stage function is a copy of a project function, as a worker runs one
    (``executor_core._job_scope``)."""
    stage = _helper_held_copies(monkeypatch, "def run():\n    return 1\n", "wp_stage")
    return executor_core._job_scope({"func": stage["run"]})


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    ("scope", "in_worker"),
    [
        pytest.param(_helper_no_job, False, id="kept-by-a-pool-child"),
        pytest.param(_helper_job_of_a_stage, True, id="made-for-a-job"),
    ],
)
def test_a_module_whose_dict_read_raises_takes_what_its_version_loads_next(
    monkeypatch: pytest.MonkeyPatch,
    scope: Callable[[pytest.MonkeyPatch], contextlib.AbstractContextManager[None]],
    in_worker: bool,
) -> None:
    """A module of a version that a pool's ``spawn`` or ``forkserver`` child keeps
    (``executor_core._MODULES``), or that a worker made for its job, loads back to the task or the
    stage, which can make it an instance of a ``ModuleType`` subclass whose ``__dict__`` read
    raises (``_helper_make_dict_read_raise``): that module of the version and a function of the
    version, sent again in one message, load as the same module and into its dictionary, so each
    reads the value the task set, and nothing reads the module's ``__dict__``."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    records = {"wp_shared": "v1"}
    reads = list[str]()
    with scope(monkeypatch):
        module = _helper_send(monkeypatch, shared, records, in_worker=in_worker)
        _helper_make_dict_read_raise(module, reads)
        module.MODEL = 3

        loaded_module, get_model = _helper_send(
            monkeypatch, (shared, shared.get_model), records, in_worker=in_worker
        )

        assert get_model() == 3, "the function should read the value the task set"

    assert loaded_module is module, "the module should load as the same module"
    assert module.MODEL == 3, "the module should keep the value the task set"
    assert reads == [], "nothing should read the module's __dict__"


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    "records",
    [
        pytest.param({"wp_shared": "v1"}, id="functions-without-a-version"),
        pytest.param({"wp_shared": "v1", "wp_pipe": "v1"}, id="functions-with-a-version"),
    ],
)
def test_a_module_global_an_initializer_sets_is_the_one_its_tasks_read(
    monkeypatch: pytest.MonkeyPatch, records: dict[str, str]
) -> None:
    """An initializer and a task, sent apart, whose globals hold a copy of a project module read
    one module in the loading process, the one that module's version has: a global the
    initializer sets on it before the task loads, as a pool's child runs its initializer before it
    loads its first task, is the one the task reads, though the task carries the module again with
    the sender's value of that global, and even where the two functions have no version, as the
    functions of a module the coordinator holds no record for have none, and so load into two
    namespaces."""
    pipe = _helper_held_copies(monkeypatch, _PIPE_MODULE, "wp_pipe")
    pipe["wp_shared"] = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")

    init = _helper_send(monkeypatch, pipe["init"], records)
    init(5)
    read = _helper_send(monkeypatch, pipe["read"], records)

    assert read() == 5, "the task should read the module global the initializer set"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_project_module_loads_as_the_one_module_of_its_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a project module, sent twice, loads as one module, whose dictionary is the
    namespace that a function of the module, sent apart, loads into."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    records = {"wp_shared": "v1"}

    first = _helper_send(monkeypatch, shared, records)
    second = _helper_send(monkeypatch, shared, records)
    get_model = _helper_send(monkeypatch, shared.get_model, records)

    assert second is first, "both loads should give the one module of the version"
    assert get_model.__globals__ is first.__dict__, "its function should load into the module"


# A task that reads `wp_shared`'s model through the module's function, then through the module,
# which its globals hold as `get_model` and `wp_shared`: cloudpickle pickles a function's globals
# in the order its code names them, so the function loads first.
_FUNCTION_FIRST_TASK = """\
def task():
    return get_model(), wp_shared.MODEL
"""


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_project_module_a_task_holds_after_its_function_loads_with_its_own_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task whose globals hold a copy of a project module and a copy of its function, which
    arrived on the module's dictionary, and whose code names the function first, loads the
    function first, which adds the globals it carries, the module's values, to their version's
    namespace before the module loads: the module then sets only the names that namespace lacks,
    and both read the module's value."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    vars(shared)["MODEL"] = 5
    assert shared.get_model() == 5, "the copy and its function should arrive on one dictionary"
    copies = _helper_held_copies(monkeypatch, _FUNCTION_FIRST_TASK, "wp_task")
    copies.update(get_model=shared.get_model, wp_shared=shared)

    task = _helper_send(monkeypatch, copies["task"], {"wp_shared": "v1"})

    assert task() == (5, 5), "the function and the module should read the module's own value"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_project_module_sent_after_its_function_in_one_message_loads_with_its_own_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a project function and a copy of its module, which arrived on one dictionary,
    sent in one message, as a pool sends a task and its arguments, go by value as two objects
    that load one after the other, the function first: the function adds the module's value it
    carries to their version's namespace, the module then sets only the names that namespace
    lacks, and both read the module's value."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    vars(shared)["MODEL"] = 5
    assert shared.get_model() == 5, "the copy and its function should arrive on one dictionary"

    get_model, loaded = _helper_send(monkeypatch, (shared.get_model, shared), {"wp_shared": "v1"})

    assert loaded.MODEL == 5, "the module should load with its own value"
    assert get_model() == 5, "the function should read the module's value"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_project_module_keeps_its_globals_while_a_module_it_holds_loads_inside_its_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a project module that holds a copy of another, sent twice, loads as the one
    module of its version both times and keeps a global set on it since the first load, though
    the inner module loads inside each load; the module it holds is the one module of the inner
    module's version."""
    inner = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_inner")
    outer = _helper_held_module(monkeypatch, "STATE = 0\n", "wp_outer")
    vars(outer)["wp_inner"] = inner
    records = {"wp_inner": "v1", "wp_outer": "v1"}

    first = _helper_send(monkeypatch, outer, records)
    held_after_first = first.wp_inner
    kept_inner = _helper_send(monkeypatch, inner, records)
    first.STATE = 5
    second = _helper_send(monkeypatch, outer, records)

    assert held_after_first is kept_inner, "the first load should hold the one inner module"
    assert second is first, "both loads should give the one module of the version"
    assert second.STATE == 5, "a global set on the module since the first load should stay"
    assert second.wp_inner is kept_inner, "the second load should keep the module it held"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_module_goes_on_with_the_version_it_loaded_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module that a pool's ``spawn`` or ``forkserver`` child loaded, which holds no coordinator
    records, goes on with the version it came with when the child sends it to a pool of its own, so
    it loads as itself."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    loaded = _helper_send(monkeypatch, shared, {"wp_shared": "v1"})
    loaded_source.set_coordinator(None)

    again = pickle.loads(reduction.ForkingPickler.dumps(loaded))

    assert again is loaded, "it should load as the module it came as"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_module_the_sender_has_no_record_of_loads_as_a_new_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the sender holds no coordinator record for a module, each load of a copy of it gives
    a new module, as it does from cloudpickle."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")

    first = _helper_send(monkeypatch, shared, {})
    second = _helper_send(monkeypatch, shared, {})

    assert first is not second, "each load should give its own module"


# Another module of `wp_shared`'s name, whose code and value differ from the copy's: the module a
# worker's `sys.modules` holds where something in the worker imported `wp_shared` by name, as a
# stage body's `import` does, beside the copy the worker holds.
_OTHER_SHARED_MODULE = """\
MODEL = -1


def get_model():
    return -1
"""


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_project_module_goes_by_value_while_sys_modules_holds_another_of_its_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 28: where ``sys.modules`` holds a module of a project module's name that is not the
    worker's copy, the copy, then a function of the copy, sent to a loading process, load with the
    copy's code and values, never as the other module, and the function loads into the module's
    dictionary: an initializer that sets a global through the module and a task of the module that
    reads it share it, and the loading process never imports the module from its file."""
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    vars(shared)["MODEL"] = 5
    other = _helper_imported_module(monkeypatch, _OTHER_SHARED_MODULE, "wp_shared")
    records = {"wp_shared": "v1"}

    loaded = _helper_send(monkeypatch, shared, records)
    get_model = _helper_send(monkeypatch, shared.get_model, records)

    assert loaded is not other, "the copy should not load as the module sys.modules holds"
    assert loaded.MODEL == 5, "the module should load with the copy's value"
    assert get_model.__globals__ is loaded.__dict__, "its function should load into the module"
    assert get_model() == 5, "its function should run the copy's code over the copy's value"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_project_module_a_pool_returns_loads_as_the_jobs_own_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 31: in a worker, during a job whose code holds a copy of a project module, a copy of
    that module that a pool's child sends back, with the child's value of a global, loads as the
    job's own copy, which keeps the value the job set; once the job ends, the worker holds
    nothing of the job, so the job's copy goes once the job's code goes."""
    pipe = _helper_held_copies(monkeypatch, _PIPE_MODULE, "wp_pipe")
    pipe["wp_shared"] = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    sent = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    vars(sent)["MODEL"] = 9

    with executor_core._job_scope({"func": pipe["init"]}):
        pipe["init"](5)
        loaded = _helper_send(monkeypatch, sent, {"wp_shared": "v1"}, in_worker=True)

    assert loaded is pipe["wp_shared"], "the module should load as the job's own copy"
    assert loaded.MODEL == 5, "the job's copy should keep the value the job set"
    job_copy = weakref.ref(loaded)
    del pipe, loaded
    gc.collect()
    assert job_copy() is None, "the worker should hold nothing of the job once it ends"


# A project module, one of whose functions reads a global that the others do not read.
_JOB_GLOBALS = """\
VALUE = 0
EXTRA = "sent"


def set_value(value):
    global VALUE
    VALUE = value


def get_value():
    return VALUE


def get_both():
    return VALUE, EXTRA
"""


def _helper_job_function(monkeypatch: pytest.MonkeyPatch, name: str) -> Any:
    """A copy of function ``name`` of module ``wp_job`` run from ``_JOB_GLOBALS``, as a worker
    holds a job's code: pickled with ``executor_core.Pickler``, as loky sends a call
    (``_helper_sent_by_the_coordinator``), its globals are the dictionary of the module made at
    load for its module's, on which a copy of that module sent in the same call would arrive too,
    and they hold only the globals its code reads."""
    with _helper_project_module(monkeypatch, _JOB_GLOBALS, "wp_job") as module:
        return _helper_sent_by_the_coordinator(getattr(module, name))


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_function_a_pool_returns_loads_into_the_globals_of_the_jobs_own_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 30: in a worker, during a job whose stage function is a copy of a project module's
    function, a function of that module's version that a pool's child sends back loads into the
    stage function's own globals: it reads the value the job set, not the one it carried, and adds
    to them only the global they lacked."""
    stage = _helper_job_function(monkeypatch, "set_value")
    sent = _helper_held_copies(monkeypatch, _JOB_GLOBALS, "wp_job")
    sent["VALUE"] = 3
    held = set(stage.__globals__)

    with executor_core._job_scope({"func": stage}):
        stage(7)
        get_both = _helper_send(monkeypatch, sent["get_both"], {"wp_job": "v1"}, in_worker=True)

    assert get_both.__globals__ is stage.__globals__, "it should load into the stage's globals"
    assert get_both() == (7, "sent"), "it should read the job's value and the global it added"
    assert set(stage.__globals__) - held == {"EXTRA"}, "it should add only the global they lacked"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_the_next_job_on_a_worker_loads_into_its_own_globals_with_nothing_of_the_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 29: after one job ends, the next job on the same worker, whose stage function is
    another copy of the same function, loads a function of the same version into that stage
    function's own globals, which read the value the next job set and hold nothing that the first
    job's loads added."""
    first = _helper_job_function(monkeypatch, "set_value")
    second = _helper_job_function(monkeypatch, "set_value")
    sent = _helper_held_copies(monkeypatch, _JOB_GLOBALS, "wp_job")
    records = {"wp_job": "v1"}

    with executor_core._job_scope({"func": first}):
        first(2)
        first_get = _helper_send(monkeypatch, sent["get_both"], records, in_worker=True)
    with executor_core._job_scope({"func": second}):
        second(3)
        second_get = _helper_send(monkeypatch, sent["get_value"], records, in_worker=True)

    assert first_get() == (2, "sent"), "the first job's function should read the first job's value"
    assert second_get.__globals__ is second.__globals__, "it should load into the next stage's"
    assert second_get() == 3, "it should read the value the next job set"
    assert "EXTRA" not in second.__globals__, "nothing the first job's loads added should reach it"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_function_of_a_version_the_jobs_code_lacks_loads_into_a_namespace_made_for_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a worker, during a job whose code holds no function of a module version, the functions
    of that version that a pool's children send back load into one namespace made for the job, so
    a global one sets is the one the next reads; the job's end drops it, so the next job loads
    such a function into another, with the value the function carried."""
    stage = _helper_held_copies(monkeypatch, "def run():\n    return 1\n", "wp_stage")["run"]
    sent = _helper_held_copies(monkeypatch, _SHARED_GLOBAL, "wp_versioned")
    records = {"wp_versioned": "v1"}

    with executor_core._job_scope({"func": stage}):
        set_value = _helper_send(monkeypatch, sent["set_value"], records, in_worker=True)
        set_value(7)
        get_value = _helper_send(monkeypatch, sent["get_value"], records, in_worker=True)
    with executor_core._job_scope({"func": stage}):
        next_get_value = _helper_send(monkeypatch, sent["get_value"], records, in_worker=True)

    assert get_value.__globals__ is set_value.__globals__, "both should load into one namespace"
    assert get_value() == 7, "the second should read the global the first set"
    assert next_get_value.__globals__ is not get_value.__globals__, "the job's end should drop it"
    assert next_get_value() == 0, "the next job's function should read the value it carried"


def _helper_through_class(step: Callable[..., object]) -> type:
    """A class built at run time, which cloudpickle sends by value, whose method is ``step``."""
    return type("Holder", (), {"step": step})


def _helper_through_staticmethod(step: Callable[..., object]) -> object:
    return type("Holder", (), {"step": staticmethod(step)})


def _helper_through_classmethod(step: Callable[..., object]) -> object:
    return type("Holder", (), {"step": classmethod(step)})


def _helper_through_property(step: Callable[..., object]) -> object:
    return type("Holder", (), {"step": property(step)})


def _helper_through_base(step: Callable[..., object]) -> object:
    return type("Holder", (type("Base", (), {"step": step}),), {})


def _helper_through_bound_method(step: Callable[..., object]) -> object:
    return types.MethodType(step, object())


def _helper_through_closure(step: Callable[..., object]) -> object:
    """A function of this test module, whose globals the search does not enter, that holds
    ``step`` in its closure."""

    def run() -> object:
        return step()

    return run


def _helper_through_default(step: Callable[..., object]) -> object:
    """A function of this test module whose default is ``step``."""
    return types.FunctionType(_module_level_function.__code__, globals(), "run", (step,))


def _helper_through_wrapped(step: Callable[..., object]) -> object:
    """A function of this test module that ``functools.update_wrapper`` made a wrapper of
    ``step``."""
    wrapper = types.FunctionType(_module_level_function.__code__, globals())
    return functools.update_wrapper(wrapper, step)


def _helper_through_module_copy(step: Callable[..., object]) -> object:
    """A module that ``sys.modules`` does not hold, as a worker's copy of a project module."""
    module = types.ModuleType("wp_holder")
    vars(module)["step"] = step
    return module


def _helper_through_list(step: Callable[..., object]) -> object:
    return [step]


def _helper_through_tuple(step: Callable[..., object]) -> object:
    return (step,)


def _helper_through_set(step: Callable[..., object]) -> object:
    return {step}


def _helper_through_frozenset(step: Callable[..., object]) -> object:
    return frozenset({step})


def _helper_through_dict_value(step: Callable[..., object]) -> object:
    return {"step": step}


def _helper_through_dict_key(step: Callable[..., object]) -> object:
    return {step: "step"}


def _helper_through_partial(step: Callable[..., object]) -> object:
    return functools.partial(step)


def _helper_returns(value: object) -> object:
    """What the partial samples below wrap: a function of this test module, whose globals the
    search does not enter."""
    return value


def _helper_through_partial_argument(step: Callable[..., object]) -> object:
    return functools.partial(_helper_returns, step)


def _helper_through_partial_keyword(step: Callable[..., object]) -> object:
    return functools.partial(_helper_returns, value=step)


def _helper_through_instance(step: Callable[..., object]) -> object:
    """An instance of a class built at run time, which cloudpickle sends by value, whose
    ``__dict__`` holds ``step``."""
    holder = type("Holder", (), {})()
    vars(holder)["step"] = step
    return holder


def _helper_through_slot(step: Callable[..., object]) -> object:
    """An instance of a class defined in a function, which cloudpickle sends by value, whose
    slot holds ``step``."""

    @final
    class Holder:
        __slots__ = ("step",)

        def __init__(self, step: Callable[..., object]) -> None:
            self.step = step

    return Holder(step)


def _helper_through_class_of_an_instance(step: Callable[..., object]) -> object:
    """An instance of a class built at run time, which cloudpickle sends by value, whose class
    attribute is ``step`` (``_helper_through_class``)."""
    return _helper_through_class(step)()


def _helper_through_bound_object(step: Callable[..., object]) -> object:
    """A function of this test module bound to an instance whose ``__dict__`` holds ``step``."""
    return types.MethodType(_helper_returns, _helper_through_instance(step))


def _helper_fail_to_load(*_: object) -> NoReturn:
    """What a lazy proxy (``lazy_object_proxy.Proxy``) whose target fails to load does where its
    ``__class__`` is read, as ``isinstance`` reads it where the type does not match, its
    ``__dict__``, or any other attribute: it loads its target there. It takes whatever arguments
    the reader it stands for takes."""
    raise RuntimeError("the proxy's target failed to load")


def _helper_through_deque(step: Callable[..., object]) -> object:
    return collections.deque([step])


def _helper_through_sequence_subclass(step: Callable[..., object], *, base: type) -> object:
    """Store ``step`` in a container whose Python iterator must not run."""
    holder = type("Holder", (base,), {"__iter__": _helper_fail_to_load})
    return holder([step])


def _helper_dict_whose_readers_raise[K, V](entries: dict[K, V]) -> dict[K, V]:
    """A ``dict`` subclass holding ``entries`` whose Python readers (``values``, ``get``, ``keys``,
    ``items``, iteration and ``len``) raise (``_helper_fail_to_load``)."""
    readers = ("values", "get", "keys", "items", "__iter__", "__len__")
    holder = type("Holder", (dict,), dict.fromkeys(readers, _helper_fail_to_load))
    return holder(entries)


def _helper_through_dict_subclass(step: Callable[..., object], *, as_key: bool) -> object:
    """Store ``step`` in a dict whose Python readers must not run
    (``_helper_dict_whose_readers_raise``)."""
    entries: dict[object, object] = {step: "step"} if as_key else {"step": step}
    return _helper_dict_whose_readers_raise(entries)


def _helper_through_container_subclass_state(step: Callable[..., object], *, base: type) -> object:
    """Keep instance-state traversal for a by-value container subclass."""
    holder = type("Holder", (base,), {"__iter__": _helper_fail_to_load})(())
    vars(holder)["step"] = step
    return holder


def _helper_beside_an_object_whose_class_read_raises(step: Callable[..., object]) -> object:
    """A list that holds ``step`` beside a ``_ClassReadRaises``."""
    return [_ClassReadRaises(), step]


def _helper_beside_an_instance_whose_classes_keep_no_dict_descriptor(
    step: Callable[..., object],
) -> object:
    """A list that holds ``step`` beside an instance of a class built at run time, which
    cloudpickle sends by value, that gives its instances their ``__dict__`` and defines
    ``__dict__`` itself, a property that raises (``_helper_fail_to_load``): none of its classes
    keeps a C descriptor of that dictionary."""
    return [type("Proxy", (), {"__dict__": property(_helper_fail_to_load)})(), step]


def _helper_through_an_instance_whose_dict_property_raises(step: Callable[..., object]) -> object:
    """An instance of a class built at run time, which cloudpickle sends by value, whose
    ``__dict__`` property raises (``_helper_fail_to_load``), of a base built so too, which keeps
    the C descriptor of the instance's real ``__dict__``; that dictionary holds ``step``."""
    base = type("Base", (), {})
    proxy = type("Proxy", (base,), {"__dict__": property(_helper_fail_to_load)})()
    object.__setattr__(proxy, "step", step)
    return proxy


def _helper_through_an_instance_whose_later_base_keeps_its_dict_descriptor(
    step: Callable[..., object],
) -> object:
    """An instance of a class built at run time, which cloudpickle sends by value, whose
    ``__dict__`` property raises (``_helper_fail_to_load``), with a slot-only first base and a
    second base that keeps the C descriptor of its real ``__dict__``, which holds ``step``."""
    with_dict = type("A", (), {})
    without_dict = type("B", (), {"__slots__": ()})
    holder = type("C", (without_dict, with_dict), {"__dict__": property(_helper_fail_to_load)})()
    object.__setattr__(holder, "step", step)
    return holder


def _helper_through_an_instance_whose_metaclass_mro_read_raises(
    step: Callable[..., object],
) -> object:
    """An instance of a class built at run time, which cloudpickle sends by value, whose
    ``__dict__`` holds ``step``, and whose metaclass, built so too, has a ``__mro__`` property that
    raises (``_helper_fail_to_load``)."""
    meta = type("Meta", (type,), {"__mro__": property(_helper_fail_to_load)})
    holder = meta("Holder", (), {})()
    vars(holder)["step"] = step
    return holder


def _helper_through_an_instance_whose_dict_values_raise(step: Callable[..., object]) -> object:
    """An instance of a class built at run time, which cloudpickle sends by value, whose
    ``__dict__`` is a ``_helper_dict_whose_readers_raise`` that holds ``step``."""
    holder = type("Holder", (), {})()
    object.__setattr__(holder, "__dict__", _helper_dict_whose_readers_raise({"step": step}))
    return holder


def _helper_through_kwdefaults_whose_readers_raise(step: Callable[..., object]) -> object:
    """A function of this test module whose ``__kwdefaults__``, which a stage can set, is a
    ``_helper_dict_whose_readers_raise`` that holds ``step``."""
    holder = types.FunctionType(_module_level_function.__code__, globals(), "run")
    holder.__kwdefaults__ = _helper_dict_whose_readers_raise({"step": step})
    return holder


def _helper_through_attributes_whose_readers_raise(step: Callable[..., object]) -> object:
    """A function of this test module whose attribute dictionary, which a stage can set, is a
    ``_helper_dict_whose_readers_raise`` that holds ``step``."""
    holder = types.FunctionType(_module_level_function.__code__, globals(), "run")
    holder.__dict__ = _helper_dict_whose_readers_raise({"step": step})
    return holder


def _helper_through_globals_whose_readers_raise(step: Callable[..., object]) -> object:
    """A function built at run time, as a stage can build one, whose globals are a
    ``_helper_dict_whose_readers_raise`` that holds ``step``, of a module no process holds."""
    entries: dict[str, object] = {"__name__": "wp_built_at_run_time", "step": step}
    return types.FunctionType(
        _module_level_function.__code__, _helper_dict_whose_readers_raise(entries)
    )


def _helper_tuple_whose_readers_raise[T](items: Iterable[T]) -> tuple[T, ...]:
    """A ``tuple`` subclass holding ``items`` whose iteration and ``len`` raise
    (``_helper_fail_to_load``)."""
    readers: dict[str, object] = dict.fromkeys(("__iter__", "__len__"), _helper_fail_to_load)
    return type("Holder", (tuple,), readers)(items)


def _helper_through_defaults_whose_readers_raise(step: Callable[..., object]) -> object:
    """A function of this test module whose ``__defaults__``, which a stage can set, is a
    ``_helper_tuple_whose_readers_raise`` that holds ``step``."""
    defaults = _helper_tuple_whose_readers_raise((step,))
    return types.FunctionType(_module_level_function.__code__, globals(), "run", defaults)


def _helper_through_closure_whose_readers_raise(step: Callable[..., object]) -> object:
    """A function of this test module whose closure, which a stage gives
    ``types.FunctionType`` as it builds a function, is a ``_helper_tuple_whose_readers_raise``
    that holds the cell of ``step``."""

    def run() -> object:
        return step()

    cells = run.__closure__
    assert cells is not None, "run should close over step"
    closure = _helper_tuple_whose_readers_raise(cells)
    return types.FunctionType(run.__code__, globals(), "run", None, closure)


def _helper_through_bases_whose_readers_raise(step: Callable[..., object]) -> object:
    """A class sent by value whose ``__bases__``, which a stage gives ``type`` as it builds a
    class, is a ``_helper_tuple_whose_readers_raise`` that holds a class whose attribute is
    ``step``."""
    base = type("Base", (), {"step": step})
    return type("Holder", _helper_tuple_whose_readers_raise((base,)), {})


def _helper_getattribute_raising_for_dict_and_bases(cls: type, name: str) -> object:
    """A metaclass's ``__getattribute__`` that raises (``_helper_fail_to_load``) for ``__dict__``
    and ``__bases__``, the names ``vars(cls)`` and ``cls.__bases__`` read, and reads every other
    name as ``type`` does."""
    if name in {"__dict__", "__bases__"}:
        _helper_fail_to_load(cls)
    return type.__getattribute__(cls, name)


def _helper_through_a_class_whose_metaclass_reads_of_its_dict_and_bases_raise(
    step: Callable[..., object],
) -> object:
    """A class sent by value, whose base has the attribute ``step``, of a metaclass whose
    ``__getattribute__`` raises for ``__dict__`` and ``__bases__`` and reads every other name as
    ``type`` does (``_helper_getattribute_raising_for_dict_and_bases``)."""
    metaclass = type(
        "Meta", (type,), {"__getattribute__": _helper_getattribute_raising_for_dict_and_bases}
    )
    return metaclass("Holder", (type("Base", (), {"step": step}),), {})


def _helper_through_an_instance_whose_metaclass_hash_raises(step: Callable[..., object]) -> object:
    """An instance that holds ``step`` in its ``__dict__``, of a class sent by value whose
    metaclass's ``__hash__`` and ``__eq__`` raise (``_helper_fail_to_load``), as a set or a
    dictionary that holds the class calls them."""
    hooks: dict[str, object] = dict.fromkeys(("__hash__", "__eq__"), _helper_fail_to_load)
    holder = type("Meta", (type,), hooks)("Holder", (), {})()
    vars(holder)["step"] = step
    return holder


def _helper_through_globals_whose_name_is_a_str_whose_readers_raise(
    step: Callable[..., object],
) -> object:
    """A function built at run time, as a stage can build one, over globals that hold ``step``
    and whose ``__name__``, of a module no process holds, is a ``str`` subclass whose
    ``__hash__`` and ``__eq__`` raise (``_helper_fail_to_load``), as ``sys.modules.get`` calls
    them."""
    hooks: dict[str, object] = dict.fromkeys(("__hash__", "__eq__"), _helper_fail_to_load)
    name = type("Name", (str,), hooks)("wp_built_at_run_time")
    return types.FunctionType(_module_level_function.__code__, {"__name__": name, "step": step})


def _helper_through_a_class_whose_module_is_a_str_whose_ne_raises(
    step: Callable[..., object],
) -> object:
    """A class sent by value whose attribute is ``step`` and whose ``__module__``, of a module no
    process holds, is a ``str`` subclass whose ``__ne__`` raises (``_helper_fail_to_load``), as
    ``!=`` calls it."""
    module = type("Module", (str,), {"__ne__": _helper_fail_to_load})("wp_absent_module")
    return type("Holder", (), {"__module__": module, "step": step})


@final
class _StaticmethodWhoseAttributeReadsRaise(staticmethod):  # pyright: ignore[reportMissingTypeArgument] - not subscriptable at run time
    """A ``staticmethod`` whose every attribute read raises (``_helper_fail_to_load``)."""

    @override
    def __getattribute__(self, name: str) -> NoReturn:
        _helper_fail_to_load(self)


def _helper_through_a_staticmethod_whose_attribute_reads_raise(
    step: Callable[..., object],
) -> object:
    """A class built at run time, which cloudpickle sends by value, that holds a
    ``_StaticmethodWhoseAttributeReadsRaise`` of ``step``."""
    return type("Holder", (), {"step": _StaticmethodWhoseAttributeReadsRaise(step)})


@final
class _ClassmethodWhoseAttributeReadsRaise(classmethod):  # pyright: ignore[reportMissingTypeArgument] - not subscriptable at run time
    """A ``classmethod`` whose every attribute read raises (``_helper_fail_to_load``)."""

    @override
    def __getattribute__(self, name: str) -> NoReturn:
        _helper_fail_to_load(self)


def _helper_through_a_classmethod_whose_attribute_reads_raise(
    step: Callable[..., object],
) -> object:
    """A class built at run time, which cloudpickle sends by value, that holds a
    ``_ClassmethodWhoseAttributeReadsRaise`` of ``step``."""
    return type("Holder", (), {"step": _ClassmethodWhoseAttributeReadsRaise(step)})


@final
class _PropertyWhoseAttributeReadsRaise(property):
    """A ``property`` whose every attribute read raises (``_helper_fail_to_load``)."""

    @override
    def __getattribute__(self, name: str) -> NoReturn:
        _helper_fail_to_load(self)


def _helper_through_a_property_whose_attribute_reads_raise(step: Callable[..., object]) -> object:
    """A class built at run time, which cloudpickle sends by value, that holds a
    ``_PropertyWhoseAttributeReadsRaise`` whose getter is ``step``."""
    return type("Holder", (), {"step": _PropertyWhoseAttributeReadsRaise(step)})


@final
class _PartialWhoseAttributeReadsRaise(functools.partial[object]):
    """A ``functools.partial`` whose every attribute read raises (``_helper_fail_to_load``)."""

    @override
    def __getattribute__(self, name: str) -> NoReturn:
        _helper_fail_to_load(self)


def _helper_through_a_partial_whose_attribute_reads_raise(step: Callable[..., object]) -> object:
    """A ``_PartialWhoseAttributeReadsRaise`` of ``step``."""
    return _PartialWhoseAttributeReadsRaise(step)


@final
class _LoaderThatFails(importlib.abc.Loader):
    """The loader of a module whose code raises as it runs."""

    @override
    def exec_module(self, module: types.ModuleType) -> NoReturn:
        raise ImportError("the lazy module failed to load")


def _helper_lazy_module(name: str, held: dict[str, object]) -> types.ModuleType:
    """Module ``name``, holding ``held``, made lazy by ``importlib.util.LazyLoader`` over a
    ``_LoaderThatFails``: the first read of any attribute of it, its ``__dict__`` among them, runs
    its code, which raises; later reads find the module unloaded."""
    loader = importlib.util.LazyLoader(_LoaderThatFails())
    module = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(name, loader))
    vars(module).update(held)
    loader.exec_module(module)
    return module


def _helper_beside_a_lazy_module_that_fails_to_load(step: Callable[..., object]) -> object:
    """A list that holds ``step`` beside a lazy module that ``sys.modules`` does not hold and
    whose load raises (``_helper_lazy_module``)."""
    return [_helper_lazy_module("wp_lazy_fails", {}), step]


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    "hold",
    [
        pytest.param(_helper_through_class, id="class-method"),
        pytest.param(_helper_through_staticmethod, id="staticmethod"),
        pytest.param(_helper_through_classmethod, id="classmethod"),
        pytest.param(_helper_through_property, id="property"),
        pytest.param(_helper_through_base, id="base-class"),
        pytest.param(_helper_through_bound_method, id="bound-method"),
        pytest.param(_helper_through_closure, id="closure"),
        pytest.param(_helper_through_default, id="default"),
        pytest.param(_helper_through_wrapped, id="wrapped"),
        pytest.param(_helper_through_module_copy, id="module-copy"),
        pytest.param(_helper_through_list, id="list"),
        pytest.param(_helper_through_tuple, id="tuple"),
        pytest.param(_helper_through_set, id="set"),
        pytest.param(_helper_through_frozenset, id="frozenset"),
        pytest.param(_helper_through_dict_value, id="dict-value"),
        pytest.param(_helper_through_dict_key, id="dict-key"),
        pytest.param(_helper_through_deque, id="deque"),
        pytest.param(
            functools.partial(_helper_through_dict_subclass, as_key=False),
            id="dict-subclass-value",
        ),
        pytest.param(
            functools.partial(_helper_through_dict_subclass, as_key=True),
            id="dict-subclass-key",
        ),
        pytest.param(
            functools.partial(_helper_through_sequence_subclass, base=list),
            id="list-subclass",
        ),
        pytest.param(
            functools.partial(_helper_through_sequence_subclass, base=tuple),
            id="tuple-subclass",
        ),
        pytest.param(
            functools.partial(_helper_through_sequence_subclass, base=set),
            id="set-subclass",
        ),
        pytest.param(
            functools.partial(_helper_through_sequence_subclass, base=frozenset),
            id="frozenset-subclass",
        ),
        pytest.param(
            functools.partial(_helper_through_sequence_subclass, base=collections.deque),
            id="deque-subclass",
        ),
        pytest.param(
            functools.partial(_helper_through_container_subclass_state, base=dict),
            id="dict-subclass-state",
        ),
        pytest.param(
            functools.partial(_helper_through_container_subclass_state, base=list),
            id="list-subclass-state",
        ),
        pytest.param(
            functools.partial(_helper_through_container_subclass_state, base=tuple),
            id="tuple-subclass-state",
        ),
        pytest.param(
            functools.partial(_helper_through_container_subclass_state, base=set),
            id="set-subclass-state",
        ),
        pytest.param(
            functools.partial(_helper_through_container_subclass_state, base=frozenset),
            id="frozenset-subclass-state",
        ),
        pytest.param(
            functools.partial(_helper_through_container_subclass_state, base=collections.deque),
            id="deque-subclass-state",
        ),
        pytest.param(_helper_through_partial, id="partial"),
        pytest.param(_helper_through_partial_argument, id="partial-argument"),
        pytest.param(_helper_through_partial_keyword, id="partial-keyword"),
        pytest.param(_helper_through_instance, id="instance"),
        pytest.param(_helper_through_slot, id="slot"),
        pytest.param(_helper_through_class_of_an_instance, id="class-of-an-instance"),
        pytest.param(_helper_through_bound_object, id="bound-object"),
        pytest.param(
            _helper_beside_an_object_whose_class_read_raises,
            id="beside-an-object-whose-class-read-raises",
        ),
        pytest.param(
            _helper_through_an_instance_whose_dict_property_raises,
            id="instance-whose-dict-property-raises",
        ),
        pytest.param(
            _helper_through_an_instance_whose_later_base_keeps_its_dict_descriptor,
            id="instance-whose-later-base-keeps-its-dict-descriptor",
        ),
        pytest.param(
            _helper_beside_an_instance_whose_classes_keep_no_dict_descriptor,
            id="beside-an-instance-whose-classes-keep-no-dict-descriptor",
        ),
        pytest.param(
            _helper_through_an_instance_whose_dict_values_raise,
            id="instance-whose-dict-values-raise",
        ),
        pytest.param(
            _helper_through_an_instance_whose_metaclass_mro_read_raises,
            id="instance-whose-metaclass-mro-read-raises",
        ),
        pytest.param(
            _helper_through_a_partial_whose_attribute_reads_raise,
            id="partial-whose-attribute-reads-raise",
        ),
        pytest.param(
            _helper_through_a_staticmethod_whose_attribute_reads_raise,
            id="staticmethod-whose-attribute-reads-raise",
        ),
        pytest.param(
            _helper_through_a_classmethod_whose_attribute_reads_raise,
            id="classmethod-whose-attribute-reads-raise",
        ),
        pytest.param(
            _helper_through_a_property_whose_attribute_reads_raise,
            id="property-whose-attribute-reads-raise",
        ),
        pytest.param(
            _helper_beside_a_lazy_module_that_fails_to_load,
            id="beside-a-lazy-module-that-fails-to-load",
        ),
        pytest.param(
            _helper_through_kwdefaults_whose_readers_raise,
            id="kwdefaults-whose-readers-raise",
        ),
        pytest.param(
            _helper_through_attributes_whose_readers_raise,
            id="attributes-whose-readers-raise",
        ),
        pytest.param(
            _helper_through_globals_whose_readers_raise,
            id="globals-whose-readers-raise",
        ),
        pytest.param(
            _helper_through_defaults_whose_readers_raise,
            id="defaults-whose-readers-raise",
        ),
        pytest.param(_helper_through_closure_whose_readers_raise, id="closure-whose-readers-raise"),
        pytest.param(_helper_through_bases_whose_readers_raise, id="bases-whose-readers-raise"),
        pytest.param(
            _helper_through_a_class_whose_metaclass_reads_of_its_dict_and_bases_raise,
            id="class-whose-metaclass-reads-of-its-dict-and-bases-raise",
        ),
        pytest.param(
            _helper_through_an_instance_whose_metaclass_hash_raises,
            id="class-whose-metaclass-hash-raises",
        ),
        pytest.param(
            _helper_through_globals_whose_name_is_a_str_whose_readers_raise,
            id="globals-whose-name-is-a-str-whose-readers-raise",
        ),
        pytest.param(
            _helper_through_a_class_whose_module_is_a_str_whose_ne_raises,
            id="class-whose-module-is-a-str-whose-ne-raises",
        ),
    ],
)
def test_a_function_a_pool_returns_loads_into_the_globals_of_job_code_reached_any_way(
    monkeypatch: pytest.MonkeyPatch, hold: Callable[[Callable[..., object]], object]
) -> None:
    """During a job whose stage function reaches a copy of a function of a module version only
    through a class sent by value (a method, a static method, a class method, a property, a base),
    a bound method (its function or the object it is bound to), a closure, a default,
    ``__wrapped__``, a module copy, an item of a list, a tuple, a set, a frozenset or a dict (a
    value or a key), a ``functools.partial`` (its function, an argument or a keyword) or an
    instance of a class sent by value (its ``__dict__``, a slot or its class), a function of that
    version that a pool's child sends back loads into that copy's globals. It does so too for the
    objects here whose reads raise, as a lazy proxy's do when its target fails to load
    (``_helper_fail_to_load``), through a function whose defaults, keyword defaults, attributes
    or globals a stage set to a ``tuple`` or ``dict`` subclass whose own readers raise, and
    through state whose own reads would run code of a stage's (a closure or a class's bases that
    is a ``tuple`` subclass whose iteration and ``len`` raise, a class whose metaclass's
    ``__getattribute__`` raises for ``__dict__`` and ``__bases__``, an instance of a class whose
    metaclass's ``__hash__`` raises, globals whose ``__name__`` is a ``str`` subclass whose
    ``__hash__`` raises, or a class whose ``__module__`` is a ``str`` subclass whose ``__ne__``
    raises): the search avoids those reads by using object types, C descriptors, the base type's
    own methods and built-in operations, comparing names as exact strings and recording each
    class by its id, or leaving an object's state unread."""
    reached = _helper_job_function(monkeypatch, "get_value")
    stage = _helper_held_copies(monkeypatch, "def run():\n    return held\n", "wp_stage")
    stage["held"] = hold(reached)
    sent = _helper_held_copies(monkeypatch, _JOB_GLOBALS, "wp_job")

    with executor_core._job_scope({"func": stage["run"]}):
        loaded = _helper_send(monkeypatch, sent["get_both"], {"wp_job": "v1"}, in_worker=True)

    assert loaded.__globals__ is reached.__globals__, "it should load into the job's own globals"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_function_a_pool_returns_loads_into_the_globals_of_job_code_beside_the_stage_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During a job whose stage function holds nothing of a module version, a copy of a function
    of that version that another part of what the coordinator sent holds (here an instance of a
    class sent by value in the stage's params) is the job's own code too: a function of that
    version that a pool's child sends back loads into that copy's globals."""
    reached = _helper_job_function(monkeypatch, "get_value")
    run = _helper_held_copies(monkeypatch, "def run():\n    return 1\n", "wp_stage")["run"]
    sent = _helper_held_copies(monkeypatch, _JOB_GLOBALS, "wp_job")

    with executor_core._job_scope({"func": run, "params": _helper_through_instance(reached)}):
        loaded = _helper_send(monkeypatch, sent["get_both"], {"wp_job": "v1"}, in_worker=True)

    assert loaded.__globals__ is reached.__globals__, "it should load into the job's own globals"


def _helper_imported_holding(
    monkeypatch: pytest.MonkeyPatch, step: Callable[..., object]
) -> object:
    """A module that ``sys.modules`` holds by its name, holding ``step``."""
    module = _helper_imported_module(monkeypatch, "", "wp_imported")
    vars(module)["step"] = step
    return module


def _helper_imported_lazy_module_holding(
    monkeypatch: pytest.MonkeyPatch, step: Callable[..., object]
) -> object:
    """A lazy module that ``sys.modules`` holds by its name, holding ``step``, whose load raises
    (``_helper_lazy_module``)."""
    module = _helper_lazy_module("wp_lazy_fails", {"step": step})
    monkeypatch.setitem(sys.modules, "wp_lazy_fails", module)
    return module


def _helper_imported_class_holding(
    monkeypatch: pytest.MonkeyPatch, step: Callable[..., object]
) -> object:
    """A class that a module ``sys.modules`` holds by its name holds by its qualified name, which
    cloudpickle sends by reference, whose method is ``step``."""
    module = _helper_imported_module(monkeypatch, "class Holder:\n    pass\n", "wp_imported")
    vars(module)["Holder"].step = step
    return vars(module)["Holder"]


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    "hold",
    [
        pytest.param(_helper_imported_holding, id="imported-module"),
        pytest.param(_helper_imported_class_holding, id="imported-class"),
        pytest.param(_helper_imported_lazy_module_holding, id="imported-lazy-module"),
    ],
)
def test_the_search_of_a_jobs_code_enters_no_module_sys_modules_holds_by_its_name(
    monkeypatch: pytest.MonkeyPatch,
    hold: Callable[[pytest.MonkeyPatch, Callable[..., object]], object],
) -> None:
    """The search of a job's code enters neither a module ``sys.modules`` holds by its name nor the
    globals of a function of one, and follows no attribute of a class cloudpickle sends by
    reference: a copy of a function that the stage function reaches only through a module
    ``sys.modules`` holds by its name, a lazy one whose load raises among them, which the search
    does not load, or a class such a module holds, is not the job's own code, so a function of its
    version that a pool's child sends back loads into a namespace made for the job."""
    reached = _helper_job_function(monkeypatch, "get_value")
    stage = _helper_held_copies(monkeypatch, "def run():\n    return held\n", "wp_stage")
    stage["held"] = hold(monkeypatch, reached)
    sent = _helper_held_copies(monkeypatch, _JOB_GLOBALS, "wp_job")

    with executor_core._job_scope({"func": stage["run"]}):
        loaded = _helper_send(monkeypatch, sent["get_both"], {"wp_job": "v1"}, in_worker=True)

    assert loaded.__globals__ is not reached.__globals__, "it should load into a made namespace"
    assert loaded() == (0, "sent"), "it should read the values it carried"


def _helper_function_whose_globals_are_named(name: object) -> types.FunctionType:
    """A function of this test module's code whose globals' ``__name__``, the name of the module
    they are taken for, is ``name``."""
    return types.FunctionType(_module_level_function.__code__, {"__name__": name})


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_the_search_of_a_jobs_code_passes_globals_whose_name_is_an_object_whose_class_read_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search of a job's code tells whether a function's globals have a module version, and
    whether ``sys.modules`` holds them as a module's dictionary, by the type of their ``__name__``
    alone: beside a function whose globals' ``__name__`` is an object whose ``__class__`` read
    raises, which has neither, a copy of a function of a module version is still found, so a
    function of that version that a pool's child sends back loads into its globals, and nothing
    reads that object's ``__class__``."""
    name = _OneWhoseClassReadRaises()
    reached = _helper_job_function(monkeypatch, "get_value")
    stage = _helper_held_copies(monkeypatch, "def run():\n    return held\n", "wp_stage")
    stage["held"] = [_helper_function_whose_globals_are_named(name), reached]
    sent = _helper_held_copies(monkeypatch, _JOB_GLOBALS, "wp_job")

    with executor_core._job_scope({"func": stage["run"]}):
        loaded = _helper_send(monkeypatch, sent["get_both"], {"wp_job": "v1"}, in_worker=True)

    assert loaded.__globals__ is reached.__globals__, "it should load into the job's own globals"
    assert name.class_reads == 0, "nothing should read its __class__"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_worker_between_jobs_keeps_nothing_it_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """In a worker, a process that holds the coordinator's records, outside a job, each function
    and each module of a version that a pool's child sends back loads into a namespace and as a
    module of its own, which the worker keeps nowhere, as where the sender holds no record of the
    module: also after a job whose code held that version's function and module, whose end
    dropped them."""
    copies = _helper_held_copies(monkeypatch, _SHARED_GLOBAL, "wp_versioned")
    shared = _helper_held_module(monkeypatch, _SHARED_MODULE, "wp_shared")
    records = {"wp_versioned": "v1", "wp_shared": "v1"}
    with executor_core._job_scope({"func": copies["set_value"], "sent_submodules": (shared,)}):
        # A load during the job finds this version's function and module in the job's code.
        _helper_send(monkeypatch, (copies["get_value"], shared), records, in_worker=True)

    set_value = _helper_send(monkeypatch, copies["set_value"], records, in_worker=True)
    set_value(7)
    get_value = _helper_send(monkeypatch, copies["get_value"], records, in_worker=True)
    first = _helper_send(monkeypatch, shared, records, in_worker=True)
    second = _helper_send(monkeypatch, shared, records, in_worker=True)

    assert get_value.__globals__ is not set_value.__globals__, "each should get its own namespace"
    assert get_value() == 0, "the second should read the value it carried"
    assert first is not second, "each load should give its own module"


def test_cloudpickle_reduces_a_function_it_sends_by_value_in_the_form_pivot_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading a function into the namespace of its module's version reads the reduce value that
    cloudpickle's pickler gives a function it sends by value (its private
    ``_dynamic_function_reduce``): ``(make, (code, base_globals, name, argdefs, closure), state,
    None, None, set_state)``, where ``base_globals`` names the module and the second half of
    ``state`` holds the globals the function reads, so a cloudpickle release that changes that
    form fails here."""
    function = _helper_held_copies(monkeypatch, _SHARED_GLOBAL)["get_value"]
    pickler = cloudpickle.Pickler(io.BytesIO())

    reduced = cast("object", cloudpickle.Pickler._dynamic_function_reduce(pickler, function))

    parts = _tuple_items(reduced)
    assert len(parts) == 6, reduced
    make, args, state, listitems, dictitems, set_state = parts
    assert make is cloudpickle_module._make_function, make
    arguments = _tuple_items(args)
    assert len(arguments) == 5, args
    code, base_globals, *_ = arguments
    assert code is function.__code__, code
    assert isinstance(base_globals, dict) and base_globals["__name__"] == "wp_project", args
    halves = _tuple_items(state)
    assert len(halves) == 2, state
    _, slot_state = halves
    assert isinstance(slot_state, dict) and slot_state["__globals__"] == {"VALUE": 0}, state
    assert listitems is None and dictitems is None, reduced
    assert set_state is cloudpickle_module._function_setstate, set_state


def _tuple_items(value: object) -> tuple[object, ...]:
    """``value``'s items where it is a tuple, else none."""
    return cast("tuple[object, ...]", value) if isinstance(value, tuple) else ()


# A module a test owns, run afresh for each test, so no test loads a class another test's load
# left in cloudpickle's class tracker: a global, functions that read and set it, and a class whose
# method reads it.
_LIMITS_MODULE = """\
LIMIT = 10


def limit():
    return LIMIT


def set_limit(value):
    global LIMIT
    LIMIT = value


class Box:
    def get(self):
        return LIMIT
"""


@contextlib.contextmanager
def _helper_project_module(
    monkeypatch: pytest.MonkeyPatch, source: str, name: str
) -> Generator[types.ModuleType]:
    """Module ``name`` run from ``source``, which ``sys.modules`` holds and which is registered by
    value until the block ends, as the coordinator holds a module of the project while discovery
    has registered it (``discovery._track_root_modules``)."""
    module = _helper_imported_module(monkeypatch, source, name)
    cloudpickle.register_pickle_by_value(module)
    try:
        yield module
    finally:
        cloudpickle.unregister_pickle_by_value(module)


def _helper_run_time_module(source: str, name: str) -> types.ModuleType:
    """Module ``name`` run from ``source``, which ``sys.modules`` does not hold, as a stage's code
    makes a module at run time (``types.ModuleType``)."""
    module = types.ModuleType(name)
    exec(source, vars(module))  # noqa: S102 - a module made in the test
    return module


def _helper_sent_by_the_coordinator(obj: object) -> Any:
    """``obj`` pickled with ``executor_core.Pickler``, as loky pickles a stage's call for a worker,
    and loaded with ``pickle.loads``, as the worker loads the call."""
    buffer = io.BytesIO()
    executor_core.Pickler(buffer).dump(obj)
    return pickle.loads(buffer.getvalue())


def _helper_assert_on_one_dictionary(module: Any, limit: Callable[[], int]) -> None:
    """``module``, loaded from ``_LIMITS_MODULE``, and ``limit``, its function loaded in the same
    pickle, have one dictionary: the module's is the function's globals and the globals of its
    class's method, so a value set through the module is the one its functions read, and one its
    function sets is the one the module holds."""
    assert limit.__globals__ is vars(module), "the function should load on the module's dictionary"
    assert module.Box.get.__globals__ is vars(module), "its class's method should load on it too"
    module.LIMIT = 2
    assert (limit(), module.Box().get()) == (2, 2), "its functions should read the module's value"
    module.set_limit(3)
    assert module.LIMIT == 3, "the module should hold the value its function set"


# The two orders in which one pickle can reach a module and its function.
_MODULE_AND_FUNCTION_ORDERS = [
    pytest.param(("module", "function"), id="module-first"),
    pytest.param(("function", "module"), id="function-first"),
]


@pytest.mark.parametrize("order", _MODULE_AND_FUNCTION_ORDERS)
def test_the_coordinator_sends_a_module_and_its_functions_on_one_dictionary(
    monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]
) -> None:
    """A module of the project and its function, which the coordinator sends in one call in either
    order, load on one dictionary (``_helper_assert_on_one_dictionary``). In this process the
    module's class loads as the class the sender holds (``_make_class_once``), with the loaded
    method set on it."""
    with _helper_project_module(monkeypatch, _LIMITS_MODULE, "wp_one_dictionary") as module:
        parts = {"module": module, "function": module.limit}
        loaded = _helper_sent_by_the_coordinator({name: parts[name] for name in order})

    assert loaded["module"].Box is module.Box, "the class should load as the sender's"
    _helper_assert_on_one_dictionary(loaded["module"], loaded["function"])


@pytest.mark.parametrize("order", _MODULE_AND_FUNCTION_ORDERS)
def test_a_module_made_at_run_time_and_its_function_load_on_one_dictionary(
    order: tuple[str, str],
) -> None:
    """A module a stage made at run time, which ``sys.modules`` does not hold, and its function,
    which the coordinator sends in one call in either order, load on one dictionary
    (``_helper_assert_on_one_dictionary``)."""
    module = _helper_run_time_module(_LIMITS_MODULE, "wp_made_at_run_time")
    parts = {"module": module, "function": module.limit}

    loaded = _helper_sent_by_the_coordinator({name: parts[name] for name in order})

    _helper_assert_on_one_dictionary(loaded["module"], loaded["function"])


# A module of the project whose function reads one global and not the lock the module also holds,
# which cloudpickle cannot pickle; it holds the four module attributes cloudpickle sends with a
# function.
_HOLDS_A_LOCK = """\
import threading

__file__ = "wp_holds_a_lock.py"
__path__ = []
LOCK = threading.Lock()
VALUE = 3


def get_value():
    return VALUE
"""


def test_a_function_sent_without_its_module_carries_only_the_globals_it_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A function of a module of the project, which the coordinator sends without the module,
    carries only the globals its code reads and the module attributes cloudpickle sends with a
    function (``__package__``, ``__name__``, ``__path__``, ``__file__``), beside the
    ``__builtins__`` each function gets as it loads: nothing else of its module, so a lock the
    module holds and the function does not read leaves it free to load and run."""
    with _helper_project_module(monkeypatch, _HOLDS_A_LOCK, "wp_holds_a_lock") as module:
        get_value = _helper_sent_by_the_coordinator(module.get_value)

    assert get_value() == 3, "the function should load and run"
    assert set(get_value.__globals__) - {"__builtins__"} == {
        "__package__",
        "__name__",
        "__path__",
        "__file__",
        "VALUE",
    }, get_value.__globals__


def test_a_function_whose_globals_name_is_not_a_string_loads() -> None:
    """A function whose globals' ``__name__`` is not a ``str``, as a stage can build one, which
    cloudpickle sends by value, loads from the coordinator's pickle with that name and runs."""
    loaded = _helper_sent_by_the_coordinator(_helper_function_whose_globals_are_named(5))

    assert loaded(4) == 8, "the function should load and run"
    assert loaded.__globals__["__name__"] == 5, loaded.__globals__


# The rule below runs on a module of one global and its function, held four ways.
_BY_VALUE_RULE_MODULE = """\
VALUE = 1


def get_value():
    return VALUE
"""


def _helper_registered_rule_module(
    monkeypatch: pytest.MonkeyPatch,
) -> contextlib.AbstractContextManager[types.ModuleType]:
    """A module that ``sys.modules`` holds and that is registered by value, as a module of the
    project (``_helper_project_module``)."""
    return _helper_project_module(monkeypatch, _BY_VALUE_RULE_MODULE, "wp_by_value_rule")


def _helper_imported_rule_module(
    monkeypatch: pytest.MonkeyPatch,
) -> contextlib.AbstractContextManager[types.ModuleType]:
    """A module that ``sys.modules`` holds and that is not registered by value, as a library."""
    module = _helper_imported_module(monkeypatch, _BY_VALUE_RULE_MODULE, "wp_by_value_rule")
    return contextlib.nullcontext(module)


def _helper_run_time_rule_module(
    monkeypatch: pytest.MonkeyPatch,
) -> contextlib.AbstractContextManager[types.ModuleType]:
    """A module that ``sys.modules`` does not hold (``_helper_run_time_module``)."""
    return contextlib.nullcontext(
        _helper_run_time_module(_BY_VALUE_RULE_MODULE, "wp_by_value_rule")
    )


@contextlib.contextmanager
def _helper_submodule_rule_module(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[types.ModuleType]:
    """A module that ``sys.modules`` holds and that is not registered by value, of a package that
    it holds and that is registered by value until the block ends: cloudpickle's rule walks up to
    the package (its private ``_is_registered_pickle_by_value``)."""
    package = _helper_imported_module(monkeypatch, "__path__ = []\n", "wp_by_value_rule_package")
    module = _helper_imported_module(
        monkeypatch, _BY_VALUE_RULE_MODULE, "wp_by_value_rule_package.wp_by_value_rule"
    )
    cloudpickle.register_pickle_by_value(package)
    try:
        yield module
    finally:
        cloudpickle.unregister_pickle_by_value(package)


@pytest.mark.parametrize(
    "held",
    [
        pytest.param(_helper_registered_rule_module, id="registered-and-imported"),
        pytest.param(_helper_imported_rule_module, id="imported"),
        pytest.param(_helper_run_time_rule_module, id="not-imported"),
        pytest.param(_helper_submodule_rule_module, id="submodule-of-a-registered-package"),
    ],
)
def test_pivot_sends_a_module_by_value_where_cloudpickle_does(
    monkeypatch: pytest.MonkeyPatch,
    held: Callable[[pytest.MonkeyPatch], contextlib.AbstractContextManager[types.ModuleType]],
) -> None:
    """The coordinator's pickler sends a module by value, which loads as another module, exactly
    where cloudpickle's own rule (its private ``_should_pickle_by_reference``) sends it by value:
    for a module registered by value that ``sys.modules`` holds, one not registered that it holds,
    one it does not hold, and one not registered that it holds whose package is registered by
    value. A module it sends by reference loads as the one ``sys.modules`` holds. Either way the
    module and its function, sent in one pickle, load on one dictionary. So a cloudpickle release
    that changes that rule for any of these four modules fails here, and so does a Pivot rule that
    misses a module cloudpickle sends by value: Pivot then leaves the module to cloudpickle's
    reduce, which sends it by value on a dictionary of its own."""
    with held(monkeypatch) as module:
        cloudpickle_by_value = not cloudpickle_module._should_pickle_by_reference(module)  # pyright: ignore[reportAttributeAccessIssue] - typings/cloudpickle declares only what executor.core reads
        loaded, get_value = _helper_sent_by_the_coordinator((module, module.get_value))

    assert (loaded is not module) == cloudpickle_by_value, (
        f"cloudpickle's rule sends it by value: {cloudpickle_by_value}; Pivot should agree"
    )
    assert get_value.__globals__ is vars(loaded), (
        "the module and its function should load on one dictionary"
    )


def _helper_reduce_of_another_form(
    _pickler: cloudpickle.Pickler, _func: types.FunctionType
) -> tuple[object, ...]:
    """A reduce of a function sent by value in another form than ``_FunctionReduce``, as a
    cloudpickle release could give: the value ``int(1)``."""
    return int, (1,)


def test_a_function_reduce_of_another_form_is_refused_with_the_supported_cloudpickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where cloudpickle's reduce of a function it sends by value (its private
    ``_dynamic_function_reduce``) takes a form Pivot does not read, the coordinator's pickle of the
    function raises ``pickle.PicklingError`` naming the installed cloudpickle and the range Pivot
    supports, so nothing reaches the worker."""
    function = _helper_run_time_module(_LIMITS_MODULE, "wp_another_form").limit
    monkeypatch.setattr(
        cloudpickle.Pickler, "_dynamic_function_reduce", _helper_reduce_of_another_form
    )

    with pytest.raises(pickle.PicklingError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(function)

    assert executor_core._SUPPORTED_CLOUDPICKLE in str(raised.value), raised.value
    assert f"cloudpickle {cloudpickle.__version__}" in str(raised.value), raised.value


# Class bodies in code sent by value. cloudpickle sends with a function only the globals that its
# code reads through `LOAD_GLOBAL`, `STORE_GLOBAL` or `DELETE_GLOBAL`, in its own code and in each
# code object nested in it (its private `_extract_code_globals`). A class body nested in a stage
# reads a global through `LOAD_NAME`, and an annotation scope inside the class (the value of a
# `type` alias, the `<generic parameters of m>` scope of a generic method, a `TypeVar` bound)
# through `LOAD_FROM_DICT_OR_GLOBALS`, so neither read reaches what cloudpickle sends. The rows
# below decide what the coordinator sends for such reads, judged by what a fresh interpreter,
# which holds none of the stage's code, makes of the stage.

# Loads the pickle at `sys.argv[1]` as `obj` and prints the outcome of the expression `sys.argv[2]`
# of it, each part on a line of its own: `ok` and the value's `repr`, or the name of the type and
# the message of the exception that the load or the expression raised.
_LOAD_AND_EVALUATE = """\
import pathlib
import pickle
import sys

try:
    obj = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes())
    result = eval(sys.argv[2])
except Exception as error:
    print(type(error).__name__, str(error), sep="\\n")
else:
    print("ok", repr(result), sep="\\n")
"""


def _helper_loaded_in_a_fresh_interpreter(
    tmp_path: pathlib.Path, obj: object, expression: str
) -> tuple[tuple[str, str], str]:
    """``obj`` pickled with ``executor_core.Pickler``, as the coordinator pickles a stage's call,
    and loaded as ``obj`` in a fresh interpreter (``_LOAD_AND_EVALUATE``), as a worker that holds
    none of its code loads it: the outcome of ``expression`` there, ``("ok", repr(value))`` or the
    exception's type name and message, beside the interpreter's error output."""
    buffer = io.BytesIO()
    executor_core.Pickler(buffer).dump(obj)
    payload = tmp_path / "sent.pickle"
    payload.write_bytes(buffer.getvalue())
    ran = subprocess.run(
        [sys.executable, "-c", _LOAD_AND_EVALUATE, str(payload), expression],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    kind, _, text = ran.stdout.removesuffix("\n").partition("\n")
    return (kind, text), ran.stderr


def _helper_stage_sent_alone(_monkeypatch: pytest.MonkeyPatch, source: str, name: str) -> object:
    """``stage`` of module ``name`` run from ``source``, which ``sys.modules`` does not hold, so
    the stage goes by value without its module (``_helper_run_time_module``). ``source`` is
    compiled without this file's ``from __future__ import annotations``, which ``exec`` of a
    string inherits, so its annotations are evaluated, as in a stage's module without it."""
    module = types.ModuleType(name)
    code = compile(source, name, "exec", dont_inherit=True)
    exec(code, vars(module))  # noqa: S102 - a module made in the test
    return module.stage


def _helper_call_of_held_copies(monkeypatch: pytest.MonkeyPatch, source: str, name: str) -> object:
    """``call`` of a copy of module ``name`` run from ``source`` (``_helper_held_copies``), which
    goes by value with the class ``Holder`` it reads and that class's methods."""
    return _helper_held_copies(monkeypatch, source, name)["call"]


# The module global a class body below reads: a value cloudpickle pickles, or a lock, which it
# cannot, so a stage whose class binds the name before its read loads only where the lock is not
# sent.
_SCALAR_LIMIT = "LIMIT = 4\n\n\n"
_LOCKED_LIMIT = "import threading\n\nLIMIT = threading.Lock()\n\n\n"

# A module iterable whose iterator forces alias ``A`` of the class body that iterates it: the
# body's frame holds the class namespace, so the alias is read before a later binding of the body.
_ALIAS_FORCER = """\
import sys


class Forcer:
    def __iter__(self):
        return iter([sys._getframe(1).f_locals["A"].__value__])


forcer = Forcer()


"""

# A key hashed as "x" whose comparison forces alias ``box[0]``: an annotation store of x runs code.
_ANNOTATION_KEY_FORCER = """\
box = []


class Key:
    def __hash__(self):
        return hash("x")

    def __eq__(self, other):
        box[0].__value__
        return False


key = Key()


"""

# The decision table: what sends a stage, its module's source, the expression of the loaded stage
# `obj` that a fresh interpreter evaluates, and the outcome there
# (`_helper_loaded_in_a_fresh_interpreter`).
_CLASS_BODY_READS = [
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        size = LIMIT

    return Cap.size
""",
        "obj()",
        ("ok", "4"),
        id="w1-class-attribute",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT

        def m[T](self, x: LIMIT):
            pass

    return Cap.A.__value__, Cap.m.__annotations__["x"]
""",
        "obj()",
        ("ok", "(4, 4)"),
        id="w2-alias-and-generic-method",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        size = LIMIT

    return Cap.size
""",
        "obj()",
        ("ok", "3"),
        id="w4-binding-before-the-read",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        type A = LIMIT

        def m[T](self, x: LIMIT):
            pass

    return Cap.A.__value__, Cap.m.__annotations__["x"]
""",
        "obj()",
        ("ok", "(3, 3)"),
        id="w4b-binding-before-the-annotation-scopes",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage(flag):
    class Cap:
        if flag:
            LIMIT = 3
        else:
            LIMIT = 5
        size = LIMIT

    return Cap.size
""",
        "(obj(True), obj(False))",
        ("ok", "(3, 5)"),
        id="w4c-binding-on-both-branches",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        try:
            1 / 0
        except ZeroDivisionError:
            size = LIMIT

    return Cap.size
""",
        "obj()",
        ("ok", "3"),
        id="w4d-binding-before-the-protected-block",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w4e-binding-after-a-lazy-alias",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        table = {"a": 1, "b": 2}
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-constant-key-dict",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        fields = ["a", "b"]
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-short-list",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        fields = ["a", "b", "c"]
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-constant-list",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT

        def method(self, *, k=1):
            return k

        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-keyword-only-default",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        x: int = 1
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-annotated-attribute",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        x: int = 1
        fields = [1, 2]
        table = {"a": 1, "b": 2}

        def method(self, *, k=1):
            return k

        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-common-class-body-shapes",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        class Inner[T]:
            pass

        type A = LIMIT
        x: int = 1
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w19-annotated-attribute-beside-a-nested-generic-class",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage(flag):
    class Cap:
        if flag:
            LIMIT = 3
        size = LIMIT

    return Cap.size
""",
        "(obj(True), obj(False))",
        ("ok", "(3, 4)"),
        id="w5-binding-on-one-branch",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        del LIMIT
        size = LIMIT

    return Cap.size
""",
        "obj()",
        ("ok", "4"),
        id="w5b-binding-deleted",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        def m[T](self, x: LIMIT):
            pass

        LIMIT = 3

    return Cap.m.__annotations__["x"]
""",
        "obj()",
        ("ok", "4"),
        id="w5d-binding-after-a-generic-method",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT
        early = A.__value__
        LIMIT = 3

    return Cap.early
""",
        "obj()",
        ("ok", "4"),
        id="w5e-alias-evaluated-before-the-binding",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ALIAS_FORCER
        + """\
def stage():
    class Cap:
        # Bound before the alias, so the load of it below is definitely bound and the LIST_EXTEND
        # is the only point between the alias and LIMIT = 3.
        it = forcer
        type A = LIMIT
        seen = [*it]
        LIMIT = 3

    return Cap.seen[0], Cap.A.__value__
""",
        "obj()",
        ("ok", "(4, 4)"),
        id="w5e-alias-forced-by-unpacking-into-a-list",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ALIAS_FORCER
        + """\
def stage(flag):
    class Cap:
        # Bound before the alias, so the load of it below is definitely bound and the LIST_EXTEND
        # is the only point between the alias and LIMIT = 3.
        it = forcer
        type A = LIMIT
        # The LIST_EXTEND after the constant tuple is also the jump target that brings it.
        seen = [*(it if flag is None else (1, 2, 3))]
        LIMIT = 3

    return Cap.seen[0], Cap.A.__value__
""",
        "obj(None)",
        ("ok", "(4, 4)"),
        id="w5e-alias-forced-by-unpacking-a-conditional-into-a-list",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        del LIMIT
        type A = LIMIT
        early = A.__value__
        LIMIT = 5

    return Cap.early
""",
        "obj()",
        ("ok", "4"),
        id="w5f-alias",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        del LIMIT

        def m[T](self, x: LIMIT):
            pass

        early = m.__annotations__["x"]
        LIMIT = 5

    return Cap.early
""",
        "obj()",
        ("ok", "4"),
        id="w5f-generic-method",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        try:
            1 / 0
            LIMIT = 3
        except ZeroDivisionError:
            size = LIMIT

    return Cap.size
""",
        "obj()",
        ("ok", "4"),
        id="w5g-binding-inside-the-protected-block",
    ),
    pytest.param(
        _helper_call_of_held_copies,
        _SCALAR_LIMIT
        + """\
class Holder:
    def use(self):
        class Cap:
            size = LIMIT

        return Cap.size


def call():
    return Holder().use()
""",
        "obj()",
        ("ok", "4"),
        id="w7b-method-of-a-class-sent-by-value",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        """\
def stage():
    class Cap:
        size = MISSING

    return Cap.size
""",
        "obj()",
        ("NameError", "name 'MISSING' is not defined"),
        id="w9-name-the-module-does-not-hold",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        type A = LIMIT

    del Cap.LIMIT
    return Cap.A.__value__
""",
        "obj()",
        ("NameError", "name 'LIMIT' is not defined"),
        id="w10-binding-deleted-after-the-class",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap:
        LIMIT = 3
        type A = LIMIT

    Cap.LIMIT = 9
    return Cap.A.__value__
""",
        "obj()",
        ("ok", "9"),
        id="w10b-binding-replaced-after-the-class",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Cap:
        type A = LIMIT

    Cap.LIMIT = 3
    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w10c-binding-set-after-the-class",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    box = []
    try:
        class Cap:
            LIMIT = 3
            type A = LIMIT
            box.append(A)
            del LIMIT
            del LIMIT
            LIMIT = 5
    except NameError:
        pass
    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w20-class-statement-ended-by-a-delete",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + "TRIGGER = 0\n\n\n"
        + """\
def stage():
    global TRIGGER
    del TRIGGER
    box = []
    try:
        class Cap:
            LIMIT = 3
            type A = LIMIT
            box.append(A)
            del LIMIT
            TRIGGER
            LIMIT = 5
    except NameError:
        pass
    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w20b-class-statement-ended-by-a-deleted-global",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ANNOTATION_KEY_FORCER
        + """\
def stage():
    class Cap:
        LIMIT = 3
        __annotations__[key] = 0
        type A = LIMIT
        box.append(A)
        del LIMIT
        x: int = 1
        LIMIT = 5

    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w21-annotation-store-after-the-body-stores-its-own-key",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ANNOTATION_KEY_FORCER
        + """\
def stage():
    class Cap:
        LIMIT = 3
        type B = __annotations__
        B.__value__[key] = 0
        type A = LIMIT
        box.append(A)
        del LIMIT
        x: int = 1
        LIMIT = 5

    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w21-annotation-store-after-an-alias-escapes-the-annotations",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ANNOTATION_KEY_FORCER
        + """\
def stage():
    class Cap:
        LIMIT = 3
        type B = __classdict__
        B.__value__["__annotations__"][key] = 0
        type A = LIMIT
        box.append(A)
        del LIMIT
        x: int = 1
        LIMIT = 5

    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w21b-annotation-store-after-an-alias-reaches-the-class-namespace",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ANNOTATION_KEY_FORCER
        + """\
def stage():
    class Cap:
        LIMIT = 3

        def escape():
            return __classdict__

        escape()["__annotations__"][key] = 0
        type A = LIMIT
        box.append(A)
        del LIMIT
        x: int = 1
        LIMIT = 5

    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w21b-annotation-store-after-a-method-reaches-the-class-namespace",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + _ANNOTATION_KEY_FORCER
        + """\
def stage():
    class Cap:
        LIMIT = 3

        class Inner:
            namespace = __classdict__

        Inner.namespace["__annotations__"][key] = 0
        type A = LIMIT
        box.append(A)
        del LIMIT
        x: int = 1
        LIMIT = 5

    return box[0].__value__
""",
        "obj()",
        ("ok", "4"),
        id="w21b-annotation-store-after-a-nested-class-reaches-the-class-namespace",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
class Base:
    pass


def stage():
    class Cap(Base):
        LIMIT = 3
        size = LIMIT
        type A = LIMIT

    return Cap.size, Cap.A.__value__
""",
        "obj()",
        ("ok", "(3, 3)"),
        id="w12-binding-proven-in-a-class-with-a-base",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def deco(cls):
    return cls


def stage():
    local = 7

    @deco
    class Cap:
        type A = LIMIT
        seen = local
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w14-decorated-plain-class-with-a-closure-read",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Cap[T]:
        type A = LIMIT
        LIMIT = 3

    return Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w14b-bare-generic-class-is-plain",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _LOCKED_LIMIT
        + """\
def stage():
    class Outer:
        class Cap[T]:
            type A = LIMIT
            LIMIT = 3

    return Outer.Cap.A.__value__
""",
        "obj()",
        ("ok", "3"),
        id="w14b-bare-generic-class-nested-in-a-plain-class-is-plain",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        _SCALAR_LIMIT
        + """\
def stage():
    class Namespace(dict):
        def __setitem__(self, key, value):
            if key == "LIMIT":
                return
            super().__setitem__(key, value)

    class Meta(type):
        @classmethod
        def __prepare__(mcls, name, bases):
            return Namespace()

    class Cap(metaclass=Meta):
        LIMIT = 3
        size = LIMIT

    return Cap.size
""",
        "obj()",
        ("NameError", "name 'LIMIT' is not defined"),
        id="w15-namespace-drops-a-body-binding",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        """\
def sum(values):
    return 4


def stage():
    class Cap:
        def sum(values):
            return 5

        type A = sum([1, 2])

    del Cap.sum
    return Cap.A.__value__
""",
        "obj()",
        ("ok", "4"),
        id="w17-builtin-named-global-after-a-deleted-class-binding",
    ),
    pytest.param(
        _helper_stage_sent_alone,
        """\
def sum(values):
    return 4


def stage():
    class Namespace(dict):
        def __setitem__(self, key, value):
            if key == "sum":
                return
            super().__setitem__(key, value)

    class Meta(type):
        @classmethod
        def __prepare__(mcls, name, bases):
            return Namespace()

    class Cap(metaclass=Meta):
        def sum(values):
            return 5

        size = sum([1, 2])

    return Cap.size
""",
        "obj()",
        ("ok", "4"),
        id="w17-builtin-named-global-after-a-dropped-class-binding",
    ),
]


@pytest.mark.parametrize(("sent", "source", "expression", "expected"), _CLASS_BODY_READS)
def test_a_class_body_in_code_sent_by_value_reads_its_globals_in_a_fresh_interpreter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    sent: Callable[[pytest.MonkeyPatch, str, str], object],
    source: str,
    expression: str,
    expected: tuple[str, str],
) -> None:
    """A class body in code the coordinator sends by value, and each annotation scope in that
    class, read in a fresh interpreter what they read where the stage was defined, except when a
    custom namespace drops a statically definite class binding. A binding of the class is honoured
    only where it definitely binds the name at the read, by definite assignment over the control
    flow of the class body; an exception handler is entered with what
    is bound at every instruction of its protected block that can raise. An annotation is read
    where it is evaluated: a generic method's annotations as the method is defined, a lazy alias's
    value at each later instruction of the class body that can run code and as the class
    completes, against the class dictionary the class statement leaves, which code after the class
    statement can still change (a ``del``, a new value). An instruction that can end the class
    statement by an exception is such a point too, as the stage can force an alias that escaped
    once the statement ends; an annotated attribute's store is not, while the class body leaves
    its ``__annotations__`` to the compiler. Everywhere else the module's value is
    sent, so a binding on one branch only, a deleted binding, and a binding inside the protected
    block or after the read leave the read the module's value, also in a method of a class sent
    by value; where the class binds the name at the read, a lock the module holds is not sent and
    the stage loads. A name the module's globals do not hold sends nothing: its read raises
    ``NameError`` as it does where the stage was defined, and so does the alias whose ``LIMIT``
    binding code after the class statement deleted, with no value put in its place."""
    found, stderr = _helper_loaded_in_a_fresh_interpreter(
        tmp_path, sent(monkeypatch, source, "wp_class_body"), expression
    )

    assert found == expected, stderr


@pytest.mark.parametrize(
    ("namespace_method", "class_body"),
    [
        pytest.param(
            """\
        def __setitem__(self, key, value):
            if key == "LIMIT":
                self["early"] = self["A"].__value__
            super().__setitem__(key, value)
""",
            """\
        type A = LIMIT
        LIMIT = 3
""",
            id="store-name",
        ),
        pytest.param(
            """\
        def __getitem__(self, key):
            if key == "trigger":
                self["early"] = self["A"].__value__
            return super().__getitem__(key)
""",
            """\
        trigger = 0
        type A = LIMIT
        read = trigger
        LIMIT = 3
""",
            id="load-name",
        ),
        pytest.param(
            """\
        def __delitem__(self, key):
            if key == "trigger":
                self["early"] = self["A"].__value__
            super().__delitem__(key)
""",
            """\
        trigger = 0
        type A = LIMIT
        del trigger
        LIMIT = 3
""",
            id="delete-name",
        ),
    ],
)
def test_a_class_namespace_operation_can_force_an_alias_before_a_later_binding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    namespace_method: str,
    class_body: str,
) -> None:
    """A custom class namespace can force an alias during a read, store or deletion."""
    source = (
        _SCALAR_LIMIT
        + f"""\
def stage():
    class Namespace(dict):
{namespace_method}
    class Meta(type):
        @classmethod
        def __prepare__(mcls, name, bases):
            return Namespace()

    class Cap(metaclass=Meta):
{class_body}
    return Cap.early
"""
    )
    stage = cast(
        "Callable[[], int]",
        _helper_stage_sent_alone(monkeypatch, source, "wp_namespace_forces_alias"),
    )
    assert stage() == 4, "the namespace forces the alias before LIMIT becomes class-local"

    found, stderr = _helper_loaded_in_a_fresh_interpreter(tmp_path, stage, "obj()")

    assert found == ("ok", "4"), stderr


@pytest.mark.parametrize(
    ("source", "binding"),
    [
        pytest.param(
            _LOCKED_LIMIT
            + """\
def stage():
    class Cap:
        type A = LIMIT

    Cap.LIMIT = 3
    return Cap.A.__value__
""",
            "'LIMIT'",
            id="w10c-binding-added-after-the-class-statement",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
class Base:
    pass


def stage():
    class Cap(Base):
        type A = LIMIT
        LIMIT = 3

    return Cap.A.__value__
""",
            "'LIMIT'",
            id="w13-alias-before-the-binding-in-a-class-with-a-base",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
class Base:
    pass


def stage():
    class Cap[T](Base):
        type A = LIMIT
        LIMIT = 3

    return Cap.A.__value__
""",
            "'LIMIT'",
            id="w13-alias-before-the-binding-in-a-generic-class-with-a-base",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
class Base:
    pass


def stage():
    class Outer:
        class Cap[T](Base):
            type A = LIMIT
            LIMIT = 3

    return Outer.Cap.A.__value__
""",
            "'LIMIT'",
            id="w13-alias-before-the-binding-in-a-nested-generic-class-with-a-base",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
def stage():
    class Meta(type):
        @classmethod
        def __prepare__(mcls, name, bases):
            return {"LIMIT": 3}

    class Cap(metaclass=Meta):
        size = LIMIT

    return Cap.size
""",
            "'LIMIT'",
            id="w16-name-only-the-metaclass-namespace-binds",
        ),
        pytest.param(
            """\
import threading

sum = threading.Lock()


def stage():
    class Cap:
        sum = 3
        size = sum

    return Cap.size
""",
            "'sum'",
            id="w17b-builtin-named-global-under-a-class-binding",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
def stage(flag=True):
    class Cap:
        if flag:
            LIMIT = 3
        if flag:
            size = LIMIT

    return Cap.size
""",
            "'LIMIT'",
            id="w18-binding-under-a-correlated-condition",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
def stage():
    class Cap:
        for _ in range(1):
            LIMIT = 3
        size = LIMIT

    return Cap.size
""",
            "'LIMIT'",
            id="w18-binding-only-inside-a-loop",
        ),
        pytest.param(
            _LOCKED_LIMIT
            + """\
def stage():
    class Cap:
        type A = LIMIT
        table = {"k": 1}
        LIMIT = 3

    return Cap.A.__value__
""",
            "'LIMIT'",
            id="w18-one-key-dict-display",
        ),
    ],
)
def test_the_accepted_class_scope_costs_refuse_the_module_lock_by_name(
    monkeypatch: pytest.MonkeyPatch, source: str, binding: str
) -> None:
    """Refusing each of these stages is an accepted compatibility cost of the class-statement
    analysis, not a corrected failure: plain Python runs it and returns 3. The refusal names the
    module value, so no stale output is reused.

    - W10c: the analysis does not see a binding added after the class statement, so it sends the
      module value. Binding ``LIMIT`` inside the class statement avoids it.
    - W13: in a class statement with a base, generic or not, a metaclass's namespace can run code
      at the alias's own store, before the body binds ``LIMIT``. Binding ``LIMIT`` before the
      alias avoids it. A bare generic class, whose only base is the compiler's, is plain (W14b).
    - W16: only the metaclass's ``__prepare__`` binds ``LIMIT``, which the analysis does not
      follow, so the body's read is a module read. Binding ``LIMIT`` in the body avoids it.
    - W17b: a module global that shares its name with a builtin is sent wherever a class scope
      reads that name, so a lost class binding never reads the builtin. Renaming the module
      global, or the class binding and its reads, to a name no builtin has avoids it.
    - W18: definite assignment does not follow correlated conditions or a binding made only in a
      loop body, so a read after either is a possible module read. An instruction not known to be
      code-free, such as a one-key dict display's ``BUILD_MAP``, is a point where an alias before
      the binding may be forced, so the alias's read is a possible module read too. Binding
      ``LIMIT`` unconditionally before the read, or before the alias, avoids it.
    """
    stage = cast(
        "Callable[[], int]", _helper_stage_sent_alone(monkeypatch, source, "wp_class_scope_cost")
    )
    assert stage() == 3, "plain Python runs the stage"

    assert _helper_dump_error(stage) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding=binding, kind="_thread.lock"),
    ), "the pickler should refuse the module lock by name, as it refuses a nested def's read"


def test_the_skipped_base_global_names_are_those_cloudpickle_carries() -> None:
    """A cloudpickle release that changes its base globals must fail this compatibility check."""
    code = _helper_run_time_module(
        "def stage():\n    return OTHER\n", "wp_base_globals"
    ).stage.__code__
    function = types.FunctionType(
        code,
        {"__package__": "p", "__name__": "n", "__path__": [], "__file__": "f", "OTHER": 1},
    )

    reduced = cloudpickle.Pickler(io.BytesIO())._dynamic_function_reduce(function)
    base_globals = cast("dict[str, object]", _tuple_items(reduced[1])[1])

    assert base_globals.keys() == executor_core._BASE_GLOBAL_NAMES, (
        "Pivot should skip only the module attributes cloudpickle's base_globals already carry"
    )


def _helper_reduced_globals(reduced: tuple[object, ...]) -> list[tuple[str, object]]:
    """The globals, in order, that a function's reduce (``_FunctionReduce``) sends with it: the
    ``__globals__`` entry of the second half of its state."""
    _, slot_state = cast("tuple[object, dict[str, dict[str, object]]]", reduced[2])
    return list(slot_state["__globals__"].items())


@pytest.mark.parametrize(
    ("source", "globals_sent", "expected"),
    [
        pytest.param(
            _SCALAR_LIMIT
            + """\
def stage():
    def inner():
        return LIMIT

    return inner()
""",
            [("LIMIT", 4)],
            "4",
            id="w3-nested-function",
        ),
        pytest.param(
            """\
ALPHA = 1
ZED = 26


def stage():
    def inner():
        return ZED, ALPHA

    return inner()
""",
            [("ZED", 26), ("ALPHA", 1)],
            "(26, 1)",
            id="w3-ordered-nested-globals",
        ),
        pytest.param(
            _SCALAR_LIMIT
            + """\
def stage():
    class Cap:
        x = 1

    return Cap.x
""",
            [],
            "1",
            id="w3b-class-body-reading-only-its-prologue",
        ),
        pytest.param(
            """\
def stage():
    class Cap:
        size = len("abc")

    return Cap.size
""",
            [],
            "3",
            id="w5c-builtin",
        ),
    ],
)
def test_the_pickler_sends_cloudpickles_globals_where_no_class_body_reads_another(
    tmp_path: pathlib.Path, source: str, globals_sent: list[tuple[str, object]], expected: str
) -> None:
    """Where no class body of a function sent by value reads a global beyond those cloudpickle
    sends (a nested function's read, a class body that reads only the ``__name__`` of its
    prologue, a builtin the module's globals do not hold), the coordinator's pickler sends exactly
    cloudpickle's globals, as an ordered list of names and values: unchanged names, values and
    order mean unchanged pickle bytes. It adds no duplicate of the module's metadata
    (``__name__`` is already in cloudpickle's ``base_globals``) and no builtin, and the function
    loads and runs in a fresh interpreter."""
    stage = _helper_run_time_module(source, "wp_cloudpickles_globals").stage

    found = (
        _helper_reduced_globals(
            executor_core.Pickler(io.BytesIO())._dynamic_function_reduce(stage)
        ),
        _helper_reduced_globals(cloudpickle.Pickler(io.BytesIO())._dynamic_function_reduce(stage)),
    )
    loaded, stderr = _helper_loaded_in_a_fresh_interpreter(tmp_path, stage, "obj()")

    assert found == (globals_sent, globals_sent), (
        "Pivot's globals should be cloudpickle's, in order (Pivot, cloudpickle)"
    )
    assert loaded == ("ok", expected), stderr


def _helper_module_sent_whole(_monkeypatch: pytest.MonkeyPatch, source: str, name: str) -> object:
    """Module ``name`` run from ``source``, which ``sys.modules`` does not hold, so it goes by
    value with each of its attributes (``_helper_run_time_module``)."""
    return _helper_run_time_module(source, name)


# A module whose stage reads the lock the module holds above it, which cloudpickle cannot pickle,
# from a class body nested in it or from a nested function, and a module whose class's method
# reads it in either way.
_MODULE_WHOSE_CLASS_BODY_READS_A_LOCK = """\
import threading

LOCK = threading.Lock()


def stage():
    class Cap:
        held = LOCK

    return Cap.held
"""
_MODULE_WHOSE_NESTED_FUNCTION_READS_A_LOCK = """\
import threading

LOCK = threading.Lock()


def stage():
    def inner():
        return LOCK

    return inner()
"""
_METHOD_WHOSE_CLASS_BODY_READS_A_LOCK = """\
import threading

LOCK = threading.Lock()


class Holder:
    def use(self):
        class Cap:
            held = LOCK

        return Cap.held


def call():
    return Holder().use()
"""
_METHOD_WHOSE_NESTED_FUNCTION_READS_A_LOCK = """\
import threading

LOCK = threading.Lock()


class Holder:
    def use(self):
        def inner():
            return LOCK

        return inner()


def call():
    return Holder().use()
"""


@pytest.mark.parametrize(
    ("sent", "class_source", "def_source", "binding"),
    [
        pytest.param(
            _helper_stage_sent_alone,
            _MODULE_WHOSE_CLASS_BODY_READS_A_LOCK,
            _MODULE_WHOSE_NESTED_FUNCTION_READS_A_LOCK,
            "'LOCK'",
            id="w6-stage-sent-alone",
        ),
        pytest.param(
            _helper_module_sent_whole,
            _MODULE_WHOSE_CLASS_BODY_READS_A_LOCK,
            _MODULE_WHOSE_NESTED_FUNCTION_READS_A_LOCK,
            "'wp_locked.LOCK'",
            id="w6b-module-sent-whole",
        ),
        pytest.param(
            _helper_call_of_held_copies,
            _METHOD_WHOSE_CLASS_BODY_READS_A_LOCK,
            _METHOD_WHOSE_NESTED_FUNCTION_READS_A_LOCK,
            "'LOCK'",
            id="w6b-method-of-a-class-sent-by-value",
        ),
    ],
)
def test_a_class_body_reading_a_lock_is_refused_on_each_route_a_nested_function_is(
    monkeypatch: pytest.MonkeyPatch,
    sent: Callable[[pytest.MonkeyPatch, str, str], object],
    class_source: str,
    def_source: str,
    binding: str,
) -> None:
    """A class body that reads a lock its module holds is refused, as a nested function that
    reads it is, on each route by which its code reaches the pickle: in a stage sent alone,
    naming the global, in a module sent whole, naming the attribute through the module, and in a
    method of a class sent by value, naming the global. It is refused before anything reaches
    the worker, rather than sent without the lock to raise ``NameError`` there."""
    refused = (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding=binding, kind="_thread.lock"),
    )

    class_error = _helper_dump_error(sent(monkeypatch, class_source, "wp_locked"))
    def_error = _helper_dump_error(sent(monkeypatch, def_source, "wp_locked"))

    assert (class_error, def_error) == (refused, refused), (
        "both should be refused alike (class body, nested function)"
    )


# A module whose function reads the module's global from a class body nested in it.
_CLASS_BODY_READING_ITS_MODULE = """\
LIMIT = 4


def compute():
    class Cap:
        size = LIMIT

    return Cap.size
"""


def test_a_module_and_its_function_whose_class_body_reads_a_global_share_one_dictionary(
    tmp_path: pathlib.Path,
) -> None:
    """A module made at run time and its function whose class body reads the module's global,
    sent in one pickle, load in a fresh interpreter on one dictionary: the class body reads the
    module's value, the function's globals are the module's dictionary, and a value set on the
    module afterwards is the one the class body reads."""
    module = _helper_run_time_module(_CLASS_BODY_READING_ITS_MODULE, "wp_class_body_module")

    found, stderr = _helper_loaded_in_a_fresh_interpreter(
        tmp_path,
        (module, module.compute),
        "(lambda m, f: (f(), f.__globals__ is vars(m), (setattr(m, 'LIMIT', 6), f())[1]))(*obj)",
    )

    assert found == ("ok", "(4, True, 6)"), stderr


# A task whose globals hold a module and that module's function, as a stage's task holds a module
# the stage made at run time; its code names the function first.
_TASK_HOLDING_A_MODULE = """\
def task():
    return limit, wp_pool_module
"""


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_function_and_its_module_without_a_version_load_on_one_dictionary_from_a_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task without a module version, whose globals hold a module without one, as a module a
    stage made at run time has none, and that module's function, sent by a stage's pool as one
    object, loads with the module and the function on one dictionary: a value set through the
    module is the one the function reads."""
    module = _helper_run_time_module(_LIMITS_MODULE, "wp_pool_module")
    copies = _helper_held_copies(monkeypatch, _TASK_HOLDING_A_MODULE, "wp_pool_task")
    copies.update(limit=module.limit, wp_pool_module=module)

    limit, loaded_module = _helper_send(monkeypatch, copies["task"], {})()

    assert limit.__globals__ is vars(loaded_module), "the function should load on the module's"
    loaded_module.LIMIT = 2
    assert limit() == 2, "the function should read the value set through the module"


# A base and its subclass, which a test reaches from the base only through a module copy.
_PROBED_CLASSES = """\
class Base:
    pass


class Child(Base):
    pass
"""


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_the_class_probe_finds_a_subclass_reached_only_through_a_versioned_module_sys_modules_names(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A class sent by value whose dictionary reaches its subclass, also sent by value, only
    through a module copy that has a module version, whose name ``sys.modules`` holds for another
    module, has its state set in two steps when a stage's pool sends it: the probe
    (``executor_core._class_state_in_two_steps``) pickles that copy as the pool's pickler does, by
    value with its contents (``_JobPickler``'s dispatch table), not by its name, as cloudpickle's
    own reduce of a module would. In this process the classes load as the sender's, on which the
    loaded attributes are set."""
    classes = _helper_held_copies(monkeypatch, _PROBED_CLASSES, "wp_probed")
    _helper_imported_module(monkeypatch, "", "wp_probe_registry")
    registry = types.ModuleType("wp_probe_registry")
    vars(registry)["Child"] = classes["Child"]
    classes["Base"].registry = registry
    two_steps = mocker.spy(executor_core, "_class_state_in_two_steps")

    loaded = _helper_send(monkeypatch, classes["Base"], {"wp_probe_registry": "v1"})

    found = [
        result
        for call, result in zip(two_steps.call_args_list, two_steps.spy_return_list, strict=True)
        if call.args[0] is classes["Base"]
    ]
    assert found and found[0] is not None, "the probe should find the subclass through the copy"
    assert loaded is classes["Base"], "the base should load as the sender's"
    assert loaded.registry.Child is classes["Child"], "the copy should load holding the subclass"


def _helper_pickle_outcome(pickler: type[pickle.Pickler], obj: object) -> bytes | type[Exception]:
    """The bytes ``pickler`` writes for ``obj``, or the type of the error it raises instead."""
    buffer = io.BytesIO()
    try:
        pickler(buffer).dump(obj)
    except Exception as error:  # noqa: BLE001 - the error's type is the outcome compared
        return type(error)
    return buffer.getvalue()


class _ModuleSubclass(types.ModuleType):
    """A ``ModuleType`` subclass of this test module, as the class of a lazy module is one."""


def test_a_module_subclass_instance_pickles_as_cloudpickle_pickles_it() -> None:
    """An instance of a ``ModuleType`` subclass, which ``sys.modules`` does not hold, pickles with
    the coordinator's pickler as with cloudpickle's: the same bytes, or an error of the same
    type."""
    module = _ModuleSubclass("wp_module_subclass")
    vars(module)["VALUE"] = 1

    assert _helper_pickle_outcome(executor_core.Pickler, module) == _helper_pickle_outcome(
        cloudpickle.Pickler, module
    ), "both picklers should give the same outcome"


def _helper_module_whose_name_is_deleted() -> types.ModuleType:
    """A module made at run time, then its ``__name__`` deleted."""
    module = types.ModuleType("wp_unnamed")
    del module.__name__
    return module


def _helper_module_whose_name_is_an_int() -> types.ModuleType:
    """A module made at run time, then its ``__name__`` set to an ``int``."""
    module = types.ModuleType("wp_unnamed")
    vars(module)["__name__"] = 5
    return module


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(_helper_module_whose_name_is_deleted, id="name-deleted"),
        pytest.param(_helper_module_whose_name_is_an_int, id="name-not-a-string"),
    ],
)
def test_a_module_without_a_string_name_goes_as_cloudpickle_sends_it(
    make: Callable[[], types.ModuleType],
) -> None:
    """A module whose ``__name__`` was deleted or set to something other than a ``str`` pickles
    with the coordinator's pickler exactly as with cloudpickle's: the same bytes, or an error of
    the same type."""
    module = make()

    assert _helper_pickle_outcome(executor_core.Pickler, module) == _helper_pickle_outcome(
        cloudpickle.Pickler, module
    ), "both picklers should give the same outcome"


# Two functions that each read a global, whose code the tests below run over globals of their own.
_READERS = """\
def read_value():
    return VALUE


def read_other():
    return OTHER
"""


def _helper_reader_over(namespace: dict[str, object], name: str) -> types.FunctionType:
    """Function ``name`` of ``_READERS`` made over ``namespace`` as its globals, as a stage can build
    a function (``types.FunctionType``)."""
    readers = dict[str, Any]()
    exec(_READERS, readers)  # noqa: S102 - code made in the test
    return types.FunctionType(readers[name].__code__, namespace)


def test_functions_made_over_one_plain_dictionary_share_it_after_a_load() -> None:
    """Two functions made over one plain dictionary that no module holds, which the coordinator
    sends in one call, load on one dictionary, which holds the globals each reads."""
    plain: dict[str, object] = {"__name__": "wp_plain_globals", "VALUE": 1, "OTHER": 2}
    read_value, read_other = _helper_sent_by_the_coordinator(
        (_helper_reader_over(plain, "read_value"), _helper_reader_over(plain, "read_other"))
    )

    assert read_value.__globals__ is read_other.__globals__, "both should load on one dictionary"
    assert (read_value(), read_other()) == (1, 2), "each should read its global"


def test_a_function_whose_globals_have_no_name_loads() -> None:
    """A function whose globals hold no ``__name__``, so no module holds it, loads from the
    coordinator's pickle and runs, and its loaded globals hold no ``__name__`` either."""
    loaded = _helper_sent_by_the_coordinator(_helper_reader_over({"VALUE": 4}, "read_value"))

    assert loaded() == 4, "the function should load and run"
    assert "__name__" not in loaded.__globals__, loaded.__globals__


# A function that reads its module's one global, which a test runs in two modules of one name.
_TWIN = """\
def get():
    return VALUE
"""


def test_two_modules_of_one_name_load_as_two_modules() -> None:
    """Two modules of one name with two dictionaries, made at run time, and a function of each,
    which the coordinator sends in one call, load as two modules, each function on its own
    module's dictionary."""
    first = _helper_run_time_module("VALUE = 1\n" + _TWIN, "wp_twin")
    second = _helper_run_time_module("VALUE = 2\n" + _TWIN, "wp_twin")

    loaded_first, first_get, loaded_second, second_get = _helper_sent_by_the_coordinator(
        (first, first.get, second, second.get)
    )

    assert loaded_first is not loaded_second, "two modules should load"
    assert first_get.__globals__ is vars(loaded_first), "the first function should load on its own"
    assert second_get.__globals__ is vars(loaded_second), "the second should load on its own"
    assert (first_get(), second_get()) == (1, 2), "each should read its own module's value"


def _class_name(cls: type[object]) -> str:
    """What the classmethod, staticmethod and property samples below wrap."""
    return cls.__name__


def _marked_abstract(cls: type[object]) -> str:
    """What the abstract samples below wrap: ``abc.abstractclassmethod`` and
    ``abc.abstractstaticmethod`` mark it abstract (they set its ``__isabstractmethod__``), which a
    builtin function refuses, so no other sample wraps it."""
    return cls.__name__


def _same_wrapped(sample: Any, loaded: Any) -> bool:
    """Whether ``loaded`` has the sample's type and wraps the same function."""
    return type(loaded) is type(sample) and loaded.__func__ is sample.__func__


def _same_view(sample: Any, loaded: Any) -> bool:
    """Whether ``loaded`` is a view of the sample's type over the same items, in order."""
    return type(loaded) is type(sample) and list(loaded) == list(sample)


def _open_this_file(stack: contextlib.ExitStack[bool | None]) -> io.TextIOWrapper:
    """This test module's file, opened for reading until ``stack`` closes it."""
    return stack.enter_context(open(__file__, encoding="utf-8"))


# One sample of each type in `executor_core._TYPES_ONLY_CLOUDPICKLE_PICKLES`: the types of
# cloudpickle 3.1's own dispatch table that plain `ForkingPickler` refuses (the table's other
# types are in
# `test_the_types_only_cloudpickle_pickles_are_its_table_less_what_forking_pickler_pickles`). Each
# row holds the type, a function that makes the sample (a file it opens closes with the test's
# `ExitStack`), and whether what loads is equivalent to the sample. Some load as cloudpickle loads
# them, as another type: a file opened for reading as a `StringIO` of its text, a `memoryview` as
# the bytes it views and an `abc.abstractproperty` as a `property`. The override refuses a file
# whose mode holds `+`, alone or inside what it sends by value, as tests below check.
_ONLY_CLOUDPICKLE_PICKLES: list[
    tuple[type, Callable[[contextlib.ExitStack[bool | None]], object], Callable[[Any, Any], bool]]
] = [
    (types.ModuleType, lambda _: math, lambda sample, loaded: loaded is sample),
    (
        types.MappingProxyType,
        lambda _: types.MappingProxyType({"a": 1}),
        lambda sample, loaded: type(loaded) is types.MappingProxyType and loaded == sample,
    ),
    (
        types.CodeType,
        lambda _: _module_level_function.__code__,
        lambda sample, loaded: (
            loaded.co_code == sample.co_code and loaded.co_qualname == sample.co_qualname
        ),
    ),
    (
        property,
        lambda _: property(_class_name, doc="the class's name"),
        lambda sample, loaded: (
            type(loaded) is property
            and loaded.fget is sample.fget
            and loaded.__doc__ == sample.__doc__
        ),
    ),
    (classmethod, lambda _: classmethod(_class_name), _same_wrapped),
    (staticmethod, lambda _: staticmethod(_class_name), _same_wrapped),
    (abc.abstractclassmethod, lambda _: abc.abstractclassmethod(_marked_abstract), _same_wrapped),  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
    (abc.abstractstaticmethod, lambda _: abc.abstractstaticmethod(_marked_abstract), _same_wrapped),  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
    (
        abc.abstractproperty,  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
        lambda _: abc.abstractproperty(_marked_abstract),  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
        lambda sample, loaded: type(loaded) is property and loaded.fget is sample.fget,
    ),
    (
        types.CellType,
        lambda _: types.CellType(7),
        lambda sample, loaded: loaded.cell_contents == sample.cell_contents,
    ),
    (
        types.GetSetDescriptorType,
        lambda _: vars(types.FunctionType)["__code__"],
        lambda sample, loaded: loaded is sample,
    ),
    (
        memoryview,
        lambda _: memoryview(b"seven"),
        lambda sample, loaded: type(loaded) is bytes and loaded == sample.tobytes(),
    ),
    (
        io.TextIOWrapper,
        _open_this_file,
        lambda sample, loaded: (
            type(loaded) is io.StringIO
            and loaded.name == sample.name
            and loaded.read() == sample.read()
        ),
    ),
    (
        weakref.WeakSet,
        lambda _: weakref.WeakSet([fractions.Fraction]),
        lambda sample, loaded: type(loaded) is type(sample) and set(loaded) == set(sample),
    ),
    (
        type(collections.OrderedDict[str, int]().keys()),
        lambda _: collections.OrderedDict({"a": 1, "b": 2}).keys(),
        _same_view,
    ),
    (
        type(collections.OrderedDict[str, int]().values()),
        lambda _: collections.OrderedDict({"a": 1, "b": 2}).values(),
        _same_view,
    ),
    (
        type(collections.OrderedDict[str, int]().items()),
        lambda _: collections.OrderedDict({"a": 1, "b": 2}).items(),
        _same_view,
    ),
]


def test_the_types_only_cloudpickle_pickles_are_those_of_the_samples() -> None:
    """``executor_core._TYPES_ONLY_CLOUDPICKLE_PICKLES``, the override's list of the types only
    cloudpickle pickles, holds exactly the samples' types, so a type added to it without a sample,
    or a sample whose type it drops, fails here."""
    kinds = {kind for kind, _, _ in _ONLY_CLOUDPICKLE_PICKLES}

    assert kinds == executor_core._TYPES_ONLY_CLOUDPICKLE_PICKLES, (
        "the override's list should hold exactly the samples' types"
    )


def test_the_types_only_cloudpickle_pickles_are_its_table_less_what_forking_pickler_pickles() -> (
    None
):
    """The override's list is cloudpickle's own dispatch table less the keys whose objects plain
    ``ForkingPickler`` pickles (the comment on ``executor_core._TYPES_ONLY_CLOUDPICKLE_PICKLES``
    says why for each), so a cloudpickle release that adds a type to its table, or drops one of
    the list, fails here."""
    forking_pickler_pickles = {
        logging.Logger,
        logging.RootLogger,
        TypeVar,
        dataclasses._FIELD_BASE,  # pyright: ignore[reportAttributeAccessIssue] - typeshed declares no private sentinel type
        abc.abstractmethod,
        type(dict[str, int]().keys()),
        type(dict[str, int]().values()),
        type(dict[str, int]().items()),
        types.MethodType,
    }
    table = set(cloudpickle.Pickler._dispatch_table)

    assert table - executor_core._TYPES_ONLY_CLOUDPICKLE_PICKLES == forking_pickler_pickles, (
        "each type of the table the list leaves out should be one ForkingPickler pickles"
    )
    assert executor_core._TYPES_ONLY_CLOUDPICKLE_PICKLES.issubset(table), (
        "each listed type should be one of the table's"
    )


@pytest.mark.parametrize(
    ("kind", "make"),
    [pytest.param(kind, make, id=kind.__name__) for kind, make, _ in _ONLY_CLOUDPICKLE_PICKLES],
)
def test_plain_forking_pickler_refuses_each_type_only_cloudpickle_pickles(
    monkeypatch: pytest.MonkeyPatch,
    kind: type,
    make: Callable[[contextlib.ExitStack[bool | None]], object],
) -> None:
    """Without the override, ``ForkingPickler`` refuses each sample, so the override changes what
    a stage's pool sends only where the pool could send nothing."""
    monkeypatch.delattr(reduction.ForkingPickler, "reducer_override", raising=False)
    with contextlib.ExitStack() as stack:
        sample = make(stack)
        assert type(sample) is kind, "the sample should have the type of its row"
        with pytest.raises(TypeError, match="cannot pickle"):
            reduction.ForkingPickler.dumps(sample)


@pytest.mark.parametrize(
    ("make", "equivalent"),
    [
        pytest.param(make, equivalent, id=kind.__name__)
        for kind, make, equivalent in _ONLY_CLOUDPICKLE_PICKLES
    ],
)
def test_a_stage_pool_sends_each_type_only_cloudpickle_pickles(
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[contextlib.ExitStack[bool | None]], object],
    equivalent: Callable[[Any, Any], bool],
) -> None:
    """With the override, ``ForkingPickler`` sends each sample as cloudpickle does, and what loads
    is equivalent to the sample, as its row says."""
    _helper_install_override(monkeypatch)
    with contextlib.ExitStack() as stack:
        sample = make(stack)
        loaded = pickle.loads(reduction.ForkingPickler.dumps(sample))
        assert equivalent(sample, loaded), (sample, loaded)


@pytest.mark.parametrize("mode", ["a+", "r+"])
def test_a_stage_pool_refuses_a_text_file_open_for_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, mode: str
) -> None:
    """A text file whose mode holds ``+`` would arrive as an in-memory copy of its text, so what a
    child writes to it would be lost without an error: the override refuses it with a
    ``TypeError`` that names the file and says to pass its path."""
    path = tmp_path / "log.txt"
    path.write_text("first\nsecond\n", encoding="utf-8")
    _helper_install_override(monkeypatch)

    with (
        open(path, mode, encoding="utf-8") as file,
        pytest.raises(TypeError, match="Pass its path instead") as raised,
    ):
        reduction.ForkingPickler.dumps(file)

    assert str(path) in str(raised.value), "the error should name the file"


# A project module whose function writes to a file its module holds.
_JOURNAL_MODULE = """\
JOURNAL = None


def append_entry(entry):
    JOURNAL.write(entry)
"""


def test_a_stage_pool_refuses_a_text_file_open_for_update_that_a_copy_holds_as_a_global(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A text file whose mode holds ``+`` that a copy of a project function holds as a global
    reaches the Pivot pickler inside the copy, not the override, and would arrive as an in-memory
    copy of its text all the same: sending the function fails with a ``PicklingError`` that names
    it and the file, caused by the ``TypeError`` that says to pass its path."""
    path = tmp_path / "journal.txt"
    copies = _helper_held_copies(monkeypatch, _JOURNAL_MODULE, "wp_journal")
    function = copies["append_entry"]
    _helper_install_override(monkeypatch)

    with open(path, "a+", encoding="utf-8") as file:
        copies["JOURNAL"] = file
        with pytest.raises(pickle.PicklingError, match="Pass its path instead") as raised:
            reduction.ForkingPickler.dumps(function)

    assert repr(function) in str(raised.value), "the error should name the function"
    assert str(path) in str(raised.value), "the error should name the file"
    assert isinstance(raised.value.__cause__, TypeError), "the refusal should be its cause"


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_a_stage_pool_sends_a_standard_stream_open_for_update_as_cloudpickle_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, stream: str
) -> None:
    """Row 20: a text file opened ``"a+"`` that is ``sys.stdout`` (or ``sys.stderr``) keeps
    cloudpickle's handling of the standard streams, which sends it by name, so it loads as the
    loading process's own stream; the refusal of a file whose mode holds ``+`` does not reach
    it."""
    _helper_install_override(monkeypatch)

    with open(tmp_path / "out.txt", "a+", encoding="utf-8") as file, monkeypatch.context() as patch:
        patch.setattr(sys, stream, file)
        loaded = pickle.loads(reduction.ForkingPickler.dumps(file))

        assert loaded is file, "the stream should load as this process's own stream"


def test_a_stage_pool_leaves_standard_input_open_for_update_to_cloudpickle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A text file opened ``"a+"`` that is ``sys.stdin`` keeps cloudpickle's handling too, which
    refuses standard input: sending it fails with ``pickle.PicklingError``, not with the
    ``TypeError`` of a file whose mode holds ``+``."""
    _helper_install_override(monkeypatch)

    with open(tmp_path / "in.txt", "a+", encoding="utf-8") as file, monkeypatch.context() as patch:
        patch.setattr(sys, "stdin", file)
        with pytest.raises(pickle.PicklingError, match="standard input"):
            reduction.ForkingPickler.dumps(file)


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        pytest.param("first\nsecond\n", "utf-8", id="ascii"),
        pytest.param("é\nsecond\n", "utf-8", id="non-ascii"),
        pytest.param("first\r\nsecond\r\n", "utf-8", id="crlf"),
        pytest.param("first\rsecond\r", "utf-8", id="cr"),
        pytest.param("first\nsecond\n", "utf-16", id="utf-16"),
        pytest.param("あ\nsecond\n", "iso2022_jp", id="iso2022-jp"),
    ],
)
def test_a_stage_pool_sends_a_text_file_open_for_reading_as_a_copy_where_it_was_read_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, text: str, encoding: str
) -> None:
    """A text file open for reading only arrives as an ``io.StringIO`` of its decoded text at the
    character the sender had read to, which the file's ``tell()``, an opaque number, does not give
    where the text is not ASCII, its lines end in CRLF or CR, or its encoding is multibyte or
    stateful, and the sender's file stays where it was."""
    path = tmp_path / "data.txt"
    path.write_text(text, encoding=encoding, newline="")
    _helper_install_override(monkeypatch)

    with open(path, encoding=encoding) as file:
        file.readline()
        loaded = pickle.loads(reduction.ForkingPickler.dumps(file))
        sender_next = file.readline()

    assert type(loaded) is io.StringIO, "the file should arrive as a copy of its text"
    assert sender_next == "second\n", "the sender's file should stay where it was"
    assert loaded.readline() == "second\n", "the copy should be where the sender had read to"


@pytest.mark.parametrize(
    "newline",
    [
        pytest.param(None, id="universal"),
        pytest.param("", id="untranslated"),
        pytest.param("\n", id="lf"),
        pytest.param("\r", id="cr"),
        pytest.param("\r\n", id="crlf"),
    ],
)
def test_a_stage_pool_sends_a_text_file_open_for_reading_with_its_newline_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, newline: str | None
) -> None:
    """Row 25: a text file open for reading with a ``newline`` mode, over text that mixes
    ``\\n``, ``\\r`` and ``\\r\\n``, arrives as a copy whose next two ``readline()`` calls return
    what the sender's return, as the file's ``newline`` mode splits and translates its lines."""
    path = tmp_path / "mixed.txt"
    path.write_bytes(b"first\nsecond\rthird\r\nfourth\nfifth\r")
    _helper_install_override(monkeypatch)

    with open(path, encoding="utf-8", newline=newline) as file:
        file.readline()
        loaded = pickle.loads(reduction.ForkingPickler.dumps(file))
        sender_next = [file.readline(), file.readline()]

    assert [loaded.readline(), loaded.readline()] == sender_next, "the copy should read as the file"


# The text of the row 25 test's file, whose lines end in `\n`, `\r` and `\r\n`.
_MIXED_LINES = b"first\nsecond\rthird\r\nfourth\nfifth\r"


@pytest.mark.parametrize(
    ("data", "newline", "read"),
    [
        pytest.param(_MIXED_LINES, "\r", 6, id="mixed-cr-read-into-a-line"),
        pytest.param(_MIXED_LINES, "\r\n", 6, id="mixed-crlf-read-into-a-line"),
        pytest.param(b"a\r\nb\r\nc\r\n", "\r\n", 2, id="crlf-read-into-a-line-ending"),
        pytest.param(b"", None, 0, id="empty"),
    ],
)
def test_a_stage_pool_sends_a_text_file_whose_copy_reads_each_line_on_as_the_file_does(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    data: bytes,
    newline: str | None,
    read: int,
) -> None:
    """Each ``readline()`` of the copy of a text file open for reading returns what the same
    ``readline()`` of the file returns, from where the sender had read to until the end: also
    where the sender read into a line, over text that mixes ``\\n``, ``\\r`` and ``\\r\\n``, under
    ``newline="\\r"`` or ``"\\r\\n"``, where ``\\n`` alone ends no line; where it read into the
    middle of a ``\\r\\n`` under ``newline="\\r\\n"``, from where a mode that splits the whole text
    as the file does (``"\\n"``) splits the rest otherwise; and for an empty file."""
    path = tmp_path / "data.txt"
    path.write_bytes(data)
    _helper_install_override(monkeypatch)

    with open(path, encoding="utf-8", newline=newline) as file:
        file.read(read)
        loaded = pickle.loads(reduction.ForkingPickler.dumps(file))
        sender_rest = list(iter(file.readline, ""))

    assert list(iter(loaded.readline, "")) == sender_rest, "the copy should read on as the file"


@pytest.mark.parametrize(
    "newline",
    [
        pytest.param(None, id="universal"),
        pytest.param("", id="untranslated"),
        pytest.param("\n", id="lf"),
        pytest.param("\r", id="cr"),
        pytest.param("\r\n", id="crlf"),
    ],
)
def test_a_stage_pool_sends_a_text_file_after_a_bounded_readline_with_its_newline_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, newline: str | None
) -> None:
    """Row 34: a bounded read preserves the next two lines over distinguishable newline modes."""
    path = tmp_path / "mixed.txt"
    path.write_bytes(b"a\r\nb\rc\nd\r\ne\n")
    _helper_install_override(monkeypatch)

    with open(path, encoding="utf-8", newline=newline) as sender:
        sender.readline(2)
        loaded = pickle.loads(reduction.ForkingPickler.dumps(sender))
        sender_next = [sender.readline(), sender.readline()]

    assert [loaded.readline(), loaded.readline()] == sender_next, "the copy should read as the file"


def test_a_stage_pool_leaves_a_text_file_where_it_was_when_its_rest_does_not_decode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A text file whose bytes past where the sender had read to do not decode cannot be copied:
    sending it fails with a ``PicklingError`` caused by the ``UnicodeDecodeError``, and the
    sender's file stays where it was. The file reads in chunks of 8192 bytes, so the sender's
    first line decodes alone."""
    path = tmp_path / "data.txt"
    path.write_bytes(b"first\n" + b"x" * 65536 + b"\xff\n")
    _helper_install_override(monkeypatch)

    with open(path, encoding="utf-8") as file:
        file.readline()
        cookie = file.tell()
        with pytest.raises(pickle.PicklingError) as raised:
            reduction.ForkingPickler.dumps(file)
        sender_at = file.tell()

    assert isinstance(raised.value.__cause__, UnicodeDecodeError), (
        "the decode error should cause it"
    )
    assert sender_at == cookie, "the sender's file should stay where it was"


def test_a_stage_pool_refuses_a_text_file_it_cannot_read_as_cloudpickle_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A text file open for reading over a descriptor that cannot be read (one opened write-only)
    is refused as cloudpickle refuses a file that cannot be read, with a ``PicklingError`` that
    names the file, inside the override's ``PicklingError``, and the sender's file stays where it
    was."""
    path = tmp_path / "data.txt"
    path.write_text("first\nsecond\n", encoding="utf-8")
    _helper_install_override(monkeypatch)
    descriptor = os.open(path, os.O_WRONLY)

    with open(descriptor, encoding="utf-8") as file:
        cookie = file.tell()
        with pytest.raises(pickle.PicklingError, match="cannot be read") as raised:
            reduction.ForkingPickler.dumps(file)
        sender_at = file.tell()

    assert isinstance(raised.value.__cause__, pickle.PicklingError), "the refusal should cause it"
    assert f"file {descriptor} " in str(raised.value), "the refusal should name the file"
    assert sender_at == cookie, "the sender's file should stay where it was"


def _helper_standard_input(stack: contextlib.ExitStack[bool | None]) -> io.TextIOWrapper:
    """This test module's file, opened for reading as ``sys.stdin`` until ``stack`` closes it."""
    file = _open_this_file(stack)
    stack.enter_context(pytest.MonkeyPatch.context()).setattr(sys, "stdin", file)
    return file


def _helper_closed_file(_: contextlib.ExitStack[bool | None]) -> io.TextIOWrapper:
    """This test module's file, opened for reading and closed."""
    with open(__file__, encoding="utf-8") as file:
        return file


def _helper_write_only(stack: contextlib.ExitStack[bool | None]) -> io.TextIOWrapper:
    """The null device, open for writing only until ``stack`` closes it."""
    return stack.enter_context(open(os.devnull, "w", encoding="utf-8"))


def _helper_pipe(stack: contextlib.ExitStack[bool | None]) -> io.TextIOWrapper:
    """The reading end of a new pipe, open until ``stack`` closes it."""
    reader, writer = os.pipe()
    stack.callback(os.close, writer)
    return stack.enter_context(open(reader, encoding="utf-8"))


def _helper_iterated_file(stack: contextlib.ExitStack[bool | None]) -> io.TextIOWrapper:
    """This test module's file, opened for reading until ``stack`` closes it, with ``next()``
    partway through it, which disables its ``tell()``."""
    file = _open_this_file(stack)
    next(file)
    return file


# One text file for each case but a tty's in which `_reduce_text_file` hands a file to
# cloudpickle's refusal (`_file_reduce`): its name, a function that makes it (a file it opens and
# leaves open closes with the test's `ExitStack`), and a part of cloudpickle's message. On Linux,
# where a tty is not seekable, a tty meets the same refusal without the `isatty()` check, so its
# row would test cloudpickle alone; `test_a_stage_pool_refuses_a_tty_without_seeking_it` tests
# that check.
_FILES_CLOUDPICKLE_REFUSES: list[
    tuple[str, Callable[[contextlib.ExitStack[bool | None]], io.TextIOWrapper], str]
] = [
    (
        "in-memory",
        lambda _: io.TextIOWrapper(io.BytesIO(), encoding="utf-8"),
        "do not map to an actual file",
    ),
    ("standard-input", _helper_standard_input, "standard input"),
    ("closed", _helper_closed_file, "closed files"),
    ("write-only", _helper_write_only, "not opened for reading"),
    ("pipe", _helper_pipe, "cannot be read"),
    ("iterated", _helper_iterated_file, "cannot be read"),
]


@pytest.mark.parametrize(
    ("make", "refusal"),
    [pytest.param(make, refusal, id=name) for name, make, refusal in _FILES_CLOUDPICKLE_REFUSES],
)
def test_a_stage_pool_leaves_each_text_file_cloudpickle_refuses_to_it(
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[contextlib.ExitStack[bool | None]], io.TextIOWrapper],
    refusal: str,
) -> None:
    """Each text file cloudpickle refuses meets its refusal, which comes inside the override's
    ``PicklingError``, not as an error of Pivot's own reads, nor as an ``AttributeError`` where the
    file has no ``mode`` (over an in-memory buffer)."""
    _helper_install_override(monkeypatch)

    with contextlib.ExitStack() as stack:
        file = make(stack)
        with pytest.raises(pickle.PicklingError, match=refusal) as raised:
            reduction.ForkingPickler.dumps(file)

    assert isinstance(raised.value.__cause__, pickle.PicklingError), "cloudpickle's should cause it"


def test_a_stage_pool_refuses_a_tty_without_seeking_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A tty meets cloudpickle's refusal without Pivot seeking it, which, where the system can
    seek a tty, would drop the input the file has buffered and move its descriptor's offset. A
    tty on Linux cannot be sought, so a file whose ``isatty()`` says it is a tty stands in for
    one: it reads in chunks of 8192 bytes, so after its first line its descriptor is at 8192, and
    it stays there."""
    path = tmp_path / "data.txt"
    path.write_text("first\n" + "x" * 18432 + "\n", encoding="utf-8")
    _helper_install_override(monkeypatch)

    with open(path, encoding="utf-8") as file:
        file.readline()
        monkeypatch.setattr(file, "isatty", lambda: True)
        offset = os.lseek(file.fileno(), 0, os.SEEK_CUR)
        with pytest.raises(pickle.PicklingError, match="map to tty objects") as raised:
            reduction.ForkingPickler.dumps(file)
        sender_offset = os.lseek(file.fileno(), 0, os.SEEK_CUR)

    assert isinstance(raised.value.__cause__, pickle.PicklingError), "cloudpickle's should cause it"
    assert sender_offset == offset, "the descriptor should stay where the sender's reads left it"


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


# The refusal (`exceptions.UnsendableValueError`) of an object that the worker cannot import as the
# same object and whose own type cannot pickle it, whose binding the pickle found (`binding`,
# quoted) or did not; `kind` names the object's own type and, where it advertises a module and a
# qualified name, what it stands for.
_REFUSAL = (
    "Pivot cannot send {binding} to the worker: it is a {kind}, which the worker cannot import as "
    "the same object and which its own type cannot pickle. Make it inside the stage's code."
)
_UNBOUND_REFUSAL = (
    "Pivot cannot send a value the stage reads to the worker: it holds a {kind}, which the worker "
    "cannot import as the same object and which its own type cannot pickle. Make it inside the "
    "stage's code."
)
# What `wp_wlib.runtime()` makes, as a refusal names it.
_RUNTIME_WRAPPER = "FunctionWrapper standing for wp_wlib.plain_square"


def _helper_wrapt_library(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The shared wrapper library as module ``wp_wlib``, held until the test ends."""
    return _helper_imported_module(monkeypatch, shared_wrappers.LIBRARY_SOURCE, "wp_wlib")


def _square(value: int) -> int:
    """What the proxies below wrap."""
    return value * value


# The attributes of a function that `_HelperProxy` forwards, as a `wrapt` wrapper forwards them:
# with them and its `__class__`, cloudpickle takes it for a function it can rebuild from its code.
_PROXY_FORWARDS = frozenset(
    {
        "__annotations__",
        "__closure__",
        "__code__",
        "__defaults__",
        "__globals__",
        "__kwdefaults__",
        "__name__",
    }
)


class _HelperProxy:
    """A callable proxy of ``wrapped`` that adds 1000 to what ``wrapped`` returns and, as a
    ``wrapt`` wrapper does, reports a function's class as its ``__class__`` and forwards the code
    of ``wrapped`` (``_PROXY_FORWARDS``), so cloudpickle's ``isinstance`` takes it for a function.
    It advertises the entries of ``metadata``, of any value, as its ``__module__`` and
    ``__qualname__``; ``reductions`` counts the calls of its own reduce. No library type is
    involved."""

    wrapped: Callable[[int], int]
    metadata: dict[str, object]
    reductions: int

    def __init__(self, wrapped: Callable[[int], int], metadata: dict[str, object]) -> None:
        self.wrapped = wrapped
        self.metadata = metadata
        self.reductions = 0
        vars(self).update(metadata)

    @property
    @override
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride] - read-only here
        return types.FunctionType

    def __getattr__(self, name: str) -> object:
        if name not in _PROXY_FORWARDS:
            raise AttributeError(name)
        return getattr(self.wrapped, name)

    def __call__(self, value: int) -> int:
        return self.wrapped(value) + 1000

    def _count_reduction(self) -> None:
        """Count a call of the proxy's own reduce in ``reductions``."""
        self.reductions += 1


class _HelperRefusingProxy(_HelperProxy):
    """A ``_HelperProxy`` whose own reduce raises, as a ``wrapt`` wrapper's does."""

    @override
    def __reduce_ex__(self, protocol: object) -> NoReturn:
        self._count_reduction()
        raise NotImplementedError("object proxy must define __reduce_ex__()")


class _HelperReducibleProxy(_HelperProxy):
    """A ``_HelperProxy`` whose own reduce works: it loads as a new proxy of its type, of the same
    function and metadata."""

    @override
    def __reduce__(self) -> tuple[type[_HelperProxy], tuple[object, ...]]:
        self._count_reduction()
        return type(self), (self.wrapped, self.metadata)


@final
class _HelperEqualProxy(_HelperRefusingProxy):
    """A ``_HelperRefusingProxy`` equal to every other of its type that wraps the same function,
    with that function's hash."""

    @override
    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and cast("_HelperProxy", other).wrapped is self.wrapped

    @override
    def __hash__(self) -> int:
        return hash(self.wrapped)


@final
class _HelperUnreadableModuleProxy(_HelperReducibleProxy):
    """A ``_HelperReducibleProxy`` whose ``__module__`` read raises, as a lazy proxy's read of any
    attribute does where its target fails to load (``_helper_fail_to_load``)."""

    @override
    def __getattribute__(self, name: str) -> Any:
        if name == "__module__":
            _helper_fail_to_load(self)
        return super().__getattribute__(name)


@final
class _HelperText(str):
    """A subclass of ``str``, which a wrapper can advertise as its module or qualified name."""

    __slots__ = ()


@final
class _HelperHostileText(str):
    """A subclass of ``str`` whose ``__hash__``, ``__eq__`` and ``split`` raise
    (``_helper_fail_to_load``), which a wrapper can advertise as its module or qualified name: the
    pickler reads such a name only through ``str``'s own methods."""

    __slots__ = ()

    @override
    def __hash__(self) -> NoReturn:
        _helper_fail_to_load(self)

    @override
    def __eq__(self, other: object) -> NoReturn:
        _helper_fail_to_load(self, other)

    @override
    def split(self, *args: object, **kwargs: object) -> NoReturn:
        _helper_fail_to_load(self, *args, kwargs)


class _HelperMetaclass(type):
    """A metaclass of this test module, as a library's enum or model metaclass is one."""


@final
class _WithMetaclass(metaclass=_HelperMetaclass):
    """A class of this test module whose type is ``_HelperMetaclass``, not ``type``."""

    marker = "kept"


@final
class _ClassReadRaisesReducedToItself(_ClassReadRaises):
    """A ``_ClassReadRaises`` that its own ``__reduce__`` pickles as a new object of its type."""

    @override
    def __reduce__(self) -> tuple[type[_ClassReadRaises], tuple[()]]:
        return type(self), ()


# The module and the qualified name a proxy advertises, under which `_helper_held_at` holds it
# unless told otherwise.
_PROXIED: dict[str, object] = {"__module__": "wp_proxied", "__qualname__": "proxied"}


def _helper_referenceable_proxy(monkeypatch: pytest.MonkeyPatch) -> object:
    """A ``_HelperRefusingProxy`` that module ``wp_proxied``, which ``sys.modules`` holds until the
    test ends, holds under the module and qualified name it advertises (``_PROXIED``)."""
    sample = _HelperRefusingProxy(_square, _PROXIED)
    vars(_helper_imported_module(monkeypatch, "", "wp_proxied"))["proxied"] = sample
    return sample


def _call_with_three(_sample: Any, loaded: Any) -> object:
    """What ``loaded``, a function or a wrapper of one, gives for 3."""
    return loaded(3)


# One row for each family of the plan's actual-type inventory that this process can pickle and
# load (`test_pickler_preserves_actual_object_type`): its id, a function that makes the sample,
# whether it loads as the sample itself, what the test reads of the sample and of what loaded,
# and what that must be. A class or a `TypeVar` sent by value loads as the one this process holds,
# through cloudpickle's class tracker (`executor_core._make_class_once`), so it loads as itself
# too. The rows that the pickler refuses are in `test_reference_lookup_and_own_type_fallback`,
# `test_dotted_wrapper_reference_requires_identity` and
# `test_the_refusal_names_the_binding_that_holds_the_object`.
_ACTUAL_TYPES: list[
    tuple[str, Callable[[pytest.MonkeyPatch], object], bool, Callable[[Any, Any], object], object]
] = [
    ("importable-function", lambda _: _module_level_function, True, _call_with_three, 6),
    (
        "functools-wraps-function",
        lambda monkeypatch: _helper_wrapt_library(monkeypatch).psquare,
        True,
        _call_with_three,
        1009,
    ),
    ("builtin-function", lambda _: math.factorial, True, _call_with_three, 6),
    ("dynamic-function", lambda _: _helper_lambda(), False, _call_with_three, 6),
    (
        "custom-metaclass-class",
        lambda _: _WithMetaclass,
        True,
        lambda _sample, loaded: loaded.marker,
        "kept",
    ),
    (
        "library-class",
        lambda _: fractions.Fraction,
        True,
        lambda _sample, loaded: loaded(1, 2),
        fractions.Fraction(1, 2),
    ),
    (
        "created-model",
        lambda _: _helper_created_model(),
        True,
        lambda _sample, loaded: loaded().rate,
        2.0,
    ),
    ("module", lambda _: math, True, lambda _sample, loaded: loaded.factorial(3), 6),
    ("typevar", lambda _: AnyStr, True, lambda _sample, loaded: loaded.__name__, "AnyStr"),
    (
        "typevar-by-value",
        lambda monkeypatch: _helper_held_copies(
            monkeypatch, "import typing\n\nT = typing.TypeVar('T', bound=int)\n", "wp_typed"
        )["T"],
        True,
        lambda _sample, loaded: (loaded.__name__, loaded.__bound__),
        ("T", int),
    ),
    (
        "installed-wrapper",
        lambda monkeypatch: _helper_wrapt_library(monkeypatch).lsquare,
        True,
        _call_with_three,
        1009,
    ),
    (
        "installed-decorator",
        lambda monkeypatch: _helper_wrapt_library(monkeypatch).add_thousand,
        True,
        lambda _sample, loaded: loaded(_square)(3),
        1009,
    ),
    (
        "dotted-static-wrapper",
        lambda monkeypatch: _helper_wrapt_library(monkeypatch).Holder.static_square,
        True,
        _call_with_three,
        1009,
    ),
    ("referenceable-proxy", _helper_referenceable_proxy, True, _call_with_three, 1009),
    (
        "whole-object-proxy",
        lambda _: _HelperReducibleProxy(_square, _PROXIED),
        False,
        lambda sample, loaded: (loaded(3), loaded.wrapped is sample.wrapped, sample.reductions),
        (1009, True, 1),
    ),
    (
        "own-reducible-value",
        lambda _: fractions.Fraction(1, 7),
        False,
        lambda _sample, loaded: loaded,
        fractions.Fraction(1, 7),
    ),
    (
        "class-read-raises",
        lambda _: _ClassReadRaisesReducedToItself(),
        False,
        lambda sample, loaded: (sample.class_reads, loaded.class_reads),
        (0, 0),
    ),
]


@pytest.mark.parametrize(
    ("make", "same", "read", "expected"),
    [
        pytest.param(make, same, read, expected, id=name)
        for name, make, same, read, expected in _ACTUAL_TYPES
    ],
)
def test_pickler_preserves_actual_object_type(
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[pytest.MonkeyPatch], object],
    same: bool,
    read: Callable[[Any, Any], object],
    expected: object,
) -> None:
    """The coordinator's pickler sorts what it pickles by its own type, never by the ``__class__``
    it reports: a function, a class (one of a metaclass too), a module and a ``TypeVar`` go as
    before, by reference where their module holds them and by value otherwise; an object that
    advertises a module and a qualified name under which its module holds it as the same object
    goes by reference, whatever its type, so a ``wrapt`` wrapper or decorator of a library, also
    under a dotted name, and a callable proxy whose own reduce raises load as themselves and still
    add 1000; one that no module holds goes whole with its own reduce, which runs once, and loads
    as an object of its type, never as the function it wraps; an object with no such name goes as
    pickle sends it, and its ``__class__`` is never read. Each loads as an object of the sample's
    own type, as itself exactly where it goes by reference, and behaves as the sample does. Were
    the pickler to sort a proxy by ``isinstance``, as cloudpickle does, the wrapper rows would fail
    with the wrapper's own refusal, the whole-object proxy would load as a plain function that
    gives 9, and the ``__class__`` read would raise."""
    sample = make(monkeypatch)

    loaded = _helper_sent_by_the_coordinator(sample)

    assert type(loaded) is type(sample), "it should load as an object of its own type"
    assert (loaded is sample) is same, "it should load as itself exactly where it goes by reference"
    assert read(sample, loaded) == expected, "it should behave as the sample does"


def _helper_sent_outcome(sample: Callable[[int], object]) -> tuple[object, ...]:
    """How the coordinator's pickler sends ``sample``, a callable: ``("loaded", whether it loads
    as the sample itself, whether as an object of the sample's type, what that gives for 3)``, or
    ``("refused", the refusal's message, the type of the error that caused it)``."""
    try:
        loaded = _helper_sent_by_the_coordinator(sample)
    except exceptions.UnsendableValueError as error:
        return ("refused", str(error), type(error.__cause__))
    return ("loaded", loaded is sample, type(loaded) is type(sample), loaded(3))


@contextlib.contextmanager
def _helper_held_nowhere(
    _monkeypatch: pytest.MonkeyPatch, _sample: _HelperProxy
) -> Generator[None]:
    """No module holds the sample while the block runs."""
    yield


@contextlib.contextmanager
def _helper_held_at(
    monkeypatch: pytest.MonkeyPatch,
    sample: _HelperProxy,
    *,
    path: str = "proxied",
    module: str = "wp_proxied",
) -> Generator[None]:
    """Module ``module``, which ``sys.modules`` holds until the test ends, holds ``sample`` under
    the dotted ``path``, each part before the last a namespace of its own."""
    holder: object = _helper_imported_module(monkeypatch, "", module)
    *parts, last = path.split(".")
    for part in parts:
        inner = types.SimpleNamespace()
        setattr(holder, part, inner)
        holder = inner
    setattr(holder, last, sample)
    yield


@contextlib.contextmanager
def _helper_held_by_value(
    monkeypatch: pytest.MonkeyPatch, sample: _HelperProxy, *, module: str, registered: str
) -> Generator[None]:
    """Module ``module`` holds ``sample`` as ``proxied`` (``_helper_held_at``) while module
    ``registered``, ``module`` itself or a package of it, is registered with cloudpickle by value,
    as discovery registers the project's modules."""
    with _helper_held_at(monkeypatch, sample, module=module):
        held = sys.modules.get(registered) or _helper_imported_module(monkeypatch, "", registered)
        cloudpickle.register_pickle_by_value(held)
        try:
            yield
        finally:
            cloudpickle.unregister_pickle_by_value(held)


@contextlib.contextmanager
def _helper_held_in_main(monkeypatch: pytest.MonkeyPatch, sample: _HelperProxy) -> Generator[None]:
    """``__main__``, this program's own module, holds ``sample`` as ``proxied``."""
    monkeypatch.setattr(sys.modules["__main__"], "proxied", sample, raising=False)
    yield


@contextlib.contextmanager
def _helper_mapped_to_none(
    monkeypatch: pytest.MonkeyPatch, _sample: _HelperProxy
) -> Generator[None]:
    """``sys.modules`` maps ``wp_proxied`` to None, as it marks a module whose import must fail."""
    monkeypatch.setitem(cast("dict[str, object]", sys.modules), "wp_proxied", None)
    yield


@contextlib.contextmanager
def _helper_held_by_a_namespace(
    monkeypatch: pytest.MonkeyPatch, sample: _HelperProxy
) -> Generator[None]:
    """``sys.modules`` maps ``wp_proxied`` to a namespace, no module, that holds ``sample`` as
    ``proxied``, as a program can put any object in ``sys.modules``."""
    holder = types.SimpleNamespace(proxied=sample)
    monkeypatch.setitem(cast("dict[str, object]", sys.modules), "wp_proxied", holder)
    yield


@contextlib.contextmanager
def _helper_held_as_an_equal(
    monkeypatch: pytest.MonkeyPatch, sample: _HelperProxy
) -> Generator[None]:
    """Module ``wp_proxied`` holds as ``proxied`` another proxy, equal to ``sample`` but not it."""
    with _helper_held_at(monkeypatch, _HelperEqualProxy(sample.wrapped, sample.metadata)):
        yield


@contextlib.contextmanager
def _helper_held_behind_a_raising_getattr(
    monkeypatch: pytest.MonkeyPatch, _sample: _HelperProxy
) -> Generator[None]:
    """Module ``wp_proxied``'s ``__getattr__``, which looks up each name the module lacks, raises
    (``_helper_fail_to_load``), as a lazy module's does where its import fails."""
    vars(_helper_imported_module(monkeypatch, "", "wp_proxied"))["__getattr__"] = (
        _helper_fail_to_load
    )
    yield


# What holds a proxy while the coordinator's pickler sends it.
type _Hold = Callable[[pytest.MonkeyPatch, _HelperProxy], contextlib.AbstractContextManager[None]]


def _helper_refused(proxy: type[_HelperProxy], stands_for: str) -> tuple[object, ...]:
    """What ``_helper_sent_outcome`` gives, with the count of its own reductions, for a proxy of
    type ``proxy`` that advertises ``stands_for`` and that the pickler refuses: no binding holds
    it, and its own reduce raised once."""
    kind = f"{__name__}.{proxy.__qualname__} standing for {stands_for}"
    return ("refused", _UNBOUND_REFUSAL.format(kind=kind), NotImplementedError, 1)


# A proxy sent by reference (its own reduce never runs), or whole, with its own reduce, run once.
_REFERENCED: tuple[object, ...] = ("loaded", True, True, 1009, 0)
_WHOLE: tuple[object, ...] = ("loaded", False, True, 1009, 1)

# Each row of the plan's "Reference and fallback precedence" (`test_reference_lookup_and_own_type_
# fallback`): its id, the type of the sample proxy and the metadata it advertises, what holds it,
# and how the coordinator's pickler sends it (`_helper_sent_outcome`, with the count of its own
# reductions).
_PRECEDENCE: list[tuple[str, type[_HelperProxy], dict[str, object], _Hold, tuple[object, ...]]] = [
    ("zero-dots", _HelperReducibleProxy, _PROXIED, _helper_held_at, _REFERENCED),
    (
        "one-dot",
        _HelperReducibleProxy,
        {**_PROXIED, "__qualname__": "Holder.proxied"},
        functools.partial(_helper_held_at, path="Holder.proxied"),
        _REFERENCED,
    ),
    (
        "two-dots",
        _HelperReducibleProxy,
        {**_PROXIED, "__qualname__": "Outer.Inner.proxied"},
        functools.partial(_helper_held_at, path="Outer.Inner.proxied"),
        _REFERENCED,
    ),
    (
        "equal-but-not-identical",
        _HelperEqualProxy,
        _PROXIED,
        _helper_held_as_an_equal,
        _helper_refused(_HelperEqualProxy, "wp_proxied.proxied"),
    ),
    ("module-not-imported", _HelperReducibleProxy, _PROXIED, _helper_held_nowhere, _WHOLE),
    ("module-mapped-to-none", _HelperReducibleProxy, _PROXIED, _helper_mapped_to_none, _WHOLE),
    ("module-not-a-module", _HelperReducibleProxy, _PROXIED, _helper_held_by_a_namespace, _WHOLE),
    (
        "qualname-absent",
        _HelperReducibleProxy,
        {"__module__": "wp_proxied"},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "qualname-none",
        _HelperReducibleProxy,
        {**_PROXIED, "__qualname__": None},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "qualname-empty",
        _HelperReducibleProxy,
        {**_PROXIED, "__qualname__": ""},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "qualname-not-a-string",
        _HelperReducibleProxy,
        {**_PROXIED, "__qualname__": 5},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "qualname-of-a-local",
        _HelperRefusingProxy,
        {**_PROXIED, "__qualname__": "make.<locals>.proxied"},
        functools.partial(_helper_held_at, path="make.<locals>.proxied"),
        _helper_refused(_HelperRefusingProxy, "wp_proxied.make.<locals>.proxied"),
    ),
    (
        "qualname-with-an-empty-part",
        _HelperRefusingProxy,
        {**_PROXIED, "__qualname__": ".proxied"},
        functools.partial(_helper_held_at, path=".proxied"),
        _helper_refused(_HelperRefusingProxy, "wp_proxied..proxied"),
    ),
    (
        "module-name-none",
        _HelperReducibleProxy,
        {**_PROXIED, "__module__": None},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "module-name-empty",
        _HelperReducibleProxy,
        {**_PROXIED, "__module__": ""},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "module-name-not-a-string",
        _HelperReducibleProxy,
        {**_PROXIED, "__module__": 5},
        _helper_held_at,
        _WHOLE,
    ),
    (
        "module-name-unreadable",
        _HelperUnreadableModuleProxy,
        _PROXIED,
        _helper_held_at,
        _WHOLE,
    ),
    (
        "missing-part",
        _HelperRefusingProxy,
        {**_PROXIED, "__qualname__": "Holder.missing"},
        functools.partial(_helper_held_at, path="Holder.proxied"),
        _helper_refused(_HelperRefusingProxy, "wp_proxied.Holder.missing"),
    ),
    (
        "lookup-raises",
        _HelperReducibleProxy,
        _PROXIED,
        _helper_held_behind_a_raising_getattr,
        _WHOLE,
    ),
    (
        "main-module",
        _HelperRefusingProxy,
        {**_PROXIED, "__module__": "__main__"},
        _helper_held_in_main,
        _helper_refused(_HelperRefusingProxy, "__main__.proxied"),
    ),
    (
        "mp-main-module",
        _HelperRefusingProxy,
        {**_PROXIED, "__module__": "__mp_main__"},
        functools.partial(_helper_held_at, module="__mp_main__"),
        _helper_refused(_HelperRefusingProxy, "__mp_main__.proxied"),
    ),
    (
        "module-registered-by-value",
        _HelperRefusingProxy,
        _PROXIED,
        functools.partial(_helper_held_by_value, module="wp_proxied", registered="wp_proxied"),
        _helper_refused(_HelperRefusingProxy, "wp_proxied.proxied"),
    ),
    (
        "package-registered-by-value",
        _HelperRefusingProxy,
        {**_PROXIED, "__module__": "wp_package.proxied"},
        functools.partial(
            _helper_held_by_value, module="wp_package.proxied", registered="wp_package"
        ),
        _helper_refused(_HelperRefusingProxy, "wp_package.proxied.proxied"),
    ),
    (
        "importable-whose-reduce-raises",
        _HelperRefusingProxy,
        _PROXIED,
        _helper_held_at,
        _REFERENCED,
    ),
    (
        "imported-module-without-it-whose-reduce-works",
        _HelperReducibleProxy,
        _PROXIED,
        functools.partial(_helper_held_at, path="other"),
        _WHOLE,
    ),
    (
        "neither",
        _HelperRefusingProxy,
        _PROXIED,
        _helper_held_nowhere,
        _helper_refused(_HelperRefusingProxy, "wp_proxied.proxied"),
    ),
]


@pytest.mark.parametrize(
    ("proxy", "metadata", "hold", "expected"),
    [
        pytest.param(proxy, metadata, hold, expected, id=name)
        for name, proxy, metadata, hold, expected in _PRECEDENCE
    ],
)
def test_reference_lookup_and_own_type_fallback(
    monkeypatch: pytest.MonkeyPatch,
    proxy: type[_HelperProxy],
    metadata: dict[str, object],
    hold: _Hold,
    expected: tuple[object, ...],
) -> None:
    """A callable proxy that advertises a module and a qualified name goes by reference only where
    ``sys.modules`` maps that module, an actual module that is neither ``__main__`` nor
    ``__mp_main__`` and neither it nor a package of it registered by value, to a module that holds
    the proxy itself under that name, each dotted part followed, none empty, no part ``<locals>``;
    its own reduce then never runs, though it raises. An equal object there, a module that is
    absent, None or another object, a part that is missing or whose lookup raises, and a name that
    is absent, empty, not a string or unreadable make no reference: the proxy goes whole with its
    own reduce, run once, or, where that raises, the pickle raises the refusal, caused by that
    error, never the function it wraps. A proxy whose module or qualified name is not a non-empty
    string advertises neither, so pickle sends it as it sends any object. A name that is a
    subclass of ``str`` counts as the string it holds
    (``test_a_wrapper_advertising_str_subclass_names_goes_by_reference``)."""
    sample = proxy(_square, metadata)

    with hold(monkeypatch, sample):
        outcome = (*_helper_sent_outcome(sample), sample.reductions)

    assert outcome == expected, "the pickler should send the proxy as its row decides"


# The two orders of `staticmethod` and the `wrapt` decorator in `shared_wrappers.LIBRARY_SOURCE`:
# the function each class gives, whether two accesses give one object, and how the coordinator's
# pickler sends it (`_helper_sent_outcome`).
_DOTTED: list[tuple[str, Callable[[Any], Callable[[int], int]], bool, tuple[object, ...]]] = [
    (
        "stable",
        lambda library: library.Holder.static_square,
        True,
        ("loaded", True, True, 1009),
    ),
    (
        "rebound",
        lambda library: library.ReboundHolder.static_square,
        False,
        (
            "refused",
            _UNBOUND_REFUSAL.format(
                kind="BoundFunctionWrapper standing for wp_wlib.ReboundHolder.static_square"
            ),
            NotImplementedError,
        ),
    ),
]


@pytest.mark.parametrize(
    ("get", "stable", "expected"),
    [pytest.param(get, stable, expected, id=name) for name, get, stable, expected in _DOTTED],
)
def test_dotted_wrapper_reference_requires_identity(
    monkeypatch: pytest.MonkeyPatch,
    get: Callable[[Any], Callable[[int], int]],
    stable: bool,
    expected: tuple[object, ...],
) -> None:
    """A ``wrapt`` wrapper of a library's static method goes by reference through each part of its
    dotted qualified name only where the class gives the same object on each access: with
    ``staticmethod`` over the decorator it loads as itself and still adds 1000; with the decorator
    over ``staticmethod``, a new ``BoundFunctionWrapper`` on each access, equal to the one the
    class gives but not it, it is refused with ``exceptions.UnsendableValueError``, caused by the
    wrapper's own refusal, never sent as the function it wraps (which would give 9) and never
    matched by equality."""
    library = _helper_wrapt_library(monkeypatch)
    sample = get(library)

    assert (get(library) is sample) is stable, "the class should give this order's object"
    assert get(library) == sample, "the class should give an equal object on each access"
    assert _helper_sent_outcome(sample) == expected, "the pickler should send it as its row says"


@pytest.mark.parametrize(
    ("module_text", "qualname_text"),
    [
        pytest.param(_HelperText, str, id="module-a-str-subclass"),
        pytest.param(str, _HelperText, id="qualname-a-str-subclass"),
        pytest.param(_HelperText, _HelperText, id="both-str-subclasses"),
        pytest.param(
            _HelperHostileText, _HelperHostileText, id="str-subclasses-whose-methods-raise"
        ),
    ],
)
def test_a_wrapper_advertising_str_subclass_names_goes_by_reference(
    monkeypatch: pytest.MonkeyPatch, module_text: type[str], qualname_text: type[str]
) -> None:
    """A ``wrapt`` wrapper of a library that advertises its module or its qualified name, or both,
    as a subclass of ``str``, under which its module holds it, goes by reference as one that
    advertises plain strings does, and loads as itself, which still adds 1000: a name is a string
    whatever its own type, read through ``str``'s own methods, so a subclass's ``__hash__``,
    ``__eq__`` or ``split`` never runs. Were such a name taken for no name, the wrapper would go
    with its own reduce, which ``wrapt`` refuses."""
    library = _helper_wrapt_library(monkeypatch)
    sample = library.lsquare
    sample.__module__ = module_text("wp_wlib")
    sample.__qualname__ = qualname_text("lsquare")

    assert (type(sample.__module__), type(sample.__qualname__)) == (module_text, qualname_text), (
        "the wrapper should advertise the names of the row's types"
    )
    assert getattr(library, str.__str__(sample.__qualname__)) is sample, (
        "its module should hold the wrapper under the name it advertises"
    )
    assert _helper_sent_outcome(sample) == ("loaded", True, True, 1009), (
        "the wrapper should load as itself and still add 1000"
    )


# A project module whose class `Tools`, which a worker holds as a copy, reaches its subclass
# `Special` through an `__init_subclass__` registry, so the pickler sets its state in two steps
# and its subclass probe pickles each attribute, and holds `{fn}`, of `wp_wlib`, as `fn`.
_PROBED_WRAPPER = """\
import wp_wlib


class Tools:
    kinds = {{}}
    fn = {fn}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Tools.kinds[cls.__name__] = cls


class Special(Tools):
    pass
"""


def test_class_probe_preserves_a_wrapped_library_attribute(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A copy of a project class, sent by value, whose dictionary reaches its subclass, so the
    pickler's subclass probe pickles each of its attributes, and holds the library's ``lsquare``,
    a ``wrapt`` wrapper the library holds by its name, pickles: the probe sends the wrapper by
    reference, as the pickler does, and the class loads holding the wrapper itself, which adds
    1000. One holding a wrapper ``runtime()`` made, which no module holds by its name, is refused
    by the probe with ``exceptions.UnsendableValueError``, which names the attribute through its
    class, ``Tools.fn``. Were the probe to keep cloudpickle's ``isinstance``, the first would fail
    with the wrapper's own refusal, and the second would not name the attribute."""
    library = _helper_wrapt_library(monkeypatch)
    importable = _helper_held_copies(
        monkeypatch, _PROBED_WRAPPER.format(fn="wp_wlib.lsquare"), "wp_tools"
    )["Tools"]
    runtime = _helper_held_copies(
        monkeypatch, _PROBED_WRAPPER.format(fn="wp_wlib.runtime()"), "wp_runtime_tools"
    )["Tools"]
    two_steps = mocker.spy(executor_core, "_class_state_in_two_steps")

    loaded = _helper_sent_by_the_coordinator(importable)

    probed = [
        result
        for call, result in zip(two_steps.call_args_list, two_steps.spy_return_list, strict=True)
        if call.args[0] is importable
    ]
    assert probed and probed[0] is not None, "the probe should split the class's state"
    assert loaded is importable, "the class should load as the sender's"
    assert vars(loaded)["fn"] is library.lsquare, "the class should hold the wrapper itself"
    assert loaded.fn(3) == 1009, "the wrapper should still add 1000"
    with pytest.raises(exceptions.UnsendableValueError) as raised:
        _helper_sent_by_the_coordinator(runtime)
    assert two_steps.spy_exception is raised.value, "the probe should refuse the wrapper"
    assert str(raised.value) == _REFUSAL.format(binding="'Tools.fn'", kind=_RUNTIME_WRAPPER), (
        "the refusal should name the attribute through its class"
    )


# A project module whose function calls a function behind a `wrapt` decorator that adds 1000: the
# wrapper, a proxy, reports the function's class as its own `__class__` and forwards the
# function's attributes, and its own reduce raises.
_WRAPPED_GLOBAL = """\
import wrapt


@wrapt.decorator
def add_thousand(wrapped, instance, args, kwargs):
    return wrapped(*args, **kwargs) + 1000


@add_thousand
def nineteen():
    return 19


def call():
    return nineteen()
"""


def test_the_pickler_refuses_a_project_wrapper_it_cannot_send_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy of a project function whose global is a function behind a ``wrapt`` decorator that
    adds 1000, a wrapper that no module holds as the same object and whose own reduce raises, is
    refused by the Pivot pickler, as the coordinator sends a stage's call, with
    ``exceptions.UnsendableValueError``, which names the global, the wrapper's own type and the
    fix, caused by the wrapper's own refusal. The pickler never sends in its place the function it
    wraps, whose copy would return 19 where the project's copy returns 1019."""
    copies = _helper_held_copies(monkeypatch, _WRAPPED_GLOBAL, "wp_wrapped")

    with pytest.raises(exceptions.UnsendableValueError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(copies["call"])

    cause = raised.value.__cause__
    assert copies["call"]() == 1019, "the copy should call the wrapper, which adds 1000"
    assert str(raised.value) == _REFUSAL.format(
        binding="'nineteen'", kind="FunctionWrapper standing for wp_wrapped.nineteen"
    ), "the refusal should name the global, the wrapper's own type and the fix"
    assert (type(cause), str(cause)) == (
        NotImplementedError,
        "object proxy must define __reduce_ex__()",
    ), "the wrapper's own refusal should cause it"


@pytest.mark.parametrize(
    ("source", "sent"),
    [
        pytest.param("import wp_wlib\n\nW = wp_wlib.runtime()\n", True, id="runtime-wrapper"),
        pytest.param("from wp_wlib import lsquare\n", True, id="importable-wrapper"),
        pytest.param("import threading\n\nLOCK = threading.Lock()\n", False, id="lock"),
        pytest.param(
            "import threading\n\nLOCK = threading.Lock()\n\n\n"
            + "def value():\n    with LOCK:\n        return 1\n",
            False,
            id="lock-its-function-reads",
        ),
        pytest.param(
            "import threading\n\n\nclass Holder:\n    LOCK = threading.Lock()\n\n"
            + "    @staticmethod\n    def use(lock=LOCK):\n        return lock.locked()\n",
            False,
            id="lock-its-class-function-captures",
        ),
    ],
)
def test_module_trial_counts_a_wrapper_refusal_as_sent(
    monkeypatch: pytest.MonkeyPatch, source: str, sent: bool
) -> None:
    """The trial pickle of a module that cloudpickle pickles by value (``_pickles_alone``), with
    the coordinator's own pickler, counts the module as sent where the pickler refuses a runtime
    wrapper it holds, an object that advertises a function's name, with
    ``exceptions.UnsendableValueError``, which never leaves the trial, since the stage's own pickle
    then refuses the stage before it runs with that error, and where it sends the library's
    wrapper by reference. A module holding a lock, which pickles with neither, is not sent, also
    where a function of the module, or a static method of its class as its default, reads the lock:
    the trial counts only the refusal of an object that advertises a function's name, so a helper
    the worker imports by name that imports the module itself still loads it. The engine run's
    record keeps the answer. Were the trial to count the wrapper's refusal as not sent, the worker
    would not bind the module and the stage would run and fail in its body; were it to count the
    lock its function reads as refused, the stage's own pickle would carry the module and refuse
    the stage."""
    _helper_wrapt_library(monkeypatch)
    module = _helper_run_time_module(source, "wp_trial")
    trials: executor_core.PickleTrials = {}

    assert executor_core._pickles_alone(module, trials) is sent, "the trial should decide so"
    assert trials == {module: sent}, "the engine run's record should keep the answer"


def _helper_dump_error(
    obj: object,
    *,
    pickler: type[pickle.Pickler] = executor_core.Pickler,
    protocol: int | None = None,
) -> tuple[type[Exception], str] | None:
    """The type and the message of the error that ``pickler`` raises for ``obj`` at ``protocol``,
    or None where it pickles it."""
    try:
        pickler(io.BytesIO(), protocol=protocol).dump(obj)
    except Exception as error:  # noqa: BLE001 - the error's type and message are the outcome compared
        return type(error), str(error)
    return None


def _helper_wrapper_refused(binding: str) -> tuple[type[Exception], str]:
    """What ``_helper_dump_error`` gives where the pickler refuses a wrapper ``wp_wlib.runtime()``
    made, held through ``binding``."""
    return exceptions.UnsendableValueError, _REFUSAL.format(binding=binding, kind=_RUNTIME_WRAPPER)


# How cloudpickle refuses a lock, which the pickler keeps where the refusal does not apply.
_LOCK_REFUSED: tuple[type[Exception], str] = (TypeError, "cannot pickle '_thread.lock' object")

# Project modules whose function `call` reads, from outside its body, a wrapper `wp_wlib.runtime()`
# made or a lock, through each binding a function's code can read it through, and what the
# coordinator's pickle of a copy of `call` raises (`_helper_dump_error`).
_BINDINGS: list[tuple[str, str, tuple[type[Exception], str]]] = [
    (
        "global",
        "import wp_wlib\n\nW = wp_wlib.runtime()\n\n\ndef call():\n    return W(3)\n",
        _helper_wrapper_refused("'W'"),
    ),
    (
        "positional-default",
        "import wp_wlib\n\n\ndef call(fn=wp_wlib.runtime()):\n    return fn(3)\n",
        _helper_wrapper_refused("'fn'"),
    ),
    (
        "keyword-only-default",
        "import wp_wlib\n\n\ndef call(*, fn=wp_wlib.runtime()):\n    return fn(3)\n",
        _helper_wrapper_refused("'fn'"),
    ),
    (
        "closure",
        "import wp_wlib\n\n\ndef make(fn):\n    def call():\n        return fn(3)\n\n"
        + "    return call\n\n\ncall = make(wp_wlib.runtime())\n",
        _helper_wrapper_refused("'fn'"),
    ),
    (
        "list",
        "import wp_wlib\n\nHELD = [wp_wlib.runtime()]\n\n\ndef call():\n    return HELD[0](3)\n",
        _helper_wrapper_refused("'HELD[0]'"),
    ),
    (
        "tuple",
        "import wp_wlib\n\nHELD = (wp_wlib.runtime(),)\n\n\ndef call():\n    return HELD[0](3)\n",
        _helper_wrapper_refused("'HELD[0]'"),
    ),
    (
        "dict",
        "import wp_wlib\n\nTABLE = {'square': wp_wlib.runtime()}\n\n\n"
        + "def call():\n    return TABLE['square'](3)\n",
        _helper_wrapper_refused("'TABLE['square']'"),
    ),
    (
        "set",
        "import wp_wlib\n\nHELD = {wp_wlib.runtime()}\n\n\ndef call():\n    return len(HELD)\n",
        _helper_wrapper_refused("an element of 'HELD'"),
    ),
    (
        "frozenset",
        "import wp_wlib\n\nHELD = frozenset({wp_wlib.runtime()})\n\n\n"
        + "def call():\n    return len(HELD)\n",
        _helper_wrapper_refused("an element of 'HELD'"),
    ),
    (
        "partial-function",
        "import functools\n\nimport wp_wlib\n\nP = functools.partial(wp_wlib.runtime(), 3)\n\n\n"
        + "def call():\n    return P()\n",
        _helper_wrapper_refused("'P.func'"),
    ),
    (
        "partial-argument",
        "import functools\n\nimport wp_wlib\n\n\ndef apply(fn):\n    return fn(3)\n\n\n"
        + "P = functools.partial(apply, wp_wlib.runtime())\n\n\ndef call():\n    return P()\n",
        _helper_wrapper_refused("'P.args[0]'"),
    ),
    (
        "partial-keyword",
        "import functools\n\nimport wp_wlib\n\n\ndef apply(fn):\n    return fn(3)\n\n\n"
        + "P = functools.partial(apply, fn=wp_wlib.runtime())\n\n\ndef call():\n    return P()\n",
        _helper_wrapper_refused("'P.keywords['fn']'"),
    ),
    (
        "module-attribute",
        "import types\n\nimport wp_wlib\n\nheld = types.ModuleType('wp_held')\n"
        + "held.W = wp_wlib.runtime()\n\n\ndef call():\n    return held.W(3)\n",
        _helper_wrapper_refused("'wp_held.W'"),
    ),
    (
        "class-attribute",
        "import wp_wlib\n\n\nclass Named:\n    fn = wp_wlib.runtime()\n\n\n"
        + "def call():\n    return Named.fn(3)\n",
        _helper_wrapper_refused("'Named.fn'"),
    ),
    (
        "lock-read-directly",
        "import threading\n\nLOCK = threading.Lock()\n\n\ndef call():\n    return LOCK.locked()\n",
        (exceptions.UnsendableValueError, _REFUSAL.format(binding="'LOCK'", kind="_thread.lock")),
    ),
    (
        "wrapper-two-levels-down",
        "import wp_wlib\n\nHELD = [[wp_wlib.runtime()]]\n\n\ndef call():\n    return HELD[0][0](3)\n",
        (exceptions.UnsendableValueError, _UNBOUND_REFUSAL.format(kind=_RUNTIME_WRAPPER)),
    ),
    (
        "lock-inside-a-list",
        "import threading\n\nHELD = [threading.Lock()]\n\n\ndef call():\n    return HELD[0]\n",
        _LOCK_REFUSED,
    ),
    (
        "lock-in-a-module-not-read",
        "import threading\nimport types\n\nheld = types.ModuleType('wp_held')\n"
        + "held.LOCK = threading.Lock()\nheld.VALUE = 3\n\n\ndef call():\n    return held.VALUE\n",
        _LOCK_REFUSED,
    ),
]


@pytest.mark.parametrize(
    ("source", "expected"),
    [pytest.param(source, expected, id=name) for name, source, expected in _BINDINGS],
)
def test_the_refusal_names_the_binding_that_holds_the_object(
    monkeypatch: pytest.MonkeyPatch, source: str, expected: tuple[type[Exception], str]
) -> None:
    """The refusal names the binding through which a function the coordinator sends by value
    reaches the refused object: a global, a positional or keyword-only default or a closure
    variable by its name, an element of a list, a tuple, a dict, a set or a frozenset, or the
    function, an argument or a keyword of a ``functools.partial``, that one of those holds, an
    attribute of a module or a class sent by value through that module or class; and where none
    holds it, it says that a value the stage reads holds it. A lock that the function reads
    directly is refused so too; one reached only inside another value, a list or a module the
    function does not read the lock of, keeps cloudpickle's error."""
    _helper_wrapt_library(monkeypatch)
    call = _helper_held_copies(monkeypatch, source, "wp_reads")["call"]

    assert _helper_dump_error(call) == expected, "the pickle should fail as its row says"


# The head of a project module that holds a lock above what follows it.
_LOCK_ABOVE = "import threading\n\nLOCK = threading.Lock()\n\n\n"
# The refusal of that lock in module `wp_locked`, named through the module.
_LOCKED_MODULE_REFUSED: tuple[type[Exception], str] = (
    exceptions.UnsendableValueError,
    _REFUSAL.format(binding="'wp_locked.LOCK'", kind="_thread.lock"),
)

# Project modules that hold a lock above what reads it, each read the lock another way: as a global
# of a function of the module, of a method, a static method, a class method or a property getter
# of a class of the module, as a function's positional or keyword-only default or closure
# variable; or nothing reads it. And what the coordinator's pickle of the whole module raises
# (`_helper_dump_error`).
_MODULE_READERS: list[tuple[str, str, tuple[type[Exception], str]]] = [
    (
        "function",
        _LOCK_ABOVE + "def compute():\n    with LOCK:\n        return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "method",
        _LOCK_ABOVE
        + "class Worker:\n    def compute(self):\n        with LOCK:\n            return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "static-method",
        _LOCK_ABOVE
        + "class Worker:\n    @staticmethod\n    def compute():\n        with LOCK:\n"
        + "            return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "class-method",
        _LOCK_ABOVE
        + "class Worker:\n    @classmethod\n    def compute(cls):\n        with LOCK:\n"
        + "            return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "property",
        _LOCK_ABOVE
        + "class Worker:\n    @property\n    def compute(self):\n        with LOCK:\n"
        + "            return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "positional-default",
        _LOCK_ABOVE + "def compute(lock=LOCK):\n    with lock:\n        return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "keyword-only-default",
        _LOCK_ABOVE + "def compute(*, lock=LOCK):\n    with lock:\n        return 1\n",
        _LOCKED_MODULE_REFUSED,
    ),
    (
        "closure",
        _LOCK_ABOVE
        + "def make(lock):\n    def compute():\n        with lock:\n            return 1\n\n"
        + "    return compute\n\n\ncompute = make(LOCK)\n",
        _LOCKED_MODULE_REFUSED,
    ),
    ("read-by-nothing", _LOCK_ABOVE + "def compute():\n    return 1\n", _LOCK_REFUSED),
]


@pytest.mark.parametrize(
    ("source", "expected"),
    [pytest.param(source, expected, id=name) for name, source, expected in _MODULE_READERS],
)
def test_a_module_sent_whole_refuses_what_its_functions_read_wherever_it_stands(
    source: str, expected: tuple[type[Exception], str]
) -> None:
    """A module the coordinator sends whole by value pickles its attributes in the order the module
    defined them, so a lock it defines above the function that reads it reaches the pickle first;
    each function the module carries goes by value, so the pickler takes, before any attribute, what
    each of them reads directly: a function of the module, a method, a static method, a class
    method or a property getter of a class of the module, through a global, a default or a closure
    variable. Such a lock is refused, named through the module, as it is where the function comes
    first; a lock that no function of the module reads keeps pickle's own error. Were the reads
    taken only as the pickle reaches each function, every reader row would fail with pickle's
    error."""
    module = _helper_run_time_module(source, "wp_locked")

    assert _helper_dump_error(module) == expected, "the pickle should fail as its row says"


@pytest.mark.usefixtures("override_with_no_module_versions")
@pytest.mark.parametrize(
    "records",
    [
        pytest.param({}, id="without-a-version"),
        pytest.param({"wp_locked": "v1"}, id="with-a-version"),
    ],
)
def test_a_stage_pool_keeps_pickles_error_for_a_lock_its_module_function_reads(
    monkeypatch: pytest.MonkeyPatch, records: dict[str, str]
) -> None:
    """A stage's pool, which sends a module of the project whole as the coordinator does
    (``_JobPickler``), with a module version or without one, keeps pickle's own error for a lock
    that a function of the module reads, above which it stands: the override's ``PicklingError``,
    caused by pickle's ``TypeError``, not ``exceptions.UnsendableValueError``."""
    source = _LOCK_ABOVE + "def compute():\n    with LOCK:\n        return 1\n"
    module = _helper_run_time_module(source, "wp_locked")

    with pytest.raises(pickle.PicklingError) as raised:
        _helper_send(monkeypatch, module, records)

    cause = raised.value.__cause__
    assert (type(cause), str(cause)) == _LOCK_REFUSED, "pickle's own error should cause it"


# Project modules whose class `Holder`, which a worker holds as a copy and so sends by value
# without its module, holds a lock, `LOCK`, whose name sorts before that of a function of its own
# that captures it, one the pickle sends by value, so cloudpickle, which sends a class's entries in
# the order of their names, sends the lock first: a static method's positional default, a class
# method's keyword-only default, the closure variable of a function the class binds as a method,
# and a property getter's positional default; and the function `call`, which reads only `Holder`.
_CLASS_STATIC_DEFAULT = """\
import threading


class Holder:
    LOCK = threading.Lock()

    @staticmethod
    def use(lock=LOCK):
        return lock.locked()


def call():
    return Holder.use()
"""
_CLASS_METHOD_KEYWORD_DEFAULT = """\
import threading


class Holder:
    LOCK = threading.Lock()

    @classmethod
    def use(cls, *, lock=LOCK):
        return lock.locked()


def call():
    return Holder.use()
"""
_CLASS_METHOD_CLOSURE = """\
import threading


def bind(lock):
    def use(self):
        return lock.locked()

    return use


class Holder:
    LOCK = threading.Lock()
    use = bind(LOCK)


def call():
    return Holder().use()
"""
_CLASS_PROPERTY_DEFAULT = """\
import threading


class Holder:
    LOCK = threading.Lock()

    @property
    def locked(self, lock=LOCK):
        return lock.locked()


def call():
    return Holder().locked
"""


def _helper_assert_refuses_the_lock(error: BaseException, binding: str) -> None:
    """``error`` is the refusal, ``exceptions.UnsendableValueError``, of a lock held through
    ``binding``, caused by pickle's own error for the lock: it names the binding, the lock's own
    type and the fix."""
    message = str(error)
    assert type(error) is exceptions.UnsendableValueError, f"the lock should be refused: {error!r}"
    assert binding in message, f"the refusal should name {binding}: {message}"
    assert "_thread.lock" in message, f"the refusal should name the lock's own type: {message}"
    assert "inside the stage" in message, f"the refusal should give the fix: {message}"
    assert type(error.__cause__) is TypeError, "pickle's own error for the lock should cause it"


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_CLASS_STATIC_DEFAULT, id="static-method-positional-default"),
        pytest.param(_CLASS_METHOD_KEYWORD_DEFAULT, id="class-method-keyword-only-default"),
        pytest.param(_CLASS_METHOD_CLOSURE, id="method-closure"),
        pytest.param(_CLASS_PROPERTY_DEFAULT, id="property-getter-positional-default"),
    ],
)
def test_a_class_sent_by_value_refuses_a_lock_its_own_function_captures(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A copy of a project class, sent by value without its module and with no subclass, that holds
    a lock whose name sorts before that of a function of its own that the pickle sends by value
    and that captures the lock is refused with ``exceptions.UnsendableValueError``, named through
    the class, as its first binding: the pickler takes what each such function reads directly
    before any entry of the class's dictionary pickles. Were the reads taken only as the pickle
    reaches each function, the lock, which cloudpickle sends first, would fail with pickle's own
    error."""
    call = _helper_held_copies(monkeypatch, source, "wp_class_reads")["call"]

    with pytest.raises(pickle.PicklingError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(call)

    _helper_assert_refuses_the_lock(raised.value, "Holder.LOCK")


# Project modules whose class `Holder`, sent by value, reaches its subclass `Special` through an
# `__init_subclass__` registry, so the pickler's subclass probe pickles each entry of its
# dictionary: `Holder` holds a lock, `LOCK`, whose name sorts before that of its static method
# whose default captures it, or holds a class `Tools`, sent by value, that does; `call` reads only
# `Holder`.
_PROBED_CLASS_DEFAULT = """\
import threading


class Holder:
    kinds = {}
    LOCK = threading.Lock()

    @staticmethod
    def use(lock=LOCK):
        return lock.locked()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Holder.kinds[cls.__name__] = cls


class Special(Holder):
    pass


def call():
    return Holder.use()
"""
_PROBED_INNER_CLASS_DEFAULT = """\
import threading


class Tools:
    LOCK = threading.Lock()

    @staticmethod
    def use(lock=LOCK):
        return lock.locked()


class Holder:
    kinds = {}
    tools = Tools

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Holder.kinds[cls.__name__] = cls


class Special(Holder):
    pass


def call():
    return Holder.tools.use()
"""


@pytest.mark.parametrize(
    ("source", "binding"),
    [
        pytest.param(_PROBED_CLASS_DEFAULT, "Holder.LOCK", id="probed-class"),
        pytest.param(_PROBED_INNER_CLASS_DEFAULT, "Tools.LOCK", id="class-the-probe-reaches"),
    ],
)
def test_the_class_probe_refuses_a_lock_a_class_function_captures(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, source: str, binding: str
) -> None:
    """The subclass probe refuses a lock that a function a class sends by value captures, named
    through that class: a lock of the probed class itself, whose captures the pickler took before
    the probe ran, and a lock of a class sent by value that the probe reaches in the probed class's
    dictionary, whose captures the probe takes as it reaches that class, before its dictionary. Were
    the probe to take only the class's dictionary, the lock would fail with pickle's own error."""
    call = _helper_held_copies(monkeypatch, source, "wp_probed_reads")["call"]
    two_steps = mocker.spy(executor_core, "_class_state_in_two_steps")

    with pytest.raises(pickle.PicklingError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(call)

    assert two_steps.spy_exception is raised.value, "the probe should refuse the lock"
    _helper_assert_refuses_the_lock(raised.value, binding)


# A library that holds a lock, a function whose positional default is that lock, and a function
# whose closure holds it behind a `functools.wraps` decorator, each held by its module under its
# qualified name, so the pickle sends it by reference and never pickles what it captures.
_LOCK_LIBRARY = """\
import functools
import threading

LOCK = threading.Lock()


def use(lock=LOCK):
    return lock.locked()


def _with(lock):
    def decorate(func):
        @functools.wraps(func)
        def inner():
            return func(lock)

        return inner

    return decorate


@_with(LOCK)
def check(lock):
    return lock.locked()
"""


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "import threading\n\n\nclass Holder:\n    LOCK = threading.Lock()\n\n"
            + "    @staticmethod\n    def use():\n        return 1\n\n\n"
            + "def call():\n    return Holder.use()\n",
            id="read-by-nothing",
        ),
        pytest.param(
            "import wp_locklib\n\n\nclass Holder:\n    LOCK = wp_locklib.LOCK\n"
            + "    use = staticmethod(wp_locklib.use)\n\n\ndef call():\n    return Holder.use()\n",
            id="library-function-default",
        ),
        pytest.param(
            "import wp_locklib\n\n\nclass Holder:\n    LOCK = wp_locklib.LOCK\n"
            + "    check = staticmethod(wp_locklib.check)\n\n\n"
            + "def call():\n    return Holder.check()\n",
            id="library-function-closure",
        ),
    ],
)
def test_a_class_sent_by_value_keeps_pickles_error_for_a_lock_no_function_it_sends_captures(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A copy of a project class, sent by value, that holds a lock no function it sends by value
    captures keeps pickle's own error for the lock, not ``exceptions.UnsendableValueError``: where
    no function of it reads the lock, and where the class holds a library's function, sent by
    reference, whose own default or closure holds that same lock. Were the pickler to take the
    captures of every function the class holds, the library's function would make the lock read
    directly and refuse it."""
    _helper_imported_module(monkeypatch, _LOCK_LIBRARY, "wp_locklib")
    call = _helper_held_copies(monkeypatch, source, "wp_class_reads")["call"]

    with pytest.raises(TypeError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(call)

    assert "_thread.lock" in str(raised.value), "pickle's own error should name the lock"


@pytest.mark.usefixtures("override_with_no_module_versions")
def test_a_stage_pool_keeps_pickles_error_for_a_lock_a_class_function_captures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stage's pool (``_JobPickler``), which sends a class of the project by value as the
    coordinator does, keeps pickle's own error for a lock that a static method's default of the
    class captures: the override's ``PicklingError``, caused by pickle's ``TypeError``, not
    ``exceptions.UnsendableValueError``."""
    call = _helper_held_copies(monkeypatch, _CLASS_STATIC_DEFAULT, "wp_class_reads")["call"]

    with pytest.raises(pickle.PicklingError) as raised:
        _helper_send(monkeypatch, call, {})

    assert type(raised.value.__cause__) is TypeError, "pickle's own error should cause it"


def _helper_reduce_capture_from_table(
    calls: list[object], value: object
) -> tuple[type[int], tuple[int]]:
    calls.append(value)
    return int, (1009,)


def test_an_exact_type_dispatch_reducer_precedes_the_objects_own_reducer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = _HelperRefusingProxy(_square, _PROXIED)
    table_calls = list[object]()
    reducer = functools.partial(_helper_reduce_capture_from_table, table_calls)
    monkeypatch.setitem(executor_core.Pickler.dispatch_table, type(value), reducer)
    call = _helper_reader_over({"VALUE": value}, "read_value")

    loaded = _helper_sent_by_the_coordinator(call)

    assert loaded() == 1009, "the table's reduction should reconstruct the captured value"
    assert len(table_calls) == 1 and table_calls[0] is value, (
        "the exact-type dispatch reducer should run once, on the captured object itself"
    )
    assert value.reductions == 0, "the object's refusing reducer must never run"


_REDUCED_CAPTURE = """\
class Value:
    def __init__(self):
        self.reductions = 0
        self.offset = 1000
        self.items = []
        self.mapping = {{}}

    def __reduce_ex__(self, protocol):
        self.reductions += 1
        return {reduction}

    def __call__(self, x):
        return x * x + self.offset

    def append(self, value):
        self.items.append(value)

    def __setitem__(self, key, value):
        self.mapping[key] = value

{extra}

def set_state(value, state):
    value.offset = state["offset"]


VALUE = Value()


def call():
    return {expression}
"""


def _helper_loaded_capture(
    tmp_path: pathlib.Path, call: object, *, module_source: str
) -> tuple[int, str, str]:
    """Run a sent function in a fresh interpreter, with its original module available by name."""
    (tmp_path / "wp_reduced_capture.py").write_text(module_source)
    buffer = io.BytesIO()
    executor_core.Pickler(buffer).dump(call)
    payload = tmp_path / "capture.pickle"
    payload.write_bytes(buffer.getvalue())
    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            "import pathlib, pickle, sys; "
            + "call = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes()); print(repr(call()))",
            str(payload),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return ran.returncode, ran.stdout.strip(), ran.stderr


def test_a_direct_capture_uses_pickles_reduce_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """An absent __reduce_ex__ retains __reduce__, called once, and loads as a working callable."""
    source = """\
class Value:
    def __init__(self):
        self.reductions = 0

    def __getattribute__(self, name):
        if name == "__reduce_ex__":
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def __reduce__(self):
        self.reductions += 1
        return type(self), ()

    def __call__(self, x):
        return x * x + 1000


VALUE = Value()


def call():
    return VALUE(3)
"""
    with _helper_project_module(monkeypatch, source, "wp_reduced_capture") as module:
        found = _helper_loaded_capture(tmp_path, module.call, module_source=source)

    assert found == (0, "1009", ""), "the fallback should load and run in a fresh interpreter"
    assert module.VALUE.reductions == 1, "the successful pickle should run the fallback once"


@pytest.mark.parametrize(
    ("lookup", "cause"),
    [
        pytest.param(
            'if name in ("__reduce_ex__", "__reduce__"):\n            raise AttributeError(name)',
            pickle.PicklingError,
            id="neither-reduce-present",
        ),
        pytest.param(
            'if name == "__reduce_ex__":\n            raise RuntimeError("reduce lookup failed")',
            RuntimeError,
            id="reduce-ex-lookup-raises",
        ),
        pytest.param(
            'if name == "__reduce_ex__":\n            return None',
            TypeError,
            id="reduce-ex-is-none",
        ),
        pytest.param(
            'if name == "__reduce_ex__":\n            raise AttributeError(name)\n'
            + '        if name == "__reduce__":\n            return None',
            TypeError,
            id="reduce-is-none",
        ),
    ],
)
def test_a_direct_capture_refuses_a_failed_reduce_lookup(
    monkeypatch: pytest.MonkeyPatch, lookup: str, cause: type[Exception]
) -> None:
    source = (
        "class Value:\n    def __getattribute__(self, name):\n        "
        + lookup
        + "\n        return object.__getattribute__(self, name)\n\n\n"
        + "VALUE = Value()\n\n\ndef call():\n    return VALUE\n"
    )
    copies = _helper_held_copies(monkeypatch, source, "wp_reduced_capture")

    with pytest.raises(Exception) as raised:
        executor_core.Pickler(io.BytesIO()).dump(copies["call"])

    assert (type(raised.value), str(raised.value)) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'VALUE'", kind="wp_reduced_capture.Value"),
    ), "a failed own lookup should name the binding, own type and repair"
    assert type(raised.value.__cause__) is cause, "the actual lookup failure should cause it"


@pytest.mark.parametrize(
    ("reduction", "extra"),
    [
        pytest.param("(int,)", "", id="short-tuple"),
        pytest.param("(int, (), None, None, None, None, None)", "", id="seven-tuple"),
        pytest.param("(int, [])", "", id="non-tuple-arguments"),
        pytest.param("(3, ())", "", id="uncallable-first-item"),
        pytest.param("NotImplemented", "", id="not-implemented"),
        pytest.param("None", "", id="none"),
        pytest.param("(list, (), None, [])", "", id="list-items-not-iterator"),
        pytest.param("(dict, (), None, None, {})", "", id="dict-items-not-iterator"),
        pytest.param("(Value, (), {}, None, None, 3)", "", id="uncallable-state-setter"),
        pytest.param("'MISSING'", "", id="missing-global"),
        pytest.param(
            "object.__reduce_ex__(self, protocol)",
            "    @property\n    def __class__(self):\n        return int\n",
            id="newobj-wrong-own-class",
        ),
    ],
)
def test_a_direct_capture_refuses_an_invalid_reduce_value(
    monkeypatch: pytest.MonkeyPatch, reduction: str, extra: str
) -> None:
    source = _REDUCED_CAPTURE.format(reduction=reduction, extra=extra, expression="VALUE")
    copies = _helper_held_copies(monkeypatch, source, "wp_reduced_capture")

    assert _helper_dump_error(copies["call"]) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'VALUE'", kind="wp_reduced_capture.Value"),
    ), "an invalid reduction should name the directly read value, its own type and repair"
    assert copies["VALUE"].reductions == 1, "an invalid reduce value must not replay the reducer"


# Items iterators that define only `__next__`, which pickle advances without asking for an
# iterator first.
_NEXT_ONLY = """\
class NextOnly:
    def __init__(self, items):
        self.items = list(items)

    def __next__(self):
        if not self.items:
            raise StopIteration
        return self.items.pop(0)
"""


@pytest.mark.parametrize(
    ("reduction", "extra", "expression", "expected"),
    [
        pytest.param("(int, (1009,))", "", "VALUE", "1009", id="two-tuple"),
        pytest.param(
            '(Value, (), {"offset": 2000}, None, None, set_state)',
            "",
            "VALUE(3)",
            "2009",
            id="six-tuple-state-setter",
        ),
        pytest.param("'VALUE'", "", "VALUE(3)", "1009", id="global-string"),
        pytest.param(
            "(Value, (), None, iter((1, 2, 3)), iter((('a', 4), ('b', 5))))",
            "",
            "(VALUE.items, VALUE.mapping)",
            "([1, 2, 3], {'a': 4, 'b': 5})",
            id="listitems-and-dictitems-iterators",
        ),
        pytest.param(
            "(Value, (), None, NextOnly((1, 2, 3)), NextOnly((('a', 4), ('b', 5))))",
            _NEXT_ONLY,
            "(VALUE.items, VALUE.mapping)",
            "([1, 2, 3], {'a': 4, 'b': 5})",
            id="next-only-items-iterators",
        ),
    ],
)
def test_a_valid_direct_reduction_loads_without_replaying_or_consuming_items(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    reduction: str,
    extra: str,
    expression: str,
    expected: str,
) -> None:
    source = _REDUCED_CAPTURE.format(reduction=reduction, extra=extra, expression=expression)
    with _helper_project_module(monkeypatch, source, "wp_reduced_capture") as module:
        found = _helper_loaded_capture(tmp_path, module.call, module_source=source)

    assert found == (0, expected, ""), "the full reduce value should load in a fresh interpreter"
    assert module.VALUE.reductions == 1, "successful pickling should call the reducer once"


# A value that a function sent by value reads as its positional default, whose own reduction is
# valid but makes the C pickler read metadata through the value's own code: its `__class__` (a
# `copyreg.__newobj__` reduction), its `__module__` (a global's name) or the `__name__` of the
# callable its reduction names (`MAKE`). Each read of `READ` after the first raises: ordinary
# pickling reads each once.
_METADATA_READ_ONCE = """\
import copyreg


class Reads:
    READ = ""

    def __init__(self):
        self.reads = 0
        self.reductions = 0

    def __getattribute__(self, name):
        if name == type(self).READ:
            reads = object.__getattribute__(self, "reads") + 1
            object.__setattr__(self, "reads", reads)
            if reads != 1:
                raise RuntimeError(f"a second read of {{name}}")
        return object.__getattribute__(self, name)


class Make(Reads):
    READ = "__name__"

    def __call__(self):
        return Value()


class Value(Reads):
    READ = {read!r}

    def __reduce_ex__(self, protocol):
        self.reductions += 1
        return {reduction}

    def __call__(self, x):
        return x * x + 1000


MAKE = Make()
VALUE = Value()


def call(value=VALUE):
    return value(3)
"""


@pytest.mark.parametrize(
    ("read", "reduction", "reader"),
    [
        pytest.param("__class__", "copyreg.__newobj__, (type(self),)", "VALUE", id="newobj-class"),
        pytest.param("__module__", "'VALUE'", "VALUE", id="global-module"),
        pytest.param("", "MAKE, ()", "MAKE", id="constructor-name"),
    ],
)
def test_a_valid_direct_reduction_reads_its_metadata_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    read: str,
    reduction: str,
    reader: str,
) -> None:
    """The C pickler's checks of a valid own reduction read the metadata they need once, as in
    ordinary pickling, though the value's own code answers the read: the value goes and loads."""
    source = _METADATA_READ_ONCE.format(read=read, reduction=reduction)
    with _helper_project_module(monkeypatch, source, "wp_reduced_capture") as module:
        found = _helper_loaded_capture(tmp_path, module.call, module_source=source)

    assert found == (0, "1009", ""), "the value should load and run in a fresh interpreter"
    assert getattr(module, reader).reads == 1, "the pickle should read the metadata once"
    assert module.VALUE.reductions == 1, "successful pickling should call the reducer once"


# A value that `call` reads directly, whose own reduction is valid, after which its pickle fails:
# in its listitems iterator, once the pickler has memoized the value, at a part the override
# refuses, or at a part the pickler saves itself before it memoizes the value (a strided buffer,
# which pickle cannot write). `call` reads `Value` first, so the pickler memoizes the class and
# reaches nothing through its override between the value's reduction and either builtin failure.
_CHECKED_REDUCTION = """\
import pickle


class Broken:
    def __next__(self):
        raise RuntimeError("items failed")


class Part:
    def __init__(self):
        self.__qualname__ = "part"
        self.__module__ = "wp_checked_reduction"

    def __reduce_ex__(self, protocol):
        raise TypeError("a part that cannot be sent")


class Value(list):
    def __init__(self):
        self.part = Part()

    def __reduce_ex__(self, protocol):
        return {reduction}


VALUE = Value()


def call():
    return Value, VALUE
"""


@pytest.mark.parametrize(
    ("reduction", "expected"),
    [
        pytest.param(
            "Value, (), None, Broken()", (RuntimeError, "items failed"), id="memoized-value"
        ),
        pytest.param(
            "Value, (self.part,)",
            (
                exceptions.UnsendableValueError,
                _UNBOUND_REFUSAL.format(
                    kind="wp_checked_reduction.Part standing for wp_checked_reduction.part"
                ),
            ),
            id="part-the-override-refuses",
        ),
        pytest.param(
            "Value, (pickle.PickleBuffer(memoryview(bytearray(b'abcdef'))[::2]),)",
            (
                pickle.PicklingError,
                "PickleBuffer can not be pickled when pointing to a non-contiguous buffer",
            ),
            id="builtin-part-before-memo",
        ),
    ],
)
def test_a_failure_after_a_direct_reductions_checks_keeps_its_own_error(
    monkeypatch: pytest.MonkeyPatch, reduction: str, expected: tuple[type[Exception], str]
) -> None:
    """Only a failure of a directly read value's own reduction or of its checks refuses that
    value: a failure in what pickle then saves of it, by the override or by the pickler itself,
    before or after it memoizes the value, keeps its own error."""
    source = _CHECKED_REDUCTION.format(reduction=reduction)
    call = _helper_held_copies(monkeypatch, source, "wp_checked_reduction")["call"]

    assert _helper_dump_error(call) == expected, "the later failure should keep its own error"


_ORDERED_CAPTURES = (
    _LOCK_ABOVE
    + "BOX = [LOCK]\n\n\ndef helper():\n    return LOCK.locked()\n\n\n"
    + "FUNCS = [helper]\n\n\n"
)


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param("(BOX[0].locked(), helper())", id="container-before-helper"),
        pytest.param("(BOX[0].locked(), FUNCS[0]())", id="helper-only-inside-list"),
        pytest.param("(helper(), BOX[0].locked())", id="helper-before-container-control"),
    ],
)
def test_a_direct_read_refuses_a_lock_independently_of_capture_order(
    monkeypatch: pytest.MonkeyPatch, expression: str
) -> None:
    source = _ORDERED_CAPTURES + f"def call():\n    return {expression}\n"
    call = _helper_held_copies(monkeypatch, source, "wp_ordered_reads")["call"]

    assert _helper_dump_error(call) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'LOCK'", kind="_thread.lock"),
    ), "a later helper's direct read should refuse the same lock by name"


@pytest.mark.parametrize(
    ("subclasses", "binding"),
    [
        pytest.param("", "'Outer.A'", id="nested-class"),
        pytest.param("class Child(Outer):\n    pass\n\n\n", "'Outer.A'", id="subclass-probe"),
    ],
)
def test_a_failed_dump_reaches_a_nested_classes_direct_read(
    monkeypatch: pytest.MonkeyPatch, subclasses: str, binding: str
) -> None:
    source = (
        _LOCK_ABOVE
        + "class Outer:\n    A = LOCK\n\n    class Inner:\n"
        + "        @staticmethod\n        def use(lock=LOCK):\n            return lock.locked()\n\n\n"
        + subclasses
        + "def call():\n    return Outer.Inner.use()\n"
    )
    call = _helper_held_copies(monkeypatch, source, "wp_nested_reads")["call"]

    assert _helper_dump_error(call) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding=binding, kind="_thread.lock"),
    ), "the failed dump and its subclass probe should reach the nested method's default"


def test_a_failed_dump_does_not_replace_the_first_failure_with_a_later_direct_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = (
        _LOCK_ABOVE
        + "BOX = [threading.Lock()]\n\n\ndef helper():\n    return LOCK.locked()\n\n\n"
        + "def call():\n    return BOX, helper()\n"
    )
    call = _helper_held_copies(monkeypatch, source, "wp_ordered_reads")["call"]

    assert _helper_dump_error(call) == _LOCK_REFUSED, (
        "a later directly read lock must not replace the first lock, which is only contained"
    )


def test_a_lock_only_inside_a_capture_keeps_pickles_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _ORDERED_CAPTURES + "def call():\n    return BOX[0].locked()\n"
    call = _helper_held_copies(monkeypatch, source, "wp_ordered_reads")["call"]

    assert _helper_dump_error(call) == _LOCK_REFUSED, (
        "a helper never sent by value must not make the contained lock read directly"
    )


def test_a_failed_pickle_never_replays_a_stateful_reducer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
class Counted:
    def __init__(self):
        self.reductions = 0

    def __reduce_ex__(self, protocol):
        self.reductions += 1
        return int, (1009,)


class Value(Counted):
    def __reduce_ex__(self, protocol):
        self.reductions += 1
        if self.reductions != 1:
            return int, (1009,)
        raise TypeError("first reduction cannot send the value")


COUNTED = Counted()
VALUE = Value()
BOX = [VALUE]


def helper():
    return VALUE


def call():
    return COUNTED, BOX, helper()
"""
    copies = _helper_held_copies(monkeypatch, source, "wp_stateful_reduce")

    found = _helper_dump_error(copies["call"])

    assert (copies["COUNTED"].reductions, copies["VALUE"].reductions) == (1, 1), (
        "neither a successful nor a failed reducer may be replayed to diagnose the failure"
    )
    assert found == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'VALUE'", kind="wp_stateful_reduce.Value"),
    ), "the single attempt should discover the later helper's direct read"


def test_a_failed_dump_that_cannot_finish_keeps_the_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
FIRST_ERROR = TypeError("first reduce failed")


class Value:
    def __reduce_ex__(self, protocol):
        raise FIRST_ERROR


class BrokenItems:
    def __next__(self):
        raise RuntimeError("later iterator failed")


class Later:
    def __reduce_ex__(self, protocol):
        return list, (), None, BrokenItems()


VALUE = Value()
BOX = [VALUE]
LATER = Later()


def helper():
    return VALUE


def call():
    return BOX, helper(), LATER
"""
    copies = _helper_held_copies(monkeypatch, source, "wp_incomplete_dump")

    with pytest.raises(TypeError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(copies["call"])

    assert raised.value is copies["FIRST_ERROR"], "an incomplete dump must keep the first exception"
    assert str(raised.value) == "first reduce failed", "the first error must stay unchanged"


def test_a_stage_pool_does_not_continue_after_an_own_reduce_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _ORDERED_CAPTURES + "def call():\n    return BOX, helper()\n"
    call = _helper_held_copies(monkeypatch, source, "wp_ordered_reads")["call"]

    with pytest.raises(TypeError) as raised:
        executor_core._JobPickler(io.BytesIO(), {}, queue_first=False).dump(call)

    assert (type(raised.value), str(raised.value)) == _LOCK_REFUSED, (
        "the stage pool should keep pickle's error without continuing past the failure"
    )


@pytest.mark.parametrize(
    ("enclosed", "previous", "expected"),
    [
        pytest.param(
            False,
            None,
            _REFUSAL.format(binding="'LOCK'", kind="_thread.lock"),
            id="top-level",
        ),
        pytest.param(False, "first refusal", "first refusal", id="first-refusal-wins"),
        pytest.param(True, None, None, id="enclosed-call-has-no-receiver"),
    ],
)
def test_only_a_top_level_stage_call_records_a_late_direct_read_refusal(
    monkeypatch: pytest.MonkeyPatch, enclosed: bool, previous: str | None, expected: str | None
) -> None:
    source = _ORDERED_CAPTURES + "def call():\n    return BOX, helper()\n"
    function = _helper_held_copies(monkeypatch, source, "wp_ordered_reads")["call"]
    call = executor_core.StageCall()
    call.refusal = previous
    item = loky.process_executor._CallItem(1, call, (function,), {})
    sent = [item] if enclosed else item

    assert _helper_dump_error(sent) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'LOCK'", kind="_thread.lock"),
    ), "the completed bindings should replace the lock's generic sending error"
    assert call.refusal == expected, "only the first refusal of a top-level call should be recorded"


# A value whose own reduction has a valid shape and a header pickle cannot resolve: a global its
# module does not hold, a `copyreg.__newobj__` class its own `__class__` does not report, or a
# constructor whose `__name__` read raises (`NAMELESS`). `BOX` holds it, and `helper`, which reads
# it directly, follows `BOX`, is held only by `FUNCS`, or comes first.
_INVALID_HEADER = """\
class Nameless:
    def __getattribute__(self, name):
        if name == "__name__":
            raise RuntimeError("the constructor's name cannot be read")
        return object.__getattribute__(self, name)

    def __call__(self):
        return Value()


class Value:
    def __reduce_ex__(self, protocol):
        return {reduction}

    def __call__(self, x):
        return x * x + 1000
{extra}

NAMELESS = Nameless()
VALUE = Value()
BOX = [VALUE]


def helper():
    return VALUE(3)


FUNCS = [helper]


def call():
    return {expression}
"""

# Each invalid header of `_INVALID_HEADER`: the reduction, what the value's class adds, and the type
# of the error pickle raises for it.
_INVALID_HEADERS = [
    pytest.param("'MISSING'", "", pickle.PicklingError, id="missing-global"),
    pytest.param(
        "object.__reduce_ex__(self, protocol)",
        "\n    @property\n    def __class__(self):\n        return int\n",
        pickle.PicklingError,
        id="newobj-wrong-own-class",
    ),
    pytest.param("NAMELESS, ()", "", RuntimeError, id="constructor-name-raises"),
]


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param("BOX, helper()", id="container-before-helper"),
        pytest.param("BOX, FUNCS[0]()", id="helper-only-inside-list"),
        pytest.param("helper(), BOX", id="helper-before-container-control"),
    ],
)
@pytest.mark.parametrize(("reduction", "extra", "cause"), _INVALID_HEADERS)
def test_a_direct_read_refuses_an_invalid_reduction_header_independently_of_capture_order(
    monkeypatch: pytest.MonkeyPatch,
    reduction: str,
    extra: str,
    cause: type[Exception],
    expression: str,
) -> None:
    """A value whose own reduction pickle cannot resolve is refused by name, caused by pickle's own
    error, where a helper sent by value reads it directly, whether the pickle reaches the helper
    before or after a list that holds the value, or only through a list."""
    source = _INVALID_HEADER.format(reduction=reduction, extra=extra, expression=expression)
    call = _helper_held_copies(monkeypatch, source, "wp_invalid_header")["call"]

    with pytest.raises(Exception) as raised:
        executor_core.Pickler(io.BytesIO()).dump(call)

    assert (type(raised.value), str(raised.value)) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'VALUE'", kind="wp_invalid_header.Value"),
    ), "the helper's direct read should refuse the value by name in every order"
    assert type(raised.value.__cause__) is cause, "pickle's own error should cause the refusal"


@pytest.mark.parametrize(("reduction", "extra", "cause"), _INVALID_HEADERS)
def test_an_invalid_reduction_header_only_inside_a_capture_keeps_pickles_error(
    monkeypatch: pytest.MonkeyPatch, reduction: str, extra: str, cause: type[Exception]
) -> None:
    """A value whose own reduction pickle cannot resolve, which no function sent by value reads
    directly, keeps the error that cloudpickle's own pickler raises for it."""
    source = _INVALID_HEADER.format(reduction=reduction, extra=extra, expression="BOX")
    call = _helper_held_copies(monkeypatch, source, "wp_invalid_header")["call"]

    found = _helper_dump_error(call)

    assert found is not None and found[0] is cause, f"pickle's own error should stand: {found}"
    assert found == _helper_dump_error(
        call, pickler=cloudpickle.Pickler, protocol=cloudpickle.DEFAULT_PROTOCOL
    ), "the error should be the one cloudpickle's pickler raises"


@pytest.mark.parametrize(
    "subclasses",
    [
        pytest.param("", id="nested-class"),
        pytest.param("class Child(Outer):\n    pass\n\n\n", id="subclass-probe"),
    ],
)
def test_a_failed_dump_reaches_a_later_direct_read_past_a_class_value_with_an_invalid_header(
    monkeypatch: pytest.MonkeyPatch, subclasses: str
) -> None:
    """A class sent by value, with or without a subclass its probe looks for, holds a value whose
    own reduction names a global its module does not hold: the same pickle, and the probe, go on
    to the later helper that reads the value directly, which refuses it by the class's binding."""
    source = (
        "class Value:\n    def __reduce_ex__(self, protocol):\n        return 'MISSING'\n\n\n"
        + "VALUE = Value()\n\n\nclass Outer:\n    A = VALUE\n\n\n"
        + subclasses
        + "def helper():\n    return VALUE\n\n\ndef call():\n    return Outer, helper()\n"
    )
    call = _helper_held_copies(monkeypatch, source, "wp_class_header")["call"]

    assert _helper_dump_error(call) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'Outer.A'", kind="wp_class_header.Value"),
    ), "the pickle and its subclass probe should go on to the later direct read"


# Values that `call`, a function of a project module, reads directly, whose own reductions take
# each form pickle loads in its own way: `copyreg.__newobj__` (`PLAIN`), `copyreg.__newobj_ex__`
# (`KEYWORD`) and a dotted global (`NAMED`, held as `Holder.NAMED`). Each class's metaclass records
# each read of `__new__` through it, which pickle's own loads of the first two never make.
_REDUCTION_FORMS = """\
class Counting(type):
    def __getattribute__(cls, name):
        if name == "__new__":
            NEW_READS.append(name)
        return type.__getattribute__(cls, name)


NEW_READS = []


class Plain(metaclass=Counting):
    def __init__(self):
        self.offset = 1000


class Keyword(metaclass=Counting):
    def __init__(self, *, offset):
        self.offset = offset

    def __getnewargs_ex__(self):
        return (), {"offset": self.offset}


class Named(metaclass=Counting):
    offset = 3000

    def __reduce_ex__(self, protocol):
        return "Holder.NAMED"


class Holder:
    NAMED = Named()


PLAIN = Plain()
KEYWORD = Keyword(offset=2000)
NAMED = Holder.NAMED


def call():
    return PLAIN.offset + KEYWORD.offset + NAMED.offset
"""


@pytest.mark.parametrize("protocol", [-1, *range(pickle.HIGHEST_PROTOCOL + 1)])
def test_each_direct_reduction_form_loads_as_pickle_loads_it_at_each_protocol(
    monkeypatch: pytest.MonkeyPatch, protocol: int
) -> None:
    """Values whose own reductions take each form pickle loads in its own way load as pickle loads
    them, at each protocol: a class whose metaclass answers ``__new__`` is built with no read of it
    through the metaclass, and a dotted global loads as the object its module holds."""
    with _helper_project_module(monkeypatch, _REDUCTION_FORMS, "wp_reduction_forms") as module:
        buffer = io.BytesIO()
        executor_core.Pickler(buffer, protocol).dump(module.call)
        module.NEW_READS.clear()
        loaded = pickle.loads(buffer.getvalue())

        assert loaded() == 6000, "each value should load with its state"
        assert module.NEW_READS == [], "no load should read __new__ through the metaclass"
        assert loaded.__globals__["NAMED"] is module.NAMED, "the global should load as itself"


# A value whose own reduction passes its arguments as a tuple subclass whose iteration and length
# raise, to its class or to `copyreg.__newobj__`: pickle saves and loads that tuple itself.
_TUPLE_SUBCLASS_ARGUMENTS = """\
import copyreg


class Arguments(tuple):
    def __iter__(self):
        raise RuntimeError("the arguments were iterated")

    def __len__(self):
        raise RuntimeError("the arguments were measured")


class Keywords(dict):
    def keys(self):
        raise RuntimeError("the keywords were enumerated")

    def __getitem__(self, key):
        raise RuntimeError("a keyword was read through its class")

    def __reduce_ex__(self, protocol):
        return Keywords, (), None, None, iter(dict.items(self))


class Value:
    def __new__(cls, offset=0):
        value = object.__new__(cls)
        value.offset = offset
        return value

    def __init__(self, offset):
        self.offset = offset

    def __reduce_ex__(self, protocol):
        return {reduction}


VALUE = Value(1000)


def call():
    return VALUE.offset + 9
"""


@pytest.mark.parametrize(
    "reduction",
    [
        pytest.param("Value, Arguments((self.offset,))", id="call"),
        pytest.param(
            "copyreg.__newobj__, Arguments((Value,)), {'offset': self.offset}", id="newobj"
        ),
        pytest.param(
            "copyreg.__newobj_ex__, (Value, Arguments(()), Keywords(offset=self.offset))",
            id="newobj-ex-native-arguments-and-keywords",
        ),
    ],
)
def test_a_direct_reduction_with_tuple_subclass_arguments_loads_without_iterating_them(
    monkeypatch: pytest.MonkeyPatch, reduction: str
) -> None:
    """A value whose own reduction passes a tuple subclass as its arguments goes and loads as
    pickle sends and loads it: neither side iterates or measures the tuple through its class."""
    source = _TUPLE_SUBCLASS_ARGUMENTS.format(reduction=reduction)
    with _helper_project_module(monkeypatch, source, "wp_tuple_arguments") as module:
        loaded = _helper_sent_by_the_coordinator(module.call)

    assert loaded() == 1009, "the value should load from the tuple's own items"


# An extension code that no other test registers with `copyreg`.
_EXTENSION_CODE = 2_147_000_001


def test_a_direct_global_reduction_goes_by_its_copyreg_extension_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A value whose own reduction names a global that ``copyreg`` registers an extension code for
    goes by that code, as pickle sends it: it loads while the code is registered, and once the
    code is removed, its load fails as the load of pickle's own pickle of it does."""
    with _helper_project_module(monkeypatch, _REDUCTION_FORMS, "wp_reduction_forms") as module:
        copyreg.add_extension("wp_reduction_forms", "Holder.NAMED", _EXTENSION_CODE)
        try:
            buffer = io.BytesIO()
            executor_core.Pickler(buffer).dump(module.call)
            standard = pickle.dumps(module.NAMED)
            loaded = pickle.loads(buffer.getvalue())
        finally:
            copyreg.remove_extension("wp_reduction_forms", "Holder.NAMED", _EXTENSION_CODE)
        removed = list[str]()
        for data in (buffer.getvalue(), standard):
            with pytest.raises(ValueError) as raised:
                pickle.loads(data)
            removed.append(str(raised.value))

    assert loaded() == 6000, "the value should load while the code is registered"
    assert removed == [f"unregistered extension code {_EXTENSION_CODE}"] * 2, (
        "both loads should look the removed code up"
    )


# A value that only a list holds, whose own reduction names a global that is not ASCII, which
# pickle names only from protocol 3.
_NON_ASCII_GLOBAL = """\
class Value:
    def __reduce_ex__(self, protocol):
        return "VALUÉ"


VALUÉ = Value()
BOX = [VALUÉ]


def call():
    return BOX
"""


@pytest.mark.parametrize("protocol", [-1, *range(pickle.HIGHEST_PROTOCOL + 1)])
def test_a_global_reduction_inside_a_capture_keeps_pickles_rule_for_each_protocol(
    monkeypatch: pytest.MonkeyPatch, protocol: int
) -> None:
    """A value only inside a capture whose own reduction names a global that is not ASCII pickles,
    or fails with the same error, at each protocol as with cloudpickle's pickler."""
    with _helper_project_module(monkeypatch, _NON_ASCII_GLOBAL, "wp_non_ascii") as module:
        found = _helper_dump_error(module.call, protocol=protocol)
        standard = _helper_dump_error(module.call, pickler=cloudpickle.Pickler, protocol=protocol)

    assert found == standard, "both picklers should give the same outcome"
    assert (found is None) == (protocol < 0 or protocol >= 3), (
        f"only protocol 3 and later, including the highest selected by -1, name it: {found}"
    )


@final
class _HelperMisleadingProtocol(int):
    @override
    def __int__(self) -> int:
        return 2


@final
class _HelperIndexedProtocol:
    def __init__(self) -> None:
        self.calls = 0

    def __index__(self) -> int:
        self.calls += 1
        assert self.calls == 1, "the protocol conversion must not be replayed"
        return 5


_PROTOCOL_PICKLERS = (
    (pickle.Pickler, "stdlib", pickle.DEFAULT_PROTOCOL),
    (cloudpickle.Pickler, "cloudpickle", cloudpickle.DEFAULT_PROTOCOL),
    (executor_core.Pickler, "pivot", cloudpickle.DEFAULT_PROTOCOL),
)
_HEADER_BEARING_PROTOCOLS = (
    *[(value, value, f"native-{value}") for value in range(2, 6)],
    (-1, 5, "negative-one"),
    (-2, 5, "negative-two"),
    (_HelperMisleadingProtocol(5), 5, "int-subclass-five"),
    (_HelperMisleadingProtocol(-2), 5, "int-subclass-negative"),
)
_PROTOCOL_VALUE = """\
class Value:
    def __init__(self):
        self.protocols = []

    def __reduce_ex__(self, protocol):
        self.protocols.append(protocol)
        return int, (1009,)
"""


@pytest.mark.parametrize(
    ("pickler", "protocol", "selected"),
    [
        pytest.param(pickler, protocol, selected, id=f"{name}-{case}")
        for pickler, name, default in _PROTOCOL_PICKLERS
        for protocol, selected, case in [
            (None, default, "default"),
            (0, 0, "native-0"),
            (1, 1, "native-1"),
            *_HEADER_BEARING_PROTOCOLS,
        ]
    ],
)
def test_an_accepted_protocol_reaches_the_reducer_and_stream_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    protocol: int | None,
    selected: int,
    pickler: type[pickle.Pickler],
) -> None:
    value = _helper_held_copies(monkeypatch, _PROTOCOL_VALUE, "wp_protocol")["Value"]()
    buffer = io.BytesIO()

    pickler(buffer, protocol=protocol).dump(value)

    assert value.protocols == [selected], "the reducer must receive the C-selected protocol once"
    assert pickle.loads(buffer.getvalue()) == 1009, "the selected reduction must load whole"


@pytest.mark.parametrize(
    ("pickler", "protocol", "selected"),
    [
        pytest.param(pickler, protocol, selected, id=f"{name}-{case}")
        for pickler, name, default in _PROTOCOL_PICKLERS
        for protocol, selected, case in [
            (None, default, "default"),
            *_HEADER_BEARING_PROTOCOLS,
        ]
    ],
)
def test_a_header_bearing_protocol_emits_the_c_selected_stream_header(
    monkeypatch: pytest.MonkeyPatch,
    protocol: int | None,
    selected: int,
    pickler: type[pickle.Pickler],
) -> None:
    value = _helper_held_copies(monkeypatch, _PROTOCOL_VALUE, "wp_protocol")["Value"]()
    buffer = io.BytesIO()

    pickler(buffer, protocol=protocol).dump(value)

    assert value.protocols == [selected], "the reducer must receive the C-selected protocol once"
    assert pickle.loads(buffer.getvalue()) == 1009, "the selected reduction must load whole"
    assert buffer.getvalue()[:2] == bytes((0x80, selected)), (
        "the stream and reducer must use the same protocol"
    )


def test_an_int_subclass_protocol_uses_the_c_selected_reduction_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
import copyreg


NEW_READS = []


class Meta(type):
    def __getattribute__(cls, name):
        if name == "__new__":
            NEW_READS.append(name)
        return super().__getattribute__(name)


class Value(metaclass=Meta):
    def __new__(cls, *, value):
        obj = object.__new__(cls)
        obj.value = value
        return obj

    def __reduce_ex__(self, protocol):
        return copyreg.__newobj_ex__, (Value, (), {"value": 1009})


VALUE = Value(value=1009)


def call():
    return VALUE.value
"""
    copies = _helper_held_copies(monkeypatch, source, "wp_protocol_header")
    buffer = io.BytesIO()
    copies["NEW_READS"].clear()

    executor_core.Pickler(buffer, protocol=_HelperMisleadingProtocol(5)).dump(copies["call"])
    loaded = pickle.loads(buffer.getvalue())

    assert loaded() == 1009, "the NEWOBJ_EX reduction must load its keyword arguments"
    assert copies["NEW_READS"] == [], "protocol 5 headers must not read __new__ via the metaclass"


def test_an_index_protocol_is_interpreted_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    source = (
        "class Value:\n    def __reduce_ex__(self, protocol):\n        return int, (protocol,)\n"
    )
    value = _helper_held_copies(monkeypatch, source, "wp_protocol")["Value"]()
    protocol = _HelperIndexedProtocol()
    buffer = io.BytesIO()

    executor_core.Pickler(buffer, protocol=cast("int", cast("object", protocol))).dump(value)

    assert (protocol.calls, pickle.loads(buffer.getvalue())) == (1, 5), (
        "C integer interpretation must run once and reach the reducer"
    )


@pytest.mark.parametrize(
    ("protocol", "with_callback"),
    [
        pytest.param(pickle.HIGHEST_PROTOCOL + 1, False, id="unsupported"),
        pytest.param("5", False, id="noninteger"),
        pytest.param(1 << 100, False, id="overflow"),
        pytest.param(4, True, id="incompatible-buffer-callback"),
    ],
)
def test_a_refused_protocol_keeps_the_c_constructor_error(
    protocol: object, with_callback: bool
) -> None:
    standard_buffer = io.BytesIO()
    buffer = io.BytesIO()
    buffers = list[pickle.PickleBuffer]()
    callback = buffers.append if with_callback else None
    with pytest.raises((ValueError, TypeError, OverflowError)) as standard:
        pickle.Pickler(standard_buffer, protocol=cast("int", protocol), buffer_callback=callback)

    with pytest.raises(type(standard.value)) as raised:
        executor_core.Pickler(buffer, protocol=cast("int", protocol), buffer_callback=callback)

    assert str(raised.value) == str(standard.value), "C constructor refusals must stay unchanged"
    assert (buffer.getvalue(), buffers) == (b"", []), "a refused constructor must send nothing"


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        pytest.param(
            "BOX",
            "Could not pickle object as excessively deep recursion required.",
            id="nested-only",
        ),
        pytest.param(
            "VALUE",
            _REFUSAL.format(binding="'VALUE'", kind="wp_recursion.Value"),
            id="direct",
        ),
        pytest.param(
            "BOX, helper()",
            _REFUSAL.format(binding="'VALUE'", kind="wp_recursion.Value"),
            id="late-direct",
        ),
    ],
)
@pytest.mark.parametrize("stage_task", [False, True], ids=["function", "stage-task"])
def test_a_reducers_recursion_error_keeps_its_outward_contract_without_replay(
    monkeypatch: pytest.MonkeyPatch, expression: str, expected: str, stage_task: bool
) -> None:
    source = """\
ERROR = RecursionError("own reducer exhausted recursion")


class Value:
    def __init__(self):
        self.reductions = 0

    def __reduce_ex__(self, protocol):
        self.reductions += 1
        raise ERROR


VALUE = Value()
BOX = [VALUE]


def helper():
    return VALUE


"""
    copies = _helper_held_copies(
        monkeypatch, source + f"def call():\n    return {expression}\n", "wp_recursion"
    )
    sent: object = copies["call"]
    if stage_task:
        sent = loky.process_executor._CallItem(1, executor_core.StageCall(), (sent,), {})
    with pytest.raises(pickle.PicklingError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(sent)

    assert str(raised.value) == expected, "only directly read failures should be contextualized"
    assert raised.value.__cause__ is copies["ERROR"], "the original recursion error must cause it"
    assert copies["VALUE"].reductions == 1, "diagnosis must not replay the failed reducer"


def test_a_nested_reducers_type_error_ignores_its_reported_recursion_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
CLASS_READS = []


class ReportedRecursionError(TypeError):
    @property
    def __class__(self):
        CLASS_READS.append("__class__")
        return RecursionError


ERROR = ReportedRecursionError("own reducer cannot send the value")


class Value:
    def __init__(self):
        self.reductions = 0

    def __reduce_ex__(self, protocol):
        self.reductions += 1
        raise ERROR


VALUE = Value()
BOX = [VALUE]


def call():
    return BOX
"""
    copies = _helper_held_copies(monkeypatch, source, "wp_reported_recursion")
    with pytest.raises(TypeError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(copies["call"])

    assert raised.value is copies["ERROR"], "a nested-only failure must keep the original error"
    assert copies["CLASS_READS"] == [], "classification must not read the error's reported class"
    assert copies["VALUE"].reductions == 1, "diagnosis must not replay the failed reducer"


@pytest.mark.parametrize("expression", ["VALUE", "BOX, helper()"], ids=["immediate", "deferred"])
@pytest.mark.parametrize(
    ("blocked", "extra", "expected_kind"),
    [
        pytest.param("__qualname__", "", "wp_diagnostic.Outer.Value", id="metaclass-qualname"),
        pytest.param("__module__", "", "wp_diagnostic.Outer.Value", id="metaclass-module"),
        pytest.param(
            "__module__",
            'type.__delattr__(Outer.Value, "__module__")\n',
            "Outer.Value",
            id="absent-module",
        ),
        pytest.param(
            None,
            "namespace = {}\n"
            + 'exec(\'Value = type("Value", (), {"__qualname__": "Outer.Value"})\', namespace)\n'
            + 'assert "__name__" not in namespace\n'
            + 'assert "__module__" not in vars(namespace["Value"])\n'
            + 'namespace["Value"].__init__ = Outer.Value.__init__\n'
            + 'namespace["Value"].__reduce_ex__ = Outer.Value.__reduce_ex__\n'
            + 'Outer.Value = namespace["Value"]\n',
            "Outer.Value",
            id="absent-module-empty-namespace",
        ),
        pytest.param(
            None,
            'Outer.Value.__module__ = Text("wp_diagnostic")\n'
            + 'Outer.Value.__qualname__ = Text("Outer.Value")\n',
            "wp_diagnostic.Outer.Value",
            id="str-subclass-names",
        ),
        pytest.param(None, "Outer.Value.__module__ = None\n", "Outer.Value", id="none-module"),
        pytest.param(None, "Outer.Value.__module__ = 42\n", "Outer.Value", id="integer-module"),
        pytest.param(
            None,
            "Outer.Value.__module__ = NonStringModule()\n",
            "Outer.Value",
            id="nonstring-module-overrides",
        ),
    ],
)
def test_a_refusal_names_the_own_type_without_running_its_metadata_overrides(
    monkeypatch: pytest.MonkeyPatch,
    expression: str,
    blocked: str | None,
    extra: str,
    expected_kind: str,
) -> None:
    source = f"""\
READS = []
ERROR = TypeError("value cannot be sent")


class Meta(type):
    def __getattribute__(cls, name):
        if name == {blocked!r}:
            READS.append(name)
            raise RuntimeError("metaclass metadata lookup ran")
        return super().__getattribute__(name)


class Text(str):
    def __str__(self):
        raise RuntimeError("string override ran")

    def __format__(self, spec):
        raise RuntimeError("string override ran")

    def __eq__(self, other):
        raise RuntimeError("string override ran")

    def __ne__(self, other):
        raise RuntimeError("string override ran")


class NonStringModule:
    def __getattribute__(self, name):
        READS.append(name)
        raise RuntimeError("module attribute lookup ran")

    def __ne__(self, other):
        READS.append("__ne__")
        raise RuntimeError("module override ran")

    def __eq__(self, other):
        READS.append("__eq__")
        raise RuntimeError("module override ran")

    def __str__(self):
        READS.append("__str__")
        raise RuntimeError("module override ran")

    def __repr__(self):
        READS.append("__repr__")
        raise RuntimeError("module override ran")

    def __format__(self, spec):
        READS.append("__format__")
        raise RuntimeError("module override ran")


class Outer:
    class Value(metaclass=Meta):
        def __init__(self):
            self.reductions = 0

        def __reduce_ex__(self, protocol):
            self.reductions += 1
            raise ERROR


{extra}
VALUE = Outer.Value()
BOX = [VALUE]


def helper():
    return VALUE


def call():
    return {expression}
"""
    copies = _helper_held_copies(monkeypatch, source, "wp_diagnostic")
    call = executor_core.StageCall()
    item = loky.process_executor._CallItem(1, call, (copies["call"],), {})
    with pytest.raises(exceptions.UnsendableValueError) as raised:
        executor_core.Pickler(io.BytesIO()).dump(item)

    expected = _REFUSAL.format(binding="'VALUE'", kind=expected_kind)
    assert (str(raised.value), call.refusal) == (expected, expected), (
        "the refusal and StageCall must retain the binding, qualified own type and repair"
    )
    assert raised.value.__cause__ is copies["ERROR"], "the own-reduction error must cause it"
    assert (copies["READS"], copies["VALUE"].reductions) == ([], 1), (
        "diagnostics must run neither metadata lookups or overrides nor a second reduction"
    )


# A value whose own reduction carries its data as a protocol 5 buffer.
_BUFFERED = """\
import pickle


class Blob:
    def __init__(self, data):
        self.data = data

    def __reduce_ex__(self, protocol):
        return Blob, (pickle.PickleBuffer(self.data),)


BLOB = Blob(bytearray(b"x" * 100_000))


def call():
    return bytes(BLOB.data)
"""


@pytest.mark.parametrize("out_of_band", [False, True], ids=["in-band", "out-of-band"])
def test_a_direct_reductions_protocol_5_buffer_loads_in_and_out_of_band(
    monkeypatch: pytest.MonkeyPatch, out_of_band: bool
) -> None:
    """A value whose own reduction carries a protocol 5 buffer loads with its data, whether the
    pickle writes the buffer itself or hands it to the buffer callback."""
    buffers = list[pickle.PickleBuffer]()
    buffer = io.BytesIO()
    with _helper_project_module(monkeypatch, _BUFFERED, "wp_buffered") as module:
        executor_core.Pickler(
            buffer, protocol=5, buffer_callback=buffers.append if out_of_band else None
        ).dump(module.call)
        loaded = pickle.loads(buffer.getvalue(), buffers=buffers)

    assert loaded() == b"x" * 100_000, "the value should load with its data"
    assert (len(buffers), len(buffer.getvalue()) > 100_000) == (
        (1, False) if out_of_band else (0, True)
    ), "the data should go in the pickle or to the callback, not both"


def test_lokys_configurable_pickler_sends_a_stage_call_with_pivots_pickler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """loky's own configurable pickler over ``core.Pickler``, as ``_get_executor`` names it, with
    a reducer given at the call: the reducer it adds after its pickler is made takes a value the
    call reads directly, the call item loads with its ``StageCall`` as the worker's entry, and a
    later direct read of a lock is refused and recorded in that ``StageCall``."""
    monkeypatch.setattr(loky_reduction, "_LokyPickler", loky_reduction.get_loky_pickler())
    monkeypatch.setattr(
        loky_reduction, "_loky_pickler_name", loky_reduction.get_loky_pickler_name()
    )
    loky_reduction.set_loky_pickler(executor_core.__name__)
    value = _HelperRefusingProxy(_square, _PROXIED)
    table_calls = list[object]()
    reducers = {type(value): functools.partial(_helper_reduce_capture_from_table, table_calls)}
    sent = executor_core.StageCall()
    item = loky.process_executor._CallItem(
        1, sent, (_helper_reader_over({"VALUE": value}, "read_value"),), {}
    )
    source = _ORDERED_CAPTURES + "def call():\n    return BOX, helper()\n"
    refused = executor_core.StageCall()
    function = _helper_held_copies(monkeypatch, source, "wp_ordered_reads")["call"]

    loaded = pickle.loads(loky_reduction.dumps(item, reducers=reducers))
    with pytest.raises(exceptions.UnsendableValueError) as raised:
        loky_reduction.dumps(loky.process_executor._CallItem(2, refused, (function,), {}))

    assert loaded.fn is executor_core.execute_stage_as_job, "the call should load as the entry"
    assert loaded.args[0]() == 1009, "the call's reducer should send the value it reads"
    assert (table_calls, value.reductions) == ([value], 0), "the reducer should run, not reduce"
    assert (sent.refusal, refused.refusal) == (None, str(raised.value)), (
        "only the refused call should record its refusal"
    )
    assert str(raised.value) == _REFUSAL.format(binding="'LOCK'", kind="_thread.lock"), (
        "the later direct read should refuse the lock by name"
    )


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


# The job-end wait (`worker._wait_for_stage_pools`): the private records it reads, where a job
# runs it, and what it does to process pools and child processes. Each
# `test_job_end_wait_process_*` test, the private-record tests among them, starts real pools or
# processes, bounds each of its waits (`_helper_bounded_wait`), and stops what it started when
# it ends (`leftover_children_stopped`); the other tests start no process.

# How long a task or a child that a job leaves running works: long enough to be still running
# when the job-end wait starts.
_TASK_S = 1.0
# How long a test waits for anything, past which a wait that does not end fails the test.
_BOUND_S = 60.0
# How long a test gives a wait that should still be waiting to end, and how long a stand-in
# owner takes to add a worker it started to its records.
_SETTLE_S = 0.2
_SPAWN = multiprocessing.get_context("spawn")
# The ``LokyProcess`` class of each copy of loky: both register the ``loky`` start method, and the
# workers of an executor on it carry the class of the copy that registered it last.
_LOKY_PROCESSES = (loky_process.LokyProcess, joblib_loky.backend.process.LokyProcess)


class _HelperSubPool(multiprocessing.pool.Pool):
    """A subclass of ``Pool`` that inherits ``_terminate_pool``, as ``joblib.pool.MemmappingPool``
    does: its finalizer calls that classmethod bound to this class."""


def _helper_write_when_released(
    started: pathlib.Path, release: pathlib.Path, path: pathlib.Path
) -> str:
    """Mark a task started, wait for its file gate, then write and return its result."""
    _helper_write_after(str(started), 0.0)
    _helper_wait_for(release)
    return _helper_write_after(str(path), 0.0)


def _helper_hold_done_callback(
    entered: queue.SimpleQueue[threading.Thread], release: threading.Event, _future: object
) -> None:
    """Identify the callback's thread and hold it until the test releases it."""
    entered.put(threading.current_thread())
    assert release.wait(_BOUND_S), "the test should release the done callback"


def _helper_wakeup_alone(executor: Any) -> object:
    """What CPython's ``_threads_wakeups`` holds for the manager thread of ``executor``: its
    wakeup."""
    return executor._executor_manager_thread_wakeup


def _helper_shutdown_lock_and_wakeup(executor: Any) -> object:
    """What loky's ``_threads_wakeups`` holds for the manager thread of ``executor``: the
    executor's shutdown lock, which loky holds around each wakeup, and its wakeup."""
    return (executor._shutdown_lock, executor._executor_manager_thread_wakeup)


def _helper_wakeup_lock(executor: Any) -> threading.Lock:
    """The lock under which the wakeup of ``executor``'s manager thread closes in CPython: the
    wakeup's own."""
    return executor._executor_manager_thread_wakeup._lock


def _helper_shutdown_lock(executor: Any) -> threading.Lock:
    """The lock under which loky's manager thread closes the wakeup of ``executor``: the
    executor's shutdown lock."""
    return executor._shutdown_lock


# The executor modules whose records the job-end wait reads (`worker._EXECUTOR_MODULES`), each
# with a factory of one of its executors, the executor's attribute for the lock under which it
# adds a worker to `processes`, what `_threads_wakeups` holds for the executor's manager thread,
# and the lock under which that thread's wakeup closes.
_EXECUTOR_RECORD_CASES = (
    pytest.param(
        concurrent.futures.process,
        functools.partial(concurrent.futures.ProcessPoolExecutor, 1, mp_context=_SPAWN),
        "_shutdown_lock",
        _helper_wakeup_alone,
        _helper_wakeup_lock,
        id="concurrent-futures",
    ),
    pytest.param(
        loky.process_executor,
        functools.partial(loky.ProcessPoolExecutor, max_workers=1, context=_SPAWN),
        "_processes_management_lock",
        _helper_shutdown_lock_and_wakeup,
        _helper_shutdown_lock,
        id="loky",
    ),
)


def test_job_end_wait_executor_record_cases_cover_every_executor_module() -> None:
    """``_EXECUTOR_RECORD_CASES`` has a case for each executor module whose records the job-end
    wait reads (``worker._EXECUTOR_MODULES``), so a module added there without one fails here."""
    covered = {case.values[0] for case in _EXECUTOR_RECORD_CASES}

    assert covered == set(dict(worker._EXECUTOR_MODULES)), (
        "each module of worker._EXECUTOR_MODULES should have a case in _EXECUTOR_RECORD_CASES"
    )


@pytest.mark.parametrize(
    ("module", "create_executor", "executor_lock_name", "wakeup_entry", "close_lock"),
    _EXECUTOR_RECORD_CASES,
)
@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_executor_private_records_match_cpython_and_loky(
    module: types.ModuleType,
    create_executor: Callable[[], concurrent.futures.Executor],
    executor_lock_name: str,
    wakeup_entry: Callable[[Any], object],
    close_lock: Callable[[Any], threading.Lock],
    tmp_path: pathlib.Path,
) -> None:
    """Live executors expose the ownership, future and wakeup records the job-end wait reads."""
    lock_name = dict(worker._EXECUTOR_MODULES)[module]
    started, release, done = (tmp_path / name for name in ("started", "release", "done"))
    before = set(multiprocessing.active_children())
    callback_entered = queue.SimpleQueue[threading.Thread]()
    release_callback = threading.Event()
    executor = cast("Any", create_executor())
    try:
        initial_count = executor._queue_count
        first = executor.submit(_helper_write_when_released, started, release, done)
        first_count = executor._queue_count
        assert first_count > initial_count, "submit changes the count the wait compares"
        second = executor.submit(_module_level_function, 21)
        submitted_count = executor._queue_count
        assert submitted_count > first_count, "each submission changes that count"
        first.add_done_callback(
            functools.partial(_helper_hold_done_callback, callback_entered, release_callback)
        )
        _helper_wait_for(started)

        manager = executor._executor_manager_thread
        assert isinstance(manager, threading.Thread), "the executor owns a real manager thread"
        manager_record = cast("Any", manager)
        assert manager.is_alive(), "the manager should be running"
        assert isinstance(manager_record.executor_reference, weakref.ReferenceType), (
            f"{module.__name__}._ExecutorManagerThread.executor_reference is a weakref"
        )
        assert manager_record.executor_reference() is executor, "the manager refers to its executor"
        assert not manager_record.is_shutting_down(), "the live executor is open"
        assert manager_record.pending_work_items is executor._pending_work_items, (
            "_ExecutorManagerThread.pending_work_items is the executor's _pending_work_items"
        )
        pending = tuple(manager_record.pending_work_items.values())
        assert len(pending) == 2, "the file gate keeps both submitted tasks pending"
        assert all(isinstance(item, vars(module)["_WorkItem"]) for item in pending), (
            f"each _ExecutorManagerThread.pending_work_items value is a {module.__name__}._WorkItem"
        )
        assert {item.future for item in pending} == {first, second}, (
            "the pending _WorkItem.future records are the two submitted futures"
        )
        assert not first.done() and not second.done(), "neither task can pass the file gate"

        process_lock = getattr(manager, lock_name)
        assert process_lock is getattr(executor, executor_lock_name), (
            f"_ExecutorManagerThread.{lock_name} is the executor's {executor_lock_name}"
        )
        with process_lock:
            assert manager_record.processes is executor._processes, (
                "_ExecutorManagerThread.processes is the executor's _processes"
            )
            (child,) = manager_record.processes.values()
            assert manager_record.processes == {child.pid: child}, (
                "workers are indexed by their pid"
            )
        assert _helper_children_since(before) == [child], "the recorded worker is our child"
        assert child.is_alive(), "the executor's recorded worker is running"

        wakeups = vars(module)["_threads_wakeups"]
        assert isinstance(wakeups, weakref.WeakKeyDictionary), (
            f"{module.__name__}._threads_wakeups is a weakref.WeakKeyDictionary"
        )
        wakeup = manager_record.thread_wakeup
        assert wakeup is executor._executor_manager_thread_wakeup, (
            "_ExecutorManagerThread.thread_wakeup is the executor's _executor_manager_thread_wakeup"
        )
        assert wakeups[manager] == wakeup_entry(executor), "the registry entry of the manager"
        closing = close_lock(executor)
        with closing:
            assert not wakeup._closed, "the live wakeup's reader is still open"
            assert isinstance(wakeup._reader, multiprocessing.connection.Connection), (
                "_ThreadWakeup._reader is a multiprocessing.connection.Connection"
            )

        release.touch()
        assert callback_entered.get(timeout=_BOUND_S) is manager, (
            "the actual manager must be held in the completed task's callback"
        )
        assert first.result(timeout=_BOUND_S) == "done", "the inspected task must finish correctly"
        assert done.read_text() == "done", "the first _WorkItem's task wrote its result file"
        with closing:
            assert not wakeup._reader.poll(), "the manager cleared its wakeup as its wait ended"
        # As each executor's submit() wakes its manager: under the executor's shutdown lock, and
        # not under the lock CPython's wakeup() takes itself.
        with executor._shutdown_lock:
            wakeup.wakeup()
        with closing:
            assert wakeup._reader.poll(), "the wakeup makes its reader ready"

        release_callback.set()
        assert second.result(timeout=_BOUND_S) == 42, "the other inspected future must finish"
        with closing:
            assert not wakeup._reader.poll(), "the manager cleared the wakeup back in its wait"
        assert manager_record.pending_work_items == {}, "both work items leave the pending map"
        assert manager.is_alive() and not manager_record.is_shutting_down(), (
            "the executor stays open"
        )
    finally:
        release_callback.set()
        release.touch()
        _helper_bounded_wait(functools.partial(executor.shutdown, wait=True))
    assert not manager.is_alive(), "cleanup must join the manager thread"
    assert not child.is_alive(), "cleanup must join the executor's worker"


def _helper_assert_registered_finalizer(finalizer: object, owner: object) -> None:
    """``finalizer`` is a ``multiprocessing.util.Finalize`` that ``multiprocessing.util``'s
    ``_finalizer_registry`` holds and whose ``_weakref`` resolves to ``owner``."""
    registry: dict[object, object] = vars(multiprocessing.util)["_finalizer_registry"]
    assert isinstance(registry, dict), "multiprocessing.util._finalizer_registry is a dict"
    assert isinstance(finalizer, multiprocessing.util.Finalize), (
        "the owner's finalizer is a multiprocessing.util.Finalize"
    )
    assert any(record is finalizer for record in tuple(registry.values())), (
        "multiprocessing.util._finalizer_registry holds the finalizer"
    )
    assert vars(finalizer)["_weakref"]() is owner, (
        "the finalizer's Finalize._weakref resolves to its owner"
    )


@pytest.mark.parametrize(
    "create_pool",
    [
        pytest.param(functools.partial(multiprocessing.pool.Pool, 1, context=_SPAWN), id="pool"),
        pytest.param(functools.partial(_HelperSubPool, 1, context=_SPAWN), id="pool-subclass"),
        pytest.param(functools.partial(multiprocessing.pool.ThreadPool, 1), id="thread-pool"),
    ],
)
@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_pool_private_records_match_cpython(
    create_pool: Callable[[], multiprocessing.pool.Pool], tmp_path: pathlib.Path
) -> None:
    """Live pools expose their bound finalizer, workers and gated apply_async and imap records."""
    applied_started, release_applied, applied_done, mapped_started, release_mapped, mapped_done = (
        tmp_path / name
        for name in (
            "applied-started",
            "release-applied",
            "applied-done",
            "mapped-started",
            "release-mapped",
            "mapped-done",
        )
    )
    pool = create_pool()
    records = cast("Any", pool)
    try:
        applied = records.apply_async(
            _helper_write_when_released, (applied_started, release_applied, applied_done)
        )
        mapped = records.imap(
            functools.partial(
                _helper_write_when_released, release=release_mapped, path=mapped_done
            ),
            [mapped_started],
        )
        _helper_wait_for(applied_started)

        finalizer = records._terminate
        _helper_assert_registered_finalizer(finalizer, pool)
        callback = vars(finalizer)["_callback"]
        assert isinstance(callback, types.MethodType), (
            "Pool._terminate's Finalize._callback is a bound method"
        )
        assert callback.__self__ is type(pool), "inherited finalizers bind the actual pool class"
        assert callback.__func__ is vars(multiprocessing.pool.Pool)["_terminate_pool"].__func__, (
            "the finalizer calls Pool's own _terminate_pool"
        )
        assert callback == records._terminate_pool, (
            "Pool._terminate's Finalize._callback equals the pool's _terminate_pool"
        )

        assert records._state == multiprocessing.pool.RUN, (
            "Pool._state is multiprocessing.pool.RUN while the pool is open"
        )
        assert records._processes == len(records._pool) == 1, (
            "Pool._processes and Pool._pool count the pool's one worker"
        )
        (pool_worker,) = records._pool
        assert pool_worker.is_alive(), "the pool's recorded worker is running"
        assert isinstance(records._result_handler, threading.Thread), (
            "Pool._result_handler is a threading.Thread"
        )
        assert records._result_handler.is_alive(), "the result handler can deliver results"
        assert isinstance(records._worker_handler, threading.Thread), (
            "Pool._worker_handler is a threading.Thread"
        )
        assert records._worker_handler.is_alive(), "the worker handler owns replacements"

        assert isinstance(applied, multiprocessing.pool.ApplyResult), (
            "Pool.apply_async returns a multiprocessing.pool.ApplyResult"
        )
        assert not applied.ready(), "the file gate holds the ApplyResult in the cache"
        applied_record = cast("Any", applied)
        assert records._cache[applied_record._job] is applied, (
            "Pool._cache holds the ApplyResult under its _job"
        )
        assert isinstance(mapped, multiprocessing.pool.IMapIterator), (
            "Pool.imap returns a multiprocessing.pool.IMapIterator"
        )
        mapped_record = cast("Any", mapped)
        assert isinstance(mapped_record._cond, threading.Condition), (
            "IMapIterator._cond is a threading.Condition"
        )
        with mapped_record._cond:
            assert records._cache[mapped_record._job] is mapped, (
                "Pool._cache holds the IMapIterator under its _job"
            )
            assert applied_record._job != mapped_record._job, (
                "ApplyResult._job and IMapIterator._job are distinct Pool._cache keys"
            )
            assert len(records._cache) == 2, "the cache holds exactly our two result records"

        release_applied.touch()
        applied.wait(_BOUND_S)
        assert applied.ready(), "ApplyResult.wait must observe the delivered result"
        assert applied.get(timeout=0) == "done", "ApplyResult.get gives its task's result"
        assert applied_done.read_text() == "done", "the ApplyResult's task wrote its result file"
        _helper_wait_for(mapped_started)
        with mapped_record._cond:
            assert records._cache[mapped_record._job] is mapped, (
                "imap stays cached while its task is held at its own gate"
            )

        release_mapped.touch()
        assert mapped.next(timeout=_BOUND_S) == "done", "IMapIterator.next gives its task's result"
        with pytest.raises(StopIteration):
            mapped.next(timeout=_BOUND_S)
        with mapped_record._cond:
            assert mapped_record._job not in records._cache, (
                "the imap leaves the cache under its condition with its last result"
            )
        assert mapped_done.read_text() == "done", "the IMapIterator's task wrote its result file"
        assert applied_record._job not in records._cache, (
            "the ApplyResult left the cache before the imap's result was delivered"
        )
        assert records._cache == {}, "both completed native records leave the cache"
        assert records._state == multiprocessing.pool.RUN, "inspecting records leaves the pool open"
        assert finalizer.still_active(), "the check must not invoke the pool's finalizer"
    finally:
        release_applied.touch()
        release_mapped.touch()
        _helper_bounded_wait(pool.terminate)
        _helper_bounded_wait(pool.join)
    assert not pool_worker.is_alive(), "cleanup must join the pool's worker"
    assert not records._result_handler.is_alive(), "cleanup must join the result handler"
    assert not records._worker_handler.is_alive(), "cleanup must join the worker handler"


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_manager_private_records_match_cpython() -> None:
    """A live BaseManager's registered finalizer identifies its owner and server process."""
    before = set(multiprocessing.active_children())
    manager = multiprocessing.managers.BaseManager(ctx=_SPAWN)
    manager.start()
    try:
        finalizer = cast("Any", manager).shutdown
        _helper_assert_registered_finalizer(finalizer, manager)
        finalizer_fields = vars(finalizer)
        assert finalizer_fields["_callback"] is cast("Any", manager)._finalize_manager, (
            "BaseManager.shutdown's Finalize._callback is BaseManager._finalize_manager"
        )
        args = finalizer_fields["_args"]
        assert isinstance(args, tuple), "BaseManager.shutdown's Finalize._args is a tuple"
        (server,) = _helper_children_since(before)
        assert args[0] is vars(manager)["_process"] is server, (
            "the finalizer's first argument is this manager's actual server process"
        )
        assert server.is_alive(), "the registered server is running"
    finally:
        _helper_bounded_wait(manager.shutdown)
    assert not server.is_alive(), "cleanup must stop and join the manager's server"


def _helper_note(events: list[str], name: str) -> None:
    """Note ``name`` in ``events``, with whether a stage counts as running then
    (``worker._stop.stage_running``)."""
    events.append(f"{name} running={worker._stop.stage_running}")


def _helper_noted[**P, R](
    events: list[str], name: str, function: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> R:
    """Note ``name`` in ``events``, then call ``function``."""
    events.append(name)
    return function(*args, **kwargs)


def _helper_fail(events: list[str]) -> None:
    """A stage that raises an ordinary error."""
    _helper_note(events, "stage")
    raise ValueError("the stage failed")


def _helper_interrupt(events: list[str], name: str) -> None:
    """Note ``name``, then take Ctrl-C as the worker's SIGINT handler takes it
    (``worker._interrupt_stage``), which raises ``WorkerTerminated`` only while a stage runs."""
    _helper_note(events, name)
    worker._interrupt_stage(signal.SIGINT, None)


def _helper_sigterm(events: list[str], name: str) -> None:
    _helper_note(events, name)
    worker._stop_worker(signal.SIGTERM, None)


def _helper_unwind_after_ctrl_c(events: list[str]) -> None:
    """A stage that Ctrl-C interrupts and that unwinds."""
    _helper_interrupt(events, "stage")


def _helper_carry_on_after_ctrl_c(events: list[str]) -> None:
    """A stage that Ctrl-C interrupts and that catches the ``WorkerTerminated`` and returns."""
    with contextlib.suppress(worker.WorkerTerminated):
        _helper_interrupt(events, "stage")


def _helper_watch_job_end(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    wait: Callable[[], None],
) -> None:
    """Set up a worker's running stage that no stop has reached (``worker._begin_stage``), whose
    job-end wait is ``wait``, and note in ``events`` where Pivot reads and writes its outputs."""
    monkeypatch.setattr(worker, "_stop", worker._StopState(stage_running=True))
    mocker.patch.object(worker, "_wait_for_stage_pools", autospec=True, side_effect=wait)
    mocker.patch.object(
        worker,
        "_resolve_output_values",
        autospec=True,
        side_effect=functools.partial(
            _helper_noted, events, "read outputs", worker._resolve_output_values
        ),
    )
    mocker.patch.object(
        worker,
        "_write_outputs_with_store",
        autospec=True,
        side_effect=functools.partial(
            _helper_noted, events, "write outputs", worker._write_outputs_with_store
        ),
    )


def _helper_run_stage(
    stage: Callable[[], object],
    tmp_path: pathlib.Path,
) -> worker.WrittenOutputs:
    """Run ``stage``, a stage function with no params, dependencies or outputs, which reads no
    store, as a worker runs a stage function (``worker._run_stage_function_with_store``)."""
    return worker._run_stage_function_with_store(
        stage,
        "job_end",
        cast("multiprocessing.Queue[pivot_types.OutputMessage]", cast("object", queue.Queue())),
        worker._OutputRingBuffer(),
        None,
        {},
        [],
        cast("Any", None),
        None,
        {},
        {},
        None,
        tmp_path,
        tmp_path,
        tmp_path,
    )


def test_job_end_wait_runs_after_the_stage_returns_before_its_outputs_are_read(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Rule item 5: right after the stage function returns, and before Pivot reads or writes the
    stage's outputs, the job waits for its pools, while the stage still counts as running, so
    Ctrl-C and ``WorkerTerminated`` stop the wait as they stop the stage."""
    events = list[str]()
    _helper_watch_job_end(
        mocker, monkeypatch, events, functools.partial(_helper_note, events, "wait")
    )

    _helper_run_stage(functools.partial(_helper_note, events, "stage"), tmp_path)

    assert events == [
        "stage running=True",
        "wait running=True",
        "read outputs",
        "write outputs",
    ], events


def test_job_end_wait_runs_when_the_stage_raises_and_the_stage_still_fails(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """A stage function that raises an ordinary error sets no stop, so the job still waits for its
    pools, while the stage counts as running, and the stage then fails with its own error, its
    outputs neither read nor written."""
    events = list[str]()
    _helper_watch_job_end(
        mocker, monkeypatch, events, functools.partial(_helper_note, events, "wait")
    )

    with pytest.raises(ValueError, match="the stage failed"):
        _helper_run_stage(functools.partial(_helper_fail, events), tmp_path)

    assert events == ["stage running=True", "wait running=True"], events


@pytest.mark.parametrize(
    "stage",
    [
        pytest.param(_helper_unwind_after_ctrl_c, id="stage-unwinds"),
        pytest.param(_helper_carry_on_after_ctrl_c, id="stage-carries-on"),
    ],
)
def test_job_end_wait_is_skipped_for_a_stage_a_stop_reached(
    stage: Callable[[list[str]], None],
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """A stage that a stop has reached (``worker._stop.stop_requested``), here Ctrl-C, unwinds at
    once: the job does not wait for its pools, and the stage fails with ``WorkerTerminated``, its
    outputs neither read nor written, whether it unwound or caught the interruption and
    returned."""
    events = list[str]()
    _helper_watch_job_end(
        mocker, monkeypatch, events, functools.partial(_helper_note, events, "wait")
    )

    with pytest.raises(worker.WorkerTerminated):
        _helper_run_stage(functools.partial(stage, events), tmp_path)

    assert events == ["stage running=True"], events


@pytest.mark.parametrize(
    "interrupt",
    [
        pytest.param(_helper_interrupt, id="sigint"),
        pytest.param(_helper_sigterm, id="sigterm"),
    ],
)
def test_a_signal_during_the_job_end_wait_stops_it_and_fails_the_stage_unwritten(
    interrupt: Callable[[list[str], str], None],
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Both stop handlers find the stage running during its wait and raise WorkerTerminated
    before Pivot can read or write its outputs."""
    events = list[str]()
    mocker.patch.object(worker, "_start_exit_timer", autospec=True)
    _helper_watch_job_end(mocker, monkeypatch, events, functools.partial(interrupt, events, "wait"))

    with pytest.raises(worker.WorkerTerminated):
        _helper_run_stage(functools.partial(_helper_note, events, "stage"), tmp_path)

    assert events == ["stage running=True", "wait running=True"], events


def _helper_record_errors(function: Callable[[], object], errors: list[Exception]) -> None:
    """Call ``function``, adding to ``errors`` what it raises."""
    try:
        function()
    except Exception as error:
        errors.append(error)


def _helper_bounded_wait(function: Callable[[], object]) -> float:
    """Run a wait or cleanup call on a thread; fail rather than hang after _BOUND_S seconds."""
    errors = list[Exception]()
    waiter = threading.Thread(target=_helper_record_errors, args=(function, errors), daemon=True)
    started = time.monotonic()
    waiter.start()
    waiter.join(_BOUND_S)
    assert not waiter.is_alive(), f"{function!r} did not end within {_BOUND_S} s"
    assert not errors, f"{function!r} raised {errors!r}"
    return time.monotonic() - started


@final
class _HelperOpenManagerThread:
    """Executor-manager records without starting any executor or process: the submission count
    stays 0, with both locks under which an executor adds a worker to ``processes``
    (``shutdown_lock`` in CPython, ``processes_management_lock`` in loky)."""

    def __init__(
        self,
        pending_work_items: dict[int, object],
        processes: dict[int, object],
        *,
        closing: bool = False,
    ) -> None:
        self.pending_work_items = pending_work_items
        self.processes = processes
        self.shutdown_lock = threading.Lock()
        self.processes_management_lock = threading.Lock()
        self.checks = 0
        self.joined = False
        self.closing = closing

    def executor_reference(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(_queue_count=0)

    def is_alive(self) -> bool:
        return not self.joined

    def is_shutting_down(self) -> bool:
        self.checks += 1
        return self.closing

    def join(self) -> None:
        self.joined = True


@final
class _HelperWakeup(concurrent.futures.process._ThreadWakeup):
    """The wakeup of a manager thread that reads each wakeup at once, leaving the pipe empty."""

    @override
    def wakeup(self) -> None:
        pass


def _helper_job_end_records(
    monkeypatch: pytest.MonkeyPatch,
    managers: dict[object, object],
    children: Callable[[], list[Any]],
) -> None:
    """Have the job-end wait find ``managers``, with their wakeups, as the executors' manager
    threads and ``children()`` as this process's children, in place of this process's own."""
    monkeypatch.setattr(
        concurrent.futures.process, "_threads_wakeups", weakref.WeakKeyDictionary(managers)
    )
    monkeypatch.setattr(
        loky.process_executor, "_threads_wakeups", weakref.WeakKeyDictionary[object, object]()
    )
    monkeypatch.setattr(multiprocessing, "active_children", children)


def _helper_wakeup_entry(_lock: threading.Lock, wakeup: _HelperWakeup) -> _HelperWakeup:
    """The ``_threads_wakeups`` entry of a ``concurrent.futures`` manager thread: its wakeup."""
    return wakeup


def _helper_lock_and_wakeup_entry(
    lock: threading.Lock, wakeup: _HelperWakeup
) -> tuple[threading.Lock, _HelperWakeup]:
    """The ``_threads_wakeups`` entry of a loky manager thread: its shutdown lock, under which
    loky wakes it, and its wakeup."""
    return lock, wakeup


@pytest.mark.parametrize(
    ("module", "make_entry", "wakes_under_lock"),
    [
        pytest.param(
            concurrent.futures.process, _helper_wakeup_entry, False, id="concurrent-futures"
        ),
        pytest.param(loky.process_executor, _helper_lock_and_wakeup_entry, True, id="loky"),
    ],
)
def test_job_end_wait_joins_a_shutting_down_executor_without_reading_its_futures(
    module: types.ModuleType,
    make_entry: Callable[[threading.Lock, _HelperWakeup], object],
    wakes_under_lock: bool,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    manager = _HelperOpenManagerThread({0: object()}, {}, closing=True)
    _helper_job_end_records(monkeypatch, {}, list)
    lock = threading.Lock()
    wakeup = _HelperWakeup()
    wake = mocker.patch.object(
        wakeup,
        "wakeup",
        autospec=True,
        side_effect=functools.partial(_helper_assert_wakeup_lock, wakes_under_lock, lock),
    )
    entry = make_entry(lock, wakeup)
    monkeypatch.setattr(module, "_threads_wakeups", weakref.WeakKeyDictionary({manager: entry}))

    _helper_bounded_wait(worker._wait_for_stage_pools)

    wake.assert_called_once_with()
    assert manager.joined, "shutdown must join the manager rather than wait for futures"


def _helper_assert_wakeup_lock(wakes_under_lock: bool, lock: threading.Lock) -> None:
    assert lock.locked() is wakes_under_lock, (
        "the job-end wait should hold the shutdown lock exactly when the _threads_wakeups entry "
        "carries one"
    )


@pytest.mark.parametrize(
    "future_class",
    [
        pytest.param(concurrent.futures.Future, id="concurrent-futures"),
        pytest.param(vars(loky.process_executor)["Future"], id="loky"),
    ],
)
def test_job_end_wait_counts_a_cancelled_future_of_an_open_executor_as_finished(
    monkeypatch: pytest.MonkeyPatch,
    future_class: Callable[[], concurrent.futures.Future[str]],
) -> None:
    """The pending work of an open executor holds a future that ``cancel()`` left in
    ``CANCELLED``, for which ``concurrent.futures.wait()`` never returns: the job-end wait waits
    for the other pending future, counts the cancelled one as finished without spinning on it, and
    leaves the executor open."""
    cancelled = future_class()
    assert cancelled.cancel(), "a pending future can be cancelled"
    running = future_class()
    assert running.set_running_or_notify_cancel(), "a pending future can start running"
    manager = _HelperOpenManagerThread(
        {
            0: concurrent.futures.process._WorkItem(cancelled, str, (), {}),
            1: concurrent.futures.process._WorkItem(running, str, (), {}),
        },
        {},
    )
    _helper_job_end_records(monkeypatch, {manager: _HelperWakeup()}, list)
    finisher = threading.Timer(0.2, running.set_result, ("done",))
    finisher.start()
    try:
        _helper_bounded_wait(worker._wait_for_stage_pools)
    finally:
        finisher.cancel()
        finisher.join(_BOUND_S)

    assert running.done(), "the job should end only once the running task is done"
    assert cancelled.cancelled(), "the cancelled future should stay cancelled"
    assert manager.checks < 10, f"the wait should not spin: it asked {manager.checks} times"
    assert not manager.joined, "an open executor's manager thread should not be joined"


@final
class _HelperPoolRecord:
    """A pool's records without starting any process or pool: ``handler`` stands for both its
    result handler and its worker handler."""

    def __init__(self, state: str, handler: threading.Thread, *, processes: int = 0) -> None:
        self._state = state
        self._result_handler = handler
        self._worker_handler = handler
        self._processes = processes
        self._cache = dict[int, object]()
        self._pool = list[object]()
        self.joined = False

    def join(self) -> None:
        self._result_handler.join(_BOUND_S)
        assert not self._result_handler.is_alive(), "the fake result handler should have finished"
        self.joined = True


def _helper_complete_pool_results(applied: Any, mapped: Any, finished: threading.Event) -> None:
    applied._set(0, (True, "applied"))
    mapped._set_length(1)
    mapped._set(0, (True, "mapped"))
    finished.set()


def test_job_end_wait_drains_pool_records_without_starting_a_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real ApplyResult and IMapIterator records finish on a thread; fake open and closed pools
    prove the drain leaves the open one running and joins the closed one without looping."""
    _helper_job_end_records(monkeypatch, {}, list)
    finished = threading.Event()
    handler = threading.Thread(target=finished.wait, args=(_BOUND_S,))
    open_pool = _HelperPoolRecord(multiprocessing.pool.RUN, handler)
    closed_pool = _HelperPoolRecord(multiprocessing.pool.CLOSE, handler)
    applied: multiprocessing.pool.ApplyResult[str] = multiprocessing.pool.ApplyResult(
        cast("Any", open_pool), None, None
    )
    mapped: multiprocessing.pool.IMapIterator[str] = multiprocessing.pool.IMapIterator(
        cast("Any", open_pool)
    )
    callback = vars(multiprocessing.pool.Pool)["_terminate_pool"].__get__(None, _HelperSubPool)
    finalizers = [
        multiprocessing.util.Finalize(pool, callback) for pool in (open_pool, closed_pool)
    ]
    finisher = threading.Timer(0.1, _helper_complete_pool_results, (applied, mapped, finished))
    handler.start()
    finisher.start()
    try:
        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert applied.ready(), "the apply_async record should be ready"
        assert applied.get(timeout=0) == "applied", (
            "the apply_async record should hold its task's result"
        )
        assert mapped.next(timeout=0) == "mapped", "imap has no wait()"
        assert open_pool._state == multiprocessing.pool.RUN, "an open pool stays open"
        assert not open_pool.joined, "an open pool must never be joined"
        assert closed_pool.joined, "a closed pool should be joined"
    finally:
        for finalizer in finalizers:
            finalizer.cancel()
        finisher.cancel()
        finisher.join(_BOUND_S)
        finished.set()
        handler.join(_BOUND_S)


@final
class _HelperChild:
    """A stand-in child that notes the job-end wait's calls, with an exit code and sentinel pipe."""

    def __init__(self, *, daemon: bool, exited: bool = True) -> None:
        self.daemon = daemon
        self.exitcode: int | None = 0 if exited else None
        self.calls = list[str]()
        self._exited, self._writer = multiprocessing.Pipe(duplex=False)
        if exited:
            self._writer.close()

    @property
    def sentinel(self) -> int:
        return self._exited.fileno()

    def terminate(self) -> None:
        self.calls.append("terminate")

    def join(self) -> None:
        self.calls.append("join")

    def close(self) -> None:
        self._writer.close()
        self._exited.close()


@final
class _HelperChildren:
    """``active_children()`` over ``children``: each but a ``_HelperChild`` that was joined."""

    def __init__(self, children: list[object]) -> None:
        self.children = children

    def __call__(self) -> list[object]:
        return [
            child
            for child in self.children
            if not (isinstance(child, _HelperChild) and "join" in child.calls)
        ]


def _helper_never_called() -> NoReturn:
    raise AssertionError("the job-end wait runs no finalizer")


def test_job_end_wait_joins_each_child_that_no_open_executor_or_manager_owns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child sweep terminates and joins a daemon child that nothing owns and joins a non-daemon
    one. It leaves alone a worker of an open executor, read from its manager thread's
    ``processes``, the server process of a live manager, the first argument of its finalizer, and
    every ``LokyProcess``, told by its class, whether loky's or that of joblib's own copy of loky
    (each never started here, so it raises if it is terminated or joined)."""
    daemon_child = _HelperChild(daemon=True)
    plain_child = _HelperChild(daemon=False)
    executor_worker = _HelperChild(daemon=False)
    manager_server = _HelperChild(daemon=False)
    loky_child = loky_process.LokyProcess(target=int)
    joblib_worker = joblib_loky.backend.process.LokyProcess(target=int)
    executor_manager = _HelperOpenManagerThread({}, {1: executor_worker})
    _helper_job_end_records(
        monkeypatch,
        {executor_manager: _HelperWakeup()},
        _HelperChildren(
            [daemon_child, plain_child, executor_worker, manager_server, loky_child, joblib_worker]
        ),
    )
    manager = multiprocessing.managers.BaseManager()
    finalizer = multiprocessing.util.Finalize(manager, _helper_never_called, args=(manager_server,))
    try:
        _helper_bounded_wait(worker._wait_for_stage_pools)
    finally:
        finalizer.cancel()

    assert daemon_child.calls == ["terminate", "join"], "a daemon child is terminated, then joined"
    assert plain_child.calls == ["join"], "a non-daemon child is joined"
    assert executor_worker.calls == [], "an open executor's worker is left alone"
    assert manager_server.calls == [], "a live manager's server process is left alone"


@final
class _HelperExecutor:
    """What a ``concurrent.futures`` executor holds for its manager thread, with the bookkeeping of
    its ``submit()`` but no worker process: the test sends each task's result itself."""

    def __init__(self) -> None:
        self._shutdown_thread = False
        self._queue_count = 0
        # `_WorkItem` is generic only in typeshed.
        self._pending_work_items: dict[int, concurrent.futures.process._WorkItem[Any]] = {}
        self._executor_manager_thread_wakeup = concurrent.futures.process._ThreadWakeup()

    def submit(self, fn: Callable[[], object]) -> concurrent.futures.Future[Any]:
        """Add a task already running on a worker, as ``ProcessPoolExecutor.submit()`` adds one."""
        future = concurrent.futures.Future[Any]()
        assert future.set_running_or_notify_cancel(), "a new future can start running"
        self._pending_work_items[self._queue_count] = concurrent.futures.process._WorkItem(
            future, fn, (), {}
        )
        self._queue_count += 1
        self._executor_manager_thread_wakeup.wakeup()
        return future


@final
class _HelperManagerLoop(concurrent.futures.process._ExecutorManagerThread):
    """A ``concurrent.futures`` manager thread with no worker process. Its loop is the manager's
    own ``wait_result_broken_or_wakeup()``, which clears the wakeup pipe, then its own
    ``process_result_item()``, over the results the test sends on ``results`` as a worker sends
    them. It ends once its executor shuts down."""

    def __init__(
        self,
        executor: _HelperExecutor,
        results: multiprocessing.connection._ConnectionBase[Any, Any],
    ) -> None:
        threading.Thread.__init__(self, daemon=True)
        self.thread_wakeup = executor._executor_manager_thread_wakeup
        self.shutdown_lock = threading.Lock()
        self.executor_reference = weakref.ref(executor)
        self.processes = {}
        self.pending_work_items = executor._pending_work_items
        self.result_queue = cast("Any", types.SimpleNamespace(_reader=results))

    @override
    def run(self) -> None:
        while not self.is_shutting_down():
            result_item, is_broken, cause = self.wait_result_broken_or_wakeup()
            assert not is_broken, cause
            if result_item is not None:
                self.process_result_item(result_item)


def _helper_submit_when_released(
    executor: _HelperExecutor,
    running: threading.Event,
    release: threading.Event,
    submitted: queue.SimpleQueue[concurrent.futures.Future[Any]],
    _future: object,
) -> None:
    """A done callback that holds the manager thread until ``release``, then submits a task."""
    running.set()
    assert release.wait(_BOUND_S), "the test should release the callback"
    submitted.put(executor.submit(str))


def test_job_end_wait_waits_for_a_done_callback_the_manager_thread_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPython's manager thread takes a future out of ``pending_work_items`` and sets its result
    before it runs the future's done callbacks, so a stage can see ``result()`` return while a
    callback still runs on that thread. The job-end wait syncs with the manager's loop through its
    wakeup pipe: it ends only after the callback, and after the task the callback submits."""
    executor = _HelperExecutor()
    wakeup = executor._executor_manager_thread_wakeup
    results, worker_end = multiprocessing.connection.Pipe(duplex=False)
    manager = _HelperManagerLoop(executor, results)
    _helper_job_end_records(monkeypatch, {manager: wakeup}, list)
    callback_running = threading.Event()
    release_callback = threading.Event()
    follow_callback_running = threading.Event()
    release_follow_callback = threading.Event()
    follow_ups = queue.SimpleQueue[concurrent.futures.Future[Any]]()
    first = executor.submit(str)
    first.add_done_callback(
        functools.partial(
            _helper_submit_when_released, executor, callback_running, release_callback, follow_ups
        )
    )
    errors = list[Exception]()
    waiter = threading.Thread(
        target=_helper_record_errors, args=(worker._wait_for_stage_pools, errors), daemon=True
    )
    manager.start()
    try:
        worker_end.send(concurrent.futures.process._ResultItem(0, result="first"))
        assert first.result(timeout=_BOUND_S) == "first", "the first task's result is its own"
        assert callback_running.wait(_BOUND_S), "the manager thread should run the callback"

        waiter.start()
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the job must not end while a done callback still runs"

        release_callback.set()
        follow_up = follow_ups.get(timeout=_BOUND_S)
        follow_up.add_done_callback(
            functools.partial(
                _helper_submit_when_released,
                executor,
                follow_callback_running,
                release_follow_callback,
                follow_ups,
            )
        )
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the job must not end before the task the callback submitted"

        worker_end.send(concurrent.futures.process._ResultItem(1, result="follow-up"))
        assert follow_callback_running.wait(_BOUND_S), "the follow-up callback should run"
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the follow-up future's callbacks must finish too"

        release_follow_callback.set()
        last = follow_ups.get(timeout=_BOUND_S)
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "work submitted by the follow-up callback must finish too"
        worker_end.send(concurrent.futures.process._ResultItem(2, result="last"))
        waiter.join(_BOUND_S)
        assert not waiter.is_alive(), f"the wait did not end within {_BOUND_S} s"
        assert not errors, f"the wait raised {errors!r}"
        assert follow_up.result(timeout=0) == "follow-up", "the follow-up task's result is its own"
        assert last.result(timeout=0) == "last", "the last task's result is its own"
        assert manager.is_alive(), "an open executor's manager thread should not be joined"
    finally:
        release_callback.set()
        release_follow_callback.set()
        executor._shutdown_thread = True
        wakeup.wakeup()
        manager.join(_BOUND_S)
        if waiter.is_alive():
            waiter.join(_BOUND_S)
        results.close()
        worker_end.close()
        wakeup.close()


def _helper_start_executor(
    executors: list[_HelperExecutor],
    managers: list[_HelperManagerLoop],
    connections: list[multiprocessing.connection._ConnectionBase[Any, Any]],
) -> tuple[_HelperExecutor, multiprocessing.connection._ConnectionBase[Any, Any]]:
    """Make a ``_HelperExecutor`` and start its ``_HelperManagerLoop``, which the job-end wait
    finds in ``concurrent.futures.process._threads_wakeups``, noting them and both ends of its
    results pipe in ``executors``, ``managers`` and ``connections``; return the executor and the
    pipe end on which the test sends its results."""
    executor = _HelperExecutor()
    results, worker_end = multiprocessing.connection.Pipe(duplex=False)
    manager = _HelperManagerLoop(executor, results)
    executors.append(executor)
    managers.append(manager)
    connections.extend((results, worker_end))
    vars(concurrent.futures.process)["_threads_wakeups"][manager] = (
        executor._executor_manager_thread_wakeup
    )
    manager.start()
    return executor, worker_end


# What A's done callback puts on the test's queue: B's future, C's future and C's pipe end.
type _HelperFollowUp = tuple[
    concurrent.futures.Future[Any],
    concurrent.futures.Future[Any],
    multiprocessing.connection._ConnectionBase[Any, Any],
]


def _helper_submit_elsewhere(
    earlier: _HelperExecutor,
    start_executor: Callable[
        [], tuple[_HelperExecutor, multiprocessing.connection._ConnectionBase[Any, Any]]
    ],
    running: threading.Event,
    release: threading.Event,
    finished: threading.Event,
    follow_ups: queue.SimpleQueue[_HelperFollowUp],
    _future: object,
) -> None:
    """A done callback that holds the manager thread until ``release``, then submits a task to
    ``earlier`` and one to a new executor and puts both futures, with the new executor's pipe end,
    on ``follow_ups``; it sets ``finished`` however it ends."""
    running.set()
    try:
        assert release.wait(_BOUND_S), "the test should release A's callback"
        earlier_future = earlier.submit(str)
        created, created_end = start_executor()
        follow_ups.put((earlier_future, created.submit(str), created_end))
    finally:
        finished.set()


def test_job_end_wait_drains_work_a_done_callback_submits_to_another_or_new_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's callback submits to B after B was drained, then creates C with pending work.
    Real manager loops over pipes, without processes, keep the wait open until both finish."""
    _helper_job_end_records(monkeypatch, {}, list)
    executors = list[_HelperExecutor]()
    managers = list[_HelperManagerLoop]()
    connections: list[multiprocessing.connection._ConnectionBase[Any, Any]] = []
    start_executor = functools.partial(_helper_start_executor, executors, managers, connections)

    # Dictionary order makes B drain before the wait reaches A's blocked callback.
    earlier, earlier_end = start_executor()
    source, source_end = start_executor()
    callback_running = threading.Event()
    release_callback = threading.Event()
    callback_finished = threading.Event()
    follow_ups = queue.SimpleQueue[_HelperFollowUp]()

    first = source.submit(str)
    first.add_done_callback(
        functools.partial(
            _helper_submit_elsewhere,
            earlier,
            start_executor,
            callback_running,
            release_callback,
            callback_finished,
            follow_ups,
        )
    )
    errors = list[Exception]()
    waiter = threading.Thread(
        target=_helper_record_errors, args=(worker._wait_for_stage_pools, errors), daemon=True
    )
    try:
        source_end.send(concurrent.futures.process._ResultItem(0, result="source"))
        assert first.result(timeout=_BOUND_S) == "source", "A's first task's result is its own"
        assert callback_running.wait(_BOUND_S), "A's manager should be running its callback"

        waiter.start()
        assert source._executor_manager_thread_wakeup._reader.poll(_BOUND_S), (
            "the wait should have drained B and reached its sync with A's blocked callback"
        )
        release_callback.set()
        earlier_future, created_future, created_end = follow_ups.get(timeout=_BOUND_S)
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the job must wait for the callback's work in B and C"

        earlier_end.send(concurrent.futures.process._ResultItem(0, result="earlier"))
        assert earlier_future.result(timeout=_BOUND_S) == "earlier", (
            "the result of the task A's callback submitted to B is its own"
        )
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the job must also wait for the newly created executor C"

        created_end.send(concurrent.futures.process._ResultItem(0, result="created"))
        waiter.join(_BOUND_S)
        assert not waiter.is_alive(), f"the wait did not end within {_BOUND_S} s"
        assert not errors, errors
        assert created_future.result(timeout=0) == "created", (
            "the result of the task A's callback submitted to C is its own"
        )
        assert all(manager.is_alive() for manager in managers), "all three executors stay open"
    finally:
        release_callback.set()
        if callback_running.is_set():
            assert callback_finished.wait(_BOUND_S), "A's callback should finish before cleanup"
        for executor in executors:
            for item in tuple(executor._pending_work_items.values()):
                if not item.future.done():
                    item.future.set_result("cleanup")
            executor._shutdown_thread = True
            executor._executor_manager_thread_wakeup.wakeup()
        for manager in managers:
            manager.join(_BOUND_S)
            assert not manager.is_alive(), "the fake manager thread should stop"
        if waiter.is_alive():
            waiter.join(_BOUND_S)
        for connection in connections:
            connection.close()
        for executor in executors:
            executor._executor_manager_thread_wakeup.close()


@final
class _HelperReplacement:
    """``active_children()`` while an executor or a pool replaces a worker: the first call finds
    ``child`` started, and a thread adds it to its owner's records ``_SETTLE_S`` later
    (``publish``), holding ``lock`` meanwhile where the owner adds it under one. ``owner`` is kept
    alive. The child is listed until it is joined."""

    def __init__(
        self,
        child: _HelperChild,
        owner: object,
        publish: Callable[[], object],
        lock: threading.Lock | None,
    ) -> None:
        self.child = child
        self.owner = owner
        self.started = threading.Event()
        self.publisher = threading.Thread(target=self._publish, args=(publish, lock), daemon=True)

    def _publish(self, publish: Callable[[], object], lock: threading.Lock | None) -> None:
        with lock or contextlib.nullcontext():
            self.started.set()
            time.sleep(_SETTLE_S)
            publish()

    def __call__(self) -> list[object]:
        if not self.started.is_set():
            self.publisher.start()
            assert self.started.wait(_BOUND_S), "the owner should have started its replacement"
        return [] if "join" in self.child.calls else [self.child]


def _helper_executor_replacing(
    module: types.ModuleType,
    lock_name: str,
    monkeypatch: pytest.MonkeyPatch,
    child: _HelperChild,
    stack: contextlib.ExitStack[bool | None],
) -> _HelperReplacement:
    """An open executor of ``module`` whose manager thread adds ``child`` to its ``processes``
    under its lock ``lock_name``."""
    manager = _HelperOpenManagerThread({}, {})
    wakeup = _HelperWakeup()
    entry = (threading.Lock(), wakeup) if module is loky.process_executor else wakeup
    monkeypatch.setattr(module, "_threads_wakeups", weakref.WeakKeyDictionary({manager: entry}))
    publish = functools.partial(manager.processes.__setitem__, 1, child)
    return _HelperReplacement(child, manager, publish, getattr(manager, lock_name))


def _helper_pool_replacing(
    monkeypatch: pytest.MonkeyPatch,
    child: _HelperChild,
    stack: contextlib.ExitStack[bool | None],
) -> _HelperReplacement:
    """An open pool of one worker whose worker handler appends ``child`` to its ``_pool``."""
    finished = threading.Event()
    handler = threading.Thread(target=finished.wait, args=(_BOUND_S,))
    pool = _HelperPoolRecord(multiprocessing.pool.RUN, handler, processes=1)
    callback = vars(multiprocessing.pool.Pool)["_terminate_pool"].__get__(None, _HelperSubPool)
    finalizer = multiprocessing.util.Finalize(pool, callback)
    handler.start()
    stack.callback(handler.join, _BOUND_S)
    stack.callback(finished.set)
    stack.callback(finalizer.cancel)
    return _HelperReplacement(child, pool, functools.partial(pool._pool.append, child), None)


@pytest.mark.parametrize(
    ("replacing", "daemon"),
    [
        pytest.param(
            functools.partial(
                _helper_executor_replacing, concurrent.futures.process, "shutdown_lock"
            ),
            False,
            id="concurrent-futures",
        ),
        pytest.param(
            functools.partial(
                _helper_executor_replacing, loky.process_executor, "processes_management_lock"
            ),
            False,
            id="loky",
        ),
        pytest.param(_helper_pool_replacing, True, id="pool"),
    ],
)
def test_job_end_wait_leaves_a_replacement_worker_its_owner_adds_after_the_children_are_read(
    replacing: Callable[
        [pytest.MonkeyPatch, _HelperChild, contextlib.ExitStack[bool | None]], _HelperReplacement
    ],
    daemon: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An executor replacing a worker (``max_tasks_per_child``, an idle loky worker's timeout)
    starts it, then adds it to its manager's ``processes`` under a lock; an open pool's worker
    handler starts a replacement, then appends it to ``_pool``. A replacement that the job-end
    wait finds in ``active_children()`` before its owner added it is still its owner's: the wait
    reads an executor's workers under that lock and an open pool's once each worker it started is
    added, so the child sweep neither terminates nor joins it."""
    replacement = _HelperChild(daemon=daemon)
    _helper_job_end_records(monkeypatch, {}, list)
    with contextlib.ExitStack() as stack:
        children = replacing(monkeypatch, replacement, stack)
        monkeypatch.setattr(multiprocessing, "active_children", children)
        stack.callback(children.publisher.join, _BOUND_S)

        _helper_bounded_wait(worker._wait_for_stage_pools)

    assert children.started.is_set(), "the wait should have read the children"
    assert replacement.calls == [], "the child sweep should leave the replacement to its owner"


def test_job_end_wait_leaves_a_child_that_becomes_owned_while_its_exit_is_awaited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unowned child may become an executor worker while the sweep waits for its exit.
    Stop waiting for it without joining it or recording it as swept."""
    child = _HelperChild(daemon=False, exited=False)
    manager = _HelperOpenManagerThread({}, {})
    _helper_job_end_records(monkeypatch, {manager: _HelperWakeup()}, lambda: [child])
    swept = dict[int, multiprocessing.process.BaseProcess]()
    errors = list[Exception]()
    waiter = threading.Thread(
        target=_helper_record_errors,
        args=(functools.partial(worker._sweep_children, swept), errors),
        daemon=True,
    )
    waiter.start()
    try:
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the sweep must wait for an unowned child that has not exited"
        with manager.shutdown_lock:
            manager.processes[1] = child
        waiter.join(_BOUND_S)

        assert not waiter.is_alive(), "the sweep must leave the newly owned child alone"
        assert not errors, errors
        assert child.calls == [], "the sweep must not join or terminate the new worker"
        assert swept == {}, "a newly owned child must not be recorded as swept"
    finally:
        child._writer.close()
        waiter.join(_BOUND_S)
        child.close()


def test_job_end_wait_joins_a_child_whose_sentinel_stays_open_after_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminated child's grandchild may keep the sentinel's write end open.
    The exit code must end the wait without waiting for that pipe to close."""
    child = _HelperChild(daemon=True, exited=False)
    _helper_job_end_records(monkeypatch, {}, _HelperChildren([child]))
    errors = list[Exception]()
    waiter = threading.Thread(
        target=_helper_record_errors, args=(worker._wait_for_stage_pools, errors), daemon=True
    )
    waiter.start()
    try:
        waiter.join(_SETTLE_S)
        assert waiter.is_alive(), "the sweep must wait until the terminated child exits"
        assert child.calls == ["terminate"], "the unowned daemon child must be terminated first"

        child.exitcode = -signal.SIGTERM
        waiter.join(_BOUND_S)

        assert not waiter.is_alive(), (
            "the exit code must end the wait while the sentinel stays open"
        )
        assert not errors, errors
        assert child.calls == ["terminate", "join"], "the exited child must be joined"
        assert not child._exited.poll(), "the sentinel's write end must still be open"
    finally:
        child._writer.close()
        waiter.join(_BOUND_S)
        child.close()


# A pid above any kernel's `pid_max`, so it names no process.
_NO_PROCESS_PID = 2**31 - 1


@final
class _HelperReapedPopen(multiprocessing.popen_fork.Popen):
    """The ``Popen`` of a child that has exited and that another reaper collected, or that exited
    while SIGCHLD was ignored. It starts no process: its sentinel is ready, and ``poll()`` returns
    None, as ``Popen.poll()`` does when ``os.waitpid`` raises ECHILD."""

    def _launch(self, process_obj: multiprocessing.process.BaseProcess) -> None:
        sentinel, child_end = os.pipe()
        os.close(child_end)
        self.pid = _NO_PROCESS_PID
        self.sentinel = sentinel
        self.finalizer = multiprocessing.util.Finalize(self, os.close, (sentinel,))

    @override
    def poll(self, flag: int = os.WNOHANG) -> int | None:
        return None

    def _send_signal(self, sig: int) -> NoReturn:
        raise AssertionError(f"the wait sent signal {sig} to a child that has exited")


@final
class _HelperReapedChild(multiprocessing.process.BaseProcess):
    """A child that ``start()`` starts through ``_HelperReapedPopen``, whose ``join()``, as on
    ECHILD, leaves it in ``active_children()``. It counts its ``join()`` calls."""

    joins = 0

    @staticmethod
    def _Popen(process_obj: multiprocessing.process.BaseProcess) -> _HelperReapedPopen:  # noqa: N802 - the name BaseProcess.start() calls
        return _HelperReapedPopen(process_obj)

    @override
    def join(self, timeout: float | None = None) -> None:
        self.joins += 1
        super().join(timeout)


def test_job_end_wait_joins_once_a_child_another_reaper_collected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child that another reaper collected, or that exited while SIGCHLD was ignored, stays in
    ``active_children()`` after ``join()``, and ``is_alive()`` stays true: CPython's
    ``Popen.poll()`` takes ECHILD for a child still running. The child sweep waits on the child's
    sentinel and joins it once, and the wait ends, rather than finding it again on every pass."""
    monkeypatch.setattr(multiprocessing.process, "_children", set[object]())
    _helper_job_end_records(monkeypatch, {}, multiprocessing.process.active_children)
    child = _HelperReapedChild(target=int)
    child.start()
    try:
        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert child.joins == 1, f"the sweep should join the child once, not {child.joins} times"
        assert child.is_alive(), "multiprocessing still takes the child for running"
        assert multiprocessing.process.active_children() == [child], "join() leaves the child"
    finally:
        vars(child)["_popen"].close()


@pytest.fixture
def leftover_children_stopped() -> Generator[None]:
    """Terminate, then join within ``_BOUND_S``, each child process that the test started and left
    alive, so a failing test leaves no process behind."""
    before = set(multiprocessing.active_children())
    yield
    leftover = _helper_children_since(before)
    for child in leftover:
        child.terminate()
    for child in leftover:
        child.join(_BOUND_S)
        assert not child.is_alive(), "cleanup must leave no child running"


def _helper_children_since(
    before: set[multiprocessing.process.BaseProcess],
) -> list[multiprocessing.process.BaseProcess]:
    """The live child processes of this process that are not in ``before``."""
    return [child for child in multiprocessing.active_children() if child not in before]


def _helper_stop(child: multiprocessing.process.BaseProcess) -> None:
    """Terminate ``child``, a started process, where it is still alive, and join it within
    ``_BOUND_S``."""
    if child.is_alive():
        child.terminate()
    child.join(_BOUND_S)
    assert not child.is_alive(), "cleanup must leave no child running"


def _helper_write_after(path: str, seconds: float) -> str:
    """A task, or a child's target, still running when its job ends: it sleeps ``seconds``, then
    writes ``path``."""
    time.sleep(seconds)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("done")
    return "done"


def _helper_mark_then_write(started: str, path: str, seconds: float) -> str:
    """``_helper_write_after``, which first writes ``started``, so the test knows it runs."""
    with open(started, "w", encoding="utf-8") as handle:
        handle.write("started")
    return _helper_write_after(path, seconds)


def _helper_wait_for(path: pathlib.Path) -> None:
    """Return once ``path`` exists; fail the test after ``_BOUND_S``."""
    deadline = time.monotonic() + _BOUND_S
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear within {_BOUND_S} s"
        time.sleep(0.05)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_task_of_an_executor_shut_down_without_waiting(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: a ``concurrent.futures`` executor that the stage shut down with
    ``wait=False`` while a task was pending has its manager thread joined, so the task is done
    and its result loaded, and the executor's worker has exited, before the job ends."""
    done = tmp_path / "done"
    before = set(multiprocessing.active_children())
    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=_SPAWN)
    try:
        future = pool.submit(_helper_write_after, str(done), _TASK_S)
        (executor_worker,) = _helper_children_since(before)
        pool.shutdown(wait=False)
        assert not future.done(), "the task should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert future.done(), "the job should end only once the task is done"
        assert future.result(timeout=0) == "done", "the task's result should have loaded"
        assert done.exists(), "the task should have run to its end"
        assert not executor_worker.is_alive(), "the executor's worker should have exited"
    finally:
        _helper_bounded_wait(functools.partial(pool.shutdown, wait=True, cancel_futures=True))


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_tasks_of_an_open_executor_past_a_cancelled_one(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: an open ``concurrent.futures`` executor finishes its pending tasks before
    the job ends, past one that ``cancel()`` left in ``CANCELLED``, which counts as finished and
    does not run, and stays open with its worker alive: the next task runs on that worker."""
    first, second, third, cancelled_path = (
        tmp_path / name for name in ("first", "second", "third", "cancelled")
    )
    before = set(multiprocessing.active_children())
    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=_SPAWN)
    try:
        pending = [
            pool.submit(_helper_write_after, str(path), _TASK_S) for path in (first, second, third)
        ]
        (executor_worker,) = _helper_children_since(before)
        cancelled = pool.submit(_helper_write_after, str(cancelled_path), _TASK_S)
        assert cancelled.cancel(), "a task beyond the full call queue should still be cancellable"
        assert not pending[0].done(), "the executor must have pending work at job end"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert all(future.done() for future in pending), (
            "the job should end once its tasks are done"
        )
        assert first.exists(), "the first task should have run to its end"
        assert second.exists(), "the second task should have run to its end"
        assert third.exists(), "the third task should have run to its end"
        assert not cancelled_path.exists(), "the cancelled task should not run"
        assert executor_worker.is_alive(), "the executor's worker should stay alive"
        assert pool.submit(os.getpid).result(timeout=_BOUND_S) == executor_worker.pid, (
            "the executor should stay open and run the next task on the same worker"
        )
    finally:
        _helper_bounded_wait(functools.partial(pool.shutdown, wait=True, cancel_futures=True))


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_task_of_an_executor_no_object_holds(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: a ``concurrent.futures`` executor that no object holds any more, with a
    task pending, has its manager thread joined, so the task is done, and the executor's worker
    has exited, before the job ends."""
    done = tmp_path / "done"
    before = set(multiprocessing.active_children())
    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=_SPAWN)
    future = pool.submit(_helper_write_after, str(done), _TASK_S)
    (executor_worker,) = _helper_children_since(before)
    manager = cast("threading.Thread", cast("object", pool._executor_manager_thread))
    del pool
    try:
        gc.collect()
        assert not future.done(), "the task should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert future.done(), "the job should end only once the task is done"
        assert future.result(timeout=0) == "done", "the task's result should have loaded"
        assert done.exists(), "the task should have run to its end"
        assert not executor_worker.is_alive(), "the executor's worker should have exited"
    finally:
        manager.join(_BOUND_S)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_task_of_a_loky_executor_shut_down_without_waiting(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: the wait reads loky's records too. A ``loky`` executor shut down with
    ``wait=False`` while a task was pending has its manager thread joined, which joins the
    executor's worker, so the task is done and the worker has exited before the job ends."""
    done = tmp_path / "done"
    before = set(multiprocessing.active_children())
    executor = loky.ProcessPoolExecutor(max_workers=1)
    try:
        future = executor.submit(_helper_write_after, str(done), _TASK_S)
        (executor_worker,) = _helper_children_since(before)
        executor.shutdown(wait=False)
        assert not future.done(), "the task should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert future.done(), "the job should end only once the task is done"
        assert future.result(timeout=0) == "done", "the task's result should have loaded"
        assert done.exists(), "the task should have run to its end"
        assert not executor_worker.is_alive(), (
            "the executor's worker should have exited: its manager thread joins it"
        )
    finally:
        _helper_bounded_wait(functools.partial(executor.shutdown, wait=True, kill_workers=True))


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_task_of_an_open_loky_executor(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: an open ``loky`` executor finishes its pending task before the job ends
    and stays open with its worker alive: the next task runs on that worker."""
    done = tmp_path / "done"
    before = set(multiprocessing.active_children())
    executor = loky.ProcessPoolExecutor(max_workers=1)
    try:
        future = executor.submit(_helper_write_after, str(done), _TASK_S)
        (executor_worker,) = _helper_children_since(before)
        assert not future.done(), "the task should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert future.done(), "the job should end only once the task is done"
        assert done.exists(), "the task should have run to its end"
        assert executor_worker.is_alive(), "the executor's worker should stay alive"
        assert executor.submit(os.getpid).result(timeout=_BOUND_S) == executor_worker.pid, (
            "the executor should stay open and run the next task on the same worker"
        )
    finally:
        _helper_bounded_wait(functools.partial(executor.shutdown, wait=True, kill_workers=True))


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_apply_async_and_imap_tasks_of_an_open_pool(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: an open ``multiprocessing.Pool`` finishes its pending tasks before the
    job ends, an ``imap`` among them, which has no ``wait()``, and stays open with its worker
    alive: the next task runs on that worker."""
    applied_path, first, second = (tmp_path / name for name in ("applied", "first", "second"))
    before = set(multiprocessing.active_children())
    pool = _SPAWN.Pool(1)
    try:
        (pool_worker,) = _helper_children_since(before)
        applied = pool.apply_async(_helper_write_after, (str(applied_path), _TASK_S))
        mapped = pool.imap(
            functools.partial(_helper_write_after, seconds=_TASK_S), [str(first), str(second)]
        )
        assert not applied.ready(), "the tasks should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert applied.ready(), "the job should end only once the apply_async task is done"
        assert applied.get(timeout=0) == "done", "the task's result should have loaded"
        assert [mapped.next(timeout=0), mapped.next(timeout=0)] == ["done", "done"], (
            "the job should end only once the imap tasks are done"
        )
        assert applied_path.exists(), "the apply_async task should have run to its end"
        assert first.exists(), "the first imap task should have run to its end"
        assert second.exists(), "the second imap task should have run to its end"
        assert pool_worker.is_alive(), "the pool's worker should stay alive"
        assert pool.apply_async(os.getpid).get(timeout=_BOUND_S) == pool_worker.pid, (
            "the pool should stay open and run the next task on the same worker"
        )
    finally:
        _helper_bounded_wait(pool.terminate)
        _helper_bounded_wait(pool.join)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_finishes_the_task_of_an_open_pool_subclass(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: an open subclass of ``Pool`` that inherits ``_terminate_pool``, as
    ``joblib.pool.MemmappingPool`` does, finishes its pending task before the job ends and stays
    open with its worker alive, the next task running on that worker: its finalizer is told by
    the class the classmethod is bound to."""
    done = tmp_path / "done"
    before = set(multiprocessing.active_children())
    pool = _HelperSubPool(1, context=_SPAWN)
    try:
        (pool_worker,) = _helper_children_since(before)
        applied = pool.apply_async(_helper_write_after, (str(done), _TASK_S))
        assert not applied.ready(), "the task should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert applied.ready(), "the job should end only once the task is done"
        assert applied.get(timeout=0) == "done", "the task's result should have loaded"
        assert done.exists(), "the task should have run to its end"
        assert pool_worker.is_alive(), "the pool's worker should stay alive"
        assert pool.apply_async(os.getpid).get(timeout=_BOUND_S) == pool_worker.pid, (
            "the pool should stay open and run the next task on the same worker"
        )
    finally:
        _helper_bounded_wait(pool.terminate)
        _helper_bounded_wait(pool.join)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_joins_a_closed_pool_so_its_task_finishes(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: a ``multiprocessing.Pool`` that the stage closed without joining, while
    a task was pending, is joined: the task is done and the pool's workers have exited when the job
    ends."""
    done = tmp_path / "done"
    before = set(multiprocessing.active_children())
    pool = _SPAWN.Pool(1)
    try:
        applied = pool.apply_async(_helper_write_after, (str(done), _TASK_S))
        pool.close()
        assert not applied.ready(), "the task should still be pending when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert applied.ready(), "the job should end only once the task is done"
        assert applied.get(timeout=0) == "done", "the task's result should have loaded"
        assert done.exists(), "the task should have run to its end"
        assert _helper_children_since(before) == [], "the closed pool's workers should have exited"
    finally:
        _helper_bounded_wait(pool.terminate)
        _helper_bounded_wait(pool.join)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_joins_a_child_the_stage_started_once_it_finishes(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, completion: a non-daemon ``multiprocessing.Process`` that the stage started and left
    running is joined: it has done its work and exited when the job ends."""
    done = tmp_path / "done"
    child = _SPAWN.Process(target=_helper_write_after, args=(str(done), _TASK_S))
    child.start()
    try:
        assert child.is_alive(), "the child should still be running when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert not child.is_alive(), "the child should have exited when the job ends"
        assert child.exitcode == 0, "the child should have finished, not been stopped"
        assert done.exists(), "the child should have done its work"
    finally:
        _helper_stop(child)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_skips_the_tasks_shutdown_cancelled_and_joins_the_executor(
    tmp_path: pathlib.Path,
) -> None:
    """Row 33, cancellation: an executor shut down with ``wait=False, cancel_futures=True`` while a
    task runs and others wait ends its job within the bound: the cancelled tasks do not run, the
    running task finishes, and the executor's manager thread is joined."""
    started, blocking_path = tmp_path / "started", tmp_path / "blocking"
    queued_paths = [tmp_path / f"queued-{index}" for index in range(4)]
    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=_SPAWN)
    try:
        blocking = pool.submit(_helper_mark_then_write, str(started), str(blocking_path), _TASK_S)
        queued = [pool.submit(_helper_write_after, str(path), 0.0) for path in queued_paths]
        manager = cast("threading.Thread", cast("object", pool._executor_manager_thread))
        _helper_wait_for(started)
        pool.shutdown(wait=False, cancel_futures=True)

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert blocking.done(), "the running task should have finished"
        assert blocking_path.exists(), "the running task should have run to its end"
        cancelled = [
            path for path, future in zip(queued_paths, queued, strict=True) if future.cancelled()
        ]
        assert cancelled, "a task still waiting at the shutdown should be cancelled"
        assert not any(path.exists() for path in cancelled), "a cancelled task should not run"
        assert all(future.done() for future in queued), "each queued task should be done"
        assert not manager.is_alive(), "the executor's manager thread should be joined"
    finally:
        _helper_bounded_wait(functools.partial(pool.shutdown, wait=True, cancel_futures=True))


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_terminates_a_daemon_child_still_running() -> None:
    """Row 33, termination: a daemon ``multiprocessing.Process`` still running is terminated and
    joined before the job ends, as at process exit, rather than waited for."""
    child = _SPAWN.Process(target=time.sleep, args=(2 * _BOUND_S,), daemon=True)
    child.start()
    try:
        assert child.is_alive(), "the daemon child should still be running when the job ends"

        elapsed = _helper_bounded_wait(worker._wait_for_stage_pools)
        assert elapsed < _BOUND_S, "the wait must terminate the child, not wait out its sleep"

        assert not child.is_alive(), "the daemon child should be stopped when the job ends"
        assert child.exitcode == -signal.SIGTERM, "the daemon child should have been terminated"
    finally:
        _helper_stop(child)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_leaves_an_open_executor_with_its_worker() -> None:
    """Row 33, preservation: an open ``concurrent.futures`` executor used in one job stays open
    through the job-end wait: the next job's task runs on the same worker."""
    pool = concurrent.futures.ProcessPoolExecutor(1, mp_context=_SPAWN)
    try:
        first_job = pool.submit(os.getpid).result(timeout=_BOUND_S)

        _helper_bounded_wait(worker._wait_for_stage_pools)

        next_job = pool.submit(os.getpid).result(timeout=_BOUND_S)
        assert next_job == first_job, "the next job should run on the same worker"
    finally:
        _helper_bounded_wait(functools.partial(pool.shutdown, wait=True))


@pytest.mark.parametrize(
    ("context", "is_loky_process"),
    [
        pytest.param(None, True, id="loky"),
        pytest.param(_SPAWN, False, id="spawn"),
    ],
)
@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_leaves_an_open_loky_executor_with_its_worker(
    context: multiprocessing.context.BaseContext | None,
    is_loky_process: bool,
) -> None:
    """Row 33, preservation: an open ``loky`` executor used in one job stays open through the
    job-end wait, and its worker, which its manager thread's ``processes`` holds, is not swept:
    the worker stays alive, and the next job's task runs on it. On loky's own context the worker
    is a ``LokyProcess`` of either copy of loky; on the ``spawn`` context it is a
    ``SpawnProcess``, which the child sweep's ``LokyProcess`` class test misses."""
    before = set(multiprocessing.active_children())
    executor = loky.ProcessPoolExecutor(max_workers=1, context=context)
    try:
        first_job = executor.submit(os.getpid).result(timeout=_BOUND_S)
        (executor_worker,) = _helper_children_since(before)
        assert isinstance(executor_worker, _LOKY_PROCESSES) == is_loky_process, (
            "the worker should be a LokyProcess of either copy of loky only on loky's context"
        )
        assert executor_worker.pid == first_job, "job 1 should run on the executor's worker"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert executor_worker.is_alive(), "the executor's worker should stay alive"
        next_job = executor.submit(os.getpid).result(timeout=_BOUND_S)
        assert next_job == first_job, "the next job should run on the same worker"
    finally:
        _helper_bounded_wait(functools.partial(executor.shutdown, wait=True, kill_workers=True))


@pytest.mark.parametrize(
    "pool_class",
    [
        pytest.param(multiprocessing.pool.Pool, id="pool"),
        pytest.param(_HelperSubPool, id="pool-subclass"),
    ],
)
@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_leaves_an_open_pool_with_its_worker(
    pool_class: type[multiprocessing.pool.Pool],
) -> None:
    """Row 33, preservation: an open ``multiprocessing.Pool``, or a subclass that inherits
    ``_terminate_pool``, used in one job stays open through the job-end wait, its finalizer not
    run and its worker not swept: the next job's task runs on the same worker."""
    pool = pool_class(1, context=_SPAWN)
    try:
        first_job = pool.apply_async(os.getpid).get(timeout=_BOUND_S)

        _helper_bounded_wait(worker._wait_for_stage_pools)

        next_job = pool.apply_async(os.getpid).get(timeout=_BOUND_S)
        assert next_job == first_job, "the next job should run on the same worker"
    finally:
        _helper_bounded_wait(pool.terminate)
        _helper_bounded_wait(pool.join)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_leaves_a_manager_with_its_server() -> None:
    """Row 33, preservation: a ``SyncManager`` used in one job keeps its server process through the
    job-end wait, which the child sweep leaves alone: the next job reads the proxy the last one
    made."""
    before = set(multiprocessing.active_children())
    manager = _SPAWN.Manager()
    try:
        (server,) = _helper_children_since(before)
        shared = manager.dict()
        shared["job"] = 1

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert server.is_alive(), "the manager's server process should stay alive"
        assert shared["job"] == 1, "the next job should read the proxy the last one made"
    finally:
        _helper_bounded_wait(manager.shutdown)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_leaves_a_loky_process_the_stage_started_alive(
    mocker: MockerFixture,
) -> None:
    """Row 33, preservation: a non-daemon ``LokyProcess`` of loky that the stage started itself,
    outside any executor, and left running is left alone, as the child sweep leaves every
    ``LokyProcess``, of either copy's class: the wait ends within the bound, and the process is
    still running, neither terminated nor joined."""
    child = loky_process.LokyProcess(target=time.sleep, args=(2 * _BOUND_S,))
    child.start()
    try:
        terminate = mocker.spy(child, "terminate")
        join = mocker.spy(child, "join")
        assert child.is_alive(), "the process should still be running when the job ends"

        _helper_bounded_wait(worker._wait_for_stage_pools)

        assert child.is_alive(), "the process should still be running after the job ends"
        assert child.exitcode is None, "the process should have no exit code"
        assert terminate.call_count == 0, "the child sweep should not terminate the process"
        assert join.call_count == 0, "the child sweep should not join the process"
    finally:
        _helper_stop(child)


@pytest.mark.usefixtures("leftover_children_stopped")
def test_job_end_wait_process_leaves_the_workers_of_joblib_on_loky_alive() -> None:
    """Row 33, preservation: ``joblib.Parallel`` on the ``loky`` backend runs on joblib's own copy
    of loky, whose records the wait does not read. Its workers carry the ``LokyProcess`` class of
    the copy that registered the ``loky`` start method last, and the child sweep leaves every
    ``LokyProcess`` alone: they stay alive through the job-end wait, and the next job runs on
    them. The test takes the workers from joblib's executor, whichever class they carry."""
    executor: Any = None
    try:
        with joblib.Parallel(n_jobs=2, backend="loky", timeout=_BOUND_S) as parallel:
            first_job = set(parallel(joblib.delayed(os.getpid)() for _ in range(4)))
            # Joblib caches this executor after Parallel.__exit__; keep it for bounded cleanup.
            executor = cast("Any", parallel)._backend._workers
            joblib_workers = list(executor._processes.values())
            assert joblib_workers, "joblib's executor should have started its workers"
            assert all(
                isinstance(joblib_worker, _LOKY_PROCESSES) for joblib_worker in joblib_workers
            ), "joblib's workers should be a LokyProcess of either copy of loky"
            worker_pids = {joblib_worker.pid for joblib_worker in joblib_workers}
            assert first_job and first_job <= worker_pids, "job 1 should use joblib's loky workers"

            _helper_bounded_wait(worker._wait_for_stage_pools)

            assert all(joblib_worker.is_alive() for joblib_worker in joblib_workers), (
                "joblib's loky workers should stay alive"
            )
            next_job = set(parallel(joblib.delayed(os.getpid)() for _ in range(4)))
            assert next_job and next_job <= worker_pids, "job 2 should use the same workers"
    finally:
        if executor is not None:
            _helper_bounded_wait(functools.partial(executor.shutdown, wait=True, kill_workers=True))


@compose.stage
def _helper_submission_stage() -> str:
    return "transported"


def _helper_submission_info(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> worker.WorkerStageInfo:
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    with compose.Pipeline("transport", root=tmp_path) as pipeline:
        _helper_submission_stage()
    stage_info = pipeline.get_stage("transport/_helper_submission_stage")
    return executor_core.prepare_worker_info(
        stage_info,
        stage_code.stage_code(pipeline, stage_info, tmp_path, view=workspace.DISK, published=None),
        parameters.ParamsOverrides(),
        "transport-run",
        True,
        True,
        tmp_path,
        default_state_dir=tmp_path / ".pivot",
        store_spec=store_mod.StoreSpec(
            cache_dir=str(tmp_path / ".pivot" / "cache" / "files"),
            project_root=str(tmp_path),
            pipeline_name=pipeline.name,
            input_bindings=pipeline.input_bindings,
            checkout_modes=[],
        ),
    )


@final
class _HelperReductionCounter(queue.Queue[pivot_types.OutputMessage]):
    def __init__(self) -> None:
        super().__init__()
        self.reductions = 0

    @override
    def __reduce__(self) -> tuple[type[_HelperReductionCounter], tuple[()]]:
        self.reductions += 1
        return type(self), ()

    @override
    def __eq__(self, other: object) -> bool:
        return type(other) is type(self)


def test_stage_submission_preserves_worker_behavior(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """The envelope loads as the original entry, with one pickle memo and no reducer replay."""
    info = _helper_submission_info(tmp_path, monkeypatch)
    call = executor_core.StageCall()
    call.refusal = "A parent-only diagnostic from an earlier failed dump."
    counter = _HelperReductionCounter()
    arguments = ("transport/_helper_submission_stage", info, tmp_path / ".pivot" / "cache", counter)
    item = loky.process_executor._CallItem(1, call, arguments, {})
    completed = pivot_types.StageResult(
        status=pivot_types.StageStatus.RAN,
        reason="completed",
        input_hash=None,
        output_lines=[],
    )
    execute = mocker.patch.object(worker, "execute_stage", autospec=True, return_value=completed)

    loaded = _helper_sent_by_the_coordinator(item)

    assert loaded.fn is executor_core.execute_stage_as_job, (
        "the worker should receive the unchanged entry, not the parent envelope or its state"
    )
    assert loaded.args[0] == arguments[0], "the stage name should keep its position"
    assert loaded.args[2:] == arguments[2:], "cache and queue arguments should keep their positions"
    assert loaded.kwargs == {}, "the call should acquire no worker-side keyword"
    loaded_info = cast("worker.WorkerStageInfo", loaded.args[1])
    assert {key: value for key, value in loaded_info.items() if key not in {"func", "outs"}} == {
        key: value for key, value in info.items() if key not in {"func", "outs"}
    }, "the decoded stage info should keep every non-code value"
    assert loaded_info["func"]() == info["func"]() == "transported", (
        "the stage's code sent by value should keep its behavior"
    )
    assert [
        (out.identity, type(out.format), out.python_type, out.tag, out.directory)
        for out in loaded_info["outs"]
    ] == [
        (out.identity, type(out.format), out.python_type, out.tag, out.directory)
        for out in info["outs"]
    ], "the stage should keep its output declarations and loader types"
    assert counter.reductions == 1, "submission must not preflight or replay user reductions"
    assert loaded.fn(*loaded.args, **loaded.kwargs) is completed, (
        "the decoded call should return the unchanged entry's result"
    )
    execute.assert_called_once_with(*loaded.args, **loaded.kwargs)
    assert call(*loaded.args, **loaded.kwargs) is completed, (
        "calling the envelope directly should invoke the same entry with the same arguments"
    )
    assert execute.call_count == 2, "each call should invoke the worker entry exactly once"
    assert call.refusal == "A parent-only diagnostic from an earlier failed dump.", (
        "successful transport should leave the parent's diagnostic alone"
    )


def test_real_loky_failure_keeps_the_matching_wrapper_refusal(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real feeder records one refusal; another stage still executes through core's pool."""
    info = _helper_submission_info(tmp_path, monkeypatch)
    _helper_wrapt_library(monkeypatch)
    refused_info = info.copy()
    refused_info["func"] = _helper_held_copies(
        monkeypatch,
        "import wp_wlib\n\nW = wp_wlib.runtime()\n\n\ndef call():\n    return W(3)\n",
        "wp_submission",
    )["call"]
    refused_call = executor_core.StageCall()
    ordinary_call = executor_core.StageCall()
    with (
        executor_core.create_manager() as manager,
        executor_core.create_executor(1) as pool,
    ):
        output_queue = manager.Queue()
        refused = executor_core.submit(
            pool, 1, refused_call, "transport/refused", refused_info, tmp_path, output_queue
        )
        ordinary = executor_core.submit(
            pool,
            1,
            ordinary_call,
            "transport/_helper_submission_stage",
            info,
            tmp_path / ".pivot" / "cache",
            output_queue,
        )
        with pytest.raises(pickle.PicklingError) as raised:
            refused.result(timeout=60)
        selected = refused_call.refusal_for(raised.value)
        result = ordinary.result(timeout=60)

    assert (type(raised.value), str(raised.value)) == (
        pickle.PicklingError,
        "Could not pickle the task to send it to the workers.",
    ), "loky should keep its own feeder exception"
    assert (type(selected), str(selected)) == (
        exceptions.UnsendableValueError,
        _REFUSAL.format(binding="'W'", kind=_RUNTIME_WRAPPER),
    ), "only the matching envelope should recover the real pickler's refusal"
    assert ordinary_call.refusal is None, "a different submission should record no refusal"
    assert result["status"] == pivot_types.StageStatus.RAN, "the ordinary stage should still run"
    store = store_mod.WorkspaceStore(
        project_root=tmp_path, pipeline_name="transport", input_bindings={}
    )
    assert store.resolve_display_path(info["outs"][0]).read_text().strip() == "transported", (
        "the worker should execute the original stage and write its actual result"
    )


def test_a_submission_keeps_only_its_first_refusal() -> None:
    call = executor_core.StageCall()
    first = _HelperRefusingProxy(_square, _PROXIED)
    second = _HelperRefusingProxy(_square, {**_PROXIED, "__qualname__": "other"})
    ordinary_error = RuntimeError("worker error")
    generic = pickle.PicklingError("loky error")
    assert call.refusal_for(generic) is generic, "an empty envelope should keep the original error"
    failures = list[str]()
    for value in (first, second):
        item = loky.process_executor._CallItem(1, call, (value,), {})
        with pytest.raises(exceptions.UnsendableValueError) as raised:
            executor_core.Pickler(io.BytesIO()).dump(item)
        failures.append(str(raised.value))

    assert failures[0] != failures[1], "the two real dumps should refuse different objects"
    assert call.refusal == failures[0], "a later failing dump must not overwrite the first refusal"
    assert type(call.refusal) is str, "the envelope should keep text, not an exception or traceback"
    selected = call.refusal_for(generic)
    assert (type(selected), str(selected)) == (exceptions.UnsendableValueError, failures[0]), (
        "the matching pickle failure should select the first recorded diagnostic"
    )
    assert selected.__cause__ is None and selected.__traceback__ is None, (
        "the selected diagnostic must not retain the original reducer's traceback"
    )
    assert call.refusal_for(ordinary_error) is ordinary_error, (
        "a worker-body error should keep its identity even beside a recorded refusal"
    )
    assert (first.reductions, second.reductions) == (1, 1), "failing dumps must not replay reducers"


# What a dump pickles that holds a submission's envelope `call` and a refused `value` other than as
# the top-level call item: the value alone, or a list that encloses a call item of the envelope.
_OUTSIDE_THE_TOP_LEVEL: list[tuple[str, Callable[[executor_core.StageCall, object], object]]] = [
    ("ordinary-value", lambda _call, value: value),
    (
        "enclosed-call",
        lambda call, value: [loky.process_executor._CallItem(1, call, (value,), {})],
    ),
]


@pytest.mark.parametrize(
    "build", [pytest.param(build, id=name) for name, build in _OUTSIDE_THE_TOP_LEVEL]
)
def test_only_the_top_level_call_item_records_a_refusal(
    build: Callable[[executor_core.StageCall, object], object],
) -> None:
    call = executor_core.StageCall()
    value = _HelperRefusingProxy(_square, _PROXIED)
    obj = build(call, value)

    with pytest.raises(exceptions.UnsendableValueError):
        executor_core.Pickler(io.BytesIO()).dump(obj)

    assert call.refusal is None, (
        "a refusal outside the top-level stage call should have no receiver"
    )


@final
class _HelperLoadReference:
    def __init__(self, module_name: str, qualname: str) -> None:
        self.module_name = module_name
        self.qualname = qualname

    @override
    def __reduce__(self) -> tuple[Callable[..., object], tuple[str, str]]:
        return executor_core._load_reference, (self.module_name, self.qualname)


def _helper_reference_body(_reference: object, sentinel: pathlib.Path) -> None:
    sentinel.write_text("stage body ran")


@pytest.mark.parametrize(
    ("module_name", "qualname", "error_type"),
    [
        pytest.param("wp_absent_library", "square", "ModuleNotFoundError", id="missing-module"),
        pytest.param("math", "wp_absent_square", "AttributeError", id="missing-attribute"),
    ],
)
def test_reference_load_failure_does_not_run_stage(
    tmp_path: pathlib.Path, module_name: str, qualname: str, error_type: str
) -> None:
    sentinel = tmp_path / "body-ran"
    item = loky.process_executor._CallItem(
        1, _helper_reference_body, (_HelperLoadReference(module_name, qualname), sentinel), {}
    )
    buffer = io.BytesIO()
    executor_core.Pickler(buffer).dump(item)
    payload = tmp_path / "call.pickle"
    payload.write_bytes(buffer.getvalue())

    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import pathlib, pickle, sys; "
            + "call = pickle.loads(pathlib.Path(sys.argv[1]).read_bytes()); call()",
            str(payload),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert loaded.returncode == 1, "a missing reference should fail the loading interpreter"
    assert loaded.stderr.splitlines()[-1].startswith(f"{error_type}:"), (
        f"the reference loader should keep {error_type}, not introduce another decode boundary"
    )
    assert not sentinel.exists(), "reference load failure must happen before the stage body runs"
