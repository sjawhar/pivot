from __future__ import annotations

import ast
import inspect
import json
import pathlib
import sys
import types
from typing import Any, NotRequired, TypedDict, cast

import pytest
import yaml
from tests import conftest, helpers
from tests.fingerprint import relation_checks, shared_key_corpus, shared_key_routes, source_races

from pivot import api, fingerprint, loaded_source, skip, source_compilation
from pivot.storage import state

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


class _Sides(TypedDict):
    before: str
    after: str


class _Case(TypedDict):
    before: str
    after: NotRequired[str]
    initial_output: NotRequired[str]
    expected_after: NotRequired[str]
    support: NotRequired[dict[str, _Sides]]
    project_files: NotRequired[dict[str, _Sides]]
    output_path: NotRequired[str]
    no_row_test: NotRequired[bool]
    transport_failure: NotRequired[bool]
    assert_no_values: NotRequired[bool]


def _helper_after(case: _Case) -> str:
    assert "after" in case
    return case["after"]


_CASES: dict[str, _Case] = {
    "row1-add-default": _Case(
        before='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x\n\n_helper.__defaults__ = (9,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="1:2",
        expected_after="1:9",
    ),
}
_CASES.update(
    {
        "row2-edit-default": _Case(
            before=_helper_after(_CASES["row1-add-default"]),
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x\n\n_helper.__defaults__ = (7,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:9",
            expected_after="1:7",
        ),
        "row3-first-body": _Case(
            before=_CASES["row1-add-default"]["before"],
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x + 10\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="11:2",
        ),
        "row3-second-body": _Case(
            before=_CASES["row1-add-default"]["before"],
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x + 20\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:22",
        ),
        "row4-first-default": _Case(
            before=_CASES["row1-add-default"]["before"],
            after='from pivot import Pipeline, stage\n\ndef _helper(x=4):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="4:2",
        ),
        "row4-second-default": _Case(
            before=_CASES["row1-add-default"]["before"],
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=6):\n    return x\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:6",
        ),
        "row5-duplicate-value": _Case(
            before='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return x\n\n_SECOND = _helper\n\ndef _helper(x=2):\n    return x\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return x\n\n_SECOND = _helper\n\ndef _helper(x=2):\n    return x\n\n_SECOND.__defaults__ = (2,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:1:2",
            expected_after="1:2:2",
        ),
        "factory-same-line-swap": _Case(
            before='from pivot import Pipeline, stage\n\ndef _make(value):\n    class C:\n        def method(self, x=value):\n            return x\n    return C\n\nA = _make(1)\nB = _make(2)\nC = _make(3)\n\n@stage\ndef result() -> str:\n    return str(A().method()) + ":" + str(B().method()) + ":" + str(C().method())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\ndef _make(value):\n    class C:\n        def method(self, x=value):\n            return x\n    return C\n\nA = _make(1)\nB = _make(2)\nC = _make(3)\n\nB.method.__defaults__ = (3,)\nC.method.__defaults__ = (2,)\n\n@stage\ndef result() -> str:\n    return str(A().method()) + ":" + str(B().method()) + ":" + str(C().method())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2:3",
            expected_after="1:3:2",
        ),
        "const-within-node": _Case(
            before='from pivot import Pipeline, stage\n\nclass Config:\n    SCALE = 1\n\n_FIRST = Config\n\nclass Config:\n    SCALE = 2\n\n@stage\ndef result() -> str:\n    return str(_FIRST.SCALE) + ":" + str(Config.SCALE)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nclass Config:\n    SCALE = 1\n\n_FIRST = Config\n\nclass Config:\n    SCALE = 2\n\nConfig.SCALE = 9\n\n@stage\ndef result() -> str:\n    return str(_FIRST.SCALE) + ":" + str(Config.SCALE)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:9",
        ),
        "partial-args-within-node": _Case(
            before='from pivot import Pipeline, stage\n\nimport functools\n\ndef base(x=0):\n    return x\n\nclass Config:\n    OP = functools.partial(base, 1)\n\n_FIRST = Config\n\nclass Config:\n    OP = functools.partial(base, 2)\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport functools\n\ndef base(x=0):\n    return x\n\nclass Config:\n    OP = functools.partial(base, 1)\n\n_FIRST = Config\n\nclass Config:\n    OP = functools.partial(base, 2)\n\nConfig.OP = functools.partial(base, 9)\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:9",
        ),
        "partial-keywords-within-node": _Case(
            before='from pivot import Pipeline, stage\n\nimport functools\n\ndef base(x=0):\n    return x\n\nclass Config:\n    OP = functools.partial(base, x=1)\n\n_FIRST = Config\n\nclass Config:\n    OP = functools.partial(base, x=2)\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport functools\n\ndef base(x=0):\n    return x\n\nclass Config:\n    OP = functools.partial(base, x=1)\n\n_FIRST = Config\n\nclass Config:\n    OP = functools.partial(base, x=2)\n\nConfig.OP = functools.partial(base, x=9)\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:9",
        ),
        "schema": _Case(
            before='from pivot import Pipeline, stage\n\nimport pydantic\n\nclass Config(pydantic.BaseModel):\n    value: int = 1\n\n_FIRST = Config\n\nclass Config(pydantic.BaseModel):\n    value: int = 2\n\n@stage\ndef result() -> str:\n    return str(_FIRST().value) + ":" + str(Config().value)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport pydantic\n\nclass Config(pydantic.BaseModel):\n    value: int = 1\n\n_FIRST = Config\n\nclass Config(pydantic.BaseModel):\n    value: int = 2\n\n_FIRST.model_fields["value"].default = 9\n_FIRST.model_rebuild(force=True)\n\n@stage\ndef result() -> str:\n    return str(_FIRST().value) + ":" + str(Config().value)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="9:2",
        ),
        "different-to-equal": _Case(
            before=_helper_after(_CASES["row1-add-default"]),
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=2):\n    return x\n\n_helper.__defaults__ = (1,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:9",
            expected_after="1:1",
        ),
        "absent-to-equal-present": _Case(
            before='from pivot import Pipeline, stage\n\ndef _helper(x=(1,)):\n    return type(x).__name__\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return type(x).__name__\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\ndef _helper(x=(1,)):\n    return type(x).__name__\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return type(x).__name__\n\n_FIRST.__defaults__ = (1,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="tuple:int",
            expected_after="int:int",
        ),
        "row16-factory-dataclass": _Case(
            before='from pivot import Pipeline, stage\n\nimport dataclasses\n\ndef _make(value):\n    @dataclasses.dataclass\n    class D:\n        x: int = value\n    return D\n\nA = _make(1)\nB = _make(2)\n\n@stage\ndef result() -> str:\n    return str(A().x) + ":" + str(B().x)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport dataclasses\n\ndef _make(value):\n    @dataclasses.dataclass\n    class D:\n        x: int = value\n    return D\n\nA = _make(1)\nB = _make(5)\n\n@stage\ndef result() -> str:\n    return str(A().x) + ":" + str(B().x)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:5",
        ),
        "row6-warm-state": _Case(before=_CASES["row1-add-default"]["before"]),
    }
)
_CASES.update(
    {
        "row5-set-values": _Case(
            before=_helper_after(_CASES["row5-duplicate-value"]),
            after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return x\n\n_SECOND = _helper\n\ndef _helper(x=2):\n    return x\n\n_FIRST.__defaults__ = (3,)\n_SECOND.__defaults__ = (4,)\n_helper.__defaults__ = (2,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2:2",
            expected_after="3:4:2",
        ),
        "equal-to-different": _Case(
            before=_helper_after(_CASES["different-to-equal"]),
            after=_CASES["different-to-equal"]["before"],
            initial_output="1:1",
            expected_after="1:9",
        ),
        "row15-present-to-absent": _Case(
            before=_helper_after(_CASES["absent-to-equal-present"]),
            after='from pivot import Pipeline, stage\n\ndef _helper(x=(1,)):\n    return type(x).__name__\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return type(x).__name__\n\n_FIRST.__defaults__ = ((1,),)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="int:int",
            expected_after="tuple:int",
        ),
    }
)
_CASES["row5-swap-values"] = _Case(
    before=_helper_after(_CASES["row5-set-values"]),
    after='from pivot import Pipeline, stage\n\ndef _helper(x=1):\n    return x\n\n_FIRST = _helper\n\ndef _helper(x=1):\n    return x\n\n_SECOND = _helper\n\ndef _helper(x=2):\n    return x\n\n_FIRST.__defaults__ = (3,)\n_SECOND.__defaults__ = (2,)\n_helper.__defaults__ = (4,)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
    initial_output="3:4:2",
    expected_after="3:2:4",
)

_CASES.update(
    {
        "row17-default-changed-literal": _Case(
            before='from pivot import Pipeline, stage\n\ndef _helper(x=[1]):\n    return str(x)\n\n_FIRST = _helper\n\ndef _helper(x=[2]):\n    return str(x)\n\n_FIRST.__defaults__ = ([5],)\n_helper.__defaults__ = ([6],)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\ndef _helper(x=[1]):\n    return str(x)\n\n_FIRST = _helper\n\ndef _helper(x=[2]):\n    return str(x)\n\n_FIRST.__defaults__ = ([5],)\n_helper.__defaults__ = ([7],)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="[5]:[6]",
            expected_after="[5]:[7]",
        ),
        "row17-default-immutable-text": _Case(
            before='from pivot import Pipeline, stage\n\n_T1 = (1, 2)\n_T2 = (3, 4)\n\ndef _helper(x=_T1):\n    return str(x)\n\n_FIRST = _helper\n\ndef _helper(x=_T2):\n    return str(x)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n_T1 = (1, 2)\n_T2 = (3, 4)\n\ndef _helper(x=_T1):\n    return str(x)\n\n_FIRST = _helper\n\ndef _helper(x=_T2):\n    return str(x)\n\n_helper.__defaults__ = ((7, 8),)\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="(1, 2):(3, 4)",
            expected_after="(1, 2):(7, 8)",
        ),
        "row17-self-scalar-const": _Case(
            before='from pivot import Pipeline, stage\n\nclass C:\n    SCALE = 1\n\n    def show(self):\n        return str(self.SCALE)\n\n_FIRST = C\n\nclass C:\n    SCALE = 2\n\n    def show(self):\n        return str(self.SCALE)\n\n@stage\ndef result() -> str:\n    return _FIRST().show() + ":" + C().show()\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nclass C:\n    SCALE = 1\n\n    def show(self):\n        return str(self.SCALE)\n\n_FIRST = C\n\nclass C:\n    SCALE = 2\n\n    def show(self):\n        return str(self.SCALE)\n\n_FIRST.SCALE = 9\n\n@stage\ndef result() -> str:\n    return _FIRST().show() + ":" + C().show()\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="9:2",
        ),
        "row17-self-enum-const": _Case(
            before='from pivot import Pipeline, stage\n\nimport enum\n\nclass Mode(enum.Enum):\n    A = "a"\n    B = "b"\n\nclass C:\n    MODE = Mode.A\n\n    def show(self):\n        return self.MODE.value\n\n_FIRST = C\n\nclass C:\n    MODE = Mode.A\n\n    def show(self):\n        return self.MODE.value\n\n@stage\ndef result() -> str:\n    return _FIRST().show() + ":" + C().show()\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport enum\n\nclass Mode(enum.Enum):\n    A = "a"\n    B = "b"\n\nclass C:\n    MODE = Mode.A\n\n    def show(self):\n        return self.MODE.value\n\n_FIRST = C\n\nclass C:\n    MODE = Mode.A\n\n    def show(self):\n        return self.MODE.value\n\n_FIRST.MODE = Mode.B\n\n@stage\ndef result() -> str:\n    return _FIRST().show() + ":" + C().show()\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="a:a",
            expected_after="b:a",
        ),
        "row17-class-read-enum-const": _Case(
            before='from pivot import Pipeline, stage\n\nimport enum\n\nclass Mode(enum.Enum):\n    A = "a"\n    B = "b"\n\nclass C:\n    MODE = Mode.A\n\n_FIRST = C\n\nclass C:\n    MODE = Mode.A\n\n@stage\ndef result() -> str:\n    return _FIRST.MODE.value + ":" + C.MODE.value\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport enum\n\nclass Mode(enum.Enum):\n    A = "a"\n    B = "b"\n\nclass C:\n    MODE = Mode.A\n\n_FIRST = C\n\nclass C:\n    MODE = Mode.A\n\nC.MODE = Mode.B\n\n@stage\ndef result() -> str:\n    return _FIRST.MODE.value + ":" + C.MODE.value\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="a:a",
            expected_after="a:b",
        ),
        "row17-class-attr-ext": _Case(
            before='from pivot import Pipeline, stage\n\nimport math\n\nclass Config:\n    AGG = math.floor\n\n_FIRST = Config\n\nclass Config:\n    AGG = math.ceil\n\n@stage\ndef result() -> str:\n    return str(_FIRST.AGG(1.5)) + ":" + str(Config.AGG(1.5))\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport math\n\nclass Config:\n    AGG = math.floor\n\n_FIRST = Config\n\nclass Config:\n    AGG = math.ceil\n\nConfig.AGG = math.trunc\n\n@stage\ndef result() -> str:\n    return str(_FIRST.AGG(1.5)) + ":" + str(Config.AGG(1.5))\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:1",
        ),
        "row17-class-attr-closure-cell-first": _Case(
            before='from pivot import Pipeline, stage\n\ndef _make(value):\n    def op():\n        return value\n    return op\n\nclass Config:\n    OP = _make(1)\n\n_FIRST = Config\n\nclass Config:\n    OP = _make(2)\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\ndef _make(value):\n    def op():\n        return value\n    return op\n\nclass Config:\n    OP = _make(1)\n\n_FIRST = Config\n\nclass Config:\n    OP = _make(2)\n\n_FIRST.OP = _make(9)\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="9:2",
        ),
        "row17-model-config": _Case(
            before='from pivot import Pipeline, stage\n\nimport pydantic\n\nclass M(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(str_strip_whitespace=False)\n    v: str = "a"\n\n    def show(self):\n        return str(self.model_config.get("str_strip_whitespace"))\n\n_FIRST = M\n\nclass M(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(str_strip_whitespace=False)\n    v: str = "a"\n\n    def show(self):\n        return str(self.model_config.get("str_strip_whitespace"))\n\n@stage\ndef result() -> str:\n    return _FIRST().show() + ":" + M().show()\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nimport pydantic\n\nclass M(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(str_strip_whitespace=False)\n    v: str = "a"\n\n    def show(self):\n        return str(self.model_config.get("str_strip_whitespace"))\n\n_FIRST = M\n\nclass M(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(str_strip_whitespace=False)\n    v: str = "a"\n\n    def show(self):\n        return str(self.model_config.get("str_strip_whitespace"))\n\n_FIRST.model_config["str_strip_whitespace"] = True\n\n@stage\ndef result() -> str:\n    return _FIRST().show() + ":" + M().show()\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="False:False",
            expected_after="True:False",
        ),
        "row17-wrapped-instance-selfref": _Case(
            before='from pivot import Pipeline, stage\n\nclass Source:\n    def __init__(self, n):\n        self.n = n\n\n    def __call__(self):\n        return self.n\n\ndef _wrap(target):\n    def wrapper():\n        return wrapper.__wrapped__()\n    wrapper.__wrapped__ = target\n    return wrapper\n\nclass Config:\n    OP = _wrap(Source(1))\n\n_FIRST = Config\n\nclass Config:\n    OP = _wrap(Source(2))\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\nclass Source:\n    def __init__(self, n):\n        self.n = n\n\n    def __call__(self):\n        return self.n\n\ndef _wrap(target):\n    def wrapper():\n        return wrapper.__wrapped__()\n    wrapper.__wrapped__ = target\n    return wrapper\n\nclass Config:\n    OP = _wrap(Source(1))\n\n_FIRST = Config\n\nclass Config:\n    OP = _wrap(Source(2))\n\n_FIRST.OP.__wrapped__.n = 9\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="9:2",
        ),
    }
)

_LRU_PIPELINE = 'from pivot import Pipeline, stage\nimport lru_helpers\n\n@stage\ndef result() -> str:\n    return str(lru_helpers._FIRST.cache_parameters()["maxsize"]) + ":" + str(lru_helpers._helper.cache_parameters()["maxsize"])\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_LRU_BEFORE = "import functools\n\ndef _impl(x):\n    return x\n\n_FIRST = functools.lru_cache(maxsize=1)(_impl)\n_helper = functools.lru_cache(maxsize=2)(_impl)\n"
_LOADER_PIPELINE = 'from typing import Annotated, TypedDict\n\nfrom pivot import Pipeline, no_fingerprint, stage\nfrom wlib import Writes\n\n\nclass Written(TypedDict):\n    out: Annotated[str, Writes()]\n\n\n@stage\ndef result() -> Written:\n    return {"out": "v"}\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_LOADER_NO_FINGERPRINT = 'from typing import Annotated, TypedDict\n\nfrom pivot import Pipeline, no_fingerprint, stage\nfrom wlib import Writes\n\n\nclass Written(TypedDict):\n    out: Annotated[str, Writes()]\n\n\n@stage\n@no_fingerprint()\ndef result() -> Written:\n    return {"out": "v"}\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_LOADER_FILES = {
    "wlib.py": _Sides(
        before='import dataclasses\nimport pathlib\n\nfrom pivot import loaders\n\n\ndef _helper(x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x=2):\n    return x\n\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(loaders.Writer[str]):\n    def save(self, data: str, path: pathlib.Path) -> None:\n        path.write_text(data + ":" + str(_FIRST()) + ":" + str(_helper()))\n',
        after='import dataclasses\nimport pathlib\n\nfrom pivot import loaders\n\n\ndef _helper(x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x=2):\n    return x\n\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(loaders.Writer[str]):\n    def save(self, data: str, path: pathlib.Path) -> None:\n        path.write_text(data + ":" + str(_FIRST()) + ":" + str(_helper()))\n\n_helper.__defaults__ = (9,)\n',
    ),
}
_CASES.update(
    {
        "row17-lru-cache-parameters-second": _Case(
            before=_LRU_PIPELINE,
            after=_LRU_PIPELINE,
            initial_output="1:2",
            expected_after="1:3",
            support={
                "lru_helpers.py": _Sides(
                    before=_LRU_BEFORE,
                    after="import functools\n\ndef _impl(x):\n    return x\n\n_FIRST = functools.lru_cache(maxsize=1)(_impl)\n_helper = functools.lru_cache(maxsize=3)(_impl)\n",
                )
            },
        ),
        "row17-lru-cache-parameters-first": _Case(
            before=_LRU_PIPELINE,
            after=_LRU_PIPELINE,
            initial_output="1:2",
            expected_after="4:2",
            support={
                "lru_helpers.py": _Sides(
                    before=_LRU_BEFORE,
                    after="import functools\n\ndef _impl(x):\n    return x\n\n_FIRST = functools.lru_cache(maxsize=4)(_impl)\n_helper = functools.lru_cache(maxsize=2)(_impl)\n",
                )
            },
        ),
        "loader-fingerprinted": _Case(
            before=_LOADER_PIPELINE,
            after=_LOADER_PIPELINE,
            initial_output="v:1:2",
            expected_after="v:1:9",
            project_files=_LOADER_FILES,
            output_path="data/probe/result/out.dat",
        ),
        "loader-no-fingerprint": _Case(
            before=_LOADER_NO_FINGERPRINT,
            after=_LOADER_NO_FINGERPRINT,
            initial_output="v:1:2",
            expected_after="v:1:9",
            project_files=_LOADER_FILES,
            output_path="data/probe/result/out.dat",
        ),
        "absence-class-attr-logger": _Case(
            before='import logging\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = logging.getLogger("bet2642")\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return (str(first) if isinstance(first, int) else first.name) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import logging\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = logging.getLogger("bet2642")\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return (str(first) if isinstance(first, int) else first.name) + ":" + str(Config.SCALE)\n\n_FIRST.SCALE = 1\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="bet2642:1",
            expected_after="1:1",
        ),
        "absence-class-attr-staticmethod": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Config:\n    @staticmethod\n    def SCALE():\n        return 5\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return str(first if isinstance(first, int) else first()) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    @staticmethod\n    def SCALE():\n        return 5\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return str(first if isinstance(first, int) else first()) + ":" + str(Config.SCALE)\n\n_FIRST.SCALE = 1\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="5:1",
            expected_after="1:1",
        ),
        "absence-class-attr-user-function": _Case(
            before='from pivot import Pipeline, stage\n\n\ndef _five():\n    return 5\n\n\nclass Config:\n    SCALE = _five\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return str(_five()) + ":" + str(first if isinstance(first, int) else first()) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\ndef _five():\n    return 5\n\n\nclass Config:\n    SCALE = _five\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return str(_five()) + ":" + str(first if isinstance(first, int) else first()) + ":" + str(Config.SCALE)\n\n_FIRST.SCALE = 1\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="5:5:1",
            expected_after="5:1:1",
        ),
        "absence-class-attr-library-module": _Case(
            before='import json\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = json\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return (str(first) if isinstance(first, int) else first.__name__) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import json\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = json\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    first = _FIRST.SCALE\n    return (str(first) if isinstance(first, int) else first.__name__) + ":" + str(Config.SCALE)\n\n_FIRST.SCALE = 1\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="json:1",
            expected_after="1:1",
        ),
    }
)

_CASES.update(
    {
        "round5-default-removed": _Case(
            before='from pivot import Pipeline, stage\n\n\ndef _helper(x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x=1):\n    return x\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST())\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(_helper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\ndef _helper(x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x=1):\n    return x\n\n_FIRST.__defaults__ = None\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST())\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(_helper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:1",
            expected_after="missing:1",
        ),
        "round5-kwdefault-removed": _Case(
            before='from pivot import Pipeline, stage\n\n\ndef _helper(*, x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(*, x=1):\n    return x\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST())\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(_helper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\ndef _helper(*, x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(*, x=1):\n    return x\n\n_FIRST.__kwdefaults__ = None\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST())\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(_helper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:1",
            expected_after="missing:1",
        ),
        "round5-factory-missing-to-int": _Case(
            before='import dataclasses\n\nfrom pivot import Pipeline, stage\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(dataclasses.MISSING)\nB = make(int)\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A().f)\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import dataclasses\n\nfrom pivot import Pipeline, stage\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(int)\nB = make(int)\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A().f)\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing:0",
            expected_after="0:0",
        ),
        "round5-factory-missing-to-partial": _Case(
            before='import dataclasses\nimport functools\n\nfrom pivot import Pipeline, stage\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(dataclasses.MISSING)\nB = make(functools.partial(int, "5", base=10))\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A().f)\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import dataclasses\nimport functools\n\nfrom pivot import Pipeline, stage\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(functools.partial(int, "5", base=10))\nB = make(functools.partial(int, "5", base=10))\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A().f)\n    except TypeError:\n        first = "missing"\n    return first + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing:5",
            expected_after="5:5",
        ),
        "round6-wrapped-ext-first": _Case(
            before='import math\n\nfrom pivot import Pipeline, stage\n\n\ndef _wrap(target):\n    def wrapper(x):\n        return wrapper.__wrapped__(x)\n\n    wrapper.__wrapped__ = target\n    return wrapper\n\n\nclass Config:\n    OP = _wrap(math.floor)\n\n\n_FIRST = Config\n\n\nclass Config:\n    OP = _wrap(math.ceil)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP(-1.5)) + ":" + str(Config.OP(-1.5))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import math\n\nfrom pivot import Pipeline, stage\n\n\ndef _wrap(target):\n    def wrapper(x):\n        return wrapper.__wrapped__(x)\n\n    wrapper.__wrapped__ = target\n    return wrapper\n\n\nclass Config:\n    OP = _wrap(math.floor)\n\n\n_FIRST = Config\n\n\nclass Config:\n    OP = _wrap(math.ceil)\n\n_FIRST.OP.__wrapped__ = math.ceil\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP(-1.5)) + ":" + str(Config.OP(-1.5))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="-2:-1",
            expected_after="-1:-1",
        ),
        "round6-partial-func-second": _Case(
            before='import functools\nimport math\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    OP = functools.partial(math.floor, -1.5)\n\n\n_FIRST = Config\n\n\nclass Config:\n    OP = functools.partial(math.ceil, -1.5)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import functools\nimport math\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    OP = functools.partial(math.floor, -1.5)\n\n\n_FIRST = Config\n\n\nclass Config:\n    OP = functools.partial(math.ceil, -1.5)\n\nConfig.OP = functools.partial(math.floor, -1.5)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="-2:-1",
            expected_after="-2:-2",
        ),
        "round6-partialmethod-member-first": _Case(
            before='import functools\n\nfrom pivot import Pipeline, stage\n\n\ndef multiply(self, x, k=1):\n    return x * k\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=2)\n\n\n_FIRST = Scaler\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=3)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().apply(1)) + ":" + str(Scaler().apply(1))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import functools\n\nfrom pivot import Pipeline, stage\n\n\ndef multiply(self, x, k=1):\n    return x * k\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=2)\n\n\n_FIRST = Scaler\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=3)\n\n_FIRST.apply = functools.partialmethod(multiply, k=5)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().apply(1)) + ":" + str(Scaler().apply(1))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="2:3",
            expected_after="5:3",
        ),
        "round6-factory-receiver-second": _Case(
            before='import dataclasses\nimport types\n\nfrom pivot import Pipeline, stage\n\n\ndef _ident(self):\n    return self\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(types.MethodType(_ident, 1))\nB = make(types.MethodType(_ident, 2))\n\n\n@stage\ndef result() -> str:\n    return str(A().f) + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import dataclasses\nimport types\n\nfrom pivot import Pipeline, stage\n\n\ndef _ident(self):\n    return self\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(types.MethodType(_ident, 1))\nB = make(types.MethodType(_ident, 3))\n\n\n@stage\ndef result() -> str:\n    return str(A().f) + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            transport_failure=True,
        ),
    }
)
_CASES.update(
    {
        "round5-default-restored": _Case(
            before=_helper_after(_CASES["round5-default-removed"]),
            after=_CASES["round5-default-removed"]["before"],
            initial_output="missing:1",
            expected_after="1:1",
        ),
        "round5-kwdefault-restored": _Case(
            before=_helper_after(_CASES["round5-kwdefault-removed"]),
            after=_CASES["round5-kwdefault-removed"]["before"],
            initial_output="missing:1",
            expected_after="1:1",
        ),
        "round5-factory-int-to-missing": _Case(
            before=_helper_after(_CASES["round5-factory-missing-to-int"]),
            after=_CASES["round5-factory-missing-to-int"]["before"],
            initial_output="0:0",
            expected_after="missing:0",
        ),
        "round5-factory-partial-to-missing": _Case(
            before=_helper_after(_CASES["round5-factory-missing-to-partial"]),
            after=_CASES["round5-factory-missing-to-partial"]["before"],
            initial_output="5:5",
            expected_after="missing:5",
        ),
        "round6-wrapped-ext-second": _Case(
            before=_CASES["round6-wrapped-ext-first"]["before"],
            after='import math\n\nfrom pivot import Pipeline, stage\n\n\ndef _wrap(target):\n    def wrapper(x):\n        return wrapper.__wrapped__(x)\n\n    wrapper.__wrapped__ = target\n    return wrapper\n\n\nclass Config:\n    OP = _wrap(math.floor)\n\n\n_FIRST = Config\n\n\nclass Config:\n    OP = _wrap(math.ceil)\n\nConfig.OP.__wrapped__ = math.floor\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP(-1.5)) + ":" + str(Config.OP(-1.5))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="-2:-1",
            expected_after="-2:-2",
        ),
        "round6-partial-func-first": _Case(
            before=_CASES["round6-partial-func-second"]["before"],
            after='import functools\nimport math\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    OP = functools.partial(math.floor, -1.5)\n\n\n_FIRST = Config\n\n\nclass Config:\n    OP = functools.partial(math.ceil, -1.5)\n\n_FIRST.OP = functools.partial(math.ceil, -1.5)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST.OP()) + ":" + str(Config.OP())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="-2:-1",
            expected_after="-1:-1",
        ),
        "round6-partialmethod-member-second": _Case(
            before=_CASES["round6-partialmethod-member-first"]["before"],
            after='import functools\n\nfrom pivot import Pipeline, stage\n\n\ndef multiply(self, x, k=1):\n    return x * k\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=2)\n\n\n_FIRST = Scaler\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=3)\n\nScaler.apply = functools.partialmethod(multiply, k=5)\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().apply(1)) + ":" + str(Scaler().apply(1))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="2:3",
            expected_after="2:5",
        ),
        "round6-factory-receiver-first": _Case(
            before=_CASES["round6-factory-receiver-second"]["before"],
            after='import dataclasses\nimport types\n\nfrom pivot import Pipeline, stage\n\n\ndef _ident(self):\n    return self\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(types.MethodType(_ident, 3))\nB = make(types.MethodType(_ident, 2))\n\n\n@stage\ndef result() -> str:\n    return str(A().f) + ":" + str(B().f)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            transport_failure=True,
        ),
    }
)

_RECEIVER_PIPELINE = 'from pivot import Pipeline, stage\nimport receiver_helpers\n\n@stage\ndef result() -> str:\n    return str(receiver_helpers.A().f) + ":" + str(receiver_helpers.B().f)\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_RECEIVER_BEFORE = "import dataclasses\nimport types\n\n\ndef _ident(self):\n    return self\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(types.MethodType(_ident, 1))\nB = make(types.MethodType(_ident, 2))\n"
_CASES.update(
    {
        "receiver-module-second": _Case(
            before=_RECEIVER_PIPELINE,
            after=_RECEIVER_PIPELINE,
            initial_output="1:2",
            expected_after="1:3",
            support={
                "receiver_helpers.py": _Sides(
                    before=_RECEIVER_BEFORE,
                    after="import dataclasses\nimport types\n\n\ndef _ident(self):\n    return self\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(types.MethodType(_ident, 1))\nB = make(types.MethodType(_ident, 3))\n",
                )
            },
        ),
        "receiver-module-first": _Case(
            before=_RECEIVER_PIPELINE,
            after=_RECEIVER_PIPELINE,
            initial_output="1:2",
            expected_after="3:2",
            support={
                "receiver_helpers.py": _Sides(
                    before=_RECEIVER_BEFORE,
                    after="import dataclasses\nimport types\n\n\ndef _ident(self):\n    return self\n\n\ndef make(factory):\n    @dataclasses.dataclass\n    class C:\n        f: object = dataclasses.field(default_factory=factory)\n\n    return C\n\n\nA = make(types.MethodType(_ident, 3))\nB = make(types.MethodType(_ident, 2))\n",
                )
            },
        ),
    }
)

_CASES.update(
    {
        "round8-module-objects-first": _Case(
            before='import types\n\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\nA.SCALE = 1\nB = types.ModuleType("cfg")\nB.SCALE = 2\n\n\n@stage\ndef result() -> str:\n    return str(A.SCALE) + ":" + str(B.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import types\n\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\nA.SCALE = 1\nB = types.ModuleType("cfg")\nB.SCALE = 2\n\nA.SCALE = 7\n\n\n@stage\ndef result() -> str:\n    return str(A.SCALE) + ":" + str(B.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="7:2",
        ),
        "round8-function-copy-globals-first": _Case(
            before='import types\n\nfrom pivot import Pipeline, stage\n\nTOKEN = 1\n\n\ndef _reader():\n    return TOKEN\n\n\n_OTHER_GLOBALS = {"__name__": __name__, "__builtins__": __builtins__, "TOKEN": 2}\n_other = types.FunctionType(_reader.__code__, _OTHER_GLOBALS, "_reader")\n\n\n@stage\ndef result() -> str:\n    return str(_reader()) + ":" + str(_other())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import types\n\nfrom pivot import Pipeline, stage\n\nTOKEN = 1\n\n\ndef _reader():\n    return TOKEN\n\n\n_OTHER_GLOBALS = {"__name__": __name__, "__builtins__": __builtins__, "TOKEN": 2}\n_other = types.FunctionType(_reader.__code__, _OTHER_GLOBALS, "_reader")\n\nTOKEN = 7\n\n\n@stage\ndef result() -> str:\n    return str(_reader()) + ":" + str(_other())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="7:2",
            no_row_test=True,
        ),
        "round8-exec-modules-first": _Case(
            before='import sys\nimport types\n\nfrom pivot import Pipeline, stage\n\na = types.ModuleType("shared_g")\nb = types.ModuleType("shared_g")\nexec("TOKEN = 1\\ndef f():\\n    return TOKEN\\n", vars(a))\nexec("TOKEN = 2\\ndef f():\\n    return TOKEN\\n", vars(b))\nsys.modules["shared_g"] = b\n\n\n@stage\ndef result() -> str:\n    return str(a.f()) + ":" + str(b.f())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import sys\nimport types\n\nfrom pivot import Pipeline, stage\n\na = types.ModuleType("shared_g")\nb = types.ModuleType("shared_g")\nexec("TOKEN = 1\\ndef f():\\n    return TOKEN\\n", vars(a))\nexec("TOKEN = 2\\ndef f():\\n    return TOKEN\\n", vars(b))\nsys.modules["shared_g"] = b\n\na.TOKEN = 7\n\n\n@stage\ndef result() -> str:\n    return str(a.f()) + ":" + str(b.f())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            no_row_test=True,
        ),
        "extra-keyword-default": _Case(
            before=shared_key_corpus.EXTRA_KEYWORD_DEFAULT,
            after=shared_key_corpus.EXTRA_KEYWORD_DEFAULT,
            no_row_test=True,
        ),
        "cross-kind-instance-first": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = 1\n\n    def scaled(self, x):\n        return x * self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 2\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().scaled(1)) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = 1\n\n    def scaled(self, x):\n        return x * self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 2\n\n\n_FIRST.SCALE = 9\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().scaled(1)) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="9:2",
        ),
        "cross-kind-first-absent-to-equal": _Case(
            before='import logging\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = logging.getLogger("bet2642")\n\n    def get(self):\n        return self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\ndef _show(v):\n    return str(v) if isinstance(v, int) else v.name\n\n\n@stage\ndef result() -> str:\n    return _show(_FIRST().get()) + ":" + _show(Config.SCALE)\n\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import logging\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = logging.getLogger("bet2642")\n\n    def get(self):\n        return self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\ndef _show(v):\n    return str(v) if isinstance(v, int) else v.name\n\n\n@stage\ndef result() -> str:\n    return _show(_FIRST().get()) + ":" + _show(Config.SCALE)\n\n\n_FIRST.SCALE = 1\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="bet2642:1",
            expected_after="1:1",
        ),
        "cross-kind-second-absent-to-equal": _Case(
            before='import logging\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = 1\n\n    def get(self):\n        return self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = logging.getLogger("bet2642")\n\n\ndef _show(v):\n    return str(v) if isinstance(v, int) else v.name\n\n\n@stage\ndef result() -> str:\n    return _show(_FIRST().get()) + ":" + _show(Config.SCALE)\n\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import logging\n\nfrom pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = 1\n\n    def get(self):\n        return self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = logging.getLogger("bet2642")\n\n\ndef _show(v):\n    return str(v) if isinstance(v, int) else v.name\n\n\n@stage\ndef result() -> str:\n    return _show(_FIRST().get()) + ":" + _show(Config.SCALE)\n\n\nConfig.SCALE = 1\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:bet2642",
            expected_after="1:1",
        ),
        "two-owner-hidden-wrapped-change": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Source:\n    def __init__(self):\n        self.v = 1\n\n\n_SRC = Source()\n\n\nclass C:\n    def m(self, __wrapped__=1):\n        return vars(C)["m"].__wrapped__.v\n\n    m.__wrapped__ = _SRC\n\n\n_FIRST = C\n\n\nclass C:\n    def m(self, __wrapped__=1):\n        return vars(C)["m"].__wrapped__.v * 10\n\n    m.__wrapped__ = _SRC\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().m()) + ":" + str(C().m())\n\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Source:\n    def __init__(self):\n        self.v = 1\n\n\n_SRC = Source()\n\n\nclass C:\n    def m(self, __wrapped__=1):\n        return vars(C)["m"].__wrapped__.v\n\n    m.__wrapped__ = _SRC\n\n\n_FIRST = C\n\n\nclass C:\n    def m(self, __wrapped__=1):\n        return vars(C)["m"].__wrapped__.v * 10\n\n    m.__wrapped__ = _SRC\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().m()) + ":" + str(C().m())\n\n\n_SRC.v = 2\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:10",
            expected_after="2:20",
        ),
    }
)
_CASES.update(
    {
        "round8-module-objects-second": _Case(
            before=_CASES["round8-module-objects-first"]["before"],
            after='import types\n\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\nA.SCALE = 1\nB = types.ModuleType("cfg")\nB.SCALE = 2\n\nB.SCALE = 7\n\n\n@stage\ndef result() -> str:\n    return str(A.SCALE) + ":" + str(B.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:7",
        ),
        "round8-function-copy-globals-second": _Case(
            before=_CASES["round8-function-copy-globals-first"]["before"],
            after='import types\n\nfrom pivot import Pipeline, stage\n\nTOKEN = 1\n\n\ndef _reader():\n    return TOKEN\n\n\n_OTHER_GLOBALS = {"__name__": __name__, "__builtins__": __builtins__, "TOKEN": 2}\n_other = types.FunctionType(_reader.__code__, _OTHER_GLOBALS, "_reader")\n\n_OTHER_GLOBALS["TOKEN"] = 7\n\n\n@stage\ndef result() -> str:\n    return str(_reader()) + ":" + str(_other())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:7",
            no_row_test=True,
        ),
        "round8-exec-modules-second": _Case(
            before=_CASES["round8-exec-modules-first"]["before"],
            after='import sys\nimport types\n\nfrom pivot import Pipeline, stage\n\na = types.ModuleType("shared_g")\nb = types.ModuleType("shared_g")\nexec("TOKEN = 1\\ndef f():\\n    return TOKEN\\n", vars(a))\nexec("TOKEN = 2\\ndef f():\\n    return TOKEN\\n", vars(b))\nsys.modules["shared_g"] = b\n\nb.TOKEN = 7\n\n\n@stage\ndef result() -> str:\n    return str(a.f()) + ":" + str(b.f())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            no_row_test=True,
        ),
        "cross-kind-class-second": _Case(
            before=_CASES["cross-kind-instance-first"]["before"],
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    SCALE = 1\n\n    def scaled(self, x):\n        return x * self.SCALE\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 2\n\n\nConfig.SCALE = 9\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST().scaled(1)) + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:2",
            expected_after="1:9",
        ),
    }
)

_INHERITED_PIPELINE = 'from typing import Annotated, TypedDict\n\nfrom pivot import Pipeline, stage\nfrom wlib import W1, W2, Writes\n\n\nclass Written(TypedDict):\n    out: Annotated[str, Writes(W1(), W2())]\n\n\n@stage\ndef result() -> Written:\n    return {"out": "v"}\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_INHERITED_BEFORE = 'import dataclasses\nimport pathlib\n\nfrom pivot import loaders\n\n\n@dataclasses.dataclass(frozen=True)\nclass Base(loaders.Writer[str]):\n    SUFFIX = "a"\n\n    def save(self, data: str, path: pathlib.Path) -> None:\n        path.write_text(data + self.SUFFIX)\n\n\n_FIRST_BASE = Base\n\n\n@dataclasses.dataclass(frozen=True)\nclass Base(loaders.Writer[str]):\n    SUFFIX = "b"\n\n    def save(self, data: str, path: pathlib.Path) -> None:\n        path.write_text(data + self.SUFFIX)\n\n\n@dataclasses.dataclass(frozen=True)\nclass W1(_FIRST_BASE):\n    pass\n\n\n@dataclasses.dataclass(frozen=True)\nclass W2(Base):\n    pass\n\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(loaders.Writer[str]):\n    first: loaders.Writer[str]\n    second: loaders.Writer[str]\n\n    def save(self, data: str, path: pathlib.Path) -> None:\n        part = path.with_name(path.name + ".part")\n        self.first.save(data, part)\n        left = part.read_text()\n        self.second.save(data, part)\n        path.write_text(left + ":" + part.read_text())\n        part.unlink()\n'
_SCOPE_PIPELINE = 'import collections\nimport os\nfrom typing import Annotated, TypedDict\n\nimport helpers\nfrom pivot import Pipeline, stage\nfrom wlib import Writes\n\nPoint = collections.namedtuple("Point", "x y")\n\n\ndef _extra():\n    return 1\n\n\n_extra.__kwdefaults__ = {"extra": 2}\n\n\nclass Written(TypedDict):\n    out: Annotated[str, Writes()]\n\n\n@stage\ndef result() -> Written:\n    from helpers import Y\n    return {"out": os.path.join(str(helpers.X), str(Y), str(Point(1, 2).x), str(_extra()))}\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_SCOPE_WRITER = 'import dataclasses\nimport pathlib\nfrom pivot import loaders\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(loaders.Writer[str]):\n    sep: str = ":"\n    SUFFIX = "s"\n\n    def save(self, data: str, path: pathlib.Path) -> None:\n        path.write_text(data + self.sep + self.SUFFIX)\n'
_CASES.update(
    {
        "round8-inherited-loader-member-first": _Case(
            before=_INHERITED_PIPELINE,
            after=_INHERITED_PIPELINE,
            initial_output="va:vb",
            expected_after="vc:vb",
            output_path="data/probe/result/out.dat",
            project_files={
                "wlib.py": _Sides(
                    before=_INHERITED_BEFORE,
                    after=_INHERITED_BEFORE + '\n_FIRST_BASE.SUFFIX = "c"\n',
                )
            },
        ),
        "round8-inherited-loader-member-second": _Case(
            before=_INHERITED_PIPELINE,
            after=_INHERITED_PIPELINE,
            initial_output="va:vb",
            expected_after="va:vc",
            output_path="data/probe/result/out.dat",
            project_files={
                "wlib.py": _Sides(
                    before=_INHERITED_BEFORE, after=_INHERITED_BEFORE + '\nBase.SUFFIX = "c"\n'
                )
            },
        ),
        "scope-kinds": _Case(
            before=_SCOPE_PIPELINE,
            after=_SCOPE_PIPELINE,
            no_row_test=True,
            output_path="data/probe/result/out.dat",
            project_files={
                "helpers.py": _Sides(before="X = 2\nY = 3\n", after="X = 2\nY = 3\n"),
                "wlib.py": _Sides(before=_SCOPE_WRITER, after=_SCOPE_WRITER),
            },
        ),
    }
)

_CASES.update(
    {
        "missing-attribute-to-equal": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        return 0\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        return 0\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n_FIRST.SCALE = 1\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing:1",
            expected_after="1:1",
        ),
        "one-class-missing-attribute-to-equal": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        return 0\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(Config.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        return 0\n\n\nConfig.SCALE = 1\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(Config.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing",
            expected_after="1",
            assert_no_values=True,
        ),
        "missing-instance-attribute-to-equal": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        try:\n            return str(self.SCALE)\n        except AttributeError:\n            return "missing"\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n@stage\ndef result() -> str:\n    return _FIRST().get() + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        try:\n            return str(self.SCALE)\n        except AttributeError:\n            return "missing"\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n_FIRST.SCALE = 1\n\n\n@stage\ndef result() -> str:\n    return _FIRST().get() + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing:1",
            expected_after="1:1",
        ),
        "one-class-missing-instance-attribute-to-equal": _Case(
            before='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        try:\n            return str(self.SCALE)\n        except AttributeError:\n            return "missing"\n\n\n@stage\ndef result() -> str:\n    return Config().get()\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        try:\n            return str(self.SCALE)\n        except AttributeError:\n            return "missing"\n\n\nConfig.SCALE = 1\n\n\n@stage\ndef result() -> str:\n    return Config().get()\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing",
            expected_after="1",
            assert_no_values=True,
        ),
        "empty-string": _Case(
            before='from pivot import Pipeline, stage\n\n\ndef _helper(x=""):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x="a"):\n    return x\n\n\n@stage\ndef result() -> str:\n    return _FIRST() + ":" + _helper()\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\ndef _helper(x=""):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x="a"):\n    return x\n\n\n_helper.__defaults__ = ("",)\n\n\n@stage\ndef result() -> str:\n    return _FIRST() + ":" + _helper()\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output=":a",
            expected_after=":",
        ),
        "module-missing-to-equal": _Case(
            before='import types\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\nB = types.ModuleType("cfg")\nB.SCALE = 1\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first + ":" + str(B.SCALE)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import types\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\nB = types.ModuleType("cfg")\nB.SCALE = 1\n\nA.SCALE = 1\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first + ":" + str(B.SCALE)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing:1",
            expected_after="1:1",
        ),
        "one-module-missing-to-equal": _Case(
            before='import types\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='import types\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\n\nA.SCALE = 1\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="missing",
            expected_after="1",
            assert_no_values=True,
        ),
        "missing-global-scope": _Case(
            before='from pivot import Pipeline, stage\n\n\n@stage\ndef result() -> str:\n    try:\n        return str(MISSING)\n    except NameError:\n        return "missing"\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            after='from pivot import Pipeline, stage\n\n\n@stage\ndef result() -> str:\n    try:\n        return str(MISSING)\n    except NameError:\n        return "missing"\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            no_row_test=True,
            initial_output="missing",
        ),
    }
)
_CASES.update(
    {
        "equal-attribute-to-missing": _Case(
            before=_helper_after(_CASES["missing-attribute-to-equal"]),
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        return 0\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n_FIRST.SCALE = 1\ndel _FIRST.SCALE\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(_FIRST.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:1",
            expected_after="missing:1",
        ),
        "one-class-equal-attribute-to-missing": _Case(
            before=_helper_after(_CASES["one-class-missing-attribute-to-equal"]),
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        return 0\n\n\nConfig.SCALE = 1\ndel Config.SCALE\n\n\n@stage\ndef result() -> str:\n    try:\n        first = str(Config.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1",
            expected_after="missing",
            assert_no_values=True,
        ),
        "equal-instance-attribute-to-missing": _Case(
            before=_helper_after(_CASES["missing-instance-attribute-to-equal"]),
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        try:\n            return str(self.SCALE)\n        except AttributeError:\n            return "missing"\n\n\n_FIRST = Config\n\n\nclass Config:\n    SCALE = 1\n\n\n_FIRST.SCALE = 1\ndel _FIRST.SCALE\n\n\n@stage\ndef result() -> str:\n    return _FIRST().get() + ":" + str(Config.SCALE)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:1",
            expected_after="missing:1",
        ),
        "one-class-equal-instance-attribute-to-missing": _Case(
            before=_helper_after(_CASES["one-class-missing-instance-attribute-to-equal"]),
            after='from pivot import Pipeline, stage\n\n\nclass Config:\n    def get(self):\n        try:\n            return str(self.SCALE)\n        except AttributeError:\n            return "missing"\n\n\nConfig.SCALE = 1\ndel Config.SCALE\n\n\n@stage\ndef result() -> str:\n    return Config().get()\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1",
            expected_after="missing",
            assert_no_values=True,
        ),
        "module-equal-to-missing": _Case(
            before=_helper_after(_CASES["module-missing-to-equal"]),
            after='import types\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\nB = types.ModuleType("cfg")\nB.SCALE = 1\n\nA.SCALE = 1\ndel A.SCALE\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first + ":" + str(B.SCALE)\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1:1",
            expected_after="missing:1",
        ),
        "one-module-equal-to-missing": _Case(
            before=_helper_after(_CASES["one-module-missing-to-equal"]),
            after='import types\nfrom pivot import Pipeline, stage\n\nA = types.ModuleType("cfg")\n\nA.SCALE = 1\ndel A.SCALE\n\n@stage\ndef result() -> str:\n    try:\n        first = str(A.SCALE)\n    except AttributeError:\n        first = "missing"\n    return first\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
            initial_output="1",
            expected_after="missing",
            assert_no_values=True,
        ),
    }
)
_MISSING_LOADER_PIPELINE = 'from typing import Annotated, TypedDict\nfrom pivot import Pipeline, stage\nfrom wlib import W1, W2, Writes\n\nclass Written(TypedDict):\n    out: Annotated[str, Writes(W1(), W2())]\n\n@stage\ndef result() -> Written:\n    return {"out": "v"}\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_MISSING_LOADER_BEFORE = 'import dataclasses\nimport pathlib\nfrom pivot import loaders\n\n@dataclasses.dataclass(frozen=True)\nclass Base(loaders.Writer[str]):\n    def save(self, data: str, path: pathlib.Path) -> None:\n        try:\n            suffix = self.SUFFIX\n        except AttributeError:\n            suffix = "missing"\n        path.write_text(data + suffix)\n\n_FIRST_BASE = Base\n\n@dataclasses.dataclass(frozen=True)\nclass Base(loaders.Writer[str]):\n    SUFFIX = "a"\n\n    def save(self, data: str, path: pathlib.Path) -> None:\n        try:\n            suffix = self.SUFFIX\n        except AttributeError:\n            suffix = "missing"\n        path.write_text(data + suffix)\n\n@dataclasses.dataclass(frozen=True)\nclass W1(_FIRST_BASE):\n    pass\n\n@dataclasses.dataclass(frozen=True)\nclass W2(Base):\n    pass\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(loaders.Writer[str]):\n    first: loaders.Writer[str]\n    second: loaders.Writer[str]\n\n    def save(self, data: str, path: pathlib.Path) -> None:\n        part = path.with_name(path.name + ".part")\n        self.first.save(data, part)\n        left = part.read_text()\n        self.second.save(data, part)\n        path.write_text(left + ":" + part.read_text())\n        part.unlink()\n'
_ONE_LOADER_PIPELINE = 'from typing import Annotated, TypedDict\nfrom pivot import Pipeline, stage\nfrom wlib import Writes\n\nclass Written(TypedDict):\n    out: Annotated[str, Writes()]\n\n@stage\ndef result() -> Written:\n    return {"out": "v"}\n\nwith Pipeline("probe") as pipeline:\n    result()\n'
_ONE_LOADER_BEFORE = 'import dataclasses\nimport pathlib\nfrom pivot import loaders\n\n@dataclasses.dataclass(frozen=True)\nclass Base(loaders.Writer[str]):\n    def save(self, data: str, path: pathlib.Path) -> None:\n        try:\n            suffix = self.SUFFIX\n        except AttributeError:\n            suffix = "missing"\n        path.write_text(data + suffix)\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(Base):\n    pass\n'
_CASES.update(
    {
        "loader-base-missing-to-equal": _Case(
            before=_MISSING_LOADER_PIPELINE,
            after=_MISSING_LOADER_PIPELINE,
            initial_output="vmissing:va",
            expected_after="va:va",
            output_path="data/probe/result/out.dat",
            project_files={
                "wlib.py": _Sides(
                    before=_MISSING_LOADER_BEFORE,
                    after=_MISSING_LOADER_BEFORE + '\n_FIRST_BASE.SUFFIX = "a"\n',
                )
            },
        ),
        "loader-base-equal-to-missing": _Case(
            before=_MISSING_LOADER_PIPELINE,
            after=_MISSING_LOADER_PIPELINE,
            initial_output="va:va",
            expected_after="vmissing:va",
            output_path="data/probe/result/out.dat",
            project_files={
                "wlib.py": _Sides(
                    before=_MISSING_LOADER_BEFORE + '\n_FIRST_BASE.SUFFIX = "a"\n',
                    after=_MISSING_LOADER_BEFORE
                    + '\n_FIRST_BASE.SUFFIX = "a"\ndel _FIRST_BASE.SUFFIX\n',
                )
            },
        ),
        "one-loader-base-missing-to-equal": _Case(
            before=_ONE_LOADER_PIPELINE,
            after=_ONE_LOADER_PIPELINE,
            initial_output="vmissing",
            expected_after="va",
            assert_no_values=True,
            output_path="data/probe/result/out.dat",
            project_files={
                "wlib.py": _Sides(
                    before=_ONE_LOADER_BEFORE, after=_ONE_LOADER_BEFORE + '\nBase.SUFFIX = "a"\n'
                )
            },
        ),
        "one-loader-base-equal-to-missing": _Case(
            before=_ONE_LOADER_PIPELINE,
            after=_ONE_LOADER_PIPELINE,
            initial_output="va",
            expected_after="vmissing",
            assert_no_values=True,
            output_path="data/probe/result/out.dat",
            project_files={
                "wlib.py": _Sides(
                    before=_ONE_LOADER_BEFORE + '\nBase.SUFFIX = "a"\n',
                    after=_ONE_LOADER_BEFORE + '\nBase.SUFFIX = "a"\ndel Base.SUFFIX\n',
                )
            },
        ),
    }
)

_KINDS: dict[str, str] = {
    "parameter": "_process_default_values",
    "dataclass-field": "_process_dataclass_defaults",
    "cache-parameters": "_expand_function",
    "wrapper-target": "_expand_function",
    "global": "_process_closure_values",
    "cell": "_process_closure_values",
    "class-member": "_process_user_methods",
    "instance-attribute": "_process_instance_class_attributes",
    "class-read": "_process_class_reads",
    "model-config": "_process_model_config",
    "schema": "_process_model_schema",
    "module-attribute": "_process_module_dependency",
    "body-import": "_process_body_imports",
    "loader-member": "_expand_loader_class",
    "loader-config": "_expand_loader",
    "sourceless-namespace": "_process_sourceless_namespace",
}
_KIND_CASES: dict[str, tuple[str, ...]] = {
    "parameter": (
        "row1-add-default",
        "row2-edit-default",
        "row5-duplicate-value",
        "row5-swap-values",
        "factory-same-line-swap",
        "different-to-equal",
        "equal-to-different",
        "absent-to-equal-present",
        "row15-present-to-absent",
        "row17-default-changed-literal",
        "row17-default-immutable-text",
        "round5-default-removed",
        "round5-default-restored",
        "round5-kwdefault-removed",
        "round5-kwdefault-restored",
        "empty-string",
        "row5-set-values",
        "extra-keyword-default",
    ),
    "dataclass-field": (
        "row16-factory-dataclass",
        "round5-factory-missing-to-int",
        "round5-factory-int-to-missing",
        "round5-factory-missing-to-partial",
        "round5-factory-partial-to-missing",
        "receiver-module-second",
        "receiver-module-first",
    ),
    "cache-parameters": ("row17-lru-cache-parameters-second", "row17-lru-cache-parameters-first"),
    "wrapper-target": (
        "row17-wrapped-instance-selfref",
        "round6-wrapped-ext-first",
        "round6-wrapped-ext-second",
    ),
    "global": ("scope-kinds",),
    "cell": ("row17-class-attr-closure-cell-first",),
    "class-member": ("round6-partialmethod-member-first", "round6-partialmethod-member-second"),
    "instance-attribute": (
        "row17-self-scalar-const",
        "row17-self-enum-const",
        "cross-kind-instance-first",
        "cross-kind-first-absent-to-equal",
        "cross-kind-second-absent-to-equal",
        "missing-instance-attribute-to-equal",
        "equal-instance-attribute-to-missing",
        "cross-kind-class-second",
        "one-class-missing-instance-attribute-to-equal",
        "one-class-equal-instance-attribute-to-missing",
    ),
    "class-read": (
        "const-within-node",
        "partial-args-within-node",
        "partial-keywords-within-node",
        "row17-class-read-enum-const",
        "row17-class-attr-ext",
        "absence-class-attr-logger",
        "absence-class-attr-user-function",
        "absence-class-attr-library-module",
        "round6-partial-func-second",
        "cross-kind-instance-first",
        "missing-attribute-to-equal",
        "equal-attribute-to-missing",
        "absence-class-attr-staticmethod",
        "round6-partial-func-first",
        "cross-kind-class-second",
        "one-class-missing-attribute-to-equal",
        "one-class-equal-attribute-to-missing",
    ),
    "model-config": ("row17-model-config",),
    "schema": ("schema",),
    "module-attribute": (
        "round8-module-objects-first",
        "module-missing-to-equal",
        "module-equal-to-missing",
        "round8-module-objects-second",
        "one-module-missing-to-equal",
        "one-module-equal-to-missing",
        "scope-kinds",
    ),
    "body-import": ("scope-kinds",),
    "loader-member": (
        "round8-inherited-loader-member-second",
        "loader-base-missing-to-equal",
        "loader-base-equal-to-missing",
        "round8-inherited-loader-member-first",
        "one-loader-base-missing-to-equal",
        "one-loader-base-equal-to-missing",
        "scope-kinds",
    ),
    "loader-config": ("scope-kinds",),
    "sourceless-namespace": ("scope-kinds",),
}
_SCOPE_HELPERS = {
    "_process_captured_value",
    "_process_partial_dependency",
    "_admit",
    "_process_user_submodules",
}
_VALUE_PREFIXES = ("default:", "const:", "ext:", "partial:", "schema:")
_MISSING_BRANCHES: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    "parameter": (("round5-default-removed", "after", "pipeline._FIRST", "pipeline._helper.x"),),
    "dataclass-field": (
        ("round5-factory-missing-to-int", "before", "pipeline.A", "pipeline.make.<locals>.C.f"),
    ),
    "global": (("missing-global-scope", "before", "vars(pipeline)", "pipeline.MISSING"),),
    "class-read": (
        ("missing-attribute-to-equal", "before", "pipeline._FIRST", "pipeline.Config.SCALE"),
    ),
    "instance-attribute": (
        (
            "missing-instance-attribute-to-equal",
            "before",
            "pipeline._FIRST",
            "pipeline.Config.SCALE",
        ),
    ),
    "module-attribute": (("module-missing-to-equal", "before", "vars(pipeline.A)", "cfg.SCALE"),),
    "loader-member": (
        ("loader-base-missing-to-equal", "before", "wlib._FIRST_BASE", "wlib.Base.SUFFIX"),
        ("loader-base-missing-to-equal", "before", "wlib.W1", "<W1 node key>.SUFFIX"),
    ),
}
_NO_MISSING_BRANCH: dict[str, str] = {
    "cache-parameters": "no branch: _expand_function uses _admit for unreadable settings",
    "wrapper-target": "no branch: _callable_ref changes when a Python wrapper loses its target",
    "cell": "no branch: _closure_vars refuses an empty cell",
    "class-member": "no branch: _process_user_methods lists held members",
    "model-config": "no branch: _process_instance_class_attributes routes present model_config",
    "schema": "no branch: _process_model_schema reads no name",
    "body-import": "no branch: _process_body_imports refuses or marks missing imports by name",
    "loader-config": "no branch: _expand_loader reads no name",
    "sourceless-namespace": "no branch: _process_sourceless_namespace iterates held entries",
}
_ROW_EXCLUSIONS = {"row6-warm-state", "loader-fingerprinted", "loader-no-fingerprint"}
_METADATA_EXCLUSIONS = {
    "round6-factory-receiver-first",
    "round6-factory-receiver-second",
    "round8-function-copy-globals-first",
    "round8-function-copy-globals-second",
    "round8-exec-modules-first",
    "round8-exec-modules-second",
    "extra-keyword-default",
    "scope-kinds",
    "missing-global-scope",
}
_ROW_CASES = [
    name
    for name, case in _CASES.items()
    if name not in _ROW_EXCLUSIONS and "transport_failure" not in case and "no_row_test" not in case
]
_CORPUS_SCRIPT = pathlib.Path(shared_key_corpus.__file__)


def _helper_env(tmp_path: pathlib.Path, case: _Case) -> dict[str, str | None]:
    return {"PYTHONPATH": str(tmp_path / "support")} if "support" in case else {}


def _helper_write_side(tmp_path: pathlib.Path, case: _Case, side: str) -> None:
    root = tmp_path / "project"
    source = case["before"] if side == "before" else _helper_after(case)
    (root / "pipeline.py").write_text(source)
    groups = (
        (tmp_path / "support", case["support"] if "support" in case else {}),
        (root, case["project_files"] if "project_files" in case else {}),
    )
    for base, files in groups:
        for name, sides in files.items():
            path = base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(sides["before"] if side == "before" else sides["after"])
    # Every separate CLI interpreter must compile the edited source, even on coarse-mtime disks.
    for base in (root, tmp_path / "support"):
        for bytecode in base.rglob("*.pyc"):
            bytecode.unlink()


def _helper_project(tmp_path: pathlib.Path, case: _Case, side: str = "before") -> pathlib.Path:
    root = tmp_path / "project"
    root.mkdir()
    conftest.init_git_repo(root)
    helpers.ok(
        helpers.run_pivot(root, tmp_path / "home", "init", extra_env=_helper_env(tmp_path, case))
    )
    _helper_write_side(tmp_path, case, side)
    return root


def _helper_manifest(root: pathlib.Path) -> dict[str, str]:
    path = root / ".pivot/stages/probe/result.lock"
    row = cast("dict[str, Any]", yaml.safe_load(path.read_text()))
    return cast("dict[str, str]", row["code_manifest"])


def _helper_value_keys(manifest: dict[str, str]) -> set[str]:
    return {key for key in manifest if key.startswith("values:") or ":values:" in key}


def _helper_retains_inner_keys(manifest: dict[str, str]) -> None:
    for key in _helper_value_keys(manifest):
        prefix, _, inner = key.partition("values:")
        assert prefix + inner in manifest, f"{key} must supplement, not replace, its ordinary key"


def _helper_output(root: pathlib.Path, case: _Case) -> str:
    path = case["output_path"] if "output_path" in case else "data/probe/result.txt"
    return (root / path).read_text()


def _helper_repro(tmp_path: pathlib.Path, case: _Case, *args: str) -> str:
    proc = helpers.run_pivot(
        tmp_path / "project",
        tmp_path / "home",
        "repro",
        "--json",
        *args,
        extra_env=_helper_env(tmp_path, case),
    )
    helpers.ok(proc)
    return proc.stdout


def _helper_script(tmp_path: pathlib.Path, case: _Case, script: str, *args: str) -> str:
    proc = helpers.run_cli(
        tmp_path / "project",
        tmp_path / "home",
        sys.executable,
        "-c",
        script,
        *args,
        extra_env=_helper_env(tmp_path, case),
    )
    helpers.ok(proc)
    return proc.stdout


@pytest.mark.parametrize("case_id", _ROW_CASES, ids=_ROW_CASES)
def test_a_value_change_under_a_shared_key_reruns_the_stage(
    tmp_path: pathlib.Path, case_id: str
) -> None:
    case = _CASES[case_id]
    assert "initial_output" in case and "expected_after" in case
    root = _helper_project(tmp_path, case)
    initial = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(initial) == {"probe/result": "ran"}, initial
    assert _helper_output(root, case) == case["initial_output"]
    before = _helper_manifest(root)
    _helper_retains_inner_keys(before)
    _helper_write_side(tmp_path, case, "after")
    changed = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(changed) == {"probe/result": "ran"}, changed
    assert _helper_output(root, case) == case["expected_after"]
    after = _helper_manifest(root)
    assert after != before, "The edit must change the lock, not merely force execution"
    _helper_retains_inner_keys(after)
    if "assert_no_values" in case:
        assert not _helper_value_keys(before)
        assert not _helper_value_keys(after)
    lock = root / ".pivot/stages/probe/result.lock"
    written = lock.read_bytes()
    # A needless per-object fallback would rerun the stage in this fresh process and redraw its
    # manifest, so an unchanged run must stay cached with the lock untouched and no warning.
    unchanged = helpers.run_pivot(
        root, tmp_path / "home", "repro", "--json", extra_env=_helper_env(tmp_path, case)
    )
    helpers.ok(unchanged)
    assert helpers.stage_statuses(unchanged.stdout) == {"probe/result": "cached"}, unchanged.stdout
    assert shared_key_routes.FALLBACK not in unchanged.stderr, unchanged.stderr
    assert lock.read_bytes() == written


def test_a_swap_of_changed_literal_defaults_changes_the_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    value_blind_relations: relation_checks.RelationRecorder,
) -> None:
    """A run-time swap of two holders' changed-literal defaults, each recorded by the hash of its
    form, changes the manifest. It runs in this process, unlike the
    `row17-default-changed-literal` row's `pivot repro`, so each write's value is checked in the
    test to be the one its producer computes from the default (`unproduced_writes`)."""
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_CASES["row17-default-changed-literal"]["before"].encode())
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage("probe/result")
    before = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    module._FIRST.__defaults__, module._helper.__defaults__ = (
        module._helper.__defaults__,
        module._FIRST.__defaults__,
    )
    after = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    key = "values:default:pipeline._helper.x"
    assert _helper_value_keys(before) == _helper_value_keys(after) == {key}
    assert after[key] != before[key], "Swapped defaults must change which holder holds which"
    blind = [graph for graph in value_blind_relations.graphs if graph.blind]
    assert len(blind) == 2, "Each fingerprint builds one value-blind graph"
    assert not value_blind_relations.misses, (
        f"Writes no producer computes: {value_blind_relations.misses[:3]}"
    )


def test_a_code_change_without_values_reruns_the_stage(tmp_path: pathlib.Path) -> None:
    # A later-sorting alias keeps the edited definition out of the ordinary code entry.
    case = _Case(
        before=_CASES["row3-second-body"]["before"]
        .replace("def _helper(x=2):", "def _helper(x=1):")
        .replace("_FIRST", "_saved"),
        after=_helper_after(_CASES["row3-second-body"])
        .replace("def _helper(x=2):", "def _helper(x=1):")
        .replace("_FIRST", "_saved"),
        initial_output="1:1",
        expected_after="1:21",
    )
    root = _helper_project(tmp_path, case)
    initial = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(initial) == {"probe/result": "ran"}, initial
    assert _helper_output(root, case) == case.get("initial_output")
    before = _helper_manifest(root)
    assert not _helper_value_keys(before)
    _helper_write_side(tmp_path, case, "after")
    changed = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(changed) == {"probe/result": "ran"}, changed
    assert _helper_output(root, case) == case.get("expected_after")
    after = _helper_manifest(root)
    assert after != before, "The edit must change the lock, not merely force execution"
    assert not _helper_value_keys(after)
    assert {key: value for key, value in before.items() if not key.startswith("owner:")} == {
        key: value for key, value in after.items() if not key.startswith("owner:")
    }


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param("loader-fingerprinted", id="fingerprinted"),
        pytest.param("loader-no-fingerprint", id="no-fingerprint"),
    ],
)
def test_a_shared_key_value_in_a_loader_reruns_the_stage(
    tmp_path: pathlib.Path, case_id: str
) -> None:
    case = _CASES[case_id]
    assert "initial_output" in case and "expected_after" in case
    root = _helper_project(tmp_path, case)
    initial = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(initial) == {"probe/result": "ran"}, initial
    assert _helper_output(root, case) == case["initial_output"]
    _helper_retains_inner_keys(_helper_manifest(root))
    _helper_write_side(tmp_path, case, "after")
    changed = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(changed) == {"probe/result": "ran"}, changed
    assert _helper_output(root, case) == case["expected_after"]
    manifest = _helper_manifest(root)
    assert "out:probe/result:out:values:default:wlib._helper.x" in manifest
    _helper_retains_inner_keys(manifest)


def _helper_is_value_key(key: str) -> bool:
    return key.startswith(_VALUE_PREFIXES) or (
        key.startswith("loader:") and key.endswith(":config")
    )


def _helper_key_template(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else "{}"
            for part in node.values
        )
    return ""


def _helper_direct_writes(node: ast.AST, owner: str = "<module>") -> list[tuple[str, int, str]]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        owner = node.name
    found = list[tuple[str, int, str]]()
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    for target in targets:
        for part in ast.walk(target):
            if isinstance(part, ast.Subscript):
                key = _helper_key_template(part.slice)
                if _helper_is_value_key(key) and owner != "_put_value":
                    found.append((owner, part.lineno, key))
    for child in ast.iter_child_nodes(node):
        found.extend(_helper_direct_writes(child, owner))
    return found


def test_every_value_producer_has_a_shared_key_case() -> None:
    put_value = getattr(fingerprint, "_put_value", None)
    binding_scope = getattr(fingerprint, "_binding_scope", None)
    assert callable(put_value), "Every value writer must use fingerprint._put_value"
    assert callable(binding_scope), "Every producer must open fingerprint._binding_scope"
    assert _KINDS.keys() == _KIND_CASES.keys()
    assert len(_CASES) == 88, (
        "Keep every approved fixture, including scope-only and excluded records"
    )
    assert {
        name
        for name, case in _CASES.items()
        if "transport_failure" in case or "no_row_test" in case
    } == _METADATA_EXCLUSIONS
    assert set(_ROW_CASES) == set(_CASES) - _ROW_EXCLUSIONS - _METADATA_EXCLUSIONS
    source = inspect.getsource(fingerprint)
    assert not _helper_direct_writes(ast.parse(source)), "Value entries must not bypass _put_value"
    functions = {
        name: value
        for name, value in vars(fingerprint).items()
        if isinstance(value, types.FunctionType) and value.__module__ == fingerprint.__name__
    }
    producers = set(_KINDS.values())
    for name, function in functions.items():
        codes = list(source_compilation.nested_codes(function.__code__))
        names = {used for code in codes for used in code.co_names}
        if names & (_SCOPE_HELPERS | {"_put_value"}):
            assert name in producers | _SCOPE_HELPERS, f"Uninventoried value caller: {name}"
        if name in producers:
            assert "_binding_scope" in names, f"{name} must open its producer's scope"
        if any(
            isinstance(constant, str) and constant.startswith(_VALUE_PREFIXES)
            for code in codes
            for constant in code.co_consts
        ):
            assert name in producers | _SCOPE_HELPERS | {
                "_put_value",
                "_value_token",
                "_default_token",
            }, f"Uninventoried value-prefix constant: {name}"
    with pytest.raises(RuntimeError, match="const:x"):
        put_value("const:x", "1", ("value", 1, "A value"))
    for kind, case_ids in _KIND_CASES.items():
        assert case_ids, kind
        assert set(case_ids) <= _CASES.keys(), kind
    assert _KIND_CASES["global"] == ("scope-kinds",)
    assert _MISSING_BRANCHES.keys().isdisjoint(_NO_MISSING_BRANCH)
    assert _MISSING_BRANCHES.keys() | _NO_MISSING_BRANCH.keys() == _KINDS.keys()
    for kind, records in _MISSING_BRANCHES.items():
        assert records, kind
        for case_id, side, owner, binding in records:
            assert case_id in _CASES, (kind, case_id)
            assert side in {"before", "after"}
            assert owner and binding
    assert all(_NO_MISSING_BRANCH.values())


_SCOPE_SCRIPT = r"""
import json
import pathlib
import sys
from unittest import mock
from pivot import api, discovery, fingerprint

root = pathlib.Path.cwd()
kinds = set(json.loads(sys.argv[1]))
missing = json.loads(sys.argv[2])
observed = set()
members = []
nodes = []
original = fingerprint._project


def parts(member):
    if hasattr(member, "kind"):
        return member.kind, member.binding_ref, member.owner, member.path, member.written
    return member


def owner_reference(owner):
    if isinstance(owner, dict):
        return owner.get("__name__", "<unknown>")
    if isinstance(owner, type) or hasattr(owner, "__qualname__"):
        return fingerprint._definition_ref(owner)
    return fingerprint._definition_ref(type(owner))


def value_key(key):
    return key.startswith(("default:", "const:", "ext:", "partial:", "schema:")) or (
        key.startswith("loader:") and key.endswith(":config")
    )


def inspect_projection(node, manifest, *, recording=False):
    todo = [node]
    seen = set()
    while todo:
        current = todo.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        nodes.append(current)
        assert hasattr(current, "members"), "The walk must retain its binding observations"
        current_members = [parts(member) for member in current.members]
        for kind, binding, owner, path, written in current_members:
            assert kind in kinds, (kind, binding)
            assert owner is not None, (kind, binding)
            assert binding != owner_reference(owner), (
                "Whole-owner bindings need a namespace suffix", kind, binding
            )
            assert isinstance(path, tuple), (kind, binding, path)
            assert isinstance(written, list), (kind, binding, written)
            observed.add(kind)
            members.append((kind, binding, owner, path, written))
        for key, value in current.entries.items():
            if value_key(key):
                assert any(
                    any(pair_key == key and pair_value == value for pair_key, pair_value in written)
                    for _, _, _, _, written in current_members
                ), (current.key, key, value)
        todo.extend(child for _, child in current.children)
    return original(node, manifest, recording=recording)


with api.project_scope(root):
    pipeline_object = discovery.discover_pipeline(
        project_root=root, all_pipelines=True, strict_all=True
    )
    assert pipeline_object is not None
    with mock.patch.object(fingerprint, "_project", autospec=True, side_effect=inspect_projection):
        for name in pipeline_object.list_stages():
            api.stage_fingerprint(name, pipeline_object.get_stage(name), use_manifest_cache=False)
    if missing:
        kind, expression, binding = missing
        namespace = {"pipeline": sys.modules["pipeline"]}
        if "wlib" in sys.modules:
            namespace["wlib"] = sys.modules["wlib"]
        owner = eval(expression, namespace)
        if binding == "<W1 node key>.SUFFIX":
            matches = [node for node in nodes if node.obj is namespace["wlib"].W1]
            assert matches, "W1's loader-class node must be projected"
            bindings = {node.key + ".SUFFIX" for node in matches}
        else:
            bindings = {binding}
        assert any(
            member_kind == kind and ref in bindings and held is owner and written == []
            for member_kind, ref, held, _, written in members
        ), (kind, binding, expression, [(k, b, w) for k, b, _, _, w in members])
print(json.dumps(sorted(observed)))
"""
_SCOPE_CASES = [
    pytest.param(case_id, side, id=f"{case_id}:{side}")
    for case_id, case in _CASES.items()
    for side in ("before", "after")
    if side in case
]


@pytest.mark.parametrize(("case_id", "side"), _SCOPE_CASES)
def test_every_value_write_is_in_a_scope(tmp_path: pathlib.Path, case_id: str, side: str) -> None:
    case = _CASES[case_id]
    _helper_project(tmp_path, case, side)
    printed = _helper_script(tmp_path, case, _SCOPE_SCRIPT, json.dumps(list(_KINDS)), "null")
    found = set(cast("list[str]", json.loads(printed)))
    if case_id == "scope-kinds":
        expected = {kind for kind, cases in _KIND_CASES.items() if cases == ("scope-kinds",)}
        assert expected <= found


@pytest.mark.parametrize(
    ("kind", "record"),
    [
        pytest.param(kind, record, id=f"{kind}-{index}")
        for kind, records in _MISSING_BRANCHES.items()
        for index, record in enumerate(records)
    ],
)
def test_missing_name_scope_records_absence(
    tmp_path: pathlib.Path, kind: str, record: tuple[str, str, str, str]
) -> None:
    case_id, side, owner, binding = record
    case = _CASES[case_id]
    _helper_project(tmp_path, case, side)
    _helper_script(
        tmp_path, case, _SCOPE_SCRIPT, json.dumps(list(_KINDS)), json.dumps([kind, owner, binding])
    )


def test_one_process_fingerprints_a_shared_key_stage_alike(tmp_path: pathlib.Path) -> None:
    case = _CASES["row1-add-default"]
    root = _helper_project(tmp_path, case)
    proc = helpers.run_cli(
        root,
        tmp_path / "home",
        sys.executable,
        str(_CORPUS_SCRIPT),
        "twice",
        str(root),
        extra_env=_helper_env(tmp_path, case),
    )
    helpers.ok(proc)
    found = cast("dict[str, list[dict[str, str]]]", json.loads(proc.stdout))
    assert set(found) == {"probe/result"}
    first, second, replayed = found["probe/result"]
    assert first == second == replayed
    for manifest in found["probe/result"]:
        assert "values:default:pipeline._helper.x" in manifest
        _helper_retains_inner_keys(manifest)


@pytest.mark.parametrize(
    "case_id",
    [
        pytest.param("row6-warm-state", id="row6-warm-state"),
        pytest.param("factory-same-line-swap", id="factory-same-line-swap"),
    ],
)
def test_a_second_process_on_a_warm_state_gives_the_cold_manifest(
    tmp_path: pathlib.Path, case_id: str
) -> None:
    case = _CASES[case_id]
    root = _helper_project(tmp_path, case)
    initial = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(initial) == {"probe/result": "ran"}, initial
    before = _helper_manifest(root)
    assert _helper_value_keys(before)
    with state.StateDB(root / ".pivot") as db:
        rows = db.iter_prefix(b"sm:")
        assert rows == [], "A values-bearing cold manifest must leave no manifest-cache row"
        assert db.iter_prefix(b"fp:"), "Only sm: is removed; the persistent AST rows stay warm"
    again = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(again) == {"probe/result": "cached"}, again
    assert _helper_manifest(root) == before


def test_status_explains_a_values_entry(tmp_path: pathlib.Path) -> None:
    case = _CASES["row1-add-default"]
    _helper_project(tmp_path, case)
    assert helpers.stage_statuses(_helper_repro(tmp_path, case)) == {"probe/result": "ran"}
    _helper_write_side(tmp_path, case, "after")
    proc = helpers.run_pivot(
        tmp_path / "project",
        tmp_path / "home",
        "status",
        "--explain",
        "--json",
        extra_env=_helper_env(tmp_path, case),
    )
    helpers.ok(proc)
    result = cast("dict[str, Any]", json.loads(proc.stdout))
    stages = result["stages"]
    assert len(stages) == 1
    explanation = stages[0]
    assert explanation["reason"] == "Code changed"
    assert "values:default:pipeline._helper.x" in {
        change["key"] for change in explanation["code_changes"]
    }


def test_no_commit_then_commit_keeps_the_values_entry(tmp_path: pathlib.Path) -> None:
    case = _CASES["row1-add-default"]
    assert "expected_after" in case
    root = _helper_project(tmp_path, case, "after")
    ran = _helper_repro(tmp_path, case, "--no-commit")
    assert helpers.stage_statuses(ran) == {"probe/result": "ran"}, ran
    assert _helper_output(root, case) == case["expected_after"]
    assert not (root / ".pivot/stages/probe/result.lock").exists()
    helpers.ok(
        helpers.run_pivot(
            root,
            tmp_path / "home",
            "commit",
            extra_env=_helper_env(tmp_path, case),
        )
    )
    manifest = _helper_manifest(root)
    assert "values:default:pipeline._helper.x" in manifest
    _helper_retains_inner_keys(manifest)
    assert helpers.stage_statuses(_helper_repro(tmp_path, case)) == {"probe/result": "cached"}


_MISSING_CACHE_SCRIPT = r"""
import json
import pathlib
import sys
from unittest import mock
from pivot import api, discovery, fingerprint
from pivot.storage import state

root = pathlib.Path.cwd()
kind = sys.argv[1]
with state.StateDB(root / ".pivot"):
    pass
with api.project_scope(root):
    pipeline = discovery.discover_pipeline(project_root=root, all_pipelines=True, strict_all=True)
    assert pipeline is not None
    info = pipeline.get_stage("probe/result")
    module = sys.modules["pipeline"]
    owner = {"class-read": lambda: module._FIRST, "instance-attribute": lambda: module._FIRST,
             "module-attribute": lambda: module.A, "global": lambda: module}[kind]()
    attribute = "MISSING" if kind == "global" else "SCALE"
    values_key = "values:const:cfg.SCALE" if kind == "module-attribute" else (
        "values:const:pipeline.Config.SCALE"
    )
    cache_key = fingerprint._make_manifest_cache_key("probe/result", info["func"])
    original = fingerprint._try_manifest_cache_hit
    hits = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        hits.append(result is not None)
        return result

    def compute(expected_hit):
        hits.clear()
        manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        assert fingerprint._get_state_db() is not None, "A missing database proves no cache property"
        assert hits and all(hit is expected_hit for hit in hits), (expected_hit, hits)
        return manifest

    manifests = []
    with mock.patch.object(fingerprint, "_try_manifest_cache_hit", autospec=True, side_effect=observe):
        if kind in ("class-read", "instance-attribute"):
            delattr(module.Config, "SCALE")
            for index in range(4):
                current = compute(False)
                assert (values_key in current) is (index in (1, 3)), current
                if index in (0, 2):
                    assert not any(k.startswith("values:") or ":values:" in k for k in current)
                fingerprint.flush_ast_hash_cache()
                fingerprint.flush_manifest_cache()
                if index in (0, 2):
                    assert compute(True) == current, "An unchanged no-values state must hit"
                else:
                    unchanged = compute(False)
                    fresh = api.stage_fingerprint(
                        "probe/result", info, use_manifest_cache=False
                    ).manifest
                    assert unchanged == current == fresh
                    fingerprint.flush_manifest_cache()
                    db = fingerprint._get_state_db()
                    assert db is not None, "A missing database proves no cache property"
                    raw = db.get_raw(cache_key)
                    assert raw is None or not any(
                        k.startswith("values:") for k in json.loads(raw)["m"]
                    )
                manifests.append(current)
                if index == 0:
                    setattr(module._FIRST, "SCALE", 1)
                elif index == 1:
                    setattr(module.Config, "SCALE", 1)
                elif index == 2:
                    delattr(module._FIRST, "SCALE")
            assert manifests[3] != manifests[2], "Deleting one owner's member must invalidate"
            assert manifests[1] != manifests[0], "Adding one owner's member must invalidate"
        else:
            for index in range(3):
                current = compute(False)
                fingerprint.flush_ast_hash_cache()
                fingerprint.flush_manifest_cache()
                if kind == "module-attribute" and index != 1:
                    unchanged = compute(False)
                    fresh = api.stage_fingerprint(
                        "probe/result", info, use_manifest_cache=False
                    ).manifest
                    assert unchanged == current == fresh
                    fingerprint.flush_manifest_cache()
                    db = fingerprint._get_state_db()
                    assert db is not None, "A missing database proves no cache property"
                    raw = db.get_raw(cache_key)
                    if index == 0:
                        assert raw is None
                    else:
                        assert raw is None or not any(
                            k.startswith("values:") for k in json.loads(raw)["m"]
                        )
                else:
                    assert compute(True) == current, "Each unchanged state must replay its stored row"
                manifests.append(current)
                if index == 0:
                    setattr(owner, attribute, 1)
                elif index == 1:
                    delattr(owner, attribute)
            assert manifests[0] != manifests[1], "Binding a missing name must change the full manifest"
            assert manifests[2] == manifests[0], "Deleting it must restore the original missing state"
            for index, current in enumerate(manifests):
                if kind == "global":
                    assert not any(k.startswith("values:") or ":values:" in k for k in current)
                    assert current.get("const:pipeline.MISSING") == ("1" if index == 1 else None)
                else:
                    assert (values_key in current) is (index != 1), current
print(json.dumps(manifests, sort_keys=True))
"""


@pytest.mark.parametrize(
    ("kind", "case_id"),
    [
        pytest.param("class-read", "missing-attribute-to-equal", id="class-read"),
        pytest.param(
            "instance-attribute", "missing-instance-attribute-to-equal", id="instance-attribute"
        ),
        pytest.param("module-attribute", "module-missing-to-equal", id="module-attribute"),
        pytest.param("global", "missing-global-scope", id="global"),
    ],
)
def test_missing_name_invalidates_manifest_cache(
    tmp_path: pathlib.Path, kind: str, case_id: str
) -> None:
    case = _CASES[case_id]
    _helper_project(tmp_path, case)
    _helper_script(tmp_path, case, _MISSING_CACHE_SCRIPT, kind)


_HELD_LOADER_CACHE_SCRIPT = r"""
import json
import pathlib
import sys
from unittest import mock
from pivot import api, discovery, fingerprint
from pivot.storage import state

root = pathlib.Path.cwd()
with state.StateDB(root / ".pivot"):
    pass
with api.project_scope(root):
    registered = discovery.discover_pipeline(project_root=root, all_pipelines=True, strict_all=True)
    assert registered is not None
    info = registered.get_stage("probe/result")
    pipeline = sys.modules["pipeline"]
    values_key = "values:const:pipeline.Base.X"
    original = fingerprint._try_manifest_cache_hit
    hits = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        hits.append(result is not None)
        return result

    def compute(expected_hit):
        hits.clear()
        manifest = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        assert hits and all(hit is expected_hit for hit in hits), (expected_hit, hits)
        return manifest

    manifests = []
    patched = mock.patch.object(
        fingerprint, "_try_manifest_cache_hit", autospec=True, side_effect=observe
    )
    with patched:
        for index, expected_output in enumerate(("1:missing", "1:1", "1:missing")):
            if index == 1:
                pipeline.Base.X = 1
            elif index == 2:
                del pipeline.Base.X
            current = compute(False)
            fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
            assert current == fresh, "A cold or invalidated row must match a fresh walk"
            assert info["func"]() == expected_output
            assert current["const:pipeline.Base.X"] == "1"
            assert (values_key in current) is (index != 1), current
            manifests.append(current)

            fingerprint.flush_ast_hash_cache()
            fingerprint.flush_manifest_cache()
            db = fingerprint._get_state_db()
            assert db is not None, "A missing database proves no cache property"
            cache_key = fingerprint._make_manifest_cache_key("probe/result", info["func"])
            assert cache_key.startswith(b"sm:")
            if index == 1:
                assert db.get_raw(cache_key) is not None, "Every state must have a stored manifest row"
                replay = compute(True)
                assert replay == current, "Each unchanged state must replay its stored row"
                fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
                assert replay == fresh, "A rebuilt row's replay must match a fresh walk"
            else:
                raw = db.get_raw(cache_key)
                if index == 0:
                    assert raw is None
                else:
                    assert raw is None or not any(
                        k.startswith("values:") for k in json.loads(raw)["m"]
                    )
                replay = compute(False)
                fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
                assert replay == current == fresh
    assert manifests[0] != manifests[1], "Binding the missing owner's member changes the manifest"
    assert manifests[2] == manifests[0], "Deleting the member restores the missing state"
"""


def test_held_loader_same_named_mro_owners_invalidate_manifest_cache(
    tmp_path: pathlib.Path,
) -> None:
    case = _Case(
        before="""\
import functools
import pathlib
from pivot import Pipeline, loaders, stage


class Base(loaders.Reader[str]):
    X = 1

    def load(self, path):
        try:
            second = str(super().X)
        except AttributeError:
            second = "missing"
        return str(self.X) + ":" + second


_FIRST_BASE = Base


class Base(loaders.Reader[str]):
    pass


class Reads(_FIRST_BASE, Base):
    pass


def _read(reader):
    return reader.load(pathlib.Path("unused"))


_BOUND = functools.partial(_read, Reads())


@stage
def result() -> str:
    return _BOUND()


with Pipeline("probe") as pipeline:
    result()
"""
    )
    _helper_project(tmp_path, case)
    _helper_script(tmp_path, case, _HELD_LOADER_CACHE_SCRIPT)


_LIVE_LOADER_SCRIPT = r"""
import pathlib
import sys
from pivot import api, discovery

root = pathlib.Path.cwd()
with api.project_scope(root):
    pipeline = discovery.discover_pipeline(project_root=root, all_pipelines=True, strict_all=True)
    assert pipeline is not None
    info = pipeline.get_stage("probe/result")
    wlib = sys.modules["wlib"]
    key = "out:probe/result:out:values:const:wlib.Base.SUFFIX"
    manifests = []
    for index in range(3):
        first = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        second = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        assert first == second, "Repeated fingerprints in one live state must agree"
        manifests.append(first)
        if index == 0:
            wlib._FIRST_BASE.SUFFIX = "a"
        elif index == 1:
            del wlib._FIRST_BASE.SUFFIX
    assert manifests[0] != manifests[1], "The live loader's missing-name edit must change its manifest"
    assert manifests[2] == manifests[0]
    assert key in manifests[0] and key in manifests[2]
    assert key not in manifests[1]
"""


def test_live_loader_missing_name_changes_manifest(tmp_path: pathlib.Path) -> None:
    case = _CASES["loader-base-missing-to-equal"]
    _helper_project(tmp_path, case)
    _helper_script(tmp_path, case, _LIVE_LOADER_SCRIPT)


def test_kind_readers_ignore_values_entries() -> None:
    outputs = ("probe/result:out",)
    ordinary = {
        "module:json": "",
        "const:json.VALUE": "1",
        "byname:math": "",
        "submodule:json.decoder": "",
        "out:probe/result:out:module:pathlib": "",
        "out:probe/result:out:const:pathlib.VALUE": "2",
        "byname:os": "",
        f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}json": "",
        f"{skip.EDITED_SOURCE_KEY_PREFIX}pathlib": "",
    }
    augmented = {
        **ordinary,
        "values:const:json.VALUE": "stage-values",
        "out:probe/result:out:values:const:pathlib.VALUE": "loader-values",
    }
    unwrapped = set(fingerprint.manifest_entries(augmented, outputs))
    assert "values:const:json.VALUE" in unwrapped
    assert "values:const:pathlib.VALUE" in unwrapped
    assert fingerprint.covered_user_modules(ordinary, outputs) == {"json", "pathlib"}
    assert fingerprint.covered_user_modules(augmented, outputs) == {"json", "pathlib"}
    assert fingerprint.read_submodules(ordinary) == ("json.decoder",)
    assert fingerprint.read_submodules(augmented) == ("json.decoder",)
    assert fingerprint.by_name_modules(ordinary, outputs) == {"json", "pathlib", "math", "os"}
    assert fingerprint.by_name_modules(augmented, outputs) == fingerprint.by_name_modules(
        ordinary, outputs
    )
    known = {"json", "pathlib", "math", "os", "values", "unrelated"}
    assert loaded_source._manifest_modules(ordinary, outputs, known) == {"json", "pathlib"}
    assert loaded_source._manifest_modules(augmented, outputs, known) == {"json", "pathlib"}
    assert skip.rerun_mark_reason(augmented) == skip.rerun_mark_reason(ordinary)
    assert skip.unseen_code_mark_reason(augmented) == skip.unseen_code_mark_reason(ordinary)
    assert (
        skip.unreadable_source_modules(augmented)
        == skip.unreadable_source_modules(ordinary)
        == {"json"}
    )
    assert fingerprint._by_name_origins(augmented) == fingerprint._by_name_origins(ordinary)
    without_values, with_values = dict(ordinary), dict(augmented)
    fingerprint.add_distribution_keys(without_values)
    fingerprint.add_distribution_keys(with_values)
    value_keys = _helper_value_keys(with_values)
    assert {
        key: value for key, value in with_values.items() if key not in value_keys
    } == without_values
    assert value_keys == _helper_value_keys(augmented)
    loaded_source.check_worker_imports(ordinary, outputs)
    loaded_source.check_worker_imports(augmented, outputs)


_GATE_SOURCE = b"""import functools
from pivot import stage


def _helper(x=1):
    return x


_FIRST_FUNCTION = _helper


def _helper(x=2):
    return x


class Config:
    SCALE = 1


_FIRST_CLASS = Config


class Config:
    SCALE = 2


class C:
    @property
    def value(self):
        return 1

    @value.setter
    def value(self, value):
        return None

    @classmethod
    def cm(cls):
        return 1

    @staticmethod
    def sm():
        return 1

    def plain(self):
        return 1


class Fmt:
    @functools.singledispatchmethod
    def show(self, value):
        return "other"

    @show.register
    def _(self, value: int):
        return "int"

    @show.register
    def _(self, value: str):
        return "str"


def replace(func):
    def replacement():
        return func()
    return replacement


def replaced():
    return 1


_REPLACED = replaced
replaced = replace(replaced)


@stage
def staged() -> str:
    return "stage"


@functools.cache
def cached():
    return 1


LAMBDA = lambda: 1


class Trap:
    def __getattr__(self, name):
        raise AssertionError("resolution executed __getattr__")

    @property
    def __wrapped__(self):
        raise AssertionError("resolution executed a descriptor")


def disguised():
    return 1


_TRAPPED = disguised
disguised = Trap()


def make():
    def closure():
        return 1
    return closure


CLOSURE = make()


def original():
    return 1


@functools.wraps(original)
def wrapped():
    return original()
"""


def test_only_an_object_its_name_holds_uses_the_persistent_row(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "shared_key_gate", "project")
    route.write(_GATE_SOURCE)
    module = route.load(monkeypatch)
    descriptor = vars(module.Fmt)["show"]
    objects: dict[str, Any] = {
        "first-function": module._FIRST_FUNCTION,
        "second-function": module._helper,
        "first-class": module._FIRST_CLASS,
        "second-class": module.Config,
        "property-getter": vars(module.C)["value"].fget,
        "property-setter": vars(module.C)["value"].fset,
        "singledispatchmethod-earlier": descriptor.dispatcher.registry[int],
        "singledispatchmethod-later": descriptor.dispatcher.registry[str],
        "singledispatchmethod-base": descriptor.func,
        "replaced-without-wraps": module._REPLACED,
        "classmethod": vars(module.C)["cm"].__func__,
        "staticmethod": vars(module.C)["sm"].__func__,
        "plain-method": vars(module.C)["plain"],
        "stage-inner": module.staged.__wrapped__,
        "cache-inner": module.cached.__wrapped__,
        "module-lambda": module.LAMBDA,
        "raising-replacement": module._TRAPPED,
        "closure": module.CLOSURE,
        "wrapped": module.wrapped,
    }
    expected = {
        "first-function": True,
        "second-function": False,
        "first-class": True,
        "second-class": False,
        "property-getter": True,
        "property-setter": True,
        "singledispatchmethod-earlier": True,
        "singledispatchmethod-later": False,
        "singledispatchmethod-base": True,
        "replaced-without-wraps": True,
        "classmethod": False,
        "staticmethod": False,
        "plain-method": False,
        "stage-inner": False,
        "cache-inner": False,
        "module-lambda": False,
        "raising-replacement": True,
        "closure": True,
        "wrapped": True,
    }
    assert {
        name: fingerprint._should_skip_persistent_cache(obj) for name, obj in objects.items()
    } == expected


_NO_VALUES_CASES = {
    "equal-scalars": _Case(
        before=_CASES["round5-default-removed"]["before"],
        initial_output="1:1",
    ),
    "both-literal-absent": _Case(
        before='from pivot import Pipeline, stage\n\n\ndef _helper(x=(1,)):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x=(1,)):\n    return x\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="(1,):(1,)",
    ),
    "dataclass-field-read-as-class-attribute": _Case(
        before='import dataclasses\nfrom pivot import Pipeline, stage\n\n\n@dataclasses.dataclass\nclass Cfg:\n    f: int = 1\n\n    def get(self):\n        return self.f\n\n\n@stage\ndef result() -> str:\n    return str(Cfg.f) + ":" + str(Cfg().f) + ":" + str(Cfg().get())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="1:1:1",
    ),
    "wrapper-parameter-named-wrapped": _Case(
        before='from pivot import Pipeline, stage\n\n\nclass Source:\n    def __call__(self):\n        return 2\n\n\ndef wrapper(__wrapped__=1):\n    return __wrapped__\n\n\nwrapper.__wrapped__ = Source()\n\n\n@stage\ndef result() -> str:\n    return str(wrapper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="1",
    ),
    "partialmethod-read-through-self": _Case(
        before='import functools\nfrom pivot import Pipeline, stage\n\n\ndef multiply(self, x, k=1):\n    return x * k\n\n\nclass Scaler:\n    apply = functools.partialmethod(multiply, k=2)\n\n    def twice(self, x):\n        return self.apply(x) * 2\n\n\n@stage\ndef result() -> str:\n    return str(Scaler().twice(1))\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="4",
    ),
    # The module that holds `Config` writes nothing for it; that global must not hold the class's
    # `schema:` key as an absence beside the schema hash:
    # dispatch://BET-2642/comment/cf407f6b-25ec-4c52-8a49-43be3960ff35
    "pydantic-model-through-its-own-global": _Case(
        before='import pydantic\nfrom pivot import Pipeline, stage\n\n\nclass Config(pydantic.BaseModel):\n    factor: int = 2\n\n\n@stage\ndef result() -> str:\n    return str(Config().factor)\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="2",
    ),
    "configured-loader-through-its-own-global": _Case(
        before='import dataclasses\nfrom typing import Annotated\nfrom pivot import Pipeline, loaders, stage\n\n@dataclasses.dataclass(frozen=True)\nclass Writes(loaders.Text):\n    prefix: str = "x"\n\n    def save(self, value, path):\n        return super().save(Writes.__name__ + self.prefix + value, path)\n\n@stage\ndef result() -> Annotated[str, Writes()]:\n    return "v"\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
        initial_output="Writesxv",
    ),
}


@pytest.mark.parametrize("case_id", _NO_VALUES_CASES, ids=_NO_VALUES_CASES.keys())
def test_equal_or_absent_observations_add_no_values_entry(
    tmp_path: pathlib.Path, case_id: str
) -> None:
    case = _NO_VALUES_CASES[case_id]
    assert "initial_output" in case
    root = _helper_project(tmp_path, case)
    initial = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(initial) == {"probe/result": "ran"}, initial
    assert _helper_output(root, case) == case["initial_output"]
    before = _helper_manifest(root)
    assert not _helper_value_keys(before)
    again = _helper_repro(tmp_path, case)
    assert helpers.stage_statuses(again) == {"probe/result": "cached"}, again
    assert _helper_manifest(root) == before


def test_an_unreadable_default_under_a_shared_key_is_refused(tmp_path: pathlib.Path) -> None:
    case = _Case(
        before='import random\nfrom pivot import Pipeline, stage\n\n\ndef _helper(x=1):\n    return x\n\n\n_FIRST = _helper\n\n\ndef _helper(x=random.Random(0)):\n    return x.random()\n\n\n@stage\ndef result() -> str:\n    return str(_FIRST()) + ":" + str(_helper())\n\n\nwith Pipeline("probe") as pipeline:\n    result()\n',
    )
    root = _helper_project(tmp_path, case)
    proc = helpers.run_pivot(
        root,
        tmp_path / "home",
        "repro",
        "--json",
        extra_env=_helper_env(tmp_path, case),
    )
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "'x'" in proc.stderr, proc.stderr
    assert "non-scalar" in proc.stderr, proc.stderr
    assert not (root / ".pivot/stages/probe/result.lock").exists()


def test_a_manifest_cached_under_schema_47_is_not_replayed(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_CASES["row1-add-default"]["before"].replace("x=2", "x=1").encode())
    module = route.load(monkeypatch)
    pipeline = module.pipeline
    info = pipeline.get_stage("probe/result")
    for version in (47, 48, 49):
        with monkeypatch.context() as legacy_version:
            legacy_version.setattr(fingerprint, "_CACHE_SCHEMA_VERSION", version)
            legacy = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
            assert not _helper_value_keys(legacy)
            fingerprint.flush_ast_hash_cache()
            fingerprint.flush_manifest_cache()
            fingerprint._close_state_db()
            legacy_key = fingerprint._make_manifest_cache_key("probe/result", info["func"])
            with state.StateDB(same_stat_project / ".pivot") as db:
                stored = db.get_raw(legacy_key)
                assert stored is not None, (
                    f"The schema-{version} control must have a real cached row"
                )
                row = cast("dict[str, Any]", json.loads(stored))
                row["m"]["const:pipeline.STALE_SENTINEL"] = "stale"
                db.put_raw(legacy_key, json.dumps(row, separators=(",", ":")).encode())
            replay = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
            assert "const:pipeline.STALE_SENTINEL" in replay, (
                f"Schema {version} must replay the planted stale row"
            )
            assert replay == legacy | {"const:pipeline.STALE_SENTINEL": "stale"}
        current = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
        assert "const:pipeline.STALE_SENTINEL" not in current, (
            f"The schema-{version} stale row must not replay under schema 50"
        )
        assert current == legacy
