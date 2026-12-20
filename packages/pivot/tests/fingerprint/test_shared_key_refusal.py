from __future__ import annotations

import itertools
import logging
import re
import sys
import textwrap
import types
import typing

import pytest
from tests.fingerprint import source_races

from pivot import api, exceptions, fingerprint

if typing.TYPE_CHECKING:
    import pathlib

_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

_STAGE = "probe/result"


def _helper_source(returns: str, *parts: str) -> str:
    """A pipeline module: each of `parts`, then stage `probe/result` returning `returns`."""
    definitions = "\n\n".join(textwrap.dedent(part).strip() for part in parts)
    return (
        "from pivot import Pipeline, stage\n\n"
        + definitions
        + "\n\n\n@stage\ndef result() -> str:\n"
        + f"    return {returns}\n\n\n"
        + 'with Pipeline("probe") as pipeline:\n    result()\n'
    )


def _helper_fingerprint(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> dict[str, str]:
    """Import `source` as module `pipeline` of the project at `root` and fingerprint its stage."""
    route = source_races.Route(root, "pipeline", "project")
    route.write(source.encode())
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage(_STAGE)
    return api.stage_fingerprint(_STAGE, info, use_manifest_cache=False).manifest


def _helper_refusal(entry: str) -> str:
    """The pattern a shared-key refusal of `entry` matches."""
    return re.escape(f"differ in entry '{entry}'")


def _helper_defined_twice(first: str, second: str) -> str:
    """`_helper` defined with default `first`, kept as `_FIRST`, then defined with `second`."""
    return f"""
        def _helper(x={first}):
            return x

        _FIRST = _helper

        def _helper(x={second}):
            return x
    """


_BOTH = 'str(_FIRST()) + ":" + str(_helper())'
_DEFAULT_X = "default:pipeline._helper.x"

_FACTORY_CLOSURE = """
    def make(value):
        def op():
            return value

        return op
"""

_DISPATCH = """
    import functools

    class Fmt:
        @functools.singledispatchmethod
        def show(self, arg):
            return str(arg)

        @show.register
        def _(self, arg: int, {first}):
            return str(arg)

        @show.register
        def _(self, arg: str, {second}):
            return arg
"""

_ENUM = """
    import enum

    class Color(enum.Enum):
        RED = 1
        BLUE = 2
"""

# Each case reaches two or more distinct objects under one manifest key whose observations of
# the named entry differ; the stage is refused.
_REFUSED = {
    "row1-defined-twice": (_helper_source(_BOTH, _helper_defined_twice("1", "2")), _DEFAULT_X),
    "row1-defaults-assigned": (
        _helper_source(_BOTH, _helper_defined_twice("1", "2"), "_helper.__defaults__ = (9,)"),
        _DEFAULT_X,
    ),
    "row2-defaults-edited": (
        _helper_source(_BOTH, _helper_defined_twice("1", "2"), "_helper.__defaults__ = (7,)"),
        _DEFAULT_X,
    ),
    "row4-first-default-edited": (
        _helper_source(_BOTH, _helper_defined_twice("4", "2")),
        _DEFAULT_X,
    ),
    "row5-first-two-agree": (
        _helper_source(
            'str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(_helper())',
            """
            def _helper(x=1):
                return x

            _FIRST = _helper

            def _helper(x=1):
                return x

            _SECOND = _helper

            def _helper(x=1):
                return x
            """,
            "_helper.__defaults__ = (2,)",
        ),
        _DEFAULT_X,
    ),
    "row10-factory-class-methods": (
        _helper_source(
            'str(A().method()) + ":" + str(B().method()) + ":" + str(C().method())',
            """
            def _make(value):
                class C:
                    def method(self, x=value):
                        return x

                return C

            A = _make(1)
            B = _make(2)
            C = _make(3)
            """,
        ),
        "default:pipeline._make.<locals>.C.method.x",
    ),
    "row11-class-defined-twice": (
        _helper_source(
            'str(_FIRST.SCALE) + ":" + str(Config.SCALE)',
            """
            class Config:
                SCALE = 1

            _FIRST = Config

            class Config:
                SCALE = 2
            """,
        ),
        "const:pipeline.Config.SCALE",
    ),
    "row12-partial-arguments": (
        _helper_source(
            'str(_FIRST.OP()) + ":" + str(Config.OP())',
            """
            import functools

            def base(x=0):
                return x

            class Config:
                OP = functools.partial(base, 1)

            _FIRST = Config

            class Config:
                OP = functools.partial(base, 2)
            """,
        ),
        "partial:pipeline.Config.OP.args",
    ),
    "row12-partial-keywords": (
        _helper_source(
            'str(_FIRST.OP()) + ":" + str(Config.OP())',
            """
            import functools

            def base(x=0):
                return x

            class Config:
                OP = functools.partial(base, x=1)

            _FIRST = Config

            class Config:
                OP = functools.partial(base, x=2)
            """,
        ),
        "partial:pipeline.Config.OP.kwargs",
    ),
    "row13-model-defined-twice": (
        _helper_source(
            'str(_FIRST().value) + ":" + str(Config().value)',
            """
            import pydantic

            class Config(pydantic.BaseModel):
                value: int = 1

            _FIRST = Config

            class Config(pydantic.BaseModel):
                value: int = 2
            """,
        ),
        "schema:pipeline.Config",
    ),
    "row14-equal-defaults-made-to-differ": (
        _helper_source(_BOTH, _helper_defined_twice("1", "1"), "_helper.__defaults__ = (9,)"),
        _DEFAULT_X,
    ),
    "row15-literal-beside-scalar": (
        _helper_source(
            _BOTH,
            """
            def _helper(x=(1,)):
                return type(x).__name__

            _FIRST = _helper

            def _helper(x=1):
                return type(x).__name__
            """,
        ),
        _DEFAULT_X,
    ),
    "row16-factory-dataclass": (
        _helper_source(
            'str(A().x) + ":" + str(B().x)',
            """
            import dataclasses

            def _make(value):
                @dataclasses.dataclass
                class D:
                    x: int = value

                return D

            A = _make(1)
            B = _make(2)
            """,
        ),
        "default:pipeline._make.<locals>.D.x",
    ),
    "row17-wrapped-instance": (
        _helper_source(
            'str(_FIRST.F()) + ":" + str(Config.F())',
            """
            class Box:
                def __init__(self, value):
                    self.value = value

                def __call__(self):
                    return self.value

            def _wrap(box):
                def call():
                    return 0

                call.__wrapped__ = box
                return call

            class Config:
                F = _wrap(Box(1))

            _FIRST = Config

            class Config:
                F = _wrap(Box(2))
            """,
        ),
        "default:pipeline.Config.F.<wrapper>.__wrapped__",
    ),
    "row17-model-config": (
        _helper_source(
            '_FIRST().title() + ":" + Config().title()',
            """
            import pydantic

            class Config(pydantic.BaseModel):
                model_config = pydantic.ConfigDict(title="A")
                value: int = 1

                def title(self):
                    return str(self.model_config.get("title"))

            _FIRST = Config

            class Config(pydantic.BaseModel):
                model_config = pydantic.ConfigDict(title="B")
                value: int = 1

                def title(self):
                    return str(self.model_config.get("title"))
            """,
        ),
        "default:pipeline.Config.model_config",
    ),
    "row17-enum-member-of-a-class": (
        _helper_source(
            '_FIRST().mode() + ":" + Config().mode()',
            _ENUM,
            """
            class Config:
                MODE = Color.RED

                def mode(self):
                    return self.MODE.name

            _FIRST = Config

            class Config:
                MODE = Color.BLUE

                def mode(self):
                    return self.MODE.name
            """,
        ),
        "const:pipeline.Config.MODE",
    ),
    "row17-enum-member-read-on-a-class": (
        _helper_source(
            '_FIRST.MODE.name + ":" + Config.MODE.name',
            _ENUM,
            """
            class Config:
                MODE = Color.RED

            _FIRST = Config

            class Config:
                MODE = Color.BLUE
            """,
        ),
        "const:pipeline.Config.MODE",
    ),
    "row21-dispatch-registrations": (
        _helper_source(
            'Fmt().show(1) + ":" + Fmt().show("a")',
            _DISPATCH.format(first="scale=2", second="scale=3"),
        ),
        "default:pipeline.Fmt._.scale",
    ),
    "row25-closures-held-by-a-class-defined-twice": (
        _helper_source(
            'str(_FIRST.OP()) + ":" + str(Config.OP())',
            _FACTORY_CLOSURE,
            """
            class Config:
                OP = make(1)

            _FIRST = Config

            class Config:
                OP = make(2)
            """,
        ),
        "const:pipeline.Config.OP.value",
    ),
    "row26-wrapper-without-wraps": (
        _helper_source(
            "str(c())",
            """
            def deco(f):
                def wrapper(x=2):
                    return f(x)

                return wrapper

            @deco
            def c(x=1):
                return x
            """,
        ),
        "default:pipeline.c.x",
    ),
    "row27-closures-held-by-a-function-defined-twice": (
        _helper_source(
            _BOTH,
            _FACTORY_CLOSURE,
            """
            def _helper(fn=make(1)):
                return fn()

            _FIRST = _helper

            def _helper(fn=make(2)):
                return fn()
            """,
        ),
        "const:pipeline._helper.fn.value",
    ),
    "row28-classes-made-without-a-class-statement": (
        _helper_source(
            'str(A.SCALE) + ":" + str(B.SCALE)',
            """
            def _make(scale):
                return type("Cfg", (), {"SCALE": scale})

            A = _make(1)
            B = _make(2)
            """,
        ),
        "const:pipeline.Cfg.SCALE",
    ),
    "row29-lru-cache-defined-twice": (
        _helper_source(
            _BOTH,
            """
            import functools

            @functools.lru_cache(maxsize=1)
            def _helper():
                return 1

            _FIRST = _helper

            @functools.lru_cache(maxsize=2)
            def _helper():
                return 2
            """,
        ),
        "default:pipeline._helper.cache_parameters",
    ),
    "row31-literal-tuples": (
        _helper_source(_BOTH, _helper_defined_twice("(1,)", "(2,)")),
        _DEFAULT_X,
    ),
    "row31-literal-int-beside-bool": (
        _helper_source(_BOTH, _helper_defined_twice("(1,)", "(True,)")),
        _DEFAULT_X,
    ),
    "row17-library-callables": (
        _helper_source(
            _BOTH,
            """
            import math

            def _helper(fn=math.floor):
                return fn(1.5)

            _FIRST = _helper

            def _helper(fn=math.ceil):
                return fn(1.5)
            """,
        ),
        "ext:pipeline._helper.fn",
    ),
    "row17-changed-literal-defaults": (
        _helper_source(
            _BOTH,
            _helper_defined_twice("[1]", "[1]"),
            "_FIRST.__defaults__[0].append(2)\n_helper.__defaults__[0].append(3)",
        ),
        _DEFAULT_X,
    ),
    "row17-named-immutable-defaults": (
        _helper_source(
            _BOTH,
            """
            _A = (1,)
            _B = (2,)

            def _helper(x=_A):
                return x

            _FIRST = _helper

            def _helper(x=_B):
                return x
            """,
        ),
        _DEFAULT_X,
    ),
    "row17-bound-methods-of-a-class-defined-twice": (
        _helper_source(
            'str(B1()) + ":" + str(B2())',
            """
            class Config:
                @classmethod
                def build(cls, x=1):
                    return x

            _FIRST = Config

            class Config:
                @classmethod
                def build(cls, x=2):
                    return x

            B1 = _FIRST.build
            B2 = Config.build
            """,
        ),
        "default:pipeline.Config.build.x",
    ),
    "row17-bound-methods-of-a-function-defined-twice": (
        _helper_source(
            'str(M1()) + ":" + str(M2())',
            """
            import types

            def f(self, x=1):
                return x

            _FIRST = f

            def f(self, x=2):
                return x

            M1 = types.MethodType(_FIRST, 3)
            M2 = types.MethodType(f, 3)
            """,
        ),
        "default:pipeline.f.x",
    ),
    "row27-closures-held-by-bound-methods-of-a-function-defined-twice": (
        _helper_source(
            'str(M1()) + ":" + str(M2())',
            _FACTORY_CLOSURE,
            """
            import types

            def _helper(self, fn=make(1)):
                return fn()

            _FIRST = _helper

            def _helper(self, fn=make(2)):
                return fn()

            M1 = types.MethodType(_FIRST, 3)
            M2 = types.MethodType(_helper, 3)
            """,
        ),
        "const:pipeline._helper.fn.value",
    ),
    "row11-modules-with-no-file": (
        _helper_source(
            'str(A.LR) + ":" + str(B.LR)',
            """
            import types

            A = types.ModuleType("config")
            A.LR = 1
            B = types.ModuleType("config")
            B.LR = 2
            """,
        ),
        "const:config.LR",
    ),
    "row11-modules-with-a-path-as-file": (
        _helper_source(
            'str(A.LR) + ":" + str(B.LR)',
            """
            import pathlib
            import types

            A = types.ModuleType("config")
            A.__file__ = pathlib.Path("cfg_a.py")
            A.LR = 1
            B = types.ModuleType("config")
            B.__file__ = pathlib.Path("cfg_b.py")
            B.LR = 2
            """,
        ),
        "const:config.LR",
    ),
    "closures-of-factory-classes-beside-a-bound-method": (
        _helper_source(
            'str(X.OP()) + ":" + str(Y.OP()) + str(M)',
            _FACTORY_CLOSURE,
            """
            import types

            def _make(value):
                class C:
                    OP = make(value)

                return C

            X = _make(1)
            Y = _make(2)
            M = types.MethodType(X.OP, 3)
            """,
        ),
        "const:pipeline._make.<locals>.C.OP.value",
    ),
    "row26-wrapper-over-an-lru-cache": (
        _helper_source(
            "str(c())",
            """
            import functools

            def deco(f):
                def wrapper(x=2):
                    return f(x)

                return wrapper

            @deco
            @functools.lru_cache(maxsize=None)
            def c(x=1):
                return x
            """,
        ),
        "default:pipeline.c.x",
    ),
    "a-closure-and-a-class-of-classes-defined-twice": (
        _helper_source(
            'str(_FIRST.OP()) + ":" + str(_SECOND_OP.value) + str(Config)',
            _FACTORY_CLOSURE,
            """
            class Config:
                OP = make(1)

            _FIRST = Config

            class Config:
                class OP:
                    value = 2

            _SECOND_OP = Config.OP
            """,
        ),
        "const:pipeline.Config.OP.value",
    ),
    "row26-class-decorator-without-wraps": (
        _helper_source(
            "str(C().x)",
            """
            import dataclasses

            def deco(cls):
                def wrapper(x=2):
                    return cls(x)

                return wrapper

            @deco
            @dataclasses.dataclass
            class C:
                x: int = 1
            """,
        ),
        "default:pipeline.C.x",
    ),
    "closures-of-factory-classes-under-bound-methods": (
        _helper_source(
            'str(A()) + ":" + str(X.OP()) + ":" + str(Y.OP())',
            """
            import types

            def make(value):
                def op(self):
                    return value

                return op

            def _make(value):
                class C:
                    OP = types.MethodType(make(value), 0)

                return C

            X = _make(1)
            Y = _make(2)
            A = types.MethodType(X.OP.__func__, 0)
            """,
        ),
        "const:pipeline._make.<locals>.C.OP.value",
    ),
    "a-function-holding-a-module-of-its-own-name": (
        _helper_source(
            "str(G())",
            """
            import types

            _M = types.ModuleType("pipeline.G")
            _M.LR = 1

            def make(m, LR):
                def get():
                    return LR + m.LR

                return get

            G = make(_M, 2)
            """,
        ),
        "const:pipeline.G.LR",
    ),
    "row29-lru-cache-wrappers-of-no-function": (
        _helper_source(
            _BOTH,
            """
            import functools

            @functools.lru_cache(maxsize=1)
            def _helper():
                return 1

            _FIRST = _helper

            @functools.lru_cache(maxsize=2)
            def _helper():
                return 2

            del _FIRST.__wrapped__
            del _helper.__wrapped__
            """,
        ),
        "default:pipeline._helper.cache_parameters",
    ),
    "a-module-and-a-class-of-one-name-with-no-source": (
        _helper_source(
            'str(M.SCALE) + ":" + str(Cfg.SCALE)',
            """
            import types

            M = types.ModuleType("pipeline.Cfg")
            M.SCALE = 1
            Cfg = type("Cfg", (), {"SCALE": 2})
            """,
        ),
        "const:pipeline.Cfg.SCALE",
    ),
    "row23-closures-under-classes-made-by-type": (
        _helper_source(
            'str(A.OP()) + ":" + str(B.OP())',
            _FACTORY_CLOSURE,
            """
            A = type("Cfg", (), {"OP": make(1)})
            B = type("Cfg", (), {"OP": make(2)})
            """,
        ),
        "const:pipeline.Cfg.OP.value",
    ),
    "row24-lru-cache-wrappers-of-one-function": (
        _helper_source(
            'str(f()) + ":" + str(h())',
            """
            import functools

            def g():
                return 1

            f = functools.lru_cache(maxsize=1)(g)
            h = functools.lru_cache(maxsize=2)(g)
            """,
        ),
        "default:pipeline.g.cache_parameters",
    ),
    "row1-second-definition-calls-the-first": (
        _helper_source(
            _BOTH,
            """
            def _helper(x=1):
                return x

            _FIRST = _helper

            def _helper(x=2):
                return _FIRST(x)
            """,
        ),
        _DEFAULT_X,
    ),
    "a-logger-default-beside-a-scalar-default": (
        _helper_source(
            _BOTH,
            """
            import logging

            def _helper(x=logging.getLogger("probe.a")):
                return 1

            _FIRST = _helper

            def _helper(x=3):
                return x
            """,
        ),
        _DEFAULT_X,
    ),
    "a-pipeline-input-default-beside-a-scalar-default": (
        "from pivot import Pipeline, stage\n\n"
        + 'with Pipeline("probe") as pipeline:\n'
        + '    RAW = pipeline.input("t.csv")\n\n'
        + "    def _helper(x=RAW):\n        return 1\n\n"
        + "    _FIRST = _helper\n\n"
        + "    def _helper(x=3):\n        return x\n\n"
        + "    @stage\n    def result() -> str:\n"
        + '        return str(_FIRST is not None) + ":" + str(_helper())\n\n'
        + "    result()\n",
        _DEFAULT_X,
    ),
    "a-logger-class-constant-beside-a-scalar-constant": (
        _helper_source(
            'str(_FIRST.SCALE.name) + ":" + str(Config.SCALE)',
            """
            import logging

            class Config:
                SCALE = logging.getLogger("probe.a")

            _FIRST = Config

            class Config:
                SCALE = 3
            """,
        ),
        "const:pipeline.Config.SCALE",
    ),
    "a-literal-tuple-default-beside-a-logger-default": (
        _helper_source(
            _BOTH,
            """
            import logging

            def _helper(x=(1,)):
                return x

            _FIRST = _helper

            def _helper(x=logging.getLogger("probe.a")):
                return 1
            """,
        ),
        _DEFAULT_X,
    ),
    "a-literal-tuple-default-beside-a-pipeline-input-default": (
        "from pivot import Pipeline, stage\n\n"
        + 'with Pipeline("probe") as pipeline:\n'
        + '    RAW = pipeline.input("t.csv")\n\n'
        + "    def _helper(x=(1,)):\n        return x\n\n"
        + "    _FIRST = _helper\n\n"
        + "    def _helper(x=RAW):\n        return 1\n\n"
        + "    @stage\n    def result() -> str:\n"
        + '        return str(_FIRST()) + ":" + str(_helper())\n\n'
        + "    result()\n",
        _DEFAULT_X,
    ),
    "a-pipeline-input-default-beside-a-logger-default": (
        "import logging\n"
        + "from pivot import Pipeline, stage\n\n"
        + 'with Pipeline("probe") as pipeline:\n'
        + '    RAW = pipeline.input("t.csv")\n\n'
        + "    def _helper(x=RAW):\n        return 1\n\n"
        + "    _FIRST = _helper\n\n"
        + '    def _helper(x=logging.getLogger("probe.a")):\n        return 2\n\n'
        + "    @stage\n    def result() -> str:\n"
        + '        return str(_FIRST is not None) + ":" + str(_helper())\n\n'
        + "    result()\n",
        _DEFAULT_X,
    ),
    "a-function-default-beside-a-scalar-default": (
        _helper_source(
            _BOTH,
            """
            def _double(v):
                return v * 2

            def _helper(x=_double):
                return x(3)

            _FIRST = _helper

            def _helper(x=1):
                return x
            """,
        ),
        _DEFAULT_X,
    ),
    "a-module-default-beside-a-scalar-default": (
        _helper_source(
            _BOTH,
            """
            import math

            def _helper(x=math):
                return x.floor(1.5)

            _FIRST = _helper

            def _helper(x=1):
                return x
            """,
        ),
        _DEFAULT_X,
    ),
    "a-function-class-attribute-beside-a-scalar-class-attribute": (
        _helper_source(
            'str(_FIRST.OP(3)) + ":" + str(Cfg.OP)',
            """
            def _double(v):
                return v * 2

            class Cfg:
                OP = _double

            _FIRST = Cfg

            class Cfg:
                OP = 1
            """,
        ),
        "const:pipeline.Cfg.OP",
    ),
    "a-function-default-beside-a-library-function-default": (
        _helper_source(
            _BOTH,
            """
            import math

            def _double(v):
                return v * 2

            def _helper(x=_double):
                return x(3)

            _FIRST = _helper

            def _helper(x=math.floor):
                return x(1.5)
            """,
        ),
        _DEFAULT_X,
    ),
    "a-partial-default-beside-a-scalar-default": (
        _helper_source(
            _BOTH,
            """
            import functools

            def _add(a, b):
                return a + b

            def _helper(x=functools.partial(_add, 1)):
                return x(2)

            _FIRST = _helper

            def _helper(x=1):
                return x
            """,
        ),
        _DEFAULT_X,
    ),
    "a-dataclass-factory-beside-a-dataclass-default": (
        _helper_source(
            'str(_FIRST().items) + ":" + str(Cfg().items)',
            """
            import dataclasses

            @dataclasses.dataclass
            class Cfg:
                items: tuple = ()

            _FIRST = Cfg

            @dataclasses.dataclass
            class Cfg:
                items: list = dataclasses.field(default_factory=list)
            """,
        ),
        "default:pipeline.Cfg.items",
    ),
    "a-wrapped-instance-beside-a-wrapped-function": (
        _helper_source(
            'str(_FIRST().run(1)) + ":" + str(Cfg().run(1))',
            """
            class Op:
                def __call__(self, v):
                    return v * 2

            def _double(v):
                return v * 2

            class Cfg:
                def run(self, v):
                    return v

                run.__wrapped__ = Op()

            _FIRST = Cfg

            class Cfg:
                def run(self, v):
                    return v + 1

                run.__wrapped__ = _double
            """,
        ),
        "default:pipeline.Cfg.run.<wrapper>.__wrapped__",
    ),
    "a-library-module-default-beside-another-library-module-default": (
        _helper_source(
            _BOTH,
            """
            import cmath
            import math

            def _helper(x=math):
                return x.sqrt(4)

            _FIRST = _helper

            def _helper(x=cmath):
                return x.sqrt(4)
            """,
        ),
        _DEFAULT_X,
    ),
}


@pytest.mark.parametrize(("source", "entry"), _REFUSED.values(), ids=_REFUSED.keys())
def test_objects_under_one_key_that_differ_in_an_entry_refuse_the_stage(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str, entry: str
) -> None:
    with pytest.raises(exceptions.PivotError, match=_helper_refusal(entry)):
        _helper_fingerprint(same_stat_project, monkeypatch, source)


# Each case reaches objects under one key whose observations are equal, or that hold different
# entries; the stage is fingerprinted, and each named entry keeps the value main records.
_ACCEPTED: dict[str, tuple[str, dict[str, str]]] = {
    "row3-equal-defaults": (
        _helper_source(_BOTH, _helper_defined_twice("1", "1")),
        {_DEFAULT_X: "1"},
    ),
    "row7-factory-closures-bound-to-names": (
        _helper_source('str(A()) + ":" + str(B())', _FACTORY_CLOSURE, "A = make(1)\nB = make(2)"),
        {"const:pipeline.A.value": "1"},
    ),
    "row7-equal-closures-in-a-frozenset": (
        _helper_source(
            "_OPS()",
            _FACTORY_CLOSURE,
            """
            import functools

            def _apply(ops):
                return ":".join(str(op()) for op in ops)

            _OPS = functools.partial(_apply, frozenset([make(1), make(1)]))
            """,
        ),
        {},
    ),
    "row7-property-setter-default": (
        _helper_source(
            "str(Holder().x)",
            """
            class Holder:
                @property
                def x(self):
                    return 1

                @x.setter
                def x(self, value=0):
                    pass
            """,
        ),
        {"default:pipeline.Holder.x.value": "0"},
    ),
    "row7-equal-dispatch-registrations": (
        _helper_source(
            'Fmt().show(1) + ":" + Fmt().show("a")',
            _DISPATCH.format(first="verbose=False", second="verbose=False"),
        ),
        {"default:pipeline.Fmt._.verbose": "False"},
    ),
    "row8-equal-literal-tuples": (
        _helper_source(_BOTH, _helper_defined_twice("(1,)", "(1,)")),
        {},
    ),
    "row8-equal-literal-sets": (
        _helper_source(_BOTH, _helper_defined_twice("{1, 9}", "{9, 1}")),
        {},
    ),
    "row8-one-literal-tuple-default": (
        _helper_source(
            "str(_helper())",
            """
            def _helper(x=(1,)):
                return x
            """,
        ),
        {},
    ),
    "row8-no-shared-key": (
        _helper_source(
            "str(_helper())",
            """
            SCALE = 2

            def _helper(x=1):
                return x * SCALE
            """,
        ),
        {_DEFAULT_X: "1"},
    ),
    "row18-overloads": (
        _helper_source(
            "str(conv(1))",
            """
            import typing

            @typing.overload
            def conv(x: int) -> int: ...

            @typing.overload
            def conv(x: str) -> str: ...

            def conv(x):
                return x
            """,
        ),
        {},
    ),
    "row19-decorators-with-arguments": (
        _helper_source(
            'str(a()) + ":" + str(b())',
            """
            import functools

            def retry(times):
                def deco(f):
                    @functools.wraps(f)
                    def wrapper(*args, **kwargs):
                        for _ in range(times - 1):
                            pass
                        return f(*args, **kwargs)

                    return wrapper

                return deco

            def retry_plain(times):
                def deco(f):
                    def wrapper(*args, **kwargs):
                        for _ in range(times - 1):
                            pass
                        return f(*args, **kwargs)

                    return wrapper

                return deco

            @retry(3)
            def a():
                return 1

            @retry_plain(5)
            def b():
                return 2
            """,
        ),
        {"const:pipeline.a.<wrapper>.times": "3", "const:pipeline.b.times": "5"},
    ),
    "row20-factory-closures-in-a-partial": (
        _helper_source(
            "_OPS()",
            _FACTORY_CLOSURE,
            """
            import functools

            def _apply(ops):
                return ":".join(str(op()) for op in ops)

            _OPS = functools.partial(_apply, (make(0.1), make(0.01)))
            """,
        ),
        {},
    ),
    "two-logger-defaults-of-different-names": (
        _helper_source(
            _BOTH,
            """
            import logging

            def _helper(x=logging.getLogger("probe.a")):
                return 1

            _FIRST = _helper

            def _helper(x=logging.getLogger("probe.b")):
                return 2
            """,
        ),
        {},
    ),
    "two-pipeline-input-defaults": (
        "from pivot import Pipeline, stage\n\n"
        + 'with Pipeline("probe") as pipeline:\n'
        + '    RAW = pipeline.input("t.csv")\n'
        + '    OTHER = pipeline.input("u.csv")\n\n'
        + "    def _helper(x=RAW):\n        return 1\n\n"
        + "    _FIRST = _helper\n\n"
        + "    def _helper(x=OTHER):\n        return 2\n\n"
        + "    @stage\n    def result() -> str:\n"
        + '        return str(_FIRST is not None) + ":" + str(_helper is not None)\n\n'
        + "    result()\n",
        {},
    ),
    "two-function-defaults": (
        _helper_source(
            _BOTH,
            """
            def _double(v):
                return v * 2

            def _triple(v):
                return v * 3

            def _helper(x=_double):
                return x(3)

            _FIRST = _helper

            def _helper(x=_triple):
                return x(3)
            """,
        ),
        {},
    ),
    "two-module-defaults": (
        _helper_source(
            _BOTH,
            """
            import math

            def _helper(x=math):
                return x.floor(1.5)

            _FIRST = _helper

            def _helper(x=math):
                return x.ceil(1.5)
            """,
        ),
        {},
    ),
    "two-library-function-defaults": (
        _helper_source(
            _BOTH,
            """
            import math

            def _helper(x=math.floor):
                return x(1.5)

            _FIRST = _helper

            def _helper(x=math.floor):
                return x(2.5)
            """,
        ),
        {"ext:pipeline._helper.x": "math.floor"},
    ),
    "two-partial-defaults": (
        _helper_source(
            _BOTH,
            """
            import functools

            def _add(a, b):
                return a + b

            def _helper(x=functools.partial(_add, 1)):
                return x(2)

            _FIRST = _helper

            def _helper(x=functools.partial(_add, 1)):
                return x(3)
            """,
        ),
        {},
    ),
}


@pytest.mark.parametrize(("source", "entries"), _ACCEPTED.values(), ids=_ACCEPTED.keys())
def test_objects_under_one_key_with_equal_observations_are_fingerprinted(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    entries: dict[str, str],
) -> None:
    manifest = _helper_fingerprint(same_stat_project, monkeypatch, source)
    assert manifest, "The stage must be fingerprinted"
    assert {key: manifest.get(key) for key in entries} == entries, "Entries stay as main records"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param("(1,)", "(1,)", id="equal-literal-tuples"),
        pytest.param("{1, 9}", "{9, 1}", id="equal-literal-sets"),
    ],
)
def test_an_explicit_absence_never_enters_the_manifest(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> None:
    source = _helper_source(_BOTH, _helper_defined_twice(first, second))
    manifest = _helper_fingerprint(same_stat_project, monkeypatch, source)
    assert _DEFAULT_X not in manifest, manifest


def test_a_body_edit_under_a_shared_key_with_equal_values_changes_the_manifest(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 3: each definition's code counts, and nothing is refused."""
    equal = _helper_defined_twice("1", "1")
    first_edited = equal.replace("return x\n", "return x + 10\n", 1)
    second_edited = "return x + 20\n".join(equal.rsplit("return x\n", 1))
    manifests = [
        _helper_fingerprint(same_stat_project, monkeypatch, _helper_source(_BOTH, part))
        for part in (equal, first_edited, second_edited)
    ]
    assert len({tuple(sorted(manifest.items())) for manifest in manifests}) == 3, manifests


def test_a_container_of_factory_closures_is_refused_as_a_non_scalar_capture(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 20: a container of closures is refused as a non-scalar capture before any key is made,
    so no shared-key refusal joins it."""
    source = _helper_source(
        '":".join(str(fn()) for fn in _FNS)',
        _FACTORY_CLOSURE,
        "_FNS = [make(0.1), make(0.01)]",
    )
    with pytest.raises(
        exceptions.PivotError, match="captures non-scalar variable '_FNS'"
    ) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, source)
    assert "differ in entry" not in str(raised.value)


def test_a_shared_key_refusal_is_collected_with_the_stages_other_refusals(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 23: one error holds both refusals."""
    source = _helper_source(
        _BOTH + " + str(len(_LIST))", _helper_defined_twice("1", "2"), "_LIST = [1, 2]"
    )
    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, source)
    message = str(raised.value)
    assert "captures non-scalar variable '_LIST'" in message, message
    assert re.search(_helper_refusal(_DEFAULT_X), message), message


@pytest.mark.parametrize(
    ("case", "entry", "kept"),
    [
        pytest.param("row1-defined-twice", _DEFAULT_X, "1", id="row1-first-reached-at-the-join"),
        pytest.param(
            "row11-class-defined-twice",
            "const:pipeline.Config.SCALE",
            "1",
            id="row11-last-written-inside-one-node",
        ),
    ],
)
def test_unsafe_fingerprinting_warns_and_keeps_mains_manifest(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    entry: str,
    kept: str,
) -> None:
    """Row 22: the refusal is downgradable, and the entry keeps main's value: the first reached
    at the join, the last written inside one node."""
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1")
    with caplog.at_level(logging.WARNING):
        manifest = _helper_fingerprint(same_stat_project, monkeypatch, _REFUSED[case][0])
    assert manifest[entry] == kept, manifest
    assert any(
        re.search(_helper_refusal(entry), record.getMessage()) for record in caplog.records
    ), caplog.text


def _helper_any_values_equal(_first: object, _other: object) -> bool:
    """An earlier Pivot's comparison of the values under one key: it made none."""
    return True


def test_a_manifest_an_earlier_pivot_cached_is_walked_again_and_refused(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 24: a state directory an earlier Pivot wrote gives the decision an empty one gives. That
    Pivot cached the stage's manifest under its schema with no comparison of the values under one
    key, and the schema now differs, so the stage is walked again."""
    route = source_races.Route(same_stat_project, "pipeline", "project")
    route.write(_REFUSED["row1-defined-twice"][0].encode())
    module = route.load(monkeypatch)
    info = module.pipeline.get_stage(_STAGE)
    with monkeypatch.context() as earlier:
        earlier.setattr(fingerprint, "_CACHE_SCHEMA_VERSION", 49)
        earlier.setattr(fingerprint, "_same_observation", _helper_any_values_equal)
        api.stage_fingerprint(_STAGE, info, use_manifest_cache=True)
        fingerprint.flush_ast_hash_cache()
        fingerprint.flush_manifest_cache()
        fingerprint._close_state_db()
        assert fingerprint._try_manifest_cache_hit(_STAGE, info["func"]) is not None, (
            "The earlier Pivot's manifest must replay under its own schema"
        )
    fingerprint._close_state_db()

    with pytest.raises(exceptions.PivotError, match=_helper_refusal(_DEFAULT_X)):
        api.stage_fingerprint(_STAGE, info, use_manifest_cache=True)


_STAGE_FAILED = "Stage 'probe/result': fingerprinting failed: "
_ONE_VALUE = (
    "Pivot records one value under a key, so a change to another object's value could leave the "
    + "stage cached with its old output.\n"
)
_RENAME = (
    "Fix: rename the objects defined under one name, so that each has a name of its own, or move "
    + "the value into the stage's StageParams.\n"
)
_NAME_EACH_MODULE = (
    "Fix: give each module a name of its own, or move the value into the stage's StageParams.\n"
)
_OWN_DEFINITION = (
    "Fix: give each object a definition of its own, or move the value into the stage's "
    + "StageParams.\n"
)
_WRAPS = (
    "Fix: apply functools.wraps to the wrapper, so that it takes a key of its own, or move the "
    + "value into the stage's StageParams.\n"
)
_METHOD_WRAPPER = (
    "Fix: reach the wrapper through a module-level name instead of a method (it applies "
    + "functools.wraps already, which gives a wrapper reached through a method no key of its own), "
    + "or move the value into the stage's StageParams.\n"
)
_CLASS_STATEMENT = (
    "Fix: give each class a class statement under a name of its own, or move the value into the "
    + "stage's StageParams.\n"
)
_STAGE_PARAMS_ONLY = (
    "Fix: Pivot cannot tell which of these objects to change, so move the value into the stage's "
    + "StageParams.\n"
)
_NO_FIX = (
    "Making the values equal is no fix, by setting them or by binding one object to the other: a "
    + "lock or a run cache that an earlier Pivot wrote holds one object's value, so an output made "
    + "with the old values could come back.\n"
    + "To suppress: set core.unsafe_fingerprinting=true or PIVOT_UNSAFE_FINGERPRINTING=1"
)

_FILELESS_MODULES = (
    "2 objects under the manifest key 'module:config' differ in entry 'const:config.LR':\n"
    + "- no source line: module config, reached through global 'A' -> module attribute 'LR'\n"
    + "- no source line: module config, reached through global 'B' -> module attribute 'LR'\n"
    + _ONE_VALUE
    + _NAME_EACH_MODULE
    + _NO_FIX
)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        pytest.param(
            "row1-defined-twice",
            "2 objects under the manifest key 'func:pipeline._helper' differ in entry "
            + "'default:pipeline._helper.x':\n"
            + "- pipeline.py:3: function pipeline._helper, reached through global '_FIRST' -> the "
            + "default of parameter 'x'\n"
            + "- pipeline.py:8: function pipeline._helper, reached through global '_helper' -> the "
            + "default of parameter 'x'\n"
            + _ONE_VALUE
            + _RENAME
            + _NO_FIX,
            id="name-defined-twice",
        ),
        pytest.param(
            "row16-factory-dataclass",
            "2 objects under the manifest key 'class:pipeline._make.<locals>.D' differ in entry "
            + "'default:pipeline._make.<locals>.D.x':\n"
            + "- pipeline.py:6: class pipeline._make.<locals>.D, reached through global 'A' -> the "
            + "default of field 'x'\n"
            + "- pipeline.py:6: class pipeline._make.<locals>.D, reached through global 'B' -> the "
            + "default of field 'x'\n"
            + _ONE_VALUE
            + "The 2 objects claim one definition, pipeline.py:6.\n"
            + _OWN_DEFINITION
            + _NO_FIX,
            id="factory-made-class",
        ),
        pytest.param(
            "row10-factory-class-methods",
            "3 objects under the manifest key 'func:pipeline._make.<locals>.C.method' differ in "
            + "entry 'default:pipeline._make.<locals>.C.method.x':\n"
            + "- pipeline.py:5: function pipeline._make.<locals>.C.method, reached through global "
            + "'A' "
            + "-> member 'method' -> the default of parameter 'x'\n"
            + "- pipeline.py:5: function pipeline._make.<locals>.C.method, reached through global "
            + "'B' "
            + "-> member 'method' -> the default of parameter 'x'\n"
            + "- pipeline.py:5: function pipeline._make.<locals>.C.method, reached through global "
            + "'C' "
            + "-> member 'method' -> the default of parameter 'x'\n"
            + _ONE_VALUE
            + "They belong to 3 objects under the key 'class:pipeline._make.<locals>.C', which all "
            + "claim one definition, pipeline.py:4.\n"
            + _OWN_DEFINITION
            + _NO_FIX,
            id="row10-methods-of-factory-made-classes",
        ),
        pytest.param(
            "row11-class-defined-twice",
            "2 objects under the manifest key 'class:pipeline.Config' differ in entry "
            + "'const:pipeline.Config.SCALE':\n"
            + "- pipeline.py:3: class pipeline.Config, reached through global '_FIRST' -> class "
            + "attribute 'SCALE'\n"
            + "- pipeline.py:8: class pipeline.Config, reached through global 'Config' -> class "
            + "attribute 'SCALE'\n"
            + _ONE_VALUE
            + _RENAME
            + _NO_FIX,
            id="row11-two-writes-inside-one-node",
        ),
        pytest.param(
            "row25-closures-held-by-a-class-defined-twice",
            "2 objects under the manifest key 'func:pipeline.Config.OP' differ in entry "
            + "'const:pipeline.Config.OP.value':\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global "
            + "'Config' "
            + "-> class attribute 'OP' -> closure variable 'value'\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global "
            + "'_FIRST' "
            + "-> class attribute 'OP' -> closure variable 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'class:pipeline.Config', defined at "
            + "pipeline.py:9, pipeline.py:14.\n"
            + _RENAME
            + _NO_FIX,
            id="row25-closures-held-by-a-class-defined-twice",
        ),
        pytest.param(
            "row26-wrapper-without-wraps",
            "2 objects under the manifest key 'func:pipeline.c' differ in entry "
            + "'default:pipeline.c.x':\n"
            + "- pipeline.py:4: function pipeline.deco.<locals>.wrapper, reached through global "
            + "'c' "
            + "-> the default of parameter 'x'\n"
            + "- pipeline.py:9: function pipeline.c, reached through global 'c' -> closure "
            + "variable "
            + "'f' -> the default of parameter 'x'\n"
            + _ONE_VALUE
            + _WRAPS
            + _NO_FIX,
            id="row26-wrapper",
        ),
        pytest.param(
            "row27-closures-held-by-a-function-defined-twice",
            "2 objects under the manifest key 'func:pipeline._helper.fn' differ in entry "
            + "'const:pipeline._helper.fn.value':\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global "
            + "'_FIRST' "
            + "-> the default of parameter 'fn' -> closure variable 'value'\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global "
            + "'_helper' "
            + "-> the default of parameter 'fn' -> closure variable 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'func:pipeline._helper', defined at "
            + "pipeline.py:9, pipeline.py:14.\n"
            + _RENAME
            + _NO_FIX,
            id="row27-closures-held-by-a-function-defined-twice",
        ),
        pytest.param(
            "row28-classes-made-without-a-class-statement",
            "2 objects under the manifest key 'class:pipeline.Cfg' differ in entry "
            + "'const:pipeline.Cfg.SCALE':\n"
            + "- no source line: class pipeline.Cfg made without a class statement, reached "
            + "through "
            + "global 'A' -> class attribute 'SCALE'\n"
            + "- no source line: class pipeline.Cfg made without a class statement, reached "
            + "through "
            + "global 'B' -> class attribute 'SCALE'\n"
            + _ONE_VALUE
            + "Fix: give each class a class statement under a name of its own, or move the value "
            + "into the stage's StageParams.\n"
            + _NO_FIX,
            id="row28-classes-made-without-a-class-statement",
        ),
        pytest.param(
            "row29-lru-cache-defined-twice",
            "2 objects under the manifest key 'func:pipeline._helper' differ in entry "
            + "'default:pipeline._helper.cache_parameters':\n"
            + "- pipeline.py:5: function pipeline._helper, reached through global '_FIRST'\n"
            + "- pipeline.py:11: function pipeline._helper, reached through global '_helper'\n"
            + _ONE_VALUE
            + _RENAME
            + _NO_FIX,
            id="row29-lru-cache-functions-defined-twice",
        ),
        pytest.param(
            "row17-bound-methods-of-a-class-defined-twice",
            "2 objects under the manifest key 'func:pipeline.Config.build' differ in entry "
            + "'default:pipeline.Config.build.x':\n"
            + "- pipeline.py:4: function pipeline.Config.build, reached through global 'B1' -> the "
            + "default of parameter 'x'\n"
            + "- pipeline.py:11: function pipeline.Config.build, reached through global 'B2' "
            + "-> the default of parameter 'x'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'class:pipeline.Config', defined at "
            + "pipeline.py:3, pipeline.py:10.\n"
            + _RENAME
            + _NO_FIX,
            id="bound-methods-named-by-their-functions",
        ),
        pytest.param(
            "row17-bound-methods-of-a-function-defined-twice",
            "2 objects under the manifest key 'func:pipeline.f' differ in entry "
            + "'default:pipeline.f.x':\n"
            + "- pipeline.py:5: function pipeline.f, reached through global 'M1' -> the default of "
            + "parameter 'x'\n"
            + "- pipeline.py:10: function pipeline.f, reached through global 'M2' -> the default of "
            + "parameter 'x'\n"
            + _ONE_VALUE
            + _RENAME
            + _NO_FIX,
            id="bound-methods-with-no-function-node-keep-the-function-key",
        ),
        pytest.param(
            "row27-closures-held-by-bound-methods-of-a-function-defined-twice",
            "2 objects under the manifest key 'func:pipeline._helper.fn' differ in entry "
            + "'const:pipeline._helper.fn.value':\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global 'M1' "
            + "-> the default of parameter 'fn' -> closure variable 'value'\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global 'M2' "
            + "-> the default of parameter 'fn' -> closure variable 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'func:pipeline._helper', defined at "
            + "pipeline.py:11, pipeline.py:16.\n"
            + _RENAME
            + _NO_FIX,
            id="owners-reached-as-bound-methods-are-their-functions",
        ),
        pytest.param(
            "row11-modules-with-no-file",
            _FILELESS_MODULES,
            id="modules-with-no-file-are-renamed",
        ),
        pytest.param(
            "row11-modules-with-a-path-as-file",
            _FILELESS_MODULES,
            id="modules-with-a-path-as-file-are-renamed",
        ),
        pytest.param(
            "closures-of-factory-classes-beside-a-bound-method",
            "2 objects under the manifest key 'func:pipeline._make.<locals>.C.OP' differ in entry "
            + "'const:pipeline._make.<locals>.C.OP.value':\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global 'X' -> "
            + "class attribute 'OP' -> closure variable 'value'\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global 'Y' -> "
            + "class attribute 'OP' -> closure variable 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'class:pipeline._make.<locals>.C', which all "
            + "claim one definition, pipeline.py:12.\n"
            + _OWN_DEFINITION
            + _NO_FIX,
            id="functions-keep-their-own-key-beside-a-bound-method",
        ),
        pytest.param(
            "row26-wrapper-over-an-lru-cache",
            "2 objects under the manifest key 'func:pipeline.c' differ in entry "
            + "'default:pipeline.c.x':\n"
            + "- pipeline.py:6: function pipeline.deco.<locals>.wrapper, reached through global "
            + "'c' -> the default of parameter 'x'\n"
            + "- pipeline.py:11: function pipeline.c, reached through global 'c' -> closure "
            + "variable 'f' -> the function it wraps -> the default of parameter 'x'\n"
            + _ONE_VALUE
            + _WRAPS
            + _NO_FIX,
            id="a-wrapper-over-an-lru-cache-takes-functools-wraps",
        ),
        pytest.param(
            "a-closure-and-a-class-of-classes-defined-twice",
            "2 objects with the manifest keys 'class:pipeline.Config.OP' and "
            + "'func:pipeline.Config.OP' differ in entry 'const:pipeline.Config.OP.value':\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global "
            + "'_FIRST' -> class attribute 'OP' -> closure variable 'value'\n"
            + "- pipeline.py:15: class pipeline.Config.OP, reached through global '_SECOND_OP' -> "
            + "class attribute 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'class:pipeline.Config', defined at "
            + "pipeline.py:9, pipeline.py:14.\n"
            + _RENAME
            + _NO_FIX,
            id="keys-of-one-name-keep-their-owners",
        ),
        pytest.param(
            "row26-class-decorator-without-wraps",
            "2 objects with the manifest keys 'class:pipeline.C' and 'func:pipeline.C' differ in "
            + "entry 'default:pipeline.C.x':\n"
            + "- pipeline.py:6: function pipeline.deco.<locals>.wrapper, reached through global "
            + "'C' -> the default of parameter 'x'\n"
            + "- pipeline.py:11: class pipeline.C, reached through global 'C' -> closure variable "
            + "'cls' -> the default of field 'x'\n"
            + _ONE_VALUE
            + _WRAPS
            + _NO_FIX,
            id="a-class-decorator-without-wraps-takes-functools-wraps",
        ),
        pytest.param(
            "closures-of-factory-classes-under-bound-methods",
            "2 objects under the manifest key 'func:pipeline._make.<locals>.C.OP' differ in entry "
            + "'const:pipeline._make.<locals>.C.OP.value':\n"
            + "- pipeline.py:6: function pipeline.make.<locals>.op, reached through global 'X' -> "
            + "class attribute 'OP' -> closure variable 'value'\n"
            + "- pipeline.py:6: function pipeline.make.<locals>.op, reached through global 'Y' -> "
            + "class attribute 'OP' -> closure variable 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'class:pipeline._make.<locals>.C', which all "
            + "claim one definition, pipeline.py:12.\n"
            + _OWN_DEFINITION
            + _NO_FIX,
            id="functions-take-the-key-their-entry-is-written-under",
        ),
        pytest.param(
            "a-function-holding-a-module-of-its-own-name",
            "2 objects with the manifest keys 'func:pipeline.G' and 'module:pipeline.G' differ in "
            + "entry 'const:pipeline.G.LR':\n"
            + "- no source line: module pipeline.G, reached through global 'G' -> closure variable "
            + "'m' -> module attribute 'LR'\n"
            + "- pipeline.py:9: function pipeline.make.<locals>.get, reached through global 'G' -> "
            + "closure variable 'LR'\n"
            + _ONE_VALUE
            + _RENAME
            + _NO_FIX,
            id="a-module-in-a-cell-is-no-wrapper-under-one-name",
        ),
        pytest.param(
            "row29-lru-cache-wrappers-of-no-function",
            "2 objects under the manifest key 'func:pipeline._helper' differ in entry "
            + "'default:pipeline._helper.cache_parameters':\n"
            + "- no source line: function pipeline._helper, reached through global '_FIRST'\n"
            + "- no source line: function pipeline._helper, reached through global '_helper'\n"
            + _ONE_VALUE
            + _STAGE_PARAMS_ONLY
            + _NO_FIX,
            id="lru-cache-wrappers-of-no-function-give-only-stage-params",
        ),
        pytest.param(
            "a-module-and-a-class-of-one-name-with-no-source",
            "2 objects with the manifest keys 'class:pipeline.Cfg' and 'module:pipeline.Cfg' "
            + "differ in entry 'const:pipeline.Cfg.SCALE':\n"
            + "- no source line: class pipeline.Cfg made without a class statement, reached "
            + "through global 'Cfg' -> class attribute 'SCALE'\n"
            + "- no source line: module pipeline.Cfg, reached through global 'M' -> module "
            + "attribute 'SCALE'\n"
            + _ONE_VALUE
            + _RENAME
            + _NO_FIX,
            id="objects-with-no-source-line-claim-no-definition",
        ),
        pytest.param(
            "row23-closures-under-classes-made-by-type",
            "2 objects under the manifest key 'func:pipeline.Cfg.OP' differ in entry "
            + "'const:pipeline.Cfg.OP.value':\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global 'A' -> "
            + "class attribute 'OP' -> closure variable 'value'\n"
            + "- pipeline.py:4: function pipeline.make.<locals>.op, reached through global 'B' -> "
            + "class attribute 'OP' -> closure variable 'value'\n"
            + _ONE_VALUE
            + "They belong to 2 objects under the key 'class:pipeline.Cfg', which have no source "
            + "line.\n"
            + _CLASS_STATEMENT
            + _NO_FIX,
            id="owners-made-without-a-class-statement-take-one-each",
        ),
    ],
)
def test_the_refusal_names_each_object_its_reach_and_the_fix_that_fits(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str, expected: str
) -> None:
    """The error names the stage, the key and the entry, then each object by definition and
    reach, sorted by file and line, what owns them where that decides the fix, the fix with the
    StageParams way out, and why making the values equal is no fix. It prints no value."""
    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, _REFUSED[case][0])
    assert str(raised.value) == _STAGE_FAILED + expected


_MODULES = """
import importlib.util
import pathlib

def _load(name):
    path = pathlib.Path(__file__).parent / name
    spec = importlib.util.spec_from_file_location("config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

A = _load("cfg_a.py")
B = _load("cfg_b.py")
"""


@pytest.mark.parametrize(
    ("returns", "readers", "reaches"),
    [
        pytest.param(
            'str(A.LR) + ":" + str(B.LR)',
            "",
            ("global 'A'", "global 'B'"),
            id="one-function-reads-both",
        ),
        pytest.param(
            'str(_ra()) + ":" + str(_rb())',
            "def _ra():\n    return A.LR\n\ndef _rb():\n    return B.LR\n",
            ("global '_ra' -> global 'A'", "global '_rb' -> global 'B'"),
            id="two-functions-each-read-one",
        ),
        pytest.param(
            'str(A.LR) + ":" + str(_rb())',
            "import sys\n\nsys.modules['config'] = B\n\n"
            + "def _rb():\n    from config import LR\n    return LR\n",
            ("global 'A'", "global '_rb' -> module 'config' its body imports"),
            id="a-body-import-reads-one",
        ),
    ],
)
def test_two_modules_loaded_under_one_name_that_differ_refuse_the_stage(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    returns: str,
    readers: str,
    reaches: tuple[str, str],
) -> None:
    """Two modules loaded from two files under one name hold an attribute that their key's entry
    records: each module is the object that holds its value, so the stage is refused, naming
    each module by its file."""
    (same_stat_project / "cfg_a.py").write_text("LR = 1\n")
    (same_stat_project / "cfg_b.py").write_text("LR = 2\n")
    # The body-import case binds `config` in sys.modules; the patch takes it out again.
    monkeypatch.setitem(sys.modules, "config", types.ModuleType("config"))
    source = _helper_source(returns, _MODULES, readers)

    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, source)

    assert str(raised.value) == (
        _STAGE_FAILED
        + "2 objects under the manifest key 'module:config' differ in entry 'const:config.LR':\n"
        + f"- cfg_a.py:1: module config, reached through {reaches[0]} -> module attribute 'LR'\n"
        + f"- cfg_b.py:1: module config, reached through {reaches[1]} -> module attribute 'LR'\n"
        + _ONE_VALUE
        + _NAME_EACH_MODULE
        + _NO_FIX
    )


_LOAD_AS_CONFIG = """
import importlib.util
import pathlib

from pivot import discovery

def _load(name):
    path = pathlib.Path(__file__).parent / name
    loader = discovery._ProjectSourceLoader("config", str(path))
    spec = importlib.util.spec_from_file_location("config", path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
"""
_MODULE_IN_A_CELL = (
    (
        "cfg_c.py",
        "LR = 1\n\n\ndef make(m):\n    def get():\n        return LR + m.LR\n\n    return get\n",
    ),
    ("cfg_d.py", "LR = 2\n"),
)
_ONE_FILE_TWICE = (("cfg_e.py", "def get():\n    return LR + M.LR\n\n\nLR = 1\nM = None\n"),)
_CFG_X = ("cfg_x.py", "LR = 1\n\n\ndef get():\n    return LR\n")
_FUNCTION_OF_ANOTHER_MODULE_SOURCE = _helper_source(
    "str(G())", _LOAD_AS_CONFIG, 'G = _load("cfg_y.py").make(_load("cfg_x.py").get)'
)
_LOAD_AS_PIPELINE_CFG = _LOAD_AS_CONFIG.replace('"config"', '"pipeline.Cfg"')


def _helper_write_files(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, files: tuple[tuple[str, str], ...]
) -> None:
    """Write `files` into the project at `root`; the patch takes out the `config` module that a
    fixture loading modules under that name binds."""
    for name, text in files:
        (root / name).write_text(text)
    monkeypatch.setitem(sys.modules, "config", types.ModuleType("config"))


# A default of each kind of explicit absence; `_load` is `_LOAD_AS_CONFIG`'s, which makes a user
# module of `cfg_u.py` (`_KIND_FILES`).
_KIND_DEFAULTS = {
    "function": "_double",
    "user-module": '_load("cfg_u.py")',
    "library-module": "math",
    "library-function": "math.floor",
    "partial": "functools.partial(_add, 1)",
    "logger": 'logging.getLogger("probe.a")',
    "pipeline-input": "RAW",
    "literal": "(1,)",
}
_KIND_FILES = (("cfg_u.py", "LR = 1\n"),)
_KIND_PAIRS = list(itertools.combinations(_KIND_DEFAULTS, 2))


def _kind_pair_source(first: str, second: str) -> str:
    """`_helper` defined with a default of kind `first` (`_KIND_DEFAULTS`), kept as `_FIRST`,
    then defined with one of kind `second`; the stage reaches both."""
    return (
        "import functools\nimport logging\nimport math\n\nfrom pivot import Pipeline, stage\n"
        + _LOAD_AS_CONFIG
        + "\n\ndef _double(v):\n    return v * 2\n\n\ndef _add(a, b):\n    return a + b\n\n\n"
        + 'with Pipeline("probe") as pipeline:\n'
        + '    RAW = pipeline.input("t.csv")\n\n'
        + f"    def _helper(x={_KIND_DEFAULTS[first]}):\n        return 1\n\n"
        + "    _FIRST = _helper\n\n"
        + f"    def _helper(x={_KIND_DEFAULTS[second]}):\n        return 2\n\n"
        + "    @stage\n    def result() -> str:\n"
        + '        return str(_FIRST is not None) + ":" + str(_helper is not None)\n\n'
        + "    result()\n"
    )


@pytest.mark.parametrize(
    ("first", "second"),
    _KIND_PAIRS,
    ids=[f"{first}-beside-{second}" for first, second in _KIND_PAIRS],
)
def test_two_defaults_of_different_kinds_of_absence_refuse_the_stage(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> None:
    """Absences of two kinds differ, a user module's and a library module's included."""
    _helper_write_files(same_stat_project, monkeypatch, _KIND_FILES)

    with pytest.raises(exceptions.PivotError, match=_helper_refusal(_DEFAULT_X)):
        _helper_fingerprint(same_stat_project, monkeypatch, _kind_pair_source(first, second))


@pytest.mark.parametrize("kind", _KIND_DEFAULTS)
def test_two_defaults_of_one_kind_of_absence_are_fingerprinted(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Absences of one kind that carry the same are equal, and neither enters the manifest."""
    _helper_write_files(same_stat_project, monkeypatch, _KIND_FILES)

    manifest = _helper_fingerprint(same_stat_project, monkeypatch, _kind_pair_source(kind, kind))

    assert _DEFAULT_X not in manifest, sorted(manifest)


def test_a_function_that_holds_a_module_in_a_cell_is_no_wrapper(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function of one `config` module that holds another `config` module in a closure cell
    reads `LR` from each: both writes are built from the module's key, which the error names, and
    the fix gives each module a name of its own, since objects whose writes are all built from
    module keys differ only where modules were loaded under one name; a module in a cell wraps
    nothing."""
    _helper_write_files(same_stat_project, monkeypatch, _MODULE_IN_A_CELL)
    source = _helper_source(
        "str(G())", _LOAD_AS_CONFIG, 'G = _load("cfg_c.py").make(_load("cfg_d.py"))'
    )

    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, source)

    assert str(raised.value) == (
        _STAGE_FAILED
        + "2 objects under the manifest key 'module:config' differ in entry 'const:config.LR':\n"
        + "- cfg_c.py:5: function config.make.<locals>.get, reached through global 'G' -> global "
        + "'LR'\n"
        + "- cfg_d.py:1: module config, reached through global 'G' -> closure variable 'm' -> "
        + "module attribute 'LR'\n"
        + _ONE_VALUE
        + _NAME_EACH_MODULE
        + _NO_FIX
    )


_ONE_FILE_TWICE_SOURCE = _helper_source(
    "str(G())",
    _LOAD_AS_CONFIG,
    """
    A = _load("cfg_e.py")
    B = _load("cfg_e.py")
    B.LR = 2
    A.M = B
    G = A.get
    """,
)


def test_a_function_and_a_module_from_one_file_under_one_name_are_renamed(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function defined on line 1 of a `config` module reads its global `LR`, and a second
    module loaded from that file under the same name holds `LR` too: both writes are built from
    the module's key, and the fix gives each module a name of its own, though both are listed at
    one place, since objects whose writes are all built from module keys differ only where
    modules were loaded under one name."""
    _helper_write_files(same_stat_project, monkeypatch, _ONE_FILE_TWICE)

    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, _ONE_FILE_TWICE_SOURCE)

    assert str(raised.value) == (
        _STAGE_FAILED
        + "2 objects under the manifest key 'module:config' differ in entry 'const:config.LR':\n"
        + "- cfg_e.py:1: function config.get, reached through global 'G' -> global 'LR'\n"
        + "- cfg_e.py:1: module config, reached through global 'G' -> global 'M' -> module "
        + "attribute 'LR'\n"
        + _ONE_VALUE
        + _NAME_EACH_MODULE
        + _NO_FIX
    )


class _Case(typing.NamedTuple):
    """A refused fixture of the refusal's case table and what its error says: the keys its header
    names, each object's definition, its note line (None for no note) and its fix; `files` are
    written into the project first."""

    source: str
    keys: tuple[str, ...]
    definitions: tuple[str, ...]
    note: str | None
    fix: str
    files: tuple[tuple[str, str], ...] = ()


_OWNERS = "They belong to "


def _refused_case(
    case: str, keys: tuple[str, ...], definitions: tuple[str, ...], note: str | None, fix: str
) -> _Case:
    return _Case(_REFUSED[case][0], keys, definitions, note, fix)


_TABLE_CASES = {
    "row1-defined-twice": _refused_case(
        "row1-defined-twice",
        ("func:pipeline._helper",),
        ("pipeline.py:3", "pipeline.py:8"),
        None,
        _RENAME,
    ),
    "row10-factory-class-methods": _refused_case(
        "row10-factory-class-methods",
        ("func:pipeline._make.<locals>.C.method",),
        ("pipeline.py:5", "pipeline.py:5", "pipeline.py:5"),
        "They belong to 3 objects under the key 'class:pipeline._make.<locals>.C', which all claim one definition, pipeline.py:4.",
        _OWN_DEFINITION,
    ),
    "row11-class-defined-twice": _refused_case(
        "row11-class-defined-twice",
        ("class:pipeline.Config",),
        ("pipeline.py:3", "pipeline.py:8"),
        None,
        _RENAME,
    ),
    "row11-modules-with-no-file": _refused_case(
        "row11-modules-with-no-file",
        ("module:config",),
        ("no source line", "no source line"),
        None,
        _NAME_EACH_MODULE,
    ),
    "row11-modules-with-a-path-as-file": _refused_case(
        "row11-modules-with-a-path-as-file",
        ("module:config",),
        ("no source line", "no source line"),
        None,
        _NAME_EACH_MODULE,
    ),
    "row16-factory-dataclass": _refused_case(
        "row16-factory-dataclass",
        ("class:pipeline._make.<locals>.D",),
        ("pipeline.py:6", "pipeline.py:6"),
        "The 2 objects claim one definition, pipeline.py:6.",
        _OWN_DEFINITION,
    ),
    "row17-bound-methods-of-a-class-defined-twice": _refused_case(
        "row17-bound-methods-of-a-class-defined-twice",
        ("func:pipeline.Config.build",),
        ("pipeline.py:4", "pipeline.py:11"),
        "They belong to 2 objects under the key 'class:pipeline.Config', defined at pipeline.py:3, pipeline.py:10.",
        _RENAME,
    ),
    "row17-bound-methods-of-a-function-defined-twice": _refused_case(
        "row17-bound-methods-of-a-function-defined-twice",
        ("func:pipeline.f",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "row25-closures-held-by-a-class-defined-twice": _refused_case(
        "row25-closures-held-by-a-class-defined-twice",
        ("func:pipeline.Config.OP",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'class:pipeline.Config', defined at pipeline.py:9, pipeline.py:14.",
        _RENAME,
    ),
    "row26-wrapper-without-wraps": _refused_case(
        "row26-wrapper-without-wraps",
        ("func:pipeline.c",),
        ("pipeline.py:4", "pipeline.py:9"),
        None,
        _WRAPS,
    ),
    "row26-wrapper-over-an-lru-cache": _refused_case(
        "row26-wrapper-over-an-lru-cache",
        ("func:pipeline.c",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _WRAPS,
    ),
    "row26-class-decorator-without-wraps": _refused_case(
        "row26-class-decorator-without-wraps",
        ("class:pipeline.C", "func:pipeline.C"),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _WRAPS,
    ),
    "row27-closures-held-by-a-function-defined-twice": _refused_case(
        "row27-closures-held-by-a-function-defined-twice",
        ("func:pipeline._helper.fn",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'func:pipeline._helper', defined at pipeline.py:9, pipeline.py:14.",
        _RENAME,
    ),
    "row27-closures-held-by-bound-methods-of-a-function-defined-twice": _refused_case(
        "row27-closures-held-by-bound-methods-of-a-function-defined-twice",
        ("func:pipeline._helper.fn",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'func:pipeline._helper', defined at pipeline.py:11, pipeline.py:16.",
        _RENAME,
    ),
    "row28-classes-made-without-a-class-statement": _refused_case(
        "row28-classes-made-without-a-class-statement",
        ("class:pipeline.Cfg",),
        ("no source line", "no source line"),
        None,
        _CLASS_STATEMENT,
    ),
    "row29-lru-cache-defined-twice": _refused_case(
        "row29-lru-cache-defined-twice",
        ("func:pipeline._helper",),
        ("pipeline.py:5", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "row29-lru-cache-wrappers-of-no-function": _refused_case(
        "row29-lru-cache-wrappers-of-no-function",
        ("func:pipeline._helper",),
        ("no source line", "no source line"),
        None,
        _STAGE_PARAMS_ONLY,
    ),
    "closures-of-factory-classes-beside-a-bound-method": _refused_case(
        "closures-of-factory-classes-beside-a-bound-method",
        ("func:pipeline._make.<locals>.C.OP",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'class:pipeline._make.<locals>.C', which all claim one definition, pipeline.py:12.",
        _OWN_DEFINITION,
    ),
    "closures-of-factory-classes-under-bound-methods": _refused_case(
        "closures-of-factory-classes-under-bound-methods",
        ("func:pipeline._make.<locals>.C.OP",),
        ("pipeline.py:6", "pipeline.py:6"),
        "They belong to 2 objects under the key 'class:pipeline._make.<locals>.C', which all claim one definition, pipeline.py:12.",
        _OWN_DEFINITION,
    ),
    "a-function-holding-a-module-of-its-own-name": _refused_case(
        "a-function-holding-a-module-of-its-own-name",
        ("func:pipeline.G", "module:pipeline.G"),
        ("no source line", "pipeline.py:9"),
        None,
        _RENAME,
    ),
    "a-module-and-a-class-of-one-name-with-no-source": _refused_case(
        "a-module-and-a-class-of-one-name-with-no-source",
        ("class:pipeline.Cfg", "module:pipeline.Cfg"),
        ("no source line", "no source line"),
        None,
        _RENAME,
    ),
    "a-closure-and-a-class-of-classes-defined-twice": _refused_case(
        "a-closure-and-a-class-of-classes-defined-twice",
        ("class:pipeline.Config.OP", "func:pipeline.Config.OP"),
        ("pipeline.py:4", "pipeline.py:15"),
        "They belong to 2 objects under the key 'class:pipeline.Config', defined at pipeline.py:9, pipeline.py:14.",
        _RENAME,
    ),
    "row23-closures-under-classes-made-by-type": _refused_case(
        "row23-closures-under-classes-made-by-type",
        ("func:pipeline.Cfg.OP",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'class:pipeline.Cfg', which have no source line.",
        _CLASS_STATEMENT,
    ),
    "row24-lru-cache-wrappers-of-one-function": _refused_case(
        "row24-lru-cache-wrappers-of-one-function",
        ("func:pipeline.g",),
        ("pipeline.py:5", "pipeline.py:5"),
        "The 2 objects claim one definition, pipeline.py:5.",
        _OWN_DEFINITION,
    ),
    "two-modules-with-files": _Case(
        _helper_source('str(A.LR) + ":" + str(B.LR)', _MODULES),
        ("module:config",),
        ("cfg_a.py:1", "cfg_b.py:1"),
        None,
        _NAME_EACH_MODULE,
        (("cfg_a.py", "LR = 1\n"), ("cfg_b.py", "LR = 2\n")),
    ),
    "a-module-in-a-cell": _Case(
        _helper_source(
            "str(G())", _LOAD_AS_CONFIG, 'G = _load("cfg_c.py").make(_load("cfg_d.py"))'
        ),
        ("module:config",),
        ("cfg_c.py:5", "cfg_d.py:1"),
        None,
        _NAME_EACH_MODULE,
        _MODULE_IN_A_CELL,
    ),
    "a-function-and-a-module-from-one-file": _Case(
        _ONE_FILE_TWICE_SOURCE,
        ("module:config",),
        ("cfg_e.py:1", "cfg_e.py:1"),
        None,
        _NAME_EACH_MODULE,
        _ONE_FILE_TWICE,
    ),
    "row1-second-definition-calls-the-first": _refused_case(
        "row1-second-definition-calls-the-first",
        ("func:pipeline._helper",),
        ("pipeline.py:3", "pipeline.py:8"),
        None,
        _RENAME,
    ),
    "one-file-loaded-as-two-modules": _Case(
        _helper_source(
            'str(A.LR) + ":" + str(B.LR)',
            _LOAD_AS_CONFIG,
            'A = _load("cfg_f.py")\nB = _load("cfg_f.py")\nB.LR = 2',
        ),
        ("module:config",),
        ("cfg_f.py:1", "cfg_f.py:1"),
        None,
        _NAME_EACH_MODULE,
        (("cfg_f.py", "LR = 1\n"),),
    ),
    "keys-of-different-names": _Case(
        _helper_source(
            'str(_FIRST.func(4.0)) + ":" + str(P(4.0))',
            """
            import functools
            import math

            class P:
                func = math.sqrt

            _FIRST = P
            P = functools.partial(math.floor)
            """,
        ),
        ("class:pipeline.P", "module:pipeline"),
        ("pipeline.py:6", "pipeline.py:13"),
        None,
        _RENAME,
    ),
    "a-closure-that-memoizes-itself-defined-twice": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(c())',
            """
            import functools

            def c(x=1):
                return x

            _FIRST = c

            def make():
                def solve(x=2):
                    return x if x <= 2 else memo(x - 1)

                memo = functools.lru_cache(maxsize=None)(solve)
                return solve

            c = make()
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:5", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "owners-under-two-keys": _Case(
        _helper_source(
            'str(_FIRST.OP()) + ":" + str(Config())',
            _FACTORY_CLOSURE,
            """
            class Config:
                OP = make(1)

            _FIRST = Config

            def Config(OP=make(2)):
                return OP()
            """,
        ),
        ("func:pipeline.Config.OP",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the keys 'class:pipeline.Config' and "
        + "'func:pipeline.Config', defined at pipeline.py:9, pipeline.py:14.",
        _RENAME,
    ),
    "factory-classes-under-keys-of-different-names": _Case(
        _helper_source(
            'str(X.OP(4.0)) + ":" + str(Y.OP(4.0))',
            """
            import functools
            import math

            def wrap(f):
                func = f

                def op(x):
                    return func(x)

                return op

            def _make(op):
                class C:
                    OP = op

                return C

            X = _make(wrap(math.sqrt))
            Y = _make(functools.partial(math.floor))
            """,
        ),
        ("class:pipeline._make.<locals>.C",),
        ("pipeline.py:15", "pipeline.py:15", "pipeline.py:15", "pipeline.py:9"),
        "The 2 objects claim one definition, pipeline.py:15.",
        _OWN_DEFINITION,
    ),
    "a-class-defined-twice-under-keys-of-different-names": _Case(
        _helper_source(
            'str(_FIRST.OP(4.0)) + ":" + str(Config.OP(4.0))',
            """
            import functools
            import math

            def wrap(f):
                func = f

                def op(x):
                    return func(x)

                return op

            class Config:
                OP = wrap(math.sqrt)

            _FIRST = Config

            class Config:
                OP = functools.partial(math.floor)
            """,
        ),
        ("class:pipeline.Config",),
        ("pipeline.py:14", "pipeline.py:19", "pipeline.py:19", "pipeline.py:9"),
        "They belong to 2 objects under the key 'class:pipeline.Config', defined at "
        + "pipeline.py:14, pipeline.py:19.",
        _RENAME,
    ),
    "closures-under-a-wrapper-and-its-function": _Case(
        _helper_source(
            "str(c())",
            _FACTORY_CLOSURE,
            """
            def deco(f):
                def wrapper(fn=make(2)):
                    return f(fn)

                return wrapper

            @deco
            def c(fn=make(1)):
                return fn()
            """,
        ),
        ("func:pipeline.c.fn",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'func:pipeline.c', defined at pipeline.py:10, "
        + "pipeline.py:15.",
        _WRAPS,
    ),
    "classes-defined-twice-inside-a-function-defined-twice": _Case(
        _helper_source(
            'str(_OLD_F()) + ":" + str(f()[0].OP(4.0)) + ":" + str(_FIRST.OP(4.0)) + ":" + '
            + "str(_SECOND.OP(4.0))",
            """
            import functools
            import math

            def wrap(f):
                func = f

                def op(x):
                    return func(x)

                return op

            def f():
                return 1

            _OLD_F = f

            def f():
                class Inner:
                    OP = wrap(math.sqrt)

                first = Inner

                class Inner:
                    OP = functools.partial(math.floor)

                return first, Inner

            _FIRST, _SECOND = f()
            """,
        ),
        ("class:pipeline.f.<locals>.Inner",),
        ("pipeline.py:20", "pipeline.py:25", "pipeline.py:25", "pipeline.py:9"),
        "They belong to 2 objects under the key 'class:pipeline.f.<locals>.Inner', defined at "
        + "pipeline.py:20, pipeline.py:25.",
        _RENAME,
    ),
    "classes-of-one-name-defined-twice-inside-a-function-defined-twice": _Case(
        _helper_source(
            'str(_OLD_F()) + ":" + str(f()[0].S) + ":" + str(_FIRST.S) + ":" + str(_SECOND.S)',
            """
            def f():
                return 1

            _OLD_F = f

            def f():
                class Inner:
                    S = 1

                first = Inner

                class Inner:
                    S = 2

                return first, Inner

            _FIRST, _SECOND = f()
            """,
        ),
        ("class:pipeline.f.<locals>.Inner",),
        ("pipeline.py:9", "pipeline.py:14"),
        None,
        _RENAME,
    ),
    "classes-defined-twice-inside-a-class-defined-twice": _Case(
        _helper_source(
            'str(_OLD.SCALE) + ":" + str(Config.K) + ":" + str(_FIRST.OP(4.0)) + ":" + '
            + "str(_SECOND.OP(4.0))",
            """
            import functools
            import math

            def wrap(f):
                func = f

                def op(x):
                    return func(x)

                return op

            class Config:
                SCALE = 1

            _OLD = Config

            class Config:
                K = 3

                class Inner:
                    OP = wrap(math.sqrt)

                FIRST_INNER = Inner

                class Inner:
                    OP = functools.partial(math.floor)

            _FIRST = Config.FIRST_INNER
            _SECOND = Config.Inner
            """,
        ),
        ("class:pipeline.Config.Inner",),
        ("pipeline.py:22", "pipeline.py:27", "pipeline.py:27", "pipeline.py:9"),
        "They belong to 2 objects under the key 'class:pipeline.Config.Inner', defined at "
        + "pipeline.py:22, pipeline.py:27.",
        _RENAME,
    ),
    "a-class-defined-three-times-whose-second-is-reached-through-its-member": _Case(
        _helper_source(
            'str(_V1.B(4.0)) + ":" + str(_V2B.func(4.0)) + ":" + str(_V3.B(4.0))',
            """
            import functools
            import math

            def wrap(f):
                func = f

                def op(x):
                    return func(x)

                return op

            class A:
                B = functools.partial(math.floor)

            _V1 = A

            class A:
                class B:
                    func = math.sqrt

            _V2B = A.B

            class A:
                B = wrap(math.ceil)

            _V3 = A
            """,
        ),
        ("class:pipeline.A",),
        ("pipeline.py:14", "pipeline.py:14", "pipeline.py:20", "pipeline.py:25", "pipeline.py:9"),
        "They belong to 2 objects under the key 'class:pipeline.A', defined at pipeline.py:14, "
        + "pipeline.py:25.",
        _RENAME,
    ),
    "classes-defined-twice-inside-a-class-defined-twice-each": _Case(
        _helper_source(
            'str(_FIRST.Inner.OP()) + ":" + str(Outer.Inner.OP())',
            _FACTORY_CLOSURE,
            """
            class Outer:
                class Inner:
                    OP = make(1)

            _FIRST = Outer

            class Outer:
                class Inner:
                    OP = make(2)
            """,
        ),
        ("func:pipeline.Outer.Inner.OP",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'class:pipeline.Outer', defined at pipeline.py:9, "
        + "pipeline.py:15.",
        _RENAME,
    ),
    "classes-defined-twice-inside-a-function-each-definition-reaching-one-through-a-global": _Case(
        _helper_source(
            'str(_OLD_F()()) + ":" + str(f()[2]())',
            """
            def first():
                return _FIRST.S

            def second():
                return _SECOND.S

            def f():
                return first

            _OLD_F = f

            def f():
                class Inner:
                    S = 1

                kept = Inner

                class Inner:
                    S = 2

                return kept, Inner, second

            _FIRST, _SECOND, _ = f()
            """,
        ),
        ("class:pipeline.f.<locals>.Inner",),
        ("pipeline.py:15", "pipeline.py:20"),
        None,
        _RENAME,
    ),
    "classes-defined-twice-inside-a-class-that-a-second-definition-holds": _Case(
        _helper_source(
            'str(_A.S) + ":" + str(_B.S) + ":" + str(Config.PREV)',
            """
            class Config:
                class Inner:
                    S = 1

                FIRST_INNER = Inner

                class Inner:
                    S = 2

            _A = Config.FIRST_INNER
            _B = Config.Inner
            _OLD = Config

            class Config:
                PREV = _OLD
            """,
        ),
        ("class:pipeline.Config.Inner",),
        ("pipeline.py:4", "pipeline.py:9"),
        None,
        _RENAME,
    ),
    "an-owner-that-made-two-differing-closures": _Case(
        _helper_source(
            'str(_FIRST.Inner.OP()) + ":" + str(Outer.FIRST_INNER.OP()) + ":" + str(Outer.Inner.OP())',
            """
            def make(value):
                def op():
                    return value

                return op

            class Outer:
                class Inner:
                    OP = make(1)

            _FIRST = Outer

            class Outer:
                class Inner:
                    OP = make(2)

                FIRST_INNER = Inner

                class Inner:
                    OP = make(3)
            """,
        ),
        ("func:pipeline.Outer.Inner.OP",),
        ("pipeline.py:4", "pipeline.py:4", "pipeline.py:4"),
        "They belong to 3 objects under the key 'class:pipeline.Outer.Inner', defined at pipeline.py:10, pipeline.py:16, pipeline.py:21.",
        _RENAME,
    ),
    "a-wraps-wrapper-reached-through-a-bound-method": _Case(
        _helper_source(
            "str(M())",
            """
            def make(value):
                def op():
                    return value

                return op

            import functools
            import types

            def deco(f):
                @functools.wraps(f)
                def wrapper(self, fn=make(2)):
                    return f(self, fn)

                return wrapper

            @deco
            def c(self, fn=make(1)):
                return fn()

            M = types.MethodType(c, 0)
            """,
        ),
        ("func:pipeline.c.fn",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'func:pipeline.c', defined at pipeline.py:13, pipeline.py:19.",
        _METHOD_WRAPPER,
    ),
    "a-wraps-wrapper-with-scalar-defaults-reached-through-a-bound-method": _Case(
        _helper_source(
            "str(M())",
            """
            import functools
            import types

            def deco(f):
                @functools.wraps(f)
                def wrapper(self, x=3):
                    return f(self) + x

                return wrapper

            @deco
            def c(self, x=1):
                return x

            M = types.MethodType(c, 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:7", "pipeline.py:13"),
        None,
        _METHOD_WRAPPER,
    ),
    "a-wraps-decorated-classmethod": _Case(
        _helper_source(
            "str(B())",
            """
            def make(value):
                def op():
                    return value

                return op

            import functools
            import types

            def deco(f):
                @functools.wraps(f)
                def wrapper(self, fn=make(2)):
                    return f(self, fn)

                return wrapper

            class Config:
                @classmethod
                @deco
                def build(cls, fn=make(1)):
                    return fn()

            B = Config.build
            """,
        ),
        ("func:pipeline.Config.build.fn",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'func:pipeline.Config.build', defined at pipeline.py:13, pipeline.py:20.",
        _METHOD_WRAPPER,
    ),
    "a-factory-defined-twice-whose-first-is-called-twice": _Case(
        _helper_source(
            "str(A.S) + str(B.S) + str(D.S) + str(_OLD_MAKE(0).S) + str(_make(0).S)",
            """
            def _make(v):
                class C:
                    S = v

                return C

            A = _make(1)
            B = _make(2)
            _OLD_MAKE = _make

            def _make(v):
                class C:
                    S = v

                return C

            D = _make(3)
            """,
        ),
        ("class:pipeline._make.<locals>.C",),
        ("pipeline.py:4", "pipeline.py:4", "pipeline.py:14"),
        None,
        _RENAME,
    ),
    "a-wrapper-without-wraps-over-a-function-defined-twice": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(c())',
            """
            def deco(f):
                def wrapper(x=3):
                    return f() + x

                return wrapper

            def c(x=1):
                return x

            _FIRST = c

            @deco
            def c(x=2):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:4", "pipeline.py:9", "pipeline.py:14"),
        None,
        _WRAPS,
    ),
    "closures-under-a-wrapper-without-wraps-over-a-function-defined-twice": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(c())',
            """
            def make(value):
                def op():
                    return value

                return op

            def deco(f):
                def wrapper(fn=make(3)):
                    return f(fn)

                return wrapper

            def c(fn=make(1)):
                return fn()

            _FIRST = c

            @deco
            def c(fn=make(2)):
                return fn()
            """,
        ),
        ("func:pipeline.c.fn",),
        ("pipeline.py:4", "pipeline.py:4", "pipeline.py:4"),
        "They belong to 3 objects under the key 'func:pipeline.c', defined at pipeline.py:10, pipeline.py:15, pipeline.py:20.",
        _WRAPS,
    ),
    "a-callback-in-a-closure-cell-under-its-own-name": _Case(
        _helper_source(
            "str(c())",
            """
            def make(value):
                def op():
                    return value

                return op

            import functools

            def c(fn=make(1)):
                return fn()

            _FIRST = c

            def _second(cb):
                def c(fn=make(2)):
                    return cb() + fn()

                return c

            c = _second(_FIRST)
            """,
        ),
        ("func:pipeline.c.fn",),
        ("pipeline.py:4", "pipeline.py:4"),
        "They belong to 2 objects under the key 'func:pipeline.c', defined at pipeline.py:11, pipeline.py:17.",
        _WRAPS,
    ),
    "a-wrapper-without-wraps-holding-its-function-in-a-default": _Case(
        _helper_source(
            "str(c())",
            """
            def deco(f):
                def wrapper(x=2, f=f):
                    return f(x)

                return wrapper

            @deco
            def c(x=1):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:4", "pipeline.py:9"),
        None,
        _WRAPS,
    ),
    "a-wrapper-without-wraps-holding-its-function-in-a-partial": _Case(
        _helper_source(
            "str(c())",
            """
            import functools

            def deco(f):
                p = functools.partial(f)

                def wrapper(x=2):
                    return p(x)

                return wrapper

            @deco
            def c(x=1):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:8", "pipeline.py:13"),
        None,
        _WRAPS,
    ),
    "a-second-definition-holding-the-first-in-a-default": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(_helper())',
            """
            def _helper(x=1):
                return x

            _FIRST = _helper

            def _helper(x=2, f=_FIRST):
                return f(x)
            """,
        ),
        ("func:pipeline._helper",),
        ("pipeline.py:3", "pipeline.py:8"),
        None,
        _WRAPS,
    ),
    "a-second-definition-made-by-a-factory-holding-the-first-in-a-cell": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(_helper())',
            """
            def _helper(x=1):
                return x

            _FIRST = _helper

            def mk(f):
                def _helper(x=2):
                    return f(x)

                return _helper

            _helper = mk(_FIRST)
            """,
        ),
        ("func:pipeline._helper",),
        ("pipeline.py:3", "pipeline.py:9"),
        None,
        _WRAPS,
    ),
    "a-wraps-wrapper-reached-through-a-method-that-calls-its-wrapped-attribute": _Case(
        _helper_source(
            "str(M())",
            """
            import functools
            import types

            def deco(f):
                @functools.wraps(f)
                def wrapper(self, x=3):
                    return wrapper.__wrapped__(self) + x

                return wrapper

            @deco
            def c(self, x=1):
                return x

            M = types.MethodType(c, 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:7", "pipeline.py:13"),
        None,
        _METHOD_WRAPPER,
    ),
    "a-module-level-wraps-wrapper-reached-through-a-method-that-reads-a-global": _Case(
        _helper_source(
            "str(M())",
            """
            import functools
            import types

            def _impl(self, x=1):
                return x

            @functools.wraps(_impl)
            def _wrapper(self, x=3):
                return _impl(self) + x

            M = types.MethodType(_wrapper, 0)
            """,
        ),
        ("func:pipeline._impl",),
        ("pipeline.py:6", "pipeline.py:9"),
        None,
        _METHOD_WRAPPER,
    ),
    "a-wrapper-without-wraps-holding-an-lru-cache-of-a-closure-that-holds-its-function": _Case(
        _helper_source(
            "str(c())",
            """
            import functools

            def deco(f):
                def g(y=5):
                    return f() + y

                cached = functools.lru_cache(maxsize=2)(g)

                def wrapper(x=2):
                    return cached() + x

                return wrapper

            @deco
            def c(x=1):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:11", "pipeline.py:16"),
        None,
        _WRAPS,
    ),
    "a-wrapper-without-wraps-calling-its-function-through-an-inner-closure": _Case(
        _helper_source(
            "str(c())",
            """
            import functools

            def deco(f):
                def call():
                    return f()

                def wrapper(x=2):
                    return call() + x

                return wrapper

            @deco
            def c(x=1):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:9", "pipeline.py:14"),
        None,
        _WRAPS,
    ),
    "a-wrapper-without-wraps-bound-as-a-method-under-its-functions-name": _Case(
        _helper_source(
            "str(c())",
            """
            import types

            def deco(f):
                def wrapper(self, x=3):
                    return f(self) + x

                return wrapper

            def c(self, x=1):
                return x

            c = types.MethodType(deco(c), 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-module-function-holding-the-other-modules-function-in-a-cell": _Case(
        _FUNCTION_OF_ANOTHER_MODULE_SOURCE,
        ("module:config",),
        ("cfg_x.py:4", "cfg_y.py:5"),
        None,
        _NAME_EACH_MODULE,
        (
            _CFG_X,
            (
                "cfg_y.py",
                "LR = 2\n\n\ndef make(prev):\n    def get():\n        return LR + prev()\n\n"
                + "    return get\n",
            ),
        ),
    ),
    "a-module-function-holding-the-other-modules-function-through-an-inner-closure": _Case(
        _FUNCTION_OF_ANOTHER_MODULE_SOURCE,
        ("module:config",),
        ("cfg_x.py:4", "cfg_y.py:8"),
        None,
        _NAME_EACH_MODULE,
        (
            _CFG_X,
            (
                "cfg_y.py",
                "LR = 2\n\n\ndef make(prev):\n    def call():\n        return prev()\n\n"
                + "    def get():\n        return LR + call()\n\n    return get\n",
            ),
        ),
    ),
    "two-functions-of-one-file-loaded-twice-reading-their-module-global": _Case(
        _helper_source(
            'str(A.get()) + ":" + str(B.get())',
            _LOAD_AS_CONFIG,
            'A = _load("cfg_x.py")\nB = _load("cfg_x.py")\nB.LR = 2',
        ),
        ("module:config",),
        ("cfg_x.py:4", "cfg_x.py:4"),
        None,
        _NAME_EACH_MODULE,
        (_CFG_X,),
    ),
    "a-method-wrapper-with-an-equal-value-beside-a-name-defined-twice": _Case(
        _helper_source(
            'str(_FIRST(0)) + ":" + str(M()) + ":" + str(c(0))',
            """
            import functools
            import types

            def deco(f):
                @functools.wraps(f)
                def wrapper(self, x=1):
                    return wrapper.__wrapped__(self) + x

                return wrapper

            def c(self, x=1):
                return x

            _FIRST = c
            M = types.MethodType(deco(_FIRST), 0)

            def c(self, x=2):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:7", "pipeline.py:13", "pipeline.py:19"),
        None,
        _RENAME,
    ),
    "a-method-wrapper-holding-an-equal-function-in-a-cell-beside-a-name-defined-twice": _Case(
        _helper_source(
            'str(_FIRST(0)) + ":" + str(M()) + ":" + str(c(0))',
            """
            import functools
            import types

            def deco(f):
                @functools.wraps(f)
                def wrapper(self, x=1):
                    return f(self) + x

                return wrapper

            def c(self, x=1):
                return x

            _FIRST = c
            M = types.MethodType(deco(_FIRST), 0)

            def c(self, x=2):
                return x
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:7", "pipeline.py:13", "pipeline.py:19"),
        None,
        _RENAME,
    ),
    "a-wrapper-without-wraps-with-an-equal-value-beside-a-name-defined-twice": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(c())',
            """
            def deco(f):
                def wrapper(x=1):
                    return f() + x

                return wrapper

            def c(x=1):
                return x

            _FIRST = c

            def c(x=2):
                return x

            _SECOND = c
            c = deco(_FIRST)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:4", "pipeline.py:9", "pipeline.py:14"),
        None,
        _RENAME,
    ),
    "a-module-function-holding-a-class-of-the-modules-name": _Case(
        _helper_source(
            "str(G())",
            _LOAD_AS_PIPELINE_CFG,
            'class Cfg:\n    LR = 2\n\nG = _load("cfg_m.py").make(Cfg)',
        ),
        ("class:pipeline.Cfg", "module:pipeline.Cfg"),
        ("cfg_m.py:5", "pipeline.py:16"),
        None,
        _RENAME,
        (
            (
                "cfg_m.py",
                "LR = 1\n\n\ndef make(c):\n    def get():\n        return LR + c.LR\n\n"
                + "    return get\n",
            ),
        ),
    ),
    "a-class-made-without-a-class-statement-beside-a-closure-under-its-name": _Case(
        _helper_source(
            'str(A.value) + ":" + str(Cfg())',
            """
            def make(value):
                def get():
                    return value

                return get

            A = type("Cfg", (), {"value": 1})
            Cfg = make(2)
            """,
        ),
        ("class:pipeline.Cfg", "func:pipeline.Cfg"),
        ("no source line", "pipeline.py:4"),
        None,
        _RENAME,
    ),
    "lru-cache-wrappers-of-two-equal-functions-beside-one-of-no-function": _Case(
        _helper_source(
            'str(_FIRST()) + ":" + str(_SECOND()) + ":" + str(_helper())',
            """
            import functools

            @functools.lru_cache(maxsize=1)
            def _helper():
                return 1

            _FIRST = _helper

            @functools.lru_cache(maxsize=1)
            def _helper():
                return 2

            _SECOND = _helper

            @functools.lru_cache(maxsize=2)
            def _helper():
                return 3

            del _helper.__wrapped__
            """,
        ),
        ("func:pipeline._helper",),
        ("pipeline.py:5", "pipeline.py:11", "no source line"),
        None,
        _STAGE_PARAMS_ONLY,
    ),
    "a-second-definition-holding-the-first-in-a-default-reached-through-a-method": _Case(
        _helper_source(
            'str(_FIRST(0)) + ":" + str(M())',
            """
            import types

            def c(self, x=1):
                return x

            _FIRST = c

            def c(self, x=2, cb=_FIRST):
                return x + cb(self)

            M = types.MethodType(c, 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "a-second-definition-holding-the-first-in-a-default-through-a-method-on-a-class": _Case(
        _helper_source(
            'str(_FIRST(0)) + ":" + str(Holder.M())',
            """
            import types

            def c(self, x=1):
                return x

            _FIRST = c

            def c(self, x=2, cb=_FIRST):
                return x + cb(self)

            class Holder:
                M = types.MethodType(c, 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "a-wrapper-without-wraps-bound-as-a-method-under-its-functions-name-beside-a-global": _Case(
        _helper_source(
            'str(_FIRST(0)) + ":" + str(c())',
            """
            import types

            def deco(f):
                def wrapper(self, x=3):
                    return f(self) + x

                return wrapper

            def c(self, x=1):
                return x

            _FIRST = c
            c = types.MethodType(deco(c), 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-class-made-without-a-class-statement-beside-a-class-statement-of-its-name": _Case(
        _helper_source(
            'str(A.value) + ":" + str(Cfg.value)',
            """
            A = type("Cfg", (), {"value": 1})

            class Cfg:
                value = 2
            """,
        ),
        ("class:pipeline.Cfg",),
        ("no source line", "pipeline.py:5"),
        None,
        _RENAME,
    ),
    "two-lru-cache-wrappers-of-one-function-one-of-no-function": _Case(
        _helper_source(
            'str(F()) + ":" + str(G())',
            """
            import functools

            def _helper():
                return 1

            F = functools.lru_cache(maxsize=1)(_helper)
            G = functools.lru_cache(maxsize=2)(_helper)
            del G.__wrapped__
            """,
        ),
        ("func:pipeline._helper",),
        ("no source line", "pipeline.py:5"),
        None,
        _STAGE_PARAMS_ONLY,
    ),
    "two-lru-cache-wrappers-one-factory-made-one-of-no-function": _Case(
        _helper_source(
            'str(F()) + ":" + str(G())',
            """
            import functools

            def _helper():
                return 1

            def make(size):
                return functools.lru_cache(maxsize=size)(_helper)

            F = make(1)
            G = make(2)
            del G.__wrapped__
            """,
        ),
        ("func:pipeline._helper",),
        ("no source line", "pipeline.py:5"),
        None,
        _STAGE_PARAMS_ONLY,
    ),
    "a-wrapper-without-wraps-reached-through-a-global-and-as-a-bound-method": _Case(
        _helper_source(
            'str(c(0)) + ":" + str(_FIRST(0)) + ":" + str(M())',
            """
            import types

            def deco(f):
                def wrapper(self, x=3):
                    return f(self) + x

                return wrapper

            def c(self, x=1):
                return x

            _FIRST = c
            c = deco(c)
            M = types.MethodType(c, 0)
            """,
        ),
        ("func:pipeline.c",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-logger-default-beside-a-scalar-default": _refused_case(
        "a-logger-default-beside-a-scalar-default",
        ("func:pipeline._helper",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "a-pipeline-input-default-beside-a-scalar-default": _refused_case(
        "a-pipeline-input-default-beside-a-scalar-default",
        ("func:pipeline._helper",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-logger-class-constant-beside-a-scalar-constant": _refused_case(
        "a-logger-class-constant-beside-a-scalar-constant",
        ("class:pipeline.Config",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "a-literal-tuple-default-beside-a-logger-default": _refused_case(
        "a-literal-tuple-default-beside-a-logger-default",
        ("func:pipeline._helper",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "a-literal-tuple-default-beside-a-pipeline-input-default": _refused_case(
        "a-literal-tuple-default-beside-a-pipeline-input-default",
        ("func:pipeline._helper",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-pipeline-input-default-beside-a-logger-default": _refused_case(
        "a-pipeline-input-default-beside-a-logger-default",
        ("func:pipeline._helper",),
        ("pipeline.py:7", "pipeline.py:12"),
        None,
        _RENAME,
    ),
    "a-function-default-beside-a-scalar-default": _refused_case(
        "a-function-default-beside-a-scalar-default",
        ("func:pipeline._helper",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-module-default-beside-a-scalar-default": _refused_case(
        "a-module-default-beside-a-scalar-default",
        ("func:pipeline._helper",),
        ("pipeline.py:5", "pipeline.py:10"),
        None,
        _RENAME,
    ),
    "a-function-class-attribute-beside-a-scalar-class-attribute": _refused_case(
        "a-function-class-attribute-beside-a-scalar-class-attribute",
        ("class:pipeline.Cfg",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-function-default-beside-a-library-function-default": _refused_case(
        "a-function-default-beside-a-library-function-default",
        ("func:pipeline._helper",),
        ("pipeline.py:8", "pipeline.py:13"),
        None,
        _RENAME,
    ),
    "a-partial-default-beside-a-scalar-default": _refused_case(
        "a-partial-default-beside-a-scalar-default",
        ("func:pipeline._helper",),
        ("pipeline.py:8", "pipeline.py:13"),
        None,
        _RENAME,
    ),
    "a-dataclass-factory-beside-a-dataclass-default": _refused_case(
        "a-dataclass-factory-beside-a-dataclass-default",
        ("class:pipeline.Cfg",),
        ("pipeline.py:5", "pipeline.py:11"),
        None,
        _RENAME,
    ),
    "a-wrapped-instance-beside-a-wrapped-function": _refused_case(
        "a-wrapped-instance-beside-a-wrapped-function",
        ("func:pipeline.Cfg.run.<wrapper>",),
        ("pipeline.py:11", "pipeline.py:19"),
        "They belong to 2 objects under the key 'class:pipeline.Cfg', defined at pipeline.py:10, "
        + "pipeline.py:18.",
        _RENAME,
    ),
    "a-library-module-default-beside-another-library-module-default": _refused_case(
        "a-library-module-default-beside-another-library-module-default",
        ("func:pipeline._helper",),
        ("pipeline.py:6", "pipeline.py:11"),
        None,
        _RENAME,
    ),
}


def _renamed(case: _Case, names: dict[str, str]) -> _Case:
    """`case` with its globals renamed by `names`, so that the walk reaches its objects in
    another order."""
    pattern = r"\b(" + "|".join(re.escape(name) for name in names) + r")\b"
    return case._replace(source=re.sub(pattern, lambda found: names[found[1]], case.source))


_CASES = _TABLE_CASES | {
    "row10-factory-class-methods-reached-in-another-order": _renamed(
        _TABLE_CASES["row10-factory-class-methods"], {"A": "Z", "B": "Y"}
    ),
    "a-closure-and-a-class-of-classes-defined-twice-reached-in-another-order": _renamed(
        _TABLE_CASES["a-closure-and-a-class-of-classes-defined-twice"],
        {"_FIRST": "Z_FIRST", "_SECOND_OP": "A_SECOND"},
    ),
}


def _helper_refusal_parts(message: str) -> tuple[tuple[str, ...], list[str], str | None, str]:
    """The keys a shared-key refusal's header names, each object's definition, sorted, its note
    line or None, and its fix line."""
    head, *lines = message.removeprefix(_STAGE_FAILED).splitlines()
    keys = tuple(re.findall(r"'([^']*)'", head.partition(" differ in entry ")[0]))
    definitions = sorted(line[2:].partition(": ")[0] for line in lines if line.startswith("- "))
    note = next((line for line in lines if line.startswith((_OWNERS, "The "))), None)
    fix = next(line for line in lines if line.startswith("Fix: "))
    return keys, definitions, note, f"{fix}\n"


def _helper_reach_order_free(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build each shared-key refusal a second time, from its objects and the reached nodes in
    reverse order, and fail unless both texts are equal."""
    build = fingerprint._shared_key_message

    def built(entry: str, holders: list[typing.Any], reached: typing.Any) -> str:
        text = build(entry, holders, reached)
        assert build(entry, holders[::-1], fingerprint._Reached(reached.nodes[::-1])) == text
        return text

    monkeypatch.setattr(fingerprint, "_shared_key_message", built)


@pytest.mark.parametrize("case", _CASES.values(), ids=_CASES.keys())
def test_each_case_of_the_refusal_names_its_keys_definitions_and_fix(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _Case
) -> None:
    """Each row of the case table: the header names only the keys its entry is written under,
    each object is listed at its definition, the note and the fix are the row's, and the text is
    the same whatever order the walk reached the objects in."""
    _helper_write_files(same_stat_project, monkeypatch, case.files)
    _helper_reach_order_free(monkeypatch)

    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, case.source)

    keys, definitions, note, fix = _helper_refusal_parts(str(raised.value))
    assert keys == case.keys, raised.value
    assert definitions == sorted(case.definitions), raised.value
    assert note == case.note, raised.value
    assert fix == case.fix, raised.value


@pytest.mark.parametrize("case", _CASES.values(), ids=_CASES.keys())
def test_each_case_of_the_refusal_is_a_warning_under_unsafe_fingerprinting(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: _Case,
) -> None:
    """Building each row's error raises nothing of its own, so `core.unsafe_fingerprinting`
    turns the refusal into a warning and the stage is fingerprinted."""
    _helper_write_files(same_stat_project, monkeypatch, case.files)
    monkeypatch.setenv("PIVOT_UNSAFE_FINGERPRINTING", "1")

    with caplog.at_level(logging.WARNING):
        _helper_fingerprint(same_stat_project, monkeypatch, case.source)

    assert any("differ in entry" in record.getMessage() for record in caplog.records), caplog.text


class _Fixed(typing.NamedTuple):
    """A row's fixture with the fix its error gives applied, and nothing else: `fix` is the error's
    fix line, each edit replaces text found once in the row's source, and `entries` are the value
    entries of the objects, which the fixed stage's manifest holds under keys of their own. A row
    of two causes is refused again once its first fix is applied, with the fix of `then`, which
    then holds the entries."""

    fix: str
    edits: tuple[tuple[str, str], ...]
    entries: tuple[str, ...] = ()
    then: _Fixed | None = None


def _factory_copy(factory: str, use: str, name: str) -> tuple[str, str]:
    """The edit that defines a copy of `factory` (a definition as written) under `name` before
    `use` and makes `use` call it, so that the object `use` makes has a definition of its own."""
    old = factory.partition("def ")[2].partition("(")[0]
    copy = factory.replace(f"def {old}(", f"def {name}(", 1)
    return use, f"{copy}\n\n{use.replace(f'{old}(', f'{name}(', 1)}"


def _wrapped(parameter: str) -> tuple[tuple[str, str], ...]:
    """The edits that apply `functools.wraps` to the wrapper `deco` makes of `parameter`."""
    return (
        (
            f"def deco({parameter}):\n    def wrapper(",
            f"import functools\n\ndef deco({parameter}):\n    @functools.wraps({parameter})\n"
            + "    def wrapper(",
        ),
    )


def _into_stage_params(read: str, field: str, value: int) -> tuple[tuple[str, str], ...]:
    """The edits that move the value the stage's return reads as `str(read)` into field `field`
    of its StageParams, `value` by default, so that the stage no longer reaches what `read`
    reads."""
    return (
        (
            "from pivot import Pipeline, stage",
            "from pivot import Pipeline, StageParams, stage\n\n\n"
            + f"class Values(StageParams):\n    {field}: int = {value}",
        ),
        ("def result() -> str:", "def result(params: Values = Values()) -> str:"),
        (f"str({read})", f"str(params.{field})"),
    )


_ROW10_FACTORY = """def _make(value):
    class C:
        def method(self, x=value):
            return x

    return C"""
_DATACLASS_FACTORY = """def _make(value):
    @dataclasses.dataclass
    class D:
        x: int = value

    return D"""
_CLOSURE_CLASS_FACTORY = """def _make(value):
    class C:
        OP = make(value)

    return C"""
_BOUND_CLASS_FACTORY = """def _make(value):
    class C:
        OP = types.MethodType(make(value), 0)

    return C"""
_HOLDER_CLASS_FACTORY = """def _make(op):
    class C:
        OP = op

    return C"""
_MODULE_NAME = (
    ("def _load(name):", 'def _load(name, module_name="config"):'),
    ('_ProjectSourceLoader("config", str(path))', "_ProjectSourceLoader(module_name, str(path))"),
    ('spec_from_file_location("config", path, ', "spec_from_file_location(module_name, path, "),
)

_FIXED = {
    "row1-defined-twice": _Fixed(
        _RENAME,
        (("def _helper(x=2):", "def _helper2(x=2):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
    "row10-factory-class-methods": _Fixed(
        _OWN_DEFINITION,
        (
            _factory_copy(_ROW10_FACTORY, "B = _make(2)", "_make_b"),
            _factory_copy(_ROW10_FACTORY, "C = _make(3)", "_make_c"),
        ),
        (
            "default:pipeline._make.<locals>.C.method.x",
            "default:pipeline._make_b.<locals>.C.method.x",
            "default:pipeline._make_c.<locals>.C.method.x",
        ),
    ),
    "row11-class-defined-twice": _Fixed(
        _RENAME,
        (
            ("class Config:\n    SCALE = 2", "class Config2:\n    SCALE = 2"),
            ("str(Config.SCALE)", "str(Config2.SCALE)"),
        ),
        ("const:pipeline.Config.SCALE", "const:pipeline.Config2.SCALE"),
    ),
    "row11-modules-with-no-file": _Fixed(
        _NAME_EACH_MODULE,
        (('B = types.ModuleType("config")', 'B = types.ModuleType("config2")'),),
        ("const:config.LR", "const:config2.LR"),
    ),
    "row11-modules-with-a-path-as-file": _Fixed(
        _NAME_EACH_MODULE,
        (('B = types.ModuleType("config")', 'B = types.ModuleType("config2")'),),
        ("const:config.LR", "const:config2.LR"),
    ),
    "row16-factory-dataclass": _Fixed(
        _OWN_DEFINITION,
        (_factory_copy(_DATACLASS_FACTORY, "B = _make(2)", "_make_b"),),
        ("default:pipeline._make.<locals>.D.x", "default:pipeline._make_b.<locals>.D.x"),
    ),
    "row17-bound-methods-of-a-class-defined-twice": _Fixed(
        _RENAME,
        (
            (
                "class Config:\n    @classmethod\n    def build(cls, x=2):",
                "class Config2:\n    @classmethod\n    def build(cls, x=2):",
            ),
            ("B2 = Config.build", "B2 = Config2.build"),
        ),
        ("default:pipeline.Config.build.x", "default:pipeline.Config2.build.x"),
    ),
    "row17-bound-methods-of-a-function-defined-twice": _Fixed(
        _RENAME,
        (
            ("def f(self, x=2):", "def f2(self, x=2):"),
            ("types.MethodType(f, 3)", "types.MethodType(f2, 3)"),
        ),
        ("default:pipeline.f.x", "default:pipeline.f2.x"),
    ),
    "row25-closures-held-by-a-class-defined-twice": _Fixed(
        _RENAME,
        (
            ("class Config:\n    OP = make(2)", "class Config2:\n    OP = make(2)"),
            ("str(Config.OP())", "str(Config2.OP())"),
        ),
        ("const:pipeline.Config.OP.value", "const:pipeline.Config2.OP.value"),
    ),
    "row26-wrapper-without-wraps": _Fixed(
        _WRAPS, _wrapped("f"), ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x")
    ),
    "row26-wrapper-over-an-lru-cache": _Fixed(
        _WRAPS, _wrapped("f"), ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x")
    ),
    "row26-class-decorator-without-wraps": _Fixed(
        _WRAPS, _wrapped("cls"), ("default:pipeline.C.x", "default:pipeline.C.<wrapper>.x")
    ),
    "row27-closures-held-by-a-function-defined-twice": _Fixed(
        _RENAME,
        (
            ("def _helper(fn=make(2)):", "def _helper2(fn=make(2)):"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("const:pipeline._helper.fn.value", "const:pipeline._helper2.fn.value"),
    ),
    "row27-closures-held-by-bound-methods-of-a-function-defined-twice": _Fixed(
        _RENAME,
        (
            ("def _helper(self, fn=make(2)):", "def _helper2(self, fn=make(2)):"),
            ("types.MethodType(_helper, 3)", "types.MethodType(_helper2, 3)"),
        ),
        ("const:pipeline._helper.fn.value", "const:pipeline._helper2.fn.value"),
    ),
    "row28-classes-made-without-a-class-statement": _Fixed(
        _CLASS_STATEMENT,
        (
            (
                'def _make(scale):\n    return type("Cfg", (), {"SCALE": scale})\n\n'
                + "A = _make(1)\nB = _make(2)",
                "class A:\n    SCALE = 1\n\nclass B:\n    SCALE = 2",
            ),
        ),
        ("const:pipeline.A.SCALE", "const:pipeline.B.SCALE"),
    ),
    "row29-lru-cache-defined-twice": _Fixed(
        _RENAME,
        (
            (
                "@functools.lru_cache(maxsize=2)\ndef _helper():",
                "@functools.lru_cache(maxsize=2)\ndef _helper2():",
            ),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("default:pipeline._helper.cache_parameters", "default:pipeline._helper2.cache_parameters"),
    ),
    "row29-lru-cache-wrappers-of-no-function": _Fixed(
        _STAGE_PARAMS_ONLY,
        _into_stage_params("_FIRST()", "first", 1),
        ("default:pipeline._helper.cache_parameters",),
    ),
    "closures-of-factory-classes-beside-a-bound-method": _Fixed(
        _OWN_DEFINITION,
        (_factory_copy(_CLOSURE_CLASS_FACTORY, "Y = _make(2)", "_make_b"),),
        (
            "const:pipeline._make.<locals>.C.OP.value",
            "const:pipeline._make_b.<locals>.C.OP.value",
        ),
    ),
    "closures-of-factory-classes-under-bound-methods": _Fixed(
        _OWN_DEFINITION,
        (_factory_copy(_BOUND_CLASS_FACTORY, "Y = _make(2)", "_make_b"),),
        (
            "const:pipeline._make.<locals>.C.OP.value",
            "const:pipeline._make_b.<locals>.C.OP.value",
        ),
    ),
    "a-function-holding-a-module-of-its-own-name": _Fixed(
        _RENAME,
        (('types.ModuleType("pipeline.G")', 'types.ModuleType("pipeline.G2")'),),
        ("const:pipeline.G.LR", "const:pipeline.G2.LR"),
    ),
    "a-module-and-a-class-of-one-name-with-no-source": _Fixed(
        _RENAME,
        (('types.ModuleType("pipeline.Cfg")', 'types.ModuleType("pipeline.Cfg2")'),),
        ("const:pipeline.Cfg.SCALE", "const:pipeline.Cfg2.SCALE"),
    ),
    "a-closure-and-a-class-of-classes-defined-twice": _Fixed(
        _RENAME,
        (
            ("class Config:\n    class OP:", "class Config2:\n    class OP:"),
            ("_SECOND_OP = Config.OP", "_SECOND_OP = Config2.OP"),
            ("str(Config)", "str(Config2)"),
        ),
        ("const:pipeline.Config.OP.value", "const:pipeline.Config2.OP.value"),
    ),
    "row23-closures-under-classes-made-by-type": _Fixed(
        _CLASS_STATEMENT,
        (
            (
                'A = type("Cfg", (), {"OP": make(1)})\nB = type("Cfg", (), {"OP": make(2)})',
                "class A:\n    OP = make(1)\n\nclass B:\n    OP = make(2)",
            ),
        ),
        ("const:pipeline.A.OP.value", "const:pipeline.B.OP.value"),
    ),
    "row24-lru-cache-wrappers-of-one-function": _Fixed(
        _OWN_DEFINITION,
        (
            (
                "h = functools.lru_cache(maxsize=2)(g)",
                "def g2():\n    return 1\n\nh = functools.lru_cache(maxsize=2)(g2)",
            ),
        ),
        ("default:pipeline.g.cache_parameters", "default:pipeline.g2.cache_parameters"),
    ),
    "two-modules-with-files": _Fixed(
        _NAME_EACH_MODULE,
        (
            ("def _load(name):", 'def _load(name, module_name="config"):'),
            (
                'spec_from_file_location("config", path)',
                "spec_from_file_location(module_name, path)",
            ),
            ('B = _load("cfg_b.py")', 'B = _load("cfg_b.py", "config_b")'),
        ),
        ("const:config.LR", "const:config_b.LR"),
    ),
    "a-module-in-a-cell": _Fixed(
        _NAME_EACH_MODULE,
        (*_MODULE_NAME, ('.make(_load("cfg_d.py"))', '.make(_load("cfg_d.py", "config_d"))')),
        ("const:config.LR", "const:config_d.LR"),
    ),
    "a-function-and-a-module-from-one-file": _Fixed(
        _NAME_EACH_MODULE,
        (*_MODULE_NAME, ('B = _load("cfg_e.py")', 'B = _load("cfg_e.py", "config_b")')),
        ("const:config.LR", "const:config_b.LR"),
    ),
    "row1-second-definition-calls-the-first": _Fixed(
        _RENAME,
        (("def _helper(x=2):", "def _helper2(x=2):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
    "one-file-loaded-as-two-modules": _Fixed(
        _NAME_EACH_MODULE,
        (*_MODULE_NAME, ('B = _load("cfg_f.py")', 'B = _load("cfg_f.py", "config_b")')),
        ("const:config.LR", "const:config_b.LR"),
    ),
    "keys-of-different-names": _Fixed(
        _RENAME,
        (
            ("P = functools.partial(math.floor)", "P2 = functools.partial(math.floor)"),
            ("str(P(4.0))", "str(P2(4.0))"),
        ),
        ("ext:pipeline.P.func", "ext:pipeline.P2.func"),
    ),
    "a-closure-that-memoizes-itself-defined-twice": _Fixed(
        _RENAME,
        (("c = make()", "c2 = make()"), ("str(c())", "str(c2())")),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "owners-under-two-keys": _Fixed(
        _RENAME,
        (
            ("def Config(OP=make(2)):", "def Config2(OP=make(2)):"),
            ("str(Config())", "str(Config2())"),
        ),
        ("const:pipeline.Config.OP.value", "const:pipeline.Config2.OP.value"),
    ),
    "factory-classes-under-keys-of-different-names": _Fixed(
        _OWN_DEFINITION,
        (
            _factory_copy(
                _HOLDER_CLASS_FACTORY, "Y = _make(functools.partial(math.floor))", "_make_b"
            ),
        ),
        ("ext:pipeline._make.<locals>.C.OP.func", "ext:pipeline._make_b.<locals>.C.OP.func"),
    ),
    "a-class-defined-twice-under-keys-of-different-names": _Fixed(
        _RENAME,
        (
            (
                "class Config:\n    OP = functools.partial(math.floor)",
                "class Config2:\n    OP = functools.partial(math.floor)",
            ),
            ("str(Config.OP(4.0))", "str(Config2.OP(4.0))"),
        ),
        ("ext:pipeline.Config.OP.func", "ext:pipeline.Config2.OP.func"),
    ),
    "closures-under-a-wrapper-and-its-function": _Fixed(
        _WRAPS, _wrapped("f"), ("const:pipeline.c.fn.value", "const:pipeline.c.<wrapper>.fn.value")
    ),
    "classes-defined-twice-inside-a-function-defined-twice": _Fixed(
        _RENAME,
        (
            (
                "    class Inner:\n        OP = functools.partial(math.floor)",
                "    class Inner2:\n        OP = functools.partial(math.floor)",
            ),
            ("return first, Inner\n", "return first, Inner2\n"),
        ),
        (
            "ext:pipeline.f.<locals>.Inner.OP.func",
            "ext:pipeline.f.<locals>.Inner2.OP.func",
        ),
    ),
    "classes-of-one-name-defined-twice-inside-a-function-defined-twice": _Fixed(
        _RENAME,
        (
            ("    class Inner:\n        S = 2", "    class Inner2:\n        S = 2"),
            ("return first, Inner\n", "return first, Inner2\n"),
        ),
        ("const:pipeline.f.<locals>.Inner.S", "const:pipeline.f.<locals>.Inner2.S"),
    ),
    "classes-defined-twice-inside-a-class-defined-twice": _Fixed(
        _RENAME,
        (
            (
                "    class Inner:\n        OP = functools.partial(math.floor)",
                "    class Inner2:\n        OP = functools.partial(math.floor)",
            ),
            ("_SECOND = Config.Inner\n", "_SECOND = Config.Inner2\n"),
        ),
        ("ext:pipeline.Config.Inner.OP.func", "ext:pipeline.Config.Inner2.OP.func"),
    ),
    "a-class-defined-three-times-whose-second-is-reached-through-its-member": _Fixed(
        _RENAME,
        (
            (
                "class A:\n    B = functools.partial(math.floor)\n\n_V1 = A\n",
                "class A1:\n    B = functools.partial(math.floor)\n\n_V1 = A1\n",
            ),
            (
                "class A:\n    B = wrap(math.ceil)\n\n_V3 = A\n",
                "class A3:\n    B = wrap(math.ceil)\n\n_V3 = A3\n",
            ),
        ),
        ("ext:pipeline.A1.B.func", "ext:pipeline.A.B.func", "ext:pipeline.A3.B.func"),
    ),
    "classes-defined-twice-inside-a-class-defined-twice-each": _Fixed(
        _RENAME,
        (
            (
                "class Outer:\n    class Inner:\n        OP = make(2)",
                "class Outer2:\n    class Inner:\n        OP = make(2)",
            ),
            ("str(Outer.Inner.OP())", "str(Outer2.Inner.OP())"),
        ),
        ("const:pipeline.Outer.Inner.OP.value", "const:pipeline.Outer2.Inner.OP.value"),
    ),
    "classes-defined-twice-inside-a-function-each-definition-reaching-one-through-a-global": _Fixed(
        _RENAME,
        (
            ("    class Inner:\n        S = 2", "    class Inner2:\n        S = 2"),
            ("return kept, Inner, second", "return kept, Inner2, second"),
        ),
        ("const:pipeline.f.<locals>.Inner.S", "const:pipeline.f.<locals>.Inner2.S"),
    ),
    "classes-defined-twice-inside-a-class-that-a-second-definition-holds": _Fixed(
        _RENAME,
        (
            ("    class Inner:\n        S = 2", "    class Inner2:\n        S = 2"),
            ("_B = Config.Inner\n", "_B = Config.Inner2\n"),
        ),
        ("const:pipeline.Config.Inner.S", "const:pipeline.Config.Inner2.S"),
    ),
    "an-owner-that-made-two-differing-closures": _Fixed(
        _RENAME,
        (
            (
                "    class Inner:\n        OP = make(2)\n\n    FIRST_INNER = Inner",
                "    class Inner2:\n        OP = make(2)\n\n    FIRST_INNER = Inner2",
            ),
            ("    class Inner:\n        OP = make(3)", "    class Inner3:\n        OP = make(3)"),
            ("str(Outer.Inner.OP())", "str(Outer.Inner3.OP())"),
        ),
        (
            "const:pipeline.Outer.Inner.OP.value",
            "const:pipeline.Outer.Inner2.OP.value",
            "const:pipeline.Outer.Inner3.OP.value",
        ),
    ),
    "a-wraps-wrapper-reached-through-a-bound-method": _Fixed(
        _METHOD_WRAPPER,
        (("M = types.MethodType(c, 0)\n", ""), ("str(M())", "str(c(0))")),
        ("const:pipeline.c.fn.value", "const:pipeline.c.<wrapper>.fn.value"),
    ),
    "a-wraps-wrapper-with-scalar-defaults-reached-through-a-bound-method": _Fixed(
        _METHOD_WRAPPER,
        (("M = types.MethodType(c, 0)\n", ""), ("str(M())", "str(c(0))")),
        ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x"),
    ),
    "a-wraps-decorated-classmethod": _Fixed(
        _METHOD_WRAPPER,
        (
            ("B = Config.build\n", 'B = Config.__dict__["build"].__func__\n'),
            ("str(B())", "str(B(Config))"),
        ),
        ("const:pipeline.Config.build.fn.value", "const:pipeline.B.<wrapper>.fn.value"),
    ),
    "a-factory-defined-twice-whose-first-is-called-twice": _Fixed(
        _RENAME,
        (
            (
                "    class C:\n        S = v\n\n    return C\n\nD = _make(3)",
                "    class C2:\n        S = v\n\n    return C2\n\nD = _make(3)",
            ),
        ),
        then=_Fixed(
            _OWN_DEFINITION,
            (
                (
                    "B = _make(2)",
                    "def _make_b(v):\n    class C:\n        S = v\n\n    return C\n\nB = _make_b(2)",
                ),
            ),
            (
                "const:pipeline._make.<locals>.C.S",
                "const:pipeline._make_b.<locals>.C.S",
                "const:pipeline._make.<locals>.C2.S",
            ),
        ),
    ),
    "a-wrapper-without-wraps-over-a-function-defined-twice": _Fixed(
        _WRAPS,
        _wrapped("f"),
        then=_Fixed(
            _RENAME,
            (("@deco\ndef c(x=2):", "@deco\ndef c2(x=2):"), ("str(c())", "str(c2())")),
            ("default:pipeline.c.x", "default:pipeline.c2.x", "default:pipeline.c2.<wrapper>.x"),
        ),
    ),
    "closures-under-a-wrapper-without-wraps-over-a-function-defined-twice": _Fixed(
        _WRAPS,
        _wrapped("f"),
        then=_Fixed(
            _RENAME,
            (
                ("@deco\ndef c(fn=make(2)):", "@deco\ndef c2(fn=make(2)):"),
                ("str(c())", "str(c2())"),
            ),
            (
                "const:pipeline.c.fn.value",
                "const:pipeline.c2.fn.value",
                "const:pipeline.c2.<wrapper>.fn.value",
            ),
        ),
    ),
    "a-callback-in-a-closure-cell-under-its-own-name": _Fixed(
        _WRAPS,
        (
            (
                "def _second(cb):\n    def c(",
                "def _second(cb):\n    @functools.wraps(cb)\n    def c(",
            ),
        ),
        ("const:pipeline.c.fn.value", "const:pipeline.c.<wrapper>.fn.value"),
    ),
    "a-wrapper-without-wraps-holding-its-function-in-a-default": _Fixed(
        _WRAPS, _wrapped("f"), ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x")
    ),
    "a-wrapper-without-wraps-holding-its-function-in-a-partial": _Fixed(
        _WRAPS,
        (("    def wrapper(x=2):", "    @functools.wraps(f)\n    def wrapper(x=2):"),),
        ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x"),
    ),
    "a-second-definition-holding-the-first-in-a-default": _Fixed(
        _WRAPS,
        (
            (
                "def _helper(x=2, f=_FIRST):",
                "import functools\n\n@functools.wraps(_FIRST)\ndef _helper(x=2, f=_FIRST):",
            ),
        ),
        ("default:pipeline._helper.x", "default:pipeline._helper.<wrapper>.x"),
    ),
    "a-second-definition-made-by-a-factory-holding-the-first-in-a-cell": _Fixed(
        _WRAPS,
        (
            (
                "def mk(f):\n    def _helper(",
                "import functools\n\ndef mk(f):\n    @functools.wraps(f)\n    def _helper(",
            ),
        ),
        ("default:pipeline._helper.x", "default:pipeline._helper.<wrapper>.x"),
    ),
    "a-wraps-wrapper-reached-through-a-method-that-calls-its-wrapped-attribute": _Fixed(
        _METHOD_WRAPPER,
        (("M = types.MethodType(c, 0)\n", ""), ("str(M())", "str(c(0))")),
        ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x"),
    ),
    "a-module-level-wraps-wrapper-reached-through-a-method-that-reads-a-global": _Fixed(
        _METHOD_WRAPPER,
        (("M = types.MethodType(_wrapper, 0)\n", ""), ("str(M())", "str(_wrapper(0))")),
        ("default:pipeline._impl.x", "default:pipeline._wrapper.<wrapper>.x"),
    ),
    "a-wrapper-without-wraps-holding-an-lru-cache-of-a-closure-that-holds-its-function": _Fixed(
        _WRAPS,
        (("    def wrapper(x=2):", "    @functools.wraps(f)\n    def wrapper(x=2):"),),
        ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x"),
    ),
    "a-wrapper-without-wraps-calling-its-function-through-an-inner-closure": _Fixed(
        _WRAPS,
        (("    def wrapper(x=2):", "    @functools.wraps(f)\n    def wrapper(x=2):"),),
        ("default:pipeline.c.x", "default:pipeline.c.<wrapper>.x"),
    ),
    "a-wrapper-without-wraps-bound-as-a-method-under-its-functions-name": _Fixed(
        _RENAME,
        (
            ("c = types.MethodType(deco(c), 0)", "c2 = types.MethodType(deco(c), 0)"),
            ("str(c())", "str(c2())"),
        ),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-module-function-holding-the-other-modules-function-in-a-cell": _Fixed(
        _NAME_EACH_MODULE,
        (*_MODULE_NAME, ('G = _load("cfg_y.py")', 'G = _load("cfg_y.py", "config_y")')),
        ("const:config.LR", "const:config_y.LR"),
    ),
    "a-module-function-holding-the-other-modules-function-through-an-inner-closure": _Fixed(
        _NAME_EACH_MODULE,
        (*_MODULE_NAME, ('G = _load("cfg_y.py")', 'G = _load("cfg_y.py", "config_y")')),
        ("const:config.LR", "const:config_y.LR"),
    ),
    "two-functions-of-one-file-loaded-twice-reading-their-module-global": _Fixed(
        _NAME_EACH_MODULE,
        (*_MODULE_NAME, ('B = _load("cfg_x.py")', 'B = _load("cfg_x.py", "config_b")')),
        ("const:config.LR", "const:config_b.LR"),
    ),
    "a-method-wrapper-with-an-equal-value-beside-a-name-defined-twice": _Fixed(
        _RENAME,
        (("def c(self, x=2):", "def c2(self, x=2):"), ("str(c(0))", "str(c2(0))")),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-method-wrapper-holding-an-equal-function-in-a-cell-beside-a-name-defined-twice": _Fixed(
        _RENAME,
        (("def c(self, x=2):", "def c2(self, x=2):"), ("str(c(0))", "str(c2(0))")),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-wrapper-without-wraps-with-an-equal-value-beside-a-name-defined-twice": _Fixed(
        _RENAME,
        (("def c(x=2):", "def c2(x=2):"), ("_SECOND = c\n", "_SECOND = c2\n")),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-module-function-holding-a-class-of-the-modules-name": _Fixed(
        _RENAME,
        (
            ('_ProjectSourceLoader("pipeline.Cfg", ', '_ProjectSourceLoader("pipeline.Cfg2", '),
            (
                'spec_from_file_location("pipeline.Cfg", ',
                'spec_from_file_location("pipeline.Cfg2", ',
            ),
        ),
        ("const:pipeline.Cfg.LR", "const:pipeline.Cfg2.LR"),
    ),
    "a-class-made-without-a-class-statement-beside-a-closure-under-its-name": _Fixed(
        _RENAME,
        (("Cfg = make(2)", "Cfg2 = make(2)"), ("str(Cfg())", "str(Cfg2())")),
        ("const:pipeline.Cfg.value", "const:pipeline.Cfg2.value"),
    ),
    "lru-cache-wrappers-of-two-equal-functions-beside-one-of-no-function": _Fixed(
        _STAGE_PARAMS_ONLY,
        _into_stage_params("_helper()", "third", 3),
        ("default:pipeline._helper.cache_parameters",),
    ),
    "a-second-definition-holding-the-first-in-a-default-reached-through-a-method": _Fixed(
        _RENAME,
        (
            ("def c(self, x=2, cb=_FIRST):", "def c2(self, x=2, cb=_FIRST):"),
            ("M = types.MethodType(c, 0)", "M = types.MethodType(c2, 0)"),
        ),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-second-definition-holding-the-first-in-a-default-through-a-method-on-a-class": _Fixed(
        _RENAME,
        (
            ("def c(self, x=2, cb=_FIRST):", "def c2(self, x=2, cb=_FIRST):"),
            ("M = types.MethodType(c, 0)", "M = types.MethodType(c2, 0)"),
        ),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-wrapper-without-wraps-bound-as-a-method-under-its-functions-name-beside-a-global": _Fixed(
        _RENAME,
        (
            ("c = types.MethodType(deco(c), 0)", "c2 = types.MethodType(deco(c), 0)"),
            ("str(c())", "str(c2())"),
        ),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-class-made-without-a-class-statement-beside-a-class-statement-of-its-name": _Fixed(
        _RENAME,
        (
            ("class Cfg:\n    value = 2", "class Cfg2:\n    value = 2"),
            ("str(Cfg.value)", "str(Cfg2.value)"),
        ),
        ("const:pipeline.Cfg.value", "const:pipeline.Cfg2.value"),
    ),
    "two-lru-cache-wrappers-of-one-function-one-of-no-function": _Fixed(
        _STAGE_PARAMS_ONLY,
        _into_stage_params("G()", "second", 1),
        ("default:pipeline._helper.cache_parameters",),
    ),
    "two-lru-cache-wrappers-one-factory-made-one-of-no-function": _Fixed(
        _STAGE_PARAMS_ONLY,
        _into_stage_params("G()", "second", 1),
        ("default:pipeline._helper.cache_parameters",),
    ),
    "a-wrapper-without-wraps-reached-through-a-global-and-as-a-bound-method": _Fixed(
        _RENAME,
        (
            ("c = deco(c)", "c2 = deco(c)"),
            ("M = types.MethodType(c, 0)", "M = types.MethodType(c2, 0)"),
            ("str(c(0))", "str(c2(0))"),
        ),
        ("default:pipeline.c.x", "default:pipeline.c2.x"),
    ),
    "a-logger-default-beside-a-scalar-default": _Fixed(
        _RENAME,
        (("def _helper(x=3):", "def _helper2(x=3):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper2.x",),
    ),
    "a-pipeline-input-default-beside-a-scalar-default": _Fixed(
        _RENAME,
        (("def _helper(x=3):", "def _helper2(x=3):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper2.x",),
    ),
    "a-logger-class-constant-beside-a-scalar-constant": _Fixed(
        _RENAME,
        (
            ("class Config:\n    SCALE = 3", "class Config2:\n    SCALE = 3"),
            ("str(Config.SCALE)", "str(Config2.SCALE)"),
        ),
        ("const:pipeline.Config2.SCALE",),
    ),
    "a-literal-tuple-default-beside-a-logger-default": _Fixed(
        _RENAME,
        (
            (
                'def _helper(x=logging.getLogger("probe.a")):',
                'def _helper2(x=logging.getLogger("probe.a")):',
            ),
            ("str(_helper())", "str(_helper2())"),
        ),
    ),
    "a-literal-tuple-default-beside-a-pipeline-input-default": _Fixed(
        _RENAME,
        (("def _helper(x=RAW):", "def _helper2(x=RAW):"), ("str(_helper())", "str(_helper2())")),
    ),
    "a-pipeline-input-default-beside-a-logger-default": _Fixed(
        _RENAME,
        (
            (
                'def _helper(x=logging.getLogger("probe.a")):',
                'def _helper2(x=logging.getLogger("probe.a")):',
            ),
            ("str(_helper())", "str(_helper2())"),
        ),
    ),
    "a-function-default-beside-a-scalar-default": _Fixed(
        _RENAME,
        (("def _helper(x=1):", "def _helper2(x=1):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper2.x",),
    ),
    "a-module-default-beside-a-scalar-default": _Fixed(
        _RENAME,
        (("def _helper(x=1):", "def _helper2(x=1):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper2.x",),
    ),
    "a-function-class-attribute-beside-a-scalar-class-attribute": _Fixed(
        _RENAME,
        (("class Cfg:\n    OP = 1", "class Cfg2:\n    OP = 1"), ("str(Cfg.OP)", "str(Cfg2.OP)")),
        ("const:pipeline.Cfg2.OP",),
    ),
    "a-function-default-beside-a-library-function-default": _Fixed(
        _RENAME,
        (
            ("def _helper(x=math.floor):", "def _helper2(x=math.floor):"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("ext:pipeline._helper2.x",),
    ),
    "a-partial-default-beside-a-scalar-default": _Fixed(
        _RENAME,
        (("def _helper(x=1):", "def _helper2(x=1):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper2.x",),
    ),
    "a-dataclass-factory-beside-a-dataclass-default": _Fixed(
        _RENAME,
        (
            ("class Cfg:\n    items: list", "class Cfg2:\n    items: list"),
            ("str(Cfg().items)", "str(Cfg2().items)"),
        ),
        ("default:pipeline.Cfg.items", "ext:pipeline.Cfg2.items"),
    ),
    "a-wrapped-instance-beside-a-wrapped-function": _Fixed(
        _RENAME,
        (
            (
                "class Cfg:\n    def run(self, v):\n        return v + 1",
                "class Cfg2:\n    def run(self, v):\n        return v + 1",
            ),
            ("str(Cfg().run(1))", "str(Cfg2().run(1))"),
        ),
    ),
    "a-library-module-default-beside-another-library-module-default": _Fixed(
        _RENAME,
        (
            ("def _helper(x=cmath):", "def _helper2(x=cmath):"),
            ("str(_helper())", "str(_helper2())"),
        ),
    ),
    "row10-factory-class-methods-reached-in-another-order": _Fixed(
        _OWN_DEFINITION,
        (
            _factory_copy(_ROW10_FACTORY, "Y = _make(2)", "_make_b"),
            _factory_copy(_ROW10_FACTORY, "C = _make(3)", "_make_c"),
        ),
        (
            "default:pipeline._make.<locals>.C.method.x",
            "default:pipeline._make_b.<locals>.C.method.x",
            "default:pipeline._make_c.<locals>.C.method.x",
        ),
    ),
    "a-closure-and-a-class-of-classes-defined-twice-reached-in-another-order": _Fixed(
        _RENAME,
        (
            ("class Config:\n    class OP:", "class Config2:\n    class OP:"),
            ("A_SECOND = Config.OP", "A_SECOND = Config2.OP"),
            ("str(Config)", "str(Config2)"),
        ),
        ("const:pipeline.Config.OP.value", "const:pipeline.Config2.OP.value"),
    ),
    "row1-defaults-assigned": _Fixed(
        _RENAME,
        (
            ("def _helper(x=2):", "def _helper2(x=2):"),
            ("_helper.__defaults__ = (9,)", "_helper2.__defaults__ = (9,)"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
    "row2-defaults-edited": _Fixed(
        _RENAME,
        (
            ("def _helper(x=2):", "def _helper2(x=2):"),
            ("_helper.__defaults__ = (7,)", "_helper2.__defaults__ = (7,)"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
    "row4-first-default-edited": _Fixed(
        _RENAME,
        (("def _helper(x=2):", "def _helper2(x=2):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
    "row5-first-two-agree": _Fixed(
        _RENAME,
        (
            ("_FIRST = _helper\n\ndef _helper(x=1):", "_FIRST = _helper\n\ndef _helper2(x=1):"),
            ("_SECOND = _helper\n\ndef _helper(x=1):", "_SECOND = _helper2\n\ndef _helper3(x=1):"),
            ("_helper.__defaults__ = (2,)", "_helper3.__defaults__ = (2,)"),
            ("str(_helper())", "str(_helper3())"),
        ),
        ("default:pipeline._helper2.x", "default:pipeline._helper3.x", "func:pipeline._helper"),
    ),
    "row12-partial-arguments": _Fixed(
        _RENAME,
        (
            (
                "class Config:\n    OP = functools.partial(base, 2)",
                "class Config2:\n    OP = functools.partial(base, 2)",
            ),
            ("str(Config.OP())", "str(Config2.OP())"),
        ),
        ("partial:pipeline.Config.OP.args", "partial:pipeline.Config2.OP.args"),
    ),
    "row12-partial-keywords": _Fixed(
        _RENAME,
        (
            (
                "class Config:\n    OP = functools.partial(base, x=2)",
                "class Config2:\n    OP = functools.partial(base, x=2)",
            ),
            ("str(Config.OP())", "str(Config2.OP())"),
        ),
        ("partial:pipeline.Config.OP.kwargs", "partial:pipeline.Config2.OP.kwargs"),
    ),
    "row13-model-defined-twice": _Fixed(
        _RENAME,
        (
            (
                "class Config(pydantic.BaseModel):\n    value: int = 2",
                "class Config2(pydantic.BaseModel):\n    value: int = 2",
            ),
            ("str(Config().value)", "str(Config2().value)"),
        ),
        ("schema:pipeline.Config", "schema:pipeline.Config2"),
    ),
    "row14-equal-defaults-made-to-differ": _Fixed(
        _RENAME,
        (
            ("_FIRST = _helper\n\ndef _helper(x=1):", "_FIRST = _helper\n\ndef _helper2(x=1):"),
            ("_helper.__defaults__ = (9,)", "_helper2.__defaults__ = (9,)"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("func:pipeline._helper", "default:pipeline._helper2.x"),
    ),
    "row15-literal-beside-scalar": _Fixed(
        _RENAME,
        (("def _helper(x=1):", "def _helper2(x=1):"), ("str(_helper())", "str(_helper2())")),
        ("func:pipeline._helper", "func:pipeline._helper2"),
    ),
    "row17-wrapped-instance": _Fixed(
        _RENAME,
        (
            ("class Config:\n    F = _wrap(Box(2))", "class Config2:\n    F = _wrap(Box(2))"),
            ("str(Config.F())", "str(Config2.F())"),
        ),
        (
            "default:pipeline.Config.F.<wrapper>.__wrapped__",
            "default:pipeline.Config2.F.<wrapper>.__wrapped__",
        ),
    ),
    "row17-model-config": _Fixed(
        _RENAME,
        (
            (
                'class Config(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(title="B")',
                'class Config2(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(title="B")',
            ),
            ("Config().title()", "Config2().title()"),
        ),
        ("default:pipeline.Config.model_config", "default:pipeline.Config2.model_config"),
    ),
    "row17-enum-member-of-a-class": _Fixed(
        _RENAME,
        (
            ("class Config:\n    MODE = Color.BLUE", "class Config2:\n    MODE = Color.BLUE"),
            ("Config().mode()", "Config2().mode()"),
        ),
        ("const:pipeline.Config.MODE", "const:pipeline.Config2.MODE"),
    ),
    "row17-enum-member-read-on-a-class": _Fixed(
        _RENAME,
        (
            ("class Config:\n    MODE = Color.BLUE", "class Config2:\n    MODE = Color.BLUE"),
            ("Config.MODE.name", "Config2.MODE.name"),
        ),
        ("const:pipeline.Config.MODE", "const:pipeline.Config2.MODE"),
    ),
    "row21-dispatch-registrations": _Fixed(
        _RENAME,
        (("    def _(self, arg: str, scale=3):", "    def _str(self, arg: str, scale=3):"),),
        ("default:pipeline.Fmt._.scale", "default:pipeline.Fmt._str.scale"),
    ),
    "row31-literal-tuples": _Fixed(
        _RENAME,
        (("def _helper(x=(2,)):", "def _helper2(x=(2,)):"), ("str(_helper())", "str(_helper2())")),
        ("func:pipeline._helper", "func:pipeline._helper2"),
    ),
    "row31-literal-int-beside-bool": _Fixed(
        _RENAME,
        (
            ("def _helper(x=(True,)):", "def _helper2(x=(True,)):"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("func:pipeline._helper", "func:pipeline._helper2"),
    ),
    "row17-library-callables": _Fixed(
        _RENAME,
        (
            ("def _helper(fn=math.ceil):", "def _helper2(fn=math.ceil):"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("ext:pipeline._helper.fn", "ext:pipeline._helper2.fn"),
    ),
    "row17-changed-literal-defaults": _Fixed(
        _RENAME,
        (
            ("_FIRST = _helper\n\ndef _helper(x=[1]):", "_FIRST = _helper\n\ndef _helper2(x=[1]):"),
            ("_helper.__defaults__[0].append(3)", "_helper2.__defaults__[0].append(3)"),
            ("str(_helper())", "str(_helper2())"),
        ),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
    "row17-named-immutable-defaults": _Fixed(
        _RENAME,
        (("def _helper(x=_B):", "def _helper2(x=_B):"), ("str(_helper())", "str(_helper2())")),
        ("default:pipeline._helper.x", "default:pipeline._helper2.x"),
    ),
}


@pytest.mark.parametrize("name", list(dict.fromkeys([*_CASES, *_REFUSED])))
def test_each_case_with_the_fix_its_error_gives_is_fingerprinted(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The fix each row's error gives fits the row: its fixture with that fix applied to the
    objects the error names, and nothing else changed, is refused nothing, and its manifest holds
    each object's value under a key of its own. A row of two causes is refused again after its
    first fix, by an error whose header or fix differs, and that error's fix completes it."""
    case = _CASES.get(name)
    steps = [_FIXED[name]]
    while (then := steps[-1].then) is not None:
        steps.append(then)
    _helper_write_files(same_stat_project, monkeypatch, case.files if case else ())
    source = case.source if case else _REFUSED[name][0]
    previous: tuple[str, str] | None = None
    for step in steps:
        with pytest.raises(exceptions.PivotError) as raised:
            _helper_fingerprint(same_stat_project, monkeypatch, source)
        _, _, note, fix = _helper_refusal_parts(str(raised.value))
        assert fix == step.fix, raised.value
        assert previous is not None or case is None or note == case.note, raised.value
        assert (str(raised.value).splitlines()[0], fix) != previous, raised.value
        previous = (str(raised.value).splitlines()[0], fix)
        for old, new in step.edits:
            assert source.count(old) == 1, old
            source = source.replace(old, new)

    manifest = _helper_fingerprint(same_stat_project, monkeypatch, source)

    assert set(steps[-1].entries) <= manifest.keys(), sorted(manifest)


@pytest.mark.parametrize(
    "definitions",
    [
        pytest.param(
            """
            def _helper(x=1):
                return x

            _FIRST = _helper

            def _helper(x=1):
                return x + 0
            """,
            id="function-defined-twice",
        ),
        pytest.param(
            """
            class _Helper:
                SCALE = 1

                def __call__(self):
                    return self.SCALE

            _FIRST = _Helper

            class _Helper:
                SCALE = 1

                def __call__(self):
                    return self.SCALE + 0

            _helper = _Helper
            """,
            id="class-defined-twice",
        ),
    ],
)
def test_a_warm_ast_hash_cache_gives_the_cold_manifest(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, definitions: str
) -> None:
    """Row 6: two definitions of one name in one file, with equal values and different code, keep
    their own hashes in the state directory's AST-hash cache, so a fingerprint that reads that
    cache gives the manifest of one that computes every hash, with both definitions' code."""
    source = _helper_source('str(_FIRST()) + ":" + str(_helper())', definitions)
    cold = _helper_fingerprint(same_stat_project, monkeypatch, source)
    fingerprint.flush_ast_hash_cache()
    fingerprint._close_state_db()
    fingerprint._hash_function_ast_cache.clear()

    warm = _helper_fingerprint(same_stat_project, monkeypatch, source)

    assert warm == cold
