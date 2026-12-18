from __future__ import annotations

import logging
import re
import sys
import textwrap
import types
from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api, exceptions, fingerprint

if TYPE_CHECKING:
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
_OWN_DEFINITION = (
    "Fix: give each object a definition of its own, or move the value into the stage's "
    + "StageParams.\n"
)
_WRAPS = (
    "Fix: apply functools.wraps to the wrapper, so that it takes a key of its own, or move the "
    + "value into the stage's StageParams.\n"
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
    + _RENAME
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
        + _RENAME
        + _NO_FIX
    )


def test_a_function_that_holds_a_module_in_a_cell_is_no_wrapper(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function of one `config` module that holds another `config` module in a closure cell
    reads `LR` from each: the two objects are refused, the error names each one's own key, and
    the fix is a rename, since their keys name different objects that meet only in the entry."""
    (same_stat_project / "cfg_c.py").write_text(
        "LR = 1\n\n\ndef make(m):\n    def get():\n        return LR + m.LR\n\n    return get\n"
    )
    (same_stat_project / "cfg_d.py").write_text("LR = 2\n")
    monkeypatch.setitem(sys.modules, "config", types.ModuleType("config"))
    source = _helper_source(
        "str(G())",
        """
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

        G = _load("cfg_c.py").make(_load("cfg_d.py"))
        """,
    )

    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, source)

    assert str(raised.value) == (
        _STAGE_FAILED
        + "2 objects with the manifest keys 'func:pipeline.G' and 'module:config' differ in entry "
        + "'const:config.LR':\n"
        + "- cfg_c.py:5: function config.make.<locals>.get, reached through global 'G' -> global "
        + "'LR'\n"
        + "- cfg_d.py:1: module config, reached through global 'G' -> closure variable 'm' -> "
        + "module attribute 'LR'\n"
        + _ONE_VALUE
        + _RENAME
        + _NO_FIX
    )


def test_objects_of_different_keys_defined_on_one_line_are_renamed(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A function defined on line 1 of a `config` module and another module loaded from that
    file under the same name meet in `config.LR`'s entry under two keys: the name the entry is
    written under joins them, so the fix is a rename, though both are defined at one place."""
    (same_stat_project / "cfg_e.py").write_text(
        "def get():\n    return LR + M.LR\n\n\nLR = 1\nM = None\n"
    )
    monkeypatch.setitem(sys.modules, "config", types.ModuleType("config"))
    source = _helper_source(
        "str(G())",
        """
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

        A = _load("cfg_e.py")
        B = _load("cfg_e.py")
        B.LR = 2
        A.M = B
        G = A.get
        """,
    )

    with pytest.raises(exceptions.PivotError) as raised:
        _helper_fingerprint(same_stat_project, monkeypatch, source)

    assert str(raised.value) == (
        _STAGE_FAILED
        + "2 objects with the manifest keys 'func:config.get' and 'module:config' differ in entry "
        + "'const:config.LR':\n"
        + "- cfg_e.py:1: function config.get, reached through global 'G' -> global 'LR'\n"
        + "- cfg_e.py:1: module config, reached through global 'G' -> global 'M' -> module "
        + "attribute 'LR'\n"
        + _ONE_VALUE
        + _RENAME
        + _NO_FIX
    )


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
