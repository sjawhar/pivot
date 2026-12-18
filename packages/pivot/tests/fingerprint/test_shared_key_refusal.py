from __future__ import annotations

import logging
import re
import textwrap
from typing import TYPE_CHECKING

import pytest
from tests.fingerprint import source_races

from pivot import api, exceptions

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
# the named entry differ, measured at main to share that key; the stage is refused.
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
}


@pytest.mark.parametrize(("source", "entry"), _REFUSED.values(), ids=_REFUSED.keys())
def test_objects_under_one_key_that_differ_in_an_entry_refuse_the_stage(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str, entry: str
) -> None:
    with pytest.raises(exceptions.PivotError, match=_helper_refusal(entry)):
        _helper_fingerprint(same_stat_project, monkeypatch, source)


# Each case reaches objects under one key whose observations are equal, or that hold different
# entries; the stage is fingerprinted, and each named entry keeps the value main records.
_ACCEPTED = {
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
                        return f(*args, **kwargs)

                    return wrapper

                return deco

            def retry_plain(times):
                def deco(f):
                    def wrapper(*args, **kwargs):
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
        {},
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
    """Row 3: each definition's code counts as #624 makes it count, and nothing is refused."""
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
