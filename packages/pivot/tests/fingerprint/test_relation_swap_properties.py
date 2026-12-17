"""Property-based tests of the relation graphs under moves of eligible values.

Each generated stage reaches two to four holders of one code, whose values share one value key
(a second key too, at times), through a container that holds a copy of each holder's value beside
the holder. A move gives the holders other values: a permutation of them, or values drawn again.
The module is loaded again and the stage fingerprinted again. For every shape and every move:

- P1: the value-blind graph's certificate, with each holder pinned to its place, is the same
  before and after a move that leaves each eligible key with the same set of observations, as
  nothing it labels may follow the values; a move that changes a key's set changes the key's
  `values:` entry instead.
- P2: where the move is a permutation and the fallback fires, the exact graph's certificate is
  the same before and after it, so the fallback fires only where the exact graph cannot see the
  swap. A literal equal to an observation is masked as a copy would be, and no shape here writes
  one.
- P3: fingerprinting raises nothing, and the values its form builders visit and the characters
  `json.dumps` and the relation graphs' renderings write stay within bounds linear in the parts
  of the stage's container and in the text the stage's own walk writes for it.
- P4: a second fingerprint of the same source in this process, with the code hashes cached, gives
  the same certificates as the first.

Each eligible value every fingerprint writes must also be one a producer computes from the objects
its observation names (`relation_checks.unproduced_writes`).

The tests read private `fingerprint` functions, against `docs/contributing/testing.md`, because no
public surface shows the relation graphs, the orbit check or the form builders they bound.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import sys
import types
import typing

import hypothesis
import pytest
from hypothesis import strategies as st
from tests.fingerprint import relation_checks, source_races

from pivot import api, fingerprint

if typing.TYPE_CHECKING:
    import pathlib

    import pytest_mock

# Derandomized, with no stored database and a bounded count, so CI runs the same examples within
# its budget: a wide shape takes seconds, as the relation digest renders each of its entries.
_SETTINGS = hypothesis.settings(
    max_examples=20,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[hypothesis.HealthCheck.function_scoped_fixture],
)
_NAMES = "ABCD"
# How many entries a wide container holds beside the holders' container.
_WIDTHS = (0, 200, 2000)

# Each kind of eligible value, as four distinct expressions of it: a tuple's is a call, as a
# literal tuple default is part of its holder's code, not an observation. An absence is a default
# each holder's source writes alike, `(1,)`, which records an explicit absence; a `present`
# holder gets another default at run time, so that move edits no source.
_KINDS: dict[str, tuple[str, ...]] = {
    "int": ("1", "2", "3", "7"),
    "negative": ("-1", "-2", "-3", "-7"),
    "complex": ("complex(1, 2)", "complex(3, -4)", "complex(-5, 6)", "complex(7, 0)"),
    "str": ('"it\'s"', '"b\'x"', '"a\'b"', '"c\'d"'),
    "escaped": ('"a\\nb"', '"\\u00e9"', '"tab\\t"', '"\\u2603"'),
    "punctuation": ('"q\\"t"', '"s]q"', '"c,m"', '"b\\\\s"'),
    "bytes": ('b"ab"', 'b"cd"', 'b"ef"', 'b"gh"'),
    "bool": ("True", "False"),
    "bool-int": ("True", "1", "False", "0"),
    "none": ("None", "1"),
    "float": ('float("nan")', 'float("inf")', '-float("inf")', "-0.0"),
    "tuple": ("tuple((1, 2))", "tuple((3,))", "tuple((4, 5))", "tuple((6,))"),
    "nested-tuple": (
        "tuple((1, (2,)))",
        "tuple(((3,), 4))",
        "tuple((5, (6, (7,))))",
        "tuple(((8,),))",
    ),
    "frozenset": ("frozenset({1})", "frozenset({2})", "frozenset({3})", "frozenset({4})"),
    "digits16": ("1234567890123456", "2345678901234567", "3456789012345678", "4567890123456789"),
    "intenum": ("Number.ONE", "Number.TWO", "Number.THREE", "Number.FOUR"),
    "strenum": ("Word.ONE", "Word.TWO", "Word.THREE", "Word.FOUR"),
    "library": ("math.floor", "math.ceil", "math.trunc", "math.fabs"),
    # A user class, a user function, a module and a partial of a user function, each recording an
    # absence, beside a value.
    "code": ("Pair", "_leaf", "math", "functools.partial(_leaf)", "1"),
    "absence": ("absent", "present"),
    # A model field's annotation, a builtin type or an optional model of the pipeline; every
    # holder writes the field's default alike.
    "annotation": ("int", "float"),
    "model-annotation": ("UserA | None", "UserB | None"),
}

# Where each holder's value is written, as one holder's source and how `_copy` reads the value
# back. `{x}` is the value's expression and `{y}` the second key's parameter, where there is one.
_PRODUCERS: dict[str, tuple[str, str]] = {
    "default": (
        "\n\ndef _helper(x={x}{y}):\n    return x\n\n\n_H{index} = _helper\n",
        "holder.__defaults__[0]",
    ),
    "cell": ("\n_H{index} = _make({x})\n", "holder.__closure__[0].cell_contents"),
    "cache-parameters": (
        "\n\n@functools.lru_cache(maxsize={x})\ndef _helper():\n    return 0\n\n\n"
        + "_H{index} = _helper\n",
        'holder.cache_parameters()["maxsize"]',
    ),
    # A loader whose class a module name holds, each reading `X` of a base `_make_pick` makes.
    "loader": (
        "\n\nclass _Pick{index}(_make_pick({x})):\n    pass\n\n\n_H{index} = _Pick{index}()\n",
        "type(holder).X",
    ),
    # A copy of the element of a default that is a tuple: a part of the observation, not all of it.
    "default-element": (
        "\n\ndef _helper(x=tuple(({x},)){y}):\n    return x\n\n\n_H{index} = _helper\n",
        "holder.__defaults__[0][0]",
    ),
}
# The producers whose holder is a load of `held` (`held_loads.LOADS`, one per holder, each loaded
# as a project module is, so its source is read), which takes its value from `order`, the next
# one at each load: `held.read` reads the holder by its name in `held`, so every load's holder is
# reached by one name and writes one key, as two holders of one name would. Each is `held`'s
# definition of the holder after `VALUE`, and how `_copy` reads the value from `read`.
_HELD_PRODUCERS: dict[str, tuple[str, str]] = {
    "module": ("\n\ndef read():\n    return VALUE\n", 'holder.__globals__["VALUE"]'),
    "class-attribute": (
        "\n\nclass Holder:\n    VALUE = VALUE\n\n\ndef read():\n    return Holder.VALUE\n",
        'holder.__globals__["Holder"].VALUE',
    ),
    "dataclass-field": (
        "\n\n@dataclasses.dataclass\nclass Holder:\n    value: object = VALUE\n\n\n"
        + "def read():\n    return Holder.value\n",
        'holder.__globals__["Holder"].value',
    ),
    "partial": (
        "\n\ndef _leaf(value):\n    return value\n\n\n"
        + "HOLDER = functools.partial(_leaf, VALUE)\n\n\ndef read():\n    return HOLDER()\n",
        'holder.__globals__["HOLDER"].args',
    ),
    "model-config": (
        "\n\nclass Holder(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(title=VALUE)"
        + '\n\n    def title(self):\n        return self.model_config["title"]\n\n\n'
        + "def read():\n    return Holder().title()\n",
        'holder.__globals__["Holder"].model_config',
    ),
    "model-config-field": (
        "\n\nclass Holder(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(title=VALUE)"
        + '\n\n    def title(self):\n        return self.model_config["title"]\n\n\n'
        + "def read():\n    return Holder().title()\n",
        'holder.__globals__["Holder"].model_config["title"]',
    ),
    # A class whose `singledispatchmethod` takes the value as the default of its function and of
    # a registered implementation.
    "dispatch": (
        "\n\nclass Holder:\n    @functools.singledispatchmethod\n    def run(self, arg, x=VALUE):\n"
        + "        return x\n\n    @run.register\n    def _(self, arg: int, x=VALUE):\n"
        + "        return x\n\n\ndef read():\n    return Holder().run(0)\n",
        'holder.__globals__["Holder"].__dict__["run"].func.__defaults__[0]',
    ),
    "schema": (
        "\n\nclass Holder(pydantic.BaseModel):\n    value: object = VALUE\n\n\n"
        + "def read():\n    return Holder().value\n",
        'holder.__globals__["Holder"].model_fields["value"].default',
    ),
}
_PRODUCERS.update(
    (name, ("\nimport held_loads\n\n_H{index} = held_loads.LOADS[{index}].read\n", copy))
    for name, (_, copy) in _HELD_PRODUCERS.items()
)
# The producers whose holder is a class `C` that owns `SCALE`, or a function that a class or a
# factory defines, each reached through a closure that captures the binding's owner as `held`,
# its first cell (`_read`, `_read_model`, `_read_inner`, `_read_outer`). Each `C` takes `SCALE`
# from its statement's text in one way: an assignment of each statement kind, at the top level,
# inside a block or as a target; a decorator's argument or index; a metaclass's or an
# `__init_subclass__` keyword; an enum that holds its own members; code the statement runs that
# copies its attribute `RAW` (an argless decorator, a base's `__init_subclass__`, a metaclass);
# or an argument it passes to a descriptor's `__set_name__`, to a method decorator that writes
# the namespace, or to a call that makes its base, which writes the value into `C` or holds it
# itself. A pydantic model writes it as a field's default, annotation or `Annotated` metadata or
# as `model_config`, and a class or a factory holds a function whose default it is; a factory's
# class or function may take it from a name the factory binds. Each definition's name is deleted
# once its holder takes it, so no module name tells one holder apart. A factory's function or
# class is held through a closure named as a module's function: one that a set holds directly, or
# through a closure of a `<locals>` name, is keyed by its rank, a placed limit of spec v17
# (BET-1969).
_CLASS_BODIES: dict[str, str] = {
    "class-top-level": "class C:\n    SCALE = {x}\n",
    "class-annotated": "class C:\n    SCALE: object = {x}\n",
    "class-unpacking": "class C:\n    SCALE, OTHER = {x}, 0\n",
    "class-augmented": "class C:\n    SCALE = 0\n    SCALE += {x}\n",
    "class-decorator": "@_setscale({x})\nclass C:\n    pass\n",
    "class-metaclass": "class C(metaclass=_Meta, scale={x}):\n    pass\n",
    "class-init-subclass": "class C(_Sub, scale={x}):\n    pass\n",
    "class-enum": "class C(enum.Enum):\n    SCALE = {x}\n    OTHER = 9\n",
    "class-if": "class C:\n    if True:\n        SCALE = {x}\n",
    "class-for": "class C:\n    for _ in (0,):\n        SCALE = {x}\n",
    "class-while": "class C:\n    while True:\n        SCALE = {x}\n        break\n",
    "class-match": "class C:\n    match 0:\n        case 0:\n            SCALE = {x}\n",
    "class-try": "class C:\n    try:\n        SCALE = {x}\n    except ValueError:\n        pass\n",
    "class-with": "class C:\n    with contextlib.nullcontext():\n        SCALE = {x}\n",
    "class-for-target": "class C:\n    for SCALE in ({x},):\n        pass\n",
    "class-with-as": "class C:\n    with contextlib.nullcontext({x}) as SCALE:\n        pass\n",
    "class-raw-decorator": "@_raw_scale\nclass C:\n    RAW = {x}\n",
    "class-raw-init-subclass": "class C(_FromRaw):\n    RAW = {x}\n",
    "class-raw-metaclass": "class C(metaclass=_RawMeta):\n    RAW = {x}\n",
    "class-set-name": "class C:\n    raw = _Scaled({x})\n",
    "class-base-call": "class C(_with_scale({x})):\n    pass\n",
    "class-base-holder": "class C(_with_held_scale({x})):\n    pass\n",
    "class-subscript-decorator": "@_SETTERS[{x}]\nclass C:\n    pass\n",
    "class-method-decorator": (
        "class C:\n    @_scale_into(vars(), {x})\n    def read(self):\n        return 0\n"
    ),
}
_CLASS_PRODUCERS: dict[str, tuple[str, str]] = {
    **{
        name: (
            f"\n\n{body}\n\n_H{{index}} = _read(C)\ndel C\n",
            "holder.__closure__[0].cell_contents.SCALE",
        )
        for name, body in _CLASS_BODIES.items()
    },
    "class-pydantic-field": (
        "\n\nclass C(pydantic.BaseModel):\n    SCALE: object = {x}\n\n"
        + "    def read(self):\n        return self.SCALE\n\n\n_H{index} = _read_model(C)\ndel C\n",
        'holder.__closure__[0].cell_contents.model_fields["SCALE"].default',
    ),
    "class-pydantic-annotation": (
        "\n\nclass C(pydantic.BaseModel):\n    SCALE: {x} = 1\n\n    def read(self):\n"
        + '        return type(self).model_fields["SCALE"].annotation.__name__\n\n\n'
        + "_H{index} = _read_model(C)\ndel C\n",
        'holder.__closure__[0].cell_contents.model_fields["SCALE"].default',
    ),
    "class-pydantic-model-annotation": (
        "\n\nclass C(pydantic.BaseModel):\n    SCALE: {x} = None\n\n    def read(self):\n"
        + '        return str(type(self).model_fields["SCALE"].annotation)\n\n\n'
        + "_H{index} = _read_model(C)\ndel C\n",
        'holder.__closure__[0].cell_contents.model_fields["SCALE"].default',
    ),
    "class-pydantic-metadata": (
        "\n\nclass C(pydantic.BaseModel):\n"
        + "    SCALE: typing.Annotated[int, annotated_types.Gt({x})] = 9\n\n    def read(self):\n"
        + '        return type(self).model_fields["SCALE"].metadata[0].gt\n\n\n'
        + "_H{index} = _read_model(C)\ndel C\n",
        'holder.__closure__[0].cell_contents.model_fields["SCALE"].default',
    ),
    "class-pydantic-config": (
        "\n\nclass C(pydantic.BaseModel):\n    model_config = pydantic.ConfigDict(title={x})\n\n"
        + '    def read(self):\n        return self.model_config["title"]\n\n\n'
        + "_H{index} = _read_model(C)\ndel C\n",
        "holder.__closure__[0].cell_contents.model_config",
    ),
    "enclosing-method": (
        "\n\nclass C:\n    def read(self, x={x}):\n        return x\n\n\n"
        + "_H{index} = _read_inner(C.read, C)\ndel C\n",
        "holder.__closure__[0].cell_contents.__defaults__[0]",
    ),
    "enclosing-factory": (
        "\n\ndef _factory():\n    def read(x={x}):\n        return x\n\n    return read\n\n\n"
        + "_H{index} = _read_inner(_factory(), _factory)\ndel _factory\n",
        "holder.__closure__[0].cell_contents.__defaults__[0]",
    ),
    "enclosing-class-body": (
        "\n\ndef _factory():\n    MODE = {x}\n\n    class C:\n        SCALE = MODE\n\n"
        + "    return C\n\n\n_H{index} = _read_outer(_factory(), _factory)\ndel _factory\n",
        "holder.__closure__[0].cell_contents.SCALE",
    ),
    "enclosing-class-decorator": (
        "\n\ndef _factory():\n    MODE = {x}\n\n    @_setscale(MODE)\n    class C:\n        pass\n\n"
        + "    return C\n\n\n_H{index} = _read_outer(_factory(), _factory)\ndel _factory\n",
        "holder.__closure__[0].cell_contents.SCALE",
    ),
    "enclosing-function-default": (
        "\n\ndef _factory():\n    MODE = {x}\n\n    def read(x=MODE):\n        return x\n\n"
        + "    return read\n\n\n_H{index} = _read_inner(_factory(), _factory)\ndel _factory\n",
        "holder.__closure__[0].cell_contents.__defaults__[0]",
    ),
    "enclosing-function-cell": (
        "\n\ndef _factory():\n    MODE = {x}\n\n    def read():\n        return MODE\n\n"
        + "    return read\n\n\n_H{index} = _read_inner(_factory(), _factory)\ndel _factory\n",
        "holder.__closure__[0].cell_contents.__closure__[0].cell_contents",
    ),
}
_PRODUCERS.update(_CLASS_PRODUCERS)
# The producers whose factory's own body reads the value's text: a module constant that names an
# enum member there is a global read main (90a763ee) refuses, as the head does: `captures
# non-scalar variable`.
_FACTORY_READ_PRODUCERS = (
    "enclosing-factory",
    "enclosing-class-body",
    "enclosing-class-decorator",
    "enclosing-function-default",
    "enclosing-function-cell",
)
# The producers whose holder is a module function `_helper` whose decorator writes its default
# over the one its text writes: from the decorator's index, or from a lambda decorator's text.
_DEFAULT_WRITERS: dict[str, tuple[str, str]] = {
    "function-subscript-decorator": (
        "\n\n@_DEFAULTS[{x}]\ndef _helper(x=None):\n    return x\n\n\n_H{index} = _helper\n",
        "holder.__defaults__[0]",
    ),
    "function-lambda-decorator": (
        '\n\n@(lambda function: setattr(function, "__defaults__", ({x},)) or function)\n'
        + "def _helper(x=None):\n    return x\n\n\n_H{index} = _helper\n",
        "holder.__defaults__[0]",
    ),
}
_PRODUCERS.update(_DEFAULT_WRITERS)
# The class producers whose copy is the field's default, which every holder writes alike, so the
# copies are all equal.
_EQUAL_COPY_PRODUCERS = (
    "class-pydantic-annotation",
    "class-pydantic-model-annotation",
    "class-pydantic-metadata",
)
# The text of every warning of a relation digest that refused.
_REFUSED = "so Pivot cannot compare the holders of"
# The producers whose copies the generator draws none of. A copy of a part of an observation, not
# all of it, can only be computed from the observation at load time, so it is a named limit of
# decision 3 (dispatch://BET-2642/comment/db80b58a-a527-415a-8121-ea2d2edf8f12, BET-1969), held as
# expected failures below: `cache_parameters()` holds the fields of an `lru_cache` holder's
# `[maxsize, typed]` observation, and is never that list itself.
_PART_PRODUCERS = ("cache-parameters", "default-element", "model-config-field")
# The producers whose copy is a dict, which only a placement that hashes no copy can hold.
_UNHASHABLE_PRODUCERS = ("model-config", "class-pydantic-config")
# The producers whose copy holds the value inside the observation, a partial's arguments, a
# model's config or an enum's member, so no route that needs a string copy takes it.
_WRAPPING_PRODUCERS = ("partial", "model-config", "class-pydantic-config", "class-enum")
_UNHASHED_PLACEMENTS = (
    "dict-value",
    "name-key",
    "instance",
    "slots",
    "nested-set",
    "sourceless-class",
    "sourceless-instance",
    "sourceless-entries",
    "sourceless-static",
)
# The kinds `order` writes on its own, for a `held` holder: neither enum, as those are the
# pipeline's classes.
_HELD_KINDS = (
    "int",
    "negative",
    "str",
    "escaped",
    "punctuation",
    "bytes",
    "bool",
    "bool-int",
    "none",
    "float",
    "tuple",
    "frozenset",
    "digits16",
    "library",
)
# The kinds Pivot forms only as a partial's arguments: as a default, a global or an attribute it
# refuses them as captures that are not scalars; and the kinds only a model field's annotation
# takes.
_PARTIAL_KINDS = ("complex", "nested-tuple")
_ANNOTATION_KINDS = ("annotation", "model-annotation")
_ENUM_KINDS = ("intenum", "strenum")
# The kinds a model's JSON schema writes.
_JSON_KINDS = (
    "int",
    "negative",
    "str",
    "escaped",
    "punctuation",
    "bool",
    "bool-int",
    "none",
    "digits16",
)
# The kinds each producer takes: a cache's size is an int, a model's title a string, a schema's
# default one that its JSON schema writes, code only a function's default, and only a function's
# default is moved at run time.
_PRODUCER_KINDS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(_HELD_PRODUCERS, _HELD_KINDS),
    "cache-parameters": ("int",),
    "model-config": ("str", "escaped", "punctuation"),
    "model-config-field": ("str", "escaped", "punctuation"),
    "schema": _JSON_KINDS,
    "default": tuple(kind for kind in _KINDS if kind not in (*_PARTIAL_KINDS, *_ANNOTATION_KINDS)),
    # A cell or a loader's class attribute that holds an enum member is a capture Pivot refuses,
    # and a loader reads a library function or None in its class as no value of its own.
    "cell": tuple(
        kind
        for kind in _KINDS
        if kind not in (*_PARTIAL_KINDS, *_ANNOTATION_KINDS, *_ENUM_KINDS, "absence", "code")
    ),
    "loader": tuple(
        kind
        for kind in _KINDS
        if kind
        not in (
            *_PARTIAL_KINDS,
            *_ANNOTATION_KINDS,
            *_ENUM_KINDS,
            "absence",
            "library",
            "none",
            "code",
        )
    ),
    "partial": (*_HELD_KINDS, "complex", "nested-tuple"),
    "default-element": ("int",),
    **dict.fromkeys(
        (
            *_CLASS_BODIES,
            *_DEFAULT_WRITERS,
            "enclosing-method",
            "enclosing-factory",
            "enclosing-class-body",
            "enclosing-class-decorator",
            "enclosing-function-default",
        ),
        tuple(
            kind
            for kind in _KINDS
            if kind not in (*_PARTIAL_KINDS, *_ANNOTATION_KINDS, "absence", "code")
        ),
    ),
    "class-augmented": ("int", "negative", "digits16"),
    # A cell of the base a call makes, or of a factory's function, holds the value, and a cell
    # that holds an enum member is a capture Pivot refuses.
    **dict.fromkeys(
        ("class-base-call", "class-base-holder", "enclosing-function-cell"),
        tuple(
            kind
            for kind in _KINDS
            if kind not in (*_PARTIAL_KINDS, *_ANNOTATION_KINDS, *_ENUM_KINDS, "absence", "code")
        ),
    ),
    "class-pydantic-field": _JSON_KINDS,
    "class-pydantic-annotation": ("annotation",),
    "class-pydantic-model-annotation": ("model-annotation",),
    "class-pydantic-metadata": ("int", "negative", "digits16"),
    "class-pydantic-config": ("str", "escaped", "punctuation"),
}
_HELD = """import dataclasses
import functools

import pydantic

import order
from pivot import loaders

VALUE = order.VALUES.pop(0)
"""

# Where each holder's copy sits, beside the holder, in the container `LABELLED`; `{item}` is
# what else the entry holds: a name, which tells the holders apart; `_DEEP`; `_BOX` or `Ns`,
# which refer back to the container through an instance attribute or a class namespace; a new
# `Box()`, distinct from every other entry's and written alike; or an empty tuple.
_PLACEMENTS: dict[str, str] = {
    "dict-key": "{{(_copy(h), {item}): h for h, name in zip(_HS, NAMES)}}",
    "one-tuple-key": "{{(_copy(h),): (h, {item}) for h, name in zip(_HS, NAMES)}}",
    "crossed": (
        "{{(_copy(_HS[(index + 1) % len(_HS)]), {item}): h"
        " for index, (h, name) in enumerate(zip(_HS, NAMES))}}"
    ),
    "dict-value": "{{h: (_copy(h), {item}) for h, name in zip(_HS, NAMES)}}",
    "name-key": "{{name: (_copy(h), {item}, h) for h, name in zip(_HS, NAMES)}}",
    "set-member": "frozenset((_copy(h), {item}, h) for h, name in zip(_HS, NAMES))",
    "list-member": "[(_copy(h), {item}, h) for h, name in zip(_HS, NAMES)]",
    "tuple-in-member": "frozenset(((_copy(h), {item}), h) for h, name in zip(_HS, NAMES))",
    "nested-set": "frozenset(frozenset((h, {item})) for h, name in zip(_HS, NAMES))",
    "instance": "frozenset(Pair(_copy(h), {item}, h) for h, name in zip(_HS, NAMES))",
    "slots": "frozenset(SlotPair(_copy(h), {item}, h) for h, name in zip(_HS, NAMES))",
    # Classes, and instances of a class, with no source of their own, whose namespaces and
    # identities hold the holders: inside a tuple, as entries of the namespace, the holder as a
    # static method there, or as instance attributes.
    "sourceless-class": (
        "frozenset(type('Entry', (), {{'parts': (_copy(h), {item}, h)}}) for h, name in zip(_HS, NAMES))"
    ),
    "sourceless-entries": (
        "frozenset(type('Entry', (), {{'V': _copy(h), 'I': {item}, 'H': h}})"
        " for h, name in zip(_HS, NAMES))"
    ),
    "sourceless-static": (
        "frozenset(type('Entry', (), {{'V': _copy(h), 'I': {item}, 'H': staticmethod(h)}})"
        " for h, name in zip(_HS, NAMES))"
    ),
    "sourceless-instance": (
        "frozenset(SourcelessPair(_copy(h), {item}, h) for h, name in zip(_HS, NAMES))"
    ),
}
_MAPPINGS = ("dict-key", "one-tuple-key", "crossed", "dict-value", "name-key")
# The placements whose dict keys hold copies, which equal copies would collapse into one key.
_KEYED = ("dict-key", "one-tuple-key", "crossed")
# The type that holds the entries: each wraps the placement's dict or frozenset.
_WRAPPERS: dict[str, str] = {
    "plain": "{container}",
    "ordered": "collections.OrderedDict({container})",
    "default": "collections.defaultdict(int, {container})",
    "proxy": "types.MappingProxyType({container})",
    "dict-subclass": "DictSub({container})",
    "counter": "collections.Counter({container})",
    "set": "set({container})",
    "frozenset-subclass": "FrozenSub({container})",
    "set-subclass": "SetSub({container})",
}
_MAPPING_WRAPPERS = ("plain", "ordered", "default", "proxy", "dict-subclass", "counter")
_SET_WRAPPERS = ("plain", "set", "frozenset-subclass", "set-subclass")

# How the stage reaches `LABELLED`, as extra source, what its partial binds and the return hint
# of `read`: through the partial itself; in `Annotated` metadata, directly or through a type
# alias, a generic alias, a `TypeVar`'s bound or default, a `NewType`, `Literal` or `Callable`
# arguments; in a pydantic field's `json_schema_extra` or a dataclass field's metadata; in the
# namespace of a class from source or of one with no source; or each holder as the attribute its
# value names, which only a `str` value can. A name computed from a value but not equal to it,
# such as `repr(v)` or `str(1)`, is a named limit of decision 3
# (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21,
# `test_shared_key_named_limits.py`), held as an expected failure below.
_ANNOTATED = "typing.Annotated[int, LABELLED]"
_ROUTES: dict[str, tuple[str, str, str]] = {
    "walk": ("", "LABELLED", "int"),
    "metadata": ("", "_HS", _ANNOTATED),
    "alias": (f"\ntype Meta = {_ANNOTATED}\n", "_HS", "Meta"),
    "generic-alias": ("", "_HS", f"list[{_ANNOTATED}]"),
    "typevar-bound": (f'\nT = typing.TypeVar("T", bound={_ANNOTATED})\n', "_HS", "T"),
    "typevar-default": (f'\nT = typing.TypeVar("T", default={_ANNOTATED})\n', "_HS", "T"),
    "newtype": (f'\nN = typing.NewType("N", {_ANNOTATED})\n', "_HS", "N"),
    "literal": ("", "_HS", "typing.Literal[LABELLED]"),
    "callable": ("", "_HS", f"typing.Callable[[{_ANNOTATED}], int]"),
    "pydantic-extra": (
        "\n\nclass Model(pydantic.BaseModel):\n"
        + "    field: int = pydantic.Field(0, json_schema_extra="
        + '{"items": [_copy(h) for h in _HS]})\n',
        "_HS",
        "Model",
    ),
    "pydantic-alias": (
        '\nModel = pydantic.create_model("Model", **{f"f{index}": (int, pydantic.Field(0, '
        + "serialization_alias=_copy(h))) for index, h in enumerate(_HS)})\n",
        "_HS",
        "Model",
    ),
    "pydantic-description": (
        '\nModel = pydantic.create_model("Model", **{f"f{index}": (int, pydantic.Field(0, '
        + "description=_copy(h))) for index, h in enumerate(_HS)})\n",
        "_HS",
        "Model",
    ),
    "dataclass-metadata": (
        "\n\n@dataclasses.dataclass\nclass Config:\n"
        + '    field: int = dataclasses.field(default=0, metadata={"items": LABELLED})\n',
        "_HS",
        "Config",
    ),
    "class-source": ("\n\nclass Registry:\n    ITEMS = LABELLED\n", "_HS", "Registry"),
    "class-sourceless": (
        '\nRegistry = type("Registry", (), {"ITEMS": LABELLED})\n',
        "_HS",
        "Registry",
    ),
    "setattr-name": (
        "\n\nclass Names:\n    pass\n\n\n_NAMES = Names()\n"
        + "for h in _HS:\n    setattr(_NAMES, _copy(h), h)\n",
        "_NAMES",
        "int",
    ),
}

_HEAD = """import collections
import contextlib
import dataclasses
import enum
import functools
import math
import sys
import types
import typing

import annotated_types
import pydantic

from pivot import Pipeline, loaders, stage

NAMES = {names!r}
_DEEP = "deep"
for _ in range({depth}):
    _DEEP = (_DEEP,)

class Box:
    pass


class Ns:
    pass


class Pair:
    def __init__(self, *parts):
        self.parts = parts


class SlotPair:
    __slots__ = ("parts",)

    def __init__(self, *parts):
        self.parts = parts


SourcelessPair = type("SourcelessPair", (), {{"__init__": Pair.__init__}})


class DictSub(dict):
    pass


class FrozenSub(frozenset):
    pass


class SetSub(set):
    pass


class Number(enum.IntEnum):
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4


class Word(enum.StrEnum):
    ONE = "one"
    TWO = "two"
    THREE = "three"
    FOUR = "four"


class UserA(pydantic.BaseModel):
    a: int = 0


class UserB(pydantic.BaseModel):
    a: int = 0


{constants}


def _leaf(value):
    return value


def _make(value):
    def _helper():
        return value

    # Named as the function a decorator wraps, so each closure shares one key.
    _helper.__qualname__ = "_helper"
    return _helper


def _make_pick(value):
    class Pick(loaders.Reader[object]):
        X = value

        def load(self, path):
            return self.X

    return Pick


def _setscale(value):
    def decorate(cls):
        cls.SCALE = value
        return cls

    return decorate


class _Meta(type):
    def __new__(mcs, name, bases, namespace, scale=0):
        namespace["SCALE"] = scale
        return super().__new__(mcs, name, bases, namespace)


class _Sub:
    def __init_subclass__(cls, scale=0, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.SCALE = scale


def _raw_scale(cls):
    cls.SCALE = cls.RAW
    return cls


class _FromRaw:
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.SCALE = cls.RAW


class _RawMeta(type):
    def __new__(mcs, name, bases, namespace):
        namespace["SCALE"] = namespace["RAW"]
        return super().__new__(mcs, name, bases, namespace)


class _Scaled:
    def __init__(self, value):
        self.value = value

    def __set_name__(self, owner, name):
        owner.SCALE = self.value


def _with_scale(value):
    class Base:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            cls.SCALE = value

    return Base


def _with_held_scale(value):
    class Base:
        SCALE = value

    return Base


class _Setters:
    def __getitem__(self, value):
        return _setscale(value)


_SETTERS = _Setters()


def _set_default(value):
    def decorate(function):
        function.__defaults__ = (value,)
        return function

    return decorate


class _Defaults:
    def __getitem__(self, value):
        return _set_default(value)


_DEFAULTS = _Defaults()


def _scale_into(namespace, value):
    namespace["SCALE"] = value
    return _keep


def _keep(function):
    return function


def _read(held):
    def _reader():
        return held.SCALE

    return _reader


def _read_model(held):
    def _reader():
        return held().read()

    return _reader


def _read_inner(held, outer):
    def _reader():
        return held, outer

    # Named as a module's function, so each closure shares one key, whatever `held` holds.
    _reader.__qualname__ = "_reader"
    return _reader


def _read_outer(held, outer):
    def _reader():
        return held.SCALE, outer

    # Named as a module's function, so each closure shares one key, whatever `held` holds.
    _reader.__qualname__ = "_reader"
    return _reader



_BOX = Box()
"""
_TAIL = """
_HS = ({holders},)


def _copy(holder):
    return {copy}


LABELLED = {container}
_BOX.ref = LABELLED
Ns.ref = LABELLED
{selfref}WIDE = {wide}
{route}


def _helper_collect(*parts):
    return repr(parts)


_BOUND = functools.partial(_helper_collect, {bound}, WIDE)


def read() -> {annotation}:
    return 0


@stage
def result() -> str:
    return str((_BOUND(), read()))


with Pipeline("probe") as pipeline:
    result()
"""

type _Values = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _Shape:
    producer: str
    kind: str
    values: _Values
    second: _Values | None
    names: bool
    placement: str
    wrapper: str
    route: str
    item: str
    depth: int
    selfref: bool
    wide: int
    moves: tuple[tuple[_Values, _Values | None], ...]
    # Whether each move gives the holders their values at run time (`__defaults__`), the source
    # keeping the first ones, rather than by a source edit.
    runtime: bool = False

    def literal(self, value: str) -> str:
        """The expression a holder's source writes: the value's own, or the module constant that
        names it."""
        if not self.names:
            return value
        return f"_N{_KINDS[self.kind].index(value)}"

    def source(self, values: _Values, second: _Values | None) -> str:
        template, copy = _PRODUCERS[self.producer]
        holders = "".join(
            template.format(
                index=index,
                x="(1,)" if self.kind == "absence" else self.literal(value),
                y="" if second is None else f", y={self.literal(second[index])}",
            )
            for index, value in enumerate(values)
        )
        constants = "".join(
            f"_N{index} = {value}\n" for index, value in enumerate(_KINDS[self.kind])
        )
        extra, bound, annotation = _ROUTES[self.route]
        container = _WRAPPERS[self.wrapper].format(
            container=_PLACEMENTS[self.placement].format(item=self.item)
        )
        return (
            _HEAD.format(
                names=_NAMES[: len(values)],
                depth=self.depth,
                constants=constants if self.names else "",
            )
            + holders
            + _TAIL.format(
                holders=", ".join(f"_H{index}" for index in range(len(values))),
                copy=copy,
                container=container,
                selfref='LABELLED["self"] = LABELLED\n' if self.selfref else "",
                wide=f'{{(_BOX, f"w{{i}}"): f"w{{i}}" for i in range({self.wide})}}'
                if self.wide
                else "()",
                route=extra,
                bound=bound,
                annotation=annotation,
            )
        )

    def held(self) -> str:
        """The `held` module whose loads a `_HELD_PRODUCERS` holder is a name of."""
        return _HELD + _HELD_PRODUCERS.get(self.producer, _HELD_PRODUCERS["module"])[0]

    def order(self, values: _Values) -> str:
        """The `order` module a `held` holder's loads take their values from, in turn."""
        return f"import math\n\nVALUES = [{', '.join(values)}]\n"

    def parts(self) -> int:
        return 8 * len(self.values) + self.depth + self.wide + 16


# The routes that need a string value: an attribute name, a pydantic alias or description.
_STRING_ROUTES = ("setattr-name", "pydantic-alias", "pydantic-description")
_STRING_KINDS = ("str", "escaped", "punctuation")
# The literals that a dict key or an attribute name takes as equal to another: `True == 1`.
_EQUAL_KEYS = {"True": "1", "False": "0"}


def _helper_key_class(literal: str) -> str:
    """The literal a dict holds `literal` under as a key, which another equal literal shares."""
    return _EQUAL_KEYS.get(literal, literal)


# What else each entry holds beside a copy: a name, which tells the holders apart; an empty tuple;
# `_BOX` or `Ns`, which refer back to the container; a new `Box()`, distinct from every other
# entry's and written alike; or a closure or a class one factory makes from the copy.
_ITEMS = ("name", "()", "_BOX", "Ns", "Box()", "_make(_copy(h))", "_make_pick(_copy(h))")
# The items distinct in every entry, whatever the copies beside them.
_DISTINCT_ITEMS = ("name", "Box()", "_make(_copy(h))", "_make_pick(_copy(h))")
# The items that capture the copy: a closure's cell and a loader's class attribute.
_CAPTURING_ITEMS = ("_make(_copy(h))", "_make_pick(_copy(h))")
# The kinds whose values are none of the scalars a module-level capture may hold in a tuple
# (`bool`, `int`, `float`, `str`, `bytes` and None).
_NON_SCALAR_KINDS = ("tuple", "nested-tuple", "frozenset", "complex", "library")


@st.composite
def _shapes(draw: st.DrawFn) -> _Shape:
    producer = draw(st.sampled_from(sorted(set(_PRODUCERS) - set(_PART_PRODUCERS))))
    kinds = _PRODUCER_KINDS.get(
        producer,
        tuple(
            kind for kind in _KINDS if kind not in ("absence", *_PARTIAL_KINDS, *_ANNOTATION_KINDS)
        ),
    )
    kind = draw(st.sampled_from(sorted(kinds)))
    literals = _KINDS[kind]
    wide = draw(st.sampled_from(_WIDTHS))
    # The widest container's cost is its width: two holders and one move check it, so the
    # committed run stays within CI's budget.
    widest = wide == _WIDTHS[-1]
    count = 2 if widest else draw(st.integers(min_value=2, max_value=4))

    def values() -> _Values:
        return tuple(draw(st.sampled_from(literals)) for _ in range(count))

    first = values()
    hypothesis.assume(len(set(first)) > 1)
    # Every code value records an absence, so only a plain value beside one makes the key eligible.
    hypothesis.assume(kind != "code" or "1" in first)
    two_keys = producer == "default" and kind != "absence" and draw(st.booleans())
    second = values() if two_keys else None
    # Different code under the second key, no plain value beside it, is not eligible and tells the
    # holders apart, so a move of both keys together is a named limit
    # (dispatch://BET-2642/comment/c5125885-202d-42ca-8868-81cb1c1edd9f).
    hypothesis.assume(kind != "code" or second is None or "1" in second or len(set(second)) == 1)
    # The module constants that name the values come before the functions code values name.
    names = (
        kind not in ("absence", "code")
        and producer not in _HELD_PRODUCERS
        and not (kind in _ENUM_KINDS and producer in _FACTORY_READ_PRODUCERS)
        and draw(st.booleans())
    )
    placements = _UNHASHED_PLACEMENTS if producer in _UNHASHABLE_PRODUCERS else _PLACEMENTS
    placement = draw(st.sampled_from(sorted(placements)))
    wrapper = draw(st.sampled_from(_MAPPING_WRAPPERS if placement in _MAPPINGS else _SET_WRAPPERS))
    # Pivot reads an `OrderedDict` only with keys whose order it can write.
    hypothesis.assume(wrapper != "ordered" or placement == "name-key")
    routes = [
        route
        for route in _ROUTES
        if route not in _STRING_ROUTES
        or (kind in _STRING_KINDS and producer not in _WRAPPING_PRODUCERS)
    ]
    route = draw(st.sampled_from(routes))
    # A model's JSON schema writes its fields' extra, which holds the copies alone there.
    hypothesis.assume(route != "pydantic-extra" or kind in _JSON_KINDS)
    hypothesis.assume(route != "literal" or wrapper in ("plain", "frozenset-subclass"))
    hypothesis.assume(route != "literal" or placement not in _MAPPINGS)
    depth = draw(st.sampled_from((0, 2, 999, 1500, 4000)))
    # A closure's cell or a loader's class attribute that holds a dict copy is a capture main
    # (90a763ee) refuses, as the head does: `captures non-scalar variable`; so is a closure's cell
    # that holds an enum member, a copy of an enum kind's value or of an enum holder's.
    members = kind in _ENUM_KINDS or producer == "class-enum"
    items = [
        item
        for item in (*_ITEMS, "_DEEP" if depth else "()")
        if (producer not in _UNHASHABLE_PRODUCERS or item not in _CAPTURING_ITEMS)
        and not (members and item == "_make(_copy(h))")
    ]
    item = draw(st.sampled_from(items))
    # A partial's copy is its arguments, a tuple that holds the value, so a closure's cell or a
    # loader's class attribute that captures it holds a value other than a tuple of scalars where
    # the value is no scalar: a capture main (90a763ee) refuses, as the head does
    # (`_check_non_scalar_capture`, `captures non-scalar variable`).
    hypothesis.assume(
        not (producer == "partial" and item in _CAPTURING_ITEMS and kind in _NON_SCALAR_KINDS)
    )
    # Equal copies beside equal items would be one dict key, and equal names one attribute, so
    # which holders the stage reaches would follow the values: a change of structure, which the
    # value-blind graph must see (`conftest.rewired_relations`), not a move. Every absence's copy
    # is taken at import, before the run-time defaults, so its copies are all equal, as are those
    # of `_EQUAL_COPY_PRODUCERS`.
    collapsing = (
        route == "setattr-name"
        or placement == "one-tuple-key"
        or (placement in _KEYED and item not in _DISTINCT_ITEMS)
    )
    selfref = (
        placement in _MAPPINGS
        and wrapper in ("plain", "ordered", "default", "dict-subclass")
        and draw(st.booleans())
    )
    # A run-time move permutes the values: the copies are taken at import, so values drawn again
    # at run time would leave them equal to no observation, a literal's case.
    runtime = producer == "default" and kind != "absence" and draw(st.booleans())
    moves = list[tuple[_Values, _Values | None]]()
    for _ in range(1 if widest else draw(st.integers(min_value=1, max_value=2))):
        if runtime or draw(st.booleans()):
            permutation = draw(st.permutations(range(count)))
            moved = tuple(first[index] for index in permutation)
            moved_second = None if second is None else tuple(second[i] for i in permutation)
        else:
            moved, moved_second = values(), values() if two_keys else None
        moves.append((moved, moved_second))
    for moved, _ in [(first, second), *moves]:
        distinct = (
            len(set(map(_helper_key_class, moved))) == len(moved)
            and kind != "absence"
            and producer not in _EQUAL_COPY_PRODUCERS
        )
        hypothesis.assume(distinct or not collapsing)
    return _Shape(
        producer,
        kind,
        first,
        second,
        names,
        placement,
        wrapper,
        route,
        item,
        depth,
        selfref,
        wide,
        tuple(moves),
        runtime,
    )


@dataclasses.dataclass
class _Fingerprint:
    blind: list[str]
    exact: list[str]
    fallback: bool
    visits: int
    written: int
    entries: dict[str, str]
    observations: dict[str, frozenset[str]]
    text: int
    manifest: dict[str, str]
    warnings: list[str]


@dataclasses.dataclass
class _Tally:
    """What the stand-ins for `_FormBuilder.enter` and `json.dumps` saw in one fingerprint: how
    many values the form builders entered, and each text `json.dumps` wrote. They are plain
    wrappers, not spies: a spy binds the signature of each call, which took most of the time of a
    wide shape's fingerprint, whose builders enter and dump hundreds of thousands of times."""

    visits: int = 0
    texts: list[str] = dataclasses.field(default_factory=list[str])


def _helper_counted_enter(
    builder: object, tally: _Tally, enter: typing.Callable[[object, object], object], value: object
) -> object:
    """`_FormBuilder.enter` of `builder` for `value`, counted in `tally`."""
    tally.visits += 1
    return enter(builder, value)


def _helper_recorded_dumps(
    tally: _Tally, dumps: typing.Callable[..., str], *args: object, **kwargs: object
) -> str:
    """The text `json.dumps` writes for its arguments, kept in `tally`."""
    text = dumps(*args, **kwargs)
    tally.texts.append(text)
    return text


def _helper_fingerprint(
    route: source_races.Route,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
    values: _Values,
    second: _Values | None,
) -> _Fingerprint:
    """The stage's certificates after loading `shape`'s source for `values` and giving each
    `present` holder its default at run time: the value-blind graph's with each holder pinned to
    its place in `_HS`, by identity, which no move changes where two loads of one source would
    share a name and a line; the exact graph's; whether the orbit check found a symmetry; how many
    values its form builders visited; how many characters `json.dumps` wrote, which every text of
    a form takes, whoever writes it; the manifest's `values:` entries; each eligible key's
    observations; the length of the text the walk writes for the partial that binds the
    container; the manifest; and each warning the fingerprint logged."""
    project = route.path.parent
    (project / "order.py").write_text(shape.order(values))
    monkeypatch.delitem(sys.modules, "order", raising=False)
    held = source_races.Route(project, "held", "project")
    held.write(shape.held().encode())
    loads = types.ModuleType("held_loads")
    vars(loads)["LOADS"] = [
        held.load(monkeypatch) for _ in values if shape.producer in _HELD_PRODUCERS
    ]
    monkeypatch.setitem(sys.modules, "held_loads", loads)
    if shape.runtime:
        route.write(shape.source(shape.values, shape.second).encode())
    else:
        route.write(shape.source(values, second).encode())
    module = route.load(monkeypatch)
    pins = dict[int, int]()
    for place, (holder, value) in enumerate(zip(module._HS, values, strict=True)):
        pins[id(holder)] = place
        # A `held` reader's holder is the name it reads in its load of `held`, a loader's the
        # base its class reads `X` from, and a class producer's the owner its reader captures or
        # a base of it, which a base call makes.
        for name in ("Holder", "HOLDER"):
            owner = getattr(holder, "__globals__", {}).get(name)
            if owner is not None:
                pins[id(owner)] = place
        if shape.producer == "loader":
            pins[id(type(holder).__bases__[0])] = place
        if shape.producer in _CLASS_PRODUCERS:
            held = holder.__closure__[0].cell_contents
            for owner in (held, *getattr(held, "__bases__", ())):
                pins[id(owner)] = place
        if value == "present":
            holder.__defaults__ = (2,)
        if shape.runtime:
            written = (value,) if second is None else (value, second[place])
            holder.__defaults__ = tuple(_helper_value(module, literal) for literal in written)
    info = typing.cast("api.RegistryStageInfo", module.pipeline.get_stage("probe/result"))
    text = len(fingerprint._partial_forms(module._BOUND)[0].text)
    recorder = relation_checks.RelationRecorder(
        fingerprint._relation_graph,
        functools.partial(_helper_place, pins),
        (relation_checks.unproduced_writes,),
        deferred=True,
    )
    patched = mocker.patch.object(fingerprint, "_relation_graph", recorder)
    orbits = mocker.spy(fingerprint, "_relation_orbit_fallback")
    rendered = mocker.spy(fingerprint._RelationRendering, "render")
    warned = mocker.spy(fingerprint._logger, "warning")
    tally = _Tally()
    try:
        with pytest.MonkeyPatch.context() as counting:
            counting.setattr(
                fingerprint._FormBuilder,
                "enter",
                functools.partialmethod(
                    _helper_counted_enter, tally, fingerprint._FormBuilder.enter
                ),
            )
            counting.setattr(
                json, "dumps", functools.partial(_helper_recorded_dumps, tally, json.dumps)
            )
            manifest = api.stage_fingerprint(
                "probe/result", info, use_manifest_cache=False
            ).manifest
    finally:
        for mock in (patched, orbits, rendered, warned):
            mocker.stop(mock)
    recorder.finish()
    assert not recorder.misses, f"Relation graph checks found: {recorder.misses[:5]}"
    certificates = dict[bool, list[str]]({True: [], False: []})
    observations = dict[str, frozenset[str]]()
    for graph in recorder.graphs:
        certificates[graph.blind].append(
            fingerprint._canonical_relation_digest(graph.local, graph.edges)
        )
        for key, found in graph.observations.items():
            observations[key] = observations.get(key, frozenset[str]()) | found
    return _Fingerprint(
        sorted(certificates[True]),
        sorted(certificates[False]),
        any(found is not None for found in orbits.spy_return_list),
        tally.visits,
        relation_checks.characters(tally.texts, rendered),
        {key: value for key, value in manifest.items() if key.startswith("values:")},
        observations,
        text,
        manifest,
        [
            logging.makeLogRecord({"msg": call.args[0], "args": call.args[1:]}).getMessage()
            for call in warned.call_args_list
        ],
    )


def _helper_place(pins: dict[int, int], owner: object) -> int | None:
    """The place in `_HS` of the holder that `owner` is or that names it (`pins`, by identity)."""
    return pins.get(id(owner))


def _helper_value(module: types.ModuleType, literal: str) -> object:
    """The value a literal of `_KINDS` writes, evaluated in `module`, whose names it may read."""
    return eval(literal, vars(module))  # noqa: S307 - a literal of `_KINDS`


def _helper_moves_keep_the_value_blind_graph(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """P1 to P4 of the module docstring, for one shape and each of its moves."""
    monkeypatch.syspath_prepend(str(root))
    route = source_races.Route(root, "pipeline", "project")
    before = _helper_fingerprint(route, monkeypatch, mocker, shape, shape.values, shape.second)
    assert before.blind, "A stage with a shared eligible key builds a value-blind graph"
    again = _helper_fingerprint(route, monkeypatch, mocker, shape, shape.values, shape.second)
    assert (again.blind, again.exact) == (before.blind, before.exact), "P4: warm differs from cold"
    visits = 64 * shape.parts() + 4096
    # A deep value's text grows with its depth, and a key that refers back to the container
    # holds the container's text, so a bound linear in the parts and in the text the stage's own
    # walk writes for its partial admits each text written a bounded number of times, and no
    # text written once per level.
    characters = 2048 * shape.parts() + 64 * before.text + 65536
    for result in (before, again):
        assert result.visits <= visits, f"P3: {result.visits} values visited, bound {visits}"
        assert result.written <= characters, f"P3: {result.written} characters, bound {characters}"
    for moved, moved_second in shape.moves:
        after = _helper_fingerprint(route, monkeypatch, mocker, shape, moved, moved_second)
        assert after.visits <= visits, f"P3: {after.visits} values visited, bound {visits}"
        assert after.written <= characters, f"P3: {after.written} characters, bound {characters}"
        # The manifest's `values:` entry records each eligible key's observations, so a move that
        # changes them, as True and False moved to True and 1 does, changes the manifest whatever
        # the value-blind graph does (ruling C,
        # dispatch://BET-2642/comment/4027dc53-d5d3-458b-b1c9-1716b26c4f09).
        changed = [
            key
            for key in before.observations.keys() | after.observations.keys()
            if before.observations.get(key) != after.observations.get(key)
        ]
        permuted = sorted(zip(moved, moved_second or moved, strict=True)) == sorted(
            zip(shape.values, shape.second or shape.values, strict=True)
        )
        # Every code value records an absence, so a move that changes which code the holders hold
        # keeps the observations, and is no move along a symmetry: the exact graph reaches the
        # new code instead.
        if not changed and (permuted or shape.kind != "code"):
            assert after.blind == before.blind, f"P1: the value-blind graph followed {moved}"
        elif not changed:
            assert after.exact != before.exact, f"P1: the exact graph missed the code of {moved}"
        for key in changed:
            entry = f"values:{key}"
            assert before.entries.get(entry) != after.entries.get(entry), (
                f"P1: {moved} changed the observations of {key}, but not its values: entry"
            )
        if permuted and (before.fallback or after.fallback):
            assert after.exact == before.exact, f"P2: a needless fallback for {moved}"


_PLAIN = _Shape(
    producer="default",
    kind="int",
    values=("1", "2"),
    second=None,
    names=False,
    placement="dict-key",
    wrapper="plain",
    route="walk",
    item="()",
    depth=0,
    selfref=False,
    wide=0,
    moves=(),
)


def _helper_shape(kind: str, values: _Values, moved: _Values, **axes: typing.Any) -> _Shape:
    """A shape with the plainest axes but those named."""
    return dataclasses.replace(_PLAIN, kind=kind, values=values, moves=((moved, None),), **axes)


# Holders in the instances of a class with no source, reached through metadata, each instance in a
# set also holding `_BOX`: a report with no form of its own names that class before the report
# that labels it.
_SOURCELESS_METADATA = _helper_shape(
    "int", ("1", "2"), ("2", "1"), placement="sourceless-instance", item="_BOX", route="metadata"
)
# One shape of each class the value-blind graph can follow, run on every run so a sample that
# draws none of them still checks it: entries ordered by their copies inside a form the graph
# labels as text; holders reached through sibling sets that tie; holders in a class with no source
# and in its instance, in metadata too, where a report with no form of its own names that class
# before the report that labels it; copies of an enum member or a library function, whose
# observation text is no form's text; and code values: a class beside copies of it, also in a
# class with no source, as an entry of its namespace beside the holder or its static method, and
# in metadata, a function in a container a wide one reaches again through `_BOX`, and a partial
# beside copies of it.
_CLASSES = (
    _helper_shape("bool", ("True", "False"), ("False", "True"), route="metadata", item="name"),
    _helper_shape("int", ("1", "1", "2"), ("1", "2", "1"), placement="nested-set"),
    _helper_shape("str", ("'a'", "'b'"), ("'b'", "'a'"), placement="sourceless-class"),
    _helper_shape("str", ("'a'", "'b'"), ("'b'", "'a'"), placement="sourceless-instance"),
    _SOURCELESS_METADATA,
    _helper_shape("intenum", ("Number.ONE", "Number.TWO"), ("Number.TWO", "Number.ONE")),
    _helper_shape(
        "strenum",
        ("Word.ONE", "Word.TWO"),
        ("Word.TWO", "Word.ONE"),
        placement="set-member",
        route="metadata",
    ),
    _helper_shape(
        "library",
        ("math.floor", "math.ceil"),
        ("math.ceil", "math.floor"),
        placement="dict-value",
        item="name",
    ),
    _helper_shape("code", ("Pair", "1"), ("1", "Pair"), placement="set-member"),
    _helper_shape(
        "code", ("1", "_leaf"), ("_leaf", "1"), placement="dict-value", item="name", wide=200
    ),
    _helper_shape("code", ("Pair", "1"), ("1", "Pair"), placement="sourceless-class"),
    _helper_shape(
        "code",
        ("Pair", "1"),
        ("1", "Pair"),
        placement="sourceless-instance",
        item="Box()",
        route="metadata",
    ),
    _helper_shape("code", ("1", "Pair"), ("Pair", "1"), placement="sourceless-entries"),
    _helper_shape(
        "code", ("_leaf", "1"), ("1", "_leaf"), placement="sourceless-static", route="metadata"
    ),
    _helper_shape(
        "code",
        ("functools.partial(_leaf)", "1"),
        ("1", "functools.partial(_leaf)"),
        placement="set-member",
    ),
    _helper_shape(
        "code",
        ("1", "functools.partial(_leaf)"),
        ("functools.partial(_leaf)", "1"),
        placement="dict-key",
        route="metadata",
    ),
)
type _Test = typing.Callable[..., None]


def _helper_classes(test: _Test) -> _Test:
    """`test` with each shape of `_CLASSES` as an explicit example."""
    for shape in _CLASSES:
        test = hypothesis.example(shape=shape)(test)
    return test


@_SETTINGS
@hypothesis.given(shape=_shapes())
@_helper_classes
def test_a_move_of_eligible_values_keeps_the_value_blind_graph_and_fires_no_needless_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """P1 to P4 of the module docstring, for one generated shape and each of its moves."""
    _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, shape)


# `SourcelessPair` as `_HEAD` writes it, and with one hash for every instance, so a set of them
# iterates in the order they are made; and the generator expression that makes the
# `sourceless-instance` placement's members, and that expression reversed.
_SOURCELESS_PAIR = 'SourcelessPair = type("SourcelessPair", (), {"__init__": Pair.__init__})'
_ONE_HASH_PAIR = (
    'SourcelessPair = type("SourcelessPair", (), '
    + '{"__init__": Pair.__init__, "__hash__": lambda self: 0})'
)
_MEMBERS_FORWARD = "for h, name in zip(_HS, NAMES))"
_MEMBERS_BACKWARD = "for h, name in reversed(tuple(zip(_HS, NAMES))))"


@dataclasses.dataclass(frozen=True)
class _MemberOrderShape(_Shape):
    """A `sourceless-instance` shape whose set members share one hash, so the set holds them in
    the order they are made: the holders' order, or that order reversed where `backward`."""

    backward: bool = False

    @typing.override
    def source(self, values: _Values, second: _Values | None) -> str:
        text = super().source(values, second)
        assert text.count(_SOURCELESS_PAIR) == 1, "The prelude writes `SourcelessPair` once"
        assert text.count(_MEMBERS_FORWARD) == 1, "The placement makes the members once"
        text = text.replace(_SOURCELESS_PAIR, _ONE_HASH_PAIR)
        return text.replace(_MEMBERS_FORWARD, _MEMBERS_BACKWARD) if self.backward else text


def test_the_order_of_set_members_changes_neither_relation_graph(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Holders in the instances of a class with no source, reached through metadata, each
    instance in a set also holding `_BOX` (`_SOURCELESS_METADATA`), whose instances share one
    hash, so the set iterates in the order they are made: the report with no form of its own
    that names their class comes before the report that labels it in one order and not in the
    other. The value-blind and the exact graph's certificates are the same in both orders, each
    made twice."""
    monkeypatch.syspath_prepend(str(same_stat_project))
    route = source_races.Route(same_stat_project, "pipeline", "project")
    fields = {
        field.name: getattr(_SOURCELESS_METADATA, field.name)
        for field in dataclasses.fields(_Shape)
    }
    certificates = dict[tuple[bool, int], tuple[tuple[str, ...], tuple[str, ...]]]()
    for run in range(2):
        for backward in (False, True):
            shape = _MemberOrderShape(**fields, backward=backward)
            result = _helper_fingerprint(
                route, monkeypatch, mocker, shape, shape.values, shape.second
            )
            certificates[backward, run] = (tuple(result.blind), tuple(result.exact))
    assert len(set(certificates.values())) == 1, f"Certificates by order and run: {certificates}"


# One shape of each class or function holder whose source writes the value, run on every run
# with an id of its own: a top-level unpacking and an augmented assignment, a binding inside each
# block or as each target, code the class statement runs that copies `RAW`, writes the namespace
# or makes a base, a module function's default its decorator writes, a method's default in its
# class, a factory's function or class whose default, cell or attribute is a literal or a name
# the factory binds (and its decorator's argument), an enum that holds its own members, a
# decorator's argument, a metaclass's and an `__init_subclass__` keyword, and a pydantic model's
# field default, builtin and model annotation, `Annotated` metadata and `model_config`.
_CLASS_HOLDERS = [
    pytest.param(
        _helper_shape(
            "int", ("1", "2"), ("2", "1"), producer="class-unpacking", placement="set-member"
        ),
        id="class-unpacking",
    ),
    pytest.param(
        _helper_shape("int", ("1", "2", "3"), ("3", "1", "2"), producer="class-augmented"),
        id="class-augmented",
    ),
    *(
        pytest.param(
            _helper_shape("int", ("1", "2"), ("2", "1"), producer=producer, placement="set-member"),
            id=producer,
        )
        for producer in (
            "class-if",
            "class-for",
            "class-while",
            "class-match",
            "class-try",
            "class-with",
            "class-for-target",
            "class-with-as",
            "class-raw-decorator",
            "class-raw-init-subclass",
            "class-raw-metaclass",
            "class-set-name",
            "class-base-call",
            "class-base-holder",
            "class-subscript-decorator",
            "class-method-decorator",
            *_DEFAULT_WRITERS,
        )
    ),
    *(
        pytest.param(
            _helper_shape("int", ("1", "2"), ("2", "1"), producer=producer, placement="set-member"),
            id=producer.replace("enclosing", "factory"),
        )
        for producer in (
            "enclosing-class-body",
            "enclosing-class-decorator",
            "enclosing-function-default",
            "enclosing-function-cell",
        )
    ),
    pytest.param(
        _helper_shape(
            "int", ("1", "2"), ("2", "1"), producer="enclosing-method", placement="set-member"
        ),
        id="class-method-default",
    ),
    pytest.param(
        _helper_shape(
            "int", ("1", "2"), ("2", "1"), producer="enclosing-factory", route="metadata"
        ),
        id="factory-default-int",
    ),
    pytest.param(
        _helper_shape(
            "intenum",
            ("Number.ONE", "Number.TWO"),
            ("Number.TWO", "Number.ONE"),
            producer="enclosing-factory",
            placement="set-member",
        ),
        id="factory-default-enum",
    ),
    pytest.param(
        _helper_shape(
            "int",
            ("1", "2"),
            ("2", "1"),
            producer="enclosing-factory",
            placement="set-member",
            names=True,
        ),
        id="factory-default-global",
    ),
    pytest.param(
        _helper_shape("int", ("1", "2"), ("2", "1"), producer="class-enum", placement="set-member"),
        id="class-enum-members",
    ),
    pytest.param(
        _helper_shape("str", ("'a'", "'b'"), ("'b'", "'a'"), producer="class-decorator"),
        id="class-decorator",
    ),
    pytest.param(
        _helper_shape(
            "int", ("1", "2"), ("2", "1"), producer="class-metaclass", placement="set-member"
        ),
        id="class-metaclass",
    ),
    pytest.param(
        _helper_shape(
            "int", ("1", "2"), ("2", "1"), producer="class-init-subclass", route="metadata"
        ),
        id="class-init-subclass",
    ),
    pytest.param(
        _helper_shape("int", ("1", "2"), ("2", "1"), producer="class-pydantic-field", item="name"),
        id="pydantic-field-default",
    ),
    pytest.param(
        _helper_shape(
            "annotation",
            ("int", "float"),
            ("float", "int"),
            producer="class-pydantic-annotation",
            placement="set-member",
        ),
        id="pydantic-annotation-builtin",
    ),
    pytest.param(
        _helper_shape(
            "model-annotation",
            ("UserA | None", "UserB | None"),
            ("UserB | None", "UserA | None"),
            producer="class-pydantic-model-annotation",
            placement="set-member",
        ),
        id="pydantic-annotation-model",
    ),
    pytest.param(
        _helper_shape(
            "int",
            ("0", "5"),
            ("5", "0"),
            producer="class-pydantic-metadata",
            placement="set-member",
        ),
        id="pydantic-annotated-metadata",
    ),
    pytest.param(
        _helper_shape(
            "str",
            ("'a'", "'b'"),
            ("'b'", "'a'"),
            producer="class-pydantic-config",
            placement="dict-value",
        ),
        id="pydantic-config",
    ),
]


@pytest.mark.parametrize("shape", _CLASS_HOLDERS)
def test_a_move_of_eligible_values_its_holders_source_writes_keeps_the_value_blind_graph(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """P1 to P4 of the module docstring, for one shape of a holder whose source writes its value,
    and its move."""
    _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, shape)


# A dataclass field's defaults True and False, moved to True and 1, which `values:` records as
# other observations, or permuted, which keeps them.
_BOOL_INT_MOVES = [
    pytest.param(("True", "1"), id="changed-observations"),
    pytest.param(("False", "True"), id="permutation"),
]


@pytest.mark.parametrize("moved", _BOOL_INT_MOVES)
def test_a_move_keeps_the_value_blind_graph_or_changes_the_values_entry(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    moved: _Values,
) -> None:
    """P1 to P4 of the module docstring for a move that changes the holders' observations, as
    `True` and `1` are other texts, so its `values:` entry must change, and for one that keeps
    them, so its value-blind graph must not."""
    shape = _helper_shape(
        "bool-int",
        ("True", "False"),
        moved,
        producer="dataclass-field",
        placement="dict-value",
        item="name",
    )
    _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, shape)


def test_keys_computed_from_values_are_a_named_limit(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A dict key computed from a holder's value, `str(v) + "!"`, equals no observation, so the
    value-blind graph does not mask it, and it moves with the value: P1 fails by design
    (dispatch://BET-36/comment/737ee864-d974-4fea-8953-08947e969d21), and any other failure
    fails the test."""
    shape = _helper_shape("int", ("1", "2"), ("2", "1"))
    computed = dataclasses.replace(shape, item="str(_copy(h)) + '!'")
    with pytest.raises(AssertionError, match=r"^P1: "):
        _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, computed)


@hypothesis.settings(_SETTINGS, max_examples=30)
@hypothesis.given(shape=_shapes())
def test_equal_observations_write_no_values_entry_and_take_no_fallback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """Holders that all observe one value under their shared key, in every generated shape, leave
    the key ineligible: the stage writes no `values:` entry, draws no value-blind graph and takes
    no fallback, a refused relation digest's included, as a stage with no shared key would."""
    equal = dataclasses.replace(
        shape,
        values=(shape.values[0],) * len(shape.values),
        second=None if shape.second is None else (shape.second[0],) * len(shape.second),
        moves=(),
    )
    monkeypatch.syspath_prepend(str(same_stat_project))
    route = source_races.Route(same_stat_project, "pipeline", "project")
    found = _helper_fingerprint(route, monkeypatch, mocker, equal, equal.values, equal.second)
    assert not found.entries, f"Equal observations wrote {sorted(found.entries)}"
    assert not (found.blind or found.fallback), "Equal observations drew a value-blind graph"
    refused = [message for message in found.warnings if _REFUSED in message]
    assert not refused, f"Equal observations refused the relation digest: {refused}"


# A copy of a part of an observation of each kind: a field of `cache_parameters()`, a field of a
# `model_config` and the element of a default that is a tuple; each move permutes the values, so
# it keeps the observations P1 binds.
_PARTS = (
    _helper_shape("int", ("1", "3"), ("3", "1"), producer="cache-parameters", item="name"),
    _helper_shape(
        "escaped",
        ('"a\\nb"', '"\\u00e9"'),
        ('"\\u00e9"', '"a\\nb"'),
        producer="model-config-field",
        item="name",
    ),
    _helper_shape("int", ("1", "2"), ("2", "1"), producer="default-element", item="name"),
)


@pytest.mark.parametrize("shape", _PARTS, ids=[shape.producer for shape in _PARTS])
def test_copies_of_a_part_of_an_observation_are_a_named_limit(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    shape: _Shape,
) -> None:
    """A key that copies a part of an observation, not all of it, equals no observation, so the
    value-blind graph does not mask it, and it moves with the value: P1 fails by design
    (dispatch://BET-2642/comment/db80b58a-a527-415a-8121-ea2d2edf8f12, BET-1969), and any other
    failure fails the test."""
    with pytest.raises(AssertionError, match=r"^P1: "):
        _helper_moves_keep_the_value_blind_graph(same_stat_project, monkeypatch, mocker, shape)


# Each producer through `metadata`, and the `default` producer through each other route but
# `setattr-name`, each with the first kind the producer takes, or a string where the route needs
# one. No producer takes a library function first, and most write one in an `ext:` entry, which
# no other kind gives, so each producer that takes one also does so through `metadata`.
_BUILDS = [
    *(
        (producer, "metadata", _PRODUCER_KINDS.get(producer, ("int",))[0])
        for producer in _PRODUCERS
    ),
    *(
        ("default", way, "str" if way in _STRING_ROUTES else _PRODUCER_KINDS["default"][0])
        for way in _ROUTES
        if way not in ("metadata", "setattr-name")
    ),
    *(
        (producer, "metadata", "library")
        for producer in _PRODUCERS
        if "library" in _PRODUCER_KINDS.get(producer, ())
    ),
]


@pytest.mark.parametrize(
    ("producer", "way", "kind"),
    [pytest.param(*build, id="-".join(build)) for build in _BUILDS],
)
def test_each_producer_and_route_builds_a_value_blind_graph(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: pytest_mock.MockerFixture,
    producer: str,
    way: str,
    kind: str,
) -> None:
    """Each producer gives its holders a shared eligible key, and each route keeps it, so no
    axis of the generator tests only stages with no value-blind graph."""
    monkeypatch.syspath_prepend(str(same_stat_project))
    route = source_races.Route(same_stat_project, "pipeline", "project")
    values = _KINDS[kind][:2]
    shape = _helper_shape(
        kind, values, values[::-1], producer=producer, route=way, placement="dict-value"
    )
    found = _helper_fingerprint(route, monkeypatch, mocker, shape, values, None)
    assert found.blind, f"{producer} through {way} builds no value-blind graph"
