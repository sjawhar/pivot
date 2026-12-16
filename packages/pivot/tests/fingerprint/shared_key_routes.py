"""Sources, keys and checks that several shared-key test modules share: the pipelines of two
same-code holders told apart by state the walk does not read, each holder kind's source, and the
check of a stage's fresh and cache-enabled manifests and fallback warnings."""

from __future__ import annotations

import pytest

from pivot import api

PIPELINE_SOURCE = b"""from pivot import Pipeline, stage

class Token:
    pass

def _helper_collect(readers):
    return sum(reader() for reader in readers)

_BOUND = None

@stage
def result() -> str:
    return str(_BOUND())

with Pipeline("probe") as pipeline:
    result()
"""


VALUE_KEY = "values:default:held.marker.value"


FALLBACK = "Using non-deterministic fallback"


METADATA_ORDER_SOURCE = b"METAS = []\n"


def fallback_count(caplog: pytest.LogCaptureFixture) -> int:
    count = sum(FALLBACK in record.getMessage() for record in caplog.records)
    caplog.clear()
    return count


def metadata_manifest(
    info: api.RegistryStageInfo,
    caplog: pytest.LogCaptureFixture,
    fallbacks: int,
    value_key: str | None = VALUE_KEY,
) -> dict[str, str]:
    """The fresh manifest, after checking that each fingerprint warned of the fallback `fallbacks`
    times and that a cache-enabled fingerprint, a second call outside a pipeline's memo, gives the
    same manifest, or, where the stage takes the fallback, the same keys and the same entries but
    for those `_has_values_entries` counts, whose labelled `values:` entry differs, as each
    fingerprint draws its own label. `value_key`, unless None, is a `values:` key the manifest
    must hold."""
    fallback_count(caplog)
    fresh = api.stage_fingerprint("probe/result", info, use_manifest_cache=False).manifest
    assert fallback_count(caplog) == fallbacks
    cached = api.stage_fingerprint("probe/result", info, use_manifest_cache=True).manifest
    assert fallback_count(caplog) == fallbacks
    assert not any(key.startswith("unreadable-source:") for key in fresh)
    assert value_key is None or value_key in fresh, "Both holders must have eligible observations"
    if fallbacks:
        labelled = {key for key in fresh if key.startswith("values:") or ":values:" in key}
        assert cached.keys() == fresh.keys()
        assert {key: value for key, value in cached.items() if key not in labelled} == {
            key: value for key, value in fresh.items() if key not in labelled
        }
        drawn = [value_key] if value_key is not None else sorted(labelled)
        assert any(cached[key] != fresh[key] for key in drawn), (
            "Each fingerprint of a fallback stage must draw its own label"
        )
    else:
        assert cached == fresh, "A cache-enabled fingerprint must equal the fresh one"
    return fresh


HOLDERS_PIPELINE_TEMPLATE = """import functools

from pivot import Pipeline, stage

A = 1
B = 2


def make(value, tag):
    def _helper():
        return value

    _helper.tag = tag
    return _helper


def make_offset(value, tag):
    def _helper():
        return value + 0

    _helper.tag = tag
    return _helper


{holders}


def _helper_collect(helpers):
    return sum(helper() * (1 if helper.tag == "left" else 2) for helper in helpers)


def _helper_sum(helpers):
    return sum(helper() for helper in helpers)


def _helper_members(pairs):
    return sum(helper() * (1 if helper.tag == "left" else 2) for _, helper in pairs)


def _helper_held_keys(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key() * value * (1 if key.tag == "left" else 2) for key, value in items)


def _helper_keyed(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key * helper() * (1 if helper.tag == "left" else 2) for key, helper in items)


def _helper_valued(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(helper() * (1 if helper.tag == "left" else 2) for _, helper in items)


def _helper_boxed(entries):
    items = entries.items() if type(entries) is dict else entries
    return sum(key[0] * helper() * (1 if helper.tag == "left" else 2) for key, helper in items)


def _helper_named(entries):
    return sum(helper() * (1 if name == "left" else 2) for name, helper in entries.items())


def _helper_with_mode(helpers):
    pair = Holder.MODE.value
    return sum(
        helper() * (1 if helper.tag == "left" else 2) for helper in helpers if helper in pair
    )


def _helper_named_sizes(entries):
    return sum(
        helper.cache_parameters()["maxsize"] * (1 if name == "left" else 2)
        for name, helper in entries.items()
    )


_BOUND = functools.partial({collect}, {container})


@stage
def result() -> str:
    return str(_BOUND())


with Pipeline("probe") as pipeline:
    result()
"""


TAGGED_DEFAULT_HOLDERS = """def _helper(x={first}):
    return x


_helper.tag = "left"
_H0 = _helper


def _helper(x={second}):
    return x


_helper.tag = "right"
_H1 = _helper"""


UNTAGGED_DEFAULT_HOLDERS = """def _helper(x={first}):
    return x


_H0 = _helper


def _helper(x={second}):
    return x


_H1 = _helper"""


BODY_CONSTANT_HOLDERS = """def _helper(x={first}):
    return x * 1


_H0 = _helper


def _helper(x={second}):
    return x * 2


_H1 = _helper"""


CACHED_HOLDERS = """@functools.lru_cache(maxsize={first})
def _helper():
    return 0


_H0 = _helper


@functools.lru_cache(maxsize={second})
def _helper():
    return 0


_H1 = _helper"""


LAMBDA_HOLDERS = """_H0 = lambda x={first}: x
_H0.tag = "left"
_H1 = lambda x={second}: x
_H1.tag = "right\""""


# The tagged defaults also held, as a frozenset, by an enum member a class attribute holds: the
# walk reaches that frozenset's members through the member's value (`enum-value`).
ENUM_PAIR_HOLDERS = (
    TAGGED_DEFAULT_HOLDERS
    + """


import enum


class Mode(enum.Enum):
    PAIR = frozenset((_H0, _H1))


class Holder:
    MODE = Mode.PAIR"""
)


# Each kind: the module code that binds the holders `_H0` and `_H1`, and the source expression of
# each value from 1 up, which the code writes as `{first}` and `{second}`. Only the `tag` of the
# closures, the tagged defaults and the lambdas tells their holders apart, and the pipeline reads
# no `tag`.
HOLDER_KINDS = {
    "default-literal": (TAGGED_DEFAULT_HOLDERS, ("1", "2")),
    "default-name": (TAGGED_DEFAULT_HOLDERS, ("A", "B")),
    "closure": ('_H0 = make({first}, "left")\n_H1 = make({second}, "right")', ("1", "2")),
    "offset-closure": (
        '_H0 = make({first}, "left")\n_H1 = make_offset({second}, "right")',
        ("1", "2"),
    ),
    "untagged-default": (UNTAGGED_DEFAULT_HOLDERS, ("1", "2")),
    "body-constant": (BODY_CONSTANT_HOLDERS, ("1", "2")),
    "lru-cache": (CACHED_HOLDERS, ("1", "2")),
    "lambda-literal": (LAMBDA_HOLDERS, ("1", "2")),
    "lambda-name": (LAMBDA_HOLDERS, ("A", "B")),
    "enum-pair": (ENUM_PAIR_HOLDERS, ("1", "2")),
}


FORWARD_REVERSE = [
    pytest.param((1, 2), (2, 1), id="forward"),
    pytest.param((2, 1), (1, 2), id="reverse"),
]


KEYED_OUTPUTS = {(1, 2): "9", (2, 1): "6"}


DEFAULT_VALUE_KEY = "values:default:pipeline._helper.x"


def holders_source(kind: str, values: tuple[int, int], collect: str, container: str) -> str:
    holders, expressions = HOLDER_KINDS[kind]
    first, second = (expressions[value - 1] for value in values)
    return HOLDERS_PIPELINE_TEMPLATE.format(
        holders=holders.format(first=first, second=second), collect=collect, container=container
    )
