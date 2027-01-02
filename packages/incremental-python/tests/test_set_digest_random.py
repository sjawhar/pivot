"""Random nested values: the digest is the same for equal ones whatever the order of their sets, and another one for others."""

from __future__ import annotations

import random
import struct
from typing import Any

import pytest

import set_values

hypothesis = pytest.importorskip("hypothesis")
st = hypothesis.strategies

_LEAVES = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**70), max_value=2**70)
    | st.floats(allow_nan=False)
    | st.text(alphabet="abc\u00e9\u4e00", max_size=3)
    | st.binary(max_size=3)
)
_HASHABLE = st.recursive(
    _LEAVES,
    lambda inner: st.lists(inner, max_size=3).map(tuple) | st.frozensets(inner, max_size=4),
    max_leaves=10,
)
_VALUES = st.recursive(
    _HASHABLE,
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.lists(inner, max_size=3).map(tuple)
        | st.sets(_HASHABLE, max_size=5)
        | st.dictionaries(_HASHABLE, inner, max_size=3)
    ),
    max_leaves=14,
)


def canon(value: object) -> Any:
    """A form that is equal for two values exactly where their pickles hold the same, but in another order of sets."""
    if isinstance(value, set | frozenset):
        return [type(value).__name__, sorted((canon(one) for one in value), key=repr)]
    if isinstance(value, tuple | list):
        return [type(value).__name__, [canon(one) for one in value]]
    if isinstance(value, dict):
        return ["dict", [[canon(key), canon(one)] for key, one in value.items()]]
    if isinstance(value, float):
        return ["float", struct.pack("<d", value).hex()]
    return [type(value).__name__, value.hex() if isinstance(value, bytes) else value]


def rebuilt(value: object, order: random.Random | None) -> object:
    """`value` of new objects, its sets filled in a random order, or in that of `canon` without one."""
    if isinstance(value, set | frozenset):
        members = [rebuilt(one, order) for one in value]
        if order is None:
            members.sort(key=lambda one: repr(canon(one)))
        else:
            order.shuffle(members)
        return type(value)(members)
    if isinstance(value, tuple | list):
        return type(value)(rebuilt(one, order) for one in value)
    if isinstance(value, dict):
        return {rebuilt(key, order): rebuilt(one, order) for key, one in value.items()}
    return value


@hypothesis.settings(max_examples=400, deadline=None)
@hypothesis.given(_VALUES, st.randoms(use_true_random=False))
def test_equal_values_in_any_order_have_the_same_digest(
    value: object, order: random.Random
) -> None:
    module = set_values.engine(set_values.library())
    assert set_values.both(module, rebuilt(value, None)) == set_values.both(
        module, rebuilt(value, order)
    )


@hypothesis.settings(max_examples=400, deadline=None)
@hypothesis.given(_VALUES, _VALUES)
def test_other_values_have_other_digests(first: object, second: object) -> None:
    module = set_values.engine(set_values.library())
    same = set_values.both(module, rebuilt(first, None)) == set_values.both(
        module, rebuilt(second, None)
    )
    assert same == (canon(first) == canon(second))
