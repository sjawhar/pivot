from __future__ import annotations

import sys

import pytest

from pivot import skip
from tests import recursion_gc_support


def _helper_deep_param(depth: int, leaf: int = 1) -> object:
    value: object = leaf
    for _ in range(depth):
        value = [value]
    return value


def test_params_equal_deep_recorded_param_returns_false() -> None:
    assert skip.params_equal(_helper_deep_param(10005), 1) is False


def test_params_equal_keeps_encoder_boundary() -> None:
    # CPython 3.13 C JSON encoder limit is 10 * sys.getrecursionlimit() (measured base max 9983 at
    # stack depth 31 under pytest, 9998 standalone); margin 10 keeps the boundary close to base.
    depth = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 10
    assert skip.params_equal(_helper_deep_param(depth), 1) is False
    assert skip.params_equal(_helper_deep_param(depth), _helper_deep_param(depth)) is True


def test_params_equal_keeps_other_encoder_errors() -> None:
    with pytest.raises(TypeError, match="not JSON serializable"):
        skip.params_equal(object(), 1)
