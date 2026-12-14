from __future__ import annotations

import functools
import io
import pickle
from typing import Any, override

import loky.process_executor
import pytest

from pivot import exceptions
from pivot.executor import core
from tests import deep_input_support, recursion_gc_support

_REFUSAL = (
    "Pivot cannot send a value the stage carries to the worker: it is nested too deep to pickle"
)


def _helper_deep_list(depth: int) -> Any:
    value: Any = "private-leaf"
    for _ in range(depth):
        value = [value]
    return value


def _helper_recursive_reduction(depth: int) -> tuple[type[int], tuple[int]]:
    if depth:
        # Each frame allocates, so automatic garbage collection can run in the deepest frames.
        remaining = [depth - 1]
        return _helper_recursive_reduction(remaining[0])
    return int, (1,)


class _HelperDeepReduction:
    @override
    def __reduce__(self) -> tuple[type[int], tuple[int]]:
        return _helper_recursive_reduction(1100)


def _helper_dump_stage_task(value: object) -> None:
    item = loky.process_executor._CallItem(0, core.StageCall(), ("p/s", value, None, None), {})
    core.Pickler(io.BytesIO()).dump(item)


def test_stage_task_reducer_depth_keeps_finalizers_working() -> None:
    recursion_gc_support.initialize_hypothesis_gc_timing()
    call = functools.partial(_helper_dump_stage_task, _HelperDeepReduction())
    clean = recursion_gc_support._helper_run(call, armed=False)
    armed = recursion_gc_support._helper_run(call, armed=True)

    assert clean["outcome"] == (
        pickle.PicklingError,
        None,
        "Could not pickle object as excessively deep recursion required.",
    )
    assert armed["armed_codes"], "The reducer must reach the armed Python stack depth"
    recursion_gc_support._helper_assert_row2(clean, armed)


def test_deep_stage_task_refuses_without_leaking_value() -> None:
    call = core.StageCall()
    item = loky.process_executor._CallItem(
        0, call, ("p/s", _helper_deep_list(10005), None, None), {}
    )

    with pytest.raises(exceptions.UnsendableValueError) as caught:
        core.Pickler(io.BytesIO()).dump(item)

    assert str(caught.value) == _REFUSAL
    assert call.refusal == _REFUSAL
    assert "private-leaf" not in str(caught.value)
    deep_input_support.assert_no_generic_report(str(caught.value))
    selected = call.refusal_for(
        pickle.PicklingError("Could not pickle the task to send it to the workers.")
    )
    assert type(selected) is exceptions.UnsendableValueError
    assert str(selected) == _REFUSAL


def test_stack_safe_stage_task_keeps_value() -> None:
    # Base C-pickle max=4989 at stack=32; 20 spare C steps cover the envelope (depth=4974).
    depth = (10_000 - recursion_gc_support._helper_stack_depth() - 20) // 2
    value = _helper_deep_list(depth)
    call = core.StageCall()
    item = loky.process_executor._CallItem(0, call, ("p/s", value, None, None), {})
    stream = io.BytesIO()

    core.Pickler(stream).dump(item)
    loaded = pickle.loads(stream.getvalue())

    assert loaded.work_id == 0
    assert loaded.fn is core.execute_stage_as_job
    assert loaded.args == ("p/s", value, None, None)
    assert loaded.kwargs == {}
    assert call.refusal is None


def test_deep_plain_value_keeps_cloudpickle_error() -> None:
    call = core.StageCall()
    item = loky.process_executor._CallItem(
        0, call, ("p/s", _helper_deep_list(10005), None, None), {}
    )

    with pytest.raises(pickle.PicklingError) as caught:
        core.Pickler(io.BytesIO()).dump(item.args[1])

    assert type(caught.value) is pickle.PicklingError
    assert str(caught.value) == "Could not pickle object as excessively deep recursion required."
    assert isinstance(caught.value.__cause__, RecursionError)
    assert call.refusal is None
