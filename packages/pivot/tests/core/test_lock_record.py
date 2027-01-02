"""Tests for lock_record, which hands the engine what a stage's lock and the stage of now are made of.
Which decision follows is in test_skip."""

from __future__ import annotations

import gc
import importlib
import json
import sys
from typing import TYPE_CHECKING, Any, override

import incremental_python
import pytest

from pivot import lock_record
from pivot.types import LockData
from tests import recursion_gc_support

if TYPE_CHECKING:
    from _collections_abc import dict_items


def _helper_changed_params(recorded: object, now: object) -> list[str]:
    changes = lock_record.changes(
        LockData(code_manifest={}, params={"x": recorded}, dep_hashes={}, output_hashes={}),
        {},
        {"x": now},
        {},
        [],
        source_trusted=True,
        reads_available=True,
        bits_recorded=True,
    )
    assert changes.holds is not bool(changes.params)
    return [change["key"] for change in changes.params]


def _helper_deep(depth: int) -> object:
    value: object = 1
    for _ in range(depth):
        value = [value]
    return value


def test_a_param_nested_deeper_than_json_goes_is_another_one() -> None:
    assert _helper_changed_params(_helper_deep(100), _helper_deep(100)) == []
    assert _helper_changed_params(_helper_deep(10005), 1) == ["x"]
    assert _helper_changed_params(_helper_deep(10005), _helper_deep(10005)) == ["x"]
    # The encoder goes 10 * sys.getrecursionlimit() deep, less what is on the stack already
    deepest = 10 * sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 20
    assert _helper_changed_params(_helper_deep(deepest), _helper_deep(deepest)) == []


def test_a_param_that_json_does_not_know_is_an_error() -> None:
    with pytest.raises(TypeError, match="not JSON serializable"):
        _helper_changed_params(object(), 1)


def test_a_param_that_json_does_not_know_and_one_side_alone_has_is_a_change() -> None:
    changes = lock_record.param_changes({"gone": object()}, {"new": object()})
    assert [(change["key"], change["change_type"]) for change in changes] == [
        ("gone", "removed"),
        ("new", "added"),
    ]


def test_a_pivot_without_the_engine_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "incremental_python", None)
    monkeypatch.delitem(sys.modules, "pivot.lock_record")
    with pytest.raises(ImportError, match="--reinstall-package incremental-python pivot"):
        importlib.import_module("pivot.lock_record")


@pytest.mark.parametrize("answer", ["{}", '{"excluded": "not complete"}'])
def test_an_answer_that_says_neither_keeps_no_result(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    def holds_now(*_asked: str) -> str:
        return answer

    monkeypatch.setattr(incremental_python, "holds_now", holds_now)
    with pytest.raises(RuntimeError, match="does not say whether a result holds"):
        _helper_changed_params(1, 2)


def test_the_engine_is_asked_about_each_part_only_where_something_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked, holds_now = list[int](), incremental_python.holds_now

    def counts(root: str, held: str, today: str) -> str:
        asked.append(len(json.loads(today)))
        return holds_now(root, held, today)

    monkeypatch.setattr(incremental_python, "holds_now", counts)

    assert _helper_changed_params({"deep": [1, 2]}, {"deep": [1, 2]}) == []
    assert _helper_changed_params({"deep": [1, 2]}, {"deep": [2, 1]}) == ["x"]

    everything, parts = asked[0], asked[2]
    assert asked == [everything, everything, parts]
    assert parts > everything


@pytest.mark.parametrize(
    ("then", "now", "changed"),
    [
        ({"a": "b\0c", "d": "e"}, {"a": "b\0c", "d": "e"}, []),
        ({"a": "b", "c\0d": "e"}, {"a": "b", "c\0d": "f"}, ["c\0d"]),
        ({"a\0b": "c"}, {"a": "b\0c"}, ["a", "a\0b"]),
        ({"\udcff": "\udcfe"}, {"\udcff": "\udcfd"}, ["\udcff"]),
    ],
    ids=["same", "another-value", "another-split", "no-text"],
)
def test_code_entries_that_hold_the_separator(
    then: dict[str, str], now: dict[str, str], changed: list[str]
) -> None:
    changes = lock_record.changes(
        LockData(code_manifest=then, params={}, dep_hashes={}, output_hashes={}),
        now,
        {},
        {},
        [],
        source_trusted=True,
        reads_available=True,
        bits_recorded=True,
    )

    assert changes.holds is not bool(changed)
    assert [change["key"] for change in changes.code] == changed


def test_a_file_whose_name_is_no_text() -> None:
    then, now = {"\udcff.txt": ("one", False)}, {"\udcff.txt": ("two", False)}

    assert lock_record.other_files(then, dict(then)) == []
    assert lock_record.other_files(then, now) == ["\udcff.txt"]


def test_no_automatic_collection_runs_while_a_param_is_written() -> None:
    """In a deep walk it can leave finalizers without enough stack (``gc_guard``)."""
    running = list[bool]()

    class Tells(dict[str, Any]):
        @override
        def items(self) -> dict_items[str, Any]:
            running.append(gc.isenabled())
            return super().items()

    assert gc.isenabled()
    assert _helper_changed_params(Tells(a=1), {"a": 1}) == []
    assert running == [False]
    assert gc.isenabled()
