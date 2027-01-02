"""Tests for lock_record, which hands the engine what a stage's lock and the stage of now are made of.
Which decision follows is in test_skip."""

from __future__ import annotations

import gc
import importlib.abc
import json
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, override

import pytest

from pivot import lock_record
from pivot.types import LockData

if TYPE_CHECKING:
    from _collections_abc import dict_items

incremental_python = pytest.importorskip(
    "incremental_python", reason="the group `watch` is not installed"
)


class _Panics(BaseException):
    pass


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


def test_a_param_that_json_does_not_know_is_an_error() -> None:
    with pytest.raises(TypeError, match="not JSON serializable"):
        _helper_changed_params(object(), 1)


def test_a_param_that_json_does_not_know_and_one_side_alone_has_is_a_change() -> None:
    changes = lock_record.changes(
        LockData(code_manifest={}, params={"gone": object()}, dep_hashes={}, output_hashes={}),
        {},
        {"new": object()},
        {},
        [],
        source_trusted=True,
        reads_available=True,
        bits_recorded=True,
    )
    assert [(change["key"], change["change_type"]) for change in changes.params] == [
        ("gone", "removed"),
        ("new", "added"),
    ]


def test_a_panic_of_the_engine_is_its_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def panics(*_given: str) -> str:
        raise _Panics("index out of bounds")

    monkeypatch.setattr(incremental_python, "holds_now", panics)
    with pytest.raises(lock_record.EngineError, match="_Panics: index out of bounds"):
        _helper_changed_params(1, 1)


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("for another machine"), id="an-error"),
        pytest.param(ImportError("invalid ELF header"), id="a-broken-module"),
        pytest.param(_Panics("as it loads"), id="a-panic"),
    ],
)
def test_an_engine_that_cannot_be_loaded_is_as_none(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: BaseException
) -> None:
    class Refuses(importlib.abc.MetaPathFinder):
        @override
        def find_spec(self, fullname: str, path: object, target: object = None) -> None:
            if fullname == "incremental_python":
                raise error

    monkeypatch.delitem(sys.modules, "incremental_python")
    monkeypatch.setattr(sys, "meta_path", [Refuses(), *sys.meta_path])
    assert not lock_record.has_engine()
    assert f"{type(error).__name__}: {error}" in caplog.text


def test_threads_that_find_the_same_fault_at_once_warn_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said, at_once = list[str](), threading.Barrier(4)

    def says(_text: str, why: str) -> None:
        time.sleep(0.05)
        said.append(why)

    def finds_it() -> None:
        at_once.wait()
        lock_record.warn_unasked("four at once")

    monkeypatch.setattr(lock_record._logger, "warning", says)
    threads = [threading.Thread(target=finds_it) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert said == ["four at once"]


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
