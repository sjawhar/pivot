"""`holds_now`: a host that keeps its own records asks the engine which of them holds today. The engine answers what it can look up
itself, compares everything, and says what changed."""

import hashlib
import importlib.util
import json
import os
import pathlib
from typing import Any

import pytest

CODE = {"own": ["code", "f"]}
LEVEL = {"own": ["param", "level"]}
READ = {"file": "facts.json"}


@pytest.fixture(scope="module")
def module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "facts.json").write_text("1")
    return tmp_path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def said(module: Any, root: pathlib.Path, held: list[Any], today: list[Any], **more: Any) -> Any:
    return json.loads(module.holds_now(str(root), json.dumps(held), json.dumps(today), **more))


TODAY = [[CODE, "a1"], [LEVEL, "3"]]


def test_record_whose_every_answer_is_given_again_is_used(module: Any, root: pathlib.Path) -> None:
    held = [{"asked": [[CODE, "a1"], [LEVEL, "3"], [READ, digest("1")]]}]
    assert said(module, root, held, TODAY) == {"use": 0}


def test_each_change_is_told_with_both_answers_in_the_order_of_the_record(module: Any, root: pathlib.Path) -> None:
    (root / "facts.json").write_text("2")
    held = [{"asked": [[LEVEL, "2"], [CODE, "a0"], [READ, digest("1")]]}]
    assert said(module, root, held, TODAY) == {"changed": [[LEVEL, "2", "3"], [CODE, "a0", "a1"], [READ, digest("1"), digest("2")]]}


@pytest.mark.parametrize(
    ("asked", "today", "change"),
    [
        pytest.param([[CODE, "a1"]], TODAY, [LEVEL, False, "3"], id="only-today"),
        pytest.param([*TODAY, [{"own": ["param", "gone"]}, "1"]], TODAY, [{"own": ["param", "gone"]}, "1", False], id="only-then"),
    ],
)
def test_question_of_the_host_that_one_side_alone_has_is_a_change(
    module: Any, root: pathlib.Path, asked: list[Any], today: list[Any], change: list[Any]
) -> None:
    assert said(module, root, [{"asked": asked}], today) == {"changed": [change]}


def test_first_record_that_holds_is_used_and_else_the_first_one_says_why(module: Any, root: pathlib.Path) -> None:
    old, good = {"asked": [[CODE, "a0"], [LEVEL, "3"]]}, {"asked": TODAY}
    marked = {"asked": TODAY, "excluded": "an input changed while it ran"}
    assert said(module, root, [old, marked, good], TODAY) == {"use": 2}
    assert said(module, root, [old, marked], TODAY) == {"changed": [[CODE, "a0", "a1"]]}
    assert said(module, root, [marked, old], TODAY) == {"excluded": "an input changed while it ran"}
    assert said(module, root, [], TODAY) == {}


def test_answer_that_is_not_known_never_holds(module: Any, root: pathlib.Path) -> None:
    assert said(module, root, [{"asked": [[CODE, None], [LEVEL, "3"]]}], [[CODE, None], [LEVEL, "3"]]) == {"changed": [[CODE, None, None]]}


def test_file_that_is_not_there_is_an_answer(module: Any, root: pathlib.Path) -> None:
    gone = {"file": "gone"}
    assert said(module, root, [{"asked": [[gone, False]]}], []) == {"use": 0}
    (root / "gone").write_text("x")
    assert said(module, root, [{"asked": [[gone, False]]}], []) == {"changed": [[gone, False, digest("x")]]}


def test_answer_that_the_host_gives_for_a_file_takes_the_place_of_the_engines(module: Any, root: pathlib.Path) -> None:
    held = [{"asked": [[READ, "the host's own hash"]]}]
    assert said(module, root, held, [[READ, "the host's own hash"]]) == {"use": 0}
    assert said(module, root, held, []) == {"changed": [[READ, "the host's own hash", digest("1")]]}
    assert said(module, root, [{"asked": []}], [[READ, "a"], [{"file": "gone"}, "b"]]) == {"use": 0}, "what the result never used"


def test_variable_is_compared_without_its_value_being_told(module: Any, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked, key = {"variable": "A_PASSWORD"}, bytes(range(32))
    monkeypatch.setenv("A_PASSWORD", "first-password")
    [then] = json.loads(module.answers_now(str(root), [asked], key=key))
    assert said(module, root, [{"asked": [[asked, then]]}], [], key=key) == {"use": 0}
    monkeypatch.setenv("A_PASSWORD", "second-password")
    told = module.holds_now(str(root), json.dumps([{"asked": [[asked, then]]}]), "[]", key=key)
    assert json.loads(told)["changed"][0][:2] == [asked, then]
    assert "password" not in told.replace("A_PASSWORD", ""), told


@pytest.mark.parametrize(("held", "today"), [("{", "[]"), ("[]", "{}"), ('[{"asked": [[{"no": 1}, "a"]]}]', "[]")])
def test_what_is_no_record_is_refused(module: Any, root: pathlib.Path, held: str, today: str) -> None:
    with pytest.raises(ValueError, match="."):
        module.holds_now(str(root), held, today)
