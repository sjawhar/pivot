"""No file that the module writes holds the value of a variable: no record, no layer, no note of an unchanged run."""

import hashlib
import importlib.util
import json
import os
import pathlib
import time
from collections.abc import Callable
from typing import Any

import pytest

VALUE = "q7Zk9XwPb2Lm-and-the-rest-of-a-password"
SECRET = {"variable": "A_PASSWORD"}
PARAM = {"own": ["param", "u"]}


@pytest.fixture(scope="module")
def module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


class Host:
    """One unit that read a variable, and whose answers rest on it too. ``param``: its answer to `PARAM`; ``carried``: what
    its run says of the variable, where a host gives the answer of an earlier run, else the value."""

    def __init__(self, root: pathlib.Path, param: str = "a", carried: str | None = None) -> None:
        self.root = root
        self.param = param
        self.carried = carried
        self.answered: list[tuple[Any, Any]] = []
        self.ran = 0

    def began(self, sink: Any) -> None:
        self.sink = sink

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "u", "needs": []}], "rests_on": [SECRET], "complete": True}
        if "asks" in question:
            return {"value": {"asks": [PARAM, SECRET], "complete": True}}
        if "may_keep" in question:
            return "yes"
        text = f"it is {VALUE}"
        if "own" in question and list(question["own"]) == PARAM["own"]:  # the engine gives a tuple
            # Asked again where the file `param` changed: a test that gives another answer writes it there
            return {"answer": self.param, "text": text, "rests_on": [SECRET, {"file": "param"}], "complete": True}
        return {"answer": "a", "text": text, "rests_on": [SECRET], "complete": True}

    def answer(self, asked: list[Any], look: int | None, put: list[str] | None = None) -> list[Any]:
        answers = [self._answer(question) for question in asked]
        self.answered += zip(asked, answers, strict=True)
        return answers

    def run(self, units: Any) -> None:
        self.ran += 1
        (self.root / "out").write_text("made")
        time.sleep(0.05)  # the clock of the file system has to move after the last write
        ran = {"unit": "u", "ended": "done", "complete": True, "observed_by": "plug-in"}
        asked = [[PARAM, self.param], [SECRET, VALUE if self.carried is None else self.carried]]
        self.sink.say({"ran": {**ran, "asked": asked, "outputs": {"out": {"path": "out"}}}})
        self.sink.say({"done": units["id"]})


def _files(*places: pathlib.Path) -> dict[pathlib.Path, bytes]:
    found = [path for place in places for path in [place, *place.rglob("*")] if path.is_file()]
    return {path: path.read_bytes() for path in found}


@pytest.fixture
def run(
    module: Any, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Host]:
    monkeypatch.setenv("A_PASSWORD", VALUE)
    root = tmp_path / "root"
    root.mkdir()

    def one(param: str = "a", carried: str | None = None, **more: Any) -> Host:
        if param != "a":
            (root / "param").write_text(param)
        host = Host(root, param, carried)
        module.settle(
            does_run=True, store=str(tmp_path / "store"), root=str(root), wanted=[], jobs=1,
            watch=False, given=["A_PASSWORD"], accepted=[], command=[], name="host", version="1",
            host=host, loaded=[], loaded_since=(0, time.time_ns()), **more,
        )  # fmt: skip
        return host

    return one


def test_no_file_holds_the_value(
    module: Any, tmp_path: pathlib.Path, run: Callable[..., Host]
) -> None:
    assert run().ran == 1
    kept = run()
    assert kept.ran == 0
    note = tmp_path / "unchanged.json"
    store, root = tmp_path / "store", tmp_path / "root"
    asked = {
        "same": [f"--password={VALUE}"], "store": str(store), "root": str(root), "wanted": [],
        "given": ["A_PASSWORD"], "accepted": [], "command": [], "name": "host", "version": "1",
        "takes": 1, "answers": kept.answered, "said": "nothing changed",
    }  # fmt: skip
    assert module.note_unchanged(str(note), asked, read=[SECRET], read_since=(0, time.time_ns()))
    files = _files(store, note)
    parts = {path.relative_to(tmp_path).parts[:2] for path in files}
    assert {("store", "records"), ("store", "layers"), ("unchanged.json",)} <= parts
    hidden = [path for path, held in files.items() if b"hmac:" in held]
    assert len({path.relative_to(tmp_path).parts[:2] for path in hidden}) == 3, hidden
    assert [path for path, held in files.items() if VALUE[:12].encode() in held] == []
    same = [f"--password={VALUE}"]
    assert module.unchanged_since(str(note), same) == "nothing changed"
    assert module.unchanged_since(str(note), ["--password=another"]) is None


def test_answers_now_have_the_form_that_a_record_holds(
    module: Any, tmp_path: pathlib.Path, run: Callable[..., Host], monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a run, `answers_now` gives what a decision gets now, in the form of `answered`: the variable hidden with the
    store's key, as the run's record holds it; a file's digest; `false` for a file that is not there; `null` for a question
    of the host's own. Another key, and another value, give another answer; the value is in none of them."""
    assert run().ran == 1
    store, root = tmp_path / "store", tmp_path / "root"
    newest = json.loads(module.answered(str(store), ["u"])["u"])[0]
    # The settle that decided the run and the run itself asked it, with one answer
    [noted] = {answer for question, answer in newest["asked"] if question == SECRET}
    (root / "in").write_text("x")
    questions = [SECRET, {"file": "in"}, {"file": "gone"}, PARAM]

    said = module.answers_now(str(root), questions, store=str(store))

    assert json.loads(said) == [noted, hashlib.sha256(b"x").hexdigest(), False, None], said
    assert noted.startswith("hmac:") and VALUE[:12] not in said, said
    other_key = json.loads(module.answers_now(str(root), [SECRET], key=bytes(range(32))))
    assert other_key[0].startswith("hmac:") and other_key != [noted], other_key
    monkeypatch.setenv("A_PASSWORD", "another")
    assert json.loads(module.answers_now(str(root), [SECRET], store=str(store))) != [noted]


def _noted(module: Any, store: pathlib.Path) -> set[str]:
    """What the newest record of `u` holds for the variable: the answer of the settle that decided its run, and the one
    that the run gave, each once."""
    newest = json.loads(module.answered(str(store), ["u"])["u"])[0]
    return {answer for question, answer in newest["asked"] if question == SECRET}


def test_an_answer_that_a_host_carries_from_a_run_stays_as_that_run_noted_it(
    module: Any, tmp_path: pathlib.Path, run: Callable[..., Host]
) -> None:
    """A host that runs `u` again for another `PARAM` gives the variable's answer of the first run, as its record holds it:
    the new record holds that answer as it is, not a digest of it, so the next settle keeps `u`. The control: the run that
    gives the value itself is noted with the same answer."""
    store = tmp_path / "store"
    assert run().ran == 1
    [first] = _noted(module, store)

    assert run(param="b", carried=first).ran == 1

    assert _noted(module, store) == {first}
    assert run(param="b").ran == 0


@pytest.mark.parametrize("form", ["plain", "another key"])
def test_a_carried_answer_of_a_secret_in_another_form_is_hidden_with_this_key(
    module: Any, tmp_path: pathlib.Path, run: Callable[..., Host], form: str
) -> None:
    """A variable that may hold a secret stands in a record only as a digest made with the store's key. A host that gives
    it as a digest without a key, which anyone can try values against, or as a digest made with another key, gives no
    answer of this store: it is hidden with this key like any value, and the digest is in no file. It is then no answer
    that a run of now gets, so the next settle runs `u`."""
    store, root = tmp_path / "store", tmp_path / "root"
    assert run().ran == 1
    [first] = _noted(module, store)
    if form == "plain":
        given = "sha256:" + hashlib.sha256(VALUE.encode()).hexdigest()
    else:
        [given] = json.loads(module.answers_now(str(root), [SECRET], key=bytes(range(32))))
    assert given.startswith("sha256:" if form == "plain" else "hmac:") and given != first, given

    assert run(param="b", carried=given).ran == 1

    [noted] = _noted(module, store) - {first}
    assert noted.startswith(first[: first.rindex(":") + 1]) and noted != given, noted
    assert [path for path, held in _files(store).items() if given.split(":")[-1].encode() in held] == []
    assert run(param="b").ran == 1


def test_a_note_of_a_host_with_a_command_is_refused(module: Any, tmp_path: pathlib.Path) -> None:
    asked = {
        "same": [], "store": str(tmp_path), "root": str(tmp_path), "wanted": [], "given": [],
        "accepted": [], "command": ["tool", f"--password={VALUE}"], "name": "host", "version": "1",
        "takes": 1, "answers": [], "said": "",
    }  # fmt: skip
    (tmp_path / "scratch").mkdir()
    note = tmp_path / "unchanged.json"
    with pytest.raises(RuntimeError, match="its arguments") as refused:
        module.note_unchanged(str(note), asked, read=[], read_since=(0, time.time_ns()))
    assert VALUE not in str(refused.value) + json.dumps(refused.value.args)
    assert not note.exists()
