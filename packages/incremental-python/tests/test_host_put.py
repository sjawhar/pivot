"""A host whose `answer` takes the outputs that the engine put back, and one whose `answer` does not.

The module reads `takes_put` of the host once. A host that takes them gets their paths and keeps the number of its
look, so what it read elsewhere serves on. One that does not gets no number for the question after a write of the
engine, which says that nothing it read before holds: it reads what it needs anew.
"""

import importlib.util
import os
import pathlib
import time
from typing import Any

import pytest


@pytest.fixture(scope="module")
def module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


class Plain:
    """Two units: `u0` reads `in` and writes `a`, `u1` reads `a` and writes `b`. The `answer` of this
    host takes no outputs that were put back."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.asked: list[tuple[int | None, list[pathlib.Path] | None]] = []
        self.ran: list[str] = []

    def began(self, sink: Any) -> None:
        self.sink = sink

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            units = [{"unit": "u0", "needs": []}, {"unit": "u1", "needs": ["u0"]}]
            return {"value": units, "complete": True}
        if "asks" in question:
            read = "in" if question["asks"] == "u0" else "a"
            return {"value": {"asks": [{"file": read}], "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        self.asked.append((look, None))
        return [self._answer(question) for question in asked]

    def run(self, work: Any) -> None:
        for one in work["units"]:
            unit = one["unit"]
            self.ran.append(unit)
            read, wrote = ("in", "a") if unit == "u0" else ("a", "b")
            (self.root / wrote).write_text((self.root / read).read_text())
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            ran = {"unit": unit, "ended": "done", "complete": True, "observed_by": "plug-in"}
            self.sink.say({"ran": {**ran, "asked": [], "outputs": {wrote: {"path": wrote}}}})
        self.sink.say({"done": work["id"]})


class Takes(Plain):
    """The same host, which says that its `answer` takes the outputs that were put back."""

    takes_put = True

    def answer(
        self, asked: list[Any], look: int | None, put: list[pathlib.Path] | None = None
    ) -> list[Any]:
        self.asked.append((look, put))
        return [self._answer(question) for question in asked]


def _runs(module: Any, where: pathlib.Path, host_class: type[Plain]) -> list[Plain]:
    """The project is made from `1`, then from `2`, then from `1` again. The store has the result of
    the first run for the third, and `2` lies in the places of the outputs: the engine puts `1` back."""
    root, store = where / "root", where / "store"
    root.mkdir(parents=True)
    hosts = []
    for text in ("1", "2", "1"):
        (root / "in").write_text(text)
        time.sleep(0.05)
        host = host_class(root)
        module.settle(
            does_run=True, store=str(store), root=str(root), wanted=[], jobs=1, watch=False,
            given=[], accepted=[], command=[], name="host", version="1", host=host, loaded=[],
            loaded_since=(0, time.time_ns()),
        )  # fmt: skip
        hosts.append(host)
    return hosts


def _put_back(host: Plain) -> int:
    """Which question of this host was the first after the engine had put an output back."""
    at = [no for no, (_, put) in enumerate(host.asked) if put]
    assert at, host.asked
    return at[0]


def test_a_host_that_takes_the_outputs_put_back_gets_their_paths(
    module: Any, tmp_path: pathlib.Path
) -> None:
    first, second, again = _runs(module, tmp_path, Takes)

    assert first.ran == ["u0", "u1"] and second.ran == ["u0", "u1"]
    assert again.ran == [], "the third run puts the old outputs back"
    assert (tmp_path / "root/a").read_text() == "1"
    look, put = again.asked[_put_back(again)]
    assert [path for path in put or () if path == tmp_path / "root/a"], again.asked
    # What it read elsewhere serves on, so it still has the number of its look.
    assert look is not None, again.asked


def test_a_host_that_takes_none_gets_no_number_for_that_question(
    module: Any, tmp_path: pathlib.Path
) -> None:
    takes = _runs(module, tmp_path / "takes", Takes)[-1]
    plain = _runs(module, tmp_path / "plain", Plain)[-1]

    assert plain.ran == [], "the third run puts the old outputs back"
    assert (tmp_path / "plain/root/a").read_text() == "1"
    # The same question of the same run, after the engine had put an output back. This host hears
    # nothing of it, so it gets no number for that question: nothing it read before holds now.
    at = _put_back(takes)
    assert len(plain.asked) == len(takes.asked), (plain.asked, takes.asked)
    assert plain.asked[at][0] is None, plain.asked
    assert [look for look, _ in plain.asked[:at] if look is None] == [], plain.asked


class Hears(Plain):
    """The same host, which wants to hear before the outputs of a unit are put back."""

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__(root)
        self.heard: list[tuple[str, str, int]] = []

    def outputs_come_back(self, unit: str) -> None:
        wrote = "a" if unit == "u0" else "b"
        self.heard.append((unit, (self.root / wrote).read_text(), len(self.asked)))


def test_a_host_hears_of_outputs_before_they_are_put_back(
    module: Any, tmp_path: pathlib.Path
) -> None:
    first, second, again = _runs(module, tmp_path, Hears)
    takes = _runs(module, tmp_path / "takes", Takes)[-1]

    assert module.TELLS_PUT_BACKS is True
    assert first.heard == [] and second.heard == [], "each unit ran"
    assert again.ran == []
    # `2` still lies in each place when the host hears of it, and the question after comes later.
    assert [(unit, text) for unit, text, _ in again.heard] == [("u0", "2"), ("u1", "2")]
    assert again.heard[0][2] == _put_back(takes), (again.heard, takes.asked)


class Decides(Hears):
    """The same host, which is asked first whether each output is put back, and says `says`."""

    says: Any = "put"

    def before_put(self, unit: str, outputs: list[Any]) -> list[Any]:
        self.heard.append((unit, "asked", len(self.asked)))
        return [self.says for _ in outputs]


@pytest.mark.parametrize(
    ("says", "heard"),
    [
        pytest.param("put", ["asked", "2", "asked", "2"], id="put"),
        pytest.param({"refuse": "it is mine"}, ["asked"], id="refuse"),
        pytest.param({"leave": "it stays as it is"}, ["asked"], id="leave"),
    ],
)
def test_a_host_hears_of_no_output_that_it_does_not_let_the_run_put_back(
    module: Any, tmp_path: pathlib.Path, says: Any, heard: list[str]
) -> None:
    """The question comes first. After a refusal, or where the output stays as it is, nothing is
    written, so there is nothing to hear of."""
    again = _runs(module, tmp_path, type("Says", (Decides,), {"says": says}))[-1]

    assert again.ran == []
    assert [text for _, text, _ in again.heard] == heard
    assert (tmp_path / "root/a").read_text() == ("1" if says == "put" else "2")
