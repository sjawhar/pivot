"""A stage writes a file that a stage before it read, and its record does not say so. The run in which that happens decides the
earlier one again, and does not leave it to the next run."""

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


class Stages:
    """`late` needs `early`. `early` writes what is in `data/file` to `out/early`. `late` reads `late.txt`, writes that to `out/late`,
    and, where it is `two`, to `data/file` as well, which it names nowhere."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.ran: list[str] = []
        self.reads = {"early": "data/file", "late": "late.txt"}

    def began(self, sink: Any) -> None:
        self.sink = sink

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "early", "needs": []}, {"unit": "late", "needs": ["early"]}], "complete": True}
        if "asks" in question:
            return {"value": {"asks": [{"file": self.reads[question["asks"]]}], "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        for one in work["units"]:
            unit = one["unit"]
            self.ran.append(unit)
            text = (self.root / self.reads[unit]).read_text()
            (self.root / f"out/{unit}").write_text(text)
            if unit == "late" and text == "two":
                (self.root / "data/file").write_text(text)
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            ran = {"unit": unit, "ended": "done", "complete": True, "observed_by": "plug-in"}
            self.sink.say({"ran": {**ran, "asked": [], "outputs": {"out": {"path": f"out/{unit}"}}}})
        self.sink.say({"done": work["id"]})


def _settle(module: Any, root: pathlib.Path) -> tuple[dict[str, str], list[str]]:
    host = Stages(root)
    told = module.settle(
        does_run=True, store=str(root.parent / "store"), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[], command=[],
        name="host", version="1", host=host, loaded=[], loaded_since=(0, time.time_ns()),
    )  # fmt: skip
    return {unit: how for how, unit, _ in told}, host.ran


def test_a_stage_is_decided_again_where_a_later_one_wrote_what_it_read_and_did_not_say_so(module: Any, tmp_path: pathlib.Path) -> None:
    root = tmp_path / "project"
    for name in ("data", "out"):
        (root / name).mkdir(parents=True)
    (root / "data/file").write_text("one")
    (root / "late.txt").write_text("one")
    time.sleep(0.05)
    assert _settle(module, root)[0] == {"early": "ran", "late": "ran"}
    assert _settle(module, root) == ({"early": "kept", "late": "kept"}, [])
    (root / "late.txt").write_text("two")
    time.sleep(0.05)
    assert _settle(module, root) == ({"early": "ran", "late": "ran"}, ["late", "early"])
    assert (root / "out/early").read_text() == "two"
    assert _settle(module, root) == ({"early": "kept", "late": "kept"}, [])
