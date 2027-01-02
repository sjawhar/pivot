"""Two projects share a store, and each names itself in its records (`by`). `own` names the results that a call takes first."""

import importlib.util
import os
import pathlib
import shutil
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
    """One unit, `u`, reads `in` and writes the name of its project to `out`. Nothing that it asks tells whose result it is."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root

    def began(self, sink: Any) -> None:
        self.sink = sink

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "u", "needs": []}], "complete": True}
        if "asks" in question:
            return {"value": {"asks": [{"file": "in"}], "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        (self.root / "out").write_text(self.root.name)
        time.sleep(0.05)  # the clock of the file system has to move after the last write
        ran = {"unit": "u", "ended": "done", "complete": True, "observed_by": "plug-in"}
        self.sink.say({"ran": {**ran, "asked": [], "outputs": {"out": {"path": "out"}}}})
        self.sink.say({"done": work["id"]})


def _settle(module: Any, root: pathlib.Path, store: pathlib.Path, **more: Any) -> str:
    [[how, _, _]] = module.settle(
        does_run=True, store=str(store), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[], command=[],
        name="host", version="1", host=Plain(root), loaded=[], loaded_since=(0, time.time_ns()), **more,
    )  # fmt: skip
    return how


@pytest.mark.parametrize(
    ("own", "whose"),
    [
        ({}, "other"),
        ({"project": {"mine": None}}, "mine"),
        ({"project": {"mine": 0}}, "other"),
        ({"project": {"mine": 1 << 62}}, "mine"),
        ({"project": {}}, "other"),
    ],
    ids=["no names", "its name", "a name that ended before", "a name that ended after", "a project without a name"],
)
def test_the_own_result_comes_first(module: Any, tmp_path: pathlib.Path, own: Any, whose: str) -> None:
    mine, store = tmp_path / "mine", tmp_path / "store of mine"
    # Of two results that hold, that of the other project is the newer one. Neither found the other one's as it ran.
    for root in (mine, tmp_path / "other"):
        root.mkdir()
        (root / "in").write_text("1")
        assert _settle(module, root, tmp_path / f"store of {root.name}", by={"project": root.name}) == "ran"
    shutil.copytree(tmp_path / "store of other", store, dirs_exist_ok=True)
    (mine / "out").unlink()
    assert _settle(module, mine, store, own=own) == "restored"
    assert (mine / "out").read_text() == whose
