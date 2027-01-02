"""The answer that the package works out from the names that a stage was given is the engine's own
answer for a directory with these names. Were it another one, the stage would run in every run."""

import importlib.util
import os
import pathlib
import socket
import time
from typing import Any

import pytest

from incremental_watch import _places


@pytest.fixture(scope="module")
def module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


class Host:
    """Its one unit listed `names`, and was given `answer`."""

    def __init__(self, answer: str) -> None:
        self._gave = answer
        self.ran = 0

    def began(self, sink: Any) -> None:
        self._sink = sink

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "lists", "needs": []}], "complete": True}
        if "asks" in question:
            return {
                "value": {
                    "asks": [],
                    "complete": "a stage is Python: it can open any path and read any variable",
                }
            }  # a run can find more
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def run(self, work: Any) -> None:
        for one in work["units"]:
            self.ran += 1
            said = {
                "unit": one["unit"],
                "ended": "done",
                "complete": True,
                "observed_by": "plug-in",
            }
            asked = [[{"dir": "names"}, self._gave]]
            self._sink.say({"ran": {**said, "asked": asked, "outputs": {}}})
        self._sink.say({"done": work["id"]})


def _runs(module: Any, where: pathlib.Path, answer: str) -> int:
    """How often the unit ran in the second of two runs."""
    for _ in range(2):
        host = Host(answer)
        module.settle(
            does_run=True, store=str(where / "store"), root=str(where / "root"), wanted=[], jobs=1,
            watch=False, given=[], accepted=[], command=[], name="host", version="1", host=host,
            loaded=[], loaded_since=(0, time.time_ns()),
        )  # fmt: skip
    return host.ran


def test_the_answer_for_names_is_the_one_of_the_engine(module: Any, tmp_path: pathlib.Path) -> None:
    folder = tmp_path / "root/names"
    (folder / "folder").mkdir(parents=True)
    (folder / "plain.txt").write_text("")
    (folder / "leads-nowhere").symlink_to("nothing")
    (folder / "leads-to-a-folder").symlink_to("folder")
    pathlib.Path(os.fsdecode(os.fsencode(folder) + b"/no-text-\xff")).touch()
    os.mkfifo(folder / "pipe")
    here = pathlib.Path.cwd()
    os.chdir(folder)  # the path of a socket can't be long
    with socket.socket(socket.AF_UNIX) as one:
        one.bind("socket")
    os.chdir(here)
    time.sleep(0.05)  # the clock of the file system has to move after the last write
    with os.scandir(folder) as entries:
        names = {entry.name: _places.kind_of(entry) for entry in entries}
    assert len(set(names.values())) == 5
    assert _runs(module, tmp_path, _places.answer_of_names(names)) == 0
    del names["pipe"]
    (tmp_path / "other").mkdir()
    (tmp_path / "other/root").symlink_to(tmp_path / "root")
    assert _runs(module, tmp_path / "other", _places.answer_of_names(names)) == 1
