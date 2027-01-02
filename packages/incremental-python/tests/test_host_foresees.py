"""A host that lists a directory for an answer, where a run would put that directory back.

A call that runs nothing puts nothing back, so the directory holds something else then. A host that has the method
`foresees` hears what it will hold, and foretells the units that the run then has. One without it lists what lies there.
"""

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


class Lists:
    """`plan` writes a file in `made` for each word in `keys`, and `cut` makes a unit for each file there."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.heard: dict[tuple[str, str], tuple[list[str], str | None]] = {}

    def began(self, sink: Any) -> None:
        self.sink = sink

    def listed(self) -> list[str]:
        made = self.root / "made"
        return sorted(path.relative_to(made).as_posix() for path in made.rglob("*") if path.is_file())

    def _answer(self, question: Any) -> Any:
        if "units" in question and question["units"] is not None:
            return {"value": [{"unit": f"cut@{key}", "needs": ["plan"]} for key in self.listed()]}
        if "units" in question:
            units = [{"unit": "plan", "needs": []}, {"unit": "cut", "needs": ["plan"], "makes": True}]
            return {"value": units, "complete": True}
        if "asks" in question:
            unit = question["asks"]
            read = {"file": "keys"} if unit == "plan" else {"tree": "made"}
            return {"value": {"asks": [read], "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def run(self, work: Any) -> None:
        for one in work["units"]:
            unit, made = one["unit"], self.root / "made"
            ran = {"unit": unit, "ended": "done", "complete": True, "observed_by": "plug-in", "asked": []}
            if unit == "plan":
                shutil.rmtree(made, ignore_errors=True)
                for key in (self.root / "keys").read_text().split():
                    (made / key).parent.mkdir(parents=True, exist_ok=True)
                    (made / key).write_text(key)
                (self.root / "note").write_text("made for " + (self.root / "keys").read_text())
                time.sleep(0.05)  # the clock of the file system has to move after the last write
            made_by_it = {"list": {"path": "made"}, "note": {"path": "note"}}
            outputs = made_by_it if unit == "plan" else {}
            self.sink.say({"ran": {**ran, "outputs": outputs}})
        self.sink.say({"done": work["id"]})


class Foresees(Lists):
    def foresees(self, unit: str, output: str, files: list[str], file: str | None) -> None:
        text = None if file is None else pathlib.Path(file).read_text()
        self.heard[unit, output] = sorted(files), text

    def listed(self) -> list[str]:
        heard = self.heard.get(("plan", "list"))
        return super().listed() if heard is None else heard[0]


def _settle(module: Any, where: pathlib.Path, host: Lists, *, does_run: bool) -> dict[str, str]:
    ends = module.settle(
        does_run=does_run, store=str(where / "store"), root=str(where / "root"), wanted=[], jobs=1,
        watch=False, given=[], accepted=[], command=[], name="host", version="1", host=host,
        loaded=[], loaded_since=(0, time.time_ns()),
    )  # fmt: skip
    return {unit: how for how, unit, _ in ends}


@pytest.mark.parametrize("host_class", [Foresees, Lists])
def test_a_status_tells_a_host_what_a_directory_will_hold(
    module: Any, tmp_path: pathlib.Path, host_class: type[Lists]
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    for text in ("a sub/b", "c", "a sub/b"):
        (root / "keys").write_text(text)
        time.sleep(0.05)
        foretold = host_class(root)
        said = _settle(module, tmp_path, foretold, does_run=False)
        ran = host_class(root)
        ends = _settle(module, tmp_path, ran, does_run=True)

    assert ran.heard == {}, "a run says nothing"
    assert ends.keys() == {"plan", "cut", "cut@a", "cut@sub/b"}, ends
    assert (said["plan"], ends["plan"]) == ("restores", "restored"), (said, ends)
    if host_class is Foresees:
        assert foretold.heard == {
            ("plan", "list"): (["a", "sub/b"], None),
            ("plan", "note"): ([""], "made for a sub/b"),
        }
        assert said.keys() == ends.keys(), (said, ends)
    else:
        # What lies there now: the case shows nothing where this host foretells it too.
        assert said.keys() == {"plan", "cut", "cut@c"}, said
