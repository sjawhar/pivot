"""A host that says itself which units the next run starts, or which results may be out of date, and one that leaves that to
the engine.

The module looks once whether the host has `starts_next_run`. One that has it gets each such unit once, at the end of the run,
with the reason that the next run gives for it, and the engine says no line of them.
"""

import importlib.util
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

import pytest


def _module() -> Any:
    path = os.environ["INCREMENTAL_PYTHON_LIB"]
    spec = importlib.util.spec_from_file_location("incremental_python", path)
    assert spec is not None and spec.loader is not None
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


class Plain:
    """`u0` makes `r/x` and looks at it again, and `u1` changes that while `u0` runs."""

    def __init__(self) -> None:
        self.ran: list[tuple[str, Any]] = []

    def began(self, sink: Any) -> None:
        self.sink = sink
        self.asked: list[Any] = []

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "u0"}, {"unit": "u1"}], "complete": True}
        return {"value": {}} if "asks" in question else "yes"

    def run(self, work: Any) -> None:
        self.asked.append(work)
        self.ran.extend((one["unit"], one["why"]) for one in work["units"])
        # Two requests are open at the same time: neither ends before both came.
        if len(self.asked) < 2 and len(self.ran) < 2 and not self.is_alone:
            return
        for request in self.asked:
            for one in request["units"]:
                own = {"changed": ["r/x"], "seen": ["r/x"] if one["unit"] == "u0" else []}
                ran = {"unit": one["unit"], "ended": "done", "complete": True, "observed_by": "plug-in"}
                self.sink.say({"ran": {**ran, "asked": [], "outputs": {}, "own": own}})
            self.sink.say({"done": request["id"]})
        self.asked = []

    is_alone = False


class Tells(Plain):
    """The same host, which says itself what the next run starts."""

    def __init__(self) -> None:
        super().__init__()
        self.later: list[Any] = []

    def starts_next_run(self, units: list[Any]) -> None:
        self.later.append(units)


def _run(root: pathlib.Path, host: Plain) -> None:
    root.mkdir(exist_ok=True)
    _module().settle(
        does_run=True, store=str(root.parent / "store"), root=str(root), wanted=[], jobs=2, watch=False,
        given=[], accepted=[], command=[], name="host", version="1", host=host, loaded=[],
        loaded_since=(0, time.time_ns()),
    )  # fmt: skip


def test_a_host_hears_once_what_the_next_run_starts_and_why(tmp_path: pathlib.Path) -> None:
    host = Tells()
    _run(tmp_path / "root", host)
    assert [unit for unit, _ in sorted(host.ran, key=lambda one: one[0])] == ["u0", "u1"]
    [[later]] = host.later
    assert later["unit"] == "u0" and "u1 changed r/x while it ran" in str(later["why"])
    assert later["news"] == {"kind": "why"}, "the reason itself says what changed, and when"

    again = Tells()
    again.is_alone = True
    _run(tmp_path / "root", again)
    assert again.ran == [("u0", later["why"])]
    assert again.later == [], "nothing is left for the run after it"


@pytest.mark.parametrize("host", ["Plain", "Tells"])
def test_the_engine_says_a_line_only_where_the_host_does_not(host: str, tmp_path: pathlib.Path) -> None:
    program = f"import pathlib, test_host_later as t; t._run(pathlib.Path({str(tmp_path / 'root')!r}), t.{host}())"
    env = {**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).parent)}
    done = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True, check=True)
    lines = [line for line in done.stderr.splitlines() if line.startswith("u0: ")]
    assert len(lines) == (host == "Plain"), done.stderr
    assert all(line.endswith("the next run starts it") for line in lines), lines


class Mutual(Plain):
    """`u0` reads `b` and writes `a`, and `u1` reads `a` and writes `b`: undeclared, and another text in each start."""

    reads = {"u0": "b", "u1": "a"}
    writes = {"u0": "a", "u1": "b"}

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__()
        self.root = root
        root.mkdir()
        for name in self.writes.values():
            (root / name).write_text("before")

    def _answer(self, question: Any) -> Any:
        if "asks" in question:
            return {"value": {"asks": [{"file": self.reads[question["asks"]]}]}}
        return super()._answer(question)

    def run(self, work: Any) -> None:
        for one in work["units"]:
            self.ran.append((one["unit"], one["why"]))
            path = self.writes[one["unit"]]
            (self.root / path).write_text(f"start {len(self.ran)}")
            ran = {"unit": one["unit"], "ended": "done", "complete": True, "observed_by": "plug-in"}
            self.sink.say({"ran": {**ran, "asked": [], "outputs": {"text": {"path": path}}}})
        self.sink.say({"done": work["id"]})


class MutualTells(Mutual):
    """The same host, which says itself which results may be out of date."""

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__(root)
        self.old: list[Any] = []

    def out_of_date(self, units: list[Any]) -> None:
        self.old.append(units)


def test_a_host_hears_once_which_results_may_be_out_of_date_and_what_to_declare(tmp_path: pathlib.Path) -> None:
    host = MutualTells(tmp_path / "root")
    _run(tmp_path / "root", host)
    [units] = host.old
    all_of_them = [
        {"unit": "u0", "path": "b", "by": "u1", "more": 0},
        {"unit": "u1", "path": "a", "by": "u0", "more": 0},
    ]
    assert units and all(one in all_of_them for one in units), units


@pytest.mark.parametrize("host", ["Mutual", "MutualTells"])
def test_the_engine_says_what_may_be_out_of_date_only_where_the_host_does_not(host: str, tmp_path: pathlib.Path) -> None:
    root = f"pathlib.Path({str(tmp_path / 'root')!r})"
    program = f"import pathlib, test_host_later as t; t._run({root}, t.{host}({root}))"
    env = {**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).parent)}
    done = subprocess.run([sys.executable, "-c", program], env=env, capture_output=True, text=True, check=True)
    lines = [line for line in done.stderr.splitlines() if " may be out of date " in line]
    assert len(lines) == (host == "Mutual"), done.stderr
