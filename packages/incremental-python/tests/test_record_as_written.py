"""A record says the same in the store that stays open between the runs of one process as in its file.

The module keeps the store open after a run (`settle`), and the next run of the process takes the records from there; a run
in another process reads them from their files. So for each way in which a unit can end, the run after the first one gives
the same answer, with the same reason, in the same process and in another one. The other process runs on a copy of the
project and the store as the first run left them.

The project has one unit, `u0`, which reads `in` and writes `a`. `how` says how its run ends.
"""

import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

import pytest

HERE = pathlib.Path(__file__).resolve().parent
_FOUND: list[Any] = []

# How the run of `u0` ends, by what its `ran` line says, and whether the host says that what it asks is all.
HOWS = {
    "complete": ({"ended": "done", "complete": True}, False),
    "incomplete": (
        {"ended": "done", "complete": "it read a file that it does not name"},
        False,
    ),
    "nothing said": ({"ended": "done"}, False),
    "nothing said, with all that it asks": ({"ended": "done"}, True),
    "failed": ({"ended": "failed", "complete": True}, False),
    # It does not run to its end, and runs in full when the engine asks for it again.
    "stopped in the middle": ({"ended": "not_run"}, False),
    # Nothing said, and `in` gets another file with the same bytes while it runs: the record finds that, and says it.
    "nothing said, with what changed while it ran": ({"ended": "done"}, False),
}


def _module() -> Any:
    if not _FOUND:
        path = os.environ["INCREMENTAL_PYTHON_LIB"]
        spec = importlib.util.spec_from_file_location("incremental_python", path)
        assert spec is not None and spec.loader is not None
        found = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(found)
        _FOUND.append(found)
    return _FOUND[0]


class Host:
    def __init__(self, root: pathlib.Path, how: str) -> None:
        self.root, self.how, self.starts = root, how, 0

    def began(self, sink: Any) -> None:
        self.sink = sink

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "u0", "needs": []}], "complete": True}
        if "asks" in question:
            return {"value": {"asks": [{"file": "in"}], "complete": HOWS[self.how][1]}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        for one in work["units"]:
            self.starts += 1
            said, _ = HOWS[self.how]
            if self.how == "stopped in the middle" and self.starts > 1:
                said = {"ended": "done", "complete": True}
            if self.how.endswith("changed while it ran"):
                (self.root / "aside").write_bytes((self.root / "in").read_bytes())
                (self.root / "aside").rename(self.root / "in")
            (self.root / "a").write_text((self.root / "in").read_text())
            time.sleep(
                0.05
            )  # the clock of the file system has to move after the last write
            ran = {
                "unit": one["unit"],
                "observed_by": "plug-in",
                "asked": [],
                "outputs": {"a": {"path": "a"}},
            }
            self.sink.say({"ran": {**ran, **said}})
        self.sink.say({"done": work["id"]})


def settle(where: pathlib.Path, how: str) -> list[Any]:
    """One run on `where/root` with the store `where/store`: what the engine told, each as `[how, unit, why]`."""
    told = _module().settle(
        does_run=True, store=str(where / "store"), root=str(where / "root"), wanted=[], jobs=1, watch=False, given=[],
        accepted=[], command=[], name="host", version="1", host=Host(where / "root", how), loaded=[],
        loaded_since=(0, time.time_ns()),
    )  # fmt: skip
    return json.loads(json.dumps(told))


@pytest.mark.parametrize("how", list(HOWS))
def test_the_run_after_a_run_is_the_same_in_the_same_process_and_in_another_one(
    tmp_path: pathlib.Path, how: str
) -> None:
    here, there = tmp_path / "here", tmp_path / "there"
    (here / "root").mkdir(parents=True)
    (here / "root" / "in").write_text("1")
    time.sleep(0.05)
    first = settle(here, how)
    assert [unit for _, unit, _ in first] == ["u0"], first
    shutil.copytree(here, there, symlinks=True)

    in_this_process = settle(here, how)
    program = f"import json, pathlib, test_record_as_written as t; print(json.dumps(t.settle(pathlib.Path({str(there)!r}), {how!r})))"
    done = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": str(HERE)},
        capture_output=True,
        text=True,
        check=True,
    )
    in_another_process = json.loads(done.stdout.splitlines()[-1])
    assert in_this_process == in_another_process, (
        first,
        in_this_process,
        in_another_process,
    )


def test_what_changed_while_it_ran_says_more_than_that_nothing_was_said(
    tmp_path: pathlib.Path,
) -> None:
    """Of a run that said nothing of being complete, the gap that its record finds is the reason why it runs next time."""
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "in").write_text("1")
    time.sleep(0.05)
    how = "nothing said, with what changed while it ran"
    settle(tmp_path, how)
    [(ended, _, why)] = settle(tmp_path, how)
    assert (
        ended == "ran" and "in" in why and "nobody said that it is complete" not in why
    ), why
