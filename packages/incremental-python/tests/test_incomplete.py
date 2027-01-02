"""`incomplete` gives the words of `complete` of each unit's newest record where that record says that something may be
missing, as a host that gave a result by hand says why the next run has to run its unit. It reads the newest record only:
an older record that says so is no answer once a newer one says that nothing is missing, and the other way round."""

import importlib.util
import os
import pathlib
import time
from typing import Any

_FOUND: list[Any] = []
WHY = "a person gave these files, and something that the unit reads is not as its run found it"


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
    """Units that each read `in` and write a file of their own name. `says` gives, for each unit, what its next `ran`
    line says as `complete` and who observed it; a unit that `says` leaves out is not run."""

    def __init__(
        self, root: pathlib.Path, says: dict[str, tuple[bool | str, str]]
    ) -> None:
        self.root, self.says = root, says

    def began(self, sink: Any) -> None:
        self.sink = sink

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            units = [{"unit": unit, "needs": []} for unit in sorted(self.says)]
            return {"value": units, "complete": True}
        if "asks" in question:
            return {"value": {"asks": [{"file": "in"}], "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        for one in work["units"]:
            unit = one["unit"]
            (self.root / unit).write_text((self.root / "in").read_text())
            time.sleep(
                0.05
            )  # the clock of the file system has to move after the last write
            complete, by = self.says[unit]
            ran = {
                "unit": unit,
                "ended": "done",
                "complete": complete,
                "observed_by": by,
            }
            self.sink.say(
                {"ran": {**ran, "asked": [], "outputs": {"out": {"path": unit}}}}
            )
        self.sink.say({"done": work["id"]})


def _settle(
    root: pathlib.Path, store: pathlib.Path, says: dict[str, tuple[bool | str, str]]
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _module().settle(
        does_run=True, store=str(store), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[],
        command=[], name="host", version="1", host=Host(root, says), loaded=[], loaded_since=(0, time.time_ns()),
    )  # fmt: skip


def test_the_words_of_the_newest_record_that_misses_something(
    tmp_path: pathlib.Path,
) -> None:
    root, store = tmp_path / "root", tmp_path / "store"
    root.mkdir()
    (root / "in").write_text("1")
    units = ["given", "whole", "run", "never"]
    assert _module().incomplete(str(store), units) == {}, "no store yet"

    first = {"given": (WHY, "user"), "whole": (True, "user"), "run": (True, "plug-in")}
    _settle(root, store, first)
    assert _module().incomplete(str(store), units) == {"given": WHY}

    # The next run: `given` runs and leaves a whole record; `run` leaves one that misses something.
    (root / "in").write_text("2")
    second = {
        "given": (True, "plug-in"),
        "whole": (True, "user"),
        "run": ("its run says so", "plug-in"),
    }
    _settle(root, store, second)
    assert _module().incomplete(str(store), units) == {"run": "its run says so"}, (
        "the newest record answers, not an older one"
    )
    assert _module().incomplete(str(tmp_path / "none"), units) == {}, (
        "nothing of a store that is not there"
    )
