"""A host with `named` hears each name that the store made itself of a file, as it puts an output back by a name of its
object: the path, and the stamps right before and right after the step, which differ in the time of a change alone.

The last one of an output is its stamp now, so what the host found out about the file before holds with it. A host
without the method gets its outputs put back as before.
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


class Linked:
    """One unit, `u`, writes `a`. Each output that comes back comes back as one more name of the store's object."""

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
            return {"value": {"asks": [], "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        for one in work["units"]:
            (self.root / "a").write_text("made")
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            ran = {"unit": one["unit"], "ended": "done", "complete": True, "observed_by": "plug-in"}
            self.sink.say({"ran": {**ran, "asked": [], "outputs": {"a": {"path": "a"}}}})
        self.sink.say({"done": work["id"]})

    def before_put(self, unit: str, outputs: list[tuple[str, str, str | None]]) -> list[Any]:
        return ["link" for _ in outputs]


class Hears(Linked):
    """The same host, which hears the names."""

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__(root)
        self.heard: list[list[dict[str, Any]]] = []

    def named(self, names: list[dict[str, Any]]) -> None:
        self.heard.append(names)


def _settle(module: Any, where: pathlib.Path, host: Linked) -> str:
    told = module.settle(
        does_run=True, store=str(where / "store"), root=str(where / "root"), wanted=[], jobs=1, watch=False,
        given=[], accepted=[], command=[], name="host", version="1", host=host, loaded=[],
        loaded_since=(0, time.time_ns()),
    )  # fmt: skip
    return {unit: how for how, unit, _ in told}["u"]


def _ran_then_removed(module: Any, where: pathlib.Path) -> pathlib.Path:
    """The unit ran, its object may not be written, as a cache keeps it, and its output is gone."""
    root = where / "root"
    root.mkdir(parents=True)
    assert _settle(module, where, Linked(root)) == "ran"
    for object_ in (where / "store" / "objects").iterdir():
        object_.chmod(0o444)
    time.sleep(0.05)
    (root / "a").unlink()
    return root


def _stamp(path: pathlib.Path) -> dict[str, Any]:
    there = os.lstat(path)
    return {
        "dev": there.st_dev,
        "ino": there.st_ino,
        "size": there.st_size,
        "mode": there.st_mode,
        "mtime": list(divmod(there.st_mtime_ns, 10**9)),
        "ctime": list(divmod(there.st_ctime_ns, 10**9)),
    }


def _plain(stamp: dict[str, Any]) -> dict[str, Any]:
    return {key: list(value) if isinstance(value, (list, tuple)) else value for key, value in stamp.items()}


def test_a_host_with_named_hears_each_name_that_the_store_made(module: Any, tmp_path: pathlib.Path) -> None:
    root = _ran_then_removed(module, tmp_path)
    host = Hears(root)
    assert _settle(module, tmp_path, host) == "restored"
    assert host.heard and all(host.heard), "never an empty list"
    names = [name for heard in host.heard for name in heard]
    for name in names:
        assert set(name) == {"path", "before", "after"}, name
        before, after = _plain(name["before"]), _plain(name["after"])
        assert set(before) == set(after) == {"dev", "ino", "size", "mode", "mtime", "ctime"}, name
        assert {**after, "ctime": before["ctime"]} == before, "only the time of a change moved"
    last = [name for name in names if name["path"] == str(root / "a")]
    assert last, names
    assert _plain(last[-1]["after"]) == _stamp(root / "a")
    assert os.stat(root / "a").st_nlink > 1, "the output is a name of the object"


def test_a_host_without_named_gets_its_output_back_as_before(module: Any, tmp_path: pathlib.Path) -> None:
    root = _ran_then_removed(module, tmp_path)
    assert _settle(module, tmp_path, Linked(root)) == "restored"
    assert (root / "a").read_text() == "made"
    assert os.stat(root / "a").st_nlink > 1, "the output is a name of the object"
