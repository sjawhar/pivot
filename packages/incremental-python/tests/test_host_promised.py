"""`promised` names objects that no store of a call holds, but whose bytes the host checked it can bring.

A call that runs nothing counts them as there and whole, so that a host does not bring the bytes of another machine's result
to say what a run would do with it, and names under `elsewhere` the outputs that are not here; nothing is written. A call
that runs refuses them: a run puts back only what a store holds.
"""

import hashlib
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
    """One unit, `u`, reads `in` and writes it to `a` and to `b`."""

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
        for one in work["units"]:
            for name in ("a", "b"):
                (self.root / name).write_text((self.root / "in").read_text())
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            ran = {"unit": one["unit"], "ended": "done", "complete": True, "observed_by": "plug-in"}
            outputs = {name: {"path": name} for name in ("a", "b")}
            self.sink.say({"ran": {**ran, "asked": [], "outputs": outputs}})
        self.sink.say({"done": work["id"]})


def _settle(module: Any, root: pathlib.Path, store: pathlib.Path, **more: Any) -> dict[str, Any]:
    told = module.settle(
        store=str(store), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[], command=[],
        name="host", version="1", host=Plain(root), loaded=[], loaded_since=(0, time.time_ns()), **more,
    )  # fmt: skip
    return {unit: (how, why) for how, unit, why in told}


def test_a_run_refuses_promised_objects(module: Any, tmp_path: pathlib.Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "in").write_text("1")
    with pytest.raises(ValueError, match="promised"):
        _settle(module, root, tmp_path / "store", does_run=True, promised=["0" * 64])
    assert not (root / "a").exists(), "nothing ran"


def test_a_look_counts_a_promised_object_as_there_and_brings_nothing(module: Any, tmp_path: pathlib.Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "in").write_text("1")
    time.sleep(0.05)
    assert _settle(module, root, tmp_path / "store", does_run=True)["u"][0] == "ran"
    # The store as another machine sends it, without the bytes of the outputs
    lent = tmp_path / "lent"
    shutil.copytree(tmp_path / "store", lent, symlinks=True)
    digest = hashlib.sha256(b"1").hexdigest()
    (lent / "objects" / digest).unlink()
    for name in ("a", "b"):
        (root / name).unlink()

    def look(promised: list[str]) -> tuple[str, Any]:
        return _settle(module, root, tmp_path / "apart", does_run=False, keep_from=[str(lent)], promised=promised)["u"]

    how, why = look([])
    assert how == "runs", (how, why)
    how, why = look([hashlib.sha256(b"2").hexdigest()])
    assert how == "runs", ("another object's promise", how, why)
    how, why = look([digest])
    assert (how, why) == ("restores", {"restores": ["a", "b"], "elsewhere": ["a", "b"]}), "not here, can be brought"
    assert not (root / "a").exists() and not (root / "b").exists(), "the look puts nothing back"
    assert not (lent / "objects" / digest).exists() and not (tmp_path / "apart").exists(), "nothing came"
