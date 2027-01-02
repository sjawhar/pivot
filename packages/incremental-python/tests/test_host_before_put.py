"""A host with `before_put` says of each output that a run would put back whether it is put back.

One that it refuses puts nothing of the unit back, and the unit fails with the host's words. One that it leaves stays as it
is, the unit is kept, and the note is a warning of the logger `incremental`, once. A host without it gets each output put
back, as before, but not over a symbolic link: only `"put"` says that a link may go.
"""

import importlib.util
import logging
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


class Says(Plain):
    """The same host, which says `says` of each output that a run would put back."""

    def __init__(self, root: pathlib.Path, says: dict[str, Any]) -> None:
        super().__init__(root)
        self.says = says
        self.asked: list[tuple[str, list[tuple[str, str, str | None]]]] = []

    def before_put(self, unit: str, outputs: list[tuple[str, str, str | None]]) -> list[Any]:
        for _, path, _ in outputs:
            assert pathlib.Path(path).read_text() == "mine", "nothing is written before the host answers"
        self.asked.append((unit, [tuple(one) for one in outputs]))
        return [self.says.get(name, "put") for name, _, _ in outputs]


def _settle(module: Any, where: pathlib.Path, host: Plain, *, does_run: bool = True) -> dict[str, Any]:
    told = module.settle(
        does_run=does_run, store=str(where / "store"), root=str(where / "root"), wanted=[], jobs=1, watch=False,
        given=[], accepted=[], command=[], name="host", version="1", host=host, loaded=[],
        loaded_since=(0, time.time_ns()),
    )  # fmt: skip
    return {unit: (how, why) for how, unit, why in told}


def _ran_then_mine(module: Any, where: pathlib.Path) -> pathlib.Path:
    """The unit ran on `1`, and somebody wrote `mine` over both of its outputs."""
    root = where / "root"
    root.mkdir(parents=True)
    (root / "in").write_text("1")
    time.sleep(0.05)
    assert _settle(module, where, Plain(root))["u"][0] == "ran"
    for name in ("a", "b"):
        (root / name).write_text("mine")
    time.sleep(0.05)
    return root


def test_a_refused_output_puts_nothing_back_and_fails_the_unit_in_the_hosts_words(
    module: Any, tmp_path: pathlib.Path
) -> None:
    root = _ran_then_mine(module, tmp_path)
    host = Says(root, {"b": {"refuse": "b holds my work"}})
    foreseen = _settle(module, tmp_path, host, does_run=False)["u"]
    how, why = _settle(module, tmp_path, host)["u"]
    assert how == "failed", why
    unplaced = why["unplaced"]
    assert (unplaced["output"], unplaced["step"], unplaced["error"]) == ("b", "refused", "b holds my work")
    assert pathlib.Path(unplaced["path"]) == root.resolve() / "b"
    assert foreseen[1] == why, foreseen
    assert [(root / name).read_text() for name in ("a", "b")] == ["mine", "mine"]
    for unit, outputs in host.asked:
        assert unit == "u"
        assert [(name, pathlib.Path(path).name) for name, path, _ in outputs] == [("a", "a"), ("b", "b")]
        assert all(file is not None and pathlib.Path(file).read_text() == "1" for _, _, file in outputs)
    assert len(host.asked) == 2, host.asked


def test_left_outputs_stay_and_the_unit_is_kept_with_the_note_once(
    module: Any, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = _ran_then_mine(module, tmp_path)
    note = "this output is left as it is"
    host = Says(root, {"a": {"leave": note}, "b": {"leave": note}})
    with caplog.at_level(logging.WARNING, logger="incremental"):
        foreseen = _settle(module, tmp_path, host, does_run=False)["u"]
        caplog.clear()
        how, _ = _settle(module, tmp_path, host)["u"]
    assert (foreseen[0], how) == ("holds", "kept")
    assert [(root / name).read_text() for name in ("a", "b")] == ["mine", "mine"]
    assert [record.getMessage() for record in caplog.records if record.name == "incremental"] == [note]


def test_a_host_without_it_gets_each_output_put_back(module: Any, tmp_path: pathlib.Path) -> None:
    root = _ran_then_mine(module, tmp_path)
    how, why = _settle(module, tmp_path, Plain(root))["u"]
    assert (how, why) == ("restored", {"restores": ["a", "b"]})
    assert [(root / name).read_text() for name in ("a", "b")] == ["1", "1"]


@pytest.mark.parametrize("says", [True, False], ids=["says-put", "without-it"])
def test_an_output_is_put_back_over_a_link_only_for_a_host_that_says_put(
    module: Any, tmp_path: pathlib.Path, says: bool
) -> None:
    root = _ran_then_mine(module, tmp_path)
    moved = tmp_path / "moved"
    moved.write_text("mine")
    (root / "b").unlink()
    (root / "b").symlink_to(moved)
    time.sleep(0.05)
    host = Says(root, {}) if says else Plain(root)
    foreseen = _settle(module, tmp_path, host, does_run=False)["u"]
    assert foreseen[0] == ("restores" if says else "runs"), foreseen
    assert (root / "b").is_symlink(), "a call that runs nothing writes nothing"
    how, why = _settle(module, tmp_path, host)["u"]
    assert how == ("restored" if says else "ran"), why
    assert [(root / name).read_text() for name in ("a", "b")] == ["1", "1"]
    if says:
        assert not (root / "b").is_symlink()
        assert moved.read_text() == "mine", "nothing is written through the link"
