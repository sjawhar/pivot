"""A host that read the whole project names all its units, and one that did not says which units are gone (`units`). What another unit
left stays, each run names it, and whoever looked at it runs again."""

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


class Stages:
    """`old` and `new` each write `data/<name>`. `reads` writes what `data` lists to `out/seen`."""

    def __init__(self, root: pathlib.Path, units: list[str]) -> None:
        self.root, self.units = root, units

    def began(self, sink: Any) -> None:
        self.sink = sink

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            needs = [unit for unit in self.units if unit != "reads"]
            return {"value": [{"unit": unit, "needs": needs if unit == "reads" else []} for unit in self.units]}
        if "asks" in question:
            asks = [{"dir": "data"}] if question["asks"] == "reads" else []
            return {"value": {"asks": asks, "complete": True}}
        if "may_keep" in question:
            return "yes"
        return {"answer": "a", "text": "", "complete": True}

    def _made(self, unit: str) -> tuple[str, str]:
        if unit == "reads":
            return "out/seen", " ".join(sorted(at.name for at in (self.root / "data").iterdir()))
        return f"data/{unit}", unit

    def run(self, work: Any) -> None:
        for one in work["units"]:
            path, text = self._made(one["unit"])
            (self.root / path).parent.mkdir(exist_ok=True)
            (self.root / path).write_text(text)
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            ran = {"unit": one["unit"], "ended": "done", "complete": True, "observed_by": "plug-in"}
            self.sink.say({"ran": {**ran, "asked": [], "outputs": {"out": {"path": path}}}})
        self.sink.say({"done": work["id"]})


OWN = {"project": {"mine": None}}


def _settle(
    module: Any,
    root: pathlib.Path,
    names: list[str],
    by: str | None = "mine",
    host: Stages | None = None,
    does_run: bool = True,
    **more: Any,
) -> dict[str, str]:
    told = module.settle(
        does_run=does_run, store=str(root.parent / "store"), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[],
        command=[], name="host", version="1", host=host or Stages(root, names), loaded=[], loaded_since=(0, time.time_ns()),
        by={"project": by} if by else {}, **more,
    )  # fmt: skip
    return {unit: how for how, unit, _ in told}


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "mine"
    root.mkdir()
    return root


def _renamed(module: Any, root: pathlib.Path, by: str = "mine") -> None:
    """`old` ran and was renamed to `new`, and the reader listed the files of both, as nobody said that one is left."""
    assert _settle(module, root, ["old", "reads"], by) == {"old": "ran", "reads": "ran"}
    assert _settle(module, root, ["new", "reads"]) == {"new": "ran", "reads": "ran"}
    assert _settle(module, root, ["new", "reads"]) == {"new": "kept", "reads": "kept"}
    assert (root / "out/seen").read_text() == "new old"


def test_what_a_unit_left_that_is_gone_is_named_until_somebody_deletes_it(
    module: Any, root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    _renamed(module, root)
    line = "data/old, which a result of old left, stays: the project does not have that unit any more; delete it, or declare it as an input"
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            assert _settle(module, root, ["new", "reads"], own=OWN, units=["new", "reads"]) == {"new": "kept", "reads": "ran"}
        assert [record.getMessage() for record in caplog.records if "stays" in record.getMessage()] == [line]
        assert (root / "data/old").read_text() == "old"
    (root / "data/old").unlink()
    _settle(module, root, ["new", "reads"], own=OWN, units=["new", "reads"])
    assert (root / "out/seen").read_text() == "new"
    assert _settle(module, root, ["new", "reads"], own=OWN, units=["new", "reads"]) == {"new": "kept", "reads": "kept"}


@pytest.mark.parametrize(
    ("by", "more"),
    [
        ("mine", {"own": OWN}),
        ("mine", {"own": OWN, "units": None}),
        ("mine", {"own": OWN, "units": ["new", "reads", "old"]}),
        ("mine", {"own": OWN, "units": ["new", "reads"], "inputs": ["data/old"]}),
        ("mine", {"own": OWN, "units": ["new", "reads"], "inputs": ["data"]}),
        ("other", {"own": OWN, "units": ["new", "reads"]}),
        ("mine", {"own": OWN, "units": lambda names: []}),
        ("mine", {"own": OWN, "units": lambda names: ["new", "nobody"]}),
        ("mine", {"own": OWN, "units": lambda names: names, "inputs": ["data/old"]}),
        ("other", {"own": OWN, "units": lambda names: names}),
        ("mine", {"own": OWN, "inputs": ["data"]}),
    ],
    ids=[
        "no list",
        "None for the list",
        "the unit is on the list",
        "its file is an input",
        "its directory is an input",
        "another project's result",
        "a function that knows of none",
        "a function that names one that settled, and one that nobody knows",
        "a function, and its file is an input",
        "a function, and another project's result",
        "inputs alone",
    ],
)
def test_nothing_is_left_where_nobody_can_say_so(
    module: Any, root: pathlib.Path, caplog: pytest.LogCaptureFixture, by: str, more: Any
) -> None:
    _renamed(module, root, by)
    with caplog.at_level(logging.INFO):
        assert _settle(module, root, ["new", "reads"], **more) == {"new": "kept", "reads": "kept"}
    assert [record.getMessage() for record in caplog.records if "stays" in record.getMessage()] == []


@pytest.mark.parametrize("units", [["new", "reads"], lambda names: []], ids=["a collection", "a function"])
def test_units_without_the_names_of_the_project_are_an_error(module: Any, root: pathlib.Path, units: Any) -> None:
    with pytest.raises(ValueError, match="without"):
        _settle(module, root, ["new", "reads"], units=units)


@pytest.mark.parametrize(
    "units", [{"new", "reads"}, {"new": 1, "reads": 2}.keys(), lambda names: names], ids=["a set", "keys", "a function"]
)
def test_each_form_can_say_that_a_unit_is_gone(module: Any, root: pathlib.Path, units: Any) -> None:
    _renamed(module, root)
    assert _settle(module, root, ["new", "reads"], own=OWN, units=units) == {"new": "kept", "reads": "ran"}


def test_a_function_is_asked_only_of_what_did_not_settle(module: Any, root: pathlib.Path) -> None:
    asked: list[Any] = []

    def gone(names: Any) -> list[str]:
        asked.append(names)
        return []

    _settle(module, root, ["old", "reads"], own=OWN, units=gone)
    assert asked == [], "each one settled"
    _settle(module, root, ["new"], own=OWN, units=gone)
    assert asked and all(names == ["old", "reads"] for names in asked), asked


def test_the_inputs_are_asked_for_once_and_only_where_something_was_left(module: Any, root: pathlib.Path) -> None:
    asked = []

    def inputs() -> list[Any]:
        asked.append(1)
        return ["data/old"] if (root / "is-tracked").exists() else []

    more: Any = {"own": OWN, "units": lambda names: names, "inputs": inputs}
    for names, ends in ((["old", "reads"], "ran"), (["old", "reads"], "kept"), (["new", "old", "reads"], "ran")):
        assert _settle(module, root, names, **more)["reads"] == ends
    assert asked == [], "nothing was left"
    assert _settle(module, root, ["new", "reads"], **more) == {"new": "kept", "reads": "ran"}
    assert _settle(module, root, ["new", "reads"], does_run=False, **more) == {"new": "holds", "reads": "runs"}
    assert asked == [1, 1]
    (root / "is-tracked").write_text("")
    _settle(module, root, ["new", "reads"], **more)
    assert _settle(module, root, ["new", "reads"], **more) == {"new": "kept", "reads": "kept"}


@pytest.mark.parametrize("does_run", [True, False])
def test_an_error_of_the_inputs_ends_the_call(module: Any, root: pathlib.Path, does_run: bool) -> None:
    def inputs() -> list[Any]:
        raise OSError("a directory that nobody may read")

    _renamed(module, root)
    with pytest.raises(Exception, match="a directory that nobody may read"):
        _settle(module, root, ["new", "reads"], does_run=does_run, own=OWN, units=lambda names: names, inputs=inputs)
    assert (root / "data/old").read_text() == "old"


def test_what_a_function_raises_ends_the_call(module: Any, root: pathlib.Path) -> None:
    def gone(names: Any) -> list[str]:
        raise KeyError("a plan that is not there")

    _renamed(module, root)
    with pytest.raises(Exception, match="a plan that is not there"):
        _settle(module, root, ["new", "reads"], own=OWN, units=gone)


def test_a_prediction_takes_the_project_from_its_names_alone(module: Any, root: pathlib.Path) -> None:
    _renamed(module, root)
    says = _settle(module, root, ["new", "reads"], by=None, does_run=False, own=OWN, units=lambda names: names)
    assert says == {"new": "holds", "reads": "runs"}


def test_nothing_is_known_as_left_where_the_host_has_no_names_of_its_project(module: Any, root: pathlib.Path) -> None:
    _renamed(module, root)
    asked: list[Any] = []
    for units in (["new", "reads"], asked.append):
        ends = _settle(module, root, ["new", "reads"], own={}, units=units, inputs=lambda: asked.append("inputs") or [])
        assert ends == {"new": "kept", "reads": "kept"}
    assert asked == []
    # Whoever forgot them hears of it.
    with pytest.raises(ValueError, match="without the names of the project"):
        _settle(module, root, ["new", "reads"], units=["new", "reads"])


def test_one_text_is_no_collection_of_names(module: Any, root: pathlib.Path) -> None:
    with pytest.raises(TypeError, match="one text"):
        _settle(module, root, ["new", "reads"], own=OWN, units="new")
    _renamed(module, root)
    with pytest.raises(Exception, match="one text"):
        _settle(module, root, ["new", "reads"], own=OWN, units=lambda names: "old")


class Mapped(Stages):
    """`map` writes the names of `wanted` to `list` and makes one unit of each. `reads` waits for them all."""

    def __init__(self, root: pathlib.Path) -> None:
        super().__init__(root, [])

    def all(self) -> list[str]:
        """All units, as the list lies there now."""
        return ["map", "reads", *(f"map@{name}" for name in (self.root / "list").read_text().split())]

    def gone(self, names: list[str]) -> list[str]:
        return [name for name in names if name not in self.all()]

    def _answer(self, question: Any) -> Any:
        if question.get("units") == "map":
            return {"value": [{"unit": unit} for unit in self.all()[2:]]}
        if "units" in question:
            return {"value": [{"unit": "map", "makes": True}, {"unit": "reads", "needs": ["map"]}]}
        if question.get("asks") == "map":
            return {"value": {"asks": [{"file": "wanted"}], "complete": True}}
        return super()._answer(question)

    def _made(self, unit: str) -> tuple[str, str]:
        return ("list", (self.root / "wanted").read_text()) if unit == "map" else super()._made(unit)


def test_a_function_knows_what_another_unit_made_in_this_run(module: Any, root: pathlib.Path, caplog: pytest.LogCaptureFixture) -> None:
    def settle(**more: Any) -> tuple[dict[str, str], list[str]]:
        caplog.clear()
        with caplog.at_level(logging.INFO):
            ends = _settle(module, root, [], host=host, own=OWN, **more)
        return ends, [record.getMessage().split(",")[0] for record in caplog.records if "stays" in record.getMessage()]

    host = Mapped(root)
    (root / "wanted").write_text("a b c")
    time.sleep(0.05)
    made = {"map@a": "ran", "map@b": "ran", "map@c": "ran"}
    assert settle(units=host.gone) == ({"map": "ran", **made, "reads": "ran"}, [])
    kept = {"map": "kept", "map@a": "kept", "map@b": "kept"}
    assert settle(units=host.gone) == ({**kept, "map@c": "kept", "reads": "kept"}, [])
    (root / "wanted").write_text("a b")
    time.sleep(0.05)
    before = host.all()
    assert "map@c" in before, "who names them before the run still knows this one"
    ends, told = settle(units=host.gone)
    assert (ends["map"], told) == ("ran", ["data/map@c"])
    for _ in range(2):
        assert settle(units=host.gone) == ({**kept, "reads": "ran"}, ["data/map@c"])
    assert settle(units=host.gone, does_run=False) == ({**{unit: "holds" for unit in kept}, "reads": "runs"}, ["data/map@c"])
    assert settle(units=before) == ({**kept, "reads": "kept"}, [])
    (root / "data/map@c").unlink()
    settle(units=host.gone)
    assert settle(units=host.gone) == ({**kept, "reads": "kept"}, [])
    assert (root / "out/seen").read_text() == "map@a map@b"


def test_a_unit_that_the_run_makes_is_not_gone_though_nobody_named_it(
    module: Any, root: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    host = Mapped(root)
    for wanted in ("a b", "a", "a b", "a b"):
        (root / "wanted").write_text(wanted)
        time.sleep(0.05)
        with caplog.at_level(logging.INFO):
            caplog.clear()
            ends = _settle(module, root, [], host=host, own=OWN, units=["map", "reads", "map@a"])
        stays = [record.getMessage() for record in caplog.records if "stays" in record.getMessage()]
        assert len(stays) == (wanted == "a"), (wanted, ends, stays)
    assert ends["reads"] == "kept"
