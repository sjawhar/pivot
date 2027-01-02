"""A host that leaves a unit to another run, which made it anew while this one was at work."""

import pathlib
import time
from typing import Any

import pytest
from test_host_later import _module


class Host:
    """`u1` reads `in`, and comes after `u0`. Each makes a file of its own name."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root, self.ran = root, list[str]()
        self.meets_another = False  # as `u1` is about to run, another run has made `u0`

    def began(self, sink: Any) -> None:
        self.sink = sink
        self.lists_both = True

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            both = [{"unit": "u0"}, {"unit": "u1", "needs": ["u0"]}]
            return {"value": both if self.lists_both else [{"unit": "u1"}]}
        if "asks" in question:
            return {"value": {"asks": [{"file": "in"}] if question["asks"] == "u1" else [], "complete": True}}
        return "yes"

    def run(self, work: Any) -> None:
        [one] = work["units"]
        unit = one["unit"]
        if self.meets_another:
            self.meets_another = self.lists_both = False
            (self.root / "u0").write_text("of another run")
            ran: dict[str, Any] = {"unit": unit, "ended": "again"}
        else:
            self.ran.append(unit)
            (self.root / unit).write_text(f"of {unit}")
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            read = [{"file": "in"}] if unit == "u1" else []
            ran = {"unit": unit, "ended": "done", "complete": True, "observed_by": "plug-in", "asked": read}
            ran["outputs"] = {"text": {"path": unit}}
        self.sink.say({"ran": ran})
        self.sink.say({"done": work["id"]})


class Leaves(Host):
    def leaves(self, unit: str) -> bool:
        return unit == "u0"


def _run(host: Host) -> list[Any]:
    return _module().settle(
        does_run=True, store=str(host.root.parent / "store"), root=str(host.root), wanted=["u0", "u1"], jobs=1,
        watch=False, given=[], accepted=[], command=[], name="host", version="1", host=host, loaded=[],
        loaded_since=(0, time.time_ns()),
    )  # fmt: skip


@pytest.mark.parametrize("kind", [Leaves, Host])
def test_a_unit_that_is_left_to_another_run_keeps_its_end(kind: type[Host], tmp_path: pathlib.Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "in").write_text("1")
    time.sleep(0.05)
    host = kind(root)
    assert sorted(unit for _, unit, _ in _run(host)) == ["u0", "u1"] == host.ran
    (root / "in").write_text("2")
    time.sleep(0.05)
    host.meets_another = True
    if kind is Leaves:
        assert sorted(unit for _, unit, _ in _run(host)) == ["u0", "u1"]
    else:
        with pytest.raises(RuntimeError, match="there is no unit u0"):
            _run(host)
    assert host.ran == ["u0", "u1", "u1"]
    assert (root / "u0").read_text() == "of another run"
