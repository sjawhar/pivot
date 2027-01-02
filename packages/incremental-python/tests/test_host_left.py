"""What a host says its run left at an output, as `left` in the `ran` line beside `outputs`: the engine keeps
the output only where its store reads that there. Somebody can write in the place of the output between the
end of the run and that read. A host that says nothing has its outputs kept as the store reads them.
"""

import hashlib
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


def _left(path: pathlib.Path, says: str) -> dict[str, Any]:
    """What the run left at `path`, as a digest of its bytes or as the stamp of the file."""
    if says == "digest":
        return {"digest": hashlib.sha256(path.read_bytes()).hexdigest()}
    there = path.stat()
    stamp = {
        "device": there.st_dev, "inode": there.st_ino, "size": there.st_size, "mode": there.st_mode,
        "changed": divmod(there.st_ctime_ns, 10**9), "modified": divmod(there.st_mtime_ns, 10**9),
    }  # fmt: skip
    return {"stamp": stamp}


class Host:
    """One unit `u`, which writes `x` to `o`. Where `in_place`, somebody writes `y` over it after the host took
    what the run left, and before the `ran` line."""

    def __init__(self, root: pathlib.Path, says: str | None, in_place: bool) -> None:
        self.root, self.says, self.in_place = root, says, in_place
        self.ran: list[str] = []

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
            self.ran.append(one["unit"])
            out = self.root / "o"
            out.write_bytes(b"x")
            ran = {"unit": "u", "ended": "done", "complete": True, "observed_by": "plug-in", "asked": []}
            ran["outputs"] = {"o": {"path": "o"}}
            if self.says is not None:
                ran["left"] = {"o": _left(out, self.says)}
            if self.in_place:
                time.sleep(0.05)  # a tick of the file system's clock, so that the write moves the times
                with out.open("r+b") as file:
                    file.write(b"y")
            time.sleep(0.05)  # the clock of the file system has to move after the last write
            self.sink.say({"ran": ran})
        self.sink.say({"done": work["id"]})


@pytest.mark.parametrize(
    ("says", "in_place", "runs_again"),
    [
        ("digest", True, True),
        ("stamp", True, True),
        ("digest", False, False),
        ("stamp", False, False),
        (None, True, False),
        (None, False, False),
    ],
)
def test_an_output_is_kept_only_where_the_store_reads_what_the_host_says_its_run_left(
    module: Any, tmp_path: pathlib.Path, says: str | None, in_place: bool, runs_again: bool
) -> None:
    root, store = tmp_path / "root", tmp_path / "store"
    root.mkdir()
    hosts = []
    for _ in range(2):
        host = Host(root, says, in_place)
        module.settle(
            does_run=True, store=str(store), root=str(root), wanted=[], jobs=1, watch=False,
            given=[], accepted=[], command=[], name="host", version="1", host=host, loaded=[],
            loaded_since=(0, time.time_ns()),
        )  # fmt: skip
        hosts.append(host)
    assert hosts[0].ran == ["u"]
    assert hosts[1].ran == (["u"] if runs_again else []), (says, in_place)
    assert (root / "o").read_bytes() == (b"y" if in_place else b"x")
