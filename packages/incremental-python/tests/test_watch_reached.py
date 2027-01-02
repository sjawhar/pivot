"""What a read reached is known by how the file looked then, whatever became of the links and directories on the way. In
each of these something changes there while the stage runs, by the stage or by somebody else, and the record says whether
what is there at the end is what the stage read."""

from __future__ import annotations

import json
import pathlib
import threading
import time
from collections.abc import Callable, Sequence

import pytest

import incremental_watch as watch
from incremental_watch import _places
from test_watch_programs import do, root  # noqa: F401 - a fixture

READS = {
    "Python": "open({!r}).read()",
    "a program": "subprocess.run(['cat', {!r}], check=True, capture_output=True)",
}
WRITES = {
    "Python": "open('runs/1/x.txt', 'w').write('own')",
    "a program": "subprocess.run('echo own > runs/1/x.txt', shell=True, check=True)",
    "a program to its output": "subprocess.run('cat words.txt > runs/1/x.txt', shell=True, check=True)",
    "moved into its place": "open('new', 'w').write('own'); os.replace('new', 'runs/1/x.txt')",
    "in two steps": "open('runs/1/x.txt', 'w').write('o'); LINK; open('runs/1/x.txt', 'a').write('wn')",
    "through the link": "open('latest/x.txt', 'w').write('own')",
}
STEPS = """
import os, subprocess, time
def waits():
    open(SIGNS + "/asks", "w").close()
    for _ in range(6000):
        if os.path.exists(SIGNS + "/done"):
            return
        time.sleep(0.01)
    raise TimeoutError("nobody came")
"""


@pytest.fixture(autouse=True)
def files(root: pathlib.Path) -> None:  # noqa: F811
    for name in (
        "runs/1/y.txt",
        "runs/2/x.txt",
        "first/s.txt",
        "second/s.txt",
        "other/1/y.txt",
        "other/1/z.txt",
    ):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    (root / "latest").symlink_to("runs/1")
    (root / "led").symlink_to("first")
    time.sleep(0.05)  # so that all of it is older than the stage


def did(
    root: pathlib.Path,  # noqa: F811
    library: str,
    work: str,
    others: Callable[[], object] | None = None,
    looks_of: Sequence[str] = (),
) -> watch.Record:
    """The record of this work, in which `others` do something while it `waits()`."""
    signs = root.parent / "signs"
    signs.mkdir()

    def act() -> None:
        while not (signs / "asks").exists():
            time.sleep(0.01)
        assert others is not None
        try:
            others()
        finally:
            (signs / "done").touch()

    if others is not None:
        threading.Thread(target=act, daemon=True).start()
    stage = f"SIGNS = {json.dumps(str(signs))}{STEPS}{work}"
    ((record,), _) = do(root, library, stage, looks_of=looks_of)
    return record


def is_as_read(record: watch.Record, path: str) -> bool | None:
    """Whether what is there now is what the stage read, or None where the record leaves that to the times there."""
    assert path in record["files"], record
    moment = record["as_of"].get(path)
    return None if moment is None else moment > record["began"]


@pytest.mark.parametrize("reader", READS)
@pytest.mark.parametrize("writer", WRITES)
def test_its_own_file_read_through_a_link_to_its_directory(
    writer: str,
    reader: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    """Else such a stage would run again each time."""
    read = READS[reader].format("latest/x.txt" if writer != "through the link" else "runs/1/x.txt")
    record = did(root, library, f"{WRITES[writer].replace('LINK', read)}; {read}")
    (path,) = {"latest/x.txt", "runs/1/x.txt"} & {*record["files"]}
    assert is_as_read(record, path), record


def _replaces(root: pathlib.Path) -> None:  # noqa: F811
    (root / "another").write_text("other")
    (root / "another").replace(root / "runs/1/x.txt")


def _exchanges(root: pathlib.Path, name: str, other: str, *more: str) -> None:  # noqa: F811
    (root / name).rename(root / "before")
    (root / other).rename(root / name)
    time.sleep(0.02)
    for new in more:
        (root / name / new).touch()


@pytest.mark.parametrize("reader", READS)
@pytest.mark.parametrize("path", ["latest/x.txt", "runs/1/x.txt"])
def test_its_own_file_that_somebody_replaced_before_it_read_that_back(
    path: str,
    reader: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    work = f"{WRITES['Python']}; waits(); {READS[reader].format(path)}"
    assert not is_as_read(did(root, library, work, lambda: _replaces(root)), path)


@pytest.mark.parametrize("path", ["latest/x.txt", "runs/1/x.txt"])
@pytest.mark.parametrize("more", [[], ["new"]])
def test_its_own_file_in_a_directory_that_somebody_exchanged(
    more: list[str],
    path: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    work = f"{WRITES['Python']}; waits(); open({path!r}).read()"
    record = did(root, library, work, lambda: _exchanges(root, "runs/1", "runs/2", *more))
    assert is_as_read(record, path) is False


def test_its_own_file_that_somebody_wrote_into_before_it_read_that_through_a_link(
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    work = f"{WRITES['Python']}; waits(); open('latest/x.txt').read()"
    record = did(root, library, work, lambda: (root / "runs/1/x.txt").write_text("other"))
    assert not is_as_read(record, "latest/x.txt")


@pytest.mark.parametrize("reader", READS)
@pytest.mark.parametrize(
    ("work", "is_now"),
    [
        pytest.param("TURN; READ", True, id="turned-read"),
        pytest.param("READ; TURN", False, id="read-turned"),
        pytest.param("READ; TURN; READ", False, id="read-turned-read"),
    ],
)
def test_a_file_behind_a_link_that_the_stage_turns(
    work: str,
    is_now: bool,
    reader: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    turn = "os.symlink('second', 'new'); os.replace('new', 'led')"
    work = work.replace("TURN", turn).replace("READ", READS[reader].format("led/s.txt"))
    assert is_as_read(did(root, library, work), "led/s.txt") is is_now


@pytest.mark.parametrize("reader", READS)
@pytest.mark.parametrize("more", [[], ["new"]])
def test_a_file_in_a_directory_that_somebody_exchanged(
    more: list[str],
    reader: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    """A new name in the directory hides from its times that it was moved."""
    work = f"{READS[reader].format('first/s.txt')}; waits()"
    record = did(root, library, work, lambda: _exchanges(root, "first", "second", *more))
    assert is_as_read(record, "first/s.txt") is False


@pytest.mark.parametrize("then", ["", "; os.listdir('first')"], ids=["alone", "and-a-list"])
@pytest.mark.parametrize("more", [[], ["new"]])
def test_a_look_in_a_directory_that_somebody_exchanged(
    more: list[str],
    then: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    """A later list says what each name is, but of the new directory."""
    work = f"os.path.isfile('first/s.txt'); waits(){then}"
    record = did(root, library, work, lambda: _exchanges(root, "first", "second", *more))
    assert record["as_of"]["first/s.txt"] == 0


def test_a_list_of_a_directory_that_somebody_exchanged(
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    work = "os.listdir('runs/1'); waits()"
    record = did(root, library, work, lambda: _exchanges(root, "runs", "other", "new"))
    assert record["found_in"]["runs/1"] == _places.answer_of_names({"y.txt": "file"})


@pytest.mark.parametrize("read", READS.values(), ids=READS)
@pytest.mark.parametrize("name", ["link", "another file"])
def test_how_a_declared_file_looked_as_it_was_read(
    name: str,
    read: str,
    root: pathlib.Path,
    library: str,  # noqa: F811
) -> None:
    """Somebody makes another link to it, or puts another file in its place until the stage has read
    that. The times of the file are the same in both cases, and the file is there again at the end."""
    file, other = root / "words.txt", root / "other.txt"
    other.write_text("new")
    before = file.stat()

    def others() -> None:
        if name == "link":
            (root / "more").hardlink_to(file)
            (root / "more").unlink()
        else:
            file.rename(root / "aside")
            other.rename(file)

    path = str(file)
    put_back = "" if name == "link" else "; os.replace('aside', 'words.txt')"
    record = did(root, library, f"waits(); {read.format(path)}{put_back}", others, looks_of=[path])
    (look,) = record["looks"][path]
    assert file.stat().st_ctime_ns != before.st_ctime_ns
    now = file.stat()
    assert (now.st_ino, now.st_size, now.st_mtime_ns) == (before.st_ino, 3, before.st_mtime_ns)
    assert (look[0] == before.st_ino) is (name == "link"), (look, before)


def test_no_look_of_a_file_that_was_not_read(root: pathlib.Path, library: str) -> None:  # noqa: F811
    """Nor of one that it read by another name: then the host can't tell which it reached."""
    (root / "by").symlink_to("words.txt")
    paths = [str(root / name) for name in ("words.txt", "notes/one.txt")]
    record = did(root, library, "open('by').read()", looks_of=paths)
    assert record["looks"] == {}
