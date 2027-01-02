"""The time between two stages of a worker, in which most often nobody uses anything. That ends by a
short way (`_stage._ends_silent_time`), and each stage has to say what it says after the full one."""

from __future__ import annotations

import json
import mmap
import os
import pathlib
import re
import subprocess
import sys
import textwrap
from typing import Any

import pytest
from incremental_watch import _library

# What the project's own code does in a thread that its first stage leaves.
LEFT = """
import ctypes, os, platform, time
c, child = ctypes.CDLL(None), []
fork = {"x86_64": (57,), "aarch64": (220, 17, 0, 0, 0, 0)}[platform.machine()]
c.syscall, c.open, c.close, c.access
def waits(goes, done, over, how):
    goes.wait(20)
    how()
    done.set()
    over.wait(20)
def by_python(): open("words.txt").read()
def by_c():
    c.close(c.open(b"words.txt", os.O_RDONLY))
def by_a_look_of_c(): c.access(b"data", 0)
def by_a_child():
    if not (made := c.syscall(*fork)):
        time.sleep(1)
        by_c()
        os._exit(0)
    child.append(made)
def ends():
    if child:
        os.waitpid(child.pop(), 0)
def not_at_all(): pass
"""
HOST = """
import json, os, struct, sys, threading
import incremental_watch as watch
from incremental_watch import _hooks, _library, _stage

library, scratch, how, moment, is_short, harm = json.loads(sys.argv[1])
root = os.getcwd()
watch.install([os.path.dirname(os.path.abspath(__file__))], scratch + "/kept", library)
sys.path.insert(0, root)
watch.before_stages(root, scratch)
import left

goes, done, over, ways = *(threading.Event() for _ in range(3)), []


def reads():
    # In the middle of what the watch does for itself, and the thread is still heard
    if not goes.is_set():
        goes.set()
        assert done.wait(20)


def then(holder, name, is_before=False, only=lambda *given: True):
    real = getattr(holder, name)

    def runs(*given, **named):
        if is_before and only(*given):
            reads()
        try:
            return real(*given, **named)
        finally:
            if not is_before and only(*given):
                reads()

    setattr(holder, name, runs)


def stage(work):
    watch.begin(root, scratch, aside=[scratch])
    work()
    watch.pause()
    return watch.finish_stage()


short = _stage._ends_silent_time
_stage._ends_silent_time = lambda root: ways.append(is_short and short(root)) or ways[-1]
thread = threading.Thread(target=left.waits, args=(goes, done, over, getattr(left, how)))
first = stage(thread.start)
watch.before_stages(root, scratch)
if moment == "in the time between":
    reads()
os.chdir(root)  # as Pivot does before each stage, and the library notes the directory
watch.pause()
notes = _stage._notes.path
if moment == "once that is over":
    reads()
if harm == "gone":
    os.unlink(notes)
elif harm == "not to be read":
    os.chmod(notes, 0)
elif harm == "cut":
    os.truncate(notes, 20)
elif harm:
    places = {"no notes": 0, "one was lost": _library._LOST}
    with open(notes, "r+b") as file:
        file.seek(_library._USED)
        file.seek(places.get(harm, struct.unpack("<Q", file.read(8))[0]))
        file.write(b"\\1")
ways.clear()
if moment == "as its notes go":
    then(os, "unlink", only=lambda path: str(path).endswith(".notes"))
elif moment == "before the notes of the stage":
    then(_library.Library, "begin", is_before=True)
elif moment == "before the stage is heard":
    then(_hooks, "forget")
second = stage(left.ends)
goes.set()
third = stage(lambda: None)
over.set()
thread.join()
print(json.dumps([ways[0], [first, second, third]]))
"""
MOMENTS = [
    "in the time between",
    "once that is over",
    "as its notes go",
    "before the notes of the stage",
    "before the stage is heard",
]
_EACH_TIME = {"began", "ended", "as_of"}


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    for name in ("project", "host", "scratch"):
        (tmp_path / name).mkdir()
    (tmp_path / "host/host.py").write_text(textwrap.dedent(HOST))
    (tmp_path / "project/left.py").write_text(textwrap.dedent(LEFT))
    (tmp_path / "project/words.txt").write_text("old")
    (tmp_path / "project/data").mkdir()
    return tmp_path / "project"


def ends(
    root: pathlib.Path, library: str, how: str, moment: str, *, is_short: bool, harm: str = ""
) -> tuple[bool, list[dict[str, Any]]]:
    """Whether the short way ended the time between the first two stages, and what each said."""
    given = json.dumps([library, str(root.parent / "scratch"), how, moment, is_short, harm])
    done = subprocess.run(
        [sys.executable, str(root.parent / "host/host.py"), given],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
            # What Python compiles in the first of two runs is a change that the second has not
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    # Each file of notes has a name of its own
    way, records = json.loads(re.sub(r"[^/ ]+\.notes", "the.notes", done.stdout))
    return way, [
        {key: value for key, value in record.items() if key not in _EACH_TIME} for record in records
    ]


def does_kernel_say_who_has_a_file(folder: pathlib.Path) -> bool:
    """Who has it mapped and closed it, as each process has the notes."""
    with (folder / "mapped").open("w+b") as file:
        file.truncate(1)
        held = mmap.mmap(file.fileno(), 1, trackfd=False)
    try:
        return _library._has_no_lease(file.name) is True
    finally:
        held.close()


@pytest.mark.parametrize("moment", MOMENTS)
def test_what_a_left_thread_reads_as_the_next_stage_begins_counts(
    moment: str, root: pathlib.Path, library: str
) -> None:
    """There is no moment between the time between two stages and the stage in which it is not heard."""
    is_short, short = ends(root, library, "by_python", moment, is_short=True)
    assert is_short is (moment != "in the time between")
    assert ["words.txt" in one["files"] for one in short] == [False, True, True]
    assert ends(root, library, "by_python", moment, is_short=False) == (False, short)


@pytest.mark.parametrize("moment", MOMENTS)
def test_what_c_code_reads_as_the_next_stage_begins_counts_as_by_the_full_way(
    moment: str, root: pathlib.Path, library: str
) -> None:
    """The library hears it in the time between, and nobody while the host does something."""
    is_short, short = ends(root, library, "by_c", moment, is_short=True)
    assert is_short is (moment != "in the time between")
    assert ends(root, library, "by_c", moment, is_short=False) == (False, short)
    if moment == "in the time between" and not any("by its name" in str(one) for one in short):
        assert ["words.txt" in one["files"] for one in short] == [False, True, True]


def test_a_look_at_another_directory_is_not_that_of_the_host(
    root: pathlib.Path, library: str
) -> None:
    is_short, short = ends(root, library, "by_a_look_of_c", "in the time between", is_short=True)
    assert not is_short
    assert any("data" in one["links"] for one in short[1:])
    assert ends(root, library, "by_a_look_of_c", "in the time between", is_short=False) == (
        False,
        short,
    )


def test_a_process_that_nobody_said_anything_of_is_heard_after_the_time_between(
    root: pathlib.Path, library: str
) -> None:
    """The library lets a clone by `syscall` go past. Only the kernel says who has its notes, and on
    an overlay it does not: there no way hears the child."""
    is_said = does_kernel_say_who_has_a_file(root.parent)
    is_short, short = ends(root, library, "by_a_child", "in the time between", is_short=True)
    assert is_short is not is_said
    assert ["words.txt" in one["files"] for one in short[:2]] == [False, is_said]
    assert ends(root, library, "by_a_child", "in the time between", is_short=False) == (
        False,
        short,
    )


@pytest.mark.parametrize(
    "harm", ["gone", "not to be read", "cut", "no notes", "one was lost", "one is not whole"]
)
def test_notes_that_nobody_can_read_are_not_taken_for_empty_ones(
    harm: str, root: pathlib.Path, library: str
) -> None:
    if harm == "not to be read" and not os.getuid():
        pytest.skip("root can read each file")
    is_short, short = ends(root, library, "not_at_all", "", is_short=True, harm=harm)
    assert not is_short
    assert all(one["missed"] or one["unheard"] for one in short[1:])
    assert ends(root, library, "not_at_all", "", is_short=False, harm=harm) == (False, short)


def test_a_time_in_which_nobody_used_anything_ends_by_the_short_way(
    root: pathlib.Path, library: str
) -> None:
    is_short, short = ends(root, library, "not_at_all", "", is_short=True)
    assert is_short
    assert [[*one["files"], *one["missed"], *one["unheard"]] for one in short[1:]] == [[], []]
    assert ends(root, library, "not_at_all", "", is_short=False) == (False, short)
