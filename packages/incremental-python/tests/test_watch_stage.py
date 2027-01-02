"""What a stage used, heard by Python's hooks alone. The C code and the programs are in `test_watch_programs.py`."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import enum
import functools
import glob
import hashlib
import importlib.util
import inspect
import itertools
import json
import logging
import marshal
import multiprocessing
import multiprocessing.forkserver
import os
import pathlib
import pickle
import posix
import py_compile
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import types
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pytest

import incremental_watch as watch
from incremental_watch import _c_code, _explain, _hooks, _library, _places, _stage

type Finish = Callable[..., watch.Record]
OF_EACH = {
    *("earlier", "earlier_variables", "earlier_searched", "began", "ended", "as_of", "got"),
    *("wrote_in", "found_in", "own_changed", "own_seen", "own_listed", "own_lists"),
    *("may", "may_write", "found_first", "ways"),
}


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    made = tmp_path / "project"
    made.mkdir()
    monkeypatch.chdir(made)
    return made


@pytest.fixture
def stage(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Finish]:
    """Does one stage after the other in this process, and gives the record of each."""
    monkeypatch.setattr(_stage, "_earlier", _stage.Seen())
    monkeypatch.setattr(_stage, "_ended", ())
    monkeypatch.setattr(_stage, "_kept", _stage.Kept(_hooks.is_of_project))
    # Not of the C code that the tests' own libraries have.
    monkeypatch.setattr(_c_code, "_looked_at", {*sys.modules})
    monkeypatch.setattr(_c_code, "_owners", {})
    monkeypatch.setattr(_stage, "_started", {})
    watch.install(own=[root / "host"])

    def run(
        work: Callable[[], object],
        files: tuple[str, ...] = (),
        dirs: tuple[str, ...] = (),
        outs: tuple[str, ...] = (),
        aside: tuple[str, ...] = (),
    ) -> watch.Record:
        def whole(paths: tuple[str, ...]) -> list[str]:
            return [str(root / path) for path in paths]

        scratch = str(root / ".scratch")
        watch.begin(str(root), scratch, whole(files), whole(dirs), whole(aside))
        try:
            work()
        finally:
            watch.pause()
        return watch.finish_stage(whole(outs))

    yield run
    watch.pause()


def used(record: watch.Record) -> dict[str, object]:
    """What is in the record, without what each one has."""
    found = {key: value for key, value in record.items() if value and key not in OF_EACH}
    if found.get("variables") == ["TZ"]:
        del found["variables"]
    return found


def _tried(look: Callable[[str], object], path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        look(path)


def answer(*names: str, **kinds: str) -> str:
    """The engine's, for a directory with these files."""
    return _places.answer_of_names({**dict.fromkeys(names, "file"), **kinds})


def in_a_new_process(program: str, place: pathlib.Path) -> str:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        cwd=place,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(place), *sys.path])},
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    return done.stdout


def test_a_file_that_it_reads_counts(root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("old")
    assert used(stage(lambda: open("words.txt").read())) == {"files": ["words.txt"]}


def test_a_file_that_is_not_there_counts(stage: Finish) -> None:
    def work() -> None:
        with pytest.raises(FileNotFoundError):
            open("maybe.txt")

    assert used(stage(work)) == {"files": ["maybe.txt"]}


def test_a_path_with_dots_is_the_same_file(root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("old")
    record = stage(lambda: open("./sub/../words.txt").read() if (root / "sub").mkdir() else None)
    assert "files" not in used(record)
    record = stage(lambda: open("./sub/../words.txt").read())
    assert used(record) == {"files": ["words.txt"]}


def test_a_file_outside_the_project_has_its_whole_path(root: pathlib.Path, stage: Finish) -> None:
    other = root.parent / "other.txt"
    other.write_text("old")
    dated = {str(other): other.stat().st_ctime_ns}
    assert used(stage(other.read_text)) == {"files": [str(other)], "dated": dated}


def test_what_it_only_writes_does_not_count(root: pathlib.Path, stage: Finish) -> None:
    (root / "there.txt").write_text("old")

    def work() -> None:
        (root / "new.txt").write_text("x")
        (root / "there.txt").write_text("x")

    assert used(stage(work)) == {}


def test_a_file_that_it_read_and_then_wrote_counts_as_it_left_it(
    root: pathlib.Path, stage: Finish
) -> None:
    held = root / "held.txt"
    held.write_text("1")
    record = stage(lambda: held.write_text(held.read_text() + "1"))
    assert used(record) == {"left": ["held.txt"]}
    assert record["found_first"] == {"held.txt": sha256(b"1")}


def test_a_file_that_it_reads_and_adds_to_counts_as_it_left_it(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "log.txt").write_text("1")

    def work() -> None:
        with open("log.txt", "a+") as log:
            log.write("2")

    assert used(stage(work)) == {"left": ["log.txt"]}


@pytest.mark.parametrize("is_there", [False, True])
def test_a_file_at_whose_end_it_only_writes_is_said_and_does_not_count(
    is_there: bool, root: pathlib.Path, stage: Finish
) -> None:
    """Two stages can write in one file: each would run again after the other."""
    if is_there:
        (root / "log.txt").write_text("1")

    def work() -> None:
        with open("log.txt", "a") as log:
            log.write("2")

    assert used(stage(work)) == {"missed": [_hooks.AT_ITS_END.format("log.txt")]}


def test_what_logging_writes_is_not_said(root: pathlib.Path, stage: Finish) -> None:
    def work() -> None:
        handler = logging.FileHandler("log.txt")
        handler.handle(logging.makeLogRecord({"msg": "one"}))
        handler.close()

    for _ in range(2):
        assert used(stage(work)) == {}
    assert (root / "log.txt").read_text() == "one\n" * 2


MAKES = {
    "pathlib.Path('it').exists() or pathlib.Path('it').write_text('new')": True,
    "open('it', 'a+').write('new')": True,
    "contextlib.suppress(OSError).__enter__(), posix.close(os.open('it', os.O_RDWR | os.O_CREAT))": True,
    "sqlite3.connect('it').execute('create table one (two)').connection.close()": True,
    "open('it', 'w').close()": False,
    "open('it', 'x').close()": False,
}


@pytest.mark.parametrize("make", MAKES)
def test_a_file_that_was_not_there_and_that_it_made_has_two_right_answers(
    make: str, root: pathlib.Path, stage: Finish
) -> None:
    record = stage(lambda: eval(make))
    assert (root / "it").is_file()
    expected = ({"left": ["it"]}, {"it": None}) if MAKES[make] else ({}, {})
    if "sqlite3" in make:
        beside = ["it-journal", "it-wal"]
        said = {**expected[0], "files": beside, "hollow": beside}
        expected = (said, {"it": None, **dict.fromkeys(beside)})
    assert (used(record), record["got"]) == expected


def test_a_file_that_was_not_there_and_is_not_there_again(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        assert not os.path.exists("lock")
        pathlib.Path("lock").write_text("")
        os.remove("lock")

    record = stage(work)
    assert (used(record), record["got"]) == ({"links": ["lock"]}, {"lock": None})


def test_a_file_that_it_made_and_then_read_counts_as_it_left_it(
    root: pathlib.Path, stage: Finish
) -> None:
    held = root / "held.txt"

    def work() -> str:
        if not held.exists():
            held.write_text("made")
        return held.read_text()

    assert used(stage(work)) == {"left": ["held.txt"]}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


MADE_FROM_NOTHING = {
    "open('held.txt', 'w').write('own')": "the file was there and it emptied it",
    "os.truncate('held.txt', 0), open('held.txt', 'r+').write('own')": "emptied, then written in place",
    "open('held.txt.beside', 'w').write('own'), os.replace('held.txt.beside', 'held.txt')": "its own file by another name",
    "os.remove('held.txt'), open('held.txt', 'w').write('own')": "removed and made anew",
    "open('new.txt', 'w').write('own')": "a new file",
}


@pytest.mark.parametrize("make", MADE_FROM_NOTHING)
def test_what_it_made_from_nothing_and_then_read_is_its_own_and_no_input(
    make: str, root: pathlib.Path, stage: Finish
) -> None:
    """Another stage can declare the file, and its run put its own bytes back: this stage would
    then run again and write over them, each time (row 242)."""
    (root / "held.txt").write_text("of another")

    def work() -> None:
        eval(make, {"os": os})
        path = "new.txt" if "new.txt" in make else "held.txt"
        assert open(path).read() == "own"

    record = stage(work)
    assert used(record) == {}
    assert record["found_first"] == {}


IN_PLACE = {
    "open('held.txt', 'a').write('2'); open('held.txt').read()": ("1", "12"),
    "f = open('held.txt', 'r+'); f.seek(0); f.write('2'); f.close(); open('held.txt').read()": (
        "1",
        "2",
    ),
    "open('held.txt').read(); open('held.txt', 'w').write('2')": ("1", "2"),
    "open('held.txt').read(); os.replace('other.txt', 'held.txt')": ("1", "of other"),
    "os.replace('other.txt', 'held.txt'); open('held.txt').read()": ("of other", "of other"),
    "open('held.txt').read(); os.remove('held.txt'); open('held.txt', 'w').write('2')": ("1", "2"),
}


@pytest.mark.parametrize("change", IN_PLACE)
def test_what_it_found_in_a_file_that_it_read_and_changed_is_kept_beside_what_it_left(
    change: str, root: pathlib.Path, stage: Finish
) -> None:
    """It read what was there before its first change, changed it in place or added to it, or took
    it from a file that it did not make: that is what it ran on."""
    (root / "held.txt").write_text("1")
    (root / "other.txt").write_text("of other")
    found, left = IN_PLACE[change]
    record = stage(lambda: exec(change, {"os": os}))
    assert (root / "held.txt").read_text() == left
    assert "held.txt" in record["left"]
    assert record["found_first"]["held.txt"] == sha256(found.encode())


def test_what_somebody_else_wrote_after_the_stage_read_it_is_not_what_it_found(
    root: pathlib.Path, stage: Finish
) -> None:
    held = root / "held.txt"
    held.write_text("1")

    def work() -> None:
        held.read_text()
        with _hooks.quiet():  # not the stage: nobody hears it
            held.write_text("other")
            os.utime(held, ns=(1, 1))
        held.write_text("2")

    record = stage(work)
    assert record["left"] == ["held.txt"]
    assert record["found_first"] == {}


def test_what_it_found_in_a_large_file_is_not_kept(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_stage, "_FOUND_AT_MOST", 3)
    (root / "small.txt").write_text("1")
    (root / "large.txt").write_text("1234")

    def work() -> None:
        for name in ("small.txt", "large.txt"):
            with open(name, "a") as file:
                file.write("x")
            open(name).read()

    record = stage(work)
    assert record["left"] == ["large.txt", "small.txt"]
    assert record["found_first"] == {"small.txt": sha256(b"1")}


def test_what_comes_from_where_the_host_keeps_its_own_is_not_read_for_the_record(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Most of that are outputs, and to read each takes the longer the larger it is."""
    (root / ".host").mkdir()
    (root / ".host/new.txt").write_text("1")
    (root / "words.txt").write_text("2")
    os.utime(root / "words.txt", (1, 1))
    read, real = set[str](), _stage._content_of
    monkeypatch.setattr(_stage, "_content_of", lambda *given: read.add(given[0]) or real(*given))

    def work() -> None:
        for source, made in ((".host/new.txt", "out.txt"), ("words.txt", "other.txt")):
            os.rename(source, made)
            open(made).read()

    record = stage(work, aside=(".host",))
    assert read == {str(root / "words.txt")}
    assert record["left"] == ["other.txt", "out.txt", "words.txt"]
    assert record["found_first"] == dict.fromkeys(("other.txt", "words.txt"), sha256(b"2"))


def test_a_file_that_it_put_in_place_by_another_name_is_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        (root / "aside.txt").write_text("made")
        os.replace("aside.txt", "held.txt")
        os.symlink("held.txt", "link.txt")
        os.link("held.txt", "second.txt")
        names = ("held.txt", "link.txt", "second.txt")
        for name in names:
            (root / name).read_text()
        for name in names:
            (root / name).unlink()

    assert used(stage(work)) == {}


def test_what_it_makes_in_a_new_directory_is_its_own(root: pathlib.Path, stage: Finish) -> None:
    def work() -> None:
        (root / "work/deep").mkdir(parents=True)
        (root / "work/one.txt").write_text("x")
        assert (root / "work/one.txt").exists() and (root / "work/deep").is_dir()

    assert used(stage(work)) == {}


def test_what_others_put_into_a_directory_that_it_makes_and_lists_counts(
    root: pathlib.Path, stage: Finish
) -> None:
    """It makes the directory only where nothing is there. Once somebody else has put a file there,
    it lists that one too."""

    def work() -> None:
        os.makedirs("work/deep", exist_ok=True)
        (root / "work/one.txt").write_text("x")
        os.listdir("work")
        os.listdir("work/deep")

    record = stage(work)
    assert used(record) == {"others_in": {"work": ["deep", "one.txt"], "work/deep": []}}
    assert record["found_in"] == {"work": answer(), "work/deep": answer()}
    # And now it is there
    assert used(stage(work)) == {
        "dirs": ["work", "work/deep"],
        "made_in": {"work": ["one.txt"]},
        "itself": ["work/deep"],
    }


def test_what_others_put_into_a_directory_that_it_empties_first_does_not_count(
    root: pathlib.Path, stage: Finish
) -> None:
    """Two stages that empty the same directory and then list it start each other for nothing."""

    def work() -> None:
        shutil.rmtree("work", ignore_errors=True)
        os.makedirs("work/deep")
        (root / "work/one.txt").write_text("x")
        os.listdir("work")
        os.listdir("work/deep")

    nobody_was_there = {"others_in": {"work": ["deep", "one.txt"], "work/deep": []}}
    assert used(stage(work)) == nobody_was_there
    (root / "work/other.txt").write_text("x")
    assert used(stage(work)) == {}


def test_what_others_put_into_a_directory_that_it_lists_and_then_empties_counts(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        os.makedirs("work", exist_ok=True)
        os.listdir("work")
        shutil.rmtree("work")
        os.mkdir("work")

    assert used(stage(work)) == {"others_in": {"work": []}}


def test_what_somebody_else_puts_there_meanwhile_is_not_as_it_saw_it(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        os.mkdir("work")
        os.listdir("work")
        subprocess.run([sys.executable, "-c", "open('work/other', 'w')"], check=True)

    record = stage(work)
    assert record["others_in"] == {"work": []}
    assert record["found_in"] == {"work": answer()}


def test_what_it_does_not_find_in_a_directory_that_it_makes_counts(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        os.makedirs("work", exist_ok=True)
        for name in ("one.txt", "two.txt"):
            os.path.exists(f"work/{name}")
        (root / "work/one.txt").write_text("x")

    record = stage(work)
    assert used(record) == {"links": ["work/two.txt"], "left": ["work/one.txt"]}
    assert record["got"] == {"work/one.txt": None, "work/two.txt": None}


def test_a_directory_that_it_makes_and_lists_and_that_nobody_else_can_know_does_not_count(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One that is gone at its end, one with a name that is another one each time, and what it
    declared."""
    (root.parent / "temporary").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root.parent / "temporary"))

    def work() -> None:
        os.mkdir("work")
        os.listdir("work")
        os.rmdir("work")
        os.mkdir("out")
        os.listdir("out")
        os.path.exists("out/no")
        made = tempfile.mkdtemp()
        os.listdir(made)
        os.path.exists(f"{made}/no")

    assert used(stage(work, outs=("out",))) == {}


def test_a_directory_that_was_there_does_not_become_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "notes/one.txt").write_text("old")

    def work() -> None:
        os.makedirs("notes", exist_ok=True)
        (root / "notes/one.txt").read_text()

    assert used(stage(work)) == {"files": ["notes/one.txt"], "links": ["notes"]}


@pytest.mark.parametrize("lists", [os.listdir, os.scandir])
def test_a_directory_that_it_lists_counts(
    root: pathlib.Path, stage: Finish, lists: Callable[[str], Iterable[object]]
) -> None:
    (root / "notes").mkdir()
    assert used(stage(lambda: list(lists("notes")))) == {"dirs": ["notes"]}
    assert used(stage(lambda: list(lists(f"{root}/notes/")))) == {"dirs": ["notes"]}


OF_ENTRIES = {
    "entry.stat()": {"files": ["notes/a.txt"], "links": ["notes/led"]},
    "entry.stat(follow_symlinks=False)": {"files": ["notes/a.txt"], "links": ["notes/led"]},
    "entry.is_dir()": {"links": ["notes/led"]},
    "entry.is_file()": {"links": ["notes/led"]},
    "os.DirEntry.is_file(entry)": {"links": ["notes/led"]},
    "entry.is_dir(follow_symlinks=False), entry.is_symlink(), entry.inode(), entry.name": {},
}


@pytest.mark.parametrize("place", ["'notes'", "b'notes'", "at"])
@pytest.mark.parametrize("look", OF_ENTRIES)
def test_what_an_entry_of_a_directory_asks_the_disk_counts(
    place: str, look: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes/deep").mkdir(parents=True)
    (root / "notes/a.txt").write_text("a")
    (root / "notes/led").symlink_to("deep")
    at = os.open("notes", os.O_RDONLY)
    text = f"for entry in os.scandir({place}): {look}"
    try:
        record = used(stage(lambda: exec(text, {"os": os, "at": at})))
    finally:
        os.close(at)
    if "stat()" in look:  # of what the link leads to
        assert record.pop("links") in (["notes/deep", "notes/led"], ["notes/led"])
        assert record == {"files": ["notes/a.txt"], "dirs": ["notes"]}
    else:
        assert record == {"dirs": ["notes"], **OF_ENTRIES[look]}


def test_an_entry_of_a_directory_is_as_python_gives_it(root: pathlib.Path, stage: Finish) -> None:
    (root / "notes/deep").mkdir(parents=True)
    (root / "notes/a.txt").write_text("a")
    real = {entry.name: entry for entry in os.scandir("notes")}

    def looks(entries: Iterable[os.DirEntry[str]]) -> list[object]:
        return sorted(
            (repr(entry), os.fspath(entry), entry.path, entry.inode(), entry.stat().st_ino)
            + (entry.is_dir(), entry.is_file(), entry.is_symlink(), entry.is_junction())
            for entry in entries
        )

    def work() -> None:
        with os.scandir("notes") as entries:
            first = next(entries)
            assert isinstance(first, os.DirEntry) and isinstance(first, type(real["deep"]))
            assert type(first) is os.DirEntry and issubclass(type(real["deep"]), os.DirEntry)
            assert looks([first, *entries]) == looks(real.values())
        assert [*filter(os.DirEntry.is_dir, os.scandir("notes"))][0].name == "deep"
        assert os.DirEntry.is_dir(real["deep"]) and os.DirEntry.stat(real["a.txt"]).st_size == 1
        assert not isinstance("notes", os.DirEntry) and os.DirEntry[str]
        shutil.copytree("notes", "copy")
        assert sorted(os.listdir("copy")) == ["a.txt", "deep"]
        shutil.rmtree("copy")
        os.scandir("notes").close()

    assert "notes/a.txt" in stage(work)["files"]


@pytest.mark.parametrize(
    ("walk", "links"),
    [
        ("list(os.walk('notes'))", ["notes/led"]),
        ("list(os.fwalk('notes'))", ["notes/led"]),
        ("list(pathlib.Path('notes').walk(follow_symlinks=True))", ["notes/led"]),
        ("glob.glob('notes/*/')", ["notes/led"]),
        ("list(pathlib.Path('notes').glob('*/'))", ["notes/led"]),
        ("list(pathlib.Path('notes').glob('a.txt'))", ["notes/a.txt"]),
        ("list(pathlib.Path('notes').glob('*/no.txt'))", ["notes/led", "notes/led/no.txt"]),
    ],
)
def test_a_walk_counts_for_where_the_links_in_it_lead(
    walk: str, links: list[str], root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "deep").mkdir()
    (root / "notes/a.txt").write_text("a")
    (root / "notes/led").symlink_to("../deep")
    given = {"os": os, "glob": glob, "pathlib": pathlib}
    record = stage(lambda: exec(walk, given))
    assert {*links} <= {*record["links"], *record["files"]}
    assert "notes/a.txt" not in record["files"]


def test_the_names_that_it_made_in_a_listed_directory_are_said(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()

    def work() -> None:
        (root / "notes/own.txt").write_text("x")
        (root / "notes/more").mkdir()
        os.listdir("notes")

    assert used(stage(work)) == {"dirs": ["notes"], "made_in": {"notes": ["more", "own.txt"]}}


@pytest.mark.parametrize(
    ("steps", "is_own"),
    [
        ("look write", False),
        ("look remove write", False),
        ("remove look write", True),
        ("remove write look", True),
        ("write look remove write", True),
        ("look leave make", False),
        ("leave look make", True),
    ],
)
def test_a_name_that_it_saw_before_it_made_it_anew_is_not_its_own(
    steps: str, is_own: bool, root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes/sub").mkdir(parents=True)
    (root / "notes/own.txt").write_text("old")
    ways = {
        "look": lambda: os.listdir("notes"),
        "write": lambda: (root / "notes/own.txt").write_text("new"),
        "remove": lambda: os.remove("notes/own.txt"),
        "leave": lambda: os.rmdir("notes/sub"),
        "make": lambda: os.mkdir("notes/sub"),
    }
    record = stage(lambda: [ways[step]() for step in steps.split()])
    names = ["sub" if "make" in steps else "own.txt"]
    assert record["made_in"] == ({"notes": names} if is_own else {})


@pytest.mark.parametrize(
    ("before", "expected"),
    [
        ("os.listdir('notes')", {"dirs": ["notes"], "itself": ["notes"]}),
        ("open('notes/own.txt').read()", {"left": ["notes/own.txt"]}),
        ("os.path.exists('notes/sub/deep.txt')", {"links": ["notes/sub/deep.txt"]}),
        ("os.listdir('notes/sub')", {"dirs": ["notes/sub"]}),
        ("os.path.exists('notes')", {}),
        ("os.path.exists('notes/sub')", {}),
        ("None", {}),
    ],
)
def test_what_it_saw_in_a_directory_before_it_made_it_anew_counts(
    before: str, expected: dict[str, object], root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes/sub").mkdir(parents=True)
    (root / "notes/own.txt").write_text("old")

    def work() -> None:
        eval(before, {"os": os})
        shutil.rmtree("notes")
        os.makedirs("notes/sub")
        (root / "notes/own.txt").write_text("new")

    assert used(stage(work)) == expected


def test_the_names_of_a_directory_that_it_moved_away_are_not_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "notes/own.txt").write_text("old")
    os.utime(root / "notes", (1, 1))  # or it could be of the stage

    def work() -> None:
        os.listdir("notes")
        os.rename("notes", "before")
        os.mkdir("notes")
        (root / "notes/own.txt").write_text("new")

    assert used(stage(work)) == {"dirs": ["notes"], "left": ["notes"]}


@pytest.mark.parametrize("is_other_there", [False, True])
def test_a_name_that_was_there_only_as_the_stage_listed_it_is_no_name_of_its_begin(
    is_other_there: bool, root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    os.utime(root / "notes", (1, 1))

    def work() -> None:
        (root / "notes/own.txt").write_text("own")
        with _hooks.quiet():
            if is_other_there:
                (root / "notes/other.txt").write_text("")
        os.listdir("notes")
        os.path.exists("notes/no")
        with _hooks.quiet():
            (root / "notes/other.txt").unlink(missing_ok=True)

    assert stage(work)["as_of"].keys() == (set() if is_other_there else {"notes/no"})


@pytest.mark.parametrize(
    ("before", "expected"),
    [
        ("os.path.exists('new/other.txt')", {"links": ["new/other.txt"]}),
        ("glob.glob('new/*.txt')", {"dirs": ["new"], "made_in": {"new": ["own.txt", "sub"]}}),
        ("os.path.exists('new')", {}),
        ("os.path.exists('new/sub')", {}),
        ("glob.glob('new/sub/*.txt')", {"dirs": ["new/sub"]}),
    ],
)
def test_what_it_looked_for_in_a_directory_that_it_then_made_counts(
    before: str, expected: dict[str, object], root: pathlib.Path, stage: Finish
) -> None:
    """And it is as of a moment at which only the stage itself had put something there."""

    def work() -> None:
        eval(before, {"os": os, "glob": glob})
        os.makedirs("new/sub")
        (root / "new/own.txt").write_text("own")

    record = stage(work)
    assert used(record) == expected
    assert record["found_in"] == {path: answer() for path in record["dirs"]}
    as_of = {path for path, at in record["as_of"].items() if at > record["began"]}
    assert as_of == {*record["links"]}


def test_what_was_in_a_directory_that_it_removes_gives_it_nothing(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes/sub").mkdir(parents=True)
    (root / "notes/own.txt").write_text("old")

    def _rmtree_of_the_project() -> None:
        for entry in os.scandir("notes"):
            entry.stat()

    assert used(stage(lambda: shutil.rmtree("notes"))) == {"links": ["notes"]}
    os.mkdir("notes")
    (root / "notes/own.txt").write_text("old")
    found = used(stage(_rmtree_of_the_project))
    assert found == {"dirs": ["notes"], "files": ["notes/own.txt"]}


def test_a_file_that_it_read_before_it_removed_and_made_it_is_left(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "own.txt").write_text("old")

    def work() -> None:
        (root / "own.txt").read_text()
        (root / "own.txt").unlink()
        (root / "own.txt").write_text("new")

    assert used(stage(work)) == {"left": ["own.txt"]}


def test_a_name_that_it_failed_to_make_is_not_said(root: pathlib.Path, stage: Finish) -> None:
    def work() -> None:
        with pytest.raises(FileNotFoundError):
            os.rename("absent", "notes")
        os.listdir(".")

    assert used(stage(work)) == {"dirs": ["."], "links": ["absent"]}


@pytest.mark.parametrize("look", ["exists", "isfile", "islink", "readlink"])
def test_a_look_whether_something_is_there_asks_no_content(
    root: pathlib.Path, stage: Finish, look: str
) -> None:
    (root / "words.txt").write_text("old")
    (root / "link.txt").symlink_to("words.txt")
    asks = getattr(os if look == "readlink" else os.path, look)
    behind = ["words.txt"] if look in {"exists", "isfile"} else []
    assert used(stage(lambda: asks("link.txt"))) == {"links": ["link.txt", *behind]}


@pytest.mark.parametrize("look", ["getsize", "stat", "Path.stat"])
def test_a_look_at_the_size_asks_the_content(root: pathlib.Path, stage: Finish, look: str) -> None:
    (root / "words.txt").write_text("old")
    asks = {"getsize": os.path.getsize, "stat": os.stat, "Path.stat": pathlib.Path.stat}[look]
    assert used(stage(lambda: asks(root / "words.txt"))) == {"files": ["words.txt"]}


def test_what_it_declared_does_not_count(root: pathlib.Path, stage: Finish) -> None:
    (root / "data").mkdir()
    (root / "data/one.txt").write_text("x")
    (root / "table.txt").write_text("x")

    def work() -> None:
        (root / "table.txt").read_text()
        (root / "data/one.txt").read_text()
        os.listdir("data")
        assert (root / "data").exists()

    assert used(stage(work, files=("table.txt", "data/one.txt"), dirs=("data",))) == {}


def test_its_outputs_do_not_count(root: pathlib.Path, stage: Finish) -> None:
    (root / "out").mkdir()

    def work() -> None:
        assert not (root / "out/made.txt").exists()
        (root / "out/made.txt").write_text("x")
        (root / "out/made.txt").read_text()

    assert used(stage(work, outs=("out",))) == {}


def test_what_a_stage_puts_out_counts_for_no_later_one(root: pathlib.Path, stage: Finish) -> None:
    (root / "made.txt").write_text("before")

    def work() -> None:
        (root / "made.txt").read_text()
        (root / "made.txt").write_text("x")

    assert used(stage(work, outs=("made.txt",))) == {}
    assert used(stage(lambda: None)) == {}


def test_what_the_host_keeps_does_not_count(root: pathlib.Path, stage: Finish) -> None:
    (root / ".host").mkdir()
    (root / ".host/state").write_text("x")
    assert used(stage((root / ".host/state").read_text, aside=(".host",))) == {}


@pytest.mark.parametrize("where", ["host", "."], ids=["the host", "the stage"])
def test_what_changes_where_the_host_keeps_its_own_is_told_without_a_look_there(
    where: str, root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record is the one that it is with all looks. A host makes each output there first."""
    source = """
import os
def use():
    os.mkdir('.host/new'), open('.host/new/a', 'w').close(), os.listdir('.host/new')
    os.rename('.host/new/a', '.host/new/b'), os.chmod('.host/new/b', 0o600)
    os.symlink('b', '.host/new/c'), os.link('.host/new/b', '.host/new/d')
    os.rename('.host/new/b', 'outputs/b'), os.rename('.host/new/d', '.host/d')
    os.remove('.host/new/c'), os.rmdir('.host/new'), os.rename('.host/old', '.host/kept')
    os.rename('words.txt', '.host/words.txt'), os.listdir('.host'), os.remove('.host/d')
"""
    code: dict[str, Callable[[], object]] = {}
    exec(compile(source, str(root / where / "code.py"), "exec"), code)
    looks, names = [], _stage._names
    monkeypatch.setattr(_stage, "_names", lambda *given: looks.append(given[0]) or names(*given))

    def record() -> dict[str, object]:
        for name in ("outputs", ".host"):
            shutil.rmtree(root / name, ignore_errors=True)
            (root / name).mkdir()
            os.utime(root / name, (1, 1))
        (root / ".host/old").write_text("x")
        os.utime(root / ".host", (1, 1))
        (root / "words.txt").write_text("x")
        os.utime(root / "words.txt", (1, 1))
        looks.clear()
        found = stage(code["use"], aside=(".host",))
        return {
            key: value for key, value in found.items() if key not in {"began", "ended", "as_of"}
        }

    record()  # the first stage of a process says so
    short = record()
    assert str(root / ".host") not in looks
    monkeypatch.setattr(_places.Places, "is_own", lambda self, path: False)
    assert record() == short
    assert str(root / ".host") in looks
    assert short["wrote_in"] == [".", ".host", ".host/new", "outputs"]
    changed = {} if where == "host" else {".": {"write": True}, "outputs": {"write": True}}
    assert short["may"] == changed
    assert short["left"] == ([] if where == "host" else ["words.txt"])


def test_what_the_host_itself_uses_does_not_count(root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("old")
    os.utime(root / "words.txt", (1, 1))
    (root / "outputs").mkdir()
    source = """
import contextlib, os
def use():
    os.link('words.txt', 'outputs/words.txt')
    open('words.txt').read()
    os.path.getsize('words.txt')
    os.close(os.open('words.txt', os.O_RDONLY))
    os.environ.get('HOSTS')
    os.listdir('.')
    os.makedirs('outputs', exist_ok=True)
    for change in (lambda: os.remove('no'), lambda: os.rename('no', 'other')):
        with contextlib.suppress(FileNotFoundError):
            change()
"""
    host: dict[str, Callable[[], object]] = {}
    exec(compile(source, str(root / "host/code.py"), "exec"), host)
    assert used(stage(host["use"])) == {}


def test_a_variable_counts_with_its_name(stage: Finish, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEVEL", "1")

    def work() -> None:
        os.environ["LEVEL"]
        os.environ.get("MAYBE")
        os.environ.get("TMPDIR")

    record = stage(work)
    assert record["variables"] == ["LEVEL", "MAYBE", "TZ"]
    assert record["of_project"] == ["LEVEL", "MAYBE"]


def test_a_copy_of_all_variables_asks_for_no_one_of_them(
    stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEVEL", "1")
    monkeypatch.setenv("_", "of one letter")

    def work() -> None:
        assert {**os.environ}["LEVEL"] == os.environ.copy()["LEVEL"] == "1"
        assert dict(os.environ.items())["LEVEL"] == "1"

    record = stage(work)
    assert record["variables"] == ["TZ"]
    assert record["missed"] == [
        "it took all variables at once; which of them it used is not compared"
    ]


def test_what_was_used_before_the_first_stage_counts_for_each(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "settings.txt").write_text("old")
    watch.before_stages(str(root), str(root / ".scratch"))
    (root / "settings.txt").read_text()
    assert stage(lambda: None)["earlier"] == ["settings.txt"]
    assert stage(lambda: None)["earlier"] == ["settings.txt"]


FOUND = {
    "os.path.exists('no')": {"no": None},
    "os.path.exists('notes')": {"notes": "directory"},
    "os.path.exists('words.txt')": {"words.txt": "file"},
    "os.path.exists('led')": {"notes": "directory"},
    "os.path.exists('led to nothing')": {"led to nothing": "nowhere", "nowhere": None},
    "open('led to nothing')": {"led to nothing": "nowhere"},
    "os.symlink('nowhere', 'new'); open('new')": {"nowhere": None},
    "os.lstat('led to nothing')": {},
    "os.path.exists('led to nothing'); another('nowhere')": {"nowhere": None},
    "os.symlink('nowhere', 'new'); os.path.exists('new')": {"nowhere": None},
    "os.symlink('nowhere', 'new'); os.path.islink('new')": {},
    "os.path.exists('no'); another_link('no')": {},
    "os.path.exists('words.txt/below')": {},
    "os.access('no', os.R_OK)": {"no": None},
    "os.access('notes', os.R_OK)": {"notes": "directory"},  # nobody changed it since
    "os.readlink('no')": {"no": None},
    "os.path.getsize('no')": {"no": None},
    "os.path.getsize('words.txt')": {},
    "open('no')": {"no": None},
    "open('words.txt')": {},
    "os.path.exists('words.txt'); open('words.txt')": {},
    "os.open('notes', os.O_RDONLY)": {"notes": "directory"},
    "os.path.isdir('notes'); os.open('notes', os.O_RDONLY)": {"notes": "directory"},
    "os.open('led', os.O_RDONLY)": {"notes": "directory"},
    "os.mkdir('notes')": {"notes": "directory"},
    "os.remove('no')": {"no": None},
    # Somebody else makes it: after the look, and between two of them.
    "os.path.exists('no'); another()": {"no": None},
    "os.path.exists('no'); another(); os.path.exists('no')": {},
    "os.path.exists('no'); another(); open('no')": {},
    "os.path.exists('no'); another(); os.listdir('.')": {"no": None},
    "another(); os.path.exists('no')": {"no": "file"},
}


@pytest.mark.parametrize("look", FOUND)
def test_what_a_look_found_is_in_the_record(look: str, root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("old")
    (root / "notes").mkdir()
    (root / "led").symlink_to("notes")
    (root / "led to nothing").symlink_to("nowhere")

    time.sleep(2 * _stage._TICK_NS / 1e9)  # whoever sees these links knows that they are older

    def another(name: str = "no") -> None:
        with _hooks.quiet():
            (root / name).write_text("")

    def another_link(name: str) -> None:
        with _hooks.quiet():
            (root / name).symlink_to("nowhere")

    def work() -> None:
        with contextlib.suppress(OSError):
            exec(look, {"os": os, "another": another, "another_link": another_link})

    assert stage(work)["got"] == FOUND[look]


LONG = "n" * 300
BEYOND = {
    f"os.path.exists('{LONG}')": {},
    f"open('{LONG}')": {},
    f"os.access('{LONG}', os.R_OK)": {},
    f"os.listdir('{LONG}')": {},
    f"open('{LONG}', 'w')": {},
    "os.path.exists('a\\0b')": {},
    "os.path.exists('/' + 'n' * 300)": {},
    "os.path.exists('n/' * 500_000)": {},
    f"os.path.exists('notes/{LONG}')": {"notes": "directory"},
    f"open('notes/{LONG}')": {"notes": "directory"},
    f"os.listdir('notes/{LONG}')": {"notes": "directory"},
    f"os.path.exists('notes/{LONG}/below')": {"notes": "directory"},
    "os.path.exists('notes/' * 1000)": {"notes": "directory"},
    "os.path.exists('loop/below')": {"loop": "nowhere"},
    "open('loop/below')": {"loop": "nowhere"},
    "os.listdir('loop/below')": {"loop": "nowhere"},
    f"os.path.exists('notes/{LONG}'); os.listdir('notes')": {},
    f"os.path.exists('notes/{LONG}'); os.path.exists('notes')": {"notes": "directory"},
    f"open('notes/made', 'w'); os.path.exists('notes/{LONG}')": {"notes": "directory"},
    f"os.path.exists('notes'); open('notes/made', 'w'); os.path.exists('notes/{LONG}')": {
        "notes": "directory"
    },
    f"os.path.exists('notes/no'); os.path.exists('notes/{LONG}')": {
        "notes": "directory",
        "notes/no": None,
    },
    "os.path.exists('no'); os.path.exists('\u00fc' * 200)": {"no": None},  # each two bytes
    "os.path.exists('led/' + 'n' * 300)": {},
    "os.path.exists('to come'); os.mkdir('to come'); os.path.exists('to come/' + 'n' * 300)": {},
}


@pytest.mark.parametrize("look", BEYOND, ids=lambda look: look.replace(LONG, "LONG"))
def test_a_path_at_which_nobody_can_look_leaves_the_way_there(
    look: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "loop").symlink_to("loop")
    (root / "led").symlink_to("notes")
    time.sleep(2 * _stage._TICK_NS / 1e9)  # whoever sees the links knows that they are older

    def work() -> None:
        with contextlib.suppress(OSError):
            exec(look, {"os": os})

    record = stage(work)
    assert record["got"] == BEYOND[look]
    assert record["links"] == [*BEYOND[look], *(["led"] if "led" in look else [])]
    assert len(repr(record)) < 2000  # the path is nowhere in it
    assert (record["missed"], record["earlier"]) == ([], [])


def test_a_path_at_which_nobody_can_look_leaves_the_way_there_for_later_stages(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    watch.before_stages(str(root), str(root / ".scratch"))
    os.path.exists(f"notes/{LONG}")
    for _ in range(2):
        record = stage(lambda: None)
        assert (record["links"], record["earlier"]) == (["notes"], ["notes"])
        assert record["got"] == {"notes": "directory"}


def test_a_look_at_a_directory_that_is_listed_too_says_nothing_more(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "led").symlink_to("notes")

    def work() -> None:
        for folder in ("notes", "led"):
            os.path.isdir(folder)
            os.listdir(folder)

    assert used(stage(work)) == {"dirs": ["led", "notes"], "links": ["led"]}


def test_a_look_that_found_nothing_is_so_for_a_later_stage(
    root: pathlib.Path, stage: Finish
) -> None:
    watch.before_stages(str(root), str(root / ".scratch"))
    os.path.exists("maybe")
    watch.pause()
    for _ in range(2):
        assert stage(lambda: None)["got"] == {"maybe": None}
    (root / "maybe").write_text("")
    assert stage(lambda: None)["got"] == {"maybe": None}
    assert stage(lambda: os.path.exists("maybe"))["got"] == {}


@pytest.mark.parametrize(
    ("work", "nowhere"),
    [
        ("asks()", True),
        ("asks(); makes()", True),
        ("makes(); asks()", False),
        ("asks(); makes(); asks()", False),
        ("asks(); makes(); asks('another')", True),
        ("makes(); asks(); os.remove('plugin.py')", False),
        ("asks(); makes(); asks(); os.remove('plugin.py')", False),
    ],
)
def test_where_a_module_was_not_found(work: str, nowhere: bool, root: pathlib.Path) -> None:
    program = f"""
        import json, os, subprocess, sys, time
        import incremental_watch as watch
        from importlib.util import find_spec
        def asks(name="plugin"):
            find_spec(name)
        def makes():
            time.sleep(0.02)
            subprocess.run(["touch", "plugin.py"], check=True)
        watch.install(own=[])
        watch.begin(os.getcwd(), "/tmp")
        {work}
        found = watch.finish_stage()
        print(json.dumps([found["got"], found["links"]]))
    """
    got, links = json.loads(in_a_new_process(program, root))
    assert "plugin.py" in links
    assert ("plugin.py" in got) == nowhere
    assert {"plugin", "plugin.abi3.so"} <= got.keys()
    assert set(got.values()) == {None}


def test_what_the_stages_own_code_looked_at_is_not_left_by_a_library(root: pathlib.Path) -> None:
    (root / "notes").mkdir()
    (root / "lib").mkdir()
    (root / "lib/keeps.py").write_text("""
found = {}
def use(name):
    found[name] = open(name).read()
""")
    (root / "words.txt").write_text("old")
    program = """
        import os, sys
        import incremental_watch as watch
        from incremental_watch import _hooks
        watch.install(own=[])
        sys.path.append("lib")
        _hooks._libraries += (os.path.abspath("lib") + "/",)
        import keeps
        for work in (lambda: (os.listdir("notes"), keeps.use("words.txt")), lambda: None):
            watch.begin(os.getcwd(), "/tmp")
            work()
            record = watch.finish_stage()
            print(record["dirs"], record["files"])
    """
    assert in_a_new_process(program, root) == "['notes'] ['words.txt']\n[] ['words.txt']\n"


def test_an_import_does_not_count_but_a_read_of_the_source_does(root: pathlib.Path) -> None:
    (root / "helpers.py").write_text("X = 1\n")
    program = """
        import os
        import incremental_watch as watch
        watch.install(own=[])
        def imports():
            import helpers
        for work in (imports, lambda: open("helpers.py").read()):
            watch.begin(os.getcwd(), "/tmp")
            work()
            print(watch.finish_stage()["files"])
    """
    assert in_a_new_process(program, root) == "[]\n['helpers.py']\n"


@pytest.mark.parametrize(
    ("look", "kinds"),
    [
        (lambda folder: os.stat("one.txt", dir_fd=folder), "files"),
        (lambda folder: os.lstat("one.txt", dir_fd=folder), "files itself"),
        (lambda folder: os.access("one.txt", os.R_OK, dir_fd=folder), "links"),
    ],
)
def test_a_look_from_an_open_directory_counts(
    look: Callable[[int], object], kinds: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "notes/one.txt").write_text("one")
    folder = os.open("notes", os.O_RDONLY)
    try:
        assert used(stage(lambda: look(folder))) == dict.fromkeys(kinds.split(), ["notes/one.txt"])
    finally:
        os.close(folder)


@pytest.mark.parametrize(
    ("line", "links"),
    [
        ("open('words.txt', 'x')", ["words.txt"]),
        ("open('maybe.txt', 'r+')", ["maybe.txt"]),
        ("open('no/maybe.txt', 'w')", ["no"]),
        ("os.remove('maybe.txt')", ["maybe.txt"]),
        ("os.rmdir('maybe')", ["maybe"]),
        ("os.rename('maybe.txt', 'other.txt')", ["maybe.txt"]),
        ("os.mkdir('notes')", ["notes"]),
        ("open('new.txt', 'x').close()", []),
        ("open('words.txt', 'w').close()", []),
        ("open('new.txt', 'w').close(); os.remove('new.txt')", []),
        ("os.mkdir('new'); os.rmdir('new')", []),
        ("os.mkdir('deep', dir_fd=at)", ["notes/deep"]),
        ("os.remove('no', dir_fd=at)", ["notes/no"]),
        ("os.rmdir('no', dir_fd=at)", ["notes/no"]),
        ("os.rename('no', 'words.txt', src_dir_fd=at)", ["notes/no"]),
        ("os.mkdir('new', dir_fd=at); os.path.isdir('notes/new')", []),
        ("os.symlink('deep', 'new', dir_fd=at); os.readlink('notes/new')", []),
        ("os.symlink('words.txt', 'notes')", ["notes"]),
        ("os.link('words.txt', 'notes/deep')", ["notes/deep"]),
        ("os.truncate('maybe.txt', 0)", ["maybe.txt"]),
        ("os.chdir('maybe')", ["maybe"]),
        ("os.chmod('maybe.txt', 0o600)", ["maybe.txt"]),
        ("os.chmod('no', 0o600, dir_fd=at)", ["notes/no"]),
        ("os.utime('maybe.txt')", ["maybe.txt"]),
        ("os.getxattr('maybe.txt', 'user.note')", ["maybe.txt"]),
        ("os.readlink('maybe.txt')", ["maybe.txt"]),
    ],
)
def test_what_a_change_fails_for_counts(
    line: str, links: list[str], root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")
    (root / "notes/deep").mkdir(parents=True)
    names = {"os": os, "at": os.open("notes", os.O_RDONLY)}

    def work() -> None:
        if links:
            with pytest.raises(OSError):
                exec(line, names)
        else:
            exec(line, names)

    try:
        record = stage(work)
    finally:
        os.close(names["at"])
    assert (record["files"], record["links"], record["missed"] + record["unheard"]) == (
        [],
        links,
        [],
    )


@pytest.mark.parametrize("folder", ["host", "src"])
def test_a_file_whose_rights_or_times_the_host_sets_is_none_that_the_stage_asked_for(
    folder: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("")
    (root / "times.txt").write_text("")
    source = "import os\nos.chmod('words.txt', 0o600), os.utime('times.txt')"
    code = compile(source, str(root / folder / "code.py"), "exec")
    links = stage(lambda: exec(code, {}))["links"]
    assert links == ([] if folder == "host" else ["times.txt", "words.txt"])


def test_what_is_in_a_file_goes_on_under_its_other_name(root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("old")
    (root / "draft.txt").write_text("old")
    time.sleep(0.02)
    linked = stage(lambda: os.link("words.txt", "same.txt"))
    assert (linked["files"], linked["left"]) == (["words.txt"], [])
    # What was there is gone, and one that somebody puts there again is new to it.
    moved = stage(lambda: os.rename("draft.txt", "final.txt"))
    assert (moved["files"], moved["left"]) == ([], ["draft.txt"])


def test_a_file_that_a_stage_makes_and_renames_is_its_own(stage: Finish) -> None:
    def work() -> None:
        open("draft.txt", "w").close()
        os.rename("draft.txt", "final.txt")

    assert used(stage(work)) == {}


def test_a_file_that_is_cut_off_counts_for_what_stays_of_it(
    root: pathlib.Path, stage: Finish
) -> None:
    for name in ("words.txt", "empty.txt"):
        (root / name).write_text("old")
    record = stage(lambda: (os.truncate("words.txt", 1), os.truncate("empty.txt", 0)))
    assert (record["files"], record["left"]) == ([], ["words.txt"])


def test_which_file_is_written_through_a_link_depends_on_it(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")
    (root / "led").symlink_to("words.txt")
    assert "led" in stage(lambda: open("led", "w").close())["links"]


@pytest.mark.parametrize(
    "way",
    [
        "/proc/self/cwd",
        "/proc/{number}/cwd",
        "/proc/self/fd/{at}/..",
        "/dev/fd/{at}/..",
        "/proc/self/root{root}",
    ],
)
def test_a_path_by_way_of_what_the_process_has_open_is_the_one_where_it_leads(
    way: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")
    (root / "notes").mkdir()
    at = os.open("notes", os.O_RDONLY)
    try:
        path = way.format(number=os.getpid(), at=at, root=root) + "/words.txt"
        assert used(stage(lambda: open(path).read())) == {"files": ["words.txt"]}
    finally:
        os.close(at)


def test_a_link_that_leads_nowhere_is_there(root: pathlib.Path, stage: Finish) -> None:
    (root / "led").symlink_to("nowhere")
    assert "led" in stage(lambda: os.lstat("led"))["links"]


def test_an_open_file_without_a_name_is_none_of_the_project(
    root: pathlib.Path, stage: Finish
) -> None:
    out, into = os.pipe()
    try:
        assert used(stage(lambda: os.stat(f"/dev/fd/{out}"))) == {}
    finally:
        os.close(out), os.close(into)


def test_only_what_is_in_a_cache_of_python_does_not_count(
    root: pathlib.Path, stage: Finish
) -> None:
    for name in ("__pycache__data", "__pycache__"):
        (root / name).mkdir()
        (root / name / "words.txt").write_text("old")

    def work() -> None:
        for name in ("__pycache__data", "__pycache__"):
            open(f"{name}/words.txt").read()

    assert used(stage(work)) == {"files": ["__pycache__data/words.txt"]}


def test_other_threads_are_heard_while_the_watch_does_something_of_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")

    def work() -> None:
        other = threading.Thread(target=lambda: open("words.txt").read())
        with _hooks.quiet():
            other.start()
            other.join()

    assert "words.txt" in stage(work)["files"]


@pytest.mark.parametrize("hear", ["look_for", "read", "ask", "list", "variable", "library"])
def test_a_stage_ends_while_a_thread_still_puts_down_what_it_did(
    hear: str, root: pathlib.Path, stage: Finish
) -> None:
    before, goes_on = sys.getswitchinterval(), threading.Event()
    goes_on.set()

    def puts(told: Any) -> None:
        for number in range(200_000):
            if not goes_on.is_set():
                break
            path = f"/no/{number % 40}/{number}"
            if hear == "look_for":
                told.look_for(path, "module")
            elif hear == "variable":
                told.variable(f"NAME_{number}", by_project=True)
            elif hear == "library":
                names: dict[str, Any] = {"__file__": f"/usr/lib/of_{number}.py"}
                exec("def look(told, path):\n    told.ask(path)", names)
                names["look"](told, path)
            else:
                getattr(told, hear)(path)

    threads = list[threading.Thread]()

    def work() -> None:
        threads.append(threading.Thread(target=puts, args=(_hooks.listener,)))
        threads[0].start()
        time.sleep(0.02)

    try:
        sys.setswitchinterval(1e-5)
        assert stage(work)["missed"] == []
    finally:
        goes_on.clear()
        sys.setswitchinterval(before)
        threads[0].join()


@pytest.mark.parametrize(
    ("puts", "kind", "name"),
    [
        (lambda told, root: told.read(f"{root}/words.txt"), "files", "words.txt"),
        (lambda told, root: told.ask(f"{root}/words.txt"), "links", "words.txt"),
        (lambda told, root: told.list(f"{root}/words"), "dirs", "words"),
        (lambda told, root: told.variable("LEVEL", by_project=True), "variables", "LEVEL"),
        (lambda told, root: told.look_for(str(root), "words_of"), "links", "words_of.py"),
        (lambda told, root: told.unwatched("tool", "why"), "unheard", "tool"),
    ],
)
def test_what_a_thread_puts_down_after_its_stage_counts_for_each_later_one(
    puts: Callable[[Any, pathlib.Path], None],
    kind: str,
    name: str,
    root: pathlib.Path,
    stage: Finish,
) -> None:
    """It began to look before the stage was over, and got to say so only then."""
    (root / "words.txt").write_text("old")
    (root / "words").mkdir()
    told = list[Any]()

    def has_it(work: Callable[[], object]) -> bool:
        return any(name in one for one in stage(work)[kind])

    assert not has_it(lambda: told.append(_hooks.listener))
    puts(told[0], root)
    assert [has_it(lambda: None), has_it(lambda: None)] == [True, True]


@pytest.mark.parametrize("has_read", [False, True])
@pytest.mark.parametrize("is_recorded", [False, True])
def test_what_a_thread_reads_between_two_stages_counts_for_each_later_one(
    has_read: bool, is_recorded: bool, root: pathlib.Path, stage: Finish
) -> None:
    """Nobody listens to the host then. What the stage itself read is not left by that."""
    for name in ("words.txt", "own.txt"):
        (root / name).write_text("old")
    goes = threading.Event()

    def reads() -> None:
        assert goes.wait(10)
        (root / "words.txt").read_text()

    def as_the_host() -> None:
        (root / "own.txt").read_text()
        goes.set()
        thread.join()

    thread = threading.Thread(target=reads)
    watch.begin(str(root), str(root / ".scratch"))
    thread.start()
    if has_read:
        (root / "words.txt").read_text()
    watch.pause()
    if not is_recorded:
        as_the_host()
    watch.finish_stage()
    if is_recorded:
        as_the_host()
    assert [stage(lambda: None)["files"] for _ in range(2)] == [["words.txt"]] * 2


def test_a_stage_that_begins_while_a_thread_asks_who_hears_it_does_not_break_it(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thread has seen that nobody listens to the host, and the next stage begins just then."""
    (root / "words.txt").write_text("old")
    said: list[object] = []

    def begins_first() -> int:
        monkeypatch.setattr(_hooks, "threading", threading)
        watch.begin(str(root), str(root / ".scratch"))
        return 0

    def reads() -> None:
        monkeypatch.setattr(_hooks, "threading", types.SimpleNamespace(get_ident=begins_first))
        try:
            said.append((root / "words.txt").read_text())
        except BaseException as error:  # what a thread raises, nobody gets
            said.append(error)

    stage(lambda: None)
    thread = threading.Thread(target=reads)
    thread.start()
    thread.join()
    watch.pause()
    watch.finish_stage()
    assert said == ["old"]
    assert stage(lambda: None)["files"] == ["words.txt"]


def test_what_a_thread_puts_down_late_brings_nothing_else_of_its_stage(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")
    told = list[Any]()

    def work() -> None:
        told.append(_hooks.listener)
        told[0].variable("LEVEL", by_project=True)
        told[0].read(f"{root}/other.txt")

    assert stage(work)["of_project"] == ["LEVEL"]
    told[0].read(f"{root}/words.txt")
    record = stage(lambda: None)
    assert (record["files"], record["of_project"]) == (["words.txt"], [])


@pytest.mark.parametrize(
    ("asks", "fails"),
    [
        (lambda: open("words.txt").read(), "read"),
        (lambda: os.path.getsize("words.txt"), "read"),
        (lambda: os.path.getsize("words.txt"), "found"),
        (lambda: os.environ.get("LEVEL"), "variable"),
        (lambda: importlib.util.find_spec("no_such_module"), "look_for"),
    ],
)
def test_where_the_watch_fails_the_stage_goes_on(
    asks: Callable[[], object],
    fails: str,
    root: pathlib.Path,
    stage: Finish,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (root / "words.txt").write_text("old")
    monkeypatch.syspath_prepend(root)
    right, real = asks(), getattr(_stage.Seen, fails)

    def fail(*given: object, **named: object) -> object:
        if _hooks.listener is None:  # the stage is over
            return real(*given, **named)
        raise RuntimeError("a fault of the watch")

    monkeypatch.setattr(_stage.Seen, fails, fail)
    found = list[object]()
    missed = stage(lambda: found.append(asks()))["missed"]
    assert found == [right]
    assert ["a fault of the watch" in said for said in missed] == [True]


def test_a_look_for_a_module_in_an_installed_place_does_not_ask_who_looks(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """To import one large library takes hundreds of such looks, and none is in a record."""
    real, asked = _hooks._is_import_of_host, list[int]()

    def ask(depth: int) -> bool:
        asked.append(depth)
        return real(depth + 1)

    monkeypatch.setattr(_hooks, "_is_import_of_host", ask)
    monkeypatch.setattr(sys, "path", [path for path in sys.path if path])
    assert used(stage(lambda: importlib.util.find_spec("no_such_module"))) == {}
    assert asked == []
    monkeypatch.syspath_prepend(root)
    assert used(stage(lambda: importlib.util.find_spec("no_such_module")))
    assert asked


def _in_the_project(root: pathlib.Path) -> list[str]:
    return [str(root)]


def _through_an_installed_place(root: pathlib.Path) -> list[str]:
    (root.parent / "installed").mkdir()
    return [f"{root.parent}/installed/../{root.name}", f"{root.parent}/installed"]


def _by_a_link_in_an_installed_place(root: pathlib.Path) -> list[str]:
    (root.parent / "installed").mkdir()
    (root.parent / "installed/linked").symlink_to(root)
    return [f"{root.parent}/installed/linked", f"{root.parent}/installed"]


def _by_an_editable_install(root: pathlib.Path) -> list[str]:
    """As `site` reads it: a file in the installed place names a directory of the project."""
    installed = root.parent / "installed"
    installed.mkdir()
    (root / "src").mkdir()
    (installed / "editable.pth").write_text(f"{root}/src\n")
    return [str(installed), (installed / "editable.pth").read_text().strip()]


def _in_an_environment_of_the_project(root: pathlib.Path) -> list[str]:
    (root / ".venv/lib").mkdir(parents=True)
    return [f"{root}/.venv/lib", str(root)]


@pytest.mark.parametrize(
    ("place", "is_below", "counts"),
    [
        (_in_the_project, False, True),
        (_in_the_project, True, True),  # as `/usr/src/app` lies below `/usr`
        (_through_an_installed_place, False, True),
        (_by_a_link_in_an_installed_place, False, False),
        (_by_an_editable_install, False, True),
        (_by_an_editable_install, True, True),
        (_in_an_environment_of_the_project, False, True),
    ],
)
def test_the_question_for_the_place_comes_first_and_changes_no_record(
    place: Callable[[pathlib.Path], list[str]],
    is_below: bool,
    counts: bool,
    root: pathlib.Path,
    stage: Finish,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Against a listener that lets each look through and judges it at the end."""
    if is_below:
        monkeypatch.setattr(_places, "_SYSTEM", (*_places._SYSTEM, str(root.parent)))
    monkeypatch.setattr(sys, "path", [*place(root), *filter(None, sys.path)])

    def look() -> None:
        for name in ("no_such_module", "json", "pytest"):
            importlib.util.find_spec(name)

    first = used(stage(look))
    monkeypatch.setattr(_stage.Seen, "looks_in", lambda self, folder: True)
    sys.path_importer_cache.clear()
    assert first == used(stage(look))
    assert bool(first) is counts


def test_what_stood_for_a_look_before_is_still_asked(root: pathlib.Path) -> None:
    program = """
        import os, sys
        real, asked = os.stat, []
        def stat(path, *args, **named):
            asked.append(path)
            return real(path, *args, **named)
        os.stat = stat
        sys.path.append(23)  # which Python passes over
        import incremental_watch as watch
        watch.install(own=[])
        watch.begin(os.getcwd(), "/tmp")
        asked.clear()
        os.path.getsize("words.txt")
        print(watch.finish_stage()["files"], "words.txt" in asked)
    """
    (root / "words.txt").write_text("old")
    assert in_a_new_process(program, root) == "['words.txt'] True\n"


OTHER_IMPORTS = {
    "a statement": ("import late", False),
    "a statement in a module that a statement imports": ("import imports_late", False),
    "runpy": ("import runpy; runpy.run_module('late')", True),
    "a module that runpy runs": ("import runpy; runpy.run_module('imports_late')", True),
    "a loader": (
        """
        import importlib.util
        spec = importlib.util.spec_from_file_location("late", "late.py")
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        """,
        True,
    ),
    "a call": ("__import__('late')", True),
    "a pickle": ("import pickle; pickle.loads(b'clate\\nX\\n.')", True),
    "a library": ("library.get('late')", True),
    "a library, a module that it imports": ("library.get('imports_late')", True),
    "a library that calls the project": ("library.call(statement)", False),
}


# A host that loads the modules of the project by a loader of its own.
LOADER = """
import importlib.machinery, importlib.util, sys
class Reader(importlib.machinery.SourceFileLoader):
    def get_data(self, path):
        return super().get_data(path)
class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, name):
        reader = Reader(name, self.path)
        return reader.source_to_code(reader.get_data(self.path), self.path)
    def exec_module(self, module):
        exec(self.get_code(module.__name__), vars(module))
class Finder:
    def find_spec(self, name, path=None, target=None):
        if name in ("late", "imports_late"):
            return spec_from_file_location(name, name + ".py")
def spec_from_file_location(name, file):
    return importlib.util.spec_from_loader(name, Loader(name, file))
sys.meta_path.insert(0, Finder())
"""


@pytest.mark.parametrize("is_compiled", [False, True])
@pytest.mark.parametrize("has_loader", [False, True])
@pytest.mark.parametrize("way", OTHER_IMPORTS)
def test_a_module_counts_where_no_statement_of_the_project_imports_it(
    way: str, has_loader: bool, is_compiled: bool, root: pathlib.Path
) -> None:
    code, counts = OTHER_IMPORTS[way]
    (root / "host").mkdir()
    (root / "host/loader.py").write_text(LOADER)
    if has_loader:
        code = code.replace("importlib.util.spec_from", "__import__('loader').spec_from")
    (root / "late.py").write_text("X = 1\n")
    (root / "imports_late.py").write_text("import late\n")
    if is_compiled:
        py_compile.compile(str(root / "late.py"))
        py_compile.compile(str(root / "imports_late.py"))
    program = f"""
        import os, sys, types
        import incremental_watch as watch
        watch.install(own=[os.getcwd() + "/host"])
        sys.path.append("host")
        if {has_loader}:
            import loader
        library = types.ModuleType("library")
        source = "import importlib\\ndef get(name): importlib.import_module(name)\\ndef call(it): it()"
        exec(compile(source, sys.prefix + "/library.py", "exec"), vars(library))
        def statement():
            import late
        def work():
            exec({textwrap.dedent(code)!r}, {{"library": library, "statement": statement}})
        watch.begin(os.getcwd(), "/tmp")
        work()
        print("late.py" in watch.finish_stage()["files"])
        watch.begin(os.getcwd(), "/tmp")
        print("late.py" in watch.finish_stage()["files"])
    """
    stays = counts and way not in {"runpy", "a loader"}  # which put nothing into `sys.modules`
    assert in_a_new_process(program, root) == f"{counts}\n{stays}\n"


@pytest.mark.parametrize("makes", ["notes.txt", "made.egg-info", "Made-1.0.dist-info", "json.py"])
def test_who_asks_which_packages_are_installed_asks_for_their_names_alone(
    makes: str, root: pathlib.Path
) -> None:
    """As a library does for its version, or for its plug-ins. A listing of the project counts."""
    program = f"""
        import importlib.metadata, os, sys
        import incremental_watch as watch
        from incremental_watch import _places
        watch.install(own=[])
        def version():
            try:
                importlib.metadata.version("a-package-that-is-not-there")
            except importlib.metadata.PackageNotFoundError:
                os.mkdir("made")  # and Python looks again
                list(importlib.metadata.distributions())
        for work in (version, lambda: os.listdir(".")):
            watch.begin(os.getcwd(), "/tmp")
            work()
            record = watch.finish_stage()
            print(record["dirs"], record["before_python"], record["files"], record["missed"])
        before = _places.modules_like_pythons(".")
        open({makes!r}, "w").close()
        print(_places.modules_like_pythons(".") != before)
    """
    asks = makes != "notes.txt"
    assert in_a_new_process(program, root) == f"[] ['.'] [] []\n['.'] [] [] []\n{asks}\n"


TRIES = """
try:
    import plugin
    found = True
except ImportError:
    found = False
"""
FINDS = "import importlib.util; found = importlib.util.find_spec('plugin') is not None"
GETS = TRIES.replace("import plugin", "import importlib; importlib.import_module('plugin')")


@pytest.mark.parametrize("asks", [TRIES, FINDS, GETS])
@pytest.mark.parametrize("is_known", [True, False])
@pytest.mark.parametrize("appears", ["plugin.py", "plugin.pyc", "plugin.so", "plugin/__init__.py"])
def test_a_module_that_is_not_there_counts(
    root: pathlib.Path, asks: str, is_known: bool, appears: str
) -> None:
    """Also where the import system knows the names in the directory from an earlier import."""
    (root / "helpers.py").write_text("X = 1\n")
    (root / "plugin.txt").write_text("not a module\n")
    program = f"""
        import json, os
        import incremental_watch as watch
        watch.install(own=[])
        if {is_known}:
            import helpers
        watch.begin(os.getcwd(), "/tmp")
        exec({asks!r})
        record = watch.finish_stage()
        assert not found
        print(json.dumps(record))
    """
    record = json.loads(in_a_new_process(program, root))
    assert record["dirs"] == [] and "plugin.txt" not in [*record["files"], *record["links"]]
    before = [os.path.lexists(root / path) for path in record["links"]]
    (root / "other.py").write_text("")
    assert [os.path.lexists(root / path) for path in record["links"]] == before
    (root / appears).parent.mkdir(exist_ok=True)
    (root / appears).write_text("")
    assert [os.path.lexists(root / path) for path in record["links"]] != before


def modules_of(root: pathlib.Path, imports: str, **later: str) -> list[str]:
    program = f"""
        import json, os, sys
        import incremental_watch as watch
        watch.install(own=[os.getcwd() + "/host"])
        sys.path += [{", ".join(map(repr, later.values()))}]
        watch.begin(os.getcwd(), "/tmp")
        exec({imports!r})
        print(json.dumps(watch.finish_stage()["links"]))
    """
    return json.loads(in_a_new_process(program, root))


def test_a_module_that_is_there_counts_in_each_place_before_its_own(root: pathlib.Path) -> None:
    for name in ("later/words.py", "later/pack/__init__.py", "later/pack/json.py", "last/words.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    links = modules_of(root, "import words, pack.json, json, colorsys", a="later", b="last")
    assert {"words", "words.py", "words.so", "later/words", "later/words.so"} <= {*links}
    assert "later/words.pyc" not in links and not [one for one in links if "last" in one]
    assert {"pack.py", "later/pack", "later/pack/__init__.py", "later/pack/json.so"} <= {*links}
    assert "later/pack.py" not in links
    assert not [one for one in links if one.startswith(("json", "colorsys"))]


def test_where_a_module_of_python_itself_was_looked_for_first(root: pathlib.Path) -> None:
    program = """
        import json, os, sys
        import incremental_watch as watch
        watch.install(own=[])
        sys.path.append("last")
        for work in ("import colorsys", "", "import words"):
            watch.begin(os.getcwd(), "/tmp")
            try:
                exec(work)
            except ImportError:
                pass
            print(json.dumps(watch.finish_stage()["before_python"]))
    """
    (root / "last").mkdir()
    assert in_a_new_process(program, root).splitlines() == ['["."]', "[]", "[]"]
    assert watch.modules_like_pythons(str(root)) == []
    for name in ("colorsys.py", "json/__init__.py", "random.so", "random.txt", "words.py"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("")
    assert watch.modules_like_pythons(str(root)) == ["colorsys.py", "json", "random.so"]
    assert watch.modules_like_pythons(str(root / "gone")) == []


def test_who_writes_many_files_into_its_own_directory_tells_of_it_once(
    stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As `os.makedirs(..., exist_ok=True)` does before each file."""
    told = list[str]()
    for name in ("ask", "read", "make", "found"):
        real = getattr(_stage.Seen, name)

        def hears(
            self: _stage.Seen,
            path: str,
            *given: int,
            real: Callable[..., None] = real,
            name: str = name,
        ) -> None:
            if path.endswith("/made"):
                told.append(name)
            real(self, path, *given)

        monkeypatch.setattr(_stage.Seen, name, hears)

    def work() -> None:
        for number in range(3):
            os.makedirs("made", exist_ok=True)
            assert os.path.isdir("made")
            open(f"made/{number}.txt", "w").close()

    record = stage(work)
    assert told.count("make") == 1
    assert told[told.index("make") + 1 :] == []
    assert (record["links"], record["dirs"], record["files"]) == ([], [], [])


def test_one_look_at_the_disk_tells_of_a_new_file_in_its_own_directory(
    stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage can make a hundred thousand of them. In a directory that was there it takes more."""
    looks, real = collections.Counter[str](), _hooks.there

    def looks_at(path: str, *, follow: bool = True) -> os.stat_result | None:
        looks[os.path.basename(path)] += 1
        return real(path, follow=follow)

    os.mkdir("there")

    def work() -> None:
        os.mkdir("made")
        with monkeypatch.context() as patch:
            for module in (_hooks, _stage):
                patch.setattr(module, "there", looks_at)
            for folder in ("there", "made"):
                pathlib.Path(folder, f"{folder}.txt").write_text("x")

    assert used(stage(work)) == {}
    assert looks["made.txt"] == 1
    assert looks["there.txt"] > 1


_NAMES = ("a", "b", "a/b", "b/a", "a/b/c", "b/x.txt", "a/x.txt", "a/y.txt", "a/b/x.txt")


def _does_anything(pick: random.Random) -> list[tuple[str, str]]:
    does = "write write add new other read stat list make make remove remove move".split()
    return [(pick.choice(does), pick.choice(_NAMES)) for _ in range(pick.randrange(4, 25))]


_HARD_TO_MEET = [
    [("make", "a/b"), ("write", "a/b/x.txt"), ("move", "a"), ("write", "a/b/c"), ("move", "a/b/c")],
    [("make", "a"), ("list", "a"), ("remove", "a"), ("make", "a"), ("write", "a/x.txt")],
]


def _do(steps: list[tuple[str, str]]) -> None:
    for what, name in steps:
        with contextlib.suppress(OSError):
            match what:
                case "write":
                    pathlib.Path(name).write_text("x")
                case "add":
                    open(name, "a").close()
                case "other":  # somebody else puts one there
                    with _hooks.quiet():
                        pathlib.Path(name).write_text("other")
                case "new":
                    open(name, "x").close()
                case "read":
                    pathlib.Path(name).read_text()
                case "stat":
                    os.stat(name)
                case "list":
                    os.listdir(name)
                case "make":
                    os.makedirs(name, exist_ok=True)
                case "remove":
                    shutil.rmtree(name) if os.path.isdir(name) else os.remove(name)
                case _:
                    os.rename(name, name + ".old")


def test_the_short_way_of_a_new_file_gives_the_same_record(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As that by which each other file goes, whatever the stage did there before."""
    is_short = collections.Counter[bool]()
    real = _stage.Seen.makes_inside

    def counts(self: _stage.Seen, path: str) -> bool:
        is_short[found := real(self, path)] += 1
        return found

    place = root / "here"

    def record(steps: list[tuple[str, str]]) -> dict[str, object]:
        monkeypatch.setattr(_stage, "_earlier", _stage.Seen())
        monkeypatch.setattr(_stage, "_ended", ())
        _stage._kept.left.clear()
        monkeypatch.chdir(root)
        shutil.rmtree(place, ignore_errors=True)
        (place / "b").mkdir(parents=True)
        (place / "b/x.txt").write_text("old")
        for path in (place, place / "b", place / "b/x.txt"):
            os.utime(path, (1, 1))
        monkeypatch.chdir(place)
        time.sleep(2 * _stage._TICK_NS / 1e9)  # so that these are older than the stage each time
        found = stage(lambda: _do(steps))
        return {**found, "began": None, "ended": None, "as_of": [*found["as_of"]]}

    for steps in (
        *_HARD_TO_MEET,
        *(_does_anything(random.Random(number)) for number in range(150)),
    ):
        monkeypatch.setattr(_stage.Seen, "makes_inside", counts)
        short = record(steps)
        monkeypatch.setattr(_stage.Seen, "makes_inside", lambda self, path: False)
        assert short == record(steps), steps
    assert min(is_short.values()) > 5 and len(is_short) == 2, is_short


def test_what_it_saw_before_it_made_a_directory_is_found_once_for_all() -> None:
    """Asked as each is made, it is this. That takes the longer the more the stage has read. No
    directory is made here after one in it, since no disk has that."""
    names = [
        "/".join(("", *parts)) for n in (1, 2, 3) for parts in itertools.product("ab", repeat=n)
    ]
    sizes = collections.Counter[int]()
    for number in range(300):
        pick, seen, before = random.Random(number), _stage.Seen(), set[str]()
        for _ in range(pick.randrange(2, 14)):
            path, found = (
                pick.choice(names),
                pick.choice((seen.reads, seen.links, seen.lists, None)),
            )
            if found is not None:
                found[path] = None
            elif not any((made + "/").startswith(path + "/") for made in seen.folders):
                all_seen = (*seen.reads, *seen.links, *seen.lists)
                before.update(one for one in all_seen if one.startswith(path + "/"))
                (before.add if path in seen.lists else before.discard)(path)
                seen.make(path)
        seen.find_seen_before()
        assert seen.before == before, number
        sizes[len(before)] += 1
    assert len(sizes) > 3


def test_a_directory_that_was_there_counts_however_often_it_is_made(stage: Finish) -> None:
    os.mkdir("there")
    record = stage(lambda: [os.makedirs("there", exist_ok=True) for _ in range(2)])
    assert record["links"] == ["there"]


def test_a_directory_with_no_code_stands_for_no_module_of_python_itself(
    root: pathlib.Path,
) -> None:
    """Python takes such a directory only where it finds no module of the name anywhere."""
    program = "import statistics, incremental_watch as watch; print(hasattr(statistics, 'mean'))"
    for made, is_pythons in [
        ("table.csv", True),
        ("__init__.pyc.txt", True),
        ("__init__.py", False),
    ]:
        (root / "statistics").mkdir(exist_ok=True)
        (root / "statistics" / made).write_text("")
        assert in_a_new_process(program, root) == f"{is_pythons}\n"
        assert (watch.modules_like_pythons(str(root)) == []) is is_pythons


def test_a_directory_of_modules_that_is_not_there_counts(root: pathlib.Path) -> None:
    assert "later" in modules_of(root, TRIES, a="later")
    assert "later" not in modules_of(root, "import json, colorsys", a="later")


def test_python_looks_for_modules_only_in_places_that_are_text(root: pathlib.Path) -> None:
    places = "import pathlib; sys.path += [pathlib.Path('later'), None, 3]\n"
    links = modules_of(root, places + TRIES)
    assert "plugin.py" in links and "later" not in links


def test_a_directory_without_a_module_can_become_one(root: pathlib.Path) -> None:
    (root / "plugin").mkdir()
    assert {"plugin/__init__.py", "plugin.py"} <= {*modules_of(root, TRIES)}


def test_the_modules_that_the_host_asks_for_do_not_count(root: pathlib.Path) -> None:
    (root / "host").mkdir()
    (root / "host/late.py").write_text(TRIES)
    imports = "sys.path.append('host'); __import__('late')"
    assert not [one for one in modules_of(root, imports) if "plugin" in one]


HOOKS = """
import builtins, importlib, sys
class Finder:
    def find_spec(self, name, path=None, target=None):
        return self.others(name, path, target)
    def others(self, name, path, target):
        for finder in sys.meta_path:
            if finder is not self and (spec := finder.find_spec(name, path, target)):
                return spec
real, real_module = builtins.__import__, importlib.import_module
def imports(name, *given):
    return real(name, *given)
def imports_module(name, package=None):
    return real_module(name, package)
def late():
    try:
        import plugin
    except ImportError:
        pass
builtins.__import__, importlib.import_module = imports, imports_module
sys.meta_path.insert(0, Finder())
"""


@pytest.mark.parametrize("asks", [TRIES, FINDS, GETS, "import colorsys", "import cProfile"])
def test_a_host_can_stand_in_the_way_of_each_import(root: pathlib.Path, asks: str) -> None:
    """Who asks is the one that imports, and not the host whose finder, `__import__` or
    `import_module` it goes through. What the host imports for itself does not count, here too."""
    (root / "host").mkdir()
    (root / "host/hooks.py").write_text(HOOKS)
    program = f"""
        import json, os, sys
        import incremental_watch as watch
        watch.install(own=[os.getcwd() + "/host"])
        sys.path.append("host")
        import hooks
        for work in (hooks.late, lambda: exec({asks!r}, {{}})):
            watch.begin(os.getcwd(), "/tmp")
            work()
            record = watch.finish_stage()
            print("plugin.py" in record["links"] or record["before_python"] == ["."])
    """
    assert in_a_new_process(program, root).split() == ["False", "True"]


def test_what_a_library_keeps_of_an_import_through_the_host(root: pathlib.Path) -> None:
    (root / "host").mkdir()
    (root / "host/hooks.py").write_text(HOOKS)
    text = """
found = {}
def use():
    try:
        import plugin
    except ImportError:
        found["plugin"] = False
"""
    program = f"""
        import json, os, sys, types
        import incremental_watch as watch
        watch.install(own=[os.getcwd() + "/host"])
        sys.path.append("host")
        import hooks
        library = sys.modules["keeper"] = types.ModuleType("keeper")
        exec(compile({text!r}, sys.prefix + "/lib/keeper.py", "exec"), vars(library))
        for work in (library.use, lambda: None):
            watch.begin(os.getcwd(), "/tmp")
            work()
            print("plugin.py" in watch.finish_stage()["links"])
    """
    assert in_a_new_process(program, root).split() == ["True", "True"]


def test_the_script_of_a_program_counts_for_its_own_stage_alone(root: pathlib.Path) -> None:
    """The hook that reads it is on the way to that look too, and it keeps nothing of the stage."""
    (root / "tool.sh").write_text("true")
    program = """
        import json, os, subprocess
        import incremental_watch as watch
        watch.install(own=[])
        for work in (lambda: subprocess.run(["sh", "tool.sh"], check=True), lambda: None):
            watch.begin(os.getcwd(), "/tmp")
            work()
            record = watch.finish_stage()
            print(json.dumps([record["files"], record["earlier"]]))
    """
    assert in_a_new_process(program, root).splitlines() == ['[["tool.sh"], []]', "[[], []]"]


def test_a_module_kept_as_missing_counts_for_each_later_stage(root: pathlib.Path) -> None:
    (root / "helpers.py").write_text(TRIES)
    program = """
        import json, os
        import incremental_watch as watch
        watch.install(own=[])
        def uses(): import helpers
        for work in (uses, uses, lambda: None):
            watch.begin(os.getcwd(), "/tmp")
            work()
            print(json.dumps("plugin.py" in watch.finish_stage()["links"]))
    """
    has = [json.loads(line) for line in in_a_new_process(program, root).splitlines()]
    assert has == [True, True, True]


def test_what_a_stage_removes_is_as_it_left_it(root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("old")

    def work() -> None:
        (root / "words.txt").read_text()
        (root / "words.txt").unlink()

    record = stage(work)
    assert record["left"] == ["words.txt"] and record["files"] == []


def test_the_line_beside_a_warning_does_not_count(root: pathlib.Path, stage: Finish) -> None:
    (root / "source.py").write_text("one\ntwo\n")

    def work() -> None:
        said = warnings.formatwarning("x", UserWarning, str(root / "source.py"), 2)
        assert "two" in said

    assert used(stage(work)) == {}


def test_a_parent_counts_as_the_system_goes_there(root: pathlib.Path, stage: Finish) -> None:
    (root / "real/deep").mkdir(parents=True)
    (root / "real/data.txt").write_text("x")
    (root / "link").symlink_to("real/deep")
    for path, is_found_as in (
        ("real/deep/.././data.txt", "real/data.txt"),
        ("link/../data.txt", "link/../data.txt"),
        ("absent/../words.txt", "absent/../words.txt"),
    ):
        record = stage(lambda path=path: os.path.exists(path))
        assert record["links"] == [is_found_as]


def test_a_shared_library_that_it_loads_counts(root: pathlib.Path, stage: Finish) -> None:
    subprocess.run(
        ["cc", "-shared", "-o", root / "fast.so", "-x", "c", "-"], input=b"int one = 1;", check=True
    )
    shutil.copy(root / "fast.so", root / "module.so")

    def imports() -> None:
        spec = importlib.util.spec_from_file_location("module", root / "module.so")
        assert spec is not None
        with pytest.raises(ImportError):  # it has no PyInit_module
            importlib.util.module_from_spec(spec)

    assert stage(lambda: ctypes.CDLL("./fast.so"))["files"] == ["fast.so"]
    assert stage(imports)["files"] == ["module.so"]
    assert stage(lambda: ctypes.CDLL("libc.so.6"))["files"] == []


def test_a_temporary_file_that_it_leaves_does_not_count(
    root: pathlib.Path, stage: Finish, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "temporary").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))

    def work() -> None:
        place = pathlib.Path(tempfile.mkdtemp())
        (place / "x").write_text("x")
        (place / "x").read_text()

    assert used(stage(work)) == {}


def replace(path: pathlib.Path, text: str = "x") -> None:
    """As a program writes a file that others read: under another name first."""
    (path.parent / "temporary").write_text(text)
    (path.parent / "temporary").replace(path)


def grow_older(place: pathlib.Path) -> None:
    os.utime(place, ns=(time.time_ns() - 10**9,) * 2)


def says_a_line_of_an_error() -> None:
    try:
        raise ValueError
    except ValueError:
        traceback.format_exc()


@pytest.mark.parametrize(
    "work",
    [
        lambda: sys._getframe().f_lineno,
        lambda: inspect.currentframe(),
        lambda: inspect.stack(),
        lambda: traceback.format_stack(),
        says_a_line_of_an_error,
        says_a_line_of_an_error,  # Python has kept the lines of the file by now
    ],
)
def test_a_line_number_that_it_asks_for_is_said(work: Callable[[], object], stage: Finish) -> None:
    record = stage(work)
    assert record["missed"] == record["missed_lines"] == [_stage._LINE]


@pytest.mark.parametrize(
    "work",
    [
        lambda: test_nobody_asked_for_the_line_number_of_a_message.__code__.co_firstlineno,
        lambda: ValueError().__traceback__.tb_lineno,  # pyright: ignore
        lambda: list(map("{0.name}:{0.lineno}".format, [])),
    ],
)
def test_code_that_names_the_line_number_is_said(work: Callable[[], object]) -> None:
    """Python tells nobody of these."""
    assert watch.missed_in(marshal.dumps(work.__code__)) == [_stage._LINE]


def test_other_code_does_not_name_it() -> None:
    assert watch.missed_in(marshal.dumps((lambda lineno: lineno + 1).__code__)) == []


def test_nobody_asked_for_the_line_number_of_a_message(stage: Finish) -> None:
    def work() -> None:
        logging.getLogger("of this test").warning("a message with its line")
        with warnings.catch_warnings(record=True):
            warnings.warn("this", stacklevel=1)
        warnings.formatwarning("this", UserWarning, __file__, 1)
        collections.namedtuple("Pair", "one two")
        enum.Enum("Kind", "ONE TWO")
        os.path.exists("words.txt")

    assert stage(work)["missed"] == []


def test_a_record_says_when_its_stage_began(stage: Finish) -> None:
    before = time.time_ns()
    record = stage(lambda: None)
    assert before <= record["began"] <= time.time_ns()
    assert record["as_of"] == {}
    assert record["wrote_in"] == []


def test_a_directory_that_it_lists_and_changes_is_as_it_saw_it(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "data").mkdir()
    (root / "data/given").write_text("x")
    (root / "data/gone").write_text("x")

    def work() -> None:
        os.listdir("data")
        os.path.exists("data/maybe")
        with contextlib.suppress(FileNotFoundError):
            open("data/perhaps")
        replace(root / "data/own")
        os.remove("data/gone")
        os.mkdir("data/folder")
        os.listdir("data")

    for turn in range(2):  # and the second time `own` was there before
        (root / "data/gone").write_text("x")
        grow_older(root / "data")
        with contextlib.suppress(FileExistsError):
            began = time.time_ns()
            record = stage(work)
            assert record["dirs"] == ["data"]
            assert record["wrote_in"] == ["data"]
            assert record["found_in"] == {"data": answer("given", *["own"] * turn)}
            assert set(record["as_of"]) == {"data/maybe", "data/perhaps"}
            assert all(began < moment <= time.time_ns() for moment in record["as_of"].values())
            changed = (root / "data").stat().st_mtime_ns
            assert changed + 10_000_000 <= record["as_of"]["data/maybe"]
        (root / "data/folder").rmdir()


@pytest.mark.parametrize("moment", ["before", "between", "after"])
def test_a_directory_that_another_one_changes_meanwhile_is_not(
    moment: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "data").mkdir()
    grow_older(root / "data")

    def other(now: str) -> None:
        if now == moment:
            subprocess.run([sys.executable, "-c", "open('data/other', 'w')"], check=True)

    def work() -> None:
        os.listdir("data")
        other("before")
        replace(root / "data/own")
        other("between")
        os.listdir("data")
        other("after")

    record = stage(work)
    assert record["dirs"] == ["data"]
    assert record["found_in"] == {"data": answer()}


LISTS: dict[str, Callable[[], object]] = {
    "listdir": lambda: os.listdir("data"),
    "listdir of bytes": lambda: os.listdir(b"data"),
    "listdir of the place": lambda: contextlib.chdir("data").__enter__() or os.listdir(),
    "scandir": lambda: [*os.scandir("data")],
    "the first of scandir": lambda: next(os.scandir("data")),
    "scandir in a block": lambda: any(entry.name for entry in os.scandir("data").__enter__()),
    "iterdir": lambda: [*pathlib.Path("data").iterdir()],
    "glob": lambda: glob.glob("data/*"),
    "walk": lambda: [*os.walk("data")],
}


@pytest.mark.parametrize("way", LISTS)
def test_what_a_list_gave_is_known_whatever_comes_and_goes_after_it(
    way: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "data").mkdir()
    (root / "data/given").write_text("x")
    grow_older(root / "data")

    def work() -> None:
        LISTS[way]()
        os.chdir(root)
        subprocess.run(["sh", "-c", "touch data/other; rm data/given"], check=True)

    record = stage(work)
    assert record["dirs"] == ["data"]
    assert record["found_in"] == {"data": answer("given")}


@pytest.mark.parametrize("way", ["listdir", "scandir", "walk", "glob of all"])
def test_a_list_of_a_directory_that_is_not_there_gave_nothing(
    way: str, root: pathlib.Path, stage: Finish
) -> None:
    """The engine's answer for it is another one than that for an empty directory."""
    ways: dict[str, Callable[[], object]] = {
        "listdir": lambda: _tried(os.listdir, "data"),
        "scandir": lambda: _tried(os.scandir, "data"),
        "walk": lambda: [*os.walk("data")],
        "glob of all": lambda: [*pathlib.Path("data").glob("*/")],
    }
    record = stage(ways[way])
    assert (record["dirs"], record["found_in"]) == (["data"], {"data": None})

    def work() -> None:
        ways[way]()
        subprocess.run(["mkdir", "data"], check=True)

    record = stage(work)
    assert (record["dirs"], record["found_in"]) == (["data"], {"data": None})


def test_a_directory_that_was_empty_and_is_gone_was_empty(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "data").mkdir()

    def work() -> None:
        os.listdir("data")
        subprocess.run(["rmdir", "data"], check=True)

    assert stage(work)["found_in"] == {"data": answer()}


@pytest.mark.parametrize("take", ["before", "none"])
def test_a_list_that_nobody_can_hear_the_names_of_is_as_of_a_moment(
    take: str, root: pathlib.Path, stage: Finish
) -> None:
    """A program lists in its own process, and somebody can have taken `os.listdir` before."""
    (root / "data").mkdir()
    grow_older(root / "data")

    def work() -> None:
        posix.listdir("data") if take == "before" else os.scandir("data").close()
        replace(root / "data/own")

    record = stage(work)
    assert (record["dirs"], record["found_in"]) == (["data"], {})
    assert record["as_of"].keys() == {"data"}


def test_a_directory_that_was_not_there_before_its_own_output_had_no_names(
    root: pathlib.Path, stage: Finish
) -> None:
    """The host makes the directory for the output. So it is there in each run after this one, with
    what others put into it, and that is what the stage would see then."""
    host: dict[str, Any] = {}
    source = "import os\ndef put(name): os.makedirs(name)\n"
    exec(compile(source, str(root / "host/code.py"), "exec"), host)

    def work(make: Callable[[str], object]) -> None:
        os.path.isdir("out/deep")
        make("out/deep")
        (root / "out/deep/own").write_text("x")

    record = stage(functools.partial(work, host["put"]))
    assert used(record) == {"others_in": {"out/deep": ["own"]}}
    assert record["found_in"] == {"out/deep": answer()}
    shutil.rmtree(root / "out")
    assert used(stage(functools.partial(work, os.makedirs))) == {}, "it asked in order to make it"


def test_the_last_list_counts_for_a_stage_that_waited(root: pathlib.Path, stage: Finish) -> None:
    (root / "data").mkdir()
    grow_older(root / "data")
    other = "import sys, time; sys.stdin.read(1); open('data/other', 'w')"

    def work() -> None:
        with subprocess.Popen([sys.executable, "-c", other], stdin=subprocess.PIPE) as started:
            while not os.listdir("data"):
                started.communicate(b"x")

    assert stage(work)["found_in"] == {"data": answer("other")}


def test_a_name_that_was_there_only_for_one_look_is_seen(root: pathlib.Path, stage: Finish) -> None:
    (root / "data").mkdir()
    grow_older(root / "data")

    def work() -> None:
        os.listdir("data")
        replace(root / "data/own")
        subprocess.run(["touch", "data/other"], check=True)
        os.listdir("data")
        subprocess.run(["rm", "data/other"], check=True)

    record = stage(work)
    assert record["dirs"] == ["data"]
    assert record["found_in"] == {"data": answer("other")}


def test_a_change_during_the_check_is_seen(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "data").mkdir()
    names, is_over = _stage._names, False

    def and_then_another(folder: str, *kind: Any) -> dict[str, str]:
        found = names(folder, *kind)
        if is_over:
            subprocess.run(["touch", "data/other"], check=True)
        return found

    def work() -> None:
        nonlocal is_over
        os.listdir("data")
        replace(root / "data/own")
        is_over = True

    monkeypatch.setattr(_stage, "_names", and_then_another)
    grow_older(root / "data")
    assert stage(work)["found_in"] == {"data": answer()}


def test_where_a_name_comes_during_the_check_nobody_knows_when_the_look_was_right(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "data").mkdir()
    names, comes = _stage._names, list[str]()

    def and_then_another(folder: str, *kind: Any) -> dict[str, str]:
        found = names(folder, *kind)
        for name in comes:
            (root / "data" / name).touch()
        return found

    def work() -> None:
        os.path.exists("data/maybe")
        replace(root / "data/own")
        comes.extend(others)

    monkeypatch.setattr(_stage, "_names", and_then_another)
    others = list[str]()
    grow_older(root / "data")
    assert stage(work)["as_of"].keys() == {"data/maybe"}
    others.append("maybe")
    grow_older(root / "data")
    assert stage(work)["as_of"] == {}


@pytest.mark.parametrize("command", ["mkdir data/given", "ln -s /etc data/given"])
def test_a_name_that_is_another_kind_now_is_a_change(
    command: str, root: pathlib.Path, stage: Finish
) -> None:
    """For whoever was told the kind. `os.listdir` gives the names alone."""
    now = {"mkdir": "directory", "ln": "link"}[command.split()[0]]
    (root / "data").mkdir()
    (root / "data/given").write_text("x")
    grow_older(root / "data")

    def work(lists: Callable[[str], Iterable[object]]) -> None:
        list(lists("data"))
        replace(root / "data/own")
        subprocess.run(["rm", "-r", "data/given"], check=True)
        subprocess.run(command.split(), check=True)

    record = stage(functools.partial(work, os.scandir))
    assert (record["dirs"], record["found_in"]) == (["data"], {"data": answer("given")})
    grow_older(root / "data")
    record = stage(functools.partial(work, os.listdir))
    assert (record["dirs"], record["found_in"]) == (["data"], {"data": answer("own", given=now)})


def test_the_names_of_a_large_directory_are_not_read(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "data").mkdir()
    grow_older(root / "data")
    monkeypatch.setattr(_stage, "_LARGE_DIRECTORY", 1)
    record = stage(lambda: [os.path.exists("data/no"), replace(root / "data/own")])
    assert record["links"] == ["data/no"]
    assert record["as_of"] == {}


def test_a_removal_is_a_change_of_its_directory(root: pathlib.Path, stage: Finish) -> None:
    (root / "data").mkdir()
    (root / "data/gone").write_text("x")
    assert stage((root / "data/gone").unlink)["wrote_in"] == ["data"]


def test_a_file_that_is_there_has_its_own_time(root: pathlib.Path, stage: Finish) -> None:
    (root / "data").mkdir()
    (root / "data/given").write_text("x")
    grow_older(root / "data")
    time.sleep(0.03)  # so that the file is older than the stage

    def work() -> None:
        (root / "data/given").read_text()
        replace(root / "data/own")

    record = stage(work)
    assert record["files"] == ["data/given"]
    assert record["as_of"] == {}


def test_the_hooks_can_be_sent_to_another_process(stage: Finish) -> None:
    for name in ("stat", "lstat", "access", "readlink"):
        assert pickle.loads(pickle.dumps(getattr(os, name))) is getattr(os, name)


def test_a_look_from_a_deleted_directory_finds_nothing(root: pathlib.Path, stage: Finish) -> None:
    def work() -> None:
        (root / "gone").mkdir()
        os.chdir(root / "gone")
        try:
            (root / "gone").rmdir()
            assert not os.access("x", os.F_OK)
            with pytest.raises(FileNotFoundError):
                open("x")
        finally:
            os.chdir(root)

    stage(work)


def test_a_directory_outside_counts(
    root: pathlib.Path, stage: Finish, tmp_path: pathlib.Path
) -> None:
    (tmp_path / "far").mkdir()

    def work() -> None:
        assert (tmp_path / "far").is_dir()
        assert tmp_path.is_dir()

    assert used(stage(work)) == {"links": [str(tmp_path / "far")]}


def test_a_replaced_function_is_said(stage: Finish, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", posix.stat)
        assert stage(lambda: None)["missed"] == [
            "something else stands for os.stat; what was asked there is unknown"
        ]
    with monkeypatch.context() as patched:
        patched.setattr(os, "environ", {"LEVEL": "new"})
        assert stage(lambda: None)["missed"] == [
            "something else stands for os.environ; what was asked there is unknown"
        ]
    assert stage(lambda: None)["missed"] == []


def test_only_the_projects_own_code_can_make_a_parameter_of_a_variable(stage: Finish) -> None:
    def work() -> None:
        shutil.get_terminal_size()
        tempfile._candidate_tempdir_list()  # pyright: ignore[reportAttributeAccessIssue]

    record = stage(work)
    assert "COLUMNS" in record["variables"]
    assert record["of_project"] == record["missed"] + record["unheard"] == []
    assert stage(lambda: os.getenv("PWD"))["missed"] == [
        "it asked for PWD, which is not compared: each session has its own"
    ]


def test_a_variable_with_a_short_name_counts_after_a_copy(
    stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("A", "1")

    def work() -> None:
        assert {**os.environ}["A"] == os.environ["A"]

    assert "A" in stage(work)["variables"]


def test_a_path_is_asked_for_its_text_once(root: pathlib.Path, stage: Finish) -> None:
    class Path:
        times = 0

        def __fspath__(self) -> str:
            self.times += 1
            return "words.txt"

    path = Path()
    (root / "words.txt").write_text("x")
    assert used(stage(lambda: os.stat(path))) == {"files": ["words.txt"]}
    assert path.times == 1


class Asked:
    """A path that says how often it was asked for its text."""

    def __init__(self, text: str) -> None:
        self.text, self.times = text, 0

    def __fspath__(self) -> str:
        self.times += 1
        return self.text


class AskedPath(pathlib.PosixPath):
    times = 0

    def __str__(self) -> str:
        self.times += 1
        return super().__str__()


class AskedVariables(dict[str, str]):
    times = 0

    def __getattribute__(self, name: str) -> object:
        if name in {"items", "keys", "values"}:
            self.times += 1
        return super().__getattribute__(name)


STARTS: dict[str, Callable[..., object]] = {
    "a command": lambda tool, script, _: subprocess.run([tool, script], check=True),
    "a program alone": lambda tool, *_: subprocess.run(tool, stdin=subprocess.DEVNULL, check=True),
    "with its program apart": lambda tool, script, _: subprocess.run(
        ["sh", script], executable=tool, check=True
    ),
    "in a directory": lambda tool, script, folder: subprocess.run(
        [tool, script], cwd=folder, check=True
    ),
    "without a copy of the descriptors": lambda tool, script, _: subprocess.run(
        [tool, script], close_fds=False, check=True
    ),
    "by its own call": lambda tool, script, _: os.waitpid(
        os.posix_spawn(tool, [tool, script], os.environ), 0
    ),
    "that was searched for": lambda tool, *_: shutil.which(tool),
}


@pytest.mark.parametrize("kind", [Asked, AskedPath])
@pytest.mark.parametrize("start", STARTS.values(), ids=STARTS)
def test_a_program_is_asked_for_its_text_as_often_as_without_the_watch(
    start: Callable[..., object],
    kind: type[Asked | AskedPath],
    root: pathlib.Path,
    stage: Finish,
) -> None:
    (root / "level.sh").write_text("true")

    def times() -> list[int]:
        asked = [kind("/bin/sh"), kind("level.sh"), kind(".")]
        start(*asked)
        return [one.times for one in asked]

    before = times()
    seen: list[list[int]] = []
    stage(lambda: seen.append(times()))
    assert seen == [before] and any(before)


def test_the_variables_for_a_program_are_asked_for_as_often_as_without_the_watch(
    stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEVEL", "1")
    before, given = AskedVariables(LEVEL="1"), AskedVariables(LEVEL="1")

    def work(variables: AskedVariables) -> None:
        subprocess.run(["/bin/sh", "-c", "echo $LEVEL"], env=variables, check=True)

    work(before)
    assert "LEVEL" in stage(lambda: work(given))["variables"]
    assert given.times == before.times > 0


def test_a_variable_for_a_program_can_be_a_path(
    stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEVEL", "1")

    def work() -> None:
        path = {"LEVEL": pathlib.Path("1")}
        subprocess.run(["/bin/sh", "-c", "echo $LEVEL"], env=path, check=True)

    assert "LEVEL" in stage(work)["variables"]


def test_a_command_whose_paths_the_project_makes_is_looked_through(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "level.sh").write_text("echo $LEVEL")
    record = stage(lambda: subprocess.run([Asked("/bin/sh"), Asked("level.sh")], check=True))
    # In `left` where the file is so new that the shell, which nobody hears, could have written it.
    assert "level.sh" in {*record["files"], *record["left"]} and "LEVEL" in record["variables"]
    assert not any(said.startswith("nobody looked") for said in record["missed"])


@pytest.mark.parametrize("way", ["with its program apart", "in a directory", "by its own call"])
def test_a_command_of_which_only_the_project_knows_a_path_is_said(
    way: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "level.sh").write_text("true")
    asked = Asked("/bin/sh"), Asked("level.sh"), Asked(".")
    assert any(
        "an object of the project" in said for said in stage(lambda: STARTS[way](*asked))["missed"]
    )
    plain = pathlib.Path("/bin/sh"), pathlib.Path("level.sh"), pathlib.Path(".")
    assert not any("an object" in said for said in stage(lambda: STARTS[way](*plain))["missed"])


def _in_folder(folder: str, opens: Callable[[int], object]) -> None:
    at = os.open(folder, os.O_RDONLY)
    try:
        opens(at)
    finally:
        os.close(at)


FROM_A_FOLDER: dict[str, tuple[Callable[[], object], dict[str, object]]] = {
    "an open": (
        lambda: _in_folder("sub", lambda at: os.close(os.open("data", os.O_RDONLY, dir_fd=at))),
        {"links": ["sub"], "files": ["sub/data"]},
    ),
    "an open and another one after it": (
        lambda: _in_folder(
            "sub",
            lambda at: (
                os.close(os.open("data", os.O_RDONLY, dir_fd=at)),
                open("other").read(),
            ),
        ),
        {"links": ["sub"], "files": ["other", "sub/data"]},
    ),
    "a listing": (
        lambda: _in_folder("sub", os.listdir),
        {"dirs": ["sub"]},
    ),
    "a listing with the kinds": (
        lambda: _in_folder("sub", lambda at: list(os.scandir(at))),
        {"dirs": ["sub"]},
    ),
    "an open of nothing": (
        lambda: _in_folder("sub", lambda at: _fails_to_open("none", at)),
        {"links": ["sub"], "files": ["sub/none"]},
    ),
    "an opener": (
        lambda: _in_folder(
            "sub",
            lambda at: open(
                "data", opener=lambda name, flags: os.open(name, flags, dir_fd=at)
            ).read(),
        ),
        {"links": ["sub"], "files": ["data", "sub/data"]},
    ),
    "a removal of a tree": (
        lambda: (os.makedirs("new/data"), shutil.rmtree("new")),
        {},
    ),
    "a file with a name for a while": (
        lambda: tempfile.NamedTemporaryFile(dir="sub").close(),
        {},
    ),
}


def test_a_file_with_a_name_for_a_while_changes_no_other_one_there(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "sub").mkdir()
    record = stage(lambda: tempfile.NamedTemporaryFile(dir="sub", prefix="own").close())
    [changed] = record["own_changed"]
    assert changed.startswith("sub/own")
    assert (record["own_seen"], record["wrote_in"]) == ([], ["sub"])


def _refuses_a_directory(path: str) -> None:
    with pytest.raises(IsADirectoryError):
        open(path, "w")


NO_CHANGES: dict[str, tuple[Callable[[], object], dict[str, dict[str, bool]]]] = {
    "a file without a name": (
        lambda: tempfile.TemporaryFile(dir="sub").close(),
        {"sub": {"write": True}},
    ),
    "one that the stage opens itself": (
        lambda: os.close(os.open("sub", os.O_RDWR | os.O_TMPFILE)),
        {"sub": {"write": True}},
    ),
    "one through a link": (
        lambda: os.close(os.open("link", os.O_RDWR | os.O_TMPFILE)),
        {"sub": {"write": True}},
    ),
    "an open that fails": (lambda: _refuses_a_directory("sub"), {}),
}


@pytest.mark.parametrize(("work", "may"), NO_CHANGES.values(), ids=NO_CHANGES)
def test_an_open_of_a_directory_to_write_changes_nothing(
    work: Callable[[], object], may: object, root: pathlib.Path, stage: Finish
) -> None:
    (root / "sub").mkdir()
    (root / "link").symlink_to("sub")
    record = stage(work)
    assert (record["files"], record["left"], record["dirs"], record["missed"]) == ([], [], [], [])
    assert "sub" in record["links"]
    assert (record["may"], record["may_write"]) == (may, {})
    assert (record["own_changed"], record["own_seen"], record["wrote_in"]) == ([], [], [])


def _fails_to_open(name: str, at: int) -> None:
    with pytest.raises(FileNotFoundError):
        os.open(name, os.O_RDONLY, dir_fd=at)


@pytest.mark.parametrize(("work", "record"), FROM_A_FOLDER.values(), ids=FROM_A_FOLDER)
def test_a_path_from_an_open_directory_counts_where_it_is(
    work: Callable[[], object], record: dict[str, object], root: pathlib.Path, stage: Finish
) -> None:
    (root / "sub").mkdir()
    (root / "sub/data").write_text("old")
    (root / "other").write_text("old")
    assert used(stage(work)) == record


def test_a_search_for_a_program_counts_by_where_it_leads(stage: Finish) -> None:
    assert used(stage(lambda: shutil.which("no-such-tool"))) == {"searched": ["no-such-tool"]}


def test_a_program_that_is_not_there_yet_counts(stage: Finish) -> None:
    def work() -> None:
        with pytest.raises(FileNotFoundError):
            subprocess.run(["no-such-tool"])

    record = stage(work)
    assert record["searched"] == ["no-such-tool"]
    assert "PATH" not in record["variables"]


def test_whoever_asks_for_the_path_itself_gets_all_of_it(stage: Finish) -> None:
    assert "PATH" in stage(lambda: os.environ["PATH"])["variables"]


def test_an_import_system_that_somebody_changed_is_said(root: pathlib.Path) -> None:
    program = """
        import importlib._bootstrap_external as system, os, sys
        import incremental_watch as watch
        watch.install(own=[])
        watch.begin(os.getcwd(), "/tmp")
        sys.path.insert(0, None)
        import colorsys
        record = watch.finish_stage()
        print(record["missed"] + record["unheard"])
        watch.begin(os.getcwd(), "/tmp")
        system._path_stat = lambda path, real=system._path_stat: real(path)
        record = watch.finish_stage()
        print(record["missed"] + record["unheard"])
    """
    first, second = in_a_new_process(program, root).splitlines()
    assert first == "[]" and "the import system's look at a directory" in second


def test_a_connection_is_said(stage: Finish) -> None:
    import socket

    def work() -> None:
        with socket.create_server(("127.0.0.1", 0)) as server:
            socket.create_connection(server.getsockname()).close()

    assert stage(work)["missed"] == ["it used the network; what came back is not compared"]


@pytest.mark.parametrize("folder", ["host", "src"])
def test_a_connection_of_the_host_is_not_the_stage_s(
    folder: str, stage: Finish, root: pathlib.Path
) -> None:
    """The host takes what a stage prints to another process, by a socket from before the stage."""
    import multiprocessing.connection

    said = dict[str, Any]()
    source = "import multiprocessing.connection as c\ndef send(to): c.Client(to).close()"
    exec(compile(source, str(root / folder / "send.py"), "exec"), said)
    with multiprocessing.connection.Listener(str(root / "socket"), backlog=2) as listener:
        time.sleep(0.1)
        missed = stage(lambda: said["send"](listener.address))["missed"]
    named = ["it used the network; what came back is not compared"]
    assert missed == ([] if folder == "host" else named)


@pytest.fixture
def queue(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """That of another process, which the host had before the stage."""
    monkeypatch.setitem(multiprocessing.current_process()._config, "tempdir", None)
    with multiprocessing.get_context("spawn").Manager() as manager:
        monkeypatch.setitem(multiprocessing.current_process()._config, "tempdir", str(tmp_path))
        yield manager.Queue()


def test_a_proxy_that_comes_or_goes_is_no_use_of_the_network(stage: Finish, queue: Any) -> None:
    """Python throws one of the host's away while a stage runs, wherever that is then."""
    sent = pickle.dumps(queue)
    time.sleep(0.05)
    assert stage(lambda: pickle.loads(sent) and None)["missed"] == []

    def asks() -> None:
        thread = threading.Thread(target=pickle.loads(sent).qsize)  # each has its own connection
        thread.start()
        thread.join()

    assert stage(asks)["missed"] == ["it used the network; what came back is not compared"]


@pytest.mark.parametrize("folder", ["host", "src"])
def test_a_queue_of_the_host_is_not_the_stage_s(
    folder: str, stage: Finish, root: pathlib.Path, queue: Any
) -> None:
    said = dict[str, Any]()
    source = "def put(queue): queue.put_nowait(1)"
    exec(compile(source, str(root / folder / "puts.py"), "exec"), said)
    queue._tls.connection = None
    del queue._tls.connection
    time.sleep(0.05)
    missed = stage(lambda: said["put"](queue))["missed"]
    named = ["it used the network; what came back is not compared"]
    assert missed == ([] if folder == "host" else named)


@pytest.mark.parametrize("wrong", ["os.stat(None)", "os.environ.get(3)", "os.scandir(1.5)"])
def test_what_python_refuses_is_no_failure_of_the_watch(wrong: str, stage: Finish) -> None:
    def work() -> None:
        with pytest.raises(TypeError):
            eval(wrong)

    assert used(stage(work)) == {}


def test_a_stage_whose_directory_is_gone_is_heard(root: pathlib.Path, stage: Finish) -> None:
    (root / "words.txt").write_text("some")
    (root / "gone").mkdir()

    def work() -> None:
        os.chdir("gone")
        os.rmdir(root / "gone")
        assert not os.path.exists("words.txt")
        open(root / "words.txt").close()

    try:
        record = stage(work)
    finally:
        os.chdir(root)
    assert (record["files"], record["missed"] + record["unheard"]) == (["words.txt"], [])


def test_the_code_of_a_path_runs_as_often_as_without_the_watch(stage: Finish) -> None:
    asked = list[int]()

    class Counts(pathlib.PosixPath):
        def __fspath__(self) -> str:
            asked.append(1)
            return super().__fspath__()

    subprocess.run([Counts("/bin/true")], check=True)
    before = len(asked)
    stage(lambda: subprocess.run([Counts("/bin/true")], check=True))
    assert len(asked) == 2 * before


@pytest.mark.parametrize(("kind", "said"), [("pipe", None), ("file", "file"), ("dir", "directory")])
def test_what_a_look_found_is_said_where_it_is_a_file_or_directory(
    kind: str, said: str | None, root: pathlib.Path, stage: Finish
) -> None:
    makes = {"pipe": os.mkfifo, "dir": os.mkdir, "file": pathlib.Path.touch}
    makes[kind](root / "it")
    record = stage(lambda: os.path.exists("it"))
    assert (record["links"], record["got"].get("it")) == (["it"], said)


def test_a_right_that_it_does_not_have_is_not_that_nothing_is_there(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "it").touch(mode=0o600)
    record = stage(lambda: os.access("it", os.X_OK))
    assert (record["links"], record["got"]) == (["it"], {})


LISTS_ITS_OWN: dict[str, Callable[[], object]] = {
    "all are its own": lambda: os.listdir("made"),
    "a walk": lambda: list(os.walk("made")),
    "it stops at the first": lambda: next(os.scandir("made")),
    "one of another": lambda: (_others("made/theirs"), os.listdir("made")),
    "one of another comes after the list": lambda: (os.listdir("made"), _others("made/theirs")),
    "nobody hears what it gave": lambda: _names_by_c_code("made"),
}


def _others(path: str) -> None:
    """As another process does it, that nobody listens to here."""
    with _hooks.quiet():
        pathlib.Path(path).touch()


def _names_by_c_code(folder: str) -> None:
    seen = _stage._running
    assert seen is not None
    _stage._hear_path(seen, "d", os.path.abspath(folder))


@pytest.mark.parametrize("lists", LISTS_ITS_OWN.values(), ids=LISTS_ITS_OWN)
def test_a_directory_that_it_made_and_listed_is_said_whatever_was_there(
    lists: Callable[[], object], root: pathlib.Path, stage: Finish
) -> None:
    """Another stage that runs at the same time and makes something there changes what the list
    gives, also where that came after it."""

    def work() -> None:
        os.mkdir("made")
        pathlib.Path("made/own").touch()
        lists()

    record = stage(work)
    assert (record["own_listed"], record["own_changed"]) == (["made"], ["made/", "made/own"])


def test_when_what_it_read_outside_of_the_project_had_changed_is_said(
    root: pathlib.Path, tmp_path: pathlib.Path, stage: Finish
) -> None:
    there, inside = tmp_path / "there", root / "inside"
    there.write_text("one"), inside.write_text("one")
    then = there.stat().st_ctime_ns
    time.sleep(0.03)  # some ticks of the file system's clock

    def work() -> None:
        inside.read_text(), there.stat().st_size
        with _hooks.quiet():
            there.write_text("two")
        there.read_text()

    record = stage(work)
    assert record["dated"] == {str(there): then}
    assert stage(lambda: there.unlink())["dated"] == {}


@pytest.mark.parametrize("is_open", [True, False])
def test_that_a_directory_is_there_which_it_made_is_no_find(
    is_open: bool, root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        os.mkdir("out")
        os.stat("out", dir_fd=above if is_open else None)

    above = os.open(".", os.O_RDONLY)
    record = stage(work)
    os.close(above)
    assert (record["own_changed"], record["own_seen"], record["links"]) == (["out/"], [], [])


HAD: dict[str, tuple[str, list[str] | None]] = {
    "none": ("", []),
    "that directory": ("os.listdir('data/given')", ["data/given"]),
    "one below it": ("next(os.scandir('data/given/more'))", ["data/given/more"]),
    "by a link": ("os.listdir('led')", ["data/given"]),
    "the root": ("os.listdir('.')", ["."]),
    "one that it did not declare": ("os.listdir('notes')", ["notes"]),
    "by the host": ("host.lists('data/given')", ["data/given"]),
    "for a package": (
        "list(importlib.metadata.distributions(path=['data/given']))",
        ["data/given"],
    ),
    "and something that nobody heard": ("os.listdir('.'); open('log', 'a').write('x')", None),
}


@pytest.mark.parametrize("case", HAD)
def test_which_names_it_had_is_said_where_it_adds_one_to_what_it_declared(
    case: str, root: pathlib.Path, stage: Finish
) -> None:
    """A name that somebody put there and took away left no trace: the stage changed the directory."""
    (root / "data/given/more").mkdir(parents=True)
    (root / "data/given/more/one.txt").touch()
    (root / "led").symlink_to("data/given")
    (root / "notes").mkdir()
    (root / "log").touch()
    code = compile(
        "import os\ndef lists(path): return os.listdir(path)", str(root / "host/a.py"), "exec"
    )
    host = types.ModuleType("host")
    exec(code, vars(host))
    line, lists = HAD[case]

    def work() -> None:
        pathlib.Path("data/given/before.txt").touch()
        exec(line, {"os": os, "host": host, "importlib": importlib})
        pathlib.Path("data/given/after.txt").touch()

    files, dirs = ["data/given/more/one.txt"], ["data/given", "data/given/more"]
    record = stage(work, files=files, dirs=dirs)
    assert record["own_lists"] == lists


# What happens in `data`, where `old` was before the stage began, and whether it is said.
BEFORE_ITS_OWN = {
    "the host's list": ("host.lists('data'); add('data/own')", False),
    "its own list": ("os.listdir('data'); add('data/own')", False),
    "a list read to its end": ("[*os.scandir('data')]; add('data/own')", False),
    "and it takes that away": (
        "os.listdir('data'); add('data/own'); os.remove('data/own')",
        False,
    ),
    "another one takes the old one away": (
        "host.lists('data'); add('data/own'); others(os.remove, 'data/old')",
        True,
    ),
    "another one puts a directory in its place": (
        "os.listdir('data'); add('data/own')\n"
        "others(os.remove, 'data/old'); others(os.mkdir, 'data/old')",
        True,
    ),
    "another one was there at the list": (
        "others(add, 'data/x'); os.listdir('data'); others(os.remove, 'data/x'); add('data/own')",
        True,
    ),
    "and the time of the directory was put back, as an archive does": (
        "others(add, 'data/x'); os.listdir('data'); others(os.remove, 'data/x')\n"
        "others(lambda path: os.utime(path, (1, 1)), 'data'); add('data/own')",
        True,
    ),
    "a list after it": (
        "os.listdir('data'); add('data/own'); others(add, 'data/x')\n"
        "os.listdir('data'); others(os.remove, 'data/x')",
        True,
    ),
    "the host's list after it": (
        "host.lists('data'); add('data/own'); others(add, 'data/x')\n"
        "host.lists('data'); others(os.remove, 'data/x')",
        True,
    ),
    "a list that is read after it": (
        "names = os.scandir('data'); add('data/own'); others(add, 'data/x')\n"
        "[*names]; others(os.remove, 'data/x')",
        True,
    ),
}


@pytest.mark.parametrize("case", BEFORE_ITS_OWN)
def test_names_that_it_had_before_its_own_change_are_said_where_others_changed_some(
    case: str, root: pathlib.Path, stage: Finish
) -> None:
    def add(path: str) -> None:
        pathlib.Path(path).touch()

    def others(does: Callable[[str], object], path: str) -> None:
        with _hooks.quiet():
            does(path)

    (root / "data").mkdir()
    (root / "data/old").touch()
    time.sleep(0.05)  # older than the stage by more than a tick of the clock
    code = "import os\ndef lists(path): return os.listdir(path)"
    host = types.ModuleType("host")
    exec(compile(code, str(root / "host/a.py"), "exec"), vars(host))
    lines, is_said = BEFORE_ITS_OWN[case]
    names = {"os": os, "host": host, "add": add, "others": others}
    record = stage(lambda: exec(lines, names), files=["data/old"], dirs=["data"])
    assert record["own_lists"] == (["data"] if is_said else [])


def test_the_end_of_a_stage_is_after_its_own_change_and_before_the_names_are_compared(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Who changes the directory later is somebody else, and its time says so."""
    looks, sleep, names = list[int](), time.sleep, _stage._names
    changed = list[int]()

    def sleeps(seconds: float) -> None:
        with _hooks.quiet():
            changed.append(os.stat("data").st_ctime_ns)
            pathlib.Path("data/old").unlink(missing_ok=True)
        sleep(seconds)

    def looks_at(*given: Any) -> dict[str, str]:
        looks.append(time.time_ns())
        return names(*given)

    (root / "data").mkdir()
    (root / "data/old").touch()
    monkeypatch.setattr(_stage, "_TICK_NS", 200_000_000)
    sleep(0.5)
    monkeypatch.setattr(time, "sleep", sleeps)
    monkeypatch.setattr(_stage, "_names", looks_at)
    record = stage(lambda: (os.listdir("data"), pathlib.Path("data/own").touch()), dirs=["data"])
    assert changed[0] + 200_000_000 <= record["ended"] <= looks[-1]
    assert record["own_lists"] == ["data"], "another one took a name away before it was over"


@pytest.mark.parametrize(
    "line", ["pathlib.Path('own').touch()", "pathlib.Path('data/old').touch()"]
)
def test_a_stage_that_changed_no_name_in_what_it_declared_waits_for_nothing(
    line: str, root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "data").mkdir()
    (root / "data/old").touch()
    time.sleep(0.05)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("it waits"))
    stage(lambda: eval(line, {"pathlib": pathlib}), dirs=["data"], files=["data/old"])


def test_the_names_of_a_large_directory_that_it_had_are_compared_too(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_stage, "_LARGE_DIRECTORY", 0)
    (root / "data").mkdir()
    time.sleep(0.05)
    record = stage(lambda: (os.listdir("data"), pathlib.Path("data/own").touch()), dirs=["data"])
    assert record["own_lists"] == []


def test_which_names_it_had_is_not_said_where_it_adds_none(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "data").mkdir()

    def work() -> None:
        os.listdir("data")
        pathlib.Path("made.txt").touch()

    assert stage(work, dirs=["data"])["own_lists"] is None


def test_a_root_that_is_a_link_leads_to_no_library(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "words.txt").write_text("some")
    (root.parent / "led").symlink_to(root.name)
    monkeypatch.syspath_prepend(root)
    watch.begin(str(root.parent / "led"), str(root / ".scratch"))
    open(root / "words.txt").close()
    watch.pause()
    assert watch.finish_stage()["files"] == [str(root / "words.txt")]


def test_a_write_through_a_link_asks_for_nothing_on_the_way(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "link").symlink_to("made.txt")
    record = stage(lambda: pathlib.Path("link").write_text("some"))
    assert (record["links"], record["got"]) == (["link"], {})


@pytest.mark.parametrize(
    "look", ["os.statvfs({!r})", "os.pathconf({!r}, 'PC_NAME_MAX')", "shutil.disk_usage({!r})"]
)
def test_a_look_at_a_file_system_asks_whether_the_path_is_there(
    look: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "there").write_text("")
    time.sleep(0.05)  # so it was there before the stage, whatever such a look says of it

    def work() -> None:
        eval(look.format("there"))
        with pytest.raises(FileNotFoundError):
            eval(look.format("absent"))

    record = stage(work)
    assert record["links"] == ["absent", "there"]
    assert record["got"] == {"absent": None, "there": "file"}


@pytest.mark.parametrize(
    ("change", "kind", "path"),
    [
        ("os.remove('dir')", "links", "dir"),
        ("os.rmdir('file')", "links", "file"),
        ("os.rmdir('dir')", "dirs itself", "dir"),
    ],
)
def test_a_removal_that_fails_asks_for_what_is_there(
    change: str, kind: str, path: str, root: pathlib.Path, stage: Finish
) -> None:
    (root / "dir").mkdir()
    (root / "file").write_text("")
    (root / "dir/one").write_text("")

    def work() -> None:
        with pytest.raises(OSError):
            eval(change)

    assert used(stage(work)) == dict.fromkeys(kind.split(), [path])


def test_a_directory_that_a_stage_made_and_could_not_remove_is_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        os.mkdir("dir")
        pathlib.Path("dir/one").write_text("")
        with pytest.raises(OSError):
            os.rmdir("dir")

    assert used(stage(work)) == {}


@pytest.mark.parametrize(("is_out", "own"), [(False, []), (True, ["one"])])
def test_a_file_that_it_saw_in_a_list_and_wrote_then_is_no_new_name(
    is_out: bool, own: list[str], root: pathlib.Path, stage: Finish
) -> None:
    """The host makes and removes the outputs by itself."""
    (root / "dir").mkdir()
    (root / "dir/one").write_text("")

    def work() -> None:
        for name in os.listdir("dir"):
            pathlib.Path("dir", name).write_text("new")
        pathlib.Path("dir/two").write_text("")

    record = stage(work, outs=("dir/one",) if is_out else ())
    assert record["made_in"] == {"dir": [*own, "two"]}


def test_a_file_that_it_wrote_and_saw_in_a_list_then_is_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "dir").mkdir()
    (root / "dir/one").write_text("")
    record = stage(lambda: (pathlib.Path("dir/one").write_text("new"), os.listdir("dir")))
    assert record["made_in"] == {"dir": ["one"]}


@pytest.mark.parametrize("way", ["fork", "spawn", "forkserver"])
def test_without_the_library_a_process_of_multiprocessing_is_said(way: str, stage: Finish) -> None:
    def work() -> None:
        with multiprocessing.get_context(way).Pool(1) as pool:
            assert pool.map(os.path.basename, ["a/b"]) == ["b"]

    name = "a process that it forked" if way == "fork" else sys.executable
    said = _library.UNWATCHED.format(name, _library.NO_LIBRARY)
    assert said in stage(work)["unheard"]
    # The server goes on, and the module that started it holds it.
    after = [_stage._GOES_ON.format(sys.executable), said] if way == "forkserver" else []
    try:
        assert stage(lambda: None)["unheard"] == after
    finally:
        if way == "forkserver":
            multiprocessing.forkserver._forkserver._stop()


@pytest.mark.parametrize(
    "name",
    [b"a" + "\N{EURO SIGN}".encode() * 5, b"\xff", b") Z 1 (", b"a\nb) (", b"\x85) \x1c"],
    ids=["ends in a letter", "no text", "brackets", "the end of a line", "other ends of a line"],
)
def test_the_name_of_another_process_fails_no_stage(
    name: bytes, root: pathlib.Path, stage: Finish
) -> None:
    """A stage that leaves a program running makes the next one look at each process of the machine.
    Any of them, also another user's, can have a name, a word of its command and a file that is no
    text: the kernel ends a name after 15 bytes, also in a letter."""
    held = os.fsencode(root) + b"/\xff.so"
    pathlib.Path(os.fsdecode(held)).write_bytes(b"x")
    says = (
        "import mmap, os, sys, time\n"
        "file = open(os.fsencode(sys.argv[1]), 'rb')\n"
        "kept = mmap.mmap(file.fileno(), 0, prot=mmap.PROT_READ)\n"
        "with open('/proc/self/comm', 'wb') as comm: comm.write(os.fsencode(sys.argv[2]))\n"
        "print('there', flush=True)\n"
        "time.sleep(600)\n"
    )
    started = list[subprocess.Popen[bytes]]()
    with subprocess.Popen(
        [sys.executable, "-c", says, held, name], stdout=subprocess.PIPE
    ) as other:
        try:
            assert other.stdout is not None
            assert other.stdout.readline() == b"there\n"
            assert pathlib.Path(f"/proc/{other.pid}/comm").read_bytes()[:-1] == name[:15]
            assert held in pathlib.Path(f"/proc/{other.pid}/maps").read_bytes()
            began = _stage._state(other.pid)
            # It can still be on its way to sleep
            assert began[0] in ("R", "S", "D") and began[1] == str(os.getpid())
            stage(lambda: started.append(subprocess.Popen(["cat"], stdin=subprocess.PIPE)))
            assert _stage._GOES_ON.format("cat") in stage(lambda: None)["unheard"]
            assert _stage._can_be_of_a_stage(str(other.pid))
            assert not _stage._is_heard(str(other.pid))
        finally:
            other.kill()
            for one in started:
                one.communicate()
    assert _stage._state(other.pid) == ()


def test_a_program_that_goes_on_after_its_stage_is_said_for_the_next(stage: Finish) -> None:
    started = list[subprocess.Popen[bytes]]()

    def starts() -> None:
        started.append(subprocess.Popen(["cat"], stdin=subprocess.PIPE))

    stage(starts)
    said = _stage._GOES_ON.format("cat")
    assert said in stage(lambda: None)["unheard"]
    started[0].communicate()
    assert said not in stage(lambda: None)["unheard"]


def test_a_program_that_is_over_and_for_which_nobody_waited_does_not_go_on(stage: Finish) -> None:
    started = list[subprocess.Popen[bytes]]()

    def starts() -> None:
        started.append(subprocess.Popen(["true"]))
        os.waitid(os.P_PID, started[0].pid, os.WEXITED | os.WNOWAIT)

    stage(starts)
    assert not any("still runs" in said for said in stage(lambda: None)["unheard"])
    started.append(subprocess.Popen(["cat"], stdin=subprocess.PIPE))
    try:
        assert _stage._has_children()
    finally:
        started[1].communicate()


@pytest.mark.usefixtures("stage")
def test_what_stands_before_pythons_own_is_pickled_by_its_name() -> None:
    names = [*_hooks._looks, "DirEntry"]
    text = pickle.dumps([getattr(os, name) for name in names])
    program = f"import os, pickle; print(pickle.loads({text!r}) == [getattr(os, name) for name in {names}])"
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert done.stdout == "True\n", done.stderr


def test_what_took_the_place_of_what_a_look_found_is_not_said(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "it").mkdir()

    def work() -> None:
        os.path.exists("it")
        with _hooks.quiet():  # as another program does it
            (root / "it").rename(root / "that")
            (root / "it").write_text("")

    assert "it" not in stage(work)["got"]


LOOKS_TWICE = """
import os, pathlib

def is_there():
    return os.path.exists("it")

def twice(look):
    look()
    change()
    look()
"""


@pytest.mark.parametrize("was_there", [True, False])
@pytest.mark.parametrize(
    "look",
    [
        "os.path.exists('it')",
        "pathlib.Path('it').is_file()",
        "is_there()",
    ],
)
def test_of_a_look_that_waits_the_last_answer_counts(
    look: str, was_there: bool, root: pathlib.Path, stage: Finish
) -> None:
    """What it found before made it look again, and nothing else."""
    change = _changed_by_others(root / "it", was_there)
    waits = f"""
left = 3
while {"" if was_there else "not "}{look}:
    left -= 1
    if left == 1:
        change()
"""
    record = stage(_code_of_a_stage(root, LOOKS_TWICE + waits, change))
    assert record["got"] == {"it": None if was_there else "file"}


@pytest.mark.parametrize("was_there", [True, False])
@pytest.mark.parametrize(
    "looks",
    [
        "os.path.exists('it')\nchange()\nos.path.exists('it')",
        "os.path.exists('it'), change(), os.path.exists('it')",
        "is_there()\nchange()\nis_there()",
        "twice(is_there)",
        "os.path.exists('it')\nfor _ in 1, 2:\n    os.path.exists('it')\n    change()",
        "for _ in 1, 2:\n    is_there() and open('it').close()\n    change()",
        "for left in 2, 1:\n    try: os.stat('it')\n    except OSError: pass\n    change()",
    ],
)
def test_where_two_looks_found_two_things_neither_is_said(
    looks: str, was_there: bool, root: pathlib.Path, stage: Finish
) -> None:
    """The stage can have gone by the first one."""
    change = _changed_by_others(root / "it", was_there)
    record = stage(_code_of_a_stage(root, LOOKS_TWICE + looks, change))
    assert record["got"] == {}


def test_what_the_stage_changed_between_two_looks_is_not_what_it_waited_for(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "d").mkdir()
    (root / "d/it").write_text("")
    looks = "for to in 'e', 'f':\n    os.path.exists('d/it')\n    os.path.exists('d') and os.rename('d', to)"
    assert "d/it" not in stage(_code_of_a_stage(root, LOOKS_TWICE + looks, print))["got"]


def test_each_stage_waits_at_a_place_of_its_own(root: pathlib.Path, stage: Finish) -> None:
    for lines in 1, 2:
        change = _changed_by_others(root / "it", was_there=True)
        waits = "\n" * lines + "while os.path.exists('it'):\n    change()"
        record = stage(_code_of_a_stage(root, LOOKS_TWICE + waits, change))
        assert record["got"] == {"it": None}


def _changed_by_others(path: pathlib.Path, was_there: bool) -> Callable[[], None]:
    if was_there:
        path.write_text("")

    def change() -> None:
        with _hooks.quiet():
            if was_there:
                path.unlink(missing_ok=True)
            else:
                path.write_text("")

    return change


def _code_of_a_stage(
    root: pathlib.Path, source: str, change: Callable[[], None]
) -> Callable[[], None]:
    code = compile(source, str(root / "waits.py"), "exec")
    names = {"__file__": str(root / "waits.py"), "__name__": "waits", "change": change}
    return lambda: exec(code, names)


@pytest.mark.parametrize("who_forgets", ["the stage", "the host", "the host after the pause"])
def test_a_place_for_modules_that_was_nowhere_is_said(
    who_forgets: str, root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python asks once whether a place is there, and can be told to forget the answer. What it then
    knows no more is still what the stage got, also of a place that came since."""
    for name in ("gone", "stays"):
        (root / name).mkdir()
    monkeypatch.setattr(sys, "path", ["nowhere", "late", "gone", "stays", *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", {**sys.path_importer_cache})

    def work() -> None:
        assert importlib.util.find_spec("no_module_of_this_name") is None
        with _hooks.quiet():
            (root / "late").mkdir()
            (root / "gone").rename(root / "away")
        if who_forgets != "the host after the pause":
            with _hooks.quiet() if who_forgets == "the host" else contextlib.nullcontext():
                importlib.invalidate_caches()

    finish = watch.finish_stage

    def finish_later(outs: Iterable[str]) -> watch.Record:
        watch.pause()
        importlib.invalidate_caches()
        return finish(outs)

    monkeypatch.setattr(watch, "finish_stage", finish_later)
    record = stage(work)
    assert record["got"]["nowhere"] is None
    assert record["got"]["late"] is None
    assert "gone" in record["links"] and "gone" not in record["got"]
    assert "stays" not in record["links"]


@pytest.mark.parametrize("above", ["packages", None], ids=["the folder above too", "the place"])
def test_a_module_that_was_not_there_counts_where_the_stage_made_it_and_took_it_away(
    above: str | None, root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the next run it is not there again, unless somebody else puts it there."""
    place = "packages/pivot"
    monkeypatch.setattr(sys, "path", [place, *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", {**sys.path_importer_cache})
    if above is None:
        (root / "packages").mkdir()

    def work() -> None:
        assert importlib.util.find_spec("seldom") is None
        os.makedirs(place, exist_ok=True)
        with open(f"{place}/seldom.py", "w") as file:
            file.write("VALUE = 1")
        importlib.invalidate_caches()
        assert importlib.util.find_spec("seldom") is not None
        shutil.rmtree(above or place)

    assert f"{place}/seldom.py" in stage(work)["links"]


def test_a_module_that_is_loaded_before_the_stages_is_the_hosts(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "part.py").write_text("")
    stage(lambda: None)
    watch.before_stages(str(root), str(root / ".scratch"))
    spec = importlib.util.spec_from_file_location("part", root / "part.py")
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert stage(lambda: None)["files"] == []


def test_without_the_library_a_program_is_said(stage: Finish) -> None:
    record = stage(lambda: subprocess.run(["/bin/true"], check=True))
    assert record["unheard"] == [
        "nobody watched what /bin/true used: there is no library here that could hear it"
    ]


def of_database(name: str, kind: str) -> dict[str, list[str]]:
    """What a record has of one beside which nothing lies. `kind` is where the database itself is."""
    beside = [f"{name}-journal", f"{name}-wal"]
    files = [name, *beside] if kind == "files" else beside
    return (
        {"left": [name], "files": files, "hollow": beside}
        if kind == "left"
        else {"files": files, "hollow": beside}
    )


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("words.db", of_database("words.db", "left")),
        ("file:words.db?mode=ro", of_database("words.db", "files")),
        ("file:words.db?mode=rw", of_database("words.db", "left")),
        ("file:words.db?mode=ro&immutable=1", {"files": ["words.db"]}),
        ("file:no.db?mode=ro", {"files": ["no.db"]}),
        ("file:no.db?mode=rw", {"files": ["no.db"]}),
        ("file:{root}/words%2Edb?mode=ro", of_database("words.db", "files")),
        ("new.db", of_database("new.db", "left")),
        (":memory:", {}),
        ("", {}),
        ("file:x?mode=memory", {}),
    ],
)
def test_a_database_counts_for_what_is_in_it(
    name: str, said: dict[str, list[str]], root: pathlib.Path, stage: Finish
) -> None:
    with contextlib.closing(sqlite3.connect(root / "words.db")) as made:
        made.execute("create table words(word)")

    def work() -> None:
        with contextlib.suppress(sqlite3.OperationalError):
            sqlite3.connect(name.format(root=root), uri=True).close()

    assert used(stage(work)) == said


class Words:
    """A database with one word, and a stage that reads it: with a connection that can write, as
    Python gives it, or with one that can't."""

    def __init__(self, root: pathlib.Path, stage: Finish, name: str) -> None:
        self.root, self._stage, self._name = root, stage, name
        self.path = root / "words.db"

    def make(self, mode: str) -> None:
        with contextlib.closing(sqlite3.connect(self.path)) as made:
            made.execute(f"pragma journal_mode={mode}").fetchall()
            made.execute("create table words(word)")
            made.execute("insert into words values ('old')")
            made.commit()

    def read(self) -> str:
        with contextlib.closing(sqlite3.connect(self._name, uri=True)) as reads:
            ((word,),) = reads.execute("select word from words").fetchall()
        return word

    def in_a_stage(self) -> tuple[str, watch.Record, dict[str, bytes | None]]:
        """What it reads, its record, and what is in each file then that the record has."""
        found: list[str] = []
        record = self._stage(lambda: found.append(self.read()))
        return found[0], record, self.now(record)

    def now(self, record: watch.Record) -> dict[str, bytes | None]:
        """Of a file that is empty, and of none, the same where the record says so."""
        found = dict[str, bytes | None]()
        for path in (*record["files"], *record["left"]):
            at = self.root / path
            found[path] = at.read_bytes() if at.exists() else None
            if path in record["hollow"]:
                found[path] = found[path] or b""
        return found

    def is_changed_and_killed(self, word: str) -> None:
        """A program that is killed right after its change. The database is as it was."""
        before = self.path.read_bytes()
        in_a_new_process(
            f"""
            import os, sqlite3
            if not os.fork():
                base = sqlite3.connect("words.db")
                base.execute("update words set word = '{word}'")
                base.commit()
                os.kill(os.getpid(), 9)
            os.wait()
            """,
            self.root,
        )
        assert self.path.read_bytes() == before, "this shows nothing"


@pytest.fixture(params=["words.db", "file:words.db?mode=ro"])
def words(request: pytest.FixtureRequest, root: pathlib.Path, stage: Finish) -> Words:
    return Words(root, stage, request.param)


def test_what_a_killed_program_changed_of_a_database_counts(words: Words) -> None:
    """In write-ahead mode it lies beside the database until somebody puts it in."""
    words.make("wal")
    holder = sqlite3.connect(words.path)  # else the stage itself puts it in when it closes
    holder.execute("select * from words").fetchall()
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("old", then)
    words.is_changed_and_killed("new")  # where nothing was
    assert words.now(record) != then
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("new", then)
    words.is_changed_and_killed("newer")  # more of it
    assert words.now(record) != then
    word, record, then = words.in_a_stage()
    assert word == "newer"
    holder.close()  # it puts them into the database, which gives the same words
    assert not (words.root / "words.db-wal").exists()
    assert words.now(record) != then
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("newer", then), "one more run, and then none"


def test_what_a_killed_program_left_beside_a_database_that_nobody_has_open_counts(
    words: Words,
) -> None:
    """Where nothing was when the stage looked."""
    words.make("wal")
    word, record, then = words.in_a_stage()
    for path in words.root.glob("words.db-*"):  # a reader leaves empty ones
        assert path.name == "words.db-shm" or not path.stat().st_size
        path.unlink()
    assert (word, words.now(record)) == ("old", then)
    words.is_changed_and_killed("new")
    assert words.now(record) != then
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("new", then), "one more run, and then none"


def test_who_only_opens_a_database_changes_nothing(words: Words) -> None:
    """In write-ahead mode each reader makes an empty file beside it, and the last one removes it."""
    words.make("wal")
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("old", then), "its own"
    with contextlib.closing(sqlite3.connect(words.path)) as notebook:
        notebook.execute("select * from words").fetchall()
        assert (words.root / "words.db-wal").stat().st_size == 0
        assert words.now(record) == then
        _, while_open, then_open = words.in_a_stage()
        assert words.now(while_open) == then_open
    assert not (words.root / "words.db-wal").exists()
    assert (words.now(record), words.now(while_open)) == (then, then_open)


def test_what_a_program_that_was_killed_did_not_finish_counts(
    root: pathlib.Path, stage: Finish
) -> None:
    """The next one who opens the database takes it back, by what lies beside it."""
    words = Words(root, stage, "words.db")
    words.make("delete")
    with contextlib.closing(sqlite3.connect(words.path)) as changes:
        changes.execute("update words set word = 'new'")
        # SQLite removes it as the last step of the change.
        os.link(root / "words.db-journal", root / "kept")
        changes.commit()
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("new", then)
    os.link(root / "kept", root / "words.db-journal")
    assert words.now(record) != then
    word, record, then = words.in_a_stage()
    assert (word, words.now(record)) == ("old", then), "one more run, and then none"


def test_what_a_stage_itself_left_beside_a_database_counts(
    root: pathlib.Path, stage: Finish
) -> None:
    """Where somebody else has the database open, the change stays beside it."""
    words = Words(root, stage, "words.db")
    words.make("wal")

    def work() -> None:
        with contextlib.closing(sqlite3.connect(words.path)) as changes:
            changes.execute("update words set word = 'new'")
            changes.commit()

    with contextlib.closing(sqlite3.connect(words.path)) as holder:
        holder.execute("select * from words").fetchall()
        record = stage(work)
        assert (root / "words.db-wal").stat().st_size
        assert record["left"] == ["words.db", "words.db-wal"]
        assert record["hollow"] == ["words.db-journal"]


def test_what_a_stage_reads_itself_beside_a_database_counts_where_it_is_empty(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        sqlite3.connect("words.db").close()
        with contextlib.suppress(FileNotFoundError):
            open("words.db-wal").close()

    assert stage(work)["hollow"] == ["words.db-journal"]


def test_what_a_stage_empties_itself_beside_a_database_was_not_empty_for_it(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.db-wal").write_text("")

    def work() -> None:
        sqlite3.connect("words.db").close()
        open("words.db-wal", "w").close()

    record = stage(work)
    assert (record["hollow"], record["left"]) == (
        ["words.db-journal"],
        ["words.db", "words.db-wal"],
    )


def test_what_lies_beside_a_database_to_which_a_link_leads_counts(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "data").mkdir()
    sqlite3.connect(root / "data/words.db").close()
    (root / "link.db").symlink_to("data/words.db")
    record = stage(lambda: sqlite3.connect("link.db").close())
    assert record["hollow"] == ["data/words.db-journal", "data/words.db-wal"]


def test_what_is_not_there_beside_a_database_is_no_line_for_the_user(
    root: pathlib.Path, stage: Finish
) -> None:
    sqlite3.connect(root / "words.db").close()
    (root / "words.db-wal").write_bytes(b"one")
    record = stage(lambda: sqlite3.connect("file:words.db?mode=ro", uri=True).close())
    assert record["files"] == ["words.db", "words.db-journal", "words.db-wal"]
    read = [line.partition(":")[0] for line in watch.explain(record) if ": it read" in line]
    assert read == ["words.db", "words.db-wal"]


@pytest.mark.parametrize("opens", ["ctypes.CDLL(None)", "ctypes.CDLL('libm.so.6')"])
def test_what_ctypes_opens_is_said(opens: str, stage: Finish) -> None:
    assert stage(lambda: None)["unheard"] == []
    assert any("C code" in one for one in stage(lambda: eval(opens))["unheard"])


class _SaysItIsAModule:
    """As the `lib` of a package that `cffi` made, which stands in `sys.modules` too."""

    @property
    def __class__(self) -> type[types.ModuleType]:
        return types.ModuleType


@pytest.mark.parametrize("comes", ["before the stage", "in it"])
def test_what_only_says_that_it_is_a_module_is_none(
    comes: str, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    def appears() -> None:
        monkeypatch.setitem(sys.modules, "made.lib", _SaysItIsAModule())

    if comes == "before the stage":
        appears()
        monkeypatch.setattr(_c_code, "_looked_at", _c_code._looked_at - {"made.lib"})
    open("words.txt", "w").close()
    record = stage(lambda: (comes == "in it" and appears(), open("words.txt").close()))
    assert record["files"] == ["words.txt"]


def test_c_code_is_said(stage: Finish, monkeypatch: pytest.MonkeyPatch) -> None:
    part = types.ModuleType("part")
    part.__file__ = "/lib/site-packages/tables/part.so"
    monkeypatch.setitem(sys.modules, "tables.part", part)
    (said,) = stage(lambda: None)["unheard"]
    assert said.endswith("nobody hears it: tables")


def test_a_project_in_a_directory_of_the_system() -> None:
    places = _places.places("/usr/src/app")
    assert not places.is_installed("/usr/src/app/words.txt")
    assert places.is_installed("/usr/lib/x")
    assert places.is_installed("/usr/src/other")
    assert _places.places("/usr/src/app") is places


def test_an_environment_inside_the_project_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "prefix", "/project/.venv")
    places = _places.places("/project")
    assert places.is_installed("/project/.venv/lib/x.py")
    assert not places.is_installed("/project/lib/x.py")


@pytest.mark.parametrize(
    ("words", "said"),
    [
        ("docker run --rm -v /a:/b -it alpine:3 sh", "with image alpine:3"),
        ("docker --context far run --memory=1g --network none busybox", "with image busybox"),
        (
            "podman container run -d --name x quay.io/a/b@sha256:0",
            "with image quay.io/a/b@sha256:0",
        ),
        ("/usr/bin/docker create -e A=1 img", "with image img"),
    ],
)
def test_the_image_of_a_container_is_said(words: str, said: str) -> None:
    name = os.path.basename(words.split()[0])
    assert _stage._of_container(words.split()) == (
        f"started {name} {said}; nobody watched what the container read"
    )


def test_another_use_of_docker_is_said() -> None:
    of = _stage._of_container
    assert of(["docker", "exec", "-u", "me", "box", "ls"]) == (
        "started docker in container box; nobody watched what it read there"
    )
    assert of(["docker", "compose", "up"]) == "started docker compose; nobody watched what it read"


def test_the_words_of_a_record() -> None:
    record: watch.Record = {
        "files": ["words.txt", "/etc/x", "kept.txt", "seed.txt", "table.txt"],
        "links": ["maybe.txt"],
        "dirs": ["config"],
        "before_python": [],
        "made_in": {},
        "others_in": {"plots": ["a.png"]},
        "variables": ["LEVEL", "MODE", "MPLBACKEND", "SEED", "TZ"],
        "left": ["held.txt"],
        "searched": ["git"],
        "programs": ["/usr/bin/git"],
        "missed": ["it took all variables at once; which of them it used is not compared"],
        "unheard": ["started docker with image X; nobody watched what the container read"],
        "earlier": ["kept.txt"],
        "earlier_variables": [],
        "earlier_searched": [],
        "earlier_missed": [],
        "earlier_unseen": [],
        "unreached": {"seed.txt": ["seeds"], "table.txt": ["base", "tables"]},
        "unreached_variables": {"SEED": ["seeds"]},
        "missed_lines": [],
        "of_project": ["LEVEL", "SEED"],
        "named": ["LEVEL", "MODE"],
        "began": 1,
        "ended": 2,
        "as_of": {},
        "got": {},
        "wrote_in": [],
        "found_in": {},
        "own_changed": [],
        "own_seen": [],
        "own_listed": [],
        "own_lists": None,
    }
    assert watch.explain(record) == [
        "words.txt: it read; pipeline.input('words.txt') declares it",
        "/etc/x: it read",
        "kept.txt: a stage before it in the same process used this, and a module can have kept it; "
        "pipeline.input('kept.txt') declares it",
        "held.txt: it read and changed this file; another change of it runs the stage",
        "config: it listed; pipeline.input('config') declares it",
        "plots: it made and listed this directory; another name in it runs the stage",
        "maybe.txt: it looked whether this is there",
        "the variable LEVEL: it asked for its value; make it a parameter",
        "the variables MODE: a command or script that ran names them",
        _explain.UNREACHED.format("seeds", "SEED, seed.txt"),
        _explain.UNREACHED.format("base, tables", "table.txt"),
        "it took all variables at once; which of them it used is not compared",
        "started docker with image X; nobody watched what the container read",
        _explain.OF_PROGRAMS.format("git"),
    ]
    assert watch.explain(None) == [
        "this stage was not watched yet: what it uses and does not declare is known after its next run"
    ]


def test_a_record_that_lacks_something_is_explained_with_what_it_has():
    assert watch.explain({"files": ["config.txt"]}) == [
        "config.txt: it read; pipeline.input('config.txt') declares it"
    ]
    assert watch.explain({"earlier": ["config.txt"], "dirs": []}) == []


def test_a_module_has_no_line_for_each_form_of_its_file() -> None:
    forms = ["plugin", "plugin.abi3.so", "plugin.py", "plugin.pyc", "plugin.so", "lone.so"]
    assert watch.explain({"links": forms}) == [
        "plugin: it looked whether this is there",
        "plugin.py: it looked whether this is there",
        "lone.so: it looked whether this is there",
    ]


def test_the_hooks_leave_what_they_stand_before_as_it_is(root: pathlib.Path) -> None:
    (root / "x").write_text("x")
    program = """
        import os, shutil
        import incremental_watch as watch

        def errors():
            paths, names = [None, "x\\0", 1.5], ["NO", b"NO", [], 1]
            looks = [(os.stat, path) for path in paths]
            for look, wrong in [*looks, *((os.environ.__getitem__, name) for name in names)]:
                try:
                    look(wrong)
                except (TypeError, ValueError, KeyError) as error:
                    yield repr(error)

        before = list(errors())
        assert len(before) == 7
        watch.install(own=[])
        watch.begin(os.getcwd(), "/tmp")
        assert list(errors()) == before
        assert os.stat in os.supports_follow_symlinks and os.stat in os.supports_dir_fd
        assert os.stat in os.supports_fd and os.access in os.supports_effective_ids
        assert shutil.rmtree.avoids_symlink_attacks
        there = os.open(".", os.O_RDONLY)
        os.stat("x", dir_fd=there)
        os.stat(there)
        os.access("x", os.R_OK, effective_ids=True)
    """
    in_a_new_process(program, root)


def test_what_the_host_asks_an_entry_of_the_stage_does_not_count(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")
    host: dict[str, Callable[[os.DirEntry[str]], object]] = {}
    source = "def ask(entry): return entry.stat()"
    exec(compile(source, str(root / "host/code.py"), "exec"), host)
    record = stage(lambda: [host["ask"](one) for one in os.scandir(".")])
    assert used(record) == {"dirs": ["."]}


def test_an_entry_that_python_made_is_one_for_the_stage_too(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "words.txt").write_text("old")
    (entry,) = os.scandir(".")
    found = list[bool]()
    stage(lambda: found.append(isinstance(entry, os.DirEntry)))
    assert found == [True]


def test_what_an_entry_found_is_known(root: pathlib.Path, stage: Finish) -> None:
    (root / "notes").mkdir()
    (root / "notes/a.txt").write_text("x")

    def work() -> None:
        (entry,) = os.scandir("notes")
        with _hooks.quiet():
            os.remove("notes/a.txt")
        with contextlib.suppress(FileNotFoundError):
            entry.stat()

    assert stage(work)["got"] == {"notes/a.txt": None}


def test_a_change_of_what_is_not_there_found_nothing(stage: Finish) -> None:
    def work() -> None:
        with contextlib.suppress(FileNotFoundError):
            os.chmod("maybe.txt", 0o600)

    assert stage(work)["got"] == {"maybe.txt": None}


def test_a_move_into_an_open_directory_is_made_there(root: pathlib.Path, stage: Finish) -> None:
    (root / "notes").mkdir()
    (root / "a.txt").write_text("x")
    folder = os.open("notes", os.O_RDONLY)

    def work() -> None:
        os.listdir("notes")
        os.rename("a.txt", "b.txt", dst_dir_fd=folder)

    record = stage(work)
    os.close(folder)
    assert record["made_in"] == {"notes": ["b.txt"]}


def test_a_path_by_way_of_what_is_open_counts_where_that_leads(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "notes").mkdir()
    (root / "notes/a.txt").write_text("x")
    notes, process = os.open("notes", os.O_RDONLY), os.open("/proc/self", os.O_RDONLY)

    def by_thread() -> None:
        open(f"/proc/self/task/{threading.get_native_id()}/fd/{notes}/a.txt").read()

    def by_two() -> None:
        open(f"/proc/self/fd/{process}/cwd/notes/a.txt").read()

    found = [used(stage(work)) for work in (by_thread, by_two)]
    os.close(notes)
    os.close(process)
    assert found == [{"files": ["notes/a.txt"]}] * 2


def test_a_deleted_file_that_is_open_is_no_file_of_the_project(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        with open("own.txt", "w") as file:
            os.remove("own.txt")
            open(f"/proc/self/fd/{file.fileno()}").read()

    assert used(stage(work)) == {}


def test_what_a_program_made_and_the_stage_moved_is_its_own(
    root: pathlib.Path, stage: Finish
) -> None:
    def work() -> None:
        subprocess.run(["sh", "-c", "echo x > half.txt"], check=True)
        os.rename("half.txt", "whole.txt")

    record = stage(work)
    assert (record["files"], record["left"]) == ([], [])


def test_a_new_file_at_whose_end_it_writes_is_its_own(root: pathlib.Path, stage: Finish) -> None:
    def work() -> None:
        with open("log.txt", "a") as file:
            file.write("x")
        os.listdir(".")

    assert stage(work)["made_in"] == {".": ["log.txt"]}


def test_a_path_that_only_code_of_the_project_can_say_is_said_and_asked_once(
    root: pathlib.Path, stage: Finish
) -> None:
    asked = list[str]()

    class Own(pathlib.PosixPath):
        def __fspath__(self) -> str:
            asked.append("once")
            return str(root)

    record = stage(lambda: subprocess.run(["true"], cwd=Own("no"), check=True))
    assert asked == ["once"]
    assert [said for said in record["missed"] if "is an object of the project" in said] != []


def test_the_process_that_counts_for_multiprocessing_is_no_program_of_the_stage(
    root: pathlib.Path,
) -> None:
    program = """
        import os, incremental_watch as watch
        from multiprocessing import resource_tracker
        watch.install(own=[])
        watch.begin(os.getcwd(), ".scratch")
        resource_tracker.ensure_running()
        watch.pause()
        record = watch.finish_stage()
        print(record["missed"] + record["unheard"])
    """
    assert in_a_new_process(program, root) == "[]\n"


def test_a_compiled_module_that_one_in_python_replaced_is_named(stage: Finish) -> None:
    """As `cv2` does. Python announces each compiled module with its path."""
    file = "/lib/site-packages/fast/fast.so"
    (said,) = stage(lambda: sys.audit("import", "fast", file, None, None, None))["unheard"]
    assert said.endswith(": fast")


@pytest.mark.parametrize(
    ("name", "file", "said"),
    [
        ("tables.part", "site-packages/tables/part.so", "tables"),
        ("0123__mypyc", "site-packages/0123__mypyc.so", None),
        ("_struct", "lib-dynload/_struct.so", None),
        ("_dbm", "lib-dynload/_dbm.so", "dbm"),
    ],
)
def test_the_c_code_beside_pythons_own_library_is_named_by_its_package(
    name: str,
    file: str,
    said: str | None,
    stage: Finish,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.ModuleType(name)
    module.__file__ = os.path.join(os.path.dirname(os.__file__), file)
    monkeypatch.setattr(_c_code, "_looked_at", {*sys.modules} - {name})
    monkeypatch.setattr(_c_code, "COMPILED", (".so",))
    monkeypatch.setitem(sys.modules, name, module)
    names = [one.rpartition(": ")[2] for one in stage(lambda: None)["unheard"]]
    assert names == ([] if said is None else [said])


def test_a_place_for_modules_that_is_a_link_into_the_project_counts(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "code").mkdir()
    (root / "code/part.txt").write_text("old")
    os.symlink(root / "code", root.parent / "linked")
    monkeypatch.syspath_prepend(root.parent / "linked")
    record = stage(lambda: (root.parent / "linked/part.txt").read_text())
    assert record["files"] == [str(root.parent / "linked/part.txt")]


@pytest.mark.parametrize(
    ("work", "seen"),
    [
        ("open('x', 'w').close(); open('x').read()", ["x"]),
        ("open('x', 'w').close(); os.path.exists('x'); os.remove('x')", ["x"]),
        ("os.path.exists('x'); open('x', 'w').close()", []),
        ("open('x', 'w').close(); open('x', 'w').close(); open('log', 'a'); open('log', 'a')", []),
        ("open('x.1', 'w').close(); os.replace('x.1', 'x')", []),
        ("open('x', 'w').close(); os.link('x', 'y'); open('y').read()", ["x", "y"]),
        ("open('x', 'w').close(); open('x').read(); open('x', 'r+').close()", ["x"]),
        ("os.mkdir('d'); open('d/x', 'w').close(); os.listdir('d')", ["d/x"]),
        ("os.listdir(); open('x', 'w').close()", []),
    ],
)
def test_where_it_looked_after_a_change_of_its_own(work: str, seen: list[str], stage: Finish):
    """Another stage that runs at the same time can have changed it in between."""
    record = stage(lambda: exec(work))
    assert record["own_seen"] == seen
    assert record["began"] < record["ended"] <= time.time_ns()


def _refused(work: Callable[[], object]) -> None:
    with contextlib.suppress(PermissionError):
        work()


@pytest.mark.parametrize(
    ("work", "may_write"),
    [
        pytest.param(
            lambda: _refused(lambda: open("closed.txt", "r+")),
            {"closed.txt": False},
            id="an open to write that is refused",
        ),
        pytest.param(
            lambda: _refused(lambda: open("closed.txt", "a")),
            {"closed.txt": False},
            id="an open to append that is refused",
        ),
        pytest.param(
            lambda: pathlib.Path("open.txt").write_text("new"),
            {"open.txt": True},
            id="a file written anew",
        ),
        pytest.param(lambda: os.truncate("open.txt", 0), {"open.txt": True}, id="one cut short"),
        pytest.param(
            lambda: (open("open.txt", "a").close(), os.remove("open.txt")),
            {"open.txt": True},
            id="a file written and then taken away",
        ),
        pytest.param(
            lambda: (os.chmod("closed.txt", 0o644), open("closed.txt", "a").close()),
            {"closed.txt": True},
            id="rights that it gave itself",
        ),
        pytest.param(
            lambda: (open("data/new", "w").close(), open("data/new", "a").close()),
            {},
            id="a file that it made",
        ),
        pytest.param(
            lambda: pathlib.Path("out/result.txt").write_text("new"), {}, id="a declared output"
        ),
        pytest.param(lambda: open("closed.txt").read(), {}, id="a file read"),
    ],
)
def test_whether_a_stage_might_write_a_file_that_was_there_counts(
    work: Callable[[], object], may_write: dict[str, bool], rights: Finish
) -> None:
    assert rights(work, outs=("out/result.txt",))["may_write"] == may_write


@pytest.mark.parametrize(
    ("work", "may"),
    [
        pytest.param(
            lambda: pathlib.Path("data/new.txt").write_text("new"),
            {"data": {"write": True}},
            id="a file that was not there",
        ),
        pytest.param(
            lambda: _refused(lambda: open("shut/new.txt", "w")),
            {"shut": {"write": False}},
            id="a file in a directory that lets nobody in",
        ),
        pytest.param(
            lambda: (
                pathlib.Path("data/new").write_text("new"),
                os.replace("data/new", "data/closed"),
            ),
            {"data": {"write": True}},
            id="a file replaced by a rename, whatever its own rights",
        ),
        pytest.param(
            lambda: os.remove("data/closed"), {"data": {"write": True}}, id="a file taken away"
        ),
        pytest.param(
            lambda: _refused(lambda: os.remove("shut/there")),
            {"shut": {"write": False}},
            id="a file that can not be taken away",
        ),
        pytest.param(
            lambda: (os.mkdir("data/own"), pathlib.Path("data/own/new.txt").write_text("new")),
            {"data": {"write": True}},
            id="a file in a directory of its own",
        ),
        pytest.param(
            lambda: (os.access("closed.txt", os.W_OK), os.access("open.txt", os.R_OK | os.X_OK)),
            {"closed.txt": {"write": False}, "open.txt": {"read": True, "run": False}},
            id="a look at the rights",
        ),
        pytest.param(lambda: os.access("none", os.W_OK), {}, id="a look at nothing"),
        pytest.param(lambda: pathlib.Path("open.txt").write_text("new"), {}, id="a file written"),
        pytest.param(lambda: open("closed.txt").read(), {}, id="a file read"),
        pytest.param(
            lambda: pathlib.Path("out/result.txt").write_text("new"), {}, id="a declared output"
        ),
        pytest.param(
            lambda: tempfile.NamedTemporaryFile(delete=False).close(), {}, id="a temporary file"
        ),
    ],
)
def test_what_a_stage_may_do_counts_where_it_finds_that_out(
    work: Callable[[], object], may: dict[str, dict[str, bool]], rights: Finish
) -> None:
    assert rights(work, outs=("out/result.txt",))["may"] == may


@pytest.fixture
def rights(root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch) -> Iterator[Finish]:
    """A stage beside files and a directory that nobody may write."""
    for path in ("closed.txt", "open.txt", "data/closed", "shut/there"):
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_text("old")
    for path in ("closed.txt", "data/closed"):
        (root / path).chmod(0o444)
    (root / "out").mkdir()
    (root.parent / "temporary").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root.parent / "temporary"))
    (root / "shut").chmod(0o555)
    yield stage
    (root / "shut").chmod(0o755)


ENDS = """
import _imp, gc, importlib._bootstrap, threading, time, incremental_watch as watch
watch.install(own=[])
class Garbage: pass
gc.disable()
left = Garbage(); left.itself = left
left.lock = importlib._bootstrap._ModuleLockManager("some")
left.lock.__enter__(); left.lock.__exit__(None, None, None)
del left
taken = threading.Event()
def takes():
    _imp.acquire_lock(); taken.set()
    while True: time.sleep(1)
threading.Thread(target=takes, daemon=True).start(); taken.wait()
print("ends")
"""


def test_python_ends_though_a_stopped_thread_took_the_import_lock_with_it(
    root: pathlib.Path,
) -> None:
    """Python stops each daemon thread where it stands, also within an import. What the watch asks
    about the callers there leaves garbage with locks of modules, and to throw one of these away
    takes the import lock."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    asked = [sys.executable, "-c", ENDS]
    done = subprocess.run(asked, cwd=root, env=env, capture_output=True, text=True, timeout=30)
    assert (done.returncode, done.stdout, done.stderr) == (0, "ends\n", "")
