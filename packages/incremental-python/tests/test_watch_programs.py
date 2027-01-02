"""What C code and started programs used. A worker gets the library as a host gives it, and does some
stages one after the other."""

from __future__ import annotations

import builtins
import contextlib
import errno
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import socket
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import pytest

import incremental_watch as watch
from incremental_watch import _explain, _library, _places, _stage

CRATE = pathlib.Path(__file__).parent.parent
WORKER = """
import json, os, sys, incremental_watch as watch
from incremental_watch import _library

root, scratch, stages, before, library, looks_of = os.getcwd(), sys.argv[1], json.loads(sys.argv[2]), *sys.argv[3:]
raw, read = [], _library.Notes.read
def kept(notes):
    found = read(notes)
    raw.append([kind + text for kind, text in found[0]])
    return found
_library.Notes.read = kept
watch.install(own=[], keep=scratch + "/kept", library=library)
if before:
    exec(before)
watch.before_stages(root, scratch)
records = []
for stage in stages:
    watch.begin(root, scratch, aside=[scratch])
    try:
        exec(compile(stage, "<the stage>", "exec"), {})
    finally:
        watch.pause()
    records.append(watch.finish_stage(looks_of=json.loads(looks_of)))
print()
print(json.dumps([records, raw]))
"""
OWN_CALLS = """
long look(const char *path) {
    long answer;
    __asm__ volatile("syscall" : "=a"(answer) : "a"(257L), "D"(-100L), "S"(path), "d"(0L) : "rcx", "r11", "memory");
    return answer;
}
"""

type Stages = Callable[..., list[watch.Record]]


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    made = tmp_path / "project"
    (made / "notes").mkdir(parents=True)
    (made / "words.txt").write_text("old")
    (made / "notes/one.txt").write_text("one")
    return made


def do(
    root: pathlib.Path,
    library: str,
    *stages: str,
    before: str = "",
    inside: Sequence[str] = (),
    looks_of: Sequence[str] = (),
    **variables: str,
) -> tuple[list[watch.Record], list[list[str]]]:
    given = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "PYTHONPATH"}}
    given |= {"PYTHONPATH": str(CRATE), "PYTHONDONTWRITEBYTECODE": "1"}
    given |= variables
    texts = json.dumps([textwrap.dedent(stage) for stage in stages])
    done = subprocess.run(
        [
            *inside,
            sys.executable,
            "-c",
            WORKER,
            str(root.parent / "scratch"),
            texts,
            textwrap.dedent(before),
            library,
            json.dumps(looks_of),
        ],
        cwd=root,
        env=given,
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    records, raw = json.loads(done.stdout.splitlines()[-1])
    return records, raw


@pytest.fixture
def stages(root: pathlib.Path, library: str) -> Stages:
    def run(*texts: str, **more: str) -> list[watch.Record]:
        return do(root, library, *texts, **more)[0]

    return run


def compiled(where: pathlib.Path, text: str, *flags: str) -> str:
    source = where / "source.c"
    source.write_text(text)
    subprocess.run(["cc", "-O1", "-o", where / "made", source, *flags], check=True)
    return str(where / "made")


CAT = "import subprocess; subprocess.run(['cat', {}], capture_output=True)\n"


def test_a_file_that_a_program_could_not_read_as_nothing_is_there_is_said(stages: Stages) -> None:
    """Else who has the record can take it for a file that was there, and that is gone now."""
    names = ["maybe.txt", "no/such/folder.txt"]
    (record,) = stages(CAT.format(", ".join(map(repr, [*names, "words.txt"]))))
    assert record["files"] == [*names, "words.txt"]
    assert record["got"] == dict.fromkeys(names)


@pytest.mark.parametrize("look", ["test -e new/own.txt", "cat new/own.txt"])
@pytest.mark.parametrize("looks_first", [True, False])
def test_what_a_program_did_not_find_counts_where_the_stage_made_it_and_took_it_away(
    look: str, looks_first: bool, stages: Stages
) -> None:
    """In the next run it is not there again, unless somebody else puts it there."""
    looks = f"subprocess.run({look.split()}, capture_output=True)\n"
    makes = "os.mkdir('new'); open('new/own.txt', 'w').close(); shutil.rmtree('new')\n"
    both = looks + makes if looks_first else makes + looks
    (record,) = stages("import os, shutil, subprocess\n" + both)
    assert record["links"] == ["new/own.txt"]


LOOKS = {
    "read by a program": CAT.format("'words.txt'"),
    "asked for by a program": "import subprocess; subprocess.run(['test', '-e', 'words.txt'])\n",
    "read": "open('words.txt').close()\n",
    "asked for": "import os; os.path.exists('words.txt')\n",
}


@pytest.mark.parametrize("look", LOOKS)
@pytest.mark.parametrize("is_first", [True, False])
def test_a_file_that_was_there_at_one_look_is_not_said_to_be_nothing(
    is_first: bool, look: str, root: pathlib.Path, library: str
) -> None:
    """Somebody else puts it there or takes it away in between, and it is not there at the end."""
    signs, file = root.parent / "signs", root / "words.txt"
    signs.mkdir()
    turn = f"""
import os, time
open({str(signs)!r} + "/asks-{{0}}", "w").close()
while not os.path.exists({str(signs)!r} + "/done-{{0}}"):
    time.sleep(0.01)
"""
    steps = [LOOKS[look], turn.format(0), CAT.format("'words.txt'"), turn.format(1)]
    if not is_first:
        file.unlink()
        steps = [CAT.format("'words.txt'"), turn.format(0), LOOKS[look], turn.format(1)]

    def others() -> None:
        for number, changes in enumerate(["take", ""] if is_first else ["put", "take"]):
            while not (signs / f"asks-{number}").exists():
                time.sleep(0.01)
            if changes:
                file.write_text("new") if changes == "put" else file.unlink()
            (signs / f"done-{number}").touch()

    other = threading.Thread(target=others, daemon=True)
    other.start()
    (record,), _ = do(root, library, "".join(steps))
    other.join()
    assert "words.txt" in [*record["files"], *record["links"]] and not file.exists()
    assert "words.txt" not in record["got"]


@pytest.mark.parametrize("left", ["half", "nothing", "zeros"])
def test_a_library_that_is_not_there_whole_is_replaced(
    left: str, library: str, tmp_path: pathlib.Path
) -> None:
    whole = pathlib.Path(library).read_bytes()
    path = pathlib.Path(watch.write_library(whole, str(tmp_path)))
    first = path.stat().st_ino
    assert watch.write_library(whole, str(tmp_path)) == str(path) and path.stat().st_ino == first
    damaged = {"half": whole[: len(whole) // 2], "nothing": b""}.get(left, bytes(len(whole)))
    path.write_bytes(damaged)
    with path.open("rb") as loaded:  # as a program has it that goes on
        assert watch.write_library(whole, str(tmp_path)) == str(path)
        assert loaded.read() == damaged
    assert path.read_bytes() == whole and os.listdir(tmp_path) == [path.name]
    subprocess.run(["true"], env={**os.environ, "LD_PRELOAD": str(path)}, check=True)


def test_a_library_that_cannot_be_written_is_named(library: str, tmp_path: pathlib.Path) -> None:
    whole = pathlib.Path(library).read_bytes()
    path = pathlib.Path(watch.write_library(whole, str(tmp_path)))
    path.unlink()
    path.mkdir()
    with pytest.raises(OSError, match="is not there whole, and cannot be written") as raised:
        watch.write_library(whole, str(tmp_path))
    assert raised.value.filename == str(path)
    assert os.listdir(tmp_path) == [path.name]


@pytest.mark.parametrize("program", [None, "open('held.txt', 'a').write('3')", "open('held.txt').read()"])
def test_what_a_program_read_or_changed_too_is_not_what_the_stage_found(
    program: str | None, root: pathlib.Path, stages: Stages
) -> None:
    """The stage read the file and changed it; Python's own calls are left out of the notes, so what
    it found counts. A note of a program comes at the end: whether that was before or after what
    Python heard, nobody knows."""
    (root / "held.txt").write_text("1")
    run = f"subprocess.run([sys.executable, '-c', {program!r}], check=True)" if program else ""
    (one,) = stages(f"""
        import pathlib, subprocess, sys
        held = pathlib.Path("held.txt")
        held.read_text()
        held.write_text("2")
        {run}
    """)
    assert "held.txt" in one["left"]
    assert one["found_first"] == ({} if program else {"held.txt": hashlib.sha256(b"1").hexdigest()})


def test_a_database_of_the_stage(stages: Stages) -> None:
    (one,) = stages("import sqlite3; sqlite3.connect('file:words.txt?mode=ro', uri=True).close()")
    assert one["files"] == ["words.txt", "words.txt-journal", "words.txt-wal"]
    assert one["missed"] + one["unheard"] == []


@pytest.mark.parametrize("mode", ["ro", "rwc"])
def test_what_lies_beside_a_database_whose_own_code_is_heard(mode: str, root: pathlib.Path, stages: Stages) -> None:
    """The code of SQLite makes the empty files and takes them away: that is no use of its own."""
    with contextlib.closing(sqlite3.connect(root / "big.db")) as one:
        one.execute("pragma journal_mode=wal")
        one.execute("create table t (a)")
    text = f"""
        import contextlib, sqlite3
        with contextlib.closing(sqlite3.connect("file:big.db?mode={mode}", uri=True)) as one:
            one.execute("select * from t").fetchall()
    """
    for record in stages(text, text):
        beside = {kind: [path for path in record[kind] if "db-" in path] for kind in ("files", "hollow", "links", "left")}
        both = ["big.db-journal", "big.db-wal"]
        assert beside == {"files": both, "hollow": both, "links": [], "left": []}
        assert record["missed"] + record["unheard"] == []


OF_A_DATABASE = """
import contextlib, os, sqlite3, subprocess
def connect(name="words.db"):
    return contextlib.closing(sqlite3.connect(name, uri=True))
def read(name="words.db"):
    with connect(name) as base:
        return base.execute("select word from words").fetchall()
def change():
    with connect() as base:
        base.execute("update words set word = 'new'")
        base.commit()
"""
KILLED = """
if not os.fork():
    base = sqlite3.connect("words.db")
    base.execute("update words set word = 'new'")
    base.commit()
    os.kill(os.getpid(), 9)
os.wait()
"""


def with_words(root: pathlib.Path, mode: str) -> None:
    with contextlib.closing(sqlite3.connect(root / "words.db")) as made:
        made.execute(f"pragma journal_mode={mode}").fetchall()
        made.execute("create table words(word)")
        made.execute("insert into words values ('old')")
        made.commit()
    time.sleep(0.05)


@pytest.mark.parametrize("mode", ["wal", "delete"])
@pytest.mark.parametrize("name", ["words.db", "file:words.db?mode=ro"])
@pytest.mark.parametrize("is_open", [False, True])
@pytest.mark.parametrize("more", ["", "; subprocess.run(['true'], check=True)"])
def test_who_reads_a_database_changed_nothing_that_another_stage_sees(
    mode: str, name: str, is_open: bool, more: str, root: pathlib.Path, stages: Stages
) -> None:
    """SQLite opens it to write, and makes and removes empty files beside it."""
    with_words(root, mode)
    with contextlib.closing(sqlite3.connect(root / "words.db")) as other:
        if is_open:
            other.execute("select * from words").fetchall()
        for record in stages(*[OF_A_DATABASE + f"read({name!r})" + more] * 2):
            assert (record["own_changed"], record["unheard"]) == ([], [])


@pytest.mark.parametrize("is_there", [False, True])
def test_the_index_of_an_open_database_is_no_name_of_others(is_there: bool, root: pathlib.Path, stages: Stages) -> None:
    """SQLite takes it away as the stage closes the database, so each run would begin another one."""
    if is_there:
        (root / "base").mkdir()
    more = """
os.makedirs("base", exist_ok=True)
with connect("base/words.db") as base:
    base.execute("pragma journal_mode=wal")
    base.execute("create table words (word)")
    base.commit()
    assert "words.db-shm" in os.listdir("base")
"""
    (record,) = stages(OF_A_DATABASE + more)
    assert record["found_in"] == {"base": _places.answer_of_names({})}


@pytest.mark.parametrize("mode", ["wal", "delete"])
@pytest.mark.parametrize("is_open", [False, True])
def test_who_changes_a_database_changed_what_another_stage_sees(
    mode: str, is_open: bool, root: pathlib.Path, stages: Stages
) -> None:
    """The change is in the database, or beside it where another one has it open."""
    with_words(root, mode)
    with contextlib.closing(sqlite3.connect(root / "words.db")) as other:
        if is_open:
            other.execute("select * from words").fetchall()
        (record,) = stages(OF_A_DATABASE + "change()")
    assert record["own_changed"] == ["words.db-wal" if is_open and mode == "wal" else "words.db"]


@pytest.mark.parametrize(
    "takes",
    [
        "os.remove('words.db-wal')",
        "subprocess.run(['rm', 'words.db-wal'], check=True)",
        "subprocess.run(['sh', '-c', ': > words.db-wal'], check=True)",
        "open('words.db-wal', 'w').close()",
        "os.waitpid(os.fork() or [os.remove('words.db-wal'), os._exit(0)], 0)",
    ],
)
@pytest.mark.parametrize("when", ["before", "after"])
def test_who_takes_away_what_lies_beside_a_database_changed_it(
    takes: str, when: str, root: pathlib.Path, stages: Stages
) -> None:
    """The words in it are lost, and nothing in the database says so."""
    with_words(root, "wal")
    subprocess.run([sys.executable, "-c", OF_A_DATABASE + KILLED], cwd=root, check=True)
    assert (root / "words.db-wal").stat().st_size
    read = "read('file:words.db?mode=ro')"  # the last one of the others puts it in
    (record,) = stages(OF_A_DATABASE + "\n".join([takes, read] if when == "before" else [read, takes]))
    assert "words.db-wal" in record["own_changed"]


@pytest.mark.parametrize("by", ["the stage", "a program"])
def test_a_file_that_was_opened_to_change_it_and_stayed_as_it_was(by: str, root: pathlib.Path, stages: Stages) -> None:
    """As a table that is mapped with the right to write it, of which the stage only reads."""
    for name in ("read.bin", "changed.bin"):
        (root / name).write_bytes(b"one")
    (root / "new").symlink_to("read.bin")
    (root / "link").symlink_to("read.bin")
    time.sleep(0.05)
    text = """
import mmap, os
for name, new in ("read.bin", b""), ("changed.bin", b"two"):
    with open(name, "r+b") as file, mmap.mmap(file.fileno(), 0) as table:
        assert table[:] == b"one"
        if new:
            table[:] = new
os.replace("new", "link")
"""
    if by == "a program":
        text = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {text!r}], check=True)"
    (record,) = stages(text)
    assert record["own_changed"] == ["changed.bin", "link", "new"]


READS = """
#include <stdio.h>
#include <stdlib.h>
int read_it(const char *path) {
    FILE *file = fopen(path, "r");
    return file ? fclose(file) : -1;
}
int variable(const char *name) { return getenv(name) != NULL; }
"""
# A module for Python that reads as it is imported, without the headers of Python.
MODULE = (
    READS
    + """
static struct { long head[5]; const char *name, *doc; long size; void *rest[5]; } def = {{1}, "made", 0, -1, {0}};
void *PyModule_Create2(void *, int);
void *PyInit_made(void) { return read_it("words.txt"), PyModule_Create2(&def, 1013); }
"""
)
# One that loads another library, and calls it.
LOADS = """
#include <dlfcn.h>
int read_by(const char *library, const char *path) {
    void *inner = dlopen(library, RTLD_NOW);
    int (*read_it)(const char *) = inner ? (int (*)(const char *))dlsym(inner, "read_it") : 0;
    return read_it ? read_it(path) : -2;
}
"""


@pytest.fixture
def reader(root: pathlib.Path) -> str:
    return compiled(root.parent, READS, "-shared", "-fPIC")


def of_project(record: watch.Record) -> list[str]:
    """Not the libraries that the tests made beside it, which count too."""
    return [path for path in record["files"] if path[0] != "/"]


def test_what_c_code_of_the_stage_reads_is_heard(reader: str, stages: Stages) -> None:
    """In each stage of the process, whether the stage loaded the library or an earlier one did."""
    calls = f"import ctypes; made = ctypes.CDLL({reader!r}); made.{{}}"
    one, two, three = stages(
        calls.format("read_it(b'words.txt')"),
        calls.format("read_it(b'notes/one.txt')"),
        calls.format("variable(b'LEVEL')"),
    )
    assert (of_project(one), of_project(two), of_project(three)) == (
        ["words.txt"],
        ["notes/one.txt"],
        [],
    )
    assert ("LEVEL" in one["variables"], "LEVEL" in three["variables"]) == (False, True)
    assert one["unheard"] == two["unheard"] == three["unheard"] == []


@pytest.mark.parametrize(
    "call",
    [
        "name_to_handle_at(-100, b'{}', place, ctypes.byref(ctypes.c_int()), 0)",
        "getxattr(b'{}', b'user.none', place, 8)",
        "lgetxattr(b'{}', b'user.none', place, 8)",
    ],
    ids=["the place is too small", "no such attribute", "none of a link"],
)
def test_a_look_of_c_code_that_fails_at_what_is_there_counts(call: str, stages: Stages) -> None:
    """The file was found all the same, so it counts that it is there."""
    work = "import ctypes; place = ctypes.create_string_buffer(8)\n"
    work += f"assert ctypes.CDLL(None).{call} == -1"
    there, absent = stages(work.format("words.txt"), work.format("none.txt"))
    assert (there["links"], absent["links"]) == (["words.txt"], ["none.txt"])


def test_a_look_of_c_code_at_a_link_that_leads_to_itself_counts(
    root: pathlib.Path, stages: Stages
) -> None:
    (root / "loop").symlink_to("loop")
    (record,) = stages("import ctypes; assert ctypes.CDLL(None).access(b'loop', 0) == -1")
    assert record["links"] == ["loop"]


@pytest.mark.parametrize(
    "path",
    ["n" * 300, "notes/" + "n" * 300, "notes/" * 1000, "loop/below"],
    ids=["a name", "one below a directory", "too many parts", "below a loop"],
)
def test_a_path_at_which_c_code_cannot_look_leaves_the_way_there(
    path: str, root: pathlib.Path, stages: Stages
) -> None:
    (root / "loop").symlink_to("loop")
    time.sleep(0.05)  # whoever sees the link knows that it is older
    its_own, a_program = stages(
        f"import ctypes; assert ctypes.CDLL(None).access(b'{path}', 0) == -1",
        f"import subprocess; assert subprocess.run(['test', '-e', '{path}']).returncode == 1",
    )
    way = path.partition("/")[0]
    kinds = {"notes": "directory", "loop": "nowhere"}
    for record in (its_own, a_program):
        looks = [link for link in record["links"] if not link.startswith("/")]
        assert looks == ([way] if way in kinds else [])
        assert {link: record["got"].get(link) for link in looks} == {
            link: kinds[link] for link in looks
        }
        assert "n" * 256 not in repr(record)


# Who opens `{0}` to read, and does `{1}` while it is open.
OPENS = {
    "the stage": "at = os.open('{0}', os.O_RDONLY); {1}; os.close(at)",
    "its C code": "at = ctypes.CDLL(None).open(b'{0}', os.O_RDONLY); {1}; os.close(at)",
    "a forked process": """
if not (child := os.fork()):
    at = os.open('{0}', os.O_RDONLY); {1}; os._exit(0)
os.waitpid(child, 0)
""",
    "a program": "subprocess.run([sys.executable, '-c', \"import os; at = os.open('{0}', os.O_RDONLY); {1}\"])",
    "a program in C": "subprocess.run(['flock', '{0}', sys.executable, '-c', 'import os; at = \".\"; {1}'])",
}
IMPORTS = "import ctypes, os, subprocess, sys\n"


@pytest.mark.parametrize("who", OPENS)
def test_who_opens_a_directory_looks_at_it(who: str, stages: Stages) -> None:
    """As for a lock on it. What changes in there meanwhile says nothing of what the stage saw."""
    changes = "os.mkdir('notes/held'); os.rmdir('notes/held')".replace("'", '"')
    (record,) = stages(IMPORTS + OPENS[who].format("notes", changes.replace('"', '\\"') if who == "a program" else changes))
    assert record["got"].get("notes") == "directory"
    assert "notes" not in record["files"]


@pytest.mark.parametrize("who", [who for who in OPENS if who != "a program in C"])
def test_who_lists_a_directory_that_is_open_lists_it(who: str, stages: Stages) -> None:
    (record,) = stages(IMPORTS + OPENS[who].format("notes", "os.listdir(at)"))
    assert "notes" in record["dirs"]


@pytest.mark.parametrize("who", OPENS)
def test_a_file_that_was_read_and_is_a_directory_now_was_read(who: str, stages: Stages) -> None:
    replaces = """
from incremental_watch import _hooks
with _hooks.quiet():
    os.remove("words.txt"); os.mkdir("words.txt")
"""
    (record,) = stages(IMPORTS + OPENS[who].format("words.txt", "1") + replaces)
    assert "words.txt" in record["files"]
    assert "words.txt" not in record["got"]


def test_what_c_code_reads_that_was_there_before_the_library_is_heard(
    reader: str, root: pathlib.Path, library: str
) -> None:
    """As what a host imported for itself, and a stage then uses."""
    keeps = f"import builtins, ctypes; builtins.made = ctypes.CDLL({reader!r}); made.read_it(b'words.txt')"
    (one, two), _ = do(root, library, "made.read_it(b'notes/one.txt')", "1", before=keeps)
    assert (of_project(one), of_project(two)) == (["notes/one.txt"], [])


def test_what_a_compiled_module_reads_as_it_is_imported_is_heard(
    root: pathlib.Path, stages: Stages
) -> None:
    os.rename(compiled(root.parent, MODULE, "-shared", "-fPIC"), root / "made.so")
    imports = "import sys; sys.path.insert(0, '.'); import made"
    one, two = stages(imports, imports)
    assert "words.txt" in of_project(one)
    assert "made.so" in of_project(one) and "made.so" in of_project(two) + two["earlier"]


@pytest.mark.parametrize("name", ["{}/libinner.so", "libinner.so", "$ORIGIN/libinner.so"])
def test_a_library_that_c_code_loads_is_heard(
    name: str, reader: str, root: pathlib.Path, stages: Stages
) -> None:
    """The name can be found only from the library that asks (its `RUNPATH`, `$ORIGIN`)."""
    os.rename(reader, root.parent / "libinner.so")
    outer = compiled(root.parent, LOADS, "-shared", "-fPIC", "-Wl,-rpath,$ORIGIN")
    given = name.format(root.parent).encode()
    (one,) = stages(
        f"import ctypes; assert ctypes.CDLL({outer!r}).read_by({given!r}, b'words.txt') == 0"
    )
    assert (of_project(one), one["unheard"]) == (["words.txt"], [])


def test_a_library_that_was_loaded_by_its_name_and_never_asked_is_named(
    reader: str, root: pathlib.Path, stages: Stages
) -> None:
    """What it did as it was loaded, nobody heard."""
    os.rename(reader, root.parent / "libinner.so")
    one, two = stages(
        "import ctypes; ctypes.CDLL('libinner.so')", "1", LD_LIBRARY_PATH=str(root.parent)
    )
    (said,) = one["unheard"]
    assert said.startswith(f"nobody watched what {root.parent}/libinner.so used: it was loaded by")
    assert two["unheard"] == []


def test_a_library_that_comes_to_the_place_of_another_is_heard(
    reader: str, root: pathlib.Path, stages: Stages
) -> None:
    """The loader often gives the next one the memory of the one that was closed."""
    os.rename(reader, root.parent / "first.so")
    second = compiled(root.parent, READS, "-shared", "-fPIC")
    loads = [(str(root.parent / "first.so"), b"words.txt"), (second, b"notes/one.txt")]
    loads.append((second, b"config.ini"))
    (one,) = stages(f"""
        import _ctypes, ctypes
        for path, reads in {loads}:
            made = ctypes.CDLL(path)
            made.read_it(reads)
            _ctypes.dlclose(made._handle)
    """)
    assert of_project(one) == ["config.ini", "notes/one.txt", "words.txt"]


def test_what_is_known_of_a_library_is_not_said_of_the_next_one_at_its_place(
    reader: str, root: pathlib.Path, stages: Stages
) -> None:
    os.rename(reader, root.parent / "first.so")
    second = compiled(root.parent, OWN_CALLS, "-shared", "-fPIC")
    (one,) = stages(f"""
        import _ctypes, ctypes
        places = []
        for path in {[str(root.parent / "first.so"), second]}:
            made = ctypes.CDLL(path)
            places.append(ctypes.c_void_p.from_address(made._handle).value)
            _ctypes.dlclose(made._handle)
        assert places[0] == places[1], "they lie at two places, and this test shows nothing"
    """)
    assert [line.split(" can use")[0] for line in one["unheard"]] == [second]


def test_what_c_code_reads_between_two_stages_counts_for_the_later_ones(
    root: pathlib.Path, library: str
) -> None:
    """A library that is imported there keeps what it read."""
    os.rename(compiled(root.parent, MODULE, "-shared", "-fPIC"), root / "made.so")
    between = """
        import sys
        settle = watch.begin
        def begin(*given, **more):
            watch.before_stages(root, scratch)
            sys.path.insert(0, '.')
            import made
            watch.pause()
            settle(*given, **more)
        watch.begin = begin
    """
    (one, two), _ = do(root, library, "1", "2", before=between)
    assert "words.txt" in of_project(one) and "words.txt" in of_project(two)


LISTER = """
import functools, os
@functools.cache
def answers(): return 1
answers()
def lists(): return os.listdir("notes")
"""


@pytest.mark.parametrize(
    "lists",
    [
        "os.listdir('notes')",
        "glob.glob('notes/*/')",
        "[*pathlib.Path('notes').glob('*/')]",
        "import lister; lister.lists()",
    ],
)
def test_what_python_opens_itself_is_not_noted_twice(
    lists: str, root: pathlib.Path, library: str
) -> None:
    """The watch asks what a function of a library holds as that lists a directory."""
    (root.parent / "outside").mkdir()
    (root.parent / "outside/lister.py").write_text(LISTER)
    ((one,), (*_, raw)) = do(
        root,
        library,
        f"import glob, os, pathlib, wave; open('words.txt').read(); {lists}",
        before=f"""
            sys.path.append({str(root.parent / "outside")!r})
            watch._hooks._libraries += (sys.path[-1],)
            import lister
        """,
    )
    assert (of_project(one), one["dirs"]) == (["words.txt"], ["notes"])
    assert [line for line in raw if str(root) in line] == []


def test_a_stage_that_starts_nothing_sees_no_library(root: pathlib.Path, library: str) -> None:
    keeps = "import builtins; builtins.before = dict(os.environ)"
    looks = """
        import os
        open("seen.txt", "w").write(str(dict(os.environ) == before))
    """
    ((one,), raw) = do(root, library, looks, before=keeps)
    assert (root / "seen.txt").read_text() == "True"
    assert one["unheard"] == []


def test_what_the_stage_did_before_its_first_program_counts(
    root: pathlib.Path, stages: Stages
) -> None:
    """The names in a directory that the stage itself changed since it began are not those that it
    found there."""
    (one,) = stages("""
        import os, subprocess
        open("notes/own.txt", "w").close()
        subprocess.run(["sh", "-c", "ls notes; echo x > notes/more.txt; echo y > notes/own.txt"])
    """)
    assert (one["dirs"], one["made_in"]) == (
        ["notes"],
        {"notes": ["more.txt", "own.txt"]},
    )


def test_programs_that_threads_start_at_once_are_heard(root: pathlib.Path, stages: Stages) -> None:
    for number in range(8):
        (root / f"notes/{number}.txt").write_text("x")
    work = """
        import subprocess, threading
        ready = threading.Barrier(8)
        def start(number):
            ready.wait()
            subprocess.run(["cat", f"notes/{number}.txt"], check=True)
        threads = [threading.Thread(target=start, args=(number,)) for number in range(8)]
        [thread.start() for thread in threads], [thread.join() for thread in threads]
    """
    for one in stages(work, work):
        assert one["files"] == [f"notes/{number}.txt" for number in range(8)]
        assert one["unheard"] == []


@pytest.mark.parametrize("what", ["", "no library", "a library of something else"])
def test_a_program_that_nobody_can_hear_is_said(
    what: str, root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    given = tmp_path / "library.so"
    if what:
        given.write_text(what)
    ((one,), _) = do(root, str(given), "import os; os.system('cat words.txt')")
    assert one["files"] == [] and one["missed"] == []
    of_all, of_sh = sorted(one["unheard"])
    assert of_all.startswith("nobody hears what C code and programs use here: ")
    assert of_sh.startswith("nobody watched what sh used: ")
    assert str(given) in of_all and str(given) in of_sh


def test_a_stage_that_watches_programs_itself_is_said(root: pathlib.Path, library: str) -> None:
    """As a stage that runs another Pivot: what its programs use, that one hears."""
    inner = f"""
        import json, os, subprocess, incremental_watch as watch
        open("words.txt").close()
        watch.install(own=[], library={library!r})
        watch.begin(os.getcwd(), {str(root.parent / "inner")!r})
        subprocess.run(["cat", "notes/one.txt"], check=True, capture_output=True)
        print(json.dumps(watch.finish_stage()))
    """
    (root / "inner.py").write_text(textwrap.dedent(inner))
    ((one,), _) = do(
        root,
        library,
        f"""
        import subprocess
        given = [{sys.executable!r}, "inner.py"]
        open("inner.json", "w").write(subprocess.run(given, check=True, stdout=-1, text=True).stdout)
        """,
    )
    heard = json.loads((root / "inner.json").read_text())
    assert (heard["files"], heard["unheard"]) == (["notes/one.txt"], [])
    assert "words.txt" in one["files"] and "notes/one.txt" not in one["files"]
    (said,) = one["unheard"]
    assert "it begins to watch programs of its own" in said and "python" in said


LISTS = "import os\nfor entry in os.scandir({}): {}"
OPENED = "os.open('notes', os.O_RDONLY)"


@pytest.mark.parametrize("place", ["'notes'", OPENED])
@pytest.mark.parametrize("look", ["entry.stat()", "entry.stat(follow_symlinks=False)"])
def test_a_look_by_an_entry_of_a_directory_is_a_read(
    place: str, look: str, root: pathlib.Path, stages: Stages
) -> None:
    (root / "notes/deep").mkdir()
    for one in stages(*[LISTS.format(place, look)] * 2):
        files = [file for file in one["files"] if file != "notes"]  # which it opens to list it
        assert (files, one["dirs"], one["missed"] + one["unheard"]) == (
            ["notes/one.txt"],
            ["notes"],
            [],
        )


def test_an_entry_of_which_nobody_asks_more_than_its_kind_is_no_read(stages: Stages) -> None:
    (one,) = stages(LISTS.format("'notes'", "entry.is_file(), entry.is_dir(), entry.inode()"))
    assert (one["files"], one["dirs"]) == ([], ["notes"])


def test_an_entry_that_is_gone_when_it_is_asked_is_a_look_that_found_nothing(
    root: pathlib.Path, stages: Stages
) -> None:
    (one,) = stages("""
        import os, subprocess
        (entry,) = os.scandir("notes")
        subprocess.run(["rm", "notes/one.txt"], check=True)
        try:
            entry.stat()
        except FileNotFoundError:
            pass
    """)
    assert one["files"] == [] and one["missed"] + one["unheard"] == []


def test_a_module_from_a_directory_that_was_listed_is_no_read(
    root: pathlib.Path, stages: Stages
) -> None:
    """The import system asks for the time of the source. The host looks at the code itself."""
    (root / "notes/plugin.py").write_text("")
    (one,) = stages("""
        import os, sys
        list(os.scandir("notes"))
        sys.path.insert(0, "notes")
        import plugin
    """)
    assert one["files"] == []


@pytest.mark.parametrize(
    "work",
    [
        LISTS.format("'notes'", "entry.stat()"),
        LISTS.format(OPENED, "entry.stat()"),
        f"import os\nos.close(os.open('one.txt', os.O_RDONLY, dir_fd={OPENED}))",
        f"import os\nos.stat('one.txt', dir_fd={OPENED})",
    ],
)
def test_what_the_host_does_in_a_stage_is_no_use_of_it(work: str, stages: Stages) -> None:
    host = f"""
        import sys
        from incremental_watch import _hooks
        _hooks.own = ("/the/host/",)
        sys.host = compile({work!r}, "/the/host/work.py", "exec")
    """
    (one, two) = stages("import sys; exec(sys.host, {})", work, before=host)
    assert "notes/one.txt" not in one["files"]
    assert "notes/one.txt" in two["files"]


def test_what_python_itself_does_leaves_no_note(root: pathlib.Path, library: str) -> None:
    for name in ("old", "gone", "from"):
        (root / "notes" / name).write_text("old")
    work = """
        import os, subprocess
        subprocess.run(["true"], check=True)
        os.lstat("notes/one.txt")
        open("notes/new", "w").close()
        os.lstat("notes/old")
        open("notes/old", "a").close()
        open("notes/one.txt", "w").close()
        os.remove("notes/gone")
        os.rename("notes/from", "notes/to")
        os.mkdir("notes/made")
        for fails in (lambda: open("notes/to", "x"), lambda: os.remove("no"), lambda: os.mkdir("notes")):
            try:
                fails()
            except OSError:
                pass
    """
    (record,), raw = do(root, library, work)
    assert [line for line in raw[-1] if str(root) in line] == []
    assert record["files"] == []


def test_an_installed_library_leaves_no_note(root: pathlib.Path, library: str) -> None:
    """Which are installed is asked of the interpreter, and not read again for each stage."""
    own = compiled(root.parent, OWN_CALLS.replace("syscall", "nop"), "-shared", "-fPIC")
    _, raw = do(
        root, library, f"import ctypes; ctypes.CDLL('libresolv.so.2'); ctypes.CDLL({own!r})"
    )
    assert [line for line in raw[-1] if line[0] == "r" and ".so" in line or own in line] == [
        "r" + own
    ]


def test_a_program(stages: Stages) -> None:
    (one,) = stages("import subprocess; subprocess.run(['cat', 'words.txt'], check=True)")
    assert one["files"] == ["words.txt"]
    assert one["programs"] == [shutil.which("cat")]
    assert one["searched"] == ["cat"]
    assert "PATH" not in one["variables"]
    assert one["links"] == []
    assert one["missed"] + one["unheard"] == []


@pytest.mark.parametrize(
    "starts",
    [
        "import os; os.system('cat words.txt; ls notes; test -e maybe.txt || true')",
        "import os; os.popen('cat words.txt; ls notes; test -e maybe.txt || true').read()",
        """
        import subprocess
        line = 'cat words.txt; ls notes; test -e maybe.txt || true'
        subprocess.run(['sh', '-c', line], env={})
        """,
        """
        import subprocess, sys
        line = 'import os; open("words.txt"); os.listdir("notes"); os.path.exists("maybe.txt")'
        subprocess.run([sys.executable, '-c', line], env={}, check=True)
        """,
    ],
)
def test_what_a_program_and_those_that_it_starts_use(stages: Stages, starts: str) -> None:
    (one,) = stages(starts)
    assert "words.txt" in one["files"]
    assert "notes" in one["dirs"]
    assert "maybe.txt" in one["links"]
    assert one["missed"] + one["unheard"] == []


@pytest.mark.parametrize(("lists", "said"), [("", []), ("subprocess.run(['ls', 'notes'])", ["notes"])])
def test_the_names_that_a_program_had_are_said_whenever_it_had_them(
    lists: str, said: list[str], root: pathlib.Path, stages: Stages
) -> None:
    time.sleep(0.05)  # so that nobody changed the directory since the stage began
    (record,) = stages(
        f"""
        import os, subprocess
        os.listdir("notes")
        open("notes/own", "w").close()
        {lists}
        """,
        before="""
        begin = watch.begin
        watch.begin = lambda *given, **more: begin(*given, dirs=[root + "/notes"], **more)
        """,
    )
    assert record["own_lists"] == said


def test_a_program_that_lists_a_directory_above_the_project(
    root: pathlib.Path, stages: Stages
) -> None:
    (root.parent / "beside").mkdir()
    program, above, stage = stages(
        "import subprocess; subprocess.run(['ls', '..', '/', '../beside', '.'], check=True)",
        "import subprocess; subprocess.run(['ls', '..'], check=True)",
        "import os; os.listdir('..')",
    )
    assert program["dirs"] == sorted([".", str(root.parent / "beside")])
    assert above["dirs"] == []
    for name in ("node_modules", "package.json", "tsconfig.json", "jsconfig.json"):
        assert {f"/{name}", str(root.parent / name)} <= {*program["files"]}
        assert str(root.parent / name) in above["files"] and name not in above["files"]
    assert _stage._ABOVE in program["missed"] and _stage._ABOVE in above["missed"]
    assert stage["dirs"] == [str(root.parent)]
    assert stage["files"] == [] and _stage._ABOVE not in stage["missed"]


@pytest.mark.parametrize(
    "code",
    [
        "import os; os.listdir('..')",
        "import os; list(os.scandir('..'))",
        "import glob; glob.glob('../*')",
        "import os; next(os.walk('..'))",
    ],
    ids=["listdir", "scandir", "glob", "walk"],
)
def test_a_started_python_whose_own_code_lists_a_directory_above_the_project(
    root: pathlib.Path, stages: Stages, code: str
) -> None:
    """A Python that the stage starts asks for that listing as deliberately as the stage's own
    Python does, so the listing is compared, above the project too; a program that walks up and
    lists each directory on its way (`ls ..`, as bun does) stays named, with its four names. What
    such a Python lists as it starts (`site`, its imports) still adds nothing."""
    nothing, started, walks_up = stages(
        "import subprocess, sys; subprocess.run([sys.executable, '-c', 'pass'], check=True)",
        f"import subprocess, sys; subprocess.run([sys.executable, '-c', {code!r}], check=True)",
        "import subprocess; subprocess.run(['ls', '..'], check=True)",
    )
    assert started["dirs"] == [str(root.parent)]
    assert started["files"] == [] and _stage._ABOVE not in started["missed"]
    assert walks_up["dirs"] == []
    assert _stage._ABOVE in walks_up["missed"]
    assert (nothing["dirs"], nothing["files"], nothing["missed"]) == ([], [], [])


def test_a_file_that_a_program_changes(root: pathlib.Path, stages: Stages) -> None:
    (one,) = stages(
        "import os; os.system('cat words.txt; echo new >> words.txt; echo x > made.txt; cat made.txt')"
    )
    assert one["left"] == ["made.txt", "words.txt"]
    assert one["files"] == []


def test_a_file_that_a_program_puts_in_its_place(root: pathlib.Path, stages: Stages) -> None:
    (one,) = stages("import os; os.system('cat words.txt; echo new > .new; mv .new words.txt')")
    assert one["left"] == ["words.txt"]
    assert one["files"] == []


PUTS = {
    "a shell": """
        import subprocess
        line = "echo $$ > notes/tmp; mv notes/tmp notes/own.txt; ls notes; test -e notes/no"
        subprocess.run(["sh", "-c", line], capture_output=True)
        """,
    "a shell that lists first": """
        import subprocess
        line = "ls notes; test -e notes/no; echo $$ > notes/tmp; cp notes/tmp notes/own.txt; rm notes/tmp"
        subprocess.run(["sh", "-c", line], capture_output=True)
        """,
    "a shell that removes it first": """
        import subprocess
        line = "rm -f notes/own.txt; ls notes; test -e notes/no; echo $$ > notes/own.txt"
        subprocess.run(["sh", "-c", line], capture_output=True)
        """,
    "the stage after a program": """
        import os, subprocess
        subprocess.run(["touch", "notes/own.txt"])
        os.listdir("notes"), os.path.exists("notes/no")
        open("notes/own.txt", "w").write("own")
        """,
    "a forked process": """
        import multiprocessing, os
        def work():
            open("notes/own.txt", "w").write("own")
            os.listdir("notes"), os.path.exists("notes/no")
        child = multiprocessing.get_context("fork").Process(target=work)
        child.start(); child.join()
        """,
}


@pytest.mark.parametrize("way", PUTS)
def test_a_directory_where_a_program_puts_its_file_is_as_it_saw_it(
    way: str, root: pathlib.Path, stages: Stages
) -> None:
    """In its first run, and in a later one, which finds the file that it put there before: that
    is a name in the list for the ways that list before they write."""
    for is_later in (False, True):
        os.utime(root / "notes", (1, 1))
        (one,) = stages(PUTS[way])
        is_listed = is_later and way in ("a shell that lists first", "the stage after a program")
        assert one["dirs"] == ["notes"]
        assert one["made_in"] == ({} if is_listed else {"notes": ["own.txt"]})
        assert (one["files"], one["links"]) == ([], ["notes/no"])
        assert one["left"] == [path for path in one["got"] if path == "notes/own.txt"]
        # The names that a list gave are said where the directory changed after that.
        is_known = way == "the stage after a program" and not is_later
        assert one["as_of"].keys() == ({"notes/no"} if is_known else {"notes", "notes/no"})
        assert one["found_in"].keys() == ({"notes"} if is_known else set())
        assert one["missed"] + one["unheard"] == []


@pytest.mark.parametrize("is_first", [False, True], ids=["after", "before"])
@pytest.mark.parametrize("change", ["touch notes/other", "rm notes/one.txt"])
def test_a_directory_that_somebody_else_changes_beside_a_program_is_not(
    change: str, is_first: bool, root: pathlib.Path, stages: Stages
) -> None:
    """Nor where it was changed before the stage started its first program."""
    other = f"""
        import subprocess, sys
        line = "read go; {change}; echo done"
        pipe = subprocess.PIPE
        sys.other = subprocess.Popen(["sh", "-c", line], stdin=pipe, stdout=pipe)
        """
    lines = [
        """subprocess.run(["sh", "-c", "echo own > notes/own.txt; ls notes"], capture_output=True)""",
        r"""assert sys.other.communicate(b"go\n")[0] == b"done\n"; time.sleep(0.1)""",
    ]
    text = "\n".join(["import subprocess, sys, time", *(reversed(lines) if is_first else lines)])
    os.utime(root / "notes", (1, 1))
    (one,) = stages(text, before=other)
    assert one["dirs"] == one["wrote_in"] == ["notes"]
    assert one["as_of"] == {}


def test_a_directory_that_somebody_else_changes_before_the_first_program_is_not(
    root: pathlib.Path, stages: Stages
) -> None:
    """The names count from the begin of the stage, not from its first program: that one starts here
    longer after the change than the time of a file can be off."""
    other = """
        import subprocess, sys
        pipe = subprocess.PIPE
        line = "read go; touch notes/other; echo done"
        sys.other = subprocess.Popen(["sh", "-c", line], stdin=pipe, stdout=pipe)
        """
    text = """
        import subprocess, sys, time
        assert sys.other.communicate(b"go\\n")[0] == b"done\\n"
        time.sleep(0.1)
        subprocess.run(["sh", "-c", "echo own > notes/own.txt; ls notes"], capture_output=True)
        """
    os.utime(root / "notes", (1, 1))
    (one,) = stages(text, before=other)
    assert one["dirs"] == one["wrote_in"] == ["notes"]
    assert one["as_of"] == {}


def test_a_variable_that_a_program_asks_for(root: pathlib.Path, stages: Stages) -> None:
    asks = compiled(
        root.parent, '#include <stdlib.h>\nint main(void) { return getenv("LEVEL") == 0; }\n'
    )
    (one,) = stages(f"import subprocess; subprocess.run([{asks!r}], check=True)", LEVEL="1")
    assert "LEVEL" in one["variables"]


@pytest.mark.parametrize(
    "starts",
    [
        """
        import os
        child = os.fork()
        if not child:
            open('words.txt').read(); os.listdir('notes'); os.environ['LEVEL']
            os._exit(0)
        os.waitpid(child, 0)
        """,
        """
        import multiprocessing, os
        def work():
            open('words.txt').read(); os.listdir('notes'); os.environ['LEVEL']
        child = multiprocessing.get_context('fork').Process(target=work)
        child.start(); child.join()
        """,
    ],
)
def test_what_a_forked_process_uses(stages: Stages, starts: str) -> None:
    (one,) = stages(starts, LEVEL="1")
    assert one["files"] == ["words.txt"]
    assert one["dirs"] == ["notes"]
    assert "LEVEL" in one["variables"]


FORKS = """
    import ctypes, os, signal
    child = os.fork()
    if not child:
        {}
        os.kill(os.getpid(), signal.SIGKILL)
    os.waitpid(child, 0)
"""


def test_what_a_forked_process_used_before_it_was_killed(stages: Stages) -> None:
    (one,) = stages(FORKS.format("open('words.txt').read()"))
    assert (one["files"], one["unheard"]) == (["words.txt"], [])


def test_a_forked_process_that_says_nothing_is_named(root: pathlib.Path, library: str) -> None:
    dies = """
        from incremental_watch import _stage
        text = "def dies(*_): os._exit(9)"
        exec(compile(text, _stage.__file__, "exec"), vars(_stage))  # not the project's own code
        _stage._Forked.is_here = _stage.dies
    """
    starts = "import subprocess; subprocess.run(['cat', 'words.txt'], check=True)"
    ((one, after), _) = do(root, library, FORKS.format(""), starts, before=dies)
    said = "nobody watched what a process that it forked used: it did not say that it can be heard"
    assert (one["unheard"], after["unheard"]) == ([said], [])


def test_what_runs_first_in_a_forked_process_does_not_hide_that_python_knows_of_it(
    root: pathlib.Path, library: str
) -> None:
    asks = "import os; os.register_at_fork(after_in_child=lambda: open('words.txt').close())"
    ((one,), _) = do(root, library, FORKS.format("pass"), before=asks)
    assert (of_project(one), one["unheard"]) == (["words.txt"], [])


@pytest.mark.parametrize("does", ["open('words.txt')", "os.fork() or open('words.txt')"])
def test_what_a_host_does_first_in_a_forked_process_does_not_hide_that_python_knows_of_it(
    root: pathlib.Path, library: str, does: str
) -> None:
    """A host can have its own handlers for a fork, which run before the one of `install`."""
    first = root.parent / "first"
    first.mkdir()
    does_first = "import os, sys; os.register_at_fork(after_in_child=lambda: sys.audit('host'))\n"
    (first / "sitecustomize.py").write_text(does_first)
    ((one,), _) = do(root, library, FORKS.format(does), PYTHONPATH=f"{first}:{CRATE}")
    assert (of_project(one), one["unheard"]) == (["words.txt"], [])


def test_c_code_that_a_forked_process_loads_is_heard(reader: str, stages: Stages) -> None:
    (one,) = stages(FORKS.format(f"ctypes.CDLL({reader!r}).read_it(b'words.txt')"))
    assert (of_project(one), one["unheard"]) == (["words.txt"], [])


def test_c_code_of_the_stage_and_of_its_fork_is_named_once(
    root: pathlib.Path, stages: Stages
) -> None:
    made = compiled(root.parent, OWN_CALLS, "-shared", "-fPIC")
    loads = f"ctypes.CDLL({made!r}).look(b'words.txt')"
    (one,) = stages(f"import ctypes; {loads}\n" + textwrap.dedent(FORKS).format(loads))
    assert one["unheard"] == [_library.OWN_CALLS.format(made)]


def test_a_fork_that_c_code_makes_is_not_silent(stages: Stages) -> None:
    (one,) = stages("""
        import ctypes, os
        child = ctypes.CDLL(None).fork()
        if not child:
            open('words.txt').read()
            os._exit(0)
        os.waitpid(child, 0)
    """)
    assert one["unheard"] == [
        "nobody watched what a process that C code forked used: Python there does not know of it"
    ]


def test_a_fork_of_c_code_that_runs_no_python_is_heard(root: pathlib.Path, stages: Stages) -> None:
    text = """
        #include <stdio.h>
        #include <sys/wait.h>
        #include <unistd.h>
        void in_a_fork(const char *path) {
            pid_t child = fork();
            if (!child) fopen(path, "r"), _exit(0);
            waitpid(child, NULL, 0);
        }
    """
    made = compiled(root.parent, text, "-shared", "-fPIC")
    (one,) = stages(f"import ctypes; ctypes.CDLL({made!r}).in_a_fork(b'words.txt')")
    assert (of_project(one), one["unheard"]) == (["words.txt"], [])


LOOKS_FOR = {
    "a fork": """
        import multiprocessing, sys
        from importlib.util import find_spec
        sys.path.insert(0, "notes")
        with multiprocessing.get_context("fork").Pool(1) as pool:
            pool.map(find_spec, ["plugin"])
        """,
    "a python": """
        import subprocess, sys
        line = "import sys; from importlib.util import find_spec; find_spec('plugin')"
        subprocess.run([sys.executable, "-c", line], env={"PYTHONPATH": "notes"}, check=True)
        """,
}


@pytest.mark.parametrize("is_there", [False, True])
@pytest.mark.parametrize("way", LOOKS_FOR)
def test_a_module_that_a_started_process_looks_for(
    way: str, is_there: bool, root: pathlib.Path, stages: Stages
) -> None:
    """The process saw the names in the directory, so it knows that none is that of the module."""
    if is_there:
        (root / "notes/plugin.py").write_text("")
    (one,) = stages(LOOKS_FOR[way])
    assert "notes/plugin" in one["links"]
    assert one["got"].get("notes/plugin", "not known") == ("not known" if is_there else None)


def test_a_program_that_follows_a_link_to_nothing(root: pathlib.Path, stages: Stages) -> None:
    (root / "led").symlink_to("maybe")
    time.sleep(0.03)  # whoever sees the link knows that it is older
    (one,) = stages("import subprocess; subprocess.run(['test', '-e', 'led'])")
    assert (one["links"], one["got"]) == (["led", "maybe"], {"led": "nowhere", "maybe": None})


def test_what_a_forked_process_removes_and_looks_for(stages: Stages) -> None:
    (one,) = stages("""
        import os
        child = os.fork()
        if not child:
            open('words.txt').read(); os.remove('words.txt')
            try:
                import plugin
            except ImportError:
                os._exit(0)
        os.waitpid(child, 0)
    """)
    assert one["left"] == ["words.txt"] and one["files"] == []
    assert "plugin.py" in one["links"]


def test_each_stage_has_its_own_record(stages: Stages) -> None:
    one, two, three = stages(
        "import os; os.system('cat words.txt')", "1", "import os; os.system('cat notes/one.txt')"
    )
    assert one["files"] == ["words.txt"]
    assert two["files"] == two["links"] == two["searched"] == []
    assert three["files"] == ["notes/one.txt"]


FILES = {
    "level.sh": "echo $LEVEL",
    "reads.sh": ". ./level.sh",
    "starts.sh": "sh level.sh",
    "level.py": "import os; os.environ.get('LEVEL')",
    "tool.py": "import level",
    "word.sh": "trap 'echo LEVEL' TERM",
    "lib/site-packages/level.sh": "echo $LEVEL",
}
SH, PY = "import subprocess, sys; subprocess.run(['sh', {}]{})", "import subprocess, sys; {}"


@pytest.mark.parametrize(
    ("stage", "is_named"),
    [
        (SH.format("'reads.sh'", ""), True),
        (SH.format("'starts.sh'", ""), True),
        (PY.format("subprocess.run([sys.executable, '-m', 'tool'])"), True),
        (SH.format("'word.sh'", ""), False),
        (SH.format("'-c', '. lib/site-packages/level.sh'", ""), False),
        (SH.format("'reads.sh'", ", env={'PATH': '/bin', 'LEVEL': '2'}"), False),
        ("import os; os.environ['LEVEL'] = '2'; os.system('. ./level.sh')", False),
        ("import os; os.environ['LEVEL'] = '2'; os.system('echo $LEVEL')", False),
        (SH.format("'reads.sh'", ", env={'LEVEL': '2'}") + "; import os; os.system('true')", True),
    ],
)
def test_a_variable_counts_that_a_file_of_the_project_asks_for(
    stage: str, is_named: bool, root: pathlib.Path, stages: Stages
) -> None:
    """Of a started program, that file is known, and not what the program took."""
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text + "\n")
    (record,) = stages(stage, LEVEL="1")
    assert record["named"] == ["LEVEL"] * is_named


@pytest.mark.parametrize(
    ("place", "start", "is_of_project"),
    [
        ("", "subprocess.run(['./made'])", True),
        ("lib/site-packages", "subprocess.run(['lib/site-packages/made'])", False),
        ("..", "subprocess.run(['../made'])", False),
        ("", "subprocess.run(['./made'], env={'LEVEL': '2'})", False),
        ("", "ctypes.CDLL('./made').level()", True),
        ("", "subprocess.run([sys.executable, '-c', CALLS])", True),
    ],
)
def test_a_variable_counts_that_compiled_code_of_the_project_asks_for(
    place: str, start: str, is_of_project: bool, root: pathlib.Path, stages: Stages
) -> None:
    """Who asked is known by where the code lies that called the C library."""
    (root / place).mkdir(parents=True, exist_ok=True)
    flags = ["-shared", "-fPIC"] if "level()" in start or "CALLS" in start else []
    text = "#include <stdlib.h>\nint level(void) { return getenv(\"LEVEL\") != 0; }\n"
    compiled(root / place, text + "int main(void) { return !level(); }\n", *flags)
    calls = "import ctypes; ctypes.CDLL('./made').level()"
    (record,) = stages(f"import ctypes, subprocess, sys; CALLS = {calls!r}; {start}", LEVEL="1")
    assert record["of_project"] == ["LEVEL"] * is_of_project
    assert "LEVEL" in record["variables"]


def test_programs_that_take_a_variable_by_themselves_are_named(stages: Stages) -> None:
    script, child = stages(
        "import subprocess; subprocess.run(['sh', '-c', '. ./level.sh'], check=False)",
        "import subprocess, sys; subprocess.run([sys.executable, '-m', 'level'], check=False)",
        LEVEL="1",
    )
    assert "LEVEL" not in script["variables"] + child["variables"]
    assert _explain.OF_PROGRAMS.format("sh") in watch.explain(script)
    names = {os.path.basename(path) for path in child["programs"]}
    assert all(name.startswith("python") for name in names)
    assert _explain.OF_PROGRAMS.format(", ".join(sorted(names))) in watch.explain(child)


def test_what_a_module_keeps_of_a_program_counts_for_a_later_stage(
    root: pathlib.Path, stages: Stages
) -> None:
    (root / "tables.py").write_text("text = None")
    keep = "import subprocess, tables; tables.text = subprocess.check_output(['cat', 'words.txt'])"
    _, two = stages(keep, "import tables; tables.text", before="import tables")
    assert two["files"] == two["earlier"] == ["words.txt"]


def test_a_program_that_is_not_linked_to_the_c_library_is_named(
    root: pathlib.Path, stages: Stages
) -> None:
    text = 'void _start(void) { __asm__("mov $60, %eax\\n xor %edi, %edi\\n syscall"); }\n'
    alone = compiled(root.parent, text, "-static", "-nostdlib", "-ffreestanding")
    (one,) = stages(f"import subprocess; subprocess.run([{alone!r}], check=True)")
    assert [line.split(": ")[0] for line in one["unheard"]] == [f"nobody watched what {alone} used"]


def test_a_library_that_calls_the_kernel_itself_is_named(
    root: pathlib.Path, stages: Stages
) -> None:
    """In each stage of the process that comes after it was loaded too."""
    made = compiled(root.parent, OWN_CALLS, "-shared", "-fPIC")
    before, *after = stages("1", f"import ctypes; ctypes.CDLL({made!r}).look(b'words.txt')", "1")
    assert before["unheard"] == []
    for one in after:
        assert "words.txt" not in one["files"]
        assert [line.split(" can use")[0] for line in one["unheard"]] == [made]


def test_a_program_that_was_not_found_is_not_named(stages: Stages) -> None:
    (one,) = stages("""
        import subprocess
        try:
            subprocess.run(['./no-such-program'])
        except FileNotFoundError:
            pass
        subprocess.run(['sh', 'no-such-script.sh'])
    """)
    assert one["missed"] + one["unheard"] == []
    assert one["files"] == ["no-such-program", "no-such-script.sh"]


def test_programs_do_not_see_the_library(root: pathlib.Path, stages: Stages) -> None:
    stages("""
        import os
        os.system("env | cut -d= -f1 > seen.txt")
        open("own.txt", "w").write(" ".join(os.environ))
    """)
    for name in ("seen.txt", "own.txt"):
        names = (root / name).read_text().split()
        assert "PATH" in names
        assert {"INCREMENTAL_WATCH", "LD_PRELOAD"}.isdisjoint(names)


def forms_of(value: str) -> dict[str, bytes]:
    """The value, and what someone can find it from by trying values."""
    texts = {"value": value.encode(), "name and value": f"LEVEL={value}".encode()}
    digests = {
        f"{kind} of the {what}": hashlib.new(kind, text, usedforsecurity=False).digest()[:8]
        for kind in ("md5", "sha1", "sha256", "sha512", "sha3_256", "blake2b", "blake2s")
        for what, text in texts.items()
    }
    for size in (8, 16, 20, 32):
        for what, text in texts.items():
            digest = hashlib.blake2b(text, digest_size=size).digest()[:8]
            digests[f"blake2b of {size} bytes of the {what}"] = digest
    for kind in b"\0bcdefgilmnprsuvwxEFNPSTX":  # as watch.c does it for a note of this kind
        for what, text in texts.items():
            seen = 1469598103934665603 ^ kind
            for byte in text:
                seen = (seen ^ byte) * 1099511628211 % (1 << 64)
            digests[f"watch.c's hash of the {what} for {chr(kind)!r}"] = seen.to_bytes(8)
    found = dict(texts)
    for name, digest in digests.items():
        found |= {name: digest, f"{name}, turned": digest[::-1]}
        found |= {f"{name}, in hex": digest.hex().encode()}
    return found | {"crc32 in hex": b"%08x" % zlib.crc32(texts["value"])}


def test_no_value_of_a_variable_is_written(root: pathlib.Path, library: str) -> None:
    copies = """
        import shutil
        before_copy = _library.Notes.read
        def copied(notes):
            shutil.copy(notes.path, f"{scratch}/{len(raw)}.copy")
            return before_copy(notes)
        _library.Notes.read = copied
    """
    asks = compiled(root.parent, '#include <stdlib.h>\nint main(void) { return !getenv("LEVEL"); }')
    records, raw = do(
        root,
        library,
        f"""
        import os, subprocess, sys
        level = os.environ["LEVEL"]
        os.environ["MORE"] = level
        subprocess.run([{asks!r}], check=True)
        subprocess.run(["sh", "-c", "echo $LEVEL"], capture_output=True)
        subprocess.run([sys.executable, "-c", "import os; os.getenv('LEVEL')"], check=True)
        subprocess.run(["env"], env={{**os.environ, "OTHER": level}}, capture_output=True)
        """,
        "import os; dict(os.environ)",
        before=copies,
        LEVEL="a value that nobody else has",
    )
    assert "LEVEL" in records[0]["of_project"] and any("vLEVEL" in notes for notes in raw)
    written = {
        str(path): path.read_bytes()
        for path in (root.parent / "scratch").rglob("*")
        if path.is_file()
    }
    assert len([name for name in written if name.endswith(".copy")]) == len(raw)
    written["the records"] = json.dumps([records, raw]).encode()
    shown = [
        (where, name)
        for name, form in forms_of("a value that nobody else has").items()
        for where, data in written.items()
        if form in data
    ]
    assert shown == []


# A library that keeps a helper, which stages ask for files. (What a module of the project keeps counts for the later stages
# anyway.) The helper reads by itself, or by a program that it starts for each file.
TOOL = """
import os, subprocess

helper = None
def start(line):
    global helper
    pipe = subprocess.PIPE
    helper = subprocess.Popen(["sh", "-c", line], stdin=pipe, stdout=pipe, text=True)
    if line.endswith("&"):
        helper.wait()
def ask(path):
    print(path, file=helper.stdin, flush=True)
    return helper.stdout.readline().strip()
def end():
    helper.stdin.close()
    assert helper.stdout.read() == ""
    helper.wait()
"""
LOOP = "while read path; do read line < $path; echo $line; done"
HELPERS = {
    "its programs, as a child": "exec xargs -n 1 cat",
    "its programs, left behind": "exec 3<&0; xargs -n 1 cat <&3 &",
    "itself, as a child": LOOP + "; exit",
    "itself, left behind": f"exec 3<&0; ({LOOP}) <&3 &",
}


@pytest.fixture
def tool(root: pathlib.Path) -> Callable[..., list[watch.Record]]:
    for name in ("words.txt", "notes/one.txt"):
        (root / name).write_text(name + "\n")
    return lambda library, *texts, before="", inside=(): do(
        root,
        library,
        *texts,
        inside=inside,
        before=f"import types; sys.modules['tool'] = tool = types.ModuleType('tool'); exec({TOOL!r}, vars(tool))\n"
        + textwrap.dedent(before),
    )[0]


OVERLAY = """
mkdir layers scratch && mount -t tmpfs none layers && mkdir layers/lower layers/upper layers/work &&
mount -t overlay none -o lowerdir=layers/lower,upperdir=layers/upper,workdir=layers/work scratch && cd "$0" && exec "$@"
"""


@pytest.fixture(params=["this disk", "an overlay"])
def scratch_on(request: pytest.FixtureRequest, root: pathlib.Path) -> list[str]:
    """The words before a command that give it the scratch directory there."""
    if request.param == "this disk":
        return []
    words = ["unshare", "-Urm", "sh", "-c", f"cd {shlex.quote(str(root.parent))} && {OVERLAY}", str(root)]
    if subprocess.run([*words, "true"], capture_output=True).returncode:
        pytest.skip("no user namespace here to mount an overlay in")
    shutil.rmtree(root.parent / "layers"), shutil.rmtree(root.parent / "scratch")
    return words


@pytest.mark.parametrize("line", HELPERS.values(), ids=HELPERS)
def test_what_a_process_that_an_earlier_stage_left_reads_counts_for_the_stage_that_asks_it(
    library: str, line: str, scratch_on: list[str], tool: Callable[..., list[watch.Record]]
) -> None:
    ask = "import tool; assert tool.ask({0!r}) == {0!r}"
    first, second, third, last = tool(
        library,
        f"import tool; tool.start({line!r}); "
        + ask.format("notes/one.txt").removeprefix("import tool; "),
        ask.format("words.txt"),
        ask.format("notes/one.txt"),
        "1",
        inside=scratch_on,
    )
    assert (first["files"], second["files"]) == (["notes/one.txt"], ["words.txt"])
    assert "notes/one.txt" in third["files"], (
        "it was read for the first stage, and again for this one"
    )
    assert "notes/one.txt" not in last["files"]
    goes_on = _stage._GOES_ON.partition("{")[0]
    assert [
        what for one in (first, second, third, last) for what in one["unheard"] if goes_on in what
    ] == []


def test_what_a_process_reads_between_two_stages_counts_for_the_next_one(
    library: str, tool: Callable[..., list[watch.Record]]
) -> None:
    before = """
    begin = watch.begin
    def asks_before_it_begins(*given, **more):
        if tool.helper:
            assert tool.ask("words.txt") == "words.txt"
        begin(*given, **more)
    watch.begin = asks_before_it_begins
    """
    first, second = tool(
        library, f"import tool; tool.start({LOOP!r}); tool.ask('notes/one.txt')", "1", before=before
    )
    assert (first["files"], second["files"]) == (["notes/one.txt"], ["words.txt"])
    assert first["began"] < second["as_of"]["words.txt"] < second["began"]


SLOW_TO_SAY = """
import time
from incremental_watch import _stage
says = _stage._Forked.is_here
_stage._Forked.is_here = lambda self, number: (time.sleep(0.5), says(self, number))
"""


@pytest.mark.parametrize("way", ["as a child", "left behind", "as a child that is slow to say that it is there"])
def test_what_a_forked_process_reads_after_its_stage_counts_for_the_next_one(
    library: str, way: str, scratch_on: list[str], tool: Callable[..., list[watch.Record]]
) -> None:
    forks = f"""
    import os, tool
    (asked, ask), (answered, answer) = os.pipe(), os.pipe()
    if os.fork() == 0:
        if {way == "left behind"} and os.fork():
            os._exit(0)
        os.read(asked, 1)
        os.write(answer, open("words.txt", "rb").read())
        os._exit(0)
    if {way == "left behind"}:
        os.wait()
    tool.helper = ask, answered
    """
    asks = "import os, tool; os.write(tool.helper[0], b'x'); assert os.read(tool.helper[1], 99) == b'words.txt\\n'"
    first, second = tool(library, forks, asks, before=SLOW_TO_SAY if "slow" in way else "", inside=scratch_on)
    assert (first["files"], second["files"]) == ([], ["words.txt"])
    assert second["missed"] == []


def test_a_stage_that_forks_beside_a_process_that_goes_on_is_heard_in_full(
    library: str, tool: Callable[..., list[watch.Record]]
) -> None:
    forks = "import os; os.fork() or os._exit(len(open('words.txt').read()) and 0); os.wait()"
    line = HELPERS["itself, left behind"]
    first, second = tool(library, f"import tool; tool.start({line!r})", forks)
    assert second["files"] == ["words.txt"]
    assert second["unheard"] == []


def test_a_program_that_nobody_hears_is_said_for_each_stage_beside_it(
    root: pathlib.Path, library: str, tool: Callable[..., list[watch.Record]]
) -> None:
    text = """
    static long call(long n, long a, long b, long c) {
        long answer;
        __asm__ volatile("syscall" : "=a"(answer) : "a"(n), "D"(a), "S"(b), "d"(c) : "rcx", "r11", "memory");
        return answer;
    }
    void _start(void) { char one; while (call(0, 0, (long)&one, 1) == 1) call(1, 1, (long)&one, 1); call(60, 0, 0, 0); }
    """
    alone = compiled(root.parent, text, "-static", "-nostdlib", "-ffreestanding")
    starts = f"import tool; tool.start('exec 3<&0; {alone} <&3 &'); assert tool.ask('a') == 'a'"
    ends = "import tool; tool.ask('b'); tool.end()"
    first, second, third = tool(library, starts, ends, "1")
    said = _stage._GOES_ON.format(alone)
    assert [said in one["unheard"] for one in (first, second, third)] == [False, True, False]
    assert not any(said in one["missed"] for one in (first, second, third))


COUNTS = "import os; print(len([one for one in os.listdir(%r) if one.endswith('.notes')]), file=open('there', 'a'))"
# The overlay is in a user namespace of its own. No process outside of it says there what it has, and none was started by a stage.
ALONE_THERE = """
from incremental_watch import _stage
_stage._can_be_of_a_stage = lambda process: False
"""
# On an overlay each process is asked who has the notes, but only once so many stayed: here after each stage.
ASKS_EACH_TIME = ALONE_THERE + """
finds = _stage._find_writers
def _find_writers():
    _stage._most_notes = 1
    finds()
_stage._find_writers = _find_writers
"""


def test_the_notes_go_once_nobody_can_write_into_them(
    root: pathlib.Path, library: str, scratch_on: list[str], tool: Callable[..., list[watch.Record]]
) -> None:
    lists = COUNTS % str(root.parent / "scratch")
    line = HELPERS["itself, left behind"]
    soon = "import time; time.sleep(0.3)"  # the kernel lets go of what an ended process had a moment after its pipes
    texts = (f"import tool; tool.start({line!r}); {lists}", lists, f"import tool; {lists}; tool.end()", soon, lists)
    tool(library, *texts, before=ASKS_EACH_TIME, inside=scratch_on)
    assert (root / "there").read_text().split() == ["1", "2", "2", "1"]


def test_no_notes_stay_behind(
    root: pathlib.Path, library: str, scratch_on: list[str], tool: Callable[..., list[watch.Record]]
) -> None:
    starts = "import os; os.system('cat words.txt')"
    tool(library, starts, "1", COUNTS % str(root.parent / "scratch"), before=ASKS_EACH_TIME, inside=scratch_on)
    assert (root / "there").read_text() == "1\n"


def test_the_notes_of_many_stages_do_not_add_up_and_who_has_some_is_heard_after_them(
    root: pathlib.Path, library: str, scratch_on: list[str], tool: Callable[..., list[watch.Record]]
) -> None:
    """The process that the first stage leaves notes nothing for a long time."""
    starts = f"import os, tool; os.system('cat notes/one.txt'); {COUNTS % str(root.parent / 'scratch')}"
    first = f"import tool; tool.start({HELPERS['itself, left behind']!r})"
    asks = "import tool; assert tool.ask('words.txt') == 'words.txt'; tool.end()"
    *_, last = tool(library, first, *[starts] * 40, asks, before=ALONE_THERE, inside=scratch_on)
    assert last["files"] == ["words.txt"]
    assert max(map(int, (root / "there").read_text().split())) <= _stage._MANY_NOTES + 2


def test_where_nobody_may_see_what_a_later_process_has_the_notes_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    left = [_library.Notes(f"/nowhere/{n}.notes") for n in range(_stage._MANY_NOTES)]
    for one in left:
        one.goes_on = one._has_others = True
    monkeypatch.setitem(_library._knows_mapped, "/nowhere", False)
    monkeypatch.setattr(_stage, "_left", left)
    monkeypatch.setattr(_stage, "_most_notes", _stage._MANY_NOTES)
    real = builtins.open

    def refuses(path: str, *given: Any) -> Any:
        if str(path).endswith("/maps"):
            raise PermissionError(path)
        return real(path, *given)

    monkeypatch.setattr(builtins, "open", refuses)
    monkeypatch.setattr(_stage, "_can_be_of_a_stage", lambda process: True)
    _stage._find_writers()
    assert all(one._has_others for one in left)
    assert _stage._most_notes == 2 * _stage._MANY_NOTES
    monkeypatch.setattr(_stage, "_most_notes", _stage._MANY_NOTES)
    monkeypatch.setattr(_stage, "_can_be_of_a_stage", lambda process: False)
    _stage._find_writers()
    assert not any(one._has_others for one in left), "the others can be none that a stage started"


def test_which_process_can_be_one_that_a_stage_started(monkeypatch: pytest.MonkeyPatch) -> None:
    can_be = _stage._can_be_of_a_stage
    later = subprocess.Popen(["sleep", "60"])
    try:
        assert can_be(str(later.pid))
        with monkeypatch.context() as patch:  # a parent can have begun in the same moment
            patch.setattr(_stage, "_state", lambda process: ("S", "1", "5" if process == "1" else "6"))
            assert not can_be("1"), "it was there before"
        user = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: user + 1)
        assert not can_be(str(later.pid)), "another user's"
        monkeypatch.setattr(os, "getuid", lambda: 0)
        assert can_be(str(later.pid)), "root can start one for anybody"
    finally:
        later.kill()
        later.wait()
    assert not can_be(str(later.pid)), "it is over"


LOOKS_BY_C = "import ctypes; ctypes.CDLL(None).access(b'{}', 0)"


@pytest.mark.parametrize(
    ("line", "asks"),
    [
        ("import sqlite3; sqlite3.connect('file:words.txt?mode=ro', uri=True)", {"file": "words.txt"}),
        ("import os; [entry.stat() for entry in os.scandir('notes')]", {"file": "notes/one.txt"}),
        *((LOOKS_BY_C.format(path), {"link": path}) for path in ("words.txt", "notes", "led", "nothing")),
    ],
)
def test_what_python_does_not_announce_in_the_load(
    line: str, asks: dict[str, str], root: pathlib.Path, library: str
) -> None:
    (root / "led").symlink_to("nowhere")
    (root / "project.py").write_text(line)
    host = root.parent / "host.py"
    host.write_text(
        textwrap.dedent("""
            import json, os, sys, incremental_watch as watch
            sys.path.insert(0, os.getcwd())
            watch.load_begins(os.getcwd(), until=__file__, library=sys.argv[1], scratch=sys.argv[2])
            import project
            watch.load_is_over()
            print(json.dumps([watch.questions()[0], watch.load_missed()]))
        """)
    )
    given = {**os.environ, "PYTHONPATH": str(CRATE), "PYTHONDONTWRITEBYTECODE": "1"}
    given.pop("LD_PRELOAD", None)
    done = subprocess.run(
        [sys.executable, str(host), library, str(root.parent / "scratch")],
        cwd=root,
        env=given,
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    asked, missed = json.loads(done.stdout)
    assert asks in asked
    assert missed == []


MANY = {  # a line of a stage, and how many of the 150 files and the link that it looks at stay in the record
    "all that it lists": ("run('find many -size +100')", ["led"]),
    "one that is not there": ("run('ls many; stat many/* many/none')", ["led", "none"]),
    "a right that it asks for": ("run('ls many; stat many/*; test -x many/5')", ["5", "led"]),
    "a new name": ("run('ls many; stat many/*; touch many/new')", None),
    "no list": ("run(' many/'.join(['stat', 'led', *map(str, range(150))]))", None),
    "a list of the stage's own": ("os.listdir('many'); run('stat many/*')", None),
}


@pytest.mark.parametrize("case", MANY)
def test_a_look_that_a_list_answers_is_forgotten_and_the_record_stays_the_same(
    case: str, root: pathlib.Path, library: str
) -> None:
    """Each look costs time until the record leaves it out."""
    line, left = MANY[case]
    text = f"""
        import os, subprocess
        def run(line):
            subprocess.run(["sh", "-c", line], stdout=-3, stderr=-3)
        {line}
    """
    counts = """
        import incremental_watch._stage as s
        def record(seen, outs, real=s._record):
            looks.append(sorted(path.rpartition("/")[2] for path in seen.links if "many/" in path))
            return real(seen, outs) | {"looks": looks[-1]}
        looks, s._record = [], record
    """
    found = list[list[dict[str, Any]]]()
    for more in ("", "s._MANY = 10**9\n"):
        shutil.rmtree(root / "many", ignore_errors=True)
        (root / "many").mkdir()
        for number in range(150):
            (root / f"many/{number}").touch()
        (root / "many/led").symlink_to("5")
        time.sleep(0.05)
        records, _ = do(root, library, text, text, before=textwrap.dedent(counts) + more)
        found.append(cast("list[dict[str, Any]]", records))
    # The words for what another stage in the same process used name fewer of these.
    times = {"looks", "began", "ended", "as_of", "missed", "earlier_missed", "earlier_unseen"}
    for short, whole in zip(*found, strict=True):
        assert {k: v for k, v in short.items() if k not in times and v != whole[k]} == {}
    assert len(found[1][0]["looks"]) >= 150
    assert found[0][0]["looks"] == (found[1][0]["looks"] if left is None else left)


@pytest.mark.parametrize("is_left", [True, False])
def test_a_look_that_an_earlier_stage_made_too_is_said_to_be_of_both(
    is_left: bool, root: pathlib.Path, stages: Stages
) -> None:
    (root / "many").mkdir()
    for number in range(150):
        (root / f"many/{number}").touch()
    (root / "kept.py").write_text("text = None\n")
    if is_left:
        makes = "import kept; kept.text = open('words.txt').read()"
        asks = "import kept; kept.text"
    else:
        makes = asks = "import subprocess"
    looks = "import subprocess; subprocess.run(['sh', '-c', {!r}], stdout=-3)"
    first, second = stages(
        f"{looks.format('stat many/5')}\n{makes}",
        f"{asks}\n{looks.format('ls many; stat many/*')}",
    )
    assert "many/5" in first["links"]
    assert ("words.txt" in second["earlier"]) is is_left
    assert "many/5" not in second["earlier"]
    assert not any("many/5" in said for said in second["earlier_missed"])


def test_names_that_a_program_found_beside_its_own_are_those_of_now(
    root: pathlib.Path, stages: Stages
) -> None:
    """Else nobody knows when the look was right, and the stage starts again for nothing."""
    (root / "data/folder").mkdir(parents=True)
    (root / "data/file").touch()
    (root / "data/led").symlink_to("file")
    os.utime(root / "data", (1, 1))
    (one,) = stages("""
        import os, subprocess
        os.path.exists("data/maybe")
        subprocess.run(["touch", "data/own"], check=True)
    """)
    assert "data/maybe" in one["as_of"]


@pytest.mark.parametrize("kind", ["directory", "file"])
def test_what_a_program_found_that_somebody_made_while_the_stage_ran(
    kind: str, root: pathlib.Path, stages: Stages
) -> None:
    """As a directory that several stages make for themselves with `mkdir -p`. It is known what was
    there, so nobody has to ask when it came."""
    makes = "os.mkdir('out')" if kind == "directory" else "open('out', 'w').close()"
    script = "mkdir -p out/own" if kind == "directory" else "[ -e out ]"
    for name in ("begun", "made"):
        os.mkfifo(root.parent / name)
    waits = f"import os; open('../begun').read(); {makes}; open('../made', 'w').close()"
    with subprocess.Popen([sys.executable, "-c", waits], cwd=root):
        (one,) = stages(f"""
            import subprocess
            open("../begun", "w").close()
            open("../made").read()
            subprocess.run(["sh", "-c", "{script}"], check=True)
        """)
    assert one["got"]["out"] == kind


def test_a_database_that_a_stage_holds_stays_locked(stages: Stages, root: pathlib.Path) -> None:
    """A process loses its locks on a file as soon as it closes the file anywhere. So nobody opens
    in this process what a stage found, neither while it runs nor when it is over."""
    tries = """
        import sqlite3
        import subprocess
        import sys
        import types

        held = sys.modules.setdefault("held", types.ModuleType("held"))
        other = "import sqlite3; sqlite3.connect('found.db', timeout=0).execute('begin immediate')"

        def is_refused():
            done = subprocess.run([sys.executable, "-c", other], capture_output=True, text=True)
            assert done.returncode == 0 or "locked" in done.stderr, done.stderr
            return done.returncode != 0
    """
    first = (
        tries
        + """
        held.connection = sqlite3.connect("found.db", isolation_level=None)
        held.connection.execute("create table if not exists words (word)")
        held.connection.execute("begin immediate")
        open("words.txt").read()
        subprocess.run(["cat", "words.txt"], check=True, capture_output=True)
        assert is_refused()
    """
    )
    second = (
        tries
        + """
        assert is_refused(), "the end of the stage before this one let go of it"
        open("found.db").close()
        assert not is_refused(), "the kernel keeps it now, and this test shows nothing"
    """
    )
    one, two = stages(first, second)
    for record in (one, two):
        assert "found.db" in {*record["files"], *record["left"]}


@pytest.mark.parametrize(
    ("work", "seen"),
    [
        ("subprocess.run(['sh', '-c', 'echo x > x']); open('x').read()", ["x"]),
        ("open('x', 'w').close(); subprocess.run(['cat', 'x'])", ["x"]),
        ("subprocess.run(['sh', '-c', 'echo x > x; [ -e x ]; rm x'])", ["x"]),
        ("subprocess.run(['sh', '-c', '[ -e x ] || echo x > x'])", []),
        ("subprocess.run(['sh', '-c', 'echo x > x; ln x y; cat y'])", ["x", "y"]),
        ("import os; os.listdir(); subprocess.run(['sh', '-c', 'echo x > x'])", ["x"]),
        (FORKS.format("open('x', 'w').close(); os.link('x', 'y'); open('y').read()"), ["x", "y"]),
    ],
)
def test_where_it_looked_after_a_change_of_its_own(work: str, seen: list[str], stages: Stages):
    """Of Python and of a program nobody knows which came first: then it counts as if it did."""
    (one,) = stages("import subprocess\n" + textwrap.dedent(work))
    assert one["own_seen"] == seen


@pytest.fixture
def rights(root: pathlib.Path) -> Iterator[pathlib.Path]:
    """What nobody may write, beside what the user may."""
    for path in ("closed.txt", "open.txt", "shut/there"):
        (root / path).parent.mkdir(exist_ok=True)
        (root / path).write_text("old")
    (root / "closed.txt").chmod(0o444)
    (root / "shut").chmod(0o555)
    yield root
    (root / "shut").chmod(0o755)


ACCESS = "import ctypes; ctypes.CDLL(None).syscall"


@pytest.mark.parametrize(
    ("line", "may", "may_write"),
    [
        ("test -w closed.txt", {"closed.txt": {"write": False}}, {}),
        ("test -w open.txt", {"open.txt": {"write": True}}, {}),
        ("test -r closed.txt", {"closed.txt": {"read": True}}, {}),
        ("test -x open.txt", {"open.txt": {"run": False}}, {}),
        ("test -e closed.txt", {}, {}),
        ("test -w nothing.txt", {}, {}),
        ("echo more >> closed.txt", {"closed.txt": {"write": False}}, {}),
        ("echo more > closed.txt", {"closed.txt": {"write": False}}, {}),
        ("python3 -c \"open('closed.txt', 'r+')\"", {"closed.txt": {"write": False}}, {}),
        ("truncate -s 0 closed.txt", {"closed.txt": {"write": False}}, {}),
        ("python3 -c \"import os; os.truncate('closed.txt', 0)\"", {"closed.txt": {"write": False}}, {}),
        ("echo more >> open.txt", {}, {"open.txt": True}),
        ("echo more > open.txt", {}, {"open.txt": True}),
        ("echo more > new.txt; echo more >> new.txt", {".": {"write": True}}, {}),
        ("echo more > new.txt; test -w new.txt", {".": {"write": True}}, {}),
        ("echo more > notes/new; echo more >> notes/one.txt", {"notes": {"write": True}}, {"notes/one.txt": True}),
        ("echo more > shut/new", {"shut": {"write": False}}, {}),
        ("mkdir shut/new", {"shut": {"write": False}}, {}),
        ("rm -f shut/there", {"shut": {"write": False}}, {}),
        ("mv -f open.txt shut/new", {".": {"write": True}, "shut": {"write": False}}, {}),
        ("ln -s there shut/new", {"shut": {"write": False}}, {}),
        ("test -w open.txt; chmod 444 open.txt", {"open.txt": {"write": False}}, {}),
        (f"python3 -c \"{ACCESS}(21, b'closed.txt', 2)\"", {"closed.txt": {"write": False}}, {}),
        (f"python3 -c \"{ACCESS}(269, -100, b'closed.txt', 6)\"", {"closed.txt": {"read": True, "write": False}}, {}),
        (f"python3 -c \"{ACCESS}(439, -100, b'open.txt', 2, 0x200)\"", {"open.txt": {"write": True}}, {}),
    ],
)
def test_which_rights_a_program_was_given(
    line: str, may: dict[str, dict[str, bool]], may_write: dict[str, bool], rights: pathlib.Path, stages: Stages
) -> None:
    run = f"import subprocess; subprocess.run({line!r}, shell=True, stderr=subprocess.DEVNULL)"
    (one,) = stages(run, TMPDIR=str(rights.parent))
    of_project = {path: asked for path, asked in one["may"].items() if not path.startswith("/")}
    assert (of_project, one["may_write"]) == (may, may_write)


OF_THE_STAGE = {
    "the stage": """
        with contextlib.suppress(PermissionError):
            {}
    """,
    "a fork": """
        if not os.fork():
            with contextlib.suppress(PermissionError):
                {}
            os._exit(0)
        os.wait()
    """,
    "a forked worker": """
        import multiprocessing
        def work():
            with contextlib.suppress(PermissionError):
                {}
        child = multiprocessing.get_context("fork").Process(target=work)
        child.start()
        child.join()
    """,
}


@pytest.mark.parametrize("process", OF_THE_STAGE)
@pytest.mark.parametrize(
    ("line", "may", "may_write"),
    [
        ("os.access('closed.txt', os.R_OK)", {"closed.txt": {"read": True}}, {}),
        ("os.access('closed.txt', os.W_OK)", {"closed.txt": {"write": False}}, {}),
        ("os.access('open.txt', os.W_OK)", {"open.txt": {"write": True}}, {}),
        ("os.access('open.txt', os.X_OK)", {"open.txt": {"run": False}}, {}),
        ("os.access('shut', os.X_OK)", {"shut": {"run": True}}, {}),
        ("os.access('closed.txt', os.R_OK | os.W_OK)", {"closed.txt": {"read": True, "write": False}}, {}),
        ("os.access('closed.txt', os.F_OK)", {}, {}),
        ("os.access('nothing.txt', os.W_OK)", {}, {}),
        ("open('new', 'w').close(); os.access('new', os.W_OK)", {".": {"write": True}}, {}),
        ("open('open.txt', 'a').close()", {}, {"open.txt": True}),
        ("os.mkdir('shut/new')", {"shut": {"write": False}}, {}),
        ("os.access('open.txt', os.W_OK); os.chmod('open.txt', 0o444)", {"open.txt": {"write": False}}, {}),
    ],
)
def test_which_rights_a_process_of_the_stage_was_given(
    process: str,
    line: str,
    may: dict[str, dict[str, bool]],
    may_write: dict[str, bool],
    rights: pathlib.Path,
    stages: Stages,
) -> None:
    text = "import contextlib, os\n" + textwrap.dedent(OF_THE_STAGE[process]).format(line)
    (one,) = stages(text, TMPDIR=str(rights.parent))
    assert (one["may"], one["may_write"], one["unheard"]) == (may, may_write, [])


@pytest.mark.parametrize("process", [*OF_THE_STAGE, "a program", "a started Python"])
@pytest.mark.parametrize(
    "line", ["os.stat('led')", "os.path.exists('led')", "os.access('led', os.F_OK)", "open('led').read()", "os.listdir('led')"]
)
def test_what_nobody_may_reach_by_a_link(process: str, line: str, root: pathlib.Path, stages: Stages) -> None:
    """With the right to search that directory, or with a link that leads elsewhere, the stage does something else. Of a
    link the host asks each step, and whether it may be looked at."""
    (root / "hidden").mkdir()
    (root / "hidden/it").write_text("")
    (root / "led").symlink_to("hidden/it")
    (root / "hidden").chmod(0)
    of_programs = {
        "a program": "import subprocess; subprocess.run(['sh', '-c', 'cat led; test -e led; ls led/'], stderr=-3)",
        "a started Python": "import subprocess, sys; subprocess.run([sys.executable, '-c', {!r}], stderr=-3)",
    }
    try:
        if process in of_programs:
            (one,) = stages(of_programs[process].format("import os; " + line))
        else:
            (one,) = stages("import contextlib, os\n" + textwrap.dedent(OF_THE_STAGE[process]).format(line))
    finally:
        (root / "hidden").chmod(0o755)
    assert "led" in one["files"] + one["dirs"] + one["links"], one


@pytest.mark.parametrize("process", [*OF_THE_STAGE, "a started Python"])
@pytest.mark.parametrize(
    ("flags", "is_used"),
    [("os.O_WRONLY", True), ("os.O_RDWR", True), ("os.O_WRONLY | os.O_TRUNC", False), ("os.O_WRONLY | os.O_APPEND", False)],
)
def test_a_write_that_cannot_make_the_file_asks_for_it(
    process: str, flags: str, is_used: bool, root: pathlib.Path, stages: Stages
) -> None:
    """What it leaves of the old file counts. `cp` opens an old file with O_TRUNC, and makes one where none is there."""
    (root / "log.txt").write_text("")
    line = f"file = os.open('log.txt', {flags}); os.write(file, b'x'); os.close(file)"
    if process == "a started Python":
        (one,) = stages(f"import subprocess, sys; subprocess.run([sys.executable, '-c', {'import os; ' + line!r}], check=True)")
    else:
        (one,) = stages("import contextlib, os\n" + textwrap.dedent(OF_THE_STAGE[process]).format(line))
    assert (one["left"], one["own_changed"]) == (["log.txt"] if is_used else [], ["log.txt"])


def test_stages_that_copy_to_the_same_file_do_not_use_it(root: pathlib.Path, stages: Stages) -> None:
    """Else each of them would start again in each run, since the other one changed it."""
    (root / "both.txt").write_text("of an earlier run")
    line = "import subprocess; subprocess.run(['cp', '{}', 'both.txt'], check=True)"
    for one in stages(*[line.format(name) for name in ("words.txt", "notes/one.txt", "words.txt")]):
        assert "both.txt" not in one["left"] + one["files"] + one["links"], one


@pytest.mark.parametrize("process", OF_THE_STAGE)
@pytest.mark.parametrize("line", ["open('closed.txt', 'a')", "open('closed.txt', 'r+')", "os.truncate('closed.txt', 0)"])
def test_a_refused_change_of_a_process_of_the_stage(
    process: str, line: str, rights: pathlib.Path, stages: Stages
) -> None:
    """A stage that finds the file writable the next time does something else."""
    (one,) = stages("import contextlib, os\n" + textwrap.dedent(OF_THE_STAGE[process]).format(line))
    assert [{**one["may"].get("closed.txt", {})}.get("write"), one["may_write"].get("closed.txt")].count(False) >= 1


@pytest.mark.parametrize("line", ["test -w open.txt", "test -w open.txt -a -r open.txt"])
def test_rights_that_somebody_else_took_after_a_program_asked(line: str, rights: pathlib.Path, stages: Stages) -> None:
    """What the program was told counts, and not what is so as its notes are read."""

    def takes() -> None:
        while not (rights / "asked").exists():
            time.sleep(0.01)
        (rights / "open.txt").chmod(0o444)
        (rights / "go").touch()

    other = threading.Thread(target=takes, daemon=True)
    other.start()
    line += "; echo > asked; while ! test -e go; do sleep 0.01; done"
    (one,) = stages(f"import subprocess; subprocess.run({line!r}, shell=True)")
    other.join()
    assert one["may"]["open.txt"]["write"] is True


# What keeps a program from starting, each with what is there, the name that the stage starts it by and what the record has to
# ask: of a path, whether it may be run, or what is there. Where PATH leads elsewhere, `searched` asks that too.
REFUSED: dict[str, tuple[dict[str, tuple[str, int]], str, dict[str, str]]] = {
    "no right to run": ({"a": (SCRIPT := "#!/bin/sh\necho hi\n", 0o644)}, "./a", {"a": "run"}),
    "no way through the directory": ({"shut/b": (SCRIPT, 0o755)}, "shut/b", {"shut": "run"}),
    "no way to where a link leads": ({"shut/o": (SCRIPT, 0o755), "o": ("-> shut/o", 0)}, "./o", {"o": "there", "shut": "run"}),
    "no way to where two links lead": (
        {"shut/q": (SCRIPT, 0o755), "one/q": ("-> ../shut/q", 0), "q": ("-> one/q", 0)},
        "./q",
        {"q": "there", "one/q": "there", "shut": "run"},
    ),
    "nothing there": ({}, "./c", {"c": "there"}),
    "a link to nothing": ({"d": ("-> nowhere", 0)}, "./d", {"d": "there"}),
    "a directory": ({"e/one": ("", 0o644)}, "./e", {"e": "there"}),
    "no interpreter": ({"f": ("#!./f-runs\n", 0o755)}, "./f", {"f": "there", "f-runs": "there"}),
    "an interpreter without the right": (
        {"g": ("#!./g-runs\n", 0o755), "g-runs": (SCRIPT, 0o644)},
        "./g",
        {"g": "there", "g-runs": "run"},
    ),
    "an interpreter of an interpreter": (
        {"h": ("#!./h-runs\n", 0o755), "h-runs": ("#!./h-last\n", 0o755)},
        "./h",
        {"h": "there", "h-runs": "there", "h-last": "there"},
    ),
    "an interpreter with a carriage return": ({"i": ("#!/bin/sh\r\n", 0o755)}, "./i", {"i": "there"}),
    "another format": ({"j": ("\1\2\0", 0o755)}, "./j", {"j": "there"}),
    "a place without the right": ({"one/k-k": (SCRIPT, 0o644), "two/k-k": (SCRIPT, 0o755)}, "k-k", {"one/k-k": "run"}),
    "a place without it": ({"two/l-l": (SCRIPT, 0o755)}, "l-l", {"one/l-l": "there"}),
    "a place without its interpreter": (
        {"one/m-m": ("#!./m-runs\n", 0o755), "two/m-m": (SCRIPT, 0o755)},
        "m-m",
        {"one/m-m": "there", "m-runs": "there"},
    ),
    "no place with it": ({}, "n-n", {"one/n-n": "there", "two/n-n": "there"}),
}
STARTS = {
    "subprocess": "subprocess.run([NAME])",
    "posix_spawn": "os.waitpid(os.posix_spawnp(NAME, [NAME], os.environ), 0)",
    "a fork": """
        if not os.fork():
            try:
                os.execvp(NAME, [NAME])
            finally:
                os._exit(1)
        os.wait()
    """,
    "a forked worker": """
        import multiprocessing
        child = multiprocessing.get_context("fork").Process(target=lambda: os.execvp(NAME, [NAME]))
        child.start()
        child.join()
    """,
    "os.system": "os.system(NAME)",
    "bash": "subprocess.run(['bash', '-c', NAME])",
    "a program": "subprocess.run(['env', NAME])",
    "a started Python": "subprocess.run([sys.executable, '-c', f'import os; os.execvp({NAME!r}, [{NAME!r}])'])",
}


# Walks through `half`, and gives how much it was not let see.
WALKS_HALF = """
#define _GNU_SOURCE
#include <errno.h>
#include <fts.h>
#include <ftw.h>
#include <string.h>
#include <sys/stat.h>
static int unseen;
static int see(const char *path, const struct stat *s, int kind, struct FTW *f) {
    unseen += kind == FTW_NS || kind == FTW_DNR;
    return 0;
}
int main(int count, char **words) {
    int goes_there = !strcmp(words[2], "goes there");
    if (!strcmp(words[1], "nftw")) {
        int answer = nftw("half", see, 4, FTW_PHYS | (goes_there ? FTW_CHDIR : 0));
        return unseen + (answer == -1 && errno == EACCES);
    }
    char *paths[] = {"half", 0};
    FTS *walk = fts_open(paths, FTS_PHYSICAL | (goes_there ? 0 : FTS_NOCHDIR), 0);
    for (FTSENT *one; (one = fts_read(walk));) unseen += one->fts_errno == EACCES;
    return unseen;
}
"""


@pytest.mark.parametrize("walk", ["fts", "nftw"])
@pytest.mark.parametrize("how", ["goes there", "stays"])
@pytest.mark.parametrize("mode", [0o444, 0o311])
def test_a_walk_that_was_not_let_see_all_says_what_that_hung_on(
    walk: str, how: str, mode: int, root: pathlib.Path, stages: Stages
) -> None:
    (root / "half").mkdir()
    (root / "half/one.txt").write_text("one")
    compiled(root, WALKS_HALF)
    (root / "half").chmod(mode)
    try:
        run = f"subprocess.run(['./made', {walk!r}, {how!r}]).returncode"
        [one] = stages(f"import subprocess\nassert {run} == 1")
    finally:
        (root / "half").chmod(0o755)
    assert "half" in one["dirs"]
    if mode == 0o444:  # its names can be read, and nothing that they stand for
        assert one["may"]["half"]["run"] is False


@pytest.mark.parametrize("way", STARTS)
def test_what_a_start_that_was_refused_depended_on(way: str, root: pathlib.Path, stages: Stages) -> None:
    for name in ("one", "two"):
        (root / name).mkdir()
    for there, _, _ in REFUSED.values():
        for path, (text, mode) in there.items():
            (root / path).parent.mkdir(exist_ok=True)
            if text.startswith("-> "):
                (root / path).symlink_to(text[3:])
            else:
                (root / path).write_bytes(text.encode())
                (root / path).chmod(mode)
    (root / "shut").chmod(0o644)
    work = "import contextlib, os, subprocess, sys\nwith contextlib.suppress(OSError):\n"
    texts = [
        work + textwrap.indent(textwrap.dedent(STARTS[way]).replace("NAME", repr(name)), "    ")
        for _, name, _ in REFUSED.values()
    ]
    try:
        records = stages(*texts, PATH=f"{root}/one:{root}/two:{os.environ['PATH']}")
    finally:
        (root / "shut").chmod(0o755)
    unasked = dict[str, list[str]]()
    for (case, (_, name, asks)), one in zip(REFUSED.items(), records, strict=True):
        if name in one["searched"]:  # where PATH leads is asked as a whole
            asks = {}
        there = {*one["files"], *one["links"]}
        missing = [
            path
            for path, what in asks.items()
            if (one["may"].get(path, {}).get("run") is not False if what == "run" else path not in there)
        ]
        if missing or any(watch.NOT_STARTED in gap for gap in one["unheard"]):
            unasked[case] = missing
    assert unasked == {}


@pytest.mark.parametrize("shell", ["dash", "bash"])
@pytest.mark.parametrize("line", ["of-path", "command -v of-path"])
def test_where_a_shell_looks_for_a_program(shell: str, line: str, root: pathlib.Path, stages: Stages) -> None:
    """In a PATH that it sets itself, which no variable of its own tells."""
    for name, mode in {"one": 0o644, "two": 0o755}.items():
        (root / name).mkdir()
        (root / name / "of-path").write_text(SCRIPT)
        (root / name / "of-path").chmod(mode)
    (one,) = stages(f"import subprocess; subprocess.run([{shell!r}, '-c', 'PATH=$PWD/one:$PWD/two; {line}'])")
    assert [one["may"].get(f"{name}/of-path", {}).get("run") for name in ("one", "two")] == [False, True]


# As a program looks for another one by itself: the first place in PATH with a file that has the mode to run.
LOOKS_ALONG_PATH = """
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
int main(int count, char **words) {
    char path[4096], *places = strdup(getenv("PATH"));
    struct stat s;
    for (char *place = strtok(places, ":"); place; place = strtok(NULL, ":")) {
        snprintf(path, sizeof path, "%s/%s", place, words[1]);
        if (!stat(path, &s) && s.st_mode & 0111) return puts(path), 0;
    }
    return 1;
}
"""


def test_where_a_program_looks_for_another_one(root: pathlib.Path, stages: Stages) -> None:
    for name, mode in {"one": 0o644, "two": 0o755}.items():
        (root / name).mkdir()
        (root / name / "of-path").write_text(SCRIPT)
        (root / name / "of-path").chmod(mode)
    looks = compiled(root.parent, LOOKS_ALONG_PATH)
    path = f"{root}/one:{root}/two:{os.environ['PATH']}"
    (one,) = stages(f"import subprocess; subprocess.run([{looks!r}, 'of-path'])", PATH=path)
    assert [one["may"].get(f"{name}/of-path", {}).get("run") for name in ("one", "two")] == [False, True]


@pytest.mark.parametrize("way", ["subprocess.run([{!r}])", "os.system({!r})", "subprocess.run(['env', {!r}])"])
def test_a_program_that_ran_may_be_run(way: str, root: pathlib.Path, stages: Stages) -> None:
    """Without that right the stage would do something else, or start another program of that name."""
    for name, text in {"tool": "#!./runs\n", "runs": SCRIPT, "of-path": SCRIPT}.items():
        (root / name).write_text(text)
        (root / name).chmod(0o755)
    line = "import os, subprocess\n" + way
    records = stages(line.format("./tool"), line.format("of-path"), PATH=f"{root}:{os.environ['PATH']}")
    assert [
        {path: may["run"] for path, may in one["may"].items() if not path.startswith("/") and "run" in may}
        for one in records
    ] == [{"tool": True, "runs": True}, {"of-path": True}]


@pytest.mark.parametrize("way", ["subprocess.run(['./tool'])", "os.system('./tool')"])
def test_a_program_that_did_not_start_and_nobody_knows_why(way: str, root: pathlib.Path, stages: Stages) -> None:
    (root / "tool").write_text(SCRIPT)
    (root / "tool").chmod(0o755)
    text = f"import contextlib, os, subprocess\nwith contextlib.suppress(OSError):\n    {way}"
    with (root / "tool").open("r+"):  # the kernel starts no file that somebody can write
        (one,) = stages(text)
    (two,) = stages(text)
    assert [[gap for gap in record["unheard"] if watch.NOT_STARTED in gap] for record in (one, two)] == [
        [_library.UNWATCHED.format(f"{root}/./tool", watch.NOT_STARTED)],
        [],
    ]


# What an error of a call hangs on: the words of the call alone, or what is at its path, on the way there or in its file
# system. Each other error is one of that moment.
OF_THE_CALL = {errno.EFAULT, errno.EBADF, errno.EINVAL, errno.ENAMETOOLONG, errno.ENOSYS, errno.E2BIG}
OF_THE_PATH = {
    *(errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM, errno.EROFS, errno.ELOOP, errno.EEXIST),
    *(errno.EISDIR, errno.ENOTEMPTY, errno.EXDEV, errno.ENXIO, errno.ENODEV, errno.EOPNOTSUPP),
    *(errno.ENODATA, errno.ERANGE, errno.ENOEXEC),
}


@pytest.fixture(scope="session")
def errors(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    at = tmp_path_factory.mktemp("errors")
    source = CRATE / "tests/programs/errors.c"
    subprocess.run(["cc", "-O1", "-o", at / "errors", source], check=True)
    library = at / "errors.so"
    subprocess.run(["cc", "-O1", "-DLIBRARY", "-shared", "-fPIC", "-o", library, source, "-ldl"], check=True)
    return str(at / "errors"), str(library)


@pytest.mark.parametrize(
    "call",
    [
        *("open to read", "open to write", "open to change", "openat", "fopen", "opendir", "stat", "lstat"),
        *("access", "readlink", "mkdir", "unlink", "rename", "truncate"),
    ],
)
def test_an_error_that_says_nothing_of_the_file_counts_for_no_other_run(
    call: str, errors: tuple[str, str], root: pathlib.Path, stages: Stages
) -> None:
    """With each number that an error can have. In any case the record has the path, but where the kernel could not even read
    it."""
    program, library = errors
    for n in range(1, 134):
        (root / f"asked{n}").write_text("text")
    (record,) = stages(f"""
        import os, subprocess
        env = os.environ | {{"LD_PRELOAD": {library!r}}}
        done = subprocess.run([{program!r}, {call!r}], env=env, capture_output=True, text=True, check=True)
        assert done.stdout.split() == [str(n) for n in range(1, 134)]
    """)
    of_the_moment = {
        n for n in range(1, 134) if f"{root}/asked{n}: {watch.FAILED}" in record["unheard"]
    }
    assert of_the_moment == set(range(1, 134)) - OF_THE_CALL - OF_THE_PATH
    named = {*(name for field in ("files", "left", "links", "dirs", "own_changed") for name in record[field])}
    assert {n for n in range(1, 134) if f"asked{n}" not in named} <= {errno.EFAULT, errno.EBADF}


@pytest.mark.parametrize(
    "look",
    [
        "open('words.txt')",
        "os.open('words.txt', os.O_RDONLY)",
        "os.listdir('notes')",
        "os.scandir('notes')",
        "c.open(b'words.txt', 0) >= 0 or fails()",
        "c.opendir(b'notes') or fails()",
        "c.fopen(b'words.txt', b'r') or fails()",
        "sqlite3.connect('file:words.txt?mode=ro', uri=True).execute('select 1 from t')",
    ],
)
def test_a_stage_with_too_many_open_files_counts_for_no_other_run(
    look: str, root: pathlib.Path, stages: Stages
) -> None:
    limited, free = stages(*(
        f"""
        import contextlib, ctypes, os, resource, sqlite3
        c = ctypes.CDLL(None)
        def fails(): raise OSError
        had = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, ({soft}, had[1]))
        try:
            {look}
            works = True
        except (OSError, sqlite3.Error):
            works = False
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, had)
        assert works == {works} or "sqlite3" in {look!r}
        """
        for soft, works in (("3", False), ("had[0]", True))
    ))  # fmt: skip
    assert [any(watch.FAILED in one for one in record["unheard"]) for record in (limited, free)] == [
        True,
        False,
    ]


def test_what_a_program_found_whoever_changed_it_since(root: pathlib.Path, stages: Stages) -> None:
    """So no change beside it raises the question whether it was there when the program looked."""
    (root / "link").symlink_to("words.txt")
    time.sleep(0.05)
    look = "import subprocess; subprocess.run(['sh', '-c', '[ -e {0} ]; [ -e notes ]; [ -e link ]; {1}'])"
    records = stages(look.format("words.txt", ":"), look.format("words.txt", "chmod 600 words.txt; echo > notes/new"))
    for one in records:
        found = {name: one["got"].get(name) for name in ("words.txt", "notes", "link")}
        assert found == {"words.txt": "file", "notes": "directory", "link": None}


NETWORK = "it used the network; what came back is not compared"
CONNECTS = """
import contextlib, os, socket
def work():
    with socket.socket(socket.AF_UNIX) as one:
        one.connect({address!r})
        one.recv(3)
{how}
"""


@pytest.mark.parametrize("how", ["work()", "if not os.fork():\n    work()\n    os._exit(0)\nos.wait()"])
@pytest.mark.parametrize("address", ["service.sock", "\0of-this-test-{}"])
def test_a_unix_socket_of_another_program_is_said(
    address: str, how: str, root: pathlib.Path, stages: Stages, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(root)  # a whole path can be too long for a socket
    address = address.format(os.getpid())
    with socket.socket(socket.AF_UNIX) as service:
        service.bind(address)
        service.listen()

        def answers() -> None:
            with service.accept()[0] as one:
                one.sendall(b"new")

        other = threading.Thread(target=answers, daemon=True)
        other.start()
        time.sleep(0.05)
        (one,) = stages(CONNECTS.format(address=address, how=how))
        other.join()
    assert (one["missed"], one["unheard"]) == ([NETWORK], [])


OF_ITS_OWN = {
    "its own service": """
        import socket
        with socket.socket(socket.AF_UNIX) as service:
            service.bind("own.sock")
            service.listen()
            with socket.socket(socket.AF_UNIX) as one:
                one.connect("own.sock")
        os.remove("own.sock")
    """,
    "a service that it starts": """
        import socket, subprocess
        serve = "import socket; s = socket.socket(socket.AF_UNIX); s.bind('own.sock'); s.listen(); print(flush=True); s.accept()"
        with subprocess.Popen([sys.executable, "-c", serve], stdout=subprocess.PIPE) as service:
            service.stdout.readline()
            with socket.socket(socket.AF_UNIX) as one:
                one.connect("own.sock")
        os.remove("own.sock")
    """,
} | {
    f"multiprocessing by {way}": f"""
        import multiprocessing
        way = multiprocessing.get_context("{way}")
        with way.Manager() as manager:
            manager.dict(a=1).copy()
        with way.Pool(1) as pool:
            pool.apply(abs, (-1,))
    """
    for way in ("fork", "forkserver", "spawn")
}


@pytest.mark.parametrize("used", OF_ITS_OWN)
def test_a_unix_socket_of_its_own_is_not_said(used: str, stages: Stages) -> None:
    """Of two stages of one process: what `multiprocessing` started for the first serves the second."""
    text = "import os, sys\n" + textwrap.dedent(OF_ITS_OWN[used])
    assert [NETWORK in one["missed"] for one in stages(text, text)] == [False, False]
