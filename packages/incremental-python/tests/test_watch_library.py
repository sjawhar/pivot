"""The library of C code (`watch/watch.c`) as the module gives it: each function that it stands in for, each function that
Python calls, the notes of each kind of program, and what a program may do to a library that it does not know of.

`WATCH_LIBRARY` names another build of the library to test (`tests/leave_out.py` uses it). Each test says by `uses` or by its
parameter which functions of the library it needs, so that taking one out fails just those."""

from __future__ import annotations

import dataclasses
import fnmatch
import importlib.util
import mmap
import os
import pathlib
import platform
import re
import resource
import shlex
import shutil
import struct
import subprocess
import sys
import textwrap
from collections.abc import Iterator

import pytest

from incremental_watch import _library

CRATE = pathlib.Path(__file__).parent.parent
PROGRAMS = CRATE / "tests/programs"
MAGIC = b"WATCH\0\0\1"
USED, READY, LOST, FIRST = 8, 16, 24, 32
TAKEN = 1 << 31
MAPPED = 1 << 30


def read(notes: pathlib.Path | str, *, tells: bool = False) -> tuple[list[tuple[str, str]], int]:
    """The notes as kind and text, and how many were lost. Unless `tells`, a look that found a
    directory or a file is an l as any other one that found something, also where it asked for what is
    at the path itself (Q), a read is an r without how the file looked, and how the files of its own
    looked is left out."""
    data = pathlib.Path(notes).read_bytes()
    assert data[:8] == MAGIC
    used, _, lost, at = struct.unpack_from("<QQQQ", data, USED)
    found, end = [], min(used, len(data))
    while at + 4 <= end:
        (size,) = struct.unpack_from("<I", data, at)
        if not size:
            lost += 1
            break
        length = size & ~TAKEN
        if size & TAKEN:
            lost += 1
        else:
            text = os.fsdecode(data[at + 4 : at + 4 + length])
            kind, text = text[0], text[1:]
            if not tells:
                kind, text = ("r", text.split(" ", 5)[5]) if kind == "O" else (kind, text)
                kind, text = (text[0], text[1:]) if kind == "Q" else (kind, text)
                kind = "l" if kind in "yz" else kind
            if tells or kind != "c":
                found.append((kind, text))
        at += (4 + length + 7) & ~7
    return found, lost


def uses(*functions: str):
    """The functions of the library that a test needs."""

    def mark(test):
        test.uses = functions
        return test

    return mark


# The library and the programs.


@pytest.fixture(scope="session")
def library(tmp_path_factory: pytest.TempPathFactory) -> str:
    given = os.environ.get("WATCH_LIBRARY")
    if given:
        return given
    built = (
        pathlib.Path(os.environ.get("CARGO_TARGET_DIR", CRATE / "target"))
        / "release/libincremental_python.so"
    )
    if not built.exists():
        pytest.fail(f"no module at {built}: cargo build --release first")
    place = tmp_path_factory.mktemp("module")
    shutil.copy(built, place / "incremental_python.so")
    spec = importlib.util.spec_from_file_location(
        "incremental_python", place / "incremental_python.so"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    made = module.watch_library()
    assert made is not None, "the module was built without the library"
    (place / "watch.so").write_bytes(made)
    return str(place / "watch.so")


def compile_c(out: pathlib.Path, *words: str | os.PathLike) -> pathlib.Path:
    subprocess.run(["cc", "-O2", "-U_FORTIFY_SOURCE", "-o", out, *words], check=True)
    return out


@pytest.fixture(scope="session")
def programs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pathlib.Path]:
    at = tmp_path_factory.mktemp("programs")
    made = {name: compile_c(at / name, PROGRAMS / f"{name}.c") for name in ("calls", "start")}
    made["stress"] = compile_c(at / "stress", PROGRAMS / "stress.c", "-pthread")
    for name in ("own", "old", "told"):
        made[name] = compile_c(at / name, f"-D{name.upper()}_CALL", PROGRAMS / "kinds.c")
    made["static"] = compile_c(at / "static", "-static", PROGRAMS / "kinds.c")
    for name, define in (("own", "-DLIBRARY"), ("plain", "-DPLAIN_LIBRARY")):
        made[f"lib{name}.so"] = compile_c(
            at / f"lib{name}.so", define, "-shared", "-fPIC", PROGRAMS / "kinds.c"
        )
    for name, linked in (("uses", "-lown"), ("uses_plain", "-lplain")):
        made[name] = compile_c(
            at / name,
            "-DUSES_LIBRARY",
            PROGRAMS / "kinds.c",
            "-L",
            at,
            linked,
            "-Wl,-rpath,$ORIGIN",
        )
    made["musl"] = compile_c(
        at / "musl", PROGRAMS / "calls.c", "-Wl,--dynamic-linker=/lib/ld-musl-x86_64.so.1"
    )
    made["resolver.so"] = compile_c(at / "resolver.so", "-shared", "-fPIC", PROGRAMS / "resolver.c")
    try:
        made["asan"] = compile_c(at / "asan", "-fsanitize=address", PROGRAMS / "kinds.c")
    except subprocess.CalledProcessError:
        pass
    subprocess.run(["as", "--32", "-o", at / "bits32.o", PROGRAMS / "bits32.s"], check=True)
    subprocess.run(["ld", "-m", "elf_i386", "-o", at / "bits32", at / "bits32.o"], check=True)
    made["bits32"] = at / "bits32"
    if shutil.which("go"):
        subprocess.run(
            ["go", "build", "-o", at / "go_cat", "."],
            cwd=PROGRAMS / "go_cat",
            env=os.environ | {"CGO_ENABLED": "0", "GOWORK": "off"},
            check=True,
        )
        made["go_cat"] = at / "go_cat"
    shutil.copy("/bin/true", at / "docker")
    made["docker"] = at / "docker"
    return made


class Watcher:
    """The library in a process as that of a stage, loaded as by `ctypes.CDLL`: it makes the notes for programs that are
    started with it. The tests are not in that process, so what they do themselves is not noted."""

    def __init__(self, path: str):
        self.process = subprocess.Popen(
            [sys.executable, "-c", STAGE, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )

    def begin(self, notes: pathlib.Path) -> int:
        return self.answer(b"watch_begin", os.fsencode(notes))

    def end(self) -> None:
        self.answer(b"watch_end")

    def answer(self, *words: bytes) -> int:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(b"\0".join(words) + b"\n")
        self.process.stdin.flush()
        return int(self.process.stdout.readline())


STAGE = """
import ctypes, sys
held = ctypes.CDLL(sys.argv[1])
for line in sys.stdin.buffer:
    name, *given = line[:-1].split(b"\\0")
    print(getattr(held, name.decode())(*given), flush=True)
"""


@pytest.fixture(scope="module")
def watcher(library: str) -> Iterator[Watcher]:
    """Over with these tests: others look at what this process started."""
    made = Watcher(library)
    yield made
    made.process.communicate()


def environment(library: str, notes: pathlib.Path | str, **more: str) -> dict[str, str]:
    given = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "INCREMENTAL_WATCH"}}
    return given | {"LD_PRELOAD": library, "INCREMENTAL_WATCH": str(notes)} | more


class Stage:
    """Programs started with the library while a stage runs, and what they noted."""

    def __init__(self, watcher: Watcher, library: str, place: pathlib.Path):
        self.watcher, self.library, self.notes = watcher, library, place / "stage.notes"
        assert watcher.begin(self.notes) == 0
        self.ended = False
        self.began_in = set[str]()

    def run(
        self, *argv: str | os.PathLike, check: bool = True, **keywords
    ) -> subprocess.CompletedProcess:
        variables = keywords.pop("env", {})
        self.began_in.add(str(keywords.get("cwd")))
        found = subprocess.run(
            [str(a) for a in argv],
            env=environment(self.library, self.notes, **variables),
            capture_output=True,
            text=True,
            timeout=keywords.pop("timeout", 60),
            **keywords,
        )
        if check:
            assert found.returncode == 0, found.stderr
        return found

    def read(self) -> tuple[list[tuple[str, str]], int]:
        if not self.ended:
            self.watcher.end()
            self.ended = True
        return read(str(self.notes))

    def kinds(self, kind: str) -> list[str]:
        """Without the look at the directory in which a program began: `calls` opens it first."""
        own = self.began_in if kind == "l" else ()
        return [text for k, text in self.read()[0] if k == kind and text not in own]


@pytest.fixture
def stage(watcher: Watcher, library: str, tmp_path: pathlib.Path):
    made = Stage(watcher, library, tmp_path)
    yield made
    if not made.ended:
        watcher.end()


HOST = """
import ctypes, json, os, sys
lib = ctypes.CDLL(sys.argv[4] or None)
lib.watch_begin.argtypes = [ctypes.c_char_p]
lib.watch_note.argtypes = [ctypes.c_char, ctypes.c_char_p]
lib.watch_keep.argtypes = [ctypes.c_char_p]
lib.watch_places.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
sys.path.append(sys.argv[3])
from incremental_watch._library import told_look
from incremental_watch._places import of_python
notes = sys.argv[1]
# As the package does before a stage: this Python's own C modules are installed, and not each Python lies below /usr.
installed = os.getcwd(), "/usr", "/lib", "/lib64", *of_python(), os.path.realpath(sys.base_prefix)
told = b"".join(os.fsencode(os.path.join(place, "")) + bytes(1) for place in installed)
answer = lib.watch_places(told, len(told)) or lib.watch_begin(notes.encode())
if answer:
    sys.exit(f"watch_begin: {answer}")
exec(compile(sys.argv[2], "<the stage>", "exec"))
lib.watch_end()
"""


def host(
    library: str,
    place: pathlib.Path,
    stage: str,
    python: str = sys.executable,
    *,
    itself: bool = False,
    **variables: str,
):
    """A Python process that runs `stage` between watch_begin and watch_end: started with the library, or one that loads it
    `itself`, as a worker of stages does. Only there the loader gives other libraries the functions of the C library, and
    the watch changes that. Its notes and its output."""
    notes = place / "host.notes"
    given = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "PYTHONPATH"}}
    found = subprocess.run(
        [python, "-c", HOST, str(notes), textwrap.dedent(stage), str(CRATE), library if itself else ""],
        env=given | ({} if itself else {"LD_PRELOAD": library, "INCREMENTAL_WATCH": ""}) | variables,
        cwd=place,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert found.returncode == 0, found.stderr
    return read(str(notes)), found.stdout


# The module gives the library that the source makes.


def test_a_process_that_has_no_library_takes_no_time_for_ctypes():
    """Each command of a host imports the package, and few of them run a stage."""
    says = "import sys, incremental_watch; print('ctypes' in sys.modules)"
    ran = subprocess.run([sys.executable, "-c", says], capture_output=True, text=True, cwd=CRATE)
    assert ran.stdout == "False\n", ran.stderr


@uses("watch_begin")
def test_watch_library_is_the_compiled_source(library: str, tmp_path: pathlib.Path):
    if os.environ.get("WATCH_LIBRARY"):
        pytest.skip("another build of the library is under test")
    flags = shlex.split((CRATE / "watch/cflags").read_text())
    subprocess.run(
        ["cc", *flags, "-o", tmp_path / "watch.so", "watch/watch.c"], cwd=CRATE, check=True
    )
    assert pathlib.Path(library).read_bytes() == (tmp_path / "watch.so").read_bytes()


# In these glibc versions nobody has to load more than libc.so.6 and libdl, which has the last three there.
OLDEST, IN_LIBDL = (2, 28), {"dladdr", "dlsym", "dlvsym"}


@pytest.mark.skipif(not shutil.which("readelf"), reason="no readelf")
def test_each_program_has_what_the_library_asks_for(library: str):
    """Each program that a stage starts loads it, also where the C library is an old one."""
    words = ["readelf", "--dyn-syms", "--wide", library]
    said = subprocess.run(words, capture_output=True, text=True, check=True).stdout
    asked = dict(re.findall(r" UND (\w+)@GLIBC_([\d.]+)", said))
    assert {"dlsym", "__register_atfork"} <= asked.keys()
    late = {name for name, at in asked.items() if tuple(map(int, at.split("."))) > OLDEST}
    assert late - IN_LIBDL == set()


# Each function that the library stands in for, in a started program: a file that is there.

OPENS = {
    **dict.fromkeys(
        (
            "open",
            "open64",
            "openat",
            "openat64",
            "openat2",
            "__open_2",
            "__open64_2",
            "__openat_2",
            "__openat64_2",
            "__open",
            "__open64",
            "posix_spawn_file_actions_addopen",
        ),
        "r",
    ),
    **dict.fromkeys(("fopen", "fopen64", "freopen", "freopen64"), "r"),
    **{"creat": "w", "creat64": "w"},
}


@pytest.mark.parametrize("function", sorted(OPENS))
def test_an_open_is_noted(function: str, stage: Stage, programs, tmp_path: pathlib.Path):
    (tmp_path / "file.txt").write_text("text")
    assert stage.run(programs["calls"], function, "file.txt", cwd=tmp_path).stdout == "0 0\n"
    assert str(tmp_path / "file.txt") in stage.kinds(OPENS[function])


@pytest.mark.parametrize(
    ("how", "kind"),
    [
        ("open-write", "w"),
        ("open-both", "b"),
        ("open-append", "a"),
        ("fopen-a", "a"),
        ("fopen-append", "b"),
    ],
)
@uses("open", "fopen")
def test_an_open_says_how(how: str, kind: str, stage: Stage, programs, tmp_path: pathlib.Path):
    stage.run(programs["calls"], how, "file.txt", cwd=tmp_path)
    assert stage.kinds(kind) == [str(tmp_path / "file.txt")]


def look_of(path: pathlib.Path) -> str:
    at = path.stat()
    return f"{at.st_ino} {at.st_size} {at.st_mtime_ns} {at.st_ctime_ns} {at.st_dev} "


def test_files_that_are_read_in_turns_are_noted_once_each(stage: Stage, tmp_path: pathlib.Path):
    """Also where the names differ in the last letter alone."""
    names = [f"part-{number}" for number in range(10)]
    for name in names:
        (tmp_path / name).write_text(name)
    stage.run("cat", *names, *names, *names, cwd=tmp_path)
    notes = read(stage.notes, tells=True)[0]
    read_ones = [text.rpartition("/")[2] for kind, text in notes if kind == "O"]
    assert sorted(name for name in read_ones if name in names) == names


LETS_GO = "close", "dup2", "fclose"


@pytest.mark.parametrize("function", LETS_GO)
def test_a_file_that_was_written_is_noted_as_the_process_lets_go_of_it(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    """All that is in it then is its own, and who reads it back later can compare."""
    assert stage.run(programs["calls"], function, "file.txt", cwd=tmp_path).stdout == "0 0\n"
    assert stage.read()[1] == 0
    own = [text for kind, text in read(stage.notes, tells=True)[0] if kind == "c"]
    assert (tmp_path / "file.txt").read_text() == "text"
    assert own[-1] == "x" + look_of(tmp_path / "file.txt")


@uses("open", "fopen", "rename")
def test_a_read_says_how_the_file_looked_and_a_rename_which_one_it_was(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("text")
    for function in ("open", "fopen"):
        stage.run(programs["calls"], function, "file.txt", cwd=tmp_path)
    look = look_of(tmp_path / "file.txt")
    stage.run(programs["calls"], "rename", "file.txt", "new.txt", cwd=tmp_path)
    assert stage.read()[1] == 0
    notes = read(stage.notes, tells=True)[0]
    assert [text for kind, text in notes if kind == "O"] == [f"{look}{tmp_path}/file.txt"] * 2
    assert [text for kind, text in notes if kind == "c"] == ["m" + look_of(tmp_path / "new.txt")]


@uses("open")
def test_what_a_program_wrote_to_what_it_was_started_with_is_noted_at_its_end(
    stage: Stage, tmp_path: pathlib.Path
):
    """The shell opens the file, and the program only gets it, as its first three."""
    (tmp_path / "words.txt").write_text("text")
    stage.run("sh", "-c", "cat words.txt > file.txt", cwd=tmp_path)
    assert stage.read()[1] == 0
    own = [text for kind, text in read(stage.notes, tells=True)[0] if kind == "c"]
    assert own[-1] == "x" + look_of(tmp_path / "file.txt")


@uses("open", "fopen")
@pytest.mark.parametrize("how", ["shell", "fopen-a"])
@pytest.mark.parametrize("there", [True, False], ids=["there", "new"])
def test_a_write_at_the_end_of_a_file_is_no_read(
    how: str, there: bool, stage: Stage, programs, tmp_path: pathlib.Path
):
    """What was in the file is not read; a new one still asks for the names of its directory, as one written anew."""
    if there:
        (tmp_path / "log.txt").write_text("old\n")
    os.utime(tmp_path, (1, 1))
    if how == "shell":
        stage.run("sh", "-c", "echo x >> log.txt", cwd=tmp_path)
    else:
        assert stage.run(programs["calls"], how, "log.txt", cwd=tmp_path).stdout == "0 0\n"
    notes = stage.read()[0]
    assert [k for k, path in notes if path == str(tmp_path / "log.txt")] == ["a"]
    assert any(k == "n" and path.startswith(f"{tmp_path}\0") for k, path in notes) == (not there)


@uses("open")
def test_an_open_that_failed_to_make_a_file_is_no_write(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("there")
    assert stage.run(programs["calls"], "open-new", "file.txt", cwd=tmp_path).stdout == "-1 17\n"
    assert stage.kinds("w") == []
    assert stage.kinds("l") == [str(tmp_path / "file.txt")]


@uses("rename")
def test_a_rename_that_failed_for_the_new_name_finds_the_old_one(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "there").write_text("")
    assert (
        stage.run(programs["calls"], "rename", "there", "no-folder/x", cwd=tmp_path).stdout
        == "-1 2\n"
    )
    assert stage.kinds("s") == [str(tmp_path / "no-folder/x"), str(tmp_path / "no-folder")]
    assert stage.kinds("l") == [str(tmp_path / "there")]


@uses("open")
def test_an_open_that_asks_for_a_directory_reads_no_file(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    """`mv` and `cp` ask so whether their target is a directory, where it is there."""
    (tmp_path / "file.txt").write_text("there")
    (tmp_path / "folder").mkdir()
    for name, answer in (("file.txt", "-1 20\n"), ("absent", "-1 2\n"), ("folder", "0 0\n")):
        found = stage.run(programs["calls"], "open-directory", name, cwd=tmp_path)
        assert found.stdout == answer
    assert stage.kinds("s") == [str(tmp_path / "absent")]
    assert stage.kinds("l") == [str(tmp_path / "file.txt"), str(tmp_path / "folder")]
    assert ("y", str(tmp_path / "folder")) in read(stage.notes, tells=True)[0]
    assert str(tmp_path / "folder") not in stage.kinds("r")
    assert str(tmp_path / "file.txt") not in stage.kinds("r")


# A path through a link of the process's own, as a program that was given a descriptor names it: `{dir}` is a
# descriptor of the directory `d`, `{file}` one of `d/a.txt`, which is also the standard input.
THROUGH_OWN_LINKS = [
    ("open", "/proc/self/fd/{dir}/a.txt", "r"),
    ("open", "/dev/fd/{dir}/a.txt", "r"),
    ("stat", "/proc/thread-self/fd/{dir}/a.txt", "l"),
    ("open", "/proc/self/fd/{file}", "r"),
    ("open", "/dev/fd/{file}", "r"),
    ("open", "/dev/stdin", "r"),
    ("stat", "/proc/self/cwd/d/a.txt", "l"),
    ("open", "/proc/$$/cwd/d/a.txt", "r"),
    ("open", "/proc/self/root{place}/d/a.txt", "r"),
]


@uses("open", "stat")
@pytest.mark.parametrize("function, named, kind", THROUGH_OWN_LINKS)
def test_a_path_through_a_link_of_the_process_is_noted_where_it_leads(
    function: str, named: str, kind: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/a.txt").write_text("a")
    want = str(tmp_path / "d/a.txt")
    folder = os.open(tmp_path / "d", os.O_RDONLY)
    try:
        with open(want) as file:
            named = named.format(dir=folder, file=file.fileno(), place=tmp_path)
            found = stage.run(
                "sh",
                "-c",
                f'exec "$0" "$1" "{named}"',
                programs["calls"],
                function,
                cwd=tmp_path,
                stdin=file,
                pass_fds=(folder, file.fileno()),
            )
    finally:
        os.close(folder)
    assert found.stdout == "0 0\n"
    notes = stage.read()[0]
    assert (kind, want) in notes
    assert [path for _, path in notes if path.startswith(("/proc/", "/dev/"))] == []


@uses("open")
@pytest.mark.parametrize("leads_to", ["a pipe", "a file that was taken away"])
def test_a_link_of_the_process_that_leads_to_no_path_is_noted_as_named(
    leads_to: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    if leads_to == "a pipe":
        given, other = os.pipe()
    else:
        given = other = os.open(tmp_path / "gone.txt", os.O_RDWR | os.O_CREAT)
        os.unlink(tmp_path / "gone.txt")
    try:
        named = f"/proc/self/fd/{given}"
        assert (
            stage.run(programs["calls"], "open", named, cwd=tmp_path, pass_fds=(given,)).stdout
            == "0 0\n"
        )
    finally:
        os.close(given), given != other and os.close(other)
    assert named in stage.kinds("r")


@uses("open", "fopen")
@pytest.mark.parametrize(
    "function, named, written, kind",
    [
        ("open-write", "link", "file.txt", "w"),
        ("open-both", "link", "file.txt", "b"),
        ("open-append", "link", "file.txt", "a"),
        ("fopen-append", "link", "file.txt", "b"),
        ("open-write", "dead", "made.txt", "w"),
        ("open-write", "file.txt", "file.txt", "w"),
    ],
)
def test_a_write_through_a_symbolic_link_notes_the_link_and_the_file_it_leads_to(
    function: str,
    named: str,
    written: str,
    kind: str,
    stage: Stage,
    programs,
    tmp_path: pathlib.Path,
):
    """Which file is written depends on where the link points; `dead` points to a file that is not there yet."""
    (tmp_path / "file.txt").write_text("there")
    (tmp_path / "link").symlink_to("file.txt")
    (tmp_path / "dead").symlink_to("made.txt")
    assert stage.run(programs["calls"], function, named, cwd=tmp_path).stdout == "0 0\n"
    notes = stage.read()[0]
    assert stage.kinds("l") == ([] if named == written else [str(tmp_path / named)])
    assert [(k, path) for k, path in notes if k in "wab"] == [(kind, str(tmp_path / written))]


WALKS = ("ftw", "ftw64", "nftw", "nftw64", "old_nftw", "old_nftw64", "fts_read", "fts64_read")


@pytest.mark.parametrize(
    "function",
    [
        "opendir",
        "fdopendir",
        "scandir",
        "scandir64",
        "scandirat",
        "glob",
        "glob64",
        "old_glob",
        "old_glob64",
        "getdents64",
        *WALKS,
    ],
)
def test_a_listing_is_noted(function: str, stage: Stage, programs, tmp_path: pathlib.Path):
    (tmp_path / "folder/sub").mkdir(parents=True)
    assert stage.run(programs["calls"], function, "folder", cwd=tmp_path).stdout == "0 0\n"
    listed = stage.kinds("d")
    assert str(tmp_path / "folder") in listed
    assert (str(tmp_path / "folder/sub") in listed) == (function in WALKS)


LOOKS = (
    "stat stat64 lstat lstat64 fstatat fstatat64 statx __xstat __xstat64 __lxstat __lxstat64 __fxstatat __fxstatat64 "
    "access faccessat euidaccess eaccess"
).split()


@pytest.mark.parametrize("function", LOOKS)
def test_a_look_that_finds_nothing_is_noted(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "there").write_text("")
    assert stage.run(programs["calls"], function, "absent", cwd=tmp_path).stdout == f"-1 {2}\n"
    stage.run(programs["calls"], function, "there", cwd=tmp_path)
    assert stage.kinds("s") == [str(tmp_path / "absent")]


def test_a_look_says_whether_it_found_a_directory_or_a_file(
    stage: Stage, tmp_path: pathlib.Path
) -> None:
    (tmp_path / "file").write_text("one")
    (tmp_path / "directory").mkdir()
    (tmp_path / "link").symlink_to("directory")
    os.mkfifo(tmp_path / "pipe")
    names = ["file", "directory", "link", "pipe", "nothing"]
    looks = "; ".join(f"[ -e {name} ]" for name in names)
    stage.run("sh", "-c", f"{looks}; mkdir directory/. link file; :", cwd=tmp_path)
    stage.read()
    notes, _ = read(stage.notes, tells=True)
    said = {
        name: {k for k, path in notes if path == str(tmp_path / name)} & {*"slyz"} for name in names
    }
    assert said == {
        "file": {"z"},
        "directory": {"y"},
        "link": {"l"},
        "pipe": {"l"},
        "nothing": {"s"},
    }


@pytest.mark.parametrize(
    "function", ["readlink", "readlinkat", "realpath", "__realpath_chk", "canonicalize_file_name"]
)
def test_a_link_that_was_read_is_noted(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "link").symlink_to("target")
    (tmp_path / "target").write_text("")
    stage.run(programs["calls"], function, "link", cwd=tmp_path)
    stage.run(programs["calls"], function, "absent", cwd=tmp_path)
    found = {path for path in stage.kinds("l") if path.startswith(f"{tmp_path}/")}
    assert found == {str(tmp_path / "link")} | (
        set() if "readlink" in function else {str(tmp_path / "target")}
    )
    assert set(stage.kinds("s")) == {str(tmp_path / "absent")}


@pytest.mark.parametrize("function", ["mkdir", "mkdirat"])
def test_a_directory_that_was_made_is_noted(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "old").mkdir()
    stage.run(programs["calls"], function, "new", cwd=tmp_path)
    stage.run(programs["calls"], function, "old", cwd=tmp_path)
    assert stage.kinds("m") == [str(tmp_path / "new")]


@pytest.mark.parametrize(
    "function", ["rename", "renameat", "renameat2", "link", "linkat", "symlink", "symlinkat"]
)
def test_a_new_name_is_noted_where_it_worked(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "aside").write_text("new")
    stage.run(programs["calls"], function, "aside", "final", cwd=tmp_path)
    stage.run(programs["calls"], function, "absent", "other", cwd=tmp_path)
    if function.startswith("symlink"):
        assert stage.kinds("w") == [str(tmp_path / "final"), str(tmp_path / "other")]
    else:
        assert stage.kinds("w") == [str(tmp_path / "final")]
    assert stage.kinds("g") == ([str(tmp_path / "aside")] if function.startswith("rename") else [])


@uses("renameat2")
def test_two_names_that_were_swapped_are_both_written(stage: Stage, programs, tmp_path):
    (tmp_path / "one").write_text("1")
    (tmp_path / "two").write_text("2")
    stage.run(programs["calls"], "renameat2-exchange", "one", "two", cwd=tmp_path)
    assert sorted(stage.kinds("w")) == [str(tmp_path / "one"), str(tmp_path / "two")]
    assert stage.kinds("g") == []


@uses("link", "linkat", "syscall")
@pytest.mark.parametrize("how", ["link", "linkat", "syscall-link", "syscall-linkat"])
def test_a_hard_link_hands_on_the_file_that_it_gives_a_new_name(
    how: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    """What is in the new name comes from the old one."""
    (tmp_path / "a.txt").write_text("a")
    assert stage.run(programs["calls"], how, "a.txt", "b.txt", cwd=tmp_path).stdout == "0 0\n"
    inside = [(k, path) for k, path in stage.read()[0] if path.startswith(f"{tmp_path}/")]
    a, b = str(tmp_path / "a.txt"), str(tmp_path / "b.txt")
    assert [(k, path) for k, path in inside if k in "rwghH"] == [
        ("H", f"{a}\0{b}"),
        ("h", a),
        ("w", b),
    ]


@uses("rename", "renameat", "renameat2", "syscall")
@pytest.mark.parametrize(
    "how",
    [
        "rename",
        "renameat",
        "renameat2",
        "syscall-rename",
        "syscall-renameat",
        "syscall-renameat2",
        "renameat2-exchange",
    ],
)
def test_a_rename_hands_on_the_old_name_before_it_takes_it_away(
    how: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    """What is in the new name comes from the old one; the order tells whether the stage made the old one itself."""
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    assert stage.run(programs["calls"], how, "a.txt", "b.txt", cwd=tmp_path).stdout == "0 0\n"
    inside = [(k, path) for k, path in stage.read()[0] if path.startswith(f"{tmp_path}/")]
    a, b = str(tmp_path / "a.txt"), str(tmp_path / "b.txt")
    wanted = (
        [("h", a), ("h", b), ("w", b), ("w", a)]
        if how.endswith("exchange")
        else [("h", a), ("w", b), ("g", a)]
    )
    assert [(k, path) for k, path in inside if k in "rwgh"] == wanted


@uses("open", "unlink")
def test_a_look_after_a_change_is_noted_again(stage: Stage, tmp_path: pathlib.Path):
    """Somebody else can have changed it since, so what it found the first time is not the answer."""
    (tmp_path / "words.txt").write_text("old")
    looks = "[ -e words.txt ]; read a < words.txt; : *"
    lines = f"{looks}; {looks}; echo x > words.txt; {looks}; {looks}"
    assert stage.run("bash", "-c", lines, cwd=tmp_path).returncode == 0
    of_it = [kind for kind, path in stage.read()[0] if path == str(tmp_path / "words.txt")]
    assert "".join(of_it) == "lrwlr"
    assert stage.kinds("d").count(str(tmp_path)) == 2
    look = "read a < gone.txt"
    lines = f"{look}; {look}; echo x > gone.txt; rm gone.txt; {look}; {look}; true"
    assert stage.run("bash", "-c", lines, cwd=tmp_path).returncode == 0
    of_it = [kind for kind, path in stage.read()[0] if path == str(tmp_path / "gone.txt")]
    assert "".join(kind for kind in of_it if kind in "ruwg") == "uwgu"


@pytest.mark.parametrize("function", ["unlink", "unlinkat", "rmdir", "remove"])
def test_a_removal_is_noted_where_it_worked(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    if function == "rmdir":
        (tmp_path / "gone").mkdir()
    else:
        (tmp_path / "gone").write_text("")
    assert stage.run(programs["calls"], function, "gone", cwd=tmp_path).stdout == "0 0\n"
    assert stage.run(programs["calls"], function, "absent", cwd=tmp_path).stdout == "-1 2\n"
    assert stage.kinds("g") == [str(tmp_path / "gone")]


@uses("open", "unlink", "mkdir", "rmdir")
def test_a_path_made_again_after_its_removal_is_noted_again(stage: Stage, programs, tmp_path):
    assert stage.run(programs["calls"], "made-again", "again", cwd=tmp_path).stdout == "0 0\n"
    notes = [kind for kind, text in stage.read()[0] if text == str(tmp_path / "again")]
    assert notes == ["w", "g", "w", "g", "m", "g", "m"]


# The names in a directory, from before a program changes them.


@pytest.fixture
def makes(tmp_path: pathlib.Path) -> pathlib.Path:
    """A directory whose names are older than the stage."""
    made = tmp_path / "makes"
    (made / "sub").mkdir(parents=True)
    (made / "old.txt").write_text("old")
    (made / "link").symlink_to("nowhere")
    os.utime(made, (1, 1))
    return made


def names(stage: Stage) -> list[tuple[str, list[str]]]:
    """Each directory whose names were noted, with these."""
    found = [text.split("\0") for text in stage.kinds("n")]
    assert all(end == "" for *_, end in found)
    return [(folder, sorted(entries)) for folder, *entries, _ in found]


OLD = ["dsub", "fold.txt", "llink"]
MAKE_A_FILE = (
    "open open64 openat openat64 openat2 __open __open64 creat creat64 fopen fopen64 freopen freopen64 "
    "posix_spawn_file_actions_addopen syscall-open syscall-openat syscall-openat2 syscall-creat"
).split()
MAKE_A_NAME = (
    "rename renameat renameat2 link linkat symlink symlinkat syscall-rename syscall-renameat2 "
    "syscall-link syscall-symlinkat"
).split()


@pytest.mark.parametrize(
    "function", [*MAKE_A_FILE, "mkdir", "mkdirat", "syscall-mkdir", *MAKE_A_NAME]
)
def test_the_names_from_before_a_new_one_are_noted(
    function: str, stage: Stage, programs, makes: pathlib.Path
):
    (makes.parent / "aside").write_text("")
    given = ("aside", "makes/new") if function in MAKE_A_NAME else ("makes/new", "new")
    found = stage.run(programs["calls"], function, *given, cwd=makes.parent)
    assert found.stdout == "0 0\n" and os.path.lexists(makes / "new")
    assert names(stage) == [(str(makes), OLD)]


@pytest.mark.parametrize(
    "function",
    "unlink unlinkat remove rmdir rename renameat renameat2 syscall-unlink syscall-unlinkat "
    "syscall-rmdir syscall-rename syscall-renameat2".split(),
)
def test_the_names_from_before_one_is_taken_away_are_noted(
    function: str, stage: Stage, programs, makes: pathlib.Path
):
    old = "sub" if "rmdir" in function else "old.txt"
    found = stage.run(programs["calls"], function, f"makes/{old}", "aside", cwd=makes.parent)
    assert found.stdout == "0 0\n" and not os.path.lexists(makes / old)
    assert (str(makes), OLD) in names(stage)


@uses("open", "mkdir")
def test_the_names_are_noted_once_and_only_where_they_are_those_of_the_begin(
    stage: Stage, programs, makes: pathlib.Path
):
    changed = makes.parent / "changed"
    changed.mkdir()
    stage.run(programs["calls"], "open", changed / "new", "new")
    for name in ("one", "two"):
        stage.run(programs["calls"], "open", makes / name, "new")
    assert names(stage) == [(str(makes), OLD)]


@uses("open", "mkdir")
def test_no_names_are_noted_where_none_is_new(stage: Stage, programs, makes: pathlib.Path):
    stage.run(programs["calls"], "open", makes / "old.txt", "new")
    stage.run(programs["calls"], "open", makes / "absent")
    stage.run(programs["calls"], "mkdir", makes / "sub")
    assert names(stage) == []


@uses("open")
def test_the_names_in_a_directory_for_everybody_are_not_noted(
    stage: Stage, programs, makes: pathlib.Path
):
    makes.chmod(0o1777)
    os.utime(makes, (1, 1))
    stage.run(programs["calls"], "open", makes / "new", "new")
    assert names(stage) == []


LISTS_IN_A_HOOK = """
import sys
own = lib.watch_own_listing
def hook(event, given):
    if event == "open":
        own(1), os.listdir("makes"), own(0)
sys.addaudithook(hook)
"""


@uses("creat", "watch_note")
def test_the_names_from_before_what_python_announces_are_not_noted(
    library: str, makes: pathlib.Path
):
    """Its own hooks look at these. A process that the stage forked tells the library."""
    for stage, noted in (
        ("open('makes/new', 'w')", False),
        (LISTS_IN_A_HOOK + "open('makes/new', 'w')", False),
        ("ctypes.CDLL(None).creat(b'makes/new', 0o644)", True),
        # Python announces the first and does not call the kernel for it, and says nothing of the second.
        ("open('other', opener=lambda *_: os.dup(0)); os.mkfifo('makes/new')", True),
        ("lib.watch_note(b'w', os.path.abspath('makes/new').encode())", True),
        ("lib.watch_note(b'r', os.path.abspath('makes/new').encode())", False),
    ):
        (makes / "new").unlink(missing_ok=True)
        os.utime(makes, (1, 1))
        (notes, _), _ = host(library, makes.parent, stage)
        folders = [text.split("\0")[0] for kind, text in notes if kind == "n"]
        assert folders == [str(makes)] * noted, stage


@pytest.mark.parametrize("function", ["getenv", "secure_getenv"])
def test_a_variable_asked_for_is_noted(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    stage.run(programs["calls"], function, "WATCH_TEST_VARIABLE", cwd=tmp_path)
    assert stage.kinds("v") == ["WATCH_TEST_VARIABLE"]


@pytest.mark.parametrize("function", ["chdir", "fchdir"])
@uses("open")
def test_a_relative_name_in_another_directory_is_another_file(
    function: str, stage: Stage, programs, tmp_path
):
    for place in (tmp_path, tmp_path / "in"):
        place.mkdir(exist_ok=True)
        (place / "file.txt").write_text("")
    assert stage.run(programs["calls"], function, "in", "file.txt", cwd=tmp_path).stdout == "0 0\n"
    opened = stage.kinds("r")
    assert str(tmp_path / "file.txt") in opened and str(tmp_path / "in/file.txt") in opened


@uses("open")
def test_a_relative_name_after_its_directory_was_renamed(stage: Stage, programs, tmp_path):
    (tmp_path / "before").mkdir()
    (tmp_path / "before/file.txt").write_text("")
    found = stage.run(programs["calls"], "cwd-renamed", tmp_path / "before", tmp_path / "after")
    assert found.stdout == "0 0\n"
    opened = stage.kinds("r")
    assert (
        str(tmp_path / "before/file.txt") in opened and str(tmp_path / "after/file.txt") in opened
    )


@uses("open")
def test_a_relative_name_in_a_removed_directory_is_lost(stage: Stage, programs, tmp_path):
    (tmp_path / "gone").mkdir()
    assert stage.run(programs["calls"], "cwd-removed", tmp_path / "gone").stdout == "-1 2\n"
    notes, lost = stage.read()
    assert [note for note in notes if note[1].endswith("file.txt")] == [] and lost == 1


@uses("open")
def test_a_relative_name_in_the_root(stage: Stage, programs, tmp_path):
    name = f"absent-{tmp_path.name}"
    stage.run(programs["calls"], "open", name, cwd="/")
    assert f"/{name}" in stage.kinds("u") and f"//{name}" not in stage.kinds("u")


@uses("old_realpath", "old_posix_spawn", "old_posix_spawnp")
def test_a_function_of_an_older_version_is_that_version(stage: Stage, programs, tmp_path):
    (tmp_path / "file.txt").write_text("")
    (tmp_path / "script").write_text("true\n")
    (tmp_path / "script").chmod(0o755)
    assert (
        stage.run(programs["calls"], "old_realpath", "file.txt", cwd=tmp_path).stdout == "-1 22\n"
    )
    found = stage.run(programs["calls"], "old_realpath-buffer", "file.txt", cwd=tmp_path)
    assert found.stdout == "0 0\n"
    of_it = [path for path in stage.kinds("l") if path == str(tmp_path / "file.txt")]
    assert len(of_it) == 2 * 2  # as a part of the way and as the path, also where it was refused
    for way in ("posix_spawn", "posix_spawnp"):
        found = stage.run(programs["calls"], f"old_{way}", "./script", cwd=tmp_path)
        assert found.stdout == "0 0\n"
        assert stage.run(programs["calls"], way, "./script", cwd=tmp_path).stdout == "-1 8\n"
    assert sum(kind == "S" for kind, _ in stage.read()[0]) == 2


SYSCALLS = {
    "syscall-open": ("r", "file.txt", ""),
    "syscall-openat": ("r", "file.txt", ""),
    "syscall-openat2": ("r", "file.txt", ""),
    "syscall-creat": ("w", "new.txt", ""),
    "syscall-stat": ("s", "absent", ""),
    "syscall-newfstatat": ("s", "absent", ""),
    "syscall-readlink": ("l", "link", ""),
    "syscall-mkdir": ("m", "folder", ""),
    "syscall-rename": ("w", "file.txt", "renamed"),
    "syscall-renameat": ("w", "file.txt", "renamed"),
    "syscall-renameat2": ("w", "file.txt", "renamed"),
    "syscall-unlink": ("g", "file.txt", ""),
    "syscall-unlinkat": ("g", "file.txt", ""),
    "syscall-rmdir": ("g", "listed", ""),
    "syscall-link": ("w", "file.txt", "linked"),
    "syscall-symlinkat": ("w", "file.txt", "linked"),
    "syscall-getdents64": ("d", "listed", ""),
}


@pytest.mark.parametrize("how", sorted(SYSCALLS))
@uses("syscall")
def test_syscall_with_a_number_of_these_calls_is_noted(
    how: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    kind, path, second = SYSCALLS[how]
    (tmp_path / "file.txt").write_text("")
    (tmp_path / "link").symlink_to("file.txt")
    (tmp_path / "listed").mkdir()
    assert (
        stage.run(programs["calls"], how, path, second, cwd=tmp_path).stdout == "0 0\n"
        or kind == "s"
    )
    assert str(tmp_path / (second or path)) in stage.kinds(kind)
    removed = str(tmp_path / path) in stage.kinds("g")
    assert removed == (kind == "g" or how.startswith("syscall-rename"))


@uses("syscall")
def test_syscall_with_another_number_goes_through(stage: Stage, programs, tmp_path: pathlib.Path):
    assert stage.run(programs["calls"], "syscall-getpid", "-", cwd=tmp_path).stdout == "0 0\n"


# Programs: each way to start one hands on the library, and says so.

STARTS = {
    "execve": "X",
    "execv": "X",
    "execvp": "X",
    "execvpe": "X",
    "execl": "X",
    "execlp": "X",
    "execle": "X",
    "fexecve": "X",
    "execveat": "X",
    "posix_spawn": "S",
    "posix_spawnp": "S",
    "pidfd_spawn": "S",
    "pidfd_spawnp": "S",
}


@pytest.mark.parametrize("function", sorted(STARTS))
@uses("open")
def test_a_started_program_has_the_library(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    version = os.confstr("CS_GNU_LIBC_VERSION") or ""
    if function.startswith("pidfd") and tuple(map(int, version.split()[-1].split("."))) < (2, 39):
        pytest.skip(f"{version} has no {function}")
    (tmp_path / "file.txt").write_text("text")
    calls = tmp_path / "bin/calls"
    calls.parent.mkdir()
    shutil.copy(programs["calls"], calls)
    # Below `bin`, which is the directory that `execveat` is given and the one place along PATH.
    program = "calls" if function.endswith("p") or function == "execveat" else str(calls)
    found = stage.run(
        programs["start"],
        function,
        program,
        "open",
        "file.txt",
        cwd=tmp_path,
        env={"PATH": str(calls.parent)},
    )
    assert found.stdout == "0 0\n"
    notes = stage.read()[0]
    [(process, _, started)] = [t.partition(" ") for kind, t in notes if kind == STARTS[function]]
    assert started == str(calls)
    assert ("r", str(tmp_path / "file.txt")) in notes
    processes = [text.partition(" ")[0] for kind, text in notes if kind == "P"]
    assert len(processes) == 2 and process == processes[-1]


@pytest.mark.parametrize("how", ["syscall-execve", "syscall-execveat", "vfork"])
@uses("open", "syscall", "execve")
def test_a_program_started_past_the_functions_has_the_library(
    how: str, stage: Stage, programs, tmp_path
):
    (tmp_path / "file.txt").write_text("text")
    found = stage.run(programs["start"], how, programs["calls"], "open", "file.txt", cwd=tmp_path)
    assert found.stdout == "0 0\n"
    assert ("r", str(tmp_path / "file.txt")) in stage.read()[0]


@pytest.mark.parametrize("function", ["system", "popen"])
@uses("open")
def test_a_shell_is_noted_and_has_the_library(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("text")
    found = stage.run(
        programs["start"], function, f"{programs['calls']} open file.txt", cwd=tmp_path
    )
    assert found.stdout == "0 0\n"
    notes = stage.read()[0]
    assert [text.split()[1] for kind, text in notes if kind == "C"] == ["/bin/sh"]
    assert ("r", str(tmp_path / "file.txt")) in notes


@uses("execve")
def test_a_program_that_did_not_start_is_noted(stage: Stage, programs, tmp_path: pathlib.Path):
    found = stage.run(programs["start"], "execve", tmp_path / "absent", check=False)
    assert found.returncode != 0
    assert stage.kinds("X")[0].endswith(" " + str(tmp_path / "absent"))
    assert stage.kinds("x")[0].endswith(" " + str(tmp_path / "absent"))


@pytest.mark.parametrize("function", ["execvp", "posix_spawnp"])
def test_a_name_that_path_gives_nowhere_is_noted(
    function: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    stage.run(
        programs["start"], function, "no-such-program", check=False, env={"PATH": str(tmp_path)}
    )
    assert stage.kinds("p") == ["no-such-program"]


@pytest.mark.parametrize("variables", ["-e", "-p"])
@uses("execve", "open")
def test_a_program_gets_the_library_back_with_any_variables(
    variables: str, stage: Stage, programs, tmp_path
):
    (tmp_path / "file.txt").write_text("text")
    given = ["-p", "/nonexistent-library.so"] if variables == "-p" else ["-e"]
    found = stage.run(
        programs["start"], *given, "execve", programs["calls"], "open", "file.txt", cwd=tmp_path
    )
    assert found.stdout == "0 0\n"
    assert ("r", str(tmp_path / "file.txt")) in stage.read()[0]


def names_in(lines: list[str]) -> set[str]:
    """Of what `env` prints. The values must not be in an assert, since pytest prints it."""
    return {line.partition("=")[0] for line in lines}


@uses("execve", "getenv")
def test_a_started_program_does_not_see_the_library(stage: Stage, programs, tmp_path: pathlib.Path):
    found = stage.run(programs["start"], "-p", "/theirs.so", "execve", "/usr/bin/env", cwd=tmp_path)
    lines = found.stdout.splitlines()
    is_theirs = "LD_PRELOAD=/theirs.so" in lines
    assert is_theirs, "LD_PRELOAD has another value"
    assert "INCREMENTAL_WATCH" not in names_in(lines)


@uses("posix_spawn")
def test_the_words_of_a_container_are_noted(stage: Stage, programs, tmp_path: pathlib.Path):
    stage.run(
        programs["start"], "posix_spawn", programs["docker"], "run", "--rm", "image", cwd=tmp_path
    )
    assert stage.kinds("A") == [f"{programs['docker']}\x1frun\x1f--rm\x1fimage"]


# Programs that the library can't hear are named.

KINDS = {
    "static": "it does not load the C library",
    "own": "its machine code calls the kernel itself",
    "old": "its machine code calls the kernel itself",
    "told": "its machine code calls the kernel itself",
    "go_cat": "it is a program of Go and calls the kernel itself",
    "bits32": "it is a program of 32 bits or for another machine",
    "musl": "it loads another C library",
    "asan": "its sanitizer's library has to come before any other",
}


@pytest.mark.parametrize("kind", sorted(KINDS))
@uses("posix_spawn")
def test_a_program_that_can_not_be_heard_is_named(
    kind: str, stage: Stage, programs, tmp_path: pathlib.Path
):
    if kind not in programs:
        pytest.skip(f"no {kind} here")
    (tmp_path / "file.txt").write_text("text")
    stage.run(
        programs["start"],
        "posix_spawn",
        programs[kind],
        "cat",
        tmp_path / "file.txt",
        check=kind != "musl",
        env={"ASAN_OPTIONS": "detect_leaks=0"},
    )
    assert stage.kinds("U") == [f"{programs[kind]}: {KINDS[kind]}"]


@uses("posix_spawn")
def test_a_program_with_more_rights_is_named(stage: Stage, programs, tmp_path: pathlib.Path):
    rights = next(
        (
            p
            for p in ("/usr/bin/passwd", "/usr/bin/su")
            if os.path.exists(p) and os.stat(p).st_uid != os.getuid()
        ),
        None,
    )
    if rights is None or not os.stat(rights).st_mode & 0o4000:
        pytest.skip("no program here that has the setuid bit of another user")
    stage.run(programs["start"], "posix_spawn", rights, "--help", check=False)
    assert stage.kinds("U") == [f"{rights}: it has more rights than its user"]


@uses("posix_spawn", "execve", "open")
def test_a_static_program_hands_the_library_on(stage: Stage, programs, tmp_path: pathlib.Path):
    (tmp_path / "file.txt").write_text("text")
    stage.run(
        programs["start"],
        "posix_spawn",
        programs["static"],
        "run",
        programs["calls"],
        "open",
        "file.txt",
        cwd=tmp_path,
    )
    assert ("r", str(tmp_path / "file.txt")) in stage.read()[0]


@uses("posix_spawn")
def test_a_script_is_named_by_its_interpreter(stage: Stage, programs, tmp_path: pathlib.Path):
    script = tmp_path / "script"
    script.write_text(f"#!{programs['static']} cat\n")
    script.chmod(0o755)
    stage.run(programs["start"], "posix_spawn", script, cwd=tmp_path, check=False)
    notes = stage.read()[0]
    assert ("U", f"{script}: it does not load the C library") in notes
    assert ("r", str(programs["static"])) in notes


# Libraries whose machine code calls the kernel itself (L), and libraries that are not installed, whose content the loader
# reads (r).


@uses("posix_spawn")
def test_a_library_of_a_started_program_with_own_calls_is_named(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("text")
    found = stage.run(
        programs["start"], "posix_spawn", programs["uses"], "linked", tmp_path / "file.txt"
    )
    assert found.stdout == "text"
    assert stage.kinds("L") == [str(programs["libown.so"])]


@uses("posix_spawn")
def test_a_library_loaded_later_by_a_started_program_is_named(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("text")
    found = stage.run(
        programs["start"],
        "posix_spawn",
        programs["uses_plain"],
        "loaded",
        programs["libown.so"],
        tmp_path / "file.txt",
    )
    assert found.stdout == "text"
    assert stage.kinds("L") == [str(programs["libown.so"])]


@uses("watch_end")
def test_a_library_with_own_calls_loaded_by_the_stage_is_named(
    library: str, programs, tmp_path: pathlib.Path
):
    (notes, lost), _ = host(
        library,
        tmp_path,
        f"import ctypes; ctypes.CDLL({str(programs['libown.so'])!r}); ctypes.CDLL('libm.so.6')",
    )
    assert [text for kind, text in notes if kind == "L"] == [str(programs["libown.so"])]


@uses("watch_begin")
def test_the_mark_is_found_wherever_it_stands(tmp_path: pathlib.Path):
    looks = compile_c(tmp_path / "looks", PROGRAMS / "mark_places.c")
    done = subprocess.run([looks], capture_output=True, text=True)
    assert (done.returncode, done.stdout) == (0, "31821\n")


def installed(path: str) -> bool:
    return path.startswith(("/usr/", "/lib/", "/lib64/"))


@uses("posix_spawn")
def test_a_library_of_the_project_that_a_started_program_loads_is_read(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("text")
    found = stage.run(
        programs["start"], "posix_spawn", programs["uses_plain"], "linked", tmp_path / "file.txt"
    )
    assert found.stdout == "text"
    libraries = [text for text in stage.kinds("r") if text.endswith(".so") or ".so." in text]
    assert str(programs["libplain.so"]) in libraries
    assert [path for path in libraries if installed(path)] == []
    assert stage.kinds("L") == []


@uses("watch_begin", "watch_end")
def test_a_library_of_the_project_that_the_stage_loads_is_read_in_each_stage(
    library: str, programs, tmp_path: pathlib.Path
):
    shutil.copy(programs["libplain.so"], tmp_path / "fast.so")
    (first, _), _ = host(
        library,
        tmp_path,
        """
        import ctypes
        ctypes.CDLL("./fast.so")
        ctypes.CDLL("libz.so.1")
        lib.watch_end()
        assert lib.watch_begin(b"second.notes") == 0
        """,
    )
    second, _ = read(str(tmp_path / "second.notes"))
    for notes in (first, second):
        libraries = [text for kind, text in notes if kind == "r" and ".so" in text]
        assert str(tmp_path / "fast.so") in map(os.path.normpath, libraries)
        assert [path for path in libraries if installed(path)] == []


# What Python calls.


@uses("watch_begin")
def test_watch_begin_makes_the_notes_anew(watcher: Watcher, tmp_path: pathlib.Path):
    notes = tmp_path / "notes"
    notes.write_bytes(b"old" * 100_000)
    assert watcher.begin(notes) == 0
    watcher.end()
    data = notes.read_bytes()
    assert data[:8] == b"WATCH\0\0\1"
    assert struct.unpack_from("<QQ", data, READY) == (len(data), 0) and len(data) < 300_000
    found, lost = read(str(notes))
    assert lost == 0
    assert {kind for kind, _ in found} <= {"r", "L"}
    assert all(".so" in path for _, path in found)


@uses("watch_begin")
def test_watch_begin_says_why_it_can_not(watcher: Watcher, tmp_path: pathlib.Path):
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o555)
    assert watcher.begin(closed / "notes") == 13
    assert watcher.begin(tmp_path / "absent/notes") == 2


@uses("watch_end", "posix_spawn")
def test_after_watch_end_a_program_gets_no_library(library: str, programs, tmp_path: pathlib.Path):
    (notes, _), out = host(
        library,
        tmp_path,
        f"""
        lib.watch_end()
        import subprocess
        print(subprocess.run([{str(programs["start"])!r}, "posix_spawn", "/usr/bin/env"], capture_output=True, text=True).stdout)
        """,
    )
    assert notes == []
    names = names_in(out.splitlines())
    assert "PATH" in names
    assert names.isdisjoint({"LD_PRELOAD", "INCREMENTAL_WATCH"})


@uses("watch_note")
def test_watch_note_takes_any_kind(library: str, tmp_path: pathlib.Path):
    (notes, _), _ = host(
        library,
        tmp_path,
        """
        child = os.fork()
        if child == 0:
            lib.watch_note(b"q", b"what the hook of a child heard")
            lib.watch_note(b"q", b"what the hook of a child heard")
            lib.watch_note(b"f", b"/a/path")
            os._exit(0)
        os.waitpid(child, 0)
        """,
    )
    assert [note for note in notes if note[0] in "qf"] == [
        ("q", "what the hook of a child heard"),
        ("f", "/a/path"),
    ]


@uses("watch_note")
def test_watch_note_notes_a_path_again_after_its_removal(library: str, tmp_path: pathlib.Path):
    path = str(tmp_path / "again")
    (notes, _), _ = host(
        library,
        tmp_path,
        f"""
        child = os.fork()
        if child == 0:
            for kind in b"wgwgmgm":
                lib.watch_note(bytes([kind]), {path!r}.encode())
            os._exit(0)
        os.waitpid(child, 0)
        """,
    )
    assert [kind for kind, text in notes if text == path] == list("wgwgmgm")


@uses("watch_keep", "posix_spawn")
def test_watch_keep_keeps_the_answers_from_one_run_to_the_next(
    library: str, programs, tmp_path: pathlib.Path
):
    keep = tmp_path / "kept"
    keep.mkdir()
    stage = f"""
        import subprocess
        assert lib.watch_keep({str(keep).encode()!r}) == 0
        subprocess.run([{str(programs["start"])!r}, "posix_spawn", {str(programs["own"])!r}, "cat", "/dev/null"])
        """
    (notes, _), _ = host(library, tmp_path, stage)
    assert [text for kind, text in notes if kind == "U"] == [
        f"{programs['own']}: its machine code calls the kernel itself"
    ]
    answers = struct.unpack(
        f"<{(keep / 'known').stat().st_size // 8}Q", (keep / "known").read_bytes()
    )
    assert answers
    (keep / "known").write_bytes(struct.pack(f"<{len(answers)}Q", *(a & ~7 | 1 for a in answers)))
    (notes, _), _ = host(library, tmp_path, stage)
    assert [text for kind, text in notes if kind == "U"] == []


@uses("watch_keep", "watch_end")
def test_what_another_process_found_since_counts_too(
    library: str, programs, tmp_path: pathlib.Path
):
    """The workers of a run start together, so none of them finds a file as it starts."""
    keep = tmp_path / "kept"
    keep.mkdir()
    stage = f"""
        import ctypes
        assert lib.watch_keep({str(keep).encode()!r}) == 0
        MEANWHILE
        ctypes.CDLL({str(programs["libown.so"])!r})
        """
    named = [str(programs["libown.so"])]
    (notes, _), _ = host(library, tmp_path, stage.replace("MEANWHILE", "pass"))
    assert [text for kind, text in notes if kind == "L"] == named
    known = (keep / "known").read_bytes()
    answers = struct.unpack(f"<{len(known) // 8}Q", known)
    (keep / "known").unlink()
    (keep / "other").write_bytes(
        struct.pack(f"<{len(answers)}Q", *(a & ~7 | 1 for a in answers))  # that each is heard
    )
    other = f"os.rename({str(keep / 'other')!r}, {str(keep / 'known')!r})"
    (notes, _), _ = host(library, tmp_path, stage.replace("MEANWHILE", other))
    assert [text for kind, text in notes if kind == "L"] == []


# The process of the stage: what Python's own hooks hear is left out, the rest is not.


@uses("open", "fopen", "opendir")
def test_what_python_announces_is_left_out_and_c_code_is_not(library: str, tmp_path: pathlib.Path):
    (tmp_path / "words.txt").write_text("words")
    (tmp_path / "module_here.py").write_text("X = 1")
    (notes, _), _ = host(
        library,
        tmp_path,
        """
        import ctypes, sys
        sys.addaudithook(lambda event, args: event in ("open", "os.listdir") and sys._getframe())
        sys.path.insert(0, os.getcwd())
        import module_here
        open("words.txt").read()
        os.listdir(".")
        sys._getframe()
        ctypes.CDLL(None).open(b"words.txt", 0)
        """,
    )
    assert [n for n in notes if n[0] in "rwbd"] == [("r", str(tmp_path / "words.txt"))]


@uses("unlink", "unlinkat", "rmdir", "rename")
def test_a_removal_that_python_announces_is_left_out_and_others_are_not(
    library: str, tmp_path: pathlib.Path
):
    for name in ("a.txt", "b.txt", "c.txt", "d.txt"):
        (tmp_path / name).write_text("")
    (tmp_path / "folder").mkdir()
    (notes, _), _ = host(
        library,
        tmp_path,
        """
        os.remove("a.txt")
        os.rmdir("folder")
        os.rename("b.txt", "moved.txt")
        os.unlink("c.txt", dir_fd=os.open(".", os.O_RDONLY))
        ctypes.CDLL(None).unlink(b"d.txt")
        """,
    )
    assert [n for n in notes if n[0] in "gw"] == [("g", str(tmp_path / "d.txt"))]


@uses("truncate")
def test_a_cut_that_python_announces_is_left_out_and_others_are_not(
    library: str, tmp_path: pathlib.Path
):
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("text")
    (notes, _), _ = host(
        library,
        tmp_path,
        """
        os.truncate("a.txt", 1)
        ctypes.CDLL(None).truncate(b"b.txt", ctypes.c_long(1))
        """,
    )
    assert [n for n in notes if n[0] in "wb"] == [("b", str(tmp_path / "b.txt"))]


@uses("stat", "lstat", "fstatat", "opendir")
@pytest.mark.parametrize("is_told", [True, False])
def test_a_look_of_python_is_left_out_where_somebody_tells_of_it(
    is_told: bool, library: str, tmp_path: pathlib.Path
):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/plugin.py").write_text("")
    look = """
    tells, _ = told_look(lib) if TOLD else (lambda look, *given, **named: look(*given, **named), None)
    here, entry = os.open("d", os.O_RDONLY), next(os.scandir("d"))
    for look, *path in (
        (os.stat, "d/plugin.py"), (os.lstat, "d/none"), (os.access, "d/none.txt", 4), (os.DirEntry.stat, entry),
        (os.stat, b"d"), (os.lstat, "d/no"), (os.stat, "n", here),
    ):
        try:
            tells(look, *path) if path[0] != "n" else tells(look, path[0], dir_fd=here)
        except FileNotFoundError:
            pass
    """
    (notes, _), _ = host(library, tmp_path, look.replace("TOLD", str(is_told)))
    asked = [] if is_told else ["d", "d/n", "d/no", "d/none", "d/none.txt", "d/plugin.py"]
    assert sorted({n[1] for n in notes if n[0] in "sl"}) == [str(tmp_path / name) for name in asked]


@uses("access", "watch_told_look", "watch_looks")
def test_what_c_code_asks_after_python_is_noted(library: str, tmp_path: pathlib.Path):
    """The mark of a look that somebody tells of, or that Python announced, is for that look. The
    interpreter's own file asks too: past `os`, and with `ctypes` where that is built into it."""
    after = """
    import posix
    c, (tells, _) = ctypes.CDLL(None), told_look(lib)
    lib.watch_looks.restype = ctypes.c_uint64
    for who, ask in ((b"c", c.access), (b"python", posix.access)):
        def asks(name, before=lib.watch_looks()):
            ask(who + name, 0)
            assert lib.watch_looks() > before
        asks(b"-first")
        tells(os.stat, "."), asks(b"-after-a-look")
        tells(len, "."), asks(b"-after-no-look")
        os.chmod(".", 0o755), asks(b"-after-a-chmod")
        open("made", "w").close(), asks(b"-after-an-open")
    """
    (notes, _), _ = host(library, tmp_path, after)
    when = ["after-a-chmod", "after-a-look", "after-an-open", "after-no-look", "first"]
    asked = [str(tmp_path / f"{who}-{one}") for who in ("c", "python") for one in when]
    assert sorted({n[1] for n in notes if n[0] == "s"}) == asked


@uses("watch_begin")
def test_an_event_of_somebody_else_that_has_a_name_of_python_s_is_none(
    library: str, tmp_path: pathlib.Path
):
    events = """
    for name in ("open", "os.listdir", "os.mkdir", "os.rename", "os.chmod"):
        for given in ((), (1,), (None, None), (b"\\xff", object()), ("\\udcff", 2**80, 2**80)):
            sys.audit(name, *given)
    print("lives")
    """
    assert host(library, tmp_path, events)[1] == "lives\n"


INSIDE = {
    "tzset": ("tzset()", "TZ"),
    "localtime": ("localtime(ctypes.byref(ctypes.c_long(9)))", "TZ"),
    "localtime_r": ("localtime_r(ctypes.byref(ctypes.c_long(9)), room)", "TZ"),
    "mktime": ("mktime(room)", "TZ"),
    "setmntent": ("setmntent(os.environb[b'FILE'], b'r')", "FILE"),
}


@pytest.mark.parametrize("function", INSIDE)
@pytest.mark.parametrize("name", ["there", "none"])
def test_a_file_that_the_c_library_opens_inside_itself_is_noted(
    name: str, function: str, library: str, tmp_path: pathlib.Path
):
    call, variable = INSIDE[function]
    (tmp_path / "there").write_text("")
    path = str(tmp_path / name)
    stage = f"room = ctypes.create_string_buffer(256); ctypes.CDLL(None).{call}"
    (notes, _), _ = host(library, tmp_path, stage, **{variable: path})
    assert [n[0] for n in notes if n[1] == path] == ["r" if name == "there" else "s"]


@uses("tzset")
def test_a_time_zone_is_looked_for_where_a_variable_says(library: str, tmp_path: pathlib.Path):
    (tmp_path / "Own").write_text("")
    stage = "ctypes.CDLL(None).tzset()"
    (notes, _), _ = host(library, tmp_path, stage, TZ=":Own", TZDIR=str(tmp_path))
    assert [n[0] for n in notes if n[1] == str(tmp_path / "Own")] == ["r"]


LOOKS_ITSELF = {
    "setlocale": "setlocale(6, b'xx_XX.UTF-8')",
    "bindtextdomain": "bindtextdomain(b'own', os.environb[b'LOCPATH'])",
}


@pytest.mark.parametrize("function", LOOKS_ITSELF)
def test_where_the_c_library_looks_for_files_itself_is_said(
    function: str, library: str, tmp_path: pathlib.Path
):
    stage = f"ctypes.CDLL(None).{LOOKS_ITSELF[function]}"
    (notes, _), _ = host(library, tmp_path, stage, LOCPATH=str(tmp_path))
    assert [n[1].partition(": ")[0] for n in notes if n[0] == "U"] == [str(tmp_path)]


@uses("openat", "fdopendir", "mkdirat", "renameat", "linkat", "symlinkat", "unlinkat")
def test_what_python_announced_from_an_open_directory_is_left_out(
    library: str, tmp_path: pathlib.Path
):
    (tmp_path / "d").mkdir()
    (tmp_path / "d/a.txt").write_text("a")
    look = """
    here = os.open("d", os.O_RDONLY)
    os.close(os.open("a.txt", os.O_RDONLY, dir_fd=here))
    os.listdir(here), list(os.scandir(here))
    os.mkdir("new", dir_fd=here)
    os.rmdir("new", dir_fd=here)
    os.link("a.txt", "b.txt", src_dir_fd=here, dst_dir_fd=here)
    os.rename("b.txt", "c.txt", src_dir_fd=here, dst_dir_fd=here)
    os.symlink("a.txt", "link", dir_fd=here)
    os.remove("c.txt", dir_fd=here)
    """
    (notes, _), _ = host(library, tmp_path, look)
    one_file = f"{tmp_path}/d/a.txt\0{tmp_path}/d/b.txt"
    assert [n for n in notes if str(tmp_path) in n[1]] == [("H", one_file)]


POOL = (
    "import multiprocessing, sys\nsys.path.insert(0, '.')\nimport {module}\n"
    "if __name__ == '__main__':\n"
    "    with multiprocessing.get_context('spawn').Pool(1) as pool:\n"
    "        pool.map({module}.same, [1])\n"
)

# As a library asks for its version, and one that looks for its plug-ins: importlib.metadata lists each place of sys.path.
PACKAGES = """import importlib.metadata
try:
    importlib.metadata.version("a-package-that-is-not-there")
except importlib.metadata.PackageNotFoundError:
    list(importlib.metadata.distributions())
"""

# case: (the program's file, its code, the directory of the project that it lists, the module that it reads)
STARTED_PYTHON = {
    "tool": ("tool.py", "import helper\n", None, "helper.py"),
    "pool": ("pool.py", POOL.format(module="helper"), None, "helper.py"),
    "package": ("tool.py", "import lib.helpers\n", None, "lib/helpers.py"),
    "package-pool": ("pool.py", POOL.format(module="lib.helpers"), None, "lib/helpers.py"),
    "import-module": (
        "tool.py",
        "import importlib\nimportlib.import_module('lib.helpers')\n",
        None,
        "lib/helpers.py",
    ),
    "listdir": ("tool.py", "import helper, os\nos.listdir('.')\n", ".", "helper.py"),
    "listdir-first-in-a-module": ("tool.py", "import lister\n", ".", "lister.py"),
    "listdir-after-failed-import": (
        "tool.py",
        "import os\ntry:\n    import absent_module\nexcept ImportError:\n    pass\nos.listdir({root!r})\n",
        ".",
        None,
    ),
    "installed-packages": ("tool.py", "import helper\n" + PACKAGES, None, "helper.py"),
    "installed-packages-of-the-backport": ("tool.py", "import importlib_metadata\n", None, None),
    "listdir-after-installed-packages": (
        "tool.py",
        PACKAGES + "import os\nos.listdir('.')\n",
        ".",
        None,
    ),
}


@pytest.mark.parametrize("case", sorted(STARTED_PYTHON))
@uses("opendir")
def test_a_started_python_lists_the_project_only_where_its_code_does(
    case: str, stage: Stage, tmp_path: pathlib.Path
):
    name, code, listed, read = STARTED_PYTHON[case]
    root = tmp_path / "project"
    (root / "lib").mkdir(parents=True)
    (root / "helper.py").write_text("def same(x):\n    return x\n")
    (root / "lib/__init__.py").write_text("")
    (root / "lib/helpers.py").write_text("def same(x):\n    return x\n")
    (root / "lister.py").write_text(f"__import__('os').listdir({str(root)!r})\n")
    (root / "importlib_metadata").mkdir()
    (root / "importlib_metadata/__init__.py").write_text("__import__('os').listdir('.')\n")
    (root / name).write_text(code.format(root=str(root)))
    stage.run(sys.executable, name, cwd=root)
    own = stage.kinds("D")
    project = [
        path for path in stage.kinds("d") + own if path == str(root) or path.startswith(f"{root}/")
    ]
    assert project == ([] if listed is None else [os.path.normpath(root / listed)])
    assert all(path in own for path in project), "its own code asked for it"
    assert read is None or str(root / read) in stage.kinds("r")


@pytest.mark.parametrize(
    "code", [PACKAGES, "import importlib_metadata\n"], ids=["stdlib", "backport"]
)
@uses("opendir")
def test_a_started_python_that_looks_for_the_installed_packages_notes_each_place(
    code: str, stage: Stage, tmp_path: pathlib.Path
):
    """The reader compares what looks like a package there, and nothing else of the listing."""
    (tmp_path / "importlib_metadata").mkdir()
    (tmp_path / "importlib_metadata/__init__.py").write_text("__import__('os').listdir('.')\n")
    (tmp_path / "tool.py").write_text(code)
    stage.run(sys.executable, "tool.py", cwd=tmp_path)
    assert f"{tmp_path}/importlib.metadata" in stage.kinds("i")
    assert str(tmp_path) not in stage.kinds("d") + stage.kinds("D")


# case: (the program's code, the places noted for a module, the places not noted); helper.py is in the program's directory.
MODULES = {
    "missing": ("try:\n    import plugin\nexcept ImportError:\n    pass\n", ["{root}/plugin"], []),
    "find_spec": (
        "import importlib.util\nimportlib.util.find_spec('plugin')\n",
        ["{root}/plugin"],
        [],
    ),
    "before-another": (
        "import sys\nsys.path.insert(0, {first!r})\nimport helper\n",
        ["{first}/helper", "{root}/helper"],
        [],
    ),
    "found-first": (
        "import sys\nsys.path.append({second!r})\nimport helper\n",
        ["{root}/helper"],
        ["{second}/helper"],
    ),
}


@pytest.mark.parametrize("case", sorted(MODULES))
@uses("stat64")
def test_a_started_python_notes_each_place_where_it_looks_for_a_module(
    case: str, stage: Stage, tmp_path: pathlib.Path
):
    code, noted, not_noted = MODULES[case]
    places = {
        "root": str(tmp_path),
        "first": str(tmp_path / "first"),
        "second": str(tmp_path / "second"),
    }
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    (tmp_path / "helper.py").write_text("")
    (tmp_path / "tool.py").write_text(code.format(**places))
    assert stage.run(sys.executable, "tool.py", cwd=tmp_path).returncode == 0
    notes, _ = stage.read()
    modules = {text for kind, text in notes if kind in "ij"}
    # j says that nothing was there, and only of a place where that is so.
    there = {text for kind, text in notes if kind == "i" and text.startswith(places["root"])}
    assert there <= {places["root"] + "/helper", places["root"] + "/importlib.metadata"}
    assert places["root"] + "/helper" not in {text for kind, text in notes if kind == "j"}
    assert [
        place.format(**places) for place in noted if place.format(**places) not in modules
    ] == []
    assert [
        place.format(**places) for place in not_noted if place.format(**places) in modules
    ] == []


STAGE_WITH_A_PYTHON = """
import os, subprocess, sys
import incremental_watch as watch
root, scratch, order, code, library = sys.argv[1:]
watch.install(own=[], library=library)
watch.begin(root, scratch)
if order == "list-first":
    os.listdir(root)
subprocess.run([sys.executable, "-c", code], check=True)
if order == "start-first":
    os.listdir(root)
record = watch.finish_stage()
print(record["dirs"], "helper.py" in record["files"])
"""

# case: (when the stage lists the project, the code of the Python that it starts). That Python starts outside the project:
# as a Python starts, its imports list the directory that it starts in.
IMPORT = "import os, sys\nsys.path.insert(0, {root!r})\nimport helper\n"
LISTED_BESIDE_AN_IMPORT = {
    "stage-lists-first": ("list-first", IMPORT),
    "stage-starts-first": ("start-first", IMPORT),
    "python-imports-then-lists": ("", IMPORT + "os.listdir({root!r})\n"),
    "python-lists-then-imports": ("", "import os\nos.listdir({root!r})\n" + IMPORT),
}


@pytest.mark.parametrize("case", sorted(LISTED_BESIDE_AN_IMPORT))
@uses("opendir", "open64", "watch_note", "watch_keep", "watch_places", "watch_own_listing")
def test_a_listing_of_the_project_counts_beside_an_import_from_it(
    case: str, library: str, tmp_path: pathlib.Path
):
    root, scratch = tmp_path / "project", tmp_path / "scratch"
    root.mkdir()
    scratch.mkdir()
    (root / "helper.py").write_text("def same(x):\n    return x\n")
    order, code = LISTED_BESIDE_AN_IMPORT[case]
    given = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "PYTHONPATH"}}
    found = subprocess.run(
        [
            sys.executable,
            "-c",
            STAGE_WITH_A_PYTHON,
            root,
            scratch,
            order,
            code.format(root=str(root)),
            library,
        ],
        env=given | {"PYTHONPATH": str(CRATE)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert found.returncode == 0, found.stderr
    assert found.stdout == "['.'] True\n"


def standalone_python() -> str | None:
    """A Python whose C modules, sqlite among them, are compiled into the interpreter (python-build-standalone)."""
    given = os.environ.get("WATCH_STANDALONE_PYTHON")
    if given:
        return given
    if "_sqlite3" in sys.builtin_module_names:
        return sys.executable
    for found in sorted(
        pathlib.Path.home().glob(
            ".local/share/uv/python/cpython-3.1*-linux-x86_64-gnu/bin/python3.1?"
        )
    ):
        if (
            subprocess.run(
                [found, "-c", "import sys; sys.exit('_sqlite3' not in sys.builtin_module_names)"]
            ).returncode
            == 0
        ):
            return str(found)
    return None


@uses("open64")
def test_c_code_built_into_the_interpreter_is_heard(library: str, tmp_path: pathlib.Path):
    python = standalone_python()
    if python is None:
        pytest.skip("no Python with sqlite built into the interpreter (uv python install 3.13)")
    (tmp_path / "words.txt").write_text("words")
    (notes, _), _ = host(
        library,
        tmp_path,
        'import sqlite3; open("words.txt").read(); sqlite3.connect("data.db").execute("create table t(a)")',
        python=python,
    )
    opened = [n for n in notes if n[0] in "rwb" and n[1].startswith(str(tmp_path))]
    assert opened[:1] == [("b", str(tmp_path / "data.db"))]
    assert ("r", str(tmp_path / "words.txt")) not in notes


# A process that was not started with the library: its functions go into the tables of the libraries.

NEXT = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
extern int beside;
int next_open(const char *path) {
    int (*real)(const char *, int, ...) = (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, "open");
    return real && dlsym(RTLD_NEXT, "beside") == (void *)&beside ? real(path, O_RDONLY) : -2;
}
"""


@uses("watch_begin", "open", "dlsym")
def test_the_functions_go_into_the_tables_of_loaded_libraries(
    library: str, programs, tmp_path: pathlib.Path
):
    (tmp_path / "beside.c").write_text("int beside = 1;\n")
    (tmp_path / "next.c").write_text(NEXT)
    compile_c(tmp_path / "libbeside.so", "-shared", "-fPIC", tmp_path / "beside.c")
    compile_c(
        tmp_path / "libnext.so",
        "-shared",
        "-fPIC",
        tmp_path / "next.c",
        "-L",
        tmp_path,
        "-lbeside",
        "-Wl,-rpath,$ORIGIN",
    )
    (tmp_path / "words.txt").write_text("words")
    stage = f"""
        import ctypes, sqlite3
        lib = ctypes.CDLL({library!r})
        lib.watch_begin.argtypes = [ctypes.c_char_p]
        assert lib.watch_begin(b"late.notes") == 0
        nxt = ctypes.CDLL({str(tmp_path / "libnext.so")!r})
        ctypes.CDLL(None).open(b"words.txt", 0)
        print(nxt.next_open(b"by-next.txt"))
        sqlite3.connect("data.db").close()
        lib.watch_end()
        """
    given = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "INCREMENTAL_WATCH"}}
    found = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(stage)],
        cwd=tmp_path,
        env=given,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert found.returncode == 0, found.stderr
    assert int(found.stdout) == -1
    notes = read(str(tmp_path / "late.notes"))[0]
    opened = [n for n in notes if n[0] in "rb" and n[1].startswith(str(tmp_path))]
    assert ("r", str(tmp_path / "words.txt")) in opened
    assert ("r", str(tmp_path / "by-next.txt")) not in opened
    assert ("b", str(tmp_path / "data.db")) in opened
    assert ("r", str(tmp_path / "before-tables.txt")) not in opened


NO_CHANGE = """
import ctypes, sys
class Step(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("yes", ctypes.c_ubyte), ("no", ctypes.c_ubyte), ("k", ctypes.c_uint)]
class Steps(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ushort), ("steps", ctypes.POINTER(Step))]
RIGHTS, NUMBER, PROT_READ_WRITE, REFUSE, ALLOW = 32, 0, 3, 0x50000 | 13, 0x7FFF0000
steps = [(0x20, 0, 0, NUMBER), (0x15, 0, 3, MPROTECT), (0x20, 0, 0, RIGHTS)]
steps += [(0x15, 0, 1, PROT_READ_WRITE), (6, 0, 0, REFUSE), (6, 0, 0, ALLOW)]
libc = ctypes.CDLL(None, use_errno=True)
assert not libc.prctl(38, 1, 0, 0, 0)
assert not libc.prctl(22, 2, ctypes.byref(Steps(len(steps), (Step * len(steps))(*steps)))), ctypes.get_errno()
lib = ctypes.CDLL(sys.argv[1])
assert not lib.watch_begin(b"late.notes")
ctypes.CDLL("./own.so")
lib.watch_end()
"""


@uses("watch_begin", "dlopen")
def test_a_library_that_gets_to_a_function_in_another_way_is_said(library: str, tmp_path: pathlib.Path):
    """Not by the address in one place that the loader fills: here by one a little further on."""
    source = tmp_path / "own.c"
    source.write_text("#include <fcntl.h>\nchar *volatile near = (char *)open + 4;\n")
    compile_c(tmp_path / "own.so", "-shared", "-fPIC", source)
    (notes, _), _ = host(library, tmp_path, "ctypes.CDLL('./own.so')", itself=True)
    said = [text.replace("/./", "/") for kind, text in notes if kind == "U"]
    assert said == [f"{tmp_path}/own.so: its table of functions can't be changed"]


@uses("watch_begin", "dlopen")
def test_a_library_whose_table_cannot_be_opened_to_a_change_is_said(
    library: str, tmp_path: pathlib.Path
):
    """The kernel refuses it, as in a sandbox."""
    source = tmp_path / "own.c"
    source.write_text(
        "#include <fcntl.h>\nint own(void) { return open(\"words.txt\", O_RDONLY); }\n"
    )
    compile_c(tmp_path / "own.so", "-shared", "-fPIC", "-Wl,-z,relro,-z,now", source)
    number = {"x86_64": 10, "aarch64": 226}[os.uname().machine]
    given = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "INCREMENTAL_WATCH"}}
    stage = [sys.executable, "-c", f"MPROTECT = {number}\n{NO_CHANGE}", library]
    subprocess.run(stage, cwd=tmp_path, env=given, check=True, timeout=60)
    notes, _ = read(str(tmp_path / "late.notes"))
    said = [n[1].replace("/./", "/") for n in notes if n[0] == "U" and "own.so" in n[1]]
    assert f"{tmp_path}/own.so: its table of functions can't be changed" in said


LOADS = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
void *volatile got;  // so that the call does not come from the loader, which starts the library
void ask(void) { got = dlsym(RTLD_DEFAULT, "nothing"); }
void load_inner(void) { got = dlopen("./inner.so", RTLD_NOW); }
static void *loaded;
void begins(const char *name, int how) { loaded = dlopen(name, how); }
int uses(const char *name) { return ((int (*)(const char *))dlsym(loaded, "reads"))(name); }
#define SIGNS ((volatile int *)0x5000000000)
void may_wait(void) {
    int how = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
    got = mmap((void *)SIGNS, 4096, PROT_READ | PROT_WRITE, how, -1, 0);
}
/* As the C library loads the libraries that it needs itself: nobody hears that. */
void begins_unheard(const char *name, int how) {
    void *(*real)(const char *, int) = dlvsym(RTLD_DEFAULT, "dlopen", "GLIBC_2.34");
    loaded = real(name, how);
}
static int asks(struct dl_phdr_info *info, size_t size, void *state) {
    SIGNS[0] = 1;
    usleep(500000);
    got = dlsym(RTLD_DEFAULT, "nothing");
    return 1;
}
void walks(void) { dl_iterate_phdr(asks, NULL); }
static int is_long(struct dl_phdr_info *info, size_t size, void *state) {
    SIGNS[0] = 1;
    usleep(800000);
    return 1;
}
void walks_long(void) { dl_iterate_phdr(is_long, NULL); }
int waits(void) { return SIGNS[0]; }
void goes_on(void) { SIGNS[1] = 1; }
static void *load(void *name) { return dlopen(name, RTLD_NOW); }
int both(const char *first, const char *second) {
    pthread_t one, two;
    void *slow, *other;
    pthread_create(&one, 0, load, (void *)first);
    usleep(200000);
    pthread_create(&two, 0, load, (void *)second);
    pthread_join(one, &slow), pthread_join(two, &other);
    loaded = other;
    return slow && other;
}
static void *load_many(void *first) {
    long loaded = 0;
    for (long i = (long)first; i < 160; i += 8) {
        char name[32];
        snprintf(name, sizeof name, "./many%ld.so", i);
        void *library = dlopen(name, RTLD_NOW);
        int (*reads)(const char *) = library ? dlsym(library, "reads") : NULL;
        snprintf(name, sizeof name, "of-many%ld", i);
        loaded += reads && reads(name) < 0;
    }
    return (void *)loaded;
}
int many(void) {
    pthread_t all[8];
    long sum = 0;
    for (long i = 0; i < 8; i++) pthread_create(&all[i], 0, load_many, (void *)i);
    for (int i = 0; i < 8; i++) {
        void *loaded;
        pthread_join(all[i], &loaded), sum += (long)loaded;
    }
    return sum;
}
"""
# In its start `slow.so` is in the hands of the loader, which `other.so` waits for.
SLOW = """
#include <unistd.h>
void ask(void);
__attribute__((constructor)) static void start(void) { usleep(500000), ask(); }
"""
SLOW_LOADS = """
#include <unistd.h>
void load_inner(void);
__attribute__((constructor)) static void start(void) { usleep(500000), load_inner(); }
"""
OTHER = """
void load_inner(void);
__attribute__((constructor)) static void start(void) { load_inner(); }
"""
INNER = """
#include <fcntl.h>
int reads(const char *name) { return open(name, O_RDONLY); }
"""
# The loader fills all of these before the table of functions.
WIDE = INNER + "const void *more[60000] = {[0 ... 59999] = &more};"


@pytest.fixture
def loads(tmp_path: pathlib.Path) -> str:
    """The start of a stage that has these libraries, and `loads` with the functions that load them."""
    for name, text, *words in (
        ("loads.so", LOADS, "-pthread"),
        ("slow.so", SLOW),
        ("slow-loads.so", SLOW_LOADS),
        ("other.so", OTHER),
        ("inner.so", INNER, "-Wl,-z,relro,-z,now"),
        ("wide.so", WIDE, "-Wl,-z,relro,-z,now"),
    ):
        source = tmp_path / f"{name}.c"
        source.write_text(text)
        compile_c(tmp_path / name, "-shared", "-fPIC", source, *words)
    return "loads = ctypes.CDLL('./loads.so', mode=ctypes.RTLD_GLOBAL)"


@pytest.mark.parametrize("first", ["slow.so", "slow-loads.so"])
@uses("watch_begin", "dlopen", "dlsym")
def test_a_library_that_asks_or_loads_in_its_start_waits_for_nobody_who_loads_another(
    first: str, library: str, loads: str, tmp_path: pathlib.Path
):
    """Each would wait for the other. And who loads one can load one more in its start."""
    stage = f"""{loads}; print(loads.both(b'{first}', b"./other.so"))"""
    _, said = host(library, tmp_path, stage, itself=True, LD_LIBRARY_PATH=str(tmp_path))
    assert said == "1\n"


@uses("watch_begin", "dlsym")
def test_who_asks_for_a_function_in_a_walk_over_the_libraries_waits_for_no_stage(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """The loader's list is locked meanwhile, and a stage that begins or ends waits for it."""
    stage = f"""
        import threading
        {loads}
        loads.may_wait(), loads.begins(b"inner.so", os.RTLD_NOW)
        ends, waits = lib.watch_end, loads.waits
        thread = threading.Thread(target=loads.walks)
        thread.start()
        while thread.is_alive() and not waits():
            pass
        print(thread.is_alive())
        ends()
        thread.join()
        """
    _, said = host(library, tmp_path, stage, itself=True, LD_LIBRARY_PATH=str(tmp_path))
    assert said == "True\n"


@uses("watch_begin", "dlsym")
def test_who_waits_for_a_look_at_the_libraries_hears_that_it_is_over(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """The end of the stage waits for the walk, and who asks for a function waits for the end of the stage. Only after two
    seconds that one would go on by itself."""
    stage = f"""
        import threading, time
        {loads}
        loads.may_wait(), loads.begins(b"inner.so", os.RTLD_NOW)
        ends, waits, ask = lib.watch_end, loads.waits, loads.ask
        walk, end = threading.Thread(target=loads.walks_long), threading.Thread(target=ends)
        walk.start()
        while walk.is_alive() and not waits():
            pass
        end.start()
        time.sleep(0.2)
        print(walk.is_alive())
        at = time.monotonic()
        ask()
        print(0.2 < time.monotonic() - at < 1.8)
        end.join(), walk.join()
        """
    _, said = host(library, tmp_path, stage, itself=True, LD_LIBRARY_PATH=str(tmp_path))
    assert said == "True\nTrue\n"


@uses("watch_begin", "dlopen", "dlsym")
def test_a_library_that_waits_for_one_that_is_loaded_by_its_path_is_no_stranger(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """The first is there, and all of them have been looked at, before the loader begins with the one that is loaded by its
    name."""
    stage = f"""
        {loads}
        print(loads.both(b"./slow.so", b"inner.so"))
        print(loads.uses(b"of-inner"))
        """
    (notes, lost), said = host(library, tmp_path, stage, itself=True, LD_LIBRARY_PATH=str(tmp_path))
    assert (said, lost) == ("1\n-1\n", 0)
    assert {("r", str(tmp_path / "inner.so")), ("u", str(tmp_path / "of-inner"))} <= {*notes}
    assert [n for n in notes if n[0] == "U"] == []


@uses("watch_begin", "dlopen")
def test_threads_that_load_libraries_at_once(library: str, loads: str, tmp_path: pathlib.Path):
    """Each of them is connected, whoever found it."""
    for number in range(160):
        shutil.copy(tmp_path / "inner.so", tmp_path / f"many{number}.so")
    (notes, lost), said = host(library, tmp_path, f"{loads}; print(loads.many())", itself=True)
    assert (said, lost) == ("160\n", 0)
    assert len([n for n in notes if n[0] == "u" and "/of-many" in n[1]]) == 160
    assert [n for n in notes if n[0] == "U"] == []


# From here on the kernel writes no memory for this process: process_vm_writev is refused.
WRITES = {"x86_64": 311, "aarch64": 271}[platform.machine()]
NO_WRITES = """
import ctypes, struct
steps = [(0x20, 0, 0, 0), (0x15, 0, 1, {number}), (6, 0, 0, 0x50000 | 1), (6, 0, 0, 0x7FFF0000)]
program = ctypes.create_string_buffer(b"".join(struct.pack("<HBBI", *step) for step in steps))
steps = ctypes.create_string_buffer(struct.pack("<HxxxxxxQ", len(steps), ctypes.addressof(program)))
assert not ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) and not ctypes.CDLL(None).prctl(22, 2, steps)
"""


@pytest.mark.parametrize("writes", ["the kernel writes", "it refuses"])
@pytest.mark.parametrize("name", ["./wide.so", "wide.so"])
def test_a_stage_begins_and_ends_while_a_thread_loads_a_library(
    name: str, writes: str, library: str, loads: str, tmp_path: pathlib.Path
):
    """The loader fills the tables of functions meanwhile: whoever closes them before it ends the process."""
    refuses = NO_WRITES.format(number=WRITES) if writes == "it refuses" else ""
    stage = f"""
import threading, _ctypes
{refuses}
def load():
    for _ in range(60):
        _ctypes.dlclose(_ctypes.dlopen({name!r}, os.RTLD_NOW))
thread = threading.Thread(target=load)
thread.start()
while thread.is_alive():
    lib.watch_end(), lib.watch_begin(notes.encode())
{loads}
loads.begins(b"./inner.so", os.RTLD_NOW)
print(loads.uses(b"of-inner"))
"""
    (notes, lost), said = host(library, tmp_path, stage, itself=True, LD_LIBRARY_PATH=str(tmp_path))
    assert (said, lost) == ("-1\n", 0)
    assert ("u", str(tmp_path / "of-inner")) in notes


def test_a_function_at_a_small_address_leaves_its_library_no_stranger(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """The table of a library that the loader still fills looks the same there."""
    (tmp_path / "small.c").write_text("#ifdef LINKED\nint stat(void) { return 0; }\n#endif\n")
    compile_c(tmp_path / "small.so", "-shared", "-fPIC", "-fno-builtin", "-DLINKED", tmp_path / "small.c")
    source = tmp_path / "asks.c"
    source.write_text(INNER + "int stat(); void *asks(void) { return (void *)stat; }")
    words = ["-Wl,-z,relro,-z,now", "-L", tmp_path, "-l:small.so", "-Wl,-rpath,$ORIGIN"]
    compile_c(tmp_path / "asks.so", "-shared", "-fPIC", "-fno-builtin", source, *words)
    # The linker would copy such a function into the library that asks for it.
    compile_c(tmp_path / "small.so", "-shared", "-fPIC", tmp_path / "small.c", "-Wl,--defsym=stat=0x10")
    how = "os.RTLD_NOW | os.RTLD_DEEPBIND"
    stage = f"{loads}; loads.begins(b'./asks.so', {how}); print(loads.uses(b'of-asks'))"
    (notes, lost), said = host(library, tmp_path, stage, itself=True)
    assert (said, lost) == ("-1\n", 0)
    found = {(kind, text.replace("/./", "/")) for kind, text in notes}
    assert {("r", f"{tmp_path}/asks.so"), ("u", f"{tmp_path}/of-asks")} <= found
    assert [n for n in notes if n[0] == "U"] == []


# The loader asks `chosen` which function `early` is as it fills the table, and waits there until `goes_on`: before `open`
# is in the table, after it, or before it adds the place of the library to what the table holds.
HALF_LOADED = """
#include <fcntl.h>
#define SIGNS ((volatile int *)0x5000000000)
static int one(void) { return 1; }
static int (*chosen(void))(void) { SIGNS[0] = 1; while (!SIGNS[1]) {} return one; }
int early(void) __attribute__((ifunc("chosen")));
"""
WAITS = {
    "before": ("int reads(const char *n) { return early() ? open(n, O_RDONLY) : 0; }", "now"),
    "after": (
        """
        int open(const char *, int, ...) __attribute__((noplt));
        int reads(const char *n) { int fd = open(n, O_RDONLY); return fd * early(); }
        """,
        "now",
    ),
    "later": (
        """
        int (*volatile kept)(void) = early;
        int reads(const char *n) { return open(n, O_RDONLY); }
        __attribute__((constructor)) static void starts(void) { reads("nothing"); }
        """,
        "lazy",
    ),
}


def library_of_a_thread(tmp_path: pathlib.Path, text: str, binding: str = "now") -> None:
    (tmp_path / "half.c").write_text(HALF_LOADED + text)
    bound = f"-Wl,-z,relro,-z,{binding}"
    compile_c(tmp_path / "libhalf.so", "-shared", "-fPIC", tmp_path / "half.c", bound)


def test_the_end_of_a_stage_waits_for_a_library_that_a_thread_loads(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """The library is in its start then. It would be called one that nobody could hear."""
    starts = "__attribute__((constructor)) static void starts(void) { chosen(); }"
    library_of_a_thread(tmp_path, starts)
    stage = f"""
        import threading, time
        {loads}
        loads.may_wait()
        ends, waits, goes_on = lib.watch_end, loads.waits, loads.goes_on
        thread = threading.Thread(target=loads.begins, args=(b"./libhalf.so", os.RTLD_NOW))
        thread.start()
        while thread.is_alive() and not waits():
            pass
        print(thread.is_alive())
        threading.Timer(0.5, goes_on).start()
        at = time.monotonic()
        ends()
        print(time.monotonic() - at < 8)
        """
    (notes, lost), said = host(library, tmp_path, stage, itself=True)
    assert (said, lost) == ("True\nTrue\n", 0)
    assert f"{tmp_path}/libhalf.so" in [text.replace("/./", "/") for kind, text in notes if kind == "r"]
    assert [n for n in notes if n[0] == "U"] == []


def test_the_end_of_a_stage_waits_for_no_library_that_does_not_end(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """It can wait for what the end of the stage holds. Nobody knows what it did, and the next end does not wait."""
    starts = "__attribute__((constructor)) static void starts(void) { chosen(); }"
    library_of_a_thread(tmp_path, starts)
    stage = f"""
        import threading, time
        {loads}
        loads.may_wait()
        begins, ends, waits, goes_on = lib.watch_begin, lib.watch_end, loads.waits, loads.goes_on
        thread = threading.Thread(target=loads.begins, args=(b"./libhalf.so", os.RTLD_NOW))
        thread.start()
        while thread.is_alive() and not waits():
            pass
        at = time.monotonic()
        ends()
        first = time.monotonic()
        begins(b"second.notes"), ends()
        print(thread.is_alive(), 5 < first - at < 60, time.monotonic() - first < 5)
        goes_on()
        thread.join()
        """
    (notes, _), said = host(library, tmp_path, stage, itself=True)
    assert said == "True True True\n"
    assert "libhalf.so" in " ".join(text for kind, text in notes if kind == "U")


@pytest.mark.parametrize(
    "when, begins, writes",
    [
        *((when, begins, True) for when in WAITS for begins in ("begins", "begins_unheard")),
        *((when, "begins", False) for when in ("before", "after")),
    ],
)
def test_a_library_that_is_half_loaded_is_looked_at_once_it_is_whole(
    when: str, begins: str, writes: bool, library: str, loads: str, tmp_path: pathlib.Path
):
    """A stage ends while the loader fills its table, and one begins that uses it. `ctypes` asks the loader where a function
    is at its first use, and the loader is busy then. Unheard, it is the first library that the process gets."""
    library_of_a_thread(tmp_path, *WAITS[when])
    first_ones = {}
    if begins == "begins_unheard":
        loads, first_ones = "loads = ctypes.CDLL(None)", {"LD_PRELOAD": str(tmp_path / "loads.so")}
    if not writes:
        (tmp_path / "refuses.py").write_text(NO_WRITES.format(number=WRITES))
    stage = f"""
        import threading
        {"" if writes else "sys.path.append(os.getcwd()); import refuses"}
        {loads}
        loads.may_wait()
        begins, ends, waits, goes_on = lib.watch_begin, lib.watch_end, loads.waits, loads.goes_on
        thread = threading.Thread(target=loads.{begins}, args=(b"libhalf.so", os.RTLD_LAZY))
        thread.start()
        while thread.is_alive() and not waits():
            pass
        print(thread.is_alive())
        ends(), begins(b"second.notes")
        goes_on()
        thread.join()
        print(loads.uses(b"of-half"))
        """
    variables = first_ones | {"LD_LIBRARY_PATH": str(tmp_path)}
    (first, _), said = host(library, tmp_path, stage, itself=True, **variables)
    assert said == "True\n-1\n"
    assert f"{tmp_path}/libhalf.so" in " ".join(text for kind, text in first if kind == "U")
    notes, lost = read(tmp_path / "second.notes")
    assert lost == 0
    assert {("r", str(tmp_path / "libhalf.so")), ("u", str(tmp_path / "of-half"))} <= {*notes}
    assert [n for n in notes if n[0] == "U"] == []


def test_a_library_that_comes_after_the_first_look_for_it_is_no_stranger(
    library: str, loads: str, tmp_path: pathlib.Path
):
    """A stage begins while the loader still looks for the file, which it finds in the second directory."""
    library_of_a_thread(tmp_path, WAITS["before"][0])
    (tmp_path / "first").mkdir()
    os.mkfifo(tmp_path / "first" / "libhalf.so")
    stage = f"""
        import threading
        {loads}
        loads.may_wait(), loads.goes_on()
        begins, ends = lib.watch_begin, lib.watch_end
        thread = threading.Thread(target=loads.begins, args=(b"libhalf.so", os.RTLD_NOW))
        thread.start()
        first = os.open("first/libhalf.so", os.O_WRONLY)  # once the loader has it open
        ends(), begins(b"second.notes")
        os.write(first, b"\\x7fELF\\x01\\x01\\x01" + bytes(1000))  # of another machine
        os.close(first)
        thread.join()
        print(loads.uses(b"of-half"))
        """
    path = f"{tmp_path}/first:{tmp_path}"
    _, said = host(library, tmp_path, stage, itself=True, LD_LIBRARY_PATH=path)
    assert said == "-1\n"
    notes, lost = read(tmp_path / "second.notes")
    assert ("r", str(tmp_path / "libhalf.so")) in notes and lost == 0
    assert [n for n in notes if n[0] == "U"] == []


# What a library does as it is loaded can wait for another thread. So that one waits for nobody who loads a library.

THERE = """
#define _GNU_SOURCE
#include <fcntl.h>
void opens(const char *name) { openat(AT_FDCWD, name, O_RDONLY); }
"""
WAITS_FOR_A_THREAD = """
#include <pthread.h>
void opens(const char *name);
static void *work(void *name) { return opens(name), name; }
__attribute__((constructor)) static void starts(void) {
    pthread_t thread;
    pthread_create(&thread, 0, work, "words.txt"), pthread_join(thread, 0);
}
"""


@pytest.mark.parametrize("where", ["stage", "program"])
@uses("watch_begin", "dlopen", "openat")
def test_a_library_can_wait_for_its_own_thread_as_it_is_loaded(
    where: str, stage: Stage, library: str, tmp_path: pathlib.Path
):
    """The thread opens a file by a library that is there already, and is the first to call that function."""
    (tmp_path / "words.txt").write_text("words")
    for name, text in (("there", THERE), ("waits", WAITS_FOR_A_THREAD)):
        (tmp_path / f"{name}.c").write_text(text)
        compile_c(tmp_path / f"{name}.so", "-shared", "-fPIC", tmp_path / f"{name}.c", "-pthread")
    code = """
        import ctypes, faulthandler
        faulthandler.dump_traceback_later(30, exit=True)
        ctypes.CDLL("./there.so", mode=ctypes.RTLD_GLOBAL), ctypes.CDLL("./waits.so")
        """
    if where == "stage":
        (notes, _), _ = host(library, tmp_path, code, itself=True)
    else:
        stage.run(sys.executable, "-c", textwrap.dedent(code), cwd=tmp_path)
        notes, _ = stage.read()
    assert ("r", str(tmp_path / "words.txt")) in notes


# The loader has the library open and waits for its text, with its lock, until the end of the code between these two.
WHILE_ONE_LOADS = """
import ctypes, errno, faulthandler, os, threading, time
faulthandler.dump_traceback_later(30, exit=True)
load = ctypes.CDLL(None).dlopen
{first}
thread = threading.Thread(target=load, args=(b"libnever.so", os.RTLD_NOW))
thread.start()
while True:
    try:
        never = os.open("never/libnever.so", os.O_WRONLY | os.O_NONBLOCK)
        break
    except OSError as error:
        assert error.errno == errno.ENXIO, error
{then}
print(thread.is_alive())
os.close(never), thread.join()
"""


@pytest.fixture
def never(tmp_path: pathlib.Path) -> dict[str, str]:
    (tmp_path / "never").mkdir()
    os.mkfifo(tmp_path / "never/libnever.so")
    return {"LD_LIBRARY_PATH": str(tmp_path / "never")}


STARTS_NOTHING = {
    "execve": "execve(b'none', None, None)",
    "execvpe": "execvpe(b'./none', None, None)",
    "execveat": "execveat(-100, b'none', None, None, 0)",
    "system": "system(b'true')",
    "popen": "popen(b'true', b'r')",
}


@pytest.mark.parametrize("itself", [True, False])
@uses("watch_begin", "watch_told_look", "dlopen")
def test_no_function_waits_for_who_loads_a_library(
    itself: bool, library: str, never: dict[str, str], tmp_path: pathlib.Path
):
    """Each is called for the first time."""
    source = PROGRAMS / "calls.c"
    names = sorted(set(re.findall(r'IS\("(\w+)"\)', source.read_text())))
    compile_c(tmp_path / "calls.so", "-shared", "-fPIC", "-Dmain=calls", source)
    by_name = {**STARTS_NOTHING, **{k: v[0] for k, v in INSIDE.items()}, **LOOKS_ITSELF}
    first = f"""
calls, c, room = ctypes.CDLL("./calls.so").calls, ctypes.CDLL(None), ctypes.create_string_buffer(99)
given = [(ctypes.c_char_p * 4)(b"calls", name.encode(), b"file.txt", b"new") for name in {names}]
for name in {list(by_name)}: getattr(c, name)
tells, _ = told_look(lib)
"""
    calls = "\n".join(f"c.{call}" for call in by_name.values())
    then = f"""
for one in given: assert calls(4, one) == 0, one[1]
{calls}
tells(os.stat, "never", follow_symlinks=True)
"""
    code = WHILE_ONE_LOADS.format(first=first, then=then)
    more = {"FILE": "never", "LOCPATH": str(tmp_path)}
    (notes, _), said = host(library, tmp_path, code, itself=itself, **never, **more)
    assert "True" in said.split("\n") and len(names) > 60
    assert ("s", str(tmp_path / "file.txt")) in notes


@uses("watch_begin", "dlopen")
def test_an_import_of_a_started_python_waits_for_nobody_who_loads_a_library(
    stage: Stage, never: dict[str, str], tmp_path: pathlib.Path
):
    (tmp_path / "own_module.py").write_text("print('there')")
    code = WHILE_ONE_LOADS.format(first="", then="import own_module")
    found = stage.run(sys.executable, "-c", code, cwd=tmp_path, env=never)
    assert found.stdout == "there\nTrue\n"


BY_ITS_ENTRY = """
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
int main(int n, char **given) {
    int (*volatile opens)(const char *, int, ...) = open;
    void *watch = dlopen(given[1], RTLD_NOW);
    int (*begins)(const char *) = (int (*)(const char *))dlsym(watch, "watch_begin");
    int failed = begins("host.notes"), file = opens("words.txt", O_RDONLY);
    ((void (*)(void))dlsym(watch, "watch_end"))();
    return printf("%d %d\\n", failed, file > 2) < 0;
}
"""


@pytest.mark.skipif(platform.machine() != "x86_64", reason="its linker makes no such entry")
def test_a_program_in_which_a_function_has_an_entry_of_the_program_gets_the_function(
    library: str, tmp_path: pathlib.Path
):
    """The linker makes one where the program takes the address, and it leads to what is in the table: to ours."""
    source = tmp_path / "entry.c"
    source.write_text(BY_ITS_ENTRY)
    compile_c(tmp_path / "entry", "-fno-pie", "-no-pie", source, "-ldl")
    (tmp_path / "words.txt").write_text("words")
    ran = subprocess.run([tmp_path / "entry", library], cwd=tmp_path, capture_output=True, text=True)
    assert (ran.returncode, ran.stdout) == (0, "0 1\n")
    assert ("r", str(tmp_path / "words.txt")) in read(str(tmp_path / "host.notes"))[0]


IN_FRONT = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
FILE *fopen(const char *name, const char *mode) {
    static FILE *(*next)(const char *, const char *);
    if (!next) next = dlsym(RTLD_NEXT, "fopen");
    return next(strcmp(name, "of-front") ? name : "words.txt", mode);
}
"""


@pytest.mark.parametrize("where", ["stage", "program"])
@uses("watch_begin", "fopen")
def test_who_stands_before_the_c_library_gets_each_call(
    where: str, stage: Stage, programs, library: str, tmp_path: pathlib.Path
):
    """A library in LD_PRELOAD that gives a file of another name."""
    (tmp_path / "words.txt").write_text("words")
    (tmp_path / "front.c").write_text(IN_FRONT)
    front = compile_c(tmp_path / "front.so", "-shared", "-fPIC", tmp_path / "front.c", "-ldl")
    if where == "stage":
        compile_c(tmp_path / "calls.so", "-shared", "-fPIC", "-Dmain=calls", PROGRAMS / "calls.c")
        code = "ctypes.CDLL('./calls.so').calls(3, (ctypes.c_char_p * 3)(b'', b'fopen', b'of-front'))"
        _, said = host(library, tmp_path, code, itself=True, LD_PRELOAD=str(front))
    else:
        both = {"LD_PRELOAD": f"{library}:{front}"}
        said = stage.run(programs["calls"], "fopen", "of-front", cwd=tmp_path, env=both).stdout
    assert said == "0 0\n"


# What a program may do to a library that it does not know of.


@uses("open")
def test_200_threads_that_open_files_at_once(stage: Stage, programs, tmp_path: pathlib.Path):
    stage.run(programs["stress"], "threads", tmp_path, "200", timeout=120)
    notes, lost = stage.read()
    opened = {text for kind, text in notes if kind == "u" and "/thread-" in text}
    assert (len(opened), lost) == (200 * 200, 0)
    assert struct.unpack_from("<Q", stage.notes.read_bytes(), READY)[0] > 1 << 20


@uses("open")
def test_a_fork_while_other_threads_write_notes(stage: Stage, programs, tmp_path: pathlib.Path):
    stage.run(programs["stress"], "fork", tmp_path, "200", timeout=120)
    notes, lost = stage.read()
    assert len({text for kind, text in notes if "/child-" in text}) == 200
    assert lost == 0


def closed_all(stage: Stage, programs, place: pathlib.Path, count: int, **keywords) -> int:
    """Runs a program that closes every descriptor and then opens `count` files: the count that it wrote at the end."""
    stage.run(programs["stress"], "close-all", place, str(count), **keywords)
    return int((place / "close-all.out").read_text())


def after_close(notes: list[tuple[str, str]]) -> int:
    return len([1 for kind, text in notes if kind == "u" and "/after-close-" in text])


@uses("open")
def test_a_program_that_closes_all_descriptors(stage: Stage, programs, tmp_path: pathlib.Path):
    assert closed_all(stage, programs, tmp_path, 3000) == 3000
    notes, lost = stage.read()
    assert (after_close(notes), lost) == (3000, 0)


@uses("open", "stat", "readlink", "getenv", "mkdir")
def test_errno_is_as_the_c_library_leaves_it(stage: Stage, programs, tmp_path: pathlib.Path):
    (tmp_path / "there").write_text("")
    without = subprocess.run(
        [programs["stress"], "errno", tmp_path], capture_output=True, text=True, check=True
    ).stdout
    shutil.rmtree(tmp_path / "made")
    assert stage.run(programs["stress"], "errno", tmp_path).stdout == without
    assert len(stage.read()[0]) >= 5


@uses("open")
def test_a_signal_handler_that_opens_a_file(stage: Stage, programs, tmp_path: pathlib.Path):
    signals = int(stage.run(programs["stress"], "signal", tmp_path, "20000", timeout=120).stdout)
    assert signals > 0
    notes = stage.read()[0]
    assert len([1 for _, text in notes if "/signal-" in text]) == signals


@uses("open")
def test_a_handler_on_a_small_signal_stack_that_opens_a_file(stage: Stage, programs, tmp_path):
    without = subprocess.run(
        [programs["stress"], "signal-stack", tmp_path], capture_output=True, text=True
    )
    assert without.stdout == "handled\n"
    assert stage.run(programs["stress"], "signal-stack", tmp_path).stdout == "handled\n"
    assert str(tmp_path / "on-signal-stack") in stage.kinds("u")


ROOMS = re.findall(r"^    CALL\((\w+),", (PROGRAMS / "room.c").read_text(), re.M)


@pytest.fixture(scope="session")
def room(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    return compile_c(tmp_path_factory.mktemp("room") / "room", PROGRAMS / "room.c", "-Wl,-z,now", "-pthread")


@pytest.mark.parametrize("kind", ["file", "shut", "script"])
@pytest.mark.parametrize("call", ROOMS)
def test_a_handler_on_its_own_stack_has_to_leave_no_more_room_than_without_the_library(
    call: str, kind: str, stage: Stage, room: pathlib.Path, tmp_path: pathlib.Path
):
    """Where the library has no room for its own work it does none, and says so by a note that is lost: a program that can do
    with what is left never ends because it is heard. `shut` and a script of a script are where the library works most."""
    (tmp_path / "closed").mkdir()
    (tmp_path / "shut").symlink_to("closed/file")
    (tmp_path / "file").write_text("text")
    runs = "/bin/true"
    for name in ("s4", "s3", "s2", "script"):
        (tmp_path / name).write_text(f"#!{runs}\n")
        (tmp_path / name).chmod(0o755)
        runs = tmp_path / name
    (tmp_path / "closed").chmod(0)
    without = int(subprocess.run([room, call, tmp_path / kind], stdout=subprocess.PIPE).stdout)
    for name in ("file", "file.XXXXXX", "made"):  # as the first time
        (tmp_path / name).unlink(missing_ok=True)
    (tmp_path / "file").write_text("text")
    assert 0 <= int(stage.run(room, call, tmp_path / kind).stdout) <= without < 16384
    # A started program asks dlsym itself: only in the process of a stage is ours asked.
    assert (stage.read()[1] > 0) == (call not in ("nothing", "dlsym"))


@uses("sigaltstack", "open")
def test_a_stack_that_a_thread_gave_up_is_none_of_its_own(stage: Stage, room: pathlib.Path, tmp_path):
    """Nothing is lost of a program that works where a stack for its handlers was before."""
    assert stage.run(room, "given-up", tmp_path / "file.txt").stdout == "well\n"
    notes, lost = stage.read()
    assert ("u", str(tmp_path / "file.txt")) in notes and lost == 0


@uses("sigaltstack", "open")
@pytest.mark.parametrize("how", ["untold", "asks"])
def test_a_stack_that_a_thread_got_unheard_is_known_by_its_first_call(
    how: str, stage: Stage, room: pathlib.Path, tmp_path: pathlib.Path
):
    (tmp_path / "file.txt").write_text("text")
    assert stage.run(room, how, tmp_path / "file.txt", check=False).returncode == 0
    assert stage.read()[1] == 1


@uses("open")
def test_a_thread_that_is_cancelled_in_a_call_ends_as_without_the_library(stage: Stage, tmp_path: pathlib.Path):
    """The C library goes up through each function to what the thread put up for its end."""
    program = compile_c(tmp_path / "cancels", PROGRAMS / "cancels.c", "-pthread")
    os.mkfifo(tmp_path / "fifo")
    assert stage.run(program, tmp_path / "fifo").stdout == "clean\n"


@uses("open", "fopen", "syscall", "execve", "execveat", "posix_spawn")
def test_a_pointer_that_can_not_be_read_fails_as_without_the_library(
    stage: Stage, programs, tmp_path
):
    without = subprocess.run(
        [programs["stress"], "bad-pointers", tmp_path], capture_output=True, text=True, check=True
    ).stdout
    assert set(without.split()[1::2]) == {"14"}
    assert stage.run(programs["stress"], "bad-pointers", tmp_path).stdout == without


@uses("execve")
def test_a_named_pipe_that_is_started_fails_as_without_the_library(
    stage: Stage, programs, tmp_path
):
    assert stage.run(programs["stress"], "fifo", tmp_path, timeout=20).stdout == "13\n"
    assert stage.kinds("U") == []
    assert stage.kinds("X")[0].endswith(" " + str(tmp_path / "fifo"))


@uses("execve")
def test_many_variables_are_handed_on_from_a_small_stack(stage: Stage, programs, tmp_path):
    assert stage.run(programs["stress"], "small-stack", tmp_path).stdout == "2\n"
    assert stage.kinds("x")[0].endswith(" " + str(tmp_path / "absent"))


@uses("system")
def test_system_hands_on_the_preload_of_the_moment(stage: Stage, programs, tmp_path):
    found = stage.run(programs["stress"], "preload", tmp_path)
    assert found.stdout.split() == [str(tmp_path / "a.so"), str(tmp_path / "b.so")]


@uses("posix_spawn")
def test_a_program_that_the_stage_has_open_is_not_looked_at(stage: Stage, programs, tmp_path):
    names = ("locked.sh", "locked-elf")
    (tmp_path / "locked.sh").write_text("#!/bin/sh\ntrue\n")
    shutil.copy(programs["calls"], tmp_path / "locked-elf")
    for name in names:
        (tmp_path / name).chmod(0o755)
    expected = [f"{name} 26 refused" for name in names]
    without = subprocess.run(
        [programs["stress"], "locks", tmp_path], capture_output=True, text=True
    )
    assert without.stdout.splitlines() == expected
    assert stage.run(programs["stress"], "locks", tmp_path).stdout.splitlines() == expected
    said = ("it was not looked at", _library.NOT_STARTED)
    assert stage.kinds("U") == [f"{tmp_path / name}: {why}" for name in names for why in said]


@uses("open")
def test_a_preloaded_library_whose_dlsym_opens_a_file(stage: Stage, programs, tmp_path):
    (tmp_path / "file.txt").write_text("text")
    (tmp_path / "resolver-input").write_text("")
    preload = f"{stage.library}:{programs['resolver.so']}"
    found = stage.run(
        programs["calls"], "open", "file.txt", cwd=tmp_path, env={"LD_PRELOAD": preload}
    )
    assert found.stdout == "0 0\n"
    opened = stage.kinds("r")
    assert str(tmp_path / "file.txt") in opened and str(tmp_path / "resolver-input") in opened


@uses()
def test_threads_that_find_the_functions_at_once_do_not_race(stage: Stage, programs, tmp_path):
    runtime = subprocess.run(
        ["cc", "-print-file-name=libtsan.so"], capture_output=True, text=True
    ).stdout.strip()
    if not os.path.isabs(runtime):
        pytest.skip("no ThreadSanitizer here")
    # Its runtime stops (exit 66) where the kernel gives addresses more random bits than it takes: no random addresses.
    fixed = ["setarch", "-R"]
    if not shutil.which("setarch"):
        pytest.skip("setarch is not here, and ThreadSanitizer needs addresses that are not random")
    refused = subprocess.run([*fixed, "true"], capture_output=True, text=True)
    if refused.returncode != 0:
        pytest.skip(f"setarch -R is refused here: {refused.stderr.strip()[-200:]}")
    flags = shlex.split((CRATE / "watch/cflags").read_text())
    built = tmp_path / "watch-tsan.so"
    subprocess.run(
        ["cc", *flags, "-fsanitize=thread", "-o", built, "watch/watch.c"], cwd=CRATE, check=True
    )
    compile_c(tmp_path / "stress", "-fsanitize=thread", "-pthread", PROGRAMS / "stress.c")
    command = ["env", f"LD_PRELOAD={runtime}:{built}", tmp_path / "stress", "threads", tmp_path]
    found = stage.run(*fixed, *command, "20", check=False)
    assert found.returncode == 0 and "ThreadSanitizer" not in found.stderr, found.stderr[-3000:]
    assert len([1 for text in stage.kinds("u") if "/thread-" in text]) == 20 * 20


@uses("dlopen")
def test_a_dlopen_finds_by_the_runpath_and_origin_of_its_caller(
    stage: Stage, tmp_path: pathlib.Path
):
    (tmp_path / "sub").mkdir()
    (tmp_path / "inner.c").write_text("int inner(void) { return 7; }\n")
    (tmp_path / "outer.c").write_text(
        "#include <dlfcn.h>\n"
        "int outer(void) {\n"
        '    return !!dlopen("libinner.so", RTLD_NOW) + 2 * !!dlopen("$ORIGIN/sub/libinner.so", RTLD_NOW);\n'
        "}\n"
    )
    (tmp_path / "main.c").write_text(
        "#include <dlfcn.h>\n#include <stdio.h>\n"
        "int main(void) {\n"
        '    void *outer = dlopen("./libouter.so", RTLD_NOW);\n'
        '    int (*f)(void) = outer ? (int (*)(void))dlsym(outer, "outer") : 0;\n'
        '    printf("%d\\n", f ? f() : -1);\n'
        "}\n"
    )
    compile_c(tmp_path / "sub/libinner.so", "-shared", "-fPIC", tmp_path / "inner.c")
    runpath = "-Wl,--enable-new-dtags,-rpath,$ORIGIN/sub"
    compile_c(tmp_path / "libouter.so", "-shared", "-fPIC", runpath, tmp_path / "outer.c")
    compile_c(tmp_path / "main", tmp_path / "main.c")
    assert (
        subprocess.run([tmp_path / "main"], cwd=tmp_path, capture_output=True, text=True).stdout
        == "3\n"
    )
    assert stage.run(tmp_path / "main", cwd=tmp_path).stdout == "3\n"
    assert str(tmp_path / "libouter.so") in map(os.path.normpath, stage.kinds("r"))


@uses("open")
def test_notes_that_have_no_place_are_lost_and_the_program_goes_on(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    with open(stage.notes, "r+b") as file, mmap.mmap(file.fileno(), 0) as data:
        struct.pack_into("<Q", data, USED, MAPPED - 8)
    assert closed_all(stage, programs, tmp_path, 10) == 10
    notes, lost = stage.read()
    assert after_close(notes) == 0
    # Ten files, the process, its program, and its own file: that it made it, and how that looked then and at its end
    assert struct.unpack_from("<Q", stage.notes.read_bytes(), LOST)[0] == 15 and lost >= 15


@uses("open")
def test_a_program_whose_files_may_not_grow_goes_on(stage: Stage, programs, tmp_path: pathlib.Path):
    def small() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (150_000, 150_000))

    assert closed_all(stage, programs, tmp_path, 3000, preexec_fn=small) == 3000
    notes, lost = stage.read()
    assert lost > 0 and after_close(notes) > 100
    assert after_close(notes) + lost >= 3000


@uses("open")
def test_a_program_with_little_address_space_is_heard(
    stage: Stage, programs, tmp_path: pathlib.Path
):
    def small() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (300 << 20, 300 << 20))

    assert closed_all(stage, programs, tmp_path, 10, preexec_fn=small) == 10
    notes, lost = stage.read()
    assert (after_close(notes), lost) == (10, 0)


@uses("open")
def test_notes_that_can_not_be_opened_leave_the_program_alone(
    library: str, programs, tmp_path: pathlib.Path
):
    notes = tmp_path / "notes"
    notes.write_bytes(b"WATCH\0\0\1" + bytes(4096))
    notes.chmod(0o444)
    found = subprocess.run(
        [programs["stress"], "close-all", tmp_path, "10"],
        env=environment(library, notes),
        capture_output=True,
        text=True,
    )
    assert found.returncode == 0, found.stderr
    assert (tmp_path / "close-all.out").read_text() == "10\n"


@uses("open")
def test_a_full_disk(library: str, programs, tmp_path: pathlib.Path):
    if subprocess.run(["unshare", "-Urm", "true"], capture_output=True).returncode:
        pytest.skip("no user namespaces here to mount a small file system in")
    small = tmp_path / "small"
    small.mkdir()
    stage = f"""
        import ctypes, os, subprocess, sys
        import shutil
        subprocess.run(["mount", "-t", "tmpfs", "-o", "size=256k", "none", {str(small)!r}], check=True)
        lib = ctypes.CDLL({library!r})
        lib.watch_begin.argtypes = [ctypes.c_char_p]
        assert lib.watch_begin({str(small / "notes").encode()!r}) == 0
        open({str(small / "filler")!r}, "wb").write(bytes(64 << 10))
        env = dict(os.environ, LD_PRELOAD={library!r}, INCREMENTAL_WATCH={str(small / "notes")!r})
        out = subprocess.run([{str(programs["stress"])!r}, "close-all", {str(tmp_path)!r}, "5000"], env=env)
        lib.watch_end()
        shutil.copy({str(small / "notes")!r}, {str(tmp_path / "copy.notes")!r})
        print(out.returncode)
        """
    found = subprocess.run(
        ["unshare", "-Urm", sys.executable, "-c", textwrap.dedent(stage)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert found.returncode == 0, found.stderr
    assert int(found.stdout) == 0 and (tmp_path / "close-all.out").read_text() == "5000\n"
    notes, lost = read(tmp_path / "copy.notes")
    assert lost > 0 and after_close(notes) > 100 and after_close(notes) + lost >= 5000


@uses("open")
def test_a_writer_that_was_killed_is_stepped_over(stage: Stage, programs, tmp_path: pathlib.Path):
    with open(stage.notes, "r+b") as file, mmap.mmap(file.fileno(), 0) as data:
        used = struct.unpack_from("<Q", data, USED)[0]
        struct.pack_into("<I", data, used, 21 | TAKEN)
    closed_all(stage, programs, tmp_path, 10)
    notes, lost = stage.read()
    assert (after_close(notes), lost) == (10, 1)


# The table: each call of tests/programs/cells.c with each answer, a row. With the library, the program gets the answer,
# the errno and the variables that it gets without it, and the call leaves what its cell wants.

ROW = re.compile(r'^\s*(LOOK|CELL|FAILS)\((\w+), "([^"]*)"(?:, (yes|no|error))?', re.M)
FAILS = ("loop", "under", "long")


def rows() -> list[str]:
    found = []
    for kind, function, variant, answer in ROW.findall((PROGRAMS / "cells.c").read_text()):
        answers = {"LOOK": ("yes", "no", "error", *FAILS), "FAILS": FAILS}.get(kind, (answer,))
        found += [f"{function}{variant} {one}" for one in answers]
    return found


@dataclasses.dataclass(frozen=True)
class Note:
    """A note of one of `kinds` whose path, from the directory of the cell, matches `path` (fnmatch)."""

    kinds: str
    path: str


@dataclasses.dataclass(frozen=True)
class Limit:
    """What the reader cannot compare. The limits of the package say so in these words."""

    words: str


ANY = "slrubdwamgpXSC"


def asks(path: str) -> Note:
    """A note that the reader compares as there or not: s and l ask, r and b read, d lists."""
    return Note("slrbd", path)


RIGHTS = Limit("the rights of a file or directory")
ATTRIBUTES = Limit("the extended attributes of a file")
TIME = Limit("the time of a file")
NO_FILE = Limit("what is no file, directory, variable or program")
SYSTEM = Limit("a file of the system or of what is installed")
LIMITS = " ".join((CRATE / "incremental_watch/__init__.py").read_text().split())

UNLISTED = "a limit that incremental_watch/__init__.py does not list"


@dataclasses.dataclass(frozen=True)
class Cell:
    wants: tuple[Note | Limit, ...]
    to_come: tuple[str, ...]


TABLE: dict[str, Cell] = {}


def cell(names: str, answer: str, *wants: Note | Limit, to_come: str = "") -> None:
    unlisted = (
        (UNLISTED,) if any(isinstance(w, Limit) and w.words not in LIMITS for w in wants) else ()
    )
    for name in names.split():
        assert f"{name} {answer}" not in TABLE, name
        TABLE[f"{name} {answer}"] = Cell(wants, (to_come,) * bool(to_come) + unlisted)


def syscalls(names: str) -> str:
    return " ".join(f"syscall-{name}" for name in names.split())


def fails(names: str) -> None:
    """With each other error that a path can give: a note for that path, of whichever kind."""
    for answer, path in zip(FAILS, ("loop", "file/under", "n" * 300), strict=True):
        cell(names, answer, Note(ANY, path))


def looks(names: str, *yes: Note | Limit, to_come: str = "") -> None:
    """A LOOK of a path: `file` is there, `absent` is not, and `closed/file` is in a directory without the right to look
    into it."""
    cell(names, "yes", asks("file"), *yes, to_come=to_come)
    cell(names, "no", asks("absent"), to_come=to_come)
    cell(names, "error", Note("o", "10*closed"))
    fails(names)


STATS = "stat stat64 lstat lstat64 fstatat fstatat64 statx __xstat __xstat64 __lxstat __lxstat64 __fxstatat"
STATS += " __fxstatat64"
ACCESS = "access faccessat euidaccess eaccess"
looks(f"{STATS} {ACCESS}")
looks(syscalls("stat lstat newfstatat statx access faccessat faccessat2"))
looks("realpath old_realpath __realpath_chk canonicalize_file_name")
looks("statfs statfs64 statvfs statvfs64 pathconf name_to_handle_at", NO_FILE)
looks(syscalls("statfs name_to_handle_at"), NO_FILE)
looks("inotify_add_watch ftok")
looks("chmod fchmodat chown lchown fchownat", RIGHTS)
looks(syscalls("chmod fchmodat chown lchown fchownat"), RIGHTS)
looks("utime utimes lutimes futimesat utimensat", TIME)
looks(syscalls("utime utimes futimesat utimensat"), TIME)
XATTRS = "getxattr lgetxattr listxattr llistxattr setxattr lsetxattr removexattr lremovexattr"
looks(XATTRS, ATTRIBUTES)
looks(syscalls(XATTRS), ATTRIBUTES)
for row in (
    "readlink readlinkat syscall-readlink syscall-readlinkat",
    "__readlink_chk __readlinkat_chk",
):
    cell(row, "yes", asks("link"))
    cell(row, "no", asks("absent"))
    cell(row, "error", asks("file"))
    fails(row)

READS = "open open64 openat openat64 openat2 __open_2 __open64_2 __openat_2 __openat64_2 __open __open64 fopen fopen64 freopen"
READS += " freopen64 syscall-open syscall-openat syscall-openat2 open-path mmap"
IN_THE_CHILD = "posix_spawn_file_actions_addopen"
cell("openat2-in-root syscall-openat2-in-root", "yes", Note("U", "*/cells"))
cell("openat2-in-root", "no", Note("U", "*/cells"))
cell(READS, "no", Note("u", "absent"))
cell(IN_THE_CHILD, "no", asks("absent"))
cell(f"{READS} {IN_THE_CHILD}", "yes", Note("rb", "file"))
cell(f"{READS} {IN_THE_CHILD}", "error", RIGHTS)
fails(f"{READS} {IN_THE_CHILD}")
cell("open-write creat creat64 syscall-creat fopen-w", "yes", Note("w", "file"))
cell("open-write creat creat64 syscall-creat fopen-w", "no", asks("absent/new"))
cell("open-write creat creat64 syscall-creat fopen-w", "error", asks("dir"))
cell("open-new fopen-x", "yes", Note("w", "new"))
cell("open-new fopen-x", "no", asks("absent/new"))
cell("open-new fopen-x", "error", asks("file"))
cell("open-append fopen-a", "yes", Note("a", "file"))
cell("open-both open-change fopen-r+", "yes", Note("b", "file"))
cell("open-both open-append fopen-a", "no", asks("absent/new"))
cell("open-change fopen-r+", "no", asks("absent"))
cell("open-both open-append fopen-a open-change fopen-r+", "error", asks("dir"))
cell("open-directory", "yes", Note("l", "dir"))
cell("open-directory", "no", asks("absent"))
cell("open-directory", "error", asks("file"))
cell("open-tmpfile", "yes", Note("sl", "dir"))
cell("open-tmpfile", "no", asks("absent"))
cell("open-tmpfile", "error", asks("file"))
MKSTEMPS = "mkstemp mkstemp64 mkostemp mkostemp64 mkstemps mkstemps64 mkostemps mkostemps64"
cell(MKSTEMPS, "yes", Note("w", "dir/t*"))
cell("mkstemp mkdtemp", "no", asks("absent*"))
cell("mkstemp mkdtemp", "error", asks("file*"))
cell("mkdtemp", "yes", Note("m", "dir/t*"))
cell("mktemp", "yes", asks("dir/t*"))
cell("tmpfile tmpfile64", "yes", SYSTEM)

cell(
    "opendir scandir fdopendir scandir64 scandirat glob glob64 old_glob old_glob64",
    "yes",
    Note("d", "dir"),
)
cell("opendir scandir glob", "no", asks("absent"))
cell("opendir scandir", "error", asks("file"))
cell("scandirat64", "yes", Note("d", "dir"))
cell("scandirat64", "no", asks("absent"))
cell(
    "ftw ftw64 nftw nftw64 old_nftw old_nftw64 fts_read fts64_read",
    "yes",
    Note("d", "dir"),
    Note("d", "dir/sub"),
)
cell("ftw fts_read", "no", asks("absent"))
cell(" ".join(f"{name}-file" for name in WALKS), "yes", asks("file"))
cell("getdents64 syscall-getdents64", "yes", Note("d", "dir"))
cell("syscall-getdents", "yes", Note("d", "dir"))
cell("getdirentries getdirentries64", "yes", Note("d", "dir"))

cell("mkdir mkdirat syscall-mkdir syscall-mkdirat", "yes", Note("m", "new"))
cell("mkdir mkdirat syscall-mkdir", "no", asks("absent/new"))
cell("mkdir mkdirat syscall-mkdir", "error", asks("file"))
cell("mkfifo mkfifoat mknod mknodat", "yes", Note("w", "new"))
cell("syscall-mknod syscall-mknodat", "yes", Note("w", "new"))
cell("mkfifo mknod", "no", asks("absent/new"))
cell("mkfifo mknod", "error", asks("file"))
cell("rename renameat renameat2 syscall-rename", "yes", Note("w", "new"), Note("g", "file"))
cell("rename renameat renameat2 syscall-rename", "no", asks("absent"))
cell("rename renameat syscall-rename", "error", asks("dir"))
cell("renameat2", "error", asks("link"))
LINKS = (
    "link linkat syscall-link syscall-linkat symlink symlinkat syscall-symlink syscall-symlinkat"
)
cell(LINKS, "yes", Note("w", "new"))
cell("link linkat syscall-link", "no", asks("absent"))
cell("symlink symlinkat syscall-symlink", "no", asks("absent/new"))
cell("link linkat syscall-link symlink symlinkat", "error", asks("dir"))
cell("unlink unlinkat remove syscall-unlink syscall-unlinkat", "yes", Note("g", "file"))
cell("rmdir syscall-rmdir", "yes", Note("g", "empty"))
cell("unlink unlinkat remove syscall-unlink rmdir syscall-rmdir", "no", asks("absent"))
cell("unlink syscall-unlink", "error", asks("dir"))
cell("unlinkat remove rmdir syscall-rmdir", "error", Note("d", "dir"))
cell("truncate truncate64", "yes", Note("w", "file"))
cell("truncate-keep", "yes", Note("b", "file"))
cell("truncate", "no", asks("absent"))
cell("truncate", "error", asks("dir"))
cell("syscall-truncate", "yes", Note("w", "file"))
cell("syscall-truncate", "no", asks("absent"))
cell("chdir syscall-chdir", "yes", asks("dir"))
cell("chdir syscall-chdir", "no", asks("absent"))
cell("chdir", "error", asks("file"))
cell("fchdir", "yes", asks("dir"))
cell("chroot", "error", NO_FILE)

cell(
    "execve execv execl execle execveat syscall-execve syscall-execveat fexecve execvp",
    "yes",
    Note("XS", "prog"),
)
cell("execve execv execl execveat syscall-execve execvp", "no", asks("absent"))
cell("execve posix_spawn pidfd_spawn", "error", RIGHTS)
cell("execvp-path execvpe-path execlp-path", "yes", Note("XS", "bin2/prog2"), asks("bin1/prog2"))
BY_PATH = "posix_spawnp-path pidfd_spawnp-path"
cell(f"{BY_PATH} old_posix_spawnp-path", "yes", Note("S", "bin2/prog2"), asks("bin1/prog2"))
cell(f"execvp-path {BY_PATH}", "no", Note("p", "absent"))
cell("posix_spawn old_posix_spawn pidfd_spawn", "yes", Note("S", "prog"))
cell("posix_spawn old_posix_spawn pidfd_spawn", "no", asks("absent"))
cell("system popen", "yes", Note("C", "/bin/sh"), Note("XS", "prog"))
cell("system popen", "no", asks("absent"))
cell("dlopen", "yes", Note("rb", "lib.so"))
cell("dlopen", "no", asks("absent.so"))
cell("dlopen", "error", Note("rb", "plain"))
cell("dlmopen", "yes", Note("U", "*"))
# What fails for a reason of its own.
OTHER_ERRORS = "getxattr lgetxattr removexattr lremovexattr setxattr lsetxattr syscall-getxattr syscall-lgetxattr"
cell(" ".join(f"{name}-other" for name in OTHER_ERRORS.split()), "error", asks("plain"), ATTRIBUTES)
cell("syscall-removexattr-other", "error", asks("plain"), ATTRIBUTES)
SMALL = "getxattr lgetxattr listxattr llistxattr syscall-getxattr"
cell(" ".join(f"{name}-small" for name in SMALL.split()), "error", asks("file"), ATTRIBUTES)
cell("name_to_handle_at-small syscall-name_to_handle_at-small", "error", asks("file"))
cell("realpath-under", "error", asks("file"))
cell("open-nofollow", "error", asks("link"))
cell("open-nobody", "error", Note(ANY, "pipe"))
cell("open-busy", "error", Note(ANY, "prog"))
cell("open-shut", "error", asks("shut"), RIGHTS)
cell("open-shut-write truncate-shut", "error", Note("o", "20*shut"))
cell("access-shut", "error", Note("o", "40*shut"))
cell("mkdir-fixed unlink-fixed rename-fixed", "error", Note("o", "20*fixed"))
cell("rename-over", "error", asks("file"))
cell("rename-inside", "error", asks("dir"))
cell("chdir-closed", "error", Note(ANY + "o", "*closed"))
cell("opendir-closed", "error", Note("d", "closed"), RIGHTS)
for row in (
    "open-write open-new open-both open-append open-change open-directory open-tmpfile creat creat64",
    "syscall-creat fopen-w fopen-a fopen-x fopen-r+",
    "opendir scandir scandir64 scandirat scandirat64 ftw ftw64 nftw nftw64 old_nftw old_nftw64",
    "fts_read fts64_read",
    "mkdir mkdirat syscall-mkdir syscall-mkdirat mkfifo mkfifoat mknod mknodat syscall-mknod",
    "syscall-mknodat",
    "rename renameat renameat2 syscall-rename rename-to renameat-to renameat2-to",
    "linkat link-to linkat-to symlink symlinkat",
    "unlink unlinkat syscall-unlink syscall-unlinkat rmdir syscall-rmdir remove",
    "truncate truncate64 truncate-keep syscall-truncate chdir syscall-chdir",
    "execve execv execvp execl execle execveat syscall-execve posix_spawn old_posix_spawn pidfd_spawn",
):
    fails(row)
cell("link", "loop", Note("w", "new"))  # which it does not follow
cell("link", "under", asks("file/under"))
cell("link", "long", asks("n" * 300))

cell("getenv secure_getenv", "yes", Note("v", "WATCH_SET"))
cell("getenv secure_getenv", "no", Note("v", "WATCH_ABSENT"))
cell("__secure_getenv", "yes", Note("v", "WATCH_SET"))
cell("__secure_getenv", "no", Note("v", "WATCH_ABSENT"))
cell("syscall-io_uring_setup", "yes", Note("UL", "*"))

# Functions that a row uses beside its own, for tests/leave_out.py.
ALSO = {
    **dict.fromkeys(
        (
            "fdopendir yes",
            "getdents64 yes",
            "fchdir yes",
            "fexecve yes",
            "mmap yes",
            "mmap no",
            "mmap error",
            "mmap loop",
            "mmap under",
            "mmap long",
        ),
        "open",
    ),
    **dict.fromkeys(
        (
            "syscall-getdents64 yes",
            "syscall-getdents yes",
            "getdirentries yes",
            "getdirentries64 yes",
        ),
        "open",
    ),
    **dict.fromkeys(("system yes", "system no", "popen yes", "popen no"), "execve"),
    **{
        f"posix_spawn_file_actions_addopen {answer}": "posix_spawn"
        for answer in ("yes", "no", "error", *FAILS)
    },
}


def test_each_row_of_the_table_has_a_cell_and_each_cell_a_row():
    found = rows()
    assert sorted(one for one in found if found.count(one) > 1) == []
    assert sorted(set(found) - TABLE.keys()) == [], "rows of cells.c without a cell in TABLE"
    assert sorted(TABLE.keys() - set(found)) == [], "cells in TABLE without a row in cells.c"


def test_each_function_that_the_library_stands_in_for_has_a_row():
    source = (CRATE / "watch/watch.c").read_text()
    stood_in = set(re.findall(r"(?<!#define )STAND\((\w+)\)", source))
    assert stood_in, "no STAND( in watch.c"
    stood_in -= INSIDE.keys() | LOOKS_ITSELF.keys() | {*LETS_GO, "sigaltstack"}  # no name of a file is in these
    assert sorted(stood_in - {row.split(" ")[0].split("-")[0] for row in rows()}) == []


@pytest.fixture(scope="session")
def cells(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pathlib.Path]:
    at = tmp_path_factory.mktemp("cells")
    (at / "lib.c").write_text("int lib_value(void) { return 1; }\n")
    return {
        "cells": compile_c(at / "cells", PROGRAMS / "cells.c"),
        "lib.so": compile_c(at / "lib.so", "-shared", "-fPIC", at / "lib.c"),
    }


def cell_directory(place: pathlib.Path, cells: dict[str, pathlib.Path]) -> None:
    """What the calls of cells.c find: `file`, `dir` with a file and a directory, `empty`, `closed` (no right to look
    into it), `link` to `file`, `loop` to itself, the program `prog`, the text `plain`, `bin1` empty and `bin2` with
    `prog2`, `lib.so`, the pipe `pipe`, `shut` (no right to read or write it), and `fixed` with a file (no right to
    change its names)."""
    if place.exists():
        open_again(place)
        shutil.rmtree(place)
    place.mkdir()
    (place / "file").write_text("text")
    os.setxattr(place / "file", "user.watch", b"12")
    (place / "dir/sub").mkdir(parents=True)
    (place / "dir/a").write_text("a")
    (place / "empty").mkdir()
    (place / "closed").mkdir()
    (place / "closed/file").write_text("closed")
    (place / "closed").chmod(0)
    (place / "link").symlink_to("file")
    os.link(cells["cells"], place / "prog")
    (place / "plain").write_text("plain")
    (place / "bin1").mkdir()
    (place / "bin2").mkdir()
    os.link(cells["cells"], place / "bin2/prog2")
    os.link(cells["lib.so"], place / "lib.so")
    (place / "loop").symlink_to("loop")
    os.mkfifo(place / "pipe")
    (place / "shut").write_text("shut")
    (place / "shut").chmod(0)
    (place / "fixed").mkdir()
    (place / "fixed/file").write_text("fixed")
    (place / "fixed").chmod(0o555)


def open_again(place: pathlib.Path) -> None:
    for name in ("closed", "fixed"):
        if (place / name).exists():
            (place / name).chmod(0o755)


VARIABLE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*) ([0-9a-f]{16})")
HANDED_ON = {"LD_PRELOAD", "INCREMENTAL_WATCH"}


def got(found: subprocess.CompletedProcess) -> tuple[list[str], set[tuple[int, str, str]]]:
    """What a run of cells printed: its answers, and each variable as the answer that it follows, its name and the hash
    of its value."""
    answers, variables = [], set()
    for line in found.stdout.splitlines():
        if (variable := VARIABLE.fullmatch(line)) and variable[1] not in HANDED_ON:
            variables.add((len(answers), variable[1], variable[2]))
        elif not variable:
            answers.append(line)
    return [*answers, f"exit {found.returncode}"], variables


def as_found(notes: list[tuple[str, str]], place: pathlib.Path) -> set[tuple[str, str]]:
    """The notes, each with its path from `place` where it is in it."""
    root, found = str(place.resolve()), set()
    for kind, text in notes:
        if kind in "XxSC":
            text = text.partition(" ")[2]
        elif kind == "U":
            text = text.partition(": ")[0]
        elif kind == "n":
            text = text.split("\0", 1)[0]
        if text.startswith("/"):
            text = os.path.normpath(text)
            if text.startswith(root + "/"):
                text = text[len(root) + 1 :]
        found.add((kind, text))
    return found


class NotNoted(Exception):
    """The call of a cell did not leave what its cell wants."""


@pytest.mark.parametrize(
    ("row", "function", "also"),
    [
        pytest.param(row, row.split(" ")[0].split("-")[0], ALSO.get(row, ""), id=row)
        for row in rows()
    ],
)
def test_a_cell_of_the_table(
    row: str,
    function: str,
    also: str,
    request,
    watcher: Watcher,
    library: str,
    cells,
    tmp_path: pathlib.Path,
):
    """`function` and `also` are for tests/leave_out.py. A cell that waits for a finding fails as expected only where
    its notes are not yet as it wants (NotNoted), never where the program got another answer."""
    wanted = TABLE[row]
    if wanted.to_come:
        request.applymarker(
            pytest.mark.xfail(reason="; ".join(wanted.to_come), raises=NotNoted, strict=True)
        )
    place, argv = tmp_path / "cell", [cells["cells"], *row.split(" ")]
    try:
        cell_directory(place, cells)
        bare = subprocess.run(
            argv,
            check=False,
            cwd=place,
            env=os.environ | {"WATCH_SET": "1"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        cell_directory(place, cells)
        stage = Stage(watcher, library, tmp_path)
        try:
            heard = stage.run(*argv, check=False, cwd=place, env={"WATCH_SET": "1"})
        finally:
            notes, lost = stage.read()
    finally:
        open_again(place)
    (answers, variables), (heard_answers, heard_variables) = got(bare), got(heard)
    assert heard_answers == answers
    assert sorted({name for _, name, _ in variables ^ heard_variables}) == [], (
        "variables that differ with the library"
    )
    assert lost == 0
    found = as_found(notes, place)
    missing = [
        want
        for want in wanted.wants
        if isinstance(want, Note)
        and not any(
            kind in want.kinds and fnmatch.fnmatchcase(text, want.path) for kind, text in found
        )
    ]
    unlisted = [
        want.words for want in wanted.wants if isinstance(want, Limit) and want.words not in LIMITS
    ]
    if missing or unlisted:
        raise NotNoted(f"missing {missing}, limits not listed {unlisted}; noted {sorted(found)}")
