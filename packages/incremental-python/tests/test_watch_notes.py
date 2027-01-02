"""What becomes of the notes of the library. They are written by hand here, so no library is needed."""

from __future__ import annotations

import errno
import os
import pathlib
import struct
import sys
import types
from collections.abc import Iterable

import pytest

import incremental_watch as watch
from incremental_watch import _hooks, _library, _load, _places, _stage

FIRST = 64


def notes(lines: Iterable[str | None], *, lost: int = 0) -> bytes:
    """The file of the library with these lines. None is one whose writer was killed."""
    text = b""
    for line in lines:
        data = b"r/half" if line is None else line.encode()
        size = len(data) | (1 << 31 if line is None else 0)
        text += struct.pack("<I", size) + data
        text += b"\0" * (-len(text) % 8)
    head = b"WATCH\0\0\1" + struct.pack("<QQQQ", FIRST + len(text), 0, lost, FIRST)
    return head.ljust(FIRST, b"\0") + text + b"\0" * 64


def test_python_lies_also_where_the_link_is_through_which_it_was_started(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`uv` links the directory of the minor version to that of the patch release."""
    python = pathlib.Path(sys.base_prefix)
    linked = tmp_path / "cpython-3"
    linked.symlink_to(python)
    monkeypatch.setattr(sys, "_base_executable", str(linked / "bin/python3"))
    found = _places.Places(str(tmp_path / "project"), (), ())
    assert found.is_installed(str(linked / "bin/pybuilddir.txt"))
    assert found.is_installed(str(python / "bin/pybuilddir.txt"))
    assert not found.is_installed(str(tmp_path / "words.txt"))
    library = pathlib.Path(os.__file__).parent
    for lies in (library, linked / library.relative_to(python)):
        assert str(lies / "lib-dynload/_bisect.so").startswith(_places._standard_library())


def test_a_link_to_python_makes_no_file_beside_it_a_part_of_python(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python3").symlink_to(sys.executable)
    monkeypatch.setattr(sys, "_base_executable", str(tmp_path / "bin/python3"))
    found = _places.Places(str(tmp_path / "project"), (), ())
    assert not found.is_installed(str(tmp_path / "words.txt"))
    assert not found.is_installed(str(tmp_path / "bin/words.txt"))
    assert not str(tmp_path / "lib/words.so").startswith(_places._standard_library())


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    found = _places.places(str(tmp_path), [str(tmp_path / ".host")])
    monkeypatch.setattr(_stage, "_places", found, raising=False)  # nothing is there before a begin
    monkeypatch.setattr(_stage, "_earlier", _stage.Seen())
    monkeypatch.setattr(_stage, "_ended", ())
    monkeypatch.setattr(_stage, "_files", frozenset())
    monkeypatch.setattr(_stage, "_dirs", frozenset())
    # As where this process had notes before, which the kernel knew of: these have no process.
    monkeypatch.setitem(_library._knows_mapped, str(tmp_path.parent), True)
    return tmp_path


def record(root: pathlib.Path, *lines: str | None, lost: int = 0) -> watch.Record:
    """What is made of these lines, in which `~` is the root."""
    path = root.parent / f"{root.name}.notes"
    path.write_bytes(notes((line and line.replace("~", str(root)) for line in lines), lost=lost))
    seen = _stage.Seen()
    _stage._merge(seen, _library.Notes(str(path)))
    _stage._find_searches(seen)
    _stage._find_modules(seen)
    assert not path.exists()
    return _stage._record(seen, ())


def test_the_reader_steps_over_a_line_whose_writer_was_killed(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "notes"
    path.write_bytes(notes(["r/a", None, "s/b"], lost=2))
    assert _library.read(str(path)) == ([("r", "/a"), ("s", "/b")], 3)


def whole_file(lines: Iterable[str | None], *, lost: int = 0) -> bytes:
    """As `notes`, with the place where the library has the count of the stages that are over."""
    return notes(lines, lost=lost).ljust(_library._TURN + 8, b"\0")


def test_the_next_read_has_what_came_since_and_a_half_note_once_it_is_whole(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "notes"
    monkeypatch.setattr(_library, "_is_shared", lambda notes: True)
    kept = _library.Notes(str(path))
    path.write_bytes(whole_file(["r/a", None, "s/b"]))
    assert kept.read() == ([("r", "/a"), ("s", "/b")], 1)
    path.write_bytes(whole_file(["r/a", "r/half", "s/b", "r/c"]))
    assert kept.read() == ([("r", "/half"), ("s", "/b"), ("r", "/c")], 0)
    path.write_bytes(whole_file(["r/a", "r/half", "s/b", "r/c", None], lost=2))
    assert kept.read() == ([], 3)
    assert kept.read() == ([], 1), "its writer can still be at it"
    assert kept.read() == ([], 0)
    assert path.exists()


@pytest.mark.parametrize(("line", "stays"), [("r/a", False), ("P7 8", True), ("X7 /bin/cat", True)])
def test_where_the_kernel_does_not_say_who_has_the_notes_they_stay_for_a_stage_with_programs(
    line: str, stays: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuses(*given: object) -> None:
        raise OSError(errno.EINVAL, "no leases here")

    monkeypatch.setattr(_library.fcntl, "fcntl", refuses)
    path = tmp_path / "notes"
    path.write_bytes(whole_file([line]))
    kept = _library.Notes(str(path))
    kept.read()
    assert (kept.goes_on, path.exists()) == (stays, stays)


@pytest.mark.parametrize(("line", "stays"), [("r/a", False), ("P7 8", True), ("k1", True)])
def test_a_kernel_that_knew_of_nobody_as_this_process_had_them_is_not_believed(
    line: str, stays: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On an overlay it gives the lease to whoever asks."""
    monkeypatch.setattr(_library.fcntl, "fcntl", lambda *given: 0)
    monkeypatch.setitem(_library._knows_mapped, str(tmp_path), False)
    path = tmp_path / "notes"
    path.write_bytes(whole_file([line]))
    kept = _library.Notes(str(path))
    kept.read()
    assert (kept.goes_on, path.exists()) == (stays, stays)


def test_a_note_whose_writer_was_killed_before_it_counted_is_lost(tmp_path: pathlib.Path) -> None:
    """A writer takes the place of its note first, and then says that there is one more."""
    whole, half = notes(["r/a"]), notes(["r/a", None])
    (tmp_path / "notes").write_bytes(whole[:16] + half[16:])
    assert _library.read(str(tmp_path / "notes")) == ([("r", "/a")], 1)
    (tmp_path / "notes").write_bytes(whole)
    assert _library.read(str(tmp_path / "notes")) == ([("r", "/a")], 0)


def test_the_reader_refuses_another_file(tmp_path: pathlib.Path) -> None:
    (tmp_path / "notes").write_bytes(b"something else" * 10)
    with pytest.raises(ValueError, match="has no notes"):
        _library.read(str(tmp_path / "notes"))


def test_lost_notes_are_said(root: pathlib.Path) -> None:
    assert record(root, "r~/a", lost=1)["unheard"] == [
        "1 uses of C code or programs could not be noted"
    ]


def test_each_kind_of_path(root: pathlib.Path) -> None:
    (root / "there").mkdir()
    (root / "there/own").write_text("x")
    (root / "b").write_text("x")
    found = record(
        root,
        "r~/a",
        "b~/b",
        "w~/w",
        "d~/there",
        "w~/there/own",
        "s~/s",
        "l~/l",
        "q~/q",
        "Qz~/z",
        "Qz~/a",
        "Qq~/y",
        "m~/m",
        "w~/m/x",
        "r~/m/x",
    )
    assert found["files"] == ["a"]
    assert found["left"] == ["b"]
    assert found["links"] == ["l", "q", "s", "y", "z"]
    assert found["itself"] == ["a"]  # which it also read: of the others that is the question
    assert found["dirs"] == ["there"]
    assert found["made_in"] == {"there": ["own"]}


def test_what_others_did_behind_a_link_after_a_program_looked_is_not_what_it_found(
    root: pathlib.Path,
) -> None:
    (root / "led").symlink_to("came")
    (root / "came").write_text("")
    (root / "latest").symlink_to("led too")
    (root / "led too").symlink_to("went")
    found = record(root, "s~/led", "l~/latest")
    assert found["links"] == ["came", "latest", "led", "led too", "went"]
    assert found["got"] == {"came": None}


def test_a_file_at_whose_end_a_program_only_wrote_is_said(root: pathlib.Path) -> None:
    (root / "log.txt").write_text("")
    found = record(root, "a~/log.txt")
    assert (found["files"], found["left"]) == ([], [])
    assert found["missed"] == [_hooks.AT_ITS_END.format("log.txt")]


def test_a_file_that_a_program_saw_in_a_list_and_wrote_then_is_no_new_name(
    root: pathlib.Path,
) -> None:
    (root / "dir").mkdir()
    (root / "dir/one").write_text("")
    names = "n~/dir\0fone\0"
    assert record(root, "d~/dir", names, "w~/dir/one")["made_in"] == {}
    assert record(root, names, "w~/dir/one", "d~/dir")["made_in"] == {"dir": ["one"]}


def test_a_directory_that_a_program_made_and_listed_counts_by_the_names_of_others(
    root: pathlib.Path,
) -> None:
    (root / "dir").mkdir()
    (root / "dir/own").write_text("")
    found = record(root, "m~/dir", "w~/dir/own", "d~/dir", "s~/dir/no")
    assert (found["dirs"], found["others_in"]) == ([], {"dir": ["own"]})
    assert found["got"] == {"dir/no": None}
    assert found["as_of"].keys() == {"dir", "dir/no"}
    (root / "dir/other").write_text("")
    found = record(root, "m~/dir", "w~/dir/own", "d~/dir")
    assert (found["others_in"], found["as_of"]) == ({"dir": ["own"]}, {})


def test_a_file_that_a_program_made_as_it_wrote_at_its_end_is_a_new_name(
    root: pathlib.Path,
) -> None:
    (root / "logs").mkdir()
    (root / "logs/log.txt").write_text("")
    found = record(root, "d~/logs", "n~/logs\0", "a~/logs/log.txt")
    assert found["made_in"] == {"logs": ["log.txt"]}
    found = record(root, "d~/logs", "n~/logs\0flog.txt\0", "a~/logs/log.txt")
    assert found["made_in"] == {}


def test_a_file_that_a_program_did_not_find_and_made_has_two_right_answers(
    root: pathlib.Path,
) -> None:
    (root / "it").write_text("")
    found = record(root, "s~/it", "w~/it")
    assert (found["left"], found["got"]) == (["it"], {"it": None})


def test_what_c_code_did_not_find_is_said(root: pathlib.Path) -> None:
    """Also where somebody has put a file there since: the stage did not get that one."""
    (root / "there").write_text("")
    got = record(root, "s~/absent", "s~/there", "q~/more")["got"]
    assert got == {"absent": None, "there": None}


def test_a_file_that_a_program_made_and_then_read_is_left(root: pathlib.Path) -> None:
    (root / "held").write_text("x")
    assert record(root, "w~/held", "r~/held")["left"] == ["held"]
    assert record(root, "r~/held", "w~/held")["left"] == ["held"]
    assert record(root, "w~/held", "r~/held")["files"] == []


def test_a_directory_whose_names_a_program_noted_is_as_the_stage_saw_it(
    root: pathlib.Path,
) -> None:
    """It lists the directory before its last new name, and one of its names comes and goes."""
    (root / "there").mkdir()
    for name in ("a", "own", "last"):
        (root / "there" / name).write_text("x")
    lines = ["n~/there\0fa\0", "w~/there/tmp", "w~/there/own", "d~/there", "s~/there/no"]
    found = record(root, *lines, "w~/there/last")
    assert found["dirs"] == ["there"]
    assert found["made_in"] == {"there": ["last", "own"]}
    assert found["as_of"].keys() == {"there", "there/no"}


@pytest.mark.parametrize("names", ["", "fa\0fb\0", "da\0", None])
def test_a_directory_whose_names_somebody_else_changed_is_not(
    names: str | None, root: pathlib.Path
) -> None:
    """One came, one went, one is another kind now, or nobody knows."""
    (root / "there").mkdir()
    for name in ("a", "own"):
        (root / "there" / name).write_text("x")
    noted = [] if names is None else [f"n~/there\0{names}"]
    found = record(root, *noted, "w~/there/own", "d~/there")
    assert found["dirs"] == ["there"]
    assert found["as_of"] == {}


@pytest.mark.parametrize(("noted", "is_same"), [("da\0", True), ("fa\0", False)])
def test_a_directory_in_the_place_of_a_file_is_another_name(
    noted: str, is_same: bool, root: pathlib.Path
) -> None:
    (root / "there/a").mkdir(parents=True)
    (root / "there/own").write_text("x")
    found = record(root, f"n~/there\0{noted}", "w~/there/own", "d~/there")
    assert found["as_of"].keys() == ({"there"} if is_same else set())


def test_what_is_installed_and_what_the_host_keeps_does_not_count(root: pathlib.Path) -> None:
    found = record(
        root, "r/usr/lib/x", "r/etc/passwd", "d/usr/share", "r/bin/sh", "s/lib/y", "r~/.host/state"
    )
    assert found["files"] == found["links"] == found["dirs"] == []


def test_variables_that_programs_ask_for(root: pathlib.Path) -> None:
    found = record(
        root, "vGIT_AUTHOR_NAME", "vLC_ALL", "vPATH", "vLD_LIBRARY_PATH", "vTMPDIR", "fLEVEL"
    )
    assert found["variables"] == ["GIT_AUTHOR_NAME", "LC_ALL", "LEVEL", "TZ"]
    assert found["of_project"] == ["LEVEL"]


def test_a_program_that_said_that_it_has_the_library(root: pathlib.Path) -> None:
    found = record(root, "X12 /usr/bin/cat", "P12 11", "S13 tools/run", "P13 11")
    assert found["programs"] == ["/usr/bin/cat", str(root / "tools/run")]
    assert found["missed"] + found["unheard"] == []


@pytest.mark.parametrize("line", ["X12 /opt/cat", "S12 /opt/cat"])
def test_a_program_that_never_said_it_is_named(root: pathlib.Path, line: str) -> None:
    assert record(root, line)["unheard"] == [
        "nobody watched what /opt/cat used: it did not say that it has the library"
    ]


def test_a_program_that_did_not_start_is_not_named(root: pathlib.Path) -> None:
    found = record(root, "X12 /opt/cat", "x12 /opt/cat", "pno-such-tool")
    assert (found["missed"], found["programs"]) == ([], [])
    assert found["searched"] == ["no-such-tool"]


def test_a_program_counts_by_where_the_path_leads(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for place in ("early", "late"):
        (root / place).mkdir()
        (root / place / "tool").write_text("")
    (root / "late/tool").chmod(0o755)
    monkeypatch.setenv("PATH", f"{root}/early:{root}/late")
    found = record(root, "s~/early/tool", "s~/early/other", "X12 ~/late/tool", "P12 11")
    assert found["searched"] == ["tool"]
    assert found["links"] == ["early/other"]
    (root / "early/tool").chmod(0o755)
    found = record(root, "s~/early/tool", "X12 ~/late/tool", "P12 11")
    assert found["searched"] == []
    assert found["links"] == ["early/tool"]


def test_a_process_that_becomes_one_program_after_the_other(root: pathlib.Path) -> None:
    found = record(root, "X12 /usr/bin/env", "P12 11", "X12 /opt/cat")
    assert found["unheard"] == [
        "nobody watched what /opt/cat used: it did not say that it has the library"
    ]


def test_a_program_that_can_not_be_heard_is_named_with_the_reason(root: pathlib.Path) -> None:
    found = record(root, "X12 /opt/tool", "U/opt/tool: it is a program of Go")
    assert found["unheard"] == ["nobody watched what /opt/tool used: it is a program of Go"]
    assert found["programs"] == ["/opt/tool"]


def test_a_shell_that_never_said_it_is_named(root: pathlib.Path) -> None:
    assert record(root, "C11 /bin/sh", "P12 11")["unheard"] == []
    assert record(root, "C11 /bin/sh")["unheard"] == [
        "nobody watched what a shell used: it did not say that it has the library"
    ]


def test_a_container_is_named_by_its_image_alone(root: pathlib.Path) -> None:
    found = record(
        root,
        "X12 /usr/bin/docker",
        "Adocker\x1frun\x1f--rm\x1falpine:3\x1fcat\x1f/x",
        "U/usr/bin/docker: it is a program of Go",
    )
    assert found["unheard"] == [
        "started docker with image alpine:3; nobody watched what the container read"
    ]


def test_a_library_with_its_own_calls_is_named(root: pathlib.Path) -> None:
    assert record(root, "L/opt/libfast.so")["unheard"] == [
        "/opt/libfast.so can use files that nobody hears: it calls the kernel itself"
    ]


def test_a_new_file_beside_a_program_that_nobody_heard_counts_as_it_was_left(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_stage, "_TICK_NS", 60_000_000_000)
    (root / "made").write_text("x")
    assert record(root, "r~/made")["files"] == ["made"]
    assert record(root, "U/opt/tool: why", "r~/made")["left"] == ["made"]


def test_a_look_in_a_listed_directory_asks_nothing_more(root: pathlib.Path) -> None:
    """The names there and what each is are compared with the directory. Where a link points is
    not, and neither is a name that the stage itself gave."""
    (root / "notes/deep").mkdir(parents=True)
    for name in ("one.txt", "own.txt", "deep/two.txt"):
        (root / "notes" / name).write_text("x")
    (root / "notes/link").symlink_to("one.txt")
    looks = ["one.txt", "deep", "gone.txt", "link", "own.txt", "deep/two.txt"]
    found = record(root, "w~/notes/own.txt", "d~/notes", *(f"l~/notes/{name}" for name in looks))
    assert found["dirs"] == ["notes"] and found["made_in"] == {"notes": ["own.txt"]}
    assert found["links"] == ["notes/deep/two.txt", "notes/gone.txt", "notes/link"]
    found = record(root, *(f"l~/notes/{name}" for name in ("one.txt", "gone.txt")))
    assert found["links"] == ["notes/gone.txt", "notes/one.txt"]


def test_a_module_that_a_started_python_looked_for(root: pathlib.Path) -> None:
    for name in ("pack/__init__.py", "pack/json.py", "words.py"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text("")
    looks = ["i~/words", "i~/json", "i~/pack/pack.json", "i~/pack", "i/usr/lib/python3/plugin"]
    found = record(root, *looks)
    assert {"words", "words.so", "words.py", "pack/json.py", "pack/__init__.py"} <= {
        *found["links"]
    }
    assert not [one for one in found["links"] if one.startswith(("json", "/")) or "pyc" in one]
    assert (
        record(root, "i~/plugin")["links"][-1] == "plugin.so"
        and found["missed"] + found["unheard"] == []
    )


def test_a_python_whose_looks_for_modules_nobody_hears_is_named(root: pathlib.Path) -> None:
    (root / "words.txt").write_text("x")
    found = record(root, "r~/words.txt", "I/opt/python3.11")
    assert found["unheard"] == [_library.MODULES.format("/opt/python3.11")]
    assert found["files"] == ["words.txt"]


def test_the_modules_that_a_program_of_the_load_looked_for(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = _load._Load(str(root), "", ())
    load.notes = str(root.parent / f"{root.name}.notes")
    pathlib.Path(load.notes).write_bytes(notes([f"i{root}/plugin", "I/opt/python3.11"]))
    monkeypatch.setattr(_load, "_held", types.SimpleNamespace(end=lambda: None))
    monkeypatch.setattr(_load, "_missed", {})
    _load._end_notes(load)
    load.names_of_modules()
    assert {f"{root}/plugin", f"{root}/plugin.py"} <= load.uses["link"].keys()
    assert [*_load._missed] == [_library.MODULES.format("/opt/python3.11")]


def test_what_a_program_removed_is_as_it_left_it(root: pathlib.Path) -> None:
    found = record(root, "r~/words.txt", "g~/words.txt", "g~/unread.txt", "r/usr/x", "g/usr/x")
    assert found["left"] == ["words.txt"] and found["files"] == found["links"] == []


def test_what_a_forked_process_told_of_its_variables_and_connections(root: pathlib.Path) -> None:
    assert record(root, "E", "N")["missed"] == [
        "it took all variables at once; which of them it used is not compared",
        "it used the network; what came back is not compared",
    ]


OWN = {
    "it read what it wrote": (["w~/x", "r~/x"], ["x"]),
    "it looked whether what it wrote is there": (["w~/x", "s~/x"], ["x"]),
    "it looked for what it took away": (["g~/x", "s~/x"], ["x"]),
    "it looked before it wrote": (["s~/x", "w~/x"], []),
    "it only wrote": (["w~/x", "g~/x", "w~/x", "a~/log", "a~/log"], []),
    "it wrote beside it and put that in its place": (["w~/x.1", "h~/x.1", "w~/x", "g~/x.1"], []),
    "it listed what it wrote": (["w~/d/x", "d~/d"], ["d/x"]),
    "it listed first": (["d~/d", "w~/d/x"], []),
    "it looked below its own directory": (["m~/d", "l~/d/x"], ["d/x"]),
    "it read one name of a file that has two": (["w~/x", "H~/x\0~/y", "w~/y", "r~/x"], ["x", "y"]),
}


@pytest.mark.parametrize("case", OWN)
def test_where_it_looked_after_a_change_of_its_own(case: str, root: pathlib.Path) -> None:
    lines, seen = OWN[case]
    assert record(root, *lines)["own_seen"] == seen


def test_an_own_directory_that_it_listed(root: pathlib.Path) -> None:
    found = record(root, "m~/d", "w~/d/x", "d~/d", "d~/e", "g~/d/x")
    assert (found["own_listed"], found["own_changed"]) == (["d"], ["d/", "d/x"])


def test_a_directory_that_it_put_in_the_place_of_another_changed_all_that_lies_there(
    root: pathlib.Path,
) -> None:
    lines = ("m~/new", "g~/d", "m~/d", "h~/e.1", "w~/e", "g~/e.1")
    assert record(root, *lines)["own_changed"] == ["d", "e", "e.1", "new/"]


def test_a_lock_file_that_it_opened_again_is_no_look_at_it(root: pathlib.Path) -> None:
    """Two stages that lock each other out by one file take nothing from it."""
    lines = ("b~/lock", "b~/lock", "b~/base", "b~/base")
    (root / "lock").write_text(""), (root / "base").write_text("x")
    assert record(root, *lines)["own_seen"] == ["base"]


def test_what_it_changed_has_its_real_name(root: pathlib.Path) -> None:
    (root / "real").mkdir(), (root / "led").symlink_to("real")
    found = record(root, "w~/led/x", "r~/led/x", "w~/real/../led/y")
    assert (found["own_changed"], found["own_seen"]) == (["real/x", "real/y"], ["real/x"])
