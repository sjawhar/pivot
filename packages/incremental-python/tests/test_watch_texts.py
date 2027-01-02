"""The variables that the command or the script of a started program names."""

from __future__ import annotations

import fcntl
import os
import pathlib
import subprocess
import sys
import time
from collections.abc import Callable, Iterator

import pytest

import incremental_watch as watch
from incremental_watch import _explain, _hooks, _kept, _stage, _texts

type Work = Callable[[], object]
type Finish = Callable[[Work], watch.Record]

PYTHON = sys.executable
TAKES = "import os\nprint(os.environ['LEVEL'])\n"


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    made = tmp_path / "project"
    made.mkdir()
    (made / "level.sh").write_text("echo $LEVEL\n")
    (made / "level.py").write_text(TAKES)
    for name, first in (("script", "/bin/sh"), ("tool", "/usr/bin/env -S python3 -u")):
        (made / name).write_text(f"#!{first}\n{(made / 'level.sh').read_text()}")
        (made / name).chmod(0o755)
    (made / "tool").write_text(f"#!/usr/bin/env -S python3 -u\n{TAKES}")
    monkeypatch.chdir(made)
    for name in list(os.environ):
        if name not in {"PATH", "TMPDIR"}:
            monkeypatch.delenv(name)
    monkeypatch.setenv("LEVEL", "1")
    monkeypatch.setenv("OTHER", "1")
    # A program that nobody hears could have changed what is newer than the stage.
    time.sleep(2 * _stage._TICK_NS / 1e9)
    return made


@pytest.fixture
def stage(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Finish]:
    monkeypatch.setattr(_stage, "_earlier", _stage.Seen())
    monkeypatch.setattr(_stage, "_ended", ())
    monkeypatch.setattr(_stage, "_kept", _kept.Kept(_hooks.is_of_project))
    watch.install(own=[root / "host"])

    def run(work: Work) -> watch.Record:
        watch.begin(str(root), str(root / ".scratch"))
        try:
            work()
        finally:
            watch.pause()
        return watch.finish_stage()

    yield run
    watch.pause()


def runs(*words: str, **how: object) -> Work:
    return lambda: subprocess.run(words, check=False, capture_output=True, **how)  # pyright: ignore


COMMANDS = {
    "sh -c TEXT": runs("sh", "-c", "echo $LEVEL"),
    "bash with options": runs("/bin/bash", "-eo", "pipefail", "-c", "echo ${LEVEL:-1}"),
    "bash with a long option": runs("bash", "--rcfile", "none", "-c", "echo ${LEVEL:-1}"),
    "a word of another program in it": runs("sh", "-c", "printenv LEVEL"),
    "shell=True": lambda: subprocess.run("echo $LEVEL", shell=True, check=True),
    "os.system": lambda: os.system("echo $LEVEL"),
    "os.posix_spawn": lambda: os.waitpid(
        os.posix_spawn("/bin/sh", ["sh", "-c", "echo $LEVEL"], os.environ), 0
    ),
    "a copy of all variables": lambda: subprocess.run(
        ["sh", "-c", "echo $LEVEL"], check=True, env={**os.environ, "MORE": "1"}
    ),
    "sh FILE": runs("sh", "level.sh"),
    "sh FILE in another directory": runs("sh", "project/level.sh", cwd=".."),
    "a script": runs("./script"),
    "a script in another directory": runs("project/script", cwd=".."),
    "python -c TEXT": runs(PYTHON, "-c", TAKES),
    "python with options": runs(PYTHON, "-Iu", "-X", "utf8", "-Wignore", "-c", TAKES),
    "python FILE": runs(PYTHON, "-X", "utf8", "level.py", "-c", "OTHER"),
    "a script for Python": runs("./tool"),
}


@pytest.mark.parametrize("way", COMMANDS)
def test_a_variable_that_the_text_names_counts(way: str, stage: Finish) -> None:
    record = stage(COMMANDS[way])
    assert record["named"] == ["LEVEL"]
    assert "LEVEL" in record["variables"]
    assert "OTHER" not in record["variables"]
    words = "the variables LEVEL: a command or script that ran names them"
    assert words in watch.explain(record)
    assert not [said for said in record["missed"] if "nobody looked" in said]


def test_a_script_along_the_path_is_looked_at_too(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", f"{root}:{os.environ['PATH']}")
    assert stage(runs("script"))["named"] == ["LEVEL"]


@pytest.mark.parametrize("way", ["sh FILE", "a script", "python FILE", "a script for Python"])
def test_the_script_itself_is_read(way: str, stage: Finish) -> None:
    file = {"sh FILE": "level.sh", "a script": "script", "python FILE": "level.py"}.get(way, "tool")
    assert file in stage(COMMANDS[way])["files"]


@pytest.mark.parametrize(
    "work",
    [
        runs("sh", "-c", "echo $LEVEL", env={"LEVEL": "2", "PATH": "/bin"}),
        runs("sh", "-c", "echo $LEVEL", env={"LEVEL": "", "PATH": "/bin"}),
        runs("echo", "-c", "$LEVEL"),
        runs("sh", "-c", "echo LEVELS $1 $?", "$LEVEL"),
        runs(PYTHON, "-m", "LEVEL"),
        runs(PYTHON, "-V", "LEVEL"),
        runs("sh", "-c", "trap 'echo LEVEL' TERM LEVEL; LEVEL=2"),
        runs("true"),
    ],
)
def test_another_one_does_not(work: Work, stage: Finish) -> None:
    record = stage(work)
    assert record["named"] == []
    assert "LEVEL" not in record["variables"]


@pytest.mark.parametrize(
    "words",
    [
        ["sh", "-c", "echo ${UNSET:-1} ${#UNSET}"],
        ["sh", "-c", 'test "$UNSET"'],
        [PYTHON, "-c", "import os; os.environ.get('UNSET', 1)"],
        [PYTHON, "-c", "import os; os.getenv( 'UNSET')"],
        [PYTHON, "-c", "from os import environb; environb.get(b'UNSET')"],
        [PYTHON, "-c", "import os; os.environ['UNSET']"],
        [PYTHON, "-c", "import os; 'UNSET' not in os.environ"],
        ["sh", "-c", "[ -v UNSET ] && echo $((1 + UNSET))"],
        ["awk", 'BEGIN { print $NF, ENVIRON["UNSET"] }'],
        ["timeout", "5", "sh", "-c", "echo $UNSET"],
    ],
)
def test_one_that_is_not_set_counts_where_the_text_asks_for_it(
    words: list[str], stage: Finish
) -> None:
    assert stage(runs(*words))["named"] == ["UNSET"]


def test_a_name_that_stands_in_a_constant_counts(stage: Finish) -> None:
    text = "import os; key: str = 'LEVEL'; os.environ.get(key)"
    assert stage(runs(PYTHON, "-c", text))["named"] == ["LEVEL"]


def test_a_word_that_is_no_variable_does_not_count(stage: Finish) -> None:
    assert stage(runs("sh", "-c", "UNSET=1; echo UNSET"))["named"] == []
    assert stage(runs(PYTHON, "-c", "UNSET = 'UNSET'; print(UNSET)"))["named"] == []


def test_a_text_that_nobody_can_look_through_is_said(root: pathlib.Path, stage: Finish) -> None:
    (root / "long.sh").write_text("#" * _texts.LONGEST + "\n")
    (root / "code.pyc").write_bytes(b"\0\1LEVEL")

    def why(work: Work) -> list[str]:
        return [said for said in stage(work)["missed"] if said.startswith("nobody looked")]

    def said(program: str, why: str) -> list[str]:
        return [_stage._UNREAD.format(program, why)]

    assert why(runs("sh", "long.sh")) == said("sh", f"it has more than {_texts.LONGEST} bytes")
    assert why(runs("sh", input=b"echo $LEVEL")) == said("sh", _texts._FROM_INPUT)
    assert why(runs(PYTHON, "-", input=b"")) == said(PYTHON, _texts._FROM_INPUT)
    assert why(runs(PYTHON, "code.pyc")) == said(PYTHON, "it is no text")
    assert why(runs(PYTHON, ".")) == said(PYTHON, "it is no file")
    (root / "closed.sh").symlink_to("closed.sh")
    assert why(runs("sh", "closed.sh")) == said("sh", "Too many levels of symbolic links")
    assert why(runs("sh", "level.sh")) == []


def test_an_error_in_a_command_stays_the_one_of_python(stage: Finish) -> None:
    def work() -> None:
        with pytest.raises(TypeError, match="expected str, bytes or os.PathLike object, not int"):
            subprocess.run(["sh", "-c", "true"], env={"LEVEL": 1}, check=True)  # pyright: ignore
        with pytest.raises(UnicodeEncodeError):
            subprocess.run(["sh", "-c", "\ud800"], check=True)

    assert [said for said in stage(work)["missed"] if said.startswith("nobody looked")]


def test_a_variable_of_a_session_is_said(stage: Finish) -> None:
    record = stage(runs("sh", "-c", "ls $PWD"))
    assert record["named"] == []
    assert (
        record["missed"][0] == "it asked for PWD, which is not compared: each session has its own"
    )


def test_the_programs_are_named_too(stage: Finish) -> None:
    record = stage(runs("sh", "level.sh"))
    record["programs"] = ["/usr/bin/dash", "/usr/bin/cat"]
    assert watch.explain(record)[-1] == _explain.OF_PROGRAMS.format("cat, dash")


def is_locked(path: pathlib.Path) -> bool:
    """For another process: this one could always take it."""
    tries = f"import fcntl; fcntl.lockf(open({str(path)!r}, 'r+'), fcntl.LOCK_EX | fcntl.LOCK_NB)"
    return subprocess.run([PYTHON, "-c", tries], capture_output=True, check=False).returncode != 0


def test_a_lock_on_what_the_stage_has_open_stays(root: pathlib.Path, stage: Finish) -> None:
    held = open(root / "script", "r+")  # noqa: SIM115
    held_too = open(root / "level.sh", "r+")  # noqa: SIM115
    with held, held_too:
        for file in (held, held_too):
            fcntl.lockf(file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def work() -> None:
            subprocess.run(["sh", "./level.sh"], check=False)
            os.path.getsize("script")
            os.listdir(".")
            _hooks._hear("subprocess.Popen", ("./script", ["./script"], None, None))

        record = stage(work)
        assert record["named"] == []
        why = "this process has the file open, and would lose its locks on it"
        for program in ("sh", "./script"):
            assert _stage._UNREAD.format(program, why) in record["missed"]
        assert is_locked(root / "script")
        assert is_locked(root / "level.sh")
        with open(root / "script"):
            pass
        assert not is_locked(root / "script"), (
            "the kernel keeps it now, and this test shows nothing"
        )


@pytest.mark.parametrize("words", [("-m", "tool"), ("-V", "level.py"), ("-h", "level.py")])
def test_a_word_that_python_does_not_run_is_no_file(words: tuple[str, ...], stage: Finish) -> None:
    assert stage(runs(PYTHON, *words))["files"] == []


@pytest.mark.parametrize("first", ["/usr/bin/env python3", "/usr/bin/env -S python3 -u", PYTHON])
def test_a_script_is_read_as_one_of_the_program_in_its_first_line(
    first: str, root: pathlib.Path, stage: Finish
) -> None:
    """A variable that is not set is known only from how the language asks for it."""
    (root / "tool").write_text(f"#!{first}\nimport os\nos.environ.get('ABSENT')\n")
    assert stage(runs("./tool"))["named"] == ["ABSENT"]
