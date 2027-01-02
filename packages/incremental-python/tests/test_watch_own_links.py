"""A name that the stage gave a link itself covers that name, and nothing of what it leads to. The stage can make the
link, turn it or take it away, before or after it uses it, and another thread or program of it can do that in the middle of
a call."""

from __future__ import annotations

import pathlib
import subprocess
import time

import pytest

from test_watch_programs import Stages, root, stages  # noqa: F401 - fixtures

CRATE = pathlib.Path(__file__).parent.parent
MAKES = "os.symlink('two.txt', 'mine')"
TURNS = "os.symlink('two.txt', 'new'); os.replace('new', 'led')"
TURNS_BY_PROGRAM = "os.symlink('two.txt', 'new'); run('mv', '-T', 'new', 'led')"
READS = {"Python": "open({!r}).read()", "a program": "run('cat', {!r})"}
BEFORE = """
import os, subprocess, sys, threading
def run(*words):
    done = subprocess.run(words, capture_output=True, text=True)
    assert not done.returncode, (words, done)
    return done.stdout
def held(event, name, other):
    at, over = threading.Event(), threading.Event()
    def hold(what, given):
        if what == event and name in given and not at.is_set():
            at.set(); assert over.wait(20)
    sys.addaudithook(hold)  # after the watch's own, so that has heard the call, which is not made yet
    thread = threading.Thread(target=lambda: (at.wait(20), other(), over.set()))
    thread.start()
    return thread
"""


@pytest.fixture(autouse=True)
def files(root: pathlib.Path) -> None:  # noqa: F811
    for name in ("one.txt", "two.txt"):
        (root / name).write_text(name)
    (root / "second").mkdir()
    (root / "led").symlink_to("one.txt")
    (root / "theirs").symlink_to("two.txt")
    time.sleep(0.05)  # so that all of it is older than the stage


@pytest.fixture(scope="session")
def hold(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Stops a program between the kernel and the library that hears it."""
    made = tmp_path_factory.mktemp("hold") / "hold"
    subprocess.run(["cc", "-O1", "-Wall", "-Werror", "-o", made, CRATE / "tests/programs/hold.c"], check=True)
    return str(made)


@pytest.mark.parametrize("reader", READS)
@pytest.mark.parametrize(
    ("work", "used"),
    [
        pytest.param(f"{MAKES}; READ", {"two.txt"}, id="made-read"),
        pytest.param(f"{MAKES}; READ; os.unlink('mine')", {"two.txt"}, id="made-read-removed"),
        pytest.param(f"{TURNS}; LED", {"two.txt"}, id="turned-read"),
        pytest.param(f"{TURNS_BY_PROGRAM}; LED", {"two.txt"}, id="turned-by-a-program-read"),
        pytest.param(f"LED; {TURNS}", {"one.txt"}, id="read-turned"),
        pytest.param(f"LED; {TURNS_BY_PROGRAM}", {"one.txt"}, id="read-turned-by-a-program"),
        pytest.param(f"LED; {TURNS}; LED", {"one.txt", "two.txt"}, id="read-turned-read"),
        pytest.param("LED; os.unlink('led')", {"one.txt"}, id="read-removed"),
        pytest.param("LED; run('rm', 'led')", {"one.txt"}, id="read-removed-by-a-program"),
        pytest.param("LED; os.rename('led', 'moved')", {"one.txt"}, id="read-moved"),
        pytest.param("os.rename('led', 'mine'); READ", {"one.txt"}, id="moved-read"),
        pytest.param(f"{MAKES}; os.symlink('mine', 'mine-too'); TOO", {"two.txt"}, id="a-link-to-a-link"),
        pytest.param("os.symlink('theirs', 'mine'); READ", {"theirs"}, id="to-a-link-of-somebody-else"),
    ],
)
def test_the_file_behind_a_link_of_the_stage_counts(reader: str, work: str, used: set[str], stages: Stages) -> None:  # noqa: F811
    for word, name in {"READ": "mine", "LED": "led", "TOO": "mine-too"}.items():
        work = work.replace(word, READS[reader].format(name))
    (one,) = stages(BEFORE + work)
    assert used <= {*one["files"]}, one
    if reader == "Python":  # the notes of a program are read at the end, and then count what the link leads to as well
        assert not {"one.txt", "two.txt", "theirs"} - used & {*one["files"], *one["links"]}, one


@pytest.mark.parametrize("reader", READS)
@pytest.mark.parametrize(
    "work",
    [
        "open('own.txt', 'w').write('some'); os.symlink('own.txt', 'mine'); READ",
        "run('sh', '-c', 'echo some > own.txt'); run('ln', '-s', 'own.txt', 'mine'); READ",
        "os.symlink('own.txt', 'mine'); open('own.txt', 'w').write('some'); READ",
        "os.symlink('own.txt', 'mine'); open('mine', 'w').write('some'); READ",
        "os.mkdir('made'); open('made/own.txt', 'w').write('some'); os.symlink('made/own.txt', 'mine'); READ",
    ],
)
def test_what_the_stage_made_is_its_own_by_way_of_its_link_too(reader: str, work: str, stages: Stages) -> None:  # noqa: F811
    """Else it would run again each time."""
    (one,) = stages(BEFORE + work.replace("READ", READS[reader].format("mine")))
    assert (one["files"], one["dirs"]) == ([], []), one


def test_a_link_that_the_stage_only_makes_or_turns_uses_nothing(stages: Stages) -> None:  # noqa: F811
    (one,) = stages(f"{BEFORE}{MAKES}; {TURNS}; os.symlink('theirs', 'other'); run('ln', '-s', 'one.txt', 'more')")
    assert not {"one.txt", "two.txt", "theirs"} & {*one["files"], *one["links"], *one["left"]}, one


@pytest.mark.parametrize(
    "work",
    [
        "assert os.path.islink('led'); os.unlink('led'); os.symlink('two.txt', 'led')",
        "os.lstat('led'); os.symlink('two.txt', 'new'); os.replace('new', 'led')",
        "assert os.readlink('led') == 'one.txt'; os.symlink('two.txt', 'new'); os.replace('new', 'led')",
        "os.symlink('one.txt', 'mine'); assert os.path.islink('mine') and os.readlink('mine') == 'one.txt'",
        "run('ln', '-sfn', 'two.txt', 'led')",
    ],
)
def test_a_link_that_is_put_in_the_place_of_another_does_not_use_what_that_led_to(
    work: str, stages: Stages  # noqa: F811
) -> None:
    """So a stage links its newest output, and somebody removes the oldest ones."""
    (one,) = stages(BEFORE + work)
    assert "one.txt" not in {*one["files"], *one["links"], *one["left"]} and "two.txt" not in one["files"], one


@pytest.mark.parametrize(
    "turn", ["os.rename('new', 'newest')", "os.replace('new', 'newest')", "run('mv', '-T', 'new', 'newest')"]
)
def test_a_link_to_a_folder_that_is_turned_to_another_does_not_use_the_first(
    turn: str, root: pathlib.Path, stages: Stages  # noqa: F811
) -> None:
    """A folder can't be put in the place of one with something in it, and a link to it can."""
    for name in ("one", "two"):
        (root / name).mkdir()
        (root / name / "own.txt").write_text(name)
    (root / "newest").symlink_to("one")
    (one,) = stages(f"{BEFORE}os.symlink('two', 'new'); {turn}")
    assert not {"one", "one/own.txt"} & {*one["files"], *one["dirs"], *one["links"], *one["left"]}, one


def test_a_look_behind_a_link_counts_where_the_stage_turns_it_later(stages: Stages) -> None:  # noqa: F811
    (one,) = stages(f"{BEFORE}assert os.path.exists('led'); {TURNS}")
    assert "one.txt" in one["links"], one


@pytest.mark.parametrize("looks", ["assert not os.path.exists('mine')", "run('sh', '-c', '! test -e mine')"])
def test_a_look_behind_a_link_of_the_stage_counts(looks: str, stages: Stages) -> None:  # noqa: F811
    (one,) = stages(f"{BEFORE}os.symlink('absent.txt', 'mine'); {looks}")
    assert "absent.txt" in one["links"] and one["got"]["absent.txt"] is None, one


@pytest.mark.parametrize("lists", ["os.listdir('mine')", "run('ls', 'mine/')", "[*os.scandir('mine')]"])
def test_the_names_behind_a_link_of_the_stage_count(lists: str, stages: Stages) -> None:  # noqa: F811
    (one,) = stages(f"{BEFORE}os.symlink('second', 'mine'); {lists}")
    assert "second" in one["dirs"], one


def test_links_that_lead_in_a_circle_end(stages: Stages) -> None:  # noqa: F811
    (one,) = stages("""
        import contextlib, os, subprocess
        os.symlink('there', 'back'); os.symlink('back', 'there'); os.symlink('self', 'self')
        for name in ('back', 'self'):
            with contextlib.suppress(OSError):
                open(name)
            subprocess.run(['cat', name], stderr=-3)
    """)
    assert one["missed"] == [], one


@pytest.mark.parametrize(
    ("work", "used"),
    [
        pytest.param("run(HOLD, 'led', 'mv', '-T', 'new', 'led', '--', 'cat', 'led')", "one.txt", id="read-held-turned"),
        pytest.param("run(HOLD, 'led', 'cat', 'led', '--', 'mv', '-T', 'new', 'led')", "two.txt", id="turn-held-read"),
        pytest.param("run(HOLD, 'led', 'rm', 'led', '--', 'cat', 'led')", "one.txt", id="read-held-removed"),
        pytest.param(
            "run(HOLD, 'led', 'rm', 'led', '--', 'sh', '-c', 'cat 0<>led')", "one.txt", id="read-to-change-held-removed"
        ),
        pytest.param(
            "run('cp', 'two.txt', 'own'); run(HOLD, 'led', 'mv', '-T', 'own', 'led', '--', 'sh', '-c', 'cat 0<>led')",
            "one.txt",
            id="read-to-change-held-replaced",
        ),
        pytest.param(
            "run(HOLD, 'led', 'rm', 'led', '--', sys.executable, '-c', 'print(open(\"led\", \"r+\").read())')",
            "one.txt",
            id="a-started-Python-read-to-change-held-removed",
        ),
        pytest.param(
            "turner = held('open', 'led', lambda: os.replace('new', 'led')); open('led').read(); turner.join()",
            "two.txt",
            id="announced-turned-read",
        ),
        pytest.param(
            "reader = held('os.rename', 'led', lambda: open('led').read()); os.replace('new', 'led'); reader.join()",
            "one.txt",
            id="turn-announced-read-turned",
        ),
    ],
)
def test_the_file_that_was_read_counts_where_the_link_turns_in_the_middle_of_a_call(
    work: str, used: str, hold: str, stages: Stages  # noqa: F811
) -> None:
    (one,) = stages(f"{BEFORE}HOLD = {hold!r}\nos.symlink('two.txt', 'new')\n{work}")
    assert used in one["files"] + one["left"], one


@pytest.mark.parametrize("mode", ["w", "a", "r+"])
@pytest.mark.parametrize("process", ["the stage's own", "forked"])
def test_a_write_through_a_link_that_turns_before_the_open_is_none_of_the_file_it_led_to(
    mode: str, process: str, stages: Stages  # noqa: F811
) -> None:
    write = (
        "turner = held('open', 'led', lambda: os.replace('new', 'led'));"
        f" file = open('led', {mode!r}); file.write('made'); file.close(); turner.join()"
    )
    if process == "forked":
        write = f"child = os.fork()\nif not child:\n    {write}\n    os._exit(0)\nassert os.waitpid(child, 0)[1] == 0"
    (one,) = stages(f"{BEFORE}os.symlink('two.txt', 'new')\n{write}\nopen('one.txt').read()")
    assert "one.txt" in one["files"] and "one.txt" not in one["own_changed"], one
    assert "two.txt" in one["own_changed"] and ("two.txt" in one["left"]) == (mode == "r+"), one
    assert mode != "a" or any("two.txt" in said for said in one["missed"]), one


@pytest.mark.parametrize("second", ["open('mine', 'a')", "open('mine', 'w')", "open('own.txt', 'w')"])
def test_a_file_that_it_writes_by_its_name_and_by_a_link_is_its_own(second: str, stages: Stages) -> None:  # noqa: F811
    (one,) = stages(
        f"{BEFORE}open('own.txt', 'w').write('some'); os.symlink('own.txt', 'mine')\n"
        f"with {second} as file:\n    file.write('more')\nopen('own.txt').read(); open('mine').read()"
    )
    assert (one["files"], one["left"]) == ([], []) and {"mine", "own.txt"} <= {*one["own_changed"]}, one


@pytest.mark.parametrize(
    "writes",
    [
        "import logging; log = logging.FileHandler('led'); log.emit(logging.makeLogRecord({'msg': 'x'})); log.close()",
        "run('sh', '-c', 'echo x >> led')",
    ],
)
def test_a_log_behind_its_own_link_is_looked_at_as_the_file_that_it_is(writes: str, stages: Stages) -> None:  # noqa: F811
    """The write changes it, so without that the look would count as one that found something else."""
    (one,) = stages(f"{BEFORE}os.symlink('two.txt', 'new'); os.replace('new', 'led'); {writes}")
    assert "two.txt" not in one["files"] and one["got"].get("two.txt", "file") == "file", one


@pytest.mark.parametrize("mode", ["w", "a", "r+"])
def test_a_write_through_a_link_that_stays_is_of_the_file_it_leads_to(mode: str, stages: Stages) -> None:  # noqa: F811
    (one,) = stages(f"{BEFORE}file = open('led', {mode!r}); file.write('made'); file.close(); open('one.txt').read()")
    assert "one.txt" in one["own_changed"] and "one.txt" not in one["files"], one
    assert ("one.txt" in one["left"]) == (mode != "w"), one
