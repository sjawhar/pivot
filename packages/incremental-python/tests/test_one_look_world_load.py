"""A load keeps where a directory outside of the root lies. Somebody that the load does not hear can make
a link into the root in its place between two looks of one file of the load: another program, which the
load did not start. The second look then reads a file of the root, and the load has to name it."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import textwrap

# Another program, started before the load: once it is told, it puts a link to the root in the place of
# the directory, and says when that is done.
HELPER = """
import os, sys
go, done, there, root = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
os.read(go, 1)
os.rename(there, there + ".old")
os.symlink(root, there)
os.write(done, b"x")
"""

HOST = """
import builtins, os, subprocess, sys
import incremental_watch as watch

root = os.getcwd()
sys.path.insert(0, root)
sys.dont_write_bytecode = True
go_r, go_w = os.pipe()
done_r, done_w = os.pipe()
helper = subprocess.Popen(
    [sys.executable, "-c", {helper!r}, str(go_r), str(done_w), {there!r}, root], pass_fds=(go_r, done_w)
)
fired = []


def other_program_makes_a_link():
    fired.append(True)
    os.write(go_w, b"x")
    os.read(done_r, 1)


builtins.other_program_makes_a_link = other_program_makes_a_link
watch.load_begins(root, until=__file__)
import project
watch.load_is_over()
helper.wait()
print(bool(fired))
print(os.path.islink({there!r}))
print([one for one in watch.questions()[0] if "words" in str(one)])
"""

PROJECT = """
import os
there = {there!r}
os.path.exists(there + "/words.txt")
other_program_makes_a_link()
print(os.path.exists(there + "/words.txt"))
"""


def test_one_look_world_a_link_that_another_program_makes_between_two_looks_of_a_load_counts(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "words.txt").write_text("")
    there = tmp_path / "there"
    there.mkdir()
    (root / "project.py").write_text(textwrap.dedent(PROJECT.format(there=str(there))))
    host = tmp_path / "small_host.py"
    host.write_text(textwrap.dedent(HOST.format(helper=HELPER, there=str(there))))
    done = subprocess.run(
        [sys.executable, str(host)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    read, fired, is_link, named = done.stdout.splitlines()
    assert fired == "True", f"UNKNOWN: the other program was never told: {done.stdout!r}"
    assert is_link == "True", f"UNKNOWN: the other program made no link: {done.stdout!r}"
    assert read == "True", f"UNKNOWN: the second look did not read words.txt of the root: {done.stdout!r}"
    assert named == "[{'link': 'words.txt'}]", (
        "WRONG KEEP: the load read words.txt of the root through a link that another program made between two"
        " of its looks, and its questions do not name it, so a later change of words.txt keeps the load:"
        f" {named}"
    )
