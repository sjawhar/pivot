"""A program that puts a function of its own in place of one of `os`, around a load that is heard."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap

import pytest

HOST = """\
import runpy

import incremental_watch as watch


def load(root):
    watch.load_begins(root, until=__file__)
    runpy.run_path("pipeline.py")
    watch.load_is_over()
    return watch.questions()[0]
"""
OWN = """\
import dataclasses
import functools
import os
import shutil  # its import puts `os.stat` in a set, so it comes before one without a hash


@dataclasses.dataclass
class NoHash:
    real: object

    def __call__(self, path, *args, **named):
        asked.append(path)
        return self.real(path, *args, **named)


asked, python = [], os.stat
"""


def _said(root: pathlib.Path, program: str) -> list[str]:
    (root / "project").mkdir()
    (root / "project/pipeline.py").write_text("import os\nos.stat('a.txt')\n")
    (root / "project/a.txt").write_text("one")
    (root / "host.py").write_text(HOST)
    (root / "program.py").write_text(OWN + textwrap.dedent(program))
    done = subprocess.run(
        [sys.executable, str(root / "program.py")],
        cwd=root / "project",
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


@pytest.mark.parametrize("then", ["os.stat = NoHash(python)", "os.stat = python", "pass"])
def test_a_load_is_heard_whatever_a_program_put_there_before_or_since(
    then: str, tmp_path: pathlib.Path
) -> None:
    program = f"""
        os.stat = NoHash(python)
        import host
        print(host.load(os.getcwd()))
        {then}
        asked.clear()
        print(host.load(os.getcwd()), "a.txt" in asked)
    """
    found = "[{'file': 'a.txt'}]"
    assert _said(tmp_path, program) == [found, f"{found} {then != 'os.stat = python'}"]


def test_a_program_that_puts_its_own_there_for_each_load_gets_no_more_calls_each_time(
    tmp_path: pathlib.Path,
) -> None:
    program = """
        import sys

        def counts(path, *args, **named):
            frame, asked[:] = sys._getframe(), []
            while frame := frame.f_back:
                asked.append(frame)
            return python(path, *args, **named)

        os.stat = counts
        import host
        for _ in range(300):
            before = os.stat
            os.stat = NoHash(before)
            host.load(os.getcwd())
            os.stat = before
            host.load(os.getcwd())
        os.stat("a.txt")
        print(len(asked) < 5)
    """
    assert _said(tmp_path, program) == ["True"]
