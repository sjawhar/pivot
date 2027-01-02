"""A hook that hears only the events of Python that it asks for, and what the watch costs a host that no load goes on in.

A host calls `id` and looks at paths hundreds of thousands of times. Each test has a program of its own, since a hook is for
good.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap

import pytest


def runs(program: str, cwd: pathlib.Path) -> str:
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)], cwd=cwd, capture_output=True, text=True
    )
    assert not done.returncode, done.stderr
    return done.stdout


def test_the_events_that_were_asked_for_are_told_as_python_tells_them(tmp_path: pathlib.Path) -> None:
    said = runs(
        """
        import os, sys
        from incremental_python import hear_events

        ours, pythons, every = [], [], set()
        names = {"open", "os.listdir", "os.rename", "import", "a name of its own"}
        hear_events(lambda *event: ours.append(event), names)

        def hears(event, args):
            every.add(event)
            if event in names:
                pythons.append((event, args))

        sys.addaudithook(hears)
        with open("one", "w"):
            pass
        os.rename("one", os.fsencode("two"))
        os.listdir()
        import colorsys
        sys.audit("a name of its own", 1, None)
        sys.audit("another name")
        id(ours)
        assert ours == pythons and {name for name, _ in ours} == names, (ours, pythons)
        assert all(type(name) is str and type(args) is tuple for name, args in ours)
        assert {"builtins.id", "another name"} < every, "the control"
        print("done")
        """,
        tmp_path,
    )
    assert said == "done\n"


def test_what_it_raises_the_call_raises(tmp_path: pathlib.Path) -> None:
    said = runs(
        """
        import os
        from incremental_python import hear_events

        class No(Exception): ...

        def refuses(event, args):
            raise No(event, *args)

        hear_events(refuses, {"os.listdir"})
        try:
            os.listdir(".")
        except No as error:
            print(error.args)
        os.scandir(".").close()
        """,
        tmp_path,
    )
    assert said == "('os.listdir', '.')\n"


def test_a_trace_function_hears_nothing_of_it(tmp_path: pathlib.Path) -> None:
    said = runs(
        """
        import os, sys
        from incremental_python import hear_events

        heard, traced = [], []

        def hears(event, args):
            heard.append(event)

        def asks():
            os.listdir(".")

        hear_events(hears, {"os.listdir"})
        for way in (sys.settrace, sys.setprofile):
            way(lambda frame, event, given: traced.append(frame.f_code.co_name))
            asks()
            way(None)
        print(heard, "asks" in traced, "hears" in traced)
        """,
        tmp_path,
    )
    assert said == "['os.listdir', 'os.listdir'] True False\n"


def test_another_interpreter_of_the_process_is_not_heard(tmp_path: pathlib.Path) -> None:
    said = runs(
        """
        import os
        import _interpreters
        from incremental_python import hear_events

        heard = []
        hear_events(lambda event, args: heard.append(args), {"os.listdir"})
        other = _interpreters.create()
        failed = _interpreters.exec(other, "import os; os.listdir('/')")
        assert failed is None, failed
        _interpreters.destroy(other)
        os.listdir(".")
        print(heard)
        """,
        tmp_path,
    )
    assert said == "[('.',)]\n"


def test_the_watch_is_called_for_no_event_that_it_does_not_hear(tmp_path: pathlib.Path) -> None:
    said = runs(
        """
        import os
        import incremental_python
        from incremental_watch import _hooks

        called, real = [], _hooks._hear

        def hears(event, args):
            called.append(event)
            real(event, args)

        _hooks._hear = hears
        _hooks.install(())
        for _ in range(100):
            id(called)
        os.listdir(".")
        print({*called} - _hooks._HEARD, "os.listdir" in called)
        """,
        tmp_path,
    )
    assert said == "set() True\n"


def test_the_watch_hears_without_the_module_and_loads_it_for_nobody(tmp_path: pathlib.Path) -> None:
    """A process of stages has no module of the engine, and each stage would use its file."""
    (tmp_path / "words.txt").write_text("")
    said = runs(
        """
        import importlib.util, os, sys
        import incremental_watch as watch

        watch.load_begins(os.getcwd(), until="/nowhere/host.py")
        open("words.txt").close()
        watch.load_is_over()
        print(watch.questions()[0], "incremental_python" in sys.modules)
        assert importlib.util.find_spec("incremental_python") is not None, "the control"
        """,
        tmp_path,
    )
    assert said == "[{'file': 'words.txt'}] False\n"


@pytest.mark.parametrize("look", ["stat", "lstat", "access", "readlink"])
def test_after_a_load_a_look_is_no_more_than_pythons_own(tmp_path: pathlib.Path, look: str) -> None:
    """One function more is called while nobody is told; while a load goes on, the look is heard."""
    (tmp_path / "link").symlink_to("nowhere")
    (tmp_path / "file").write_text("")
    said = runs(
        f"""
        import os, sys
        import incremental_watch as watch

        def calls():
            names = []
            sys.setprofile(lambda frame, event, given: names.append(frame.f_code.co_name) if event == "call" else None)
            os.{look}("{"link" if look == "readlink" else "file"}"{", os.R_OK" if look == "access" else ""})
            sys.setprofile(None)
            return names

        watch.load_begins(os.getcwd(), until="/nowhere/host.py")
        meanwhile = calls()
        watch.load_is_over()
        print(calls(), len(meanwhile) > 1, len(watch.questions()[0]))
        """,
        tmp_path,
    )
    asked = 2 if look == "lstat" else 1  # also whether the file is a link
    assert said == f"['look'] True {asked}\n"
