"""What the load of a project read. The host is a small one: `host.py` imports the project, as a pipeline tool does."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import textwrap
import zipfile

import pytest

from incremental_watch import _hooks

HOST = """
import importlib, json, os, sys
import incremental_watch as watch

root, library = os.getcwd(), sys.argv[1] or None
sys.path[:0] = [root, os.path.join(root, "site-packages")]
sys.dont_write_bytecode = len(sys.argv) < 5

def load():
    watch.load_begins(root, until=__file__, own=[os.path.dirname(__file__)], library=library, scratch=sys.argv[2])
    try:
        import project
    finally:
        watch.load_is_over()
    os.path.exists("only the host asks for this.txt")
    return watch.questions()[0], watch.asked_by_libraries()

said = [load()]
for name, text in json.loads(sys.argv[3]).items():
    with open(name, "w") as file:
        file.write(text)
    for module in [name for name, held in sys.modules.items() if (getattr(held, "__file__", None) or "").startswith(root)]:
        if "site-packages" not in sys.modules[module].__file__:
            del sys.modules[module]
    said.append(load())
print(json.dumps([said, watch.load_missed()]))
"""


def load(
    root: pathlib.Path, *more: str, then: dict[str, str] | None = None, library: str = ""
) -> tuple[list[tuple[dict[str, list[str]], list[list[str]]]], list[str]]:
    """Loads the project, and once more after each change. For each load: what was read, by kind,
    and what libraries asked."""
    host = root.parent / "host/host.py"
    host.parent.mkdir(exist_ok=True)
    host.write_text(textwrap.dedent(HOST))
    done = subprocess.run(
        [
            sys.executable,
            str(host),
            library,
            str(root.parent / "scratch"),
            json.dumps(then or {}),
            *more,
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    loads, missed = json.loads(done.stdout)
    installed = {path.stem for path in (root / "site-packages").iterdir()}
    found = []
    for asked, kept in loads:
        kinds: dict[str, list[str]] = {}
        for one in asked:
            ((kind, path),) = one.items()
            # The import of the project and of its libraries looks for these.
            if path.partition(".")[0] not in {"project", "own", *installed}:
                kinds.setdefault(kind, []).append(path)
        found.append((kinds, kept))
    return found, missed


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    made = tmp_path / "project"
    (made / "site-packages").mkdir(parents=True)
    (made / "data.txt").write_text("old")
    return made


@pytest.mark.parametrize(
    ("line", "kinds"),
    [
        ("open('data.txt').read()", {"file": ["data.txt"]}),
        ("os.listdir('sub')", {"dir": ["sub"]}),
        ("os.path.exists('maybe.txt')", {"link": ["maybe.txt"]}),
        ("os.path.getsize('data.txt')", {"file": ["data.txt"]}),
        ("os.stat('data.txt')", {"file": ["data.txt"]}),
        ("os.access('data.txt', os.R_OK)", {"link": ["data.txt"]}),
        ("open('/etc/hostname').read()", {}),
        ("[e.stat() for e in os.scandir('sub')]", {"file": ["sub/one.txt"], "dir": ["sub"]}),
        ("[e.is_file() for e in os.scandir('sub')]", {"dir": ["sub"]}),
        (
            "[e.is_file() for e in os.scandir('links')]",
            {"link": ["links/one", "sub/one.txt"], "dir": ["links"]},
        ),
        (
            "at = os.open('sub', os.O_RDONLY); os.stat('one.txt', dir_fd=at)",
            {"link": ["sub"], "file": ["sub/one.txt"]},
        ),
        ("os.listdir(os.open('sub', os.O_RDONLY))", {"link": ["sub"], "dir": ["sub"]}),
        ("open('/proc/self/cwd/data.txt').read()", {"file": ["data.txt"]}),
        (
            "import sqlite3; sqlite3.connect('data.txt')",
            {"file": ["data.txt", "data.txt-journal", "data.txt-wal"]},
        ),
        ("os.chdir('sub')", {"link": ["sub"]}),
        ("os.statvfs('sub')", {"link": ["sub"]}),
        ("try: os.rmdir('sub')\nexcept OSError: pass", {"dir": ["sub"], "link": ["sub"]}),
    ],
)
def test_what_the_load_read(root: pathlib.Path, line: str, kinds: dict[str, list[str]]) -> None:
    for name in ("sub", "links"):
        (root / name).mkdir()
    (root / "sub/one.txt").write_text("one")
    (root / "links/one").symlink_to("../sub/one.txt")
    (root / "project.py").write_text(f"import os\n{line}\n")
    ((found, _),), _ = load(root)
    assert found == kinds


def test_a_path_from_another_place_that_leads_into_the_root_counts(root: pathlib.Path) -> None:
    (root.parent / "led").symlink_to("project")
    (root / "project.py").write_text("open('../led/data.txt').read()\nopen('../host/host.py')\n")
    ((found, _),), _ = load(root)
    assert found == {"file": ["data.txt"]}


@pytest.mark.parametrize("look", ["exists", "isfile", "islink", "realpath"])
def test_a_look_at_a_path_outside_of_the_root_is_no_look_of_the_project(
    look: str, root: pathlib.Path
) -> None:
    line = f"os.path.{look}('../elsewhere/that/is/no/file')"
    (root / "project.py").write_text(f"import os\n{line}\n")
    ((found, _),), missed = load(root)
    assert (found, [one for one in missed if "C code" not in one]) == ({}, [])


def test_a_root_that_is_a_link_is_the_place_where_it_leads(root: pathlib.Path) -> None:
    (root.parent / "led").symlink_to("project")
    (root / "project.py").write_text("import os\nopen(os.path.realpath('data.txt')).read()\n")
    program = """
        import os, sys, incremental_watch as watch
        sys.path.insert(0, os.getcwd())
        watch.load_begins(os.path.abspath("../led"), until=__file__)
        import project
        watch.load_is_over()
        print({"file": "data.txt"} in watch.questions()[0])
    """
    assert in_a_process(root, program) == "True\n"


def test_a_file_at_whose_end_a_load_only_writes_does_not_count(root: pathlib.Path) -> None:
    """Else what the stages log would load the project again in each run."""
    lines = "import logging\nlogging.FileHandler('run.log').close()\n"
    (root / "project.py").write_text(lines + "open('notes.txt', 'a').write('one')\n")
    ((found, _),), missed = load(root)
    assert (found, [one for one in missed if "C code" not in one]) == (
        {},
        [_hooks.AT_ITS_END.format("notes.txt")],
    )


@pytest.mark.parametrize("words", [["/bin/true"], ["/bin/sh", "-c", "echo $LEVEL"]])
def test_without_the_library_a_program_of_the_load_is_said(
    words: list[str], root: pathlib.Path
) -> None:
    (root / "project.py").write_text(f"import subprocess\nsubprocess.run({words})\n")
    assert load(root)[1] == [
        f"nobody watched what {words[0]} used: there is no library here that could hear it"
    ]


def test_what_an_installed_library_is_made_of_does_not_count(root: pathlib.Path) -> None:
    (root / "site-packages/lib.py").write_text("open(__file__).read()\n")
    (root / "project.py").write_text("import lib\n")
    ((found, _),), _ = load(root)
    assert "file" not in found


def test_what_a_library_asked_is_said_with_its_name_in_each_load(root: pathlib.Path) -> None:
    """Python runs its code once in a process, so one that reads as it is imported asks once."""
    lib = root / "site-packages/lib.py"
    lib.write_text(
        "import os\nTEXT = open('data.txt').read()\ndef there():\n    os.path.exists('x')\n"
    )
    (root / "project.py").write_text("import lib\nlib.there()\nopen('data.txt').read()\n")
    (first, second), _ = load(root, then={"data.txt": "new one"})
    assert first[0] == second[0] == {"file": ["data.txt"], "link": ["x"]}
    assert first[1] == [["file", "data.txt", str(lib)], ["link", "x", str(lib)]]
    assert second[1] == [["link", "x", str(lib)]]


def test_a_module_that_a_library_wants_is_asked_with_its_name(root: pathlib.Path) -> None:
    lib = root / "site-packages/lib.py"
    lib.write_text("try:\n    import extra\nexcept ImportError:\n    pass\n")
    (root / "project.py").write_text("import lib\n")
    ((_, asked),), _ = load(root)
    assert ["link", "extra.py", str(lib)] in asked


def test_what_the_project_reads_is_asked_by_no_library(root: pathlib.Path) -> None:
    (root / "project.py").write_text("import helper\nopen('data.txt').read()\n")
    (root / "helper.py").write_text("open('data.txt').read()\n")
    assert load(root)[0][0][1] == []


@pytest.mark.parametrize("more", [(), ("writes what it compiled",)])
def test_an_import_asks_for_single_names_and_never_for_a_list(
    more: tuple[str, ...], root: pathlib.Path
) -> None:
    """The first stage puts a file into the root, and what Python compiled comes there too."""
    (root / "helper.py").write_text("")
    (root / "part").mkdir()
    (root / "part/__init__.py").write_text("")
    (root / "project.py").write_text("import helper, part, lib\n")
    (root / "site-packages/lib.py").write_text(
        "import importlib.metadata as m\nlist(m.distributions())\n"
    )
    ((found, _),), _ = load(root, *more)
    assert found["file"] == ["helper.py", "part/__init__.py"]
    assert "dir" not in found
    assert {"helper", "helper.py", "part", "part/__init__.py"} <= {*found["link"]}
    assert [path for path in found["link"] if "pycache" in path] == []


def test_without_the_library_the_c_code_of_the_load_is_said(root: pathlib.Path) -> None:
    (root / "project.py").write_text(
        "import ctypes, sys, types\nctypes.CDLL('libc.so.6')\n"
        "part = sys.modules['tables.part'] = types.ModuleType('part')\n"
        "part.__file__ = '/lib/site-packages/tables/part.so'\n"
    )
    (said,) = load(root)[1]
    assert said == (
        "C code that was loaded can have read files, and nobody hears it: libc.so.6, tables"
    )


def test_ctypes_alone_is_no_c_code_of_the_load(root: pathlib.Path) -> None:
    """Its import opens the process itself. Who does that then can call what is there."""
    (root / "project.py").write_text("import ctypes\n")
    assert load(root)[1] == []
    (root / "project.py").write_text("import ctypes\nctypes.CDLL(None)\n")
    assert load(root)[1] == [
        "C code that was loaded can have read files, and nobody hears it: the C library"
    ]


def test_what_only_says_that_it_is_a_module_is_none_in_a_load_too(root: pathlib.Path) -> None:
    (root / "words.txt").write_text("")
    (root / "project.py").write_text("""
import sys, types


class Says:
    __class__ = property(lambda self: types.ModuleType)


sys.modules["made.lib"] = Says()
open("words.txt").close()
""")
    program = """
        import os, sys, incremental_watch as watch
        sys.path.insert(0, os.getcwd())
        watch.load_begins(os.getcwd(), until=__file__)
        import project
        watch.load_is_over()
        watch.load_missed()
        print({"file": "words.txt"} in watch.questions()[0])
    """
    assert in_a_process(root, program) == "True\n"


def test_a_load_without_c_code_says_nothing(root: pathlib.Path) -> None:
    (root / "project.py").write_text("import json, sqlite3\n")
    assert load(root)[1] == []


def test_a_module_that_is_missing_counts_where_python_knows_the_names(root: pathlib.Path) -> None:
    """Python lists a directory once in a process, and this one before the load began."""
    (root / "warm.py").write_text("")
    (root / "project.py").write_text("try:\n    import optional\nexcept ImportError:\n    pass\n")
    program = """
        import os, sys, incremental_watch as watch
        sys.path.insert(0, os.getcwd())
        import warm
        watch.load_begins(os.getcwd(), until=__file__)
        import project
        watch.load_is_over()
        print({"link": "optional.py"} in watch.questions()[0])
    """
    assert in_a_process(root, program) == "True\n"


def test_what_stands_for_a_look_in_the_load_is_said(root: pathlib.Path) -> None:
    (root / "project.py").write_text("import os\nos.stat = lambda path: None\n")
    program = """
        import os, sys, incremental_watch as watch
        sys.path.insert(0, os.getcwd())
        watch.load_begins(os.getcwd(), until=__file__)
        import project
        watch.load_is_over()
        print([said for said in watch.load_missed() if "os.stat" in said] != [])
    """
    assert in_a_process(root, program) == "True\n"


def in_a_process(root: pathlib.Path, program: str) -> str:
    host = root.parent / "small_host.py"
    host.write_text(textwrap.dedent(program))
    done = subprocess.run(
        [sys.executable, str(host)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    return done.stdout


def test_a_look_for_the_installed_packages_is_no_look_for_a_module(root: pathlib.Path) -> None:
    (root / "project.py").write_text("import importlib.metadata as m\nlist(m.distributions())\n")
    ((found, _),), _ = load(root)
    assert [path for path in found.get("link", []) if path.startswith("metadata")] == []


def test_a_place_for_modules_that_is_a_link_into_the_project_counts(root: pathlib.Path) -> None:
    (root / "code").mkdir()
    (root / "code/part.py").write_text(
        "import os\nopen(os.path.dirname(__file__) + '/part.txt').read()\n"
    )
    (root / "code/part.txt").write_text("old")
    os.symlink(root / "code", root.parent / "linked")
    (root / "project.py").write_text("import part\n")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), {str(root.parent / "linked")!r}]
        watch.load_begins(os.getcwd(), until=__file__)
        import project
        watch.load_is_over()
        print([one["file"] for one in watch.questions()[0] if "file" in one])
    """
    assert "'code/part.txt'" in in_a_process(root, program)


@pytest.mark.parametrize("under", ["/", "."])
def test_nobody_finds_out_who_looks_at_what_does_not_count(root: pathlib.Path, under: str) -> None:
    """Notes on a program begin before anybody knows its project, so they are on the whole disk. For
    each import Python looks in many places, and to find out who asks takes longer than that. So the
    host says first what can count."""
    (root / "data").mkdir()
    (root / "data/words.txt").write_text("")
    (root / "mine.py").write_text(
        "import wave, colorsys\nopen('data/words.txt').close()\nopen('mine.py').close()\n"
    )
    program = """
        import os, sys, incremental_watch as watch
        from incremental_watch import _load
        sys.path.insert(0, os.getcwd())
        under = os.path.abspath(UNDER)
        traced, real = [], _load._Load._asked_by
        _load._Load._asked_by = lambda self: traced.append(1) or real(self)
        below = os.getcwd()[1:] + "/" if under == "/" else ""
        own = os.getcwd() + "/data/"
        for counts in (lambda kind, path: (path + "/").startswith(own), None):
            traced.clear(), sys.modules.pop("mine", None)
            watch.load_begins(under, until=__file__, counts=counts)
            import mine
            os.listdir("data")
            watch.load_is_over()
            found = [(kind, path) for one in watch.questions()[0] for kind, path in one.items()]
            print(len(traced) > 5, [one for one in found if one[1] == below + "mine.py"])
            print([path[len(below):] for _, path in found if path.startswith(below + "data/")])
    """
    lines = in_a_process(root, program.replace("UNDER", repr(under))).splitlines()
    assert lines[0] == "False []"
    assert lines[1] == lines[3] == "['data/words.txt']"
    assert lines[2].startswith("True [('file', ")


def test_what_no_stage_makes_is_no_question_but_it_is_said_which_library_asked(
    root: pathlib.Path,
) -> None:
    (root / "data/made").mkdir(parents=True)
    for name in ("data/words.txt", "settings.json", "own.txt"):
        (root / name).write_text("")
    (root / "site-packages/lib.py").write_text("def of(path): return open(path).read()\n")
    (root / "mine.py").write_text(
        "import lib\nlib.of('settings.json'), lib.of('data/words.txt'), lib.of('../project/own.txt')\n"
        "open('own.txt').close()\n"
        "for name in ('data.made.none', 'none'):\n"
        "    try:\n        __import__(name)\n    except ImportError:\n        pass\n"
    )
    program = """
        import json, os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.path.abspath("site-packages")]
        for makes in (lambda kind, path: (path + "/").startswith(os.getcwd() + "/data/"), None):
            for name in ("mine", "lib", "data", "data.made"):
                sys.modules.pop(name, None)
            watch.load_begins(os.getcwd(), until=__file__, makes=makes)
            import mine
            watch.load_is_over()
            asked = sorted({path for one in watch.questions()[0] for path in one.values()})
            by_library = [(kind, path) for kind, path, _ in watch.asked_by_libraries()]
            print(json.dumps([asked, [path for kind, path in by_library if kind == "file"]]))
    """
    said = in_a_process(root, program).splitlines()
    (made, by_library), (asked, by_library_then) = map(json.loads, said)
    assert "data/words.txt" in made and any(path.startswith("data/made/none") for path in made)
    assert all((path + "/").startswith("data/") for path in made)
    assert {"settings.json", "own.txt", "none.py"} <= {*asked}
    assert {*made} == {path for path in asked if (path + "/").startswith("data/")}
    assert by_library == by_library_then == ["data/words.txt", "own.txt", "settings.json"]


def test_what_the_host_asks_for_itself_in_a_load_is_not_told(root: pathlib.Path) -> None:
    """Nor what a library asks that the host calls. What the host reads for the project's own code
    counts, and what a library asks that the project calls."""
    host = root.parent / "host/more.py"
    host.parent.mkdir()
    host.write_text(
        "import os, subprocess, lib\n"
        "def own():\n    os.listdir('.'), os.path.exists('own.txt'), lib.ask('of-host')\n"
        "    open('log.txt', 'a').close(), subprocess.run(['true'])\n"
        "    try:\n        import only_the_host_wants_it\n    except ImportError:\n        pass\n"
        "    lib.wants()\n"
        "def read(path):\n    lib.ask('by-host')\n    return open(path).read()\n"
    )
    lib = root / "site-packages/lib.py"
    lib.write_text(
        "import os\ndef ask(path): os.path.exists(path)\n"
        "def wants():\n    try:\n        import only_the_host_wants_this\n    except ImportError:\n        pass\n"
    )
    (root / "data.txt").write_text("")
    (root / "project.py").write_text("import more, lib\nmore.read('data.txt')\nlib.ask('x')\n")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/site-packages", {str(host.parent)!r}]
        import more
        watch.load_begins(os.getcwd(), until=__file__, own=[{str(host.parent)!r}])
        more.own()
        import project
        more.own()
        watch.load_is_over()
        of_imports = ("project", "lib", "only", "more")
        for one in watch.questions()[0]:
            (path,) = one.values()
            if not path.startswith(of_imports):
                print(*one.items())
        print([one for one in watch.questions()[0] if "only_the_host" in str(one)])
        print(watch.load_missed(), [one[:2] for one in watch.asked_by_libraries() if one[1] == "x"])
        print([one for one in watch.asked_by_libraries() if "host" in one[1]])
    """
    assert in_a_process(root, program).splitlines() == [
        "('file', 'data.txt')",
        "('link', 'by-host')",
        "('link', 'x')",
        "[]",
        "[] [('link', 'x')]",
        "[]",
    ]


def test_what_the_host_does_in_quiet_is_not_told(root: pathlib.Path) -> None:
    """Also where the project's own code has called it, whose looks through the host count else."""
    host = root.parent / "host/more.py"
    host.parent.mkdir()
    host.write_text(
        "import os, incremental_watch as watch\n"
        "def judge():\n    with watch.quiet():\n        os.listdir('.'), os.path.exists('own.txt')\n"
        "    os.path.exists('after.txt')\n"
    )
    (root / "project.py").write_text("import more\nmore.judge()\n")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), {str(host.parent)!r}]
        import more
        watch.load_begins(os.getcwd(), until=__file__, own=[{str(host.parent)!r}])
        import project
        watch.load_is_over()
        print([one for one in watch.questions()[0] if "after" in str(one) or "own" in str(one)])
        print([one for one in watch.questions()[0] if one.get("dir") in ("", ".")])
    """
    assert in_a_process(root, program) == "[{'link': 'after.txt'}]\n[]\n"


def test_a_look_above_the_project_takes_no_more_looks(root: pathlib.Path) -> None:
    """A host that resolves each input of a project asks about each directory above it, each time.
    A link from outside that leads into the project is heard."""
    elsewhere = root.parent / "elsewhere"
    elsewhere.symlink_to(root)
    (root / "words.txt").write_text("")
    (root / "project.py").write_text(
        "import os\nabove = os.getcwd()\n"
        "while above != '/':\n    above = os.path.dirname(above)\n    os.stat(above)\n"
        f"print(resolved)\nos.path.exists({str(elsewhere / 'words.txt')!r})\nprint(len(resolved))\n"
    )
    program = """
        import builtins, os, posixpath, sys, incremental_watch as watch
        sys.path.insert(0, os.getcwd())
        builtins.resolved, real = [], posixpath.realpath
        watch.load_begins(os.getcwd(), until=__file__)
        posixpath.realpath = lambda path, **named: resolved.append(path) or real(path, **named)
        import project
        watch.load_is_over()
        print([one for one in watch.questions()[0] if "words" in str(one)])
    """
    assert in_a_process(root, program) == "[]\n1\n[{'link': 'words.txt'}]\n"


@pytest.mark.parametrize("asks", ["the project", "the host"])
def test_an_archive_counts_where_the_project_imports_from_it(root: pathlib.Path, asks: str) -> None:
    """What its code reads counts in any case."""
    (root / "words.txt").write_text("")
    (root / "pipeline.py").write_text("import packed\n")
    with zipfile.ZipFile(root / "project.zip", "w") as archive:
        archive.writestr("packed.py", "open('words.txt').close()\n")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/project.zip"]
        watch.load_begins(os.getcwd(), until=__file__)
        import {"pipeline" if asks == "the project" else "packed"}
        watch.load_is_over()
        print([one["file"] for one in watch.questions()[0] if "file" in one])
    """
    found = ["project.zip", "words.txt"] if asks == "the project" else ["words.txt"]
    assert in_a_process(root, program) == f"{found}\n"


def test_nothing_of_a_load_is_held_after_it(root: pathlib.Path) -> None:
    program = """
        import os, weakref, incremental_watch as watch

        def load():
            held = {1, 2}
            watch.load_begins(os.getcwd(), until=__file__, own=[os.path.dirname(__file__)])
            watch.load_is_over()
            return weakref.ref(held)

        print(load()())
    """
    assert in_a_process(root, program) == "None\n"


def test_what_a_library_asks_that_the_host_imports_counts(root: pathlib.Path) -> None:
    """A pipeline can lie in an installed package, with no code of the project on the way."""
    (root / "site-packages/pipeline_of_all.py").write_text("open('words.txt').close()\n")
    (root / "words.txt").write_text("")
    program = """
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd() + "/site-packages"]
        watch.load_begins(os.getcwd(), until=__file__, own=["/host/"])
        import pipeline_of_all
        watch.load_is_over()
        print({"file": "words.txt"} in watch.questions()[0], watch.load_was_relative())
        print([os.path.basename(by) for _, path, by in watch.asked_by_libraries() if path[0] == "w"])
    """
    assert in_a_process(root, program) == "True True\n['pipeline_of_all.py']\n"


RUNS_EACH_MODULE = """
import importlib, importlib.machinery, sys


class Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)


class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = Loader(spec.loader.name, spec.loader.path)
        return spec


def load(name):
    sys.meta_path.insert(0, Finder)
    return importlib.import_module(name)
"""


LOADS_THE_PROJECT = """
import runs, sys, incremental_watch as watch


def load(root, how, name):
    watch.load_begins(root, until=__file__, own=[sys.path[-1]])
    sys.meta_path.insert(0, runs.Finder)
    how(name)
    watch.load_is_over()


def imports(name):
    runs.importlib.import_module(name)


def executes(name):
    path = runs.importlib.machinery.PathFinder.find_spec(name).origin
    exec(compile(open(path).read(), path, "exec"), {"__name__": name})


def calls(what):
    what()
"""


@pytest.mark.parametrize("how", ["imports", "executes"])
@pytest.mark.parametrize(
    ("place", "text"),
    [
        ("", "import keeper"),
        ("site-packages/", "import keeper"),
        ("", "import keeps, loads; loads.calls(lambda: keeps.now('kept.txt'))"),
        ("site-packages/", "import keeps, loads; loads.calls(lambda: keeps.now('kept.txt'))"),
    ],
)
def test_what_a_library_keeps_is_the_library_s_however_the_host_runs_the_project(
    place: str, text: str, how: str, root: pathlib.Path
) -> None:
    host = root.parent / "host"
    host.mkdir()
    (host / "runs.py").write_text(RUNS_EACH_MODULE)
    (host / "loads.py").write_text(LOADS_THE_PROJECT)
    (root / "kept.txt").write_text("")
    (root / "site-packages/keeps.py").write_text("def now(path): open(path).close()\n")
    (root / "site-packages/keeper.py").write_text("HELD = open('kept.txt').read()\n")
    (root / f"{place}pipeline.py").write_text(text + "\n")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/site-packages"]
        sys.path.append({str(host)!r})
        import loads
        loads.load(os.getcwd(), loads.{how}, "pipeline")
        print({{"file": "kept.txt"}} in watch.questions()[0])
        by = [os.path.basename(by) for _, path, by in watch.asked_by_libraries() if path == "kept.txt"]
        print("keeper.py" in by or "keeps.py" in by)
    """
    assert in_a_process(root, program) == "True\nTrue\n"


def test_a_library_that_finds_a_module_for_the_host_s_import_asks_for_the_project(
    root: pathlib.Path,
) -> None:
    """As an editable install does, whose finder the host's own one asks."""
    host = root.parent / "host"
    host.mkdir()
    (host / "loads.py").write_text(
        "import finds, sys, incremental_watch as watch\n"
        "class Finder:\n"
        "    @staticmethod\n"
        "    def find_spec(name, path=None, target=None): return finds.find(name)\n"
        "def load(root):\n"
        "    watch.load_begins(root, until=__file__, own=[])\n"
        "    sys.meta_path.insert(0, Finder)\n"
        "    import pipeline\n"
        "    watch.load_is_over()\n"
    )
    (root / "site-packages/finds.py").write_text(
        "import os\ndef find(name): os.path.exists('places/' + name)\n"
    )
    (root / "pipeline.py").write_text("")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/site-packages", {str(host)!r}]
        import loads
        loads.load(os.getcwd())
        print({{"link": "places/pipeline"}} in watch.questions()[0])
    """
    assert in_a_process(root, program) == "True\n"


def test_a_library_that_python_asks_for_the_host_s_import_is_named(root: pathlib.Path) -> None:
    host = root.parent / "host"
    host.mkdir()
    (host / "loads.py").write_text(
        "import finds, importlib, os, sys, incremental_watch as watch\n"
        "def imports(name): importlib.import_module(name)\n"
        "def load(root):\n"
        "    watch.load_begins(root, until=__file__, own=[os.path.dirname(__file__)])\n"
        "    sys.meta_path.insert(0, finds.Finder)\n"
        "    imports('pipeline')\n"
        "    watch.load_is_over()\n"
    )
    (root / "site-packages/finds.py").write_text(
        "import os\n"
        "class Finder:\n"
        "    @staticmethod\n"
        "    def find_spec(name, path=None, target=None): os.path.exists('places/' + name)\n"
    )
    (root / "pipeline.py").write_text("")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/site-packages", {str(host)!r}]
        import loads
        loads.load(os.getcwd())
        print([os.path.basename(by) for *_, path, by in watch.asked_by_libraries() if "places" in path])
    """
    assert in_a_process(root, program) == "['finds.py']\n"


@pytest.mark.parametrize("until", ["runs.py", "small.py"])
@pytest.mark.parametrize("name", ["pipeline", "pipeline_of_all"])
def test_a_host_that_runs_each_module_itself_asks_for_none_of_them(
    name: str, until: str, root: pathlib.Path
) -> None:
    """Its loader stands between a library and who imported it, as Python's own does elsewhere."""
    host = root.parent / "host"
    host.mkdir()
    (host / "runs.py").write_text(RUNS_EACH_MODULE)
    (host / "small.py").write_text("import runs\ndef load(name): return runs.load(name)\n")
    (root / "kept.txt").write_text("")
    (root / "site-packages/keeper.py").write_text("HELD = open('kept.txt').read()\n")
    (root / "site-packages/pipeline_of_all.py").write_text("import keeper\n")
    (root / "pipeline.py").write_text("import keeper\n")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/site-packages", {str(host)!r}]
        import small
        watch.load_begins(os.getcwd(), until={str(host / until)!r}, own=[{str(host)!r}])
        small.load({name!r})
        watch.load_is_over()
        print({{"file": "kept.txt"}} in watch.questions()[0])
        print(*[os.path.basename(by) for _, path, by in watch.asked_by_libraries() if path == "kept.txt"])
    """
    said, by = in_a_process(root, program).splitlines()
    assert (said, "keeper.py" in by.split()) == ("True", True)


def test_what_the_project_asks_through_the_file_that_loads_it_counts(root: pathlib.Path) -> None:
    """The host's file has more than the loader in it, and a script can have started the host."""
    (root / "words.txt").write_text("")
    (root / "project.py").write_text("import __main__\n__main__.read('words.txt')\n")
    (root / "starts.py").write_text("""
import os, runpy, sys
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
""")
    program = """
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd()]
        def read(path):
            open(path).close()
        def begins():
            watch.load_begins(os.getcwd(), until=__file__)
        def load():
            begins()
            read("only-the-host.txt")
            import project
            read("only-the-host.txt")
            watch.load_is_over()
        open("only-the-host.txt", "w").close()
        load()
        print([one["file"] for one in watch.questions()[0] if one.get("file", "")[-4:] == ".txt"])
    """
    assert in_a_process(root, program) == "['words.txt']\n"
    host, script = root.parent / "small_host.py", str(root / "starts.py")
    done = subprocess.run(
        [sys.executable, script, str(host)],
        cwd=root,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert done.stdout == "['words.txt']\n", done.stderr


def test_what_another_thread_of_the_load_asks_counts(root: pathlib.Path) -> None:
    """Nothing on its stack says who started it."""
    (root / "words.txt").write_text("")
    (root / "project.py").write_text("""
import concurrent.futures, os
with concurrent.futures.ThreadPoolExecutor(1) as pool:
    pool.submit(os.path.getsize, "words.txt").result()
""")
    program = """
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd()]
        watch.load_begins(os.getcwd(), until=__file__)
        import project
        watch.load_is_over()
        print([one["file"] for one in watch.questions()[0] if one.get("file", "")[-4:] == ".txt"])
    """
    assert in_a_process(root, program) == "['words.txt']\n"


@pytest.mark.parametrize("begins", ["import host", "import host; host.begins()"])
def test_a_program_that_begins_the_load_asks_for_the_project(
    begins: str, root: pathlib.Path
) -> None:
    """It is on the stack as the load begins, and is no code of the host for that."""
    (root / "words.txt").write_text("")
    host = root.parent / "installed/host"
    host.mkdir(parents=True)
    (host / "__init__.py").write_text("""
import os, incremental_watch as watch
own = os.path.dirname(__file__)
def begins():
    watch.load_begins(os.getcwd(), until=__file__, own=(own,))
begins()
""")
    (root / "program.py").write_text(f"""
import sys
sys.path.append({str(host.parent)!r})
{begins}
open("words.txt").close()
import incremental_watch as watch
watch.load_is_over()
print([one["file"] for one in watch.questions()[0] if one.get("file", "")[-4:] == ".txt"])
""")
    starts = "import os, sys; sys.path[:0] = [os.getcwd()]; import program"
    assert in_a_process(root, starts) == "['words.txt']\n"


def test_a_project_that_is_named_by_a_link_asks_for_itself(root: pathlib.Path) -> None:
    (root / "words.txt").write_text("")
    (root / "project.py").write_text("open('words.txt').close()\n")
    os.symlink(root, root.parent / "linked")
    program = f"""
        import os, sys, incremental_watch as watch
        sys.path[:0] = [{str(root)!r}]
        watch.load_begins({str(root.parent / "linked")!r}, until=__file__)
        import project
        watch.load_is_over()
        print({{"file": "words.txt"}} in watch.questions()[0], watch.asked_by_libraries())
    """
    assert in_a_process(root, program) == "True []\n"


@pytest.mark.parametrize(
    ("line", "was_relative"),
    [
        ("open('data.txt')", True),
        ("open(HERE + '/data.txt')", False),
        ("os.path.exists('data.txt')", True),
        ("os.path.exists(HERE + '/data.txt')", False),
        ("os.listdir()", True),
        ("os.listdir('.')", True),
        ("os.listdir(HERE)", False),
        ("[entry.is_dir() for entry in os.scandir(HERE)]", False),
        ("os.open('data.txt', os.O_RDONLY, dir_fd=os.open(HERE, os.O_RDONLY))", False),
        ("os.chdir('part'); open('../data.txt')", True),
        ("import lib", True),
        ("import helper", False),
    ],
)
def test_whether_a_path_of_the_load_was_given_from_the_working_directory(
    line: str, was_relative: bool, root: pathlib.Path
) -> None:
    (root / "part").mkdir()
    (root / "data.txt").write_text("")
    (root / "helper.py").write_text("")
    (root / "site-packages/lib.py").write_text("open('data.txt')\n")
    here = "import os\nHERE = os.path.dirname(__file__)\n"
    (root / "project.py").write_text(here + line + "\n")
    program = """
        import os, sys, incremental_watch as watch
        sys.path[:0] = [os.getcwd(), os.getcwd() + "/site-packages"]
        watch.load_begins(os.getcwd(), until=__file__)
        os.path.exists("the host asks for this")
        import project
        os.path.exists("the host asks for this too")
        watch.load_is_over()
        print(watch.load_was_relative())
    """
    assert in_a_process(root, program) == f"{was_relative}\n"
