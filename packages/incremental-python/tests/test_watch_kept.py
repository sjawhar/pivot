"""What a stage looked at counts for the later ones of its process where it left something there."""

from __future__ import annotations

import builtins
import concurrent.futures
import xml.etree.ElementTree
import io
import functools
import gc
import importlib
import importlib.machinery
import inspect
import logging
import logging.config
import os
import pathlib
import posix
import random
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
import types
import typing
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pytest

import incremental_watch as watch
from incremental_watch import (
    _c_code,
    _heard,
    _hooks,
    _kept,
    _library,
    _places,
    _reach,
    _stage,
    _things,
)

type Work = Callable[[], object]
type Finish = Callable[[Work], watch.Record]

# Each keeps the text of a file in another way. `use` gives it, and reads it once at most.
WAYS = {
    "a name of the module": """
        text = None
        def use():
            global text
            if text is None:
                text = open("table.txt").read()
            return text
        """,
    "a dictionary": """
        texts = {}
        def use():
            if "table" not in texts:
                texts["table"] = open("table.txt").read()
            return texts["table"]
        """,
    "a set in a dictionary in a list": """
        texts = [{"all": set()}]
        def use():
            if not texts[0]["all"]:
                texts[0]["all"].add(open("table.txt").read())
            return min(texts[0]["all"])
        """,
    "another value for the same key": """
        texts = {"table": None}
        def use():
            texts["table"] = texts["table"] or open("table.txt").read()
            return texts["table"]
        """,
    "a cached function": """
        import functools
        @functools.cache
        def use():
            return open("table.txt").read()
        """,
    "a cached method": """
        import functools
        class Table:
            @staticmethod
            @functools.lru_cache
            def text():
                return open("table.txt").read()
        use = Table.text
        del Table.text
        """,
    "a class": """
        class Table:
            text = None
        def use():
            if Table.text is None:
                Table.text = open("table.txt").read()
            return Table.text
        """,
    "an object": """
        class Table:
            def __init__(self):
                self.text = None
        table = Table()
        def use():
            if table.text is None:
                table.text = open("table.txt").read()
            return table.text
        """,
    "an object with slots": """
        class Table:
            __slots__ = ("text",)
        table = Table()
        table.text = None
        def use():
            if table.text is None:
                table.text = open("table.txt").read()
            return table.text
        """,
    "a closure": """
        def once():
            text = None
            def use():
                nonlocal text
                if text is None:
                    text = open("table.txt").read()
                return text
            return use
        use = once()
        """,
    "a default argument": """
        def use(texts=[]):
            if not texts:
                texts.append(open("table.txt").read())
            return texts[0]
        """,
    "a default argument of a function by another name": """
        def made(texts=[]):
            if not texts:
                texts.append(open("table.txt").read())
            return texts[0]
        use = made
        del made
        """,
    "a named default argument": """
        def use(*, texts=[]):
            if not texts:
                texts.append(open("table.txt").read())
            return texts[0]
        """,
    "an attribute of a cached function": """
        import functools
        @functools.cache
        def table(): return []
        table.texts = []
        def use():
            if not table.texts:
                table.texts.append(open("table.txt").read())
            return table.texts[0]
        """,
    "a new name": """
        def use():
            if "text" not in globals():
                globals().setdefault("text", open("table.txt").read())
            return globals()["text"]
        """,
    "a list that is an attribute of a function": """
        def use():
            if not use.texts:
                use.texts.append(open("table.txt").read())
            return use.texts[0]
        use.texts = []
        """,
    "an attribute of a function": """
        def use():
            if not hasattr(use, "text"):
                use.text = open("table.txt").read()
            return use.text
        """,
    "an array of the same size": """
        text = bytearray(3)
        def use():
            if text == bytes(3):
                text[:] = open("table.txt", "rb").read()
            return text.decode()
        """,
    "a context variable": """
        import contextvars
        text = contextvars.ContextVar("text", default=None)
        def use():
            if text.get() is None:
                text.set(open("table.txt").read())
            return text.get()
        """,
    "a variable": """
        import os
        def use():
            if "TABLE" not in os.environ:
                os.environ["TABLE"] = open("table.txt").read()
            return os.environ["TABLE"]
        """,
}


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    made = tmp_path / "project"
    made.mkdir()
    (made / "table.txt").write_text("old")
    (made / "own.txt").write_text("own")
    time.sleep(0.03)  # so that both are older than the stage
    monkeypatch.chdir(made)
    monkeypatch.syspath_prepend(made)
    monkeypatch.delenv("TABLE", raising=False)
    return made


@pytest.fixture
def stage(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Finish]:
    monkeypatch.setattr(_c_code, "_looked_at", {*sys.modules})
    monkeypatch.setattr(_c_code, "_owners", {})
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


def read_own() -> str:
    return open("own.txt").read()


def ask_for_all() -> object:
    """With these it can get at all that each module has."""
    return sys.modules, vars


@pytest.fixture
def load(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., types.ModuleType]:
    def load(source: str, name: str = "tables", file: str | None = None) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__file__ = file or str(root / f"{name}.py")
        monkeypatch.setitem(sys.modules, name, module)
        exec(compile(textwrap.dedent(source), module.__file__, "exec"), vars(module))
        return module

    return load


@pytest.mark.parametrize("way", WAYS)
def test_what_a_module_keeps_counts_for_a_later_stage(
    way: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(WAYS[way])
    records = [stage(tables.use) for _ in range(2)]  # and nothing of this test has the text
    assert tables.use() == "old"
    assert [record["files"] for record in records] == [["table.txt"], ["table.txt"]]
    assert [record["earlier"] for record in records] == [[], ["table.txt"]]
    assert [record["as_of"] for record in records] == [{}, {"table.txt": records[0]["began"]}]


TAKES_A_TOOL = """
    import os, sys
    heard = []
    def takes(tool, then):
        sys.monitoring.use_tool_id(tool, "of the stage")
        sys.monitoring.register_callback(
            tool, sys.monitoring.events.PY_START, lambda code, _: heard.append(code.co_name)
        )
        sys.monitoring.set_events(tool, sys.monitoring.events.PY_START)
        then()
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, None)
        sys.monitoring.free_tool_id(tool)
    def reads_and_takes(tool, then):
        import part_before
        found = open("before.txt").read(), os.environ.get("BEFORE"), part_before.LEVEL
        takes(tool, then)
    """


@pytest.fixture(params=["free", "_new", "_known"])
def tool(request: pytest.FixtureRequest, stage: Finish) -> int:
    """A number that is free, and the two that the watch holds."""
    stage(lambda: None)
    if request.param != "free":
        return getattr(_heard.heard, request.param)
    return next(tool for tool in range(6) if sys.monitoring.get_tool(tool) is None)


def test_a_stage_that_takes_a_tool_of_the_watch_loses_nothing(
    tool: int,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before it and after it. From then on nobody knows which code runs, so what an earlier stage
    left counts too, whether the code that runs then has a name for it or not."""
    for name in ("before.txt", "after.txt"):
        (root / name).write_text(name)
    for name in ("part_before", "part_after"):
        (root / f"{name}.py").write_text("LEVEL = 1")
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.delitem(sys.modules, name)
    tables, work = load(WAYS["a name of the module"]), load(TAKES_A_TOOL, "work")
    other = load(
        """
        import os, tables
        def then():
            import part_after
            return open("after.txt").read(), os.environ.get("AFTER"), part_after.LEVEL, tables.use()
        """,
        "other",
    )
    assert stage(tables.use)["files"] == ["table.txt"]
    record = stage(lambda: work.reads_and_takes(tool, other.then))
    assert record["files"] == ["after.txt", "before.txt", "table.txt"]
    assert record["earlier"] == ["table.txt"]
    assert {"BEFORE", "AFTER"} <= {*record["variables"]}
    assert {"part_before", "part_after"} <= {*record["links"]}
    assert {"then", "use"} <= {*work.heard} and sys.monitoring.get_tool(tool) is None


def test_what_a_stage_leaves_after_it_took_a_tool_of_the_watch_counts_for_the_next_one(
    tool: int, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables, work = load(WAYS["a name of the module"]), load(TAKES_A_TOOL, "work")
    assert stage(lambda: work.takes(tool, tables.use))["files"] == ["table.txt"]
    later = stage(tables.use)
    assert later["files"] == later["earlier"] == ["table.txt"]
    assert "own.txt" in stage(read_own)["files"]


@pytest.mark.parametrize("which", ["_new", "_known"])
def test_what_is_used_between_two_stages_after_a_tool_was_taken_counts_for_each_later_one(
    which: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """And so does what an earlier one left, since nobody heard which code ran."""
    tables, work = load(WAYS["a name of the module"]), load(TAKES_A_TOOL, "work")
    other = load("def use():\n    global text\n    text = open('own.txt').read()\n", "other")
    assert stage(tables.use)["files"] == ["table.txt"]
    watch.before_stages(str(root), str(root / ".scratch"))
    work.takes(getattr(_heard.heard, which), other.use)
    watch.pause()
    for _ in range(2):
        assert stage(lambda: 1)["files"] == ["own.txt", "table.txt"]


def test_the_same_answer_of_a_function_from_another_file_is_left_too(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """The function keeps what it kept before, but a later stage has it from the second file now."""
    (root / "own.txt").write_text("old")
    tables = load("""
        import functools, os
        @functools.cache
        def use():
            return len(open("own.txt" if os.path.exists("flag") else "table.txt").read())
        def again():
            open("flag", "w").close()
            use.cache_clear()
            use()
        """)
    assert stage(tables.use)["files"] == ["table.txt"]
    stage(tables.again)
    assert "own.txt" in stage(tables.use)["files"]


@pytest.mark.parametrize("way", WAYS)
def test_what_no_module_keeps_does_not(
    way: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    load(WAYS[way])
    assert stage(read_own)["files"] == ["own.txt"]
    assert stage(ask_for_all)["files"] == []


def test_a_class_keeps_it_for_whoever_imports_the_class(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    before = load("Table = None", "before_tables")
    tables = load(WAYS["a class"])
    before.Table = tables.Table
    stage(tables.use)
    assert stage(tables.use)["files"] == ["table.txt"]


def test_what_no_module_shows_is_said_for_a_later_stage(root: pathlib.Path, stage: Finish) -> None:
    """C code can have kept it, or a library that got it after it was read."""
    stage(lambda: random.seed(int(open("table.txt").read() == "old")))
    record = stage(random.random)
    assert record["files"] == []
    assert record["missed"] == record["earlier_missed"] == [_stage._LEFT_UNSEEN.format("table.txt")]
    assert record["earlier_unseen"] == record["missed"]
    assert record["missed"][0] in watch.explain(record)
    assert stage(lambda: open("table.txt").read())["missed"] == []
    for number in range(9):
        (root / f"many-{number}.txt").write_text("x")
    stage(lambda: [open(f"many-{number}.txt").read() for number in range(9)])
    names = "table.txt, many-0.txt, many-1.txt, many-2.txt, many-3.txt and others"
    assert stage(random.random)["missed"] == [_stage._LEFT_UNSEEN.format(names)]


def test_what_a_stage_asked_for_counts_for_a_later_one_as_its_files_do(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEVEL", "1")
    monkeypatch.setenv("NAMED", "1")
    settings = load("level = None", "settings")

    def asks() -> str:
        shutil.which("greet")
        subprocess.run(["sh", "-c", "echo $NAMED"], check=True)
        return os.environ["LEVEL"]

    stage(asks)
    record = stage(ask_for_all)
    assert (record["variables"], record["searched"], record["of_project"]) == (["TZ"], [], [])
    assert record["named"] == record["earlier_variables"] == record["earlier_searched"] == []
    assert record["missed"] == [_stage._LEFT_UNSEEN.format("NAMED, LEVEL")]

    stage(lambda: setattr(settings, "level", asks()))
    record = stage(ask_for_all)
    assert record["earlier_variables"] == ["LEVEL", "NAMED"]
    assert (record["of_project"], record["named"]) == (["LEVEL"], ["NAMED"])
    assert set(record["earlier_searched"]) == {"greet", "sh"}
    how = "a stage before it in the same process used this, and a module can have kept it"
    said = watch.explain(record)
    assert f"the variable LEVEL: {how}; make it a parameter" in said
    assert f"where the program greet is: {how}" in said


def test_a_variable_that_a_library_asked_for_counts_for_each_later_stage(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody knows whether the library keeps it."""
    monkeypatch.setenv("BACKEND", "1")
    source = "import os\ndef use():\n    return os.environ['BACKEND']\n"
    library = load(source, "asker", f"{sys.prefix}/lib/asker.py")
    stage(library.use)
    assert stage(ask_for_all)["earlier_variables"] == ["BACKEND"]


def test_what_is_read_between_two_stages_counts_for_each_later_one(
    root: pathlib.Path, stage: Finish
) -> None:
    """It was imported or taken out of a pickle there, and is kept. What the host does for itself
    after it has said so is not."""
    stage(ask_for_all)
    watch.before_stages(str(root), str(root / ".scratch"))
    read_own()
    watch.pause()
    open("table.txt").read()
    for _ in range(2):
        record = stage(ask_for_all)
        assert (record["files"], record["earlier"]) == (["own.txt"], ["own.txt"])


def test_a_directory_that_an_earlier_stage_changed_itself_is_as_that_one_left_it(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    names = load("found = []", "names")
    (root / "puts").mkdir()
    (root / "puts/a").write_text("")
    os.utime(root / "puts", (1, 1))

    def work() -> None:
        names.found += os.listdir("puts")
        (root / "puts/own").write_text("")

    first = stage(work)
    second = stage(ask_for_all)
    assert first["found_in"] == {"puts": _places.answer_of_names({"a": "file"})}
    assert second["found_in"] == {"puts": _places.answer_of_names({"a": "file", "own": "file"})}


def test_the_variables_of_the_host_or_a_library_are_not_left_by_the_stage(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = load(
        "import os\nos.environ['OF_A_LIBRARY'] = '1'", "setter", f"{sys.prefix}/setter.py"
    )
    value = os.environ.pop("OF_A_LIBRARY")
    assert value == "1"
    monkeypatch.setenv("OF_THE_HOST", "1")
    watch.begin(str(root), str(root / ".scratch"))
    read_own()
    exec(compile("os.environ['OF_A_LIBRARY'] = '1'", library.__file__, "exec"), vars(library))
    watch.pause()
    monkeypatch.delenv("OF_THE_HOST")
    watch.finish_stage()
    assert stage(ask_for_all)["files"] == []
    monkeypatch.delenv("OF_A_LIBRARY")


def test_a_variable_that_the_stage_set_and_took_away_is_not_left(stage: Finish) -> None:
    def work() -> None:
        os.environ["TABLE"] = read_own()
        del os.environ["TABLE"]

    stage(work)
    assert stage(ask_for_all)["files"] == []


def test_a_line_that_python_keeps_of_a_file_is_not_left(root: pathlib.Path, stage: Finish) -> None:
    """It looks at the file again before it gives one."""
    (root / "helpers.py").write_text("def helps():\n    return 1\n")
    helpers = importlib.import_module("helpers")
    assert stage(lambda: inspect.getsource(helpers.helps))["files"] == ["helpers.py"]
    assert stage(ask_for_all)["files"] == []
    assert stage(lambda: inspect.getsource(helpers.helps))["files"] == ["helpers.py"]
    del sys.modules["helpers"]


def test_a_module_of_a_package_that_is_imported_between_is_not_left(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    package = load("", "package")
    stage(read_own)
    package.late = load("", "package.late")
    stage(read_own)
    assert stage(ask_for_all)["files"] == []


def test_a_module_that_a_stage_imports_into_a_package_is_not_left(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Whoever needs it imports it."""
    (root / "own_package").mkdir()
    (root / "own_package/__init__.py").write_text("")
    (root / "own_package/late.py").write_text("ONE = 1")
    tables = load("""
        import own_package
        def brings():
            open("own.txt").read()
            __import__("own_package.late")
            return own_package.late.ONE
        def asks(): return own_package.late.ONE
        """)
    stage(tables.brings)
    assert stage(tables.asks)["files"] == ["own_package/late.py"]
    for name in ("own_package", "own_package.late"):
        del sys.modules[name]


def test_no_code_of_a_class_runs_for_the_look(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = """
        class Odd(type):
            @property
            def __module__(cls):
                raise LookupError("no name")
            @property
            def __dict__(cls):
                raise LookupError("no names")
        class Table(metaclass=Odd):
            text = None
        kept = []
        def keeps(): kept.append(open("table.txt").read())
        def asks(): return Table
        """
    tables = load(source)
    stage(tables.keeps)
    assert stage(tables.asks)["files"] == [], "and the look at it did not fail"
    _stage._kept.left.clear()
    stage(read_own)
    assert stage(ask_for_all)["earlier"] == []
    stage(lambda: setattr(tables.Table, "text", read_own()))
    assert stage(ask_for_all)["earlier"] == ["own.txt"]


def test_an_array_that_lies_in_pieces_is_compared_too(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    numpy = pytest.importorskip("numpy")
    tables = load("""
        table = None
        def reads(): return open("table.txt").read(), table
        def asks(): return table
        """)
    tables.table = numpy.zeros((3, 4))[:, ::2]
    stage(tables.reads)
    assert stage(tables.asks)["files"] == []
    stage(read_own)
    assert stage(ask_for_all)["earlier"] == []
    stage(lambda: tables.table.fill(len(read_own())))
    assert stage(ask_for_all)["earlier"] == ["own.txt"]


def test_a_class_that_is_gone_left_nothing(stage: Finish, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = weakref.WeakValueDictionary[int, type]()
    pickles = types.SimpleNamespace(_DYNAMIC_CLASS_TRACKER_BY_ID=sent)
    monkeypatch.setitem(sys.modules, "cloudpickle.cloudpickle", pickles)
    sent[1] = no_class = typing.TypeVar("no_class")
    assert sent[1] is no_class
    sent[2] = kept = type("Kept", (), {"text": None})
    gone = [type("Gone", (), {})]
    sent[3] = gone[0]
    stage(read_own)

    def work() -> None:
        read_own()
        gone.clear()
        gc.collect()

    stage(work)
    assert 3 not in sent
    assert stage(ask_for_all)["files"] == []
    kept.text = "as cloudpickle does when it takes out the class for the next stage"
    stage(read_own)
    assert stage(ask_for_all)["files"] == []
    stage(lambda: setattr(kept, "text", read_own()))
    assert stage(ask_for_all)["files"] == ["own.txt"]


def test_a_stage_can_put_what_it_read_into_a_module(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    settings = load("level = None", "settings")
    stage(lambda: setattr(settings, "level", read_own()))
    assert stage(lambda: settings.level)["files"] == ["own.txt"]


def test_a_module_that_a_stage_imports_can_keep_what_it_reads(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "late_settings.py").write_text("text = open('table.txt').read()\n")
    monkeypatch.delitem(sys.modules, "late_settings", raising=False)
    stage(lambda: exec("import late_settings"))
    assert stage(lambda: exec("import late_settings; late_settings.text"))["files"] == ["table.txt"]
    monkeypatch.delitem(sys.modules, "late_settings")


@pytest.fixture
def imports(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Work]]:
    """A stage that imports a new module of the project, and does more in its code."""

    def imports(source: str, more: str = "") -> Work:
        (root / "tables_of_a_stage.py").write_text(textwrap.dedent(source))
        text = f"import tables_of_a_stage as tables\n{more}\n"
        return lambda: exec(compile(text, str(root / "stage.py"), "exec"), {})

    yield imports
    sys.modules.pop("tables_of_a_stage", None)


@pytest.mark.parametrize("more", ["", "tables.Table().level", "from tables_of_a_stage import text"])
def test_a_module_that_a_stage_only_imports_has_nothing_of_what_that_declared(
    more: str, root: pathlib.Path, stage: Finish, imports: Callable[..., Work]
) -> None:
    source = """
        import re
        text, names, pattern = "some", {"a": [1, 2]}, re.compile("a+")
        class Table:
            level = 1
    """
    declares(root, imports(source, more), "own.txt")
    later = stage(ask_for_all)
    assert (later["files"], later["missed"]) == ([], [])


@pytest.mark.parametrize(
    ("source", "more", "files"),
    [
        ("text = open('table.txt').read()", "", ["table.txt"]),
        ("text = None", "tables.text = open('own.txt').read()", ["own.txt", "table.txt"]),
        ("texts = {}", "tables.texts['own'] = open('own.txt').read()", ["own.txt", "table.txt"]),
        (
            """
            import threading
            texts = []
            reads = threading.Thread(target=lambda: texts.append(open('table.txt').read()))
            reads.start()
            reads.join()
            """,
            "",
            ["table.txt"],
        ),
    ],
)
def test_a_module_that_a_stage_imports_has_what_its_import_read_or_the_stage_put_there(
    source: str,
    more: str,
    files: list[str],
    root: pathlib.Path,
    stage: Finish,
    imports: Callable[..., Work],
) -> None:
    declares(root, imports(source, more), "own.txt", "table.txt")
    assert stage(ask_for_all)["files"] == files


def test_a_variable_that_a_module_takes_at_its_import_counts_for_a_later_stage(
    stage: Finish, imports: Callable[..., Work]
) -> None:
    stage(imports("import os; level = os.environ.get('TABLE')"))
    assert "TABLE" in stage(ask_for_all)["variables"]


@pytest.mark.parametrize(
    ("look", "paths"),
    [
        ("os.path.exists('maybe.txt')", ["maybe.txt"]),
        ("os.path.exists('to-maybe')", ["maybe.txt", "to-maybe"]),
        ("os.path.exists('to-own')", ["own.txt", "to-own"]),
        ("os.path.islink('to-own')", ["to-own"]),
        ("os.access('own.txt', os.R_OK)", ["own.txt"]),
        ("os.close(os.open('folder', os.O_RDONLY))", ["folder"]),
        ("makes('folder')", ["folder"]),
    ],
)
def test_what_a_module_looks_at_as_it_is_imported_counts_for_a_later_stage(
    look: str, paths: list[str], root: pathlib.Path, stage: Finish, imports: Callable[..., Work]
) -> None:
    (root / "folder").mkdir()
    (root / "to-maybe").symlink_to("maybe.txt")
    (root / "to-own").symlink_to("own.txt")
    source = f"""
        import os
        def makes(name):
            try: os.mkdir(name)
            except OSError: return False
        found = {look}
    """
    # As a host does that wants no look of the package's own told
    watch.install(own=[root / "host", pathlib.Path(watch.__file__).parent])
    stage(imports(source))
    assert [path for path in stage(ask_for_all)["links"] if path in paths] == paths


def test_a_file_that_an_import_opened_and_not_through_a_link_is_so_for_a_later_stage(
    stage: Finish, imports: Callable[..., Work]
) -> None:
    source = """
        import os
        with open(os.open("table.txt", os.O_RDONLY | os.O_NOFOLLOW)) as file:
            text = file.read()
    """
    stage(imports(source))
    later = stage(ask_for_all)
    assert (later["files"], later["itself"]) == (["table.txt"], ["table.txt"])


LIBRARY = """
    import dataclasses, importlib.util, os
    kept = []
    def keeps(path, mode="r"):
        kept.append(open(path, mode).read())
    def calls():
        return kept[-1]()
    def reads(path):
        open(path).read()
    def looks(path):
        os.path.exists(path)
    def finds(module):
        kept.append(importlib.util.find_spec(module))
    def runs(text):
        exec(compile(text, "<string>", "exec"), globals())
    class Counts:
        number = 0
    def counts():
        Counts.number += 1
"""


@pytest.fixture
def library(load: Callable[..., types.ModuleType]) -> Callable[[str], types.ModuleType]:
    return lambda name: load(LIBRARY, name, f"{sys.prefix}/lib/{name}.py")


@pytest.mark.parametrize("last", ["reads", "looks"])
def test_what_one_library_keeps_counts_though_another_asked_last(
    last: str, stage: Finish, library: Callable[[str], types.ModuleType]
) -> None:
    one, other = library("one"), library("other")
    stage(lambda: (one.keeps("table.txt"), getattr(other, last)("table.txt")))
    assert stage(ask_for_all)["earlier"] == ["table.txt"]


def test_what_a_library_keeps_counts_though_another_read_it_first(
    stage: Finish, library: Callable[[str], types.ModuleType]
) -> None:
    one, other = library("one"), library("other")
    stage(lambda: (other.reads("table.txt"), one.keeps("table.txt")))
    assert stage(ask_for_all)["earlier"] == ["table.txt"]


ELSEWHERE = {
    # The place of the module's file, where a link there leads, and whether it is a library's
    "for one user": ("home/lib/python3.13/site-packages", None, True),
    "for the system": ("opt/python3/dist-packages", None, True),
    "by a link to its directory": ("libraries", "home/lib/python3.13/site-packages", True),
    "below the root": ("project/vendor/site-packages", None, False),
    "somebody works on it": ("home/lib/python3.13/site-packages", "work/one", False),
    "other code of the user": ("work/one", None, False),
}


@pytest.mark.parametrize(("place", "leads_to", "is_library"), ELSEWHERE.values(), ids=ELSEWHERE)
def test_a_library_can_be_installed_in_any_place(
    place: str,
    leads_to: str | None,
    is_library: bool,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What it counts for itself is no way from one stage to the next, as with one below the
    interpreter's own directory, and what the user's code counts is one."""
    entry = root.parent / place
    (made := entry if leads_to is None else root.parent / leads_to).mkdir(parents=True)
    (made / "one.py").touch()
    if leads_to is not None:
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.symlink_to(made)
    monkeypatch.syspath_prepend(entry)
    one = load("number = 0\ndef counts(): global number; number += 1", "one", f"{entry}/one.py")
    stage(lambda: (open("table.txt").read(), one.counts()))
    assert stage(one.counts)["earlier"] == ([] if is_library else ["table.txt"])


@pytest.mark.parametrize("is_pillow", [True, False])
def test_the_formats_that_pillow_registers_as_it_opens_the_first_image_are_none_of_its_content(
    is_pillow: bool, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    text = """
        formats, _initialized = {}, 0
        def open(path):
            global _initialized
            import builtins
            with builtins.open(path) as file:
                formats["PNG"], _initialized = object, 1
                return file.read()
    """
    name = "PIL/Image" if is_pillow else "another"
    images = load(text, "images", f"{sys.prefix}/lib/python3.13/site-packages/{name}.py")
    stage(lambda: images.open("table.txt"))
    assert stage(ask_for_all)["files"] == ([] if is_pillow else ["table.txt"])


def test_what_a_library_kept_in_an_earlier_stage_is_no_news(
    stage: Finish, library: Callable[[str], types.ModuleType]
) -> None:
    one = library("one")
    stage(lambda: one.keeps("table.txt"))
    stage(lambda: one.reads("own.txt"))
    assert stage(ask_for_all)["earlier"] == ["table.txt"]


def test_what_a_library_reads_to_write_there_counts(
    stage: Finish, library: Callable[[str], types.ModuleType]
) -> None:
    one = library("one")
    stage(lambda: one.keeps("table.txt", "r+"))
    assert stage(ask_for_all)["earlier"] == ["table.txt"]


def test_what_code_that_a_library_made_itself_keeps_counts(
    stage: Finish, library: Callable[[str], types.ModuleType]
) -> None:
    one = library("one")
    stage(lambda: one.runs("kept.append(open('table.txt').read())"))
    assert stage(ask_for_all)["earlier"] == ["table.txt"]


@pytest.mark.parametrize("by_library", [False, True])
def test_a_look_for_one_of_pythons_own_modules_can_be_kept(
    by_library: bool,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    where = library("one") if by_library else load(LIBRARY)
    sys.modules.pop("colorsys", None)
    assert "." in stage(lambda: where.finds("colorsys"))["before_python"]
    assert "." in stage(ask_for_all)["before_python"]


@pytest.mark.parametrize("asks", ["os.environ['LEVEL']", "shutil.which('greet')"])
def test_a_stage_that_asked_for_nothing_else_leaves_that(
    asks: str,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEVEL", "1")
    tables = load(f"import os, shutil\nkept = []\ndef use():\n    kept.append({asks})\n")
    stage(tables.use)
    record = stage(ask_for_all)
    assert record["earlier_variables"] + record["earlier_searched"] in (["LEVEL"], ["greet"])


def test_what_it_logs_or_a_library_counts_is_nothing_that_it_leaves(
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    library("one")
    tables = load("""
        import logging, one
        log, Counts = logging.getLogger("tables"), one.Counts
        def works():
            log.warning(open("own.txt").read())
            one.counts()
            return Counts
        """)
    stage(ask_for_all)
    stage(tables.works)
    assert stage(tables.works)["earlier"] == []
    assert stage(ask_for_all)["earlier"] == []


def test_a_function_that_a_module_has_leads_to_nothing_of_the_module_where_it_is_from(
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    library("one")
    tables = load("""
        import one
        reads = one.reads
        def works():
            one.kept.append("not of a file")
            return open("own.txt").read(), reads
        """)
    stage(ask_for_all)
    stage(tables.works)
    assert stage(tables.works)["earlier"] == []
    assert stage(ask_for_all)["earlier"] == []


@pytest.mark.parametrize("way", ["imported", "put there"])
def test_a_module_in_the_place_of_another_one_keeps_what_a_stage_leaves(
    way: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    source = "text = None\ndef asks(): return text\ndef nothing(): return 1\n"
    load(source)
    (root / "tables.py").write_text(source)

    def another() -> types.ModuleType:
        old = sys.modules.pop("tables")
        if way == "imported":
            return importlib.import_module("tables")
        new = types.ModuleType("tables")
        new.__file__ = old.__file__
        exec(compile(source, str(old.__file__), "exec"), vars(new))
        sys.modules["tables"] = new
        return new

    def work() -> None:
        new = another()
        setattr(new, "text", read_own())
        new.nothing()  # so that somebody looks for the modules again

    stage(ask_for_all)  # it knows the module that was there
    stage(work)
    assert "own.txt" in stage(sys.modules["tables"].asks)["files"]


def test_a_module_in_the_place_of_another_one_before_a_stage_is_no_news(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    kept = load(textwrap.dedent(WAYS["a dictionary"]), "kept")
    source = "def asks(): return 1"
    load(source)
    stage(kept.use)
    assert stage(load(source).asks)["files"] == []


def test_a_module_that_is_gone_holds_nothing(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    load("text = 'some'")
    stage(ask_for_all)
    stage(lambda: (read_own(), sys.modules.pop("tables")))
    assert stage(ask_for_all)["earlier"] == []


def test_what_a_stage_declared_and_did_not_leave_is_not_said(
    root: pathlib.Path, stage: Finish
) -> None:
    declares(root, read_own, "own.txt")
    assert stage(ask_for_all)["missed"] == []


def test_what_two_stages_left_is_as_the_first_one_saw_it(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(LIBRARY)
    first, _ = [stage(lambda: tables.keeps("table.txt")) for _ in range(2)]
    assert stage(ask_for_all)["as_of"] == {"table.txt": first["began"]}


def test_a_file_that_was_there_for_an_earlier_stage_is_not_said_to_be_absent(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(LIBRARY)
    declares(root, lambda: tables.keeps("own.txt"), "own.txt")
    (root / "own.txt").unlink()
    assert "own.txt" not in stage(lambda: tables.looks("own.txt") or tables.kept)["got"]


def test_a_library_on_the_way_to_a_look_can_keep_it(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    library = load(WAYS["a dictionary"], "keeper", f"{sys.prefix}/lib/keeper.py")
    stage(library.use)
    assert stage(library.use)["files"] == ["table.txt"]
    stage(read_own)
    assert stage(library.use)["files"] == ["table.txt"]


def test_a_library_can_keep_that_a_module_is_missing(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(os.getcwd())
    tries = """
found = {}
def use():
    try:
        import plugin
    except ImportError:
        found["plugin"] = False
"""
    library = load(tries, "keeper", f"{sys.prefix}/lib/keeper.py")
    assert "plugin.py" in stage(library.use)["links"]
    assert "plugin.py" in stage(ask_for_all)["links"]


@pytest.fixture
def installed(
    root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> Iterator[pathlib.Path]:
    made = root.parent / "lib"
    made.mkdir()
    monkeypatch.syspath_prepend(made)
    monkeypatch.setattr(_hooks, "_libraries", (*_hooks._libraries, f"{made}/"))
    (made / "reader_lib.py").write_text("""
text = open("table.txt").read()
texts = {}
def use(name):
    if name not in texts:
        texts[name] = open(name).read()
    return texts[name]
""")
    yield made
    sys.modules.pop("reader_lib", None)


@pytest.mark.usefixtures("installed")
def test_a_library_that_a_stage_imports_can_keep_what_it_looks_at(stage: Finish) -> None:
    stage(lambda: __import__("reader_lib"))
    assert stage(ask_for_all)["files"] == ["table.txt"]
    stage(lambda: __import__("reader_lib").use("own.txt"))
    assert stage(ask_for_all)["files"] == ["own.txt", "table.txt"]


@pytest.mark.usefixtures("installed")
def test_a_library_that_was_imported_before_a_stage_is_no_change(
    root: pathlib.Path, stage: Finish
) -> None:
    watch.before_stages(str(root), str(root / ".scratch"))
    __import__("reader_lib")
    watch.pause()
    assert stage(read_own)["files"] == ["own.txt", "table.txt"]
    assert stage(ask_for_all)["files"] == ["table.txt"]


@pytest.mark.usefixtures("installed")
def test_what_a_library_read_as_it_was_imported_is_all_that_it_has(stage: Finish) -> None:
    stage(lambda: (os.environ.get("TABLE"), __import__("reader_lib"), read_own()))
    later = stage(ask_for_all)
    assert (later["files"], later["variables"]) == (["table.txt"], ["TZ"])


def test_what_python_keeps_of_a_pattern_is_nothing_of_a_file(
    root: pathlib.Path, stage: Finish
) -> None:
    """`glob` keeps the patterns that it compiled."""
    stage(lambda: [one.read_text() for one in pathlib.Path(root).glob("*wn.t?t")])
    later = stage(ask_for_all)
    assert (later["files"], later["dirs"]) == ([], [])


def test_what_sets_the_loggers_counts_for_all(root: pathlib.Path, stage: Finish) -> None:
    (root / "log.ini").write_text(
        "[loggers]\nkeys=root\n[handlers]\nkeys=\n[formatters]\nkeys=\n"
        "[logger_root]\nlevel=ERROR\nhandlers=\n"
    )
    root_logger = logging.getLogger()
    before, handlers = root_logger.level, root_logger.handlers[:]
    try:
        stage(lambda: logging.config.fileConfig("log.ini", disable_existing_loggers=False))
        assert stage(ask_for_all)["files"] == ["log.ini"]
    finally:
        root_logger.setLevel(before)
        root_logger.handlers[:] = handlers


# Beside this, `finds` keeps whether there is such a module.
LOOKS = """
has = None
def looks():
    try:
        import a_plugin
    except ImportError:
        return False
def finds():
    global has
    has = looks()
def reads():
    global has
    has = open("own.txt").read()
"""


@pytest.mark.parametrize(
    ("used", "is_left"),
    [
        ("one.looks", False),
        ("one.finds", True),
        ("one.looks, two.finds", True),
        ("one.looks, two.reads", False),
    ],
)
def test_a_library_that_looked_for_a_module_holds_that_if_it_is_another_one_since(
    used: str, is_left: bool, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    libraries = {name: load(LOOKS, name, f"{sys.prefix}/lib/{name}.py") for name in ("one", "two")}
    calls = [one.split(".") for one in used.split(", ")]
    first = stage(lambda: [getattr(libraries[name], what)() for name, what in calls])
    assert "a_plugin.py" in first["links"]
    assert ("a_plugin.py" in stage(ask_for_all)["links"]) == is_left


@pytest.mark.usefixtures("modules")
def test_a_module_that_looked_for_another_one_as_it_was_imported_has_that(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    (root / "tries.py").write_text(
        "try:\n    import a_plugin\nexcept ImportError:\n    a_plugin = 0"
    )
    tables = load("""
        def imports(): import alone, tries
        def asks_other(): import alone
        def asks(): import tries
        """)
    try:
        for work in (tables.imports, tables.asks_other, tables.asks):
            assert "a_plugin.py" in stage(work)["links"]
    finally:
        del sys.modules["tries"]


def test_a_library_that_imports_through_the_host_is_on_the_way_to_what_the_module_reads(
    root: pathlib.Path,
    installed: pathlib.Path,
    stage: Finish,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (root / "reads.py").write_text("text = open('own.txt').read()")
    (installed / "takes_lib.py").write_text("""
text = None
def takes():
    global text
    import reads
    text = reads.text
""")
    library, real = importlib.import_module("takes_lib"), builtins.__import__
    space = {"real": real}
    exec(
        compile(
            "def __import__(*given, **named): return real(*given, **named)",
            str(root / "host/hook.py"),
            "exec",
        ),
        space,
    )
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", space["__import__"])
        stage(library.takes)
    assert "own.txt" in stage(lambda: 1)["files"], "that a library holds it"
    for name in ("reads", "takes_lib"):
        del sys.modules[name]


def test_a_library_that_looked_for_a_module_as_it_was_imported_holds_that(
    installed: pathlib.Path, stage: Finish
) -> None:
    (installed / "tries_lib.py").write_text(
        "try:\n    import a_plugin\nexcept ImportError:\n    a_plugin = 0"
    )
    stage(lambda: __import__("tries_lib"))
    assert "a_plugin.py" in stage(lambda: 1)["links"]
    del sys.modules["tries_lib"]


def test_a_fault_in_the_last_look_at_what_changed_ends_no_stage(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = load("text = 1\ndef work(then):\n    global text\n    text = 2\n    then()")

    def breaks(self: object, *given: object) -> None:
        raise RuntimeError("a fault of the watch")

    with monkeypatch.context() as patch:

        def then() -> None:
            open("own.txt").close()
            patch.setattr(_things.Things, "look_at", breaks)

        stage(lambda: tables.work(then))
    assert stage(lambda: 1)["files"] == ["own.txt"], "nobody knows for whom it counts"


ANSWERS = """
    import abc, functools
    @functools.cache
    def reads(path):
        return open(path).read()
    @functools.cache
    def counts(text):
        return len(text)
    @functools.cache
    def length(path):
        with open(path) as file:
            return len(file.read())
    class Sized(abc.ABC):
        pass
    @functools.cache
    def kinds(text):
        return type(text), (bytes, frozenset([text]))
    def looks(path):
        text = open(path).read()
        return counts(text), kinds(text), isinstance(text, Sized)
    def tells(path):
        if open(path).read():
            Sized.register(str)
    class Lazy:
        text = None
        def __init__(self, path):
            self.path = path
        def load(self):
            self.text = self.text or open(self.path).read()
    @functools.cache
    def lazy(path):
        return Lazy(path)
    @functools.lru_cache(maxsize=4)
    def lazy_of_few(path):
        return (Lazy(path),)
    def loads(path):
        lazy(path).load()
    def loads_of_few(path):
        lazy_of_few(path)[0].load()
    @functools.cache
    def fails(path):
        raise ValueError(open(path).read())
    def fails_and_counts(path):
        try:
            fails(path)
        except ValueError:
            return counts(path)
    @functools.cache
    def lists():
        return []
    def puts(path):
        lists().append(open(path).read())
    def reads_and_puts(path):
        text = open(path).read()
        lists().append(text)
    held = [None]
    def again(path):
        held[0] = None
        held[0] = open(path).read()
"""


@pytest.mark.parametrize(
    ("use", "files"),
    [
        ("reads", ["own.txt"]),
        ("length", ["own.txt"]),
        ("looks", []),
        ("tells", ["own.txt"]),
        ("loads", ["own.txt"]),
        ("loads_of_few", ["own.txt"]),
        ("puts", ["own.txt"]),
        ("reads_and_puts", ["own.txt"]),
        ("fails_and_counts", []),
    ],
)
def test_an_answer_that_a_library_keeps_is_one_of_the_file_if_it_was_read_for_that(
    use: str, files: list[str], stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Whoever asks `counts` again has the text. And of which `isinstance` was asked is no news."""
    library = load(ANSWERS, "answers", f"{sys.prefix}/lib/answers.py")
    stage(lambda: getattr(library, use)("own.txt"))
    assert stage(ask_for_all)["files"] == files


@pytest.mark.parametrize("get", ["lazy", "lazy_of_few"])
@pytest.mark.parametrize("place", ["{sys.prefix}/lib", "{root}"])
def test_what_is_put_into_an_answer_later_is_held_too(
    get: str,
    place: str,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
) -> None:
    where = place.format(sys=sys, root=root)
    library = load(ANSWERS, "answers", f"{where}/answers.py")
    loads = {"lazy": library.loads, "lazy_of_few": library.loads_of_few}[get]
    tables = load("""
        import answers
        def loads(use): use("own.txt")
        def asks(): return answers.lazy, answers.lazy_of_few
        """)
    stage(lambda: getattr(library, get)("own.txt") and None)
    stage(lambda: tables.loads(loads))
    assert "own.txt" in stage(tables.asks)["files"]


def test_what_c_code_read_for_an_answer_that_a_library_keeps_is_held(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of C code nobody knows from where it was called."""
    library = load(
        """
        import functools, os
        def looks(): return os.path.exists("table.txt")
        calls = [None]
        @functools.cache
        def reads(): return calls[0]()
        """,
        "answers",
        f"{sys.prefix}/lib/answers.py",
    )

    def by_c_code() -> str:
        assert _stage._running is not None
        with monkeypatch.context() as at_the_end:  # as the notes of the C library are read then
            at_the_end.setattr(_hooks, "listener", None)
            _stage._hear_path(_stage._running, "r", str(root / "own.txt"))
        return "own"

    library.calls[0] = by_c_code
    stage(lambda: (library.looks(), library.reads()) and None)
    assert stage(lambda: 1)["files"] == ["own.txt"]


@pytest.mark.parametrize("before", ["", "plugin = None"])
def test_a_library_that_took_another_module_holds_what_it_read_for_that(
    before: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Such a module is not one that the import system put into its package."""
    library = load(
        f"""
        import types
        {before}
        def takes():
            global plugin
            made = types.ModuleType("made")
            made.text = open("own.txt").read()
            plugin = made
        """,
        "takes_lib",
        f"{sys.prefix}/lib/takes_lib.py",
    )
    stage(lambda: library.takes())
    assert stage(lambda: 1)["files"] == ["own.txt"]


def test_what_a_library_prints_is_nothing_that_it_holds(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO()))
    library = load(
        """
        import sys
        out = [sys.stdout]
        def prints():
            text = open("own.txt").read()
            print(len(text), file=out[0])
        """,
        "prints_lib",
        f"{sys.prefix}/lib/prints_lib.py",
    )
    stage(lambda: library.prints())
    assert stage(ask_for_all)["files"] == []


def test_what_a_module_of_pythons_own_has_is_nothing_of_the_file(
    root: pathlib.Path, stage: Finish
) -> None:
    (root / "own.xml").write_text("<a/>")
    names = xml.etree.ElementTree._namespace_map

    def work() -> None:
        xml.etree.ElementTree.parse("own.xml")
        xml.etree.ElementTree.register_namespace("own", "http://own")

    stage(work)
    assert names.pop("http://own") == "own"
    assert stage(ask_for_all)["files"] == []


def test_two_places_in_a_module_of_pythons_own_are_two(root: pathlib.Path, stage: Finish) -> None:
    """`Path.mkdir` finds something there, and then asks whether that is a directory."""
    (root / "made").mkdir()
    stage(lambda: pathlib.Path("made").mkdir(exist_ok=True))
    assert not _stage._kept.is_of_one_place(str(root / "made"))
    stage(lambda: [pathlib.Path("made").is_dir() for _ in range(2)])
    assert _stage._kept.is_of_one_place(str(root / "made"))


def test_no_other_text_gets_the_place_of_one_that_a_library_had() -> None:
    """Python gives the memory of one that is gone to the next one of its size."""
    held = ["".join(["a"] * 90)]
    before, at = _things.state({"held": held}), id(held[0])
    held[0] = ""
    others = ["".join([str(one)] * 90) for one in range(10)]
    assert at not in map(id, others)
    assert before.pins


def test_a_part_of_a_library_that_is_imported_late_is_no_news(
    stage: Finish, installed: pathlib.Path
) -> None:
    """`use` imports it after the first look at what the library holds."""
    (installed / "parts_lib").mkdir()
    (installed / "parts_lib/__init__.py").write_text("""
def use(name):
    text = open(name).read()
    import parts_lib.late
    return text
""")
    (installed / "parts_lib/late.py").write_text("")
    __import__("parts_lib")
    stage(lambda: __import__("parts_lib").use("own.txt"))
    assert stage(ask_for_all)["files"] == []
    for name in ("parts_lib", "parts_lib.late"):
        del sys.modules[name]


@pytest.fixture
def modules(root: pathlib.Path) -> Iterator[None]:
    """`reads` reads a file and a variable as it is imported, and the others take that from there,
    or not."""
    made = {
        "reads": "import os\ntext = open('table.txt').read(), os.environ.get('TABLE')",
        "takes": "from reads import text as mine",
        "takes_that": "import takes\nmine = takes.mine",
        "looks_it_up": "import importlib\nmine = importlib.import_module('reads').text",
        "finds_it": "import sys\nmine = vars(sys.modules['re' + 'ads'])['text']",
        "in_a_thread": "import concurrent.futures as cf, pathlib\nwith cf.ThreadPoolExecutor(1) as pool:\n"
        "    mine = pool.submit(pathlib.Path('table.txt').read_text).result()",
        "alone": "mine = 1",
        "reads_own": "mine = open('own.txt').read()",
        "needs_all": "import reads, alone, reads_own\nmine = 1",
    }
    for name, text in made.items():
        (root / f"{name}.py").write_text(text + "\n")
    yield
    for name in made:
        sys.modules.pop(name, None)


# What the first stage imports, what a later one names, and what that one gets.
IMPORTED = {
    "the module": ("reads", "reads", ["table.txt"]),
    "one that took it": ("takes", "takes", ["table.txt"]),
    "one that took it from that": ("takes_that", "takes_that", ["table.txt"]),
    "one that found it by a text": ("looks_it_up", "looks_it_up", ["table.txt"]),
    "one that took it later": ("reads, takes", "takes", ["table.txt"]),
    "one that found it by a text later": ("reads, finds_it", "finds_it", ["table.txt"]),
    "one that has it from a thread": ("in_a_thread", "in_a_thread", ["table.txt"]),
    "what one imports has it": ("takes_that", "reads", ["table.txt"]),
    "another one": ("reads, alone", "alone", ["table.txt"]),
    "another one that has its own": ("needs_all", "reads_own", ["own.txt", "table.txt"]),
    "the one that needs all": ("needs_all", "needs_all", ["own.txt", "table.txt"]),
    "nothing": ("needs_all", "", ["own.txt", "table.txt"]),
}


@pytest.mark.parametrize("is_between", [False, True])
@pytest.mark.parametrize("case", IMPORTED)
@pytest.mark.usefixtures("modules")
def test_what_an_import_read_counts_whatever_a_later_stage_names(
    case: str,
    is_between: bool,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
) -> None:
    """The worker imports what the first stage needs before that begins."""
    imports, names, files = IMPORTED[case]
    first = load(f"def use():\n    import {imports}\n", "first")
    later = load(f"def ask():\n    {f'import {names}' if names else 'return 1'}\n", "later")
    if is_between:
        watch.before_stages(str(root), str(root / ".scratch"))
        first.use()
        record = stage(read_own)
        assert "table.txt" in record["files"], "the host can hand it what it has from there"
    else:
        stage(first.use)
    record = stage(later.ask)
    assert [one for one in record["files"] if not one.endswith(".py")] == files
    assert ("TABLE" in record["variables"]) == ("table.txt" in files and imports != "in_a_thread")


# Code of a later stage, after the worker imported each of these modules: whether it gets at `reads`.
AFTER_AN_IMPORT = {
    "nothing": ("return 1", False),
    "another module": ("import alone; return alone.mine", False),
    "one that needs it": ("import needs_all; return needs_all.mine", False),
    "the module": ("import reads; return reads", True),
    "a name of it": ("from reads import text; return text", True),
    "a name that another one took": ("import takes; return takes.mine", True),
    "a name that two others took": ("import takes_that; return takes_that.mine", True),
    "what is in a thing of another one": ("import puts_it; return puts_it.table", True),
    "a function of it": ("import puts_it; return puts_it.gives", True),
    "a class of it": ("import puts_it; return puts_it.Table", True),
    "a class that has one of it below": ("import puts_it; return puts_it.Own", True),
    "a thing of a class of it": ("import puts_it; return puts_it.plain", True),
    "a thing of a class that it does not show": ("import puts_it; return puts_it.hidden", True),
    "a name to which it then gives another thing": (
        "import puts_it; one, puts_it.table = puts_it.table, None; return one",
        True,
    ),
    "a name that it then takes away": ("import puts_it; one = puts_it.table; del puts_it.table", True),
    "what is in a thing with a private name": ("import puts_it; return puts_it.private", True),
    "a name that is a text": ("import importlib; return importlib.import_module('re' + 'ads')", True),
    "all there is": ("import sys; return sys.modules", True),
}


@pytest.fixture
def more_modules(root: pathlib.Path, modules: None) -> Iterator[None]:
    made = {
        "reads": "import os\ntext = open('table.txt').read(), os.environ.get('TABLE')\n"
        "looks = os.path.exists('maybe.txt'), os.listdir('folder')\n"
        "def gives(): return text\ngives()\nclass Table: kept = text\nclass Plain: pass\n"
        "def makes():\n    class Hidden: pass\n    return Hidden()\n__private = [3]",
        "puts_it": "import reads\nfrom reads import gives, Plain, Table\n"
        "table = {'a': [reads.text]}\nplain = Plain()\nhidden = reads.makes()\n"
        "private = vars(reads)['__private']\nclass Own(Table): pass",
        "needs_all": "import reads, takes, takes_that, alone, puts_it\nmine = 1",
        "seeds": "import os, random\nrandom.seed(int(os.environ.get('SEED', '3')))",
    }
    for name, source in made.items():
        (root / f"{name}.py").write_text(source + "\n")
    (root / "folder").mkdir()
    yield
    for name in made:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("who", ["an earlier stage", "the host between", "the stage"])
@pytest.mark.parametrize("case", AFTER_AN_IMPORT)
@pytest.mark.usefixtures("more_modules")
def test_what_an_import_used_is_said_for_a_stage_that_does_not_get_there(
    case: str,
    who: str,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
) -> None:
    code, is_reached = AFTER_AN_IMPORT[case]
    later = load(f"def ask():\n    {code}\n", "later")
    first = load("def use():\n    import needs_all\n", "first")
    if who == "the stage":
        record = stage(lambda: (first.use(), later.ask()))
    elif who == "the host between":
        watch.before_stages(str(root), str(root / ".scratch"))
        first.use()
        record = stage(later.ask)
    else:
        stage(first.use)
        record = stage(later.ask)
    assert "table.txt" in record["files"]
    assert "maybe.txt" in record["links"]
    assert record["dirs"] == ["folder"]
    assert "TABLE" in record["variables"]
    used = ("folder", "maybe.txt", "table.txt")
    assert record["unreached"] == ({} if is_reached else dict.fromkeys(used, ["reads"]))
    assert record["unreached_variables"] == ({} if is_reached else {"TABLE": ["reads"]})


# How a host calls a stage's function, and whether it hands it something of `reads`.
HANDED = {
    "ask(reads.text)": True,
    "ask([reads.text])": True,
    "ask({'a': reads.text})": True,
    "ask(one=reads.text)": True,
    "ask_any(1, reads.text)": True,
    "ask_any(one=reads.text)": True,
    "ask(reads)": True,
    "ask_any(reads)": True,
    "ask([{'a': ({reads.text},)}])": True,
    "ask([None] * 1000 + [reads.text])": True,
    "ask([[reads]])": True,
    "ask([[reads.Table]])": True,
    "ask([[sys.modules['puts_it'].hidden]])": True,
    "ask([functools.partial(print, reads.text)])": True,
    "ask([*map(float, range(300_000))])": True,  # nobody looks at so much
    "ask(1)": False,
    "ask([[1, 'a text', {'a': (sys, print, str)}]] * 2000)": False,
}


@pytest.mark.parametrize("who", ["an earlier stage", "the host between", "the stage"])
@pytest.mark.parametrize("call", HANDED)
@pytest.mark.usefixtures("more_modules")
def test_what_the_host_hands_to_a_stage_is_in_its_hands(
    call: str,
    who: str,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
) -> None:
    """No name in the stage's own code leads there. The host's code is none of the project's, as
    the code of this test would be."""
    later = load("def ask(one): return one\ndef ask_any(*all, **named): return all, named\n", "later")
    first = load("def use():\n    import needs_all\n", "first")
    host = load(
        f"""
        import functools, sys
        def asks(later):
            reads = sys.modules["reads"]
            return later.{call}
        """,
        "host",
        f"{sys.prefix}/lib/host.py",
    )

    def asks() -> None:
        host.asks(later)

    if who == "the stage":
        record = stage(lambda: (first.use(), asks()))
    elif who == "the host between":
        watch.before_stages(str(root), str(root / ".scratch"))
        first.use()
        record = stage(asks)
    else:
        stage(first.use)
        record = stage(asks)
    assert "table.txt" in record["files"]
    assert ("table.txt" in record["unreached"]) != HANDED[call]


@pytest.mark.parametrize("who", ["an earlier stage", "the stage"])
@pytest.mark.usefixtures("more_modules")
def test_a_seed_that_an_import_set_is_said(
    who: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """No module has it, so nothing shows who gets a number from it."""
    tables = load("""
        import random
        def imports(): import has_seeds
        def asks(): return random.random()
        def both(): imports(), asks()
        """)
    pathlib.Path("has_seeds.py").write_text("import seeds\n")
    if who != "the stage":
        stage(tables.imports)
    record = stage(tables.both if who == "the stage" else tables.asks)
    del sys.modules["has_seeds"]
    assert "SEED" in record["variables"]
    assert record["unreached_variables"] == {"SEED": ["seeds"]}


# What a module does as it is imported, and what a stage does that does not get there by a name.
NOT_ONLY_BY_THE_IMPORT = {
    "the stage asks too": ("text = open('table.txt').read()", "open('table.txt').read()"),
    "a library is on the way": ("import one; one.keeps('table.txt')", "1"),
    "a library calls a function of it": (
        "text = open('table.txt').read()\ndef gives(): return text\ngives()\n"
        "import one; one.kept.append(gives)",
        "one.kept[-1]()",
    ),
    "a library has a function of it and calls that": (
        "text = open('table.txt').read()\ndef gives(): return text\ngives()\n"
        "import one; one.kept.append(gives)",
        "one.calls()",
    ),
    "a function of another module that keeps it": ("import cached; cached.text()", "cached.text()"),
    "a thread": (
        "import threading\ntexts = []\n"
        "one = threading.Thread(target=lambda: texts.append(open('table.txt').read()))\n"
        "one.start(); one.join()",
        "1",
    ),
    "a process that it forks": ("text = open('table.txt').read()", "forks()"),
    "a thread and the import": (
        "import threading\ntext, texts = open('table.txt').read(), []\n"
        "one = threading.Thread(target=lambda: texts.append(open('table.txt').read()))\n"
        "one.start(); one.join()",
        "1",
    ),
    "a module that is gone": ("open('table.txt').read()", "1"),
}


@pytest.mark.parametrize("who", ["an earlier stage", "the stage"])
@pytest.mark.parametrize("case", NOT_ONLY_BY_THE_IMPORT)
@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
def test_what_not_only_an_import_used_counts(
    case: str,
    who: str,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    at_import, does = NOT_ONLY_BY_THE_IMPORT[case]
    library("one")
    cached = "import functools\n@functools.cache\ndef text(): return open('table.txt').read()"
    load(cached, "cached")
    (root / "reads_late.py").write_text(at_import + "\n")
    takes_away = "import sys\ndel sys.modules['reads_late']\n" if "gone" in case else ""
    (root / "has_late.py").write_text(f"import reads_late\n{takes_away}")
    tables = load(f"""
        import one, cached, os
        def forks():
            if not (child := os.fork()):
                os._exit(0)
            os.waitpid(child, 0)
        def imports(): import has_late
        def asks(): return {does}
        def both(): imports(), asks()
        """)
    if who != "the stage":
        stage(tables.imports)
    record = stage(tables.both if who == "the stage" else tables.asks)
    for name in ("reads_late", "has_late"):
        sys.modules.pop(name, None)
    assert "table.txt" in record["files"]
    assert record["unreached"] == {}


@pytest.mark.usefixtures("more_modules")
def test_what_an_earlier_stage_read_itself_counts_and_not_only_an_import(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(textwrap.dedent(WAYS["a name of the module"]) + "def asks(): return text\n")
    first = load("def use():\n    import needs_all\n", "first")
    stage(tables.use)
    record = stage(lambda: (first.use(), tables.asks()))
    assert "table.txt" in record["files"]
    assert record["unreached"].keys() == {"folder", "maybe.txt"}


@pytest.mark.parametrize("is_told_first", [False, True])
@pytest.mark.usefixtures("more_modules")
def test_what_c_code_told_later_is_not_said_of_an_import(
    is_told_first: bool, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Nobody knows for whom it read that."""
    first = load("def use():\n    import needs_all\n", "first")
    path = f"{os.getcwd()}/table.txt"
    works = [first.use, lambda: _stage._hear_path(_stage._running, "r", path)]

    def work() -> None:
        for one in reversed(works) if is_told_first else works:
            one()

    for record in (stage(work), stage(lambda: 1)):
        assert "table.txt" in record["files"]
        assert record["unreached"].keys() == {"folder", "maybe.txt"}


def test_a_thing_from_a_library_is_nothing_of_a_module_that_has_it_too(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    takes = "from __future__ import annotations\nfrom os import environ\nfrom typing import Optional\n"
    (root / "takes_too.py").write_text(takes + "level = environ.get('LEVEL')\n")
    (root / "has_late.py").write_text("import takes_too\n")
    later = load(takes + "def use():\n    import has_late\ndef asks(): return vars(), 'x'", "later")
    for record in (stage(later.use), stage(later.asks)):
        assert record["unreached_variables"] == {"LEVEL": ["takes_too"]}
    for name in ("takes_too", "has_late"):
        del sys.modules[name]


@pytest.mark.parametrize("who", ["an earlier stage", "the stage"])
def test_a_helper_that_the_stage_called_before_runs_for_the_import_too(
    who: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    (root / "helper.py").write_text("def ping(one): return one and one()\n")
    (root / "late.py").write_text(
        "import helper\ntext = open('table.txt').read()\ndef gives(): return text\nhelper.ping(gives)\n"
    )
    (root / "has_late.py").write_text("import late\n")
    tables = load("""
        import helper
        def imports(): import has_late
        def asks(): helper.ping(None); import has_late
        """)
    if who != "the stage":
        stage(tables.imports)
    record = stage(tables.asks)
    assert record["unreached"] == {"table.txt": ["late"]}
    for name in ("helper", "late", "has_late"):
        del sys.modules[name]


@pytest.mark.parametrize("names", ["", "from collections.abc import Sequence"])
def test_a_class_that_somebody_tells_python_of_is_no_answer(
    names: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """`os.environ.get` is code of the module that has `Sequence`, which changes with that, and
    many a library on the way to it has that class among its names."""
    host = load(f"{names}\ndef calls(work): return work()\n", "host", f"{sys.prefix}/lib/host.py")
    (root / "takes_level.py").write_text("import os\nlevel = os.environ.get('LEVEL')\n")
    (root / "has_level.py").write_text("import takes_level\n")
    later = load("""
        import collections.abc
        class Row: pass
        def imports(): import has_level; collections.abc.Sequence.register(Row)
        def asks(): return 1
        """, "later")
    for work in (later.imports, later.asks):
        record = stage(functools.partial(host.calls, work))
        assert record["unreached_variables"] == {"LEVEL": ["takes_level"]}
    for name in ("takes_level", "has_level"):
        del sys.modules[name]


@pytest.mark.parametrize("is_called", [True, False])
def test_a_helper_that_ran_for_an_import_counts_as_the_stage_calls_it(
    is_called: bool, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """The stage names the helper alone, and the helper names the module that read the table. Python
    tells of a code twice in its first stage, so the import calls it twice."""
    (root / "deep.py").write_text("text = open('table.txt').read()\n")
    (root / "helper.py").write_text("import deep\ndef gives(): return len(deep.text)\n")
    (root / "late.py").write_text("import helper\nhelper.gives()\nhelper.gives()\n")
    tables = load(f"""
        def asks():
            import helper, late
            return helper.gives{"()" if is_called else ".__name__"}
        """)
    record = stage(tables.asks)
    assert "table.txt" in record["files"]
    assert record["unreached"] == ({} if is_called else {"table.txt": ["deep"]})
    for name in ("deep", "helper", "late"):
        del sys.modules[name]


def test_what_ran_for_an_import_is_made_heard_once(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """And not again with each further import of the stage."""
    names = [f"plain_{number}" for number in range(20)]
    for name in names:
        (root / f"{name}.py").write_text("def makes(): return 1\nmakes()\n")
    tables = load(f"def imports():\n    import {', '.join(names)}\n")
    again = list[types.CodeType]()
    monkeypatch.setattr(_reach.heard, "hears_again", again.extend)
    stage(tables.imports)
    assert sum(code.co_name == "makes" for code in again) == len(names)
    for name in names:
        del sys.modules[name]


def test_a_variable_with_the_name_of_a_file_is_not_that_file(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    (root / "TABLE").write_text("a text")
    (root / "reads_same.py").write_text("text = open('TABLE').read()\n")
    (root / "has_same.py").write_text("import reads_same\n")
    later = load("""
        import os
        def imports(): import has_same
        def asks(): return os.environ.get("TABLE")
        """, "later")
    stage(later.imports)
    record = stage(later.asks)
    assert "TABLE" in record["files"]
    assert "TABLE" in record["variables"]
    assert record["unreached"] == {"TABLE": ["reads_same"]}
    assert record["unreached_variables"] == {}
    for name in ("reads_same", "has_same"):
        del sys.modules[name]


def test_what_very_many_modules_used_counts_for_each_stage(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """A long worker that makes modules anew does not keep the names of them all."""
    later = load("def asks(): return 1", "later")
    names = [f"one_{number}" for number in range(_stage._MOST_IMPORTERS + 2)]
    for name in names:
        (root / f"{name}.py").write_text("import os\ntext = os.environ.get('TABLE')\n")
        first = load(f"def imports(): import {name}", "first")
        stage(first.imports)
        if name == names[5]:
            assert len(stage(later.asks)["unreached_variables"]["TABLE"]) == 6
    record = stage(later.asks)
    assert "TABLE" in record["variables"]
    assert record["unreached_variables"] == {}
    assert "TABLE" not in _stage._earlier.importers
    for name in names:
        del sys.modules[name]


@pytest.mark.usefixtures("modules")
def test_a_short_text_under_another_name_is_said(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Python has the same one for all, so nobody can tell from where a module took it."""
    pathlib.Path("short.py").write_text("text = open('table.txt').read()[:1]\n")
    pathlib.Path("has_short.py").write_text("from short import text\nfrom short import text as mine\n")
    tables = load("""
        def asks_same():
            import has_short
            return has_short.text
        def asks_other():
            import has_short
            return has_short.mine
        """)
    assert stage(tables.asks_same)["unreached"] == {}
    assert stage(tables.asks_other)["unreached"] == {"table.txt": ["short"]}
    for name in ("short", "has_short"):
        del sys.modules[name]


def test_that_a_module_is_in_its_package_now_is_no_news(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """The import system puts it there. Another one that takes that place is one."""
    (root / "parts").mkdir()
    (root / "parts/__init__.py").write_text("")
    (root / "parts/reads.py").write_text("text = 1")
    (root / "parts/plain.py").write_text("def same(text): return text")
    tables = load("""
        import types
        import parts.plain
        def imports():
            import parts.reads
            open("table.txt").read()
        def puts():
            made = types.ModuleType("made")
            made.text = open("own.txt").read()
            parts.plain = made
        def puts_by_a_library():
            import operator
            made = types.ModuleType("made")
            made.text = open("own.txt").read()
            operator.methodcaller("__setattr__", "reads", made)(parts)
        def asks_other(): return parts.plain
        def asks(): return parts.reads.text
        """)
    assert "table.txt" in stage(tables.imports)["files"]
    assert stage(tables.asks_other)["files"] == []
    stage(tables.puts)
    assert "own.txt" in stage(tables.asks_other)["files"]
    stage(tables.puts_by_a_library)
    assert "own.txt" in stage(tables.asks)["files"]
    for name in ("parts", "parts.plain", "parts.reads"):
        del sys.modules[name]


@pytest.mark.usefixtures("modules")
def test_what_the_host_did_before_an_import_between_two_stages_counts_for_all(
    root: pathlib.Path, stage: Finish
) -> None:
    """Nobody heard which code that was."""
    watch.before_stages(str(root), str(root / ".scratch"))
    read_own()
    __import__("alone")
    for _ in range(2):
        assert stage(lambda: 1)["files"] == ["own.txt"]


@pytest.mark.parametrize("names", ["base", "copies"])
def test_a_module_can_copy_what_the_stage_put_somewhere_as_it_is_imported(
    names: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Such a text is no thing that anybody could know again. What the import got of an earlier
    stage counts for all."""
    load("text = ''", "base")
    (root / "copies.py").write_text("from base import text\n")
    tables = load(f"""
        import base
        def puts():
            base.text = open("table.txt").read()
        def imports():
            import copies
        def puts_and_imports():
            puts()
            imports()
        def asks():
            import {names}
            return {names}.text
        def asks_nothing(): return 1
        """)
    for works in ((tables.puts_and_imports,), (tables.puts, tables.imports)):
        for work in works:
            stage(work)
        assert "table.txt" in stage(tables.asks)["files"]
        assert ("table.txt" in stage(tables.asks_nothing)["files"]) == (len(works) == 2)
        del sys.modules["copies"]
        _stage._kept.left.clear()


@pytest.mark.usefixtures("modules")
def test_what_nobody_knows_who_read_counts_for_all_where_a_module_was_imported(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """As what C code reads."""
    tables = load("""
        import alone as other
        def use():
            import alone
            sys_told()
        def asks_nothing(): return 1
        """)
    del sys.modules["alone"]
    vars(tables)["sys_told"] = lambda: _stage._running.reads.setdefault(f"{os.getcwd()}/own.txt")
    stage(tables.use)
    assert "own.txt" in stage(tables.asks_nothing)["files"]


# Each has something that `use` keeps for whoever asks again, and `ask` gets nothing of it.
NOT_BY_NAME = {
    "nothing": ["def ask(): return 1"],
    "another name": ["level = [1]", "def ask(): return level[0]"],
    "a function that calls a library": ["import os", "def ask(): return os.path.join('a', 'b')"],
    "a class of its own": [
        "class One:",
        "    def get(self): return len([self])",
        "def ask(): return One().get()",
    ],
    "a list that has both functions": ["def ask(): return 1", "both = [use, ask]"],
    "a list that has all names of the module": [
        "names = [globals()]",
        "def ask(): return len(names)",
    ],
}
BY_NAME = {
    "the function": ["def ask(): return use()"],
    "another name for it": ["again = use", "def ask(): return again()"],
    "a list that has it": ["both = [use]", "def ask(): return both[0]()"],
    "a function in between": ["def between(): return use()", "def ask(): return between()"],
    "a default": ["def ask(it=use): return it()"],
    "a function that has its code with another one": [
        "def makes(it):",
        "    def inner(): return it and it()",
        "    return inner",
        "ask, other = makes(use), makes(None)",
    ],
    "a closure": [
        "def outer(it):",
        "    def ask(): return it()",
        "    return ask",
        "ask = outer(use)",
    ],
    "a text": ["def ask(): return globals()['use']()"],
    "an attribute of a class": [
        "class One:",
        "    it = staticmethod(use)",
        "    def get(self): return self.it()",
        "class Two(One): pass",
        "one = Two()",
        "def ask(): return one.get()",
    ],
    "an attribute of the class above another one": [
        "class One: it = staticmethod(use)",
        "class Two(One): pass",
        "def ask(): return Two.it()",
    ],
    "code that `exec` made": ["exec('def ask(): return use()')"],
    "a function that the stage makes": [
        "def ask():",
        "    def inner(): return [use for _ in 'a'][0]",
        "    return inner()()",
    ],
    "a generator": ["def ask(): return next(use() for _ in 'a')"],
    "a thread": [
        "import threading",
        "def ask():",
        "    one = threading.Thread(target=use)",
        "    one.start(), one.join()",
    ],
    "a name that was set as it ran": [
        "import sys",
        "setattr(sys.modules[__name__], 'late' + 'ly', use)",
        "def ask(): return getattr(sys.modules[__name__], 'late' + 'ly')()",
    ],
    "a module that it asks for as it runs": [
        "def ask():",
        "    import importlib",
        "    return importlib.import_module('tab' + 'les').use()",
    ],
    "what another module keeps": [
        "import registry",
        "registry.kept['it'] = use",
        "def ask(): return registry.get('it')()",
    ],
    "a second name in a module that has another name here": [
        "import registry as other, sys",
        "other.tables = sys.modules[__name__]",
        "def first(): return other.kept",
        "def ask(): return first() or other.tables.use()",
    ],
    "a weak reference": [
        "import weakref",
        "it = weakref.ref(use)",
        "def ask(): return it()()",
    ],
}


@pytest.mark.parametrize("way", ["a dictionary", "a cached function", "a name of the module"])
@pytest.mark.parametrize("asks", NOT_BY_NAME)
def test_a_stage_gets_nothing_of_what_its_code_does_not_name(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType], way: str, asks: str
) -> None:
    lines = [*NOT_BY_NAME[asks], "def asks_again(): return use()"]
    tables = load(textwrap.dedent(WAYS[way]) + "\n".join(lines))
    assert stage(tables.use)["files"] == ["table.txt"]
    for _ in range(2):
        record = stage(tables.ask)
        assert (record["files"], record["earlier"]) == ([], [])
    assert stage(tables.asks_again)["files"] == ["table.txt"]
    assert stage(tables.ask)["files"] == []


@pytest.mark.parametrize("way", ["a dictionary", "a cached function", "a name of the module"])
@pytest.mark.parametrize("asks", BY_NAME)
def test_a_stage_gets_what_its_code_leads_to(
    stage: Finish, load: Callable[..., types.ModuleType], way: str, asks: str
) -> None:
    load("kept = {}\ndef get(name): return kept[name]", "registry")
    lines = [*BY_NAME[asks], "def asks_nothing(): return 1"]
    tables = load(textwrap.dedent(WAYS[way]) + "\n".join(lines))
    assert stage(tables.use)["files"] == ["table.txt"]
    assert stage(tables.asks_nothing)["files"] == []
    assert stage(tables.ask)["files"] == ["table.txt"]


# What a module has at first, what a stage does with it, and whether it can have it from the file
# where nothing else came out than what was there.
ASSIGNS = {
    "an attribute of what a slot holds": (
        "class Inner: pass\nclass Table: __slots__ = ('inner',)\n"
        "table = Table()\nit = table.inner = Inner()\nit.a = 3",
        "table.inner.a = int(said())",
        "3",
        True,
    ),
    "a number": ("it = 5", "global it; it = int(said())", "5", True),
    "a truth": ("it = True", "global it; it = said() == 'yes'", "yes", True),
    "nothing": ("it = None", "global it; it = said() or None", "", True),
    "a character": ("it = 'a'", "global it; it = said()", "a", True),
    "another value between": ("it = 1", "global it; it = 2; it = int(said())", "1", True),
    "one of two constants": (
        "it = True",
        "global it\nif said(): it = True\nelse: it = False",
        "yes",
        True,
    ),
    "a constant or not": ("it = 3", "global it\nit = int(said()) if said() else 3", "", True),
    "a constant or it is taken away": (
        "it = True",
        "global it\nif said(): it = True\nelse: del it",
        "yes",
        True,
    ),
    "an item gets a constant or is taken away": (
        "it = {'a': True}",
        "if said(): it['a'] = True\nelse: del it['a']",
        "yes",
        True,
    ),
    "an attribute gets a constant or is taken away": (
        "class it: a = True",
        "if said(): it.a = True\nelse: del it.a",
        "yes",
        True,
    ),
    "after 300 other names": (
        "it = 5",
        f"global it\nif said is None: ({', '.join(f'a{n}' for n in range(300))})\nit = int(said())",
        "5",
        True,
    ),
    "`globals`": ("it = 5", "globals()['it'] = int(said())", "5", True),
    "`globals` by a name that it works out": (
        "it = 5",
        "globals()[''.join(['i', 't'])] = int(said())",
        "5",
        True,
    ),
    "an item of a dictionary": ("it = {'a': 5}", "it['a'] = int(said())", "5", True),
    "an item with a long key": ("it = {6: 5}", "it[len(said()) + int(said())] = 5", "5", True),
    "what is added to an item": ("it = {'a': 5}", "it['a'] += int(said())", "0", True),
    "`update`": ("it = {'a': 5}", "it.update(a=int(said()))", "5", True),
    "`add`": ("it = {'a'}", "it.add(said())", "a", True),
    "items of a list": ("it = [5, 6]", "it[0:1] = [int(said())]", "5", True),
    "an attribute": ("class it: a = 5", "it.a = int(said())", "5", True),
    "`setattr`": ("class it: a = 5", "setattr(it, 'a', int(said()))", "5", True),
    "an attribute of what a function gives": (
        "class it: a = 5\ndef get(): return it",
        "get().a = int(said())",
        "5",
        True,
    ),
    "an attribute far away": ("class it:\n    class b: a = 5", "it.b.a = int(said())", "5", True),
    "an attribute of an attribute": (
        "class it: a = 5\nclass above: pass\nabove.it = it",
        "above.it.a = int(said())",
        "5",
        True,
    ),
    "an attribute of what is in a slot": (
        "class One: __slots__ = ('a',)\nclass b: x = 5\nit = One(); it.a = b",
        "it.a.x = int(said())",
        "5",
        True,
    ),
    "in a method": (
        "class One:\n    def sets(self):\n        self.a = int(said())\nit = One(); it.a = 5",
        "it.sets()",
        "5",
        True,
    ),
    "in a method, first of another one": (
        "class One:\n    def sets(self):\n        self.a = int(said())\nit = One(); it.a = 5",
        "One().sets(); it.sets()",
        "5",
        True,
    ),
    "by a name of the function": ("it = {'a': 5}", "here = it\nhere['a'] = int(said())", "5", True),
    "a name in an imported module": (
        "import sys\nit = 5",
        "import tables\ntables.it = int(said())",
        "5",
        True,
    ),
    "not this time": ("it = 5", "global it\nif it is None:\n    it = said()\nsaid()", "5", False),
    "in the body of a class": ("it = 5", "class here:\n    it = int(said())", "5", False),
    "a constant": ("it = None", "global it; it = None; said()", "5", False),
    "a constant in an item": ("it = {'a': None}", "it['a'] = None; said()", "5", False),
    "it is only read": ("it = {'a': 5}", "here = {}\nhere['a'] = it['a']; said()", "5", False),
    "a module": ("import json as it", "global it\nimport json as it\nsaid()", "5", False),
}


@pytest.mark.parametrize("what", ASSIGNS)
def test_what_a_stage_assigns_counts_whatever_came_out(
    what: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    before, does, says, is_from_file = ASSIGNS[what]
    (root / "said.txt").write_text(says)
    lines = [*before.splitlines(), "def said(): return open('said.txt').read()"]
    lines += ["def asks(): return it", "def does():", textwrap.indent(does, "    ")]
    tables = load("\n".join(lines))
    stage(tables.does)
    assert stage(tables.asks)["files"] == (["said.txt"] if is_from_file else [])


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("value", ["said()", "int(said())", "[said()]", "{'it': said()}"])
def test_a_value_that_lies_where_an_earlier_one_was_is_another_one(
    value: str,
    count: int,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reach, "targets", lambda _: {})
    (root / "said.txt").write_text("7" * 40)
    tables = load(f"""
        def said(): return open('said.txt').read()
        def does(count):
            global it
            for _ in range(count):
                it = {value}
        def asks(): return it
        does(1)
    """)
    stage(lambda: tables.does(count))
    assert stage(tables.asks)["files"] == ["said.txt"]


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_a_text_that_is_too_long_to_be_held_is_told_from_another_one_in_its_place(
    count: int,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_reach, "targets", lambda _: {})
    monkeypatch.setattr(_things, "_MOST_BYTES", 10)
    (root / "said.txt").write_text("7" * 40)
    tables = load("""
        def said(): return open('said.txt').read()
        def does(count):
            global it
            for _ in range(count):
                it = said()
        def asks(): return it
        does(1)
    """)
    (root / "said.txt").write_text("8" * 40)
    stage(lambda: tables.does(count))
    assert stage(tables.asks)["files"] == ["said.txt"]


def test_what_a_later_function_of_the_stage_finds_is_no_state_before_it(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_reach, "targets", lambda _: {})
    lines = "def again(): return text\ndef both(): return use(), again()"
    tables = load(textwrap.dedent(WAYS["a name of the module"]) + lines)
    stage(tables.both)
    assert stage(tables.again)["files"] == ["table.txt"]


def test_what_a_stage_leaves_in_its_own_copy_of_a_module_no_other_one_gets(
    root: pathlib.Path, stage: Finish
) -> None:
    source = textwrap.dedent(WAYS["a name of the module"]) + "def asks(): return text\n"
    file = str(root / "tables.py")
    for _ in range(20):  # a later copy can lie where an earlier one was
        for name, files in (("use", ["table.txt"]), ("asks", [])):
            copy = types.ModuleType("tables")
            copy.__file__ = file
            exec(compile(source, file, "exec"), vars(copy))
            assert stage(getattr(copy, name))["files"] == files


def test_a_copy_leads_to_modules_and_classes_that_stay(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    kept = load("texts = {}\nclass Table:\n    text = None", "kept")
    source = """
        def puts(): kept.texts['a'] = open('table.txt').read()
        def asks(): return kept.texts
        def puts_there(): Table.text = open('own.txt').read()
        def asks_there(): return Table.text
        def asks_nothing(): return 1
        def asks_by_another_name(): return other.texts
        def asks_by_a_list(): return both[0].texts
    """
    names = {"kept": kept, "Table": kept.Table, "other": kept, "both": [kept], "__name__": "tables"}
    copies = [{**names} for _ in range(5)]
    for copy in copies:
        exec(compile(textwrap.dedent(source), str(root / "tables.py"), "exec"), copy)
    stage(copies[0]["puts"])
    for asks in ("asks", "asks_by_another_name", "asks_by_a_list"):
        assert stage(copies[1][asks])["files"] == ["table.txt"]
    stage(copies[2]["puts_there"])
    assert "own.txt" in stage(copies[3]["asks_there"])["files"]
    assert stage(copies[4]["asks_nothing"])["files"] == []


# What a copy of a module holds that is no copy: pickle has only a name for it. And how code uses it.
SHARED = {
    "a cached function": ("table", "table()"),
    "a cached function in a list": ("[table]", "it[0]()"),
    "an object": ("kept", "kept.reads()"),
    "an object in an object": ("Holder(kept)", "it.a.reads()"),
    "the one object of a class": ("Kept.one", "it.reads()"),
}


@pytest.mark.parametrize("case", SHARED)
def test_a_copy_leads_to_a_thing_that_stays(
    case: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        import functools
        @functools.cache
        def table(): return open("table.txt").read()
        class Kept:
            one = text = None
            def reads(self):
                if self.text is None: self.text = open("table.txt").read()
                return self.text
        class Holder:
            def __init__(self, a): self.a = a
        kept = Kept()
        Kept.one = Kept()
    """)
    value, use = SHARED[case]
    it = eval(value, vars(tables))
    source = f"def uses(): return {use}\ndef other(): return 1\n"

    def copy() -> dict[str, object]:
        space = {"__name__": "main", "__file__": str(root / "main.py"), "it": it}
        space |= {"table": tables.table, "kept": tables.kept}
        exec(compile(source, str(root / "main.py"), "exec"), space)
        return space

    copies = [copy() for _ in range(3)]
    assert stage(copies[0]["uses"])["files"] == ["table.txt"]
    assert stage(copies[1]["other"])["files"] == []
    assert stage(copies[2]["uses"])["files"] == ["table.txt"]


# Of the second, no code runs again: only the code that asks for it can be heard.
KEEPS = pytest.mark.parametrize("way", ["a dictionary", "a cached function"])


@KEEPS
@pytest.mark.parametrize("is_error", [False, True])
def test_a_generator_of_an_earlier_stage_goes_on(
    is_error: bool, way: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    lines = """
def asks():
    try: yield 1
    except KeyError: pass
    yield use()
def starts(): return next(it)
it = asks()
"""
    tables = load(textwrap.dedent(WAYS[way]) + lines)
    stage(tables.starts)
    stage(tables.use)
    goes_on = [tables.it].pop
    record = stage(lambda: goes_on().throw(KeyError()) if is_error else next(goes_on()))
    assert record["files"] == ["table.txt"]


@KEEPS
def test_a_thread_of_an_earlier_stage_goes_on(
    way: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    lines = """
import threading
goes, is_over = threading.Event(), threading.Event()
def waits():
    goes.wait()
    use()
    is_over.set()
def starts(): threading.Thread(target=waits, daemon=True).start()
"""
    tables = load(textwrap.dedent(WAYS[way]) + lines)
    stage(tables.starts)
    stage(tables.use)
    goes, is_over = tables.goes, tables.is_over
    assert stage(lambda: (goes.set(), is_over.wait()))["files"] == ["table.txt"]


def test_what_two_threads_do_at_once_counts_for_the_later_stages(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second one runs the same code while the first is still about to ask what that gets at."""
    tables, look_at = load(WAYS["a dictionary"]), _things.Things.look_at
    is_at_it, goes_on = threading.Event(), threading.Event()
    first, second = (threading.Thread(target=tables.use) for _ in range(2))

    def waits(*given: Any) -> Any:
        if threading.current_thread() is first and not is_at_it.is_set():
            is_at_it.set()
            goes_on.wait(10)
        return look_at(*given)

    def work() -> None:
        first.start()
        assert is_at_it.wait(10)
        second.start()
        second.join(0.3)
        goes_on.set()
        first.join()
        second.join()

    monkeypatch.setattr(_things.Things, "look_at", waits)
    assert stage(work)["files"] == ["table.txt"]
    assert stage(tables.use)["files"] == ["table.txt"]


SLOW_WAY = """
import threading
has_read, goes_on, texts = threading.Event(), threading.Event(), {}
def use():
    with open("table.txt") as file:
        text = file.read()
    has_read.set()
    goes_on.wait(10)
    texts["table"] = text
def gives():
    return texts["table"]
"""


@pytest.mark.parametrize("keeps_it", ["after the stage", "in the next", "in the one after"])
def test_what_a_thread_read_in_its_stage_and_keeps_only_later_counts_for_each_later_one(
    keeps_it: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """It reads the file while the stage runs, and works on that for a while. Nobody knows what it
    has by then, so that all that the stage read counts."""
    (root / "own.txt").write_text("of the stage itself")
    tables = load(SLOW_WAY)

    def starts() -> None:
        (root / "own.txt").read_text()
        thread.start()
        assert tables.has_read.wait(10)

    def ends() -> None:
        tables.goes_on.set()
        thread.join()

    thread = threading.Thread(target=tables.use)
    assert stage(starts)["files"] == ["own.txt", "table.txt"]
    if keeps_it == "after the stage":
        ends()
    stage(ends if keeps_it == "in the next" else lambda: None)
    stage(ends if keeps_it == "in the one after" else lambda: None)
    assert [stage(tables.gives)["files"] for _ in range(2)] == [["own.txt", "table.txt"]] * 2


@pytest.mark.parametrize("goes_on", ["it waits for work", "it only waits", "it is over"])
def test_a_thread_that_goes_on_and_can_keep_nothing_leaves_nothing(
    goes_on: str, root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """One of a pool that read something and waits for work, one that did not look at anything, and
    one that ended with its stage."""
    (root / "own.txt").write_text("of the stage itself")
    tables = load("""
        import time
        stops = []
        def reads():
            with open("table.txt") as file:
                return len(file.read())
        def beats():
            while not stops:
                time.sleep(0.01)
    """)
    pool = concurrent.futures.ThreadPoolExecutor(1)
    thread = threading.Thread(target=tables.reads if goes_on == "it is over" else tables.beats)

    def work() -> None:
        (root / "own.txt").read_text()
        if goes_on == "it waits for work":
            assert pool.submit(tables.reads).result(10)
            return
        thread.start()
        if goes_on == "it is over":
            thread.join()

    read = ["own.txt"] if goes_on == "it only waits" else ["own.txt", "table.txt"]
    assert stage(work)["files"] == read
    try:
        assert [stage(lambda: None)["files"] for _ in range(2)] == [[]] * 2
    finally:
        tables.stops.append(1)
        pool.shutdown()


@pytest.mark.parametrize("goes_on_in", ["the first", "neither", "the second"])
def test_what_threads_of_two_stages_do_at_once_counts_for_the_later_stages(
    goes_on_in: str,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """That of the first is still about to ask what the code gets at, as the second runs it."""
    tables, look_at = load(WAYS["a dictionary"]), _things.Things.look_at
    is_at_it, goes_on = threading.Event(), threading.Event()
    first, second = (threading.Thread(target=tables.use) for _ in range(2))

    def waits(*given: Any) -> Any:
        if threading.current_thread() is first and not is_at_it.is_set():
            is_at_it.set()
            goes_on.wait(10)
        return look_at(*given)

    def starts() -> None:
        first.start()
        assert is_at_it.wait(10)
        if goes_on_in == "the first":
            goes_on.set()

    def runs() -> None:
        second.start()
        second.join(0.3)
        goes_on.set()
        first.join()
        second.join()

    monkeypatch.setattr(_things.Things, "look_at", waits)
    monkeypatch.setattr(_reach, "_LONGEST_WAIT", 0.05)
    stage(starts)
    if goes_on_in == "neither":
        goes_on.set()
    stage(runs)
    assert [stage(tables.use)["files"] for _ in range(2)] == [["table.txt"]] * 2


def test_a_stage_begins_while_a_thread_runs_other_code_of_the_project(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other thread runs between two looks at the names for which somebody asked already."""
    tables = load("""
        import threading
        waits_now, goes, is_over = (threading.Event() for _ in range(3))
        def gets_all(): return globals()
        def waits():
            waits_now.set()
            goes.wait()
            gets_all()
            is_over.set()
            return globals()
    """)
    host = """
        import threading
        from incremental_watch import _reach
        class Names(set):
            def __contains__(self, name):
                if threading.current_thread() is not thread and not tables.goes.is_set():
                    tables.goes.set()
                    tables.is_over.wait(0.3)
                return super().__contains__(name)
        class Asked(_reach._Asked):
            def __init__(self, space):
                super().__init__(space)
                self.names = Names()
        thread = threading.Thread(target=tables.waits)
    """
    source = "import tables\n" + textwrap.dedent(host)
    helps = load(source, "helps", str(root / "host" / "helps.py"))
    monkeypatch.setattr(_reach, "_Asked", helps.Asked)
    helps.thread.start()
    assert tables.waits_now.wait(10)
    try:
        assert stage(lambda: None)["missed"] == []
        assert tables.goes.is_set()
    finally:
        tables.goes.set()
        helps.thread.join()


@pytest.fixture
def never_ends() -> Iterator[None]:
    """A thread that is at what the stage gets at, and stays there."""
    turn = _stage._kept._reach._turn
    is_at_it, goes = threading.Event(), threading.Event()

    def stays() -> None:
        with turn:
            is_at_it.set()
            goes.wait()

    thread = threading.Thread(target=stays)
    thread.start()
    assert is_at_it.wait(10)
    yield
    goes.set()
    thread.join()


def test_no_stage_waits_for_good_for_a_thread_that_stays(
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Nobody knows then what it changed, and so it counts for each later one."""
    tables = load(WAYS["a dictionary"])
    monkeypatch.setattr(_reach, "_LONGEST_WAIT", 0.05)
    request.getfixturevalue("never_ends")
    assert stage(tables.use)["files"] == ["table.txt"]
    assert stage(read_own)["files"] == ["own.txt", "table.txt"]


@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
def test_a_fork_does_not_wait_for_a_thread_that_it_has_not(
    stage: Finish, request: pytest.FixtureRequest
) -> None:
    request.getfixturevalue("never_ends")
    ends = list[int]()

    def forks() -> None:
        if not (child := os.fork()):
            os._exit(not _stage._kept._reach._turn.acquire(blocking=False))
        ends.append(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))

    stage(forks)
    assert ends == [0]


def test_a_part_of_an_array_has_what_was_put_into_the_whole(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    pytest.importorskip("numpy")
    tables = load("""
        import array, numpy
        whole = numpy.zeros((4, 4)); part = whole[1:, ::2]
        single = array.array("d", [0.0])
        def fills(): whole.fill(len(open("table.txt").read()))
        def puts(): numpy.frombuffer(single)[:] = len(open("own.txt").read())
        def asks(): return part
        def asks_single(): return single
    """)
    stage(tables.fills)
    assert stage(tables.asks)["files"] == ["table.txt"]
    stage(tables.puts)
    assert "own.txt" in stage(tables.asks_single)["files"]


def test_what_c_code_of_the_project_has_counts_for_each_stage(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    fast = load(WAYS["a dictionary"], "fast", f"{sys.prefix}/lib/fast.py")
    fast.__file__ = str(root / f"fast{importlib.machinery.EXTENSION_SUFFIXES[0]}")
    tables = load("def asks(): return 1")
    stage(lambda: (tables.asks(), fast.use()))
    assert stage(tables.asks)["files"] == ["table.txt"]


def test_a_stage_leaves_on_what_it_got_from_an_earlier_one(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    more = """
        size = None
        def takes():
            global size
            size = len(use())
        def ask(): return size
        def asks_nothing(): return 1
        """
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + textwrap.dedent(more))
    stage(tables.use)
    assert stage(tables.takes)["files"] == ["table.txt"]
    assert stage(tables.asks_nothing)["files"] == []
    assert stage(tables.ask)["files"] == ["table.txt"]


def test_what_a_stage_got_by_a_name_is_left_where_it_sets_a_variable(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SIZE", raising=False)
    more = """
        import os
        def sets(): os.environ["SIZE"] = str(len(use()))
        """
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + textwrap.dedent(more))
    stage(tables.use)
    assert stage(tables.sets)["files"] == ["table.txt"]
    assert stage(ask_for_all)["files"] == ["table.txt"]
    monkeypatch.delenv("SIZE")


def test_a_stage_that_is_a_cached_function_gets_all(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(WAYS["a cached function"])
    assert stage(tables.use)["files"] == ["table.txt"]
    assert stage(tables.use)["files"] == ["table.txt"], "Python runs none of its code again"


def test_the_function_of_a_stage_can_have_been_made_by_another_one(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        def makes():
            texts = []
            def use():
                if not texts: texts.append(open("table.txt").read())
                return texts[0]
            return use
        def asks_nothing(): return 1
        """)
    use = tables.makes()  # and no name leads to it
    assert stage(use)["files"] == ["table.txt"]
    assert stage(tables.asks_nothing)["files"] == []
    assert stage(use)["files"] == ["table.txt"]


def test_a_method_gets_what_the_class_of_its_object_has(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        class Base:
            def use(self):
                if not self.texts: self.texts.append(open("table.txt").read())
                return self.texts[0]
        """)
    other = load("import tables\nclass Table(tables.Base): texts = []\n", "other")
    assert stage(other.Table().use)["files"] == ["table.txt"]
    assert stage(tables.Base.use.__get__(types.SimpleNamespace(texts=[1])))["files"] == []
    assert stage(other.Table().use)["files"] == ["table.txt"]


def test_what_two_stages_left_by_a_name_is_there_for_a_third_one(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    lines = "level = None\ndef sets():\n    global level\n    level = int(use() == 'old')\n"
    kept = load(WAYS["a cached function"], "kept")
    nothing = "def asks_nothing(): return 1\ndef asks_again(): return use()\n"
    tables = load("from kept import use\n" + lines + nothing)
    stage(kept.use)
    stage(tables.sets)
    assert stage(tables.asks_nothing)["files"] == []
    assert stage(tables.asks_again)["files"] == ["table.txt"]


KEPT_IN_TWO = """
import functools
@functools.cache
def table(): return open("table.txt").read()
@functools.cache
def own(): return open("own.txt").read()
sizes = []
def asks_table(): return table()
def asks_own(): return own()
def asks_both(): return own(), table()
def adds(): sizes.append(len(table()))
def asks_sizes(): return sizes
def asks_nothing(): return 1
"""


@pytest.fixture
def both(stage: Finish, load: Callable[..., types.ModuleType]) -> types.ModuleType:
    """One stage left `table` with what is in table.txt, and another one `own` with own.txt."""
    tables = load(KEPT_IN_TWO)
    stage(tables.asks_table)
    assert stage(tables.asks_own)["files"] == ["own.txt"], "it does not name `table`"
    return tables


def test_a_stage_gets_only_what_was_left_where_it_can_get(
    both: types.ModuleType, stage: Finish
) -> None:
    for _ in range(2):
        assert stage(both.asks_table)["files"] == ["table.txt"]
        assert stage(both.asks_own)["files"] == ["own.txt"]
        assert stage(both.asks_nothing)["files"] == []
        assert stage(both.asks_both)["files"] == ["own.txt", "table.txt"]


def test_what_a_stage_took_from_one_place_is_left_at_another_one(
    both: types.ModuleType, stage: Finish
) -> None:
    assert stage(both.adds)["files"] == ["table.txt"]
    assert stage(both.asks_sizes)["files"] == ["table.txt"]
    assert stage(both.asks_own)["files"] == ["own.txt"]


def test_what_a_stage_took_goes_to_all_where_nobody_knows_what_it_left(
    both: types.ModuleType, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """And what it did not take, still only to those who can get at that."""
    monkeypatch.setenv("SIZE", "0")
    exec("import os\ndef sets(): os.environ['SIZE'] = str(len(table()))", vars(both))
    assert stage(both.sets)["files"] == ["table.txt"]
    assert stage(both.asks_nothing)["files"] == ["table.txt"]
    assert stage(both.asks_own)["files"] == ["own.txt", "table.txt"]


def test_what_no_module_shows_is_said_too_where_a_stage_took_something(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(KEPT_IN_TWO)
    stage(tables.asks_table)
    stage(read_own)
    record = stage(tables.asks_table)
    assert record["files"] == ["table.txt"]
    assert record["missed"] == [_stage._LEFT_UNSEEN.format("own.txt")]


@pytest.mark.parametrize("most", ["_MOST_LEFT", "_MOST_PATHS"])
def test_of_many_stages_that_left_something_the_oldest_two_become_one(
    most: str,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_stage, most, 2)
    names = ["one", "two", "three"]
    keeps = """
        import functools
        @functools.cache
        def text(): return open("{}.txt").read()
        def use(): return text()
        """
    modules = [load(keeps.format(name), name) for name in names]
    for name, module in zip(names, modules, strict=True):
        pathlib.Path(f"{name}.txt").write_text(name)
        assert stage(module.use)["files"] == [f"{name}.txt"]
    assert len(_stage._kept.left) == 2
    found = [stage(module.use)["files"] for module in modules]
    assert found[0] == ["one.txt", "two.txt"], "what two left is not told apart any more"
    assert found[2] == ["three.txt"]


def test_two_stages_that_saw_other_names_in_a_directory_are_not_as_one(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Whichever of the two was there first."""
    (root / "notes").mkdir()
    tables = load("""
        import functools, os
        @functools.cache
        def first(): return os.listdir("notes")
        @functools.cache
        def then(): return os.listdir("notes")
        def both(): return first(), then()
        """)
    stage(tables.first)
    (root / "notes/a").touch()
    stage(tables.then)
    assert stage(tables.both)["found_in"] == {"notes": _places.answer_of_names({})}
    os.remove(root / "notes/a")
    now = {"a": "file"}
    assert stage(tables.both)["found_in"] == {"notes": _places.answer_of_names(now)}


@pytest.mark.parametrize("is_other_way", [False, True])
def test_two_stages_that_saw_another_thing_at_a_place(is_other_way: bool) -> None:
    missing, there = _stage.Seen(), _stage.Seen()
    for seen, found, moment in ((missing, _hooks.NOTHING, 5), (there, _hooks.SOMETHING, 7)):
        seen.reads["a"] = seen.links["b"] = None
        seen.got.update({"a": found, "b": found})
        seen.since["a"] = moment
        seen.untold["c"] = 1
    missing.hollow.update({"a", "d"})
    missing.reads["d"] = missing.before_python["e"] = None
    of_both = _stage.Seen()
    for one in (there, missing) if is_other_way else (missing, there):
        of_both.take_over(one)
    assert of_both.hollow == {"d"}, "one of the two read something in `a`"
    assert of_both.got == {"a": _hooks.SOMETHING, "b": _hooks.SOMETHING}
    assert (of_both.since, of_both.untold["c"]) == ({"a": 5}, 2)
    assert of_both.before_python == {"e": None}
    assert missing.got["a"] == _hooks.NOTHING, "and each still says what it saw"


@pytest.mark.parametrize("who", ["nobody", "itself", "another"])
@pytest.mark.parametrize("is_first", [True, False])
def test_a_look_that_does_not_say_what_it_found_can_have_found_something(
    is_first: bool, who: str
) -> None:
    """A program found nothing there. It can be heard first: one that an earlier stage left running."""
    heard, another = _stage.Seen(), _stage.Seen()
    looks = {"itself": heard, "another": another}.get(who)
    if looks is not None and is_first:
        looks.ask("a")
    heard.read_nothing("a")
    if looks is not None and not is_first:
        looks.ask("a")
    both = _stage.Seen()
    for one in (another, heard) if is_first else (heard, another):
        both.take_over(one)
    assert both.found_nothing("a") == (who == "nobody")


def test_what_a_cached_function_has_already_is_no_change(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    lines = "def reads(): return table(), open('own.txt').read()\ndef asks(): return table()\n"
    tables = load("import functools\n@functools.cache\ndef table(): return 1\ntable()\n" + lines)
    stage(tables.reads)
    assert stage(tables.asks)["files"] == []


def test_what_a_stage_only_looked_at_is_not_left(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Also where it names it later than other things of the same module."""
    tables = load("""
        level, table = [1], [2]
        def first(): return level
        def then(): return table
        def reads(): return open("table.txt").read(), first(), then()
        """)
    stage(tables.reads)
    assert stage(tables.then)["files"] == []


def test_a_thing_that_a_stage_only_put_somewhere_is_not_left(
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    one = library("one")
    tables = load("""
        import one
        table, both = [2], []
        def puts(): both.append(one.kept[0]); return open("table.txt").read()
        def asks(): return table
        def asks_both(): return both
        """)
    one.kept.append(tables.table)
    stage(tables.puts)
    assert stage(tables.asks)["files"] == []
    assert stage(tables.asks_both)["files"] == ["table.txt"]


def test_what_a_stage_puts_into_its_own_things_is_not_left(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        class One: pass
        def sets():
            one = One()
            one.text = open("table.txt").read()
        """)
    stage(tables.sets)
    assert not _stage._kept.left


def test_a_stage_gets_what_it_took_out_of_a_library(
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    one = library("one")
    kept = load("texts = []\ndef use(): texts.append(open('table.txt').read())\n", "kept")
    tables = load("""
        import one
        it = None
        def asks_nothing(): return 1
        def asks():
            global it
            it = one.kept[0]
            return it[0]
        """)
    one.kept.append(kept.texts)
    stage(kept.use)
    assert stage(tables.asks_nothing)["files"] == []
    assert stage(tables.asks)["files"] == ["table.txt"]


def test_the_code_of_a_property_runs_only_for_the_stage(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        class Inner: a = 5
        class Table:
            count = 0
            @property
            def inner(self):
                self.count += 1
                return Inner
        it = Table()
        def sets(): it.inner.a = 6
        """)
    stage(tables.sets)
    assert tables.it.count == 1


def test_code_that_a_library_made_of_a_text_is_not_the_project_s(
    stage: Finish,
    load: Callable[..., types.ModuleType],
    library: Callable[[str], types.ModuleType],
) -> None:
    one = library("one")
    exec("def made(): return 1", vars(one))
    tables = load(WAYS["a dictionary"])
    stage(tables.use)
    assert stage(one.made)["files"] == ["table.txt"], "nobody heard any code of the project"


@pytest.mark.parametrize("where", ["as code begins", "at an assignment", "at the end"])
def test_a_fault_of_the_watch_is_none_of_the_stage(
    where: str,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    more = "def sets():\n    global it\n    it = int('5')\ndef asks_nothing(): return 1\n"
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + more)
    stage(tables.use)
    assert stage(tables.asks_nothing)["files"] == []
    look_at = _things.Things.look_at

    def fails(*given: Any) -> Any:
        if where != "at the end" or _stage._kept._reach._tool is None:
            raise ValueError("a fault")
        return look_at(*given)

    where_it_fails: tuple[type, str] = {
        "as code begins": (_reach.Reach, "_note"),
        "at an assignment": (_reach.Reach, "_assigns"),
        "at the end": (_things.Things, "look_at"),
    }[where]
    monkeypatch.setattr(*where_it_fails, fails)
    assert stage(tables.sets)["files"] == ["table.txt"]


def test_a_state_of_too_much_is_like_no_other_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_things, "_MOST", 3)
    space = {"it": [1, 2, 3, 4]}
    assert _things.state(space) != _things.state(space)


def test_a_stage_can_put_something_into_a_module_that_it_imports(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Also by a name that no code of that module has."""
    load("texts = []", "base")
    (root / "late.py").write_text("from base import *\n")
    tables = load("""
        def puts():
            import late
            late.texts.append(open("table.txt").read())
        def asks():
            import late
            return late.texts
        """)
    stage(tables.puts)
    assert "table.txt" in stage(tables.asks)["files"]


def test_what_a_stage_did_before_an_import_is_left_whatever_that_brings(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    load("texts = []", "base")
    (root / "brings.py").write_text("from base import texts\n")
    tables = load("""
        from base import texts
        def puts():
            texts.append(open("table.txt").read())
            import brings
            return brings.texts
        def asks(): return texts
        """)
    stage(tables.puts)
    assert "table.txt" in stage(tables.asks)["files"]


@pytest.mark.parametrize("more", ["", "import comes_later"])
@pytest.mark.parametrize("name", ["made", "was_there"])
def test_where_a_stage_puts_a_module_somewhere_itself_it_leaves_to_all(
    name: str,
    more: str,
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody hears of such a module. `was_there` takes the place of another one."""
    load("", "was_there")
    (root / "comes_later.py").write_text("")
    monkeypatch.delitem(sys.modules, "made", raising=False)
    tables = load(f"""
        import sys, types
        def puts():
            new = types.ModuleType("{name}")
            new.__file__ = "{root}/{name}.py"
            new.text = open("table.txt").read()
            sys.modules["{name}"] = new
            {more}
        def asks_nothing(): return 1
        """)
    stage(tables.puts)
    assert "table.txt" in stage(tables.asks_nothing)["files"]
    sys.modules.pop("comes_later", None)
    monkeypatch.delitem(sys.modules, "made", raising=False)


def test_a_name_that_a_stage_took_away_is_a_change(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        text = "some"
        def use(): return open("table.txt").read() == "old" and globals().pop("text")
        def asks(): return globals().get("text")
        """)
    stage(tables.use)
    assert stage(tables.asks)["files"] == ["table.txt"]


def test_what_is_read_between_two_stages_counts_where_something_was_left_too(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + "def asks_nothing(): return 1\n")
    stage(tables.use)
    watch.before_stages(str(root), str(root / ".scratch"))
    read_own()
    assert stage(tables.asks_nothing)["files"] == ["own.txt"]


def test_what_is_read_after_a_stage_that_failed_counts_for_all(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Nobody heard which code that was, whatever is known of the stage."""
    tables = load("def asks_nothing(): return 1")
    watch.begin(str(root), str(root / ".scratch"))
    tables.asks_nothing()
    watch.pause()
    watch.before_stages(str(root), str(root / ".scratch"))
    read_own()
    assert [stage(tables.asks_nothing)["files"] for _ in range(2)] == [["own.txt"], ["own.txt"]]


def test_what_a_library_keeps_between_two_stages_counts_for_each_later_one(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """Though the stage before asked it too, and it kept nothing then."""
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + "def asks_nothing(): return 1\n")
    library = load(
        """
        text = None
        def looks(): return len(open("own.txt").read())
        def keeps():
            global text
            text = open("own.txt").read()
        """,
        "keeps_lib",
        f"{sys.prefix}/lib/keeps_lib.py",
    )
    stage(lambda: (tables.use(), library.looks()) and None)
    watch.before_stages(str(root), str(root / ".scratch"))
    library.keeps()
    assert [stage(tables.asks_nothing)["files"] for _ in range(2)] == [["own.txt"], ["own.txt"]]


def test_a_class_that_the_host_fills_between_two_stages_has_nothing_of_a_file(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = type("Sent", (), {"level": 1})
    pickles = types.ModuleType("cloudpickle.cloudpickle")
    vars(pickles)["_DYNAMIC_CLASS_TRACKER_BY_ID"] = {"one": sent}
    monkeypatch.setitem(sys.modules, pickles.__name__, pickles)
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + "def asks_nothing(): return 1\n")
    stage(tables.use)
    watch.before_stages(str(root), str(root / ".scratch"))
    read_own()
    vars(type)["__setattr__"](sent, "level", 2)
    assert [stage(tables.asks_nothing)["files"] for _ in range(2)] == [["own.txt"], []]


def test_what_is_used_between_two_stages_again_is_as_the_stage_before_saw_it(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OWN", "")
    tables = load("""
        import os
        def sets(): os.environ["OWN"] = open("own.txt").read()
        def asks_nothing(): return 1
        """)
    first = stage(tables.sets)
    watch.before_stages(str(root), str(root / ".scratch"))
    read_own()
    assert stage(tables.asks_nothing)["as_of"] == {"own.txt": first["began"]}


def test_the_look_at_what_a_stage_assigns_runs_no_property(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load("""
        class Inner: level = 0
        class Table:
            runs, held = [], Inner()
            @property
            def inner(self):
                self.runs.append(1)
                return self.held
        table = Table()
        def use(): table.inner.level = len(open("table.txt").read())
        """)
    stage(tables.use)
    assert tables.table.runs == [1]


def test_what_an_import_put_into_its_own_things_is_not_left_by_the_stage(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    (root / "filled.py").write_text("kept = {}\nkept['a'] = int('5')\n")
    tables = load("""
        def imports():
            import filled
            return open("table.txt").read()
        def asks():
            import filled
            return filled.kept
        """)
    stage(tables.imports)
    assert "table.txt" not in stage(tables.asks)["files"]


def test_where_nobody_can_say_what_code_runs_a_stage_gets_all(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + "def ask(): return 1")
    stage(tables.use)
    with monkeypatch.context() as others:  # they have all tools
        others.setattr(_heard, "_FREE", ())
        others.setattr(_reach, "heard", _heard.Heard())
        assert stage(tables.ask)["files"] == ["table.txt"]
    assert stage(tables.ask)["files"] == ["table.txt"]  # what that one left, nobody can say


@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
def test_what_is_left_by_a_name_is_so_after_the_time_between_two_stages(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """The host's own code runs there, or a module is imported for the next stage."""
    tables = load("text = None\ndef use():\n    global text\n    text = open('table.txt').read()\n")
    other = load("def nothing(): return 1\ndef asks(): return text", "other")
    (root / "settings.py").write_text("from tables import text\n")
    (root / "more.py").write_text("import tables\nlevel = 5\n")
    stage(tables.use)
    for name in ("json", "more", "more"):
        watch.before_stages(str(root), str(root / ".scratch"))
        importlib.import_module(name)
        assert "table.txt" not in stage(other.nothing)["files"]
    watch.before_stages(str(root), str(root / ".scratch"))
    setattr(other, "text", importlib.import_module("settings").text)
    assert stage(other.asks)["files"] == ["table.txt"]


def test_a_time_between_two_stages_in_which_no_code_ran_takes_nothing(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + "def asks_nothing(): return 1\n")
    reach = _stage._kept._reach
    is_of_project = reach._is_of_project
    monkeypatch.setattr(reach, "_is_of_project", lambda f: f != __file__ and is_of_project(f))
    stage(tables.use)
    watch.before_stages(str(root), str(root / ".scratch"))
    assert stage(tables.asks_nothing)["files"] == []
    assert stage(tables.use)["files"] == ["table.txt"]


def test_a_stage_that_forks_gets_all(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    more = """
        import os
        def ask():
            if (child := os.fork()) == 0:
                try:
                    use()
                finally:
                    os._exit(0)
            os.waitpid(child, 0)
        def other(): return 1
        """
    tables = load(textwrap.dedent(WAYS["a dictionary"]) + textwrap.dedent(more))
    age = time.time_ns() - (root / "table.txt").stat().st_ctime_ns
    time.sleep(max(0, 5 * _stage._TICK_NS - age) / 1e9)  # else the fork can have made it
    stage(tables.use)
    assert stage(tables.other)["files"] == []
    assert stage(tables.ask)["files"] == ["table.txt"]


def declares(root: pathlib.Path, work: Work, *files: str) -> watch.Record:
    watch.begin(str(root), str(root / ".scratch"), [str(root / name) for name in files])
    work()
    watch.pause()
    return watch.finish_stage()


def test_a_later_stage_gets_the_moment_at_which_a_look_of_an_earlier_one_was_right(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """The earlier one changed that directory itself."""
    settings = load("is_there = None", "settings")
    (root / "data").mkdir()
    os.utime(root / "data", (1, 1))

    def asks() -> None:
        settings.is_there = os.path.exists("data/maybe")
        pathlib.Path("data/own").touch()

    first = stage(asks)
    assert first["as_of"]["data/maybe"] > first["began"]
    assert stage(lambda: settings.is_there)["as_of"] == first["as_of"]


def test_what_a_stage_declared_counts_for_a_later_one_if_a_module_keeps_it(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    settings = load("words = None", "settings")
    assert declares(root, lambda: None, "own.txt")["files"] == []
    assert stage(ask_for_all)["files"] == []
    # The host read it, and gave the stage what is in there.
    first = declares(root, lambda: setattr(settings, "words", "own"), "own.txt")
    assert first["files"] == []
    later = stage(lambda: settings.words)
    assert (later["files"], later["earlier"]) == (["own.txt"], ["own.txt"])
    assert later["as_of"] == {"own.txt": first["began"]}
    assert declares(root, lambda: None, "own.txt")["files"] == []


def test_the_names_that_an_earlier_stage_had_are_said_too(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    kept = load("names = None", "kept")
    (root / "notes").mkdir()
    (root / "data").mkdir()
    stage(lambda: setattr(kept, "names", os.listdir("notes")))
    for asks, lists in ((lambda: kept.names, ["notes"]), (lambda: None, [])):
        watch.begin(str(root), str(root / ".scratch"), dirs=[str(root / "data")])
        asks()
        (root / "data/own").touch()
        watch.pause()
        assert watch.finish_stage()["own_lists"] == lists
        (root / "data/own").unlink()


def test_the_names_that_an_earlier_stage_had_too_are_said_whatever_this_one_does(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    kept = load("names = None", "kept")
    (root / "data").mkdir()
    stage(lambda: setattr(kept, "names", os.listdir("data")))
    time.sleep(0.05)  # so that nobody changed the directory since the next one began
    for asks, lists in ((lambda: kept.names, ["data"]), (lambda: None, [])):
        watch.begin(str(root), str(root / ".scratch"), dirs=[str(root / "data")])
        asks()
        os.listdir("data")
        (root / "data/own").touch()
        watch.pause()
        assert watch.finish_stage()["own_lists"] == lists
        (root / "data/own").unlink()
        time.sleep(0.05)


@pytest.mark.usefixtures("installed")
def test_a_library_keeps_of_what_was_declared_only_what_it_read(
    root: pathlib.Path, stage: Finish
) -> None:
    library = __import__("reader_lib")
    declares(root, lambda: library.use("table.txt"), "own.txt", "table.txt")
    assert stage(ask_for_all)["files"] == ["table.txt"]


@pytest.mark.usefixtures("installed")
def test_a_library_can_keep_what_it_looked_at_and_nothing_else(stage: Finish) -> None:
    library = __import__("reader_lib")
    stage(lambda: (read_own(), library.use("table.txt")))
    later = stage(ask_for_all)
    assert later["files"] == ["table.txt"]
    assert any("own.txt" in said for said in later["missed"])


def test_a_look_whether_a_file_is_there_does_not_answer_for_its_content(stage: Finish) -> None:
    kept = list[str]()
    stage(lambda: kept.append(read_own()))
    assert stage(lambda: os.path.exists("own.txt"))["missed"] != []
    assert stage(read_own)["missed"] == []


def test_what_was_imported_before_a_stage_is_no_change(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    stage(read_own)
    load("text = 'new'", "between")
    stage(read_own)
    assert stage(ask_for_all)["files"] == []


def test_what_a_stage_changed_without_a_look_is_no_change_for_the_next(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    counter = load("done = []", "counter")
    stage(lambda: counter.done.append(read_own()))
    stage((lambda: open("table.txt").read()))
    assert stage(ask_for_all)["files"] == ["own.txt"]


def test_a_stage_that_failed_can_leave_something_too(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    tables = load(WAYS["a dictionary"])

    def fails(work: Work) -> None:
        work()
        raise RuntimeError

    for work in (read_own, tables.use):
        with pytest.raises(RuntimeError):
            stage(lambda work=work: fails(work))
    assert stage(tables.use)["files"] == ["table.txt"]


def test_where_there_is_too_much_to_compare_it_counts(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_things, "_MOST", 10)
    stage(read_own)
    assert stage(ask_for_all)["files"] == ["own.txt"]


def test_a_module_can_be_of_a_class_of_its_own(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Module(types.ModuleType):
        @property
        def __file__(self) -> str:
            raise RuntimeError("nobody may ask")

    monkeypatch.setitem(sys.modules, "of_its_own", Module("of_its_own"))
    monkeypatch.setitem(sys.modules, "no_module", object())
    tables = load(WAYS["a dictionary"])
    vars(tables)[1] = 23
    tables.cached = functools.lru_cache(lambda: None)
    tables.cached.cache_info = None
    stage(tables.use)
    assert stage(ask_for_all)["files"] == ["table.txt"]


def test_the_code_of_what_a_module_holds_does_not_run(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    source = """
        def fails(self, *given):
            raise RuntimeError("nobody may ask")
        class Mapping(dict):
            values = items = __len__ = __iter__ = fails
        class Proxy:
            __slots__ = ("inner",)
            __class__ = property(fails)
            __getattr__ = __eq__ = __bool__ = fails
        both = Mapping(), Proxy()
        """
    load(source, "strict")
    stage(read_own)
    assert stage(ask_for_all)["files"] == []


def test_the_other_hooks_of_the_process_hear_nothing_of_it(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    heard = list[str]()
    is_on = True
    sys.addaudithook(lambda event, _: heard.append(event) if is_on else None)
    load(WAYS["a dictionary"])
    stage(read_own)
    is_on = False
    assert "open" in heard
    assert "builtins.id" not in heard


def test_only_the_modules_that_a_stage_names_are_gone_through(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = load(WAYS["a dictionary"])
    load(WAYS["a class"], "other_tables")
    done = set[object]()
    look_at = _things.Things.look_at

    def told(things: _things.Things, space: _things.Space, names: Iterable[str]) -> object:
        done.add(space.get("__name__"))
        return look_at(things, space, names)

    monkeypatch.setattr(_things.Things, "look_at", told)
    assert stage(tables.use)["files"] == ["table.txt"]
    assert "tables" in done
    assert "other_tables" not in done


def test_what_only_an_earlier_stage_used_is_said(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEVEL", "1")
    monkeypatch.setenv("OTHER", "1")
    settings = load("variables = {}", "settings")

    def work() -> None:
        settings.variables.update(os.environ)
        os.environ.get("LEVEL")
        os.environ.get("OTHER")
        shutil.which("cat")

    first, second = stage(work), stage(lambda: os.environ.get("OTHER", settings.variables))
    keys = ("earlier_variables", "earlier_searched", "earlier_missed", "earlier_unseen")
    assert [first[key] for key in keys] == [[], [], [], []]
    assert [second[key] for key in keys] == [
        ["LEVEL"],
        ["cat"],
        [_stage._BEFORE_IT.format(said) for said in first["missed"]],
        [],
    ]
    assert len(first["missed"]) == 1


def test_a_large_array_counts_as_changed(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_things, "_MOST_BYTES", 1 << 19)
    load("many = bytearray(1 << 20)", "large")
    stage(lambda: (read_own(), ask_for_all()))
    assert stage(ask_for_all)["files"] == ["own.txt"]


def test_a_copy_of_all_variables_is_said_later_if_a_module_has_it(
    stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    settings = load("import os\nvariables = {}\ndef use(): return dict(os.environ)", "settings")
    assert stage(settings.use)["missed"] != []
    assert stage(ask_for_all)["missed"] == []
    stage(lambda: settings.variables.update(settings.use()))
    assert stage(ask_for_all)["missed"] != []


def at_the_end() -> object:
    with open("own.txt", "a") as file:
        return file.tell()


def in_a_fork() -> object:
    child = os.fork()
    if not child:
        os._exit(os.path.getsize("own.txt"))
    return os.waitpid(child, 0)[1]


NOTICES = {
    "the end of a file": ("missed", at_the_end, _hooks.AT_ITS_END.format("own.txt")),
    "a fork": (
        "unheard",
        in_a_fork,
        _library.UNWATCHED.format("a process that it forked", _library.NO_LIBRARY),
    ),
    "the network": (
        "missed",
        lambda: socket.socket().connect_ex(("127.0.0.1", 1)),
        "it used the network; what came back is not compared",
    ),
}


@pytest.mark.parametrize("used", NOTICES)
def test_what_nobody_could_hear_is_said_later_if_a_module_has_it(
    used: str, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    kind, work, said = NOTICES[used]
    settings = load("answers = []", "settings")
    assert stage(work)[kind] == [said]
    assert stage(ask_for_all)[kind] == []
    stage(lambda: settings.answers.append(work()))
    after = stage(ask_for_all)
    assert after[kind] == [said if kind == "unheard" else _stage._BEFORE_IT.format(said)]
    assert after["earlier_missed"] == after["missed"]


def test_a_function_that_was_replaced_for_an_earlier_stage_alone_is_not_said_later(
    stage: Finish, load: Callable[..., types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    tables = load(WAYS["a dictionary"])
    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", posix.stat)
        assert len(stage(tables.use)["missed"]) == 1
    later = stage(tables.use)
    assert (later["files"], later["missed"], later["earlier_missed"]) == (["table.txt"], [], [])


def test_what_nobody_could_hear_between_two_stages_is_said_later(
    root: pathlib.Path, tmp_path: pathlib.Path, stage: Finish
) -> None:
    stage(ask_for_all)
    watch.before_stages(str(root), str(tmp_path))
    at_the_end()
    said = _stage._BEFORE_IT.format(_hooks.AT_ITS_END.format("own.txt"))
    assert [stage(ask_for_all)["missed"] for _ in range(2)] == [[said], [said]]


def test_a_class_that_came_without_its_module_keeps_what_it_read(root: pathlib.Path) -> None:
    pytest.importorskip("cloudpickle")
    program = """
        import cloudpickle, os, pickle
        import incremental_watch as watch
        class Table:
            text = None
            @classmethod
            def use(cls):
                cls.text = cls.text or open("table.txt").read()
        sent = cloudpickle.dumps(lambda: Table.use()), cloudpickle.dumps(lambda: open("own.txt").read())
        del Table
        cloudpickle.cloudpickle._DYNAMIC_CLASS_TRACKER_BY_CLASS.clear()
        cloudpickle.cloudpickle._DYNAMIC_CLASS_TRACKER_BY_ID.clear()
        watch.install(own=[])
        table, own = map(pickle.loads, sent)
        for work in (own, table, own, table):
            watch.begin(os.getcwd(), "/tmp")
            work()
            print(watch.finish_stage()["files"])
    """
    (root / "main.py").write_text(textwrap.dedent(program))
    done = subprocess.run(
        [sys.executable, "main.py"],
        env={"PYTHONPATH": ":".join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    assert done.stdout.splitlines() == [
        "['own.txt']",
        "['table.txt']",
        "['own.txt', 'table.txt']",
        "['table.txt']",
    ]


def test_each_library_that_looked_can_keep_what_it_found(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    source = "import os\nfound = None\n"
    asks = "def ask(): os.path.exists('maybe.txt')"
    keeps = "def ask():\n    global found\n    found = os.path.exists('maybe.txt')"
    libraries = [
        load(source + text, name, f"{sys.prefix}/lib/{name}.py")
        for name, text in (("asks", asks), ("keeps", keeps))
    ]
    stage(lambda: [library.ask() for library in libraries])
    assert stage(ask_for_all)["links"] == ["maybe.txt"]


def test_what_two_stages_left_is_as_the_first_of_them_saw_it(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    """The second one fails, so nobody asks for its record."""
    keeps = load("texts = []", "keeps")

    def work() -> None:
        keeps.texts.append(open("table.txt").read())

    first = stage(work)
    watch.begin(str(root), str(root / ".scratch"))
    work()
    watch.pause()
    assert stage(ask_for_all)["as_of"] == {"table.txt": first["began"]}


def test_what_a_stage_declared_and_left_is_not_what_a_later_look_finds(
    root: pathlib.Path, stage: Finish, load: Callable[..., types.ModuleType]
) -> None:
    keeps = load("texts = []", "keeps")
    watch.begin(str(root), str(root / ".scratch"), [str(root / "table.txt")])
    keeps.texts.append("what the host read for the stage")
    watch.pause()
    watch.finish_stage()
    os.remove("table.txt")
    record = stage(lambda: os.path.exists("table.txt"))
    assert record["files"] == ["table.txt"] and "table.txt" not in record["got"]


def test_c_code_is_said_once_when_a_later_stage_loaded_more(
    root: pathlib.Path,
    stage: Finish,
    load: Callable[..., types.ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keeps = load("texts = []", "keeps")
    monkeypatch.setattr(_c_code, "COMPILED", (".so",))

    def work(name: str) -> None:
        load("", name, f"/lib/site-packages/{name}.so")
        keeps.texts.append(open("table.txt").read())

    stage(lambda: work("one"))
    (said,) = stage(lambda: work("two"))["unheard"]
    assert said.endswith(": one, two")
