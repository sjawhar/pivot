"""By which ways a later stage of the same process gets what an import or a stage read.

What an import read is in the record of each later stage, for in each process that runs a stage the
module is imported; `unreached` names the modules that asked where the stage's own code gets at none of
them. What a stage read counts by a name of the project's own code, and for each other way the record
says so."""

from __future__ import annotations

import contextlib
import decimal
import importlib
import os
import pathlib
import random
import signal
import socket
import sys
import warnings
import types
from collections.abc import Callable, Iterator
from typing import Any

import pytest

import incremental_watch as watch
from tests.test_watch_kept import Finish, load, read_own, root, stage  # noqa: F401

numpy: Any = None
with contextlib.suppress(ImportError):
    import numpy

LIBRARY = """
import importlib, contextvars, threading
setting, go, done = None, threading.Event(), threading.Event()
registry, handlers, classes = {}, [], {}
var, local = contextvars.ContextVar("var"), threading.local()
def configure(value):
    global setting
    setting = value
def get(): return setting
def registered(name): return registry[name]
def handled(): return [one.text for one in handlers]
def loads(name): return getattr(importlib.import_module(name), "text", 1)
def makes(name): return classes[name].text
def made(): return [one.text for one in Other.__subclasses__()]
def asks_var(): return var.get()
def asks_local(): return local.text
class Base:
    def __init_subclass__(cls): classes[cls.__name__] = cls
class Other: pass
def gives(): return None
"""
READS = "text = open('table.txt').read()\n"
# What is done beside the read as `reads` is imported, and how a later stage asks.
WAYS_OUT = {
    "nothing that the later one asks for": ("", "return 1"),
    "its own name": ("", "import reads; return getattr(reads, 'text', 1)"),
    "it sets a name of a library": ("import lib; lib.setting = text", "return lib.setting"),
    "and a function of that gives it": ("import lib; lib.setting = text", "return lib.get()"),
    "it tells a library": ("import lib; lib.configure(text)", "return lib.get()"),
    "into a dictionary of a library": (
        "import lib; lib.registry['a'] = text",
        "return lib.registered('a')",
    ),
    "an object into a list of a library": (
        "import lib\nclass It: pass\nit = It(); it.text = text; lib.handlers.append(it)",
        "return lib.handled()",
    ),
    "a class that a library is told of": (
        "import lib\nclass Mine(lib.Base): pass\nMine.text = text",
        "return lib.makes('Mine')",
    ),
    "a class that a library finds": (
        "import lib\nclass Mine(lib.Other): pass\nMine.text = text",
        "return lib.made()",
    ),
    "a function in the place of a library's": (
        "import lib\nlib.gives = lambda: text",
        "return lib.gives()",
    ),
    "a context variable of a library": ("import lib; lib.var.set(text)", "return lib.asks_var()"),
    "a value for this thread": ("import lib; lib.local.text = text", "return lib.asks_local()"),
    "a library imports it by its name": ("", "return lib.loads('reads')"),
    "a pickle has it": (
        "global It\nclass It: pass\nIt.text = text",
        "return pickle.loads(b'creads\\nIt\\n.').text",
    ),
    "builtins": ("import builtins; builtins.a_table = text", "return a_table"),
    "a module of Python's own": ("import string; string.a_table = text", "return string.a_table"),
    "a variable": ("import os; os.environ['A_TABLE'] = text", "return os.environ['A_TABLE']"),
    "the seed": ("import random; random.seed(text)", "return random.random()"),
    "how exact decimals are": (
        "import decimal; decimal.getcontext().prec = len(text)",
        "return str(decimal.Decimal(1) / 3)",
    ),
    "a time limit": (
        "import socket; socket.setdefaulttimeout(len(text))",
        "return socket.getdefaulttimeout()",
    ),
    "which warnings are errors": (
        "import warnings; warnings.filterwarnings('ignore', message=text)",
        "return warnings.filters[0][1].pattern",
    ),
    "how numpy prints": (
        "import numpy; numpy.set_printoptions(precision=len(text))",
        "import numpy; return numpy.get_printoptions()['precision']",
    ),
    "the seed of numpy": (
        "import numpy; numpy.random.seed(len(text))",
        "import numpy; return numpy.random.random()",
    ),
    "the C library": (
        "import ctypes; ctypes.CDLL(None).srand(len(text))",
        "return ctypes.CDLL(None).rand()",
    ),
    "a function that the C library has": (
        "import signal; signal.signal(signal.SIGUSR1, lambda *_: text)",
        "return signal.getsignal(signal.SIGUSR1)()",
    ),
    "a list of another module of the project": (
        "import shared; shared.kept.append(text)",
        "import shared; return shared.kept",
    ),
}


# Where the later stage gets at the module by its own code. For all others the record has to say that
# only the import used the file: nobody sees that the stage has it.
REACHED = {
    "its own name",
    "a function in the place of a library's",
    "a function that the C library has",
    "a list of another module of the project",
}
WAYS = [
    pytest.param(way, marks=pytest.mark.skipif("numpy" in way and numpy is None, reason="no numpy"))
    for way in WAYS_OUT
]
USES = "import ctypes, decimal, lib, os, pickle, random, signal, socket, string, warnings\n"


@pytest.fixture(autouse=True)
def as_before(root: pathlib.Path) -> Iterator[None]:  # noqa: F811
    state, exact = random.getstate(), decimal.getcontext().prec
    handler = signal.getsignal(signal.SIGUSR1)
    of_numpy = numpy and (numpy.random.get_state(), numpy.get_printoptions())
    (root / "shared.py").write_text("kept = []\n")
    with warnings.catch_warnings():
        yield
    random.setstate(state)
    if of_numpy:
        numpy.random.set_state(of_numpy[0])
        numpy.set_printoptions(**of_numpy[1])
    signal.signal(signal.SIGUSR1, handler)
    decimal.getcontext().prec = exact
    socket.setdefaulttimeout(None)
    for name in ("reads", "shared"):
        sys.modules.pop(name, None)
    for module in ("builtins", "string"):
        vars(importlib.import_module(module)).pop("a_table", None)
    os.environ.pop("A_TABLE", None)


@pytest.fixture
def lib(load: Callable[..., types.ModuleType]) -> types.ModuleType:  # noqa: F811
    return load(LIBRARY, "lib", f"{sys.prefix}/lib/lib.py")


def _asks(load: Callable[..., types.ModuleType], asks: str) -> types.ModuleType:  # noqa: F811
    return load(f"{USES}def ask():\n    {asks}\n", "later")


@pytest.mark.parametrize("is_between", [False, True])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.usefixtures("lib")
def test_what_an_import_read_counts_for_each_later_stage(
    way: str,
    is_between: bool,
    root: pathlib.Path,  # noqa: F811
    stage: Finish,  # noqa: F811
    load: Callable[..., types.ModuleType],  # noqa: F811
) -> None:
    does, asks = WAYS_OUT[way]
    (root / "reads.py").write_text(READS + does + "\n")
    first, later = load("def use():\n    import reads\n", "first"), _asks(load, asks)
    if is_between:
        watch.before_stages(str(root), str(root / ".scratch"))
        first.use()
        stage(read_own)
    else:
        stage(first.use)
    assert "own.txt" not in stage(read_own)["earlier"]
    record = stage(later.ask)
    assert "table.txt" in record["files"]
    assert record["unreached"] == ({} if way in REACHED else {"table.txt": ["reads"]})


@pytest.mark.parametrize("is_global", [False, True])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.usefixtures("lib")
def test_what_a_stage_read_counts_for_a_later_one_or_that_one_says_so(
    way: str,
    is_global: bool,
    stage: Finish,  # noqa: F811
    load: Callable[..., types.ModuleType],  # noqa: F811
) -> None:
    does, asks = WAYS_OUT[way]
    lines = [*(["global text"] if is_global else []), "global It", *(READS + does).splitlines()]
    text = "\n".join(f"    {line}" for line in lines)
    reads, later = load(f"{USES}def use():\n{text}\n", "reads"), _asks(load, asks)
    stage(reads.use)
    record = stage(lambda: getattr(later, "ask")())
    assert "table.txt" in record["files"] or any("table.txt" in one for one in record["missed"])


LATE = """
import threading, lib
def late():
    lib.go.wait()
    lib.setting = open("table.txt").read()
    lib.done.set()
threading.Thread(target=late, daemon=True).start()
"""


@pytest.mark.parametrize("when", ["after the import", "in the next stage", "between two stages"])
def test_what_a_thread_that_an_import_started_reads_later_counts_for_each_later_stage(
    when: str,
    lib: types.ModuleType,
    root: pathlib.Path,  # noqa: F811
    stage: Finish,  # noqa: F811
    load: Callable[..., types.ModuleType],  # noqa: F811
) -> None:
    (root / "reads.py").write_text(LATE)
    first = load("def use():\n    import reads\n", "first")
    later = _asks(load, "return lib.setting")

    def goes() -> None:
        lib.go.set()
        assert lib.done.wait(10)

    if when == "after the import":
        stage(lambda: (first.use(), goes()))
    else:
        stage(first.use)
        if when == "in the next stage":
            stage(goes)
        else:
            watch.before_stages(str(root), str(root / ".scratch"))
            goes()
            stage(read_own)
    for _ in range(2):
        assert "table.txt" in stage(later.ask)["files"]


@pytest.mark.usefixtures("lib")
def test_what_a_thread_of_a_stage_reads_is_the_stage_s(
    stage: Finish,  # noqa: F811
    load: Callable[..., types.ModuleType],  # noqa: F811
) -> None:
    threads = load(
        """
        import concurrent.futures, pathlib
        def use():
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                return len(pool.submit(pathlib.Path("table.txt").read_text).result())
        """,
        "threads",
    )
    assert stage(threads.use)["files"] == ["table.txt"]
    assert stage(_asks(load, "return 1").ask)["files"] == []


@pytest.mark.usefixtures("lib")
def test_what_an_import_got_of_an_earlier_stage_counts_for_each_later_stage(
    root: pathlib.Path,  # noqa: F811
    stage: Finish,  # noqa: F811
    load: Callable[..., types.ModuleType],  # noqa: F811
) -> None:
    keeps = load(
        "text = None\ndef use():\n    global text\n    text = open('table.txt').read()", "keeps"
    )
    (root / "reads.py").write_text("import keeps, lib\nlib.setting = keeps.text\n")
    first = load("def use():\n    import reads\n", "first")
    stage(keeps.use)
    assert stage(_asks(load, "return 1").ask)["files"] == []
    stage(first.use)
    assert "table.txt" in stage(_asks(load, "return lib.setting").ask)["files"]
