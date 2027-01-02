"""What a cached function of a library keeps counts for a later stage where the function looked at
the file itself, also where it had another thread make the look for it, or got what another thread
read."""

from __future__ import annotations

import pathlib
import sys
import textwrap
import threading
import time
import types
from collections.abc import Callable, Iterator

import pytest

import incremental_watch as watch
from incremental_watch import _c_code, _hooks, _kept, _stage

type Work = Callable[[], object]
type Finish = Callable[[Work], watch.Record]


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    made = tmp_path / "project"
    made.mkdir()
    (made / "table.txt").write_text("old")
    monkeypatch.chdir(made)
    monkeypatch.syspath_prepend(made)
    return made


@pytest.fixture
def stage(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Finish]:
    """As `test_watch_kept.py` has it."""
    monkeypatch.setattr(_c_code, "_looked_at", {*sys.modules})
    monkeypatch.setattr(_c_code, "_owners", {})
    monkeypatch.setattr(_stage, "_earlier", _stage.Seen())
    monkeypatch.setattr(_stage, "_ended", (), raising=False)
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


def library(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: str) -> types.ModuleType:
    """A module of a library, as `test_watch_kept.py` loads one."""
    module = types.ModuleType("triage_b_tables")
    module.__file__ = f"{sys.prefix}/lib/triage_b_tables.py"
    monkeypatch.setitem(sys.modules, "triage_b_tables", module)
    exec(compile(textwrap.dedent(source), module.__file__, "exec"), vars(module))
    return module


def ask_for_all() -> object:
    """With these it can get at all that each module has."""
    return sys.modules, vars


def inside(thread: threading.Thread, name: str) -> None:
    """Until the thread runs the function of this name."""
    for _ in range(10_000):
        frame = sys._current_frames().get(thread.ident or 0)
        while frame is not None and frame.f_code.co_name != name:
            frame = frame.f_back
        if frame is not None:
            return
        time.sleep(0.001)
    raise AssertionError(f"the thread never ran {name}")


TABLES = """
    import concurrent.futures, functools, pathlib, threading, time
    box = []
    def _read(path, into):
        into.append(open(path).read())
    def keep(path):
        reader = threading.Thread(target=_read, args=(path, box))
        reader.start()
        reader.join()
    def hand(path):
        _read(path, box)
    @functools.lru_cache
    def text(path, by):
        into = []
        if by == "itself":
            _read(path, into)
        elif by == "another thread":
            reader = threading.Thread(target=_read, args=(path, into))
            reader.start()
            reader.join()
        elif by == "a pool of Python's":
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                into.append(pool.submit(pathlib.Path(path).read_text).result())
        else:  # what another one read for it, before it or while it runs
            while not box:
                time.sleep(0.001)
            into.append(box.pop())
        return into[0]
    """


# In one thread, a cached answer whose call made no look counts as one for what the call was given.
# Where such an answer counted as a read of unknown files instead, Matplotlib alone leaves seven of
# them in the first stage that draws, and each later stage of the process would start in each run.
ONE_THREAD_GAP = pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="row 392's form: the look lay in another call of the same thread",
)


@pytest.mark.parametrize(
    "by",
    [
        "itself",
        "another thread",
        "a pool of Python's",
        "a thread before it",
        "the stage's thread while it runs in another one",
        pytest.param("the stage's thread before it", marks=ONE_THREAD_GAP),
    ],
)
def test_triage_b_what_a_cached_function_of_a_library_read_counts_for_a_later_stage(
    by: str, root: pathlib.Path, stage: Finish, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first stage calls the cached `text`, which reads table.txt, by itself or by a thread that it
    starts and waits for. The second stage can get the text from the cache without a look: table.txt
    counts for it (`earlier`). Else a host keeps the second stage where table.txt changed. `text` can
    also take what a thread read for it before it was called, or what the stage's own thread reads
    before it or while it runs in another thread, from a list that is empty again as it ends."""
    tables = library(root, monkeypatch, TABLES)

    def work() -> object:
        if by == "a thread before it":
            tables.keep("table.txt")
        elif by == "the stage's thread before it":
            tables.hand("table.txt")
        elif by == "the stage's thread while it runs in another one":
            got: list[str] = []
            caller = threading.Thread(target=lambda: got.append(tables.text("table.txt", by)))
            caller.start()
            inside(caller, "text")
            tables.hand("table.txt")
            caller.join()
            return got[0]
        return tables.text("table.txt", by)

    first = stage(work)
    assert first["files"] == ["table.txt"], first
    later = stage(ask_for_all)
    assert tables.text("table.txt", by) == "old"
    assert later["earlier"] == ["table.txt"], (
        f"WRONG KEEP: {by}: the cached text of table.txt is in the library for the later stage, and its record"
        f" does not name table.txt (earlier {later['earlier']}): a host keeps it where table.txt changed"
    )
