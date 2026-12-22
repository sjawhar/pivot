"""The processes the interpreter that confirms where a worker imports each module starts
(`import_origin.report_worker_origins`, started by `loaded_source._confirm`, through
`origin_processes`): each package is imported in a forked copy or a new interpreter of its own,
in a process group of its own; how that process ends (abnormally, past its deadline, left no
time, unable to start, interrupted as it starts) decides only its own package's names; the
environment it starts in; and the relay of its asks for an object's bytes to Pivot, through the
confirming interpreter, which holds no deadline and no later ask up. A prediction's answer is
compared with the run's."""

import ast
import contextlib
import errno
import importlib.machinery
import io
import itertools
import os
import pathlib
import pkgutil
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, cast

import pytest
import xxhash

from pivot import (
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot.storage import cache, run_writes
from tests import test_import_origin as origins

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# Appended to the startup file: the pid of the process its startup ran in, which a forked copy
# of that process does not share.
_STARTUP_MARK = """
STARTED = os.getpid()
"""

# Appended to the startup file after the mark: a thread left waiting on a lock it never gets.
_STARTUP_THREAD = """
import threading

_held = threading.Lock()
_held.acquire()
threading.Thread(target=_held.acquire, daemon=True).start()
"""

# Appended to the startup file after the mark: a process whose threads cannot be listed, as where
# the system has no `/proc/self/task`.
_STARTUP_NO_TASKS = """
_listdir = os.listdir


def _no_tasks(path="."):
    if path == "/proc/self/task":
        raise FileNotFoundError(2, "No such file or directory", path)
    return _listdir(path)


os.listdir = _no_tasks
"""


@pytest.mark.parametrize(
    ("startup", "path"),
    [
        pytest.param("", "copy", id="one-thread-forks-a-copy"),
        pytest.param(_STARTUP_THREAD, "started", id="a-startup-thread-starts-a-new-interpreter"),
        pytest.param(
            _STARTUP_NO_TASKS, "started", id="threads-it-cannot-count-start-a-new-interpreter"
        ),
    ],
)
def test_a_package_is_confirmed_apart_whatever_threads_its_interpreter_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, startup: str, path: str
) -> None:
    """`vr_ta`'s `__init__` starts a thread and marks whether it runs in a copy forked after
    startup (`copy`) or in a process whose own startup ran (`started`). Asked `vr_ta.x` before
    `vr_tb.m`, each name gets the answer it gets asked alone. With one thread after startup,
    `vr_ta` is imported in a forked copy; with a thread startup left running, a fork could copy a
    lock that thread holds, so `vr_ta` is imported in a new interpreter instead, as where the
    interpreter cannot count its threads."""
    root = tmp_path.resolve()
    mark = root / "mark"
    origins._helper_tree(
        root,
        {
            "library/vr_ta/__init__.py": (
                "import os\nimport sitecustomize\nimport threading\n\n"
                + "threading.Thread(target=threading.Event().wait, daemon=True).start()\n"
                + f"with open({str(mark)!r}, 'w') as marked:\n"
                + "    marked.write('copy' if sitecustomize.STARTED != os.getpid() else 'started')\n"
            ),
            "library/vr_ta/x.py": "VALUE = 1\n",
            "library/vr_tb/__init__.py": "",
            "library/vr_tb/m.py": "VALUE = 1\n",
        },
        monkeypatch,
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup_file:
        startup_file.write(_STARTUP_MARK + startup)

    both = origins._helper_confirmed(["vr_ta.x", "vr_tb.m"])
    marked = mark.read_text()
    alone = {name: origins._helper_confirmed([name])[name] for name in ("vr_ta.x", "vr_tb.m")}

    assert marked == path
    assert (
        both
        == alone
        == {
            "vr_ta.x": ("file", str(root / "library" / "vr_ta" / "x.py")),
            "vr_tb.m": ("file", str(root / "library" / "vr_tb" / "m.py")),
        }
    )


# The names a confirming interpreter is asked, `vr_od.x` among them alone, first or last.
_POSITIONS = {"alone": ["vr_od.x"], "first": ["vr_od.x", "vr_oz.m"], "last": ["vr_oa.m", "vr_od.x"]}


def _helper_positions(
    root: pathlib.Path, init: str, path: str, monkeypatch: pytest.MonkeyPatch
) -> dict[str, import_origin.Origin]:
    """The tree of `test_import_origin._helper_tree` with packages `vr_oa` and `vr_oz`, plain,
    and `vr_od`, whose `__init__` is `init`; where `path` is `new-interpreter`, a thread startup
    leaves running has every package imported in a new interpreter. The file each module of
    `_POSITIONS` is."""
    files = {f"library/{package}/__init__.py": "" for package in ("vr_oa", "vr_oz")}
    files["library/vr_od/__init__.py"] = init
    for name in ("vr_oa.m", "vr_od.x", "vr_oz.m"):
        files["library/" + name.replace(".", "/") + ".py"] = "VALUE = 1\n"
    origins._helper_tree(root, files, monkeypatch)
    if path == "new-interpreter":
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(_STARTUP_THREAD)
    library = root / "library"
    return {
        name: ("file", str(library / (name.replace(".", "/") + ".py")))
        for name in ("vr_oa.m", "vr_od.x", "vr_oz.m")
    }


def _helper_predicted(root: pathlib.Path) -> view_finder.OverlayRecords:
    """The records of a prediction of the tree of `_helper_positions` whose earlier writes
    restore `vr_oa/__init__.py` from an object only the run's download publishes, so that Pivot
    hands the confirming interpreter its pipes and each package's process asks through it."""
    return origins._helper_restored(
        root, {root / "library" / "vr_oa" / "__init__.py": lambda: None}
    )


def _helper_alike(
    run: dict[str, import_origin.Origin | None], prediction: dict[str, import_origin.Origin | None]
) -> None:
    """Assert that the prediction gives each name what the run gives it, the time a name's
    import was left aside where that time ran out before the report was due."""
    left = "Pivot ended this package's import, unfinished after "
    assert {
        name: origin[:1] if origin is not None and origin[1].startswith(left) else origin
        for name, origin in prediction.items()
    } == {
        name: origin[:1] if origin is not None and origin[1].startswith(left) else origin
        for name, origin in run.items()
    }


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
@pytest.mark.parametrize("position", list(_POSITIONS))
@pytest.mark.parametrize(
    ("init", "ended"),
    [
        pytest.param("import sys\nsys.exit(3)\n", "SystemExit: 3", id="exits-3"),
        pytest.param("import sys\nsys.exit(0)\n", "SystemExit: 0", id="exits-0"),
        pytest.param(
            "import threading\nthreading.Thread(target=threading.Event().wait).start()\n",
            None,
            id="leaves-a-thread",
        ),
    ],
)
def test_a_package_whose_import_ends_abnormally_decides_only_its_own_names(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    init: str,
    ended: str | None,
    position: str,
    path: str,
) -> None:
    """`vr_od`'s `__init__` calls `sys.exit(3)` or `sys.exit(0)`, or leaves a thread running that
    never ends. Asked alone, first or last, in a forked copy or a new interpreter, `vr_od.x` gets
    one origin: unknown, naming the `SystemExit` a worker's import raises; or, for the thread,
    its file, as a worker's import succeeds. The other names get their files, and the
    confirmation stands."""
    files = _helper_positions(tmp_path.resolve(), init, path, monkeypatch)
    names = _POSITIONS[position]

    confirmed = origins._helper_confirmed(names)

    assert confirmed == {
        name: ("unknown", ended) if name == "vr_od.x" and ended is not None else files[name]
        for name in names
    }


# `vr_od`'s `__init__`: it starts a process, writes that process's id to `mark`, then waits forever
# where `waits` is set.
_STARTING_INIT = """\
import subprocess
import sys
import time

started = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
with open({mark!r}, "w") as marked:
    marked.write(str(started.pid))
if {waits!r}:
    time.sleep(3600)
"""


def _helper_running(pid: int) -> bool:
    """Whether process `pid` runs: it stands, and has not ended waiting to be reaped."""
    try:
        status = pathlib.Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return status.rpartition(")")[2].split()[0] not in ("Z", "X")


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
@pytest.mark.parametrize("position", list(_POSITIONS))
@pytest.mark.parametrize("waits", [True, False], ids=["then-waits-forever", "then-returns"])
def test_a_process_a_packages_import_starts_ends_with_its_answer_or_deadline(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    waits: bool,
    position: str,
    path: str,
) -> None:
    """`vr_od`'s `__init__` starts a process that runs for an hour, then waits forever or
    returns. Each package's import runs in a process group of its own, which is killed once its
    answer is in, or at its deadline (3 s here), long before Pivot's timeout of the confirming
    interpreter: the process the import started does not outlive the confirmation. `vr_od.x` is
    its file where the import returned, else unanswered, as one Pivot ended; the other names get
    their files, in the run and a prediction alike."""
    root = tmp_path.resolve()
    mark = root / "mark"
    files = _helper_positions(
        root, _STARTING_INIT.format(mark=str(mark), waits=waits), path, monkeypatch
    )
    monkeypatch.setattr(import_origin, "GROUP_S", 3.0)
    names = _POSITIONS[position]

    started = time.monotonic()
    confirmed = origins._helper_confirmed(names)
    elapsed = time.monotonic() - started
    run_started = int(mark.read_text())
    predicted = origins._helper_confirmed(names, _helper_predicted(root))

    assert predicted == confirmed
    origin = confirmed.pop("vr_od.x")
    if waits:
        assert origin is not None and origin[0] == "unanswered", origin
        assert "Pivot ended this package's import" in origin[1], origin
    else:
        assert origin == files["vr_od.x"]
    assert confirmed == {name: files[name] for name in names if name != "vr_od.x"}
    assert elapsed < view_finder.CHILD_TIMEOUT_S
    assert not _helper_running(run_started)
    assert not _helper_running(int(mark.read_text()))


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_package_leaving_a_thread_is_confirmed_alike_by_a_later_check_asking_it_last(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """The session's first check asks `vr_od.x` beside `vr_oz.m`, which sorts after it; a later
    check, after a write of the run, asks `vr_od.x` alone, as the only name its cache misses.
    `vr_od`'s import leaves a thread running that never ends: both checks give `vr_od.x` its
    file, and the later one does not wait for that thread."""
    root = tmp_path.resolve()
    files = _helper_positions(
        root,
        "import threading\nthreading.Thread(target=threading.Event().wait).start()\n",
        path,
        monkeypatch,
    )
    nothing = view_finder.OverlayRecords({}, (), None)

    first, first_failure = loaded_source._confirm(["vr_od.x", "vr_oz.m"], nothing, None)
    run_writes.disk_written([str(root / "written")])
    started = time.monotonic()
    later, later_failure = loaded_source._confirm(["vr_od.x"], nothing, None)
    elapsed = time.monotonic() - started

    assert (first_failure, later_failure) == (None, None)
    assert first == {name: (files[name], False) for name in ("vr_od.x", "vr_oz.m")}
    assert later == {"vr_od.x": (files["vr_od.x"], False)}
    assert elapsed < view_finder.CHILD_TIMEOUT_S


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_package_whose_import_gave_no_report_is_asked_again_once_fixed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """`vr_od`'s `__init__` ends its process with `os._exit(3)`, so its import gives no report
    and `vr_od.x` is unanswered. Nothing that import read is known, so no change of its files
    could end that answer's reuse: it is not kept. Once `__init__` is fixed, the next check asks
    again and gives `vr_od.x` its file."""
    root = tmp_path.resolve()
    files = _helper_positions(root, _NO_REPORT, path, monkeypatch)
    nothing = view_finder.OverlayRecords({}, (), None)

    first, first_failure = loaded_source._confirm(["vr_od.x"], nothing, None)
    (root / "library" / "vr_od" / "__init__.py").write_text("")
    later, later_failure = loaded_source._confirm(["vr_od.x"], nothing, None)

    assert (first_failure, later_failure) == (None, None)
    origin, _at_start = first["vr_od.x"]
    assert origin is not None and origin[0] == "unanswered", origin
    assert "ended with no report (exit 3)" in origin[1], origin
    assert later == {"vr_od.x": (files["vr_od.x"], False)}


# `vr_od`'s `__init__`: it ends its process with no report.
_NO_REPORT = "import os\nos._exit(3)\n"


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
@pytest.mark.parametrize(
    "names",
    [["vr_oz.m"], ["vr_oz.m", "vr_od.x"], ["vr_od.x", "vr_oz.m"]],
    ids=["alone", "first", "last"],
)
def test_a_restored_file_read_after_a_package_gave_no_report_is_read_as_the_run_reads_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, names: list[str], path: str
) -> None:
    """A prediction's earlier writes restore `vr_oz/__init__.py` from an object only the run's
    download publishes, whose bytes the confirming interpreter asks Pivot for. `vr_od`'s import
    ends its process with no report. Asked alone, first or after `vr_od.x`, `vr_oz.m` is its file
    in that prediction as in the run, which reads that file from the disk: a process that ends
    leaves the asks of the later packages working."""
    root = tmp_path.resolve()
    files = _helper_positions(root, _NO_REPORT, path, monkeypatch)
    predicted = origins._helper_restored(
        root, {root / "library" / "vr_oz" / "__init__.py": lambda: None}
    )

    run, run_failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)
    prediction, failure = loaded_source._confirm(names, predicted, None)

    assert (run_failure, failure) == (None, None)
    assert prediction["vr_oz.m"] == run["vr_oz.m"] == (files["vr_oz.m"], False)


# `vr_od`'s `__init__`: it writes its process's id to `mark`, imports `vr_od.x`, and ends its
# process with no report 0.5 s in.
_ENDS_MID_ASK = """\
import os
import threading

with open({mark!r}, "w") as marked:
    marked.write(str(os.getpid()))
threading.Timer(0.5, os._exit, (3,)).start()
from vr_od import x
"""


@pytest.mark.parametrize(
    ("path", "kind"), [("copy", "forked copy"), ("new-interpreter", "new interpreter")]
)
def test_a_package_that_ends_mid_ask_leaves_a_later_packages_ask_answered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str, kind: str
) -> None:
    """A prediction's earlier writes restore `vr_od/x.py`, whose bytes Pivot gives 1.5 s after it
    is asked, and `vr_oz/__init__.py`, whose bytes it gives at once, each from an object only the
    run's download publishes; each writes its own name to `written`. `vr_od`'s import asks for
    `vr_od/x.py` and ends its process before the answer comes. `vr_oz.m`, asked after `vr_od.x`,
    is its file in that prediction as in the run, which reads both files from the disk, and
    `vr_oz`'s import ran its own file: the ask of the ended process is ended, its answer dropped,
    and `vr_oz`'s ask answered after it; no process of `vr_od`'s is left running."""
    root = tmp_path.resolve()
    mark = root / "mark"
    written = root / "written"
    files = _helper_positions(root, _ENDS_MID_ASK.format(mark=str(mark)), path, monkeypatch)
    library = root / "library"
    for name, file in (
        ("x", library / "vr_od" / "x.py"),
        ("oz", library / "vr_oz" / "__init__.py"),
    ):
        file.write_text(f"with open({str(written)!r}, 'w') as named:\n    named.write({name!r})\n")
    predicted = origins._helper_restored(
        root,
        {
            library / "vr_od" / "x.py": lambda: time.sleep(1.5),
            library / "vr_oz" / "__init__.py": lambda: None,
        },
    )
    names = ["vr_od.x", "vr_oz.m"]

    run, run_failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)
    written.unlink()
    prediction, failure = loaded_source._confirm(names, predicted, None)
    left = int(mark.read_text())

    assert (run_failure, failure) == (None, None)
    assert prediction["vr_oz.m"] == run["vr_oz.m"] == (files["vr_oz.m"], False)
    assert written.read_text() == "oz"
    assert prediction["vr_od.x"] == (
        ("unanswered", f"the {kind} that imported this package ended with no report (exit 3)"),
        False,
    )
    assert not _helper_running(left)


def _helper_until(marker: pathlib.Path, at_most_s: float) -> "Callable[[], None]":
    """A wait that returns once `marker` exists, or after `at_most_s`."""

    def wait() -> None:
        ends = time.monotonic() + at_most_s
        while not marker.exists() and time.monotonic() < ends:
            time.sleep(0.05)

    return wait


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_an_answer_slow_to_come_holds_up_no_later_packages_ask(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A prediction's earlier writes restore `vr_od/x.py` and `vr_oz/__init__.py`, each from an
    object only the run's download publishes: Pivot gives `vr_oz/__init__.py`'s bytes at once,
    and `vr_od/x.py`'s once `vr_oz`'s import ran, or after 9 s. `vr_od`'s import writes its
    process's id to `mark`, asks for its bytes and is ended at its deadline, 3 s; Pivot gives the
    confirming interpreter 18 s, so its report is due 8 s after Pivot starts it. `vr_oz.m`,
    asked after `vr_od.x`, is its file in that prediction as in the run: the ended import's ask
    is ended and Pivot reads each object apart, so `vr_oz`'s own ask is answered within its own
    deadline while `vr_od/x.py`'s read goes on, the report comes before Pivot's timeout, and
    `vr_od`'s process is gone."""
    root = tmp_path.resolve()
    marker = root / "marker"
    mark = root / "mark"
    init = (
        f"import os\nwith open({str(mark)!r}, 'w') as marked:\n    marked.write(str(os.getpid()))\n"
    )
    files = _helper_positions(root, init + "from vr_od import x\n", path, monkeypatch)
    library = root / "library"
    (library / "vr_oz" / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    predicted = origins._helper_restored(
        root,
        {
            library / "vr_od" / "x.py": _helper_until(marker, 9.0),
            library / "vr_oz" / "__init__.py": lambda: None,
        },
    )
    monkeypatch.setattr(import_origin, "GROUP_S", 3.0)
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 18)
    names = ["vr_od.x", "vr_oz.m"]

    run, run_failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)
    marker.unlink()
    started = time.monotonic()
    prediction, failure = loaded_source._confirm(names, predicted, None)
    elapsed = time.monotonic() - started

    assert (run_failure, failure) == (None, None)
    assert prediction["vr_oz.m"] == run["vr_oz.m"] == (files["vr_oz.m"], False)
    origin = prediction["vr_od.x"][0]
    assert origin is not None and origin[0] == "unanswered", origin
    assert origin[1].startswith("Pivot ended this package's import"), origin
    assert elapsed < view_finder.CHILD_TIMEOUT_S
    assert not _helper_running(int(mark.read_text()))


# Appended to the startup file: in the first interpreter to start, the confirming one, a thread
# that is no daemon waits until `vr_od`'s import wrote `mark` and has asked for `vr_od/x.py`,
# then imports `vr_st` and writes the value it holds to `asked`.
_STARTUP_LATE_ASK = """
import threading


def _late_ask():
    import importlib
    import time

    while not os.path.exists({mark!r}):
        time.sleep(0.02)
    time.sleep(0.2)
    module = importlib.import_module("vr_st")
    with open({asked!r}, "w") as asked:
        asked.write(module.VALUE)


try:
    os.close(os.open({claim!r}, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
except FileExistsError:
    pass
else:
    threading.Thread(target=_late_ask).start()
"""


def test_a_startup_thread_asking_behind_the_last_packages_ended_ask_gets_its_own_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prediction's earlier writes restore `vr_od/x.py`, whose bytes Pivot gives 1.5 s after it
    is asked, and `vr_st.py`, whose bytes it gives at once, each from an object only the run's
    download publishes. `vr_od`, the last package asked (in a new interpreter, as a startup
    thread runs), asks for `vr_od/x.py` and ends its process before the answer comes; meanwhile
    a startup thread of the confirming interpreter that is no daemon imports `vr_st`, its ask
    waiting behind `vr_od`'s. Once the imports end, the confirming interpreter reads the ended
    ask's answer, so the thread gets `vr_st`'s own bytes, the interpreter ends and its report is
    kept, in that prediction as in the run."""
    root = tmp_path.resolve()
    mark, asked, claim = root / "mark", root / "asked", root / "claim"
    _helper_positions(root, _ENDS_MID_ASK.format(mark=str(mark)), "new-interpreter", monkeypatch)
    library = root / "library"
    (library / "vr_st.py").write_text("VALUE = 'st'\n")
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_LATE_ASK.format(mark=str(mark), asked=str(asked), claim=str(claim)))
    predicted = origins._helper_restored(
        root,
        {library / "vr_od" / "x.py": lambda: time.sleep(1.5), library / "vr_st.py": lambda: None},
    )
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 20)

    run, run_failure = loaded_source._confirm(
        ["vr_od.x"], view_finder.OverlayRecords({}, (), None), None
    )
    in_run = asked.read_text()
    for made in (mark, asked, claim):
        made.unlink()
    started = time.monotonic()
    prediction, failure = loaded_source._confirm(["vr_od.x"], predicted, None)
    elapsed = time.monotonic() - started

    assert (run_failure, failure) == (None, None)
    assert (in_run, asked.read_text()) == ("st", "st")
    assert prediction["vr_od.x"] == (
        (
            "unanswered",
            "the new interpreter that imported this package ended with no report (exit 3)",
        ),
        False,
    )
    assert run["vr_od.x"][0] is not None
    assert elapsed < 15, elapsed


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_large_restored_file_is_read_whole_through_the_confirming_interpreter(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A prediction's earlier writes restore `vr_od/x.py`, 300 KiB, more than a pipe holds, from
    an object only the run's download publishes: the confirming interpreter passes Pivot's answer
    on to `vr_od`'s process as that process takes it, so its import reads the whole file, in
    that prediction as in the run."""
    root = tmp_path.resolve()
    mark = root / "mark"
    init = f"from vr_od import x\nwith open({str(mark)!r}, 'w') as marked:\n"
    files = _helper_positions(
        root, init + "    marked.write(str(len(x.DATA)))\n", path, monkeypatch
    )
    library = root / "library"
    (library / "vr_od" / "x.py").write_text(f"DATA = {'a' * 300 * 1024!r}\n")
    predicted = origins._helper_restored(root, {library / "vr_od" / "x.py": lambda: None})

    run = origins._helper_confirmed(["vr_od.x"])
    in_run = mark.read_text()
    mark.unlink()
    prediction = origins._helper_confirmed(["vr_od.x"], predicted)

    assert (in_run, mark.read_text()) == (str(300 * 1024), str(300 * 1024))
    assert prediction == run == {"vr_od.x": files["vr_od.x"]}


def test_a_package_ended_at_its_deadline_is_placed_by_this_processs_lookup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program holds `vr_hk.m` from `program`; a worker's `sys.path` finds `vr_hk` in
    `other`, whose `__init__` waits forever. The confirming interpreter ends that import at its
    deadline with no answer, so the check places the module by this process's lookup, in
    `other`, and refuses the stage, naming why it could not confirm that."""
    root = tmp_path.resolve()
    for directory, init in (("program", ""), ("other", "import time\ntime.sleep(3600)\n")):
        (root / directory / "vr_hk").mkdir(parents=True)
        (root / directory / "vr_hk" / "__init__.py").write_text(init)
        (root / directory / "vr_hk" / "m.py").write_text("VALUE = 1\n")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(import_origin, "GROUP_S", 2.0)
    library = list(sys.path)
    monkeypatch.setattr(sys, "path", [str(root / "program"), *library])
    importlib.invalidate_caches()
    try:
        held = {name: importlib.import_module(name) for name in ("vr_hk", "vr_hk.m")}
        monkeypatch.setattr(loaded_source, "_held", held)
        monkeypatch.setattr(sys, "path", [str(root / "other"), *library])
        monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
        monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
        with (
            pytest.raises(exceptions.StageDefinitionError) as raised,
            fingerprint.stage_fingerprint_scope("p/s", None),
        ):
            loaded_source.check_worker_imports({"module:vr_hk.m": ""}, ())
    finally:
        for name in ("vr_hk.m", "vr_hk"):
            sys.modules.pop(name, None)

    message = str(raised.value)
    assert f"a worker would import {root / 'other' / 'vr_hk' / 'm.py'}" in message, message
    assert "Pivot could not confirm this: Pivot ended this package's import" in message, message


# Appended to the startup file: module `vr_sl`, left in `sys.modules` by a `LazyLoader` that
# defers its body to its first read; the body marks that it ran, then exits.
_STARTUP_LAZY = """
import importlib.util

_LAZY_FILE = {file!r}
_loader = importlib.util.LazyLoader(importlib.machinery.SourceFileLoader("vr_sl", _LAZY_FILE))
_spec = importlib.util.spec_from_file_location("vr_sl", _LAZY_FILE, loader=_loader)
_module = importlib.util.module_from_spec(_spec)
sys.modules["vr_sl"] = _module
_loader.exec_module(_module)
"""


@pytest.mark.parametrize(
    "names", [["vr_sl"], ["vr_sl", "vr_oz.m"], ["vr_oa.m", "vr_sl"]], ids=["alone", "first", "last"]
)
def test_a_module_startup_deferred_is_answered_without_running_its_body(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, names: list[str]
) -> None:
    """Startup leaves `vr_sl` deferred by `LazyLoader`; its body marks that it ran, then calls
    `sys.exit(3)`. Asked by name, `vr_sl` is the file startup loaded it from, read without running
    its body. A package's import runs the modules startup deferred, as a worker's first read of
    them does: `vr_sl`'s `SystemExit` there ends no more than what lies below `vr_sl`, so the
    other names get their files, in the run and a prediction alike."""
    root = tmp_path.resolve()
    mark = root / "mark"
    lazy = root / "lazy" / "vr_sl.py"
    lazy.parent.mkdir()
    lazy.write_text(f"with open({str(mark)!r}, 'a') as marked:\n    marked.write('ran')\n")
    with lazy.open("a") as body:
        body.write("import sys\nsys.exit(3)\n")
    files = _helper_positions(root, "", "copy", monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_LAZY.format(file=str(lazy)))

    confirmed = origins._helper_confirmed(names)
    predicted = origins._helper_confirmed(names, _helper_predicted(root))

    assert predicted == confirmed
    assert confirmed == {
        name: ("file", str(lazy)) if name == "vr_sl" else files[name] for name in names
    }
    if names == ["vr_sl"]:
        assert not mark.exists()


# `vr_od`'s `__init__`: it forks a process that keeps the import's descriptors and waits, and
# writes that process's id to `mark`.
_FORKING_INIT = """\
import os
import time

forked = os.fork()
if not forked:
    time.sleep(3600)
    os._exit(0)
with open({mark!r}, "w") as marked:
    marked.write(str(forked))
"""


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_package_whose_import_forks_is_answered_once_its_process_ends(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """`vr_od`'s `__init__` forks a process that keeps the report's descriptor open and waits.
    The report is whole once the process that imported `vr_od` ended, not when the descriptor's
    last holder closes it: `vr_od.x` is its file well before its deadline (20 s here), in the run
    and a prediction alike, and the forked process ends with the import's process group."""
    root = tmp_path.resolve()
    mark = root / "mark"
    files = _helper_positions(root, _FORKING_INIT.format(mark=str(mark)), path, monkeypatch)
    monkeypatch.setattr(import_origin, "GROUP_S", 20.0)

    started = time.monotonic()
    confirmed = origins._helper_confirmed(["vr_od.x"])
    elapsed = time.monotonic() - started
    run_forked = int(mark.read_text())
    predicted = origins._helper_confirmed(["vr_od.x"], _helper_predicted(root))

    assert predicted == confirmed == {"vr_od.x": files["vr_od.x"]}
    assert elapsed < 15, elapsed
    assert not _helper_running(run_forked)
    assert not _helper_running(int(mark.read_text()))


def test_a_package_left_no_time_is_unanswered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pivot gives the confirming interpreter 13 s, so its report is due 3 s after Pivot starts
    it. `vr_od`'s import waits forever and is ended when the report is due; `vr_oz` is left no
    time to run: both are unanswered, in the run and a prediction alike, and the interpreter
    reports before Pivot ends it."""
    root = tmp_path.resolve()
    _helper_positions(root, "import time\ntime.sleep(3600)\n", "copy", monkeypatch)
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 13)

    run = origins._helper_confirmed(["vr_od.x", "vr_oz.m"])
    prediction = origins._helper_confirmed(["vr_od.x", "vr_oz.m"], _helper_predicted(root))

    _helper_alike(run, prediction)
    assert run["vr_od.x"] is not None and run["vr_od.x"][0] == "unanswered"
    assert run["vr_oz.m"] == ("unanswered", "Pivot had no time left to import this package")


def test_a_slow_startup_leaves_no_import_running_past_pivots_timeout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup takes 2 s, and Pivot gives the confirming interpreter 16 s. `vr_od`'s import
    starts a process, then waits forever. Its deadline counts from Pivot's start of the
    interpreter, not from the end of startup, so the import's process group is killed and the
    report written before Pivot's timeout: the confirmation stands, in the run and a prediction
    alike, and the started process does not outlive it."""
    root = tmp_path.resolve()
    mark = root / "mark"
    _helper_positions(root, _STARTING_INIT.format(mark=str(mark), waits=True), "copy", monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write("import time\ntime.sleep(2)\n")
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 16)

    run = origins._helper_confirmed(["vr_od.x"])
    run_started = int(mark.read_text())
    prediction = origins._helper_confirmed(["vr_od.x"], _helper_predicted(root))

    _helper_alike(run, prediction)
    assert run["vr_od.x"] is not None and run["vr_od.x"][0] == "unanswered"
    assert not _helper_running(run_started)
    assert not _helper_running(int(mark.read_text()))


# Appended to the startup file: a change of the environment it starts in, which a worker's own
# startup makes once.
_STARTUP_ENVIRONMENT = """
os.environ["VR_STARTED"] = os.environ.get("VR_STARTED", "") + "+startup"
"""


def test_a_new_interpreter_starts_in_the_environment_its_confirming_interpreter_started_in(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup appends to `VR_STARTED`, and leaves a thread running, so each package is imported
    in a new interpreter. That interpreter starts in the environment Pivot started the
    confirming interpreter in, not the one the confirming interpreter's startup left: `vr_od`'s
    `__init__` reads the variable as a worker's import reads it, appended to once."""
    root = tmp_path.resolve()
    mark = root / "mark"
    init = f"import os\nwith open({str(mark)!r}, 'w') as marked:\n"
    files = _helper_positions(
        root, init + "    marked.write(os.environ['VR_STARTED'])\n", "new-interpreter", monkeypatch
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_ENVIRONMENT)
    monkeypatch.setenv("VR_STARTED", "given")

    confirmed = origins._helper_confirmed(_POSITIONS["first"])

    assert mark.read_text() == "given+startup"
    assert confirmed == {name: files[name] for name in _POSITIONS["first"]}


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_the_confirming_interpreter_starts_with_a_workers_hash_seed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """This process's environment holds no `PYTHONHASHSEED`, as in a prediction, which makes no
    executor. `vr_od`'s import, in a forked copy or a new interpreter, runs with the seed the
    executor gives its workers, so an import that follows the order strings hash in goes as in a
    worker."""
    root = tmp_path.resolve()
    mark = root / "mark"
    seed = "repr((os.environ.get('PYTHONHASHSEED'), sys.flags.hash_randomization))"
    init = f"import os, sys\nwith open({str(mark)!r}, 'w') as marked:\n    marked.write({seed})\n"
    files = _helper_positions(root, init, path, monkeypatch)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)

    confirmed = origins._helper_confirmed(["vr_od.x"])

    assert mark.read_text() == repr(("0", 0))
    assert confirmed == {"vr_od.x": files["vr_od.x"]}


def _helper_refused_fork() -> int:
    raise BlockingIOError(11, "Resource temporarily unavailable")


def _helper_refusing_pipes(made: int) -> "Callable[[], tuple[int, int]]":
    """`os.pipe`, refusing each pipe after the first `made`, as for a process out of
    descriptors."""
    pipe = os.pipe
    calls = itertools.count(1)

    def refusing() -> tuple[int, int]:
        if next(calls) > made:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        return pipe()

    return refusing


@pytest.mark.parametrize("relayed", [False, True], ids=["no-asks", "asks-relayed"])
@pytest.mark.parametrize(
    ("refused", "threads", "environ", "made", "why"),
    [
        pytest.param(
            "fork",
            1,
            {},
            None,
            "Pivot could not fork this interpreter (BlockingIOError",
            id="fork-refused",
        ),
        pytest.param(
            "spawn",
            2,
            {"": "x"},
            None,
            "Pivot could not start a new interpreter (ValueError",
            id="environment-entry-with-no-name",
        ),
        pytest.param(
            "pipe",
            1,
            {},
            (0, 2),
            "Pivot could not fork this interpreter (OSError",
            id="pipe-refused",
        ),
        pytest.param(
            "pipe",
            2,
            {},
            (1, 1),
            "Pivot could not start a new interpreter (OSError",
            id="second-pipe-of-one-call-refused",
        ),
    ],
)
def test_a_package_whose_process_cannot_start_is_unanswered(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    refused: str,
    threads: int,
    environ: dict[str, str],
    made: tuple[int, int] | None,
    why: str,
    relayed: bool,
) -> None:
    """`import_origin.report_worker_origins`, made in this process, where no process of it can
    start: a fork the system refuses, a new interpreter `os.posix_spawn` refuses for an
    environment entry with no name, a pipe refused once the pipes of the relay of its asks are
    made, where Pivot gave it pipes to ask on, or the second of the pipes made together (the
    relay's where Pivot gave it pipes, else those of a new interpreter's input and report), the
    first made. Each package's names are unanswered, naming why, and the descriptors made for
    each process are closed."""
    entry = tmp_path.resolve() / "entry"
    for package in ("vr_sa", "vr_sb"):
        (entry / package).mkdir(parents=True)
        (entry / package / "__init__.py").write_text("")
        (entry / package / "m.py").write_text("VALUE = 1\n")
    opened = sorted(os.listdir("/proc/self/fd"))
    asks, answers = os.pipe(), os.pipe()
    ask = (asks[1], answers[0]) if relayed else None
    stdin = "\0".join(
        [
            "2",
            "vr_sa.m",
            "vr_sb.m",
            *import_origin.deadline_fields(60),
            *import_origin.environment_fields(environ),
            *restored_records.fields({}, ask),
            str(entry),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(origin_processes, "threads", lambda: threads)
    monkeypatch.setattr(os, "fork", _helper_refused_fork)
    # Were the spawn not refused, the interpreter it started would do nothing.
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-c", "pass"])
    monkeypatch.setattr(sys, "argv", ["-c"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "_path_importer_cache",
        vars(importlib.machinery.PathFinder)["_path_importer_cache"],
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    read_fd, write_fd = os.pipe()
    if made is not None:
        monkeypatch.setattr(os, "pipe", _helper_refusing_pipes(made[relayed]))
    try:
        import_origin.report_worker_origins(
            write_fd, restored_load, restored_records, path_walk, restored_archive, origin_processes
        )
    finally:
        for fd in (*asks, *answers):
            os.close(fd)
    with os.fdopen(read_fd) as report:
        envelope = cast("dict[str, object]", ast.literal_eval(report.read()))

    assert sorted(os.listdir("/proc/self/fd")) == opened
    reported = cast("dict[str, tuple[tuple[str, ...], bool]]", envelope["origins"])
    assert sorted(reported) == ["vr_sa.m", "vr_sb.m"]
    for origin, at_start in reported.values():
        assert (origin[0], origin[1].startswith(why), at_start) == ("unanswered", True, False)


# `vr_og`'s `__init__`: a process it forks without exec reads `vr_og/x.py` and is gone before the
# answer comes; then the package reads `vr_og/y.py` and writes the value it holds to `mark`.
_FORKS_AN_ASKER = """\
import os
import threading

asker = os.fork()
if not asker:
    threading.Timer(0.3, os._exit, (0,)).start()
    try:
        from vr_og import x
    except BaseException:
        pass
    os._exit(0)
os.waitpid(asker, 0)
from vr_og import y
with open({mark!r}, "w") as marked:
    marked.write(y.VALUE)
"""


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_process_a_packages_import_forks_takes_no_answer_meant_for_that_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A prediction's earlier writes restore `vr_og/x.py`, whose bytes Pivot gives 1 s after it
    is asked, and `vr_og/y.py`, each from an object only the run's download publishes. `vr_og`'s
    import forks a process that reads `x.py` and is gone before the answer comes, then reads
    `y.py` itself: it gets `y.py`'s bytes in that prediction as in the run, which reads both
    from the disk."""
    root = tmp_path.resolve()
    mark = root / "mark"
    package = root / "library" / "vr_og"
    origins._helper_tree(
        root,
        {
            "library/vr_og/__init__.py": _FORKS_AN_ASKER.format(mark=str(mark)),
            "library/vr_og/x.py": "VALUE = 'x'\n",
            "library/vr_og/y.py": "VALUE = 'y'\n",
            "library/vr_og/m.py": "VALUE = 1\n",
        },
        monkeypatch,
    )
    if path == "new-interpreter":
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(_STARTUP_THREAD)
    predicted = origins._helper_restored(
        root, {package / "x.py": lambda: time.sleep(1.0), package / "y.py": lambda: None}
    )

    run = origins._helper_confirmed(["vr_og.m"])
    in_run = mark.read_text()
    prediction = origins._helper_confirmed(["vr_og.m"], predicted)

    assert (in_run, mark.read_text()) == ("y", "y")
    assert prediction == run == {"vr_og.m": ("file", str(package / "m.py"))}


# `vr_od`'s `__init__`: it writes to `mark` the device and inode of each file its process holds.
_LISTS_ITS_FILES = """\
import os

held = []
for name in os.listdir("/proc/self/fd"):
    try:
        status = os.fstat(int(name))
    except OSError:
        continue
    held.append((status.st_dev, status.st_ino))
with open({mark!r}, "w") as marked:
    marked.write(repr(held))
"""


def test_a_new_interpreter_holds_none_of_pivots_ask_pipes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pivot gives a prediction's confirming interpreter its pipes to ask for an object's bytes.
    A thread startup leaves running has each package imported in a new interpreter, which asks
    through the confirming interpreter: none of the files `vr_od`'s process holds is one of
    Pivot's pipes."""
    root = tmp_path.resolve()
    mark = root / "mark"
    files = _helper_positions(
        root, _LISTS_ITS_FILES.format(mark=str(mark)), "new-interpreter", monkeypatch
    )
    pivots = list[tuple[int, int]]()
    asked = view_finder.asked

    @contextlib.contextmanager
    def spied(objects: view_finder.ObjectBytes | None) -> "Iterator[tuple[int, int] | None]":
        with asked(objects) as ask:
            for fd in ask or ():
                status = os.fstat(fd)
                pivots.append((status.st_dev, status.st_ino))
            yield ask

    monkeypatch.setattr(view_finder, "asked", spied)

    prediction = origins._helper_confirmed(["vr_od.x"], _helper_predicted(root))

    assert prediction == {"vr_od.x": files["vr_od.x"]}
    held = set(cast("list[tuple[int, int]]", ast.literal_eval(mark.read_text())))
    assert pivots
    assert not held & set(pivots)


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_an_interrupt_as_a_process_starts_leaves_no_process_running(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """`import_origin.report_worker_origins`, made in this process, is interrupted (`SIGINT`) as
    the call that starts the process importing `vr_sw` returns, before its pid is bound: a
    forked copy, whose import of `vr_sw` waits, or a new interpreter that waits. The interrupt
    goes on once the process's group is killed and the process waited for, not left running nor
    waited for until it ends by itself."""
    entry = tmp_path.resolve() / "entry"
    (entry / "vr_sw").mkdir(parents=True)
    (entry / "vr_sw" / "__init__.py").write_text("import time\ntime.sleep(60)\n")
    (entry / "vr_sw" / "m.py").write_text("VALUE = 1\n")
    stdin = "\0".join(
        [
            "1",
            "vr_sw.m",
            *import_origin.deadline_fields(60),
            *import_origin.environment_fields({}),
            *restored_records.fields({}, None),
            str(entry),
        ]
    )
    started = list[int]()
    fork, spawn = os.fork, os.posix_spawn

    def interrupted_fork() -> int:
        pid = fork()
        if pid:
            started.append(pid)
            signal.raise_signal(signal.SIGINT)
        return pid

    def interrupted_spawn(*args: object, **kwargs: object) -> int:
        pid = spawn(*args, **kwargs)  # pyright: ignore[reportArgumentType] - passed on as given
        started.append(pid)
        signal.raise_signal(signal.SIGINT)
        return pid

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(origin_processes, "threads", lambda: 1 if path == "copy" else 2)
    monkeypatch.setattr(os, "fork", interrupted_fork)
    monkeypatch.setattr(os, "posix_spawn", interrupted_spawn)
    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(sys, "argv", ["-c"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "_path_importer_cache",
        vars(importlib.machinery.PathFinder)["_path_importer_cache"],
    )
    monkeypatch.setattr(pkgutil, "extend_path", pkgutil.extend_path)
    read_fd, write_fd = os.pipe()
    began = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            import_origin.report_worker_origins(
                write_fd,
                restored_load,
                restored_records,
                path_walk,
                restored_archive,
                origin_processes,
            )
        elapsed = time.monotonic() - began
        running = [pid for pid in started if _helper_running(pid)]
    finally:
        os.close(read_fd)
        os.close(write_fd)
        for pid in [pid for pid in started if _helper_running(pid)]:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)

    assert len(started) == 1
    assert running == []
    assert elapsed < 30, elapsed


# A new interpreter that reads the restored file its standard input names through pipes to ask
# for an object's bytes on, then reports what it read on descriptor 9.
_RELAYED_ASKER = """\
import importlib.util
import os
import sys


def loaded(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


records_file, walk_file, path, record, ask = sys.stdin.read().split("\\0")
records = loaded("records", records_file)
walk = loaded("walk", walk_file)
asks, answers = (int(fd) for fd in ask.split(","))
data = records.RecordsBackend({path: record}, walk, (asks, answers)).read_bytes(path)
with os.fdopen(9, "w") as report:
    report.write(repr({"read": data.decode()}))
"""


def test_a_relayed_ask_waits_for_the_confirming_interpreters_own_ask_then_is_passed_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread of the confirming interpreter asks Pivot for `own`, whose read takes 1 s; while
    it waits, a new interpreter that interpreter starts (`origin_processes.spawned`) asks through
    it for `relayed`. That ask waits for the thread's to be answered, then is passed on while
    the wait for the new interpreter's report runs: the new interpreter reads `relayed`'s bytes
    and the thread `own`'s, each well within the new interpreter's 8 s."""
    relayed, own = b"VALUE = 'relayed'\n", b"VALUE = 'own'\n"
    relayed_key, own_key = (xxhash.xxh64(data).hexdigest() for data in (relayed, own))
    own_path, relayed_path = tmp_path / "own.py", tmp_path / "relayed.py"
    own_asked = threading.Event()

    def read_object(key: str) -> bytes:
        if key == own_key:
            own_asked.set()
            time.sleep(1.0)
            return own
        return relayed

    published = cache.Published(tmp_path / "cache", read_object=read_object)
    published.add_row([relayed_key, own_key], {})
    objects = view_finder.ObjectBytes(published, frozenset({relayed_key, own_key}))
    relayed_record = restored_records.record(0o100444, restored_records.digest_payload(relayed_key))
    records = {
        str(own_path): restored_records.record(0o100444, restored_records.digest_payload(own_key))
    }
    got = list[bytes]()

    def given(ask: tuple[int, int] | None) -> bytes:
        assert ask is not None
        fields = [restored_records.__file__, path_walk.__file__, str(relayed_path), relayed_record]
        return os.fsencode("\0".join([*fields, f"{ask[0]},{ask[1]}"]))

    monkeypatch.setattr(sys, "orig_argv", [sys.executable, "-c", _RELAYED_ASKER])
    monkeypatch.setattr(sys, "argv", ["-c"])
    with view_finder.asked(objects) as ask:
        assert ask is not None
        backend = restored_records.RecordsBackend(records, path_walk, ask)
        relay = backend.relay()
        assert relay is not None
        thread = threading.Thread(
            target=lambda: got.append(backend.read_bytes(str(own_path))), daemon=True
        )
        thread.start()
        assert own_asked.wait(10)
        reported = origin_processes.spawned(
            origin_processes.Deadline(time.monotonic() + 8, 8.0),
            backend,
            relay,
            9,
            dict(os.environ),
            given,
        )
        thread.join(10)

    assert reported == ({"read": relayed.decode()}, "")
    assert got == [own]
