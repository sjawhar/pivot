"""The relay of the asks for an object's bytes that the processes of the interpreter that confirms
where a worker imports each module make (`import_origin.report_worker_origins`, through
`restored_records.Relay` and `origin_processes`), and Pivot's reads of those objects
(`object_answers.ObjectBytes`)."""

import ast
import contextlib
import os
import pathlib
import sys
import threading
import time
from typing import TYPE_CHECKING, cast

import pytest
import xxhash

from pivot import (
    import_origin,
    loaded_source,
    object_answers,
    origin_processes,
    path_walk,
    restored_records,
    view_finder,
)
from pivot.storage import cache
from tests import test_import_origin as origins
from tests import test_import_origin_processes as processes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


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
    files = processes._helper_positions(root, processes._NO_REPORT, path, monkeypatch)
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
    files = processes._helper_positions(
        root, _ENDS_MID_ASK.format(mark=str(mark)), path, monkeypatch
    )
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
    assert not processes._helper_running(left)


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
    files = processes._helper_positions(root, init + "from vr_od import x\n", path, monkeypatch)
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
    assert not processes._helper_running(int(mark.read_text()))


# Appended to the startup file: in the first interpreter to start, the confirming one, a thread
# that is no daemon waits until `vr_od`'s import wrote `mark` and Pivot started its read of the
# object that import asked for (`reading`), then imports `vr_st` and writes the value it holds to
# `asked`.
_STARTUP_LATE_ASK = """
import threading


def _late_ask():
    import importlib
    import time

    while not (os.path.exists({mark!r}) and os.path.exists({reading!r})):
        time.sleep(0.02)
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


# `vr_od`'s `__init__`, for a row whose startup thread asks once Pivot started reading the object
# `vr_od`'s import asked for: it writes its process's id to `mark`, then ends its process with no
# report once that read started (`reading`), while it waits for the answer.
_ENDS_ONCE_READ = """\
import os
import threading
import time


def _end():
    while not os.path.exists({reading!r}):
        time.sleep(0.02)
    os._exit(3)


with open({mark!r}, "w") as marked:
    marked.write(str(os.getpid()))
threading.Thread(target=_end, daemon=True).start()
from vr_od import x
"""


def test_a_startup_thread_asking_behind_the_last_packages_ended_ask_gets_its_own_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prediction's earlier writes restore `vr_od/x.py`, whose bytes Pivot gives 1.5 s after it
    starts reading them, and `vr_st.py`, whose bytes it gives at once, each from an object only
    the run's download publishes. `vr_od`, the last package asked (in a new interpreter, as a
    startup thread runs), asks for `vr_od/x.py` and ends its process once Pivot started that
    read, before the answer comes; a startup thread of the confirming interpreter that is no
    daemon imports `vr_st` once that read started too, so its ask comes while `vr_od`'s is out,
    or after. The thread's ask goes on the interpreter's own pipes, apart from the relayed one, so
    it gets `vr_st`'s own bytes, the interpreter ends and its report is kept, in that prediction
    as in the run."""
    root = tmp_path.resolve()
    mark, asked, claim = root / "mark", root / "asked", root / "claim"
    reading = root / "reading"
    processes._helper_positions(
        root,
        _ENDS_ONCE_READ.format(mark=str(mark), reading=str(reading)),
        "new-interpreter",
        monkeypatch,
    )
    library = root / "library"
    (library / "vr_st.py").write_text("VALUE = 'st'\n")
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(
            _STARTUP_LATE_ASK.format(
                mark=str(mark), reading=str(reading), asked=str(asked), claim=str(claim)
            )
        )

    def read_slowly() -> None:
        reading.touch()
        time.sleep(1.5)

    predicted = origins._helper_restored(
        root, {library / "vr_od" / "x.py": read_slowly, library / "vr_st.py": lambda: None}
    )
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 20)
    # The run reads no object from Pivot: its thread waits for `vr_od`'s import alone.
    reading.touch()

    run, run_failure = loaded_source._confirm(
        ["vr_od.x"], view_finder.OverlayRecords({}, (), None), None
    )
    in_run = asked.read_text()
    for made in (mark, asked, claim, reading):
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


# Appended to the startup file: a thread that is no daemon imports `vr_late`, from the startup
# directory, going on where that import fails; startup goes on once Pivot started reading that
# module's file (`reading`), so the thread's ask waits on past startup.
_CAUGHT_BY_A_THREAD = """
import threading
import time


def _late():
    try:
        import vr_late
    except OSError:
        pass


threading.Thread(target=_late).start()
while not os.path.exists(READING):
    time.sleep(0.02)
"""

# What the case does to standard error, then an import of `vr_slow`, from the startup directory,
# catching `OSError`, so that site writes nothing there of the failed read: appended to the
# confirming interpreter's startup file, and a probe child's whole `sitecustomize`
# (`execution/test_admission.py`).
_SLOW_AFTER = "\nimport os\n\n{}\ntry:\n    import vr_slow\nexcept OSError:\n    pass\n"

# A daemon thread, which the end of the program does not wait for, imports `vr_late`, from the
# startup directory; startup goes on once that import ended or Pivot started reading that
# module's file (`reading`). Appended to the startup file, or a probe child's whole one.
_DAEMON_ASK = """
import os
import threading
import time

_vr_done = threading.Event()


def _vr_late():
    try:
        import vr_late
    finally:
        _vr_done.set()


threading.Thread(target=_vr_late, daemon=True).start()
while not (_vr_done.is_set() or os.path.exists(READING)):
    time.sleep(0.02)
"""

# The confirming interpreter's startup, by case: what the startup file has appended, the files
# the disk holds below the root, the one of them the prediction's earlier writes restore, and the
# name the interpreter is asked, with the file startup imports it from.
_SLOW_STARTUP_CASES = {
    "sitecustomize": (
        "VALUE = 'sc'\n",
        dict[str, str](),
        "startup/sitecustomize.py",
        ("sitecustomize", "startup/sitecustomize.py"),
    ),
    "pth-line-module": (
        "import site\n\nsite.addsitedir(SITES)\n",
        {"sites/vr.pth": "import vr_pth\n", "sites/vr_pth.py": "VALUE = 'pth'\n"},
        "sites/vr_pth.py",
        ("vr_pth", "sites/vr_pth.py"),
    ),
    "caught-after-startup": (
        _CAUGHT_BY_A_THREAD,
        {"startup/vr_late.py": "VALUE = 'late'\n"},
        "startup/vr_late.py",
        ("sitecustomize", "startup/sitecustomize.py"),
    ),
    "stderr-on-dev-null": (
        _SLOW_AFTER.format("os.dup2(os.open(os.devnull, os.O_WRONLY), 2)"),
        {"startup/vr_slow.py": "VALUE = 'slow'\n"},
        "startup/vr_slow.py",
        ("vr_slow", "startup/vr_slow.py"),
    ),
    "stderr-closed": (
        _SLOW_AFTER.format("os.close(2)"),
        {"startup/vr_slow.py": "VALUE = 'slow'\n"},
        "startup/vr_slow.py",
        ("vr_slow", "startup/vr_slow.py"),
    ),
    "stderr-mid-line": (
        _SLOW_AFTER.format("os.write(2, b'a line not ended')"),
        {"startup/vr_slow.py": "VALUE = 'slow'\n"},
        "startup/vr_slow.py",
        ("vr_slow", "startup/vr_slow.py"),
    ),
    "daemon-thread": (
        _DAEMON_ASK,
        {"startup/vr_late.py": "VALUE = 'late'\n"},
        "startup/vr_late.py",
        ("sitecustomize", "startup/sitecustomize.py"),
    ),
}


@pytest.mark.parametrize(
    ("case", "wait_s", "slow"),
    [
        pytest.param("sitecustomize", 60.0, True, id="a-restored-sitecustomize-outlasting-it"),
        pytest.param("pth-line-module", 60.0, True, id="a-pth-lines-module-outlasting-it"),
        pytest.param(
            "caught-after-startup", 60.0, True, id="a-module-a-thread-catches-after-startup"
        ),
        pytest.param("stderr-on-dev-null", 60.0, True, id="with-stderr-on-dev-null-outlasting-it"),
        pytest.param("stderr-closed", 60.0, True, id="with-stderr-closed-outlasting-it"),
        pytest.param("stderr-mid-line", 60.0, True, id="with-stderr-mid-line-outlasting-it"),
        pytest.param("daemon-thread", 60.0, True, id="a-daemon-threads-ask-outlasting-it"),
        pytest.param("sitecustomize", 0.5, False, id="a-restored-sitecustomize-within-it"),
        pytest.param("pth-line-module", 0.5, False, id="a-pth-lines-module-within-it"),
        pytest.param("stderr-closed", 0.5, False, id="with-stderr-closed-within-it"),
    ],
)
def test_a_confirming_interpreter_whose_own_read_outlasts_its_bound_gives_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str, wait_s: float, slow: bool
) -> None:
    """A prediction's earlier writes restore, from an object only the run's download publishes,
    a file the confirming interpreter's startup reads: its `sitecustomize`, the module a `.pth`
    line imports, a module the `sitecustomize` imports, catching `OSError`, once it moved
    standard error to `/dev/null`, closed it or wrote part of a line there, or a module a thread
    of startup imports, whose ask goes on past startup: a thread that catches `OSError`, or a
    daemon thread, which the end of the program does not wait for. Pivot gives that interpreter
    12 s (20 s where the read ends in time), its report due 10 s before. Where Pivot's read of
    the object outlasts that time, the code that imported it goes on without the file, but the
    interpreter's report, which waits for an own ask still out, names the read: the confirmation
    gives no answer, naming that read once, by the time the report was due. Where the asked
    module is the restored one, that answer would be a startup's without the file; where it is
    the `sitecustomize` a thread's import leaves out, its own answer is the same either way, and
    the row shows only that no answer of such an interpreter is taken. A read that ends within it
    gives the run's answer: the asked module is the file startup imports it from."""
    appended, files, restored_name, (name, file) = _SLOW_STARTUP_CASES[case]
    root = tmp_path.resolve()
    reading = root / "reading"
    origins._helper_tree(root, files, monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(
            appended.replace("SITES", repr(str(root / "sites"))).replace(
                "READING", repr(str(reading))
            )
        )
    restored = root / restored_name
    released = threading.Event()

    def read_slowly() -> None:
        reading.touch()
        released.wait(wait_s)

    predicted = origins._helper_restored(root, {restored: read_slowly})
    # A read that outlasts the bound need hold the interpreter only until its report is due,
    # `import_origin._REPORT_MARGIN_S` before Pivot would end it.
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 12 if slow else 20)
    # The run reads no object from Pivot: its startup thread asks the disk at once.
    reading.touch()

    run, run_failure = loaded_source._confirm(
        [name], view_finder.OverlayRecords({}, (), None), None
    )
    reading.unlink()
    started = time.monotonic()
    try:
        prediction, failure = loaded_source._confirm([name], predicted, None)
    finally:
        released.set()
    elapsed = time.monotonic() - started

    assert (run, run_failure) == ({name: (("file", str(root / file)), True)}, None)
    assert (prediction, failure) == (
        ({}, restored_records.SLOW_READ.format(restored)) if slow else (run, None)
    )
    assert elapsed < view_finder.CHILD_TIMEOUT_S, elapsed


# `vr_pk`'s `__init__`: a program's `SIGALRM` handler raises out of its import of `vr_pk._slow`,
# which the `__init__` goes on without; `_slow`, once imported, puts `vr_pk/other` first on the
# package's search path, so `vr_pk.m` is then `vr_pk/other/m.py`.
_CUT_IN_A_PACKAGE = """\
import signal


class _Cut(Exception):
    pass


def _cut(_signum, _frame):
    raise _Cut


signal.signal(signal.SIGALRM, _cut)
signal.setitimer(signal.ITIMER_REAL, 1.0)
try:
    from vr_pk import _slow
except _Cut:
    pass
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
"""

# The startup file's addition that keeps a thread running in every interpreter it starts, so
# the confirming interpreter imports each package in a new interpreter, not a forked copy.
_A_THREAD_RUNS = """
import threading
import time

threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
"""


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_package_process_whose_own_read_a_signal_cuts_short_gives_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A prediction's earlier writes restore `vr_pk/_slow.py` from an object only the run's
    download publishes, whose read Pivot is slow to give. The confirming interpreter imports
    `vr_pk` in a process of its own, a forked copy or a new interpreter, where a program's
    `SIGALRM` handler raises out of that import's ask, which the package's `__init__` catches,
    going on without the file: that process names the read in its report, and the confirmation
    gives no answer, naming that read, where it would give `vr_pk.m` the answer of an import
    without that file, `vr_pk/m.py`. The run, which reads the disk, answers
    `vr_pk/other/m.py`."""
    root = tmp_path.resolve()
    origins._helper_tree(
        root,
        {
            "library/vr_pk/__init__.py": _CUT_IN_A_PACKAGE,
            "library/vr_pk/_slow.py": "import os\n\nimport vr_pk\n\n"
            + "vr_pk.__path__.insert(0, os.path.join(os.path.dirname(__file__), 'other'))\n",
            "library/vr_pk/m.py": "VALUE = 'm'\n",
            "library/vr_pk/other/m.py": "VALUE = 'other'\n",
        },
        monkeypatch,
    )
    if path == "new-interpreter":
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(_A_THREAD_RUNS)
    slow = root / "library" / "vr_pk" / "_slow.py"
    released = threading.Event()
    predicted = origins._helper_restored(root, {slow: lambda: released.wait(30)})

    run = origins._helper_confirmed(["vr_pk.m"])
    try:
        prediction, failure = loaded_source._confirm(["vr_pk.m"], predicted, None)
    finally:
        released.set()

    assert run == {"vr_pk.m": ("file", str(root / "library" / "vr_pk" / "other" / "m.py"))}
    assert (prediction, failure) == (
        {},
        f"Pivot's answer for the restored file {slow} did not reach the interpreter (_Cut)",
    )


# `vr_pt`'s `__init__`: a thread imports `vr_pt_extra`, which the `__init__` waits 1 s for and
# goes on without; where that import ended in time, `vr_pt/other` goes first on the package's
# search path, so `vr_pt.m` is then `vr_pt/other/m.py`.
_A_THREADS_IMPORT_IN_A_PACKAGE = """\
import os
import threading

_found = []


def _load():
    import vr_pt_extra

    _found.append(vr_pt_extra)


_thread = threading.Thread(target=_load, daemon=True)
_thread.start()
_thread.join(1)
if _found:
    __path__.insert(0, os.path.join(os.path.dirname(__file__), "other"))
"""


@pytest.mark.parametrize("path", ["copy", "new-interpreter"])
def test_a_package_process_whose_threads_ask_is_still_out_gives_its_package_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A prediction's earlier writes restore `vr_pt_extra.py` from an object only the run's
    download publishes, whose read Pivot is slow to give. The confirming interpreter imports
    `vr_pt` in a process of its own, a forked copy or a new interpreter, where the package's
    `__init__` has a thread import `vr_pt_extra`, waits 1 s for it and goes on without it: that
    process's report waits for the thread's ask, as the confirming interpreter's does for its
    own, until Pivot ends the package's import at its deadline, 3 s, so `vr_pt.m` gets no answer
    and Pivot's own lookup places it, where the report would give it the answer of an import
    without that file, `vr_pt/m.py`. The run, which reads the disk, answers
    `vr_pt/other/m.py`."""
    root = tmp_path.resolve()
    origins._helper_tree(
        root,
        {
            "library/vr_pt/__init__.py": _A_THREADS_IMPORT_IN_A_PACKAGE,
            "library/vr_pt/m.py": "VALUE = 'm'\n",
            "library/vr_pt/other/m.py": "VALUE = 'other'\n",
            "library/vr_pt_extra.py": "VALUE = 'extra'\n",
        },
        monkeypatch,
    )
    if path == "new-interpreter":
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(_A_THREAD_RUNS)
    extra = root / "library" / "vr_pt_extra.py"
    released = threading.Event()
    predicted = origins._helper_restored(root, {extra: lambda: released.wait(30)})
    monkeypatch.setattr(import_origin, "GROUP_S", 3.0)
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 18)

    run = origins._helper_confirmed(["vr_pt.m"])
    try:
        prediction, failure = loaded_source._confirm(["vr_pt.m"], predicted, None)
    finally:
        released.set()

    assert run == {"vr_pt.m": ("file", str(root / "library" / "vr_pt" / "other" / "m.py"))}
    assert failure is None
    origin = prediction["vr_pt.m"][0]
    assert origin is not None and origin[0] == "unanswered", origin
    assert origin[1].startswith("Pivot ended this package's import"), origin


# Appended to the startup file: in the first interpreter to start, the confirming one, a thread
# that is no daemon imports `vr_st`, from the startup directory, and writes the value it holds to
# `asked`; startup goes on once Pivot started reading that module's file (`reading`).
_STARTUP_SLOW_ASK = """
import threading
import time


def _slow_ask():
    import vr_st

    with open({asked!r}, "w") as asked:
        asked.write(vr_st.VALUE)


try:
    os.close(os.open({claim!r}, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
except FileExistsError:
    pass
else:
    threading.Thread(target=_slow_ask).start()
    while not os.path.exists({reading!r}):
        time.sleep(0.02)
"""


def test_a_package_is_answered_while_a_startup_thread_of_the_confirming_interpreter_waits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prediction's earlier writes restore `startup/vr_st.py`, whose bytes Pivot gives 8 s
    after it starts reading them, and `vr_oz/__init__.py`, whose bytes it gives at once, each
    from an object only the run's download publishes. A startup thread of the confirming
    interpreter alone, that is no daemon, imports `vr_st`, so `vr_oz`'s package is imported in a
    new interpreter, given 3 s, while that thread waits: `vr_oz.m` is its file in that prediction
    as in the run, the relayed ask answered on pipes of its own, and the thread gets `vr_st`'s
    bytes once their read ends."""
    root = tmp_path.resolve()
    asked, claim, reading = root / "asked", root / "claim", root / "reading"
    files = processes._helper_positions(root, "", "copy", monkeypatch)
    startup = root / "startup"
    (startup / "vr_st.py").write_text("VALUE = 'st'\n")
    with (startup / "sitecustomize.py").open("a") as sitecustomize:
        sitecustomize.write(
            _STARTUP_SLOW_ASK.format(asked=str(asked), claim=str(claim), reading=str(reading))
        )

    def read_slowly() -> None:
        reading.touch()
        time.sleep(8.0)

    predicted = origins._helper_restored(
        root,
        {
            startup / "vr_st.py": read_slowly,
            root / "library" / "vr_oz" / "__init__.py": lambda: None,
        },
    )
    monkeypatch.setattr(import_origin, "GROUP_S", 3.0)
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 30)
    # The run reads no object from Pivot: its startup goes on at once.
    reading.touch()

    run, run_failure = loaded_source._confirm(
        ["vr_oz.m"], view_finder.OverlayRecords({}, (), None), None
    )
    in_run = asked.read_text()
    for made in (asked, claim, reading):
        made.unlink()
    prediction, failure = loaded_source._confirm(["vr_oz.m"], predicted, None)

    assert (run_failure, failure) == (None, None)
    assert prediction["vr_oz.m"] == run["vr_oz.m"] == (files["vr_oz.m"], False)
    assert (in_run, asked.read_text()) == ("st", "st")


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
    files = processes._helper_positions(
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
            startup.write(processes._STARTUP_THREAD)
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
    files = processes._helper_positions(
        root, _LISTS_ITS_FILES.format(mark=str(mark)), "new-interpreter", monkeypatch
    )
    pivots = list[tuple[int, int]]()
    asked = object_answers.asked

    @contextlib.contextmanager
    def spied(objects: object_answers.ObjectBytes | None) -> "Iterator[tuple[int, int] | None]":
        with asked(objects) as ask:
            for fd in ask or ():
                status = os.fstat(fd)
                pivots.append((status.st_dev, status.st_ino))
            yield ask

    monkeypatch.setattr(object_answers, "asked", spied)

    prediction = origins._helper_confirmed(["vr_od.x"], processes._helper_predicted(root))

    assert prediction == {"vr_od.x": files["vr_od.x"]}
    held = set(cast("list[tuple[int, int]]", ast.literal_eval(mark.read_text())))
    assert pivots
    assert not held & set(pivots)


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


def test_a_relayed_ask_is_answered_while_the_confirming_interpreters_own_ask_waits(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread of the confirming interpreter asks Pivot for `own`, whose read does not end
    within a package's time; while it waits, a new interpreter that interpreter starts
    (`origin_processes.spawned`) asks through it for `relayed`: that ask, on the relay's pipes,
    is answered within the new interpreter's 3 s, and the thread gets `own`'s bytes once their
    read ends."""
    relayed, own = b"VALUE = 'relayed'\n", b"VALUE = 'own'\n"
    relayed_key, own_key = (xxhash.xxh64(data).hexdigest() for data in (relayed, own))
    own_path, relayed_path = tmp_path / "own.py", tmp_path / "relayed.py"
    own_asked, released = threading.Event(), threading.Event()

    def read_object(key: str) -> bytes:
        if key == own_key:
            own_asked.set()
            released.wait(30)
            return own
        return relayed

    published = cache.Published(tmp_path / "cache", read_object=read_object)
    published.add_row([relayed_key, own_key], {})
    objects = object_answers.ObjectBytes(published, frozenset({relayed_key, own_key}))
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
    with object_answers.asked(objects) as ask, object_answers.asked(objects) as relaying:
        assert ask is not None
        backend = restored_records.RecordsBackend(records, path_walk, ask, relaying)
        relay = backend.relay()
        assert relay is not None
        thread = threading.Thread(
            target=lambda: got.append(backend.read_bytes(str(own_path))), daemon=True
        )
        thread.start()
        try:
            assert own_asked.wait(10)
            reported = origin_processes.spawned(
                origin_processes.Deadline(time.monotonic() + 3, 3.0),
                backend,
                relay,
                9,
                dict(os.environ),
                given,
            )
            waiting = list(got)
        finally:
            released.set()
        thread.join(10)

    assert reported == ({"read": relayed.decode()}, "")
    assert (waiting, got) == ([], [own])
