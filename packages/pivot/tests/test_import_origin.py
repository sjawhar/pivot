"""The interpreter that confirms where a worker imports each module (`import_origin`
`.report_worker_origins`, started by `loaded_source._confirm`): a name's origin and its note as
unmodelled come from its own package's import, deferred loads run, whichever names it is asked
with; a package whose import ends abnormally decides only its own names; and the refusal of a
held module that such a note leaves unconfirmed (`loaded_source.check_worker_imports`)."""

import ast
import importlib
import importlib.machinery
import importlib.util
import io
import os
import pathlib
import pkgutil
import sys
import time
from typing import TYPE_CHECKING, cast

import pytest
import xxhash

from pivot import (
    exceptions,
    fingerprint,
    import_origin,
    loaded_source,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot.storage import cache, run_writes

if TYPE_CHECKING:
    from collections.abc import Callable

# Every interpreter the test starts loads `.py` files of the directory `noted` through `OwnData`,
# whose `get_data` is its own, so the overlay notes each module it loads there.
_NOTED_HOOK = """\
import importlib.machinery
import os
import sys


class OwnData(importlib.machinery.SourceFileLoader):
    def get_data(self, path):
        with open(path, "rb") as opened:
            return opened.read()


_table = importlib.machinery.FileFinder.path_hook((OwnData, [".py"]))
_TAKEN = os.path.realpath({taken!r})


def _taken(path):
    if os.path.realpath(path) != _TAKEN:
        raise ImportError("a path entry this hook does not take", path=path)
    return _table(path)


sys.path_hooks.insert(0, _taken)
sys.path_importer_cache.pop({taken!r}, None)
"""


def _helper_tree(
    root: pathlib.Path, files: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each of `files`, by its path below `root`, beside the directories `noted`, whose `.py`
    files every interpreter the test starts loads through `OwnData`, and `library`, a plain
    directory, both on the program's `sys.path`."""
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    for directory in ("noted", "library", "startup"):
        (root / directory).mkdir(exist_ok=True)
    (root / "startup" / "sitecustomize.py").write_text(
        _NOTED_HOOK.format(taken=str(root / "noted"))
    )
    monkeypatch.setenv("PYTHONPATH", str(root / "startup"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [str(root / "library"), str(root / "noted"), *sys.path])
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())


def _helper_confirmed(names: list[str]) -> dict[str, import_origin.Origin | None]:
    """The origin a new confirming interpreter, asked `names` in that order, gives each."""
    loaded_source._confirmed.clear()
    reports, failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)
    assert failure is None
    return {name: origin for name, (origin, _started) in reports.items()}


@pytest.mark.parametrize(
    ("init", "reaches"),
    [
        pytest.param("import vr_nb\n", True, id="its-init-imports-the-noted-package"),
        pytest.param("import json\n", False, id="its-init-imports-a-library-control"),
    ],
)
def test_a_names_note_does_not_depend_on_the_names_asked_before_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, init: str, reaches: bool
) -> None:
    """`vr_nb`'s loader is noted wherever it loads. Where `vr_nc`'s `__init__` imports it,
    `vr_nc.z` is unmodelled with `vr_nb`'s note, whether the interpreter imported `vr_nb` first
    for `vr_nb.y` (so `vr_nc`'s import takes it from `sys.modules`) or loaded it in `vr_nc`'s
    import; where that `__init__` imports a library module, `vr_nc.z` is its file in either
    order."""
    root = tmp_path.resolve()
    _helper_tree(
        root,
        {
            "noted/vr_nb/__init__.py": "",
            "noted/vr_nb/y.py": "VALUE = 1\n",
            "library/vr_nc/__init__.py": init,
            "library/vr_nc/z.py": "VALUE = 1\n",
        },
        monkeypatch,
    )

    noted_first = _helper_confirmed(["vr_nb.y", "vr_nc.z"])
    package_first = _helper_confirmed(["vr_nc.z", "vr_nb.y"])

    noted = noted_first["vr_nb.y"]
    assert noted is not None and noted[0] == "unmodelled", noted
    assert "module 'vr_nb' loads through" in noted[1]
    assert package_first == noted_first
    assert noted_first["vr_nc.z"] == (
        noted if reaches else ("file", str(root / "library" / "vr_nc" / "z.py"))
    )


_LOAD_HELPER = "import importlib\n\n\ndef load(name):\n    return importlib.import_module(name)\n"


@pytest.mark.parametrize(
    ("files", "other", "lone"),
    [
        pytest.param(
            {
                "noted/vr_hn.py": "VALUE = 1\n",
                "library/vr_hh.py": _LOAD_HELPER,
                "library/vr_ha/__init__.py": "import vr_hh\nvr_hh.load('vr_hn')\n",
                "library/vr_ha/x.py": "VALUE = 1\n",
                "library/vr_hc/__init__.py": "import vr_hh\n",
                "library/vr_hc/z.py": "VALUE = 1\n",
            },
            "vr_ha.x",
            "vr_hc.z",
            id="a-helper-module-both-import-loads-it-for-the-other",
        ),
        pytest.param(
            {
                "noted/vr_gp/__init__.py": "",
                "noted/vr_gp/data.txt": "held\n",
                "library/vr_ga/__init__.py": "import pkgutil\n",
                "library/vr_ga/x.py": "VALUE = 1\n",
                "library/vr_gc/__init__.py": (
                    "import pkgutil\nDATA = pkgutil.get_data('vr_gp', 'data.txt')\n"
                ),
                "library/vr_gc/y.py": "VALUE = 1\n",
            },
            "vr_gc.y",
            "vr_ga.x",
            id="pkgutil-reads-a-data-file-for-the-other",
        ),
    ],
)
def test_a_note_reaches_a_name_only_through_its_own_packages_import(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    other: str,
    lone: str,
) -> None:
    """`other`'s package loads a module through a loader Pivot cannot measure, by a module that
    `lone`'s package imports too (a helper calling `importlib.import_module`, or `pkgutil`
    reading a data file), where `lone`'s own import loads nothing so. `lone` is its file
    whether its interpreter was asked `other` first or not."""
    root = tmp_path.resolve()
    _helper_tree(root, files, monkeypatch)

    both = _helper_confirmed([other, lone])
    alone = _helper_confirmed([lone])

    noted = both[other]
    assert noted is not None and noted[0] == "unmodelled", noted
    package, _, module = lone.rpartition(".")
    assert both[lone] == alone[lone] == ("file", str(root / "library" / package / f"{module}.py"))


def test_a_package_is_searched_in_the_path_its_own_import_leaves(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`vr_pa`'s `__init__` puts the directory `shadow` first on `vr_pb.__path__`. `vr_pb.m` is
    searched in the path `vr_pb`'s own import leaves, whether its interpreter was asked `vr_pa.x`
    first or not, as a later check asks it alone."""
    root = tmp_path.resolve()
    shadow = root / "shadow"
    _helper_tree(
        root,
        {
            "library/vr_pa/__init__.py": (
                f"import vr_pb\nvr_pb.__path__.insert(0, {str(shadow)!r})\n"
            ),
            "library/vr_pa/x.py": "VALUE = 1\n",
            "library/vr_pb/__init__.py": "",
            "library/vr_pb/m.py": "VALUE = 1\n",
            "shadow/m.py": "VALUE = 2\n",
        },
        monkeypatch,
    )

    both = _helper_confirmed(["vr_pa.x", "vr_pb.m"])
    alone = _helper_confirmed(["vr_pb.m"])

    assert both["vr_pa.x"] == ("file", str(root / "library" / "vr_pa" / "x.py"))
    assert both["vr_pb.m"] == alone["vr_pb.m"] == ("file", str(root / "library" / "vr_pb" / "m.py"))


# Appended to the startup file: the directory `lazy` loads `.py` files through `LazyLoader` around
# the loader `{loader}`, so a package there runs its `__init__` at its first attribute read.
_LAZY_HOOK = """
import importlib.util


class OwnCode(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        with open(self.path, "rb") as opened:
            return compile(opened.read(), self.path, "exec")


_lazy = importlib.machinery.FileFinder.path_hook(
    (importlib.util.LazyLoader.factory({loader}), [".py"])
)
_LAZY = os.path.realpath({taken!r})


def _deferred(path):
    if os.path.realpath(path) != _LAZY:
        raise ImportError("a path entry this hook does not take", path=path)
    return _lazy(path)


sys.path_hooks.insert(0, _deferred)
sys.path_importer_cache.pop({taken!r}, None)
"""


@pytest.mark.parametrize(
    ("loader", "noted"),
    [
        pytest.param("OwnCode", True, id="its-code-read-with-open"),
        pytest.param(
            "importlib.machinery.SourceFileLoader", False, id="pythons-source-loader-control"
        ),
    ],
)
def test_a_package_whose_load_is_deferred_is_judged_by_the_load_a_worker_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, loader: str, noted: bool
) -> None:
    """Package `vr_lz` loads through `LazyLoader`, which runs its `__init__` at the first read of
    one of its attributes, as a worker's import of `vr_lz.m` reads its `__path__`. Where the
    loader `LazyLoader` wraps makes the code from a read with `open`, `vr_lz.m` is unmodelled,
    naming that loader; around Python's source loader, it is its file."""
    root = tmp_path.resolve()
    _helper_tree(
        root,
        {"lazy/vr_lz/__init__.py": "VALUE = 1\n", "lazy/vr_lz/m.py": "VALUE = 1\n"},
        monkeypatch,
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_LAZY_HOOK.format(loader=loader, taken=str(root / "lazy")))
    monkeypatch.setattr(sys, "path", [str(root / "lazy"), *sys.path])

    origin = _helper_confirmed(["vr_lz.m"])["vr_lz.m"]

    if noted:
        assert origin is not None and origin[0] == "unmodelled", origin
        assert "module 'vr_lz' loads through sitecustomize.OwnCode" in origin[1]
    else:
        assert origin == ("file", str(root / "lazy" / "vr_lz" / "m.py"))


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
    _helper_tree(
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

    both = _helper_confirmed(["vr_ta.x", "vr_tb.m"])
    marked = mark.read_text()
    alone = {name: _helper_confirmed([name])[name] for name in ("vr_ta.x", "vr_tb.m")}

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
    """The tree of `_helper_tree` with packages `vr_oa` and `vr_oz`, plain, and `vr_od`, whose
    `__init__` is `init`; where `path` is `new-interpreter`, a thread startup leaves running has
    every package imported in a new interpreter. The file each module of `_POSITIONS` is."""
    files = {f"library/{package}/__init__.py": "" for package in ("vr_oa", "vr_oz")}
    files["library/vr_od/__init__.py"] = init
    for name in ("vr_oa.m", "vr_od.x", "vr_oz.m"):
        files["library/" + name.replace(".", "/") + ".py"] = "VALUE = 1\n"
    _helper_tree(root, files, monkeypatch)
    if path == "new-interpreter":
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(_STARTUP_THREAD)
    library = root / "library"
    return {
        name: ("file", str(library / (name.replace(".", "/") + ".py")))
        for name in ("vr_oa.m", "vr_od.x", "vr_oz.m")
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

    confirmed = _helper_confirmed(names)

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
    their files."""
    root = tmp_path.resolve()
    mark = root / "mark"
    files = _helper_positions(
        root, _STARTING_INIT.format(mark=str(mark), waits=waits), path, monkeypatch
    )
    monkeypatch.setattr(import_origin, "GROUP_S", 3.0)
    names = _POSITIONS[position]

    started = time.monotonic()
    confirmed = _helper_confirmed(names)
    elapsed = time.monotonic() - started

    origin = confirmed.pop("vr_od.x")
    if waits:
        assert origin is not None and origin[0] == "unanswered", origin
        assert "Pivot ended this package's import" in origin[1], origin
    else:
        assert origin == files["vr_od.x"]
    assert confirmed == {name: files[name] for name in names if name != "vr_od.x"}
    assert elapsed < view_finder.CHILD_TIMEOUT_S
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
    init = root / "library" / "vr_oz" / "__init__.py"
    data = init.read_bytes()
    digest = xxhash.xxh64(data).hexdigest()
    published = cache.Published(root / "cache", read_object={digest: data}.get)
    published.add_row([digest], {})
    predicted = view_finder.OverlayRecords(
        {str(init): restored_records.record(0o100444, restored_records.digest_payload(digest))},
        (),
        view_finder.ObjectBytes(published, frozenset({digest})),
    )

    run, run_failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)
    prediction, failure = loaded_source._confirm(names, predicted, None)

    assert (run_failure, failure) == (None, None)
    assert prediction["vr_oz.m"] == run["vr_oz.m"] == (files["vr_oz.m"], False)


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
    other names get their files."""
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

    confirmed = _helper_confirmed(names)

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
    last holder closes it: `vr_od.x` is its file well before its deadline (20 s here), and the
    forked process ends with the import's process group."""
    root = tmp_path.resolve()
    mark = root / "mark"
    files = _helper_positions(root, _FORKING_INIT.format(mark=str(mark)), path, monkeypatch)
    monkeypatch.setattr(import_origin, "GROUP_S", 20.0)

    started = time.monotonic()
    confirmed = _helper_confirmed(["vr_od.x"])
    elapsed = time.monotonic() - started

    assert confirmed == {"vr_od.x": files["vr_od.x"]}
    assert elapsed < 15, elapsed
    assert not _helper_running(int(mark.read_text()))


def test_a_package_left_no_time_is_unanswered(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pivot gives the confirming interpreter 13 s, so its report is due 3 s after Pivot starts
    it. `vr_od`'s import waits forever and is ended when the report is due; `vr_oz` is left no
    time to run: both are unanswered, and the interpreter reports before Pivot ends it."""
    root = tmp_path.resolve()
    _helper_positions(root, "import time\ntime.sleep(3600)\n", "copy", monkeypatch)
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 13)

    reports, failure = loaded_source._confirm(
        ["vr_od.x", "vr_oz.m"], view_finder.OverlayRecords({}, (), None), None
    )

    assert failure is None
    assert reports["vr_od.x"][0] is not None and reports["vr_od.x"][0][0] == "unanswered"
    assert reports["vr_oz.m"] == (
        ("unanswered", "Pivot had no time left to import this package"),
        False,
    )


def test_a_slow_startup_leaves_no_import_running_past_pivots_timeout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup takes 2 s, and Pivot gives the confirming interpreter 16 s. `vr_od`'s import
    starts a process, then waits forever. Its deadline counts from Pivot's start of the
    interpreter, not from the end of startup, so the import's process group is killed and the
    report written before Pivot's timeout: the confirmation stands and the started process does
    not outlive it."""
    root = tmp_path.resolve()
    mark = root / "mark"
    _helper_positions(root, _STARTING_INIT.format(mark=str(mark), waits=True), "copy", monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write("import time\ntime.sleep(2)\n")
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 16)

    reports, failure = loaded_source._confirm(
        ["vr_od.x"], view_finder.OverlayRecords({}, (), None), None
    )

    assert failure is None
    assert reports["vr_od.x"][0] is not None and reports["vr_od.x"][0][0] == "unanswered"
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

    confirmed = _helper_confirmed(_POSITIONS["first"])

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

    confirmed = _helper_confirmed(["vr_od.x"])

    assert mark.read_text() == repr(("0", 0))
    assert confirmed == {"vr_od.x": files["vr_od.x"]}


_RAISING_INIT = "__path__.append('elsewhere')\nraise RuntimeError('init fails')\n"


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "deferred-by-lazyloader"])
def test_a_package_whose_init_raises_leaves_its_names_unknown_eager_or_deferred(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, lazy: bool
) -> None:
    """`vr_rd`'s `__init__` extends its `__path__`, then raises, so a worker's `import vr_rd.m`
    raises. `vr_rd.m` is unknown, naming that error, whether `vr_rd` loads eagerly or through
    `LazyLoader`, whose run of `__init__` leaves the module half run and readable."""
    root = tmp_path.resolve()
    directory = "lazy" if lazy else "library"
    _helper_tree(
        root,
        {f"{directory}/vr_rd/__init__.py": _RAISING_INIT, f"{directory}/vr_rd/m.py": "VALUE = 1\n"},
        monkeypatch,
    )
    if lazy:
        with (root / "startup" / "sitecustomize.py").open("a") as startup:
            startup.write(
                _LAZY_HOOK.format(
                    loader="importlib.machinery.SourceFileLoader", taken=str(root / "lazy")
                )
            )
        monkeypatch.setattr(sys, "path", [str(root / "lazy"), *sys.path])

    assert _helper_confirmed(["vr_rd.m"]) == {"vr_rd.m": ("unknown", "RuntimeError: init fails")}


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "deferred-by-lazyloader"])
def test_the_reporter_in_this_process_leaves_a_raising_packages_names_unknown(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, lazy: bool
) -> None:
    """`import_origin.report_worker_origins`, made in this process and importing there
    (`import_origin.HERE`), for `vr_re.m`, whose package's `__init__` extends its `__path__`, then
    raises: unknown, naming that error, whether `vr_re` loads eagerly or through `LazyLoader`."""
    entry = tmp_path.resolve() / "entry"
    (entry / "vr_re").mkdir(parents=True)
    (entry / "vr_re" / "__init__.py").write_text(_RAISING_INIT)
    (entry / "vr_re" / "m.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(sys, "path_hooks", list(sys.path_hooks))
    if lazy:
        # Typeshed types `factory` as taking a loader, where it takes a loader class.
        factory = cast(
            "Callable[[type], type[importlib.machinery.SourceFileLoader]]",
            importlib.util.LazyLoader.factory,
        )
        loader = factory(importlib.machinery.SourceFileLoader)
        sys.path_hooks.insert(0, importlib.machinery.FileFinder.path_hook((loader, [".py"])))
    stdin = "\0".join(
        [
            import_origin.HERE,
            "1",
            "vr_re.m",
            *import_origin.environment_fields({}),
            *restored_records.fields({}, None),
            str(entry),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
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
    try:
        import_origin.report_worker_origins(
            write_fd, restored_load, restored_records, path_walk, restored_archive
        )
    finally:
        for name in ("vr_re", "vr_re.m"):
            sys.modules.pop(name, None)
    with os.fdopen(read_fd) as report:
        envelope = cast("dict[str, object]", ast.literal_eval(report.read()))

    assert envelope["origins"] == {"vr_re.m": (("unknown", "RuntimeError: init fails"), False)}


def _helper_refused_fork() -> int:
    raise BlockingIOError(11, "Resource temporarily unavailable")


@pytest.mark.parametrize(
    ("threads", "environ", "why"),
    [
        pytest.param(
            1, {}, "Pivot could not fork this interpreter (BlockingIOError", id="fork-refused"
        ),
        pytest.param(
            2,
            {"": "x"},
            "Pivot could not start a new interpreter (ValueError",
            id="environment-entry-with-no-name",
        ),
    ],
)
def test_a_package_whose_process_cannot_start_is_unanswered(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    threads: int,
    environ: dict[str, str],
    why: str,
) -> None:
    """`import_origin.report_worker_origins`, made in this process, where no process of it can
    start: a fork the system refuses, or a new interpreter `os.posix_spawn` refuses for an
    environment entry with no name. Each package's names are unanswered, naming why, and the
    descriptors made for each process are closed."""
    entry = tmp_path.resolve() / "entry"
    for package in ("vr_sa", "vr_sb"):
        (entry / package).mkdir(parents=True)
        (entry / package / "__init__.py").write_text("")
        (entry / package / "m.py").write_text("VALUE = 1\n")
    stdin = "\0".join(
        [
            "2",
            "vr_sa.m",
            "vr_sb.m",
            *import_origin.deadline_fields(60),
            *import_origin.environment_fields(environ),
            *restored_records.fields({}, None),
            str(entry),
        ]
    )
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(os.fsencode(stdin))))
    monkeypatch.setattr(import_origin, "_threads", lambda: threads)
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
    opened = sorted(os.listdir("/proc/self/fd"))
    read_fd, write_fd = os.pipe()
    import_origin.report_worker_origins(
        write_fd, restored_load, restored_records, path_walk, restored_archive
    )
    with os.fdopen(read_fd) as report:
        envelope = cast("dict[str, object]", ast.literal_eval(report.read()))

    assert sorted(os.listdir("/proc/self/fd")) == opened
    origins = cast("dict[str, tuple[tuple[str, ...], bool]]", envelope["origins"])
    assert sorted(origins) == ["vr_sa.m", "vr_sb.m"]
    for origin, at_start in origins.values():
        assert (origin[0], origin[1].startswith(why), at_start) == ("unanswered", True, False)


@pytest.mark.parametrize(
    "noted",
    [
        pytest.param(True, id="a-loader-pivot-cannot-measure"),
        pytest.param(False, id="pythons-own-loader-control"),
    ],
)
def test_a_refusal_left_unconfirmed_by_a_loader_can_be_resolved_by_loading_through_python(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, noted: bool
) -> None:
    """The program holds `vr_nm.y` from `program`. A plain spec lookup finds `noted/vr_nm/y.py`,
    but importing its package extends the search path to `program`. A loader Pivot cannot
    measure leaves that confirmation unmodelled and the check refuses, naming the loader.
    Replacing that loader with Python's own source loader lets the confirming import see the
    held module's file and accept it. Python's own loader from the outset is the control."""
    root = tmp_path.resolve()
    for directory, value in (("program", 1), ("noted", 2)):
        (root / directory / "vr_nm").mkdir(parents=True)
        (root / directory / "vr_nm" / "__init__.py").write_text(
            f"__path__.insert(0, {str(root / 'program' / 'vr_nm')!r})\n"
        )
        (root / directory / "vr_nm" / "y.py").write_text(f"VALUE = {value}\n")
    startup = root / "startup"
    startup.mkdir()
    if noted:
        (startup / "sitecustomize.py").write_text(_NOTED_HOOK.format(taken=str(root / "noted")))
    monkeypatch.setenv("PYTHONPATH", str(startup))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path_importer_cache", dict(sys.path_importer_cache))
    library = list(sys.path)
    monkeypatch.setattr(sys, "path", [str(root / "program"), *library])
    importlib.invalidate_caches()
    try:
        held = {name: importlib.import_module(name) for name in ("vr_nm", "vr_nm.y")}
        monkeypatch.setattr(loaded_source, "_held", held)
        monkeypatch.setattr(sys, "path", [str(root / "noted"), *library])
        monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
        monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())
        if noted:
            with (
                pytest.raises(exceptions.StageDefinitionError) as raised,
                fingerprint.stage_fingerprint_scope("p/s", None),
            ):
                loaded_source.check_worker_imports({"module:vr_nm.y": ""}, ())
            message = str(raised.value)
            assert "module 'vr_nm' loads through sitecustomize.OwnData" in message
            assert "Python's own file loaders" in message.partition("Fix: ")[2]
            (startup / "sitecustomize.py").write_text("")
            loaded_source._confirmed.clear()
        with fingerprint.stage_fingerprint_scope("p/s", None):
            loaded_source.check_worker_imports({"module:vr_nm.y": ""}, ())
    finally:
        for name in ("vr_nm.y", "vr_nm"):
            sys.modules.pop(name, None)
