"""Site's startup in the interpreter that confirms where a worker imports each module
(`import_origin.report_worker_origins`, started by `loaded_source._confirm`): it runs as a
worker's start runs it, through the run's earlier writes, with a worker's flags, judges a loader
note by the code that made it, and marks only what it imported as startup's. Site's startup run
through the overlay in a plain `-S` child is covered in `test_run_site.py`."""

import ast
import json
import os
import pathlib
import stat
import subprocess
import sys
from typing import cast

import pytest

from pivot import (
    import_origin,
    loaded_source,
    origin_processes,
    restored_records,
    view_finder,
)
from tests import editable_finders
from tests import test_import_origin as origins
from tests import test_import_origin_processes as processes_rows
from tests import test_restored_load as restored_rows

# Appended to the startup file: module `vr_ns` imported from the search path entry `entry`.
_STARTUP_IMPORT = """
sys.path.append({entry!r})
import vr_ns
"""


@pytest.mark.parametrize("kind", ["namespace", "file"])
def test_a_module_startup_imports_is_found_as_the_runs_earlier_writes_leave_its_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Startup imports `vr_ns`, a namespace package or a module file, from the search path entry
    `link`, a link to `old`, which the run's earlier writes point at `new`; both hold `vr_ns`.
    A prediction's startup finds the module where the run's does, in `new`: through the link
    as those writes leave it."""
    root = tmp_path.resolve()
    origins._helper_tree(root, {}, monkeypatch)
    for directory in ("old", "new"):
        if kind == "namespace":
            (root / directory / "vr_ns").mkdir(parents=True)
        else:
            (root / directory).mkdir()
            (root / directory / "vr_ns.py").write_text("VALUE = 1\n")
    link = root / "link"
    link.symlink_to(root / "old")
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_IMPORT.format(entry=str(link)))
    monkeypatch.setattr(sys, "path", [*sys.path, str(link)])
    predicted = view_finder.OverlayRecords(
        {str(link): restored_records.record(stat.S_IFLNK | 0o777, link=str(root / "new"))},
        (),
        None,
    )

    prediction, failure = loaded_source._confirm(["vr_ns"], predicted, None)
    link.unlink()
    link.symlink_to(root / "new")
    run, run_failure = loaded_source._confirm(
        ["vr_ns"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    placed = root / "new" / ("vr_ns" if kind == "namespace" else "vr_ns.py")
    assert prediction["vr_ns"] == run["vr_ns"] == ((kind, str(placed)), True)


# Appended to the startup file: the site directory `sites`, whose `.pth` files startup reads,
# then an import of `vr_px`, which a path entry of one of them makes possible.
_STARTUP_SITE = """
import site

site.addsitedir({sites!r})
try:
    import vr_px
except ImportError:
    pass
"""


@pytest.mark.parametrize("name", ["vr_px", "vr_pi"], ids=["path-entry", "import-line"])
def test_a_pth_file_the_runs_writes_add_is_read_by_startup_as_the_run_reads_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """The run's earlier writes add `vr_extra.pth` to the site directory `sites` that startup
    adds: a path entry to `extra`, from which startup then imports `vr_px`, or an import line
    that imports `vr_pi` from `extra`. A prediction's startup lists that directory and reads
    that `.pth` file as the run's does, so the module is startup's, from `extra`, in both."""
    root = tmp_path.resolve()
    extra = root / "extra"
    origins._helper_tree(
        root, {"extra/vr_px.py": "VALUE = 1\n", "extra/vr_pi.py": "VALUE = 1\n"}, monkeypatch
    )
    sites = root / "sites"
    sites.mkdir()
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(_STARTUP_SITE.format(sites=str(sites)))
    pth = sites / "vr_extra.pth"
    if name == "vr_px":
        text = f"{extra}\n"
    else:
        text = f"import sys; sys.path.append({str(extra)!r}); import vr_pi\n"
    pth.write_text(text)
    predicted = origins._helper_restored(root, {pth: lambda: None})
    pth.unlink()

    prediction, failure = loaded_source._confirm([name], predicted, None)
    pth.write_text(text)
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        [name], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run == {name: (("file", str(extra / f"{name}.py")), True)}


def test_a_module_startup_imports_through_an_editable_finder_startup_installs_is_placed_by_the_writes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `.pth` file of a site directory startup adds installs setuptools' editable finder of
    `vr_ed`, which maps it to the package `mapped/vr_ed`, then startup imports `vr_ed`. The run's
    earlier writes restore that package's `__init__.py`: a prediction's startup imports it
    through that finder as those writes leave it, as the run's startup does, so `vr_ed` is
    startup's in both."""
    root = tmp_path.resolve()
    origins._helper_tree(root, {"mapped/vr_ed/__init__.py": "VALUE = 1\n"}, monkeypatch)
    init = root / "mapped" / "vr_ed" / "__init__.py"
    installed = editable_finders.setuptools_site(
        root / "editable", "vr-ed", {"vr_ed": str(init.parent)}
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(f"\n{installed}try:\n    import vr_ed\nexcept ImportError:\n    pass\n")
    predicted = origins._helper_restored(root, {init: lambda: None})
    init.unlink()

    prediction, failure = loaded_source._confirm(["vr_ed"], predicted, None)
    init.write_text("VALUE = 1\n")
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        ["vr_ed"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run == {"vr_ed": (("file", str(init)), True)}


def test_the_confirming_interpreter_writes_no_bytecode_where_startup_turned_writes_off(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Startup turns bytecode writes off (`sys.dont_write_bytecode`), so a worker's import of
    `vr_bc.m` caches no bytecode beside `vr_bc`; neither does the confirming interpreter's
    import of `vr_bc`."""
    root = tmp_path.resolve()
    origins._helper_tree(
        root, {"library/vr_bc/__init__.py": "", "library/vr_bc/m.py": ""}, monkeypatch
    )
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE")
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write("\nsys.dont_write_bytecode = True\n")

    confirmed = origins._helper_confirmed(["vr_bc.m"])

    assert confirmed == {"vr_bc.m": ("file", str(root / "library" / "vr_bc" / "m.py"))}
    assert not (root / "library" / "vr_bc" / "__pycache__").exists()


# Appended to `mark`, a line of JSON from each code that runs it: what it reads of the
# interpreter's flags, and whether a Python child it starts gets `-S`, through `subprocess` and
# through `multiprocessing`.
FLAGS_WRITTEN = """
import json
import multiprocessing.spawn
import subprocess
import sys

with open({mark!r}, "a") as marked:
    marked.write(json.dumps({{
        "no_site": sys.flags.no_site,
        "optimize": sys.flags.optimize,
        "subprocess": "-S" in subprocess._args_from_interpreter_flags(),
        "multiprocessing": "-S" in multiprocessing.spawn.get_command_line(),
    }}) + "\\n")
"""


@pytest.mark.parametrize(
    ("thread", "written_each"),
    [
        pytest.param("", 2, id="a-forked-copy-imports-the-package"),
        pytest.param(processes_rows._STARTUP_THREAD, 3, id="a-new-interpreter-imports-the-package"),
    ],
)
def test_startup_and_a_package_read_a_workers_flags_in_the_run_and_a_prediction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, thread: str, written_each: int
) -> None:
    """The `sitecustomize` and `vr_fl`'s `__init__` each write to `mark` what they read of the
    interpreter's flags, and whether a Python child they start gets `-S`. Every interpreter starts
    with `PYTHONOPTIMIZE=1`. The confirming interpreter, which starts with `-S`, reads a worker's
    flags from startup on, in a prediction and in the run: `no_site` 0, `optimize` 1, and no
    `-S` for a child started through `subprocess` or `multiprocessing`. So does the process
    `vr_fl` is imported in: a forked copy, or, where startup left a thread running, a new
    interpreter (a package group's), which runs startup again."""
    root = tmp_path.resolve()
    mark = root / "mark"
    written = FLAGS_WRITTEN.format(mark=str(mark))
    origins._helper_tree(
        root, {"library/vr_fl/__init__.py": written, "library/vr_fl/m.py": ""}, monkeypatch
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(written + thread)
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    restored = root / "library" / "vr_fl" / "m.py"
    predicted = origins._helper_restored(root, {restored: lambda: None})

    prediction = origins._helper_confirmed(["vr_fl.m"], predicted)
    run = origins._helper_confirmed(["vr_fl.m"])

    assert prediction == run == {"vr_fl.m": ("file", str(restored))}
    worker = {"no_site": 0, "optimize": 1, "subprocess": False, "multiprocessing": False}
    lines = [json.loads(line) for line in mark.read_text().splitlines()]
    assert (len(lines), [line for line in lines if line != worker]) == (2 * written_each, []), lines


@pytest.mark.parametrize(
    "startup",
    [
        pytest.param(
            "if sys.flags.no_site:\n    import colorsys\nelse:\n    import vr_sc\n",
            id="startup-branches-on-no-site",
        ),
        pytest.param("import vr_sc\n", id="startup-imports-the-modules-of-a-start-with-site"),
    ],
)
def test_startup_reads_the_flags_of_an_interpreter_that_ran_site(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, startup: str
) -> None:
    """The `sitecustomize` imports `vr_sc` where `sys.flags.no_site` reads 0, as in a worker, or
    imports it whatever the flags read (control). The confirming interpreter, which starts with
    `-S`, runs site's startup with a worker's flags, so `vr_sc` is startup's in both."""
    root = tmp_path.resolve()
    origins._helper_tree(root, {"startup/vr_sc.py": "VALUE = 1\n"}, monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as written:
        written.write("\n" + startup)

    reports, failure = loaded_source._confirm(
        ["vr_sc"], view_finder.OverlayRecords({}, (), None), None
    )

    assert failure is None
    assert reports == {"vr_sc": (("file", str(root / "startup" / "vr_sc.py")), True)}


@pytest.mark.parametrize(
    ("restored", "text"),
    [
        pytest.param("types.py", "VALUE = 1\n", id="types-a-helper-imports"),
        pytest.param(
            "encodings/__init__.py",
            "raise RuntimeError('replaced')\n",
            id="encodings-the-interpreters-start-imports",
        ),
    ],
)
@pytest.mark.parametrize("placed", ["the-working-directory", "a-directory-pythonpath-names"])
def test_a_module_a_restore_leaves_on_the_start_path_does_not_replace_a_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, placed: str, restored: str, text: str
) -> None:
    """The run's earlier writes restore `types.py`, which the confirming interpreter's helpers
    import, or an `encodings` that raises, which an interpreter's own start imports, into the
    working directory, the interpreter's own search path entry under `-c`, or into `src`, which
    `PYTHONPATH` names. It starts without `PYTHONPATH` and loads its own helpers with its own
    entry off its search path, so the file replaces none of them, and it confirms where `json`
    comes from in the prediction, where the disk lacks the file, and in the run, where it
    stands, alike."""
    root = tmp_path.resolve()
    origins._helper_tree(root, {}, monkeypatch)
    monkeypatch.chdir(root)
    directory = root
    if placed == "a-directory-pythonpath-names":
        directory = root / "src"
        monkeypatch.setenv(
            "PYTHONPATH", os.pathsep.join((str(directory), os.environ["PYTHONPATH"]))
        )
    shadow = directory / restored
    shadow.parent.mkdir(parents=True, exist_ok=True)
    shadow.write_text(text)
    predicted = origins._helper_restored(root, {shadow: lambda: None})
    shadow.unlink()

    prediction, failure = loaded_source._confirm(["json"], predicted, None)
    shadow.write_text(text)
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        ["json"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run
    origin, _started = run["json"]
    assert origin == ("file", os.path.realpath(json.__file__)), origin


@pytest.mark.parametrize("case", list(restored_rows._THREAD_NOTES))
def test_a_threads_note_is_judged_by_the_code_that_thread_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """`vr_pk`'s `__init__` leads to an import of `vr_tn` through `OwnData`, a loader Pivot
    cannot measure, on a thread of its own (`test_restored_load._THREAD_NOTES`): a thread the
    `sitecustomize` started, while startup or that `__init__` waits for it, or a thread or an
    executor task of `vr_pk`'s. Where the thread runs startup's code alone, the note is startup's,
    whose imports a worker's start takes as they are, and the confirming interpreter answers
    `vr_pk.m` with its file; where it runs `vr_pk`'s code, `vr_pk.m` is unmodelled, naming
    `vr_tn`'s loader; in a prediction and in the run alike."""
    root = tmp_path.resolve()
    module = root / "library" / "vr_pk" / "m.py"
    startup, waiting, counts = restored_rows._helper_thread_note(case, "vr_tn", "vr_pk")
    origins._helper_tree(
        root,
        {
            "noted/vr_tn.py": "VALUE = 1\n",
            "library/vr_pk/__init__.py": waiting,
            "library/vr_pk/m.py": "VALUE = 1\n",
        },
        monkeypatch,
    )
    with (root / "startup" / "sitecustomize.py").open("a") as written:
        written.write(f"sys.path.append({str(root / 'noted')!r})\n" + startup)
    predicted = origins._helper_restored(root, {module: lambda: None})

    prediction = origins._helper_confirmed(["vr_pk.m"], predicted)
    run = origins._helper_confirmed(["vr_pk.m"])

    assert prediction == run, (prediction, run)
    origin = run["vr_pk.m"]
    if counts:
        assert origin is not None and origin[0] == "unmodelled", origin
        assert restored_rows._helper_named(
            "vr_tn", "OwnData", "get_data", owner="sitecustomize"
        ) in str(origin[1]), origin
    else:
        assert origin == ("file", str(module))


@pytest.mark.parametrize("case", list(restored_rows._PLAIN_THREAD_NOTES))
def test_a_threads_note_is_judged_by_the_frames_its_stack_shows(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """`vr_pk`'s `__init__` waits for a thread that imports `vr_tn` from `noted`, which the
    `sitecustomize` loads through `OwnData`, a loader Pivot cannot measure
    (`test_restored_load._PLAIN_THREAD_NOTES`): a thread `vr_pk` starts that runs only C code, or
    whose target is `importlib.import_module`, which this interpreter's program imported before
    startup and startup did not, makes a note that counts, so `vr_pk.m` is unmodelled, naming
    `vr_tn`'s loader, as in a probe child; a thread whose target is the `sitecustomize`'s function
    makes startup's note, and `vr_pk.m` is its file. A thread startup starts on
    `importlib.import_module`, where startup imports `importlib.abc`, makes a note that counts
    here, though a probe child drops it, since this interpreter's program imported `importlib`
    before startup (the gap `restored_load.Overlay.run_startup` names). In a prediction and in
    the run alike."""
    root = tmp_path.resolve()
    module = root / "library" / "vr_pk" / "m.py"
    note = restored_rows._PLAIN_THREAD_NOTES[case]
    origins._helper_tree(
        root,
        {
            "noted/vr_tn.py": "VALUE = 1\n",
            "library/vr_pk/__init__.py": note.waiting.replace("MODULE", "vr_tn"),
            "library/vr_pk/m.py": "VALUE = 1\n",
        },
        monkeypatch,
    )
    (root / "startup" / "sitecustomize.py").write_text(
        restored_rows._helper_plain_noted_hook(root / "noted", "vr_tn", "vr_pk", note.added)
    )
    predicted = origins._helper_restored(root, {module: lambda: None})

    prediction = origins._helper_confirmed(["vr_pk.m"], predicted)
    run = origins._helper_confirmed(["vr_pk.m"])

    assert prediction == run, (prediction, run)
    origin = run["vr_pk.m"]
    if note.counts_in_the_confirming_interpreter:
        assert origin is not None and origin[0] == "unmodelled", origin
        assert restored_rows._helper_named(
            "vr_tn", "OwnData", "get_data", owner="sitecustomize"
        ) in str(origin[1]), origin
    else:
        assert origin == ("file", str(module))


def test_only_a_module_sites_startup_imported_is_marked_as_startups(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The confirming interpreter marks a module as one startup imported only where site's
    startup imported it: `vr_sc`, which the `sitecustomize` imports. `argparse`, which a worker's
    start imports after site's startup, and `importlib.util`, which loading Pivot's own files
    imports, are not marked."""
    root = tmp_path.resolve()
    origins._helper_tree(root, {"startup/vr_sc.py": "VALUE = 1\n"}, monkeypatch)
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write("\nimport vr_sc\n")
    names = ["argparse", "importlib.util", "vr_sc"]

    reports, failure = loaded_source._confirm(names, view_finder.OverlayRecords({}, (), None), None)

    assert failure is None
    assert reports["vr_sc"] == (("file", str(root / "startup" / "vr_sc.py")), True)
    assert {name: started for name, (_origin, started) in reports.items()} == {
        "argparse": False,
        "importlib.util": False,
        "vr_sc": True,
    }


def test_the_reporter_that_imports_each_package_itself_marks_only_what_sites_startup_imported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`import_origin.report_worker_origins` given `import_origin.HERE`, under which it imports
    each package itself, in its own interpreter, run as a package group's new interpreter runs
    it: by Pivot's confirming program, started with `-S`, the start under which it runs site's
    startup itself. The `sitecustomize` adds the site directory `sites`, whose `.pth` import line
    imports `vr_st`: the reporter marks `vr_st` as startup's, and not `argparse`, which the
    program imports after startup, as a worker's start does."""
    root = tmp_path.resolve()
    startup, sites = root / "startup", root / "sites"
    for directory in (startup, sites):
        directory.mkdir()
    (startup / "sitecustomize.py").write_text(f"import site\n\nsite.addsitedir({str(sites)!r})\n")
    (sites / "zz_vr.pth").write_text("import vr_st\n")
    (sites / "vr_st.py").write_text("VALUE = 1\n")
    monkeypatch.chdir(root)
    env = view_finder.worker_environment({**os.environ, "PYTHONPATH": str(startup)})

    report, failure = view_finder.overlay_child(
        [
            sys.executable,
            "-S",
            "-c",
            loaded_source._CONFIRM_PROGRAM,
            origin_processes.__file__,
            import_origin.__file__,
        ],
        view_finder.OverlayRecords({}, (), None),
        [import_origin.HERE, "2", "vr_st", "argparse", *import_origin.environment_fields(env)],
        [str(sites)],
        env=env,
    )

    assert failure is None
    assert report is not None
    reported = cast("dict[str, tuple[import_origin.Origin | None, bool]]", report["origins"])
    assert reported["vr_st"] == (("file", str(sites / "vr_st.py")), True)
    assert {name: started for name, (_origin, started) in reported.items()} == {
        "vr_st": True,
        "argparse": False,
    }


# The `usercustomize` of the parity row below, the last code site's startup runs: what that
# startup left, as JSON, in the file `VR_SHOWN` names, with, in the confirming interpreter, the
# locals of `restored_load.Overlay.run_startup`, whose `before` holds the modules held when site's
# startup began (None in a normal start): the confirming program imports `io`, `os` and `site`,
# then its own helpers' modules, before startup runs, so no module of startup's own marks where
# its imports end, and the modules held when `sitecustomize` ran include those `.pth` lines loaded.
_STARTUP_SHOWN = """\
import json
import os
import site
import sys

frame = sys._getframe()
while frame is not None and frame.f_code.co_name != "run_startup":
    frame = frame.f_back
with open(os.environ["VR_SHOWN"], "w") as shown:
    json.dump({
        "path": sys.path,
        "no_user_site": sys.flags.no_user_site,
        "enable_user_site": site.ENABLE_USER_SITE,
        "modules": {
            name: module.__file__ for name, module in list(sys.modules.items())
            if isinstance(getattr(module, "__file__", None), str)
        },
        "run_startup": None if frame is None else {
            name: sorted(value) if name == "before" else repr(value)
            for name, value in frame.f_locals.items()
        },
    }, shown)
"""

# The `.pth` lines and the search path entries before `startup` of each start the parity row
# compares: `{extra}`, `{long}` (a name longer than the system takes) and `{locked}` (under a
# directory this user cannot search) are filled in by the row.
_PARITY_CASES: dict[str, tuple[list[str], list[str]]] = {
    "plain": (["{extra}", "import vr_pp"], []),
    "over-long-path-line": (["{long}", "{extra}", "import vr_pp"], []),
    "unsearchable-path-line": (["{locked}", "{extra}", "import vr_pp"], []),
    "addsitedir-beside-an-unsearchable-entry": (["{extra}", "import vr_pp"], ["{locked}"]),
    "addsitedir-beside-an-over-long-entry": (["{extra}", "import vr_pp"], ["{long}"]),
}


_AS_ROOT = pytest.mark.skipif(
    os.geteuid() == 0, reason="root searches a directory whatever its modes"
)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, marks=[_AS_ROOT] if "unsearchable" in case else [])
        for case in _PARITY_CASES
    ],
)
def test_site_startup_through_an_overlay_of_no_writes_leaves_what_a_normal_one_does(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Startup reads a `sitecustomize` that turns user site directories on, adds the site
    directory `sites`, then imports `vr_sc`. The `.pth` file there adds the path entry `extra`
    and imports `vr_pp`, after a path line that names no directory this user can reach (a name
    longer than the system takes, or one under a directory it cannot search), or with such an
    entry on the search path before `site.addsitedir` reads it: a normal start skips that line
    or entry. Site then runs the `usercustomize` beside it, which writes what startup left. The
    working directory, the root, also holds `ast.py`, a copy of the library's, which the
    confirming program's helpers import. With no write touching anything, the confirming
    interpreter `loaded_source._confirm` starts (`-S`, then site's startup through the overlay)
    leaves what a normal interpreter of this environment leaves: the same `sys.path` and user
    site settings, each module a normal startup imports, from the same file, no other module but
    those it held before site's startup began (a module a `.pth` line of the interpreter's own
    site directories loads is so compared too), and no module of the root's but a normal
    start's; and it marks `vr_sc` and `vr_pp` as startup's."""
    root = tmp_path.resolve()
    startup, sites, extra, locked = (
        root / name for name in ("startup", "sites", "extra", "locked")
    )
    for directory in (startup, sites, extra, locked / "inner"):
        directory.mkdir(parents=True)
    lines, entries = _PARITY_CASES[case]
    named = {"extra": extra, "long": root / ("x" * 300), "locked": locked / "inner"}
    (startup / "sitecustomize.py").write_text(
        "import site\n\n"
        + f"site.ENABLE_USER_SITE = True\nsite.addsitedir({str(sites)!r})\nimport vr_sc\n"
    )
    (startup / "usercustomize.py").write_text(_STARTUP_SHOWN)
    (startup / "vr_sc.py").write_text("VALUE = 1\n")
    (sites / "zz_vr.pth").write_text("".join(line.format(**named) + "\n" for line in lines))
    (sites / "vr_pp.py").write_text("VALUE = 1\n")
    (root / "ast.py").write_bytes(pathlib.Path(ast.__file__).read_bytes())
    entries = [entry.format(**named) for entry in entries]
    monkeypatch.chdir(root)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*entries, str(startup)]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())

    locked.chmod(0)
    try:
        subprocess.run(
            [sys.executable, "-c", "pass"],
            env={**os.environ, "VR_SHOWN": str(root / "normal.json")},
            check=True,
        )
        monkeypatch.setenv("VR_SHOWN", str(root / "confirming.json"))
        reports, failure = loaded_source._confirm(
            ["vr_sc", "vr_pp"], view_finder.OverlayRecords({}, (), None), None
        )
    finally:
        locked.chmod(0o755)

    assert failure is None
    assert reports == {
        "vr_sc": (("file", str(startup / "vr_sc.py")), True),
        "vr_pp": (("file", str(sites / "vr_pp.py")), True),
    }
    normal, through = (
        json.loads((root / name).read_text()) for name in ("normal.json", "confirming.json")
    )
    assert str(extra) in normal["path"]
    assert {key: through[key] for key in ("path", "no_user_site", "enable_user_site")} == {
        key: normal[key] for key in ("path", "no_user_site", "enable_user_site")
    }
    assert {name: through["modules"].get(name) for name in normal["modules"]} == normal["modules"]
    # The confirming program and Pivot's own files, which a worker's start does not load, import
    # their modules before startup runs: the modules held when site's startup began are set
    # aside, and every other module the confirming interpreter holds is one a normal start holds,
    # from the same file.
    started = cast("dict[str, object] | None", through["run_startup"])
    assert normal["run_startup"] is None
    assert started is not None, "the confirming interpreter ran site's startup in no run_startup"
    assert "before" in started, (
        "restored_load.Overlay.run_startup no longer holds the modules held when site's startup"
        + f" began as `before`; its locals: {sorted(started)}"
    )
    aside = set(cast("list[str]", started["before"]))
    assert {name: file for name, file in through["modules"].items() if name not in aside} == {
        name: file for name, file in normal["modules"].items() if name not in aside
    }
    # A module those imports take from the root is no module of a worker's start, aside or not.
    assert {name for name, file in through["modules"].items() if file.startswith(str(root))} == {
        name for name, file in normal["modules"].items() if file.startswith(str(root))
    }
