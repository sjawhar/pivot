"""Site's startup in the interpreter that confirms where a worker imports each module
(`import_origin.report_worker_origins`, started by `loaded_source._confirm`) and in each child
Pivot starts with `-S` (`restored_load.run_site`): it runs as a worker's start runs it, through
the run's earlier writes, with a worker's flags, and marks only what it imported as startup's."""

import ast
import contextlib
import io
import json
import os
import pathlib
import posix
import site
import stat
import subprocess
import sys
from typing import cast

import pytest

from pivot import (
    import_origin,
    loaded_source,
    origin_processes,
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot.storage import cache, lock, workspace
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


@pytest.mark.parametrize("placed", ["the-working-directory", "a-directory-pythonpath-names"])
def test_a_module_a_restore_leaves_on_the_start_path_does_not_replace_a_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, placed: str
) -> None:
    """The run's earlier writes restore `types.py` into the working directory, the confirming
    interpreter's own search path entry under `-c`, or into `src`, which `PYTHONPATH` names: it
    loads its own helpers with both off its search path, so the file replaces none of them, and
    it confirms where `json` comes from in the prediction, where the disk lacks the file, and in
    the run, where it stands, alike."""
    root = tmp_path.resolve()
    origins._helper_tree(root, {}, monkeypatch)
    monkeypatch.chdir(root)
    directory = root
    if placed == "a-directory-pythonpath-names":
        directory = root / "src"
        directory.mkdir()
        monkeypatch.setenv(
            "PYTHONPATH", os.pathsep.join((str(directory), os.environ["PYTHONPATH"]))
        )
    shadow = directory / "types.py"
    shadow.write_text("VALUE = 1\n")
    predicted = origins._helper_restored(root, {shadow: lambda: None})
    shadow.unlink()

    prediction, failure = loaded_source._confirm(["json"], predicted, None)
    shadow.write_text("VALUE = 1\n")
    loaded_source._confirmed.clear()
    run, run_failure = loaded_source._confirm(
        ["json"], view_finder.OverlayRecords({}, (), None), None
    )

    assert (failure, run_failure) == (None, None)
    assert prediction == run
    origin, _started = run["json"]
    assert origin == ("file", os.path.realpath(json.__file__)), origin


@pytest.mark.parametrize(
    "after",
    [
        pytest.param("", id="while-startup-waits-for-it"),
        pytest.param("vr_pk", id="while-the-package-asked-waits-for-it"),
    ],
)
def test_a_note_of_a_thread_startup_started_counts_for_no_name_whenever_it_is_made(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    """The `sitecustomize` starts a thread that imports `vr_tn` through `OwnData`, a loader Pivot
    cannot measure: while startup waits for it, or once `vr_pk`, whose `__init__` waits for it,
    is imported (in a new interpreter of its own, as startup left that thread running). The note
    is the code of startup's either way, whose imports a worker's start takes as they are: the
    confirming interpreter answers `vr_pk.m` with its file, in a prediction and in the run."""
    root = tmp_path.resolve()
    module = root / "library" / "vr_pk" / "m.py"
    origins._helper_tree(
        root,
        {
            "noted/vr_tn.py": "VALUE = 1\n",
            "library/vr_pk/__init__.py": restored_rows._STARTUP_THREAD_WAITER,
            "library/vr_pk/m.py": "VALUE = 1\n",
        },
        monkeypatch,
    )
    with (root / "startup" / "sitecustomize.py").open("a") as startup:
        startup.write(
            f"sys.path.append({str(root / 'noted')!r})\n"
            + restored_rows._STARTUP_THREAD_IMPORT.format(module="vr_tn", after=after)
        )
    predicted = origins._helper_restored(root, {module: lambda: None})

    prediction = origins._helper_confirmed(["vr_pk.m"], predicted)
    run = origins._helper_confirmed(["vr_pk.m"])

    assert prediction == run == {"vr_pk.m": ("file", str(module))}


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
        [import_origin.HERE, "2", "vr_st", "argparse", *import_origin.environment_fields({})],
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


# The `usercustomize` of `test_site_startup_through_an_overlay_of_no_writes_leaves_what_a_normal_one_does`,
# the last code site's startup runs: what that startup left, as JSON, in the file `VR_SHOWN` names,
# with the modules held before startup ran: those `sys.modules` lists up to `site`, the last module
# `restored_load.run_site` imports before it runs startup (a normal start runs it inside `site`'s
# import).
_STARTUP_SHOWN = """\
import json
import os
import site
import sys

held = list(sys.modules)
with open(os.environ["VR_SHOWN"], "w") as shown:
    json.dump({
        "path": sys.path,
        "no_user_site": sys.flags.no_user_site,
        "enable_user_site": site.ENABLE_USER_SITE,
        "modules": {
            name: module.__file__ for name, module in list(sys.modules.items())
            if isinstance(getattr(module, "__file__", None), str)
        },
        "before_site": held[: held.index("site") + 1],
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
    those it held before startup ran, and no module of the root's but a normal start's; and it
    marks `vr_sc` and `vr_pp` as startup's."""
    root = tmp_path.resolve()
    startup, sites, extra, locked = (
        root / name for name in ("startup", "sites", "extra", "locked")
    )
    for directory in (startup, sites, extra, locked / "inner"):
        directory.mkdir(parents=True)
    lines, entries = _PARITY_CASES[case]
    named = {"extra": extra, "long": root / ("x" * 300), "locked": locked / "inner"}
    (startup / "sitecustomize.py").write_text(
        "import site\n\nsite.ENABLE_USER_SITE = True\n"
        + f"site.addsitedir({str(sites)!r})\nimport vr_sc\n"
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
    # their modules before startup runs: those are set aside, and every other module the
    # confirming interpreter holds is one a normal start holds, from the same file.
    aside = set(through["before_site"])
    assert {name: file for name, file in through["modules"].items() if name not in aside} == {
        name: file for name, file in normal["modules"].items() if name not in aside
    }
    # A module those imports take from the root is no module of a worker's start, aside or not.
    assert {name for name, file in through["modules"].items() if file.startswith(str(root))} == {
        name for name, file in normal["modules"].items() if file.startswith(str(root))
    }


def _helper_site_overlay(
    records: dict[str, str] | None = None,
) -> tuple[restored_load.Overlay, list[tuple[str, str, object]]]:
    """The overlay site's startup runs through in a confirming interpreter, of `records`, and
    the facts it records, in order."""
    facts = list[tuple[str, str, object]]()
    overlay = restored_load.Overlay(
        restored_records.RecordsBackend(records or {}, path_walk),
        path_walk,
        restored_archive,
        observe=lambda op, path, answer: facts.append((op, path, answer)),
    )
    return overlay, facts


@pytest.mark.parametrize("check", ["exists", "isdir", "isfile"])
@pytest.mark.parametrize(
    "place",
    [
        pytest.param("unsearchable", marks=_AS_ROOT),
        "over-long",
        "missing",
        "directory",
        "file",
        "under-a-file",
    ],
)
def test_sites_path_checks_through_the_overlay_answer_as_os_path_does(
    tmp_path: pathlib.Path, check: str, place: str
) -> None:
    """Each check site's startup makes of a path (`os.path.exists`, `isdir`, `isfile`), made
    through the overlay of no writes, answers as `os.path`'s does, False included where the
    path cannot be reached: under a directory this user cannot search, or with a name longer
    than the system takes."""
    root = tmp_path.resolve()
    (root / "locked" / "inner").mkdir(parents=True)
    (root / "directory").mkdir()
    (root / "file").write_text("")
    path = {
        "unsearchable": root / "locked" / "inner",
        "over-long": root / ("x" * 300),
        "missing": root / "missing",
        "directory": root / "directory",
        "file": root / "file",
        "under-a-file": root / "file" / "inner",
    }[place]
    through = restored_load._SitePath(_helper_site_overlay()[0], os)

    (root / "locked").chmod(0)
    try:
        answers = (getattr(through, check)(str(path)), getattr(os.path, check)(path))
    finally:
        (root / "locked").chmod(0o755)

    assert answers[0] == answers[1]


# The fields a stat result can carry: this platform's, and `st_flags`, which macOS and BSD add.
_STAT_FIELDS = frozenset({name for name in dir(os.stat_result) if name.startswith("st_")}) | {
    "st_flags"
}


class _FlaggedStat(tuple[int, ...]):
    """`os.stat_result` where it carries `st_flags` (macOS, BSD): a field the values given leave
    out reads None, as a ten-item `os.stat_result` gives there; a name no stat result has is
    refused."""

    st_flags: int | None = None

    def __new__(
        cls, values: tuple[int, ...], given: dict[str, int] | None = None
    ) -> "_FlaggedStat":
        made = super().__new__(cls, values)
        for name, value in (given or {}).items():
            if name not in _STAT_FIELDS:
                raise TypeError(f"no stat result has a field {name!r}")
            setattr(made, name, value)
        return made


class _Flagged:
    """A stat result of the disk's, `real`, that carries `st_flags`, as macOS and BSD give."""

    def __init__(self, real: os.stat_result, flags: int) -> None:
        self._real: os.stat_result = real
        self.st_flags: int = flags

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


def _helper_flagged(monkeypatch: pytest.MonkeyPatch, flags: dict[str, int]) -> None:
    """Stat results that carry `st_flags`, as on macOS and BSD: the disk's own `lstat` of each
    path, through `os` and through the `posix` module Python's import system reads, with the
    flags `flags` gives it at that read (0 for any other)."""
    lstat = posix.lstat

    def flagged(path: str, *args: object, **kwargs: object) -> _Flagged:
        return _Flagged(lstat(path, *args, **kwargs), flags.get(os.fspath(path), 0))

    monkeypatch.setattr(posix, "stat_result", _FlaggedStat)
    monkeypatch.setattr(os, "stat_result", _FlaggedStat)
    monkeypatch.setattr(posix, "lstat", flagged)
    monkeypatch.setattr(os, "lstat", flagged)


def test_sites_lstat_of_a_pth_file_records_the_files_entry(tmp_path: pathlib.Path) -> None:
    """`site.addpackage` reads `os.lstat` of each `.pth` file it found listed. Through the
    overlay that read records the file's entry, so a kept confirmation is not used once the
    file changes between site's listing of its directory and that read. Where stat results
    carry no flags, as on Linux, it records no flags."""
    pth = tmp_path.resolve() / "zz_vr.pth"
    pth.write_text("")
    overlay, facts = _helper_site_overlay()

    restored_load._SiteOs(overlay, os).lstat(str(pth))

    assert [fact for fact in facts if fact[1] == str(pth)] == [
        ("entry", str(pth), pth.lstat().st_mode)
    ]


def test_sites_lstat_of_a_pth_file_records_its_flags_where_stat_results_carry_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where stat results carry `st_flags` (macOS, BSD), `site.addpackage` skips a `.pth` file
    they mark hidden. Through the overlay, `os.lstat` of the file gives `site` its flags and
    records them beside its entry; the fact asked again (`Overlay.fact`) answers the flags the
    file has then, so a kept confirmation is not used once its hidden flag changes."""
    pth = tmp_path.resolve() / "zz_vr.pth"
    pth.write_text("")
    flags = {str(pth): stat.UF_HIDDEN}
    _helper_flagged(monkeypatch, flags)
    overlay, facts = _helper_site_overlay()

    shown = cast("_FlaggedStat", restored_load._SiteOs(overlay, os).lstat(str(pth)))
    flags[str(pth)] = 0

    assert shown.st_flags == stat.UF_HIDDEN
    assert [fact for fact in facts if fact[1] == str(pth)] == [
        ("entry", str(pth), pth.lstat().st_mode),
        ("flags", str(pth), stat.UF_HIDDEN),
    ]
    assert overlay.fact("flags", str(pth)) == 0


@pytest.mark.parametrize(
    ("published", "flags"),
    [
        pytest.param("cache", stat.UF_HIDDEN, id="a-copy-of-a-hidden-object-the-cache-holds"),
        pytest.param("download", 0, id="an-object-a-download-publishes"),
        pytest.param("symlink", 0, id="a-symlink-to-a-hidden-object"),
    ],
)
def test_a_pth_file_a_restore_leaves_has_the_flags_that_restore_leaves_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, published: str, flags: int
) -> None:
    """Where stat results carry `st_flags` (macOS, BSD), `site.addpackage` skips a `.pth` file
    they mark hidden. The run's earlier writes restore `zz_vr.pth` over a file of the disk's
    with the other flags: a copy of an object the cache holds keeps that object's flags, hidden
    here, as a hard link shares them; an object a download publishes is a new file, and a
    symlink checkout an entry of its own, with none. A prediction reads the flags the restore
    leaves, the same through its view in Pivot and through its records in a child."""
    root = tmp_path.resolve()
    data = b"import vr\n"
    model, key = restored_rows._helper_published(
        root, data, "download" if published == "download" else "cache"
    )
    pth = root / "sites" / "zz_vr.pth"
    pth.parent.mkdir()
    pth.write_bytes(data)
    _helper_flagged(
        monkeypatch,
        {
            str(cache.get_cache_path(root / "cache", key)): stat.UF_HIDDEN,
            str(pth): 0 if flags else stat.UF_HIDDEN,
        },
    )
    view = workspace.Foreseen.empty()
    view.restore(
        pth,
        restored_rows._helper_restored_link(root, key, len(data))
        if published == "symlink"
        else restored_rows._helper_restored_file(key, len(data)),
    )
    stores = lock.ForeseenStores(model, view)

    with contextlib.ExitStack() as scratch:
        records = view_finder.overlay_records(stores, scratch).records
    parent = view_finder.overlay(stores).entry_flags(str(pth))
    child = _helper_site_overlay(records)[0].entry_flags(str(pth))

    assert (parent, child[1]) == (child, flags)


# A child started with `-S` that loads the shared lookup by its files, as Pivot's children do,
# with its own search path entry off the path (the entries its environment adds stay on), and
# runs site's startup through an overlay of the records `RECORDS` (`restored_load.run_site`),
# which records each fact it reads in `FACTS`; the lines `test_...` add follow.
_SITE_CHILD = """\
import sys

first = [] if sys.flags.safe_path else sys.path[:1]
del sys.path[: len(first)]


def run_file(name, file):
    module = type(sys)(name)
    with open(file, encoding="utf-8") as source:
        exec(compile(source.read(), file, "exec"), vars(module))
    return module


restored = run_file("_pivot_restored_load", sys.argv[1])
records = run_file("_pivot_restored_records", sys.argv[2])
walk = run_file("_pivot_path_walk", sys.argv[3])
archive = run_file("_pivot_restored_archive", sys.argv[4])
EXECUTABLE
FACTS = []
overlay = restored.Overlay(
    records.RecordsBackend(RECORDS, walk),
    walk,
    archive,
    observe=lambda op, path, answer: FACTS.append((op, path, answer)),
)
restored.run_site(overlay, sys.modules["_frozen_importlib_external"].PathFinder, first, [])
"""


def _helper_site_child(
    tmp_path: pathlib.Path,
    after: str,
    records: dict[str, str] | None = None,
    executable: str = "",
    startup: pathlib.Path | None = None,
    python: str = sys.executable,
) -> subprocess.CompletedProcess[str]:
    """`_SITE_CHILD` of `records`, its `sys.executable` set to `executable` where given, then
    `after`, run by `python` in `tmp_path`, with `startup` (where given) on `PYTHONPATH`."""
    program = _SITE_CHILD.replace("RECORDS", repr(records or {})).replace(
        "EXECUTABLE", f"sys.executable = {executable!r}" if executable else ""
    )
    return subprocess.run(
        [
            python,
            "-S",
            "-c",
            program + after,
            restored_load.__file__,
            restored_records.__file__,
            path_walk.__file__,
            restored_archive.__file__,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "" if startup is None else str(startup)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


# The import lines of a `.pth` file a site directory holds, each with what a program shows of
# what it did: setuptools' `-nspkg.pth` line, which reads its caller's `sitedir`; lines that
# open a file in binary and in text mode; one that runs code in a namespace of its own; and one
# whose code defines a name the line then reads.
_PTH_LINES = {
    "setuptools-nspkg-reads-its-callers-sitedir": (
        "import sys, types, os;has_mfs = sys.version_info > (3, 5);"
        + "p = os.path.join(sys._getframe(1).f_locals['sitedir'], *('vr_ns',));"
        + "importlib = has_mfs and __import__('importlib.util');"
        + "has_mfs and __import__('importlib.machinery');"
        + "m = has_mfs and sys.modules.setdefault('vr_ns', importlib.util.module_from_spec("
        + "importlib.machinery.PathFinder.find_spec('vr_ns', [os.path.dirname(p)])));"
        + "m = m or sys.modules.setdefault('vr_ns', types.ModuleType('vr_ns'));"
        + "mp = (m or []) and m.__dict__.setdefault('__path__',[]);(p not in mp) and mp.append(p)",
        "print(sorted(sys.modules['vr_ns'].__path__))",
    ),
    "open-in-binary-mode": (
        "import sys; sys.vr_read = open(SITES + '/vr_data', 'rb').read()",
        "print(sys.vr_read)",
    ),
    "open-in-text-mode": (
        "import sys; sys.vr_text = open(SITES + '/vr_data', 'r').read()",
        "print(sys.vr_text)",
    ),
    "exec-in-a-namespace": (
        "import sys; ns = {}; exec('x = 1', ns); sys.vr_x = ns['x']",
        "print(sys.vr_x)",
    ),
    "a-nested-exec-keeps-its-names": (
        "import sys; exec('w = 4'); sys.vr_w = w",
        "print(sys.vr_w)",
    ),
}


@pytest.mark.parametrize("case", list(_PTH_LINES))
def test_a_pth_line_runs_through_the_overlay_as_in_a_normal_start(
    tmp_path: pathlib.Path, case: str
) -> None:
    """A site directory the `sitecustomize` adds holds `vr.pth`, whose import line is the case's.
    Startup through the overlay runs it as a normal start of this environment does: `site`'s
    `exec` and `open` are the builtins, and the line's caller is site's own function, so a
    program then shows what the line did as a normal start's program shows it."""
    root = tmp_path.resolve()
    sites, startup = root / "sites", root / "startup"
    for directory in (sites / "vr_ns", startup):
        directory.mkdir(parents=True)
    line, shown = _PTH_LINES[case]
    (sites / "vr.pth").write_text(line.replace("SITES", repr(str(sites))) + "\n")
    (sites / "vr_data").write_bytes(b"data")
    (startup / "sitecustomize.py").write_text(f"import site\nsite.addsitedir({str(sites)!r})\n")
    normal = subprocess.run(
        [sys.executable, "-c", "import sys\n" + shown],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(startup)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    proc = _helper_site_child(root, shown, startup=startup)

    assert normal.returncode == 0, normal.stderr
    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (
        0,
        normal.stdout.splitlines()[-1:],
    ), proc.stderr


def test_a_pth_line_of_the_venvs_site_packages_opens_files_as_in_a_normal_start(
    tmp_path: pathlib.Path,
) -> None:
    """A venv's site-packages holds `vr.pth`, whose import line opens a file in binary mode.
    `site`'s `venv` reads the venv's `pyvenv.cfg`, then runs that line (its `addsitepackages`):
    started in the venv through the overlay, the line opens the file as a normal start of the
    venv does, with the builtin `open`."""
    root = tmp_path.resolve()
    venv = root / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    packages = venv / "lib" / version / "site-packages"
    (packages / "vr_data").write_bytes(b"data")
    (packages / "vr.pth").write_text(
        f"import sys; sys.vr_read = open({str(packages / 'vr_data')!r}, 'rb').read()\n"
    )
    shown = "print(sys.vr_read)"
    normal = subprocess.run(
        [str(venv / "bin" / "python"), "-c", "import sys\n" + shown],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    proc = _helper_site_child(root, shown, executable=str(venv / "bin" / "python"))

    assert (normal.returncode, normal.stdout.splitlines()[-1:]) == (0, ["b'data'"]), normal.stderr
    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["b'data'"]), proc.stderr


def test_a_pth_line_opens_files_as_in_a_normal_start_of_an_interpreter_with_no_venv(
    tmp_path: pathlib.Path,
) -> None:
    """The interpreter this environment's venv is made from has no `pyvenv.cfg`, so `site`'s
    `venv` opens none. A site directory the `sitecustomize` adds holds `vr.pth`, whose import
    line opens a file in binary mode: started by that interpreter through the overlay, the line
    opens the file as a normal start of it does, with the builtin `open`."""
    root = tmp_path.resolve()
    sites, startup = root / "sites", root / "startup"
    for directory in (sites, startup):
        directory.mkdir()
    (sites / "vr_data").write_bytes(b"data")
    (sites / "vr.pth").write_text(
        f"import sys; sys.vr_read = open({str(sites / 'vr_data')!r}, 'rb').read()\n"
    )
    (startup / "sitecustomize.py").write_text(f"import site\nsite.addsitedir({str(sites)!r})\n")
    python: str = vars(sys)["_base_executable"]
    shown = "print(sys.vr_read)"
    normal = subprocess.run(
        [python, "-c", "import sys\n" + shown],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(startup)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    proc = _helper_site_child(root, shown, startup=startup, python=python)

    assert (normal.returncode, normal.stdout.splitlines()[-1:]) == (0, ["b'data'"]), normal.stderr
    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["b'data'"]), proc.stderr


@pytest.mark.parametrize(
    ("disk", "restored"),
    [
        pytest.param({}, ("mapped/vr_ed/__init__.py",), id="a-prediction-whose-writes-restore-it"),
        pytest.param(
            {"mapped/vr_ed/__init__.py": "VALUE = 'restored'\n"}, (), id="the-run-once-they-ran"
        ),
    ],
)
def test_a_module_sitecustomize_imports_through_a_finder_it_installed_reads_the_runs_writes(
    tmp_path: pathlib.Path, disk: dict[str, str], restored: tuple[str, ...]
) -> None:
    """The `sitecustomize` installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, then imports `vr_ed`, whose `__init__.py` the run's earlier writes restore.
    A prediction's startup, through the overlay of their records, imports it as those writes
    leave it, as the run's startup does once they ran: the finder looks through the overlay
    before startup's next import."""
    root = tmp_path.resolve()
    (root / "mapped" / "vr_ed").mkdir(parents=True)
    (root / "editable").mkdir()
    (root / "startup").mkdir()
    module = editable_finders.setuptools_module("vr-ed")
    (root / "editable" / f"{module}.py").write_text(
        editable_finders.setuptools_text("vr-ed", {"vr_ed": str(root / "mapped" / "vr_ed")})
    )
    (root / "startup" / "sitecustomize.py").write_text(
        f"import sys\nsys.path.append({str(root / 'editable')!r})\n"
        + f"import {module}\n{module}.install()\nimport vr_ed\n"
    )
    for relative, text in disk.items():
        (root / relative).write_text(text)
    (root / "object").write_text("VALUE = 'restored'\n")
    records = {
        str(root / relative): restored_records.record(
            0o100444, restored_records.file_payload("0" * 16, str(root / "object"))
        )
        for relative in restored
    }

    proc = _helper_site_child(
        root,
        "print(getattr(sys.modules.get('vr_ed'), 'VALUE', None))\n",
        records,
        startup=root / "startup",
    )

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["restored"]), proc.stderr


def test_a_sitecustomize_that_names_known_paths_by_keyword_runs_as_in_a_normal_start(
    tmp_path: pathlib.Path,
) -> None:
    """The `sitecustomize` reads `vr_kw.pth` with `site.addpackage(..., known_paths=None)`, as a
    normal start lets it: the path line adds `extra`, and the import line imports `vr_kw` from
    there, so startup through the overlay imports `vr_kw`, as a worker's does."""
    root = tmp_path.resolve()
    for directory in ("extra", "sites", "startup"):
        (root / directory).mkdir()
    (root / "extra" / "vr_kw.py").write_text("VALUE = 'kw'\n")
    (root / "sites" / "vr_kw.pth").write_text(f"{root / 'extra'}\nimport vr_kw\n")
    (root / "startup" / "sitecustomize.py").write_text(
        f"import site\nsite.addpackage({str(root / 'sites')!r}, 'vr_kw.pth', known_paths=None)\n"
    )

    proc = _helper_site_child(root, "print(sys.modules['vr_kw'].VALUE)\n", startup=root / "startup")

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["kw"]), proc.stderr


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("\n", id="a-later-line-imports-it"),
        pytest.param("; ", id="the-installing-line-imports-it"),
    ],
)
@pytest.mark.parametrize(
    ("disk", "restored"),
    [
        pytest.param({}, True, id="a-restore-adds-the-module"),
        pytest.param(
            {"mapped/vr_ed.py": "VALUE = 'before'\n"}, True, id="a-restore-changes-the-module"
        ),
        pytest.param(
            {
                "mapped/vr_ed.py": "VALUE = 'before'\n",
                "mapped/vr_ed/__init__.py": "VALUE = 'restored'\n",
            },
            False,
            id="the-run-once-they-ran",
        ),
    ],
)
def test_a_pth_import_through_the_finder_its_file_installs_reads_the_runs_writes(
    tmp_path: pathlib.Path, line: str, disk: dict[str, str], restored: bool
) -> None:
    """A line of a `.pth` file installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, and that line or the next imports `vr_ed`. The run's earlier writes add the
    package's `__init__.py` where the disk holds no `vr_ed`, or the module file
    `mapped/vr_ed.py`, which the finder takes only where no `__init__.py` stands: startup
    through the overlay of their records imports the package as those writes leave it, as the
    run's startup does once they ran, the finder looking through the overlay from startup's
    next import on."""
    root = tmp_path.resolve()
    (root / "mapped" / "vr_ed").mkdir(parents=True)
    for relative, text in disk.items():
        (root / relative).write_text(text)
    (root / "startup").mkdir()
    (root / "startup" / "sitecustomize.py").write_text(
        editable_finders.setuptools_site(
            root / "editable", "vr-ed", {"vr_ed": str(root / "mapped" / "vr_ed")}
        )
    )
    (pth,) = (root / "editable").glob("*.pth")
    pth.write_text(pth.read_text().rstrip("\n") + line + "import vr_ed\n")
    (root / "object").write_text("VALUE = 'restored'\n")
    init = root / "mapped" / "vr_ed" / "__init__.py"
    payload = restored_records.file_payload("0" * 16, str(root / "object"))
    records = {str(init): restored_records.record(0o100444, payload)} if restored else {}

    proc = _helper_site_child(
        root,
        "print(getattr(sys.modules.get('vr_ed'), 'VALUE', None))\n",
        records,
        startup=root / "startup",
    )

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["restored"]), proc.stderr


@pytest.mark.parametrize(
    "disk",
    [
        pytest.param({}, id="a-restore-adds-it"),
        pytest.param({"venv/pyvenv.cfg": "home = /before\n"}, id="a-restore-changes-it"),
    ],
)
def test_site_reads_the_venvs_configuration_as_the_runs_writes_leave_it(
    tmp_path: pathlib.Path, disk: dict[str, str]
) -> None:
    """`site` reads the venv's `pyvenv.cfg` beside the interpreter's directory and keeps its
    `home` (`sys._home`). The run's earlier writes add that file, or change the one the disk
    holds: a prediction's startup, through the overlay of their records, reads it as those
    writes leave it."""
    root = tmp_path.resolve()
    (root / "venv" / "bin").mkdir(parents=True)
    for relative, text in disk.items():
        (root / relative).write_text(text)
    (root / "object").write_text("home = /restored\n")
    records = {
        str(root / "venv" / "pyvenv.cfg"): restored_records.record(
            0o100444, restored_records.file_payload("0" * 16, str(root / "object"))
        )
    }

    proc = _helper_site_child(
        root, "print(sys._home)\n", records, str(root / "venv" / "bin" / "python")
    )

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, ["/restored"]), proc.stderr


def test_sites_read_of_the_venvs_configuration_is_recorded(tmp_path: pathlib.Path) -> None:
    """`site`'s `venv` reads the venv's `pyvenv.cfg` beside the interpreter's directory, outside
    the import system. Through the overlay that read is recorded, the file's bytes its answer:
    once the file changes, the fact asked again answers otherwise, so a kept confirmation is not
    used."""
    root = tmp_path.resolve()
    (root / "venv" / "bin").mkdir(parents=True)
    config = root / "venv" / "pyvenv.cfg"
    config.write_text("home = /before\n")
    shown = f"print(repr([fact for fact in FACTS if fact[:2] == ('bytes', {str(config)!r})]))\n"

    proc = _helper_site_child(root, shown, executable=str(root / "venv" / "bin" / "python"))
    config.write_text("home = /after\n")

    assert proc.returncode == 0, proc.stderr
    recorded = ast.literal_eval(proc.stdout.splitlines()[-1])
    assert recorded == [("bytes", str(config), b"home = /before\n")]
    assert _helper_site_overlay()[0].fact("bytes", str(config)) == b"home = /after\n"


# What a child shows of `sys.flags`: its repr, items, every field by name, the counts of its
# fields, its type's names, and what a copy, a replace, a pickle and a new instance of it give.
_FLAGS_SHOWN = """
import copy
import json
import pickle

kind = type(sys.flags)


def outcome(call):
    try:
        made = call()
    except Exception as error:
        return [type(error).__name__, str(error)]
    return [repr(made), type(made) is kind, getattr(made, "gil", None)]


print(json.dumps({
    "repr": repr(sys.flags),
    "items": list(sys.flags),
    "length": len(sys.flags),
    "fields": {
        name: getattr(sys.flags, name)
        for name in dir(kind)
        if not name.startswith("_") and name not in ("count", "index")
    },
    "match_args": list(kind.__match_args__),
    "type": [kind.__module__, kind.__name__, kind.__qualname__],
    "made": {
        "copy": outcome(lambda: copy.copy(sys.flags)),
        "deepcopy": outcome(lambda: copy.deepcopy(sys.flags)),
        "replace": outcome(lambda: copy.replace(sys.flags, debug=1, gil=0)),
        "replace-an-unknown-field": outcome(lambda: copy.replace(sys.flags, vr=1)),
        "pickle": outcome(lambda: pickle.dumps(sys.flags)),
        "new": outcome(kind),
    },
}))
"""


def test_site_startup_through_the_overlay_leaves_a_workers_sys_flags(
    tmp_path: pathlib.Path,
) -> None:
    """A child Pivot starts with `-S` runs site's startup with `sys.flags` rebound: it shows
    what an interpreter started without `-S` shows, `no_site` 0 and every other field, count,
    item and name of its type as that interpreter's, and a copy, a replace, a pickle or a new
    instance of it gives what that interpreter's does: a copy raises, a replace gives flags of
    the same type."""
    proc = _helper_site_child(tmp_path, _FLAGS_SHOWN)
    normal = subprocess.run(
        [sys.executable, "-c", "import sys\n" + _FLAGS_SHOWN],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )

    assert proc.returncode == 0, proc.stderr
    rebound = json.loads(proc.stdout.splitlines()[-1])
    assert rebound == json.loads(normal.stdout.splitlines()[-1])
    assert rebound["fields"]["no_site"] == 0


@pytest.mark.parametrize("held", [False, True], ids=["only-the-records-hold-it", "on-the-disk"])
def test_a_pth_file_read_through_the_overlay_is_taken_where_stat_results_carry_flags(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, held: bool
) -> None:
    """Where a stat result carries `st_flags` (macOS, BSD), `site.addpackage` reads them from
    `os.lstat` of each `.pth` file to skip a hidden one. Run through the overlay, as the
    confirming interpreter runs site's startup, it takes the path line of a `.pth` file the disk
    holds, or one only the run's records hold: the overlay's stat result gives site flags it
    can read."""
    root = tmp_path.resolve()
    sites, extra = root / "sites", root / "extra"
    for directory in (sites, extra):
        directory.mkdir()
    pth = sites / "zz_vr.pth"
    records = dict[str, str]()
    if held:
        pth.write_text(f"{extra}\n")
    else:
        (root / "object").write_text(f"{extra}\n")
        records[str(pth)] = restored_records.record(
            0o100444, restored_records.file_payload("0" * 16, str(root / "object"))
        )
    changed, _facts = _helper_site_overlay(records)
    monkeypatch.setattr(os, "stat_result", _FlaggedStat)
    monkeypatch.setattr(site, "os", restored_load._SiteOs(changed, os))
    monkeypatch.setattr(site, "io", restored_load._SiteIo(changed, io))
    monkeypatch.setattr(sys, "path", list(sys.path))

    site.addpackage(str(sites), pth.name, set())

    assert sys.path[-1] == str(extra)
