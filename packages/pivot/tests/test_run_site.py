"""Site's startup run through the overlay (`restored_load.run_site`), as each child Pivot starts
with `-S` runs it: site's own checks, listings and reads of each path through the run's earlier
writes, `.pth` lines run as a normal start runs them, editable finders patched before each lookup,
`pyvenv.cfg` read and recorded, and `sys.flags` a worker's. The confirming interpreter's rows are
in `test_import_origin_site.py`."""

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
    path_walk,
    restored_archive,
    restored_load,
    restored_records,
    view_finder,
)
from pivot.storage import cache, lock, workspace
from tests import editable_finders
from tests import test_import_origin_site as site_rows
from tests import test_restored_load as restored_rows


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
        pytest.param("unsearchable", marks=site_rows._AS_ROOT),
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


# A child started with `-S` that loads the shared lookup by its files, as Pivot's children do
# (`view_finder.RUN_FILE`), takes its own search path entry off the path (the entries its
# environment adds stay on) and imports `io`, `os` and `site` as they do, runs the lines `BEFORE`
# gives, then runs site's startup through an overlay of the records `RECORDS`
# (`restored_load.run_site`), which records each fact it reads in `FACTS`; the lines `test_...`
# add follow.
_SITE_CHILD = (
    view_finder.RUN_FILE
    + """\
restored = run_file("_pivot_restored_load", sys.argv[1])
first = restored.start_path_off()
start_held = restored.start_imports()
BEFORE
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
restored.run_site(
    overlay,
    sys.modules["_frozen_importlib_external"].PathFinder,
    first,
    [],
    IMPORTS,
    start_held=start_held,
)
"""
)


def _helper_site_child(
    tmp_path: pathlib.Path,
    after: str,
    records: dict[str, str] | None = None,
    executable: str = "",
    startup: pathlib.Path | None = None,
    python: str = sys.executable,
    *,
    before: str = "",
    imports: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """`_SITE_CHILD` of `records`, its `sys.executable` set to `executable` where given, `before`
    run before site's startup and `imports` imported after it, then `after`, run by `python` in
    `tmp_path`, with `startup` (where given) on `PYTHONPATH`."""
    program = (
        _SITE_CHILD.replace("RECORDS", repr(records or {}))
        .replace("EXECUTABLE", f"sys.executable = {executable!r}" if executable else "")
        .replace("BEFORE", before)
        .replace("IMPORTS", repr(imports))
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


def _helper_normal_start(
    root: pathlib.Path,
    shown: str,
    *,
    python: str = sys.executable,
    startup: pathlib.Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """`shown` run by `python` in `root` after a normal start, site's startup included, with
    `startup` (where given) on `PYTHONPATH`."""
    return subprocess.run(
        [python, "-c", "import sys\n" + shown],
        cwd=root,
        env=dict(os.environ) if startup is None else {**os.environ, "PYTHONPATH": str(startup)},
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
    normal = _helper_normal_start(root, shown, startup=startup)

    proc = _helper_site_child(root, shown, startup=startup)

    assert normal.returncode == 0, normal.stderr
    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (
        0,
        normal.stdout.splitlines()[-1:],
    ), proc.stderr


def _helper_assert_pth_opens_as_in_a_normal_start(
    root: pathlib.Path,
    sites: pathlib.Path,
    normal_python: str,
    child_python: str,
    *,
    executable: str = "",
    startup: pathlib.Path | None = None,
) -> None:
    """Give the site directory `sites` `vr.pth`, whose import line opens `vr_data` beside it in
    binary mode, and assert that startup through the overlay, run by `child_python` (its
    `sys.executable` set to `executable` where given), opens the file as often as a normal start
    of `normal_python` does, with the builtin `open`, and that no run of the line fails."""
    (sites / "vr_data").write_bytes(b"data")
    (sites / "vr.pth").write_text(
        "import sys; sys.vr_reads = [*getattr(sys, 'vr_reads', []),"
        + f" open({str(sites / 'vr_data')!r}, 'rb').read()]\n"
    )
    shown = "print(sys.vr_reads)"
    normal = _helper_normal_start(root, shown, python=normal_python, startup=startup)

    proc = _helper_site_child(
        root, shown, executable=executable, startup=startup, python=child_python
    )

    assert normal.returncode == 0, normal.stderr
    assert "b'data'" in normal.stdout.splitlines()[-1], normal.stdout
    assert (
        proc.returncode,
        proc.stdout.splitlines()[-1:],
        "Error processing line" in proc.stderr,
    ) == (
        0,
        normal.stdout.splitlines()[-1:],
        False,
    ), proc.stderr


def test_a_pth_line_of_the_venvs_site_packages_opens_files_as_in_a_normal_start(
    tmp_path: pathlib.Path,
) -> None:
    """A venv's site-packages holds `vr.pth`, whose import line opens a file in binary mode.
    `site`'s `venv` reads the venv's `pyvenv.cfg`, then runs that line (its `addsitepackages`,
    once for each time site reaches the directory): started in the venv through the overlay, the
    line opens the file as often as a normal start of the venv runs it, with the builtin `open`,
    and no run of it fails."""
    root = tmp_path.resolve()
    venv = root / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    python = str(venv / "bin" / "python")
    _helper_assert_pth_opens_as_in_a_normal_start(
        root, venv / "lib" / version / "site-packages", python, sys.executable, executable=python
    )


def test_a_pth_line_opens_files_as_in_a_normal_start_of_an_interpreter_with_no_venv(
    tmp_path: pathlib.Path,
) -> None:
    """The interpreter this environment's venv is made from has no `pyvenv.cfg`, so `site`'s
    `venv` opens none. A site directory the `sitecustomize` adds holds `vr.pth`, whose import
    line opens a file in binary mode: started by that interpreter through the overlay, the line
    opens the file as often as a normal start of it runs it, with the builtin `open`, and no run
    of it fails."""
    root = tmp_path.resolve()
    sites, startup = root / "sites", root / "startup"
    for directory in (sites, startup):
        directory.mkdir()
    (startup / "sitecustomize.py").write_text(f"import site\nsite.addsitedir({str(sites)!r})\n")
    python: str = vars(sys)["_base_executable"]
    _helper_assert_pth_opens_as_in_a_normal_start(root, sites, python, python, startup=startup)


@pytest.mark.parametrize(
    "lookup",
    [
        pytest.param("import vr_ed\n", id="an-import-statement"),
        pytest.param(
            "_vr_path = sys.path[:]\nsys.path[:] = []\nimportlib.import_module('vr_ed')\n"
            + "sys.path[:] = _vr_path\n",
            id="importlib-import-module-with-no-path-entry-to-list",
        ),
    ],
)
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
    tmp_path: pathlib.Path, disk: dict[str, str], restored: tuple[str, ...], lookup: str
) -> None:
    """The `sitecustomize` installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, then imports `vr_ed`, whose `__init__.py` the run's earlier writes restore:
    by an import statement, or through `importlib.import_module`, imported before the finder,
    with no search path entry for the import system to list first, so that lookup raises no
    audit event before the finder is asked. A prediction's startup, through the overlay of
    their records, imports it as those writes leave it, as the run's startup does once they
    ran: the finder looks through the overlay before startup's next lookup."""
    root = tmp_path.resolve()
    (root / "mapped" / "vr_ed").mkdir(parents=True)
    (root / "editable").mkdir()
    (root / "startup").mkdir()
    module = editable_finders.setuptools_module("vr-ed")
    (root / "editable" / f"{module}.py").write_text(
        editable_finders.setuptools_text("vr-ed", {"vr_ed": str(root / "mapped" / "vr_ed")})
    )
    (root / "startup" / "sitecustomize.py").write_text(
        f"import importlib\nimport sys\nsys.path.append({str(root / 'editable')!r})\n"
        + f"import {module}\n{module}.install()\n{lookup}"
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


@pytest.mark.parametrize(
    ("disk", "restored"),
    [
        pytest.param({}, ("mapped/vr_ed/__init__.py",), id="a-prediction-whose-writes-restore-it"),
        pytest.param(
            {"mapped/vr_ed/__init__.py": "VALUE = 'restored'\n"}, (), id="the-run-once-they-ran"
        ),
    ],
)
def test_a_start_import_through_a_finder_startup_installed_last_reads_the_runs_writes(
    tmp_path: pathlib.Path, disk: dict[str, str], restored: tuple[str, ...]
) -> None:
    """The `sitecustomize`'s last act installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, whose `__init__.py` the run's earlier writes restore, and a module the child
    imports after site's startup, as a worker's start imports `argparse` and loky's launcher,
    is `vr_ed`. A prediction's start, through the overlay of their records, imports it as those
    writes leave it, as the run's does once they ran: the finder looks through the overlay before
    the start's imports too."""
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
        + f"import {module}\n{module}.install()\n"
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
        "print(sys.modules['vr_ed'].VALUE)\n",
        records,
        startup=root / "startup",
        imports=("vr_ed",),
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


# A later line of a `.pth` file that looks `vr_ed` up through `importlib`, which startup imported
# before (so the line raises no `import` event), and what it leaves in `sys.vr_shown`: the
# module's value (also through an entry point naming it), its spec's origin, or its resources'
# folder.
_IMPORTLIB_LINES = {
    "import-module": "sys.modules['importlib'].import_module('vr_ed').VALUE",
    "entry-point-load": (
        "sys.modules['importlib.metadata'].EntryPoint('vr', 'vr_ed:VALUE', 'vr').load()"
    ),
    "find-spec": "sys.modules['importlib.util'].find_spec('vr_ed').origin",
    "resources-files": "str(sys.modules['importlib.resources'].files('vr_ed'))",
}


@pytest.mark.parametrize(
    "restored",
    [
        pytest.param(True, id="a-prediction-whose-writes-restore-it"),
        pytest.param(False, id="the-run-once-they-ran"),
    ],
)
@pytest.mark.parametrize("lookup", list(_IMPORTLIB_LINES))
def test_a_later_pth_lookup_through_importlib_reads_the_runs_writes(
    tmp_path: pathlib.Path, lookup: str, restored: bool
) -> None:
    """A `.pth` file's first line installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, and its next line looks `vr_ed` up through `importlib`, with no `import`
    statement: `import_module`, `metadata.EntryPoint.load`, `util.find_spec` or
    `resources.files`. The run's earlier writes add the package's `__init__.py`: startup through
    the overlay of their records finds it as the run's startup does once they ran."""
    root = tmp_path.resolve()
    init = root / "mapped" / "vr_ed" / "__init__.py"
    init.parent.mkdir(parents=True)
    (root / "startup").mkdir()
    (root / "startup" / "sitecustomize.py").write_text(
        "import importlib, importlib.metadata, importlib.resources, importlib.util\n"
        + editable_finders.setuptools_site(root / "editable", "vr-ed", {"vr_ed": str(init.parent)})
    )
    (pth,) = (root / "editable").glob("*.pth")
    with pth.open("a") as written:
        written.write(f"import sys; sys.vr_shown = {_IMPORTLIB_LINES[lookup]}\n")
    (root / "object").write_text("VALUE = 'restored'\n")
    payload = restored_records.file_payload("0" * 16, str(root / "object"))
    records = {str(init): restored_records.record(0o100444, payload)} if restored else {}
    if not restored:
        init.write_text("VALUE = 'restored'\n")

    proc = _helper_site_child(
        root, "print(getattr(sys, 'vr_shown', None))\n", records, startup=root / "startup"
    )

    shown = {
        "import-module": "restored",
        "entry-point-load": "restored",
        "find-spec": str(init),
        "resources-files": str(init.parent),
    }
    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, [shown[lookup]]), proc.stderr


@pytest.mark.parametrize(
    "restored",
    [
        pytest.param(True, id="a-prediction-whose-writes-restore-it"),
        pytest.param(False, id="the-run-once-they-ran"),
    ],
)
def test_a_pth_lookup_through_importlib_util_held_from_before_startup_reads_the_runs_writes(
    tmp_path: pathlib.Path, restored: bool
) -> None:
    """The child imports `importlib.util` before site's startup, as the confirming interpreter's
    program does, so that module's copy of the import system's lookup is bound before startup
    runs. A `.pth` file's first line installs setuptools' editable finder, which maps `vr_ed` to
    `mapped/vr_ed`, and its next line looks `vr_ed` up through `importlib.util.find_spec`. The
    run's earlier writes add the package's `__init__.py`: startup through the overlay of their
    records finds it as the run's startup does once they ran."""
    root = tmp_path.resolve()
    init = root / "mapped" / "vr_ed" / "__init__.py"
    init.parent.mkdir(parents=True)
    (root / "startup").mkdir()
    (root / "startup" / "sitecustomize.py").write_text(
        editable_finders.setuptools_site(root / "editable", "vr-ed", {"vr_ed": str(init.parent)})
    )
    (pth,) = (root / "editable").glob("*.pth")
    with pth.open("a") as written:
        written.write(f"import sys; sys.vr_shown = {_IMPORTLIB_LINES['find-spec']}\n")
    (root / "object").write_text("VALUE = 'restored'\n")
    payload = restored_records.file_payload("0" * 16, str(root / "object"))
    records = {str(init): restored_records.record(0o100444, payload)} if restored else {}
    if not restored:
        init.write_text("VALUE = 'restored'\n")

    proc = _helper_site_child(
        root,
        "print(getattr(sys, 'vr_shown', None))\n",
        records,
        startup=root / "startup",
        before="import importlib.util",
    )

    assert (proc.returncode, proc.stdout.splitlines()[-1:]) == (0, [str(init)]), proc.stderr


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
    normal = _helper_normal_start(tmp_path, _FLAGS_SHOWN)

    assert (proc.returncode, normal.returncode) == (0, 0), proc.stderr + normal.stderr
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


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("../vr_up", id="an-entry-that-starts-with-dot-dot"),
        pytest.param("./vr_here", id="an-entry-that-starts-with-dot"),
        pytest.param(":vr_after", id="an-empty-entry"),
        pytest.param("ABSOLUTE//vr_abs/", id="an-absolute-entry"),
    ],
)
def test_the_entries_pythonpath_adds_are_given_as_cpythons_own_start_makes_them(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """A child Pivot starts without `PYTHONPATH` is given the entries it adds
    (`import_origin.pythonpath_fields`), which its program puts on its search path before
    startup, as CPython's own start makes them in the same working directory: a leading `..`
    kept as written, a leading `./` dropped, an empty entry the working directory, and an
    absolute entry normalized."""
    work = tmp_path.resolve() / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    value = value.replace("ABSOLUTE", str(tmp_path.resolve()))
    environ = {name: given for name, given in os.environ.items() if name != "PYTHONSAFEPATH"}
    started = subprocess.run(
        [sys.executable, "-S", "-c", "import sys; print(repr(sys.path))"],
        cwd=work,
        env={**environ, "PYTHONPATH": value},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    made = cast("list[str]", ast.literal_eval(started.stdout))[1 : 1 + len(value.split(":"))]

    assert import_origin.pythonpath_fields({"PYTHONPATH": value}) == [value, *made]
