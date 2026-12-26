"""A worker-origin confirmation the run keeps does not outlive a run write that changes a file
its confirming interpreter read at import.

The program that runs Pivot holds a library module (a ``sitecustomize`` only the ``pivot``
process runs imports it), whose package's ``__init__`` reads the file ``CFR_MODE`` names, a file
the run writes, and decides from it where the module is.

Restore and publication: the program holds namespace package ``pp.ns`` inside regular package
``pp``. The ``__init__`` of ``pp`` in ``liba`` extends its ``__path__`` over ``libb`` only where
the file gives ``extend``. It reads the file with a plain ``open``, through a ``cat`` process, or
in C (``sqlite3`` opens it read-only: an empty file is an empty database, which gives
``extend``; any other text is no database). p/mk's directory output holds ``plain.txt``,
``extend.txt`` and ``empty.txt``, each holding what its name says; ``CFR_MODE`` names one of
them. p/mk and p/use both cover ``pp.ns``, so p/mk's check confirms where a worker imports it
before p/mk's restore, or its run and publication, writes the file. p/use never ran, so it has
no lock and no run-cache row and runs unless refused. Where that write changes the file
(``CFR1``, ``CFR1S``, ``CFR1N``, ``CFR1P``), p/use's check in the same run confirms again: a
worker then imports ``pp.ns`` from one portion while the program holds two, and the run refuses
p/use. Where the write leaves the file's bytes as they were (``CFR0``, ``CFR0S``, ``CFR0N``,
``CFR0P``), p/use runs.

Removal: the program holds ``pp.sub``, which ``pp``'s ``__init__`` puts in ``alt_b`` where the
file says ``after``, else (an absent file too) in ``alt_a``. The file is the output of an
instance of mapped stage p/t that the run removes as an orphan before p/late@a, an instance of a
stage mapped over p/t's, settles. Where it said ``after`` (``CFRR1``), a worker imports
``pp.sub`` from ``alt_a`` once it is removed, and the run refuses p/late@a; where it said
``before`` (``CFRR0``), the removal leaves the origin as it was, and p/late@a runs.

Each project is built once and copied for each row (``helpers.SharedProjects``)."""

import functools
import os
import pathlib
import py_compile
import time

import pytest

from pivot import loaded_source
from tests import helpers

_INIT = """\
import os
import pathlib
import pkgutil
import sqlite3
import subprocess


def _sqlite_mode(path):
    try:
        sqlite3.connect(f"file:{path}?mode=ro", uri=True).execute("select 1 from sqlite_master")
    except sqlite3.DatabaseError:
        return "plain"
    return "extend"


_MODE = os.environ["CFR_MODE"]
_READER = os.environ["CFR_READER"]
if _READER == "open":
    _READ = pathlib.Path(_MODE).read_text()
elif _READER == "process":
    _READ = subprocess.run(["cat", _MODE], capture_output=True, text=True).stdout
else:
    _READ = _sqlite_mode(_MODE)
if _READ == "extend":
    __path__ = pkgutil.extend_path(__path__, __name__)
"""
_PKGUTIL_INIT = "import pkgutil\n\n__path__ = pkgutil.extend_path(__path__, __name__)\n"
_PIPELINE = """\
from typing import Annotated

import pp.ns.x
from pivot import Pipeline, directory, stage


@stage
def mk() -> Annotated[dict[str, str], directory]:
    return {{
        "plain.txt": pp.ns.x.f("plain"),
        "extend.txt": pp.ns.x.f("extend"),
        "empty.txt": pp.ns.x.f(""),
        "other.txt": {other!r},
    }}


@stage
def use(parts: dict[str, str]) -> str:
    return pp.ns.x.f("x") + str(len(parts))


with Pipeline("p") as pipeline:
    use(mk())
"""
_REMOVAL_INIT = """\
import os
import pathlib

_LIB = pathlib.Path(__file__).resolve().parent.parent
try:
    MODE = pathlib.Path(os.environ["CFR_MODE"]).read_text().strip()
except FileNotFoundError:
    MODE = "before"
__path__.insert(0, str(_LIB / ("alt_b" if MODE == "after" else "alt_a")))
"""
# One source for every copy, so a stage's code fingerprint is the same whichever copy the program
# holds, and the copy's directory is what f gives.
_SUB = "import pathlib\n\n\ndef f():\n    return pathlib.Path(__file__).parent.name\n"
_REMOVAL_PIPELINE = """\
from typing import Annotated

from pp.sub import f
from pivot import Pipeline, directory, loaders, stage


@stage
def early() -> str:
    return "early=" + f() + "\\n"


@stage
def plan(
    entries: dict[str, str], note: str
) -> Annotated[dict[str, dict[str, str]], directory, loaders.YAML[dict[str, str]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def t(entry: dict[str, str]) -> str:
    return entry["value"] + "\\n"


@stage
def late(member: str) -> str:
    return "late=" + f() + "\\n"


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, str]), early())
    made = t(pipeline.map(planned))
"""
_LATE = "    late(made)\n"
_PLAN = {"a": "kept", "x": "after", "y": "before"}
_REFUSAL = "a worker would import"
_LOCKED = {"plain.txt": "plain", "extend.txt": "extend", "empty.txt": ""}
"""What p/mk writes into each mode file of its output, so what its lock records."""
# The sitecustomize of hold: the pivot process alone imports CFR_HOLD. Where CFR_CONFIRMED names a
# file, each interpreter that confirms worker origins writes a line there as it starts: whether
# the file CFR_MODE names still stands.
_HOLD_SITE = """\
import os
import sys

if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == "pivot":
    __import__(os.environ["CFR_HOLD"])
elif "CFR_CONFIRMED" in os.environ and "report_worker_origins" in " ".join(sys.orig_argv):
    with open(os.environ["CFR_CONFIRMED"], "a") as noted:
        noted.write("stood\\n" if os.path.lexists(os.environ["CFR_MODE"]) else "gone\\n")
"""


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "confirmed-origin-projects")


def _helper_build_libraries(root: pathlib.Path) -> dict[str, str]:
    """The libraries every row's commands import, outside each project: ``pp`` in ``liba`` and
    ``libb`` (restore and publication), ``pp`` with ``alt_a`` and ``alt_b`` in ``removal``, and
    ``hold``, whose ``sitecustomize`` (``_HOLD_SITE``) imports ``CFR_HOLD`` in the ``pivot``
    process alone."""
    root.mkdir()
    liba, libb, removal, hold = (root / name for name in ("liba", "libb", "removal", "hold"))
    (liba / "pp" / "ns").mkdir(parents=True)
    (liba / "pp" / "__init__.py").write_text(_INIT)
    (liba / "pp" / "ns" / "x.py").write_text("def f(value):\n    return value\n")
    (libb / "pp" / "ns").mkdir(parents=True)
    (libb / "pp" / "__init__.py").write_text(_PKGUTIL_INIT)
    (libb / "pp" / "ns" / "bmod.py").write_text("VALUE = 1\n")
    for source in (*liba.rglob("*.py"), *libb.rglob("*.py")):
        py_compile.compile(
            str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH
        )
    for name, text in (
        ("pp/__init__.py", _REMOVAL_INIT),
        ("pp/sub.py", _SUB),
        ("alt_a/sub.py", _SUB),
        ("alt_b/sub.py", _SUB),
    ):
        (removal / name).parent.mkdir(parents=True, exist_ok=True)
        (removal / name).write_text(text)
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(_HOLD_SITE)
    (root / "seed-mode.txt").write_text("plain")
    # The held modules' files must be older, as each command reads its own start, than the
    # margin within which Pivot cannot trust a module imported before its recorder.
    time.sleep((loaded_source._CHANGE_TIME_SLACK_NS + 100_000_000) / 1e9)
    return {}


@pytest.fixture(scope="module")
def libraries(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    root = helpers.shared_directory(tmp_path_factory, "confirmed-origin-libraries") / "libraries"
    helpers.built_once(root, _helper_build_libraries)
    return root


def _helper_env(libraries: pathlib.Path, *entries: str, **values: str) -> dict[str, str | None]:
    """The environment of every command of a row: ``hold`` and ``entries`` of ``libraries`` on
    the search path, no bytecode written, and ``values``."""
    return {
        "PYTHONPATH": os.pathsep.join(
            [
                str(libraries / "hold"),
                *(str(libraries / entry) for entry in entries),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        **values,
    }


def _helper_restore_seed(directory: pathlib.Path, libraries: pathlib.Path) -> None:
    """p/mk runs once, with ``CFR_MODE`` naming a file outside the project that holds ``plain``,
    so ``pp`` extends nothing. p/use never ran: it has no lock and no run-cache row."""
    root, home = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_PIPELINE.format(other="o"))
    env = _helper_env(
        libraries,
        "liba",
        "libb",
        CFR_HOLD="pp.ns",
        CFR_MODE=str(libraries / "seed-mode.txt"),
        CFR_READER="open",
    )
    helpers.ok(helpers.run_pivot(root, home, "repro", "p/mk", extra_env=env))


def _helper_removal_seed(directory: pathlib.Path, libraries: pathlib.Path) -> None:
    """With one worker, p/early, p/plan over keys a, x and y (``_PLAN``) and p/t's instances run
    once, with no p/late, and ``CFR_MODE`` naming no file, so the program holds alt_a's
    ``pp.sub``. Then `pivot run p/plan` runs p/plan alone over key a: its lock lists a alone,
    and p/t@x and p/t@y, which no run of p/t's expansion removed yet, keep their outputs."""
    root, home = helpers.git_project(directory)
    helpers.ok(helpers.run_pivot(root, home, "config", "set", "core.max_workers", "1"))
    (root / "pipeline.py").write_text(_REMOVAL_PIPELINE)
    plan = root / "data" / "raw" / "plan.yaml"
    plan.parent.mkdir(parents=True)
    plan.write_text("".join(f"{key}: {value}\n" for key, value in _PLAN.items()))
    env = _helper_env(
        libraries, "removal", CFR_HOLD="pp.sub", CFR_MODE=str(libraries / "no-mode.txt")
    )
    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env=env))
    plan.write_text("a: kept\n")
    helpers.ok(helpers.run_pivot(root, home, "run", "p/plan", extra_env=env))


def _helper_replace(file: pathlib.Path, text: str) -> None:
    # A committed output can be a read-only link of its cache object.
    file.unlink()
    file.write_text(text)


@pytest.mark.parametrize(
    ("other", "reader", "mode", "edits", "mk", "use"),
    [
        pytest.param(
            "o",
            "open",
            "plain.txt",
            (("plain.txt", "extend"),),
            "restore",
            "cannot_run",
            id="CFR1-restore-changes-a-file-read-by-open",
        ),
        pytest.param(
            "o",
            "open",
            "extend.txt",
            (("other.txt", "edited"),),
            "restore",
            "run",
            id="CFR0-restore-leaves-a-file-read-by-open",
        ),
        pytest.param(
            "o",
            "process",
            "plain.txt",
            (("plain.txt", "extend"),),
            "restore",
            "cannot_run",
            id="CFR1S-restore-changes-a-file-a-process-reads",
        ),
        pytest.param(
            "o",
            "process",
            "extend.txt",
            (("other.txt", "edited"),),
            "restore",
            "run",
            id="CFR0S-restore-leaves-a-file-a-process-reads",
        ),
        pytest.param(
            "o",
            "c-code",
            "plain.txt",
            (("plain.txt", ""),),
            "restore",
            "cannot_run",
            id="CFR1N-restore-changes-a-file-read-in-c",
        ),
        pytest.param(
            "o",
            "c-code",
            "empty.txt",
            (("other.txt", "edited"),),
            "restore",
            "run",
            id="CFR0N-restore-leaves-a-file-read-in-c",
        ),
        pytest.param(
            "o2",
            "open",
            "plain.txt",
            (("plain.txt", "extend"),),
            "run",
            "cannot_run",
            id="CFR1P-publication-changes-a-file-read-by-open",
        ),
        pytest.param(
            "o2",
            "open",
            "extend.txt",
            (),
            "run",
            "run",
            id="CFR0P-publication-leaves-a-file-read-by-open",
        ),
    ],
)
def test_a_kept_confirmation_is_asked_again_after_a_run_write_changes_a_file_its_import_read(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    libraries: pathlib.Path,
    other: str,
    reader: str,
    mode: str,
    edits: tuple[tuple[str, str], ...],
    mk: str,
    use: str,
) -> None:
    """The file ``CFR_MODE`` names, ``mode``, gives ``extend`` when the command starts (``edits``
    put it there where its lock holds ``plain``), so the program holds ``pp.ns`` with portions in
    ``liba`` and ``libb``, and p/mk's check confirms a worker imports the same. Then p/mk's
    output is restored (``edits`` changed it) or published (its code changed with ``other``,
    so it runs), and ``mode`` holds what p/mk's lock records. Where that is ``plain``, the write
    changed ``mode`` and p/use's check must ask the confirming interpreter again, which now
    imports one portion: the run refuses p/use. Where p/mk writes the bytes ``mode`` already
    holds, p/use, which never ran, runs and is not refused."""
    root, home = projects.git_project(
        "restore", functools.partial(_helper_restore_seed, libraries=libraries), tmp_path
    )
    output = root / "data" / "p" / "mk"
    locked = _LOCKED[mode]
    (root / "pipeline.py").write_text(_PIPELINE.format(other=other))
    for name, text in edits:
        _helper_replace(output / name, text)
    env = _helper_env(
        libraries, "liba", "libb", CFR_HOLD="pp.ns", CFR_MODE=str(output / mode), CFR_READER=reader
    )

    ran = helpers.run_pivot(root, home, "repro", "--jsonl", extra_env=env)

    shown = ran.stdout + ran.stderr
    stages = helpers.completed_stages(ran.stdout)
    assert stages["p/mk"]["outcome"] == mk, shown
    assert (output / mode).read_text() == locked
    assert stages["p/use"]["outcome"] == use, shown
    assert (_REFUSAL in str(stages["p/use"]["reason"])) == (use == "cannot_run"), shown


@pytest.mark.parametrize(
    ("mode_key", "late", "late_output"),
    [
        pytest.param(
            "x", "cannot_run", None, id="CFRR1-removal-of-a-file-that-said-after-changes-the-origin"
        ),
        pytest.param(
            "y", "run", "late=alt_a\n", id="CFRR0-removal-of-a-file-that-said-before-leaves-it"
        ),
    ],
)
def test_a_kept_confirmation_is_asked_again_after_a_run_removal_of_a_file_its_import_read(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    libraries: pathlib.Path,
    mode_key: str,
    late: str,
    late_output: str | None,
) -> None:
    """``CFR_MODE`` names p/t@``mode_key``'s output, which says ``after`` (x) or ``before`` (y)
    when the command starts. p/plan's lock lists key a alone and p/late is mapped over p/t's
    instances, so one run skips p/early and p/plan, removes the orphans p/t@x and p/t@y with their
    outputs at p/t's expansion, and only then settles p/late@a. No stage runs before it, so the
    removal is the one write between p/early's check, which confirms where a worker imports
    ``pp.sub``, and p/late@a's, which must ask again. The run's first confirming interpreter,
    p/early's, starts while the file stands, so the run holds a confirmation made before the
    removal that p/late@a's check could reuse. Where the file said ``after``, a worker now
    imports ``pp.sub`` from ``alt_a`` while the program holds ``alt_b``'s, and the run refuses
    p/late@a, which only a confirmation made after the removal finds; where it said ``before``,
    it runs ``alt_a``'s code."""
    root, home = projects.git_project(
        "removal", functools.partial(_helper_removal_seed, libraries=libraries), tmp_path
    )
    data = root / "data" / "p"
    mode = data / f"t@{mode_key}.txt"
    assert mode.read_text() == f"{_PLAN[mode_key]}\n"
    (root / "pipeline.py").write_text(_REMOVAL_PIPELINE + _LATE)
    confirmed = tmp_path / "confirmed.txt"
    confirmed.write_text("")
    env = _helper_env(
        libraries, "removal", CFR_HOLD="pp.sub", CFR_MODE=str(mode), CFR_CONFIRMED=str(confirmed)
    )

    ran = helpers.run_pivot(root, home, "repro", "--jsonl", extra_env=env)

    shown = ran.stdout + ran.stderr
    stages = helpers.completed_stages(ran.stdout)
    assert [stages[name]["outcome"] for name in ("p/early", "p/plan", "p/t@a")] == ["skip"] * 3, (
        shown
    )
    assert [os.path.lexists(data / f"t@{key}.txt") for key in _PLAN] == [True, False, False]
    assert confirmed.read_text().split()[:1] == ["stood"], shown
    assert stages["p/late@a"]["outcome"] == late, shown
    assert (_REFUSAL in str(stages["p/late@a"]["reason"])) == (late == "cannot_run"), shown
    output = data / "late@a.txt"
    assert (output.read_text() if output.exists() else None) == late_output, shown
