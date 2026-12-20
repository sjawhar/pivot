"""A worker-origin confirmation the run keeps does not outlive a run write that changes a file
its confirming interpreter read at import.

The program that runs Pivot holds namespace package ``pp.ns`` inside regular package ``pp``. The
``__init__`` of ``pp`` in ``liba`` reads ``mode.txt``, a file of p/mk's directory output, and
extends its ``__path__`` over ``libb`` only where that read gives ``extend``. It reads the file
with a plain ``open``, through a ``cat`` process, or in C (``sqlite3`` opens it read-only: an
empty file is an empty database, which gives ``extend``; any other text is no database). p/mk and
p/use both cover ``pp.ns``, so p/mk's check confirms where a worker imports it before p/mk's
restore, or its run and publication, writes ``mode.txt``. Where that write changes ``mode.txt``
(``CFR1``, ``CFR1S``, ``CFR1N``, ``CFR1P``), p/use's check in the same run confirms again: a
worker then imports ``pp.ns`` from one portion while the program holds two, and the run refuses
p/use. Where the write leaves ``mode.txt``'s bytes as they were (``CFR0``, ``CFR0S``, ``CFR0N``,
``CFR0P``), p/use skips, or runs where p/mk's new output changed its input."""

import os
import pathlib
import py_compile
import time

import pytest

from pivot import loaded_source
from tests import helpers

_READS = {
    "open": "pathlib.Path({mode!r}).read_text()",
    "process": "subprocess.run(['cat', {mode!r}], capture_output=True, text=True).stdout",
    "c-code": "_sqlite_mode({mode!r})",
}
_INIT = """\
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


if READ == "extend":
    __path__ = pkgutil.extend_path(__path__, __name__)
"""
_PKGUTIL_INIT = "import pkgutil\n\n__path__ = pkgutil.extend_path(__path__, __name__)\n"
_PIPELINE = """\
from typing import Annotated

import pp.ns.x
from pivot import Pipeline, directory, stage


@stage
def mk() -> Annotated[dict[str, str], directory]:
    return {{"mode.txt": pp.ns.x.f({mode!r}), "other.txt": {other!r}}}


@stage
def use(parts: dict[str, str]) -> str:
    return pp.ns.x.f("x") + str(len(parts))


with Pipeline("p") as pipeline:
    use(mk())
"""


def _helper_project(
    tmp_path: pathlib.Path, locked: str, reader: str
) -> tuple[pathlib.Path, pathlib.Path, dict[str, str | None]]:
    """The project, its home and the environment of every command: ``pp`` in ``liba`` and in
    ``libb``, its ``liba`` initializer reading ``mode.txt`` by ``reader``, held by the ``pivot``
    process alone (a ``sitecustomize`` it alone runs), and p/mk and p/use run once with p/mk
    writing ``mode.txt`` holding ``locked``. Before that run ``mode.txt`` holds ``plain``, which
    every reader takes as no ``extend``, so ``pp`` extends nothing."""
    root, home = helpers.git_project(tmp_path)
    mode = root / "data" / "p" / "mk" / "mode.txt"
    mode.parent.mkdir(parents=True)
    mode.write_text("plain")
    liba, libb, hold = tmp_path / "liba", tmp_path / "libb", tmp_path / "hold"
    (liba / "pp" / "ns").mkdir(parents=True)
    (liba / "pp" / "__init__.py").write_text(
        _INIT.replace("READ", _READS[reader].format(mode=str(mode)))
    )
    (liba / "pp" / "ns" / "x.py").write_text("def f(value):\n    return value\n")
    (libb / "pp" / "ns").mkdir(parents=True)
    (libb / "pp" / "__init__.py").write_text(_PKGUTIL_INIT)
    (libb / "pp" / "ns" / "bmod.py").write_text("VALUE = 1\n")
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(
        "import os\nimport sys\n\n"
        + "if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == 'pivot':\n"
        + "    import pp.ns  # noqa: F401\n"
    )
    (root / "pipeline.py").write_text(_PIPELINE.format(mode=locked, other="o"))
    for source in (*liba.rglob("*.py"), *libb.rglob("*.py")):
        py_compile.compile(
            str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH
        )
    env: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join(
            [str(hold), str(liba), str(libb), os.environ.get("PYTHONPATH", "")]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # The held modules' files must be older, as each command reads its own start, than the
    # margin within which Pivot cannot trust a module imported before its recorder.
    time.sleep((loaded_source._CHANGE_TIME_SLACK_NS + 100_000_000) / 1e9)
    helpers.ok(helpers.run_pivot(root, home, "repro", extra_env=env))
    return root, home, env


def _helper_replace(file: pathlib.Path, text: str) -> None:
    # A committed output can be a read-only link of its cache object.
    file.unlink()
    file.write_text(text)


@pytest.mark.parametrize(
    ("write", "reader", "changes"),
    [
        pytest.param("restore", "open", True, id="CFR1-restore-changes-a-file-read-by-open"),
        pytest.param("restore", "open", False, id="CFR0-restore-leaves-a-file-read-by-open"),
        pytest.param("restore", "process", True, id="CFR1S-restore-changes-a-file-a-process-reads"),
        pytest.param("restore", "process", False, id="CFR0S-restore-leaves-a-file-a-process-reads"),
        pytest.param("restore", "c-code", True, id="CFR1N-restore-changes-a-file-read-in-c"),
        pytest.param("restore", "c-code", False, id="CFR0N-restore-leaves-a-file-read-in-c"),
        pytest.param("publish", "open", True, id="CFR1P-publication-changes-a-file-read-by-open"),
        pytest.param("publish", "open", False, id="CFR0P-publication-leaves-a-file-read-by-open"),
    ],
)
def test_a_kept_confirmation_is_asked_again_after_a_run_write_changes_a_file_its_import_read(
    tmp_path: pathlib.Path, write: str, reader: str, changes: bool
) -> None:
    """``mode.txt`` gives ``extend`` when the command starts, so the program holds ``pp.ns`` with
    portions in ``liba`` and ``libb``, and p/mk's check confirms a worker imports the same. Then
    p/mk's output is restored (it was edited) or published (p/mk's code changed, so it runs).
    Where p/mk's lock holds ``plain``, that write changes ``mode.txt`` and p/use's check must ask
    the confirming interpreter again, which now imports one portion: the run refuses p/use. Where
    p/mk writes the bytes ``mode.txt`` already holds, p/use skips after a restore of the edited
    ``other.txt``, and runs after a publication, which changed ``other.txt``."""
    extend = "" if reader == "c-code" else "extend"
    locked = "plain" if changes else extend
    root, home, env = _helper_project(tmp_path, locked, reader)
    output = root / "data" / "p" / "mk"
    if write == "publish":
        (root / "pipeline.py").write_text(_PIPELINE.format(mode=locked, other="o2"))
    if changes:
        _helper_replace(output / "mode.txt", extend)
    elif write == "restore":
        _helper_replace(output / "other.txt", "edited")

    ran = helpers.run_pivot(root, home, "repro", "--jsonl", extra_env=env)

    shown = ran.stdout + ran.stderr
    stages = helpers.completed_stages(ran.stdout)
    assert stages["p/mk"]["outcome"] == ("restore" if write == "restore" else "run"), shown
    assert (output / "mode.txt").read_text() == locked
    if changes:
        assert stages["p/use"]["outcome"] == "cannot_run", shown
        assert "a worker would import" in str(stages["p/use"]["reason"]), shown
    else:
        assert stages["p/use"]["outcome"] == ("skip" if write == "restore" else "run"), shown
