"""A worker-origin confirmation the run keeps does not outlive a run write that changes a file
its confirming interpreter read at import.

The program that runs Pivot holds namespace package ``pp.ns`` inside regular package ``pp``. The
``__init__`` of ``pp`` in ``liba`` reads ``mode.txt``, a file of p/mk's directory output, with a
plain ``open`` or through a ``cat`` subprocess, and extends its ``__path__`` over ``libb`` only
where that file says ``extend``. p/mk and p/use both cover ``pp.ns``, so p/mk's check confirms
where a worker imports it before p/mk's restore runs. Where that restore changes ``mode.txt``
(``CFR1``, ``CFR1S``), p/use's check in the same run confirms again: a worker then imports
``pp.ns`` from one portion while the program holds two, and the run refuses p/use. Where the
restore leaves ``mode.txt`` as it was (``CFR0``, ``CFR0S``), p/use skips."""

import os
import pathlib
import py_compile
import time

import pytest

from pivot import loaded_source
from tests import helpers

_READS = {
    "open": "pathlib.Path({mode!r}).read_text()",
    "subprocess": "subprocess.run(['cat', {mode!r}], capture_output=True, text=True).stdout",
}
_INIT = """\
import pathlib
import pkgutil
import subprocess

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
    return {{"mode.txt": pp.ns.x.f({mode!r}), "other.txt": "o"}}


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
    writing ``mode.txt`` holding ``locked``. Before that run ``mode.txt`` is empty, so ``pp``
    extends nothing."""
    root, home = helpers.git_project(tmp_path)
    mode = root / "data" / "p" / "mk" / "mode.txt"
    mode.parent.mkdir(parents=True)
    mode.write_text("")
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
    (root / "pipeline.py").write_text(_PIPELINE.format(mode=locked))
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


@pytest.mark.parametrize("reader", ["open", "subprocess"])
@pytest.mark.parametrize(
    ("locked", "edited", "outcome"),
    [
        pytest.param("plain", "mode.txt", "cannot_run", id="restore-changes-the-read-file"),
        pytest.param("extend", "other.txt", "skip", id="restore-leaves-the-read-file"),
    ],
)
def test_a_kept_confirmation_is_asked_again_after_a_restore_changes_a_file_its_import_read(
    tmp_path: pathlib.Path, locked: str, edited: str, outcome: str, reader: str
) -> None:
    """``mode.txt`` says ``extend`` when the run starts, so the program holds ``pp.ns`` with
    portions in ``liba`` and ``libb``, and p/mk's check confirms a worker imports the same.
    p/mk's output was edited, so the run restores it. Where p/mk's lock holds ``plain``, the
    restore changes ``mode.txt`` and p/use's check must ask the confirming interpreter again,
    which now imports one portion: the run refuses p/use. Where the lock holds ``extend`` and
    ``other.txt`` was edited instead, ``mode.txt`` is unchanged and p/use skips."""
    root, home, env = _helper_project(tmp_path, locked, reader)
    output = root / "data" / "p" / "mk"
    # A committed output can be a read-only link of its cache object.
    (output / edited).unlink()
    (output / edited).write_text("extend" if edited == "mode.txt" else "edited")

    ran = helpers.run_pivot(root, home, "repro", "--jsonl", extra_env=env)

    shown = ran.stdout + ran.stderr
    stages = helpers.completed_stages(ran.stdout)
    assert stages["p/mk"]["outcome"] == "restore", shown
    assert (output / "mode.txt").read_text() == locked
    assert stages["p/use"]["outcome"] == outcome, shown
    if outcome == "cannot_run":
        assert "a worker would import" in str(stages["p/use"]["reason"]), shown
