"""The worker pool's hidden-dependency check of the run and of each prediction judges the loaders
of the imports after interpreter startup, not those startup itself loads through.

A `sitecustomize` on `PYTHONPATH` puts first a path hook whose table loads the `.py` files of the
directory `plugins` with `OwnData`, a `SourceFileLoader` whose `get_data` is its own, which Pivot
cannot measure, and imports `vr_plugin` from there through it: every interpreter of the
environment loads it so at startup, each probe child of the check included. The project root
holds a `hidlib.py`, which hides the library `hidlib` in `sites`, also on `PYTHONPATH`, and no
child imports `hidlib`. Each probe child drops startup's note, as the interpreter that confirms
a worker's imports drops it, so the run starts the pool and runs `p/s`, and each prediction (the
dry run, its text form, `--explain` and the leave-out dry run) allows the pool too, naming
`hidlib` nowhere, while `pivot status --json` and `pivot.api.stage_decisions` give `p/s` the
run's outcome and run key."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, cast

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement
from tests.cli import test_startup_hidden_dependency_predictions as hidden_startup
from tests.cli import test_startup_import_predictions as startup_imports

if TYPE_CHECKING:
    import pathlib

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def s() -> str:
    return "made\\n"


with Pipeline("p") as pipeline:
    s()
"""

_SITECUSTOMIZE = """\
import importlib.machinery
import os
import sys


class OwnData(importlib.machinery.SourceFileLoader):
    def get_data(self, path):
        with open(path, "rb") as opened:
            return opened.read()


_table = importlib.machinery.FileFinder.path_hook((OwnData, [".py"]))
_TAKEN = os.path.realpath({plugins!r})


def _taken(path):
    if os.path.realpath(path) != _TAKEN:
        raise ImportError("a path entry this hook does not take", path=path)
    return _table(path)


sys.path_hooks.insert(0, _taken)
sys.path.append({plugins!r})
import vr_plugin
"""


def test_no_prediction_refuses_the_pool_for_a_loader_only_startup_loads_through(
    tmp_path: pathlib.Path,
) -> None:
    """The run starts the pool and runs `p/s`, and no prediction refuses it: each names the
    hidden `hidlib` nowhere and succeeds, as its run does, and `pivot status --json` and
    `pivot.api.stage_decisions` give `p/s` the run's outcome, run key and no stage it waits on."""
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "vr_plugin.py").write_text("VALUE = 'plugin'\n")
    sites = tmp_path / "sites"
    sites.mkdir()
    (sites / "hidlib.py").write_text("VALUE = 'lib'\n")
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_SITECUSTOMIZE.format(plugins=str(plugins)))
    env: dict[str, str | None] = {"PYTHONPATH": f"{startup}{os.pathsep}{sites}"}
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    helpers.ok(startup_imports._helper_pivot(root, env, "init"))
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "hidlib.py").write_text("VALUE = 'project'\n")
    twin = tmp_path / "twin" / "project"
    shutil.copytree(root, twin, symlinks=True)

    shown = {
        name: hidden_startup._helper_refused(startup_imports._helper_pivot(root, env, *args))
        for name, args in (
            ("dry_run", ("repro", "--dry-run", "--json")),
            ("dry_run_text", ("repro", "--dry-run")),
            ("explain", ("repro", "--explain")),
        )
    }
    status = startup_imports._helper_pivot(root, env, "status", "--json")
    shown["status"] = hidden_startup._helper_refused(status)
    rows = cast("list[dict[str, Any]]", json.loads(status.stdout)["stages"])
    predicted = {
        "status": {
            row["name"]: agreement._seen(row, row["upstream_stale"])
            for row in rows
            if row["status"] != "orphaned"
        },
        "api": {
            stage: agreement.Seen(row[0], row[1], row[3])
            for stage, row in startup_imports._helper_decisions(root, env).items()
        },
    }
    ran = startup_imports._helper_pivot(root, env, "repro", "--json")
    shown["run"] = hidden_startup._helper_refused(ran)
    leave_out = ("repro", "--all", "--keep-going")
    shown["leave_out_dry_run"] = hidden_startup._helper_refused(
        startup_imports._helper_pivot(twin, env, *leave_out, "--dry-run", "--json")
    )
    leave_out_ran = startup_imports._helper_pivot(twin, env, *leave_out, "--json")
    shown["leave_out_run"] = hidden_startup._helper_refused(leave_out_ran)

    assert shown == dict.fromkeys(shown, (False, False)), shown
    assert helpers.stage_statuses(ran.stdout) == {"p/s": "ran"}, ran.stdout
    assert helpers.stage_statuses(leave_out_ran.stdout) == {"p/s": "ran"}, leave_out_ran.stdout
    assert predicted == dict.fromkeys(predicted, dict(agreement._Ran(ran))), (predicted, ran.stdout)
