"""A module that interpreter startup imports is placed by each prediction as its run places it.

A `sitecustomize` on `PYTHONPATH` adds the site directory `sites`, which holds `pthmod.py` and,
in each `.pth` case, `zz_pthmod.pth`, whose import line imports `pthmod` at the start of every
interpreter of the environment. `PYTHONPATH`'s first entry is stage `p/s1`'s directory output,
which holds another `pthmod.py`, so startup imports that one where the output stands, else the
site directory's. Stage `p/s2` reads `pthmod`. After the seed the output is removed, so the run
restores it before `p/s2`: Pivot holds the site directory's copy, while a worker that starts
after the restore imports the output's at startup. The run refuses `p/s2`, and each prediction
(`pivot status`, `api.stage_decisions`, the dry run) gives that outcome, whether the pool starts
after the restore (``pool-after-the-restore``) or before it, for `p/s0`, whose parameter changes
while its output does not (``pool-before-the-restore``). Without the `.pth` line nothing imports
`pthmod` at startup and no surface refuses (``no-pth``), nor does any where the output holds no
`pthmod.py`, so the module startup imports is one no write touches
(``startup-module-no-write-touches``)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

_PIPELINE = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, StageParams, directory, stage

import pthmod

Made = TypedDict("Made", {"out": Annotated[dict[str, str], directory], "stamp.txt": str})


class S0Params(StageParams):
    salt: str = "a"


@stage
def s0(params: S0Params) -> str:
    return "same\\n"


@stage
def s1(gate: str) -> Made:
    return {"out": {OUTPUT_NAME: 'VALUE = "out"\\n'}, "stamp.txt": "stamp\\n"}


@stage
def s2(stamp: str) -> str:
    return str(pthmod.VALUE) + "\\n"


with Pipeline("p") as pipeline:
    made = s1(s0(params=S0Params()))
    s2(made["stamp.txt"])
"""

# `api.stage_decisions` in a new interpreter of the environment: each stage's outcome, run key,
# reason and the stages it waits on, on stdout.
_DECISIONS = """\
import json
import pathlib
import sys

from pivot import api, discovery

root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root))
with api.project_scope(root):
    pipeline = discovery.discover_pipeline(project_root=root)
    rows = api.stage_decisions(pipeline)
print(json.dumps({
    row["stage"]: [row["outcome"], row["run_key"], row["reason"], row["waits_on"]] for row in rows
}))
"""


def _helper_env(root: pathlib.Path, startup: pathlib.Path) -> dict[str, str | None]:
    """The environment each command runs in for the project `root`: `p/s1`'s directory output,
    then the directory of the `sitecustomize`, first on the search path."""
    return {"PYTHONPATH": f"{root / 'data' / 'p' / 's1' / 'out'}{os.pathsep}{startup}"}


def _helper_project(base: pathlib.Path, *, pth: bool, output_name: str) -> pathlib.Path:
    """The project under `base`, beside the site directory and the `sitecustomize` it uses."""
    sites = base / "sites"
    sites.mkdir()
    (sites / "pthmod.py").write_text('VALUE = "site"\n')
    if pth:
        (sites / "zz_pthmod.pth").write_text("import pthmod\n")
    startup = base / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(f"import site\n\nsite.addsitedir({str(sites)!r})\n")
    root = base / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    helpers.ok(_helper_pivot(root, _helper_env(root, startup), "init"))
    (root / "pipeline.py").write_text(_PIPELINE.replace("OUTPUT_NAME", repr(output_name)))
    return root


def _helper_pivot(
    root: pathlib.Path, env: dict[str, str | None], *args: str
) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, root.parent / "home", *args, extra_env=env)


def _helper_decisions(root: pathlib.Path, env: dict[str, str | None]) -> dict[str, list[Any]]:
    """`api.stage_decisions` of `root`, in a new interpreter: each stage's outcome, run key,
    reason and the stages it waits on."""
    decisions = helpers.run_cli(
        root, root.parent / "home", sys.executable, "-c", _DECISIONS, str(root), extra_env=env
    )
    helpers.ok(decisions)
    return json.loads(decisions.stdout.strip().splitlines()[-1])


def _helper_surfaces(
    root: pathlib.Path, env: dict[str, str | None]
) -> tuple[dict[str, dict[str, tuple[str, str | None]]], dict[str, tuple[str, str | None]], str]:
    """Each prediction's outcome and run key of each stage, by surface, then the run's (`pivot
    repro`), and the run's events and errors as text."""
    status = _helper_pivot(root, env, "status", "--json")
    helpers.ok(status)
    decided = _helper_decisions(root, env)
    dry = _helper_pivot(root, env, "repro", "--dry-run", "--json")
    predicted = {
        "status": {
            row["name"]: (row["outcome"], row["run_key"])
            for row in json.loads(status.stdout)["stages"]
        },
        "api": {stage: (row[0], row[1]) for stage, row in decided.items()},
        "dry_run": {
            name: (row["outcome"], row["run_key"])
            for name, row in json.loads(dry.stdout)["stages"].items()
        },
    }
    ran = agreement._Ran(_helper_pivot(root, env, "repro", "--json"))
    told = json.dumps(ran.events) + ran.stderr
    return predicted, {name: (seen.outcome, seen.run_key) for name, seen in ran.items()}, told


@pytest.mark.parametrize(
    ("pth", "output_name", "pool_first", "refused"),
    [
        pytest.param(True, "pthmod.py", False, True, id="pool-after-the-restore"),
        pytest.param(True, "pthmod.py", True, True, id="pool-before-the-restore"),
        pytest.param(False, "pthmod.py", False, False, id="no-pth"),
        pytest.param(True, "other.py", False, False, id="startup-module-no-write-touches"),
    ],
)
def test_each_prediction_places_a_module_startup_imports_as_its_run_does(
    tmp_path: pathlib.Path, pth: bool, output_name: str, pool_first: bool, refused: bool
) -> None:
    """Each surface gives each stage the run's outcome and run key, or says it waits where an
    upstream stage runs first: `p/s2` is refused where startup's import of `pthmod` changes with
    `p/s1`'s restore, naming startup's import, and decided where it does not; with the pool
    started after the restore, no surface waits on `p/s2`. Where a surface waits, a second copy
    of the project runs each stage `p/s2` waits on (`pivot repro`); then `api.stage_decisions`
    gives `p/s2` the outcome and run key a run of that copy gives it."""
    root = _helper_project(tmp_path, pth=pth, output_name=output_name)
    env = _helper_env(root, tmp_path / "startup")
    # With the `.pth` line the seed refuses `p/s2`, whose `pthmod` `p/s1` has just written; the
    # second run starts with that file and settles `p/s2`.
    _helper_pivot(root, env, "repro")
    helpers.ok(_helper_pivot(root, env, "repro"))
    shutil.rmtree(root / "data" / "p" / "s1" / "out")
    second = tmp_path / "second" / "project"
    if pool_first:
        (root / "params.yaml").write_text("p/s0:\n  salt: b\n")
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        shutil.copytree(root, second, symlinks=True, copy_function=agreement._copy_file)
    second_env = _helper_env(second, tmp_path / "startup")

    predicted, ran, told = _helper_surfaces(root, env)

    for surface, decided in predicted.items():
        assert set(decided) == set(ran), (surface, decided, ran)
        for stage, seen in decided.items():
            assert seen[0] == "waits" or seen == ran[stage], (surface, stage, decided, ran)
        assert pool_first or decided["p/s2"] == ran["p/s2"], (surface, decided, ran)
    assert (ran["p/s2"][0] == "cannot_run") == refused, ran
    assert ("imports it at startup" in told) == refused, told[-2000:]
    if not pool_first:
        return
    waits_on = _helper_decisions(second, second_env)["p/s2"][3]
    assert waits_on
    for stage in waits_on:
        helpers.ok(_helper_pivot(second, second_env, "repro", stage, "--json"))
    outcome, run_key, _reason, _waits_on = _helper_decisions(second, second_env)["p/s2"]
    rerun = agreement._Ran(_helper_pivot(second, second_env, "repro", "--json"))
    assert (outcome, run_key) == (rerun["p/s2"].outcome, rerun["p/s2"].run_key), rerun
