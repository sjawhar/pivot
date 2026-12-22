"""Each prediction probes the start of the run's worker pool with the modules startup imports in
the run's probe children.

A `sitecustomize` on `PYTHONPATH` adds the site directory `sites`, which holds the libraries
`hidlib` and `bridge` (which imports `hidlib`), a `startmod.py` and `zz_startmod.pth`, whose
import line imports `startmod` at the start of every interpreter of the environment.
`PYTHONPATH`'s first entry is stage `p/s1`'s directory output, so startup imports the output's
`startmod.py` where it stands, else the site directory's. The output's imports `hidlib`. Stage
`p/s2` saves through a writer whose `imports_on_save` names `bridge`, so the pool's start probes
an import of `bridge`. After the seeds the project root gets a `hidlib.py`, which hides the
library's name, `p/s1`'s output is removed, so the run restores it, and `p/s2`'s parameter
changes, so the run starts the pool after that restore. Where the restore writes `startmod.py`,
each probe child's startup imports the library's `hidlib`, which the root's file then hides from
no import: the run starts the pool, and each prediction (the dry run, its text form,
`--explain` and the leave-out dry run) allows it too
(``the-restore-changes-startups-import``). Where the restore writes only `other.py`, `bridge`'s
import finds the root's `hidlib.py`, and the run and every prediction refuse alike
(``the-restore-touches-no-startup-import``)."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

_PIPELINE = """\
import dataclasses
import pathlib
from typing import Annotated, ClassVar, TypedDict

from pivot import Pipeline, StageParams, directory, loaders, stage

Made = TypedDict("Made", {"out": Annotated[dict[str, str], directory], "stamp.txt": str})


@dataclasses.dataclass(frozen=True)
class Noted(loaders.Writer[str]):
    imports_on_save: ClassVar[frozenset[str]] = frozenset({"bridge"})

    def save(self, data: str, path: pathlib.Path) -> None:
        path.write_text(data)


class S1Params(StageParams):
    salt: str = "a"


class S2Params(StageParams):
    salt: str = "a"


@stage
def s1(params: S1Params) -> Made:
    return {"out": {OUTPUT_NAME: "import hidlib\\nVALUE = 'out'\\n"}, "stamp.txt": "stamp\\n"}


@stage
def s2(stamp: str, params: S2Params) -> Annotated[str, Noted()]:
    return stamp + params.salt + "\\n"


with Pipeline("p") as pipeline:
    made = s1(params=S1Params())
    s2(made["stamp.txt"], params=S2Params())
"""

_HIDDEN = "would replace module 'hidlib'"


def _helper_env(root: pathlib.Path, startup: pathlib.Path) -> dict[str, str | None]:
    """The environment each command runs in for the project `root`: `p/s1`'s directory output,
    then the directory of the `sitecustomize`, first on the search path."""
    return {"PYTHONPATH": f"{root / 'data' / 'p' / 's1' / 'out'}{os.pathsep}{startup}"}


def _helper_pivot(
    root: pathlib.Path, env: dict[str, str | None], *args: str
) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, root.parent / "home", *args, extra_env=env)


def _helper_refused(proc: subprocess.CompletedProcess[str]) -> tuple[bool, bool]:
    """Whether the command names the hidden `hidlib`, and whether it failed."""
    return _HIDDEN in proc.stdout + proc.stderr, proc.returncode != 0


@pytest.mark.parametrize(
    ("output_name", "refused"),
    [
        pytest.param("startmod.py", False, id="the-restore-changes-startups-import"),
        pytest.param("other.py", True, id="the-restore-touches-no-startup-import"),
    ],
)
def test_each_prediction_probes_the_pool_start_with_the_runs_startup_imports(
    tmp_path: pathlib.Path, output_name: str, refused: bool
) -> None:
    """Each prediction refuses the pool's start, naming the hidden `hidlib`, where its run does,
    and allows it where its run does."""
    sites = tmp_path / "sites"
    sites.mkdir()
    (sites / "hidlib.py").write_text("VALUE = 'lib'\n")
    (sites / "bridge.py").write_text("import hidlib\n\nVALUE = hidlib.VALUE\n")
    (sites / "startmod.py").write_text("VALUE = 'site'\n")
    (sites / "zz_startmod.pth").write_text("import startmod\n")
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(f"import site\n\nsite.addsitedir({str(sites)!r})\n")
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    env = _helper_env(root, startup)
    helpers.ok(_helper_pivot(root, env, "init"))
    (root / "pipeline.py").write_text(_PIPELINE.replace("OUTPUT_NAME", repr(output_name)))
    for _ in range(2):
        helpers.ok(_helper_pivot(root, env, "repro"))
    (root / "hidlib.py").write_text("VALUE = 'project'\n")
    (root / "params.yaml").write_text("p/s2:\n  salt: b\n")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    shutil.rmtree(root / "data" / "p" / "s1" / "out")
    twin = tmp_path / "twin" / "project"
    shutil.copytree(root, twin, symlinks=True, copy_function=agreement._copy_file)
    twin_env = _helper_env(twin, startup)

    shown = {
        name: _helper_refused(_helper_pivot(root, env, *args))
        for name, args in (
            ("dry_run", ("repro", "--dry-run", "--json")),
            ("dry_run_text", ("repro", "--dry-run")),
            ("explain", ("repro", "--explain")),
        )
    }
    shown["run"] = _helper_refused(_helper_pivot(root, env, "repro", "--json"))
    leave_out = ("repro", "--all", "--keep-going")
    shown["leave_out_dry_run"] = _helper_refused(
        _helper_pivot(twin, twin_env, *leave_out, "--dry-run", "--json")
    )
    shown["leave_out_run"] = _helper_refused(_helper_pivot(twin, twin_env, *leave_out, "--json"))

    assert shown == dict.fromkeys(shown, (refused, refused)), shown
