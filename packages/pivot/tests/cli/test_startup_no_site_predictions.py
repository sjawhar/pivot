"""Each prediction and the run decide a pipeline whose code reads `sys.flags.no_site` as they
decide one whose code takes the branch of an interpreter started with site's startup, as Pivot's
workers and their children are: Pivot's own children start with `-S` and run site's startup
themselves, with the flags such an interpreter has (`restored_load.run_site`).

A main that imports `colorsys` where `no_site` reads 0 and `wave` where it reads 1, beside the
project's wave.py, starts the pool as a main that imports `colorsys` alone does
(``test_a_main_that_reads_no_site_is_decided_as_one_that_takes_a_workers_branch``). A
`sitecustomize` that imports the library `hidlib` where `no_site` reads 0, beside the project's
hidlib.py and a writer whose first save imports `bridge`, which imports `hidlib`, starts it as a
`sitecustomize` that imports `hidlib` alone does
(``test_a_sitecustomize_that_reads_no_site_is_decided_as_one_that_takes_a_workers_branch``).
Each compares `pivot status --json`, `pivot.api.stage_decisions`, the dry run, its text,
`--explain`, the leave-out dry run and the run, each stage's outcome, run key and the stages it
waits on (outcome and run key on the dry run and the run, the words of its outcome on the dry
run's text), or the error, with the control pipeline's."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any, cast

from tests import helpers
from tests.cli import test_hidden_dependency_predictions as hidden
from tests.cli import test_skip_decision_agreement as agreement
from tests.cli import test_startup_import_predictions as startup_imports

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    type Command = Callable[..., subprocess.CompletedProcess[str]]

_PIPELINE = """\
import dataclasses
import pathlib
from typing import Annotated, ClassVar

from pivot import Pipeline, loaders, stage


@dataclasses.dataclass(frozen=True)
class Noted(loaders.Writer[str]):
    imports_on_save: ClassVar[frozenset[str]] = frozenset({"bridge"})

    def save(self, data: str, path: pathlib.Path) -> None:
        path.write_text(data)


@stage
def s() -> Annotated[str, Noted()]:
    return "made\\n"


with Pipeline("p") as pipeline:
    s()
"""

_DRIVER = """\
import sys

{imported}
from pivot import api

if __name__ == "__main__":
    api.main()
"""

# The predictions each test reads through a command, by the name it gives each, with their
# `pivot` arguments.
_PREDICTIONS = (
    ("status", ("status", "--json")),
    ("dry_run", ("repro", "--dry-run", "--json")),
    ("dry_run_text", ("repro", "--dry-run")),
    ("explain", ("repro", "--explain")),
    ("leave_out", ("repro", "--all", "--keep-going", "--dry-run", "--json")),
)


def _helper_shown(
    surface: str, proc: subprocess.CompletedProcess[str], root: pathlib.Path
) -> tuple[int, str | None, object]:
    """What `surface` (`proc`, run in project `root`) shows: its exit code, its error, with each
    path in `root` named from `<project>`, and, where it succeeded, each stage's outcome and run
    key, with the stages it waits on on `pivot status`, or on the dry run's text the words of its
    outcome."""
    if proc.returncode != 0:
        return proc.returncode, hidden._error(proc, root), None
    if surface == "status":
        rows = cast("list[dict[str, Any]]", json.loads(proc.stdout)["stages"])
        return (
            0,
            None,
            {
                row["name"]: agreement._seen(row, row["upstream_stale"])
                for row in rows
                if row["status"] != "orphaned"
            },
        )
    if surface == "run":
        decided = agreement._Ran(proc)
        return 0, None, {name: (seen.outcome, seen.run_key) for name, seen in decided.items()}
    return 0, None, hidden._decisions(surface, proc)


def _helper_surfaces(
    root: pathlib.Path, command: Command, env: dict[str, str | None]
) -> dict[str, tuple[int, str | None, object]]:
    """What each prediction of `_PREDICTIONS` shows of project `root` (`_helper_shown`), each
    command run by `command`; what `api.stage_decisions`, in a new interpreter of `env`, gives
    each stage, its outcome, run key and the stages it waits on; then what the run shows."""
    shown = {
        surface: _helper_shown(surface, command(root, *args), root)
        for surface, args in _PREDICTIONS
    }
    decided = startup_imports._helper_decisions(root, env)
    shown["api"] = (
        0,
        None,
        {stage: agreement.Seen(row[0], row[1], row[3]) for stage, row in decided.items()},
    )
    shown["run"] = _helper_shown("run", command(root, "repro", "--json"), root)
    return shown


def _helper_project(base: pathlib.Path, command: Command, files: dict[str, str]) -> pathlib.Path:
    """The project `base/project`, initialised by `command`, holding `_PIPELINE` and `files`."""
    root = base / "project"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    helpers.ok(command(root, "init"))
    (root / "pipeline.py").write_text(_PIPELINE)
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def _helper_driven(
    driver: pathlib.Path, env: dict[str, str | None], root: pathlib.Path, *args: str
) -> subprocess.CompletedProcess[str]:
    """`python driver ARGS` in project `root`, `driver` a program that runs Pivot's command line
    (`pivot.api.main`)."""
    return helpers.run_cli(
        root, root.parent / "home", sys.executable, str(driver), *args, extra_env=env
    )


def _helper_pivot(
    env: dict[str, str | None], root: pathlib.Path, *args: str
) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, root.parent / "home", *args, extra_env=env)


def _helper_library(base: pathlib.Path) -> pathlib.Path:
    """The directory `base/sites`, holding the library `hidlib` and `bridge`, which imports it."""
    sites = base / "sites"
    sites.mkdir(parents=True)
    (sites / "hidlib.py").write_text("VALUE = 'library'\n")
    (sites / "bridge.py").write_text("import hidlib\n")
    return sites


def test_a_main_that_reads_no_site_is_decided_as_one_that_takes_a_workers_branch(
    tmp_path: pathlib.Path,
) -> None:
    """The project holds wave.py. Its main, a driver of Pivot's command line, imports
    `colorsys` where `sys.flags.no_site` reads 0, as in the manager the pool starts, and `wave`
    where it reads 1; the control's main imports `colorsys` alone. Every prediction and the run
    decide the first as they decide the control, which runs `p/s`."""
    shown = dict[str, dict[str, tuple[int, str | None, object]]]()
    for name, imported in (
        ("branching", "if sys.flags.no_site:\n    import wave\nelse:\n    import colorsys"),
        ("control", "import colorsys"),
    ):
        base = tmp_path / name
        driver = base / "driver" / "driver.py"
        driver.parent.mkdir(parents=True)
        driver.write_text(_DRIVER.format(imported=imported))
        env: dict[str, str | None] = {"PYTHONPATH": str(_helper_library(base))}
        command = functools.partial(_helper_driven, driver, env)
        root = _helper_project(base, command, {"wave.py": "VALUE = 'project'\n"})
        shown[name] = _helper_surfaces(root, command, env)

    assert shown["branching"] == shown["control"], shown
    assert shown["control"]["run"][:2] == (0, None), shown


def test_a_sitecustomize_that_reads_no_site_is_decided_as_one_that_takes_a_workers_branch(
    tmp_path: pathlib.Path,
) -> None:
    """The project holds hidlib.py, and `p/s` saves through a writer whose first save imports
    `bridge`, which imports `hidlib`. The `sitecustomize` imports the library `hidlib` where
    `sys.flags.no_site` reads 0, as in each child the pool starts, so `bridge` finds it held;
    the control's imports it alone. Every prediction and the run decide the first as they decide
    the control, which runs `p/s`."""
    shown = dict[str, dict[str, tuple[int, str | None, object]]]()
    for name, imported in (
        ("branching", "if sys.flags.no_site:\n    import colorsys\nelse:\n    import hidlib\n"),
        ("control", "import hidlib\n"),
    ):
        base = tmp_path / name
        startup = base / "startup"
        startup.mkdir(parents=True)
        (startup / "sitecustomize.py").write_text("import sys\n" + imported)
        env: dict[str, str | None] = {
            "PYTHONPATH": os.pathsep.join((str(startup), str(_helper_library(base))))
        }
        command = functools.partial(_helper_pivot, env)
        root = _helper_project(base, command, {"hidlib.py": "VALUE = 'project'\n"})
        shown[name] = _helper_surfaces(root, command, env)

    assert shown["branching"] == shown["control"], shown
    assert shown["control"]["run"][:2] == (0, None), shown
