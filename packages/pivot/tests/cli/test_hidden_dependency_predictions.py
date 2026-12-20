"""Each prediction of a run refuses where that run's worker pool refuses to start. Once the settle
of the first stage the run sends to a worker ran, the pool checks that no file of the project
folder or the working directory hides a module its child processes import; so each prediction
makes that check on the workspace as the run's writes up to then leave it, not on the disk
before them.

A random.py the start restores (``--checkout-missing``) hides random, at the project root
(``restored-at-the-root``) or in the working directory, where only a child's start looks
(``restored-in-the-cwd``); a csv.py restored there hides nothing, since only a worker imports
csv, on a path without that directory (``restored-in-the-cwd-imported-by-workers``). A link
random.py at the root into the output of an old instance, which the start removes, stops hiding
random then (``removed-with-an-old-instance``). A link random.py at the root into the output of
a cached stage, which that stage's restore brings back before the first stage that runs, hides
random from then on (``restored-by-a-cached-stage``). Each control keeps the file on the disk
throughout.

The normal test job runs each case on a part of the predictions (``_PARTS``): between them the
parts hold each prediction that makes the check. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to
N-1 of the full grid (``_FULL``, each case on every prediction), and
``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a range that is empty or reaches past the grid
fails ``test_hidden_dependency_prediction_parts_cover_every_surface``.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import stat
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable

# p/use reads data/raw/seed.txt
_USE = """\
from pivot import Pipeline, stage


@stage
def use(raw: str) -> str:
    return raw.upper()


with Pipeline("p") as pipeline:
    use(pipeline.input("seed.txt"))
"""

# p/a writes the directory data/p/a, holding random.py; p/b reads it
_CACHED = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(raw: str) -> Annotated[dict[str, str], directory]:
    return {"random.py": raw}


@stage
def b(files: dict[str, str]) -> str:
    return "".join(sorted(files))


with Pipeline("p") as pipeline:
    b(a(pipeline.input("seed.txt")))
"""

_PLAN = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


"""

# q/T mapped over plan's files: q/T@x writes the directory data/q/T@x, holding random.py
_MAPPED = (
    _PLAN
    + "@stage\n"
    + "def T(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:\n"
    + '    return {"random.py": "\\n"}\n\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)

# q/T no longer mapped (a plot), so a run's start removes q/T@x; q/n reads data/raw/seed.txt
_UNMAPPED = (
    _PLAN
    + "@stage\n"
    + "def T(\n"
    + "    entries: dict[str, int],\n"
    + ") -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def n(raw: str) -> str:\n"
    + "    return raw.upper()\n\n\n"
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + '    n(pipeline.input("seed.txt"))\n'
)


def _seed_file(root: pathlib.Path) -> None:
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")


def _tracked(path: str, directory: pathlib.Path) -> None:
    """p/use, and the empty file ``path``, tracked."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(_USE)
    tracked = root / path
    tracked.parent.mkdir(parents=True, exist_ok=True)
    tracked.write_text("")
    helpers.ok(agreement._cli(root, "track", path))


def _cached(directory: pathlib.Path) -> None:
    """p/a and p/b, p/a run alone, and the link random.py at the root to the random.py of p/a's
    output."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(_CACHED)
    agreement._seed(root, "p/a")
    (root / "random.py").symlink_to("data/p/a/random.py")
    assert (root / "random.py").is_file()


def _old_instance(target: str, directory: pathlib.Path) -> None:
    """q/T mapped over key x and run, then no longer mapped, beside q/n, which never ran; the link
    random.py at the root to ``target``, beside the user's lib/random.py."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "data" / "raw" / "plan.yaml").write_text("x: 1\n")
    (root / "pipeline.py").write_text(_MAPPED)
    agreement._seed(root)
    (root / "pipeline.py").write_text(_UNMAPPED)
    (root / "lib").mkdir()
    (root / "lib" / "random.py").write_text("")
    (root / "random.py").symlink_to(target)
    assert (root / "random.py").is_file()


class _Case(NamedTuple):
    """A project (``build``, built once under ``key``) with each path of ``gone`` deleted; the
    options of its run, the stage its run forms (`pivot run`) target, the directory each command
    starts in, inside the project, and each entry the pool of its run refuses, with the module
    it hides, sorted."""

    key: str
    build: Callable[[pathlib.Path], None]
    options: tuple[str, ...]
    stage: str
    cwd: str = "."
    gone: tuple[str, ...] = ()
    refused: tuple[tuple[str, str], ...] = ()


_RESTORES = ("--checkout-missing",)
_AT_THE_ROOT = (("random.py", "random"),)
_IN_THE_CWD = (("sub/random.py", "random"),)

_CASES = {
    "restored-at-the-root": _Case(
        "tracked-random",
        functools.partial(_tracked, "random.py"),
        _RESTORES,
        "p/use",
        gone=("random.py",),
        refused=_AT_THE_ROOT,
    ),
    "kept-at-the-root": _Case(
        "tracked-random",
        functools.partial(_tracked, "random.py"),
        _RESTORES,
        "p/use",
        refused=_AT_THE_ROOT,
    ),
    "restored-in-the-cwd": _Case(
        "tracked-sub-random",
        functools.partial(_tracked, "sub/random.py"),
        _RESTORES,
        "p/use",
        cwd="sub",
        gone=("sub/random.py",),
        refused=_IN_THE_CWD,
    ),
    "kept-in-the-cwd": _Case(
        "tracked-sub-random",
        functools.partial(_tracked, "sub/random.py"),
        _RESTORES,
        "p/use",
        cwd="sub",
        refused=_IN_THE_CWD,
    ),
    "restored-in-the-cwd-imported-by-workers": _Case(
        "tracked-sub-csv",
        functools.partial(_tracked, "sub/csv.py"),
        _RESTORES,
        "p/use",
        cwd="sub",
        gone=("sub/csv.py",),
    ),
    "removed-with-an-old-instance": _Case(
        "instance-link",
        functools.partial(_old_instance, "data/q/T@x/random.py"),
        (),
        "q/n",
    ),
    "kept-outside-every-output": _Case(
        "user-link",
        functools.partial(_old_instance, "lib/random.py"),
        (),
        "q/n",
        refused=_AT_THE_ROOT,
    ),
    "restored-by-a-cached-stage": _Case(
        "cached-link", _cached, (), "p/b", gone=("data/p/a",), refused=_AT_THE_ROOT
    ),
    "kept-by-a-cached-stage": _Case("cached-link", _cached, (), "p/b", refused=_AT_THE_ROOT),
}

# Each prediction that makes the pool's check: `repro --dry-run --json`, `repro --dry-run`,
# `repro --explain`, the leave-out dry run, `run --dry-run --json` and `run --explain`
_SURFACES = ("dry_run", "dry_run_text", "explain", "leave_out", "run_dry_run", "run_explain")

# The run each prediction predicts
_PREDICTS = {
    "dry_run": "repro",
    "dry_run_text": "repro",
    "explain": "repro",
    "leave_out": "leave_out",
    "run_dry_run": "run",
    "run_explain": "run",
}

_TEST = "test_each_prediction_refuses_where_its_run_refuses"

# The predictions each case reads in the normal test job, by the test's node name
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_TEST}[restored-at-the-root]": ("dry_run", "run_explain"),
    f"{_TEST}[kept-at-the-root]": ("explain",),
    f"{_TEST}[restored-in-the-cwd]": ("dry_run_text", "run_dry_run"),
    f"{_TEST}[kept-in-the-cwd]": ("leave_out",),
    f"{_TEST}[restored-in-the-cwd-imported-by-workers]": ("explain",),
    f"{_TEST}[removed-with-an-old-instance]": ("leave_out", "explain"),
    f"{_TEST}[kept-outside-every-output]": ("dry_run",),
    f"{_TEST}[restored-by-a-cached-stage]": ("dry_run", "explain"),
    f"{_TEST}[kept-by-a-cached-stage]": ("dry_run_text",),
}

# The full grid: each case, on every prediction
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "hidden-dependency-projects")


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the test of ``request`` reads: each one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return _SURFACES if case in _SEEDED else _PARTS[case]


def _command(case: _Case, surface: str) -> tuple[str, ...]:
    """The `pivot` command of prediction ``surface`` of ``case``'s run."""
    return {
        "dry_run": ("repro", *case.options, "--dry-run", "--json"),
        "dry_run_text": ("repro", *case.options, "--dry-run"),
        "explain": ("repro", *case.options, "--explain"),
        "leave_out": ("repro", "--all", "--keep-going", *case.options, "--dry-run", "--json"),
        "run_dry_run": ("run", case.stage, *case.options, "--dry-run", "--json"),
        "run_explain": ("run", case.stage, *case.options, "--explain"),
    }[surface]


def _run_command(case: _Case, run: str) -> tuple[str, ...]:
    """The `pivot` command of run ``run`` (of ``_PREDICTS``) of ``case``."""
    return {
        "repro": ("repro", *case.options, "--json"),
        "leave_out": ("repro", "--all", "--keep-going", *case.options, "--json"),
        "run": ("run", case.stage, *case.options, "--json"),
    }[run]


def _delete(path: pathlib.Path) -> None:
    """Delete the file, link or directory ``path``, a read-only one and its members included."""
    mode = stat.S_IMODE(path.parent.stat().st_mode)
    path.parent.chmod(mode | stat.S_IWUSR)
    try:
        if path.is_dir() and not path.is_symlink():
            for top, _dirs, _files in os.walk(path):
                os.chmod(top, stat.S_IRWXU)
            shutil.rmtree(path)
        else:
            path.unlink()
    finally:
        path.parent.chmod(mode)


def _copy(projects: helpers.SharedProjects, case: _Case, directory: pathlib.Path) -> pathlib.Path:
    """A copy in ``directory`` of ``case``'s project, each path of its ``gone`` deleted."""
    root, _ = projects.git_project(case.key, case.build, directory)
    for path in case.gone:
        _delete(root / path)
    return root


def _pivot(root: pathlib.Path, case: _Case, *args: str) -> subprocess.CompletedProcess[str]:
    """`pivot` with ``args`` in project ``root``, started in ``case``'s directory."""
    return helpers.run_pivot(root / case.cwd, agreement._home(root), *args)


def _error(proc: subprocess.CompletedProcess[str]) -> str | None:
    """The error ``proc`` ended with, its words joined by single spaces: from the last line of
    its stderr that starts with ``Error: `` to its end; None where there is none."""
    lines = proc.stderr.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("Error: ")]
    if not starts:
        return None
    return " ".join(" ".join(lines[starts[-1] :]).split())


def _refused(proc: subprocess.CompletedProcess[str]) -> list[tuple[str, str]]:
    """Each entry the error of ``proc`` names as hiding a module, with that module, sorted."""
    return sorted(re.findall(r"(\S+) would replace module '([^']+)'", _error(proc) or ""))


def _decisions(surface: str, proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """What prediction ``surface`` (``proc``) shows of each stage: its outcome and run key, and
    on the `--dry-run` text the words of its outcome."""
    if surface == "dry_run_text":
        words = "|".join(helpers.DRY_RUN_WORDS.values())
        return dict(re.findall(rf"^  ([^:\n]+): ({words}) \(", proc.stdout, re.MULTILINE))
    if surface in ("explain", "run_explain"):
        rows = agreement._text_rows(proc.stderr)
        return {name: (seen.outcome, seen.run_key) for name, seen in rows.items()}
    stages = cast("dict[str, dict[str, Any]]", json.loads(proc.stdout)["stages"])
    return {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}


def _shown(surface: str, seen: agreement.Seen) -> Any:
    """What prediction ``surface`` shows of a stage its run decides as ``seen``."""
    if surface == "dry_run_text":
        return helpers.DRY_RUN_WORDS[seen.outcome]
    return (seen.outcome, seen.run_key)


def _assert_predicts(
    surface: str,
    predicted: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
) -> None:
    """Prediction ``surface`` (``predicted``) ends as its run ``ran`` does: where that run
    refuses, it refuses with the run's error; else it shows each stage that run decides with the
    run's outcome and run key. A run that fails a stage exits 1 with no error of its own, which
    a prediction shows as that stage's outcome."""
    refusal = _error(ran)
    assert (predicted.returncode, _error(predicted)) == (int(refusal is not None), refusal), (
        surface,
        predicted.stdout + predicted.stderr,
        ran.stderr,
    )
    if refusal is not None:
        assert ran.returncode == 1, ran.stdout + ran.stderr
        return
    decided = agreement._Ran(ran)
    shown = _decisions(surface, predicted)
    assert {name: shown.get(name) for name in decided} == {
        name: _shown(surface, seen) for name, seen in decided.items()
    }, (surface, predicted.stdout + predicted.stderr, ran.stdout)


@pytest.mark.parametrize("name", list(_CASES))
def test_each_prediction_refuses_where_its_run_refuses(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """Each prediction the case reads, made before any run, ends as the run it predicts, each run
    on a copy of its own: refused in that run's words where its pool refuses to start, else with
    that run's outcome and run key for each stage. The `pivot repro` run refuses exactly the
    case's entries, and runs where it names none."""
    case = _CASES[name]
    surfaces = _surfaces(request)
    roots = {
        run: _copy(projects, case, tmp_path / run)
        for run in sorted({"repro", *(_PREDICTS[surface] for surface in surfaces)})
    }
    predicted = {
        surface: _pivot(roots["repro"], case, *_command(case, surface)) for surface in surfaces
    }
    assert [os.path.lexists(roots["repro"] / path) for path in case.gone] == [False] * len(
        case.gone
    ), "a prediction wrote in the project"

    ran = {run: _pivot(root, case, *_run_command(case, run)) for run, root in roots.items()}

    assert (ran["repro"].returncode, _refused(ran["repro"])) == (
        int(bool(case.refused)),
        list(case.refused),
    ), ran["repro"].stdout + ran["repro"].stderr
    for surface, proc in predicted.items():
        _assert_predicts(surface, proc, ran[_PREDICTS[surface]])


def test_hidden_dependency_prediction_parts_cover_every_surface() -> None:
    """Each part (``_PARTS``) names a case of the test and is a part of the predictions, and
    between them the parts hold each prediction. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases
    of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    held = set[str]()

    for part in _PARTS.values():
        assert part and set(part) <= set(_SURFACES), part
        held |= set(part)

    assert set(_PARTS) == {
        f"{test_each_prediction_refuses_where_its_run_refuses.__name__}[{name}]" for name in _CASES
    }
    assert held == set(_SURFACES)
    assert outside is None, outside
