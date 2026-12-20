"""Each prediction reads the workspace through the removals the run's start or an expansion
makes, as the run reads it after them.

The normal test job runs each test on a part of the surfaces of ``agreement._prediction``
(``_PARTS``): between them the parts hold every surface, and each part the surfaces its test's
own assertions read. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1 of the full grid
(``_FULL``, each case on every surface), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1; a
range that is empty or reaches past the grid fails
``test_removal_read_view_parts_cover_every_surface``.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import stat
import sys
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from pivot import stage_code
from pivot.storage import cache, listing, removal, workspace
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Collection

# A stage that fails leaves the others to be decided: under fail-fast the run may stop before it
# reaches them, while every prediction decides them
_KEEP_GOING = ("--keep-going",)

_HEADER = """\
import pathlib
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


"""

_TREE = "Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]"
_PLOT = "Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]"
_TEXT_TREE = "Annotated[dict[str, str], directory]"

# demo/p/cut mapped over plan's files: demo/p/cut@x writes data/demo/p/cut@x.yaml
_CUT_MAPPED = (
    _HEADER
    + "@stage\n"
    + "def cut(entry: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"cut": entry["value"] * 2}\n\n\n'
    + 'with Pipeline("demo/p") as pipeline:\n'
    + '    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)

# demo/p/cut registered again under the same name with no ``pipeline.map``, writing a plot
_CUT_PLAIN = (
    "@stage\n"
    + f"def cut(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"cut": len(entries)}\n\n\n'
)

# demo/p writes the directory data/demo/p, holding f.csv; demo/d reads it
_CUT_P_D = (
    _HEADER
    + _CUT_PLAIN
    + "@stage\n"
    + f"def p(entries: dict[str, int]) -> {_TREE}:\n"
    + '    return {"f.csv": {"value": entries["x"]}}\n\n\n'
    + "@stage\n"
    + "def d(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
    + '    return {"files": len(files)}\n\n\n'
    + 'with Pipeline("demo/p") as inner:\n'
    + '    cut(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    d(p(pipeline.input("plan.yaml", t=dict[str, int])))\n\n'
    + "pipeline.include(inner)\n"
)

# demo/d reads the directory data/demo/p by path, which no stage writes
_CUT_READ = (
    _HEADER
    + _CUT_PLAIN
    + "@stage\n"
    + "def d(seen: pathlib.Path) -> dict[str, int]:\n"
    + '    return {"seen": int(seen.exists())}\n\n\n'
    + 'with Pipeline("demo/p") as inner:\n'
    + '    cut(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    d(pipeline.input("p", path="data/demo/p", t=pathlib.Path))\n\n'
    + "pipeline.include(inner)\n"
)

# demo/m writes the metric metrics/demo/m.<ext>
_CUT_METRIC = (
    _HEADER
    + "from pivot import metric\n\n\n"
    + _CUT_PLAIN
    + "@stage\n"
    + "def m(entries: dict[str, int]) -> Annotated[dict[str, int], metric]:\n"
    + '    return {"m": len(entries)}\n\n\n'
    + 'with Pipeline("demo/p") as inner:\n'
    + '    cut(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    m(pipeline.input("plan.yaml", t=dict[str, int]))\n\n'
    + "pipeline.include(inner)\n"
)

# demo/s writes data/demo/s.yaml, which demo/u reads
_S = (
    "@stage\n"
    + "def s(entries: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"s": len(entries)}\n\n\n'
    + "@stage\n"
    + "def u(counted: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"u": counted["s"]}\n\n\n'
)
_S_PIPELINE = (
    'with Pipeline("demo") as pipeline:\n'
    + '    u(s(pipeline.input("plan.yaml", t=dict[str, int])))\n\n'
    + "pipeline.include(inner)\n"
)

# A valid ``.pvt`` naming meta.txt, beside it
_META_PVT = "path: meta.txt\nhash: 0123456789abcdef\nsize: 2\n"

# demo/n/sub mapped over plan's files: demo/n/sub@x writes the directory data/demo/n/sub@x,
# holding meta.txt and its own member meta.txt.pvt; demo/s writes data/demo/s.yaml, which demo/u
# reads
_SUB_PVT_MAPPED = (
    _HEADER
    + "@stage\n"
    + f"def sub(entry: dict[str, int]) -> {_TEXT_TREE}:\n"
    + '    return {"meta.txt": "m\\n", "meta.txt.pvt": '
    + json.dumps(_META_PVT)
    + "}\n\n\n"
    + _S
    + 'with Pipeline("demo/n") as inner:\n'
    + '    sub(inner.map(plan(inner.input("plan.yaml", t=dict[str, int]))))\n\n'
    + _S_PIPELINE
)

# demo/n/sub registered again under the same name with no ``pipeline.map``, writing a plot
_SUB_PVT_PLAIN = (
    _HEADER
    + "@stage\n"
    + f"def sub(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"sub": len(entries)}\n\n\n'
    + _S
    + 'with Pipeline("demo/n") as inner:\n'
    + '    sub(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + _S_PIPELINE
)

# p/t mapped over p/plan, writing a directory holding own.yaml
_T = (
    "@stage\n"
    + f"def t(entry: dict[str, int]) -> {_TREE}:\n"
    + '    return {"own.yaml": entry}\n\n\n'
)
_T_OUTER = (
    'with Pipeline("p") as pipeline:\n'
    + '    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + "    t(pipeline.map(planned))\n"
)
_T_ALONE = _HEADER + _T + _T_OUTER
# A pipeline named p/t@k maps u over its own plan, so the instance of each key writes
# data/p/t@k/u@<key>, inside the output of p/t@k, holding meta.pvt
_T_NESTED = (
    _HEADER
    + _T
    + "@stage\n"
    + f"def u(entry: dict[str, int]) -> {_TREE}:\n"
    + '    return {"meta.pvt": entry}\n\n\n'
    + 'with Pipeline("p/t@k") as inner:\n'
    + '    u(inner.map(plan(inner.input("inner.yaml", t=dict[str, int]))))\n\n'
    + _T_OUTER
    + "\npipeline.include(inner)\n"
)
# p/t@k/u no longer mapped (a plot), and p/look, mapped over p/plan, reads p/t@k's own.yaml
_T_LOOKS = (
    _HEADER
    + _T
    + "@stage\n"
    + f"def u(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"u": len(entries)}\n\n\n'
    + "@stage\n"
    + "def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:\n"
    + '    return {"value": entry["value"], "seen": int(seen.exists())}\n\n\n'
    + 'with Pipeline("p/t@k") as inner:\n'
    + '    u(inner.input("inner.yaml", t=dict[str, int]))\n\n'
    + _T_OUTER
    + "    look(\n"
    + "        pipeline.map(planned),\n"
    + '        pipeline.input("gone", path="data/p/t@k/own.yaml", t=pathlib.Path),\n'
    + "    )\n"
    + "\npipeline.include(inner)\n"
)

# q/T mapped over plan's files: q/T@x writes the directory data/q/T@x, holding own.txt
_Q_MAPPED = (
    _HEADER
    + "@stage\n"
    + f"def T(entry: dict[str, int]) -> {_TEXT_TREE}:\n"
    + '    return {"own.txt": "own\\n"}\n\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)
# q/T no longer mapped (a plot); stage f of a pipeline named q/T@x writes data/q/T@x/f/a.txt
# and b.txt, inside the output of q/T@x, and stage g of that pipeline reads a.txt
_Q_NESTED = (
    _HEADER
    + "class Pair(TypedDict):\n"
    + "    a: str\n"
    + "    b: str\n\n\n"
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def f(entries: dict[str, int]) -> Pair:\n"
    + '    return {"a": "a\\n", "b": "b\\n"}\n\n\n'
    + "@stage\n"
    + "def g(a: str) -> str:\n"
    + "    return a.upper()\n\n\n"
    + 'with Pipeline("q/T@x") as inner:\n'
    + '    g(f(inner.input("plan.yaml", t=dict[str, int])).a)\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n\n'
    + "pipeline.include(inner)\n"
)
# q/T registered again under the same name with no ``pipeline.map``, writing a plot
_Q_PLAIN = (
    _HEADER
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
)
# q/T registered again with no ``pipeline.map``, writing a plot, and q/M mapped over plan's files
_Q_PLAIN_MAPS_M = (
    _HEADER
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def M(entry: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"m": entry["value"]}\n\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    raw = pipeline.input("plan.yaml", t=dict[str, int])\n'
    + "    T(raw)\n"
    + "    M(pipeline.map(plan(raw)))\n"
)

# The warning of a run, and of each prediction, that keeps q/T@x: its output data/q/T@x is on the
# way to the state directory .pivot
_KEPT_ON_THE_WAY = [
    "Cannot remove 'q/T@x', an instance of 'q/T', which is no longer mapped: Refusing to "
    + "restore Git or Pivot control paths, even with --force:",
    "  - 'data/q/T@x' overlaps the way to control path '.pivot'",
    "Choose a data path outside metadata; correct its .pvt sidecar or stage output declaration.",
]

# The surfaces of ``agreement._prediction`` that give each stage the words of its decision
_WORDED = {"api", "status", "status_explain", "rpc", "dry_run", "leave_out"}

# The surfaces of ``agreement._prediction`` each test reads in the normal test job, by the test's
# node name
_PARTS: dict[str, tuple[str, ...]] = {
    "test_a_directory_output_holding_an_unreadable_file_the_start_removes_is_skip": (
        "explain_text",
    ),
    "test_a_directory_dependency_holding_an_unreadable_file_the_start_removes_is_skip": (
        "status_explain",
    ),
    "test_a_metric_output_linked_into_an_instance_the_start_removes_is_missing": (
        "api",
        "leave_out",
    ),
    "test_a_committed_listing_linked_into_an_instance_the_start_removes_is_missing": (
        "rpc",
        "dry_run",
    ),
    "test_a_sidecar_linked_through_an_instance_the_start_removes_refuses_the_restore"
    + "[into-the-instance]": ("status",),
    "test_a_sidecar_linked_through_an_instance_the_start_removes_refuses_the_restore"
    + "[through-a-link-in-it]": ("status_explain",),
    "test_an_orphan_holding_an_orphan_the_start_removes_goes_at_its_expansion": (
        "status",
        "dry_run",
    ),
    "test_an_output_inside_an_orphan_the_start_removes_restores_past_what_the_orphan_held"
    + "[a-file-there]": ("explain_text",),
    "test_an_output_inside_an_orphan_the_start_removes_restores_past_what_the_orphan_held"
    + "[its-directory-unwritable]": ("status",),
    "test_an_instance_on_the_way_to_the_state_directory_is_kept_with_the_refusal": (
        "status",
        "dry_run",
        "dry_run_text",
    ),
}

# The full grid: each test that predicts, on every surface
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The surfaces the test of ``request`` reads: every one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return agreement._SURFACES if case in _SEEDED else _PARTS[case]


def _plan(root: pathlib.Path, entries: dict[str, int], name: str = "plan.yaml") -> None:
    raw = root / "data" / "raw" / name
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(yaml.safe_dump(entries))


# The directory of the projects ``_project`` builds, which every module that starts from them
# shares, so each is built once a session
_PROJECTS = "removal-read-view-projects"


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, _PROJECTS)


def _seeded(first: str, entries: dict[str, int], directory: pathlib.Path) -> None:
    """A project in ``directory``, laid out as ``helpers.git_project`` lays it out, whose plan
    holds ``entries``, ``first`` run whole."""
    root, _ = helpers.git_project(directory)
    _plan(root, entries)
    (root / "pipeline.py").write_text(first)
    agreement._seed(root)


def _project(
    projects: helpers.SharedProjects, tmp_path: pathlib.Path, first: str, entries: dict[str, int]
) -> pathlib.Path:
    """A copy in ``tmp_path`` of the project ``_seeded`` makes of ``first`` and ``entries``,
    built once a session."""
    key = hashlib.sha256(json.dumps([first, entries], sort_keys=True).encode()).hexdigest()[:16]
    build = functools.partial(_seeded, first, entries)
    root, _ = projects.git_project(f"seeded-{key}", build, tmp_path)
    return root


def _placed(directory: pathlib.Path, make: Callable[[], object]) -> None:
    """Run ``make``, which adds an entry in ``directory``, with the owner write bit of
    ``directory`` set for it; then give ``directory`` its mode back."""
    mode = stat.S_IMODE(os.stat(directory).st_mode)
    directory.chmod(mode | stat.S_IWUSR)
    try:
        make()
    finally:
        directory.chmod(mode)


def _predicted_and_ran(
    root: pathlib.Path,
    refused: Collection[str] = (),
    surfaces: Collection[str] = agreement._SURFACES,
) -> tuple[agreement._Predicted, agreement._Ran]:
    """The prediction of `pivot repro --keep-going` on each surface of ``surfaces``, then that
    run, which refuses the expansion of each mapped stage of ``refused``."""
    predicted = agreement._prediction(
        root, extra=_KEEP_GOING, refused_expansions=refused, surfaces=surfaces
    )
    ran = agreement._run(root, extra=_KEEP_GOING, refused_expansions=refused)
    assert isinstance(predicted, agreement._Predicted)
    assert isinstance(ran, agreement._Ran)
    return predicted, ran


def _agreed(
    root: pathlib.Path,
    refused: Collection[str] = (),
    surfaces: Collection[str] = agreement._SURFACES,
) -> tuple[agreement._Predicted, agreement._Ran]:
    """The prediction of `pivot repro --keep-going` on each surface of ``surfaces``, then that
    run, which refuses the expansion of each mapped stage of ``refused``: each surface names each
    stage's outcome, run key and stages waited on as the run does."""
    predicted, ran = _predicted_and_ran(root, refused, surfaces)
    agreement.assert_agree(predicted, ran)
    return predicted, ran


def _completed(ran: agreement._Ran, stage: str) -> dict[str, Any]:
    (event,) = [
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == stage
    ]
    return event


def _blocked(ran: agreement._Ran) -> list[str]:
    """Each stage the run blocks behind a stage it fails, which it never decides."""
    return sorted(
        event["stage"]
        for event in ran.events
        if event["type"] == "stage_complete" and event["status"] == "blocked"
    )


def _assert_worded_as_the_run(
    predicted: agreement._Predicted, ran: agreement._Ran, stage: str
) -> dict[str, Any]:
    """Each surface of ``predicted`` that words its decisions (``_WORDED``) gives ``stage`` the
    reason the run's `stage_complete` event gives it: the error its restore meets, or the restore
    that passes. The run's event."""
    event = _completed(ran, stage)
    words = {surface: rows[stage]["reason"] for surface, rows in predicted.rows.items()}
    if "api" in predicted:
        (decided,) = [row for row in predicted.api_rows if row["stage"] == stage]
        words["api"] = decided["reason"]
    worded = _WORDED & {*predicted, *predicted.commands}
    assert set(words) == worded, sorted(words)
    assert words == dict.fromkeys(worded, event["reason"]), (words, event)
    return event


def _removed(ran: agreement._Ran) -> list[str]:
    """Each instance the run removed: at its start, and at an expansion."""
    return sorted(
        name
        for event in ran.events
        if event["type"] in ("instances_removed", "stages_expanded")
        for name in (event["removed"] if "removed" in event else list[str]())
    )


def _foreseen_removals(predicted: agreement._Predicted) -> dict[str, list[str]]:
    """The instances the dry run says the run removes (`would_remove`), and those `pivot
    status` reports orphaned."""
    document = json.loads(predicted.commands["dry_run"].stdout)
    status = json.loads(predicted.commands["status"].stdout)
    return {
        "dry_run": sorted(document["would_remove"] if "would_remove" in document else {}),
        "status": sorted(row["name"] for row in status["stages"] if row["status"] == "orphaned"),
    }


def _removal_refusals(stderr: str) -> list[list[str]]:
    """Each warning in ``stderr`` that keeps an instance from its removal, by its first line and
    the two after it, which a control-path refusal fills."""
    lines = stderr.splitlines()
    return [
        lines[index : index + 3]
        for index, line in enumerate(lines)
        if line.startswith("Cannot remove '")
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_directory_output_holding_an_unreadable_file_the_start_removes_is_skip(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """demo/p/cut was mapped over key x, so demo/p/cut@x's lock records data/demo/p/cut@x.yaml;
    demo/p/cut is now plain. Stage demo/p writes the directory data/demo/p, which its lock
    records holding f.csv alone, and stage demo/d reads it. data/demo/p holds f.csv and
    cut@x.yaml again, at mode 0000. The run's start removes demo/p/cut@x, so demo/p and demo/d
    skip: each prediction it reads hashes data/demo/p leaving cut@x.yaml out unread, with the
    run's outcome, run key and stages waited on."""
    root = _project(projects, tmp_path, _CUT_MAPPED, {"x": 1})
    out = root / "data" / "demo" / "p"
    held = out / "cut@x.yaml"
    body = held.read_bytes()
    (root / "pipeline.py").write_text(_CUT_P_D)
    agreement._seed(root, "demo/d")
    _placed(out, lambda: held.write_bytes(body))
    held.chmod(0)

    _, ran = _agreed(root, surfaces=_surfaces(request))

    assert (ran["demo/p"].outcome, ran["demo/d"].outcome) == ("skip", "skip")
    assert "demo/p/cut@x" in _removed(ran)
    assert sorted(os.listdir(out)) == ["f.csv"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file")
def test_a_directory_dependency_holding_an_unreadable_file_the_start_removes_is_skip(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """demo/d reads data/demo/p by path, no stage's output, and its lock records it holding
    f.csv alone. data/demo/p holds f.csv and, at mode 0000, cut@x.yaml, which the lock of
    demo/p/cut@x, an instance of demo/p/cut from when it was mapped, records. The run's start
    removes demo/p/cut@x, so demo/d skips: each prediction it reads hashes the dependency leaving
    cut@x.yaml out unread, with the run's outcome, run key and stages waited on."""
    root = _project(projects, tmp_path, _CUT_MAPPED, {"x": 1})
    out = root / "data" / "demo" / "p"
    held = out / "cut@x.yaml"
    body = held.read_bytes()
    held.unlink()
    removal.clear_path(out / "plan")
    (out / "f.csv").write_text("a,b\n1,2\n")
    (root / "pipeline.py").write_text(_CUT_READ)
    agreement._seed(root, "demo/d")
    _placed(out, lambda: held.write_bytes(body))
    held.chmod(0)

    _, ran = _agreed(root, surfaces=_surfaces(request))

    assert ran["demo/d"].outcome == "skip"
    assert "demo/p/cut@x" in _removed(ran)
    assert sorted(os.listdir(out)) == ["f.csv"]


def test_a_metric_output_linked_into_an_instance_the_start_removes_is_missing(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """demo/p/cut was mapped over key x, so demo/p/cut@x wrote data/demo/p/cut@x.yaml; demo/p/cut
    is now plain. demo/m's metric output, under its matching lock, is a symlink to that file. The
    run's start removes demo/p/cut@x, so the link dangles and the run reruns demo/m because its
    metric output is missing: each prediction the test reads sees the link as that removal
    leaves it, and gives demo/m that reason, with the run's outcome and run key."""
    root = _project(projects, tmp_path, _CUT_MAPPED, {"x": 1})
    (root / "pipeline.py").write_text(_CUT_METRIC)
    agreement._seed(root, "demo/m")
    (output,) = (root / "metrics" / "demo").glob("m.*")
    held = root / "data" / "demo" / "p" / "cut@x.yaml"
    output.unlink()
    output.symlink_to(os.path.relpath(held, output.parent))
    assert output.read_bytes() == held.read_bytes()

    predicted, ran = _agreed(root, surfaces=_surfaces(request))

    event = _assert_worded_as_the_run(predicted, ran, "demo/m")
    assert (event["outcome"], event["reason"]) == ("run", "Metric output missing: demo/m"), event
    assert "demo/p/cut@x" in _removed(ran)
    assert not os.path.lexists(held)


def test_a_committed_listing_linked_into_an_instance_the_start_removes_is_missing(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """q/T was mapped over q/plan's files, so q/T@x wrote data/q/T@x; q/T is now plain, and q/M
    is mapped over q/plan's files. The listing committed beside q/plan's lock is a symlink to a
    copy of it inside data/q/T@x, and the cache lacks its object. The run's start removes q/T@x,
    so the link dangles, no place gives the listing, and the run refuses q/M's expansion: each
    prediction the test reads sees the link as that removal leaves it and names q/M `cannot_run`
    in the run's words, not the instance q/M@x that the link's bytes plan before the removal."""
    root = _project(projects, tmp_path, _Q_MAPPED, {"x": 1})
    (committed,) = (root / ".pivot" / "stages" / "q").glob("plan=*.listing")
    data = committed.read_bytes()
    copy = root / "data" / "q" / "T@x" / "plan.listing"
    _placed(copy.parent, lambda: copy.write_bytes(data))
    target = os.path.relpath(copy, committed.parent)
    committed.unlink()
    committed.symlink_to(target)
    directory_hash = listing.digest(data)
    cached = cache.get_cache_path(root / ".pivot" / "cache" / "files", directory_hash)
    _placed(cached.parent, cached.unlink)
    (root / "pipeline.py").write_text(_Q_PLAIN_MAPS_M)

    predicted, ran = _agreed(root, refused=("q/M",), surfaces=_surfaces(request))

    assert ran == {
        "q/plan": agreement.Seen("skip", ran["q/plan"].run_key, []),
        "q/T": agreement.Seen("run", ran["q/T"].run_key, []),
        "q/M": agreement.Seen("cannot_run", None, []),
    }
    event = _assert_worded_as_the_run(predicted, ran, "q/M")
    assert event["reason"] == (
        f"the listing of 'q/plan' is missing (No listing for directory {directory_hash}: "
        + f"{committed} is a symlink whose target {target} does not exist, and the cache object "
        + f"{directory_hash} does not exist): `pivot pull` fetches it from a remote that holds "
        + "it, and `pivot repro --force q/plan` writes it again"
    ), event
    assert _removed(ran) == ["q/T@x"]
    assert committed.is_symlink() and not committed.exists()


def test_a_stage_module_linked_through_an_instance_the_start_removes_is_the_projects(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stage's module lies under a/, a symlink to data/T@x, an old instance's output that is a
    symlink to a directory outside the project. Its file resolves there, so the source check
    takes the module for none of the project's (``stage_code.used_modules``). Once the
    run's start removes data/T@x, the file resolves inside the project, and the check takes the
    module for the project's: a prediction reads that through the view that records the removal
    (``View.resolve``), as the run reads it on the disk after it."""
    root = tmp_path.resolve() / "project"
    outside = tmp_path.resolve() / "outside"
    outside.mkdir()
    (outside / "linked_stage_module.py").write_text("def work() -> int:\n    return 1\n")
    instance = root / "data" / "T@x"
    instance.parent.mkdir(parents=True)
    instance.symlink_to(outside)
    (root / "a").symlink_to(os.path.join("data", "T@x"))
    spec = importlib.util.spec_from_file_location(
        "linked_stage_module", root / "a" / "linked_stage_module.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "linked_stage_module", module)
    foreseen = workspace.Foreseen.empty()
    foreseen.remove([instance])

    on_disk = stage_code.used_modules(module.work, False, (), {}, root, workspace.DISK)
    predicted = stage_code.used_modules(module.work, False, (), {}, root, foreseen)
    instance.unlink()
    ran = stage_code.used_modules(module.work, False, (), {}, root, workspace.DISK)

    assert (on_disk[1], predicted[1], ran[1]) == (
        set(),
        {"linked_stage_module"},
        {"linked_stage_module"},
    )


def _helper_into_the_instance(demo: pathlib.Path) -> str:
    """The sidecar's link names demo/n/sub@x's own meta.txt.pvt."""
    del demo
    return "n/sub@x/meta.txt.pvt"


def _helper_through_a_link_in_the_instance(demo: pathlib.Path) -> str:
    """The sidecar's link names the link hop in demo/n/sub@x, which names data/demo/n/meta-record
    outside the instance: what the whole resolution reaches stays, but a link on the way goes
    with the instance."""
    (demo / "n" / "meta-record").write_text(_META_PVT)
    instance = demo / "n" / "sub@x"
    _placed(instance, lambda: (instance / "hop").symlink_to("../meta-record"))
    return "n/sub@x/hop"


@pytest.mark.parametrize(
    "link",
    [
        pytest.param(_helper_into_the_instance, id="into-the-instance"),
        pytest.param(_helper_through_a_link_in_the_instance, id="through-a-link-in-it"),
    ],
)
def test_a_sidecar_linked_through_an_instance_the_start_removes_refuses_the_restore(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    link: Callable[[pathlib.Path], str],
) -> None:
    """demo/n/sub was mapped over key x, and demo/n/sub@x wrote data/demo/n/sub@x holding
    meta.txt and its member meta.txt.pvt; demo/n/sub is now plain. demo/s's output
    data/demo/s.yaml is missing under its matching lock, and the user's data/demo/s.yaml.pvt is
    a symlink whose resolution goes through demo/n/sub@x (``link``), to a ``.pvt`` naming
    meta.txt. The run's start removes demo/n/sub@x, so the sidecar dangles, may track demo/s's
    output, and the restore refuses (``OutputOwnershipError``): each prediction the test reads
    sees the sidecar as that removal leaves it and foresees the refusal in the run's words. The
    run then blocks demo/u, which reads that output, so each surface gives demo/u `waits` on
    demo/s, and each other stage the run's outcome, run key and stages waited on."""
    root = _project(projects, tmp_path, _SUB_PVT_MAPPED, {"x": 1})
    demo = root / "data" / "demo"
    (output,) = [path for path in demo.glob("s.*") if path.suffix != ".pvt"]
    output.unlink()
    (demo / "meta.txt").write_text("m\n")
    sidecar = output.with_name(output.name + ".pvt")
    sidecar.symlink_to(link(demo))
    assert sidecar.read_text() == _META_PVT
    (root / "pipeline.py").write_text(_SUB_PVT_PLAIN)

    predicted, ran = _predicted_and_ran(root, surfaces=_surfaces(request))

    assert _blocked(ran) == ["demo/u"]
    waiting = agreement.Seen("waits", None, ["demo/s"])
    for surface, rows in predicted.items():
        assert rows == {**ran, "demo/u": waiting}, surface
    event = _assert_worded_as_the_run(predicted, ran, "demo/s")
    assert (event["outcome"], event["status"]) == ("restore", "failed"), event
    assert "demo/n/sub@x" in _removed(ran)
    assert not os.path.lexists(output)
    assert sidecar.is_symlink() and not sidecar.exists()


def test_an_orphan_holding_an_orphan_the_start_removes_goes_at_its_expansion(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """p/t is mapped over p/plan, whose plan held key k and now holds m: p/t@k is left, its
    output data/p/t@k holding own.yaml. u, mapped in a pipeline named p/t@k over key j.pvt,
    wrote the directory data/p/t@k/u@j.pvt, inside it, holding u@j.pvt's member meta.pvt; u is
    now plain. p/look, mapped over p/plan, reads data/p/t@k/own.yaml. The run's start removes
    p/t@k/u@j.pvt, so the removal of p/t@k at p/t's expansion finds no ``.pvt`` that is not its
    own, removes it, and p/look@m cannot run. Each prediction the test reads checks that removal
    on the workspace the first one leaves, so it decides p/look@m as the run does, and the dry
    run and status name both removals. The key ends in ``.pvt`` so that the check of p/t@k must
    leave the removed directory out of its walk unread, not take its name for a sidecar the
    removal left dangling."""
    root = _project(projects, tmp_path, _T_ALONE, {"k": 1})
    _plan(root, {"m": 1})
    agreement._seed(root, "p/plan")
    _plan(root, {"j.pvt": 1}, "inner.yaml")
    (root / "pipeline.py").write_text(_T_NESTED)
    agreement._seed(root, "p/t@k/u")
    outer = root / "data" / "p" / "t@k"
    assert (outer / "own.yaml").is_file()
    assert (outer / "u@j.pvt" / "meta.pvt").is_file()
    (root / "pipeline.py").write_text(_T_LOOKS)

    predicted, ran = _agreed(root, surfaces=_surfaces(request))

    assert ran["p/look@m"].outcome == "cannot_run"
    assert _removed(ran) == ["p/t@k", "p/t@k/u@j.pvt"]
    assert _foreseen_removals(predicted) == dict.fromkeys(("dry_run", "status"), _removed(ran))
    assert not os.path.lexists(outer)


def _helper_a_file_where_its_directory_goes(directory: pathlib.Path) -> None:
    """The user's file stands where f's output directory goes."""
    directory.rmdir()
    directory.write_text("the user's file\n")


def _helper_its_directory_unwritable(directory: pathlib.Path) -> None:
    """f's output directory stands, empty, at mode 0555."""
    directory.chmod(0o555)


def _nested_seeded(projects: helpers.SharedProjects, directory: pathlib.Path) -> None:
    """``_project``'s copy of q/T mapped over key x in ``directory``, then ``_Q_NESTED`` run
    through q/T@x/g, which writes data/q/T@x/f/a.txt and b.txt."""
    root = _project(projects, directory, _Q_MAPPED, {"x": 1})
    (root / "pipeline.py").write_text(_Q_NESTED)
    agreement._seed(root, "q/T@x/g")


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(_helper_a_file_where_its_directory_goes, id="a-file-there"),
        pytest.param(
            _helper_its_directory_unwritable,
            id="its-directory-unwritable",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root writes in a directory whatever its mode"
            ),
        ),
    ],
)
def test_an_output_inside_an_orphan_the_start_removes_restores_past_what_the_orphan_held(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    block: Callable[[pathlib.Path], None],
) -> None:
    """q/T was mapped over key x, and q/T@x wrote data/q/T@x holding own.txt; q/T is now plain.
    Stage f of a pipeline named q/T@x writes data/q/T@x/f/a.txt and b.txt, which are missing
    under its matching lock, and what stands at data/q/T@x/f blocks their restore (``block``).
    The run's start removes data/q/T@x whole, that entry with it, so f's restore makes its
    directory again and passes: each prediction the test reads checks the restore on the
    workspace the removal leaves and foresees no failure, in the run's words. Stage g, which
    reads a.txt and whose output the removal takes too, is then restored, on each surface as in
    the run, never left waiting on f."""
    root, _ = projects.git_project(
        "nested-seeded", functools.partial(_nested_seeded, projects), tmp_path
    )
    directory = root / "data" / "q" / "T@x" / "f"
    for name in ("a.txt", "b.txt"):
        (directory / name).unlink()
    block(directory)

    predicted, ran = _predicted_and_ran(root, surfaces=_surfaces(request))

    assert ran["q/T@x/g"].outcome == "restore"
    decided = {surface: rows["q/T@x/g"] for surface, rows in predicted.items()}
    assert decided == dict.fromkeys(predicted, ran["q/T@x/g"]), decided
    agreement.assert_agree(predicted, ran)
    event = _assert_worded_as_the_run(predicted, ran, "q/T@x/f")
    assert (event["outcome"], event["status"] != "failed") == ("restore", True), event
    assert "q/T@x" in _removed(ran)
    assert [(directory / name).read_text() for name in ("a.txt", "b.txt")] == ["a\n", "b\n"]
    assert not (root / "data" / "q" / "T@x" / "own.txt").exists()


def test_an_instance_on_the_way_to_the_state_directory_is_kept_with_the_refusal(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, request: pytest.FixtureRequest
) -> None:
    """q/T was mapped over key x, and q/T@x wrote data/q/T@x; q/T is now plain. data/q/T@x is
    now a symlink to keep, which holds the state directory as keep/state, and .pivot is a symlink
    to data/q/T@x/state: every control path in .pivot resolves through q/T@x's output. The run's
    start refuses to remove that output, as it refuses to remove .pivot, and keeps q/T@x with
    the refusal's warning, so .pivot still resolves and q/T runs. Each prediction the test reads
    gives that warning in the run's words, removes nothing, and decides each stage as the run
    does."""
    root = _project(projects, tmp_path, _Q_MAPPED, {"x": 1})
    instance = root / "data" / "q" / "T@x"
    state = root / "keep" / "state"
    state.parent.mkdir()
    (root / ".pivot").rename(state)
    removal.clear_path(instance)
    instance.symlink_to("../../keep", target_is_directory=True)
    (root / ".pivot").symlink_to("data/q/T@x/state", target_is_directory=True)
    (root / "pipeline.py").write_text(_Q_PLAIN)

    surfaces = _surfaces(request)
    predicted, ran = _agreed(root, surfaces=surfaces)

    assert ran["q/T"].outcome == "run"
    assert _removed(ran) == []
    assert _foreseen_removals(predicted) == dict.fromkeys(("dry_run", "status"), list[str]())
    assert (predicted.leave_out_ran is not None) == ("leave_out" in surfaces)
    warned = {surface: proc.stderr for surface, proc in predicted.commands.items()}
    if predicted.leave_out_ran is not None:
        warned["leave_out_ran"] = predicted.leave_out_ran.stderr
    warned["ran"] = ran.stderr
    refusals = {surface: _removal_refusals(stderr) for surface, stderr in warned.items()}
    assert refusals == dict.fromkeys(warned, [_KEPT_ON_THE_WAY]), warned
    assert (instance.is_symlink(), (root / ".pivot").resolve()) == (True, state.resolve())
    assert (state / "stages" / "q" / "T@x.lock").is_file()


def test_removal_read_view_parts_cover_every_surface() -> None:
    """Each part (``_PARTS``) is a part of the surfaces of ``agreement._prediction`` and names a
    test of this module; between them the parts hold every surface; a part that holds the
    `--dry-run` text holds `status --json` and `--dry-run --json`, which it reads; the two tests
    that read the removals the dry run and status name (``_foreseen_removals``) read both. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    every = set(agreement._SURFACES)

    for case, part in _PARTS.items():
        assert part and set(part) <= every, case
        assert case.startswith("test_") and case.partition("[")[0] in globals(), case
        assert "dry_run_text" not in part or {"status", "dry_run"} <= set(part), case
    assert {surface for part in _PARTS.values() for surface in part} == every
    for test in (
        test_an_orphan_holding_an_orphan_the_start_removes_goes_at_its_expansion,
        test_an_instance_on_the_way_to_the_state_directory_is_kept_with_the_refusal,
    ):
        assert {"status", "dry_run"} <= set(_PARTS[test.__name__]), test.__name__
    assert outside is None, outside
