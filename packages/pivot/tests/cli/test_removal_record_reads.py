from __future__ import annotations

from typing import TYPE_CHECKING

import yaml

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

    import pytest

# A stage that fails leaves the others to be decided: under fail-fast the run may stop before it
# reaches them, while every prediction decides them
_KEEP_GOING = ("--keep-going",)

# The surfaces of ``agreement._prediction`` each test reads in the normal test job, by its node
# name; between them the parts read each one, and a part that reads the `--dry-run` text reads
# `status --json` and `--dry-run --json` too, as that text needs them
_PARTS: dict[str, tuple[str, ...]] = {
    "test_an_output_holding_a_file_the_start_removes_is_restored": (
        "api",
        "status",
        "dry_run",
        "dry_run_text",
    ),
    "test_an_output_holding_a_pvt_the_start_removes_is_restored": (
        "rpc",
        "status_explain",
        "explain_text",
        "leave_out",
    ),
}

# The full grid: each of those tests, reading every surface
_FULL = list(_PARTS)

# The tests of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The surfaces the test of ``request`` reads: every one (``agreement._SURFACES``) where the
    range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return agreement._SURFACES if case in _SEEDED else _PARTS[case]


_HEADER = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


"""

_TREE = "Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]"
_PLOT = "Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]"

# demo/p/cut mapped over plan's files: demo/p/cut@x writes data/demo/p/cut@x.yaml
_CUT_MAPPED = (
    _HEADER
    + "@stage\n"
    + "def cut(entry: dict[str, int]) -> dict[str, int]:\n"
    + '    return {"cut": entry["value"] * 2}\n\n\n'
    + 'with Pipeline("demo/p") as pipeline:\n'
    + '    cut(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)

# demo/p writes the directory data/demo/p, holding cut@x.yaml; demo/p/cut is registered again
# under the same name with no ``pipeline.map``, writing a plot elsewhere
_CUT_ENCLOSED = (
    _HEADER
    + "@stage\n"
    + f"def cut(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"cut": len(entries)}\n\n\n'
    + "@stage\n"
    + f"def p(entries: dict[str, int]) -> {_TREE}:\n"
    + '    return {"cut@x.yaml": {"cut": entries["x"] * 2}}\n\n\n'
    + 'with Pipeline("demo/p") as inner:\n'
    + '    cut(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    p(pipeline.input("plan.yaml", t=dict[str, int]))\n\n'
    + "pipeline.include(inner)\n"
)

_N = (
    "@stage\n"
    + f"def n(entries: dict[str, int]) -> {_TREE}:\n"
    + '    return {"f.yaml": entries}\n\n\n'
)

# demo/n writes the directory data/demo/n, holding f.yaml
_N_ALONE = (
    _HEADER
    + _N
    + 'with Pipeline("demo") as pipeline:\n'
    + '    n(pipeline.input("plan.yaml", t=dict[str, int]))\n'
)

# demo/n/sub mapped over plan's files: demo/n/sub@x writes the directory data/demo/n/sub@x,
# holding its own member meta.pvt
_SUB_MAPPED = (
    _HEADER
    + "@stage\n"
    + f"def sub(entry: dict[str, int]) -> {_TREE}:\n"
    + '    return {"meta.pvt": entry}\n\n\n'
    + 'with Pipeline("demo/n") as pipeline:\n'
    + '    sub(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
)

# ``_N_ALONE`` with demo/n/sub registered again under the same name with no ``pipeline.map``,
# writing a plot elsewhere
_SUB_ENCLOSED = (
    _HEADER
    + "@stage\n"
    + f"def sub(entries: dict[str, int]) -> {_PLOT}:\n"
    + '    return {"sub": len(entries)}\n\n\n'
    + _N
    + 'with Pipeline("demo/n") as inner:\n'
    + '    sub(inner.input("plan.yaml", t=dict[str, int]))\n\n'
    + 'with Pipeline("demo") as pipeline:\n'
    + '    n(pipeline.input("plan.yaml", t=dict[str, int]))\n\n'
    + "pipeline.include(inner)\n"
)


def _project(tmp_path: pathlib.Path, first: str) -> pathlib.Path:
    """A project whose plan holds key x, ``first`` run whole."""
    root, _ = helpers.git_project(tmp_path)
    raw = root / "data" / "raw" / "plan.yaml"
    raw.parent.mkdir(parents=True)
    raw.write_text(yaml.safe_dump({"x": 1}))
    (root / "pipeline.py").write_text(first)
    agreement._seed(root)
    return root


def test_an_output_holding_a_file_the_start_removes_is_restored(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """demo/p/cut was mapped over key x, so demo/p/cut@x's lock records data/demo/p/cut@x.yaml;
    stage demo/p has since written that file into its directory output data/demo/p, and its lock
    matches. demo/p/cut is no longer mapped: the run's start removes demo/p/cut@x's file, so
    demo/p's output no longer matches and the run restores it. Each prediction the test reads
    (``_PARTS``) reads demo/p's output as that removal leaves it, with the run's outcome, run key
    and stages waited on."""
    root = _project(tmp_path, _CUT_MAPPED)
    (root / "pipeline.py").write_text(_CUT_ENCLOSED)
    agreement._seed(root, "demo/p")
    held = root / "data" / "demo" / "p" / "cut@x.yaml"
    assert held.is_file()

    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert ran["demo/p"].outcome == "restore"
    assert held.is_file()


def test_an_output_holding_a_pvt_the_start_removes_is_restored(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest
) -> None:
    """Stage demo/n wrote its directory output data/demo/n, which its lock records with f.yaml
    alone; then demo/n/sub, mapped over key x, wrote data/demo/n/sub@x holding its own member
    meta.pvt. demo/n/sub is no longer mapped: the run's start removes demo/n/sub@x's directory,
    so demo/n's restore finds no ``*.pvt`` that is not its own, and restores it. Each prediction
    the test reads (``_PARTS``) checks that restore on the workspace the removal leaves, with the
    run's outcome, run key and stages waited on."""
    root = _project(tmp_path, _N_ALONE)
    (root / "pipeline.py").write_text(_SUB_MAPPED)
    agreement._seed(root)
    member = root / "data" / "demo" / "n" / "sub@x" / "meta.pvt"
    assert member.is_file()
    (root / "pipeline.py").write_text(_SUB_ENCLOSED)

    predicted = agreement._prediction(root, extra=_KEEP_GOING, surfaces=_surfaces(request))
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert ran["demo/n"].outcome == "restore"
    assert not member.parent.exists()
    assert (root / "data" / "demo" / "n" / "f.yaml").is_file()


def test_removal_record_reads_parts_cover_every_surface() -> None:
    """Each test above has a part (``_PARTS``) of the surfaces, never empty, and no part names
    another test; a part that reads the `--dry-run` text reads `status --json` and `--dry-run
    --json`; between them the parts read each surface. A range ``PIVOT_DIFFERENTIAL_SEEDS`` names
    is one of the full grid (``_FULL``)."""
    tests = {
        test_an_output_holding_a_file_the_start_removes_is_restored.__name__,
        test_an_output_holding_a_pvt_the_start_removes_is_restored.__name__,
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_PARTS) == tests
    for case, part in _PARTS.items():
        assert part and set(part) <= set(agreement._SURFACES), case
        assert "dry_run_text" not in part or {"status", "dry_run"} <= set(part), case
    assert {surface for part in _PARTS.values() for surface in part} == set(agreement._SURFACES)
    assert outside is None, outside
