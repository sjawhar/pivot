from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

# A stage that fails leaves the others to be decided: under fail-fast the run may stop before it
# reaches them, while every prediction decides them
_KEEP_GOING = ("--keep-going",)

# p/cut and p/pack are mapped over p/plan's files: p/cut writes a plot, under plots/p, where no
# other stage writes, and p/pack a directory. p/look, mapped over the same files, is added to
# the pipeline once they ran (``_dropped``), reading a path beside its key's file, after them or
# before them: either way the run expands every mapped stage, its removal included, before any
# instance settles.
_MAPPED = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def cut(
    entry: dict[str, int],
) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"cut": entry["value"] * 2}


@stage
def pack(
    entry: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"entry.yaml": entry}


@stage
def look(entry: dict[str, int], seen: pathlib.Path) -> dict[str, int]:
    return {"value": entry["value"], "seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    cut(pipeline.map(planned))
    pack(pipeline.map(planned))
"""

_CUT = "    cut(pipeline.map(planned))\n"

_LOOKS = ("p/look@a", "p/look@b")


def _write_plan(root: pathlib.Path, entries: dict[str, int]) -> None:
    raw = root / "data" / "raw" / "plan.yaml"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(yaml.safe_dump(entries))


def _dropped(tmp_path: pathlib.Path, reader: str, *, first: bool = False) -> pathlib.Path:
    """``_MAPPED`` run over keys a, b and x, then key x dropped by a run of p/plan alone, which
    expands nothing, so p/cut@x and p/pack@x keep their outputs; then p/look added, reading
    ``reader`` beside its key's file, registered after p/cut and p/pack, or before them where
    ``first``. The next run expands p/cut and p/pack over a and b, removing p/cut@x and p/pack@x,
    and p/look, in their registered order, then settles their instances."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_MAPPED)
    _write_plan(root, {"a": 1, "b": 2, "x": 3})
    agreement._seed(root)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root, "p/plan")
    look = f"    look(pipeline.map(planned), {reader})\n"
    (root / "pipeline.py").write_text(
        _MAPPED.replace(_CUT, look + _CUT) if first else _MAPPED + look
    )
    return root


@pytest.mark.parametrize(
    ("reader", "first", "outcome"),
    [
        pytest.param(
            'pipeline.input("charts", path="plots/p", t=pathlib.Path)',
            False,
            "run",
            id="a-directory-holding-the-orphans-output",
        ),
        pytest.param(
            'pipeline.input("gone", path="plots/p/cut@x.yaml", t=pathlib.Path)',
            False,
            "cannot_run",
            id="the-orphans-output",
        ),
        pytest.param(
            'pipeline.input("gone", path="plots/p/cut@x.yaml", t=pathlib.Path)',
            True,
            "cannot_run",
            id="the-orphans-output-read-by-a-stage-the-run-expands-first",
        ),
    ],
)
def test_a_stage_after_an_expansion_reads_the_workspace_its_removal_left(
    tmp_path: pathlib.Path, reader: str, first: bool, outcome: str
) -> None:
    """The run removes p/cut@x's plot when it expands p/cut, before p/look's instances settle,
    also where p/look is registered first and expands first: each of them hashes plots/p
    without that file, or finds the file it reads missing. Every prediction decides them so,
    with the run's outcome, run key and stages waited on."""
    root = _dropped(tmp_path, reader, first=first)

    predicted = agreement._prediction(root, extra=_KEEP_GOING)
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert {name: ran[name].outcome for name in _LOOKS} == dict.fromkeys(_LOOKS, outcome)
    assert not (root / "plots" / "p" / "cut@x.yaml").exists()


def test_a_removal_the_ownership_check_refuses_leaves_every_file_for_the_stages_after_it(
    tmp_path: pathlib.Path,
) -> None:
    """A file tracked inside p/pack@x's output is the user's: the run keeps p/pack@x whole, and
    p/look's instances read its file. Every prediction decides them on that file, as the run
    does."""
    root = _dropped(
        tmp_path, 'pipeline.input("kept", path="data/p/pack@x/entry.yaml", t=pathlib.Path)'
    )
    notes = root / "data" / "p" / "pack@x" / "notes.txt"
    notes.write_text("mine\n")
    helpers.ok(agreement._cli(root, "track", "data/p/pack@x/notes.txt"))

    predicted = agreement._prediction(root, extra=_KEEP_GOING)
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert {name: ran[name].outcome for name in _LOOKS} == dict.fromkeys(_LOOKS, "run")
    assert (root / "data" / "p" / "pack@x" / "entry.yaml").is_file()
    assert notes.read_text() == "mine\n"


# p/count is mapped over p/plan's files; ``_UNMAPPED`` registers it again under the same name,
# reading the whole directory, with p/look reading what p/count@a wrote
_COUNTED = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


@stage
def count(entry: dict[str, int]) -> dict[str, int]:
    return {"count": 1}


@stage
def look(seen: pathlib.Path) -> dict[str, int]:
    return {"seen": int(seen.exists())}


with Pipeline("p") as pipeline:
    planned = plan(pipeline.input("plan.yaml", t=dict[str, int]))
    count(pipeline.map(planned))
"""

_UNMAPPED = _COUNTED.replace(
    'def count(entry: dict[str, int]) -> dict[str, int]:\n    return {"count": 1}',
    "def count(files: dict[str, dict[str, int]]) -> dict[str, int]:\n"
    + '    return {"count": len(files)}',
).replace(
    "    count(pipeline.map(planned))\n",
    "    count(planned)\n"
    + '    look(pipeline.input("gone", path="data/p/count@a.yaml", t=pathlib.Path))\n',
)


def test_a_stage_reads_the_workspace_the_removal_of_an_old_instance_left(
    tmp_path: pathlib.Path,
) -> None:
    """p/count is no longer mapped: the run removes the instances it keeps from when it was,
    before any stage, so p/look finds the file it reads missing. Every prediction decides p/look
    so, with the run's outcome, run key and stages waited on."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_COUNTED)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root)
    (root / "pipeline.py").write_text(_UNMAPPED)
    assert (root / "data" / "p" / "count@a.yaml").is_file()

    predicted = agreement._prediction(root, extra=_KEEP_GOING)
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert ran["p/look"].outcome == "cannot_run"
    assert not (root / "data" / "p" / "count@a.yaml").exists()


# ``_MAPPED`` with p/trace mapped over p/cut's instances, each reading its p/cut instance's plot
_TRACED = _MAPPED.replace(
    "\n\nwith Pipeline",
    '\n\n@stage\ndef trace(cut: dict[str, int]) -> dict[str, int]:\n    return {"traced": cut["cut"]}'
    + "\n\n\nwith Pipeline",
).replace("    cut(pipeline.map(planned))\n", "    trace(cut(pipeline.map(planned)))\n")


def test_a_write_bit_a_removal_sets_lets_a_later_restore_into_that_directory_through(
    tmp_path: pathlib.Path,
) -> None:
    """plots/p is this user's, with its owner write bit clear, and p/cut@a's plot is missing
    under its matching lock. The run's removal of p/cut@x's plot there first sets that bit, so
    p/cut@a's restore after it succeeds and p/trace@a, which reads it, settles. Every prediction
    foresees that bit, with the run's outcome, run key and stages waited on."""
    root, _ = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_TRACED)
    _write_plan(root, {"a": 1, "b": 2, "x": 3})
    agreement._seed(root)
    _write_plan(root, {"a": 1, "b": 2})
    agreement._seed(root, "p/plan")
    plots = root / "plots" / "p"
    (plots / "cut@a.yaml").unlink()
    plots.chmod(0o555)

    predicted = agreement._prediction(root, extra=_KEEP_GOING)
    ran = agreement._run(root, extra=_KEEP_GOING)

    agreement.assert_agree(predicted, ran)
    assert (ran["p/cut@a"].outcome, ran["p/trace@a"].outcome) == ("restore", "skip")
    assert (plots / "cut@a.yaml").is_file()
    assert not (plots / "cut@x.yaml").exists()
