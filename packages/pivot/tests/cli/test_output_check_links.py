from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from pivot.storage import cache, removal
from tests import helpers
from tests.cli import test_removal_read_view as view_tests
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

# q/S writes the directory data/q/S, holding kept.txt and ref.txt; q/T, which ``_Q_MAPPED`` maps
# over plan's files, is plain, writing a plot
_S_AND_T_PLAIN = (
    view_tests._HEADER
    + "@stage\n"
    + f"def S(entries: dict[str, int]) -> {view_tests._TEXT_TREE}:\n"
    + '    return {"kept.txt": "kept\\n", "ref.txt": "ref\\n"}\n\n\n'
    + "@stage\n"
    + f"def T(entries: dict[str, int]) -> {view_tests._PLOT}:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + 'with Pipeline("q") as pipeline:\n'
    + '    raw = pipeline.input("plan.yaml", t=dict[str, int])\n'
    + "    S(raw)\n"
    + "    T(raw)\n"
)

# Each surface ``agreement._prediction`` gives for a run of every stage
_SURFACES = {"api", "rpc", "status", "status_explain", "explain_text", "dry_run", "leave_out"}


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, view_tests._PROJECTS)


def test_a_link_in_a_directory_output_through_an_instance_the_start_removes_is_restore(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """q/T was mapped over key x, and q/T@x wrote data/q/T@x; q/T is now plain. data/q/T@x is
    now a symlink to the directory elsewhere, whose ref.txt links to the cache object of q/S's
    ref.txt. data/q/S holds kept.txt and the user's link ref.txt to data/q/T@x/ref.txt: the
    output check counts that link as the object it reaches, so the output matches q/S's lock and
    q/S, decided alone, skips. The run's start removes q/T@x, so the link dangles, the check
    leaves it out of the directory's hash, and the run restores q/S. Every prediction hashes
    data/q/S through the view that records that removal (``stage_files.hash_output``), and gives
    q/S the run's outcome, run key and reason."""
    root = view_tests._project(projects, tmp_path, view_tests._Q_MAPPED, {"x": 1})
    (root / "pipeline.py").write_text(_S_AND_T_PLAIN)
    agreement._seed(root, "q/S")
    out = root / "data" / "q" / "S"
    ref = out / "ref.txt"
    key, _ = cache.hash_file(ref)
    elsewhere = root / "elsewhere"
    elsewhere.mkdir()
    held = cache.get_cache_path(root / ".pivot" / "cache" / "files", key)
    (elsewhere / "ref.txt").symlink_to(os.path.relpath(held, elsewhere))
    instance = root / "data" / "q" / "T@x"
    removal.clear_path(instance)
    instance.symlink_to(os.path.relpath(elsewhere, instance.parent), target_is_directory=True)
    view_tests._placed(out, ref.unlink)
    view_tests._placed(out, lambda: ref.symlink_to(os.path.join("..", "T@x", "ref.txt")))
    assert ref.read_text() == "ref\n"
    alone = agreement._api_rows(root, ["q/S"])
    assert [(row["stage"], row["outcome"], row["reason"]) for row in alone] == [
        ("q/S", "skip", "unchanged")
    ]

    predicted = agreement._prediction(root, extra=view_tests._KEEP_GOING)
    ran = agreement._run(root, extra=view_tests._KEEP_GOING)
    assert isinstance(predicted, agreement._Predicted)
    assert isinstance(ran, agreement._Ran)

    assert set(predicted) == _SURFACES, sorted(predicted)
    decided = {surface: rows["q/S"] for surface, rows in predicted.items()}
    assert decided == dict.fromkeys(_SURFACES, ran["q/S"]), decided
    agreement.assert_agree(predicted, ran)
    event = view_tests._assert_worded_as_the_run(predicted, ran, "q/S")
    assert (event["outcome"], event["reason"]) == ("restore", "restore outputs from cache"), event
    assert view_tests._removed(ran) == ["q/T@x"]
    assert not os.path.lexists(instance)
    assert sorted(os.listdir(out)) == ["kept.txt", "ref.txt"]
    assert ref.read_text() == "ref\n"
    assert (elsewhere / "ref.txt").read_text() == "ref\n"
