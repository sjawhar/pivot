"""A ``@no_fingerprint`` stage whose fingerprint fails on the disk before the run's start, so a
prediction takes the fingerprint computed through its view (``registry.fingerprint_through``),
with unsafe fingerprinting on: the stage's output loader reads a module list, a refusal unsafe
fingerprinting lets pass. The registry's entry, never fingerprinted, says nothing of it; the
run's settle fingerprints the stage after its start and refuses the run cache for an unsafe
fingerprint. Every prediction decides on the unsafe flag of the fingerprint it uses, and takes a
run-cache row only where the run does."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING

import pytest

from pivot import run_history, types
from pivot.storage import state
from tests import helpers
from tests.cli import test_forms_through_view as forms_view
from tests.cli import test_removal_read_view as removal_view
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

# Through the link data/q/T@x/lnk to other/sub, the user's helper.txt at the project root, which
# is missing; data/q/helper.txt once the run's start removes q/T@x, and the link with it
_CODE = "data/q/T@x/lnk/../../helper.txt"
# q/n's output loader reads _MARKS: a tuple is safe, a list a refusal unsafe fingerprinting lets pass
_SAFE = '("!",)'
_SAFE_OTHER = '("!", "?")'
_UNSAFE = '["!"]'


def _pipeline(marks: str) -> str:
    """q/T no longer mapped (a plot), and the ``@no_fingerprint`` stage q/n, which reads
    data/raw/seed.txt, declares ``_CODE`` and writes through Marked, whose save() reads
    ``_MARKS`` (``marks``)."""
    return (
        removal_view._HEADER
        + "import dataclasses\n\n"
        + "from pivot import no_fingerprint\n\n"
        + f"_MARKS = {marks}\n\n\n"
        + "@dataclasses.dataclass(frozen=True)\n"
        + "class Marked(loaders.Loader[str]):\n"
        + "    def load(self, path: pathlib.Path) -> str:\n"
        + "        return path.read_text()\n\n"
        + "    def save(self, data: str, path: pathlib.Path) -> None:\n"
        + "        path.write_text(data + _MARKS[0])\n\n\n"
        + "@stage\n"
        + f"def T(entries: dict[str, int]) -> {removal_view._PLOT}:\n"
        + '    return {"t": len(entries)}\n\n\n'
        + "@stage\n"
        + f"@no_fingerprint(code_deps=[{_CODE!r}])\n"
        + "def n(raw: str) -> Annotated[str, Marked()]:\n"
        + "    return raw.upper()\n\n\n"
        + 'with Pipeline("q") as pipeline:\n'
        + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
        + '    n(pipeline.input("seed.txt"))\n'
    )


def _rows(root: pathlib.Path) -> dict[str, bytes]:
    """q/n's run-cache rows in the project at ``root``, by name."""
    with state.StateDB(root / ".pivot", readonly=True) as db:
        return {name: body for name, body in db.list_run_cache_rows() if name.startswith("q/n:")}


def _copy_row(root: pathlib.Path, body: bytes, run_key: str) -> None:
    """File the run-cache row ``body`` of q/n again at the local key of ``run_key``."""
    entry = run_history.deserialize_run_cache_entry(body)
    with state.StateDB(root / ".pivot") as db:
        db.apply_deferred_writes(
            "q/n",
            types.DeferredWrites(
                run_cache_input_hash=run_history.local_run_cache_key(run_key),
                run_cache_entry=entry,
            ),
        )


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, removal_view._PROJECTS)


@pytest.mark.parametrize(
    ("marks", "outcome"),
    [
        pytest.param(_UNSAFE, "run", id="unsafe-loader"),
        pytest.param(_SAFE_OTHER, "run_cache", id="safe-loader"),
    ],
)
def test_a_fallback_fingerprint_takes_a_run_cache_row_only_where_the_run_does(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, marks: str, outcome: str
) -> None:
    """q/T was mapped over key x and is now plain, so the run's start removes q/T@x; unsafe
    fingerprinting is on. q/n ran with a safe loader and filed its row while ``_CODE`` named
    data/q/helper.txt. Then the link data/q/T@x/lnk to other/sub was added, so ``_CODE`` names
    the missing helper.txt at the project root, and q/n's loader read ``marks``. q/n's earlier
    row is filed again at the run key a run in a copy of the project computes. With an unsafe
    loader, the run, whose settle fingerprints q/n after its start removed the link, refuses
    that row and runs q/n; every prediction does too, though its fingerprint is the one
    computed through its view, as the registry holds none. The control: with a safe loader the
    run and every prediction restore q/n from the row."""
    root = removal_view._project(projects, tmp_path, removal_view._Q_MAPPED, {"x": 1})
    agreement._configure(root, {"core.unsafe_fingerprinting": True})
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    instance = root / "data" / "q" / "T@x"
    removal_view._placed(
        instance.parent, lambda: (instance.parent / "helper.txt").write_text("q helper\n")
    )
    (root / "other" / "sub").mkdir(parents=True)
    (root / "pipeline.py").write_text(_pipeline(_SAFE))
    agreement._seed(root, "q/n")
    (first,) = _rows(root).values()
    (root / "pipeline.py").write_text(_pipeline(marks))
    removal_view._placed(
        instance, functools.partial((instance / "lnk").symlink_to, "../../../other/sub")
    )
    assert not os.path.exists(root / _CODE), "q/n's code file is missing on the disk"
    copy = forms_view._copy(root, tmp_path / "key-run")
    key = agreement._run(copy, extra=removal_view._KEEP_GOING)["q/n"].run_key
    assert key is not None
    _copy_row(root, first, key)

    predicted, ran = removal_view._agreed(root)

    assert (ran["q/n"].outcome, ran["q/n"].run_key) == (outcome, key), ran
    assert {surface: rows["q/n"].outcome for surface, rows in predicted.items()} == dict.fromkeys(
        predicted, outcome
    )
    assert removal_view._removed(ran) == ["q/T@x"]
