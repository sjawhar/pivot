"""A ``@no_fingerprint`` stage's code file that names, through its resolution, a module pipeline.py
loaded with a loader Pivot does not trust, whose record holds no bytes: the fingerprint marks the
module unreadable where the file resolves to it, and finds the module only by that resolution
where the stage spells the file another way. The run resolves the spelling on the disk its start
leaves, after the start removed an old instance's output and a link inside it; every prediction
resolves it through its view of that removal, and gives the stage the run's outcome, run key and
reason.

The normal test job runs each case on a part of the surfaces of ``agreement._prediction``
(``_PARTS``); between them the parts hold every one. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0
to N-1 of the full grid (``_FULL``, each case on every surface), and ``=A:B`` cases A to B-1; a
range that is empty or reaches past the grid fails
``test_code_file_resolution_parts_cover_every_surface``."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, NamedTuple

import pytest

from tests import helpers
from tests.cli import test_removal_read_view as removal_view
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

    from _pytest.mark import ParameterSet


class _Row(NamedTuple):
    """q/n's ``code_deps`` entry (``declared``), the symlink the test adds (``link``, relative to
    the project root, and ``target``, as written), and the file pipeline.py loads the module
    fd_mod from at load (``loaded``)."""

    declared: str
    link: str
    target: str
    loaded: str


# Two '..' after a link inside data/q/T@x: mod.py at the project root, a plain file, before the
# start removes the link; data/q/mod.py, fd_mod's file, after
_DOTDOT_ONTO_THE_MODULE = _Row(
    "data/q/T@x/lnk/../../mod.py", "data/q/T@x/lnk", "../../../other/sub", "data/q/mod.py"
)
# The same through data/raw/lnk, outside every instance output: mod.py throughout
_DOTDOT_OUTSIDE = _Row(
    "data/raw/lnk/../../mod.py", "data/raw/lnk", "../../other/sub", "data/q/mod.py"
)
# A file under a link inside data/q/T@x: fd_mod's file mods/helper.py before the start removes
# the link, nothing after
_THROUGH_A_LINK_ONTO_THE_MODULE = _Row(
    "data/q/T@x/lnk/helper.py", "data/q/T@x/lnk", "../../../mods", "mods/helper.py"
)
# The same through data/raw/lnk, outside every instance output: mods/helper.py throughout
_THROUGH_A_LINK_OUTSIDE = _Row(
    "data/raw/lnk/helper.py", "data/raw/lnk", "../../mods", "mods/helper.py"
)

_UNREADABLE = "Current fingerprint uses modules whose source pivot cannot read: fd_mod"


def _loads_the_module(loaded: str) -> str:
    """pipeline.py's load of fd_mod from ``loaded`` with a loader that is not CPython's source
    loader, so Pivot records the module with no bytes."""
    return (
        "import importlib.abc\n"
        + "import importlib.util\n\n\n"
        + "class _OpaqueLoader(importlib.abc.Loader):\n"
        + "    def __init__(self, path):\n"
        + "        self._path = path\n\n"
        + "    def create_module(self, spec):\n"
        + "        return None\n\n"
        + "    def exec_module(self, module):\n"
        + "        with open(self._path) as handle:\n"
        + '            exec(compile(handle.read(), self._path, "exec"), module.__dict__)\n\n\n'
        + "import pathlib\n\n"
        + f"_MOD_PATH = str(pathlib.Path(__file__).parent / {loaded!r})\n"
        + '_MOD_SPEC = importlib.util.spec_from_file_location("fd_mod", _MOD_PATH, '
        + "loader=_OpaqueLoader(_MOD_PATH))\n"
        + "_MOD = importlib.util.module_from_spec(_MOD_SPEC)\n"
        + "_MOD_SPEC.loader.exec_module(_MOD)\n\n\n"
    )


def _pipeline(row: _Row) -> str:
    """q/T no longer mapped (a plot), and the ``@no_fingerprint`` stage q/n, which reads
    data/raw/seed.txt and declares ``row``'s code file, after the load of fd_mod."""
    return (
        _loads_the_module(row.loaded)
        + removal_view._HEADER
        + "from pivot import no_fingerprint\n\n\n"
        + "@stage\n"
        + f"def T(entries: dict[str, int]) -> {removal_view._PLOT}:\n"
        + '    return {"t": len(entries)}\n\n\n'
        + "@stage\n"
        + f"@no_fingerprint(code_deps=[{row.declared!r}])\n"
        + "def n(raw: str) -> str:\n"
        + "    return raw.upper()\n\n\n"
        + 'with Pipeline("q") as pipeline:\n'
        + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
        + '    n(pipeline.input("seed.txt"))\n'
    )


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, removal_view._PROJECTS)


def _project(projects: helpers.SharedProjects, tmp_path: pathlib.Path, row: _Row) -> pathlib.Path:
    """q/T was mapped over key x, so q/T@x wrote the directory data/q/T@x; q/T is now plain, so
    the start of a run of every stage removes q/T@x. The project up to there is built once a
    session (``removal_view._project``). pipeline.py loads fd_mod from ``row``'s file, and q/n,
    with ``row``'s code file, ran alone, which removes no instance, and committed its lock.
    mod.py at the project root is a plain file."""
    root = removal_view._project(projects, tmp_path, removal_view._Q_MAPPED, {"x": 1})
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    (root / "mod.py").write_text("plain = 'not loaded'\n")
    (root / "other" / "sub").mkdir(parents=True)
    (root / "mods").mkdir()
    loaded = root / row.loaded
    removal_view._placed(loaded.parent, lambda: loaded.write_text("VALUE = 'loaded at load'\n"))
    link = root / row.link
    removal_view._placed(link.parent, functools.partial(link.symlink_to, row.target))
    (root / "pipeline.py").write_text(_pipeline(row))
    agreement._seed(root, "q/n")
    assert os.path.exists(root / row.declared), "q/n's code file stands before the run"
    assert (root / ".pivot" / "stages" / "q" / "T@x.lock").is_file(), "q/n's run removed q/T@x"
    return root


# The surfaces of ``agreement._prediction`` each case reads in the normal test job, by its node
# name: the regression rows read the commands that word their decisions and the RPC, the
# controls one surface each
_PARTS: dict[str, tuple[str, ...]] = {
    "test_a_code_file_resolved_onto_an_unreadable_module_decides_alike_on_every_surface"
    + "[dotdot-onto-the-module]": ("status", "dry_run", "dry_run_text"),
    "test_a_code_file_resolved_onto_an_unreadable_module_decides_alike_on_every_surface"
    + "[dotdot-outside-every-instance]": ("api",),
    "test_a_code_file_resolved_onto_an_unreadable_module_decides_alike_on_every_surface"
    + "[link-the-start-removes]": ("rpc", "status_explain", "leave_out"),
    "test_a_code_file_resolved_onto_an_unreadable_module_decides_alike_on_every_surface"
    + "[link-outside-every-instance]": ("explain_text",),
}

# The full grid: each case, on every surface
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every surface
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The surfaces the case of ``request`` reads: every one where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else its part (``_PARTS``)."""
    case = request.node.name
    return agreement._SURFACES if case in _SEEDED else _PARTS[case]


_ROWS: list[ParameterSet] = [
    pytest.param(_DOTDOT_ONTO_THE_MODULE, "run", False, _UNREADABLE, id="dotdot-onto-the-module"),
    pytest.param(_DOTDOT_OUTSIDE, "skip", False, "unchanged", id="dotdot-outside-every-instance"),
    pytest.param(
        _THROUGH_A_LINK_ONTO_THE_MODULE,
        "cannot_run",
        True,
        "Stage 'q/n': fingerprinting failed: code file not found: "
        + _THROUGH_A_LINK_ONTO_THE_MODULE.declared,
        id="link-the-start-removes",
    ),
    pytest.param(
        _THROUGH_A_LINK_OUTSIDE, "run", False, _UNREADABLE, id="link-outside-every-instance"
    ),
]


@pytest.mark.parametrize(("row", "outcome", "keyless", "reason"), _ROWS)
def test_a_code_file_resolved_onto_an_unreadable_module_decides_alike_on_every_surface(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    row: _Row,
    outcome: str,
    keyless: bool,
    reason: str,
) -> None:
    """q/n's code file ``row.declared`` resolves, before the run, onto a file whose module
    pipeline.py loaded with no bytes recorded, or onto a plain one, through a link or two '..'.
    Through two '..' after a link inside data/q/T@x, it is mod.py, a plain file q/n's lock
    records; the run's start removes the link, the '..' land on data/q/mod.py, fd_mod's file, and
    the run runs q/n on the unreadable-source mark. Through a link inside data/q/T@x to
    mods/helper.py, fd_mod's file, the start removes the link: the run finds neither the module
    nor a file and fails q/n ("code file not found"). The controls, through data/raw/lnk outside
    every instance output: mod.py stays mod.py and q/n is skipped; mods/helper.py stays fd_mod's
    file and q/n runs on the mark. Every prediction the case reads (``_surfaces``) gives q/n the
    run's outcome, run key and reason, the run's q/n has no run key only where it cannot run
    (``keyless``), and the start removes q/T@x alone."""
    root = _project(projects, tmp_path, row)

    predicted, ran = removal_view._agreed(root, surfaces=_surfaces(request))

    event = removal_view._assert_worded_as_the_run(predicted, ran, "q/n")
    seen = ran["q/n"]
    assert (
        seen.outcome,
        seen.run_key is None,
        seen.waits_on,
        event["reason"].splitlines()[0],
    ) == (outcome, keyless, [], reason), ran
    assert removal_view._removed(ran) == ["q/T@x"]


def test_code_file_resolution_parts_cover_every_surface() -> None:
    """Each case of the test that predicts has a part (``_PARTS``), and each part is a part of
    the surfaces (``agreement._SURFACES``), never empty, that holds `status --json` and
    `--dry-run --json` where it holds the `--dry-run` text, which it reads; between them the
    parts hold every surface. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    outside = helpers.seeded_range_outside(_FULL)
    test = test_a_code_file_resolved_onto_an_unreadable_module_decides_alike_on_every_surface

    assert set(_PARTS) == {f"{test.__name__}[{param.id}]" for param in _ROWS}
    for case, part in _PARTS.items():
        assert part and set(part) <= set(agreement._SURFACES), case
        assert "dry_run_text" not in part or {"status", "dry_run"} <= set(part), case
    assert {surface for part in _PARTS.values() for surface in part} == set(agreement._SURFACES)
    assert outside is None, outside
