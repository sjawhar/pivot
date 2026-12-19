"""A ``@no_fingerprint`` stage's code file that names, through its resolution, a module pipeline.py
loaded with a loader Pivot does not trust, whose record holds no bytes: the fingerprint marks the
module unreadable where the file resolves to it, and finds the module only by that resolution
where the stage spells the file another way. The run resolves the spelling on the disk its start
leaves, after the start removed an old instance's output and a link inside it; every prediction
resolves it through its view of that removal, and gives the stage the run's outcome, run key and
reason."""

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


def _project(tmp_path: pathlib.Path, row: _Row) -> pathlib.Path:
    """q/T was mapped over key x, so q/T@x wrote the directory data/q/T@x; q/T is now plain, so
    the start of a run of every stage removes q/T@x. pipeline.py loads fd_mod from ``row``'s
    file, and q/n, with ``row``'s code file, ran alone, which removes no instance, and committed
    its lock. mod.py at the project root is a plain file."""
    root, _ = helpers.git_project(tmp_path)
    removal_view._plan(root, {"x": 1})
    (root / "pipeline.py").write_text(removal_view._Q_MAPPED)
    agreement._seed(root)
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


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_DOTDOT_ONTO_THE_MODULE, id="dotdot-onto-the-module"),
        pytest.param(_DOTDOT_OUTSIDE, id="dotdot-outside-every-instance"),
    ],
)
def test_a_code_file_that_resolves_onto_an_unreadable_module_is_marked_on_every_surface(
    tmp_path: pathlib.Path, row: _Row
) -> None:
    """q/n's code file ``row.declared`` resolves to mod.py, a plain file, which q/n's lock
    records. Where the link lies inside data/q/T@x, the run's start removes it, the two '..' land
    on data/q/mod.py, fd_mod's file, whose record holds no bytes, and the run runs q/n on the
    unreadable-source mark; every prediction gives q/n that outcome, run key and reason. The
    control: through data/raw/lnk the file stays mod.py, and every surface and the run skip q/n."""
    root = _project(tmp_path, row)

    predicted, ran = removal_view._agreed(root)

    event = removal_view._assert_worded_as_the_run(predicted, ran, "q/n")
    if row is _DOTDOT_OUTSIDE:
        assert ran["q/n"] == agreement.Seen("skip", ran["q/n"].run_key, []), ran
    else:
        assert (ran["q/n"].outcome, event["reason"].splitlines()[0]) == ("run", _UNREADABLE)
    assert removal_view._removed(ran) == ["q/T@x"]


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_THROUGH_A_LINK_ONTO_THE_MODULE, id="link-the-start-removes"),
        pytest.param(_THROUGH_A_LINK_OUTSIDE, id="link-outside-every-instance"),
    ],
)
def test_a_code_file_whose_link_the_start_removes_names_no_module_on_every_surface(
    tmp_path: pathlib.Path, row: _Row
) -> None:
    """q/n's code file ``row.declared`` resolves, through the link, to mods/helper.py, fd_mod's
    file, whose record holds no bytes: q/n's fingerprint marks fd_mod unreadable. Where the link
    lies inside data/q/T@x, the run's start removes it: the run finds neither the module nor a
    file and fails q/n ("code file not found"), and every prediction gives q/n that outcome and
    reason, with no run key. The control: through data/raw/lnk the run and every surface run q/n
    on the unreadable-source mark."""
    root = _project(tmp_path, row)

    predicted, ran = removal_view._agreed(root)

    event = removal_view._assert_worded_as_the_run(predicted, ran, "q/n")
    if row is _THROUGH_A_LINK_OUTSIDE:
        assert (ran["q/n"].outcome, event["reason"].splitlines()[0]) == ("run", _UNREADABLE)
    else:
        assert (ran["q/n"], event["reason"]) == (
            agreement.Seen("cannot_run", None, []),
            f"Stage 'q/n': fingerprinting failed: code file not found: {row.declared}",
        )
    assert removal_view._removed(ran) == ["q/T@x"]
