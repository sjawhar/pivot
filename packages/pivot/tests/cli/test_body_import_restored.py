"""Each prediction fingerprints a stage from the workspace the run's writes before the stage leave,
as the run does at the stage's turn, and the run fingerprints it from the workspace its own writes
left, not from what it read before them.

A body import: stage p/use imports ``gen_mod`` in its body, which ``pipeline.py`` never imports, and
``gen_mod`` is tracked and missing, so the start of ``pivot repro --checkout-missing`` restores it
before p/use's turn. A user module discovery did not load is refused (``fingerprint.
_process_body_imports``); the run finds the restored module and refuses p/use, and so must each
prediction, made before any restore. The module is a file (``GM``), a package directory (``GP``),
a file where p/use already has a lock and a manifest-cache row, made by ``pivot commit`` while no
``gen_mod`` existed (``GL``), whose by-name re-check through the prediction's view misses, or a link
``gen_mod.py`` committed in git to the tracked ``lib/gen_mod.py``, which dangles on the disk until
the restore (``GD``). Each control keeps the module on the disk.

A function's file: ``pipeline.py`` loads ``helpers`` through a link, and binds
``functools.partial(apply_fn, helpers.double)``, which stage p/s calls; the link lies inside the
output of an old instance, p/t@x, which the run's start removes before p/s's turn (``FI1``), so
the run names ``double`` by the link's own path, not ``lib/helpers.py``, and runs p/s; the
control's link lies outside every output (``FI0``).

A stage's restore: in stages p/t, p/u, p/s, p/u restores its missing output in the run, after p/t
named the module or the function's file that restore changes: the run's memo of p/t's read gives
way to p/u's write, as each prediction reads that write through its view. The module is reached
by a link at the project root (``MW1``, and ``MW0T`` where p/t does not name it; controls ``MW0``,
``MW0T0``), or is a dotted module of p/u's package (``MW1D``, ``MW0TD``, and ``MW1DN`` under
namespace packages this process never imported; controls ``MW0D``, ``MW0DN``); the function's
file is reached through a link inside p/u's output (``MW1F``, ``MW0FT``; control ``MW0F``).

A module the program that runs Pivot holds, beside a namesake the start restores at the project
root: where every interpreter's startup imports it (``WS``), the interpreter that confirms a
worker's imports reports the startup module, for each prediction as for the run; where none does
(``WN``), the prediction takes the place its view gives, the root file, as the run finds it.

A module setuptools' editable finder for a namespace layout alone reaches, which the start
restores, is refused after any earlier command in the same project: a dry run then an explain
(``ENS1``), the reverse (``ENSX``), a dry run alone (``ENSD``) or a commit (``ENSC``); with the
file present the commit refuses p/use as the run does (``ENSC0``), and ``ENS0`` is the control.

Seeded full products also retain a locked mapped-file restore at the start (``EDL``;
control ``EDL0``) and a held library module beside the mapped file the start restores (``EW1``;
control ``EW0``), in each checkout family, including ``--keep-going --checkout-missing``.

The program that runs Pivot holds a namespace package whose portion lies in an output the run
restores, which removes it (``VN1``; control ``VN0``), or in a zip archive (``ZN1``; control
``ZN0``, a directory): no prediction or run refuses a stage that uses it. The same where the held
package lies inside a namespace package (``VN2``; ``VN2C``) or inside a regular package whose
``__init__`` extends its ``__path__`` (``VN3``; ``VN3C``, where a worker's import of that package
finds both portions). Where the run's restore changes such a package's ``__init__`` (``PI1``),
deletes it (``PR1``) or writes a directory its ``pkgutil.extend_path`` scans (``PS1``), every
prediction refuses as the run does; each control leaves the package as it stands. A module of a
tracked zip archive the start restores is refused (``ZT1``; ``ZT0``), one in an archive a stage
restore deletes has no finder (``ZD1``; ``ZD0`` lies elsewhere), one in an archive a remote
run-cache row restores is found in the object read from the remote (``ZR1``; ``ZR0``, restored
before), and one a filesystem finder takes by its own ``.nbpy`` suffix is refused as the start
restores it (``NB1``; ``NB0``). In PI1's and PI0's layouts, where a path hook's table loads the
package with a loader whose class takes `get_data` from elsewhere than Python's own file loaders
(even through `super()`), every prediction and the run place ``pp.ns`` by their own lookup and
refuse p/use, naming the loader (``PL1``); a loader whose `source_to_code` calls `super()`, and
Python's bytecode and extension loaders, are confirmed as the run confirms them (``PL0``).

A function compiled under the name of a file the start restores is classified from that file's
presence after the restore, whether it is a default (``SK1R``, ``SK1M``, ``SK0F`` and the
``SK1R0`` control) or called by the stage (``CV1``; control ``CV0F``).

In one process: a session that predicts and then runs decides each stage as a new process's run
does (``test_a_session_runs_after_its_prediction_as_a_new_process_runs``); an explain whose view
holds the start's restore of a package or of a ``sys.path`` entry, then that run, leaves the
import system's caches as it found them (``IC``, ``IP``); and an explain whose view removes a link
the next run or commit keeps lends that run nothing of its view (``FL``, ``FLC``). A CV
function's classification and fingerprint stay local to the explain's view or the run's disk
in both orders, including an explain inside the run (``CV1``; control ``CV1C``).

The families of runs the other rows predict (``_COMMANDS``): `pivot repro` plain, with
``--keep-going``, and in leave-out mode (``--all --keep-going``), each also with
``--checkout-missing``. A run's predictions are its dry run and its ``--explain``; for plain
`pivot repro` with no environment of its own, also `stage_decisions`, the RPC's explain and
`pivot status` with and without ``--explain``. Each case reads a part of them in the normal test
job (``_PARTS``): the predictions, as ``family:kind``, of the runs that part names, each run
predicted and made in a project of its own. Between them the cases read every prediction of
every family, and each case of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names reads every
prediction of its test's runs. The cases of ``_SEEDED_ONLY`` run only in that range. None of
them is a regression row (``_REGRESSIONS``), and each value each takes of its test's parameters
is another case's of the normal test job; for a case that is no control (``_CONTROLS``), another
case's that is no control either.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import py_compile
import re
import shutil
import stat
import time
import zipfile
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import yaml

from pivot import loaded_source
from pivot.engine import agent_rpc, engine, sinks, sources
from pivot.storage import state
from tests import buckets, conftest, editable_finders, helpers
from tests import test_restored_load as restored_rows
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable, Sequence

    from _pytest.mark import ParameterSet

    from pivot import api
    from pivot.engine.types import StageCompleted

pytestmark = pytest.mark.usefixtures("fact_check")

_USE = "p/use"
_MODULE = "gen_mod"
_BODY = "VALUE = 1\n"
_REFUSAL = "imports user module 'gen_mod' in its body, but pipeline discovery did not load it"
_USE_CODE = """\
from pivot import Pipeline, stage


@stage
def use() -> str:
    import gen_mod

    return str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    use()
"""
_HIT = "fingerprint.manifest_cache.hit:"
_MOVED = "fingerprint.manifest_cache.origin_moved:"

_S = "p/s"
_OLD = "p/t@x"
_INSTANCE = "data/p/t@x"
_REAL = "lib/helpers.py"
_REMOVED_LINK = f"{_INSTANCE}/helpers.py"
_KEPT_LINK = "data/raw/lib/helpers.py"
_TARGET = "../../../lib/helpers.py"
_HELPERS = "def double(text: str) -> str:\n    return text + text\n"
_FI_HEADER = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


"""
_FI_MAPPED = (
    _FI_HEADER
    + """\
@stage
def t(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:
    return {"note.txt": "note\\n"}


with Pipeline("p") as pipeline:
    t(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))
"""
)
# The helper module loaded by the row's link path, so `double`'s code names the link as spelled
_FI_LOADER = """\
import functools
import importlib.util
import os
import pathlib

_ROOT = pathlib.Path(__file__).parent
_LINK = _ROOT / LINK_PATH
_SPEC = importlib.util.spec_from_file_location(
    "fil_helpers", str(_LINK if os.path.lexists(_LINK) else _ROOT / "lib" / "helpers.py")
)
helpers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(helpers)


def apply_fn(op, raw: str) -> str:
    return op(raw)


APPLY = functools.partial(apply_fn, helpers.double)


"""
_FI_PLAIN = """\
@stage
def t(entries: dict[str, int]) -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:
    return {"t": len(entries)}


@stage
def s(raw: str) -> str:
    return APPLY(raw)


with Pipeline("p") as pipeline:
    t(pipeline.input("plan.yaml", t=dict[str, int]))
    s(pipeline.input("seed.txt"))
"""


class _Form(NamedTuple):
    """How ``gen_mod`` lies at the project root: a file or a package directory, or a link
    ``gen_mod.py`` to the tracked file ``lib/gen_mod.py`` (``linked``), and whether p/use has a
    lock and a manifest-cache row from before ``gen_mod`` existed."""

    name: str
    package: bool
    locked: bool
    linked: bool = False

    @property
    def tracked(self) -> str:
        if self.linked:
            return f"lib/{_MODULE}.py"
        return _MODULE if self.package else f"{_MODULE}.py"


_GM = _Form("gm", package=False, locked=False)
_GP = _Form("gp", package=True, locked=False)
_GL = _Form("gl", package=False, locked=True)
_GD = _Form("gd", package=False, locked=False, linked=True)

# The runs the tests predict, by family: plain `pivot repro`, with `--keep-going` and in leave-out
# mode, each also with `--checkout-missing`
_COMMANDS = {
    "plain": ("repro",),
    "keep_going": ("repro", "--keep-going"),
    "leave_out": ("repro", "--all", "--keep-going"),
    "checkout": ("repro", "--checkout-missing"),
    "checkout_keep_going": ("repro", "--keep-going", "--checkout-missing"),
    "checkout_leave_out": ("repro", "--all", "--keep-going", "--checkout-missing"),
}
# The families each body-import row predicts, each with `--checkout-missing`
_FAMILIES = ("checkout", "checkout_keep_going", "checkout_leave_out")
# Those each MW row predicts: plain `pivot repro`, and each body-import family
_MW_FAMILIES = ("plain", *_FAMILIES)
# Those each row of a held namespace package or of an archive a stage restore deletes predicts
_HELD_FAMILIES = ("plain", "keep_going", "leave_out")

# The predictions of a run: its dry run and `--explain`; of plain `pivot repro` with no
# environment of its own, also `stage_decisions`, the RPC's explain and `pivot status` with and
# without `--explain`
_COMMAND_KINDS = ("dry_run", "explain")
_ORDINARY_KINDS = (*_COMMAND_KINDS, "api", "rpc", "status", "status_explain")


def _every(
    families: tuple[str, ...], *, ordinary: bool = False, kinds: tuple[str, ...] = _COMMAND_KINDS
) -> tuple[str, ...]:
    """Each prediction of the run of each of ``families``, as ``family:kind``: its ``kinds``, in
    order, and for plain `pivot repro` where ``ordinary``, every kind of ``_ORDINARY_KINDS``."""
    return tuple(
        f"{family}:{kind}"
        for family in families
        for kind in (_ORDINARY_KINDS if ordinary and family == "plain" else kinds)
    )


# Each prediction of the runs a test predicts (``_every``), by those runs
_CHECKOUT_EVERY = _every(_FAMILIES)
_MW_EVERY = _every(_MW_FAMILIES, ordinary=True)
_HELD_EVERY = _every(_HELD_FAMILIES)
_LINK_EVERY = _every(("plain",), ordinary=True)


class _Prediction(NamedTuple):
    decisions: dict[str, agreement.Seen]
    reasons: dict[str, str]
    stderr: str


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "body-import-restored-projects")


def _helper_metrics_env(form: _Form) -> dict[str, str | None]:
    """The manifest-cache counts on stderr for a locked form, whose prediction takes a hit."""
    return {"PIVOT_METRICS": "1"} if form.locked else {}


def _helper_pivot(
    root: pathlib.Path, *args: str, extra_env: dict[str, str | None] | None = None
) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, agreement._home(root), *args, extra_env=extra_env)


def _helper_module_seed(form: _Form, directory: pathlib.Path) -> None:
    """p/use and ``gen_mod``, tracked and committed; for a linked form, the link ``gen_mod.py`` to
    the tracked file committed in git; for a locked form, p/use first committed by hand, with no
    ``gen_mod`` anywhere, so its lock and manifest-cache row name it by name."""
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_USE_CODE)
    if form.locked:
        output = root / "data" / "p" / "use.txt"
        output.parent.mkdir(parents=True)
        output.write_text("1")
        helpers.ok(_helper_pivot(root, "commit", _USE))
        status = _helper_pivot(root, "status", "--json")
        helpers.ok(status)
        (row,) = [row for row in json.loads(status.stdout)["stages"] if row["name"] == _USE]
        assert row["outcome"] == "skip", row
    if form.package:
        (root / _MODULE).mkdir()
        (root / _MODULE / "__init__.py").write_text(_BODY)
    else:
        (root / form.tracked).parent.mkdir(exist_ok=True)
        (root / form.tracked).write_text(_BODY)
    if form.linked:
        (root / f"{_MODULE}.py").symlink_to(form.tracked)
    helpers.ok(_helper_pivot(root, "track", form.tracked))
    assert (root / f"{form.tracked}.pvt").is_file()
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


def _helper_module_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, form: _Form, *, missing: bool
) -> pathlib.Path:
    """The project of ``form``, ``gen_mod`` deleted where ``missing``. A locked form is built in
    place: a manifest-cache row records its source's provenance, which a copy of the project at
    another path does not match, so a copy would take no hit."""
    if form.locked:
        _helper_module_seed(form, directory)
        root = directory / "project"
    else:
        root, _ = projects.git_project(
            f"module-{form.name}", lambda base: _helper_module_seed(form, base), directory
        )
    assert (root / "data" / "p" / "use.txt").is_file() == form.locked
    if missing:
        path = root / form.tracked
        if form.package:
            for top, _dirs, _files in os.walk(path):
                os.chmod(top, stat.S_IRWXU)
            shutil.rmtree(path)
        else:
            path.unlink()
    return root


def _helper_module_intact(root: pathlib.Path, form: _Form) -> bool:
    path = root / _MODULE / "__init__.py" if form.package else root / form.tracked
    return path.is_file() and path.read_text() == _BODY


def _helper_text_reasons(stderr: str) -> dict[str, str]:
    reasons = dict[str, str]()
    for block in re.split(r"(?:^|\n)Stage: ", stderr)[1:]:
        name, _, body = block.partition("\n")
        reason = re.search(r"^  Reason: (.+)$", body, re.MULTILINE)
        if reason is not None:
            reasons[name] = reason[1]
    return reasons


def _helper_command_predictions(
    root: pathlib.Path,
    command: tuple[str, ...],
    extra_env: dict[str, str | None],
    kinds: tuple[str, ...] = _COMMAND_KINDS,
) -> dict[str, _Prediction]:
    """The dry run and the `--explain` of the run ``command``, those ``kinds`` names, made in its
    order; with ``status``, also `pivot status`, which predicts plain `pivot repro`, in the same
    environment."""
    assert set(kinds) <= {*_COMMAND_KINDS, "status"}, kinds
    predictions = dict[str, _Prediction]()
    for step in kinds:
        if step == "dry_run":
            dry = _helper_pivot(root, *command, "--dry-run", "--json", extra_env=extra_env)
            rows = cast("dict[str, dict[str, Any]]", json.loads(dry.stdout)["stages"])
            predictions[step] = _Prediction(
                {name: agreement._seen(row) for name, row in rows.items()},
                {name: row["reason"].split("\n", 1)[0] for name, row in rows.items()},
                dry.stderr,
            )
        elif step == "status":
            proc = _helper_pivot(root, "status", "--json", extra_env=extra_env)
            helpers.ok(proc)
            found = [
                row for row in json.loads(proc.stdout)["stages"] if row["status"] != "orphaned"
            ]
            predictions[step] = _Prediction(
                {row["name"]: agreement._seen(row, row["upstream_stale"]) for row in found},
                {row["name"]: row["reason"].split("\n", 1)[0] for row in found},
                proc.stderr,
            )
        else:
            explain = _helper_pivot(root, *command, "--explain", extra_env=extra_env)
            predictions[step] = _Prediction(
                agreement._text_rows(explain.stderr),
                _helper_text_reasons(explain.stderr),
                explain.stderr,
            )
    return predictions


def _helper_ordinary_predictions(
    root: pathlib.Path, kinds: tuple[str, ...]
) -> dict[str, _Prediction]:
    """Each prediction of `pivot repro` that ``kinds`` names: its dry run and `--explain`,
    `stage_decisions`, the RPC's explain, and `pivot status` with and without `--explain`."""
    predictions = _helper_command_predictions(
        root, ("repro",), {}, tuple(kind for kind in kinds if kind in _COMMAND_KINDS)
    )
    if {"api", "rpc"} & set(kinds):
        api_rows = agreement._api_rows(root)
        found: dict[str, dict[str, dict[str, Any]]] = {
            "api": {row["stage"]: row for row in api_rows}
        }
        if "rpc" in kinds:
            with agreement._loaded(root) as pipeline:
                found["rpc"] = anyio.run(
                    agreement._rpc_rows, pipeline, [row["stage"] for row in api_rows]
                )
        for name, rows in found.items():
            if name in kinds:
                predictions[name] = _Prediction(
                    {stage: agreement._seen(row, row["waits_on"]) for stage, row in rows.items()},
                    {stage: row["reason"].split("\n", 1)[0] for stage, row in rows.items()},
                    "",
                )
    for name, options in (("status", ()), ("status_explain", ("--explain",))):
        if name not in kinds:
            continue
        proc = _helper_pivot(root, "status", *options, "--json")
        helpers.ok(proc)
        rows = [row for row in json.loads(proc.stdout)["stages"] if row["status"] != "orphaned"]
        predictions[name] = _Prediction(
            {row["name"]: agreement._seen(row, row["upstream_stale"]) for row in rows},
            {row["name"]: row["reason"].split("\n", 1)[0] for row in rows},
            proc.stderr,
        )
    return predictions


def _helper_run(
    root: pathlib.Path, command: tuple[str, ...], extra_env: dict[str, str | None] | None = None
) -> agreement._Ran:
    return agreement._Ran(_helper_pivot(root, *command, "--json", extra_env=extra_env))


def _helper_reason(ran: agreement._Ran, stage: str) -> str:
    (event,) = [
        event
        for event in ran.events
        if event["type"] == "stage_complete" and event["stage"] == stage
    ]
    return cast("str", event.get("reason") or "").split("\n", 1)[0]


def _helper_assert_predictions(
    predictions: dict[str, _Prediction], ran: agreement._Ran, focus: str
) -> None:
    """Each prediction gives each stage the run decides the run's outcome, run key and waits,
    and ``focus``, where the run decides it, the first line of the run's reason."""
    for surface, prediction in predictions.items():
        assert {name: prediction.decisions.get(name) for name in ran} == dict(ran), (
            surface,
            prediction,
            ran.events,
        )
        if focus in ran:
            assert prediction.reasons.get(focus) == _helper_reason(ran, focus), (
                surface,
                prediction.reasons,
                ran.events,
            )


class _Chosen(NamedTuple):
    """A run a case predicts: its family and command, the kinds of prediction of it the case
    makes, in the order it makes them, and an empty directory for the project it runs in."""

    family: str
    command: tuple[str, ...]
    kinds: tuple[str, ...]
    directory: pathlib.Path


def _helper_chosen(
    request: pytest.FixtureRequest, tmp_path: pathlib.Path, every: tuple[str, ...]
) -> list[_Chosen]:
    """Each run the case of ``request`` predicts, of the runs whose predictions are ``every``
    (``_every``): each of them, with every prediction, where the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names takes the case, else those its part (``_PARTS``) names,
    with the predictions it names; each with a directory of its own under ``tmp_path``."""
    case = request.node.name
    part = set(every) if case in _SEEDED else set(_PARTS[case])
    assert part <= set(every), (case, part - set(every))
    kinds = dict[str, list[str]]()
    for surface in every:
        if surface in part:
            family, _, kind = surface.partition(":")
            kinds.setdefault(family, []).append(kind)
    chosen = list[_Chosen]()
    for family, found in kinds.items():
        directory = tmp_path / family
        directory.mkdir()
        chosen.append(_Chosen(family, _COMMANDS[family], tuple(found), directory))
    return chosen


def _helper_predictions(
    root: pathlib.Path, chosen: _Chosen, env: dict[str, str | None] | None = None
) -> dict[str, _Prediction]:
    """The predictions ``chosen`` names of its run, as ``family:kind``: for plain `pivot repro`
    with no environment of its own (``env``), of any kind (`_helper_ordinary_predictions`); else
    of its dry run and `--explain`."""
    if chosen.family == "plain" and env is None:
        found = _helper_ordinary_predictions(root, chosen.kinds)
    else:
        found = _helper_command_predictions(root, chosen.command, env or {}, chosen.kinds)
    return {f"{chosen.family}:{kind}": prediction for kind, prediction in found.items()}


_GM_TEST = "test_predictions_find_a_body_imported_module_the_start_restores"
_FI_TEST = "test_predictions_name_a_function_by_its_file_as_the_start_leaves_its_link"
_MW_TEST = "test_a_module_a_stage_restores_behind_a_root_link_is_located_after_the_restore"
_MD_TEST = "test_a_dotted_module_a_stage_restores_is_located_after_the_restore"
_MF_TEST = "test_a_function_file_a_stage_restore_unlinks_is_named_by_the_link_after_it"
_WS_TEST = (
    "test_a_module_every_interpreter_imports_at_startup_is_confirmed_beside_a_restored_namesake"
)
_WN_TEST = (
    "test_a_held_module_no_startup_imports_is_placed_through_the_view_beside_a_restored_namesake"
)
_ENS_TEST = "test_a_module_under_setuptools_namespaces_is_refused_after_any_earlier_command"
_VN_TEST = "test_a_held_namespace_package_is_compared_by_the_portions_the_run_computes"
_ZN_TEST = "test_a_held_namespace_package_in_a_zip_archive_keeps_its_portion"
_ZT_TEST = "test_a_module_in_a_zip_archive_the_start_restores_is_refused_by_every_prediction"
_ZD_TEST = "test_a_zip_archive_a_restore_of_the_run_deletes_has_no_finder_for_any_prediction"
_PN_TEST = "test_a_held_namespace_package_is_compared_over_its_parents_path_as_the_run_reads_it"
_PC_TEST = "test_a_package_above_a_held_namespace_package_is_read_as_the_run_leaves_it"
_ZR_TEST = "test_a_module_in_a_zip_a_remote_row_restores_is_found_in_the_downloaded_bytes"
_NB_TEST = (
    "test_a_module_a_filesystem_finder_takes_by_its_own_suffix_is_refused_as_the_start_restores_it"
)
_CF_TEST = "test_a_function_compiled_under_a_file_the_start_restores_is_classified_as_the_run_does"
_IC_TEST = "test_an_explain_inside_a_run_leaves_the_import_caches_to_the_run"
_FL_TEST = "test_an_explain_lends_the_next_step_nothing_of_its_view"
_CV_TEST = "test_a_function_classified_through_an_explain_reaches_no_run_in_one_process"
_PL_TEST = "test_a_package_a_loader_of_a_hook_runs_is_placed_by_each_prediction_as_by_the_run"

# The predictions each case of a test that compares several reads in the normal test job
# (``family:kind``), by the case's node name. An ENS row's part holds, for each run it names,
# every prediction of the row's order: those are the commands made before that run.
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_GM_TEST}[GM1-restored-file]": ("checkout:dry_run",),
    f"{_GM_TEST}[GM0-file-present]": ("checkout_keep_going:explain",),
    f"{_GM_TEST}[GP1-restored-package]": ("checkout_leave_out:dry_run",),
    f"{_GM_TEST}[GL1-locked-restored-file]": ("checkout_keep_going:dry_run",),
    f"{_GM_TEST}[GD1-dangling-link-restored]": ("checkout:dry_run",),
    f"{_FI_TEST}[FI1-link-in-removed-output]": ("plain:dry_run",),
    f"{_FI_TEST}[FI0-link-kept]": ("plain:status_explain",),
    f"{_MW_TEST}[MW1-named-before-the-restore]": ("plain:api",),
    f"{_MW_TEST}[MW0T-restored-behind-a-root-link]": ("plain:status",),
    f"{_MW_TEST}[MW0T0-present]": ("checkout:dry_run",),
    f"{_MD_TEST}[MW1D-named-before-the-restore]": ("plain:rpc",),
    f"{_MD_TEST}[MW0TD-restored-alone]": ("plain:explain",),
    f"{_MD_TEST}[MW1DN-under-unimported-namespaces]": ("checkout_leave_out:dry_run",),
    f"{_MD_TEST}[MW0DN-present-under-namespaces]": ("plain:status_explain",),
    f"{_MF_TEST}[MW1F-resolved-before-the-restore]": ("plain:dry_run",),
    f"{_MF_TEST}[MW0FT-resolved-after-it-alone]": ("checkout:explain",),
    f"{_MF_TEST}[MW0F-link-kept]": ("plain:api",),
    f"{_WS_TEST}[WS1-namesake-restored]": ("checkout_leave_out:dry_run",),
    f"{_WS_TEST}[WS0-namesake-present]": ("checkout:explain",),
    f"{_WN_TEST}[WN1-namesake-restored]": ("checkout_keep_going:dry_run",),
    f"{_WN_TEST}[WN0-namesake-present]": ("checkout_leave_out:explain",),
    f"{_ENS_TEST}[ENS1-restored]": ("checkout:dry_run", "checkout:explain"),
    f"{_ENS_TEST}[ENSX-restored-explain-first]": (
        "checkout_keep_going:explain",
        "checkout_keep_going:dry_run",
    ),
    f"{_ENS_TEST}[ENSD-restored-dry-run-only]": ("checkout_leave_out:dry_run",),
    f"{_ENS_TEST}[ENSC-restored-behind-a-commit]": (
        "checkout_leave_out:dry_run",
        "checkout_leave_out:explain",
    ),
    f"{_ENS_TEST}[ENSC0-present-commit]": ("checkout:dry_run", "checkout:explain"),
    f"{_VN_TEST}[VN1-portion-in-a-restored-output]": ("leave_out:dry_run",),
    f"{_VN_TEST}[VN0-portion-untouched]": ("keep_going:explain",),
    f"{_ZN_TEST}[ZN1-zip-archive]": ("keep_going:dry_run",),
    f"{_ZN_TEST}[ZN0-directory]": ("plain:explain",),
    f"{_ZT_TEST}[ZT1-archive-restored]": ("checkout_keep_going:dry_run",),
    f"{_ZT_TEST}[ZT0-present]": ("checkout_leave_out:explain",),
    f"{_ZD_TEST}[ZD1-archive-in-a-restored-output]": ("plain:dry_run",),
    f"{_ZD_TEST}[ZD0-archive-untouched]": ("leave_out:explain",),
    f"{_PN_TEST}[VN2-nested-portion-in-a-restored-output]": ("plain:dry_run",),
    f"{_PN_TEST}[VN3-extended-parent-portion-in-a-restored-output]": ("keep_going:dry_run",),
    f"{_PN_TEST}[VN3C-extended-parent-portion-untouched]": ("plain:explain",),
    f"{_PC_TEST}[PI1-init-restored-with-other-bytes]": ("leave_out:dry_run",),
    f"{_PC_TEST}[PI0-init-restored-as-it-stands]": ("keep_going:explain",),
    f"{_PC_TEST}[PR1-init-removed]": ("plain:dry_run",),
    f"{_PC_TEST}[PS1-scanned-portion-restored]": ("keep_going:dry_run",),
    f"{_ZR_TEST}[ZR1-archive-object-only-on-the-remote]": ("plain:dry_run",),
    f"{_ZR_TEST}[ZR0-archive-restored-before]": ("keep_going:explain",),
    f"{_NB_TEST}[NB1-nbpy-file-restored]": ("checkout_leave_out:dry_run",),
    f"{_NB_TEST}[NB0-present]": ("checkout:explain",),
    f"{_CF_TEST}[SK1R-library-default-beside-restored]": ("checkout:dry_run",),
    f"{_CF_TEST}[SK1M-user-default-beside-restored]": ("checkout_keep_going:dry_run",),
    f"{_CF_TEST}[SK0F-both-restored]": ("checkout_leave_out:dry_run",),
    f"{_CF_TEST}[SK1R0-file-present]": ("checkout:explain",),
    f"{_CF_TEST}[CV1-called-function-restored]": ("checkout_keep_going:dry_run",),
    f"{_PL_TEST}[PL1-a-source-loader-reading-its-file]": ("leave_out:dry_run", "plain:status"),
    f"{_PL_TEST}[PL1-own-get-data]": ("plain:dry_run",),
    f"{_PL_TEST}[PL1-get-data-calling-super]": ("keep_going:dry_run", "plain:status"),
    f"{_PL_TEST}[PL1-source-to-code-calling-super]": ("plain:explain",),
    f"{_PL_TEST}[PL0-source-to-code-calling-super]": ("keep_going:explain", "plain:status"),
    f"{_PL_TEST}[PL0-a-bytecode-only-module]": ("leave_out:explain",),
    f"{_PL_TEST}[PL0-an-extension-module]": ("plain:dry_run", "plain:status"),
    f"{_PL_TEST}[PL1-own-get-code]": ("keep_going:explain", "plain:status"),
    f"{_PL_TEST}[PL0-beartype-claws-form]": ("leave_out:dry_run",),
}

# The regression rows whose defect was first seen on the dry run, the first prediction each
# compared, in each run it predicted; each of their parts holds a dry run.
_DRY_RUN_SEEN = (
    f"{_GM_TEST}[GM1-restored-file]",
    f"{_GM_TEST}[GP1-restored-package]",
    f"{_GM_TEST}[GL1-locked-restored-file]",
    f"{_GM_TEST}[GD1-dangling-link-restored]",
    f"{_FI_TEST}[FI1-link-in-removed-output]",
    f"{_WS_TEST}[WS1-namesake-restored]",
    f"{_WN_TEST}[WN1-namesake-restored]",
    f"{_VN_TEST}[VN1-portion-in-a-restored-output]",
    f"{_ZT_TEST}[ZT1-archive-restored]",
    f"{_PN_TEST}[VN2-nested-portion-in-a-restored-output]",
    f"{_PN_TEST}[VN3-extended-parent-portion-in-a-restored-output]",
    f"{_PC_TEST}[PI1-init-restored-with-other-bytes]",
    f"{_PC_TEST}[PR1-init-removed]",
    f"{_PC_TEST}[PS1-scanned-portion-restored]",
    f"{_ZR_TEST}[ZR1-archive-object-only-on-the-remote]",
    f"{_NB_TEST}[NB1-nbpy-file-restored]",
    f"{_CF_TEST}[SK1R-library-default-beside-restored]",
    f"{_CF_TEST}[SK1M-user-default-beside-restored]",
    f"{_CF_TEST}[SK0F-both-restored]",
    f"{_CF_TEST}[CV1-called-function-restored]",
)

# The regression rows: each row a defect was shown on, the test that failed before its fix, so
# each runs in the normal test job
_REGRESSIONS = frozenset(
    {
        *_DRY_RUN_SEEN,
        f"{_MW_TEST}[MW1-named-before-the-restore]",
        f"{_MW_TEST}[MW0T-restored-behind-a-root-link]",
        f"{_MD_TEST}[MW1D-named-before-the-restore]",
        f"{_MD_TEST}[MW1DN-under-unimported-namespaces]",
        f"{_MF_TEST}[MW1F-resolved-before-the-restore]",
        f"{_ENS_TEST}[ENS1-restored]",
        f"{_ENS_TEST}[ENSX-restored-explain-first]",
        f"{_ENS_TEST}[ENSD-restored-dry-run-only]",
        f"{_ENS_TEST}[ENSC-restored-behind-a-commit]",
        f"{_ZN_TEST}[ZN1-zip-archive]",
        f"{_IC_TEST}[IC1-restored-package]",
        f"{_IC_TEST}[IP1-restored-path-entry]",
        f"{_FL_TEST}[link-in-removed-output-FL]",
        f"{_FL_TEST}[link-in-removed-output-FLC]",
        f"{_CV_TEST}[CV1-restored-order-A-explain-inside-the-run]",
        f"{_CV_TEST}[CV1-restored-order-B]",
        f"{_PL_TEST}[PL1-a-source-loader-reading-its-file]",
        f"{_PL_TEST}[PL1-own-get-data]",
        f"{_PL_TEST}[PL1-get-data-calling-super]",
        f"{_PL_TEST}[PL1-own-get-code]",
    }
)

# The controls: each row whose run leaves as it stands what its case reads, beside the rows of its
# test that show a defect
_CONTROLS = frozenset(
    {
        f"{_GM_TEST}[GM0-file-present]",
        f"{_GM_TEST}[GP0-package-present]",
        f"{_GM_TEST}[GL0-locked-file-present]",
        f"{_GM_TEST}[GD0-link-target-present]",
        f"{_FI_TEST}[FI0-link-kept]",
        f"{_MW_TEST}[MW0-present]",
        f"{_MW_TEST}[MW0T0-present]",
        f"{_MD_TEST}[MW0D-present]",
        f"{_MD_TEST}[MW0DN-present-under-namespaces]",
        f"{_MF_TEST}[MW0F-link-kept]",
        f"{_WS_TEST}[WS0-namesake-present]",
        f"{_WN_TEST}[WN0-namesake-present]",
        f"{_ENS_TEST}[ENS0-present]",
        f"{_ENS_TEST}[ENSC0-present-commit]",
        f"{_VN_TEST}[VN0-portion-untouched]",
        f"{_ZN_TEST}[ZN0-directory]",
        f"{_ZT_TEST}[ZT0-present]",
        f"{_ZD_TEST}[ZD0-archive-untouched]",
        f"{_PN_TEST}[VN2C-nested-portion-untouched]",
        f"{_PN_TEST}[VN3C-extended-parent-portion-untouched]",
        f"{_PC_TEST}[PI0-init-restored-as-it-stands]",
        f"{_PC_TEST}[PR0-init-kept]",
        f"{_PC_TEST}[PS0-scanned-portion-kept]",
        f"{_ZR_TEST}[ZR0-archive-restored-before]",
        f"{_NB_TEST}[NB0-present]",
        f"{_CF_TEST}[SK1R0-file-present]",
        f"{_CF_TEST}[CV0F-file-present]",
        f"{_IC_TEST}[IC0-package-present]",
        f"{_IC_TEST}[IP0-path-entry-present]",
        f"{_FL_TEST}[kept-FL]",
        f"{_FL_TEST}[kept-FLC]",
        f"{_CV_TEST}[CV1C-present-order-A-explain-inside-the-run]",
        f"{_CV_TEST}[CV1C-present-order-B]",
        f"{_PL_TEST}[PL0-source-to-code-calling-super]",
        f"{_PL_TEST}[PL0-a-bytecode-only-module]",
        f"{_PL_TEST}[PL0-an-extension-module]",
        f"{_PL_TEST}[PL0-beartype-claws-form]",
    }
)

_EDITABLE_START_TEST = (
    "test_an_editable_start_restore_keeps_the_locked_and_held_lookup_combinations"
)
_EDITABLE_START_ROWS = [
    pytest.param(False, True, id="EDL-locked-mapped-file-restored"),
    pytest.param(False, False, id="EDL0-locked-mapped-file-present"),
    pytest.param(True, True, id="EW1-mapped-file-restored"),
    pytest.param(True, False, id="EW0-present"),
]
_EDITABLE_START_CASES = [f"{_EDITABLE_START_TEST}[{param.id}]" for param in _EDITABLE_START_ROWS]

# The cases that run only where the range PIVOT_DIFFERENTIAL_SEEDS names them: no regression row,
# and each value each takes of its test's parameters (``_helper_values``) is another case's of the
# normal test job; for a case that is no control, another case's that is no control either
_SEEDED_ONLY = frozenset(
    {
        f"{_GM_TEST}[GP0-package-present]",
        f"{_GM_TEST}[GL0-locked-file-present]",
        f"{_GM_TEST}[GD0-link-target-present]",
        f"{_MW_TEST}[MW0-present]",
        f"{_MD_TEST}[MW0D-present]",
        f"{_ENS_TEST}[ENS0-present]",
        f"{_PN_TEST}[VN2C-nested-portion-untouched]",
        f"{_PC_TEST}[PR0-init-kept]",
        f"{_PC_TEST}[PS0-scanned-portion-kept]",
        f"{_CF_TEST}[CV0F-file-present]",
        f"{_IC_TEST}[IC0-package-present]",
        f"{_FL_TEST}[kept-FL]",
        f"{_CV_TEST}[CV1C-present-order-A-explain-inside-the-run]",
    }
)

# The full grid: each case, on every prediction of its runs.
_FULL = [*list(_PARTS), *_EDITABLE_START_CASES, *sorted(_SEEDED_ONLY)]

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction.
_SEEDED = helpers.seeded_cases(_FULL, [])


def _helper_taken(test: str, rows: Sequence[ParameterSet]) -> list[ParameterSet]:
    """Each of ``rows``, the params of ``test``, this run takes: each but a case of
    ``_SEEDED_ONLY`` outside the range ``PIVOT_DIFFERENTIAL_SEEDS`` names."""
    return [
        param
        for param in rows
        if f"{test}[{param.id}]" not in _SEEDED_ONLY or f"{test}[{param.id}]" in _SEEDED
    ]


def _helper_values(param: ParameterSet) -> set[str]:
    """Each value the case ``param`` takes of its test's parameters, by the parameter's place: a
    package layout (``_Package``) field by field but its name, which is each row's own."""
    found = set[str]()
    for index, given in enumerate(param.values):
        fields = (
            {f".{field}": value for field, value in given._asdict().items() if field != "name"}
            if isinstance(given, _Package)
            else {"": given}
        )
        found |= {f"{index}{field} {value!r}" for field, value in fields.items()}
    return found


_MODULE_ROWS = [
    pytest.param(_GM, True, id="GM1-restored-file"),
    pytest.param(_GM, False, id="GM0-file-present"),
    pytest.param(_GP, True, id="GP1-restored-package"),
    pytest.param(_GP, False, id="GP0-package-present"),
    pytest.param(_GL, True, id="GL1-locked-restored-file"),
    pytest.param(_GL, False, id="GL0-locked-file-present"),
    pytest.param(_GD, True, id="GD1-dangling-link-restored"),
    pytest.param(_GD, False, id="GD0-link-target-present"),
]


@pytest.mark.parametrize(("form", "missing"), _helper_taken(_GM_TEST, _MODULE_ROWS))
def test_predictions_find_a_body_imported_module_the_start_restores(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    form: _Form,
    missing: bool,
) -> None:
    """Every prediction refuses p/use as the run does once its start restored ``gen_mod``: a
    prediction made before the restore finds the module the restore leaves, a package's
    ``__init__.py`` included, and a link to the restored file that dangles on the disk, and does
    not reuse a cached manifest that named it by name: the disk's fingerprint takes the row, and
    the re-check of that row through the prediction's view finds ``gen_mod`` moved."""
    extra_env = _helper_metrics_env(form)
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        root = _helper_module_project(projects, chosen.directory, form, missing=missing)
        predictions = _helper_predictions(root, chosen, extra_env)
        assert (root / form.tracked).exists() != missing, "a prediction changed the module"
        if form.locked and missing:
            for surface, prediction in predictions.items():
                counted = [line.strip() for line in prediction.stderr.splitlines()]
                for count, what in (
                    (_HIT, "took no hit"),
                    (_MOVED, "re-checked no row in its view"),
                ):
                    assert any(line.startswith(count) for line in counted), (
                        surface,
                        f"the prediction {what}",
                        prediction.stderr,
                    )

        ran = _helper_run(root, chosen.command, extra_env)

        assert _helper_module_intact(root, form), "the run did not restore or keep the module"
        assert ran[_USE].outcome == "cannot_run", ran.events
        assert _REFUSAL in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


def _helper_link_seed(link: str, directory: pathlib.Path) -> None:
    """Old instance p/t@x's output holds note.txt; ``link`` names lib/helpers.py, through which
    ``pipeline.py`` loads ``helpers``; p/s, which calls ``APPLY``, is committed while p/t@x
    stands."""
    root, _ = helpers.git_project(directory)
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "plan.yaml").write_text(yaml.safe_dump({"x": 1}))
    (raw / "seed.txt").write_text("seed\n")
    (root / "lib").mkdir()
    (root / _REAL).write_text(_HELPERS)
    (root / "pipeline.py").write_text(_FI_MAPPED)
    agreement._seed(root)
    assert sorted(os.listdir(root / _INSTANCE)) == ["note.txt"]
    placed = root / link
    placed.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(placed.parent, stat.S_IMODE(placed.parent.stat().st_mode) | stat.S_IRWXU)
    placed.symlink_to(_TARGET)
    assert os.path.realpath(placed) == os.path.realpath(root / _REAL)
    (root / "pipeline.py").write_text(
        _FI_LOADER.replace("LINK_PATH", repr(link)) + _FI_HEADER + _FI_PLAIN
    )
    agreement._seed(root, _S)
    locked = yaml.safe_load((root / ".pivot" / "stages" / f"{_S}.lock").read_text())
    args = [key for key in locked["code_manifest"] if key.startswith("partial:")]
    assert len([key for key in args if key.endswith(".args")]) == 1, locked["code_manifest"]
    assert (root / ".pivot" / "stages" / f"{_OLD}.lock").is_file()
    assert placed.is_symlink()


def _helper_link_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, link: str
) -> pathlib.Path:
    key = "link-removed" if link == _REMOVED_LINK else "link-kept"
    root, _ = projects.git_project(key, lambda base: _helper_link_seed(link, base), directory)
    return root


_LINK_ROWS = [
    pytest.param(_REMOVED_LINK, "run", id="FI1-link-in-removed-output"),
    pytest.param(_KEPT_LINK, "skip", id="FI0-link-kept"),
]


@pytest.mark.parametrize(("link", "outcome"), _LINK_ROWS)
def test_predictions_name_a_function_by_its_file_as_the_start_leaves_its_link(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    link: str,
    outcome: str,
) -> None:
    """Every prediction names ``double`` in p/s's manifest by its file as the run's start leaves
    the link it was loaded through: past a link inside the removed old instance's output, by the
    link's own path, so p/s runs; through a link outside it, by lib/helpers.py, so p/s skips."""
    for chosen in _helper_chosen(request, tmp_path, _LINK_EVERY):
        root = _helper_link_project(projects, chosen.directory, link)
        predictions = _helper_predictions(root, chosen)
        assert (root / link).is_symlink() and (root / _INSTANCE).is_dir(), "a prediction wrote"

        ran = _helper_run(root, chosen.command)

        assert not os.path.lexists(root / _INSTANCE), "the run kept the old instance's output"
        assert os.path.lexists(root / link) == (link == _KEPT_LINK)
        assert (root / _REAL).read_text() == _HELPERS
        assert ran[_S].outcome == outcome, ran.events
        _helper_assert_predictions(predictions, ran, _S)


async def _helper_explain_then_run(
    pipeline: api.PipelineLike, stage: str, *, checkout_missing: bool
) -> dict[str, StageCompleted]:
    """In one engine, as a serving session answers its client: the RPC's explain of ``stage``,
    then a run of every stage."""
    async with engine.Engine(pipeline=pipeline) as eng:
        await agent_rpc.AgentRpcHandler(engine=eng).handle_query("explain", {"stage": stage})
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource(
                stages=None, force=False, reason="test", checkout_missing=checkout_missing
            )
        )
        await eng.run(exit_on_completion=True)
        return await collector.get_results()


def _helper_gm1(projects: helpers.SharedProjects, directory: pathlib.Path) -> pathlib.Path:
    return _helper_module_project(projects, directory, _GM, missing=True)


def _helper_fi1(projects: helpers.SharedProjects, directory: pathlib.Path) -> pathlib.Path:
    return _helper_link_project(projects, directory, _REMOVED_LINK)


@pytest.mark.parametrize(
    ("project", "stage", "checkout_missing"),
    [
        pytest.param(_helper_gm1, _USE, True, id="GM1-restored-module"),
        pytest.param(_helper_fi1, _S, False, id="FI1-removed-link"),
    ],
)
def test_a_session_runs_after_its_prediction_as_a_new_process_runs(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    project: Callable[[helpers.SharedProjects, pathlib.Path], pathlib.Path],
    stage: str,
    checkout_missing: bool,
) -> None:
    """A session that explained ``stage`` and then runs, in one process, decides it as a new
    process's run of the same project does: the fingerprint it computed for the explain, before
    the run's start restored a module or removed a link, is not reused once they did."""
    root = project(projects, tmp_path / "session")
    copy = tmp_path / "fresh"
    helpers.copy_tree(root.parent, copy)
    command = ("repro", "--checkout-missing") if checkout_missing else ("repro",)
    ran = _helper_run(copy / "project", command)

    with agreement._loaded(root) as pipeline:
        results = anyio.run(
            functools.partial(
                _helper_explain_then_run, pipeline, stage, checkout_missing=checkout_missing
            )
        )

    completed = results[stage]
    assert (completed.get("outcome"), completed.get("run_key")) == (
        ran[stage].outcome,
        ran[stage].run_key,
    ), (completed, ran.events)
    assert (completed.get("reason") or "").split("\n", 1)[0] == _helper_reason(ran, stage), (
        completed,
        ran.events,
    )


def _helper_code_manifest(root: pathlib.Path, stage: str) -> dict[str, str] | None:
    """The code manifest of ``stage``'s lock in ``root``; None where it has no lock."""
    path = root / ".pivot" / "stages" / f"{stage}.lock"
    if not path.is_file():
        return None
    return cast("dict[str, str]", yaml.safe_load(path.read_text())["code_manifest"])


def _helper_first(text: str | None) -> str:
    return (text or "").split("\n", 1)[0]


class _Placed(NamedTuple):
    """A module p/use imports in its body, in a tracked directory the start restores: package
    ``gen_pkg/``, of which the body imports ``gen_pkg.sub`` (``IC``), or ``gen/``, an entry of
    ``sys.path`` (``PYTHONPATH=gen``), which holds ``gen_mod.py`` (``IP``)."""

    name: str
    code: str
    directory: str
    files: dict[str, str]
    entry: str | None


_IC = _Placed(
    "ic",
    _USE_CODE.replace("import gen_mod", "import gen_pkg.sub").replace(
        "gen_mod.VALUE", "gen_pkg.sub.VALUE"
    ),
    "gen_pkg",
    {"__init__.py": "PKG = 1\n", "sub.py": _BODY},
    None,
)
_IP = _Placed("ip", _USE_CODE, "gen", {f"{_MODULE}.py": _BODY}, "gen")


def _helper_placed_seed(placed: _Placed, directory: pathlib.Path) -> None:
    """p/use, with no lock, and ``placed``'s directory, tracked and committed."""
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(placed.code)
    (root / placed.directory).mkdir()
    for name, text in placed.files.items():
        (root / placed.directory / name).write_text(text)
    helpers.ok(_helper_pivot(root, "track", placed.directory))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


def _helper_placed_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, placed: _Placed, *, missing: bool
) -> pathlib.Path:
    root, _ = projects.git_project(
        f"placed-{placed.name}", lambda base: _helper_placed_seed(placed, base), directory
    )
    if missing:
        for top, _dirs, _files in os.walk(root / placed.directory):
            os.chmod(top, stat.S_IRWXU)
        shutil.rmtree(root / placed.directory)
    return root


async def _helper_explain_inside_run(
    pipeline: api.PipelineLike, stage: str
) -> tuple[dict[str, Any], dict[str, StageCompleted]]:
    """In one engine: a one-shot run of every stage with ``--checkout-missing``, and, once the
    engine took that run and before its start writes (it waits for each reader of the registry),
    the RPC's explain of ``stage``, which predicts that run through a view of its start's
    restores."""
    async with engine.Engine(pipeline=pipeline) as eng:
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource(stages=None, force=False, reason="test", checkout_missing=True)
        )
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        explained: object = None
        async with anyio.create_task_group() as group, eng.reading_registry():
            group.start_soon(functools.partial(eng.run, exit_on_completion=True))
            with anyio.fail_after(120):
                while not eng.run_prediction().request["checkout_missing"]:
                    await anyio.sleep(0.005)
            explained = await handler.handle_query("explain", {"stage": stage})
        return cast("dict[str, Any]", cast("object", explained)), await collector.get_results()


_PLACED_ROWS = [
    pytest.param(_IC, True, id="IC1-restored-package"),
    pytest.param(_IC, False, id="IC0-package-present"),
    pytest.param(_IP, True, id="IP1-restored-path-entry"),
    pytest.param(_IP, False, id="IP0-path-entry-present"),
]


@pytest.mark.parametrize(("placed", "missing"), _helper_taken(_IC_TEST, _PLACED_ROWS))
def test_an_explain_inside_a_run_leaves_the_import_caches_to_the_run(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, placed: _Placed, missing: bool
) -> None:
    """An explain whose view holds the start's restore of the module's directory, then that run,
    in one process, each decide p/use as a new process's run does, which leaves the same lock:
    the explain finds the module through its view and keeps no finder that misses the directory
    for the run, and the run, once its start restored the directory, finds the module there too,
    though its own lookups before the restore met no directory."""
    root = _helper_placed_project(projects, tmp_path / "session", placed, missing=missing)
    copy = tmp_path / "fresh"
    helpers.copy_tree(root.parent, copy)
    extra_env: dict[str, str | None] = {} if placed.entry is None else {"PYTHONPATH": placed.entry}
    ran = _helper_run(copy / "project", ("repro", "--checkout-missing"), extra_env)
    assert (copy / "project" / placed.directory).is_dir(), ran.events

    with pytest.MonkeyPatch.context() as patch:
        if placed.entry is not None:
            patch.syspath_prepend(str(root / placed.entry))
        with agreement._loaded(root) as pipeline:
            explained, results = anyio.run(_helper_explain_inside_run, pipeline, _USE)

    want = (ran[_USE].outcome, ran[_USE].run_key, _helper_reason(ran, _USE))
    assert (
        explained.get("outcome"),
        explained.get("run_key"),
        _helper_first(explained.get("reason")),
    ) == want, (explained, ran.events)
    completed = results[_USE]
    assert (
        completed.get("outcome"),
        completed.get("run_key"),
        _helper_first(completed.get("reason")),
    ) == want, (completed, ran.events)
    assert (root / placed.directory).is_dir(), "the run did not restore or keep the directory"
    assert _helper_code_manifest(root, _USE) == _helper_code_manifest(copy / "project", _USE)


async def _helper_explain_then_step(
    pipeline: api.PipelineLike, *, commit: bool
) -> tuple[dict[str, dict[str, Any]], agent_rpc.CommitResult | None, dict[str, StageCompleted]]:
    """In one engine: the RPC's explain of p/t and p/s, which predicts a run of every stage
    (whose start removes old instance p/t@x), then the RPC's commit (``commit``), or a one-shot
    run of p/s alone, whose start removes nothing."""
    async with engine.Engine(pipeline=pipeline) as eng:
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        explained = {
            stage: cast(
                "dict[str, Any]",
                cast("object", await handler.handle_query("explain", {"stage": stage})),
            )
            for stage in ("p/t", _S)
        }
        if commit:
            committed = cast("agent_rpc.CommitResult", await handler.handle_query("commit"))
            return explained, committed, {}
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource(stages=[_S], force=False, reason="test", checkout_missing=False)
        )
        await eng.run(exit_on_completion=True)
        return explained, None, await collector.get_results()


def _helper_commit_report(stdout: str) -> dict[str, list[str]]:
    """The stages `pivot commit` names as committed and as failed (``cli.commit._report``)."""
    report: dict[str, list[str]] = {"committed": [], "failed": []}
    current: str | None = None
    for line in stdout.splitlines():
        if line.startswith("Committed "):
            current = "committed"
        elif line.startswith("Failed "):
            current = "failed"
        elif line.startswith("  ") and current is not None:
            report[current].append(line.strip())
        else:
            current = None
    return report


_LENT_ROWS = [
    pytest.param(_REMOVED_LINK, False, id="link-in-removed-output-FL"),
    pytest.param(_REMOVED_LINK, True, id="link-in-removed-output-FLC"),
    pytest.param(_KEPT_LINK, False, id="kept-FL"),
    pytest.param(_KEPT_LINK, True, id="kept-FLC"),
]


@pytest.mark.parametrize(("link", "commit"), _helper_taken(_FL_TEST, _LENT_ROWS))
def test_an_explain_lends_the_next_step_nothing_of_its_view(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, link: str, commit: bool
) -> None:
    """In one process, the explain of p/t and p/s, through a view that removes old instance
    p/t@x with any link inside it, decides them as a new process's run of every stage does; the
    run of p/s alone, or the commit, that follows keeps the link, and decides and locks p/s as
    the same step in a new process does, naming ``double`` by the file the link resolves to."""
    root = _helper_link_project(projects, tmp_path / "session", link)
    fresh_all = tmp_path / "fresh-all"
    fresh_step = tmp_path / "fresh-step"
    helpers.copy_tree(root.parent, fresh_all)
    helpers.copy_tree(root.parent, fresh_step)
    ran_all = _helper_run(fresh_all / "project", ("repro",))
    want: object
    if commit:
        stepped = _helper_pivot(fresh_step / "project", "commit")
        # It fails p/t, whose output no run has made yet; the RPC's commit must fail it too.
        want = _helper_commit_report(stepped.stdout)
    else:
        ran_step = _helper_run(fresh_step / "project", ("repro", _S))
        want = (ran_step[_S].outcome, ran_step[_S].run_key, _helper_reason(ran_step, _S))

    with agreement._loaded(root) as pipeline:
        explained, committed, results = anyio.run(
            functools.partial(_helper_explain_then_step, pipeline, commit=commit)
        )

    for stage, answer in explained.items():
        assert (
            answer.get("outcome"),
            answer.get("run_key"),
            _helper_first(answer.get("reason")),
        ) == (ran_all[stage].outcome, ran_all[stage].run_key, _helper_reason(ran_all, stage)), (
            stage,
            answer,
            ran_all.events,
        )
    if committed is not None:
        got: object = {key: committed[key] for key in ("committed", "failed")}
    else:
        completed = results[_S]
        got = (
            completed.get("outcome"),
            completed.get("run_key"),
            _helper_first(completed.get("reason")),
        )
    assert got == want, (got, want)
    assert (root / link).is_symlink() and (root / _INSTANCE).is_dir(), "the step removed p/t@x"
    assert (root / ".pivot" / "stages" / f"{_OLD}.lock").is_file()
    assert _helper_code_manifest(root, _S) == _helper_code_manifest(fresh_step / "project", _S)


_MW_PKG = "data/p/u/pkg"
_MW_LINK = "gen_pkg"
_MW_REFUSAL = "imports user module 'gen_pkg' in its body, but pipeline discovery did not load it"
_MW_BYNAME = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, stage


class Made(TypedDict):
    pkg: Annotated[dict[str, str], directory]
    note: str


@stage
def t(raw: str) -> str:
T_BODY

@stage
def u(text: str) -> Made:
    return {"pkg": {"__init__.py": "VALUE = 1\\n"}, "note": text.upper()}


@stage
def s(note: str) -> str:
    import gen_pkg

    return note + str(gen_pkg.VALUE)


with Pipeline("p") as pipeline:
    made = u(t(pipeline.input("seed.txt")))
    s(made.note)
"""
_MW_PATH = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def t(raw: str) -> str:
T_BODY

@stage
def u(text: str) -> Annotated[dict[str, str], directory]:
    return {"note.txt": text}


@stage
def s(parts: dict[str, str]) -> str:
    return APPLY(str(len(parts)))


with Pipeline("p") as pipeline:
    s(u(t(pipeline.input("seed.txt"))))
"""
_MW_INSIDE = "data/p/u/helpers.py"
_MW_OUTSIDE = "data/raw/lib/helpers.py"


def _helper_mw_byname(directory: pathlib.Path, *, t_imports: bool, present: bool) -> pathlib.Path:
    """p/t, p/u, p/s, each locked, where p/u writes package ``pkg`` into its directory output,
    which ``gen_pkg``, a link at the project root, names, and p/s imports ``gen_pkg`` in its body;
    p/s committed, and p/t too where it imports ``gen_pkg`` (``t_imports``), while ``pkg`` was
    missing, so each of their manifest-cache rows names ``gen_pkg`` by name, found nowhere.
    ``pkg`` stays missing, for p/u to restore in the run, unless ``present``. Built in place, as
    a locked form of `_helper_module_project` is: a copy at another path takes none of those
    rows."""
    root, _ = helpers.git_project(directory)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    body = "    import gen_pkg\n\n    return raw + str(gen_pkg.VALUE)\n"
    (root / "pipeline.py").write_text(
        _MW_BYNAME.replace("T_BODY\n", body if t_imports else "    return raw\n")
    )
    (root / _MW_PKG).parent.mkdir(parents=True)
    (root / _MW_LINK).symlink_to(_MW_PKG, target_is_directory=True)
    if t_imports:
        (root / "data" / "p" / "t.txt").write_text("seed\n")
        helpers.ok(_helper_pivot(root, "commit", "p/t"))
    helpers.ok(_helper_pivot(root, "repro", "--jsonl", "p/u"))
    assert (root / _MW_PKG / "__init__.py").read_text() == "VALUE = 1\n"
    held = directory / "held-pkg"
    os.rename(root / _MW_PKG, held)
    (root / "data" / "p" / "s.txt").write_text("x")
    helpers.ok(_helper_pivot(root, "commit", _S))
    if present:
        os.rename(held, root / _MW_PKG)
    for stage in ("p/t", "p/u", _S):
        assert (root / ".pivot" / "stages" / f"{stage}.lock").is_file(), stage
    for stage in ("p/t", _S) if t_imports else (_S,):
        assert _helper_names_absent(root, stage, "gen_pkg"), _helper_row_origins(root, stage)
    return root


def _helper_mw_path(directory: pathlib.Path, *, t_applies: bool, link: str) -> None:
    """p/t, p/u, p/s, run once, where ``pipeline.py`` then loads ``helpers`` through ``link`` and
    p/s, and p/t too where it calls ``APPLY`` (``t_applies``), name ``double`` by its file; a
    link inside p/u's directory output makes that output differ from its lock, so p/u restores it
    in the run and removes the link."""
    root, _ = helpers.git_project(directory)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    (root / "lib").mkdir()
    (root / _REAL).write_text(_HELPERS)
    stages = _MW_PATH.replace(
        "T_BODY\n", "    return APPLY(raw)\n" if t_applies else "    return raw\n"
    )
    (root / "pipeline.py").write_text(_FI_LOADER.replace("LINK_PATH", repr(link)) + stages)
    agreement._seed(root)
    placed = root / link
    placed.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(placed.parent, stat.S_IMODE(placed.parent.stat().st_mode) | stat.S_IRWXU)
    placed.symlink_to(_TARGET)
    assert os.path.realpath(placed) == os.path.realpath(root / _REAL)


def _helper_row_origins(root: pathlib.Path, stage: str) -> list[dict[str, object]]:
    """Where each manifest-cache row of ``stage`` recorded each module named by name (``o``)."""
    with state.StateDB(root / ".pivot", readonly=True) as db:
        rows = db.iter_prefix(f"sm:{stage}\0".encode())
    return [cast("dict[str, object]", json.loads(value)["o"]) for _key, value in rows]


def _helper_names_absent(root: pathlib.Path, stage: str, module: str) -> bool:
    """Whether a manifest-cache row of ``stage`` names ``module`` by name, found nowhere."""
    return any(module in row and row[module] is None for row in _helper_row_origins(root, stage))


_MW_BYNAME_ROWS = [
    pytest.param(True, False, id="MW1-named-before-the-restore"),
    pytest.param(True, True, id="MW0-present"),
    pytest.param(False, False, id="MW0T-restored-behind-a-root-link"),
    pytest.param(False, True, id="MW0T0-present"),
]


@pytest.mark.parametrize(("t_imports", "present"), _helper_taken(_MW_TEST, _MW_BYNAME_ROWS))
def test_a_module_a_stage_restores_behind_a_root_link_is_located_after_the_restore(
    tmp_path: pathlib.Path, request: pytest.FixtureRequest, t_imports: bool, present: bool
) -> None:
    """p/s imports ``gen_pkg``, a link at the project root to the package p/u's restore brings
    back after p/t's turn: the run refuses p/s once that restore ran, though p/t named
    ``gen_pkg`` while it was missing earlier in the same run (``MW1``), and every prediction
    refuses it as the run does, resolving the link through its view of p/u's restore. Each
    control keeps the package on the disk, where p/t naming it is refused first."""
    for chosen in _helper_chosen(request, tmp_path, _MW_EVERY):
        root = _helper_mw_byname(chosen.directory, t_imports=t_imports, present=present)
        predictions = _helper_predictions(root, chosen)
        assert os.path.lexists(root / _MW_PKG) == present, "a prediction wrote"

        ran = _helper_run(root, chosen.command)

        _helper_assert_mw(ran, root / _MW_PKG, _MW_REFUSAL, t_imports=t_imports, present=present)
        _helper_assert_predictions(predictions, ran, _S)


def _helper_assert_mw(
    ran: agreement._Ran, restored: pathlib.Path, refusal: str, *, t_imports: bool, present: bool
) -> None:
    """The run of an ``MW`` row by name: p/u's output ``restored`` stands after it; p/t, which
    names the module where ``t_imports``, is refused where the module stood from the start;
    else p/t skips, p/u skips or restores, and p/s is refused with ``refusal``."""
    assert restored.is_dir(), ran.events
    if t_imports and present:
        assert ran["p/t"].outcome == "cannot_run", ran.events
        return
    assert ran["p/t"].outcome == "skip", ran.events
    assert ran["p/u"].outcome == ("skip" if present else "restore"), ran.events
    assert ran[_S].outcome == "cannot_run", ran.events
    assert refusal in _helper_reason(ran, _S), ran.events


_MD_PACKAGE = "data/p/u"
_MD_REFUSAL = (
    "imports user module 'data.p.u.pkg' in its body, but pipeline discovery did not load it"
)
_MD_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def t(raw: str) -> str:
T_BODY

@stage
def u(text: str) -> Annotated[dict[str, str], directory]:
    return {"__init__.py": "", "pkg.py": "VALUE = 1\\n"}


@stage
def v(parts: dict[str, str]) -> str:
    return str(len(parts))


@stage
def s(count: str) -> str:
    import data.p.u.pkg

    return count + str(data.p.u.pkg.VALUE)


with Pipeline("p") as pipeline:
    s(v(u(t(pipeline.input("seed.txt")))))
"""


def _helper_mw_dotted(
    directory: pathlib.Path, *, t_imports: bool, present: bool, packaged: bool = True
) -> pathlib.Path:
    """p/t, p/u, p/v, p/s, each locked, under ``data`` and ``data.p`` (packages the project
    holds where ``packaged``, else namespace packages: directories with no ``__init__.py``),
    where p/u's directory output is package ``data.p.u`` and p/s imports ``data.p.u.pkg`` in its
    body; p/s committed, and p/t too where it imports it (``t_imports``), while ``data/p/u`` was
    missing, so each of their manifest-cache rows names ``data.p.u.pkg`` by name, found nowhere.
    ``data/p/u`` stays missing, for p/u to restore in the run, unless ``present``. Built in place,
    as `_helper_mw_byname` is."""
    root, _ = helpers.git_project(directory)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    (root / "data" / "p").mkdir()
    if packaged:
        (root / "data" / "__init__.py").write_text("")
        (root / "data" / "p" / "__init__.py").write_text("")
    body = "    import data.p.u.pkg\n\n    return raw + str(data.p.u.pkg.VALUE)\n"
    (root / "pipeline.py").write_text(
        _MD_PIPELINE.replace("T_BODY\n", body if t_imports else "    return raw\n")
    )
    if t_imports:
        (root / "data" / "p" / "t.txt").write_text("seed\n")
        helpers.ok(_helper_pivot(root, "commit", "p/t"))
    agreement._seed(root, "p/v")
    assert (root / _MD_PACKAGE / "pkg.py").read_text() == "VALUE = 1\n"
    held = directory / "held-package"
    os.rename(root / _MD_PACKAGE, held)
    (root / "data" / "p" / "s.txt").write_text("x")
    helpers.ok(_helper_pivot(root, "commit", _S))
    if present:
        os.rename(held, root / _MD_PACKAGE)
    for stage in ("p/t", "p/u", "p/v", _S):
        assert (root / ".pivot" / "stages" / f"{stage}.lock").is_file(), stage
    for stage in ("p/t", _S) if t_imports else (_S,):
        assert _helper_names_absent(root, stage, "data.p.u.pkg"), _helper_row_origins(root, stage)
    return root


_MW_DOTTED_ROWS = [
    pytest.param(True, False, True, id="MW1D-named-before-the-restore"),
    pytest.param(True, True, True, id="MW0D-present"),
    pytest.param(False, False, True, id="MW0TD-restored-alone"),
    pytest.param(True, False, False, id="MW1DN-under-unimported-namespaces"),
    pytest.param(False, True, False, id="MW0DN-present-under-namespaces"),
]


@pytest.mark.parametrize(
    ("t_imports", "present", "packaged"), _helper_taken(_MD_TEST, _MW_DOTTED_ROWS)
)
def test_a_dotted_module_a_stage_restores_is_located_after_the_restore(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    t_imports: bool,
    present: bool,
    packaged: bool,
) -> None:
    """p/s imports ``data.p.u.pkg``, in the package p/u's restore brings back after p/t's turn:
    the run refuses p/s once that restore ran, though p/t named the module while it was missing
    earlier in the same run (``MW1D``), as every prediction does through its view of p/u's
    restore, also where ``data`` and ``data.p`` are namespace packages this process never
    imported (``MW1DN``); the controls keep the package on the disk, or have no earlier stage
    name it."""
    for chosen in _helper_chosen(request, tmp_path, _MW_EVERY):
        root = _helper_mw_dotted(
            chosen.directory, t_imports=t_imports, present=present, packaged=packaged
        )
        predictions = _helper_predictions(root, chosen)
        assert os.path.lexists(root / _MD_PACKAGE) == present, "a prediction wrote"

        ran = _helper_run(root, chosen.command)

        _helper_assert_mw(
            ran, root / _MD_PACKAGE, _MD_REFUSAL, t_imports=t_imports, present=present
        )
        _helper_assert_predictions(predictions, ran, _S)


_MW_PATH_ROWS = [
    pytest.param(True, _MW_INSIDE, "run", id="MW1F-resolved-before-the-restore"),
    pytest.param(False, _MW_INSIDE, "run", id="MW0FT-resolved-after-it-alone"),
    pytest.param(True, _MW_OUTSIDE, "skip", id="MW0F-link-kept"),
]


@pytest.mark.parametrize(("t_applies", "link", "outcome"), _MW_PATH_ROWS)
def test_a_function_file_a_stage_restore_unlinks_is_named_by_the_link_after_it(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    t_applies: bool,
    link: str,
    outcome: str,
) -> None:
    """p/s names ``double`` by its file, reached through a link inside p/u's directory output,
    which p/u's restore removes after p/t's turn: the run names it by the link's own path once
    the restore ran, though p/t resolved the link earlier in the same run, and so runs p/s, as
    every prediction does; through a link outside every output, p/s skips."""
    for chosen in _helper_chosen(request, tmp_path, _MW_EVERY):
        root, _ = projects.git_project(
            f"mw-path-{t_applies}-{'inside' if link == _MW_INSIDE else 'outside'}",
            functools.partial(_helper_mw_path, t_applies=t_applies, link=link),
            chosen.directory,
        )
        predictions = _helper_predictions(root, chosen)
        assert (root / link).is_symlink(), "a prediction wrote"

        ran = _helper_run(root, chosen.command)

        assert (root / _REAL).read_text() == _HELPERS
        assert os.path.lexists(root / link) == (link == _MW_OUTSIDE)
        assert ran["p/t"].outcome == "skip", ran.events
        assert ran["p/u"].outcome == ("restore" if link == _MW_INSIDE else "skip"), ran.events
        assert ran[_S].outcome == outcome, ran.events
        _helper_assert_predictions(predictions, ran, _S)


_STARTUP = "startup_mod"
_STARTUP_CODE = """\
import startup_mod

from pivot import Pipeline, stage


@stage
def use() -> str:
    return startup_mod.TAG


with Pipeline("p") as pipeline:
    use()
"""


def _helper_startup_env(directory: pathlib.Path) -> dict[str, str | None]:
    """The environment of every command over a seed of `_helper_startup_seed` in `directory`:
    its ``startup`` directory, holding the ``sitecustomize``, and that directory's
    ``site-packages`` on ``PYTHONPATH``."""
    startup = directory / "startup"
    return {
        "PYTHONPATH": os.pathsep.join(
            [str(startup), str(startup / "site-packages"), os.environ.get("PYTHONPATH", "")]
        )
    }


def _helper_startup_seed(directory: pathlib.Path) -> None:
    """A ``sitecustomize`` that imports ``startup_mod``, library code in a ``site-packages``
    directory outside the project, in every interpreter of `_helper_startup_env`, the program
    that runs Pivot included; p/use reads it by name and has a lock; a namesake
    ``startup_mod.py`` at the project root, tracked. (A user module there would be one no
    recorder saw compile, which no stage could reuse.)"""
    library = directory / "startup" / "site-packages"
    library.mkdir(parents=True)
    (library.parent / "sitecustomize.py").write_text(f"import {_STARTUP}  # noqa: F401\n")
    (library / f"{_STARTUP}.py").write_text('TAG = "startup\\n"\n')
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_STARTUP_CODE)
    (root / f"{_STARTUP}.py").write_text('TAG = "root\\n"\n')
    helpers.ok(_helper_pivot(root, "track", f"{_STARTUP}.py"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))
    helpers.ok(_helper_pivot(root, "repro", extra_env=_helper_startup_env(directory)))
    assert (root / "data" / "p" / "use.txt").read_text() == "startup\n"


_STARTUP_ROWS = [
    pytest.param(True, id="WS1-namesake-restored"),
    pytest.param(False, id="WS0-namesake-present"),
]


@pytest.mark.parametrize("missing", _STARTUP_ROWS)
def test_a_module_every_interpreter_imports_at_startup_is_confirmed_beside_a_restored_namesake(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    """Every prediction decides p/use as the run does where the start restores a root namesake
    of a module every interpreter's startup imports: the confirming interpreter reports the
    startup module, the one this process holds, so neither refuses p/use, which skips."""
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        root, _ = projects.git_project("startup", _helper_startup_seed, chosen.directory)
        env = _helper_startup_env(chosen.directory)
        if missing:
            (root / f"{_STARTUP}.py").unlink()
        predictions = _helper_predictions(root, chosen, env)
        assert (root / f"{_STARTUP}.py").exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command, env)

        assert (root / f"{_STARTUP}.py").read_text() == 'TAG = "root\\n"\n'
        assert ran[_USE].outcome == "skip", ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_YAML_CODE = """\
import yaml

from pivot import Pipeline, stage


@stage
def use() -> str:
    return yaml.safe_dump({"a": 1})


with Pipeline("p") as pipeline:
    use()
"""
_ROOT_YAML = 'def safe_dump(value):\n    return "root"\n'


def _helper_held_namesake_seed(directory: pathlib.Path) -> None:
    """p/use reads library module ``yaml``, which the program that runs Pivot holds and no
    interpreter's startup imports, and has a lock; then a namesake ``yaml.py`` at the project
    root, tracked and committed."""
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_YAML_CODE)
    agreement._seed(root)
    (root / "yaml.py").write_text(_ROOT_YAML)
    helpers.ok(_helper_pivot(root, "track", "yaml.py"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


_HELD_NAMESAKE_ROWS = [
    pytest.param(True, id="WN1-namesake-restored"),
    pytest.param(False, id="WN0-namesake-present"),
]


@pytest.mark.parametrize("missing", _HELD_NAMESAKE_ROWS)
def test_a_held_module_no_startup_imports_is_placed_through_the_view_beside_a_restored_namesake(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    """Every prediction refuses p/use as the run does where the start restores a root namesake of
    a library module this process holds and no interpreter's startup imports: the confirming
    interpreter, which reads the disk before the restore, finds the held module, so the
    prediction takes the place its view gives (the root file), as the run's interpreter finds it
    once the restore ran."""
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        root, _ = projects.git_project(
            "held-namesake", _helper_held_namesake_seed, chosen.directory
        )
        if missing:
            (root / "yaml.py").unlink()
        predictions = _helper_predictions(root, chosen, {})
        assert (root / "yaml.py").exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command)

        assert (root / "yaml.py").read_text() == _ROOT_YAML
        assert ran[_USE].outcome == "cannot_run", ran.events
        assert "in this process, but a worker would import" in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_EDITABLE_HELD_CODE = """\
import gen_mod
from pivot import Pipeline, stage


@stage
def use() -> str:
    return str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    use()
"""


def _helper_editable_startup(directory: pathlib.Path, held: bool) -> dict[str, str | None]:
    """setuptools' editable finder mapping ``gen_mod`` to ``src/gen_mod.py``, outside the
    command's search path. Where ``held``, the Pivot command alone loads a library namesake from
    ``held/site-packages`` before its recorder starts; a worker sees only the mapped file."""
    startup = directory / "startup"
    text = editable_finders.setuptools_site(
        startup / "site-packages", "gen", {_MODULE: "src/gen_mod"}, under_cwd=True
    )
    if held:
        library = directory / "held" / "site-packages" / "gen_mod.py"
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_text("VALUE = 2\n")
        text += (
            "import importlib.util\nimport os\nimport sys\n\n"
            + "if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == 'pivot':\n"
            + f"    _spec = importlib.util.spec_from_file_location({_MODULE!r}, {str(library)!r})\n"
            + "    _held = importlib.util.module_from_spec(_spec)\n"
            + "    _spec.loader.exec_module(_held)\n"
            + f"    sys.modules[{_MODULE!r}] = _held\n"
        )
    (startup / "sitecustomize.py").write_text(text)
    return {
        "PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _helper_editable_start_seed(held: bool, directory: pathlib.Path) -> None:
    """A tracked mapped file, and p/use reading it by name where ``held``; else importing it
    in its body, committed before the mapped file exists so its lock and manifest-cache row
    record that absent lookup."""
    env = _helper_editable_startup(directory, held)
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_EDITABLE_HELD_CODE if held else _USE_CODE)
    if not held:
        output = root / "data" / "p" / "use.txt"
        output.parent.mkdir(parents=True)
        output.write_text("1")
        helpers.ok(_helper_pivot(root, "commit", _USE, extra_env=env))
        assert _helper_names_absent(root, _USE, _MODULE)
    mapped = root / "src" / "gen_mod.py"
    mapped.parent.mkdir()
    mapped.write_text(_BODY)
    helpers.ok(_helper_pivot(root, "track", "src/gen_mod.py", extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


@pytest.mark.parametrize(
    ("held", "missing"),
    [param for param in _EDITABLE_START_ROWS if f"{_EDITABLE_START_TEST}[{param.id}]" in _SEEDED],
)
def test_an_editable_start_restore_keeps_the_locked_and_held_lookup_combinations(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    held: bool,
    missing: bool,
) -> None:
    """The seeded full products retain the start restore of a mapped file behind an existing
    lock/cache row (EDL), and beside a held library module (EW), with their file-present
    controls. Each reads the dry run and explain of all three checkout families. The locked
    layout is built in place: copying its source to another path would miss its manifest row."""
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        if held:
            root, _ = projects.git_project(
                "editable-start-held",
                functools.partial(_helper_editable_start_seed, True),
                chosen.directory,
            )
        else:
            _helper_editable_start_seed(False, chosen.directory)
            root = chosen.directory / "project"
        env = _helper_editable_startup(chosen.directory, held)
        if missing:
            (root / "src" / "gen_mod.py").unlink()
        _helper_compile_libraries(chosen.directory)
        _helper_past_change_margin()
        predictions = _helper_predictions(root, chosen, env)
        assert (root / "src" / "gen_mod.py").exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command, env)

        assert (root / "src" / "gen_mod.py").read_text() == _BODY
        assert ran[_USE].outcome == "cannot_run", ran.events
        refusal = "in this process, but a worker would import" if held else _REFUSAL
        assert refusal in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_ENS_FILE = "nsroot/ns_impl/sub/mod.py"
_ENS_REFUSAL = (
    "imports user module 'gen_ns.sub.mod' in its body, but pipeline discovery did not load it"
)
_ENS_CODE = """\
from pivot import Pipeline, stage


@stage
def use() -> str:
    import gen_ns.sub.mod

    return str(gen_ns.sub.mod.VALUE)


with Pipeline("p") as pipeline:
    use()
"""


def _helper_ens_startup(directory: pathlib.Path) -> dict[str, str | None]:
    """setuptools' editable finder for a namespace layout, in a site directory a ``sitecustomize``
    in ``directory``'s ``startup`` directory adds: ``gen_ns`` mapped to ``nsroot/ns_impl``, both
    ``gen_ns`` and ``gen_ns.sub`` named as namespaces, its table under each command's working
    directory, the project root, so a copy finds the copy's files. The environment of every
    command: that ``startup`` directory on ``PYTHONPATH``."""
    startup = directory / "startup"
    customize = editable_finders.setuptools_site(
        startup / "site-packages",
        "gen",
        {"gen_ns": "nsroot/ns_impl"},
        {"gen_ns": [], "gen_ns.sub": []},
        under_cwd=True,
    )
    (startup / "sitecustomize.py").write_text(customize)
    return {"PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")])}


def _helper_ens_seed(directory: pathlib.Path) -> None:
    """p/use, which imports ``gen_ns.sub.mod`` in its body, where the finder of
    `_helper_ens_startup` alone reaches it: ``nsroot/ns_impl`` has no ``__init__`` at either
    level, so the finder's namespace hook takes its placeholder entry of ``sys.path``. ``mod.py``
    tracked and committed."""
    env = _helper_ens_startup(directory)
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_ENS_CODE)
    (root / _ENS_FILE).parent.mkdir(parents=True)
    (root / _ENS_FILE).write_text(_BODY)
    helpers.ok(_helper_pivot(root, "track", _ENS_FILE, extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


def _helper_ens_project(
    projects: helpers.SharedProjects, directory: pathlib.Path, *, missing: bool, seeded: bool
) -> tuple[pathlib.Path, dict[str, str | None]]:
    """A copy of `_helper_ens_seed`'s project in ``directory``, with its own
    `_helper_ens_startup`, ``mod.py`` deleted where ``missing``; where ``seeded``, p/use committed
    by hand after that: while the file is absent its lock and its manifest-cache row name
    ``gen_ns.sub.mod`` by name with no origin; while it stands the commit refuses the body import
    as the run does, and writes no lock. The project and the environment each command runs
    with."""
    root, _ = projects.git_project("namespace-finder", _helper_ens_seed, directory)
    env = _helper_ens_startup(directory)
    if missing:
        (root / _ENS_FILE).unlink()
    if seeded:
        output = root / "data" / "p" / "use.txt"
        output.parent.mkdir(parents=True)
        output.write_text("1")
        committed = _helper_pivot(root, "commit", _USE, extra_env=env)
        if missing:
            helpers.ok(committed)
            assert _helper_names_absent(root, _USE, "gen_ns.sub.mod")
        else:
            report = _helper_commit_report(committed.stdout)
            assert report == {"committed": [], "failed": [_USE]}, committed
            assert _ENS_REFUSAL in committed.stderr, committed.stderr
            assert not (root / ".pivot" / "stages" / f"{_USE}.lock").exists()
    return root, env


_ENS_ROWS = [
    pytest.param(True, False, ("dry_run", "explain"), id="ENS1-restored"),
    pytest.param(True, False, ("explain", "dry_run"), id="ENSX-restored-explain-first"),
    pytest.param(True, False, ("dry_run",), id="ENSD-restored-dry-run-only"),
    pytest.param(True, True, ("dry_run", "explain"), id="ENSC-restored-behind-a-commit"),
    pytest.param(False, False, ("dry_run", "explain"), id="ENS0-present"),
    pytest.param(False, True, ("dry_run", "explain"), id="ENSC0-present-commit"),
]


@pytest.mark.parametrize(("missing", "seeded", "order"), _helper_taken(_ENS_TEST, _ENS_ROWS))
def test_a_module_under_setuptools_namespaces_is_refused_after_any_earlier_command(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
    seeded: bool,
    order: tuple[str, ...],
) -> None:
    """Every prediction refuses p/use as the run does, whichever commands ran before it in the
    same project: a manifest-cache row an earlier command left, which recorded that no user
    module ``gen_ns.sub.mod`` stood while its file was absent, is taken again only where that
    lookup, asked again, still finds none, so the run, after its start restored the file, and
    each prediction through its view refuse the body import."""
    for chosen in _helper_chosen(request, tmp_path, _every(_FAMILIES, kinds=order)):
        root, env = _helper_ens_project(projects, chosen.directory, missing=missing, seeded=seeded)
        predictions = _helper_predictions(root, chosen, env)
        assert (root / _ENS_FILE).exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command, env)

        assert (root / _ENS_FILE).read_text() == _BODY
        assert ran[_USE].outcome == "cannot_run", ran.events
        assert _ENS_REFUSAL in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_NO_DIRECTORY = "but a worker would import a namespace package in no directory"


def _helper_hold_startup(directory: pathlib.Path, held: str) -> None:
    """A ``sitecustomize`` in ``directory``'s ``hold`` directory that imports module ``held`` at
    startup in a process the ``pivot`` command started and in no other, neither the interpreter
    that confirms a worker's imports nor a worker: as a program that imported a module before it
    ran Pivot holds it while its workers do not."""
    startup = directory / "hold"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        "import os\nimport sys\n\n"
        + "if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == 'pivot':\n"
        + f"    import {held}  # noqa: F401\n"
    )


def _helper_hold_env(directory: pathlib.Path, entries: list[pathlib.Path]) -> dict[str, str | None]:
    """The environment of every command over a project in ``directory`` with a
    `_helper_hold_startup`: its ``hold`` directory, then ``entries``, on ``PYTHONPATH``; and no
    bytecode written. A held package can lie in an output that a stage loads file by file, and a
    bytecode file written during one command would change after the next command started, so
    Pivot could trust the held module in one command and not in another."""
    return {
        "PYTHONPATH": os.pathsep.join(
            [str(directory / "hold"), *map(str, entries), os.environ.get("PYTHONPATH", "")]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _helper_compile_libraries(directory: pathlib.Path) -> None:
    """Give copied library packages checked-hash bytecode before their source-trust wait.
    Outputs stay bytecode-free because p/use loads their files as text."""
    for name in ("liba", "libb", "held"):
        for source in (directory / name).rglob("*.py"):
            py_compile.compile(
                str(source),
                doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
            )


def _helper_past_change_margin() -> None:
    """Wait until each file written or copied before this call is older, as each later command
    reads its own start, than the margin within which Pivot cannot trust a module the program
    imported before Pivot's recorder from that file (`loaded_source._CHANGE_TIME_SLACK_NS`, with
    more than the clock tick that reading may lose): a command started at once would rerun a stage
    that uses such a module, which a run started later in the same test reuses."""
    time.sleep((loaded_source._CHANGE_TIME_SLACK_NS + 100_000_000) / 1e9)


_VN_CODE = """\
from typing import Annotated

import vrns.x
from pivot import Pipeline, directory, stage


@stage
def mk() -> Annotated[dict[str, str], directory]:
    return {"other.txt": "o"}


@stage
def use(parts: dict[str, str]) -> str:
    return vrns.x.f() + str(len(parts))


with Pipeline("p") as pipeline:
    use(mk())
"""


def _helper_held_namespace_entries(directory: pathlib.Path, in_output: bool) -> list[pathlib.Path]:
    """The directories of ``vrns``'s portions in a seed of `_helper_held_namespace_seed` in
    ``directory``: ``liba``, and p/mk's output where ``in_output``, else ``libb``."""
    second = directory / "project" / "data" / "p" / "mk" if in_output else directory / "libb"
    return [directory / "liba", second]


def _helper_held_namespace_seed(in_output: bool, directory: pathlib.Path) -> None:
    """Namespace package ``vrns``, with a portion in ``liba`` and, unless ``in_output``, one in
    ``libb`` (`_helper_held_namespace_entries`), which the program that runs Pivot holds
    (`_helper_hold_startup`); p/use covers it, and p/mk and p/use ran."""
    root, _ = helpers.git_project(directory)
    liba, second = _helper_held_namespace_entries(directory, in_output)
    (liba / "vrns").mkdir(parents=True)
    (liba / "vrns" / "x.py").write_text("def f():\n    return 'x'\n")
    if not in_output:
        (second / "vrns").mkdir(parents=True)
        (second / "vrns" / "bmod.py").write_text("VALUE = 1\n")
    _helper_hold_startup(directory, "vrns")
    (root / "pipeline.py").write_text(_VN_CODE)
    env = _helper_hold_env(directory, [liba, second])
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))


_HELD_NAMESPACE_ROWS = [
    pytest.param(True, id="VN1-portion-in-a-restored-output"),
    pytest.param(False, id="VN0-portion-untouched"),
]


@pytest.mark.parametrize("in_output", _HELD_NAMESPACE_ROWS)
def test_a_held_namespace_package_is_compared_by_the_portions_the_run_computes(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    in_output: bool,
) -> None:
    """The program that runs Pivot holds namespace package ``vrns`` with portions in ``liba``
    and in a second directory, and p/use covers it. Where that directory is p/mk's output,
    which the run restores before p/use, so the restore removes the portion, every prediction
    compares the worker's place with the portions the run computes again after that write, as
    the run does, and none refuses p/use; where the restore touches no portion, the same."""
    for chosen in _helper_chosen(request, tmp_path, _HELD_EVERY):
        root, _ = projects.git_project(
            f"held-namespace-{in_output}",
            functools.partial(_helper_held_namespace_seed, in_output),
            chosen.directory,
        )
        entries = _helper_held_namespace_entries(chosen.directory, in_output)
        env = _helper_hold_env(chosen.directory, entries)
        if in_output:
            (entries[1] / "vrns").mkdir()
            (entries[1] / "vrns" / "bmod.py").write_text("VALUE = 1\n")
        else:
            other = root / "data" / "p" / "mk" / "other.txt"
            other.unlink()
            other.write_text("edited")
        predictions = _helper_predictions(root, chosen, env)

        ran = _helper_run(root, chosen.command, env)

        assert not (root / "data" / "p" / "mk" / "vrns").exists()
        assert (root / "data" / "p" / "mk" / "other.txt").read_text() == "o"
        assert ran[_USE].outcome == "skip", ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_WORKER_REFUSAL = "a worker would import"
_PKGUTIL_INIT = "import pkgutil\n\n__path__ = pkgutil.extend_path(__path__, __name__)\n"
_X_CODE = "def f():\n    return 'x'\n"
_PARENT_CODE = """\
from typing import Annotated

import MODULE
from pivot import Pipeline, directory, stage


@stage
def mk() -> Annotated[dict[str, str], directory]:
    return OUTPUT


@stage
def use(parts: dict[str, str]) -> str:
    return MODULE.f() + str(len(parts))


with Pipeline("p") as pipeline:
    use(mk())
"""


class _Parent(NamedTuple):
    """A namespace package the program that runs Pivot holds inside a parent package: the
    module p/use's function comes from, the name held, and its parts under each portion's
    directory; whether the parent is a regular package whose `__init__` extends its `__path__`
    (`pkgutil.extend_path`), else a namespace package too."""

    name: str
    module: str
    held: str
    parts: tuple[str, ...]
    extended: bool


_NESTED = _Parent("nested", "ns.sub.x", "ns.sub", ("ns", "sub"), extended=False)
_EXTENDED = _Parent("extended", "pp.ns.x", "pp.ns", ("pp", "ns"), extended=True)


def _helper_parent_portion(parent: _Parent, holder: pathlib.Path) -> None:
    """The second portion of `parent`'s held package, in `holder`: a module beside the held one,
    and an `__init__` that extends its parent's path where the parent is a regular package."""
    (holder.joinpath(*parent.parts)).mkdir(parents=True)
    (holder.joinpath(*parent.parts) / "bmod.py").write_text("VALUE = 1\n")
    if parent.extended:
        (holder / parent.parts[0] / "__init__.py").write_text(_PKGUTIL_INIT)


def _helper_parent_seed(parent: _Parent, in_output: bool, directory: pathlib.Path) -> None:
    """`parent`'s held package with a portion in ``liba`` and a second place for one
    (`_helper_held_namespace_entries`: p/mk's output, or ``libb``), which the program that runs
    Pivot holds (`_helper_hold_startup`); p/use calls its module, and p/mk and p/use ran."""
    root, _ = helpers.git_project(directory)
    liba, second = _helper_held_namespace_entries(directory, in_output)
    liba.joinpath(*parent.parts).mkdir(parents=True)
    (liba.joinpath(*parent.parts) / "x.py").write_text(_X_CODE)
    if parent.extended:
        (liba / parent.parts[0] / "__init__.py").write_text(_PKGUTIL_INIT)
    _helper_hold_startup(directory, parent.held)
    code = _PARENT_CODE.replace("MODULE", parent.module)
    (root / "pipeline.py").write_text(code.replace("OUTPUT", repr({"other.txt": "o"})))
    env = _helper_hold_env(directory, [liba, second])
    _helper_compile_libraries(directory)
    _helper_past_change_margin()
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))


_PARENT_ROWS = [
    pytest.param(_NESTED, True, id="VN2-nested-portion-in-a-restored-output"),
    pytest.param(_NESTED, False, id="VN2C-nested-portion-untouched"),
    pytest.param(_EXTENDED, True, id="VN3-extended-parent-portion-in-a-restored-output"),
    pytest.param(_EXTENDED, False, id="VN3C-extended-parent-portion-untouched"),
]


@pytest.mark.parametrize(("parent", "in_output"), _helper_taken(_PN_TEST, _PARENT_ROWS))
def test_a_held_namespace_package_is_compared_over_its_parents_path_as_the_run_reads_it(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    parent: _Parent,
    in_output: bool,
) -> None:
    """The program that runs Pivot holds a namespace package inside a parent package, with
    portions in ``liba`` and in a second directory, added once p/use ran: ``ns.sub`` inside
    namespace package ``ns``, or ``pp.ns`` inside regular package ``pp``, whose `__init__` in
    each directory extends its `__path__` (`pkgutil.extend_path`) past its spec's. Where the
    second directory is p/mk's output, which the run restores before p/use, so the restore
    removes the second portion, every prediction compares the worker's place with the portions
    the run computes again over the parent's path as that restore leaves it (VN2, VN3); where
    the restore touches no portion, the held package keeps both, and a worker, importing ``pp``
    as its `__init__` extends it, imports both too (VN2C, VN3C). No prediction or run refuses
    p/use."""
    for chosen in _helper_chosen(request, tmp_path, _HELD_EVERY):
        root, _ = projects.git_project(
            f"parent-namespace-{parent.name}-{in_output}",
            functools.partial(_helper_parent_seed, parent, in_output),
            chosen.directory,
        )
        entries = _helper_held_namespace_entries(chosen.directory, in_output)
        env = _helper_hold_env(chosen.directory, entries)
        _helper_parent_portion(parent, entries[1])
        if not in_output:
            other = root / "data" / "p" / "mk" / "other.txt"
            other.unlink()
            other.write_text("edited")
        _helper_compile_libraries(chosen.directory)
        _helper_past_change_margin()
        predictions = _helper_predictions(root, chosen, env)

        ran = _helper_run(root, chosen.command, env)

        assert not (root / "data" / "p" / "mk" / parent.parts[0]).exists()
        assert (root / "data" / "p" / "mk" / "other.txt").read_text() == "o"
        assert ran[_USE].outcome != "cannot_run", ran.events
        assert _WORKER_REFUSAL not in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


class _Package(NamedTuple):
    """A layout of regular package ``pp`` whose namespace package ``pp.ns`` the program that
    runs Pivot holds (`_helper_package_project`): the directories on ``PYTHONPATH``, in order,
    among ``liba``, ``libb`` and ``mk`` (p/mk's output); the files of ``liba`` and ``libb``; p/mk's
    output; what changes once p/mk and p/use ran, each file of the project by relpath (`None`
    deletes p/mk's output); and whether the run refuses p/use."""

    name: str
    entries: tuple[str, ...]
    libraries: dict[str, str]
    output: dict[str, str]
    edits: dict[str, str | None]
    refused: bool


_OUTPUT_DIR = "data/p/mk"
_PACKAGE_ROWS = [
    pytest.param(
        _Package(
            "init-restored",
            ("mk", "libb"),
            {"libb/pp/ns/x.py": _X_CODE},
            {
                "other.txt": "o",
                "pp/__init__.py": "",
                "pp/ns/m.py": "M = 1\n",
                "pp/ns/x.py": _X_CODE,
            },
            {f"{_OUTPUT_DIR}/pp/__init__.py": _PKGUTIL_INIT},
            refused=True,
        ),
        id="PI1-init-restored-with-other-bytes",
    ),
    pytest.param(
        _Package(
            "init-kept",
            ("mk", "libb"),
            {"libb/pp/ns/x.py": _X_CODE},
            {"other.txt": "o", "pp/__init__.py": _PKGUTIL_INIT, "pp/ns/m.py": "M = 1\n"},
            {f"{_OUTPUT_DIR}/other.txt": "edited"},
            refused=False,
        ),
        id="PI0-init-restored-as-it-stands",
    ),
    pytest.param(
        _Package(
            "init-removed",
            ("mk", "libb"),
            {"libb/pp/__init__.py": "", "libb/pp/ns/x.py": _X_CODE},
            {"other.txt": "o", "pp/ns/m.py": "M = 1\n"},
            {f"{_OUTPUT_DIR}/pp/__init__.py": _PKGUTIL_INIT},
            refused=True,
        ),
        id="PR1-init-removed",
    ),
    pytest.param(
        _Package(
            "init-present",
            ("mk", "libb"),
            {"libb/pp/__init__.py": "", "libb/pp/ns/x.py": _X_CODE},
            {"other.txt": "o", "pp/__init__.py": _PKGUTIL_INIT, "pp/ns/m.py": "M = 1\n"},
            {f"{_OUTPUT_DIR}/other.txt": "edited"},
            refused=False,
        ),
        id="PR0-init-kept",
    ),
    pytest.param(
        _Package(
            "scanned-restored",
            ("liba", "libb", "mk"),
            {
                "liba/pp/__init__.py": _PKGUTIL_INIT,
                "liba/pp/ns/x.py": _X_CODE,
                "libb/pp/ns/bmod.py": "B = 1\n",
            },
            {"other.txt": "o", "pp/ns/m.py": "M = 1\n"},
            {_OUTPUT_DIR: None},
            refused=True,
        ),
        id="PS1-scanned-portion-restored",
    ),
    pytest.param(
        _Package(
            "scanned-kept",
            ("liba", "libb", "mk"),
            {
                "liba/pp/__init__.py": _PKGUTIL_INIT,
                "liba/pp/ns/x.py": _X_CODE,
                "libb/pp/ns/bmod.py": "B = 1\n",
            },
            {"other.txt": "o", "pp/ns/m.py": "M = 1\n"},
            {f"{_OUTPUT_DIR}/other.txt": "edited"},
            refused=False,
        ),
        id="PS0-scanned-portion-kept",
    ),
]


def _helper_package_places(directory: pathlib.Path) -> dict[str, pathlib.Path]:
    """The directories a seed of `_helper_package_seed` in ``directory`` holds, by the name its
    package's entries give them."""
    return {
        "liba": directory / "liba",
        "libb": directory / "libb",
        "mk": directory / "project" / _OUTPUT_DIR,
    }


def _helper_package_env(package: _Package, directory: pathlib.Path) -> dict[str, str | None]:
    """The environment of every command over a seed of `_helper_package_seed` in ``directory``:
    `_helper_hold_env` with `package`'s directories."""
    places = _helper_package_places(directory)
    return _helper_hold_env(directory, [places[entry] for entry in package.entries])


def _helper_package_seed(package: _Package, directory: pathlib.Path) -> None:
    """`package`'s libraries and p/mk's output, ``pp.ns`` held by the program that runs Pivot
    (`_helper_hold_startup`), p/use calling ``pp.ns.x``: p/mk ran, then p/use, in a process that
    started with p/mk's output standing, as each later command starts."""
    root, _ = helpers.git_project(directory)
    for relpath, text in package.libraries.items():
        (directory / relpath).parent.mkdir(parents=True, exist_ok=True)
        (directory / relpath).write_text(text)
    _helper_hold_startup(directory, "pp.ns")
    code = _PARENT_CODE.replace("MODULE", "pp.ns.x").replace("OUTPUT", repr(package.output))
    (root / "pipeline.py").write_text(code)
    env = _helper_package_env(package, directory)
    helpers.ok(_helper_pivot(root, "repro", "p/mk", extra_env=env))
    _helper_compile_libraries(directory)
    _helper_past_change_margin()
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))


@pytest.mark.parametrize("package", _helper_taken(_PC_TEST, _PACKAGE_ROWS))
def test_a_package_above_a_held_namespace_package_is_read_as_the_run_leaves_it(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    package: _Package,
) -> None:
    """The program that runs Pivot holds namespace package ``pp.ns`` inside regular package
    ``pp``, and the run's restore of p/mk's output before p/use changes ``pp``, so a worker's
    import of ``pp``, its `__init__` run, gives another `__path__` than the one the program
    holds, and the run's confirming interpreter, importing ``pp`` from the disk after the restore,
    refuses p/use. The restore leaves ``pp``'s `__init__` in that output with other bytes, a plain
    one in place of one that extends its `__path__` (PI1); or deletes it, so the plain ``pp`` of
    ``libb`` is the one a worker imports (PR1); or writes a ``pp`` directory that `__init__`'s
    `pkgutil.extend_path` scans (PS1). Each prediction's confirming interpreter, importing from
    the disk before the restore, would find the held `__path__`: so it is given the `__init__` as
    the restore leaves it (PI1, PR1), or the prediction reads extend_path's directories through
    its view (PS1), and refuses as the run does. In each control the restore leaves ``pp`` as it
    stands, and nothing refuses."""
    for chosen in _helper_chosen(request, tmp_path, _HELD_EVERY):
        root, _ = projects.git_project(
            f"package-change-{package.name}",
            functools.partial(_helper_package_seed, package),
            chosen.directory,
        )
        env = _helper_package_env(package, chosen.directory)
        for relpath, text in package.edits.items():
            if text is None:
                shutil.rmtree(root / relpath)
                continue
            (root / relpath).unlink(missing_ok=True)
            (root / relpath).write_text(text)
        _helper_compile_libraries(chosen.directory)
        _helper_past_change_margin()
        predictions = _helper_predictions(root, chosen, env)

        ran = _helper_run(root, chosen.command, env)

        for relpath, text in package.output.items():
            assert (root / _OUTPUT_DIR / relpath).read_text() == text
        if package.refused:
            assert ran[_USE].outcome == "cannot_run", ran.events
            assert _WORKER_REFUSAL in _helper_reason(ran, _USE), ran.events
        else:
            assert ran[_USE].outcome != "cannot_run", ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_PI1 = cast("_Package", _PACKAGE_ROWS[0].values[0])
_PI0 = cast("_Package", _PACKAGE_ROWS[1].values[0])
# What `pp`'s `__init__` imports from libb beside extending its path, by what libb holds
_LIBB_IMPORTS = {"": "", "bytecode": "import vr_bc\n", "extension": "import _xxhash\n"}
_LOADER_PACKAGE_ROWS = [
    pytest.param("Opening", _PI1, "", "get_data", id="PL1-a-source-loader-reading-its-file"),
    pytest.param("OwnData", _PI1, "", "get_data", id="PL1-own-get-data"),
    pytest.param("SuperData", _PI1, "", "get_data", id="PL1-get-data-calling-super"),
    pytest.param("OwnCode", _PI1, "", "get_code", id="PL1-own-get-code"),
    pytest.param("Beartype", _PI0, "", None, id="PL0-beartype-claws-form"),
    pytest.param("Transforming", _PI1, "", None, id="PL1-source-to-code-calling-super"),
    pytest.param("Transforming", _PI0, "", None, id="PL0-source-to-code-calling-super"),
    pytest.param("SourceFileLoader", _PI0, "bytecode", None, id="PL0-a-bytecode-only-module"),
    pytest.param("SourceFileLoader", _PI0, "extension", None, id="PL0-an-extension-module"),
]
# Each prediction of a loader row's runs: those of a held package's rows, and `pivot status`
_LOADER_PACKAGE_EVERY = (*_HELD_EVERY, "plain:status")


def _helper_loader_package(package: _Package, extra: str) -> _Package:
    """`package` with `pp`'s `__init__` in p/mk's output importing what libb holds (``extra``)."""
    output = dict(package.output)
    edits = dict(package.edits)
    for held in (output, edits):
        for relpath, text in held.items():
            if relpath.endswith("pp/__init__.py") and text is not None:
                held[relpath] = text + _LIBB_IMPORTS[extra]
    return package._replace(name=f"{package.name}-{extra or 'plain'}", output=output, edits=edits)


def _helper_loader_package_seed(package: _Package, extra: str, directory: pathlib.Path) -> None:
    """`_helper_package_seed`, libb also holding the bytecode-only module vr_bc (``bytecode``)
    or a copy of xxhash's extension module `_xxhash` (``extension``)."""
    libb = directory / "libb"
    libb.mkdir()
    if extra == "bytecode":
        source = directory / "vr_bc.py"
        source.write_text("VALUE = 1\n")
        py_compile.compile(str(source), cfile=str(libb / "vr_bc.pyc"), doraise=True)
        source.unlink()
    elif extra == "extension":
        found = importlib.util.find_spec("xxhash._xxhash")
        assert found is not None and found.origin is not None
        shutil.copyfile(found.origin, libb / os.path.basename(found.origin))
    _helper_package_seed(package, directory)


@pytest.mark.parametrize(("loader", "layout", "extra", "bypassed"), _LOADER_PACKAGE_ROWS)
def test_a_package_a_loader_of_a_hook_runs_is_placed_by_each_prediction_as_by_the_run(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    loader: str,
    layout: _Package,
    extra: str,
    bypassed: str | None,
) -> None:
    """The layouts of PI1 and PI0, where every interpreter but the program that runs Pivot, which
    held ``pp.ns`` before, loads the `.py` files of p/mk's output and libb with a loader of a
    path hook's table (`tests.test_restored_load._LOADERS`). Where the loader's class takes
    `get_data` from elsewhere than Python's own file loaders, even through `super()`, the
    interpreter that confirms where a worker imports ``pp.ns`` reports ``pp`` unmodelled, the run's
    as each prediction's, whatever the loader read: each places ``pp.ns`` with its own lookup and
    refuses p/use, naming the loader. Under a loader whose `source_to_code` calls `super()`, and
    beside a bytecode-only module or an extension module that Python's own loaders of that table
    load, each prediction's interpreter runs the `__init__` the restore leaves, as the run's
    does: PI1's run refuses p/use, PI0's does not."""
    package = _helper_loader_package(layout, extra)
    for chosen in _helper_chosen(request, tmp_path, _LOADER_PACKAGE_EVERY):
        root, _ = projects.git_project(
            f"loader-package-{package.name}",
            functools.partial(_helper_loader_package_seed, package, extra),
            chosen.directory,
        )
        hold = chosen.directory / "hold"
        (hold / "vr_loaders.py").write_text(restored_rows._LOADERS)
        places = _helper_package_places(chosen.directory)
        taken = (str(places["mk"]), str(places["libb"]))
        with (hold / "sitecustomize.py").open("a") as startup:
            startup.write(restored_rows._LOADER_HOOK.format(taken=taken, loader=loader))
        env = _helper_package_env(package, chosen.directory)
        for relpath, text in package.edits.items():
            assert text is not None
            (root / relpath).unlink(missing_ok=True)
            (root / relpath).write_text(text)
        _helper_compile_libraries(chosen.directory)
        _helper_past_change_margin()
        predictions = _helper_predictions(root, chosen, env)

        ran = _helper_run(root, chosen.command, env)

        for relpath, text in package.output.items():
            assert (root / _OUTPUT_DIR / relpath).read_text() == text
        if layout.refused:
            assert ran[_USE].outcome == "cannot_run", ran.events
            assert _WORKER_REFUSAL in _helper_reason(ran, _USE), ran.events
        else:
            assert ran[_USE].outcome != "cannot_run", ran.events
        reason = _helper_reason(ran, _USE)
        if bypassed is None:
            assert "loads through vr_loaders" not in reason, ran.events
        else:
            why = restored_rows._helper_unmodelled("pp", loader, bypassed)
            assert why.removeprefix("module 'pp' ") in reason, ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_ZN_CODE = """\
import zns.inner.deep
import zns.mod
from pivot import Pipeline, stage


@stage
def cov() -> str:
    return zns.mod.f()


@stage
def byname() -> str:
    import zns.mod

    return zns.mod.f()


@stage
def deep() -> str:
    import zns.inner.deep

    return zns.inner.deep.g()


with Pipeline("p") as pipeline:
    cov()
    byname()
    deep()
"""
_ZN_FILES = {
    "zns/mod.py": "def f():\n    return 'f'\n",
    "zns/inner/deep.py": "def g():\n    return 'g'\n",
}


def _helper_zip_namespace_library(directory: pathlib.Path, zipped: bool) -> pathlib.Path:
    """Where ``zns``'s portion lies in a seed of `_helper_zip_namespace_seed` in ``directory``:
    the zip archive ``lib.zip`` where ``zipped``, else the directory ``libdir``."""
    return directory / ("lib.zip" if zipped else "libdir")


def _helper_zip_namespace_seed(zipped: bool, directory: pathlib.Path) -> None:
    """Namespace package ``zns``, its portion in `_helper_zip_namespace_library`, which the
    program that runs Pivot holds (`_helper_hold_startup`); p/cov, p/byname and p/deep use it."""
    root, _ = helpers.git_project(directory)
    library = _helper_zip_namespace_library(directory, zipped)
    if zipped:
        with zipfile.ZipFile(library, "w") as archive:
            for name in ("zns/", "zns/inner/"):
                archive.writestr(name, "")
            for name, text in _ZN_FILES.items():
                archive.writestr(name, text)
    else:
        for name, text in _ZN_FILES.items():
            (library / name).parent.mkdir(parents=True, exist_ok=True)
            (library / name).write_text(text)
    _helper_hold_startup(directory, "zns")
    (root / "pipeline.py").write_text(_ZN_CODE)


_ZIP_NAMESPACE_ROWS = [
    pytest.param(True, id="ZN1-zip-archive"),
    pytest.param(False, id="ZN0-directory"),
]


@pytest.mark.parametrize("zipped", _ZIP_NAMESPACE_ROWS)
def test_a_held_namespace_package_in_a_zip_archive_keeps_its_portion(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    zipped: bool,
) -> None:
    """The program that runs Pivot holds namespace package ``zns``, whose portion is inside a
    zip archive on ``PYTHONPATH`` (a directory, for the control), and stages use ``zns.mod`` and
    ``zns.inner.deep``, covered and imported in their bodies. A worker would import the same
    package, with its portion inside the archive, so no stage is refused, in any prediction or
    the run."""
    for chosen in _helper_chosen(request, tmp_path, _HELD_EVERY):
        root, _ = projects.git_project(
            f"zip-namespace-{zipped}",
            functools.partial(_helper_zip_namespace_seed, zipped),
            chosen.directory,
        )
        library = _helper_zip_namespace_library(chosen.directory, zipped)
        env = _helper_hold_env(chosen.directory, [library])
        predictions = _helper_predictions(root, chosen, env)

        ran = _helper_run(root, chosen.command, env)

        for stage in ("p/cov", "p/byname", "p/deep"):
            assert _NO_DIRECTORY not in _helper_reason(ran, stage), ran.events
            assert ran[stage].outcome != "cannot_run", ran.events
            _helper_assert_predictions(predictions, ran, stage)


_ZIP_MODULE = "zmod"
_ZIP_CODE = """\
from pivot import Pipeline, stage


@stage
def use() -> str:
    import zmod

    return str(zmod.VALUE)


with Pipeline("p") as pipeline:
    use()
"""


def _helper_zip(path: pathlib.Path) -> None:
    """A zip archive at ``path`` holding module ``zmod``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{_ZIP_MODULE}.py", _BODY)


def _helper_zip_env(archive: pathlib.Path) -> dict[str, str | None]:
    """The environment of every command: the zip archive ``archive`` on ``PYTHONPATH``."""
    return {"PYTHONPATH": os.pathsep.join([str(archive), os.environ.get("PYTHONPATH", "")])}


def _helper_zip_seed(directory: pathlib.Path) -> None:
    """p/use, and the zip archive ``lib.zip`` at the project root (`_helper_zip`), tracked and
    committed."""
    root, _ = helpers.git_project(directory)
    archive = root / "lib.zip"
    _helper_zip(archive)
    (root / "pipeline.py").write_text(_ZIP_CODE)
    helpers.ok(_helper_pivot(root, "track", "lib.zip", extra_env=_helper_zip_env(archive)))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


_ZIP_ROWS = [
    pytest.param(True, id="ZT1-archive-restored"),
    pytest.param(False, id="ZT0-present"),
]


@pytest.mark.parametrize("missing", _ZIP_ROWS)
def test_a_module_in_a_zip_archive_the_start_restores_is_refused_by_every_prediction(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    """p/use imports ``zmod`` in its body, a module of the tracked zip archive ``lib.zip`` on
    ``PYTHONPATH``, which the start restores where it is missing: through each prediction's view
    zipimport reads the restored archive's cache object, so every prediction refuses p/use as
    the run does once the archive stands."""
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        root, _ = projects.git_project("zip-archive", _helper_zip_seed, chosen.directory)
        archive = root / "lib.zip"
        env = _helper_zip_env(archive)
        if missing:
            archive.unlink()
        predictions = _helper_predictions(root, chosen, env)
        assert archive.exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command, env)

        assert archive.is_file()
        assert ran[_USE].outcome == "cannot_run", ran.events
        assert "imports user module 'zmod' in its body" in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_ZIP_REMOVED_CODE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def mk() -> Annotated[dict[str, str], directory]:
    return {"other.txt": "o"}


@stage
def use(parts: dict[str, str]) -> str:
    try:
        import zmod
    except ImportError:
        return "absent" + str(len(parts))
    return str(zmod.VALUE)


with Pipeline("p") as pipeline:
    use(mk())
"""


def _helper_zip_output_archive(directory: pathlib.Path, in_output: bool) -> pathlib.Path:
    """Where ``lib.zip`` lies in a seed of `_helper_zip_output_seed` in ``directory``: inside
    p/mk's directory output where ``in_output``, else in ``libz``."""
    holder = directory / "project" / "data" / "p" / "mk" if in_output else directory / "libz"
    return holder / "lib.zip"


def _helper_zip_output_seed(in_output: bool, directory: pathlib.Path) -> None:
    """p/mk and p/use, which imports ``zmod`` in its body, ran with ``lib.zip``
    (`_helper_zip_output_archive`) on ``PYTHONPATH`` and not yet made, so p/use found no
    module."""
    root, _ = helpers.git_project(directory)
    env = _helper_zip_env(_helper_zip_output_archive(directory, in_output))
    (root / "pipeline.py").write_text(_ZIP_REMOVED_CODE)
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))
    assert (root / "data" / "p" / "use.txt").read_text() == "absent1"


_ZIP_OUTPUT_ROWS = [
    pytest.param(True, id="ZD1-archive-in-a-restored-output"),
    pytest.param(False, id="ZD0-archive-untouched"),
]


@pytest.mark.parametrize("in_output", _ZIP_OUTPUT_ROWS)
def test_a_zip_archive_a_restore_of_the_run_deletes_has_no_finder_for_any_prediction(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    in_output: bool,
) -> None:
    """``lib.zip`` on ``PYTHONPATH``, holding module ``zmod`` that p/use imports in its body,
    appears after p/use ran without it. Where it lies inside p/mk's directory output, the run
    restores that output before p/use, which deletes the archive, so the run finds no module
    and skips p/use, and so does every prediction, the archive having no finder through its
    view; where it lies elsewhere, both refuse p/use."""
    for chosen in _helper_chosen(request, tmp_path, _HELD_EVERY):
        root, _ = projects.git_project(
            f"zip-output-{in_output}",
            functools.partial(_helper_zip_output_seed, in_output),
            chosen.directory,
        )
        archive = _helper_zip_output_archive(chosen.directory, in_output)
        env = _helper_zip_env(archive)
        _helper_zip(archive)
        predictions = _helper_predictions(root, chosen, env)

        ran = _helper_run(root, chosen.command, env)

        assert archive.exists() != in_output
        if in_output:
            assert ran[_USE].outcome == "skip", ran.events
        else:
            assert ran[_USE].outcome == "cannot_run", ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_REMOTE_ZIP_MODULE = "zrmod"
_REMOTE_ZIP_CODE = """\
import pathlib
import tempfile
import zipfile
from typing import Annotated

from pivot import Pipeline, loaders, stage


@stage
def gen(raw: str) -> Annotated[pathlib.Path, loaders.PathOnly()]:
    out = pathlib.Path(tempfile.mkdtemp()) / "gen"
    out.mkdir()
    with zipfile.ZipFile(out / "lib.zip", "w") as archive:
        archive.writestr("zrmod.py", raw)
    return out


@stage
def use(made: Annotated[pathlib.Path, loaders.PathOnly()]) -> str:
    import zrmod

    return str(zrmod.VALUE) + made.name


with Pipeline("p") as pipeline:
    use(gen(pipeline.input("seed.txt")))
"""
# Where p/gen's directory output (`PathOnly`) puts the archive, in a project
_REMOTE_ZIP = "data/p/gen.dat/lib.zip"

_REMOTE_ZIP_ROWS = [
    pytest.param(True, id="ZR1-archive-object-only-on-the-remote"),
    pytest.param(False, id="ZR0-archive-restored-before"),
]


class _RemoteZip(NamedTuple):
    """A bucket holding the run-cache row of p/gen that clone A of the remote-zip project ran
    and pushed, and clone B, in which no command ran."""

    remote: buckets.Remote
    b: pathlib.Path


@pytest.fixture(scope="module")
def remote_zip(
    tmp_path_factory: pytest.TempPathFactory, moto_services: dict[str, str]
) -> _RemoteZip:
    """`_RemoteZip`, made once for the module: no case writes to the bucket, whose rows a run
    only reads, nor to clone B, which a case copies for each run it predicts."""
    remote = buckets.s3_bucket(moto_services["s3"]).remote
    made = shared._clones(
        tmp_path_factory.mktemp("remote-zip"),
        remote,
        _REMOTE_ZIP_CODE,
        {"data/raw/seed.txt": "VALUE = 1\n"},
    )
    env_a: dict[str, str | None] = {**remote.env, "PYTHONPATH": str(made.a / _REMOTE_ZIP)}
    helpers.ok(helpers.run_pivot(made.a, made.home, "repro", "p/gen", extra_env=env_a))
    helpers.ok(helpers.run_pivot(made.a, made.home, "push", "--remote-run-cache", extra_env=env_a))
    agreement._configure(made.b, {"remote.run_cache": True})
    return _RemoteZip(remote, made.b)


@pytest.mark.parametrize("remote_only", _REMOTE_ZIP_ROWS)
def test_a_module_in_a_zip_a_remote_row_restores_is_found_in_the_downloaded_bytes(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    remote_zip: _RemoteZip,
    remote_only: bool,
) -> None:
    """p/gen writes ``lib.zip``, holding module ``zrmod``, into its directory output; p/use
    imports ``zrmod`` in its body with that archive on ``PYTHONPATH``. Clone A ran p/gen and
    pushed its run-cache row (``remote_zip``); in a copy of clone B, with the remote run cache
    on, the run restores p/gen's output from that row before p/use, downloading the archive's
    object, finds ``zrmod`` in the restored archive and refuses the body import. Each prediction
    reads that object, which the cache lacks, from the remote and answers the lookup from its
    bytes in memory, so it refuses as the run does. The control's copy restored p/gen's output
    before the predictions."""
    for chosen in _helper_chosen(request, tmp_path, _HELD_EVERY):
        root = chosen.directory / "project"
        helpers.copy_tree(remote_zip.b, root)
        env: dict[str, str | None] = {
            **remote_zip.remote.env,
            "PYTHONPATH": str(root / _REMOTE_ZIP),
        }
        if not remote_only:
            helpers.ok(
                helpers.run_pivot(root, agreement._home(root), "repro", "p/gen", extra_env=env)
            )
        assert (root / _REMOTE_ZIP).exists() != remote_only
        predictions = _helper_predictions(root, chosen, env)
        assert (root / _REMOTE_ZIP).exists() != remote_only, "a prediction wrote"

        ran = _helper_run(root, chosen.command, env)

        assert (root / _REMOTE_ZIP).is_file()
        assert ran[_USE].outcome == "cannot_run", ran.events
        refusal = f"imports user module '{_REMOTE_ZIP_MODULE}' in its body"
        assert refusal in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_NBPY_HOOK = """\
import importlib.machinery
import sys

sys.path_hooks.insert(
    0,
    importlib.machinery.FileFinder.path_hook(
        (importlib.machinery.ExtensionFileLoader, importlib.machinery.EXTENSION_SUFFIXES),
        (importlib.machinery.SourceFileLoader, importlib.machinery.SOURCE_SUFFIXES),
        (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
        (importlib.machinery.SourceFileLoader, [".nbpy"]),
    ),
)
sys.path_importer_cache.clear()
"""


def _helper_nbpy_env(directory: pathlib.Path) -> dict[str, str | None]:
    """The environment of every command over a seed of `_helper_nbpy_seed` in `directory`: its
    ``startup`` directory, holding the ``sitecustomize``, on ``PYTHONPATH``."""
    startup = directory / "startup"
    return {"PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")])}


def _helper_nbpy_seed(directory: pathlib.Path) -> None:
    """A ``sitecustomize`` that puts ``_NBPY_HOOK``'s path hook first in every interpreter of
    `_helper_nbpy_env`; p/use, which imports ``gen_mod`` in its body, and ``gen_mod.nbpy``,
    tracked and committed."""
    root, _ = helpers.git_project(directory)
    startup = directory / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_NBPY_HOOK)
    (root / "pipeline.py").write_text(_USE_CODE)
    (root / f"{_MODULE}.nbpy").write_text(_BODY)
    env = _helper_nbpy_env(directory)
    helpers.ok(_helper_pivot(root, "track", f"{_MODULE}.nbpy", extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


_NBPY_ROWS = [
    pytest.param(True, id="NB1-nbpy-file-restored"),
    pytest.param(False, id="NB0-present"),
]


@pytest.mark.parametrize("missing", _NBPY_ROWS)
def test_a_module_a_filesystem_finder_takes_by_its_own_suffix_is_refused_as_the_start_restores_it(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    missing: bool,
) -> None:
    """Every interpreter has a path hook ahead of Python's that makes a filesystem finder also
    loading `.nbpy` files, and p/use imports ``gen_mod`` in its body, whose tracked file
    ``gen_mod.nbpy`` the start restores where it is missing: through each prediction's view
    that finder tries its own suffixes, so every prediction refuses p/use as the run does."""
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        root, _ = projects.git_project("nbpy", _helper_nbpy_seed, chosen.directory)
        env = _helper_nbpy_env(chosen.directory)
        if missing:
            (root / f"{_MODULE}.nbpy").unlink()
        predictions = _helper_predictions(root, chosen, env)
        assert (root / f"{_MODULE}.nbpy").exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command, env)

        assert (root / f"{_MODULE}.nbpy").read_text() == _BODY
        assert ran[_USE].outcome == "cannot_run", ran.events
        assert _REFUSAL in _helper_reason(ran, _USE), ran.events
        _helper_assert_predictions(predictions, ran, _USE)


_OPS = "gen/ops.py"
_OPS_TEXT = "def op():\n    return 1\n"
_RESULT = "p/result"
_SK_HEADER = """\
import json
import pathlib
import types

from pivot import Pipeline, stage

_OPS = pathlib.Path(__file__).resolve().parent / "gen" / "ops.py"
_OPS_TEXT = "def op():\\n    return 1\\n"


def _from_ops():
    namespace = {"__name__": "json"}
    exec(compile(_OPS_TEXT, str(_OPS), "exec"), namespace)
    return namespace["op"]


def _json_op():
    function = types.FunctionType(json.loads.__code__, vars(json), "op")
    function.__qualname__ = "op"
    return function


def _user_op():
    return 1


"""
_SK_SECOND = {"SK1R": "_json_op()", "SK1M": "_user_op", "SK0F": "_from_ops()"}
_CV_CODE = """\
def _compiled(name):
    namespace = {"__name__": name}
    exec(compile(_OPS_TEXT, str(_OPS), "exec"), namespace)
    return namespace["op"]


Made = type("Made", (), {"made": staticmethod(_compiled(__name__))})
op = _compiled("json")


@stage
def result() -> str:
    return str(Made.made()) + ":" + str(op())


with Pipeline("p") as pipeline:
    result()
"""


def _helper_sk_code(label: str) -> str:
    """The pipeline of row ``label``: functions compiled under ``gen/ops.py``'s name, in globals
    no module holds. For a CV row, p/result calls one held by ``Made``, a class with no source,
    and one whose globals are named as ``json``'s; for an SK row, one of the latter is the
    default of the first of two ``_helper`` functions p/result reads, and the second's default
    is library code (SK1R), a function of ``pipeline.py`` (SK1M) or the same (SK0F)."""
    if label == "CV":
        return _SK_HEADER + _CV_CODE
    return _SK_HEADER + (
        "def _helper(x=_from_ops()):\n    return 1\n\n\n_FIRST = _helper\n\n\n"
        + f"def _helper(x={_SK_SECOND[label]}):\n    return 2\n\n\n"
        + "@stage\ndef result() -> str:\n"
        + '    return str(_FIRST()) + ":" + str(_helper())\n\n\n'
        + 'with Pipeline("p") as pipeline:\n    result()\n'
    )


def _helper_sk_seed(label: str, directory: pathlib.Path) -> None:
    """The pipeline of row ``label`` and ``gen/ops.py``, tracked and committed."""
    root, _ = helpers.git_project(directory)
    (root / "pipeline.py").write_text(_helper_sk_code(label))
    (root / "gen").mkdir()
    (root / _OPS).write_text(_OPS_TEXT)
    helpers.ok(_helper_pivot(root, "track", _OPS))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))


# Each row: its pipeline, whether `gen/ops.py` is missing before the commands, and the run's
# outcome once the file stands: SK1R's two defaults differ then (#646's shared-key refusal), the
# others' do not.
_CODE_FILE_ROWS = [
    pytest.param("SK1R", True, "cannot_run", id="SK1R-library-default-beside-restored"),
    pytest.param("SK1M", True, "run", id="SK1M-user-default-beside-restored"),
    pytest.param("SK0F", True, "run", id="SK0F-both-restored"),
    pytest.param("SK1R", False, "cannot_run", id="SK1R0-file-present"),
    pytest.param("CV", True, "run", id="CV1-called-function-restored"),
    pytest.param("CV", False, "run", id="CV0F-file-present"),
]
_SHARED_KEY_REFUSAL = "objects under the manifest key"


@pytest.mark.parametrize(("label", "missing", "outcome"), _helper_taken(_CF_TEST, _CODE_FILE_ROWS))
def test_a_function_compiled_under_a_file_the_start_restores_is_classified_as_the_run_does(
    tmp_path: pathlib.Path,
    request: pytest.FixtureRequest,
    projects: helpers.SharedProjects,
    label: str,
    missing: bool,
    outcome: str,
) -> None:
    """A function compiled under the name of tracked ``gen/ops.py``, which the start restores
    where it is missing, is user code once the file stands and library code while it does not.
    Whether the file stands is a workspace read of the stage's fingerprint: every prediction
    reads it through its view, as the run reads it after the restore, and so gives p/result the
    run's outcome, run key and reason, whether the function is a default (SK) or called (CV)."""
    for chosen in _helper_chosen(request, tmp_path, _CHECKOUT_EVERY):
        root, _ = projects.git_project(
            f"code-file-{label}", functools.partial(_helper_sk_seed, label), chosen.directory
        )
        if missing:
            (root / _OPS).unlink()
        predictions = _helper_predictions(root, chosen, {})
        assert (root / _OPS).exists() != missing, "a prediction wrote"

        ran = _helper_run(root, chosen.command)

        assert (root / _OPS).read_text() == _OPS_TEXT
        assert ran[_RESULT].outcome == outcome, ran.events
        if outcome == "cannot_run":
            assert _SHARED_KEY_REFUSAL in _helper_reason(ran, _RESULT), ran.events
        _helper_assert_predictions(predictions, ran, _RESULT)


async def _helper_run_then_explain(
    pipeline: api.PipelineLike, stage: str, remove: pathlib.Path | None
) -> tuple[dict[str, Any], dict[str, StageCompleted]]:
    """In one engine: a one-shot run of every stage with ``--checkout-missing``, then, with
    ``remove`` deleted where given, the RPC's explain of ``stage``."""
    async with engine.Engine(pipeline=pipeline) as eng:
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(
            sources.OneShotSource(stages=None, force=False, reason="test", checkout_missing=True)
        )
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        with anyio.fail_after(120):
            await eng.run(exit_on_completion=True)
        results = await collector.get_results()
        if remove is not None:
            remove.unlink()
        explained = await handler.handle_query("explain", {"stage": stage})
        return cast("dict[str, Any]", cast("object", explained)), results


_ORDER_ROWS = [
    pytest.param(True, True, id="CV1-restored-order-A-explain-inside-the-run"),
    pytest.param(True, False, id="CV1-restored-order-B"),
    pytest.param(False, True, id="CV1C-present-order-A-explain-inside-the-run"),
    pytest.param(False, False, id="CV1C-present-order-B"),
]


@pytest.mark.parametrize(("missing", "explain_first"), _helper_taken(_CV_TEST, _ORDER_ROWS))
def test_a_function_classified_through_an_explain_reaches_no_run_in_one_process(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, missing: bool, explain_first: bool
) -> None:
    """CV's pipeline in one process: an explain whose view holds the start's restore of
    ``gen/ops.py`` inside the run (order A), or the run and then an explain after the file is
    deleted again (order B). Each decides p/result as a new process does, and the run leaves the
    lock a new process's run leaves: no answer the explain read through its view, of whether the
    file stands or of a hash or verdict that rests on it, reaches the run, nor one of the run's
    the explain."""
    root, _ = projects.git_project(
        "code-file-CV", functools.partial(_helper_sk_seed, "CV"), tmp_path / "session"
    )
    copy = tmp_path / "fresh"
    helpers.copy_tree(root.parent, copy)
    if missing:
        (root / _OPS).unlink()
        (copy / "project" / _OPS).unlink()
    command = ("repro", "--checkout-missing")
    fresh_run = _helper_run(copy / "project", command)
    fresh_lock = _helper_code_manifest(copy / "project", _RESULT)
    if missing and not explain_first:
        (copy / "project" / _OPS).unlink()
    fresh_explain = fresh_run if explain_first else _helper_run(copy / "project", command)

    with agreement._loaded(root) as pipeline:
        if explain_first:
            explained, results = anyio.run(_helper_explain_inside_run, pipeline, _RESULT)
        else:
            remove = root / _OPS if missing else None
            explained, results = anyio.run(_helper_run_then_explain, pipeline, _RESULT, remove)

    def decided(ran: agreement._Ran) -> tuple[object, ...]:
        return ran[_RESULT].outcome, ran[_RESULT].run_key, _helper_reason(ran, _RESULT)

    completed = results[_RESULT]
    assert (
        completed.get("outcome"),
        completed.get("run_key"),
        _helper_first(completed.get("reason")),
    ) == decided(fresh_run), (completed, fresh_run.events)
    assert (
        explained.get("outcome"),
        explained.get("run_key"),
        _helper_first(explained.get("reason")),
    ) == decided(fresh_explain), (explained, fresh_explain.events)
    assert _helper_code_manifest(root, _RESULT) == fresh_lock


def test_body_import_parts_cover_every_prediction() -> None:
    """Each case of a test that compares several predictions but those of ``_SEEDED_ONLY`` has a
    part (``_PARTS``) of the predictions of its runs; between them the parts hold every
    prediction of every run of the module, so every family of ``_COMMANDS`` and every kind of
    prediction; an ENS row's part holds, for each run it names, every prediction of the row's
    order; each part of ``_DRY_RUN_SEEN`` holds a dry run. ``_SEEDED_ONLY``, ``_REGRESSIONS``
    and ``_CONTROLS`` name cases of this module's tests; no regression row is a control or a case
    of ``_SEEDED_ONLY``; and each value a case of ``_SEEDED_ONLY`` takes of its test's parameters
    (``_helper_values``) is another case's of the normal test job; for a case that is no control,
    another case's that is no control either. A set ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the
    full grid, including the locked and held editable start-restore products and the cases of
    ``_SEEDED_ONLY`` kept only in that grid."""
    outside = helpers.seeded_range_outside(_FULL)
    compared = (
        (
            test_predictions_find_a_body_imported_module_the_start_restores,
            _MODULE_ROWS,
            _CHECKOUT_EVERY,
        ),
        (
            test_predictions_name_a_function_by_its_file_as_the_start_leaves_its_link,
            _LINK_ROWS,
            _LINK_EVERY,
        ),
        (
            test_a_module_a_stage_restores_behind_a_root_link_is_located_after_the_restore,
            _MW_BYNAME_ROWS,
            _MW_EVERY,
        ),
        (
            test_a_dotted_module_a_stage_restores_is_located_after_the_restore,
            _MW_DOTTED_ROWS,
            _MW_EVERY,
        ),
        (
            test_a_function_file_a_stage_restore_unlinks_is_named_by_the_link_after_it,
            _MW_PATH_ROWS,
            _MW_EVERY,
        ),
        (
            test_a_module_every_interpreter_imports_at_startup_is_confirmed_beside_a_restored_namesake,
            _STARTUP_ROWS,
            _CHECKOUT_EVERY,
        ),
        (
            test_a_held_module_no_startup_imports_is_placed_through_the_view_beside_a_restored_namesake,
            _HELD_NAMESAKE_ROWS,
            _CHECKOUT_EVERY,
        ),
        (
            test_a_held_namespace_package_is_compared_by_the_portions_the_run_computes,
            _HELD_NAMESPACE_ROWS,
            _HELD_EVERY,
        ),
        (
            test_a_held_namespace_package_in_a_zip_archive_keeps_its_portion,
            _ZIP_NAMESPACE_ROWS,
            _HELD_EVERY,
        ),
        (
            test_a_module_in_a_zip_archive_the_start_restores_is_refused_by_every_prediction,
            _ZIP_ROWS,
            _CHECKOUT_EVERY,
        ),
        (
            test_a_zip_archive_a_restore_of_the_run_deletes_has_no_finder_for_any_prediction,
            _ZIP_OUTPUT_ROWS,
            _HELD_EVERY,
        ),
        (
            test_a_held_namespace_package_is_compared_over_its_parents_path_as_the_run_reads_it,
            _PARENT_ROWS,
            _HELD_EVERY,
        ),
        (
            test_a_package_above_a_held_namespace_package_is_read_as_the_run_leaves_it,
            _PACKAGE_ROWS,
            _HELD_EVERY,
        ),
        (
            test_a_module_in_a_zip_a_remote_row_restores_is_found_in_the_downloaded_bytes,
            _REMOTE_ZIP_ROWS,
            _HELD_EVERY,
        ),
        (
            test_a_module_a_filesystem_finder_takes_by_its_own_suffix_is_refused_as_the_start_restores_it,
            _NBPY_ROWS,
            _CHECKOUT_EVERY,
        ),
        (
            test_a_function_compiled_under_a_file_the_start_restores_is_classified_as_the_run_does,
            _CODE_FILE_ROWS,
            _CHECKOUT_EVERY,
        ),
        (
            test_a_package_a_loader_of_a_hook_runs_is_placed_by_each_prediction_as_by_the_run,
            _LOADER_PACKAGE_ROWS,
            _LOADER_PACKAGE_EVERY,
        ),
    )
    every = {
        f"{test.__name__}[{param.id}]": surfaces
        for test, params, surfaces in compared
        for param in params
    }
    ens = test_a_module_under_setuptools_namespaces_is_refused_after_any_earlier_command.__name__
    orders = {f"{ens}[{param.id}]": cast("tuple[str, ...]", param.values[2]) for param in _ENS_ROWS}
    every |= {case: _every(_FAMILIES, kinds=order) for case, order in orders.items()}
    rows = (
        *((test.__name__, params) for test, params, _ in compared),
        (ens, _ENS_ROWS),
        (test_an_explain_inside_a_run_leaves_the_import_caches_to_the_run.__name__, _PLACED_ROWS),
        (test_an_explain_lends_the_next_step_nothing_of_its_view.__name__, _LENT_ROWS),
        (
            test_a_function_classified_through_an_explain_reaches_no_run_in_one_process.__name__,
            _ORDER_ROWS,
        ),
    )

    assert set(_PARTS) == set(every) - _SEEDED_ONLY
    cases = {f"{test}[{param.id}]" for test, params in rows for param in params}
    assert sorted((_SEEDED_ONLY | _REGRESSIONS | _CONTROLS) - cases) == []
    assert sorted(_SEEDED_ONLY & _REGRESSIONS) == []
    assert sorted(_REGRESSIONS & _CONTROLS) == []
    # A control's run leaves what its case reads as it stands, so a value only controls hold in the
    # normal test job is never tested beside the write that changes what a case reads
    uncovered = list[tuple[str, str]]()
    for test, params in rows:
        normal = [param for param in params if f"{test}[{param.id}]" not in _SEEDED_ONLY]
        for param in params:
            case = f"{test}[{param.id}]"
            if case not in _SEEDED_ONLY:
                continue
            held = {
                value
                for other in normal
                if case in _CONTROLS or f"{test}[{other.id}]" not in _CONTROLS
                for value in _helper_values(other)
            }
            uncovered += [(case, value) for value in sorted(_helper_values(param) - held)]
    assert uncovered == []
    seeded_test = (
        test_an_editable_start_restore_keeps_the_locked_and_held_lookup_combinations.__name__
    )
    seeded_only = {f"{seeded_test}[{param.id}]" for param in _EDITABLE_START_ROWS}
    assert set(_EDITABLE_START_CASES) == seeded_only
    assert not seeded_only & (set(_PARTS) | _SEEDED_ONLY)
    assert set(_FULL) == set(every) | seeded_only | _SEEDED_ONLY
    assert len(_FULL) == len(set(_FULL))
    for case, part in _PARTS.items():
        assert part and set(part) <= set(every[case]), case
    met = {surface for part in _PARTS.values() for surface in part}
    assert met == {surface for surfaces in every.values() for surface in surfaces}
    assert {surface.partition(":")[0] for surface in met} == set(_COMMANDS)
    assert {surface.partition(":")[2] for surface in met} == set(_ORDINARY_KINDS)
    for case in orders.keys() & _PARTS.keys():
        for family in {surface.partition(":")[0] for surface in _PARTS[case]}:
            assert {f"{family}:{kind}" for kind in orders[case]} <= set(_PARTS[case]), case
    for case in _DRY_RUN_SEEN:
        assert any(surface.endswith(":dry_run") for surface in _PARTS[case]), case
    assert outside is None, outside


_BODY_IMPORT_SETTLED = (
    "from pivot import Pipeline, stage\n\n\n"
    + "@stage\ndef use() -> str:\n    import json\n\n    return json.dumps(1)\n\n\n"
    + 'with Pipeline("p") as pipeline:\n    use()\n'
)


def test_a_settle_after_a_note_that_changed_nothing_takes_a_body_imports_lookup_by_its_facts(
    settled_around_a_note: Callable[[str], None], fact_check: conftest.FactCheck
) -> None:
    """A stage imports a library module in its body, read by name, so its check asks where a
    worker imports it. A run's settle on the disk after a note that changed nothing takes that
    lookup by its facts, which this file's check mode compares with the lookup made in full: a
    prediction's own pass memo starts empty in each stage scope, so none of its lookups is taken
    so."""
    settled_around_a_note(_BODY_IMPORT_SETTLED)

    assert fact_check.compared >= 1, "check mode compared no lookup taken by its facts"
