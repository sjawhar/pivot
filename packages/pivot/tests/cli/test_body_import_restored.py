"""Each prediction fingerprints a stage from the workspace the run's writes before the stage leave,
as the run does at the stage's turn.

A body import: stage p/use imports ``gen_mod`` in its body, which ``pipeline.py`` never imports, and
``gen_mod`` is tracked and missing, so the start of ``pivot repro --checkout-missing`` restores it
before p/use's turn. A user module discovery did not load is refused (``fingerprint.
_process_body_imports``); the run finds the restored module and refuses p/use, and so must each
prediction, made before any restore. The module is a file (``GM``), a package directory (``GP``),
a file where p/use already has a lock and a manifest-cache row, made by ``pivot commit`` while no
``gen_mod`` existed (``GL``), whose by-name re-check the prediction takes, or a link
``gen_mod.py`` committed in git to the tracked ``lib/gen_mod.py``, which dangles on the disk until
the restore (``GD``). Each control keeps the module on the disk.

A function's file: ``pipeline.py`` loads ``helpers`` through a link, and binds
``functools.partial(apply_fn, helpers.double)``, which stage p/s calls; the link lies inside the
output of an old instance, p/t@x, which the run's start removes before p/s's turn (``FI1``), so
the run names ``double`` by the link's own path, not ``lib/helpers.py``, and runs p/s; the
control's link lies outside every output (``FI0``).

The rows are the tester's probes ``gmd2.py`` (GM, GP, GL) and ``fil2.py`` (FI), and the dangling
link the review named (GD). A session that predicts and then runs in one process decides each
stage as a new process's run does
(``test_a_session_runs_after_its_prediction_as_a_new_process_runs``).
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import stat
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import yaml

from pivot.engine import agent_rpc, engine, sinks, sources
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable

    from pivot import api
    from pivot.engine.types import StageCompleted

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

# The runs each body-import row predicts, by family, each with `--checkout-missing`
_FAMILIES = {
    "repro": ("repro", "--checkout-missing"),
    "keep_going": ("repro", "--keep-going", "--checkout-missing"),
    "leave_out": ("repro", "--all", "--keep-going", "--checkout-missing"),
}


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
    root: pathlib.Path, command: tuple[str, ...], extra_env: dict[str, str | None]
) -> dict[str, _Prediction]:
    """The dry run and the `--explain` of the run ``command``."""
    dry = _helper_pivot(root, *command, "--dry-run", "--json", extra_env=extra_env)
    explain = _helper_pivot(root, *command, "--explain", extra_env=extra_env)
    rows = cast("dict[str, dict[str, Any]]", json.loads(dry.stdout)["stages"])
    return {
        "dry_run": _Prediction(
            {name: agreement._seen(row) for name, row in rows.items()},
            {name: row["reason"].split("\n", 1)[0] for name, row in rows.items()},
            dry.stderr,
        ),
        "explain": _Prediction(
            agreement._text_rows(explain.stderr),
            _helper_text_reasons(explain.stderr),
            explain.stderr,
        ),
    }


def _helper_ordinary_predictions(root: pathlib.Path) -> dict[str, _Prediction]:
    """Each prediction of `pivot repro`: its dry run and `--explain`, `stage_decisions`, the RPC's
    explain, and `pivot status` with and without `--explain`."""
    predictions = _helper_command_predictions(root, ("repro",), {})
    api_rows = agreement._api_rows(root)
    with agreement._loaded(root) as pipeline:
        rpc_rows = anyio.run(agreement._rpc_rows, pipeline, [row["stage"] for row in api_rows])
    for name, rows in (("api", {row["stage"]: row for row in api_rows}), ("rpc", rpc_rows)):
        predictions[name] = _Prediction(
            {stage: agreement._seen(row, row["waits_on"]) for stage, row in rows.items()},
            {stage: row["reason"].split("\n", 1)[0] for stage, row in rows.items()},
            "",
        )
    for name, options in (("status", ()), ("status_explain", ("--explain",))):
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
    and ``focus`` the first line of the run's reason."""
    for surface, prediction in predictions.items():
        assert {name: prediction.decisions.get(name) for name in ran} == dict(ran), (
            surface,
            prediction,
            ran.events,
        )
        assert prediction.reasons.get(focus) == _helper_reason(ran, focus), (
            surface,
            prediction.reasons,
            ran.events,
        )


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    ("form", "missing"),
    [
        pytest.param(_GM, True, id="GM1-restored-file"),
        pytest.param(_GM, False, id="GM0-file-present"),
        pytest.param(_GP, True, id="GP1-restored-package"),
        pytest.param(_GP, False, id="GP0-package-present"),
        pytest.param(_GL, True, id="GL1-locked-restored-file"),
        pytest.param(_GL, False, id="GL0-locked-file-present"),
        pytest.param(_GD, True, id="GD1-dangling-link-restored"),
        pytest.param(_GD, False, id="GD0-link-target-present"),
    ],
)
def test_predictions_find_a_body_imported_module_the_start_restores(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    form: _Form,
    missing: bool,
    family: str,
) -> None:
    """Every prediction refuses p/use as the run does once its start restored ``gen_mod``: a
    prediction made before the restore finds the module the restore leaves, a package's
    ``__init__.py`` included, and a link to the restored file that dangles on the disk, and does
    not reuse a cached manifest that named it by name."""
    root = _helper_module_project(projects, tmp_path, form, missing=missing)
    command = _FAMILIES[family]
    extra_env = _helper_metrics_env(form)
    predictions = _helper_command_predictions(root, command, extra_env)
    assert (root / form.tracked).exists() != missing, "a prediction changed the module"
    if form.locked and missing:
        for surface, prediction in predictions.items():
            hits = [
                line for line in prediction.stderr.splitlines() if line.strip().startswith(_HIT)
            ]
            assert hits, (surface, "the prediction took no manifest-cache hit", prediction.stderr)

    ran = _helper_run(root, command, extra_env)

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


@pytest.mark.parametrize(
    ("link", "outcome"),
    [
        pytest.param(_REMOVED_LINK, "run", id="FI1-link-in-removed-output"),
        pytest.param(_KEPT_LINK, "skip", id="FI0-link-kept"),
    ],
)
def test_predictions_name_a_function_by_its_file_as_the_start_leaves_its_link(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, link: str, outcome: str
) -> None:
    """Every prediction names ``double`` in p/s's manifest by its file as the run's start leaves
    the link it was loaded through: past a link inside the removed old instance's output, by the
    link's own path, so p/s runs; through a link outside it, by lib/helpers.py, so p/s skips."""
    root = _helper_link_project(projects, tmp_path, link)
    predictions = _helper_ordinary_predictions(root)
    assert (root / link).is_symlink() and (root / _INSTANCE).is_dir(), "a prediction wrote"

    ran = _helper_run(root, ("repro",))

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
