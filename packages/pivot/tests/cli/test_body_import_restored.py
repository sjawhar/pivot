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
named the module or the function's file that restore changes (``MW``): the run's memo of p/t's
read gives way to p/u's write, as each prediction reads that write through its view, also where
the module is reached by a link at the project root.

A module the program that runs Pivot holds, which every interpreter's startup imports, beside a
namesake the start restores at the project root (``WS``): the interpreter that confirms a
worker's imports reports the startup module, for each prediction as for the run.

In one process: a session that predicts and then runs decides each stage as a new process's run
does (``test_a_session_runs_after_its_prediction_as_a_new_process_runs``); an explain whose view
holds the start's restore of a package or of a ``sys.path`` entry, then that run, leaves the
import system's caches as it found them (``IC``, ``IP``); and an explain whose view removes a link
the next run or commit keeps lends that run nothing of its view (``FL``, ``FLC``).
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import stat
import zipfile
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest
import yaml

from pivot.engine import agent_rpc, engine, sinks, sources
from pivot.storage import state
from tests import helpers
from tests.cli import test_skip_decision_agreement as agreement
from tests.fingerprint import setuptools_editable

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
    root: pathlib.Path,
    command: tuple[str, ...],
    extra_env: dict[str, str | None],
    order: tuple[str, ...] = ("dry_run", "explain"),
) -> dict[str, _Prediction]:
    """The dry run and the `--explain` of the run ``command``, made in ``order``."""
    predictions = dict[str, _Prediction]()
    for step in order:
        if step == "dry_run":
            dry = _helper_pivot(root, *command, "--dry-run", "--json", extra_env=extra_env)
            rows = cast("dict[str, dict[str, Any]]", json.loads(dry.stdout)["stages"])
            predictions[step] = _Prediction(
                {name: agreement._seen(row) for name, row in rows.items()},
                {name: row["reason"].split("\n", 1)[0] for name, row in rows.items()},
                dry.stderr,
            )
        else:
            explain = _helper_pivot(root, *command, "--explain", extra_env=extra_env)
            predictions[step] = _Prediction(
                agreement._text_rows(explain.stderr),
                _helper_text_reasons(explain.stderr),
                explain.stderr,
            )
    return predictions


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
    not reuse a cached manifest that named it by name: the disk's fingerprint takes the row, and
    the re-check of that row through the prediction's view finds ``gen_mod`` moved."""
    root = _helper_module_project(projects, tmp_path, form, missing=missing)
    command = _FAMILIES[family]
    extra_env = _helper_metrics_env(form)
    predictions = _helper_command_predictions(root, command, extra_env)
    assert (root / form.tracked).exists() != missing, "a prediction changed the module"
    if form.locked and missing:
        for surface, prediction in predictions.items():
            counted = [line.strip() for line in prediction.stderr.splitlines()]
            for count, what in ((_HIT, "took no hit"), (_MOVED, "re-checked no row in its view")):
                assert any(line.startswith(count) for line in counted), (
                    surface,
                    f"the prediction {what}",
                    prediction.stderr,
                )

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


@pytest.mark.parametrize(
    ("placed", "missing"),
    [
        pytest.param(_IC, True, id="IC1-restored-package"),
        pytest.param(_IC, False, id="IC0-package-present"),
        pytest.param(_IP, True, id="IP1-restored-path-entry"),
        pytest.param(_IP, False, id="IP0-path-entry-present"),
    ],
)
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


@pytest.mark.parametrize("commit", [pytest.param(False, id="FL"), pytest.param(True, id="FLC")])
@pytest.mark.parametrize(
    "link",
    [pytest.param(_REMOVED_LINK, id="link-in-removed-output"), pytest.param(_KEPT_LINK, id="kept")],
)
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


def _helper_mw_byname(
    directory: pathlib.Path,
    *,
    t_imports: bool,
    present: bool,
    env: dict[str, str | None] | None = None,
) -> pathlib.Path:
    """p/t, p/u, p/s, each locked, where p/u writes package ``pkg`` into its directory output,
    which ``gen_pkg`` names (a link at the project root, or, with ``env``, setuptools' editable
    finder that environment installs), and p/s imports ``gen_pkg`` in its body; p/s committed,
    and p/t too where it imports ``gen_pkg`` (``t_imports``), while ``pkg`` was missing, so each
    of their manifest-cache rows names ``gen_pkg`` by name, found nowhere. ``pkg`` stays
    missing, for p/u to restore in the run, unless ``present``."""
    root, _ = helpers.git_project(directory)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed\n")
    body = "    import gen_pkg\n\n    return raw + str(gen_pkg.VALUE)\n"
    (root / "pipeline.py").write_text(
        _MW_BYNAME.replace("T_BODY\n", body if t_imports else "    return raw\n")
    )
    (root / _MW_PKG).parent.mkdir(parents=True)
    if env is None:
        (root / _MW_LINK).symlink_to(_MW_PKG, target_is_directory=True)
    if t_imports:
        (root / "data" / "p" / "t.txt").write_text("seed\n")
        helpers.ok(_helper_pivot(root, "commit", "p/t", extra_env=env))
    helpers.ok(_helper_pivot(root, "repro", "--jsonl", "p/u", extra_env=env))
    assert (root / _MW_PKG / "__init__.py").read_text() == "VALUE = 1\n"
    held = directory / "held-pkg"
    os.rename(root / _MW_PKG, held)
    (root / "data" / "p" / "s.txt").write_text("x")
    helpers.ok(_helper_pivot(root, "commit", _S, extra_env=env))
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


# The runs each MW row predicts: plain `pivot repro`, and each body-import family
_MW_FAMILIES = {"plain": ("repro",), **_FAMILIES}


def _helper_family_predictions(
    root: pathlib.Path, family: str, env: dict[str, str | None] | None = None
) -> dict[str, _Prediction]:
    """Each prediction of `family`'s run: for plain `pivot repro` with no environment of its
    own, every surface (`_helper_ordinary_predictions`); else its dry run and `--explain`."""
    if family == "plain" and env is None:
        return _helper_ordinary_predictions(root)
    return _helper_command_predictions(root, _MW_FAMILIES[family], env or {})


def _helper_row_origins(root: pathlib.Path, stage: str) -> list[dict[str, object]]:
    """Where each manifest-cache row of ``stage`` recorded each module named by name (``o``)."""
    with state.StateDB(root / ".pivot", readonly=True) as db:
        rows = db.iter_prefix(f"sm:{stage}\0".encode())
    return [cast("dict[str, object]", json.loads(value)["o"]) for _key, value in rows]


def _helper_names_absent(root: pathlib.Path, stage: str, module: str) -> bool:
    """Whether a manifest-cache row of ``stage`` names ``module`` by name, found nowhere."""
    return any(module in row and row[module] is None for row in _helper_row_origins(root, stage))


@pytest.mark.parametrize("family", list(_MW_FAMILIES))
@pytest.mark.parametrize(
    ("t_imports", "present"),
    [
        pytest.param(True, False, id="MW1-named-before-the-restore"),
        pytest.param(True, True, id="MW0-present"),
        pytest.param(False, False, id="MW0T-restored-behind-a-root-link"),
        pytest.param(False, True, id="MW0T0-present"),
    ],
)
def test_a_module_a_stage_restores_behind_a_root_link_is_located_after_the_restore(
    tmp_path: pathlib.Path, t_imports: bool, present: bool, family: str
) -> None:
    """p/s imports ``gen_pkg``, a link at the project root to the package p/u's restore brings
    back after p/t's turn: the run refuses p/s once that restore ran, though p/t named
    ``gen_pkg`` while it was missing earlier in the same run (``MW1``), and every prediction
    refuses it as the run does, resolving the link through its view of p/u's restore. Each
    control keeps the package on the disk, where p/t naming it is refused first."""
    root = _helper_mw_byname(tmp_path, t_imports=t_imports, present=present)
    predictions = _helper_family_predictions(root, family)
    assert os.path.lexists(root / _MW_PKG) == present, "a prediction wrote"

    ran = _helper_run(root, _MW_FAMILIES[family])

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
    ``data/p/u`` stays missing, for p/u to restore in the run, unless ``present``."""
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


@pytest.mark.parametrize("family", list(_MW_FAMILIES))
@pytest.mark.parametrize(
    ("t_imports", "present", "packaged"),
    [
        pytest.param(True, False, True, id="MW1D-named-before-the-restore"),
        pytest.param(True, True, True, id="MW0D-present"),
        pytest.param(False, False, True, id="MW0TD-restored-alone"),
        pytest.param(True, False, False, id="MW1DN-under-unimported-namespaces"),
        pytest.param(False, True, False, id="MW0DN-present-under-namespaces"),
    ],
)
def test_a_dotted_module_a_stage_restores_is_located_after_the_restore(
    tmp_path: pathlib.Path, t_imports: bool, present: bool, packaged: bool, family: str
) -> None:
    """p/s imports ``data.p.u.pkg``, in the package p/u's restore brings back after p/t's turn:
    the run refuses p/s once that restore ran, though p/t named the module while it was missing
    earlier in the same run (``MW1D``), as every prediction does through its view of p/u's
    restore, also where ``data`` and ``data.p`` are namespace packages this process never
    imported (``MW1DN``); the controls keep the package on the disk, or have no earlier stage
    name it."""
    root = _helper_mw_dotted(tmp_path, t_imports=t_imports, present=present, packaged=packaged)
    predictions = _helper_family_predictions(root, family)
    assert os.path.lexists(root / _MD_PACKAGE) == present, "a prediction wrote"

    ran = _helper_run(root, _MW_FAMILIES[family])

    _helper_assert_mw(ran, root / _MD_PACKAGE, _MD_REFUSAL, t_imports=t_imports, present=present)
    _helper_assert_predictions(predictions, ran, _S)


@pytest.mark.parametrize("family", list(_MW_FAMILIES))
@pytest.mark.parametrize(
    ("t_applies", "link", "outcome"),
    [
        pytest.param(True, _MW_INSIDE, "run", id="MW1F-resolved-before-the-restore"),
        pytest.param(False, _MW_INSIDE, "run", id="MW0FT-resolved-after-it-alone"),
        pytest.param(True, _MW_OUTSIDE, "skip", id="MW0F-link-kept"),
    ],
)
def test_a_function_file_a_stage_restore_unlinks_is_named_by_the_link_after_it(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    t_applies: bool,
    link: str,
    outcome: str,
    family: str,
) -> None:
    """p/s names ``double`` by its file, reached through a link inside p/u's directory output,
    which p/u's restore removes after p/t's turn: the run names it by the link's own path once
    the restore ran, though p/t resolved the link earlier in the same run, and so runs p/s, as
    every prediction does; through a link outside every output, p/s skips."""
    root, _ = projects.git_project(
        f"mw-path-{t_applies}-{'inside' if link == _MW_INSIDE else 'outside'}",
        functools.partial(_helper_mw_path, t_applies=t_applies, link=link),
        tmp_path,
    )
    predictions = _helper_family_predictions(root, family)
    assert (root / link).is_symlink(), "a prediction wrote"

    ran = _helper_run(root, _MW_FAMILIES[family])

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


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(True, id="WS1-namesake-restored"),
        pytest.param(False, id="WS0-namesake-present"),
    ],
)
def test_a_module_every_interpreter_imports_at_startup_is_confirmed_beside_a_restored_namesake(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, missing: bool, family: str
) -> None:
    """Every prediction decides p/use as the run does where the start restores a root namesake
    of a module every interpreter's startup imports: the confirming interpreter reports the
    startup module, the one this process holds, so neither refuses p/use, which skips."""
    root, _ = projects.git_project("startup", _helper_startup_seed, tmp_path)
    env = _helper_startup_env(tmp_path)
    if missing:
        (root / f"{_STARTUP}.py").unlink()
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env)
    assert (root / f"{_STARTUP}.py").exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command, env)

    assert (root / f"{_STARTUP}.py").read_text() == 'TAG = "root\\n"\n'
    assert ran[_USE].outcome == "skip", ran.events
    _helper_assert_predictions(predictions, ran, _USE)


def _helper_editable_env(
    directory: pathlib.Path,
    mapping: dict[str, str],
    *,
    redirector: bool = False,
    namespaces: dict[str, list[str]] | None = None,
) -> dict[str, str | None]:
    """The environment of every command of an editable install: a ``sitecustomize`` on
    ``PYTHONPATH`` adds a site directory holding setuptools' editable finder for ``mapping``
    (each name to its path without a suffix) and ``namespaces``, or editables' redirecting
    finder (``redirector``: each name to its file), and the ``.pth`` file that installs it, so
    each interpreter, the program that runs Pivot and its workers included, has the finder."""
    startup = directory / "startup"
    startup.mkdir()
    site = startup / "site-packages"
    customize = (
        setuptools_editable.redirector_site_directory(site, mapping)
        if redirector
        else setuptools_editable.site_directory(site, "gen", mapping, namespaces)
    )
    (startup / "sitecustomize.py").write_text(customize)
    return {"PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")])}


def _helper_editable_project(
    directory: pathlib.Path, *, locked: bool, missing: bool, redirector: bool = False
) -> tuple[pathlib.Path, dict[str, str | None]]:
    """p/use, which imports ``gen_mod`` in its body, where an editable finder alone (setuptools',
    or editables' where ``redirector``) maps ``gen_mod`` to ``src/gen_mod.py``, outside
    ``sys.path``; that file tracked, deleted where ``missing``; for a ``locked`` form, p/use
    committed first, with no ``gen_mod`` anywhere, so its lock and manifest-cache row name it by
    name. The project and the environment each command runs with."""
    root = directory / "project"
    mapped = root / "src" / (f"{_MODULE}.py" if redirector else _MODULE)
    env = _helper_editable_env(directory, {_MODULE: str(mapped)}, redirector=redirector)
    helpers.git_project(directory)
    (root / "pipeline.py").write_text(_USE_CODE)
    if locked:
        output = root / "data" / "p" / "use.txt"
        output.parent.mkdir(parents=True)
        output.write_text("1")
        helpers.ok(_helper_pivot(root, "commit", _USE, extra_env=env))
    (root / "src").mkdir()
    (root / "src" / f"{_MODULE}.py").write_text(_BODY)
    helpers.ok(_helper_pivot(root, "track", f"src/{_MODULE}.py", extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))
    if missing:
        (root / "src" / f"{_MODULE}.py").unlink()
    return root, env


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    ("locked", "missing", "redirector"),
    [
        pytest.param(False, True, False, id="ED1-mapped-file-restored"),
        pytest.param(False, False, False, id="ED0-mapped-file-present"),
        pytest.param(True, True, False, id="EDL-locked-mapped-file-restored"),
        pytest.param(True, False, False, id="EDL0-locked-mapped-file-present"),
        pytest.param(False, True, True, id="EE1-redirected-file-restored"),
        pytest.param(False, False, True, id="EE0-redirected-file-present"),
    ],
)
def test_predictions_find_a_module_an_editable_finder_maps_as_the_start_restores_it(
    tmp_path: pathlib.Path, locked: bool, missing: bool, redirector: bool, family: str
) -> None:
    """Every prediction refuses p/use as the run does once its start restored the file an
    editable finder maps ``gen_mod`` to: through its view setuptools' finder's table finds the
    restored file, also behind a cached manifest that named ``gen_mod`` by name; editables'
    finder, asked as it is, answers whether or not the file stands, for the run as for them."""
    root, env = _helper_editable_project(
        tmp_path, locked=locked, missing=missing, redirector=redirector
    )
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env)
    assert (root / "src" / f"{_MODULE}.py").exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command, env)

    assert (root / "src" / f"{_MODULE}.py").read_text() == _BODY
    assert ran[_USE].outcome == "cannot_run", ran.events
    assert _REFUSAL in _helper_reason(ran, _USE), ran.events
    _helper_assert_predictions(predictions, ran, _USE)


_EDR_SEED = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"g.txt": "g"}


@stage
def cut(entry: str) -> Annotated[dict[str, str], directory]:
    return {"gen_mod/__init__.py": "VALUE = 1\\n"}


with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""
_EDR_CODE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"g.txt": "g"}


@stage
def cut() -> str:
    return "unmapped\\n"


@stage
def use(note: str) -> str:
    try:
        import gen_mod
    except ImportError:
        return "absent"
    return note + str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    plan()
    use(cut())
"""
_EDR_INSTANCE = "data/p/cut@g"


def _helper_editable_orphan(
    directory: pathlib.Path, *, removed: bool
) -> tuple[pathlib.Path, dict[str, str | None]]:
    """p/cut mapped over p/plan's ``g.txt`` wrote package ``gen_mod`` into instance p/cut@g's
    output; then p/cut is no longer mapped, so the run's start removes that old instance, and
    p/use, which reads p/cut's output, imports ``gen_mod`` in its body, returning "absent" where
    no module is found. The unmapped p/cut is committed by hand, so the run takes it and decides
    p/use after it, and no refusal of p/use stops p/cut. Where ``removed``, setuptools' editable
    finder maps ``gen_mod`` into p/cut@g's output; else to a package outside every removed path.
    The project and the environment each command runs with."""
    root = directory / "project"
    mapped = root / (_EDR_INSTANCE if removed else "edsrc")
    env = _helper_editable_env(directory, {_MODULE: str(mapped / _MODULE)})
    helpers.git_project(directory)
    (root / "pipeline.py").write_text(_EDR_SEED)
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))
    assert (root / _EDR_INSTANCE / _MODULE / "__init__.py").is_file()
    if not removed:
        (mapped / _MODULE).mkdir(parents=True)
        (mapped / _MODULE / "__init__.py").write_text(_BODY)
    (root / "pipeline.py").write_text(_EDR_CODE)
    (root / "data" / "p" / "cut.txt").write_text("unmapped\n")
    helpers.ok(_helper_pivot(root, "commit", "p/cut", extra_env=env))
    assert (root / _EDR_INSTANCE / _MODULE / "__init__.py").is_file()
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "unmapped"))
    return root, env


@pytest.mark.parametrize("family", list(_MW_FAMILIES))
@pytest.mark.parametrize(
    "removed",
    [pytest.param(True, id="EDR-mapped-package-removed"), pytest.param(False, id="EDR0-kept")],
)
def test_a_module_an_editable_finder_maps_into_a_removed_instance_is_gone_for_every_prediction(
    tmp_path: pathlib.Path, removed: bool, family: str
) -> None:
    """p/use imports ``gen_mod``, which setuptools' editable finder maps into the output of old
    instance p/cut@g, which the run's start removes: the run finds no module once the removal
    ran and runs p/use, and so does every prediction, the finder's table read through its view
    of the removal; mapped outside every removed path, p/use is refused by both."""
    root, env = _helper_editable_orphan(tmp_path, removed=removed)
    predictions = _helper_family_predictions(root, family, env)
    assert (root / _EDR_INSTANCE).is_dir(), "a prediction wrote"

    ran = _helper_run(root, _MW_FAMILIES[family], env)

    assert not os.path.lexists(root / _EDR_INSTANCE), "the run kept the old instance's output"
    if removed:
        assert ran[_USE].outcome == "run", ran.events
        assert (root / "data" / "p" / "use.txt").read_text() == "absent"
    else:
        assert ran[_USE].outcome == "cannot_run", ran.events
    _helper_assert_predictions(predictions, ran, _USE)


@pytest.mark.parametrize(
    "present",
    [pytest.param(False, id="EDM-mapped-package-restored"), pytest.param(True, id="EDM0-present")],
)
def test_a_module_an_editable_finder_maps_into_a_stage_restore_is_located_after_it(
    tmp_path: pathlib.Path, present: bool
) -> None:
    """p/s imports ``gen_pkg``, which setuptools' editable finder maps to the package p/u's
    restore brings back after p/t's turn: the run refuses locked p/s once that restore ran, and
    every prediction refuses it as the run does, the finder's table read through its view of
    p/u's restore; the control keeps the package on the disk."""
    env = _helper_editable_env(tmp_path, {"gen_pkg": str(tmp_path / "project" / _MW_PKG)})
    root = _helper_mw_byname(tmp_path, t_imports=False, present=present, env=env)
    predictions = _helper_command_predictions(root, ("repro",), env)
    assert os.path.lexists(root / _MW_PKG) == present, "a prediction wrote"

    ran = _helper_run(root, ("repro",), env)

    _helper_assert_mw(ran, root / _MW_PKG, _MW_REFUSAL, t_imports=False, present=present)
    _helper_assert_predictions(predictions, ran, _S)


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


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(True, id="WN1-namesake-restored"),
        pytest.param(False, id="WN0-namesake-present"),
    ],
)
def test_a_held_module_no_startup_imports_is_placed_through_the_view_beside_a_restored_namesake(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, missing: bool, family: str
) -> None:
    """Every prediction refuses p/use as the run does where the start restores a root namesake of
    a library module this process holds and no interpreter's startup imports: the confirming
    interpreter, which reads the disk before the restore, finds the held module, so the
    prediction takes the place its view gives (the root file), as the run's interpreter finds it
    once the restore ran."""
    root, _ = projects.git_project("held-namesake", _helper_held_namesake_seed, tmp_path)
    if missing:
        (root / "yaml.py").unlink()
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, {})
    assert (root / "yaml.py").exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command)

    assert (root / "yaml.py").read_text() == _ROOT_YAML
    assert ran[_USE].outcome == "cannot_run", ran.events
    assert "in this process, but a worker would import" in _helper_reason(ran, _USE), ran.events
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


def _helper_ens_project(
    directory: pathlib.Path, *, missing: bool, seeded: bool
) -> tuple[pathlib.Path, dict[str, str | None]]:
    """p/use, which imports ``gen_ns.sub.mod`` in its body, where setuptools' editable finder
    for a namespace layout alone reaches it: ``gen_ns`` mapped to ``nsroot/ns_impl``, which has
    no ``__init__`` at either level, both packages named as namespaces, so its namespace finder's
    hook takes its placeholder entry of ``sys.path``. ``mod.py`` tracked and committed, deleted
    where ``missing``; where ``seeded``, p/use committed by hand after that, so its lock and its
    manifest-cache row name ``gen_ns.sub.mod`` by name with no origin while the file is absent.
    The project and the environment each command runs with."""
    root = directory / "project"
    impl = root / "nsroot" / "ns_impl"
    env = _helper_editable_env(
        directory, {"gen_ns": str(impl)}, namespaces={"gen_ns": [], "gen_ns.sub": []}
    )
    helpers.git_project(directory)
    (root / "pipeline.py").write_text(_ENS_CODE)
    (impl / "sub").mkdir(parents=True)
    (root / _ENS_FILE).write_text(_BODY)
    helpers.ok(_helper_pivot(root, "track", _ENS_FILE, extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))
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
    return root, env


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    ("missing", "seeded", "order"),
    [
        pytest.param(True, False, ("dry_run", "explain"), id="ENS1-restored"),
        pytest.param(True, False, ("explain", "dry_run"), id="ENSX-restored-explain-first"),
        pytest.param(True, False, ("dry_run",), id="ENSD-restored-dry-run-only"),
        pytest.param(True, True, ("dry_run", "explain"), id="ENSC-restored-behind-a-commit"),
        pytest.param(False, False, ("dry_run", "explain"), id="ENS0-present"),
        pytest.param(False, True, ("dry_run", "explain"), id="ENSC0-present-commit"),
    ],
)
def test_a_module_under_setuptools_namespaces_is_refused_after_any_earlier_command(
    tmp_path: pathlib.Path, missing: bool, seeded: bool, order: tuple[str, ...], family: str
) -> None:
    """Every prediction refuses p/use as the run does, whichever commands ran before it in the
    same project: a manifest-cache row an earlier command left, which recorded that no user
    module ``gen_ns.sub.mod`` stood while its file was absent, is taken again only where that
    lookup, asked again, still finds none, so the run, after its start restored the file, and
    each prediction through its view refuse the body import."""
    root, env = _helper_ens_project(tmp_path, missing=missing, seeded=seeded)
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env, order)
    assert (root / _ENS_FILE).exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command, env)

    assert (root / _ENS_FILE).read_text() == _BODY
    assert ran[_USE].outcome == "cannot_run", ran.events
    assert _ENS_REFUSAL in _helper_reason(ran, _USE), ran.events
    _helper_assert_predictions(predictions, ran, _USE)


_HELD_FAMILIES = {
    "repro": ("repro",),
    "keep_going": ("repro", "--keep-going"),
    "leave_out": ("repro", "--all", "--keep-going"),
}
_NO_DIRECTORY = "but a worker would import a namespace package in no directory"


def _helper_hold_env(
    directory: pathlib.Path, held: str, entries: list[pathlib.Path]
) -> dict[str, str | None]:
    """The environment of every command: ``entries`` on ``PYTHONPATH``, and a ``sitecustomize``
    that imports module ``held`` at startup in a process the ``pivot`` command started and in no
    other, neither the interpreter that confirms a worker's imports nor a worker: as a program
    that imported a module before it ran Pivot holds it while its workers do not."""
    startup = directory / "hold"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        "import os\nimport sys\n\n"
        + "if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == 'pivot':\n"
        + f"    import {held}  # noqa: F401\n"
    )
    return {
        "PYTHONPATH": os.pathsep.join(
            [str(startup), *map(str, entries), os.environ.get("PYTHONPATH", "")]
        )
    }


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


@pytest.mark.parametrize("family", list(_HELD_FAMILIES))
@pytest.mark.parametrize(
    "in_output",
    [
        pytest.param(True, id="VN1-portion-in-a-restored-output"),
        pytest.param(False, id="VN0-portion-untouched"),
    ],
)
def test_a_held_namespace_package_is_compared_by_the_portions_the_run_computes(
    tmp_path: pathlib.Path, in_output: bool, family: str
) -> None:
    """The program that runs Pivot holds namespace package ``vrns`` with portions in ``liba``
    and in a second directory, and p/use covers it. Where that directory is p/mk's output,
    which the run restores before p/use, so the restore removes the portion, every prediction
    compares the worker's place with the portions the run computes again after that write, as
    the run does, and none refuses p/use; where the restore touches no portion, the same."""
    root, _ = helpers.git_project(tmp_path)
    liba = tmp_path / "liba"
    (liba / "vrns").mkdir(parents=True)
    (liba / "vrns" / "x.py").write_text("def f():\n    return 'x'\n")
    second = root / "data" / "p" / "mk" if in_output else tmp_path / "libb"
    if not in_output:
        (second / "vrns").mkdir(parents=True)
        (second / "vrns" / "bmod.py").write_text("VALUE = 1\n")
    env = _helper_hold_env(tmp_path, "vrns", [liba, second])
    (root / "pipeline.py").write_text(_VN_CODE)
    command = _HELD_FAMILIES[family]
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))
    if in_output:
        (second / "vrns").mkdir()
        (second / "vrns" / "bmod.py").write_text("VALUE = 1\n")
    else:
        other = root / "data" / "p" / "mk" / "other.txt"
        other.unlink()
        other.write_text("edited")
    predictions = _helper_command_predictions(root, command, env)

    ran = _helper_run(root, command, env)

    assert not (root / "data" / "p" / "mk" / "vrns").exists()
    assert (root / "data" / "p" / "mk" / "other.txt").read_text() == "o"
    assert ran[_USE].outcome == "skip", ran.events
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


@pytest.mark.parametrize("family", list(_HELD_FAMILIES))
@pytest.mark.parametrize(
    "zipped", [pytest.param(True, id="ZN1-zip-archive"), pytest.param(False, id="ZN0-directory")]
)
def test_a_held_namespace_package_in_a_zip_archive_keeps_its_portion(
    tmp_path: pathlib.Path, zipped: bool, family: str
) -> None:
    """The program that runs Pivot holds namespace package ``zns``, whose portion is inside a
    zip archive on ``PYTHONPATH`` (a directory, for the control), and stages use ``zns.mod`` and
    ``zns.inner.deep``, covered and imported in their bodies. A worker would import the same
    package, with its portion inside the archive, so no stage is refused, in any prediction or
    the run."""
    root, _ = helpers.git_project(tmp_path)
    library = tmp_path / ("lib.zip" if zipped else "libdir")
    if zipped:
        with zipfile.ZipFile(library, "w") as archive:
            for directory in ("zns/", "zns/inner/"):
                archive.writestr(directory, "")
            for name, text in _ZN_FILES.items():
                archive.writestr(name, text)
    else:
        for name, text in _ZN_FILES.items():
            (library / name).parent.mkdir(parents=True, exist_ok=True)
            (library / name).write_text(text)
    env = _helper_hold_env(tmp_path, "zns", [library])
    (root / "pipeline.py").write_text(_ZN_CODE)
    command = _HELD_FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env)

    ran = _helper_run(root, command, env)

    for stage in ("p/cov", "p/byname", "p/deep"):
        assert _NO_DIRECTORY not in _helper_reason(ran, stage), ran.events
        assert ran[stage].outcome != "cannot_run", ran.events
        _helper_assert_predictions(predictions, ran, stage)


_EW_CODE = """\
import gen_mod
from pivot import Pipeline, stage


@stage
def use() -> str:
    return str(gen_mod.VALUE)


with Pipeline("p") as pipeline:
    use()
"""


def _helper_editable_held_project(
    directory: pathlib.Path, *, missing: bool
) -> tuple[pathlib.Path, dict[str, str | None]]:
    """p/use, which reads ``gen_mod``: the program that runs Pivot holds it from a library file
    that no worker's ``sys.path`` reaches, while setuptools' editable finder maps ``gen_mod`` to
    ``src/gen_mod.py``, tracked and deleted where ``missing``, which a worker imports. The
    project and the environment each command runs with."""
    root = directory / "project"
    env = _helper_editable_env(directory, {_MODULE: str(root / "src" / _MODULE)})
    held = directory / "held" / "site-packages" / f"{_MODULE}.py"
    held.parent.mkdir(parents=True)
    held.write_text("VALUE = 2\n")
    with (directory / "startup" / "sitecustomize.py").open("a") as customize:
        customize.write(
            "import importlib.util\nimport os\nimport sys\n\n"
            + "if len(sys.orig_argv) > 1 and os.path.basename(sys.orig_argv[1]) == 'pivot':\n"
            + f"    _spec = importlib.util.spec_from_file_location({_MODULE!r}, {str(held)!r})\n"
            + "    _held = importlib.util.module_from_spec(_spec)\n"
            + "    _spec.loader.exec_module(_held)\n"
            + f"    sys.modules[{_MODULE!r}] = _held\n"
        )
    helpers.git_project(directory)
    (root / "pipeline.py").write_text(_EW_CODE)
    (root / "src").mkdir()
    (root / "src" / f"{_MODULE}.py").write_text(_BODY)
    helpers.ok(_helper_pivot(root, "track", f"src/{_MODULE}.py", extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))
    if missing:
        (root / "src" / f"{_MODULE}.py").unlink()
    return root, env


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    "missing",
    [pytest.param(True, id="EW1-mapped-file-restored"), pytest.param(False, id="EW0-present")],
)
def test_a_held_module_an_editable_finder_maps_elsewhere_is_refused_as_the_start_restores_it(
    tmp_path: pathlib.Path, missing: bool, family: str
) -> None:
    """Every prediction refuses p/use as the run does where the module the program holds is not
    the one a worker imports: the worker's lookup, which asks setuptools' editable finder, finds
    the file its table maps ``gen_mod`` to once the start restored it, through each
    prediction's view as in the run, though the disk lacks it before the restore."""
    root, env = _helper_editable_held_project(tmp_path, missing=missing)
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env)
    assert (root / "src" / f"{_MODULE}.py").exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command, env)

    assert (root / "src" / f"{_MODULE}.py").read_text() == _BODY
    assert ran[_USE].outcome == "cannot_run", ran.events
    assert "in this process, but a worker would import" in _helper_reason(ran, _USE), ran.events
    _helper_assert_predictions(predictions, ran, _USE)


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


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    "missing",
    [pytest.param(True, id="ZT1-archive-restored"), pytest.param(False, id="ZT0-present")],
)
def test_a_module_in_a_zip_archive_the_start_restores_is_refused_by_every_prediction(
    tmp_path: pathlib.Path, missing: bool, family: str
) -> None:
    """p/use imports ``zmod`` in its body, a module of the tracked zip archive ``lib.zip`` on
    ``PYTHONPATH``, which the start restores where it is missing: through each prediction's view
    zipimport reads the restored archive's cache object, so every prediction refuses p/use as
    the run does once the archive stands."""
    root, _ = helpers.git_project(tmp_path)
    archive = root / "lib.zip"
    _helper_zip(archive)
    env: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join([str(archive), os.environ.get("PYTHONPATH", "")])
    }
    (root / "pipeline.py").write_text(_ZIP_CODE)
    helpers.ok(_helper_pivot(root, "track", "lib.zip", extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))
    if missing:
        archive.unlink()
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env)
    assert archive.exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command, env)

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


@pytest.mark.parametrize("family", list(_HELD_FAMILIES))
@pytest.mark.parametrize(
    "in_output",
    [
        pytest.param(True, id="ZD1-archive-in-a-restored-output"),
        pytest.param(False, id="ZD0-archive-untouched"),
    ],
)
def test_a_zip_archive_a_restore_of_the_run_deletes_has_no_finder_for_any_prediction(
    tmp_path: pathlib.Path, in_output: bool, family: str
) -> None:
    """``lib.zip`` on ``PYTHONPATH``, holding module ``zmod`` that p/use imports in its body,
    appears after p/use ran without it. Where it lies inside p/mk's directory output, the run
    restores that output before p/use, which deletes the archive, so the run finds no module
    and skips p/use, and so does every prediction, the archive having no finder through its
    view; where it lies elsewhere, both refuse p/use."""
    root, _ = helpers.git_project(tmp_path)
    archive = (root / "data" / "p" / "mk" if in_output else tmp_path / "libz") / "lib.zip"
    env: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join([str(archive), os.environ.get("PYTHONPATH", "")])
    }
    (root / "pipeline.py").write_text(_ZIP_REMOVED_CODE)
    command = _HELD_FAMILIES[family]
    helpers.ok(_helper_pivot(root, "repro", extra_env=env))
    assert (root / "data" / "p" / "use.txt").read_text() == "absent1"
    _helper_zip(archive)
    predictions = _helper_command_predictions(root, command, env)

    ran = _helper_run(root, command, env)

    assert archive.exists() != in_output
    if in_output:
        assert ran[_USE].outcome == "skip", ran.events
    else:
        assert ran[_USE].outcome == "cannot_run", ran.events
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


@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(
    "missing",
    [pytest.param(True, id="NB1-nbpy-file-restored"), pytest.param(False, id="NB0-present")],
)
def test_a_module_a_filesystem_finder_takes_by_its_own_suffix_is_refused_as_the_start_restores_it(
    tmp_path: pathlib.Path, missing: bool, family: str
) -> None:
    """Every interpreter has a path hook ahead of Python's that makes a filesystem finder also
    loading `.nbpy` files, and p/use imports ``gen_mod`` in its body, whose tracked file
    ``gen_mod.nbpy`` the start restores where it is missing: through each prediction's view
    that finder tries its own suffixes, so every prediction refuses p/use as the run does."""
    root, _ = helpers.git_project(tmp_path)
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_NBPY_HOOK)
    env: dict[str, str | None] = {
        "PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")])
    }
    (root / "pipeline.py").write_text(_USE_CODE)
    (root / f"{_MODULE}.nbpy").write_text(_BODY)
    helpers.ok(_helper_pivot(root, "track", f"{_MODULE}.nbpy", extra_env=env))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, agreement._home(root), "git", "commit", "-qm", "tracked"))
    if missing:
        (root / f"{_MODULE}.nbpy").unlink()
    command = _FAMILIES[family]
    predictions = _helper_command_predictions(root, command, env)
    assert (root / f"{_MODULE}.nbpy").exists() != missing, "a prediction wrote"

    ran = _helper_run(root, command, env)

    assert (root / f"{_MODULE}.nbpy").read_text() == _BODY
    assert ran[_USE].outcome == "cannot_run", ran.events
    assert _REFUSAL in _helper_reason(ran, _USE), ran.events
    _helper_assert_predictions(predictions, ran, _USE)
