"""A ``@no_fingerprint`` stage's code file that no module load recorded is one its run's
fingerprint reads from the disk, as the run's start leaves it: a prediction reads it through the
walk's view (``code_files.current``), not on the disk before that start, though the stage's
fingerprint, cached from the disk before it, holds the file's bytes. A code file inside an old
instance's output, which the start removes, fails the stage in the run, and every prediction
names that failure; a code file the start leads to another file, by removing a link that a
``..`` follows, in the path or in a link's target, is that other file in the run's fingerprint,
and in every prediction's; a code file the start restores (``--checkout-missing``) takes the
restore's digest in every prediction. A watch or serve session, whose start fingerprints every
stage before that removal, decides the stage in its run as a one-shot run does, as its
predictions say.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import anyio
import pytest

from pivot.engine import agent_rpc, engine, sinks, sources
from pivot.engine import types as engine_types
from pivot.storage import cache
from tests import helpers
from tests.cli import test_forms_through_view as forms_view
from tests.cli import test_removal_read_view as removal_view
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import pathlib

    from pivot.engine.types import StageCompleted
    from pivot.registry import PipelineLike


class _Row(NamedTuple):
    """q/n's ``code_deps`` entry (``declared``), the symlinks the test adds (``links``: each
    path, relative to the project root, with its target as written), whether pipeline.py imports
    the module ``declared`` names (``recorded``), whether trk/, holding helper.txt, is tracked
    (``tracked``), and a second ``code_deps`` entry, a file the test removes once q/n ran
    (``missing``)."""

    declared: str
    links: tuple[tuple[str, str], ...] = ()
    recorded: bool = False
    tracked: bool = False
    missing: str | None = None


# q/T@x's own output file, which the start removes with data/q/T@x
_OWN = _Row("data/q/T@x/own.txt")
# q/T@x's own output file, then data/raw/gone.txt, which the disk lacks before the start
_OWN_THEN_GONE = _Row("data/q/T@x/own.txt", missing="data/raw/gone.txt")
# A '..' after a link inside data/q/T@x: other/helper.txt before the start removes the link, the
# missing data/q/T@x/helper.txt after
_THROUGH_A_LINK = _Row(
    "data/q/T@x/lnk/../helper.txt", links=(("data/q/T@x/lnk", "../../../other/sub"),)
)
# A file of the user's, which no removal reaches
_USERS = _Row("data/raw/helper.txt")
# A '..' after a link of the user's, outside every instance output: other/helper.txt throughout
_THROUGH_A_USERS_LINK = _Row(
    "data/raw/lnk/../helper.txt", links=(("data/raw/lnk", "../../other/sub"),)
)
# A module pipeline.py loaded from data/q/T@x: the fingerprint reads its bytes from the record of
# that load, not from the disk, so the start's removal of the file fails nothing
_RECORDED = _Row("data/q/T@x/recorded_helper.py", recorded=True)
# Two '..' after a link inside data/q/T@x: the user's helper.txt at the project root before the
# start removes the link, and the user's data/q/helper.txt, of other bytes, after
_DOTDOT_PAST_THE_INSTANCE = _Row(
    "data/q/T@x/lnk/../../helper.txt", links=(("data/q/T@x/lnk", "../../../other/sub"),)
)
# Through data/raw/lnk, whose target ../q/T@x/in/../.. holds a link inside data/q/T@x to
# other/deep/er: the user's other/helper.txt before the start removes that link, and the user's
# data/q/helper.txt after, under the one key data/raw/lnk/helper.txt
_DOTDOT_IN_A_LINK_TARGET = _Row(
    "data/raw/lnk/helper.txt",
    links=(("data/q/T@x/in", "../../../other/deep/er"), ("data/raw/lnk", "../q/T@x/in/../..")),
)
# trk/helper.txt in trk/, a tracked directory, which the test removes from the disk
_TRACKED = _Row("trk/helper.txt", tracked=True)

# The test process loads pipeline.py too (stage_decisions), so the flag is put back after the
# import: a later test in that process writes bytecode.
_LOADS_THE_RECORDED_HELPER = (
    "import sys\n\n"
    + "_writes_bytecode = sys.dont_write_bytecode\n"
    + "sys.dont_write_bytecode = True\n"
    + 'sys.path.insert(0, str(pathlib.Path(__file__).parent / "data" / "q" / "T@x"))\n'
    + "import recorded_helper  # noqa: E402, F401\n\n"
    + "sys.dont_write_bytecode = _writes_bytecode\n\n\n"
)

# The longest a watch session of these tests runs before it answers or ends, in seconds
_SESSION_TIMEOUT = 60


def _failed(declared: str) -> str:
    """The reason the run's fingerprint fails q/n with where its code file ``declared`` is
    missing."""
    return f"Stage 'q/n': fingerprinting failed: code file not found: {declared}"


def _pipeline(row: _Row) -> str:
    """q/T no longer mapped (a plot), and the ``@no_fingerprint`` stage q/n, which reads
    data/raw/seed.txt and declares ``row``'s code files."""
    code_deps = [row.declared] if row.missing is None else [row.declared, row.missing]
    return (
        removal_view._HEADER
        + "from pivot import no_fingerprint\n\n\n"
        + (_LOADS_THE_RECORDED_HELPER if row.recorded else "")
        + "@stage\n"
        + f"def T(entries: dict[str, int]) -> {removal_view._PLOT}:\n"
        + '    return {"t": len(entries)}\n\n\n'
        + "@stage\n"
        + f"@no_fingerprint(code_deps={code_deps!r})\n"
        + "def n(raw: str) -> str:\n"
        + "    return raw.upper()\n\n\n"
        + 'with Pipeline("q") as pipeline:\n'
        + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
        + '    n(pipeline.input("seed.txt"))\n'
    )


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, removal_view._PROJECTS)


def _build(projects: helpers.SharedProjects, row: _Row, directory: pathlib.Path) -> None:
    """q/T was mapped over key x, so q/T@x wrote the directory data/q/T@x holding own.txt; q/T is
    now plain, so the start of a run of every stage removes q/T@x. q/n, with ``row``'s code
    files, ran alone, which removes no instance, and committed its lock. The user's files
    helper.txt, data/raw/helper.txt, data/q/helper.txt and other/helper.txt stand beside the
    directories other/sub and other/deep/er. The project lies in ``directory`` as
    ``helpers.git_project`` lays it out."""
    root = removal_view._project(projects, directory, removal_view._Q_MAPPED, {"x": 1})
    (root / "helper.txt").write_text("user helper\n")
    raw = root / "data" / "raw"
    (raw / "seed.txt").write_text("seed\n")
    (raw / "helper.txt").write_text("user helper\n")
    other = root / "other"
    (other / "sub").mkdir(parents=True)
    (other / "deep" / "er").mkdir(parents=True)
    (other / "helper.txt").write_text("user helper\n")
    instance = root / "data" / "q" / "T@x"
    removal_view._placed(
        instance.parent, lambda: (instance.parent / "helper.txt").write_text("q helper\n")
    )
    for path, target in row.links:
        link = root / path
        removal_view._placed(link.parent, functools.partial(link.symlink_to, target))
    if row.recorded:
        removal_view._placed(
            instance, lambda: (instance / "recorded_helper.py").write_text("VALUE = 1\n")
        )
    if row.tracked:
        (root / "trk").mkdir()
        (root / "trk" / "helper.txt").write_text("tracked helper\n")
        helpers.ok(agreement._cli(root, "track", "trk"))
    if row.missing is not None:
        (root / row.missing).write_text("gone\n")
    (root / "pipeline.py").write_text(_pipeline(row))
    agreement._seed(root, "q/n")
    if row.missing is not None:
        (root / row.missing).unlink()
    assert os.path.exists(root / row.declared), "q/n's code file stands before the run"
    assert (root / ".pivot" / "stages" / "q" / "T@x.lock").is_file(), "q/n's run removed q/T@x"


def _project(projects: helpers.SharedProjects, tmp_path: pathlib.Path, row: _Row) -> pathlib.Path:
    """A copy in ``tmp_path`` of ``row``'s project (``_build``), built once a session."""
    key = hashlib.sha256(repr(row).encode()).hexdigest()[:16]
    build = functools.partial(_build, projects, row)
    root, _ = projects.git_project(f"code-file-{key}", build, tmp_path)
    return root


async def _session_explain(pipeline: PipelineLike, stage: str) -> dict[str, Any]:
    """The RPC `explain` of ``stage`` in a watch or serve session over ``pipeline``, an engine
    with a file watcher, once its startup snapshot is taken: its watcher watches no path and
    nothing asks it to run, so it starts no run."""
    answers = list[agent_rpc.QueryResult]()
    async with engine.Engine(pipeline=pipeline) as eng:
        eng.add_source(sources.FilesystemSource(watch_paths=[]))
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            with anyio.fail_after(_SESSION_TIMEOUT):
                answers.append(await handler.handle_query("explain", {"stage": stage}))
            tg.cancel_scope.cancel()
    (answer,) = answers
    return cast("dict[str, Any]", cast("object", answer))


async def _session_run(pipeline: PipelineLike, stage: str) -> tuple[StageCompleted, dict[str, Any]]:
    """The completion of ``stage`` in the startup run of a watch or serve session over
    ``pipeline``, as `pivot repro --watch` starts one: a run of every stage with the session's
    run options, by an engine with a file watcher that watches no path; and the RPC `explain` of
    ``stage`` in that session once the run has ended."""
    completed: dict[str, StageCompleted] = {}
    answers = list[agent_rpc.QueryResult]()
    async with engine.Engine(pipeline=pipeline) as eng:
        collector = sinks.ResultCollectorSink()
        eng.add_sink(collector)
        eng.add_source(sources.FilesystemSource(watch_paths=[]))
        eng.add_source(
            sources.OneShotSource.from_request(
                eng.session_request(None, force=False, reason="watch:initial")
            )
        )
        handler = agent_rpc.AgentRpcHandler(engine=eng)
        async with anyio.create_task_group() as tg:
            tg.start_soon(functools.partial(eng.run, exit_on_completion=False))
            with anyio.fail_after(_SESSION_TIMEOUT):
                while stage not in completed or eng.state is not engine_types.EngineState.IDLE:
                    await anyio.sleep(0.05)
                    completed = await collector.get_results()
                answers.append(await handler.handle_query("explain", {"stage": stage}))
            tg.cancel_scope.cancel()
    (answer,) = answers
    return completed[stage], cast("dict[str, Any]", cast("object", answer))


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_OWN, id="own-file"),
        pytest.param(_THROUGH_A_LINK, id="dotdot-after-a-link"),
        pytest.param(_OWN_THEN_GONE, id="own-file-then-a-missing-file"),
    ],
)
def test_a_code_file_the_start_removes_fails_the_stage_on_every_surface(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, row: _Row
) -> None:
    """q/n's code file, read from the disk, goes with q/T@x, which the run's start removes:
    the run fails q/n's fingerprint ("code file not found"), on that file even where a later
    code file is missing on the disk before the start, which fails the fingerprint cached
    there. Every prediction names q/n cannot_run in the run's words, with no run key, as the
    run does."""
    root = _project(projects, tmp_path, row)

    predicted, ran = removal_view._agreed(root)

    event = removal_view._assert_worded_as_the_run(predicted, ran, "q/n")
    assert (ran["q/n"], event["reason"]) == (
        agreement.Seen("cannot_run", None, []),
        _failed(row.declared),
    ), event
    assert removal_view._removed(ran) == ["q/T@x"]
    assert not os.path.lexists(root / "data" / "q" / "T@x")


def _file_keys(root: pathlib.Path) -> list[str]:
    """The ``file:`` keys of q/n's lock, sorted."""
    manifest = shared._lock_data(root, "q/n")["code_manifest"]
    return sorted(key for key in manifest if key.startswith("file:"))


def test_a_code_file_the_start_leads_to_another_file_runs_the_stage_on_every_surface(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """q/n's code file data/q/T@x/lnk/../../helper.txt, through the link data/q/T@x/lnk to
    other/sub, is the user's helper.txt at the project root, under that key in q/n's lock. The
    run's start removes q/T@x and the link with it, so the two '..' land on the user's
    data/q/helper.txt: the run's fingerprint records that file under its own key, and the run
    runs q/n. Every prediction, with q/n's fingerprint cached from the disk before that removal,
    gives q/n the run's outcome, run key and words."""
    root = _project(projects, tmp_path, _DOTDOT_PAST_THE_INSTANCE)
    locked = _file_keys(root)

    predicted, ran = removal_view._agreed(root)

    event = removal_view._assert_worded_as_the_run(predicted, ran, "q/n")
    assert (ran["q/n"].outcome, event["reason"]) == ("run", "Code changed"), event
    assert (locked, _file_keys(root)) == (
        ["file:helper.txt", "file:pipeline.py"],
        ["file:data/q/helper.txt", "file:pipeline.py"],
    )
    assert removal_view._removed(ran) == ["q/T@x"]


def test_a_code_file_a_link_target_leads_elsewhere_once_the_start_ran_runs_the_stage(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """q/n's code file data/raw/lnk/helper.txt goes through data/raw/lnk, a link to
    ../q/T@x/in/../.., where data/q/T@x/in, inside q/T@x's output, is a link to other/deep/er:
    the file is the user's other/helper.txt, whose hash q/n's lock records under the key
    file:data/raw/lnk/helper.txt. The run's start removes q/T@x, and that link with it, so the
    path resolves on by name to the user's data/q/helper.txt, of other bytes, under the same
    key: the run's fingerprint hashes that file, and the run runs q/n. Every prediction, with
    q/n's fingerprint cached from the disk before that removal, hashes the file at the path's
    resolution through the removal and gives q/n the run's outcome, run key and words."""
    root = _project(projects, tmp_path, _DOTDOT_IN_A_LINK_TARGET)
    key = "file:data/raw/lnk/helper.txt"
    locked = shared._lock_data(root, "q/n")["code_manifest"][key]

    predicted, ran = removal_view._agreed(root)

    event = removal_view._assert_worded_as_the_run(predicted, ran, "q/n")
    assert (ran["q/n"].outcome, event["reason"]) == ("run", "Code changed"), event
    assert (locked, shared._lock_data(root, "q/n")["code_manifest"][key]) == (
        cache.hash_file(root / "other" / "helper.txt")[0],
        cache.hash_file(root / "data" / "q" / "helper.txt")[0],
    )
    assert removal_view._removed(ran) == ["q/T@x"]


def test_a_code_file_the_start_restores_takes_the_restored_digest_on_every_surface(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects
) -> None:
    """q/n's code file trk/helper.txt lies in trk/, a tracked directory, missing now; q/n's lock
    records the file's bytes. With --checkout-missing the run's start restores trk before any
    stage, so the run's fingerprint hashes the restored file and q/n skips. Each prediction of
    that run, and of its leave-out run, whose disk lacks the file, takes its digest from trk's
    listing, the restore's record of it: the run's own hash of the file, so q/n skips at the
    run's key, and every stage is decided as the run decides it."""
    root = _project(projects, tmp_path, _TRACKED)
    shutil.rmtree(root / "trk")
    leave_out_root = forms_view._copy(root, tmp_path / "leave-out")
    checkout = forms_view._CHECKOUT_MISSING

    dry_run = forms_view._rows(agreement._cli(root, "repro", *checkout, "--dry-run", "--json"))
    explain = agreement._cli(root, "repro", *checkout, "--explain")
    helpers.ok(explain)
    leave_out = forms_view._rows(
        agreement._cli(root, "repro", "--all", *checkout, "--dry-run", "--json")
    )
    ran = agreement._run(root, extra=checkout)
    leave_out_ran = agreement._run(leave_out_root, extra=("--all", *checkout))

    assert isinstance(ran, agreement._Ran) and isinstance(leave_out_ran, agreement._Ran)
    assert ran["q/n"] == agreement.Seen("skip", ran["q/n"].run_key, []), ran
    assert ran["q/n"].run_key is not None
    assert {
        "dry_run": forms_view._seen(dry_run),
        "explain": agreement._text_rows(explain.stderr),
        "leave_out": forms_view._seen(leave_out),
    } == {"dry_run": dict(ran), "explain": dict(ran), "leave_out": dict(leave_out_ran)}
    assert (root / "trk" / "helper.txt").read_text() == "tracked helper\n"


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(_USERS, id="users-file"),
        pytest.param(_THROUGH_A_USERS_LINK, id="dotdot-after-a-users-link"),
        pytest.param(_RECORDED, id="recorded-module-in-the-removed-output"),
    ],
)
def test_a_code_file_the_run_still_reads_leaves_the_stage_skipped_on_every_surface(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, row: _Row
) -> None:
    """The controls: q/n's code file stands where the run's start leaves it, or the
    fingerprint reads it from the record of the module pipeline.py loaded from it, though the
    start removes the file with q/T@x. The run skips q/n, and so does every prediction."""
    root = _project(projects, tmp_path, row)

    predicted, ran = removal_view._agreed(root)

    assert ran["q/n"] == agreement.Seen("skip", ran["q/n"].run_key, []), ran
    assert ran["q/n"].run_key is not None
    assert {surface: rows["q/n"].outcome for surface, rows in predicted.items()} == dict.fromkeys(
        predicted, "skip"
    )
    assert removal_view._removed(ran) == ["q/T@x"]
    assert os.path.exists(root / row.declared) is not row.recorded


def _session_decisions(root: pathlib.Path) -> dict[str, dict[str, Any]]:
    """q/n as the prediction of a watch session's startup run (`repro --watch --dry-run --json`),
    the RPC `explain` in such a session, that session's startup run, and the RPC `explain` in
    that session once its run ended give it."""
    dry_run = agreement._cli(root, "repro", "--watch", "--dry-run", "--json")
    helpers.ok(dry_run)
    with agreement._loaded(root) as pipeline:
        explained = anyio.run(_session_explain, pipeline, "q/n")
    with agreement._loaded(root) as pipeline:
        ran, explained_after = anyio.run(_session_run, pipeline, "q/n")
    return {
        "dry_run": json.loads(dry_run.stdout)["stages"]["q/n"],
        "explain": explained,
        "session": dict(ran),
        "explain_after": explained_after,
    }


@pytest.mark.parametrize(
    "row",
    [pytest.param(_OWN, id="own-file"), pytest.param(_THROUGH_A_LINK, id="dotdot-after-a-link")],
)
def test_a_watch_session_fails_a_stage_whose_code_file_its_start_removes(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, row: _Row
) -> None:
    """A watch or serve session's startup snapshot fingerprints q/n while its code file stands;
    its run's start then removes q/T@x, and with it the file. The session's run fails q/n as a
    one-shot run does, with no run key, not on the fingerprint the snapshot cached; the RPC
    `explain` in the session, before its run and after it, and `repro --watch --dry-run`, the
    prediction of that run, say so in the run's words."""
    root = _project(projects, tmp_path, row)

    decided = _session_decisions(root)

    assert {
        surface: (seen["outcome"], seen["run_key"], seen["reason"])
        for surface, seen in decided.items()
    } == dict.fromkeys(decided, ("cannot_run", None, _failed(row.declared)))
    assert decided["session"]["status"] == "failed"
    assert not os.path.lexists(root / "data" / "q" / "T@x")


@pytest.mark.parametrize(
    ("row", "outcome"),
    [
        pytest.param(_USERS, "skip", id="users-file"),
        pytest.param(_DOTDOT_PAST_THE_INSTANCE, "run", id="dotdot-past-the-instance"),
        pytest.param(_DOTDOT_IN_A_LINK_TARGET, "run", id="dotdot-in-a-link-target"),
    ],
)
def test_a_watch_session_decides_a_stage_on_the_code_file_its_start_leaves(
    tmp_path: pathlib.Path, projects: helpers.SharedProjects, row: _Row, outcome: str
) -> None:
    """q/n's code file stands once the session's start has removed q/T@x: the user's own,
    which q/n's lock records, or, past the link data/q/T@x/lnk that the start removes, the
    user's data/q/helper.txt, under another key than the helper.txt the session's snapshot
    hashed. The session's run skips q/n, or runs it on that file's entry, as its `explain` and
    `repro --watch --dry-run` say, at one run key; the session's `explain` after that run skips
    q/n at that key."""
    root = _project(projects, tmp_path, row)

    decided = _session_decisions(root)

    key = decided["session"]["run_key"]
    assert key is not None
    assert {surface: (seen["outcome"], seen["run_key"]) for surface, seen in decided.items()} == {
        **dict.fromkeys(decided, (outcome, key)),
        "explain_after": ("skip", key),
    }
    assert not os.path.lexists(root / "data" / "q" / "T@x")
