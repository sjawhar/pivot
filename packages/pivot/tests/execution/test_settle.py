"""The coordinator's settle of a ready stage (``settle.settle_stage``) against a real project on
disk: a real lock, StateDB and cache, and the real artifact lock service.

The settle decides the stage (``skip.decide``) and does what the decision says: a skip, a
restore or a run-cache restore is cached there, a stage that cannot run fails there, and a stage
that must run comes back with its artifact locks held for the worker that runs it.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import functools
import os
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, final, override

import pytest

from pivot import config, decision_inputs, exceptions, explain, loaders, run_history, skip
from pivot.executor import settle, worker
from pivot.remote import run_cache
from pivot.storage import (
    artifact_lock,
    cache,
    lock,
    naming,
    restore_record,
    state,
    store,
    workspace,
)
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    HashInfo,
    OutputMessage,
    StageResult,
    StageStatus,
)
from tests import helpers

if TYPE_CHECKING:
    import multiprocessing as mp
    import pathlib
    from collections.abc import Callable, Iterator

    from pytest_mock import MockerFixture

# A local port nothing listens on: a connection to it is refused at once
_REFUSED = "http://127.0.0.1:9"
_UNREACHABLE_URL = "s3://unreachable-bucket/cache"


@pytest.fixture
def project(worker_env: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "raw.txt").write_text("hello")
    return tmp_path


def _helper_info(project: pathlib.Path, worker_env: pathlib.Path) -> worker.WorkerStageInfo:
    """WORKER_STAGE, which upper-cases raw.txt into its one text output, and commits."""
    return helpers.worker_stage_info(helpers.upper, project, worker_env, no_commit=False)


def _helper_ran(
    info: worker.WorkerStageInfo,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
) -> str:
    """Run the stage in a worker and apply what it hands back, as a run does: the run key the run
    reports."""
    result = helpers.run_and_apply(info, worker_env, output_queue)
    assert result["status"] == StageStatus.RAN, result["reason"]
    assert "run_key" in result and result["run_key"] is not None, result
    return result["run_key"]


def _helper_settle(
    info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    *,
    remote: run_cache.RemoteRef | None = None,
    unreachable: threading.Event | None = None,
    on_lock_status: artifact_lock.StatusCallback | None = None,
    stop: threading.Event | None = None,
) -> settle.Settled:
    return settle.settle_stage(
        helpers.WORKER_STAGE,
        helpers.settle_request(info),
        cache_dir,
        remote=remote,
        remote_unreachable=threading.Event() if unreachable is None else unreachable,
        on_lock_status=on_lock_status,
        stop=stop,
    )


def _helper_decisions(
    mocker: MockerFixture, after: Callable[[skip.Decision], None] | None = None
) -> list[skip.Decision]:
    """Each decision ``skip.decide`` returns from now on, in order; ``after`` runs on each as it
    returns, before the caller applies it."""
    decided = list[skip.Decision]()
    real = skip.decide

    def _decide(*args: Any, **kwargs: Any) -> skip.Decision:
        decision = real(*args, **kwargs)
        decided.append(decision)
        if after is not None:
            after(decision)
        return decision

    mocker.patch.object(skip, "decide", _decide)
    return decided


def _helper_settle_into(
    settled: list[settle.Settled],
    ended: threading.Event,
    info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    on_lock_status: artifact_lock.StatusCallback,
) -> None:
    """``_helper_settle`` into ``settled``, then set ``ended``, also when it raises."""
    try:
        settled.append(_helper_settle(info, cache_dir, on_lock_status=on_lock_status))
    finally:
        ended.set()


def _helper_note_wait(
    waits: list[tuple[str, artifact_lock.LockMode]],
    waited: threading.Event,
    key: str,
    mode: artifact_lock.LockMode,
    _elapsed: float,
) -> None:
    """An ``on_lock_status`` that notes the key and mode of each lock not free yet in ``waits``
    and sets ``waited``."""
    waits.append((key, mode))
    waited.set()


def _helper_decided(result: StageResult) -> tuple[str, str | None]:
    """The outcome and run key a settled stage's result carries."""
    assert "outcome" in result, result
    assert "run_key" in result, result
    return result["outcome"], result["run_key"]


def _helper_take_write(
    root: pathlib.Path,
    taken: threading.Event,
    on_status: artifact_lock.StatusCallback | None = None,
) -> None:
    """Take WRITE on WORKER_STAGE's output, as another process's run of a stage that writes it
    does, say so, and give it back; ``on_status`` is told each time the lock is not free yet."""
    service = artifact_lock.LocalFlockLockService(root / ".pivot" / "locks")
    request = artifact_lock.LockRequest(key=helpers.WORKER_STAGE, mode=artifact_lock.LockMode.WRITE)
    with service.acquire_many([request], on_status=on_status):
        taken.set()


def _helper_output_free(root: pathlib.Path) -> bool:
    """Whether another process gets WRITE on WORKER_STAGE's output within 10 s: no artifact lock
    on it is held."""
    taken = threading.Event()
    threading.Thread(target=functools.partial(_helper_take_write, root, taken), daemon=True).start()
    return taken.wait(timeout=10)


def test_settle_skips_without_a_worker_and_hands_back_the_file_hashes_it_read(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
) -> None:
    """A stage whose lock and outputs match is cached by the settle itself: no worker runs it,
    and no artifact lock stays held. Its dependency's stat changed and its bytes did not, so the
    decision read the file again and the stage is still skipped; the result hands that file's
    hash entry back, for the coordinator to save."""
    info = _helper_info(project, worker_env)
    key = _helper_ran(info, worker_env, output_queue)
    raw = project / "raw.txt"
    before = raw.stat()
    os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    after = raw.stat()
    executions = mocker.spy(worker, "execute_stage")

    settled = _helper_settle(info, worker_env)

    assert settled.result is not None, settled
    assert (
        settled.decision.outcome,
        settled.result["status"],
        settled.result["reason"],
        settled.held,
    ) == ("skip", StageStatus.CACHED, "unchanged", None)
    assert _helper_decided(settled.result) == ("skip", key)
    assert settled.result["input_hash"] == run_history.local_run_cache_key(key)
    assert "deferred_writes" in settled.result, settled.result
    assert "file_hash_entries" in settled.result["deferred_writes"], settled.result
    entries = settled.result["deferred_writes"]["file_hash_entries"]
    read = [entry for entry in entries if entry[3:5] == (after.st_dev, after.st_ino)]
    assert [entry[1:3] for entry in read] == [(after.st_mtime_ns, after.st_size)], entries
    executions.assert_not_called()
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_settle_restores_a_hand_edited_output_under_write_locks(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
) -> None:
    """An output edited by hand is restored from the cache, under WRITE on it, never under the
    READ the decision takes: while another process reads the output, the settle waits for WRITE
    on it, and on nothing else, and the edit stays. Once that reader lets go, the output is
    restored, the stage is cached, and nothing stays held."""
    info = _helper_info(project, worker_env)
    key = _helper_ran(info, worker_env, output_queue)
    output = helpers.worker_output_path(project)
    output.unlink()  # the output links to a read-only cache object
    output.write_text("EDITED")
    reader = artifact_lock.LocalFlockLockService(project / ".pivot" / "locks").acquire_many(
        [artifact_lock.LockRequest(key=helpers.WORKER_STAGE, mode=artifact_lock.LockMode.READ)]
    )
    settled = list[settle.Settled]()
    waits = list[tuple[str, artifact_lock.LockMode]]()
    # Set at the settle's first wait for a lock, or at its end where it waits for none
    progressed = threading.Event()
    settling = threading.Thread(
        target=functools.partial(
            _helper_settle_into,
            settled,
            progressed,
            info,
            worker_env,
            functools.partial(_helper_note_wait, waits, progressed),
        ),
        daemon=True,
    )

    with reader:
        settling.start()
        assert progressed.wait(timeout=30), "the settle neither waited for a lock nor ended"
        while_read = (set(waits), output.read_text(), list(settled))
    settling.join(timeout=30)

    assert while_read == ({(helpers.WORKER_STAGE, artifact_lock.LockMode.WRITE)}, "EDITED", [])
    assert not settling.is_alive(), "the restore never took WRITE on the output"
    (only,) = settled
    assert only.result is not None, only
    assert (only.decision.outcome, only.result["status"], only.result["reason"], only.held) == (
        "restore",
        StageStatus.CACHED,
        "restore outputs from cache",
        None,
    )
    assert _helper_decided(only.result) == ("restore", key)
    assert output.read_text() == "HELLO"
    assert _helper_output_free(project), "the settle left an artifact lock held"


class _Seen(NamedTuple):
    """WORKER_STAGE's output (None while there is none) and the dependency hashes its lock
    records."""

    output: str | None
    dep_hashes: dict[ArtifactIdentity, HashInfo]


def _helper_seen(root: pathlib.Path) -> _Seen:
    output = helpers.worker_output_path(root)
    locked = lock.StageLock(helpers.WORKER_STAGE, lock.get_stages_dir(root / ".pivot")).read(
        foresee=None
    )
    assert locked is not None, root
    return _Seen(output.read_text() if output.exists() else None, locked["dep_hashes"])


@contextlib.contextmanager
def _helper_watched_unit(
    units: list[tuple[_Seen, _Seen]],
    root: pathlib.Path,
    real: Callable[..., contextlib.AbstractContextManager[None]],
    cache_dir: pathlib.Path,
    *,
    project: tuple[pathlib.Path, pathlib.Path] | None,
    stop: threading.Event | None = None,
) -> Iterator[None]:
    """``naming.naming_unit`` (``real``), noting what WORKER_STAGE's output and lock hold as the
    unit opens and as it closes."""
    with real(cache_dir, project=project, stop=stop):
        opened = _helper_seen(root)
        yield
        units.append((opened, _helper_seen(root)))


def _helper_revisited(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
) -> tuple[tuple[str, _Seen], tuple[str, _Seen]]:
    """Run the stage over raw.txt "v1", then "v2", then put "v1" back: the lock records the run
    over "v2", and the local run cache holds a row of each. The run key each run reports, and its
    output and lock right after it."""
    info = _helper_info(project, worker_env)
    raw = project / "raw.txt"
    runs = list[tuple[str, _Seen]]()
    for text in ("v1", "v2"):
        raw.write_text(text)
        runs.append((_helper_ran(info, worker_env, output_queue), _helper_seen(project)))
    raw.write_text("v1")
    return runs[0], runs[1]


def test_settle_restores_a_local_row_inside_the_naming_unit(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
) -> None:
    """raw.txt holds bytes an earlier run read again: no lock matches, and the stage's local
    run-cache row restores it, with no worker. Its output and its lock are rewritten inside one
    naming unit, where no collection can delete the objects they name."""
    (restored_key, restored), (_, replaced) = _helper_revisited(project, worker_env, output_queue)
    units = list[tuple[_Seen, _Seen]]()
    mocker.patch.object(
        naming,
        "naming_unit",
        functools.partial(_helper_watched_unit, units, project, naming.naming_unit),
    )

    settled = _helper_settle(_helper_info(project, worker_env), worker_env)

    assert settled.result is not None, settled
    assert (
        settled.decision.outcome,
        settled.result["status"],
        settled.result["reason"],
        settled.held,
    ) == ("run_cache", StageStatus.CACHED, "local run cache", None)
    assert _helper_decided(settled.result) == ("run_cache", restored_key)
    assert (replaced, restored) in units, units
    assert _helper_output_free(project), "the settle left an artifact lock held"


@contextlib.contextmanager
def _helper_pruning_unit(
    pruned: list[int],
    state_dir: pathlib.Path,
    real: Callable[..., contextlib.AbstractContextManager[None]],
    cache_dir: pathlib.Path,
    *,
    project: tuple[pathlib.Path, pathlib.Path] | None,
    stop: threading.Event | None = None,
) -> Iterator[None]:
    """``naming.naming_unit`` (``real``), opened after a prune of run history that keeps no run
    dropped the run-cache rows, as another process's `pivot gc` can between a stage's decision
    and its restore."""
    with state.StateDB(state_dir) as db:
        pruned.append(db.prune_run_cache(frozenset[str]()))
    with real(cache_dir, project=project, stop=stop):
        yield


def test_settle_sends_a_row_a_prune_removed_to_run(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
) -> None:
    """The local row the decision found is gone when the restore reads it again inside the
    naming unit: a prune removed it. Nothing is restored, and the stage is sent to run, its
    artifact locks held for it."""
    _, (_, replaced) = _helper_revisited(project, worker_env, output_queue)
    pruned = list[int]()
    mocker.patch.object(
        naming,
        "naming_unit",
        functools.partial(_helper_pruning_unit, pruned, project / ".pivot", naming.naming_unit),
    )

    settled = _helper_settle(_helper_info(project, worker_env), worker_env)

    assert settled.held is not None, settled
    with settled.held:
        assert settled.result is None, settled
        assert pruned[:1] == [2], "the prune dropped the row of each run"
        assert _helper_seen(project) == replaced


def _helper_restore_nothing(
    restores: list[run_history.RunCacheEntry],
    real: Callable[..., decision_inputs.RunCacheSkipResult | None],
    entry: run_history.RunCacheEntry,
    *args: object,
    restore: bool = True,
    **kwargs: object,
) -> decision_inputs.RunCacheSkipResult | None:
    """``decision_inputs.try_skip_via_run_cache`` (``real``), whose check (``restore`` False)
    passes as the real one does and whose restore finds nothing to restore, each time, noting the
    row of each restore."""
    if not restore:
        return real(entry, *args, restore=False, **kwargs)
    restores.append(entry)
    return None


def test_settle_fails_a_stage_whose_restore_finds_nothing_twice(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
) -> None:
    """The local row passes the decision's check each time, and its restore finds nothing to
    restore each time. The settle decides once more after the first restore, then fails the stage
    with an error that names the stage and the outcome, keeping the outcome and run key of the
    run_cache decision the failed restore came after. Every decision the caller is told is that
    decision, with the run key of the row's run. The settle saves the hash its decisions read of
    the dependency, which no result carries. The output and the lock stay as they were, and no
    artifact lock stays held."""
    (restored_key, _), (_, replaced) = _helper_revisited(project, worker_env, output_queue)
    info = _helper_info(project, worker_env)
    raw = project / "raw.txt"
    with state.StateDB(info["state_dir"], readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) is None, "no run saved raw.txt's hash at its stat"
    restores = list[run_history.RunCacheEntry]()
    mocker.patch.object(
        decision_inputs,
        "try_skip_via_run_cache",
        functools.partial(
            _helper_restore_nothing, restores, decision_inputs.try_skip_via_run_cache
        ),
    )
    decided = _helper_decisions(mocker)

    settled = _helper_settle(info, worker_env)

    assert settled.result is not None, settled
    assert (settled.result["status"], settled.result["reason"], settled.held) == (
        StageStatus.FAILED,
        f"Stage '{helpers.WORKER_STAGE}': its run_cache decision failed to apply twice; what it "
        + "found to restore was gone each time the restore read it again",
        None,
    )
    assert _helper_decided(settled.result) == ("run_cache", restored_key)
    assert {
        (decision.explanation["stage_name"], decision.outcome, decision.run_key)
        for decision in decided
    } == {(helpers.WORKER_STAGE, "run_cache", restored_key)}
    assert (len(restores), restores[0] == restores[-1]) == (2, True), restores
    with state.StateDB(info["state_dir"], readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) == cache.hash_file(raw)[0]
    assert _helper_seen(project) == replaced
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_settle_holds_the_artifact_locks_of_a_stage_it_sends_to_run(
    project: pathlib.Path, worker_env: pathlib.Path
) -> None:
    """A stage that must run (no previous run, no row) comes back with no result and its
    artifact locks held: until the stage ends, another process's WRITE on its output waits, and
    it gets it once the handle is released."""
    settled = _helper_settle(_helper_info(project, worker_env), worker_env)

    assert settled.held is not None, settled
    waits = list[tuple[str, artifact_lock.LockMode]]()
    waited = threading.Event()
    taken = threading.Event()
    writer = threading.Thread(
        target=functools.partial(
            _helper_take_write,
            project,
            taken,
            functools.partial(_helper_note_wait, waits, waited),
        ),
        daemon=True,
    )
    with settled.held:
        assert (settled.decision.outcome, settled.decision.reason, settled.result) == (
            "run",
            "No previous run",
            None,
        )
        writer.start()
        assert waited.wait(timeout=30), "another WRITE on the output never waited for it"
        assert not taken.is_set(), "another WRITE on the output got it while it was held"
    assert taken.wait(timeout=10), "the WRITE on the output got nothing after the release"
    writer.join(timeout=10)
    assert set(waits) == {(helpers.WORKER_STAGE, artifact_lock.LockMode.WRITE)}


def test_settle_fails_cannot_run_without_a_worker(
    project: pathlib.Path, worker_env: pathlib.Path, mocker: MockerFixture
) -> None:
    """A stage whose dependency is missing fails in the settle, with the decision's reason and
    no run key: no worker runs it, and no artifact lock stays held."""
    (project / "raw.txt").unlink()
    executions = mocker.spy(worker, "execute_stage")

    settled = _helper_settle(_helper_info(project, worker_env), worker_env)

    assert settled.result is not None, settled
    assert (
        settled.decision.outcome,
        settled.result["status"],
        settled.result["reason"],
        settled.held,
    ) == ("cannot_run", StageStatus.FAILED, "Missing deps: raw", None)
    assert _helper_decided(settled.result) == ("cannot_run", None)
    executions.assert_not_called()
    assert _helper_output_free(project), "the settle left an artifact lock held"


def _helper_refuse_flock(_fd: int, _operation: int) -> None:
    """``fcntl.flock`` on a filesystem that refuses it (Lustre without `flock`), for the run's
    locks and a prediction's probe of them alike."""
    raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))


def _helper_failed_step(
    decision: skip.Decision, error: Exception
) -> tuple[skip.Decision, decision_inputs.Decided | None, StageResult | None]:
    """What a prediction's step that its error rule fails gives: the decision naming the error."""
    del error
    return decision, None, None


def _helper_foreseen(info: worker.WorkerStageInfo) -> skip.Decision:
    """WORKER_STAGE's decision in a prediction of the run, as the walk decides each stage: the
    run's settle with each write foreseen (``settle.foresee_stage``), an error failing the step by
    its rule (``decision_inputs.Step.run``)."""
    request = helpers.settle_request(info)
    workspace_store = store.store_from_spec(request.store_spec)
    step = decision_inputs.Step(
        helpers.WORKER_STAGE,
        store=workspace_store,
        state_dir=request.state_dir,
        project_root=request.project_root,
        force=request.force,
    )
    dbs = decision_inputs.StateDBs()
    try:
        decision, _, _ = step.run(
            functools.partial(
                settle.foresee_stage,
                step,
                request.prepare,
                store=workspace_store,
                producers=decision_inputs.Producers(workspace_store.cache_dir),
                selected=None,
                resolved=None,
                state_dbs=dbs,
                tracked=explain.UNTRACKED,
                rows=None,
                foresight=settle.Foresight(
                    cache.Published(workspace_store.cache_dir),
                    cache.ForeseenRestores({}, workspace.Foreseen.empty(), request.state_dir),
                ),
                no_commit=request.no_commit,
            ),
            _helper_failed_step,
        )
    finally:
        dbs.close()
    return decision


def test_settle_fails_a_stage_whose_locks_the_filesystem_refuses_as_its_prediction_does(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """The state directory's filesystem refuses ``flock()`` (ENOSYS), so the run's settle cannot
    take the stage's READ locks: it fails the stage there, before any decision, cannot_run with
    that refusal as its reason and no run key, with no worker and no lock held. A prediction of
    the run, which takes no lock, reads the same refusal (``artifact_lock.flock_refused``) and
    fails the stage the same."""
    info = _helper_info(project, worker_env)
    lock_dir = info["state_dir"] / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    for request in artifact_lock.expand_lock_requests(info["deps"], info["outs"], project):
        artifact_lock.lock_path(lock_dir, request["key"]).touch()
    monkeypatch.setattr(fcntl, "flock", _helper_refuse_flock)
    executions = mocker.spy(worker, "execute_stage")
    decided = _helper_decisions(mocker)

    predicted = _helper_foreseen(info)
    settled = _helper_settle(info, worker_env)

    refusal = os.strerror(errno.ENOSYS)
    assert settled.result is not None, settled
    assert (
        settled.decision.outcome,
        settled.decision.reason,
        settled.decision.run_key,
        settled.result["status"],
        settled.held,
    ) == ("cannot_run", refusal, None, StageStatus.FAILED, None)
    assert (predicted.outcome, predicted.reason, predicted.run_key) == ("cannot_run", refusal, None)
    assert decided == [], "a decision ran before the locks it is taken under"
    executions.assert_not_called()


def _helper_pair() -> dict[str, str]:
    return {"left": "left", "right": "right"}


def _helper_refuse_one_lock(
    refused: pathlib.Path, real: Callable[[int, int], None], fd: int, operation: int
) -> None:
    """``flock`` where only ``refused``'s filesystem refuses locks."""
    if operation != fcntl.LOCK_UN and os.fstat(fd).st_ino == refused.stat().st_ino:
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
    real(fd, operation)


@pytest.mark.parametrize(
    "refused_index",
    [pytest.param(1, id="second-lock"), pytest.param(0, id="first-lock-control")],
)
def test_a_stages_later_lock_refusal_fails_its_prediction_as_the_run(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    refused_index: int,
) -> None:
    """A stage writes two outputs; only one artifact lock's filesystem refuses flock (ENOLCK).
    Both the prediction and the run fail before a decision, whether the refused output's lock
    comes first or second in key order, with no worker and no lock kept."""
    info = helpers.worker_stage_info(
        _helper_pair,
        project,
        worker_env,
        deps={},
        outs=[helpers.artifact_ref(helpers.WORKER_STAGE, key) for key in ("left", "right")],
        no_commit=False,
    )
    requests = artifact_lock.expand_lock_requests(info["deps"], info["outs"], project)
    assert [request["key"] for request in requests] == [
        f"{helpers.WORKER_STAGE}:left",
        f"{helpers.WORKER_STAGE}:right",
    ]
    lock_dir = info["state_dir"] / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    for request in requests:
        artifact_lock.lock_path(lock_dir, request["key"]).touch()
    refused = artifact_lock.lock_path(lock_dir, requests[refused_index]["key"])
    monkeypatch.setattr(
        fcntl, "flock", functools.partial(_helper_refuse_one_lock, refused, fcntl.flock)
    )
    executions = mocker.spy(worker, "execute_stage")
    decided = _helper_decisions(mocker)

    predicted = _helper_foreseen(info)
    settled = _helper_settle(info, worker_env)

    assert settled.result is not None, settled
    expected = ("cannot_run", os.strerror(errno.ENOLCK), None)
    assert (predicted.outcome, predicted.reason, predicted.run_key) == expected
    assert (
        settled.decision.outcome,
        settled.decision.reason,
        settled.decision.run_key,
    ) == expected
    assert (settled.result["status"], settled.held, decided) == (StageStatus.FAILED, None, [])
    executions.assert_not_called()


def _helper_lock_unreadable(lock_path: pathlib.Path, decision: skip.Decision) -> None:
    """Put a directory in place of the stage's lock once a decision returns, as another process
    can between the settle's decisions: each later read of the lock fails."""
    del decision
    if not lock_path.is_dir():
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.mkdir()


def test_settle_forgets_its_decision_before_it_decides_again(
    project: pathlib.Path, worker_env: pathlib.Path, mocker: MockerFixture
) -> None:
    """No previous run: the decision under READ sends the stage to run. Before the decision
    under WRITE, a directory takes the lock's place, and that decision's read of the lock fails.
    The settle's step forgets its decision before each decision, so the error comes after no
    decision: the settle fails the stage cannot_run with no run key and the error naming the
    lock, as each prediction of the same lock does. No artifact lock stays held."""
    info = _helper_info(project, worker_env)
    lock_path = lock.StageLock(helpers.WORKER_STAGE, lock.get_stages_dir(info["state_dir"])).path
    decided = _helper_decisions(mocker, functools.partial(_helper_lock_unreadable, lock_path))

    settled = _helper_settle(info, worker_env)

    assert settled.result is not None, settled
    assert (settled.result["status"], settled.held) == (StageStatus.FAILED, None), settled
    assert _helper_decided(settled.result) == ("cannot_run", None)
    assert str(lock_path) in settled.result["reason"], settled.result
    assert [(told.outcome, told.reason) for told in decided] == [("run", "No previous run")]
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_settle_saves_the_hashes_its_skip_read_when_applying_the_skip_fails(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
) -> None:
    """raw.txt's stat changed and its bytes did not, so the decision under READ reads it again
    and skips the stage. Recording the stage's membership then fails: the settle fails the stage
    with that error, keeping the outcome and run key of the skip it reported, and saves the hash
    it read of raw.txt, which no result carries. No artifact lock stays held."""
    info = _helper_info(project, worker_env)
    _helper_ran(info, worker_env, output_queue)
    raw = project / "raw.txt"
    before = raw.stat()
    os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    with state.StateDB(info["state_dir"], readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) is None, "no run saved raw.txt's hash at its stat"
    refused = OSError(errno.EROFS, os.strerror(errno.EROFS))
    mocker.patch.object(settle, "record_membership", autospec=True, side_effect=refused)
    decided = _helper_decisions(mocker)

    settled = _helper_settle(info, worker_env)

    skipped = list(decided)
    assert [told.outcome for told in skipped] == ["skip"]
    assert settled.result is not None, settled
    assert (settled.result["status"], settled.result["reason"]) == (
        StageStatus.FAILED,
        exceptions.describe_error(refused),
    )
    assert _helper_decided(settled.result) == ("skip", skipped[0].run_key)
    with state.StateDB(info["state_dir"], readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) == cache.hash_file(raw)[0]
    assert _helper_output_free(project), "the settle left an artifact lock held"


def _helper_wait_into(
    raised: list[BaseException],
    info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    on_lock_status: artifact_lock.StatusCallback | None,
    stop: threading.Event,
) -> None:
    """``_helper_settle`` with ``stop``, noting in ``raised`` what it raises."""
    try:
        _helper_settle(info, cache_dir, on_lock_status=on_lock_status, stop=stop)
    except BaseException as exc:  # noqa: BLE001 - the test reads what the settle raised
        raised.append(exc)


def test_a_stopped_run_ends_its_settles_wait_for_an_artifact_lock(
    project: pathlib.Path, worker_env: pathlib.Path
) -> None:
    """Another process holds WRITE on the stage's output, so the settle waits for READ on it.
    Once the run's stop flag is set, the settle raises ``RunStopped`` while that process still
    holds the lock, and holds no artifact lock."""
    info = _helper_info(project, worker_env)
    holder = artifact_lock.LocalFlockLockService(project / ".pivot" / "locks").acquire_many(
        [artifact_lock.LockRequest(key=helpers.WORKER_STAGE, mode=artifact_lock.LockMode.WRITE)]
    )
    waits = list[tuple[str, artifact_lock.LockMode]]()
    waiting = threading.Event()
    stop = threading.Event()
    raised = list[BaseException]()
    settling = threading.Thread(
        target=functools.partial(
            _helper_wait_into,
            raised,
            info,
            worker_env,
            functools.partial(_helper_note_wait, waits, waiting),
            stop,
        ),
        daemon=True,
    )
    with holder:
        settling.start()
        assert waiting.wait(timeout=30), "the settle never waited for the held lock"
        stop.set()
        settling.join(timeout=30)
        ended_while_held = not settling.is_alive()
    settling.join(timeout=30)

    assert ended_while_held, "the settle went on waiting after its run stopped"
    assert [type(exc) for exc in raised] == [exceptions.RunStopped], raised
    assert set(waits) == {(helpers.WORKER_STAGE, artifact_lock.LockMode.READ)}
    assert _helper_output_free(project), "the settle left an artifact lock held"


@final
class _HelperStop(threading.Event):
    """A run's stop flag that sets ``waited`` at each wait on it: a wait for a lock that the flag
    ends found that lock held."""

    def __init__(self) -> None:
        super().__init__()
        self.waited: threading.Event = threading.Event()

    @override
    def wait(self, timeout: float | None = None) -> bool:
        self.waited.set()
        return super().wait(timeout)


def _helper_hand_edited(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> _Seen:
    """Run the stage, then edit its output by hand: the next settle restores the output its lock
    records. What the output and the lock hold then."""
    _helper_ran(_helper_info(project, worker_env), worker_env, output_queue)
    output = helpers.worker_output_path(project)
    output.unlink()  # the output links to a read-only cache object
    output.write_text("EDITED")
    return _helper_seen(project)


def _helper_row_to_restore(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> _Seen:
    """raw.txt holds bytes an earlier run read again (``_helper_revisited``): the next settle
    restores that run's local row. What the output and the lock hold then."""
    _, (_, replaced) = _helper_revisited(project, worker_env, output_queue)
    return replaced


@pytest.mark.parametrize(
    ("prepare", "outcome"),
    [
        pytest.param(_helper_hand_edited, "restore", id="restore"),
        pytest.param(_helper_row_to_restore, "run_cache", id="run_cache"),
    ],
)
def test_a_stopped_run_ends_its_settles_wait_for_an_outputs_restore_lock(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
    prepare: Callable[[pathlib.Path, pathlib.Path, mp.Queue[OutputMessage]], _Seen],
    outcome: str,
) -> None:
    """Another process holds the restore lock of the stage's output, as a restore of that output
    does, when the settle's restore reaches it: a restore of the outputs the lock records, or of a
    local run-cache row. Once the run's stop flag is set, the settle raises ``RunStopped`` while
    that lock is still held; the output and the lock stay as they were, and no artifact lock stays
    held."""
    before = prepare(project, worker_env, output_queue)
    decided = _helper_decisions(mocker)
    stop = _HelperStop()
    raised = list[BaseException]()
    settling = threading.Thread(
        target=functools.partial(
            _helper_wait_into, raised, _helper_info(project, worker_env), worker_env, None, stop
        ),
        daemon=True,
    )
    with cache.restore_lock(helpers.worker_output_path(project), project / ".pivot"):
        settling.start()
        assert stop.waited.wait(timeout=30), "the settle never waited for a lock its stop ends"
        stop.set()
        settling.join(timeout=30)
        ended_while_held = not settling.is_alive()
    settling.join(timeout=30)

    assert ended_while_held, "the settle went on waiting after its run stopped"
    assert [type(exc) for exc in raised] == [exceptions.RunStopped], raised
    assert {told.outcome for told in decided} == {outcome}, decided
    assert _helper_seen(project) == before
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_a_stopped_settle_saves_the_hashes_its_decision_read(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """The output was edited by hand, and raw.txt's stat changed while its bytes did not, so the
    decision under READ reads raw.txt again and restores the output. Another process reads the
    output, so the settle waits for WRITE on it. Once the run's stop flag is set, the settle
    raises ``RunStopped``, and the hash it read of raw.txt is saved, as a settle that ends saves
    or hands back each hash its decisions read."""
    _helper_hand_edited(project, worker_env, output_queue)
    info = _helper_info(project, worker_env)
    raw = project / "raw.txt"
    before = raw.stat()
    os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    with state.StateDB(info["state_dir"], readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) is None, "no run saved raw.txt's hash at its stat"
    reader = artifact_lock.LocalFlockLockService(project / ".pivot" / "locks").acquire_many(
        [artifact_lock.LockRequest(key=helpers.WORKER_STAGE, mode=artifact_lock.LockMode.READ)]
    )
    waits = list[tuple[str, artifact_lock.LockMode]]()
    waiting = threading.Event()
    stop = threading.Event()
    raised = list[BaseException]()
    settling = threading.Thread(
        target=functools.partial(
            _helper_wait_into,
            raised,
            info,
            worker_env,
            functools.partial(_helper_note_wait, waits, waiting),
            stop,
        ),
        daemon=True,
    )
    with reader:
        settling.start()
        assert waiting.wait(timeout=30), "the settle never waited for WRITE on the output"
        stop.set()
        settling.join(timeout=30)
        ended_while_held = not settling.is_alive()
    settling.join(timeout=30)

    assert ended_while_held, "the settle went on waiting after its run stopped"
    assert [type(exc) for exc in raised] == [exceptions.RunStopped], raised
    assert set(waits) == {(helpers.WORKER_STAGE, artifact_lock.LockMode.WRITE)}
    with state.StateDB(info["state_dir"], readonly=True) as state_db:
        assert state_db.get(raw, raw.stat()) == cache.hash_file(raw)[0]
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_settle_names_an_unreachable_remote_once(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """The run's remote refuses every connection. The first settle reads the stage's row there,
    finds the remote unreachable, names it and sets the run's flag, and the stage runs. A later
    settle of the run reads the remote no more and names nothing, and its stage runs."""
    for name, value in {
        "AWS_ENDPOINT_URL": _REFUSED,
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }.items():
        monkeypatch.setenv(name, value)
    mocker.patch.object(config, "get_remote_retries", return_value=0)
    row_reads = mocker.spy(run_cache, "fetch_row")
    remote = run_cache.RemoteRef("origin", _UNREACHABLE_URL)
    unreachable = threading.Event()
    info = _helper_info(project, worker_env)

    first = _helper_settle(info, worker_env, remote=remote, unreachable=unreachable)
    assert first.held is not None, first
    first.held.release()
    second = _helper_settle(info, worker_env, remote=remote, unreachable=unreachable)
    assert second.held is not None, second
    second.held.release()

    assert (first.decision.outcome, first.result, first.remote_unreachable) == ("run", None, True)
    assert unreachable.is_set(), "the first settle set the run's flag"
    assert first.decision.miss is not None, first.decision
    assert first.decision.miss.kind == "unreachable"
    assert first.remote_miss is not None, first
    assert first.remote_miss.startswith(
        f"Remote 'origin' ({_UNREACHABLE_URL}) cannot be reached: "
    ), first.remote_miss
    assert (
        second.decision.outcome,
        second.result,
        second.remote_miss,
        second.remote_unreachable,
        second.decision.miss,
    ) == ("run", None, None, False, None)
    assert row_reads.call_count == 1, "the remote was read again once it was unreachable"


def _helper_error(call: Callable[[], object]) -> tuple[str, int | None, str] | None:
    """What the ``OSError`` ``call`` raises says: its class, its number and the path it names;
    None where it raises none."""
    try:
        call()
    except OSError as error:
        return type(error).__name__, error.errno, str(error.filename)
    return None


def _helper_foreseen_restore(
    path: pathlib.Path, record: HashInfo, cache_dir: pathlib.Path, foreseen: cache.ForeseenRestores
) -> None:
    """Raise what a stage's COPY restore of ``record`` at ``path`` meets, as its prediction
    foresees it through ``foreseen``: the checks before the call
    (``cache.restore_preflight_problem``), then the call itself (``cache.restore_problem``)."""
    modes = [cache.CheckoutMode.COPY]
    stale_cleanup = workspace.Effects.none()
    problem = cache.restore_preflight_problem(
        path, record, cache_dir, foreseen, checkout_modes=modes, stale_cleanup=stale_cleanup
    )
    if problem is not None:
        raise problem
    restored = cache.restore_problem(
        path,
        record,
        cache_dir,
        foreseen,
        published=cache.Published(cache_dir),
        checkout_modes=modes,
        stale_cleanup=stale_cleanup,
    )
    if not isinstance(restored, restore_record.Restored):
        raise restored


def _helper_lock_and_release(
    writes: settle.StepWrites, step: decision_inputs.Step, stage: skip.DecisionStage
) -> None:
    """Take, then let go of, the artifact locks ``writes`` takes for ``stage``'s step, WRITE on
    its outputs (``settle.StepWrites.lock``)."""
    with writes.lock(step, stage, artifact_lock.LockMode.WRITE):
        pass


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes in a read-only directory")
@pytest.mark.usefixtures("set_project_root")
def test_a_step_makes_a_missing_state_directory_where_an_earlier_restore_set_a_write_bit(
    tmp_path: pathlib.Path,
) -> None:
    """sub is this user's at mode 0o555 and holds out.txt, edited since the cache took its
    recorded bytes. An earlier stage's restore of out.txt replaces it, and so sets sub's owner
    write bit (``cache._checkout_from_cache``), which the run keeps. Then the step of a stage
    whose own state directory, sub/.pivot, is missing makes that directory
    (``settle.StepWrites.make_state_dir``), then takes its artifact locks in sub/.pivot/locks
    (``settle.StepWrites.lock``). The prediction of the restore and of both writes, through one
    ``ForeseenRestores``, foresees each passing, as the run's own step passes: the step's foreseen
    makes read the restore's write bit (``StepWrites``, ``state_dir.writable``)."""
    source = tmp_path / "source.txt"
    source.write_text("recorded bytes")
    cache_dir = tmp_path / "cache" / "files"
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    sub = tmp_path / "sub"
    sub.mkdir()
    output = sub / "out.txt"
    output.write_text("edited bytes")
    project_state_dir = tmp_path / ".pivot"
    state_dir = sub / ".pivot"
    step = decision_inputs.Step(
        "stage",
        store=store.WorkspaceStore(tmp_path, "pipe", {}),
        state_dir=state_dir,
        project_root=tmp_path,
        force=False,
    )
    stage = skip.DecisionStage(
        name="stage",
        fingerprint={},
        params_instance=None,
        overrides=None,
        deps={},
        outs=[
            ArtifactRef(
                identity=ArtifactIdentity(producer="stage", key=None),
                format=loaders.Text(),
                python_type=str,
                tag=ArtifactTag.DATA,
            )
        ],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), project_state_dir)
    published = cache.Published(cache_dir)
    foreseeing = settle.StepWrites(None, published, settle.Foresight(published, foreseen))
    running = settle.StepWrites(
        settle.RunWrites(cache_dir.parent, tmp_path, project_state_dir, "run", None, None),
        cache.Published(cache_dir),
    )
    restore = functools.partial(
        cache.restore_from_cache,
        output,
        record,
        cache_dir,
        checkout_modes=[cache.CheckoutMode.COPY],
        state_dir=project_state_dir,
    )

    sub.chmod(0o555)
    predicted = [
        _helper_error(
            functools.partial(_helper_foreseen_restore, output, record, cache_dir, foreseen)
        ),
        _helper_error(functools.partial(foreseeing.make_state_dir, state_dir)),
        _helper_error(functools.partial(_helper_lock_and_release, foreseeing, step, stage)),
    ]
    ran = [
        _helper_error(restore),
        _helper_error(functools.partial(running.make_state_dir, state_dir)),
        _helper_error(functools.partial(_helper_lock_and_release, running, step, stage)),
    ]

    assert predicted == ran == [None, None, None]
    assert foreseen.workspace.bits() == {sub}
    assert output.read_text() == "recorded bytes"
    assert (state_dir / "locks").is_dir()
