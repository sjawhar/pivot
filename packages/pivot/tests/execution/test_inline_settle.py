"""The coordinator's settle on the event loop's thread (``settle.settle_stage`` with ``inline``)
against a real project on disk: a real lock, StateDB and cache, and the real artifact lock service.

A stage whose settle waits for nothing is settled there, as on a worker thread. At the first step
that would wait, or do work that grows with a file's size, the settle lets its artifact locks go
and raises ``settle.MustWait`` having written no record, and the settle on a worker thread then
decides the stage as it always does: a held artifact lock, a FIFO at the lock's path, a read of
the remote's row, a hash the file-hash cache lacks, a restore, a membership record a database
holds and an error each end the settle there. Its one record, a skip's membership in its lock, is
left old or new by an interrupt."""

from __future__ import annotations

import errno
import fcntl
import functools
import os
import threading
from typing import TYPE_CHECKING, NamedTuple

import pytest

from pivot import config, exceptions
from pivot.executor import settle, worker
from pivot.remote import run_cache
from pivot.storage import artifact_lock, cache, lock, state
from pivot.types import OutputMessage, StageStatus
from tests import helpers

if TYPE_CHECKING:
    import multiprocessing as mp
    import pathlib
    from collections.abc import Callable

    from pytest_mock import MockerFixture

# A local port nothing listens on: a connection to it is refused at once
_REFUSED = "http://127.0.0.1:9"
_UNREACHABLE_URL = "s3://unreachable-bucket/cache"
# A stage of a mapped stage's name, whose skip records its membership
_INSTANCE = f"{helpers.WORKER_STAGE}@a"


@pytest.fixture
def project(worker_env: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "raw.txt").write_text("hello")
    return tmp_path


def _helper_info(
    project: pathlib.Path, worker_env: pathlib.Path, stage: str = helpers.WORKER_STAGE
) -> worker.WorkerStageInfo:
    """``stage``, which upper-cases raw.txt into its one text output, and commits."""
    return helpers.worker_stage_info(
        helpers.upper, project, worker_env, outs=[helpers.artifact_ref(stage)], no_commit=False
    )


def _helper_settle(
    info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    *,
    inline: bool,
    stage: str = helpers.WORKER_STAGE,
    remote: run_cache.RemoteRef | None = None,
    unreachable: threading.Event | None = None,
    on_lock_status: artifact_lock.StatusCallback | None = None,
) -> settle.Settled:
    return settle.settle_stage(
        stage,
        helpers.settle_request(info, stage),
        cache_dir,
        remote=remote,
        remote_unreachable=threading.Event() if unreachable is None else unreachable,
        on_lock_status=on_lock_status,
        inline=inline,
    )


def _helper_ran(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    stage: str = helpers.WORKER_STAGE,
) -> None:
    """Run ``stage`` in a worker and apply what it hands back, as a run does: its lock, its row
    and the hashes it read are recorded."""
    result = helpers.run_and_apply(
        _helper_info(project, worker_env, stage), worker_env, output_queue, stage
    )
    assert result["status"] == StageStatus.RAN, result["reason"]


def _helper_records(root: pathlib.Path) -> dict[str, tuple[int, bytes]]:
    """Every file under ``root`` with its modification time and bytes: what a settle's records
    change. Left out: what an inline settle may write before its last refusal, each artifact lock
    file (empty, in ``.pivot/locks``), and LMDB's reader table (``lock.mdb``), which every read
    changes."""
    locks = root / ".pivot" / "locks"
    return {
        os.path.relpath(path, root): (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.name != "lock.mdb"
        and not (path.parent == locks and path.stat().st_size == 0)
    }


def _helper_output_free(root: pathlib.Path, stage: str = helpers.WORKER_STAGE) -> bool:
    """Whether WRITE on ``stage``'s output is free now, tried without waiting: no artifact lock
    on it is held."""
    path = artifact_lock.lock_path(root / ".pivot" / "locks", stage)
    taken = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    return artifact_lock.try_flock(taken, fcntl.LOCK_EX) is None


def _helper_held_write(root: pathlib.Path) -> artifact_lock.LockHandle:
    """WRITE on WORKER_STAGE's output, as another process's run of a stage that writes it holds
    it."""
    return artifact_lock.LocalFlockLockService(root / ".pivot" / "locks").acquire_many(
        [artifact_lock.LockRequest(key=helpers.WORKER_STAGE, mode=artifact_lock.LockMode.WRITE)]
    )


def _helper_hashed(project: pathlib.Path) -> None:
    """Save raw.txt's hash at its stat, as an earlier command that read it does."""
    raw = project / "raw.txt"
    state.save_file_hashes(
        project / ".pivot", [(raw, raw.stat(), cache.hash_file(raw)[0])], create=True
    )


def _helper_skipped(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """Run the stage: its lock, outputs and hashes are current, so its next settle skips."""
    _helper_ran(project, worker_env, output_queue)


def _helper_unrun(
    project: pathlib.Path, _worker_env: pathlib.Path, _output_queue: mp.Queue[OutputMessage]
) -> None:
    """No previous run, raw.txt's hash cached: its settle sends the stage to run."""
    _helper_hashed(project)


class _Seen(NamedTuple):
    """What a settle decided and did, its artifact locks let go once it returned."""

    outcome: str
    reason: str
    run_key: str | None
    status: StageStatus | None
    held: bool


def _helper_seen(info: worker.WorkerStageInfo, cache_dir: pathlib.Path, *, inline: bool) -> _Seen:
    """Settle the stage, on the loop's thread or a worker's (``inline``), and let go of the
    artifact locks it holds for a run."""
    settled = _helper_settle(info, cache_dir, inline=inline)
    if settled.held is not None:
        settled.held.release()
    return _Seen(
        settled.decision.outcome,
        settled.decision.reason,
        settled.decision.run_key,
        None if settled.result is None else settled.result["status"],
        settled.held is not None,
    )


@pytest.mark.parametrize(
    ("prepare", "outcome", "status"),
    [
        pytest.param(_helper_skipped, "skip", StageStatus.CACHED, id="skip"),
        pytest.param(_helper_unrun, "run", None, id="run"),
    ],
)
def test_a_settle_that_waits_for_nothing_settles_on_the_loops_thread(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    prepare: Callable[[pathlib.Path, pathlib.Path, mp.Queue[OutputMessage]], None],
    outcome: str,
    status: StageStatus | None,
) -> None:
    """A stage whose lock and outputs match, every hash cached, is skipped there; a stage with no
    previous run, its dependency's hash cached, is sent to run with its artifact locks held. The
    settle on a worker thread decides each the same."""
    prepare(project, worker_env, output_queue)
    info = _helper_info(project, worker_env)

    inline = _helper_seen(info, worker_env, inline=True)
    threaded = _helper_seen(info, worker_env, inline=False)

    assert inline == threaded
    assert (inline.outcome, inline.status, inline.held) == (outcome, status, status is None)
    assert _helper_output_free(project), "the settle left an artifact lock held"


def _helper_inline_into(
    raised: list[BaseException],
    info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    on_lock_status: artifact_lock.StatusCallback,
) -> None:
    """The settle on the loop's thread, noting in ``raised`` what it raises."""
    try:
        _helper_settle(info, cache_dir, inline=True, on_lock_status=on_lock_status)
    except BaseException as exc:  # noqa: BLE001 - the test reads what the settle raised
        raised.append(exc)


def _helper_note(
    noted: list[str], key: str, _mode: artifact_lock.LockMode, _elapsed: float
) -> None:
    """An ``on_lock_status`` that notes each key not free yet."""
    noted.append(key)


def test_a_held_artifact_lock_moves_the_settle_to_a_worker_thread(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """Another process holds WRITE on the stage's output. The settle on the loop's thread tries
    READ once, lets go of what it took and raises ``MustWait``, telling no status callback and
    writing nothing. Once that process lets go, the settle on a worker thread skips the stage."""
    _helper_ran(project, worker_env, output_queue)
    info = _helper_info(project, worker_env)
    before = _helper_records(project)
    raised = list[BaseException]()
    noted = list[str]()
    settling = threading.Thread(
        target=functools.partial(
            _helper_inline_into, raised, info, worker_env, functools.partial(_helper_note, noted)
        ),
        daemon=True,
    )

    with _helper_held_write(project):
        settling.start()
        settling.join(timeout=10)
        waited = settling.is_alive()
    settling.join(timeout=10)
    inline = _helper_records(project)
    settled = _helper_settle(info, worker_env, inline=False)

    assert not waited, "the settle on the loop's thread waited for the held lock"
    assert [type(exc) for exc in raised] == [settle.MustWait], raised
    assert "the artifact lock of" in str(raised[0])
    assert noted == [], "the settle on the loop's thread told a status callback"
    assert inline == before
    assert (settled.decision.outcome, settled.held) == ("skip", None), settled
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_a_fifo_at_the_lock_path_ends_the_settle_on_the_loops_thread(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """A FIFO stands where the stage's lock was: an open of it to read waits for a writer. The
    settle on the loop's thread opens it without waiting, finds it is no regular file and
    raises ``MustWait``, writing nothing and holding no lock."""
    _helper_ran(project, worker_env, output_queue)
    lock_path = lock.StageLock(helpers.WORKER_STAGE, lock.get_stages_dir(project / ".pivot")).path
    lock_path.unlink()
    os.mkfifo(lock_path)
    info = _helper_info(project, worker_env)
    before = _helper_records(project)
    raised = list[BaseException]()
    settling = threading.Thread(
        target=functools.partial(
            _helper_inline_into, raised, info, worker_env, functools.partial(_helper_note, [])
        ),
        daemon=True,
    )

    settling.start()
    settling.join(timeout=10)
    waited = settling.is_alive()
    if waited:
        # A writer that comes and goes ends the read the settle waits in
        os.close(os.open(lock_path, os.O_WRONLY | os.O_NONBLOCK))
        settling.join(timeout=10)

    assert not waited, "the settle on the loop's thread waited in the open of the FIFO"
    assert [type(exc) for exc in raised] == [settle.MustWait], raised
    assert "not a regular file" in str(raised[0])
    assert _helper_records(project) == before
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_a_remote_read_moves_the_settle_to_a_worker_thread(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """No previous run and no local row: the decision under WRITE reads the stage's row on the
    run's remote, which refuses every connection. The settle on the loop's thread raises
    ``MustWait`` before that read, reading nothing, setting no flag, writing nothing and holding
    no lock. The settle on a worker thread reads the row, finds the remote unreachable, and sends
    the stage to run."""
    for name, value in {
        "AWS_ENDPOINT_URL": _REFUSED,
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }.items():
        monkeypatch.setenv(name, value)
    mocker.patch.object(config, "get_remote_retries", return_value=0)
    _helper_hashed(project)
    row_reads = mocker.spy(run_cache, "fetch_row")
    remote = run_cache.RemoteRef("origin", _UNREACHABLE_URL)
    unreachable = threading.Event()
    info = _helper_info(project, worker_env)
    before = _helper_records(project)

    with pytest.raises(settle.MustWait, match="run-cache row"):
        _helper_settle(info, worker_env, inline=True, remote=remote, unreachable=unreachable)
    inline = (row_reads.call_count, unreachable.is_set(), _helper_records(project))
    freed = _helper_output_free(project)
    settled = _helper_settle(info, worker_env, inline=False, remote=remote, unreachable=unreachable)
    assert settled.held is not None, settled
    settled.held.release()

    assert inline == (0, False, before)
    assert freed, "the settle on the loop's thread left an artifact lock held"
    assert (settled.decision.outcome, settled.remote_unreachable) == ("run", True), settled
    assert row_reads.call_count == 1


def test_an_uncached_hash_moves_the_settle_to_a_worker_thread(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """raw.txt's stat changed and its bytes did not, so the file-hash cache lacks its hash at
    that stat. The settle on the loop's thread raises ``MustWait`` before it reads raw.txt's
    bytes, saving no hash and writing nothing. The settle on a worker thread hashes raw.txt and
    skips the stage, handing back raw.txt's hash."""
    _helper_ran(project, worker_env, output_queue)
    raw = project / "raw.txt"
    stat_before = raw.stat()
    os.utime(raw, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 1_000_000_000))
    info = _helper_info(project, worker_env)
    before = _helper_records(project)

    with pytest.raises(settle.MustWait, match="a hash of .*raw.txt"):
        _helper_settle(info, worker_env, inline=True)
    inline = _helper_records(project)
    settled = _helper_settle(info, worker_env, inline=False)

    assert inline == before
    assert settled.result is not None, settled
    assert (settled.decision.outcome, settled.decision.reason) == ("skip", "unchanged")
    assert "deferred_writes" in settled.result, settled.result
    assert "file_hash_entries" in settled.result["deferred_writes"], settled.result
    hashed = settled.result["deferred_writes"]["file_hash_entries"]
    assert [entry[5] for entry in hashed if entry[0] == str(raw)] == [cache.hash_file(raw)[0]]
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_a_restore_moves_the_settle_to_a_worker_thread(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """The stage's output is gone, and its lock matches: the settle restores it from the cache.
    On the loop's thread the settle raises ``MustWait`` before the restore, writing nothing and
    holding no lock; on a worker thread it restores the output and caches the stage."""
    _helper_ran(project, worker_env, output_queue)
    output = helpers.worker_output_path(project)
    output.unlink()
    info = _helper_info(project, worker_env)
    before = _helper_records(project)

    with pytest.raises(settle.MustWait, match="a restore of the stage's outputs"):
        _helper_settle(info, worker_env, inline=True)
    inline = (_helper_records(project), output.exists(), _helper_output_free(project))
    settled = _helper_settle(info, worker_env, inline=False)

    assert inline == (before, False, True)
    assert settled.result is not None, settled
    assert (settled.decision.outcome, settled.result["status"]) == ("restore", StageStatus.CACHED)
    assert output.read_text() == "HELLO"


def test_an_error_moves_the_settle_to_a_worker_thread(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    mocker: MockerFixture,
) -> None:
    """The stage skips, and recording its membership fails. On the loop's thread the error ends
    the settle (``MustWait``, from the error), which writes nothing; the settle on a worker thread
    meets it and fails the stage with it, keeping the skip's outcome."""
    _helper_ran(project, worker_env, output_queue)
    refused = OSError(errno.EROFS, os.strerror(errno.EROFS))
    mocker.patch.object(settle, "record_membership", autospec=True, side_effect=refused)
    info = _helper_info(project, worker_env)
    before = _helper_records(project)

    with pytest.raises(settle.MustWait, match="an error") as ended:
        _helper_settle(info, worker_env, inline=True)
    inline = (_helper_records(project), ended.value.__cause__ is refused)
    settled = _helper_settle(info, worker_env, inline=False)

    assert inline == (before, True)
    assert settled.result is not None, settled
    assert (settled.decision.outcome, settled.result["status"], settled.result["reason"]) == (
        "skip",
        StageStatus.FAILED,
        exceptions.describe_error(refused),
    )
    assert _helper_output_free(project), "the settle left an artifact lock held"


def test_a_membership_a_database_records_moves_the_settle_to_a_worker_thread(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """An instance of a mapped stage skips on a lock that records no membership, and its
    `nocommit:` record names none either, so the skip writes the membership into both, the
    record under the database's write lock. The settle on the loop's thread raises ``MustWait``
    before it writes the lock; the settle on a worker thread writes both."""
    _helper_ran(project, worker_env, output_queue, _INSTANCE)
    with state.StateDB(project / ".pivot") as db:
        db.add_no_commit_pvt_members(_INSTANCE, {"data/kept.pvt": "0123456789abcdef"})
    stage_lock = lock.StageLock(_INSTANCE, lock.get_stages_dir(project / ".pivot"))
    info = _helper_info(project, worker_env, _INSTANCE)
    info["instance_of"] = helpers.WORKER_STAGE
    before = _helper_records(project)

    with pytest.raises(settle.MustWait, match="membership"):
        _helper_settle(info, worker_env, inline=True, stage=_INSTANCE)
    inline = _helper_records(project)
    settled = _helper_settle(info, worker_env, inline=False, stage=_INSTANCE)

    assert inline == before
    assert settled.decision.outcome == "skip", settled
    locked = stage_lock.read(foresee=None)
    assert locked is not None and "instance_of" in locked, locked
    assert locked["instance_of"] == helpers.WORKER_STAGE
    with state.StateDB(project / ".pivot", readonly=True) as db:
        record = db.get_no_commit_record(_INSTANCE)
    assert record is not None and "instance_of" in record, record
    assert record["instance_of"] == helpers.WORKER_STAGE
    assert _helper_output_free(project, _INSTANCE), "the settle left an artifact lock held"


def _helper_interrupted_replace(
    renamed: bool,
    real: Callable[[str | os.PathLike[str], str | os.PathLike[str]], None],
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
) -> None:
    """``os.replace`` interrupted (``KeyboardInterrupt``) just before the rename, or, where
    ``renamed``, just after it."""
    if renamed:
        real(source, target)
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("renamed", "instance_of"),
    [
        pytest.param(False, None, id="before-the-rename"),
        pytest.param(True, helpers.WORKER_STAGE, id="after-the-rename"),
    ],
)
def test_an_interrupt_during_an_inline_settles_write_leaves_its_record_old_or_new(
    project: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    monkeypatch: pytest.MonkeyPatch,
    renamed: bool,
    instance_of: str | None,
) -> None:
    """An instance of a mapped stage skips on a lock that records no membership, and the settle
    on the loop's thread writes the one record it writes: the membership in that lock. An
    interrupt while it replaces the lock leaves the lock as it was before the rename and as the
    write made it after: never a part of either, and no temporary file beside it. The interrupt
    passes out of the settle, which holds no lock."""
    _helper_ran(project, worker_env, output_queue, _INSTANCE)
    stage_lock = lock.StageLock(_INSTANCE, lock.get_stages_dir(project / ".pivot"))
    before = stage_lock.read(foresee=None)
    assert before is not None and "instance_of" not in before, before
    listed = sorted(path.name for path in stage_lock.path.parent.iterdir())
    info = _helper_info(project, worker_env, _INSTANCE)
    info["instance_of"] = helpers.WORKER_STAGE

    with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
        patched.setattr(
            os, "replace", functools.partial(_helper_interrupted_replace, renamed, os.replace)
        )
        _helper_settle(info, worker_env, inline=True, stage=_INSTANCE)

    after = stage_lock.read(foresee=None)
    assert after is not None, "the interrupt left no lock that reads"
    assert (after["instance_of"] if "instance_of" in after else None) == instance_of
    assert {key: value for key, value in after.items() if key != "instance_of"} == before
    assert sorted(path.name for path in stage_lock.path.parent.iterdir()) == listed
    assert _helper_output_free(project, _INSTANCE), "the interrupted settle left a lock held"
