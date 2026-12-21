from __future__ import annotations

import typing
from typing import TYPE_CHECKING

import pytest

from pivot import decision_inputs, explain, run_history, skip, types
from pivot.executor import worker
from pivot.storage import cache, listing, lock, ownership, stage_files, state, workspace
from pivot.storage import store as store_mod
from pivot.types import DirHash, FileHash, LockData
from tests import helpers

if TYPE_CHECKING:
    import multiprocessing as mp
    import os
    import pathlib
    import threading
    from collections.abc import Generator

    from pivot.types import HashInfo, OutputMessage


@pytest.fixture
def project(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def state_db(project: pathlib.Path) -> Generator[state.StateDB]:
    with state.StateDB(project / ".pivot") as db:
        yield db


# =============================================================================
# Verifying and restoring recorded outputs
# =============================================================================


class _EvictedCacheStore(store_mod.WorkspaceStore):
    """A workspace whose cache entry disappears between the existence check and the restore."""

    @typing.override
    def restore_from_cache(
        self,
        ref: types.ArtifactRef,
        output_hash: types.HashInfo,
        *,
        state_dir: pathlib.Path | None = None,
        checkout_modes: list[cache.CheckoutMode] | None = None,
        members: listing.DirListing | None = None,
        claims: ownership.StageClaims | None = None,
        recorded: list[tuple[pathlib.Path, os.stat_result, str]] | None = None,
        stop: threading.Event | None = None,
        published: cache.Published,
    ) -> bool:
        return False


def _restore(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB,
) -> stage_files.OutputRestoreResult:
    return stage_files.restore_outputs_to_hashes(
        store,
        outs,
        hashes,
        state_db,
        report_changes=True,
        published=cache.Published(store.cache_dir),
        through=workspace.DISK,
    )


def _cached_output(
    project: pathlib.Path, store: store_mod.WorkspaceStore, ref: types.ArtifactRef, content: str
) -> tuple[pathlib.Path, FileHash]:
    """Write an output, commit it to the cache, and return its path and hash."""
    path = store.prepare_output(ref)
    path.write_text(content)
    output_hash = helpers.commit_output(store, ref, path)
    assert "nfiles" not in output_hash
    return path, output_hash


def test_restore_reports_matching_outputs_available_without_writing(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    _, file_hash = _cached_output(project, store, ref, "out")

    result = _restore(store, [ref], {ref.identity: file_hash}, state_db)

    assert result == stage_files.OutputRestoreResult(
        available=True,
        outputs_restored=False,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )


def test_restore_verifies_directory_output(project: pathlib.Path, state_db: state.StateDB) -> None:
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory = store.prepare_output(ref)
    (directory / "a.txt").write_text("a")
    output_hash = cache.hash_directory(directory, None, view=workspace.DISK, published=None)[
        "record"
    ]

    result = _restore(store, [ref], {ref.identity: output_hash}, state_db)

    assert result == stage_files.OutputRestoreResult(
        available=True,
        outputs_restored=False,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )


def test_restore_uses_committed_listing_when_its_cache_object_is_missing(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory = store.prepare_output(ref)
    member = directory / "a.txt"
    member.write_text("a")
    hashed = cache.hash_directory(directory, view=workspace.DISK, published=None)
    record = hashed["record"]
    files_dir = project / ".pivot" / "cache" / "files"
    cache.copy_to_cache(
        member, cache.get_cache_path(files_dir, hashed["listing"]["files"][0]["hash"])
    )
    stage_lock = lock.StageLock(helpers.WORKER_STAGE, project / ".pivot" / "stages")
    stage_lock.write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={},
            output_hashes={ref.identity: record},
        ),
        hashed_dirs={record["hash"]: hashed},
    )
    cache.remove_output(directory)

    assert store.cached_listing(record, published=None) is None
    result = stage_files.restore_outputs_to_hashes(
        store,
        [ref],
        {ref.identity: record},
        state_db,
        listing_lock=stage_lock,
        published=cache.Published(store.cache_dir),
        through=workspace.DISK,
        report_changes=True,
    )

    assert result == stage_files.OutputRestoreResult(
        available=True,
        outputs_restored=True,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[ref],
    )
    assert (directory / "a.txt").read_text() == "a"


def test_restore_brings_back_deleted_output_from_cache(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    path, file_hash = _cached_output(project, store, ref, "cached out")
    path.unlink()

    result = _restore(store, [ref], {ref.identity: file_hash}, state_db)

    assert result == stage_files.OutputRestoreResult(
        available=True,
        outputs_restored=True,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[ref],
    )
    assert path.read_text() == "cached out"


def test_restore_reports_output_without_recorded_hash_unavailable(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = helpers.workspace_store(project, {})
    recorded = helpers.artifact_ref(helpers.WORKER_STAGE, "recorded")
    unrecorded = helpers.artifact_ref(helpers.WORKER_STAGE, "unrecorded")
    _, file_hash = _cached_output(project, store, recorded, "out")

    result = _restore(store, [unrecorded, recorded], {recorded.identity: file_hash}, state_db)

    assert result == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[unrecorded],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )


def test_restore_reports_output_missing_from_cache_unavailable(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    path = store.prepare_output(ref)
    path.write_text("never cached")
    file_hash, _ = cache.hash_file(path, None)
    path.unlink()

    result = _restore(
        store, [ref], {ref.identity: FileHash(hash=file_hash, isexec=False)}, state_db
    )

    assert result == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[ref],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )
    assert not path.exists()


def test_restore_reports_failed_restore_unavailable(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = _EvictedCacheStore(
        project_root=project,
        pipeline_name="skip",
        input_bindings={},
        cache_dir=project / ".pivot" / "cache" / "files",
    )
    ref = helpers.artifact_ref(helpers.WORKER_STAGE)
    path, file_hash = _cached_output(project, store, ref, "out")
    path.unlink()

    result = _restore(store, [ref], {ref.identity: file_hash}, state_db)

    assert result == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[ref],
        empty_dirs_unrecorded=[],
        to_restore=[ref],
    )


def test_check_lists_every_unavailable_output_and_writes_nothing(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    """``pivot status`` (the decision's observer) checks with restore=False and names every
    unavailable output.

    A cached output counts as available without being restored, and the check names it as one
    a restore would write; a restore stops at the first unavailable output instead.
    """
    store = helpers.workspace_store(project, {})
    restorable = helpers.artifact_ref(helpers.WORKER_STAGE, "restorable")
    unrecorded = helpers.artifact_ref(helpers.WORKER_STAGE, "unrecorded")
    uncached = helpers.artifact_ref(helpers.WORKER_STAGE, "uncached")
    restorable_path, restorable_hash = _cached_output(project, store, restorable, "cached")
    restorable_path.unlink()
    uncached_path = store.prepare_output(uncached)
    uncached_path.write_text("never cached")
    uncached_hash = FileHash(hash=cache.hash_file(uncached_path, None)[0], isexec=False)
    uncached_path.unlink()
    outs = [unrecorded, restorable, uncached]
    hashes: dict[types.ArtifactIdentity, HashInfo] = {
        restorable.identity: restorable_hash,
        uncached.identity: uncached_hash,
    }

    checked = stage_files.restore_outputs_to_hashes(
        store,
        outs,
        hashes,
        state_db,
        restore=False,
        report_changes=True,
        published=cache.Published(store.cache_dir),
        through=workspace.DISK,
    )
    restored = _restore(store, outs, hashes, state_db)

    assert checked == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[unrecorded, uncached],
        empty_dirs_unrecorded=[],
        to_restore=[restorable],
    )
    assert restored == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[unrecorded],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )
    assert not restorable_path.exists()


def test_restore_keeps_checking_outputs_after_restoring_one(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    """A restored first output must not hide a later output that cannot be restored."""
    store = helpers.workspace_store(project, {})
    restorable = helpers.artifact_ref(helpers.WORKER_STAGE, "restorable")
    uncached = helpers.artifact_ref(helpers.WORKER_STAGE, "uncached")
    restorable_path, restorable_hash = _cached_output(project, store, restorable, "cached")
    restorable_path.unlink()
    uncached_path = store.prepare_output(uncached)
    uncached_path.write_text("never cached")
    uncached_hash = FileHash(hash=cache.hash_file(uncached_path, None)[0], isexec=False)
    uncached_path.unlink()

    result = _restore(
        store,
        [restorable, uncached],
        {restorable.identity: restorable_hash, uncached.identity: uncached_hash},
        state_db,
    )

    assert result == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=True,
        unavailable=[uncached],
        empty_dirs_unrecorded=[],
        to_restore=[restorable],
    )
    assert restorable_path.read_text() == "cached"


def _old_lock_tree(
    project: pathlib.Path, store: store_mod.WorkspaceStore, ref: types.ArtifactRef
) -> tuple[pathlib.Path, DirHash]:
    """A cached directory output holding an empty directory, and the record of the listing an
    old lock gives it when it lists the files alone (pivot before 0.3.4), as ``StageLock.read``
    converts it: the listing of a copy without the empty directory, put in the cache."""
    directory = store.prepare_output(ref)
    (directory / "a.txt").write_text("a")
    (directory / "logs").mkdir()
    helpers.commit_output(store, ref, directory)
    files_only = project / "files-only"
    files_only.mkdir()
    (files_only / "a.txt").write_text("a")
    hashed = cache.hash_directory(files_only, None, view=workspace.DISK, published=None)
    assert hashed["listing"]["empty_dirs"] == []
    listing.store_object(
        project / ".pivot" / "cache" / "files", hashed["record"]["hash"], hashed["data"]
    )
    return directory, hashed["record"]


@pytest.mark.parametrize("restore", [True, False], ids=["restore", "check"])
def test_old_lock_without_empty_dirs_makes_the_stage_run_instead_of_stripping_them(
    project: pathlib.Path, state_db: state.StateDB, restore: bool
) -> None:
    """An output holding every file its lock lists plus an empty directory that a lock written
    before pivot 0.3.4 cannot record is not restored to that lock: the restore would delete the
    directory. The output is reported unusable, so the stage runs and records it."""
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory, old_record = _old_lock_tree(project, store, ref)
    members = store.cached_listing(old_record, published=None)
    assert members is not None and store.cache_contains(
        ref, old_record, members, cache.Published(store.cache_dir)
    ), "a restore would be possible"

    result = stage_files.restore_outputs_to_hashes(
        store,
        [ref],
        {ref.identity: old_record},
        state_db,
        restore=restore,
        report_changes=True,
        published=cache.Published(store.cache_dir),
        through=workspace.DISK,
    )

    assert result == stage_files.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[],
        empty_dirs_unrecorded=[ref],
        to_restore=[],
    )
    assert (directory / "logs").is_dir()


def test_old_lock_still_restores_a_directory_whose_files_changed(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    """An output whose files differ from its old lock's is restored from the cache as before."""
    store = helpers.workspace_store(project, {})
    ref = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory, old_record = _old_lock_tree(project, store, ref)
    (directory / "a.txt").unlink()
    (directory / "a.txt").write_text("edited")

    result = _restore(store, [ref], {ref.identity: old_record}, state_db)

    assert result == stage_files.OutputRestoreResult(
        available=True,
        outputs_restored=True,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[ref],
    )
    assert (directory / "a.txt").read_text() == "a"


def test_unrecorded_empty_dirs_only_needs_matching_files_and_no_recorded_empty_dirs() -> None:
    files = [types.DirManifestEntry(relpath="a.txt", hash="1" * 16, size=1, isexec=False)]
    old = listing.DirListing(files=files, empty_dirs=[])
    with_dirs = listing.DirListing(files=files, empty_dirs=["logs"])
    other_files = listing.DirListing(
        files=[types.DirManifestEntry(relpath="b.txt", hash="1" * 16, size=1, isexec=False)],
        empty_dirs=["logs"],
    )

    assert stage_files.unrecorded_empty_dirs_only(old, with_dirs)
    assert not stage_files.unrecorded_empty_dirs_only(with_dirs, old), (
        "a newer lock is authoritative"
    )
    assert not stage_files.unrecorded_empty_dirs_only(old, other_files), "the files differ"
    assert not stage_files.unrecorded_empty_dirs_only(old, old)


# =============================================================================
# Dependency hashing
# =============================================================================


def test_hash_dependencies_reports_unreadable_dependency(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = helpers.workspace_store(project, {"raw": "raw.txt"})
    raw = project / "raw.txt"
    raw.write_text("secret")
    raw.chmod(0)
    try:
        hashes, missing, unreadable, entries = stage_files.hash_dependencies(
            {"data": helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT)},
            store,
            state_db,
            view=workspace.DISK,
            published=None,
        )
    finally:
        raw.chmod(0o644)

    assert (hashes, missing, unreadable, entries) == ({}, [], ["raw"], [])


@pytest.mark.parametrize(
    ("kind", "named"),
    [pytest.param("fifo", "a FIFO", id="fifo"), pytest.param("socket", "a socket", id="socket")],
)
def test_hash_dependencies_reports_a_dependency_that_is_not_a_regular_file_by_its_kind(
    project: pathlib.Path, state_db: state.StateDB, kind: str, named: str
) -> None:
    """A FIFO or a socket where a dependency file belongs is unreadable, named with its kind,
    as a directory there is: it is never opened, so the hash returns at once instead of waiting
    on the FIFO for a writer, within the hard timeout of ``helpers.call_without_waiting``."""
    store = helpers.workspace_store(project, {"raw": "raw.txt"})
    raw = project / "raw.txt"
    helpers.occupy(raw, kind)

    hashed = helpers.call_without_waiting(
        lambda: stage_files.hash_dependencies(
            {"data": helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT)},
            store,
            state_db,
            view=workspace.DISK,
            published=None,
        ),
        lambda: helpers.free_fifo(raw),
        timeout=10,
    )

    assert hashed == ({}, [], [f"raw ({named}, not a file)"], [])


def test_hash_dependencies_records_stat_write_backs_for_each_file_it_read(
    project: pathlib.Path,
) -> None:
    """A read-only check hands back an entry for each file it read, the files of a directory
    dependency included, so the next check reads none of them; never one for a directory.
    Workers hash with a read-only StateDB, as here."""
    store = helpers.workspace_store(project, {"raw": "raw.txt", "tree": "tree"})
    (project / "raw.txt").write_text("file")
    (project / "tree").mkdir()
    (project / "tree" / "a.txt").write_text("a")

    with state.StateDB(project / ".pivot", readonly=True) as readonly_db:
        hashes, missing, unreadable, entries = stage_files.hash_dependencies(
            {
                "data": helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT),
                "tree": helpers.artifact_ref("tree", tag=types.ArtifactTag.INPUT),
            },
            store,
            readonly_db,
            view=workspace.DISK,
            published=None,
        )

    assert (missing, unreadable) == ([], [])
    assert types.is_dir_hash(hashes["tree"])
    assert [entry[0] for entry in entries] == [
        str(project / "raw.txt"),
        str(project / "tree" / "a.txt"),
    ], "the file-hash cache learns each file read, never a directory"


# =============================================================================
# Run-cache key and row eligibility
# =============================================================================


def test_run_cache_key_marks_metric_outputs_uncacheable(
    project: pathlib.Path, worker_env: pathlib.Path
) -> None:
    """The coordinator's run key is ``stage_run_key`` of the stage's code, params, dependency
    hash and outputs, which marks its metric output as not cache-restorable."""
    data_out = helpers.artifact_ref(helpers.WORKER_STAGE, "table")
    metric_out = helpers.artifact_ref(helpers.WORKER_STAGE, "score", tag=types.ArtifactTag.METRIC)
    info = helpers.worker_stage_info(
        helpers.upper,
        project,
        worker_env,
        deps={"data": helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT)},
        outs=[data_out, metric_out],
        no_commit=True,
    )
    decision = skip.decide(
        skip.DecisionStage(
            name=helpers.WORKER_STAGE,
            fingerprint=dict(helpers.WORKER_FINGERPRINT),
            params_instance=None,
            overrides=None,
            deps=info["deps"],
            outs=info["outs"],
            incremental=False,
            unsafe_fingerprint=False,
            instance_of=None,
        ),
        None,
        decision_inputs.Observer(
            helpers.workspace_store(project, {"raw": "raw.txt"}),
            None,
            state_dir=project / ".pivot",
            project_root=project,
            known={info["deps"]["data"].identity: FileHash(hash="0123456789abcdef", isexec=False)},
            tracked=explain.UNTRACKED,
            published=cache.Published(project / ".pivot" / "cache" / "files"),
            view=workspace.DISK,
        ),
        force=False,
    )

    # The SHA-256 of the stage's inputs as a run key encodes them (``run_history.stage_run_key``),
    # the metric output score's cache flag false:
    # {"code_manifest":{"self:consume":"0123456789abcdef"},"deps":[["raw",null,"0123456789abcdef",
    # false]],"directories":"listing","files":"isexec","out_specs":[["skip/consume:score",false],
    # ["skip/consume:table",true]],"params":{}}
    assert decision.run_key == "ff27732e4c51734e1a9ccaa100887f7f8dd7c8140a93bee5bcd106fcacfd7c8e"


@pytest.mark.parametrize("marked", [False, True], ids=["code-changed", "rerun-mark"])
def test_a_marked_lock_never_restores_from_the_run_cache(
    project: pathlib.Path, state_db: state.StateDB, marked: bool
) -> None:
    """A row restores changed code, but a lock with a rerun mark forbids row reuse."""
    store = helpers.workspace_store(project, {"raw": "raw.txt"})
    dep = helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT)
    out = helpers.artifact_ref(helpers.WORKER_STAGE)
    path = store.prepare_output(out)
    path.write_text("OUT")
    output_hash = helpers.commit_output(store, out, path)
    path.unlink()
    (project / "raw.txt").write_text("input")
    dep_hash = store.hash_artifact(dep, state_db, view=workspace.DISK, published=None)
    key = run_history.stage_input_hash(
        dict(helpers.WORKER_FINGERPRINT), {}, [dep], {dep.identity: dep_hash}, [out]
    )
    state_db.apply_deferred_writes(
        helpers.WORKER_STAGE,
        types.DeferredWrites(
            run_cache_input_hash=key,
            run_cache_entry=run_history.RunCacheEntry(
                run_id="earlier",
                output_hashes=[
                    run_history.output_hash_to_entry(types.identity_key(out.identity), output_hash)
                ],
            ),
        ),
    )
    manifest = (
        {**helpers.WORKER_FINGERPRINT, f"{skip.EDITED_SOURCE_KEY_PREFIX}helpers": ""}
        if marked
        else {"self:consume": "fedcba9876543210"}
    )
    lock_data = LockData(
        code_manifest=manifest,
        params={},
        dep_hashes={dep.identity: dep_hash},
        output_hashes={out.identity: output_hash},
    )
    decision = skip.decide(
        skip.DecisionStage(
            name=helpers.WORKER_STAGE,
            fingerprint=dict(helpers.WORKER_FINGERPRINT),
            params_instance=None,
            overrides=None,
            deps={"data": dep},
            outs=[out],
            incremental=False,
            unsafe_fingerprint=False,
            instance_of=None,
        ),
        lock_data,
        decision_inputs.Observer(
            store,
            state_db,
            state_dir=project / ".pivot",
            project_root=project,
            tracked=explain.UNTRACKED,
            published=cache.Published(store.cache_dir),
            view=workspace.DISK,
        ),
        force=False,
    )

    assert decision.outcome == ("run" if marked else "run_cache")
    assert not path.exists(), "a decision observes without restoring workspace bytes"
    if not marked:
        assert decision.row is not None
        assert (decision.row.source, decision.row.output_hashes) == (
            "local",
            {types.identity_key(out.identity): output_hash},
        )


# =============================================================================
# File-hash write-backs from coordinator decisions
# =============================================================================


def test_settling_by_lock_hands_back_what_it_read_to_decide(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """The coordinator returns the dependency and output hashes it read while skipping.
    The first run's deferred writes are not applied, so neither entry is cached yet."""
    raw = project.resolve() / "raw.txt"
    raw.write_text("hello")
    info = helpers.worker_stage_info(
        helpers.upper,
        project,
        worker_env,
        deps={"data": helpers.artifact_ref("raw", tag=types.ArtifactTag.INPUT)},
        outs=[helpers.artifact_ref(helpers.WORKER_STAGE)],
        no_commit=False,
    )
    first = worker.execute_stage(helpers.WORKER_STAGE, info, worker_env, output_queue)
    assert first["status"] == types.StageStatus.RAN, first["reason"]

    second, _ = helpers.settle_and_execute(helpers.WORKER_STAGE, info, worker_env, output_queue)

    assert (second["status"], second["reason"]) == (types.StageStatus.CACHED, "unchanged")
    assert "deferred_writes" in second
    deferred = second["deferred_writes"]
    assert "file_hash_entries" in deferred
    output = project.resolve() / "data" / "skip" / "consume.txt"
    assert sorted(entry[0] for entry in deferred["file_hash_entries"]) == sorted(
        [str(raw), str(output)]
    ), "the dependency read to decide is handed back, with the output"


def test_output_check_hands_back_the_files_it_read(project: pathlib.Path) -> None:
    """Checking an output that matches its lock reads it (no entry yet) and hands its entry
    back, so the coordinator records it."""
    store = helpers.workspace_store(project, {})
    out = helpers.artifact_ref(helpers.WORKER_STAGE)
    path = store.resolve_display_path(out)
    path.parent.mkdir(parents=True)
    path.write_text("OUT")
    output_hash, _ = cache.hash_file(path)
    entries = list[types.FileHashEntry]()

    with state.StateDB(project / ".pivot", readonly=True) as readonly_db:
        restoration = stage_files.restore_outputs_to_hashes(
            store,
            [out],
            {out.identity: FileHash(hash=output_hash, isexec=False)},
            readonly_db,
            restore=False,
            report_changes=True,
            file_hash_entries=entries,
            published=cache.Published(store.cache_dir),
            through=workspace.DISK,
        )

    assert restoration.available
    file_stat = path.stat()
    assert entries == [
        (
            str(path),
            file_stat.st_mtime_ns,
            file_stat.st_size,
            file_stat.st_dev,
            file_stat.st_ino,
            output_hash,
        )
    ]
