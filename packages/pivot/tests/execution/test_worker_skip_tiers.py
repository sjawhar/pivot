"""Worker skip primitives against a real WorkspaceStore, StateDB and cache on disk.

Covers the decisions the worker makes before it runs a stage: the generation tier
(``can_skip_via_generation``), verifying and restoring recorded outputs
(``restore_outputs_to_hashes``), dependency hashing, the run-cache key, and the generation bump
a completed run asks the coordinator to apply.
"""

from __future__ import annotations

import contextlib
import os
import typing
from typing import TYPE_CHECKING, cast

import pytest
import yaml

from pivot import loaders, run_history, skip, types
from pivot.executor import worker
from pivot.storage import cache, listing, lock, ownership, state
from pivot.storage import store as store_mod
from pivot.types import DepEntry, DirHash, FileHash, LockData
from tests import helpers

if TYPE_CHECKING:
    import multiprocessing as mp
    import pathlib
    from collections.abc import Generator

    from pivot.types import HashInfo, OutputMessage

_STAGE = "skip/consume"
_FINGERPRINT = {"self:consume": "0123456789abcdef"}
_OUTPUT_HASH = FileHash(hash="feedfacefeedface", isexec=False)


def _ref(
    producer: str,
    key: str | None = None,
    *,
    tag: types.ArtifactTag = types.ArtifactTag.DATA,
) -> types.ArtifactRef:
    return types.ArtifactRef(
        identity=types.ArtifactIdentity(producer=producer, key=key),
        format=loaders.Text(),
        python_type=str,
        tag=tag,
    )


@pytest.fixture
def project(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def state_db(project: pathlib.Path) -> Generator[state.StateDB]:
    with state.StateDB(project / ".pivot") as db:
        yield db


def _workspace(project: pathlib.Path, bindings: dict[str, str]) -> store_mod.WorkspaceStore:
    return store_mod.WorkspaceStore(
        project_root=project,
        pipeline_name="skip",
        input_bindings=bindings,
        cache_dir=project / ".pivot" / "cache" / "files",
    )


# =============================================================================
# Generation tier
# =============================================================================


class _GenerationCase:
    """A stage that ran once on ``raw.txt``: lock written, generations recorded, stat cached."""

    store: store_mod.WorkspaceStore
    state_db: state.StateDB
    raw: pathlib.Path
    dep: types.ArtifactRef
    out: types.ArtifactRef
    lock_data: LockData

    def __init__(self, project: pathlib.Path, state_db: state.StateDB) -> None:
        self.store = _workspace(project, {"raw": "raw.txt"})
        self.state_db = state_db
        self.raw = project / "raw.txt"
        self.raw.write_text("input-v1")
        self.dep = _ref("raw", tag=types.ArtifactTag.INPUT)
        self.out = _ref(_STAGE)
        dep_hash, _ = cache.hash_file(self.raw, state_db)
        generation = state_db.increment_generation("raw")
        state_db.record_dep_generations(_STAGE, {"raw": generation})
        self.lock_data = LockData(
            code_manifest=dict(_FINGERPRINT),
            params={},
            dep_hashes={self.dep.identity: FileHash(hash=dep_hash, isexec=False)},
            output_hashes={self.out.identity: _OUTPUT_HASH},
        )

    def can_skip(
        self,
        *,
        fingerprint: dict[str, str] = _FINGERPRINT,
        params: dict[str, object] | None = None,
        outs: list[str] | None = None,
        deps: dict[str, types.ArtifactRef] | None = None,
    ) -> bool:
        return worker.can_skip_via_generation(
            _STAGE,
            fingerprint,
            {"data": self.dep} if deps is None else deps,
            [_STAGE] if outs is None else outs,
            {} if params is None else params,
            self.lock_data,
            self.state_db,
            self.store,
        )


@pytest.fixture
def generation_case(project: pathlib.Path, state_db: state.StateDB) -> _GenerationCase:
    return _GenerationCase(project, state_db)


def test_generation_tier_skips_unchanged_stage(generation_case: _GenerationCase) -> None:
    assert generation_case.can_skip() is True


def test_generation_tier_skips_unchanged_stage_without_dependencies(
    generation_case: _GenerationCase,
) -> None:
    generation_case.lock_data["dep_hashes"] = {}
    assert generation_case.can_skip(deps={}) is True


def test_generation_tier_catches_rewrite_the_stat_cache_cannot_see(
    generation_case: _GenerationCase,
) -> None:
    """Same size, inode and mtime: only the bumped generation shows the producer rewrote it."""
    before = generation_case.raw.stat()
    generation_case.raw.write_text("input-v2")
    os.utime(generation_case.raw, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert generation_case.raw.stat().st_ino == before.st_ino
    generation_case.state_db.increment_generation("raw")

    assert generation_case.can_skip() is False


@pytest.mark.parametrize(
    "change",
    [
        "code",
        "params",
        "outputs",
        "dep-missing-from-lock",
        "dep-locked-as-directory",
        "dep-deleted",
        "dep-content",
        "no-recorded-generations",
    ],
)
def test_generation_tier_defers_to_full_check_when_anything_changed(
    generation_case: _GenerationCase, change: str
) -> None:
    case = generation_case
    match change:
        case "code":
            assert case.can_skip(fingerprint={"self:consume": "changedchangedch"}) is False
        case "params":
            assert case.can_skip(params={"rate": 0.1}) is False
        case "outputs":
            assert case.can_skip(outs=[_STAGE, f"{_STAGE}:extra"]) is False
        case "dep-missing-from-lock":
            case.lock_data["dep_hashes"] = {}
            assert case.can_skip() is False
        case "dep-locked-as-directory":
            case.lock_data["dep_hashes"] = {
                case.dep.identity: DirHash(hash="0123456789abcdef", size=0, nfiles=0)
            }
            assert case.can_skip() is False
        case "dep-deleted":
            case.raw.unlink()
            assert case.can_skip() is False
        case "dep-content":
            case.raw.write_text("input-v2 with a different size")
            assert case.can_skip() is False
        case "no-recorded-generations":
            assert (
                worker.can_skip_via_generation(
                    "skip/never-ran",
                    _FINGERPRINT,
                    {"data": case.dep},
                    [_STAGE],
                    {},
                    case.lock_data,
                    case.state_db,
                    case.store,
                )
                is False
            )
        case _:
            raise AssertionError(change)


@pytest.mark.parametrize(
    ("output_entry", "skips"),
    [
        pytest.param({"key": None, "hash": "feedfacefeedface"}, False, id="without-bits"),
        pytest.param(
            {"key": None, "hash": "feedfacefeedface", "isexec": False}, True, id="with-bits"
        ),
    ],
)
def test_generation_tier_declines_a_lock_without_executable_bits(
    project: pathlib.Path,
    state_db: state.StateDB,
    output_entry: dict[str, object],
    skips: bool,
) -> None:
    """A lock Pivot 0.14.0 wrote records the stage's single-file output by its hash alone. The
    generation tier never skips such a stage, not even one with no dependency, which it
    otherwise skips once its code, params and outputs match: the lock comparison decides it,
    and names why. The same lock with the output's bit is skipped."""
    stage_lock = lock.StageLock(_STAGE, project / ".pivot" / "stages")
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 3,
                "code_manifest": dict(_FINGERPRINT),
                "params": {},
                "deps": [],
                "outs": [output_entry],
            }
        )
    )
    lock_data = stage_lock.read()
    assert lock_data is not None

    skipped = worker.can_skip_via_generation(
        _STAGE,
        dict(_FINGERPRINT),
        {},
        [_STAGE],
        {},
        lock_data,
        state_db,
        _workspace(project, {}),
    )

    assert skipped is skips


@pytest.mark.parametrize(
    ("mode", "skips"),
    [pytest.param(0o744, False, id="owner-bit"), pytest.param(0o654, True, id="group-bit")],
)
def test_generation_tier_declines_an_owner_bit_change_of_a_dependency(
    project: pathlib.Path, state_db: state.StateDB, mode: int, skips: bool
) -> None:
    """A `chmod` of another stage's output that this stage read keeps the output's generation
    and its hash-cache entry: its bytes and its mtime are the same. Its owner execute bit is part
    of its identity, so the generation tier declines the stage when that bit changed, from the
    stat it already takes; a group bit is not, and the stage is skipped."""
    store = _workspace(project, {})
    produced = _ref("skip/produce")
    path = store.resolve_display_path(produced)
    path.parent.mkdir(parents=True)
    path.write_text("produced")
    path.chmod(0o644)
    dep_hash = store.hash_artifact(produced, state_db)
    generation_key = types.identity_key(produced.identity)
    generation = state_db.increment_generation(generation_key)
    state_db.record_dep_generations(_STAGE, {generation_key: generation})
    lock_data = LockData(
        code_manifest=dict(_FINGERPRINT),
        params={},
        dep_hashes={produced.identity: dep_hash},
        output_hashes={_ref(_STAGE).identity: FileHash(hash="feedfacefeedface", isexec=False)},
    )

    path.chmod(mode)

    assert state_db.get(path, path.stat()) == dep_hash["hash"], "the hash-cache entry matches"
    skipped = worker.can_skip_via_generation(
        _STAGE,
        dict(_FINGERPRINT),
        {"data": produced},
        [_STAGE],
        {},
        lock_data,
        state_db,
        store,
    )
    assert skipped is skips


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
    ) -> bool:
        return False


def _restore(
    store: store_mod.WorkspaceStore,
    outs: list[types.ArtifactRef],
    hashes: dict[types.ArtifactIdentity, HashInfo],
    state_db: state.StateDB,
) -> worker.OutputRestoreResult:
    return worker.restore_outputs_to_hashes(store, outs, hashes, state_db, report_changes=True)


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
    store = _workspace(project, {})
    ref = _ref(_STAGE)
    _, file_hash = _cached_output(project, store, ref, "out")

    result = _restore(store, [ref], {ref.identity: file_hash}, state_db)

    assert result == worker.OutputRestoreResult(
        available=True,
        outputs_restored=False,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )


def test_restore_verifies_directory_output(project: pathlib.Path, state_db: state.StateDB) -> None:
    store = _workspace(project, {})
    ref = _ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory = store.prepare_output(ref)
    (directory / "a.txt").write_text("a")
    output_hash = cache.hash_directory(directory, None)["record"]

    result = _restore(store, [ref], {ref.identity: output_hash}, state_db)

    assert result == worker.OutputRestoreResult(
        available=True,
        outputs_restored=False,
        unavailable=[],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )


def test_restore_uses_committed_listing_when_its_cache_object_is_missing(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = _workspace(project, {})
    ref = _ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory = store.prepare_output(ref)
    member = directory / "a.txt"
    member.write_text("a")
    hashed = cache.hash_directory(directory)
    record = hashed["record"]
    files_dir = project / ".pivot" / "cache" / "files"
    cache.copy_to_cache(
        member, cache.get_cache_path(files_dir, hashed["listing"]["files"][0]["hash"])
    )
    stage_lock = lock.StageLock(_STAGE, project / ".pivot" / "stages")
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

    assert store.cached_listing(record) is None
    result = worker.restore_outputs_to_hashes(
        store,
        [ref],
        {ref.identity: record},
        state_db,
        listing_lock=stage_lock,
        report_changes=True,
    )

    assert result == worker.OutputRestoreResult(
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
    store = _workspace(project, {})
    ref = _ref(_STAGE)
    path, file_hash = _cached_output(project, store, ref, "cached out")
    path.unlink()

    result = _restore(store, [ref], {ref.identity: file_hash}, state_db)

    assert result == worker.OutputRestoreResult(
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
    store = _workspace(project, {})
    recorded = _ref(_STAGE, "recorded")
    unrecorded = _ref(_STAGE, "unrecorded")
    _, file_hash = _cached_output(project, store, recorded, "out")

    result = _restore(store, [unrecorded, recorded], {recorded.identity: file_hash}, state_db)

    assert result == worker.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[unrecorded],
        empty_dirs_unrecorded=[],
        to_restore=[],
    )


def test_restore_reports_output_missing_from_cache_unavailable(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = _workspace(project, {})
    ref = _ref(_STAGE)
    path = store.prepare_output(ref)
    path.write_text("never cached")
    file_hash, _ = cache.hash_file(path, None)
    path.unlink()

    result = _restore(
        store, [ref], {ref.identity: FileHash(hash=file_hash, isexec=False)}, state_db
    )

    assert result == worker.OutputRestoreResult(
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
    ref = _ref(_STAGE)
    path, file_hash = _cached_output(project, store, ref, "out")
    path.unlink()

    result = _restore(store, [ref], {ref.identity: file_hash}, state_db)

    assert result == worker.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[ref],
        empty_dirs_unrecorded=[],
        to_restore=[ref],
    )


def test_check_lists_every_unavailable_output_and_writes_nothing(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    """``pivot status`` (explain.py) checks with restore=False and names every unavailable output.

    A cached output counts as available without being restored, and the check names it as one
    a restore would write; a restore stops at the first unavailable output instead.
    """
    store = _workspace(project, {})
    restorable = _ref(_STAGE, "restorable")
    unrecorded = _ref(_STAGE, "unrecorded")
    uncached = _ref(_STAGE, "uncached")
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

    checked = worker.restore_outputs_to_hashes(
        store, outs, hashes, state_db, restore=False, report_changes=True
    )
    restored = _restore(store, outs, hashes, state_db)

    assert checked == worker.OutputRestoreResult(
        available=False,
        outputs_restored=False,
        unavailable=[unrecorded, uncached],
        empty_dirs_unrecorded=[],
        to_restore=[restorable],
    )
    assert restored == worker.OutputRestoreResult(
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
    store = _workspace(project, {})
    restorable = _ref(_STAGE, "restorable")
    uncached = _ref(_STAGE, "uncached")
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

    assert result == worker.OutputRestoreResult(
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
    hashed = cache.hash_directory(files_only, None)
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
    store = _workspace(project, {})
    ref = _ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory, old_record = _old_lock_tree(project, store, ref)
    members = store.cached_listing(old_record)
    assert members is not None and store.cache_contains(ref, old_record, members), (
        "a restore would be possible"
    )

    result = worker.restore_outputs_to_hashes(
        store, [ref], {ref.identity: old_record}, state_db, restore=restore, report_changes=True
    )

    assert result == worker.OutputRestoreResult(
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
    store = _workspace(project, {})
    ref = _ref(_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory, old_record = _old_lock_tree(project, store, ref)
    (directory / "a.txt").unlink()
    (directory / "a.txt").write_text("edited")

    result = _restore(store, [ref], {ref.identity: old_record}, state_db)

    assert result == worker.OutputRestoreResult(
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

    assert worker.unrecorded_empty_dirs_only(old, with_dirs)
    assert not worker.unrecorded_empty_dirs_only(with_dirs, old), "a newer lock is authoritative"
    assert not worker.unrecorded_empty_dirs_only(old, other_files), "the files differ"
    assert not worker.unrecorded_empty_dirs_only(old, old)


# =============================================================================
# Dependency hashing
# =============================================================================


def test_hash_dependencies_reports_unreadable_dependency(
    project: pathlib.Path, state_db: state.StateDB
) -> None:
    store = _workspace(project, {"raw": "raw.txt"})
    raw = project / "raw.txt"
    raw.write_text("secret")
    raw.chmod(0)
    try:
        hashes, missing, unreadable, entries = worker.hash_dependencies(
            {"data": _ref("raw", tag=types.ArtifactTag.INPUT)}, store, state_db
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
    store = _workspace(project, {"raw": "raw.txt"})
    raw = project / "raw.txt"
    helpers.occupy(raw, kind)

    hashed = helpers.call_without_waiting(
        lambda: worker.hash_dependencies(
            {"data": _ref("raw", tag=types.ArtifactTag.INPUT)}, store, state_db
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
    store = _workspace(project, {"raw": "raw.txt", "tree": "tree"})
    (project / "raw.txt").write_text("file")
    (project / "tree").mkdir()
    (project / "tree" / "a.txt").write_text("a")

    with state.StateDB(project / ".pivot", readonly=True) as readonly_db:
        hashes, missing, unreadable, entries = worker.hash_dependencies(
            {
                "data": _ref("raw", tag=types.ArtifactTag.INPUT),
                "tree": _ref("tree", tag=types.ArtifactTag.INPUT),
            },
            store,
            readonly_db,
        )

    assert (missing, unreadable) == ([], [])
    assert types.is_dir_hash(hashes["tree"])
    assert [entry[0] for entry in entries] == [
        str(project / "raw.txt"),
        str(project / "tree" / "a.txt"),
    ], "the file-hash cache learns each file read, never a directory"


# =============================================================================
# Run-cache key and generation bump
# =============================================================================


def _stage_info(
    func: types.StageFunc,
    project: pathlib.Path,
    worker_env: pathlib.Path,
    *,
    deps: dict[str, types.ArtifactRef],
    outs: list[types.ArtifactRef],
    no_commit: bool,
) -> worker.WorkerStageInfo:
    return worker.WorkerStageInfo(
        func=func,
        fingerprint=dict(_FINGERPRINT),
        deps=deps,
        outs=outs,
        store_spec=cast(
            "store_mod.StoreSpec",
            cast(
                "object",
                {
                    "cache_dir": str(worker_env / "files"),
                    "project_root": str(project),
                    "pipeline_name": "skip",
                    "input_bindings": {"raw": "raw.txt"},
                    "checkout_modes": cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
                },
            ),
        ),
        signature=None,
        params=None,
        variant=None,
        overrides={},
        run_id="test_run",
        force=False,
        no_commit=no_commit,
        params_arg_name=None,
        project_root=project,
        state_dir=project / ".pivot",
        state_dir_resolution=project / ".pivot",
        collection_params={},
        incremental_inputs={},
        unsafe_fingerprint=False,
        no_fingerprint=False,
        loaded_sources_token="",
        remote_run_cache=None,
    )


def _upper(data: str) -> str:
    return data.upper()


def test_run_cache_key_marks_metric_outputs_uncacheable(
    project: pathlib.Path, worker_env: pathlib.Path
) -> None:
    """The worker's key equals the one the coordinator (engine.py:1614) and commit build."""
    data_out = _ref(_STAGE, "table")
    metric_out = _ref(_STAGE, "score", tag=types.ArtifactTag.METRIC)
    info = _stage_info(
        _upper,
        project,
        worker_env,
        deps={"data": _ref("raw", tag=types.ArtifactTag.INPUT)},
        outs=[data_out, metric_out],
        no_commit=True,
    )
    dep_hashes: dict[str, HashInfo] = {"raw": FileHash(hash="0123456789abcdef", isexec=False)}

    _, _, input_hash = worker._check_skip_or_run(info, None, dict(_FINGERPRINT), {}, dep_hashes)

    assert input_hash == run_history.local_run_cache_key(
        run_history.compute_run_key(
            dict(_FINGERPRINT),
            {},
            [DepEntry(producer="raw", key=None, hash="0123456789abcdef")],
            [(f"{_STAGE}:table", True), (f"{_STAGE}:score", False)],
        )
    )


@pytest.mark.parametrize("marked", [False, True], ids=["code-changed", "rerun-mark"])
def test_a_marked_lock_never_restores_from_the_run_cache(
    project: pathlib.Path, state_db: state.StateDB, marked: bool
) -> None:
    """The run-cache tier's rule (``take_run_cache_row``): a local row at the stage's key whose
    output the cache holds restores a stage whose lock no longer matches (its code changed), and
    never one whose lock carries a rerun mark (its run executed code its fingerprint does not
    describe, so a row at its key was filed by a run the check never saw)."""
    store = _workspace(project, {"raw": "raw.txt"})
    dep = _ref("raw", tag=types.ArtifactTag.INPUT)
    out = _ref(_STAGE)
    path = store.prepare_output(out)
    path.write_text("OUT")
    output_hash = helpers.commit_output(store, out, path)
    path.unlink()
    dep_hash = FileHash(hash="0123456789abcdef", isexec=False)
    key = run_history.stage_input_hash(
        dict(_FINGERPRINT), {}, [dep], {dep.identity: dep_hash}, [out]
    )
    state_db.apply_deferred_writes(
        _STAGE,
        [],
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
        {**_FINGERPRINT, f"{skip.EDITED_SOURCE_KEY_PREFIX}helpers": ""}
        if marked
        else {"self:consume": "fedcba9876543210"}
    )
    lock_data = LockData(
        code_manifest=manifest,
        params={},
        dep_hashes={dep.identity: dep_hash},
        output_hashes={out.identity: output_hash},
    )
    committed = list[worker.RowRestore]()

    def commit(restored: worker.RowRestore) -> worker.RowRestore:
        committed.append(restored)
        return restored

    taken = worker.take_run_cache_row(
        worker.RunCacheStage(
            name=_STAGE,
            deps={"data": dep},
            outs=[out],
            incremental=False,
            unsafe_fingerprint=False,
            force=False,
            code_manifest=dict(_FINGERPRINT),
            params={},
            dep_hashes={"raw": dep_hash},
            hashed_dirs={},
            lock_data=lock_data,
            instance_of=None,
        ),
        store,
        state_db,
        state_dir=project / ".pivot",
        project_root=project,
        read_remote=None,
        restore=True,
        unit=contextlib.nullcontext,
        commit=commit,
    )

    if marked:
        assert (taken, committed) == (None, [])
        assert not path.exists(), "nothing is restored for a marked lock"
    else:
        assert isinstance(taken, worker.RowRestore)
        assert committed == [taken]
        assert (taken.source, taken.output_hashes) == (
            "local",
            {types.identity_key(out.identity): output_hash},
        )
        assert path.read_text() == "OUT"


def test_completed_run_asks_coordinator_to_bump_output_generations(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """Downstream generation checks depend on every committed run bumping its outputs."""
    (project / "raw.txt").write_text("hello")
    info = _stage_info(
        _upper,
        project,
        worker_env,
        deps={"data": _ref("raw", tag=types.ArtifactTag.INPUT)},
        outs=[_ref(_STAGE)],
        no_commit=False,
    )

    result = worker.execute_stage(_STAGE, info, worker_env, output_queue)

    assert result["status"] == types.StageStatus.RAN, result["reason"]
    assert "deferred_writes" in result
    deferred = result["deferred_writes"]
    assert "increment_outputs" in deferred and deferred["increment_outputs"] is True


# =============================================================================
# File-hash write-backs from the checks the worker makes
# =============================================================================


def test_worker_skipping_by_lock_hands_back_what_it_read_to_decide(
    project: pathlib.Path, worker_env: pathlib.Path, output_queue: mp.Queue[OutputMessage]
) -> None:
    """A stage whose lock matches is cached without running. The worker read the dependency
    and the output to decide; both entries go back to the coordinator, so the next check reads
    neither. Here the first run's deferred writes are not applied, so the second run finds no
    generations and no entries, as after a concurrent run or a coordinator that handed off."""
    raw = project.resolve() / "raw.txt"
    raw.write_text("hello")
    info = _stage_info(
        _upper,
        project,
        worker_env,
        deps={"data": _ref("raw", tag=types.ArtifactTag.INPUT)},
        outs=[_ref(_STAGE)],
        no_commit=False,
    )
    first = worker.execute_stage(_STAGE, info, worker_env, output_queue)
    assert first["status"] == types.StageStatus.RAN, first["reason"]

    second = worker.execute_stage(_STAGE, info, worker_env, output_queue)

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
    store = _workspace(project, {})
    out = _ref(_STAGE)
    path = store.resolve_display_path(out)
    path.parent.mkdir(parents=True)
    path.write_text("OUT")
    output_hash, _ = cache.hash_file(path)
    entries = list[types.FileHashEntry]()

    with state.StateDB(project / ".pivot", readonly=True) as readonly_db:
        restoration = worker.restore_outputs_to_hashes(
            store,
            [out],
            {out.identity: FileHash(hash=output_hash, isexec=False)},
            readonly_db,
            restore=False,
            report_changes=True,
            file_hash_entries=entries,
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
