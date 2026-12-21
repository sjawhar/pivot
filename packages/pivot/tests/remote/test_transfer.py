from __future__ import annotations

import os
import stat
from typing import TYPE_CHECKING

import pytest
import xxhash
import yaml

from pivot import exceptions, project
from pivot.remote import config as remote_config
from pivot.remote import keys
from pivot.remote import storage as remote_mod
from pivot.remote import sync as transfer
from pivot.storage import cache as cache_mod
from pivot.storage import listing, lock, track
from pivot.storage import state as state_mod
from pivot.types import (
    ArtifactIdentity,
    DirManifestEntry,
    FileHash,
    HashInfo,
    LockData,
    RemoteStatus,
    TransferResult,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture
    from types_aiobotocore_s3 import S3Client

    from pivot.registry import RegistryStageInfo


def _helper_make_all_stages(*stage_names: str) -> dict[str, RegistryStageInfo]:
    """Create minimal all_stages dict with only the fields get_target_hashes reads."""
    from pivot.registry import RegistryStageInfo

    return {
        name: RegistryStageInfo(  # pyright: ignore[reportCallIssue] - partial for test
            state_dir=None,
            outs=[],
            input_paths={},
        )
        for name in stage_names
    }


def _helper_write_lock(
    state_dir: Path,
    stage_name: str,
    *,
    outs: dict[str | None, HashInfo] | None = None,
    deps: dict[str, HashInfo] | None = None,
    directories: tuple[listing.HashedDirectory, ...] = (),
) -> lock.StageLock:
    """Write a lock file, with the committed listing of each directory output it records."""
    stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(state_dir))
    stage_lock.write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={ArtifactIdentity(name, None): h for name, h in (deps or {}).items()},
            output_hashes={ArtifactIdentity(stage_name, key): h for key, h in (outs or {}).items()},
        ),
        hashed_dirs={directory["record"]["hash"]: directory for directory in directories},
    )
    return stage_lock


def _helper_hashed_dir(*files: tuple[str, str, int]) -> listing.HashedDirectory:
    """Build a directory record and the listing bytes its hash names."""
    members = listing.DirListing(
        files=[
            DirManifestEntry(relpath=relpath, hash=h, size=size, isexec=False)
            for relpath, h, size in files
        ],
        empty_dirs=[],
    )
    data = listing.encode(members)
    return listing.HashedDirectory(
        record=listing.record_of(members, data), listing=members, data=data
    )


def _helper_cache_object(files_dir: Path, content: bytes) -> str:
    """Put content in a local cache at its xxhash64 key and return the key."""
    content_hash = xxhash.xxh64(content).hexdigest()
    cache_path = cache_mod.get_cache_path(files_dir, content_hash)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(content)
    return content_hash


async def _helper_remote_object(
    s3_remote: remote_mod.S3Remote, client: S3Client, object_hash: str
) -> bytes:
    """Read an object pushed to the moto remote by cache key."""
    response = await client.get_object(
        Bucket=s3_remote.bucket, Key=keys.hash_to_key(s3_remote.prefix, object_hash)
    )
    return await response["Body"].read()


async def _helper_put_remote_object(
    s3_remote: remote_mod.S3Remote, client: S3Client, object_hash: str, content: bytes
) -> None:
    """Put an object on the moto remote by cache key."""
    await client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, object_hash),
        Body=content,
    )


# -----------------------------------------------------------------------------
# Local Cache Hash Scanning Tests
# -----------------------------------------------------------------------------


def test_get_local_cache_hashes_empty(tmp_path: Path) -> None:
    """Empty cache returns empty set."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    result = transfer.get_local_cache_hashes(cache_dir)
    assert result == set()


def test_get_local_cache_hashes_no_files_dir(tmp_path: Path) -> None:
    """Missing files directory returns empty set."""
    cache_dir = tmp_path / "cache"

    result = transfer.get_local_cache_hashes(cache_dir)
    assert result == set()


def test_get_local_cache_hashes(tmp_path: Path) -> None:
    """Scans cache files directory and extracts hashes."""
    cache_dir = tmp_path / "cache"
    files_dir = cache_dir / "files"

    # Create cache structure: files/XX/YYYYYYYY...
    hash1 = "ab" + "c" * 14  # 16 chars total (xxhash64)
    hash2 = "de" + "f" * 14
    hash3 = "12" + "3" * 14

    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    (files_dir / "de").mkdir(parents=True)
    (files_dir / "de" / ("f" * 14)).write_text("content2")

    (files_dir / "12").mkdir(parents=True)
    (files_dir / "12" / ("3" * 14)).write_text("content3")

    result = transfer.get_local_cache_hashes(cache_dir)
    assert result == {hash1, hash2, hash3}


def test_get_local_cache_hashes_ignores_invalid_structure(tmp_path: Path) -> None:
    """Ignores files not matching expected hash structure."""
    cache_dir = tmp_path / "cache"
    files_dir = cache_dir / "files"

    # Valid hash
    valid_hash = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("valid")

    # Invalid: prefix too long
    (files_dir / "abc").mkdir(parents=True)
    (files_dir / "abc" / "def").write_text("invalid")

    # Invalid: wrong total length
    (files_dir / "xy").mkdir(parents=True)
    (files_dir / "xy" / "short").write_text("invalid")

    result = transfer.get_local_cache_hashes(cache_dir)
    assert result == {valid_hash}


# -----------------------------------------------------------------------------
# Target Output Hash Resolution Tests
# -----------------------------------------------------------------------------


@pytest.fixture
def lock_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    # Lock files are at .pivot/stages/, cache at .pivot/cache/
    (tmp_path / ".pivot" / "stages").mkdir(parents=True)
    (tmp_path / ".pivot" / "cache").mkdir(parents=True)
    return tmp_path


def test_get_target_hashes_stage_without_lock_returns_empty(lock_project: Path) -> None:
    """A known stage with no lock has no cache objects to transfer."""
    state_dir = lock_project / ".pivot"

    result = transfer.get_target_hashes(
        ["missing_stage"],
        state_dir,
        all_stages=_helper_make_all_stages("missing_stage"),
        cache_dir=state_dir / "cache",
    )
    assert result == set()


def test_get_target_hashes_file_output(lock_project: Path) -> None:
    """A target stage's file output names its cache object."""
    state_dir = lock_project / ".pivot"

    _helper_write_lock(
        state_dir, "my_stage", outs={None: FileHash(hash="abc123def4567800", isexec=False)}
    )

    result = transfer.get_target_hashes(
        ["my_stage"],
        state_dir,
        all_stages=_helper_make_all_stages("my_stage"),
        cache_dir=state_dir / "cache",
    )
    assert result == {"abc123def4567800"}


def test_get_target_hashes_directory_output_stores_listing_object(lock_project: Path) -> None:
    """A directory output names its listing object and listed files. Without ``unstored`` (a
    pull), the listing the cache lacks is stored there from its committed file."""
    state_dir = lock_project / ".pivot"
    files_dir = state_dir / "cache" / "files"
    directory = _helper_hashed_dir(
        ("file1.txt", "f11e1a5b12345670", 100),
        ("file2.txt", "f11e2a5b23456780", 200),
    )

    _helper_write_lock(
        state_dir,
        "my_stage",
        outs={"output_dir": directory["record"]},
        directories=(directory,),
    )

    result = transfer.get_target_hashes(
        ["my_stage"],
        state_dir,
        all_stages=_helper_make_all_stages("my_stage"),
        cache_dir=state_dir / "cache",
    )

    assert result == {directory["record"]["hash"], "f11e1a5b12345670", "f11e2a5b23456780"}
    assert (
        cache_mod.cached_listing(files_dir, directory["record"], published=None)
        == directory["listing"]
    ), "A pull should find the listing object keyed by the directory hash in the cache"


def test_get_target_hashes_multiple_stage_outputs(lock_project: Path) -> None:
    """Collects target hashes from multiple stages."""
    state_dir = lock_project / ".pivot"

    for i, stage in enumerate(["stage_a", "stage_b"]):
        _helper_write_lock(
            state_dir, stage, outs={None: FileHash(hash=f"a{i}{'0' * 14}", isexec=False)}
        )

    result = transfer.get_target_hashes(
        ["stage_a", "stage_b"],
        state_dir,
        all_stages=_helper_make_all_stages("stage_a", "stage_b"),
        cache_dir=state_dir / "cache",
    )
    assert result == {"a0" + "0" * 14, "a1" + "0" * 14}


def test_get_target_hashes_directory_without_listing_names_listing_object(
    lock_project: Path,
) -> None:
    """A directory whose listing is not local is first transferred as its listing object."""
    state_dir = lock_project / ".pivot"
    directory = _helper_hashed_dir(("a.txt", "af11ea5b12345600", 10))
    stage_lock = _helper_write_lock(
        state_dir,
        "upstream",
        outs={None: directory["record"]},
        directories=(directory,),
    )
    stage_lock.output_listing_path(ArtifactIdentity("upstream", None)).unlink()

    result = transfer.get_target_hashes(
        ["upstream"],
        state_dir,
        all_stages=_helper_make_all_stages("upstream"),
        cache_dir=state_dir / "cache",
    )
    assert result == {directory["record"]["hash"]}


def test_get_target_hashes_names_no_dependency_of_a_stage(lock_project: Path) -> None:
    """A stage target names its outputs, not the upstream outputs it depends on."""
    state_dir = lock_project / ".pivot"
    _helper_write_lock(
        state_dir,
        "my_stage",
        outs={None: FileHash(hash="0abc000000000000", isexec=False)},
        deps={"upstream": FileHash(hash="de01a5b123456700", isexec=False)},
    )
    _helper_write_lock(
        state_dir, "upstream", outs={None: FileHash(hash="de01a5b123456700", isexec=False)}
    )

    result = transfer.get_target_hashes(
        ["my_stage"],
        state_dir,
        all_stages=_helper_make_all_stages("my_stage", "upstream"),
        cache_dir=state_dir / "cache",
    )
    assert result == {"0abc000000000000"}


def test_get_target_hashes_refuses_every_unknown_target(lock_project: Path) -> None:
    """Targets that name no stage, output or tracked path are all refused, by name."""
    state_dir = lock_project / ".pivot"
    _helper_write_lock(
        state_dir, "my_stage", outs={None: FileHash(hash="0abc000000000000", isexec=False)}
    )

    with pytest.raises(exceptions.UnknownTargetError) as raised:
        transfer.get_target_hashes(
            ["no_stage", "my_stage", "missing.csv"],
            state_dir,
            all_stages=_helper_make_all_stages("my_stage"),
            cache_dir=state_dir / "cache",
        )

    assert raised.value.targets == ["no_stage", "missing.csv"]


# -----------------------------------------------------------------------------
# Compare Status Tests
# -----------------------------------------------------------------------------


async def test_compare_status_counts_every_remote_object_for_an_empty_cache(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """With nothing cached (a fresh clone), every object on the remote is one the cache lacks;
    the index keeps each entry the listing holds and drops each one it lacks."""
    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.list_hashes = mocker.AsyncMock(return_value={"abc123def4567890"})
    with state_mod.StateDB(lock_project / ".pivot") as state_db:
        state_db.remote_hashes_add("origin", {"abc123def4567890", "0123456789abcdef"})

        result = await transfer.compare_status(set(), mock_remote, state_db, "origin")
        index = state_db.remote_hashes_intersection(
            "origin", {"abc123def4567890", "0123456789abcdef"}
        )

    assert result == RemoteStatus(local_only=set(), remote_only={"abc123def4567890"}, common=set())
    assert index == {"abc123def4567890"}, "an entry the listing lacks is dropped"


async def test_compare_status_counts_only_what_the_listing_holds(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """An object counts as on the remote only when the listing holds it, whatever the index
    records: an indexed object the listing lacks is one to push, and its entry is dropped; a
    cached object the listing holds is recorded in the index."""
    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.list_hashes = mocker.AsyncMock(
        return_value={"def456abc7890123", "fedcba9876543210"}
    )
    local_hashes = {"abc123def4567890", "def456abc7890123", "111222333444555a"}
    with state_mod.StateDB(lock_project / ".pivot") as state_db:
        state_db.remote_hashes_add("origin", {"abc123def4567890"})

        result = await transfer.compare_status(local_hashes, mock_remote, state_db, "origin")
        index = state_db.remote_hashes_intersection("origin", local_hashes | {"fedcba9876543210"})

    assert result == RemoteStatus(
        local_only={"abc123def4567890", "111222333444555a"},
        remote_only={"fedcba9876543210"},
        common={"def456abc7890123"},
    )
    assert index == {"def456abc7890123"}, "the listing's answer replaces the index's"


# -----------------------------------------------------------------------------
# Push Tests (test async functions directly to avoid nested event loops)
# -----------------------------------------------------------------------------


async def test_push_async_no_local_hashes(lock_project: Path, mocker: MockerFixture) -> None:
    """Push with no local hashes returns zero summary."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)

    result = await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    assert result["transferred"] == 0
    assert result["skipped"] == 0
    assert result["failed"] == 0


async def test_push_async_all_already_on_remote(lock_project: Path, mocker: MockerFixture) -> None:
    """An object the index lists is skipped only once the remote says it holds it: the push asks
    the remote about it, in one batch, and counts it skipped."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    # Set explicitly: an unset answer is a truthy MagicMock for every hash
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: True})
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_hashes_intersection.return_value = {hash1}

    result = await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_remote.bulk_exists.assert_awaited_once_with([hash1], concurrency=mocker.ANY)
    assert (result["transferred"], result["skipped"], result["failed"]) == (0, 1, 0)


async def test_push_async_uploads_missing(lock_project: Path, mocker: MockerFixture) -> None:
    """Push uploads files not on remote."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_hashes_intersection.return_value = set()
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: False})
    mock_remote.upload_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=True)]
    )

    result = await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    assert result["transferred"] == 1
    assert result["skipped"] == 0
    assert result["failed"] == 0
    mock_state.remote_hashes_add.assert_called()


async def test_push_async_handles_failures(lock_project: Path, mocker: MockerFixture) -> None:
    """Push reports failures in summary."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_hashes_intersection.return_value = set()
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: False})
    mock_remote.upload_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=False, error="Upload failed")]
    )

    result = await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    assert result["transferred"] == 0
    assert result["failed"] == 1
    assert "Upload failed" in result["errors"]


async def test_push_async_with_stages(lock_project: Path, mocker: MockerFixture) -> None:
    """Push with specific stages only pushes those stage outputs."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    _helper_write_lock(state_dir, "my_stage", outs={None: FileHash(hash=hash1, isexec=False)})

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_hashes_intersection.return_value = set()
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: False})
    mock_remote.upload_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=True)]
    )

    result = await transfer._push_async(
        cache_dir,
        state_dir,
        mock_remote,
        mock_state,
        "origin",
        targets=["my_stage"],
        all_stages=_helper_make_all_stages("my_stage"),
    )

    assert result["transferred"] == 1


# -----------------------------------------------------------------------------
# Pull Tests (test async functions directly to avoid nested event loops)
# -----------------------------------------------------------------------------


async def test_pull_async_refuses_an_unknown_target(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """Pull of a target that names nothing fails, naming it, and downloads nothing."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)

    with pytest.raises(exceptions.UnknownTargetError, match="'nonexistent'"):
        await transfer._pull_async(
            cache_dir, state_dir, mock_remote, mock_state, "origin", targets=["nonexistent"]
        )

    mock_remote.download_batch.assert_not_called()


async def test_pull_async_all_already_local(lock_project: Path, mocker: MockerFixture) -> None:
    """Pull when all files local returns skipped count."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    _helper_write_lock(state_dir, "my_stage", outs={None: FileHash(hash=hash1, isexec=False)})

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)

    result = await transfer._pull_async(
        cache_dir,
        state_dir,
        mock_remote,
        mock_state,
        "origin",
        targets=["my_stage"],
        all_stages=_helper_make_all_stages("my_stage"),
    )

    assert result["transferred"] == 0
    assert result["skipped"] == 1
    assert result["failed"] == 0


async def test_pull_async_downloads_missing(lock_project: Path, mocker: MockerFixture) -> None:
    """Pull downloads files not in local cache."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"

    hash1 = "ab" + "c" * 14
    _helper_write_lock(state_dir, "my_stage", outs={None: FileHash(hash=hash1, isexec=False)})

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_remote.download_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=True)]
    )

    result = await transfer._pull_async(
        cache_dir,
        state_dir,
        mock_remote,
        mock_state,
        "origin",
        targets=["my_stage"],
        all_stages=_helper_make_all_stages("my_stage"),
    )

    assert result["transferred"] == 1
    assert result["skipped"] == 0
    assert result["failed"] == 0
    mock_state.remote_hashes_add.assert_called()


async def test_pull_async_without_targets_requests_only_referenced_objects(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """Pull without targets requests what each stage's lock and each .pvt file references and
    the remote lists: an object nothing references stays there."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    out_hash = "ab" + "c" * 14
    tracked_hash = "de" + "f" * 14
    _helper_write_lock(state_dir, "my_stage", outs={None: FileHash(hash=out_hash, isexec=False)})
    track.write_pvt_file(
        lock_project / "data.txt.pvt", track.PvtData(path="data.txt", hash=tracked_hash, size=4)
    )

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.list_hashes = mocker.AsyncMock(
        return_value={out_hash, tracked_hash, "0123456789abcdef"}
    )
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_remote.download_batch = mocker.AsyncMock(
        return_value=[
            TransferResult(hash=out_hash, success=True),
            TransferResult(hash=tracked_hash, success=True),
        ]
    )

    result = await transfer._pull_async(
        cache_dir,
        state_dir,
        mock_remote,
        mock_state,
        "origin",
        all_stages=_helper_make_all_stages("my_stage"),
    )

    requested = {hash_ for hash_, _ in mock_remote.download_batch.call_args_list[0].args[0]}
    assert requested == {out_hash, tracked_hash}, "Should request the referenced objects only"
    assert result["transferred"] == 2
    mock_remote.list_hashes.assert_awaited_once()


async def test_untargeted_dry_run_counts_the_files_of_an_older_pivots_inline_listing(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """A lock an older pivot wrote holds its directory's listing inline, and no git HEAD covers
    it. The dry run counts that directory's two files, which the remote lists and the pull
    fetches; the listing object this pivot computes from the inline list is on no remote an
    older pivot pushed to."""
    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files = [
        {"relpath": "a.txt", "hash": "1" * 16, "size": 1, "isexec": False},
        {"relpath": "b.txt", "hash": "2" * 16, "size": 1, "isexec": False},
    ]
    (state_dir / "stages" / "my_stage.lock").write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "code_manifest": {"self:stage": "h"},
                "params": {},
                "deps": [],
                "outs": [{"key": None, "hash": "a" * 16, "manifest": files, "empty_dirs": []}],
            }
        )
    )
    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)

    result = await transfer._pull_dry_run_async(
        cache_dir,
        state_dir,
        mock_remote,
        "origin",
        None,
        1,
        _helper_make_all_stages("my_stage"),
        None,
        {"1" * 16, "2" * 16},
    )
    named = transfer._pull_hashes(cache_dir, state_dir, None, None, None)

    assert result["transferred"] == 2, result
    assert {"1" * 16, "2" * 16} <= named, named


async def test_pull_async_handles_failures(lock_project: Path, mocker: MockerFixture) -> None:
    """Pull reports failures in summary."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"

    hash1 = "ab" + "c" * 14
    _helper_write_lock(state_dir, "my_stage", outs={None: FileHash(hash=hash1, isexec=False)})

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_remote.download_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=False, error="Download failed")]
    )

    result = await transfer._pull_async(
        cache_dir,
        state_dir,
        mock_remote,
        mock_state,
        "origin",
        targets=["my_stage"],
        all_stages=_helper_make_all_stages("my_stage"),
    )

    assert result["transferred"] == 0
    assert result["failed"] == 1
    assert "Download failed" in result["errors"]


async def test_pull_async_requests_only_the_targets_objects(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """Pull of a stage requests its outputs, not the upstream output it depends on."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"

    out_hash = "ab" + "c" * 14
    dep_hash = "de" + "f" * 14
    _helper_write_lock(
        state_dir,
        "my_stage",
        outs={None: FileHash(hash=out_hash, isexec=False)},
        deps={"upstream": FileHash(hash=dep_hash, isexec=False)},
    )

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_remote.download_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=out_hash, success=True)]
    )

    result = await transfer._pull_async(
        cache_dir,
        state_dir,
        mock_remote,
        mock_state,
        "origin",
        targets=["my_stage"],
        all_stages=_helper_make_all_stages("my_stage", "upstream"),
    )

    requested = {hash_ for hash_, _ in mock_remote.download_batch.call_args.args[0]}
    assert requested == {out_hash}, "Should request the output only"
    assert result["transferred"] == 1


# -----------------------------------------------------------------------------
# Utility Function Tests
# -----------------------------------------------------------------------------


def test_create_remote_from_name(lock_project: Path, mocker: MockerFixture) -> None:
    """Creates S3Remote from configured remote name."""

    mocker.patch.object(remote_config, "get_remote_url", return_value="s3://bucket/prefix")
    mocker.patch.object(remote_config, "get_default_remote", return_value="origin")

    remote, name = transfer.create_remote_from_name("origin")

    assert name == "origin"
    assert isinstance(remote, remote_mod.S3Remote)
    assert remote.bucket == "bucket"


def test_create_remote_from_name_default(lock_project: Path, mocker: MockerFixture) -> None:
    """Uses default remote when name is None."""

    mocker.patch.object(remote_config, "get_remote_url", return_value="s3://bucket/prefix")
    mocker.patch.object(remote_config, "get_default_remote", return_value="origin")

    remote, name = transfer.create_remote_from_name(None)

    assert name == "origin"
    assert isinstance(remote, remote_mod.S3Remote)
    assert remote.bucket == "bucket"


def test_create_remote_from_name_single_remote(lock_project: Path, mocker: MockerFixture) -> None:
    """Uses single remote when no default set."""

    mocker.patch.object(remote_config, "get_remote_url", return_value="s3://bucket/prefix")
    mocker.patch.object(remote_config, "get_default_remote", return_value=None)
    mocker.patch.object(remote_config, "list_remotes", return_value={"myremote": "s3://b/p"})

    remote, name = transfer.create_remote_from_name(None)

    assert name == "myremote"


def test_create_remote_from_name_multiple_remotes_error(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """Raises error when multiple remotes and no default."""

    mocker.patch.object(remote_config, "get_remote_url", return_value="s3://bucket/prefix")
    mocker.patch.object(remote_config, "get_default_remote", return_value=None)
    mocker.patch.object(
        remote_config, "list_remotes", return_value={"r1": "s3://b1/p", "r2": "s3://b2/p"}
    )

    with pytest.raises(exceptions.RemoteNotFoundError, match="Could not determine remote name"):
        transfer.create_remote_from_name(None)


# ============================================================================
# Integration Tests (with moto)
# ============================================================================


async def test_push_async_integration(
    tmp_path: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
) -> None:
    """Integration: push files to real moto S3."""
    state_dir = tmp_path / ".pivot"
    cache_dir = state_dir / "cache"
    files_dir = cache_dir / "files"
    files_dir.mkdir(parents=True)

    hash1 = "ab" + "c" * 14
    hash2 = "de" + "f" * 14

    cache_path1 = cache_mod.get_cache_path(files_dir, hash1)
    cache_path1.parent.mkdir(parents=True, exist_ok=True)
    cache_path1.write_bytes(b"content1")

    cache_path2 = cache_mod.get_cache_path(files_dir, hash2)
    cache_path2.parent.mkdir(parents=True, exist_ok=True)
    cache_path2.write_bytes(b"content2")

    state_dir.mkdir(parents=True, exist_ok=True)
    state_db = state_mod.StateDB(state_dir)

    await transfer._push_async(cache_dir, state_dir, s3_remote, state_db, "origin")

    response = await aioboto3_s3_client.get_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, hash1),
    )
    content = await response["Body"].read()
    assert content == b"content1"
    state_db.close()


async def test_push_async_directory_target_sends_listing_and_files_integration(
    lock_project: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
) -> None:
    """A targeted directory push sends its listing object and every listed file object. The
    cache lacks the listing, which the listing file committed beside the lock holds: the push
    sends its bytes from memory, so the remote holds exactly them, and writes nothing into the
    cache."""
    state_dir = lock_project / ".pivot"
    cache_dir = state_dir / "cache"
    files_dir = cache_dir / "files"
    first = b"first file"
    second = b"second file"
    first_hash = _helper_cache_object(files_dir, first)
    second_hash = _helper_cache_object(files_dir, second)
    directory = _helper_hashed_dir(
        ("a.txt", first_hash, len(first)),
        ("nested/b.txt", second_hash, len(second)),
    )
    _helper_write_lock(
        state_dir,
        "my_stage",
        outs={"output_dir": directory["record"]},
        directories=(directory,),
    )
    assert cache_mod.cached_listing(files_dir, directory["record"], published=None) is None
    cached_before = {path.relative_to(files_dir) for path in files_dir.rglob("*")}

    with state_mod.StateDB(state_dir) as state_db:
        result = await transfer._push_async(
            cache_dir,
            state_dir,
            s3_remote,
            state_db,
            "origin",
            targets=["my_stage"],
            all_stages=_helper_make_all_stages("my_stage"),
        )

    assert result == {"transferred": 3, "skipped": 0, "failed": 0, "errors": []}
    assert (
        await _helper_remote_object(s3_remote, aioboto3_s3_client, directory["record"]["hash"])
        == directory["data"]
    )
    assert await _helper_remote_object(s3_remote, aioboto3_s3_client, first_hash) == first
    assert await _helper_remote_object(s3_remote, aioboto3_s3_client, second_hash) == second
    assert {path.relative_to(files_dir) for path in files_dir.rglob("*")} == cached_before, (
        "the push writes nothing into the cache"
    )


async def test_pull_async_integration(
    tmp_path: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration: an untargeted pull fetches from real moto S3 the object a .pvt file
    references, and leaves on the remote an object nothing references."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    hash1 = xxhash.xxh64(b"content1").hexdigest()
    superseded = xxhash.xxh64(b"content0").hexdigest()

    await _helper_put_remote_object(s3_remote, aioboto3_s3_client, hash1, b"content1")
    await _helper_put_remote_object(s3_remote, aioboto3_s3_client, superseded, b"content0")
    track.write_pvt_file(
        tmp_path / "content.txt.pvt", track.PvtData(path="content.txt", hash=hash1, size=8)
    )

    state_dir = tmp_path / ".pivot"
    cache_dir = state_dir / "cache"
    cache_dir.mkdir(parents=True)

    state_db = state_mod.StateDB(state_dir)

    await transfer._pull_async(cache_dir, state_dir, s3_remote, state_db, "origin")

    files_dir = cache_dir / "files"
    cache_path = cache_mod.get_cache_path(files_dir, hash1)
    assert cache_path.read_bytes() == b"content1"
    assert not cache_mod.get_cache_path(files_dir, superseded).exists(), (
        "an object nothing references should stay on the remote"
    )
    state_db.close()


_EXEC_CONTENT = b"#!/bin/sh\necho hi\n"
_EXEC_HASH = xxhash.xxh64(_EXEC_CONTENT).hexdigest()
# A directory holding only the executable run.sh: its listing, and the record its hash names
_EXEC_MEMBERS = listing.DirListing(
    files=[
        DirManifestEntry(relpath="run.sh", hash=_EXEC_HASH, size=len(_EXEC_CONTENT), isexec=True)
    ],
    empty_dirs=[],
)
_EXEC_LISTING = listing.encode(_EXEC_MEMBERS)
_EXEC_DIRECTORY = listing.record_of(_EXEC_MEMBERS, _EXEC_LISTING)


def _helper_track_exec_directory(project_root: Path, state_dir: Path) -> HashInfo:
    """Track the directory ``tools`` holding the executable run.sh, its listing not committed,
    so the pull fetches the listing, then the file it names. Return the record its .pvt reads
    back."""
    pvt_path = project_root / "tools.pvt"
    track.write_pvt_file(
        pvt_path,
        track.PvtData(
            path="tools", hash=_EXEC_DIRECTORY["hash"], size=len(_EXEC_CONTENT), nfiles=1
        ),
    )
    pvt_data = track.read_pvt_file(pvt_path)
    assert pvt_data is not None
    return track.pvt_to_hash_info(pvt_data)


def _helper_lock_exec_file_output(project_root: Path, state_dir: Path) -> HashInfo:
    """Record the executable run.sh as stage ``tools``'s single-file output, in the lock a run
    writes. Return the record that lock reads back."""
    stage_lock = _helper_write_lock(
        state_dir, "tools", outs={None: FileHash(hash=_EXEC_HASH, isexec=True)}
    )
    lock_data = stage_lock.read(foresee=None)
    assert lock_data is not None
    return lock_data["output_hashes"][ArtifactIdentity("tools", None)]


@pytest.mark.parametrize(
    ("record_output", "remote_objects", "restored_file"),
    [
        pytest.param(
            _helper_track_exec_directory,
            {_EXEC_HASH: _EXEC_CONTENT, _EXEC_DIRECTORY["hash"]: _EXEC_LISTING},
            "run.sh",
            id="directory-member",
        ),
        pytest.param(
            _helper_lock_exec_file_output,
            {_EXEC_HASH: _EXEC_CONTENT},
            "",
            id="single-file-output",
        ),
    ],
)
async def test_pull_then_checkout_preserves_executable_bit_integration(
    tmp_path: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
    record_output: Callable[[Path, Path], HashInfo],
    remote_objects: dict[str, bytes],
    restored_file: str,
) -> None:
    """An executable file keeps its executable bit after `pivot pull` into an empty cache and a
    checkout to a path that does not exist: a file of a directory output, and a single-file
    output.

    A pull writes each downloaded cache object by content hash alone, with no
    executable bit (always 0o444). The pulled listing, or the lock, records the bit. Checking it
    out in the default mode order, HARDLINK first, must still produce an executable workspace
    file, by falling back to COPY rather than serving the pulled object's own (wrong)
    permissions, and must leave the pulled object 0o444.
    """
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    for object_hash, content in remote_objects.items():
        await _helper_put_remote_object(s3_remote, aioboto3_s3_client, object_hash, content)
    state_dir = tmp_path / ".pivot"
    cache_dir = state_dir / "cache"
    cache_dir.mkdir(parents=True)
    output_hash = record_output(tmp_path, state_dir)
    state_db = state_mod.StateDB(state_dir)

    await transfer._pull_async(cache_dir, state_dir, s3_remote, state_db, "origin")
    state_db.close()

    files_dir = cache_dir / "files"
    assert {
        object_hash: cache_mod.get_cache_path(files_dir, object_hash).read_bytes()
        for object_hash in remote_objects
    } == remote_objects
    pulled_cache_path = cache_mod.get_cache_path(files_dir, _EXEC_HASH)
    assert stat.S_IMODE(pulled_cache_path.stat().st_mode) == 0o444, (
        "pull has no isexec to write; sanity check"
    )

    output = tmp_path / "restored"
    assert cache_mod.restore_from_cache(
        output,
        output_hash,
        files_dir,
        checkout_modes=cache_mod.DEFAULT_CHECKOUT_MODE_ORDER,
    )

    restored = output / restored_file
    assert os.access(restored, os.X_OK), "checkout must restore the executable bit"
    assert restored.stat().st_ino != pulled_cache_path.stat().st_ino, "the checkout is a copy"
    assert stat.S_IMODE(pulled_cache_path.stat().st_mode) == 0o444


async def test_push_pull_roundtrip_integration(
    tmp_path: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration: push then pull to verify roundtrip."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    hash1 = xxhash.xxh64(b"original").hexdigest()
    track.write_pvt_file(
        tmp_path / "original.txt.pvt", track.PvtData(path="original.txt", hash=hash1, size=8)
    )

    state_dir1 = tmp_path / ".pivot1"
    cache_dir1 = state_dir1 / "cache"
    files_dir1 = cache_dir1 / "files"
    files_dir1.mkdir(parents=True)

    cache_path1 = cache_mod.get_cache_path(files_dir1, hash1)
    cache_path1.parent.mkdir(parents=True, exist_ok=True)
    cache_path1.write_bytes(b"original")

    state_db1 = state_mod.StateDB(state_dir1)

    await transfer._push_async(cache_dir1, state_dir1, s3_remote, state_db1, "origin")

    state_dir2 = tmp_path / ".pivot2"
    cache_dir2 = state_dir2 / "cache"
    cache_dir2.mkdir(parents=True)
    state_db2 = state_mod.StateDB(state_dir2)

    await transfer._pull_async(cache_dir2, state_dir2, s3_remote, state_db2, "origin")

    files_dir2 = cache_dir2 / "files"
    cache_path2 = cache_mod.get_cache_path(files_dir2, hash1)
    assert cache_path2.read_bytes() == b"original"
    state_db1.close()
    state_db2.close()


async def test_compare_status_integration(
    tmp_path: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
) -> None:
    """Integration: compare local vs remote status from the remote's listing."""
    hash_common = "de" + "f" * 14
    hash_local_only = "12" + "3" * 14

    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, hash_common),
        Body=b"remote2",
    )

    state_dir = tmp_path / ".pivot"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_db = state_mod.StateDB(state_dir)

    status = await transfer.compare_status(
        {hash_common, hash_local_only},
        s3_remote,
        state_db,
        "origin",
    )

    assert status["remote_only"] == set()
    assert status["local_only"] == {hash_local_only}
    assert status["common"] == {hash_common}
    state_db.close()


async def test_pull_async_target_leaves_dependencies_on_the_remote_integration(
    tmp_path: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integration: a targeted pull fetches the stage's outputs; its dependency stays remote."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    out_hash = xxhash.xxh64(b"main_file").hexdigest()
    dep_hash = xxhash.xxh64(b"dependency_file").hexdigest()

    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, out_hash),
        Body=b"main_file",
    )
    await aioboto3_s3_client.put_object(
        Bucket=s3_remote.bucket,
        Key=keys.hash_to_key(s3_remote.prefix, dep_hash),
        Body=b"dependency_file",
    )

    state_dir = tmp_path / ".pivot"
    cache_dir = state_dir / "cache"
    cache_dir.mkdir(parents=True)

    _helper_write_lock(
        state_dir,
        "my_stage",
        outs={None: FileHash(hash=out_hash, isexec=False)},
        deps={"upstream": FileHash(hash=dep_hash, isexec=False)},
    )

    state_db = state_mod.StateDB(state_dir)

    await transfer._pull_async(
        cache_dir,
        state_dir,
        s3_remote,
        state_db,
        "origin",
        targets=["my_stage"],
        all_stages=_helper_make_all_stages("my_stage", "upstream"),
    )

    files_dir = cache_dir / "files"
    assert cache_mod.get_cache_path(files_dir, out_hash).read_bytes() == b"main_file"
    assert not cache_mod.get_cache_path(files_dir, dep_hash).exists()
    state_db.close()


async def test_pull_async_directory_target_fetches_listing_then_files_integration(
    lock_project: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
) -> None:
    """A targeted directory whose listing is not local fetches its listing, then its files."""
    first = b"first pulled file"
    second = b"second pulled file"
    first_hash = xxhash.xxh64(first).hexdigest()
    second_hash = xxhash.xxh64(second).hexdigest()
    directory = _helper_hashed_dir(
        ("a.txt", first_hash, len(first)),
        ("nested/b.txt", second_hash, len(second)),
    )
    for object_hash, content in (
        (directory["record"]["hash"], directory["data"]),
        (first_hash, first),
        (second_hash, second),
    ):
        await _helper_put_remote_object(s3_remote, aioboto3_s3_client, object_hash, content)

    state_dir = lock_project / ".pivot"
    cache_dir = state_dir / "cache"
    files_dir = cache_dir / "files"
    stage_lock = _helper_write_lock(
        state_dir,
        "my_stage",
        outs={"output_dir": directory["record"]},
        directories=(directory,),
    )
    stage_lock.output_listing_path(ArtifactIdentity("my_stage", "output_dir")).unlink()

    with state_mod.StateDB(state_dir) as state_db:
        result = await transfer._pull_async(
            cache_dir,
            state_dir,
            s3_remote,
            state_db,
            "origin",
            targets=["my_stage"],
            all_stages=_helper_make_all_stages("my_stage"),
        )

    assert result == {"transferred": 3, "skipped": 0, "failed": 0, "errors": []}
    assert (
        cache_mod.cached_listing(files_dir, directory["record"], published=None)
        == directory["listing"]
    )
    assert cache_mod.get_cache_path(files_dir, first_hash).read_bytes() == first
    assert cache_mod.get_cache_path(files_dir, second_hash).read_bytes() == second


async def test_pull_async_directory_target_with_committed_listing_integration(
    lock_project: Path,
    s3_remote: remote_mod.S3Remote,
    aioboto3_s3_client: S3Client,
) -> None:
    """A targeted directory output with a committed listing names its listing object and
    listed files. The committed listing is copied into the local cache, so only file objects
    are fetched."""
    member = b"directory output file"
    member_hash = xxhash.xxh64(member).hexdigest()
    directory = _helper_hashed_dir(("input.txt", member_hash, len(member)))
    await _helper_put_remote_object(s3_remote, aioboto3_s3_client, member_hash, member)

    state_dir = lock_project / ".pivot"
    cache_dir = state_dir / "cache"
    files_dir = cache_dir / "files"
    _helper_write_lock(
        state_dir,
        "upstream",
        outs={None: directory["record"]},
        directories=(directory,),
    )

    with state_mod.StateDB(state_dir) as state_db:
        result = await transfer._pull_async(
            cache_dir,
            state_dir,
            s3_remote,
            state_db,
            "origin",
            targets=["upstream"],
            all_stages=_helper_make_all_stages("upstream"),
        )

    assert result == {"transferred": 1, "skipped": 1, "failed": 0, "errors": []}
    assert (
        cache_mod.cached_listing(files_dir, directory["record"], published=None)
        == directory["listing"]
    )
    assert cache_mod.get_cache_path(files_dir, member_hash).read_bytes() == member


# -----------------------------------------------------------------------------
# URL Change Detection Tests
# -----------------------------------------------------------------------------


async def test_push_url_change_clears_index(lock_project: Path, mocker: MockerFixture) -> None:
    """Push detects URL change and clears index."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.url = "s3://bucket/new-prefix"
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_get_url.return_value = "s3://bucket/old-prefix"
    mock_state.remote_hashes_intersection.return_value = set()
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: False})
    mock_remote.upload_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=True)]
    )

    await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_state.remote_index_clear.assert_called_once_with("origin")
    mock_state.remote_set_url.assert_called_once_with("origin", "s3://bucket/new-prefix")


async def test_push_first_use_sets_url_without_clear(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """Push on first use sets URL without clearing."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.url = "s3://bucket/prefix"
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_get_url.return_value = None
    mock_state.remote_hashes_intersection.return_value = set()
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: False})
    mock_remote.upload_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=True)]
    )

    await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_state.remote_set_url.assert_called_once_with("origin", "s3://bucket/prefix")
    mock_state.remote_index_clear.assert_not_called()


async def test_push_same_url_no_clear(lock_project: Path, mocker: MockerFixture) -> None:
    """Push with same URL does not clear index."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    files_dir = cache_dir / "files"

    hash1 = "ab" + "c" * 14
    (files_dir / "ab").mkdir(parents=True)
    (files_dir / "ab" / ("c" * 14)).write_text("content1")

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.url = "s3://bucket/prefix"
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_get_url.return_value = "s3://bucket/prefix"
    mock_state.remote_hashes_intersection.return_value = set()
    mock_remote.bulk_exists = mocker.AsyncMock(return_value={hash1: False})
    mock_remote.upload_batch = mocker.AsyncMock(
        return_value=[TransferResult(hash=hash1, success=True)]
    )

    await transfer._push_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_state.remote_index_clear.assert_not_called()
    mock_state.remote_set_url.assert_not_called()


async def test_pull_url_change_clears_index(lock_project: Path, mocker: MockerFixture) -> None:
    """Pull detects URL change and clears index."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    (cache_dir / "files").mkdir(parents=True)

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.url = "s3://bucket/new-prefix"
    mock_remote.list_hashes = mocker.AsyncMock(return_value=set())
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_get_url.return_value = "s3://bucket/old-prefix"

    await transfer._pull_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_state.remote_index_clear.assert_called_once_with("origin")
    mock_state.remote_set_url.assert_called_once_with("origin", "s3://bucket/new-prefix")


async def test_pull_first_use_sets_url_without_clear(
    lock_project: Path, mocker: MockerFixture
) -> None:
    """Pull on first use sets URL without clearing."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    (cache_dir / "files").mkdir(parents=True)

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.url = "s3://bucket/prefix"
    mock_remote.list_hashes = mocker.AsyncMock(return_value=set())
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_get_url.return_value = None

    await transfer._pull_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_state.remote_set_url.assert_called_once_with("origin", "s3://bucket/prefix")
    mock_state.remote_index_clear.assert_not_called()


async def test_pull_same_url_no_clear(lock_project: Path, mocker: MockerFixture) -> None:
    """Pull with same URL does not clear index."""

    cache_dir = lock_project / ".pivot" / "cache"
    state_dir = lock_project / ".pivot"
    (cache_dir / "files").mkdir(parents=True)

    mock_remote = mocker.Mock(spec=remote_mod.S3Remote)
    mock_remote.url = "s3://bucket/prefix"
    mock_remote.list_hashes = mocker.AsyncMock(return_value=set())
    mock_state = mocker.Mock(spec=state_mod.StateDB)
    mock_state.remote_get_url.return_value = "s3://bucket/prefix"

    await transfer._pull_async(cache_dir, state_dir, mock_remote, mock_state, "origin")

    mock_state.remote_index_clear.assert_not_called()
    mock_state.remote_set_url.assert_not_called()
