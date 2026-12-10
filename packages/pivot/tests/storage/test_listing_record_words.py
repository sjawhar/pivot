"""Listing refusals name the run-cache row, lock or .pvt whose record they checked."""

from __future__ import annotations

import errno
import functools
import os
import pathlib
from typing import TYPE_CHECKING, Annotated, NamedTuple, cast

import pytest
import xxhash
import yaml

from pivot import (
    compose,
    config,
    exceptions,
    executor,
    expansion,
    explain,
    loaders,
    status,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.config import io as config_io
from pivot.remote import sync
from pivot.storage import cache, listing, lock

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture

    from pivot.remote.protocol import RemoteStorage

# =============================================================================
# A run-cache row's listing, read as production reads it, forged in the cache
# =============================================================================

# Bytes no listing of the project hashes to
_FORGED = b"forged listing bytes\n"


def _stage_plan(
    plan: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in plan.items()}


def _stage_cut(entry: dict[str, int]) -> dict[str, int]:
    return {"cut": entry["value"]}


def _pipeline(root: pathlib.Path) -> compose.Pipeline:
    """p/_stage_plan writes a directory of one file per key; p/_stage_cut is mapped over it."""
    with compose.Pipeline("p", root=root) as pipeline:
        plan = compose.stage(_stage_plan)(pipeline.input("plan.yaml", t=dict[str, int]))
        compose.stage(_stage_cut)(pipeline.map(plan))
    return pipeline


def _helper_walked_from_cache(
    _directory: types.ArtifactIdentity, _directory_hash: str
) -> explain.WalkListing | None:
    """The run-cache walk resolved the producer from a row and read no listing of it, so a
    reader takes the cache's object, as a restore of the row reads it."""
    return explain.WalkListing(None)


class _Words(NamedTuple):
    """The reason each read of the forged listing gives."""

    walked: dict[types.ArtifactIdentity, str]
    """``listed_file_hashes`` of a producer the walk resolved from a row."""
    expanded: str
    """The refusal of the template mapped over that producer's directory."""
    lock_first: dict[types.ArtifactIdentity, str]
    """``listed_file_hashes`` of an older pivot's lock (its listing read with no committed
    file), first into a shared read cache."""
    walked_after_lock: dict[types.ArtifactIdentity, str]
    """Then the walked row's, into the same read cache."""


def test_a_walked_row_names_the_run_cache_row(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A producer the run-cache walk resolved from a row reads its directory's listing from the
    cache (``WalkListing(None)``). With that object overwritten by bytes that hash to another
    value, the refusal names the run-cache row: in the reason ``listed_file_hashes`` gives each
    dependency on the directory's files, and in the template's refusal ``expand_current`` gives.
    A lock's read of the same hash with no committed file, an older pivot's lock, keeps the
    lock's words, and the walked row's read after it in a shared read cache still gives its
    own."""
    root = set_project_root
    monkeypatch.chdir(root)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "plan.yaml").write_text(yaml.safe_dump({"a": 1, "b": 2}))
    executor.run(pipeline=_pipeline(root))
    pipeline = _pipeline(root)
    expanded, _ = status.expand_current(pipeline)
    instances = expanded["expanded"]["p/_stage_cut"]
    assert instances == ["p/_stage_cut@a", "p/_stage_cut@b"], expanded
    deps = [ref for name in instances for ref in pipeline.get_stage(name)["deps"].values()]
    producer = pipeline.get_stage("p/_stage_plan")
    default_state_dir = config.locate_state_dir()
    files_dir = config.locate_cache_dir() / "files"
    lock_data = expansion.stage_lock(producer, default_state_dir).read(cache_dir=files_dir)
    assert lock_data is not None
    record = expansion.recorded_directory(producer["outs"][0].identity, lock_data)
    assert record is not None
    cached = cache.resolve_cache_object_path(files_dir, record["hash"], notice=False)
    assert cached is not None
    cached.chmod(0o644)
    cached.write_bytes(_FORGED)
    outputs = explain.merged_output_hashes([lock_data])
    stages_dirs = {"p/_stage_plan": explain.stages_dir(producer, default_state_dir)}
    # What ``StageLock.read`` gives for a lock an older pivot wrote: its listing is the cache's
    older = lock_data.copy()
    older["older_format"] = True

    walked = dict[types.ArtifactIdentity, str]()
    explain.listed_file_hashes(
        outputs,
        {"p/_stage_plan": lock_data},
        deps,
        stages_dirs,
        files_dir,
        walked,
        resolved=_helper_walked_from_cache,
    )
    refusals = expansion.expand_current(
        pipeline,
        {"p/_stage_plan": lock_data},
        {},
        default_state_dir=default_state_dir,
        cache_dir=files_dir,
        resolved=_helper_walked_from_cache,
    )["not_expanded"]
    read: explain.ReadListings = {}
    lock_first = dict[types.ArtifactIdentity, str]()
    explain.listed_file_hashes(
        outputs, {"p/_stage_plan": older}, deps, stages_dirs, files_dir, lock_first, read=read
    )
    walked_after_lock = dict[types.ArtifactIdentity, str]()
    explain.listed_file_hashes(
        outputs,
        {"p/_stage_plan": older},
        deps,
        stages_dirs,
        files_dir,
        walked_after_lock,
        resolved=_helper_walked_from_cache,
        read=read,
    )

    refusal = (
        f"{cached}: its bytes hash to {xxhash.xxh64(_FORGED).hexdigest()}, "
        + f"not to the directory hash {record['hash']}"
    )
    files = [
        types.ArtifactIdentity("p/_stage_plan", "a.yaml"),
        types.ArtifactIdentity("p/_stage_plan", "b.yaml"),
    ]
    row = dict.fromkeys(files, f"{refusal} its run-cache row records")
    assert _Words(
        walked=walked,
        expanded=refusals["p/_stage_cut"],
        lock_first=lock_first,
        walked_after_lock=walked_after_lock,
    ) == _Words(
        walked=row,
        expanded=(
            f"cannot expand over the files of 'p/_stage_plan': {refusal} its run-cache row records"
        ),
        lock_first=dict.fromkeys(files, f"{refusal} its lock or .pvt records"),
        walked_after_lock=row,
    )


# =============================================================================
# A dry run's fetch of a listing a walked row records, forged on the remote
# =============================================================================


class _ForgingRemote:
    """A remote whose every object downloads as ``_FORGED``; keeps the path it wrote each to."""

    url: str = "s3://forging/cache"
    written: dict[str, pathlib.Path]

    def __init__(self) -> None:
        self.written = dict[str, pathlib.Path]()

    async def download_batch(
        self,
        items: list[tuple[str, pathlib.Path]],
        concurrency: int = 1,
        callback: Callable[[int, int, str], None] | None = None,
        *,
        readonly: bool = False,
    ) -> list[types.TransferResult]:
        results = list[types.TransferResult]()
        for cache_hash, local_path in items:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(_FORGED)
            self.written[cache_hash] = local_path
            results.append(types.TransferResult(hash=cache_hash, success=True))
        return results


# The one file of each directory ``_helper_one_file_listing`` lists: ``hello``, 5 bytes
_FILE_HASH = xxhash.xxh64(b"hello").hexdigest()


def _helper_one_file_listing(relpath: str) -> listing.HashedDirectory:
    """The canonical listing of a directory holding the one file ``relpath``, with its bytes and
    the record a lock or a row keeps of that directory."""
    members = listing.DirListing(
        files=[types.DirManifestEntry(relpath=relpath, hash=_FILE_HASH, size=5, isexec=False)],
        empty_dirs=[],
    )
    data = listing.encode(members)
    return listing.HashedDirectory(
        record=listing.record_of(members, data), listing=members, data=data
    )


def _record_of_one_file(relpath: str) -> types.DirHash:
    """The record a lock or a row keeps of a directory holding the one file ``relpath``."""
    return _helper_one_file_listing(relpath)["record"]


def _helper_hash_refusal(source: pathlib.Path | str, directory_hash: str, words: str) -> str:
    """The refusal of ``_FORGED`` read at ``source`` (a path, or a name such as a cache
    object's) for ``directory_hash``, ending with ``words``. ``_FORGED``'s digest is the one the
    xxhash library gives, not ``listing.digest``'s."""
    return (
        f"{source}: its bytes hash to {xxhash.xxh64(_FORGED).hexdigest()}, "
        + f"not to the directory hash {directory_hash} {words}"
    )


def _helper_metadata_refusal(source: pathlib.Path | str, record: types.DirHash, words: str) -> str:
    """The refusal of ``_helper_one_file_listing``'s bytes (1 file of 5 bytes), read at
    ``source``, by ``record``, whose file count or size differs: ``words``, then the record's
    count and size."""
    return (
        f"{source}: lists 1 files of 5 bytes, but {words} "
        + f"{record['nfiles']} files of {record['size']} bytes"
    )


def test_a_fetched_listing_names_its_record() -> None:
    """A dry run reads a listing it lacks from the remote (``sync.read_remote_listings``). With
    each listing object forged there, the error for a hash the ``recorded_by`` mapping names as a
    run-cache row's names the row; a hash the mapping lacks, and every hash of a call with no
    mapping, names a lock's or a ``.pvt``'s."""
    row = _record_of_one_file("row.txt")
    lock = _record_of_one_file("lock.txt")
    records = {row["hash"]: row, lock["hash"]: lock}
    unmapped = _ForgingRemote()
    mapped = _ForgingRemote()

    unmapped_listings, unmapped_errors = sync.read_remote_listings(
        cast("RemoteStorage", cast("object", unmapped)), records, 1
    )

    assert (unmapped_listings, sorted(unmapped_errors)) == (
        {},
        sorted(
            [
                _helper_hash_refusal(
                    unmapped.written[row["hash"]], row["hash"], "its lock or .pvt records"
                ),
                _helper_hash_refusal(
                    unmapped.written[lock["hash"]], lock["hash"], "its lock or .pvt records"
                ),
            ]
        ),
    )

    mapped_listings, mapped_errors = sync.read_remote_listings(
        cast("RemoteStorage", cast("object", mapped)),
        records,
        1,
        recorded_by={row["hash"]: listing.RUN_CACHE_ROW_RECORDS},
    )

    assert (mapped_listings, sorted(mapped_errors)) == (
        {},
        sorted(
            [
                _helper_hash_refusal(
                    mapped.written[row["hash"]], row["hash"], "its run-cache row records"
                ),
                _helper_hash_refusal(
                    mapped.written[lock["hash"]], lock["hash"], "its lock or .pvt records"
                ),
            ]
        ),
    )


def _helper_row_lock_data(record: types.DirHash) -> types.LockData:
    """Lock data whose one output, p/plan's directory at ``data/p/plan``, is ``record``. A test
    passes it to ``StageLock.write`` with the run-cache row's words (``recorded_by``), as a
    restore from a row commits a row's record."""
    identity = types.ArtifactIdentity("p/plan", None)
    return types.LockData(
        code_manifest={"self:plan": "h"},
        params={},
        dep_hashes={},
        output_hashes={identity: record},
        output_paths={identity: "data/p/plan"},
    )


@pytest.fixture
def row_commit(
    set_project_root: pathlib.Path,
) -> tuple[lock.StageLock, listing.HashedDirectory, types.LockData]:
    hashed = _helper_one_file_listing("a.txt")
    row_data = _helper_row_lock_data(hashed["record"])
    stage_lock = lock.StageLock("p/plan", set_project_root / ".pivot" / "stages")
    stage_lock.write(row_data, hashed_dirs={hashed["record"]["hash"]: hashed})
    assert stage_lock.read(cache_dir=set_project_root / ".pivot" / "cache" / "files") == row_data
    return stage_lock, hashed, row_data


def _helper_moved_lock(root: pathlib.Path, row_data: types.LockData) -> lock.StageLock:
    """Read the existing lock after a real core.state_dir change, without moving its listing."""
    config_io.set_config_value("core.state_dir", ".state")
    moved = lock.StageLock("p/plan", root / ".state" / "stages")
    assert moved.read(cache_dir=root / ".state" / "cache" / "files") == row_data
    assert moved.read_path == root / ".pivot" / "stages" / "p" / "plan.lock"
    return moved


def test_a_row_commit_refuses_a_bad_cache_copy_beside_a_matching_source(
    set_project_root: pathlib.Path,
    row_commit: tuple[lock.StageLock, listing.HashedDirectory, types.LockData],
) -> None:
    """A relocated commit checks the matching source against the cache before copying it."""
    original, hashed, row_data = row_commit
    moved = _helper_moved_lock(set_project_root, row_data)
    identity = types.ArtifactIdentity("p/plan", None)
    source = moved.output_listing_path(identity)
    target = listing.output_listing_path(moved.stages_dir, identity)
    files_dir = set_project_root / ".state" / "cache" / "files"
    record = hashed["record"]
    listing.store_object(files_dir, record["hash"], hashed["data"])
    cached = cache.get_cache_path(files_dir, record["hash"])
    cached.chmod(0o644)
    cached.write_bytes(_FORGED)
    before = original.path.read_bytes()
    assert source != target and source.read_bytes() == hashed["data"] and not target.exists()

    with pytest.raises(exceptions.CachedListingHashError) as exc_info:
        moved.write(row_data, cache_dir=files_dir, recorded_by=listing.RUN_CACHE_ROW_RECORDS)

    assert type(exc_info.value) is exceptions.CachedListingHashError
    assert str(exc_info.value) == _helper_hash_refusal(
        cached, record["hash"], "its run-cache row records"
    )
    assert original.path.read_bytes() == before
    assert source.read_bytes() == hashed["data"] and not target.exists()
    assert not moved.path.exists()


@pytest.mark.parametrize(
    ("nfiles", "size"), [pytest.param(2, 5, id="nfiles"), pytest.param(1, 6, id="size")]
)
def test_a_row_commit_refuses_bad_metadata_in_a_matching_source(
    set_project_root: pathlib.Path,
    row_commit: tuple[lock.StageLock, listing.HashedDirectory, types.LockData],
    nfiles: int,
    size: int,
) -> None:
    """Matching source bytes still have to agree with the row's file count and byte count."""
    original, hashed, row_data = row_commit
    moved = _helper_moved_lock(set_project_root, row_data)
    identity = types.ArtifactIdentity("p/plan", None)
    source = moved.output_listing_path(identity)
    target = listing.output_listing_path(moved.stages_dir, identity)
    record = types.DirHash(hash=hashed["record"]["hash"], nfiles=nfiles, size=size)
    refused = _helper_row_lock_data(record)
    before = original.path.read_bytes()
    assert source != target and source.read_bytes() == hashed["data"] and not target.exists()

    with pytest.raises(exceptions.ListingRecordMismatchError) as exc_info:
        moved.write(
            refused,
            cache_dir=set_project_root / ".state" / "cache" / "files",
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        )

    assert type(exc_info.value) is exceptions.ListingRecordMismatchError
    assert str(exc_info.value) == _helper_metadata_refusal(
        source, record, "its run-cache row records"
    )
    assert original.path.read_bytes() == before
    assert source.read_bytes() == hashed["data"] and not target.exists()
    assert not moved.path.exists()


@pytest.mark.parametrize(
    ("nfiles", "size"), [pytest.param(2, 5, id="nfiles"), pytest.param(1, 6, id="size")]
)
def test_a_row_commit_refuses_bad_target_metadata_but_keeps_dependency_words(
    set_project_root: pathlib.Path,
    row_commit: tuple[lock.StageLock, listing.HashedDirectory, types.LockData],
    nfiles: int,
    size: int,
) -> None:
    """Output metadata names the restored row; a dependency's metadata still names its lock."""
    stage_lock, hashed, row_data = row_commit
    identity = types.ArtifactIdentity("p/plan", None)
    target = stage_lock.output_listing_path(identity)
    files_dir = set_project_root / ".pivot" / "cache" / "files"
    record = types.DirHash(hash=hashed["record"]["hash"], nfiles=nfiles, size=size)
    refused = _helper_row_lock_data(record)
    before = stage_lock.path.read_bytes()
    assert target.read_bytes() == hashed["data"]
    assert not cache.get_cache_path(files_dir, record["hash"]).exists()

    with pytest.raises(exceptions.ListingRecordMismatchError) as exc_info:
        stage_lock.write(refused, cache_dir=files_dir, recorded_by=listing.RUN_CACHE_ROW_RECORDS)

    assert type(exc_info.value) is exceptions.ListingRecordMismatchError
    assert str(exc_info.value) == _helper_metadata_refusal(
        target, record, "its run-cache row records"
    )
    dependency = types.ArtifactIdentity("input", None)
    input_path = "data/raw/input"
    input_listing = stage_lock.input_listing_path(input_path)
    input_listing.parent.mkdir(parents=True, exist_ok=True)
    input_listing.write_bytes(hashed["data"])
    row_data["dep_hashes"] = {dependency: record}

    with pytest.raises(exceptions.ListingRecordMismatchError) as dep_info:
        stage_lock.write(
            row_data,
            input_paths={dependency: input_path},
            cache_dir=files_dir,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        )

    assert type(dep_info.value) is exceptions.ListingRecordMismatchError
    assert str(dep_info.value) == _helper_metadata_refusal(
        input_listing, record, "its lock or .pvt records"
    )
    assert stage_lock.path.read_bytes() == before
    assert target.read_bytes() == input_listing.read_bytes() == hashed["data"]


def test_a_row_commit_checks_the_target_bytes_against_the_row(
    set_project_root: pathlib.Path,
    row_commit: tuple[lock.StageLock, listing.HashedDirectory, types.LockData],
) -> None:
    stage_lock, hashed, row_data = row_commit
    target = stage_lock.output_listing_path(types.ArtifactIdentity("p/plan", None))
    target.write_bytes(_FORGED)
    files_dir = set_project_root / ".pivot" / "cache" / "files"
    before = stage_lock.path.read_bytes()
    assert not cache.get_cache_path(files_dir, hashed["record"]["hash"]).exists()

    with pytest.raises(exceptions.ListingUnavailableError) as exc_info:
        stage_lock.write(row_data, cache_dir=files_dir, recorded_by=listing.RUN_CACHE_ROW_RECORDS)

    assert type(exc_info.value) is exceptions.ListingUnavailableError
    assert str(exc_info.value) == _helper_hash_refusal(
        target, hashed["record"]["hash"], "its run-cache row records"
    )
    assert stage_lock.path.read_bytes() == before and target.read_bytes() == _FORGED


def test_a_row_commit_checks_the_cache_even_when_the_target_matches(
    set_project_root: pathlib.Path,
    row_commit: tuple[lock.StageLock, listing.HashedDirectory, types.LockData],
) -> None:
    stage_lock, hashed, row_data = row_commit
    target = stage_lock.output_listing_path(types.ArtifactIdentity("p/plan", None))
    files_dir = set_project_root / ".pivot" / "cache" / "files"
    record = hashed["record"]
    listing.store_object(files_dir, record["hash"], hashed["data"])
    cached = cache.get_cache_path(files_dir, record["hash"])
    cached.chmod(0o644)
    cached.write_bytes(_FORGED)
    before = stage_lock.path.read_bytes()
    assert target.read_bytes() == hashed["data"]

    with pytest.raises(exceptions.CachedListingHashError) as exc_info:
        stage_lock.write(row_data, cache_dir=files_dir, recorded_by=listing.RUN_CACHE_ROW_RECORDS)

    assert type(exc_info.value) is exceptions.CachedListingHashError
    assert str(exc_info.value) == _helper_hash_refusal(
        cached, record["hash"], "its run-cache row records"
    )
    assert stage_lock.path.read_bytes() == before and target.read_bytes() == hashed["data"]


def _helper_publish_when_absent(
    path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
    *,
    object_path: pathlib.Path,
    data: bytes,
    real_lstat: Callable[..., os.stat_result],
    dir_fd: int | None = None,
) -> os.stat_result:
    """``os.lstat`` while another process publishes ``data`` at ``object_path``: a lookup that
    finds no object there still sees none, and every lookup after it finds the object."""
    if os.fspath(path) == os.fspath(object_path) and not object_path.exists():
        object_path.parent.mkdir(parents=True, exist_ok=True)
        object_path.write_bytes(data)
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(object_path))
    return real_lstat(path, dir_fd=dir_fd)


def _helper_object_hash_refusal(cached: pathlib.Path, record: types.DirHash) -> str:
    """The row's refusal of ``_FORGED`` in the cache object ``cached``, which names its path."""
    return _helper_hash_refusal(cached, record["hash"], "its run-cache row records")


def _helper_object_metadata_refusal(cached: pathlib.Path, record: types.DirHash) -> str:
    """The row's count or size refusal of a cache object, which names the object by its hash."""
    return _helper_metadata_refusal(
        f"cache object {record['hash']}", record, "its run-cache row records"
    )


@pytest.mark.parametrize(
    ("object_data", "nfiles", "size", "error_type", "refusal"),
    [
        pytest.param(
            _FORGED,
            1,
            5,
            exceptions.CachedListingHashError,
            _helper_object_hash_refusal,
            id="hash",
        ),
        pytest.param(
            None,
            2,
            5,
            exceptions.ListingRecordMismatchError,
            _helper_object_metadata_refusal,
            id="nfiles",
        ),
        pytest.param(
            None,
            1,
            6,
            exceptions.ListingRecordMismatchError,
            _helper_object_metadata_refusal,
            id="size",
        ),
    ],
)
def test_a_row_listing_published_between_cache_lookups_keeps_its_record_words(
    set_project_root: pathlib.Path,
    mocker: MockerFixture,
    object_data: bytes | None,
    nfiles: int,
    size: int,
    error_type: type[exceptions.CorruptListingError],
    refusal: Callable[[pathlib.Path, types.DirHash], str],
) -> None:
    """A legacy object published after the first miss is checked by the fallback cache read."""
    hashed = _helper_one_file_listing("a.txt")
    config_io.set_config_value("core.state_dir", ".state")
    files_dir = set_project_root / ".state" / "cache" / "files"
    other_files = state_dir_mod.other_cache_files_dir_for(files_dir)
    assert other_files is not None
    assert other_files == set_project_root / ".pivot" / "cache" / "files"
    record = types.DirHash(hash=hashed["record"]["hash"], nfiles=nfiles, size=size)
    cached = cache.get_cache_path(other_files, record["hash"])
    assert not cached.exists() and not cache.get_cache_path(files_dir, record["hash"]).exists()
    data = hashed["data"] if object_data is None else object_data
    mocker.patch(
        "os.lstat",
        autospec=True,
        side_effect=functools.partial(
            _helper_publish_when_absent, object_path=cached, data=data, real_lstat=os.lstat
        ),
    )

    with pytest.raises(error_type) as exc_info:
        cache.cached_listing(files_dir, record, recorded_by=listing.RUN_CACHE_ROW_RECORDS)

    assert type(exc_info.value) is error_type
    assert cached.read_bytes() == data
    assert str(exc_info.value) == refusal(cached, record)
