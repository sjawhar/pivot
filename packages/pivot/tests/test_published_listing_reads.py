from __future__ import annotations

import json
import logging
import os
import shutil
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions, explain, loaders, types
from pivot.storage import cache, listing, lock, stage_files, workspace
from tests import buckets, helpers
from tests import test_status_run_cache_walk as walk
from tests.cli import test_shared_run_cache as shared
from tests.remote import test_remote_run_cache as restores

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    import click.testing

bucket = walk.bucket

_MEMBERS = listing.DirListing(
    files=[types.DirManifestEntry(relpath="a.yaml", hash="abcdef0000000001", size=9, isexec=False)],
    empty_dirs=[],
)
_OTHER_MEMBERS = listing.DirListing(
    files=[types.DirManifestEntry(relpath="b.yaml", hash="abcdef0000000002", size=9, isexec=False)],
    empty_dirs=[],
)
_STALE = b"stale listing bytes\n"


def _helper_stale(committed: pathlib.Path) -> None:
    """Leave bytes at ``committed`` that hash to no directory a lock records."""
    committed.write_bytes(_STALE)


def _helper_directory(committed: pathlib.Path) -> None:
    """Put a directory where the listing file at ``committed`` is kept."""
    committed.unlink(missing_ok=True)
    committed.mkdir()


def _helper_unreadable(committed: pathlib.Path) -> None:
    """Leave the right bytes at ``committed`` in a file this user cannot read."""
    committed.write_bytes(listing.encode(_MEMBERS))
    committed.chmod(0)


def _helper_intact(committed: pathlib.Path) -> None:
    """Leave the listing file at ``committed`` as its run wrote it."""
    del committed


def _helper_keep(output: pathlib.Path) -> None:
    """Leave the output at ``output`` as its run wrote it."""
    del output


# =============================================================================
# The shared read: past a refused committed listing, the listing a row's read downloaded
# =============================================================================


@pytest.mark.parametrize(
    "refuse",
    [
        pytest.param(_helper_stale, id="stale"),
        pytest.param(_helper_directory, id="directory"),
        pytest.param(
            _helper_unreadable,
            id="unreadable",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root reads a file whatever its mode"
            ),
        ),
    ],
)
def test_a_read_past_a_refused_committed_listing_takes_a_downloaded_one_as_the_run_takes_the_cache(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    refuse: Callable[[pathlib.Path], None],
) -> None:
    """The run reads a committed listing it refuses past, for the cache object a row's read
    downloaded, with one warning naming the file. A prediction, whose cache lacks that object,
    reads the listing that download brings (``published``) at the same point: the same listing
    and the same warning, once."""
    data = listing.encode(_MEMBERS)
    record = listing.record_of(_MEMBERS, data)
    run_root, predicted_root = tmp_path / "run", tmp_path / "predicted"
    for root in (run_root, predicted_root):
        (root / "files").mkdir(parents=True)
        refuse(root / "p=out.listing")
    listing.store_object(run_root / "files", record["hash"], data)
    published = cache.Published(predicted_root / "files")
    published.add_row(set[str](), {record["hash"]: _MEMBERS})

    with caplog.at_level(logging.WARNING, logger="pivot.storage.listing"):
        ran = listing.read(
            run_root / "p=out.listing",
            record,
            run_root / "files",
            view=workspace.DISK,
            published=None,
        )
        run_warnings = [r.getMessage().replace(str(run_root), "<root>") for r in caplog.records]
        caplog.clear()
        predicted = [
            listing.read(
                predicted_root / "p=out.listing",
                record,
                predicted_root / "files",
                view=workspace.DISK,
                published=published,
            )
            for _ in range(2)
        ]
        predicted_warnings = [
            r.getMessage().replace(str(predicted_root), "<root>") for r in caplog.records
        ]

    assert ran == _MEMBERS
    assert predicted == [_MEMBERS, _MEMBERS]
    assert len(run_warnings) == 1, run_warnings
    assert predicted_warnings == run_warnings
    assert not cache.get_cache_path(predicted_root / "files", record["hash"]).exists(), (
        "a prediction writes no cache object"
    )


def test_a_read_with_no_committed_listing_takes_a_downloaded_one_without_a_word(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With no committed file and no cache object, a read takes the listing a row's read
    downloaded, as the run reads that cache object: no file was passed over, so no warning."""
    data = listing.encode(_MEMBERS)
    record = listing.record_of(_MEMBERS, data)
    published = cache.Published(tmp_path / "files")
    published.add_row(set[str](), {record["hash"]: _MEMBERS})

    with caplog.at_level(logging.WARNING, logger="pivot.storage.listing"):
        found = listing.read(
            tmp_path / "p=out.listing",
            record,
            tmp_path / "files",
            view=workspace.DISK,
            published=published,
        )

    assert found == _MEMBERS
    assert caplog.records == []


def test_a_read_past_a_refused_committed_listing_takes_no_listing_downloaded_at_another_hash(
    tmp_path: pathlib.Path,
) -> None:
    """A row's read that downloaded another directory's listing leaves the committed file's
    refusal standing, as the run's cache, which lacks this one, leaves it."""
    data = listing.encode(_MEMBERS)
    record = listing.record_of(_MEMBERS, data)
    other = listing.record_of(_OTHER_MEMBERS, listing.encode(_OTHER_MEMBERS))
    committed = tmp_path / "p=out.listing"
    committed.write_bytes(_STALE)
    published = cache.Published(tmp_path / "files")
    published.add_row(set[str](), {other["hash"]: _OTHER_MEMBERS})

    with pytest.raises(exceptions.ListingUnavailableError, match=r"p=out\.listing"):
        listing.read(
            committed, record, tmp_path / "files", view=workspace.DISK, published=published
        )


_RECORD = listing.record_of(_MEMBERS, listing.encode(_MEMBERS))


@pytest.mark.parametrize(
    ("downloaded", "record", "named"),
    [
        pytest.param(_OTHER_MEMBERS, _RECORD, "{path}", id="hash"),
        pytest.param(
            _MEMBERS,
            types.DirHash(hash=_RECORD["hash"], size=_RECORD["size"], nfiles=2),
            "cache object {hash}",
            id="nfiles",
        ),
        pytest.param(
            _MEMBERS,
            types.DirHash(hash=_RECORD["hash"], size=10, nfiles=_RECORD["nfiles"]),
            "cache object {hash}",
            id="size",
        ),
    ],
)
def test_a_downloaded_listing_that_does_not_fit_its_record_is_refused_in_the_runs_words(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    downloaded: listing.DirListing,
    record: types.DirHash,
    named: str,
) -> None:
    """A listing a row's read downloaded at the hash a record names stands in for the cache
    object that download leaves. Where it does not fit the record (its bytes hash to another
    value, or it lists another file count or size), a consumer's read of the listing the walk
    read (``explain.listed_file_hashes``) and an output check's read of the cache as the
    downloads leave it (``stage_files.restore_outputs_to_hashes``) refuse it in the words the
    run's read of that cache object gives: a hash refusal names the object's path in the cache,
    a count or size refusal names the object by its hash."""
    run_files = tmp_path / "run" / "files"
    held = cache.get_cache_path(run_files, record["hash"])
    held.parent.mkdir(parents=True)
    held.write_bytes(listing.encode(downloaded))
    with pytest.raises(exceptions.CorruptListingError) as ran:
        listing.read(
            None,
            record,
            run_files,
            view=workspace.DISK,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            published=None,
        )
    root = tmp_path / "predicted"
    files = root / ".pivot" / "cache" / "files"
    files.mkdir(parents=True)
    words = str(ran.value).replace(str(run_files), str(files))
    published = cache.Published(files)
    published.add_row(set[str](), {record["hash"]: downloaded})
    output = helpers.artifact_ref(helpers.WORKER_STAGE, tag=types.ArtifactTag.DIRECTORY)
    directory = output.identity
    consumed = types.ArtifactRef(
        identity=types.directory_file_identity(directory, "a.yaml"),
        format=loaders.Text(),
        python_type=str,
        tag=types.ArtifactTag.DATA,
        directory=directory,
    )
    unreadable = dict[types.ArtifactIdentity, str]()

    explain.listed_file_hashes(
        {directory: record},
        {directory.producer: None},
        [consumed],
        {directory.producer: root / ".pivot" / "stages"},
        files,
        unreadable,
        resolved=lambda _directory, _hash: explain.WalkListing(downloaded),
        published=cache.Published(files),
        view=workspace.DISK,
    )
    with caplog.at_level(logging.WARNING, logger="pivot.storage.stage_files"):
        checked = stage_files.restore_outputs_to_hashes(
            helpers.workspace_store(root, {}),
            [output],
            {directory: record},
            None,
            restore=False,
            report_changes=True,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            published=published,
            through=workspace.DISK,
        )

    place = named.format(path=cache.get_cache_path(files, record["hash"]), hash=record["hash"])
    assert words.startswith(f"{place}: "), words
    assert unreadable == {consumed.identity: words}
    assert checked.unavailable == [output]
    assert [r.getMessage() for r in caplog.records if r.name == "pivot.storage.stage_files"] == [
        f"{words}. {ran.value.remedy}"
    ]


def _helper_downloaded_object(files: pathlib.Path, data: bytes) -> cache.Published:
    """A prediction's view of an earlier row's read that downloaded the object holding ``data``
    into the cache at ``files``, which lacks it: an object, not a listing, whose bytes the view
    reads from the remote (``read_object``)."""
    key = listing.digest(data)
    published = cache.Published(files, read_object={key: data}.get)
    published.add_row({key}, {})
    return published


def _helper_publish(files: pathlib.Path, data: bytes) -> None:
    """Put ``data`` in the cache at ``files`` as the run's download of its object does."""
    held = cache.get_cache_path(files, listing.digest(data))
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(data)


def test_an_empty_file_object_downloaded_at_an_empty_listings_hash_reads_as_no_files(
    tmp_path: pathlib.Path,
) -> None:
    """An empty file and an empty directory's listing are the same bytes, one object at one
    hash. Where an earlier row's read downloads that object as a file, which the view counts as
    an object and holds no listing of, a read of the empty directory takes the object's bytes
    from the remote and reads a listing of no files, as the run's read of the cache object the
    download left does."""
    files = tmp_path / "files"
    empty = listing.DirListing(files=[], empty_dirs=[])
    record = listing.record_of(empty, b"")
    published = _helper_downloaded_object(files, b"")

    foreseen = listing.read(
        None,
        record,
        files,
        view=workspace.DISK,
        recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        published=published,
    )
    _helper_publish(files, b"")
    ran = listing.read(
        None,
        record,
        files,
        view=workspace.DISK,
        recorded_by=listing.RUN_CACHE_ROW_RECORDS,
        published=None,
    )

    assert foreseen == ran == empty


def test_an_undecodable_object_downloaded_at_a_listings_hash_is_refused_in_the_runs_words(
    tmp_path: pathlib.Path,
) -> None:
    """A row records a directory at the hash of an object an earlier row's read downloads, whose
    bytes are no listing. A read of that directory takes the object's bytes from the remote and
    refuses them as the run refuses the cache object the download left, in the same words."""
    files = tmp_path / "files"
    data = b"not a listing\n"
    record = types.DirHash(hash=listing.digest(data), size=0, nfiles=0)
    published = _helper_downloaded_object(files, data)

    with pytest.raises(exceptions.ListingRecordMismatchError) as foreseen:
        listing.read(
            None,
            record,
            files,
            view=workspace.DISK,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            published=published,
        )
    _helper_publish(files, data)
    with pytest.raises(exceptions.ListingRecordMismatchError) as ran:
        listing.read(
            None,
            record,
            files,
            view=workspace.DISK,
            recorded_by=listing.RUN_CACHE_ROW_RECORDS,
            published=None,
        )

    assert str(foreseen.value) == str(ran.value)
    assert str(ran.value).startswith(f"cache object {record['hash']}: "), ran.value


# =============================================================================
# Every prediction against the run: a consumer, an output check and an expansion past a
# refused committed listing
# =============================================================================


# The predictions (``walk._PREDICTIONS``) each case of the tests that compare them with the run
# reads in the normal test job, by its node name; between them the parts read each one
_PARTS: dict[str, tuple[str, ...]] = {
    "test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded"
    + "[intact-output-gone]": ("status",),
    "test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded"
    + "[stale-output-present]": ("dry_run",),
    "test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded"
    + "[stale-output-gone]": ("leave_out",),
    "test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded"
    + "[directory-output-gone]": ("api",),
    "test_a_directory_whose_listing_an_earlier_row_downloaded_as_a_file_is_read_as_the_run_reads_it"
    + "[empty-directory-row]": ("leave_out",),
    "test_a_directory_whose_listing_an_earlier_row_downloaded_as_a_file_is_read_as_the_run_reads_it"
    + "[row-as-pushed]": ("status",),
    "test_a_directory_whose_listing_an_earlier_row_downloaded_as_a_file_is_read_as_the_run_reads_it"
    + "[undecodable-listing-row]": ("dry_run",),
}

# The full grid: each of those cases, reading every prediction
_FULL = list(_PARTS)

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


def _surfaces(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The predictions the case of ``request`` reads: every one (``walk._PREDICTIONS``) where the
    range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes it, else its part (``_PARTS``)."""
    case = request.node.name
    return walk._PREDICTIONS if case in _SEEDED else _PARTS[case]


# How p/right's committed listing and its output are left, and each stage's outcome in the run
_REFUSED_LISTINGS = [
    pytest.param(
        _helper_intact,
        shutil.rmtree,
        {
            "p/left": "run_cache",
            "p/right": "restore",
            "p/use": "skip",
            "p/cut@a": "skip",
            "p/cut@b": "skip",
        },
        id="intact-output-gone",
    ),
    pytest.param(
        _helper_stale,
        _helper_keep,
        {
            "p/left": "run_cache",
            "p/right": "skip",
            "p/use": "skip",
            "p/cut@a": "skip",
            "p/cut@b": "skip",
        },
        id="stale-output-present",
    ),
    pytest.param(
        _helper_stale,
        shutil.rmtree,
        {
            "p/left": "run_cache",
            "p/right": "restore",
            "p/use": "skip",
            "p/cut@a": "skip",
            "p/cut@b": "skip",
        },
        id="stale-output-gone",
    ),
    pytest.param(
        _helper_directory,
        shutil.rmtree,
        {
            "p/left": "run_cache",
            "p/right": "restore",
            "p/use": "skip",
            "p/cut@a": "skip",
            "p/cut@b": "skip",
        },
        id="directory-output-gone",
    ),
]


@pytest.mark.parametrize(("refuse", "arrange_output", "outcomes"), _REFUSED_LISTINGS)
def test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded(  # noqa: PLR0913 - the listing and output beside each outcome
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    refuse: Callable[[pathlib.Path], None],
    arrange_output: Callable[[pathlib.Path], object],
    outcomes: dict[str, str],
    request: pytest.FixtureRequest,
) -> None:
    """p/left and p/right write one directory H, whose listing object the cache has lost; p/use
    reads p/right's a.yaml and p/cut is mapped over p/right's directory. p/left has no lock and no
    output, so with one worker the run's read of its remote row, the first, downloads H's listing.
    p/right's lock matches. Past a committed listing of p/right's that is refused, p/right's
    output check (where its output is gone), p/use's dependency and p/cut's expansion each take
    that downloaded copy in the run, with one warning naming the file. Each prediction the case
    reads (``_PARTS``) reads the listing that download brings at the same points, and agrees;
    with the committed listing intact, nothing reads past it."""
    url = bucket.remote.url
    pipeline = walk._TWIN_CONSUMERS_PIPELINE
    with walk._clone(runner, tmp_path, url, pipeline, walk._TREE_FILES) as root:
        walk._helper_config(root, url)
        walk._invoke(runner, "repro", "--push")
        ((identity, record),) = shared._lock_data(root, "p/right")["output_hashes"].items()
        assert types.is_dir_hash(record)
        listing_object = cache.get_cache_path(root / ".pivot" / "cache" / "files", record["hash"])
        listing_object.chmod(0o644)
        listing_object.unlink()
        right_lock = lock.StageLock("p/right", lock.get_stages_dir(root / ".pivot"))
        refuse(right_lock.output_listing_path(identity))
        shared._stage_lock_path(root, "p/left").unlink()
        shutil.rmtree(root / "data" / "p" / "left")
        shutil.rmtree(root / ".pivot" / "state.lmdb")
        arrange_output(root / "data" / "p" / "right")
        predicted, ran = walk._helper_every_outcome(
            runner, root, "--keep-going", surfaces=_surfaces(request)
        )
        downloaded = listing_object.exists()

    assert downloaded, "the run's read of p/left's row downloads H's listing"
    assert {stage: outcome for stage, (outcome, _) in ran.items()} == outcomes
    walk._helper_assert_every_agrees(predicted, ran)


# =============================================================================
# A directory's listing an earlier row downloaded as a file object of the same bytes
# =============================================================================

# p/a writes an empty file; p/b, which reads it, writes a directory of one file.
_EMPTY_FILE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, stage


@stage
def a(text: str) -> str:
    return ""


@stage
def b(
    first: str,
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {"x.yaml": {"value": len(first)}}


with Pipeline("p") as pipeline:
    b(a(pipeline.input("a.txt", t=str)))
"""

_NOT_A_LISTING = b"not a listing\n"
# _EMPTY_FILE_PIPELINE with p/a writing _NOT_A_LISTING, bytes that are no listing
_NOT_A_LISTING_PIPELINE = _EMPTY_FILE_PIPELINE.replace('return ""', 'return "not a listing\\n"')
# Each stage's outcome where the run restores p/b from its row
_BOTH_RESTORED = {"p/a": "run_cache", "p/b": "run_cache"}


def _helper_keep_row(bucket: buckets.S3Bucket, row_key: str, object_hash: str) -> None:
    """Leave the row at ``row_key`` as its run pushed it."""
    del bucket, row_key, object_hash


def _helper_directory_row_at(bucket: buckets.S3Bucket, row_key: str, object_hash: str) -> None:
    """Make the row at ``row_key`` record its directory output as a directory of no files at
    ``object_hash``, p/a's file object: an empty directory where that file is empty, whose
    listing is those bytes, as a stage cannot return an empty directory (``stage_def``); a
    directory whose listing does not decode where the file holds other bytes."""
    body = bucket.client.get_object(Bucket=bucket.name, Key=row_key)["Body"].read()
    entry = json.loads(body)
    (output,) = entry["output_hashes"]
    recorded = {**output, "hash": object_hash, "nfiles": 0, "size": 0}
    bucket.client.put_object(
        Bucket=bucket.name, Key=row_key, Body=restores._json({**entry, "output_hashes": [recorded]})
    )


# The pipeline, the bytes p/a writes, the edit of p/b's pushed row, each stage's outcome in the
# run and what the run's reason for p/b names
_FILE_OBJECT_ROWS = [
    pytest.param(
        _EMPTY_FILE_PIPELINE,
        b"",
        _helper_directory_row_at,
        _BOTH_RESTORED,
        walk._REMOTE_REASON,
        id="empty-directory-row",
    ),
    pytest.param(
        _EMPTY_FILE_PIPELINE,
        b"",
        _helper_keep_row,
        _BOTH_RESTORED,
        walk._REMOTE_REASON,
        id="row-as-pushed",
    ),
    pytest.param(
        _NOT_A_LISTING_PIPELINE,
        _NOT_A_LISTING,
        _helper_directory_row_at,
        {"p/a": "run_cache", "p/b": "run"},
        f"cache object {listing.digest(_NOT_A_LISTING)}: line 1: expected 4 fields",
        id="undecodable-listing-row",
    ),
]


@pytest.mark.parametrize(("pipeline", "written", "edit", "outcomes", "named"), _FILE_OBJECT_ROWS)
def test_a_directory_whose_listing_an_earlier_row_downloaded_as_a_file_is_read_as_the_run_reads_it(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: buckets.S3Bucket,
    pipeline: str,
    written: bytes,
    edit: Callable[[buckets.S3Bucket, str, str], None],
    outcomes: dict[str, str],
    named: str,
    request: pytest.FixtureRequest,
) -> None:
    """p/a writes a file; p/b reads it. One clone runs and pushes both rows, and p/b's row may
    record its directory as one of no files at p/a's object's hash. A fresh clone reads both rows
    with one worker: the run's read of p/a's row downloads that object, and p/b's read finds it
    in the cache and reads it as p/b's listing. Where the file is empty, its bytes are an empty
    directory's listing, and the run restores p/b from its row; where they hash to that object
    but do not decode, the run refuses p/b's row as a corrupt listing, naming the object, and
    runs p/b. Each prediction the case reads (``_PARTS``) reads that object's bytes from the
    remote at p/b's lookup and gives each stage the run's outcome, run key and reason, and
    `status --explain` names no listing missing; with the row as pushed, they agree too."""
    url = bucket.remote.url
    files = {"data/raw/a.txt": "a"}
    with walk._clone(runner, tmp_path, url, pipeline, files) as pushed_root:
        walk._helper_config(pushed_root, url)
        pushed = walk._invoke(runner, "repro", "--push", "--jsonl")
        ((object_hash, _),) = walk._helper_outputs(pushed_root, "p/a").values()
        row_key = walk._row_key("p/b", helpers.run_keys(pushed.stdout)["p/b"])
    assert object_hash == listing.digest(written), "p/a's output holds the bytes it writes"
    edit(bucket, row_key, object_hash)
    with walk._clone(runner, tmp_path, url, pipeline, files) as root:
        walk._helper_config(root, url)
        shown = walk._invoke(runner, "status", "--explain", "--remote-run-cache")
        predicted, ran = walk._helper_every_outcome(
            runner, root, surfaces=_surfaces(request), fields=("outcome", "run_key", "reason")
        )
        left = (root / "data" / "p" / "b").is_dir()

    assert {stage: outcome for stage, (outcome, *_) in ran.items()} == outcomes
    walk._helper_assert_every_agrees(predicted, ran)
    assert named in str(ran["p/b"][2]), ran
    assert "No listing for directory" not in shown.output, shown.output
    assert left, "the run leaves p/b's directory"


def test_published_listing_reads_parts_cover_every_prediction() -> None:
    """Each case of the tests that compare the predictions with the run has a part (``_PARTS``)
    of them, never empty, and no part names another case; between them the parts read each
    prediction. A range ``PIVOT_DIFFERENTIAL_SEEDS`` names is one of the full grid (``_FULL``)."""
    refused_test = (
        test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded
    ).__name__
    file_object_test = (
        test_a_directory_whose_listing_an_earlier_row_downloaded_as_a_file_is_read_as_the_run_reads_it
    ).__name__
    cases = {
        *(f"{refused_test}[{param.id}]" for param in _REFUSED_LISTINGS),
        *(f"{file_object_test}[{param.id}]" for param in _FILE_OBJECT_ROWS),
    }
    outside = helpers.seeded_range_outside(_FULL)

    assert set(_PARTS) == cases
    for case, part in _PARTS.items():
        assert part and set(part) <= set(walk._PREDICTIONS), case
    assert {surface for part in _PARTS.values() for surface in part} == set(walk._PREDICTIONS)
    assert outside is None, outside
