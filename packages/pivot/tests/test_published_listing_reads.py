from __future__ import annotations

import logging
import os
import shutil
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions, explain, loaders, types
from pivot.storage import cache, listing, lock, stage_files
from tests import helpers
from tests import test_status_run_cache_walk as walk
from tests.cli import test_shared_run_cache as shared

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
        ran = listing.read(run_root / "p=out.listing", record, run_root / "files")
        run_warnings = [r.getMessage().replace(str(run_root), "<root>") for r in caplog.records]
        caplog.clear()
        predicted = [
            listing.read(
                predicted_root / "p=out.listing",
                record,
                predicted_root / "files",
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
            tmp_path / "p=out.listing", record, tmp_path / "files", published=published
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
        listing.read(committed, record, tmp_path / "files", published=published)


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
        listing.read(None, record, run_files, recorded_by=listing.RUN_CACHE_ROW_RECORDS)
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
        )

    place = named.format(path=cache.get_cache_path(files, record["hash"]), hash=record["hash"])
    assert words.startswith(f"{place}: "), words
    assert unreadable == {consumed.identity: words}
    assert checked.unavailable == [output]
    assert [r.getMessage() for r in caplog.records if r.name == "pivot.storage.stage_files"] == [
        f"{words}. {ran.value.remedy}"
    ]


# =============================================================================
# Every prediction against the run: a consumer, an output check and an expansion past a
# refused committed listing
# =============================================================================


@pytest.mark.parametrize(
    ("refuse", "arrange_output", "outcomes"),
    [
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
    ],
)
def test_a_refused_committed_listing_gives_way_to_the_listing_an_earlier_row_downloaded(  # noqa: PLR0913 - the listing and output beside each outcome
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    bucket: helpers.S3Bucket,
    refuse: Callable[[pathlib.Path], None],
    arrange_output: Callable[[pathlib.Path], object],
    outcomes: dict[str, str],
) -> None:
    """p/left and p/right write one directory H, whose listing object the cache has lost; p/use
    reads p/right's a.yaml and p/cut is mapped over p/right's directory. p/left has no lock and no
    output, so with one worker the run's read of its remote row, the first, downloads H's listing.
    p/right's lock matches. Past a committed listing of p/right's that is refused, p/right's
    output check (where its output is gone), p/use's dependency and p/cut's expansion each take
    that downloaded copy in the run, with one warning naming the file. Every prediction reads the
    listing that download brings at the same points, and agrees; with the committed listing
    intact, nothing reads past it."""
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
        predicted, ran = walk._helper_every_outcome(runner, root, "--keep-going")
        downloaded = listing_object.exists()

    assert downloaded, "the run's read of p/left's row downloads H's listing"
    assert {stage: outcome for stage, (outcome, _) in ran.items()} == outcomes
    walk._helper_assert_every_agrees(predicted, ran)
