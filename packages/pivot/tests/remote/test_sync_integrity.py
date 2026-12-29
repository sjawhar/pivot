from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import boto3
import xxhash
from moto.server import ThreadedMotoServer

from pivot import project
from pivot.remote import keys, storage, sync
from pivot.storage import cache, state, track, written_since

if TYPE_CHECKING:
    import pathlib

    import pytest


class _MotoS3Client(Protocol):
    """Methods used to set up a moto S3 object for this integration test."""

    def create_bucket(self, **kwargs: object) -> object: ...

    def put_object(self, **kwargs: object) -> object: ...


def test_pull_rejects_downloaded_bytes_that_do_not_match_cache_hash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pull reports corrupt remote bytes and never promotes them into the local cache."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    expected_hash = xxhash.xxh64(b"expected content").hexdigest()
    (tmp_path / ".pivot").mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    # The pull without targets fetches what this tracked file's .pvt references
    track.write_pvt_file(
        tmp_path / "data.txt.pvt",
        track.PvtData(path="data.txt", hash=expected_hash, size=len(b"expected content")),
    )
    cache_dir = tmp_path / ".pivot" / "cache"
    state_dir = tmp_path / ".pivot"
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    endpoint_url = f"http://{host}:{port}"
    monkeypatch.setenv("AWS_ENDPOINT_URL", endpoint_url)

    try:
        bucket = "pivot-integrity-test"
        prefix = "cache/"
        s3 = cast(
            "_MotoS3Client",
            boto3.client("s3", region_name="us-east-1", endpoint_url=endpoint_url),
        )
        s3.create_bucket(Bucket=bucket)
        s3.put_object(
            Bucket=bucket,
            Key=keys.hash_to_key(prefix, expected_hash),
            Body=b"corrupt content",
        )
        remote = storage.S3Remote(f"s3://{bucket}/{prefix.rstrip('/')}")

        with state.StateDB(state_dir) as state_db:
            result = sync.pull(cache_dir, state_dir, remote, state_db, "origin", jobs=1)
            assert not state_db.remote_hash_exists("origin", expected_hash)
    finally:
        server.stop()
    assert result["failed"] == 1
    key = f"{bucket}/{keys.hash_to_key(prefix, expected_hash)}"
    actual_hash = xxhash.xxh64(b"corrupt content").hexdigest()
    assert result["errors"] == [
        f"Hash mismatch: expected {expected_hash}, got {actual_hash} for {key}. Delete {key} "
        + "from the remote, then run `pivot push` on a machine whose cache has a good copy."
    ]
    assert not cache.get_cache_path(cache_dir / "files", expected_hash).exists()


def test_a_changed_object_is_never_pushed_and_a_pull_brings_the_right_one(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, moto_s3_bucket: str
) -> None:
    """A program that wrote through a link of a cache object left other bytes under its name."""
    content = b"right"
    key = xxhash.xxh64(content).hexdigest()
    state_dir = tmp_path / ".pivot"
    cache_dir = state_dir / "cache"
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    source = tmp_path / "source"
    source.write_bytes(content)
    stored = cache.get_cache_path(cache_dir / "files", key)
    cache.copy_to_cache(source, stored)
    track.write_pvt_file(
        tmp_path / "data.txt.pvt", track.PvtData(path="data.txt", hash=key, size=len(content))
    )
    good = storage.S3Remote(f"s3://{moto_s3_bucket}/good")
    empty = storage.S3Remote(f"s3://{moto_s3_bucket}/empty")
    with state.StateDB(state_dir) as state_db:
        assert sync.push(cache_dir, state_dir, good, state_db, "good")["transferred"] == 1
        stored.chmod(0o644)
        stored.write_bytes(b"wrong")

        pushed = sync.push(cache_dir, state_dir, empty, state_db, "empty")
        planned = sync.pull_dry_run(cache_dir, state_dir, good, "good")
        pulled = sync.pull(cache_dir, state_dir, good, state_db, "good")
        again = sync.pull(cache_dir, state_dir, good, state_db, "good")
        stored.chmod(0o644)
        stored.write_bytes(b"wrong again")
        fetched, _ = sync.fetch_objects(cache_dir, good, state_db, "good", {key})

    assert (pushed["transferred"], pushed["failed"]) == (0, 1)
    assert "the local cache does not hold it" in pushed["errors"][0]
    assert planned["transferred"] == 1
    assert (pulled["transferred"], pulled["failed"]) == (1, 0)
    assert again["transferred"] == 0
    assert (fetched["transferred"], fetched["failed"]) == (1, 0)
    assert stored.read_bytes() == content
    assert written_since.look(stored).unwritten, "a download is not read again at each restore"
