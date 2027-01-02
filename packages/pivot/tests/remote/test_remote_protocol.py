import subprocess
import sys

import pytest

from pivot.remote import gcs, protocol, storage


@pytest.mark.parametrize("url,cls", [("s3://b/p/", storage.S3Remote), ("gs://b/p/", gcs.GCSRemote)])
def test_open_remote_picks_backend(url: str, cls: type[protocol.RemoteStorage]) -> None:
    assert isinstance(protocol.open_remote(url), cls)


@pytest.mark.parametrize("url", ["/local/path", "gcs://b", "s3:/b", "gs://"])
def test_open_remote_rejects(url: str) -> None:
    with pytest.raises(Exception, match="remote URL"):
        protocol.open_remote(url)


def test_both_backends_satisfy_protocol() -> None:
    for cls in (storage.S3Remote, gcs.GCSRemote):
        missing = [
            m
            for m in (
                "one_client",
                "exists",
                "bulk_exists",
                "bulk_readable",
                "iter_hashes",
                "list_hashes",
                "upload_file",
                "download_file",
                "upload_batch",
                "download_batch",
                "read_batch",
                "object_sizes",
                "put_run_cache_entry",
                "get_run_cache_entry",
                "get_run_cache_body",
                "replace_run_cache_entry",
            )
            if not hasattr(cls, m)
        ]
        assert missing == []


def test_importing_pivot_remote_does_not_load_the_gcs_backend() -> None:
    """Every command that imports pivot.remote would otherwise pay for loading aiohttp."""
    probe = "import sys, pivot.remote; print(sorted({'aiohttp', 'pivot.remote.gcs'} & set(sys.modules)))"

    loaded = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    ).stdout.strip()

    assert loaded == "[]"
