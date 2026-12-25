"""Shared fixtures for remote storage tests: S3 against moto, GCS against fake-gcs-server, the
process's terminal (`terminal`, `pseudo_terminal.Terminal`), the only terminal a row reads
besides one it makes itself (`_no_terminal`), and the settle reads a row leaves open
(`_reads_closed`)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import aiohttp
import pytest
from gcloud.aio import storage as gcloud_storage

from pivot import library_logs
from pivot.cli import helpers as cli_helpers
from pivot.remote import gcs
from pivot.remote import storage as remote_mod
from tests.remote import pseudo_terminal

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

terminal = pseudo_terminal.terminal


@pytest.fixture(autouse=True)
def _no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """No row reads the terminal of the process that runs the tests: `/dev/tty` does not open
    and stdin is at the end of its input (`pseudo_terminal.without_terminal`), under `pytest -s`
    too, where stdin is that terminal. So a prompt the row does not stand in for, such as
    botocore's own `getpass` where Pivot's prompter is not the one asked, reads no developer's
    terminal, and one it stands in for asks the stand-in, not a reader of stdin's terminal
    (`terminal.read_code_at_stdin`). A row's own terminal stands in for both: the `terminal`
    fixture's pseudo-terminal is `/dev/tty`, and a row may put one on stdin."""
    pseudo_terminal.without_terminal(monkeypatch)


@pytest.fixture(autouse=True)
def _reads_closed() -> Iterator[None]:
    """Fail the row that leaves a settle read open (`library_logs.kept_for_stage`), and close
    what it left: the reads open are counted for the whole process, so a reader a row left
    hanging fails that row and no later one."""
    yield
    left = len(library_logs._TAKEN.reads)
    library_logs._TAKEN.reads.clear()
    root = logging.getLogger()
    root.handlers = [handler for handler in root.handlers if handler is not library_logs._TAKEN]
    assert left == 0, f"the row left {left} settle read(s) open"


@pytest.fixture(autouse=True)
def _mock_get_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock cli_helpers.get_stage to return all-cached outputs.

    Sync functions filter non-cached outputs via registry; tests without a
    pipeline can return empty outs to allow hashes through.
    """

    def _get_stage(name: str) -> dict[str, object]:
        return {"outs": []}

    monkeypatch.setattr(cli_helpers, "get_stage", _get_stage)


@pytest.fixture
def s3_remote(moto_s3_bucket: str) -> remote_mod.S3Remote:
    """Create S3Remote instance pointing to moto test bucket.

    Creates a real S3Remote instance configured to use the moto-mocked S3
    bucket. This allows testing S3Remote methods against a real implementation
    without hitting actual AWS infrastructure.

    Args:
        moto_s3_bucket: The moto bucket name from the moto_s3_bucket fixture.

    Returns:
        S3Remote: Configured S3Remote instance with test-prefix.
    """
    return remote_mod.S3Remote(f"s3://{moto_s3_bucket}/test-prefix/")


@pytest.fixture
def gcs_remote(gcs_bucket: str) -> gcs.GCSRemote:
    """A GCSRemote on a fresh fake-gcs-server bucket under ``test-prefix/``."""
    return gcs.GCSRemote(f"gs://{gcs_bucket}/test-prefix/")


@pytest.fixture
async def gcs_client(gcs_bucket: str) -> AsyncGenerator[gcloud_storage.Storage]:
    """A gcloud-aio-storage client on fake-gcs-server, for arranging and inspecting objects."""
    async with aiohttp.ClientSession() as session:
        yield gcloud_storage.Storage(session=session)
