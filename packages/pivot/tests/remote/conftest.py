"""Shared fixtures for remote storage tests: S3 against moto, GCS against fake-gcs-server, the
process's terminal (`terminal`, `pseudo_terminal.Terminal`), the only terminal a row reads
besides one it makes itself (`_no_terminal`), a thread that holds logging's module lock
(`hold_the_module_lock`), and an event set as `library_logs` begins to take that lock
(`reaching_the_module_lock`)."""

from __future__ import annotations

import functools
import logging
import threading
import uuid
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
    import contextlib
    from collections.abc import AsyncGenerator, Callable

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


class ModuleLockHolder:
    """A thread that holds logging's module lock, making a logger as `logging.getLogger` does
    under it, from its start until `release` is set. `let_go` is whether its wait ended by
    `release`, which the row asserts, as an assertion on that thread would fail it, not the
    row."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.release: threading.Event = threading.Event()
        self.let_go: bool | None = None
        self._holding: threading.Event = threading.Event()
        monkeypatch.setattr(logging.Logger.manager, "loggerClass", self._making)
        self.thread: threading.Thread = threading.Thread(
            target=logging.getLogger, args=(f"library.held.{uuid.uuid4().hex}",), daemon=True
        )
        self.thread.start()
        assert self._holding.wait(10), "the thread did not take logging's module lock"

    def _making(self, name: str) -> logging.Logger:
        self._holding.set()
        self.let_go = self.release.wait(10)
        return logging.Logger(name)


@pytest.fixture
def hold_the_module_lock(monkeypatch: pytest.MonkeyPatch) -> Callable[[], ModuleLockHolder]:
    """Start a thread that holds logging's module lock until its `release` is set; each call
    starts another."""
    return functools.partial(ModuleLockHolder, monkeypatch)


class _Reaching:
    """Logging's module lock as `library_logs` takes it, telling `reached` as each taking of it
    begins, before the lock is acquired."""

    def __init__(
        self, lock: contextlib.AbstractContextManager[object], reached: threading.Event
    ) -> None:
        self._lock: contextlib.AbstractContextManager[object] = lock
        self._reached: threading.Event = reached

    def __enter__(self) -> object:
        self._reached.set()
        return self._lock.__enter__()

    def __exit__(self, *raised: object) -> None:
        self._lock.__exit__(None, None, None)


def _reaching(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    reached = threading.Event()
    monkeypatch.setattr(
        library_logs, "_LOGGING_LOCK", _Reaching(library_logs._LOGGING_LOCK, reached)
    )
    return reached


@pytest.fixture
def reaching_the_module_lock(monkeypatch: pytest.MonkeyPatch) -> Callable[[], threading.Event]:
    """From each call on, the event it gives is set as `library_logs` begins to take logging's
    module lock, before the lock is acquired, so a row reads what holds while that taking waits
    on a thread that holds the lock."""
    return functools.partial(_reaching, monkeypatch)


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
