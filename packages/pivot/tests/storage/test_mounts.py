"""The process reads the mount table once, and again only after its watch reports a change.

``mounts.read_mounts`` serves every state database a command opens (``pivot status`` opens one
per stage). The memo is keyed by the count of mount changes the process's mount watch
(``mounts.mount_generation``) has seen; where there is no watch the table is read at every call.
"""

from __future__ import annotations

import concurrent.futures
import getpass
import json
import os
import pathlib
import shlex
import subprocess
import sys
import threading
from typing import TYPE_CHECKING

import pytest

from pivot.storage import mounts
from tests import helpers

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

_KERNEL_TABLE = pathlib.Path("/proc/self/mountinfo")


def _helper_require_a_watched_kernel_table() -> None:
    if not _KERNEL_TABLE.exists() or mounts.mount_generation() is None:
        pytest.skip("this platform has no pollable procfs mount table")


def test_concurrent_first_reads_read_the_table_once(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """`pivot status` explains stages in a thread pool, so the first identity lookups of many
    state databases ask for the table at once: one of them reads it, the others get that read.
    The watch's count is held fixed: a mount anywhere in the namespace between two of the reads
    (several a second on a busy host) makes a second read correct."""
    _helper_require_a_watched_kernel_table()
    monkeypatch.setattr(mounts, "_MOUNTS_MEMO", mounts._MountsMemo())
    monkeypatch.setattr(mounts, "mount_generation", lambda: 1)
    reads = mocker.spy(mounts, "_read_mountinfo")
    barrier = threading.Barrier(8)

    def read() -> mounts.Mounts:
        barrier.wait(timeout=30)
        return mounts.read_mounts()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        tables = [future.result(timeout=30) for future in [pool.submit(read) for _ in range(8)]]

    assert reads.call_count == 1
    assert all(table is tables[0] for table in tables)


def test_the_table_is_read_again_once_the_watch_counts_a_change(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    _helper_require_a_watched_kernel_table()
    monkeypatch.setattr(mounts, "_MOUNTS_MEMO", mounts._MountsMemo())
    generation = [1]
    monkeypatch.setattr(mounts, "mount_generation", lambda: generation[0])
    reads = mocker.spy(mounts, "_read_mountinfo")

    first = mounts.read_mounts()
    assert mounts.read_mounts() is first
    generation[0] = 2
    mounts.read_mounts()

    assert reads.call_count == 2


def test_without_a_watch_every_read_reads_the_table(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """Where no watch can be opened (the mount table is not on procfs), nothing would report a
    mount, so the kernel's table is read at every call."""
    if not _KERNEL_TABLE.exists():
        pytest.skip("this platform has no /proc/self/mountinfo")
    monkeypatch.setattr(mounts, "_MOUNTS_MEMO", mounts._MountsMemo())
    monkeypatch.setattr(mounts, "mount_generation", lambda: None)
    reads = mocker.spy(mounts, "_read_mountinfo")

    mounts.read_mounts()
    mounts.read_mounts()

    assert reads.call_count == 2


def test_the_memo_keeps_the_count_from_before_its_read(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A mount during a read may or may not be in the bytes read, so the read is kept under the
    count polled before it: the next poll sees the change and reads the table again."""
    _helper_require_a_watched_kernel_table()
    monkeypatch.setattr(mounts, "_MOUNTS_MEMO", mounts._MountsMemo())
    generation = [1]
    monkeypatch.setattr(mounts, "mount_generation", lambda: generation[0])
    read = mounts._read_mountinfo

    def read_while_a_mount_lands() -> mounts.Mounts | None:
        table = read()
        generation[0] += 1
        return table

    reads = mocker.patch.object(mounts, "_read_mountinfo", side_effect=read_while_a_mount_lands)

    mounts.read_mounts()
    mounts.read_mounts()

    assert reads.call_count == 2


# The body after `helpers.COUNT_MOUNTINFO_OPENS`: read, read again, mount a tmpfs, read again.
_MOUNT_DRIVER = """\
import json
import subprocess

from pivot.storage import mounts

target = sys.argv[1]
before = mounts.read_mounts()
unchanged = mounts.read_mounts()
subprocess.run(
    ["sudo", "-n", "mount", "-t", "tmpfs", "-o", "inode64", "none", target],
    check=True,
    capture_output=True,
)
device = os.stat(target).st_dev
after = mounts.read_mounts()
print(
    json.dumps(
        {
            "opens": len(opens),
            "memo": unchanged is before,
            "before": device in before["allowed"],
            "after": device in after["allowed"],
        }
    )
)
"""


def test_a_mount_in_this_namespace_makes_the_next_read_see_it(tmp_path: pathlib.Path) -> None:
    """A long-lived process (a watch session, a warm worker) keeps the table across commands, so
    a mount made after the first read must reach the next one: a tmpfs mounted with `inode64`
    joins the allowlist. The process opens `/proc/self/mountinfo` twice: the second call before
    the mount is served from the memo."""
    if subprocess.run(["sudo", "-n", "true"], capture_output=True, check=False).returncode:
        pytest.skip("a mount namespace needs passwordless sudo")
    target = tmp_path / "late"
    target.mkdir()
    driver = tmp_path / "driver.py"
    driver.write_text(helpers.COUNT_MOUNTINFO_OPENS + _MOUNT_DRIVER)
    user_command = shlex.join(
        [
            "sudo",
            "-n",
            "-u",
            getpass.getuser(),
            "env",
            f"HOME={os.environ['HOME']}",
            f"PATH={os.environ['PATH']}",
            sys.executable,
            str(driver),
            str(target),
        ]
    )

    done = subprocess.run(
        ["sudo", "-n", "unshare", "-m", "--", "bash", "-c", f"set -e\n{user_command}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result == {"opens": 2, "memo": True, "before": False, "after": True}, result


def test_concurrent_first_mount_reads_open_one_shared_watch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_watch = mounts._watch_mount_table
    available = real_watch()
    if available is None:
        pytest.skip("this platform has no pollable procfs mount table")
    os.close(available.fd)
    opened = list[mounts._MountWatch]()

    def open_watch() -> mounts._MountWatch:
        watch = real_watch()
        assert watch is not None
        opened.append(watch)
        return watch

    monkeypatch.setattr(mounts, "_SHARED_MOUNT_WATCH", mounts._SharedMountWatch())
    monkeypatch.setattr(mounts, "_watch_mount_table", open_watch)
    barrier = threading.Barrier(8)

    def read_generation() -> int | None:
        barrier.wait(timeout=30)
        return mounts.mount_generation()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(read_generation) for _ in range(8)]
            generations = [future.result(timeout=30) for future in futures]
    finally:
        for watch in opened:
            os.close(watch.fd)

    assert all(generation is not None for generation in generations)
    assert len(opened) == 1, "concurrent first callers replaced the shared watch"


@pytest.mark.parametrize("lock", ["_SHARED_MOUNT_WATCH", "_MOUNTS_MEMO"])
def test_a_child_does_not_wait_on_its_parents_mount_mutexes(lock: str) -> None:
    """A fork while another thread holds the watch's or the memo's mutex must not leave the
    child waiting on a mutex no thread of its own will release."""
    source = f"""\
import multiprocessing
import sys
from pivot.storage import mounts

if mounts.mount_generation() is None:
    sys.exit(77)
held = mounts.{lock}
child = multiprocessing.get_context("fork").Process(target=mounts.read_mounts)
with held.lock:
    child.start()
    try:
        child.join(timeout=5)
        assert child.exitcode == 0, "child waited on the inherited mount mutex"
    finally:
        if child.is_alive():
            child.kill()
            child.join()
"""
    result = subprocess.run(
        [sys.executable, "-c", source], text=True, capture_output=True, timeout=30, check=False
    )
    if result.returncode == 77:
        pytest.skip("this platform has no pollable procfs mount table")
    assert result.returncode == 0, result.stdout + result.stderr


def test_mount_generation_allows_concurrent_restore_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restores share one real poll object; simultaneous polls must serialize, not raise."""
    watch = mounts._watch_mount_table()
    if watch is None:
        pytest.skip("this platform has no pollable procfs mount table")
    shared = mounts._SharedMountWatch()
    shared.watch = watch
    monkeypatch.setattr(mounts, "_SHARED_MOUNT_WATCH", shared)
    barrier = threading.Barrier(8)

    def read_generations() -> list[int | None]:
        barrier.wait(timeout=30)
        return [mounts.mount_generation() for _ in range(400)]

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(read_generations) for _ in range(8)]
            results = [future.result(timeout=30) for future in futures]
    finally:
        os.close(watch.fd)

    assert all(generation is not None for readings in results for generation in readings)
