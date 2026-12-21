"""A child Pivot starts leaves a process running that holds copies of the ends of the pipes it
asks the parent for an object's bytes on (`view_finder.overlay_child`, `view_finder.asked`).

The test leaves that process running for six seconds after the child ends, so it runs in a job of
its own, not beside other work."""

import pathlib
import sys
import time

import xxhash

from pivot import restored_records, view_finder
from pivot.storage import cache

# Starts a process with every descriptor the child holds, its ends of the ask pipes included, as
# `Popen(close_fds=False)` or `os.system` does; that process ends by itself six seconds later,
# marking the file stdin names first. Its output goes nowhere: a process holding the child's stderr
# would hold the parent's read of it too.
_LEAVES_A_PROCESS = """\
import subprocess, sys
report_fd = int(sys.argv[1])
done = sys.stdin.read().split("\\0")[0]
subprocess.Popen(
    [sys.executable, "-c", "import pathlib, sys, time; time.sleep(6); pathlib.Path(sys.argv[1]).touch()", done],
    close_fds=False,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
with open(report_fd, "w") as report:
    report.write("{}")
"""


def test_a_process_a_child_left_holding_its_ask_end_does_not_hold_the_block(
    tmp_path: pathlib.Path,
) -> None:
    """A child given records that name an object by its digest alone starts a process with every
    descriptor it holds and ends. Its report comes back once it ended, while that process still
    runs and holds copies of its ends of the ask pipes."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    published = cache.Published(tmp_path / "cache", read_object={key: data}.get)
    published.add_row([key], {})
    changes = view_finder.OverlayRecords(
        {
            str(tmp_path / "proj" / "gen_mod.py"): restored_records.record(
                0o100444, restored_records.digest_payload(key)
            )
        },
        (),
        view_finder.ObjectBytes(published, frozenset({key})),
    )
    done = tmp_path / "done"

    reported = view_finder.overlay_child(
        [sys.executable, "-c", _LEAVES_A_PROCESS], changes, [str(done)], []
    )
    left_running = not done.exists()
    deadline = time.monotonic() + 30
    while not done.exists() and time.monotonic() < deadline:
        time.sleep(0.1)

    assert reported == ({}, None)
    assert left_running, "the parent waited for the process its child left"
    assert done.exists(), "the process the child left did not end by itself"
