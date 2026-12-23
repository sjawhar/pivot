"""A child Pivot starts leaves a process running that holds copies of the ends of the pipes it
asks the parent for an object's bytes on (`view_finder.overlay_child`, `object_answers.asked`)."""

import os
import pathlib
import select
import sys
import threading

import xxhash

from pivot import object_answers, restored_records, view_finder
from pivot.storage import cache

# Starts a process with every descriptor the child holds, its ends of the ask pipes included, as
# `Popen(close_fds=False)` or `os.system` does; that process runs until the read end that stdin
# names first reaches its end, which the test decides. Its output goes nowhere: a process holding
# the child's stderr would hold the parent's read of it too.
_LEAVES_A_PROCESS = """\
import subprocess, sys
report_fd = int(sys.argv[1])
release = sys.stdin.read().split("\\0")[0]
subprocess.Popen(
    [sys.executable, "-c", "import os, sys; os.read(int(sys.argv[1]), 1)", release],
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
    runs and holds copies of its ends of the ask pipes. The test then closes the pipe that process
    waits on, and it ends."""
    data = b"VALUE = 1\n"
    key = xxhash.xxh64(data).hexdigest()
    published = cache.Published(tmp_path / "cache", read_object={key: data}.get)
    published.add_row([key], {})
    # The left process waits on `release` until the test closes `released`; it holds `going`, so
    # `gone` reaches its end once it ended.
    release, released = os.pipe()
    gone, going = os.pipe()
    changes = view_finder.OverlayRecords(
        {
            str(tmp_path / "proj" / "gen_mod.py"): restored_records.record(
                0o100444, restored_records.digest_payload(key)
            )
        },
        (release, going),
        object_answers.ObjectBytes(published, frozenset({key})),
    )
    reports = list[tuple[dict[object, object] | None, str | None]]()
    block = threading.Thread(
        target=lambda: reports.append(
            view_finder.overlay_child(
                [sys.executable, "-c", _LEAVES_A_PROCESS],
                changes,
                [str(release)],
                [],
                env=dict(os.environ),
            )
        ),
        daemon=True,
    )
    try:
        block.start()
        block.join(10)
        returned = not block.is_alive()
        os.close(going)
        left_running = not select.select([gone], [], [], 0)[0]
    finally:
        os.close(released)
        os.close(release)
    try:
        block.join(10)
        ended = bool(select.select([gone], [], [], 10)[0])
    finally:
        os.close(gone)

    assert returned, "the parent waited for the process its child left"
    assert left_running, "the process the child left ended before the test let it"
    assert ended, "the process the child left did not end once its pipe closed"
    assert reports == [({}, None)]
