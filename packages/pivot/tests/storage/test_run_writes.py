from __future__ import annotations

import importlib
import sys
import threading
import time
from typing import TYPE_CHECKING

from pivot.storage import run_writes

if TYPE_CHECKING:
    import pytest

_THREADS = 16
_NOTES = 200


def test_notes_from_many_threads_each_count_and_never_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notes of the run's writes made from many threads at once, as the checkout restores make
    them, each start a generation of their own, and no two drop the import caches at the same
    time, which `importlib.invalidate_caches` cannot take: it deletes entries of
    `sys.path_importer_cache` from a copy of it."""
    inside = list[int]()
    overlaps = list[int]()

    def invalidate_caches() -> None:
        inside.append(1)
        if len(inside) > 1:
            overlaps.append(len(inside))
        time.sleep(0)
        inside.pop()

    monkeypatch.setattr(importlib, "invalidate_caches", invalidate_caches)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        before = run_writes.disk_writes()
        threads = [
            threading.Thread(target=lambda: [run_writes.disk_written() for _ in range(_NOTES)])
            for _ in range(_THREADS)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(interval)

    assert overlaps == []
    assert run_writes.disk_writes() - before == _THREADS * _NOTES
