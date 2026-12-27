from __future__ import annotations

import math
import os
import threading
import time
from typing import TypedDict

MAX_ENTRIES = 100_000

_enabled = os.environ.get("PIVOT_METRICS", "").lower() in ("1", "true", "yes")
# Threads of one process share this table: a run settles each of its stages on a worker thread
# (``anyio.to_thread.run_sync`` in ``engine``), and a settle hashes files and fingerprints code,
# which record here. Every read and write of the table holds the lock, so one thread's new name
# cannot land while another iterates it. With metrics off, ``start``, ``end`` and ``count``
# return before the table; ``clear`` and ``get_entries``, which a worker calls for each stage,
# take the lock whatever the flag says.
_lock = threading.Lock()
_durations: dict[str, list[float]] = {}


def _reset_lock_after_fork() -> None:
    """A fork while another thread held the lock leaves the child one nobody releases."""
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_reset_lock_after_fork)


class MetricSummary(TypedDict):
    """Summary statistics for a single metric."""

    count: int
    total_ms: float
    avg_ms: float
    min_ms: float
    max_ms: float


def enable() -> None:
    """Enable metrics collection."""
    global _enabled
    _enabled = True


def clear() -> None:
    """Clear all collected metrics."""
    with _lock:
        _durations.clear()


def get_entries() -> list[tuple[str, float]]:
    """Get raw entries for cross-process transfer.

    Returns list of (name, duration_ms) tuples that can be serialized
    and returned from worker processes.
    """
    with _lock:
        return [(name, d) for name, ds in _durations.items() for d in ds]


def add_entries(entries: list[tuple[str, float]]) -> None:
    """Add entries from another process (used by main process to aggregate)."""
    for name, duration_ms in entries:
        _add(name, duration_ms)


def count(name: str) -> None:
    """Increment a counter metric (duration=0). Zero-overhead when disabled: a boolean check."""
    if not _enabled:
        return
    _add(name, 0.0)


def start() -> float:
    """Start timing an operation. Returns start time or 0.0 if disabled.

    Zero-overhead when disabled: only a boolean check and float return.

    Usage:
        t = metrics.start()
        # ... do work ...
        metrics.end("remote.download", t)
    """
    if not _enabled:
        return 0.0
    return time.perf_counter()


def end(name: str, start_time: float) -> None:
    """End timing an operation started with start().

    Zero-overhead when disabled: only a boolean check.

    Args:
        name: Metric name for this timing measurement.
        start_time: Value returned by start()
    """
    if not _enabled:
        return
    duration_ms = (time.perf_counter() - start_time) * 1000
    _add(name, duration_ms)


def _add(name: str, duration_ms: float) -> None:
    """Internal: add a single metric entry."""
    # Skip invalid values that would poison summary statistics
    if math.isnan(duration_ms) or math.isinf(duration_ms):
        return

    # Prevent unbounded growth - trim before adding if at limit.
    # The sum() is O(n) but we intentionally avoid tracking a counter since metrics
    # are rarely used, trimming is even rarer, and the added complexity isn't worth it.
    with _lock:
        if sum(len(ds) for ds in _durations.values()) >= MAX_ENTRIES:
            for metric_name, ds in _durations.items():
                _durations[metric_name] = ds[len(ds) // 2 :]

        _durations.setdefault(name, []).append(duration_ms)


def summary() -> dict[str, MetricSummary]:
    """Summarize metrics by name: count, total_ms, avg_ms, min_ms, max_ms."""
    result = dict[str, MetricSummary]()
    with _lock:
        for name, durations in sorted(_durations.items()):
            if not durations:
                continue
            total = sum(durations)
            result[name] = MetricSummary(
                count=len(durations),
                total_ms=total,
                avg_ms=total / len(durations),
                min_ms=min(durations),
                max_ms=max(durations),
            )
    return result
