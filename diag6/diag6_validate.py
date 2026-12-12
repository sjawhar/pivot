"""Positive controls of the diag6 collector on known calls; run in each measured venv first.

Usage: python diag6_validate.py <out json>

Each control wraps a function of known CPU and wait with the collector's own wrappers and checks
what the collector recorded against the known values. The controls cover a synchronous call, a
nested call (exclusive time), a coroutine that waits between two CPU segments while another task
spins (only its own synchronous steps count), a thread hop labelled with its caller's phase, the
thread ledger (a thread that ended, and one alive read through its CPU clock), a sleep (no CPU),
an exception (status kept, stack balanced), a generator (its yields counted), and the collector's
own per-call cost. Exit 0 when every pass/fail control passes, 1 otherwise; the JSON holds every
measured value and its bound.
"""

from __future__ import annotations

import json
import sys
import threading
import time

import anyio
import anyio.to_thread

import diag6_hook

MS = 1_000_000


def spin(ms: float) -> None:
    """Burn ``ms`` milliseconds of this thread's CPU."""
    end = time.thread_time_ns() + int(ms * MS)
    while time.thread_time_ns() < end:
        pass


def main(out_path: str) -> int:
    diag6_hook.install(force=True)
    state = diag6_hook._state  # noqa: SLF001
    record_sync = state["record_sync"]
    record_async = state["record_async"]
    record_gen = state["record_gen"]
    record_hop = state["record_hop"]
    thread_cpu = state["thread_cpu"]
    records: list[tuple[object, ...]] = state["records"]  # pyright: ignore[reportAssignmentType]
    fields = diag6_hook._FIELDS  # noqa: SLF001
    checks: list[dict[str, object]] = []

    def rows(fn: str) -> list[dict[str, object]]:
        return [dict(zip(fields, row, strict=True)) for row in records if row[3] == fn]

    def check(name: str, value: float, low: float, high: float) -> None:
        checks.append({"control": name, "value": value, "low": low, "high": high,
                       "pass": low <= value <= high})

    # 1. A synchronous call of 50 ms CPU
    spin50 = record_sync(lambda: spin(50), "c1_spin50", "P1", "sync")
    spin50()
    (row,) = rows("c1_spin50")
    check("1 sync incl ms", row["cpu_incl_ns"] / MS, 45, 80)
    check("1 sync phase is P1", float(row["phase"] == "P1"), 1, 1)

    # 2. Nesting: outer spins 10 ms and calls inner, which spins 20 ms
    inner = record_sync(lambda: spin(20), "c2_inner", None, "sync")

    def outer_body() -> None:
        spin(10)
        inner()

    outer = record_sync(outer_body, "c2_outer", "P2", "sync")
    outer()
    (inner_row,) = rows("c2_inner")
    (outer_row,) = rows("c2_outer")
    check("2 inner incl ms", inner_row["cpu_incl_ns"] / MS, 18, 32)
    check("2 outer excl ms", outer_row["cpu_excl_ns"] / MS, 8, 16)
    check("2 outer incl ms", outer_row["cpu_incl_ns"] / MS, 27, 50)
    check("2 inner inherits phase P2", float(inner_row["phase"] == "P2"), 1, 1)
    check("2 inner parent is outer", float(inner_row["parent"] == outer_row["id"]), 1, 1)

    # 3. A coroutine: 20 ms CPU, a 100 ms wait while another task spins 30 ms, 20 ms CPU
    async def waiting_body() -> None:
        spin(20)
        await anyio.sleep(0.1)
        spin(20)

    async def other_body() -> None:
        await anyio.sleep(0.02)
        spin(30)

    waiting = record_async(waiting_body, "c3_waiting", "P3")
    other = record_async(other_body, "c3_other", "P3b")

    # 4. A thread hop asked for inside a phase: 30 ms CPU on a worker thread, through the
    # anyio.to_thread.run_sync that install() replaced, as pivot's own hops go
    check("4 run_sync wrapped", float("anyio.to_thread:run_sync" in state["installed"]), 1, 1)  # pyright: ignore
    run_sync = anyio.to_thread.run_sync

    async def hopping_body() -> None:
        await run_sync(lambda: spin(30))
        spin(2)

    hopping = record_async(hopping_body, "c4_hopping", "P4")

    async def scenario() -> None:
        async with anyio.create_task_group() as tg:
            tg.start_soon(waiting)
            tg.start_soon(other)
        await hopping()

    anyio.run(scenario)
    (waiting_row,) = rows("c3_waiting")
    (other_row,) = rows("c3_other")
    check("3 coroutine sync CPU ms", waiting_row["cpu_incl_ns"] / MS, 36, 60)
    check("3 coroutine wall ms", waiting_row["wall_ns"] / MS, 115, 400)
    check("3 coroutine steps", waiting_row["steps"], 2, 4)
    check("3 concurrent task CPU ms", other_row["cpu_incl_ns"] / MS, 27, 45)
    (hop_row,) = rows("run_sync")
    (hopping_row,) = rows("c4_hopping")
    check("4 hop CPU ms", hop_row["cpu_incl_ns"] / MS, 27, 50)
    check("4 hop phase is P4", float(hop_row["phase"] == "P4"), 1, 1)
    check("4 hop on another thread", float(hop_row["tid"] != hopping_row["tid"]), 1, 1)
    check("4 hop ctx parent is caller", float(hop_row["ctx_parent"] == hopping_row["id"]), 1, 1)
    check("4 caller loop CPU ms", hopping_row["cpu_incl_ns"] / MS, 1.5, 12)

    # 5. The thread ledger: an ended thread and a live one read through its CPU clock
    ended = threading.Thread(target=lambda: spin(40), name="c5-ended")
    ended.start()
    ended.join()
    exited = [entry for entry in state["exited"] if entry["name"] == "c5-ended"]  # pyright: ignore
    check("5 ended thread ledger ms", exited[0]["cpu_ns"] / MS if exited else -1, 36, 70)
    gate = threading.Event()
    spun = threading.Event()

    def live_body() -> None:
        spin(40)
        spun.set()
        gate.wait()

    live = threading.Thread(target=live_body, name="c5-live")
    live.start()
    spun.wait()
    live_cpu = thread_cpu(live)
    gate.set()
    live.join()
    check("5 live thread clock ms", (live_cpu or -MS) / MS, 36, 70)

    # 6. A sleep costs no CPU
    sleeper = record_sync(lambda: time.sleep(0.2), "c6_sleep", "P6", "sync")
    sleeper()
    (sleep_row,) = rows("c6_sleep")
    check("6 sleep CPU ms", sleep_row["cpu_incl_ns"] / MS, 0, 10)
    check("6 sleep wall ms", sleep_row["wall_ns"] / MS, 190, 600)

    # 7. An exception keeps its status and leaves the stack balanced
    def boom() -> None:
        raise ValueError("control")

    raiser = record_sync(boom, "c7_raise", "P7", "sync")
    try:
        raiser()
    except ValueError:
        pass
    (raise_row,) = rows("c7_raise")
    check("7 status is ValueError", float(raise_row["status"] == "ValueError"), 1, 1)
    check("7 stack balanced", float(not getattr(state["tls"], "stack", [])), 1, 1)

    # 8. A generator's yields are counted
    gen = record_gen(lambda: iter(range(5)), "c8_gen", "P8")
    assert list(gen()) == [0, 1, 2, 3, 4]
    (gen_row,) = rows("c8_gen")
    check("8 generator yields", gen_row["steps"], 5, 5)

    # Every record has one begin and one end, and ids never repeat
    ids = [row[0] for row in records]
    ends = [row[1] for row in records]
    check("records unique ids", float(len(set(ids)) == len(ids)), 1, 1)
    check("records end after begin", float(all(e > b for b, e in zip(ids, ends, strict=True))), 1, 1)

    # 9. The collector's own cost per wrapped call (reported; bound only against gross cost)
    noop = record_sync(lambda: None, "c9_noop", "P9", "sync")
    tid = threading.get_ident()
    before = state["self_ns"].get(tid, 0)  # pyright: ignore[reportAttributeAccessIssue]
    c0 = time.thread_time_ns()
    for _ in range(20_000):
        noop()
    total_ns = time.thread_time_ns() - c0
    collector_ns = state["self_ns"].get(tid, 0) - before  # pyright: ignore[reportAttributeAccessIssue]
    check("9 wrapped call total us", total_ns / 20_000 / 1000, 0, 200)
    per_call_self_us = collector_ns / 20_000 / 1000

    # 10. The thread CPU clock resolves short segments: over 50 ms of wall time busy on this
    # thread, the smallest nonzero step of thread_time_ns is at most 0.1 ms. (Under gVisor it
    # steps by 10 ms, which makes every per-call CPU span a coarse sample.)
    steps_seen = []
    last = time.thread_time_ns()
    stop_at = time.perf_counter() + 0.05
    while time.perf_counter() < stop_at:
        now = time.thread_time_ns()
        if now != last:
            steps_seen.append(now - last)
            last = now
    check("10 thread CPU clock step ms", min(steps_seen) / MS if steps_seen else 1e9, 0, 0.1)

    # 11. The measured interpreter is CPython 3.13.18
    check("11 CPython 3.13.18", float(sys.version_info[:3] == (3, 13, 18)), 1, 1)

    passed = all(entry["pass"] for entry in checks)
    with open(out_path, "w") as handle:
        json.dump(
            {
                "python": sys.version,
                "executable": sys.executable,
                "passed": passed,
                "checks": checks,
                "collector_self_us_per_call": per_call_self_us,
                "wrapped_call_total_us": total_ns / 20_000 / 1000,
            },
            handle,
            indent=1,
        )
    for entry in checks:
        print(("PASS" if entry["pass"] else "FAIL"), entry)
    print(f"collector self per call {per_call_self_us:.2f} us")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
