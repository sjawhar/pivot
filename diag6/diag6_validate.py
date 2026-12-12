"""Positive controls of the diag6 collector on known calls; run in each measured venv first.

Usage: python diag6_validate.py <out json>

Each control wraps a function of known CPU and wait with the collector's own wrappers and checks
what the collector recorded against the known values:

- a synchronous call, and a nested one (exclusive time);
- a coroutine that waits between two CPU segments while another task spins (only its own
  synchronous steps count), and a wrapped coroutine that suspends while awaited inside another
  wrapped coroutine (each keeps its own CPU);
- a task spawned inside a wrapped coroutine (it inherits the phase and records its spawner);
- a thread hop labelled with its caller's phase, with a wrapped call inside it;
- the thread ledger (a thread that ended, and one alive read through its CPU clock);
- a sleep (no CPU), an exception (status kept, stack balanced), a generator (yields counted);
- the collector's own per-call cost, the CPU clock's step and the interpreter's version;
- the activation path: a child process named ``pivot`` with ``DIAG6_OUT`` set writes one record
  at exit through the ``.pth`` hook, and no call is left open;
- negative controls: a generator left open is listed as an open call and its close is recorded,
  and a thread with no lifetime guard has its clock refused, not read;
- the residual each wrapped call leaves in its caller's exclusive CPU (sync, coroutine, and per
  generator item), reported for the analysis to bound the leakage with.

Exit 0 when every pass/fail control passes, 1 otherwise; the JSON holds every measured value and
its bound. The collector's records of these controls and the activation child's record are kept
in ``<out json stem>-traces/``.
"""

from __future__ import annotations

import _thread
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

import anyio
import anyio.to_thread

import diag6_hook

MS = 1_000_000
# Each residual is about the CPU of one Python call or object construction (2 µs sync, 4 µs
# coroutine, under 0.5 µs per generator item, read at the issue pod's 10 ms clock step). A value
# outside its bound means the collector moves more of its own work into product phases than the
# record allows for, so the Job stops; inside it, the analysis bounds the leakage with the value.
LEAK_BOUNDS_US = {"sync": (-1.0, 10.0), "async": (-2.0, 30.0), "gen_item": (-1.0, 5.0)}

_CHILD = """
import anyio, anyio.to_thread, time
def spin():
    end = time.thread_time_ns() + 20_000_000
    while time.thread_time_ns() < end:
        pass
async def main():
    await anyio.to_thread.run_sync(spin)
anyio.run(main)
"""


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
    record_sync(lambda: spin(50), "c1_spin50", "P1", "sync")()
    (row,) = rows("c1_spin50")
    check("1 sync incl ms", row["cpu_incl_ns"] / MS, 45, 80)
    check("1 sync phase is P1", float(row["phase"] == "P1"), 1, 1)

    # 2. Nesting: outer spins 10 ms and calls inner, which spins 20 ms
    inner = record_sync(lambda: spin(20), "c2_inner", None, "sync")

    def outer_body() -> None:
        spin(10)
        inner()

    record_sync(outer_body, "c2_outer", "P2", "sync")()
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

    # 4. A suspending wrapped coroutine awaited inside another: outer 10 + 10 ms, inner
    # 10 + 10 ms around a 50 ms wait while another task spins 30 ms
    async def nested_inner_body() -> None:
        spin(10)
        await anyio.sleep(0.05)
        spin(10)

    nested_inner = record_async(nested_inner_body, "c4_inner", None)

    async def nested_outer_body() -> None:
        spin(10)
        await nested_inner()
        spin(10)

    nested_outer = record_async(nested_outer_body, "c4_outer", "P4")

    async def nested_other_body() -> None:
        await anyio.sleep(0.02)
        spin(30)

    nested_other = record_async(nested_other_body, "c4_other", "P4b")

    # 5. A task spawned inside a wrapped coroutine inherits its phase and records its spawner
    async def spawned_body() -> None:
        spin(5)

    spawned = record_async(spawned_body, "c5_spawned", None)

    async def spawner_body() -> None:
        async with anyio.create_task_group() as tg:
            tg.start_soon(spawned)

    spawner = record_async(spawner_body, "c5_spawner", "P5")

    # 6. A thread hop asked for inside a phase, through the anyio.to_thread.run_sync that
    # install() replaced as pivot's own hops go, with a wrapped 20 ms call inside it
    check("6 run_sync wrapped", float("anyio.to_thread:run_sync" in state["installed"]), 1, 1)  # pyright: ignore
    in_hop = record_sync(lambda: spin(20), "c6_in_hop", None, "sync")

    async def hopping_body() -> None:
        await anyio.to_thread.run_sync(in_hop)
        spin(2)

    hopping = record_async(hopping_body, "c6_hopping", "P6")

    async def scenario() -> None:
        async with anyio.create_task_group() as tg:
            tg.start_soon(waiting)
            tg.start_soon(other)
        async with anyio.create_task_group() as tg:
            tg.start_soon(nested_outer)
            tg.start_soon(nested_other)
        await spawner()
        await hopping()

    anyio.run(scenario)
    (waiting_row,) = rows("c3_waiting")
    (other_row,) = rows("c3_other")
    check("3 coroutine sync CPU ms", waiting_row["cpu_incl_ns"] / MS, 36, 60)
    check("3 coroutine wall ms", waiting_row["wall_ns"] / MS, 115, 400)
    check("3 coroutine steps", waiting_row["steps"], 2, 4)
    check("3 concurrent task CPU ms", other_row["cpu_incl_ns"] / MS, 27, 45)
    (n_inner,) = rows("c4_inner")
    (n_outer,) = rows("c4_outer")
    check("4 nested inner CPU ms", n_inner["cpu_incl_ns"] / MS, 18, 32)
    check("4 nested outer excl ms", n_outer["cpu_excl_ns"] / MS, 18, 32)
    check("4 nested inner parent is outer", float(n_inner["parent"] == n_outer["id"]), 1, 1)
    check("4 nested inner inherits P4", float(n_inner["phase"] == "P4"), 1, 1)
    (s_child,) = rows("c5_spawned")
    (s_parent,) = rows("c5_spawner")
    check("5 spawned inherits P5", float(s_child["phase"] == "P5"), 1, 1)
    check("5 spawned ctx parent is spawner", float(s_child["ctx_parent"] == s_parent["id"]), 1, 1)
    check("5 spawned has no stack parent", float(s_child["parent"] is None), 1, 1)
    (hop_row,) = rows("run_sync")
    (hopping_row,) = rows("c6_hopping")
    (in_hop_row,) = rows("c6_in_hop")
    check("6 hop CPU ms", hop_row["cpu_incl_ns"] / MS, 18, 40)
    check("6 hop phase is P6", float(hop_row["phase"] == "P6"), 1, 1)
    check("6 hop on another thread", float(hop_row["tid"] != hopping_row["tid"]), 1, 1)
    check("6 hop ctx parent is caller", float(hop_row["ctx_parent"] == hopping_row["id"]), 1, 1)
    check("6 call in hop has hop as parent", float(in_hop_row["parent"] == hop_row["id"]), 1, 1)
    check("6 call in hop inherits P6", float(in_hop_row["phase"] == "P6"), 1, 1)
    check("6 hop excl ms", hop_row["cpu_excl_ns"] / MS, 0, 3)
    check("6 caller loop CPU ms", hopping_row["cpu_incl_ns"] / MS, 1.5, 12)

    # 7. The thread ledger: an ended thread and a live one read through its CPU clock
    ended = threading.Thread(target=lambda: spin(40), name="c7-ended")
    ended.start()
    ended.join()
    exited = [entry for entry in state["exited"] if entry["name"] == "c7-ended"]  # pyright: ignore
    check("7 ended thread ledger ms", exited[0]["cpu_ns"] / MS if exited else -1, 36, 70)
    gate = threading.Event()
    spun = threading.Event()

    def live_body() -> None:
        spin(40)
        spun.set()
        gate.wait()

    live = threading.Thread(target=live_body, name="c7-live")
    live.start()
    spun.wait()
    live_cpu = thread_cpu(live)
    gate.set()
    live.join()
    check("7 live thread clock ms", (live_cpu or -MS) / MS, 36, 70)

    # 8. A sleep costs no CPU
    record_sync(lambda: time.sleep(0.2), "c8_sleep", "P8", "sync")()
    (sleep_row,) = rows("c8_sleep")
    check("8 sleep CPU ms", sleep_row["cpu_incl_ns"] / MS, 0, 10)
    check("8 sleep wall ms", sleep_row["wall_ns"] / MS, 190, 600)

    # 9. An exception keeps its status and leaves the stack balanced
    def boom() -> None:
        raise ValueError("control")

    try:
        record_sync(boom, "c9_raise", "P9", "sync")()
    except ValueError:
        pass
    (raise_row,) = rows("c9_raise")
    check("9 status is ValueError", float(raise_row["status"] == "ValueError"), 1, 1)
    check("9 stack balanced", float(not getattr(state["tls"], "stack", [])), 1, 1)

    # 10. A generator's yields are counted
    gen = record_gen(lambda: iter(range(5)), "c10_gen", "P10")
    assert list(gen()) == [0, 1, 2, 3, 4]
    (gen_row,) = rows("c10_gen")
    check("10 generator yields", gen_row["steps"], 5, 5)

    # 11. Every record ends after it begins, ids never repeat, and no call is left open
    ids = [row[0] for row in records]
    ends = [row[1] for row in records]
    check("11 records unique ids", float(len(set(ids)) == len(ids)), 1, 1)
    check("11 records end after begin", float(all(e > b for b, e in zip(ids, ends, strict=True))), 1, 1)
    check("11 no open call", float(not state["open_calls"]), 1, 1)

    # 16. A generator left open is listed as an open call; its close is recorded with its status
    open_gen = record_gen(lambda: iter(range(3)), "c16_open_gen", "P16")()
    next(open_gen)
    open_names = [qualname for qualname, _ in state["open_calls"].values()]  # pyright: ignore
    check("16 open generator listed", float(open_names.count("c16_open_gen")), 1, 1)
    open_gen.close()
    (closed_row,) = rows("c16_open_gen")
    check("16 closed generator status", float(closed_row["status"] == "GeneratorExit"), 1, 1)
    check("16 open call cleared", float(not state["open_calls"]), 1, 1)

    # 12. The collector's own cost per wrapped call (reported; bound only against gross cost)
    noop = record_sync(lambda: None, "c12_noop", "P12", "sync")
    tid = threading.get_ident()
    before = state["self_ns"].get(tid, 0)  # pyright: ignore[reportAttributeAccessIssue]
    c0 = time.thread_time_ns()
    for _ in range(20_000):
        noop()
    total_ns = time.thread_time_ns() - c0
    collector_ns = state["self_ns"].get(tid, 0) - before  # pyright: ignore[reportAttributeAccessIssue]
    check("12 wrapped call total us", total_ns / 20_000 / 1000, 0, 200)
    per_call_self_us = collector_ns / 20_000 / 1000

    # 17. The residual a wrapped call leaves in its caller: the caller's exclusive CPU around N
    # wrapped calls, less the same around N plain calls, per call
    def noop() -> None:
        return None

    def call_n(call, n: int) -> None:  # noqa: ANN001
        for _ in range(n):
            call()

    n_sync = 20_000
    wrapped_noop = record_sync(noop, "c17_noop", None, "sync")
    record_sync(lambda: call_n(wrapped_noop, n_sync), "c17_sync_wrapped", "P17", "sync")()
    record_sync(lambda: call_n(noop, n_sync), "c17_sync_plain", "P17", "sync")()
    (sync_w,) = rows("c17_sync_wrapped")
    (sync_p,) = rows("c17_sync_plain")
    leak_sync_us = (sync_w["cpu_excl_ns"] - sync_p["cpu_excl_ns"]) / n_sync / 1000

    async def anoop() -> None:
        return None

    n_async = 5_000
    wrapped_anoop = record_async(anoop, "c17_anoop", None)

    async def await_n(call) -> None:  # noqa: ANN001
        for _ in range(n_async):
            await call()

    async def leak_scenario() -> None:
        await record_async(lambda: await_n(wrapped_anoop), "c17_async_wrapped", "P17")()
        await record_async(lambda: await_n(anoop), "c17_async_plain", "P17")()

    anyio.run(leak_scenario)
    (async_w,) = rows("c17_async_wrapped")
    (async_p,) = rows("c17_async_plain")
    leak_async_us = (async_w["cpu_excl_ns"] - async_p["cpu_excl_ns"]) / n_async / 1000

    n_items = 20_000
    wrapped_items = record_gen(lambda: iter(range(n_items)), "c17_gen", None)

    def consume(make) -> None:  # noqa: ANN001
        for _ in make():
            pass

    record_sync(lambda: consume(wrapped_items), "c17_gen_wrapped", "P17", "sync")()
    record_sync(lambda: consume(lambda: iter(range(n_items))), "c17_gen_plain", "P17", "sync")()
    (gen_w,) = rows("c17_gen_wrapped")
    (gen_p,) = rows("c17_gen_plain")
    leak_gen_item_us = (gen_w["cpu_excl_ns"] - gen_p["cpu_excl_ns"]) / n_items / 1000
    check("17 sync leak us per call", leak_sync_us, LEAK_BOUNDS_US["sync"][0], LEAK_BOUNDS_US["sync"][1])
    check("17 coroutine leak us per call", leak_async_us, LEAK_BOUNDS_US["async"][0], LEAK_BOUNDS_US["async"][1])
    check("17 generator leak us per item", leak_gen_item_us, LEAK_BOUNDS_US["gen_item"][0], LEAK_BOUNDS_US["gen_item"][1])

    # 18. A thread with no lifetime guard (started outside threading.Thread) has its clock refused
    unguarded_ready = threading.Event()
    unguarded_release = threading.Event()

    def unguarded_body() -> None:
        threading.current_thread()
        unguarded_ready.set()
        unguarded_release.wait()

    _thread.start_new_thread(unguarded_body, ())
    unguarded_ready.wait()
    dummies = [t for t in threading.enumerate() if isinstance(t, threading._DummyThread)]  # noqa: SLF001
    check("18 unguarded thread clock refused", float(bool(dummies) and all(thread_cpu(t) is None for t in dummies)), 1, 1)
    unguarded_release.set()

    # 13. The thread CPU clock resolves short segments: over 50 ms of wall time busy on this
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
    check("13 thread CPU clock step ms", min(steps_seen) / MS if steps_seen else 1e9, 0, 0.1)

    # 14. The measured interpreter is CPython 3.13.18
    check("14 CPython 3.13.18", float(sys.version_info[:3] == (3, 13, 18)), 1, 1)

    # 15. Activation through the .pth hook: a child process named pivot writes one record at exit
    traces = pathlib.Path(out_path).with_name(pathlib.Path(out_path).stem + "-traces")
    activation = traces / "activation"
    activation.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        script = pathlib.Path(tmp) / "pivot"
        script.write_text(_CHILD)
        env = dict(os.environ, DIAG6_OUT=str(activation), DIAG6_LEVEL="coarse")
        child = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
    written = sorted(activation.glob("*.json"))
    check("15 child exit 0", float(child.returncode == 0), 1, 1)
    check("15 one record written", float(len(written)), 1, 1)
    if written:
        document = json.loads(written[0].read_text())
        hops = [r for r in document["records"] if r[3] == "run_sync"]
        check("15 child hop recorded", float(len(hops)), 1, 1)
        check("15 child no open call", float(not document["open_calls"]), 1, 1)
        check("15 child snapshot at exit", float(any(s["at"] == "exit" for s in document["snapshots"])), 1, 1)
    child_stderr = child.stderr[-2000:]
    diag6_hook.dump(str(traces / "validate.json"))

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
                "leak_us": {"sync": leak_sync_us, "async": leak_async_us, "gen_item": leak_gen_item_us},
                "child_stderr": child_stderr,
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
