"""Compare prof_driver.py outputs of two variants: medians of the per-run summary, CPU by
thread kind, the write notes, and the functions whose own time (cProfile tottime, per run) grew
most from A to B, in the main thread and summed over the loky workers.

Usage: prof_compare.py OUT_DIR A B [TOP]
"""

from __future__ import annotations

import collections
import json
import pathlib
import pstats
import re
import statistics
import sys


def _runs(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in root.iterdir() if (p / "summary.json").exists())


def _summary(root: pathlib.Path) -> dict[str, float]:
    rows = [json.loads((p / "summary.json").read_text()) for p in _runs(root)]
    rows = [r for r in rows if r["exit"] == 0]
    out = {key: statistics.median(r[key] for r in rows) for key in ("wall", "self", "children", "main_thread_cpu")}
    for key in ("n", "wall", "cpu", "lock_wait"):
        out[f"note_{key}"] = statistics.median(r["note"][key] for r in rows)
    kinds = collections.defaultdict(list)
    for r in rows:
        per = collections.Counter()
        for name, _wall, cpu in r["threads"]:
            per[re.sub(r"[-_ ]?\d+.*$", "", name) or name] += cpu
        for k, v in per.items():
            kinds[k].append(v)
    for k, values in kinds.items():
        out[f"thread_cpu:{k}"] = statistics.median(values)
    workers = []
    for p in _runs(root):
        workers.append(sum(float(f.read_text()) for f in p.glob("*-*.cpu")))
    out["workers_cpu_selfreported"] = statistics.median(workers) if workers else float("nan")
    out["runs"] = len(rows)
    return out


def _tottime(root: pathlib.Path, pattern: str) -> dict[str, float]:
    files = [str(f) for p in _runs(root) for f in p.glob(pattern)]
    if not files:
        return {}
    stats = pstats.Stats(files[0])
    for f in files[1:]:
        stats.add(f)
    runs = len(_runs(root))
    out = {}
    for (file, line, name), (_cc, _nc, tt, _ct, _callers) in stats.stats.items():  # type: ignore[attr-defined]
        key = f"{re.sub(r'^.*/(site-packages|src)/', '', file)}:{line}:{name}"
        out[key] = out.get(key, 0.0) + tt / runs
    return out


def _reasons(root: pathlib.Path) -> dict[str, int]:
    total: dict[str, int] = {}
    for p in _runs(root):
        for k, v in json.loads((p / "summary.json").read_text()).get("facts_hold", {}).items():
            total[k] = total.get(k, 0) + v
    return total


def main() -> None:
    out, a, b = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    top = int(sys.argv[4]) if len(sys.argv) > 4 else 25
    sa, sb = _summary(out / a), _summary(out / b)
    print(f"median per cold run: {a} -> {b}")
    for key in sorted(set(sa) | set(sb)):
        va, vb = sa.get(key, float("nan")), sb.get(key, float("nan"))
        change = f"{100 * (vb / va - 1):+.1f}%" if va else ""
        print(f"  {key:40} {va:9.4f} -> {vb:9.4f} {change}")
    for v in (a, b):
        print(f"facts_hold reasons, {v}, summed over runs:")
        for k, n in sorted(_reasons(out / v).items(), key=lambda kv: -kv[1])[:15]:
            print(f"  {n:6d}  {k}")
    for label, pattern in (("coordinator (all threads)", "main.prof"), ("loky workers", "worker-*.prof"), ("other children", "child-*.prof")):
        ta, tb = _tottime(out / a, pattern), _tottime(out / b, pattern)
        total_a, total_b = sum(ta.values()), sum(tb.values())
        print(f"{label}: profiled own time per run {total_a:.3f} s -> {total_b:.3f} s")
        grown = sorted(set(ta) | set(tb), key=lambda k: tb.get(k, 0) - ta.get(k, 0), reverse=True)
        for k in grown[:top]:
            print(f"  {1000 * (tb.get(k, 0) - ta.get(k, 0)):+8.2f} ms  {1000 * ta.get(k, 0):8.2f} -> {1000 * tb.get(k, 0):8.2f}  {k[:150]}")


if __name__ == "__main__":
    main()
