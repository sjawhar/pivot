"""Scratch measurement: profile cold `pivot repro` runs of two builds, interleaved.

Usage: prof_driver.py --project P --variant NAME=VENV_PYTHON ... --reps N --work DIR --out DIR

Each cold run goes through a shim in the variant's interpreter that records, for the pivot
process: wall, its own CPU (RUSAGE_SELF) and its reaped children's (RUSAGE_CHILDREN); each
thread's CPU and wall (time.thread_time around Thread._bootstrap_inner); the count, wall and CPU
of the run's write notes (run_writes.disk_written) and the wait for their lock; and a cProfile of
the main thread (the event loop), dumped per run. Every loky worker writes its own RUSAGE_SELF
and a cProfile at exit (sitecustomize on PYTHONPATH).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import gen  # noqa: E402
import run  # noqa: E402

_SHIM = r'''
import cProfile, json, os, resource, sys, threading, time


def main():
    out = os.environ["PROF_OUT"]
    os.environ["PROF_PARENT"] = str(os.getpid())
    threads = []
    original = threading.Thread._bootstrap_inner

    def timed(self):
        wall, cpu = time.perf_counter(), time.thread_time()
        try:
            original(self)
        finally:
            threads.append((self.name, time.perf_counter() - wall, time.thread_time() - cpu))

    threading.Thread._bootstrap_inner = timed
    note = {"n": 0, "wall": 0.0, "cpu": 0.0, "lock_wait": 0.0}
    try:
        from pivot.storage import run_writes
    except ImportError:
        run_writes = None
    if run_writes is not None:
        real = run_writes.disk_written
        lock = run_writes._lock

        def counted():
            wall, cpu = time.perf_counter(), time.thread_time()
            lock.acquire()
            note["lock_wait"] += time.perf_counter() - wall
            lock.release()
            try:
                real()
            finally:
                note["n"] += 1
                note["wall"] += time.perf_counter() - wall
                note["cpu"] += time.thread_time() - cpu

        run_writes.disk_written = counted
    reasons = {}
    from pivot import fingerprint as fp

    real_hold = getattr(fp, "_facts_hold", None)
    if real_hold is not None:

        def diag(memo, read, answer, reads, foresee):
            def tally(key):
                reasons[key] = reasons.get(key, 0) + 1

            import sys as _sys

            tally("meta_path: " + ", ".join(
                f"{type(f).__module__}.{type(f).__qualname__}" for f in _sys.meta_path
            ))
            if memo is None:
                tally("memo is None")
            else:
                held = memo.get((f"located:{read[0]}", read[1]))
                if held is None:
                    tally("no located entry")
                elif held.entry != answer:
                    tally("entry answer differs")
                else:
                    for fact, found in held.reads.items():
                        if fact[0] == "unmodelled":
                            tally("unmodelled: " + repr(fact[1])[:120])
                            break
                        if fact != read and fact not in reads:
                            tally("fact not in reads: " + fact[0] + " " + repr(fact[1])[:80])
                            break
                        if fact != read and reads[fact] != found:
                            tally("fact differs: " + fact[0] + " " + repr(fact[1])[:80])
                            break
                    else:
                        tally("holds")
            return real_hold(memo, read, answer, reads, foresee)

        fp._facts_hold = diag
    dups = {"calls": 0, "repeat": 0, "wall_all": 0.0, "wall_repeat": 0.0, "cpu_all": 0.0, "cpu_repeat": 0.0, "by_kind": {}}
    real_ask = getattr(fp, "_ask", None)
    if real_ask is not None and run_writes is not None:
        seen = set()
        guard = threading.Lock()

        def ask(read, foresee, observe=None):
            if read[0] in ("worker", "user"):
                return real_ask(read, foresee, observe)
            key = (run_writes.disk_writes(), read, id(foresee))
            wall, cpu = time.perf_counter(), time.thread_time()
            try:
                return real_ask(read, foresee, observe)
            finally:
                dw, dc = time.perf_counter() - wall, time.thread_time() - cpu
                with guard:
                    dups["calls"] += 1
                    dups["wall_all"] += dw
                    dups["cpu_all"] += dc
                    kind = dups["by_kind"].setdefault(read[0], [0, 0, 0.0])
                    kind[0] += 1
                    if key in seen:
                        dups["repeat"] += 1
                        dups["wall_repeat"] += dw
                        dups["cpu_repeat"] += dc
                        kind[1] += 1
                        kind[2] += dc
                    else:
                        seen.add(key)

        fp._ask = ask
    from pivot import cli

    profile = cProfile.Profile()
    code = 0
    start, main_cpu = time.perf_counter(), time.thread_time()
    profile.enable()
    try:
        cli._console_main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        profile.disable()
        wall = time.perf_counter() - start
        main_cpu = time.thread_time() - main_cpu
        profile.dump_stats(os.path.join(out, "main.prof"))
        own = resource.getrusage(resource.RUSAGE_SELF)
        kids = resource.getrusage(resource.RUSAGE_CHILDREN)
        with open(os.path.join(out, "summary.json"), "w") as f:
            json.dump(
                {
                    "exit": code,
                    "wall": wall,
                    "self": own.ru_utime + own.ru_stime,
                    "children": kids.ru_utime + kids.ru_stime,
                    "main_thread_cpu": main_cpu,
                    "threads": threads,
                    "note": note,
                    "facts_hold": reasons,
                    "ask_dups": dups,
                },
                f,
            )
    return code


if __name__ == "__main__":
    sys.exit(main())
'''

_SITECUSTOMIZE = r'''
import os

if os.environ.get("PROF_OUT") and os.environ.get("PROF_PARENT") not in (None, str(os.getpid())):
    import atexit, cProfile, resource, sys

    _profile = cProfile.Profile()
    _profile.enable()
    _done = []

    def _dump():
        if _done:
            return
        _done.append(True)
        _profile.disable()
        out = os.environ["PROF_OUT"]
        kind = "worker" if any("loky" in a for a in sys.argv) or "loky" in sys.modules.get("__main__", sys).__dict__.get("__spec__", None).__repr__() else "child"
        _profile.dump_stats(os.path.join(out, f"{kind}-{os.getpid()}.prof"))
        own = resource.getrusage(resource.RUSAGE_SELF)
        with open(os.path.join(out, f"{kind}-{os.getpid()}.cpu"), "w") as f:
            f.write(str(own.ru_utime + own.ru_stime))

    atexit.register(_dump)
    try:
        from multiprocessing import util as _util

        _util.Finalize(None, _dump, exitpriority=100)
    except Exception:
        pass
'''


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--variant", action="append", required=True)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--work", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    variants = [tuple(v.split("=", 1)) for v in args.variant]
    site = args.work / "site"
    site.mkdir(parents=True, exist_ok=True)
    (site / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    scopes = {}
    shims = {}
    for name, python in variants:
        shim = args.work / f"shim-{name}"
        shim.write_text(f"#!{python}\n{_SHIM}")
        shim.chmod(0o755)
        shims[name] = shim
        pivot = pathlib.Path(python).parent / "pivot"
        scopes[name] = gen.write_project(args.project, args.work / name / args.project, pivot)[0]
    failed = 0
    for rep in range(args.reps):
        order = variants if rep % 2 == 0 else variants[::-1]
        for name, _python in order:
            root = args.work / name / args.project
            scope = scopes[name]
            run._reset(root)
            out = args.out / name / f"rep{rep}"
            out.mkdir(parents=True)
            env = {k: v for k, v in os.environ.items() if k not in run._DROPPED_VARS}  # noqa: SLF001
            env["PROF_OUT"] = str(out)
            env["PYTHONPATH"] = str(site)
            done = subprocess.run(
                [str(shims[name]), "repro", *scope["args"]],
                cwd=root / scope["cwd"],
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
            (out / "log.txt").write_text(done.stdout + done.stderr)
            summary = json.loads((out / "summary.json").read_text())
            print(name, rep, done.returncode, json.dumps({k: v for k, v in summary.items() if k != "threads"}), flush=True)
            failed += done.returncode != 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
