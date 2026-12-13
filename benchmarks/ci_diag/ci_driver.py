"""Driver of the diag6 coordinator attribution diagnostic: the benchmark's own sequence, measured.

Usage: ci_driver.py control|control-fan|diamond|fan <benchmarks dir> <out dir> <projects dir>
       base=PIVOT head=PIVOT [--project NAME] [--reps N]

It writes each variant's project under ``<projects dir>`` with the benchmark's generator
(``gen.write_project``) and walks the sequence ``benchmarks/run.py``'s ``main`` runs, with run.py's
own ``_prepare`` and ``measure``: for each kind, repetitions 0 to N-1 (``--reps``, default 48), the
variants in the given order on an even repetition and reversed on an odd one, each command
``pivot repro`` with the scope's arguments in the scope's directory. Every command appends one row
to ``<out>/steps.jsonl``. The projects stay outside ``<out>``, which holds only rows, records and
command output.

- ``diamond``: ``--project`` (default ``diamond-100``), cold reps, then warm reps (its measured
  kind is warm);
- ``fan``: ``--project`` (default ``fan-100``), cold, warm and touch reps, then edit reps (its
  measured kind is edit).

Only the measured kind's commands are instrumented, by repetition: ``rep % 8`` in {0, 5} with the
collector at ``coarse``, in {1, 4} at ``fine``, otherwise not at all (``plain``). With 48 reps each
mode holds 12 repetitions per variant, half with base first and half with head first. Every other
command is plain. An instrumented command runs with ``DIAG6_OUT`` naming a directory of its own,
which must then hold exactly one record.

``control`` runs the real-code control on a separate ``chain-10`` project: cold (plain), warm
(fine), touch (fine) and warm again (coarse), the variants in turn. ``control-fan`` runs a fan-10
cold (plain) then edit (coarse), so the single-submit path anchors of the fan analysis are tried
on real code before the measured run.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("control", "control-fan", "diamond", "fan"))
parser.add_argument("bench", type=pathlib.Path)
parser.add_argument("out", type=pathlib.Path)
parser.add_argument("projects", type=pathlib.Path)
parser.add_argument("variants", nargs="+")
parser.add_argument("--project")
parser.add_argument("--reps", type=int, default=48)
args = parser.parse_args()
mode, bench, out, projects = args.mode, args.bench, args.out, args.projects
variants = [(name, pathlib.Path(path)) for name, path in (a.split("=", 1) for a in args.variants)]
sys.path.insert(0, str(bench))
import run  # noqa: E402

REPS = args.reps
DIAG_VARS = ("DIAG6_OUT", "DIAG6_LEVEL", "DIAG6_VARIANT", "DIAG6_TAG")
MODES = {0: "coarse", 5: "coarse", 1: "fine", 4: "fine"}


def level_for(rep: int) -> str:
    return MODES.get(rep % 8, "plain")


def plan() -> tuple[str, list[tuple[run.Kind, int, str]]]:
    if mode == "diamond":
        sequence = [(run.Kind.COLD, rep, "plain") for rep in range(REPS)]
        sequence += [(run.Kind.WARM, rep, level_for(rep)) for rep in range(REPS)]
        return args.project or "diamond-100", sequence
    if mode == "fan":
        sequence = [
            (kind, rep, "plain")
            for kind in (run.Kind.COLD, run.Kind.WARM, run.Kind.TOUCH)
            for rep in range(REPS)
        ]
        sequence += [(run.Kind.EDIT, rep, level_for(rep)) for rep in range(REPS)]
        return args.project or "fan-100", sequence
    if mode == "control":
        return "chain-10", [
            (run.Kind.COLD, 0, "plain"),
            (run.Kind.WARM, 0, "fine"),
            (run.Kind.TOUCH, 1, "fine"),
            (run.Kind.WARM, 2, "coarse"),
        ]
    if mode == "control-fan":
        return "fan-10", [
            (run.Kind.COLD, 0, "plain"),
            (run.Kind.EDIT, 0, "coarse"),
        ]
    raise SystemExit(f"unknown mode {mode!r}")


def main() -> int:
    for name in DIAG_VARS:
        os.environ.pop(name, None)
    out.mkdir(parents=True, exist_ok=True)
    project, sequence = plan()
    roots = {name: projects / name / project for name, _ in variants}
    scopes = [run.gen.write_project(project, roots[name], pivot) for name, pivot in variants][0]
    scope = next(s for s in scopes if s["name"] == "pipeline")
    failed = 0
    with (out / "steps.jsonl").open("a") as steps:
        for kind, rep, level in sequence:
            order = variants if rep % 2 == 0 else variants[::-1]
            for name, pivot in order:
                root = roots[name]
                stamp = f"{scope['name']}-{rep}"
                argv = [str(pivot), "repro", *scope["args"]]
                cwd = root / scope["cwd"]
                run._prepare(kind, root, scope, stamp)  # noqa: SLF001
                record_dir = None
                if level != "plain":
                    record_dir = out / "records" / project / name / f"{kind.value}-{rep}"
                    record_dir.mkdir(parents=True)
                    os.environ.update(
                        DIAG6_OUT=str(record_dir),
                        DIAG6_LEVEL=level,
                        DIAG6_VARIANT=name,
                        DIAG6_TAG=f"{project}/{kind.value}/{rep}",
                    )
                t0 = time.time_ns()
                measurement, output = run.measure(argv, cwd)
                t1 = time.time_ns()
                for var in DIAG_VARS:
                    os.environ.pop(var, None)
                found = run._SUMMARY.search(output)  # noqa: SLF001
                records = sorted(p.name for p in record_dir.glob("*.json")) if record_dir else []
                row = {
                    "project": project,
                    "variant": name,
                    "position": order.index((name, pivot)),
                    "pivot": str(pivot),
                    "kind": kind.value,
                    "rep": rep,
                    "level": level,
                    "stamp": stamp if kind in (run.Kind.TOUCH, run.Kind.EDIT) else None,
                    "argv": argv[1:],
                    "cwd": str(cwd),
                    "record_dir": str(record_dir.relative_to(out)) if record_dir else None,
                    "records": records,
                    "t0": t0,
                    "t1": t1,
                    "ran": int(found.group(1)) if found else None,
                    "cached": int(found.group(2)) if found else None,
                    **measurement,
                }
                steps.write(json.dumps(row) + "\n")
                steps.flush()
                if level != "plain" or measurement["exit_code"] != 0:
                    log_dir = out / "output" / project / name
                    log_dir.mkdir(parents=True, exist_ok=True)
                    (log_dir / f"{kind.value}-{rep}.txt").write_text(output)
                if measurement["exit_code"] != 0:
                    failed += 1
                    print(json.dumps(row), file=sys.stderr, flush=True)
                    print(output[-3000:], file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    # run.py installs its stop-signal handling only when it is the entry point. Without it, the
    # Job's timeout would end this process and leave the measured pivot alive in its own session;
    # with it, the signal raises inside run.measure, whose cleanup stops that session first.
    run._stop_signal_read_fd, run._stop_signal_write_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)  # noqa: SLF001
    signal.set_wakeup_fd(run._stop_signal_write_fd)  # noqa: SLF001
    signal.signal(signal.SIGINT, run._stop_on_signal)  # noqa: SLF001
    signal.signal(signal.SIGTERM, run._stop_on_signal)  # noqa: SLF001
    sys.exit(main())
