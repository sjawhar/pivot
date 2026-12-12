"""Driver of the diag6 coordinator attribution diagnostic: the benchmark's own sequence, measured.

Usage: diag6_driver.py control|main <benchmarks dir> <out dir> base=PIVOT head=PIVOT

It writes each variant's project with the benchmark's generator (``gen.write_project``) and
walks the sequence ``benchmarks/run.py``'s ``main`` runs, with run.py's own ``_prepare`` and
``measure``: for each kind, repetitions 0 to 47 (``--reps 48``), the variants in the given order
on an even repetition and reversed on an odd one, each command ``pivot repro`` with the scope's
arguments in the scope's directory. Every command appends one row to ``<out>/steps.jsonl``.

``main`` runs two scenarios, one after the other:

- ``diamond-100``: cold 0-47, then warm 0-47 (its measured kind is warm);
- ``fan-100``: cold 0-47, warm 0-47, touch 0-47, then edit 0-47 (its measured kind is edit).

Only the measured kind's commands are instrumented, by repetition: ``rep % 4 == 0`` with the
collector at ``coarse``, ``rep % 4 == 1`` at ``fine``, otherwise not at all (``plain``). Every
other command is plain. An instrumented command runs with ``DIAG6_OUT`` naming a directory of
its own, which must then hold exactly one record.

``control`` runs the real-code control on a separate ``chain-10`` project: cold (plain), warm
(fine), touch (fine) and warm again (coarse), the variants in turn, before any scenario runs.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

mode = sys.argv[1]
bench = pathlib.Path(sys.argv[2])
out = pathlib.Path(sys.argv[3])
variants = [(name, pathlib.Path(path)) for name, path in (a.split("=", 1) for a in sys.argv[4:])]
sys.path.insert(0, str(bench))
import run  # noqa: E402

REPS = 48  # BENCH_REPS of .github/workflows/benchmark.yaml
DIAG_VARS = ("DIAG6_OUT", "DIAG6_LEVEL", "DIAG6_VARIANT", "DIAG6_TAG")


def level_for(rep: int) -> str:
    return ("coarse", "fine", "plain", "plain")[rep % 4]


def main_plan() -> list[tuple[str, list[tuple[run.Kind, int, str]]]]:
    diamond = [(run.Kind.COLD, rep, "plain") for rep in range(REPS)]
    diamond += [(run.Kind.WARM, rep, level_for(rep)) for rep in range(REPS)]
    fan = [(kind, rep, "plain") for kind in (run.Kind.COLD, run.Kind.WARM, run.Kind.TOUCH)
           for rep in range(REPS)]
    fan += [(run.Kind.EDIT, rep, level_for(rep)) for rep in range(REPS)]
    return [("diamond-100", diamond), ("fan-100", fan)]


def control_plan() -> list[tuple[str, list[tuple[run.Kind, int, str]]]]:
    return [
        (
            "chain-10",
            [
                (run.Kind.COLD, 0, "plain"),
                (run.Kind.WARM, 0, "fine"),
                (run.Kind.TOUCH, 1, "fine"),
                (run.Kind.WARM, 2, "coarse"),
            ],
        )
    ]


def main() -> int:
    for name in DIAG_VARS:
        os.environ.pop(name, None)
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    plan = main_plan() if mode == "main" else control_plan()
    with (out / "steps.jsonl").open("w") as steps:
        for project, sequence in plan:
            roots = {name: out / "work" / name / project for name, _ in variants}
            scopes = [run.gen.write_project(project, roots[name], pivot) for name, pivot in variants][0]
            scope = next(s for s in scopes if s["name"] == "pipeline")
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
                        "pivot": str(pivot),
                        "kind": kind.value,
                        "rep": rep,
                        "level": level,
                        "stamp": stamp if kind in (run.Kind.TOUCH, run.Kind.EDIT) else None,
                        "argv": argv[1:],
                        "cwd": str(cwd.relative_to(out)),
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
                    print(json.dumps(row), flush=True)
                    if level != "plain" or measurement["exit_code"] != 0:
                        log_dir = out / "output" / project / name
                        log_dir.mkdir(parents=True, exist_ok=True)
                        (log_dir / f"{kind.value}-{rep}.txt").write_text(output)
                    if measurement["exit_code"] != 0:
                        failed += 1
                        print(output[-3000:], file=sys.stderr, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
