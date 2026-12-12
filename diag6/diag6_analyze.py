"""Analysis of the diag6 coordinator attribution diagnostic, as its method registers it.

Usage: diag6_analyze.py control|main <out dir> <result json>

``control`` checks the real-code control's records (exit 0 when every check passes, 30 when one
fails). ``main`` checks every planned command, computes each instrumented command's CPU ledger,
pairs the variants by repetition and writes every registered measure, branch and check to
``<result json>`` and a readable copy beside it (``.txt``). It runs on whatever rows exist: a
planned row that is absent counts as missing. Exit 0 when the registered method checks pass, 2
when one fails (the record then claims nothing).

Nothing here chooses a measure, a branch or a threshold by its result: each is fixed below.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import pathlib
import random
import statistics
import sys
from typing import Any

MS = 1e6
BOOT = 10_000
SEED = 1809
REPS = 48
MODES = {0: "coarse", 5: "coarse", 1: "fine", 4: "fine"}
SCENARIOS = {
    "diamond-100": {"history": ("cold",), "measured": "warm", "summary": (0, 100)},
    "fan-100": {"history": ("cold", "warm", "touch"), "measured": "edit", "summary": (1, 99)},
}
HEAD_ONLY = {
    "pivot.engine.engine:Engine._collect", "pivot.engine.engine:Engine._complete_stage",
    "pivot.engine.engine:Engine._dispatch", "pivot.engine.engine:Engine._settle_and_dispatch",
    "pivot.engine.engine:Engine._start_ready_pass", "pivot.engine.engine:Engine._wait_for_progress",
    "pivot.executor.core:add_sent_submodules", "pivot.executor.settle:_Settle._apply",
    "pivot.executor.settle:_Settle._decide", "pivot.executor.settle:_Settle._locked",
    "pivot.executor.settle:settle_stage", "pivot.skip:decide",
}
BASE_ONLY = {
    "pivot.engine.engine:Engine._compute_explanation",
    "pivot.engine.engine:Engine._record_cached_stage",
    "pivot.engine.engine:Engine._try_skip_in_coordinator",
    "pivot.executor.worker:can_skip_via_generation",
}
DECISION_PHASES = ("decide", "settle-task")


def level_for(rep: int) -> str:
    return MODES.get(rep % 8, "plain")


def load_targets(hook_path: pathlib.Path) -> dict[str, set[str]]:
    """Each (variant, level)'s expected installed set, read from the hook's own table. Importing
    the hook installs nothing: it activates only in a ``pivot`` process with ``DIAG6_OUT`` set."""
    spec = importlib.util.spec_from_file_location("diag6_hook_table", hook_path)
    module = importlib.util.module_from_spec(spec)  # pyright: ignore[reportArgumentType]
    spec.loader.exec_module(module)  # pyright: ignore[reportOptionalMemberAccess]
    expected: dict[str, set[str]] = {}
    for variant, level in itertools.product(("base", "head"), ("coarse", "fine")):
        names = {
            f"{module_name}:{qualname}"
            for module_name, qualname, _, _, target_level in module.TARGETS
            if level == "fine" or target_level == "coarse"
        }
        names -= BASE_ONLY if variant == "head" else HEAD_ONLY
        expected[f"{variant}/{level}"] = names
    return expected


def read_record(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text())
        fields = document["fields"]
        document["rows"] = [dict(zip(fields, row, strict=True)) for row in document["records"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return document


def windows_of(document: dict[str, Any]) -> list[tuple[dict, dict]]:
    snaps = document["snapshots"]
    starts = [s for s in snaps if s["at"] == "run-start"]
    ends = [s for s in snaps if s["at"] == "run-end"]
    return list(zip(starts, ends, strict=False))


def thread_window_cpu(start: dict, end: dict) -> tuple[dict[int, tuple[str, int, int]], int]:
    """Each thread's CPU inside one run window, keyed by native id, with its ident: alive at the
    end (its clock), or ended inside the window (its ledger entry), less its CPU at the start (0
    when born inside). Also returns how many clocks could not be read (missing, never zero)."""
    unreadable = 0
    at_start: dict[int, int] = {}
    for thread in start["threads"]:
        if thread["cpu_ns"] is None:
            unreadable += 1
        else:
            at_start[thread["native_id"]] = thread["cpu_ns"]
    out: dict[int, tuple[str, int, int]] = {}
    for thread in end["threads"]:
        if thread["cpu_ns"] is None:
            unreadable += 1
            continue
        out[thread["native_id"]] = (thread["name"], thread["ident"], thread["cpu_ns"] - at_start.get(thread["native_id"], 0))
    exited_before = {(e["native_id"], e["perf_ns"]) for e in start["exited"]}
    for exited in end["exited"]:
        if (exited["native_id"], exited["perf_ns"]) in exited_before or exited["native_id"] in out:
            continue
        out[exited["native_id"]] = (exited["name"], exited["ident"], exited["cpu_ns"] - at_start.get(exited["native_id"], 0))
    return out, unreadable


def ledger(document: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    """One instrumented command's CPU ledger and timeline, in ms."""
    rows = document["rows"]
    windows = windows_of(document)
    orchestrate = [r for r in rows if r["fn"] == "Engine._orchestrate_execution"]
    loop_tid = orchestrate[0]["tid"] if orchestrate else None
    cpu: dict[str, dict[str, int]] = {"loop": {}, "worker": {}}
    window_threads = {"loop": 0, "worker": 0}
    window_self = {"loop": 0, "worker": 0}
    attributed = {"loop": 0, "worker": 0}
    process_window = 0.0
    unreadable = 0
    in_window: list[dict[str, Any]] = []
    for start, end in windows:
        process_window += end["process_cpu_s"] - start["process_cpu_s"]
        threads, missing = thread_window_cpu(start, end)
        unreadable += missing
        for _, (_, ident, ns) in threads.items():
            window_threads["loop" if ident == loop_tid else "worker"] += ns
        for tid, ns in end["self_ns"].items():
            window_self["loop" if int(tid) == loop_tid else "worker"] += ns - start["self_ns"].get(tid, 0)
        in_window += [r for r in rows if start["perf_ns"] <= r["t0_ns"] <= end["perf_ns"]]
    scan_ids = {r["id"] for r in in_window if r["phase"] == "scan"}
    sub: dict[str, int] = {}
    state_in_scan = 0
    loop_off_cpu = 0
    for row in in_window:
        where = "loop" if row["tid"] == loop_tid else "worker"
        phase = row["phase"] or "unlabelled"
        cpu[where][phase] = cpu[where].get(phase, 0) + row["cpu_excl_ns"]
        attributed[where] += row["cpu_excl_ns"]
        if phase in DECISION_PHASES:
            key = f"{where}:{row['label'] or row['fn']}"
            sub[key] = sub.get(key, 0) + row["cpu_excl_ns"]
        if phase == "state" and row["parent"] in scan_ids:
            state_in_scan += row["cpu_excl_ns"]
        if where == "loop" and row["kind"] == "async":
            loop_off_cpu += max(0, row["step_wall_ns"] - row["cpu_incl_ns"])
    totals = {p: (cpu["loop"].get(p, 0) + cpu["worker"].get(p, 0)) / MS for p in set(cpu["loop"]) | set(cpu["worker"])}
    snaps = {s["at"]: s for s in document["snapshots"]}
    self_usage = document["rusage_self"]
    children = document["rusage_children"]
    pre_run = snaps["run-start"]["process_cpu_s"] - document["hook_process_cpu_s"] if "run-start" in snaps else None
    post_run = snaps["exit"]["process_cpu_s"] - snaps["run-end"]["process_cpu_s"] if "run-end" in snaps else None
    return {
        "loop_tid": loop_tid,
        "windows": len(windows),
        "unreadable_clocks": unreadable,
        "phase_ms": totals,
        "loop_phase_ms": {k: v / MS for k, v in cpu["loop"].items()},
        "worker_phase_ms": {k: v / MS for k, v in cpu["worker"].items()},
        "decision_sub_ms": {k: v / MS for k, v in sub.items()},
        "state_in_scan_ms": state_in_scan / MS,
        "loop_off_cpu_in_steps_ms": loop_off_cpu / MS,
        "window_thread_ms": {k: v / MS for k, v in window_threads.items()},
        "window_self_ms": {k: v / MS for k, v in window_self.items()},
        "attributed_ms": {k: v / MS for k, v in attributed.items()},
        "unattributed_ms": {k: (window_threads[k] - attributed[k] - window_self[k]) / MS for k in attributed},
        "process_window_ms": process_window * 1000,
        "process_ms": (self_usage["utime"] + self_usage["stime"]) * 1000,
        "pre_run_ms": None if pre_run is None else pre_run * 1000,
        "post_run_ms": None if post_run is None else post_run * 1000,
        "children_ms": (children["utime"] + children["stime"]) * 1000,
        "harness_cpu_ms": step["cpu_s"] * 1000,
        "harness_wall_ms": step["wall_s"] * 1000,
        "timeline": timeline(document, rows, windows, in_window, loop_tid),
    }


def timeline(document: dict[str, Any], rows: list[dict], windows: list, in_window: list[dict], loop_tid: int | None) -> dict[str, Any] | None:
    """The path of the one stage that runs (fan-100 edit), in ms of this process's clock."""
    submits = [r for r in rows if r["fn"] == "WorkerPool.submit"]
    if len(submits) != 1 or not windows:
        return None
    stage = submits[0]["stage"]
    submit_t = submits[0]["t0_ns"]
    run_start = windows[0][0]["perf_ns"]
    admitted = [r for r in rows if r["fn"] == "Engine._set_stage_state" and r["stage"] == stage and r["outcome"] == "PREPARING"]
    deciders = [r for r in rows if r["fn"] in ("settle_stage", "Engine._try_skip_in_coordinator") and r["stage"] == stage]
    done = [d for d in document["future_done"] if d["submit_id"] == submits[0]["id"]]
    completed = [r for r in rows if r["label"] == "emit:stage_completed" and r["stage"] == stage]
    pool_start = sum(r["wall_ns"] for r in rows if r["fn"] == "Engine._ensure_worker_pool" and r["t0_ns"] < submit_t)
    if not admitted or not deciders or not done:
        return {"stage": stage, "incomplete": True}
    decision_wall = sum(r["wall_ns"] for r in deciders)
    before_submit: dict[str, float] = {}
    for row in in_window:
        if row["tid"] == loop_tid and row["t0_ns"] < submit_t:
            phase = row["phase"] or "unlabelled"
            before_submit[phase] = before_submit.get(phase, 0.0) + row["cpu_excl_ns"] / MS
    return {
        "stage": stage,
        "incomplete": False,
        "t_submit_ms": (submit_t - run_start) / MS,
        "admission_ms": (admitted[0]["t0_ns"] - run_start) / MS,
        "decision_wall_ms": decision_wall / MS,
        "path_ms": (admitted[0]["t0_ns"] - run_start + decision_wall) / MS,
        "pool_start_wall_ms": pool_start / MS,
        "execution_ms": (done[0]["perf_ns"] - submit_t) / MS,
        "tail_ms": (windows[-1][1]["perf_ns"] - done[0]["perf_ns"]) / MS,
        "collected_ms": ((completed[0]["t0_ns"] - done[0]["perf_ns"]) / MS) if completed else None,
        "span_ms": (document["exit_perf_ns"] - document["hook_perf_ns"]) / MS,
        "loop_cpu_before_submit_ms": before_submit,
    }


def outcomes(document: dict[str, Any]) -> dict[str, Any]:
    rows = document["rows"]
    pick = lambda fn: [r for r in rows if r["fn"] == fn]  # noqa: E731
    return {
        "settle": sorted((r["stage"], r["outcome"]) for r in pick("settle_stage")),
        "skip_checks": sorted((r["stage"], str(r["outcome"])) for r in pick("Engine._try_skip_in_coordinator")),
        "submits": sorted(r["stage"] for r in pick("WorkerPool.submit")),
        "prepare": len(pick("prepare_worker_info")),
        "non_ok": sorted({(r["fn"], r["status"]) for r in rows if r["status"] != "ok"}),
        "functions": sorted({r["fn"] for r in rows}),
    }


def fine_counts(document: dict[str, Any]) -> dict[str, Any]:
    rows = document["rows"]

    def tally(fn: str, key=lambda r: r["outcome"]) -> dict[str, int]:  # noqa: ANN001
        values: dict[str, int] = {}
        for r in rows:
            if r["fn"] == fn:
                values[str(key(r))] = values.get(str(key(r)), 0) + 1
        return values

    acquire = [r for r in rows if r["fn"] == "LocalFlockLockService.acquire_many"]
    return {
        "can_start": tally("Engine._can_start_stage"),
        "passes": tally("Engine._start_ready_pass", key=lambda r: f"{r['label']}:{r['outcome']}"),
        "start_ready_stages": tally("Engine._start_ready_stages", key=lambda r: r["label"]),
        "names_yielded": sum(r["steps"] for r in rows if r["fn"] == "Engine._stage_names_as_added"),
        "ensure_fingerprint": len([r for r in rows if r["fn"] == "StageRegistry.ensure_fingerprint"]),
        "fingerprint_computed": len([r for r in rows if r["fn"] == "until_current"]),
        "stage_records": tally("stage_records"),
        "prepare_carry": tally("prepare_worker_info"),
        "hash_file_by_phase": tally("hash_file", key=lambda r: r["phase"]),
        "content_reads_by_phase": tally("_hash_contents", key=lambda r: r["phase"]),
        "lock_reads": tally("StageLock.read", key=lambda r: f"{r['phase']}:{r['outcome']}"),
        "acquire": tally("LocalFlockLockService.acquire_many", key=lambda r: r["label"]),
        "acquire_wall_ms": {label: sum(r["wall_ns"] for r in acquire if r["label"] == label) / MS for label in {r["label"] for r in acquire}},
        "make_state_dir": len([r for r in rows if r["fn"] == "make_state_dir"]),
        "generation": tally("can_skip_via_generation"),
        "decide": tally("decide"),
        "hops": tally("run_sync", key=lambda r: r["label"]),
    }


def oracle(project: str, variant: str, found: dict[str, Any]) -> list[str]:
    """Mismatches against the scenario's expected workload."""
    problems = []
    settle, checks, submits = found["settle"], found["skip_checks"], found["submits"]
    stages = [s for s, _ in (settle if variant == "head" else checks)]
    if len(set(stages)) != len(stages) or len(stages) != 100:
        problems.append(f"{len(stages)} decisions over {len(set(stages))} stages")
    if project == "diamond-100":
        if variant == "head" and any(o != "skip:free" for _, o in settle):
            problems.append(f"head settle outcomes {sorted({o for _, o in settle})}")
        if variant == "base" and any(o != "True" for _, o in checks):
            problems.append(f"base skip checks {sorted({o for _, o in checks})}")
        if submits:
            problems.append(f"submits {submits}")
    if project == "fan-100":
        if len(submits) != 1 or not str(submits[0]).endswith("s00001"):
            problems.append(f"submits {submits}")
        if variant == "head":
            ran = [s for s, o in settle if str(o).startswith("run")]
            if len(ran) != 1 or not str(ran[0]).endswith("s00001"):
                problems.append(f"head settle ran {ran}")
        else:
            missed = [s for s, o in checks if o != "True"]
            if len(missed) != 1 or not str(missed[0]).endswith("s00001"):
                problems.append(f"base skip check misses {missed}")
    return problems


def boot(pairs: list[tuple[float, ...]], stat, level: float = 0.90) -> tuple[float, float]:  # noqa: ANN001
    """Percentile interval of ``stat`` over pairs resampled together (reps are the unit)."""
    rng = random.Random(SEED)
    n = len(pairs)
    draws = []
    for _ in range(BOOT):
        value = stat([pairs[rng.randrange(n)] for _ in range(n)])
        if value is not None and math.isfinite(value):
            draws.append(value)
    if not draws:
        return (math.nan, math.nan)
    draws.sort()
    return draws[int((1 - level) / 2 * len(draws))], draws[int((1 + level) / 2 * len(draws)) - 1]


def summary(values: list[float], stat=statistics.median) -> dict[str, Any]:  # noqa: ANN001
    if not values:
        return {"n": 0}
    pairs = [(v,) for v in values]
    lo, hi = boot(pairs, lambda sample: stat([s[0] for s in sample])) if len(values) > 1 else (values[0], values[0])
    return {"n": len(values), "estimate": stat(values), "ci90": [lo, hi], "half_width": (hi - lo) / 2}


def share(pairs: list[tuple[float, float]], statistic: str) -> dict[str, Any]:
    """The share of the window's paired CPU difference one bucket's paired difference makes."""
    if not pairs:
        return {"n": 0}

    def ratio(sample: list[tuple[float, ...]]) -> float | None:
        if statistic == "ratio of sums":
            den = sum(s[1] for s in sample)
            return None if den == 0 else sum(s[0] for s in sample) / den
        den = statistics.median([s[1] for s in sample])
        return None if den == 0 else statistics.median([s[0] for s in sample]) / den

    def window(sample: list[tuple[float, ...]]) -> float:
        values = [s[1] for s in sample]
        return statistics.fmean(values) if statistic == "ratio of sums" else statistics.median(values)

    estimate = ratio(pairs)
    lo, hi = boot(pairs, ratio) if len(pairs) > 1 else (estimate, estimate)
    w_lo, w_hi = boot(pairs, window) if len(pairs) > 1 else (window(pairs), window(pairs))
    return {"n": len(pairs), "estimate": estimate, "ci90": [lo, hi], "window_estimate": window(pairs), "window_ci90": [w_lo, w_hi]}


def bucket_rule(result: dict[str, Any]) -> str:
    if result.get("n", 0) == 0 or result["estimate"] is None:
        return "no data"
    lo, hi = result["ci90"]
    if lo >= 0.5:
        return "accounts"
    if hi < 0.25:
        return "falsified"
    return "inconclusive"


def rule(scan: dict[str, Any], pd: dict[str, Any]) -> str:
    """The registered decision rule on one branch: limit unless the window's paired CPU excess
    has a 90% interval above zero; then each bucket's share on its own."""
    if scan.get("n", 0) == 0:
        return "no data"
    if not scan["window_ci90"][0] > 0:
        return "limit: no head run-window CPU excess"
    return f"scan {bucket_rule(scan)}; preparation and decision {bucket_rule(pd)}"


def analyse_main(out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path) -> int:
    expected = load_targets(hook_path)
    steps_path = out / "steps.jsonl"
    steps = [json.loads(line) for line in steps_path.read_text().splitlines() if line.strip()] if steps_path.exists() else []
    result: dict[str, Any] = {"rows": len(steps), "planned_rows": 0}
    present = {(s["project"], s["kind"], s["rep"], s["variant"]): s for s in steps}
    failed_checks: list[str] = []
    exclusions: dict[str, list[str]] = {}
    commands: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    counts: dict[str, int] = {}
    for project, spec in SCENARIOS.items():
        planned_history = [(project, kind, rep, v) for kind in spec["history"] for rep in range(REPS) for v in ("base", "head")]
        result["planned_rows"] += len(planned_history) + 2 * REPS
        missing_history = [k for k in planned_history if k not in present]
        bad_history = [k for k in planned_history if k in present and (present[k]["exit_code"] or present[k]["leftover_procs"])]
        if missing_history or bad_history:
            failed_checks.append(f"M5 {project}: history commands missing {len(missing_history)}, failed {len(bad_history)}")
        for rep in range(REPS):
            level = level_for(rep)
            for variant in ("base", "head"):
                key = (project, variant, rep, level)
                step = present.get((project, spec["measured"], rep, variant))
                entry: dict[str, Any] = {"step": step, "excluded": False}
                reasons = []
                if step is None:
                    reasons.append("E0 missing")
                else:
                    counts[f"{project}/{level}/exit={step['exit_code']}/leftover={step['leftover_procs']}"] = counts.get(f"{project}/{level}/exit={step['exit_code']}/leftover={step['leftover_procs']}", 0) + 1
                    if step["exit_code"] != 0 or step["leftover_procs"]:
                        reasons.append("E1 exit or leftover")
                    if (step["ran"], step["cached"]) != spec["summary"]:
                        reasons.append(f"E3 summary {step['ran']}/{step['cached']}")
                    if level != "plain":
                        reasons += instrumented(out, step, entry, expected)
                if reasons:
                    exclusions[str(key)] = reasons
                    entry["excluded"] = True
                commands[key] = entry
    result["row_counts"] = counts
    result["exclusions"] = exclusions
    for project in SCENARIOS:
        for level, variant in itertools.product(("coarse", "fine"), ("base", "head")):
            n = sum(1 for k, e in commands.items() if k[0] == project and k[3] == level and k[1] == variant and e["excluded"])
            if n > 2:
                failed_checks.append(f"M4 {project}/{level}/{variant}: {n} of 12 instrumented commands excluded or missing")

    def paired(project: str, level: str, field, keep=lambda rep: True) -> list[tuple[int, float, float]]:  # noqa: ANN001
        out_pairs = []
        for rep in range(REPS):
            if level_for(rep) != level or not keep(rep):
                continue
            a, b = (commands.get((project, v, rep, level)) for v in ("base", "head"))
            if a is None or b is None or a["excluded"] or b["excluded"]:
                continue
            va, vb = field(a), field(b)
            if va is None or vb is None:
                continue
            out_pairs.append((rep, va, vb))
        return out_pairs

    def diffs(pairs: list[tuple[int, float, float]]) -> list[float]:
        return [vb - va for _, va, vb in pairs]

    def scan_of(entry: dict[str, Any], with_state: bool) -> float:
        book = entry["ledger"]
        return book["loop_phase_ms"].get("scan", 0.0) + (book["state_in_scan_ms"] if with_state else 0.0)

    def pd_of(entry: dict[str, Any], decide_only: bool) -> float:
        phases = entry["ledger"]["phase_ms"]
        return phases.get("prep", 0.0) + phases.get("decide", 0.0) + (0.0 if decide_only else phases.get("settle-task", 0.0))

    def window_of(entry: dict[str, Any], remove_self: bool) -> float:
        book = entry["ledger"]
        total = book["window_thread_ms"]["loop"] + book["window_thread_ms"]["worker"]
        return total - (book["window_self_ms"]["loop"] + book["window_self_ms"]["worker"] if remove_self else 0.0)

    branches = []
    primary: dict[str, Any] = {}
    for project in SCENARIOS:
        for statistic, reps, level, self_rule, decision, scan_def in itertools.product(
            ("ratio of sums", "ratio of medians"), ("all", "without the first pair"), ("coarse", "fine"),
            ("kept", "removed"), ("decide + settle-task", "decide only"), ("pass bodies", "pass bodies + nested state"),
        ):
            keep = (lambda rep: True) if reps == "all" else (lambda rep: rep not in (0, 1))
            w = paired(project, level, lambda e: window_of(e, self_rule == "removed"), keep)
            s = paired(project, level, lambda e: scan_of(e, scan_def != "pass bodies"), keep)
            p = paired(project, level, lambda e: pd_of(e, decision == "decide only"), keep)
            by_rep_w = {rep: vb - va for rep, va, vb in w}
            scan_pairs = [(vb - va, by_rep_w[rep]) for rep, va, vb in s if rep in by_rep_w]
            pd_pairs = [(vb - va, by_rep_w[rep]) for rep, va, vb in p if rep in by_rep_w]
            scan = share(scan_pairs, statistic)
            pd = share(pd_pairs, statistic)
            row = {
                "project": project, "statistic": statistic, "reps": reps, "level": level,
                "collector self": self_rule, "decision": decision, "scan": scan_def,
                "scan_share": scan, "prep_decision_share": pd,
                "d_scan_ms": summary(diffs(s)), "d_prep_decision_ms": summary(diffs(p)), "d_window_ms": summary(diffs(w)),
                "rule": rule(scan, pd),
            }
            branches.append(row)
            if (statistic, reps, level, self_rule, decision, scan_def) == (
                "ratio of sums", "all", "coarse", "kept", "decide + settle-task", "pass bodies"
            ):
                primary[project] = row
    result["primary"] = primary
    result["branches"] = branches
    robustness = {}
    for project, row in primary.items():
        coarse = [b for b in branches if b["project"] == project and b["level"] == "coarse"]
        same = sum(b["rule"] == row["rule"] for b in coarse)
        robustness[project] = {"coarse branches": len(coarse), "same rule as primary": same,
                               "robust": same == len(coarse)}
    result["robustness"] = robustness
    censored = {}
    for project in SCENARIOS:
        planned = [rep for rep in range(REPS) if level_for(rep) == "coarse"]
        complete = {rep for rep, *_ in paired(project, "coarse", lambda e: window_of(e, False))}
        k = len([rep for rep in planned if rep not in complete])
        censored[project] = {"coarse pairs planned": len(planned), "excluded or missing": k,
                             "bounds": "none: CPU differences have no admissible bound" if k else "all pairs observed"}
    result["censoring"] = censored

    measures: dict[str, Any] = {
        "process_ms": lambda e: e["ledger"]["process_ms"],
        "process_window_ms": lambda e: e["ledger"]["process_window_ms"],
        "pre_run_ms": lambda e: e["ledger"]["pre_run_ms"],
        "post_run_ms": lambda e: e["ledger"]["post_run_ms"],
        "children_ms": lambda e: e["ledger"]["children_ms"],
        "harness_cpu_ms": lambda e: e["ledger"]["harness_cpu_ms"],
        "harness_wall_ms": lambda e: e["ledger"]["harness_wall_ms"],
        "loop_unattributed_ms": lambda e: e["ledger"]["unattributed_ms"]["loop"],
        "worker_unattributed_ms": lambda e: e["ledger"]["unattributed_ms"]["worker"],
        "window_self_ms": lambda e: e["ledger"]["window_self_ms"]["loop"] + e["ledger"]["window_self_ms"]["worker"],
        "loop_off_cpu_in_steps_ms": lambda e: e["ledger"]["loop_off_cpu_in_steps_ms"],
    }
    with_ledger = [e for e in commands.values() if "ledger" in e]
    for phase in sorted({p for e in with_ledger for p in e["ledger"]["phase_ms"]}):
        measures[f"phase:{phase}"] = lambda e, p=phase: e["ledger"]["phase_ms"].get(p, 0.0)
    for sub in sorted({s for e in with_ledger for s in e["ledger"]["decision_sub_ms"]}):
        measures[f"decision:{sub}"] = lambda e, s=sub: e["ledger"]["decision_sub_ms"].get(s, 0.0)
    result["paired_measures"] = {
        f"{project}/{level}/{name}": summary(diffs(paired(project, level, field)))
        for project in SCENARIOS for level in ("coarse", "fine") for name, field in measures.items()
    }

    def tl(name: str):  # noqa: ANN202
        return lambda e: (e["ledger"]["timeline"] or {}).get(name) if not (e["ledger"]["timeline"] or {}).get("incomplete", True) else None

    fan = {name: summary(diffs(paired("fan-100", "coarse", tl(name))))
           for name in ("t_submit_ms", "admission_ms", "decision_wall_ms", "path_ms", "pool_start_wall_ms",
                        "execution_ms", "tail_ms", "collected_ms", "span_ms")}

    def wall_rule(segment: dict[str, Any]) -> str:
        span = fan["span_ms"]
        if span.get("n", 0) == 0 or segment.get("n", 0) == 0:
            return "no data"
        if not span["ci90"][0] > 0:
            return "limit: no head in-process span excess"
        if segment["ci90"][0] > 0 and segment["estimate"] >= 0.5 * span["estimate"]:
            return "delays"
        return "not shown"

    fan["rule_submission"] = wall_rule(fan["path_ms"])
    fan["rule_completion"] = wall_rule(fan["tail_ms"])
    result["fan_edit_timeline"] = fan
    result["plain_paired_ms"] = {
        f"{project}/{field}": summary(diffs(paired(project, "plain", lambda e, f=field: e["step"][f] * 1000)))
        for project in SCENARIOS for field in ("cpu_s", "wall_s")
    }
    overhead = {}
    for project, variant, level, field in itertools.product(SCENARIOS, ("base", "head"), ("coarse", "fine"), ("cpu_s", "wall_s")):
        def values(lv: str) -> list[float]:
            return [e["step"][field] * 1000 for k, e in commands.items()
                    if k[0] == project and k[1] == variant and k[3] == lv and not e["excluded"]]
        inst, plain = values(level), values("plain")
        if inst and plain:
            overhead[f"{project}/{variant}/{level}/{field}"] = {
                "instrumented_median": statistics.median(inst), "plain_median": statistics.median(plain),
                "difference": statistics.median(inst) - statistics.median(plain), "n": [len(inst), len(plain)],
            }
    result["collector_overhead_ms"] = overhead
    result["fine_counts"] = {str(k): e["fine"] for k, e in commands.items() if "fine" in e}
    result["outcomes"] = {str(k): e["outcomes"] for k, e in commands.items() if "outcomes" in e}
    result["ledgers"] = {str(k): e["ledger"] for k, e in commands.items() if "ledger" in e}
    result["method_checks_failed"] = failed_checks
    result_path.write_text(json.dumps(result, indent=1, default=str))
    lines = []
    if failed_checks:
        lines.append("METHOD INVALID: the record claims nothing about attribution. " + "; ".join(failed_checks))
    lines += [f"rows {len(steps)} of {result['planned_rows']} planned", f"exclusions {len(exclusions)}"]
    for project, row in primary.items():
        lines.append(f"PRIMARY {project}: scan share {row['scan_share']} prep+decision share {row['prep_decision_share']} -> {row['rule']} (robust {robustness[project]})")
    lines.append(f"fan edit timeline: {json.dumps(fan, default=str)}")
    result_path.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 2 if failed_checks else 0


def instrumented(out: pathlib.Path, step: dict[str, Any], entry: dict[str, Any], expected: dict[str, set[str]]) -> list[str]:
    """The record checks of one instrumented command; fills its ledger, outcomes and counts."""
    if len(step["records"]) != 1:
        return [f"E2 records {len(step['records'])}"]
    document = read_record(out / step["record_dir"] / step["records"][0])
    if document is None:
        return ["E2 unreadable record"]
    reasons = []
    found = outcomes(document)
    problems = oracle(step["project"], step["variant"], found)
    if problems:
        reasons.append(f"E4 {problems}")
    want = expected[f"{step['variant']}/{step['level']}"]
    got = set(document["installed"])
    if got != want:
        reasons.append(f"E5 installed missing {sorted(want - got)} extra {sorted(got - want)}")
    ids = [r["id"] for r in document["rows"]]
    if len(set(ids)) != len(ids) or any(r["end"] <= r["id"] for r in document["rows"]):
        reasons.append("E6 record ids")
    if document["open_calls"]:
        reasons.append(f"E6 open calls {document['open_calls'][:5]}")
    book = ledger(document, step)
    if book["windows"] < 1:
        reasons.append("E6 no run window")
    if book["unreadable_clocks"]:
        reasons.append(f"E7 {book['unreadable_clocks']} thread clocks unreadable")
    for where in ("loop", "worker"):
        if book["attributed_ms"][where] + book["window_self_ms"][where] > book["window_thread_ms"][where] * 1.05 + 1:
            reasons.append(f"E7 {where} attributed beyond its threads' CPU")
    entry["ledger"] = book
    entry["outcomes"] = found
    if step["level"] == "fine":
        entry["fine"] = fine_counts(document)
    return reasons


def analyse_control(out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path) -> int:
    """The real-code control's checks on chain-10 (see the method's M2)."""
    expected = load_targets(hook_path)
    steps_path = out / "steps.jsonl"
    steps = [json.loads(line) for line in steps_path.read_text().splitlines() if line.strip()] if steps_path.exists() else []
    checks = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    planned = {(v, k, r, lv) for v in ("base", "head") for k, r, lv in (("cold", 0, "plain"), ("warm", 0, "fine"), ("touch", 1, "fine"), ("warm", 2, "coarse"))}
    got = [(s["variant"], s["kind"], s["rep"], s["level"]) for s in steps]
    check("exactly the 8 planned rows", sorted(got) == sorted(planned), got)
    check("every command exits 0", bool(steps) and all(s["exit_code"] == 0 for s in steps), [s["exit_code"] for s in steps])
    need = {
        "head": {"Engine._start_ready_pass", "Engine._settle_and_dispatch", "settle_stage", "_Settle._locked", "_Settle._decide", "LocalFlockLockService.acquire_many", "run_sync", "prepare_worker_info"},
        "base": {"Engine._start_ready_stages", "Engine._try_skip_in_coordinator", "LocalFlockLockService.acquire_many", "run_sync"},
    }
    for step in steps:
        if step["level"] == "plain":
            continue
        tag = f"{step['variant']}/{step['kind']}-{step['rep']}/{step['level']}"
        check(f"{tag} one record", len(step["records"]) == 1, step["records"])
        if len(step["records"]) != 1:
            continue
        document = read_record(out / step["record_dir"] / step["records"][0])
        check(f"{tag} record readable", document is not None)
        if document is None:
            continue
        found = outcomes(document)
        installed = set(document["installed"])
        want = expected[f"{step['variant']}/{step['level']}"]
        check(f"{tag} installed set", installed == want, sorted(want ^ installed))
        rows = document["rows"]
        check(f"{tag} every record ended", all(r["end"] > r["id"] for r in rows))
        check(f"{tag} ids unique", len({r["id"] for r in rows}) == len(rows))
        check(f"{tag} no open call", not document["open_calls"], document["open_calls"][:5])
        check(f"{tag} key functions recorded", need[step["variant"]] <= set(found["functions"]), sorted(need[step["variant"]] - set(found["functions"])))
        book = ledger(document, step)
        check(f"{tag} a run window", book["windows"] >= 1, book["windows"])
        check(f"{tag} thread clocks readable", book["unreadable_clocks"] == 0, book["unreadable_clocks"])
        for where in ("loop", "worker"):
            check(f"{tag} {where} ledger bound",
                  book["attributed_ms"][where] + book["window_self_ms"][where] <= book["window_thread_ms"][where] * 1.05 + 1,
                  [book["attributed_ms"][where], book["window_self_ms"][where], book["window_thread_ms"][where]])
        check(f"{tag} scan CPU recorded", book["loop_phase_ms"].get("scan", 0) > 0, book["loop_phase_ms"])
        if step["kind"] == "warm":
            if step["variant"] == "head":
                check(f"{tag} ten settles skip", [o for _, o in found["settle"]] == ["skip:free"] * 10, found["settle"])
                check(f"{tag} ten prepares", found["prepare"] == 10, found["prepare"])
            else:
                check(f"{tag} ten skip checks skip", [o for _, o in found["skip_checks"]] == ["True"] * 10, found["skip_checks"])
            check(f"{tag} no submit", not found["submits"], found["submits"])
        if step["kind"] == "touch":
            check(f"{tag} ten submits", len(found["submits"]) == 10, found["submits"])
            check(f"{tag} ten futures done", len(document["future_done"]) == 10, len(document["future_done"]))
            if step["variant"] == "head":
                check(f"{tag} ten settles run", [o for _, o in found["settle"]] == ["run:held"] * 10, found["settle"])
            else:
                check(f"{tag} ten skip checks miss", [o for _, o in found["skip_checks"]] == ["False"] * 10, found["skip_checks"])
            check(f"{tag} decision CPU on a worker thread",
                  sum(v for k, v in book["worker_phase_ms"].items() if k in DECISION_PHASES) > 0, book["worker_phase_ms"])
        if step["level"] == "fine":
            counts = fine_counts(document)
            check(f"{tag} readiness checks recorded", sum(counts["can_start"].values()) >= 10, counts["can_start"])
            if step["variant"] == "head":
                check(f"{tag} hashes recorded", sum(counts["hash_file_by_phase"].values()) > 0, counts["hash_file_by_phase"])
    passed = all(c["pass"] for c in checks)
    result_path.write_text(json.dumps({"passed": passed, "checks": checks}, indent=1, default=str))
    for c in checks:
        print(("PASS" if c["pass"] else "FAIL"), c["check"], "" if c["pass"] else c["detail"])
    return 0 if passed else 30


if __name__ == "__main__":
    mode, out_dir, result = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    hook = pathlib.Path(__file__).with_name("diag6_hook.py")
    sys.exit((analyse_main if mode == "main" else analyse_control)(out_dir, result, hook))
