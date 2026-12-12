"""Analysis of the diag6 coordinator attribution diagnostic, as its method registers it.

Usage: diag6_analyze.py control|main <out dir> <result json>

``control`` checks the real-code control's records (exit 0 when every check passes, 30 when one
fails). ``main`` checks every instrumented command, computes each command's CPU ledger, pairs the
variants by repetition and writes every registered measure, branch and check to ``<result json>``
and a readable copy beside it (``.txt``). Exit 0 when the registered method checks pass, 2 when
one fails (the record then claims nothing).

Nothing here chooses a measure, a branch or a threshold by its result: each is fixed below.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import pathlib
import random
import statistics
import sys

MS = 1e6
BOOT = 10_000
SEED = 1809
LEVEL_PRIMARY = "coarse"

# Wrap targets each variant must have installed, by level (diag6_hook.TARGETS)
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


def load_targets(hook_path: pathlib.Path) -> dict[str, set[str]]:
    """Each (variant, level)'s expected installed set, read from the hook's own table. Importing
    the hook installs nothing: it activates only in a ``pivot`` process with ``DIAG6_OUT`` set."""
    spec = importlib.util.spec_from_file_location("diag6_hook_table", hook_path)
    module = importlib.util.module_from_spec(spec)  # pyright: ignore[reportArgumentType]
    spec.loader.exec_module(module)  # pyright: ignore[reportOptionalMemberAccess]
    targets = module.TARGETS
    expected: dict[str, set[str]] = {}
    for variant, level in itertools.product(("base", "head"), ("coarse", "fine")):
        names = {
            f"{module}:{qualname}"
            for module, qualname, _, _, target_level in targets  # pyright: ignore
            if level == "fine" or target_level == "coarse"
        }
        names -= BASE_ONLY if variant == "head" else HEAD_ONLY
        expected[f"{variant}/{level}"] = names
    return expected


def read_record(path: pathlib.Path) -> dict[str, object]:
    document = json.loads(path.read_text())
    fields = document["fields"]
    document["rows"] = [dict(zip(fields, row, strict=True)) for row in document["records"]]
    return document


def run_windows(document: dict[str, object]) -> list[tuple[dict, dict]]:
    snaps = document["snapshots"]
    starts = [s for s in snaps if s["at"] == "run-start"]  # pyright: ignore
    ends = [s for s in snaps if s["at"] == "run-end"]  # pyright: ignore
    return list(zip(starts, ends, strict=False))


def thread_window_cpu(start: dict, end: dict) -> dict[int, tuple[str, int]]:
    """Each thread's CPU inside one run window, by ident: alive at the end (its clock), or ended
    inside the window (its ledger entry), minus its CPU at the start (0 when born inside)."""
    at_start = {t["ident"]: t["cpu_ns"] or 0 for t in start["threads"]}
    out: dict[int, tuple[str, int]] = {}
    for thread in end["threads"]:
        if thread["cpu_ns"] is None:
            continue
        out[thread["ident"]] = (thread["name"], thread["cpu_ns"] - at_start.get(thread["ident"], 0))
    started_exits = {e["ident"] for e in start["exited"]}
    for exited in end["exited"]:
        if exited["ident"] in started_exits or exited["ident"] in out:
            continue
        if exited["perf_ns"] >= start["perf_ns"]:
            out[exited["ident"]] = (exited["name"], exited["cpu_ns"] - at_start.get(exited["ident"], 0))
    return out


def ledger(document: dict[str, object], step: dict[str, object]) -> dict[str, object]:
    """One instrumented command's CPU ledger and timeline, in ms."""
    rows = document["rows"]  # pyright: ignore
    windows = run_windows(document)
    orchestrate = [r for r in rows if r["fn"] == "Engine._orchestrate_execution"]
    loop_tid = orchestrate[0]["tid"] if orchestrate else None
    cpu = {"loop": {}, "worker": {}}
    window_threads = {"loop": 0, "worker": 0}
    process_window = 0.0
    attributed = {"loop": 0, "worker": 0}
    in_window = []
    for start, end in windows:
        process_window += end["process_cpu_s"] - start["process_cpu_s"]
        for ident, (_, ns) in thread_window_cpu(start, end).items():
            window_threads["loop" if ident == loop_tid else "worker"] += ns
        in_window += [r for r in rows if start["perf_ns"] <= r["t0_ns"] <= end["perf_ns"]]
    sub: dict[str, int] = {}
    for row in in_window:
        where = "loop" if row["tid"] == loop_tid else "worker"
        phase = row["phase"] or "unlabelled"
        cpu[where][phase] = cpu[where].get(phase, 0) + row["cpu_excl_ns"]
        attributed[where] += row["cpu_excl_ns"]
        if phase in DECISION_PHASES:
            key = f"{where}:{row['label'] or row['fn']}"
            sub[key] = sub.get(key, 0) + row["cpu_excl_ns"]
    totals = {phase: (cpu["loop"].get(phase, 0) + cpu["worker"].get(phase, 0)) / MS
              for phase in set(cpu["loop"]) | set(cpu["worker"])}
    snaps = {s["at"]: s for s in document["snapshots"]}  # pyright: ignore
    self_usage = document["rusage_self"]
    proc = self_usage["utime"] + self_usage["stime"]  # pyright: ignore
    pre_run = (snaps["run-start"]["process_cpu_s"] - document["hook_process_cpu_s"]) if "run-start" in snaps else None
    post_run = (snaps["exit"]["process_cpu_s"] - snaps["run-end"]["process_cpu_s"]) if "run-end" in snaps else None
    # Timeline of the stage that runs (fan-100 edit): run start, its submit, its future's end,
    # its stage_completed event, run end, exit; perf_counter ns of this process
    timeline = None
    submits = [r for r in rows if r["fn"] == "WorkerPool.submit"]
    if len(submits) == 1 and windows:
        stage = submits[0]["stage"]
        done = [d for d in document["future_done"] if d["submit_id"] == submits[0]["id"]]  # pyright: ignore
        completed = [r for r in rows if r["label"] == "emit:stage_completed" and r["stage"] == stage]
        t_start = windows[0][0]["perf_ns"]
        points = {
            "hook": document["hook_perf_ns"],
            "run_start": t_start,
            "submit": submits[0]["t0_ns"],
            "future_done": done[0]["perf_ns"] if done else None,
            "completed": completed[0]["t0_ns"] if completed else None,
            "run_end": windows[-1][1]["perf_ns"],
            "exit": document["exit_perf_ns"],
        }
        names = list(points)
        segments = {}
        for a, b in itertools.pairwise(names):
            if points[a] is not None and points[b] is not None:
                segments[f"{a}->{b}"] = (points[b] - points[a]) / MS
        before_submit = {}
        for row in in_window:
            if row["tid"] == loop_tid and row["t0_ns"] < points["submit"]:
                phase = row["phase"] or "unlabelled"
                before_submit[phase] = before_submit.get(phase, 0) + row["cpu_excl_ns"] / MS
        timeline = {"stage": stage, "segments": segments, "loop_cpu_before_submit": before_submit}
    return {
        "loop_tid": loop_tid,
        "windows": len(windows),
        "phase_ms": totals,
        "loop_phase_ms": {k: v / MS for k, v in cpu["loop"].items()},
        "worker_phase_ms": {k: v / MS for k, v in cpu["worker"].items()},
        "decision_sub_ms": {k: v / MS for k, v in sub.items()},
        "window_thread_ms": {k: v / MS for k, v in window_threads.items()},
        "attributed_ms": {k: v / MS for k, v in attributed.items()},
        "unattributed_ms": {k: (window_threads[k] - attributed[k]) / MS for k in attributed},
        "collector_self_ms": sum(document["self_ns"].values()) / MS,  # pyright: ignore
        "process_window_ms": process_window * 1000,
        "process_ms": proc * 1000,
        "pre_run_ms": None if pre_run is None else pre_run * 1000,
        "post_run_ms": None if post_run is None else post_run * 1000,
        "children_ms": (document["rusage_children"]["utime"] + document["rusage_children"]["stime"]) * 1000,  # pyright: ignore
        "harness_cpu_ms": step["cpu_s"] * 1000,  # pyright: ignore
        "harness_wall_ms": step["wall_s"] * 1000,  # pyright: ignore
        "timeline": timeline,
    }


def outcomes(document: dict[str, object]) -> dict[str, object]:
    rows = document["rows"]  # pyright: ignore
    count = lambda fn: [r for r in rows if r["fn"] == fn]  # noqa: E731
    settle = count("settle_stage")
    skip_checks = count("Engine._try_skip_in_coordinator")
    return {
        "settle": sorted((r["stage"], r["outcome"]) for r in settle),
        "skip_checks": sorted((r["stage"], r["outcome"]) for r in skip_checks),
        "submits": sorted(r["stage"] for r in count("WorkerPool.submit")),
        "prepare": len(count("prepare_worker_info")),
        "non_ok": sorted({(r["fn"], r["status"]) for r in rows if r["status"] != "ok"}),
    }


def fine_counts(document: dict[str, object]) -> dict[str, object]:
    rows = document["rows"]  # pyright: ignore
    out: dict[str, object] = {}
    def tally(fn, key=lambda r: r["outcome"]):  # noqa: ANN001, ANN202
        found = [r for r in rows if r["fn"] == fn]
        values: dict[str, int] = {}
        for r in found:
            values[str(key(r))] = values.get(str(key(r)), 0) + 1
        return values
    out["can_start"] = tally("Engine._can_start_stage")
    out["passes"] = tally("Engine._start_ready_pass")
    out["start_ready_stages"] = len([r for r in rows if r["fn"] == "Engine._start_ready_stages"])
    out["names_yielded"] = sum(r["steps"] for r in rows if r["fn"] == "Engine._stage_names_as_added")
    out["ensure_fingerprint"] = len([r for r in rows if r["fn"] == "StageRegistry.ensure_fingerprint"])
    out["fingerprint_computed"] = len([r for r in rows if r["fn"] == "until_current"])
    out["stage_records"] = tally("stage_records")
    out["prepare_carry"] = tally("prepare_worker_info")
    out["hash_file_by_phase"] = tally("hash_file", key=lambda r: r["phase"])
    out["content_reads_by_phase"] = tally("_hash_contents", key=lambda r: r["phase"])
    out["lock_reads"] = tally("StageLock.read", key=lambda r: f"{r['phase']}:{r['outcome']}")
    out["acquire"] = tally("LocalFlockLockService.acquire_many", key=lambda r: r["label"])
    out["acquire_wall_ms"] = {
        label: sum(r["wall_ns"] for r in rows if r["fn"] == "LocalFlockLockService.acquire_many" and r["label"] == label) / MS
        for label in {r["label"] for r in rows if r["fn"] == "LocalFlockLockService.acquire_many"}
    }
    out["make_state_dir"] = len([r for r in rows if r["fn"] == "make_state_dir"])
    out["generation"] = tally("can_skip_via_generation")
    out["decide"] = tally("decide")
    out["hops"] = tally("run_sync", key=lambda r: r["label"])
    return out


def oracle(project: str, variant: str, found: dict[str, object]) -> list[str]:
    """Mismatches against the scenario's expected workload."""
    problems = []
    settle, checks, submits = found["settle"], found["skip_checks"], found["submits"]
    if project == "diamond-100":
        if variant == "head":
            if len(settle) != 100 or any(o != "skip:free" for _, o in settle):
                problems.append(f"head settle outcomes {sorted({o for _, o in settle})} x{len(settle)}")
        elif len(checks) != 100 or any(o is not True for _, o in checks):
            problems.append(f"base skip checks {sorted({str(o) for _, o in checks})} x{len(checks)}")
        if submits:
            problems.append(f"submits {submits}")
    if project == "fan-100":
        if len(submits) != 1 or not str(submits[0]).endswith("s00001"):
            problems.append(f"submits {submits}")
        if variant == "head":
            ran = [s for s, o in settle if str(o).startswith("run")]
            if len(settle) != 100 or len(ran) != 1 or not str(ran[0]).endswith("s00001"):
                problems.append(f"head settle ran {ran} of {len(settle)}")
        else:
            not_skipped = [s for s, o in checks if o is not True]
            if len(checks) != 100 or len(not_skipped) != 1 or not str(not_skipped[0]).endswith("s00001"):
                problems.append(f"base skip check misses {not_skipped} of {len(checks)}")
    return problems


def boot_ci(values: list[float], stat, level: float = 0.90) -> tuple[float, float]:  # noqa: ANN001
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(BOOT))
    lo = draws[int((1 - level) / 2 * BOOT)]
    hi = draws[int((1 + level) / 2 * BOOT) - 1]
    return lo, hi


def summary(values: list[float], stat) -> dict[str, object]:  # noqa: ANN001
    if not values:
        return {"n": 0}
    lo, hi = boot_ci(values, stat) if len(values) > 1 else (values[0], values[0])
    return {"n": len(values), "estimate": stat(values), "ci90": [lo, hi]}


def rule(d_scan: dict, d_pd: dict, d_window: dict) -> str:
    """The registered decision rule on one branch's paired summaries."""
    if d_window.get("n", 0) == 0 or d_scan.get("n", 0) == 0:
        return "no data"
    window = d_window["estimate"]
    if window <= 0:
        return "limit: no head run-window CPU excess"
    if d_scan["ci90"][0] >= 0.5 * window:
        return "scan accounts"
    if d_scan["ci90"][1] < 0.25 * window:
        if d_pd["ci90"][0] >= 0.5 * window:
            return "scan falsified; preparation and decision account"
        return "scan falsified; preparation and decision not shown to account"
    return "scan inconclusive"


def analyse_main(out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path) -> int:
    expected = load_targets(hook_path)
    steps = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    result: dict[str, object] = {"rows": len(steps)}
    status_counts: dict[str, int] = {}
    for step in steps:
        key = f"{step['project']}/{step['kind']}/{step['level']}/exit={step['exit_code']}/leftover={step['leftover_procs']}"
        status_counts[key] = status_counts.get(key, 0) + 1
    result["row_counts"] = status_counts
    expected_summary = {("diamond-100", "warm"): (0, 100), ("fan-100", "edit"): (1, 99)}
    commands: dict[tuple[str, str, int, str], dict[str, object]] = {}
    exclusions: dict[str, list[str]] = {}
    failed_checks: list[str] = []
    for step in steps:
        scenario = (step["project"], step["kind"])
        if scenario not in expected_summary:
            continue
        key = (step["project"], step["variant"], step["rep"], step["level"])
        reasons = []
        if step["exit_code"] != 0 or step["leftover_procs"]:
            reasons.append("E1 exit or leftover")
        if (step["ran"], step["cached"]) != expected_summary[scenario]:
            reasons.append(f"E3 summary {step['ran']}/{step['cached']}")
        entry: dict[str, object] = {"step": step}
        if step["level"] != "plain":
            if len(step["records"]) != 1:
                reasons.append(f"E2 records {len(step['records'])}")
            else:
                document = read_record(out / step["record_dir"] / step["records"][0])
                found = outcomes(document)
                problems = oracle(step["project"], step["variant"], found)
                if problems:
                    reasons.append(f"E4 {problems}")
                want = expected[f"{step['variant']}/{step['level']}"]
                got = set(document["installed"])  # pyright: ignore
                if got != want:
                    reasons.append(f"E5 installed missing {sorted(want - got)} extra {sorted(got - want)}")
                ids = [r["id"] for r in document["rows"]]  # pyright: ignore
                if len(set(ids)) != len(ids) or any(r["end"] <= r["id"] for r in document["rows"]):  # pyright: ignore
                    reasons.append("E6 record ids")
                book = ledger(document, step)
                if book["windows"] < 1:
                    reasons.append(f"E6 run windows {book['windows']}")
                for where in ("loop", "worker"):
                    if book["attributed_ms"][where] > book["window_thread_ms"][where] * 1.05 + 1:
                        reasons.append(f"E7 {where} attributed beyond its threads' CPU")
                entry["ledger"] = book
                entry["outcomes"] = found
                if step["level"] == "fine":
                    entry["fine"] = fine_counts(document)
        if reasons:
            exclusions[f"{key}"] = reasons
        entry["excluded"] = bool(reasons)
        commands[key] = entry
    result["exclusions"] = exclusions

    # Method check M1: per scenario, level and variant, at most 2 of 12 instrumented commands excluded
    per_cell: dict[str, int] = {}
    for (project, variant, rep, level), entry in commands.items():
        if level != "plain" and entry["excluded"]:
            cell = f"{project}/{level}/{variant}"
            per_cell[cell] = per_cell.get(cell, 0) + 1
    for cell, n in per_cell.items():
        if n > 2:
            failed_checks.append(f"M1 {cell}: {n} of 12 instrumented commands excluded")

    def paired(project: str, level: str, field, reps_filter=lambda r: True) -> list[float]:  # noqa: ANN001
        values = []
        reps = sorted({k[2] for k in commands if k[0] == project and k[3] == level})
        for rep in reps:
            if not reps_filter(rep):
                continue
            pair = [commands.get((project, v, rep, level)) for v in ("base", "head")]
            if any(p is None or p["excluded"] for p in pair):
                continue
            a, b = (field(p) for p in pair)  # pyright: ignore
            if a is None or b is None:
                continue
            values.append(b - a)
        return values

    def scan_of(entry, with_state=False):  # noqa: ANN001, ANN202
        loop = entry["ledger"]["loop_phase_ms"]
        return loop.get("scan", 0.0) + (loop.get("state", 0.0) if with_state else 0.0)

    def pd_of(entry, decide_only=False):  # noqa: ANN001, ANN202
        phases = entry["ledger"]["phase_ms"]
        decision = phases.get("decide", 0.0) + (0.0 if decide_only else phases.get("settle-task", 0.0))
        return phases.get("prep", 0.0) + decision

    def window_of(entry, remove_self=False):  # noqa: ANN001, ANN202
        book = entry["ledger"]
        threads = book["window_thread_ms"]["loop"] + book["window_thread_ms"]["worker"]
        return threads - (book["collector_self_ms"] if remove_self else 0.0)

    stats = {"median": statistics.median, "mean": statistics.fmean}
    branches = []
    primary = {}
    for project in ("diamond-100", "fan-100"):
        for stat_name, rep_set, level, self_rule, decide_rule, state_rule in itertools.product(
            ("median", "mean"), ("all", "no-rep-0"), ("coarse", "fine"), ("raw", "self-removed"),
            ("decide+settle-task", "decide-only"), ("scan", "scan+state"),
        ):
            stat = stats[stat_name]
            keep = (lambda r: True) if rep_set == "all" else (lambda r: r not in (0, 1))
            d_scan = summary(paired(project, level, lambda e: scan_of(e, state_rule == "scan+state"), keep), stat)
            d_pd = summary(paired(project, level, lambda e: pd_of(e, decide_rule == "decide-only"), keep), stat)
            d_window = summary(paired(project, level, lambda e: window_of(e, self_rule == "self-removed"), keep), stat)
            row = {
                "project": project, "statistic": stat_name, "reps": rep_set, "level": level,
                "self": self_rule, "decision": decide_rule, "scan": state_rule,
                "d_scan_ms": d_scan, "d_prep_decision_ms": d_pd, "d_window_ms": d_window,
                "rule": rule(d_scan, d_pd, d_window),
            }
            branches.append(row)
            if (stat_name, rep_set, level, self_rule, decide_rule, state_rule) == (
                "median", "all", "coarse", "raw", "decide+settle-task", "scan"
            ):
                primary[project] = row
    result["primary"] = primary
    result["branches"] = branches
    for project, row in primary.items():
        same = [b for b in branches if b["project"] == project and b["level"] == "coarse"]
        result.setdefault("branch_agreement", {})[project] = {
            "coarse branches": len(same),
            "same rule as primary": sum(b["rule"] == row["rule"] for b in same),
        }

    # Every other paired measure of the primary cell (coarse, median, all reps)
    measures = {
        "process_ms": lambda e: e["ledger"]["process_ms"],
        "process_window_ms": lambda e: e["ledger"]["process_window_ms"],
        "pre_run_ms": lambda e: e["ledger"]["pre_run_ms"],
        "post_run_ms": lambda e: e["ledger"]["post_run_ms"],
        "children_ms": lambda e: e["ledger"]["children_ms"],
        "harness_cpu_ms": lambda e: e["ledger"]["harness_cpu_ms"],
        "harness_wall_ms": lambda e: e["ledger"]["harness_wall_ms"],
        "loop_unattributed_ms": lambda e: e["ledger"]["unattributed_ms"]["loop"],
        "worker_unattributed_ms": lambda e: e["ledger"]["unattributed_ms"]["worker"],
        "collector_self_ms": lambda e: e["ledger"]["collector_self_ms"],
    }
    phase_names = sorted({p for e in commands.values() if "ledger" in e for p in e["ledger"]["phase_ms"]})
    for phase in phase_names:
        measures[f"phase:{phase}"] = lambda e, p=phase: e["ledger"]["phase_ms"].get(p, 0.0)
    sub_names = sorted({s for e in commands.values() if "ledger" in e for s in e["ledger"]["decision_sub_ms"]})
    for sub in sub_names:
        measures[f"decision:{sub}"] = lambda e, s=sub: e["ledger"]["decision_sub_ms"].get(s, 0.0)
    other: dict[str, object] = {}
    for project in ("diamond-100", "fan-100"):
        for level in ("coarse", "fine"):
            for name, field in measures.items():
                other[f"{project}/{level}/{name}"] = summary(paired(project, level, field), statistics.median)
    result["paired_measures"] = other

    # The stage that runs, fan-100 edit: its timeline segments, paired, coarse
    segment_names = sorted({s for e in commands.values() if e.get("ledger") and e["ledger"]["timeline"] for s in e["ledger"]["timeline"]["segments"]})
    timeline = {}
    for name in segment_names:
        values = paired("fan-100", "coarse", lambda e, n=name: (e["ledger"]["timeline"] or {}).get("segments", {}).get(n))
        timeline[name] = summary(values, statistics.median)
    wall = summary(paired("fan-100", "coarse", lambda e: e["ledger"]["harness_wall_ms"]), statistics.median)
    timeline["harness_wall_ms"] = wall
    submit = timeline.get("run_start->submit", {"n": 0})
    tail = summary(
        paired("fan-100", "coarse", lambda e: _tail((e["ledger"]["timeline"] or {}).get("segments", {}))),
        statistics.median,
    )
    timeline["future_done->run_end"] = tail

    def wall_rule(segment: dict) -> str:
        if segment.get("n", 0) == 0 or wall.get("n", 0) == 0:
            return "no data"
        if wall["estimate"] <= 0:
            return "limit: no head wall excess"
        if segment["ci90"][0] > 0 and segment["estimate"] >= 0.5 * wall["estimate"]:
            return "delays"
        return "not shown"

    timeline["rule_submission"] = wall_rule(submit)
    timeline["rule_completion"] = wall_rule(tail)
    result["fan_edit_timeline"] = timeline

    # Whole-command comparison of the plain repetitions, and the collector's overhead
    plain = {}
    for project in ("diamond-100", "fan-100"):
        for field in ("cpu_s", "wall_s"):
            plain[f"{project}/{field}"] = summary(paired(project, "plain", lambda e, f=field: e["step"][f] * 1000), statistics.median)
    result["plain_paired_ms"] = plain
    overhead = {}
    for project, variant, level, field in itertools.product(("diamond-100", "fan-100"), ("base", "head"), ("coarse", "fine"), ("cpu_s", "wall_s")):
        inst = [e["step"][field] * 1000 for k, e in commands.items() if k[0] == project and k[1] == variant and k[3] == level and not e["excluded"]]
        base = [e["step"][field] * 1000 for k, e in commands.items() if k[0] == project and k[1] == variant and k[3] == "plain" and not e["excluded"]]
        if inst and base:
            overhead[f"{project}/{variant}/{level}/{field}"] = {
                "instrumented_median": statistics.median(inst), "plain_median": statistics.median(base),
                "difference": statistics.median(inst) - statistics.median(base), "n": [len(inst), len(base)],
            }
    result["collector_overhead_ms"] = overhead
    result["fine_counts"] = {f"{k}": e["fine"] for k, e in commands.items() if "fine" in e}
    result["ledgers"] = {f"{k}": e["ledger"] for k, e in commands.items() if "ledger" in e}
    result["method_checks_failed"] = failed_checks
    result_path.write_text(json.dumps(result, indent=1, default=str))
    lines = [f"rows {len(steps)}", f"exclusions {len(exclusions)}", f"method checks failed {failed_checks}"]
    for project, row in primary.items():
        lines.append(f"PRIMARY {project}: d_scan {row['d_scan_ms']} d_pd {row['d_prep_decision_ms']} d_window {row['d_window_ms']} -> {row['rule']}")
    lines.append(f"fan edit timeline: {json.dumps(timeline, default=str)}")
    result_path.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 2 if failed_checks else 0


def _tail(segments: dict[str, float]) -> float | None:
    parts = [segments.get("future_done->completed"), segments.get("completed->run_end")]
    return None if any(p is None for p in parts) else sum(parts)  # pyright: ignore


def analyse_control(out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path) -> int:
    """The real-code control's checks on chain-10: warm caches all ten (head: ten settles, all
    skip; base: ten skip checks, all skipped); touch runs all ten through a worker (ten submits,
    ten futures done); records balanced and named; the installed sets as expected; the ledger
    no larger than its threads' CPU."""
    expected = load_targets(hook_path)
    steps = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    checks = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    check("every command exits 0", all(s["exit_code"] == 0 for s in steps), [s["exit_code"] for s in steps])
    for step in steps:
        if step["level"] == "plain":
            continue
        tag = f"{step['variant']}/{step['kind']}-{step['rep']}/{step['level']}"
        check(f"{tag} one record", len(step["records"]) == 1, step["records"])
        if len(step["records"]) != 1:
            continue
        document = read_record(out / step["record_dir"] / step["records"][0])
        found = outcomes(document)
        installed = set(document["installed"])  # pyright: ignore
        want = expected[f"{step['variant']}/{step['level']}"]
        check(f"{tag} installed set", installed == want, sorted(want ^ installed))
        rows = document["rows"]  # pyright: ignore
        check(f"{tag} every record ended", all(r["end"] > r["id"] for r in rows))
        check(f"{tag} ids unique", len({r["id"] for r in rows}) == len(rows))
        book = ledger(document, step)
        check(f"{tag} a run window", book["windows"] >= 1, book["windows"])
        for where in ("loop", "worker"):
            check(f"{tag} {where} ledger bound", book["attributed_ms"][where] <= book["window_thread_ms"][where] * 1.05 + 1,
                  [book["attributed_ms"][where], book["window_thread_ms"][where]])
        check(f"{tag} scan CPU recorded", book["loop_phase_ms"].get("scan", 0) > 0, book["loop_phase_ms"])
        if step["kind"] == "warm":
            if step["variant"] == "head":
                check(f"{tag} ten settles skip", [o for _, o in found["settle"]] == ["skip:free"] * 10, found["settle"])
                check(f"{tag} ten prepares", found["prepare"] == 10, found["prepare"])
            else:
                check(f"{tag} ten skip checks skip", [o for _, o in found["skip_checks"]] == [True] * 10, found["skip_checks"])
            check(f"{tag} no submit", not found["submits"], found["submits"])
        if step["kind"] == "touch":
            check(f"{tag} ten submits", len(found["submits"]) == 10, found["submits"])
            check(f"{tag} ten futures done", len(document["future_done"]) == 10, len(document["future_done"]))  # pyright: ignore
            if step["variant"] == "head":
                check(f"{tag} ten settles run", sorted({o for _, o in found["settle"]}) == ["run:held"] and len(found["settle"]) == 10, found["settle"])
            else:
                check(f"{tag} ten skip checks miss", [o for _, o in found["skip_checks"]] == [False] * 10, found["skip_checks"])
            check(f"{tag} decision CPU on a worker thread", sum(v for k, v in book["worker_phase_ms"].items() if k in DECISION_PHASES) > 0, book["worker_phase_ms"])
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
