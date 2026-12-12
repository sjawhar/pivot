"""Analysis of the diag6 coordinator attribution diagnostic, as its method registers it.

Usage: diag6_analyze.py control <out dir> <result json>
       diag6_analyze.py main <out dir> <result json> <validate base json> <validate head json>

``control`` checks the real-code control's records (exit 0 when every check passes, 30 when one
fails). ``main`` runs once, after both scenarios. It checks every planned command, computes each
instrumented command's CPU ledger, pairs the variants by repetition and writes every registered
measure, branch, stratum, check and prediction score to ``<result json>`` and a readable copy
beside it (``.txt``). It runs on whatever rows exist: a planned row that is absent counts as
missing, and a malformed, duplicate or unplanned row fails a method check without stopping the
report. The two validate files give each variant's measured collector residual per wrapped call.
Exit 0 when the registered method checks pass, 2 when one fails (the record then claims nothing).

Nothing here chooses a measure, a branch or a threshold by its result: each is fixed below.
"""

from __future__ import annotations

import collections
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
# A share with more undefined bootstrap draws than this (a resampled denominator of exactly zero)
# decides nothing.
UNDEFINED_LIMIT = BOOT // 100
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
    "pivot.explain:WorkspaceObserver.dependency_hashes",
}
BASE_ONLY = {
    "pivot.engine.engine:Engine._compute_explanation",
    "pivot.engine.engine:Engine._record_cached_stage",
    "pivot.engine.engine:Engine._try_skip_in_coordinator",
    "pivot.executor.worker:can_skip_via_generation",
}
DECISION_PHASES = ("decide", "settle-task")
ENTRY_LABELS = ("open", "full", "stopped", "reentry")
# A file hash serves the nearest enclosing one of these wrapped calls.
HASH_ROLES = {
    "hash_dependencies": "dependency",
    "WorkspaceObserver.dependency_hashes": "dependency",
    "restore_outputs_to_hashes": "output",
}
STEP_KEYS = frozenset({
    "project", "variant", "position", "kind", "rep", "level", "record_dir", "records", "ran",
    "cached", "exit_code", "leftover_procs", "cpu_s", "wall_s",
})
DOC_KEYS = frozenset({
    "level", "variant", "tag", "hook_perf_ns", "hook_process_cpu_s", "exit_perf_ns", "rusage_self",
    "rusage_children", "installed", "open_calls", "snapshots", "future_done", "fields", "records",
})
SNAP_KEYS = frozenset({"at", "perf_ns", "process_cpu_s", "threads", "exited", "self_ns"})
SCAN_DEFS = ("non-full passes", "all passes", "all passes + nested state")
PRIMARY = ("ratio of sums", "all", "coarse", "kept", "decide + settle-task", "non-full passes")
# plan.md part 3, written before any result: central 80% intervals, and outcome probabilities.
PREDICTION_LEVEL = 0.80
PREDICTIONS: dict[str, dict[str, dict[str, Any]]] = {
    "diamond-100": {
        "intervals": {
            "mean d_window ms": (10.0, 150.0),
            "S_scan non-full": (0.02, 0.6),
            "S_scan all passes": (0.05, 0.6),
            "S_pd": (0.2, 1.2),
        },
        "probabilities": {
            "limit": 0.15,
            "scan accounts": 0.15,
            "scan falsified": 0.30,
            "scan inconclusive": 0.40,
            "prep + decision accounts, given no limit": 0.40,
        },
    },
    "fan-100": {
        "intervals": {
            "mean d_window ms": (0.0, 150.0),
            "median d_span ms": (-60.0, 150.0),
            "median d_path ms": (-40.0, 80.0),
        },
        "probabilities": {
            "CPU rule: limit": 0.30,
            "CPU rule: scan accounts": 0.10,
            "wall: delays submission": 0.20,
            "wall: delays completion": 0.25,
        },
    },
}
FAN_FIELDS = (
    "t_submit_ms", "admission_ms", "prep_wall_ms", "decision_wall_ms", "path_ms",
    "pool_start_wall_ms", "execution_ms", "tail_ms", "decision_tail_ms", "collected_ms", "span_ms",
)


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


def read_steps(path: pathlib.Path) -> tuple[list[dict[str, Any]], int]:
    """The rows of steps.jsonl that parse and carry every key the analysis reads, and how many
    lines did not (a truncated last line, a row of another schema, an unreadable file)."""
    try:
        lines = path.read_text().splitlines() if path.exists() else []
    except OSError:
        return [], 1
    steps: list[dict[str, Any]] = []
    malformed = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            malformed += 1
            continue
        if not isinstance(row, dict) or not STEP_KEYS <= row.keys():
            malformed += 1
            continue
        steps.append(row)
    return steps, malformed


def read_record(path: pathlib.Path) -> dict[str, Any] | None:
    """One collector record with every field the analysis reads, or None."""
    try:
        document = json.loads(path.read_text())
        if not DOC_KEYS <= document.keys() or not all(SNAP_KEYS <= s.keys() for s in document["snapshots"]):
            return None
        fields = document["fields"]
        document["rows"] = [dict(zip(fields, row, strict=True)) for row in document["records"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return document


def read_leak(path: pathlib.Path) -> dict[str, float] | None:
    """A variant's measured collector residual per wrapped call, in µs (a negative reading, which
    is noise, bounds as zero), or None when its validate file does not give it."""
    try:
        values = json.loads(path.read_text())["leak_us"]
        return {kind: max(0.0, float(values[kind])) for kind in ("sync", "async", "gen_item")}
    except (OSError, ValueError, KeyError, TypeError):
        return None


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


def scan_entry(row: dict[str, Any], by_id: dict[int, dict[str, Any]]) -> str:
    """The entry label of the readiness pass a scan record belongs to: its own, else that of its
    nearest labelled enclosing scan record."""
    current: dict[str, Any] | None = row
    while current is not None and current["phase"] == "scan":
        if current["label"] in ENTRY_LABELS:
            return current["label"]
        current = by_id.get(current["parent"])
    return "unlabelled"


def ledger(document: dict[str, Any], step: dict[str, Any], leak: dict[str, float] | None) -> dict[str, Any]:
    """One instrumented command's CPU ledger and timeline, in ms."""
    rows = document["rows"]
    by_id = {r["id"]: r for r in rows}
    windows = windows_of(document)
    snaps = document["snapshots"]
    marks = (sum(s["at"] == "run-start" for s in snaps), sum(s["at"] == "run-end" for s in snaps))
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
    scan_entries: dict[str, int] = {}
    state_in_scan = 0
    task_off_cpu = 0
    calls = {"sync": 0, "hop": 0, "async": 0, "async_extra_steps": 0, "gen_items": 0}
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
        if phase == "scan" and where == "loop":
            entry = scan_entry(row, by_id)
            scan_entries[entry] = scan_entries.get(entry, 0) + row["cpu_excl_ns"]
        # A wrapped coroutine with no stack parent is a task's root on its thread: steps of
        # different roots never overlap on one thread, and each root's steps include its nested
        # calls', so this sum counts no interval twice. Unwrapped tasks are not in it.
        if where == "loop" and row["kind"] == "async" and row["parent"] is None:
            task_off_cpu += max(0, row["step_wall_ns"] - row["cpu_incl_ns"])
        if row["kind"] == "async":
            calls["async"] += 1
            calls["async_extra_steps"] += max(0, row["steps"] - 1)
        elif row["kind"] == "gen":
            calls["gen_items"] += row["steps"]
        elif row["kind"] == "hop":
            calls["hop"] += 1
        else:
            calls["sync"] += 1
    # The residual a wrapped call leaves in its caller, per diag6_validate.py's control 17. A hop
    # has a coroutine wrapper and a synchronous one; each coroutine step after the first leaves
    # at most one synchronous call's residual.
    leak_bound = None if leak is None else (
        (calls["sync"] + calls["async_extra_steps"]) * leak["sync"]
        + calls["async"] * leak["async"]
        + calls["hop"] * (leak["sync"] + leak["async"])
        + calls["gen_items"] * leak["gen_item"]
    ) / 1000
    totals = {p: (cpu["loop"].get(p, 0) + cpu["worker"].get(p, 0)) / MS for p in set(cpu["loop"]) | set(cpu["worker"])}
    by_at = {s["at"]: s for s in snaps}
    self_usage = document["rusage_self"]
    children = document["rusage_children"]
    pre_run = by_at["run-start"]["process_cpu_s"] - document["hook_process_cpu_s"] if "run-start" in by_at else None
    post_run = by_at["exit"]["process_cpu_s"] - by_at["run-end"]["process_cpu_s"] if "run-end" in by_at and "exit" in by_at else None
    return {
        "loop_tid": loop_tid,
        "windows": len(windows),
        "window_marks": marks,
        "unreadable_clocks": unreadable,
        "phase_ms": totals,
        "loop_phase_ms": {k: v / MS for k, v in cpu["loop"].items()},
        "worker_phase_ms": {k: v / MS for k, v in cpu["worker"].items()},
        "decision_sub_ms": {k: v / MS for k, v in sub.items()},
        "scan_by_entry_ms": {k: v / MS for k, v in scan_entries.items()},
        "state_in_scan_ms": state_in_scan / MS,
        "loop_off_cpu_in_task_steps_ms": task_off_cpu / MS,
        "window_thread_ms": {k: v / MS for k, v in window_threads.items()},
        "window_self_ms": {k: v / MS for k, v in window_self.items()},
        "attributed_ms": {k: v / MS for k, v in attributed.items()},
        "unattributed_ms": {k: (window_threads[k] - attributed[k] - window_self[k]) / MS for k in attributed},
        "calls": calls,
        "leak_bound_ms": leak_bound,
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
    """The path of the one stage that runs (fan-100 edit), in ms of this process's clock. None
    when the command submitted no stage or more than one; ``missing`` names each absent anchor."""
    submits = [r for r in rows if r["fn"] == "WorkerPool.submit"]
    if len(submits) != 1 or not windows:
        return None
    stage = submits[0]["stage"]
    submit_t = submits[0]["t0_ns"]
    run_start = windows[0][0]["perf_ns"]
    run_end = windows[-1][1]["perf_ns"]
    admitted = [r for r in rows if r["fn"] == "Engine._set_stage_state" and r["stage"] == stage and r["outcome"] == "PREPARING"]
    preps = [r for r in rows if r["fn"] in ("prepare_worker_info", "add_sent_submodules") and r["stage"] == stage]
    deciders = [r for r in rows if r["fn"] in ("settle_stage", "Engine._try_skip_in_coordinator") and r["stage"] == stage]
    done = [d for d in document["future_done"] if d["submit_id"] == submits[0]["id"]]
    # Every completed stage, cached or run, emits stage_completed from _handle_stage_completion in
    # both variants; _emit_terminal_stage serves only cancelled, failed and template stages.
    others_completed = [
        r["t0_ns"] + r["wall_ns"] for r in rows
        if r["label"] == "emit:stage_completed" and r["stage"] not in (None, stage)
    ]
    missing = [
        name for name, found in (
            ("admission", admitted), ("preparation", preps), ("decision", deciders),
            ("future end", done), ("other stages' completion events", others_completed),
        ) if not found
    ]
    if missing:
        return {"stage": stage, "incomplete": True, "missing": missing}
    done_t = done[0]["perf_ns"]
    completed = [r for r in rows if r["label"] == "emit:stage_completed" and r["stage"] == stage]
    prep_wall = sum(r["wall_ns"] for r in preps)
    decision_wall = sum(r["wall_ns"] for r in deciders)
    pool_start = sum(r["wall_ns"] for r in rows if r["fn"] == "Engine._ensure_worker_pool" and r["t0_ns"] < submit_t)
    # Only calls that ended before the submit: a call that spans it (the run's own coroutine, a
    # settle task) cannot be clipped, since the collector keeps no step times.
    ended_before: dict[str, float] = {}
    for row in in_window:
        if row["tid"] == loop_tid and row["t0_ns"] + row["wall_ns"] <= submit_t:
            phase = row["phase"] or "unlabelled"
            ended_before[phase] = ended_before.get(phase, 0.0) + row["cpu_excl_ns"] / MS
    return {
        "stage": stage,
        "incomplete": False,
        "t_submit_ms": (submit_t - run_start) / MS,
        "admission_ms": (admitted[0]["t0_ns"] - run_start) / MS,
        "prep_wall_ms": prep_wall / MS,
        "decision_wall_ms": decision_wall / MS,
        "path_ms": (admitted[0]["t0_ns"] - run_start + prep_wall + decision_wall) / MS,
        "pool_start_wall_ms": pool_start / MS,
        "execution_ms": (done_t - submit_t) / MS,
        "tail_ms": (run_end - done_t) / MS,
        "decision_tail_ms": max(0, max(others_completed) - done_t) / MS,
        "collected_ms": ((completed[0]["t0_ns"] - done_t) / MS) if completed else None,
        "span_ms": (document["exit_perf_ns"] - document["hook_perf_ns"]) / MS,
        "loop_cpu_of_calls_ended_before_submit_ms": ended_before,
    }


def outcomes(document: dict[str, Any]) -> dict[str, Any]:
    rows = document["rows"]
    pick = lambda fn: [r for r in rows if r["fn"] == fn]  # noqa: E731
    return {
        "settle": sorted((r["stage"], r["outcome"]) for r in pick("settle_stage")),
        "skip_checks": sorted((r["stage"], str(r["outcome"])) for r in pick("Engine._try_skip_in_coordinator")),
        "submits": sorted(r["stage"] for r in pick("WorkerPool.submit")),
        "prepare": len(pick("prepare_worker_info")),
        "completed_stages": len({r["stage"] for r in rows if r["label"] == "emit:stage_completed"}),
        "non_ok": sorted({(r["fn"], r["status"]) for r in rows if r["status"] != "ok"}),
        "functions": sorted({r["fn"] for r in rows}),
    }


def hash_role(row: dict[str, Any], by_id: dict[int, dict[str, Any]]) -> str:
    current = by_id.get(row["parent"])
    while current is not None:
        if current["fn"] in HASH_ROLES:
            return HASH_ROLES[current["fn"]]
        current = by_id.get(current["parent"])
    return "other"


def fine_counts(document: dict[str, Any]) -> dict[str, Any]:
    rows = document["rows"]
    by_id = {r["id"]: r for r in rows}

    def tally(fn: str, key=lambda r: r["outcome"]) -> dict[str, int]:  # noqa: ANN001
        values: dict[str, int] = {}
        for r in rows:
            if r["fn"] == fn:
                values[str(key(r))] = values.get(str(key(r)), 0) + 1
        return values

    read_parents = {r["parent"] for r in rows if r["fn"] == "_hash_contents"}

    def hash_disposition(r: dict[str, Any]) -> str:
        if r["status"] != "ok":
            return f"error:{r['status']}"
        return "content read" if r["id"] in read_parents else "state cache hit"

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
        "hash_file_by_role": tally("hash_file", key=lambda r: f"{r['phase']}/{hash_role(r, by_id)}/{hash_disposition(r)}"),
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


_INDICES: dict[int, list[list[int]]] = {}


def _indices(n: int) -> list[list[int]]:
    """The resample indices for ``n`` pairs: one seeded sequence, so every statistic over the same
    pairs sees the same resamples (numerator and denominator stay together)."""
    if n not in _INDICES:
        rng = random.Random(SEED)
        _INDICES[n] = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOT)]
    return _INDICES[n]


def boot(pairs: list[tuple[float, ...]], stat, level: float = 0.90) -> tuple[float, float, int]:  # noqa: ANN001
    """Percentile interval of ``stat`` over pairs resampled together (reps are the unit), and the
    number of resamples on which it was undefined (never dropped silently: it is reported)."""
    draws = []
    for idx in _indices(len(pairs)):
        value = stat([pairs[i] for i in idx])
        if value is not None and math.isfinite(value):
            draws.append(value)
    undefined = BOOT - len(draws)
    if not draws:
        return (math.nan, math.nan, undefined)
    draws.sort()
    return draws[int((1 - level) / 2 * len(draws))], draws[int((1 + level) / 2 * len(draws)) - 1], undefined


def summary(values: list[float], stat=statistics.median) -> dict[str, Any]:  # noqa: ANN001
    if not values:
        return {"n": 0}
    pairs = [(v,) for v in values]
    if len(values) > 1:
        lo, hi, _ = boot(pairs, lambda sample: stat([s[0] for s in sample]))
    else:
        lo = hi = values[0]
    return {"n": len(values), "estimate": stat(values), "ci90": [lo, hi], "half_width": (hi - lo) / 2}


def share(pairs: list[tuple[float, float]], statistic: str) -> dict[str, Any]:
    """The share of the paired difference of a reference (the window CPU, or the in-process span)
    that one bucket's paired difference makes, with the reference's own estimate."""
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
    if len(pairs) > 1:
        lo, hi, undefined = boot(pairs, ratio)
        w_lo, w_hi, _ = boot(pairs, window)
    else:
        lo = hi = math.nan if estimate is None else estimate
        undefined = 0 if estimate is not None else BOOT
        w_lo = w_hi = window(pairs)
    half = (hi - lo) / 2 if math.isfinite(lo) and math.isfinite(hi) else None
    return {
        "n": len(pairs), "estimate": estimate, "ci90": [lo, hi], "half_width": half,
        "undefined_draws": undefined, "window_estimate": window(pairs), "window_ci90": [w_lo, w_hi],
    }


def bucket_rule(result: dict[str, Any]) -> str:
    if result.get("n", 0) == 0 or result.get("estimate") is None:
        return "no data"
    if result["undefined_draws"] > UNDEFINED_LIMIT:
        return f"no data: undefined on {result['undefined_draws']} of {BOOT} draws"
    lo, hi = result["ci90"]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "no data"
    if lo >= 0.5:
        return "accounts"
    if hi < 0.25:
        return "falsified"
    return "inconclusive"


def rule(scan: dict[str, Any], pd: dict[str, Any]) -> str:
    """The registered decision rule on one branch: limit unless the window's paired CPU excess
    has a 90% interval above zero; then each bucket's share on its own. Two buckets that both
    account (signed shares, so other work offsets them) give no single target: a limit."""
    if scan.get("n", 0) == 0:
        return "no data"
    w_lo = scan["window_ci90"][0]
    if not math.isfinite(w_lo):
        return "no data"
    if not w_lo > 0:
        return "limit: no head run-window CPU excess"
    s, p = bucket_rule(scan), bucket_rule(pd)
    if s == "accounts" and p == "accounts":
        return "limit: scan and preparation-plus-decision both account"
    return f"scan {s}; preparation and decision {p}"


def wall_rule(result: dict[str, Any]) -> str:
    """The fan-100 wall rule on one branch: limit unless the in-process span's paired excess has
    a 90% interval above zero; then the segment's share of it, as a bucket."""
    if result.get("n", 0) == 0:
        return "no data"
    w_lo = result["window_ci90"][0]
    if not math.isfinite(w_lo):
        return "no data"
    if not w_lo > 0:
        return "limit: no head in-process span excess"
    outcome = bucket_rule(result)
    return {"accounts": "delays", "falsified": "does not delay"}.get(outcome, outcome)


def interval_score(interval: tuple[float, float], observed: float | None, level: float) -> float | None:
    """Gneiting and Raftery's interval score of a central interval at ``level``; lower is better."""
    if observed is None or not math.isfinite(observed):
        return None
    lo, hi = interval
    alpha = 1 - level
    return (hi - lo) + (2 / alpha) * max(0.0, lo - observed) + (2 / alpha) * max(0.0, observed - hi)


def score_predictions(primary: dict[str, Any], all_passes: dict[str, Any], fan: dict[str, Any]) -> dict[str, Any]:
    """Each prediction of plan.md part 3 against the record: interval scores and Brier scores."""
    scores: dict[str, Any] = {}
    for project, prediction in PREDICTIONS.items():
        row = primary.get(project)
        if row is None:
            scores[project] = "no primary: unscored"
            continue
        observed = {
            "mean d_window ms": row["scan_share"].get("window_estimate"),
            "S_scan non-full": row["scan_share"].get("estimate"),
            "S_scan all passes": (all_passes.get(project) or {}).get("scan_share", {}).get("estimate"),
            "S_pd": row["prep_decision_share"].get("estimate"),
            "median d_span ms": fan.get("span_ms", {}).get("estimate"),
            "median d_path ms": fan.get("path_ms", {}).get("estimate"),
        }
        rule_text = row["rule"]
        limit = rule_text.startswith("limit")
        happened = {
            "limit": limit,
            "scan accounts": "scan accounts" in rule_text,
            "scan falsified": "scan falsified" in rule_text,
            "scan inconclusive": "scan inconclusive" in rule_text,
            "prep + decision accounts, given no limit": None if limit else "preparation and decision accounts" in rule_text,
            "CPU rule: limit": limit,
            "CPU rule: scan accounts": "scan accounts" in rule_text,
            "wall: delays submission": fan.get("rule_submission") == "delays",
            "wall: delays completion": fan.get("rule_completion") == "delays",
        }
        if rule_text == "no data":
            happened = dict.fromkeys(happened)
        scores[project] = {
            "intervals": {
                name: {"interval": interval, "observed": observed[name],
                       "interval_score": interval_score(interval, observed[name], PREDICTION_LEVEL)}
                for name, interval in prediction["intervals"].items()
            },
            "probabilities": {
                name: {"p": p, "happened": happened[name],
                       "brier": None if happened[name] is None else (p - (1.0 if happened[name] else 0.0)) ** 2}
                for name, p in prediction["probabilities"].items()
            },
        }
    return scores


def analyse_main(out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path, validate_paths: dict[str, pathlib.Path]) -> int:
    expected = load_targets(hook_path)
    fine_only = {
        variant: {name.split(":", 1)[1] for name in expected[f"{variant}/fine"] - expected[f"{variant}/coarse"]}
        for variant in ("base", "head")
    }
    leaks = {variant: read_leak(path) for variant, path in validate_paths.items()}
    steps, malformed = read_steps(out / "steps.jsonl")
    result: dict[str, Any] = {"rows": len(steps), "malformed_rows": malformed, "planned_rows": 0, "leak_us": leaks}
    failed_checks: list[str] = []
    if malformed:
        failed_checks.append(f"M6 steps: {malformed} malformed rows")
    for variant, leak in leaks.items():
        if leak is None:
            failed_checks.append(f"M7 {variant}: the collector residual is unreadable")
    keyed: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for s in steps:
        keyed.setdefault((s["project"], s["kind"], s["rep"], s["variant"]), []).append(s)
    planned_keys = {
        (project, kind, rep, variant)
        for project, spec in SCENARIOS.items() for kind in (*spec["history"], spec["measured"])
        for rep in range(REPS) for variant in ("base", "head")
    }
    duplicates = sorted(str(k) for k, found in keyed.items() if len(found) > 1)
    unplanned = sorted(str(k) for k in keyed if k not in planned_keys)
    if duplicates:
        failed_checks.append(f"M6 steps: {len(duplicates)} planned rows appear more than once")
    if unplanned:
        failed_checks.append(f"M6 steps: {len(unplanned)} unplanned rows")
    result["duplicate_rows"] = duplicates
    result["unplanned_rows"] = unplanned
    present = {k: found[0] for k, found in keyed.items() if len(found) == 1}
    exclusions: dict[str, list[str]] = {}
    commands: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    counts: dict[str, int] = {}
    for project, spec in SCENARIOS.items():
        planned_history = [(project, kind, rep, v) for kind in spec["history"] for rep in range(REPS) for v in ("base", "head")]
        result["planned_rows"] += len(planned_history) + 2 * REPS
        missing_history = [k for k in planned_history if k not in present]
        bad_history = [k for k in planned_history if k in present and (present[k]["exit_code"] or present[k]["leftover_procs"] or present[k]["level"] != "plain")]
        if missing_history or bad_history:
            failed_checks.append(f"M5 {project}: history commands missing or duplicated {len(missing_history)}, failed {len(bad_history)}")
        for rep in range(REPS):
            level = level_for(rep)
            for variant in ("base", "head"):
                key = (project, variant, rep, level)
                row_key = (project, spec["measured"], rep, variant)
                step = present.get(row_key)
                entry: dict[str, Any] = {"step": step, "excluded": False}
                reasons = []
                if len(keyed.get(row_key, [])) > 1:
                    reasons.append("E9 duplicate row")
                elif step is None:
                    reasons.append("E0 missing")
                else:
                    count_key = f"{project}/{level}/exit={step['exit_code']}/leftover={step['leftover_procs']}"
                    counts[count_key] = counts.get(count_key, 0) + 1
                    position = 0 if (variant == "base") == (rep % 2 == 0) else 1
                    if (step["level"], step["position"]) != (level, position):
                        reasons.append(f"E9 row identity: level {step['level']}, position {step['position']}")
                    if step["exit_code"] != 0 or step["leftover_procs"]:
                        reasons.append("E1 exit or leftover")
                    if (step["ran"], step["cached"]) != spec["summary"]:
                        reasons.append(f"E3 summary {step['ran']}/{step['cached']}")
                    if level != "plain" and not reasons:
                        reasons += instrumented(out, step, entry, expected, leaks.get(variant))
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

    def scan_of(entry: dict[str, Any], scan_def: str) -> float:
        book = entry["ledger"]
        if scan_def == "non-full passes":
            return book["scan_by_entry_ms"].get("open", 0.0)
        total = book["loop_phase_ms"].get("scan", 0.0)
        return total + (book["state_in_scan_ms"] if scan_def == "all passes + nested state" else 0.0)

    def pd_of(entry: dict[str, Any], decide_only: bool) -> float:
        phases = entry["ledger"]["phase_ms"]
        return phases.get("prep", 0.0) + phases.get("decide", 0.0) + (0.0 if decide_only else phases.get("settle-task", 0.0))

    def window_of(entry: dict[str, Any], remove_self: bool) -> float:
        book = entry["ledger"]
        total = book["window_thread_ms"]["loop"] + book["window_thread_ms"]["worker"]
        return total - (book["window_self_ms"]["loop"] + book["window_self_ms"]["worker"] if remove_self else 0.0)

    def shares(project: str, level: str, keep, statistic: str, self_rule: str, decision: str, scan_def: str) -> dict[str, Any]:  # noqa: ANN001
        w = paired(project, level, lambda e: window_of(e, self_rule == "removed"), keep)
        s = paired(project, level, lambda e: scan_of(e, scan_def), keep)
        p = paired(project, level, lambda e: pd_of(e, decision == "decide only"), keep)
        by_rep_w = {rep: vb - va for rep, va, vb in w}
        scan = share([(vb - va, by_rep_w[rep]) for rep, va, vb in s if rep in by_rep_w], statistic)
        pd = share([(vb - va, by_rep_w[rep]) for rep, va, vb in p if rep in by_rep_w], statistic)
        return {
            "scan_share": scan, "prep_decision_share": pd,
            "d_scan_ms": summary(diffs(s)), "d_prep_decision_ms": summary(diffs(p)), "d_window_ms": summary(diffs(w)),
            "rule": rule(scan, pd),
        }

    branches = []
    primary: dict[str, Any] = {}
    all_passes: dict[str, Any] = {}
    for project in SCENARIOS:
        for choice in itertools.product(
            ("ratio of sums", "ratio of medians"), ("all", "without the first pair"), ("coarse", "fine"),
            ("kept", "removed"), ("decide + settle-task", "decide only"), SCAN_DEFS,
        ):
            statistic, reps, level, self_rule, decision, scan_def = choice
            keep = (lambda rep: True) if reps == "all" else (lambda rep: rep not in (0, 1))
            row = {
                "project": project, "statistic": statistic, "reps": reps, "level": level,
                "collector self": self_rule, "decision": decision, "scan": scan_def,
                **shares(project, level, keep, statistic, self_rule, decision, scan_def),
            }
            branches.append(row)
            if choice == PRIMARY:
                primary[project] = row
            if choice == (*PRIMARY[:5], "all passes"):
                all_passes[project] = row
    result["primary"] = primary
    result["branches"] = branches

    censored = {}
    for project in SCENARIOS:
        planned = [rep for rep in range(REPS) if level_for(rep) == "coarse"]
        complete = {rep for rep, *_ in paired(project, "coarse", lambda e: window_of(e, False))}
        k = len([rep for rep in planned if rep not in complete])
        censored[project] = {
            "coarse pairs planned": len(planned), "excluded or missing": k,
            "bounds": "none: a CPU difference has no admissible bound, so the result covers the observed pairs only" if k else "all pairs observed",
        }
    result["censoring"] = censored

    robustness = {}
    for project, row in primary.items():
        coarse = [b for b in branches if b["project"] == project and b["level"] == "coarse"]
        same = sum(b["rule"] == row["rule"] for b in coarse)
        leak_diff = summary(diffs(paired(project, "coarse", lambda e: e["ledger"]["leak_bound_ms"])))
        window = row["scan_share"].get("window_estimate")
        leak_ok = row["rule"].startswith("limit") or (
            leak_diff.get("n", 0) > 0 and window is not None and window > 0 and abs(leak_diff["estimate"]) < 0.25 * window
        )
        k = censored[project]["excluded or missing"]
        robustness[project] = {
            "coarse branches": len(coarse), "same rule as primary": same,
            "censored coarse pairs": k,
            "leak bound paired median ms": leak_diff.get("estimate"),
            "leak bound under a quarter of the window excess": leak_ok,
            "robust": same == len(coarse) and k == 0 and leak_ok,
        }
    result["robustness"] = robustness

    strata = {}
    for project in SCENARIOS:
        for order, parity in (("base first", 0), ("head first", 1)):
            strata[f"{project}/{order}"] = shares(
                project, "coarse", lambda rep, p=parity: rep % 2 == p, *PRIMARY[0:1], *PRIMARY[3:6]
            )
    result["order_strata"] = strata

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
        "leak_bound_ms": lambda e: e["ledger"]["leak_bound_ms"],
        "loop_off_cpu_in_task_steps_ms": lambda e: e["ledger"]["loop_off_cpu_in_task_steps_ms"],
    }
    with_ledger = [e for e in commands.values() if "ledger" in e]
    for phase in sorted({p for e in with_ledger for p in e["ledger"]["phase_ms"]}):
        measures[f"phase:{phase}"] = lambda e, p=phase: e["ledger"]["phase_ms"].get(p, 0.0)
    for entry_label in sorted({p for e in with_ledger for p in e["ledger"]["scan_by_entry_ms"]}):
        measures[f"scan entry:{entry_label}"] = lambda e, p=entry_label: e["ledger"]["scan_by_entry_ms"].get(p, 0.0)
    for sub in sorted({s for e in with_ledger for s in e["ledger"]["decision_sub_ms"]}):
        measures[f"decision:{sub}"] = lambda e, s=sub: e["ledger"]["decision_sub_ms"].get(s, 0.0)
    result["paired_measures"] = {
        f"{project}/{level}/{name}": summary(diffs(paired(project, level, field)))
        for project in SCENARIOS for level in ("coarse", "fine") for name, field in measures.items()
    }

    def tl(name: str):  # noqa: ANN202
        return lambda e: (e["ledger"]["timeline"] or {}).get(name)

    fan: dict[str, Any] = {name: summary(diffs(paired("fan-100", "coarse", tl(name)))) for name in FAN_FIELDS}
    ended_phases = sorted({
        p for e in with_ledger if e["ledger"]["timeline"] and not e["ledger"]["timeline"]["incomplete"]
        for p in e["ledger"]["timeline"]["loop_cpu_of_calls_ended_before_submit_ms"]
    })
    fan["loop_cpu_of_calls_ended_before_submit_ms"] = {
        p: summary(diffs(paired("fan-100", "coarse", lambda e, p=p: e["ledger"]["timeline"]["loop_cpu_of_calls_ended_before_submit_ms"].get(p, 0.0))))
        for p in ended_phases
    }

    def fan_share(field: str, statistic: str, keep) -> dict[str, Any]:  # noqa: ANN001
        span = {rep: vb - va for rep, va, vb in paired("fan-100", "coarse", tl("span_ms"), keep)}
        segment = paired("fan-100", "coarse", tl(field), keep)
        return share([(vb - va, span[rep]) for rep, va, vb in segment if rep in span], statistic)

    fan_branches = []
    for statistic, reps in itertools.product(("ratio of sums", "ratio of medians"), ("all", "without the first pair")):
        keep = (lambda rep: True) if reps == "all" else (lambda rep: rep not in (0, 1))
        submission = fan_share("path_ms", statistic, keep)
        completion = fan_share("decision_tail_ms", statistic, keep)
        fan_branches.append({
            "statistic": statistic, "reps": reps,
            "submission_share": submission, "completion_share": completion,
            "rule_submission": wall_rule(submission), "rule_completion": wall_rule(completion),
        })
    fan["branches"] = fan_branches
    fan["rule_submission"] = fan_branches[0]["rule_submission"]
    fan["rule_completion"] = fan_branches[0]["rule_completion"]
    fan_censored = censored["fan-100"]["excluded or missing"]
    fan["robust"] = {
        name: fan_censored == 0 and all(b[f"rule_{name}"] == fan[f"rule_{name}"] for b in fan_branches)
        for name in ("submission", "completion")
    }
    result["fan_edit_timeline"] = fan
    result["prediction_scores"] = score_predictions(primary, all_passes, fan)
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
    inflation = {}
    for project, variant in itertools.product(SCENARIOS, ("base", "head")):
        def valid(lv: str) -> list[dict[str, Any]]:
            return [e for k, e in commands.items() if k[0] == project and k[1] == variant and k[3] == lv and not e["excluded"]]
        fine_cmds, coarse_cmds = valid("fine"), valid("coarse")
        if fine_cmds and coarse_cmds:
            calls = statistics.median(sum(n for fn, n in e["fn_counts"].items() if fn in fine_only[variant]) for e in fine_cmds)
            d_cpu_ms = (statistics.median(e["step"]["cpu_s"] for e in fine_cmds) - statistics.median(e["step"]["cpu_s"] for e in coarse_cmds)) * 1000
            inflation[f"{project}/{variant}"] = {
                "fine-only calls per command (median)": calls,
                "harness CPU, fine less coarse (medians), ms": d_cpu_ms,
                "us per fine-only call": d_cpu_ms * 1000 / calls if calls else None,
            }
    result["fine_per_call_inflation"] = inflation
    result["fine_counts"] = {str(k): e["fine"] for k, e in commands.items() if "fine" in e}
    result["outcomes"] = {str(k): e["outcomes"] for k, e in commands.items() if "outcomes" in e}
    result["ledgers"] = {str(k): e["ledger"] for k, e in commands.items() if "ledger" in e}
    result["method_checks_failed"] = failed_checks
    result_path.write_text(json.dumps(result, indent=1, default=str))
    lines = []
    if failed_checks:
        lines.append("METHOD INVALID: the record claims nothing about attribution. " + "; ".join(failed_checks))
    lines += [f"rows {len(steps)} of {result['planned_rows']} planned; malformed {malformed}; duplicate {len(duplicates)}; unplanned {len(unplanned)}",
              f"exclusions {len(exclusions)}"]
    for project, row in primary.items():
        lines.append(f"PRIMARY {project}: {row['rule']} (robust {robustness[project]})")
        lines.append(f"  scan share {row['scan_share']}")
        lines.append(f"  prep+decision share {row['prep_decision_share']}")
    for name, row in strata.items():
        lines.append(f"STRATUM {name}: {row['rule']}")
    lines.append(f"FAN submission: {fan['rule_submission']}; completion: {fan['rule_completion']} (robust {fan['robust']})")
    lines.append(f"fan edit timeline: {json.dumps({k: fan[k] for k in FAN_FIELDS}, default=str)}")
    result_path.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 2 if failed_checks else 0


def instrumented(out: pathlib.Path, step: dict[str, Any], entry: dict[str, Any], expected: dict[str, set[str]], leak: dict[str, float] | None) -> list[str]:
    """The record checks of one instrumented command; fills its ledger, outcomes and counts."""
    if len(step["records"]) != 1:
        return [f"E2 records {len(step['records'])}"]
    document = read_record(out / step["record_dir"] / step["records"][0])
    if document is None:
        return ["E2 unreadable record"]
    tag = f"{step['project']}/{step['kind']}/{step['rep']}"
    if (document["variant"], document["level"], document["tag"]) != (step["variant"], step["level"], tag):
        return [f"E2 record identity {document['variant']}/{document['level']}/{document['tag']}"]
    try:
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
        book = ledger(document, step, leak)
        if book["windows"] < 1 or book["window_marks"][0] != book["window_marks"][1]:
            reasons.append(f"E6 run windows {book['window_marks']}")
        if book["unreadable_clocks"]:
            reasons.append(f"E7 {book['unreadable_clocks']} thread clocks unreadable")
        for where in ("loop", "worker"):
            if book["attributed_ms"][where] + book["window_self_ms"][where] > book["window_thread_ms"][where] * 1.05 + 1:
                reasons.append(f"E7 {where} attributed beyond its threads' CPU")
        if step["project"] == "fan-100":
            path = book["timeline"]
            if path is None or path["incomplete"]:
                reasons.append(f"E8 path anchors missing {(path or {}).get('missing', 'no single submit')}")
        entry["ledger"] = book
        entry["outcomes"] = found
        entry["fn_counts"] = collections.Counter(r["fn"] for r in document["rows"])
        if step["level"] == "fine":
            entry["fine"] = fine_counts(document)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError) as exc:
        return [f"E2 record content: {type(exc).__name__}: {exc}"]
    return reasons


def analyse_control(out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path) -> int:
    """The real-code control's checks on chain-10 (see the method's M2)."""
    expected = load_targets(hook_path)
    steps, malformed = read_steps(out / "steps.jsonl")
    checks = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    planned = {(v, k, r, lv) for v in ("base", "head") for k, r, lv in (("cold", 0, "plain"), ("warm", 0, "fine"), ("touch", 1, "fine"), ("warm", 2, "coarse"))}
    got = [(s["variant"], s["kind"], s["rep"], s["level"]) for s in steps]
    check("no malformed rows", malformed == 0, malformed)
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
        check(f"{tag} record identity", (document["variant"], document["level"], document["tag"]) == (step["variant"], step["level"], f"chain-10/{step['kind']}/{step['rep']}"),
              [document["variant"], document["level"], document["tag"]])
        found = outcomes(document)
        installed = set(document["installed"])
        want = expected[f"{step['variant']}/{step['level']}"]
        check(f"{tag} installed set", installed == want, sorted(want ^ installed))
        rows = document["rows"]
        check(f"{tag} every record ended", all(r["end"] > r["id"] for r in rows))
        check(f"{tag} ids unique", len({r["id"] for r in rows}) == len(rows))
        check(f"{tag} no open call", not document["open_calls"], document["open_calls"][:5])
        check(f"{tag} key functions recorded", need[step["variant"]] <= set(found["functions"]), sorted(need[step["variant"]] - set(found["functions"])))
        book = ledger(document, step, None)
        check(f"{tag} one run window", book["windows"] >= 1 and book["window_marks"][0] == book["window_marks"][1], book["window_marks"])
        check(f"{tag} thread clocks readable", book["unreadable_clocks"] == 0, book["unreadable_clocks"])
        for where in ("loop", "worker"):
            check(f"{tag} {where} ledger bound",
                  book["attributed_ms"][where] + book["window_self_ms"][where] <= book["window_thread_ms"][where] * 1.05 + 1,
                  [book["attributed_ms"][where], book["window_self_ms"][where], book["window_thread_ms"][where]])
        check(f"{tag} scan CPU recorded", book["loop_phase_ms"].get("scan", 0) > 0, book["loop_phase_ms"])
        check(f"{tag} scan entries labelled", "unlabelled" not in book["scan_by_entry_ms"], book["scan_by_entry_ms"])
        check(f"{tag} a completion event for each stage", found["completed_stages"] == 10, found["completed_stages"])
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
                check(f"{tag} dependency hashes carry their role",
                      any("/dependency/" in key for key in counts["hash_file_by_role"]), counts["hash_file_by_role"])
    passed = all(c["pass"] for c in checks)
    result_path.write_text(json.dumps({"passed": passed, "checks": checks}, indent=1, default=str))
    for c in checks:
        print(("PASS" if c["pass"] else "FAIL"), c["check"], "" if c["pass"] else c["detail"])
    return 0 if passed else 30


if __name__ == "__main__":
    mode, out_dir, result = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    hook = pathlib.Path(__file__).with_name("diag6_hook.py")
    if mode == "main":
        validate = {"base": pathlib.Path(sys.argv[4]), "head": pathlib.Path(sys.argv[5])}
        sys.exit(analyse_main(out_dir, result, hook, validate))
    sys.exit(analyse_control(out_dir, result, hook))
