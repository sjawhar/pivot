"""Single-project analysis of the registered benchmark attribution diagnostic.

Usage: ci_analyze.py control <out dir> <result json>
       ci_analyze.py control-fan <out dir> <result json>
       ci_analyze.py main <out dir> <result json> <validate base json> <validate head json>
           --project <P> --reps <N> --comparison <file> --comparison-status <int>

Controls exit 0 when every check passes, 30 otherwise. Main reads whatever planned rows exist,
checks the registered method, and writes its ledgers, branches, reproduction verdict and Brier
scores to the result JSON and a readable .txt beside it. Missing commands are censored; malformed,
duplicate and unplanned rows fail a method check. The validate files supply the per-call residual
allowances. Main exits 0 when method checks pass, 2 otherwise or for an out-of-scope project.

Measures, branches and thresholds are fixed before reading their results.
"""

from __future__ import annotations

import argparse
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
MODES = {0: "coarse", 5: "coarse", 1: "fine", 4: "fine"}
HEAD_ONLY = {
    "pivot.engine.engine:Engine._collect",
    "pivot.engine.engine:Engine._complete_stage",
    "pivot.engine.engine:Engine._dispatch",
    "pivot.engine.engine:Engine._settle_and_dispatch",
    "pivot.engine.engine:Engine._start_ready_pass",
    "pivot.engine.engine:Engine._wait_for_progress",
    "pivot.executor.core:add_sent_submodules",
    "pivot.executor.settle:_Settle._apply",
    "pivot.executor.settle:_Settle._decide",
    "pivot.executor.settle:_Settle._locked",
    "pivot.executor.settle:settle_stage",
    "pivot.skip:decide",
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
STEP_KEYS = frozenset(
    {
        "project",
        "variant",
        "position",
        "kind",
        "rep",
        "level",
        "record_dir",
        "records",
        "ran",
        "cached",
        "exit_code",
        "leftover_procs",
        "cpu_s",
        "wall_s",
    }
)
DOC_KEYS = frozenset(
    {
        "level",
        "variant",
        "tag",
        "hook_perf_ns",
        "hook_process_cpu_s",
        "exit_perf_ns",
        "rusage_self",
        "rusage_children",
        "installed",
        "open_calls",
        "snapshots",
        "future_done",
        "fields",
        "records",
    }
)
ROW_FIELDS = frozenset(
    {
        "id",
        "end",
        "kind",
        "fn",
        "phase",
        "label",
        "stage",
        "tid",
        "parent",
        "ctx_parent",
        "cpu_incl_ns",
        "cpu_excl_ns",
        "wall_ns",
        "step_wall_ns",
        "t0_ns",
        "steps",
        "outcome",
        "status",
    }
)
SNAP_KEYS = frozenset({"at", "perf_ns", "process_cpu_s", "threads", "exited", "self_ns"})
SCAN_DEFS = ("non-full passes", "all passes", "all passes + nested state")
DECISION_DEFS = (
    "decide + settle-task",
    "decide only",
    "decide + settle-task + completion hash saves",
)
PRIMARY = ("ratio of sums", "all", "coarse", "kept", "decide + settle-task", "non-full passes")
PREDICTIONS = {
    "diamond-100": {
        "reproduction": 0.55,
        'given reproduction: S2 is a claim-valid "accounts" of the retained CPU R\'': 0.40,
        'given reproduction: S0, S3 or C is a claim-valid "accounts" of the retained CPU R\'': 0.05,
        'given reproduction: no segment is a claim-valid "accounts" of the retained CPU R\'': 0.55,
        "given reproduction: a scoped warm-CPU localization (retained CPU R' or its run window)": 0.20,
    },
    "fan-100": {
        "reproduction": 0.45,
        'given reproduction: execution is a claim-valid "accounts" of the run span': 0.30,
        'given reproduction: preparation and decision is a claim-valid "accounts" of the run span': 0.20,
        'given reproduction: post-run is a claim-valid "accounts" of the run span': 0.10,
        'given reproduction: no envelope is a claim-valid "accounts" of the run span': 0.40,
        "given reproduction: a scoped path-work cause is named (run span)": 0.10,
    },
}
SEGMENTS = ("S0", "S1", "S2", "S3", "C")
# S1 holds the collector's import-time patching, which has no measured bound: context only.
CLAIM_SEGMENTS = ("S0", "S2", "S3", "C")
ENVELOPES = (
    "pre-run",
    "admission",
    "preparation and decision",
    "pool start",
    "execution",
    "collection",
    "drain",
    "tail",
    "post-run",
)
# The pre-run envelope holds the same patching as S1, so no rule uses it.
RULE_ENVELOPES = ENVELOPES[1:]
# The only envelopes whose dependency path the source fixes, so the only ones that can name a cause.
PATH_ENVELOPES = ("preparation and decision", "pool start")
PRE_RUN_EXCLUDED = "excluded: patching before run-start"
POOL_START = "Engine._ensure_worker_pool"
# The calls that the source places in sequence on the running stage's path from admission to
# submit, per variant; the pool start is on it only when the pool starts there.
PATH_CALLS = {
    "base": ("Engine._try_skip_in_coordinator", POOL_START, "prepare_worker_info"),
    "head": ("prepare_worker_info", "settle_stage", POOL_START, "add_sent_submodules"),
}
NO_PATH = {"path_work_ms": None, "path_work_leak_ms": None, "path_status": "no path"}
CAUSE_SUFFIX = ": recorded path work accounts (scoped to the run span)"
LOCALIZED_SUFFIX = ": envelope localized in the run span, cause not attributed"
SEGMENT_LIMIT = "scoped attribution limit (retained CPU R')"
RUN_SPAN_LIMIT = "scoped attribution limit (run span)"
RUN_WINDOW_LIMIT = "scoped attribution limit (run-window CPU)"
WINDOW_TARGETS = ("readiness scanning", "preparation and decision")
VERSION8_RULES_SCOPE = (
    "context only: path and completion_tail use the hook-to-exit span, which holds the unbounded "
    "import-patching share, and own_work the elapsed path from run-start to the submit; no rule "
    "or forecast reads them"
)
SEGMENT_REFERENCE = (
    "R' = S0+S2+S3+C (retained CPU; excludes S1, whose collector import-patching contribution "
    "is unbounded)"
)
SEGMENT_SCOPE = "shares explain only the retained CPU, not the whole command"
RUN_SPAN_REFERENCE = "run span = run-start to exit (excludes pre-run)"
RUN_SPAN_SCOPE = "shares explain only the run span"
# A scoped finding needs evidence that these records do not hold to explain the whole measure.
FULL_SCOPE_ATTRIBUTION = (
    "remaining attribution limit: the scoped findings are not linked to the reproduced "
    "whole-command measure by these records"
)
FAN_FIELDS = (
    "t_submit_ms",
    "admission_ms",
    "prep_wall_ms",
    "decision_wall_ms",
    "lock_wait_ms",
    "own_work_ms",
    "path_ms",
    "path_less_pool_start_ms",
    "pool_start_wall_ms",
    "execution_ms",
    "tail_ms",
    "completion_tail_ms",
    "collected_ms",
    "span_ms",
    "run_span_ms",
)


def level_for(rep: int) -> str:
    return MODES.get(rep % 8, "plain")


def scenario_for(project: str) -> dict[str, Any] | None:
    family, separator, suffix = project.partition("-")
    if not separator or not suffix.isascii() or not suffix.isdecimal() or int(suffix) < 1:
        return None
    count = int(suffix)
    if family == "diamond":
        return {"history": ("cold",), "measured": "warm", "summary": (0, count)}
    if family == "fan":
        return {"history": ("cold", "warm", "touch"), "measured": "edit", "summary": (1, count - 1)}
    return None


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


def is_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_count(value: Any) -> bool:
    return type(value) is int and value >= 0 and is_number(value)


def valid_step(row: Any) -> bool:
    if not isinstance(row, dict) or not row.keys() >= STEP_KEYS:
        return False
    if not all(isinstance(row[key], str) for key in ("project", "kind")):
        return False
    if row["variant"] not in ("base", "head") or row["level"] not in ("plain", "coarse", "fine"):
        return False
    if not is_count(row["position"]) or row["position"] not in (0, 1) or not is_count(row["rep"]):
        return False
    if type(row["exit_code"]) is not int or not is_count(row["leftover_procs"]):
        return False
    if not all(is_number(row[key]) and row[key] >= 0 for key in ("cpu_s", "wall_s")):
        return False
    if not all(row[key] is None or is_count(row[key]) for key in ("ran", "cached")):
        return False
    if not isinstance(row["records"], list) or not all(
        isinstance(name, str) and name and "\0" not in name for name in row["records"]
    ):
        return False
    directory = row["record_dir"]
    if directory is not None and not (
        isinstance(directory, str) and directory and "\0" not in directory
    ):
        return False
    return directory is not None if row["level"] != "plain" else not row["records"]


def read_steps(path: pathlib.Path) -> tuple[list[dict[str, Any]], int, int]:
    """The usable rows of steps.jsonl, the number of malformed or unreadable lines, and whether its
    last line was cut short. The driver writes a row only after its command ends, so an unfinished
    last line is a command stopped mid-write (its row is then absent, E0), not a malformed row."""
    try:
        text = path.read_text() if path.exists() else ""
    except (OSError, UnicodeError):
        return [], 1, 0
    lines = text.splitlines()
    steps: list[dict[str, Any]] = []
    malformed = 0
    cut = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            if index == len(lines) - 1 and not text.endswith("\n"):
                cut = 1
            else:
                malformed += 1
            continue
        if not valid_step(row):
            malformed += 1
            continue
        steps.append(row)
    return steps, malformed, cut


def valid_row(row: dict[str, Any]) -> bool:
    if not all(
        is_count(row[key])
        for key in (
            "id",
            "end",
            "tid",
            "cpu_incl_ns",
            "wall_ns",
            "step_wall_ns",
            "t0_ns",
            "steps",
        )
    ):
        return False
    if type(row["cpu_excl_ns"]) is not int or not is_number(row["cpu_excl_ns"]):
        return False
    if row["end"] <= row["id"] or not all(
        row[key] is None or (is_count(row[key]) and row[key] < row["id"])
        for key in ("parent", "ctx_parent")
    ):
        return False
    if row["kind"] not in ("sync", "async", "gen", "hop"):
        return False
    if not all(isinstance(row[key], str) and row[key] for key in ("fn", "status")):
        return False
    if not all(
        row[key] is None or isinstance(row[key], str) for key in ("phase", "label", "stage")
    ):
        return False
    outcome = row["outcome"]
    if outcome is not None and type(outcome) not in (str, bool, int):
        return False
    if type(outcome) is int and not is_number(outcome):
        return False
    if row["fn"] in (
        "settle_stage",
        "Engine._try_skip_in_coordinator",
        "WorkerPool.submit",
    ) and not isinstance(row["stage"], str):
        return False
    return row["fn"] != "settle_stage" or row["status"] != "ok" or isinstance(outcome, str)


def valid_snapshot(snapshot: Any) -> bool:
    if not isinstance(snapshot, dict) or not snapshot.keys() >= SNAP_KEYS:
        return False
    if snapshot["at"] not in ("run-start", "run-end", "exit") or not is_count(snapshot["perf_ns"]):
        return False
    if not is_number(snapshot["process_cpu_s"]) or snapshot["process_cpu_s"] < 0:
        return False
    for key in ("threads", "exited"):
        if not isinstance(snapshot[key], list):
            return False
        for thread in snapshot[key]:
            if (
                not isinstance(thread, dict)
                or not {"name", "ident", "native_id", "cpu_ns"} <= thread.keys()
            ):
                return False
            if not isinstance(thread["name"], str):
                return False
            if any(
                thread[field] is not None and not is_count(thread[field])
                for field in ("ident", "native_id", "cpu_ns")
            ):
                return False
            if (key == "exited" or thread["cpu_ns"] is not None) and not all(
                is_count(thread[field]) for field in ("ident", "native_id", "cpu_ns")
            ):
                return False
            if key == "exited" and not is_count(thread.get("perf_ns")):
                return False
    if not isinstance(snapshot["self_ns"], dict):
        return False
    for tid, ns in snapshot["self_ns"].items():
        if str(int(tid)) != tid or int(tid) < 0 or not is_count(ns):
            return False
    return True


def read_record(path: pathlib.Path) -> dict[str, Any] | None:
    """One collector record safe for both analyses to consume, or None."""
    try:
        document = json.loads(path.read_text())
        if not isinstance(document, dict) or not document.keys() >= DOC_KEYS:
            return None
        if document["variant"] not in ("base", "head") or document["level"] not in (
            "coarse",
            "fine",
        ):
            return None
        if not isinstance(document["tag"], str):
            return None
        if not all(is_count(document[key]) for key in ("hook_perf_ns", "exit_perf_ns")):
            return None
        if not is_number(document["hook_process_cpu_s"]) or document["hook_process_cpu_s"] < 0:
            return None
        for key in ("rusage_self", "rusage_children"):
            usage = document[key]
            if not isinstance(usage, dict) or not {"utime", "stime"} <= usage.keys():
                return None
            if not all(
                is_number(usage[field]) and usage[field] >= 0 for field in ("utime", "stime")
            ):
                return None
        if not isinstance(document["installed"], list) or not all(
            isinstance(name, str) for name in document["installed"]
        ):
            return None
        if not isinstance(document["open_calls"], list):
            return None
        for call in document["open_calls"]:
            if not isinstance(call, list) or len(call) != 3:
                return None
            if not is_count(call[0]) or not isinstance(call[1], str) or not is_count(call[2]):
                return None
        if not isinstance(document["snapshots"], list) or not all(
            valid_snapshot(snapshot) for snapshot in document["snapshots"]
        ):
            return None
        if not isinstance(document["future_done"], list):
            return None
        for future in document["future_done"]:
            if not isinstance(future, dict) or not {"submit_id", "perf_ns"} <= future.keys():
                return None
            if not all(is_count(future[key]) for key in ("submit_id", "perf_ns")):
                return None
        fields = document["fields"]
        if not isinstance(fields, list) or not all(isinstance(field, str) for field in fields):
            return None
        if len(fields) != len(ROW_FIELDS) or set(fields) != ROW_FIELDS:
            return None
        if not isinstance(document["records"], list) or not all(
            isinstance(row, list) for row in document["records"]
        ):
            return None
        rows = [dict(zip(fields, row, strict=True)) for row in document["records"]]
        if not all(valid_row(row) for row in rows) or len({row["id"] for row in rows}) != len(rows):
            return None
        document["rows"] = rows
    except (
        OSError,
        UnicodeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        return None
    return document


def read_leak(path: pathlib.Path) -> dict[str, float] | None:
    """A variant's upper residual allowances in µs; negative control noise bounds as zero."""
    try:
        values = json.loads(path.read_text())["leak_us"]
        if not isinstance(values, dict) or not all(
            is_number(values.get(kind))
            for kind in ("sync", "async", "async_step", "hop", "gen_item")
        ):
            return None
        return {
            kind: max(0.0, float(values[kind]))
            for kind in ("sync", "async", "async_step", "hop", "gen_item")
        }
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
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
        out[thread["native_id"]] = (
            thread["name"],
            thread["ident"],
            thread["cpu_ns"] - at_start.get(thread["native_id"], 0),
        )
    exited_before = {(e["native_id"], e["perf_ns"]) for e in start["exited"]}
    for exited in end["exited"]:
        if (exited["native_id"], exited["perf_ns"]) in exited_before or exited["native_id"] in out:
            continue
        out[exited["native_id"]] = (
            exited["name"],
            exited["ident"],
            exited["cpu_ns"] - at_start.get(exited["native_id"], 0),
        )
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


def row_allowance(row: dict[str, Any], leak: dict[str, float] | None) -> float | None:
    if leak is None:
        return None
    if row["kind"] == "async":
        allowance = leak["async"] + max(0, row["steps"] - 1) * leak["async_step"]
    elif row["kind"] == "gen":
        allowance = leak["sync"] + row["steps"] * leak["gen_item"]
    else:
        allowance = leak[row["kind"]]
    return allowance / 1000


def process_segments(document: dict[str, Any], leak: dict[str, float] | None) -> dict[str, Any]:
    """Use first run-start to last run-end for S2 so S0 through S3 tile the process counter. A
    wrapped call's residual can land in any segment its steps reach, not only the one it starts
    in, so every segment that can hold a wrapped call takes the command's whole allowance."""
    windows = windows_of(document)
    exits = [s for s in document["snapshots"] if s["at"] == "exit"]
    values = dict.fromkeys((*SEGMENTS, "R_retained"))
    own = dict.fromkeys((*SEGMENTS, "R_retained"), 0.0)
    values["S0"] = document["hook_process_cpu_s"] * 1000
    values["C"] = sum(document["rusage_children"].values()) * 1000
    if windows:
        start, end = windows[0][0], windows[-1][1]
        values["S1"] = start["process_cpu_s"] * 1000 - values["S0"]
        values["S2"] = (end["process_cpu_s"] - start["process_cpu_s"]) * 1000
        own["S1"] = sum(start["self_ns"].values()) / MS
        own["S2"] = (sum(end["self_ns"].values()) - sum(start["self_ns"].values())) / MS
        if len(exits) == 1:
            values["S3"] = (exits[0]["process_cpu_s"] - end["process_cpu_s"]) * 1000
            own["S3"] = (sum(exits[0]["self_ns"].values()) - sum(end["self_ns"].values())) / MS
    if all(values[key] is not None for key in CLAIM_SEGMENTS):
        values["R_retained"] = sum(values[key] for key in CLAIM_SEGMENTS)
    own["R_retained"] = own["S2"] + own["S3"]
    total = None if leak is None else sum(row_allowance(row, leak) for row in document["rows"])
    bounds = (
        None
        if total is None
        else {"S0": 0.0, "S1": total, "S2": total, "S3": total, "C": 0.0, "R_retained": total}
    )
    return {
        "segments_ms": values,
        "segment_self_ms": own,
        "segment_leak_ms": bounds,
        "segment_window_policy": (
            "S2 is first run-start to last run-end, so S0 to S3 tile the process counter; "
            "process_window_ms sums individual windows; R_retained is S0 + S2 + S3 + C (S1 "
            "excluded); S2, S3 and R_retained each take the command's whole residual allowance, "
            "R_retained once; S1 takes it as context; S0 and C take none"
        ),
        "command_leak_ms": total,
        "command_self_ms": sum(exits[0]["self_ns"].values()) / MS if len(exits) == 1 else None,
    }


def ledger(
    document: dict[str, Any], step: dict[str, Any], leak: dict[str, float] | None
) -> dict[str, Any]:
    """One instrumented command's CPU ledger and timeline, in ms."""
    rows = document["rows"]
    by_id = {r["id"]: r for r in rows}
    windows = windows_of(document)
    snaps = document["snapshots"]
    marks = (sum(s["at"] == "run-start" for s in snaps), sum(s["at"] == "run-end" for s in snaps))
    orchestrate = [r for r in rows if r["fn"] == "Engine._orchestrate_execution"]
    loop_tid = orchestrate[0]["tid"] if orchestrate else None
    # Only a cached stage's hash save sits in different phases in the two variants: the base saves
    # a submitted stage's hashes in its main loop, outside "complete".
    submitted = {r["stage"] for r in rows if r["fn"] == "WorkerPool.submit"}

    def is_completion_save(row: dict[str, Any]) -> bool:
        return (
            row["phase"] == "complete"
            and row["fn"] == "save_file_hashes"
            and row["stage"] not in submitted
        )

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
            window_self["loop" if int(tid) == loop_tid else "worker"] += ns - start["self_ns"].get(
                tid, 0
            )
        in_window += [r for r in rows if start["perf_ns"] <= r["t0_ns"] <= end["perf_ns"]]
    scan_ids = {r["id"] for r in in_window if r["phase"] == "scan"}
    sub: dict[str, int] = {}
    scan_entries: dict[str, int] = {}
    state_in_scan = 0
    completion_hash_saves = 0
    task_off_cpu = 0
    calls = {"sync": 0, "hop": 0, "async": 0, "async_extra_steps": 0, "gen_items": 0}
    leak_ms = (
        None
        if leak is None
        else {
            "window": 0.0,
            "by_bucket": dict.fromkeys(
                (
                    "scan_open",
                    "scan_all",
                    "state_in_scan",
                    "prep",
                    "decide",
                    "settle-task",
                    "completion_hash_saves",
                ),
                0.0,
            ),
        }
    )
    for row in in_window:
        where = "loop" if row["tid"] == loop_tid else "worker"
        phase = row["phase"] or "unlabelled"
        cpu[where][phase] = cpu[where].get(phase, 0) + row["cpu_excl_ns"]
        attributed[where] += row["cpu_excl_ns"]
        if phase in DECISION_PHASES:
            key = f"{where}:{row['label'] or row['fn']}"
            sub[key] = sub.get(key, 0) + row["cpu_excl_ns"]
        if is_completion_save(row):
            completion_hash_saves += row["cpu_excl_ns"]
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
        if leak is not None:
            if row["kind"] == "async":
                allowance = leak["async"] + max(0, row["steps"] - 1) * leak["async_step"]
            elif row["kind"] == "gen":
                allowance = leak["sync"] + row["steps"] * leak["gen_item"]
            else:
                allowance = leak[row["kind"]]
            allowance /= 1000
            leak_ms["window"] += allowance
            landing_id = row["parent"]
            if landing_id is None and row["kind"] in ("hop", "async"):
                landing_id = row["ctx_parent"]
            landing = by_id.get(landing_id)
            # The residual lands in the row or in its landing parent, never both, so a bucket that
            # both belong to takes the allowance once.
            credited: set[str] = set()
            for recipient in (row, landing):
                if recipient is None:
                    continue
                recipient_phase = recipient["phase"]
                if recipient_phase == "scan":
                    credited.add("scan_all")
                    if scan_entry(recipient, by_id) == "open":
                        credited.add("scan_open")
                elif (
                    recipient_phase == "state"
                    and by_id.get(recipient["parent"], {}).get("phase") == "scan"
                ):
                    credited.add("state_in_scan")
                elif recipient_phase in ("prep", "decide", "settle-task"):
                    credited.add(recipient_phase)
                elif is_completion_save(recipient):
                    credited.add("completion_hash_saves")
            for bucket in credited:
                leak_ms["by_bucket"][bucket] += allowance
    totals = {
        p: (cpu["loop"].get(p, 0) + cpu["worker"].get(p, 0)) / MS
        for p in set(cpu["loop"]) | set(cpu["worker"])
    }
    by_at = {s["at"]: s for s in snaps}
    self_usage = document["rusage_self"]
    children = document["rusage_children"]
    pre_run = windows[0][0]["process_cpu_s"] - document["hook_process_cpu_s"] if windows else None
    post_run = (
        by_at["exit"]["process_cpu_s"] - by_at["run-end"]["process_cpu_s"]
        if "run-end" in by_at and "exit" in by_at
        else None
    )
    segments = process_segments(document, leak)
    command_leak, command_self = segments["command_leak_ms"], segments["command_self_ms"]
    return {
        **segments,
        "command_collector_bound_ms": None
        if command_leak is None or command_self is None
        else command_leak + command_self,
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
        "completion_hash_saves_ms": completion_hash_saves / MS,
        "loop_off_cpu_in_task_steps_ms": task_off_cpu / MS,
        "window_thread_ms": {k: v / MS for k, v in window_threads.items()},
        "window_self_ms": {k: v / MS for k, v in window_self.items()},
        "attributed_ms": {k: v / MS for k, v in attributed.items()},
        "unattributed_ms": {
            k: (window_threads[k] - attributed[k] - window_self[k]) / MS for k in attributed
        },
        "calls": calls,
        "leak_ms": leak_ms,
        "leak_bound_ms": None if leak_ms is None else leak_ms["window"],
        "process_window_ms": process_window * 1000,
        "process_ms": (self_usage["utime"] + self_usage["stime"]) * 1000,
        "pre_run_ms": None if pre_run is None else pre_run * 1000,
        "post_run_ms": None if post_run is None else post_run * 1000,
        "children_ms": (children["utime"] + children["stime"]) * 1000,
        "harness_cpu_ms": step["cpu_s"] * 1000,
        "harness_wall_ms": step["wall_s"] * 1000,
        "timeline": timeline(document, rows, windows, in_window, loop_tid, leak),
    }


def within(row: dict[str, Any], lo: int, hi: int) -> bool:
    return lo <= row["t0_ns"] and row["t0_ns"] + row["wall_ns"] <= hi


def path_work(
    rows: list[dict[str, Any]],
    calls: dict[str, list[dict[str, Any]]],
    bounds: tuple[int, int],
    leak: dict[str, float] | None,
) -> dict[str, Any]:
    """One envelope's path work in ms, from its listed calls in the source's order (each name with
    its matching rows; the pool start may be absent). A call counts the exclusive CPU of itself, of
    the rows nested in it on its thread, and of each thread hop it awaited with the hop's own nested
    rows. Exclusive CPU leaves out the collector's bookkeeping inside those rows, which no allowance
    covers. A call that is missing, repeated, outside the envelope, out of order or overlapping
    another leaves the path unknown."""
    problems = []
    chosen = []
    for name, found in calls.items():
        if len(found) > 1:
            problems.append(f"duplicated {name}: {len(found)}")
        elif not found:
            if name != POOL_START:
                problems.append(f"missing {name}")
        else:
            if not within(found[0], *bounds):
                problems.append(f"not contained {name}")
            chosen.append(found[0])
    observed = sorted(chosen, key=lambda r: r["t0_ns"])
    if [r["id"] for r in observed] != [r["id"] for r in chosen]:
        problems.append("order " + ", ".join(r["fn"] for r in observed))
    problems += [
        f"overlap {a['fn']} / {b['fn']}"
        for a, b in itertools.combinations(chosen, 2)
        if a["t0_ns"] < b["t0_ns"] + b["wall_ns"] and b["t0_ns"] < a["t0_ns"] + a["wall_ns"]
    ]
    if problems:
        return {**NO_PATH, "path_status": "not established: " + "; ".join(problems)}
    by_id = {r["id"]: r for r in rows}
    # Every link names a lower id, so one pass in id order settles each set below: a row's parent,
    # or a hop's asking context, is decided before the row is reached.
    ordered = sorted(by_id)

    def nested(root: dict[str, Any]) -> set[int]:
        end = root["t0_ns"] + root["wall_ns"]
        found = {root["id"]}
        for i in ordered:
            row = by_id[i]
            if (
                i > root["id"]
                and row["parent"] in found
                and row["tid"] == root["tid"]
                and within(row, root["t0_ns"], end)
            ):
                found.add(i)
        return found

    counted: set[int] = set()
    for call in chosen:
        end = call["t0_ns"] + call["wall_ns"]
        covered = nested(call)
        for i in ordered:
            hop = by_id[i]
            if (
                i not in covered
                and hop["kind"] == "hop"
                and hop["ctx_parent"] in covered
                and within(hop, call["t0_ns"], end)
            ):
                covered |= nested(hop)
        counted |= covered
    return {
        "path_work_ms": sum(by_id[i]["cpu_excl_ns"] for i in counted) / MS,
        "path_work_leak_ms": None
        if leak is None
        else sum(row_allowance(by_id[i], leak) for i in counted),
        "path_status": "established",
    }


def timeline(
    document: dict[str, Any],
    rows: list[dict],
    windows: list,
    in_window: list[dict],
    loop_tid: int | None,
    leak: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """The elapsed path of the one submitted stage, in ms of this process's clock. ``missing``
    names absent or duplicate anchors; no single submit or run window gives None."""
    submits = [r for r in rows if r["fn"] == "WorkerPool.submit"]
    if len(submits) != 1 or not windows:
        return None
    stage = submits[0]["stage"]
    submit_t = submits[0]["t0_ns"]
    run_start = windows[0][0]["perf_ns"]
    run_end = windows[-1][1]["perf_ns"]
    admitted = [
        r
        for r in rows
        if r["fn"] == "Engine._set_stage_state"
        and r["stage"] == stage
        and r["outcome"] == "PREPARING"
    ]
    preps = [
        r
        for r in rows
        if r["fn"] in ("prepare_worker_info", "add_sent_submodules") and r["stage"] == stage
    ]
    deciders = [
        r
        for r in rows
        if r["fn"] in ("settle_stage", "Engine._try_skip_in_coordinator") and r["stage"] == stage
    ]
    done = [d for d in document["future_done"] if d["submit_id"] == submits[0]["id"]]
    decision_stages = {
        r["stage"] for r in rows if r["fn"] in ("settle_stage", "Engine._try_skip_in_coordinator")
    }
    completions = collections.Counter(
        r["stage"] for r in rows if r["label"] == "emit:stage_completed"
    )
    completed = [r for r in rows if r["label"] == "emit:stage_completed" and r["stage"] == stage]
    others_completed = [
        r["t0_ns"] + r["wall_ns"]
        for r in rows
        if r["label"] == "emit:stage_completed" and r["stage"] not in (None, stage)
    ]
    missing = [
        name
        for name, found in (
            ("admission", admitted),
            ("preparation", preps),
            ("decision", deciders),
            ("other stages' completion events", others_completed),
        )
        if not found
    ]
    if len(done) != 1:
        missing.append(f"future end for submit {submits[0]['id']}: expected 1, found {len(done)}")
    for decided_stage in sorted(decision_stages | {stage}):
        count = completions[decided_stage]
        if count != 1:
            missing.append(f"stage_completed for {decided_stage}: expected 1, found {count}")
    for extra_stage in sorted(set(completions) - decision_stages, key=str):
        missing.append(f"stage_completed without a decision for {extra_stage}")
    exits = [s for s in document["snapshots"] if s["at"] == "exit"]
    if len(exits) != 1:
        missing.append(f"exit snapshot: expected 1, found {len(exits)}")
    ordered = [document["hook_perf_ns"], run_start, run_end]
    if len(exits) == 1:
        ordered.append(exits[0]["perf_ns"])
    if ordered != sorted(ordered):
        missing.append("hook / run-start / run-end / exit clock order")
    drains = [
        r
        for r in rows
        if r["fn"] == "Engine._drain_output_queue"
        and len(done) == 1
        and r["t0_ns"] + r["wall_ns"] > done[0]["perf_ns"]
    ]
    if not drains:
        missing.append("drain ending after future end")
    acquire = [
        r
        for r in rows
        if r["fn"] == "LocalFlockLockService.acquire_many"
        and r["stage"] == stage
        and (r["label"] or "").startswith("acquire-")
    ]
    if not acquire:
        missing.append("stage acquire-* label")
    if missing:
        return {"stage": stage, "incomplete": True, "missing": missing}
    done_t = done[0]["perf_ns"]
    prep_wall = sum(r["wall_ns"] for r in preps)
    decision_wall = sum(r["wall_ns"] for r in deciders)
    lock_wait = sum(
        r["wall_ns"]
        for r in rows
        if r["fn"] == "LocalFlockLockService.acquire_many" and r["stage"] == stage
    )
    pool_start = sum(
        r["wall_ns"]
        for r in rows
        if r["fn"] == "Engine._ensure_worker_pool" and r["t0_ns"] < submit_t
    )
    # Only calls that ended before the submit: a call that spans it (the run's own coroutine, a
    # settle task) cannot be clipped, since the collector keeps no step times.
    ended_before: dict[str, float] = {}
    for row in in_window:
        if row["tid"] == loop_tid and row["t0_ns"] + row["wall_ns"] <= submit_t:
            phase = row["phase"] or "unlabelled"
            ended_before[phase] = ended_before.get(phase, 0.0) + row["cpu_excl_ns"] / MS
    exit_t = exits[0]["perf_ns"]
    pool_calls = [r for r in rows if r["fn"] == POOL_START and r["t0_ns"] < submit_t]
    intervals = {
        "pre-run": [(document["hook_perf_ns"], run_start)],
        "admission": [(run_start, admitted[0]["t0_ns"])],
        "preparation and decision": [(admitted[0]["t0_ns"], submit_t)],
        "pool start": [(r["t0_ns"], r["t0_ns"] + r["wall_ns"]) for r in pool_calls],
        "execution": [(submit_t, done_t)],
        "collection": [(done_t, completed[0]["t0_ns"])],
        "drain": [(done_t, max(r["t0_ns"] + r["wall_ns"] for r in drains))],
        "tail": [(done_t, run_end)],
        "post-run": [(run_end, exit_t)],
    }
    listed = {
        name: pool_calls
        if name == POOL_START
        else [r for r in rows if r["fn"] == name and r["stage"] == stage]
        for name in PATH_CALLS[document["variant"]]
    }
    paths = {
        "preparation and decision": path_work(rows, listed, (admitted[0]["t0_ns"], submit_t), leak),
        "pool start": path_work(rows, {POOL_START: pool_calls}, intervals["pool start"][0], leak)
        if pool_calls
        else {**NO_PATH, "path_status": "no pool start"},
    }
    segments = process_segments(document, leak)
    envelopes = {}
    for name, spans in intervals.items():
        selected = (
            pool_calls
            if name == "pool start"
            else [r for r in rows if any(lo <= r["t0_ns"] < hi for lo, hi in spans)]
        )
        phases: dict[str, float] = {}
        for row in selected:
            phase = row["phase"] or "unlabelled"
            ns = row["cpu_incl_ns"] if name == "pool start" else row["cpu_excl_ns"]
            phases[phase] = phases.get(phase, 0.0) + ns / MS
        work = None if name == "execution" else sum(phases.values())
        allowance = (
            None
            if leak is None or name == "execution"
            else sum(row_allowance(r, leak) for r in selected)
        )
        if name in ("pre-run", "post-run"):
            key = "S1" if name == "pre-run" else "S3"
            work = segments["segments_ms"][key]
            allowance = None if leak is None else segments["segment_leak_ms"][key]
        envelopes[name] = {
            "wall_ms": sum(hi - lo for lo, hi in spans) / MS,
            "intervals_ns": spans,
            **paths.get(name, NO_PATH),
            "work_context_ms": work,
            "work_context_leak_ms": allowance,
            "work_context_by_phase_ms": phases,
        }
    anchors = {
        "hook": document["hook_perf_ns"],
        "run-start": run_start,
        "admission": admitted[0]["t0_ns"],
        "submit": submit_t,
        "future end": done_t,
        "stage_completed": completed[0]["t0_ns"],
        "last drain end": max(r["t0_ns"] + r["wall_ns"] for r in drains),
        "run-end": run_end,
        "exit": exit_t,
    }
    return {
        "stage": stage,
        "incomplete": False,
        "envelopes": envelopes,
        "anchor_order": [
            {"anchor": name, "perf_ns": at}
            for name, at in sorted(anchors.items(), key=lambda item: item[1])
        ],
        "t_submit_ms": (submit_t - run_start) / MS,
        "admission_ms": (admitted[0]["t0_ns"] - run_start) / MS,
        "prep_wall_ms": prep_wall / MS,
        "decision_wall_ms": decision_wall / MS,
        "lock_wait_ms": lock_wait / MS,
        "own_work_ms": sum(
            r["cpu_excl_ns"]
            for r in in_window
            if r["stage"] == stage and r["phase"] in ("prep", *DECISION_PHASES)
        )
        / MS,
        "path_ms": (submit_t - run_start) / MS,
        "path_less_pool_start_ms": (submit_t - run_start - pool_start) / MS,
        "pool_start_wall_ms": pool_start / MS,
        "execution_ms": (done_t - submit_t) / MS,
        "tail_ms": (run_end - done_t) / MS,
        "completion_tail_ms": max(0, max(others_completed) - done_t) / MS,
        "collected_ms": (completed[0]["t0_ns"] - done_t) / MS,
        "span_ms": (exit_t - document["hook_perf_ns"]) / MS,
        "run_span_ms": (exit_t - run_start) / MS,
        "loop_cpu_of_calls_ended_before_submit_ms": ended_before,
    }


def outcomes(document: dict[str, Any]) -> dict[str, Any]:
    rows = document["rows"]
    pick = lambda fn: [r for r in rows if r["fn"] == fn]  # noqa: E731
    return {
        "settle": sorted((r["stage"], r["outcome"]) for r in pick("settle_stage")),
        "skip_checks": sorted(
            (r["stage"], str(r["outcome"])) for r in pick("Engine._try_skip_in_coordinator")
        ),
        "submits": sorted(r["stage"] for r in pick("WorkerPool.submit")),
        "prepare": len(pick("prepare_worker_info")),
        "completed_stages": len({r["stage"] for r in rows if r["label"] == "emit:stage_completed"}),
        "completed_stage_names": sorted(
            (r["stage"] for r in rows if r["label"] == "emit:stage_completed"),
            key=str,
        ),
        "non_ok": sorted({(r["fn"], r["status"]) for r in rows if r["status"] != "ok"}),
        "functions": sorted({r["fn"] for r in rows}),
        "lock_decide_labels": dict(
            collections.Counter(
                r["label"]
                for r in rows
                if r["label"] and r["label"].startswith(("lock-", "decide-", "acquire-"))
            )
        ),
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
        "ensure_fingerprint": len(
            [r for r in rows if r["fn"] == "StageRegistry.ensure_fingerprint"]
        ),
        "fingerprint_computed": len([r for r in rows if r["fn"] == "until_current"]),
        "stage_records": tally("stage_records"),
        "prepare_carry": tally("prepare_worker_info"),
        "hash_file_by_phase": tally("hash_file", key=lambda r: r["phase"]),
        "hash_file_by_role": tally(
            "hash_file", key=lambda r: f"{r['phase']}/{hash_role(r, by_id)}/{hash_disposition(r)}"
        ),
        "content_reads_by_phase": tally("_hash_contents", key=lambda r: r["phase"]),
        "lock_reads": tally("StageLock.read", key=lambda r: f"{r['phase']}:{r['outcome']}"),
        "acquire": tally("LocalFlockLockService.acquire_many", key=lambda r: r["label"]),
        "acquire_wall_ms": {
            label: sum(r["wall_ns"] for r in acquire if r["label"] == label) / MS
            for label in {r["label"] for r in acquire}
        },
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
    count = int(project.split("-")[1])
    if len(set(stages)) != len(stages) or len(stages) != count:
        problems.append(f"{len(stages)} decisions over {len(set(stages))} stages")
    completed = found["completed_stage_names"]
    if len(completed) != count or completed != sorted(stages):
        problems.append(
            f"stage_completed events {len(completed)} over {len(set(completed))} stages; "
            f"missing {sorted(set(stages) - set(completed))}; "
            f"extra {sorted(set(completed) - set(stages), key=str)}; "
            f"duplicates {sorted((s for s, n in collections.Counter(completed).items() if n > 1), key=str)}"
        )
    if project.startswith("diamond-"):
        if variant == "head" and any(o != "skip:free" for _, o in settle):
            problems.append(f"head settle outcomes {sorted({o for _, o in settle})}")
        if variant == "base" and any(o != "True" for _, o in checks):
            problems.append(f"base skip checks {sorted({o for _, o in checks})}")
        if submits:
            problems.append(f"submits {submits}")
    if project.startswith("fan-"):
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
    return (
        draws[int((1 - level) / 2 * len(draws))],
        draws[int((1 + level) / 2 * len(draws)) - 1],
        undefined,
    )


def summary(values: list[float], stat=statistics.median) -> dict[str, Any]:  # noqa: ANN001
    if not values:
        return {"n": 0}
    pairs = [(v,) for v in values]
    if len(values) > 1:
        lo, hi, _ = boot(pairs, lambda sample: stat([s[0] for s in sample]))
    else:
        lo = hi = values[0]
    return {
        "n": len(values),
        "estimate": stat(values),
        "ci90": [lo, hi],
        "half_width": (hi - lo) / 2,
    }


def share(pairs: list[tuple[float, float]], statistic: str) -> dict[str, Any]:
    """A paired segment's share of its reference difference, with joint bootstrap uncertainty."""
    if not pairs:
        return {"n": 0, "se_delta": None, "detectable_distance_80": None}

    def ratio(sample: list[tuple[float, ...]]) -> float | None:
        if statistic == "ratio of sums":
            den = sum(s[1] for s in sample)
            return None if den == 0 else sum(s[0] for s in sample) / den
        den = statistics.median([s[1] for s in sample])
        return None if den == 0 else statistics.median([s[0] for s in sample]) / den

    def window(sample: list[tuple[float, ...]]) -> float:
        values = [s[1] for s in sample]
        return (
            statistics.fmean(values) if statistic == "ratio of sums" else statistics.median(values)
        )

    estimate = ratio(pairs)
    if len(pairs) > 1:
        lo, hi, undefined = boot(pairs, ratio)
        w_lo, w_hi, _ = boot(pairs, window)
    else:
        lo = hi = math.nan if estimate is None else estimate
        undefined = 0 if estimate is not None else BOOT
        w_lo = w_hi = window(pairs)
    half = (hi - lo) / 2 if math.isfinite(lo) and math.isfinite(hi) else None
    mean_den = statistics.fmean(pair[1] for pair in pairs)
    se_delta = None
    if statistic == "ratio of sums" and len(pairs) > 1 and mean_den != 0 and estimate is not None:
        # A standard error is a magnitude: a negative reference difference must not flip its sign.
        se_delta = math.sqrt(
            sum((num - estimate * den) ** 2 for num, den in pairs) / (len(pairs) * (len(pairs) - 1))
        ) / abs(mean_den)
    return {
        "n": len(pairs),
        "estimate": estimate,
        "ci90": [lo, hi],
        "half_width": half,
        "undefined_draws": undefined,
        "window_estimate": window(pairs),
        "window_ci90": [w_lo, w_hi],
        "se_delta": se_delta,
        "detectable_distance_80": None if se_delta is None else 2.487 * se_delta,
    }


def widened_share(
    observed: dict[str, Any],
    pairs: list[tuple[int, float, float]],
    numerator_bounds: dict[int, tuple[float, float]] | None,
    reference_bounds: dict[int, tuple[float, float]] | None,
    statistic: str,
) -> dict[str, Any] | None:
    if numerator_bounds is None or reference_bounds is None:
        return None
    if not pairs:
        return {**observed, "unbounded": False}
    # Independent command allowances cannot cancel: head-minus-base may shift anywhere
    # between -B_head and +B_base, for the numerator and reference independently.
    corners = [
        share(
            [
                (num + numerator_bounds[rep][ni], den + reference_bounds[rep][di])
                for rep, num, den in pairs
            ],
            statistic,
        )
        for ni, di in itertools.product((0, 1), repeat=2)
    ]
    window_ci = [
        min(c["window_ci90"][0] for c in corners),
        max(c["window_ci90"][1] for c in corners),
    ]
    unbounded = any(c["window_ci90"][0] <= 0 for c in corners)
    ci = (
        None
        if unbounded
        else [
            min(c["ci90"][0] for c in corners),
            max(c["ci90"][1] for c in corners),
        ]
    )
    return {
        **observed,
        "ci90": ci,
        "unbounded": unbounded,
        "half_width": None
        if ci is None or not all(math.isfinite(v) for v in ci)
        else (ci[1] - ci[0]) / 2,
        "window_ci90": window_ci,
        "undefined_draws": max(c["undefined_draws"] for c in corners),
    }


def bucket_rule(result: dict[str, Any]) -> str:
    if result.get("n", 0) == 0 or result.get("estimate") is None:
        return "no data"
    if result["undefined_draws"] > UNDEFINED_LIMIT:
        return f"no data: undefined on {result['undefined_draws']} of {BOOT} draws"
    if result["ci90"] is None:
        return "no data"
    lo, hi = result["ci90"]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "no data"
    if lo >= 0.5:
        return "accounts"
    if hi < 0.25:
        return "falsified"
    return "inconclusive"


def rule_parts(scan: dict[str, Any], pd: dict[str, Any]) -> dict[str, Any]:
    """A failed window gate leaves the bucket events unresolved; two accounting buckets give no
    single target even though signed shares permit both to account."""
    parts = {"limit": None, "scan": None, "pd": None, "text": "no data"}
    if scan.get("n", 0) == 0:
        return parts
    w_lo = scan["window_ci90"][0]
    if not math.isfinite(w_lo):
        return parts
    if not w_lo > 0:
        return {**parts, "limit": True, "text": "limit: no head run-window CPU excess"}
    s, p = bucket_rule(scan), bucket_rule(pd)
    if s == "accounts" and p == "accounts":
        return {
            "limit": True,
            "scan": s,
            "pd": p,
            "text": "limit: scan and preparation-plus-decision both account",
        }
    return {"limit": False, "scan": s, "pd": p, "text": f"scan {s}; preparation and decision {p}"}


def rule(scan: dict[str, Any], pd: dict[str, Any]) -> str:
    return rule_parts(scan, pd)["text"]


def wall_rule(result: dict[str, Any], reference: str = "in-process span") -> str:
    """The elapsed-share rule needs a positive reference excess before classifying a segment."""
    if result.get("n", 0) == 0:
        return "no data"
    w_lo = result["window_ci90"][0]
    if not math.isfinite(w_lo):
        return "no data"
    if not w_lo > 0:
        return f"limit: no head {reference} excess"
    outcome = bucket_rule(result)
    return {"falsified": "under a quarter"}.get(outcome, outcome)


def read_reproduction(path: pathlib.Path, status: int, project: str) -> dict[str, Any]:
    spec = scenario_for(project)
    metric = "cpu_s" if project.startswith("diamond-") else "wall_s"
    target = f"{project}/pipeline/{spec['measured']}" if spec else ""
    found = None
    outcome = None
    try:
        for line in path.read_text().splitlines():
            tokens = line.split()
            if (
                len(tokens) >= 3
                and tokens[0] in ("ok", "REGRESSION", "UNRESOLVED")
                and tokens[1:3] == [target, f"{metric}:"]
            ):
                found, outcome = line, tokens[0]
                break
    except (OSError, UnicodeError):
        pass
    return {
        "measure": f"{target} {metric}",
        "outcome": outcome,
        "line": found,
        "status": status,
        "reproduced": None if outcome is None or status == 2 else outcome == "REGRESSION",
    }


def comparison_share(
    project,
    paired,
    level,
    numerator,
    reference,
    numerator_bound,
    reference_bound,
    statistic,
    keep,
    reference_name,
    *,
    cpu=False,
):  # noqa: ANN001, ANN201
    denominator = {rep: vb - va for rep, va, vb in paired(project, level, reference, keep)}
    pairs = [
        (rep, vb - va, denominator[rep])
        for rep, va, vb in paired(project, level, numerator, keep)
        if rep in denominator
    ]
    observed = share([(num, den) for _, num, den in pairs], statistic)

    def bounds(field):  # noqa: ANN001, ANN202
        values = paired(project, level, field, keep)
        by_rep = {rep: (-vb, va) for rep, va, vb in values}
        return by_rep if all(rep in by_rep for rep, *_ in pairs) else None

    widened = widened_share(
        observed, pairs, bounds(numerator_bound), bounds(reference_bound), statistic
    )

    def outcome(value):  # noqa: ANN001, ANN202
        if value is None:
            return "no data: collector residual unknown"
        verdict = wall_rule(value, reference_name)
        return "falsified" if cpu and verdict == "under a quarter" else verdict

    return {
        "share": observed,
        "share_widened": widened,
        "outcome": outcome(observed),
        "outcome_widened": outcome(widened),
    }


def branch_claim(
    primary: dict[str, Any], branches: list[dict[str, Any]], censored: int, valid: bool
) -> dict[str, Any]:
    claim = primary["outcome"]
    same = sum(branch["outcome"] == claim for branch in branches)
    widened = sum(branch["outcome_widened"] == claim for branch in branches)
    robust = bool(branches) and same == widened == len(branches) and censored == 0
    return {
        "claim": claim,
        "outcome": claim,
        "same as primary": same,
        "same widened as primary": widened,
        "coarse branches": len(branches),
        "censored coarse pairs": censored,
        "robust": robust,
        "claim_valid": robust and valid,
    }


def segment_analysis(project, paired, censored: int, valid: bool) -> dict[str, Any]:  # noqa: ANN001
    branches = []
    for statistic, repetitions, level, self_rule in itertools.product(
        ("ratio of sums", "ratio of medians"),
        ("all", "without the first pair"),
        ("coarse", "fine"),
        ("kept", "subtracted"),
    ):
        keep = (lambda rep: True) if repetitions == "all" else (lambda rep: rep not in (0, 1))

        def value(entry, key, self_rule=self_rule):  # noqa: ANN001, ANN202
            book = entry["ledger"]
            total = book["segments_ms"][key]
            return (
                None
                if total is None
                else total - (book["segment_self_ms"][key] if self_rule == "subtracted" else 0)
            )

        def allowance(entry, key):  # noqa: ANN001, ANN202
            bounds = entry["ledger"]["segment_leak_ms"]
            return None if bounds is None else bounds[key]

        segments = {
            key: comparison_share(
                project,
                paired,
                level,
                lambda e, k=key: value(e, k),
                lambda e: value(e, "R_retained"),
                lambda e, k=key: allowance(e, k),
                lambda e: allowance(e, "R_retained"),
                statistic,
                keep,
                "R' CPU",
                cpu=True,
            )
            for key in CLAIM_SEGMENTS
        }
        branches.append(
            {
                "statistic": statistic,
                "reps": repetitions,
                "level": level,
                "collector self": self_rule,
                "segments": segments,
            }
        )
    coarse = [branch for branch in branches if branch["level"] == "coarse"]
    primary = branches[0]["segments"]

    def change(field):  # noqa: ANN001, ANN202
        return summary([vb - va for _, va, vb in paired(project, "coarse", field)])

    def full_r(entry):  # noqa: ANN001, ANN202
        values = entry["ledger"]["segments_ms"]
        return (
            None if any(values[k] is None for k in SEGMENTS) else sum(values[k] for k in SEGMENTS)
        )

    return {
        "reference": SEGMENT_REFERENCE,
        "scope": SEGMENT_SCOPE,
        "primary": primary,
        "branches": branches,
        "robustness": {
            key: branch_claim(primary[key], [b["segments"][key] for b in coarse], censored, valid)
            for key in CLAIM_SEGMENTS
        },
        "s1_context": {
            "contains_unbounded_instrumentation": True,
            "d_S1_ms": change(lambda e: e["ledger"]["segments_ms"]["S1"]),
            "d_full_R_ms": change(full_r),
            "d_harness_cpu_ms": change(lambda e: e["ledger"]["harness_cpu_ms"]),
        },
    }


def localized_cpu_target(segments: dict[str, Any], window_target: str) -> str:
    """The scoped warm-CPU localization: one segment of R' alone, else version 8's run-window
    target, else the scoped attribution limit."""
    candidates = [
        key
        for key in ("S0", "S3", "C")
        if segments["robustness"][key]["claim"] == "accounts"
        and segments["robustness"][key]["claim_valid"]
        and not any(
            row["outcome"] == "accounts" or row["outcome_widened"] == "accounts"
            for branch in segments["branches"]
            if branch["level"] == "coarse"
            for other, row in branch["segments"].items()
            if other != key
        )
    ]
    if len(candidates) == 1:
        return candidates[0]
    return window_target if window_target in WINDOW_TARGETS else SEGMENT_LIMIT


def collector_bound(entry: dict[str, Any]) -> float | None:
    book = entry["ledger"]
    if book["leak_ms"] is None:
        return None
    return sum(book["window_self_ms"].values()) + book["leak_ms"]["window"]


def envelope_analysis(project, paired, censored: int, valid: bool) -> dict[str, Any]:  # noqa: ANN001
    def field(entry, name, key):  # noqa: ANN001, ANN202
        timeline = entry["ledger"]["timeline"]
        if not timeline or timeline["incomplete"]:
            return None
        return timeline["envelopes"][name][key]

    def run_span(entry):  # noqa: ANN001, ANN202
        return (entry["ledger"]["timeline"] or {}).get("run_span_ms")

    # A call's residual and bookkeeping can fall anywhere its steps run, so every envelope and the
    # run span take the command's whole collector bound.
    def bound(entry):  # noqa: ANN001, ANN202
        return entry["ledger"]["command_collector_bound_ms"]

    branches = []
    for statistic, repetitions, level in itertools.product(
        ("ratio of sums", "ratio of medians"),
        ("all", "without the first pair"),
        ("coarse", "fine"),
    ):
        keep = (lambda rep: True) if repetitions == "all" else (lambda rep: rep not in (0, 1))
        envelopes = {}
        for name in RULE_ENVELOPES:
            wall = lambda e, n=name: field(e, n, "wall_ms")  # noqa: E731
            envelopes[name] = comparison_share(
                project, paired, level, wall, run_span, bound, bound, statistic, keep, "run span"
            )
            if name in PATH_ENVELOPES:
                envelopes[name]["corroboration"] = comparison_share(
                    project,
                    paired,
                    level,
                    lambda e, n=name: field(e, n, "path_work_ms"),
                    wall,
                    lambda e, n=name: field(e, n, "path_work_leak_ms"),
                    bound,
                    statistic,
                    keep,
                    f"{name} wall",
                )
        branches.append(
            {"statistic": statistic, "reps": repetitions, "level": level, "envelopes": envelopes}
        )
    coarse = [b for b in branches if b["level"] == "coarse"]

    def change(value):  # noqa: ANN001, ANN202
        return summary([b - a for _, a, b in paired(project, "coarse", value)])

    context = {
        "contains_unbounded_instrumentation": True,
        "d_pre_run_wall_ms": change(lambda e: field(e, "pre-run", "wall_ms")),
        "d_hook_to_exit_span_ms": change(lambda e: (e["ledger"]["timeline"] or {}).get("span_ms")),
        "d_harness_wall_ms": change(lambda e: e["ledger"]["harness_wall_ms"]),
    }
    excluded = {
        "claim": PRE_RUN_EXCLUDED,
        "outcome": PRE_RUN_EXCLUDED,
        "robust": False,
        "claim_valid": False,
    }
    envelopes = {}
    corroboration = {}
    for name in ENVELOPES:
        phase_pairs = paired(
            project, "coarse", lambda e, n=name: field(e, n, "work_context_by_phase_ms")
        )
        phases = sorted({p for _, a, b in phase_pairs for p in (*a, *b)})
        work_context = {
            phase: summary([b.get(phase, 0) - a.get(phase, 0) for _, a, b in phase_pairs])
            for phase in phases
        }
        if name not in RULE_ENVELOPES:
            envelopes[name] = {
                **excluded,
                "wall_difference_context": context["d_pre_run_wall_ms"],
                "work_context_by_phase": work_context,
            }
            corroboration[name] = dict(excluded)
            continue
        primary = branches[0]["envelopes"][name]
        envelopes[name] = {
            **{key: value for key, value in primary.items() if key != "corroboration"},
            **branch_claim(primary, [b["envelopes"][name] for b in coarse], censored, valid),
            "work_context_by_phase": work_context,
        }
        if name in PATH_ENVELOPES:
            path = primary["corroboration"]
            statuses = paired(project, "coarse", lambda e, n=name: field(e, n, "path_status"))
            # A pair whose path is unknown in either variant drops out of the path-work share, so
            # it censors the corroboration as a missing command would.
            unknown = sum(not a == b == "established" for _, a, b in statuses)
            corroboration[name] = {
                **path,
                **branch_claim(
                    path,
                    [b["envelopes"][name]["corroboration"] for b in coarse],
                    censored + unknown,
                    valid,
                ),
                "path_censored_coarse_pairs": unknown,
                "path_status_coarse": {
                    variant: dict(collections.Counter(pair[index] for pair in statuses))
                    for index, variant in ((1, "base"), (2, "head"))
                },
            }
        else:
            corroboration[name] = {
                "claim": "no path",
                "outcome": "no path",
                "robust": False,
                "claim_valid": False,
            }

    def accounts(row):  # noqa: ANN001, ANN202
        return row["outcome"] == "accounts" and row["claim_valid"]

    accounting = [name for name in RULE_ENVELOPES if accounts(envelopes[name])]

    def contains(outer, inner):  # noqa: ANN001, ANN202
        observed = paired(project, "coarse", lambda e: e["ledger"]["timeline"]["envelopes"])
        return bool(observed) and all(
            all(
                any(lo <= start and stop <= hi for lo, hi in data[outer]["intervals_ns"])
                for start, stop in data[inner]["intervals_ns"]
            )
            for _, a, b in observed
            for data in (a, b)
        )

    nested = all(contains(a, b) or contains(b, a) for a, b in itertools.combinations(accounting, 2))
    innermost = [name for name in accounting if all(contains(other, name) for other in accounting)]
    target = RUN_SPAN_LIMIT
    if innermost and nested:
        name = innermost[0]
        target = name + (
            CAUSE_SUFFIX
            if name in PATH_ENVELOPES and accounts(corroboration[name])
            else LOCALIZED_SUFFIX
        )
    return {
        "reference": RUN_SPAN_REFERENCE,
        "scope": RUN_SPAN_SCOPE,
        "envelopes": envelopes,
        "corroboration": corroboration,
        "branches": branches,
        "wall_attribution": target,
        "context": context,
    }


def score_predictions(
    project: str,
    reproduction: dict[str, Any],
    segments: dict[str, Any],
    fan: dict[str, Any],
    localized: str,
    valid: bool,
) -> dict[str, Any] | str:
    if project not in PREDICTIONS:
        return "no predictions for this project"
    claims = segments.get("robustness", {})
    envelopes = fan.get("envelopes", {})

    def accounts(rows, name):  # noqa: ANN001, ANN202
        row = rows.get(name, {})
        return row.get("claim", row.get("outcome")) == "accounts" and row.get("claim_valid", False)

    happened = {
        "reproduction": reproduction["reproduced"],
        'given reproduction: S2 is a claim-valid "accounts" of the retained CPU R\'': accounts(
            claims, "S2"
        ),
        'given reproduction: S0, S3 or C is a claim-valid "accounts" of the retained CPU R\'': any(
            accounts(claims, name) for name in ("S0", "S3", "C")
        ),
        'given reproduction: no segment is a claim-valid "accounts" of the retained CPU R\'': not any(
            accounts(claims, name) for name in CLAIM_SEGMENTS
        ),
        "given reproduction: a scoped warm-CPU localization (retained CPU R' or its run window)": localized
        in ("S0", "S3", "C", *WINDOW_TARGETS),
        'given reproduction: execution is a claim-valid "accounts" of the run span': accounts(
            envelopes, "execution"
        ),
        'given reproduction: preparation and decision is a claim-valid "accounts" of the run span': accounts(
            envelopes, "preparation and decision"
        ),
        'given reproduction: post-run is a claim-valid "accounts" of the run span': accounts(
            envelopes, "post-run"
        ),
        'given reproduction: no envelope is a claim-valid "accounts" of the run span': not any(
            accounts(envelopes, name) for name in RULE_ENVELOPES
        ),
        "given reproduction: a scoped path-work cause is named (run span)": fan.get(
            "wall_attribution", ""
        ).endswith(CAUSE_SUFFIX),
    }
    probabilities = {}
    for name, probability in PREDICTIONS[project].items():
        event = happened[name]
        reason = None
        if not valid:
            event, reason = None, "method invalid"
        elif reproduction["reproduced"] is None:
            event, reason = None, "reproduction unread"
        elif name != "reproduction" and reproduction["reproduced"] is not True:
            event, reason = None, "condition does not hold"
        probabilities[name] = {
            "p": probability,
            "happened": event,
            "brier": None if event is None else (probability - float(event)) ** 2,
            "unscored": reason,
        }
    return {"probabilities": probabilities}


def analyse_main(
    out: pathlib.Path,
    result_path: pathlib.Path,
    hook_path: pathlib.Path,
    validate_paths: dict[str, pathlib.Path],
    project: str,
    repetitions: int,
    comparison: pathlib.Path,
    comparison_status: int,
) -> int:
    scenario = scenario_for(project)
    if scenario is None:
        reason = f"project {project!r} out of scope: expected diamond-N or fan-N with N > 0"
        result_path.write_text(json.dumps({"method_checks_failed": [reason]}, indent=1))
        result_path.with_suffix(".txt").write_text(reason + "\n")
        print(reason)
        return 2
    scenarios = {project: scenario}
    expected = load_targets(hook_path)
    fine_only = {
        variant: {
            name.split(":", 1)[1]
            for name in expected[f"{variant}/fine"] - expected[f"{variant}/coarse"]
        }
        for variant in ("base", "head")
    }
    leaks = {variant: read_leak(path) for variant, path in validate_paths.items()}
    steps, malformed, cut = read_steps(out / "steps.jsonl")
    result: dict[str, Any] = {
        "rows": len(steps),
        "malformed_rows": malformed,
        "cut_final_row": cut,
        "planned_rows": 0,
        "leak_us": leaks,
    }
    global_failures: list[str] = []
    scenario_failures: dict[str, list[str]] = {project: [] for project in scenarios}
    if malformed:
        global_failures.append(f"M6 steps: {malformed} malformed rows")
    for variant, leak in leaks.items():
        if leak is None:
            global_failures.append(f"M7 {variant}: the collector residual is unreadable")
    keyed: dict[tuple[str, str, int, str], list[dict[str, Any]]] = {}
    for s in steps:
        keyed.setdefault((s["project"], s["kind"], s["rep"], s["variant"]), []).append(s)
    planned_keys = {
        (project, kind, rep, variant)
        for project, spec in scenarios.items()
        for kind in (*spec["history"], spec["measured"])
        for rep in range(repetitions)
        for variant in ("base", "head")
    }
    duplicates = sorted(str(k) for k, found in keyed.items() if len(found) > 1)
    unplanned = sorted(str(k) for k in keyed if k not in planned_keys)
    if duplicates:
        global_failures.append(f"M6 steps: {len(duplicates)} planned rows appear more than once")
    if unplanned:
        global_failures.append(f"M6 steps: {len(unplanned)} unplanned rows")
    result["duplicate_rows"] = duplicates
    result["unplanned_rows"] = unplanned
    present = {k: found[0] for k, found in keyed.items() if len(found) == 1}
    exclusions: dict[str, list[str]] = {}
    commands: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    counts: dict[str, int] = {}
    for project, spec in scenarios.items():
        planned_history = [
            (project, kind, rep, v)
            for kind in spec["history"]
            for rep in range(repetitions)
            for v in ("base", "head")
        ]
        result["planned_rows"] += len(planned_history) + 2 * repetitions
        missing_history = [k for k in planned_history if k not in present]
        # The harness kills a command's leftover processes and counts none of their CPU, and CI's
        # logs show one leftover after every command that starts the pool: counted, not a failure.
        bad_history = [
            k
            for k in planned_history
            if k in present and (present[k]["exit_code"] or present[k]["level"] != "plain")
        ]
        if missing_history or bad_history:
            scenario_failures[project].append(
                f"M5 {project}: history commands missing or duplicated {len(missing_history)}, failed {len(bad_history)}"
            )
        for rep in range(repetitions):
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
                        reasons.append(
                            f"E9 row identity: level {step['level']}, position {step['position']}"
                        )
                    if step["exit_code"] != 0:
                        reasons.append("E1 exit")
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
    for project in scenarios:
        for level, variant in itertools.product(("coarse", "fine"), ("base", "head")):
            n = sum(
                1
                for k, e in commands.items()
                if k[0] == project and k[3] == level and k[1] == variant and e["excluded"]
            )
            planned = sum(level_for(rep) == level for rep in range(repetitions))
            if n > planned // 6:
                scenario_failures[project].append(
                    f"M4 {project}/{level}/{variant}: {n} of {planned} instrumented commands excluded or missing"
                )
    failed_checks = global_failures + [
        failure for failures in scenario_failures.values() for failure in failures
    ]

    def paired(
        project: str, level: str, field, keep=lambda rep: True
    ) -> list[tuple[int, float, float]]:  # noqa: ANN001
        out_pairs = []
        for rep in range(repetitions):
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
        return total + (
            book["state_in_scan_ms"] if scan_def == "all passes + nested state" else 0.0
        )

    def pd_of(entry: dict[str, Any], decision: str) -> float:
        book = entry["ledger"]
        phases = book["phase_ms"]
        return (
            phases.get("prep", 0.0)
            + phases.get("decide", 0.0)
            + (0.0 if decision == "decide only" else phases.get("settle-task", 0.0))
            + (book["completion_hash_saves_ms"] if decision == DECISION_DEFS[2] else 0.0)
        )

    def window_of(entry: dict[str, Any], remove_self: bool) -> float:
        book = entry["ledger"]
        total = book["window_thread_ms"]["loop"] + book["window_thread_ms"]["worker"]
        return total - (
            book["window_self_ms"]["loop"] + book["window_self_ms"]["worker"]
            if remove_self
            else 0.0
        )

    def shares(
        project: str, level: str, keep, statistic: str, self_rule: str, decision: str, scan_def: str
    ) -> dict[str, Any]:  # noqa: ANN001
        w = paired(project, level, lambda e: window_of(e, self_rule == "subtracted"), keep)
        s = paired(project, level, lambda e: scan_of(e, scan_def), keep)
        p = paired(project, level, lambda e: pd_of(e, decision), keep)
        by_rep_w = {rep: vb - va for rep, va, vb in w}
        scan_pairs = [(rep, vb - va, by_rep_w[rep]) for rep, va, vb in s if rep in by_rep_w]
        pd_pairs = [(rep, vb - va, by_rep_w[rep]) for rep, va, vb in p if rep in by_rep_w]
        scan = share([(num, den) for _, num, den in scan_pairs], statistic)
        pd = share([(num, den) for _, num, den in pd_pairs], statistic)

        def bound_of(entry: dict[str, Any], bucket: str) -> float | None:
            leak = entry["ledger"]["leak_ms"]
            if leak is None:
                return None
            if bucket == "window":
                return leak["window"]
            buckets = leak["by_bucket"]
            if bucket == "scan":
                if scan_def == "non-full passes":
                    return buckets["scan_open"]
                return buckets["scan_all"] + (
                    buckets["state_in_scan"] if scan_def == "all passes + nested state" else 0.0
                )
            return (
                buckets["prep"]
                + buckets["decide"]
                + (buckets["settle-task"] if decision != "decide only" else 0.0)
                + (buckets["completion_hash_saves"] if decision == DECISION_DEFS[2] else 0.0)
            )

        bounds = {
            bucket: None
            if any(leaks.get(v) is None for v in ("base", "head"))
            else {
                rep: (-vb, va)
                for rep, va, vb in paired(
                    project, level, lambda e, bucket=bucket: bound_of(e, bucket), keep
                )
            }
            for bucket in ("scan", "pd", "window")
        }
        scan_widened = widened_share(scan, scan_pairs, bounds["scan"], bounds["window"], statistic)
        pd_widened = widened_share(pd, pd_pairs, bounds["pd"], bounds["window"], statistic)
        parts = rule_parts(scan, pd)
        return {
            "scan_share": scan,
            "prep_decision_share": pd,
            "scan_share_widened": scan_widened,
            "prep_decision_share_widened": pd_widened,
            "d_scan_ms": summary(diffs(s)),
            "d_prep_decision_ms": summary(diffs(p)),
            "d_window_ms": summary(diffs(w)),
            "rule": parts["text"],
            "rule_parts": parts,
            "rule_widened": (
                "no data: collector residual unknown"
                if scan_widened is None or pd_widened is None
                else rule(scan_widened, pd_widened)
            ),
            "rule_widened_parts": (
                None
                if scan_widened is None or pd_widened is None
                else rule_parts(scan_widened, pd_widened)
            ),
        }

    branches = []
    primary: dict[str, Any] = {}
    for project in scenarios:
        for choice in itertools.product(
            ("ratio of sums", "ratio of medians"),
            ("all", "without the first pair"),
            ("coarse", "fine"),
            ("kept", "subtracted"),
            DECISION_DEFS,
            SCAN_DEFS,
        ):
            statistic, reps, level, self_rule, decision, scan_def = choice
            keep = (lambda rep: True) if reps == "all" else (lambda rep: rep not in (0, 1))
            row = {
                "project": project,
                "statistic": statistic,
                "reps": reps,
                "level": level,
                "collector self": self_rule,
                "decision": decision,
                "scan": scan_def,
                **shares(project, level, keep, statistic, self_rule, decision, scan_def),
            }
            branches.append(row)
            if choice == PRIMARY:
                primary[project] = row
    result["primary"] = primary
    result["branches"] = branches

    censored = {}
    for project in scenarios:
        planned = [rep for rep in range(repetitions) if level_for(rep) == "coarse"]
        complete = {rep for rep, *_ in paired(project, "coarse", lambda e: window_of(e, False))}
        k = len([rep for rep in planned if rep not in complete])
        censored[project] = {
            "coarse pairs planned": len(planned),
            "excluded or missing": k,
            "bounds": "none: a CPU difference has no admissible bound, so the result covers the observed pairs only"
            if k
            else "all pairs observed",
        }
    result["censoring"] = censored

    def bucket_claim(parts: dict[str, Any] | None, bucket: str) -> str:
        """One bucket's outcome in one branch: a window limit and "no data" are shared by both
        buckets; the both-account limit is applied to the primary claim, not here."""
        if parts is None or parts["limit"] is None:
            return "no data"
        if parts["limit"] and parts[bucket] is None:
            return "window limit"
        return parts[bucket]

    # Each bucket's claim is judged over every coarse branch: a branch that only changes the other
    # bucket's definition must not void it.
    robustness = {}
    for project, row in primary.items():
        coarse = [b for b in branches if b["project"] == project and b["level"] == "coarse"]
        k = censored[project]["excluded or missing"]
        entry: dict[str, Any] = {"coarse branches": len(coarse), "censored coarse pairs": k}
        for bucket in ("scan", "pd"):
            claim = bucket_claim(row["rule_parts"], bucket)
            same = sum(bucket_claim(b["rule_parts"], bucket) == claim for b in coarse)
            same_widened = sum(
                bucket_claim(b["rule_widened_parts"], bucket) == claim for b in coarse
            )
            robust = same == len(coarse) and same_widened == len(coarse) and k == 0
            entry[bucket] = {
                "claim": claim,
                "same as primary": same,
                "same widened as primary": same_widened,
                "robust": robust,
                "claim_valid": robust and not global_failures and not scenario_failures[project],
            }
        entry["both_buckets_robust"] = entry["scan"]["robust"] and entry["pd"]["robust"]
        entry["both_buckets_claim_valid"] = (
            entry["scan"]["claim_valid"] and entry["pd"]["claim_valid"]
        )
        robustness[project] = entry
    result["robustness"] = robustness

    # The per-part differences are context, never a target: the variants put the same work in
    # different phases (the head fingerprints in prep, the base in a decide hop; the head's decision
    # coroutine is settle-task, the base's is decide; the head's cached-stage hash saves sit apart).
    # Each is a mean paired difference, widened like the shares: the true head-minus-base difference
    # lies in [d - B_head, d + B_base], with B the command's allowance credited to that bucket.
    part_fields = {
        "prep": ("prep", lambda e: e["ledger"]["phase_ms"].get("prep", 0.0)),
        "decide": ("decide", lambda e: e["ledger"]["phase_ms"].get("decide", 0.0)),
        "settle-task": ("settle-task", lambda e: e["ledger"]["phase_ms"].get("settle-task", 0.0)),
        "completion hash saves": (
            "completion_hash_saves",
            lambda e: e["ledger"]["completion_hash_saves_ms"],
        ),
    }
    residual_known = all(leaks.get(v) is not None for v in ("base", "head"))

    def part_difference(project: str, field, bucket: str, keep) -> dict[str, Any]:  # noqa: ANN001
        pairs = paired(project, "coarse", field, keep)
        raw = summary(diffs(pairs), stat=statistics.fmean)
        if not residual_known or not pairs:
            return {**raw, "widened_ci90": None}
        bounds = {
            rep: (va, vb)
            for rep, va, vb in paired(
                project, "coarse", lambda e: e["ledger"]["leak_ms"]["by_bucket"][bucket], keep
            )
        }
        low = summary([vb - va - bounds[rep][1] for rep, va, vb in pairs], stat=statistics.fmean)
        high = summary([vb - va + bounds[rep][0] for rep, va, vb in pairs], stat=statistics.fmean)
        return {**raw, "widened_ci90": [low["ci90"][0], high["ci90"][1]]}

    repair_targets: dict[str, Any] = {}
    for project, row in primary.items():
        parts_by_branch = {
            reps: {
                name: part_difference(project, field, bucket, keep)
                for name, (bucket, field) in part_fields.items()
            }
            for reps, keep in (
                ("all", lambda rep: True),
                ("without the first pair", lambda rep: rep not in (0, 1)),
            )
        }
        # Rule 3 holds in every branch: a coarse branch, raw or widened, in which both buckets
        # account gives no single target, so it blocks the target here too.
        both_account = sum(
            1
            for b in branches
            if b["project"] == project and b["level"] == "coarse"
            for p in (b["rule_parts"], b["rule_widened_parts"])
            if p is not None and p["limit"] and p["scan"] == p["pd"] == "accounts"
        )
        target = RUN_WINDOW_LIMIT
        parts = row["rule_parts"]
        if parts["limit"] is False and both_account == 0:
            if parts["scan"] == "accounts" and robustness[project]["scan"]["claim_valid"]:
                target = "readiness scanning"
            elif parts["pd"] == "accounts" and robustness[project]["pd"]["claim_valid"]:
                target = "preparation and decision"
        repair_targets[project] = {
            "target": target,
            "both_account_coarse_rules": both_account,
            "part_differences_context": parts_by_branch,
        }
    result["run_window_localization"] = {
        project: {"scope": "the run-window CPU only; not repair authority", **entry}
        for project, entry in repair_targets.items()
    }

    strata = {}
    for project in scenarios:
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
        "window_self_ms": lambda e: e["ledger"]["window_self_ms"]["loop"]
        + e["ledger"]["window_self_ms"]["worker"],
        "leak_bound_ms": lambda e: e["ledger"]["leak_bound_ms"],
        "loop_off_cpu_in_task_steps_ms": lambda e: e["ledger"]["loop_off_cpu_in_task_steps_ms"],
        "completion_hash_saves_ms": lambda e: e["ledger"]["completion_hash_saves_ms"],
    }
    with_ledger = [e for e in commands.values() if "ledger" in e]
    for phase in sorted({p for e in with_ledger for p in e["ledger"]["phase_ms"]}):
        measures[f"phase:{phase}"] = lambda e, p=phase: e["ledger"]["phase_ms"].get(p, 0.0)
    for entry_label in sorted({p for e in with_ledger for p in e["ledger"]["scan_by_entry_ms"]}):
        measures[f"scan entry:{entry_label}"] = lambda e, p=entry_label: e["ledger"][
            "scan_by_entry_ms"
        ].get(p, 0.0)
    for sub in sorted({s for e in with_ledger for s in e["ledger"]["decision_sub_ms"]}):
        measures[f"decision:{sub}"] = lambda e, s=sub: e["ledger"]["decision_sub_ms"].get(s, 0.0)
    result["paired_measures"] = {
        f"{project}/{level}/{name}": summary(diffs(paired(project, level, field)))
        for project in scenarios
        for level in ("coarse", "fine")
        for name, field in measures.items()
    }

    def tl(name: str):  # noqa: ANN202
        return lambda e: (e["ledger"]["timeline"] or {}).get(name)

    fan_project = project if project.startswith("fan-") else ""
    fan: dict[str, Any] = {
        name: summary(diffs(paired(fan_project, "coarse", tl(name)))) for name in FAN_FIELDS
    }
    ended_phases = sorted(
        {
            p
            for e in with_ledger
            if e["ledger"]["timeline"] and not e["ledger"]["timeline"]["incomplete"]
            for p in e["ledger"]["timeline"]["loop_cpu_of_calls_ended_before_submit_ms"]
        }
    )
    fan["loop_cpu_of_calls_ended_before_submit_ms"] = {
        p: summary(
            diffs(
                paired(
                    fan_project,
                    "coarse",
                    lambda e, p=p: e["ledger"]["timeline"][
                        "loop_cpu_of_calls_ended_before_submit_ms"
                    ].get(p, 0.0),
                )
            )
        )
        for p in ended_phases
    }

    def fan_share(
        field: str, reference: str, statistic: str, keep
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:  # noqa: ANN001
        denominator = {
            rep: vb - va for rep, va, vb in paired(fan_project, "coarse", tl(reference), keep)
        }
        segment = paired(fan_project, "coarse", tl(field), keep)
        pairs = [(rep, vb - va, denominator[rep]) for rep, va, vb in segment if rep in denominator]
        observed = share([(num, den) for _, num, den in pairs], statistic)
        bounds = (
            None
            if any(leaks.get(v) is None for v in ("base", "head"))
            else {
                rep: (-vb, va)
                for rep, va, vb in paired(fan_project, "coarse", collector_bound, keep)
            }
        )
        return observed, widened_share(observed, pairs, bounds, bounds, statistic)

    fan_rule_names = ("path", "own_work", "completion_tail")
    fan_branches = []
    for statistic, reps in itertools.product(
        ("ratio of sums", "ratio of medians"), ("all", "without the first pair")
    ):
        keep = (lambda rep: True) if reps == "all" else (lambda rep: rep not in (0, 1))
        branch: dict[str, Any] = {"statistic": statistic, "reps": reps}
        for name in fan_rule_names:
            reference = "path_ms" if name == "own_work" else "span_ms"
            reference_name = "elapsed path" if name == "own_work" else "in-process span"
            observed, widened = fan_share(f"{name}_ms", reference, statistic, keep)
            branch[f"{name}_share"] = observed
            branch[f"{name}_share_widened"] = widened
            branch[f"rule_{name}"] = wall_rule(observed, reference_name)
            branch[f"rule_{name}_widened"] = (
                "no data: collector residual unknown"
                if widened is None
                else wall_rule(widened, reference_name)
            )
        fan_branches.append(branch)
    fan["branches"] = fan_branches
    fan["version8_rules_scope"] = VERSION8_RULES_SCOPE
    for name in fan_rule_names:
        fan[f"rule_{name}"] = fan_branches[0][f"rule_{name}"]
        fan[f"rule_{name}_widened"] = fan_branches[0][f"rule_{name}_widened"]
    fan_censored = censored.get(fan_project, {}).get("excluded or missing", 0)
    fan["robust"] = {
        name: fan_censored == 0
        and all(
            b[f"rule_{name}"] == fan[f"rule_{name}"]
            and b[f"rule_{name}_widened"] == fan[f"rule_{name}"]
            for b in fan_branches
        )
        for name in fan_rule_names
    }
    fan["claim_valid"] = {
        name: robust and not global_failures and not scenario_failures.get(fan_project, [])
        for name, robust in fan["robust"].items()
    }
    valid = not global_failures and not scenario_failures[project]
    segments = segment_analysis(project, paired, censored[project]["excluded or missing"], valid)
    localized = (
        localized_cpu_target(segments, repair_targets[project]["target"])
        if project.startswith("diamond-")
        else "not applicable"
    )
    segments["scoped_localization"] = localized
    result["process_segments"] = segments
    envelope_result = {
        "reference": RUN_SPAN_REFERENCE,
        "scope": RUN_SPAN_SCOPE,
        "envelopes": {},
        "corroboration": {},
        "branches": [],
        "wall_attribution": RUN_SPAN_LIMIT,
    }
    if fan_project:
        envelope_result = envelope_analysis(fan_project, paired, fan_censored, valid)
    result["fan_envelopes"] = envelope_result
    fan["wall_attribution"] = envelope_result["wall_attribution"]
    result["fan_edit_timeline"] = fan
    result["full_scope_attribution"] = FULL_SCOPE_ATTRIBUTION
    reproduction = read_reproduction(comparison, comparison_status, project)
    result["reproduction"] = reproduction
    result["prediction_scores"] = {
        project: score_predictions(
            project, reproduction, segments, envelope_result, localized, valid
        ),
    }
    result["plain_paired_ms"] = {
        f"{project}/{field}": summary(
            diffs(paired(project, "plain", lambda e, f=field: e["step"][f] * 1000))
        )
        for project in scenarios
        for field in ("cpu_s", "wall_s")
    }
    overhead = {}
    for project, variant, level, field in itertools.product(
        scenarios, ("base", "head"), ("coarse", "fine"), ("cpu_s", "wall_s")
    ):

        def values(lv: str, project=project, variant=variant, field=field) -> list[float]:  # noqa: ANN001
            return [
                e["step"][field] * 1000
                for k, e in commands.items()
                if k[0] == project and k[1] == variant and k[3] == lv and not e["excluded"]
            ]

        inst, plain = values(level), values("plain")
        if inst and plain:
            overhead[f"{project}/{variant}/{level}/{field}"] = {
                "instrumented_median": statistics.median(inst),
                "plain_median": statistics.median(plain),
                "difference": statistics.median(inst) - statistics.median(plain),
                "n": [len(inst), len(plain)],
            }
    result["collector_overhead_ms"] = overhead
    inflation = {}
    for project, variant in itertools.product(scenarios, ("base", "head")):

        def valid(lv: str, project=project, variant=variant) -> list[dict[str, Any]]:  # noqa: ANN001
            return [
                e
                for k, e in commands.items()
                if k[0] == project and k[1] == variant and k[3] == lv and not e["excluded"]
            ]

        fine_cmds, coarse_cmds = valid("fine"), valid("coarse")
        if fine_cmds and coarse_cmds:
            calls = statistics.median(
                sum(n for fn, n in e["fn_counts"].items() if fn in fine_only[variant])
                for e in fine_cmds
            )
            d_cpu_ms = (
                statistics.median(e["step"]["cpu_s"] for e in fine_cmds)
                - statistics.median(e["step"]["cpu_s"] for e in coarse_cmds)
            ) * 1000
            inflation[f"{project}/{variant}"] = {
                "fine-only calls per command (median)": calls,
                "harness CPU, fine less coarse (medians), ms": d_cpu_ms,
                "us per fine-only call": d_cpu_ms * 1000 / calls if calls else None,
            }
    result["fine_per_call_inflation"] = inflation
    result["fine_counts"] = {str(k): e["fine"] for k, e in commands.items() if "fine" in e}
    result["outcomes"] = {str(k): e["outcomes"] for k, e in commands.items() if "outcomes" in e}
    result["ledgers"] = {str(k): e["ledger"] for k, e in commands.items() if "ledger" in e}
    leftovers = {}
    for kind in sorted({s["kind"] for s in steps}):
        by_variant = {
            variant: collections.Counter(
                s["leftover_procs"] for s in steps if s["kind"] == kind and s["variant"] == variant
            )
            for variant in ("base", "head")
        }
        leftovers[kind] = {
            variant: {
                "commands": sum(counts.values()),
                "processes": sum(n * count for n, count in counts.items()),
                "counts": dict(sorted(counts.items())),
            }
            for variant, counts in by_variant.items()
        }
        leftovers[kind]["parity"] = by_variant["base"] == by_variant["head"]
    result["leftover_processes"] = leftovers
    result["method_checks_failed"] = failed_checks
    result["method_checks_global_failed"] = global_failures
    result["method_checks_scenario_failed"] = scenario_failures
    result_path.write_text(json.dumps(result, indent=1, default=str))
    lines = []
    if global_failures:
        lines.append("METHOD INVALID (all scenarios): " + "; ".join(global_failures))
    for project, failures in scenario_failures.items():
        if failures:
            lines.append(f"METHOD INVALID for {project}: " + "; ".join(failures))
    lines += [
        f"rows {len(steps)} of {result['planned_rows']} planned; malformed {malformed}; cut final row {cut}; duplicate {len(duplicates)}; unplanned {len(unplanned)}",
        f"exclusions {len(exclusions)}",
    ]
    lines.append(f"reproduction: {json.dumps(reproduction)}")
    lines.append(f"SEGMENT reference: {segments['reference']}; scope: {segments['scope']}")
    for key, claim in segments["robustness"].items():
        lines.append(
            f"SEGMENT {key}: {claim['claim']}; robust {claim['robust']}; claim_valid {claim['claim_valid']}"
        )
    lines.append(f"S1 context (no claim), head minus base: {json.dumps(segments['s1_context'])}")
    lines.append(f"scoped warm-CPU localization (retained CPU R' or its run window): {localized}")
    if envelope_result["envelopes"]:
        lines.append(
            f"ENVELOPE reference: {envelope_result['reference']}; scope: {envelope_result['scope']}"
        )
    for name, envelope in envelope_result["envelopes"].items():
        work = envelope_result["corroboration"][name]
        lines.append(
            f"ENVELOPE {name}: {envelope['outcome']}; robust {envelope['robust']}; "
            f"claim_valid {envelope['claim_valid']}; corroboration {work['outcome']}; "
            f"robust {work['robust']}; claim_valid {work['claim_valid']}"
        )
    if "context" in envelope_result:
        context = json.dumps(envelope_result["context"])
        lines.append(f"pre-run context (no rule), head minus base: {context}")
    for project, row in primary.items():
        lines.append(
            f"PRIMARY {project}: {row['rule']}; rule_widened {row['rule_widened']}; "
            f"scan claim {robustness[project]['scan']['claim']} robust {robustness[project]['scan']['robust']} "
            f"(claim_valid {robustness[project]['scan']['claim_valid']}); "
            f"preparation and decision claim {robustness[project]['pd']['claim']} robust {robustness[project]['pd']['robust']} "
            f"(claim_valid {robustness[project]['pd']['claim_valid']})"
        )
        lines.append(f"  scan share {row['scan_share']}")
        lines.append(f"  prep+decision share {row['prep_decision_share']}")
        lines.append(f"  widened scan share {row['scan_share_widened']}")
        lines.append(f"  widened prep+decision share {row['prep_decision_share_widened']}")
        lines.append(f"  scoped run-window localization {repair_targets[project]}")
    for name, row in strata.items():
        lines.append(f"STRATUM {name}: {row['rule']}")
    for name in fan_rule_names:
        lines.append(
            f"context only: FAN share rule_{name}: {fan[f'rule_{name}']}; "
            f"widened {fan[f'rule_{name}_widened']}; "
            f"robust {fan['robust'][name]}; claim_valid {fan['claim_valid'][name]}"
        )
    lines.append(f"FAN wall attribution: {fan['wall_attribution']}")
    lines.append(f"fan edit timeline: {json.dumps({k: fan[k] for k in FAN_FIELDS}, default=str)}")
    lines.append(f"full-scope attribution: {FULL_SCOPE_ATTRIBUTION}")
    result_path.with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 2 if failed_checks else 0


def instrumented(
    out: pathlib.Path,
    step: dict[str, Any],
    entry: dict[str, Any],
    expected: dict[str, set[str]],
    leak: dict[str, float] | None,
) -> list[str]:
    """The record checks of one instrumented command; fills its ledger, outcomes and counts."""
    if len(step["records"]) != 1:
        return [f"E2 records {len(step['records'])}"]
    document = read_record(out / step["record_dir"] / step["records"][0])
    if document is None:
        return ["E2 unreadable record"]
    tag = f"{step['project']}/{step['kind']}/{step['rep']}"
    if (document["variant"], document["level"], document["tag"]) != (
        step["variant"],
        step["level"],
        tag,
    ):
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
            if (
                book["attributed_ms"][where] + book["window_self_ms"][where]
                > book["window_thread_ms"][where] * 1.05 + 1
            ):
                reasons.append(f"E7 {where} attributed beyond its threads' CPU")
        if step["project"].startswith("fan-"):
            path = book["timeline"]
            if path is None or path["incomplete"]:
                reasons.append(
                    f"E8 path anchors invalid {(path or {}).get('missing', 'no single submit or run window')}"
                )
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
    steps, malformed, _ = read_steps(out / "steps.jsonl")
    checks = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    planned = {
        (v, k, r, lv)
        for v in ("base", "head")
        for k, r, lv in (
            ("cold", 0, "plain"),
            ("warm", 0, "fine"),
            ("touch", 1, "fine"),
            ("warm", 2, "coarse"),
        )
    }
    got = [(s["variant"], s["kind"], s["rep"], s["level"]) for s in steps]
    check("no malformed rows", malformed == 0, malformed)
    check("exactly the 8 planned rows", sorted(got) == sorted(planned), got)
    check(
        "every command exits 0",
        bool(steps) and all(s["exit_code"] == 0 for s in steps),
        [s["exit_code"] for s in steps],
    )
    need = {
        "head": {
            "Engine._start_ready_pass",
            "Engine._settle_and_dispatch",
            "settle_stage",
            "_Settle._locked",
            "_Settle._decide",
            "LocalFlockLockService.acquire_many",
            "run_sync",
            "prepare_worker_info",
        },
        "base": {
            "Engine._start_ready_stages",
            "Engine._try_skip_in_coordinator",
            "LocalFlockLockService.acquire_many",
            "run_sync",
        },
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
        check(
            f"{tag} record identity",
            (document["variant"], document["level"], document["tag"])
            == (step["variant"], step["level"], f"chain-10/{step['kind']}/{step['rep']}"),
            [document["variant"], document["level"], document["tag"]],
        )
        try:
            found = outcomes(document)
            installed = set(document["installed"])
            want = expected[f"{step['variant']}/{step['level']}"]
            check(f"{tag} installed set", installed == want, sorted(want ^ installed))
            rows = document["rows"]
            check(f"{tag} every record ended", all(r["end"] > r["id"] for r in rows))
            check(f"{tag} ids unique", len({r["id"] for r in rows}) == len(rows))
            check(f"{tag} no open call", not document["open_calls"], document["open_calls"][:5])
            check(
                f"{tag} key functions recorded",
                need[step["variant"]] <= set(found["functions"]),
                sorted(need[step["variant"]] - set(found["functions"])),
            )
            book = ledger(document, step, None)
            check(
                f"{tag} one run window",
                book["windows"] >= 1 and book["window_marks"][0] == book["window_marks"][1],
                book["window_marks"],
            )
            check(
                f"{tag} thread clocks readable",
                book["unreadable_clocks"] == 0,
                book["unreadable_clocks"],
            )
            for where in ("loop", "worker"):
                check(
                    f"{tag} {where} ledger bound",
                    book["attributed_ms"][where] + book["window_self_ms"][where]
                    <= book["window_thread_ms"][where] * 1.05 + 1,
                    [
                        book["attributed_ms"][where],
                        book["window_self_ms"][where],
                        book["window_thread_ms"][where],
                    ],
                )
            check(
                f"{tag} scan CPU recorded",
                book["loop_phase_ms"].get("scan", 0) > 0,
                book["loop_phase_ms"],
            )
            check(
                f"{tag} scan entries labelled",
                "unlabelled" not in book["scan_by_entry_ms"],
                book["scan_by_entry_ms"],
            )
            decisions = found["settle"] if step["variant"] == "head" else found["skip_checks"]
            decision_stages = [stage for stage, _ in decisions]
            check(
                f"{tag} exactly one completion event per decision stage",
                len(decision_stages) == len(set(decision_stages)) == 10
                and found["completed_stage_names"] == sorted(decision_stages),
                {"decisions": decision_stages, "completions": found["completed_stage_names"]},
            )
            if step["kind"] == "warm":
                if step["variant"] == "head":
                    check(
                        f"{tag} ten settles skip",
                        [o for _, o in found["settle"]] == ["skip:free"] * 10,
                        found["settle"],
                    )
                    check(f"{tag} ten prepares", found["prepare"] == 10, found["prepare"])
                else:
                    check(
                        f"{tag} ten skip checks skip",
                        [o for _, o in found["skip_checks"]] == ["True"] * 10,
                        found["skip_checks"],
                    )
                check(f"{tag} no submit", not found["submits"], found["submits"])
            if step["kind"] == "touch":
                check(f"{tag} ten submits", len(found["submits"]) == 10, found["submits"])
                check(
                    f"{tag} ten futures done",
                    len(document["future_done"]) == 10,
                    len(document["future_done"]),
                )
                if step["variant"] == "head":
                    check(
                        f"{tag} ten settles run",
                        [o for _, o in found["settle"]] == ["run:held"] * 10,
                        found["settle"],
                    )
                else:
                    check(
                        f"{tag} ten skip checks miss",
                        [o for _, o in found["skip_checks"]] == ["False"] * 10,
                        found["skip_checks"],
                    )
                check(
                    f"{tag} decision CPU on a worker thread",
                    sum(v for k, v in book["worker_phase_ms"].items() if k in DECISION_PHASES) > 0,
                    book["worker_phase_ms"],
                )
            if step["level"] == "fine":
                counts = fine_counts(document)
                check(
                    f"{tag} readiness checks recorded",
                    sum(counts["can_start"].values()) >= 10,
                    counts["can_start"],
                )
                if step["variant"] == "head":
                    check(
                        f"{tag} hashes recorded",
                        sum(counts["hash_file_by_phase"].values()) > 0,
                        counts["hash_file_by_phase"],
                    )
                    check(
                        f"{tag} dependency hashes carry their role",
                        any("/dependency/" in key for key in counts["hash_file_by_role"]),
                        counts["hash_file_by_role"],
                    )
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
            ZeroDivisionError,
            OverflowError,
        ) as exc:
            check(f"{tag} record content", False, f"{type(exc).__name__}: {exc}")
    passed = all(c["pass"] for c in checks)
    result_path.write_text(json.dumps({"passed": passed, "checks": checks}, indent=1, default=str))
    for c in checks:
        print(("PASS" if c["pass"] else "FAIL"), c["check"], "" if c["pass"] else c["detail"])
    return 0 if passed else 30


def analyse_control_fan(
    out: pathlib.Path, result_path: pathlib.Path, hook_path: pathlib.Path
) -> int:
    """Check the single-submit timeline on the separate fan-10 control."""
    expected = load_targets(hook_path)
    steps, malformed, _ = read_steps(out / "steps.jsonl")
    checks = []

    def check(name: str, ok: bool, detail: object = None) -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    planned = {
        ("fan-10", variant, kind, 0, level, position)
        for variant, position in (("base", 0), ("head", 1))
        for kind, level in (("cold", "plain"), ("edit", "coarse"))
    }
    got = [
        (s["project"], s["variant"], s["kind"], s["rep"], s["level"], s["position"]) for s in steps
    ]
    check("no malformed rows", malformed == 0, malformed)
    check("exactly the 4 planned rows", sorted(got) == sorted(planned), got)
    check(
        "every command exits 0",
        bool(steps) and all(s["exit_code"] == 0 for s in steps),
        [s["exit_code"] for s in steps],
    )
    for step in steps:
        if step["level"] != "coarse":
            continue
        tag = f"{step['variant']}/{step['kind']}-{step['rep']}/{step['level']}"
        check(
            f"{tag} summary 1 ran / 9 cached",
            (step["ran"], step["cached"]) == (1, 9),
            [step["ran"], step["cached"]],
        )
        check(f"{tag} one record", len(step["records"]) == 1, step["records"])
        if len(step["records"]) != 1:
            continue
        document = read_record(out / step["record_dir"] / step["records"][0])
        check(f"{tag} record readable", document is not None)
        if document is None:
            continue
        check(
            f"{tag} record identity",
            (document["variant"], document["level"], document["tag"])
            == (step["variant"], "coarse", "fan-10/edit/0"),
            [document["variant"], document["level"], document["tag"]],
        )
        try:
            found = outcomes(document)
            rows = document["rows"]
            want = expected[f"{step['variant']}/coarse"]
            installed = set(document["installed"])
            check(f"{tag} installed set", installed == want, sorted(want ^ installed))
            check(f"{tag} every record ended", all(r["end"] > r["id"] for r in rows))
            check(f"{tag} ids unique", len({r["id"] for r in rows}) == len(rows))
            check(f"{tag} no open call", not document["open_calls"], document["open_calls"][:5])
            decisions = found["settle"] if step["variant"] == "head" else found["skip_checks"]
            decision_stages = [stage for stage, _ in decisions]
            check(
                f"{tag} ten decision stages",
                len(decision_stages) == len(set(decision_stages)) == 10,
                decision_stages,
            )
            check(
                f"{tag} exactly one completion event per decision stage",
                found["completed_stage_names"] == sorted(decision_stages),
                {"decisions": decision_stages, "completions": found["completed_stage_names"]},
            )
            submits = found["submits"]
            check(
                f"{tag} one submit ending s00001",
                len(submits) == 1 and submits[0].endswith("s00001"),
                submits,
            )
            book = ledger(document, step, None)
            check(
                f"{tag} one run window",
                book["windows"] >= 1 and book["window_marks"][0] == book["window_marks"][1],
                book["window_marks"],
            )
            check(
                f"{tag} thread clocks readable",
                book["unreadable_clocks"] == 0,
                book["unreadable_clocks"],
            )
            for where in ("loop", "worker"):
                check(
                    f"{tag} {where} ledger bound",
                    book["attributed_ms"][where] + book["window_self_ms"][where]
                    <= book["window_thread_ms"][where] * 1.05 + 1,
                    [
                        book["attributed_ms"][where],
                        book["window_self_ms"][where],
                        book["window_thread_ms"][where],
                    ],
                )
            path = book["timeline"]
            check(
                f"{tag} complete single-submit timeline",
                path is not None and not path["incomplete"],
                path,
            )
            labels = found["lock_decide_labels"]
            checks.append(
                {
                    "check": f"{tag} lock/decide labels (report only)",
                    "report_only": True,
                    "pass": True,
                    "detail": labels,
                }
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError,
            AttributeError,
            ZeroDivisionError,
            OverflowError,
        ) as exc:
            check(f"{tag} record content", False, f"{type(exc).__name__}: {exc}")
    passed = all(c["pass"] for c in checks)
    result_path.write_text(json.dumps({"passed": passed, "checks": checks}, indent=1, default=str))
    for c in checks:
        print(("PASS" if c["pass"] else "FAIL"), c["check"], "" if c["pass"] else c["detail"])
    return 0 if passed else 30


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("control", "control-fan", "main"):
        command = modes.add_parser(mode)
        command.add_argument("out_dir", type=pathlib.Path)
        command.add_argument("result", type=pathlib.Path)
        if mode == "main":
            command.add_argument("validate_base", type=pathlib.Path)
            command.add_argument("validate_head", type=pathlib.Path)
            command.add_argument("--project", required=True)
            command.add_argument("--reps", required=True, type=int)
            command.add_argument("--comparison", required=True, type=pathlib.Path)
            command.add_argument("--comparison-status", required=True, type=int)
    args = parser.parse_args()
    hook = pathlib.Path(__file__).with_name("diag6_hook.py")
    if args.mode == "main":
        if args.reps < 1:
            parser.error("--reps must be positive")
        validate = {"base": args.validate_base, "head": args.validate_head}
        return analyse_main(
            args.out_dir,
            args.result,
            hook,
            validate,
            args.project,
            args.reps,
            args.comparison,
            args.comparison_status,
        )
    if args.mode == "control-fan":
        return analyse_control_fan(args.out_dir, args.result, hook)
    return analyse_control(args.out_dir, args.result, hook)


if __name__ == "__main__":
    sys.exit(main())
