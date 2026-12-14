"""Whether the leave-out dry run and the run of one tree agree, as spec R5 (version 7) says.

``disagreements`` names each way `pivot repro --all --keep-going --dry-run --jsonl` on one copy of
a tree and `pivot repro --all --keep-going --jsonl` on another copy of it disagree. The
differential test (``test_dry_run_keep_going_generated``) asks it of each generated case.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pivot import expansion, registry, status
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Mapping, Sequence


_RowKind = Literal["decided", "after upstream", "would fail", "blocked", "not expanded"]


class _Row(NamedTuple):
    """A row of the dry run's document, by what it says the run does with the stage."""

    kind: _RowKind
    """"decided" (skip, restore, run_cache or run: the run decides the same, with the same run
    key); "after upstream" (waits: would run only because a stage upstream would); "would
    fail"; "blocked"; "not expanded" (a mapped stage's row standing for the instances the run
    adds)."""
    reason: str
    outcome: str | None
    run_key: str | None


_BLOCKED = re.compile(r"upstream '[^']+' would fail")


def _row(entry: dict[str, Any]) -> _Row:
    reason: str = entry["reason"]
    outcome: str | None = entry["outcome"] if "outcome" in entry else None
    run_key: str | None = entry["run_key"] if "run_key" in entry else None
    if reason.startswith(status.NOT_EXPANDED_REASON_PREFIX):
        kind: _RowKind = "not expanded"
    elif _BLOCKED.fullmatch(reason):
        kind = "blocked"
    elif outcome == "waits":
        kind = "after upstream"
    elif outcome in ("skip", "restore", "run_cache", "run"):
        kind = "decided"
    elif outcome in (None, "cannot_run"):
        kind = "would fail"
    else:
        raise AssertionError(entry)
    return _Row(kind, reason, outcome, run_key)


def _not_expanded(rows: Mapping[str, _Row]) -> set[str]:
    """The mapped stages the dry run shows as not yet expanded."""
    return {name for name, row in rows.items() if row.kind == "not expanded"}


class _Outcome(NamedTuple):
    """What the run did with a stage, by its `stage_complete` event (``_outcome``)."""

    stage: str
    status: str
    """"ran", "skipped" (including restores), "failed", "blocked", or its other status."""
    reason: str
    outcome: str | None
    """The outcome of the run's decision; for a failed mapped stage, whose expansion no decision
    reached, "cannot_run", as the dry run names it; None for a stage no decision reached
    otherwise (blocked, cancelled)."""
    run_key: str | None


def _outcome(event: Mapping[str, Any]) -> _Outcome:
    if "outcome" in event and event["outcome"] in ("skip", "restore", "run_cache"):
        did = "skipped"
    elif event["status"] == "ran":
        did = "ran"
    elif event["status"] == "cached":
        did = "skipped"
    else:
        did = event["status"]
    if "outcome" in event:
        outcome: str | None = event["outcome"]
    else:
        outcome = "cannot_run" if did == "failed" else None
    run_key: str | None = event["run_key"] if "run_key" in event else None
    return _Outcome(event["stage"], did, event["reason"], outcome, run_key)


# What the run may do with the stage of a row that waits, or with each instance a row not
# yet expanded stands for: what the stage reads is known only once a stage upstream has run
_RUN_OR_SKIPPED = {"ran", "skipped"}

# What the run may do with a mapped stage the dry run shows as not yet expanded, which adds no
# instance: fail its expansion, or block it behind one that failed. Which files the producer
# writes is known only once it has run (``test_dry_run_keep_going_limit_a_mapped_stage_its_
# producer_must_run_for`` in tests/cli/test_dry_run_keep_going_chain.py)
_UNEXPANDED = {"failed", "blocked"}


def _error(stderr: str, roots: Sequence[pathlib.Path]) -> str:
    """The error a command ended with: its stderr from the last line starting `Error: `."""
    lines = stderr.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("Error: ")]
    return _normal("\n".join(lines[starts[-1] :]) if starts else "", roots)


def _normal(text: str, roots: Sequence[pathlib.Path]) -> str:
    """``text`` with each copy's root, as given and resolved, read as ``<root>``."""
    for root in roots:
        for form in {str(root), os.path.realpath(root)}:
            text = text.replace(form, "<root>")
    return text


def _restored(stderr: str, roots: Sequence[pathlib.Path]) -> list[str]:
    """The path each `Cannot restore` warning names."""
    return sorted(
        _normal(line.removeprefix("Cannot restore ").split(": ", 1)[0], roots)
        for line in helpers.restore_warnings(stderr)
    )


def _stderr_disagreements(
    dry: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    roots: Sequence[pathlib.Path],
) -> list[str]:
    """Each gives the same `Skipping:` lines, names the same paths in its `Cannot restore`
    warnings, and ends with the same error, its stderr from its last `Error:` line, or with
    none (a run whose only problem is a stage it fails prints none)."""
    found = list[str]()
    dry_skipping = _normal("\n".join(helpers.skipping_lines(dry.stderr)), roots)
    run_skipping = _normal("\n".join(helpers.skipping_lines(ran.stderr)), roots)
    if dry_skipping != run_skipping:
        found.append(f"the same Skipping: lines: {dry_skipping!r} != {run_skipping!r}")
    dry_restores, run_restores = _restored(dry.stderr, roots), _restored(ran.stderr, roots)
    if dry_restores != run_restores:
        found.append(f"the same failed restores: {dry_restores} != {run_restores}")
    dry_error, run_error = _error(dry.stderr, roots), _error(ran.stderr, roots)
    if dry_error != run_error:
        found.append(f"the same error: {dry_error!r} != {run_error!r}")
    return found


def _stop_disagreements(
    dry: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    completed: Sequence[_Outcome],
) -> list[str]:
    """A dry run that stops before its document stops as the run does: both exit non-zero, and
    the run before any stage completes."""
    if dry.returncode != 0 and ran.returncode != 0 and not completed:
        return []
    return [
        "a dry run that stops stops the run before any stage: exits "
        + f"{dry.returncode} and {ran.returncode}, {len(completed)} stages completed"
    ]


def _row_disagreements(
    rows: Mapping[str, _Row], completed: Sequence[_Outcome], *, roots: Sequence[pathlib.Path]
) -> list[str]:
    """The keys of the dry run's `stages` are the stages the run runs, skips, fails or blocks;
    a row of a mapped stage not yet expanded stands for the instances the run adds, and a
    left-out stage is absent from both. A row the dry run decides (skip, restore, run_cache or
    run) is a stage the run decides with the same outcome and run key. A row that would run only
    because a stage upstream of it would (it waits) is a stage the run runs or skips: what that
    stage writes is known only once it has run. A row that would fail is a stage the run fails
    with the same outcome, run key (none) and reason; one that is blocked, a stage the run
    blocks. The instances a not-yet-expanded row stands for are each run or skipped; or, the
    limit, the run fails that mapped stage's expansion, or blocks it, once the producer has run
    (``_UNEXPANDED``)."""
    not_expanded = _not_expanded(rows)
    by_row = dict[str, list[_Outcome]]()
    for outcome in completed:
        key = registry.template_of(outcome.stage, not_expanded) or outcome.stage
        by_row.setdefault(key, []).append(outcome)
    found = list[str]()
    if rows.keys() != by_row.keys():
        found.append(
            "the same stages: only in the dry run "
            + f"{sorted(rows.keys() - by_row.keys())}, only in the run "
            + f"{sorted(by_row.keys() - rows.keys())}"
        )
    for name in sorted(rows.keys() & by_row.keys()):
        row = rows[name]
        outcomes = by_row[name]
        if row.kind == "not expanded":
            agrees = all(
                outcome.status in (_UNEXPANDED if outcome.stage == name else _RUN_OR_SKIPPED)
                for outcome in outcomes
            )
        elif len(outcomes) != 1:
            agrees = False
        else:
            (outcome,) = outcomes
            match row.kind:
                case "after upstream":
                    agrees = outcome.status in _RUN_OR_SKIPPED
                case "blocked":
                    agrees = outcome.status == "blocked"
                case "would fail":
                    agrees = (
                        outcome.status == "failed"
                        and (row.outcome or "cannot_run", row.run_key)
                        == (outcome.outcome, outcome.run_key)
                        and _normal(row.reason, roots) == _normal(outcome.reason, roots)
                    )
                case _:
                    agrees = (row.outcome, row.run_key) == (outcome.outcome, outcome.run_key)
        if not agrees:
            found.append(
                f"{row.kind} <-> the run: {name}: {row.outcome} {row.run_key} "
                + f"{row.reason!r} vs {outcomes}"
            )
    return found


# The reason a mapped stage over another's instances is not yet expanded while that one is not
# (``expansion.UPSTREAM_NOT_EXPANDED_REASON``), the name of that one its one group
_OVER_NOT_EXPANDED = re.compile(
    re.escape(expansion.UPSTREAM_NOT_EXPANDED_REASON).replace(re.escape("{}"), "([^']+)")
)


def _producer_disagreements(rows: Mapping[str, _Row]) -> list[str]:
    """A row not yet expanded stands for a mapped stage whose producer is not current (R5). A
    mapped stage over the instances of another has that one's producer, so a row not expanded
    only because the one it is mapped over is not, where no row of that one is not expanded
    (the dry run expanded it), names a producer the dry run found current: one pass of the
    expansion cannot both expand a mapped stage and leave a stage mapped over its instances
    waiting for it."""
    not_expanded = _not_expanded(rows)
    found = list[str]()
    for name in sorted(not_expanded):
        over = _OVER_NOT_EXPANDED.search(rows[name].reason)
        if over is not None and over[1] not in not_expanded:
            found.append(
                f"not expanded, though the dry run expanded '{over[1]}', which it is mapped "
                + f"over: {name}: {rows[name].reason!r}"
            )
    return found


def _removal_disagreements(
    document: dict[str, Any], events: Sequence[Mapping[str, Any]], rows: Mapping[str, _Row]
) -> list[str]:
    """`would_remove` names the instances the run removes, but for a mapped stage not yet
    expanded, whose plan is known only once its producer has run."""
    not_expanded = _not_expanded(rows)
    # `would_remove` is absent from a document that removes nothing, and `removed` from an
    # expansion that removes nothing
    predicted = sorted(document["would_remove"]) if "would_remove" in document else list[str]()
    removed = sorted(
        name
        for event in events
        if event["type"] == "instances_removed"
        or (event["type"] == "stages_expanded" and event["template"] not in not_expanded)
        for name in (event["removed"] if "removed" in event else list[str]())
    )
    if predicted == removed:
        return []
    return [f"would_remove <-> the run's removals: {predicted} != {removed}"]


def _exit_disagreements(
    dry: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    rows: Mapping[str, _Row],
    completed: Sequence[_Outcome],
) -> list[str]:
    """The dry run's exit code is non-zero exactly when its stderr has an `Error:` line, a
    target it leaves out, and is 1 then. The run exits 1 exactly when the dry run does, a row
    would fail, or the run fails a mapped stage the dry run shows as not yet expanded, whose
    failure the dry run need not predict (``_UNEXPANDED``); it exits 0 otherwise."""
    found = list[str]()
    has_error = bool(_error(dry.stderr, ()))
    if (dry.returncode != 0) != has_error or dry.returncode not in (0, 1):
        found.append(
            "the dry run's exit code is non-zero exactly when its stderr has an Error: line, "
            + f"and is 1 then: exit {dry.returncode}, an Error: line {has_error}"
        )
    not_expanded = _not_expanded(rows)
    refused = any(row.kind == "would fail" for row in rows.values())
    unpredicted = any(
        outcome.status == "failed" and outcome.stage in not_expanded for outcome in completed
    )
    expected = 1 if dry.returncode != 0 or refused or unpredicted else 0
    if ran.returncode != expected:
        found.append(f"the run's exit code: {ran.returncode}, expected {expected}")
    return found


def disagreements(
    dry: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    *,
    roots: Sequence[pathlib.Path],
) -> list[str]:
    """Each way the leave-out dry run ``dry`` and the `--jsonl` run ``ran`` of one tree (copies
    at ``roots``) disagree, each named, rule by rule: their stderr (``_stderr_disagreements``);
    a dry run that stops before its document (``_stop_disagreements``); else the rows, each
    stage's outcome and run key among them (``_row_disagreements``), a row not yet expanded
    whose producer the dry run found current (``_producer_disagreements``), `would_remove`
    (``_removal_disagreements``) and the exit codes (``_exit_disagreements``), the run's stages
    and removals read from its JSONL events.
    """
    events = helpers.jsonl_events(ran.stdout)
    completed = [_outcome(event) for event in events if event["type"] == "stage_complete"]
    found = _stderr_disagreements(dry, ran, roots)
    if not dry.stdout.strip():
        return [*found, *_stop_disagreements(dry, ran, completed)]
    document = json.loads(dry.stdout)
    rows = {name: _row(entry) for name, entry in document["stages"].items()}
    return [
        *found,
        *_row_disagreements(rows, completed, roots=roots),
        *_producer_disagreements(rows),
        *_removal_disagreements(document, events, rows),
        *_exit_disagreements(dry, ran, rows, completed),
    ]
