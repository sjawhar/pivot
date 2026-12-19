"""Whether the leave-out dry run and the run of one tree agree, as spec R5 (version 7) says.

``disagreements`` names each way `pivot repro --all --keep-going --dry-run --jsonl` on one copy of
a tree and `pivot repro --all --keep-going --jsonl` on another copy of it disagree, and
``replay_disagreements`` each way the run of a stage whose row waits after a stage upstream
disagrees with that stage's replay. The differential test (``test_dry_run_keep_going_generated``)
asks both of each generated case.
"""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pytest

from pivot import discovery, expansion, project, registry, skip, status
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable, Collection, Mapping, Sequence


_RowKind = Literal["decided", "after upstream", "would fail", "blocked", "not expanded"]


class _Row(NamedTuple):
    """A row of the dry run's document, by what it says the run does with the stage."""

    kind: _RowKind
    """By its outcome: "decided" (skip, restore, run_cache or run: the run decides the same,
    with the same run key); "would fail" (cannot_run); and of a row that waits, "blocked" (a
    mapped stage the run blocks behind a stage or mapped stage it fails or blocks, the one row
    that names what it waits on), "not expanded" (a mapped stage's row standing for the
    instances the run adds) or "after upstream" (would run only because a stage upstream
    would)."""
    reason: str
    outcome: str
    run_key: str | None
    waits_on: list[str] | None
    """Its ``waits_on``, where the row carries the field."""


_DECISION_FIELDS = ("outcome", "run_key")


def _row(entry: dict[str, Any]) -> _Row:
    reason: str = entry["reason"]
    outcome: str = entry["outcome"]
    if outcome == "waits":
        if "waits_on" in entry:
            kind: _RowKind = "blocked"
        elif reason.startswith(status.NOT_EXPANDED_REASON_PREFIX):
            kind = "not expanded"
        else:
            kind = "after upstream"
    elif outcome in ("skip", "restore", "run_cache", "run"):
        kind = "decided"
    elif outcome == "cannot_run":
        kind = "would fail"
    else:
        raise AssertionError(entry)
    waits_on: list[str] | None = entry["waits_on"] if "waits_on" in entry else None
    return _Row(kind, reason, outcome, entry["run_key"], waits_on)


def _not_expanded(rows: Mapping[str, _Row]) -> set[str]:
    """The mapped stages the dry run shows as not yet expanded."""
    return {name for name, row in rows.items() if row.kind == "not expanded"}


def _decided(event: Mapping[str, Any], mapped: Collection[str]) -> bool:
    """Whether the run decided the stage of ``event``, a `stage_complete` event: each stage it
    skips, restores, runs or fails, but one it blocks or cancels, and a mapped stage of
    ``mapped``, which no decision reaches: the run expands it, or fails or blocks it."""
    return not (event["status"] in ("blocked", "cancelled") or event["stage"] in mapped)


def _field_disagreements(
    rows: Mapping[str, Mapping[str, Any]],
    completed: Sequence[Mapping[str, Any]],
    mapped: Collection[str],
) -> list[str]:
    """Each row of the dry run's document names its outcome and run key, a mapped stage's row
    included (`cannot_run` or `waits`, with a null run key), and the `stage_complete` event of
    each stage the run decides names both; the event of a stage it did not decide
    (``_decided``) names neither."""
    found = [
        f"names its outcome and run key: the dry run's {name}: {entry}"
        for name, entry in rows.items()
        if not all(field in entry for field in _DECISION_FIELDS)
    ]
    found += [
        f"names its outcome and run key exactly when the run decided its stage: {event}"
        for event in completed
        if [field in event for field in _DECISION_FIELDS] != [_decided(event, mapped)] * 2
    ]
    return found


class _Outcome(NamedTuple):
    """What the run did with a stage, by its `stage_complete` event (``_outcome``)."""

    stage: str
    status: str
    """"ran", "skipped" (a stage decided skip, restore or run_cache that the run did not fail),
    "failed", "blocked", or its other status."""
    reason: str
    outcome: str | None
    """The outcome of the run's decision; None for a stage the run did not decide
    (``_decided``)."""
    run_key: str | None


# The outcomes of a stage the run settles without running it. A step of such a stage that fails
# after its decision fails it with that step's error, the outcome kept
_KEPT = ("skip", "restore", "run_cache")


def _outcome(event: Mapping[str, Any], mapped: Collection[str]) -> _Outcome:
    if not _decided(event, mapped):
        return _Outcome(event["stage"], event["status"], event["reason"], None, None)
    outcome: str = event["outcome"]
    did = "skipped" if outcome in _KEPT and event["status"] != "failed" else event["status"]
    return _Outcome(event["stage"], did, event["reason"], outcome, event["run_key"])


# What the run may do with each instance a row not yet expanded stands for: what the instance
# reads is known only once a stage upstream has run
_RUN_OR_SKIPPED = {"ran", "skipped"}

# The reason of a row that waits after a stage upstream, which names the stages it waits on as
# its one group: the document gives such a row no `waits_on` field
_AFTER_UPSTREAM = re.compile(re.escape(skip.UPSTREAM_STALE_REASON_PREFIX) + r" \(([^)]+)\)")


def _waited_on(reason: str) -> list[str]:
    """The stages a row that waits after a stage upstream, of ``reason``, waits on; none for any
    other row."""
    after = _AFTER_UPSTREAM.fullmatch(reason)
    return after[1].split(", ") if after is not None else []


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
    completed: Sequence[Mapping[str, Any]],
) -> list[str]:
    """A dry run that stops before its document stops as the run does: both exit non-zero, and
    the run before any stage completes."""
    if dry.returncode != 0 and ran.returncode != 0 and not completed:
        return []
    return [
        "a dry run that stops stops the run before any stage: exits "
        + f"{dry.returncode} and {ran.returncode}, {len(completed)} stages completed"
    ]


class _Upstream(NamedTuple):
    """What the dry run and the run say of the stages a row waits on (``_waited_on_agrees``)."""

    rows: Mapping[str, _Row]
    statuses: Mapping[str, str]
    """What the run did with each stage (``_Outcome.status``), by name."""
    producers: Mapping[str, Collection[str]]
    """Each stage and mapped stage, by name, with the stages and mapped stages whose outputs it
    reads."""
    mapped: Collection[str]


def _waited_on_agrees(name: str, row: _Row, status: str, upstream: _Upstream) -> bool:
    """Whether the stages that ``row``, the row of stage ``name`` that waits after stages
    upstream, waits on (at least one) agree with what the run did with the stage (``status``)
    and with them (``upstream``). Each is a direct producer of the stage (an instance of a
    mapped stage named by its mapped stage on both sides). For a stage the run ran or skipped,
    each is one the run ran first: a stage whose row says it would run, which the run ran, or a
    stage whose row waits too, which the run ran or skipped. A stage the dry run decides to skip
    or restore and whose step does not fail gives the stages below it its result, so none waits
    on it. For a stage the run blocked, each is one the dry run found not current, a stage whose
    row would run, waits or would fail, or one decided to skip or restore whose step the run
    failed; and the run failed or blocked one of them."""
    waited = _waited_on(row.reason)
    producers = upstream.producers[registry.template_of(name, upstream.mapped) or name]
    statuses = upstream.statuses
    if not waited or not all(
        each in upstream.rows
        and each in statuses
        and (registry.template_of(each, upstream.mapped) or each) in producers
        for each in waited
    ):
        return False
    outcomes = {each: upstream.rows[each].outcome for each in waited}
    if status == "blocked":
        return all(
            outcomes[each] in ("run", "waits", "cannot_run") or statuses[each] == "failed"
            for each in waited
        ) and any(statuses[each] in ("failed", "blocked") for each in waited)
    return status in _RUN_OR_SKIPPED and all(
        (outcomes[each], statuses[each]) == ("run", "ran")
        or (outcomes[each] == "waits" and statuses[each] in _RUN_OR_SKIPPED)
        for each in waited
    )


def _stage_agrees(
    name: str,
    row: _Row,
    outcomes: Sequence[_Outcome],
    roots: Sequence[pathlib.Path],
    upstream: _Upstream,
) -> bool:
    """Whether ``row`` names what the run did with stage ``name``, which is no mapped stage
    (``outcomes``, the run's one event of it): the run's outcome and run key with no
    `waits_on`, and the run's reason for a stage the run fails without running it (`cannot_run`,
    or a step that fails after a skip, restore or run_cache decision); or `waits` after stages
    upstream, with no run key and no `waits_on`, for a stage the run runs, skips or blocks
    (``_waited_on_agrees``). What the run did with a waiting stage it runs or skips its replay
    checks (``replay_disagreements``). A stage the run cancels has no row that agrees."""
    if len(outcomes) != 1:
        return False
    (outcome,) = outcomes
    if (row.outcome, row.run_key, row.waits_on) == (outcome.outcome, outcome.run_key, None):
        if outcome.status == "failed" and outcome.outcome != "run":
            return _normal(row.reason, roots) == _normal(outcome.reason, roots)
        return outcome.outcome != "cannot_run"
    return (row.kind, row.outcome, row.run_key, row.waits_on) == (
        "after upstream",
        "waits",
        None,
        None,
    ) and _waited_on_agrees(name, row, outcome.status, upstream)


def _mapped_agrees(
    row: _Row,
    name: str,
    outcomes: Sequence[_Outcome],
    unproduced: Collection[str],
    roots: Sequence[pathlib.Path],
) -> bool:
    """Whether ``row`` names what the run did with mapped stage ``name`` (``outcomes``, the
    run's events of it and of the instances it added): `waits` not yet expanded, with no run key
    and no `waits_on`, when the run adds instances and runs or skips each, or fails or blocks it
    (``_UNEXPANDED``); `cannot_run` with no run key or `waits_on` and the run's reason when the
    run fails it as it expands it, as `stage_decisions` names it; and `waits` behind a stage or
    mapped stage the run fails or blocks, with no run key, on stages the run fails or blocks
    (``unproduced``), when the run blocks it."""
    own = [outcome for outcome in outcomes if outcome.stage == name]
    added = [outcome for outcome in outcomes if outcome.stage != name]
    waiting = (row.kind, row.outcome, row.run_key, row.waits_on) == (
        "not expanded",
        "waits",
        None,
        None,
    )
    if not own:
        return waiting and all(outcome.status in _RUN_OR_SKIPPED for outcome in added)
    if added or len(own) != 1:
        return False
    (event,) = own
    if waiting:
        return event.status in _UNEXPANDED
    if event.status == "failed":
        return (row.kind, row.outcome, row.run_key, row.waits_on) == (
            "would fail",
            "cannot_run",
            None,
            None,
        ) and _normal(row.reason, roots) == _normal(event.reason, roots)
    waits_on = row.waits_on or []
    return (
        event.status == "blocked"
        and (row.kind, row.outcome, row.run_key) == ("blocked", "waits", None)
        and waits_on != []
        and set(waits_on).issubset(unproduced)
    )


def _row_disagreements(
    rows: Mapping[str, _Row],
    completed: Sequence[_Outcome],
    *,
    mapped: Collection[str],
    roots: Sequence[pathlib.Path],
    producers: Mapping[str, Collection[str]],
) -> list[str]:
    """The keys of the dry run's `stages` are the stages the run runs, skips, fails or blocks;
    the row of a mapped stage (of ``mapped``) that the dry run does not expand stands for the
    instances the run adds, and a left-out stage is absent from both. Each row's outcome, run
    key and `waits_on` are what the run did with the stage of its name: ``_stage_agrees`` for a
    stage, with ``producers`` (``disagreements``), ``_mapped_agrees`` for a mapped stage."""
    shown = set(mapped).intersection(rows)
    by_row = dict[str, list[_Outcome]]()
    for outcome in completed:
        key = registry.template_of(outcome.stage, shown) or outcome.stage
        by_row.setdefault(key, []).append(outcome)
    unproduced = {outcome.stage for outcome in completed if outcome.status in ("failed", "blocked")}
    statuses = {outcome.stage: outcome.status for outcome in completed}
    upstream = _Upstream(rows, statuses, producers, mapped)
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
        agrees = (
            _mapped_agrees(row, name, outcomes, unproduced, roots)
            if name in mapped
            else _stage_agrees(name, row, outcomes, roots, upstream)
        )
        if not agrees:
            found.append(
                f"{row.kind} <-> the run: {name}: {row.outcome} {row.run_key} "
                + f"waits_on {row.waits_on} {row.reason!r} vs {outcomes}"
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
    would fail, the run fails a stage whose step fails after a skip, restore or run_cache
    decision (its row names that error, ``_stage_agrees``), or the run fails a mapped stage the
    dry run shows as not yet expanded, whose failure the dry run need not predict
    (``_UNEXPANDED``); it exits 0 otherwise."""
    found = list[str]()
    has_error = bool(_error(dry.stderr, ()))
    if (dry.returncode != 0) != has_error or dry.returncode not in (0, 1):
        found.append(
            "the dry run's exit code is non-zero exactly when its stderr has an Error: line, "
            + f"and is 1 then: exit {dry.returncode}, an Error: line {has_error}"
        )
    not_expanded = _not_expanded(rows)
    refused = any(row.kind == "would fail" for row in rows.values())
    failed_steps = any(
        outcome.status == "failed" and outcome.outcome in _KEPT for outcome in completed
    )
    unpredicted = any(
        outcome.status == "failed" and outcome.stage in not_expanded for outcome in completed
    )
    expected = 1 if dry.returncode != 0 or refused or failed_steps or unpredicted else 0
    if ran.returncode != expected:
        found.append(f"the run's exit code: {ran.returncode}, expected {expected}")
    return found


def discovered_producers(root: pathlib.Path) -> dict[str, frozenset[str]]:
    """Each stage and mapped stage of the pipelines of the project at root ``root``, discovered
    in this process as `pivot repro --all` discovers them, by name, with the stages and mapped
    stages whose outputs it reads: a mapped stage's are those of the stage it declares
    (``registry.MapTemplate``'s ``info``), whose mapped dependency reads the directory it is
    mapped over or the mapped stage it is chained to."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(project, "_project_root_cache", root)
        pipeline = discovery.discover_pipeline(
            project_root=root, all_pipelines=True, strict_all=True
        )
    assert pipeline is not None, f"{root} defines a pipeline"
    infos = {name: pipeline.get_stage(name) for name in pipeline.list_stages()} | {
        name: pipeline.get_template(name)["info"] for name in pipeline.list_templates()
    }
    names = frozenset(infos)
    return {
        name: frozenset(ref.identity.producer for ref in info["deps"].values()) & names
        for name, info in infos.items()
    }


def disagreements(
    dry: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    *,
    roots: Sequence[pathlib.Path],
    mapped: Collection[str],
    producers: Mapping[str, Collection[str]],
) -> list[str]:
    """Each way the leave-out dry run ``dry`` and the `--jsonl` run ``ran`` of one tree (copies
    at ``roots``, whose mapped stages are ``mapped``; ``producers`` gives each stage and mapped
    stage, by name, the stages and mapped stages whose outputs it reads, as
    ``discovered_producers`` gives them) disagree, each named, rule by rule: their stderr
    (``_stderr_disagreements``); a dry run that stops before its document
    (``_stop_disagreements``); else a row or a `stage_complete` event that leaves out the
    outcome or run key it must name (``_field_disagreements``), and once each names them, the
    rows, each stage's outcome, run key and `waits_on` among them (``_row_disagreements``), a
    row not yet expanded whose producer the dry run found current
    (``_producer_disagreements``), `would_remove` (``_removal_disagreements``) and the exit
    codes (``_exit_disagreements``), the run's stages and removals read from its JSONL events.
    """
    events = helpers.jsonl_events(ran.stdout)
    completed = [event for event in events if event["type"] == "stage_complete"]
    found = _stderr_disagreements(dry, ran, roots)
    if not dry.stdout.strip():
        return [*found, *_stop_disagreements(dry, ran, completed)]
    document = json.loads(dry.stdout)
    unnamed = _field_disagreements(document["stages"], completed, mapped)
    if unnamed:
        return [*found, *unnamed]
    rows = {name: _row(entry) for name, entry in document["stages"].items()}
    outcomes = [_outcome(event, mapped) for event in completed]
    return [
        *found,
        *_row_disagreements(rows, outcomes, mapped=mapped, roots=roots, producers=producers),
        *_producer_disagreements(rows),
        *_removal_disagreements(document, events, rows),
        *_exit_disagreements(dry, ran, rows, outcomes),
    ]


# The run's options a replay leaves out. A stage's decision reads the bytes the stages upstream
# wrote, which `--no-commit` leaves the same; the next command decides again a stage that a
# `--no-commit` command ran, so the replayed stage would wait again
_REPLAY_DROPS = frozenset({"--no-commit"})


def _decision(event: Mapping[str, Any]) -> tuple[object, object] | None:
    """The outcome and run key a `stage_complete` event names; None for a stage not decided."""
    return (event["outcome"], event["run_key"]) if "outcome" in event else None


def replay_disagreements(
    dry: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    *,
    prepare: Callable[[pathlib.Path], None],
    home: pathlib.Path,
    options: Sequence[str],
    scratch: pathlib.Path,
) -> list[str]:
    """Each way the run ``ran`` disagrees with the replay of a stage whose row in the leave-out
    dry run ``dry`` of the same tree waits after stages upstream. A replay starts from a copy of
    the tree as it was before the run, which ``prepare`` makes at the path it is given, in
    ``scratch``. There the run's own command, `pivot repro --all --keep-going` with the run's
    ``options`` but those ``_REPLAY_DROPS`` names, first runs the stages the row waits on and
    exits 0. With their bytes known, its dry run (``helpers.DRY_RUN_KEEP_GOING``) then decides
    the stage and `--jsonl` runs it: each gives it the outcome and run key ``ran`` gave it. A dry
    run that stops before its document has no row to replay, nor has a row that leaves out its
    outcome (``disagreements`` names both)."""
    if not dry.stdout.strip():
        return []
    entries: dict[str, dict[str, Any]] = json.loads(dry.stdout)["stages"]
    waiting = [
        (name, _waited_on(entry["reason"]))
        for name, entry in sorted(entries.items())
        if "outcome" in entry and entry["outcome"] == "waits" and _waited_on(entry["reason"])
    ]
    decided = helpers.completed_stages(ran.stdout)
    flags = [option for option in options if option not in _REPLAY_DROPS]
    found = list[str]()
    replay = ["repro", "--all", "--keep-going", "--jsonl", *flags]
    for index, (name, waited) in enumerate(waiting):
        root = scratch / f"replay-{index}"
        prepare(root)
        seeded = helpers.run_pivot(root, home, *replay, *waited)
        if seeded.returncode != 0:
            found.append(
                f"the replay of {name} runs the stages it waits on, {waited}: exit "
                + f"{seeded.returncode}\n{seeded.stderr}"
            )
            continue
        predicted = helpers.run_pivot(root, home, *helpers.DRY_RUN_KEEP_GOING, *flags, name)
        replayed = helpers.run_pivot(root, home, *replay, name)
        shown = (
            json.loads(predicted.stdout)["stages"]
            if predicted.returncode == 0
            else dict[str, Any]()
        )
        events = helpers.completed_stages(replayed.stdout)
        outcomes = (
            _decision(shown[name]) if name in shown else None,
            _decision(events[name]) if name in events else None,
            _decision(decided[name]) if name in decided else None,
        )
        if None in outcomes or len(set(outcomes)) != 1:
            found.append(
                f"the replay of {name}, after {waited}: its dry run {outcomes[0]}, its run "
                + f"{outcomes[1]}, the run {outcomes[2]}\n{predicted.stderr}{replayed.stderr}"
            )
    return found
