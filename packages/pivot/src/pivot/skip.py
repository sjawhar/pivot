from __future__ import annotations

import dataclasses
import enum
import json
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import pydantic

from pivot import (
    config,
    display,
    exceptions,
    gc_guard,
    lock_record,
    parameters,
    run_history,
    types,
)
from pivot.types import (
    ArtifactIdentity,
    ChangeDecision,
    ChangeType,
    CodeChange,
    DepChange,
    FileHashEntry,
    HashInfo,
    LockData,
    ParamChange,
    Recovery,
    UnavailableReads,
    identity_key,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from pivot import explain
    from pivot.registry import RegistryStageInfo
    from pivot.remote import run_cache
    from pivot.storage import stage_files

# A code manifest carries one of these prefixes, followed by module names, when it does not
# describe the user code its stage runs: modules a run imported that the fingerprint does not
# cover, modules that changed after the pivot process that fingerprinted the stage loaded them,
# or modules whose source pivot cannot read. A run writes them into its lock, and a current
# fingerprint carries the last two when the check already knows them. Either one vetoes reuse
# through the lock and the run cache, even when the two manifests are equal. ``changed-input:``
# does the same for a run whose inputs changed while it read them, and names files.
UNCOVERED_IMPORT_KEY_PREFIX = "uncovered-import:"
EDITED_SOURCE_KEY_PREFIX = "edited-source:"
UNREADABLE_SOURCE_KEY_PREFIX = "unreadable-source:"
CHANGED_INPUT_KEY_PREFIX = "changed-input:"

_RERUN_MARK_REASONS = {
    UNCOVERED_IMPORT_KEY_PREFIX: (
        "Previous run imported modules its fingerprint does not cover",
        "Current fingerprint does not cover imported modules",
    ),
    EDITED_SOURCE_KEY_PREFIX: (
        "Previous run imported modules edited after pivot loaded them",
        "Current fingerprint uses modules edited after pivot loaded them",
    ),
    UNREADABLE_SOURCE_KEY_PREFIX: (
        "Previous run used modules whose source pivot cannot read",
        "Current fingerprint uses modules whose source pivot cannot read",
    ),
    CHANGED_INPUT_KEY_PREFIX: (
        "An input changed while the previous run read it",
        "An input changed while the run read it",
    ),
}
_RERUN_MARK_PREFIXES = tuple(_RERUN_MARK_REASONS)

# The reason a lock gives that records a single file with no executable bit, when nothing else
# makes its stage changed (``records_no_executable_bits``)
NO_EXECUTABLE_BITS_REASON = "Lock written before Pivot recorded executable bits"

UNCHANGED_REASON = "unchanged"
RESTORE_REASON = "restore outputs from cache"
LOCAL_RUN_CACHE_REASON = "local run cache"
REMOTE_RUN_CACHE_REASON = "remote run cache"

NOT_KNOWN = "it is not known whether something else it used changed"
"""In the reason of a stage that is kept though nobody can tell that (``make_decision``)."""

UPSTREAM_STALE_REASON_PREFIX = "Upstream stale"
"""Reason prefix for a stage that is current on its own but has a stale upstream."""


def empty_dirs_unrecorded_reason(refs: list[types.ArtifactRef]) -> str:
    """Say why a stage whose lock is current must run: ``refs`` are its outputs whose lock does
    not record the empty directories they hold."""
    keys = ", ".join(types.identity_key(ref.identity) for ref in refs)
    return f"Output holds empty directories its lock does not record: {keys}"


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class DecisionStage:
    """The stage definition and effective fingerprint whose reuse is being decided."""

    name: str
    fingerprint: dict[str, str]
    params_instance: pydantic.BaseModel | None
    overrides: parameters.ParamsOverrides | None
    deps: dict[str, types.ArtifactRef]
    outs: list[types.ArtifactRef]
    incremental: bool
    unsafe_fingerprint: bool
    instance_of: str | None

    @classmethod
    def of(
        cls,
        info: RegistryStageInfo,
        *,
        fingerprint: dict[str, str],
        unsafe_fingerprint: bool,
        overrides: parameters.ParamsOverrides | None,
    ) -> DecisionStage:
        """The stage ``info`` registers, decided on ``fingerprint`` and on whether unsafe
        fingerprinting let a refusal of that fingerprint pass (``unsafe_fingerprint``): the
        fingerprint the decision uses, which need not be the one ``info`` caches."""
        return cls(
            name=info["name"],
            fingerprint=fingerprint,
            params_instance=info["params"],
            overrides=overrides,
            deps=info["deps"],
            outs=info["outs"],
            incremental=bool(info["incremental_inputs"]),
            unsafe_fingerprint=unsafe_fingerprint,
            instance_of=info["instance_of"] if "instance_of" in info else None,
        )


class RowFound(NamedTuple):
    """A usable run-cache row and the lock its restore writes."""

    source: types.RunCacheSource
    entry: run_history.RunCacheEntry
    output_hashes: dict[str, HashInfo]
    reads: list[str]
    lock_data: LockData
    file_hash_entries: list[FileHashEntry]
    hit: run_cache.RowHit | None
    fetched: list[str]


class LocalRow(enum.Enum):
    """A row filed at the stage's local key that cannot restore the stage, as
    ``Observer.local_row`` reports it. Unlike no row (None), ``decide`` reads no remote row in
    its place, and runs the stage."""

    UNUSABLE = "unusable"


class Decision(NamedTuple):
    """One stage's outcome, explanation and the observations needed to apply it."""

    outcome: types.DecisionOutcome
    reason: str
    source: types.RunCacheSource | None
    run_key: str | None
    waits_on: list[str]
    explanation: types.StageExplanation
    params: dict[str, Any] | None
    dep_hashes: dict[types.ArtifactIdentity, HashInfo]
    to_restore: list[types.ArtifactRef]
    row: RowFound | None
    miss: run_cache.RowMiss | None


class RestartProofs(Protocol):
    """Read the restart proofs beside a stage's current lock without choosing its outcome."""

    def restart_refusal(
        self, name: str, outs: Sequence[types.ArtifactRef], lock_data: LockData
    ) -> str | None:
        """``lock.restarted_reason`` when restart proofs stand beside the stage's current lock,
        ``lock_data``; None when none does."""
        ...


class Observer(RestartProofs, Protocol):
    """Read the workspace and cache without choosing a stage's outcome."""

    def dependency_hashes(
        self, stage: DecisionStage, lock_data: LockData | None, *, waiting: bool
    ) -> explain.DependencyHashes: ...

    def unavailable_reads(self, lock_data: LockData) -> UnavailableReads | None: ...

    def outputs(
        self, stage: DecisionStage, lock_data: LockData
    ) -> stage_files.OutputRestoreResult: ...

    def unavailable_outputs_reason(self, unavailable: list[types.ArtifactRef]) -> str: ...

    def local_row(
        self,
        stage: DecisionStage,
        input_hash: str,
        *,
        params: dict[str, Any],
        hashes: dict[types.ArtifactIdentity, HashInfo],
    ) -> RowFound | LocalRow | None:
        """The local row filed at ``input_hash`` that can restore the stage, its restore's lock
        taking ``params`` and ``hashes``, the decision's; ``LocalRow.UNUSABLE`` for a filed row
        that cannot; None when none is filed."""
        ...

    def remote_row(
        self,
        stage: DecisionStage,
        run_key: str,
        *,
        params: dict[str, Any],
        hashes: dict[types.ArtifactIdentity, HashInfo],
    ) -> RowFound | run_cache.RowMiss | None:
        """The remote's row at ``run_key`` that can restore the stage, its restore's lock taking
        ``params`` and ``hashes``, the decision's; the miss; or None."""
        ...

    def undeclared_change(
        self, name: str, run_key: str, lock_data: LockData
    ) -> types.UndeclaredAnswer:
        """Whether the result ``lock_data`` records at ``run_key`` still holds, of what the run
        that made it used without declaring it (``undeclared.Asker``)."""
        ...


def will_run(outcome: types.DecisionOutcome) -> bool:
    """Whether a stage decided ``outcome`` shows stale: it runs, cannot run or waits."""
    return outcome in ("run", "cannot_run", "waits")


def runs_in_a_worker(outcome: types.DecisionOutcome) -> bool:
    """Whether a run sends a stage decided ``outcome`` to a worker: the first such stage starts
    the run's worker pool, which first checks what its workers would import
    (``engine.worker_pool.refuse_hidden_dependencies``)."""
    return outcome == "run"


def missing_deps_reason(missing: Sequence[str]) -> str:
    """The reason that names each dependency of ``missing`` that does not exist."""
    return f"Missing deps: {', '.join(missing)}"


def unreadable_deps_reason(unreadable: Sequence[str]) -> str:
    """The reason that names each dependency of ``unreadable`` that cannot be read, as
    ``storage.stage_files.unreadable_dependency`` names it."""
    return f"Unreadable deps: {', '.join(unreadable)}"


def make_decision(  # noqa: PLR0913 - keep the outcome and its explanation consistent
    stage_name: str,
    outcome: types.DecisionOutcome,
    reason: str,
    *,
    force: bool,
    run_key: str | None,
    params: dict[str, Any] | None,
    dep_hashes: dict[types.ArtifactIdentity, HashInfo],
    changes: ChangeDecision | None = None,
    source: types.RunCacheSource | None = None,
    waits_on: Sequence[str] = (),
    to_restore: list[types.ArtifactRef] | None = None,
    row: RowFound | None = None,
    miss: run_cache.RowMiss | None = None,
    recovery: Recovery | None = None,
    unknown: Sequence[str] = (),
) -> Decision:
    """The decision of ``outcome`` for stage ``stage_name``, with the explanation that names
    the same outcome, reason, run key, source, producers it waits on and recovery: the one
    constructor of every decision, ``decide``'s and a failed step's
    (``decision_inputs.failed_decision``). ``unknown`` says why nobody knows whether something
    else that the result used changed. The reason of a result that is kept then says so, and never
    ``unchanged``; of one that only a pull would bring back (``recovery``) it says why it runs."""
    if unknown and not will_run(outcome):
        kept = "kept" if reason == UNCHANGED_REASON else reason
        reason = f"{kept}; {NOT_KNOWN}: {'; '.join(unknown)}"
    waiting = list(waits_on)
    explanation = types.StageExplanation(
        stage_name=stage_name,
        will_run=will_run(outcome),
        is_forced=force,
        reason=reason,
        code_changes=changes["code_changes"]
        if changes is not None and "code_changes" in changes
        else [],
        param_changes=changes["param_changes"]
        if changes is not None and "param_changes" in changes
        else [],
        dep_changes=changes["dep_changes"]
        if changes is not None and "dep_changes" in changes
        else [],
        upstream_stale=waiting,
        outcome=outcome,
        run_key=run_key,
        waits_on=waiting,
    )
    if source is not None:
        explanation["source"] = source
    if recovery is not None:
        explanation["recovery"] = recovery
    if unknown:
        explanation["unknown"] = list(unknown)
    return Decision(
        outcome=outcome,
        reason=reason,
        source=source,
        run_key=run_key,
        waits_on=waiting,
        explanation=explanation,
        params=params,
        dep_hashes=dep_hashes,
        to_restore=to_restore if to_restore is not None else [],
        row=row,
        miss=miss,
    )


def effective_params(stage: DecisionStage, *, force: bool) -> dict[str, Any] | Decision:
    """The stage's effective params, the first step of ``decide``, or ``decide``'s cannot_run
    decision where they do not validate. They come from the stage's definition and params.yaml
    alone, so a caller that decides under artifact locks takes them before it locks
    (``settle.settle_stage``), and params refused there make no lock file.

    Raises:
        PipelineConfigError: The params are nested too deep to serialize, or a secret in them is
            nested too deep to hash (``parameters.encode_params``).
    """
    try:
        return parameters.get_effective_params(stage.params_instance, stage.name, stage.overrides)
    except pydantic.ValidationError as error:
        assert stage.params_instance is not None, "only params validation raises here"
        return make_decision(
            stage.name,
            "cannot_run",
            display.compose(
                "Invalid params.yaml:\n{error}",
                error=parameters.describe_validation_error(
                    type(stage.params_instance), error, stage_name=stage.name
                ),
            ),
            force=force,
            run_key=None,
            params=None,
            dep_hashes={},
        )


def restart_refusal(
    name: str,
    outs: Sequence[types.ArtifactRef],
    lock_data: LockData | None,
    proofs: RestartProofs,
    *,
    force: bool,
) -> str | None:
    """Why the stage is refused before it runs: an older pivot rewrote its current lock,
    ``lock_data``, over this pivot's, and this pivot's restart proofs still stand beside it, so
    that pivot may have restarted its incremental output from empty (``proofs`` reads them).
    ``force`` accepts that lock. ``decide`` gives such a stage ``cannot_run``, and a run refuses
    it before it starts any stage (``incremental_checks.incremental_refusal``)."""
    if force or lock_data is None:
        return None
    return proofs.restart_refusal(name, outs, lock_data)


def decide(  # noqa: PLR0913 - the stage and its observations beside where its producers stand
    stage: DecisionStage,
    lock_data: LockData | None,
    observer: Observer,
    *,
    force: bool,
    waits_on: Sequence[str] = (),
    recovering: Collection[str] = (),
) -> Decision:
    """Decide one stage: validate inputs, compare its lock, then try rows only if no lock matches.
    A stage that waits on producers (``waits_on``) keeps its own recovery only where each of them
    comes up to date without running (``recovering``: those of them that have a recovery)."""
    params = effective_params(stage, force=force)
    if isinstance(params, Decision):
        return params

    hashed = observer.dependency_hashes(stage, lock_data, waiting=bool(waits_on))
    hashes = hashed.hashes
    if hashed.missing or hashed.unreadable:
        code_changes = (
            diff_code_manifests(lock_data["code_manifest"], stage.fingerprint)
            if lock_data is not None
            else []
        )
        param_changes = diff_params(lock_data["params"], params) if lock_data is not None else []
        reasons = list[str]()
        if code_changes:
            reasons.append("Code changed")
        if param_changes:
            reasons.append("Params changed")
        if hashed.missing:
            reasons.append(missing_deps_reason(hashed.missing))
        if hashed.unreadable:
            reasons.append(unreadable_deps_reason(hashed.unreadable))
        return make_decision(
            stage.name,
            "cannot_run",
            "; ".join(reasons),
            force=force,
            run_key=None,
            params=params,
            dep_hashes=hashes,
            changes=ChangeDecision(
                changed=True,
                reason="; ".join(reasons),
                code_changes=code_changes,
                param_changes=param_changes,
            ),
        )

    run_key = (
        None
        if waits_on
        else run_history.stage_run_key(
            strip_rerun_marks(stage.fingerprint), params, stage.deps.values(), hashes, stage.outs
        )
    )
    refused = restart_refusal(stage.name, stage.outs, lock_data, observer, force=force)
    if refused is not None:
        return make_decision(
            stage.name,
            "cannot_run",
            f"Refused: {refused}",
            force=force,
            run_key=run_key,
            params=params,
            dep_hashes=hashes,
        )

    out_paths = [out.identity for out in stage.outs]
    if waits_on:
        compared = lock_data
        if lock_data is not None:
            # A dependency whose producer is not current has no hash yet (``Observer``'s
            # ``dependency_hashes``): no change of it is known, and ``waits_on`` names its producer
            unknown = {ref.identity for ref in stage.deps.values()} - hashes.keys()
            compared = lock_data.copy()
            compared["dep_hashes"] = {
                identity: hash_info
                for identity, hash_info in lock_data["dep_hashes"].items()
                if identity not in unknown
            }
        changes = check_stage(compared, stage.fingerprint, params, hashes, out_paths, force=force)
        recovery = _waiting_recovery(stage, params, hashes, lock_data, changes, observer)
        return make_decision(
            stage.name,
            "waits",
            _waits_reason(waits_on),
            force=force,
            run_key=None,
            waits_on=waits_on,
            params=params,
            dep_hashes=hashes,
            changes=changes,
            recovery=recovery if set(waits_on) <= set(recovering) else None,
        )
    changes = check_stage(
        lock_data,
        stage.fingerprint,
        params,
        hashes,
        out_paths,
        force=force,
        unavailable_reads=None
        if force or lock_data is None
        else observer.unavailable_reads(lock_data),
    )
    assert run_key is not None, "known inputs have a run key"
    if force:
        return make_decision(
            stage.name,
            "run",
            rerun_mark_reason(stage.fingerprint, current=True) or "forced",
            force=force,
            run_key=run_key,
            params=params,
            dep_hashes=hashes,
            changes=changes,
        )

    eligible = not (
        stage.incremental
        or stage.unsafe_fingerprint
        or not run_history.run_cache_restores(stage.outs)
        or rerun_mark_reason(stage.fingerprint, current=True) is not None
        or (lock_data is not None and rerun_mark_reason(lock_data["code_manifest"]) is not None)
    )
    reason = changes["reason"]
    recovery = None
    unknown = ()
    matching_lock = not changes["changed"]
    if matching_lock or "recovery" in changes:
        assert lock_data is not None, "a matching or recoverable stage has a lock"
        try:
            outputs = observer.outputs(stage, lock_data)
        except exceptions.UnreadableLinkError as error:
            # Whether the outputs match the lock is unknown, and a run or a restore would replace
            # the link: the stage cannot run until the link is readable or removed
            return make_decision(
                stage.name,
                "cannot_run",
                str(error),
                force=force,
                run_key=run_key,
                params=params,
                dep_hashes=hashes,
                changes=changes,
            )
        undeclared = observer.undeclared_change(stage.name, run_key, lock_data)
        if undeclared.changed is not None:
            # No stored run is looked for: the newest one with this run key is this result
            return make_decision(
                stage.name,
                "run",
                undeclared.changed,
                force=force,
                run_key=run_key,
                params=params,
                dep_hashes=hashes,
                changes=changes,
            )
        pullable = _pull_restores_all(outputs.unavailable, outputs.empty_dirs_unrecorded)
        if matching_lock:
            if not outputs.unavailable and not outputs.empty_dirs_unrecorded:
                return make_decision(
                    stage.name,
                    "restore" if outputs.to_restore else "skip",
                    RESTORE_REASON if outputs.to_restore else UNCHANGED_REASON,
                    force=force,
                    run_key=run_key,
                    params=params,
                    dep_hashes=hashes,
                    changes=changes,
                    source="local",
                    to_restore=outputs.to_restore,
                    unknown=undeclared.unknown,
                )
            reason = (
                observer.unavailable_outputs_reason(outputs.unavailable)
                if outputs.unavailable
                else empty_dirs_unrecorded_reason(outputs.empty_dirs_unrecorded)
            )
            if outputs.unavailable and pullable:
                recovery = Recovery.PULL_OUTPUTS
        elif pullable and "recovery" in changes:
            recovery = changes["recovery"]
        if recovery is not None:
            unknown = undeclared.unknown

    row = None
    miss = None
    if eligible and not matching_lock:
        local = observer.local_row(
            stage, run_history.local_run_cache_key(run_key), params=params, hashes=hashes
        )
        if isinstance(local, RowFound):
            row = local
        elif local is None:
            # Only a key with no local row filed reads the remote: a filed row that cannot
            # restore the stage leaves it to run, for the reason the lock gave.
            remote = observer.remote_row(stage, run_key, params=params, hashes=hashes)
            if isinstance(remote, RowFound):
                row = remote
            elif remote is not None and remote.kind != "no_row":
                miss = remote
                reason = display.compose(
                    "{reason}; remote run cache: {detail}", reason=reason, detail=remote.detail
                )
    if row is not None:
        undeclared = observer.undeclared_change(stage.name, run_key, row.lock_data)
        if undeclared.changed is None:
            return make_decision(
                stage.name,
                "run_cache",
                LOCAL_RUN_CACHE_REASON if row.source == "local" else REMOTE_RUN_CACHE_REASON,
                force=force,
                run_key=run_key,
                params=params,
                dep_hashes=hashes,
                changes=changes,
                source=row.source,
                row=row,
                unknown=undeclared.unknown,
            )
        reason = undeclared.changed
    return make_decision(
        stage.name,
        "run",
        reason,
        force=force,
        run_key=run_key,
        params=params,
        dep_hashes=hashes,
        changes=changes,
        miss=miss,
        recovery=recovery,
        unknown=unknown,
    )


def unprepared_waits(stage_name: str, waits_on: Sequence[str], *, force: bool) -> Decision:
    """The decision of a stage that waits on ``waits_on`` and whose definition cannot be prepared
    (its fingerprint cannot be computed, for one): ``waits``, with ``decide``'s reason and no run
    key, change or recovery. A run prepares a stage only when it settles it, once the producers it
    waits on are current, so a prediction meets none of that preparation's errors yet."""
    return make_decision(
        stage_name,
        "waits",
        _waits_reason(waits_on),
        force=force,
        run_key=None,
        params=None,
        dep_hashes={},
        waits_on=waits_on,
    )


def _waits_reason(waits_on: Sequence[str]) -> str:
    return f"{UPSTREAM_STALE_REASON_PREFIX} ({', '.join(waits_on)})"


def _waiting_recovery(  # noqa: PLR0913 - what the lock's run key is made of beside the decision's
    stage: DecisionStage,
    params: dict[str, Any],
    hashes: Mapping[types.ArtifactIdentity, HashInfo],
    lock_data: LockData | None,
    changes: ChangeDecision,
    observer: Observer,
) -> Recovery | None:
    """What brings a waiting stage up to date without running it, once each producer it waits
    on is brought up to date: where its lock matches, a pull of the outputs it lacks
    (``Recovery.PULL_OUTPUTS``), or nothing more than its producers' recovery
    (``Recovery.UPSTREAM``) where its outputs are in place; None where it runs on its own, or
    something its result used without declaring it changed.
    ``decide`` keeps it only where each producer it waits on has a recovery."""
    if changes["changed"]:
        return None
    assert lock_data is not None, "a matching lock exists"
    try:
        outputs = observer.outputs(stage, lock_data)
    except exceptions.UnreadableLinkError:
        return None
    # The key its result has once its producers bring back what its lock records
    found = {**lock_data["dep_hashes"], **hashes}
    if all(ref.identity in found for ref in stage.deps.values()):
        run_key = run_history.stage_run_key(
            strip_rerun_marks(stage.fingerprint), params, stage.deps.values(), found, stage.outs
        )
        if observer.undeclared_change(stage.name, run_key, lock_data).changed is not None:
            return None
    if not outputs.unavailable and not outputs.empty_dirs_unrecorded:
        return Recovery.UPSTREAM
    if outputs.unavailable and _pull_restores_all(
        outputs.unavailable, outputs.empty_dirs_unrecorded
    ):
        return Recovery.PULL_OUTPUTS
    return None


def unreadable_source_modules(manifest: Mapping[str, str]) -> set[str]:
    """Read every module in the native unreadable-source marks."""
    return _marked_modules(manifest, UNREADABLE_SOURCE_KEY_PREFIX)


def edited_source_modules(manifest: Mapping[str, str]) -> set[str]:
    """Read every module in the edited-source marks."""
    return _marked_modules(manifest, EDITED_SOURCE_KEY_PREFIX)


def _marked_modules(manifest: Mapping[str, str], prefix: str) -> set[str]:
    return {
        name.strip()
        for key in manifest
        if key.startswith(prefix)
        for name in key.removeprefix(prefix).split(",")
        if name.strip()
    }


def mark_unreadable_source(manifest: dict[str, str], modules: Iterable[str]) -> None:
    """Merge native unreadability into one canonical module list."""
    _mark_source(manifest, UNREADABLE_SOURCE_KEY_PREFIX, modules)


def mark_edited_source(manifest: dict[str, str], modules: Iterable[str]) -> None:
    """Merge edited source into one canonical module list."""
    _mark_source(manifest, EDITED_SOURCE_KEY_PREFIX, modules)


def mark_changed_inputs(manifest: dict[str, str], paths: Sequence[str]) -> None:
    """Record that the inputs ``paths`` changed while the stage ran, so nobody can tell which
    bytes it read."""
    manifest[f"{CHANGED_INPUT_KEY_PREFIX}{named(paths)}"] = ""


def named(paths: Sequence[str]) -> str:
    """``paths`` for a message: the first three, and how many more there are."""
    more = f" and {len(paths) - 3} more" if len(paths) > 3 else ""
    return ", ".join(paths[:3]) + more


def _mark_source(manifest: dict[str, str], prefix: str, modules: Iterable[str]) -> None:
    names = set(modules) | _marked_modules(manifest, prefix)
    for key in tuple(manifest):
        if key.startswith(prefix):
            del manifest[key]
    if names:
        manifest[f"{prefix}{', '.join(sorted(names))}"] = ""


def rerun_mark_reason(manifest: dict[str, str], *, current: bool = False) -> str | None:
    """The first trust-veto reason in `manifest`, worded for the current fingerprint when
    `current` is True and for a previous run's lock otherwise, or None."""
    return _mark_reason(manifest, _RERUN_MARK_PREFIXES, current=current)


def run_only_mark_reason(manifest: dict[str, str]) -> str | None:
    """The rerun reason for a mark that only another run can settle: a module the run imported
    that the fingerprint does not cover, one whose source pivot cannot read, or an input that
    changed while the run read it; or None. An `edited-source:` mark is not one: it says only that
    the run's modules changed after pivot loaded them, and a run in a new pivot process records
    the same fingerprint without it."""
    return _mark_reason(
        manifest,
        (UNCOVERED_IMPORT_KEY_PREFIX, UNREADABLE_SOURCE_KEY_PREFIX, CHANGED_INPUT_KEY_PREFIX),
    )


def _mark_reason(
    manifest: dict[str, str], prefixes: tuple[str, ...], *, current: bool = False
) -> str | None:
    for key in manifest:
        if key.startswith(prefixes):
            prefix = next(one for one in prefixes if key.startswith(one))
            return f"{_RERUN_MARK_REASONS[prefix][int(current)]}: {key.removeprefix(prefix)}"
    return None


def strip_rerun_marks(manifest: dict[str, str]) -> dict[str, str]:
    """`manifest` without its rerun marks: the static fingerprint a run-cache input hash uses."""
    return {
        key: value for key, value in manifest.items() if not key.startswith(_RERUN_MARK_PREFIXES)
    }


def carry_rerun_marks(previous: dict[str, str] | None, manifest: dict[str, str]) -> dict[str, str]:
    """The code manifest `pivot commit` records: `manifest` (the fingerprint, or a lock's manifest
    with its own marks), plus `previous`'s rerun marks when the static code is the same on both
    sides.
    """
    if previous is None:
        return manifest
    markers = {
        key: value for key, value in previous.items() if key.startswith(_RERUN_MARK_PREFIXES)
    }
    if not markers:
        return manifest
    if strip_rerun_marks(previous) != strip_rerun_marks(manifest):
        return manifest
    return {**manifest, **markers}


def records_no_executable_bits(lock_data: LockData) -> bool:
    """Whether ``lock_data`` records a single file, a dependency or an output, with no
    executable bit (``isexec`` None): a lock written before Pivot recorded the bit. It cannot say
    whether its files had the bit, so it never settles its stage. A directory's listing records
    its files' bits, so a lock that records only directories is not one."""
    return any(
        "nfiles" not in hash_info and hash_info["isexec"] is None
        for hashes in (lock_data["dep_hashes"], lock_data["output_hashes"])
        for hash_info in hashes.values()
    )


def check_stage(
    lock_data: LockData | None,
    fingerprint: dict[str, str],
    params: dict[str, Any],
    dep_hashes: dict[ArtifactIdentity, HashInfo],
    out_paths: list[ArtifactIdentity],
    *,
    explain: bool = True,
    force: bool = False,
    unavailable_reads: UnavailableReads | None = None,
) -> ChangeDecision:
    """The lock comparison of the one skip decision, ``decide``. Against a lock it makes every
    comparison, and its decision carries the code, param and dependency changes it found; a
    caller outside this repository passes ``explain``, and either value gives that comparison.

    A lock with a rerun mark (its run executed code its fingerprint does not describe) never
    matches, and names why (``rerun_mark_reason``). A current fingerprint with such a mark (its
    source cannot be trusted now) is changed even when the lock records the same manifest. The
    decision never restores either stage from a run-cache row (``decide``).

    ``unavailable_reads`` says why objects the lock records its run read by hash are in neither
    the cache nor the remote (``reads.unavailable``), or is None. Such a stage cannot be run again
    as it ran, so it is changed, with that reason when nothing else changed; then, when a usable
    remote may hold the objects, ``recovery`` says ``pivot pull`` fetches them.

    A lock that records a single file with no executable bit (``records_no_executable_bits``)
    is changed, with ``NO_EXECUTABLE_BITS_REASON`` only when no other reason applies: ``force``,
    code or a rerun mark, params, a dependency, output paths and unavailable reads each win.

    With ``core.watch_undeclared`` on and its packages installed, the engine says what changed
    (``lock_record.changes``), and Pivot compares only where the engine has a fault.

    ``decide`` passes ``unavailable_reads`` for the lock it passes, and reads the stage's
    run-cache rows only after this returns changed=True.
    """
    del explain
    current_mark = rerun_mark_reason(fingerprint, current=True)
    marked_reason = rerun_mark_reason(lock_data["code_manifest"]) if lock_data is not None else None
    if lock_data is None:
        return ChangeDecision(changed=True, reason=current_mark or "No previous run")

    without_bits = records_no_executable_bits(lock_data)
    told: lock_record.Changes | None = None
    if config.get_watch_undeclared() and lock_record.has_engine():
        try:
            told = lock_record.changes(
                lock_data,
                fingerprint,
                params,
                dep_hashes,
                out_paths,
                source_trusted=current_mark is None,
                reads_available=unavailable_reads is None,
                bits_recorded=not without_bits,
            )
        except lock_record.EngineError as fault:  # which never fails a stage
            lock_record.warn_unasked(str(fault))
    if told is not None:
        holds, code_changes, param_changes, dep_changes, out_changed = told
    else:
        code_changes = diff_code_manifests(lock_data["code_manifest"], fingerprint)
        param_changes = diff_params(lock_data["params"], params)
        dep_changes = diff_dep_hashes(lock_data["dep_hashes"], dep_hashes)
        out_changed = sorted(out_paths) != sorted(lock_data["output_hashes"].keys())
        holds = not (without_bits or code_changes or param_changes or dep_changes or out_changed)

    if not (code_changes or param_changes or dep_changes or out_changed) and (
        unavailable_reads is not None
    ):
        decision = _unavailable_reads_decision(unavailable_reads)
    else:
        decision = ChangeDecision(
            changed=force or not holds,
            reason=marked_reason
            or _first_reason(code_changes, param_changes, dep_changes, out_changed, force)
            or (NO_EXECUTABLE_BITS_REASON if without_bits else ""),
        )
    if current_mark is not None:
        decision["changed"] = True
        decision["reason"] = current_mark
        # `recovery` promises that a pull alone brings the stage up to date; untrusted current
        # source still needs a run, so the diffs stay and the promise goes.
        decision.pop("recovery", None)
    decision["code_changes"] = code_changes
    decision["param_changes"] = param_changes
    decision["dep_changes"] = dep_changes
    return decision


def _unavailable_reads_decision(unavailable_reads: UnavailableReads) -> ChangeDecision:
    """The decision for a lock nothing changed but whose read objects are unavailable."""
    decision = ChangeDecision(changed=True, reason=unavailable_reads["reason"])
    if unavailable_reads["pullable"]:
        decision["recovery"] = Recovery.PULL_READS
    return decision


def _first_reason(
    code_changes: list[CodeChange],
    param_changes: list[ParamChange],
    dep_changes: list[DepChange],
    out_changed: bool,
    force: bool,
) -> str:
    # Actual changes take precedence over "forced" — force is the fallback
    # reason when nothing else changed.
    if code_changes:
        rewired = sorted(
            {
                change["key"].removeprefix("wire:").split(":", 1)[0]
                for change in code_changes
                if change["key"].startswith("wire:")
            }
        )
        if rewired:
            return f"Inputs rewired: {', '.join(rewired)}"
        return "Code changed"
    if param_changes:
        return "Params changed"
    if dep_changes:
        return "Input dependencies changed"
    if out_changed:
        return "Output paths changed"
    if force:
        return "forced"
    return ""


def lock_change_reason(explanation: types.StageExplanation) -> str:
    """Why ``explanation``'s lock does not match, from the differences it carries: the reason the
    lock comparison gives first for them (``check_stage``), or "" when it carries none, as when
    the stage has no lock or only its output paths, read objects or executable bits differ."""
    return _first_reason(
        explanation["code_changes"],
        explanation["param_changes"],
        explanation["dep_changes"],
        out_changed=False,
        force=False,
    )


# ---------------------------------------------------------------------------
# Diff helpers
# ---------------------------------------------------------------------------


def diff_code_manifests(old: dict[str, str], new: dict[str, str]) -> list[CodeChange]:
    changes = list[CodeChange]()
    all_keys = sorted(set(old.keys()) | set(new.keys()))
    for key in all_keys:
        in_old = key in old
        in_new = key in new
        if not in_old:
            changes.append(
                CodeChange(key=key, old_hash=None, new_hash=new[key], change_type=ChangeType.ADDED)
            )
        elif not in_new:
            changes.append(
                CodeChange(
                    key=key, old_hash=old[key], new_hash=None, change_type=ChangeType.REMOVED
                )
            )
        elif old[key] != new[key]:
            changes.append(
                CodeChange(
                    key=key, old_hash=old[key], new_hash=new[key], change_type=ChangeType.MODIFIED
                )
            )
    return changes


def diff_params(old: dict[str, Any], new: dict[str, Any]) -> list[ParamChange]:
    changes = list[ParamChange]()
    all_keys = sorted(set(old.keys()) | set(new.keys()))
    for key in all_keys:
        in_old = key in old
        in_new = key in new
        if not in_old:
            changes.append(
                ParamChange(
                    key=key, old_value=None, new_value=new[key], change_type=ChangeType.ADDED
                )
            )
        elif not in_new:
            changes.append(
                ParamChange(
                    key=key, old_value=old[key], new_value=None, change_type=ChangeType.REMOVED
                )
            )
        elif not params_equal(old[key], new[key]):
            changes.append(
                ParamChange(
                    key=key, old_value=old[key], new_value=new[key], change_type=ChangeType.MODIFIED
                )
            )
    return changes


def params_equal(old: object, new: object) -> bool:
    """Compare recorded and current params by their canonical JSON text.

    Both sides are JSON-mode dumps with set members already sorted
    (``parameters.get_effective_params``), so the text is the canonical encoding. Python
    equality alone would call a NaN param changed on every run, because nan != nan.
    """
    try:
        with gc_guard.pause_gc():
            return json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True)
    except RecursionError:
        # Current params are capped at depth 254 by Pydantic, so a value past CPython's C JSON
        # recursion limit cannot equal them.
        return False


def diff_dep_hashes(
    old: dict[ArtifactIdentity, HashInfo], new: dict[ArtifactIdentity, HashInfo]
) -> list[DepChange]:
    changes = list[DepChange]()
    all_keys = sorted(set(old.keys()) | set(new.keys()), key=identity_key)
    for key in all_keys:
        in_old = key in old
        in_new = key in new
        if not in_old:
            changes.append(
                DepChange(
                    identity=key,
                    old_hash=None,
                    new_hash=new[key]["hash"],
                    change_type=ChangeType.ADDED,
                )
            )
        elif not in_new:
            changes.append(
                DepChange(
                    identity=key,
                    old_hash=old[key]["hash"],
                    new_hash=None,
                    change_type=ChangeType.REMOVED,
                )
            )
        else:
            if not records_match(old[key], new[key]):
                changes.append(
                    DepChange(
                        identity=key,
                        old_hash=old[key]["hash"],
                        new_hash=new[key]["hash"],
                        change_type=ChangeType.MODIFIED,
                    )
                )
    return changes


def records_match(old: HashInfo, new: HashInfo) -> bool:
    """Whether a lock's record ``old`` of an input or an output and its current record ``new`` are
    the same: a directory's whole records, and a file's hash and executable bit, where a bit
    unknown on either side (``isexec`` None: the lock's, in a lock written before Pivot recorded
    the bit, or the current one, taken from such a producer lock) agrees with any
    (``types.bits_agree``)."""
    if "nfiles" in old or "nfiles" in new:
        return old == new
    return old["hash"] == new["hash"] and types.bits_agree(old["isexec"], new["isexec"])


def _pull_restores_all(
    unavailable: list[types.ArtifactRef], empty_dirs_unrecorded: list[types.ArtifactRef]
) -> bool:
    """Whether ``pivot pull`` restores every output of ``unavailable``: none is a metric, which is
    not cached, and no output holds empty directories its listing does not record, which a
    restore would delete."""
    return not empty_dirs_unrecorded and all(
        ref.tag is not types.ArtifactTag.METRIC for ref in unavailable
    )
