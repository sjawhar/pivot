"""Unified skip detection — single source of truth for 'will this stage run?'

Covers Tier 2 (lock file comparison). Tier 1 (generation check) is invoked by
callers before this function when a StateDB is available. Tier 3 (run cache)
is handled by callers after this function when changed=True.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from pivot import gc_guard, types
from pivot.types import (
    ArtifactIdentity,
    ChangeDecision,
    ChangeType,
    CodeChange,
    DepChange,
    HashInfo,
    LockData,
    ParamChange,
    Recovery,
    UnavailableReads,
    identity_key,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

# A code manifest carries one of these prefixes, followed by module names, when it does not
# describe the user code its stage runs: modules a run imported that the fingerprint does not
# cover, modules that changed after the pivot process that fingerprinted the stage loaded them,
# or modules whose source pivot cannot read. A run writes them into its lock, and a current
# fingerprint carries the last two when the check already knows them. Either one vetoes reuse
# through the generation, the lock and the run cache, even when the two manifests are equal.
UNCOVERED_IMPORT_KEY_PREFIX = "uncovered-import:"
EDITED_SOURCE_KEY_PREFIX = "edited-source:"
UNREADABLE_SOURCE_KEY_PREFIX = "unreadable-source:"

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
}

# The reason a lock gives that records a single file with no executable bit, when nothing else
# makes its stage changed (``records_no_executable_bits``)
NO_EXECUTABLE_BITS_REASON = "Lock written before Pivot recorded executable bits"


def _is_rerun_mark(key: str) -> bool:
    return key.startswith(tuple(_RERUN_MARK_REASONS))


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
    return _mark_reason(manifest, tuple(_RERUN_MARK_REASONS), current=current)


def unseen_code_mark_reason(manifest: dict[str, str]) -> str | None:
    """The rerun reason for a mark that records code no fingerprint describes: a module the run
    imported that the fingerprint does not cover, or one whose source pivot cannot read; or None.
    An `edited-source:` mark is not one: it says only that the run's modules changed after pivot
    loaded them, and a run in a new pivot process records the same fingerprint without it."""
    return _mark_reason(manifest, (UNCOVERED_IMPORT_KEY_PREFIX, UNREADABLE_SOURCE_KEY_PREFIX))


def _mark_reason(
    manifest: dict[str, str], prefixes: tuple[str, ...], *, current: bool = False
) -> str | None:
    for key in manifest:
        for prefix in prefixes:
            if key.startswith(prefix):
                return f"{_RERUN_MARK_REASONS[prefix][int(current)]}: {key.removeprefix(prefix)}"
    return None


def strip_rerun_marks(manifest: dict[str, str]) -> dict[str, str]:
    """`manifest` without its rerun marks: the static fingerprint a run-cache input hash uses."""
    return {key: value for key, value in manifest.items() if not _is_rerun_mark(key)}


def carry_rerun_marks(previous: dict[str, str] | None, manifest: dict[str, str]) -> dict[str, str]:
    """The code manifest `pivot commit` records: `manifest` (the fingerprint, or a lock's manifest
    with its own marks), plus `previous`'s rerun marks when the static code is the same on both
    sides.
    """
    if previous is None:
        return manifest
    markers = {key: value for key, value in previous.items() if _is_rerun_mark(key)}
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
    explain: bool = False,
    force: bool = False,
    unavailable_reads: UnavailableReads | None = None,
) -> ChangeDecision:
    """Single source of truth for Tier 2 skip detection.

    When explain=False (engine/repro), short-circuits at first detected change.
    When explain=True (status/explain), evaluates all comparisons exhaustively.

    A lock with a rerun mark (its run executed code its fingerprint does not describe) never
    matches, and names why (``rerun_mark_reason``). A current fingerprint with such a mark (its
    source cannot be trusted now) is changed even when the lock records the same manifest. The
    run-cache tier never restores either stage (``worker.take_run_cache_row``).

    ``unavailable_reads`` says why objects the lock records its run read by hash are in neither
    the cache nor the remote (``reads.unavailable``), or is None. Such a stage cannot be run again
    as it ran, so it is changed, with that reason when nothing else changed; then, when a usable
    remote may hold the objects, ``recovery`` says ``pivot pull`` fetches them.

    A lock that records a single file with no executable bit (``records_no_executable_bits``)
    is changed, with ``NO_EXECUTABLE_BITS_REASON`` only when no other reason applies: ``force``,
    code or a rerun mark, params, a dependency, output paths and unavailable reads each win.

    Callers are responsible for:
    - Tier 1 (generation check via can_skip_via_generation) before calling this
    - Tier 3 (run cache, ``worker.take_run_cache_row``) after this returns changed=True
    - ``unavailable_reads`` for the lock they pass
    """
    current_mark = rerun_mark_reason(fingerprint, current=True)
    marked_reason = rerun_mark_reason(lock_data["code_manifest"]) if lock_data is not None else None
    if force and not explain and current_mark is None:
        return ChangeDecision(changed=True, reason="forced")

    if lock_data is None:
        return ChangeDecision(changed=True, reason=current_mark or "No previous run")

    # Fast path: cheap dict equality, no detailed diffs or path conversion.
    if not explain:
        if current_mark is not None:
            return ChangeDecision(changed=True, reason=current_mark)
        if lock_data["code_manifest"] != fingerprint:
            return ChangeDecision(changed=True, reason=marked_reason or "Code changed")
        if not params_equal(lock_data["params"], params):
            return ChangeDecision(changed=True, reason="Params changed")
        if not _dep_hashes_match(lock_data["dep_hashes"], dep_hashes):
            return ChangeDecision(changed=True, reason="Input dependencies changed")
        if sorted(lock_data["output_hashes"].keys()) != sorted(out_paths):
            return ChangeDecision(changed=True, reason="Output paths changed")
        if unavailable_reads is not None:
            return _unavailable_reads_decision(unavailable_reads)
        if records_no_executable_bits(lock_data):
            return ChangeDecision(changed=True, reason=NO_EXECUTABLE_BITS_REASON)
        return ChangeDecision(changed=False, reason="")

    # Explain path: full diffs for all categories.
    code_changes = diff_code_manifests(lock_data["code_manifest"], fingerprint)
    param_changes = diff_params(lock_data["params"], params)
    dep_changes = diff_dep_hashes(lock_data["dep_hashes"], dep_hashes)

    locked_out_paths = sorted(lock_data["output_hashes"].keys())
    out_changed = sorted(out_paths) != locked_out_paths
    without_bits = records_no_executable_bits(lock_data)

    if not (code_changes or param_changes or dep_changes or out_changed) and (
        unavailable_reads is not None
    ):
        decision = _unavailable_reads_decision(unavailable_reads)
    else:
        decision = ChangeDecision(
            changed=force
            or without_bits
            or bool(code_changes or param_changes or dep_changes or out_changed),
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
            if not _records_match(old[key], new[key]):
                changes.append(
                    DepChange(
                        identity=key,
                        old_hash=old[key]["hash"],
                        new_hash=new[key]["hash"],
                        change_type=ChangeType.MODIFIED,
                    )
                )
    return changes


def _dep_hashes_match(
    old: dict[ArtifactIdentity, HashInfo], new: dict[ArtifactIdentity, HashInfo]
) -> bool:
    return old.keys() == new.keys() and all(_records_match(old[key], new[key]) for key in old)


def _records_match(old: HashInfo, new: HashInfo) -> bool:
    """Whether a dependency's locked record ``old`` and its current record ``new`` are the same
    input: a directory's whole records, and a file's hash and executable bit, where a bit unknown
    on either side (``isexec`` None: the lock's, in a lock written before Pivot recorded the bit,
    or the current one, taken from such a producer lock) agrees with any (``types.bits_agree``)."""
    if "nfiles" in old or "nfiles" in new:
        return old == new
    return old["hash"] == new["hash"] and types.bits_agree(old["isexec"], new["isexec"])
