"""Tests for skip.check_stage, the lock comparison, and skip.decide, the one skip decision."""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pydantic
import pytest
import yaml

from pivot import (
    decision_inputs,
    exceptions,
    loaders,
    lock_record,
    parameters,
    run_history,
    skip,
    stage_def,
)
from pivot import explain as explain_mod
from pivot.remote import run_cache
from pivot.storage import cache, disk, lock, stage_files, state
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    ChangeDecision,
    ChangeType,
    DeferredWrites,
    DepChange,
    DirHash,
    FileHash,
    HashInfo,
    LockData,
    Recovery,
    UnavailableReads,
    UndeclaredAnswer,
)
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Sequence

    from pivot.types import DecisionOutcome


def _id(producer: str, key: str | None = None) -> ArtifactIdentity:
    return ArtifactIdentity(producer, key)


def _helper_make_lock_data(
    *,
    code_manifest: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    dep_hashes: dict[ArtifactIdentity, HashInfo] | None = None,
    output_hashes: dict[ArtifactIdentity, HashInfo] | None = None,
) -> LockData:
    return LockData(
        code_manifest=code_manifest or {"func:main": "abc123"},
        params=params or {"lr": 0.01},
        dep_hashes=dep_hashes or {_id("input"): FileHash(hash="hash_a", isexec=False)},
        output_hashes=output_hashes
        or {_id("stage", "output"): FileHash(hash="hash_out", isexec=False)},
    )


# =============================================================================
# No lock data (first run)
# =============================================================================


def test_no_lock_data_returns_changed() -> None:
    result = skip.check_stage(
        lock_data=None,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert "No previous run" in result["reason"]


# =============================================================================
# The reason of each kind of change
# =============================================================================


def test_code_changed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "DIFFERENT"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert "Code changed" in result["reason"]


def test_params_changed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.99},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert "Params changed" in result["reason"]


def test_deps_changed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="DIFFERENT", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert "dependencies changed" in result["reason"]


def test_out_paths_changed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output"), _id("stage", "new_output")],
    )
    assert result["changed"] is True
    assert "Output paths changed" in result["reason"]


# =============================================================================
# The changes of each kind, each comparison made
# =============================================================================


def test_returns_all_changes() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "DIFFERENT"},
        params={"lr": 0.99},
        dep_hashes={_id("input"): FileHash(hash="DIFFERENT", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert len(result.get("code_changes", [])) > 0
    assert len(result.get("param_changes", [])) > 0
    assert len(result.get("dep_changes", [])) > 0


@pytest.mark.parametrize("explain", [True, False])
def test_check_stage_takes_explain_and_makes_every_comparison(explain: bool) -> None:
    """A caller outside this repository passes the lock's inputs positionally and ``explain``:
    either value gives the full comparison, the one ``decide`` reads, with its ``changed``,
    ``reason`` and ``code_changes``."""
    lock_data = _helper_make_lock_data()
    dep_hashes: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): FileHash(hash="hash_a", isexec=False)
    }
    fingerprint, params, out_paths = (
        {"func:main": "DIFFERENT"},
        {"lr": 0.99},
        [_id("stage", "output")],
    )

    result = skip.check_stage(
        lock_data, fingerprint, params, dep_hashes, out_paths, explain=explain
    )

    assert result == skip.check_stage(lock_data, fingerprint, params, dep_hashes, out_paths)
    assert (result["changed"], result["reason"]) == (True, "Code changed")
    assert [change["key"] for change in result.get("code_changes", [])] == ["func:main"]
    assert [change["key"] for change in result.get("param_changes", [])] == ["lr"]


def test_nothing_changed_reports_no_change() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is False
    assert result.get("code_changes", []) == []
    assert result.get("param_changes", []) == []
    assert result.get("dep_changes", []) == []


def test_force_with_no_changes() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        force=True,
    )
    assert result["changed"] is True
    assert "forced" in result["reason"]
    assert result.get("code_changes") == []
    assert result.get("param_changes") == []
    assert result.get("dep_changes") == []


# =============================================================================
# Edge cases
# =============================================================================


def test_new_dep_added() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={
            _id("input"): {"hash": "hash_a", "isexec": False},
            _id("extra"): FileHash(hash="hash_b", isexec=False),
        },
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    added = [c for c in dep_changes if c["change_type"] == "added"]
    assert len(added) == 1


def test_dep_removed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    removed = [c for c in dep_changes if c["change_type"] == "removed"]
    assert len(removed) == 1


def test_code_function_added() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123", "func:helper": "def456"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    code_changes = result.get("code_changes", [])
    added = [c for c in code_changes if c["change_type"] == "added"]
    assert len(added) == 1
    assert added[0]["key"] == "func:helper"


def test_group_dep_detects_added_key() -> None:
    lock_data = _helper_make_lock_data(
        dep_hashes={
            _id("group"): DirHash(hash="group_hash", size=1, nfiles=1),
        },
    )
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("group"): DirHash(hash="group_hash_with_y", size=2, nfiles=2)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    assert dep_changes[0]["identity"] == _id("group")


def test_group_dep_detects_accessed_key_change() -> None:
    lock_data = _helper_make_lock_data(
        dep_hashes={
            _id("group"): DirHash(hash="group_hash", size=1, nfiles=1),
        },
    )
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("group"): DirHash(hash="group_hash_changed", size=1, nfiles=1)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    assert dep_changes[0]["identity"] == _id("group")


# =============================================================================
# ArtifactIdentity-keyed dep_hashes
# =============================================================================


def test_input_changes_identity_keyed() -> None:
    """input_changes works with ArtifactIdentity-keyed dicts and returns ArtifactIdentity."""
    old: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): FileHash(hash="aaa", isexec=False),
        _id("features", "emb"): FileHash(hash="bbb", isexec=False),
    }
    new: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): FileHash(hash="aaa_changed", isexec=False),
        _id("features", "emb"): FileHash(hash="bbb", isexec=False),
        _id("extra"): FileHash(hash="ccc", isexec=False),
    }
    changes = lock_record.input_changes(old, new)
    assert len(changes) == 2, f"Expected 2 changes, got {changes}"
    # Modified
    modified = [c for c in changes if c["change_type"] == "modified"]
    assert len(modified) == 1
    assert modified[0]["identity"] == _id("input")
    assert isinstance(modified[0]["identity"], ArtifactIdentity)
    # Added
    added = [c for c in changes if c["change_type"] == "added"]
    assert len(added) == 1
    assert added[0]["identity"] == _id("extra")


def test_input_changes_orders_keyless_and_keyed_dependencies_of_one_producer() -> None:
    old: dict[ArtifactIdentity, HashInfo] = {
        _id("plan"): FileHash(hash="directory-before", isexec=False),
        _id("plan", "removed"): FileHash(hash="gone", isexec=False),
        _id("plan", "unchanged"): FileHash(hash="same", isexec=False),
    }
    new: dict[ArtifactIdentity, HashInfo] = {
        _id("plan", "unchanged"): FileHash(hash="same", isexec=False),
        _id("plan", "added"): FileHash(hash="new", isexec=False),
        _id("plan"): FileHash(hash="directory-after", isexec=False),
    }

    changes = lock_record.input_changes(old, new)

    assert [
        (change["identity"], change["change_type"], change["old_hash"], change["new_hash"])
        for change in changes
    ] == [
        (_id("plan"), "modified", "directory-before", "directory-after"),
        (_id("plan", "added"), "added", None, "new"),
        (_id("plan", "removed"), "removed", "gone", None),
    ]


def test_check_stage_identity_keyed_dep_hashes() -> None:
    """check_stage accepts ArtifactIdentity-keyed dep_hashes and out_paths."""
    lock_data = LockData(
        code_manifest={"func:main": "abc"},
        params={},
        dep_hashes={_id("input"): FileHash(hash="aaa", isexec=False)},
        output_hashes={_id("stage", "out"): FileHash(hash="bbb", isexec=False)},
    )
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc"},
        params={},
        dep_hashes={_id("input"): FileHash(hash="aaa", isexec=False)},
        out_paths=[_id("stage", "out")],
    )
    assert result["changed"] is False


def test_check_stage_identity_keyed_dep_change_detected() -> None:
    """check_stage detects changes in ArtifactIdentity-keyed dep_hashes."""
    lock_data = LockData(
        code_manifest={"func:main": "abc"},
        params={},
        dep_hashes={_id("input"): FileHash(hash="aaa", isexec=False)},
        output_hashes={_id("stage", "out"): FileHash(hash="bbb", isexec=False)},
    )
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc"},
        params={},
        dep_hashes={_id("input"): FileHash(hash="CHANGED", isexec=False)},
        out_paths=[_id("stage", "out")],
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    assert len(dep_changes) == 1
    assert dep_changes[0]["identity"] == _id("input")


def test_output_paths_change_is_stale() -> None:
    """Status must call a stage stale when only its declared outputs changed, as repro does."""
    lock_data = _helper_make_lock_data(
        output_hashes={_id("stage", "old"): FileHash(hash="h", isexec=False)}
    )
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "new")],
    )
    assert result["changed"] is True
    assert result["reason"] == "Output paths changed"


def test_added_and_removed_params_are_reported() -> None:
    """A param that appears or disappears is a change, not only a param whose value moved."""
    lock_data = _helper_make_lock_data(params={"lr": 0.01, "old_only": 1})
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01, "new_only": 2},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert "param_changes" in result, "the comparison must report param changes"
    changes = {c["key"]: c["change_type"] for c in result["param_changes"]}
    assert changes == {"new_only": "added", "old_only": "removed"}


def test_unchanged_stage_has_empty_reason() -> None:
    """Callers print their own 'unchanged' label only when the reason is empty."""
    result = skip.check_stage(
        lock_data=_helper_make_lock_data(),
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is False
    assert result["reason"] == ""


# =============================================================================
# Rerun marks (uncovered import, edited source, changed input) carried by pivot commit
# =============================================================================

_UNCOVERED_MARK = f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}helpers, helpers.lib"
_EDITED_MARK = f"{skip.EDITED_SOURCE_KEY_PREFIX}helpers"
_UNREADABLE_MARK = f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}helpers"
_CHANGED_INPUT_MARK = f"{skip.CHANGED_INPUT_KEY_PREFIX}data/raw/words.txt"


@pytest.mark.parametrize("mark", [_UNCOVERED_MARK, _EDITED_MARK, _CHANGED_INPUT_MARK])
def test_carry_rerun_marks_keeps_marker_when_static_fingerprint_is_unchanged(mark: str) -> None:
    fingerprint = {"self:count": "aa", "module:helpers": ""}

    carried = skip.carry_rerun_marks({**fingerprint, mark: ""}, fingerprint)

    assert carried == {**fingerprint, mark: ""}
    assert skip.rerun_mark_reason(carried) is not None


@pytest.mark.parametrize("mark", [_UNCOVERED_MARK, _EDITED_MARK, _CHANGED_INPUT_MARK])
def test_carry_rerun_marks_does_not_carry_the_marks_of_other_static_code(mark: str) -> None:
    """Marks set for other static code describe a run of that code, so they are not carried."""
    previous = {"self:count": "aa", mark: ""}
    fingerprint = {"self:count": "bb"}

    assert skip.carry_rerun_marks(previous, fingerprint) == fingerprint


@pytest.mark.parametrize(
    ("mark", "run_only"),
    [
        pytest.param(_UNCOVERED_MARK, True, id="uncovered-import"),
        pytest.param(_UNREADABLE_MARK, True, id="unreadable-source"),
        pytest.param(_CHANGED_INPUT_MARK, True, id="changed-input"),
        pytest.param(_EDITED_MARK, False, id="edited-source"),
    ],
)
def test_run_only_mark_reason_names_the_marks_a_commit_may_not_drop(
    mark: str, run_only: bool
) -> None:
    """The "trust me" commit refuses over an `uncovered-import:` or `unreadable-source:` mark of
    other code: no fingerprint describes the code it records. It refuses over a `changed-input:`
    mark too: nobody knows which bytes gave the outputs. An `edited-source:` mark alone is not
    one."""
    reason = skip.run_only_mark_reason({"self:count": "aa", mark: ""})

    assert reason == (skip.rerun_mark_reason({mark: ""}) if run_only else None)


def test_carry_rerun_marks_without_a_marked_lock_returns_the_fingerprint() -> None:
    fingerprint = {"self:count": "aa"}

    assert skip.carry_rerun_marks(None, fingerprint) == fingerprint
    assert skip.carry_rerun_marks(dict(fingerprint), fingerprint) == fingerprint


def test_carry_rerun_marks_onto_a_marked_manifest_of_the_same_static_code_keeps_both() -> None:
    """`pivot commit` of a stale `--no-commit` record keeps the lock's manifest, its own marks
    included, and adds the record's marks when the static code is the same on both sides."""
    lock_manifest = {"self:count": "aa", _EDITED_MARK: ""}

    carried = skip.carry_rerun_marks({"self:count": "aa", _UNCOVERED_MARK: ""}, lock_manifest)

    assert carried == {"self:count": "aa", _EDITED_MARK: "", _UNCOVERED_MARK: ""}
    assert skip.carry_rerun_marks({"self:count": "bb", _UNCOVERED_MARK: ""}, lock_manifest) == (
        lock_manifest
    )


@pytest.mark.parametrize(
    ("mark", "reason"),
    [
        (
            _UNCOVERED_MARK,
            "Previous run imported modules its fingerprint does not cover: helpers, helpers.lib",
        ),
        (_EDITED_MARK, "Previous run imported modules edited after pivot loaded them: helpers"),
    ],
)
def test_marked_lock_reruns_with_its_reason(mark: str, reason: str) -> None:
    """A lock with either mark never matches its fingerprint, and names why. The decision
    also refuses run-cache rows for it (``test_decide_reads_no_row_for_an_ineligible_stage``)."""
    fingerprint = {"self:count": "aa"}
    lock_data = LockData(
        code_manifest={**fingerprint, mark: ""},
        params={},
        dep_hashes={},
        output_hashes={},
    )

    decision = skip.check_stage(lock_data, fingerprint, {}, {}, [])

    assert decision["changed"] is True
    assert decision["reason"] == reason


# =============================================================================
# Objects the previous run read by hash, now in neither the cache nor the remote
# =============================================================================

_UNAVAILABLE = UnavailableReads(
    reason="Read objects missing from the cache: 0123456789abcdef (no remote is configured)",
    pullable=False,
)
_UNSEEN = UnavailableReads(
    reason="Read objects missing from the cache: 0123456789abcdef (pivot has not seen them on "
    + "remote 'origin'; `pivot pull` fetches them)",
    pullable=True,
)


def test_a_current_lock_whose_read_objects_are_unavailable_is_changed() -> None:
    lock_data = _helper_make_lock_data()

    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        unavailable_reads=_UNAVAILABLE,
    )

    assert decision["changed"] is True
    assert decision["reason"] == _UNAVAILABLE["reason"]
    assert "recovery" not in decision, "with no remote to pull from, only a run recovers it"


def test_read_objects_a_remote_may_hold_are_recovered_by_pull() -> None:
    """The decision says, in a field and not in its reason's text, that `pivot pull` brings the
    stage up to date: `pivot status` suggests it from that field."""
    lock_data = _helper_make_lock_data()

    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        unavailable_reads=_UNSEEN,
    )

    assert decision["changed"] is True
    assert decision["reason"] == _UNSEEN["reason"]
    assert "recovery" in decision and decision["recovery"] is Recovery.PULL_READS, decision


@pytest.mark.parametrize("unavailable", [_UNAVAILABLE, _UNSEEN], ids=["no-remote", "unseen"])
def test_a_code_change_is_named_before_unavailable_read_objects(
    unavailable: UnavailableReads,
) -> None:
    lock_data = _helper_make_lock_data()

    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "DIFFERENT"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        unavailable_reads=unavailable,
    )

    assert decision["changed"] is True
    assert decision["reason"] == "Code changed"
    assert "recovery" not in decision, "pulling cannot undo a code change"


# =============================================================================
# A lock written before Pivot recorded executable bits
# =============================================================================

# The reason of a lock that records a single file with no executable bit
_NO_BITS_REASON = "Lock written before Pivot recorded executable bits"
_STAGE = "p/stage"
_OUTPUT = _id(_STAGE)
_FILE_DEP = _id("p/a")
_DIRECTORY_DEP = _id("p/tree")
_MANIFEST = {"self:stage": "0123456789abcdef"}
_PARAMS: dict[str, Any] = {"n": 1}
_DEP_HASH = "0123456789abcdef"
_OUTPUT_HASH = "fedcba9876543210"
_OTHER_HASH = "00112233445566ff"
# Lock file entries as Pivot 0.14.0 writes them: a single file by its hash alone, and a directory
# by the hash of its listing, which records each member's bit, its size and its file count
_FILE_DEP_ENTRY: dict[str, object] = {"producer": "p/a", "key": None, "hash": _DEP_HASH}
_FILE_OUT_ENTRY: dict[str, object] = {"key": None, "hash": _OUTPUT_HASH}
_DIRECTORY_DEP_ENTRY: dict[str, object] = {
    "producer": "p/tree",
    "key": None,
    "listing": _DEP_HASH,
    "size": 3,
    "nfiles": 1,
}
_DIRECTORY_OUT_ENTRY: dict[str, object] = {
    "key": None,
    "listing": _OUTPUT_HASH,
    "size": 5,
    "nfiles": 2,
}


def _helper_lock_file(
    deps: list[dict[str, object]],
    outs: list[dict[str, object]],
    *,
    manifest: dict[str, str] | None = None,
) -> dict[str, object]:
    """A lock file of ``p/stage`` that records only files, as Pivot writes it (schema 3, which
    Pivot 0.14.0 writes too): ``deps`` and ``outs`` at the top level."""
    return {
        "schema_version": 3,
        "code_manifest": manifest or _MANIFEST,
        "params": _PARAMS,
        "deps": deps,
        "outs": outs,
    }


def _helper_listed_lock_file(
    deps: list[dict[str, object]], outs: list[dict[str, object]]
) -> dict[str, object]:
    """A lock file of ``p/stage`` that records a directory, as Pivot writes it: every entry under
    ``records``."""
    return {
        "schema_version": 3,
        "code_manifest": _MANIFEST,
        "params": _PARAMS,
        "deps": [],
        "outs": [],
        "records": {"deps": deps, "outs": outs},
    }


def _helper_read_lock(
    tmp_path: pathlib.Path, document: dict[str, object] | None
) -> LockData | None:
    """``p/stage``'s lock as every caller of ``check_stage`` reads it (``StageLock.read``), from a
    lock file holding ``document``; None, as for a stage that never ran, when it is None."""
    stage_lock = lock.StageLock(_STAGE, tmp_path / "stages")
    if document is not None:
        stage_lock.path.parent.mkdir(parents=True)
        stage_lock.path.write_text(yaml.safe_dump(document))
    return stage_lock.read(foresee=None)


def test_check_stage_changes_a_lock_without_executable_bits(tmp_path: pathlib.Path) -> None:
    """A lock Pivot 0.14.0 wrote records a single file by its hash alone, so it cannot say whether
    that file had its executable bit. Such a lock is changed, with a reason that says so, though
    its code, params and outputs all match: here the lock of a stage with no dependency and one
    single-file output."""
    lock_data = _helper_read_lock(tmp_path, _helper_lock_file([], [_FILE_OUT_ENTRY]))

    decision = skip.check_stage(lock_data, _MANIFEST, _PARAMS, {}, [_OUTPUT])

    assert decision == ChangeDecision(
        changed=True, reason=_NO_BITS_REASON, code_changes=[], param_changes=[], dep_changes=[]
    )


def test_check_stage_keeps_a_directory_only_lock_without_bits(tmp_path: pathlib.Path) -> None:
    """A lock that records only directories names no single file: each member's bit is in its
    directory's listing. So the lock Pivot 0.14.0 wrote for such a stage stays unchanged."""
    lock_data = _helper_read_lock(
        tmp_path, _helper_listed_lock_file([_DIRECTORY_DEP_ENTRY], [_DIRECTORY_OUT_ENTRY])
    )

    decision = skip.check_stage(
        lock_data,
        _MANIFEST,
        _PARAMS,
        {_DIRECTORY_DEP: DirHash(hash=_DEP_HASH, size=3, nfiles=1)},
        [_OUTPUT],
    )

    assert decision == ChangeDecision(
        changed=False, reason="", code_changes=[], param_changes=[], dep_changes=[]
    )


def test_input_changes_reports_a_bit_only_change() -> None:
    """A file dependency whose executable bit changed and whose bytes did not is modified, with
    its two equal hashes, as the RPC's ``DepChange`` carries them."""
    old: dict[ArtifactIdentity, HashInfo] = {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False)}
    new: dict[ArtifactIdentity, HashInfo] = {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=True)}

    assert lock_record.input_changes(old, new) == [
        DepChange(
            identity=_FILE_DEP,
            old_hash=_DEP_HASH,
            new_hash=_DEP_HASH,
            change_type=ChangeType.MODIFIED,
        )
    ]


class _ReasonRow(NamedTuple):
    """One row of the reason order for a lock: its lock file (None: the stage never ran), what
    the stage has now, the decision's changed, reason and recovery, and the dependencies whose
    bytes are the ones the lock records, which no explanation may name as changed."""

    lock: dict[str, object] | None
    dep_hashes: dict[ArtifactIdentity, HashInfo]
    expected: tuple[bool, str, Recovery | None]
    fingerprint: dict[str, str] = _MANIFEST
    params: dict[str, Any] = _PARAMS
    out_paths: tuple[ArtifactIdentity, ...] = (_OUTPUT,)
    force: bool = False
    unavailable_reads: UnavailableReads | None = None
    same_bytes: frozenset[ArtifactIdentity] = frozenset()


# A lock Pivot 0.14.0 wrote for a stage with no dependency and one single-file output, and the
# lock of the same stage with bits
_NO_BITS_LOCK = _helper_lock_file([], [_FILE_OUT_ENTRY])
_BITS_LOCK = _helper_lock_file([], [{**_FILE_OUT_ENTRY, "isexec": False}])

_REASON_ROWS = [
    pytest.param(
        _ReasonRow(_NO_BITS_LOCK, {}, (True, "forced", None), force=True),
        id="without-bits-forced",
    ),
    pytest.param(_ReasonRow(None, {}, (True, "No previous run", None)), id="no-lock"),
    pytest.param(
        _ReasonRow(
            _NO_BITS_LOCK,
            {},
            (True, "Code changed", None),
            fingerprint={"self:stage": "fedcba9876543210"},
        ),
        id="without-bits-code-changed",
    ),
    pytest.param(
        _ReasonRow(
            _helper_lock_file([], [_FILE_OUT_ENTRY], manifest={**_MANIFEST, _EDITED_MARK: ""}),
            {},
            (True, "Previous run imported modules edited after pivot loaded them: helpers", None),
        ),
        id="without-bits-rerun-mark",
    ),
    pytest.param(
        _ReasonRow(_NO_BITS_LOCK, {}, (True, "Params changed", None), params={"n": 2}),
        id="without-bits-params-changed",
    ),
    pytest.param(
        _ReasonRow(
            _helper_listed_lock_file([_DIRECTORY_DEP_ENTRY], [_FILE_OUT_ENTRY]),
            {_DIRECTORY_DEP: DirHash(hash=_OTHER_HASH, size=3, nfiles=1)},
            (True, "Input dependencies changed", None),
        ),
        id="without-bits-dependency-bytes-changed",
    ),
    pytest.param(
        _ReasonRow(
            _NO_BITS_LOCK,
            {},
            (True, "Output paths changed", None),
            out_paths=(_id(_STAGE, "renamed"),),
        ),
        id="without-bits-output-paths-changed",
    ),
    pytest.param(
        _ReasonRow(
            _NO_BITS_LOCK,
            {},
            (True, _UNSEEN["reason"], Recovery.PULL_READS),
            unavailable_reads=_UNSEEN,
        ),
        id="without-bits-reads-unavailable",
    ),
    pytest.param(
        _ReasonRow(_NO_BITS_LOCK, {}, (True, _NO_BITS_REASON, None)),
        id="without-bits-nothing-else",
    ),
    pytest.param(_ReasonRow(_BITS_LOCK, {}, (False, "", None)), id="with-bits-nothing-else"),
    pytest.param(
        _ReasonRow(
            _helper_lock_file(
                [{**_FILE_DEP_ENTRY, "isexec": False}], [{**_FILE_OUT_ENTRY, "isexec": False}]
            ),
            {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=True)},
            (True, "Input dependencies changed", None),
        ),
        id="with-bits-owner-bit-changed",
    ),
    # A file dependency whose bit is unknown on one side: the lock's, or the current record's,
    # which explain takes from a producer's lock without bits
    pytest.param(
        _ReasonRow(
            _helper_lock_file([_FILE_DEP_ENTRY], [_FILE_OUT_ENTRY]),
            {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=True)},
            (True, _NO_BITS_REASON, None),
            same_bytes=frozenset({_FILE_DEP}),
        ),
        id="file-dependency-locked-bit-unknown-now-executable",
    ),
    pytest.param(
        _ReasonRow(
            _helper_lock_file([_FILE_DEP_ENTRY], [_FILE_OUT_ENTRY]),
            {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False)},
            (True, _NO_BITS_REASON, None),
            same_bytes=frozenset({_FILE_DEP}),
        ),
        id="file-dependency-locked-bit-unknown-now-not-executable",
    ),
    pytest.param(
        _ReasonRow(
            _helper_lock_file([_FILE_DEP_ENTRY], [_FILE_OUT_ENTRY]),
            {_FILE_DEP: FileHash(hash=_OTHER_HASH, isexec=False)},
            (True, "Input dependencies changed", None),
        ),
        id="file-dependency-locked-bit-unknown-bytes-changed",
    ),
    pytest.param(
        _ReasonRow(
            _helper_lock_file(
                [{**_FILE_DEP_ENTRY, "isexec": True}], [{**_FILE_OUT_ENTRY, "isexec": False}]
            ),
            {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=None)},
            (False, "", None),
            same_bytes=frozenset({_FILE_DEP}),
        ),
        id="file-dependency-current-bit-unknown-locked-executable",
    ),
    pytest.param(
        _ReasonRow(
            _helper_lock_file(
                [{**_FILE_DEP_ENTRY, "isexec": False}], [{**_FILE_OUT_ENTRY, "isexec": False}]
            ),
            {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=None)},
            (False, "", None),
            same_bytes=frozenset({_FILE_DEP}),
        ),
        id="file-dependency-current-bit-unknown-locked-not-executable",
    ),
]


@pytest.mark.parametrize("row", _REASON_ROWS)
def test_check_stage_reason_for_a_lock_without_bits(
    tmp_path: pathlib.Path, row: _ReasonRow
) -> None:
    """A lock Pivot 0.14.0 wrote (its single files recorded with no executable bit), against
    each row of the order ``check_stage`` keeps, with nothing else differing. A reason the stage
    has without the bits wins: ``--force``, no previous run, code or a rerun mark, params, a
    dependency's bytes, output paths and objects its run read that are unavailable. The lock's
    own reason applies only when none does. A lock with bits is unchanged unless something
    changed, an owner bit included. A file dependency whose bit is unknown on either side
    compares by its bytes alone: the same bytes are no dependency change, other bytes are one."""
    lock_data = _helper_read_lock(tmp_path, row.lock)

    decision = skip.check_stage(
        lock_data,
        row.fingerprint,
        row.params,
        row.dep_hashes,
        list(row.out_paths),
        force=row.force,
        unavailable_reads=row.unavailable_reads,
    )

    assert (decision["changed"], decision["reason"], decision.get("recovery")) == row.expected
    changed = {change["identity"] for change in decision.get("dep_changes", [])}
    assert not changed & row.same_bytes, decision


# =============================================================================
# skip.decide: one test per step of the order it takes
# =============================================================================
#
# Each test hands `decide` an in-memory observer (`_Observer`): every method returns what the
# test planned and notes its call, so the test sees which reads the decision made, with what,
# and in what order.

_DEP_B = _id("p/b")
# Params the lock records that differ from the stage's (`_PARAMS`): no lock matches
_CHANGED_PARAMS: dict[str, Any] = {"n": 2}
_MARK_NOW = "Current fingerprint uses modules edited after pivot loaded them: helpers"
_MARK_LOCKED = "Previous run imported modules edited after pivot loaded them: helpers"
_RESTART = "an older pivot rewrote .pivot/stages/p/stage.lock after this pivot wrote it"
_USED = "table.yaml changed; the result used it, and the stage does not declare it"
_ROW_READS = ("local_row", "remote_row")


class _Params(stage_def.StageParams):
    n: int = 1


def _ref(identity: ArtifactIdentity, tag: ArtifactTag = ArtifactTag.DATA) -> ArtifactRef:
    return ArtifactRef(identity=identity, format=loaders.Text(), python_type=str, tag=tag)


_DEP_REF = _ref(_FILE_DEP)
_DEP_B_REF = _ref(_DEP_B)
_OUT_REF = _ref(_OUTPUT)
_METRIC_REF = _ref(_OUTPUT, ArtifactTag.METRIC)
# `p/a` hashed as the lock records it
_HASHES = explain_mod.DependencyHashes({_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False)}, [], [])
# Every output matches its locked hash
_OUTPUTS_MATCH = stage_files.OutputRestoreResult(
    available=True, outputs_restored=False, unavailable=[], empty_dirs_unrecorded=[], to_restore=[]
)
# The output neither matches its locked hash nor can be restored from the cache
_OUTPUTS_LOST = stage_files.OutputRestoreResult(
    available=False,
    outputs_restored=False,
    unavailable=[_OUT_REF],
    empty_dirs_unrecorded=[],
    to_restore=[],
)
_LINK_ERROR = exceptions.UnreadableLinkError("data/p/stage/link", "Permission denied")
_MISS_OBJECT = run_cache.RowMiss("object_missing", "the object 0123456789abcdef is missing")
_MISS_UNREACHABLE = run_cache.RowMiss("unreachable", "connection refused")


def _helper_last_lock(
    *,
    code_manifest: dict[str, str] = _MANIFEST,
    params: dict[str, Any] = _PARAMS,
    dep_hashes: dict[ArtifactIdentity, HashInfo] | None = None,
) -> LockData:
    """``p/stage``'s lock: by default the one its last run wrote, which nothing changed since."""
    return LockData(
        code_manifest=dict(code_manifest),
        params=dict(params),
        dep_hashes={_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False)}
        if dep_hashes is None
        else dep_hashes,
        output_hashes={_OUTPUT: FileHash(hash=_OUTPUT_HASH, isexec=False)},
    )


def _helper_stage(
    *,
    fingerprint: dict[str, str] = _MANIFEST,
    overrides: parameters.ParamsOverrides | None = None,
    deps: dict[str, ArtifactRef] | None = None,
    outs: tuple[ArtifactRef, ...] = (_OUT_REF,),
    incremental: bool = False,
    unsafe_fingerprint: bool = False,
) -> skip.DecisionStage:
    """``p/stage`` as ``decide`` takes it: by default one file dependency (``p/a``), one file
    output, and params whose effective values are ``_PARAMS``."""
    return skip.DecisionStage(
        name=_STAGE,
        fingerprint=dict(fingerprint),
        params_instance=_Params(),
        overrides=overrides,
        deps={"a": _DEP_REF} if deps is None else deps,
        outs=list(outs),
        incremental=incremental,
        unsafe_fingerprint=unsafe_fingerprint,
        instance_of=None,
    )


# The run key of ``_helper_stage()`` with its dependency at ``_HASHES``: the SHA-256 of its
# fingerprint without rerun marks, its params (``_PARAMS``), its dependency and its output
_RUN_KEY = "52486ad5522fa6c5778e12edf167878108547624a0d112bb732c35a7075e002a"
# The same stage with a metric output in place of its data output
_METRIC_RUN_KEY = "bda05f834265655f08ddfb5e2294ff93ba7d090d6b6be398fae2794748ea097a"
# The same stage with no dependency
_NO_DEPS_RUN_KEY = "d0f7caab50755d23ca753bc088c93b25a31c15be5bf7c9a5cf6346c777e5ad5a"


def _helper_row_entry() -> run_history.RunCacheEntry:
    """A run-cache row's entry that restores ``p/stage``'s output to ``_OTHER_HASH``."""
    return run_history.RunCacheEntry(
        run_id="20260101_000000_0000000a",
        output_hashes=[run_history.OutputHashEntry(path=_STAGE, hash=_OTHER_HASH, isexec=False)],
    )


def _helper_row(source: Literal["local", "remote"], hit: run_cache.RowHit | None) -> skip.RowFound:
    """The row of ``_helper_row_entry`` as an observer finds it, with the lock its restore
    writes."""
    restored = _helper_last_lock()
    restored["output_hashes"] = {_OUTPUT: FileHash(hash=_OTHER_HASH, isexec=False)}
    return skip.RowFound(
        source=source,
        entry=_helper_row_entry(),
        output_hashes={_STAGE: FileHash(hash=_OTHER_HASH, isexec=False)},
        reads=[],
        lock_data=restored,
        file_hash_entries=[],
        hit=hit,
        fetched=[],
    )


def _helper_local_row() -> skip.RowFound | None:
    """The stage's local run-cache row."""
    return _helper_row("local", None)


def _helper_no_row() -> skip.RowFound | None:
    """No local run-cache row."""
    return None


def _helper_unusable_row() -> skip.RowFound | skip.LocalRow | None:
    """A local run-cache row filed at the stage's key that cannot restore it."""
    return skip.LocalRow.UNUSABLE


def _helper_remote_row(run_key: str) -> skip.RowFound:
    """The remote's run-cache row at ``run_key``, every object it names on the remote."""
    return _helper_row("remote", run_cache.RowHit(run_key, _helper_row_entry(), [_OTHER_HASH]))


def _helper_read_remote(
    asked: list[str], stage: skip.DecisionStage, run_key: str
) -> tuple[run_cache.RowHit, list[str]]:
    """A remote that holds ``_helper_remote_row``'s row at every run key, every object it names
    on the remote; notes each key it is asked."""
    asked.append(run_key)
    return run_cache.RowHit(run_key, _helper_row_entry(), [_OTHER_HASH]), []


def _helper_file_no_row(db: state.StateDB, input_hash: str, on_disk: HashInfo) -> None:
    """File no local run-cache row."""


def _helper_file_unusable_row(db: state.StateDB, input_hash: str, on_disk: HashInfo) -> None:
    """File at ``input_hash`` the row of ``_helper_row_entry``, whose output object neither the
    workspace (which holds ``on_disk``) nor the cache holds."""
    db.apply_deferred_writes(
        _STAGE, DeferredWrites(run_cache_input_hash=input_hash, run_cache_entry=_helper_row_entry())
    )


def _helper_file_usable_row(db: state.StateDB, input_hash: str, on_disk: HashInfo) -> None:
    """File at ``input_hash`` a row whose output is ``on_disk``, the output the workspace holds."""
    db.apply_deferred_writes(
        _STAGE,
        DeferredWrites(
            run_cache_input_hash=input_hash,
            run_cache_entry=run_history.RunCacheEntry(
                run_id="20260101_000000_0000000b",
                output_hashes=[run_history.output_hash_to_entry(_STAGE, on_disk)],
            ),
        ),
    )


@dataclasses.dataclass
class _Observer:
    """An in-memory ``skip.Observer``: each method returns what the test planned and notes its
    call in ``calls``, with the argument that says what it was asked (None when nothing does)."""

    hashes: explain_mod.DependencyHashes
    refusal: str | None = None
    reads: UnavailableReads | None = None
    restoration: stage_files.OutputRestoreResult = _OUTPUTS_MATCH
    link_error: exceptions.UnreadableLinkError | None = None
    undeclared: UndeclaredAnswer = UndeclaredAnswer()
    local: skip.RowFound | skip.LocalRow | None = None
    remote: skip.RowFound | run_cache.RowMiss | None = None
    calls: list[tuple[str, object]] = dataclasses.field(default_factory=list[tuple[str, object]])

    def dependency_hashes(
        self, stage: skip.DecisionStage, lock_data: LockData | None, *, waiting: bool
    ) -> explain_mod.DependencyHashes:
        self.calls.append(("dependency_hashes", waiting))
        return self.hashes

    def restart_refusal(
        self, name: str, outs: Sequence[ArtifactRef], lock_data: LockData
    ) -> str | None:
        self.calls.append(("restart_refusal", None))
        return self.refusal

    def unavailable_reads(self, lock_data: LockData) -> UnavailableReads | None:
        self.calls.append(("unavailable_reads", None))
        return self.reads

    def outputs(
        self, stage: skip.DecisionStage, lock_data: LockData
    ) -> stage_files.OutputRestoreResult:
        self.calls.append(("outputs", None))
        if self.link_error is not None:
            raise self.link_error
        return self.restoration

    def undeclared_change(self, name: str, run_key: str, lock_data: LockData) -> UndeclaredAnswer:
        self.calls.append(("undeclared_change", run_key))
        return self.undeclared

    def unavailable_outputs_reason(self, unavailable: list[ArtifactRef]) -> str:
        self.calls.append(("unavailable_outputs_reason", [ref.identity for ref in unavailable]))
        return explain_mod.OUTPUTS_MISSING_REASON

    def local_row(
        self,
        stage: skip.DecisionStage,
        input_hash: str,
        *,
        params: dict[str, Any],
        hashes: dict[ArtifactIdentity, HashInfo],
    ) -> skip.RowFound | skip.LocalRow | None:
        self.calls.append(("local_row", input_hash))
        return self.local

    def remote_row(
        self,
        stage: skip.DecisionStage,
        run_key: str,
        *,
        params: dict[str, Any],
        hashes: dict[ArtifactIdentity, HashInfo],
    ) -> skip.RowFound | run_cache.RowMiss | None:
        self.calls.append(("remote_row", run_key))
        return self.remote


def _helper_decided(decision: skip.Decision) -> tuple[str, str, str | None, str | None, list[str]]:
    """The outcome, reason, source, run key and waits_on of ``decision``, once its explanation
    is checked to carry the same outcome, run key and waits_on."""
    explanation = decision.explanation
    assert "outcome" in explanation, explanation
    assert "run_key" in explanation, explanation
    assert "waits_on" in explanation, explanation
    assert (explanation["outcome"], explanation["run_key"], explanation["waits_on"]) == (
        decision.outcome,
        decision.run_key,
        decision.waits_on,
    ), explanation
    return decision.outcome, decision.reason, decision.source, decision.run_key, decision.waits_on


def _helper_rows_read(observer: _Observer) -> list[tuple[str, object]]:
    """Each run-cache row read the decision made, local or remote, in order."""
    return [call for call in observer.calls if call[0] in _ROW_READS]


def test_decide_invalid_params_is_cannot_run_before_any_read() -> None:
    """Step 1: params.yaml values that do not validate decide the stage before the observer
    reads anything, with the text an explanation gives today and no run key."""
    overrides: parameters.ParamsOverrides = {_STAGE: {"n": "many"}}
    stage = _helper_stage(overrides=overrides)
    observer = _Observer(_HASHES)

    decision = skip.decide(stage, _helper_last_lock(), observer, force=False)

    with pytest.raises(pydantic.ValidationError) as invalid:
        parameters.get_effective_params(_Params(), _STAGE, overrides)
    described = parameters.describe_validation_error(_Params, invalid.value)
    assert _helper_decided(decision) == (
        "cannot_run",
        f"Invalid params.yaml:\n{described}",
        None,
        None,
        [],
    )
    assert decision.params is None
    assert observer.calls == []


@pytest.mark.parametrize(
    ("lock_data", "hashes", "reason"),
    [
        pytest.param(
            None,
            explain_mod.DependencyHashes(
                {_DEP_B: FileHash(hash=_DEP_HASH, isexec=False)}, ["p/a"], []
            ),
            "Missing deps: p/a",
            id="no-lock",
        ),
        pytest.param(
            _helper_last_lock(code_manifest={"self:stage": _OTHER_HASH}, params=_CHANGED_PARAMS),
            explain_mod.DependencyHashes({}, ["p/a"], ["p/b (Permission denied)"]),
            "Code changed; Params changed; Missing deps: p/a; Unreadable deps: p/b (Permission "
            + "denied)",
            id="lock-shows-code-and-params",
        ),
    ],
)
def test_decide_missing_dependency_is_cannot_run(
    lock_data: LockData | None, hashes: explain_mod.DependencyHashes, reason: str
) -> None:
    """Step 2: a dependency that is missing or cannot be read decides the stage, named as an
    explanation names it today, after the code and params changes the lock shows. No run key
    is computed and nothing else is read: no restart proof, no output, no run-cache row."""
    stage = _helper_stage(deps={"a": _DEP_REF, "b": _DEP_B_REF})
    observer = _Observer(hashes)

    decision = skip.decide(stage, lock_data, observer, force=False)

    assert _helper_decided(decision) == ("cannot_run", reason, None, None, [])
    assert observer.calls == [("dependency_hashes", False)]


@pytest.mark.parametrize(
    ("force", "outcome", "reason", "asked"),
    [
        pytest.param(False, "cannot_run", f"Refused: {_RESTART}", True, id="refused"),
        pytest.param(True, "run", "forced", False, id="forced"),
    ],
)
def test_decide_restart_proof_is_cannot_run_unless_forced(
    force: bool, outcome: str, reason: str, asked: bool
) -> None:
    """Step 4: unless forced, a lock whose restart proof says an older pivot rewrote it refuses
    the stage, with the stage's run key. Forced, the proof is not asked for and the stage runs.
    No run-cache row is read either way, though one would restore the stage."""
    stage = _helper_stage()
    key = _RUN_KEY
    observer = _Observer(
        _HASHES, refusal=_RESTART, local=_helper_local_row(), remote=_helper_remote_row(key)
    )

    decision = skip.decide(stage, _helper_last_lock(), observer, force=force)

    assert _helper_decided(decision) == (outcome, reason, None, key, [])
    assert (("restart_refusal", None) in observer.calls) is asked
    assert _helper_rows_read(observer) == []


def test_decide_waits_keeps_the_lock_diffs_and_no_key() -> None:
    """Step 5: a stage whose producers ``p/a`` and ``p/b`` will run waits on them, with no run
    key: its dependencies take the producers' lock hashes, and its explanation keeps the diffs
    against its own lock (``p/a`` reran since) and names the producers, with no recovery. No
    output is checked and no run-cache row is read."""
    stage = _helper_stage(deps={"a": _DEP_REF, "b": _DEP_B_REF})
    lock_data = _helper_last_lock(
        dep_hashes={
            _FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False),
            _DEP_B: FileHash(hash=_DEP_HASH, isexec=False),
        }
    )
    producers_locks = explain_mod.DependencyHashes(
        {
            _FILE_DEP: FileHash(hash=_OTHER_HASH, isexec=False),
            _DEP_B: FileHash(hash=_DEP_HASH, isexec=False),
        },
        [],
        [],
    )
    observer = _Observer(producers_locks, local=_helper_local_row())

    decision = skip.decide(stage, lock_data, observer, force=False, waits_on=("p/a", "p/b"))

    explanation = decision.explanation
    assert _helper_decided(decision) == (
        "waits",
        "Upstream stale (p/a, p/b)",
        None,
        None,
        ["p/a", "p/b"],
    )
    assert (
        explanation["code_changes"],
        explanation["param_changes"],
        explanation["dep_changes"],
        explanation["upstream_stale"],
    ) == (
        [],
        [],
        [
            DepChange(
                identity=_FILE_DEP,
                old_hash=_DEP_HASH,
                new_hash=_OTHER_HASH,
                change_type=ChangeType.MODIFIED,
            )
        ],
        ["p/a", "p/b"],
    )
    assert "recovery" not in explanation, explanation
    assert observer.calls[0] == ("dependency_hashes", True)
    assert [name for name, _ in observer.calls if name in ("outputs", *_ROW_READS)] == []


@pytest.mark.parametrize(
    ("recovering", "recovery"),
    [
        pytest.param((), None, id="neither-producer"),
        pytest.param(("p/b",), None, id="one-producer"),
        pytest.param(("p/a", "p/b"), Recovery.UPSTREAM, id="both-producers"),
    ],
)
def test_decide_a_waiting_stage_recovers_only_with_every_producer_it_waits_on(
    recovering: tuple[str, ...], recovery: Recovery | None
) -> None:
    """Step 5: a stage that waits on ``p/a`` and ``p/b``, whose lock matches their locks and
    whose output is in place, comes up to date through their recovery alone
    (``Recovery.UPSTREAM``), but only where each producer it waits on comes up to date without
    running (``recovering``)."""
    stage = _helper_stage(deps={"a": _DEP_REF, "b": _DEP_B_REF})
    locked: dict[ArtifactIdentity, HashInfo] = {
        _FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False),
        _DEP_B: FileHash(hash=_DEP_HASH, isexec=False),
    }
    observer = _Observer(explain_mod.DependencyHashes(dict(locked), [], []))

    decision = skip.decide(
        stage,
        _helper_last_lock(dep_hashes=locked),
        observer,
        force=False,
        waits_on=("p/a", "p/b"),
        recovering=recovering,
    )

    explanation = decision.explanation
    assert (decision.outcome, decision.run_key, decision.waits_on) == (
        "waits",
        None,
        ["p/a", "p/b"],
    )
    assert (explanation["recovery"] if "recovery" in explanation else None) == recovery


@pytest.mark.parametrize("outputs", [_OUTPUTS_MATCH, _OUTPUTS_LOST], ids=["in-place", "lost"])
def test_decide_an_undeclared_change_runs_a_stage_whose_lock_matches(
    outputs: stage_files.OutputRestoreResult,
) -> None:
    """Step 6: a matching lock whose result used something undeclared that changed since does not
    hold, its outputs in place or not: the stage runs with the observer's reason and its run key,
    no recovery is promised and no run-cache row is read, though one would restore the stage."""
    observer = _Observer(
        _HASHES,
        restoration=outputs,
        undeclared=UndeclaredAnswer(_USED),
        local=_helper_local_row(),
        remote=None,
    )

    decision = skip.decide(_helper_stage(), _helper_last_lock(), observer, force=False)

    assert _helper_decided(decision) == ("run", _USED, None, _RUN_KEY, [])
    assert ("undeclared_change", _RUN_KEY) in observer.calls
    assert "recovery" not in decision.explanation
    assert _helper_rows_read(observer) == []


def test_decide_an_undeclared_change_rejects_a_stored_run() -> None:
    """Step 8: a run-cache row whose result used something undeclared that changed since restores
    nothing: the stage runs with the observer's reason."""
    observer = _Observer(_HASHES, undeclared=UndeclaredAnswer(_USED), local=_helper_local_row())
    lock_data = _helper_last_lock(params=_CHANGED_PARAMS)

    decision = skip.decide(_helper_stage(), lock_data, observer, force=False)

    assert _helper_decided(decision) == ("run", _USED, None, _RUN_KEY, [])
    assert decision.row is None


@pytest.mark.parametrize(
    ("observed", "params", "outcome", "said"),
    [
        pytest.param({}, _PARAMS, "skip", "kept", id="skip"),
        pytest.param(
            {"restoration": _OUTPUTS_MATCH._replace(to_restore=[_OUT_REF])},
            _PARAMS,
            "restore",
            skip.RESTORE_REASON,
            id="restore",
        ),
        pytest.param(
            {"local": _helper_local_row()},
            _CHANGED_PARAMS,
            "run_cache",
            skip.LOCAL_RUN_CACHE_REASON,
            id="run-cache",
        ),
    ],
)
def test_decide_keeps_a_result_of_which_not_all_is_known_and_says_so(
    observed: dict[str, Any], params: dict[str, Any], outcome: str, said: str
) -> None:
    """Steps 6 and 8: that nobody knows whether something else changed decides nothing. Each
    outcome that keeps a result says it, and none of them calls the stage unchanged."""
    answer = UndeclaredAnswer(unknown=("nobody watched tool", "it took all variables"))
    observer = _Observer(_HASHES, undeclared=answer, **observed)
    lock_data = _helper_last_lock(params=params)

    decision = skip.decide(_helper_stage(), lock_data, observer, force=False)

    reason = f"{said}; {skip.NOT_KNOWN}: nobody watched tool; it took all variables"
    assert (decision.outcome, decision.reason) == (outcome, reason)
    assert decision.explanation["reason"] == reason
    assert "unknown" in decision.explanation
    assert decision.explanation["unknown"] == list(answer.unknown)


_EXCUSED = "BUILD_ID changed; excused in the settings: only names the build"
_AT_IMPORT = "the environment variable SEED: only the import of seeds used it"


@pytest.mark.parametrize(
    ("observed", "params", "changed", "outcome", "reason"),
    [
        pytest.param({}, _PARAMS, None, "skip", skip.UNCHANGED_REASON, id="skip"),
        pytest.param(
            {"restoration": _OUTPUTS_MATCH._replace(to_restore=[_OUT_REF])},
            _PARAMS,
            None,
            "restore",
            skip.RESTORE_REASON,
            id="restore",
        ),
        pytest.param(
            {"local": _helper_local_row()},
            _CHANGED_PARAMS,
            None,
            "run_cache",
            skip.LOCAL_RUN_CACHE_REASON,
            id="run-cache",
        ),
        pytest.param(
            {"restoration": _OUTPUTS_LOST},
            _PARAMS,
            None,
            "run",
            explain_mod.OUTPUTS_MISSING_REASON,
            id="only-a-pull-brings-it-back",
        ),
        pytest.param({}, _PARAMS, _USED, "run", _USED, id="something-else-changed"),
        pytest.param(
            {"local": _helper_local_row()},
            _CHANGED_PARAMS,
            _USED,
            "run",
            _USED,
            id="something-else-changed-that-a-stored-run-used",
        ),
    ],
)
def test_decide_names_what_is_excused_or_not_counted_and_decides_as_without_it(
    observed: dict[str, Any], params: dict[str, Any], changed: str | None, outcome: str, reason: str
) -> None:
    """Steps 6 to 8: the reason stays what it is, and the explanation names both besides."""
    answer = UndeclaredAnswer(changed, uncounted=(_AT_IMPORT,), excused=(_EXCUSED,))
    observer = _Observer(_HASHES, undeclared=answer, **observed)

    decision = skip.decide(_helper_stage(), _helper_last_lock(params=params), observer, force=False)

    assert (decision.outcome, decision.reason) == (outcome, reason)
    assert decision.explanation.get("uncounted") == [_AT_IMPORT]
    assert decision.explanation.get("excused") == [_EXCUSED]


def test_decide_says_nothing_of_an_excuse_that_it_did_not_need() -> None:
    """The stage runs for another reason, and no result is asked about."""
    observer = _Observer(_HASHES, undeclared=UndeclaredAnswer(excused=(_EXCUSED,)))
    for lock_data, force in ((_helper_last_lock(params=_CHANGED_PARAMS), False), (None, True)):
        decision = skip.decide(_helper_stage(), lock_data, observer, force=force)
        assert decision.outcome == "run"
        assert "excused" not in decision.explanation


def test_decide_a_stage_that_a_pull_brings_back_says_what_is_not_known() -> None:
    """Step 7: `pivot verify --allow-missing` takes the result for current. The reason is why it
    runs where nobody pulls, and that is known."""
    answer = UndeclaredAnswer(unknown=("nobody watched tool",))
    for params, unknown in ((_PARAMS, ["nobody watched tool"]), (_CHANGED_PARAMS, None)):
        observer = _Observer(_HASHES, restoration=_OUTPUTS_LOST, undeclared=answer)
        lock_data = _helper_last_lock(params=params)

        decision = skip.decide(_helper_stage(), lock_data, observer, force=False)

        assert decision.outcome == "run"
        assert skip.NOT_KNOWN not in decision.reason
        assert decision.explanation.get("unknown") == unknown


def test_decide_an_undeclared_change_leaves_a_waiting_stage_no_recovery() -> None:
    """Step 5: a waiting stage whose result used something undeclared that changed since runs once
    its producers are back, so no recovery is promised. It is asked about the result its lock
    records, at the run key that result has."""
    observer = _Observer(_HASHES, undeclared=UndeclaredAnswer(_USED))

    decision = skip.decide(
        _helper_stage(),
        _helper_last_lock(),
        observer,
        force=False,
        waits_on=("p/a",),
        recovering=("p/a",),
    )

    assert (decision.outcome, decision.run_key) == ("waits", None)
    assert "recovery" not in decision.explanation
    assert ("undeclared_change", _RUN_KEY) in observer.calls


@pytest.mark.parametrize(
    ("fingerprint", "reason"),
    [
        pytest.param(_MANIFEST, "forced", id="forced"),
        pytest.param({**_MANIFEST, _EDITED_MARK: ""}, _MARK_NOW, id="current-mark"),
    ],
)
def test_decide_force_is_run_unless_a_current_mark_names_it(
    fingerprint: dict[str, str], reason: str
) -> None:
    """Step 7: a forced stage runs. Its reason is "forced", unless its current fingerprint holds a
    rerun mark, which names why; its run key leaves the mark out. No restart proof is asked for
    and no run-cache row is read, though a local row would restore the stage."""
    stage = _helper_stage(fingerprint=fingerprint)
    observer = _Observer(_HASHES, refusal=_RESTART, local=_helper_local_row())

    decision = skip.decide(stage, _helper_last_lock(), observer, force=True)

    assert _helper_decided(decision) == ("run", reason, None, _RUN_KEY, [])
    assert [name for name, _ in observer.calls if name in ("restart_refusal", *_ROW_READS)] == []


class _Cause(NamedTuple):
    """One cause for which step 8 reads no run-cache row, and the reason the stage then runs
    for: its lock records other params (``_CHANGED_PARAMS``), so no lock matches."""

    reason: str
    fingerprint: dict[str, str] = _MANIFEST
    outs: tuple[ArtifactRef, ...] = (_OUT_REF,)
    incremental: bool = False
    unsafe_fingerprint: bool = False
    lock_manifest: dict[str, str] = _MANIFEST
    run_key: str = _RUN_KEY


@pytest.mark.parametrize(
    "cause",
    [
        pytest.param(_Cause("Params changed", incremental=True), id="incremental"),
        pytest.param(_Cause("Params changed", unsafe_fingerprint=True), id="unsafe-fingerprint"),
        pytest.param(
            _Cause("Params changed", outs=(_METRIC_REF,), run_key=_METRIC_RUN_KEY),
            id="metric-output",
        ),
        pytest.param(
            _Cause(_MARK_NOW, fingerprint={**_MANIFEST, _EDITED_MARK: ""}), id="current-mark"
        ),
        pytest.param(
            _Cause(_MARK_LOCKED, lock_manifest={**_MANIFEST, _EDITED_MARK: ""}), id="locked-mark"
        ),
    ],
)
def test_decide_reads_no_row_for_an_ineligible_stage(cause: _Cause) -> None:
    """Step 8: an incremental output, an unsafe fingerprint, a metric output, a rerun mark on
    the current fingerprint or one on the lock: no run-cache row is read, local or remote,
    though either would restore the stage, and the stage runs for its lock's reason, with its
    run key."""
    stage = _helper_stage(
        fingerprint=cause.fingerprint,
        outs=cause.outs,
        incremental=cause.incremental,
        unsafe_fingerprint=cause.unsafe_fingerprint,
    )
    key = cause.run_key
    observer = _Observer(_HASHES, local=_helper_local_row(), remote=_helper_remote_row(key))
    lock_data = _helper_last_lock(code_manifest=cause.lock_manifest, params=_CHANGED_PARAMS)

    decision = skip.decide(stage, lock_data, observer, force=False)

    assert _helper_decided(decision) == ("run", cause.reason, None, key, [])
    assert _helper_rows_read(observer) == []


@pytest.mark.parametrize(
    "local_row",
    [
        pytest.param(_helper_local_row, id="local-row"),
        pytest.param(_helper_no_row, id="no-local-row"),
        pytest.param(_helper_unusable_row, id="unusable-local-row"),
    ],
)
def test_decide_lost_outputs_run_without_reading_rows(
    local_row: Callable[[], skip.RowFound | skip.LocalRow | None],
) -> None:
    """A matching lock whose outputs are lost runs without consulting either run cache."""
    stage = _helper_stage()
    key = _RUN_KEY
    observer = _Observer(
        _HASHES, restoration=_OUTPUTS_LOST, local=local_row(), remote=_helper_remote_row(key)
    )

    decision = skip.decide(stage, _helper_last_lock(), observer, force=False)

    outcome, reason, source, run_key, waits_on = _helper_decided(decision)
    explanation = decision.explanation
    recovery = explanation["recovery"] if "recovery" in explanation else None
    assert (outcome, reason, source, recovery) == (
        "run",
        explain_mod.OUTPUTS_MISSING_REASON,
        None,
        Recovery.PULL_OUTPUTS,
    )
    assert (run_key, waits_on) == (key, [])
    assert (decision.row, decision.miss) == (None, None)
    assert _helper_rows_read(observer) == []


def test_decide_lost_locked_output_runs_despite_a_usable_persisted_row(
    tmp_path: pathlib.Path,
) -> None:
    """A cached output B at the same input key cannot replace a matching lock's lost output A."""
    workspace = helpers.workspace_store(tmp_path, {})
    files = workspace.cache_dir
    assert files is not None
    state_dir = tmp_path / ".pivot"
    stage = _helper_stage(deps={})
    key = _NO_DEPS_RUN_KEY
    input_hash = run_history.local_run_cache_key(key)
    output = workspace.resolve_display_path(_OUT_REF)
    output.parent.mkdir(parents=True)
    output.write_bytes(b"A\n")

    with state.StateDB(state_dir) as db:
        locked_a = workspace.hash_artifact(_OUT_REF, db, view=disk.DISK, published=None)
        lock_data = _helper_last_lock(dep_hashes={})
        lock_data["output_hashes"] = {_OUTPUT: locked_a}
        lock_data["output_paths"] = stage_files.lock_output_paths(stage.outs, workspace, tmp_path)
        stage_lock = lock.StageLock(_STAGE, lock.get_stages_dir(state_dir))
        stage_lock.write(lock_data)
        locked = lock.StageLock(_STAGE, lock.get_stages_dir(state_dir)).read(foresee=None)
        assert locked == lock_data
        assert locked is not None
        assert (
            run_history.stage_run_key(
                locked["code_manifest"],
                locked["params"],
                stage.deps.values(),
                locked["dep_hashes"],
                stage.outs,
            )
            == key
        )
        assert not skip.check_stage(locked, stage.fingerprint, _PARAMS, {}, [_OUTPUT])["changed"]

        output.unlink()
        output.write_bytes(b"B\n")
        cached_b = cache.save_to_cache(output, files, checkout_mode=cache.CheckoutMode.COPY)
        _helper_file_usable_row(db, input_hash, cached_b)
        output.unlink()
        assert locked_a["hash"] != cached_b["hash"]
        assert not output.exists()
        assert not cache.get_cache_path(files, locked_a["hash"]).exists()
        assert cache.get_cache_path(files, cached_b["hash"]).read_bytes() == b"B\n"

        observer = decision_inputs.Observer(
            workspace,
            db,
            state_dir=state_dir,
            project_root=tmp_path,
            tracked=explain_mod.UNTRACKED,
            published=cache.Published(files),
            view=disk.DISK,
        )
        lost = observer.outputs(stage, locked)
        assert not lost.available
        assert lost.unavailable == [_OUT_REF]
        row = observer.local_row(stage, input_hash, params=dict(_PARAMS), hashes={})
        assert isinstance(row, skip.RowFound)
        assert db.lookup_run_cache(_STAGE, input_hash) == row.entry
        assert row.output_hashes == {_STAGE: cached_b}
        assert row.lock_data["output_hashes"] == {_OUTPUT: cached_b}
        assert (
            run_history.stage_run_key(
                row.lock_data["code_manifest"],
                row.lock_data["params"],
                stage.deps.values(),
                row.lock_data["dep_hashes"],
                stage.outs,
            )
            == key
        )
        without_lock = skip.decide(stage, None, observer, force=False)
        assert _helper_decided(without_lock) == ("run_cache", "local run cache", "local", key, [])
        assert without_lock.row == row

        decision = skip.decide(stage, locked, observer, force=False)

    assert _helper_decided(decision) == ("run", explain_mod.OUTPUTS_MISSING_REASON, None, key, [])
    assert (decision.row, decision.miss, decision.to_restore) == (None, None, [])
    assert "recovery" in decision.explanation
    assert decision.explanation["recovery"] is Recovery.PULL_OUTPUTS


@pytest.mark.parametrize(
    ("to_restore", "outcome", "reason"),
    [
        pytest.param((_OUT_REF,), "restore", "restore outputs from cache", id="restore"),
        pytest.param((), "skip", "unchanged", id="skip"),
    ],
)
def test_decide_restore_and_skip(
    to_restore: tuple[ArtifactRef, ...], outcome: str, reason: str
) -> None:
    """Step 9: the lock matches and every output is usable. An output the cache must rewrite
    makes the stage restore it; with none, the stage is skipped. Both are resolved locally,
    with the stage's run key, and no run-cache row is read."""
    stage = _helper_stage()
    key = _RUN_KEY
    observer = _Observer(
        _HASHES,
        restoration=_OUTPUTS_MATCH._replace(to_restore=list(to_restore)),
        local=_helper_local_row(),
        remote=_helper_remote_row(key),
    )

    decision = skip.decide(stage, _helper_last_lock(), observer, force=False)

    assert _helper_decided(decision) == (outcome, reason, "local", key, [])
    assert [ref.identity for ref in decision.to_restore] == [ref.identity for ref in to_restore]
    assert ("outputs", None) in observer.calls
    assert _helper_rows_read(observer) == []


@pytest.mark.parametrize(
    ("local_row", "source", "reason", "reads"),
    [
        pytest.param(_helper_local_row, "local", "local run cache", ("local_row",), id="local"),
        pytest.param(
            _helper_no_row, "remote", "remote run cache", ("local_row", "remote_row"), id="remote"
        ),
    ],
)
def test_decide_local_row_before_remote_row(
    local_row: Callable[[], skip.RowFound | None],
    source: str,
    reason: str,
    reads: tuple[str, ...],
) -> None:
    """Step 10: no lock matches and the stage may take a row. Its local row, at the local key of
    its run key, restores it when there is one; only without one is the remote's row read, at
    the whole run key. The decision carries the row it takes."""
    stage = _helper_stage()
    key = _RUN_KEY
    observer = _Observer(_HASHES, local=local_row(), remote=_helper_remote_row(key))

    decision = skip.decide(stage, _helper_last_lock(params=_CHANGED_PARAMS), observer, force=False)

    asked = {"local_row": run_history.local_run_cache_key(key), "remote_row": key}
    assert _helper_decided(decision) == ("run_cache", reason, source, key, [])
    assert decision.row is not None, decision
    assert decision.row.source == source
    assert _helper_rows_read(observer) == [(name, asked[name]) for name in reads]


@pytest.mark.parametrize(
    ("file_row", "expected", "remote_reads"),
    [
        pytest.param(
            _helper_file_no_row, ("run_cache", "remote run cache", "remote"), 1, id="no-row"
        ),
        pytest.param(
            _helper_file_unusable_row, ("run", "No previous run", None), 0, id="unusable-row"
        ),
        pytest.param(
            _helper_file_usable_row, ("run_cache", "local run cache", "local"), 0, id="usable-row"
        ),
    ],
)
def test_decide_reads_the_remote_row_only_when_no_local_row_is_filed(
    tmp_path: pathlib.Path,
    file_row: Callable[[state.StateDB, str, HashInfo], None],
    expected: tuple[str, str, str | None],
    remote_reads: int,
) -> None:
    """Step 10 through the workspace observer: no lock, the workspace holds an output, and the
    remote holds a row that would restore the stage. With no local row filed at the stage's key,
    the remote's row is read once and taken. A filed row that can restore the stage is taken
    and the remote is not read. A filed row that cannot (neither the workspace nor the cache
    holds the object it names) runs the stage for its lock's reason, and the remote's row is not
    read in its place."""
    workspace = helpers.workspace_store(tmp_path, {})
    output = workspace.resolve_display_path(_OUT_REF)
    output.parent.mkdir(parents=True)
    output.write_text("written")
    stage = _helper_stage(deps={})
    key = _NO_DEPS_RUN_KEY
    asked = list[str]()
    with state.StateDB(tmp_path / ".pivot") as db:
        file_row(
            db,
            run_history.local_run_cache_key(key),
            workspace.hash_artifact(_OUT_REF, db, view=disk.DISK, published=None),
        )
        observer = decision_inputs.Observer(
            workspace,
            db,
            state_dir=tmp_path / ".pivot",
            project_root=tmp_path,
            tracked=explain_mod.UNTRACKED,
            published=cache.Published(workspace.cache_dir),
            view=disk.DISK,
            remote=functools.partial(_helper_read_remote, asked),
        )

        decision = skip.decide(stage, None, observer, force=False)

    assert (decision.outcome, decision.reason, decision.source, decision.run_key) == (
        *expected,
        key,
    )
    assert decision.miss is None
    assert asked == [key] * remote_reads


@pytest.mark.parametrize(
    ("remote", "reason", "miss"),
    [
        pytest.param(None, "Params changed", None, id="no-row-read"),
        pytest.param(
            run_cache.RowMiss("no_row", "the remote holds no row at this key"),
            "Params changed",
            None,
            id="no-row",
        ),
        pytest.param(
            _MISS_OBJECT,
            f"Params changed; remote run cache: {_MISS_OBJECT.detail}",
            _MISS_OBJECT,
            id="object-missing",
        ),
        pytest.param(
            _MISS_UNREACHABLE,
            f"Params changed; remote run cache: {_MISS_UNREACHABLE.detail}",
            _MISS_UNREACHABLE,
            id="unreachable",
        ),
    ],
)
def test_decide_remote_miss_suffix_and_no_row(
    remote: run_cache.RowMiss | None, reason: str, miss: run_cache.RowMiss | None
) -> None:
    """Step 10: no local row, and the remote's row restores nothing. A read that finds no row
    runs the stage for its lock's reason alone; any other miss runs it with the miss named after
    that reason, and the decision carries the miss, so it is named once."""
    stage = _helper_stage()
    key = _RUN_KEY
    observer = _Observer(_HASHES, remote=remote)

    decision = skip.decide(stage, _helper_last_lock(params=_CHANGED_PARAMS), observer, force=False)

    assert _helper_decided(decision) == ("run", reason, None, key, [])
    assert (decision.row, decision.miss) == (None, miss)


def test_decide_unreadable_link_cannot_run() -> None:
    """Step 9: the lock matches, and an output holds a link the check cannot read. The stage
    cannot run, since a run or a restore would replace the link: the error's message is its
    reason, with its run key, and no run-cache row is read."""
    stage = _helper_stage()
    observer = _Observer(_HASHES, link_error=_LINK_ERROR, local=_helper_local_row())

    decision = skip.decide(stage, _helper_last_lock(), observer, force=False)

    assert _helper_decided(decision) == (
        "cannot_run",
        str(_LINK_ERROR),
        None,
        _RUN_KEY,
        [],
    )
    assert _helper_rows_read(observer) == []


def test_decide_remote_miss_preserves_the_matching_locks_read_recovery() -> None:
    stage = _helper_stage()
    observer = _Observer(
        _HASHES,
        reads=UnavailableReads(reason="Read objects missing", pullable=True),
        remote=_MISS_OBJECT,
    )

    decision = skip.decide(stage, _helper_last_lock(), observer, force=False)

    assert _helper_decided(decision) == (
        "run",
        f"Read objects missing; remote run cache: {_MISS_OBJECT.detail}",
        None,
        _RUN_KEY,
        [],
    )
    assert decision.miss == _MISS_OBJECT
    assert "recovery" in decision.explanation
    assert decision.explanation["recovery"] is Recovery.PULL_READS


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        pytest.param(_NO_BITS_LOCK, ("run", skip.NO_EXECUTABLE_BITS_REASON), id="without-bits"),
        pytest.param(_BITS_LOCK, ("skip", "unchanged"), id="with-bits"),
    ],
)
@pytest.mark.parametrize("with_dep", [False, True], ids=["no-deps", "with-dep"])
def test_decide_declines_a_lock_without_executable_bits(
    tmp_path: pathlib.Path, with_dep: bool, document: dict[str, object], expected: tuple[str, str]
) -> None:
    locked = _helper_read_lock(tmp_path, document)
    assert locked is not None
    locked["params"] = dict(_PARAMS)
    hashes = _HASHES if with_dep else explain_mod.DependencyHashes({}, [], [])
    locked["dep_hashes"] = hashes.hashes
    stage = _helper_stage(deps={"a": _DEP_REF} if with_dep else {})
    decision = skip.decide(stage, locked, _Observer(hashes), force=False)
    assert (decision.outcome, decision.reason) == expected


@pytest.mark.parametrize(
    ("mode", "outcome"),
    [pytest.param(0o744, "run", id="owner-bit"), pytest.param(0o654, "skip", id="group-bit")],
)
def test_decide_declines_an_owner_bit_change_of_a_dependency(
    tmp_path: pathlib.Path, mode: int, outcome: str
) -> None:
    workspace = helpers.workspace_store(tmp_path, {})
    dep = helpers.artifact_ref("skip/produce")
    path = workspace.resolve_display_path(dep)
    path.parent.mkdir(parents=True)
    path.write_text("produced")
    path.chmod(0o644)
    with state.StateDB(tmp_path / ".pivot") as db:
        hashed = workspace.hash_artifact(dep, db, view=disk.DISK, published=None)
        locked = _helper_last_lock(dep_hashes={dep.identity: hashed})
        locked["output_hashes"] = {}
        path.chmod(mode)
        assert cache.hash_file(path, db)[0] == hashed["hash"], "a chmod changes no byte"
        decision = skip.decide(
            _helper_stage(deps={"a": dep}, outs=()),
            locked,
            decision_inputs.Observer(
                workspace,
                db,
                state_dir=tmp_path / ".pivot",
                project_root=tmp_path,
                tracked=explain_mod.UNTRACKED,
                published=cache.Published(workspace.cache_dir),
                view=disk.DISK,
            ),
            force=False,
        )
    assert decision.outcome == outcome
    assert decision.reason == ("unchanged" if outcome == "skip" else "Input dependencies changed")


@pytest.mark.parametrize(
    ("outcome", "source", "will_run"),
    [
        ("run", None, True),
        ("cannot_run", None, True),
        ("waits", None, True),
        ("skip", "local", False),
        ("restore", "local", False),
        ("run_cache", "local", False),
        ("run_cache", "remote", False),
    ],
)
def test_a_step_that_fails_after_a_decision_keeps_its_outcome_and_run_key(
    outcome: DecisionOutcome, source: Literal["local", "remote"] | None, will_run: bool
) -> None:
    """A step that fails after its decision returned keeps that decision's outcome, source and
    run key (``decision_inputs.failed_decision``), its explanation naming them as ``decide``'s
    does, with the error as its reason. Its ``will_run`` stays the outcome's (``skip.will_run``):
    a status view counts the stage stale because its step failed (``failed`` of
    ``status.explanations_to_status``), not because of its outcome."""
    first = RuntimeError("first")
    after = decision_inputs.failed_decision("s", first, None)._replace(
        outcome=outcome, source=source, run_key="0123456789abcdef"
    )
    later = RuntimeError("later")

    failed = decision_inputs.failed_decision("s", later, after)

    reason = decision_inputs.failed_reason(later)
    assert (failed.outcome, failed.source, failed.run_key, failed.reason) == (
        outcome,
        source,
        "0123456789abcdef",
        reason,
    )
    explanation = failed.explanation
    assert "outcome" in explanation, explanation
    assert "run_key" in explanation, explanation
    assert (explanation["outcome"], explanation["run_key"], explanation["reason"]) == (
        outcome,
        "0123456789abcdef",
        reason,
    )
    assert (explanation["source"] if "source" in explanation else None) == source
    assert explanation["will_run"] is will_run is skip.will_run(outcome)
