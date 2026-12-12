"""Tests for skip.check_stage — unified skip detection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import pytest
import yaml

from pivot import skip
from pivot.storage import lock
from pivot.types import (
    ArtifactIdentity,
    ChangeDecision,
    ChangeType,
    DepChange,
    DirHash,
    FileHash,
    HashInfo,
    LockData,
    Recovery,
    UnavailableReads,
)

if TYPE_CHECKING:
    import pathlib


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
# Fast mode: short-circuit behavior
# =============================================================================


def test_fast_code_changed() -> None:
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


def test_fast_params_changed() -> None:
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


def test_fast_deps_changed() -> None:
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


def test_fast_out_paths_changed() -> None:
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


def test_fast_nothing_changed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is False
    assert result["reason"] == ""


def test_fast_force_returns_changed() -> None:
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


# =============================================================================
# Explain mode: exhaustive comparisons
# =============================================================================


def test_explain_returns_all_changes() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "DIFFERENT"},
        params={"lr": 0.99},
        dep_hashes={_id("input"): FileHash(hash="DIFFERENT", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=True,
    )
    assert result["changed"] is True
    assert len(result.get("code_changes", [])) > 0
    assert len(result.get("param_changes", [])) > 0
    assert len(result.get("dep_changes", [])) > 0


def test_explain_nothing_changed() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=True,
    )
    assert result["changed"] is False
    assert result.get("code_changes", []) == []
    assert result.get("param_changes", []) == []
    assert result.get("dep_changes", []) == []


def test_explain_force_with_no_changes() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=True,
        force=True,
    )
    assert result["changed"] is True
    assert "forced" in result["reason"]
    assert result.get("code_changes") == []
    assert result.get("param_changes") == []
    assert result.get("dep_changes") == []


# =============================================================================
# Short-circuit verification: fast mode doesn't populate detail fields
# =============================================================================


def test_fast_mode_no_detail_fields_on_short_circuit() -> None:
    lock_data = _helper_make_lock_data()
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "DIFFERENT"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
    )
    assert result["changed"] is True
    assert result.get("param_changes") is None
    assert result.get("dep_changes") is None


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
        explain=True,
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
        explain=True,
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
        explain=True,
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
        explain=True,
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
        explain=True,
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    assert dep_changes[0]["identity"] == _id("group")


# =============================================================================
# ArtifactIdentity-keyed dep_hashes
# =============================================================================


def test_diff_dep_hashes_identity_keyed() -> None:
    """diff_dep_hashes works with ArtifactIdentity-keyed dicts and returns ArtifactIdentity."""
    old: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): FileHash(hash="aaa", isexec=False),
        _id("features", "emb"): FileHash(hash="bbb", isexec=False),
    }
    new: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): FileHash(hash="aaa_changed", isexec=False),
        _id("features", "emb"): FileHash(hash="bbb", isexec=False),
        _id("extra"): FileHash(hash="ccc", isexec=False),
    }
    changes = skip.diff_dep_hashes(old, new)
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


def test_diff_dep_hashes_orders_keyless_and_keyed_dependencies_of_one_producer() -> None:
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

    changes = skip.diff_dep_hashes(old, new)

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
        explain=True,
    )
    assert result["changed"] is True
    dep_changes = result.get("dep_changes", [])
    assert len(dep_changes) == 1
    assert dep_changes[0]["identity"] == _id("input")


def test_explain_reports_output_paths_change_as_stale() -> None:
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
        explain=True,
    )
    assert result["changed"] is True
    assert result["reason"] == "Output paths changed"


def test_explain_reports_added_and_removed_params() -> None:
    """A param that appears or disappears is a change, not only a param whose value moved."""
    lock_data = _helper_make_lock_data(params={"lr": 0.01, "old_only": 1})
    result = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01, "new_only": 2},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=True,
    )
    assert result["changed"] is True
    assert "param_changes" in result, "explain=True must report param changes"
    changes = {c["key"]: c["change_type"] for c in result["param_changes"]}
    assert changes == {"new_only": "added", "old_only": "removed"}


def test_explain_unchanged_stage_has_empty_reason() -> None:
    """Callers print their own 'unchanged' label only when the reason is empty."""
    result = skip.check_stage(
        lock_data=_helper_make_lock_data(),
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=True,
    )
    assert result["changed"] is False
    assert result["reason"] == ""


# =============================================================================
# Rerun marks (uncovered import, edited source) carried by pivot commit
# =============================================================================

_UNCOVERED_MARK = f"{skip.UNCOVERED_IMPORT_KEY_PREFIX}helpers, helpers.lib"
_EDITED_MARK = f"{skip.EDITED_SOURCE_KEY_PREFIX}helpers"
_UNREADABLE_MARK = f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}helpers"


@pytest.mark.parametrize("mark", [_UNCOVERED_MARK, _EDITED_MARK])
def test_carry_rerun_marks_keeps_marker_when_static_fingerprint_is_unchanged(mark: str) -> None:
    fingerprint = {"self:count": "aa", "module:helpers": ""}

    carried = skip.carry_rerun_marks({**fingerprint, mark: ""}, fingerprint)

    assert carried == {**fingerprint, mark: ""}
    assert skip.rerun_mark_reason(carried) is not None


@pytest.mark.parametrize("mark", [_UNCOVERED_MARK, _EDITED_MARK])
def test_carry_rerun_marks_does_not_carry_the_marks_of_other_static_code(mark: str) -> None:
    """Marks set for other static code describe a run of that code, so they are not carried."""
    previous = {"self:count": "aa", mark: ""}
    fingerprint = {"self:count": "bb"}

    assert skip.carry_rerun_marks(previous, fingerprint) == fingerprint


@pytest.mark.parametrize(
    ("mark", "unseen"),
    [
        pytest.param(_UNCOVERED_MARK, True, id="uncovered-import"),
        pytest.param(_UNREADABLE_MARK, True, id="unreadable-source"),
        pytest.param(_EDITED_MARK, False, id="edited-source"),
    ],
)
def test_unseen_code_mark_reason_names_only_marks_of_code_no_fingerprint_describes(
    mark: str, unseen: bool
) -> None:
    """The "trust me" commit refuses over an `uncovered-import:` or `unreadable-source:` mark of
    other code: no fingerprint describes the code it records. An `edited-source:` mark alone is
    not one."""
    reason = skip.unseen_code_mark_reason({"self:count": "aa", mark: ""})

    assert reason == (skip.rerun_mark_reason({mark: ""}) if unseen else None)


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
    """A lock with either mark never matches its fingerprint, and names why. That the run cache
    never restores it either is ``worker.take_run_cache_row``'s rule
    (``test_worker_skip_tiers.py::test_a_marked_lock_never_restores_from_the_run_cache``)."""
    fingerprint = {"self:count": "aa"}
    lock_data = LockData(
        code_manifest={**fingerprint, mark: ""},
        params={},
        dep_hashes={},
        output_hashes={},
    )

    for explain in (False, True):
        decision = skip.check_stage(lock_data, fingerprint, {}, {}, [], explain=explain)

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


@pytest.mark.parametrize("explain", [False, True])
def test_a_current_lock_whose_read_objects_are_unavailable_is_changed(explain: bool) -> None:
    lock_data = _helper_make_lock_data()

    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=explain,
        unavailable_reads=_UNAVAILABLE,
    )

    assert decision["changed"] is True
    assert decision["reason"] == _UNAVAILABLE["reason"]
    assert "recovery" not in decision, "with no remote to pull from, only a run recovers it"


@pytest.mark.parametrize("explain", [False, True])
def test_read_objects_a_remote_may_hold_are_recovered_by_pull(explain: bool) -> None:
    """The decision says, in a field and not in its reason's text, that `pivot pull` brings the
    stage up to date: `pivot status` suggests it from that field."""
    lock_data = _helper_make_lock_data()

    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "abc123"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=explain,
        unavailable_reads=_UNSEEN,
    )

    assert decision["changed"] is True
    assert decision["reason"] == _UNSEEN["reason"]
    assert "recovery" in decision and decision["recovery"] is Recovery.PULL_READS, decision


@pytest.mark.parametrize("explain", [False, True])
@pytest.mark.parametrize("unavailable", [_UNAVAILABLE, _UNSEEN], ids=["no-remote", "unseen"])
def test_a_code_change_is_named_before_unavailable_read_objects(
    explain: bool, unavailable: UnavailableReads
) -> None:
    lock_data = _helper_make_lock_data()

    decision = skip.check_stage(
        lock_data=lock_data,
        fingerprint={"func:main": "DIFFERENT"},
        params={"lr": 0.01},
        dep_hashes={_id("input"): FileHash(hash="hash_a", isexec=False)},
        out_paths=[_id("stage", "output")],
        explain=explain,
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
    return stage_lock.read()


@pytest.mark.parametrize(
    ("explain", "expected"),
    [
        pytest.param(False, ChangeDecision(changed=True, reason=_NO_BITS_REASON), id="fast"),
        pytest.param(
            True,
            ChangeDecision(
                changed=True,
                reason=_NO_BITS_REASON,
                code_changes=[],
                param_changes=[],
                dep_changes=[],
            ),
            id="explain",
        ),
    ],
)
def test_check_stage_changes_a_lock_without_executable_bits(
    tmp_path: pathlib.Path, explain: bool, expected: ChangeDecision
) -> None:
    """A lock Pivot 0.14.0 wrote records a single file by its hash alone, so it cannot say whether
    that file had its executable bit. Such a lock is changed, with a reason that says so, though
    its code, params and outputs all match: here the lock of a stage with no dependency and one
    single-file output."""
    lock_data = _helper_read_lock(tmp_path, _helper_lock_file([], [_FILE_OUT_ENTRY]))

    decision = skip.check_stage(lock_data, _MANIFEST, _PARAMS, {}, [_OUTPUT], explain=explain)

    assert decision == expected


@pytest.mark.parametrize(
    ("explain", "expected"),
    [
        pytest.param(False, ChangeDecision(changed=False, reason=""), id="fast"),
        pytest.param(
            True,
            ChangeDecision(
                changed=False, reason="", code_changes=[], param_changes=[], dep_changes=[]
            ),
            id="explain",
        ),
    ],
)
def test_check_stage_keeps_a_directory_only_lock_without_bits(
    tmp_path: pathlib.Path, explain: bool, expected: ChangeDecision
) -> None:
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
        explain=explain,
    )

    assert decision == expected


def test_diff_dep_hashes_reports_a_bit_only_change() -> None:
    """A file dependency whose executable bit changed and whose bytes did not is modified, with
    its two equal hashes, as the RPC's ``DepChange`` carries them."""
    old: dict[ArtifactIdentity, HashInfo] = {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=False)}
    new: dict[ArtifactIdentity, HashInfo] = {_FILE_DEP: FileHash(hash=_DEP_HASH, isexec=True)}

    assert skip.diff_dep_hashes(old, new) == [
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


@pytest.mark.parametrize("explain", [False, True], ids=["fast", "explain"])
@pytest.mark.parametrize("row", _REASON_ROWS)
def test_check_stage_reason_for_a_lock_without_bits(
    tmp_path: pathlib.Path, row: _ReasonRow, explain: bool
) -> None:
    """A lock Pivot 0.14.0 wrote (its single files recorded with no executable bit), against
    each row of the order ``check_stage`` keeps, with nothing else differing, on the fast path
    and on the explain path. A reason the stage has without the bits wins: ``--force``, no
    previous run, code or a rerun mark, params, a dependency's bytes, output paths and objects
    its run read that are unavailable. The lock's own reason applies only when none does. A lock
    with bits is unchanged unless something changed, an owner bit included. A file dependency
    whose bit is unknown on either side compares by its bytes alone: the same bytes are no
    dependency change, other bytes are one."""
    lock_data = _helper_read_lock(tmp_path, row.lock)

    decision = skip.check_stage(
        lock_data,
        row.fingerprint,
        row.params,
        row.dep_hashes,
        list(row.out_paths),
        explain=explain,
        force=row.force,
        unavailable_reads=row.unavailable_reads,
    )

    assert (decision["changed"], decision["reason"], decision.get("recovery")) == row.expected
    changed = {change["identity"] for change in decision.get("dep_changes", [])}
    assert not changed & row.same_bytes, decision


@pytest.mark.parametrize(
    ("old", "new", "change_type", "old_hash", "new_hash"),
    [
        pytest.param(
            {},
            {"values:default:pipeline._helper.x": "new"},
            ChangeType.ADDED,
            None,
            "new",
            id="added",
        ),
        pytest.param(
            {"values:default:pipeline._helper.x": "old"},
            {"values:default:pipeline._helper.x": "new"},
            ChangeType.MODIFIED,
            "old",
            "new",
            id="modified",
        ),
        pytest.param(
            {"values:default:pipeline._helper.x": "old"},
            {},
            ChangeType.REMOVED,
            "old",
            None,
            id="removed",
        ),
    ],
)
def test_diff_code_manifests_reports_values_entries(
    old: dict[str, str],
    new: dict[str, str],
    change_type: ChangeType,
    old_hash: str | None,
    new_hash: str | None,
) -> None:
    changes = skip.diff_code_manifests(old, new)

    assert changes == [
        {
            "key": "values:default:pipeline._helper.x",
            "old_hash": old_hash,
            "new_hash": new_hash,
            "change_type": change_type,
        }
    ]


def test_rerun_marks_keep_values_entries() -> None:
    key = "values:default:pipeline._helper.x"
    previous = {"const:pipeline.SCALE": "1", key: "old", _UNREADABLE_MARK: ""}
    current = {"const:pipeline.SCALE": "1", key: "new"}

    assert skip.strip_rerun_marks(previous) == {"const:pipeline.SCALE": "1", key: "old"}
    assert skip.carry_rerun_marks(previous, current) == current
    assert skip.carry_rerun_marks(previous, skip.strip_rerun_marks(previous)) == previous
