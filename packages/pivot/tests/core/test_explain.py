"""Tests for detailed stage change explanations."""

from __future__ import annotations

import functools
import logging
import pathlib
import shutil
import threading
from typing import TYPE_CHECKING, ClassVar, TypedDict

import pydantic
import pygtrie
import pytest

from pivot import (
    StageParams,
    cli,
    compose,
    config,
    decision_inputs,
    exceptions,
    executor,
    explain,
    loaders,
    project,
    run_history,
    skip,
    status,
)
from pivot.engine import start
from pivot.executor import settle
from pivot.storage import cache, listing, lock, stage_files, state, track
from pivot.storage import store as store_mod
from pivot.storage import workspace as workspace_mod
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    DeferredWrites,
    DirHash,
    FileHash,
    FileHashEntry,
    HashInfo,
    LockData,
    OnError,
    Recovery,
    StageExplanation,
)
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing

    from pivot.parameters import ParamsOverrides

# xxhash64 of the bytes each fixture file holds, worked out by hand from the bytes.
_BETA_HASH = "f5ee2990398e98c4"  # b"beta"
_A_CSV_HASH = "c104cf7901c31c75"  # b"a\n1\n"
_B_CSV_HASH = "7700509cbd39f780"  # b"b\n2\n"
# What a run's downloads put into a cache, for a read outside any walk: nothing
_NO_DOWNLOADS = cache.Published(None)


class _UpstreamParams(StageParams):
    value: int = 1


@compose.stage
def _upstream_stage_a(input_file: str, params: _UpstreamParams) -> str:
    return f"{params.value}:{input_file}"


@compose.stage
def _upstream_stage_b(a_output: str) -> str:
    return a_output


def _build_upstream_pipeline(root: pathlib.Path, value: int) -> compose.Pipeline:
    with compose.Pipeline("test", root=root) as pipeline:
        input_file = pipeline.input("input.txt")
        a_output = _upstream_stage_a(
            input_file,  # pyright: ignore[reportArgumentType] - pipeline construction passes an ArtifactHandle
            params=_UpstreamParams(value=value),
        )
        _upstream_stage_b(a_output)
    return pipeline


def _input_ref(name: str) -> ArtifactRef:
    return ArtifactRef(
        identity=ArtifactIdentity(name, None),
        format=loaders.Text(),
        python_type=str,
        tag=ArtifactTag.INPUT,
    )


def _store(tmp_path: pathlib.Path) -> store_mod.WorkspaceStore:
    return store_mod.WorkspaceStore(
        project_root=tmp_path,
        pipeline_name="test",
        input_bindings={"data.csv": "data.csv"},
        cache_dir=tmp_path / ".pivot" / "cache",
    )


def _settled(  # noqa: PLR0913 - the stage's parts beside the run's force
    root: pathlib.Path,
    name: str,
    fingerprint: dict[str, str],
    *,
    deps: dict[str, ArtifactRef] | None = None,
    outs: list[ArtifactRef] | None = None,
    params_instance: pydantic.BaseModel | None = None,
    overrides: ParamsOverrides | None = None,
    force: bool = False,
) -> StageExplanation:
    """The explanation of the decision the run's settle (``settle.settle_stage``) applies to
    stage ``name``, whose code is ``fingerprint``, in ``_store``'s workspace at ``root``, with no
    remote; a stage it sends to run lets its artifact locks go."""
    outs = [] if outs is None else outs
    stage = skip.DecisionStage(
        name=name,
        fingerprint=fingerprint,
        params_instance=params_instance,
        overrides=overrides,
        deps={} if deps is None else deps,
        outs=outs,
        incremental=any(ref.tag is ArtifactTag.INCREMENTAL for ref in outs),
        unsafe_fingerprint=False,
        instance_of=None,
    )
    code = decision_inputs.StageCode(
        manifest=fingerprint,
        effective=fingerprint,
        sources_token="",
        sources=None,
        declared_code_files=(),
        unsafe_fingerprint=False,
        read_submodules=(),
    )
    request = settle.SettleRequest(
        prepare=functools.partial(decision_inputs.Prepared, stage, code),
        run_id="test_run",
        force=force,
        no_commit=True,
        project_root=root,
        state_dir=root / ".pivot",
        store_spec=store_mod.StoreSpec(
            cache_dir=str(root / ".pivot" / "cache"),
            project_root=str(root),
            pipeline_name="test",
            input_bindings={"data.csv": "data.csv"},
            checkout_modes=cache.DEFAULT_CHECKOUT_MODE_ORDER.copy(),
        ),
    )
    settled = settle.settle_stage(
        name, request, root / ".pivot" / "cache", remote=None, remote_unreachable=threading.Event()
    )
    if settled.held is not None:
        settled.held.release()
    return settled.decision.explanation


def _helper_read_data(data: str) -> str:
    return data.upper()


def _helper_make() -> str:
    return "made"


def _read_data(pipeline: compose.Pipeline) -> pathlib.Path:
    """Register test/read_data, which reads the project's data.csv as its input, and write that
    file; its path."""
    data = pipeline.root / "data.csv"
    data.write_text("id,value\n1,10\n")
    helpers.register_test_stage(_helper_read_data, name="read_data", deps={"data": "data.csv"})
    return data


def _walked(
    pipeline: compose.Pipeline, *, force: bool = False, allow_missing: bool = False
) -> dict[str, StageExplanation]:
    """Each stage's explanation from the walk `pivot status` takes (``status.walk_decisions``)."""
    _, walked = status.walk_decisions(
        pipeline, None, None, None, single_stage=False, force=force, allow_missing=allow_missing
    )
    return walked.explanations


def _ran_key(pipeline: compose.Pipeline, stage: str, *, force: bool = False) -> str | None:
    """The run key a run of ``pipeline`` reports for ``stage`` (``executor.run``)."""
    ran = executor.run(pipeline=pipeline, force=force)[stage]
    assert "run_key" in ran, ran
    return ran["run_key"]


def test_get_stage_explanation_with_allow_missing_stale_pvt(
    mock_discovery: compose.Pipeline,
) -> None:
    """Detects staleness when the tracked hash differs from the stage lock."""
    data = _read_data(mock_discovery)
    executor.run(pipeline=mock_discovery)
    data.unlink()
    track.write_pvt_file(
        track.get_pvt_path(data),
        track.PvtData(path="data.csv", hash="2222222222222222", size=100),
    )

    result = _walked(mock_discovery, allow_missing=True)["test/read_data"]

    assert result["will_run"] is True
    assert "dep" in result["reason"].lower() or "input" in result["reason"].lower()


def _write_lock(
    state_dir: pathlib.Path,
    stage_name: str,
    code_manifest: dict[str, str],
    *,
    params: dict[str, object] | None = None,
    dep_hashes: dict[ArtifactIdentity, HashInfo] | None = None,
) -> None:
    lock.StageLock(stage_name, lock.get_stages_dir(state_dir)).write(
        LockData(
            code_manifest=code_manifest,
            params={} if params is None else params,
            dep_hashes={} if dep_hashes is None else dep_hashes,
            output_hashes={},
        )
    )


@pytest.mark.parametrize(
    ("old", "new", "expected_key", "expected_old_hash", "expected_new_hash", "expected_type"),
    [
        pytest.param(
            {"func:helper": "abc123"},
            {"func:helper": "def456"},
            "func:helper",
            "abc123",
            "def456",
            "modified",
            id="modified",
        ),
        pytest.param(
            {},
            {"func:new_helper": "abc123"},
            "func:new_helper",
            None,
            "abc123",
            "added",
            id="added",
        ),
        pytest.param(
            {"func:old_helper": "abc123"},
            {},
            "func:old_helper",
            "abc123",
            None,
            "removed",
            id="removed",
        ),
    ],
)
def test_diff_code_change(
    old: dict[str, str],
    new: dict[str, str],
    expected_key: str,
    expected_old_hash: str | None,
    expected_new_hash: str | None,
    expected_type: str,
) -> None:
    """diff_code_manifests detects added, modified, and removed components."""
    changes = skip.diff_code_manifests(old, new)

    assert len(changes) == 1
    assert changes[0]["key"] == expected_key
    assert changes[0]["old_hash"] == expected_old_hash
    assert changes[0]["new_hash"] == expected_new_hash
    assert changes[0]["change_type"] == expected_type


def test_diff_code_multiple_changes() -> None:
    """Detects multiple simultaneous code changes."""
    old = {"func:a": "hash_a", "func:b": "hash_b"}
    new = {"func:a": "hash_a_new", "func:c": "hash_c"}

    changes = skip.diff_code_manifests(old, new)

    keys = {change["key"]: change for change in changes}
    assert len(keys) == 3
    assert keys["func:a"]["change_type"] == "modified"
    assert keys["func:b"]["change_type"] == "removed"
    assert keys["func:c"]["change_type"] == "added"


def test_diff_code_unchanged() -> None:
    """Returns no changes when a code manifest is unchanged."""
    manifest = {"func:helper": "abc123", "self:stage": "def456"}

    assert skip.diff_code_manifests(manifest, manifest) == []


@pytest.mark.parametrize(
    ("old", "new", "expected_key", "expected_old_value", "expected_new_value", "expected_type"),
    [
        pytest.param(
            {"learning_rate": 0.01},
            {"learning_rate": 0.001},
            "learning_rate",
            0.01,
            0.001,
            "modified",
            id="modified",
        ),
        pytest.param({}, {"batch_size": 32}, "batch_size", None, 32, "added", id="added"),
        pytest.param({"epochs": 10}, {}, "epochs", 10, None, "removed", id="removed"),
    ],
)
def test_diff_params_change(
    old: dict[str, object],
    new: dict[str, object],
    expected_key: str,
    expected_old_value: object,
    expected_new_value: object,
    expected_type: str,
) -> None:
    """diff_params detects added, modified, and removed parameters."""
    changes = skip.diff_params(old, new)

    assert len(changes) == 1
    assert changes[0]["key"] == expected_key
    assert changes[0]["old_value"] == expected_old_value
    assert changes[0]["new_value"] == expected_new_value
    assert changes[0]["change_type"] == expected_type


def test_diff_params_nested_changed() -> None:
    """Detects a changed nested parameter value."""
    changes = skip.diff_params(
        {"model": {"hidden_size": 256}},
        {"model": {"hidden_size": 512}},
    )

    assert len(changes) == 1
    assert changes[0]["key"] == "model"
    assert changes[0]["change_type"] == "modified"


def test_diff_params_unchanged() -> None:
    """Returns no changes when parameters are unchanged."""
    params = {"learning_rate": 0.01, "epochs": 10}

    assert skip.diff_params(params, params) == []


def test_diff_params_treats_nan_as_unchanged() -> None:
    """A recorded NaN is not equal to a fresh NaN in Python; the canonical text is."""
    assert skip.diff_params({"ceiling": float("nan")}, {"ceiling": float("nan")}) == []
    assert skip.params_equal({"c": [float("nan")]}, {"c": [float("nan")]})
    assert not skip.params_equal({"c": float("nan")}, {"c": 1.0})


@pytest.mark.parametrize(
    ("old", "new", "expected_identity", "expected_old_hash", "expected_new_hash", "expected_type"),
    [
        pytest.param(
            {"data.csv": {"hash": "abc123", "isexec": False}},
            {"data.csv": {"hash": "def456", "isexec": False}},
            ArtifactIdentity("data.csv", None),
            "abc123",
            "def456",
            "modified",
            id="modified",
        ),
        pytest.param(
            {},
            {"new_data.csv": {"hash": "abc123", "isexec": False}},
            ArtifactIdentity("new_data.csv", None),
            None,
            "abc123",
            "added",
            id="added",
        ),
        pytest.param(
            {"old_data.csv": {"hash": "abc123", "isexec": False}},
            {},
            ArtifactIdentity("old_data.csv", None),
            "abc123",
            None,
            "removed",
            id="removed",
        ),
    ],
)
def test_diff_deps_change(
    old: dict[str, HashInfo],
    new: dict[str, HashInfo],
    expected_identity: ArtifactIdentity,
    expected_old_hash: str | None,
    expected_new_hash: str | None,
    expected_type: str,
) -> None:
    """diff_dep_hashes detects added, modified, and removed dependencies."""
    old_by_identity = {ArtifactIdentity(path, None): hash_info for path, hash_info in old.items()}
    new_by_identity = {ArtifactIdentity(path, None): hash_info for path, hash_info in new.items()}
    changes = skip.diff_dep_hashes(old_by_identity, new_by_identity)

    assert len(changes) == 1
    assert changes[0]["identity"] == expected_identity
    assert changes[0]["old_hash"] == expected_old_hash
    assert changes[0]["new_hash"] == expected_new_hash
    assert changes[0]["change_type"] == expected_type


def test_diff_deps_directory_compares_listing_hashes() -> None:
    """A directory dependency changes when the hash of its listing changes."""
    identity = ArtifactIdentity("data_dir", None)
    old: dict[ArtifactIdentity, HashInfo] = {identity: DirHash(hash="tree_abc", size=10, nfiles=1)}
    new: dict[ArtifactIdentity, HashInfo] = {identity: DirHash(hash="tree_def", size=10, nfiles=1)}

    changes = skip.diff_dep_hashes(old, new)

    assert len(changes) == 1
    assert changes[0]["identity"] == identity
    assert changes[0]["old_hash"] == "tree_abc"
    assert changes[0]["new_hash"] == "tree_def"


def test_diff_deps_unchanged() -> None:
    """Returns no changes when dependency hashes are unchanged."""
    identity = ArtifactIdentity("data.csv", None)
    dep_hashes: dict[ArtifactIdentity, HashInfo] = {identity: {"hash": "abc123", "isexec": False}}

    assert skip.diff_dep_hashes(dep_hashes, dep_hashes) == []


def test_get_stage_explanation_no_lock(mock_discovery: compose.Pipeline) -> None:
    """Returns 'No previous run' when no lock file exists, at the run key the run reports."""
    helpers.register_test_stage(_helper_make, name="new_stage")

    result = _walked(mock_discovery)["test/new_stage"]

    assert result == StageExplanation(
        stage_name="test/new_stage",
        will_run=True,
        is_forced=False,
        reason="No previous run",
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
        outcome="run",
        run_key=_ran_key(mock_discovery, "test/new_stage"),
        waits_on=[],
    )


def test_get_stage_explanation_unchanged(tmp_path: pathlib.Path) -> None:
    """Returns cached when the stage lock matches current inputs."""
    state_dir = tmp_path / ".pivot"
    manifest = {"self:unchanged_stage": "abc123"}
    _write_lock(state_dir, "unchanged_stage", manifest)

    result = _settled(tmp_path, "unchanged_stage", manifest)

    assert result["will_run"] is False
    assert result["reason"] == "unchanged"
    assert result["code_changes"] == []
    assert result["param_changes"] == []
    assert result["dep_changes"] == []


def test_get_stage_explanation_without_state_db_has_no_side_effects(
    mock_discovery: compose.Pipeline,
) -> None:
    """Does not create state.lmdb when explain falls back to hash comparisons."""
    helpers.register_test_stage(_helper_make, name="unchanged_stage")
    executor.run(pipeline=mock_discovery)
    state_db = mock_discovery.root / ".pivot" / "state.lmdb"
    shutil.rmtree(state_db)

    result = _walked(mock_discovery)["test/unchanged_stage"]

    assert result["will_run"] is False
    assert not state_db.exists()


def _output_ref(producer: str, key: str, tag: ArtifactTag) -> ArtifactRef:
    return ArtifactRef(
        identity=ArtifactIdentity(producer, key),
        format=loaders.YAML(),
        python_type=dict,
        tag=tag,
    )


def _settled_with_outputs(
    tmp_path: pathlib.Path,
    outs: list[ArtifactRef],
    edit: dict[ArtifactRef, str | None],
    *,
    reads: list[str] | None = None,
) -> StageExplanation:
    """Lock `outs` at their current bytes, with `reads` when given, apply `edit` (None deletes),
    and settle the stage (``_settled``)."""
    state_dir = tmp_path / ".pivot"
    store = _store(tmp_path)
    output_hashes = dict[ArtifactIdentity, HashInfo]()
    for ref in outs:
        path = store.resolve_display_path(ref)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("value: 1\n")
        output_hashes[ref.identity] = stage_files.hash_output(
            path, published=_NO_DOWNLOADS, view=workspace_mod.DISK
        )[0]
    manifest = {"self:summarize": "abc123"}
    lock_data = LockData(
        code_manifest=manifest, params={}, dep_hashes={}, output_hashes=output_hashes
    )
    if reads is not None:
        lock_data["reads"] = reads
    lock.StageLock("s", lock.get_stages_dir(state_dir)).write(lock_data)
    for ref, text in edit.items():
        path = store.resolve_display_path(ref)
        if text is None:
            path.unlink()
        else:
            path.write_text(text)

    return _settled(tmp_path, "s", manifest, outs=outs)


def test_get_stage_explanation_edited_metric_is_not_missing_from_cache(
    tmp_path: pathlib.Path,
) -> None:
    """A hand-edited metric is uncached by design, so pull cannot restore it: say what changed."""
    table = _output_ref("s", "table", ArtifactTag.DATA)
    stats = _output_ref("s", "stats", ArtifactTag.METRIC)

    result = _settled_with_outputs(tmp_path, [stats, table], {stats: "value: 999\n"})

    assert result["will_run"] is True
    assert result["reason"] != explain.OUTPUTS_MISSING_REASON
    assert result["reason"] == "Metric output changed: s:stats"
    assert "recovery" not in result, "pull restores no metric"


def test_get_stage_explanation_deleted_metric_is_reported_missing(tmp_path: pathlib.Path) -> None:
    """A deleted metric names the metric, not the cache."""
    stats = _output_ref("s", "stats", ArtifactTag.METRIC)

    result = _settled_with_outputs(tmp_path, [stats], {stats: None})

    assert result["will_run"] is True
    assert result["reason"] == "Metric output missing: s:stats"


def test_get_stage_explanation_missing_cacheable_output_is_recovered_by_pull(
    tmp_path: pathlib.Path,
) -> None:
    table = _output_ref("s", "table", ArtifactTag.DATA)

    result = _settled_with_outputs(tmp_path, [table], {table: None})

    assert result["will_run"] is True
    assert result["reason"] == explain.OUTPUTS_MISSING_REASON
    assert "recovery" in result and result["recovery"] is Recovery.PULL_OUTPUTS, result


def test_get_stage_explanation_missing_cacheable_output_keeps_cache_reason(
    tmp_path: pathlib.Path,
) -> None:
    """A cacheable output pull could restore keeps the cache reason, even beside a metric edit.
    But pull cannot restore the edited metric, so the stage must still run: it has no recovery."""
    table = _output_ref("s", "table", ArtifactTag.DATA)
    stats = _output_ref("s", "stats", ArtifactTag.METRIC)

    result = _settled_with_outputs(tmp_path, [stats, table], {stats: "value: 999\n", table: None})

    assert result["will_run"] is True
    assert result["reason"] == explain.OUTPUTS_MISSING_REASON
    assert "recovery" not in result, result


@pytest.mark.parametrize(
    ("edit", "recovered"),
    [
        pytest.param({}, True, id="reads-only"),
        pytest.param({"table": None}, True, id="with-a-missing-cacheable-output"),
        pytest.param({"stats": "value: 999\n"}, False, id="with-an-edited-metric"),
    ],
)
def test_read_objects_a_remote_may_hold_are_recovered_by_pull_only_beside_pullable_outputs(
    set_project_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: dict[str, str | None],
    recovered: bool,
) -> None:
    """The stage's read object is in neither the cache nor the remote index, and a remote is
    configured, so `pivot pull` may fetch it. That recovers the stage only when pull restores
    every other output it lacks too: an edited metric still makes it run."""
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    (set_project_root / ".pivot" / "config.yaml").write_text(
        "remotes:\n  origin: s3://unreachable/cache\n"
    )
    table = _output_ref("s", "table", ArtifactTag.DATA)
    stats = _output_ref("s", "stats", ArtifactTag.METRIC)
    refs = {"table": table, "stats": stats}

    result = _settled_with_outputs(
        set_project_root,
        [stats, table],
        {refs[key]: text for key, text in edit.items()},
        reads=["0123456789abcdef"],
    )

    assert result["will_run"] is True
    assert "0123456789abcdef" in result["reason"], result
    if recovered:
        assert "recovery" in result and result["recovery"] is Recovery.PULL_READS, result
    else:
        assert "recovery" not in result, result


def test_a_lock_without_bits_whose_outputs_are_unavailable_gives_the_no_bits_reason(
    mock_discovery: compose.Pipeline,
) -> None:
    """A lock Pivot 0.14.0 wrote, which records its output by its hash alone, whose output is in
    neither the workspace nor the cache. Its code, params and outputs match, so the lock's own
    reason decides: the stage runs, at the run key the run reports, which writes the output, and
    `pivot pull` is no recovery."""
    helpers.register_test_stage(_helper_make, name="make")
    executor.run(pipeline=mock_discovery)
    stage_lock = lock.StageLock("test/make", lock.get_stages_dir(mock_discovery.root / ".pivot"))
    locked = stage_lock.read(foresee=None)
    assert locked is not None
    locked["output_hashes"] = {
        identity: FileHash(hash=record["hash"], isexec=None)
        for identity, record in locked["output_hashes"].items()
    }
    stage_lock.write(locked)
    helpers.get_output_path("test/make", pipeline=mock_discovery).unlink()
    for record in locked["output_hashes"].values():
        cache.get_cache_path(config.locate_cache_dir() / "files", record["hash"]).unlink()

    result = _walked(mock_discovery)["test/make"]

    assert result == StageExplanation(
        stage_name="test/make",
        will_run=True,
        is_forced=False,
        reason="Lock written before Pivot recorded executable bits",
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
        outcome="run",
        run_key=_ran_key(mock_discovery, "test/make"),
        waits_on=[],
    )


def test_get_stage_explanation_code_changed(tmp_path: pathlib.Path) -> None:
    """Returns detailed code changes when code differs."""
    state_dir = tmp_path / ".pivot"
    _write_lock(
        state_dir,
        "code_stage",
        {"self:code_stage": "old_hash", "func:helper": "helper_old"},
    )

    result = _settled(
        tmp_path, "code_stage", {"self:code_stage": "new_hash", "func:helper": "helper_old"}
    )

    assert result["will_run"] is True
    assert result["reason"] == "Code changed"
    assert len(result["code_changes"]) == 1
    assert result["code_changes"][0]["key"] == "self:code_stage"
    assert result["code_changes"][0]["change_type"] == "modified"


def test_get_stage_explanation_params_changed(tmp_path: pathlib.Path) -> None:
    """Returns detailed parameter changes when parameters differ."""

    class TrainParams(pydantic.BaseModel):
        learning_rate: float = 0.01

    state_dir = tmp_path / ".pivot"
    _write_lock(
        state_dir,
        "param_stage",
        {"self:param_stage": "abc"},
        params={"learning_rate": 0.01},
    )
    result = _settled(
        tmp_path,
        "param_stage",
        {"self:param_stage": "abc"},
        params_instance=TrainParams(),
        overrides={"param_stage": {"learning_rate": 0.001}},
    )

    assert result["will_run"] is True
    assert result["reason"] == "Params changed"
    assert len(result["param_changes"]) == 1
    assert result["param_changes"][0]["key"] == "learning_rate"
    assert result["param_changes"][0]["old_value"] == 0.01
    assert result["param_changes"][0]["new_value"] == 0.001


def test_get_stage_explanation_deps_changed(tmp_path: pathlib.Path) -> None:
    """Returns detailed dependency changes when an input hash differs."""
    data_path = tmp_path / "data.csv"
    data_path.write_text("id,value\n1,10\n")
    dep = _input_ref("data.csv")
    state_dir = tmp_path / ".pivot"
    _write_lock(
        state_dir,
        "dep_stage",
        {"self:dep_stage": "abc"},
        dep_hashes={dep.identity: {"hash": "0d0d0d0d0d0d0d0d", "isexec": False}},
    )

    result = _settled(tmp_path, "dep_stage", {"self:dep_stage": "abc"}, deps={"input": dep})

    assert result["will_run"] is True
    assert "dep" in result["reason"].lower() or "input" in result["reason"].lower()
    assert len(result["dep_changes"]) == 1
    assert result["dep_changes"][0]["old_hash"] == "0d0d0d0d0d0d0d0d"
    assert result["dep_changes"][0]["change_type"] == "modified"


def test_get_stage_explanation_multiple_changes(tmp_path: pathlib.Path) -> None:
    """Returns all code, parameter, and dependency changes."""

    class Params(pydantic.BaseModel):
        epochs: int = 10

    data_path = tmp_path / "data.csv"
    data_path.write_text("x,y\n1,2\n")
    dep = _input_ref("data.csv")
    state_dir = tmp_path / ".pivot"
    _write_lock(
        state_dir,
        "multi_stage",
        {"self:multi_stage": "old_code"},
        params={"epochs": 5},
        dep_hashes={dep.identity: {"hash": "0000000000000001", "isexec": False}},
    )

    result = _settled(
        tmp_path,
        "multi_stage",
        {"self:multi_stage": "new_code"},
        deps={"input": dep},
        params_instance=Params(),
    )

    assert result["will_run"] is True
    assert len(result["code_changes"]) >= 1
    assert len(result["param_changes"]) >= 1
    assert len(result["dep_changes"]) >= 1


def test_get_stage_explanation_missing_deps(tmp_path: pathlib.Path) -> None:
    """Returns will_run when an input dependency is missing."""
    dep = _input_ref("data.csv")
    state_dir = tmp_path / ".pivot"
    _write_lock(state_dir, "missing_deps_stage", {"self:missing_deps_stage": "abc"})

    result = _settled(
        tmp_path, "missing_deps_stage", {"self:missing_deps_stage": "abc"}, deps={"input": dep}
    )

    assert result["will_run"] is True
    assert "missing" in result["reason"].lower()


def test_get_stage_explanation_invalid_params(tmp_path: pathlib.Path) -> None:
    """Returns will_run with details when parameter overrides are invalid."""

    class StrictParams(pydantic.BaseModel):
        model_config: ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(extra="forbid")
        learning_rate: float = 0.01

    state_dir = tmp_path / ".pivot"
    _write_lock(
        state_dir,
        "stage",
        {"self:stage": "abc"},
        params={"learning_rate": 0.01},
    )

    result = _settled(
        tmp_path,
        "stage",
        {"self:stage": "abc"},
        params_instance=StrictParams(),
        overrides={"stage": {"unknown_field": "value"}},
    )

    assert result["will_run"] is True
    assert "invalid" in result["reason"].lower() or "error" in result["reason"].lower()


def test_get_stage_explanation_invalid_params_does_not_echo_a_secret(
    tmp_path: pathlib.Path,
) -> None:
    class SecretParams(pydantic.BaseModel):
        pin: pydantic.Secret[int] = pydantic.Secret[int](1)

    state_dir = tmp_path / ".pivot"
    _write_lock(state_dir, "stage", {"self:stage": "abc"}, params={"pin": "x"})

    result = _settled(
        tmp_path,
        "stage",
        {"self:stage": "abc"},
        params_instance=SecretParams(),
        overrides={"stage": {"pin": "99x999"}},
    )

    assert result["will_run"] is True
    assert "Invalid params.yaml" in result["reason"]
    assert "pin" in result["reason"]
    assert "99x999" not in result["reason"]


@pytest.mark.parametrize(
    ("stage_name", "create_lock"),
    [
        pytest.param("no_lock_stage", False, id="no_lock"),
        pytest.param("unchanged_stage", True, id="unchanged"),
    ],
)
def test_get_stage_explanation_force_without_changes(
    mock_discovery: compose.Pipeline, stage_name: str, create_lock: bool
) -> None:
    """Force=True reports a forced run when there are no other changes, at the run key the
    forced run reports."""
    helpers.register_test_stage(_helper_make, name=stage_name)
    if create_lock:
        executor.run(pipeline=mock_discovery)

    result = _walked(mock_discovery, force=True)[f"test/{stage_name}"]

    assert result == StageExplanation(
        stage_name=f"test/{stage_name}",
        will_run=True,
        is_forced=True,
        reason="forced",
        code_changes=[],
        param_changes=[],
        dep_changes=[],
        upstream_stale=[],
        outcome="run",
        run_key=_ran_key(mock_discovery, f"test/{stage_name}", force=True),
        waits_on=[],
    )


def test_get_stage_explanation_force_with_code_changes(tmp_path: pathlib.Path) -> None:
    """A forced run retains code diffs but gives the forced outcome's reason."""
    state_dir = tmp_path / ".pivot"
    _write_lock(state_dir, "code_stage", {"self:code_stage": "old_hash"})

    result = _settled(tmp_path, "code_stage", {"self:code_stage": "new_hash"}, force=True)

    assert result["will_run"] is True
    assert result["is_forced"] is True
    assert result["reason"] == "forced"
    assert len(result["code_changes"]) == 1
    assert result["code_changes"][0]["key"] == "self:code_stage"


def test_get_stage_explanation_force_with_missing_deps(tmp_path: pathlib.Path) -> None:
    """Missing dependencies remain the primary explanation for a forced run."""
    dep = _input_ref("data.csv")
    state_dir = tmp_path / ".pivot"
    _write_lock(state_dir, "dep_stage", {"self:dep_stage": "abc"})

    result = _settled(
        tmp_path, "dep_stage", {"self:dep_stage": "abc"}, deps={"input": dep}, force=True
    )

    assert result["will_run"] is True
    assert result["is_forced"] is True
    assert "missing" in result["reason"].lower()


def test_the_plan_walk_propagates_upstream_staleness(
    mock_discovery: compose.Pipeline,
) -> None:
    """The walk of the plan that refuses nothing propagates staleness to downstream stages."""
    input_path = mock_discovery.root / "data" / "raw" / "input.txt"
    input_path.parent.mkdir(parents=True)
    input_path.write_text("data")

    initial_pipeline = _build_upstream_pipeline(mock_discovery.root, value=1)
    executor.run(pipeline=initial_pipeline)

    pipeline = _build_upstream_pipeline(mock_discovery.root, value=2)
    _, walked = status.walk_decisions(pipeline, None, None, None, single_stage=False, force=False)
    explanations = status.explanations_shown(pipeline, walked, None, None)

    stage_b_exp = next(
        (
            explanation
            for explanation in explanations
            if explanation["stage_name"] == "test/_upstream_stage_b"
        ),
        None,
    )
    assert stage_b_exp is not None, "test/_upstream_stage_b should be in explanations"
    assert stage_b_exp["will_run"] is True, (
        "test/_upstream_stage_b should run due to upstream staleness"
    )
    assert "upstream_stale" in stage_b_exp, "test/_upstream_stage_b should have upstream_stale"
    assert "test/_upstream_stage_a" in stage_b_exp["upstream_stale"], (
        "test/_upstream_stage_b should list test/_upstream_stage_a as stale upstream"
    )


# =============================================================================
# A tracked directory: a member's hash from the directory's listing
# =============================================================================

# corpus.pvt as pivot 0.5.9 wrote it: its files inline, its hash over their JSON.
_OLD_CORPUS_PVT = f"""\
path: corpus
hash: 9f3a1c2b4d5e6f70
size: 8
num_files: 2
manifest:
- relpath: a.csv
  hash: {_A_CSV_HASH}
  size: 4
  isexec: false
- relpath: sub/b.csv
  hash: {_B_CSV_HASH}
  size: 4
  isexec: false
"""


class _TrackedCorpus(TypedDict):
    """What ``pivot status --allow-missing`` hands explain for the tracked ``corpus``."""

    tracked_files: dict[str, track.PvtData]
    tracked_trie: pygtrie.Trie[str]
    corpus: pathlib.Path
    cache_dir: pathlib.Path


def _discover_corpus(root: pathlib.Path) -> _TrackedCorpus:
    """Discover the tracked paths under ``root`` as ``pivot status --allow-missing`` does
    (``engine.start.decision_plan``). These tests register no stage, so no ``*.pvt`` there is a
    stage's own member."""
    tracked_files = track.discover_pvt_files(project.get_project_root())
    tracked_trie = status._tracked_trie(tracked_files)
    return _TrackedCorpus(
        tracked_files=tracked_files,
        tracked_trie=tracked_trie,
        corpus=project.normalize_path(root / "corpus"),
        cache_dir=config.get_cache_dir() / "files",
    )


def _track_corpus(
    root: pathlib.Path, runner: click.testing.CliRunner, *, b_mode: int = 0o644
) -> _TrackedCorpus:
    """``pivot track corpus`` over a.csv and sub/b.csv (with mode ``b_mode``), then delete the
    directory, as a fresh clone has it before ``pivot pull``: only a listing can give a member's
    hash."""
    corpus = root / "corpus"
    (corpus / "sub").mkdir(parents=True)
    (corpus / "a.csv").write_bytes(b"a\n1\n")
    (corpus / "sub" / "b.csv").write_bytes(b"b\n2\n")
    (corpus / "sub" / "b.csv").chmod(b_mode)
    result = runner.invoke(cli.cli, ["track", "corpus"])
    assert result.exit_code == 0, result.output
    shutil.rmtree(corpus)
    return _discover_corpus(root)


def test_find_tracked_hash_exact_match() -> None:
    """Finds the hash for an exact tracked-file match."""
    tracked_files: dict[str, track.PvtData] = {
        "/project/data.csv": track.PvtData(path="data.csv", hash="abc123", size=100)
    }
    tracked_trie: pygtrie.Trie[str] = pygtrie.Trie()
    tracked_trie[("/", "project", "data.csv")] = "/project/data.csv"

    result = explain.find_tracked_hash(
        pathlib.Path("/project/data.csv"),
        tracked_files,
        tracked_trie,
        None,
        published=_NO_DOWNLOADS,
        view=workspace_mod.DISK,
        restored=None,
    )

    assert result is not None
    assert result["hash"] == "abc123"


def test_find_tracked_hash_reads_a_member_from_the_committed_listing(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner
) -> None:
    """With the directory gone and no cache, ``corpus.pvt.listing`` gives a member's hash."""
    tracked = _track_corpus(mock_discovery.root, runner)

    result = explain.find_tracked_hash(
        tracked["corpus"] / "sub" / "b.csv",
        tracked["tracked_files"],
        tracked["tracked_trie"],
        None,
        published=_NO_DOWNLOADS,
        view=workspace_mod.DISK,
        restored=None,
    )

    assert result == {"hash": _B_CSV_HASH, "isexec": False}


@pytest.mark.parametrize(
    ("mode", "isexec"),
    [pytest.param(0o755, True, id="executable"), pytest.param(0o644, False, id="not-executable")],
)
def test_find_tracked_hash_carries_a_members_bit(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner, mode: int, isexec: bool
) -> None:
    """A member's record from a tracked directory's listing carries the executable bit the
    listing records for it, beside its hash, as the record of the file a stage reads."""
    tracked = _track_corpus(mock_discovery.root, runner, b_mode=mode)

    result = explain.find_tracked_hash(
        tracked["corpus"] / "sub" / "b.csv",
        tracked["tracked_files"],
        tracked["tracked_trie"],
        None,
        published=_NO_DOWNLOADS,
        view=workspace_mod.DISK,
        restored=None,
    )

    assert result == {"hash": _B_CSV_HASH, "isexec": isexec}


def test_find_tracked_hash_reads_a_member_from_the_cache_without_a_committed_listing(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner
) -> None:
    """A listing missing from the commit is read from the cache object at the directory hash."""
    tracked = _track_corpus(mock_discovery.root, runner)
    (mock_discovery.root / "corpus.pvt.listing").unlink()

    result = explain.find_tracked_hash(
        tracked["corpus"] / "sub" / "b.csv",
        tracked["tracked_files"],
        tracked["tracked_trie"],
        tracked["cache_dir"],
        published=_NO_DOWNLOADS,
        view=workspace_mod.DISK,
        restored=None,
    )

    assert result == {"hash": _B_CSV_HASH, "isexec": False}


def test_find_tracked_hash_has_no_hash_for_a_member_when_no_listing_exists(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner
) -> None:
    """With neither the committed listing nor a cache, a member has no tracked hash, so explain
    falls back to the stage lock's hash."""
    tracked = _track_corpus(mock_discovery.root, runner)
    (mock_discovery.root / "corpus.pvt.listing").unlink()
    shutil.rmtree(tracked["cache_dir"])

    assert (
        explain.find_tracked_hash(
            tracked["corpus"] / "sub" / "b.csv",
            tracked["tracked_files"],
            tracked["tracked_trie"],
            tracked["cache_dir"],
            published=_NO_DOWNLOADS,
            view=workspace_mod.DISK,
            restored=None,
        )
        is None
    )


def test_find_tracked_hash_not_tracked() -> None:
    """Returns None for an untracked path."""
    assert (
        explain.find_tracked_hash(
            pathlib.Path("/project/untracked.csv"),
            {},
            pygtrie.Trie(),
            None,
            published=_NO_DOWNLOADS,
            view=workspace_mod.DISK,
            restored=None,
        )
        is None
    )


def test_find_tracked_hash_not_in_listing(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner
) -> None:
    """Returns None for a file inside a tracked directory that its listing does not hold."""
    tracked = _track_corpus(mock_discovery.root, runner)

    assert (
        explain.find_tracked_hash(
            tracked["corpus"] / "sub" / "c.csv",
            tracked["tracked_files"],
            tracked["tracked_trie"],
            tracked["cache_dir"],
            published=_NO_DOWNLOADS,
            view=workspace_mod.DISK,
            restored=None,
        )
        is None
    )


def test_find_tracked_hash_refuses_an_edited_committed_listing_the_cache_cannot_replace(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner
) -> None:
    """A committed listing whose bytes no longer hash to the .pvt's record is refused, naming
    it, when the cache holds no object at that record's hash to read instead."""
    tracked = _track_corpus(mock_discovery.root, runner)
    committed = mock_discovery.root / "corpus.pvt.listing"
    original = committed.read_bytes()
    committed.write_bytes(original.replace(_B_CSV_HASH.encode(), _A_CSV_HASH.encode()))
    cache.get_cache_path(tracked["cache_dir"], listing.digest(original)).unlink()

    with pytest.raises(exceptions.CorruptListingError, match=r"corpus\.pvt\.listing: its bytes"):
        explain.find_tracked_hash(
            tracked["corpus"] / "sub" / "b.csv",
            tracked["tracked_files"],
            tracked["tracked_trie"],
            tracked["cache_dir"],
            published=_NO_DOWNLOADS,
            view=workspace_mod.DISK,
            restored=None,
        )


def _helper_stale_listing(committed: pathlib.Path) -> None:
    """Leave bytes at ``committed`` that hash to no directory a ``.pvt`` records."""
    committed.write_bytes(b"stale listing bytes\n")


def _helper_directory_listing(committed: pathlib.Path) -> None:
    """Put a directory where the listing file at ``committed`` is kept."""
    committed.unlink()
    committed.mkdir()


@pytest.mark.parametrize(
    "refuse",
    [
        pytest.param(_helper_stale_listing, id="stale"),
        pytest.param(_helper_directory_listing, id="directory"),
    ],
)
def test_find_tracked_hash_reads_past_a_refused_committed_listing_one_a_row_read_downloaded(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    caplog: pytest.LogCaptureFixture,
    refuse: Callable[[pathlib.Path], None],
) -> None:
    """Past a committed listing that is refused, beside a cache that lost its object, a member's
    hash comes from the listing a row's read downloaded (``published``), with one warning naming
    the committed file: what the run's read gives once that download put the object in the
    cache, which then warns no more."""
    tracked = _track_corpus(mock_discovery.root, runner)
    committed = mock_discovery.root / "corpus.pvt.listing"
    data = committed.read_bytes()
    cache.get_cache_path(tracked["cache_dir"], listing.digest(data)).unlink()
    refuse(committed)
    published = cache.Published(tracked["cache_dir"])
    published.add_row(set[str](), {listing.digest(data): listing.decode(data)})
    member = tracked["corpus"] / "sub" / "b.csv"

    with caplog.at_level(logging.WARNING, logger="pivot.storage.listing"):
        predicted = [
            explain.find_tracked_hash(
                member,
                tracked["tracked_files"],
                tracked["tracked_trie"],
                tracked["cache_dir"],
                published=published,
                view=workspace_mod.DISK,
                restored=None,
            )
            for _ in range(2)
        ]
        listing.store_object(tracked["cache_dir"], listing.digest(data), data)
        ran = explain.find_tracked_hash(
            member,
            tracked["tracked_files"],
            tracked["tracked_trie"],
            tracked["cache_dir"],
            published=_NO_DOWNLOADS,
            view=workspace_mod.DISK,
            restored=None,
        )

    assert predicted == [{"hash": _B_CSV_HASH, "isexec": False}] * 2
    assert ran == predicted[0]
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert "corpus.pvt.listing" in warnings[0], warnings
    assert "using the cache's copy of that listing" in warnings[0], warnings


def test_find_tracked_hash_reads_a_member_from_an_old_directory_pvt_with_one_warning(
    mock_discovery: compose.Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    """A directory .pvt the previous release wrote lists its files inline: explain reads a
    member from it, warns once with the command that converts it, and rewrites nothing."""
    pvt_path = mock_discovery.root / "corpus.pvt"
    pvt_path.write_text(_OLD_CORPUS_PVT)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.track"):
        tracked = _discover_corpus(mock_discovery.root)
        result = explain.find_tracked_hash(
            tracked["corpus"] / "sub" / "b.csv",
            tracked["tracked_files"],
            tracked["tracked_trie"],
            tracked["cache_dir"],
            published=_NO_DOWNLOADS,
            view=workspace_mod.DISK,
            restored=None,
        )

    assert result == {"hash": _B_CSV_HASH, "isexec": False}
    warnings = [record.getMessage() for record in caplog.records]
    assert len(warnings) == 1, warnings
    assert pvt_path.name in warnings[0] and "pivot track --force" in warnings[0], warnings
    assert pvt_path.read_text() == _OLD_CORPUS_PVT, "an old .pvt is never rewritten"
    assert not (mock_discovery.root / "corpus.pvt.listing").exists(), "explain writes no listing"


def test_get_stage_explanation_with_allow_missing_uses_pvt_hash(
    mock_discovery: compose.Pipeline,
) -> None:
    """Uses a tracked hash when --allow-missing cannot read the input file."""
    data = _read_data(mock_discovery)
    executor.run(pipeline=mock_discovery)
    content_hash, read = cache.hash_file(data)
    data.unlink()
    track.write_pvt_file(
        track.get_pvt_path(data),
        track.PvtData(path="data.csv", hash=content_hash, size=read.st_size),
    )

    result = _walked(mock_discovery, allow_missing=True)["test/read_data"]

    assert "missing" not in result["reason"].lower()
    assert result["will_run"] is False


def test_get_stage_explanation_allow_missing_untracked_still_fails(
    mock_discovery: compose.Pipeline,
) -> None:
    """Still reports missing dependencies when no tracked or locked hash exists."""
    _read_data(mock_discovery).unlink()

    result = _walked(mock_discovery, allow_missing=True)["test/read_data"]

    assert result["will_run"] is True
    assert "missing" in result["reason"].lower()


def test_get_stage_explanation_allow_missing_uses_lock_file_hash(
    mock_discovery: compose.Pipeline,
) -> None:
    """Uses the locked hash when --allow-missing has no tracked-file manifest."""
    data = _read_data(mock_discovery)
    executor.run(pipeline=mock_discovery)
    data.unlink()

    result = _walked(mock_discovery, allow_missing=True)["test/read_data"]

    assert "missing" not in result["reason"].lower()
    assert result["will_run"] is False


def _keep_going_dry_run(pipeline: compose.Pipeline) -> dict[str, StageExplanation]:
    """Each stage's explanation from the dry run of `pivot repro --all --keep-going
    --checkout-missing`: the walk of its run's start, made read-only (``start.plan``)."""
    started = start.plan(
        pipeline,
        None,
        single_stage=False,
        force=False,
        on_error=OnError.KEEP_GOING,
        all_pipelines=True,
        allow_uncached_incremental=False,
        checkout_missing=True,
        resource_capacity={},
        cpu_capacity=1,
        cache_dir=config.locate_cache_dir(),
        writes=False,
    )
    return status.walk_plan(pipeline, started, None, force=False, writes=False).explanations


def test_get_stage_explanation_restorable_of_dry_run_keep_going_takes_its_pvt_hash(
    mock_discovery: compose.Pipeline, runner: click.testing.CliRunner
) -> None:
    """A dry run that counts restorable tracked files as present (`--all --keep-going
    --checkout-missing`, no --allow-missing) takes a missing dependency's hash from the .pvt of
    the restorable file that tracks it, which decides against the lock's."""
    data = _read_data(mock_discovery)
    executor.run(pipeline=mock_discovery)
    data.write_text("id,value\n2,20\n")
    tracked = runner.invoke(cli.cli, ["track", "data.csv"])
    assert tracked.exit_code == 0, tracked.output
    data.unlink()

    result = _keep_going_dry_run(mock_discovery)["test/read_data"]

    assert result["will_run"] is True
    assert result["reason"] == "Input dependencies changed", result


def test_get_stage_explanation_missing_dep_no_file_tracks_has_no_lock_fallback(
    mock_discovery: compose.Pipeline,
) -> None:
    """Without --allow-missing, a missing dependency that no tracked file restores stays
    missing, though the lock records its hash."""
    data = _read_data(mock_discovery)
    executor.run(pipeline=mock_discovery)
    data.unlink()

    result = _walked(mock_discovery)["test/read_data"]

    assert result["will_run"] is True
    assert result["reason"] == "Missing deps: data.csv", result


@pytest.mark.parametrize(
    "producer_hash",
    [pytest.param(None, id="fresh-producer"), pytest.param(_BETA_HASH, id="locked-producer")],
)
def test_workspace_observer_waits_for_a_producer_without_reading_its_missing_output(
    tmp_path: pathlib.Path, producer_hash: str | None
) -> None:
    dep = _input_ref("produced.txt")
    stage = skip.DecisionStage(
        name="test/consumer",
        fingerprint={},
        params_instance=None,
        overrides=None,
        deps={"part": dep},
        outs=[],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    known = None if producer_hash is None else FileHash(hash=producer_hash, isexec=False)
    observer = decision_inputs.Observer(
        _store(tmp_path),
        None,
        state_dir=tmp_path / ".pivot",
        project_root=tmp_path,
        known={dep.identity: FileHash(hash=_A_CSV_HASH, isexec=False)},
        lock_known={dep.identity: known},
        published=cache.Published(tmp_path / ".pivot" / "cache"),
        view=workspace_mod.DISK,
    )

    decision = skip.decide(stage, None, observer, force=False, waits_on=["test/producer"])

    assert (decision.outcome, decision.reason, decision.run_key, decision.waits_on) == (
        "waits",
        "Upstream stale (test/producer)",
        None,
        ["test/producer"],
    )
    assert decision.dep_hashes == ({} if known is None else {dep.identity: known})
    assert "recovery" not in decision.explanation
    assert not (tmp_path / "data/raw/produced.txt").exists()


def test_workspace_observer_still_refuses_a_missing_external_input_while_waiting(
    tmp_path: pathlib.Path,
) -> None:
    produced = _input_ref("produced.txt")
    external = _input_ref("external.txt")
    stage = skip.DecisionStage(
        name="test/consumer",
        fingerprint={},
        params_instance=None,
        overrides=None,
        deps={"part": produced, "external": external},
        outs=[],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    observer = decision_inputs.Observer(
        _store(tmp_path),
        None,
        state_dir=tmp_path / ".pivot",
        project_root=tmp_path,
        lock_known={produced.identity: None},
        published=cache.Published(tmp_path / ".pivot" / "cache"),
        view=workspace_mod.DISK,
    )

    decision = skip.decide(stage, None, observer, force=False, waits_on=["test/producer"])

    assert (decision.outcome, decision.reason, decision.run_key, decision.waits_on) == (
        "cannot_run",
        "Missing deps: external.txt",
        None,
        [],
    )


def test_workspace_observer_local_row_keeps_the_restored_lock_and_file_hash_entries(
    tmp_path: pathlib.Path,
) -> None:
    workspace = _store(tmp_path)
    output = _output_ref("test/s", "table", ArtifactTag.DATA)
    path = workspace.resolve_display_path(output)
    path.parent.mkdir(parents=True)
    path.write_text("value: 1\n")
    record = stage_files.hash_output(path, published=_NO_DOWNLOADS, view=workspace_mod.DISK)[0]
    stage = skip.DecisionStage(
        name="test/s",
        fingerprint={"self:s": "abc123"},
        params_instance=None,
        overrides=None,
        deps={},
        outs=[output],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of="test/mapped",
    )
    # The SHA-256 of test/s's inputs as a run key encodes them (``run_history.stage_run_key``):
    # {"code_manifest":{"self:s":"abc123"},"deps":[],"directories":"listing","files":"isexec",
    # "out_specs":[["test/s:table",true]],"params":{}}
    run_key = "51a8e337fb8ae11968fca23dfba6a9f96fbe4945c18d4055e58f92bf711ca318"
    entry = run_history.RunCacheEntry(
        run_id="20260101_000000_0000000a",
        output_hashes=[
            run_history.OutputHashEntry(path="test/s:table", hash=record["hash"], isexec=False)
        ],
    )
    entries = list[FileHashEntry]()
    state_dir = tmp_path / ".pivot"
    with state.StateDB(state_dir) as state_db:
        state_db.apply_deferred_writes(
            stage.name,
            DeferredWrites(
                run_cache_input_hash=run_history.local_run_cache_key(run_key), run_cache_entry=entry
            ),
        )
        observer = decision_inputs.Observer(
            workspace,
            state_db,
            state_dir=state_dir,
            project_root=tmp_path,
            file_hash_entries=entries,
            published=cache.Published(workspace.cache_dir),
            view=workspace_mod.DISK,
        )

        decision = skip.decide(stage, None, observer, force=False)

    assert (decision.outcome, decision.reason, decision.source, decision.run_key) == (
        "run_cache",
        "local run cache",
        "local",
        run_key,
    )
    row = decision.row
    assert row is not None
    assert row.entry == entry
    assert (row.hit, row.reads, row.fetched) == (None, [], [])
    assert row.output_hashes == {"test/s:table": record}
    assert row.lock_data == LockData(
        code_manifest=stage.fingerprint,
        params={},
        dep_hashes={},
        output_hashes={output.identity: record},
        output_paths=stage_files.lock_output_paths(stage.outs, workspace, tmp_path),
        instance_of="test/mapped",
    )
    assert row.file_hash_entries == entries
    assert len(entries) == 1
    assert path.read_text() == "value: 1\n"
