"""Tests for run history and run cache functionality."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, NotRequired, get_origin, get_type_hints

import hypothesis
import pytest
from hypothesis import strategies as st

from pivot import loaders, run_history
from pivot.storage import state
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    DeferredWrites,
    DepEntry,
    DirHash,
    FileHash,
    StageStatus,
)
from tests import test_core_properties as core_properties

if TYPE_CHECKING:
    import pathlib

    from pivot.types import HashInfo


# =============================================================================
# run_history module tests
# =============================================================================


def test_gc_accepts_exactly_the_run_cache_keys_the_typed_dicts_declare() -> None:
    """`pivot gc` roots an output's ``hash``, a directory's listing and a row's ``reads``, and
    accepts only the keys ``run_history`` lists. A field added to ``RunCacheEntry`` or
    ``OutputHashEntry`` must be added to that list, and rooted in gc if it can name a cache
    object, in the same change: this fails until the list and the TypedDicts agree."""
    hints = get_type_hints(run_history.OutputHashEntry, include_extras=True)
    optional = {key for key, hint in hints.items() if get_origin(hint) is NotRequired}
    row_hints = get_type_hints(run_history.RunCacheEntry, include_extras=True)
    row_optional = {key for key, hint in row_hints.items() if get_origin(hint) is NotRequired}

    assert set(hints) - optional == run_history.OUTPUT_ENTRY_REQUIRED_KEYS
    assert optional == run_history.OUTPUT_ENTRY_OPTIONAL_KEYS
    assert set(row_hints) - row_optional == run_history.RUN_CACHE_ROW_KEYS
    assert row_optional == run_history.RUN_CACHE_ROW_OPTIONAL_KEYS


def test_a_run_cache_row_with_an_unlisted_output_key_is_not_one_gc_reads() -> None:
    """A key outside the list may be a newer pivot's record of an object: gc refuses the row."""
    row = {"run_id": "r", "output_hashes": [{"path": "o", "hash": "0123456789abcdef", "x": 1}]}

    error = run_history.run_cache_entry_error(row)

    assert error is not None and "x" in error, error


def test_a_run_cache_row_whose_reads_are_not_hashes_is_not_one_gc_reads() -> None:
    """`reads` names objects: one gc cannot read as content hashes keeps nothing it can trust."""
    row = {"run_id": "r", "output_hashes": [], "reads": ["not-a-key"]}

    assert run_history.run_cache_entry_error(row) == "its reads is not a list of content hashes"
    assert run_history.run_cache_entry_error({**row, "reads": ["0123456789abcdef"]}) is None


def test_generate_run_id_format() -> None:
    """Run ID should be YYYYMMDD_HHMMSS_<uuid8>."""
    run_id = run_history.generate_run_id()
    # Format: 20250110_143000_abc12345
    assert re.match(r"^\d{8}_\d{6}_[a-f0-9]{8}$", run_id)


def test_generate_run_id_unique() -> None:
    """Each run ID should be unique."""
    ids = [run_history.generate_run_id() for _ in range(10)]
    assert len(set(ids)) == 10


def test_compute_input_hash_deterministic() -> None:
    """Input hash should be deterministic for same inputs."""
    code_manifest = {"self:func": "abc123"}
    params: dict[str, object] = {"lr": 0.01}
    deps = [DepEntry(producer="data.csv", key=None, hash="def456")]
    out_specs = [("train:model", True)]

    hash1 = run_history.compute_input_hash(code_manifest, params, deps, out_specs)
    hash2 = run_history.compute_input_hash(code_manifest, params, deps, out_specs)
    assert hash1 == hash2


def test_compute_input_hash_different_for_different_inputs() -> None:
    """Input hash should differ when inputs change."""
    code_manifest = {"self:func": "abc123"}
    params: dict[str, object] = {"lr": 0.01}
    deps = [DepEntry(producer="data.csv", key=None, hash="def456")]
    out_specs = [("train:model", True)]

    hash1 = run_history.compute_input_hash(code_manifest, params, deps, out_specs)

    # Change code manifest
    hash2 = run_history.compute_input_hash({"self:func": "changed"}, params, deps, out_specs)
    assert hash1 != hash2

    # Change params
    hash3 = run_history.compute_input_hash(code_manifest, {"lr": 0.02}, deps, out_specs)
    assert hash1 != hash3

    # Change deps
    hash4 = run_history.compute_input_hash(
        code_manifest,
        params,
        [DepEntry(producer="data.csv", key=None, hash="changed")],
        out_specs,
    )
    assert hash1 != hash4

    # Change output cache flag (Out -> Metric conversion)
    hash5 = run_history.compute_input_hash(code_manifest, params, deps, [("train:model", False)])
    assert hash1 != hash5, "Cache flag change should produce different hash"


def test_compute_input_hash_order_independent_for_deps() -> None:
    """Input hash should be order-independent for deps and output specs."""
    deps_a = [
        DepEntry(producer="a.csv", key=None, hash="aaa"),
        DepEntry(producer="b.csv", key=None, hash="bbb"),
    ]
    deps_b = [
        DepEntry(producer="b.csv", key=None, hash="bbb"),
        DepEntry(producer="a.csv", key=None, hash="aaa"),
    ]

    hash_a = run_history.compute_input_hash({}, {}, deps_a, [])
    hash_b = run_history.compute_input_hash({}, {}, deps_b, [])
    assert hash_a == hash_b

    # Output specs order should also be independent
    out_specs_a = [("a.txt", True), ("b.txt", False)]
    out_specs_b = [("b.txt", False), ("a.txt", True)]
    hash_c = run_history.compute_input_hash({}, {}, [], out_specs_a)
    hash_d = run_history.compute_input_hash({}, {}, [], out_specs_b)
    assert hash_c == hash_d


# The inputs of the local run-key pin (BET-1792's plan, Table H, "Format pins")
_PINNED_MANIFEST = {"self:s": "0123456789abcdef"}
_PINNED_PARAMS: dict[str, object] = {"n": 1}
_PINNED_DEPS = [DepEntry(producer="p", key="p/out", hash="fedcba9876543210")]
_PINNED_OUT_SPECS = [("s/out", True)]


def test_the_local_run_key_keeps_its_value() -> None:
    """The local run-cache key of fixed inputs keeps the value v0.11.3 gave it, so each row a
    project's StateDB holds is still found after the upgrade (R4). The literal was printed at
    fdafb05c (v0.11.3) with::

        uv run python -c "from pivot import run_history as r; print(r.compute_input_hash({'self:s':'0123456789abcdef'}, {'n': 1}, [{'producer':'p','key':'p/out','hash':'fedcba9876543210'}], [('s/out', True)]))"
    """
    key = run_history.compute_input_hash(
        _PINNED_MANIFEST, _PINNED_PARAMS, _PINNED_DEPS, _PINNED_OUT_SPECS
    )

    assert key == "c06378d9f9b985fb"


def test_the_run_key_is_the_whole_sha256_the_local_key_starts() -> None:
    """The remote names a row by the whole 64-hex SHA-256 of the text whose first 16 hex
    characters are the local key. The literal is that SHA-256 for the pinned inputs, printed at
    fdafb05c from the text ``compute_input_hash`` hashes there (its first 16 characters are the
    pinned local key)::

        uv run python -c "import hashlib, json; from pivot import run_history as r; d = {'code_manifest': {'self:s': '0123456789abcdef'}, 'params': {'n': 1}, 'deps': sorted([('p', 'p/out', 'fedcba9876543210')]), 'out_specs': sorted([('s/out', True)]), 'directories': r._DIRECTORY_RECORD}; print(hashlib.sha256(json.dumps(d, sort_keys=True, separators=(',', ':')).encode()).hexdigest())"
    """
    run_key = run_history.compute_run_key(
        _PINNED_MANIFEST, _PINNED_PARAMS, _PINNED_DEPS, _PINNED_OUT_SPECS
    )

    assert run_key == "c06378d9f9b985fbd3a2dcde9e5489b5e5cc8ff6366c677d0311d26291bbac79"


_RUN_KEY = re.compile(r"[0-9a-f]{64}")
_out_specs = st.lists(st.tuples(st.text(min_size=1), st.booleans()), max_size=3)


@core_properties._SETTINGS
@hypothesis.given(
    st.dictionaries(st.text(min_size=1), core_properties._hashes, max_size=4),
    st.dictionaries(st.text(min_size=1), core_properties._param_values, max_size=4),
    core_properties._dep_entries,
    _out_specs,
    st.booleans(),
)
def test_the_local_run_key_is_the_first_16_characters_of_the_run_key(
    manifest: dict[str, str],
    params: dict[str, object],
    deps: list[DepEntry],
    out_specs: list[tuple[str, bool]],
    marked: bool,
) -> None:
    """``compute_run_key`` is 64 lower-case hex characters, and ``compute_input_hash`` of the
    same inputs is its first 16, marked or not: the remote's key and the local key are one key."""
    run_key = run_history.compute_run_key(manifest, params, deps, out_specs, marked=marked)

    assert _RUN_KEY.fullmatch(run_key), run_key
    assert (
        run_history.compute_input_hash(manifest, params, deps, out_specs, marked=marked)
        == run_key[:16]
    )


@st.composite
def _stage_artifacts(
    draw: st.DrawFn,
) -> tuple[list[ArtifactRef], dict[ArtifactIdentity, HashInfo], list[ArtifactRef]]:
    """A stage's dependencies, their hashes and its outputs, as the registry builds them. One
    dependency per producer, as ``core_properties._dep_entries`` draws them."""
    dep_identities = draw(
        st.lists(core_properties._identities, max_size=4, unique_by=lambda i: i.producer)
    )
    dep_hashes: dict[ArtifactIdentity, HashInfo] = {
        identity: FileHash(hash=draw(core_properties._hashes)) for identity in dep_identities
    }
    deps = [
        ArtifactRef(identity=identity, format=loaders.Text(), python_type=str, tag=ArtifactTag.DATA)
        for identity in dep_identities
    ]
    outs = [
        ArtifactRef(identity=identity, format=loaders.Text(), python_type=str, tag=tag)
        for identity, tag in draw(
            st.lists(
                st.tuples(core_properties._identities, st.sampled_from(ArtifactTag)),
                max_size=3,
                unique_by=lambda pair: pair[0],
            )
        )
    ]
    return deps, dep_hashes, outs


@core_properties._SETTINGS
@hypothesis.given(
    st.dictionaries(st.text(min_size=1), core_properties._hashes, max_size=4),
    st.dictionaries(st.text(min_size=1), core_properties._param_values, max_size=4),
    _stage_artifacts(),
    st.booleans(),
)
def test_the_stage_input_hash_is_the_first_16_characters_of_the_stage_run_key(
    manifest: dict[str, str],
    params: dict[str, object],
    artifacts: tuple[list[ArtifactRef], dict[ArtifactIdentity, HashInfo], list[ArtifactRef]],
    marked: bool,
) -> None:
    """``stage_run_key`` is to ``stage_input_hash`` what ``compute_run_key`` is to
    ``compute_input_hash``: 64 lower-case hex characters whose first 16 are the stage's local
    run-cache key."""
    deps, dep_hashes, outs = artifacts

    run_key = run_history.stage_run_key(manifest, params, deps, dep_hashes, outs, marked=marked)

    assert _RUN_KEY.fullmatch(run_key), run_key
    assert (
        run_history.stage_input_hash(manifest, params, deps, dep_hashes, outs, marked=marked)
        == run_key[:16]
    )


def test_serialize_deserialize_run_manifest() -> None:
    """RunManifest should serialize and deserialize correctly."""
    manifest = run_history.RunManifest(
        run_id="20250110_143000_abc12345",
        started_at="2025-01-10T14:30:00+00:00",
        ended_at="2025-01-10T14:35:00+00:00",
        targeted_stages=["train", "eval"],
        execution_order=["train", "eval"],
        stages={
            "train": run_history.StageRunRecord(
                input_hash="abc123",
                status=StageStatus.RAN,
                reason="Code changed",
                duration_ms=5000,
            ),
            "eval": run_history.StageRunRecord(
                input_hash="def456",
                status=StageStatus.CACHED,
                reason="unchanged",
                duration_ms=0,
            ),
        },
    )

    serialized = run_history.serialize_to_bytes(manifest)
    deserialized = run_history.deserialize_run_manifest(serialized)

    assert deserialized["run_id"] == manifest["run_id"]
    assert deserialized["started_at"] == manifest["started_at"]
    assert deserialized["ended_at"] == manifest["ended_at"]
    assert deserialized["targeted_stages"] == manifest["targeted_stages"]
    assert deserialized["execution_order"] == manifest["execution_order"]
    assert deserialized["stages"]["train"]["status"] == StageStatus.RAN
    assert deserialized["stages"]["eval"]["status"] == StageStatus.CACHED


def test_serialize_deserialize_run_cache_entry() -> None:
    """RunCacheEntry should serialize and deserialize correctly."""
    entry = run_history.RunCacheEntry(
        run_id="20250110_143000_abc12345",
        output_hashes=[
            run_history.OutputHashEntry(path="model.pkl", hash="xyz789"),
            run_history.OutputHashEntry(path="metrics.json", hash="uvw012"),
        ],
    )

    serialized = run_history.serialize_to_bytes(entry)
    deserialized = run_history.deserialize_run_cache_entry(serialized)

    assert deserialized["run_id"] == entry["run_id"]
    assert len(deserialized["output_hashes"]) == 2
    assert deserialized["output_hashes"][0]["path"] == "model.pkl"


@pytest.mark.parametrize(
    ("output_hash", "stored"),
    [
        pytest.param(
            DirHash(hash="aaaaaaaaaaaaaaa0", size=42, nfiles=3),
            {"path": "data/out", "hash": "aaaaaaaaaaaaaaa0", "size": 42, "nfiles": 3},
            id="directory",
        ),
        pytest.param(
            DirHash(hash="aaaaaaaaaaaaaaa1", size=0, nfiles=0),
            {"path": "data/out", "hash": "aaaaaaaaaaaaaaa1", "size": 0, "nfiles": 0},
            id="directory-without-files",
        ),
        pytest.param(
            FileHash(hash="aaaaaaaaaaaaaaa2"),
            {"path": "data/out", "hash": "aaaaaaaaaaaaaaa2"},
            id="file",
        ),
    ],
)
def test_run_cache_entry_records_directory_without_listing(
    output_hash: HashInfo, stored: dict[str, object]
) -> None:
    """A run-cache entry records a directory by its hash, size and file count; its listing is
    the cache object at that hash. A restore reads the same output hash back."""
    entry = run_history.RunCacheEntry(
        run_id="20250110_143000_abc12345",
        output_hashes=[run_history.output_hash_to_entry("data/out", output_hash)],
    )
    serialized = run_history.serialize_to_bytes(entry)

    assert json.loads(serialized)["output_hashes"] == [stored], (
        "Entry should store the output's hash, size and file count, never its listing"
    )
    deserialized = run_history.deserialize_run_cache_entry(serialized)
    assert run_history.entry_to_output_hash(deserialized["output_hashes"][0]) == output_hash, (
        "Stored entry should restore the output hash it recorded"
    )


@pytest.mark.parametrize(
    "stored_output",
    [
        pytest.param(
            {
                "path": "data/out",
                "hash": "aaaaaaaaaaaaaaa0",
                "manifest": [
                    {"relpath": "a.txt", "hash": "bbbbbbbbbbbbbbb0", "size": 3, "isexec": False}
                ],
                "empty_dirs": ["bundle/classifier_source"],
            },
            id="with-files-and-empty-dirs",
        ),
        pytest.param(
            {"path": "data/out", "hash": "aaaaaaaaaaaaaaa1", "manifest": []},
            id="without-files",
        ),
    ],
)
def test_run_cache_entry_with_inline_listing_is_unusable(stored_output: dict[str, object]) -> None:
    """An older pivot listed a directory's files inline in its run-cache entry. Its hash is not
    a directory hash this pivot computes, so the entry cannot restore the output."""
    stored = json.dumps(
        {"run_id": "20250110_143000_abc12345", "output_hashes": [stored_output]}
    ).encode()

    entry = run_history.deserialize_run_cache_entry(stored)

    assert run_history.entry_to_output_hash(entry["output_hashes"][0]) is None, (
        "An entry with an inline listing should be unusable"
    )


def test_deserialize_run_manifest_missing_keys() -> None:
    """Deserialization should raise ValueError for missing required keys."""
    incomplete = json.dumps({"run_id": "test", "started_at": ""}).encode()
    with pytest.raises(ValueError, match="missing keys"):
        run_history.deserialize_run_manifest(incomplete)


def test_deserialize_run_manifest_invalid_status() -> None:
    """Deserialization should raise ValueError for invalid status."""
    invalid_data = {
        "run_id": "test",
        "started_at": "",
        "ended_at": "",
        "targeted_stages": [],
        "execution_order": ["my_stage"],
        "stages": {
            "my_stage": {
                "input_hash": "abc",
                "status": "invalid_status",
                "reason": "test",
                "duration_ms": 0,
            }
        },
    }
    with pytest.raises(ValueError, match="Invalid status 'invalid_status' for stage 'my_stage'"):
        run_history.deserialize_run_manifest(json.dumps(invalid_data).encode())


def test_deserialize_run_cache_entry_missing_keys() -> None:
    """Deserialization should raise ValueError for missing required keys."""
    incomplete = json.dumps({"run_id": "test"}).encode()
    with pytest.raises(ValueError, match="missing keys"):
        run_history.deserialize_run_cache_entry(incomplete)


def test_a_run_cache_entry_keeps_the_objects_its_run_read_by_hash() -> None:
    entry = run_history.RunCacheEntry(
        run_id="20250110_143000_abc12345",
        output_hashes=[run_history.OutputHashEntry(path="p/plan", hash="0123456789abcdef")],
        reads=["fedcba9876543210"],
    )

    deserialized = run_history.deserialize_run_cache_entry(run_history.serialize_to_bytes(entry))

    assert deserialized == entry


def test_a_run_cache_entry_of_a_run_that_read_nothing_has_no_reads() -> None:
    stored = json.dumps({"run_id": "r", "output_hashes": []}).encode()

    assert "reads" not in run_history.deserialize_run_cache_entry(stored)


@pytest.mark.parametrize(
    "reads",
    [
        pytest.param("0123456789abcdef", id="not-a-list"),
        pytest.param(["../../etc/passwd"], id="not-a-hash"),
    ],
)
def test_a_run_cache_entry_with_malformed_reads_is_invalid(reads: object) -> None:
    stored = json.dumps({"run_id": "r", "output_hashes": [], "reads": reads}).encode()

    with pytest.raises(ValueError, match="reads"):
        run_history.deserialize_run_cache_entry(stored)


# =============================================================================
# StateDB run history tests
# =============================================================================


def test_state_db_write_read_run(tmp_path: pathlib.Path) -> None:
    """StateDB should write and read run manifests."""
    with state.StateDB(tmp_path) as db:
        manifest = run_history.RunManifest(
            run_id="20250110_143000_abc12345",
            started_at="2025-01-10T14:30:00+00:00",
            ended_at="2025-01-10T14:35:00+00:00",
            targeted_stages=["stage1"],
            execution_order=["stage1"],
            stages={
                "stage1": run_history.StageRunRecord(
                    input_hash="hash1",
                    status=StageStatus.RAN,
                    reason="test",
                    duration_ms=100,
                )
            },
        )
        db.write_run(manifest)

        result = db.read_run("20250110_143000_abc12345")
        assert result is not None
        assert result["run_id"] == manifest["run_id"]
        assert result["stages"]["stage1"]["status"] == StageStatus.RAN


def test_state_db_read_nonexistent_run(tmp_path: pathlib.Path) -> None:
    """StateDB should return None for nonexistent run."""
    with state.StateDB(tmp_path) as db:
        result = db.read_run("nonexistent")
        assert result is None


def test_state_db_list_runs_ordering(tmp_path: pathlib.Path) -> None:
    """StateDB should list runs in reverse chronological order."""
    with state.StateDB(tmp_path) as db:
        # Write runs with different timestamps
        for i in range(3):
            manifest = run_history.RunManifest(
                run_id=f"2025011{i}_143000_abc12345",
                started_at="2025-01-10T14:30:00+00:00",
                ended_at="2025-01-10T14:35:00+00:00",
                targeted_stages=[],
                execution_order=[],
                stages={},
            )
            db.write_run(manifest)

        runs = db.list_runs(limit=10)
        assert len(runs) == 3
        # Most recent first (highest timestamp)
        assert runs[0]["run_id"] == "20250112_143000_abc12345"
        assert runs[1]["run_id"] == "20250111_143000_abc12345"
        assert runs[2]["run_id"] == "20250110_143000_abc12345"


def test_state_db_list_runs_limit(tmp_path: pathlib.Path) -> None:
    """StateDB should respect limit parameter."""
    with state.StateDB(tmp_path) as db:
        for i in range(5):
            manifest = run_history.RunManifest(
                run_id=f"2025011{i}_143000_abc12345",
                started_at="",
                ended_at="",
                targeted_stages=[],
                execution_order=[],
                stages={},
            )
            db.write_run(manifest)

        runs = db.list_runs(limit=3)
        assert len(runs) == 3


def test_state_db_prune_runs(tmp_path: pathlib.Path) -> None:
    """StateDB should prune old runs beyond retention limit."""
    with state.StateDB(tmp_path) as db:
        # Write 5 runs
        for i in range(5):
            manifest = run_history.RunManifest(
                run_id=f"2025011{i}_143000_abc12345",
                started_at="",
                ended_at="",
                targeted_stages=[],
                execution_order=[],
                stages={},
            )
            db.write_run(manifest)

        # Prune to keep only 2
        deleted = db.prune_runs(retention=2)
        assert deleted == 3

        # Should have 2 remaining (most recent)
        runs = db.list_runs(limit=10)
        assert len(runs) == 2
        assert runs[0]["run_id"] == "20250114_143000_abc12345"
        assert runs[1]["run_id"] == "20250113_143000_abc12345"


def test_state_db_prune_runs_no_op_when_under_limit(tmp_path: pathlib.Path) -> None:
    """StateDB prune should do nothing when under limit."""
    with state.StateDB(tmp_path) as db:
        manifest = run_history.RunManifest(
            run_id="20250110_143000_abc12345",
            started_at="",
            ended_at="",
            targeted_stages=[],
            execution_order=[],
            stages={},
        )
        db.write_run(manifest)

        deleted = db.prune_runs(retention=10)
        assert deleted == 0

        runs = db.list_runs(limit=10)
        assert len(runs) == 1


# =============================================================================
# StateDB run cache tests
# =============================================================================


def _seed_run_cache(
    db: state.StateDB, stage_name: str, input_hash: str, entry: run_history.RunCacheEntry
) -> None:
    """Write a run cache entry through the coordinator's deferred-write path."""
    db.apply_deferred_writes(
        stage_name,
        [],
        DeferredWrites(run_cache_input_hash=input_hash, run_cache_entry=entry),
    )


def test_state_db_run_cache_write_lookup(tmp_path: pathlib.Path) -> None:
    """StateDB should write and lookup run cache entries."""
    with state.StateDB(tmp_path) as db:
        entry = run_history.RunCacheEntry(
            run_id="20250110_143000_abc12345",
            output_hashes=[run_history.OutputHashEntry(path="out.txt", hash="abc")],
        )
        _seed_run_cache(db, "my_stage", "input_hash_123", entry)

        result = db.lookup_run_cache("my_stage", "input_hash_123")
        assert result is not None
        assert result["run_id"] == entry["run_id"]
        assert result["output_hashes"][0]["hash"] == "abc"


def test_state_db_run_cache_lookup_nonexistent(tmp_path: pathlib.Path) -> None:
    """StateDB should return None for nonexistent run cache entry."""
    with state.StateDB(tmp_path) as db:
        result = db.lookup_run_cache("nonexistent", "nonexistent")
        assert result is None


def test_state_db_run_cache_different_stages(tmp_path: pathlib.Path) -> None:
    """Run cache entries for different stages should be independent."""
    with state.StateDB(tmp_path) as db:
        entry1 = run_history.RunCacheEntry(
            run_id="run1",
            output_hashes=[run_history.OutputHashEntry(path="out1.txt", hash="hash1")],
        )
        entry2 = run_history.RunCacheEntry(
            run_id="run2",
            output_hashes=[run_history.OutputHashEntry(path="out2.txt", hash="hash2")],
        )

        # Same input hash, different stages
        _seed_run_cache(db, "stage1", "same_input_hash", entry1)
        _seed_run_cache(db, "stage2", "same_input_hash", entry2)

        result1 = db.lookup_run_cache("stage1", "same_input_hash")
        result2 = db.lookup_run_cache("stage2", "same_input_hash")

        assert result1 is not None
        assert result2 is not None
        assert result1["run_id"] == "run1"
        assert result2["run_id"] == "run2"


def test_state_db_run_cache_overwrite(tmp_path: pathlib.Path) -> None:
    """Writing to same run cache key should overwrite."""
    with state.StateDB(tmp_path) as db:
        entry1 = run_history.RunCacheEntry(run_id="run1", output_hashes=[])
        entry2 = run_history.RunCacheEntry(run_id="run2", output_hashes=[])

        _seed_run_cache(db, "stage", "input_hash", entry1)
        _seed_run_cache(db, "stage", "input_hash", entry2)

        result = db.lookup_run_cache("stage", "input_hash")
        assert result is not None
        assert result["run_id"] == "run2"


def test_state_db_prune_run_cache(tmp_path: pathlib.Path) -> None:
    """Run cache pruning should remove entries referencing invalid run_ids."""
    with state.StateDB(tmp_path) as db:
        # Create cache entries with different run_ids
        entry1 = run_history.RunCacheEntry(run_id="valid_run", output_hashes=[])
        entry2 = run_history.RunCacheEntry(run_id="orphan_run", output_hashes=[])

        _seed_run_cache(db, "stage1", "hash1", entry1)
        _seed_run_cache(db, "stage2", "hash2", entry2)

        # Prune with only valid_run as valid
        deleted = db.prune_run_cache({"valid_run"})
        assert deleted == 1

        # valid_run entry should still exist
        assert db.lookup_run_cache("stage1", "hash1") is not None
        # orphan_run entry should be deleted
        assert db.lookup_run_cache("stage2", "hash2") is None


def test_state_db_prune_runs_also_prunes_cache(tmp_path: pathlib.Path) -> None:
    """Pruning runs should also prune run cache entries referencing deleted runs."""
    with state.StateDB(tmp_path) as db:
        # Create 3 runs
        for i in range(3):
            manifest = run_history.RunManifest(
                run_id=f"2025011{i}_143000_abc12345",
                started_at="",
                ended_at="",
                targeted_stages=[],
                execution_order=[],
                stages={},
            )
            db.write_run(manifest)
            # Create a cache entry for each run
            entry = run_history.RunCacheEntry(
                run_id=f"2025011{i}_143000_abc12345",
                output_hashes=[],
            )
            _seed_run_cache(db, f"stage{i}", f"hash{i}", entry)

        # Prune to keep only 1 run (most recent: 20250112_143000_abc12345)
        deleted = db.prune_runs(retention=1)
        assert deleted == 2

        # Only the cache entry for the remaining run should exist
        assert db.lookup_run_cache("stage2", "hash2") is not None  # kept
        assert db.lookup_run_cache("stage0", "hash0") is None  # pruned
        assert db.lookup_run_cache("stage1", "hash1") is None  # pruned
