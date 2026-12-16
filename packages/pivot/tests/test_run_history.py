"""Tests for run history and run cache functionality."""

from __future__ import annotations

import datetime
import functools
import json
import re
from typing import TYPE_CHECKING, NamedTuple, NotRequired, get_origin, get_type_hints

import hypothesis
import pytest
from hypothesis import strategies as st

from pivot import decision_inputs, loaders, run_history
from pivot.cli import gc as cli_gc
from pivot.engine import engine as engine_mod
from pivot.storage import cache, gc, listing, lock, naming, state
from pivot.types import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactTag,
    DeferredWrites,
    DepEntry,
    DirHash,
    FileHash,
    StageStatus,
    is_dir_hash,
)
from tests import test_core_properties as core_properties

if TYPE_CHECKING:
    import contextlib
    import pathlib
    from collections.abc import Callable

    import lmdb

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


@pytest.mark.parametrize(
    "isexec", ["true", 1, 0, None, [True]], ids=["string", "one", "zero", "null", "list"]
)
def test_run_cache_entry_error_refuses_a_non_boolean_isexec(isexec: object) -> None:
    """A file output's executable bit is a boolean. A row whose bit is anything else is not one
    this pivot reads, so `pivot gc` refuses it, naming the key, rather than read the rest."""
    row = {
        "run_id": "r",
        "output_hashes": [{"path": "o", "hash": "0123456789abcdef", "isexec": isexec}],
    }

    error = run_history.run_cache_entry_error(row)

    assert error is not None and "isexec" in error, error


def test_generate_run_id_format() -> None:
    """Run ID should be YYYYMMDD_HHMMSS_<uuid8>."""
    run_id = run_history.generate_run_id()
    # Format: 20250110_143000_abc12345
    assert re.match(r"^\d{8}_\d{6}_[a-f0-9]{8}$", run_id)


def test_generate_run_id_unique() -> None:
    """Each run ID should be unique."""
    ids = [run_history.generate_run_id() for _ in range(10)]
    assert len(set(ids)) == 10


def test_generate_run_id_carries_the_time_a_prune_reads() -> None:
    """A prune of run history keeps a run-cache row by the time its run ID carries
    (``run_history.run_id_time``), so every ID ``generate_run_id`` makes carries the UTC time
    it was made at."""
    before = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
    run_id = run_history.generate_run_id()
    after = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")

    time = run_history.run_id_time(run_id)

    assert time is not None, run_id
    assert before <= time <= after, run_id


def test_compute_run_key_deterministic() -> None:
    """Run key should be deterministic for same inputs."""
    code_manifest = {"self:func": "abc123"}
    params: dict[str, object] = {"lr": 0.01}
    deps = [DepEntry(producer="data.csv", key=None, hash="def456")]
    out_specs = [("train:model", True)]

    hash1 = run_history.compute_run_key(code_manifest, params, deps, out_specs)
    hash2 = run_history.compute_run_key(code_manifest, params, deps, out_specs)
    assert hash1 == hash2


def test_compute_run_key_different_for_different_inputs() -> None:
    """Run key should differ when inputs change."""
    code_manifest = {"self:func": "abc123"}
    params: dict[str, object] = {"lr": 0.01}
    deps = [DepEntry(producer="data.csv", key=None, hash="def456")]
    out_specs = [("train:model", True)]

    hash1 = run_history.compute_run_key(code_manifest, params, deps, out_specs)

    # Change code manifest
    hash2 = run_history.compute_run_key({"self:func": "changed"}, params, deps, out_specs)
    assert hash1 != hash2

    # Change params
    hash3 = run_history.compute_run_key(code_manifest, {"lr": 0.02}, deps, out_specs)
    assert hash1 != hash3

    # Change deps
    hash4 = run_history.compute_run_key(
        code_manifest,
        params,
        [DepEntry(producer="data.csv", key=None, hash="changed")],
        out_specs,
    )
    assert hash1 != hash4

    # Change output cache flag (Out -> Metric conversion)
    hash5 = run_history.compute_run_key(code_manifest, params, deps, [("train:model", False)])
    assert hash1 != hash5, "Cache flag change should produce different hash"


def test_compute_run_key_order_independent_for_deps() -> None:
    """Run key should be order-independent for deps and output specs."""
    deps_a = [
        DepEntry(producer="a.csv", key=None, hash="aaa"),
        DepEntry(producer="b.csv", key=None, hash="bbb"),
    ]
    deps_b = [
        DepEntry(producer="b.csv", key=None, hash="bbb"),
        DepEntry(producer="a.csv", key=None, hash="aaa"),
    ]

    hash_a = run_history.compute_run_key({}, {}, deps_a, [])
    hash_b = run_history.compute_run_key({}, {}, deps_b, [])
    assert hash_a == hash_b

    # Output specs order should also be independent
    out_specs_a = [("a.txt", True), ("b.txt", False)]
    out_specs_b = [("b.txt", False), ("a.txt", True)]
    hash_c = run_history.compute_run_key({}, {}, [], out_specs_a)
    hash_d = run_history.compute_run_key({}, {}, [], out_specs_b)
    assert hash_c == hash_d


# The inputs of a run whose key Pivot 0.14.0 gave
_PINNED_MANIFEST = {"self:s": "0123456789abcdef"}
_PINNED_PARAMS: dict[str, object] = {"n": 1}
_PINNED_DEP = ArtifactIdentity("p", "p/out")
_PINNED_DEP_HASH = "fedcba9876543210"
_PINNED_OUT = ArtifactIdentity("s/out", None)
# Pivot 0.14.0's run key of those inputs, the same v0.11.3 gave them
_RUN_KEY_OF_0_14_0 = "c06378d9f9b985fbd3a2dcde9e5489b5e5cc8ff6366c677d0311d26291bbac79"


def test_the_run_key_is_not_the_key_pivot_0_14_0_gave_the_same_inputs() -> None:
    """Pivot 0.14.0 keyed a run by its file dependencies' hashes alone, so its key of a run on a
    file without the executable bit is the key of a run on the same bytes with the bit. This
    pivot's key of the same inputs, its file dependency not executable, is another key, local
    and remote, so no row 0.14.0 filed is read. The literal is 0.14.0's run key of these
    inputs, the one v0.11.3 gave them too, printed at fdafb05c (v0.11.3) with::

        uv run python -c "import hashlib, json; from pivot import run_history as r; d = {'code_manifest': {'self:s': '0123456789abcdef'}, 'params': {'n': 1}, 'deps': sorted([('p', 'p/out', 'fedcba9876543210')]), 'out_specs': sorted([('s/out', True)]), 'directories': r._DIRECTORY_RECORD}; print(hashlib.sha256(json.dumps(d, sort_keys=True, separators=(',', ':')).encode()).hexdigest())"

    Its first 16 characters are 0.14.0's local key."""
    dep = ArtifactRef(
        identity=_PINNED_DEP, format=loaders.Text(), python_type=str, tag=ArtifactTag.DATA
    )
    out = ArtifactRef(
        identity=_PINNED_OUT, format=loaders.Text(), python_type=str, tag=ArtifactTag.DATA
    )

    run_key = run_history.stage_run_key(
        _PINNED_MANIFEST,
        _PINNED_PARAMS,
        [dep],
        {_PINNED_DEP: FileHash(hash=_PINNED_DEP_HASH, isexec=False)},
        [out],
    )

    assert run_key != _RUN_KEY_OF_0_14_0
    assert run_history.local_run_cache_key(run_key) != _RUN_KEY_OF_0_14_0[:16]


def _text_artifact(identity: ArtifactIdentity, tag: ArtifactTag = ArtifactTag.DATA) -> ArtifactRef:
    return ArtifactRef(identity=identity, format=loaders.Text(), python_type=str, tag=tag)


# The inputs of the frozen run keys below
_KEYED_MANIFEST = {"self:s": "0123456789abcdef", "helper:h": "aaaa000011112222"}
_KEYED_PARAMS: dict[str, object] = {"n": 1, "name": "x"}
_UNICODE_MANIFEST = {"self:\u00e9t\u00e9": "0123456789abcdef"}
_UNICODE_PARAMS: dict[str, object] = {"label": "na\u00efve \u2713", "\u4e2d": 2}
_FILE_DEP = ArtifactIdentity("p", "p/out")
_RAW_DEP = ArtifactIdentity("data/raw/in.txt", None)
_DIRECTORY_DEP = ArtifactIdentity("q", "q/dir")
_UNICODE_DEP = ArtifactIdentity("d\u00e9p", "d\u00e9p/\u00f6ut")
_FILE_DEP_HASH = "fedcba9876543210"
_RAW_DEP_HASH = "1111222233334444"
_DIRECTORY_DEP_HASH = "00112233445566778"
_FILE_DEP_ENTRY = DepEntry(producer="p", key="p/out", hash=_FILE_DEP_HASH, isexec=False)
_RAW_DEP_ENTRY = DepEntry(producer="data/raw/in.txt", key=None, hash=_RAW_DEP_HASH, isexec=False)
_KEYED_OUT_SPECS = [("s/out", True), ("s/metrics.json", False)]
_FILE_DEP_INFO = FileHash(hash=_FILE_DEP_HASH, isexec=False)
_RAW_DEP_INFO = FileHash(hash=_RAW_DEP_HASH, isexec=True)
_STAGE_OUT = _text_artifact(ArtifactIdentity("s", "s/out"))
_STAGE_METRIC = _text_artifact(ArtifactIdentity("s", "s/metrics.json"), ArtifactTag.METRIC)


# The run keys this pivot gives these inputs, printed before `compute_run_key` and `stage_run_key`
# shared one encoder. The local and the remote run cache file each row under its run key, so a
# change that alters them orphans every run-cache row filed before it.
@pytest.mark.parametrize(
    ("manifest", "params", "deps", "out_specs", "expected"),
    [
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_FILE_DEP_ENTRY, _RAW_DEP_ENTRY],
            _KEYED_OUT_SPECS,
            "a2afc5744dff0a3de4cc19b3792590523628a32fcc7dcecf5e7d8f48cdb7096a",
            id="c_file_false",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [
                DepEntry(producer="p", key="p/out", hash=_FILE_DEP_HASH, isexec=True),
                _RAW_DEP_ENTRY,
            ],
            _KEYED_OUT_SPECS,
            "e743872e329bc327119c6f2f94342356b6f65ae3c5f30221f851b612d9bc5e2a",
            id="c_file_true",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [DepEntry(producer="p", key="p/out", hash=_FILE_DEP_HASH), _RAW_DEP_ENTRY],
            _KEYED_OUT_SPECS,
            "3a6972f1e952b7e3b536701277199d172b8aa4c0c5d40f0863951d279a3b1a50",
            id="c_file_absent_bit",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [
                DepEntry(producer="q", key="q/dir", hash=_DIRECTORY_DEP_HASH, size=10, nfiles=2),
                _RAW_DEP_ENTRY,
            ],
            _KEYED_OUT_SPECS,
            "137666c8207e00ed1b413b852200e90daa87f91c0c95109530007e4f30f49a67",
            id="c_directory",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_FILE_DEP_ENTRY, _RAW_DEP_ENTRY],
            [("s/out", True), ("s/metrics.json", True)],
            "eb36f7954b1c6b8833f13e76f445e31e622649231bdeb1d99b6a57ead84b4d1e",
            id="c_metric_flag_flipped",
        ),
        pytest.param(
            _UNICODE_MANIFEST,
            _UNICODE_PARAMS,
            [DepEntry(producer="d\u00e9p", key="d\u00e9p/\u00f6ut", hash="ab", isexec=True)],
            [("s/\u00fcber", True)],
            "77d9e0adccea92a2118af9610a531522fcfc2f6a37ca0dbbc56975e0d6ac1e75",
            id="c_unicode",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_RAW_DEP_ENTRY, _FILE_DEP_ENTRY],
            [("s/metrics.json", False), ("s/out", True)],
            "a2afc5744dff0a3de4cc19b3792590523628a32fcc7dcecf5e7d8f48cdb7096a",
            id="c_order_permuted",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_FILE_DEP_ENTRY, _FILE_DEP_ENTRY, _RAW_DEP_ENTRY],
            _KEYED_OUT_SPECS,
            "cc193cfb5ac6084aaebc1c6d86b86259519fad87953cf1b77be4de08744afd3a",
            id="c_lower_level_duplicate_kept",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [
                DepEntry(producer="p/p/out", key=None, hash=_FILE_DEP_HASH, isexec=False),
                _RAW_DEP_ENTRY,
            ],
            _KEYED_OUT_SPECS,
            "f4b6fd4895a2bcbdccf3ec2f0649f2969d8e756f142bd0ed8994a0a7b58a1131",
            id="c_separate_producer_key",
        ),
        pytest.param(
            {},
            {},
            [],
            [],
            "19a956b4af775d8f0ce8895ea5850e0a4b7cf69304ddfb5dbe6a8158108dd196",
            id="c_empty",
        ),
    ],
)
def test_compute_run_key_is_the_key_existing_run_cache_rows_are_filed_under(
    manifest: dict[str, str],
    params: dict[str, object],
    deps: list[DepEntry],
    out_specs: list[tuple[str, bool]],
    expected: str,
) -> None:
    """``compute_run_key`` gives each set of inputs the key this pivot filed its runs under: one
    dependency record per entry, duplicates kept, in any order."""
    assert run_history.compute_run_key(manifest, params, deps, out_specs) == expected


@pytest.mark.parametrize(
    ("manifest", "params", "deps", "dep_hashes", "outs", "expected"),
    [
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_text_artifact(_FILE_DEP), _text_artifact(_RAW_DEP)],
            {_FILE_DEP: _FILE_DEP_INFO, _RAW_DEP: _RAW_DEP_INFO},
            [_STAGE_OUT, _STAGE_METRIC],
            "6042fc8ac88177b68674f6ff2b13b6e2b1ce041455d66fa32075d4e6cfffd82a",
            id="s_basic",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_text_artifact(_FILE_DEP), _text_artifact(_FILE_DEP), _text_artifact(_RAW_DEP)],
            {_FILE_DEP: _FILE_DEP_INFO, _RAW_DEP: _RAW_DEP_INFO},
            [_STAGE_OUT, _STAGE_METRIC],
            "6042fc8ac88177b68674f6ff2b13b6e2b1ce041455d66fa32075d4e6cfffd82a",
            id="s_alias_dedup",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_text_artifact(_DIRECTORY_DEP), _text_artifact(_RAW_DEP)],
            {
                _DIRECTORY_DEP: DirHash(hash=_DIRECTORY_DEP_HASH, size=10, nfiles=2),
                _RAW_DEP: _RAW_DEP_INFO,
            },
            [_STAGE_OUT],
            "17071e9c0bf6c18909b4eb79aa629636a1c7a1a830e8850a8bbda0d48ef069aa",
            id="s_directory",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_text_artifact(_FILE_DEP)],
            {_FILE_DEP: FileHash(hash=_FILE_DEP_HASH, isexec=True)},
            [_STAGE_OUT],
            "408c9125e950d29947bb30ff58b641d188f78549b5714c5fb9e23fb055bcd7b0",
            id="s_bit_true",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_text_artifact(_FILE_DEP)],
            {_FILE_DEP: _FILE_DEP_INFO},
            [_STAGE_METRIC],
            "aa3d17cdd7d96b8368a9fec3c7c1437d2f6f9e59d8828a65d3b1db13c4705470",
            id="s_metric_only",
        ),
        pytest.param(
            _UNICODE_MANIFEST,
            _UNICODE_PARAMS,
            [_text_artifact(_UNICODE_DEP)],
            {_UNICODE_DEP: FileHash(hash="ab", isexec=True)},
            [_text_artifact(ArtifactIdentity("s", "s/\u00fcber"))],
            "325bda94d640b98442375e06e6982aa3fa3c94b9215d503d959d7265d46b5baf",
            id="s_unicode",
        ),
        pytest.param(
            _KEYED_MANIFEST,
            _KEYED_PARAMS,
            [_text_artifact(_RAW_DEP), _text_artifact(_FILE_DEP)],
            {_RAW_DEP: _RAW_DEP_INFO, _FILE_DEP: _FILE_DEP_INFO},
            [_STAGE_METRIC, _STAGE_OUT],
            "6042fc8ac88177b68674f6ff2b13b6e2b1ce041455d66fa32075d4e6cfffd82a",
            id="s_order_permuted",
        ),
    ],
)
def test_stage_run_key_is_the_key_existing_run_cache_rows_are_filed_under(
    manifest: dict[str, str],
    params: dict[str, object],
    deps: list[ArtifactRef],
    dep_hashes: dict[ArtifactIdentity, HashInfo],
    outs: list[ArtifactRef],
    expected: str,
) -> None:
    """``stage_run_key`` gives each stage the key this pivot filed its runs under: one dependency
    record per distinct artifact, in any order."""
    assert run_history.stage_run_key(manifest, params, deps, dep_hashes, outs) == expected


@pytest.mark.parametrize(
    ("dep_hashes", "missing"),
    [
        # A file record with no executable bit, which no ``FileHash`` is meant to be
        pytest.param({_FILE_DEP: {"hash": _FILE_DEP_HASH}}, "isexec", id="s_missing_bit"),
        pytest.param({}, _FILE_DEP, id="s_missing_hash"),
    ],
)
def test_stage_run_key_raises_key_error_for_a_dependency_record_it_lacks(
    dep_hashes: dict[ArtifactIdentity, HashInfo], missing: object
) -> None:
    """``stage_run_key`` keys no stage whose dependency has no hash, or no executable bit for a
    file: it raises KeyError naming what it lacks."""
    with pytest.raises(KeyError) as raised:
        run_history.stage_run_key(
            _KEYED_MANIFEST, _KEYED_PARAMS, [_text_artifact(_FILE_DEP)], dep_hashes, [_STAGE_OUT]
        )

    assert raised.value.args == (missing,)


_RUN_KEY = re.compile(r"[0-9a-f]{64}")
_out_specs = st.lists(st.tuples(st.text(min_size=1), st.booleans()), max_size=3)


@core_properties._SETTINGS
@hypothesis.given(
    st.dictionaries(st.text(min_size=1), core_properties._hashes, max_size=4),
    st.dictionaries(st.text(min_size=1), core_properties._param_values, max_size=4),
    core_properties._dep_entries,
    _out_specs,
)
def test_the_run_key_is_64_lower_case_hex_characters(
    manifest: dict[str, str],
    params: dict[str, object],
    deps: list[DepEntry],
    out_specs: list[tuple[str, bool]],
) -> None:
    """``compute_run_key`` is 64 lower-case hex characters: the remote names a row by the whole
    key, which ``keys.run_cache_key`` accepts."""
    run_key = run_history.compute_run_key(manifest, params, deps, out_specs)

    assert _RUN_KEY.fullmatch(run_key), run_key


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
        identity: FileHash(hash=draw(core_properties._hashes), isexec=False)
        for identity in dep_identities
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
)
def test_the_stage_input_hash_is_the_first_16_characters_of_the_stage_run_key(
    manifest: dict[str, str],
    params: dict[str, object],
    artifacts: tuple[list[ArtifactRef], dict[ArtifactIdentity, HashInfo], list[ArtifactRef]],
) -> None:
    """``stage_run_key`` is to ``stage_input_hash`` what ``compute_run_key`` is to its
    ``local_run_cache_key``: 64 lower-case hex characters whose first 16 are the stage's local
    run-cache key."""
    deps, dep_hashes, outs = artifacts

    run_key = run_history.stage_run_key(manifest, params, deps, dep_hashes, outs)

    assert _RUN_KEY.fullmatch(run_key), run_key
    assert run_history.stage_input_hash(manifest, params, deps, dep_hashes, outs) == run_key[:16]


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
            FileHash(hash="aaaaaaaaaaaaaaa2", isexec=None),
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
        deleted = db.prune_run_cache(frozenset({"valid_run"}))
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


# =============================================================================
# Every reader of the run cache takes a row restored from the remote (Table G)
# =============================================================================

_REMOTE_STAGE = "p/train"
_REMOTE_KEY = "0123456789abcdef"  # the local 16-hex key the remote row is filed at
# The run that restored the stage from the remote: the newest run of the history
_RESTORING_RUN = "20260101_000000_restored"
# Three earlier runs with a row each, which a prune to one run drops
_OLDER_RUNS = tuple(f"2025011{index}_143000_abc12345" for index in range(3))


class _RemoteRowProject(NamedTuple):
    """A project whose cache holds the objects a remote row names, and whose StateDB holds
    three earlier runs with a row each, then the run that restored the stage."""

    root: pathlib.Path
    state_dir: pathlib.Path
    cache_dir: pathlib.Path
    outputs: list[run_history.OutputHashEntry]  # the row's: a file and a directory
    reads: list[str]  # the row's: one object its run read by hash
    objects: set[str]  # every object the row names: each output, the directory's members, reads


def _publish(object_root: pathlib.Path, source: pathlib.Path, content: str) -> str:
    """Publish ``content`` as one cache object, as a stage's commit does; return its key."""
    source.write_text(content)
    key, _ = cache.hash_file(source)
    cache.copy_to_cache(source, cache.get_cache_path(object_root, key))
    source.unlink()
    return key


@pytest.fixture
def remote_row_project(set_project_root: pathlib.Path) -> _RemoteRowProject:
    root = set_project_root
    state_dir = root / ".pivot"
    cache_dir = state_dir / "cache"
    object_root = cache_dir / naming.OBJECTS_DIR
    object_root.mkdir(parents=True)
    (state_dir / "stages").mkdir(exist_ok=True)
    scratch = root / "scratch"
    scratch.mkdir()
    model = _publish(object_root, scratch / "model", "model bytes")
    snapshot = _publish(object_root, scratch / "snapshot", "snapshot read by hash")
    tree = scratch / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("a")
    (tree / "b.txt").write_text("b")
    hashed = dict[str, listing.HashedDirectory]()
    tree_hash = cache.save_to_cache(
        tree, object_root, checkout_mode=cache.CheckoutMode.SYMLINK, hashed_dirs=hashed
    )
    cache.remove_output(tree)
    scratch.rmdir()
    assert is_dir_hash(tree_hash), "a directory hashes to its listing"
    members = {entry["hash"] for entry in hashed[tree_hash["hash"]]["listing"]["files"]}
    with state.StateDB(state_dir) as db:
        for run_id in _OLDER_RUNS:
            db.write_run(
                run_history.RunManifest(
                    run_id=run_id,
                    started_at="",
                    ended_at="",
                    targeted_stages=[],
                    execution_order=[],
                    stages={},
                )
            )
            _seed_run_cache(
                db,
                f"older/{run_id}",
                _REMOTE_KEY,
                run_history.RunCacheEntry(run_id=run_id, output_hashes=[]),
            )
        db.write_run(
            run_history.RunManifest(
                run_id=_RESTORING_RUN,
                started_at="",
                ended_at="",
                targeted_stages=[_REMOTE_STAGE],
                execution_order=[_REMOTE_STAGE],
                stages={
                    _REMOTE_STAGE: run_history.StageRunRecord(
                        input_hash=_REMOTE_KEY,
                        status=StageStatus.CACHED,
                        reason="remote run cache",
                        duration_ms=0,
                    )
                },
            )
        )
    return _RemoteRowProject(
        root=root,
        state_dir=state_dir,
        cache_dir=cache_dir,
        outputs=[
            run_history.output_hash_to_entry(
                f"{_REMOTE_STAGE}:model", FileHash(hash=model, isexec=False)
            ),
            run_history.output_hash_to_entry(f"{_REMOTE_STAGE}:tree", tree_hash),
        ],
        reads=[snapshot],
        objects={model, tree_hash["hash"], *members, snapshot},
    )


def _stored_rows(project: _RemoteRowProject) -> dict[str, run_history.RunCacheEntry]:
    """Every run-cache row the project's StateDB holds, by its key (``<stage>:<16-hex key>``)."""
    with state.StateDB(project.state_dir, readonly=True) as db:
        stored = db.list_run_cache_rows()
    return {name: run_history.deserialize_run_cache_entry(body) for name, body in stored}


def _only_the_remote_row(entry: run_history.RunCacheEntry) -> dict[str, run_history.RunCacheEntry]:
    return {f"{_REMOTE_STAGE}:{_REMOTE_KEY}": entry}


def _decision_lookup(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """`decision_inputs.run_cache_row`, the read of the run-cache tier, finds the row."""
    with state.StateDB(project.state_dir, readonly=True) as db:
        found = decision_inputs.run_cache_row(db, _REMOTE_STAGE, _REMOTE_KEY)
    assert found == entry


def _prune_run_cache(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """`StateDB.prune_run_cache` with no run kept drops every other row and keeps this one."""
    with state.StateDB(project.state_dir) as db:
        assert db.prune_run_cache(frozenset()) == len(_OLDER_RUNS)
    assert _stored_rows(project) == _only_the_remote_row(entry)


def _prune_runs(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """`StateDB.prune_runs` to one run drops the older runs' rows and keeps this one."""
    with state.StateDB(project.state_dir) as db:
        assert db.prune_runs(1) == len(_OLDER_RUNS)
    assert _stored_rows(project) == _only_the_remote_row(entry)


def _engine_run_history(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """A finished run writes its history and prunes it to the retention
    (`Engine._write_run_history`), keeping this row; at a retention of 1 the restoring run is
    dropped too."""
    engine_mod.Engine()._write_run_history(
        run_id=run_history.generate_run_id(),
        results={},
        stage_durations={},
        targeted_stages=[],
        execution_order=[],
        started_at="",
        ended_at="",
        retention=1,
        state_dir=project.state_dir,
    )
    with state.StateDB(project.state_dir, readonly=True) as db:
        assert len(db.list_runs()) == 1
    assert _stored_rows(project) == _only_the_remote_row(entry)


def _gc_apply_prune(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """The prune of a confirmed `pivot gc` (`cli.gc._apply_prune`) keeps this row."""
    assert cli_gc._apply_prune(project.state_dir, 1) == len(_OLDER_RUNS)
    assert _stored_rows(project) == _only_the_remote_row(entry)


def _gc_plan(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """The plan of `pivot gc` (`cli/gc._plan_prune`, then `gc.collect_roots`, whose
    `gc._run_cache_keys` keeps only the rows the prune keeps) keeps every object this row names,
    though its run id is that of no run the prune keeps."""
    plan = cli_gc._plan_prune(project.state_dir, 1)
    assert plan is not None
    assert (len(plan.to_delete), plan.to_keep) == (len(_OLDER_RUNS), {_RESTORING_RUN})
    with gc.store_snapshot(project.cache_dir) as snapshot:
        scopes = gc.resolve_scopes(snapshot, project.root, project.state_dir, (), dry_run=True)
        roots = gc.collect_roots(
            scopes, snapshot, prune_state_dir=project.state_dir, valid_run_ids=plan.to_keep
        )
    assert (roots["run_cache"], roots["counts"]["rows"]) == (project.objects, 1)


def _gc_reread(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """`gc.reread_run_cache`, after the confirmed prune, keeps every object this row names."""
    with gc.store_snapshot(project.cache_dir) as snapshot:
        scopes = gc.resolve_scopes(snapshot, project.root, project.state_dir, ())
        roots = gc.collect_roots(scopes, snapshot)
        assert cli_gc._apply_prune(project.state_dir, 1) == len(_OLDER_RUNS)
        gc.reread_run_cache(roots, scopes, snapshot)
    assert (roots["run_cache"], roots["counts"]["rows"]) == (project.objects, 1)


def _lock_ordering_outputs(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """Lock ordering reads the outputs of a stage's run from its row (`lock._run_cache_outputs`):
    each output's hash and executable bit, None for the directory."""
    with state.StateDB(project.state_dir, readonly=True) as db:
        found = lock._run_cache_outputs(_REMOTE_STAGE, _REMOTE_KEY, [(project.state_dir, db)])
    model, tree = entry["output_hashes"]
    assert found == sorted([(model["hash"], False), (tree["hash"], None)])


def _lock_ordering_prefetch(project: _RemoteRowProject, entry: run_history.RunCacheEntry) -> None:
    """Lock ordering prefetches the row of each stage's newest run (`lock._list_runs`, through
    `StateDB.lookup_run_cache_many`): each output's hash and executable bit, None for the
    directory."""
    with state.StateDB(project.state_dir, readonly=True) as db:
        view = lock._list_runs(
            [(project.state_dir, db)],
            (str(project.state_dir),),
            (db.newest_run_id(),),
            (db.last_change(),),
            prefetch=True,
        )
    model, tree = entry["output_hashes"]
    assert view["first_outputs"] == {
        _REMOTE_STAGE: sorted([(model["hash"], False), (tree["hash"], None)])
    }


@pytest.mark.parametrize(
    "reader",
    [
        pytest.param(_decision_lookup, id="decision_inputs.run_cache_row"),
        pytest.param(_prune_run_cache, id="StateDB.prune_run_cache"),
        pytest.param(_prune_runs, id="StateDB.prune_runs"),
        pytest.param(_engine_run_history, id="Engine._write_run_history"),
        pytest.param(_gc_apply_prune, id="cli.gc._apply_prune"),
        pytest.param(_gc_plan, id="cli.gc._plan_prune-gc._run_cache_keys"),
        pytest.param(_gc_reread, id="gc.reread_run_cache"),
        pytest.param(_lock_ordering_outputs, id="lock._run_cache_outputs"),
        pytest.param(_lock_ordering_prefetch, id="lock._list_runs-lookup_run_cache_many"),
    ],
)
def test_every_run_cache_reader_takes_a_remote_row(
    remote_row_project: _RemoteRowProject,
    reader: Callable[[_RemoteRowProject, run_history.RunCacheEntry], None],
) -> None:
    """A row restored from the remote is filed, as the coordinator files a worker's deferred
    writes, with the run id ``run_history.REMOTE_RUN_ID``, which no run has. Each reader of
    `runcache:` rows (``git grep -n -E "lookup_run_cache|lookup_run_cache_many|
    list_run_cache_rows|prune_run_cache|prune_runs|run_cache_entry|run_cache_input_hash" --
    packages/pivot/src``) reads it as any row, and no prune of run history drops it (design item
    6, R2)."""
    assert run_history.REMOTE_RUN_ID == "__remote__"
    entry = run_history.RunCacheEntry(
        run_id=run_history.REMOTE_RUN_ID,
        output_hashes=remote_row_project.outputs,
        reads=remote_row_project.reads,
    )
    with state.StateDB(remote_row_project.state_dir) as db:
        _seed_run_cache(db, _REMOTE_STAGE, _REMOTE_KEY, entry)

    reader(remote_row_project, entry)


# Three runs two seconds apart, as `generate_run_id` names them; a prune to 2 drops the first
_AGED_RUNS = ("20260101_000001_00000001", "20260101_000003_00000003", "20260101_000005_00000005")


@pytest.mark.parametrize(
    ("run_id", "kept"),
    [
        pytest.param(_AGED_RUNS[1], True, id="of-a-kept-run"),
        pytest.param(_AGED_RUNS[0], False, id="of-a-pruned-run"),
        pytest.param("20260101_000004_0000000c", True, id="no-run-newer-than-the-oldest-kept"),
        pytest.param("20260101_000003_0000000c", True, id="no-run-as-old-as-the-oldest-kept"),
        pytest.param("20260101_000002_0000000c", False, id="no-run-older-than-the-oldest-kept"),
        pytest.param("__remote__", True, id="filed-by-no-run"),
        pytest.param("__committed__", True, id="an-old-databases-commit"),
        pytest.param("orphan_run", False, id="no-run-and-no-time"),
        pytest.param("20260101_000004_notahexid", False, id="no-run-and-not-a-run-id-form"),
    ],
)
def test_state_db_prune_runs_keeps_run_cache_rows_by_age(
    tmp_path: pathlib.Path, run_id: str, kept: bool
) -> None:
    """A prune of run history keeps a row of a run it keeps, a row filed by no run (its run ID
    starts with ``__``), and a row whose run ID carries a time not older than the oldest kept
    run's: `pivot commit` files its row under such an ID, which no recorded run has. It drops
    the rest: a row of a run it drops, a row older than the oldest kept run, and a row of no
    recorded run whose ID carries no time."""
    with state.StateDB(tmp_path) as db:
        for run in _AGED_RUNS:
            db.write_run(
                run_history.RunManifest(
                    run_id=run,
                    started_at="",
                    ended_at="",
                    targeted_stages=[],
                    execution_order=[],
                    stages={},
                )
            )
        _seed_run_cache(
            db, "stage", "hash", run_history.RunCacheEntry(run_id=run_id, output_hashes=[])
        )

        assert db.prune_runs(retention=2) == 1

        assert (db.lookup_run_cache("stage", "hash") is not None) is kept


def _helper_file_first(
    write_transaction: Callable[..., contextlib.AbstractContextManager[lmdb.Transaction]],
    key: bytes,
    value: bytes,
    *args: object,
    **kwargs: object,
) -> contextlib.AbstractContextManager[lmdb.Transaction]:
    """The state database's write transaction, opened after another writer files ``value`` at
    ``key`` in a transaction of its own, as another process can between a prune's read of the
    rows it drops and its delete."""
    with write_transaction() as txn:
        txn.put(key, value)
    return write_transaction(*args, **kwargs)


def test_state_db_prune_run_cache_keeps_a_row_filed_again_before_its_delete(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prune reads the run-cache rows it drops in one transaction and deletes them in another.
    A row another process files at the same key in between, under a run ID the prune keeps by
    age, is that process's row, and the prune leaves it."""
    filed_again = run_history.RunCacheEntry(run_id="20260101_000006_0000000c", output_hashes=[])
    with state.StateDB(tmp_path) as db:
        _seed_run_cache(
            db, "stage", "hash", run_history.RunCacheEntry(run_id=_AGED_RUNS[0], output_hashes=[])
        )
        monkeypatch.setattr(
            db,
            "_write_transaction",
            functools.partial(
                _helper_file_first,
                db._write_transaction,
                state._RUNCACHE_PREFIX + b"stage:hash",
                run_history.serialize_to_bytes(filed_again),
            ),
        )

        deleted = db.prune_run_cache(frozenset(_AGED_RUNS[1:]))

        assert deleted == 0
        assert db.lookup_run_cache("stage", "hash") == filed_again


def _helper_delete_first(
    write_transaction: Callable[..., contextlib.AbstractContextManager[lmdb.Transaction]],
    key: bytes,
    *args: object,
    **kwargs: object,
) -> contextlib.AbstractContextManager[lmdb.Transaction]:
    """The state database's write transaction, opened after another writer deletes ``key`` in a
    transaction of its own (as `pivot commit` or a run does through
    ``DeferredWrites.run_cache_delete_input_hashes``), between a prune's read of the rows it drops
    and its delete."""
    with write_transaction() as txn:
        txn.delete(key)
    return write_transaction(*args, **kwargs)


def test_state_db_prune_run_cache_counts_no_row_another_writer_deleted_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row the prune drops that another writer deletes between the prune's read and its delete
    is gone, and the prune, which deleted nothing, counts nothing."""
    with state.StateDB(tmp_path) as db:
        _seed_run_cache(
            db, "stage", "hash", run_history.RunCacheEntry(run_id=_AGED_RUNS[0], output_hashes=[])
        )
        monkeypatch.setattr(
            db,
            "_write_transaction",
            functools.partial(
                _helper_delete_first,
                db._write_transaction,
                state._RUNCACHE_PREFIX + b"stage:hash",
            ),
        )

        deleted = db.prune_run_cache(frozenset(_AGED_RUNS[1:]))

        assert deleted == 0
        assert db.lookup_run_cache("stage", "hash") is None
