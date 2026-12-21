from __future__ import annotations

import contextlib
import errno
import logging
import os
import posixpath
import shutil
import sys
import threading
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import decision_inputs, exceptions, explain, project, skip, yaml_config
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, listing, lock, store, workspace
from pivot.types import (
    ArtifactIdentity,
    DepEntry,
    DirHash,
    DirManifestEntry,
    FileHash,
    LockData,
    OutEntry,
    StorageLockData,
)
from tests import deep_input_support, helpers, recursion_gc_cases, recursion_gc_support, xxh64_forge

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from pytest_mock import MockerFixture

    from pivot.types import HashInfo


def _id(producer: str, key: str | None = None) -> ArtifactIdentity:
    return ArtifactIdentity(producer, key)


def _hashed_directory(
    files: list[DirManifestEntry], empty_dirs: list[str] | None = None
) -> listing.HashedDirectory:
    """A directory record with the listing bytes its lock must write."""
    members = listing.DirListing(
        files=files,
        empty_dirs=empty_dirs if empty_dirs is not None else list[str](),
    )
    data = listing.encode(members)
    return listing.HashedDirectory(
        record=listing.record_of(members, data), listing=members, data=data
    )


def test_lock_file_creation(tmp_path: Path) -> None:
    """Lock file is created on first write."""
    stage_lock = lock.StageLock("preprocess", tmp_path)

    stage_lock.write(
        LockData(
            code_manifest={"self:preprocess": "abc123"},
            params={},
            dep_hashes={},
            output_hashes={},
        )
    )

    assert stage_lock.path.exists()
    assert stage_lock.path.name == "preprocess.lock"


def test_lock_file_read(set_project_root: Path) -> None:
    """Lock file contents can be read back."""
    cache_dir = set_project_root / ".cache"
    stage_lock = lock.StageLock("train", cache_dir)
    dep_hashes: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): {"hash": "0123456789abcdef", "isexec": False}
    }
    data = LockData(
        code_manifest={"self:train": "def456", "func:helper": "ghi789"},
        params={"learning_rate": 0.01},
        dep_hashes=dep_hashes,
        output_hashes={},
    )

    stage_lock.write(data)
    result = stage_lock.read(foresee=None)

    assert result == data


def test_lock_file_read_missing(tmp_path: Path) -> None:
    """Reading non-existent lock file returns None."""
    stage_lock = lock.StageLock("missing", tmp_path)

    result = stage_lock.read(foresee=None)

    assert result is None


def test_manifest_preservation(tmp_path: Path) -> None:
    """Code manifest is preserved exactly through write/read cycle."""
    stage_lock = lock.StageLock("evaluate", tmp_path)
    manifest = {
        "self:evaluate": "hash1",
        "func:compute_metrics": "hash2",
        "func:load_model": "hash3",
        "mod:sklearn.metrics": "hash4",
        "const:THRESHOLD": "hash5",
    }

    data = LockData(
        code_manifest=manifest,
        params={},
        dep_hashes={},
        output_hashes={},
    )
    stage_lock.write(data)
    result = stage_lock.read(foresee=None)

    assert result is not None
    assert result["code_manifest"] == manifest


def test_parallel_lock_writes(tmp_path: Path) -> None:
    """Multiple stages can write locks in parallel without corruption."""
    stages = [f"stage_{i}" for i in range(10)]
    errors = list[Exception]()

    def write_lock(name: str) -> None:
        try:
            stage_lock = lock.StageLock(name, tmp_path)
            stage_lock.write(
                LockData(
                    code_manifest={f"self:{name}": f"hash_{name}"},
                    params={},
                    dep_hashes={},
                    output_hashes={},
                )
            )
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=write_lock, args=(name,)) for name in stages]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Errors during parallel writes: {errors}"

    for name in stages:
        stage_lock = lock.StageLock(name, tmp_path)
        result = stage_lock.read(foresee=None)
        assert result == LockData(
            code_manifest={f"self:{name}": f"hash_{name}"},
            params={},
            dep_hashes={},
            output_hashes={},
        )


def test_atomic_write_no_partial_file(tmp_path: Path) -> None:
    """Write failure should not leave partial lock file."""
    stage_lock = lock.StageLock("atomic_test", tmp_path)

    stage_lock.write(
        {
            "code_manifest": {"self:atomic_test": "hash"},
            "params": {},
            "dep_hashes": {},
            "output_hashes": {},
        }
    )

    # Verify no .tmp file remains
    tmp_files = list(tmp_path.rglob("*.tmp"))
    assert len(tmp_files) == 0, f"Temporary files remain: {tmp_files}"


def test_lock_directory_created(tmp_path: Path) -> None:
    """Lock file parent directories are created automatically."""
    stages_dir = tmp_path / "deep" / "nested" / "stages"
    stage_lock = lock.StageLock("nested_stage", stages_dir)

    stage_lock.write(
        {
            "code_manifest": {},
            "params": {},
            "dep_hashes": {},
            "output_hashes": {},
        }
    )

    assert stage_lock.path.exists()
    assert stage_lock.path.parent == stages_dir


@pytest.mark.parametrize(
    "invalid_name",
    [
        pytest.param("", id="empty"),
        pytest.param("../etc/passwd", id="path_traversal"),
        pytest.param("stage with spaces", id="spaces"),
        pytest.param("stage\nwith\nnewlines", id="newlines"),
        pytest.param("stage\n", id="trailing_newline"),
        pytest.param("../../traversal", id="double_traversal"),
        pytest.param("/f", id="leading_slash"),
        pytest.param("/etc/f", id="absolute"),
        pytest.param("a//f", id="empty_segment"),
        pytest.param("a/", id="trailing_slash"),
        pytest.param("./f", id="dot_segment"),
        pytest.param("a/./f", id="inner_dot_segment"),
        pytest.param("   ", id="spaces_only"),
    ],
)
def test_invalid_stage_name_rejected(tmp_path: Path, invalid_name: str) -> None:
    """Stage names with path traversal or special chars are rejected."""
    with pytest.raises(ValueError, match="Invalid stage name"):
        lock.StageLock(invalid_name, tmp_path)


@pytest.mark.parametrize(
    "valid_name",
    [
        pytest.param("preprocess", id="simple"),
        pytest.param("train_model", id="underscore"),
        pytest.param("evaluate-v2", id="dash"),
        pytest.param("Stage123", id="mixed_case_digits"),
        pytest.param("a", id="single_char"),
        pytest.param("A-B_C", id="mixed_separators"),
        pytest.param("stage.with.dots", id="dots"),
        pytest.param("plot@0.5", id="at_decimal"),
        pytest.param("wrangle@swe_bench", id="at_underscore"),
        pytest.param("pipeline/stage", id="pipeline_prefixed"),
        pytest.param("mr_time_horizon_1_1/compute_task_weights", id="pipeline_prefixed_real"),
    ],
)
def test_valid_stage_names_accepted(tmp_path: Path, valid_name: str) -> None:
    """Valid stage names with alphanumeric, underscore, dash, dot, @, / are accepted."""
    stage_lock = lock.StageLock(valid_name, tmp_path)
    assert stage_lock.stage_name == valid_name


def test_write_failure_no_orphaned_tmp(tmp_path: Path, mocker: MockerFixture) -> None:
    """Write failure cleans up temporary file."""
    stage_lock = lock.StageLock("failing", tmp_path)

    mocker.patch("yaml.dump", side_effect=RuntimeError("dump failed"), autospec=True)
    with pytest.raises(RuntimeError, match="dump failed"):
        stage_lock.write(
            {
                "code_manifest": {},
                "params": {},
                "dep_hashes": {},
                "output_hashes": {},
            }
        )

    tmp_files = list(tmp_path.rglob("*.tmp"))
    assert len(tmp_files) == 0, f"Orphaned temp files: {tmp_files}"


def test_concurrent_same_stage_writes(tmp_path: Path) -> None:
    """Concurrent writes to same stage don't corrupt each other."""
    errors = list[Exception]()
    results = list[int]()

    def write_value(value: int) -> None:
        try:
            stage_lock = lock.StageLock("shared", tmp_path)
            stage_lock.write(
                {
                    "code_manifest": {},
                    "params": {"thread_id": value},
                    "dep_hashes": {},
                    "output_hashes": {},
                }
            )
            results.append(value)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=write_value, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Errors during concurrent writes: {errors}"

    stage_lock = lock.StageLock("shared", tmp_path)
    final = stage_lock.read(foresee=None)
    assert final is not None
    assert final["params"]["thread_id"] in range(20), (
        "Final value should be from one of the threads"
    )

    tmp_files = list(tmp_path.rglob("*.tmp"))
    assert len(tmp_files) == 0, f"Orphaned temp files: {tmp_files}"


def test_read_corrupted_non_dict_returns_none(tmp_path: Path) -> None:
    """Lock file with non-dict YAML returns None (treated as missing)."""
    stage_lock = lock.StageLock("corrupted", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text("just a string\n")

    result = stage_lock.read(foresee=None)

    assert result is None


def test_read_corrupted_list_returns_none(tmp_path: Path) -> None:
    """Lock file with list YAML returns None."""
    stage_lock = lock.StageLock("corrupted", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text("- item1\n- item2\n")

    result = stage_lock.read(foresee=None)

    assert result is None


def test_read_binary_garbage_returns_none(tmp_path: Path) -> None:
    """Lock file with binary garbage returns None."""
    stage_lock = lock.StageLock("binary", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_bytes(b"\xff\xfe\x00\x01\x80\x81")

    result = stage_lock.read(foresee=None)

    assert result is None


def test_read_invalid_yaml_returns_none(tmp_path: Path) -> None:
    """Lock file with invalid YAML syntax returns None."""
    stage_lock = lock.StageLock("invalid", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text("key: [unclosed bracket\n")

    result = stage_lock.read(foresee=None)

    assert result is None


def test_read_empty_file_returns_none(tmp_path: Path) -> None:
    """Empty lock file returns None."""
    stage_lock = lock.StageLock("empty", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text("")

    result = stage_lock.read(foresee=None)

    assert result is None


def test_is_lock_data_accepts_missing_dep_generations() -> None:
    """A current-schema lock without dep_generations is valid."""
    data: StorageLockData = {
        "schema_version": lock.SCHEMA_VERSION,
        "code_manifest": {},
        "params": {},
        "deps": [],
        "outs": [],
    }

    assert lock.lock_data_error(data) is None


def test_read_lock_with_dep_generations_ignored(tmp_path: Path) -> None:
    """Current-schema locks ignore the legacy dep_generations field."""
    stage_lock = lock.StageLock("legacy", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text(
        f"schema_version: {lock.SCHEMA_VERSION}\n"
        + "code_manifest: {}\nparams: {}\ndeps: []\nouts: []\ndep_generations: {}\n"
    )

    result = stage_lock.read(foresee=None)

    assert result is not None
    assert "dep_generations" not in result


def test_read_lock_with_extra_keys_accepted(tmp_path: Path) -> None:
    """Current-schema lock files ignore unknown top-level keys."""
    stage_lock = lock.StageLock("future", tmp_path)
    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text(
        f"schema_version: {lock.SCHEMA_VERSION}\n"
        + "code_manifest: {}\nparams: {}\ndeps: []\nouts: []\n"
        + "future_key: some_value\nanother_new_field: 123\n"
    )

    result = stage_lock.read(foresee=None)

    assert result is not None
    assert result["code_manifest"] == {}
    assert result["params"] == {}


@pytest.mark.parametrize(
    "document",
    [
        pytest.param(
            {
                "schema_version": lock.SCHEMA_VERSION,
                "code_manifest": {},
                "params": {},
                "deps": [{"producer": ["p/a"], "key": None, "hash": "0123456789abcdef"}],
                "outs": [],
            },
            id="list-producer",
        ),
        pytest.param(
            {
                "schema_version": lock.SCHEMA_VERSION,
                "code_manifest": {},
                "params": {},
                "deps": [],
                "outs": [{"key": {"k": 1}, "hash": "fedcba9876543210"}],
            },
            id="mapping-key",
        ),
    ],
)
def test_lock_read_treats_wrongly_typed_identity_fields_as_missing(
    document: dict[str, object], tmp_path: Path
) -> None:
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(yaml.safe_dump(document))
    assert stage_lock.read(foresee=None) is None


@pytest.mark.parametrize(
    ("code_manifest", "params"),
    [
        pytest.param({}, [], id="params-list"),
        pytest.param({}, 3, id="params-int"),
        pytest.param(["self:x"], {}, id="code-manifest-list"),
    ],
)
def test_lock_read_treats_non_mapping_manifest_or_params_as_missing(
    code_manifest: object, params: object, tmp_path: Path
) -> None:
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    document = {
        "schema_version": lock.SCHEMA_VERSION,
        "code_manifest": code_manifest,
        "params": params,
        "deps": [],
        "outs": [],
    }
    stage_lock.path.write_text(yaml.safe_dump(document))
    assert stage_lock.read(foresee=None) is None


_DEP: dict[str, object] = {"producer": "p/a", "key": None, "hash": "0123456789abcdef"}
_OUT: dict[str, object] = {"key": "o", "hash": "fedcba9876543210"}
_DIR_OUT: dict[str, object] = {"key": "o", "listing": "fedcba9876543210", "size": 1, "nfiles": 1}


def _listed(*outs: dict[str, object]) -> dict[str, object]:
    """A lock document's ``records``, where a lock that records a directory keeps its entries."""
    return {"records": {"deps": [], "outs": list(outs)}}


@pytest.mark.parametrize(
    ("field", "document"),
    [
        pytest.param("code_manifest", {"code_manifest": {"self:x": 1}}, id="manifest-int-value"),
        pytest.param("code_manifest", {"code_manifest": {1: "h"}}, id="manifest-int-key"),
        pytest.param("params", {"params": {1: "v"}}, id="params-int-key"),
        pytest.param("deps", {"deps": {"producer": "p/a"}}, id="deps-mapping"),
        pytest.param("outs", {"outs": "o"}, id="outs-string"),
        pytest.param(
            "deps[0].producer", {"deps": [{**_DEP, "producer": None}]}, id="null-producer"
        ),
        pytest.param("deps[0].producer", {"deps": [{**_DEP, "producer": ""}]}, id="empty-producer"),
        pytest.param("deps[0].key", {"deps": [{**_DEP, "key": 3}]}, id="int-dep-key"),
        pytest.param("deps[0].hash", {"deps": [{**_DEP, "hash": ["aa"]}]}, id="list-dep-hash"),
        pytest.param("deps[0].hash", {"deps": [{**_DEP, "hash": "abc"}]}, id="short-dep-hash"),
        pytest.param("outs[0].hash", {"outs": [{**_OUT, "hash": 7}]}, id="int-out-hash"),
        pytest.param("outs[0].hash", {"outs": [{**_OUT, "hash": "abc"}]}, id="short-out-hash"),
        pytest.param(
            "outs[0].hash",
            {"outs": [{**_OUT, "hash": "0123456789ABCDEF"}]},
            id="uppercase-out-hash",
        ),
        pytest.param(
            "outs[0].hash",
            {"outs": [{**_OUT, "hash": "0123456789abcdefa"}]},
            id="long-out-hash",
        ),
        pytest.param(
            "outs[0].hash",
            {"outs": [{**_OUT, "hash": "../../etc/passwd"}]},
            id="traversal-out-hash",
        ),
        pytest.param(
            "records.outs[0].nfiles",
            _listed({**_DIR_OUT, "nfiles": "1"}),
            id="string-directory-file-count",
        ),
        pytest.param(
            "records.outs[0].nfiles",
            _listed({**_DIR_OUT, "nfiles": True}),
            id="bool-directory-file-count",
        ),
        pytest.param(
            "records.outs[0].nfiles",
            _listed({**_DIR_OUT, "nfiles": -1}),
            id="negative-directory-file-count",
        ),
        pytest.param(
            "records.outs[0].size",
            _listed({**_DIR_OUT, "size": "1"}),
            id="string-directory-size",
        ),
        pytest.param(
            "records.outs[0].size",
            _listed({**_DIR_OUT, "size": -1}),
            id="negative-directory-size",
        ),
        pytest.param(
            "records.outs[0].size",
            _listed({"key": "o", "listing": "fedcba9876543210", "nfiles": 1}),
            id="directory-missing-size",
        ),
        pytest.param(
            "outs[0].nfiles",
            {"outs": [{**_OUT, "size": 1, "nfiles": 1}]},
            id="directory-under-the-file-hash-key",
        ),
        pytest.param(
            "records.outs[0].hash",
            _listed({**_DIR_OUT, "hash": "fedcba9876543210"}),
            id="directory-with-a-file-hash",
        ),
        pytest.param(
            "records.outs[0].listing",
            _listed({**_DIR_OUT, "listing": "abc"}),
            id="short-directory-hash",
        ),
        pytest.param("outs[0].listing", {"outs": [_DIR_OUT]}, id="directory-outside-records"),
        pytest.param(
            "deps", {"deps": [_DEP], **_listed(_DIR_OUT)}, id="records-beside-top-level-entries"
        ),
        pytest.param("records", {"records": {"outs": [_DIR_OUT]}}, id="records-without-deps"),
        pytest.param(
            "deps[0].isexec", {"deps": [{**_DEP, "isexec": "true"}]}, id="string-dep-isexec"
        ),
        pytest.param("deps[0].isexec", {"deps": [{**_DEP, "isexec": 1}]}, id="number-dep-isexec"),
        pytest.param("deps[0].isexec", {"deps": [{**_DEP, "isexec": None}]}, id="null-dep-isexec"),
        pytest.param(
            "outs[0].isexec", {"outs": [{**_OUT, "isexec": "false"}]}, id="string-out-isexec"
        ),
        pytest.param("outs[0].isexec", {"outs": [{**_OUT, "isexec": 0}]}, id="number-out-isexec"),
        pytest.param("outs[0].isexec", {"outs": [{**_OUT, "isexec": None}]}, id="null-out-isexec"),
        pytest.param(
            "records.deps[0].isexec",
            {"records": {"deps": [{**_DEP, "isexec": "yes"}], "outs": [_DIR_OUT]}},
            id="string-isexec-of-a-file-beside-a-directory",
        ),
        pytest.param("records", {"records": [_DIR_OUT]}, id="records-not-a-mapping"),
        pytest.param(
            "records.deps[0].producer",
            {"records": {"deps": [{**_DEP, "producer": None}], "outs": [_DIR_OUT]}},
            id="records-null-producer",
        ),
    ],
)
def test_lock_read_treats_invalid_fields_as_missing_and_names_them(
    field: str,
    document: dict[str, object],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every current-schema field is type-checked once; the debug log names a rejected field."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    base: dict[str, object] = {
        "schema_version": lock.SCHEMA_VERSION,
        "code_manifest": {},
        "params": {},
        "deps": [],
        "outs": [],
    }
    stage_lock.path.write_text(yaml.safe_dump({**base, **document}))

    with caplog.at_level(logging.DEBUG, logger="pivot.storage.lock"):
        assert stage_lock.read(foresee=None) is None

    assert any(field in record.getMessage() for record in caplog.records), caplog.text


def test_old_schema_lock_is_read_as_it_is_with_one_warning_naming_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An older pivot's lock is read in place: its inline listing becomes the record of its
    listing, which goes into the cache, and each single file it records by its hash alone reads
    with no executable bit (``isexec`` None); one warning names the file."""
    stage_lock = lock.StageLock("p/stage", tmp_path / "stages")
    stage_lock.path.parent.mkdir(parents=True)
    files = [{"relpath": "a.txt", "hash": "0123456789abcdef", "size": 3, "isexec": False}]
    old_dir = {"key": None, "hash": "aaaaaaaaaaaaaaaa", "manifest": files, "empty_dirs": ["e"]}
    stage_lock.path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "code_manifest": {"self:stage": "h"},
                "params": {},
                "deps": [{**_DEP}],
                "outs": [old_dir, {**_OUT}],
            }
        )
    )
    cache_dir = tmp_path / "cache"
    members = listing.DirListing(
        files=[DirManifestEntry(relpath="a.txt", hash="0123456789abcdef", size=3, isexec=False)],
        empty_dirs=["e"],
    )
    record = listing.record_of(members, listing.encode(members))

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        first = stage_lock.read(cache_dir=cache_dir, foresee=None)
        second = stage_lock.read(cache_dir=cache_dir, foresee=None)

    assert first is not None and first == second
    assert first["output_hashes"] == {
        _id("p/stage"): record,
        _id("p/stage", "o"): FileHash(hash="fedcba9876543210", isexec=None),
    }
    assert first["dep_hashes"] == {_id("p/a"): FileHash(hash="0123456789abcdef", isexec=None)}
    assert listing.read(None, record, cache_dir, view=workspace.DISK, published=None) == members
    (warning,) = caplog.records
    assert str(stage_lock.path) in warning.getMessage()
    assert "was written by an older pivot; pivot reads it as it is" in warning.getMessage()


def test_a_lock_from_a_newer_pivot_reads_as_missing_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(
        yaml.safe_dump(
            {"schema_version": 99, "code_manifest": {}, "params": {}, "deps": [], "outs": []}
        )
    )

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        assert stage_lock.read(foresee=None) is None

    assert "was written by a newer pivot" in caplog.text


def _instance_lock_data() -> LockData:
    """The lock of `p/pack@a`, an instance of the mapped `p/pack`, without `instance_of`."""
    identity = _id("p/pack@a")
    return LockData(
        code_manifest={"self:pack": "h"},
        params={"n": 1},
        dep_hashes={_id("p/plan", "a.yaml"): {"hash": "0123456789abcdef", "isexec": False}},
        output_hashes={identity: {"hash": "fedcba9876543210", "isexec": False}},
        output_paths={identity: "data/p/pack@a.yaml"},
    )


def test_an_instance_lock_records_instance_of_and_reads_it_back(tmp_path: Path) -> None:
    """`instance_of` names no cache object, so `pivot gc` reads the lock as it reads any."""
    stage_lock = lock.StageLock("p/pack@a", tmp_path)
    data = _instance_lock_data()
    data["instance_of"] = "p/pack"

    stage_lock.write(data)

    document = yaml.safe_load(stage_lock.path.read_text())
    assert document["instance_of"] == "p/pack"
    assert stage_lock.read(foresee=None) == data
    recorded = lock.recorded_hashes(document)
    assert isinstance(recorded, lock.RecordedHashes), recorded
    assert recorded.keys == {"0123456789abcdef", "fedcba9876543210"}


@pytest.mark.parametrize(
    "value", [3, None, ["p/pack"], {"name": "p/pack"}], ids=["int", "null", "list", "mapping"]
)
def test_an_instance_of_that_is_not_a_string_reads_as_no_field(
    tmp_path: Path, value: object
) -> None:
    """Such a lock names no mapped stage, and reads otherwise as it did."""
    stage_lock = lock.StageLock("p/pack@a", tmp_path)
    stage_lock.write(_instance_lock_data())
    document = yaml.safe_load(stage_lock.path.read_text())
    stage_lock.path.write_text(yaml.safe_dump({**document, "instance_of": value}))

    assert stage_lock.read(foresee=None) == _instance_lock_data()
    assert isinstance(lock.recorded_hashes({**document, "instance_of": value}), lock.RecordedHashes)


def test_record_instance_of_adds_the_field_and_changes_no_other_byte(tmp_path: Path) -> None:
    """A skipped instance whose lock lacks the field gets it; a lock that has it, or a stage
    that is no instance (None), is not written."""
    stage_lock = lock.StageLock("p/pack@a", tmp_path)
    stage_lock.write(_instance_lock_data())
    before = stage_lock.path.read_text()
    data = stage_lock.read(foresee=None)
    assert data is not None

    stage_lock.record_instance_of(data, None)
    unwritten = stage_lock.path.stat().st_ino
    stage_lock.record_instance_of(data, "p/pack")

    after = stage_lock.path.read_text()
    assert after.count("instance_of: p/pack\n") == 1, after
    assert after.replace("instance_of: p/pack\n", "") == before
    assert stage_lock.path.stat().st_ino != unwritten, "the lock was written"
    recorded = stage_lock.read(foresee=None)
    assert recorded is not None and "instance_of" in recorded, recorded
    assert recorded["instance_of"] == "p/pack"
    written = stage_lock.path.stat().st_ino
    stage_lock.record_instance_of(recorded, "p/pack")
    assert stage_lock.path.stat().st_ino == written, "a lock that has the field is left alone"


def test_record_instance_of_leaves_a_lock_an_older_pivot_wrote(tmp_path: Path) -> None:
    """Such a lock is left for its stage's next run, which writes this pivot's format."""
    stage_lock = lock.StageLock("p/pack@a", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(yaml.safe_dump(_helper_old_lock(path="data/p/pack@a.yaml")))
    before = stage_lock.path.read_bytes()
    data = stage_lock.read(warn_old_format=False, foresee=None)
    assert data is not None and "older_format" in data

    stage_lock.record_instance_of(data, "p/pack")

    assert stage_lock.path.read_bytes() == before


def test_record_instance_of_keeps_a_missing_bit_missing(tmp_path: Path) -> None:
    """A lock Pivot 0.14.0 wrote for an instance records its single files with no executable
    bit. Recording the instance's membership changes only that field: each file entry still has
    no bit, never a null or a false one, so the lock still reads as written before Pivot
    recorded bits."""
    stage_lock = lock.StageLock("p/pack@a", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    document: dict[str, object] = {
        "schema_version": 3,
        "code_manifest": {"self:pack": "h"},
        "params": {"n": 1},
        "deps": [{"producer": "p/plan", "key": "a.yaml", "hash": "0123456789abcdef"}],
        "outs": [{"key": None, "hash": "fedcba9876543210", "path": "data/p/pack@a.yaml"}],
    }
    stage_lock.path.write_text(yaml.safe_dump(document))
    data = stage_lock.read(foresee=None)
    assert data is not None

    stage_lock.record_instance_of(data, "p/pack")

    assert yaml.safe_load(stage_lock.path.read_text()) == {**document, "instance_of": "p/pack"}


def test_record_instance_of_logs_a_failed_write_and_raises_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mocker: MockerFixture
) -> None:
    stage_lock = lock.StageLock("p/pack@a", tmp_path)
    stage_lock.write(_instance_lock_data())
    before = stage_lock.path.read_bytes()
    data = stage_lock.read(foresee=None)
    assert data is not None
    mocker.patch.object(cache, "atomic_write_file", side_effect=OSError("disk full"))

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        stage_lock.record_instance_of(data, "p/pack")

    assert stage_lock.path.read_bytes() == before
    assert "that 'p/pack@a' is an instance of 'p/pack': disk full" in caplog.text


def _directory_lock_data(
    relpath: str, *, empty_dir: str | None = None
) -> tuple[LockData, dict[str, listing.HashedDirectory]]:
    """A directory output record and the listing bytes its lock writes."""
    identity = _id("p/stage", "o")
    hashed = _hashed_directory(
        [DirManifestEntry(relpath=relpath, hash="00112233445566ff", size=1, isexec=False)],
        [empty_dir] if empty_dir is not None else None,
    )
    return (
        LockData(
            code_manifest={"self:stage": "h"},
            params={},
            dep_hashes={},
            output_hashes={identity: hashed["record"]},
            output_paths={identity: "data/p/stage/o"},
        ),
        {hashed["record"]["hash"]: hashed},
    )


@pytest.mark.parametrize(
    "relpath",
    [
        pytest.param("Screenshot 2024-01-01 at 10.00.00\u202fAM.png", id="narrow-no-break-space"),
        pytest.param("caf\u00e9\u00a0menu.csv", id="no-break-space"),
        pytest.param("\u8cc7\u6599\u3000\u4e00\u89a7.png", id="ideographic-space"),
        pytest.param("team\u200dlead.csv", id="zero-width-joiner"),
        pytest.param("soft\u00adhyphen.csv", id="soft-hyphen"),
        pytest.param("\ufeffbom.csv", id="byte-order-mark"),
        pytest.param("line\u2028sep.csv", id="line-separator"),
        pytest.param("bidi\u202eoverride.csv", id="right-to-left-override"),
        pytest.param("iso\u2066late.csv", id="left-to-right-isolate"),
    ],
)
def test_lock_records_and_reads_a_member_name_with_any_character_outside_category_cc(
    relpath: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A space separator, a format character, a line separator or a character that reorders
    text is part of an ordinary file name (a macOS screenshot holds U+202F): the lock records any
    character outside Unicode category Cc without a warning and reads it back."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    data, hashed_dirs = _directory_lock_data(relpath)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        stage_lock.write(data, hashed_dirs=hashed_dirs)
        assert stage_lock.read(foresee=None) == data

    assert caplog.records == [], caplog.text


@pytest.mark.parametrize(
    "relpath",
    [
        pytest.param("a\tb.csv", id="tab"),
        pytest.param("x\x01y.csv", id="soh"),
        pytest.param("e\x1b[31mred.csv", id="esc"),
        pytest.param("d\x7fel.csv", id="del"),
        pytest.param("n\x85l.csv", id="nel"),
    ],
)
def test_lock_records_a_control_character_name_with_one_warning_and_reads_it_back(
    relpath: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A control character is recorded and read back, as on 0.5.2, with one warning that names
    the file under its output's path and says a later release will refuse it."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    data, hashed_dirs = _directory_lock_data(relpath)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        stage_lock.write(data, hashed_dirs=hashed_dirs)
        assert stage_lock.read(foresee=None) == data

    (record,) = caplog.records
    assert record.getMessage() == (
        f"Stage 'p/stage' records {'data/p/stage/o/' + relpath!r}, whose name holds a control "
        + "character; a later release will refuse such names, so rename it"
    )


def test_lock_write_names_every_control_character_name_in_one_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A member and an empty directory with control characters share one warning."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    data, hashed_dirs = _directory_lock_data("a\tb.csv", empty_dir="e\x1bmpty")

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        stage_lock.write(data, hashed_dirs=hashed_dirs)

    (record,) = caplog.records
    assert record.getMessage() == (
        "Stage 'p/stage' records 'data/p/stage/o/a\\tb.csv', 'data/p/stage/o/e\\x1bmpty', "
        + "whose names hold a control character; a later release will refuse such names, so "
        + "rename them"
    )


@pytest.mark.parametrize(
    ("relpath", "reason"),
    [
        pytest.param("b\\s.csv", "it contains a backslash", id="backslash"),
        pytest.param("nul\0.csv", "it contains a NUL byte", id="nul"),
        pytest.param("../escaped.csv", "it has an empty, '.' or '..' segment", id="traversal"),
        pytest.param("/abs.csv", "it is absolute", id="absolute"),
    ],
)
def test_lock_write_refuses_a_name_read_would_refuse_and_leaves_the_old_lock(
    relpath: str, reason: str, tmp_path: Path
) -> None:
    """Pivot never writes a lock its own read refuses: the write names the file and why, and
    the lock already on disk is kept."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    previous, previous_dirs = _directory_lock_data("plain.csv")
    stage_lock.write(previous, hashed_dirs=previous_dirs)
    rejected, rejected_dirs = _directory_lock_data(relpath)

    with pytest.raises(exceptions.InvalidPathError) as excinfo:
        stage_lock.write(rejected, hashed_dirs=rejected_dirs)

    shown = posixpath.join("data/p/stage/o", relpath)
    assert str(excinfo.value) == (f"Stage 'p/stage' cannot record {shown!r}: {reason}; rename it")
    assert stage_lock.read(foresee=None) == previous


def test_lock_write_names_a_dependency_member_with_its_dependency(tmp_path: Path) -> None:
    """A directory dependency's member is named with the dependency it belongs to."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    identity = _id("p/a", "parts")
    hashed = _hashed_directory(
        [DirManifestEntry(relpath="b\\s.csv", hash="00112233445566ff", size=1, isexec=False)]
    )

    with pytest.raises(exceptions.InvalidPathError) as excinfo:
        stage_lock.write(
            LockData(
                code_manifest={},
                params={},
                dep_hashes={identity: hashed["record"]},
                output_hashes={},
            ),
            hashed_dirs={hashed["record"]["hash"]: hashed},
            input_paths={identity: "data/raw/parts"},
        )

    assert str(excinfo.value) == (
        "Stage 'p/stage' cannot record 'b\\\\s.csv' in dependency 'p/a:parts': it contains a "
        + "backslash; rename it"
    )


def test_lock_read_accepts_every_written_field(tmp_path: Path) -> None:
    """The current schema accepts directory records and ignores unrelated old fields."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    document = {
        "schema_version": lock.SCHEMA_VERSION,
        "code_manifest": {"self:stage": "h"},
        "params": {"lr": 0.1, "nested": {"a": [1, 2]}},
        "deps": [],
        "outs": [],
        "records": {
            "deps": [{**_DEP, "display": "data/raw/a.csv", "size": 3}],
            "outs": [
                {"key": None, "listing": "fedcba9876543210", "size": 1, "nfiles": 1},
                {**_OUT, "key": "m", "tag": "metric", "size": 4},
            ],
        },
        "merkle_id": "abc",
    }
    stage_lock.path.write_text(yaml.safe_dump(document))

    result = stage_lock.read(foresee=None)

    assert result is not None
    assert result["params"] == {"lr": 0.1, "nested": {"a": [1, 2]}}
    assert result["output_hashes"][_id("p/stage")] == DirHash(
        hash="fedcba9876543210", size=1, nfiles=1
    )


def test_written_lock_outs_record_key_and_hash_only(tmp_path: Path) -> None:
    """Outs carry no constant `tag`; the pipeline, not the lock, knows an output's kind. A file
    entry records its key, its hash and its executable bit."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    data = LockData(
        code_manifest={"self:stage": "h"},
        params={},
        dep_hashes={_id("raw.csv"): FileHash(hash="0123456789abcdef", isexec=False)},
        output_hashes={_id("p/stage", "m"): FileHash(hash="fedcba9876543210", isexec=True)},
    )
    stage_lock.write(data)

    document = yaml.safe_load(stage_lock.path.read_text())

    assert document["schema_version"] == lock.SCHEMA_VERSION
    assert document["outs"] == [{"key": "m", "hash": "fedcba9876543210", "isexec": True}]
    assert document["deps"] == [
        {"producer": "raw.csv", "key": None, "hash": "0123456789abcdef", "isexec": False}
    ]
    assert stage_lock.read(foresee=None) == data


def test_written_lock_records_project_relative_output_path(tmp_path: Path) -> None:
    """A production lock records each output's workspace path in portable form."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    identity = _id("p/stage", "m")
    stage_lock.write(
        LockData(
            code_manifest={"self:stage": "h"},
            params={},
            dep_hashes={},
            output_hashes={identity: FileHash(hash="fedcba9876543210", isexec=False)},
            output_paths={identity: "data/p/stage/m.txt"},
        )
    )

    document = yaml.safe_load(stage_lock.path.read_text())
    parsed = stage_lock.read(foresee=None)

    assert document["outs"] == [
        {"key": "m", "hash": "fedcba9876543210", "isexec": False, "path": "data/p/stage/m.txt"}
    ]
    assert parsed is not None
    assert "output_paths" in parsed
    assert parsed["output_paths"] == {identity: "data/p/stage/m.txt"}


def test_lock_rejects_absolute_output_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A current-schema output path is validated and named in its warning."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(
        yaml.safe_dump(
            {
                "schema_version": lock.SCHEMA_VERSION,
                "code_manifest": {"self:stage": "h"},
                "params": {},
                "deps": [],
                "outs": [{**_OUT, "path": "/tmp/output.txt"}],
            }
        )
    )

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        assert stage_lock.read(foresee=None) is None

    (record,) = caplog.records
    assert str(stage_lock.path) in record.getMessage()
    assert (
        "outs[0].path: '/tmp/output.txt' is not a project-relative POSIX path"
        in record.getMessage()
    )


# ==============================================================================
# Directory outputs: lock display fields
# ==============================================================================


def test_lock_read_ignores_display_fields(set_project_root: Path) -> None:
    """Current-schema lock reads ignore display fields outside the directory record."""
    cache_dir = set_project_root / ".cache"
    stage_lock = lock.StageLock("dir_out_stage", cache_dir)

    stage_lock.path.parent.mkdir(parents=True, exist_ok=True)
    stage_lock.path.write_text(
        yaml.safe_dump(
            {
                "schema_version": lock.SCHEMA_VERSION,
                "code_manifest": {"self:dir_out_stage": "fingerprint"},
                "params": {},
                "deps": [],
                "outs": [],
                "records": {
                    "deps": [{**_DEP, "producer": "input", "display": "data/raw/input.csv"}],
                    "outs": [
                        {
                            "key": "results",
                            "listing": "0e0e0e0e0e0e0e0e",
                            "size": 100,
                            "nfiles": 1,
                            "tag": "directory",
                            "display": "results/",
                        }
                    ],
                },
            }
        )
    )

    result = stage_lock.read(foresee=None)

    assert result is not None
    assert result["dep_hashes"] == {_id("input"): FileHash(hash="0123456789abcdef", isexec=None)}
    assert result["output_hashes"] == {
        _id("dir_out_stage", "results"): DirHash(hash="0e0e0e0e0e0e0e0e", size=100, nfiles=1)
    }


def test_pipeline_prefixed_stage_name_creates_subdirectory(tmp_path: Path) -> None:
    """Pipeline-prefixed stage names (with /) create subdirectory lock files.

    When --all mode prefixes stage names as 'pipeline/stage', the lock file
    is stored at stages_dir/pipeline/stage.lock. This test verifies the
    full write/read roundtrip works and the subdirectory is created.
    """
    stage_lock = lock.StageLock("alpha/my_stage", tmp_path)
    data = LockData(
        code_manifest={"self:alpha/my_stage": "abc123"},
        params={"lr": 0.01},
        dep_hashes={},
        output_hashes={},
    )

    stage_lock.write(data)

    # Verify subdirectory structure
    expected_path = tmp_path / "alpha" / "my_stage.lock"
    assert expected_path.exists(), f"Expected lock file at {expected_path}"
    assert stage_lock.path == expected_path

    # Verify roundtrip read
    result = stage_lock.read(foresee=None)
    assert result is not None
    assert result["code_manifest"] == data["code_manifest"]
    assert result["params"] == data["params"]


# =============================================================================
# ArtifactIdentity-keyed lock roundtrip tests
# =============================================================================


def test_lock_roundtrip_identity_keys(tmp_path: Path) -> None:
    """LockData dep_hashes and output_hashes use ArtifactIdentity keys through roundtrip."""
    dep_hashes: dict[ArtifactIdentity, HashInfo] = {
        _id("input"): {"hash": "aaaaaaaaaaaaaaaa", "isexec": False},
        _id("features", "embeddings"): {"hash": "bbbbbbbbbbbbbbbb", "isexec": False},
    }
    output_hashes: dict[ArtifactIdentity, HashInfo] = {
        _id("train"): {"hash": "cccccccccccccccc", "isexec": False},
        _id("train", "metrics"): {"hash": "dddddddddddddddd", "isexec": False},
    }
    data = LockData(
        code_manifest={"self:train": "fp1"},
        params={"lr": 0.01},
        dep_hashes=dep_hashes,
        output_hashes=output_hashes,
    )
    stage_lock = lock.StageLock("train", tmp_path)
    stage_lock.write(data)
    loaded = stage_lock.read(foresee=None)

    assert loaded is not None
    # Keys must be ArtifactIdentity, not strings
    assert _id("input") in loaded["dep_hashes"]
    assert _id("features", "embeddings") in loaded["dep_hashes"]
    assert loaded["dep_hashes"][_id("input")]["hash"] == "aaaaaaaaaaaaaaaa"
    assert loaded["dep_hashes"][_id("features", "embeddings")]["hash"] == "bbbbbbbbbbbbbbbb"

    assert _id("train") in loaded["output_hashes"]
    assert _id("train", "metrics") in loaded["output_hashes"]
    assert loaded["output_hashes"][_id("train")]["hash"] == "cccccccccccccccc"
    assert loaded["output_hashes"][_id("train", "metrics")]["hash"] == "dddddddddddddddd"


def test_lock_roundtrip_dir_record_with_identity_keys(tmp_path: Path) -> None:
    """A directory lock keeps its record and writes its dependency listing."""
    identity = _id("data_dir")
    hashed = _hashed_directory(
        [DirManifestEntry(relpath="a.csv", hash="1111111111111111", size=100, isexec=False)]
    )
    data = LockData(
        code_manifest={},
        params={},
        dep_hashes={identity: hashed["record"]},
        output_hashes={},
    )
    stage_lock = lock.StageLock("consume", tmp_path)
    input_path = "data/raw/data_dir"
    input_listing = listing.input_listing_path(tmp_path, input_path)
    files_dir = tmp_path / "cache" / "files"
    stage_lock.write(
        data,
        hashed_dirs={hashed["record"]["hash"]: hashed},
        input_paths={identity: input_path},
        cache_dir=files_dir,
    )
    loaded = stage_lock.read(foresee=None)

    assert loaded is not None
    assert loaded["dep_hashes"][identity] == hashed["record"]
    assert (
        listing.read(input_listing, hashed["record"], None, view=workspace.DISK, published=None)
        == hashed["listing"]
    )
    assert (
        listing.read(None, hashed["record"], files_dir, view=workspace.DISK, published=None)
        == hashed["listing"]
    )


def test_lock_writes_listings_for_directory_deps_and_outs_before_the_lock(tmp_path: Path) -> None:
    """Directory members and empty dirs live in listings, written before their lock."""
    dep_identity = _id("upstream")
    out_identity = _id("consume")
    hashed = _hashed_directory(
        [DirManifestEntry(relpath="a.csv", hash="1111111111111111", size=100, isexec=False)],
        ["bundle/classifier_source", "logs"],
    )
    data = LockData(
        code_manifest={},
        params={},
        dep_hashes={dep_identity: hashed["record"]},
        output_hashes={out_identity: hashed["record"]},
    )
    stage_lock = lock.StageLock("consume", tmp_path)
    input_path = "data/raw/upstream"
    output_listing = stage_lock.output_listing_path(out_identity)
    input_listing = listing.input_listing_path(tmp_path, input_path)

    written = stage_lock.write(
        data,
        hashed_dirs={hashed["record"]["hash"]: hashed},
        input_paths={dep_identity: input_path},
    )
    loaded = stage_lock.read(foresee=None)

    assert written == [output_listing, input_listing, stage_lock.path]
    assert loaded is not None
    assert loaded["dep_hashes"][dep_identity] == hashed["record"]
    assert loaded["output_hashes"][out_identity] == hashed["record"]
    assert (
        listing.read(output_listing, hashed["record"], None, view=workspace.DISK, published=None)
        == hashed["listing"]
    )
    assert (
        listing.read(input_listing, hashed["record"], None, view=workspace.DISK, published=None)
        == hashed["listing"]
    )


def test_lock_rewrite_reads_a_directory_it_did_not_hash_from_the_committed_listing(
    tmp_path: Path,
) -> None:
    """A run-cache hit records a directory this run did not list, and the cache may have lost
    its listing object: the lock writer takes the committed listing beside the lock."""
    identity = _id("p/stage")
    hashed = _hashed_directory(
        [DirManifestEntry(relpath="a.csv", hash="1111111111111111", size=100, isexec=False)]
    )
    data = LockData(
        code_manifest={}, params={}, dep_hashes={}, output_hashes={identity: hashed["record"]}
    )
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.write(data, hashed_dirs={hashed["record"]["hash"]: hashed})
    stage_lock.path.unlink()

    written = stage_lock.write(data, cache_dir=tmp_path / "empty-cache" / "files")

    assert written == [stage_lock.output_listing_path(identity), stage_lock.path]
    loaded = stage_lock.read(foresee=None)
    assert loaded is not None
    assert loaded["output_hashes"][identity] == hashed["record"]


def test_written_lock_records_directory_size_file_count_and_listing(tmp_path: Path) -> None:
    """A directory output records only its hash, total size, and file count in its lock."""
    entry = DirManifestEntry(relpath="a.csv", hash="1111111111111111", size=100, isexec=False)
    hashed = _hashed_directory([entry])
    identity = _id("p/stage")
    stage_lock = lock.StageLock("p/stage", tmp_path)
    output_listing = stage_lock.output_listing_path(identity)
    written = stage_lock.write(
        LockData(
            code_manifest={},
            params={},
            dep_hashes={},
            output_hashes={identity: hashed["record"]},
        ),
        hashed_dirs={hashed["record"]["hash"]: hashed},
    )

    document = yaml.safe_load(stage_lock.path.read_text())

    assert written == [output_listing, stage_lock.path]
    assert document["schema_version"] == lock.SCHEMA_VERSION
    record = hashed["record"]
    assert document["deps"] == [] and document["outs"] == []
    assert document["records"] == {
        "deps": [],
        "outs": [
            {
                "key": None,
                "listing": record["hash"],
                "size": record["size"],
                "nfiles": record["nfiles"],
            }
        ],
    }
    assert (
        listing.read(output_listing, hashed["record"], None, view=workspace.DISK, published=None)
        == hashed["listing"]
    )


def test_a_lock_that_records_only_files_keeps_them_where_older_pivots_read_them(
    tmp_path: Path,
) -> None:
    """Only a lock that records a directory moves its entries under ``records``; a released
    pivot reads a file-only lock's ``deps`` and ``outs`` as before."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    data = LockData(
        code_manifest={},
        params={},
        dep_hashes={_id("p/a"): FileHash(hash="0123456789abcdef", isexec=False)},
        output_hashes={_id("p/stage", "o"): FileHash(hash="fedcba9876543210", isexec=True)},
    )
    stage_lock.write(data)

    document = yaml.safe_load(stage_lock.path.read_text())

    assert "records" not in document
    assert document["deps"] == [
        {"producer": "p/a", "key": None, "hash": "0123456789abcdef", "isexec": False}
    ]
    assert document["outs"] == [{"key": "o", "hash": "fedcba9876543210", "isexec": True}]
    assert stage_lock.read(foresee=None) == data


def test_lock_keeps_its_old_listing_when_lock_serialization_fails(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    identity = _id("p/stage")
    previous = _hashed_directory(
        [DirManifestEntry(relpath="old.csv", hash="1111111111111111", size=1, isexec=False)]
    )
    replacement = _hashed_directory(
        [DirManifestEntry(relpath="new.csv", hash="2222222222222222", size=1, isexec=False)]
    )
    stage_lock = lock.StageLock("p/stage", tmp_path)
    old_data = LockData(
        code_manifest={},
        params={},
        dep_hashes={},
        output_hashes={identity: previous["record"]},
    )
    stage_lock.write(old_data, hashed_dirs={previous["record"]["hash"]: previous})

    mocker.patch("yaml.dump", side_effect=RuntimeError("dump failed"), autospec=True)
    with pytest.raises(RuntimeError, match="dump failed"):
        stage_lock.write(
            LockData(
                code_manifest={},
                params={},
                dep_hashes={},
                output_hashes={identity: replacement["record"]},
            ),
            hashed_dirs={replacement["record"]["hash"]: replacement},
        )

    assert stage_lock.read(foresee=None) == old_data
    assert (
        listing.read(
            stage_lock.output_listing_path(identity),
            previous["record"],
            None,
            view=workspace.DISK,
            published=None,
        )
        == previous["listing"]
    )


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param(
            OutEntry(key=None, hash="fedcba9876543210"),
            FileHash(hash="fedcba9876543210", isexec=None),
            id="file",
        ),
        pytest.param(
            OutEntry(key=None, hash="fedcba9876543210", size=1),
            FileHash(hash="fedcba9876543210", isexec=None),
            id="file-with-size",
        ),
        pytest.param(
            OutEntry(key=None, hash="fedcba9876543210", isexec=True),
            FileHash(hash="fedcba9876543210", isexec=True),
            id="executable-file",
        ),
        pytest.param(
            DepEntry(producer="p/a", key=None, hash="fedcba9876543210", isexec=False),
            FileHash(hash="fedcba9876543210", isexec=False),
            id="file-without-the-bit",
        ),
        pytest.param(
            OutEntry(key=None, hash="fedcba9876543210", size=1, nfiles=1),
            DirHash(hash="fedcba9876543210", size=1, nfiles=1),
            id="directory",
        ),
        pytest.param(
            DepEntry(producer="p/a", key=None, hash="fedcba9876543210", size=0, nfiles=0),
            DirHash(hash="fedcba9876543210", size=0, nfiles=0),
            id="empty-directory",
        ),
    ],
)
def test_entry_hash_info_uses_file_count_to_identify_a_directory(
    entry: DepEntry | OutEntry, expected: HashInfo
) -> None:
    """Only nfiles identifies a directory entry; its members are in its listing. A file entry's
    executable bit reads as it is recorded, and as None for an entry that records none (a lock
    written before Pivot recorded the bit)."""
    assert lock.entry_hash_info(entry) == expected


# --- find_orphaned_locks ---


def test_find_orphaned_locks_empty_dir(tmp_path: Path) -> None:
    stages_dir = tmp_path / "stages"
    stages_dir.mkdir()
    assert lock.find_orphaned_locks(stages_dir, {"train", "test"}, workspace.DISK) == []


def test_find_orphaned_locks_nonexistent_dir(tmp_path: Path) -> None:
    assert lock.find_orphaned_locks(tmp_path / "nope", {"train"}, workspace.DISK) == []


@pytest.mark.parametrize(
    "view",
    [
        pytest.param(workspace.DISK, id="the-run"),
        pytest.param(workspace.Foreseen.empty(), id="a-prediction"),
    ],
)
def test_a_stages_dir_path_holding_a_nul_byte_holds_no_lock_files(
    tmp_path: Path, view: state_dir_mod.View
) -> None:
    """A configured stages directory whose path holds a NUL byte, which no directory's path can,
    cannot be listed: it holds no lock file and no orphaned file, as a missing one holds none."""
    stages_dir = tmp_path / "sta\0ges"

    assert lock.stage_lock_files(stages_dir, view) == {}
    assert lock.find_orphaned_locks(stages_dir, {"train"}, view) == []


def test_find_orphaned_locks_all_registered(tmp_path: Path) -> None:
    stages_dir = tmp_path / "stages"
    stages_dir.mkdir()
    (stages_dir / "train.lock").touch()
    (stages_dir / "test.lock").touch()
    assert lock.find_orphaned_locks(stages_dir, {"train", "test"}, workspace.DISK) == []


def test_find_orphaned_locks_detects_orphans(tmp_path: Path) -> None:
    stages_dir = tmp_path / "stages"
    stages_dir.mkdir()
    (stages_dir / "train.lock").touch()
    (stages_dir / "old_stage.lock").touch()
    (stages_dir / "renamed@legacy.lock").touch()

    orphans = lock.find_orphaned_locks(stages_dir, {"train"}, workspace.DISK)
    assert orphans == ["old_stage", "renamed@legacy"]


def test_find_orphaned_locks_nested_directories(tmp_path: Path) -> None:
    stages_dir = tmp_path / "stages"
    (stages_dir / "base").mkdir(parents=True)
    (stages_dir / "base" / "base_train.lock").touch()
    (stages_dir / "base" / "base_test.lock").touch()
    (stages_dir / "old_root_stage.lock").touch()

    orphans = lock.find_orphaned_locks(
        stages_dir, {"base/base_train", "base/base_test"}, workspace.DISK
    )
    assert orphans == ["old_root_stage"]


@pytest.mark.parametrize(
    ("entry", "reported"),
    [
        pytest.param("old.lock", "old", id="lock"),
        pytest.param("old.incremental", "old.incremental", id="restart-proof"),
        pytest.param("old=out.listing", "old=out.listing", id="listing"),
    ],
)
def test_find_orphaned_locks_reads_a_link_into_a_removed_output_as_absent(
    tmp_path: Path, entry: str, reported: str
) -> None:
    """A stages-directory file that is a symlink into an output the run removes first (an old
    instance's ``data/S@a``) dangles once the removal ran: the run's report then names nothing,
    and the report a prediction reads through the view of that removal names nothing either."""
    stages_dir = tmp_path / ".pivot" / "stages"
    stages_dir.mkdir(parents=True)
    removed = tmp_path / "data" / "S@a"
    removed.mkdir(parents=True)
    (removed / entry).write_text("")
    (stages_dir / entry).symlink_to(f"../../data/S@a/{entry}")
    view = workspace.Foreseen.empty()
    view.remove([removed])

    before = lock.find_orphaned_locks(stages_dir, set[str](), workspace.DISK)
    foreseen = lock.find_orphaned_locks(stages_dir, set[str](), view)
    shutil.rmtree(removed)
    after = lock.find_orphaned_locks(stages_dir, set[str](), workspace.DISK)

    assert before == [reported]
    assert foreseen == after == []


def test_instance_files_read_a_lock_link_into_a_removed_output_as_absent(tmp_path: Path) -> None:
    """``T@x``'s lock is a symlink to a copy inside ``data/S@a``, an output the run removes
    before it expands ``T``: the run's orphan scan then finds no file of ``T@x``, and the scan a
    prediction makes through the view of that removal finds none either."""
    stages_dir = tmp_path / ".pivot" / "stages"
    stages_dir.mkdir(parents=True)
    removed = tmp_path / "data" / "S@a"
    removed.mkdir(parents=True)
    (removed / "Tx.lock").write_text("")
    link = stages_dir / "T@x.lock"
    link.symlink_to("../../data/S@a/Tx.lock")
    view = workspace.Foreseen.empty()
    view.remove([removed])

    before = lock.instance_files([stages_dir], {"T"}, workspace.DISK)
    foreseen = lock.instance_files([stages_dir], {"T"}, view)
    shutil.rmtree(removed)
    after = lock.instance_files([stages_dir], {"T"}, workspace.DISK)

    assert before == {"T@x": [link]}
    assert foreseen == after == {}


def _helper_lock_without_code(code: str) -> LockData:
    """The lock of a stage with no dependency or output whose code manifest records ``code``."""
    return LockData(code_manifest={"self:b": code}, params={}, dep_hashes={}, output_hashes={})


def _helper_decided(root: Path, state_dir: Path, view: state_dir_mod.View) -> tuple[str, str, Path]:
    """The outcome and reason of the decision of stage ``p/b`` (no dependency, no output, its
    code recorded as ``now``) in project ``root``, whose state directory is ``state_dir``, made
    reading the workspace through ``view``, and the lock file it read."""
    step = decision_inputs.Step(
        "p/b",
        store=store.WorkspaceStore(root, "pipe", {}),
        state_dir=state_dir,
        project_root=root,
        force=False,
    )
    stage = skip.DecisionStage(
        name="p/b",
        fingerprint={"self:b": "now"},
        params_instance=None,
        overrides=None,
        deps={},
        outs=[],
        incremental=False,
        unsafe_fingerprint=False,
        instance_of=None,
    )
    published = cache.Published(state_dir / "cache" / "files")
    decided = step.decide(
        stage,
        lambda: None,
        tracked=explain.UNTRACKED,
        published=published,
        foresee=lock.ForeseenStores(published, view)
        if isinstance(view, workspace.Foreseen)
        else None,
    )
    return decided.decision.outcome, decided.decision.reason, decided.stage_lock.read_path


@pytest.mark.usefixtures("set_project_root")
def test_a_decision_reads_its_lock_link_into_a_removed_output_as_absent(tmp_path: Path) -> None:
    """``p/b``'s own lock is a symlink to a matching copy inside ``data/S@a``, an output the run
    removes before any stage: the run's decision then finds no lock and runs the stage, and the
    decision a prediction makes through the view of that removal runs it too."""
    removed = tmp_path / "data" / "S@a"
    lock.StageLock("b", removed).write(_helper_lock_without_code("now"))
    stages_dir = tmp_path / ".pivot" / "stages"
    (stages_dir / "p").mkdir(parents=True)
    (stages_dir / "p" / "b.lock").symlink_to("../../../data/S@a/b.lock")
    view = workspace.Foreseen.empty()
    view.remove([removed])

    foreseen = _helper_decided(tmp_path, tmp_path / ".pivot", view)
    shutil.rmtree(removed)
    ran = _helper_decided(tmp_path, tmp_path / ".pivot", workspace.DISK)

    assert foreseen == ran == ("run", "No previous run", stages_dir / "p" / "b.lock")


def test_a_decision_takes_the_other_lock_where_its_current_lock_links_into_a_removed_output(
    moving_state_root: Path,
) -> None:
    """While ``core.state_dir`` moves the state from ``.pivot`` to ``.state``, ``p/b`` keeps a
    lock in each: the ``.state`` one, current while both stand, is a symlink to a matching copy
    inside ``data/S@a``, an output the run removes before any stage, and the ``.pivot`` one
    records older code. Once the removal ran, the ``.state`` lock dangles, so the run's decision
    reads the ``.pivot`` lock and runs the stage for its code; the decision a prediction makes
    through the view of that removal reads that lock and runs it too."""
    root = moving_state_root
    removed = root / "data" / "S@a"
    lock.StageLock("b", removed).write(_helper_lock_without_code("now"))
    lock.StageLock("p/b", root / ".pivot" / "stages").write(_helper_lock_without_code("older"))
    configured = root / ".state" / "stages"
    (configured / "p").mkdir(parents=True)
    (configured / "p" / "b.lock").symlink_to("../../../data/S@a/b.lock")
    view = workspace.Foreseen.empty()
    view.remove([removed])

    foreseen = _helper_decided(root, root / ".state", view)
    shutil.rmtree(removed)
    ran = _helper_decided(root, root / ".state", workspace.DISK)

    assert foreseen == ran
    assert ran[0] == "run"
    assert ran[2] == root / ".pivot" / "stages" / "p" / "b.lock"


@pytest.mark.parametrize(
    ("warn", "notices"), [pytest.param(True, 1, id="warn"), pytest.param(False, 0, id="quiet")]
)
def test_a_lock_read_through_without_a_word_gives_no_legacy_state_directory_notice(
    moving_state_root: Path, caplog: pytest.LogCaptureFixture, warn: bool, notices: int
) -> None:
    """``p/b``'s only lock is in ``.pivot`` while ``core.state_dir`` names ``.state``. A read of
    it through the view (``read_through``) with ``warn`` names the fall back to ``.pivot`` once
    (``state_dir.report_legacy_state_dir``); one without, for a stage the command neither runs
    nor shows, says nothing, and reads the same lock."""
    root = moving_state_root
    lock.StageLock("p/b", root / ".pivot" / "stages").write(_helper_lock_without_code("older"))
    token = state_dir_mod.begin_invocation(report=True)
    try:
        with caplog.at_level(logging.WARNING):
            read = lock.StageLock("p/b", root / ".state" / "stages").read_through(
                workspace.DISK, published=None, warn=warn
            )
    finally:
        state_dir_mod.end_invocation(token)

    assert read == _helper_lock_without_code("older")
    legacy = [record for record in caplog.records if "core.state_dir is" in record.getMessage()]
    assert len(legacy) == notices, caplog.text


def test_a_stage_lock_read_through_a_view_reads_a_link_into_a_removed_output_as_absent(
    tmp_path: Path,
) -> None:
    """A stage's lock that is a symlink into an output the run removes first reads as missing
    through the view of that removal, as the disk's read after the removal does; read before it,
    the disk gives the copy's data."""
    removed = tmp_path / "data" / "S@a"
    lock.StageLock("b", removed).write(_helper_lock_without_code("now"))
    stages_dir = tmp_path / ".pivot" / "stages"
    stages_dir.mkdir(parents=True)
    (stages_dir / "b.lock").symlink_to("../../data/S@a/b.lock")
    stage_lock = lock.StageLock("b", stages_dir)
    view = workspace.Foreseen.empty()
    view.remove([removed])

    before = stage_lock.read(foresee=None)
    foreseen = stage_lock.read_through(view, published=None)
    shutil.rmtree(removed)
    after = stage_lock.read(foresee=None)

    assert before == _helper_lock_without_code("now")
    assert foreseen is after is None


def _helper_valid_lock(path: Path) -> None:
    lock.StageLock(path.stem, path.parent).write(_helper_lock_without_code("now"))


def _helper_unparseable_lock(path: Path) -> None:
    path.write_bytes(b"outs: [unclosed\n")


def _helper_undecodable_lock(path: Path) -> None:
    path.write_bytes(b"outs: \xff\n")


def _helper_directory_lock(path: Path) -> None:
    path.mkdir()


def _helper_no_lock(path: Path) -> None:
    del path


def _helper_read_ending(
    stage_lock: lock.StageLock, view: state_dir_mod.View, caplog: pytest.LogCaptureFixture
) -> tuple[object, list[str]]:
    """How ``stage_lock``'s read through ``view`` ends, its lock's path written ``<lock>``: the
    data, or the class, number and file of the error it raises, beside the warnings it gives."""
    caplog.clear()
    shown = str(stage_lock.path)
    try:
        ending: object = stage_lock.read_through(view, published=None)
    except OSError as error:
        ending = (type(error), error.errno, str(error.filename).replace(shown, "<lock>"))
    return ending, [message.replace(shown, "<lock>") for message in caplog.messages]


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(_helper_valid_lock, id="valid"),
        pytest.param(_helper_unparseable_lock, id="unparseable"),
        pytest.param(_helper_undecodable_lock, id="not-utf-8"),
        pytest.param(_helper_directory_lock, id="a-directory"),
        pytest.param(_helper_no_lock, id="missing"),
    ],
)
def test_a_lock_read_on_the_disk_ends_as_its_read_through_an_empty_view(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, place: Callable[[Path], None]
) -> None:
    """The run's read of a lock on the disk (``workspace.DISK``, which reads the file itself) and
    a read of the same bytes through a view that records no write of the run (an empty
    ``workspace.Foreseen``, which reads them through ``workspace.read_bytes``) end alike: the
    same data, the same warning word for word, or the same error with its number and file."""
    stages_dir = tmp_path / ".pivot" / "stages"
    stages_dir.mkdir(parents=True)
    on_disk = lock.StageLock("a", stages_dir)
    through_view = lock.StageLock("b", stages_dir)
    place(on_disk.path)
    place(through_view.path)

    assert _helper_read_ending(on_disk, workspace.DISK, caplog) == _helper_read_ending(
        through_view, workspace.Foreseen.empty(), caplog
    )


# =============================================================================
# Locks read from git history or another repository
# =============================================================================


def _helper_old_lock(**outs_entry: object) -> dict[str, object]:
    return {
        "schema_version": 2,
        "code_manifest": {"self:f": "abc"},
        "params": {},
        "deps": [{"producer": "src", "key": None, "hash": "0123456789abcdef"}],
        "outs": [{"key": None, "hash": "fedcba9876543210", **outs_entry}],
    }


def test_parse_committed_reads_this_format_with_no_inline_listings() -> None:
    document: dict[str, object] = {**_helper_old_lock(), "schema_version": lock.SCHEMA_VERSION}

    parsed = lock.parse_committed(document)

    assert isinstance(parsed, lock.CommittedLock)
    assert parsed.data == document
    assert parsed.listings == {}


def test_parse_committed_reads_an_older_lock_keeping_its_file_entries() -> None:
    parsed = lock.parse_committed(_helper_old_lock(path="data/p/out.txt"))

    assert isinstance(parsed, lock.CommittedLock)
    assert parsed.data["schema_version"] == lock.SCHEMA_VERSION
    assert parsed.data["outs"] == [
        {"key": None, "hash": "fedcba9876543210", "path": "data/p/out.txt"}
    ]
    assert parsed.data["deps"] == [{"producer": "src", "key": None, "hash": "0123456789abcdef"}]


def test_parse_committed_names_an_unsafe_path_in_an_older_lock() -> None:
    parsed = lock.parse_committed(_helper_old_lock(path="../outside"))

    assert isinstance(parsed, lock.UnsafeLockPath)


def test_parse_committed_refuses_a_malformed_older_inline_listing() -> None:
    parsed = lock.parse_committed(
        _helper_old_lock(manifest=[{"relpath": "a", "hash": "short", "size": 1, "isexec": False}])
    )

    assert parsed is None


# =============================================================================
# A lock write while `core.state_dir` moves the state
# =============================================================================


def _helper_plan_lock_data(hashed: listing.HashedDirectory) -> LockData:
    """`p/plan`'s lock, recording directory ``hashed`` as its output."""
    identity = _id("p/plan")
    return LockData(
        code_manifest={"self:plan": "h"},
        params={},
        dep_hashes={},
        output_hashes={identity: hashed["record"]},
        output_paths={identity: "data/p/plan"},
    )


def _helper_plan_locks_in_both_stages_dirs(
    root: Path,
) -> tuple[listing.HashedDirectory, listing.HashedDirectory]:
    """`p/plan`'s lock in project ``root``'s `.pivot/stages`, recording directory ``current``
    (a.yaml and c.yaml) with its listing beside it, and an older lock in `.state/stages`,
    recording directory ``older`` (a.yaml, b.yaml and c.yaml) with its listing beside it;
    returns ``(current, older)``."""
    current = _hashed_directory(
        [
            DirManifestEntry(relpath="a.yaml", hash="1111111111111111", size=10, isexec=False),
            DirManifestEntry(relpath="c.yaml", hash="3333333333333333", size=9, isexec=False),
        ]
    )
    older = _hashed_directory(
        [
            DirManifestEntry(relpath="a.yaml", hash="1111111111111111", size=10, isexec=False),
            DirManifestEntry(relpath="b.yaml", hash="2222222222222222", size=9, isexec=False),
            DirManifestEntry(relpath="c.yaml", hash="3333333333333333", size=9, isexec=False),
        ]
    )
    lock.StageLock("p/plan", root / ".pivot" / "stages").write(
        _helper_plan_lock_data(current), hashed_dirs={current["record"]["hash"]: current}
    )
    lock.StageLock("p/plan", root / ".state" / "stages").write(
        _helper_plan_lock_data(older), hashed_dirs={older["record"]["hash"]: older}
    )
    return current, older


@pytest.fixture
def moving_state_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project, which this process works in, whose `core.state_dir` moves the state from
    `.pivot` to `.state`."""
    root = tmp_path.resolve()
    monkeypatch.setattr(project, "_project_root_cache", root)
    (root / ".pivot").mkdir()
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: .state\n")
    return root


@contextlib.contextmanager
def _helper_run_that_wrote_the_plan_lock_in_pivot(root: Path) -> Generator[None]:
    """A run under way in project ``root`` that wrote `p/plan`'s lock in `.pivot`: that lock is
    current."""
    token = state_dir_mod.begin_invocation(report=False)
    try:
        lock.record_lock_written("p/plan", root / ".pivot")
        yield
    finally:
        state_dir_mod.end_invocation(token)


def _helper_written_listing(
    stages_dir: Path, caplog: pytest.LogCaptureFixture
) -> dict[str, object]:
    """The listing of `p/plan` in stages directory ``stages_dir``, and each warning logged."""
    return {
        "listing": (stages_dir / "p" / "plan=.listing").read_bytes(),
        "warnings": [
            record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING
        ],
    }


def test_a_lock_write_takes_a_listing_it_did_not_hash_from_beside_the_current_lock(
    moving_state_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A run-cache restore writes a stage's lock for a directory the run did not list, so the
    write takes that directory's listing from a committed file or the cache. While
    `core.state_dir` moves the state from `.pivot` to `.state`, the stage's current lock can be
    its `.pivot` one, with its listing beside it, while `.state/stages` keeps an older lock and
    the listing of another directory. The write takes the listing beside the current lock,
    writes it in the configured stages directory, beside the lock it writes there, and warns
    nothing, though the cache holds no copy of that listing."""
    root = moving_state_root
    current, _ = _helper_plan_locks_in_both_stages_dirs(root)
    configured = root / ".state" / "stages"

    with _helper_run_that_wrote_the_plan_lock_in_pivot(root):
        lock.StageLock("p/plan", configured).write(
            _helper_plan_lock_data(current),
            hashed_dirs={},
            cache_dir=root / ".state" / "cache" / "files",
        )

    assert _helper_written_listing(configured, caplog) == {
        "listing": current["data"],
        "warnings": [],
    }


@pytest.mark.parametrize(
    "in_the_cache",
    [pytest.param(True, id="listing-in-the-cache"), pytest.param(False, id="no-cache-copy")],
)
def test_a_lock_write_passes_over_the_listing_of_another_record_beside_the_current_lock(
    moving_state_root: Path, caplog: pytest.LogCaptureFixture, in_the_cache: bool
) -> None:
    """A run-cache restore of an older run's record writes a stage's lock for a directory the
    run did not list; the worker reads the stage's lock before that restore, as this test does.
    While `core.state_dir` moves the state from `.pivot` to `.state`, the listing beside the
    stage's current `.pivot` lock can belong to another record: it belongs to the lock this
    write supersedes, so the write passes over it and warns nothing. The write's own target in
    `.state/stages` holds the listing that hashes to the record, and the write takes it, whether
    or not the cache holds a copy. After the write, `StageLock.output_listing_path` names the
    listing in `.state/stages`, beside the lock the write wrote, no longer the one beside the
    `.pivot` lock the read took."""
    root = moving_state_root
    _, older = _helper_plan_locks_in_both_stages_dirs(root)
    configured = root / ".state" / "stages"
    cache_dir = root / ".state" / "cache" / "files"
    if in_the_cache:
        listing.store_object(cache_dir, older["record"]["hash"], older["data"])

    with _helper_run_that_wrote_the_plan_lock_in_pivot(root):
        stage_lock = lock.StageLock("p/plan", configured)
        stage_lock.read(foresee=None)
        listing_path_after_read = stage_lock.output_listing_path(_id("p/plan"))
        stage_lock.write(_helper_plan_lock_data(older), hashed_dirs={}, cache_dir=cache_dir)
        listing_path_after_write = stage_lock.output_listing_path(_id("p/plan"))

    assert {
        **_helper_written_listing(configured, caplog),
        "listing_path_after_read": listing_path_after_read,
        "listing_path_after_write": listing_path_after_write,
    } == {
        "listing": older["data"],
        "warnings": [],
        "listing_path_after_read": root / ".pivot" / "stages" / "p" / "plan=.listing",
        "listing_path_after_write": configured / "p" / "plan=.listing",
    }


def test_a_lock_write_refuses_a_listing_beside_the_current_lock_that_collides_with_the_cache(
    moving_state_root: Path,
) -> None:
    """While `core.state_dir` moves the state from `.pivot` to `.state`, a lock write passes over
    the listing beside the stage's current `.pivot` lock without a word when its bytes do not
    hash to the record; bytes that hash to it but differ from the cache's object at that hash are
    an XXH64 collision, which the write refuses as every listing read does. It refuses while it
    reads its listings, so it writes nothing in `.state/stages`, not even the listing of another
    output that the run did list."""
    root = moving_state_root
    _, older = _helper_plan_locks_in_both_stages_dirs(root)
    configured = root / ".state" / "stages"
    cache_dir = root / ".state" / "cache" / "files"
    # The forgery lists `older`'s files, the last renamed, so only the collision check tells it
    # from `older`'s listing.
    *kept, last = older["listing"]["files"]
    (root / ".pivot" / "stages" / "p" / "plan=.listing").write_bytes(
        xxh64_forge.forge_listing(
            older["record"]["hash"], files=[dict(entry) for entry in kept], extra=dict(last)
        )
    )
    listing.store_object(cache_dir, older["record"]["hash"], older["data"])
    older_lock = (configured / "p" / "plan.lock").read_bytes()
    # An output this run listed, written before `p/plan`'s directory in the write's loop.
    listed = _hashed_directory(
        [DirManifestEntry(relpath="d.yaml", hash="4444444444444444", size=8, isexec=False)]
    )
    first, plan = _id("p/plan", "listed"), _id("p/plan")
    data = LockData(
        code_manifest={"self:plan": "h"},
        params={},
        dep_hashes={},
        output_hashes={first: listed["record"], plan: older["record"]},
        output_paths={first: "data/p/listed", plan: "data/p/plan"},
    )

    with (
        _helper_run_that_wrote_the_plan_lock_in_pivot(root),
        pytest.raises(exceptions.CorruptListingError, match="XXH64 collision"),
    ):
        lock.StageLock("p/plan", configured).write(
            data, hashed_dirs={listed["record"]["hash"]: listed}, cache_dir=cache_dir
        )

    assert {
        "listed": listing.output_listing_path(configured, first).exists(),
        "plan": (configured / "p" / "plan=.listing").read_bytes() == older["data"],
        "lock": (configured / "p" / "plan.lock").read_bytes() == older_lock,
    } == {"listed": False, "plan": True, "lock": True}


def test_a_second_lock_write_takes_a_listing_from_beside_the_lock_the_first_wrote(
    moving_state_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A `StageLock` that no read chose a lock for, written twice, takes the listing its second
    write did not hash from beside the lock its first write wrote in the configured stages
    directory, keeps it there and warns nothing, though the cache holds no copy of it. While
    `core.state_dir` moves the state from `.pivot` to `.state`, the run under way can still take
    the stage's `.pivot` lock, beside the listing of another directory, as current."""
    root = moving_state_root
    in_pivot = _hashed_directory(
        [
            DirManifestEntry(relpath="a.yaml", hash="1111111111111111", size=10, isexec=False),
            DirManifestEntry(relpath="b.yaml", hash="2222222222222222", size=9, isexec=False),
        ]
    )
    written = _hashed_directory(
        [
            DirManifestEntry(relpath="a.yaml", hash="1111111111111111", size=10, isexec=False),
            DirManifestEntry(relpath="c.yaml", hash="3333333333333333", size=9, isexec=False),
        ]
    )
    configured = root / ".state" / "stages"
    lock.StageLock("p/plan", root / ".pivot" / "stages").write(
        _helper_plan_lock_data(in_pivot), hashed_dirs={in_pivot["record"]["hash"]: in_pivot}
    )

    with _helper_run_that_wrote_the_plan_lock_in_pivot(root):
        stage_lock = lock.StageLock("p/plan", configured)
        stage_lock.write(
            _helper_plan_lock_data(written), hashed_dirs={written["record"]["hash"]: written}
        )
        stage_lock.write(
            _helper_plan_lock_data(written),
            hashed_dirs={},
            cache_dir=root / ".state" / "cache" / "files",
        )

    assert _helper_written_listing(configured, caplog) == {
        "listing": written["data"],
        "warnings": [],
    }


@pytest.mark.parametrize("reader", ["load", "committed"])
def test_stage_lock_load_and_committed_deep_yaml_under_safeloader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reader: str
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    stage_lock = lock.StageLock("p/s", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    content = recursion_gc_cases._helper_storage_yaml(550).encode()
    stage_lock.path.write_bytes(content)
    if reader == "load":
        assert stage_lock.read(foresee=None) is None
        assert caplog.messages == [
            f"Failed to parse lock file {stage_lock.path}: YAML is nested too deep"
        ]
    else:
        info = stage_lock.path.stat()
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns)
        assert lock._LockFile(stage_lock.path, identity, workspace.DISK, None).committed() is None
    deep_input_support.assert_no_generic_report(caplog.text)
    assert stage_lock.path.read_bytes() == content


def _helper_unsafe_lock(output_path: str) -> str:
    """A current-schema lock whose output path is not project-relative."""
    return yaml.safe_dump(
        {
            "schema_version": lock.SCHEMA_VERSION,
            "code_manifest": {"self:stage": "h"},
            "params": {},
            "deps": [],
            "outs": [{**_OUT, "path": output_path}],
        }
    )


def _helper_rewrite(path: Path, text: str) -> None:
    """Write ``text`` at ``path`` with a modification time a second past the old one, so the
    file reads as changed whatever the file system's time resolution."""
    mtime_ns = path.stat().st_mtime_ns + 1_000_000_000
    path.write_text(text)
    os.utime(path, ns=(mtime_ns, mtime_ns))


# Each warning a lock read gives: the lock as first written, as written again, and what the
# warning says
_WARNED_LOCKS = [
    pytest.param("deps: [unclosed\n", "outs: {unclosed\n", "Failed to parse", id="does-not-parse"),
    pytest.param(
        recursion_gc_cases._helper_storage_yaml(550),
        recursion_gc_cases._helper_storage_yaml(551),
        "YAML is nested too deep",
        id="nested-too-deep",
    ),
    pytest.param(
        _helper_unsafe_lock("/tmp/output.txt"),
        _helper_unsafe_lock("/tmp/other.txt"),
        "failed validation",
        id="unsafe-path",
    ),
]


@pytest.mark.parametrize(("first", "second", "named"), _WARNED_LOCKS)
def test_a_lock_read_names_each_warning_once_until_the_lock_changes_on_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    first: str,
    second: str,
    named: str,
) -> None:
    """The run and each prediction read a stage's lock under READ and again under WRITE, and a
    watch, serve or API process reads it again at each call: a warning names the lock once
    while the file is unchanged on disk, and once more after it changes."""
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(first)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        assert stage_lock.read(foresee=None) is None
        assert stage_lock.read(foresee=None) is None
        _helper_rewrite(stage_lock.path, second)
        assert stage_lock.read(foresee=None) is None
        assert stage_lock.read(foresee=None) is None

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2, messages
    assert all(str(stage_lock.path) in message and named in message for message in messages)


def test_a_lock_that_cannot_be_parsed_again_after_a_clean_read_is_named_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A read that parses the lock shows its parse failure gone, so the same broken lock put
    back at its old modification time (a copy that keeps its times) is named again."""
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    broken = "deps: [unclosed\n"

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        stage_lock.path.write_text(broken)
        os.utime(stage_lock.path, ns=(1_000_000_000, 1_000_000_000))
        assert stage_lock.read(foresee=None) is None
        stage_lock.write(LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))
        assert stage_lock.read(foresee=None) is not None
        stage_lock.path.write_text(broken)
        os.utime(stage_lock.path, ns=(1_000_000_000, 1_000_000_000))
        assert stage_lock.read(foresee=None) is None

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2, messages
    assert all("Failed to parse" in message for message in messages), messages


@pytest.mark.parametrize(("first", "second", "named"), _WARNED_LOCKS)
def test_a_lock_read_without_warn_names_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    first: str,
    second: str,
    named: str,
) -> None:
    """A worker reads its stage's lock after its coordinator's settle named each warning of it:
    that read names none, and a later read that warns still names the lock."""
    del second
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    stage_lock = lock.StageLock("p/stage", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(first)

    with caplog.at_level(logging.WARNING, logger="pivot.storage.lock"):
        assert stage_lock.read(warn=False, foresee=None) is None
        silent = list(caplog.records)
        assert stage_lock.read(foresee=None) is None

    assert silent == [], silent
    (record,) = caplog.records
    assert named in record.getMessage()


def test_stage_lock_stack_allowed_yaml_reads_nested_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40) // 2
    params = recursion_gc_cases._helper_storage_lock_params(depth)
    stage_lock = lock.StageLock("p/s", tmp_path)
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.write_text(recursion_gc_cases._helper_storage_lock_yaml(depth))
    data = stage_lock.read(foresee=None)
    assert data is not None and data["params"] == params, f"Depth {depth} lock must read"
    info = stage_lock.path.stat()
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns)
    committed = lock._LockFile(stage_lock.path, identity, workspace.DISK, None).committed()
    assert committed is not None and committed.data["params"] == params, (
        f"Depth {depth} lock must decode"
    )


def test_record_instance_of_stack_allowed_params_records_membership(tmp_path: Path) -> None:
    stage_lock = lock.StageLock("p/s@a", tmp_path)
    stage_lock.write(_instance_lock_data())
    data = stage_lock.read(foresee=None)
    assert data is not None
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40) // 3
    nested: object = 0
    for _ in range(depth):
        nested = [nested]
    data["params"] = {"x": nested}
    stage_lock.record_instance_of(data, "p/s")
    restored = stage_lock.read(foresee=None)
    assert restored is not None and "instance_of" in restored and restored["instance_of"] == "p/s"
    assert restored["params"] == {"x": nested}


@pytest.mark.parametrize("dangling", ["stages", "stages/p"], ids=["stages-directory", "own"])
def test_write_problem_foresees_a_symlink_to_nothing_on_the_way_as_the_write_meets_it(
    tmp_path: Path, dangling: str
) -> None:
    """A symlink to nothing stands at the stages directory, or at the lock's own directory: the
    lock write's make of that directory fails on it with EEXIST, naming it, and so does the
    prediction of the write (``write_problem``)."""
    state_dir = tmp_path / ".pivot"
    (state_dir / dangling).parent.mkdir(parents=True)
    (state_dir / dangling).symlink_to(tmp_path / "nowhere")
    stage_lock = lock.StageLock("p/stage", state_dir / "stages")

    foreseen = stage_lock.write_problem(workspace.DISK)
    with pytest.raises(OSError) as met:
        stage_lock.write(LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))

    assert foreseen is not None
    assert (type(foreseen), foreseen.errno, str(foreseen.filename)) == (
        type(met.value),
        met.value.errno,
        str(met.value.filename),
    )
    assert met.value.errno == errno.EEXIST


def test_write_problem_checks_a_symlinked_lock_where_its_replace_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock that is a symlink into a filesystem mounted read-only: the write replaces the link
    in the stages directory, which is writable, and never writes the link's target, so the
    prediction of the write (``write_problem``) foresees no EROFS either."""
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    target = mounted / "stage.lock"
    target.write_text("elsewhere\n")
    stage_lock = lock.StageLock("p/stage", tmp_path / ".pivot" / "stages")
    stage_lock.path.parent.mkdir(parents=True)
    stage_lock.path.symlink_to(target)
    helpers.mount_read_only(monkeypatch, mounted)

    foreseen = stage_lock.write_problem(workspace.DISK)
    stage_lock.write(LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))

    assert foreseen is None
    assert not stage_lock.path.is_symlink()
    assert target.read_text() == "elsewhere\n"
