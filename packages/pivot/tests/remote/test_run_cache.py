from __future__ import annotations

import hashlib
import sys
from typing import TYPE_CHECKING

import yaml

from pivot import run_history, types, yaml_config
from pivot.remote import run_cache
from pivot.storage import lock, state, used_records
from tests import deep_input_support, recursion_gc_cases, recursion_gc_support

if TYPE_CHECKING:
    import pathlib

    import pytest


def _helper_stage(root: pathlib.Path, name: str = "p/s") -> lock.StageLock:
    stage_lock = lock.StageLock(name, lock.get_stages_dir(root))
    stage_lock.write(types.LockData(code_manifest={}, params={}, dep_hashes={}, output_hashes={}))
    return stage_lock


def test_stage_row_deep_local_run_cache_reports_unreadable(tmp_path: pathlib.Path) -> None:
    stage_lock = _helper_stage(tmp_path)
    run_key = run_history.stage_run_key({}, {}, [], {}, [])
    input_hash = run_history.local_run_cache_key(run_key)
    payload = b"[" * 15000 + b"0" + b"]" * 15000
    with state.StateDB(tmp_path) as db, db._write_transaction() as transaction:
        transaction.put(state._RUNCACHE_PREFIX + f"p/s:{input_hash}".encode(), payload)
    before = stage_lock.path.read_bytes()
    database = (tmp_path / "state.lmdb" / "data.mdb").read_bytes()
    result = run_cache.stage_row("p/s", [], [], tmp_path, tmp_path / "cache")
    assert isinstance(result, run_cache.RowPush)
    assert result == run_cache.RowPush(
        "failed",
        0,
        f"the local run-cache row p/s:{input_hash} cannot be read: "
        + "run-cache entry is nested too deep to parse",
    )
    deep_input_support.assert_no_generic_report(result.detail)
    assert stage_lock.path.read_bytes() == before
    assert (tmp_path / "state.lmdb" / "data.mdb").read_bytes() == database
    assert not (tmp_path / "cache").exists()


def test_deserialize_run_cache_stack_allowed_json_keeps_row() -> None:
    # CPython 3.13 C_RECURSION_LIMIT is 10000; measured base ceiling under pytest (32 frames) is
    # 9982 for {"x":[...]}. Subtract current stack plus 20-frame margin.
    depth = 10000 - recursion_gc_support._helper_stack_depth() - 20
    content = b'{"run_id":"run","output_hashes":[],"x":' + b"[" * depth + b"0" + b"]" * depth + b"}"
    assert run_history.deserialize_run_cache_entry(content) == run_history.RunCacheEntry(
        run_id="run", output_hashes=[]
    )


def test_unreadable_lock_deep_yaml_under_safeloader(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    stage_lock = _helper_stage(tmp_path)
    content = recursion_gc_cases._helper_storage_yaml(550).encode()
    stage_lock.path.write_bytes(content)
    result = run_cache.stage_row("p/s", [], [], tmp_path, tmp_path / "cache")
    assert isinstance(result, run_cache.RowPush)
    assert result == run_cache.RowPush(
        "failed",
        0,
        f"the lock {stage_lock.path} does not parse as YAML: YAML is nested too deep",
    )
    deep_input_support.assert_no_generic_report(result.detail)
    assert stage_lock.path.read_bytes() == content
    assert not (tmp_path / "cache").exists()


def test_unreadable_lock_stack_allowed_yaml_keeps_named_malformed_outcome(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(yaml_config, "Loader", yaml.SafeLoader)
    stage_lock = _helper_stage(tmp_path)
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40) // 2
    stage_lock.path.write_text(recursion_gc_cases._helper_storage_yaml(depth))
    assert run_cache._unreadable_lock(stage_lock.path) == (
        f"the lock {stage_lock.path} is not a lock this pivot reads: schema_version"
    )


def test_stage_row_deep_lock_params_reports_named_failure(tmp_path: pathlib.Path) -> None:
    stage_lock = _helper_stage(tmp_path)
    content = (
        stage_lock.path.read_text()
        .replace("params: {}\n", recursion_gc_cases._helper_storage_anchors(10005))
        .encode()
    )
    stage_lock.path.write_bytes(content)
    sibling = _helper_stage(tmp_path, "p/good")
    key = run_history.stage_run_key({}, {}, [], {}, [])
    entry = run_history.RunCacheEntry(run_id="good-run", output_hashes=[])
    with state.StateDB(tmp_path) as db, db._write_transaction() as transaction:
        transaction.put(
            state._RUNCACHE_PREFIX + f"p/good:{run_history.local_run_cache_key(key)}".encode(),
            run_history.serialize_to_bytes(entry),
        )
    database = (tmp_path / "state.lmdb" / "data.mdb").read_bytes()
    result = run_cache.stage_row("p/s", [], [], tmp_path, tmp_path / "cache")
    assert isinstance(result, run_cache.RowPush)
    assert result == run_cache.RowPush(
        "failed",
        0,
        f"the lock {stage_lock.path} for stage 'p/s' has parameters nested too deep to hash",
    )
    deep_input_support.assert_no_generic_report(result.detail)
    assert run_cache.stage_row("p/good", [], [], tmp_path, tmp_path / "cache") == (
        run_cache.StageRow(
            key,
            entry,
            [],
            "",
            {},
            used_records.result_key(run_history.local_run_cache_key(key), {}),
        )
    )
    assert sibling.path.exists()
    assert stage_lock.path.read_bytes() == content
    assert (tmp_path / "state.lmdb" / "data.mdb").read_bytes() == database
    assert not (tmp_path / "cache").exists()


def test_stage_row_stack_allowed_lock_params_keeps_row(tmp_path: pathlib.Path) -> None:
    # CPython 3.13 C_RECURSION_LIMIT is 10000; measured base ceiling under pytest (32 frames) is
    # 9983 for json.dumps (9981 inside stage_run_key's 2-level dict). Subtract stack + 20.
    depth = 10000 - recursion_gc_support._helper_stack_depth() - 20
    stage_lock = _helper_stage(tmp_path)
    stage_lock.path.write_text(
        stage_lock.path.read_text().replace(
            "params: {}\n", recursion_gc_cases._helper_storage_anchors(depth)
        )
    )
    canonical = (
        '{"code_manifest":{},"deps":[],'
        + '"directories":"listing","files":"isexec","out_specs":[],"params":{"x":'
        + "[" * depth
        + "0"
        + "]" * depth
        + "}}"
    )
    expected_key = hashlib.sha256(canonical.encode()).hexdigest()
    entry = run_history.RunCacheEntry(run_id="deep-run", output_hashes=[])
    with state.StateDB(tmp_path) as db:
        db.put_raw(
            f"runcache:p/s:{run_history.local_run_cache_key(expected_key)}".encode(),
            run_history.serialize_to_bytes(entry),
        )
    result = run_cache.stage_row("p/s", [], [], tmp_path, tmp_path / "cache")
    made = used_records.result_key(run_history.local_run_cache_key(expected_key), {})
    assert result == run_cache.StageRow(expected_key, entry, [], "", {}, made)
