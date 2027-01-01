"""A lock file's form in the state database (``storage.lock_forms``): taken in place of a YAML read
only for the bytes it was made from, and never needed."""

from __future__ import annotations

import datetime
import json
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import state_dir
from pivot.storage import disk, lock, lock_forms, state
from pivot.types import ArtifactIdentity, FileHash, LockData

if TYPE_CHECKING:
    import pathlib

    from pytest_mock import MockerFixture

_DATA = b"params:\n  level: 3\n"
_DOCUMENT = {"params": {"level": 3}}


def _helper_form() -> bytes:
    form = lock_forms.form(_DATA, "utf-8", _DOCUMENT)
    assert form is not None
    return form


def test_form_gives_the_document_of_its_bytes_back() -> None:
    assert lock_forms.document(_helper_form(), _DATA, "UTF-8") == _DOCUMENT


_FORM = _helper_form()


@pytest.mark.parametrize(
    ("kept", "data", "encoding"),
    [
        pytest.param(_FORM, _DATA + b"\n", "utf-8", id="other-bytes"),
        pytest.param(_FORM, _DATA, "latin-1", id="other-encoding"),
        pytest.param(b"0" + _FORM[1:], _DATA, "utf-8", id="other-version"),
        pytest.param(_FORM.replace(b'"level":3', b'"level":4'), _DATA, "utf-8", id="changed-value"),
        pytest.param(_FORM[:-1], _DATA, "utf-8", id="cut-off"),
        pytest.param(_FORM[:20], _DATA, "utf-8", id="no-text"),
        pytest.param(b"", _DATA, "utf-8", id="empty"),
    ],
)
def test_form_of_anything_else_reads_as_none(kept: bytes, data: bytes, encoding: str) -> None:
    assert kept != _FORM or (data, encoding) != (_DATA, "utf-8"), "the case changes something"
    assert lock_forms.document(kept, data, encoding) is None


@pytest.mark.parametrize(
    "document",
    [
        pytest.param({"params": {"day": datetime.date(2027, 1, 1)}}, id="date"),
        pytest.param({"params": {1: "one"}}, id="number-as-key"),
        pytest.param({"params": {"level": float("nan")}}, id="not-a-number"),
        pytest.param({"params": {"level": b"raw"}}, id="bytes"),
    ],
)
def test_document_that_json_would_change_gets_no_form(document: object) -> None:
    assert lock_forms.form(_DATA, "utf-8", document) is None


def _helper_written(tmp_path: pathlib.Path) -> lock.StageLock:
    stage_lock = lock.StageLock("p/s", lock.get_stages_dir(tmp_path))
    _ = stage_lock.write(
        LockData(
            code_manifest={"self:s": "a" * 16},
            params={"level": 3, "name": "Zoë"},
            dep_hashes={ArtifactIdentity("in.csv", None): FileHash(hash="1" * 16, isexec=False)},
            output_hashes={ArtifactIdentity("p/s", None): FileHash(hash="2" * 16, isexec=False)},
        )
    )
    with state.StateDB(tmp_path):
        pass
    return stage_lock


def _helper_row(tmp_path: pathlib.Path) -> bytes | None:
    with state.StateDB(tmp_path, readonly=True) as db:
        return db.get_raw(state.lock_form_key("p/s"))


def _helper_read(stage_lock: lock.StageLock, *, warn: bool = True) -> LockData | None:
    """One command's read of the lock."""
    with state_dir.entry_invocation():
        return stage_lock.read(foresee=None, warn=warn)


def test_next_command_reads_no_yaml_until_the_file_changes(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    stage_lock = _helper_written(tmp_path)
    load = mocker.spy(yaml, "load")
    first = _helper_read(stage_lock)
    assert first is not None
    assert load.call_count == 1, "the control: a lock with no form is read as YAML"

    assert _helper_read(stage_lock) == first
    assert load.call_count == 1

    edited = stage_lock.path.read_text().replace("level: 3", "level: 4")
    stage_lock.path.write_text(edited)
    after = _helper_read(stage_lock)
    assert after is not None and after["params"]["level"] == 4
    assert load.call_count == 2
    assert _helper_read(stage_lock) == after
    assert load.call_count == 2


def test_damaged_row_is_read_past_and_written_again(tmp_path: pathlib.Path) -> None:
    stage_lock = _helper_written(tmp_path)
    first = _helper_read(stage_lock)
    row = _helper_row(tmp_path)
    assert row is not None
    with state.StateDB(tmp_path) as db:
        db.put_raw(state.lock_form_key("p/s"), row.replace(b'"level":3', b'"level":9'))

    assert _helper_read(stage_lock) == first
    assert _helper_row(tmp_path) == row


def test_row_that_says_something_else_would_be_believed(tmp_path: pathlib.Path) -> None:
    """The control of the test above: a whole form of these bytes is what the read returns, so the
    damaged one was looked at."""
    stage_lock = _helper_written(tmp_path)
    document = yaml.safe_load(stage_lock.path.read_text())
    document["params"]["level"] = 9
    form = lock_forms.form(stage_lock.path.read_bytes(), "utf-8", document)
    assert form is not None
    with state.StateDB(tmp_path) as db:
        db.put_raw(state.lock_form_key("p/s"), form)

    read = _helper_read(stage_lock)
    assert read is not None and read["params"]["level"] == 9


def test_worker_and_a_directory_without_a_database_keep_nothing(tmp_path: pathlib.Path) -> None:
    stage_lock = _helper_written(tmp_path)
    assert _helper_read(stage_lock, warn=False) is not None
    assert _helper_row(tmp_path) is None, "a worker reads the database alone"

    bare = tmp_path / "bare"
    other = lock.StageLock("p/s", lock.get_stages_dir(bare))
    other.path.parent.mkdir(parents=True)
    other.path.write_bytes(stage_lock.path.read_bytes())
    assert _helper_read(other) is not None
    assert not state.has_database(bare)


def test_lock_file_read_for_ordering_takes_the_form(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    stage_lock = _helper_written(tmp_path)
    _ = _helper_read(stage_lock)
    load = mocker.spy(yaml, "load")
    identity = lock._lock_identity(stage_lock.path, disk.DISK)
    assert identity is not None
    with state_dir.entry_invocation():
        lock_file = lock._LockFile(stage_lock.stages_dir, "p/s", identity, disk.DISK, None)
        committed = lock_file.committed()

    assert committed is not None
    assert json.loads(json.dumps(committed.data["params"])) == {"level": 3, "name": "Zoë"}
    assert load.call_count == 0
