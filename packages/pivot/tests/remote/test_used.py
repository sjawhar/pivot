"""What the runs that made a result used without declaring it, on a remote (``remote.used``), over a
double of the remote's four run-cache methods that keeps its objects in memory, and the read of a
row of the remote run cache (``run_cache.lookup_row``) over it."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import errno
import itertools
import json
import os
from typing import TYPE_CHECKING, cast, override

import pytest

from pivot import exceptions, run_history
from pivot.remote import keys, run_cache, used
from pivot.storage import cache, used_records
from pivot.types import UndeclaredFind, UndeclaredUse
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import AsyncIterator

    from pytest_mock import MockerFixture

    from pivot.remote import protocol

_STAGE = "p/one"
_RUN_KEY = "0123456789abcdef" * 4
_OUTPUT = ("out.txt", "fedcba9876543210")
_RESULT = used_records.result_key(run_history.local_run_cache_key(_RUN_KEY), dict([_OUTPUT]))
_ROW = run_history.serialize_to_bytes(
    run_history.RunCacheEntry(
        run_id="made", output_hashes=[run_history.OutputHashEntry(path=_OUTPUT[0], hash=_OUTPUT[1])]
    )
)


def _helper_use(number: int, result: str = _RESULT) -> UndeclaredUse:
    """A record of ``result`` made at the ``number``-th second, each number with a file of its own."""
    find = UndeclaredFind(question={"file": f"table{number}.yaml"}, answer="0" * 16, carried=False)
    return UndeclaredUse(
        result=result,
        outputs=[_OUTPUT[1]],
        made=f"2027-01-02T00:00:{number:02d}.000000+00:00",
        finds=[find],
        unheard=[],
    )


@dataclasses.dataclass
class _Rows:
    """The four run-cache methods of a remote, on objects in memory. Each write gives its object a
    new version. Each call lets the other tasks run first, as a request does, and then raises
    ``RemoteError`` where ``failing`` names its method or the key it asks for."""

    objects: dict[tuple[str, str], keys.RowVersion] = dataclasses.field(
        default_factory=dict[tuple[str, str], keys.RowVersion]
    )
    calls: list[str] = dataclasses.field(default_factory=list[str])
    failing: set[str] = dataclasses.field(default_factory=set[str])
    versions: itertools.count[int] = dataclasses.field(default_factory=itertools.count)
    blocks: int = 0
    in_block: bool = False
    outside: list[str] = dataclasses.field(default_factory=list[str])

    @contextlib.asynccontextmanager
    async def one_client(self) -> AsyncIterator[None]:
        self.blocks += 1
        self.in_block = True
        yield
        self.in_block = False

    async def _call(self, method: str, run_key: str) -> None:
        self.calls.append(method)
        if not self.in_block:
            self.outside.append(method)
        await asyncio.sleep(0)
        if {method, run_key} & self.failing:
            raise exceptions.RemoteError(f"{method} failed")

    def _write(self, stage_name: str, run_key: str, body: bytes) -> None:
        self.objects[stage_name, run_key] = keys.RowVersion(body, str(next(self.versions)))

    async def get_run_cache_entry(self, stage_name: str, run_key: str) -> keys.RowVersion | None:
        await self._call("get_run_cache_entry", run_key)
        return self.objects.get((stage_name, run_key))

    async def get_run_cache_body(self, stage_name: str, run_key: str) -> bytes | None:
        await self._call("get_run_cache_body", run_key)
        there = self.objects.get((stage_name, run_key))
        return None if there is None else there.body

    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        await self._call("put_run_cache_entry", run_key)
        if (stage_name, run_key) in self.objects:
            return False
        self._write(stage_name, run_key, body)
        return True

    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        await self._call("replace_run_cache_entry", run_key)
        there = self.objects.get((stage_name, run_key))
        if there is None or there.version != version:
            return False
        self._write(stage_name, run_key, body)
        return True

    async def bulk_exists(self, hashes: list[str], concurrency: int = 1) -> dict[str, bool]:
        """It holds every object that a row names."""
        del concurrency
        return dict.fromkeys(hashes, True)


class _Careless(_Rows):
    """A remote that writes without looking whether the object is there, or at its version."""

    @override
    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        await self._call("put_run_cache_entry", run_key)
        self._write(stage_name, run_key, body)
        return True

    @override
    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        await self._call("replace_run_cache_entry", run_key)
        self._write(stage_name, run_key, body)
        return True


# What another writer writes, each time just before this one
_OTHERS = used_records.to_bytes([_helper_use(50)])


class _Outrun(_Rows):
    """A remote where another writer's write comes just before each write of this one."""

    @override
    async def put_run_cache_entry(self, stage_name: str, run_key: str, body: bytes) -> bool:
        await self._call("put_run_cache_entry", run_key)
        self._write(stage_name, run_key, _OTHERS)
        return False

    @override
    async def replace_run_cache_entry(
        self, stage_name: str, run_key: str, body: bytes, version: str
    ) -> bool:
        await self._call("replace_run_cache_entry", run_key)
        self._write(stage_name, run_key, _OTHERS)
        return False


def _helper_remote[R: _Rows](kind: type[R], there: list[UndeclaredUse]) -> R:
    """A remote of ``kind`` that holds the records ``there`` of the result, where there are any."""
    made = kind()
    if there:
        made.objects[_STAGE, _RESULT] = keys.RowVersion(used_records.to_bytes(there), "there")
    return made


def _helper_storage(rows: _Rows) -> protocol.RemoteStorage:
    """``rows`` as the remote of ``used``: it has only the methods that ``used`` calls."""
    return cast("protocol.RemoteStorage", cast("object", rows))


async def _helper_made(rows: _Rows) -> list[str]:
    """When each record of the result on ``rows`` was made, in the order the remote holds them."""
    return [use["made"] for use in await used.fetch(_helper_storage(rows), _STAGE, _RESULT)]


def _helper_times(*numbers: int) -> list[str]:
    return [_helper_use(number)["made"] for number in numbers]


async def _helper_two_pushes_at_once(rows: _Rows) -> None:
    remote = _helper_storage(rows)
    await asyncio.gather(
        used.push(remote, _STAGE, [_helper_use(1)]), used.push(remote, _STAGE, [_helper_use(2)])
    )


# ------------------------------------------------------------------------------------------------
# Push
# ------------------------------------------------------------------------------------------------

_THERE = [
    pytest.param([], id="none-there"),
    pytest.param([_helper_use(0)], id="one-there"),
]


@pytest.mark.parametrize("there", _THERE)
async def test_two_pushes_at_once_lose_no_record(there: list[UndeclaredUse]) -> None:
    rows = _helper_remote(_Rows, there)
    await _helper_two_pushes_at_once(rows)

    assert await _helper_made(rows) == _helper_times(2, 1, *(0 for _ in there))
    assert rows.calls.count("get_run_cache_entry") == 3, "the later one read again once"


@pytest.mark.parametrize("there", _THERE)
async def test_remote_that_writes_without_looking_at_the_version_loses_a_record(
    there: list[UndeclaredUse],
) -> None:
    """The control of ``test_two_pushes_at_once_lose_no_record``: its two pushes read before either
    writes."""
    rows = _helper_remote(_Careless, there)
    await _helper_two_pushes_at_once(rows)

    assert len(await _helper_made(rows)) == 1 + len(there), "one push wrote over the other's"


async def test_newest_five_records_of_a_result_are_kept() -> None:
    rows = _Rows()
    await used.push(_helper_storage(rows), _STAGE, [_helper_use(number) for number in (3, 1, 2)])
    await used.push(_helper_storage(rows), _STAGE, [_helper_use(number) for number in (7, 4, 6, 5)])

    assert await _helper_made(rows) == _helper_times(7, 6, 5, 4, 3)


@pytest.mark.parametrize("again", [[1, 2], [2], [1]], ids=["both", "the-newer", "the-older"])
async def test_push_that_finds_the_same_writes_nothing(again: list[int]) -> None:
    rows = _Rows()
    await used.push(_helper_storage(rows), _STAGE, [_helper_use(1), _helper_use(2)])
    before = dict(rows.objects)
    rows.calls.clear()

    await used.push(_helper_storage(rows), _STAGE, [_helper_use(number) for number in again])
    assert rows.calls == ["get_run_cache_entry"]
    assert rows.objects == before


@pytest.mark.parametrize("there", _THERE)
async def test_ten_lost_races_raise_remote_error(there: list[UndeclaredUse]) -> None:
    rows = _helper_remote(_Outrun, there)
    with pytest.raises(exceptions.RemoteError, match="10 attempts"):
        await used.push(_helper_storage(rows), _STAGE, [_helper_use(1)])

    assert rows.calls.count("get_run_cache_entry") == 10
    assert len(rows.calls) == 20, "a read and a write for each attempt"


@pytest.mark.parametrize("there", _THERE)
async def test_oldest_records_stay_out_of_an_object_no_reader_would_take(
    monkeypatch: pytest.MonkeyPatch, there: list[UndeclaredUse]
) -> None:
    two = used_records.to_bytes([_helper_use(2), _helper_use(1)])
    monkeypatch.setattr(keys, "MAX_ROW_BYTES", len(two))
    rows = _helper_remote(_Rows, there)

    await used.push(_helper_storage(rows), _STAGE, [_helper_use(1), _helper_use(2)])

    assert await _helper_made(rows) == _helper_times(2, 1)


@pytest.mark.parametrize("there", _THERE)
async def test_record_no_reader_would_take_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, there: list[UndeclaredUse]
) -> None:
    monkeypatch.setattr(keys, "MAX_ROW_BYTES", 10)
    rows = _helper_remote(_Rows, there)
    before = dict(rows.objects)

    with pytest.raises(exceptions.RemoteError, match="bytes"):
        await used.push(_helper_storage(rows), _STAGE, [_helper_use(1)])

    assert rows.objects == before


# ------------------------------------------------------------------------------------------------
# Push and pull of many results
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("failing", ["get_run_cache_entry", "put_run_cache_entry"])
async def test_failed_request_of_push_all_is_returned_naming_the_stage(
    tmp_path: pathlib.Path, failing: str
) -> None:
    objects = tmp_path / "files"
    used_records.add(objects, [_helper_use(1)])
    rows = _Rows(failing={failing})
    results = [used.Recorded(_STAGE, _RESULT)]

    (failure,) = await used.push_all(_helper_storage(rows), results, objects, 2)
    assert _STAGE in failure
    assert f"{failing} failed" in failure
    assert rows.objects == {}


async def test_failed_read_of_pull_all_is_returned_naming_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    objects = tmp_path / "files"
    rows = _helper_remote(_Rows, [_helper_use(1)])
    rows.failing.add("get_run_cache_body")
    results = [used.Recorded(_STAGE, _RESULT)]

    (failure,) = await used.pull_all(_helper_storage(rows), results, objects, 2)
    assert _STAGE in failure
    assert "get_run_cache_body failed" in failure
    assert used_records.read(objects, _RESULT) == []


async def test_push_all_and_pull_all_carry_each_record(tmp_path: pathlib.Path) -> None:
    """The control of the two tests above: without a failure, nothing is returned."""
    sent, got = tmp_path / "sent" / "files", tmp_path / "got" / "files"
    used_records.add(sent, [_helper_use(1), _helper_use(2)])
    rows = _Rows()
    results = [used.Recorded(_STAGE, _RESULT)]

    assert await used.push_all(_helper_storage(rows), results, sent, 2) == []
    assert await used.pull_all(_helper_storage(rows), results, got, 2) == []
    assert used_records.read(got, _RESULT) == used_records.read(sent, _RESULT)


async def test_push_all_and_pull_all_send_every_request_through_one_client(
    tmp_path: pathlib.Path,
) -> None:
    sent, got = tmp_path / "sent" / "files", tmp_path / "got" / "files"
    names = ["1" * 64, "2" * 64, "3" * 64]
    for name in names:
        used_records.add(sent, [_helper_use(1, name)])
    rows = _Rows()
    results = [used.Recorded(_STAGE, name) for name in names]

    assert await used.push_all(_helper_storage(rows), results, sent, 2) == []
    assert await used.pull_all(_helper_storage(rows), results, got, 2) == []
    assert len(rows.calls) == 9, "a read and a write for each push, a read for each pull"
    assert (rows.outside, rows.blocks) == ([], 2)


_FULL = OSError(errno.ENOSPC, "No space left on device")


async def test_full_disk_during_pull_all_is_returned_naming_the_stage(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    objects = tmp_path / "files"
    rows = _helper_remote(_Rows, [_helper_use(1)])
    mocker.patch.object(cache, "atomic_write_file", side_effect=_FULL, autospec=True)

    (failure,) = await used.pull_all(
        _helper_storage(rows), [used.Recorded(_STAGE, _RESULT)], objects, 2
    )
    assert _STAGE in failure
    assert "No space left on device" in failure


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
async def test_record_that_cannot_be_read_during_push_all_is_returned_naming_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    objects = tmp_path / "files"
    used_records.add(objects, [_helper_use(1)])
    (kept,) = (objects.parent / used_records.USED_DIR).rglob("*.json")
    kept.chmod(0)
    rows = _Rows()

    (failure,) = await used.push_all(
        _helper_storage(rows), [used.Recorded(_STAGE, _RESULT)], objects, 2
    )
    assert _STAGE in failure
    assert "Permission denied" in failure
    assert rows.objects == {}


# ------------------------------------------------------------------------------------------------
# A row of the remote run cache
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def watching(set_project_root: pathlib.Path) -> pathlib.Path:
    """A project with ``core.watch_undeclared`` on."""
    (set_project_root / ".pivot" / "config.yaml").write_text("core:\n  watch_undeclared: true\n")
    return set_project_root


async def _helper_lookup(rows: _Rows, root: pathlib.Path) -> run_cache.RowHit | run_cache.RowMiss:
    objects = root / ".pivot" / "cache" / "files"
    return await run_cache.lookup_row(
        cast("protocol.RowSource", cast("object", rows)),
        _STAGE,
        _RUN_KEY,
        [helpers.artifact_ref(_OUTPUT[0])],
        objects,
        published=cache.Published(objects),
        prediction=None,
    )


async def test_failed_read_of_the_record_of_a_row_makes_the_row_a_miss(
    watching: pathlib.Path,
) -> None:
    rows = _helper_remote(_Rows, [_helper_use(1)])
    rows.objects[_STAGE, _RUN_KEY] = keys.RowVersion(_ROW, "row")
    found = await _helper_lookup(rows, watching)
    assert isinstance(found, run_cache.RowHit), found
    assert found.uses == [_helper_use(1)], "the row comes with its record"

    rows.failing.add(_RESULT)
    found = await _helper_lookup(rows, watching)
    assert isinstance(found, run_cache.RowMiss), "the stage runs"


async def test_row_whose_record_cannot_be_kept_is_a_miss(
    watching: pathlib.Path, mocker: MockerFixture
) -> None:
    """Restored without its record, a later change of what its run used would go unseen."""
    objects = watching / ".pivot" / "cache" / "files"
    rows = _helper_remote(_Rows, [_helper_use(1)])
    rows.objects[_STAGE, _RUN_KEY] = keys.RowVersion(_ROW, "row")
    hit = await _helper_lookup(rows, watching)
    assert isinstance(hit, run_cache.RowHit), hit
    held = run_cache.RowHit(hit.run_key, hit.entry, [], hit.uses)  # its objects are here
    storage = cast("protocol.RemoteStorage", cast("object", rows))
    mocker.patch.object(cache, "atomic_write_file", side_effect=_FULL, autospec=True)

    miss, downloaded = await run_cache.fetch_hit(storage, held, objects, jobs=2)

    assert isinstance(miss, run_cache.RowMiss), "the stage runs"
    assert "No space left on device" in str(miss)
    assert downloaded == []
    mocker.stopall()
    assert (await run_cache.fetch_hit(storage, held, objects, jobs=2))[0] is None, "the control"
    assert used_records.read(objects, _RESULT) == [_helper_use(1)]


async def test_row_whose_record_cannot_be_pushed_is_not_pushed(watching: pathlib.Path) -> None:
    """Another machine would get a result of which a change goes unseen."""
    objects = watching / ".pivot" / "cache" / "files"
    used_records.add(objects, [_helper_use(1)])
    rows = _Rows(failing={_RESULT})
    entry = run_history.RunCacheEntry(
        run_id="made", output_hashes=[run_history.OutputHashEntry(path=_OUTPUT[0], hash=_OUTPUT[1])]
    )
    row = run_cache.StageRow(_RUN_KEY, entry, [], "", {}, _RESULT)

    pushed = await run_cache.push_stage(_helper_storage(rows), objects, _STAGE, row, jobs=2)

    assert pushed.outcome == "failed", pushed
    assert "could not be pushed" in str(pushed.detail)
    assert rows.calls == ["get_run_cache_entry"], "no row is sent"


# ------------------------------------------------------------------------------------------------
# The form on the remote
# ------------------------------------------------------------------------------------------------

_FORM = json.loads(used_records.to_bytes([_helper_use(1)]))


def _helper_body(form: object) -> bytes:
    return json.dumps(form).encode()


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(_helper_body({**_FORM, "version": _FORM["version"] + 1}), id="a-later-form"),
        pytest.param(
            _helper_body({**_FORM, "version": _FORM["version"] - 1}), id="an-earlier-form"
        ),
        pytest.param(b"\xff{", id="no-json"),
        pytest.param(b"[]", id="no-object"),
        pytest.param(_helper_body({"version": _FORM["version"]}), id="no-records"),
        pytest.param(_helper_body({**_FORM, "uses": {"a": 1}}), id="records-in-no-list"),
        pytest.param(
            _helper_body({**_FORM, "uses": [{**_helper_use(1), "made": 1}]}), id="a-time-of-no-text"
        ),
        pytest.param(
            _helper_body({**_FORM, "uses": [{**_helper_use(1), "more": 1}]}), id="a-field-more"
        ),
        pytest.param(
            _helper_body({**_FORM, "uses": [{**_helper_use(1), "unheard": None}]}),
            id="nobody-watched-as-none",
        ),
        pytest.param(
            used_records.to_bytes([_helper_use(1, result="e" * 64)]), id="of-another-result"
        ),
    ],
)
async def test_record_of_another_form_or_malformed_reads_as_none(body: bytes) -> None:
    rows = _Rows()
    rows.objects[_STAGE, _RESULT] = keys.RowVersion(body, "there")

    assert await used.fetch(_helper_storage(rows), _STAGE, _RESULT) == []


async def test_malformed_record_hides_no_other() -> None:
    rows = _Rows()
    uses = [{**_helper_use(1), "made": 1}, _helper_use(2)]
    rows.objects[_STAGE, _RESULT] = keys.RowVersion(_helper_body({**_FORM, "uses": uses}), "there")

    assert await _helper_made(rows) == _helper_times(2)
