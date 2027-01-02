"""``pivot.storage.used_records``: what the runs that made a result used without declaring it, kept
in the cache beside the objects, a file per record."""

from __future__ import annotations

import datetime
import json
import os
import threading
import time
from typing import TYPE_CHECKING, Final

import pytest

from pivot.storage import used_records
from pivot.types import UndeclaredFind, UndeclaredUse

if TYPE_CHECKING:
    import pathlib

    from pytest_mock import MockerFixture

_RESULT: Final = "ab" + "c" * 62
_OUTPUT: Final = "1" * 16


def _helper_made(second: int) -> str:
    return f"2027-01-02T00:{second // 60:02d}:{second % 60:02d}.000000+00:00"


def _helper_use(
    number: int,
    *,
    result: str = _RESULT,
    outputs: tuple[str, ...] = (_OUTPUT,),
    made: int | None = None,
) -> UndeclaredUse:
    """The record of the ``number``-th run that made ``result``, each with another content of
    ``table.yaml``, made at second ``made`` (``number`` where None)."""
    find = UndeclaredFind(question={"file": "table.yaml"}, answer=f"v{number}", carried=False)
    return UndeclaredUse(
        result=result,
        outputs=list(outputs),
        made=_helper_made(number if made is None else made),
        finds=[find],
        unheard=["a program"],
    )


def _helper_folder(object_root: pathlib.Path, result: str = _RESULT) -> pathlib.Path:
    """Where the records of ``result`` lie, as the module's docstring gives it."""
    return object_root.parent / used_records.USED_DIR / result[:2] / result[2:]


def _helper_names(object_root: pathlib.Path, result: str = _RESULT) -> list[str]:
    folder = _helper_folder(object_root, result)
    return sorted(os.listdir(folder)) if folder.is_dir() else []


# --------------------------------------------------------------------------------------------------
# Keeping and reading
# --------------------------------------------------------------------------------------------------


def test_newest_five_records_of_a_result_are_kept_and_read_newest_first(
    tmp_path: pathlib.Path,
) -> None:
    object_root = tmp_path / "files"
    for number in range(7):
        used_records.add(object_root, [_helper_use(number)])

    assert used_records.read(object_root, _RESULT) == [
        _helper_use(number) for number in (6, 5, 4, 3, 2)
    ]
    assert len(_helper_names(object_root)) == used_records.KEPT, "the older ones are removed"
    assert used_records.read(object_root, "ab" + "d" * 62) == [], "another result has none"


def test_record_said_twice_is_one_record_of_the_later_time(tmp_path: pathlib.Path) -> None:
    """A result made again with the same content of all it used: one file, of the later time, also
    where the earlier one comes again (as it does from a remote)."""
    object_root = tmp_path / "files"
    earlier, later = _helper_use(1, made=1), _helper_use(1, made=2)
    used_records.add(object_root, [earlier])
    used_records.add(object_root, [later])
    used_records.add(object_root, [earlier])

    assert used_records.read(object_root, _RESULT) == [later]
    assert len(_helper_names(object_root)) == 1
    assert used_records.newest([earlier, later, earlier]) == [later]


def test_keep_says_when_the_record_was_made(tmp_path: pathlib.Path) -> None:
    object_root = tmp_path / "files"
    before = datetime.datetime.now(datetime.UTC)
    first, second = _helper_use(1), _helper_use(2)
    used_records.keep(object_root, first)
    used_records.keep(object_root, second)
    after = datetime.datetime.now(datetime.UTC)

    kept = used_records.read(object_root, _RESULT)
    assert [use["finds"] for use in kept] == [second["finds"], first["finds"]], "newest first"
    made = [datetime.datetime.fromisoformat(use["made"]) for use in kept]
    assert before <= made[1] <= made[0] <= after


def test_records_lie_beside_the_real_store_where_files_is_a_link(tmp_path: pathlib.Path) -> None:
    """Each checkout that shares the store by a link reads the same records."""
    real = tmp_path / "disk" / "files"
    real.mkdir(parents=True)
    linked = tmp_path / "cache" / "files"
    linked.parent.mkdir()
    linked.symlink_to(real, target_is_directory=True)

    used_records.add(linked, [_helper_use(1)])

    assert _helper_names(real) != [], "beside the real store"
    assert not (linked.parent / used_records.USED_DIR).exists(), "not beside the link"
    assert (
        used_records.read(real, _RESULT) == used_records.read(linked, _RESULT) == [_helper_use(1)]
    )


# --------------------------------------------------------------------------------------------------
# What cannot be read
# --------------------------------------------------------------------------------------------------


_FIND: Final[dict[str, object]] = {
    "question": {"file": "table.yaml"},
    "answer": "a",
    "carried": False,
}
_USE: Final[dict[str, object]] = {
    "result": _RESULT,
    "outputs": [_OUTPUT],
    "made": _helper_made(1),
    "finds": [_FIND],
    "unheard": [],
}
_WRONG_FINDS: Final[dict[str, dict[str, object]]] = {
    "a-question-that-is-no-object": {"question": "table.yaml"},
    "a-question-about-nothing": {"question": {}},
    "a-question-about-two-things": {"question": {"file": "a", "link": "a"}},
    "a-question-about-a-number": {"question": {"file": 1}},
    "a-question-of-no-known-kind": {"question": {"folder": "a"}},
    "a-question-with-the-form-of-another": {"question": {"file": ["a", []]}},
    "a-question-without-its-pair": {"question": {"dir_without": "a"}},
    "a-question-with-half-a-pair": {"question": {"dir_without": ["a"]}},
    "a-question-with-a-wrong-pair": {"question": {"dir_without": ["a", [1]]}},
    "an-answer-that-is-a-list": {"answer": ["a"]},
    "a-carried-that-is-a-text": {"carried": "no"},
    "modules-that-are-no-list": {"unreached": "seeds"},
    "a-module-that-is-no-text": {"unreached": [1]},
    "a-key-too-many": {"extra": []},
}


def _helper_store(object_root: pathlib.Path, name: str, body: bytes) -> None:
    folder = _helper_folder(object_root)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(body)


@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param("r1", id="no-object"),
        pytest.param(
            {key: value for key, value in _USE.items() if key != "result"}, id="no-result"
        ),
        pytest.param({**_USE, "result": 1}, id="a-result-that-is-no-text"),
        pytest.param({**_USE, "outputs": _OUTPUT}, id="outputs-that-are-no-list"),
        pytest.param({**_USE, "outputs": [1]}, id="an-output-that-is-no-text"),
        pytest.param({key: value for key, value in _USE.items() if key != "made"}, id="no-time"),
        pytest.param({**_USE, "made": 1}, id="a-time-that-is-no-text"),
        pytest.param({**_USE, "finds": {"one": _FIND}}, id="finds-that-are-no-list"),
        pytest.param({**_USE, "finds": [_FIND, None]}, id="a-find-that-is-no-object"),
        pytest.param(
            {**_USE, "finds": [{"question": {"file": "a"}, "answer": "a"}]},
            id="a-find-without-a-key",
        ),
        pytest.param(
            {key: value for key, value in _USE.items() if key != "unheard"},
            id="nothing-about-what-nobody-heard",
        ),
        pytest.param({**_USE, "unheard": None}, id="a-use-that-nobody-watched"),
        pytest.param({**_USE, "unheard": [1]}, id="a-reason-that-is-no-text"),
        pytest.param({**_USE, "extra": 1}, id="a-key-too-many"),
        *(
            pytest.param({**_USE, "finds": [{**_FIND, **wrong}]}, id=name)
            for name, wrong in _WRONG_FINDS.items()
        ),
    ],
)
def test_malformed_record_is_dropped_and_hides_no_other(
    tmp_path: pathlib.Path, malformed: object
) -> None:
    """In the form, where one body holds many (a remote's), and in the cache."""
    pair = {"question": {"dir_without": ["extra", ["made.txt"]]}, "answer": None, "carried": True}
    others = {"question": {"others_in": ["own", []]}, "answer": "none", "carried": False}
    finds = [
        {**_FIND, "answer": False},
        pair,
        others,
        {**_FIND, "question": {"link": "l"}},
        {**_FIND, "unreached": ["seeds"]},
    ]
    whole = {**_USE, "finds": finds, "unheard": ["a program"]}
    object_root = tmp_path / "files"
    body = json.dumps({"version": 1, "uses": [malformed, whole]}).encode()
    _helper_store(object_root, "one.json", body)

    assert used_records.from_bytes(body, _RESULT) == [whole]
    assert used_records.read(object_root, _RESULT) == [whole]


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param(b"\xff{", id="no-text"),
        pytest.param(b"[]", id="no-object"),
        pytest.param(json.dumps({"uses": [_USE]}).encode(), id="no-version"),
        pytest.param(json.dumps({"version": 2, "uses": [_USE]}).encode(), id="another-version"),
        pytest.param(b'{"version": 1' + b"0" * 5000 + b"}", id="a-number-python-does-not-read"),
        pytest.param(b'{"version": 1}', id="no-uses"),
        pytest.param(json.dumps({"version": 1, "uses": _USE}).encode(), id="uses-that-are-no-list"),
        pytest.param(
            json.dumps({"version": 1, "uses": [{**_USE, "result": "ab" + "d" * 62}]}).encode(),
            id="a-record-of-another-result",
        ),
    ],
)
def test_file_that_cannot_be_read_is_no_record_and_hides_no_other(
    tmp_path: pathlib.Path, stored: bytes
) -> None:
    """Also where the record in it would be whole: of another version, or of another result."""
    object_root = tmp_path / "files"
    _helper_store(object_root, "other.json", stored)
    assert used_records.read(object_root, _RESULT) == [], "no record"
    used_records.add(object_root, [_helper_use(1)])
    assert used_records.read(object_root, _RESULT) == [_helper_use(1)]

    used_records.add(object_root, [_helper_use(2)])

    assert used_records.read(object_root, _RESULT) == [_helper_use(2), _helper_use(1)]


# --------------------------------------------------------------------------------------------------
# Writers at once
# --------------------------------------------------------------------------------------------------


_ROUNDS: Final = 40


def _helper_write(object_root: pathlib.Path, writer: int, begin: threading.Barrier) -> None:
    """Write three records of each round's result, as ``writer`` of two: each round begins at
    once for both."""
    for round_ in range(_ROUNDS):
        begin.wait()
        for number in range(3):
            use = _helper_use(2 * number + writer, result=f"{round_:02d}" + "c" * 62)
            used_records.add(object_root, [use])


def test_two_writers_at_once_lose_no_record(tmp_path: pathlib.Path) -> None:
    """Without a lock: of six records written at once, the newest five are there."""
    object_root = tmp_path / "files"
    begin = threading.Barrier(2)
    writers = [
        threading.Thread(target=_helper_write, args=(object_root, writer, begin))
        for writer in range(2)
    ]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()

    lost = {
        round_: found
        for round_ in range(_ROUNDS)
        if (
            found := [
                use["made"] for use in used_records.read(object_root, f"{round_:02d}" + "c" * 62)
            ]
        )
        != [_helper_made(number) for number in (5, 4, 3, 2, 1)]
    }
    assert lost == {}, "each round keeps its newest five records"


def test_newer_record_that_lands_between_the_listing_and_the_removals_stays(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """A writer removes only what it listed: another one's record can have come since."""
    object_root = tmp_path / "files"
    for number in range(1, 6):
        used_records.add(object_root, [_helper_use(number)])
    real, calls = used_records._files, list[int]()

    def listing(folder: pathlib.Path, result: str) -> dict[str, UndeclaredUse]:
        found = real(folder, result)
        calls.append(len(found))
        if len(calls) == 2:  # the listing before the removals of the writer below
            used_records.add(object_root, [_helper_use(7)])
        return found

    mocker.patch.object(used_records, "_files", side_effect=listing, autospec=True)
    used_records.add(object_root, [_helper_use(6)])

    assert calls[:2] == [5, 6], "the writer listed before and after its write"
    assert used_records.read(object_root, _RESULT) == [
        _helper_use(number) for number in (7, 6, 5, 4, 3)
    ]


def test_slow_writer_of_an_older_time_leaves_the_newest_record_newest(
    tmp_path: pathlib.Path, mocker: MockerFixture
) -> None:
    """A writer lists the records before two others come: one that says something else, and one
    that says what it says at a later time. What it writes then does not go over the later one."""
    object_root = tmp_path / "files"
    slow, middle, newer = _helper_use(1, made=1), _helper_use(2, made=2), _helper_use(1, made=3)
    real, came = used_records._files, list[bool]()

    def listing(folder: pathlib.Path, result: str) -> dict[str, UndeclaredUse]:
        found = real(folder, result)
        if not came:
            came.append(True)
            used_records.add(object_root, [middle])
            used_records.add(object_root, [newer])
        return found

    mocker.patch.object(used_records, "_files", side_effect=listing, autospec=True)
    used_records.add(object_root, [slow])

    assert used_records.read(object_root, _RESULT) == [newer, middle]


def test_reader_whose_listed_record_went_for_a_newer_one_reads_the_list_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the list and the read, another writer replaces a record by one that says the same at
    a later time: the rest alone would make an older record the newest."""
    object_root = tmp_path / "files"
    older, other, newer = _helper_use(1, made=1), _helper_use(2, made=2), _helper_use(1, made=3)
    used_records.add(object_root, [older, other])
    real, came = os.listdir, list[bool]()

    def listing(path: str | os.PathLike[str]) -> list[str]:
        names = real(path)
        if not came and os.fspath(path) == os.fspath(_helper_folder(object_root)):
            came.append(True)
            used_records.add(object_root, [newer])
        return names

    monkeypatch.setattr(os, "listdir", listing)

    assert used_records.read(object_root, _RESULT) == [newer, other]
    assert came == [True], "the record went between the list and the read"


def _helper_gone_at_first(
    object_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, gone: int
) -> list[int]:
    """Let each of the first ``gone`` lists of the folder name a file that is gone by its read;
    returns one item for each list."""
    used_records.add(object_root, [_helper_use(1)])
    real, lists = os.listdir, list[int]()

    def listing(path: str | os.PathLike[str]) -> list[str]:
        lists.append(1)
        return [*real(path), *(["went.json"] if len(lists) <= gone else [])]

    monkeypatch.setattr(os, "listdir", listing)
    return lists


def test_records_are_read_at_the_twentieth_list_where_one_went_at_each_before(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    object_root = tmp_path / "files"
    lists = _helper_gone_at_first(object_root, monkeypatch, 19)

    assert used_records.read(object_root, _RESULT) == [_helper_use(1)]
    assert len(lists) == 20


def test_records_of_which_one_goes_at_each_of_twenty_lists_are_not_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    object_root = tmp_path / "files"
    lists = _helper_gone_at_first(object_root, monkeypatch, 20)

    with pytest.raises(OSError, match="too often"):
        used_records.read(object_root, _RESULT)
    assert len(lists) == 20


# --------------------------------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------------------------------


def _helper_result(letter: str) -> str:
    return letter * 64


def test_collect_drops_an_old_record_of_a_result_that_lacks_an_output(
    tmp_path: pathlib.Path,
) -> None:
    """A record whose outputs are all named stays, and so does a young one; an old one that lacks
    an output goes, and the folder that it leaves empty."""
    object_root = tmp_path / "files"
    named, gone = "1" * 16, "2" * 16
    used_records.add(object_root, [_helper_use(1, result=_helper_result("a"), outputs=(named,))])
    used_records.add(
        object_root, [_helper_use(1, result=_helper_result("b"), outputs=(named, gone))]
    )
    used_records.add(object_root, [_helper_use(1, result=_helper_result("e"), outputs=(gone,))])
    _helper_store(object_root, "other.json", b"no record")
    records = object_root.parent / used_records.USED_DIR
    olds = set(records.rglob("*.json"))
    time.sleep(0.05)  # past the clock's tick
    used_records.add(object_root, [_helper_use(1, result=_helper_result("c"), outputs=(gone,))])
    used_records.add(object_root, [_helper_use(2, result=_helper_result("e"), outputs=(gone,))])
    young = set(records.rglob("*.json")) - olds
    old = max(path.stat().st_ctime for path in olds)
    assert len(young) == 2 and min(path.stat().st_ctime for path in young) > old, "the clock moved"

    removed = used_records.collect(object_root, {named}, old)

    assert removed == 3
    assert used_records.read(object_root, _helper_result("a")) == [
        _helper_use(1, result=_helper_result("a"), outputs=(named,))
    ], "all its outputs are named"
    assert not _helper_folder(object_root, _helper_result("b")).exists(), "the folder goes too"
    assert used_records.read(object_root, _helper_result("c")) != [], "young"
    assert used_records.read(object_root, _helper_result("e")) == [
        _helper_use(2, result=_helper_result("e"), outputs=(gone,))
    ], "its young record keeps the folder"
    assert not _helper_folder(object_root).exists(), "what is no record goes once it is old"


@pytest.mark.parametrize(
    "outputs",
    [
        pytest.param(None, id="none"),
        pytest.param(1, id="a-number"),
        pytest.param([[_OUTPUT]], id="a-list-in-the-list"),
    ],
)
def test_collect_drops_a_record_whose_outputs_are_no_hashes_and_goes_on(
    tmp_path: pathlib.Path, outputs: object
) -> None:
    """Such a record (from a remote, or written by hand) names no output: ``pivot gc`` removes it
    as it removes one whose output is gone, and does not stop at it."""
    object_root = tmp_path / "files"
    used_records.add(object_root, [_helper_use(1, result=_helper_result("a"))])
    _helper_store(
        object_root,
        "bad.json",
        json.dumps({"version": 1, "uses": [{**_USE, "outputs": outputs}]}).encode(),
    )

    removed = used_records.collect(object_root, {_OUTPUT}, float("inf"))

    assert removed == 1
    assert not _helper_folder(object_root).exists()
    assert used_records.read(object_root, _helper_result("a")) != [], "all its outputs are named"
