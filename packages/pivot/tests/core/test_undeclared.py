"""``pivot.undeclared`` with a double in place of the engine's packages: ``tests/cli/test_undeclared.py``
runs the real ones."""

from __future__ import annotations

import concurrent.futures
import importlib.machinery
import json
import os
import pathlib
import struct
import sys
import threading
import time
import types as std_types
from typing import TYPE_CHECKING, Any

import incremental_python
import pytest

from pivot import config, undeclared
from pivot.storage import cache, run_writes, state
from pivot.types import (
    ArtifactTag,
    DeferredWrites,
    DirHash,
    FileHash,
    UndeclaredAnswer,
    UndeclaredFiles,
    UndeclaredFind,
    UndeclaredUse,
    identity_key,
)
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    import incremental_watch
    from pytest_mock import MockerFixture

    from pivot.types import FileHashEntry

_TICKS = 100 * undeclared._TICK_NS


def _helper_engine(
    monkeypatch: pytest.MonkeyPatch,
    answers: Mapping[str, str | bool | None] | None = None,
    library: bytes | None = b"library",
) -> None:
    """Put an engine in place that finds ``answers`` now, by path or variable."""
    python = std_types.ModuleType("incremental_python")
    watch = std_types.ModuleType("incremental_watch")
    found = answers if answers is not None else {}
    real = incremental_python.holds_now

    def answers_now(root: str, questions: Sequence[dict[str, Any]], *, key: bytes) -> str:
        assert len(key) == 32, "the engine takes a key of 32 bytes"
        return json.dumps([found[undeclared._path_of(question)] for question in questions])

    def holds_now(root: str, held: str, today: str, *, key: bytes) -> str:
        """The engine's own, which finds ``answers`` in place of what it would look up."""
        assert len(key) == 32, "the engine takes a key of 32 bytes"
        (result,), given = json.loads(held), json.loads(today)
        known = [question for question, _ in given]
        given += [
            (question, found[undeclared._path_of(question)])
            for question, _ in result["asked"]
            if question not in known
        ]
        return real(root, held, json.dumps(given))

    def write_library(content: bytes, directory: str) -> str:
        path = pathlib.Path(directory, "watch.so")
        path.write_bytes(content)
        return str(path)

    monkeypatch.setattr(python, "answers_now", answers_now, raising=False)
    monkeypatch.setattr(python, "holds_now", holds_now, raising=False)
    monkeypatch.setattr(python, "looks_of", incremental_python.looks_of, raising=False)
    monkeypatch.setattr(python, "watch_library", lambda: library, raising=False)
    monkeypatch.setattr(watch, "write_library", write_library, raising=False)
    monkeypatch.setitem(sys.modules, "incremental_python", python)
    monkeypatch.setitem(sys.modules, "incremental_watch", watch)


# ------------------------------------------------------------------------------------------------
# Whether something changed
# ------------------------------------------------------------------------------------------------


def _helper_fault(*_args: object, **_kwargs: object) -> None:
    raise RuntimeError("a fault of the engine")


def _helper_no_answer(*_args: object, **_kwargs: object) -> str:
    return "[]"


def _helper_empty_answer(*_args: object, **_kwargs: object) -> str:
    return "{}"


def _helper_asker(
    root: pathlib.Path,
    names: Sequence[str] = ("one",),
    excused: Mapping[str, str] | None = None,
) -> undeclared.Asker:
    """The ``Asker`` of a project in which each stage of ``names`` reads ``data/raw/a.txt`` and
    ``code.toml`` and writes ``data/skip/one.txt``, and whose settings excuse ``excused``."""
    stage = helpers.registry_stage_info(_helper_asker)
    stage["deps"] = {"a": helpers.artifact_ref("a.txt", tag=ArtifactTag.INPUT)}
    stage["outs"] = [helpers.artifact_ref("skip/one")]
    stage["code_deps"] = ["code.toml"]
    store = helpers.workspace_store(root, {"a.txt": "data/raw/a.txt"})
    stages = dict.fromkeys(names, stage)
    pipeline: Any = std_types.SimpleNamespace(
        list_stages=lambda: list(stages), get_stage=stages.__getitem__
    )
    return undeclared.Asker(root, store, pipeline, excused or {})


@pytest.fixture
def db(tmp_path: pathlib.Path) -> Generator[state.StateDB]:
    (tmp_path / "state").mkdir()
    with state.StateDB(tmp_path / "state") as made:
        yield made


def _helper_settled(
    asker: undeclared.Asker, db: state.StateDB, find: UndeclaredFind
) -> tuple[list[UndeclaredFind], list[FileHashEntry]]:
    """What is kept of a worker's ``find``, and the file hashes to save with it."""
    writes = DeferredWrites(
        undeclared_use=UndeclaredUse(result="this", finds=[find], files={}, unheard=["a program"])
    )
    asker.settle("one", writes, db)
    assert "undeclared_use" in writes and "file_hash_entries" in writes
    assert writes["undeclared_use"]["unheard"] == ["a program"]
    return writes["undeclared_use"]["finds"], writes["file_hash_entries"]


def _helper_find(
    name: str, answer: str | None = "then", *, carried: bool = False
) -> UndeclaredFind:
    kind = "variable" if name.isupper() else "file"
    return UndeclaredFind(question={kind: name}, answer=answer, carried=carried)


@pytest.mark.parametrize(
    ("finds", "reason"),
    [
        pytest.param([_helper_find("same")], None, id="nothing"),
        pytest.param(
            [_helper_find("same"), _helper_find("a")],
            "a changed; the result used it, and the stage does not declare it",
            id="one-file",
        ),
        pytest.param(
            [_helper_find("LEVEL"), _helper_find("a")],
            "the environment variable LEVEL, a changed; the result used them, and the stage does "
            + "not declare them",
            id="a-variable-and-a-file",
        ),
        pytest.param(
            [_helper_find(name) for name in "abcde"],
            "a, b, c and 2 more changed; the result used them, and the stage does not declare them",
            id="more-than-three",
        ),
        pytest.param(
            [_helper_find("a", carried=True)],
            "a changed; an import or an earlier stage in its worker used it, and the stage does not declare it",
            id="only-left-by-an-earlier-stage",
        ),
        pytest.param(
            [_helper_find("a", carried=True), _helper_find("b")],
            "a, b changed; the result used them, and the stage does not declare them",
            id="one-of-both",
        ),
        pytest.param(
            [_helper_find("same", None)],
            "same changed; the result used it, and the stage does not declare it",
            id="not-known-what-it-was",
        ),
    ],
)
def test_change_names_what_changed(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    finds: list[UndeclaredFind],
    reason: str | None,
) -> None:
    _helper_engine(monkeypatch, {"same": "then", "LEVEL": "now"} | dict.fromkeys("abcde", "now"))
    asker = _helper_asker(tmp_path)

    uses = [
        UndeclaredUse(result="other", finds=[], files={}, unheard=[]),
        UndeclaredUse(result="this", finds=finds, files={}, unheard=["a program"]),
    ]
    # What is known decides: where something changed, nobody asks for more
    unknown = ("a program",) if reason is None else ()
    assert asker.change(uses, "this", db, []) == UndeclaredAnswer(reason, unknown)
    assert asker.change(uses, "other", db, []) == UndeclaredAnswer()
    assert asker.change(uses, "a result nobody watched", db, []) == undeclared.NO_RECORD


_A_CHANGED = "a changed; the result used it, and the stage does not declare it"
_LEVEL_EXCUSED = "LEVEL changed; excused in the settings: only names the build"
_LOG_EXCUSED = "/else/log changed; excused in the settings: only goes into the log"


@pytest.mark.parametrize(
    ("finds", "changed", "excused"),
    [
        pytest.param([_helper_find("LEVEL")], None, (_LEVEL_EXCUSED,), id="a-variable"),
        pytest.param([_helper_find("/else/log")], None, (_LOG_EXCUSED,), id="an-outside-file"),
        pytest.param(
            [_helper_find("/else/log"), _helper_find("LEVEL", carried=True)],
            None,
            (_LOG_EXCUSED, _LEVEL_EXCUSED),
            id="both",
        ),
        pytest.param(
            [_helper_find("LEVEL"), _helper_find("a")],
            _A_CHANGED,
            (_LEVEL_EXCUSED,),
            id="one-of-two-is-excused",
        ),
        pytest.param([_helper_find("LEVEL", "now")], None, (), id="it-did-not-change"),
        pytest.param(
            [
                _helper_find("/else/log"),
                UndeclaredFind(question={"dir": "/else/log"}, answer="then", carried=False),
            ],
            None,
            (_LOG_EXCUSED,),
            id="two-questions-about-one-path",
        ),
        pytest.param(
            [UndeclaredFind(question={"link": "/else/log"}, answer=None, carried=False)],
            None,
            (f"nobody can tell whether {_LOG_EXCUSED}",),
            id="nobody-can-tell",
        ),
        pytest.param(
            [UndeclaredFind(question={"file": "LEVEL"}, answer="then", carried=False)],
            "LEVEL changed; the result used it, and the stage does not declare it",
            (),
            id="a-file-of-the-project-with-the-name-of-the-variable",
        ),
        pytest.param(
            [_helper_find("/else/log.old")],
            "/else/log.old changed; the result used it, and the stage does not declare it",
            (),
            id="a-path-that-begins-alike",
        ),
    ],
)
def test_change_of_what_the_settings_excuse_is_named_and_starts_nothing(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    finds: list[UndeclaredFind],
    changed: str | None,
    excused: tuple[str, ...],
) -> None:
    """What nobody knows is said as without the excuse, and the record stays as it is."""
    _helper_engine(monkeypatch, dict.fromkeys(("LEVEL", "a", "/else/log", "/else/log.old"), "now"))
    reasons = {"LEVEL": "only names the build", "/else/log": "only goes into the log"}
    asker = _helper_asker(tmp_path, excused=reasons)
    use = UndeclaredUse(result="this", finds=finds, files={}, unheard=["a program"])

    unknown = ("a program",) if changed is None else ()
    answer = asker.change([use], "this", db, [])
    assert answer == UndeclaredAnswer(changed, unknown, excused=excused)
    assert [_helper_settled(asker, db, find)[0] for find in finds] == [[find] for find in finds]
    without = _helper_asker(tmp_path).change([use], "this", db, [])
    assert (without.changed is None, without.excused) == (finds[0]["answer"] == "now", ())


@pytest.mark.parametrize("answer", ["then", "now"])
def test_excuse_of_what_only_an_import_used_takes_the_doubt_away_and_leaves_it_named(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    _helper_engine(monkeypatch, {"LEVEL": "now", "SEED": "now"})
    finds = [_helper_find("LEVEL", answer), _helper_find("SEED", "now")]
    for find in finds:
        find["unreached"] = ["seeds"]
    uses = [UndeclaredUse(result="this", finds=finds, files={}, unheard=["a program"])]

    asker = _helper_asker(tmp_path, excused={"LEVEL": "only names the build"})
    found = asker.change(uses, "this", db, [])
    assert found.excused == ((_LEVEL_EXCUSED,) if answer == "then" else ())
    assert (found.changed, found.unknown) == (None, ("a program",))
    (uncounted,) = found.uncounted
    assert uncounted.startswith("the environment variable LEVEL, the environment variable SEED: ")

    without = _helper_asker(tmp_path).change(uses, "this", db, [])
    assert without.uncounted == found.uncounted
    assert ("LEVEL" in without.unknown[0]) == (answer == "then")


def test_use_that_only_an_import_had_is_named_where_the_stage_runs_for_another(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _helper_engine(monkeypatch, {"LEVEL": "now", "SEED": "now"})
    seed = _helper_find("SEED", "now")
    seed["unreached"] = ["seeds"]
    use = UndeclaredUse(result="this", finds=[_helper_find("LEVEL"), seed], files={}, unheard=[])
    answer = _helper_asker(tmp_path).change([use], "this", db, [])
    assert answer.changed is not None and "LEVEL" in answer.changed
    (uncounted,) = answer.uncounted
    assert uncounted.startswith("the environment variable SEED: ")


def test_excuse_hides_the_password_of_a_url(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every command prints it, and the state database of none keeps it."""
    _helper_engine(monkeypatch, {"LEVEL": "now"})
    asker = _helper_asker(tmp_path, excused={"LEVEL": "as in https://me:word@host/page"})
    use = UndeclaredUse(result="this", finds=[_helper_find("LEVEL")], files={}, unheard=[])
    assert asker.change([use], "this", db, []).excused == (
        "LEVEL changed; excused in the settings: as in https://***@host/page",
    )


def test_result_is_named_by_its_outputs_too() -> None:
    """The same inputs can give another output, where something undeclared changed it."""
    one, two = FileHash(hash="1" * 16, isexec=False), FileHash(hash="2" * 16, isexec=False)

    assert undeclared.result_key("run", {"a": one, "b": two}) == undeclared.result_key(
        "run", {"b": two, "a": one}
    )
    assert undeclared.result_key("run", {"a": one}) != undeclared.result_key("run", {"a": two})


@pytest.mark.parametrize(
    ("holds_now", "why"),
    [
        pytest.param(_helper_fault, "a fault of the engine", id="it-raises"),
        pytest.param(_helper_no_answer, "TypeError", id="it-answers-something-else"),
        pytest.param(_helper_empty_answer, "KeyError", id="it-answers-nothing"),
    ],
)
def test_fault_of_the_engine_decides_as_with_the_setting_off(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    holds_now: Callable[..., object],
    why: str,
) -> None:
    _helper_engine(monkeypatch)
    monkeypatch.setattr("incremental_python.holds_now", holds_now)
    undeclared._say_unasked.cache_clear()
    asker = _helper_asker(tmp_path)

    uses = [UndeclaredUse(result="this", finds=[_helper_find("a")], files={}, unheard=[])]
    for _stage in range(2):
        answer = asker.change(uses, "this", db, [])
        assert answer.changed is None
        assert [why in one for one in answer.unknown] == [True]
    (told,) = caplog.messages
    assert why in told


@pytest.mark.parametrize(
    ("name", "compared", "compared_carried"),
    [
        pytest.param("table.yaml", True, True, id="nobody-declares-it"),
        pytest.param("data/raw/a.txt", True, False, id="an-input"),
        pytest.param("code.toml", True, False, id="a-code-file"),
        pytest.param("data/skip/one.txt", False, False, id="an-output"),
        pytest.param("data/skip/one.txt/part", False, False, id="in-an-output"),
        pytest.param("data/skip", False, False, id="the-folder-of-an-output"),
        pytest.param("data/skip/.pivot-staged.one.txt", False, False, id="an-output-in-the-making"),
        pytest.param("data/skip/.pivot-staged-1.two/part", False, False, id="in-one-in-the-making"),
        pytest.param("data/skip/one.txt-more", True, True, id="a-name-that-begins-alike"),
    ],
)
def test_what_a_stage_declares_is_left_to_pivot(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    compared: bool,
    compared_carried: bool,
) -> None:
    """An output is never compared, nor the folders above it, which the run itself writes. An
    input is, but where only an earlier stage of the same worker took it. What is not compared
    does not go into the record either: later no stage may declare it."""
    _helper_engine(monkeypatch, {name: "now", str(tmp_path / name): "now"})
    asker = _helper_asker(tmp_path)

    for carried, expected in ((False, compared), (True, compared_carried)):
        for path in (name, str(tmp_path / name)):
            find = _helper_find(path, carried=carried)
            use = UndeclaredUse(result="this", finds=[find], files={}, unheard=[])
            changed = asker.change([use], "this", db, []).changed
            assert (changed is not None) is expected, (path, carried)
            assert _helper_settled(asker, db, find)[0] == ([find] if expected else [])


@pytest.fixture
def reads(mocker: MockerFixture) -> Callable[[], list[str]]:
    """The files that Pivot read for their hash, by name."""
    spy = mocker.spy(cache, "hash_file")
    return lambda: [call.args[0].name for call in spy.call_args_list]


def test_file_that_many_stages_used_is_read_once(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    reads: Callable[[], list[str]],
) -> None:
    """In each state of it, by whatever name. Whoever saves the hashes gets each that the database
    lacks."""
    _helper_engine(monkeypatch)
    table, link = tmp_path / "table.bin", tmp_path / "link.bin"
    table.write_text("1")
    link.symlink_to("table.bin")
    find = _helper_find("table.bin", undeclared._look(str(table)))
    asker = _helper_asker(tmp_path)

    finds, read = _helper_settled(asker, db, find)
    (tmp_path / "other").mkdir()
    with state.StateDB(tmp_path / "other") as other:
        assert _helper_settled(asker, other, find) == (finds, read)
    assert _helper_settled(asker, db, find) == (finds, []), "the stage before saves it"
    by_link = _helper_find("link.bin", undeclared._look(str(link)))
    content = cache.hash_file(table)[0]
    assert _helper_settled(asker, db, by_link) == ([_helper_find("link.bin", content)], read)
    db.save_file_hash_entries(read)
    assert _helper_settled(asker, db, find) == (finds, [])
    uses = [UndeclaredUse(result="this", finds=finds, files={}, unheard=[])]
    for asks in (asker, _helper_asker(tmp_path)):
        assert asks.change(uses, "this", db, read_now := []) == UndeclaredAnswer()
        assert read_now == []
    assert reads() == ["table.bin"] * 2, "the second by this test"
    assert finds == [_helper_find("table.bin", content)]

    before = table.stat()
    asker.stage_starts()
    table.write_text("2")
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))
    asker.stage_ended()
    for _stage in range(3):
        reason = "table.bin changed; the result used it, and the stage does not declare it"
        assert asker.change(uses, "this", db, read_now := []).changed == reason
        assert len(read_now) == 1
    assert reads() == ["table.bin"] * 3, "the second by this test"


@pytest.fixture
def looks(mocker: MockerFixture) -> Callable[[], int]:
    """How often Pivot looked at a file."""
    spy = mocker.spy(undeclared, "_readable")
    return lambda: spy.call_count


def _helper_use(asker: undeclared.Asker, db: state.StateDB, path: pathlib.Path) -> UndeclaredUse:
    find = _helper_find(path.name, undeclared._look(str(path)))
    return UndeclaredUse(
        result="this", finds=_helper_settled(asker, db, find)[0], files={}, unheard=[]
    )


def test_stages_that_are_decided_at_once_look_at_a_file_once(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    looks: Callable[[], int],
) -> None:
    _helper_engine(monkeypatch)
    table = tmp_path / "table.bin"
    table.write_text("1")
    asker = _helper_asker(tmp_path)
    use, before = _helper_use(asker, db, table), looks()

    begin = threading.Barrier(8)

    def decide(_stage: int) -> UndeclaredAnswer:
        begin.wait()
        return asker.change([use], "this", db, [])

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert set(pool.map(decide, range(8))) == {UndeclaredAnswer()}
    assert looks() == before + 1


def test_stage_that_left_a_file_as_the_one_before_is_recorded_without_a_look(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    looks: Callable[[], int],
) -> None:
    """Each worker looked at the file as its stage ended. One that found it as an earlier one did
    had the same content before it, also where the file changed since."""
    _helper_engine(monkeypatch)
    table = tmp_path / "table.bin"
    table.write_text("1")
    asker = _helper_asker(tmp_path)
    find = _helper_find("table.bin", undeclared._look(str(table)))
    (first,), _ = _helper_settled(asker, db, find)
    assert first["answer"] == cache.hash_file(table)[0]
    before = looks()
    time.sleep(0.02)  # past the clock's tick
    table.write_text("2")

    assert _helper_settled(asker, db, find) == ([first], [])
    assert looks() == before
    now = _helper_find("table.bin", undeclared._look(str(table)))
    (second,), _ = _helper_settled(asker, db, now)
    assert second["answer"] == cache.hash_file(table)[0] != first["answer"]


@pytest.mark.parametrize(
    "when", ["it-ended", "it-runs", "it-ran-at-the-look", "it-runs-at-both", "restored"]
)
def test_look_from_before_something_of_the_run_could_write_is_not_taken(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """A stage writes what another one reads and no stage declares."""
    _helper_engine(monkeypatch)
    table = tmp_path / "table.bin"
    table.write_text("1")
    asker = _helper_asker(tmp_path)
    use = _helper_use(asker, db, table)
    if when in ("it-ran-at-the-look", "it-runs-at-both"):
        asker.stage_starts()
    assert asker.change([use], "this", db, []) == UndeclaredAnswer()

    time.sleep(0.02)  # past the clock's tick
    if when in ("it-ended", "it-runs"):
        asker.stage_starts()
    table.write_text("2")
    if when in ("it-ended", "it-ran-at-the-look"):
        asker.stage_ended()
    elif when == "restored":
        run_writes.disk_written([tmp_path / "output"])
    assert "table.bin changed" in str(asker.change([use], "this", db, []).changed)


def test_path_that_many_stages_declare_is_resolved_once(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Hundreds of stages share their code files, and every command asks about each stage."""
    _helper_engine(monkeypatch)
    asker = _helper_asker(tmp_path, ("one", "two", "three"))
    real = mocker.spy(os.path, "realpath")
    for _stage in range(3):
        use = UndeclaredUse(result="this", finds=[], files={}, unheard=[])
        assert asker.change([use], "this", db, []) == UndeclaredAnswer()
    resolved = [str(call.args[0]) for call in real.call_args_list]
    assert str(tmp_path / "code.toml") in resolved
    assert len(resolved) == len(set(resolved))


def test_link_above_many_inputs_is_followed_once_per_decision(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
) -> None:
    """Every decision asks where the links lead by now, and a data folder can hold thousands."""
    _helper_engine(monkeypatch)
    (tmp_path / "disk").mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "disk", target_is_directory=True)
    folders = [f"data/raw/{number}" for number in range(20)]
    for folder in folders:
        (tmp_path / folder).mkdir(parents=True)
    stage = helpers.registry_stage_info(_helper_asker)
    stage["deps"] = {
        folder: helpers.artifact_ref(f"{number}.txt", tag=ArtifactTag.INPUT)
        for number, folder in enumerate(folders)
    }
    bindings = {f"{number}.txt": f"{folder}/a.txt" for number, folder in enumerate(folders)}
    pipeline: Any = std_types.SimpleNamespace(
        list_stages=lambda: ["one"], get_stage={"one": stage}.__getitem__
    )
    asker = undeclared.Asker(tmp_path, helpers.workspace_store(tmp_path, bindings), pipeline, {})
    use = UndeclaredUse(result="this", finds=[], files={}, unheard=[])
    asker.change([use], "this", db, [])

    real = mocker.spy(os.path, "realpath")
    asker.change([use], "this", db, [])
    assert [str(call.args[0]) for call in real.call_args_list] == [str(tmp_path / "data")]


@pytest.mark.parametrize(
    "fault", ["another-write", "another-file", "gone", "not-read", "before-its-read", "in-its-read"]
)
def test_file_that_looks_different_once_it_is_read_is_not_known(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Between the end of the stage and the end of the read, whatever its size and its time. Nor is
    it known for the next stage that left the file with that look."""
    _helper_engine(monkeypatch)
    table, other = tmp_path / "table.bin", tmp_path / "other.bin"
    table.write_text("1")
    other.write_text("2")
    before = table.stat()
    find = _helper_find("table.bin", undeclared._look(str(table)))
    if fault == "another-write":
        time.sleep(0.02)  # past the clock's tick
        table.write_text("2")
        os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif fault == "another-file":
        os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
        other.replace(table)
    elif fault == "gone":
        table.unlink()
    elif fault == "not-read":
        monkeypatch.setattr(cache, "hash_file", _helper_fault)
    else:
        time.sleep(0.02)  # past the clock's tick
        real_contents, real_read = cache._hash_contents, os.read

        def written_first(*args: Any) -> tuple[str, bool]:
            table.write_text("2")
            return real_contents(*args)

        def written_once_it_began(descriptor: int, size: int) -> bytes:
            begun = real_read(descriptor, 0)
            table.write_text("2")
            return begun + real_read(descriptor, size)

        if fault == "before-its-read":
            monkeypatch.setattr(cache, "_hash_contents", written_first)
        else:
            monkeypatch.setattr(os, "read", written_once_it_began)

    asker = _helper_asker(tmp_path)
    for _stage in range(2):
        finds, _ = _helper_settled(asker, db, find)
        assert finds == [_helper_find("table.bin", None)]


def _helper_files(folder: pathlib.Path, *names: str) -> UndeclaredFiles:
    """These files as a worker sends them: with their looks."""
    found = [(folder / name).stat() for name in names]
    looks = [(at.st_ino, at.st_size, at.st_mtime_ns, at.st_ctime_ns, at.st_dev) for at in found]
    packed = b"".join(struct.pack("<5Q", *look) for look in looks)
    return UndeclaredFiles(names="/".join(names), answers=packed, looks=None)


def _helper_kept(files: UndeclaredFiles, *hashes: str) -> UndeclaredFiles:
    """A worker's ``files`` with these contents, all of which stay as they look."""
    assert isinstance(files["answers"], bytes)
    looks = undeclared._digest_of(files["answers"])
    return UndeclaredFiles(names=files["names"], answers=" ".join(hashes), looks=looks)


def _helper_settled_files(
    asker: undeclared.Asker, db: state.StateDB, files: dict[str, UndeclaredFiles]
) -> tuple[dict[str, UndeclaredFiles], list[FileHashEntry]]:
    """What is kept of a worker's ``files``, and the file hashes to save with it."""
    use = UndeclaredUse(result="this", finds=[], files=files, unheard=[])
    writes = DeferredWrites(undeclared_use=use)
    asker.settle("one", writes, db)
    assert "undeclared_use" in writes and "file_hash_entries" in writes
    assert writes["undeclared_use"]["finds"] == []
    return writes["undeclared_use"]["files"], writes["file_hash_entries"]


@pytest.fixture
def tables(tmp_path: pathlib.Path) -> pathlib.Path:
    """A folder with a.txt, b.txt and c.txt."""
    (tmp_path / "tables").mkdir()
    for name in "abc":
        (tmp_path / "tables" / f"{name}.txt").write_text(name)
    return tmp_path / "tables"


@pytest.mark.parametrize("folder", ["tables", "", "/"])
def test_files_of_a_folder_are_looked_at_once_for_all_stages(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    tables: pathlib.Path,
    looks: Callable[[], int],
    reads: Callable[[], list[str]],
    folder: str,
) -> None:
    """As its run ends, and as a command decides about it: in the project or outside of it."""
    _helper_engine(monkeypatch)
    root = tmp_path if folder == "tables" else tables if not folder else tmp_path / "project"
    root.mkdir(exist_ok=True)
    place = {"tables": "tables", "": ".", "/": str(tables)}[folder]
    asker, files = _helper_asker(root), _helper_files(tables, "a.txt", "b.txt", "c.txt")
    kept, read = _helper_settled_files(asker, db, {place: files})
    hashes = [cache.hash_file(tables / f"{name}.txt")[0] for name in "abc"]
    assert kept == {place: _helper_kept(files, *hashes)}
    assert [entry[6] for entry in read] == hashes

    before = looks()
    assert _helper_settled_files(asker, db, {place: files}) == (kept, [])
    assert looks() == before, "the next stage left them alike"
    some = _helper_files(tables, "a.txt", "c.txt")
    assert _helper_settled_files(asker, db, {place: some}) == (
        {place: _helper_kept(some, hashes[0], hashes[2])},
        [],
    )
    assert looks() == before, "nor are those of a stage that read others too"

    db.save_file_hash_entries(read)
    use = UndeclaredUse(result="this", finds=[], files=kept, unheard=[])
    for asks in (asker, _helper_asker(root)):
        assert asks.change([use], "this", db, read_now := []) == UndeclaredAnswer()
        assert read_now == []
    assert looks() == before, "they look as they did"
    assert reads() == ["a.txt", "b.txt", "c.txt"] * 2, "the second time by this test"
    asker.stage_starts()
    os.utime(tables / "b.txt", ns=(1, 1))
    asker.stage_ended()
    for _stage in range(3):
        assert asker.change([use], "this", db, read_now := []) == UndeclaredAnswer()
        assert [entry[6] for entry in read_now] == [hashes[1]]
    assert looks() == before + 3
    assert reads() == [*["a.txt", "b.txt", "c.txt"] * 2, "b.txt"]


@pytest.mark.parametrize("has_fault", [False, True])
def test_stages_that_are_decided_at_once_share_the_looks_at_a_folder(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    tables: pathlib.Path,
    has_fault: bool,
) -> None:
    """Where the one that takes them has a fault, the others take their own."""
    _helper_engine(monkeypatch)
    asker, files = _helper_asker(tmp_path), _helper_files(tables, "a.txt", "b.txt", "c.txt")
    kept, _ = _helper_settled_files(asker, db, {"tables": files})
    use = UndeclaredUse(result="this", finds=[], files=kept, unheard=[])
    begin, another, asked = threading.Barrier(4), threading.Event(), list[str]()
    real = incremental_python.looks_of

    def looks_of(folder: str, names: str) -> bytes:
        asked.append(folder)
        if len(asked) > 1:
            another.set()
        elif another.wait(0.5) or has_fault:
            raise OSError("a fault")
        return real(folder, names)

    monkeypatch.setattr(sys.modules["incremental_python"], "looks_of", looks_of)

    def decide(_stage: int) -> UndeclaredAnswer | None:
        begin.wait()
        try:
            return asker.change([use], "this", db, [])
        except OSError:
            return None

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        answers = [*pool.map(decide, range(4))]
    assert answers.count(UndeclaredAnswer()) == (3 if has_fault else 4)
    assert len(asked) == (4 if has_fault else 1)


def test_files_that_look_as_a_result_before_left_them_are_recorded_without_a_look(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    tables: pathlib.Path,
    looks: Callable[[], int],
) -> None:
    """By a later command too, and whatever they are by now."""
    _helper_engine(monkeypatch)
    names = "a.txt", "b.txt", "c.txt"
    files = {"tables": _helper_files(tables, *names)}
    kept, read = _helper_settled_files(_helper_asker(tmp_path), db, files)
    use = UndeclaredUse(result="before", finds=[], files=kept, unheard=[])
    db.apply_deferred_writes("one", DeferredWrites(undeclared_use=use, file_hash_entries=read))
    before = looks()
    time.sleep(0.02)  # past the clock's tick
    (tables / "b.txt").write_text("B")
    assert _helper_settled_files(_helper_asker(tmp_path), db, files) == (kept, [])
    assert looks() == before

    changed = {"tables": _helper_files(tables, *names)}
    now, _ = _helper_settled_files(_helper_asker(tmp_path), db, changed)
    assert now["tables"]["answers"] != kept["tables"]["answers"]
    assert now["tables"]["looks"] != kept["tables"]["looks"]
    fewer = {"tables": _helper_files(tables, "a.txt", "b.txt")}
    now, _ = _helper_settled_files(_helper_asker(tmp_path), db, fewer)
    assert now["tables"]["names"] == "a.txt/b.txt"


def test_files_that_can_change_and_look_as_before_are_compared_by_their_content(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    tables: pathlib.Path,
) -> None:
    _helper_engine(monkeypatch)
    monkeypatch.setattr(cache, "hash_file", lambda path, *, pending: ("1f", path.stat()))
    files = {"tables": _helper_files(tables, "a.txt", "b.txt")}
    kept, read = _helper_settled_files(_helper_asker(tmp_path), db, files)
    assert kept == {"tables": UndeclaredFiles(names="a.txt/b.txt", answers="1f 1f", looks=None)}
    assert read == []
    use = UndeclaredUse(result="this", finds=[], files=kept, unheard=[])
    monkeypatch.setattr(cache, "hash_file", lambda path, *, pending: ("2e", path.stat()))
    changed = _helper_asker(tmp_path).change([use], "this", db, []).changed
    assert "tables/a.txt" in str(changed) and "tables/b.txt" in str(changed)


@pytest.mark.parametrize("edit", ["changed", "gone", "emptied", "not-known"])
def test_file_of_a_folder_that_changed_is_named(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    tables: pathlib.Path,
    edit: str,
) -> None:
    _helper_engine(monkeypatch, {"tables/b.txt": False if edit == "gone" else "nothing in it"})
    asker, files = _helper_asker(tmp_path), _helper_files(tables, "a.txt", "b.txt", "c.txt")
    if edit == "not-known":
        time.sleep(0.02)  # past the clock's tick
        (tables / "b.txt").write_text("B")
    kept, _ = _helper_settled_files(asker, db, {"tables": files})
    use = UndeclaredUse(result="this", finds=[], files=kept, unheard=[])
    if edit == "changed":
        (tables / "b.txt").write_text("other")
    elif edit == "gone":
        (tables / "b.txt").unlink()
    elif edit == "emptied":
        (tables / "b.txt").write_text("")

    reason = "tables/b.txt changed; the result used it, and the stage does not declare it"
    for asks in (asker, _helper_asker(tmp_path)):
        for _stage in range(2):
            assert asks.change([use], "this", db, []) == UndeclaredAnswer(reason)


def test_file_of_an_outside_folder_is_excused_by_its_name_alone(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    tables: pathlib.Path,
) -> None:
    _helper_engine(monkeypatch)
    (root := tmp_path / "project").mkdir()
    excused = {str(tables / "b.txt"): "only goes into the log"}
    asker = _helper_asker(root, excused=excused)
    files = {str(tables): _helper_files(tables, "a.txt", "b.txt", "c.txt")}
    kept, _ = _helper_settled_files(asker, db, files)
    use = UndeclaredUse(result="this", finds=[], files=kept, unheard=[])
    (tables / "b.txt").write_text("other")
    answer = asker.change([use], "this", db, [])
    assert answer == UndeclaredAnswer(
        excused=(f"{tables}/b.txt changed; excused in the settings: only goes into the log",)
    )
    assert f"{tables}/b.txt" in str(_helper_asker(root).change([use], "this", db, []).changed)
    (tables / "c.txt").write_text("other")
    answer = _helper_asker(root, excused=excused).change([use], "this", db, [])
    assert f"{tables}/c.txt changed; the result" in str(answer.changed)
    assert len(answer.excused) == 1


def test_files_that_a_stage_declares_are_left_out_of_their_folder(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An output is never compared, also where a stage declares it only after the run."""
    _helper_engine(monkeypatch)
    names = ["data/raw/a.txt", "data/skip/a.txt", "data/skip/one.txt", "data/skip/one.txt-more"]
    staged = ["data/skip/.pivot-staged.one.txt", "data/skip/.pivot-staged-1.two/part"]
    for name in (*names, *staged):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("1")
    given = dict[str, UndeclaredFiles]()
    for folder in {os.path.dirname(name) for name in (*names, *staged)}:
        inside = sorted(path.name for path in (tmp_path / folder).iterdir() if path.is_file())
        given[folder] = _helper_files(tmp_path / folder, *inside)
    kept, _ = _helper_settled_files(_helper_asker(tmp_path), db, given)
    assert {folder: files["names"] for folder, files in kept.items()} == {
        "data/raw": "a.txt",
        "data/skip": "a.txt/one.txt-more",
    }

    content = cache.hash_file(tmp_path / names[0])[0]
    before = UndeclaredFiles(names="a.txt/one.txt", answers=f"{content} {content}", looks=None)
    use = UndeclaredUse(result="this", finds=[], files={"data/skip": before}, unheard=[])
    (tmp_path / "data/skip/one.txt").write_text("2")
    assert _helper_asker(tmp_path).change([use], "this", db, []) == UndeclaredAnswer()
    (tmp_path / "data/skip/a.txt").write_text("2")
    assert "data/skip/a.txt changed" in str(
        _helper_asker(tmp_path).change([use], "this", db, []).changed
    )


def test_files_of_a_folder_leave_out_temporary_ones_and_modules(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tables: pathlib.Path
) -> None:
    """The fingerprint covers the modules of the project, and the next session has other temporary
    files."""
    for name, file in (("in_tables", "tables/b.txt"), ("beside", "pipeline.txt")):
        module = std_types.ModuleType(name)
        module.__file__ = str(tmp_path / file)
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "pipeline.txt").write_text("1")
    every = _helper_files(tables, "a.txt", "b.txt", "c.txt")
    here = _helper_files(tmp_path, "pipeline.txt")
    given = {"tables": every, "/tmp/mine": every, "/tmpx": every, ".": here}
    record = _helper_record(
        plain={folder: (one["names"], one["answers"]) for folder, one in given.items()}
    )
    found = undeclared._files(str(tmp_path), record, ("/tmp/",))
    assert found == {"tables": _helper_files(tables, "a.txt", "c.txt"), "/tmpx": every}


def test_only_a_file_with_a_content_has_a_look(tmp_path: pathlib.Path) -> None:
    """The engine answers for the rest: what ``/proc`` holds changes under one stat."""
    (tmp_path / "empty").touch()
    (tmp_path / "link").symlink_to("file")
    assert undeclared._look(str(tmp_path / "link")) is None, "it leads nowhere"
    (tmp_path / "file").write_text("1")

    assert undeclared._look(str(tmp_path / "link")) == undeclared._look(str(tmp_path / "file"))
    for path in (tmp_path, tmp_path / "empty", "/proc/self/stat", "/dev/null"):
        assert undeclared._look(str(path)) is None


# ------------------------------------------------------------------------------------------------
# What the answer was when the stage looked
# ------------------------------------------------------------------------------------------------


def _helper_record(**planned: Any) -> incremental_watch.Record:
    empty: incremental_watch.Record = {
        "files": [],
        "plain": {},
        "links": [],
        "itself": [],
        "dirs": [],
        "made_in": {},
        "others_in": {},
        "missed": [],
        "unheard": [],
        "earlier": [],
        "earlier_variables": [],
        "earlier_unseen": [],
        "unreached": {},
        "unreached_variables": {},
        "missed_lines": [],
        "of_project": [],
        "named": [],
        "began": 0,
        "as_of": {},
        "got": {},
        "own_changed": [],
        "found_in": {},
        "ways": " library ",
    }
    return {**empty, **planned}  # pyright: ignore[reportReturnType] - the keys a test plans


_SUFFIXES = importlib.machinery.all_suffixes()


@pytest.mark.parametrize(
    ("record", "compared"),
    [
        pytest.param({"links": ["m.py", "m.so"]}, ["m.py", "m.so"], id="looks-of-the-stage"),
        pytest.param(
            {"links": ["m", *(f"m{suffix}" for suffix in _SUFFIXES)]}, [], id="an-import-in-vain"
        ),
        pytest.param(
            {
                "files": ["m/__init__.py", "m/a.txt"],
                "links": ["m", *(f"m/__init__{suffix}" for suffix in _SUFFIXES if suffix != ".py")],
            },
            ["m/a.txt"],
            id="an-imported-package",
        ),
        pytest.param(
            {"files": ["a.txt"], "links": ["b"], "itself": ["a.txt", "b"]},
            ["a.txt", "b", "a.txt"],
            id="a-file-that-it-also-asked-whether-it-is-a-link",
        ),
    ],
)
def test_only_what_an_import_looked_for_is_left_out(
    tmp_path: pathlib.Path, record: Mapping[str, Any], compared: list[str]
) -> None:
    questions = undeclared._questions(str(tmp_path), _helper_record(**record), ())

    assert [undeclared._path_of(question) for question in questions] == compared


@pytest.mark.parametrize(
    ("question", "now", "record", "then"),
    [
        pytest.param({"file": "a"}, "digest", {}, "digest", id="untouched-since"),
        pytest.param({"file": "a"}, "digest", {"began": -_TICKS}, None, id="changed-since"),
        pytest.param(
            {"file": "a"}, "digest", {"as_of": {"a": -_TICKS}}, None, id="changed-since-its-look"
        ),
        pytest.param(
            {"file": "a"},
            "digest",
            {"began": -_TICKS, "got": {"a": None}},
            False,
            id="was-not-there",
        ),
        pytest.param(
            {"link": "a"},
            "file",
            {"began": -_TICKS, "got": {"a": "file"}},
            "file",
            id="is-what-it-was",
        ),
        pytest.param({"file": "gone"}, False, {"began": -_TICKS}, None, id="its-folder-changed"),
        pytest.param(
            {"file": "gone"},
            False,
            {"began": -_TICKS, "own_changed": ["gone"]},
            False,
            id="the-stage-took-it-away",
        ),
        pytest.param(
            {"file": "gone"},
            False,
            {"began": -_TICKS, "own_changed": ["beside"]},
            None,
            id="the-stage-wrote-beside-it",
        ),
        pytest.param({"file": "no/such/file"}, False, {}, False, id="its-folder-is-not-there"),
        pytest.param(
            {"file": "no/such/file"}, False, {"began": -_TICKS}, None, id="its-folder-can-be-gone"
        ),
        pytest.param(
            {"file": "no/such/file"},
            False,
            {"began": -_TICKS, "own_changed": ["no"]},
            False,
            id="the-stage-took-its-folder-away",
        ),
        pytest.param(
            {"file": "here/gone"},
            False,
            {"own_changed": ["gone"]},
            False,
            id="the-stage-took-it-away-through-a-link",
        ),
        pytest.param(
            {"file": "here/gone"},
            False,
            {"began": -_TICKS, "own_changed": ["gone"]},
            None,
            id="the-link-on-the-way-can-have-led-elsewhere",
        ),
        pytest.param(
            {"file": "here/gone"},
            False,
            {"began": -_TICKS, "own_changed": ["gone", "here"]},
            None,
            id="nor-does-the-stage-know-the-last-to-change-the-link",
        ),
        pytest.param({"link": "b"}, "link gone", {}, "link gone", id="a-link-to-nothing"),
        pytest.param({"link": "."}, "directory", {"began": -_TICKS}, "directory", id="a-folder"),
        pytest.param(
            {"link": "."}, "directory", {"as_of": {".": 0}}, None, id="a-folder-is-there-only-now"
        ),
        pytest.param({"file": "a"}, "digest", {"as_of": {"a": 0}}, None, id="another-is-there-now"),
        pytest.param({"dir": "."}, "now", {"found_in": {".": "then"}}, "then", id="names-it-got"),
        pytest.param({"dir": "x"}, "now", {"found_in": {"x": None}}, False, id="no-such-folder"),
        pytest.param({"dir_without": [".", ["a"]]}, "now", {}, "now", id="names-untouched"),
    ],
)
def test_answer_is_the_one_the_stage_had(
    tmp_path: pathlib.Path,
    question: dict[str, Any],
    now: str | bool,
    record: Mapping[str, Any],
    then: str | bool | None,
) -> None:
    """``began`` and ``as_of`` are given from the last change of the files: a stage that began
    before it cannot tell what it saw. An ``as_of`` of 0 says that it was something else."""
    (tmp_path / "a").write_text("1")
    (tmp_path / "b").symlink_to("gone")
    (tmp_path / "here").symlink_to(".")
    last = max((tmp_path / "a").stat().st_ctime_ns, tmp_path.stat().st_mtime_ns)
    planned = _helper_record(**{"began": _TICKS, **record})
    planned["began"] += last
    planned["as_of"] = {name: at and last + at for name, at in planned["as_of"].items()}

    assert undeclared._then(tmp_path, planned, question, now, {}) == then


@pytest.mark.parametrize(
    ("moves", "links", "path", "is_known"),
    [
        pytest.param({}, {}, "second/sub/file", True, id="nothing"),
        pytest.param({"new": "one/sub/new"}, {}, "second/sub/file", True, id="a-new-name-beside"),
        pytest.param(
            {"one": "before", "other": "one"},
            {},
            "one/sub/file",
            False,
            id="another-folder-in-its-place",
        ),
        pytest.param(
            {"one": "before", "other": "one"},
            {},
            "second/sub/file",
            False,
            id="another-folder-where-links-lead",
        ),
        pytest.param(
            {}, {"second": "other"}, "second/sub/file", False, id="another-link-in-its-place"
        ),
        pytest.param(
            {}, {"first": "other"}, "second/sub/file", False, id="another-link-where-a-link-leads"
        ),
        pytest.param({"one": "gone"}, {}, "second/sub/file", False, id="a-link-leads-nowhere"),
        pytest.param(
            {}, {"second": "second"}, "second/sub/file", False, id="a-link-leads-to-itself"
        ),
    ],
)
def test_answer_is_not_known_where_something_above_the_file_moved(
    tmp_path: pathlib.Path,
    moves: Mapping[str, str],
    links: Mapping[str, str],
    path: str,
    is_known: bool,
) -> None:
    """The file that is there now has an old time itself."""
    (tmp_path / "new").touch()
    for folder in ("one", "other"):
        (tmp_path / folder / "sub").mkdir(parents=True)
        (tmp_path / folder / "sub" / "file").write_text(folder)
    (tmp_path / "first").symlink_to("one")
    (tmp_path / "second").symlink_to("first")
    time.sleep(3 * undeclared._TICK_NS / 1e9)
    record = _helper_record(began=time.time_ns())
    for of, to in moves.items():
        (tmp_path / of).rename(tmp_path / to)
    for link, to in links.items():
        (tmp_path / link).unlink()
        (tmp_path / link).symlink_to(to)
    now = "digest" if (tmp_path / path).exists() else False

    then = undeclared._then(tmp_path, record, {"file": path}, now, {})

    assert then == (now if is_known else None)


# ------------------------------------------------------------------------------------------------
# Whether the workers can be watched
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def setting_on(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> Generator[pathlib.Path]:
    """The setting is on; yields the empty temporary directory of the test. The watch that the test
    made, or could not make, is forgotten after it: the next test makes its own."""
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(config, "get_watch_undeclared", lambda: True)
    monkeypatch.setattr("tempfile.tempdir", str(temporary))
    undeclared._made_watch.cache_clear()
    yield temporary
    undeclared._made_watch.cache_clear()


def test_watch_is_off_by_default() -> None:
    assert undeclared.watch() is None


def test_watch_is_made_once(setting_on: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _helper_engine(monkeypatch)

    made = undeclared.watch()

    assert made is not None
    assert undeclared.watch() is made
    assert [str(path) for path in setting_on.iterdir()] == [made.directory]


def test_nobody_watches_on_a_mac(
    setting_on: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """That is no fault, and `pivot status --explain` tells it of each stage."""
    _helper_engine(monkeypatch, library=None)
    monkeypatch.setattr(sys, "platform", "darwin")

    assert undeclared.watch() is None
    assert list(setting_on.iterdir()) == []
    assert caplog.messages == []


def test_python_is_watched_on_linux_where_the_engine_has_no_library(
    setting_on: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As on another processor than x86-64, where C code and programs are not heard."""
    _helper_engine(monkeypatch, library=None)
    monkeypatch.setattr(sys, "platform", "linux")

    made = undeclared.watch()

    assert made is not None
    assert made.library is None
    assert [str(path) for path in setting_on.iterdir()] == [made.directory]


def test_place_that_cannot_hold_the_library_leaves_the_stages_unwatched(
    setting_on: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _helper_engine(monkeypatch)
    blank = setting_on / "with blank"
    blank.mkdir()
    for temporary, why in ((blank, "a blank or a colon"), (setting_on / "gone", "No such file")):
        monkeypatch.setattr("tempfile.tempdir", str(temporary))
        undeclared._made_watch.cache_clear()
        caplog.clear()

        assert undeclared.watch() is None
        assert undeclared.watch() is None
        (told,) = caplog.messages
        assert why in told


def test_fork_leaves_the_watch_of_its_parent(
    setting_on: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """A fork ends with the handlers of its parent, and must not take the parent's directory."""
    _helper_engine(monkeypatch)
    made = undeclared.watch()
    assert made is not None
    registered = mocker.patch("atexit.register")
    parent = os.getpid()
    monkeypatch.setattr("os.getpid", lambda: parent + 1)

    undeclared._remove(made.directory, parent)
    of_the_fork = undeclared.watch()

    assert of_the_fork is not None
    assert pathlib.Path(made.directory).is_dir()
    registered.assert_called_once_with(undeclared._remove, of_the_fork.directory, parent + 1)
    undeclared._remove(of_the_fork.directory, parent + 1)
    assert not pathlib.Path(of_the_fork.directory).exists()


def _helper_worker(place: pathlib.Path) -> undeclared._Worker:
    return undeclared._Worker(undeclared.Watch(str(place), "watch.so"), str(place), (), {})


def _helper_finish(monkeypatch: pytest.MonkeyPatch, **planned: Any) -> None:
    """Put an engine in place whose stage ends with the record of ``planned``."""
    _helper_engine(monkeypatch)

    def finish_stage(_outs: Sequence[str], *, by_folder: bool) -> incremental_watch.Record:
        return _helper_record(**planned)

    monkeypatch.setattr("incremental_watch.finish_stage", finish_stage, raising=False)


_PROGRAM = "nobody watched what tool used"
_VARIABLES = "it took all variables at once"


@pytest.mark.parametrize(
    ("record", "unheard"),
    [
        pytest.param({}, [], id="all-was-heard"),
        pytest.param(
            {"unheard": [_PROGRAM], "missed": [_VARIABLES]}, [_PROGRAM, _VARIABLES], id="both-lists"
        ),
        pytest.param(
            {
                "missed": ["the number of a line", _VARIABLES],
                "missed_lines": ["the number of a line"],
            },
            [_VARIABLES],
            id="not-the-number-of-a-line",
        ),
        pytest.param(
            {
                "missed": ["a library can have kept it"],
                "earlier_unseen": ["a library can have kept it"],
            },
            [],
            id="not-what-each-later-stage-of-the-worker-would-say",
        ),
        pytest.param(
            {"unheard": [f"tool {number}" for number in range(5)]},
            ["tool 0", "tool 1", "tool 2", "2 more of these"],
            id="more-than-three",
        ),
        pytest.param(
            {"unheard": ["started https://me:secret@host/image", "a file \udcff"]},
            ["started https://***@host/image", "a file \\udcff"],
            id="as-it-can-be-shown",
        ),
    ],
)
def test_record_says_why_nobody_knows_more(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    record: Mapping[str, Any],
    unheard: list[str],
) -> None:
    _helper_finish(monkeypatch, **record)
    monkeypatch.setattr(undeclared, "_worker", _helper_worker(tmp_path))

    assert undeclared.used(tmp_path, []) == undeclared.Used([], {}, unheard)


@pytest.mark.parametrize(
    ("ways", "warnings"),
    [
        pytest.param(" no-library ", 1, id="it-could-not-be-loaded"),
        pytest.param(" library program-unheard ", 0, id="it-was-loaded"),
    ],
)
def test_library_that_cannot_be_loaded_warns_once_for_all_workers(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ways: str,
    warnings: int,
) -> None:
    unheard = ["nobody hears C code here: too many open files"]
    _helper_finish(monkeypatch, ways=ways, unheard=unheard)

    for _worker in range(2):
        monkeypatch.setattr(undeclared, "_worker", _helper_worker(tmp_path))
        undeclared.used(tmp_path, [])

    assert ["too many open files" in told for told in caplog.messages] == [True] * warnings


def test_fault_as_the_quiet_begins_leaves_the_worker_unwatched(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _helper_engine(monkeypatch)
    monkeypatch.setattr("incremental_watch.quiet", _helper_fault, raising=False)
    monkeypatch.setattr(undeclared, "_worker", _helper_worker(tmp_path))

    with pytest.raises(KeyError, match="of the block"), undeclared.quiet():
        raise KeyError("of the block")
    assert undeclared._worker is None
    (told,) = caplog.messages
    assert "a fault of the engine" in told


@pytest.mark.parametrize(
    "found",
    [
        pytest.param(None, id="an-input-without-a-hash"),
        pytest.param(DirHash(hash="d" * 16, size=1, nfiles=1), id="a-folder-without-a-listing"),
    ],
)
def test_input_that_cannot_be_told_leaves_the_worker_unwatched(
    found: DirHash | None,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The stage runs as with the setting off, and its run leaves no record."""
    monkeypatch.setattr(undeclared, "_worker", _helper_worker(tmp_path))
    ref = helpers.artifact_ref("raw", tag=ArtifactTag.INPUT)
    store = helpers.workspace_store(tmp_path, {"raw": "data/raw"})
    hashes = {} if found is None else {identity_key(ref.identity): found}

    declared = undeclared.declared_places({"raw": ref}, [], store, hashes, {})
    with undeclared.watching(tmp_path, declared, []):
        pass
    assert undeclared.used(tmp_path, []) is None
    (told,) = caplog.messages
    assert "KeyError" in told


def test_fault_of_the_engine_leaves_the_stages_unwatched(
    setting_on: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _helper_engine(monkeypatch)
    monkeypatch.setattr("incremental_python.watch_library", _helper_fault)

    assert undeclared.watch() is None
    assert undeclared.watch() is None
    (told,) = caplog.messages
    assert "a fault of the engine" in told


@pytest.mark.parametrize(("platform", "is_watched"), [("linux", True), ("darwin", False)])
def test_without_a_library_the_stages_are_watched_on_linux_alone(
    setting_on: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    platform: str,
    is_watched: bool,
) -> None:
    """On Linux what Python itself opens is heard all the same. The user can change neither."""
    monkeypatch.setattr("incremental_python.watch_library", lambda: None)
    monkeypatch.setattr(sys, "platform", platform)

    made = undeclared.watch()

    assert (made is not None and made.library is None) is is_watched
    assert caplog.messages == []


def test_mount_that_runs_no_programs_leaves_the_stages_unwatched(
    setting_on: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _helper_engine(monkeypatch)
    here = os.statvfs(setting_on)
    noexec = os.statvfs_result([*here[:8], os.ST_NOEXEC, *here[9:]])
    mocker.patch("os.statvfs", return_value=noexec)

    assert undeclared.watch() is None
    assert "runs no programs" in caplog.text


def test_threads_that_find_the_same_fault_at_once_warn_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said, at_once = list[str](), threading.Barrier(4)

    def says(_text: str, why: str) -> None:
        time.sleep(0.05)
        said.append(why)

    def finds_it() -> None:
        at_once.wait()
        undeclared.warn_unasked("four at once")

    monkeypatch.setattr(undeclared._logger, "warning", says)
    threads = [threading.Thread(target=finds_it) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert said == ["four at once"]
