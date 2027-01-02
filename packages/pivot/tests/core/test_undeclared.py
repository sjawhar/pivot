"""``pivot.undeclared`` with a double in place of the engine's packages: ``tests/cli/test_undeclared.py``
runs the real ones."""

from __future__ import annotations

import concurrent.futures
import importlib.machinery
import json
import os
import pathlib
import sys
import threading
import time
import types as std_types
from typing import TYPE_CHECKING, Any

import incremental_python
import pytest

from pivot import config, undeclared
from pivot.storage import cache, run_writes, state, used_records
from pivot.types import (
    ArtifactTag,
    DeferredWrites,
    DirHash,
    UndeclaredAnswer,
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
    writes = DeferredWrites(undeclared_use=_helper_kept([find], ["a program"]))
    asker.settle(writes, db)
    assert "undeclared_use" in writes and "file_hash_entries" in writes
    assert writes["undeclared_use"]["unheard"] == ["a program"]
    return writes["undeclared_use"]["finds"], writes["file_hash_entries"]


def _helper_find(
    name: str, answer: str | None = "then", *, carried: bool = False
) -> UndeclaredFind:
    kind = "variable" if name.isupper() else "file"
    return UndeclaredFind(question={kind: name}, answer=answer, carried=carried)


_NEWEST, _OLDER, _OLDEST = (f"2027-01-02T00:00:0{second}.000000+00:00" for second in (3, 2, 1))


def _helper_kept(
    finds: list[UndeclaredFind], unheard: list[str] | None, *, made: str = _NEWEST
) -> UndeclaredUse:
    """A record of the result ``this``, as the cache keeps it (``used_records``); ``unheard`` None
    where nobody watched its run."""
    return UndeclaredUse(result="this", outputs=["0" * 16], made=made, finds=finds, unheard=unheard)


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

    uses = [_helper_kept(finds, ["a program"])]
    # What is known decides: where something changed, nobody asks for more
    unknown = ("a program",) if reason is None else ()
    assert asker.change(uses, db, []) == UndeclaredAnswer(reason, unknown)
    assert asker.change(uses, None, []) == UndeclaredAnswer(reason, unknown), "without a database"
    assert asker.change([], db, []) == undeclared.NO_RECORD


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
    use = _helper_kept(finds, ["a program"])

    unknown = ("a program",) if changed is None else ()
    answer = asker.change([use], db, [])
    assert answer == UndeclaredAnswer(changed, unknown, excused=excused)
    assert [_helper_settled(asker, db, find)[0] for find in finds] == [[find] for find in finds]
    without = _helper_asker(tmp_path).change([use], db, [])
    assert (without.changed is None, without.excused) == (finds[0]["answer"] == "now", ())


def test_excuse_of_a_file_beside_the_project_names_it_by_its_absolute_path(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record names it from the project, where it lies in the same git checkout."""
    _helper_engine(monkeypatch, {"../log": "now", "../log.old": "now"})
    log = f"{tmp_path.parent}/log"
    asker = _helper_asker(tmp_path, excused={log: "only goes into the log"})

    answer = asker.change([_helper_kept([_helper_find("../log")], [])], db, [])
    assert answer.changed is None
    assert answer.excused == (f"{log} changed; excused in the settings: only goes into the log",)
    other = asker.change([_helper_kept([_helper_find("../log.old")], [])], db, [])
    assert other.changed is not None and other.excused == ()


@pytest.mark.parametrize("answer", ["then", "now"])
def test_excuse_of_what_only_an_import_used_takes_the_doubt_away_and_leaves_it_named(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    _helper_engine(monkeypatch, {"LEVEL": "now", "SEED": "now"})
    finds = [_helper_find("LEVEL", answer), _helper_find("SEED", "now")]
    for find in finds:
        find["unreached"] = ["seeds"]
    uses = [_helper_kept(finds, ["a program"])]

    asker = _helper_asker(tmp_path, excused={"LEVEL": "only names the build"})
    found = asker.change(uses, db, [])
    assert found.excused == ((_LEVEL_EXCUSED,) if answer == "then" else ())
    assert (found.changed, found.unknown) == (None, ("a program",))
    (uncounted,) = found.uncounted
    assert uncounted.startswith("the environment variable LEVEL, the environment variable SEED: ")

    without = _helper_asker(tmp_path).change(uses, db, [])
    assert without.uncounted == found.uncounted
    assert ("LEVEL" in without.unknown[0]) == (answer == "then")


def test_use_that_only_an_import_had_is_named_where_the_stage_runs_for_another(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _helper_engine(monkeypatch, {"LEVEL": "now", "SEED": "now"})
    seed = _helper_find("SEED", "now")
    seed["unreached"] = ["seeds"]
    use = _helper_kept([_helper_find("LEVEL"), seed], [])
    answer = _helper_asker(tmp_path).change([use], db, [])
    assert answer.changed is not None and "LEVEL" in answer.changed
    (uncounted,) = answer.uncounted
    assert uncounted.startswith("the environment variable SEED: ")


def test_excuse_hides_the_password_of_a_url(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every command prints it, and the state database of none keeps it."""
    _helper_engine(monkeypatch, {"LEVEL": "now"})
    asker = _helper_asker(tmp_path, excused={"LEVEL": "as in https://me:word@host/page"})
    use = _helper_kept([_helper_find("LEVEL")], [])
    assert asker.change([use], db, []).excused == (
        "LEVEL changed; excused in the settings: as in https://***@host/page",
    )


def test_result_is_named_by_its_outputs_too() -> None:
    """The same inputs can give another output, where something undeclared changed it."""
    one, two = "1" * 16, "2" * 16

    assert used_records.result_key("run", {"a": one, "b": two}) == used_records.result_key(
        "run", {"b": two, "a": one}
    )
    assert used_records.result_key("run", {"a": one}) != used_records.result_key("run", {"a": two})


def _helper_listed(folder: str, *, without: list[str], answer: str = "then") -> UndeclaredFind:
    return UndeclaredFind(question={"dir_without": [folder, without]}, answer=answer, carried=False)


_A_CHANGED_ALONE = UndeclaredAnswer(_A_CHANGED)


@pytest.mark.parametrize(
    ("uses", "answer"),
    [
        pytest.param(
            [
                _helper_kept([_helper_find("a")], []),
                _helper_kept([_helper_find("same")], [], made=_OLDER),
            ],
            UndeclaredAnswer(),
            id="an-older-one-that-heard-everything-holds",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("a")], []),
                _helper_kept([_helper_find("same")], ["a program"], made=_OLDER),
            ],
            _A_CHANGED_ALONE,
            id="an-older-one-with-gaps-says-nothing-of-what-changed",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("a")], ["a program"]),
                _helper_kept([_helper_find("a", "now")], ["a program"], made=_OLDER),
            ],
            UndeclaredAnswer(unknown=("a program",)),
            id="an-older-one-with-gaps-has-what-changed-as-it-is-now",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("a"), _helper_find("b")], []),
                _helper_kept([_helper_find("a", "now")], ["a program"], made=_OLDER),
            ],
            UndeclaredAnswer(
                "a, b changed; the result used them, and the stage does not declare them"
            ),
            id="an-older-one-with-gaps-says-nothing-of-one-of-two",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("a")], []),
                _helper_kept(
                    [UndeclaredFind(question={"link": "a"}, answer="now", carried=False)],
                    ["a program"],
                    made=_OLDER,
                ),
            ],
            _A_CHANGED_ALONE,
            id="an-older-one-with-gaps-asks-another-question-of-the-place",
        ),
        pytest.param(
            [
                _helper_kept([_helper_listed("a", without=["b"])], []),
                _helper_kept(
                    [_helper_listed("a", without=["c"], answer="now")], ["a program"], made=_OLDER
                ),
            ],
            _A_CHANGED_ALONE,
            id="an-older-one-with-gaps-leaves-out-other-names-of-the-folder",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("a")], []),
                _helper_kept([_helper_find("same")], ["a program"], made=_OLDER),
                _helper_kept([_helper_find("same")], [], made=_OLDEST),
            ],
            UndeclaredAnswer(),
            id="one-that-heard-everything-behind-one-with-gaps-holds",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("a")], []),
                _helper_kept([_helper_find("b")], [], made=_OLDER),
            ],
            _A_CHANGED_ALONE,
            id="every-older-one-changed-too",
        ),
        pytest.param(
            [
                _helper_kept([_helper_find("same")], ["a program"]),
                _helper_kept([_helper_find("a")], [], made=_OLDER),
            ],
            UndeclaredAnswer(unknown=("a program",)),
            id="the-newest-holds-and-an-older-one-changed",
        ),
        pytest.param(
            [
                _helper_kept([], [used_records.NOBODY_WATCHED]),
                _helper_kept([_helper_find("a")], [], made=_OLDER),
            ],
            undeclared.NO_RECORD,
            id="nobody-watched-the-newest-after-one-that-changed",
        ),
        pytest.param(
            [
                _helper_kept([], [used_records.NOBODY_WATCHED]),
                _helper_kept([_helper_find("same")], [], made=_OLDER),
            ],
            undeclared.NO_RECORD,
            id="nobody-watched-the-newest-after-one-that-holds",
        ),
    ],
)
def test_newest_record_decides_and_an_older_one_that_finds_all_as_it_was_can_keep_the_result(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    uses: list[UndeclaredUse],
    answer: UndeclaredAnswer,
) -> None:
    """A result can have been made more than once, each time with another content of something
    that the stage does not declare; ``uses`` are its records, newest first. Where the newest says
    that something changed, an older one keeps the result only where it holds, and where it heard
    everything or has itself what changed: the newest can have used what nobody heard an older one
    use. Where the newest holds, or nobody watched its run, an older one says nothing."""
    _helper_engine(monkeypatch, {"same": "then", "a": "now", "b": "now"})
    asker = _helper_asker(tmp_path)

    assert asker.change(uses, db, []) == answer


def test_older_record_keeps_the_result_where_only_what_an_import_used_changed(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such a change runs no stage, whichever of the records says it, and it is named."""
    _helper_engine(monkeypatch, {"a": "now", "same": "then", "SEED": "now"})
    seed = _helper_find("SEED")
    seed["unreached"] = ["seeds"]
    newest = _helper_kept([_helper_find("a")], [])
    older = _helper_kept([_helper_find("same"), seed], [], made=_OLDER)

    answer = _helper_asker(tmp_path).change([newest, older], db, [])

    assert answer.changed is None
    (why,) = answer.unknown
    assert why.startswith("the environment variable SEED changed") and "seeds" in why


def test_older_record_whose_import_alone_used_what_the_newest_finds_changed_keeps_nothing(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage can get at it, as the newest says, and the older one had yet another value."""
    _helper_engine(monkeypatch, {"SEED": "now"})
    seed = _helper_find("SEED", "before")
    seed["unreached"] = ["seeds"]
    uses = [_helper_kept([_helper_find("SEED")], []), _helper_kept([seed], [], made=_OLDER)]

    changed = _helper_asker(tmp_path).change(uses, db, []).changed

    assert changed is not None and "SEED changed" in changed


def test_older_record_with_gaps_keeps_nothing_by_what_nobody_compares(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier stage in its worker read the input of a stage, so it is left out there, although
    the record names it: nobody looks whether it is as it was."""
    _helper_engine(monkeypatch, {})
    table = tmp_path / "data" / "raw" / "a.txt"
    table.parent.mkdir(parents=True)
    table.write_text("now")
    newest = _helper_kept([_helper_find("data/raw/a.txt")], [])
    of_another = _helper_find("data/raw/a.txt", "before", carried=True)
    older = _helper_kept([of_another], ["a program"], made=_OLDER)

    changed = _helper_asker(tmp_path).change([newest, older], db, []).changed

    assert changed is not None and "data/raw/a.txt changed" in changed


def test_record_of_a_run_nobody_watched_asks_what_the_newest_one_asks_as_it_is_now(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each answer of the newest record could say for good that something changed, and a record
    that asks nothing would hide from each checkout that gets it what the others ask. What a stage
    declares now, and what nobody can tell now, is left out."""
    _helper_engine(
        monkeypatch,
        {"LEVEL": "now", "latest": "link runs/2", "UNSURE": None, "data/skip/one.txt": "now"}
        | {"SEED": "now"},
    )
    seed = _helper_find("SEED")
    seed["unreached"] = ["seeds"]
    table = tmp_path / "table.bin"
    table.write_text("2")
    asker = _helper_asker(tmp_path)
    object_root = tmp_path / "cache" / "files"
    asked = [
        _helper_find("table.bin"),
        _helper_find("LEVEL", carried=True),
        UndeclaredFind(question={"link": "latest"}, answer="link runs/1", carried=False),
        _helper_find("data/skip/one.txt"),
        _helper_find("UNSURE"),
        seed,
    ]
    for use in (_helper_kept([_helper_find("OTHER")], []), _helper_kept(asked, ["a program"])):
        asker.keep(object_root, use, db, [])
    read: list[FileHashEntry] = []

    asker.keep(object_root, _helper_kept([], None), db, read)

    kept = used_records.read(object_root, "this")
    assert [use["finds"] for use in kept] == [
        [
            _helper_find("table.bin", cache.hash_file(table)[0]),
            _helper_find("LEVEL", "now", carried=True),
            UndeclaredFind(question={"link": "latest"}, answer="link runs/2", carried=False),
            {**seed, "answer": "now"},
        ],
        asked,
        [_helper_find("OTHER")],
    ]
    assert [use["unheard"] for use in kept] == [[used_records.NOBODY_WATCHED], ["a program"], []]
    assert len(read) == 1, "the hash of the file, for the caller to save"


def test_result_of_a_run_nobody_watched_gets_no_record_where_it_has_none(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such a record could only say that nobody knows, as no record says."""
    _helper_engine(monkeypatch)
    asker = _helper_asker(tmp_path)
    object_root = tmp_path / "cache" / "files"

    asker.keep(object_root, _helper_kept([], None), db, [])

    assert used_records.read(object_root, "this") == []
    assert not (tmp_path / "cache").exists(), "nothing is written"


def test_fault_of_the_engine_keeps_no_record_of_a_run_nobody_watched(
    tmp_path: pathlib.Path,
    db: state.StateDB,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A record that asks nothing would be the newest, and would hide for good what the others ask:
    the records stay as they were, with one warning."""
    _helper_engine(monkeypatch, {"LEVEL": "now"})
    asker = _helper_asker(tmp_path)
    object_root = tmp_path / "cache" / "files"
    asker.keep(object_root, _helper_kept([_helper_find("LEVEL", "now")], []), db, [])
    kept = used_records.read(object_root, "this")
    monkeypatch.setattr("incremental_python.answers_now", _helper_fault)
    undeclared._say_unasked.cache_clear()

    for _run in range(2):
        asker.keep(object_root, _helper_kept([], None), db, [])

    assert used_records.read(object_root, "this") == kept
    (told,) = caplog.messages
    assert "a fault of the engine" in told


def test_file_that_changes_after_a_fault_of_the_engine_runs_the_stage(
    tmp_path: pathlib.Path, db: state.StateDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run nobody watched ends while the engine fails; then the engine works again, and a file
    that the result used changes."""
    _helper_engine(monkeypatch)
    table = tmp_path / "table.bin"
    table.write_text("1")
    asker = _helper_asker(tmp_path)
    object_root = tmp_path / "cache" / "files"
    used = _helper_kept([_helper_find("table.bin", cache.hash_file(table)[0])], [])
    asker.keep(object_root, used, db, [])
    monkeypatch.setattr("incremental_python.answers_now", _helper_fault)
    undeclared._say_unasked.cache_clear()
    asker.keep(object_root, _helper_kept([], None), db, [])
    _helper_engine(monkeypatch)
    table.write_text("2")

    changed = _helper_asker(tmp_path).change(used_records.read(object_root, "this"), db, [])

    reason = "table.bin changed; the result used it, and the stage does not declare it"
    assert changed.changed == reason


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

    uses = [_helper_kept([_helper_find("a")], [])]
    for _stage in range(2):
        answer = asker.change(uses, db, [])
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
            use = _helper_kept([find], [])
            changed = asker.change([use], db, []).changed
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
    uses = [_helper_kept(finds, [])]
    for asks in (asker, _helper_asker(tmp_path)):
        assert asks.change(uses, db, read_now := []) == UndeclaredAnswer()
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
        assert asker.change(uses, db, read_now := []).changed == reason
        assert len(read_now) == 1
    assert reads() == ["table.bin"] * 3, "the second by this test"


@pytest.fixture
def looks(mocker: MockerFixture) -> Callable[[], int]:
    """How often Pivot looked at a file."""
    spy = mocker.spy(undeclared, "_readable")
    return lambda: spy.call_count


def _helper_use(asker: undeclared.Asker, db: state.StateDB, path: pathlib.Path) -> UndeclaredUse:
    find = _helper_find(path.name, undeclared._look(str(path)))
    return _helper_kept(_helper_settled(asker, db, find)[0], [])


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
        return asker.change([use], db, [])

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
    assert asker.change([use], db, []) == UndeclaredAnswer()

    time.sleep(0.02)  # past the clock's tick
    if when in ("it-ended", "it-runs"):
        asker.stage_starts()
    table.write_text("2")
    if when in ("it-ended", "it-ran-at-the-look"):
        asker.stage_ended()
    elif when == "restored":
        run_writes.disk_written([tmp_path / "output"])
    assert "table.bin changed" in str(asker.change([use], db, []).changed)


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
        use = _helper_kept([], [])
        assert asker.change([use], db, []) == UndeclaredAnswer()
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
    use = _helper_kept([], [])
    asker.change([use], db, [])

    real = mocker.spy(os.path, "realpath")
    asker.change([use], db, [])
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

    def finish_stage(_outs: Sequence[str]) -> incremental_watch.Record:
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

    assert undeclared.used(tmp_path, []) == undeclared.Used([], unheard)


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
