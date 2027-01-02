"""A run takes over the result of a run in another store in place of a run of its own (`settle(take_over=...)`).

The project has one unit, `u0`. It reads `in` and the host's own `param` and `var`, and writes `a`. Its run asks `var` itself
(`var` stands for a variable of the environment, which nobody knows before the run). The host's own question `lock` says
what `a.lock` holds.

A run without commit writes `a` alone, into the store `A`. A run with commit writes `a` and its lock `a.lock`, into the store
`S`, and says the answer to `lock` after it (`sets`). A commit takes the results of `A` too (`keep_from`), and names `u0` with
the question `lock` (`take_over`). Where the result of `A` holds, the host does not run `u0`: it writes the lock alone, and
says how the answer to `lock` changed (`replaced`). The record in `S` then has all that the run in `A` read.
"""

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import pytest

HERE = pathlib.Path(__file__).resolve().parent
_FOUND: list[Any] = []

LOCK = {"own": ["lock", "u0"]}
PARAM = {"own": ["param", "u0"]}
VAR = {"own": ["var", "u0"]}
# A variable of the environment that the run reads, whose value the engine hides with a key where it keeps it.
SECRET_NAME = "TAKE_OVER_SECRET"
SECRET = {"variable": SECRET_NAME}
KEY = bytes(range(32))


def _module() -> Any:
    if not _FOUND:
        path = os.environ["INCREMENTAL_PYTHON_LIB"]
        spec = importlib.util.spec_from_file_location("incremental_python", path)
        assert spec is not None and spec.loader is not None
        found = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(found)
        _FOUND.append(found)
    return _FOUND[0]


class Host:
    """The plug-in of `u0`. `plant` names faults: `output` (what takes the result over changes `a`), `before` (it says
    another answer before than the one there was), `kill` (the process ends after the lock is written, before the line),
    `varies` (a run writes something else into `a` each time). `variable` is no fault: the run reads `SECRET` too."""

    def __init__(
        self,
        root: pathlib.Path,
        commits: bool,
        plant: tuple[str, ...],
        found: list[Any] | None = None,
    ) -> None:
        self.root, self.commits, self.plant = root, commits, set(plant)
        self.ran: list[tuple[str, Any]] = []
        self.found = found

    def began(self, sink: Any) -> None:
        self.sink = sink

    def _read(self, name: str) -> str:
        path = self.root / name
        return path.read_text() if path.exists() else "none"

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "u0", "needs": []}], "complete": True}
        if "asks" in question:
            return {"value": {"asks": [{"file": "in"}, PARAM, LOCK], "complete": False}}
        if "may_keep" in question:
            return "yes"
        own = {"lock": "a.lock", "param": "param", "var": "var"}
        if "own" in question and question["own"][0] in own:
            return self._read(own[question["own"][0]])
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        for one in work["units"]:
            taking = one.get("take_over")
            self.ran.append((one["unit"], taking))
            if self.found is not None:
                self.found.append(one.get("found"))
            said = self._take_over(taking) if taking is not None else self._run()
            time.sleep(
                0.05
            )  # the clock of the file system has to move after the last write
            ran = {
                "unit": one["unit"],
                "ended": "done",
                "complete": True,
                "observed_by": "plug-in",
            }
            self.sink.say({"ran": {**ran, **said}})
        self.sink.say({"done": work["id"]})

    def _run(self) -> dict[str, Any]:
        text = f"{self._read('in')} {self._read('param')} {self._read('var')}"
        if "varies" in self.plant:
            text = f"{text} {time.time_ns()}"
        (self.root / "a").write_text(text)
        # As Pivot's host does, the run says the answers to the own questions that it got.
        said: dict[str, Any] = {
            "asked": [[VAR, self._read("var")], [PARAM, self._read("param")]],
            "outputs": {"a": {"path": "a"}},
        }
        if "variable" in self.plant:
            said["asked"].append([SECRET, os.environ[SECRET_NAME]])
        if self.commits:
            (self.root / "a.lock").write_text(f"lock of {text}")
            said["asked"].append([LOCK, self._read("a.lock")])
            said["outputs"]["a.lock"] = {"path": "a.lock"}
            said["sets"] = [LOCK]
        else:
            said["asked"].append([LOCK, self._read("a.lock")])
        return said

    def _take_over(self, taking: Any) -> dict[str, Any]:
        # The module gives the parts of a question as a tuple.
        assert [{"own": list(one["own"])} for one in taking["questions"]] == [LOCK], (
            taking
        )
        before = self._read("a.lock")
        (self.root / "a.lock").write_text(f"lock of {self._read('a')}")
        if "kill" in self.plant:
            os._exit(3)
        if "output" in self.plant:
            (self.root / "a").write_text(f"{self._read('a')} changed")
        after = self._read("a.lock")
        if "before" in self.plant:
            before = "another"
        outputs = {"a": {"path": "a"}, "a.lock": {"path": "a.lock"}}
        return {"outputs": outputs, "replaced": [[LOCK, before, after]]}


def settle(
    where: pathlib.Path,
    how: str,
    plant: tuple[str, ...] = (),
    found: list[Any] | None = None,
    questions: list[Any] | None = None,
    key: bytes | None = None,
    version: str = "1",
) -> tuple[list[tuple[str, Any]], list[Any]]:
    """One run on the project `where/root`, and what ran in it and what the engine told. `how` is `nocommit` (into `A`),
    `nocommit-from-S` (into `A`, with the results of `S`), `commit` (into `S`, with those of `A`, and takes them over with
    `questions`, `lock` where not given) or `plain` (into `S` alone). `found` gets the `found` of each unit that ran. `key`
    is the host's key, where it gives one; else each store has a key of its own. `version` is the host's."""
    root = where / "root"
    host = Host(root, commits=how in ("commit", "plain"), plant=plant, found=found)
    store = where / ("A" if how.startswith("nocommit") else "S")
    more: dict[str, Any] = {}
    if how == "commit":
        taking = [LOCK] if questions is None else questions
        more = {"keep_from": [str(where / "A")], "take_over": {"u0": taking}}
    elif how == "nocommit-from-S":
        more = {"keep_from": [str(where / "S")]}
    given = [SECRET_NAME] if "variable" in plant else []
    told = _module().settle(
        does_run=True, store=str(store), root=str(root), wanted=[], jobs=1, watch=False, given=given, accepted=[],
        command=[], name="host", version=version, host=host, loaded=[], loaded_since=(0, time.time_ns()), key=key,
        **more,
    )  # fmt: skip
    return host.ran, told


def _project(where: pathlib.Path, **files: str) -> pathlib.Path:
    root = where / "root"
    root.mkdir(parents=True, exist_ok=True)
    for name, text in {"in": "1", "param": "p", "var": "v", **files}.items():
        (root / name).write_text(text)
    time.sleep(0.05)
    return root


def _write(root: pathlib.Path, name: str, text: str) -> None:
    (root / name).write_text(text)
    time.sleep(0.05)


def test_a_commit_takes_over_the_result_of_a_run_without_commit_with_all_that_its_run_read(
    tmp_path: pathlib.Path,
) -> None:
    """The commit takes the result of `A` over and runs nothing. The next run in `S` keeps it, with the lock that the commit
    wrote. Its record rests on `var`, which only the run in `A` asked: once `var` changes, `u0` runs."""
    root = _project(tmp_path)
    assert settle(tmp_path, "nocommit")[0] == [("u0", None)]
    made = (root / "a").stat().st_mtime_ns

    ran, told = settle(tmp_path, "commit")
    assert [unit for unit, _ in ran] == ["u0"] and ran[0][1] is not None, (ran, told)
    assert told[0][0] == "ran" and told[0][2]["taken_over"] == ran[0][1]["record"], told
    assert (root / "a").stat().st_mtime_ns == made, "the commit does not run u0"
    assert (root / "a.lock").read_text() == "lock of 1 p v"

    assert settle(tmp_path, "plain")[0] == [], (
        "the record of the commit holds, with the lock as it is now"
    )
    _write(root, "var", "w")
    assert settle(tmp_path, "plain")[0] == [("u0", None)], (
        "the record rests on what the run in A read"
    )


def test_the_record_that_a_commit_took_over_holds_in_the_store_without_commit_too(
    tmp_path: pathlib.Path,
) -> None:
    """After the commit, a run without commit with the results of `S` starts nothing."""
    _project(tmp_path)
    settle(tmp_path, "nocommit")
    assert settle(tmp_path, "commit")[1][0][2]["taken_over"]

    assert settle(tmp_path, "nocommit-from-S")[0] == []


def test_a_commit_runs_a_unit_whose_input_changed_since_the_run_without_commit(
    tmp_path: pathlib.Path,
) -> None:
    """Where the result of `A` does not hold, nothing is taken over: the unit runs."""
    root = _project(tmp_path)
    settle(tmp_path, "nocommit")
    _write(root, "in", "2")

    assert settle(tmp_path, "commit")[0] == [("u0", None)]
    assert settle(tmp_path, "plain")[0] == []


def test_a_commit_runs_a_unit_whose_parameter_changed_since_the_run_without_commit(
    tmp_path: pathlib.Path,
) -> None:
    """The same for an own question of the host that the unit knows before its run."""
    root = _project(tmp_path)
    settle(tmp_path, "nocommit")
    _write(root, "param", "q")

    assert settle(tmp_path, "commit")[0] == [("u0", None)]
    assert (root / "a").read_text() == "1 q v"


def test_an_output_that_changed_while_the_result_was_taken_over_leaves_no_record_that_holds(
    tmp_path: pathlib.Path,
) -> None:
    """What takes the result over changes `a`: the record is not complete, and the next run runs `u0`."""
    _project(tmp_path)
    settle(tmp_path, "nocommit")

    ran, told = settle(tmp_path, "commit", plant=("output",))
    assert ran[0][1] is not None and isinstance(told[0][2], str), (ran, told)
    assert settle(tmp_path, "plain")[0] == [("u0", None)]


def test_an_answer_before_that_is_not_the_one_of_the_result_leaves_no_record_that_holds(
    tmp_path: pathlib.Path,
) -> None:
    """The answer to `lock` before the lock was written is not the one of the result in `A`, as where what only the lock
    covers changed after the decision: the record is not complete, and the next run runs `u0`."""
    _project(tmp_path)
    settle(tmp_path, "nocommit")

    ran, told = settle(tmp_path, "commit", plant=("before",))
    assert ran[0][1] is not None and isinstance(told[0][2], str), (ran, told)
    assert settle(tmp_path, "plain")[0] == [("u0", None)]


def test_a_commit_that_was_killed_after_the_lock_was_written_runs_the_unit_next_time(
    tmp_path: pathlib.Path,
) -> None:
    """The process ends between the lock and the record. The next commit finds the result of `A` no more, since the lock
    is another one now: `u0` runs, and the run after it keeps its result."""
    _project(tmp_path)
    settle(tmp_path, "nocommit")
    program = f"import pathlib, test_take_over as t; t.settle(pathlib.Path({str(tmp_path)!r}), 'commit', ('kill',))"
    killed = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "PYTHONPATH": str(HERE)},
        capture_output=True,
        text=True,
    )
    assert killed.returncode == 3, killed.stderr

    assert settle(tmp_path, "commit")[0] == [("u0", None)]
    assert settle(tmp_path, "plain")[0] == []


def test_a_newer_result_of_this_store_with_another_output_for_the_same_answers_is_not_taken_over(
    tmp_path: pathlib.Path,
) -> None:
    """`u0` writes something else each time. After the run in `A`, a run in `S` made another `a` for the same answers.
    With the `a` of `A` back and no lock, the result of `A` holds, and the newer one of `S` does not: the same answers made
    two results, so the commit runs `u0`."""
    root = _project(tmp_path)
    settle(tmp_path, "nocommit", plant=("varies",))
    of_a = (root / "a").read_text()
    assert settle(tmp_path, "plain", plant=("varies",))[0] == [("u0", None)]
    _write(root, "a", of_a)
    (root / "a.lock").unlink()

    assert settle(tmp_path, "commit", plant=("varies",))[0] == [("u0", None)]


def test_the_work_of_a_commit_says_what_holds_in_each_store(
    tmp_path: pathlib.Path,
) -> None:
    """A unit that may take a result over gets what its decision found as if it were not forced: how it would end, and the
    newest record that holds in `S` and in each store of `keep_from`, each store by itself."""
    _project(tmp_path)
    settle(tmp_path, "nocommit")
    found: list[Any] = []
    ran, _ = settle(tmp_path, "commit", found=found)
    taken = ran[0][1]["record"]
    [one] = found
    assert one["end"][0] == "holds" and isinstance(one["end"][1], str), one
    assert one["own"] is None, one
    assert one["keep_from"] == [{"record": taken, "outputs": "in_place"}], one

    # The record of the commit holds in `S`; that of `A` no more, since the lock is another one now.
    found.clear()
    assert settle(tmp_path, "commit", found=found)[0] == [("u0", None)]
    [one] = found
    assert one["end"][0] == "holds" and one["keep_from"] == [None], one
    assert one["own"]["outputs"] == "in_place" and one["own"]["record"] != taken, one


def test_the_work_of_a_commit_says_what_would_be_put_back_and_why_the_unit_would_run(
    tmp_path: pathlib.Path,
) -> None:
    """Where an output of the result that holds is not there, it says so, and nothing is taken over. Where no record
    holds, it says why the unit would run."""
    root = _project(tmp_path)
    settle(tmp_path, "nocommit")
    (root / "a").unlink()
    time.sleep(0.05)
    found: list[Any] = []
    assert settle(tmp_path, "commit", found=found)[0] == [("u0", None)]
    [one] = found
    assert list(one["end"]) == ["restores", {"restores": ["a"]}], one
    assert one["own"] is None and one["keep_from"][0]["outputs"] == "put_back", one

    _write(root, "in", "2")
    found.clear()
    assert settle(tmp_path, "commit", found=found)[0] == [("u0", None)]
    [one] = found
    assert one["end"][0] == "runs", one
    assert one["own"] is None and one["keep_from"] == [None], one


def test_a_unit_named_with_no_question_is_only_forced(tmp_path: pathlib.Path) -> None:
    """With no question named, a record taken over would keep the answers of the run in `A`: the unit runs, and its work
    says what holds all the same."""
    _project(tmp_path)
    settle(tmp_path, "nocommit")
    found: list[Any] = []
    assert settle(tmp_path, "commit", found=found, questions=[])[0] == [("u0", None)]
    assert found[0]["keep_from"][0] is not None, found


# Each way in which the result of `A` cannot be compared with today ends as "not taken over": the host's run gets `u0`
# without `take_over`, no line tells it as taken over, and `u0` runs. Each test shows first that the same scene without the
# cause takes the result over, so that it can fail.


def _taken(ran: list[tuple[str, Any]], told: list[Any]) -> None:
    assert [unit for unit, _ in ran] == ["u0"] and ran[0][1] is not None, (ran, told)
    assert told[0][2]["taken_over"] == ran[0][1]["record"], told


def _not_taken(ran: list[tuple[str, Any]], told: list[Any], found: list[Any]) -> Any:
    """Checks that nothing was taken over and that `u0` ran, and gives why it would run if it were not forced."""
    assert ran == [("u0", None)], (ran, told)
    (how, unit, reason) = told[0]
    assert (how, unit) == ("ran", "u0"), told
    assert not (isinstance(reason, dict) and "taken_over" in reason), told
    [one] = found
    assert one["keep_from"] == [None] and one["end"][0] == "runs", one
    return one["end"][1]


def _commit(
    where: pathlib.Path, **more: Any
) -> tuple[list[tuple[str, Any]], list[Any], list[Any]]:
    found: list[Any] = []
    ran, told = settle(where, "commit", found=found, **more)
    return ran, told, found


def test_values_of_a_variable_hidden_with_two_keys_take_nothing_over(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run in `A` read a variable. With the host's key, both stores hide its value alike, and the commit takes the result
    over. Without one, each store hides it with a key of its own: nobody can tell whether the value changed, so the unit
    runs, and why names the variable with the two keys."""
    monkeypatch.setenv(SECRET_NAME, "a-value-that-stays")
    one, two = tmp_path / "one", tmp_path / "two"
    for where in (one, two):
        _project(where)
    settle(one, "nocommit", plant=("variable",), key=KEY)
    _taken(*_commit(one, plant=("variable",), key=KEY)[:2])

    settle(two, "nocommit", plant=("variable",))
    why = _not_taken(*_commit(two, plant=("variable",)))
    assert why["changed"]["question"] == SECRET, why
    keys = re.findall(r"hmac:([0-9a-f]+):", json.dumps(why))
    assert len(keys) == 2 and keys[0] != keys[1], why
    assert (two / "A" / "key").read_bytes() != (two / "S" / "key").read_bytes()


def _records(store: pathlib.Path) -> list[pathlib.Path]:
    found = sorted(path for path in (store / "records").iterdir() if path.is_file())
    assert found, store
    return found


def _plants(where: pathlib.Path, plant: Any) -> list[Any]:
    """Runs without commit into `A`, takes the result over in a copy of the project, and then plants the fault in `A`: gives
    the run of the commit with it."""
    _project(where)
    settle(where, "nocommit")
    control = where.parent / f"{where.name}-control"
    shutil.copytree(where, control, symlinks=True)
    _taken(*_commit(control)[:2])
    plant(where / "A")
    return list(_commit(where))


def test_an_unreadable_record_takes_nothing_over(tmp_path: pathlib.Path) -> None:
    """The file of records of `A` holds something else: it is refused, and `A` has no record that could be compared."""

    def plant(store: pathlib.Path) -> None:
        for path in _records(store):
            path.write_bytes(b"not a file of records")

    assert _not_taken(*_plants(tmp_path / "p", plant)) == "no_record"


def test_a_record_of_an_older_form_takes_nothing_over(tmp_path: pathlib.Path) -> None:
    """The file of records of `A` says that a form of the records that this engine does not read made it."""

    def plant(store: pathlib.Path) -> None:
        for path in _records(store):
            first, rest = path.read_bytes().split(b"\n", 1)
            older = re.sub(
                rb"^incremental records [0-9]+ ", b"incremental records 6 ", first
            )
            assert older != first, first
            path.write_bytes(older + b"\n" + rest)

    assert _not_taken(*_plants(tmp_path / "p", plant)) == "no_record"


def test_a_record_of_another_version_of_the_host_takes_nothing_over(
    tmp_path: pathlib.Path,
) -> None:
    """The run in `A` was one of another version of the host: its record serves no run of this one."""
    where, control = tmp_path / "p", tmp_path / "p-control"
    _project(where)
    settle(where, "nocommit", version="0")
    shutil.copytree(where, control, symlinks=True)
    _taken(*_commit(control, version="0")[:2])
    _not_taken(*_commit(where, version="1"))


def test_a_store_that_is_gone_takes_nothing_over(tmp_path: pathlib.Path) -> None:
    assert _not_taken(*_plants(tmp_path / "p", shutil.rmtree)) == "no_record"


def test_a_store_whose_records_may_not_be_used_takes_nothing_over(
    tmp_path: pathlib.Path,
) -> None:
    """Reuse is switched off in `A` (a withdrawal `off`): no record of it may be used. A record of another store that its
    withdrawals forbid is not taken in at all, so the unit has no record here."""

    def plant(store: pathlib.Path) -> None:
        withdrawals = store / "withdrawals"
        numbers = [
            int(path.name) for path in withdrawals.iterdir() if path.name.isdigit()
        ]
        off = {"off": {"why": "shut for the test"}}
        (withdrawals / str(max(numbers, default=0) + 1)).write_text(json.dumps(off))

    assert _not_taken(*_plants(tmp_path / "p", plant)) == "no_record"


def test_a_store_without_a_record_of_the_unit_takes_nothing_over(
    tmp_path: pathlib.Path,
) -> None:
    """`A` is there, and has no record of `u0` any more."""

    def plant(store: pathlib.Path) -> None:
        for path in _records(store):
            path.unlink()

    assert _not_taken(*_plants(tmp_path / "p", plant)) == "no_record"
