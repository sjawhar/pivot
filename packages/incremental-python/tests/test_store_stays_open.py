"""The store stays open between the runs of one process: the next run takes the records that came since and forgets those
that are gone, and reads no file of records again that it read before. A file of records is written once, under the digest
of what it holds.

What only reads a store (`asked`, `packed`, `given_by_hand`, `incomplete`, `outputs_in_place`, `outputs_named`,
`answers_now`) reads that one too, where it has the records of each version that are in the store. Else the store that was
opened to be read stays open for the next of these. `noted` reads no store: it says what the record that the last call of
the process kept a unit from asked, so a record that another process wrote since is not in it.

Each session runs in a process of its own, which writes the engine's profile line after each run (`INCREMENTAL_PROFILE`):
its count `record_files_read` says how many files of records were read, and `store_kept_open` how often a run or `asked`
took the store that the run before left. Both count since the line before, so a run after `asked` counts both.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
_FOUND: list[Any] = []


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
    """One unit, `u0`, which reads `in` and writes `a`. It asks of `in` and of `in.TEXT`, where TEXT is what `in` holds,
    so that the questions of its records tell them apart."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.ran: list[str] = []

    def began(self, sink: Any) -> None:
        self.sink = sink

    def answer(self, asked: list[Any], look: int | None) -> list[Any]:
        return [self._answer(question) for question in asked]

    def _own(self, text: str) -> list[Any]:
        """A question of the host's own, for `noted`, where the session has the step `says`."""
        return [{"own": ["said", text]}] if (self.root / "says").exists() else []

    def _answer(self, question: Any) -> Any:
        if "units" in question:
            return {"value": [{"unit": "u0", "needs": []}], "complete": True}
        if "asks" in question:
            text = (self.root / "in").read_text()
            return {
                "value": {
                    "asks": [
                        {"file": "in"},
                        {"file": f"in.{text}"},
                        *self._own(text),
                    ],
                    "complete": True,
                }
            }
        if "may_keep" in question:
            return "yes"
        if "own" in question:
            text = (self.root / "in").read_text()
            is_so = "yes" if question["own"][1] == text else "no"
            return {"answer": is_so, "complete": True, "rests_on": [{"file": "in"}]}
        return {"answer": "a", "text": "", "complete": True}

    def run(self, work: Any) -> None:
        for one in work["units"]:
            self.ran.append(one["unit"])
            (self.root / "a").write_text((self.root / "in").read_text())
            time.sleep(
                0.05
            )  # the clock of the file system has to move after the last write
            ran = {
                "unit": one["unit"],
                "ended": "done",
                "complete": True,
                "observed_by": "plug-in",
            }
            self.sink.say(
                {"ran": {**ran, "asked": [], "outputs": {"a": {"path": "a"}}}}
            )
        self.sink.say({"done": work["id"]})


def settle(root: pathlib.Path, store: pathlib.Path, version: str = "1") -> list[str]:
    """One run of the plug-in `host` of `version`, and the units that ran in it."""
    root.mkdir(parents=True, exist_ok=True)
    host = Host(root)
    _module().settle(
        does_run=True, store=str(store), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[],
        command=[], name="host", version=version, host=host, loaded=[], loaded_since=(0, time.time_ns()),
    )  # fmt: skip
    return host.ran


def look(root: pathlib.Path, store: pathlib.Path, version: str = "1") -> None:
    """One look of the plug-in `host` of `version`, as a status: it runs nothing."""
    root.mkdir(parents=True, exist_ok=True)
    _module().settle(
        does_run=False, store=str(store), root=str(root), wanted=[], jobs=1, watch=False, given=[], accepted=[],
        command=[], name="host", version=version, host=Host(root), loaded=[], loaded_since=(0, time.time_ns()),
    )  # fmt: skip


def _counts(profile: pathlib.Path) -> dict[str, int]:
    """The counts of the engine's last profile line: what this process counted so far."""
    lines = profile.read_text().splitlines() if profile.exists() else []
    return json.loads(lines[-1])["profile"]["counts"] if lines else {}


def _now() -> float:
    """The moment by the clock that every process reads alike, so that moments of two processes compare."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


_HOLD = """
import fcntl, sys, time
with open(sys.argv[1], "a+b") as file:
    fcntl.flock(file, fcntl.LOCK_EX)
    print("held", flush=True)
    time.sleep(float(sys.argv[2]))
    let_go = time.clock_gettime(time.CLOCK_MONOTONIC)
    fcntl.flock(file, fcntl.LOCK_UN)
    print(let_go, flush=True)
"""


def _hold(path: pathlib.Path, seconds: float) -> subprocess.Popen[str]:
    """Another process that holds the lock of `path` for `seconds`, once it has it, as a writer of records holds it. Then it
    says the moment right before it let go ([`_now`])."""
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(path), str(seconds)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None and holder.stdout.readline() == "held\n"
    return holder


def _readers(root: pathlib.Path, store: pathlib.Path) -> dict[str, Any]:
    """What each function that only reads the store at `store` says of `u0` and of `u1`, which never had a record, and what
    `noted` says of them."""
    module, at, units = _module(), str(store), ["u0", "u1"]
    packed = module.packed(at, "u0")
    return {
        "noted": module.noted(at, "said", units),
        "noted of another kind": module.noted(at, "never said", units),
        "packed": packed
        and {**packed, "bytes": hashlib.sha256(packed["bytes"]).hexdigest()},
        "packed of u1": module.packed(at, "u1"),
        "given_by_hand": module.given_by_hand(at, units),
        "incomplete": module.incomplete(at, units),
        "outputs_in_place": module.outputs_in_place(at, str(root), units),
        "outputs_named": sorted(
            [unit, str(path)] for unit, path in module.outputs_named(at, "a")
        ),
        "answers_now": module.answers_now(str(root), [{"file": "in"}], store=at),
    }


def session(where: pathlib.Path, steps: list[str]) -> list[dict[str, Any]]:
    """Runs STEPS in this process, on the project `where/root` and the store `where/store`:
    `in TEXT` writes `in`; `says` lets the host ask a question of its own from then on; `settle` runs; `other VERSION` runs once in another process, as that version of the plug-in;
    `asked` asks what the newest record of `u0` asked; `answered` gives every record of `u0` and of `u1` with its answers
    (`answered`); `readers` calls all else that only reads the store (`_readers`); `look` looks as a status does, and runs nothing;
    `noted` gives what `noted` says of `u0` and `u1`; `collect AGE NEWEST` collects the store; `other-collect AGE NEWEST` does
    that in another process; `remove` removes the
    store; `hold SECONDS` lets another process hold the lock of the writers of records for so long, once it has it;
    `cd DIR` goes into `where/DIR`; `store PATH` names the store by PATH from then on, from the directory of the process;
    `link NAME TARGET` makes `where/NAME` a link to `where/TARGET`, or turns it there. For
    each `settle`: the units that ran, how many files of records were read since the run before, how often the store that
    the run before left was taken since, the seconds it took, and the moment it ended ([`_now`]), which comes after it
    wrote its records. For each `asked`: what it gave for `u0`. For each `hold`: the moment right before the other process
    let go of the lock."""
    root, store, profile = (
        where / "root",
        where / "store",
        pathlib.Path(os.environ["INCREMENTAL_PROFILE"]),
    )
    root.mkdir(parents=True, exist_ok=True)
    said: list[dict[str, Any]] = []
    holders: list[tuple[subprocess.Popen[str], dict[str, Any]]] = []
    for step in steps:
        kind, _, rest = step.partition(" ")
        if kind == "in":
            (root / "in").write_text(rest)
            time.sleep(0.05)
        elif kind == "says":
            (root / "says").write_text("")
        elif kind == "settle":
            before, began = _counts(profile), _now()
            ran = settle(root, store)
            ended, after = _now(), _counts(profile)
            read = after.get("record_files_read", 0) - before.get(
                "record_files_read", 0
            )
            kept = after.get("store_kept_open", 0) - before.get("store_kept_open", 0)
            said.append(
                {
                    "ran": ran,
                    "read": read,
                    "kept": kept,
                    "files": len(os.listdir(store / "records")),
                    "took": ended - began,
                    "ended": ended,
                }
            )
        elif kind == "other":
            program = f"import pathlib, test_store_stays_open as t; t.settle(pathlib.Path({str(root)!r}), pathlib.Path({str(store)!r}), {rest!r})"
            env = {
                name: value
                for name, value in os.environ.items()
                if name != "INCREMENTAL_PROFILE"
            }
            subprocess.run(
                [sys.executable, "-c", program],
                env=env,
                check=True,
                capture_output=True,
            )
        elif kind == "asked":
            said.append({"asked": _module().asked(str(store), ["u0"]).get("u0")})
        elif kind == "look":
            look(root, store)
        elif kind == "noted":
            said.append({"noted": _module().noted(str(store), "said", ["u0", "u1"])})
        elif kind == "answered":
            said.append({"answered": _module().answered(str(store), ["u0", "u1"])})
        elif kind == "readers":
            said.append(_readers(root, store))
        elif kind == "collect":
            age, newest = rest.split()
            _module().collect(str(store), int(age), int(newest))
        elif kind == "other-collect":
            age, newest = rest.split()
            program = f"import test_store_stays_open as t; t._module().collect({str(store)!r}, {int(age)}, {int(newest)})"
            env = {
                name: value
                for name, value in os.environ.items()
                if name != "INCREMENTAL_PROFILE"
            }
            subprocess.run([sys.executable, "-c", program], env=env, check=True, capture_output=True)
        elif kind == "remove":
            shutil.rmtree(store)
        elif kind == "cd":
            (where / rest).mkdir(parents=True, exist_ok=True)
            os.chdir(where / rest)
        elif kind == "store":
            store = pathlib.Path(rest)
        elif kind == "link":
            name, target = rest.split()
            (where / target).mkdir(parents=True, exist_ok=True)
            (where / name).unlink(missing_ok=True)
            (where / name).symlink_to(where / target)
        elif kind == "hold":
            held: dict[str, Any] = {}
            said.append(held)
            holders.append((_hold(store / "last-time", float(rest)), held))
        else:
            raise ValueError(step)
    for holder, held in holders:
        assert holder.stdout is not None
        held["let_go"] = float(holder.stdout.readline())
        holder.wait()
    return said


def _session(where: pathlib.Path, steps: list[str]) -> list[dict[str, Any]]:
    """`session` in a process of its own."""
    where.mkdir(parents=True, exist_ok=True)
    program = f"import json, pathlib, test_store_stays_open as t; print(json.dumps(t.session(pathlib.Path({str(where)!r}), {steps!r})))"
    env = {
        **os.environ,
        "PYTHONPATH": str(HERE),
        "INCREMENTAL_PROFILE": str(where / f"profile-{time.time_ns()}.jsonl"),
    }
    done = subprocess.run(
        [sys.executable, "-c", program], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_a_run_takes_a_record_that_another_process_wrote_after_the_run_before(
    tmp_path: pathlib.Path,
) -> None:
    """After the first run, another process runs `u0` for the new `in`: the next run of this process keeps that result."""
    first, second = _session(tmp_path, ["in 1", "settle", "in 2", "other 1", "settle"])

    assert first["ran"] == ["u0"] and second["kept"] == 1, (first, second)
    assert second["ran"] == [], (
        "the record of the other process holds for `in` as it is"
    )
    assert second["read"] == 1, "the one file that came since is read, and no other"
    assert (tmp_path / "root/a").read_text() == "2"


def test_a_record_that_a_collection_took_after_the_run_before_is_not_used(
    tmp_path: pathlib.Path,
) -> None:
    """Another process runs `u0` for the new `in`, and the next run of this process keeps that result. Then a collection
    takes every record: the next run, for the same `in`, runs `u0`, as a process that opens the store anew does."""
    steps = ["in 1", "settle", "in 2", "other 1", "settle", "collect 0 1", "settle"]
    first, second, third = _session(tmp_path, steps)

    assert first["ran"] == ["u0"] and second["ran"] == [], (first, second)
    assert third["kept"] == 1, third
    assert third["ran"] == ["u0"], (
        "the record is gone, and the store that stayed open does not use it"
    )
    control = tmp_path / "control"
    _session(control, steps[:-1])
    [anew] = _session(control, ["settle"])
    assert anew["kept"] == 0 and anew["ran"] == ["u0"], (
        "a process that opens the store anew runs `u0` too"
    )


def test_a_run_whose_store_was_removed_after_the_run_before_opens_it_anew(
    tmp_path: pathlib.Path,
) -> None:
    """The store is removed between two runs: the second run opens it anew, as an empty store, and runs `u0` again."""
    first, second = _session(tmp_path, ["in 1", "settle", "remove", "settle"])

    assert first["ran"] == ["u0"], first
    assert second["kept"] == 0, (
        "the store that stayed open could not take what came since"
    )
    assert second["ran"] == ["u0"], "nothing of the store that was removed is used"
    assert (tmp_path / "store/records").is_dir()


def test_each_run_reads_only_the_files_of_records_that_came_since_the_run_before(
    tmp_path: pathlib.Path,
) -> None:
    """Twelve runs, each for another `in`, each with one file of records more. After the first, each run of the process
    reads only those that came since the run before; a process with one run reads each file once, as before."""
    steps = [step for number in range(12) for step in (f"in {number}", "settle")]
    runs = _session(tmp_path, steps)

    assert all(one["ran"] == ["u0"] for one in runs), runs
    assert [one["kept"] for one in runs] == [0] + [1] * 11, runs
    assert runs[-1]["files"] >= 12, runs
    assert [one["read"] for one in runs[1:]] == [0] * 11, (
        "a run has the file that it wrote, and none other came"
    )
    [one] = _session(tmp_path, ["in 0", "settle"])
    assert one["kept"] == 0 and one["read"] == runs[-1]["files"], (one, runs[-1])


def test_asked_takes_a_record_that_another_process_wrote_after_the_run_before(
    tmp_path: pathlib.Path,
) -> None:
    """After the first run, another process runs `u0` for the new `in`. `asked` gives the questions of that record from the
    store that stayed open, as `asked` of a process that opens the store gives them, and reads only its file."""
    steps = ["in 1", "settle", "in 2", "other 1", "asked", "settle"]
    first, asked, second = _session(tmp_path, steps)

    assert first["ran"] == ["u0"], first
    assert (
        asked["asked"] is not None
        and "in.2" in asked["asked"]
        and "in.1" not in asked["asked"]
    ), asked
    [anew] = _session(tmp_path, ["asked"])
    assert asked == anew, "a process that opens the store is the control"
    assert second["ran"] == [], second
    assert second["kept"] == 2, "`asked` and the run took the store that stayed open"
    assert second["read"] == 1, (
        "`asked` read the one file that came since, and the run none"
    )


def test_asked_beside_records_of_another_version_opens_the_store(
    tmp_path: pathlib.Path,
) -> None:
    """After the first run, another version of the plug-in runs `u0` for the new `in`. The store that stayed open does not
    take the records of that version, so `asked` opens the store and gives the newest record of all, as before."""
    steps = ["in 1", "settle", "in 2", "other 2", "asked", "settle"]
    first, asked, second = _session(tmp_path, steps)

    assert first["ran"] == ["u0"], first
    assert (
        asked["asked"] is not None
        and "in.2" in asked["asked"]
        and "in.1" not in asked["asked"]
    ), asked
    [anew] = _session(tmp_path, ["asked"])
    assert asked == anew, "a process that opens the store is the control"
    assert second["kept"] == 1, (
        "the run took the store that stayed open, and `asked` did not"
    )
    assert second["ran"] == ["u0"], (
        "the record of the other version serves no run of this one"
    )


def test_answered_gives_every_record_with_the_answers_of_its_run_also_beyond_the_newest_sixteen(
    tmp_path: pathlib.Path,
) -> None:
    """Eighteen runs of `u0`, each for another `in`: `answered` gives eighteen records, the newest first, also the two beyond
    the sixteen that a decision reads, each with when it was written, who vouches for it and its questions with the answers
    that its run got: the digest of what `in` held then, and `false` for `in.N`, which is not there; none of the engine's own
    questions, and nothing of `u1`, which has no record. `asked`, of the newest record alone, is the control: it has `in.18`
    and the engine's `may_keep`."""
    steps = [step for number in range(1, 19) for step in (f"in {number}", "settle")]
    *runs, answered, asked = _session(tmp_path, [*steps, "answered", "asked"])

    assert [run["ran"] for run in runs] == [["u0"]] * 18, runs
    assert "in.18" in asked["asked"] and "may_keep" in asked["asked"], asked
    assert set(answered["answered"]) == {"u0"}, answered
    records = json.loads(answered["answered"]["u0"])
    held = lambda number: hashlib.sha256(str(number).encode()).hexdigest()  # noqa: E731
    assert [record["asked"] for record in records] == [
        [[{"file": "in"}, held(number)], [{"file": f"in.{number}"}, False]]
        for number in range(18, 0, -1)
    ], records
    assert {record["observed_by"] for record in records} == {"plug-in"}, records
    times = [record["at_ms"] for record in records]
    assert times == sorted(times, reverse=True), times


def test_each_reader_takes_the_store_that_stayed_open_with_what_came_since(
    tmp_path: pathlib.Path,
) -> None:
    """After the first run, another process runs `u0` for the new `in`. Each reader says of that record from the store that
    stayed open what it says in a process that opens the store, and all of them read only its file. The last run is in a
    store of its own and only gives the counts: nothing writes to the first one after the readers."""
    steps = ["says", "in 1", "settle", "readers", "in 2", "other 1", "readers"]
    steps += [f"store {tmp_path / 'apart'}", "settle"]
    _, before, now, last = _session(tmp_path, steps)

    assert before["noted"] == now["noted"] == {}, ("`u0` ran, and no call of this process kept it since", before, now)
    assert before["packed"]["name"] != now["packed"]["name"]
    assert len(now["outputs_named"]) == 2, "each good run has its output"
    [anew] = _session(tmp_path, ["readers"])
    odd = {name: (now[name], anew[name]) for name in now if now[name] != anew[name]}
    assert odd == {}, "a process that opens the store is the control"
    assert last["read"] == 1, "all readers read the one file that came since"


def test_readers_without_a_run_read_each_file_once(tmp_path: pathlib.Path) -> None:
    """Where no run left a store open, the first reader opens the store, and the others take that one with what came since:
    also a record that another process writes between them, of whichever version."""
    steps = ["says", "in 1", "other 1", "in 2", "other 2", "readers", "readers"]
    steps += ["in 3", "other 2", "readers", f"store {tmp_path / 'apart'}", "settle"]
    *said, last = _session(tmp_path, steps)

    assert [one["noted"] for one in said] == [{}, {}, {}], ("no call of this process settled units", said)
    names = [one["packed"]["name"] for one in said]
    assert names[0] == names[1] != names[2], ("the readers take the record that another process wrote between them", said)
    assert said[0] == said[1]
    [anew] = _session(tmp_path, ["readers"])
    odd = {
        name: (said[2][name], anew[name])
        for name in anew
        if said[2][name] != anew[name]
    }
    assert odd == {}, "a process that opens the store is the control"
    assert last["read"] == 3, "each file once for all readers"


def test_readers_beside_records_of_another_version_open_the_store_once(
    tmp_path: pathlib.Path,
) -> None:
    """The store that the run left does not take the records of another version, so the readers open one that does, once."""
    steps = ["says", "in 1", "settle", "in 2", "other 2", "readers", "readers"]
    steps += [f"store {tmp_path / 'apart'}", "settle"]
    _, one, two, last = _session(tmp_path, steps)

    assert one["noted"] == {} and one == two, (one, two)
    assert last["read"] == 1 + 2, (
        "the run's store reads the new file, the readers' both"
    )


def test_readers_say_nothing_of_a_store_that_was_removed(
    tmp_path: pathlib.Path,
) -> None:
    """And what a store in the same place has that was made since then, and nothing of it for the store at another path."""
    steps = ["says", "in 1", "other 1", "readers", "remove", "readers"]
    steps += ["in 2", "other 1", "readers", f"store {tmp_path / 'none'}", "readers"]
    first, gone, new, none = _session(tmp_path, steps)

    assert first["noted"] == new["noted"] == {}, ("no call of this process settled units", first, new)
    assert first["packed"]["name"] != new["packed"]["name"], (first, new)
    assert gone["noted"] == {} and gone["outputs_named"] == [] and not gone["packed"]
    assert len(new["outputs_named"]) == 1, (
        "the output of the removed store is not named"
    )
    assert none["noted"] == {} and none["outputs_named"] == [] and not none["packed"]


def test_a_run_waits_for_another_writer_of_records_also_after_a_run_that_did_not(
    tmp_path: pathlib.Path,
) -> None:
    """Another process holds the lock of the writers of records longer than a writer waits, as one that hangs: the second
    run writes without it after a second. Then another process holds it for a short while, as one that writes: the third
    run waits for it, as a run of a process that opens the store waits, so that their records get two times. A wait for the
    other writer is told by moments: the run ended after the other process let go. Load makes that later and never earlier,
    unless it keeps the other process more than half a second past its time, so that the run stops waiting first. The
    second run's wait is a length that the engine counts itself, which load only makes longer."""
    steps = ["in 1", "settle", "hold 3", "in 2", "settle", "hold 0.5", "in 3", "settle"]
    first, _, second, held, third = _session(tmp_path, steps)

    assert [one["ran"] for one in (first, second, third)] == [["u0"]] * 3
    assert second["took"] >= 1, "the second run waited a second, and wrote then"
    assert third["kept"] == 1, third
    assert third["ended"] > held["let_go"], "the third run waited for the other writer"
    [held, anew] = _session(tmp_path, ["hold 0.5", "in 4", "settle"])
    assert anew["kept"] == 0 and anew["ended"] > held["let_go"], (
        "a process that opens the store waits too"
    )


def _names_the_store_there(
    tmp_path: pathlib.Path, steps: list[str], old: str, new: str
) -> None:
    """Another process ran `u0` for `1` into the store at `new`; this process ran it for `2` into the one at `old`, which
    stays open. Then the same path text names the store at `new`: `asked` and the next run use that one."""
    first, asked, second = _session(tmp_path, steps)

    assert first["ran"] == ["u0"], first
    assert asked["asked"] is not None and "in.1" in asked["asked"], asked
    assert "in.2" not in asked["asked"], "`asked` read the store that stayed open"
    assert second["kept"] == 0 and second["ran"] == ["u0"], second
    counts = [len(os.listdir(tmp_path / one / "store/records")) for one in (old, new)]
    assert counts == [1, 2], "the run wrote into the store that its path names now"


def test_a_relative_path_names_the_store_of_the_directory_that_the_process_went_to(
    tmp_path: pathlib.Path,
) -> None:
    """The store is named `store`, from the directory of the process: after it went from `a` to `b`, that is `b/store`."""
    steps = ["cd b", "store store", "in 1", "other 1", "cd a", "in 2", "settle"]
    steps += ["cd b", "asked", "in 3", "settle"]
    _names_the_store_there(tmp_path, steps, "a", "b")


def test_a_path_through_a_link_names_the_store_that_the_link_leads_to_now(
    tmp_path: pathlib.Path,
) -> None:
    """The store is named `l/store`, and `l` is a link: after it was turned from `s1` to `s2`, that is `s2/store`."""
    steps = ["cd .", "store l/store", "link l s2", "in 1", "other 1", "link l s1"]
    steps += ["in 2", "settle", "link l s2", "asked", "in 3", "settle"]
    _names_the_store_there(tmp_path, steps, "s1", "s2")


def test_noted_after_a_look_says_what_the_record_that_the_look_kept_asked(
    tmp_path: pathlib.Path,
) -> None:
    """A look, as a status, then `noted`: what the record that `u0` holds on asked. Then another process writes a newer record
    of `u0`, and then collects the store so that the one that the look kept goes: `noted` still says what the look kept, since
    a status line of the look is of that record. A process that looked at nothing says nothing. (Another process runs `u0`
    twice first: here a run right after the first run of a unit runs it once more, and a look then says that it runs.)"""
    steps = ["says", "in 1", "other 1", "other 1", "look", "noted", "in 2", "other 1", "noted"]
    steps += ["other-collect 0 1", "noted"]
    one, two, three = _session(tmp_path, steps)

    assert one["noted"] == {"u0": "1"}, one
    assert two["noted"] == {"u0": "1"}, ("not the record that the other process wrote since", two)
    assert three["noted"] == {"u0": "1"}, ("nor what a process that opens the store anew would read", three)
    [anew] = _session(tmp_path, ["noted"])
    assert anew["noted"] == {}, anew


def test_noted_after_a_look_says_what_the_record_that_holds_asked_not_the_newest(
    tmp_path: pathlib.Path,
) -> None:
    """Runs of `u0` for `1` and for `2`, then `in` holds 1 again: the look puts back the result of the record of 1, which holds,
    and `noted` says what that one asked, not what the newest record asked. Where `in` holds 3, `u0` would run: `noted` says
    nothing of it. (The first run of `u0` is followed by one more, as a run right after the first run of a unit runs it once
    more: the record of that first run would not hold.)"""
    steps = ["says", "in 1", "other 1", "other 1", "in 2", "other 1", "in 1", "look", "noted", "in 3", "look", "noted"]
    put_back, runs = _session(tmp_path, steps)

    assert put_back["noted"] == {"u0": "1"}, put_back
    assert runs["noted"] == {}, ("a unit that would run holds on no record", runs)


def test_noted_after_a_run_says_what_the_record_that_it_kept_asked(
    tmp_path: pathlib.Path,
) -> None:
    """A run that runs `u0` keeps nothing of it, so `noted` says nothing; the next run keeps it, and `noted` says what the record
    that it kept asked. (Another process ran it first: here a run right after the first run of a unit runs it once more.)"""
    steps = ["says", "in 1", "other 1", "settle", "noted", "settle", "noted"]
    ran, after_the_run, kept_run, kept = _session(tmp_path, steps)

    assert ran["ran"] == ["u0"] and kept_run["ran"] == [], (ran, kept_run)
    assert after_the_run == {"noted": {}}, ("it ran", after_the_run)
    assert kept["noted"] == {"u0": "1"}, kept


def test_noted_after_a_look_reads_no_store(tmp_path: pathlib.Path) -> None:
    """After a look, `noted` says what the look kept, and opens and reads no store. The last run is in a store of its own and
    only gives the counts."""
    steps = ["says", "in 1", "other 1", "in 2", "other 1", "look", "noted"]
    steps += [f"store {tmp_path / 'apart'}", "settle"]
    noted, last = _session(tmp_path, steps)

    assert noted["noted"] == {"u0": "2"}, noted
    assert last["kept"] == 0 and last["read"] == 0, last
