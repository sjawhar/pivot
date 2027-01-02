"""Where a call would say something else today, something that the watch says it used has another
answer today. Each call that takes a path is made with each thing that can be there, and each of
these is then held against each other one: a link, what it leads to, and what is missing on the
way."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

PROGRAMS = pathlib.Path(__file__).resolve().parent / "programs"
# What the docs of the package name: of these nobody knows all that they used.
SAID = {
    "python": {"open a", "os.posix_spawn", "subprocess.run"},
    "ccode": {"fopen a"},
    "program": {"fopen a"},
}


@pytest.fixture(scope="module")
def calls(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    place, source = tmp_path_factory.mktemp("places"), PROGRAMS / "places.c"
    ways = {"program": [], "ccode": ["-shared", "-fPIC"]}
    for name, flags in ways.items():
        subprocess.run(["cc", "-O1", *flags, "-o", place / name, source], check=True)
    return {"python": "", **{name: str(place / name) for name in ways}}


@pytest.mark.parametrize("way", ["python", "ccode", "program"])
def test_a_call_that_says_something_else_today_has_another_answer_today(
    way: str, calls: dict[str, str], library: str, tmp_path: pathlib.Path
) -> None:
    every = "3" if way == "program" else "1"  # it takes ten times as long
    done = subprocess.run(
        [sys.executable, PROGRAMS / "places.py", way, tmp_path, library, calls[way], every],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    told = json.loads(done.stdout)
    number = {ask: at for at, ask in enumerate(told["asked"])}
    kept, others, said = list[str](), 0, set[str]()
    for run in told["runs"]:
        if run["unknown"]:
            said.add(run["call"])
            continue
        if run["is_own"]:
            continue  # what it made or took away is its own, and no longer there to ask of
        answers = told["answers"][run["path"]]
        asks = [number[ask] for ask in run["asks"]]
        for later in told["runs"]:
            if (later["call"], later["path"]) != (run["call"], run["path"]):
                continue
            if later["says"] == run["says"]:
                continue
            others += 1
            if all(answers[run["tree"]][ask] == answers[later["tree"]][ask] for ask in asks):
                kept.append(
                    f"{run['call']} {run['path']}: {run['says']!r} at {run['tree']}, "
                    f"{later['says']!r} at {later['tree']}, and it asked {run['asks']}"
                )
    assert others > (1_000 if way == "program" else 10_000), "the calls said the same everywhere"
    assert said == SAID[way]
    assert not kept, f"{len(kept)} of {others}: " + "\n".join(kept[:20])
