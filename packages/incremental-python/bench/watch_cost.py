"""What the library costs a program that a stage starts, and what Python's hook costs a started Python: each way, in
turns, many times; the least and the median. It needs only cc, Python and /usr/bin/cat.

    python3 bench/watch_cost.py [--library <watch.so>] [--before <library of the trial>] [--turns N] [--scratch <dir>]
                                [--only cat,python,subprocess,events]

--library is the library to measure (by default it is compiled from watch/watch.c); the parts that are left out are
always compiled from watch/watch.c. --before is the library of the trial, which needs WATCH_SHIM.

Ways, for one start of `cat /dev/null` by posix_spawn from a C program:
  none          no library
  empty         an empty library in LD_PRELOAD of the started program: what loading any library costs
  idle          the library in LD_PRELOAD of the started program, without notes: loading it, its relocations, its start
                without work
  attach        and the notes: the map, the P note, the r of the program
  libraries     and the look at each loaded library for the mark (L) and for the project (r)
  child         and the search for Python's hook: all that the started program pays
  total         the program that starts them has the library too: and the look at each program that it starts, its S
                note, the copy of the variables
  without-deaf  total without the look at the program to start
  before        the library of the trial, both sides
Then `python -c pass` started the same way (none, no-hook, total, before), Python's subprocess.run of cat (none, total,
before), and in a started Python one audit event, one open() and one import of a module (none, no-hook, total)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

CRATE = pathlib.Path(__file__).resolve().parent.parent
SOURCE = CRATE / "watch/watch.c"
CAT = ["/usr/bin/cat", "/dev/null"]

NO_HOOK = ("            look_at_libraries(0);\n            hook_python(0);\n", "            look_at_libraries(0);\n")
NO_LOOK = ("            look_at_libraries(0);\n", "")
NO_LOOK_AT_END = ("    if (!in_stage) look_at_libraries(0);\n", "")
NO_DEAF = ("static int deaf(int given, const char *path, int depth) {\n", "static int deaf(int given, const char *path, int depth) {\n    if (path) return 0;\n")

SPAWN = r"""
#define _GNU_SOURCE
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
extern char **environ;
// spawn_many <count> <program> [<word>...]: the nanoseconds of one start. SPAWN_PRELOAD and SPAWN_WATCH are LD_PRELOAD
// and INCREMENTAL_WATCH of the programs that it starts, not its own.
int main(int n, char **a) {
    if (n < 3) return 2;
    int count = atoi(a[1]), have = 0;
    char *env[4096], line[2][4096];
    for (char **at = environ; *at && have < 4000; at++)
        if (!strncmp(*at, "SPAWN_PRELOAD=", 14)) snprintf(line[0], 4096, "LD_PRELOAD=%s", *at + 14), env[have++] = line[0];
        else if (!strncmp(*at, "SPAWN_WATCH=", 12)) snprintf(line[1], 4096, "INCREMENTAL_WATCH=%s", *at + 12), env[have++] = line[1];
        else env[have++] = *at;
    env[have] = NULL;
    struct timespec begun, ended;
    clock_gettime(CLOCK_MONOTONIC, &begun);
    for (int i = 0; i < count; i++) {
        pid_t child;
        int status;
        if (posix_spawn(&child, a[2], NULL, NULL, a + 2, env) || waitpid(child, &status, 0) != child || status) return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &ended);
    printf("%.0f\n", ((ended.tv_sec - begun.tv_sec) * 1e9 + (ended.tv_nsec - begun.tv_nsec)) / count);
    return 0;
}
"""

SUBPROCESS = """
import subprocess, sys, time
count = int(sys.argv[1])
began = time.perf_counter_ns()
for _ in range(count):
    subprocess.run(sys.argv[2:], check=True)
print((time.perf_counter_ns() - began) // count)
"""

EVENTS = """
import os, sys, time
count, modules, place = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
began = time.perf_counter_ns()
for _ in range(count):
    sys.audit("watch.cost")
audit = (time.perf_counter_ns() - began) // count
began = time.perf_counter_ns()
for _ in range(count):
    open(os.devnull).close()
opened = (time.perf_counter_ns() - began) // count
sys.path.insert(0, place)
began = time.perf_counter_ns()
for i in range(modules):
    __import__(f"module_{i}")
imported = (time.perf_counter_ns() - began) // modules
print(audit, opened, imported)
"""


def patched(source: str, *changes: tuple[str, str]) -> str:
    for old, new in changes:
        if source.count(old) != 1:
            raise SystemExit(f"not once in watch/watch.c: {old!r}")
        source = source.replace(old, new)
    return source


def build(scratch: pathlib.Path, library: pathlib.Path | None) -> dict[str, pathlib.Path]:
    flags = shlex.split((CRATE / "watch/cflags").read_text())
    source = SOURCE.read_text()
    variants = {
        "no-hook": patched(source, NO_HOOK),
        "no-look": patched(source, NO_HOOK, NO_LOOK, NO_LOOK_AT_END),
        "no-deaf": patched(source, NO_DEAF),
        "empty": "",
    }
    if library is None:
        variants["watch"] = source
    made = {"watch": library} if library else {}
    for name, text in variants.items():
        (scratch / f"{name}.c").write_text(text)
        out, source_file = (scratch / f"{name}.so").resolve(), (scratch / f"{name}.c").resolve()
        subprocess.run(["cc", *flags, "-w", "-Wno-error", "-o", out, source_file], check=True, cwd=CRATE)
        made[name] = out
    (scratch / "spawn_many.c").write_text(SPAWN)
    subprocess.run(["cc", "-O2", "-o", scratch / "spawn_many", scratch / "spawn_many.c"], check=True)
    made["spawn_many"] = scratch / "spawn_many"
    return made


def main() -> int:
    given = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    given.add_argument("--library", type=pathlib.Path)
    given.add_argument("--before", type=pathlib.Path)
    given.add_argument("--turns", type=int, default=11)
    given.add_argument("--starts", type=int, default=1000)
    given.add_argument("--scratch", type=pathlib.Path)
    given.add_argument("--only", default="", help="the groups to run, as cat,python,subprocess,events")
    arguments = given.parse_args()
    scratch = arguments.scratch or pathlib.Path(tempfile.mkdtemp(prefix="watch-cost-"))
    scratch.mkdir(parents=True, exist_ok=True)
    made = build(scratch, arguments.library.resolve() if arguments.library else None)
    watcher = ctypes.CDLL(str(made["watch"]))
    watcher.watch_begin.argtypes = [ctypes.c_char_p]
    plain = {k: v for k, v in os.environ.items() if k not in {"LD_PRELOAD", "INCREMENTAL_WATCH", "WATCH_SHIM"}}
    project = scratch / "project"
    modules = scratch / "modules"
    for place in (project, modules):
        place.mkdir(exist_ok=True)
    count_of_modules = 200
    for i in range(count_of_modules):
        (modules / f"module_{i}.py").write_text(f"VALUE = {i}\n")
    notes = scratch / "notes"
    python = sys.executable
    starts = arguments.starts

    def ours(library: str) -> dict[str, str]:
        """The program that starts them has the library and the notes, and hands both on."""
        assert watcher.watch_begin(os.fsencode(notes)) == 0
        return plain | {"LD_PRELOAD": str(made[library]), "INCREMENTAL_WATCH": str(notes)}

    def theirs(library: str, notes_too: bool = True) -> dict[str, str]:
        """Only the programs that it starts have the library."""
        assert watcher.watch_begin(os.fsencode(notes)) == 0
        return plain | {"SPAWN_PRELOAD": str(made[library])} | ({"SPAWN_WATCH": str(notes)} if notes_too else {})

    def trial() -> dict[str, str]:
        (scratch / "trial.notes").write_bytes(b"")
        return plain | {"LD_PRELOAD": str(arguments.before), "WATCH_SHIM": f"{scratch / 'trial.notes'}||{project}"}

    spawn = [str(made["spawn_many"])]
    python_pass = [python, "-c", "pass"]
    in_python = [python, "-c", EVENTS, str(starts * 20), str(count_of_modules), str(modules)]
    # name: (the environment of what runs, the command; it prints nanoseconds)
    ways = {
        "cat none": (lambda: plain, [*spawn, str(starts), *CAT]),
        "cat empty": (lambda: theirs("empty", notes_too=False), [*spawn, str(starts), *CAT]),
        "cat idle": (lambda: theirs("watch", notes_too=False), [*spawn, str(starts), *CAT]),
        "cat attach": (lambda: theirs("no-look"), [*spawn, str(starts), *CAT]),
        "cat libraries": (lambda: theirs("no-hook"), [*spawn, str(starts), *CAT]),
        "cat child": (lambda: theirs("watch"), [*spawn, str(starts), *CAT]),
        "cat total": (lambda: ours("watch"), [*spawn, str(starts), *CAT]),
        "cat without-deaf": (lambda: ours("no-deaf"), [*spawn, str(starts), *CAT]),
        "python none": (lambda: plain, [*spawn, str(starts // 10), *python_pass]),
        "python no-hook": (lambda: ours("no-hook"), [*spawn, str(starts // 10), *python_pass]),
        "python total": (lambda: ours("watch"), [*spawn, str(starts // 10), *python_pass]),
        "subprocess none": (lambda: plain, [python, "-c", SUBPROCESS, str(starts // 2), *CAT]),
        "subprocess total": (lambda: ours("watch"), [python, "-c", SUBPROCESS, str(starts // 2), *CAT]),
        "events none": (lambda: plain, in_python),
        "events no-hook": (lambda: ours("no-hook"), in_python),
        "events total": (lambda: ours("watch"), in_python),
    }
    if arguments.before:
        ways |= {
            "cat before": (trial, [*spawn, str(starts), *CAT]),
            "python before": (trial, [*spawn, str(starts // 10), *python_pass]),
            "subprocess before": (trial, [python, "-c", SUBPROCESS, str(starts // 2), *CAT]),
        }
    subprocess.run(in_python, env=plain, check=True, capture_output=True)
    if arguments.only:
        ways = {name: way for name, way in ways.items() if name.split()[0] in arguments.only.split(",")}
    found: dict[str, list[list[int]]] = {name: [] for name in ways}
    names = list(ways)
    began = time.monotonic()
    for turn in range(arguments.turns):
        for name in names[turn % len(names) :] + names[: turn % len(names)]:
            environment, command = ways[name]
            out = subprocess.run(command, env=environment(), capture_output=True, text=True)
            if out.returncode:
                raise SystemExit(f"{name}: {out.returncode} {out.stderr}")
            found[name].append([int(word) for word in out.stdout.split()])
        print(f"turn {turn + 1} of {arguments.turns}, {time.monotonic() - began:.0f} s", file=sys.stderr, flush=True)
    (scratch / "raw.json").write_text(json.dumps(found, indent=1))

    def row(name: str, measure: str, values: list[int], base: list[int]) -> None:
        least, median = min(values), statistics.median(values)
        print(f"{name:20} {measure:14} {least:10.0f} {median:10.0f} {least - min(base):11.0f} {median - statistics.median(base):12.0f}")

    print(f"{'way':20} {'ns for one':14} {'least':>10} {'median':>10} {'least-none':>11} {'median-none':>12}")
    for name in names:
        group = name.split()[0]
        if group == "events" or f"{group} none" not in found:
            continue
        row(name, "start", [v[0] for v in found[name]], [v[0] for v in found[f"{group} none"]])
    for i, measure in enumerate(("audit event", "open()", "import") if "events none" in found else ()):
        for name in ("events none", "events no-hook", "events total"):
            row(name, measure, [v[i] for v in found[name]], [v[i] for v in found["events none"]])
    print(f"{arguments.turns} turns, {time.monotonic() - began:.0f} s; raw values in {scratch / 'raw.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
