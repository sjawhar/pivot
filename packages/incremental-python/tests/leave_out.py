"""Takes each function out of the library in turn and runs the tests of that function in tests/test_watch_library.py,
with ten others, against what is left: just the tests of that function have to fail, and at least one of them. The
library as a whole passes all of them first.

    python tests/leave_out.py <scratch directory> [<function>...]

A function that is taken out is no longer exported and no longer put into the tables of loaded libraries, so a program's
call goes to the C library. As a plugin of pytest (`-p leave_out`), this module writes which functions each test uses."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree

CRATE = pathlib.Path(__file__).resolve().parent.parent
SOURCE = CRATE / "watch/watch.c"
TESTS = CRATE / "tests/test_watch_library.py"
EVERYTHING = {"watch_begin", "watch_end"}


def functions(source: str) -> list[str]:
    """The functions that the library exports, and dlsym, which it puts into the tables alone."""
    names = re.findall(r"^OUT [^(]*?\b(\w+)\(", source, re.M)
    names += re.findall(r"^(?:ENTRY|ENTRY_OF|OLD|OLD_AT)\((\w+),", source, re.M)
    names += [f"old_{name}" for name in re.findall(r"^ENTRY_OF_FIRST\((\w+),", source, re.M)]
    names += re.findall(r'"\.globl (\w+)\\n"', source)
    return sorted(set(names)) + ["dlsym"]


def without(source: str, name: str) -> str:
    """The source with `name` taken out."""
    if name == "dlsym":
        changed = source.replace('{"dlsym", (void *)watch_dlsym}, ', "")
    else:
        changed = re.sub(rf"\bSTAND\({name}\),? ?", "", source)
        changed = re.sub(rf"^OUT ([^(]*?\b{name}\()", r"\1", changed, count=1, flags=re.M)
        first = rf"|ENTRY_OF_FIRST\({name.removeprefix('old_')}," if name.startswith("old_") else ""
        changed = re.sub(
            rf"^((?:(?:ENTRY|ENTRY_OF|OLD|OLD_AT)\({name},{first})[^\n]*)$",
            rf'\1\n__asm__(".hidden {name}\\n");',
            changed,
            count=1,
            flags=re.M,
        )
        changed = changed.replace(f'".globl {name}\\n"', f'".globl {name}\\n.hidden {name}\\n"')
    if changed == source:
        raise SystemExit(f"{name}: nothing to take out")
    return changed


def build(source: str, out: pathlib.Path) -> None:
    out = out.resolve()
    out.with_suffix(".c").write_text(source)
    flags = shlex.split((CRATE / "watch/cflags").read_text())
    subprocess.run(
        ["cc", *flags, "-Wno-error", "-w", "-o", out, out.with_suffix(".c")], check=True, cwd=CRATE
    )


def pytest(
    library: pathlib.Path, report: pathlib.Path, *selection: str
) -> subprocess.CompletedProcess:
    """Runs the tests that are chosen (all of them where none is) against the library."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "leave_out",
            f"--junitxml={report}",
            *(selection or [str(TESTS)]),
        ],
        cwd=CRATE,
        env=os.environ | {"WATCH_LIBRARY": str(library), "PYTHONPATH": str(CRATE / "tests")},
        capture_output=True,
        text=True,
    )


def failed(report: pathlib.Path) -> dict[str, str]:
    """Each test that failed or could not run, with the line that it failed with."""
    found = {}
    for case in ElementTree.parse(report).iter("testcase"):
        for bad in [*case.iter("failure"), *case.iter("error")]:
            name = f"{case.get('classname').rsplit('.', 1)[-1]}::{case.get('name')}"
            text = bad.get("message") or (bad.text or "").strip().splitlines()[-1:] or [""]
            found[name] = text if isinstance(text, str) else text[0]
    return found


def pytest_collection_modifyitems(items) -> None:
    """Writes, for each test, the functions that it uses: by `uses`, or as the parameter that names one."""
    into = os.environ.get("LEAVE_OUT_USES")
    if not into:
        return
    names = set(functions(SOURCE.read_text()))
    uses = {}
    for item in items:
        given = set(getattr(item.function, "uses", ()))
        for value in getattr(getattr(item, "callspec", None), "params", {}).values():
            if isinstance(value, str) and value in names:
                given.add(value)
        uses[f"{item.module.__name__.rsplit('.', 1)[-1]}::{item.name}"] = sorted(given)
    pathlib.Path(into).write_text(json.dumps(uses, indent=1))


def main() -> int:
    scratch = pathlib.Path(sys.argv[1])
    scratch.mkdir(parents=True, exist_ok=True)
    source = SOURCE.read_text()
    chosen = sys.argv[2:] or functions(source)
    whole = scratch / "whole.so"
    build(source, whole)
    os.environ["LEAVE_OUT_USES"] = str(scratch / "uses.json")
    base = pytest(whole, scratch / "whole.xml")
    del os.environ["LEAVE_OUT_USES"]
    uses = json.loads((scratch / "uses.json").read_text())
    if base.returncode:
        print(base.stdout[-3000:], file=sys.stderr)
        raise SystemExit("the whole library does not pass")
    print(f"whole library: {len(uses)} tests pass", flush=True)
    wrong = 0
    for name in chosen:
        started = time.monotonic()
        library = scratch / f"without-{name}.so"
        build(without(source, name), library)
        mine = {test for test, used in uses.items() if name in used or name in EVERYTHING}
        rest = sorted(set(uses) - mine)
        others = rest[:: max(1, len(rest) // 10)][:10]
        tests = [
            f"{TESTS.relative_to(CRATE)}::{test.split('::', 1)[1]}"
            for test in sorted(mine) + others
        ]
        pytest(library, scratch / f"without-{name}.xml", *tests)
        bad = failed(scratch / f"without-{name}.xml")
        wrongly = sorted(set(bad) - mine)
        verdict = "ok" if bad and not wrongly else "WRONG"
        wrong += verdict != "ok"
        print(
            f"{verdict} {name}: {len(set(bad) & mine)} of its {len(mine)} tests failed, {len(wrongly)} of {len(others)} "
            f"others, {time.monotonic() - started:.0f} s"
        )
        for test in sorted(bad):
            print(f"    {'' if test in mine else 'OTHER '}{test}: {bad[test][:200]}")
        if not mine:
            print("    no test uses it")
        sys.stdout.flush()
    print(f"{len(chosen) - wrong} of {len(chosen)} functions as they should be")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
