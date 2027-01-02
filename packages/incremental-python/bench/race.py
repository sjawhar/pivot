"""race.py BIN TIMES: an edit between the tool's reading of a file and the shared part's look at it, in both forms.

Runs 1 and 2 build and keep. In run 3 pipeline.txt is rewritten right before or right after the tool reads it. Run 4 changes
nothing. Then out/u1.txt has to hold the new words, as a build from nothing gives. Prints one line for each cell.
"""
import collections, os, pathlib, subprocess, sys, tempfile

HERE, BIN = pathlib.Path(__file__).resolve().parent, pathlib.Path(sys.argv[1]).resolve()


def run(form, base, more):
    root, store = base / "project", base / "store"
    e = {k: os.environ[k] for k in ("PATH", "TMPDIR") if k in os.environ} | {"LP_LIB": str(BIN / "incremental_python.so")} | more
    reader = [sys.executable, str(HERE / "reader.py")]
    argv = [*reader, "library", str(root), str(store)] if form == "library" else [
        str(BIN / "incremental-engine"), "run", "--store", str(store), "--root", str(root), "--jobs", "1", "--", *reader, "serve", str(root)]
    done = subprocess.run(argv, env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    said = [line for line in done.stdout.splitlines() if " u1: " in line]
    if done.returncode or len(said) != 1:
        raise SystemExit(f"UNKNOWN: {argv}: {done.returncode}\n{done.stdout}\n{done.stderr[-2000:]}")
    run.why = said[0]
    return said[0].split()[0]


for form in ("program", "library"):
    for gives in ("", "1") if BIN.name == "bin-gives" else ("",):
        for moment in ("before", "after"):
            seen = collections.Counter()
            for _ in range(int(sys.argv[2])):
                with tempfile.TemporaryDirectory() as name:
                    base = pathlib.Path(name)
                    (base / "project").mkdir()
                    (base / "project/pipeline.txt").write_text("old words")
                    more = {"GIVES": gives}
                    how = [run(form, base, more), run(form, base, more), run(form, base, more | {"EDIT": moment}), run(form, base, more)]
                    assert how[:2] == ["ran", "kept"], (how, run.why)
                    right = (base / "project/out/u1.txt").read_text() == "new words"
                    seen[("right" if right else "WRONG", " then ".join(how[2:]))] += 1
            print(f"{form:8} {'the reader gives the digest' if gives else 'the shared part looks itself':29} edit {moment:6} the read:",
                  "; ".join(f"{n} {a} (runs 3 and 4: {b})" for (a, b), n in seen.items()), flush=True)
