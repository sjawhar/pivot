"""Each call that takes a path, with each thing that can be there. Prints as JSON, for each, what the
call says there and what the watch says that it used, and how the engine answers each of these where
each other thing is there.

    places.py WAY CACHE LIBRARY CALLS [EVERY]

WAY is python, or ccode (C code in the process of the stage), or program (a started one). Of the
things that can be there it takes one of EVERY."""

import ctypes
import filecmp
import glob
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
import time

import incremental_python
import incremental_watch as watch

ONE = "#!/bin/true\n"


class Link(str):
    """Where it points. A plain text is what a file has, and None is a directory."""


# What is there, for a call that gets `r/p`. Only rights that let everybody look: what a call says of
# the others is a question of its own (`may`).
AT_ITSELF = [
    {},
    {"p": ONE},
    {"p": ""},
    {"p": None},
    {"p": None, "p/x": ONE},
    {"p": Link("t")},
    {"p": Link("t"), "t": ONE},
    {"p": Link("t"), "t": None},
    {"p": Link("t/"), "t": ONE},
    {"p": Link("l"), "l": Link("t")},
    {"p": Link("l"), "l": Link("t"), "t": ONE},
    {"p": Link("p")},
    {"p": Link("m/t")},
    {"p": Link("m/t"), "m": None},
    {"p": Link("m/t"), "m": None, "m/t": ONE},
    {"p": Link("m/t"), "m": Link("k"), "k": None, "k/t": ONE},
    {"p": Link("m/t"), "m": Link("e/k"), "e/k": None, "e/k/t": Link("../t"), "e/t": ONE},
    {"p": Link("m/t"), "m": Link("e/k"), "e/k": None, "e/k/t": Link("../t")},
]
# And for one that gets `r/m/p`.
ON_THE_WAY = [
    {},
    {"m": ONE},
    {"m": None},
    {"m": None, "m/p": ONE},
    {"m": None, "m/p": None},
    {"m": None, "m/p": Link("t")},
    {"m": None, "m/p": Link("t"), "m/t": ONE},
    {"m": Link("k")},
    {"m": Link("k"), "k": None},
    {"m": Link("k"), "k": None, "k/p": ONE},
]
# Of a look only the kind of what is there: its size and times are no part of what is compared.
KIND = "(lambda at: stat.S_IFMT(at.st_mode))"
LOOKS = {
    "os.access F_OK": "os.access(P, os.F_OK)",
    "os.access R_OK": "os.access(P, os.R_OK)",
    "os.access W_OK": "os.access(P, os.W_OK)",
    "os.access X_OK": "os.access(P, os.X_OK)",
    "os.access F_OK, not through": "os.access(P, os.F_OK, follow_symlinks=False)",
    "os.access R_OK, effective": "os.access(P, os.R_OK, effective_ids=True)",
    "os.path.exists": "os.path.exists(P)",
    "os.path.lexists": "os.path.lexists(P)",
    "os.path.isfile": "os.path.isfile(P)",
    "os.path.isdir": "os.path.isdir(P)",
    "os.path.islink": "os.path.islink(P)",
    "os.path.getsize": "os.path.getsize(P) < 0",
    "os.path.realpath": "os.path.realpath(P)",
    "os.path.realpath, strict": "os.path.realpath(P, strict=True)",
    "os.path.samefile": "os.path.samefile(P, 'r/t')",
    "os.path.ismount": "os.path.ismount(P)",
    "os.stat": KIND + "(os.stat(P))",
    "os.lstat": KIND + "(os.lstat(P))",
    "os.lstat, slash": KIND + "(os.lstat(P + '/'))",
    "os.path.lexists, slash": "os.path.lexists(P + '/')",
    "os.readlink, slash": "os.readlink(P + '/.')",
    "os.stat, in a folder": "(lambda d: ["
    + KIND
    + "(os.stat(P, dir_fd=d)), os.close(d)][0])(os.open('.', os.O_RDONLY))",
    "os.readlink": "os.readlink(P)",
    "os.listdir": "sorted(os.listdir(P))",
    "os.scandir": "sorted(e.name for e in os.scandir(P))",
    "os.listdir above": "sorted(os.listdir(os.path.dirname(P)))",
    "os.scandir above, is_file": "sorted((e.name, e.is_file()) for e in os.scandir(os.path.dirname(P)))",
    "os.scandir above, is_dir": "sorted((e.name, e.is_dir()) for e in os.scandir(os.path.dirname(P)))",
    "os.scandir above, is_symlink": "sorted((e.name, e.is_symlink()) for e in os.scandir(os.path.dirname(P)))",
    "os.scandir above, stat": "sorted((e.name, "
    + KIND
    + "(e.stat())) for e in os.scandir(os.path.dirname(P)))",
    "os.walk": "sorted(map(repr, os.walk(P)))",
    "os.walk above, through": "sorted(map(repr, os.walk(os.path.dirname(P), followlinks=True)))",
    "glob below": "sorted(glob.glob(P + '/*'))",
    "glob of it": "sorted(glob.glob(P[:-1] + '[p]'))",
    "Path.exists": "pathlib.Path(P).exists()",
    "Path.is_file": "pathlib.Path(P).is_file()",
    "Path.is_dir": "pathlib.Path(P).is_dir()",
    "Path.is_symlink": "pathlib.Path(P).is_symlink()",
    "Path.resolve": "str(pathlib.Path(P).resolve())",
    "Path.iterdir": "sorted(map(str, pathlib.Path(P).iterdir()))",
    "Path.rglob": "sorted(map(str, pathlib.Path(P).rglob('*')))",
    "Path.read_text": "pathlib.Path(P).read_text()",
    "open r": "open(P).read()",
    "open rb": "open(P, 'rb').read().decode()",
    "os.open O_RDONLY": "READ(os.open(P, os.O_RDONLY))",
    "os.open O_NOFOLLOW": "READ(os.open(P, os.O_RDONLY | os.O_NOFOLLOW))",
    "os.open O_NOFOLLOW, slash": "READ(os.open(P + '/', os.O_RDONLY | os.O_NOFOLLOW))",
    "os.open O_DIRECTORY": "os.close(os.open(P, os.O_RDONLY | os.O_DIRECTORY))",
    "os.open O_PATH": "os.close(os.open(P, os.O_PATH))",
    "os.chdir": "[os.chdir(P), os.chdir(BASE)][0]",
    "shutil.which": "shutil.which(os.path.abspath(P))",
    "shutil.copy to": "[shutil.copyfile(P, 'made'), open('made').read(), os.unlink('made')][1]",
    "filecmp.cmp": "filecmp.cmp(P, 'r/o', shallow=False)",
    "subprocess.run": "subprocess.run([os.path.abspath(P)]).returncode",
    "os.posix_spawn": "os.waitpid(os.posix_spawn(os.path.abspath(P), [P], {}), 0)[1]",
    "two looks": "(os.path.islink(P), os.path.exists(P))",
}
CHANGES = {
    "open w": "open(P, 'w').write('new')",
    "open a": "open(P, 'a').write('new')",
    "open x": "open(P, 'x').write('new')",
    "open r+": "open(P, 'r+').write('new')",
    "os.open O_WRONLY": "os.close(os.open(P, os.O_WRONLY))",
    "os.open O_RDWR": "READ(os.open(P, os.O_RDWR))",
    "os.open O_CREAT": "os.close(os.open(P, os.O_WRONLY | os.O_CREAT, 0o644))",
    "os.open O_RDONLY O_CREAT": "READ(os.open(P, os.O_RDONLY | os.O_CREAT, 0o644))",
    "os.mkdir": "os.mkdir(P)",
    "os.makedirs, exist_ok": "os.makedirs(P, exist_ok=True)",
    "os.rmdir": "os.rmdir(P)",
    "os.unlink": "os.unlink(P)",
    "Path.unlink, missing_ok": "pathlib.Path(P).unlink(missing_ok=True)",
    "os.rename of it": "os.rename(P, 'r/new')",
    "os.rename there": "os.rename('r/o', P)",
    "os.rename of a folder there": "MOVE(P)",
    "os.link of it": "os.link(P, 'r/new')",
    "os.link there": "os.link('r/o', P)",
    "os.symlink there": "os.symlink('o', P)",
    "os.truncate": "os.truncate(P, 1)",
    "os.chmod": "os.chmod(P, 0o700)",
    "os.utime": "os.utime(P, (1, 1))",
    "Path.touch": "pathlib.Path(P).touch()",
    "shutil.rmtree, ignore_errors": "shutil.rmtree(P, ignore_errors=True)",
}


def READ(number: int) -> str:
    try:
        return os.read(number, 99).decode()
    finally:
        os.close(number)


def MOVE(path: str) -> None:
    os.mkdir("made")
    try:
        os.rename("made", path)
    except OSError:
        os.rmdir("made")
        raise


C_LOOKS = """
access F_OK
access R_OK
access W_OK
access X_OK
faccessat F_OK
faccessat X_OK, effective
faccessat F_OK, not through
euidaccess R_OK
stat
lstat
lstat, slash
fstatat
fstatat, not through
statx
statx, not through
readlink
readlinkat
readlink, slash
realpath
realpath_chk
canonicalize
opendir
scandir
fts
nftw
glob
open O_RDONLY
open64 O_RDONLY
openat O_RDONLY
open O_NOFOLLOW
open O_NOFOLLOW, slash
open O_DIRECTORY
open O_PATH
open O_PATH, not through
fopen r
fopen64 r
freopen r
chdir
execv
execvp
posix_spawn
system
popen
mmap
inotify_add_watch
syscall openat
ftok
dlopen
pathconf
getxattr
""".strip().split("\n")
C_CHANGES = """
open O_WRONLY
open O_RDWR
open O_CREAT
open O_RDONLY O_CREAT
open O_TRUNC
open O_CREAT O_EXCL
creat
fopen w
fopen a
fopen r+
fopen w+
fopen a+
mkdir
rmdir
unlink
remove
rename of it
rename there
link of it
link there
symlink there
truncate
chmod
utimensat
chown
mknod
mkfifo
""".strip().split("\n")


def put(tree: dict[str, str | None]) -> None:
    shutil.rmtree("r", ignore_errors=True)
    for name, held in {"": None, "o": "own", "e": None, **tree}.items():
        place = pathlib.Path("r", name)
        if held is None:
            place.mkdir()
        elif isinstance(held, Link):
            place.symlink_to(held)
        else:
            place.write_text(held)
            place.chmod(0o755)
    time.sleep(0.013)  # a file system takes the time of the last tick for what it makes


def state() -> list[object]:
    """What is there, also whether it is the same thing still."""
    found = list[object]()
    for folder, folders, files in os.walk("r"):
        for name in sorted(["", *folders, *files]):
            at = os.lstat(os.path.join(folder, name))
            found.append((folder, name, at.st_ino, at.st_mode, at.st_mtime_ns, at.st_ctime_ns))
    return found


def questions(record: watch.Record) -> list[str]:
    """What a host asks the engine of it."""
    found: list[dict[str, object]] = [{"file": path} for path in record["files"]]
    found += [{"link": path} for path in {*record["links"], *record["itself"]}]
    found += [{"dir_without": [path, record["made_in"].get(path, [])]} for path in record["dirs"]]
    return [json.dumps(question) for question in found]


def main(way: str, cache: str, library: str, calls: str, every: int = 1) -> None:
    os.chdir(tempfile.mkdtemp(dir=cache))
    here = os.getcwd()
    at_call: dict[str, object] = {"BASE": here, "READ": READ}
    for module in (filecmp, glob, os, pathlib, shutil, stat, subprocess):
        at_call[module.__name__] = module
    if way == "ccode":
        answer = ctypes.CDLL(calls).answer
        answer.restype = ctypes.c_char_p
        at_call["RUN"] = lambda name, path: answer(name.encode(), path.encode()).decode()
    elif way == "program":
        at_call["RUN"] = lambda name, path: subprocess.run([calls, name, path], capture_output=True)
    texts, changes = {**LOOKS, **CHANGES}, {*CHANGES}
    if way != "python":
        changes = {*C_CHANGES}
        texts = {name: f"str(RUN({name!r}, P))" for name in (*C_LOOKS, *C_CHANGES)}
    compiled = {name: compile(text, name, "eval") for name, text in texts.items()}
    watch.install([os.path.dirname(__file__)], cache, library=library)
    watch.before_stages(here, tempfile.mkdtemp(dir=cache))
    scratch = tempfile.mkdtemp(dir=cache)
    runs = list[dict[str, object]]()
    places = ("r/p", AT_ITSELF[::every]), ("r/m/p", ON_THE_WAY[::every])
    for path, trees in places:
        for number, tree in enumerate(trees):
            with watch.quiet():
                put(tree)
                before = state()
            for name, code in compiled.items():
                watch.begin(here, scratch)
                fails = False
                try:
                    says = str(eval(code, {**at_call, "P": path}))
                except Exception as error:
                    fails, says = True, f"{type(error).__name__} {getattr(error, 'errno', '')}"
                record = watch.finish_stage()
                with watch.quiet():
                    os.chdir(here)
                    is_other = state() != before
                    if is_other:
                        put(tree)
                        before = state()
                runs.append(
                    {
                        "call": name,
                        "path": path,
                        "tree": number,
                        "says": says,
                        "is_own": is_other
                        or (name in changes and not fails and "error" not in says),
                        "asks": questions(record),
                        "unknown": sorted(
                            {*record["missed"], *record["unheard"]} - {*record["earlier_unseen"]}
                        ),
                    }
                )
    asked = list(dict.fromkeys(ask for run in runs for ask in run["asks"]))
    answers = dict[str, list[list[object]]]()
    for path, trees in places:
        answers[path] = []
        for tree in trees:
            with watch.quiet():
                put(tree)
            given = incremental_python.answers_now(here, [json.loads(ask) for ask in asked])
            answers[path].append(json.loads(given))
    print(json.dumps({"runs": runs, "asked": asked, "answers": answers}))


if __name__ == "__main__":
    main(*sys.argv[1:5], *map(int, sys.argv[5:]))
