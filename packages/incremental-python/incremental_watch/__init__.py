"""Hears what a stage uses and did not declare: files, directories, variables and programs.

A host is a program that runs the stages of a project in Python. In the process in which stages run
it calls `install` and `before_stages`, and for each stage `begin`, `pause` when the stage's own code
is over, and `finish_stage`, which gives what the stage used as a `Record`. `explain` puts one in
words. In the process that loads the project it calls `load_begins` and `load_is_over`, and asks
`questions`. What it looks at for itself while the project's code runs, it does in `quiet`.

This package decides nothing and keeps nothing: what a record means for the next run is up to the
engine. It knows nothing of the host.

What a stage looks at after it changed that itself, it takes for its own, and its lists leave it out.
Another stage that runs at the same time can have changed the same place in between. So the record
says where that was (`own_changed`, `own_seen`, `own_listed`, and `own_lists` for a name that is
there no more), and from when to when the stage ran, for whoever has the records of all stages of a
run.

Its limits, each with the smallest example. What a stage takes in one of these ways can change, and
the stage is kept. `missed` or `unheard` in its record, or `explain`, names each of the first kind:

- a variable that a started program takes, where neither its command nor a file of the project that
  it read asks for it by its name: `os.environ["LE" + "VEL"]` in a script. One that no letter of its
  name is a capital in counts only where it was set then: `echo $level`;
- what an earlier stage of the same process read and left in C code, or in a library that got it
  after it was read: `random.seed(open("seed.txt").read())`, then `random.random()` in a later one;
- what a module of the project used as it was imported, and set something by it that lies outside of
  the module, for a stage whose own code gets at nothing of that module:
  `random.seed(int(os.environ["SEED"]))` in `seeds.py`, then `random.random()` in the stage. The
  record has such a use, and `unreached` or `unreached_variables` says by which modules;
- where the end of a file was at which it only writes: `open("log.txt", "a").tell()`;
- the number of a line in the source: `work.__code__.co_firstlineno`, when a line is put above it.
  Only `missed_in` says so, for a host that has the code of the stage in a pickle;
- all variables at once: `dict(os.environ)`;
- the names in a directory above the project, where a program lists them, but for the four that bun
  looks for there: `subprocess.run(["ls", ".."])`;
- a variable that is another one in each session: `os.environ["PWD"]`;
- what came over the network, or by a Unix socket that was there before the stage, and what a
  container read: `docker run image`;
- what a program read that cannot have the library, such as one of Go, one that was linked without
  the C library, or one that calls the kernel by itself; what a library of C code read that calls
  the kernel by itself; and what a process did that C code forked, once Python runs in it:
  `ctypes.CDLL(None).fork()`;
- each program, and what C code read by itself, where the host gave `install` no library:
  `subprocess.run(["cat", "words.txt"])`, `pyarrow.parquet.read_table("words.parquet")`. Then
  `unheard` has the name of each package with C code that was loaded, whether it read a file or not;
- in which files the C library finds a language or its messages, in a place that the project names:
  `locale.bindtextdomain("tool", "messages")`;
- all of C code and of programs, where the library that the host gave cannot be loaded, or cannot be
  put before the C library: then each stage says so;
- what a started program reads after it began to watch programs of its own, as a host that runs in a
  stage does.

Nothing names these:

- what an earlier stage of the same process read and found to be what a module has already:
  `if tables.level != level: tables.level = level`, and then `tables.level` in a later one. An
  assignment counts whatever came out, but not one that did not run;
- the same where one line assigns it to more than ten things, for those after the tenth:
  `for row in tables.rows: row.level = level`;
- what a library read in an earlier stage and did no more with than to tell a class of another
  module: `if wanted: Sequence.register(Row)`, and then `isinstance(row, Sequence)` in a later one;
- a file of the system or of what is installed: `open("/etc/hosts")`. What a link in there leads to
  is that too, also where it lies in the project. And so is the code of an installed library, edited
  in place or in another version: whether that starts a stage is up to the host;
- what is no file, directory, variable or program: `time.time()`, `os.cpu_count()`;
- a Unix socket that is not there, or that another program makes while the stage runs:
  `connection.connect("service.sock")`;
- what only one of its own changes needs, without which the stage would fail: the directory of what
  it makes or removes, `os.remove("logs/old.txt")`, and that no other thing is in the same place;
- what somebody else writes into a file of the stage's own before the stage reads that back by the
  same name: `open("own.txt", "w").write("1")`, then `echo 2 > own.txt` from outside, then
  `open("own.txt").read()`. Another file that they put in its place counts, and so does this one
  where the stage reads it by way of a link;
- that a directory on the way is another one than at the time, where a started program only listed
  names there or asked for one, and then a name was added beside that: `ls tables/names`, then
  `mv other tables` and `touch tables/new` from outside;
- that something was there as a started program asked only for that, where others made it just before
  and removed it after, and the stage changed another name in the same directory: `test -e ready`;
- that two names are one file, where they were before the stage: it writes `one` and reads that
  again, and a stage beside it writes `other`, after `ln one other` before the run;
- whether a file or directory is there that it then makes, or writes from nothing, itself, and what
  others put into such a directory later: `if os.path.exists("out"): shutil.rmtree("out")`, and then
  `os.mkdir("out")`;
- what others put into a directory that the stage made by another name and then renamed, or that it
  removes at its end: `os.rename("made.tmp", "made")`, then `os.listdir("made")`;
- whether something was where a link led, when only a look by a started program or C code asked that,
  and the stage turned or removed the link later: `test -e latest`, then `ln -sfn new latest`. What
  was read by way of a link, or is there now, counts;
- what a look found first, where the same place in the code looks until others change it:
  `while os.path.exists("lock"): time.sleep(1)` is over by the last one;
- the time of a file, of which only the content counts: `os.path.getmtime("words.txt")`;
- the size of a file that C code or a started program asks for and does not read:
  `subprocess.run(["test", "-s", "words.txt"])`;
- the number of a file: `os.stat("words.txt").st_ino`, or `ftok("words.txt", 1)` in C, when the
  same content is put there anew;
- the rights of a file or directory, or its owner, where a look at it gives them:
  `os.stat("tool").st_mode`, when a `chmod` follows. What `os.access` says is compared;
- that a directory on the way can be searched, where it was: `open("data/words.txt")`, when a
  `chmod a-x data` follows. The stage would fail, or do without the file;
- the extended attributes of a file: `os.getxattr("words.txt", "user.note")`. The record says that
  the file was looked at. A stage whose result depends on an attribute takes it as a parameter;
- an error of that moment in what is no call for a path: a read of a file that is open on a disk
  that fails, or memory or a thread that the system refuses. After one in a call for a path, such as
  too many open files, `unheard` has `FAILED`;
- the file system that a path is on: `shutil.disk_usage("data").free`;
- where the host gave `install` no library: a look past `os`, or by a name that was taken from it
  before that, `posix.stat("maybe.txt")`; and what the C code of Python itself asks, as `ctypes`,
  `ssl` and `readline`: `context.load_verify_locations("ca.pem")`. With a library both count;
- a database that SQLite opens beside another one, where the process was not started with the
  library: `connection.execute("attach database 'more.db' as more")`;
- a shared library that is looked for by its name alone and is not there: `ctypes.CDLL("libx.so")`;
- what a shared library reads while it is loaded, before anybody calls it: a constructor in C++;
- the content of a module that was imported before the stage and that a library or a pickle takes by
  its name: `pickle.load(file)`; an import statement of the project is up to the host;
- a module that is added to an archive on `sys.path`, and the archive from which the host itself
  imports the project: `code.zip`;
- what C code reads in a thread that a stage left, after that stage and before the next one begins.
  What Python code reads there counts for each later stage;
- what a load read before another one began in another thread, as there is one load at a time;
- what a process used that was forked while the project loads:
  `multiprocessing.get_context("fork").Pool(1).map(os.path.getsize, ["words.txt"])` in a module;
- what a started program asks of the C library by a handle of its own:
  `ctypes.CDLL("libc.so.6").access(b"words.txt", 0)` in a script. In the stage itself it is heard;
- which library read a file, where a function of the host called it for the project:
  `asked_by_libraries` has it only where the project, or a library that the project called, did.
  Not tried: a pickled object of a library that itself reads and keeps a file while it is unpickled;
- a variable that C code takes without the C library's `getenv`: `environ[0]`;
- that the project asked for a variable, where a compiled program outside of it did, `../made`, or a
  library of the project whose function ends in `return getenv("LEVEL")` and was called by an
  installed one. The variable is in `variables`, and not in `of_project`;
- another place in front of the one where a program, a library or a started Python's module was found:
  `PATH`, `LD_LIBRARY_PATH` or `PYTHONPATH` with one more directory. What was found there is
  compared, and each of these where the stage's own Python code asks for it;
- a call of the kernel whose number C code computes, or that is another one than `openat`:
  `syscall(SYS_openat2, ...)`;
- the line of a class: `Table.__firstlineno__`;
- what a thread does when its stage is over.

Two things count that the stage does not use: the name that it gives to `open` beside an `opener`,
as a path from the working directory, whatever the opener takes it for; and a variable that a script
asks for in a line that did not run, `if false; then echo $LEVEL; fi`, or that another script gave it.
"""

from __future__ import annotations

from incremental_watch._explain import explain
from incremental_watch._hooks import quiet
from incremental_watch._abilities import ABILITIES, EVERY_RECORD
from incremental_watch._library import FAILED, NO_LIBRARY, NOT_STARTED
from incremental_watch._library import write as write_library
from incremental_watch._load import (
    asked_by_libraries,
    load_begins,
    load_goes_on,
    load_is_over,
    load_missed,
    load_was_relative,
    questions,
)
from incremental_watch._places import modules_like_pythons
from incremental_watch._revision import revision
from incremental_watch._stage import (
    Record,
    before_stages,
    begin,
    finish_stage,
    install,
    missed_in,
    pause,
)
from incremental_watch._ways import UNKNOWN

__all__ = [
    "ABILITIES",
    "EVERY_RECORD",
    "FAILED",
    "NO_LIBRARY",
    "NOT_STARTED",
    "UNKNOWN",
    "Record",
    "asked_by_libraries",
    "before_stages",
    "begin",
    "explain",
    "finish_stage",
    "install",
    "load_begins",
    "load_goes_on",
    "load_is_over",
    "load_missed",
    "load_was_relative",
    "missed_in",
    "modules_like_pythons",
    "pause",
    "questions",
    "quiet",
    "revision",
    "write_library",
]
