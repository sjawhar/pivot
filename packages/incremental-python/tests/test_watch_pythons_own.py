"""What the C code of Python itself asks is heard, whether it lies in a file of its own or in the
interpreter, as `ctypes`, sqlite and OpenSSL do in the builds that `uv` installs.

Run it with both kinds of Python: which modules are in the interpreter is asked of that one.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import NamedTuple

import pytest

import incremental_watch as watch
from incremental_watch import _library

CRATE = pathlib.Path(__file__).resolve().parent.parent
ZONE = "/usr/share/zoneinfo/UTC"
C = "import ctypes; c = ctypes.CDLL(None)"
WAL = """
import sqlite3
d = sqlite3.connect("first.db"); d.execute("pragma journal_mode=wal"); d.execute("create table t(a)")
d.commit(); d.execute("pragma wal_checkpoint(truncate)"); d.execute("insert into t values (7)"); d.commit()
for end in ("", "-wal"): shutil.copy("first.db" + end, "big.db" + end)
d.close(); os.unlink("first.db")
"""
CERTIFICATE = """
import subprocess
words = "req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -subj /CN=x -days 9".split()
subprocess.run(["openssl", *words], check=True, capture_output=True)
"""


class Case(NamedTuple):
    module: str
    line: str  # the stage
    asks: list[str]
    before: str = ""  # makes the files
    imports: str = ""  # runs before the stage
    also: tuple[str, ...] = ()  # what it can ask beside that


CASES = {
    # By Python's own functions: once, and nothing beside it.
    "os.stat": Case("posix", "os.stat('words.txt')", ["words.txt"]),
    "os.stat of nothing": Case("posix", "os.path.exists('none')", ["none"]),
    "os.stat of no path": Case("posix", "os.path.exists('a' + chr(0))", []),
    "os.access": Case("posix", "os.access('words.txt', 4)", ["words.txt"]),
    "os.readlink": Case("posix", "os.readlink('led')", ["led"]),
    "os.statvfs": Case("posix", "os.statvfs('words.txt')", ["words.txt"]),
    "os.pathconf": Case("posix", "os.pathconf('words.txt', 'PC_NAME_MAX')", ["words.txt"]),
    "os.scandir": Case(
        "posix", "[e.stat() for e in os.scandir('notes')]", ["notes/one.txt", "notes"]
    ),
    "os.listdir": Case("posix", "os.listdir('notes')", ["notes"]),
    "os.chmod": Case("posix", "os.chmod('notes', 0o755)", ["notes"]),
    "open": Case("_io", "open('words.txt').read()", ["words.txt"]),
    "nothing": Case("posix", "0", []),
    "a quiet look at a path that is no text": Case(
        "posix",
        "asks()",
        [],
        "",
        "import pathlib\nimport incremental_watch as watch\ndef asks():\n    with watch.quiet():\n"
        "        [pathlib.Path(name).exists() for name in ('words.txt', 'none')]\n"
        "        pathlib.Path('led').lstat()",
    ),
    "a removal": Case("posix", "os.mkdir('new'), os.mkdir('new/in'), shutil.rmtree('new')", []),
    # Past `os`.
    "posix.stat": Case("posix", "posix.stat('words.txt')", ["words.txt"], "", "import posix"),
    "posix.stat of nothing": Case(
        "posix", "tried(lambda: posix.stat('none'))", ["none"], "", "import posix"
    ),
    "posix.access": Case(
        "posix", "posix.access('words.txt', 0)", ["words.txt"], "", "import posix"
    ),
    "posix.readlink": Case("posix", "posix.readlink('led')", ["led"], "", "import posix"),
    "posix.listdir": Case("posix", "posix.listdir('notes')", ["notes"], "", "import posix"),
    "posix.open": Case(
        "posix", "posix.close(posix.open('words.txt', 0))", ["words.txt"], "", "import posix"
    ),
    # What Python announced or told is over when C code asks.
    "C after a look that failed": Case(
        "_ctypes",
        "tried(lambda: os.stat('a' + chr(0))), c.access(b'words.txt', 0)",
        ["words.txt"],
        "",
        C,
    ),
    "a look past `os` after one that failed": Case(
        "posix",
        "os.path.exists('none'), posix.access('words.txt', 0)",
        ["none", "words.txt"],
        "",
        "import posix",
    ),
    "a path with dots": Case("posix", "os.path.exists('notes/../words.txt')", ["words.txt"]),
    "a look by the host": Case(
        "posix",
        "looks.looks()",
        [],
        "",
        "import looks",
    ),
    "C after a look": Case(
        "_ctypes", "os.lstat('led'), c.access(b'words.txt', 0)", ["led", "words.txt"], "", C
    ),
    "C after a chmod": Case(
        "_ctypes",
        "os.chmod('notes', 0o755), c.access(b'words.txt', 0)",
        ["notes", "words.txt"],
        "",
        C,
    ),
    "C in an opener": Case(
        "_ctypes",
        "open('none', opener=lambda p, f: c.open(b'words.txt', 0)).read()",
        ["none", "words.txt"],
        "",
        C,
    ),
    "a look by C in an opener": Case(
        "_ctypes",
        "open('none', opener=lambda p, f: c.access(b'led', 0) * 0 + os.open('words.txt', 0)).read()",
        ["none", "led", "nowhere", "words.txt"],
        "",
        C,
    ),
    "ctypes, access": Case("_ctypes", "c.access(b'words.txt', 0)", ["words.txt"], "", C),
    "ctypes, access of nothing": Case("_ctypes", "c.access(b'none', 0)", ["none"], "", C),
    "ctypes, lstat": Case(
        "_ctypes", "c.lstat(b'led', ctypes.create_string_buffer(256))", ["led"], "", C
    ),
    "ctypes, readlink": Case(
        "_ctypes", "c.readlink(b'led', ctypes.create_string_buffer(9), 9)", ["led"], "", C
    ),
    "ctypes, realpath": Case(
        "_ctypes",
        "c.realpath(b'words.txt', ctypes.create_string_buffer(4096))",
        ["words.txt"],
        "",
        C,
    ),
    "ctypes, open": Case("_ctypes", "c.close(c.open(b'words.txt', 0))", ["words.txt"], "", C),
    "ctypes, open of nothing": Case("_ctypes", "c.open(b'none', 0)", ["none"], "", C),
    "ctypes, opendir": Case("_ctypes", "c.opendir(b'notes')", ["notes"], "", C),
    "ctypes, a library that is not there": Case(
        "_ctypes", "tried(lambda: ctypes.CDLL('./none.so'))", ["none.so"], "", C
    ),
    "sqlite": Case(
        "_sqlite3",
        "sqlite3.connect('big.db').execute('select a from t').fetchall()",
        ["big.db", "big.db-wal"],
        WAL,
        "import sqlite3",
        ("big.db-journal",),
    ),
    "sqlite, only to read": Case(
        "_sqlite3",
        "sqlite3.connect('file:big.db?mode=ro', uri=True).execute('select a from t').fetchall()",
        ["big.db", "big.db-wal"],
        WAL,
        "import sqlite3",
        ("big.db-journal",),
    ),
    "sqlite, nothing there": Case(
        "_sqlite3",
        "tried(lambda: sqlite3.connect('file:none.db?mode=ro', uri=True))",
        ["none.db"],
        "",
        "import sqlite3",
    ),
    "sqlite, beside another": Case(
        "_sqlite3",
        "d.execute('attach ? as b', ('big.db',)), d.execute('select a from b.t').fetchall()",
        ["big.db", "big.db-wal"],
        WAL,
        "import sqlite3; d = sqlite3.connect(':memory:')",
        ("big.db-journal",),
    ),
    "ssl, whom it trusts": Case(
        "_ssl",
        "ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations('cert.pem')",
        ["cert.pem"],
        CERTIFICATE,
        "import ssl",
    ),
    "ssl, nothing there": Case(
        "_ssl",
        "tried(lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations('none.pem'))",
        ["none.pem"],
        "",
        "import ssl",
    ),
    "ssl, who it is": Case(
        "_ssl",
        "ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain('cert.pem', 'key.pem')",
        ["cert.pem", "key.pem"],
        CERTIFICATE,
        "import ssl",
    ),
    "ssl, by a variable": Case(
        "_ssl",
        "ssl.create_default_context()",
        ["cert.pem"],
        CERTIFICATE,
        "import ssl; os.environ['SSL_CERT_FILE'] = os.path.abspath('cert.pem')",
    ),
    "zoneinfo": Case(
        "_zoneinfo",
        "zoneinfo.ZoneInfo.no_cache('A/B')",
        ["zones/A/B"],
        f"os.makedirs('zones/A'); shutil.copy('{ZONE}', 'zones/A/B')",
        "import zoneinfo; zoneinfo.reset_tzpath([os.path.abspath('zones')])",
    ),
    "time.tzset": Case(
        "time",
        "time.tzset()",
        ["zone"],
        f"shutil.copy('{ZONE}', 'zone')",
        "import time; os.environ['TZ'] = ':' + os.path.abspath('zone')",
    ),
    "time.localtime": Case(
        "time",
        "time.localtime()",
        ["zones/A"],
        f"os.mkdir('zones'); shutil.copy('{ZONE}', 'zones/A')",
        "import time; os.environ.update(TZ='A', TZDIR=os.path.abspath('zones'))",
    ),
    "datetime": Case(
        "_datetime",
        "datetime.datetime.now().astimezone()",
        ["zone"],
        f"shutil.copy('{ZONE}', 'zone')",
        "import datetime; os.environ['TZ'] = os.path.abspath('zone')",
    ),
    "readline, what was typed": Case(
        "readline",
        "tried(lambda: readline.read_history_file('words.txt'))",
        ["words.txt"],
        "",
        "import readline",
    ),
    "readline, nothing there": Case(
        "readline",
        "tried(lambda: readline.read_history_file('none'))",
        ["none"],
        "",
        "import readline",
    ),
    "readline, its settings": Case(
        "readline",
        "tried(lambda: readline.read_init_file('words.txt'))",
        ["words.txt"],
        "",
        "import readline",
    ),
    "curses": Case(
        "_curses",
        "tried(lambda: curses.setupterm('own-term', 1))",
        ["terms"],
        "os.mkdir('terms')",
        "import curses; os.environ['TERMINFO'] = os.path.abspath('terms')",
        ("terms/o/own-term", "terms/6f/own-term"),
    ),
    "tkinter, a script of Tcl": Case(
        "_tkinter",
        "tried(lambda: tkinter.Tcl().evalfile('words.txt'))",
        ["tcl/init.tcl", "words.txt"],
        "os.mkdir('tcl'); open('tcl/init.tcl', 'w').close()",
        "import tkinter; os.environ['TCL_LIBRARY'] = os.path.abspath('tcl')",
        ("tcl",),
    ),
    "dbm": Case(
        "_dbm",
        "_dbm.open('data', 'r').close()",
        ["data.db"],
        "import _dbm; _dbm.open('data', 'c').close()",
        "import _dbm",
        ("DB_CONFIG",),
    ),
    "a started program": Case(
        "_posixsubprocess",
        "subprocess.run(['cat', 'words.txt'], capture_output=True)",
        ["words.txt"],
        "",
        "import subprocess",
    ),
    "uuid": Case("_uuid", "uuid.uuid1()", [], "", "import uuid"),
}
# What a call of Python announced, or while one is made: other code asks then, and raises no event.
MARK = """
import ctypes, posix, signal, sys
c, found = ctypes.CDLL(None), {}
def finds():
    for name in ("open", "access", "opendir", "unlink", "rename"): found[name] = getattr(c, name)
def by_c(name, *given): return found[name](*given)
def looks(): posix.access("words.txt", 0)
def opens(): return by_c("open", b"words.txt", 0)
class At:
    def __init__(self, then): self.then = then
    def __fspath__(self): self.then(); return "notes/one.txt"
class Yes:
    def __init__(self, then): self.then = then
    def __bool__(self): self.then(); return True
def hears(event, then):
    done = []
    def hook(name, given):
        if name == event and found and not done: done.append(1); then()
    sys.addaudithook(hook)
def refuses(): raise PermissionError
def signals(): signal.raise_signal(signal.SIGUSR1)
"""
ONE = ["notes/one.txt", "words.txt"]
AFTER = {
    "no mark": Case("_ctypes", "opens()", ["words.txt"]),
    "an open of a number": Case("_ctypes", "open(os.pipe()[0]), opens()", ["words.txt"]),
    "ssl, after an open of a number": Case(
        "_ssl",
        "open(os.pipe()[0]), ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations('cert.pem')",
        ["cert.pem"],
        CERTIFICATE,
        "import ssl",
    ),
    "a list of a number": Case(
        "_ctypes", "os.listdir(os.open('.', 0)), by_c('opendir', b'notes')", [".", "notes"]
    ),
    "a chmod of a number": Case(
        "_ctypes", "os.chmod(os.open('.', 0), 0o755), looks()", ["words.txt"]
    ),
    "an opener": Case(
        "_ctypes", "open('none', opener=lambda path, flags: opens()).read()", ["none", "words.txt"]
    ),
    "an opener that writes what is read": Case(
        "_ctypes",
        "open('words.txt', opener=lambda p, f: (by_c('open', b'words.txt', 0o1001), os.open(p, f))[1])",
        ["words.txt", "words.txt is written"],
    ),
    "a refused open": Case(
        "_ctypes",
        "tried(lambda: open('none')), opens()",
        ["none", "words.txt"],
        "",
        "hears('open', refuses)",
    ),
    "a refused removal": Case(
        "_ctypes",
        "tried(lambda: os.unlink('none')), by_c('unlink', b'words.txt')",
        ["none", "words.txt is written"],
        "",
        "hears('os.remove', refuses)",
    ),
    "a refused removal elsewhere": Case(
        "_ctypes",
        "tried(lambda: os.unlink('words.txt', dir_fd=os.open('notes', 0))), by_c('unlink', b'words.txt')",
        ["notes", "notes/words.txt", "words.txt is written"],
        "",
        "hears('os.remove', refuses)",
    ),
    "a refused rename": Case(
        "_ctypes",
        "tried(lambda: os.rename('none', 'a')), by_c('rename', b'words.txt', b'a')",
        ["none", "words.txt", "words.txt is written"],
        "",
        "hears('os.rename', refuses)",
    ),
    "a refused open, and paths that nobody can read": Case(
        "_ctypes",
        "tried(lambda: open('none', 'w')), "
        "[by_c('open', ctypes.c_void_p(8), how) for how in (0, 0o101)]",
        [],
        "",
        "hears('open', refuses)",
    ),
    "a refused rename, and paths that nobody can read": Case(
        "_ctypes",
        "tried(lambda: os.rename('none', 'a')), by_c('rename', *[ctypes.c_void_p(8)] * 2), "
        "by_c('unlink', ctypes.c_void_p(8))",
        ["none"],
        "",
        "hears('os.rename', refuses)",
    ),
    "a refused list": Case(
        "_ctypes",
        "tried(lambda: os.listdir('.')), by_c('opendir', b'notes')",
        [".", "notes"],
        "",
        "hears('os.listdir', refuses)",
    ),
    "a refused chmod": Case(
        "_ctypes",
        "tried(lambda: os.chmod('notes', 0o755)), looks()",
        ["notes", "words.txt"],
        "",
        "hears('os.chmod', refuses)",
    ),
    "the path of a stat": Case("_ctypes", "os.stat(At(looks))", ONE),
    "the path of a question": Case("_ctypes", "os.path.exists(At(looks))", ONE),
    "the path of a readlink": Case("_ctypes", "tried(lambda: os.readlink(At(looks)))", ONE),
    "the path of an open": Case("_ctypes", "open(At(opens))", ONE),
    "a value of a stat that is no path": Case(
        "_ctypes", "os.stat('notes', follow_symlinks=Yes(looks))", ["notes", "words.txt"]
    ),
    "a signal in an open": Case(
        "_ctypes",
        "open('notes/one.txt')",
        ONE,
        "",
        "signal.signal(signal.SIGUSR1, lambda *_: opens()); hears('open', signals)",
    ),
    "a signal in a chmod": Case(
        "_ctypes",
        "os.chmod('notes', 0o755)",
        ["notes", "words.txt"],
        "",
        "signal.signal(signal.SIGUSR1, lambda *_: looks()); hears('os.chmod', signals)",
    ),
}
# In these the C library looks for the files itself, and each says so.
SAID = {
    "a language": Case(
        "_locale",
        "tried(lambda: locale.setlocale(locale.LC_ALL, 'xx_XX.UTF-8'))",
        ["notes"],
        "",
        "import locale; os.environ['LOCPATH'] = os.path.abspath('notes')",
    ),
    "messages": Case(
        "_locale",
        "locale.bindtextdomain('own', os.path.abspath('notes'))",
        ["notes"],
        "",
        "import locale",
    ),
}
OF_THE_SYSTEM = {
    "grp": "/etc/group",
    "pwd": "/etc/passwd",
    "_socket": "/etc/hosts and /etc/services",
    "_posixshmem": "/dev/shm",
    "_multiprocessing": "/dev/shm",
    "syslog": "/dev/log, which it writes",
    "mmap": "/dev/zero, where a system has no other way",
    "select": "/dev/poll, which Linux has not",
    "sys": "the map for `perf`, which it writes",
    "_imp": "the modules that are imported: `test_watch_load.py` and the host",
}
# In the source of these there is no call that opens or looks for a file.
NO_FILE = (
    "_abc _ast _asyncio _bisect _blake2 _bz2 _codecs _codecs_cn _codecs_hk _codecs_iso2022 "
    "_codecs_jp _codecs_kr _codecs_tw _collections _contextvars _csv _curses_panel _decimal "
    "_elementtree _functools _hashlib _heapq _interpchannels _interpqueues _interpreters _json "
    "_lsprof _lzma _md5 _multibytecodec _opcode _operator _pickle _queue _random _sha1 _sha2 "
    "_sha3 _signal _sre _stat _statistics _string _struct _suggestions _symtable _sysconfig "
    "_ctypes_test _testbuffer _testexternalinspection _testimportmultiple _testinternalcapi "
    "_testmultiphase _testsinglephase _thread _tokenize _tracemalloc _typing _warnings _weakref _xxtestfuzz "
    "_zoneinfo array atexit binascii builtins cmath errno faulthandler fcntl gc itertools marshal "
    "math pyexpat resource termios unicodedata xxsubtype zlib "
).split()
# Functions of the C library with a path, or a name, that the library does not stand in for.
WITHOUT_A_FILE = {
    **dict.fromkeys(
        ("__fxstat", "__fxstat64", "fdopen", "fgetxattr", "fremovexattr", "fsetxattr"),
        "an open file",
    ),
    **dict.fromkeys(("getenv", "setenv", "unsetenv"), "a variable"),
    **dict.fromkeys(
        ("getpwnam", "getpwnam_r", "getgrnam_r", "getservbyname", "getprotobyname"), "/etc"
    ),
    **dict.fromkeys(("getaddrinfo", "gethostbyname", "gethostbyname_r"), "/etc and the network"),
    **dict.fromkeys(("shm_open", "shm_unlink", "sem_open", "sem_unlink"), "/dev/shm"),
    **dict.fromkeys(
        ("textdomain", "dcgettext", "bind_textdomain_codeset"), "said by `bindtextdomain`"
    ),
    **{"chroot": "only for root", "sethostname": "only for root"},
    **{"gethostname": "the kernel's name", "getlogin_r": "/run/utmp and /etc"},
}
HOST = """
import os

def looks():
    for entry in os.scandir("."):
        entry.is_dir(), entry.is_file(), entry.is_symlink()
        entry.stat(follow_symlinks=False)
    os.chmod("notes", 0o755)
"""
STAGE = """
import json, os, pathlib, sys
import incremental_watch as watch

def tried(work):
    try:
        return work()
    except Exception as error:
        return error

root = pathlib.Path.cwd()
watch.install([sys.argv[1], str(root.parent / "host")], library=sys.argv[2])
sys.path[:0] = [str(root), str(root.parent / "host")]
import lib
watch.begin(str(root), str(root.parent / "scratch"))
lib.stage(tried)
os.write(1, json.dumps(watch.finish_stage()).encode())
"""


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    made = tmp_path / "project"
    made.mkdir()
    return made


def record_of(case: Case, root: pathlib.Path, library: str) -> watch.Record:
    pytest.importorskip(case.module)
    if case.before is CERTIFICATE and shutil.which("openssl") is None:
        pytest.skip("no openssl that makes a certificate")
    (root / "notes").mkdir()
    (root / "notes/one.txt").write_text("1")
    (root / "words.txt").write_text("a\n")
    (root / "led").symlink_to("nowhere")
    text = f"import os, shutil\n{case.imports}\ndef stage(tried):\n    return ({case.line})\n"
    (root / "lib.py").write_text(text)
    given = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
    given |= {"TMPDIR": str(root.parent), "TERM": "dumb", "LANG": "C.UTF-8"}
    given |= {"PYTHONPATH": str(CRATE), "PYTHONDONTWRITEBYTECODE": "1"}
    (root.parent / "host").mkdir()
    (root.parent / "host/looks.py").write_text(HOST)
    if case.before:
        script = f"import os, shutil\n{case.before}"
        subprocess.run([sys.executable, "-c", script], cwd=root, env=given, check=True)
    done = subprocess.run(
        [sys.executable, "-c", STAGE, str(CRATE), library],
        cwd=root,
        env=given,
        capture_output=True,
        text=True,
    )
    assert not done.returncode, done.stderr
    return json.loads(done.stdout)


def names_in(record: watch.Record) -> set[str]:
    found = {*record["files"], *record["links"], *record["dirs"], *record["left"]}
    found |= {f"{name} is written" for name in record["own_changed"] if name == "words.txt"}
    return {name for name in found if not name.startswith("/")}


@pytest.mark.parametrize("name", CASES)
def test_what_python_s_own_c_code_asks_is_in_the_record(
    name: str, root: pathlib.Path, library: str
) -> None:
    case = CASES[name]
    record = record_of(case, root, library)
    assert names_in(record) - {*case.also} == {*case.asks}
    assert record["missed"] == []
    assert record["unheard"] == []


@pytest.mark.parametrize("name", AFTER)
def test_what_other_code_asks_after_a_call_that_python_announced_is_in_the_record(
    name: str, root: pathlib.Path, library: str
) -> None:
    """Though it lies in the interpreter, and the call that was announced was never made, or not yet."""
    case = AFTER[name]
    case = case._replace(imports=f"{MARK}{case.imports}", line=f"finds(), {case.line}")
    record = record_of(case, root, library)
    assert names_in(record) == {*case.asks}
    assert (record["missed"], record["unheard"]) == ([], [])


@pytest.mark.parametrize("function", ["listdir", "scandir"])
def test_a_list_of_a_name_that_is_no_text_hides_no_later_list(
    function: str, root: pathlib.Path, library: str
) -> None:
    """The library can't read such a name, and a list by the number of a directory has none either.
    A hook refuses the first list, so nothing is asked for it."""
    lists = f"lambda lists, at: (tried(lambda: os.{function}('no\\udcff')), lists(at))"
    line = f"finds(), hears('os.{function}', refuses), ({lists})(c.fdopendir, os.open('notes', 0))"
    record = record_of(Case("_ctypes", line, [], "", MARK), root, library)
    assert "notes" in record["dirs"]


@pytest.mark.parametrize("name", SAID)
def test_where_the_c_library_looks_for_a_file_itself_the_record_says_so(
    name: str, root: pathlib.Path, library: str
) -> None:
    record = record_of(SAID[name], root, library)
    assert [str(root / "notes") in text for text in record["unheard"]] == [True]


def test_each_module_in_the_interpreter_has_a_case_or_a_reason() -> None:
    known = {*NO_FILE, *OF_THE_SYSTEM, *(case.module for case in (*CASES.values(), *SAID.values()))}
    assert set(sys.builtin_module_names) - known == set()


HEADERS = (
    "stdio stdlib unistd fcntl dirent sys/stat sys/statfs sys/statvfs sys/xattr sys/mman semaphore ftw"
    " fts glob utime sys/time sys/inotify libintl locale time dlfcn spawn wordexp mntent pwd grp netdb"
    " sys/mount mqueue sys/fanotify nl_types iconv"
).split()
A_PATH = re.compile(
    r"char \*\s*(?:__restrict )?\s*_*(?:file|path|filename|fn|name|dir|dirname|from|to|old|new|oldname"
    r"|newname|pathname|template|fname|pattern|domainname|locale)\b"
)


@pytest.mark.skipif(not (shutil.which("cc") and shutil.which("nm")), reason="no cc and nm")
def test_the_library_stands_in_for_each_function_with_a_path_that_the_interpreter_calls() -> None:
    text = "#define _GNU_SOURCE 1\n"
    text += "".join(f"#if __has_include(<{h}.h>)\n#include <{h}.h>\n#endif\n" for h in HEADERS)
    words = ["cc", "-E", "-P", "-x", "c", "-"]
    heads = subprocess.run(words, input=text, capture_output=True, text=True, check=True).stdout
    told = re.findall(
        r"extern[^;{}()]*?\b(\w+)\s*\(((?:[^()]|\([^()]*\))*)\)[^;]*;", " ".join(heads.split())
    )
    with_a_path = {name for name, given in told if A_PATH.search(given)}
    assert {"open", "stat", "dlopen", "setmntent"} <= with_a_path
    program = pathlib.Path(sys.executable).resolve()
    libraries = {pathlib.Path(sys.base_prefix, "lib", name) for name in ("libpython3.so",)}
    called = set[str]()
    for file in (program, *filter(pathlib.Path.exists, libraries)):
        symbols = subprocess.run(
            ["nm", "-D", "--undefined-only", file], capture_output=True, text=True
        )
        called |= {line.split()[-1].partition("@")[0] for line in symbols.stdout.splitlines()}
    assert {"getenv", "dlopen"} <= called
    source = (CRATE / "watch/watch.c").read_text()
    stands_in = {*re.findall(r"STAND\((\w+)\)", source), "dlsym"}
    old = {name for name in called if re.match(r"__\w*(?:stat|open|link|realpath)", name)}
    assert ((called & with_a_path) | old) - stands_in - WITHOUT_A_FILE.keys() == set()


def test_a_library_that_cannot_be_loaded_is_said_of_each_stage(
    root: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    broken = tmp_path / "broken.so"
    broken.write_text("no library")
    record = record_of(CASES["ctypes, access"], root, str(broken))
    assert names_in(record) == set()
    assert [str(broken) in text for text in record["unheard"]] == [True]


def test_a_python_whose_calls_cannot_be_led_to_the_library_says_so(
    root: pathlib.Path, library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = _library.loaded(library)
    monkeypatch.setattr(held, "_is_connected", False)
    monkeypatch.setattr(held, "_looks", lambda: 7)
    scratch = root.parent / "scratch"
    with pytest.raises(OSError, match=_library.NOT_CONNECTED):
        held.begin(str(scratch), _places_of(root))
    assert list(scratch.iterdir()) == []


LOADED = {
    "ctypes, of the process": "os.close(ctypes.CDLL(None).open(b'words.txt', 0))",
    "ctypes, of the C library": "os.close(ctypes.CDLL('libc.so.6').open(b'words.txt', 0))",
    "ctypes, a library of one's own": "ctypes.CDLL('./mine.so').reads(b'words.txt')",
    "one that was there before": "earlier.reads(b'words.txt')",
}
MINE = """
import pathlib, subprocess
pathlib.Path("mine.c").write_text('''
#include <fcntl.h>
#include <unistd.h>
void reads(const char *name) { close(open(name, O_RDONLY)); }
''')
subprocess.run(["cc", "-shared", "-fPIC", "-o", "mine.so", "mine.c"], check=True)
subprocess.run(["cp", "mine.so", "earlier.so"], check=True)
"""


@pytest.mark.parametrize("way", LOADED)
def test_a_file_that_a_loaded_library_reads_is_in_the_record(
    way: str, root: pathlib.Path, library: str
) -> None:
    imports = "import ctypes; earlier = ctypes.CDLL('./earlier.so')"
    record = record_of(Case("ctypes", LOADED[way], [], MINE, imports), root, library)
    assert "words.txt" in record["files"]
    assert record["unheard"] == []


@pytest.mark.parametrize("hears", [True, False])
def test_where_a_function_that_is_asked_for_by_its_name_is_not_heard_each_stage_says_so(
    hears: bool, root: pathlib.Path, library: str
) -> None:
    says = "from incremental_watch import _library; _library.Library._is_ours = property(lambda self: lambda function: 0, lambda *_: None)"
    record = record_of(Case("ctypes", "1", [], imports="" if hears else says), root, library)
    assert record["unheard"] == ([] if hears else [_library.BY_NAME])


def _places_of(root: pathlib.Path) -> object:
    from incremental_watch import _places

    return _places.places(str(root))
