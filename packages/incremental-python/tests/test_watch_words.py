"""In which ways a stage used things, as its record says it for a later build of the package."""

from __future__ import annotations

import http.server
import os
import pathlib
import subprocess
import sys
import threading
import zipfile

import pytest

import incremental_watch as watch
from incremental_watch import _abilities, _library, _stage, _ways
from tests.test_watch_programs import OWN_CALLS, compiled, do, root  # noqa: F401

# A stage that does it. The one that reads a file and nothing else has none of these words.
STAGES = {
    "all-variables": "import os; dict(os.environ)",
    "appends": "open('log.txt', 'a').write('x')",
    "attributes": "import os\ntry: os.getxattr('words.txt', 'user.note')\nexcept OSError: pass",
    "attributes, in a process that it forked": """
        import os
        if not (child := os.fork()):
            try: os.getxattr('words.txt', 'user.note')
            except OSError: pass
            os._exit(0)
        os.waitpid(child, 0)
    """,
    "changes": "open('made.txt', 'w').write('x')",
    "failed-now": """
        import resource
        had = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (3, had[1]))
        try: open('words.txt')
        except OSError: pass
        finally: resource.setrlimit(resource.RLIMIT_NOFILE, had)
    """,
    "forked": "import os\nif not (child := os.fork()): os._exit(0)\nos.waitpid(child, 0)",
    "imports": "import colorsys",
    "session-variable": "import os; os.environ.get('PWD')",
    "program:sh": "import subprocess; subprocess.run(['sh', '-c', ':'])",
    "program:cat": "import subprocess; subprocess.run(['sh', '-c', 'cat words.txt; :'])",
    "program:python": "import subprocess, sys; subprocess.run([sys.executable, '-c', ''])",
    "program:other": """
        import os, subprocess
        open('secret', 'w').write('#!/bin/sh\\n:\\n')
        os.chmod('secret', 0o755)
        subprocess.run(['./secret'])
    """,
    "program-left": "import subprocess; subprocess.Popen(['sleep', '5'])",
    "socket": """
        import socket
        with socket.socket(socket.AF_UNIX) as one:
            try: one.connect('service.sock')
            except OSError: pass
    """,
    "thread-left": "import threading, time; threading.Thread(target=time.sleep, args=(2,)).start()",
    "thread-left, which Python has no name for": """
        import _thread, time
        _thread.start_new_thread(lambda: time.sleep(2), ())
    """,
    "c-thread-left": """
        import ctypes
        c = ctypes.CDLL(None)
        c.pthread_create(ctypes.byref(ctypes.c_ulong()), None, c.pause, None)
    """,
    "archive-on-path": "import sys; sys.path.insert(0, 'code.zip'); import inside",
    "c:sqlite3": "import sqlite3",
    "c:c": "import ctypes; ctypes.CDLL('libc.so.6')",
    "c:other": "import ctypes; ctypes.CDLL('./libsecret.so')",
}
READS = "open('words.txt').read()"


def words_of(record: watch.Record) -> set[str]:
    said = record["ways"]
    assert said.startswith(" ") and said.endswith(" ") and "  " not in said
    words = said.split()
    assert words == sorted(words) and all(map(_ways.is_word, words))
    return set(words)


@pytest.fixture
def filled(root: pathlib.Path) -> pathlib.Path:  # noqa: F811
    with zipfile.ZipFile(root / "code.zip", "w") as archive:
        archive.writestr("inside.py", "")
    made = compiled(root.parent, "int secret(void) { return 1; }", "-shared", "-fPIC")
    os.rename(made, root / "libsecret.so")
    return root


@pytest.mark.parametrize("what", STAGES)
def test_the_record_has_the_word_for_what_a_stage_does(
    filled: pathlib.Path,
    library: str,
    what: str,
) -> None:
    [without, does], _ = do(filled, library, READS, STAGES[what])
    word = what.partition(",")[0]
    assert word in words_of(does) and word not in words_of(without)
    assert "secret" not in does["ways"]
    assert _ways.UNKNOWN not in words_of(does)


def test_a_program_that_calls_the_kernel_itself_has_its_word(
    root: pathlib.Path,  # noqa: F811
    library: str,
) -> None:
    looks = OWN_CALLS + 'int main(void) { return look("words.txt") < 0; }'
    os.rename(compiled(root.parent, looks, "-static"), root / "static")
    starts = "import subprocess; subprocess.run(['{}'])"
    [heard, unheard], _ = do(root, library, starts.format("true"), starts.format("./static"))
    assert words_of(unheard) & {"program-unheard", "own-calls"}
    assert not words_of(heard) & {"program-unheard", "own-calls"}


def test_a_later_stage_has_the_words_of_what_an_earlier_one_left(
    root: pathlib.Path,  # noqa: F811
    library: str,
) -> None:
    (root / "keeps.py").write_text("text = None\n")
    asks = """
        import subprocess, keeps
        keeps.text = subprocess.run(['cat', 'words.txt'], capture_output=True, text=True).stdout
    """
    gives, before = "import keeps; keeps.text", "import sys; sys.path.insert(0, '')"
    [alone], _ = do(root, library, gives, before=before)
    [_, later], _ = do(root, library, asks, gives, before=before)
    assert "words.txt" in later["files"] and "words.txt" not in alone["files"]
    ways = {"program:cat", "earlier", "after-others"}
    assert ways <= words_of(later) and not ways & words_of(alone)


@pytest.mark.parametrize(
    "starts", ["import colorsys", "import subprocess; subprocess.run(['true'])"]
)
def test_where_no_library_hears_a_stage_of_c_code_or_programs_is_unknown(
    root: pathlib.Path,  # noqa: F811
    library: str,
    starts: str,
) -> None:
    worker = f"""
import os, incremental_watch as watch
watch.install(own=[])
watch.begin(os.getcwd(), os.environ["TMPDIR"])
{starts}
watch.pause()
print(watch.finish_stage()["ways"])
"""
    done = subprocess.run(
        [sys.executable, "-c", worker],
        cwd=root,
        env={"PYTHONPATH": str(pathlib.Path(__file__).parent.parent), "TMPDIR": str(root.parent)}
        | {"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    words = set(done.stdout.split())
    assert "no-library" in words and "library" not in words
    is_unknown = any(word.startswith(("c:", "program:")) for word in words)
    assert (_ways.UNKNOWN in words) is is_unknown
    assert is_unknown or "subprocess" not in starts


def test_what_came_over_the_network_has_its_word(
    root: pathlib.Path,  # noqa: F811
    library: str,
) -> None:
    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    connects = f"import socket; socket.create_connection(('127.0.0.1', {server.server_port}), 5)"
    [without, does], _ = do(root, library, READS, connects)
    assert {"network", "socket"} <= words_of(does) and not {"network", "socket"} & words_of(without)


@pytest.mark.parametrize(("form", "word"), _stage._WAYS.items())
def test_each_text_of_a_record_has_a_word(form: str, word: str) -> None:
    text = form.replace("{}", "/home/me/secret")
    assert _ways.of_texts([text], _stage._WAYS) == {word}
    assert _ways.is_word(word)


def test_a_text_that_nobody_gave_a_word_is_unknown() -> None:
    assert _ways.of_texts(["it did something else"], _stage._WAYS) == {_ways.UNKNOWN}


def test_a_program_that_did_not_start_is_no_unheard_one() -> None:
    text = _library.UNWATCHED.format("tool", _library.NOT_STARTED)
    assert _ways.of_texts([text], _stage._WAYS) == {"program-not-started"}


@pytest.mark.parametrize(
    ("name", "word"),
    [
        *[("/usr/bin/python3.13", "program:python"), ("g++", "program:g++")],
        *[("clang-18", "program:clang"), ("/home/me/secret", "program:other")],
        *[("7", "program:other"), ("", "program:other")],
    ],
)
def test_a_program_has_the_word_of_its_name(name: str, word: str) -> None:
    assert _ways.program(name) == word


@pytest.mark.parametrize(
    ("owner", "word"),
    [
        *[
            ("h5py", "c:h5py"),
            ("h5", "c:other"),
            ("libhdf5.so.310", "c:hdf5"),
            ("libc.so.6", "c:c"),
        ],
        *[("lib_lightgbm.so", "c:lightgbm"), ("libarrow-1.2.so", "c:arrow"), ("secret", "c:other")],
        *[("libsecret.so", "c:other"), ("libxgboost.dylib", "c:xgboost"), ("", "c:other")],
    ],
)
def test_c_code_has_the_word_of_its_package(owner: str, word: str) -> None:
    assert _ways.c_code(owner) == word


def test_no_word_is_found_in_another_one() -> None:
    said = _ways.said(["c:h5py", "secret"])
    assert " c:h5py " in said and " c:h5 " not in said
    assert "secret" not in said and f" {_ways.UNKNOWN} " in said
    assert f" {_ways.FORM} " in said and " python-{}.{} ".format(*sys.version_info) in said
    assert not any(" " in word or not word.isascii() or '"' in word for word in _ways.WORDS)


def test_each_ability_names_words_or_says_that_it_concerns_every_record() -> None:
    for ability in _abilities.ABILITIES:
        concerns = ability["concerns"]
        assert concerns == watch.EVERY_RECORD or (concerns and all(map(_ways.is_word, concerns)))
