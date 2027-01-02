"""Which variables a started program can take, as far as the text shows it that it runs.

A shell, `make` and others take all variables at their start, and nobody hears which of them they
use. But the command or the script that a stage gives them, and each file of code that one of them
reads, names most of these.
"""

from __future__ import annotations

import functools
import os
import posix
import re
import stat
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

from incremental_watch._places import on_path, stat_of

# In bytes. Nobody looks through a longer text.
LONGEST = 1 << 20
_SHELLS = {b"sh", b"bash", b"dash", b"zsh", b"ksh"}
_PYTHON = re.compile(rb"python[\d.]*t?")
_WORD = re.compile(rb"[A-Za-z_]\w*")
# How a text asks for a variable. A word alone does not: `trap stop TERM`, `PATH = "data"`.
# `$NAME`, `${NAME:-1}`, and `$(NAME)` of `make`
_IN_SHELL = re.compile(rb"\$[{(]*[#!]?([A-Za-z_]\w*)")
# What can come after `env`, in any case: `environ["NAME"]`, `getenv("NAME")`, `env.get("NAME")`,
# `process.env.NAME`, `$ENV{NAME}`
_ENV = re.compile(rb"env")
_AFTER_ENV = re.compile(
    rb"\w*\s*(?:\??\.|::|(?:\?\.)?[\[({]\s*[bru]{0,2}[\"'`]?)([A-Za-z_]\w*)"
    rb"(?:\s*[\[({]\s*[bru]{0,2}[\"'`]?([A-Za-z_]\w*))?"
)
# After `KEY`, which somebody asks for by `environ[KEY]`: `KEY = "NAME"`
_CONSTANT = rb"[ \t]*(?::[^=\n]*)?=[ \t]*[bru]{0,2}[\"'`](\w+)[\"'`]"
# Others, each with what a text has to have for it: to look for that alone is faster
_OTHERS = (
    (b"environ", re.compile(rb"[\"'](\w+)[\"']\s*(?:not\s+)?in\s+(?:\w+\.)*environ")),
    (b"envvar", re.compile(rb"envvar\s*=\s*[\"'](\w+)[\"']")),
    (b"printenv", re.compile(rb"printenv\s+([A-Za-z_]\w*)")),
    (b" -v ", re.compile(rb"(?:\[|test) -v\s+([A-Za-z_]\w*)")),
    (b"ENVIRON", re.compile(rb"[\"'](\w+)[\"']\s+in\s+ENVIRON")),
    (b"ifdef ", re.compile(rb"ifdef\s+([A-Za-z_]\w*)")),
    (b"ifndef ", re.compile(rb"ifndef\s+([A-Za-z_]\w*)")),
)
# `$((1 + NAME))`, and `{ NAME } = process.env`: each word in it. Neither is Python.
_SEVERAL = (
    (b"((", re.compile(rb"\(\((.*?)\)\)")),
    (b".env", re.compile(rb"\{([^{}]*)\}\s*=\s*\w+\.env\b")),
)
# What a file is called that a program reads to run it
_ENDS = frozenset(
    "awk bash cjs cts env jl js jsx ksh lua mjs mk mts php pl pm py r R rb sh tcl ts tsx zsh".split()
)
_CALLED = {"GNUmakefile", "Makefile", "makefile", "package.json"}
_FROM_INPUT = "it came from the program's input"
_known_as_no_script: set[tuple[str, int, int]] = set()


class Text(NamedTuple):
    names: set[str]
    file: str | None
    """Where the text was read, as a whole path."""
    missed: str | None
    """Why nobody looked through it."""


_NOTHING = Text(set(), None, None)


class _Unread(Exception):
    pass


def look(program: str, words: Sequence[str], folder: str) -> Text:
    """`words` are those of the command, the program's own name first."""
    file = None
    kind = os.fsencode(os.path.basename(program))
    is_python = _PYTHON.fullmatch(kind) is not None
    try:
        if kind in _SHELLS:
            text, file = _of_shell(words[1:])
        elif is_python:
            text, file = _of_python(words[1:])
        else:
            text, file = None, program if "/" in program else on_path(program)
            if file is None:
                return _NOTHING
            file = os.path.join(folder, file)
            text = _read(file, is_script=True)
            if text is None:
                return Text(_that_count(_names(_in_words(words), is_python=False)), None, None)
        if text is None:
            if file is None:
                return _NOTHING
            file = os.path.join(folder, file)
            text = _read(file)
    except _Unread as error:
        return Text(set(), file, str(error))
    except FileNotFoundError:
        return Text(set(), file, None)
    except OSError as error:
        return Text(set(), None, error.strerror)
    return Text(_that_count(_names(text or b"", is_python=is_python)), file, None)


def look_at_files(paths: Iterable[str], started: Container[str]) -> Iterator[Text]:
    """Of files that a program read: the names in each that is code, as it is called or as its first
    line says. `started` are the programs that were started."""
    is_open_here = functools.cache(_open_here)  # the same ones for all of them
    for path in paths:
        name = path.rpartition("/")[2]
        _, dot, end = name.rpartition(".")
        is_code = name in _CALLED or (dot != "" and end in _ENDS)
        if not (is_code or dot == "" or path in started):
            continue
        try:
            at = stat_of(path)
            key = path, at.st_mtime_ns, at.st_size, at.st_ino
            if (names := _names_at.get(key)) is None:
                text = _read(path, is_script=not is_code, is_open_here=is_open_here)
                if len(_names_at) >= _MOST_FILES:
                    _names_at.clear()
                names = _names_at[key] = _names(text or b"", is_python=end == "py")
        except _Unread as error:
            if is_code:
                yield Text(set(), path, str(error))
        except OSError:
            continue
        else:
            yield Text(_that_count(names), path, None)


_MOST_FILES = 10_000
_names_at: dict[tuple[str, int, int, int], set[bytes]] = {}


def _names(text: bytes, *, is_python: bool) -> set[bytes]:
    found = {*_IN_SHELL.findall(text)}
    by_env = set[bytes]()
    for at in _ENV.finditer(text.lower()):
        if (asked := _AFTER_ENV.match(text, at.end())) is not None:
            by_env.update(filter(None, asked.groups()))
    found.update(by_env, *(re.findall(name + _CONSTANT, text) for name in by_env))
    for needs, form in _OTHERS:
        if needs in text:
            found.update(form.findall(text))
    for needs, form in () if is_python else _SEVERAL:
        if needs in text:
            found.update(name for part in form.findall(text) for name in _WORD.findall(part))
    return found


def _that_count(names: set[bytes]) -> set[str]:
    """Those that are set, and of the others those with a capital: a script has many names of its own
    in small letters, and each that is kept costs a question in each run."""
    here: dict[bytes, bytes] = getattr(os.environ, "_data", {})
    return {os.fsdecode(name) for name in names if name in here or name != name.lower()}


def given_otherwise(given: Mapping[Any, Any] | None) -> set[str]:
    """The variables that a program gets with another value than this process has, or does not get,
    where `given` are its own. Nobody knows that of a mapping that can be one of the project, whose
    code would run."""
    if type(given) is not dict:
        return set()
    here: dict[bytes, bytes] = getattr(os.environ, "_data", {})
    handed = dict[bytes, bytes | None]()
    for name, value in given.items():
        if isinstance(name, str | bytes):
            key = os.fsencode(name)
            handed[key] = os.fsencode(value) if isinstance(value, str | bytes) else here.get(key)
    names = handed.keys() | here.keys()
    return {os.fsdecode(name) for name in names if handed.get(name) != here.get(name)}


def _in_words(words: Sequence[str]) -> bytes:
    """Of a program that is no script, whose words can hold one: `awk 'BEGIN {print ENVIRON["X"]}'`.
    Only where a shell is among them, as in `timeout 5 sh -c TEXT`, does `$X` ask for a variable."""
    text = [os.fsencode(word) for word in words]
    whole = b"\n".join(text)
    has_shell = any(word.rpartition(b"/")[2] in _SHELLS for word in text)
    return whole if has_shell else whole.replace(b"$", b" ")


def _of_shell(words: Sequence[str]) -> tuple[bytes | None, str | None]:
    at, is_text = 0, False
    while at < len(words) and len(words[at]) > 1 and words[at][0] in "-+":
        word = words[at]
        at += 1
        if word == "--":
            break
        if word.startswith("--"):
            at += word in {"--rcfile", "--init-file"}
            continue
        is_text |= word[0] == "-" and "c" in word
        at += word[-1] in "oO"
    if at >= len(words) or words[at] == "-":
        raise _Unread(_FROM_INPUT)
    return (os.fsencode(words[at]), None) if is_text else (None, words[at])


def _of_python(words: Sequence[str]) -> tuple[bytes | None, str | None]:
    at = 0
    while at < len(words) and len(words[at]) > 1 and words[at][0] == "-":
        word = words[at]
        at += 1
        if word.startswith("--"):
            at += word == "--check-hash-based-pycs"
            continue
        for end, letter in enumerate(word[1:], 2):
            if letter == "c":
                return os.fsencode(word[end:] or words[at]), None
            if letter == "m":
                return None, None
            if letter in "hV?":
                return b"", None
            if letter in "WX":
                at += end == len(word)
                break
    if at >= len(words) or words[at] == "-":
        raise _Unread(_FROM_INPUT)
    return None, words[at]


def _read(
    path: str,
    *,
    is_script: bool = False,
    is_open_here: Callable[[], set[tuple[int, int]]] | None = None,
) -> bytes | None:
    """The text of the file, or None for a program that is no script."""
    found = stat_of(path)
    key = path, found.st_mtime_ns, found.st_size
    if is_script and key in _known_as_no_script:
        return None
    if not stat.S_ISREG(found.st_mode):
        raise _Unread("it is no file")
    if (found.st_dev, found.st_ino) in (is_open_here or _open_here)():
        raise _Unread("this process has the file open, and would lose its locks on it")
    file = posix.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        if is_script and posix.read(file, 2) != b"#!":
            _known_as_no_script.add(key)
            return None
        if found.st_size > LONGEST:
            raise _Unread(f"it has more than {LONGEST} bytes")
        text = posix.pread(file, LONGEST + 1, 0)
    finally:
        posix.close(file)
    if b"\0" in text:
        raise _Unread("it is no text")
    return text


def _open_here() -> set[tuple[int, int]]:
    """What this process has open. It loses its locks on a file as soon as it closes that file
    anywhere."""
    found = set[tuple[int, int]]()
    for name in posix.listdir("/proc/self/fd"):
        try:
            at = posix.fstat(int(name))
        except OSError:
            continue
        found.add((at.st_dev, at.st_ino))
    return found
