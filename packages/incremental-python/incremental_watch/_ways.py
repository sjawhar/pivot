"""In which ways a stage used things, as words of a closed list: for a later build of this package.

A later build can hear something that this one misses. Its ability (`_abilities.py`) names the words
of the stages that this can concern, and each other stage keeps its record. So a word stays the same
for good, and what nobody knows is `unknown`, which concerns each ability: a word too many starts a
stage once that need not, and one too few keeps a wrong result.

A record can go to other people. So no word has anything of the project: a program or a library that
is not on the list is `program:other` or `c:other`.

What a stage left in its process counts for a later one with its words, as `earlier` says there.

Pivot's own worker brings some words into each record, so an ability that names one of these concerns
each stage. An empty stage on Linux has `c:c`, `c:ctypes`, `c:lmdb`, `c:numpy`, `c:other`,
`c:pydantic_core`, `c:ssl`, `c:xxhash`, `c:yaml`, `c-thread-left`, `changes`, `earlier` and `library`
beside those of the system, the machine and Python. The first stage of a worker has `imports` too.

No word tells apart the stages that asked for the size, the time, the rights or the owner of a file,
or for the free space of a disk: an ability for one of these concerns each stage that looks at a
file, so each record.
"""

from __future__ import annotations

import functools
import os
import re
import sys
from collections.abc import Iterable, Mapping

FORM = "words-1"
"""This list. An ability for which it has no word names this one, and so each record that has it."""
UNKNOWN = "unknown"
"""Notes were lost, the watch itself failed, or C code or a program was at work and no library heard
it. Each ability concerns such a stage, and need not say so."""

# C code that the process has when the stage is over, whether the stage called it or not: what this
# opens, no word says. By the name of its package, or of the shared library without `lib`.
_C_CODE = frozenset(
    {
        *(
            "PIL",
            "Bio",
            "_cffi_backend",
            "_polars_runtime_32",
            "arrow",
            "av",
            "bcrypt",
            "blosc2",
            "bson",
            "c",
            "catboost",
        ),
        *("cryptography", "ctypes", "cupy", "curses", "cv2", "dbm", "duckdb", "faiss", "fiona"),
        *("fitz", "gdal", "google", "greenlet", "grpc", "h5py", "hdf5", "igraph", "jaxlib"),
        *("lightgbm", "llvmlite", "lmdb", "lxml", "lz4", "markupsafe", "matplotlib", "msgpack"),
        *("netCDF4", "numba", "numcodecs", "numexpr", "numpy", "onnxruntime", "orjson", "osgeo"),
        *("pandas", "polars", "psycopg", "psycopg2", "pyarrow", "pydantic_core", "pyogrio"),
        *("pyproj", "pysam", "rasterio", "readline", "regex", "rocksdb", "scipy", "sentencepiece"),
        *("shapely", "skimage", "sklearn", "soundfile", "spacy", "sqlalchemy", "sqlite3", "ssl"),
        *("statsmodels", "tables", "tensorflow", "tiktoken", "tokenizers", "torch", "torchaudio"),
        *("torchvision", "triton", "ujson", "xgboost", "xxhash", "yaml", "zmq", "zstandard"),
    }
)
# Started by the stage, or by a program of it. A script is `other`: which program reads it, nobody
# notes. A number at the end is left out: `python3.13` is `python`.
_PROGRAMS = frozenset(
    {
        *("R", "Rscript", "ar", "as", "awk", "aws", "az", "bash", "bun", "bunx", "bwa", "bzip2"),
        *("c++", "cargo", "cat", "cc", "chmod", "clang", "cmake", "convert", "cp", "curl", "cut"),
        *("dash", "date", "deno", "diff", "docker", "dot", "duckdb", "env", "ffmpeg", "ffprobe"),
        *("file", "find", "g++", "gcc", "gcloud", "getconf", "ghostscript", "git", "go", "grep"),
        *("gs", "gsutil", "gunzip", "gzip", "head", "hostname", "java", "javac", "jq", "julia"),
        *("kubectl", "latex", "ld", "ldconfig", "ls", "lua", "make", "mkdir", "mv", "mysql"),
        *("ninja", "node", "npm", "npx", "nvidia-smi", "openssl", "pandoc", "pdflatex", "perl"),
        *("php", "pip", "podman", "psql", "python", "rg", "rm", "rsync", "ruby", "rustc"),
        *(
            "samtools",
            "scp",
            "sed",
            "sh",
            "sort",
            "sqlite3",
            "ssh",
            "tail",
            "tar",
            "tee",
            "tectonic",
        ),
        *("test", "touch", "tr", "uname", "uniq", "unzip", "uv", "uvx", "wc", "wget", "which"),
        *("xargs", "xelatex", "xz", "zcat", "zip", "zsh", "zstd"),
    }
)
_HOW = {
    "after-others": "it was not the first stage of its process",
    "all-variables": "it took all variables at once",
    "appends": "it wrote at the end of a file",
    "archive-on-path": "`sys.path` had an archive, and a module could come from there",
    "attributes": "Python's own code asked for the extended attributes of a file, or set one. What C"
    " code and programs ask of them, no word says",
    "c-thread-left": "a thread in which no Python code is at work went on when the stage was over,"
    " as those that `numpy` keeps",
    "changes": "it made, changed or removed something",
    "container": "it started a container",
    "earlier": "what an earlier stage of its process used counts for it too",
    "failed-now": "a call failed for a cause that can be over the next time",
    "forked": "Python code in it forked",
    "imports": "a module was imported in it",
    "library": "the library heard its C code and its programs",
    "line-number": "it asked for the number of a line of source",
    "listed-above": "a program listed a directory above the project",
    "modules-unheard": "a program looked for modules, and nobody heard which",
    "names-unheard": "nobody heard who asks for a function of the C library by its name",
    "network": "what came over the network, or from who was there before it, is not compared",
    "no-library": "no library heard its C code and its programs",
    "own-calls": "C code or a program called the kernel itself",
    "program-left": "a program went on when the stage was over, or did as it began",
    "program-not-started": "a program did not start, and nobody knows why",
    "program-unheard": "nobody heard a program, as one that was linked without the C library",
    "replaced": "something else stood for a function that is heard",
    "session-variable": "it asked for a variable that each session has for itself",
    "socket": "it connected to something, on this machine or another one",
    "thread-left": "a thread of Python code went on when the stage was over",
    "variables-unread": "nobody looked which variables a command or script names",
}
_SYSTEMS = frozenset({"linux-glibc", "linux-other", "darwin", "system-other"})
_MACHINES = frozenset({"machine-x86_64", "machine-aarch64", "machine-other"})
_PYTHON = re.compile(r"python-\d+\.\d+")

WORDS = frozenset(
    {
        *(FORM, UNKNOWN, *_HOW, *_SYSTEMS, *_MACHINES, "c:other", "program:other"),
        *(f"c:{name}" for name in _C_CODE),
        *(f"program:{name}" for name in _PROGRAMS),
    }
)
"""All, but for the one of Python's version, such as `python-3.13`."""


def is_word(word: str) -> bool:
    return word in WORDS or _PYTHON.fullmatch(word) is not None


def said(words: Iterable[str]) -> str:
    """In order, with a space before and after each: so one word can be looked for in it."""
    each = {word if is_word(word) else UNKNOWN for word in (*words, *_of_system())}
    return f" {' '.join(sorted(each))} "


@functools.cache
def _of_system() -> tuple[str, ...]:
    if sys.platform == "linux":
        try:
            libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
        except (OSError, ValueError):
            libc = ""
        system = "linux-glibc" if libc.startswith("glibc") else "linux-other"
    else:
        system = "darwin" if sys.platform == "darwin" else "system-other"
    machine = os.uname().machine.replace("arm64", "aarch64")
    machine = f"machine-{machine}" if f"machine-{machine}" in _MACHINES else "machine-other"
    return FORM, system, machine, "python-{}.{}".format(*sys.version_info)


def program(path: str) -> str:
    name = os.path.basename(path)
    known = name if name in _PROGRAMS else name.rstrip("0123456789.-")
    return f"program:{known}" if known in _PROGRAMS else "program:other"


_SHARED = re.compile(r"(?:lib)?([^.]*?)(?:-[\d.]+)?\.(?:so|dylib)\b.*")


def c_code(owner: str) -> str:
    """The word for a package, or for a shared library by the name of its file."""
    named = _SHARED.fullmatch(owner)
    known = owner if named is None else named[1].lstrip("_")
    return f"c:{known}" if known in _C_CODE else "c:other"


def of_texts(texts: Iterable[str], words: Mapping[str, str]) -> set[str]:
    """`words` has the word for each form of a text, as `"{} was not there"`: the first one that
    fits a text counts. A text without one says something of which this list does not know."""
    parts = _parts(tuple(words.items()))
    return {next((word for part, word in parts if part in text), UNKNOWN) for text in texts}


@functools.cache
def _parts(words: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    """The longest part of each that is the same in all of its texts."""
    return tuple((max(re.split(r"\{[^}]*\}", form), key=len), word) for form, word in words)
