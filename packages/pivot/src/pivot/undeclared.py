from __future__ import annotations

import atexit
import contextlib
import functools
import importlib.machinery
import json
import logging
import os
import pathlib
import shutil
import stat
import sys
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import cloudpickle
import loky

import pivot
from pivot import config, display, exceptions, ignore, types, view_finder
from pivot.storage import cache, run_writes, used_records
from pivot.types import FileHashEntry, UndeclaredAnswer, UndeclaredFind, UndeclaredUse

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence

    import incremental_watch

    from pivot import registry
    from pivot.storage import listing, state
    from pivot.storage import store as store_mod
    from pivot.types import DeferredWrites, HashInfo

type _Answer = str | bool | None

_logger = logging.getLogger(__name__)

_UNWATCHED: Final = (
    "core.watch_undeclared is on, and pivot cannot watch what the stages use: %s. They run, and a "
    "later change of something they used without declaring it will not run them again."
)
_UNHEARD: Final = (
    "core.watch_undeclared is on, and %s. The stages run, a later change of something that only "
    "these used will not run them again, and `pivot status` names them as not known."
)
_UNASKED: Final = (
    "core.watch_undeclared is on, and pivot cannot tell whether something a stage used without "
    "declaring it has changed: %s. It decides as it does with the setting off."
)
_UNKEPT: Final = (
    "core.watch_undeclared is on, and pivot cannot keep what a result used without declaring it: "
    "%s. A later change of that will not run its stage again."
)
NO_RECORD: Final = UndeclaredAnswer(unknown=(used_records.NOBODY_WATCHED,))
"""The answer for a result of a run with the setting off, or that came here without its record."""
_ONLY_AT_IMPORT: Final = (
    "only the import of {modules} used {them}, and the stage's own code gets at nothing there"
)
_CHANGED_AT_IMPORT: Final = (
    "{what} changed, and nobody knows whether the stage has anything of {them}: {how}"
)
# So many reasons why something is not known are kept of one result, and how many others there are
_REASONS: Final = 3
# The engine digests a variable's value with a key. This one is no secret: who can read the cache or
# the remote can still guess at a short value.
_KEY: Final = b"pivot core.watch_undeclared".ljust(32)
# The suffixes under which Python looks for a module, "" for its folder, and those it has asked for
# once it reached the source
_MODULE_SUFFIXES: Final = ("", *importlib.machinery.all_suffixes())
_BEFORE_SOURCE: Final = (*importlib.machinery.EXTENSION_SUFFIXES, ".py")
# How a worker's answer about a file begins (``_look``)
_LOOK: Final = "look "
# A file system stamps a write with the time of its clock's last tick
_TICK_NS: Final = 10_000_000


class Used(NamedTuple):
    """What the run that made a result used without declaring it (``used``)."""

    finds: list[UndeclaredFind]
    unheard: list[str]  # why nobody knows whether that is all: empty where it is


def use_of(
    input_hash: str, output_hashes: Mapping[str, HashInfo], used: Used | None
) -> UndeclaredUse:
    """The record of one result, whose run used ``used``: None where nobody watched."""
    hashes = {name: info["hash"] for name, info in output_hashes.items()}
    return UndeclaredUse(
        result=used_records.result_key(input_hash, hashes),
        outputs=sorted(set(hashes.values())),
        made="",  # ``used_records.keep`` says when
        finds=[] if used is None else used.finds,
        unheard=None if used is None else used.unheard,
    )


def _own_answer(
    root: str | pathlib.Path, question: dict[str, Any], of_file: Callable[[str], str | None]
) -> str | None:
    """What Pivot itself says is there now for ``question``, None where the engine has to look.
    ``of_file`` answers for the absolute path of a file where it can. Pivot sets a hash seed for its
    workers where the user set none (``view_finder.worker_environment``), so both are one answer."""
    if "file" in question:
        return of_file(os.path.join(root, question["file"]))
    if question == {"variable": "PYTHONHASHSEED"}:
        seed = view_finder.worker_environment(os.environ)["PYTHONHASHSEED"]
        return seed if seed == view_finder.WORKER_HASH_SEED else None
    return None


def _answers(
    root: str | pathlib.Path,
    questions: list[dict[str, Any]],
    of_file: Callable[[str], str | None],
) -> list[_Answer]:
    """What is there now for each of ``questions``: a text, False where nothing is there, None
    where nobody can tell. Pivot answers what it can (``_own_answer``), and the engine the rest: of
    a variable's value it gives a digest."""
    import incremental_python

    answers: list[_Answer] = [_own_answer(root, question, of_file) for question in questions]
    rest = [number for number, answer in enumerate(answers) if answer is None]
    asked = [questions[number] for number in rest]
    told = json.loads(incremental_python.answers_now(str(root), asked, key=_KEY))
    for number, answer in zip(rest, told, strict=True):
        answers[number] = answer
    return answers


def _changed(
    root: str, finds: list[UndeclaredFind], of_file: Callable[[str], str | None]
) -> list[UndeclaredFind]:
    """Those of ``finds`` whose question has another answer now, by the engine's rule, or one that
    nobody can tell. ``of_file`` is ``_own_answer``'s."""
    import incremental_python

    held = [{"asked": [(find["question"], find["answer"]) for find in finds]}]
    today = [
        (find["question"], answer)
        for find in finds
        if (answer := _own_answer(root, find["question"], of_file)) is not None
    ]
    told = json.loads(
        incremental_python.holds_now(root, json.dumps(held), json.dumps(today), key=_KEY)
    )
    changed: list[tuple[dict[str, Any], _Answer, _Answer]] = (
        [] if "use" in told else told["changed"]
    )
    # The engine keeps the order of the questions
    rest = iter(finds)
    return [
        next(find for find in rest if find["question"] == question) for question, _, _ in changed
    ]


def _what_changed(shown: str, finds: list[UndeclaredFind]) -> str:
    """That ``shown`` changed, of which ``finds`` have another answer now. Of a link that led
    another way while the stage ran, nobody knows what it was."""
    unknown = all(find["answer"] is None and "link" in find["question"] for find in finds)
    return f"nobody can tell whether {shown} changed" if unknown else f"{shown} changed"


def _look(path: str) -> str | None:
    """What a later write to the file at ``path``, or another file in its place, changes. None for
    one that this process cannot read, and an empty one, as each in ``/proc`` says it is."""
    found = _readable(path)
    return None if found is None else _look_of(found)


def _readable(path: str) -> os.stat_result | None:
    """The stat of the file at ``path``, None where ``_look`` is."""
    try:
        found = os.stat(path)
    except OSError:
        return None
    if stat.S_ISREG(found.st_mode) and found.st_size and os.access(path, os.R_OK):
        return found
    return None


def _look_of(found: os.stat_result) -> str:
    fields = (found.st_ctime_ns, found.st_mtime_ns, found.st_size, found.st_dev, found.st_ino)
    return _LOOK + " ".join(map(str, fields))


# --------------------------------------------------------------------------------------------------
# In a worker: what a stage used
# --------------------------------------------------------------------------------------------------


class Watch(NamedTuple):
    """What each worker of this process watches its stages with (``start_worker``)."""

    directory: str  # this process's own temporary directory, removed at exit
    library: str | None  # hears C code and started programs; None where the engine has none


class _Worker(NamedTuple):
    """The watch of this worker process."""

    watch: Watch
    scratch: str  # the notes of the stage that runs
    temporary: tuple[str, ...]  # in these, every name is another one in each session
    variables: dict[str, _Answer]  # what it was started with: each later value is its own doing


_worker: _Worker | None = None


def watch() -> Watch | None:
    """The watch of this process's workers; None where the setting is off, on a Mac, or, with one
    warning, where the stages cannot be watched."""
    if not config.get_watch_undeclared():
        return None
    return _made_watch(os.getpid())


@functools.cache
def _made_watch(owner: int) -> Watch | None:
    import incremental_python
    import incremental_watch

    try:
        library = incremental_python.watch_library()
        if library is None and sys.platform != "linux":
            return None
        directory = os.path.realpath(tempfile.mkdtemp(prefix="pivot-watch-"))
        atexit.register(_remove, directory, owner)
        if library is None:
            return Watch(directory, None)
        if any(character in directory for character in " :"):
            why = f"{directory} holds a blank or a colon, at which LD_PRELOAD splits (see TMPDIR)"
        elif os.statvfs(directory).f_flag & os.ST_NOEXEC:
            why = f"{directory} is on a file system that runs no programs (see TMPDIR)"
        else:
            return Watch(directory, incremental_watch.write_library(library, directory))
    except Exception as error:  # noqa: BLE001 - a fault of the watch never fails a stage
        why = f"{type(error).__name__}: {error}"
    _logger.warning(_UNWATCHED, why)
    return None


def _remove(directory: str, owner: int) -> None:
    if os.getpid() == owner:
        shutil.rmtree(directory, ignore_errors=True)


def start_worker(root: str | None, watch: Watch | None) -> None:
    """Watch this worker from here on, before it imports anything of the project."""
    global _worker
    if watch is None:
        return
    import incremental_watch

    places = {tempfile.gettempdir(), "/tmp", "/var/tmp"}
    places |= {os.path.realpath(place) for place in places}
    hosts = (pivot, incremental_watch, cloudpickle, loky)
    own = [os.path.dirname(file) for host in hosts if (file := host.__file__) is not None]
    with _or_unwatched():
        names = [name for name in os.environ if _is_text(name)]
        values = _answers(root or os.getcwd(), [{"variable": name} for name in names], _look)
        scratch = tempfile.mkdtemp(dir=watch.directory)
        incremental_watch.install(own, watch.directory, library=watch.library)
        incremental_watch.before_stages(root or os.getcwd(), scratch)
        _worker = _Worker(
            watch,
            scratch,
            tuple(os.path.join(place, "") for place in places),
            dict(zip(names, values, strict=True)),
        )


@contextlib.contextmanager
def _or_unwatched() -> Generator[None]:
    """Run a step of the watch: where it raises, warn and watch nothing more in this worker. The
    stage runs as it would without the watch."""
    global _worker
    try:
        yield
    except Exception as error:  # noqa: BLE001 - a fault of the watch never fails a stage
        _worker = None
        _logger.warning(_UNWATCHED, f"{type(error).__name__}: {error}")


@contextlib.contextmanager
def quiet() -> Generator[None]:
    """What this thread looks at inside the block, where no code of the project runs, is Pivot's
    own. Without it that is heard too, and most of what is heard in a stage's run is this."""
    if _worker is None:
        yield
        return
    import incremental_watch

    with contextlib.ExitStack() as block:
        with _or_unwatched():
            block.enter_context(incremental_watch.quiet())
        yield


def between_stages(root: pathlib.Path) -> None:
    """What this process uses from here on, such as an import that comes with the next stage,
    can reach each later stage."""
    if _worker is not None:
        import incremental_watch

        with _or_unwatched():
            incremental_watch.before_stages(str(root), _worker.scratch)


def declared_places(
    deps: Mapping[str, types.ArtifactRef],
    code_files: Iterable[str],
    store: store_mod.WorkspaceStore,
    hashes: Mapping[str, HashInfo],
    hashed_dirs: Mapping[str, listing.HashedDirectory],
) -> tuple[set[str], set[str]]:
    """The absolute paths of the files and directories a stage declares, those below a directory
    included, whose content pivot hashed (``hashes``, by identity key). None unless watched."""
    files, dirs = set(code_files), set[str]()
    if _worker is None:
        return files, dirs
    with _or_unwatched():
        for ref in deps.values():
            place = os.path.abspath(store.checkout(ref))
            found = hashes[types.identity_key(ref.identity)]
            if not types.is_dir_hash(found):
                files |= {place, os.path.realpath(place)}
                continue
            dirs.add(place)
            for member in hashed_dirs[found["hash"]]["listing"]["files"]:
                path = f"{place}/{member['relpath']}"
                files.add(path)
                while (path := os.path.dirname(path)) not in dirs:
                    dirs.add(path)
    return files, dirs


@contextlib.contextmanager
def watching(
    root: pathlib.Path, declared: tuple[set[str], set[str]], aside: Iterable[pathlib.Path | None]
) -> Generator[None]:
    """Watch the stage's own code inside the block. It declares ``declared``
    (``declared_places``), and pivot keeps its own files in ``aside``."""
    if _worker is not None:
        import incremental_watch

        with _or_unwatched():
            incremental_watch.begin(
                str(root),
                _worker.scratch,
                *declared,
                [str(path) for path in aside if path is not None],
            )
    yield


def used(root: pathlib.Path, outputs: Iterable[pathlib.Path]) -> Used | None:
    """What the stage that ran last used without declaring it, each with the answer it had: None
    where that one cannot be told any more, since the place changed while the stage ran. Of a file
    it is its look, for which ``Asker.settle`` puts its content. None where nobody watched."""
    found: Used | None = None
    if _worker is None:
        return None
    import incremental_watch

    with _or_unwatched():
        record = incremental_watch.finish_stage([os.path.abspath(path) for path in outputs])
        questions = _questions(str(root), record, _worker.temporary)
        places, variables = set(record["earlier"]), set(record["earlier_variables"])
        told, moved = list[UndeclaredFind](), dict[str, int]()
        # Not by ``git``, whose import of dulwich each worker would pay for
        folders = (str(root), *_above(str(root)))
        checkout = next((one for one in folders if os.path.lexists(f"{one}/.git")), None)
        for question, now in zip(questions, _answers(root, questions, _look), strict=True):
            name = _path_of(question)
            if "variable" in question:
                then = _worker.variables[name] if name in _worker.variables else False
                carried = name in variables
            else:
                then = _then(root, record, question, now, moved)
                carried = name in places
            kept = question if checkout is None else _from_project(root, checkout, question)
            told.append(UndeclaredFind(question=kept, answer=then, carried=carried))
            unreached = record["unreached_variables" if "variable" in question else "unreached"]
            if name in unreached:
                told[-1]["unreached"] = unreached[name]
        unheard = _unheard(record, _worker.temporary)
        if _worker.watch.library is not None and "library" not in record["ways"].split():
            _warn_once(_worker.watch.directory, "; ".join(unheard))
        found = Used(told, unheard)
    return found


def _unheard(record: incremental_watch.Record, temporary: tuple[str, ...]) -> list[str]:
    """Why nobody knows whether ``record`` has all that the stage used. Two kinds are left out.
    The number of a line that it asked for: an edit that only moves lines runs no stage. And what
    a library can have kept of an earlier stage: each later stage in the worker would say it."""
    left_out = {*record["missed_lines"], *record["earlier_unseen"]}
    texts = [text for text in (*record["unheard"], *record["missed"]) if text not in left_out]
    texts += [
        f"its name is not UTF-8, so no record can hold it: {path}"
        for path in dict.fromkeys([*record["files"], *record["links"], *record["dirs"]])
        if not _is_text(path) and not os.path.join(path, "").startswith(temporary)
    ]
    more = len(texts) - _REASONS
    return [
        *map(_shown, texts[:_REASONS]),
        *([f"{more} more of these"] if more > 0 else []),
    ]


def _shown(text: str) -> str:
    """``text`` as every command can print it and the state database can keep it."""
    return display.redact_url_credentials(text.encode(errors="backslashreplace").decode())


def _warn_once(directory: str, why: str) -> None:
    """Warn that C code is not heard, once for all workers that share ``directory``."""
    try:
        os.close(os.open(os.path.join(directory, "pivot-warned"), os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        return
    except OSError:  # too many open files, say: twice is better than not at all
        pass
    _logger.warning(_UNHEARD, why)


def _questions(
    root: str, record: incremental_watch.Record, temporary: tuple[str, ...]
) -> list[dict[str, Any]]:
    """The engine's question for each thing in ``record`` that pivot compares for nobody."""
    files = dict.fromkeys(record["files"])
    found: list[dict[str, Any]] = [{"file": path} for path in files]
    links = [path for path in record["links"] if path not in files]
    # And of a file or a folder that it used: a link that comes in its place is another answer
    found += [{"link": path} for path in dict.fromkeys([*links, *record["itself"]])]
    for path in record["dirs"]:
        made = record["made_in"][path] if path in record["made_in"] else []
        found.append({"dir_without": [path, made]} if made else {"dir": path})
    # A folder that the stage made and then listed: what others put there. That it is gone is no
    # change, since the stage makes it again
    found += [{"others_in": [path, made]} for path, made in record["others_in"].items()]
    modules = _module_places(root, {*files, *record["links"]})
    return [
        *(
            question
            for question in found
            if (path := _path_of(question)) not in modules
            if not os.path.join(path, "").startswith(temporary) and _is_text(path)
        ),
        # What its own code asked for, and what a script of the project that it started names.
        *(
            {"variable": name}
            for name in sorted({*record["of_project"], *record["named"]})
            if _is_text(name)
        ),
    ]


def _asked(finds: Iterable[UndeclaredFind]) -> set[str]:
    """The questions of ``finds``, each as a text."""
    return {json.dumps(find["question"], sort_keys=True) for find in finds}


def _path_of(question: dict[str, Any]) -> str:
    """The path or the variable that ``question`` names."""
    ((_, of),) = question.items()
    return of if isinstance(of, str) else of[0]


def _from_project(root: pathlib.Path, checkout: str, question: dict[str, Any]) -> dict[str, Any]:
    """``question``, with a place in the git checkout of the project, but outside the project, named
    from the project: another checkout asks for its own."""
    ((kind, of),) = question.items()
    path = _path_of(question)
    if kind == "variable" or not os.path.isabs(path) or checkout not in (path, *_above(path)):
        return question
    path = os.path.relpath(path, root)
    return {kind: path if isinstance(of, str) else [path, *of[1:]]}


def _is_text(name: str) -> bool:
    try:
        name.encode()
    except UnicodeEncodeError:
        return False
    return True


def _module_places(root: str, looked: set[str]) -> set[str]:
    """The files of the modules this process holds, and every place among ``looked`` where Python
    looked for a module: the fingerprint covers the project's modules."""
    below = os.path.join(root, "")
    places = {
        file.removeprefix(below)
        for module in list(sys.modules.values())
        if isinstance(file := getattr(module, "__file__", None), str)
    }
    for path in looked:
        stems = [path.removesuffix(suffix) for suffix in _MODULE_SUFFIXES if path.endswith(suffix)]
        if any(
            all(f"{stem}{suffix}" in looked for suffix in _BEFORE_SOURCE)
            for stem in (*stems, f"{path}/__init__")
        ):
            places.add(path)
    return places


def _then(
    root: pathlib.Path,
    record: incremental_watch.Record,
    question: dict[str, Any],
    now: _Answer,
    moved: dict[str, int],
) -> _Answer:
    """The answer to ``question`` when the stage looked, from ``now``'s, or None. ``moved`` is for
    ``_last_move``."""
    ((kind, _),) = question.items()
    path = _path_of(question)
    if kind in ("dir", "dir_without", "others_in"):
        if path in record["found_in"]:
            names = record["found_in"][path]
            return False if names is None else names
    elif path in record["got"] and (found := record["got"][path]) in (None, now):
        return False if found is None else now
    # As of 0: what is there now is not what the stage found
    began = record["as_of"][path] if path in record["as_of"] else record["began"]
    if now == "directory" and began:
        return now
    place = str(root / path)
    if now is False:
        if _is_changed_by_stage(root, record, path, moved):
            return now
        # What comes to a place where nothing is, or leaves it, changes the nearest folder above
        kind, place = "dir", _nearest_above(place)
    return now if _last_change(place, kind, moved) < began - _TICK_NS else None


def _is_changed_by_stage(
    root: pathlib.Path, record: incremental_watch.Record, path: str, moved: dict[str, int]
) -> bool:
    """Whether the stage itself took ``path`` or a folder above it away. ``own_changed`` has each
    by its folder's real path, which can be another one where something on the way moved since."""
    below = os.path.join(os.path.realpath(root), "")
    own = {os.path.join(below, one) for one in record["own_changed"]}
    folder, name = os.path.split(root / path)
    place = os.path.join(os.path.realpath(folder), name)
    if own.isdisjoint((place, *_above(place))):
        return False
    return _last_move(_nearest_above(str(root / path)), moved) < record["began"] - _TICK_NS


def _nearest_above(path: str) -> str:
    """The nearest folder above the absolute ``path`` that is there, or a link that leads nowhere."""
    return next(folder for folder in _above(path) if os.path.lexists(folder))


def _last_change(path: str, kind: str, moved: dict[str, int]) -> int:
    """When the answer to a question of ``kind`` about the absolute ``path`` changed last, later
    than every time where nobody can tell."""
    try:
        if kind == "file":
            return _last_move(path, moved)
        if kind == "link":
            return max(os.lstat(path).st_ctime_ns, _last_move(os.path.dirname(path), moved))
        return max(os.stat(path).st_mtime_ns, _last_move(path, moved))
    except OSError:
        return sys.maxsize


def _last_move(path: str, moved: dict[str, int]) -> int:
    """When what is at the absolute ``path``, in a folder above it, or where a link on the way
    leads, came there last, or for a file changed. A new name in a folder moves both times of the
    folder alike, a move of the folder only the one. ``moved`` keeps the answers."""
    if path in moved:
        return moved[path]
    moved[path] = 0  # for the root, and for links that lead in a circle
    folder = os.path.dirname(path)
    ways = [folder]
    try:
        found = os.lstat(path)
        if stat.S_ISLNK(found.st_mode):
            ways.append(os.path.join(folder, os.readlink(path)))
    except OSError:
        moved[path] = sys.maxsize
        return sys.maxsize
    has_new_names = stat.S_ISDIR(found.st_mode) and found.st_ctime_ns == found.st_mtime_ns
    changed = 0 if has_new_names else found.st_ctime_ns
    moved[path] = max(changed, *(_last_move(way, moved) for way in ways))
    return moved[path]


# --------------------------------------------------------------------------------------------------
# In the coordinator: whether that changed
# --------------------------------------------------------------------------------------------------


class _Declared(NamedTuple):
    """What the stages ``stages`` declare, each place by its own name and by where its links lead."""

    stages: set[str]
    inputs: set[str]
    outputs: set[str]
    above_outputs: set[str]
    links: dict[str, str]  # each link to a folder on the way to one of them, and where it led
    folders: dict[str, tuple[bool, bool]]  # of each folder asked about: in an output, in an input


class _Content(NamedTuple):
    """What ``Asker._contents`` found at a path."""

    hash: str | None  # pivot's hash, as of an input; None where it has none
    look: str | None = None  # how the file looked (``_look``) when it had that content
    unsaved: FileHashEntry | None = None  # the hash, where the state database lacks it
    lasts: bool = True  # whether each later write changes the look


class _Looks:
    """What one decision looks at for itself and for the others that ask meanwhile."""

    def __init__(self) -> None:
        self.contents: dict[str, _Content] = {}
        self.done: threading.Event = threading.Event()


class _Shared(NamedTuple):
    """The looks that decisions share (``Asker._contents_now``)."""

    at: tuple[int, int] | None
    looks: dict[tuple[pathlib.Path | None, str], _Looks]  # by state database and path


_WARNS: Final = threading.Lock()


def warn_unasked(why: str) -> None:
    """Say once why the engine cannot be asked: each stage would say it again, and several are
    decided at once."""
    with _WARNS:
        _say_unasked(why)


@functools.cache
def _say_unasked(why: str) -> None:
    _logger.warning(_UNASKED, why)


class Asker:
    """Tells what a result used without declaring it and what has changed since. What the
    pipeline's stages declare now is left to Pivot's own comparison (``_is_compared``)."""

    def __init__(
        self,
        project_root: pathlib.Path,
        store: store_mod.WorkspaceStore,
        pipeline: registry.PipelineLike,
        excused: Mapping[str, str],
    ) -> None:
        """``excused`` has the reason for each variable and outside file that the settings excuse
        (``config.get_excused``)."""
        self._root: str = str(project_root)
        self._excused: Mapping[str, str] = excused
        self._store: store_mod.WorkspaceStore = store
        self._pipeline: registry.PipelineLike = pipeline
        self._ignored: ignore.IgnoreFilter = ignore.IgnoreFilter(project_root)
        self._lock: threading.Lock = threading.Lock()
        self._reading: threading.Lock = threading.Lock()
        self._read: dict[str, FileHashEntry] = {}
        # What a stage of this run left, by state database and path (``_contents_then``)
        self._left: dict[tuple[pathlib.Path | None, str], _Content] = {}
        self._sharing: threading.Lock = threading.Lock()
        self._shared: _Shared = _Shared(None, {})
        self._running: int = 0  # stages in a worker
        self._turn: int = 0  # how many have started and ended
        self._fault: str | None = None  # why the engine cannot be asked any more
        self._declared: _Declared = _Declared(set(), set(), set(), set(), {}, {})

    def change(
        self,
        uses: Sequence[UndeclaredUse],
        state_db: state.StateDB | None,
        read: list[FileHashEntry],
    ) -> UndeclaredAnswer:
        """Whether something that a result used has changed, whose records are ``uses``, newest
        first, why nobody knows whether something else has, and what has changed that the settings
        excuse. ``read`` gets each file hash that ``state_db`` lacks, for the caller to save.

        More than one run can have made the result, each with another content of something, as in two
        checkouts that share a cache: it holds where one of them would find all as it was. Of what
        the newest finds changed, an older one has to find each as it was itself, unless everything
        was heard in its run: the newest can have used what nobody heard the older one use."""
        if not uses:
            return NO_RECORD
        newest, _, found = self._change_of(uses[0], state_db, read)
        if newest.changed is not None:
            changed = _asked(find for find in found if "unreached" not in find)
            for use in uses[1:]:
                older, compared, found = self._change_of(use, state_db, read)
                same = (_asked(compared) if use["unheard"] else changed) - _asked(found)
                if older.changed is None and changed <= same and self._fault is None:
                    return older
        return newest

    def _change_of(
        self, use: UndeclaredUse, state_db: state.StateDB | None, read: list[FileHashEntry]
    ) -> tuple[UndeclaredAnswer, list[UndeclaredFind], list[UndeclaredFind]]:
        """``change`` of the one record ``use``, what of it was compared, and what of that changed
        without what the settings excuse."""
        if self._fault is not None:
            return UndeclaredAnswer(unknown=(self._fault,)), [], []
        declared = self._learn()
        compared = [find for find in use["finds"] if self._is_compared(find, declared)]
        try:
            questions = [find["question"] for find in compared]
            files = [
                os.path.join(self._root, question["file"])
                for question in questions
                if "file" in question
            ]
            contents = self._contents_now(state_db, read, files)
            found = [
                find
                for find in _changed(self._root, compared, contents.__getitem__)
                if not self._is_ignored(find)
            ]
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as error:  # noqa: BLE001 - a fault of the engine never fails a stage
            why = f"{type(error).__name__}: {error}"
            self._fault = _shown(f"pivot cannot compare what it used: {why}")
            warn_unasked(why)
            return UndeclaredAnswer(unknown=(self._fault,)), [], []
        uncounted = tuple(f"{what}: {how}" for what, _, how in _only_at_import(compared, most=None))
        excused = self._excused_lines(found)
        found = [find for find in found if self._excuse(find) is None]
        unknown = [
            *(
                _CHANGED_AT_IMPORT.format(what=what, them=them, how=how)
                for what, them, how in _only_at_import(found)
            ),
            *(use["unheard"] or ()),
        ]
        changed = [find for find in found if "unreached" not in find]
        if not changed:
            kept = UndeclaredAnswer(unknown=tuple(unknown), uncounted=uncounted, excused=excused)
            return kept, compared, found
        shown = _names_of(changed)
        who = (
            "an import or an earlier stage in its worker"
            if all(find["carried"] for find in changed)
            else "the result"
        )
        them = "it" if len(changed) == 1 else "them"
        what = _what_changed(shown, changed)
        answer = UndeclaredAnswer(
            f"{what}; {who} used {them}, and the stage does not declare {them}",
            uncounted=uncounted,
            excused=excused,
        )
        return answer, compared, found

    def _excuse(self, find: UndeclaredFind) -> str | None:
        """The name under which the settings excuse a change of what ``find`` asks about, None where
        they do not. A file of the project can have a variable's name."""
        name = _path_of(find["question"])
        if "variable" not in find["question"]:
            name = os.path.normpath(os.path.join(self._root, name))
        elif os.path.isabs(name):
            return None
        return name if name in self._excused else None

    def _excused_lines(self, found: list[UndeclaredFind]) -> tuple[str, ...]:
        """A line for each name among the changes ``found`` that the settings excuse."""
        finds = dict[str, list[UndeclaredFind]]()
        for find in found:
            name = self._excuse(find)
            if name is not None:
                finds.setdefault(name, []).append(find)
        return tuple(
            _shown(f"{_what_changed(name, of)}; excused in the settings: {self._excused[name]}")
            for name, of in finds.items()
        )

    def settle(self, writes: DeferredWrites, state_db: state.StateDB) -> None:
        """Turn the ``undeclared_use`` a worker sends into the record that is kept, and add the
        file hashes to save with it. Each file's content takes the place of its look, None where it
        looks different by now. What the stages of now declare is left out: a later pipeline can
        have no such stage any more, and the run that finds it gone removes its outputs."""
        if "undeclared_use" not in writes:
            return
        declared = self._learn()
        finds = [
            find for find in writes["undeclared_use"]["finds"] if self._is_compared(find, declared)
        ]
        looks = {
            os.path.join(self._root, find["question"]["file"]): find["answer"]
            for find in finds
            if "file" in find["question"]
            if isinstance(find["answer"], str) and find["answer"].startswith(_LOOK)
        }
        contents = self._contents_then(state_db, writes.setdefault("file_hash_entries", []), looks)
        for number, find in enumerate(finds):
            if "file" in find["question"]:
                path = os.path.join(self._root, find["question"]["file"])
                if path in contents:
                    finds[number] = settled = find.copy()
                    settled["answer"] = contents[path]
        writes["undeclared_use"]["finds"] = finds

    def keep(
        self,
        object_root: pathlib.Path,
        use: UndeclaredUse,
        state_db: state.StateDB,
        read: list[FileHashEntry],
    ) -> None:
        """Keep the record ``use`` of a result that was made just now (``used_records.keep``).
        ``read`` is ``change``'s.

        Where nobody watched its run, or a person vouches for it, the record says what the newest
        one of this result says, as it is there now, without that of which nobody can tell. That one
        alone could say for good that something changed. And one that says nothing would hide from
        every checkout that gets it what the others say. A result with no other record gets none,
        and neither does one where the engine cannot say what is there now (warned once): the others
        stay as they are, which can cost a run that was not needed."""
        try:
            if use["unheard"] is None:
                uses = used_records.read(object_root, use["result"])
                if not uses:
                    return
                finds = self._as_now(uses[0]["finds"], state_db, read)
                if finds is None:
                    return
                use = use.copy()
                use["finds"] = finds
                use["unheard"] = [used_records.NOBODY_WATCHED]
            used_records.keep(object_root, use)
        except OSError as error:
            _logger.warning(_UNKEPT, exceptions.describe_error(error))

    def _as_now(
        self, finds: list[UndeclaredFind], state_db: state.StateDB, read: list[FileHashEntry]
    ) -> list[UndeclaredFind] | None:
        """``finds`` with what is there now, without those of which nobody can tell; None, with
        one warning, where the engine fails to say."""
        declared = self._learn()
        compared = [find for find in finds if self._is_compared(find, declared)]
        questions = [find["question"] for find in compared]
        files = [os.path.join(self._root, one["file"]) for one in questions if "file" in one]
        try:
            contents = self._contents_now(state_db, read, files)
            answers = _answers(self._root, questions, contents.__getitem__)
        except Exception as error:  # noqa: BLE001 - a fault of the engine never fails a stage
            warn_unasked(f"{type(error).__name__}: {error}")
            return None
        now = [find.copy() for find in compared]
        for find, answer in zip(now, answers, strict=True):
            find["answer"] = answer
        return [find for find in now if find["answer"] is not None]

    def stage_starts(self) -> None:
        """A worker gets a stage: from here on it can write anywhere."""
        self._running += 1
        self._turn += 1

    def stage_ended(self) -> None:
        self._turn += 1
        self._running -= 1

    def _undisturbed(self) -> tuple[int, int] | None:
        """What stands still only while nothing of this run can write: each stage that starts or
        ends and each result that is restored moves it. None while a stage runs."""
        return None if self._running else (self._turn, run_writes.disk_writes())

    def _contents_then(
        self, state_db: state.StateDB, read: list[FileHashEntry], looks: dict[str, str]
    ) -> dict[str, str | None]:
        """The content that the file at each path of ``looks`` had when its stage left it with that
        look, None where it looks different by now. ``read`` is ``change``'s. Most files look as an
        earlier stage left them, and so have the content that they had then: only for the first of
        these stages the coordinator looks at the file. What it read just now can be of a write
        during that read, so it looks once more."""
        answers, others = dict[str, str | None](), list[str]()
        for path, look in looks.items():
            left = self._left.get((state_db.lmdb_path, path))
            if left is not None and left.look == look:
                answers[path] = left.hash
            else:
                others.append(path)
        for path, found in self._contents(state_db, others).items():
            is_read_now = found.unsaved is not None or not found.lasts
            if is_read_now and _look(path) != found.look:
                answers[path] = None
                continue
            answers[path] = found.hash if found.look == looks[path] else None
            if found.unsaved is not None:
                read.append(found.unsaved)
            if found.lasts:
                self._left[state_db.lmdb_path, path] = found
        return answers

    def _contents_now(
        self, state_db: state.StateDB | None, read: list[FileHashEntry], paths: list[str]
    ) -> dict[str, str | None]:
        """The content of the file at each of ``paths`` now. ``read`` is ``change``'s. Decisions
        between which nothing of this run can have written share one look at a file
        (``_undisturbed``)."""
        at, own, theirs = self._undisturbed(), _Looks(), dict[str, _Looks]()
        known_by = None if state_db is None else state_db.lmdb_path
        if at is not None:
            with self._sharing:
                if self._shared.at != at:
                    self._shared = _Shared(at, {})
                for path in dict.fromkeys(paths):
                    looks = self._shared.looks.setdefault((known_by, path), own)
                    if looks is not own:
                        theirs[path] = looks
        try:
            own.contents = self._contents(state_db, [path for path in paths if path not in theirs])
        finally:
            own.done.set()
        found = dict(own.contents)
        for path, looks in theirs.items():
            looks.done.wait()
            if path in looks.contents:
                found[path] = looks.contents[path]
        found |= self._contents(state_db, [path for path in theirs if path not in found])
        read.extend(one.unsaved for one in found.values() if one.unsaved is not None)
        return {path: one.hash for path, one in found.items()}

    def _contents(
        self, state_db: state.StateDB | None, paths: Iterable[str]
    ) -> dict[str, _Content]:
        """Pivot's hash of the file at each of ``paths``, as of an input. A file is read only where
        neither ``state_db`` nor this command has a hash of it at its stat, also by another
        name."""
        found, files = dict[str, _Content](), dict[str, tuple[str, os.stat_result]]()
        folder_at = functools.cache(os.path.realpath)  # the files share most of their folders
        for path in paths:
            folder, name = os.path.split(path)
            file = os.path.join(folder_at(folder), name)
            if os.path.islink(file):
                file = os.path.realpath(file)
            now = _readable(file)
            if now is None:
                found[path] = _Content(None)
            else:
                files[path] = file, now
        saved = {} if state_db is None else state_db.get_many(list(files.values()))
        for path, (file, now) in files.items():
            content = saved.get(file)
            found[path] = (
                self._read_content(file, now)
                if content is None
                else _Content(content, _look_of(now))
            )
        return found

    def _read_content(self, file: str, now: os.stat_result) -> _Content:
        """The content of ``file``, whose stat is ``now``, which the state database lacks."""
        pending = list[tuple[pathlib.Path, os.stat_result, str]]()
        with self._reading:  # one at a time, so that who waits finds what the one before read
            entry = self._read.get(file)
            if entry is None or entry[1:6] != cache.file_hash_fields(now):
                try:
                    content, now = cache.hash_file(pathlib.Path(file), pending=pending)
                except Exception:  # noqa: BLE001 - a file that cannot be read never fails a stage
                    return _Content(None)
                if not pending:  # somebody can write to it and leave its stat as it is
                    return _Content(content, _look_of(now), lasts=False)
                (entry,) = cache.deferred_file_hash_entries(pending)
                self._read[file] = entry
        return _Content(entry[6], _look_of(now), entry)

    def _learn(self) -> _Declared:
        """What each stage of now declares: a mapped stage's instances join while a run or a walk is
        under way. Where a link on the way to one of them was turned since, all is learned again."""
        both_names = functools.cache(_both_names)  # the stages share most of their files
        walked = set[str]()
        with self._lock:
            known = self._declared
            if any(os.path.realpath(link) != led for link, led in known.links.items()):
                known = _Declared(set(), set(), set(), set(), {}, {})
            for name in self._pipeline.list_stages():
                if name in known.stages:
                    continue
                known.stages.add(name)
                known = known._replace(folders={})  # not emptied: another thread can be at it
                stage = self._pipeline.get_stage(name)
                for ref in stage["deps"].values():
                    if ref.tag is types.ArtifactTag.INPUT:
                        named, led = both_names(str(self._store.checkout(ref)))
                        known.inputs.update((named, led))
                        if named != led:  # a link to a file itself is not followed again
                            folder = named if os.path.isdir(named) else os.path.dirname(named)
                            known.links.update(_links_to(folder, walked))
                for file in stage["code_deps"]:
                    known.inputs.update(both_names(os.path.join(self._root, file)))
                for ref in stage["outs"]:
                    path = self._store.checkout(ref)
                    named, led = both_names(str(path.parent))
                    if named != led:
                        known.links.update(_links_to(named, walked))
                    for folder in (named, led):
                        known.outputs.add(os.path.join(folder, path.name))
                        known.above_outputs.update((folder, *_above(folder)))
            self._declared = known
            return known

    def _is_compared(self, find: UndeclaredFind, declared: _Declared) -> bool:
        """Whether nobody else answers for ``find``: not an output of a stage, also while it is
        written, what lies in one or a folder above one, which the run itself writes; and not an
        input of a stage that only what ran before in the same worker took."""
        if "variable" in find["question"]:
            return True
        path = os.path.normpath(os.path.join(self._root, _path_of(find["question"])))
        if f"{os.sep}{run_writes.STAGED}" in path:
            return False
        folder = os.path.dirname(path)
        known = declared.folders.get(folder)  # a stage can have read each of its files
        if known is None:
            above = (folder, *_above(folder))
            known = declared.folders[folder] = (
                not declared.outputs.isdisjoint(above),
                not declared.inputs.isdisjoint(above),
            )
        in_output, in_input = known
        if in_output or path in declared.outputs or path in declared.above_outputs:
            return False
        return not find["carried"] or not (in_input or path in declared.inputs)

    def _is_ignored(self, find: UndeclaredFind) -> bool:
        """Whether ``.pivotignore`` names it: a place in the project."""
        path = _path_of(find["question"])
        is_outside = os.path.isabs(path) or pathlib.Path(path).parts[:1] == ("..",)
        is_place = "variable" not in find["question"] and not is_outside
        return is_place and self._ignored.is_ignored(path)


def _names_of(finds: list[UndeclaredFind], *, most: int | None = 3) -> str:
    names = dict.fromkeys(
        f"the environment variable {name}" if "variable" in find["question"] else name
        for find in finds
        if (name := _path_of(find["question"]))
    )
    rest = 0 if most is None else len(names) - most
    return ", ".join([*names][:most]) + (f" and {rest} more" if rest > 0 else "")


def _only_at_import(
    finds: Iterable[UndeclaredFind], *, most: int | None = 3
) -> Iterator[tuple[str, str, str]]:
    """Of ``finds`` those that only an import used whose module the stage does not reach: for the
    same modules together, their names, "it" or "them", and how it used them."""
    by_modules = dict[tuple[str, ...], list[UndeclaredFind]]()
    for find in finds:
        if "unreached" in find:
            by_modules.setdefault(tuple(find["unreached"]), []).append(find)
    for modules, used in by_modules.items():
        them = "it" if len(used) == 1 else "them"
        yield (
            _names_of(used, most=most),
            them,
            _ONLY_AT_IMPORT.format(modules=", ".join(modules), them=them),
        )


def _links_to(folder: str, walked: set[str]) -> dict[str, str]:
    """Each link on the way to ``folder``, itself one of them, and where it leads. Not one in
    ``walked``, which gets each place looked at: thousands of folders can lie behind one link."""
    places = [place for place in (folder, *_above(folder)) if place not in walked]
    walked.update(places)
    return {place: os.path.realpath(place) for place in places if os.path.islink(place)}


def _both_names(path: str) -> tuple[str, str]:
    """The absolute ``path`` as it is given, and where its links lead."""
    return os.path.normpath(path), os.path.realpath(path)


def _above(path: str) -> Iterator[str]:
    """Each folder above the absolute ``path``."""
    while (folder := os.path.dirname(path)) != path:
        yield folder
        path = folder


def asker(
    project_root: pathlib.Path, store: store_mod.WorkspaceStore, pipeline: registry.PipelineLike
) -> Asker | None:
    """The ``Asker`` of a command that decides what a run does; None with the setting off."""
    if not config.get_watch_undeclared():
        return None
    return Asker(project_root, store, pipeline, config.get_excused())
