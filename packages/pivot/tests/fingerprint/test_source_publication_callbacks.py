"""Cyclic GC can run a finalizer or a weakref callback at any allocation, also while a thread
publishes a module's source record. Such a callback can import through Pivot's loader or read
recorded source on that same thread.

Each case runs in its own interpreter and imports through Pivot's real project loader. It stops
the publishing thread where `loaded_source._claim` looks up the module's resident object before it
publishes (a profiler `c_call` of `sys.modules.get`), leaves one unreachable cycle there under
`gc.set_threshold(1, 1, 1)` and collects it. The callback:

- imports another module through Pivot's loader on the same thread;
- imports a module that another thread is importing, paused where Pivot's loader calls
  `loaded_source.record`: the callback waits on CPython's import lock for that module until a
  controller releases the other thread;
- reads `loaded_source.getsource` while a new import replaces a module's record, its file holds
  other code and `linecache` is empty.

One case needs no callback. A thread reads `loaded_source.getsource` of a function and pauses
where it enters `inspect.findsource` or `inspect.getblock`, while a new import replaces the
module's record, its file then holds other code and `linecache` is empty: the read returns the
bytes that function was compiled from.

Events order each schedule; the profiler keeps every real call and result, and a deadline only
reports a hang. Afterwards each case checks the public readers: records, digests, loaded source,
worker and stage snapshots, the token a worker compares, and prune.
"""

import functools
import gc
import importlib
import inspect
import json
import linecache
import pathlib
import subprocess
import sys
import threading
import types
import uuid
import weakref
from collections.abc import Callable
from typing import final

import pytest
import xxhash
from tests.fingerprint import source_races

from pivot import discovery, loaded_source

# Opt out of the package-wide assertion-rewrite source bootstrap: these tests isolate
# publication state and install their own real loaders.
_PIVOT_SOURCE_ISOLATION = True

# The bytes a later import of a module records in place of `source_races.SOURCE`.
_REPLACEMENT = b"def value():\n    return 2\n"
_KINDS = ["cyclic-finalizer", "weakref-callback"]
# Where a source read can pause before it extracts a block: `inspect.findsource`, which reads a
# file's lines through `linecache`, and `inspect.getblock`, which extracts a block from lines its
# caller selected.
_EXTRACTION = {
    inspect.findsource.__code__: "inspect.findsource",
    inspect.getblock.__code__: "inspect.getblock",
}


@final
class _Cycle:
    """An object only cyclic GC can free."""

    def __init__(self) -> None:
        self.cycle = self


@final
class _CyclicFinalizer:
    """An object only cyclic GC can free, whose finalizer runs `callback`."""

    def __init__(self, callback: Callable[[], None]) -> None:
        self.callback = callback
        self.cycle = self

    def __del__(self) -> None:
        self.callback()


@final
class _ClaimCallback:
    """Where `loaded_source._claim` first looks up module `name`'s resident object, before it
    publishes, have cyclic GC run `action` on the claiming thread from a finalizer or a weakref
    callback (`kind`), after `prepare`."""

    def __init__(
        self,
        kind: str,
        name: str,
        action: Callable[[], object],
        order: list[str],
        prepare: Callable[[], None] | None = None,
    ) -> None:
        self.kind = kind
        self.name = name
        self.action = action
        self.order = order
        self.prepare = prepare
        self.boundary = threading.Event()
        self.done = threading.Event()
        self.claimer: int | None = None
        self.at_boundary = False
        self.callers = list[bool]()
        self.results = list[object]()
        self.errors = list[BaseException]()
        self.references = list[weakref.ref[_Cycle]]()

    def observe(self, frame: types.FrameType, event: str, arg: object) -> None:
        if (
            event != "c_call"
            or self.boundary.is_set()
            or frame.f_code.co_name != "_claim"
            or frame.f_globals.get("__name__") != loaded_source.__name__
            or getattr(arg, "__self__", None) is not sys.modules
            or getattr(arg, "__name__", None) != "get"
            or getattr(frame.f_locals.get("module"), "__name__", None) != self.name
        ):
            return
        self.boundary.set()
        self.claimer = threading.get_ident()
        self.order.append("claim looks up its resident module")
        if self.prepare is not None:
            self.prepare()
        self.at_boundary = True
        try:
            gc.set_threshold(1, 1, 1)
            gc.enable()
            self._arm()
            gc.collect()
        finally:
            self.at_boundary = False

    def _arm(self) -> None:
        match self.kind:
            case "cyclic-finalizer":
                # Unreachable as soon as it is made: only cyclic GC can finalize it.
                _CyclicFinalizer(self.fire)
            case "weakref-callback":
                self.references.append(weakref.ref(_Cycle(), self._collected))
            case _:
                raise AssertionError(self.kind)

    def _collected(self, reference: weakref.ref[_Cycle]) -> None:
        self.fire()

    def fire(self) -> None:
        self.callers.append(self.at_boundary and threading.get_ident() == self.claimer)
        self.order.append(f"{self.kind} runs")
        try:
            self.results.append(self.action())
        except BaseException as error:
            self.errors.append(error)
        finally:
            self.done.set()

    def result(self) -> object:
        """What `action` returned, once it ran exactly once, inside the claim's lookup."""
        assert self.boundary.is_set(), "the claim never looked up its resident module"
        source_races.wait(self.done)
        if self.errors:
            raise self.errors[0]
        assert self.callers == [True], f"{self.kind} ran {self.callers}, not once in the claim"
        return self.results[0]


@final
class _PausedRecord:
    """Pause module `name`'s import where Pivot's source loader calls `loaded_source.record`:
    compiled, not recorded, its body not run, and CPython's import lock for `name` held."""

    def __init__(self, name: str, order: list[str]) -> None:
        self.name = name
        self.order = order
        self.paused = threading.Event()
        self.release = threading.Event()
        self.resident: types.ModuleType | None = None
        self.unexecuted = False

    def observe(self, frame: types.FrameType, event: str, arg: object) -> None:
        if (
            frame.f_code is not loaded_source.record.__code__
            or frame.f_locals.get("module") != self.name
        ):
            return
        if event == "return" and self.paused.is_set():
            self.order.append("held record returns")
            return
        caller = frame.f_back
        if (
            event != "call"
            or self.paused.is_set()
            or caller is None
            or caller.f_code is not discovery._ProjectSourceLoader.get_code.__code__
        ):
            return
        resident = sys.modules.get(self.name)
        self.resident = resident
        self.unexecuted = resident is not None and "value" not in vars(resident)
        self.order.append("held import calls record")
        self.paused.set()
        source_races.wait(self.release)


@final
class _CallbackImport:
    """A GC callback's import of `path`'s module, and the records it reads right after."""

    def __init__(self, path: pathlib.Path, order: list[str]) -> None:
        self.path = path
        self.order = order
        self.started = threading.Event()
        self.records = dict[str, str]()

    def run(self) -> types.ModuleType:
        self.order.append("callback import starts")
        self.started.set()
        module = importlib.import_module(self.path.stem)
        self.records = loaded_source.digests()
        self.order.append("callback import returns")
        return module

    def assert_whole(self, claimed: pathlib.Path) -> None:
        """Its import's record reached the callback at once; the claim it interrupted, wholly or
        not at all."""
        mine = source_races.text(self.path, source_races.SOURCE)
        assert self.records.get(self.path.stem) == mine, "the callback missed its import's record"
        interrupted = self.records.get(claimed.stem)
        whole = source_races.text(claimed, source_races.SOURCE)
        assert interrupted in (None, whole), f"the callback read part of a claim: {interrupted!r}"


@final
class _ExtractionGate:
    """Pause the reader thread once at an extraction boundary, preserving every call and result."""

    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.paused = threading.Event()
        self.release = threading.Event()
        self.writer_done = threading.Event()
        self.reader: threading.Thread | None = None
        self.continued_after_writer = list[bool]()
        self.pauses = list[int]()
        self.entered: str | None = None
        self.frame: types.FrameType | None = None

    def observe(self, frame: types.FrameType, event: str, arg: object) -> None:
        if threading.current_thread() is not self.reader:
            return
        if event == "return" and frame is self.frame:
            self.frame = None
            self.order.append(f"reader's {self.entered} returns")
            return
        entered = _EXTRACTION.get(frame.f_code)
        if event != "call" or entered is None or self.paused.is_set():
            return
        self.pauses.append(threading.get_ident())
        self.entered = entered
        self.frame = frame
        self.order.append(f"reader enters {entered}")
        self.paused.set()
        source_races.wait(self.release)
        self.continued_after_writer.append(self.writer_done.is_set())
        self.order.append("reader continues extraction")


def _project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *roles: str
) -> list[pathlib.Path]:
    """One module per role in `tmp_path`, holding `source_races.SOURCE`, that imports through
    Pivot's project loader from now on."""
    paths = [tmp_path / f"{role}_{uuid.uuid4().hex}.py" for role in roles]
    for path in paths:
        path.write_bytes(source_races.SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    discovery.install_user_code_loader(str(tmp_path))
    return paths


def _edit_without_lines(path: pathlib.Path, order: list[str]) -> None:
    """Leave other executable code in `path` and no cached lines, so that reading the file, not
    the recorded source, returns that code."""
    path.write_bytes(source_races.EDITED)
    linecache.clearcache()
    order.append("file holds other code and linecache is empty")


def _assert_authoritative(module: types.ModuleType, data: bytes, value: int) -> None:
    """Every public reader describes `data`, the bytes Pivot's loader compiled for `module`, while
    its file holds other code."""
    spec = module.__spec__
    assert spec is not None and type(spec.loader) is discovery._ProjectSourceLoader, spec
    name = module.__name__
    path = pathlib.Path(module.value.__code__.co_filename)
    path.write_bytes(source_races.EDITED)
    records = loaded_source.digests()
    assert records[name] == source_races.text(path, data), records.get(name)
    digest = xxhash.xxh64(data).hexdigest()
    assert loaded_source.digest(str(path)) == digest
    assert loaded_source.digest(str(path.resolve())) == digest
    assert loaded_source.getsource(module.value) == data.decode()
    assert module.value() == value
    assert loaded_source.digests_for_workers() == records
    assert loaded_source.stage_records() == (loaded_source.token(), None)
    loaded_source.set_coordinator(records)
    manifest = {f"func:{name}.value": "h"}
    trusted = loaded_source.check_stage(manifest, (), {name}, loaded_source.token(), None)
    assert trusted == ([], []), "a worker cannot trust the records the token names"
    loaded_source.prune()
    assert loaded_source.digests()[name] == records[name]


def _in_child(case: str, tmp_path: pathlib.Path, *arguments: str) -> list[str]:
    """Run case function `case` with `arguments` in a new interpreter, whose source records,
    import hooks and collector are its own, and return the order of its events."""
    program = (
        f"import sys\nsys.path[:] = {sys.path!r}\n"
        "import json, pathlib, pytest\n"
        "from tests.fingerprint import test_source_publication_callbacks as cases\n"
        "with pytest.MonkeyPatch.context() as patch:\n"
        f"    order = cases.{case}(pathlib.Path({str(tmp_path)!r}), patch, *{arguments!r})\n"
        "print(json.dumps(order))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=90, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stderr == "", done.stderr
    return json.loads(done.stdout)


def _import_during_record_claim(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> list[str]:
    claimed, imported = _project(tmp_path, monkeypatch, "claimed", "imported")
    order = list[str]()
    importer = _CallbackImport(imported, order)
    reentry = _ClaimCallback(kind, claimed.stem, importer.run, order)
    claim = functools.partial(importlib.import_module, claimed.stem)
    claiming = source_races.Call(functools.partial(source_races._profiled, reentry.observe, claim))
    with source_races._collector_restored():
        claimed_module = claiming.start().join()
        callback_module = reentry.result()
    assert callback_module is sys.modules[imported.stem]
    importer.assert_whole(claimed)
    _assert_authoritative(claimed_module, source_races.SOURCE, 1)
    _assert_authoritative(sys.modules[imported.stem], source_races.SOURCE, 1)
    return order


@pytest.mark.parametrize("kind", _KINDS)
def test_a_gc_callback_imports_through_pivots_loader_inside_a_record_claim(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Cyclic GC runs a finalizer or weakref callback where a claim looks up its resident module,
    before it publishes the import's record, and the callback imports another module through
    Pivot's loader on that thread. Neither import hangs; the callback reads its own import's record
    at once and the interrupted one wholly or not at all; both records stand."""
    order = _in_child(_import_during_record_claim.__name__, tmp_path, kind)
    assert order == [
        "claim looks up its resident module",
        f"{kind} runs",
        "callback import starts",
        "callback import returns",
    ]


def _import_of_a_module_another_thread_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> list[str]:
    held, claimed = _project(tmp_path, monkeypatch, "held", "claimed")
    order = list[str]()
    holder = _PausedRecord(held.stem, order)
    importer = _CallbackImport(held, order)
    reentry = _ClaimCallback(kind, claimed.stem, importer.run, order)
    hold = functools.partial(importlib.import_module, held.stem)
    holding = source_races.Call(functools.partial(source_races._profiled, holder.observe, hold))
    claim = functools.partial(importlib.import_module, claimed.stem)
    claiming = source_races.Call(functools.partial(source_races._profiled, reentry.observe, claim))
    with source_races._collector_restored():
        holding.start()
        try:
            source_races.wait(holder.paused)
            claiming.start()
            source_races.wait(importer.started)
            order.append("controller releases the held import")
        finally:
            holder.release.set()
        held_module = holding.join()
        claimed_module = claiming.join()
        callback_module = reentry.result()
    assert holder.unexecuted, "the held import paused after its module body ran"
    assert holder.resident is held_module is callback_module is sys.modules[held.stem]
    importer.assert_whole(claimed)
    _assert_authoritative(held_module, source_races.SOURCE, 1)
    _assert_authoritative(claimed_module, source_races.SOURCE, 1)
    return order


@pytest.mark.parametrize("kind", _KINDS)
def test_a_gc_callback_import_waits_for_another_threads_import_without_deadlock(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """Thread B imports `held` and pauses where Pivot's loader calls `record`, holding CPython's
    import lock for it. Thread A imports `claimed`; where its claim looks up the resident module,
    cyclic GC runs a callback that imports `held` and so waits for B, which a controller releases
    once that import starts. Both threads finish, and `held`'s record, loaded source and trust
    check describe the bytes B compiled."""
    order = _in_child(_import_of_a_module_another_thread_holds.__name__, tmp_path, kind)
    assert order == [
        "held import calls record",
        "claim looks up its resident module",
        f"{kind} runs",
        "callback import starts",
        "controller releases the held import",
        "held record returns",
        "callback import returns",
    ]


def _source_read_during_replacement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> list[str]:
    (path,) = _project(tmp_path, monkeypatch, "replaced")
    old = importlib.import_module(path.stem)
    original = old.value
    assert loaded_source.getsource(original) == source_races.SOURCE_TEXT
    # As a later import session does: a new module object for the same name and file.
    del sys.modules[path.stem]
    path.write_bytes(_REPLACEMENT)
    order = list[str]()
    read = functools.partial(loaded_source.getsource, original)
    edit = functools.partial(_edit_without_lines, path, order)
    reentry = _ClaimCallback(kind, path.stem, read, order, edit)
    load = functools.partial(importlib.import_module, path.stem)
    replacing = source_races.Call(functools.partial(source_races._profiled, reentry.observe, load))
    with source_races._collector_restored():
        replacement = replacing.start().join()
        seen = reentry.result()
    assert seen == source_races.SOURCE_TEXT, f"the earlier function's callback read {seen!r}"
    assert loaded_source.getsource(original) == source_races.SOURCE_TEXT
    assert replacement is not old
    _assert_authoritative(replacement, _REPLACEMENT, 2)
    return order


@pytest.mark.parametrize("kind", _KINDS)
def test_a_gc_callback_reads_recorded_source_while_a_record_is_replaced(
    tmp_path: pathlib.Path, kind: str
) -> None:
    """A new import of a module replaces its record. Where its claim looks up the resident module,
    the file holds other code and `linecache` is empty, and a GC callback reads the earlier
    function's loaded source: it gets exactly that function's recorded bytes. The earlier
    function keeps its source after publication, while every current reader describes the new
    import's bytes."""
    order = _in_child(_source_read_during_replacement.__name__, tmp_path, kind)
    assert order == [
        "claim looks up its resident module",
        "file holds other code and linecache is empty",
        f"{kind} runs",
    ]


def _source_read_across_a_replacement(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    (path,) = _project(tmp_path, monkeypatch, "retired")
    old = importlib.import_module(path.stem)
    original = old.value
    assert loaded_source.digests()[path.stem] == source_races.text(path, source_races.SOURCE)
    order = list[str]()
    gate = _ExtractionGate(order)
    read = functools.partial(loaded_source.getsource, original)
    reading = source_races.Call(functools.partial(source_races._profiled, gate.observe, read))
    gate.reader = reading.thread
    reading.start()
    try:
        source_races.wait(gate.paused)
        # As a later import session does: a new module object for the same name and file.
        del sys.modules[path.stem]
        path.write_bytes(_REPLACEMENT)
        replacement = importlib.import_module(path.stem)
        order.append("replacement import returns")
        replaced = loaded_source.digests()[path.stem]
        assert replaced == source_races.text(path, _REPLACEMENT), f"not replaced: {replaced!r}"
        _edit_without_lines(path, order)
        gate.writer_done.set()
        order.append("controller releases the reader")
    finally:
        gate.release.set()
        seen = reading.join()
    assert gate.pauses == [reading.thread.ident], f"the read paused {gate.pauses}, not once"
    assert gate.continued_after_writer == [True], (
        "the reader continued extraction before the writer finished replacing its source"
    )
    assert seen == source_races.SOURCE_TEXT, f"the earlier function's source read {seen!r}"
    assert original() == 1
    assert replacement is not old
    _assert_authoritative(replacement, _REPLACEMENT, 2)
    return order


def test_a_source_read_paused_before_extraction_keeps_the_earlier_functions_bytes(
    tmp_path: pathlib.Path,
) -> None:
    """A thread reads `loaded_source.getsource` of a module's function and pauses where it enters
    `inspect.findsource` (a getter that pins `linecache` lines has pinned them and not read them)
    or `inspect.getblock` (a getter has selected its lines and not extracted the block). Meanwhile
    a new import records the module's replacement, then the file holds other code and `linecache`
    is empty. The read returns the earlier function's recorded source, neither the replacement's
    nor the file's, and afterwards every reader describes the replacement."""
    order = _in_child(_source_read_across_a_replacement.__name__, tmp_path)
    entered = order[0].removeprefix("reader enters ")
    assert entered in ("inspect.findsource", "inspect.getblock"), order
    assert order == [
        f"reader enters {entered}",
        "replacement import returns",
        "file holds other code and linecache is empty",
        "controller releases the reader",
        "reader continues extraction",
        f"reader's {entered} returns",
    ]
