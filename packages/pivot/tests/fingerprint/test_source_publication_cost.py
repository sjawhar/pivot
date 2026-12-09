from __future__ import annotations

import collections.abc
import dataclasses
import dis
import functools
import gc
import importlib.util
import inspect
import linecache
import pathlib
import sys
import threading
import types
import uuid
from typing import cast, final

import pytest
from tests.fingerprint import source_races

from pivot import discovery, loaded_source

# Opt out of the package-wide bootstrap of rewritten test modules: each sample below installs
# its own empty source state and loads every module through Pivot's real project loader.
_PIVOT_SOURCE_ISOLATION = True

_SOURCE = "def value():\n    return 7\n\n\nclass Worker:\n    VALUE = 7\n"
_FUNCTION = "def value():\n    return 7\n"
_CLASS = "class Worker:\n    VALUE = 7\n"
_SIZES = (0, 128, 1024)
# Fixed budgets for the work one update attempt may do beyond the same attempt beside no
# unrelated record. A bounded retirement step fits within them; one copy or scan of every one
# of 1024 unrelated records, or one probe of every one of 128 unrelated markers, does not.
_ENTRY_ALLOWANCE = 256
_PROBE_ALLOWANCE = 64
# Builtins that copy every entry of a sized argument.
_COPYING_BUILTINS = (dict, list, tuple, set, frozenset, sorted)


@dataclasses.dataclass
class _Work:
    """One source update attempt: entries builtins copied, loop entries taken, marker probes."""

    phase: str
    copied: int = 0
    visited: int = 0
    probes: int = 0
    publications: int = 0

    @property
    def entries(self) -> int:
        return self.copied + self.visited


type _Scenario = collections.abc.Callable[[_Environment], tuple[_Work, ...]]


def _helper_source_codes() -> dict[int, types.CodeType]:
    """The code of Pivot's source-state modules, by identity, nested code objects included."""
    pending = list[types.CodeType]()
    for name, module in tuple(sys.modules.items()):
        if name != loaded_source.__name__ and not name.startswith("pivot.source_"):
            continue
        for value in tuple(vars(module).values()):
            if not callable(value):
                continue
            function = inspect.unwrap(value)
            if isinstance(function, types.FunctionType) and function.__module__ == name:
                pending.append(function.__code__)
    codes = dict[int, types.CodeType]()
    while pending:
        code = pending.pop()
        if id(code) in codes:
            continue
        codes[id(code)] = code
        pending.extend(value for value in code.co_consts if isinstance(value, types.CodeType))
    return codes


@final
class _Observer:
    """Attribute Pivot's source-state work on this thread to the update attempt that does it.

    An attempt starts when the update generator yields its `_Update` and ends when the caller
    iterating it returns, so it holds the caller's preparation, the publication and the linecache
    reconciliation after it. The hooks read calls and loop steps; they replace no call, argument
    or result.
    """

    def __init__(self) -> None:
        self.codes = _helper_source_codes()
        self.bodies = dict[int, frozenset[int]]()
        for key, code in self.codes.items():
            instructions = tuple(dis.get_instructions(code))
            # The instruction after FOR_ITER runs once per entry a loop takes, not on exhaustion.
            self.bodies[key] = frozenset(
                following.offset
                for instruction, following in zip(instructions, instructions[1:], strict=False)
                if instruction.opname == "FOR_ITER"
            )
        self.thread = threading.get_ident()
        self.update_type = loaded_source._Update
        self.current: _Work | None = None
        self.update: loaded_source._Update | None = None
        self.owner: types.FrameType | None = None
        self.finished = list[_Work]()
        self.outside = _Work("outside updates")
        self.calls = 0

    def profile(self, frame: types.FrameType, event: str, arg: object) -> None:
        if id(frame.f_code) not in self.codes:
            return
        if event == "c_call":
            # A c_call event carries the builtin, not its argument, so `sys.getrefcount` reads
            # the count it reads without this profiler.
            if arg is sys.getrefcount and self.current is not None:
                self.current.probes += 1
            return
        if event != "return":
            return
        if isinstance(arg, self.update_type):
            # A second yield of an update means the previous candidate lost its publication.
            self._close(published=False)
            caller = frame.f_back
            self.current = _Work("<unknown>" if caller is None else caller.f_code.co_name)
            self.update = arg
            self.owner = caller
        elif frame is self.owner:
            self._close(published=self.update is not None and self.update.candidate is not None)

    def _close(self, *, published: bool) -> None:
        if self.current is not None:
            self.current.publications = int(published)
            self.finished.append(self.current)
        self.current = None
        self.update = None
        self.owner = None

    def call(self, _code: types.CodeType, _offset: int, function: object, argument: object) -> None:
        if threading.get_ident() != self.thread:
            return
        self.calls += 1
        work = self.outside if self.current is None else self.current
        if isinstance(function, types.GenericAlias):
            function = function.__origin__
        if any(function is builtin for builtin in _COPYING_BUILTINS):
            # CPython returns an exact tuple or frozenset passed to its own type unchanged.
            if (
                not (type(argument) is function and function in (tuple, frozenset))
                and isinstance(argument, collections.abc.Sized)
                and not isinstance(argument, (str, bytes, bytearray))
            ):
                work.copied += len(argument)
            return
        if not isinstance(function, (types.BuiltinFunctionType, types.MethodDescriptorType)):
            return
        bound = getattr(function, "__self__", None)
        receiver = argument if bound is None or isinstance(bound, types.ModuleType) else bound
        name = function.__name__
        copies = name == "copy" and isinstance(receiver, (dict, list, set))
        merges = name in ("union", "difference") and isinstance(receiver, (set, frozenset))
        if copies or merges:
            work.copied += len(cast("collections.abc.Sized", receiver))

    def instruction(self, code: types.CodeType, offset: int) -> None:
        if threading.get_ident() == self.thread and offset in self.bodies[id(code)]:
            work = self.outside if self.current is None else self.current
            work.visited += 1


def _helper_measure[T](
    call: collections.abc.Callable[[], T], *, outside_updates: bool = False
) -> tuple[T, tuple[_Work, ...]]:
    """Run `call` once under the observer, with automatic collection paused so that no
    finalizer adds work to the count."""
    gc.collect()
    observer = _Observer()
    tool = next(
        (candidate for candidate in range(6) if sys.monitoring.get_tool(candidate) is None), None
    )
    assert tool is not None, "every sys.monitoring tool id is in use"
    previous = sys.getprofile()
    enabled = gc.isenabled()
    gc.disable()
    sys.monitoring.use_tool_id(tool, "source publication work")
    try:
        sys.monitoring.register_callback(tool, sys.monitoring.events.CALL, observer.call)
        sys.monitoring.register_callback(
            tool, sys.monitoring.events.INSTRUCTION, observer.instruction
        )
        for key, code in observer.codes.items():
            events = sys.monitoring.events.CALL
            if observer.bodies[key]:
                events |= sys.monitoring.events.INSTRUCTION
            sys.monitoring.set_local_events(tool, code, events)
        sys.setprofile(observer.profile)
        result = call()
    finally:
        sys.setprofile(previous)
        for code in observer.codes.values():
            sys.monitoring.set_local_events(tool, code, sys.monitoring.events.NO_EVENTS)
        sys.monitoring.register_callback(tool, sys.monitoring.events.CALL, None)
        sys.monitoring.register_callback(tool, sys.monitoring.events.INSTRUCTION, None)
        sys.monitoring.free_tool_id(tool)
        if enabled:
            gc.enable()
    assert observer.calls > 0, "the operation reached no call in Pivot's source-state code"
    assert observer.current is None, "a source update attempt did not end"
    if outside_updates:
        assert not observer.finished, "a bulk read attempted a source update"
        return result, (observer.outside,)
    return result, tuple(observer.finished)


def _helper_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        loaded_source, "_state", loaded_source._Publication(loaded_source._Payload())
    )


@final
class _Environment:
    """An empty source state beside `count` unrelated modules that Pivot's loader recorded.

    Each unrelated module stays loaded, keeps its class (a live marker) and has a linecache
    pin. A module loaded and read before the state is emptied warms the loader's caches, so
    the state beside no unrelated module does the same target work as the others.
    """

    def __init__(self, root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.paths = list[pathlib.Path]()
        self.modules = list[types.ModuleType]()
        self.classes = list[type]()
        root.mkdir()
        _helper_reset(monkeypatch)
        warm = self.load("warm")
        assert loaded_source.getsource(warm.value) == _FUNCTION
        _helper_reset(monkeypatch)
        for index in range(count):
            module = self.load(f"filler_{index}")
            self.modules.append(module)
            self.classes.append(module.Worker)
        for module in self.modules:
            assert loaded_source.getsource(module.value) == _FUNCTION

    def prepare(self, stem: str) -> tuple[types.ModuleType, discovery._ProjectSourceLoader]:
        path = self.root / f"{stem}.py"
        path.write_text(_SOURCE)
        self.paths.append(path)
        name = f"publication_cost_{uuid.uuid4().hex}"
        loader = discovery._ProjectSourceLoader(name, str(path))
        spec = importlib.util.spec_from_file_location(name, path, loader=loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        self.monkeypatch.setitem(sys.modules, name, module)
        return module, loader

    def load(self, stem: str) -> types.ModuleType:
        module, loader = self.prepare(stem)
        loader.exec_module(module)
        return module

    def assert_fillers(self) -> None:
        """Every unrelated record, resident claim, marker and linecache pin is unchanged."""
        records = loaded_source.digests()
        objects = loaded_source._snapshot().objects
        data = _SOURCE.encode()
        lines = _SOURCE.splitlines(keepends=True)
        for module, cls in zip(self.modules, self.classes, strict=True):
            path = cast("str", module.__file__)
            entry = linecache.cache[path]
            assert len(entry) == 4 and entry[2] == lines, f"the pin of {path} changed"
            assert records[module.__name__] == source_races.text(pathlib.Path(path), data)
            assert objects[module.__name__] is module, f"the resident claim of {path} changed"
            assert module.Worker is cls, "an unrelated class must stay alive"
            function_witness = loaded_source.source_witness(module.value)
            class_witness = loaded_source.source_witness(cls)
            assert function_witness is not None and class_witness is not None
            assert str(class_witness.kind) == "marker", f"the marker of {path} was lost"
            assert function_witness.owner is not None
            assert function_witness.owner is class_witness.owner
            assert function_witness.loaded.data == class_witness.loaded.data == data
            assert loaded_source.getsource(module.value) == _FUNCTION
            assert loaded_source.getsource(cls) == _CLASS

    def cleanup(self) -> None:
        for path in self.paths:
            linecache.cache.pop(str(path), None)


def _helper_assert_target(module: types.ModuleType, value: int = 7) -> None:
    """The module's record, source, marker and owner identity are its last execution's."""
    source = _SOURCE.replace("7", str(value))
    path = pathlib.Path(cast("str", module.__file__))
    assert loaded_source.digests()[module.__name__] == source_races.text(path, source.encode())
    assert module.value() == value
    assert value == module.Worker.VALUE
    assert loaded_source.getsource(module.value) == _FUNCTION.replace("7", str(value))
    assert loaded_source.getsource(module.Worker) == _CLASS.replace("7", str(value))
    function_witness = loaded_source.source_witness(module.value)
    class_witness = loaded_source.source_witness(module.Worker)
    assert function_witness is not None and class_witness is not None
    assert str(class_witness.kind) == "marker"
    assert function_witness.owner is not None
    assert function_witness.owner is class_witness.owner
    assert function_witness.loaded.data == class_witness.loaded.data == source.encode()


def _helper_execute(environment: _Environment) -> tuple[_Work, ...]:
    module, loader = environment.prepare("target")
    before = loaded_source.source_revision()
    _, work = _helper_measure(functools.partial(loader.exec_module, module))
    assert loaded_source.source_revision() is not before
    assert loaded_source._snapshot().objects[module.__name__] is module
    published = {item.phase for item in work if item.publications}
    assert {"execution", "_claim", "_finish_execution"}.issubset(published), work
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    assert loaded_source.modules_without_one_run({path}) == set()
    return work


def _helper_reload(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    path = pathlib.Path(cast("str", module.__file__))
    loader = discovery._ProjectSourceLoader(module.__name__, str(path))
    path.write_text(_SOURCE.replace("7", "8"))
    loader.exec_module(module)
    # The first execution's code is dead now, so this claim also decides whether that run's
    # owner is alive before it compacts the run.
    path.write_text(_SOURCE.replace("7", "9"))
    _, work = _helper_measure(functools.partial(loader.exec_module, module))
    _helper_assert_target(module, 9)
    assert loaded_source.modules_without_one_run({str(path)}) == {module.__name__}
    return work


def _helper_transfer(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    replacement = types.ModuleType(module.__name__)
    vars(replacement).update(vars(module))
    environment.monkeypatch.setitem(sys.modules, module.__name__, replacement)
    before = loaded_source.source_revision()
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source.source_revision() is not before
    assert loaded_source._snapshot().objects[module.__name__] is replacement
    _helper_assert_target(replacement)
    return work


def _helper_adopt_ignored(environment: _Environment) -> tuple[_Work, ...]:
    module = types.ModuleType(f"ignored_{uuid.uuid4().hex}")
    environment.monkeypatch.setitem(sys.modules, module.__name__, module)
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source._snapshot().objects[module.__name__] is module
    assert module.__name__ not in loaded_source.digests()
    return work


def _helper_replace_with_ignored(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    assert path in linecache.cache
    replacement = types.ModuleType(module.__name__)
    environment.monkeypatch.setitem(sys.modules, module.__name__, replacement)
    before = loaded_source.source_revision()
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source.source_revision() is not before
    assert loaded_source._snapshot().objects[module.__name__] is replacement
    assert module.__name__ not in loaded_source.digests()
    assert loaded_source.digest(path) is None
    assert path not in linecache.cache, "the replaced record's pin must leave linecache"
    return work


def _helper_pin(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    path = cast("str", module.__file__)
    before = loaded_source.source_revision()
    source, work = _helper_measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    assert loaded_source.source_revision() is before
    assert [item.phase for item in work if item.publications] == ["_pin"], work
    entry = linecache.cache[path]
    assert len(entry) == 4 and entry[2] == _SOURCE.splitlines(keepends=True)
    _helper_assert_target(module)
    return work


def _helper_repair_pin(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    # Another reader of linecache can drop one file's entry; reading the source restores it.
    del linecache.cache[path]
    source, work = _helper_measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    entry = linecache.cache[path]
    assert len(entry) == 4 and entry[2] == _SOURCE.splitlines(keepends=True)
    _helper_assert_target(module)
    return work


def _helper_rescan(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    before = loaded_source._snapshot()
    _, work = _helper_measure(functools.partial(loaded_source.record_modules, [module.__name__]))
    assert loaded_source._snapshot() is before
    _helper_assert_target(module)
    return work


def _helper_reread(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    before = loaded_source._snapshot()
    source, work = _helper_measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    assert loaded_source._snapshot() is before
    return work


def _helper_serialize(environment: _Environment) -> tuple[_Work, ...]:
    module = environment.load("target")
    records, work = _helper_measure(loaded_source.digests, outside_updates=True)
    path = pathlib.Path(cast("str", module.__file__))
    assert records[module.__name__] == source_races.text(path, _SOURCE.encode())
    assert len(records) == len(environment.modules) + 1
    return work


def _helper_over_budget(empty: _Work, work: _Work) -> bool:
    return (
        work.entries > empty.entries + _ENTRY_ALLOWANCE
        or work.probes > empty.probes + _PROBE_ALLOWANCE
    )


def _helper_samples(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> list[tuple[_Work, ...]]:
    """Run `scenario` once beside each number of unrelated records, each from an empty state."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    samples = list[tuple[_Work, ...]]()
    for size in _SIZES:
        with monkeypatch.context() as patch:
            environment = _Environment(tmp_path / f"size_{size}", patch, size)
            try:
                samples.append(scenario(environment))
                environment.assert_fillers()
            finally:
                environment.cleanup()
    return samples


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_helper_execute, id="execution-ticket-claim-finish"),
        pytest.param(_helper_reload, id="reload-with-a-dead-run"),
        pytest.param(_helper_transfer, id="same-file-object-transfer"),
        pytest.param(_helper_adopt_ignored, id="new-ignored-resident"),
        pytest.param(_helper_replace_with_ignored, id="recorded-name-becomes-ignored"),
        pytest.param(_helper_pin, id="publish-one-pin"),
        pytest.param(_helper_repair_pin, id="restore-one-evicted-pin"),
    ],
)
def test_one_source_update_does_bounded_work_beside_unrelated_records(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> None:
    """A real update attempt copies, visits and probes no more beside 128 or 1024 unrelated
    modules, markers and pins than beside none, within a fixed allowance."""
    samples = _helper_samples(tmp_path, monkeypatch, scenario)
    phases = [[item.phase for item in sample] for sample in samples]
    assert phases[0], "the operation must reach a real source update"
    assert phases[1] == phases[0] and phases[2] == phases[0], phases
    over = [
        (size, empty, item)
        for size, sample in zip(_SIZES[1:], samples[1:], strict=True)
        for empty, item in zip(samples[0], sample, strict=True)
        if _helper_over_budget(empty, item)
    ]
    assert not over, (
        "a source update copied or visited entries, or probed markers, per unrelated record: "
        + f"{over}; every attempt by size: {dict(zip(_SIZES, samples, strict=True))}"
    )


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_helper_rescan, id="rescan-a-recorded-resident"),
        pytest.param(_helper_reread, id="reread-pinned-source"),
    ],
)
def test_a_source_operation_that_publishes_nothing_does_the_same_work_at_every_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> None:
    samples = _helper_samples(tmp_path, monkeypatch, scenario)
    assert not any(item.publications for sample in samples for item in sample), samples
    work = [[(item.phase, item.entries, item.probes) for item in sample] for sample in samples]
    assert work[1] == work[0] and work[2] == work[0], work


def test_a_real_loader_execution_publishes_observed_work_at_every_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The observer sees the loader's real publications and their work, so a bounded count is
    not an observer that saw nothing."""
    samples = _helper_samples(tmp_path, monkeypatch, _helper_execute)
    assert all(sum(item.publications for item in sample) >= 3 for sample in samples), samples
    assert all(sum(item.entries for item in sample) > 0 for sample in samples), samples


def test_full_record_serialization_is_counted_per_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serializing every record is output-sized work, and the observer counts it as such."""
    samples = _helper_samples(tmp_path, monkeypatch, _helper_serialize)
    entries = [sum(item.entries for item in sample) for sample in samples]
    assert all(count > size for count, size in zip(entries, _SIZES, strict=True)), entries
