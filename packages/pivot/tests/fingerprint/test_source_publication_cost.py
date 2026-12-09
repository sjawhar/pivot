from __future__ import annotations

import collections.abc
import functools
import importlib.util
import linecache
import pathlib
import sys
import types
import uuid
from typing import cast, final

import immutables
import pytest
from tests.fingerprint import source_races, source_work

from pivot import discovery, loaded_source, source_types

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


type _Scenario = collections.abc.Callable[[_Environment], tuple[source_work.Work, ...]]


def _helper_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loaded_source, "_state", loaded_source._Publication(source_types.Payload()))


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
        objects = loaded_source.snapshot().objects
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


def _helper_execute(environment: _Environment) -> tuple[source_work.Work, ...]:
    module, loader = environment.prepare("target")
    before = loaded_source.source_revision()
    _, work = source_work.measure(functools.partial(loader.exec_module, module))
    assert loaded_source.source_revision() is not before
    assert loaded_source.snapshot().objects[module.__name__] is module
    published = {item.phase for item in work if item.publications}
    assert {"execution", "_claim", "_finish_execution"}.issubset(published), work
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    assert loaded_source.modules_without_one_run({path}) == set()
    return work


def _helper_reload(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    path = pathlib.Path(cast("str", module.__file__))
    loader = discovery._ProjectSourceLoader(module.__name__, str(path))
    path.write_text(_SOURCE.replace("7", "8"))
    loader.exec_module(module)
    # The first execution's code is dead now, so this claim also decides whether that run's
    # owner is alive before it compacts the run.
    path.write_text(_SOURCE.replace("7", "9"))
    _, work = source_work.measure(functools.partial(loader.exec_module, module))
    _helper_assert_target(module, 9)
    assert loaded_source.modules_without_one_run({str(path)}) == {module.__name__}
    return work


def _helper_transfer(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    replacement = types.ModuleType(module.__name__)
    vars(replacement).update(vars(module))
    environment.monkeypatch.setitem(sys.modules, module.__name__, replacement)
    before = loaded_source.source_revision()
    _, work = source_work.measure(
        functools.partial(loaded_source.record_modules, [module.__name__])
    )
    assert loaded_source.source_revision() is not before
    assert loaded_source.snapshot().objects[module.__name__] is replacement
    _helper_assert_target(replacement)
    return work


def _helper_adopt_ignored(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = types.ModuleType(f"ignored_{uuid.uuid4().hex}")
    environment.monkeypatch.setitem(sys.modules, module.__name__, module)
    _, work = source_work.measure(
        functools.partial(loaded_source.record_modules, [module.__name__])
    )
    assert loaded_source.snapshot().objects[module.__name__] is module
    assert module.__name__ not in loaded_source.digests()
    return work


def _helper_replace_with_ignored(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    assert path in linecache.cache
    replacement = types.ModuleType(module.__name__)
    environment.monkeypatch.setitem(sys.modules, module.__name__, replacement)
    before = loaded_source.source_revision()
    _, work = source_work.measure(
        functools.partial(loaded_source.record_modules, [module.__name__])
    )
    assert loaded_source.source_revision() is not before
    assert loaded_source.snapshot().objects[module.__name__] is replacement
    assert module.__name__ not in loaded_source.digests()
    assert loaded_source.digest(path) is None
    assert path not in linecache.cache, "the replaced record's pin must leave linecache"
    return work


def _helper_pin(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    path = cast("str", module.__file__)
    before = loaded_source.source_revision()
    source, work = source_work.measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    assert loaded_source.source_revision() is before
    assert [item.phase for item in work if item.publications] == ["_pin"], work
    entry = linecache.cache[path]
    assert len(entry) == 4 and entry[2] == _SOURCE.splitlines(keepends=True)
    _helper_assert_target(module)
    return work


def _helper_repair_pin(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    path = cast("str", module.__file__)
    # Another reader of linecache can drop one file's entry; reading the source restores it.
    del linecache.cache[path]
    source, work = source_work.measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    entry = linecache.cache[path]
    assert len(entry) == 4 and entry[2] == _SOURCE.splitlines(keepends=True)
    _helper_assert_target(module)
    return work


def _helper_rescan(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    before = loaded_source.snapshot()
    _, work = source_work.measure(
        functools.partial(loaded_source.record_modules, [module.__name__])
    )
    assert loaded_source.snapshot() is before
    _helper_assert_target(module)
    return work


def _helper_reread(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    _helper_assert_target(module)
    before = loaded_source.snapshot()
    source, work = source_work.measure(functools.partial(loaded_source.getsource, module.value))
    assert source == _FUNCTION
    assert loaded_source.snapshot() is before
    return work


def _helper_serialize(environment: _Environment) -> tuple[source_work.Work, ...]:
    module = environment.load("target")
    records, work = source_work.measure(loaded_source.digests, outside_updates=True)
    path = pathlib.Path(cast("str", module.__file__))
    assert records[module.__name__] == source_races.text(path, _SOURCE.encode())
    assert len(records) == len(environment.modules) + 1
    return work


def _helper_over_budget(empty: source_work.Work, work: source_work.Work) -> bool:
    return (
        work.entries > empty.entries + _ENTRY_ALLOWANCE
        or work.probes > empty.probes + _PROBE_ALLOWANCE
    )


def _helper_samples(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scenario: _Scenario
) -> list[tuple[source_work.Work, ...]]:
    """Run `scenario` once beside each number of unrelated records, each from an empty state."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    samples = list[tuple[source_work.Work, ...]]()
    for size in _SIZES:
        with monkeypatch.context() as patch:
            environment = _Environment(tmp_path / f"size_{size}", patch, size)
            try:
                samples.append(scenario(environment))
                environment.assert_fillers()
            finally:
                environment.cleanup()
    return samples


def _helper_assert_measured(samples: list[tuple[source_work.Work, ...]]) -> None:
    """The observer sized every copy form the operation ran, so no count stands in for one."""
    unmeasured = [
        (size, item.phase, form)
        for size, sample in zip(_SIZES, samples, strict=True)
        for item in sample
        for form in item.unmeasured
    ]
    assert not unmeasured, f"copy forms the observer could not size, by size: {unmeasured}"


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
    _helper_assert_measured(samples)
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
    _helper_assert_measured(samples)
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
    _helper_assert_measured(samples)
    entries = [sum(item.entries for item in sample) for sample in samples]
    assert all(count > size for count, size in zip(entries, _SIZES, strict=True)), entries


# A module of the source-state family whose functions each run one copy form over their
# arguments, so that the observer sees it as it sees Pivot's own code.
_CONTROL_SOURCE = """\
import immutables

ORIGINS = frozenset(range(1024))


class Holder:
    def __init__(self, mapping):
        self.mapping = mapping

    def duplicate(self):
        return dict(self.mapping)

    @staticmethod
    def duplicate_static(mapping):
        return dict(mapping)

    @classmethod
    def duplicate_class(cls, mapping):
        return dict(mapping)

    @property
    def duplicated(self):
        return dict(self.mapping)


def union(a, b):
    return a | b


def difference(a, b):
    return a - b


def intersection(a, b):
    return a & b


def symmetric_difference(a, b):
    return a ^ b


def merge_into(a, b):
    a |= b
    return a


def attribute(state, new_origins):
    return state.origins | new_origins


def closure(a, b):
    def merge():
        return a | b

    return merge()


def global_operand(b):
    return ORIGINS | b


def unpack_mapping(m):
    return {**m}


def unpack_keywords(m):
    return dict(**m)


def unpack_set(s):
    return {*s}


def unpack_list(x):
    return [*x]


def unpack_tuple(x):
    return (*x,)


def unpack_values(m):
    return [*m.values()]


def update(target, source):
    target.update(source)
    return target


def extend(target, source):
    target.extend(source)
    return target


def fromkeys(keys):
    return dict.fromkeys(keys)


def copy_list(x):
    return list(x)


def copy_dict(m):
    return dict(m)


def copy_set(s):
    return set(s)


def copy_frozenset(s):
    return frozenset(s)


def copy_sorted(x):
    return sorted(x)


def frozen(m):
    return immutables.Map(m)


def frozen_alias(m):
    return immutables.Map[int, None](m)


def frozen_update(m, other):
    return m.update(other)


def method(m):
    return Holder(m).duplicate()


def static_method(m):
    return Holder.duplicate_static(m)


def class_method(m):
    return Holder.duplicate_class(m)


def property_value(m):
    return Holder(m).duplicated


def visit(values):
    for _ in values:
        pass



def make():
    return ORIGINS


def opaque():
    return make() | make()


def opaque_update(target):
    target.update(make())
    return target


def unpack_arguments(x):
    return max(*x)


def unpack_tuple_arguments(x):
    values = tuple(x)
    return max(*values)


def copy_tuple(x):
    return tuple(x)


def combine(a, b):
    return a.union(b)
"""


def _helper_control_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """A throwaway module of the source-state family, observed as Pivot's own modules are."""
    module = types.ModuleType(f"pivot.source_control_{uuid.uuid4().hex}")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(_CONTROL_SOURCE, f"<{module.__name__}>", "exec"), vars(module))
    return module


def _helper_control_inputs() -> dict[str, object]:
    """Fresh arguments for the control forms, by name; each that is not empty has 1024 entries."""
    numbers = frozenset(range(1024))
    mapping = dict.fromkeys(numbers)
    return {
        "numbers": numbers,
        "no numbers": frozenset[int](),
        "mapping": mapping,
        "no mapping": dict[int, None](),
        "keywords": dict.fromkeys(map(str, numbers)),
        "state": types.SimpleNamespace(origins=numbers),
        "set": set[int](),
        "list": list[int](),
        "dict": dict[int, None](),
        "map": immutables.Map[int, None](),
        # Builtin iterators have no length and step in C, so no loop step of observed code
        # counts the entries a copy form takes from one.
        "numbers iterator": iter(numbers),
        "keys iterator": iter(mapping),
        "items iterator": iter(mapping.items()),
    }


def _helper_control_work(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...]
) -> source_work.Work:
    """The work one control function does over the named inputs, outside any update attempt."""
    module = _helper_control_module(monkeypatch)
    inputs = _helper_control_inputs()
    run = functools.partial(getattr(module, function), *(inputs[name] for name in arguments))
    _, (work,) = source_work.measure(run, outside_updates=True, expect_calls=False)
    return work


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        pytest.param("union", ("numbers", "no numbers"), id="frozenset-or"),
        pytest.param("difference", ("numbers", "no numbers"), id="frozenset-minus"),
        pytest.param("intersection", ("numbers", "no numbers"), id="frozenset-and"),
        pytest.param("symmetric_difference", ("numbers", "no numbers"), id="frozenset-xor"),
        pytest.param("merge_into", ("set", "numbers"), id="set-in-place-or"),
        pytest.param("union", ("mapping", "no mapping"), id="dict-or"),
        pytest.param("attribute", ("state", "no numbers"), id="attribute-chain-operand"),
        pytest.param("closure", ("numbers", "no numbers"), id="closure-cell-operand"),
        pytest.param("global_operand", ("no numbers",), id="global-operand"),
        pytest.param("unpack_mapping", ("mapping",), id="dict-unpacking"),
        pytest.param("unpack_keywords", ("keywords",), id="keyword-unpacking"),
        pytest.param("unpack_set", ("numbers",), id="set-unpacking"),
        pytest.param("unpack_list", ("numbers",), id="list-unpacking"),
        pytest.param("unpack_tuple", ("numbers",), id="tuple-unpacking"),
        pytest.param("unpack_values", ("mapping",), id="values-view-unpacking"),
        pytest.param("update", ("dict", "mapping"), id="dict-update"),
        pytest.param("update", ("set", "numbers"), id="set-update"),
        pytest.param("extend", ("list", "numbers"), id="list-extend"),
        pytest.param("fromkeys", ("numbers",), id="dict-fromkeys"),
        pytest.param("frozen", ("mapping",), id="immutable-map"),
        pytest.param("frozen_alias", ("mapping",), id="immutable-map-alias"),
        pytest.param("frozen_update", ("map", "mapping"), id="immutable-map-update"),
        pytest.param("method", ("mapping",), id="method"),
        pytest.param("static_method", ("mapping",), id="static-method"),
        pytest.param("class_method", ("mapping",), id="class-method"),
        pytest.param("property_value", ("mapping",), id="property"),
    ],
)
def test_the_observer_counts_each_copy_form_a_source_module_runs(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...]
) -> None:
    """One copy form over 1024 entries in code of the source-state family counts 1024."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert (work.copied, work.unmeasured) == (1024, []), work


def test_the_observer_counts_each_loop_step_a_source_module_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loop over 1024 entries in code of the source-state family counts 1024 steps, which the
    observer sees only when its profiler starts before its instruction events."""
    work = _helper_control_work(monkeypatch, "visit", ("numbers",))
    assert (work.copied, work.visited, work.unmeasured) == (0, 1024, []), work


@pytest.mark.parametrize(
    ("function", "arguments", "form"),
    [
        pytest.param("opaque", (), "opaque BINARY_OP |", id="operator-on-call-results"),
        pytest.param(
            "opaque_update", ("set",), "opaque_update CALL update", id="update-from-a-call-result"
        ),
    ],
)
def test_the_observer_reports_a_copy_form_whose_operand_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...], form: str
) -> None:
    """A copy form whose operand the observer cannot read is reported, not counted as zero."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert [entry.split(" ", 1)[1] for entry in work.unmeasured] == [form], work


@pytest.mark.parametrize(
    ("function", "arguments", "form"),
    [
        pytest.param(
            "unpack_list", ("keys iterator",), "unpack_list LIST_EXTEND", id="list-unpacking"
        ),
        pytest.param(
            "unpack_tuple", ("numbers iterator",), "unpack_tuple LIST_EXTEND", id="tuple-unpacking"
        ),
        pytest.param(
            "unpack_set", ("numbers iterator",), "unpack_set SET_UPDATE", id="set-unpacking"
        ),
        pytest.param("extend", ("list", "keys iterator"), "extend CALL extend", id="list-extend"),
        pytest.param("update", ("dict", "items iterator"), "update CALL update", id="dict-update"),
        pytest.param("update", ("set", "numbers iterator"), "update CALL update", id="set-update"),
        pytest.param(
            "fromkeys", ("numbers iterator",), "fromkeys CALL fromkeys", id="dict-fromkeys"
        ),
        pytest.param("copy_list", ("keys iterator",), "copy_list CALL list", id="list-constructor"),
        pytest.param(
            "copy_dict", ("items iterator",), "copy_dict CALL dict", id="dict-constructor"
        ),
        pytest.param("copy_set", ("numbers iterator",), "copy_set CALL set", id="set-constructor"),
        pytest.param(
            "copy_frozenset",
            ("numbers iterator",),
            "copy_frozenset CALL frozenset",
            id="frozenset-constructor",
        ),
        pytest.param("copy_sorted", ("keys iterator",), "copy_sorted CALL sorted", id="sorted"),
        pytest.param("frozen", ("items iterator",), "frozen CALL Map", id="immutable-map"),
    ],
)
def test_the_observer_reports_a_copy_form_that_consumes_a_builtin_iterator(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...], form: str
) -> None:
    """A copy form that takes all 1024 entries of a fresh builtin iterator, which has no length
    and steps in no observed loop, is reported, not counted as zero."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert [entry.split(" ", 1)[1] for entry in work.unmeasured] == [form], work


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        pytest.param("unpack_arguments", ("numbers",), id="call-unpacking"),
        pytest.param("unpack_tuple_arguments", ("numbers",), id="call-unpacking-a-tuple"),
    ],
)
def test_the_observer_counts_the_positional_arguments_a_call_unpacks(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...]
) -> None:
    """A call that unpacks 1024 positional arguments copies them into a tuple, unless they are a
    tuple already, which it takes as it is: there only the tuple constructor before it copies."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert (work.copied, work.unmeasured) == (1024, []), work


@pytest.mark.parametrize(
    ("function", "arguments", "form"),
    [
        pytest.param(
            "unpack_arguments",
            ("numbers iterator",),
            "unpack_arguments CALL_FUNCTION_EX",
            id="call-unpacking",
        ),
        pytest.param(
            "copy_tuple", ("keys iterator",), "copy_tuple CALL tuple", id="tuple-constructor"
        ),
        pytest.param(
            "combine", ("numbers", "numbers iterator"), "combine CALL union", id="frozenset-union"
        ),
        pytest.param(
            "frozen_alias", ("items iterator",), "frozen_alias CALL Map", id="immutable-map-alias"
        ),
        pytest.param(
            "frozen_update",
            ("map", "items iterator"),
            "frozen_update CALL update",
            id="immutable-map-update",
        ),
    ],
)
def test_the_observer_reports_each_other_form_that_consumes_a_builtin_iterator(
    monkeypatch: pytest.MonkeyPatch, function: str, arguments: tuple[str, ...], form: str
) -> None:
    """A call that unpacks a fresh builtin iterator's 1024 entries is reported, not counted as
    zero, and so is each form that shares a branch with the forms above: the tuple constructor,
    a combining method, and the immutable map's alias and update."""
    work = _helper_control_work(monkeypatch, function, arguments)
    assert [entry.split(" ", 1)[1] for entry in work.unmeasured] == [form], work
