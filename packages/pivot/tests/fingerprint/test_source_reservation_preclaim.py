from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pathlib
import sys
import types
import uuid
from typing import TYPE_CHECKING, cast, final, override

import pytest
from tests.fingerprint import source_races, source_work
from tests.fingerprint import test_source_publication_cost as cost_tests

from pivot import discovery, loaded_source, source_compilation, source_types

if TYPE_CHECKING:
    from collections.abc import Callable

# Opt out of the package-wide assertion-rewrite source bootstrap: these tests start from an empty
# source state and import through Pivot's real loaders.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")

# The update attempts of an exact project import, each published: its reservation, which holds
# the compilation, the recorder's claim, and the end of the execution.
_PRECLAIMED = [("execution", 1), ("_claim", 1), ("_finish_execution", 1)]
# The published phases of an import whose compiler takes the ticket of its execution's scope.
_TICKET = ["execution", "take_compile_ticket", "_claim", "_finish_execution"]
# The same, when `discovery._RecordingLoader` runs Pivot's loader inside its own execution, which
# that loader borrows: the wrapper's reservation and end come first and last.
_BORROWED = [
    "execution",
    "execution",
    "take_compile_ticket",
    "_claim",
    "_finish_execution",
    "_finish_execution",
]

type _Shape = Callable[
    [str, pathlib.Path, pytest.MonkeyPatch],
    tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]],
]
type _Hold = Callable[
    [discovery._ProjectSourceLoader, discovery._ProjectSourceLoader, types.ModuleType], None
]


def _helper_path(root: pathlib.Path, data: bytes) -> tuple[str, pathlib.Path]:
    """A new module name and its file in `root`, holding `data`."""
    name = f"reservation_preclaim_{uuid.uuid4().hex}"
    path = root / f"{name}.py"
    path.write_bytes(data)
    return name, path


def _helper_module(
    name: str, path: pathlib.Path, loader: importlib.abc.Loader, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    """The module object `loader` creates for `path`, in `sys.modules`, its body not run."""
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def test_an_exact_project_import_publishes_three_times_at_every_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reservation of an ordinary exact import holds its compilation as it publishes, so the
    import makes three update attempts, each published, beside 0, 128 or 1024 unrelated records."""
    samples = cost_tests._helper_samples(tmp_path, monkeypatch, cost_tests._helper_execute)
    attempts = [[(item.phase, item.publications) for item in sample] for sample in samples]
    assert attempts == [_PRECLAIMED] * len(cost_tests._SIZES), samples


@final
class _NestedGetCode:
    """At the first preparation of `module`'s code, write `source_races.NEW` to its file and call
    the same loader's public `get_code`, noting what the enclosing execution held before and after
    that call."""

    def __init__(
        self, loader: discovery._ProjectSourceLoader, module: types.ModuleType, path: pathlib.Path
    ) -> None:
        self.prepare = source_compilation.prepare_code
        self.loader = loader
        self.module = module
        self.path = path
        self.armed = True
        # (compilation_claimed, recorded) of the enclosing execution.
        self.held = list[tuple[bool, bool]]()
        self.claims = list[source_types.Identity | None]()
        self.bulk = list[str | None]()
        self.ran = list[bool]()
        self.recorded_since: bool | None = None
        self.nested: types.CodeType | None = None

    def __call__(
        self, code: types.CodeType, filename: str, name: str, data: bytes
    ) -> source_compilation.PreparedCode:
        if self.armed and name == self.module.__name__:
            self.armed = False
            self._nest(name)
        return self.prepare(code, filename, name, data)

    def _note(self, name: str, handle: source_types.Identity) -> None:
        state = loaded_source.snapshot()
        active = state.active[handle]
        self.held.append((active.compilation_claimed, active.recorded))
        self.claims.append(state.claims.get(name))
        self.bulk.append(loaded_source.digests().get(name))
        namespace = vars(self.module)
        self.ran.append("__builtins__" in namespace or "value" in namespace)

    def _nest(self, name: str) -> None:
        marker = loaded_source.record_marker(name)
        assert marker.invocation is not None, "the import must run in its own execution"
        self._note(name, marker.invocation)
        self.path.write_bytes(source_races.NEW)
        self.nested = self.loader.get_code(name)
        self._note(name, marker.invocation)
        self.recorded_since = loaded_source.recorded_since(name, marker)


def test_a_nested_public_get_code_during_preparation_gains_no_recorder_authority(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While an exact import prepares the code it compiled, the file changes and the same loader's
    public `get_code` compiles it again. That call takes no ticket and records nothing for the
    execution, which goes on to run and record the bytes it compiled first."""
    name, path = _helper_path(tmp_path, source_races.OLD)
    loader = discovery._ProjectSourceLoader(name, str(path))
    module = _helper_module(name, path, loader, monkeypatch)
    nested = _NestedGetCode(loader, module, path)
    monkeypatch.setattr(source_compilation, "prepare_code", nested)

    _, work = source_work.measure(functools.partial(loader.exec_module, module))

    assert [(item.phase, item.publications) for item in work] == [
        ("execution", 1),
        ("take_compile_ticket", 0),
        ("_claim", 1),
        ("_claim", 1),
        ("_finish_execution", 1),
    ], work
    assert nested.held == [(True, False), (True, False)], (
        "the reservation must hold the compilation, and the nested call must not record for it"
    )
    assert nested.claims == [None, None], "the nested call must not claim the module"
    assert nested.bulk == [None, None], "the nested call must not write the module's record"
    assert nested.recorded_since is False, "the nested call must not pass for the recorder"
    assert nested.ran == [False, False], "the module's body must not run before the import's"
    assert nested.nested is not None
    compiled = dict[str, object]()
    exec(nested.nested, compiled)
    value = cast("Callable[[], object]", compiled["value"])
    assert value() == "new", "the nested call must compile the edited file"
    assert path.read_bytes() == source_races.NEW
    assert module.value() == "old"
    assert loaded_source.digests()[name] == source_races.text(path, source_races.OLD)
    assert loaded_source.getsource(module.value) == source_races.OLD.decode()
    assert name in loaded_source.snapshot().claims, "the import must claim its module"


@final
class _ImportFirst:
    """An instance-level `get_code` with a `get_code(fullname)` signature, without `_reservation`,
    which imports `inner` and then compiles through the class's own `get_code`."""

    def __init__(
        self,
        loader: discovery._ProjectSourceLoader,
        inner: discovery._ProjectSourceLoader,
        inner_module: types.ModuleType,
    ) -> None:
        self.loader = loader
        self.inner = inner
        self.inner_module = inner_module

    def __call__(self, fullname: str) -> types.CodeType | None:
        self.inner.exec_module(self.inner_module)
        return discovery._ProjectSourceLoader.get_code(self.loader, fullname)


@final
class _CompileOuter:
    """At the first preparation of module `inner`'s code, call the public `get_code` of `outer`,
    whose execution encloses it, then write `source_races.NEW` to `outer`'s file."""

    def __init__(self, inner: str, outer: discovery._ProjectSourceLoader) -> None:
        self.prepare = source_compilation.prepare_code
        self.inner = inner
        self.outer = outer
        self.armed = True
        # Whether the outer execution held its compilation after the nested call.
        self.held = list[bool]()

    def __call__(
        self, code: types.CodeType, filename: str, name: str, data: bytes
    ) -> source_compilation.PreparedCode:
        if self.armed and name == self.inner:
            self.armed = False
            marker = loaded_source.record_marker(self.outer.name)
            assert marker.invocation is not None, "the outer import must be executing"
            discovery._ProjectSourceLoader.get_code(self.outer, self.outer.name)
            self.held.append(loaded_source.snapshot().active[marker.invocation].compilation_claimed)
            pathlib.Path(self.outer.path).write_bytes(source_races.NEW)
        return self.prepare(code, filename, name, data)


def test_a_nested_exact_import_hides_the_enclosing_compilations_ticket(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An outer import whose `get_code` is wrapped imports an inner module first. While the inner
    exact import prepares its code, the outer loader's public `get_code` compiles the outer file,
    which then changes. That call cannot take the outer execution's ticket: the outer compilation
    takes it and records the bytes the outer module runs."""
    outer_name, outer_path = _helper_path(tmp_path, source_races.OLD)
    inner_name, inner_path = _helper_path(tmp_path, source_races.SOURCE)
    outer = discovery._ProjectSourceLoader(outer_name, str(outer_path))
    inner = discovery._ProjectSourceLoader(inner_name, str(inner_path))
    outer_module = _helper_module(outer_name, outer_path, outer, monkeypatch)
    inner_module = _helper_module(inner_name, inner_path, inner, monkeypatch)
    monkeypatch.setattr(outer, "get_code", _ImportFirst(outer, inner, inner_module))
    hook = _CompileOuter(inner_name, outer)
    monkeypatch.setattr(source_compilation, "prepare_code", hook)

    outer.exec_module(outer_module)

    assert hook.held == [False], "a nested call took the enclosing execution's ticket"
    assert outer_module.value() == "new"
    assert loaded_source.digests()[outer_name] == source_races.text(outer_path, source_races.NEW)
    assert loaded_source.getsource(outer_module.value) == source_races.NEW.decode()
    assert inner_module.value() == 1
    assert loaded_source.digests()[inner_name] == source_races.text(inner_path, source_races.SOURCE)


class _OverridingLoader(discovery._ProjectSourceLoader):
    """A subclass whose `get_code` has a `get_code(fullname)` signature, without `_reservation`,
    and calls its base's."""

    @override
    def get_code(self, fullname: str) -> types.CodeType | None:  # pyright: ignore[reportIncompatibleMethodOverride] - an override without the private `_reservation` keyword
        return super().get_code(fullname)


class _PlainSubclass(discovery._ProjectSourceLoader):
    """A subclass that keeps its base's `get_code`."""


@final
class _InstanceGetCode:
    """An instance-level `get_code` with a `get_code(fullname)` signature, without `_reservation`,
    around the class's own."""

    def __init__(self, loader: discovery._ProjectSourceLoader) -> None:
        self.loader = loader

    def __call__(self, fullname: str) -> types.CodeType | None:
        return discovery._ProjectSourceLoader.get_code(self.loader, fullname)


def _helper_class_get_code(
    self: discovery._ProjectSourceLoader, fullname: str
) -> types.CodeType | None:
    """A replacement of the class's `get_code` with a `get_code(fullname)` signature, without
    `_reservation`, around the class's own."""
    return discovery._ProjectSourceLoader._exact_get_code(self, fullname)


def _helper_overriding_subclass(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    loader = _OverridingLoader(name, str(path))
    return loader, loader.exec_module


def _helper_plain_subclass(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    loader = _PlainSubclass(name, str(path))
    return loader, loader.exec_module


def _helper_instance_wrapper(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    loader = discovery._ProjectSourceLoader(name, str(path))
    monkeypatch.setattr(loader, "get_code", _InstanceGetCode(loader))
    return loader, loader.exec_module


def _helper_class_wrapper(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    monkeypatch.setattr(discovery._ProjectSourceLoader, "get_code", _helper_class_get_code)
    loader = discovery._ProjectSourceLoader(name, str(path))
    return loader, loader.exec_module


def _helper_delegation_no_execution_holds(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    loader = discovery._ProjectSourceLoader(name, str(path))
    return loader, functools.partial(loader.execute, delegation=source_types.Identity())


def _helper_recording_loader(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    loader = discovery._RecordingLoader(importlib.machinery.SourceFileLoader(name, str(path)))
    return loader, loader.exec_module


def _helper_proxied_exact_loader(
    name: str, path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[importlib.abc.Loader, Callable[[types.ModuleType], None]]:
    # The exact loader's own execution, with no explicit delegation, borrows the recorder's.
    exact = discovery._ProjectSourceLoader(name, str(path))
    loader = discovery._RecordingLoader(source_races.ProxyLoader(exact))
    return loader, loader.exec_module


@pytest.mark.parametrize(
    ("shape", "published"),
    [
        pytest.param(_helper_overriding_subclass, _TICKET, id="subclass-override"),
        pytest.param(_helper_plain_subclass, _TICKET, id="subclass-without-override"),
        pytest.param(_helper_instance_wrapper, _TICKET, id="instance-wrapper"),
        pytest.param(_helper_class_wrapper, _TICKET, id="class-wrapper"),
        pytest.param(
            _helper_delegation_no_execution_holds, _TICKET, id="delegation-no-execution-holds"
        ),
        pytest.param(_helper_recording_loader, _BORROWED, id="borrowed-by-the-recorder"),
        pytest.param(_helper_proxied_exact_loader, _BORROWED, id="borrowed-through-a-proxy"),
    ],
)
def test_every_other_compiler_takes_its_executions_ticket(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: _Shape,
    published: list[str],
) -> None:
    """A subclass, a wrapper with a `get_code(fullname)` signature, without `_reservation`, an
    explicit delegation and an execution that borrows the recorder's, explicitly or through a proxy,
    compile through `get_code(fullname)` and take the ticket of their execution's compiler scope;
    the module records the bytes it ran, also once its file holds other code."""
    name, path = _helper_path(tmp_path, source_races.SOURCE)
    loader, run = shape(name, path, monkeypatch)
    module = _helper_module(name, path, loader, monkeypatch)

    _, work = source_work.measure(functools.partial(run, module))

    assert [item.phase for item in work if item.publications] == published, work
    assert name in loaded_source.snapshot().claims, "the import must claim its module"
    path.write_bytes(source_races.EDITED)
    source_races.assert_owned(module, source_races.SOURCE)


def test_a_get_code_bound_to_another_loader_records_nothing_for_the_import(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loader whose `get_code` is another loader's bound method runs the code that loader
    compiles, and that compilation takes no ticket, so nothing records it for the import."""
    name, path = _helper_path(tmp_path, source_races.OLD)
    other_path = tmp_path / "other" / path.name
    other_path.parent.mkdir()
    other_path.write_bytes(source_races.NEW)
    loader = discovery._ProjectSourceLoader(name, str(path))
    other = discovery._ProjectSourceLoader(name, str(other_path))
    module = _helper_module(name, path, loader, monkeypatch)
    monkeypatch.setattr(loader, "get_code", other.get_code)

    loader.exec_module(module)

    assert module.value() == "new", "the import must run the code its get_code compiled"
    assert name not in loaded_source.snapshot().claims, "no recorder compiled the module's code"
    assert name not in loaded_source.digests()


def _helper_compile(
    loader: discovery._ProjectSourceLoader, module: types.ModuleType, handle: source_types.Identity
) -> None:
    code = discovery._ProjectSourceLoader._exact_get_code(
        loader, module.__name__, _reservation=handle
    )
    assert code is not None


def _helper_held(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    with loaded_source.execution(module, loader, executor=True, preclaim=True) as handle:
        _helper_compile(loader, module, handle)


def _helper_not_preclaimed(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    with loaded_source.execution(module, loader, executor=True) as handle:
        _helper_compile(loader, module, handle)


def _helper_not_reserved(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    with loaded_source.execution(module, loader, executor=False, preclaim=True) as handle:
        _helper_compile(loader, module, handle)


def _helper_another_loader(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    with loaded_source.execution(module, other, executor=True, preclaim=True) as handle:
        _helper_compile(loader, module, handle)


def _helper_another_thread(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    with loaded_source.execution(module, loader, executor=True, preclaim=True) as handle:
        source_races.Call(functools.partial(_helper_compile, loader, module, handle)).start().join()


def _helper_another_process(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    # The reservation reads as another process's, as one a fork left unrenewed would.
    with (
        loaded_source.execution(module, loader, executor=True, preclaim=True) as handle,
        pytest.MonkeyPatch.context() as patch,
    ):
        child = os.getpid() + 1
        patch.setattr(os, "getpid", lambda: child)
        _helper_compile(loader, module, handle)


def _helper_finished(
    loader: discovery._ProjectSourceLoader,
    other: discovery._ProjectSourceLoader,
    module: types.ModuleType,
) -> None:
    with loaded_source.execution(module, loader, executor=True, preclaim=True) as handle:
        pass
    _helper_compile(loader, module, handle)


@pytest.mark.parametrize(
    ("hold", "recorder"),
    [
        pytest.param(_helper_held, True, id="held"),
        pytest.param(_helper_not_preclaimed, False, id="not-preclaimed"),
        pytest.param(_helper_not_reserved, False, id="not-reserved"),
        pytest.param(_helper_another_loader, False, id="another-loader"),
        pytest.param(_helper_another_thread, False, id="another-thread"),
        pytest.param(_helper_another_process, False, id="another-process"),
        pytest.param(_helper_finished, False, id="finished"),
    ],
)
def test_an_explicit_reservation_records_only_where_it_holds_the_compilation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, hold: _Hold, recorder: bool
) -> None:
    """The class's own `get_code` given a reservation records as the recorder only for this
    loader's live, reserved execution in this process and on this thread whose reservation holds
    the compilation."""
    name, path = _helper_path(tmp_path, source_races.SOURCE)
    loader = discovery._ProjectSourceLoader(name, str(path))
    other = discovery._ProjectSourceLoader(name, str(path))
    module = _helper_module(name, path, loader, monkeypatch)

    hold(loader, other, module)

    assert (name in loaded_source.snapshot().claims) is recorder
    assert (name in loaded_source.digests()) is recorder


def test_an_explicit_reservation_leaves_the_compiler_ticket(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reservation that does not hold its compilation gives the class's own `get_code` no
    authority, and that call leaves the ticket of its execution's compiler scope untaken."""
    name, path = _helper_path(tmp_path, source_races.SOURCE)
    loader = discovery._ProjectSourceLoader(name, str(path))
    module = _helper_module(name, path, loader, monkeypatch)

    with (
        loaded_source.execution(module, loader, executor=True) as handle,
        loaded_source.compiler(handle, loader),
    ):
        _helper_compile(loader, module, handle)
        assert name not in loaded_source.snapshot().claims, "the call must not record"
        assert loaded_source.take_compile_ticket(loader), "the call must leave the ticket"
