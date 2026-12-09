from __future__ import annotations

import collections.abc
import contextlib
import copy
import gc
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import itertools
import json
import linecache
import operator
import os
import pathlib
import pickle
import py_compile
import subprocess
import sys
import threading
import types
import weakref
import zipfile
import zipimport
from importlib import _bootstrap_external
from typing import TYPE_CHECKING, Any, NamedTuple, cast, final, override

import cloudpickle
import pytest
import xxhash
import yaml
from tests import helpers, test_api
from tests.execution import test_worker_contracts, test_worker_skip_tiers
from tests.fingerprint import source_races, test_fingerprint, test_loaded_source

from pivot import (
    api,
    ast_utils,
    compose,
    decorators,
    discovery,
    fingerprint,
    loaded_source,
    project,
    skip,
)
from pivot import registry as pivot_registry
from pivot import types as pivot_types
from pivot.executor import worker
from pivot.storage import state
from pivot.storage import store as store_mod
from pivot.types import LockData, OutputMessage, StageResult, StageStatus

if TYPE_CHECKING:
    import multiprocessing as mp

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
_isolated_record = test_loaded_source._isolated_record
same_stat_project = test_fingerprint.same_stat_project

_ROUTES = ("project", "zip")
_OLD = b'def value():\n    return "old"\n'
_NEW = b'def value():\n    return "new"\n'
_REPLACEMENT = b'def replacement():\n    return "new"\n'
_NEW_ONLY = b'\n\ndef new_only():\n    return "new-only"\n'
_STAGE = b"from reload_helper import value\n\n\ndef stage():\n    return value()\n"
_NEW_ONLY_STAGE = b"from reload_helper import new_only\n\n\ndef stage():\n    return new_only()\n"


@final
class _Route:
    def __init__(self, root: pathlib.Path, name: str, route: str) -> None:
        self.name = name
        self.route = route
        self.archive = root / f"{name}.zip"
        self.path = root / f"{name}.py"
        if route == "zip":
            self.path = self.archive / f"{name}.py"

    def write(self, source: bytes) -> None:
        if self.route == "project":
            self.path.write_bytes(source)
            return
        with zipfile.ZipFile(self.archive, "w") as archive:
            archive.writestr(f"{self.name}.py", source)

    def loader(self) -> importlib.abc.Loader:
        if self.route == "project":
            return discovery._ProjectSourceLoader(self.name, str(self.path))
        importer = zipimport.zipimporter(str(self.archive))
        importer.invalidate_caches()
        return discovery._RecordingLoader(cast("importlib.abc.Loader", cast("object", importer)))

    def load(self, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
        monkeypatch.setitem(sys.modules, self.name, types.ModuleType(self.name))
        return source_races.import_with(self.name, self.loader(), str(self.path))

    def reload(
        self, module: types.ModuleType, monkeypatch: pytest.MonkeyPatch | None = None
    ) -> None:
        finder = source_races.ServingFinder(self.name, self.loader(), str(self.path))
        if monkeypatch is not None:
            with monkeypatch.context() as patch:
                patch.setattr(sys, "meta_path", [finder, *sys.meta_path])
                assert importlib.reload(module) is module
            return
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sys, "meta_path", [finder, *sys.meta_path])
            assert importlib.reload(module) is module

    def execute(self, module: types.ModuleType) -> None:
        loader = self.loader()
        spec = importlib.util.spec_from_loader(self.name, loader, origin=str(self.path))
        assert spec is not None
        spec.has_location = True
        module.__spec__ = spec
        module.__loader__ = loader
        module.__file__ = str(self.path)
        loader.exec_module(module)


def _helper_stage(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: bytes = _STAGE
) -> types.FunctionType:
    route = _Route(root, "reload_stage", "project")
    route.write(source)
    module = route.load(monkeypatch)
    return cast("types.FunctionType", module.stage)


class _Fingerprinted(NamedTuple):
    """Test-only evidence: one stage's manifest and the fingerprint scope that collected the
    source its walk actually selected, so the records the stage carries come from that selection
    and not from the manifest's hashes."""

    manifest: dict[str, str]
    scope: fingerprint.StageFingerprintScope


def _helper_fingerprint(stage: collections.abc.Callable[[], object]) -> _Fingerprinted:
    with fingerprint.stage_fingerprint_scope("reload/stage") as scope:
        manifest = fingerprint.get_stage_fingerprint(stage)
    return _Fingerprinted(manifest, scope)


def _helper_stage_records(stage: _Fingerprinted) -> tuple[str, dict[str, str] | None]:
    return loaded_source.stage_records(stage.manifest, stage.scope["source_evidence"].records)


def _helper_trust(stage: _Fingerprinted) -> tuple[list[str], list[str]]:
    token, carried = _helper_stage_records(stage)
    return loaded_source.check_stage(stage.manifest, (), (), token, carried)


def _helper_assert_selected(
    helper: _Route, stage: _Fingerprinted, selected: bytes, latest: bytes
) -> None:
    """The stage carries the readable record of the run whose code it reached, while the bulk
    record stays the latest run's."""
    assert helper.name not in _helper_native_unreadable(stage.manifest), stage.manifest
    token, carried = _helper_stage_records(stage)
    assert carried is not None, "the stage's own selection must travel with it"
    assert carried[helper.name] == source_races.text(helper.path, selected)
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, latest)
    assert loaded_source.check_stage(stage.manifest, (), (), token, carried) == ([], [])


def _helper_native_unreadable(manifest: dict[str, str]) -> set[str]:
    return skip.unreadable_source_modules(manifest)


def _helper_assert_readable(module: types.ModuleType, path: pathlib.Path, data: bytes) -> None:
    assert loaded_source.digests()[module.__name__] == source_races.text(path, data)
    assert loaded_source.digest(str(path)) == source_races.text(path, data).split("\0")[1]
    assert loaded_source.getsource(module.value) == _NEW.decode()


def _helper_assert_native_unreadable(helper: _Route, stage: _Fingerprinted, latest: bytes) -> None:
    """The stage's projection is unreadable; the bulk record stays the latest execution's."""
    assert helper.name in _helper_native_unreadable(stage.manifest), stage.manifest
    token, carried = _helper_stage_records(stage)
    assert carried is not None, "a stage-local unreadable projection must travel with the stage"
    assert loaded_source._record_fields(carried[helper.name])[1] == ""
    assert helper.name in loaded_source.check_stage(stage.manifest, (), (), token, carried)[1]
    latest_digest = loaded_source._record_fields(loaded_source.digests()[helper.name])[1]
    assert latest_digest == xxhash.xxh64(latest).hexdigest()


def _helper_assert_new_only_stage_stays_readable(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper: _Route,
    module: types.ModuleType,
) -> None:
    """A stage fingerprinted after a kept-code stage, reaching only B, is not contaminated."""
    stage = _helper_stage(root, monkeypatch, _NEW_ONLY_STAGE)
    assert stage() == "new-only"
    assert loaded_source.getsource(module.new_only) == _NEW_ONLY.decode().lstrip("\n")
    new_only = _helper_fingerprint(stage)
    assert f"func:{helper.name}.new_only" in new_only.manifest
    assert helper.name not in _helper_native_unreadable(new_only.manifest), new_only.manifest
    token, carried = _helper_stage_records(new_only)
    assert carried is not None
    assert carried[helper.name] == loaded_source.digests()[helper.name]
    assert loaded_source._record_fields(carried[helper.name])[1] != ""
    assert loaded_source.check_stage(new_only.manifest, (), (), token, carried) == ([], [])


@pytest.mark.parametrize("route", _ROUTES)
def test_fresh_source_object_is_readable(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_NEW)
    module = helper.load(monkeypatch)
    stage = _helper_stage(same_stat_project, monkeypatch)

    assert stage() == "new"
    _helper_assert_readable(module, helper.path, _NEW)
    assert loaded_source.getsource(module.value.__code__) == _NEW.decode()
    fresh = _helper_fingerprint(stage)
    assert f"func:{module.__name__}.value" in fresh.manifest
    _helper_assert_selected(helper, fresh, _NEW, _NEW)


class _Kept(NamedTuple):
    before: bytes
    after: bytes
    target: str
    stage_source: bytes
    expected_source: str


_FUNCTION_STAGES = (
    pytest.param(
        _Kept(
            _OLD,
            _REPLACEMENT + _NEW_ONLY,
            "value",
            b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
            _OLD.decode(),
        ),
        id="function-left-in-namespace",
    ),
    pytest.param(
        _Kept(
            _OLD,
            _REPLACEMENT + _NEW_ONLY,
            "value.__code__",
            b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
            _OLD.decode(),
        ),
        id="code-object",
    ),
    pytest.param(
        _Kept(_OLD, _NEW + _NEW_ONLY, "value", _STAGE, _OLD.decode()),
        id="external-from-import",
    ),
)
_KEPT_FUNCTIONS = (
    *_FUNCTION_STAGES,
    pytest.param(
        _Kept(
            b'class Worker:\n    def value(self):\n        return "old"\n',
            b'class Replacement:\n    def value(self):\n        return "new"\n' + _NEW_ONLY,
            "Worker.value",
            b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker().value()\n",
            '    def value(self):\n        return "old"\n',
        ),
        id="method-left-in-namespace",
    ),
)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("kept", _KEPT_FUNCTIONS)
def test_kept_function_code_reads_the_run_that_compiled_it(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    kept: _Kept,
) -> None:
    """A function keeps its code object's provenance: never the replacement run's lines."""
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(kept.before)
    module = helper.load(monkeypatch)
    target = operator.attrgetter(kept.target)(module)
    stage = _helper_stage(same_stat_project, monkeypatch, kept.stage_source)
    helper.write(kept.after)
    helper.reload(module)

    assert stage() == "old", "Python must retain the executable code this case exercises"
    assert loaded_source.getsource(target) == kept.expected_source
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, module)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("kept", _FUNCTION_STAGES)
def test_identical_stage_bodies_calling_kept_and_fresh_functions_have_different_manifests(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    kept: _Kept,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(kept.before)
    module = helper.load(monkeypatch)
    old_stage = _helper_stage(same_stat_project, monkeypatch, kept.stage_source)
    helper.write(kept.after)
    helper.reload(module)
    assert old_stage() == "old"
    old = _helper_fingerprint(old_stage)
    _helper_assert_selected(helper, old, kept.before, kept.after)
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, module)

    fresh_source = kept.before.replace(b'"old"', b'"new"')
    helper.write(fresh_source)
    helper.load(monkeypatch)
    fresh_stage = _helper_stage(same_stat_project, monkeypatch, kept.stage_source)
    assert fresh_stage() == "new"
    fresh = _helper_fingerprint(fresh_stage)
    _helper_assert_selected(helper, fresh, fresh_source, fresh_source)
    assert old.manifest != fresh.manifest, (
        "equal complete manifests must not certify stages that execute different helper code"
    )


_CLASS_A = b'class Worker:\n    def value(self):\n        return "old"\n'
_CLASS_NEW = b'class Worker:\n    def value(self):\n        return "new"\n'
_CLASS_B = b'class Replacement:\n    def value(self):\n        return "new"\n' + _NEW_ONLY
_KEPT_CLASS_STAGE = (
    b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker().value()\n"
)
_NEW_CLASS_STAGE = (
    b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Replacement().value()\n"
)
_MARK_STAGE = b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker.MARK\n"


@pytest.mark.parametrize("route", _ROUTES)
def test_kept_and_new_classes_read_the_runs_that_built_them(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """The class run A built and B kept reads A's lines; the class B built reads B's. Identical
    stage bodies over the kept class and a fresh module object's class get different
    manifests."""
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_CLASS_A)
    module = helper.load(monkeypatch)
    kept_stage = _helper_stage(same_stat_project, monkeypatch, _KEPT_CLASS_STAGE)
    helper.write(_CLASS_B)
    helper.reload(module)

    assert kept_stage() == "old", "Python must retain the class this case exercises"
    assert loaded_source.getsource(module.Worker) == _CLASS_A.decode(), (
        "a kept class must never borrow the replacement run's lines"
    )
    assert loaded_source.getsource(module.Worker.value) == (
        '    def value(self):\n        return "old"\n'
    )
    assert loaded_source.getsource(module.Replacement) == (
        'class Replacement:\n    def value(self):\n        return "new"\n'
    )
    kept = _helper_fingerprint(kept_stage)
    _helper_assert_selected(helper, kept, _CLASS_A, _CLASS_B)
    new_stage = _helper_stage(same_stat_project, monkeypatch, _NEW_CLASS_STAGE)
    assert new_stage() == "new"
    new = _helper_fingerprint(new_stage)
    _helper_assert_selected(helper, new, _CLASS_B, _CLASS_B)
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, module)

    helper.write(_CLASS_NEW)
    helper.load(monkeypatch)
    fresh_stage = _helper_stage(same_stat_project, monkeypatch, _KEPT_CLASS_STAGE)
    assert fresh_stage() == "new"
    fresh = _helper_fingerprint(fresh_stage)
    _helper_assert_selected(helper, fresh, _CLASS_NEW, _CLASS_NEW)
    assert kept.manifest != fresh.manifest, (
        "equal complete manifests must not certify stages that execute different classes"
    )


@pytest.mark.parametrize("route", _ROUTES)
def test_a_copied_class_namespace_keeps_its_markers_source_after_a_third_run(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    before = b'class X:\n    MARK = "A"\n'
    body = b'class Y:\n    MARK = "B"\n'
    copied = body + (
        b"\nfor name, value in vars(Y).items():\n"
        + b"    if name not in ('__dict__', '__weakref__'):\n"
        + b"        setattr(X, name, value)\n"
    )
    latest = b'class Later:\n    MARK = "C"\n'
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(before)
    module = helper.load(monkeypatch)
    original = module.X
    helper.write(copied)
    helper.reload(module)
    assert module.X is original
    assert vars(original)["__firstlineno__"] is vars(module.Y)["__firstlineno__"]
    helper.write(latest)
    helper.reload(module)
    loaded_source.prune()

    assert original.MARK == "B"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, latest)
    assert loaded_source.getsource(original) == body.decode()
    assert loaded_source.getsource(module.Later) == latest.decode()
    assert loaded_source.getsource(original) == body.decode()
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.X.MARK\n",
    )
    assert stage() == "B"
    _helper_assert_selected(helper, _helper_fingerprint(stage), copied, latest)


def _helper_bridge(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    bridge = types.ModuleType("reload_bridge")
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    return bridge


class _Marked(NamedTuple):
    source: bytes
    line: int
    text: str


_MARKED = (
    pytest.param(
        _Marked(b'class Worker:\n    mark = "old"\n', 1, 'class Worker:\n    mark = "old"\n'),
        id="plain-class",
    ),
    pytest.param(
        _Marked(
            b"import dataclasses\n\n\n"
            + b"@dataclasses.dataclass(slots=True)\n"
            + b'class Worker:\n    mark: str = "old"\n',
            4,
            '@dataclasses.dataclass(slots=True)\nclass Worker:\n    mark: str = "old"\n',
        ),
        id="dataclass-slots",
    ),
    pytest.param(
        _Marked(
            b'def keep(cls):\n    return cls\n\n\n@keep\nclass Worker:\n    mark = "old"\n',
            5,
            '@keep\nclass Worker:\n    mark = "old"\n',
        ),
        id="identity-decorator",
    ),
)
_INSTANCE_STAGE = (
    b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker().mark\n"
)


def _helper_assert_marked_class(helper: _Route, cls: type, marked: _Marked) -> None:
    """The class carries an exact int of its first line that is not the object CPython shares
    for that value, and its source is the bytes its run compiled."""
    marker = vars(cls)["__firstlineno__"]
    assert type(marker) is int
    assert marker == marked.line
    plain = dict[str, object]()
    exec(compile(marked.source, str(helper.path), "exec", dont_inherit=True), plain)
    compiled = vars(cast("type", plain["Worker"]))["__firstlineno__"]
    assert compiled is int(str(marked.line)), "CPython's own constant is its shared small int"
    assert marker is not compiled, "the marker must be its run's own object"
    assert loaded_source.getsource(cls) == marked.text


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("marked", _MARKED)
def test_a_class_compiled_once_carries_its_runs_own_marker_and_source(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    marked: _Marked,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(marked.source)
    first = cast("type", helper.load(monkeypatch).Worker)
    _helper_assert_marked_class(helper, first, marked)
    second = cast("type", helper.load(monkeypatch).Worker)
    _helper_assert_marked_class(helper, second, marked)
    assert vars(second)["__firstlineno__"] is not vars(first)["__firstlineno__"]

    stage = _helper_stage(same_stat_project, monkeypatch, _INSTANCE_STAGE)
    assert stage() == "old"
    _helper_assert_selected(helper, _helper_fingerprint(stage), marked.source, marked.source)


@final
class _DataReads:
    """A profile function that sees each `FileLoader.get_data` call, so a test knows which files
    an import read, not only which exist."""

    def __init__(self) -> None:
        self.paths = list[str]()
        self._code = _bootstrap_external.FileLoader.get_data.__code__

    def __call__(self, frame: types.FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is self._code:
            self.paths.append(cast("str", frame.f_locals["path"]))

    @contextlib.contextmanager
    def observing(self) -> collections.abc.Iterator[None]:
        previous = sys.getprofile()
        sys.setprofile(self)
        try:
            yield
        finally:
            sys.setprofile(previous)


def _helper_load_from_checked_bytecode(
    helper: _Route, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    """Import the project-route helper from checked-hash bytecode, and show the import read it."""
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    bytecode = importlib.util.cache_from_source(str(helper.path))
    py_compile.compile(
        str(helper.path),
        cfile=bytecode,
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
    )
    assert discovery._is_checked_hash_pyc(bytecode)
    reads = _DataReads()
    with reads.observing():
        module = helper.load(monkeypatch)
    assert bytecode in reads.paths, "the project loader must have read the checked-hash bytecode"
    return module


@pytest.mark.parametrize("marked", _MARKED)
def test_a_class_marker_survives_a_checked_hash_bytecode_read(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, marked: _Marked
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(marked.source)
    module = _helper_load_from_checked_bytecode(helper, monkeypatch)

    _helper_assert_marked_class(helper, cast("type", module.Worker), marked)


_SHARED_SLOT = (
    b'class Worker:\n    VALUE = 1\n    mark = "old"\n\n\n'
    + b"def value():\n    return Worker.VALUE is int('1')\n"
)


@pytest.mark.parametrize(
    ("route", "from_bytecode"),
    [
        pytest.param("project", False, id="project-source"),
        pytest.param("project", True, id="project-checked-bytecode"),
        pytest.param("zip", False, id="zip"),
    ],
)
def test_a_class_whose_first_line_equals_its_own_constant_keeps_that_constants_identity(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    from_bytecode: bool,
) -> None:
    """CPython may share one constant slot between a class's first line and a body constant of
    the same value. Recording leaves that body's code as compiled: the constant keeps CPython's
    shared small int, as plain compilation gives it, and a module object that ran once keeps
    its readable source."""
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_SHARED_SLOT)
    module = (
        _helper_load_from_checked_bytecode(helper, monkeypatch)
        if from_bytecode
        else helper.load(monkeypatch)
    )
    plain = dict[str, object]()
    exec(compile(_SHARED_SLOT, str(helper.path), "exec", dont_inherit=True), plain)

    assert cast("collections.abc.Callable[[], bool]", plain["value"])() is True, (
        "plain compilation's identity"
    )
    assert module.value() is True, "recording must not change an ordinary class constant"
    assert vars(module.Worker)["VALUE"] is int("1")
    stage = _helper_stage(same_stat_project, monkeypatch, _INSTANCE_STAGE)
    assert stage() == "old"
    _helper_assert_selected(helper, _helper_fingerprint(stage), _SHARED_SLOT, _SHARED_SLOT)


_SUBSTITUTE = {
    "decorator": (
        "import reload_bridge\n\n\n"
        + "def substitute(cls):\n"
        + "    return {returned}\n\n\n"
        + "@substitute\n"
        + "class Worker:\n"
        + "    MARK = {mark}\n"
    ),
    "metaclass": (
        "import reload_bridge\n\n\n"
        + "class Substitute(type):\n"
        + "    def __new__(mcs, name, bases, namespace):\n"
        + "        return {returned}\n\n\n"
        + "class Worker(metaclass=Substitute):\n"
        + "    MARK = {mark}\n"
    ),
}
_BUILD = {"decorator": "cls", "metaclass": "super().__new__(mcs, name, bases, namespace)"}
_CLASS_START = {"decorator": "@substitute", "metaclass": "class Worker"}


def _helper_substitute(mechanism: str, returned: str, mark: str) -> str:
    return _SUBSTITUTE[mechanism].format(returned=returned, mark=mark)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("mechanism", sorted(_SUBSTITUTE))
def test_a_class_a_recorded_earlier_run_built_keeps_that_runs_source_when_returned_again(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    mechanism: str,
) -> None:
    """Two module objects each run once. The later one's decorator or metaclass returns the
    earlier one's class, laid out at the same line: its source stays the earlier run's."""
    bridge = _helper_bridge(monkeypatch)
    helper = _Route(same_stat_project, "reload_helper", route)
    built = _helper_substitute(mechanism, _BUILD[mechanism], '"old"')
    helper.write(built.encode())
    earlier = helper.load(monkeypatch)
    text = built[built.index(_CLASS_START[mechanism]) :]
    assert loaded_source.getsource(earlier.Worker) == text
    expected = _helper_fingerprint(_helper_stage(same_stat_project, monkeypatch, _MARK_STAGE))
    vars(bridge)["previous"] = earlier.Worker
    later_source = (
        _helper_substitute(mechanism, "reload_bridge.previous", '"new"').encode() + _NEW_ONLY
    )
    helper.write(later_source)
    later = helper.load(monkeypatch)

    assert later.Worker is earlier.Worker
    assert loaded_source.getsource(later.Worker) == text, "never the later run's lines"
    stage = _helper_stage(same_stat_project, monkeypatch, _MARK_STAGE)
    assert stage() == "old"
    returned = _helper_fingerprint(stage)
    assert returned.manifest == expected.manifest
    _helper_assert_selected(helper, returned, built.encode(), later_source)
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, later)


_REBUILD = (
    "def rebuild(cls):\n"
    + "    namespace = dict(vars(cls))\n"
    + "    {change}\n"
    + '    namespace.pop("__dict__", None)\n'
    + '    namespace.pop("__weakref__", None)\n'
    + "    return type(cls)(cls.__name__, cls.__bases__, namespace)\n\n\n"
    + "@rebuild\n"
    + "class Worker:\n"
    + '    MARK = "new"\n'
)
_MARKER_CHANGES = {
    "removed": 'del namespace["__firstlineno__"]',
    "plain-int": 'namespace["__firstlineno__"] = int(str(namespace["__firstlineno__"]))',
}

_NO_FIRSTLINE_SOURCES = {
    "same-module-assignment": (
        b'class Worker:\n    MARK = "new"\n\n' + b"Worker.__module__ = Worker.__module__\n"
    ),
    "rebuilt-namespace": _REBUILD.format(change=_MARKER_CHANGES["removed"]).encode(),
    "factory": (
        b"def make():\n"
        + b'    return type("Worker", (), {"__module__": __name__, "MARK": "new"})\n\n\n'
        + b"Worker = make()\n"
    ),
}

_INVALID_MARKERS = {
    "equal-plain-int": _MARKER_CHANGES["plain-int"],
    "foreign-line": 'namespace["__firstlineno__"] = 1000000',
    "not-an-int": 'namespace["__firstlineno__"] = "not a line"',
}

_SHARED_EMPTY = b'class Worker:\n    VALUE = 1\n    mark = "old"\n'
_SHARED_QUALNAME = (
    b'class Worker:\n    __qualname__ = "Exported"\n    VALUE = 1\n    mark = "old"\n'
)
_SHARED_AFTER = _SHARED_EMPTY.replace(b'"old"', b'"new"') + _NEW_ONLY


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("change", sorted(_INVALID_MARKERS))
def test_a_class_without_marker_evidence_is_unreadable_on_its_first_run_and_after_reload(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    change: str,
) -> None:
    """The marker rule applies before a reload too; a private marker's value is no proof."""
    helper = _Route(same_stat_project, "reload_helper", route)
    source = _REBUILD.format(change=_INVALID_MARKERS[change]).encode() + _NEW_ONLY
    helper.write(source)
    module = helper.load(monkeypatch)
    stage = _helper_stage(same_stat_project, monkeypatch, _MARK_STAGE)

    assert stage() == "new"
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)
    _helper_assert_native_unreadable(helper, _helper_fingerprint(stage), source)

    after = source.replace(b'"new"', b'"after"')
    helper.write(after)
    helper.reload(module)
    assert stage() == "after"
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)
    _helper_assert_native_unreadable(helper, _helper_fingerprint(stage), after)
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, module)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("after", [_NEW_ONLY, _SHARED_AFTER], ids=["kept", "redefined"])
@pytest.mark.parametrize(
    "source", [_SHARED_EMPTY, _SHARED_QUALNAME], ids=["plain", "body-qualname"]
)
def test_an_unmarked_shared_slot_class_becomes_unreadable_after_its_module_runs_again(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    after: bytes,
    source: bytes,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    loaded_source.prune()

    assert vars(module.Worker)["VALUE"] is int("1")
    assert loaded_source.getsource(module.Worker) == source.decode()
    stage = _helper_stage(same_stat_project, monkeypatch, _INSTANCE_STAGE)
    assert stage() == "old"
    _helper_assert_selected(helper, _helper_fingerprint(stage), source, source)

    helper.write(after)
    helper.reload(module)
    loaded_source.prune()
    assert vars(module.Worker)["VALUE"] is int("1")
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)
    _helper_assert_native_unreadable(helper, _helper_fingerprint(stage), after)
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, module)


_UNRELATED_FILE = b'def value():\n    return "file text"\n'
_UNKNOWN_CODE = b'def value():\n    return "compiled A"\n'


def test_unknown_code_compiled_under_an_unrelated_files_name_takes_the_native_unreadable_path(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No recorder saw this function compile and no initial verification proves its bytes: the
    name of an existing file, which holds other code at the same line, never supplies its
    source."""
    unrelated = same_stat_project / "unrelated.py"
    unrelated.write_bytes(_UNRELATED_FILE)
    name = "unknown_helper"
    module = types.ModuleType(name)
    module.__file__ = str(unrelated)
    exec(compile(_UNKNOWN_CODE, str(unrelated), "exec", dont_inherit=True), vars(module))
    monkeypatch.setitem(sys.modules, name, module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from unknown_helper import value\n\n\ndef stage():\n    return value()\n",
    )

    assert stage() == "compiled A"
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    unknown = _helper_fingerprint(stage)
    assert name in _helper_native_unreadable(unknown.manifest), unknown.manifest
    token, carried = _helper_stage_records(unknown)
    assert carried is not None, "the stage's unreadable projection must travel with it"
    assert loaded_source._record_fields(carried[name])[1] == ""
    assert name in loaded_source.check_stage(unknown.manifest, (), (), token, carried)[1]


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("original_loader", ["untrusted", "pre-recorder"])
def test_kept_code_without_compilation_provenance_takes_the_native_unreadable_path(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    original_loader: str,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    first_loader: importlib.abc.Loader
    if original_loader == "untrusted":
        first_loader = discovery._RecordingLoader(_UnrecordedLoader(str(helper.path), _OLD))
    elif route == "project":
        first_loader = importlib.machinery.SourceFileLoader(helper.name, str(helper.path))
    else:
        first_loader = cast(
            "importlib.abc.Loader", cast("object", zipimport.zipimporter(str(helper.archive)))
        )
    monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
    module = source_races.import_with(helper.name, first_loader, str(helper.path))
    stage = _helper_stage(same_stat_project, monkeypatch)
    helper.write(_REPLACEMENT + _NEW_ONLY)
    helper.reload(module)

    assert stage() == "old"
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    unknown = _helper_fingerprint(stage)
    _helper_assert_native_unreadable(helper, unknown, _REPLACEMENT + _NEW_ONLY)
    _helper_assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, module)


@final
class _UnrecordedLoader(importlib.abc.Loader):
    def __init__(self, path: str, source: bytes) -> None:
        self.path = path
        self.source = source

    @override
    def exec_module(self, module: types.ModuleType) -> None:
        exec(compile(self.source, self.path, "exec", dont_inherit=True), vars(module))


_PARTIAL_A = b'# Run A defines only the class the later run keeps.\nclass C:\n    MARK = "old"\n'
_PARTIAL_B = (
    b'if "C" not in globals():\n    class C:\n        MARK = "new"\n\n\n'
    + b'def fresh():\n    return "fresh"\n\n\n'
    + b"def use(cls):\n    return cls.MARK\n"
)
_PARTIAL_STAGE = (
    b"import functools\n\nimport reload_helper\n\n"
    + b"FRESH = reload_helper.fresh\n"
    + b"P = functools.partial(reload_helper.use, reload_helper.C)\n\n\n"
    + b'def stage():\n    return FRESH() + ":" + P()\n'
)


class _CacheCase(NamedTuple):
    before: bytes
    after: bytes
    stage: bytes
    bind_before_reload: bool
    readable_after: tuple[tuple[str, str], ...]


_CACHE_CASES = {
    "function": _CacheCase(_OLD, _NEW, _STAGE, True, (("value", _NEW.decode()),)),
    "class": _CacheCase(
        _CLASS_A,
        _CLASS_NEW,
        _KEPT_CLASS_STAGE,
        False,
        (
            ("Worker", _CLASS_NEW.decode()),
            ("Worker.value", '    def value(self):\n        return "new"\n'),
        ),
    ),
    "shared-slot": _CacheCase(_SHARED_EMPTY, _SHARED_AFTER, _INSTANCE_STAGE, False, ()),
    **{
        name: _CacheCase(source.replace(b'"new"', b'"old"'), source, _MARK_STAGE, False, ())
        for name, source in _NO_FIRSTLINE_SOURCES.items()
    },
    # B keeps A's class. FRESH sorts before P, so the walk reaches the helper's file first
    # through B's code; P's form labels the class by its definition name only, and no replayed
    # read covers the class body.
    "partial-class": _CacheCase(
        _PARTIAL_A,
        _PARTIAL_B,
        _PARTIAL_STAGE,
        False,
        (("fresh", 'def fresh():\n    return "fresh"\n'),),
    ),
}


def _helper_cache_process(root: str, route: str, phase: str, case_name: str) -> None:
    case = _CACHE_CASES[case_name]
    directory = pathlib.Path(root)
    state_dir = directory / ".pivot"
    state_dir.mkdir(exist_ok=True)
    with state.StateDB(state_dir):
        pass
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(project, "_project_root_cache", directory)
        monkeypatch.setattr(fingerprint, "_producing_state_dir", lambda: state_dir)
        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        helper = _Route(directory, "reload_helper", route)
        stage: types.FunctionType | None = None
        if phase == "fresh":
            module = helper.load(monkeypatch)
            stage_module = _Route(directory, "reload_stage", "project").load(monkeypatch)
            stage = cast("types.FunctionType", stage_module.stage)
        else:
            helper.write(case.before)
            module = helper.load(monkeypatch)
            if phase == "hybrid" and case.bind_before_reload:
                stage = _helper_stage(directory, monkeypatch, case.stage)
            if phase != "once":
                helper.write(case.after)
                helper.reload(module)
            if phase == "redefined":
                assert loaded_source.digests()[helper.name] == source_races.text(
                    helper.path, case.after
                )
                for target, expected in case.readable_after:
                    assert loaded_source.getsource(operator.attrgetter(target)(module)) == expected
        if case_name in _NO_FIRSTLINE_SOURCES:
            assert "__firstlineno__" not in vars(module.Worker)
        if stage is None:
            stage = _helper_stage(directory, monkeypatch, case.stage)
        value = stage()
        with fingerprint.stage_fingerprint_scope("reload/stage") as scope:
            cached = fingerprint.get_stage_fingerprint_cached("reload/stage", stage)
        reused = not any(fingerprint._pending_manifest_writes.values())
        trust = _helper_trust(_Fingerprinted(cached, scope))
        fingerprint.flush_ast_hash_cache()
        fingerprint.flush_manifest_cache()
        fingerprint._close_state_db()
        with state.StateDB(state_dir, readonly=True) as database:
            stored = database.get_raw(fingerprint._make_manifest_cache_key("reload/stage", stage))
        hit = fingerprint._try_manifest_cache_hit("reload/stage", stage)
        # A fresh walk must not read the persistent AST rows the cache hit just used: an old
        # AST hash filed under B's latest digest would otherwise make both sides equally wrong.
        fingerprint._close_state_db()
        fingerprint._hash_function_ast_cache.clear()
        with monkeypatch.context() as uncached:
            uncached.setattr(fingerprint, "_get_state_db", lambda: None)
            complete = fingerprint.get_stage_fingerprint(stage)
        print(
            json.dumps(
                {
                    "value": value,
                    "manifest": cached,
                    "uncached": complete,
                    "hit": hit,
                    "trust": trust,
                    "stored": stored is not None,
                    "reused": reused,
                }
            )
        )
        fingerprint._pending_ast_writes.clear()
        fingerprint._pending_manifest_writes.clear()
        fingerprint._close_state_db()


def _helper_run_cache_process(
    root: pathlib.Path, route: str, phase: str, case: str
) -> dict[str, Any]:
    program = (
        "import sys\n"
        + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
        + "from tests.fingerprint import test_reload_source as tests\n"
        + f"tests._helper_cache_process({str(root)!r}, {route!r}, {phase!r}, {case!r})\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return cast("dict[str, Any]", json.loads(done.stdout))


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("case", ["function", "class"])
def test_fully_redefined_reload_matches_a_fresh_process_and_remains_reusable(
    tmp_path: pathlib.Path, route: str, case: str
) -> None:
    """Row 12: new bytes redefine every function, class and method the stage reaches."""
    reloaded = _helper_run_cache_process(tmp_path, route, "redefined", case)
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", case)

    assert reloaded["value"] == fresh["value"] == "new"
    assert reloaded["stored"], "the reloaded process must store the stage's manifest"
    assert fresh["reused"], "a fresh process must reuse the reloaded process's manifest"
    assert reloaded["manifest"] == reloaded["uncached"] == fresh["uncached"]
    assert fresh["manifest"] == fresh["uncached"] == fresh["hit"]
    assert reloaded["trust"] == fresh["trust"] == [[], []]


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("case", sorted(_NO_FIRSTLINE_SOURCES))
def test_a_class_without_a_first_line_keeps_its_structural_hash_across_reload_and_processes(
    tmp_path: pathlib.Path, route: str, case: str
) -> None:
    once = _helper_run_cache_process(tmp_path, route, "once", case)
    reloaded = _helper_run_cache_process(tmp_path, route, "redefined", case)
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", case)

    assert once["value"] == "old"
    assert reloaded["value"] == fresh["value"] == "new"
    assert once["trust"] == reloaded["trust"] == fresh["trust"] == [[], []]
    assert once["manifest"] == once["uncached"]
    assert reloaded["manifest"] == reloaded["uncached"] == fresh["uncached"]
    assert fresh["manifest"] == fresh["uncached"] == fresh["hit"]
    assert fresh["reused"], "a fresh process must reuse the structural class manifest"


@pytest.mark.parametrize("route", _ROUTES)
def test_a_fresh_process_reads_a_shared_slot_class_that_an_earlier_reload_could_not(
    tmp_path: pathlib.Path, route: str
) -> None:
    once = _helper_run_cache_process(tmp_path, route, "once", "shared-slot")
    reloaded = _helper_run_cache_process(tmp_path, route, "redefined", "shared-slot")
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", "shared-slot")

    assert once["value"] == "old"
    assert reloaded["value"] == fresh["value"] == "new"
    assert once["trust"] == fresh["trust"] == [[], []]
    assert reloaded["trust"] == [[], ["reload_helper"]]
    assert "reload_helper" not in _helper_native_unreadable(once["manifest"])
    assert "reload_helper" in _helper_native_unreadable(reloaded["manifest"])
    assert "reload_helper" not in _helper_native_unreadable(fresh["manifest"])
    assert fresh["manifest"] == fresh["uncached"]


@pytest.mark.parametrize("route", _ROUTES)
def test_persistent_hybrid_manifest_matches_the_readers_uncached_computation(
    tmp_path: pathlib.Path, route: str
) -> None:
    hybrid = _helper_run_cache_process(tmp_path, route, "hybrid", "function")
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", "function")

    assert hybrid["value"] == "old"
    assert hybrid["stored"], "the writer must store the hybrid stage's manifest"
    assert hybrid["manifest"] != fresh["uncached"], (
        "the writer must store a manifest that differs from the reader's fresh computation"
    )
    assert fresh["value"] == "new"
    assert fresh["manifest"] == fresh["uncached"], (
        "a persistent cache hit must describe this process, not the writer's retained code"
    )


@pytest.mark.parametrize("route", _ROUTES)
def test_persistent_manifest_of_a_kept_class_behind_a_partial_matches_the_readers_computation(
    tmp_path: pathlib.Path, route: str
) -> None:
    """Every replay guard passes here: only the cache's source validation can tell the writer's
    kept class from the reader's new one."""
    hybrid = _helper_run_cache_process(tmp_path, route, "hybrid", "partial-class")
    fresh = _helper_run_cache_process(tmp_path, route, "fresh", "partial-class")

    assert hybrid["value"] == "fresh:old"
    assert hybrid["stored"], "the writer must store the kept-class stage's manifest"
    assert hybrid["manifest"] != fresh["uncached"], (
        "the writer must store a manifest that differs from the reader's fresh computation"
    )
    assert fresh["value"] == "fresh:new"
    assert fresh["manifest"] == fresh["uncached"], (
        "a persistent cache hit must describe this process, not the writer's kept class"
    )


@final
class _AfterExecLoader(source_races.ProxyLoader):
    def __init__(
        self, loader: importlib.abc.Loader, after: collections.abc.Callable[[], None]
    ) -> None:
        super().__init__(loader)
        self.after = after

    @override
    def exec_module(self, module: types.ModuleType) -> None:
        super().exec_module(module)
        self.after()


def _helper_resident(helper: _Route, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType(helper.name)
    module.__file__ = str(helper.path)
    monkeypatch.setitem(sys.modules, helper.name, module)
    return module


def _helper_overlap_stays_unreadable(
    helper: _Route, module: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = module.overlap_only
    assert old() == "overlap"
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])
    assert loaded_source._record_fields(loaded_source.digests()[helper.name])[1] == ""
    assert loaded_source.digest(str(helper.path)) is None
    with pytest.raises(OSError):
        loaded_source.getsource(old)

    helper.write(_NEW)
    helper.reload(module)
    assert module.overlap_only is old, "the clean reload must leave the overlap's name resident"
    assert module.value() == "new"
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])
    assert loaded_source.digest(str(helper.path)) is None
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    loaded_source.prune()
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])

    fresh = helper.load(monkeypatch)
    assert fresh is not module
    _helper_assert_readable(fresh, helper.path, _NEW)
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [])


@pytest.mark.parametrize("route", _ROUTES)
def test_reentrant_exec_module_overlap_stays_unreadable_after_a_later_clean_reload(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    module = _helper_resident(helper, monkeypatch)
    bridge = types.ModuleType("reload_bridge")
    entered = threading.Event()
    finished = threading.Event()

    def reenter() -> None:
        entered.set()
        helper.write(b'def overlap_only():\n    return "overlap"\n')
        helper.execute(module)
        assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])
        finished.set()

    vars(bridge)["reenter"] = reenter
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    helper.write(_OLD + b"\nimport reload_bridge\nreload_bridge.reenter()\n")
    helper.execute(module)
    assert entered.is_set() and finished.is_set()
    _helper_overlap_stays_unreadable(helper, module, monkeypatch)


@pytest.mark.parametrize("route", _ROUTES)
def test_concurrent_direct_exec_module_overlap_stays_unreadable_after_a_clean_reload(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    module = _helper_resident(helper, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    bridge = types.ModuleType("reload_bridge")

    def pause() -> None:
        entered.set()
        source_races.wait(release)

    vars(bridge)["pause"] = pause
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    helper.write(_OLD + b"\nimport reload_bridge\nreload_bridge.pause()\n")
    outer = source_races.Call(lambda: helper.execute(module)).start()
    try:
        source_races.wait(entered)
        helper.write(b'def overlap_only():\n    return "overlap"\n')
        helper.execute(module)
        assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])
    finally:
        release.set()
        outer.join()
    _helper_overlap_stays_unreadable(helper, module, monkeypatch)


@pytest.mark.parametrize("route", _ROUTES)
def test_reentry_after_the_inner_body_before_outer_recording_publication_is_an_overlap(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    module = _helper_resident(helper, monkeypatch)
    entered = threading.Event()
    finished = threading.Event()

    def after_body() -> None:
        assert module.value() == "old", "A's actual module body must already have returned"
        entered.set()
        helper.write(b'def overlap_only():\n    return "overlap"\n')
        helper.execute(module)
        assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])
        finished.set()

    proxy = _AfterExecLoader(helper.loader(), after_body)
    outer = discovery._RecordingLoader(proxy)
    spec = importlib.util.spec_from_loader(helper.name, outer, origin=str(helper.path))
    assert spec is not None
    spec.has_location = True
    module.__spec__ = spec
    module.__loader__ = outer
    outer.exec_module(module)
    assert entered.is_set() and finished.is_set()
    _helper_overlap_stays_unreadable(helper, module, monkeypatch)


@pytest.mark.parametrize("route", _ROUTES)
def test_transparent_recording_wrapper_delegates_one_readable_execution(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_NEW)
    proxy = source_races.ProxyLoader(helper.loader())
    monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
    module = source_races.import_with(
        helper.name, discovery._RecordingLoader(proxy), str(helper.path)
    )

    assert module.value() == "new"
    _helper_assert_readable(module, helper.path, _NEW)
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [])


def test_one_project_loader_shared_by_two_module_objects_keeps_each_bodys_source(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thread A compiles the old bytes and pauses where the real `read_code` returns, before
    `get_code` takes the bytes it read. The same public loader then runs the new bytes into
    another module object of that name. Each object reads its own body's source, and sharing a
    name and a loader is no overlap of one object."""
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_OLD)
    loader = discovery._ProjectSourceLoader(helper.name, str(helper.path))
    first = _helper_resident(helper, monkeypatch)
    second = types.ModuleType(helper.name)
    second.__file__ = str(helper.path)
    paused = threading.Event()
    release = threading.Event()
    pausing = set[int]()
    read_code = discovery._SourceReader.read_code

    def observed(
        self: discovery._SourceReader, fullname: str, source: str
    ) -> types.CodeType | None:
        code = read_code(self, fullname, source)
        if threading.get_ident() in pausing:
            paused.set()
            source_races.wait(release)
        return code

    def run_first() -> None:
        pausing.add(threading.get_ident())
        loader.exec_module(first)

    monkeypatch.setattr(discovery._SourceReader, "read_code", observed)
    running = source_races.Call(run_first).start()
    try:
        source_races.wait(paused)
        helper.write(_NEW)
        monkeypatch.setitem(sys.modules, helper.name, second)
        loader.exec_module(second)
    finally:
        release.set()
        running.join()

    assert (first.value(), second.value()) == ("old", "new")
    assert loaded_source.getsource(first.value) == _OLD.decode()
    assert loaded_source.getsource(second.value) == _NEW.decode()
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, _NEW)
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [])


_CLI_IMPORT_PATH = {
    "project": "",
    "zip": "sys.path.insert(0, str(pathlib.Path('reload_helper.zip').resolve()))\n",
}
_CLI_REWRITE = {
    "project": "pathlib.Path('reload_helper.py').write_bytes(NEW_SOURCE)\n",
    "zip": (
        "with zipfile.ZipFile('reload_helper.zip', 'w') as archive:\n"
        + "    archive.writestr('reload_helper.py', NEW_SOURCE)\n"
    ),
}
_CLI_CALL = {
    "function": "reload_helper.value()",
    "class": "reload_helper.Worker().value()",
    **dict.fromkeys(_NO_FIRSTLINE_SOURCES, "reload_helper.Worker.MARK"),
}


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize("case_name", ["function", "class", *_NO_FIRSTLINE_SOURCES])
def test_new_only_stage_after_a_complete_reload_is_cached_by_the_next_repro(
    tmp_path: pathlib.Path, route: str, case_name: str
) -> None:
    case = _CACHE_CASES[case_name]
    root = tmp_path / "project"
    root.mkdir()
    home = tmp_path / "home"
    helper = _Route(root, "reload_helper", route)
    helper.write(case.before)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "pipeline.py").write_text(
        "import importlib\n"
        + "import pathlib\n"
        + "import sys\n"
        + "import zipfile\n"
        + "from pivot import Pipeline, stage\n\n"
        + _CLI_IMPORT_PATH[route]
        + "import reload_helper\n\n"
        + f"NEW_SOURCE = {case.after!r}\n"
        + _CLI_REWRITE[route]
        + "importlib.invalidate_caches()\n"
        + "importlib.reload(reload_helper)\n\n\n"
        + "@stage\n"
        + "def build(seed: str) -> str:\n"
        + f"    return {_CLI_CALL[case_name]} + ':' + seed\n\n\n"
        + "with Pipeline('reload') as pipeline:\n"
        + "    build(pipeline.input('seed.txt', t=str))\n"
    )
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home)["reload/build"] == "ran"
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "new:seed"
    first_manifest = _helper_lock_manifest(root, "build")
    assert not any(
        key.startswith((skip.UNREADABLE_SOURCE_KEY_PREFIX, skip.EDITED_SOURCE_KEY_PREFIX))
        for key in first_manifest
    ), first_manifest

    assert _helper_repro_statuses(root, home)["reload/build"] == "cached"
    assert output.read_text() == "new:seed"
    assert _helper_lock_manifest(root, "build") == first_manifest


def _helper_cli_project(root: pathlib.Path, home: pathlib.Path) -> None:
    initialized = helpers.run_cli(root, home, "git", "init", "-q")
    assert initialized.returncode == 0, initialized.stdout + initialized.stderr
    for arguments in (("init",), ("config", "set", "core.max_workers", "1")):
        configured = helpers.run_pivot(root, home, *arguments)
        assert configured.returncode == 0, configured.stdout + configured.stderr


def _helper_repro_statuses(root: pathlib.Path, home: pathlib.Path) -> dict[str, str]:
    """Run `pivot repro --json`; return the last status it reported for each stage."""
    done = helpers.run_pivot(root, home, "repro", "--json")
    assert done.returncode == 0, done.stdout + done.stderr
    statuses = dict[str, str]()
    for line in done.stdout.splitlines():
        if not line.startswith("{"):
            continue
        event = cast("dict[str, object]", json.loads(line))
        if "stage" in event and "status" in event:
            statuses[str(event["stage"])] = str(event["status"])
    return statuses


def _helper_lock_manifest(root: pathlib.Path, stage: str) -> dict[str, str]:
    lock = root / ".pivot" / "stages" / "reload" / f"{stage}.lock"
    data = cast("dict[str, Any]", yaml.safe_load(lock.read_text()))
    return cast("dict[str, str]", data["code_manifest"])


_NATIVE_MARK = f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}reload_helper"
_REUSE_FINGERPRINTS = (
    pytest.param({"self:consume": "0123456789abcdef"}, True, id="clean-control"),
    pytest.param(
        {"self:consume": "0123456789abcdef", _NATIVE_MARK: ""}, False, id="native-unreadable"
    ),
)


@pytest.mark.parametrize(("current", "reusable"), _REUSE_FINGERPRINTS)
def test_the_generation_tier_never_reuses_an_identical_native_unreadable_fingerprint(
    tmp_path: pathlib.Path, current: dict[str, str], reusable: bool
) -> None:
    """The lock already holds the same marked manifest, and every generation and input is
    unchanged: only the mark itself can refuse reuse."""
    (tmp_path / ".pivot" / "cache" / "files").mkdir(parents=True)
    with state.StateDB(tmp_path / ".pivot") as database:
        case = test_worker_skip_tiers._GenerationCase(tmp_path, database)
        case.lock_data["code_manifest"] = dict(current)

        assert case.can_skip(fingerprint=dict(current)) is reusable


@pytest.mark.parametrize(("current", "reusable"), _REUSE_FINGERPRINTS)
def test_the_lock_tier_never_reuses_an_identical_native_unreadable_fingerprint(
    current: dict[str, str], reusable: bool
) -> None:
    _helper_assert_reuse(dict(current), reusable=reusable)


_LATE_MODULE = "late_helper"
_LATE_REASON = "its loader could not supply the source it executed"
_TIER_REUSE_REASON = {
    "generation": "unchanged (generation)",
    "lock": "unchanged",
    "run-cache": "unchanged (run cache)",
}


def _helper_late_records(root: pathlib.Path, *, readable: bool) -> dict[str, str]:
    path = root / f"{_LATE_MODULE}.py"
    record = source_races.text(path, _OLD) if readable else f"{path.resolve()}\0\0{_LATE_REASON}"
    return {_LATE_MODULE: record}


def _helper_late_info(
    root: pathlib.Path, worker_env: pathlib.Path, records: dict[str, str]
) -> worker.WorkerStageInfo:
    """The worker contract tests' stage, whose unmarked fingerprint uses `late_helper`, sent with
    `records` as the source the stage carries."""
    info = test_worker_contracts._stage_info(
        test_worker_contracts._upper, root, worker_env, no_commit=False
    )
    info["fingerprint"] = {**info["fingerprint"], f"func:{_LATE_MODULE}.value": "fedcba9876543210"}
    info["loaded_sources_token"] = loaded_source._token_of(records)
    info["loaded_sources"] = records
    return info


def _helper_reuse_after(
    tier: str,
    root: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    *,
    readable: bool,
) -> StageResult:
    """Run the stage once with readable carried source, leave it where only `tier` would reuse
    it, then send the same unmarked fingerprint again, its carried source readable or turned
    unreadable after the fingerprint was computed."""
    raw = root / "raw.txt"
    raw.write_text("v1")
    clean = _helper_late_records(root, readable=True)
    loaded_source.set_coordinator(clean)
    first = test_worker_contracts._run_and_apply(
        _helper_late_info(root, worker_env, clean), worker_env, output_queue
    )
    assert first["status"] == StageStatus.RAN, first["reason"]
    match tier:
        case "generation":
            test_worker_contracts._record_dep_generation(root)
        case "run-cache":
            raw.write_text("v2")
            other = test_worker_contracts._run_and_apply(
                _helper_late_info(root, worker_env, clean), worker_env, output_queue
            )
            assert other["status"] == StageStatus.RAN, other["reason"]
            raw.write_text("v1")
        case _:
            assert tier == "lock", tier
    sent = _helper_late_records(root, readable=readable)
    return test_worker_contracts._run_and_apply(
        _helper_late_info(root, worker_env, sent), worker_env, output_queue
    )


@pytest.mark.parametrize("tier", sorted(_TIER_REUSE_REASON))
def test_each_reuse_tier_reuses_a_stage_whose_carried_source_stays_readable(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tier: str,
) -> None:
    result = _helper_reuse_after(tier, tmp_path, worker_env, output_queue, readable=True)

    assert (result["status"], result["reason"]) == (StageStatus.CACHED, _TIER_REUSE_REASON[tier])


@pytest.mark.parametrize("tier", sorted(_TIER_REUSE_REASON))
def test_no_reuse_tier_reuses_a_stage_whose_carried_source_turned_unreadable_after_fingerprinting(
    tmp_path: pathlib.Path,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tier: str,
) -> None:
    """The fingerprint carries no mark and still equals the lock; only the stage's carried
    source projection became unreadable after it was computed."""
    result = _helper_reuse_after(tier, tmp_path, worker_env, output_queue, readable=False)

    assert result["status"] == StageStatus.RAN, result["reason"]


@pytest.mark.parametrize("tier", sorted(_TIER_REUSE_REASON))
@pytest.mark.parametrize("target", ["method-module", "owner-module"])
@pytest.mark.parametrize("trust", ["clean", "unreadable", "edited"])
def test_no_fingerprint_loader_source_trust_precedes_every_reuse_tier(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_env: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
    tier: str,
    target: str,
    trust: str,
) -> None:
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    callback_route = _Route(tmp_path, _LATE_MODULE, "project")
    callback_route.write(b"read = lambda path: path.read_text()\n")
    callback_module = callback_route.load(monkeypatch)
    loader_route = _Route(tmp_path, "late_loaders", "project")
    loader_source = (
        b"from pivot import loaders\n"
        + b"from late_helper import read as callback\n\n\n"
        + b"class Text(loaders.Text):\n"
        + b"    def load(self, path):\n"
        + b"        return callback(path)\n"
    )
    loader_route.write(loader_source)
    loader_module = loader_route.load(monkeypatch)
    stage = _helper_stage(
        tmp_path, monkeypatch, b"def stage(data: str) -> str:\n    return data.upper()\n"
    )
    dependency = test_worker_contracts._ref(
        "raw", tag=pivot_types.ArtifactTag.INPUT, loader=loader_module.Text()
    )
    info = test_worker_contracts._stage_info(
        stage, tmp_path, worker_env, deps={"data": dependency}, no_commit=False
    )
    info["no_fingerprint"] = True
    definition = test_api._stage_info(stage)
    definition["name"] = test_worker_contracts._STAGE
    definition["no_fingerprint"] = True
    definition["deps"] = info["deps"]
    definition["outs"] = info["outs"]
    manifest = api.stage_fingerprint(
        definition["name"], definition, use_manifest_cache=False
    ).manifest
    assert 'owner:["late_helper","dep:data:func:late_loaders.callback"]' in manifest
    assert "dep:data:loader:late_loaders.Text:load" in manifest
    assert not _helper_native_unreadable(manifest), manifest
    info["fingerprint"] = manifest
    clean = loaded_source.digests_for_workers()
    loaded_source.set_coordinator(clean)
    info["loaded_sources_token"] = loaded_source._token_of(clean)
    info["loaded_sources"] = clean
    raw = tmp_path / "raw.txt"
    raw.write_text("v1")
    first = test_worker_contracts._run_and_apply(info, worker_env, output_queue)
    assert first["status"] == StageStatus.RAN, first["reason"]
    match tier:
        case "generation":
            test_worker_contracts._record_dep_generation(tmp_path)
        case "run-cache":
            raw.write_text("v2")
            other = test_worker_contracts._run_and_apply(info, worker_env, output_queue)
            assert other["status"] == StageStatus.RAN, other["reason"]
            raw.write_text("v1")
        case _:
            assert tier == "lock", tier
    route, module = {
        "method-module": (loader_route, loader_module),
        "owner-module": (callback_route, callback_module),
    }[target]
    if trust == "unreadable":
        opaque = discovery._RecordingLoader(
            source_races.ProxyLoader(
                importlib.machinery.SourceFileLoader(route.name, str(route.path))
            )
        )
        finder = source_races.ServingFinder(route.name, opaque, str(route.path))
        with monkeypatch.context() as patch:
            patch.setattr(sys, "meta_path", [finder, *sys.meta_path])
            assert importlib.reload(module) is module
        assert loaded_source.digest(str(route.path)) is None
    elif trust == "edited":
        route.write(route.path.read_bytes() + b"# source changed after fingerprinting\n")
        route.reload(module)
        assert loaded_source.digests()[route.name] != clean[route.name]
    else:
        assert trust == "clean", trust
    effective = worker._effective_source_fingerprint(info, manifest)
    if trust == "clean":
        assert effective == manifest
    else:
        assert effective != manifest
        _helper_assert_reuse(effective, reusable=False)
        if trust == "unreadable":
            assert _helper_native_unreadable(effective) == {route.name}
        else:
            assert skip.edited_source_modules(effective) == {route.name}
    result = test_worker_contracts._run_and_apply(info, worker_env, output_queue)
    if trust == "clean":
        assert (result["status"], result["reason"]) == (
            StageStatus.CACHED,
            _TIER_REUSE_REASON[tier],
        )
    else:
        assert result["status"] == StageStatus.RAN, result["reason"]
    assert test_worker_contracts._output_path(tmp_path).read_text() == "V1"


_UNKNOWN_KEPT_PIPELINE = (
    "import importlib\n"
    + "import pathlib\n"
    + "import sys\n"
    + "import types\n\n"
    + "from pivot import Pipeline, stage\n\n"
    + f"OLD_SOURCE = {_OLD!r}\n"
    + "_path = pathlib.Path(__file__).with_name('reload_helper.py')\n"
    + "_helper = types.ModuleType('reload_helper')\n"
    + "_helper.__file__ = str(_path)\n"
    + "# Run A: code no Pivot recorder saw compile, under the helper's own file name.\n"
    + "exec(compile(OLD_SOURCE, str(_path), 'exec'), vars(_helper))\n"
    + "sys.modules['reload_helper'] = _helper\n"
    + "from reload_helper import value\n\n"
    + "# Run B: the same module object again, through Pivot's recorder.\n"
    + "importlib.reload(_helper)\n\n\n"
    + "@stage\n"
    + "def kept(seed: str) -> str:\n"
    + "    return value() + ':' + seed\n\n\n"
    + "@stage\n"
    + "def clean(seed: str) -> str:\n"
    + "    return 'clean:' + seed\n\n\n"
    + "with Pipeline('reload') as pipeline:\n"
    + "    seed = pipeline.input('seed.txt', t=str)\n"
    + "    kept(seed)\n"
    + "    clean(seed)\n"
)


def test_identical_native_unreadable_fingerprints_run_on_every_repro(
    tmp_path: pathlib.Path,
) -> None:
    """`kept` reaches code whose compiling run Pivot never recorded, so every fingerprint of it
    carries the same native mark and its lock records exactly that manifest. Each later repro
    still runs it; `clean`, which reaches none of it, is cached."""
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "reload_helper.py").write_bytes(_NEW)
    (root / "pipeline.py").write_text(_UNKNOWN_KEPT_PIPELINE)
    home = tmp_path / "home"
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home) == {"reload/kept": "ran", "reload/clean": "ran"}
    output = root / "data" / "reload" / "kept.txt"
    assert output.read_text() == "old:seed"
    first_manifest = _helper_lock_manifest(root, "kept")
    assert [key for key in first_manifest if key.startswith(skip.UNREADABLE_SOURCE_KEY_PREFIX)] == [
        _NATIVE_MARK
    ], first_manifest
    assert not any(
        key.startswith((skip.EDITED_SOURCE_KEY_PREFIX, skip.UNCOVERED_IMPORT_KEY_PREFIX))
        for key in first_manifest
    ), first_manifest

    for _ in range(2):
        statuses = _helper_repro_statuses(root, home)

        assert statuses == {"reload/kept": "ran", "reload/clean": "cached"}
        assert output.read_text() == "old:seed"
        assert _helper_lock_manifest(root, "kept") == first_manifest


_NO_FINGERPRINT_PIPELINE = (
    "import importlib\n"
    + "import pathlib\n\n"
    + "import reload_helper\n"
    + "from pivot import Pipeline, no_fingerprint, stage\n\n"
    + "# A holder no stage reads keeps the first run's function alive.\n"
    + "UNUSED_FIRST_RUN = reload_helper.value\n"
    + f"pathlib.Path('reload_helper.py').write_bytes({_NEW!r})\n"
    + "importlib.invalidate_caches()\n"
    + "importlib.reload(reload_helper)\n\n\n"
    + "@stage\n"
    + "@no_fingerprint(code_deps=['reload_helper.py'])\n"
    + "def build(seed: str) -> str:\n"
    + "    return reload_helper.value() + ':' + seed\n\n\n"
    + "with Pipeline('reload') as pipeline:\n"
    + "    build(pipeline.input('seed.txt', t=str))\n"
)


def test_a_no_fingerprint_stage_reaching_only_redefined_code_is_cached_like_a_fresh_process(
    tmp_path: pathlib.Path,
) -> None:
    """`@no_fingerprint` keeps its file-level fingerprint of `reload_helper.py`. The stage calls
    only what the reload redefined, so an unrelated live copy of the first run's function does
    not make that file ambiguous: the reloading process records what a process that loads the
    file's current bytes records, and the next repro reuses it."""
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "reload_helper.py").write_bytes(_OLD)
    (root / "pipeline.py").write_text(_NO_FINGERPRINT_PIPELINE)
    home = tmp_path / "home"
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "new:seed"
    first_manifest = _helper_lock_manifest(root, "build")
    assert not any(skip.rerun_mark_reason({key: ""}) for key in first_manifest), first_manifest

    assert _helper_repro_statuses(root, home) == {"reload/build": "cached"}
    assert output.read_text() == "new:seed"
    assert _helper_lock_manifest(root, "build") == first_manifest


# Row 18 keeps the existing worker guards:
# test_code_edited_during_run.py::test_out_of_root_helper_imported_after_its_edit_is_not_reused
# test_loaded_source.py::test_check_stage_uses_digests_a_stage_carries
# test_loaded_source.py::test_check_stage_compares_by_module_name_and_file
# integration/test_warm_workers.py::
# test_server_runs_do_not_rerun_a_stage_that_never_used_an_edited_helper


@final
class _UnsafeOrigin:
    def __init__(self) -> None:
        self.reads = 0

    @property
    def origin(self) -> str:
        self.reads += 1
        raise AssertionError("a user origin getter must never run")


def _helper_source_free(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    code: types.CodeType | None = None,
) -> tuple[types.ModuleType, _UnsafeOrigin]:
    module = types.ModuleType("source_free")
    namespace = vars(module)
    unsafe = _UnsafeOrigin()
    if case == "A1":
        namespace.pop("__spec__", None)
    elif case in ("A3", "A4"):
        spec = importlib.machinery.ModuleSpec(module.__name__, loader=None)
        if case == "A3":
            vars(spec).pop("origin")
        namespace["__spec__"] = spec
    elif case == "A5":
        namespace["__spec__"] = unsafe
    elif case == "A6":
        unrelated = types.ModuleType("unrelated_unsafe_origin")
        vars(unrelated)["__spec__"] = unsafe
        monkeypatch.setitem(sys.modules, unrelated.__name__, unrelated)
    if code is None:
        compiled = compile(
            "def value(*_args):\n    return 17\n", str(root / "no-cell-file"), "exec"
        )
        code = next(item for item in compiled.co_consts if isinstance(item, types.CodeType))
    namespace["value"] = types.FunctionType(code, namespace)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module, unsafe


def _helper_run_cache_reached(manifest: dict[str, str], lock: LockData | None) -> bool:
    root = pathlib.Path(".")
    store = store_mod.WorkspaceStore(
        project_root=root,
        pipeline_name="reuse",
        input_bindings={},
        cache_dir=root / ".pivot" / "cache" / "files",
    )
    remote_calls = list[str]()

    def read_remote(run_key: str, _objects_root: pathlib.Path) -> None:
        remote_calls.append(run_key)
        return None

    taken = worker.take_run_cache_row(
        worker.RunCacheStage(
            name="reuse/stage",
            deps={},
            outs=[],
            incremental=False,
            unsafe_fingerprint=False,
            force=False,
            code_manifest=dict(manifest),
            params={},
            dep_hashes={},
            hashed_dirs={},
            lock_data=lock,
            instance_of=None,
        ),
        store,
        None,
        state_dir=root / ".pivot",
        project_root=root,
        read_remote=read_remote,
        restore=False,
        unit=contextlib.nullcontext,
        commit=lambda restored: restored,
    )
    assert taken is None
    return bool(remote_calls)


def _helper_assert_reuse(manifest: dict[str, str], *, reusable: bool) -> None:
    lock = LockData(code_manifest=manifest, params={}, dep_hashes={}, output_hashes={})
    for explain in (False, True):
        decision = skip.check_stage(lock, dict(manifest), {}, {}, [], explain=explain)
        assert decision["changed"] is not reusable
    assert _helper_run_cache_reached(manifest, None) is reusable
    if not reusable:
        assert _helper_run_cache_reached(manifest, lock) is False


@pytest.mark.parametrize("case", ["A1", "A2", "A3", "A4", "A5", "A6"])
def test_no_source_file_distinguishes_absent_and_unknown_origins(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    module, unsafe = _helper_source_free(same_stat_project, monkeypatch, case)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n\ndef stage():\n    return value()\n",
    )
    first = _helper_fingerprint(stage)
    second = _helper_fingerprint(stage)
    assert stage() == 17
    assert first.manifest == second.manifest
    assert fingerprint.hash_function_ast(module.value) == fingerprint._hash_code_object(
        module.value.__code__
    )
    assert bool(_helper_native_unreadable(second.manifest)) is (case == "A5")
    _helper_assert_reuse(second.manifest, reusable=case != "A5")
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    with pytest.raises(OSError):
        loaded_source.getsource(module.value.__code__)
    assert unsafe.reads == 0


def _assert_shared_code_globals_context(
    safe_function: types.FunctionType,
    unsafe_function: types.FunctionType,
    target_for: collections.abc.Callable[[types.FunctionType], Any],
    *,
    reverse: bool,
) -> None:
    functions = [safe_function, unsafe_function]
    if reverse:
        functions.reverse()
    for function in functions:
        target = target_for(function)
        with pytest.raises(OSError):
            loaded_source.getsource(target, follow_wrapped=False)
        found = _helper_fingerprint(target)
        assert bool(_helper_native_unreadable(found.manifest)) is (function is unsafe_function)
        _helper_assert_reuse(found.manifest, reusable=function is safe_function)


@pytest.mark.parametrize("reverse", [False, True])
def test_one_code_object_keeps_each_functions_actual_globals_context(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    safe, unrelated = _helper_source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = _helper_source_free(same_stat_project, monkeypatch, "A5", safe.value.__code__)
    assert safe.value.__code__ is unsafe.value.__code__
    _assert_shared_code_globals_context(safe.value, unsafe.value, lambda fn: fn, reverse=reverse)
    assert origin.reads == unrelated.reads == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_one_code_object_keeps_each_methods_actual_globals_context(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    safe, unrelated = _helper_source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = _helper_source_free(same_stat_project, monkeypatch, "A5", safe.value.__code__)
    _assert_shared_code_globals_context(
        safe.value,
        unsafe.value,
        lambda fn: types.MethodType(fn, object()),
        reverse=reverse,
    )
    assert origin.reads == unrelated.reads == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_one_code_object_keeps_each_wrappers_actual_globals_context(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    safe, unrelated = _helper_source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = _helper_source_free(same_stat_project, monkeypatch, "A5", safe.value.__code__)
    terminal = _helper_stage(same_stat_project, monkeypatch, b"def stage():\n    return 0\n")
    safe.value.__wrapped__ = terminal
    unsafe.value.__wrapped__ = terminal
    try:
        _assert_shared_code_globals_context(
            safe.value, unsafe.value, lambda fn: fn, reverse=reverse
        )
    finally:
        del safe.value.__wrapped__
        del unsafe.value.__wrapped__
    assert origin.reads == unrelated.reads == 0


def test_live_origin_metadata_invalidates_registry_and_manifest_replay_without_a_revision(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, _ = _helper_source_free(same_stat_project, monkeypatch, "A1")
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n\ndef stage():\n    return value()\n",
    )
    info = test_api._stage_info(stage)
    registry = pivot_registry.StageRegistry()
    registry.add_existing(info)
    first = registry.ensure_fingerprint(info["name"])
    assert not _helper_native_unreadable(first)
    fingerprint.flush_manifest_cache()
    revision = loaded_source.source_revision()
    unsafe = _UnsafeOrigin()
    vars(module)["__spec__"] = unsafe
    assert loaded_source.source_revision() is revision
    second = registry.ensure_fingerprint(info["name"])
    assert _helper_native_unreadable(second) == {"source_free"}
    _helper_assert_reuse(second, reusable=False)
    assert api.stage_fingerprint(info["name"], test_api._stage_info(stage)).manifest == second
    assert unsafe.reads == 0


@pytest.mark.parametrize("route", _ROUTES)
def test_registry_recomputes_rebound_helper_while_an_unrelated_holder_keeps_old_code(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    unrelated_holder = [module.value]
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
    )
    info = test_api._stage_info(stage)
    registry = pivot_registry.StageRegistry()
    registry.add_existing(info)
    first = dict(registry.ensure_fingerprint(info["name"]))
    assert stage() == unrelated_holder[0]() == "old"

    helper.write(_NEW)
    helper.reload(module)

    assert stage() == "new"
    assert unrelated_holder[0]() == "old"
    second = registry.ensure_fingerprint(info["name"])
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert second == uncached
    assert second != first
    assert not _helper_native_unreadable(second), second


@pytest.mark.parametrize("route", _ROUTES)
def test_registry_recomputes_same_byte_reexecution_that_changes_a_tracked_global(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    source = b'COUNT = globals().get("COUNT", 0) + 1\n\n\ndef value():\n    return COUNT\n'
    helper.write(source)
    module = helper.load(monkeypatch)
    unrelated_holder = [module.value]
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
    )
    info = test_api._stage_info(stage)
    registry = pivot_registry.StageRegistry()
    registry.add_existing(info)
    first = dict(registry.ensure_fingerprint(info["name"]))
    assert stage() == 1
    original_record = loaded_source.digests()[helper.name]
    helper.reload(module)

    assert stage() == unrelated_holder[0]() == 2
    assert loaded_source.digests()[helper.name] == original_record
    second = registry.ensure_fingerprint(info["name"])
    uncached = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert second == uncached
    assert second != first
    assert second["const:reload_helper.COUNT"] == "2"
    assert not _helper_native_unreadable(second), second


def _helper_source_free_process(root: str, kind: str, value: int) -> None:
    directory = pathlib.Path(root)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(project, "_project_root_cache", directory)
        module = types.ModuleType("source_free")
        filename = str(directory / "no-cell-file")
        if kind == "eval":
            function = eval(compile(f"lambda: {value}", filename, "eval"), vars(module))
        else:
            exec(compile(f"def value():\n    return {value}\n", filename, "exec"), vars(module))
            function = module.value
        vars(module)["value"] = function
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if kind == "notebook":
            text = ["def value():\n", "    return 999999\n"]
            monkeypatch.setitem(linecache.cache, filename, (1, None, text, filename))
        stage = _helper_stage(
            directory,
            monkeypatch,
            b"from source_free import value\n\n\ndef stage():\n    return value()\n",
        )
        found = _helper_fingerprint(stage)
        assert not _helper_native_unreadable(found.manifest)
        assert fingerprint.hash_function_ast(function) == fingerprint._hash_code_object(
            function.__code__
        )
        _helper_assert_reuse(found.manifest, reusable=True)
        if kind == "notebook":
            code = function.__code__
            code_hash = fingerprint._hash_code_object(code)
            for replacement in (["def value():\n", "    return -1\n"], ["not Python source\n"]):
                monkeypatch.setitem(linecache.cache, filename, (1, None, replacement, filename))
                assert function.__code__ is code
                assert fingerprint.hash_function_ast(function) == code_hash
                assert _helper_fingerprint(stage).manifest == found.manifest
                assert stage() == value
        with pytest.raises(OSError):
            loaded_source.getsource(function)
        print(json.dumps({"value": stage(), "manifest": found.manifest}))


@pytest.mark.parametrize("kind", ["eval", "exec", "notebook"])
def test_code_without_a_source_file_is_stable_across_processes_and_ignores_linecache(
    tmp_path: pathlib.Path, kind: str
) -> None:
    results = list[dict[str, Any]]()
    for value in (17, 17, 18):
        program = (
            "import sys\n"
            + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
            + "from tests.fingerprint import test_reload_source as tests\n"
            + f"tests._helper_source_free_process({str(tmp_path)!r}, {kind!r}, {value})\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", program],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        results.append(json.loads(done.stdout))
    assert results[0] == results[1]
    assert results[0]["manifest"] != results[2]["manifest"]
    assert results[2]["value"] == 18


@pytest.mark.parametrize("route", _ROUTES)
def test_a_deleted_recorded_origin_does_not_become_source_free(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    filename = str(helper.path)
    if route == "project":
        helper.path.unlink()
    else:
        helper.archive.unlink()
    unknown = dict[str, Any](__name__=helper.name)
    exec(compile(_NEW, filename, "exec"), unknown)
    with pytest.raises(OSError):
        loaded_source.getsource(unknown["value"])
    assert _helper_native_unreadable(_helper_fingerprint(unknown["value"]).manifest)
    assert loaded_source.getsource(module.value) == _OLD.decode()


@pytest.mark.parametrize("route", _ROUTES)
def test_only_the_resident_objects_shared_slot_evidence_admits_its_class(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(b'class Worker:\n    mark = "marked older object"\n')
    older = helper.load(monkeypatch)
    assert vars(older.Worker)["__firstlineno__"] is not int("1")
    helper.write(_SHARED_QUALNAME)
    resident = helper.load(monkeypatch)
    loaded_source.prune()
    assert vars(resident.Worker)["__firstlineno__"] is int("1")
    assert loaded_source.getsource(resident.Worker) == _SHARED_QUALNAME.decode()


@pytest.mark.parametrize("evidence", ["verified", "shared-slot"])
def test_classes_with_admitted_line_identity_include_the_explicit_forgery_exception(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, evidence: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    source = (
        _SHARED_QUALNAME
        if evidence == "shared-slot"
        else (
            b'def make():\n    class Worker:\n        __qualname__ = "Exported"\n'
            + b'        mark = "old"\n    return Worker\n\nWorker = make()\n'
        )
    )
    helper.write(source)
    if evidence == "shared-slot":
        module = helper.load(monkeypatch)
    else:
        module = source_races.import_before_recorder(helper.path, monkeypatch)
        # The real unchanged-source verifier remains the admitting path.
        source_races.started_now(monkeypatch)
        loaded_source.record_unseen_modules()
    original = cast("type", module.Worker)
    expected = loaded_source.getsource(original)
    if evidence == "verified":
        later = module.make()
        assert later is not original
        assert loaded_source.getsource(later) == expected
    foreign_namespace: dict[str, Any] = {"__name__": module.__name__}
    exec(compile('class Worker:\n    mark = "foreign"\n', "<foreign>", "exec"), foreign_namespace)
    foreign = cast("type", foreign_namespace["Worker"])
    original_line = cast("int", vars(original)["__firstlineno__"])
    foreign.__firstlineno__ = int(str(original_line))
    assert loaded_source.getsource(foreign) == expected
    assert cast("Any", foreign).mark == "foreign"
    helper.name = module.__name__
    vars(module)["Foreign"] = foreign
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        f"from {module.__name__} import Foreign\n\n\n".encode()
        + b"def stage():\n    return Foreign.mark\n",
    )
    assert stage() == "foreign"
    found = _helper_fingerprint(stage)
    class_key = f"class:{module.__name__}.Worker"
    assert found.manifest[class_key] == api.manifest_value(class_key, original)
    assert not _helper_native_unreadable(found.manifest), found.manifest
    _helper_assert_selected(helper, found, source, source)
    _helper_assert_reuse(found.manifest, reusable=True)


@pytest.mark.parametrize(
    ("evidence", "borrowed"),
    [
        pytest.param("verified", False, id="verified-methodless"),
        pytest.param("verified", True, id="verified-borrowed-method"),
        pytest.param("shared-slot", False, id="shared-slot-other-line"),
    ],
)
def test_a_class_without_admitted_line_evidence_is_native_unreadable(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: str,
    borrowed: bool,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    source = (
        _SHARED_QUALNAME
        if evidence == "shared-slot"
        else b"def make():\n    class Worker:\n        pass\n    return Worker\n\nWorker = make()\n"
    )
    helper.write(source)
    if evidence == "shared-slot":
        module = helper.load(monkeypatch)
        invalid_line = 2
    else:
        module = source_races.import_before_recorder(helper.path, monkeypatch)
        source_races.started_now(monkeypatch)
        loaded_source.record_unseen_modules()
        invalid_line = 1
    helper.name = module.__name__
    namespace: dict[str, Any] = {"__name__": module.__name__}
    exec(compile("class Foreign:\n    pass\n", "<foreign>", "exec"), namespace)
    foreign = cast("type", namespace["Foreign"])
    foreign.__firstlineno__ = invalid_line
    if borrowed:
        cast("Any", foreign).borrowed = module.make
    assert 1 <= invalid_line <= len(source.splitlines())
    witness = loaded_source.source_witness(foreign)
    assert witness is not None and witness.loaded.digest is None
    with pytest.raises(OSError):
        loaded_source.getsource(foreign)
    vars(module)["Foreign"] = foreign
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        f"from {module.__name__} import Foreign\n\n\ndef stage():\n    return Foreign\n".encode(),
    )
    found = _helper_fingerprint(stage)
    _helper_assert_native_unreadable(helper, found, source)
    _helper_assert_reuse(found.manifest, reusable=False)


@pytest.mark.parametrize("route", _ROUTES)
def test_a_shared_slot_factory_with_a_body_qualname_is_readable_before_and_after_module_exit(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    source = (
        b"def make():\n"
        + b"    class Worker:\n"
        + b'        __qualname__ = "Exported"\n'
        + b"        VALUE = 2\n"
        + b"    return Worker\n\n"
        + b"Worker = make()\n"
    )
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    initial = module.Worker
    later = module.make()
    assert initial is not later
    expected = "".join(source.decode().splitlines(keepends=True)[1:4])
    for cls in (initial, later):
        assert vars(cls)["__firstlineno__"] is int("2")
        assert cls.__qualname__ == "Exported"
        assert loaded_source.getsource(cls) == expected


_FACADE_SOURCE = b"def fn():\n    return target()\n"
_OWNER_HELPERS = (
    b'a = lambda: "A"\n'
    + b'b = lambda: "B"\n'
    + b'c = lambda: "C"\n'
    + b'\nclass facade:\n    @staticmethod\n    def fn():\n        return "static"\n'
)


def _helper_facades(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helpers_module: types.ModuleType
) -> tuple[types.ModuleType, ...]:
    route = _Route(root, "facade", "project")
    route.write(_FACADE_SOURCE)
    result = list[types.ModuleType]()
    for name in ("a", "b", "c"):
        module = route.load(monkeypatch)
        vars(module)["target"] = getattr(helpers_module, name)
        result.append(module)
    return tuple(result)


def _helper_owner_stage(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, facades: tuple[types.ModuleType, ...]
) -> types.FunctionType:
    bridge = _helper_bridge(monkeypatch)
    vars(bridge).update(zip(("LEFT", "RIGHT", "EXTRA"), facades, strict=True))
    return _helper_stage(
        root,
        monkeypatch,
        b"from reload_bridge import LEFT, RIGHT, EXTRA\n\n\n"
        + b"def stage():\n    return LEFT.fn() + RIGHT.fn() + EXTRA.fn()\n",
    )


def _helper_owner_entries(manifest: dict[str, str]) -> dict[str, str]:
    return {key: value for key, value in manifest.items() if key.startswith("owner:")}


@pytest.mark.parametrize("contributors", [2, 3])
def test_owner_contributions_preserve_every_body_through_facade_collisions_and_replay(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, contributors: int
) -> None:
    helpers_route = _Route(same_stat_project, "helpers", "project")
    helpers_route.write(_OWNER_HELPERS)
    helpers_module = helpers_route.load(monkeypatch)
    facades = _helper_facades(same_stat_project, monkeypatch, helpers_module)
    selected = facades[:contributors]
    expected: dict[str, str] | None = None
    first_manifest: dict[str, str] | None = None
    for order in itertools.permutations(selected):
        reached = (*order, order[0]) if contributors == 2 else order
        stage = _helper_owner_stage(same_stat_project, monkeypatch, reached)
        info = test_api._stage_info(stage)
        first = api.stage_fingerprint(info["name"], info)
        first_manifest = first.manifest
        owners = _helper_owner_entries(first.manifest)
        assert owners
        key = 'owner:["helpers","func:facade.target"]'
        assert key in owners
        if expected is None:
            expected = owners
        assert owners == expected
        fingerprint.flush_manifest_cache()
        with fingerprint.stage_fingerprint_scope(info["name"]) as replay:
            assert fingerprint._try_manifest_cache_hit(info["name"], stage) is not None
        assert replay["source_evidence"].contributions["func:facade.target"]["helpers"] == {
            fingerprint.hash_function_ast(getattr(helpers_module, name))
            for name in ("a", "b", "c")[:contributors]
        }
        fingerprint._hash_function_ast_cache.clear()
        second = api.stage_fingerprint(info["name"], info)
        assert second.manifest == first.manifest
        assert (
            api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
            == first.manifest
        )
        with pytest.raises(ValueError, match="owner"):
            api.manifest_value(key, helpers_module.a)
    # The only helper body change is the second contributor, not the ordinary first winner.
    helpers_route.write(_OWNER_HELPERS.replace(b'"B"', b'"changed B"'))
    changed = helpers_route.load(monkeypatch)
    new_facades = _helper_facades(same_stat_project, monkeypatch, changed)
    reached = (new_facades[0], new_facades[1], new_facades[contributors - 1])
    stage = _helper_owner_stage(same_stat_project, monkeypatch, reached)
    current = api.stage_fingerprint("api/use", test_api._stage_info(stage)).manifest
    assert _helper_owner_entries(current) != expected
    assert "changed B" in stage()
    assert first_manifest is not None
    decision = skip.check_stage(
        LockData(code_manifest=first_manifest, params={}, dep_hashes={}, output_hashes={}),
        current,
        {},
        {},
        [],
    )
    assert decision["changed"] is True


def test_natural_staticmethod_lambda_collision_and_ordinary_owner_suffix_keys(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "helpers", "project")
    helper.write(_OWNER_HELPERS + b'\ndef ordinary():\n    return "ordinary"\n')
    module = helper.load(monkeypatch)
    module.ordinary.__qualname__ = "facade.fn.<owner>"
    bridge = types.ModuleType("helpers.facade")
    monkeypatch.setitem(sys.modules, "reload_bridge", bridge)
    # Same natural spelling as the staticmethod's definition, but a different reached lambda.
    vars(bridge)["fn"] = module.a
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import helpers\nimport reload_bridge as facade\n\n\n"
        + b"def stage():\n    return helpers.facade.fn() + facade.fn() + helpers.ordinary()\n",
    )
    found = api.stage_fingerprint("api/use", test_api._stage_info(stage)).manifest
    ordinary = "func:helpers.facade.fn.<owner>"
    assert ordinary in found
    assert api.manifest_value(ordinary, module.ordinary) == found[ordinary]
    assert _helper_owner_entries(found)


@pytest.mark.parametrize("owner", ["bet2467:owner", 'quotes"and:delimiters'])
def test_owner_module_names_decode_losslessly_and_null_claims_no_module(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, owner: str
) -> None:
    helper = _Route(same_stat_project, owner, "project")
    helper.write(_NEW)
    module = helper.load(monkeypatch)
    bridge = _helper_bridge(monkeypatch)
    vars(bridge)["value"] = module.value
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_bridge import value\n\n\ndef stage():\n    return value()\n",
    )
    computed = api.stage_fingerprint("api/use", test_api._stage_info(stage)).manifest
    generated = "owner:" + json.dumps([owner, f"func:{owner}.value"], separators=(",", ":"))
    assert generated in computed
    binding = 'dep:owner:func:facade."quoted:fn.<owner>'
    encoded = "owner:" + json.dumps([owner, binding], separators=(",", ":"))
    no_owner = "owner:" + json.dumps([None, binding], separators=(",", ":"))
    records = loaded_source.digests()
    loaded_source.set_coordinator(records)
    edited = {owner: source_races.text(helper.path, _OLD)}
    assert loaded_source.check_stage(
        {encoded: fingerprint.hash_function_ast(module.value)},
        (),
        (),
        loaded_source._token_of(edited),
        edited,
    ) == ([owner], [])
    assert loaded_source.check_stage(
        {no_owner: "hash"},
        (),
        (),
        loaded_source._token_of(edited),
        edited,
    ) == ([], [])
    assert loaded_source.digests() == records
    assert list(fingerprint.manifest_entries({encoded: "hash"}, ())) == [encoded]
    with pytest.raises(ValueError, match="owner"):
        api.manifest_value(encoded, module.value)


@pytest.mark.parametrize("reverse", [False, True])
def test_attribute_source_cache_keeps_own_source_mode_and_function_globals(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    helper = _Route(same_stat_project, "attribute_source", "project")
    helper.write(
        b"import functools\n\n"
        + b"def terminal():\n    return wrapped.value\n\n"
        + b"@functools.wraps(terminal)\n"
        + b"def wrapper():\n    return own.value\n"
    )
    module = helper.load(monkeypatch)
    modes = [False, True]
    if reverse:
        modes.reverse()
    for mode in modes * 2:
        expected = [("wrapped", "value")] if mode else [("own", "value"), ("functools", "wraps")]
        assert ast_utils.extract_module_attr_usage(module.wrapper, follow_wrapped=mode) == expected
    safe, _ = _helper_source_free(same_stat_project, monkeypatch, "A6")
    unsafe, origin = _helper_source_free(same_stat_project, monkeypatch, "A5", safe.value.__code__)
    functions = [safe.value, unsafe.value]
    if reverse:
        functions.reverse()
    for function in functions * 2:
        function.__wrapped__ = module.terminal
        assert ast_utils.extract_module_attr_usage(function) == [("wrapped", "value")]
        assert ast_utils.extract_module_attr_usage(function, follow_wrapped=False) == []
        assert False not in ast_utils._module_attr_cache.get(function, {})
        del function.__wrapped__
    assert origin.reads == 0


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(
    "definition",
    [
        "import dataclasses\n\n\n@dataclasses.dataclass(slots=True)\nclass Worker:\n    mark: str = 'old'\n",
        "import enum\n\n\nclass Worker(enum.Enum):\n    MARK = 'old'\n",
        "import typing\n\n\nclass Worker(typing.NamedTuple):\n    mark: str = 'old'\n",
        "import typing\n\n\nclass Worker(typing.TypedDict):\n    mark: str\n",
        "import typing\n\n\nclass Worker(typing.Protocol):\n    mark: str\n",
        "import pydantic\n\n\nclass Worker(pydantic.BaseModel):\n    mark: str = 'old'\n",
    ],
    ids=["dataclass", "enum", "named-tuple", "typed-dict", "protocol", "pydantic"],
)
def test_common_class_builders_keep_their_body_marker_and_source(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str, definition: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(definition.encode())
    module = helper.load(monkeypatch)
    marker = cast("int", vars(module.Worker)["__firstlineno__"])
    assert type(marker) is int and marker is not int(str(marker))
    first = loaded_source.getsource(module.Worker)
    loaded_source.prune()
    assert loaded_source.getsource(module.Worker) == first
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Worker\n\n\ndef stage():\n    return Worker\n",
    )
    found = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(found.manifest)
    assert _helper_fingerprint(stage).manifest == found.manifest
    _helper_assert_reuse(found.manifest, reusable=True)


@pytest.mark.parametrize("route", _ROUTES)
def test_a_marker_replaced_by_another_admitted_line_has_the_documented_identity_exception(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    source = (
        b'class Shared:\n    VALUE = 1\n    mark = "shared"\n\n'
        + b'class Marked:\n    mark = "own body"\n'
        + b'    def method(self):\n        return "own method"\n'
    )
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    shared_text = loaded_source.getsource(module.Shared)
    module.Marked.__firstlineno__ = vars(module.Shared)["__firstlineno__"]
    assert loaded_source.getsource(module.Marked) == shared_text
    assert module.Marked.mark == "own body"
    assert loaded_source.getsource(module.Marked.method) == (
        '    def method(self):\n        return "own method"\n'
    )
    admitted_stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Marked\n\n\n"
        + b"def stage():\n    return Marked.mark, Marked().method()\n",
    )
    assert admitted_stage() == ("own body", "own method")
    admitted = _helper_fingerprint(admitted_stage)
    class_key = f"class:{helper.name}.Marked"
    method_key = f"func:{helper.name}.Marked.method"
    assert admitted.manifest[class_key] == api.manifest_value(
        f"class:{helper.name}.Shared", module.Shared
    )
    assert admitted.manifest[method_key] == api.manifest_value(method_key, module.Marked.method)
    assert not _helper_native_unreadable(admitted.manifest), admitted.manifest
    _helper_assert_selected(helper, admitted, source, source)
    _helper_assert_reuse(admitted.manifest, reusable=True)
    module.Marked.__firstlineno__ = 2
    witness = loaded_source.source_witness(module.Marked)
    assert witness is not None and witness.loaded.digest is None
    with pytest.raises(OSError):
        loaded_source.getsource(module.Marked)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Marked\n\n\ndef stage():\n    return Marked\n",
    )
    found = _helper_fingerprint(stage)
    _helper_assert_native_unreadable(helper, found, source)
    _helper_assert_reuse(found.manifest, reusable=False)
    assert loaded_source.getsource(module.Marked.method) == (
        '    def method(self):\n        return "own method"\n'
    )


def test_verified_initial_authority_retires_before_a_shared_slot_reload_can_admit_old_classes(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_SHARED_EMPTY)
    module = source_races.import_before_recorder(helper.path, monkeypatch)
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    kept = module.Worker
    assert loaded_source.getsource(kept) == _SHARED_EMPTY.decode()
    loader = discovery._ProjectSourceLoader(module.__name__, str(helper.path))
    module.__loader__ = loader
    module.__spec__ = importlib.util.spec_from_loader(module.__name__, loader)
    helper.write(_SHARED_AFTER)
    loader.exec_module(module)
    for cls in (kept, module.Worker):
        with pytest.raises(OSError):
            loaded_source.getsource(cls)


_NESTED_OWNER_LOADERS = (
    b"from collections.abc import Callable\n"
    + b"import dataclasses\nfrom pivot import loaders\n\n"
    + b"@dataclasses.dataclass(frozen=True)\n"
    + b"class Callback(loaders.Loader[str]):\n"
    + b"    callback: Callable[[], str]\n"
    + b"    def load(self, path):\n        return self.callback()\n"
    + b"    def save(self, value, path):\n        path.write_text(value)\n\n"
    + b"@dataclasses.dataclass(frozen=True)\n"
    + b"class Nested(loaders.Loader[str]):\n"
    + b"    inner: Callback\n"
    + b"    def load(self, path):\n        return self.inner.load(path)\n"
    + b"    def save(self, value, path):\n        self.inner.save(value, path)\n"
)


@pytest.mark.parametrize("no_fingerprint", [False, True])
def test_nested_loader_owner_contributions_and_kind_named_fields_keep_their_keys(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_fingerprint: bool
) -> None:
    helpers_route = _Route(same_stat_project, "helpers", "project")
    helpers_route.write(_OWNER_HELPERS)
    helper_module = helpers_route.load(monkeypatch)
    callback = _helper_owner_stage(
        same_stat_project,
        monkeypatch,
        _helper_facades(same_stat_project, monkeypatch, helper_module),
    )
    loader_route = _Route(same_stat_project, "owner_loaders", "project")
    loader_route.write(_NESTED_OWNER_LOADERS)
    loader_module = loader_route.load(monkeypatch)
    root_route = _Route(same_stat_project, "owner_root", "project")
    root_route.write(b'def stage():\n    return "root"\n')
    stage = root_route.load(monkeypatch).stage
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = no_fingerprint
    dep = info["deps"].pop("data")
    dep.format = loader_module.Nested(loader_module.Callback(callback))
    info["deps"]["owner"] = dep
    output = pivot_types.ArtifactRef(
        identity=pivot_types.ArtifactIdentity(info["name"], "owner"),
        format=dep.format,
        python_type=str,
        tag=pivot_types.ArtifactTag.DATA,
    )
    info["outs"] = [output]
    first = api.stage_fingerprint(info["name"], info).manifest
    dep_key = 'owner:["helpers","dep:owner:func:facade.target"]'
    out_key = 'owner:["helpers","out:api/use:owner:func:facade.target"]'
    assert dep_key in first and out_key in first
    assert first[dep_key] == first[out_key]
    assert not _helper_native_unreadable(first)
    assert "func:facade.target" in fingerprint.manifest_entries(first, ("api/use:owner",))
    fingerprint.flush_manifest_cache()
    second = api.stage_fingerprint(info["name"], info).manifest
    assert second == first
    assert api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest == first
    for kind in ("dep:owner", "out:api/use:owner"):
        method_key = f"{kind}:loader:owner_loaders.Nested:load"
        assert api.manifest_value(method_key, loader_module.Nested.load) == first[method_key]


def test_a_user_callable_cannot_borrow_a_library_label_or_source_filename(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType("untrusted_spoof")
    assert fingerprint.__file__ is not None
    exec(compile(_UNKNOWN_CODE, fingerprint.__file__, "exec"), vars(module))
    module.value.__module__ = "json"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from untrusted_spoof import value\n\n\ndef stage():\n    return value()\n",
    )
    found = _helper_fingerprint(stage)
    assert _helper_native_unreadable(found.manifest) == {module.__name__}


def _helper_replace_member_code(
    module: types.ModuleType, arguments: str, value: str, filename: str
) -> None:
    descriptor = vars(module.Worker)["current"]
    function: object = descriptor.fget if isinstance(descriptor, property) else descriptor.__func__
    assert isinstance(function, types.FunctionType)
    namespace = dict[str, Any]()
    exec(
        compile(f"def replacement({arguments}):\n    return {value!r}\n", filename, "exec"),
        namespace,
    )
    replacement: object = namespace["replacement"]
    assert isinstance(replacement, types.FunctionType)
    function.__code__ = replacement.__code__


def _helper_replace_detached_staticmethod(
    module: types.ModuleType, arguments: str, value: str, filename: str
) -> None:
    namespace = dict[str, Any]()
    exec(
        compile(f"def replacement({arguments}):\n    return {value!r}\n", filename, "exec"),
        namespace,
    )
    replacement: object = namespace["replacement"]
    assert isinstance(replacement, types.FunctionType)
    replacement.__module__ = "json"
    module.Worker.current = staticmethod(replacement)


@pytest.mark.parametrize("relabel", [False, True], ids=["recorded-class", "relabelled-class"])
@pytest.mark.parametrize(
    ("definition", "arguments", "expression", "replace", "expected_unreadable"),
    [
        pytest.param(
            "@staticmethod",
            "",
            "Worker().current()",
            _helper_replace_member_code,
            "reload_helper",
            id="staticmethod-user-globals",
        ),
        pytest.param(
            "@property",
            "self",
            "Worker().current",
            _helper_replace_member_code,
            "reload_helper",
            id="property-user-globals",
        ),
        pytest.param(
            "@staticmethod",
            "",
            "Worker().current()",
            _helper_replace_detached_staticmethod,
            "<unknown>",
            id="staticmethod-detached-globals",
        ),
    ],
)
def test_a_class_member_cannot_borrow_a_library_source_filename(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    relabel: bool,
    definition: str,
    arguments: str,
    expression: str,
    replace: collections.abc.Callable[[types.ModuleType, str, str, str], None],
    expected_unreadable: str,
) -> None:
    assert fingerprint.__file__ is not None
    source = (
        f"class Worker:\n    {definition}\n"
        + f"    def current({arguments}):\n        return 'old'\n"
    ).encode()
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(source)
    module = helper.load(monkeypatch)
    if relabel:
        module.Worker.__module__ = "json"
    assert ("__firstlineno__" in vars(module.Worker)) is not relabel
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        f"from reload_helper import Worker\n\n\ndef stage():\n    return {expression}\n".encode(),
    )
    assert stage() == "old"
    before = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(before.manifest), before.manifest
    _helper_assert_reuse(before.manifest, reusable=True)

    replace(module, arguments, "changed-1", fingerprint.__file__)
    assert stage() == "changed-1"
    first = _helper_fingerprint(stage)
    assert first.manifest != before.manifest
    assert _helper_native_unreadable(first.manifest) == {expected_unreadable}, first.manifest
    _helper_assert_reuse(first.manifest, reusable=False)

    replace(module, arguments, "changed-2", fingerprint.__file__)
    assert stage() == "changed-2"
    second = _helper_fingerprint(stage)
    assert second.manifest != first.manifest
    assert _helper_native_unreadable(second.manifest) == {expected_unreadable}, second.manifest
    _helper_assert_reuse(second.manifest, reusable=False)


def test_replacing_a_library_class_method_reclassifies_without_a_source_revision(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert fingerprint.__file__ is not None
    bridge = _helper_bridge(monkeypatch)
    cls = type(
        "Worker",
        (),
        {
            "__module__": "collections",
            "current": staticmethod(vars(collections.Counter)["total"]),
        },
    )
    vars(bridge)["Worker"] = cls
    library_method = vars(cls)["current"]
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_bridge import Worker\n\n\ndef stage():\n    return Worker().current({})\n",
    )
    assert loaded_source.source_witness(cls) is None
    assert fingerprint.is_user_code(cls) is False
    assert stage() == 0
    before = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(before.manifest), before.manifest
    _helper_assert_reuse(before.manifest, reusable=True)
    revision = loaded_source.source_revision()
    shape = tuple(len(vars(base)) for base in cls.__mro__)

    _helper_replace_detached_staticmethod(bridge, "counter", "user", fingerprint.__file__)
    assert loaded_source.source_revision() is revision
    assert tuple(len(vars(base)) for base in cls.__mro__) == shape
    assert stage() == "user"
    assert fingerprint.is_user_code(cls) is True
    after = _helper_fingerprint(stage)
    assert after.manifest != before.manifest
    assert _helper_native_unreadable(after.manifest) == {"<unknown>"}, after.manifest
    _helper_assert_reuse(after.manifest, reusable=False)

    monkeypatch.setattr(cls, "current", library_method)
    assert loaded_source.source_revision() is revision
    assert tuple(len(vars(base)) for base in cls.__mro__) == shape
    assert stage() == 0
    assert fingerprint.is_user_code(cls) is False
    restored = _helper_fingerprint(stage)
    assert restored.manifest == before.manifest
    _helper_assert_reuse(restored.manifest, reusable=True)


def test_library_wraps_decorated_user_helper_stays_user_and_tracks_edits(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "cm_helpers", "project")
    before = (
        b"import contextlib\n\n"
        + b"@contextlib.contextmanager\n"
        + b"def opened():\n"
        + b'    yield "old"\n'
    )
    after = (
        b"import contextlib\n\n"
        + b"@contextlib.contextmanager\n"
        + b"def opened():\n"
        + b'    yield "new"\n'
    )
    helper.write(before)
    helper.load(monkeypatch)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import cm_helpers\n\n\n"
        + b"def stage():\n"
        + b"    with cm_helpers.opened() as value:\n"
        + b"        return value\n",
    )
    assert stage() == "old"
    first = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(first.manifest)
    by_name = {value for key, value in first.manifest.items() if key.startswith("ext:")}
    assert "cm_helpers.opened" not in by_name, first.manifest

    helper.write(after)
    helper.load(monkeypatch)
    edited = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import cm_helpers\n\n\n"
        + b"def stage():\n"
        + b"    with cm_helpers.opened() as value:\n"
        + b"        return value\n",
    )
    assert edited() == "new"
    second = _helper_fingerprint(edited)
    assert not _helper_native_unreadable(second.manifest)
    assert second.manifest != first.manifest


@pytest.mark.parametrize("no_fingerprint", [False, True], ids=["ast", "no-fingerprint"])
def test_frozen_library_classes_receive_no_unreadable_source_mark(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_fingerprint: bool
) -> None:
    assert loaded_source.source_witness(collections.abc.Mapping) is None
    assert loaded_source.source_witness(os.PathLike) is None
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import collections.abc\nimport os\n\n\n"
        + b"def stage():\n"
        + b"    mapping = isinstance({}, collections.abc.Mapping)\n"
        + b"    return mapping and not isinstance('', os.PathLike)\n",
    )
    assert stage() is True
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = no_fingerprint
    computed = api.stage_fingerprint(info["name"], info)
    assert not _helper_native_unreadable(computed.manifest), computed.manifest


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(
    ("definition", "arguments", "expression"),
    [
        pytest.param("@staticmethod", "", "Worker().current()", id="staticmethod"),
        pytest.param("@classmethod", "cls", "Worker().current()", id="classmethod"),
        pytest.param("@property", "self", "Worker().current", id="property"),
    ],
)
def test_a_library_label_cannot_hide_a_user_class_descriptor_body(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    definition: str,
    arguments: str,
    expression: str,
) -> None:
    source = (
        f"class Worker:\n    {definition}\n"
        + f"    def current({arguments}):\n        return 'old'\n"
    ).encode()
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    module.Worker.__module__ = "json"
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        f"from reload_helper import Worker\n\n\ndef stage():\n    return {expression}\n".encode(),
    )
    assert stage() == "old"
    first = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(first.manifest), first.manifest
    descriptor = vars(module.Worker)["current"]
    function: object = descriptor.fget if isinstance(descriptor, property) else descriptor.__func__
    assert isinstance(function, types.FunctionType)
    namespace = dict[str, Any]()
    exec(
        compile(
            f"def replacement({arguments}):\n    return 'changed'\n",
            str(helper.path),
            "exec",
        ),
        namespace,
    )
    function.__code__ = namespace["replacement"].__code__
    assert stage() == "changed"
    second = _helper_fingerprint(stage)
    assert second.manifest != first.manifest
    assert _helper_native_unreadable(second.manifest) == {helper.name}
    _helper_assert_reuse(second.manifest, reusable=False)


def test_no_fingerprint_stage_ignores_unreadable_undeclared_helper_modules(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    undeclared_path = same_stat_project / "undeclared_helper.py"
    undeclared_path.write_bytes(_OLD)
    undeclared = types.ModuleType("undeclared_helper")
    undeclared.__file__ = str(undeclared_path)
    exec(compile(_OLD, str(undeclared_path), "exec"), vars(undeclared))
    monkeypatch.setitem(sys.modules, undeclared.__name__, undeclared)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import undeclared_helper\n\n\n"
        + b"def stage():\n"
        + b"    return undeclared_helper.value()\n",
    )
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    computed = api.stage_fingerprint(info["name"], info)
    assert not _helper_native_unreadable(computed.manifest), computed.manifest


def test_repeated_import_sessions_over_preimported_module_keep_row9_class_readable(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = same_stat_project / "preimported_row9.py"
    source = b'class Worker:\n    MARK = "initial"\n'
    path.write_bytes(source)
    module = source_races.import_before_recorder(path, monkeypatch)
    source_races.started_now(monkeypatch)

    for _ in range(3):
        loaded_source.record_unseen_modules()
        assert loaded_source.getsource(module.Worker) == source.decode()
        loaded_source.prune()
    loaded_source.record_unseen_modules()

    assert loaded_source.getsource(module.Worker) == source.decode()
    # The required bound: repeated sessions add no duplicate initial run for one owner.
    runs = loaded_source._snapshot().runs[str(path.resolve())]
    assert len(runs) == 1
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        f"from {module.__name__} import Worker\n\n\n".encode()
        + b"def stage():\n    return Worker.MARK\n",
    )
    found = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(found.manifest), found.manifest


def test_verified_initial_module_captures_contextmanager_and_dict_held_functions(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = same_stat_project / "verified_decls.py"
    source = (
        b"import contextlib\n\n"
        + b"@contextlib.contextmanager\n"
        + b"def opened():\n"
        + b'    yield "cm"\n\n'
        + b'REGISTRY = {"fn": lambda: "dict-fn"}\n'
        + b"\nclass Wrapped:\n"
        + b"    def __init__(self, fn):\n        self.__wrapped__ = fn\n"
        + b"    def __getattribute__(self, name):\n"
        + b"        if name == '__wrapped__':\n"
        + b"            raise AssertionError('declaration capture ran a wrapper hook')\n"
        + b"        return object.__getattribute__(self, name)\n\n"
        + b"@Wrapped\n"
        + b'def object_held():\n    return "wrapped-fn"\n'
    )
    path.write_bytes(source)
    module = source_races.import_before_recorder(path, monkeypatch)
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()

    assert 'yield "cm"' in loaded_source.getsource(module.opened)
    assert 'lambda: "dict-fn"' in loaded_source.getsource(module.REGISTRY["fn"])
    wrapped = object.__getattribute__(module.object_held, "__wrapped__")
    assert 'return "wrapped-fn"' in loaded_source.getsource(wrapped)
    # A module-level dict is refused as a stage value, so a bridge binds the dict-held function.
    bridge = _helper_bridge(monkeypatch)
    vars(bridge)["dict_fn"] = module.REGISTRY["fn"]
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        f"import {module.__name__} as verified\n".encode()
        + b"from reload_bridge import dict_fn\n\n\n"
        + b"def stage():\n"
        + b"    with verified.opened() as first:\n"
        + b"        return first + dict_fn()\n",
    )
    assert stage() == "cmdict-fn"
    found = _helper_fingerprint(stage)
    assert not _helper_native_unreadable(found.manifest), found.manifest


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(b"DATA = list(range(100_001))\n\n", b"", id="data-before-code"),
        pytest.param(b"", b"\nDATA = list(range(100_001))\n", id="data-after-code"),
    ],
)
def test_verified_initial_declarations_ignore_large_unrelated_scalar_data(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    before: bytes,
    after: bytes,
) -> None:
    helper = _Route(same_stat_project, "verified_large_data", "project")
    function_source = b"def value():\n    return 'initial'\n"
    class_source = b"class Worker:\n    mark = 'class'\n"
    source = before + function_source + b"\n" + class_source + after
    helper.write(source)
    module = source_races.import_before_recorder(helper.path, monkeypatch)
    helper.name = module.__name__
    original = module.value
    original_code = original.__code__
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()

    assert len(module.DATA) == 100_001
    assert module.value is original
    assert module.value.__code__ is original_code
    assert original.__globals__ is vars(module)
    assert loaded_source.getsource(original) == function_source.decode()
    assert loaded_source.getsource(module.Worker) == class_source.decode()
    stage_source = (
        f"from {module.__name__} import Worker, value\n\n\n".encode()
        + b"def stage():\n    return value() + ':' + Worker.mark\n"
    )
    stage = _helper_stage(same_stat_project, monkeypatch, stage_source)
    assert stage() == "initial:class"
    found = _helper_fingerprint(stage)
    function_key = f"func:{module.__name__}.value"
    class_key = f"class:{module.__name__}.Worker"
    assert found.manifest[function_key] == api.manifest_value(function_key, original)
    assert found.manifest[class_key] == api.manifest_value(class_key, module.Worker)
    assert not _helper_native_unreadable(found.manifest), found.manifest
    _helper_assert_selected(helper, found, source, source)
    _helper_assert_reuse(found.manifest, reusable=True)

    # Verification admits the functions it saw, not later code compiled under the same path.
    exec(
        compile(function_source.replace(b"'initial'", b"'late'"), str(helper.path), "exec"),
        vars(module),
    )
    loaded_source.record_unseen_modules()
    assert module.value is not original
    assert module.value.__code__ is not original_code
    assert loaded_source.getsource(original) == function_source.decode()
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    late_stage = _helper_stage(same_stat_project, monkeypatch, stage_source)
    assert late_stage() == "late:class"
    late = _helper_fingerprint(late_stage)
    _helper_assert_native_unreadable(helper, late, source)
    _helper_assert_reuse(late.manifest, reusable=False)


def test_current_untrusted_source_keeps_explain_diffs_and_vetoes_pull_recovery() -> None:
    marked = {"self:stage": "aaa", f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}helper": ""}
    no_lock = skip.check_stage(None, marked, {}, {}, [], explain=True)
    assert no_lock["changed"] is True
    assert _helper_run_cache_reached(marked, None) is False

    lock_data = LockData(
        code_manifest=dict(marked),
        params={"alpha": 1},
        dep_hashes={},
        output_hashes={pivot_types.ArtifactIdentity("s", "out"): pivot_types.FileHash(hash="111")},
    )
    explained = skip.check_stage(
        lock_data,
        marked,
        {"alpha": 2},
        {},
        [pivot_types.ArtifactIdentity("s", "other")],
        explain=True,
        unavailable_reads=pivot_types.UnavailableReads(reason="read object missing", pullable=True),
    )
    assert explained["changed"] is True
    assert _helper_run_cache_reached(marked, lock_data) is False
    assert "param_changes" in explained
    assert explained["param_changes"]

    same_state = skip.check_stage(
        lock_data,
        marked,
        {"alpha": 1},
        {},
        [pivot_types.ArtifactIdentity("s", "out")],
        explain=True,
        unavailable_reads=pivot_types.UnavailableReads(reason="read object missing", pullable=True),
    )
    assert same_state["changed"] is True
    assert "recovery" not in same_state, "a pull alone cannot make untrusted source current"
    assert "code_changes" in same_state
    assert same_state["code_changes"] == []


def test_pickled_included_stages_and_templates_drop_evidence_without_mutating_live_caches(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = _Route(same_stat_project, "pickle_pipeline", "project")
    route.write(
        b"from typing import Annotated\n"
        + b"from pivot import compose, loaders, stage_def\n\n\n"
        + b"class Options(stage_def.StageParams):\n    suffix: str = '!'\n\n\n"
        + b"with compose.Pipeline('child') as child:\n"
        + b"    RAW = child.input('raw.txt', t=str)\n"
        + b"    @compose.stage\n"
        + b"    def plan(raw: str = RAW) -> "
        + b"Annotated[dict[str, str], compose.directory, loaders.Text()]:\n"
        + b"        return {'one.txt': raw}\n"
        + b"    @compose.stage\n"
        + b"    def consume(entry: str, params: Options) -> str:\n"
        + b"        return entry + params.suffix\n"
        + b"    consume(child.map(plan()), params=Options())\n\n"
        + b"parent = compose.Pipeline('all')\n"
    )
    module = route.load(monkeypatch)
    child = cast("compose.Pipeline", module.child)
    parent = cast("compose.Pipeline", module.parent)
    child.ensure_fingerprint("child/plan")
    template = child.get_template("child/consume")
    with fingerprint.source_evidence(merge=False) as evidence:
        computed = api.stage_fingerprint("child/consume", template["info"])
    template["info"]["fingerprint"] = computed.manifest
    template["info"]["source_evidence"] = evidence
    parent.include(child)
    stage = parent.get_stage("child/plan")
    mapped = parent.get_template("child/consume")["info"]
    assert "source_evidence" in stage and "source_evidence" in mapped
    held_manifest = stage["fingerprint"]
    held_template_manifest = mapped["fingerprint"]
    cloned = copy.deepcopy(parent)
    cloned_stage = cloned.get_stage("child/plan")
    cloned_template = cloned.get_template("child/consume")["info"]
    assert "source_evidence" in cloned_stage and "source_evidence" in cloned_template
    assert cloned_stage["source_evidence"].revision is stage["source_evidence"].revision
    assert cloned_template["source_evidence"].current()
    cloudpickle.register_pickle_by_value(module)
    try:
        payload = cloudpickle.dumps((parent, module.RAW))
        assert stage["fingerprint"] is held_manifest
        assert mapped["fingerprint"] is held_template_manifest
        assert stage["source_evidence"].current() and mapped["source_evidence"].current()
    finally:
        cloudpickle.unregister_pickle_by_value(module)
    restored, restored_raw = cast(
        "tuple[compose.Pipeline, compose.ArtifactHandle]", pickle.loads(payload)
    )
    for pipeline in (restored, api.handle_pipeline(restored_raw)):
        for name in pipeline.list_stages():
            info = pipeline.get_stage(name)
            assert info["fingerprint"] is None
            assert "source_evidence" not in info
        for name in pipeline.list_templates():
            info = pipeline.get_template(name)["info"]
            assert info["fingerprint"] is None
            assert "source_evidence" not in info
    with restored:
        pass
    assert restored.list_stages() == parent.list_stages()
    assert restored.list_templates() == parent.list_templates()
    info = restored.get_template("child/consume")["info"]
    assert info["fingerprint"] is None and "source_evidence" not in info
    assert info["params"] is not None and mapped["params"] is not None
    assert info["params"].model_dump() == mapped["params"].model_dump()
    assert info["func"]("x", info["params"]) == "x!"
    restored_child = api.handle_pipeline(restored_raw)
    plan = cast("types.FunctionType", restored_child.get_stage("child/plan")["func"])
    assert plan.__defaults__ is not None and plan.__defaults__[0] is restored_raw
    assert plan("x") == {"one.txt": "x"}


def test_a_reentrant_source_publication_invalidates_the_old_package_mapping(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "collections.bet2467_child", "project")
    helper.write(_OLD)
    old = helper.load(monkeypatch)
    monkeypatch.setattr(collections, "bet2467_child", old, raising=False)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import collections\n\n" + b"def stage():\n    return collections.bet2467_child.value()\n",
    )
    published = False

    def observe(frame: types.FrameType, event: str, _arg: object) -> None:
        nonlocal published
        caller = frame.f_back
        if (
            not published
            and event == "return"
            and frame.f_code.co_name == "find"
            and caller is not None
            and caller.f_code is fingerprint._memoized.__code__
            and caller.f_locals["obj"] is collections
        ):
            published = True
            helper.write(_NEW)
            monkeypatch.setattr(collections, "bet2467_child", helper.load(monkeypatch))

    with fingerprint._collecting_sources() as sources, fingerprint.fingerprint_pass():
        found, _ = source_races._profiled(
            observe, lambda: fingerprint.until_current(lambda: _helper_fingerprint(stage))
        )
    assert published, "the real package mapping computation did not publish reentrantly"
    assert stage() == "new"
    assert sources[helper.path.name] == xxhash.xxh64(_NEW).hexdigest()
    _helper_assert_selected(helper, found, _NEW, _NEW)
    assert found.manifest == _helper_fingerprint(stage).manifest


@pytest.mark.parametrize("no_fingerprint", [False, True], ids=["ast", "file-hash"])
def test_nonmodule_sys_modules_entries_do_not_change_source_free_admission(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_fingerprint: bool
) -> None:
    monkeypatch.setitem(cast("dict[str, object]", sys.modules), "not_a_module", object())
    module, origin = _helper_source_free(same_stat_project, monkeypatch, "A1")
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from source_free import value\n\n" + b"def stage():\n    return value()\n",
    )
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = no_fingerprint
    first = api.stage_fingerprint(info["name"], info).manifest
    second = api.stage_fingerprint(info["name"], info).manifest
    assert stage() == module.value() == 17
    assert second == first and not _helper_native_unreadable(first)
    _helper_assert_reuse(second, reusable=True)
    assert origin.reads == 0


class _RawGlobals(dict[str, Any]):
    reads: int = 0

    @override
    def get(self, key: str, default: Any = None) -> Any:
        self.reads += 1
        raise AssertionError("source admission called a globals dictionary override")


@pytest.mark.parametrize("unsafe", [False, True], ids=["known-absence", "unsafe-spec"])
def test_actual_globals_metadata_uses_raw_dictionary_reads(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unsafe: bool
) -> None:
    module, origin = _helper_source_free(same_stat_project, monkeypatch, "A1")
    namespace = _RawGlobals(
        __name__=module.__name__, __spec__=origin if unsafe else None, answer=17
    )
    compiled = compile(
        "def value():\n    return answer\n", str(same_stat_project / "raw-globals-cell"), "exec"
    )
    code = next(item for item in compiled.co_consts if type(item) is types.CodeType)
    function = types.FunctionType(code, namespace)
    assert function.__globals__ is namespace
    with pytest.raises(OSError):
        loaded_source.getsource(function)
    first = _helper_fingerprint(function)
    second = _helper_fingerprint(function)
    assert second.manifest == first.manifest
    assert _helper_native_unreadable(first.manifest) == ({module.__name__} if unsafe else set())
    _helper_assert_reuse(second.manifest, reusable=not unsafe)
    # The file-hash reference reader must also use the real dict value, not its .get override.
    assert list(fingerprint._runtime_references(function)) == [17]
    assert namespace.reads == origin.reads == 0


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
def test_verified_initial_source_captures_callable_defaults(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, keyword: bool
) -> None:
    path = same_stat_project / "verified_defaults.py"
    prefix = "*, " if keyword else ""
    source = f"def stage({prefix}callback=lambda: 'initial'):\n    return callback()\n"
    path.write_text(source)
    module = source_races.import_before_recorder(path, monkeypatch)
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    callback = module.stage.__kwdefaults__["callback"] if keyword else module.stage.__defaults__[0]
    assert callback.__globals__ is vars(module)
    assert "lambda: 'initial'" in loaded_source.getsource(callback)
    assert module.stage() == "initial"
    found = _helper_fingerprint(module.stage)
    assert not _helper_native_unreadable(found.manifest), found.manifest
    _helper_assert_reuse(found.manifest, reusable=True)


def test_verified_initial_defaults_do_not_admit_another_globals_dictionary(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = same_stat_project / "verified_foreign_default.py"
    path.write_text("def stage(callback=lambda: 'initial'):\n    return callback()\n")
    module = source_races.import_before_recorder(path, monkeypatch)
    original = module.stage.__defaults__[0]
    foreign = types.FunctionType(original.__code__, {"__name__": "foreign_default"})
    module.stage.__defaults__ = (foreign,)
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert foreign.__code__ is original.__code__
    assert foreign.__globals__ is not vars(module)
    with pytest.raises(OSError):
        loaded_source.getsource(foreign)
    found = _helper_fingerprint(module.stage)
    assert _helper_native_unreadable(found.manifest) == {"foreign_default"}


_PROXY_SOURCE = (
    b"reads = 0\n\n"
    + b"class Proxy:\n"
    + b"    @property\n"
    + b"    def __class__(self):\n"
    + b"        global reads\n"
    + b"        reads += 1\n"
    + b"        raise AssertionError('source walk ran a proxy class hook')\n\n"
    + b"proxy = Proxy()\n\n"
)


def test_initial_declaration_capture_never_reads_an_unused_proxys_class(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = same_stat_project / "verified_proxy.py"
    path.write_bytes(_PROXY_SOURCE + b"def stage():\n    return 1\n")
    module = source_races.import_before_recorder(path, monkeypatch)
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    assert module.reads == 0
    assert loaded_source.getsource(module.stage) == "def stage():\n    return 1\n"
    assert not _helper_native_unreadable(_helper_fingerprint(module.stage).manifest)
    assert module.reads == 0


def test_file_hash_witness_walk_never_reads_a_captured_proxys_class(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        _PROXY_SOURCE + b"def stage():\n    return proxy\n",
    )
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    found = api.stage_fingerprint(info["name"], info).manifest
    assert not _helper_native_unreadable(found), found
    assert stage.__globals__["reads"] == 0


@pytest.mark.parametrize(
    "expression", ["Derived.current()", "Derived().current()", "instance.current()"]
)
def test_file_hash_witness_walk_includes_inherited_methods(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, expression: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    source = (
        b"class Base:\n" + b"    @staticmethod\n" + b"    def current():\n        return 'new'\n"
    )
    helper.write(source)
    helper.reload(module, monkeypatch)
    derived = _Route(same_stat_project, "runtime_derived", "project")
    derived.write(
        b"from reload_helper import Base\n\n"
        + b"class Derived(Base):\n    pass\n\n"
        + b"instance = Derived()\n"
    )
    derived.load(monkeypatch)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import value\nfrom runtime_derived import Derived, instance\n\n"
        + f"def stage():\n    return value() + {expression}\n".encode(),
    )
    assert stage() == "oldnew"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [helper.path.name]
    found = api.stage_fingerprint(info["name"], info).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)


def test_file_hash_witness_walk_includes_callable_dictionary_keys(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    helper.write(b"def replacement():\n    return 'new'\n\nKEYS = {replacement: None}\n")
    helper.reload(module, monkeypatch)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import value, KEYS\n\n"
        + b"def stage():\n    return value() + next(iter(KEYS))()\n",
    )
    assert stage() == "oldnew"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [helper.path.name]
    found = api.stage_fingerprint(info["name"], info).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)


_RUNTIME_OBJECT_SOURCE = (
    b"def value():\n    return 'old'\n\n"
    + b"class Base:\n"
    + b"    def current(self):\n        return 'old'\n\n"
    + b"    __call__ = current\n\n"
    + b"class Derived(Base):\n    pass\n\n"
    + b"class Box:\n"
    + b"    def __init__(self, callback):\n        self.callback = callback\n\n"
    + b"    def __call__(self):\n        return self.callback()\n"
)


@pytest.mark.parametrize(
    "shape", ["global-instance", "callable-instance", "instance-field", "slot-instance-field"]
)
def test_file_hash_witnesses_include_instances_and_their_callable_state(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    source = _RUNTIME_OBJECT_SOURCE
    if shape == "slot-instance-field":
        source = source.replace(b"class Box:\n", b"class Box:\n    __slots__ = ('callback',)\n")
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(source)
    module = helper.load(monkeypatch)
    kept = module.value
    old_box = module.Box(kept)
    expression = "subject.current()" if shape == "global-instance" else "subject()"
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import value as kept\nsubject = None\n\n"
        + f"def stage():\n    return kept(), {expression}\n".encode(),
    )
    helper.write(source.replace(b"'old'", b"'new'"))
    helper.reload(module, monkeypatch)
    if shape in ("instance-field", "slot-instance-field"):
        old_box.callback = module.value
        subject = old_box
    else:
        subject = module.Derived()
    stage.__globals__["subject"] = subject
    assert kept() == "old"
    assert stage() == ("old", "new")
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)


def test_a_recorded_user_class_cannot_hide_behind_a_library_module_label(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_RUNTIME_OBJECT_SOURCE)
    module = helper.load(monkeypatch)
    module.Base.__module__ = "json"
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Base\n\n" + b"def stage():\n    return Base().current()\n",
    )
    before = _helper_fingerprint(stage)
    assert stage() == "old"
    assert not _helper_native_unreadable(before.manifest), before.manifest
    namespace = dict[str, Any]()
    exec(
        compile("def replacement(self):\n    return 'changed'\n", str(helper.path), "exec"),
        namespace,
    )
    module.Base.current.__code__ = namespace["replacement"].__code__
    assert stage() == "changed"
    after = _helper_fingerprint(stage)
    assert before.manifest != after.manifest
    assert _helper_native_unreadable(after.manifest) == {helper.name}, after.manifest
    _helper_assert_reuse(after.manifest, reusable=False)


def test_an_unused_instance_field_does_not_taint_new_only_file_hash_code(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_RUNTIME_OBJECT_SOURCE)
    module = helper.load(monkeypatch)
    old_value = module.value
    current_source = _RUNTIME_OBJECT_SOURCE.replace(b"'old'", b"'new'")
    helper.write(current_source)
    helper.reload(module, monkeypatch)
    subject = module.Derived()
    subject.unused = old_value
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"subject = None\n\n" + b"def stage():\n    return subject.current()\n",
    )
    stage.__globals__["subject"] = subject
    assert stage() == "new"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(found), found
    assert found[f"file:{helper.path.name}"] == xxhash.xxh64(current_source).hexdigest()
    _helper_assert_reuse(found, reusable=True)


@final
class _ReloadAfterSourceChecks:
    def __init__(
        self,
        check: collections.abc.Callable[
            [collections.abc.Mapping[int, loaded_source.SourceCheck]], bool
        ],
        helper: _Route,
        module: types.ModuleType,
    ) -> None:
        self.check = check
        self.helper = helper
        self.module = module
        self.published = False

    def __call__(self, checks: collections.abc.Mapping[int, loaded_source.SourceCheck]) -> bool:
        current = self.check(checks)
        if current and not self.published:
            self.published = True
            self.helper.write(_NEW)
            self.helper.reload(self.module)
        return current


@pytest.mark.parametrize("route", _ROUTES)
def test_source_evidence_rejects_a_publication_during_its_final_checks(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    kept = module.value
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
    )
    before = _helper_fingerprint(stage)
    evidence = before.scope["source_evidence"]
    observer = _ReloadAfterSourceChecks(loaded_source.checks_current, helper, module)
    with monkeypatch.context() as patch:
        patch.setattr(loaded_source, "checks_current", observer)
        assert evidence.current() is False
    assert observer.published
    assert kept() == "old" and stage() == "new"
    assert loaded_source.checks_current(evidence.checks)
    assert loaded_source.getsource(kept) == _OLD.decode()
    after = _helper_fingerprint(stage)
    assert after.manifest != before.manifest
    assert after.scope["source_evidence"].current()
    assert not _helper_native_unreadable(after.manifest)


@pytest.mark.parametrize("route", _ROUTES)
def test_prune_reclaims_dead_reloaded_class_sources_without_forgetting_their_origins(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    initial = (
        b"def value():\n    return 100\n\nclass Worker:\n    MARK = 100\n"
        + b"#"
        + b"x" * 16384
        + b"\n"
    )
    helper.write(initial)
    module = helper.load(monkeypatch)
    kept_code = module.value
    kept_class = module.Worker
    retired = list[tuple[weakref.ReferenceType[types.CodeType], weakref.ReferenceType[type]]]()
    current = initial
    for value in range(101, 125):
        if value > 101:
            retired.append((weakref.ref(module.value.__code__), weakref.ref(module.Worker)))
        current = initial.replace(b"100", str(value).encode())
        helper.write(current)
        helper.reload(module, monkeypatch)
        gc.collect()
        loaded_source.prune()
        runs = loaded_source._snapshot().runs[str(helper.path.resolve())]
        assert {run.loaded.data for run in runs} == {initial, current}
        assert sum(len(run.loaded.data or b"") for run in runs) == len(initial) + len(current)
        assert loaded_source.getsource(kept_code) == "def value():\n    return 100\n"
        assert loaded_source.getsource(kept_class) == "class Worker:\n    MARK = 100\n"
    assert all(code() is None and cls() is None for code, cls in retired)
    del kept_code
    gc.collect()
    loaded_source.prune()
    runs = loaded_source._snapshot().runs[str(helper.path.resolve())]
    assert {run.loaded.data for run in runs} == {current}
    assert loaded_source.getsource(kept_class) == "class Worker:\n    MARK = 100\n"
    released = (
        weakref.ref(module),
        weakref.ref(module.value.__code__),
        weakref.ref(module.Worker),
        weakref.ref(kept_class),
    )
    # helper.load already registered restoration. MonkeyPatch.delitem would itself retain the
    # removed module in its undo log, so remove this test's live entry without another undo.
    sys.modules.pop(helper.name)
    del kept_class, module, runs
    if route == "project":
        helper.path.unlink()
    else:
        helper.archive.unlink()
    # Publish removal of the payload's strong module ownership before collecting its classes
    # and function/globals cycles. A collection while that ownership exists proves no death.
    loaded_source.prune()
    assert helper.name not in loaded_source._snapshot().objects
    gc.collect()
    assert all(reference() is None for reference in released)
    loaded_source.prune()
    assert str(helper.path.resolve()) not in loaded_source._snapshot().runs
    unknown: dict[str, Any] = {"__name__": helper.name}
    exec(compile(_OLD, str(helper.path), "exec"), unknown)
    witness = loaded_source.source_witness(unknown["value"])
    assert witness is not None and witness.loaded.digest is None
    assert _helper_native_unreadable(_helper_fingerprint(unknown["value"]).manifest) == {
        helper.name
    }


_LOCAL_ALIAS_SOURCE = (
    b"def value():\n    return 'old'\n\n"
    + b"class Box:\n"
    + b"    def __init__(self, callback):\n        self.callback = callback\n\n"
    + b"    def current(self):\n        return self.callback()\n"
)


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(
    "body",
    [
        pytest.param("local = subject\n    return local.current()", id="local-instance"),
        pytest.param(
            "local = subject\n    alias = local\n    return alias.current()", id="chained-alias"
        ),
        pytest.param("method = subject.current\n    return method()", id="bound-method-alias"),
        pytest.param("local = subject\n    return (lambda: local.current())()", id="lambda-cell"),
        pytest.param(
            "local = subject\n    def invoke():\n        return local.current()\n    return invoke()",
            id="nested-def-cell",
        ),
    ],
)
def test_file_hash_local_aliases_keep_a_noncallable_instances_reached_callback(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str, body: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_LOCAL_ALIAS_SOURCE)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(_LOCAL_ALIAS_SOURCE.replace(b"'old'", b"'new'"))
    helper.reload(module, monkeypatch)
    stage = _helper_stage(
        same_stat_project, monkeypatch, f"subject = None\n\n\ndef stage():\n    {body}\n".encode()
    )
    subject = module.Box(kept)
    assert not callable(subject)
    stage.__globals__["subject"] = subject
    assert stage() == "old"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}
    _helper_assert_reuse(found, reusable=False)
    stage.__globals__["subject"] = module.Box(module.value)
    assert stage() == "new"
    fresh = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert fresh != found
    assert not _helper_native_unreadable(fresh), fresh
    _helper_assert_reuse(fresh, reusable=True)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("return local.current() + ':' + seed", id="direct"),
        pytest.param("return (lambda: local.current() + ':' + seed)()", id="lambda-cell"),
        pytest.param(
            "def invoke():\n        return local.current() + ':' + seed\n    return invoke()",
            id="nested-def-cell",
        ),
    ],
)
def test_a_file_hash_stage_with_a_local_instance_alias_does_not_reuse_a_retained_callback(
    tmp_path: pathlib.Path, body: str
) -> None:
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    (root / "reload_helper.py").write_bytes(_LOCAL_ALIAS_SOURCE)
    replacement = _LOCAL_ALIAS_SOURCE.replace(b"'old'", b"'new'")
    (root / "pipeline.py").write_text(
        "import importlib\nimport pathlib\n"
        + "import reload_helper\n"
        + "from pivot import Pipeline, no_fingerprint, stage\n\n"
        + "kept = reload_helper.value\n"
        + f"pathlib.Path('reload_helper.py').write_bytes({replacement!r})\n"
        + "importlib.invalidate_caches()\nimportlib.reload(reload_helper)\n"
        + "subject = reload_helper.Box(kept)\n\n"
        + "@stage\n@no_fingerprint(code_deps=['reload_helper.py'])\n"
        + "def build(seed: str) -> str:\n"
        + f"    local = subject\n    {body}\n\n"
        + "with Pipeline('reload') as pipeline:\n"
        + "    build(pipeline.input('seed.txt', t=str))\n"
    )
    home = tmp_path / "home"
    _helper_cli_project(root, home)
    assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "old:seed"
    first = _helper_lock_manifest(root, "build")
    assert _helper_native_unreadable(first) == {"reload_helper"}
    assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
    assert output.read_text() == "new:seed"
    second = _helper_lock_manifest(root, "build")
    assert not _helper_native_unreadable(second), second
    assert _helper_repro_statuses(root, home) == {"reload/build": "cached"}
    assert output.read_text() == "new:seed"


@pytest.mark.parametrize("route", _ROUTES)
def test_prune_bounds_source_bytes_when_only_the_latest_class_remains_alive(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    current = b"class Worker:\n    VALUE = 'version-0'\n"
    helper.write(current)
    module = helper.load(monkeypatch)
    retired = list[weakref.ReferenceType[type]]()
    for version in range(1, 25):
        retired.append(weakref.ref(module.Worker))
        current = (
            f"class Worker:\n    VALUE = 'version-{version}'\n#" + "x" * 16384 + "\n"
        ).encode()
        helper.write(current)
        helper.reload(module, monkeypatch)
        gc.collect()
        loaded_source.prune()
    assert module.Worker.VALUE == "version-24"
    assert all(reference() is None for reference in retired)
    runs = loaded_source._snapshot().runs.get(str(helper.path.resolve()), ())
    assert sum(len(run.loaded.data or b"") for run in runs) <= len(current)
    assert loaded_source.getsource(module.Worker) == "class Worker:\n    VALUE = 'version-24'\n"


@pytest.mark.parametrize("route", _ROUTES)
def test_prune_reclaims_dead_fresh_modules_shared_slot_sources(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    current = b"class Worker:\n    VALUE = 1\n    version = 0\n"
    helper.write(current)
    module = helper.load(monkeypatch)
    retired = list[tuple[weakref.ReferenceType[types.ModuleType], weakref.ReferenceType[type]]]()
    runs = loaded_source._snapshot().runs[str(helper.path.resolve())]
    for version in range(1, 25):
        assert vars(module.Worker)["__firstlineno__"] is int("1")
        assert loaded_source.getsource(module.Worker) == current.decode().split("#")[0]
        retired.append((weakref.ref(module), weakref.ref(module.Worker)))
        current = (
            f"class Worker:\n    VALUE = 1\n    version = {version}\n#" + "x" * 16384 + "\n"
        ).encode()
        helper.write(current)
        # The first load registered restoration of sys.modules. Replacing it directly avoids
        # retaining every old module in MonkeyPatch's undo log.
        module = source_races.import_with(helper.name, helper.loader(), str(helper.path))
        gc.collect()
        assert all(owner() is None and cls() is None for owner, cls in retired)
        loaded_source.prune()
        runs = loaded_source._snapshot().runs[str(helper.path.resolve())]
        assert {run.loaded.data for run in runs} == {current}
        assert sum(len(run.loaded.data or b"") for run in runs) == len(current)
    released = weakref.ref(module), weakref.ref(module.Worker)
    sys.modules.pop(helper.name)
    del module, runs
    loaded_source.prune()
    assert helper.name not in loaded_source._snapshot().objects
    gc.collect()
    assert all(reference() is None for reference in released)
    loaded_source.prune()
    snapshot = loaded_source._snapshot()
    assert str(helper.path.resolve()) not in snapshot.runs
    assert str(helper.path.resolve()) in snapshot.origins
    assert not snapshot.history


@final
class _PinGrowth:
    def __init__(self, function: types.FunctionType) -> None:
        self.function = function
        self.paused = threading.Event()
        self.release = threading.Event()
        self.armed = False

    def __call__(self, frame: types.FrameType, event: str, argument: object) -> None:
        if (
            event == "c_call"
            and frame.f_code is loaded_source._pin.__code__
            and argument is all
            and not self.armed
        ):
            self.armed = True
            self.paused.set()
            source_races.wait(self.release)

    def read(self) -> str:
        return loaded_source.getsource(self.function)

    def profiled(self) -> str:
        return source_races._profiled(self, self.read)


def test_public_source_read_repairs_a_concurrently_growing_pin(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    assert loaded_source.getsource(module.value) == _OLD.decode()
    previous = linecache.cache[str(helper.path)]
    assert len(previous) == 4
    schedule = _PinGrowth(module.value)
    reader = source_races.Call(schedule.profiled).start()
    try:
        source_races.wait(schedule.paused)
        assert schedule.armed
        previous[2].append("corrupted pin grows\n")
    finally:
        schedule.release.set()
        result = reader.join()
    assert result == _OLD.decode()
    repaired = linecache.cache[str(helper.path)]
    assert len(repaired) == 4
    assert repaired is not previous
    assert repaired[2] == _OLD.decode().splitlines(keepends=True)


class _NativeAttributeCase(NamedTuple):
    source: bytes
    expected: Any


_NATIVE_ATTRIBUTE_CASES = {
    "complex": _NativeAttributeCase(
        b"number = 1 + 2j\n\n\ndef stage():\n"
        + b"    real = number\n"
        + b"    real = real.real\n"
        + b"    imag = number\n"
        + b"    imag = imag.imag\n"
        + b"    imag = imag.imag\n"
        + b"    return [float(real), float(imag)]\n",
        [1.0, 0.0],
    ),
    "decimal": _NativeAttributeCase(
        b"import decimal\n\n"
        + b"number = decimal.Decimal(1)\n\n\ndef stage():\n"
        + b"    real = number\n"
        + b"    real = real.real\n"
        + b"    imag = number\n"
        + b"    imag = imag.imag\n"
        + b"    imag = imag.imag\n"
        + b"    return [float(real), float(imag)]\n",
        [1.0, 0.0],
    ),
    "numpy-view": _NativeAttributeCase(
        b"import numpy\n\n"
        + b"DATA = numpy.array([[1, 2], [3, 4]])\n\n\n"
        + b"def stage():\n"
        + b"    value = DATA\n"
        + b"    value = value.T\n"
        + b"    return int(value.sum())\n",
        10,
    ),
}


def _helper_native_attribute_process(root: str, case_name: str) -> None:
    case = _NATIVE_ATTRIBUTE_CASES[case_name]
    directory = pathlib.Path(root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(project, "_project_root_cache", directory)
        stage = _helper_stage(directory, patch, case.source)
        output = stage()
        assert output == case.expected
        info = test_api._stage_info(stage)
        info["no_fingerprint"] = True
        found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
        assert found["file:reload_stage.py"] == xxhash.xxh64(case.source).hexdigest()
        assert not _helper_native_unreadable(found), found
        _helper_assert_reuse(found, reusable=True)
        print(json.dumps({"value": output, "complete": True}))


@pytest.mark.parametrize("case_name", ["complex", "decimal", "numpy-view"])
def test_file_hash_native_attribute_source_selection_terminates(
    same_stat_project: pathlib.Path, case_name: str
) -> None:
    program = (
        "import sys\n"
        + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
        + "from tests.fingerprint import test_reload_source as cases\n"
        + f"cases._helper_native_attribute_process({str(same_stat_project)!r}, {case_name!r})\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=same_stat_project,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads(done.stdout) == {
        "value": _NATIVE_ATTRIBUTE_CASES[case_name].expected,
        "complete": True,
    }


@pytest.mark.parametrize(
    "data",
    [
        pytest.param("list(range(100_001))", id="list"),
        pytest.param("dict.fromkeys(range(100_001))", id="dict"),
    ],
)
def test_file_hash_stage_reuses_large_scalar_containers(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, data: str
) -> None:
    source = f"DATA = {data}\n\n\n".encode() + b"def stage():\n    return len(DATA), sum(DATA)\n"
    stage = _helper_stage(same_stat_project, monkeypatch, source)
    assert stage() == (100_001, 5_000_050_000)
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert found["file:reload_stage.py"] == xxhash.xxh64(source).hexdigest()
    assert not _helper_native_unreadable(found), found
    _helper_assert_reuse(found, reusable=True)


def test_file_hash_large_data_keeps_reached_callable_provenance(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    source = _OLD + b"\nGRAPH = [value, list(range(100_001))]\n"
    helper.write(source)
    module = helper.load(monkeypatch)
    stage_source = (
        b"from reload_helper import GRAPH, value\n\n\n"
        + b"def stage():\n"
        + b"    return GRAPH[0]() + value() + ':' + str(len(GRAPH[1]))\n"
    )
    stage = _helper_stage(same_stat_project, monkeypatch, stage_source)
    assert stage() == "oldold:100001"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [helper.path.name]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert found[f"file:{helper.path.name}"] == xxhash.xxh64(source).hexdigest()
    assert not _helper_native_unreadable(found), found
    _helper_assert_reuse(found, reusable=True)

    # LIFO traversal reaches the retained callback only after the large data container.
    helper.write(_NEW)
    helper.reload(module)
    changed_stage = _helper_stage(same_stat_project, monkeypatch, stage_source)
    assert changed_stage() == "oldnew:100001"
    changed_info = test_api._stage_info(changed_stage)
    changed_info["no_fingerprint"] = True
    changed_info["code_deps"] = [helper.path.name]
    changed = api.stage_fingerprint(
        changed_info["name"], changed_info, use_manifest_cache=False
    ).manifest
    assert _helper_native_unreadable(changed) == {helper.name}, changed
    assert changed[f"file:{helper.path.name}"] == ""
    _helper_assert_reuse(changed, reusable=False)


def test_file_hash_runtime_reference_expansion_keeps_linked_callback_provenance(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    source = (
        b"def value():\n    return 'old'\n\n"
        + b"class Node:\n"
        + b"    def __init__(self, next_node, callback):\n"
        + b"        self.next = next_node\n        self.callback = callback\n"
    )
    helper.write(source)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(source.replace(b"'old'", b"'new'"))
    helper.reload(module)
    subject = module.Node(None, kept)
    for _ in range(24):
        subject = module.Node(subject, module.value)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"subject = None\n\n\ndef stage():\n    cursor = subject\n"
        + b"    while cursor.next is not None:\n        cursor = cursor.next\n"
        + b"    return cursor.callback()\n",
    )
    stage.__globals__["subject"] = subject
    assert stage() == "old"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    manifest = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(manifest) == {helper.name}
    _helper_assert_reuse(manifest, reusable=False)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "local = subject\n    def invoke(local=0):\n        return local\n"
            + "    return invoke()",
            id="shadowed-argument",
        ),
        pytest.param(
            "local = subject\n    def invoke():\n        local = 0\n        return local\n"
            + "    return invoke()",
            id="shadowed-local",
        ),
    ],
)
def test_file_hash_nested_locals_do_not_inherit_an_unread_alias(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_LOCAL_ALIAS_SOURCE)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(_LOCAL_ALIAS_SOURCE.replace(b"'old'", b"'new'"))
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project, monkeypatch, f"subject = None\n\n\ndef stage():\n    {body}\n".encode()
    )
    stage.__globals__["subject"] = module.Box(kept)
    assert stage() == 0
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    manifest = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(manifest), manifest


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            "if flag:\n        alias = first\n    else:\n        alias = second\n"
            + "    return alias.current()",
            id="conditional-branch",
        ),
        pytest.param(
            "alias = first if flag else second\n    return alias.current()",
            id="ternary-expression",
        ),
        pytest.param(
            "try:\n        alias = second\n        may_fail()\n        alias = first\n"
            + "    except RuntimeError:\n        return alias.current()\n"
            + "    return alias.current()",
            id="exception-handler",
        ),
    ],
)
def test_file_hash_control_flow_aliases_keep_retained_callback_across_paths(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_LOCAL_ALIAS_SOURCE)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(_LOCAL_ALIAS_SOURCE.replace(b"'old'", b"'new'"))
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"flag = True\nfirst = None\nsecond = None\n\n\n"
        + b"def may_fail():\n    if not flag:\n        raise RuntimeError('boom')\n\n\n"
        + f"def stage():\n    {body}\n".encode(),
    )
    stage.__globals__["first"] = module.Box(module.value)
    stage.__globals__["second"] = module.Box(kept)
    assert stage() == "new"
    stage.__globals__["flag"] = False
    assert stage() == "old"
    stage.__globals__["flag"] = True
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)
    stage.__globals__["second"] = module.Box(module.value)
    fresh = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(fresh), fresh
    _helper_assert_reuse(fresh, reusable=True)


def test_file_hash_method_receiver_cell_parameter_keeps_retained_callback(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        b"def value():\n    return 'old'\n\n"
        + b"class Box:\n"
        + b"    def __init__(self, callback):\n        self.callback = callback\n\n"
        + b"    def current(self):\n        return (lambda: self.callback())()\n"
    )
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(source)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(source.replace(b"'old'", b"'new'"))
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"subject = None\n\n\ndef stage():\n    return subject.current()\n",
    )
    stage.__globals__["subject"] = module.Box(kept)
    assert stage() == "old"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)
    stage.__globals__["subject"] = module.Box(module.value)
    assert stage() == "new"
    fresh = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(fresh), fresh
    _helper_assert_reuse(fresh, reusable=True)


def test_file_hash_inlined_comprehension_shadowing_preserves_outer_alias(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_LOCAL_ALIAS_SOURCE)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(_LOCAL_ALIAS_SOURCE.replace(b"'old'", b"'new'"))
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"subject = None\n\n\ndef stage():\n"
        + b"    alias = subject\n"
        + b"    _ = [alias for alias in (1, 2)]\n"
        + b"    return alias.current()\n",
    )
    stage.__globals__["subject"] = module.Box(kept)
    assert stage() == "old"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)
    stage.__globals__["subject"] = module.Box(module.value)
    assert stage() == "new"
    fresh = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(fresh), fresh
    _helper_assert_reuse(fresh, reusable=True)


def test_file_hash_inplace_augmentation_preserves_instance_alias(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _LOCAL_ALIAS_SOURCE + b"\n    def __iadd__(self, delta):\n        return self\n"
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(source)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(source.replace(b"'old'", b"'new'"))
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"subject = None\n\n\ndef stage():\n"
        + b"    obj = subject\n"
        + b"    obj += 1\n"
        + b"    return obj.current()\n",
    )
    stage.__globals__["subject"] = module.Box(kept)
    assert stage() == "old"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)
    stage.__globals__["subject"] = module.Box(module.value)
    assert stage() == "new"
    fresh = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(fresh), fresh
    _helper_assert_reuse(fresh, reusable=True)


@pytest.mark.parametrize(
    ("body", "expected_old", "expected_new"),
    [
        pytest.param(
            "alias = first or second\n    return alias.current()",
            "old",
            "new",
            id="short-circuit-or",
        ),
        pytest.param(
            "if (alias := first):\n        return alias.current()\n    return ''",
            "old",
            "new",
            id="walrus",
        ),
        pytest.param(
            "a = b = first\n    return a.current(), b.current()",
            ("old", "old"),
            ("new", "new"),
            id="chained-assignment",
        ),
    ],
)
def test_file_hash_stack_copy_aliases_keep_retained_callback(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    expected_old: Any,
    expected_new: Any,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_LOCAL_ALIAS_SOURCE)
    module = helper.load(monkeypatch)
    kept = module.value
    helper.write(_LOCAL_ALIAS_SOURCE.replace(b"'old'", b"'new'"))
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"first = None\nsecond = None\n\n\n" + f"def stage():\n    {body}\n".encode(),
    )
    stage.__globals__["first"] = module.Box(kept)
    stage.__globals__["second"] = module.Box(module.value)
    assert stage() == expected_old
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert _helper_native_unreadable(found) == {helper.name}, found
    _helper_assert_reuse(found, reusable=False)
    stage.__globals__["first"] = module.Box(module.value)
    assert stage() == expected_new
    fresh = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    assert not _helper_native_unreadable(fresh), fresh
    _helper_assert_reuse(fresh, reusable=True)


@pytest.mark.parametrize(
    ("body", "expects_unreadable"),
    [
        pytest.param("m = reload_helper\n    return m.value()", False, id="module-alias"),
        pytest.param(
            "if reload_helper:\n        return reload_helper.value()\n    return ''",
            False,
            id="module-branch",
        ),
        pytest.param("return (reload_helper or other).value()", False, id="module-short-circuit"),
        pytest.param("return pass_module(reload_helper)", True, id="passed-module"),
        pytest.param("return [reload_helper][0].value()", True, id="container-module"),
        pytest.param("return reload_helper", True, id="returned-module"),
    ],
)
def test_file_hash_reloaded_module_usage_defers_emission_until_consumed(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    expects_unreadable: bool,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    unused_first_run = module.value
    helper.write(_NEW)
    helper.reload(module)
    stage = _helper_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\nother = None\n\n\n"
        + b"def pass_module(mod):\n    return mod.value()\n\n\n"
        + f"def stage():\n    {body}\n".encode(),
    )
    if body == "return reload_helper":
        assert stage() is module
    else:
        assert stage() == "new"
    info = test_api._stage_info(stage)
    info["no_fingerprint"] = True
    info["code_deps"] = [str(helper.path)]
    found = api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    if expects_unreadable:
        assert _helper_native_unreadable(found) == {helper.name}, found
        _helper_assert_reuse(found, reusable=False)
    else:
        assert found[f"file:{helper.path.name}"] == xxhash.xxh64(_NEW).hexdigest()
        assert not _helper_native_unreadable(found), found
        _helper_assert_reuse(found, reusable=True)
    assert unused_first_run() == "old"


def test_native_unreadable_stage_records_keep_the_recorders_loader_identity(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    helper = _Route(same_stat_project, "reload_helper", "project")
    helper.write(_OLD)
    loader = _UnrecordedLoader(str(helper.path), _OLD)
    monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
    module = source_races.import_with(
        helper.name, discovery._RecordingLoader(loader), str(helper.path)
    )
    assert module.value() == "old"
    record = loaded_source.digests()[helper.name]
    path, digest, reason = loaded_source._record_fields(record)
    identity = f"{type(loader).__module__}.{type(loader).__qualname__}"
    assert path == str(helper.path.resolve())
    assert not digest and identity in reason
    stage = _helper_stage(same_stat_project, monkeypatch)
    found = _helper_fingerprint(stage)
    assert _helper_native_unreadable(found.manifest) == {helper.name}
    token, carried = _helper_stage_records(found)
    assert carried is not None and carried[helper.name] == record
    loaded_source.set_coordinator(carried)
    assert loaded_source.check_stage(found.manifest, (), (), token, carried) == ([], [helper.name])
    assert any(identity in entry.message for entry in caplog.records)
    _helper_assert_reuse(found.manifest, reusable=False)


_ROW23_STAGE = b"def stage() -> str:\n    return reload_helper.value()\n"
_ROW23_VIEW_HELPER = (
    b"import numpy\n\nDATA = numpy.array([[1, 2, 3], [4, 5, 6]])\n"
    + b"assert DATA.T is not DATA.T\n"
)
_ROW23_VIEW_STAGE = (
    b"def stage() -> list[list[int]]:\n"
    + b"    value = reload_helper.DATA\n"
    + b"    for _ in range(3):\n"
    + b"        value = value.T\n"
    + b"    return value.tolist()\n"
)


def _helper_row23_source(
    root: pathlib.Path, helper: _Route, definition: bytes = _ROW23_STAGE
) -> bytes:
    declared = str(helper.path.relative_to(root))
    return (
        b"import pivot\nimport reload_helper\n\n\n"
        + f"@pivot.no_fingerprint(code_deps=[{declared!r}])\n".encode()
        + definition
        + b"\n\nwith pivot.Pipeline('row23') as pipeline:\n    pivot.stage(stage)()\n"
    )


def _helper_row23_pipeline(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helper: _Route
) -> compose.Pipeline:
    stage = _helper_stage(root, monkeypatch, _helper_row23_source(root, helper))
    return cast("compose.Pipeline", stage.__globals__["pipeline"])


def _helper_row23_assert_unreadable(
    manifest: dict[str, str], helper: _Route, root: pathlib.Path
) -> None:
    assert _helper_native_unreadable(manifest) == {helper.name}, manifest
    assert manifest[f"file:{helper.path.relative_to(root)}"] == ""
    _helper_assert_reuse(manifest, reusable=False)


@pytest.mark.parametrize("route", _ROUTES)
def test_row23_file_hash_rejects_a_second_run_that_retains_the_called_function(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    pipeline = _helper_row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    first = dict(pipeline.ensure_fingerprint(info["name"]))
    assert info["func"]() == "old"
    assert (
        first[f"file:{helper.path.relative_to(same_stat_project)}"]
        == xxhash.xxh64(_OLD).hexdigest()
    )
    _helper_assert_reuse(first, reusable=True)

    original = module.value
    helper.write(_REPLACEMENT)
    helper.reload(module, monkeypatch)

    assert sys.modules[helper.name] is module
    assert module.value is original
    assert info["func"]() == "old"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, _REPLACEMENT)
    second = pipeline.ensure_fingerprint(info["name"])
    assert second == api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    _helper_row23_assert_unreadable(second, helper, same_stat_project)
    assert pipeline.ensure_fingerprint(info["name"]) == second


@pytest.mark.parametrize("route", _ROUTES)
def test_row23_file_hash_rejects_redefined_reachable_code_with_an_unrelated_old_holder(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    module = helper.load(monkeypatch)
    unrelated_holder = [module.value]
    pipeline = _helper_row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    first = dict(pipeline.ensure_fingerprint(info["name"]))
    assert info["func"]() == "old"
    assert not _helper_native_unreadable(first), first

    helper.write(_NEW)
    helper.reload(module, monkeypatch)

    assert sys.modules[helper.name] is module
    assert module.value is not unrelated_holder[0]
    assert unrelated_holder[0]() == "old"
    assert info["func"]() == "new"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, _NEW)
    second = pipeline.ensure_fingerprint(info["name"])
    assert second == api.stage_fingerprint(info["name"], info, use_manifest_cache=False).manifest
    _helper_row23_assert_unreadable(second, helper, same_stat_project)


def _helper_row23_loaded_process(root: str, route: str) -> None:
    directory = pathlib.Path(root)
    with project.bound_root(directory), pytest.MonkeyPatch.context() as patch:
        helper = _Route(directory, "reload_helper", route)
        module = helper.load(patch)
        assert loaded_source.digest(str(helper.path)) is not None
        stage_module = _Route(directory, "reload_stage", "project").load(patch)
        pipeline = cast("compose.Pipeline", stage_module.pipeline)
        info = pipeline.get_stage("row23/stage")
        assert sys.modules[helper.name] is module
        output = info["func"]()
        manifest = pipeline.ensure_fingerprint(info["name"])
        assert not _helper_native_unreadable(manifest), manifest
        _helper_assert_reuse(manifest, reusable=True)
        print(json.dumps({"value": output, "manifest": manifest}))


def _helper_row23_run_process(root: pathlib.Path, route: str) -> dict[str, Any]:
    program = (
        "import sys\n"
        + f"sys.path.insert(0, {str(pathlib.Path(__file__).parents[2])!r})\n"
        + "from tests.fingerprint import test_reload_source as cases\n"
        + f"cases._helper_row23_loaded_process({str(root)!r}, {route!r})\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return cast("dict[str, Any]", json.loads(done.stdout))


@pytest.mark.parametrize("route", _ROUTES)
def test_row23_file_hash_of_one_recorded_run_matches_a_fresh_process(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_NEW)
    module = helper.load(monkeypatch)
    pipeline = _helper_row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    manifest = pipeline.ensure_fingerprint(info["name"])
    file_key = f"file:{helper.path.relative_to(same_stat_project)}"

    assert info["func"]() == module.value() == "new"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, _NEW)
    assert manifest[file_key] == xxhash.xxh64(_NEW).hexdigest()
    assert not _helper_native_unreadable(manifest), manifest
    _helper_assert_reuse(manifest, reusable=True)

    fresh = _helper_row23_run_process(same_stat_project, route)
    assert fresh["value"] == "new"
    assert fresh["manifest"][file_key] == manifest[file_key]


@pytest.mark.parametrize("route", _ROUTES)
def test_row23_file_hash_of_one_import_is_cached_by_the_second_cli_run(
    tmp_path: pathlib.Path, route: str
) -> None:
    root = tmp_path / "project"
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "seed.txt").write_text("seed")
    home = tmp_path / "home"
    helper = _Route(root, "reload_helper", route)
    helper.write(_NEW)
    declared = str(helper.path.relative_to(root))
    (root / "pipeline.py").write_text(
        "import pathlib\nimport sys\n"
        + "from pivot import Pipeline, no_fingerprint, stage\n\n"
        + _CLI_IMPORT_PATH[route]
        + "import reload_helper\n\n\n"
        + "@stage\n"
        + f"@no_fingerprint(code_deps=[{declared!r}])\n"
        + "def build(seed: str) -> str:\n"
        + "    return reload_helper.value() + ':' + seed\n\n\n"
        + "with Pipeline('reload') as pipeline:\n"
        + "    build(pipeline.input('seed.txt', t=str))\n"
    )
    _helper_cli_project(root, home)

    assert _helper_repro_statuses(root, home) == {"reload/build": "ran"}
    output = root / "data" / "reload" / "build.txt"
    assert output.read_text() == "new:seed"
    first = _helper_lock_manifest(root, "build")
    assert first[f"file:{declared}"] == xxhash.xxh64(_NEW).hexdigest()
    assert not any(skip.rerun_mark_reason({key: ""}) for key in first), first

    assert _helper_repro_statuses(root, home) == {"reload/build": "cached"}
    assert output.read_text() == "new:seed"
    assert _helper_lock_manifest(root, "build") == first


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(
    ("judge", "judged"),
    [
        pytest.param(loaded_source.digests, False, id="unjudged"),
        pytest.param(loaded_source.record_unseen_modules, True, id="judged-unreadable"),
    ],
)
def test_row23_file_hash_counts_an_unverified_run_before_the_first_recorder(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    judge: collections.abc.Callable[[], object],
    judged: bool,
) -> None:
    first_run = _Route(same_stat_project, "reload_helper", "project")
    first_run.write(_OLD)
    loader = importlib.machinery.SourceFileLoader(first_run.name, str(first_run.path))
    monkeypatch.setitem(sys.modules, first_run.name, types.ModuleType(first_run.name))
    module = source_races.import_with(first_run.name, loader, str(first_run.path))
    assert type(module.__loader__) is importlib.machinery.SourceFileLoader
    assert first_run.name not in loaded_source.digests()
    assert "__builtins__" in vars(module)
    original = module.value
    judge()
    assert (first_run.name in loaded_source.digests()) is judged
    assert loaded_source.digest(str(first_run.path)) is None
    helper = _Route(same_stat_project, first_run.name, route)
    pipeline = _helper_row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")

    second_source = b'def replacement() -> str:\n    return "new"\n'
    helper.write(second_source)
    helper.execute(module)

    assert sys.modules[helper.name] is module
    assert module.value is original
    assert info["func"]() == "old"
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, second_source)
    kept = pipeline.ensure_fingerprint(info["name"])
    _helper_row23_assert_unreadable(kept, helper, same_stat_project)

    # Reaching only the recorded second run must not hide the unobserved first run.
    # This control distinguishes the run counter from retained-code provenance checks.
    declared = str(helper.path.relative_to(same_stat_project))
    with compose.Pipeline("row23-current") as current:
        compose.stage(decorators.no_fingerprint(code_deps=[declared])(module.replacement))()
    current_info = current.get_stage("row23-current/replacement")
    assert current_info["func"]() == "new"
    found = current.ensure_fingerprint(current_info["name"])
    _helper_row23_assert_unreadable(found, helper, same_stat_project)


@pytest.mark.parametrize("route", _ROUTES)
def test_row23_file_hash_of_a_native_transpose_loop_finishes_and_is_reusable(
    same_stat_project: pathlib.Path, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_ROW23_VIEW_HELPER)
    _Route(same_stat_project, "reload_stage", "project").write(
        _helper_row23_source(same_stat_project, helper, _ROW23_VIEW_STAGE)
    )
    result = _helper_row23_run_process(same_stat_project, route)
    assert result["value"] == [[1, 4], [2, 5], [3, 6]]
    manifest = cast("dict[str, str]", result["manifest"])
    assert (
        manifest["file:reload_stage.py"]
        == xxhash.xxh64((same_stat_project / "reload_stage.py").read_bytes()).hexdigest()
    )
    assert (
        manifest[f"file:{helper.path.relative_to(same_stat_project)}"]
        == xxhash.xxh64(_ROW23_VIEW_HELPER).hexdigest()
    )
    assert not _helper_native_unreadable(manifest), manifest
    _helper_assert_reuse(manifest, reusable=True)


@pytest.mark.parametrize("route", _ROUTES)
def test_row23_file_hash_is_reusable_after_a_fresh_module_replaces_the_pruned_owner(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = _Route(same_stat_project, "reload_helper", route)
    helper.write(_OLD)
    with monkeypatch.context() as old_session:
        module = helper.load(old_session)
        pipeline = _helper_row23_pipeline(same_stat_project, old_session, helper)
        info = pipeline.get_stage("row23/stage")
        assert info["func"]() == "old"
        helper.write(_NEW)
        helper.reload(module, old_session)
        assert info["func"]() == "new"
        reloaded = pipeline.ensure_fingerprint(info["name"])
        _helper_row23_assert_unreadable(reloaded, helper, same_stat_project)
        retired = weakref.ref(module)
        del module, pipeline, info

    fresh = helper.load(monkeypatch)
    assert fresh is not retired()
    loaded_source.prune()
    gc.collect()
    loaded_source.prune()
    assert retired() is None, "prune must release the replaced module object"
    pipeline = _helper_row23_pipeline(same_stat_project, monkeypatch, helper)
    info = pipeline.get_stage("row23/stage")
    assert info["func"]() == fresh.value() == "new"
    manifest = pipeline.ensure_fingerprint(info["name"])
    assert (
        manifest[f"file:{helper.path.relative_to(same_stat_project)}"]
        == xxhash.xxh64(_NEW).hexdigest()
    )
    assert not _helper_native_unreadable(manifest), manifest
    _helper_assert_reuse(manifest, reusable=True)
