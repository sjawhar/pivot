from __future__ import annotations

import contextlib
import gc
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import sys
import threading
import time
import types
import zipfile
import zipimport
from typing import TYPE_CHECKING, Any, NamedTuple, cast, final, override

import xxhash

from pivot import decision_inputs, discovery, explain, fingerprint, loaded_source, skip
from pivot.executor import core
from pivot.storage import cache, disk
from pivot.storage import store as store_mod
from pivot.types import LockData

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    import pytest

    from pivot import compose, source_compilation

SOURCE = b"def value():\n    return 1\n"
SOURCE_TEXT = SOURCE.decode()
EDITED = b"def value():\n    return 200\n"
ORDERS = ("O1", "O2", "O3", "O4", "O5")


def wait(event: threading.Event) -> None:
    assert event.wait(30), "source ownership schedule did not reach its event"


def _profiled[T](
    observe: Callable[[types.FrameType, str, object], None],
    call: Callable[[], T],
) -> T:
    """Run `call` with `observe` as this thread's profiler; it replaces no call or result."""
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        return call()
    finally:
        sys.setprofile(previous)


@contextlib.contextmanager
def _collector_restored() -> Iterator[None]:
    """Collect only where a schedule arms its cycle, then give the collector its state back."""
    enabled = gc.isenabled()
    thresholds = gc.get_threshold()
    gc.disable()
    try:
        yield
    finally:
        gc.disable()
        gc.set_threshold(*thresholds)
        if enabled:
            gc.enable()


@final
class Call[T]:
    def __init__(self, call: Callable[[], T]) -> None:
        self.call = call
        self.result = list[T]()
        self.errors = list[BaseException]()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            self.result.append(self.call())
        except BaseException as error:
            self.errors.append(error)

    def start(self) -> Call[T]:
        self.thread.start()
        return self

    def join(self) -> T:
        self.thread.join(30)
        assert not self.thread.is_alive(), "source ownership thread did not finish"
        if self.errors:
            raise self.errors[0]
        return self.result[0]


@final
class ScanOrder:
    """Pause real scanner boundaries, including a completed pending-loader deferral."""

    def __init__(self, order: str, name: str) -> None:
        self.order = order
        self.paused = False
        self.name = name
        self.boundary = threading.Event()
        self.resume = threading.Event()

    def _observe(self, frame: types.FrameType, event: str, arg: object) -> None:
        if event != "return" or frame.f_globals.get("__name__") != loaded_source.__name__:
            return
        expected = "_verified_source" if self.order == "O1" else "_claim"
        if self.order not in ("O1", "O2") or frame.f_code.co_name != expected:
            return
        candidate = frame.f_locals.get("module")
        record = frame.f_locals.get("loaded")
        name = getattr(candidate, "__name__", None) or getattr(record, "module", None)
        if name != self.name or self.boundary.is_set():
            return
        self.paused = True
        self.boundary.set()
        wait(self.resume)

    def scan(self, call: Callable[[], None] = loaded_source.record_unseen_modules) -> None:
        try:
            _profiled(self._observe, call)
        finally:
            # A repaired pending fast path need not reach _verified_source or a commit.
            self.boundary.set()


def ordered_scan(order: str, name: str, publish: Callable[[], None]) -> None:
    schedule = ScanOrder(order, name)
    if order == "O4":
        publish()
        schedule.scan()
        return
    if order == "O3":
        schedule.scan()
        publish()
        return
    scan = Call(schedule.scan).start()
    try:
        wait(schedule.boundary)
        publish()
    finally:
        schedule.resume.set()
    assert schedule.paused, f"source race order {order} did not reach its boundary for {name}"
    scan.join()


def text(path: pathlib.Path, data: bytes) -> str:
    return f"{path.resolve()}\0{xxhash.xxh64(data).hexdigest()}"


def assert_owned(
    module: types.ModuleType,
    data: bytes | None,
    reason: str | None = None,
    source: str = SOURCE_TEXT,
    value: int = 1,
) -> None:
    name = module.__name__
    path = pathlib.Path(module.value.__code__.co_filename)
    expected = text(path, data) if data is not None else f"{path.resolve()}\0\0{reason}"
    expected_check = ([], []) if data is not None else ([], [name])
    for _ in range(2):
        records = loaded_source.digests()
        assert records[name] == expected
        assert loaded_source.digest(str(path)) == (
            None if data is None else xxhash.xxh64(data).hexdigest()
        )
        assert loaded_source.digest(str(path.resolve())) == loaded_source.digest(str(path))
        assert name not in loaded_source.snapshot().unseen
        loaded_source.set_coordinator(records)
        assert (
            loaded_source.check_stage(
                {f"func:{name}.value": "h"}, (), {name}, loaded_source._token_of(records), None
            )
            == expected_check
        )
        if data is not None:
            assert module.value() == value
            assert loaded_source.getsource(module.value) == source
        loaded_source.prune()
        assert loaded_source.token() == loaded_source._token_of(loaded_source.digests())


@contextlib.contextmanager
def patched(target: object, name: str, value: object) -> Iterator[None]:
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


class _AdmittedSourceLoader(discovery._ProjectSourceLoader):
    """Run Pivot's loader without its exact-type pending-scan exemption."""


@final
class ImportGate:
    def __init__(self, name: str, order: str) -> None:
        self.name = name
        self.order = order
        self.entered = threading.Event()
        self.release = threading.Event()
        self.recorded = threading.Event()
        self.importing: Call[types.ModuleType] | None = None
        self.before = dict[str, str]()
        self.pending_check: tuple[list[str], list[str]] | None = None
        self.original_record = loaded_source.record
        self.original_scan = loaded_source.record_unseen_modules

    def record(
        self,
        filename: str,
        module: str,
        data: bytes,
        *,
        prepared: source_compilation.PreparedCode | None = None,
        recorder: bool = True,
    ) -> None:
        if module == self.name:
            self.entered.set()
            wait(self.release)
        self.original_record(filename, module, data, prepared=prepared, recorder=recorder)
        if module == self.name:
            self.recorded.set()

    def launch(self) -> None:
        self.importing = Call(self._import).start()
        wait(self.entered)

    def _import(self) -> types.ModuleType:
        if self.order not in ("O1", "O2", "O3"):
            return importlib.import_module(self.name)
        # Exact pending loaders never reach scanner admission. This subclass executes Pivot's
        # real compiler/recorder, but both scanners can judge it before that recorder publishes.
        spec = importlib.util.find_spec(self.name)
        assert spec is not None and spec.origin is not None
        finder = ServingFinder(
            self.name, _AdmittedSourceLoader(self.name, spec.origin), spec.origin
        )
        with patched(sys, "meta_path", [finder, *sys.meta_path]):
            return importlib.import_module(self.name)

    def scan(self) -> None:
        if not self.entered.is_set() or self.release.is_set():
            self.original_scan()
            return
        schedule = ScanOrder(self.order, self.name)
        if self.order == "O4":
            self.release.set()
            wait(self.recorded)
            schedule.scan(self.original_scan)
        elif self.order in ("O1", "O2"):
            controller = Call(lambda: self._release_at_boundary(schedule)).start()
            try:
                schedule.scan(self.original_scan)
            finally:
                schedule.boundary.set()
                schedule.resume.set()
            controller.join()
            assert schedule.paused, f"source race order {self.order} did not pause for {self.name}"
        else:
            schedule.scan(self.original_scan)
            if self.order == "O3":
                fallback = loaded_source.digests()
                assert self.name in fallback and not fallback[self.name].split("\0")[1]
                assert self.name in loaded_source.snapshot().unseen
            self.before = loaded_source.digests_for_workers()
            self.pending_check = loaded_source.check_stage(
                {}, (), {self.name}, loaded_source._token_of(self.before), None
            )
            self.release.set()
        assert self.importing is not None
        self.importing.join()

    def _release_at_boundary(self, schedule: ScanOrder) -> None:
        wait(schedule.boundary)
        self.release.set()
        wait(self.recorded)
        schedule.resume.set()

    @contextlib.contextmanager
    def installed(self) -> Iterator[None]:
        with (
            patched(loaded_source, "record", self.record),
            patched(loaded_source, "record_unseen_modules", self.scan),
        ):
            try:
                yield
            finally:
                self.release.set()
                if self.importing is not None:
                    self.importing.join()


def initializer(root: str, order: str) -> None:
    gate = ImportGate("startup_plugin", order)
    discovery.install_user_code_loader(root)
    with gate.installed():
        gate.launch()
        core._init_worker(os.getppid(), None, {})
    module = sys.modules[gate.name]
    assert isinstance(module, types.ModuleType)
    if order == "O5":
        assert gate.name not in gate.before
        assert gate.pending_check == ([], [])
    filename = module.__file__
    assert filename is not None
    pathlib.Path(filename).write_bytes(EDITED)
    assert_owned(module, SOURCE)
    records = loaded_source.digests()
    print(
        json.dumps(
            {
                "pid": os.getpid(),
                "parent": os.getppid(),
                "record": records[gate.name],
                "unseen": gate.name in loaded_source.snapshot().unseen,
                "check": loaded_source.check_stage(
                    {}, (), {gate.name}, loaded_source._token_of(records), None
                ),
            }
        )
    )


_cli_gate: ImportGate | None = None
_cli_enabled = False
_cli_root: pathlib.Path | None = None


def launch_cli_import() -> None:
    if _cli_enabled:
        assert _cli_gate is not None
        _cli_gate.launch()
    else:
        importlib.import_module("plugin")


def install_cli(root: str, order: str, caller: str) -> None:
    global _cli_gate, _cli_enabled, _cli_root
    coordinator = os.environ.setdefault("SOURCE_RACE_COORDINATOR", str(os.getpid()))
    is_coordinator = int(coordinator) == os.getpid()
    _cli_enabled = is_coordinator if caller == "discovery" else not is_coordinator
    _cli_root = pathlib.Path(root)
    if not _cli_enabled:
        return
    gate = _cli_gate = ImportGate("plugin", order)
    loaded_source.record = gate.record
    loaded_source.record_unseen_modules = _cli_scan


def _cli_scan() -> None:
    assert _cli_gate is not None and _cli_root is not None
    gate = _cli_gate
    active = gate.entered.is_set() and not gate.release.is_set()
    gate.scan()
    if not active:
        return
    module = sys.modules[gate.name]
    assert isinstance(module, types.ModuleType)
    if gate.order == "O5":
        assert gate.name not in gate.before
        assert gate.pending_check == ([], [])
    records = loaded_source.digests()
    check = loaded_source.check_stage({}, (), {gate.name}, "", records)
    assert records[gate.name] == text(_cli_root / "plugin.py", SOURCE)
    assert gate.name not in loaded_source.snapshot().unseen
    assert check == ([], [])
    path = _cli_root / "plugin.py"
    path.write_bytes(EDITED)
    try:
        assert loaded_source.getsource(module.value) == SOURCE.decode()
        assert module.value() == 1
    finally:
        path.write_bytes(SOURCE)
    loaded_source.prune()
    assert loaded_source.digests()[gate.name] == records[gate.name]
    assert loaded_source.token() == loaded_source._token_of(loaded_source.digests())
    report = {
        "record": records[gate.name],
        "unseen": gate.name in loaded_source.snapshot().unseen,
        "check": check,
        "before": gate.before,
        "pending_check": gate.pending_check,
    }
    (_cli_root / f"source-race-{os.getpid()}.json").write_text(json.dumps(report))


def load_runtime(path: pathlib.Path) -> str:
    return (
        "import importlib.util, sys\n"
        f"_spec = importlib.util.spec_from_file_location('_pivot_source_race', {str(path)!r})\n"
        "_module = importlib.util.module_from_spec(_spec)\n"
        "sys.modules[_spec.name] = _module\n"
        "_spec.loader.exec_module(_module)\n"
    )


_difference_gate: ImportGate | None = None
_difference_unreadable = False
DIFFERENCE_REASON = "the coordinator's loader could not supply the source it executed"


def install_difference(root: str, unreadable: bool) -> None:
    global _difference_gate, _difference_unreadable
    coordinator = os.environ.setdefault("SOURCE_RACE_COORDINATOR", str(os.getpid()))
    _difference_unreadable = unreadable
    if int(coordinator) == os.getpid():
        return
    (pathlib.Path(root) / "plugin.py").write_bytes(EDITED)
    _difference_gate = ImportGate("plugin", "O5")
    loaded_source.record = _difference_gate.record


def different_source_value() -> int:
    if _difference_gate is None:
        module = importlib.import_module("plugin")
        if _difference_unreadable:
            loaded_source.record_loaded_module(module, None, DIFFERENCE_REASON)
    else:
        gate = _difference_gate
        gate.launch()
        try:
            loaded_source.record_user_modules()
            gate.original_scan()
            pending = loaded_source.digests_for_workers()
            assert "plugin" not in pending
            wanted = loaded_source.coordinator_record("plugin")
            assert wanted is not None
            assert loaded_source.check_stage({}, (), {"plugin"}, "", {"plugin": wanted}) == (
                ([], ["plugin"]) if _difference_unreadable else ([], [])
            )
        finally:
            gate.release.set()
        assert gate.importing is not None
        module = gate.importing.join()
        assert loaded_source.getsource(module.value) == EDITED.decode()
    return cast("int", module.value())


def import_with(name: str, loader: importlib.abc.Loader, path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_loader(name, loader, origin=path)
    assert spec is not None and spec.loader is not None
    spec.has_location = True
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def started_now(monkeypatch: Any) -> None:
    """Place process start ahead of files written before this call."""
    started = time.time_ns() + loaded_source._CHANGE_TIME_SLACK_NS
    start = loaded_source._Start(started, started)
    monkeypatch.setattr(loaded_source, "_process_start_ns", lambda: start)


class ProxyLoader(importlib.abc.Loader):
    """Delegate create_module, exec_module and attribute lookup to an inner loader."""

    _loader: importlib.abc.Loader

    def __init__(self, loader: importlib.abc.Loader) -> None:
        self._loader = loader

    def __getattr__(self, name: str) -> object:
        return getattr(self._loader, name)

    @override
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return self._loader.create_module(spec)

    @override
    def exec_module(self, module: types.ModuleType) -> None:
        self._loader.exec_module(module)


class ServingFinder(importlib.abc.MetaPathFinder):
    """Serve one named module from a given loader ahead of sys.meta_path."""

    _name: str
    _loader: object
    _location: str | None

    def __init__(self, name: str, loader: object, location: str | None = None) -> None:
        self._name = name
        self._loader = loader
        self._location = location

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self._name:
            return None
        loader = cast("importlib.abc.Loader", self._loader)
        if self._location is not None:
            return importlib.util.spec_from_file_location(fullname, self._location, loader=loader)
        return importlib.util.spec_from_loader(fullname, loader)


ROUTES = ("project", "zip")
OLD = b'def value():\n    return "old"\n'
NEW = b'def value():\n    return "new"\n'
REPLACEMENT = b'def replacement():\n    return "new"\n'
NEW_ONLY = b'\n\ndef new_only():\n    return "new-only"\n'
STAGE = b"from reload_helper import value\n\n\ndef stage():\n    return value()\n"
_NEW_ONLY_STAGE = b"from reload_helper import new_only\n\n\ndef stage():\n    return new_only()\n"
CLASS_A = b'class Worker:\n    def value(self):\n        return "old"\n'
CLASS_NEW = b'class Worker:\n    def value(self):\n        return "new"\n'
KEPT_CLASS_STAGE = (
    b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker().value()\n"
)
MARK_STAGE = b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker.MARK\n"
INSTANCE_STAGE = b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker().mark\n"
REBUILD = (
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
MARKER_CHANGES = {
    "removed": 'del namespace["__firstlineno__"]',
    "plain-int": 'namespace["__firstlineno__"] = int(str(namespace["__firstlineno__"]))',
}

NO_FIRSTLINE_SOURCES = {
    "same-module-assignment": (
        b'class Worker:\n    MARK = "new"\n\n' + b"Worker.__module__ = Worker.__module__\n"
    ),
    "rebuilt-namespace": REBUILD.format(change=MARKER_CHANGES["removed"]).encode(),
    "factory": (
        b"def make():\n"
        + b'    return type("Worker", (), {"__module__": __name__, "MARK": "new"})\n\n\n'
        + b"Worker = make()\n"
    ),
}

SHARED_EMPTY = b'class Worker:\n    VALUE = 1\n    mark = "old"\n'
SHARED_AFTER = SHARED_EMPTY.replace(b'"old"', b'"new"') + NEW_ONLY
UNKNOWN_CODE = b'def value():\n    return "compiled A"\n'
NATIVE_MARK = f"{skip.UNREADABLE_SOURCE_KEY_PREFIX}reload_helper"
_ROW23_STAGE = b"def stage() -> str:\n    return reload_helper.value()\n"


@final
class Route:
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
        return import_with(self.name, self.loader(), str(self.path))

    def reload(
        self, module: types.ModuleType, monkeypatch: pytest.MonkeyPatch | None = None
    ) -> None:
        finder = ServingFinder(self.name, self.loader(), str(self.path))
        if monkeypatch is not None:
            with monkeypatch.context() as patch:
                patch.setattr(sys, "meta_path", [finder, *sys.meta_path])
                assert importlib.reload(module) is module
            return
        with patched(sys, "meta_path", [finder, *sys.meta_path]):
            assert importlib.reload(module) is module

    def create(self) -> types.ModuleType:
        """A module object this route's loader creates, as the import system creates one before
        its body runs. Its spec names no location, so creation sets no `__file__` or `__cached__`
        and the namespace holds the keys a bare `types.ModuleType` holds until `execute`."""
        spec = importlib.util.spec_from_loader(self.name, self.loader(), origin=str(self.path))
        assert spec is not None
        return importlib.util.module_from_spec(spec)

    def execute(self, module: types.ModuleType) -> None:
        loader = self.loader()
        spec = importlib.util.spec_from_loader(self.name, loader, origin=str(self.path))
        assert spec is not None
        spec.has_location = True
        module.__spec__ = spec
        module.__loader__ = loader
        module.__file__ = str(self.path)
        loader.exec_module(module)


def load_stage(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, source: bytes = STAGE
) -> types.FunctionType:
    route = Route(root, "reload_stage", "project")
    route.write(source)
    module = route.load(monkeypatch)
    return cast("types.FunctionType", module.stage)


class Fingerprinted(NamedTuple):
    """Test-only evidence: one stage's manifest and the fingerprint scope that collected the
    source its walk actually selected, so the records the stage carries come from that selection
    and not from the manifest's hashes."""

    manifest: dict[str, str]
    scope: fingerprint.StageFingerprintScope


def fingerprint_stage(stage: Callable[[], object]) -> Fingerprinted:
    with fingerprint.stage_fingerprint_scope("reload/stage", None) as scope:
        manifest = fingerprint.get_stage_fingerprint(stage)
    return Fingerprinted(manifest, scope)


def stage_records(stage: Fingerprinted) -> tuple[str, dict[str, str] | None]:
    return loaded_source.stage_records(stage.manifest, stage.scope["source_evidence"].records)


def assert_selected(helper: Route, stage: Fingerprinted, selected: bytes, latest: bytes) -> None:
    """The stage carries the readable record of the run whose code it reached, while the bulk
    record stays the latest run's."""
    assert helper.name not in native_unreadable(stage.manifest), stage.manifest
    token, carried = stage_records(stage)
    assert carried is not None, "the stage's own selection must travel with it"
    assert carried[helper.name] == text(helper.path, selected)
    assert loaded_source.digests()[helper.name] == text(helper.path, latest)
    assert loaded_source.check_stage(stage.manifest, (), (), token, carried) == ([], [])


def native_unreadable(manifest: dict[str, str]) -> set[str]:
    return skip.unreadable_source_modules(manifest)


def assert_native_unreadable(helper: Route, stage: Fingerprinted, latest: bytes) -> None:
    """The stage's projection is unreadable; the bulk record stays the latest execution's."""
    assert helper.name in native_unreadable(stage.manifest), stage.manifest
    token, carried = stage_records(stage)
    assert carried is not None, "a stage-local unreadable projection must travel with the stage"
    assert loaded_source._record_fields(carried[helper.name])[1] == ""
    assert helper.name in loaded_source.check_stage(stage.manifest, (), (), token, carried)[1]
    latest_digest = loaded_source._record_fields(loaded_source.digests()[helper.name])[1]
    assert latest_digest == xxhash.xxh64(latest).hexdigest()


def assert_new_only_stage_stays_readable(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    helper: Route,
    module: types.ModuleType,
) -> None:
    """A stage fingerprinted after a kept-code stage, reaching only B, is not contaminated."""
    stage = load_stage(root, monkeypatch, _NEW_ONLY_STAGE)
    assert stage() == "new-only"
    assert loaded_source.getsource(module.new_only) == NEW_ONLY.decode().lstrip("\n")
    new_only = fingerprint_stage(stage)
    assert f"func:{helper.name}.new_only" in new_only.manifest
    assert helper.name not in native_unreadable(new_only.manifest), new_only.manifest
    token, carried = stage_records(new_only)
    assert carried is not None
    assert carried[helper.name] == loaded_source.digests()[helper.name]
    assert loaded_source._record_fields(carried[helper.name])[1] != ""
    assert loaded_source.check_stage(new_only.manifest, (), (), token, carried) == ([], [])


def bridge(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType("reload_bridge")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def resident(helper: Route, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType(helper.name)
    module.__file__ = str(helper.path)
    monkeypatch.setitem(sys.modules, helper.name, module)
    return module


@final
class UnrecordedLoader(importlib.abc.Loader):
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


CACHE_CASES = {
    "function": _CacheCase(OLD, NEW, STAGE, True, (("value", NEW.decode()),)),
    "class": _CacheCase(
        CLASS_A,
        CLASS_NEW,
        KEPT_CLASS_STAGE,
        False,
        (
            ("Worker", CLASS_NEW.decode()),
            ("Worker.value", '    def value(self):\n        return "new"\n'),
        ),
    ),
    "shared-slot": _CacheCase(SHARED_EMPTY, SHARED_AFTER, INSTANCE_STAGE, False, ()),
    **{
        name: _CacheCase(source.replace(b'"new"', b'"old"'), source, MARK_STAGE, False, ())
        for name, source in NO_FIRSTLINE_SOURCES.items()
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


@final
class UnsafeOrigin:
    def __init__(self) -> None:
        self.reads = 0

    @property
    def origin(self) -> str:
        self.reads += 1
        raise AssertionError("a user origin getter must never run")


def source_free(
    root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    code: types.CodeType | None = None,
) -> tuple[types.ModuleType, UnsafeOrigin]:
    module = types.ModuleType("source_free")
    namespace = vars(module)
    unsafe = UnsafeOrigin()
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


def run_cache_reached(manifest: dict[str, str], lock: LockData | None) -> bool:
    root = pathlib.Path(".")
    store = store_mod.WorkspaceStore(
        project_root=root,
        pipeline_name="reuse",
        input_bindings={},
        cache_dir=root / ".pivot" / "cache" / "files",
    )
    remote_calls = list[str]()

    def read_remote(_stage: skip.DecisionStage, run_key: str) -> tuple[None, list[str]]:
        remote_calls.append(run_key)
        return None, []

    decision = skip.decide(
        skip.DecisionStage(
            name="reuse/stage",
            deps={},
            outs=[],
            incremental=False,
            unsafe_fingerprint=False,
            fingerprint=dict(manifest),
            params_instance=None,
            overrides=None,
            instance_of=None,
        ),
        lock,
        decision_inputs.Observer(
            store,
            None,
            state_dir=root / ".pivot",
            project_root=root,
            tracked=explain.UNTRACKED,
            remote=read_remote,
            published=cache.Published(store.cache_dir),
            view=disk.DISK,
        ),
        force=False,
    )
    assert decision.outcome == "run"
    return bool(remote_calls)


def assert_reuse(manifest: dict[str, str], *, reusable: bool) -> None:
    lock = LockData(code_manifest=manifest, params={}, dep_hashes={}, output_hashes={})
    decision = skip.check_stage(lock, dict(manifest), {}, {}, [])
    assert decision["changed"] is not reusable
    assert run_cache_reached(manifest, None) is reusable
    if not reusable:
        assert run_cache_reached(manifest, lock) is False


def row23_source(root: pathlib.Path, helper: Route, definition: bytes = _ROW23_STAGE) -> bytes:
    declared = str(helper.path.relative_to(root))
    return (
        b"import pivot\nimport reload_helper\n\n\n"
        + f"@pivot.no_fingerprint(code_deps=[{declared!r}])\n".encode()
        + definition
        + b"\n\nwith pivot.Pipeline('row23') as pipeline:\n    pivot.stage(stage)()\n"
    )


def row23_pipeline(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, helper: Route
) -> compose.Pipeline:
    stage = load_stage(root, monkeypatch, row23_source(root, helper))
    return cast("compose.Pipeline", stage.__globals__["pipeline"])


def row23_assert_unreadable(manifest: dict[str, str], helper: Route, root: pathlib.Path) -> None:
    assert native_unreadable(manifest) == {helper.name}, manifest
    assert manifest[f"file:{helper.path.relative_to(root)}"] == ""
    assert_reuse(manifest, reusable=False)
