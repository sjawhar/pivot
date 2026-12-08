from __future__ import annotations

import _thread
import contextlib
import importlib
import json
import os
import pathlib
import sys
import threading
import types
from typing import TYPE_CHECKING, cast

import xxhash

from pivot import discovery, loaded_source
from pivot.executor import core

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SOURCE = b"def value():\n    return 1\n"
EDITED = b"def value():\n    return 200\n"
ORDERS = ("O1", "O2", "O3", "O4", "O5")


def wait(event: threading.Event) -> None:
    assert event.wait(30), "source ownership schedule did not reach its event"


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


class ScanOrder:
    """Pause real scanner boundaries, including a completed pending-loader deferral."""

    def __init__(self, order: str, name: str) -> None:
        self.order = order
        self.name = name
        self.boundary = threading.Event()
        self.resume = threading.Event()
        # The repair replaces _store with _claim; neither is a test hook.
        self.commit = "_claim" if hasattr(loaded_source, "_claim") else "_store"

    def _observe(self, frame: types.FrameType, event: str, arg: object) -> None:
        if event != "return" or frame.f_globals.get("__name__") != loaded_source.__name__:
            return
        expected = "_verified_source" if self.order == "O1" else self.commit
        if self.order not in ("O1", "O2") or frame.f_code.co_name != expected:
            return
        candidate = frame.f_locals.get("module")
        record = frame.f_locals.get("loaded")
        name = getattr(candidate, "__name__", None) or getattr(record, "module", None)
        if name != self.name or self.boundary.is_set():
            return
        self.boundary.set()
        wait(self.resume)

    def scan(self, call: Callable[[], None] = loaded_source.record_unseen_modules) -> None:
        previous = sys.getprofile()
        sys.setprofile(self._observe)
        try:
            call()
        finally:
            sys.setprofile(previous)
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
    scan.join()


def text(path: pathlib.Path, data: bytes) -> str:
    return f"{path.resolve()}\0{xxhash.xxh64(data).hexdigest()}"


def assert_owned(
    module: types.ModuleType,
    data: bytes | None,
    reason: str | None = None,
    source: str = SOURCE.decode(),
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
        assert name not in loaded_source._unseen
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


def stage_snapshot() -> tuple[str, dict[str, str] | None]:
    """Read through the stage interface available at either side of the atomic cutover."""
    if (snapshot := getattr(loaded_source, "stage_records", None)) is not None:
        return cast("tuple[str, dict[str, str] | None]", snapshot())
    stage_token = loaded_source.token()
    records = loaded_source.digests_for_stage()
    return stage_token, cast("dict[str, str] | None", records)


def source_lock() -> _thread.LockType | None:
    return next(
        (value for value in vars(loaded_source).values() if isinstance(value, _thread.LockType)),
        None,
    )


@contextlib.contextmanager
def patched(target: object, name: str, value: object) -> Iterator[None]:
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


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

    def record(self, filename: str, module: str, data: bytes) -> None:
        if module == self.name:
            self.entered.set()
            wait(self.release)
        self.original_record(filename, module, data)
        if module == self.name:
            self.recorded.set()

    def launch(self) -> None:
        self.importing = Call(lambda: importlib.import_module(self.name)).start()
        wait(self.entered)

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
        else:
            schedule.scan(self.original_scan)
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
    pathlib.Path(module.__file__).write_bytes(EDITED)
    assert_owned(module, SOURCE)
    records = loaded_source.digests()
    print(
        json.dumps(
            {
                "pid": os.getpid(),
                "parent": os.getppid(),
                "record": records[gate.name],
                "unseen": gate.name in loaded_source._unseen,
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
    assert gate.name not in loaded_source._unseen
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
        "unseen": gate.name in loaded_source._unseen,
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
