from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import operator
import sys
import threading
import types
import zipimport
from typing import TYPE_CHECKING, NamedTuple, cast, final, override

import pytest
from tests.fingerprint import source_races

from pivot import discovery, loaded_source

if TYPE_CHECKING:
    import collections.abc
    import pathlib

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


def _helper_assert_readable(module: types.ModuleType, path: pathlib.Path, data: bytes) -> None:
    assert loaded_source.digests()[module.__name__] == source_races.text(path, data)
    assert loaded_source.digest(str(path)) == source_races.text(path, data).split("\0")[1]
    assert loaded_source.getsource(module.value) == source_races.NEW.decode()


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_fresh_source_object_is_readable(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.NEW)
    module = helper.load(monkeypatch)
    stage = source_races.load_stage(same_stat_project, monkeypatch)

    assert stage() == "new"
    _helper_assert_readable(module, helper.path, source_races.NEW)
    assert loaded_source.getsource(module.value.__code__) == source_races.NEW.decode()
    fresh = source_races.fingerprint_stage(stage)
    assert f"func:{module.__name__}.value" in fresh.manifest
    source_races.assert_selected(helper, fresh, source_races.NEW, source_races.NEW)


class _Kept(NamedTuple):
    before: bytes
    after: bytes
    target: str
    stage_source: bytes
    expected_source: str


_FUNCTION_STAGES = (
    pytest.param(
        _Kept(
            source_races.OLD,
            source_races.REPLACEMENT + source_races.NEW_ONLY,
            "value",
            b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
            source_races.OLD.decode(),
        ),
        id="function-left-in-namespace",
    ),
    pytest.param(
        _Kept(
            source_races.OLD,
            source_races.REPLACEMENT + source_races.NEW_ONLY,
            "value.__code__",
            b"import reload_helper\n\n\ndef stage():\n    return reload_helper.value()\n",
            source_races.OLD.decode(),
        ),
        id="code-object",
    ),
    pytest.param(
        _Kept(
            source_races.OLD,
            source_races.NEW + source_races.NEW_ONLY,
            "value",
            source_races.STAGE,
            source_races.OLD.decode(),
        ),
        id="external-from-import",
    ),
)
_KEPT_FUNCTIONS = (
    *_FUNCTION_STAGES,
    pytest.param(
        _Kept(
            b'class Worker:\n    def value(self):\n        return "old"\n',
            b'class Replacement:\n    def value(self):\n        return "new"\n'
            + source_races.NEW_ONLY,
            "Worker.value",
            b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Worker().value()\n",
            '    def value(self):\n        return "old"\n',
        ),
        id="method-left-in-namespace",
    ),
)


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("kept", _KEPT_FUNCTIONS)
def test_kept_function_code_reads_the_run_that_compiled_it(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    kept: _Kept,
) -> None:
    """A function keeps its code object's provenance: never the replacement run's lines."""
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(kept.before)
    module = helper.load(monkeypatch)
    target = operator.attrgetter(kept.target)(module)
    stage = source_races.load_stage(same_stat_project, monkeypatch, kept.stage_source)
    helper.write(kept.after)
    helper.reload(module)

    assert stage() == "old", "Python must retain the executable code this case exercises"
    assert loaded_source.getsource(target) == kept.expected_source
    source_races.assert_new_only_stage_stays_readable(
        same_stat_project, monkeypatch, helper, module
    )


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("kept", _FUNCTION_STAGES)
def test_identical_stage_bodies_calling_kept_and_fresh_functions_have_different_manifests(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    kept: _Kept,
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(kept.before)
    module = helper.load(monkeypatch)
    old_stage = source_races.load_stage(same_stat_project, monkeypatch, kept.stage_source)
    helper.write(kept.after)
    helper.reload(module)
    assert old_stage() == "old"
    old = source_races.fingerprint_stage(old_stage)
    source_races.assert_selected(helper, old, kept.before, kept.after)
    source_races.assert_new_only_stage_stays_readable(
        same_stat_project, monkeypatch, helper, module
    )

    fresh_source = kept.before.replace(b'"old"', b'"new"')
    helper.write(fresh_source)
    helper.load(monkeypatch)
    fresh_stage = source_races.load_stage(same_stat_project, monkeypatch, kept.stage_source)
    assert fresh_stage() == "new"
    fresh = source_races.fingerprint_stage(fresh_stage)
    source_races.assert_selected(helper, fresh, fresh_source, fresh_source)
    assert old.manifest != fresh.manifest, (
        "equal complete manifests must not certify stages that execute different helper code"
    )


_UNRELATED_FILE = b'def value():\n    return "file text"\n'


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
    exec(
        compile(source_races.UNKNOWN_CODE, str(unrelated), "exec", dont_inherit=True), vars(module)
    )
    monkeypatch.setitem(sys.modules, name, module)
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from unknown_helper import value\n\n\ndef stage():\n    return value()\n",
    )

    assert stage() == "compiled A"
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    unknown = source_races.fingerprint_stage(stage)
    assert name in source_races.native_unreadable(unknown.manifest), unknown.manifest
    token, carried = source_races.stage_records(unknown)
    assert carried is not None, "the stage's unreadable projection must travel with it"
    assert loaded_source._record_fields(carried[name])[1] == ""
    assert name in loaded_source.check_stage(unknown.manifest, (), (), token, carried)[1]


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("original_loader", ["untrusted", "pre-recorder"])
def test_kept_code_without_compilation_provenance_takes_the_native_unreadable_path(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    original_loader: str,
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    first_loader: importlib.abc.Loader
    if original_loader == "untrusted":
        first_loader = discovery._RecordingLoader(
            source_races.UnrecordedLoader(str(helper.path), source_races.OLD)
        )
    elif route == "project":
        first_loader = importlib.machinery.SourceFileLoader(helper.name, str(helper.path))
    else:
        first_loader = cast(
            "importlib.abc.Loader", cast("object", zipimport.zipimporter(str(helper.archive)))
        )
    monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
    module = source_races.import_with(helper.name, first_loader, str(helper.path))
    stage = source_races.load_stage(same_stat_project, monkeypatch)
    helper.write(source_races.REPLACEMENT + source_races.NEW_ONLY)
    helper.reload(module)

    assert stage() == "old"
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    unknown = source_races.fingerprint_stage(stage)
    source_races.assert_native_unreadable(
        helper, unknown, source_races.REPLACEMENT + source_races.NEW_ONLY
    )
    source_races.assert_new_only_stage_stays_readable(
        same_stat_project, monkeypatch, helper, module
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


def _helper_overlap_stays_unreadable(
    helper: source_races.Route, module: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = module.overlap_only
    assert old() == "overlap"
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [helper.name])
    assert loaded_source._record_fields(loaded_source.digests()[helper.name])[1] == ""
    assert loaded_source.digest(str(helper.path)) is None
    with pytest.raises(OSError):
        loaded_source.getsource(old)

    helper.write(source_races.NEW)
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
    _helper_assert_readable(fresh, helper.path, source_races.NEW)
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [])


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_reentrant_exec_module_overlap_stays_unreadable_after_a_later_clean_reload(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    module = source_races.resident(helper, monkeypatch)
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
    helper.write(source_races.OLD + b"\nimport reload_bridge\nreload_bridge.reenter()\n")
    helper.execute(module)
    assert entered.is_set() and finished.is_set()
    _helper_overlap_stays_unreadable(helper, module, monkeypatch)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_concurrent_direct_exec_module_overlap_stays_unreadable_after_a_clean_reload(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    module = source_races.resident(helper, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    bridge = types.ModuleType("reload_bridge")

    def pause() -> None:
        entered.set()
        source_races.wait(release)

    vars(bridge)["pause"] = pause
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    helper.write(source_races.OLD + b"\nimport reload_bridge\nreload_bridge.pause()\n")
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


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_reentry_after_the_inner_body_before_outer_recording_publication_is_an_overlap(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.OLD)
    module = source_races.resident(helper, monkeypatch)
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


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_transparent_recording_wrapper_delegates_one_readable_execution(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.NEW)
    proxy = source_races.ProxyLoader(helper.loader())
    monkeypatch.setitem(sys.modules, helper.name, types.ModuleType(helper.name))
    module = source_races.import_with(
        helper.name, discovery._RecordingLoader(proxy), str(helper.path)
    )

    assert module.value() == "new"
    _helper_assert_readable(module, helper.path, source_races.NEW)
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [])


def test_one_project_loader_shared_by_two_module_objects_keeps_each_bodys_source(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thread A compiles the old bytes and pauses where the real `read_code` returns, before
    `get_code` takes the bytes it read. The same public loader then runs the new bytes into
    another module object of that name. Each object reads its own body's source, and sharing a
    name and a loader is no overlap of one object."""
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(source_races.OLD)
    loader = discovery._ProjectSourceLoader(helper.name, str(helper.path))
    first = source_races.resident(helper, monkeypatch)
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
        helper.write(source_races.NEW)
        monkeypatch.setitem(sys.modules, helper.name, second)
        loader.exec_module(second)
    finally:
        release.set()
        running.join()

    assert (first.value(), second.value()) == ("old", "new")
    assert loaded_source.getsource(first.value) == source_races.OLD.decode()
    assert loaded_source.getsource(second.value) == source_races.NEW.decode()
    assert loaded_source.digests()[helper.name] == source_races.text(helper.path, source_races.NEW)
    assert loaded_source.check_stage({}, (), {helper.name}, "", None) == ([], [])


def test_native_unreadable_stage_records_keep_the_recorders_loader_identity(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(source_races.OLD)
    loader = source_races.UnrecordedLoader(str(helper.path), source_races.OLD)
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
    stage = source_races.load_stage(same_stat_project, monkeypatch)
    found = source_races.fingerprint_stage(stage)
    assert source_races.native_unreadable(found.manifest) == {helper.name}
    token, carried = source_races.stage_records(found)
    assert carried is not None and carried[helper.name] == record
    loaded_source.set_coordinator(carried)
    assert loaded_source.check_stage(found.manifest, (), (), token, carried) == ([], [helper.name])
    assert any(identity in entry.message for entry in caplog.records)
    source_races.assert_reuse(found.manifest, reusable=False)
