from __future__ import annotations

import collections.abc
import os
import sys
import threading
import types
from typing import TYPE_CHECKING, Any

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, fingerprint, loaded_source

if TYPE_CHECKING:
    import pathlib

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


def test_a_user_callable_cannot_borrow_a_library_label_or_source_filename(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = types.ModuleType("untrusted_spoof")
    assert fingerprint.__file__ is not None
    exec(compile(source_races.UNKNOWN_CODE, fingerprint.__file__, "exec"), vars(module))
    module.value.__module__ = "json"
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(OSError):
        loaded_source.getsource(module.value)
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from untrusted_spoof import value\n\n\ndef stage():\n    return value()\n",
    )
    found = source_races.fingerprint_stage(stage)
    assert source_races.native_unreadable(found.manifest) == {module.__name__}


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
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(source)
    module = helper.load(monkeypatch)
    if relabel:
        module.Worker.__module__ = "json"
    assert ("__firstlineno__" in vars(module.Worker)) is not relabel
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        f"from reload_helper import Worker\n\n\ndef stage():\n    return {expression}\n".encode(),
    )
    assert stage() == "old"
    before = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(before.manifest), before.manifest
    source_races.assert_reuse(before.manifest, reusable=True)

    replace(module, arguments, "changed-1", fingerprint.__file__)
    assert stage() == "changed-1"
    first = source_races.fingerprint_stage(stage)
    assert first.manifest != before.manifest
    assert source_races.native_unreadable(first.manifest) == {expected_unreadable}, first.manifest
    source_races.assert_reuse(first.manifest, reusable=False)

    replace(module, arguments, "changed-2", fingerprint.__file__)
    assert stage() == "changed-2"
    second = source_races.fingerprint_stage(stage)
    assert second.manifest != first.manifest
    assert source_races.native_unreadable(second.manifest) == {expected_unreadable}, second.manifest
    source_races.assert_reuse(second.manifest, reusable=False)


def test_replacing_a_library_class_method_reclassifies_without_a_source_revision(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert fingerprint.__file__ is not None
    bridge = source_races.bridge(monkeypatch)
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
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_bridge import Worker\n\n\ndef stage():\n    return Worker().current({})\n",
    )
    assert loaded_source.source_witness(cls) is None
    assert fingerprint.is_user_code(cls) is False
    assert stage() == 0
    before = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(before.manifest), before.manifest
    source_races.assert_reuse(before.manifest, reusable=True)
    revision = loaded_source.source_revision()
    shape = tuple(len(vars(base)) for base in cls.__mro__)

    _helper_replace_detached_staticmethod(bridge, "counter", "user", fingerprint.__file__)
    assert loaded_source.source_revision() is revision
    assert tuple(len(vars(base)) for base in cls.__mro__) == shape
    assert stage() == "user"
    assert fingerprint.is_user_code(cls) is True
    after = source_races.fingerprint_stage(stage)
    assert after.manifest != before.manifest
    assert source_races.native_unreadable(after.manifest) == {"<unknown>"}, after.manifest
    source_races.assert_reuse(after.manifest, reusable=False)

    monkeypatch.setattr(cls, "current", library_method)
    assert loaded_source.source_revision() is revision
    assert tuple(len(vars(base)) for base in cls.__mro__) == shape
    assert stage() == 0
    assert fingerprint.is_user_code(cls) is False
    restored = source_races.fingerprint_stage(stage)
    assert restored.manifest == before.manifest
    source_races.assert_reuse(restored.manifest, reusable=True)


def test_library_wraps_decorated_user_helper_stays_user_and_tracks_edits(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = source_races.Route(same_stat_project, "cm_helpers", "project")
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
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import cm_helpers\n\n\n"
        + b"def stage():\n"
        + b"    with cm_helpers.opened() as value:\n"
        + b"        return value\n",
    )
    assert stage() == "old"
    first = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(first.manifest)
    by_name = {value for key, value in first.manifest.items() if key.startswith("ext:")}
    assert "cm_helpers.opened" not in by_name, first.manifest

    helper.write(after)
    helper.load(monkeypatch)
    edited = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import cm_helpers\n\n\n"
        + b"def stage():\n"
        + b"    with cm_helpers.opened() as value:\n"
        + b"        return value\n",
    )
    assert edited() == "new"
    second = source_races.fingerprint_stage(edited)
    assert not source_races.native_unreadable(second.manifest)
    assert second.manifest != first.manifest


@pytest.mark.parametrize("no_fingerprint", [False, True], ids=["ast", "no-fingerprint"])
def test_frozen_library_classes_receive_no_unreadable_source_mark(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_fingerprint: bool
) -> None:
    assert loaded_source.source_witness(collections.abc.Mapping) is None
    assert loaded_source.source_witness(os.PathLike) is None
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import collections.abc\nimport os\n\n\n"
        + b"def stage():\n"
        + b"    mapping = isinstance({}, collections.abc.Mapping)\n"
        + b"    return mapping and not isinstance('', os.PathLike)\n",
    )
    assert stage() is True
    info = helpers.registry_stage_info(stage)
    info["no_fingerprint"] = no_fingerprint
    computed = api.stage_fingerprint(info["name"], info)
    assert not source_races.native_unreadable(computed.manifest), computed.manifest


@pytest.mark.parametrize("route", source_races.ROUTES)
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
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    module.Worker.__module__ = "json"
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        f"from reload_helper import Worker\n\n\ndef stage():\n    return {expression}\n".encode(),
    )
    assert stage() == "old"
    first = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(first.manifest), first.manifest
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
    second = source_races.fingerprint_stage(stage)
    assert second.manifest != first.manifest
    assert source_races.native_unreadable(second.manifest) == {helper.name}
    source_races.assert_reuse(second.manifest, reusable=False)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_a_poisoned_user_class_marker_keeps_its_unreadable_witness_with_a_library_module_label(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    module = source_races.resident(helper, monkeypatch)
    bridge = types.ModuleType("reload_bridge")
    entered = threading.Event()
    finished = threading.Event()

    def reenter() -> None:
        entered.set()
        helper.write(b'class Overlap:\n    VALUE = "overlap"\n')
        helper.execute(module)
        finished.set()

    vars(bridge)["reenter"] = reenter
    monkeypatch.setitem(sys.modules, bridge.__name__, bridge)
    helper.write(
        b'class Worker:\n    __module__ = "collections"\n    VALUE = "old"\n\n'
        + b"import reload_bridge\nreload_bridge.reenter()\n"
    )
    helper.execute(module)
    assert entered.is_set() and finished.is_set()
    assert "__firstlineno__" in vars(module.Worker), "class body __module__ must keep marker"
    assert module.Worker.__module__ == "collections"
    assert "collections" in sys.modules

    witness = loaded_source.source_witness(module.Worker)
    assert witness is not None, "poisoned user marker must not be dropped for a library label"
    assert witness.loaded.digest is None, witness
    assert witness.loaded.module == helper.name, witness
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)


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
    runs = loaded_source.snapshot().runs[str(path.resolve())]
    assert len(runs) == 1
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        f"from {module.__name__} import Worker\n\n\n".encode()
        + b"def stage():\n    return Worker.MARK\n",
    )
    found = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(found.manifest), found.manifest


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
    bridge = source_races.bridge(monkeypatch)
    vars(bridge)["dict_fn"] = module.REGISTRY["fn"]
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        f"import {module.__name__} as verified\n".encode()
        + b"from reload_bridge import dict_fn\n\n\n"
        + b"def stage():\n"
        + b"    with verified.opened() as first:\n"
        + b"        return first + dict_fn()\n",
    )
    assert stage() == "cmdict-fn"
    found = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(found.manifest), found.manifest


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
    helper = source_races.Route(same_stat_project, "verified_large_data", "project")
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
    stage = source_races.load_stage(same_stat_project, monkeypatch, stage_source)
    assert stage() == "initial:class"
    found = source_races.fingerprint_stage(stage)
    function_key = f"func:{module.__name__}.value"
    class_key = f"class:{module.__name__}.Worker"
    assert found.manifest[function_key] == api.manifest_value(function_key, original)
    assert found.manifest[class_key] == api.manifest_value(class_key, module.Worker)
    assert not source_races.native_unreadable(found.manifest), found.manifest
    source_races.assert_selected(helper, found, source, source)
    source_races.assert_reuse(found.manifest, reusable=True)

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
    late_stage = source_races.load_stage(same_stat_project, monkeypatch, stage_source)
    assert late_stage() == "late:class"
    late = source_races.fingerprint_stage(late_stage)
    source_races.assert_native_unreadable(helper, late, source)
    source_races.assert_reuse(late.manifest, reusable=False)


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
    found = source_races.fingerprint_stage(module.stage)
    assert not source_races.native_unreadable(found.manifest), found.manifest
    source_races.assert_reuse(found.manifest, reusable=True)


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
    found = source_races.fingerprint_stage(module.stage)
    assert source_races.native_unreadable(found.manifest) == {"foreign_default"}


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
    assert not source_races.native_unreadable(source_races.fingerprint_stage(module.stage).manifest)
    assert module.reads == 0


def test_a_file_hash_stage_never_reads_a_captured_proxys_class(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        _PROXY_SOURCE + b"def stage():\n    return proxy\n",
    )
    info = helpers.registry_stage_info(stage)
    info["no_fingerprint"] = True
    found = api.stage_fingerprint(info["name"], info).manifest
    assert not source_races.native_unreadable(found), found
    assert stage.__globals__["reads"] == 0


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


def test_a_recorded_user_class_cannot_hide_behind_a_library_module_label(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(_RUNTIME_OBJECT_SOURCE)
    module = helper.load(monkeypatch)
    module.Base.__module__ = "json"
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Base\n\n" + b"def stage():\n    return Base().current()\n",
    )
    before = source_races.fingerprint_stage(stage)
    assert stage() == "old"
    assert not source_races.native_unreadable(before.manifest), before.manifest
    namespace = dict[str, Any]()
    exec(
        compile("def replacement(self):\n    return 'changed'\n", str(helper.path), "exec"),
        namespace,
    )
    module.Base.current.__code__ = namespace["replacement"].__code__
    assert stage() == "changed"
    after = source_races.fingerprint_stage(stage)
    assert before.manifest != after.manifest
    assert source_races.native_unreadable(after.manifest) == {helper.name}, after.manifest
    source_races.assert_reuse(after.manifest, reusable=False)
