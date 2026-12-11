import collections.abc
import contextlib
import copy
import functools
import importlib.util
import io
import pathlib
import sys
import threading
import types
from typing import Any, NamedTuple, final

import pytest

from pivot import discovery, exceptions, fingerprint, project
from pivot.executor import core

type _Trace = collections.abc.Callable[[types.FrameType, str, object], _Trace | None]

# The `slots-callback` shape of `test_fingerprint_gaps.py`: a dataclass default built from another
# module's `__slots__` class, reached through a partial's argument.
_SETTINGS_SOURCE = """\
VALUE = "A"


class Callback:
    __slots__ = ("callback",)

    def __init__(self, callback) -> None:
        self.callback = callback

    def read(self) -> str:
        return self.callback()
"""

_DEFAULTS_SOURCE = """\
import dataclasses
from typing import Any

import ns_settings


@dataclasses.dataclass(frozen=True)
class Box:
    value: Any = ns_settings.Callback(lambda: ns_settings.VALUE)

    def fresh(self) -> str:
        return str(type(self)().value.read())
"""

_STAGES_SOURCE = """\
import functools
from typing import Any

import ns_defaults


def _fresh(thing: Any, text: str) -> str:
    return text + thing.fresh()


CAPTURED = functools.partial(_fresh, ns_defaults.Box(None))


def captured(text: str) -> str:
    return CAPTURED(text)
"""

# A class whose `__module__` names a library module, so `_is_user_class` reads its namespace.
_REBOUND_SOURCE = """\
import functools


class Callback:
    def __init__(self, callback) -> None:
        self.callback = callback

    def read(self) -> str:
        return self.callback()


Callback.__module__ = "json"


def _use(cb, text):
    return text + cb.read()


HELD = functools.partial(_use, Callback)


def use(text):
    return HELD(text)
"""

# A user loader whose `load` passes `self` on, so the walk takes every member of its class.
_LOADER_SOURCE = """\
import dataclasses
import pathlib

from pivot import loaders


def _describe(reader):
    return reader.SUFFIX


@dataclasses.dataclass(frozen=True)
class Dyn(loaders.Reader[str]):
    SUFFIX = "x"

    def load(self, path: pathlib.Path) -> str:
        return path.read_text() + _describe(self)

    def unused(self) -> str:
        return "u"
"""

_LOCAL_SOURCE = """\
import functools


def make():
    class Local:
        SCALE = 2
        UNUSED = 3

        def read(self) -> int:
            return self.SCALE

    return Local


Local = make()


def _extra(self) -> int:
    return 1


def _use(cls, text):
    return text + str(cls().read())


HELD = functools.partial(_use, Local)


def use(text):
    return HELD(text)
"""

_SOURCELESS_SOURCE = """\
import functools


def _read(self) -> int:
    return self.SCALE


def _extra(self) -> int:
    return 1


Made = type("Made", (), {"SCALE": 2, "read": _read})


def _use(cls, text):
    return text + str(cls().read())


HELD = functools.partial(_use, Made)


def use(text):
    return HELD(text)
"""

_LOCKED_SOURCE = """\
import functools
import threading


def _read(self) -> int:
    return self.SCALE


Made = type("Made", (), {"SCALE": 2, "LOCK": threading.Lock(), "read": _read})


def _use(cls, text):
    return text + str(cls().read())


HELD = functools.partial(_use, Made)


def use(text):
    return HELD(text)
"""

# An exception class whose own `__module__` entry is "builtins", so `_exception_fields` reads its
# namespace when a value holds an instance of it.
_ERROR_SOURCE = """\
import functools

E = type("E", (Exception,), {"__module__": "builtins"})


def _use(err, text):
    return text + str(err)


HELD = functools.partial(_use, E("bad"))


def use(text):
    return HELD(text)
"""


class _Case(NamedTuple):
    """A loaded shape: its module, the manifest under test, the class whose namespace a write
    changes, and an instance of that class whose pickle or copy writes `__slotnames__`."""

    module: types.ModuleType
    manifest: collections.abc.Callable[[], dict[str, str]]
    cls: type[Any]
    value: object


type _Shape = collections.abc.Callable[[pathlib.Path, pytest.MonkeyPatch], _Case]


class _Annotations(dict[str, Any]):
    """A dict subclass as a class's `__annotations__`: never the lazy empty entry."""


@final
class _WriteInside:
    """A `sys.settrace` hook that calls `write` once, inside `function`'s loop over the namespace
    of `cls`: at the first line traced there with `loop_variable` bound while `owner_variable`
    holds `cls`. A generator expression's frame is owned by the function that called it, which
    holds `owner_variable`."""

    def __init__(
        self,
        function: str,
        loop_variable: str,
        owner_variable: str,
        cls: type[Any],
        write: collections.abc.Callable[[], object],
    ) -> None:
        self.function = function
        self.loop_variable = loop_variable
        self.owner_variable = owner_variable
        self.cls = cls
        self.write = write
        self.fired = False

    def global_trace(self, frame: types.FrameType, event: str, arg: object) -> _Trace | None:
        code = frame.f_code
        if code.co_filename != fingerprint.__file__:
            return None
        caller = frame.f_back
        if code.co_name == self.function or (
            code.co_name.startswith("<")
            and caller is not None
            and caller.f_code.co_name == self.function
        ):
            return self.local_trace
        return None

    def local_trace(self, frame: types.FrameType, event: str, arg: object) -> _Trace | None:
        if self.fired or event != "line" or self.loop_variable not in frame.f_locals:
            return self.local_trace
        owner = frame if frame.f_code.co_name == self.function else frame.f_back
        if owner is None or owner.f_locals.get(self.owner_variable) is not self.cls:
            return self.local_trace
        self.fired = True
        self.write()
        return self.local_trace


@contextlib.contextmanager
def _writing_inside(
    function: str,
    loop_variable: str,
    owner_variable: str,
    cls: type[Any],
    write: collections.abc.Callable[[], object],
) -> collections.abc.Generator[_WriteInside]:
    """Run the block under a `_WriteInside` hook, then restore the trace function from before
    (coverage's, under `--cov`)."""
    hook = _WriteInside(function, loop_variable, owner_variable, cls, write)
    saved = sys.gettrace()
    sys.settrace(hook.global_trace)
    try:
        yield hook
    finally:
        sys.settrace(saved)


def _load(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str, source: str
) -> types.ModuleType:
    (root / ".pivot").mkdir(exist_ok=True)
    path = root / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(
        name, path, loader=discovery._ProjectSourceLoader(name, str(path))
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(project, "_project_root_cache", root)
    return module


def _slots_callback(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    settings = _load(root, monkeypatch, "ns_settings", _SETTINGS_SOURCE)
    defaults = _load(root, monkeypatch, "ns_defaults", _DEFAULTS_SOURCE)
    stages = _load(root, monkeypatch, "ns_stages", _STAGES_SOURCE)
    return _Case(
        stages,
        functools.partial(fingerprint.get_stage_fingerprint, stages.captured),
        settings.Callback,
        defaults.Box(),
    )


def _rebound_callback(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    module = _load(root, monkeypatch, "ns_rebound", _REBOUND_SOURCE)
    return _Case(
        module,
        functools.partial(fingerprint.get_stage_fingerprint, module.use),
        module.Callback,
        module.Callback(str),
    )


def _user_loader(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    module = _load(root, monkeypatch, "ns_loader", _LOADER_SOURCE)
    return _Case(
        module,
        functools.partial(fingerprint.get_loader_fingerprint, module.Dyn()),
        module.Dyn,
        module.Dyn(),
    )


def _local_class(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    module = _load(root, monkeypatch, "ns_local", _LOCAL_SOURCE)
    return _Case(
        module,
        functools.partial(fingerprint.get_stage_fingerprint, module.use),
        module.Local,
        module.Local(),
    )


def _sourceless_class(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    module = _load(root, monkeypatch, "ns_made", _SOURCELESS_SOURCE)
    return _Case(
        module,
        functools.partial(fingerprint.get_stage_fingerprint, module.use),
        module.Made,
        module.Made(),
    )


def _locked_sourceless_class(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    module = _load(root, monkeypatch, "ns_locked", _LOCKED_SOURCE)
    return _Case(
        module,
        functools.partial(fingerprint.get_stage_fingerprint, module.use),
        module.Made,
        module.Made(),
    )


def _builtins_exception(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Case:
    module = _load(root, monkeypatch, "ns_error", _ERROR_SOURCE)
    return _Case(
        module,
        functools.partial(fingerprint.get_stage_fingerprint, module.use),
        module.E,
        module.E("bad"),
    )


def _in_thread(action: collections.abc.Callable[[], object]) -> None:
    """Run `action` in another thread and wait for it, so it runs while the caller is suspended."""
    thread = threading.Thread(target=action)
    thread.start()
    thread.join()


def _pickle(value: object) -> None:
    core.Pickler(io.BytesIO()).dump(value)


def _pickle_in_thread(case: _Case) -> None:
    _in_thread(functools.partial(_pickle, case.value))


def _read_annotations(case: _Case) -> object:
    return case.cls.__annotations__


def _read_annotations_in_thread(case: _Case) -> None:
    _in_thread(functools.partial(_read_annotations, case))


def _copy_value(case: _Case) -> object:
    return copy.copy(case.value)


def _delete(attribute: str, case: _Case) -> None:
    delattr(case.cls, attribute)


def _constant(case: _Case) -> object:
    return 7


def _module_function(case: _Case) -> object:
    return case.module._extra


# A class held in a value, not reached by name: a class reached by name keeps its hash across
# passes, so a before/after comparison of the same class object there proves nothing.
_CLASSES_IN_A_VALUE = [
    pytest.param(_local_class, id="locals-class"),
    pytest.param(_sourceless_class, id="sourceless-class"),
]


# S1, S2
@pytest.mark.parametrize(
    ("function", "loop_variable", "owner_variable"),
    [
        pytest.param("collect", "raw", "cls", id="user-methods"),
        pytest.param("_read_layout", "raw", "klass", id="read-layout"),
    ],
)
def test_a_pickle_in_another_thread_during_a_class_namespace_loop_keeps_the_manifest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    function: str,
    loop_variable: str,
    owner_variable: str,
) -> None:
    case = _slots_callback(tmp_path, monkeypatch)
    clean = case.manifest()
    assert "__slotnames__" not in fingerprint.class_namespace(case.cls)

    write = functools.partial(_pickle_in_thread, case)
    with _writing_inside(function, loop_variable, owner_variable, case.cls, write) as hook:
        walked = case.manifest()

    assert hook.fired, f"No line of {function}'s namespace loop over the class was traced"
    assert "__slotnames__" in fingerprint.class_namespace(case.cls), "The pickle wrote no entry"
    assert walked == clean
    assert case.manifest() == clean


# S3; sixth loop (_exception_fields)
@pytest.mark.parametrize(
    ("shape", "function", "loop_variable", "owner_variable", "write"),
    [
        pytest.param(
            _slots_callback,
            "collect",
            "raw",
            "cls",
            _read_annotations,
            id="user-methods-same-thread",
        ),
        pytest.param(
            _slots_callback,
            "collect",
            "raw",
            "cls",
            _read_annotations_in_thread,
            id="user-methods-other-thread",
        ),
        pytest.param(
            _rebound_callback,
            "_is_user_class",
            "label",
            "klass",
            _read_annotations_in_thread,
            id="is-user-class-other-thread",
        ),
        # Sixth loop (_exception_fields)
        pytest.param(
            _builtins_exception,
            "_exception_fields",
            "name",
            "klass",
            _read_annotations,
            id="exception-fields-same-thread",
        ),
    ],
)
def test_a_lazy_annotations_entry_written_during_a_class_namespace_loop_keeps_the_manifest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: _Shape,
    function: str,
    loop_variable: str,
    owner_variable: str,
    write: collections.abc.Callable[[_Case], object],
) -> None:
    case = shape(tmp_path, monkeypatch)
    clean = case.manifest()
    assert "__annotations__" not in fingerprint.class_namespace(case.cls)

    written = functools.partial(write, case)
    with _writing_inside(function, loop_variable, owner_variable, case.cls, written) as hook:
        walked = case.manifest()

    assert hook.fired, f"No line of {function}'s namespace loop over the class was traced"
    assert "__annotations__" in fingerprint.class_namespace(case.cls), "The read wrote no entry"
    assert walked == clean
    assert case.manifest() == clean


# S4
@pytest.mark.parametrize(
    ("shape", "function", "loop_variable", "owner_variable", "write"),
    [
        pytest.param(
            _user_loader,
            "_all_loader_members",
            "name",
            "klass",
            _copy_value,
            id="loader-members-entry-added",
        ),
        pytest.param(
            _user_loader,
            "_all_loader_members",
            "name",
            "klass",
            functools.partial(_delete, "unused"),
            id="loader-members-entry-removed",
        ),
        pytest.param(
            _local_class,
            "_computed_class_identity",
            "name",
            "cls",
            _copy_value,
            id="class-identity-entry-added",
        ),
        pytest.param(
            _local_class,
            "_computed_class_identity",
            "name",
            "cls",
            functools.partial(_delete, "UNUSED"),
            id="class-identity-entry-removed",
        ),
    ],
)
def test_a_namespace_change_during_a_scan_of_its_names_gives_the_manifest_before_or_after_it(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: _Shape,
    function: str,
    loop_variable: str,
    owner_variable: str,
    write: collections.abc.Callable[[_Case], object],
) -> None:
    case = shape(tmp_path, monkeypatch)
    clean = case.manifest()

    written = functools.partial(write, case)
    with _writing_inside(function, loop_variable, owner_variable, case.cls, written) as hook:
        walked = case.manifest()

    assert hook.fired, f"No line of {function}'s scan of the class's names was traced"
    after = case.manifest()
    # Each name is read with its value from one snapshot taken before the write, unless the walk
    # sees the change and starts again on the namespace the write left (`until_current`).
    assert walked in (clean, after), "The walk should give the manifest of one namespace state"


# S6 (locals-class), S7 annotations half (sourceless-class)
@pytest.mark.parametrize("shape", _CLASSES_IN_A_VALUE)
def test_reading_annotations_of_an_unannotated_class_in_a_value_keeps_the_manifest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, shape: _Shape
) -> None:
    case = shape(tmp_path, monkeypatch)
    before = case.manifest()

    _read_annotations(case)

    entry = fingerprint.class_namespace(case.cls).get("__annotations__")
    assert type(entry) is dict and not entry, "CPython should cache an empty dict on first read"
    assert case.manifest() == before


# S8
@pytest.mark.parametrize("shape", _CLASSES_IN_A_VALUE)
def test_assigned_annotations_and_an_edit_to_them_change_the_manifest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, shape: _Shape
) -> None:
    case = shape(tmp_path, monkeypatch)
    before = case.manifest()

    case.cls.__annotations__ = {"x": int}
    assigned = case.manifest()
    case.cls.__annotations__["x"] = str
    edited = case.manifest()

    assert assigned != before
    assert edited != assigned


# S9
@pytest.mark.parametrize("shape", _CLASSES_IN_A_VALUE)
@pytest.mark.parametrize(
    ("attribute", "member"),
    [
        pytest.param("USER_ADDED", _constant, id="constant"),
        pytest.param("extra", _module_function, id="method"),
    ],
)
def test_a_member_added_to_a_class_in_a_value_changes_the_manifest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: _Shape,
    attribute: str,
    member: collections.abc.Callable[[_Case], object],
) -> None:
    case = shape(tmp_path, monkeypatch)
    before = case.manifest()

    setattr(case.cls, attribute, member(case))

    assert case.manifest() != before


# S10
def test_a_sourceless_class_holding_a_lock_stays_refused_after_lazy_entries_are_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _locked_sourceless_class(tmp_path, monkeypatch)
    with pytest.raises(exceptions.StageDefinitionError, match="'LOCK'"):
        case.manifest()

    _copy_value(case)
    _read_annotations(case)

    with pytest.raises(exceptions.StageDefinitionError, match="'LOCK'"):
        case.manifest()


# S11
@pytest.mark.parametrize("shape", _CLASSES_IN_A_VALUE)
@pytest.mark.parametrize(
    "content", [pytest.param({}, id="empty"), pytest.param({"x": int}, id="non-empty")]
)
def test_annotations_held_in_a_dict_subclass_change_the_manifest(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shape: _Shape,
    content: dict[str, type],
) -> None:
    case = shape(tmp_path, monkeypatch)
    before = case.manifest()

    case.cls.__annotations__ = _Annotations(content)

    assert case.manifest() != before
