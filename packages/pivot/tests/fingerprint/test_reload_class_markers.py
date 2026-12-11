from __future__ import annotations

import contextlib
import gc
import importlib.util
import py_compile
import sys
import types
import weakref
from importlib import _bootstrap_external
from typing import TYPE_CHECKING, Any, NamedTuple, cast, final

import pytest
from tests import helpers
from tests.fingerprint import source_races

from pivot import api, discovery, loaded_source

if TYPE_CHECKING:
    import collections.abc
    import pathlib

# Opt out of package-wide test-module bootstrap: these regressions build fresh projects and
# isolate loaded-source state to exercise real loaders and unknown-code failure paths.
_PIVOT_SOURCE_ISOLATION = True
pytestmark = pytest.mark.usefixtures("isolated_record")


_CLASS_B = (
    b'class Replacement:\n    def value(self):\n        return "new"\n' + source_races.NEW_ONLY
)
_NEW_CLASS_STAGE = (
    b"import reload_helper\n\n\ndef stage():\n    return reload_helper.Replacement().value()\n"
)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_kept_and_new_classes_read_the_runs_that_built_them(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """The class run A built and B kept reads A's lines; the class B built reads B's. Identical
    stage bodies over the kept class and a fresh module object's class get different
    manifests."""
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source_races.CLASS_A)
    module = helper.load(monkeypatch)
    kept_stage = source_races.load_stage(
        same_stat_project, monkeypatch, source_races.KEPT_CLASS_STAGE
    )
    helper.write(_CLASS_B)
    helper.reload(module)

    assert kept_stage() == "old", "Python must retain the class this case exercises"
    assert loaded_source.getsource(module.Worker) == source_races.CLASS_A.decode(), (
        "a kept class must never borrow the replacement run's lines"
    )
    assert loaded_source.getsource(module.Worker.value) == (
        '    def value(self):\n        return "old"\n'
    )
    assert loaded_source.getsource(module.Replacement) == (
        'class Replacement:\n    def value(self):\n        return "new"\n'
    )
    kept = source_races.fingerprint_stage(kept_stage)
    source_races.assert_selected(helper, kept, source_races.CLASS_A, _CLASS_B)
    new_stage = source_races.load_stage(same_stat_project, monkeypatch, _NEW_CLASS_STAGE)
    assert new_stage() == "new"
    new = source_races.fingerprint_stage(new_stage)
    source_races.assert_selected(helper, new, _CLASS_B, _CLASS_B)
    source_races.assert_new_only_stage_stays_readable(
        same_stat_project, monkeypatch, helper, module
    )

    helper.write(source_races.CLASS_NEW)
    helper.load(monkeypatch)
    fresh_stage = source_races.load_stage(
        same_stat_project, monkeypatch, source_races.KEPT_CLASS_STAGE
    )
    assert fresh_stage() == "new"
    fresh = source_races.fingerprint_stage(fresh_stage)
    source_races.assert_selected(helper, fresh, source_races.CLASS_NEW, source_races.CLASS_NEW)
    assert kept.manifest != fresh.manifest, (
        "equal complete manifests must not certify stages that execute different classes"
    )


@pytest.mark.parametrize("route", source_races.ROUTES)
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
    helper = source_races.Route(same_stat_project, "reload_helper", route)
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
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"import reload_helper\n\n\ndef stage():\n    return reload_helper.X.MARK\n",
    )
    assert stage() == "B"
    source_races.assert_selected(helper, source_races.fingerprint_stage(stage), copied, latest)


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


def _helper_assert_marked_class(helper: source_races.Route, cls: type, marked: _Marked) -> None:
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


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("marked", _MARKED)
def test_a_class_compiled_once_carries_its_runs_own_marker_and_source(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    marked: _Marked,
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(marked.source)
    first = cast("type", helper.load(monkeypatch).Worker)
    _helper_assert_marked_class(helper, first, marked)
    second = cast("type", helper.load(monkeypatch).Worker)
    _helper_assert_marked_class(helper, second, marked)
    assert vars(second)["__firstlineno__"] is not vars(first)["__firstlineno__"]

    stage = source_races.load_stage(same_stat_project, monkeypatch, source_races.INSTANCE_STAGE)
    assert stage() == "old"
    source_races.assert_selected(
        helper, source_races.fingerprint_stage(stage), marked.source, marked.source
    )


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
    helper: source_races.Route, monkeypatch: pytest.MonkeyPatch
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
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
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
    helper = source_races.Route(same_stat_project, "reload_helper", route)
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
    stage = source_races.load_stage(same_stat_project, monkeypatch, source_races.INSTANCE_STAGE)
    assert stage() == "old"
    source_races.assert_selected(
        helper, source_races.fingerprint_stage(stage), _SHARED_SLOT, _SHARED_SLOT
    )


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


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("mechanism", sorted(_SUBSTITUTE))
def test_a_class_a_recorded_earlier_run_built_keeps_that_runs_source_when_returned_again(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    mechanism: str,
) -> None:
    """Two module objects each run once. The later one's decorator or metaclass returns the
    earlier one's class, laid out at the same line: its source stays the earlier run's."""
    bridge = source_races.bridge(monkeypatch)
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    built = _helper_substitute(mechanism, _BUILD[mechanism], '"old"')
    helper.write(built.encode())
    earlier = helper.load(monkeypatch)
    text = built[built.index(_CLASS_START[mechanism]) :]
    assert loaded_source.getsource(earlier.Worker) == text
    expected = source_races.fingerprint_stage(
        source_races.load_stage(same_stat_project, monkeypatch, source_races.MARK_STAGE)
    )
    vars(bridge)["previous"] = earlier.Worker
    later_source = (
        _helper_substitute(mechanism, "reload_bridge.previous", '"new"').encode()
        + source_races.NEW_ONLY
    )
    helper.write(later_source)
    later = helper.load(monkeypatch)

    assert later.Worker is earlier.Worker
    assert loaded_source.getsource(later.Worker) == text, "never the later run's lines"
    stage = source_races.load_stage(same_stat_project, monkeypatch, source_races.MARK_STAGE)
    assert stage() == "old"
    returned = source_races.fingerprint_stage(stage)
    assert returned.manifest == expected.manifest
    source_races.assert_selected(helper, returned, built.encode(), later_source)
    source_races.assert_new_only_stage_stays_readable(same_stat_project, monkeypatch, helper, later)


_INVALID_MARKERS = {
    "equal-plain-int": source_races.MARKER_CHANGES["plain-int"],
    "foreign-line": 'namespace["__firstlineno__"] = 1000000',
    "not-an-int": 'namespace["__firstlineno__"] = "not a line"',
}

_SHARED_QUALNAME = (
    b'class Worker:\n    __qualname__ = "Exported"\n    VALUE = 1\n    mark = "old"\n'
)


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize("change", sorted(_INVALID_MARKERS))
def test_a_class_without_marker_evidence_is_unreadable_on_its_first_run_and_after_reload(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    change: str,
) -> None:
    """The marker rule applies before a reload too; a private marker's value is no proof."""
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    source = (
        source_races.REBUILD.format(change=_INVALID_MARKERS[change]).encode()
        + source_races.NEW_ONLY
    )
    helper.write(source)
    module = helper.load(monkeypatch)
    stage = source_races.load_stage(same_stat_project, monkeypatch, source_races.MARK_STAGE)

    assert stage() == "new"
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)
    source_races.assert_native_unreadable(helper, source_races.fingerprint_stage(stage), source)

    after = source.replace(b'"new"', b'"after"')
    helper.write(after)
    helper.reload(module)
    assert stage() == "after"
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)
    source_races.assert_native_unreadable(helper, source_races.fingerprint_stage(stage), after)
    source_races.assert_new_only_stage_stays_readable(
        same_stat_project, monkeypatch, helper, module
    )


@pytest.mark.parametrize("route", source_races.ROUTES)
@pytest.mark.parametrize(
    "after", [source_races.NEW_ONLY, source_races.SHARED_AFTER], ids=["kept", "redefined"]
)
@pytest.mark.parametrize(
    "source", [source_races.SHARED_EMPTY, _SHARED_QUALNAME], ids=["plain", "body-qualname"]
)
def test_an_unmarked_shared_slot_class_becomes_unreadable_after_its_module_runs_again(
    same_stat_project: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    after: bytes,
    source: bytes,
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    loaded_source.prune()

    assert vars(module.Worker)["VALUE"] is int("1")
    assert loaded_source.getsource(module.Worker) == source.decode()
    stage = source_races.load_stage(same_stat_project, monkeypatch, source_races.INSTANCE_STAGE)
    assert stage() == "old"
    source_races.assert_selected(helper, source_races.fingerprint_stage(stage), source, source)

    helper.write(after)
    helper.reload(module)
    loaded_source.prune()
    assert vars(module.Worker)["VALUE"] is int("1")
    with pytest.raises(OSError):
        loaded_source.getsource(module.Worker)
    source_races.assert_native_unreadable(helper, source_races.fingerprint_stage(stage), after)
    source_races.assert_new_only_stage_stays_readable(
        same_stat_project, monkeypatch, helper, module
    )


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_only_the_resident_objects_shared_slot_evidence_admits_its_class(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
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
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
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
        module = helpers.import_before_recorder(helper.path, monkeypatch)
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
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        f"from {module.__name__} import Foreign\n\n\n".encode()
        + b"def stage():\n    return Foreign.mark\n",
    )
    assert stage() == "foreign"
    found = source_races.fingerprint_stage(stage)
    class_key = f"class:{module.__name__}.Worker"
    assert found.manifest[class_key] == api.manifest_value(class_key, original)
    assert not source_races.native_unreadable(found.manifest), found.manifest
    source_races.assert_selected(helper, found, source, source)
    source_races.assert_reuse(found.manifest, reusable=True)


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
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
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
        module = helpers.import_before_recorder(helper.path, monkeypatch)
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
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        f"from {module.__name__} import Foreign\n\n\ndef stage():\n    return Foreign\n".encode(),
    )
    found = source_races.fingerprint_stage(stage)
    source_races.assert_native_unreadable(helper, found, source)
    source_races.assert_reuse(found.manifest, reusable=False)


@pytest.mark.parametrize("route", source_races.ROUTES)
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
    helper = source_races.Route(same_stat_project, "reload_helper", route)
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


@pytest.mark.parametrize("route", source_races.ROUTES)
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
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(definition.encode())
    module = helper.load(monkeypatch)
    marker = cast("int", vars(module.Worker)["__firstlineno__"])
    assert type(marker) is int and marker is not int(str(marker))
    first = loaded_source.getsource(module.Worker)
    loaded_source.prune()
    assert loaded_source.getsource(module.Worker) == first
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Worker\n\n\ndef stage():\n    return Worker\n",
    )
    found = source_races.fingerprint_stage(stage)
    assert not source_races.native_unreadable(found.manifest)
    assert source_races.fingerprint_stage(stage).manifest == found.manifest
    source_races.assert_reuse(found.manifest, reusable=True)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_a_marker_replaced_by_another_admitted_line_has_the_documented_identity_exception(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    source = (
        b'class Shared:\n    VALUE = 1\n    mark = "shared"\n\n'
        + b'class Marked:\n    mark = "own body"\n'
        + b'    def method(self):\n        return "own method"\n'
    )
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    helper.write(source)
    module = helper.load(monkeypatch)
    shared_text = loaded_source.getsource(module.Shared)
    module.Marked.__firstlineno__ = vars(module.Shared)["__firstlineno__"]
    assert loaded_source.getsource(module.Marked) == shared_text
    assert module.Marked.mark == "own body"
    assert loaded_source.getsource(module.Marked.method) == (
        '    def method(self):\n        return "own method"\n'
    )
    admitted_stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Marked\n\n\n"
        + b"def stage():\n    return Marked.mark, Marked().method()\n",
    )
    assert admitted_stage() == ("own body", "own method")
    admitted = source_races.fingerprint_stage(admitted_stage)
    class_key = f"class:{helper.name}.Marked"
    method_key = f"func:{helper.name}.Marked.method"
    assert admitted.manifest[class_key] == api.manifest_value(
        f"class:{helper.name}.Shared", module.Shared
    )
    assert admitted.manifest[method_key] == api.manifest_value(method_key, module.Marked.method)
    assert not source_races.native_unreadable(admitted.manifest), admitted.manifest
    source_races.assert_selected(helper, admitted, source, source)
    source_races.assert_reuse(admitted.manifest, reusable=True)
    module.Marked.__firstlineno__ = 2
    witness = loaded_source.source_witness(module.Marked)
    assert witness is not None and witness.loaded.digest is None
    with pytest.raises(OSError):
        loaded_source.getsource(module.Marked)
    stage = source_races.load_stage(
        same_stat_project,
        monkeypatch,
        b"from reload_helper import Marked\n\n\ndef stage():\n    return Marked\n",
    )
    found = source_races.fingerprint_stage(stage)
    source_races.assert_native_unreadable(helper, found, source)
    source_races.assert_reuse(found.manifest, reusable=False)
    assert loaded_source.getsource(module.Marked.method) == (
        '    def method(self):\n        return "own method"\n'
    )


def test_verified_initial_authority_retires_before_a_shared_slot_reload_can_admit_old_classes(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", "project")
    helper.write(source_races.SHARED_EMPTY)
    module = helpers.import_before_recorder(helper.path, monkeypatch)
    source_races.started_now(monkeypatch)
    loaded_source.record_unseen_modules()
    kept = module.Worker
    assert loaded_source.getsource(kept) == source_races.SHARED_EMPTY.decode()
    loader = discovery._ProjectSourceLoader(module.__name__, str(helper.path))
    module.__loader__ = loader
    module.__spec__ = importlib.util.spec_from_loader(module.__name__, loader)
    helper.write(source_races.SHARED_AFTER)
    loader.exec_module(module)
    for cls in (kept, module.Worker):
        with pytest.raises(OSError):
            loaded_source.getsource(cls)


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_prune_reclaims_dead_reloaded_class_sources_without_forgetting_their_origins(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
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
        runs = loaded_source.snapshot().runs[str(helper.path.resolve())]
        assert {run.loaded.data for run in runs} == {initial, current}
        assert sum(len(run.loaded.data or b"") for run in runs) == len(initial) + len(current)
        assert loaded_source.getsource(kept_code) == "def value():\n    return 100\n"
        assert loaded_source.getsource(kept_class) == "class Worker:\n    MARK = 100\n"
    assert all(code() is None and cls() is None for code, cls in retired)
    del kept_code
    gc.collect()
    loaded_source.prune()
    runs = loaded_source.snapshot().runs[str(helper.path.resolve())]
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
    assert helper.name not in loaded_source.snapshot().objects
    gc.collect()
    assert all(reference() is None for reference in released)
    loaded_source.prune()
    assert str(helper.path.resolve()) not in loaded_source.snapshot().runs
    unknown: dict[str, Any] = {"__name__": helper.name}
    exec(compile(source_races.OLD, str(helper.path), "exec"), unknown)
    witness = loaded_source.source_witness(unknown["value"])
    assert witness is not None and witness.loaded.digest is None
    assert source_races.native_unreadable(
        source_races.fingerprint_stage(unknown["value"]).manifest
    ) == {helper.name}


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_prune_bounds_source_bytes_when_only_the_latest_class_remains_alive(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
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
    runs = loaded_source.snapshot().runs.get(str(helper.path.resolve()), ())
    assert sum(len(run.loaded.data or b"") for run in runs) <= len(current)
    assert loaded_source.getsource(module.Worker) == "class Worker:\n    VALUE = 'version-24'\n"


@pytest.mark.parametrize("route", source_races.ROUTES)
def test_prune_reclaims_dead_fresh_modules_shared_slot_sources(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    helper = source_races.Route(same_stat_project, "reload_helper", route)
    current = b"class Worker:\n    VALUE = 1\n    version = 0\n"
    helper.write(current)
    module = helper.load(monkeypatch)
    retired = list[tuple[weakref.ReferenceType[types.ModuleType], weakref.ReferenceType[type]]]()
    runs = loaded_source.snapshot().runs[str(helper.path.resolve())]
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
        runs = loaded_source.snapshot().runs[str(helper.path.resolve())]
        assert {run.loaded.data for run in runs} == {current}
        assert sum(len(run.loaded.data or b"") for run in runs) == len(current)
    released = weakref.ref(module), weakref.ref(module.Worker)
    sys.modules.pop(helper.name)
    del module, runs
    loaded_source.prune()
    assert helper.name not in loaded_source.snapshot().objects
    gc.collect()
    assert all(reference() is None for reference in released)
    loaded_source.prune()
    snapshot = loaded_source.snapshot()
    assert str(helper.path.resolve()) not in snapshot.runs
    assert str(helper.path.resolve()) in snapshot.origins
    assert not snapshot.history
