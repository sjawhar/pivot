from __future__ import annotations

import contextlib
import functools
import importlib.util
import io
import multiprocessing.reduction
import operator
import pickle
import subprocess
import sys
import types
from typing import TYPE_CHECKING, Any, cast, override

import joblib
import joblib.pool
import pytest

from pivot.executor import core, worker

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Buffer, Callable


def _helper_registered(value: object) -> tuple[type[str], tuple[str]]:
    return str, ("CUSTOM_REDUCER",)


def _helper_other(value: object) -> tuple[type[str], tuple[str]]:
    return str, ("OTHER_QUEUE",)


def _helper_raise(value: object) -> object:
    raise ValueError("registered-reducer-failed")


def _helper_raise_key_error(value: object) -> object:
    raise KeyError("registered-reducer-key-error")


def _helper_invalid(value: object) -> object:
    return 42


def _helper_decline(value: object) -> object:
    return NotImplemented


def _helper_identity(value: object) -> object:
    return value


def _helper_capture(value: object) -> Callable[[], Any]:
    namespace: dict[str, Any] = {"__name__": "joblib_reducer_project"}
    exec(
        "def make(value):\n    def read():\n        return value\n    return read\n",
        namespace,
    )
    return namespace["make"](value)


def _helper_class_with_payload(value: object) -> type:
    base = type("Base", (), {"__module__": "joblib_reducer_project", "payload": value})
    type.__setattr__(
        base, "child", type("Child", (base,), {"__module__": "joblib_reducer_project"})
    )
    return base


def _helper_dump(value: object, reducers: dict[type, Any] | None) -> bytes:
    buffer = io.BytesIO()
    joblib.pool.CustomizablePickler(buffer, reducers).dump(value)
    return buffer.getvalue()


def _helper_dump_stdlib(value: object, reducers: dict[type, Any]) -> bytes:
    buffer = io.BytesIO()
    pickler = multiprocessing.reduction.ForkingPickler(buffer, pickle.HIGHEST_PROTOCOL)
    pickler.dispatch_table = {**pickler.dispatch_table, **reducers}
    pickler.dump(value)
    return buffer.getvalue()


def _helper_forward_direct(value: object) -> object:
    return joblib.delayed(_helper_identity)(value)


def _helper_forward_captured(value: object) -> object:
    return joblib.delayed(_helper_capture(value))()


def _helper_bytes_task(value: memoryview) -> object:
    return joblib.delayed(bytes)(value)


def _helper_execute_task(
    task: tuple[Callable[..., Any], tuple[object, ...], dict[str, object]],
) -> Any:
    return task[0](*task[1], **task[2])


def _helper_call(value: Callable[[], Any]) -> Any:
    return value()


def _helper_payload(family: str, stack: contextlib.ExitStack, path: pathlib.Path) -> object:
    if family == "memoryview":
        return memoryview(b"original")
    if family == "partial":
        return functools.partial(str, "original")
    if family == "module":
        return types.ModuleType("original")
    if family == "update-file":
        return stack.enter_context(path.open("w+"))
    raise ValueError(f"Unknown payload family: {family}")


class _Meta(type):
    pass


class _HashesOnce(type):
    hashes: int = 0

    @override
    def __hash__(cls) -> int:
        cls.hashes += 1
        if cls.hashes > 1:
            raise RuntimeError("the type was hashed twice")
        return type.__hash__(cls)


class _SingleHash(metaclass=_HashesOnce):
    @override
    def __reduce__(self) -> tuple[type[str], tuple[str]]:
        return str, ("single-hash",)


class _CountsHashes(type):
    hashes: int = 0

    @override
    def __hash__(cls) -> int:
        cls.hashes += 1
        return type.__hash__(cls)


class _CountedMeta(type, metaclass=_CountsHashes):
    pass


class _LookupKeyError(type):
    failure: str | None = None
    lookup_started: bool = False

    @override
    def __hash__(cls) -> int:
        _LookupKeyError.lookup_started = True
        if _LookupKeyError.failure == "hash":
            raise KeyError("queue-lookup-hash")
        return 0

    @override
    def __eq__(cls, other: object) -> bool:
        # Inner-table construction copies cached hashes; fail only after a lookup hashes a key.
        if _LookupKeyError.failure == "eq" and _LookupKeyError.lookup_started:
            raise KeyError("queue-lookup-eq")
        return cls is other


def _helper_bytes(value: object) -> tuple[type[bytes], tuple[bytes]]:
    return bytes, (b"CUSTOM_REDUCER",)


class _FailingBytesIO(io.BytesIO):
    fail_writes: bool = False

    @override
    def write(self, buffer: Buffer, /) -> int:
        if self.fail_writes:
            raise OSError("write-failed")
        return super().write(buffer)


def _helper_sent(buffer: io.BytesIO, send: Callable[[], object]) -> bytes:
    start = buffer.tell()
    send()
    return buffer.getvalue()[start:]


# Base's state reaches one class whose metaclass, ReadingMeta, reads Base's required state as it
# builds the class: Child, its subclass GrandChild, or Token, whose own metaclass's reducer
# (reduce_token) gives Child only in its arguments. reduce_class rebuilds a ReadingMeta class from
# its name and bases alone.
_REDUCER_DEPENDENCIES = """\
class ReadingMeta(type):
    def __new__(mcls, name, bases, namespace):
        for base in bases:
            if base.__name__ == "Base" and vars(base).get("required") != 21:
                raise RuntimeError(f"{name} was built before Base.required was set")
        return type.__new__(mcls, name, bases, namespace)

class TokenMeta(type):
    pass

def rebuild(name, bases):
    return ReadingMeta(name, bases, {"__module__": "joblib_reducer_project", "rebuilt": True})

def reduce_class(cls):
    return rebuild, (cls.__name__, cls.__bases__)

def read_token(child):
    return child

def reduce_token(token):
    return read_token, (Child,)

class Base:
    required = 21

class Child(Base, metaclass=ReadingMeta):
    pass

class GrandChild(Child):
    pass

class Token(metaclass=TokenMeta):
    pass
"""


def _helper_importable_dependencies(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    name = "joblib_importable_reducer_project"
    path = tmp_path / f"{name}.py"
    # Only Base stays dynamic; its subclasses remain importable from the real module.
    path.write_text(
        _REDUCER_DEPENDENCIES
        + '\nBase.__module__ = "joblib_reducer_project"\n\nclass ExactChild(Base):\n    pass\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


# Loads Base in a fresh interpreter, which holds none of the sender's classes, so each class
# loads through its metaclass. Prints Base.required, held.required, whether held defines required
# itself and whether held's MRO holds the loaded Base, then, for each class from held up to that
# Base, its name, its metaclass and whether reduce_class rebuilt it.
_LOAD_HELD = """\
import pickle, sys
Base = pickle.load(sys.stdin.buffer)
held = Base.held
print(Base.required, held.required, "required" in vars(held), held.__mro__[-2] is Base)
for cls in held.__mro__[:-2]:
    print(cls.__name__, type(cls).__name__, vars(cls).get("rebuilt"))
"""


def _helper_load_in_a_fresh_interpreter(
    data: bytes, *, source: str = _LOAD_HELD, module_path: pathlib.Path | None = None
) -> tuple[int, str, str]:
    paths = () if module_path is None else (str(module_path),)
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nsys.path[:0] = sys.argv[1:]\n" + source,
            *paths,
        ],
        input=data,
        capture_output=True,
        check=False,
        cwd="/",
        timeout=60,
    )
    return done.returncode, done.stdout.decode(), done.stderr.decode()


_VALUE_TRANSPORTS = (
    pytest.param(_helper_identity, _helper_identity, id="direct"),
    pytest.param(_helper_capture, _helper_call, id="captured"),
)

_ERROR_TRANSPORTS = (
    pytest.param(_helper_identity, _helper_identity, id="direct"),
    pytest.param(_helper_capture, operator.attrgetter("__cause__"), id="captured"),
)


@pytest.mark.parametrize(
    ("family", "outgoing", "observe"),
    [
        pytest.param(family, outgoing, observe, id=f"{arm}-{family}")
        for arm, outgoing, observe in (
            ("forward-direct", _helper_forward_direct, _helper_execute_task),
            ("forward-captured", _helper_forward_captured, _helper_execute_task),
            ("backward-direct", _helper_identity, _helper_identity),
            ("backward-captured", _helper_capture, _helper_call),
        )
        for family in ("memoryview", "partial", "module", "update-file")
    ],
)
def test_joblib_registered_reducers_preserve_queue_behavior(
    tmp_path: pathlib.Path,
    family: str,
    outgoing: Callable[[Any], Any],
    observe: Callable[[Any], Any],
) -> None:
    core._install_forking_override()
    reducers = {
        memoryview: _helper_registered,
        functools.partial: _helper_registered,
        types.ModuleType: _helper_registered,
        io.TextIOWrapper: _helper_registered,
    }
    with contextlib.ExitStack() as stack:
        payload = _helper_payload(family, stack, tmp_path / "update.txt")

        data = worker._execute_with_joblib_protection(
            _helper_dump, {"value": outgoing(payload), "reducers": reducers}
        )

        assert observe(pickle.loads(data)) == "CUSTOM_REDUCER"


@pytest.mark.parametrize(
    ("outgoing", "observe"),
    (
        pytest.param(_helper_capture, _helper_call, id="captured"),
        pytest.param(_helper_class_with_payload, operator.attrgetter("payload"), id="class-state"),
    ),
)
def test_joblib_registered_reducers_precede_importable_wrapper_references(
    monkeypatch: pytest.MonkeyPatch,
    outgoing: Callable[[Any], Any],
    observe: Callable[[Any], Any],
) -> None:
    core._install_forking_override()
    library = types.ModuleType("joblib_reference_wrapper")
    wrapped = functools.update_wrapper(functools.partial(str, "original"), _helper_identity)
    wrapped.__module__ = library.__name__
    wrapped.__qualname__ = "wrapped"
    vars(library)["wrapped"] = wrapped
    monkeypatch.setitem(sys.modules, library.__name__, library)

    data = worker._execute_with_joblib_protection(
        _helper_dump,
        {"value": outgoing(wrapped), "reducers": {functools.partial: _helper_registered}},
    )
    plain = worker._execute_with_joblib_protection(
        _helper_dump, {"value": outgoing(wrapped), "reducers": {}}
    )

    assert observe(pickle.loads(data)) == "CUSTOM_REDUCER", (
        "a queue registration should win even where function metadata permits an identity reference"
    )
    assert observe(pickle.loads(plain)) is wrapped, (
        "without a queue registration the wrapper should keep its importable identity"
    )


@pytest.mark.parametrize("failure", ["hash", "eq"])
@pytest.mark.parametrize(
    ("outgoing", "observe"),
    (
        pytest.param(_helper_capture, _helper_call, id="captured"),
        pytest.param(_helper_class_with_payload, operator.attrgetter("payload"), id="class-state"),
    ),
)
def test_joblib_registered_lookup_key_errors_do_not_fall_back_to_wrapper_references(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    outgoing: Callable[[Any], Any],
    observe: Callable[[Any], Any],
) -> None:
    core._install_forking_override()
    library = types.ModuleType("joblib_lookup_wrapper")
    collision = _LookupKeyError("Collision", (), {})
    kind = cast(
        "type[functools.partial[str]]", _LookupKeyError("Wrapper", (functools.partial,), {})
    )
    wrapped = functools.update_wrapper(kind(str, "original"), _helper_identity)
    wrapped.__module__ = library.__name__
    wrapped.__qualname__ = "wrapped"
    vars(library)["wrapped"] = wrapped
    monkeypatch.setitem(sys.modules, library.__name__, library)
    value = outgoing(wrapped)
    buffer = io.BytesIO()
    sender = joblib.pool.CustomizablePickler(
        buffer, {collision: _helper_raise, kind: _helper_registered}
    )
    native = pickle.Pickler(io.BytesIO(), protocol=pickle.HIGHEST_PROTOCOL)
    native.dispatch_table = sender.dispatch_table
    # Loading a dynamic class updates its sender's state, so the control needs a separate root.
    worker._execute_with_joblib_protection(functools.partial(sender.dump, outgoing(wrapped)), {})
    assert observe(pickle.loads(buffer.getvalue())) == "CUSTOM_REDUCER"
    sender.clear_memo()

    # Registration and both constructors finish before either lookup can fail.
    monkeypatch.setattr(_LookupKeyError, "failure", failure)
    monkeypatch.setattr(_LookupKeyError, "lookup_started", False)
    with pytest.raises(KeyError, match=f"queue-lookup-{failure}") as native_error:
        native.dump(wrapped)
    monkeypatch.setattr(_LookupKeyError, "lookup_started", False)

    with pytest.raises(pickle.PicklingError, match=f"queue-lookup-{failure}") as raised:
        worker._execute_with_joblib_protection(functools.partial(sender.dump, value), {})

    cause = raised.value.__cause__
    assert type(cause) is KeyError, raised.value
    assert cause.args == native_error.value.args, raised.value


@pytest.mark.parametrize(
    "reducers",
    [
        pytest.param(None, id="absent"),
        pytest.param({}, id="empty"),
        pytest.param({complex: _helper_registered}, id="unrelated"),
    ],
)
@pytest.mark.parametrize(
    ("outgoing", "observe"),
    [
        pytest.param(_helper_bytes_task, _helper_execute_task, id="direct"),
        pytest.param(_helper_capture, _helper_call, id="captured"),
    ],
)
def test_joblib_unregistered_reducers_keep_by_value_fallback(
    reducers: dict[type, Any] | None,
    outgoing: Callable[[Any], Any],
    observe: Callable[[Any], Any],
) -> None:
    core._install_forking_override()
    value = outgoing(memoryview(b"original"))

    data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": value, "reducers": reducers}
    )

    assert observe(pickle.loads(data)) == b"original"


@pytest.mark.parametrize(
    ("reducer", "error", "message"),
    [
        pytest.param(_helper_raise, ValueError, "registered-reducer-failed", id="raising"),
        pytest.param(
            _helper_raise_key_error, KeyError, "registered-reducer-key-error", id="key-error"
        ),
        pytest.param(None, TypeError, "not callable", id="non-callable"),
        pytest.param(
            _helper_invalid, pickle.PicklingError, "must return a string or tuple", id="invalid"
        ),
        pytest.param(
            _helper_decline, pickle.PicklingError, "must return a string or tuple", id="declining"
        ),
    ],
)
@pytest.mark.parametrize(("outgoing", "observe_error"), _ERROR_TRANSPORTS)
def test_joblib_registered_reducer_errors_preserve_cause_and_message(
    reducer: object,
    error: type[Exception],
    message: str,
    outgoing: Callable[[Any], Any],
    observe_error: Callable[[Any], Any],
) -> None:
    core._install_forking_override()
    value = outgoing(memoryview(b"original"))

    with pytest.raises(Exception) as raised:
        worker._execute_with_joblib_protection(
            _helper_dump, {"value": value, "reducers": {memoryview: reducer}}
        )

    cause = observe_error(raised.value)
    assert type(cause) is error, raised.value
    assert message in str(cause), raised.value
    assert message in str(raised.value), raised.value


@pytest.mark.parametrize(("outgoing", "observe"), _VALUE_TRANSPORTS)
def test_joblib_exact_functions_and_classes_skip_registered_reducers(
    outgoing: Callable[[Any], Any], observe: Callable[[Any], Any]
) -> None:
    core._install_forking_override()
    namespace: dict[str, Any] = {"__name__": "joblib_reducer_project"}
    exec("def double(x):\n    return x * 2\n\nclass Reading:\n    value = 21\n", namespace)
    values = (namespace["double"], namespace["Reading"])

    data = worker._execute_with_joblib_protection(
        _helper_dump,
        {
            "value": outgoing(values),
            "reducers": {types.FunctionType: _helper_raise, type: _helper_raise},
        },
    )

    function, cls = observe(pickle.loads(data))
    assert function(21) == 42
    assert cls is values[1]
    assert cls.value == 21


@pytest.mark.parametrize(("outgoing", "observe"), _VALUE_TRANSPORTS)
def test_joblib_registered_metaclass_reducer_takes_priority(
    outgoing: Callable[[Any], Any], observe: Callable[[Any], Any]
) -> None:
    core._install_forking_override()
    cls = _Meta("Reading", (), {"__module__": "joblib_reducer_project"})

    data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": outgoing(cls), "reducers": {_Meta: _helper_registered}}
    )

    assert observe(pickle.loads(data)) == "CUSTOM_REDUCER"


@pytest.mark.parametrize(("outgoing", "observe"), _VALUE_TRANSPORTS)
def test_joblib_nonintercepted_types_are_hashed_once(
    outgoing: Callable[[Any], Any], observe: Callable[[Any], Any]
) -> None:
    core._install_forking_override()
    kind = _HashesOnce("SingleHash", (_SingleHash,), {"hashes": 0})
    value = outgoing(kind())

    data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": value, "reducers": {memoryview: _helper_registered}}
    )

    assert observe(pickle.loads(data)) == "single-hash"
    assert kind.hashes == 1


@pytest.mark.parametrize(("outgoing", "observe"), _VALUE_TRANSPORTS)
def test_joblib_reducer_registrations_are_isolated_per_send(
    outgoing: Callable[[Any], Any], observe: Callable[[Any], Any]
) -> None:
    core._install_forking_override()
    value = outgoing(memoryview(b"original"))
    first_buffer = io.BytesIO()
    first = joblib.pool.CustomizablePickler(first_buffer, {memoryview: _helper_other})
    second_buffer = io.BytesIO()
    second = joblib.pool.CustomizablePickler(second_buffer, {memoryview: _helper_registered})
    # Register after construction, as a queue can do before it sends.
    first.register(memoryview, _helper_registered)
    second.register(memoryview, _helper_other)

    worker._execute_with_joblib_protection(functools.partial(second.dump, value), {})
    worker._execute_with_joblib_protection(functools.partial(first.dump, value), {})
    plain_data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": value, "reducers": {}}
    )

    assert observe(pickle.loads(first_buffer.getvalue())) == "CUSTOM_REDUCER"
    assert observe(pickle.loads(second_buffer.getvalue())) == "OTHER_QUEUE"
    assert observe(pickle.loads(plain_data)) == b"original"


@pytest.mark.parametrize(("outgoing", "observe"), _VALUE_TRANSPORTS)
def test_stdlib_pool_reducers_keep_pivot_precedence(
    outgoing: Callable[[Any], Any], observe: Callable[[Any], Any]
) -> None:
    core._install_forking_override()
    value = outgoing(memoryview(b"original"))

    data = worker._execute_with_joblib_protection(
        _helper_dump_stdlib, {"value": value, "reducers": {memoryview: _helper_registered}}
    )

    assert observe(pickle.loads(data)) == b"original"


def test_coordinator_pickler_keeps_pivot_precedence() -> None:
    core._install_forking_override()
    value = _helper_capture(memoryview(b"original"))

    joblib_data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": value, "reducers": {memoryview: _helper_registered}}
    )
    buffer = io.BytesIO()
    core.Pickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(value)

    assert pickle.loads(joblib_data)() == "CUSTOM_REDUCER"
    assert pickle.loads(buffer.getvalue())() == b"original"


def test_joblib_bytes_task_uses_registered_memoryview_reducer() -> None:
    core._install_forking_override()
    task = joblib.delayed(bytes)(memoryview(b"original"))

    data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": task, "reducers": {memoryview: _helper_bytes}}
    )
    function, args, kwargs = pickle.loads(data)

    assert function(*args, **kwargs) == b"CUSTOM_REDUCER"


def test_joblib_class_state_preserves_registered_reducers() -> None:
    core._install_forking_override()
    namespace: dict[str, Any] = {"__name__": "joblib_reducer_project", "Meta": _Meta}
    exec(
        """\
class Base:
    pass

class Child(Base, metaclass=Meta):
    pass

Base.child = Child
""",
        namespace,
    )
    namespace["Base"].payload = types.ModuleType("original")

    data = worker._execute_with_joblib_protection(
        _helper_dump,
        {
            "value": namespace["Base"],
            "reducers": {_Meta: _helper_registered, types.ModuleType: _helper_registered},
        },
    )
    loaded = pickle.loads(data)

    assert loaded.child == "CUSTOM_REDUCER"
    assert loaded.payload == "CUSTOM_REDUCER"


@pytest.mark.parametrize(("outgoing", "observe_error"), _ERROR_TRANSPORTS)
def test_joblib_unregistered_update_files_keep_stdlib_policy(
    tmp_path: pathlib.Path,
    outgoing: Callable[[Any], Any],
    observe_error: Callable[[Any], Any],
) -> None:
    core._install_forking_override()
    with (tmp_path / "update.txt").open("w+") as file:
        value = outgoing(file)

        with pytest.raises(Exception) as raised:
            worker._execute_with_joblib_protection(
                _helper_dump, {"value": value, "reducers": {complex: _helper_registered}}
            )

    cause = observe_error(raised.value)
    assert type(cause) is TypeError, raised.value
    assert "writes would go to an in-memory copy" in str(cause), raised.value


def test_joblib_intercepted_class_avoids_a_repeated_metaclass_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core._install_forking_override()
    cls = _CountedMeta("Reading", (), {"__module__": "joblib_reducer_project", "value": 21})
    reducers = {memoryview: _helper_registered}
    monkeypatch.setattr(_CountedMeta, "hashes", 0)

    stdlib_data = worker._execute_with_joblib_protection(
        _helper_dump_stdlib, {"value": cls, "reducers": reducers}
    )
    stdlib_hashes = _CountedMeta.hashes
    monkeypatch.setattr(_CountedMeta, "hashes", 0)
    joblib_data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": cls, "reducers": reducers}
    )
    joblib_hashes = _CountedMeta.hashes

    assert pickle.loads(stdlib_data).value == 21
    assert pickle.loads(joblib_data).value == 21
    # Cloudpickle already hashes the importable metaclass in _class_reduce on both paths.
    assert joblib_hashes == stdlib_hashes + 1, (
        "joblib should add one queue lookup, not repeat the same missing metaclass lookup"
    )


@pytest.mark.parametrize(
    ("held", "registered", "expected"),
    [
        pytest.param(
            "Child",
            {},
            "21 21 False True\nChild ReadingMeta None\n",
            id="unregistered-subclass",
        ),
        pytest.param(
            "Child",
            {"ReadingMeta": "reduce_class"},
            "21 21 False True\nChild ReadingMeta True\n",
            id="registered-subclass",
        ),
        pytest.param(
            "GrandChild",
            {"ReadingMeta": "reduce_class"},
            "21 21 False True\nGrandChild ReadingMeta True\nChild ReadingMeta True\n",
            id="registered-subclass-of-subclass",
        ),
        pytest.param(
            "Token",
            {"TokenMeta": "reduce_token"},
            "21 21 False True\nChild ReadingMeta None\n",
            id="registered-reduction-args",
        ),
    ],
)
def test_joblib_class_state_follows_registered_reducer_dependencies(
    held: str, registered: dict[str, str], expected: str
) -> None:
    """A class that Base's state reaches, itself or through what a registered reducer gives,
    loads in a fresh interpreter only once the new Base holds the state its metaclass reads."""
    core._install_forking_override()
    namespace: dict[str, Any] = {"__name__": "joblib_reducer_project"}
    exec(_REDUCER_DEPENDENCIES, namespace)
    namespace["Base"].held = namespace[held]
    reducers = {namespace[meta]: namespace[reducer] for meta, reducer in registered.items()}

    data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": namespace["Base"], "reducers": reducers}
    )
    returncode, out, err = _helper_load_in_a_fresh_interpreter(data)

    assert returncode == 0, err
    assert out == expected, "the held class should load on the new Base, after Base's state"


@pytest.mark.parametrize(
    ("held", "expected"),
    [
        pytest.param(
            "Child",
            "21 21 False True\nChild ReadingMeta True\nTrue True\n",
            id="registered-importable-subclass",
        ),
        pytest.param(
            "GrandChild",
            "21 21 False True\nGrandChild ReadingMeta True\nChild ReadingMeta True\nTrue True\n",
            id="registered-importable-subclass-of-subclass",
        ),
    ],
)
def test_joblib_class_state_follows_importable_registered_subclass_dependencies(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    held: str,
    expected: str,
) -> None:
    """Table-driven subclass reconstruction waits for the new Base's required state."""
    core._install_forking_override()
    module = _helper_importable_dependencies(tmp_path, monkeypatch)
    module.Base.held = getattr(module, held)

    data = worker._execute_with_joblib_protection(
        _helper_dump,
        {"value": module.Base, "reducers": {module.ReadingMeta: module.reduce_class}},
    )
    returncode, out, err = _helper_load_in_a_fresh_interpreter(
        data,
        module_path=tmp_path,
        source=_LOAD_HELD
        + """\
import joblib_importable_reducer_project as module
print(Base is not module.Base, held is not getattr(module, held.__name__))
""",
    )

    assert returncode == 0, err
    assert out == expected, "the registered reducer should rebuild subclasses on the new Base"


@pytest.mark.parametrize(
    ("held", "reducers"),
    [
        pytest.param("Child", None, id="custom-metaclass-absent"),
        pytest.param("Child", {}, id="custom-metaclass-empty"),
        pytest.param("Child", {complex: _helper_registered}, id="custom-metaclass-unrelated"),
        pytest.param("ExactChild", None, id="exact-type-absent"),
        pytest.param("ExactChild", {}, id="exact-type-empty"),
        pytest.param("ExactChild", {complex: _helper_registered}, id="exact-type-unrelated"),
        pytest.param("ExactChild", {type: _helper_raise}, id="exact-type-registered"),
    ],
)
def test_joblib_importable_subclasses_without_a_metaclass_reducer_stay_by_reference(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    held: str,
    reducers: dict[type, Any] | None,
) -> None:
    """Importable subclasses without an applicable reducer keep their module's identity."""
    core._install_forking_override()
    module = _helper_importable_dependencies(tmp_path, monkeypatch)
    module.Base.held = getattr(module, held)

    data = worker._execute_with_joblib_protection(
        _helper_dump, {"value": module.Base, "reducers": reducers}
    )
    returncode, out, err = _helper_load_in_a_fresh_interpreter(
        data,
        module_path=tmp_path,
        source="""\
import pickle
import joblib_importable_reducer_project as module
Base = pickle.load(sys.stdin.buffer)
held = Base.held
print(Base.required, held.required, Base is not module.Base,
      held is getattr(module, held.__name__), held.__bases__[0] is module.Base)
""",
    )

    assert returncode == 0, err
    assert out == "21 21 True True True\n", "the held class should be the module's original class"


def test_joblib_container_root_keeps_its_nested_registered_reducer() -> None:
    cls = _Meta("Reading", (), {"__module__": "joblib_reducer_project"})
    sender = joblib.pool.CustomizablePickler(io.BytesIO(), {_Meta: _helper_registered})

    data = core._dumps_by_value([cls], sender.dispatch_table, queue_first=True)

    assert pickle.loads(data) == ["CUSTOM_REDUCER"], (
        "an exact list never reaches reducer_override, so its first nested class is not the root"
    )


def test_joblib_reused_job_pickler_skips_only_each_checked_root() -> None:
    held = _Meta("Held", (), {"__module__": "joblib_reducer_project"})
    sender = joblib.pool.CustomizablePickler(io.BytesIO(), {_Meta: _helper_registered})
    buffer = _FailingBytesIO()
    pickler = core._JobPickler(buffer, sender.dispatch_table, queue_first=True)

    container = _helper_sent(buffer, functools.partial(pickler.dump_checked_root, [held]))
    pickler.clear_memo()
    checked = _helper_sent(buffer, functools.partial(pickler.dump_checked_root, held))
    # The memo holds the root now, so this dump never offers it to reducer_override.
    memoized = _helper_sent(buffer, functools.partial(pickler.dump_checked_root, held))
    pickler.clear_memo()
    ordinary = _helper_sent(buffer, functools.partial(pickler.dump, held))
    # The memo holds held now, so this failing dump raises before reducer_override runs.
    buffer.fail_writes = True
    with pytest.raises(OSError, match="write-failed"):
        pickler.dump_checked_root(held)
    buffer.fail_writes = False
    pickler.clear_memo()
    after_error = _helper_sent(buffer, functools.partial(pickler.dump, held))

    assert pickle.loads(container) == ["CUSTOM_REDUCER"], "a nested class is not the root"
    checked_loads = pickle.Unpickler(io.BytesIO(checked + memoized))
    assert checked_loads.load() is held, "only the checked root itself should skip the queue"
    assert checked_loads.load() is held
    assert pickle.loads(ordinary) == "CUSTOM_REDUCER", "no checked root should outlive its dump"
    assert pickle.loads(after_error) == "CUSTOM_REDUCER", "a failed dump should keep no root"
