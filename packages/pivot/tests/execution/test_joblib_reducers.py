from __future__ import annotations

import contextlib
import functools
import io
import multiprocessing.reduction
import operator
import pickle
import types
from typing import TYPE_CHECKING, Any, cast, override

import cloudpickle
import joblib
import joblib.pool
import pytest

from pivot.executor import core, worker

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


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


def _helper_bytes(value: object) -> tuple[type[bytes], tuple[bytes]]:
    return bytes, (b"CUSTOM_REDUCER",)


def _helper_token_reduce(
    value: object, *, child: type
) -> tuple[Callable[[object], object], tuple[type]]:
    return _helper_identity, (child,)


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


def test_joblib_class_state_follows_registered_reducer_dependencies() -> None:
    namespace: dict[str, Any] = {"__name__": "joblib_reducer_project", "Meta": _Meta}
    exec(
        """\
class Base:
    required = 21

class Child(Base):
    pass

class Token(metaclass=Meta):
    pass

Base.token = Token
""",
        namespace,
    )
    base, child, token = namespace["Base"], namespace["Child"], namespace["Token"]
    sender = joblib.pool.CustomizablePickler(
        io.BytesIO(), {_Meta: functools.partial(_helper_token_reduce, child=child)}
    )
    pickler = core._JobPickler(io.BytesIO(), sender.dispatch_table, queue_first=True)
    _, _, state, _, _, set_state = cast(
        "core._ClassReduce", cloudpickle.Pickler(io.BytesIO()).reducer_override(base)
    )

    steps = core._class_state_in_two_steps(base, state, set_state, pickler)

    assert steps is not None, "Token's registered reduction should reach Child through its args"
    reduction: Any = steps.__reduce__()
    first = reduction[1][2]
    deferred = reduction[2]
    assert first[0]["required"] == 21
    assert "token" not in first[0], "Token must wait until Base's required state has been set"
    assert deferred[0] == {"token": token}
    assert first[0] | deferred[0] == state[0]
    assert first[1] == state[1]
    assert deferred[1] == {}
