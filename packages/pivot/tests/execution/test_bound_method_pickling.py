from __future__ import annotations

import collections
import contextvars
import ctypes
import datetime
import functools
import io
import json
import multiprocessing.reduction
import os
import pickle
import sys
import types
from typing import TYPE_CHECKING, Any, ClassVar, cast, final, override

import loky.backend.reduction as loky_reduction
import pandas
import pytest

from pivot import exceptions, fingerprint
from pivot.executor import core as executor_core
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess
    from collections.abc import Callable, Iterator


_LOOKUP_READS = contextvars.ContextVar[list[str] | None]("bound_method_lookup_reads", default=None)
_TIMESTAMP_READS = contextvars.ContextVar[list[str] | None](
    "bound_method_timestamp_reads", default=None
)


def _helper_record_lookup(name: str) -> None:
    reads = _LOOKUP_READS.get()
    if reads is not None:
        reads.append(name)


def _helper_identity(owner: object) -> object:
    return owner


def _helper_entry(owner: object) -> str:
    return "original"


def _helper_wrong_entry(owner: object) -> str:
    return "wrong"


def _helper_shadow() -> int:
    return 99


class _PythonReceiver:
    _helper_entry: ClassVar[Any] = _helper_entry


class _NonCythonNativeDescriptorReceiver:
    upper: ClassVar[Any] = str.upper


class _SlottedReceiver:
    __slots__: tuple[str, ...] = ()
    _helper_entry: ClassVar[Any] = _helper_entry


class _ClassReceiver:
    _helper_entry: ClassVar[Any] = classmethod(_helper_entry)


class _DifferentInstanceReceiver:
    def _helper_entry(self) -> str:
        return "wrong-instance"


class _DifferentClassReceiver:
    @classmethod
    def _helper_entry(cls) -> str:
        return "wrong-class"


class _RecursiveReceiver:
    _helper_entry: ClassVar[Any] = _helper_entry


class _SlottedStateReceiver:
    __slots__: tuple[str, ...] = ("_helper_entry",)
    _helper_entry: types.MethodType  # pyright: ignore[reportUninitializedInstanceVariable] - the state fixture fills this slot after construction


class _PropertyReceiver:
    @property
    def _helper_entry(self) -> str:
        _helper_record_lookup("_helper_entry")
        raise RuntimeError("candidate property invoked")


class _CountingPropertyReceiver:
    @property
    def _helper_entry(self) -> str:
        _helper_record_lookup("_helper_entry")
        return "wrong"


class _NonDataDescriptor:
    def __get__(self, instance: object, owner: type | None = None) -> types.MethodType:
        _helper_record_lookup("_helper_entry")
        receiver = owner if instance is None else instance
        return types.MethodType(_helper_wrong_entry, receiver)


class _DataDescriptor(_NonDataDescriptor):
    def __set__(self, instance: object, value: object) -> None:
        raise AssertionError("the fixture never assigns through its descriptor")


class _RaisingNonDataDescriptor(_NonDataDescriptor):
    @override
    def __get__(self, instance: object, owner: type | None = None) -> types.MethodType:
        _helper_record_lookup("_helper_entry")
        raise RuntimeError("candidate descriptor invoked")


class _RaisingDataDescriptor(_RaisingNonDataDescriptor):
    def __set__(self, instance: object, value: object) -> None:
        raise AssertionError("the fixture never assigns through its descriptor")


class _ExactBindingDescriptor:
    def __get__(self, instance: object, owner: type | None = None) -> types.MethodType:
        _helper_record_lookup("_helper_entry")
        receiver = owner if instance is None else instance
        return types.MethodType(_helper_entry, receiver)


class _CallableDescriptor:
    __name__: ClassVar[str] = "_helper_entry"

    def __init__(self) -> None:
        self.__qualname__: str = "_CALLABLE_DESCRIPTOR"

    def __call__(self, owner: object) -> str:
        return "original"

    def __get__(self, instance: object, owner: type | None = None) -> str:
        _helper_record_lookup("_helper_entry")
        return "wrong"


# A Cython-looking name must not let a Python descriptor run during the binding proof.
_CallableDescriptor.__name__ = "cython_function_or_method"
_CALLABLE_DESCRIPTOR = _CallableDescriptor()


class _CallableDescriptorReceiver:
    _helper_entry: ClassVar[_CallableDescriptor] = _CALLABLE_DESCRIPTOR


class _CallableDescriptorMeta(type):
    _helper_entry: ClassVar[_CallableDescriptor] = _CALLABLE_DESCRIPTOR


class _MetaclassCallableDescriptorReceiver(metaclass=_CallableDescriptorMeta):
    pass


class _CallableObjectGetter:
    __objclass__: ClassVar[type]

    def __call__(self, function: object, instance: object, owner: type) -> str:
        _helper_record_lookup("__get__:callable-object")
        return "wrong"


_CallableGetterObjectCallable: type[_CallableDescriptor] = type(
    "_CallableGetterObjectCallable",
    (_CallableDescriptor,),
    {"__module__": __name__, "__get__": _CallableObjectGetter()},
)
_CallableGetterObjectCallable.__name__ = "cython_function_or_method"
_CallableObjectGetter.__objclass__ = _CallableGetterObjectCallable
_CALLABLE_GETTER_OBJECT_CALLABLE = _CallableGetterObjectCallable()
_CALLABLE_GETTER_OBJECT_CALLABLE.__qualname__ = "_CALLABLE_GETTER_OBJECT_CALLABLE"


class _CallableGetterObjectReceiver:
    _helper_entry: ClassVar[_CallableDescriptor] = _CALLABLE_GETTER_OBJECT_CALLABLE


class _NonDataReceiver:
    _helper_entry: ClassVar[_NonDataDescriptor] = _NonDataDescriptor()


class _DataReceiver:
    _helper_entry: ClassVar[_DataDescriptor] = _DataDescriptor()


class _RaisingNonDataReceiver:
    _helper_entry: ClassVar[_RaisingNonDataDescriptor] = _RaisingNonDataDescriptor()


class _RaisingDataReceiver:
    _helper_entry: ClassVar[_RaisingDataDescriptor] = _RaisingDataDescriptor()


class _ExactDescriptorReceiver:
    _helper_entry: ClassVar[_ExactBindingDescriptor] = _ExactBindingDescriptor()


class _DataDescriptorMeta(type):
    _helper_entry: ClassVar[_DataDescriptor] = _DataDescriptor()


class _MetaclassDataReceiver(metaclass=_DataDescriptorMeta):
    _helper_entry: ClassVar[Any] = classmethod(_helper_entry)


class _CustomGetterReceiver:
    _helper_entry: ClassVar[Any] = _helper_entry

    @override
    def __getattribute__(self, name: str) -> Any:
        if name == "_helper_entry":
            _helper_record_lookup(name)
            return types.MethodType(_helper_wrong_entry, self)
        return object.__getattribute__(self, name)


class _CustomGetterMeta(type):
    @override
    def __getattribute__(cls, name: str) -> Any:
        if name == "_helper_entry":
            _helper_record_lookup(name)
            return types.MethodType(_helper_wrong_entry, cls)
        return type.__getattribute__(cls, name)


class _CustomMetaclassReceiver(metaclass=_CustomGetterMeta):
    _helper_entry: ClassVar[Any] = classmethod(_helper_entry)


class _HookedClassmethod(classmethod):  # pyright: ignore[reportMissingTypeArgument] - not subscriptable at run time
    @override
    def __get__(self, instance: object, owner: type | None = None) -> Any:
        _helper_record_lookup("_helper_entry")
        return super().__get__(instance, owner)


class _SubclassedClassmethodReceiver:
    _helper_entry: ClassVar[_HookedClassmethod] = _HookedClassmethod(_helper_entry)


class _DictionaryBase:
    @override
    def __getstate__(self) -> dict[str, object]:
        return vars(_DictionaryBase)["__dict__"].__get__(self, type(self)).copy()

    def __setstate__(self, state: dict[str, object]) -> None:
        vars(_DictionaryBase)["__dict__"].__get__(self, type(self)).update(state)


class _HidingDictionary(dict[str, object]):
    @override
    def __iter__(self) -> Iterator[str]:
        _helper_record_lookup("__dict__.__iter__")
        return iter(())

    @override
    def __contains__(self, key: object) -> bool:
        _helper_record_lookup("__dict__.__contains__")
        return False


class _HiddenDictionaryReceiver(_DictionaryBase):
    _helper_entry: ClassVar[Any] = _helper_entry

    @property
    @override
    def __dict__(self) -> dict[str, object]:  # pyright: ignore[reportIncompatibleVariableOverride] - the raising dictionary property is the input
        _helper_record_lookup("__dict__")
        raise RuntimeError("shadowing dictionary property invoked")


class _OpaqueDictionaryReceiver:
    _helper_entry: ClassVar[Any] = _helper_entry

    @property
    @override
    def __dict__(self) -> dict[str, object]:  # pyright: ignore[reportIncompatibleVariableOverride] - the raising dictionary property is the input
        _helper_record_lookup("__dict__")
        raise RuntimeError("inaccessible dictionary property invoked")

    # Native pickle BUILD would ask this property's __dict__ for state. Keep that independent
    # of the reducer's proof, which must conservatively reject the inaccessible storage.
    @override
    def __getstate__(self) -> dict[str, object]:
        return {"_helper_entry": object.__getattribute__(self, "_helper_entry")}

    def __setstate__(self, state: dict[str, object]) -> None:
        for name, value in state.items():
            object.__setattr__(self, name, value)


# CPython's PyType_FromSpec ABI is checked by:
# uv run pytest packages/pivot/tests/execution/test_bound_method_pickling.py -k B12-native
_PY_TP_MEMBERS = 72
_PY_TP_GETSET = 73
_PY_T_OBJECT = 6
_PY_T_OBJECT_EX = 16
_PY_T_PYSSIZET = 19
_PY_READONLY = 1


@final
class _PyTypeSlot(ctypes.Structure):
    _fields_ = [("slot", ctypes.c_int), ("pfunc", ctypes.c_void_p)]


@final
class _PyTypeSpec(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("basicsize", ctypes.c_int),
        ("itemsize", ctypes.c_int),
        ("flags", ctypes.c_uint),
        ("slots", ctypes.POINTER(_PyTypeSlot)),
    ]


@final
class _PyMemberDef(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("type", ctypes.c_int),
        ("offset", ctypes.c_ssize_t),
        ("flags", ctypes.c_int),
        ("doc", ctypes.c_char_p),
    ]


@final
class _PyGetSetDef(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("get", ctypes.c_void_p),
        ("set", ctypes.c_void_p),
        ("doc", ctypes.c_char_p),
        ("closure", ctypes.c_void_p),
    ]


# Index lookup gives this module private wrappers instead of changing cached API signatures.
_PY_TYPE_FROM_SPEC = ctypes.pythonapi["PyType_FromSpec"]
_PY_TYPE_FROM_SPEC.argtypes = [ctypes.POINTER(_PyTypeSpec)]
_PY_TYPE_FROM_SPEC.restype = ctypes.py_object
_NATIVE_MAPPING_PROXY = types.MappingProxyType(dict[str, object]())


def _helper_native_mappingproxy_getter(owner: object, closure: int | None) -> object:
    # CPython's _ctypes/cfield.c:O_set uses Py_NewRef; callbacks.c transfers that reference.
    # A separate Py_IncRef would leak instead of satisfying the getter's new-reference contract.
    return _NATIVE_MAPPING_PROXY


_NATIVE_MAPPING_PROXY_GETTER = ctypes.CFUNCTYPE(
    ctypes.py_object, ctypes.py_object, ctypes.c_void_p
)(_helper_native_mappingproxy_getter)


def _helper_native_dictionary_type(
    name: str, dictionary_entry: _PyMemberDef | _PyGetSetDef
) -> tuple[type[Any], tuple[object, ...]]:
    offset = object.__basicsize__
    name_buffer = ctypes.create_string_buffer(f"{__name__}.{name}".encode())
    # Py_T_PYSSIZET/READONLY advertises the real dictionary offset to PyType_FromSpec.
    members = (_PyMemberDef * 3)(
        _PyMemberDef(b"__dictoffset__", _PY_T_PYSSIZET, offset, _PY_READONLY, None)
    )
    getsets = (_PyGetSetDef * 2)()
    slots = (_PyTypeSlot * 3)(_PyTypeSlot(_PY_TP_MEMBERS, ctypes.cast(members, ctypes.c_void_p)))
    if isinstance(dictionary_entry, _PyMemberDef):
        # Allocation leaves the slot NULL, so Py_T_OBJECT reads it as None and Py_T_OBJECT_EX
        # raises AttributeError; READONLY only blocks descriptor assignment.
        # Give these instances no attributes: an attribute write fills the slot, and the
        # type's non-GC dealloc never frees a dictionary stored there.
        members[1] = dictionary_entry
    else:
        getsets[0] = dictionary_entry
        slots[1] = _PyTypeSlot(_PY_TP_GETSET, ctypes.cast(getsets, ctypes.c_void_p))
    spec = _PyTypeSpec(
        ctypes.cast(name_buffer, ctypes.c_char_p),
        offset + ctypes.sizeof(ctypes.c_void_p),
        0,
        0,
        slots,
    )
    receiver_class = cast("type[Any]", _PY_TYPE_FROM_SPEC(ctypes.byref(spec)))
    receiver_class._helper_entry = _helper_entry
    # CPython copies the type name and member table but retains the getset table and member
    # names, so their backing storage must outlive the type. Zero-filled entries end the tables.
    return receiver_class, (name_buffer, dictionary_entry, members, getsets, slots, spec)


# The globals match each native type's module/qualname and retain all of its C backing storage.
# The callback and its mappingproxy above also remain alive for every native descriptor read.
_NativeNullObjectReceiver, _NATIVE_NULL_OBJECT_BACKING = _helper_native_dictionary_type(
    "_NativeNullObjectReceiver",
    _PyMemberDef(b"__dict__", _PY_T_OBJECT, object.__basicsize__, _PY_READONLY, None),
)
_NativeNullObjectExReceiver, _NATIVE_NULL_OBJECT_EX_BACKING = _helper_native_dictionary_type(
    "_NativeNullObjectExReceiver",
    _PyMemberDef(b"__dict__", _PY_T_OBJECT_EX, object.__basicsize__, _PY_READONLY, None),
)
_NativeMappingProxyReceiver, _NATIVE_MAPPING_PROXY_BACKING = _helper_native_dictionary_type(
    "_NativeMappingProxyReceiver",
    _PyGetSetDef(
        b"__dict__",
        ctypes.cast(_NATIVE_MAPPING_PROXY_GETTER, ctypes.c_void_p),
        None,
        None,
        None,
    ),
)


class _RawMethodReceiver:
    _helper_entry: ClassVar[Any]


_RawMethodReceiver._helper_entry = types.MethodType(_helper_entry, _RawMethodReceiver)


class _StaticBoundMethodReceiver:
    _helper_entry: ClassVar[Any]


_StaticBoundMethodReceiver._helper_entry = staticmethod(
    types.MethodType(_helper_entry, _StaticBoundMethodReceiver)
)


class _WrongRawReceiver:
    _helper_entry: ClassVar[types.MethodType] = types.MethodType(_helper_entry, _PythonReceiver())


class _EqualCallable:
    __name__: ClassVar[str] = "_helper_entry"

    def __init__(self, result: str) -> None:
        self.result: str = result

    def __call__(self, owner: object) -> str:
        return self.result

    @override
    def __eq__(self, other: object) -> bool:
        return type(other) is _EqualCallable


_EQUAL_WRAPPED = _EqualCallable("wrong")
_EQUAL_SUPPLIED = _EqualCallable("original")


class _EqualCallableReceiver:
    _helper_entry: ClassVar[Any] = classmethod(_EQUAL_WRAPPED)


class _NonDataMeta(type):
    _helper_entry: ClassVar[_NonDataDescriptor] = _NonDataDescriptor()


class _ClassBeforeMetaclassReceiver(metaclass=_NonDataMeta):
    _helper_entry: ClassVar[Any] = classmethod(_helper_entry)


class _FunctionMeta(type):
    _helper_entry: ClassVar[Any] = _helper_entry


class _MetaclassFunctionReceiver(metaclass=_FunctionMeta):
    pass


class _ClassmethodMeta(type):
    _helper_entry: ClassVar[Any] = classmethod(_helper_entry)


class _MetaclassClassmethodReceiver(metaclass=_ClassmethodMeta):
    pass


class _NativeGetterAliasReceiver:
    __getattribute__: ClassVar[Callable[[object, str], Any]] = object.__getattribute__
    _helper_entry: ClassVar[Any] = _helper_entry


class _MissingNameReceiver:
    _helper_entry: ClassVar[Any] = _helper_entry

    def __getattr__(self, name: str) -> Any:
        if name == "_helper_entry":
            _helper_record_lookup(name)
            raise RuntimeError("the present method must not reach __getattr__")
        raise AttributeError(name)


class _CollidingKeyReceiver:
    _helper_entry: ClassVar[Any] = _helper_entry

    @override
    def __hash__(self) -> int:
        return hash("_helper_entry")

    @property
    @override
    def __eq__(self) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride] - property-valued equality is the input
        _helper_record_lookup("__eq__")
        raise RuntimeError("dictionary membership evaluated the key's equality property")


class _CollidingNamespaceKey(str):
    __slots__: tuple[str, ...] = ()
    _target: ClassVar[str] = "_helper_entry"

    @override
    def __hash__(self) -> int:
        return hash(self._target)

    @override
    def __eq__(self, other: object) -> bool:
        reads = _LOOKUP_READS.get()
        if reads is not None:
            reads.append(f"__eq__:{self._target}")
            raise RuntimeError("namespace lookup evaluated key equality")
        return str.__eq__(self, other)


class _CollidingDictNamespaceKey(_CollidingNamespaceKey):
    __slots__: tuple[str, ...] = ()
    _target: ClassVar[str] = "__dict__"


class _CollidingGetNamespaceKey(_CollidingNamespaceKey):
    __slots__: tuple[str, ...] = ()
    _target: ClassVar[str] = "__get__"


def _helper_empty_getstate(self: object) -> dict[str, object]:
    return {}


def _helper_empty_setstate(self: object, state: dict[str, object]) -> None:
    pass


_ClassNamespaceKeyReceiver: type[Any] = type(
    "_ClassNamespaceKeyReceiver",
    (),
    {
        "__module__": __name__,
        "__slots__": (),
        _CollidingNamespaceKey("other"): 1,
        "_helper_entry": _helper_entry,
    },
)

_ClassReceiverNamespaceKeyReceiver: type[Any] = type(
    "_ClassReceiverNamespaceKeyReceiver",
    (),
    {
        "__module__": __name__,
        _CollidingNamespaceKey("other"): 1,
        "_helper_entry": classmethod(_helper_entry),
    },
)

_DictNamespaceKeyReceiver: type[Any] = type(
    "_DictNamespaceKeyReceiver",
    (),
    {
        "__module__": __name__,
        _CollidingDictNamespaceKey("other"): 1,
        "_helper_entry": _helper_entry,
        "__getstate__": _helper_empty_getstate,
        "__setstate__": _helper_empty_setstate,
    },
)

_MetaclassNamespaceKeyMeta: type[type] = type(
    "_MetaclassNamespaceKeyMeta",
    (type,),
    {
        "__module__": __name__,
        _CollidingNamespaceKey("other"): 1,
    },
)

_MetaclassNamespaceKeyReceiver: type[Any] = _MetaclassNamespaceKeyMeta(
    "_MetaclassNamespaceKeyReceiver",
    (),
    {
        "__module__": __name__,
        "_helper_entry": classmethod(_helper_entry),
    },
)

_DescriptorNamespaceKey: type[Any] = type(
    "_DescriptorNamespaceKey",
    (),
    {
        "__module__": __name__,
        _CollidingGetNamespaceKey("other"): 1,
    },
)


class _DescriptorNamespaceKeyMeta(type):
    _helper_entry: ClassVar[Any] = _DescriptorNamespaceKey()


class _DescriptorNamespaceKeyReceiver(metaclass=_DescriptorNamespaceKeyMeta):
    _helper_entry: ClassVar[Any] = classmethod(_helper_entry)


_FunctionNamespaceKeyCallable: type[_CallableDescriptor] = type(
    "_FunctionNamespaceKeyCallable",
    (_CallableDescriptor,),
    {
        "__module__": __name__,
        _CollidingGetNamespaceKey("other"): 1,
    },
)
_FunctionNamespaceKeyCallable.__name__ = "cython_function_or_method"
_FUNCTION_NAMESPACE_KEY_CALLABLE = _FunctionNamespaceKeyCallable()
_FUNCTION_NAMESPACE_KEY_CALLABLE.__qualname__ = "_FUNCTION_NAMESPACE_KEY_CALLABLE"


class _FunctionNamespaceKeyReceiver:
    _helper_entry: ClassVar[_CallableDescriptor] = _FUNCTION_NAMESPACE_KEY_CALLABLE


class _RecordingCallableTypeName(str):
    __slots__: tuple[str, ...] = ()

    @override
    def __eq__(self, other: object) -> bool:
        _helper_record_lookup("__eq__:callable-type-name")
        return str.__eq__(self, other)


class _SubclassedTypeNameCallable(_CallableDescriptor):
    pass


_SubclassedTypeNameCallable.__name__ = _RecordingCallableTypeName("cython_function_or_method")
_SUBCLASSED_TYPE_NAME_CALLABLE = _SubclassedTypeNameCallable()
_SUBCLASSED_TYPE_NAME_CALLABLE.__qualname__ = "_SUBCLASSED_TYPE_NAME_CALLABLE"


class _SubclassedTypeNameReceiver:
    _helper_entry: ClassVar[_CallableDescriptor] = _SUBCLASSED_TYPE_NAME_CALLABLE


class _RecordingMethodName(str):
    __slots__: tuple[str, ...] = ()

    @override
    def __hash__(self) -> int:
        _helper_record_lookup("__hash__:method-name")
        return str.__hash__(self)

    @override
    def __eq__(self, other: object) -> bool:
        _helper_record_lookup("__eq__:method-name")
        return str.__eq__(self, other)


def _helper_subclassed_name_entry(owner: object) -> str:
    return "original"


_helper_subclassed_name_entry.__name__ = _RecordingMethodName("_helper_subclassed_name_entry")


class _SubclassedMethodNameReceiver:
    _helper_subclassed_name_entry: ClassVar[Any] = _helper_subclassed_name_entry


_BorrowedNativeSlotCallable: type[_CallableDescriptor] = type(
    "_BorrowedNativeSlotCallable",
    (_CallableDescriptor,),
    {
        "__module__": __name__,
        "__get__": vars(type(cast("types.MethodType", pandas.NaT.floor).__func__))["__get__"],
    },
)
_BorrowedNativeSlotCallable.__name__ = "cython_function_or_method"
_BORROWED_NATIVE_SLOT_CALLABLE = _BorrowedNativeSlotCallable()
_BORROWED_NATIVE_SLOT_CALLABLE.__qualname__ = "_BORROWED_NATIVE_SLOT_CALLABLE"


class _BorrowedNativeSlotReceiver:
    _helper_entry: ClassVar[_CallableDescriptor] = _BORROWED_NATIVE_SLOT_CALLABLE


class _RecordingTimestampMeta(type):
    @override
    def __getattribute__(cls, name: str) -> Any:
        reads = _TIMESTAMP_READS.get()
        if reads is not None:
            reads.append(name)
        return type.__getattribute__(cls, name)


class _RecordingTimestamp(pandas.Timestamp, metaclass=_RecordingTimestampMeta):  # pyright: ignore[reportGeneralTypeIssues] - pandas stubs use ABCMeta; the runtime metaclass is type
    pass


@pytest.fixture
def pivot_loky_pickler(monkeypatch: pytest.MonkeyPatch) -> None:
    # Match coordinator loky dispatch without acquiring an executor or starting a process.
    monkeypatch.setattr(loky_reduction, "_LokyPickler", loky_reduction.get_loky_pickler())
    monkeypatch.setattr(
        loky_reduction, "_loky_pickler_name", loky_reduction.get_loky_pickler_name()
    )
    loky_reduction.set_loky_pickler(executor_core.__name__)


def _helper_receiver_class(owner: Any) -> type:
    return owner if isinstance(owner, type) else type(owner)


def _helper_assert_reduction(method: types.MethodType, expected: Callable[..., object]) -> None:
    constructor, arguments = executor_core._reduce_bound_method(method)
    assert constructor is expected
    assert len(arguments) == 2
    if expected is types.MethodType:
        assert arguments[0] is method.__func__
        assert arguments[1] is method.__self__
    else:
        assert arguments[0] is method.__self__
        assert arguments[1] == method.__name__


def _helper_on_instance(
    receiver_class: Callable[[], object], function: Callable[..., object] = _helper_entry
) -> types.MethodType:
    return types.MethodType(function, receiver_class())


def _helper_on_class(
    receiver: type, function: Callable[..., object] = _helper_entry
) -> types.MethodType:
    return types.MethodType(function, receiver)


def _helper_shadowed_method(shadow: object) -> types.MethodType:
    owner = _PythonReceiver()
    vars(owner)["_helper_entry"] = shadow
    return types.MethodType(_helper_entry, owner)


def _helper_hidden_dictionary_method() -> types.MethodType:
    owner = _HiddenDictionaryReceiver()
    state = vars(_DictionaryBase)["__dict__"].__get__(owner, type(owner))
    state["_helper_entry"] = "shadow"
    return types.MethodType(_helper_entry, owner)


def _helper_dictionary_subclass_method() -> types.MethodType:
    owner = _PythonReceiver()
    state = _HidingDictionary(_helper_entry="shadow")
    owner.__dict__ = state
    assert object.__getattribute__(owner, "__dict__") is state
    assert dict.__contains__(state, "_helper_entry")
    return types.MethodType(_helper_entry, owner)


def _helper_opaque_dictionary_method() -> types.MethodType:
    owner = _OpaqueDictionaryReceiver()
    object.__setattr__(owner, "_helper_entry", "shadow")
    assert type.__dict__["__dictoffset__"].__get__(type(owner)) != 0
    assert fingerprint.instance_descriptors(type(owner)).dict_descriptor is None
    return types.MethodType(_helper_entry, owner)


def _helper_colliding_key_method() -> types.MethodType:
    owner = _CollidingKeyReceiver()
    cast("dict[object, object]", vars(owner))[owner] = "opaque-key"
    return types.MethodType(_helper_entry, owner)


def _helper_equal_callable_method() -> types.MethodType:
    assert _EQUAL_SUPPLIED is not _EQUAL_WRAPPED
    assert _EQUAL_SUPPLIED == _EQUAL_WRAPPED
    assert _EQUAL_SUPPLIED(None) == "original"
    assert _EQUAL_WRAPPED(None) == "wrong"
    return types.MethodType(_EQUAL_SUPPLIED, _EqualCallableReceiver)


def _helper_recursive_method() -> types.MethodType:
    owner = _RecursiveReceiver()
    method = types.MethodType(_helper_entry, owner)
    vars(owner)["_helper_entry"] = method
    return method


def _helper_slotted_state_method() -> types.MethodType:
    owner = _SlottedStateReceiver()
    method = types.MethodType(_helper_entry, owner)
    owner._helper_entry = method
    return method


def _helper_namespace_state_method() -> types.MethodType:
    owner = types.SimpleNamespace()
    method = types.MethodType(_helper_entry, owner)
    owner._helper_entry = method
    owner.self = owner
    return method


def _helper_own_by_value_classmethod() -> types.MethodType:
    class Project:
        _helper_entry: ClassVar[classmethod[object, [], str]] = classmethod(_helper_entry)

    return types.MethodType(_helper_entry, Project)


def _helper_inherited_by_value_classmethod() -> types.MethodType:
    class ProjectBase:
        _helper_entry: ClassVar[classmethod[object, [], str]] = classmethod(_helper_entry)

    class Project(ProjectBase):
        pass

    return types.MethodType(_helper_entry, Project)


def _helper_by_value_class_shadow() -> types.MethodType:
    class Project(_ClassReceiver):
        _helper_entry: ClassVar[classmethod[object, [], str]] = classmethod(_helper_wrong_entry)

    return types.MethodType(_helper_entry, Project)


def _helper_inherited_referenced_instance_method() -> types.MethodType:
    class Project(_PythonReceiver):
        pass

    return types.MethodType(_helper_entry, Project())


def _helper_inherited_referenced_classmethod() -> types.MethodType:
    class Project(_ClassReceiver):
        pass

    return types.MethodType(_helper_entry, Project)


def _helper_timestamp_method(name: str, by_value: bool) -> types.MethodType:
    if by_value:

        class Stamp(pandas.Timestamp):
            pass

        return cast("types.MethodType", getattr(Stamp, name))
    return cast("types.MethodType", getattr(pandas.Timestamp, name))


def _helper_check_original(method: types.MethodType) -> None:
    assert method() == "original"


def _helper_check_native_null_object_storage(owner: object) -> None:
    descriptor = vars(type(owner))["__dict__"]
    assert type(descriptor) is types.MemberDescriptorType
    assert descriptor.__get__(owner, type(owner)) is None


def _helper_check_native_null_object_ex_storage(owner: object) -> None:
    descriptor = vars(type(owner))["__dict__"]
    assert type(descriptor) is types.MemberDescriptorType
    with pytest.raises(AttributeError):
        descriptor.__get__(owner, type(owner))


def _helper_check_native_mappingproxy_storage(owner: object) -> None:
    descriptor = vars(type(owner))["__dict__"]
    assert type(descriptor) is types.GetSetDescriptorType
    assert descriptor.__get__(owner, type(owner)) is _NATIVE_MAPPING_PROXY


def _helper_check_identity(method: types.MethodType) -> None:
    assert method() is method.__self__


def _helper_check_native_descriptor_type_error(method: types.MethodType) -> None:
    assert method.__func__ is str.upper
    with pytest.raises(TypeError):
        method()


def _helper_check_now(method: types.MethodType) -> None:
    result = method(tz="UTC")
    assert isinstance(result, pandas.Timestamp)
    assert result.utcoffset() == datetime.timedelta(0)


def _helper_check_fromordinal(method: types.MethodType) -> None:
    result = method(737791)
    assert isinstance(result, pandas.Timestamp)
    assert result.year == 2021


def _helper_nat_floor_method() -> types.MethodType:
    return cast("types.MethodType", pandas.NaT.floor)


def _helper_business_hour_rollforward_method() -> types.MethodType:
    return cast("types.MethodType", pandas.offsets.BusinessHour().rollforward)


def _helper_check_nat_floor(method: types.MethodType) -> None:
    assert method("D") is pandas.NaT


def _helper_check_business_hour_rollforward(method: types.MethodType) -> None:
    assert method(pandas.Timestamp("2021-01-02")) == pandas.Timestamp("2021-01-04 09:00:00")


# Stable ids keep each decision-table boundary independently selectable, including preservation
# controls whose calls alone would not distinguish getattr from MethodType.
_BINDING_CASES = [
    pytest.param(
        functools.partial(types.MethodType, _helper_identity, 0),
        types.MethodType,
        _helper_check_identity,
        False,
        id="B1-builtin-zero",
    ),
    pytest.param(
        functools.partial(types.MethodType, _helper_identity, 1),
        types.MethodType,
        _helper_check_identity,
        False,
        id="B1-builtin-one",
    ),
    pytest.param(
        functools.partial(types.MethodType, _helper_identity, 2),
        types.MethodType,
        _helper_check_identity,
        False,
        id="B1-builtin-two",
    ),
    pytest.param(
        functools.partial(types.MethodType, _helper_identity, False),
        types.MethodType,
        _helper_check_identity,
        False,
        id="B1-builtin-false",
    ),
    pytest.param(
        functools.partial(types.MethodType, _helper_identity, ""),
        types.MethodType,
        _helper_check_identity,
        False,
        id="B1-builtin-empty-string",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _DifferentInstanceReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B2-different-instance-function",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _DifferentClassReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B2-different-class-function",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _PythonReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B3-plain-function-bound-to-class",
    ),
    pytest.param(
        functools.partial(_helper_shadowed_method, None),
        types.MethodType,
        _helper_check_original,
        False,
        id="B4-shadow-none",
    ),
    pytest.param(
        functools.partial(_helper_shadowed_method, False),
        types.MethodType,
        _helper_check_original,
        False,
        id="B4-shadow-false",
    ),
    pytest.param(
        functools.partial(_helper_shadowed_method, 0),
        types.MethodType,
        _helper_check_original,
        False,
        id="B4-shadow-zero",
    ),
    pytest.param(
        functools.partial(_helper_shadowed_method, ""),
        types.MethodType,
        _helper_check_original,
        False,
        id="B4-shadow-empty-string",
    ),
    pytest.param(
        functools.partial(_helper_shadowed_method, _helper_shadow),
        types.MethodType,
        _helper_check_original,
        False,
        id="B4-shadow-function",
    ),
    pytest.param(
        functools.partial(
            _helper_shadowed_method, types.MethodType(_helper_entry, _PythonReceiver())
        ),
        types.MethodType,
        _helper_check_original,
        False,
        id="B4-shadow-other-receiver-method",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _PythonReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B13-referenced-python-instance",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _SlottedReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B13-dictionary-free-slotted-instance",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _ClassReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B13-referenced-python-classmethod",
    ),
    pytest.param(
        functools.partial(_helper_timestamp_method, "now", False),
        getattr,
        _helper_check_now,
        False,
        id="B14-referenced-timestamp-now",
    ),
    pytest.param(
        functools.partial(_helper_timestamp_method, "fromordinal", False),
        getattr,
        _helper_check_fromordinal,
        False,
        id="B14-referenced-timestamp-fromordinal",
    ),
    pytest.param(
        functools.partial(_helper_timestamp_method, "now", True),
        getattr,
        _helper_check_now,
        True,
        id="B14-by-value-timestamp-now",
    ),
    pytest.param(
        functools.partial(_helper_timestamp_method, "fromordinal", True),
        getattr,
        _helper_check_fromordinal,
        True,
        id="B14-by-value-timestamp-fromordinal",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _RawMethodReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B15-raw-bound-method",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _StaticBoundMethodReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B15-staticmethod-bound-method",
    ),
    pytest.param(
        _helper_equal_callable_method,
        types.MethodType,
        _helper_check_original,
        False,
        id="B16-equal-distinct-callables",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _WrongRawReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B16-raw-method-wrong-receiver",
    ),
    pytest.param(
        _helper_own_by_value_classmethod,
        types.MethodType,
        _helper_check_original,
        True,
        id="B17-own-by-value-classmethod",
    ),
    pytest.param(
        _helper_inherited_by_value_classmethod,
        types.MethodType,
        _helper_check_original,
        True,
        id="B17-inherited-by-value-definer",
    ),
    pytest.param(
        _helper_by_value_class_shadow,
        types.MethodType,
        _helper_check_original,
        True,
        id="B17-by-value-class-shadow",
    ),
    pytest.param(
        _helper_inherited_referenced_instance_method,
        getattr,
        _helper_check_original,
        True,
        id="B18-inherited-referenced-instance-method",
    ),
    pytest.param(
        _helper_inherited_referenced_classmethod,
        getattr,
        _helper_check_original,
        True,
        id="B18-inherited-referenced-classmethod",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _ClassReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B19-classmethod-bound-to-instance",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _ClassBeforeMetaclassReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B20-class-before-nondata-metaclass",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _MetaclassFunctionReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B21-metaclass-only-function",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _MetaclassClassmethodReceiver),
        types.MethodType,
        _helper_check_original,
        False,
        id="B21-metaclass-classmethod-wrong-owner",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _NativeGetterAliasReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B22-native-getter-alias",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _MissingNameReceiver),
        getattr,
        _helper_check_original,
        False,
        id="B22-present-method-with-getattr-hook",
    ),
    pytest.param(
        _helper_colliding_key_method,
        types.MethodType,
        _helper_check_original,
        False,
        id="B23-colliding-receiver-key",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _NonCythonNativeDescriptorReceiver, str.upper),
        types.MethodType,
        _helper_check_native_descriptor_type_error,
        False,
        id="B7-non-cython-native-descriptor",
    ),
]


@pytest.mark.parametrize(("make_method", "constructor", "check", "by_value"), _BINDING_CASES)
def test_bound_method_reduction_preserves_binding(
    make_method: Callable[[], types.MethodType],
    constructor: Callable[..., object],
    check: Callable[[types.MethodType], None],
    by_value: bool,
) -> None:
    method = make_method()
    assert type(method) is types.MethodType
    assert executor_core._sent_by_value(_helper_receiver_class(method.__self__)) is by_value
    check(method)

    _helper_assert_reduction(method, constructor)


@pytest.mark.usefixtures("pivot_loky_pickler")
@pytest.mark.parametrize(("make_method", "constructor", "check", "by_value"), _BINDING_CASES)
def test_loky_round_trip_preserves_bound_method_binding(
    make_method: Callable[[], types.MethodType],
    constructor: Callable[..., object],
    check: Callable[[types.MethodType], None],
    by_value: bool,
) -> None:
    method = make_method()
    assert executor_core._sent_by_value(_helper_receiver_class(method.__self__)) is by_value
    _helper_assert_reduction(method, constructor)

    loaded_method, loaded_owner = pickle.loads(
        loky_reduction.dumps((method, method.__self__), reducers=executor_core._JOB_REDUCERS)
    )

    assert type(loaded_method) is types.MethodType
    assert loaded_method.__self__ is loaded_owner
    check(loaded_method)


@pytest.mark.usefixtures("pivot_loky_pickler")
@pytest.mark.parametrize(
    ("make_method", "self_aliases"),
    [
        pytest.param(_helper_recursive_method, (), id="B5-instance-dictionary"),
        pytest.param(_helper_slotted_state_method, (), id="B5-instance-slot"),
        pytest.param(
            _helper_namespace_state_method, ("self",), id="B5-self-referential-simple-namespace"
        ),
    ],
)
def test_state_held_bound_method_round_trip_keeps_its_receiver(
    make_method: Callable[[], types.MethodType],
    self_aliases: tuple[str, ...],
) -> None:
    method = make_method()
    _helper_assert_reduction(method, types.MethodType)

    loaded_method, loaded_owner = pickle.loads(
        loky_reduction.dumps((method, method.__self__), reducers=executor_core._JOB_REDUCERS)
    )

    assert type(loaded_method) is types.MethodType
    assert loaded_method.__self__ is loaded_owner
    assert loaded_owner._helper_entry is loaded_method
    assert loaded_method.__func__ is _helper_entry
    assert loaded_method() == "original"
    for name in self_aliases:
        assert getattr(loaded_owner, name) is loaded_owner


@pytest.mark.usefixtures("pivot_loky_pickler")
@pytest.mark.parametrize(
    ("receiver_class", "check_storage"),
    [
        pytest.param(
            _NativeNullObjectReceiver,
            _helper_check_native_null_object_storage,
            id="B12-native-null-object",
        ),
        pytest.param(
            _NativeNullObjectExReceiver,
            _helper_check_native_null_object_ex_storage,
            id="B12-native-null-object-ex",
        ),
        pytest.param(
            _NativeMappingProxyReceiver,
            _helper_check_native_mappingproxy_storage,
            id="B12-native-mappingproxy",
        ),
    ],
)
def test_bound_method_reduction_rejects_non_dict_native_storage(
    receiver_class: type[Any], check_storage: Callable[[object], None]
) -> None:
    method = _helper_on_instance(receiver_class)
    assert vars(type)["__dictoffset__"].__get__(receiver_class) == object.__basicsize__ != 0
    descriptor = vars(receiver_class)["__dict__"]
    assert descriptor.__objclass__ is receiver_class
    assert fingerprint.instance_descriptors(receiver_class).dict_descriptor is descriptor
    check_storage(method.__self__)
    _helper_check_original(method)
    _helper_assert_uncertain_round_trip(method, _helper_pair_payload, _helper_loaded_pair)


_LOOKUP_CASES = [
    pytest.param(
        functools.partial(_helper_on_instance, _PropertyReceiver), id="B6-property-raises"
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _CountingPropertyReceiver), id="B6-property-counts"
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _RaisingDataReceiver), id="B6-data-descriptor-raises"
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _RaisingNonDataReceiver),
        id="B6-nondata-descriptor-raises",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _DataReceiver), id="B6-data-descriptor-counts"
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _NonDataReceiver), id="B6-nondata-descriptor-counts"
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _ExactDescriptorReceiver),
        id="B7-descriptor-would-return-exact-method",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _CallableDescriptorReceiver, _CALLABLE_DESCRIPTOR),
        id="B7-callable-instance-descriptor-is-function",
    ),
    pytest.param(
        functools.partial(
            _helper_on_instance, _CallableGetterObjectReceiver, _CALLABLE_GETTER_OBJECT_CALLABLE
        ),
        id="B7-callable-getter-object",
    ),
    pytest.param(
        functools.partial(
            _helper_on_instance, _BorrowedNativeSlotReceiver, _BORROWED_NATIVE_SLOT_CALLABLE
        ),
        id="B7-callable-borrowed-native-get-slot",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _MetaclassDataReceiver),
        id="B8-metaclass-data-descriptor",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _CustomGetterReceiver), id="B9-instance-getattribute"
    ),
    pytest.param(
        functools.partial(_helper_on_class, _CustomMetaclassReceiver),
        id="B9-metaclass-getattribute",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _SubclassedClassmethodReceiver),
        id="B10-classmethod-subclass",
    ),
    pytest.param(_helper_hidden_dictionary_method, id="B11-hidden-native-dictionary"),
    pytest.param(_helper_opaque_dictionary_method, id="B12-inaccessible-dictionary-storage"),
    pytest.param(_helper_dictionary_subclass_method, id="B11-native-dictionary-subclass-shadow"),
    pytest.param(
        functools.partial(
            _helper_on_class, _MetaclassCallableDescriptorReceiver, _CALLABLE_DESCRIPTOR
        ),
        id="B21-callable-metaclass-descriptor-is-function",
    ),
    pytest.param(_helper_colliding_key_method, id="B23-colliding-key-equality-property"),
    pytest.param(
        functools.partial(_helper_on_instance, _ClassNamespaceKeyReceiver),
        id="B26-class-namespace-colliding-key",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _ClassReceiverNamespaceKeyReceiver),
        id="B26-class-receiver-namespace-colliding-key",
    ),
    pytest.param(
        functools.partial(_helper_on_instance, _DictNamespaceKeyReceiver),
        id="B26-dict-descriptor-namespace-colliding-key",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _MetaclassNamespaceKeyReceiver),
        id="B26-metaclass-namespace-colliding-key",
    ),
    pytest.param(
        functools.partial(_helper_on_class, _DescriptorNamespaceKeyReceiver),
        id="B26-descriptor-type-namespace-colliding-key",
    ),
    pytest.param(
        functools.partial(
            _helper_on_instance, _FunctionNamespaceKeyReceiver, _FUNCTION_NAMESPACE_KEY_CALLABLE
        ),
        id="B26-callable-type-namespace-colliding-key",
    ),
    pytest.param(
        functools.partial(
            _helper_on_instance, _SubclassedTypeNameReceiver, _SUBCLASSED_TYPE_NAME_CALLABLE
        ),
        id="B26-callable-type-name-str-subclass",
    ),
    pytest.param(
        functools.partial(
            _helper_on_instance, _SubclassedMethodNameReceiver, _helper_subclassed_name_entry
        ),
        id="B26-method-name-str-subclass",
    ),
]


@pytest.mark.usefixtures("pivot_loky_pickler")
@pytest.mark.parametrize("make_method", _LOOKUP_CASES)
def test_bound_method_selection_runs_no_receiver_lookup(
    make_method: Callable[[], types.MethodType],
) -> None:
    _helper_assert_uncertain_round_trip(make_method(), _helper_pair_payload, _helper_loaded_pair)


def _helper_pair_payload(method: types.MethodType) -> object:
    return method, method.__self__


def _helper_receiver_payload(method: types.MethodType) -> object:
    return method.__self__


def _helper_loaded_pair(value: Any) -> tuple[types.MethodType, object]:
    return value


def _helper_loaded_state_method(value: Any) -> tuple[types.MethodType, object]:
    return vars(value)["_helper_entry"], value


def _helper_assert_uncertain_round_trip(
    method: types.MethodType,
    make_payload: Callable[[types.MethodType], object],
    read_loaded: Callable[[object], tuple[types.MethodType, object]],
) -> None:
    assert not executor_core._sent_by_value(_helper_receiver_class(method.__self__)), (
        "uncertain-binding receiver classes are referenced"
    )
    reads = list[str]()
    token = _LOOKUP_READS.set(reads)
    try:
        _helper_assert_reduction(method, types.MethodType)
        assert reads == [], "selection must not invoke candidate lookup or dictionary properties"

        loaded = pickle.loads(
            loky_reduction.dumps(make_payload(method), reducers=executor_core._JOB_REDUCERS)
        )
        loaded_method, loaded_owner = read_loaded(loaded)

        assert type(loaded_method) is types.MethodType
        assert loaded_method.__self__ is loaded_owner
        assert loaded_method.__func__ is method.__func__
        assert loaded_method() == "original"
        assert reads == [], "serialization and reconstruction must also bypass candidate getters"
    finally:
        _LOOKUP_READS.reset(token)


@pytest.mark.usefixtures("pivot_loky_pickler")
@pytest.mark.parametrize(
    ("make_method", "make_payload", "read_loaded"),
    [
        pytest.param(
            functools.partial(_helper_shadowed_method, "shadow"),
            _helper_pair_payload,
            _helper_loaded_pair,
            id="instance-dictionary-shadow",
        ),
        pytest.param(
            functools.partial(_helper_on_instance, _CustomGetterReceiver),
            _helper_pair_payload,
            _helper_loaded_pair,
            id="custom-getattribute",
        ),
        pytest.param(
            functools.partial(_helper_on_instance, _ClassReceiver),
            _helper_pair_payload,
            _helper_loaded_pair,
            id="classmethod-bound-to-instance",
        ),
        pytest.param(
            functools.partial(_helper_on_class, _PythonReceiver),
            _helper_pair_payload,
            _helper_loaded_pair,
            id="plain-function-bound-to-class",
        ),
        pytest.param(
            functools.partial(_helper_on_class, _MetaclassDataReceiver),
            _helper_pair_payload,
            _helper_loaded_pair,
            id="metaclass-data-descriptor",
        ),
        pytest.param(
            _helper_recursive_method,
            _helper_receiver_payload,
            _helper_loaded_state_method,
            id="recursive-instance-state",
        ),
    ],
)
def test_uncertain_binding_keeps_the_original_function_and_receiver(
    make_method: Callable[[], types.MethodType],
    make_payload: Callable[[types.MethodType], object],
    read_loaded: Callable[[object], tuple[types.MethodType, object]],
) -> None:
    _helper_assert_uncertain_round_trip(make_method(), make_payload, read_loaded)


@pytest.mark.usefixtures("pivot_loky_pickler")
def test_by_value_receiver_shadow_keeps_the_original_bound_method() -> None:
    class ProjectList(collections.UserList[int]):
        pass

    receiver = ProjectList([1, 2, 3])
    vars(receiver)["__len__"] = _helper_shadow
    method = types.MethodType(
        cast("Callable[[collections.UserList[int]], int]", collections.UserList.__len__), receiver
    )
    assert executor_core._sent_by_value(type(receiver))
    definer = next(cls for cls in type(receiver).__mro__ if "__len__" in vars(cls))
    assert definer is collections.UserList
    assert not executor_core._sent_by_value(definer)
    _helper_assert_reduction(method, types.MethodType)

    loaded_method, loaded_receiver = pickle.loads(
        loky_reduction.dumps((method, receiver), reducers=executor_core._JOB_REDUCERS)
    )

    assert type(loaded_method) is types.MethodType
    assert loaded_method.__self__ is loaded_receiver
    assert loaded_method.__func__ is collections.UserList.__len__
    assert loaded_receiver.data == [1, 2, 3]
    assert loaded_method() == 3
    assert loaded_receiver.__len__() == 99, "the shadow must survive as receiver state"


@pytest.mark.usefixtures("pivot_loky_pickler")
def test_unprovable_cython_binding_is_refused_by_the_coordinator() -> None:
    owner = _RecordingTimestamp
    method = cast("types.MethodType", owner.fromordinal)
    assert type(method) is types.MethodType
    assert not executor_core._sent_by_value(owner)

    # This is the coordinator's synchronous producer call, not a mocked refusal or a worker.
    with pytest.raises(exceptions.UnsendableValueError, match="fromordinal"):
        loky_reduction.dumps(method, reducers=executor_core._JOB_REDUCERS)

    reads = list[str]()
    token = _TIMESTAMP_READS.set(reads)
    try:
        assert not executor_core._sent_by_value(owner)
        classifier_reads = reads.copy()
        reads.clear()

        _helper_assert_reduction(method, types.MethodType)

        assert reads == classifier_reads, "reduction may add no reads beyond _sent_by_value alone"
    finally:
        _TIMESTAMP_READS.reset(token)


@pytest.mark.usefixtures("pivot_loky_pickler")
def test_cython_function_bound_to_its_class_is_refused_by_the_coordinator() -> None:
    owner = type(pandas.NaT)
    method = types.MethodType(vars(owner)["floor"], owner)
    assert type(method) is types.MethodType
    assert not executor_core._sent_by_value(owner)
    assert method("D") is pandas.NaT

    with pytest.raises(exceptions.UnsendableValueError):
        loky_reduction.dumps((method, owner), reducers=executor_core._JOB_REDUCERS)

    _helper_assert_reduction(method, types.MethodType)


_INNER_PROJECT = """\
import types
from collections.abc import Callable


def identity(owner: types.SimpleNamespace) -> int:
    return owner.value + 10


def make() -> Callable:
    receiver = types.SimpleNamespace(value=1)
    held = types.MethodType(identity, receiver)

    def call() -> tuple:
        return held(), held, receiver

    return call


class Holder:
    receiver = types.SimpleNamespace(value=1)
    held = types.MethodType(identity, receiver)

    @classmethod
    def call(cls) -> tuple:
        return cls.held(), cls.held, cls.receiver
"""


def _helper_inner_closure(module: types.ModuleType) -> Any:
    return module.make()


def _helper_inner_class(module: types.ModuleType) -> Any:
    return module.Holder


def _helper_invoke_closure(value: Any) -> tuple[int, types.MethodType, object]:
    return value()


def _helper_invoke_class(value: Any) -> tuple[int, types.MethodType, object]:
    return value.call()


@pytest.mark.parametrize(
    ("make_payload", "invoke"),
    [
        pytest.param(_helper_inner_closure, _helper_invoke_closure, id="function-closure"),
        pytest.param(_helper_inner_class, _helper_invoke_class, id="project-class"),
    ],
)
def test_inner_job_pickler_preserves_a_held_bound_method(
    tmp_path: pathlib.Path,
    make_payload: Callable[[types.ModuleType], Any],
    invoke: Callable[[Any], tuple[int, types.MethodType, object]],
) -> None:
    module = helpers.project_module(tmp_path, _INNER_PROJECT, name="bound_method_inner_project")
    payload = make_payload(module)
    assert executor_core._sent_by_value(payload)
    sender = multiprocessing.reduction.ForkingPickler(io.BytesIO(), pickle.HIGHEST_PROTOCOL)

    data = executor_core._dumps_by_value(payload, sender.dispatch_table, queue_first=False)
    loaded = executor_core._load_by_value(data)
    result, loaded_method, loaded_receiver = invoke(loaded)

    assert result == 11
    assert type(loaded_method) is types.MethodType
    assert loaded_method.__self__ is loaded_receiver
    assert loaded_method() == 11


_INNER_CYTHON_PROJECT = """\
import types
from collections.abc import Callable


def make(held: types.MethodType) -> Callable[[], tuple[types.MethodType, object]]:
    receiver = held.__self__

    def call() -> tuple[types.MethodType, object]:
        return held, receiver

    return call
"""


@pytest.mark.usefixtures("pivot_loky_pickler")
@pytest.mark.parametrize(
    ("make_method", "check"),
    [
        pytest.param(
            _helper_nat_floor_method,
            _helper_check_nat_floor,
            id="B14-referenced-nat-floor",
        ),
        pytest.param(
            _helper_business_hour_rollforward_method,
            _helper_check_business_hour_rollforward,
            id="B14-referenced-business-hour-rollforward",
        ),
    ],
)
def test_stock_cython_method_round_trips_through_coordinator_and_inner_picklers(
    tmp_path: pathlib.Path,
    make_method: Callable[[], types.MethodType],
    check: Callable[[types.MethodType], None],
) -> None:
    method = make_method()
    assert type(method) is types.MethodType
    assert not executor_core._sent_by_value(_helper_receiver_class(method.__self__))
    check(method)
    _helper_assert_reduction(method, getattr)

    loaded_method, loaded_owner = pickle.loads(
        loky_reduction.dumps((method, method.__self__), reducers=executor_core._JOB_REDUCERS)
    )

    assert type(loaded_method) is types.MethodType
    assert loaded_method.__self__ is loaded_owner
    assert loaded_method.__func__ is method.__func__
    check(loaded_method)

    module = helpers.project_module(
        tmp_path, _INNER_CYTHON_PROJECT, name="bound_method_cython_project"
    )
    payload = module.make(method)
    assert executor_core._sent_by_value(payload)
    sender = multiprocessing.reduction.ForkingPickler(io.BytesIO(), pickle.HIGHEST_PROTOCOL)

    data = executor_core._dumps_by_value(payload, sender.dispatch_table, queue_first=False)
    loaded = cast(
        "Callable[[], tuple[types.MethodType, object]]", executor_core._load_by_value(data)
    )
    loaded_method, loaded_owner = loaded()

    assert type(loaded_method) is types.MethodType
    assert loaded_method.__self__ is loaded_owner
    assert loaded_method.__func__ is method.__func__
    check(loaded_method)


# Keep default fingerprinting:
#   pivot repro --json
#   pivot run --json demo/compute
_AD_HOC_FACTORIES_PIPELINE = """\
import dataclasses
import json
import os
import pathlib
import types

from pivot import Pipeline, stage


COORDINATOR_PID = os.getpid()


def _ident(owner: int) -> int:
    return owner


@dataclasses.dataclass
class First:
    value: int = dataclasses.field(default_factory=types.MethodType(_ident, 1))


@dataclasses.dataclass
class Second:
    value: int = dataclasses.field(default_factory=types.MethodType(_ident, 2))


@stage
def compute() -> str:
    pathlib.Path("worker.json").write_text(json.dumps({
        "stage_pid": os.getpid(), "coordinator_pid": COORDINATOR_PID,
    }))
    return f"{First().value},{Second().value}"


with Pipeline("demo") as pipeline:
    compute()
"""


def _helper_assert_one_stage_ran(proc: subprocess.CompletedProcess[str], stage: str) -> None:
    output = helpers.ok(proc)
    events = helpers.jsonl_events(proc.stdout)
    completed = [event for event in events if event["type"] == "stage_complete"]
    assert len(completed) == 1, output
    assert completed[0]["stage"] == stage, output
    assert completed[0]["status"] == "ran", output
    summaries = [event for event in events if event["type"] == "execution_result"]
    assert len(summaries) == 1, output
    summary = summaries[0]
    assert (summary["ran"], summary["skipped"], summary["failed"]) == (1, 0, 0), output


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(("repro", "--json"), id="repro"),
        pytest.param(("run", "--json", "demo/compute"), id="run"),
    ],
)
def test_ad_hoc_bound_factories_run_in_the_worker(
    tmp_path: pathlib.Path, tmp_path_factory: pytest.TempPathFactory, arguments: tuple[str, ...]
) -> None:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_AD_HOC_FACTORIES_PIPELINE)
    temporary = tmp_path_factory.mktemp("bm")

    plain = helpers.run_cli(
        root, home, sys.executable, "-c", "import pipeline; print(pipeline.compute())"
    )
    helpers.ok(plain)
    assert plain.stdout == "1,2\n", plain.stdout + plain.stderr
    (root / "worker.json").unlink()

    proc = helpers.run_pivot(
        root, home, *arguments, extra_env={"TMPDIR": str(temporary)}, timeout=300
    )

    _helper_assert_one_stage_ran(proc, "demo/compute")
    assert (root / "data" / "demo" / "compute.txt").read_text() == "1,2"
    where = json.loads((root / "worker.json").read_text())
    assert where["stage_pid"] != where["coordinator_pid"], where
    assert where["stage_pid"] != os.getpid(), where


_HELD_HELPER_A = """\
import multiprocessing
import os
import types
from collections.abc import Callable


def identity(owner: int) -> tuple[int, int, str]:
    return owner + 10, os.getpid(), multiprocessing.get_start_method()


def make() -> Callable[[], tuple[int, int, str]]:
    held = types.MethodType(identity, 1)

    def call() -> tuple[int, int, str]:
        return held()

    return call
"""
_HELD_HELPER_B = _HELD_HELPER_A.replace("owner + 10", "owner + 200")

# Only this mid-run module-edit fixture uses unsafe fingerprinting:
#   PIVOT_UNSAFE_FINGERPRINTING=1 pivot repro --json
#   PIVOT_UNSAFE_FINGERPRINTING=1 pivot run --json demo/held_code
_SPAWN_PIPELINE = """\
import concurrent.futures
import json
import multiprocessing
import os
import pathlib

from pivot import Pipeline, stage

from held_helper import make


@stage
def held_code() -> str:
    # Build the binding inside the stage, before the edit, so the child uses _JobPickler.
    held = make()
    path = pathlib.Path("held_helper.py")
    edited = __EDITED_SOURCE__
    path.write_text(edited)
    published = path.read_text()
    assert published == edited
    assert "return owner + 200," in published
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        value, child_pid, start_method = pool.submit(held).result(timeout=60)
    return json.dumps({
        "value": value,
        "child_pid": child_pid,
        "stage_pid": os.getpid(),
        "start_method": start_method,
    })


with Pipeline("demo") as pipeline:
    held_code()
""".replace("__EDITED_SOURCE__", repr(_HELD_HELPER_B))


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(("repro", "--json"), id="repro"),
        pytest.param(("run", "--json", "demo/held_code"), id="run"),
    ],
)
def test_spawn_pool_keeps_a_held_bound_function_until_a_fresh_run(
    tmp_path: pathlib.Path, tmp_path_factory: pytest.TempPathFactory, arguments: tuple[str, ...]
) -> None:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_SPAWN_PIPELINE)
    (root / "held_helper.py").write_text(_HELD_HELPER_A)
    temporary = tmp_path_factory.mktemp("bm")
    environment = {"PIVOT_UNSAFE_FINGERPRINTING": "1", "TMPDIR": str(temporary)}

    first_proc = helpers.run_pivot(root, home, *arguments, extra_env=environment, timeout=300)

    _helper_assert_one_stage_ran(first_proc, "demo/held_code")
    first = json.loads((root / "data" / "demo" / "held_code.txt").read_text())
    assert first["value"] == 11, first
    assert first["child_pid"] != first["stage_pid"], first
    assert first["start_method"] == "spawn", first
    assert (root / "held_helper.py").read_text() == _HELD_HELPER_B

    second_proc = helpers.run_pivot(root, home, *arguments, extra_env=environment, timeout=300)

    _helper_assert_one_stage_ran(second_proc, "demo/held_code")
    second = json.loads((root / "data" / "demo" / "held_code.txt").read_text())
    assert second["value"] == 201, second
    assert second["child_pid"] != second["stage_pid"], second
    assert second["start_method"] == "spawn", second
    assert second["stage_pid"] != first["stage_pid"], (first, second)
    assert (root / "held_helper.py").read_text() == _HELD_HELPER_B
