from __future__ import annotations

import _compat_pickle
import abc
import atexit
import builtins
import collections
import contextlib
import copyreg
import dis
import functools
import importlib
import inspect
import io
import itertools
import logging
import multiprocessing as mp
import multiprocessing.context
import multiprocessing.reduction
import multiprocessing.resource_tracker
import multiprocessing.util
import operator
import os
import pathlib
import pickle
import signal
import sys
import tempfile
import threading
import time
import types as _stdlib_types
import typing
import weakref
from multiprocessing import managers
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    NotRequired,
    TypedDict,
    cast,
    final,
    override,
)

import cloudpickle
import loky
import loky.backend.context
import loky.backend.fork_exec
import loky.backend.popen_loky_posix
import loky.backend.process
import loky.backend.reduction
import loky.backend.resource_tracker
import loky.backend.spawn
import loky.process_executor
import loky.reusable_executor
from cloudpickle import cloudpickle as cloudpickle_module

from pivot import (
    config,
    discovery,
    exceptions,
    fingerprint,
    gc_guard,
    loaded_source,
    parameters,
    project,
    registry,
    types,
    undeclared,
    view_finder,
)
from pivot import state_dir as state_dir_mod
from pivot.executor import admission, tracked_restore, worker
from pivot.storage import cache, disk, naming, ownership, track, workspace
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import OnError, OutputMessage, StageResult, StageStatus

if TYPE_CHECKING:
    import concurrent.futures
    from collections.abc import Container, Generator, Iterable, Mapping, Sequence
    from multiprocessing.process import BaseProcess

    from _typeshed import SupportsWrite

    from pivot import stage_code
    from pivot.engine import types as engine_types
    from pivot.registry import RegistryStageInfo

logger = logging.getLogger(__name__)

ONE_SHOT_WORKER_IDLE_TIMEOUT_S: Final[float] = 10.0


def start_resource_trackers() -> None:
    """Start resource trackers before Textual replaces ``sys.stderr`` with an invalid fd."""
    multiprocessing.resource_tracker.ensure_running()
    loky.backend.resource_tracker.ensure_running()


def _noop() -> None:
    """Module-level for pickling."""
    pass


def _exit_when_parent_dies(parent_pid: int) -> None:
    """Exit the output-queue manager after its owning Pivot process dies.

    Workers use ``worker.unwind_when_stopped`` instead, which lets the running stage unwind.
    """

    def _watch_parent() -> None:
        poll = threading.Event()
        while os.getppid() == parent_pid:
            poll.wait(1)
        os._exit(0)

    worker._start_pivot_thread(  # pyright: ignore[reportPrivateUsage] - worker owns coverage bypass
        threading.Thread(target=_watch_parent, daemon=True, name="pivot-parent-watch")
    )


def _init_manager(parent_pid: int) -> None:
    """Initialize the output-queue manager process.

    A service manager's stop (systemd, GNU ``timeout``) signals the whole process group. The
    manager ignores SIGTERM, as multiprocessing already makes it ignore SIGINT, so it stays up
    until its owner shuts it down and its finalizer removes its ``pymp-*`` directory. If the
    owner dies instead, the parent-death watcher exits it.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _exit_when_parent_dies(parent_pid)


def configured_worker_count(override: int | None = None) -> int:
    """The configured worker count: the CLI override, else ``core.max_workers``.

    Negative values mean "cpu_count + value" (e.g., -2 means cpu_count - 2). The result is at
    least 1. This is the ``cpu`` resource capacity.
    """
    cpu_count = loky.cpu_count() or 1
    max_workers = override if override is not None else config.get_max_workers()
    if max_workers < 0:
        max_workers = cpu_count + max_workers
    return max(1, max_workers)


def _current_reusable_executor() -> tuple[
    loky.ProcessPoolExecutor | None, Mapping[str, object] | None
]:
    """Return loky's current reusable executor and the arguments that created it."""
    # loky's private singleton: ``_executor`` and ``_executor_kwargs`` on 3.5.6 and 3.6,
    # ``_executor_storage`` on 3.7. Check it in a new loky release before widening
    # ``loky>=3.5.6,<3.8``.
    if hasattr(loky.reusable_executor, "_executor"):
        return (
            loky.reusable_executor._executor,  # pyright: ignore[reportPrivateUsage]
            loky.reusable_executor._executor_kwargs,  # pyright: ignore[reportPrivateUsage]
        )

    storage = getattr(loky.reusable_executor, "_executor_storage", None)
    if (
        storage is None
        or not hasattr(storage, "executor")
        or not hasattr(storage, "executor_kwargs")
    ):
        version = getattr(loky, "__version__", "unknown")
        raise RuntimeError(f"Unsupported loky {version}: no reusable-executor singleton")
    return storage.executor, storage.executor_kwargs


def is_executor_usable(
    executor: loky.ProcessPoolExecutor | None,
    max_workers: int,
    *,
    current_kwargs: Mapping[str, object] | None = None,
    requested_kwargs: Mapping[str, object] | None = None,
) -> bool:
    """Whether ``executor`` can serve a pool with ``max_workers``.

    When callers provide argument mappings, the test also matches loky's ``reuse="auto"``
    predicate: an executor whose initializer, timeout or another creation argument differs is
    replaced and must be created at the requested width.
    """
    # loky internals: ``_flags`` (``shutdown``, ``broken``) and ``queue_size``. Check them in a
    # new loky release before widening ``loky>=3.5.6,<3.8``.
    return (
        executor is not None
        and not executor._flags.shutdown
        and executor._flags.broken is None
        and executor.queue_size >= max_workers
        and (requested_kwargs is None or current_kwargs == requested_kwargs)
    )


# The names of a program's own module, which another process does not import by that name:
# ``__main__``, and ``__mp_main__``, as ``multiprocessing`` names it in a process it starts.
_MAIN_MODULES: Final = frozenset({"__main__", "__mp_main__"})


def _module_holds(module_name: str, qualname: str, obj: object) -> bool:
    """Whether the module that ``sys.modules`` maps ``module_name`` to holds ``obj`` itself
    (``is``, never ``==``) under the dotted ``qualname``, each part read with ``getattr``, as the
    loading process finds it (``_load_reference``): nothing where ``sys.modules`` maps the name to
    no module, by its own type, such as None; nothing where a part is empty or a read raises. A
    program's own module (``_MAIN_MODULES``) holds what it holds: each caller decides which of
    those names it takes."""
    found: object = sys.modules.get(module_name)
    if not _of_type(found, _stdlib_types.ModuleType):
        return False
    try:
        for part in qualname.split("."):
            if not part:
                return False
            found = getattr(found, part)
    except Exception:  # noqa: BLE001 - an attribute can raise anything; it then holds nothing there
        return False
    return found is obj


def _sent_by_value(obj: type | _stdlib_types.FunctionType | typing.TypeVar) -> bool:
    """Whether ``obj``, a class, a function or a ``typing.TypeVar``, is one cloudpickle would
    pickle by value (``_should_pickle_by_reference``, and ``_typevar_reduce`` for a ``TypeVar``),
    decided through public interfaces only: its module is ``__main__``, no module holds it by its
    name, a class's or a function's qualified name or a ``TypeVar``'s ``__name__``
    (``_module_holds``: a lambda, one defined in a function or built at run time by
    ``pydantic.create_model``, or a copy unpickled by value, whose module is not imported or holds
    another object by that name), or its module is registered by value (discovery registers the
    project's modules, ``discovery._track_root_modules``). As cloudpickle does, it excludes
    ``__main__`` alone: one that ``__mp_main__`` holds, as ``multiprocessing`` names a program's
    own module in a process it starts, goes by reference. Where ``obj.__module__`` is None, its
    module is the one ``_module_holding`` finds, as cloudpickle's ``_whichmodule`` finds it.
    Unlike cloudpickle, it takes nothing that ``sys.modules`` maps a name to that is no module, and
    no part of a name whose read raises, for a module that holds ``obj``.
    This answers ``True`` for some builtin types that cloudpickle does not send by value, such as
    ``types.FunctionType`` and ``types.ModuleType``, which it sends by their names in ``types``,
    and ``NoneType``, which cloudpickle sends as ``type(None)``. For ``_reduce_bound_method``,
    nothing binds a method to ``None``, and a method bound to a function or a module loads from
    the form it gives; ``_forking_reducer_override`` leaves every builtin type to
    ``ForkingPickler`` without asking this."""
    name = obj.__name__ if _of_type(obj, typing.TypeVar) else obj.__qualname__
    # Typeshed declares ``str``, but a function made with globals that lack ``__name__`` has None.
    module_name = cast("str | None", obj.__module__)
    if module_name is None:
        # A module ``_module_holding`` names holds ``obj`` by its name.
        module_name = _module_holding(obj, name)
        if module_name is None:
            return True
    elif module_name == "__main__" or not _module_holds(module_name, name, obj):
        return True
    return loaded_source.pickled_by_value(module_name, cloudpickle.list_registry_pickle_by_value())


def _module_sent_by_value(name: str) -> bool:
    """Whether cloudpickle sends a module whose ``__name__`` is ``name`` by value
    (``_should_pickle_by_reference``), decided through public interfaces only, as
    ``_sent_by_value`` decides it for a class or a function: ``sys.modules`` holds nothing by its
    name, as for a module a stage made at run time, or it or one of its packages is registered by
    value (discovery registers the project's modules, ``discovery._track_root_modules``).
    cloudpickle looks up the name alone, so a module that is not registered, whose name
    ``sys.modules`` holds for another module, goes by reference and loads as that other module."""
    return name not in sys.modules or loaded_source.pickled_by_value(
        name, cloudpickle.list_registry_pickle_by_value()
    )


def _module_holding(obj: object, path: str) -> str | None:
    """The name of the first module in ``sys.modules``, other than a program's own
    (``_MAIN_MODULES``), a module by its own type, that holds ``obj`` by the dotted name ``path``,
    or None: the module cloudpickle's ``_whichmodule`` gives an object whose ``__module__`` is None.
    A module whose attributes raise while it is searched is skipped, as cloudpickle skips it."""
    parts = path.split(".")
    # A copy, since a module's attribute can import. Typed ``dict[str, ModuleType]``, but a
    # program can put any object in ``sys.modules``.
    modules = cast("dict[str, object]", sys.modules.copy())
    for name, module in modules.items():
        if name in _MAIN_MODULES or not _of_type(module, _stdlib_types.ModuleType):
            continue
        found: object = module
        try:
            for part in parts:
                found = getattr(found, part)
        except Exception:  # noqa: BLE001 - a module's own attributes can raise; cloudpickle skips it
            continue
        if found is obj:
            return name
    return None


def _reduce_bound_method(
    method: _stdlib_types.MethodType,
) -> tuple[typing.Callable[..., object], tuple[object, object]]:
    """Pickle by name only when the worker can reconstruct this binding before receiver state.

    loky replaces cloudpickle's bound-method reducer with ``getattr(owner, name)``. An instance
    receiver, whichever way its class is sent, must have no dictionary storage, or native
    dictionary storage with exact-string keys and no entry under the name. For a referenced
    receiver class, ``_referenced_method_binding`` proves the same function and receiver through
    Python/Cython native binding or an exact classmethod. Among candidate binding descriptors,
    only a Cython callable type's own native ``__get__`` can run; native descriptors also read
    metadata and storage. No receiver hook, custom descriptor or class-namespace key equality runs.
    The shared dictionary check and referenced binding proof require exact-string method names,
    callable type names and namespace keys before comparison.
    A native dictionary read that raises ``AttributeError`` or returns a non-dict leaves storage
    opaque and requires ``MethodType``.

    A class sent by value loads empty, and gets its attributes only after its whole dictionary
    unpickles. A base sent by value whose dictionary reaches a subclass gets the attributes that
    reach the subclass only after the worker rebuilds it (``Pickler``). So for a class sent by
    value, the first class of its MRO that defines the name must be sent by reference, and
    ``super`` must give this method: a pydantic validator held in its own schema is not available
    yet, even if ``BaseModel`` defines the same name.

    An unproved binding goes as cloudpickle's function and receiver. Proven Cython instance
    methods and classmethods keep loky's form, since pickle finds their functions only through
    the class. A Cython function behind a descriptor other than classmethod, or under a custom
    getter, can instead fail serialization in the sender. A raw Cython function bound to its own
    class also uses MethodType when native lookup leaves it unbound. The raw function behind
    ``NaT.floor`` then fails serialization.
    """
    owner = method.__self__
    owner_class: type = owner if _of_type(owner, type) else type(owner)
    name = method.__name__
    by_value = _sent_by_value(owner_class)
    if type(name) is not str:
        return _stdlib_types.MethodType, (method.__func__, owner)
    class_mro_checked = False
    if owner is not owner_class and _CLASS_DICTOFFSET(owner_class) != 0:
        # Check class-MRO keys before instance_descriptors queries "__dict__" and "__slots__".
        for cls in _CLASS_MRO(owner_class):
            if any(type(key) is not str for key in _CLASS_DICT(cls)):
                return _stdlib_types.MethodType, (method.__func__, owner)
        class_mro_checked = True
        descriptor = fingerprint.instance_descriptors(owner_class).dict_descriptor
        if descriptor is None:
            return _stdlib_types.MethodType, (method.__func__, owner)
        try:
            state: object = descriptor.__get__(owner, owner_class)
        except AttributeError:
            return _stdlib_types.MethodType, (method.__func__, owner)
        if not issubclass(type(state), dict):
            return _stdlib_types.MethodType, (method.__func__, owner)
        # Even native membership can run a colliding key's equality. Exclude such keys first,
        # and bypass any dictionary subclass's own iteration and membership methods.
        if any(type(key) is not str for key in _DICT_KEYS(state)) or _DICT_CONTAINS(state, name):
            return _stdlib_types.MethodType, (method.__func__, owner)
    if by_value:
        definer = next((cls for cls in owner_class.__mro__ if name in vars(cls)), None)
        bases = cast("object", super(owner_class, owner))
        if definer is None or _sent_by_value(definer) or getattr(bases, name, None) != method:
            return _stdlib_types.MethodType, (method.__func__, owner)
    elif not _referenced_method_binding(
        method, owner_class, name, class_mro_checked=class_mro_checked
    ):
        return _stdlib_types.MethodType, (method.__func__, owner)
    return getattr, (owner, name)


def _referenced_method_binding(
    method: _stdlib_types.MethodType,
    owner_class: type,
    name: str,
    *,
    class_mro_checked: bool,
) -> bool:
    """Whether Python/Cython native binding or an exact classmethod proves this binding."""
    owner = method.__self__
    owner_type = type(owner)
    is_class = owner is owner_class
    function = method.__func__
    native_getter = type.__getattribute__ if is_class else object.__getattribute__
    getter: object = _ABSENT
    type_entry: object = _ABSENT
    for cls in _CLASS_MRO(owner_type):
        namespace = _CLASS_DICT(cls)
        if not class_mro_checked and any(type(key) is not str for key in namespace):
            return False
        if getter is _ABSENT:
            getter = namespace.get("__getattribute__", _ABSENT)
            if getter is not _ABSENT and getter is not native_getter:
                return False
        if type_entry is _ABSENT:
            type_entry = namespace.get(name, _ABSENT)
        if getter is not _ABSENT and type_entry is not _ABSENT:
            break
    if getter is _ABSENT:
        return False

    binding_receiver: object = owner
    binding_class = owner_type
    if is_class:
        if type_entry is not _ABSENT:
            # A metaclass entry wins over the class only with both descriptor slots. Inspect its
            # type's real MRO: asking the descriptor for those attributes could run its code.
            has_get = False
            has_data = False
            for descriptor_class in _CLASS_MRO(type(type_entry)):
                descriptor_namespace = _CLASS_DICT(descriptor_class)
                if any(type(key) is not str for key in descriptor_namespace):
                    return False
                has_get = has_get or "__get__" in descriptor_namespace
                has_data = (
                    has_data
                    or "__set__" in descriptor_namespace
                    or "__delete__" in descriptor_namespace
                )
                if has_get and has_data:
                    return False

        for cls in _CLASS_MRO(owner_class):
            namespace = _CLASS_DICT(cls)
            if any(type(key) is not str for key in namespace):
                return False
            raw = namespace.get(name, _ABSENT)
            if raw is _ABSENT:
                continue
            if type(raw) is classmethod:
                return _CLASSMETHOD_FUNC(cast("object", raw)) is function
            type_entry = raw
            binding_receiver = None
            binding_class = owner_class
            break

    if type_entry is not function:
        return False
    function_type = type(function)
    if function_type is _stdlib_types.FunctionType:
        return binding_receiver is not None
    function_type_name = _CLASS_NAME(function_type)
    if type(function_type_name) is not str or function_type_name not in (
        "cython_function_or_method",
        "fused_cython_function",
    ):
        return False
    function_namespace = _CLASS_DICT(function_type)
    if any(type(key) is not str for key in function_namespace):
        return False
    native_get = function_namespace.get("__get__", _ABSENT)
    if (
        type(native_get) is not _stdlib_types.WrapperDescriptorType
        or native_get.__objclass__ is not function_type
    ):
        return False
    # Ownership rejects spoofed names, borrowed slots and subclasses before any descriptor call.
    # The arguments follow the entry's lookup location, not merely the receiver's type.
    bound: object = native_get(function, binding_receiver, binding_class)
    return (
        type(bound) is _stdlib_types.MethodType
        and _METHOD_FUNC(bound) is function
        and _METHOD_SELF(bound) is owner
    )


_JOB_REDUCERS: Final[Mapping[type, typing.Callable[[_stdlib_types.MethodType], object]]] = {
    _stdlib_types.MethodType: _reduce_bound_method,
}


# What a class runs as each subclass is created: ``type.__new__`` calls ``__init_subclass__``, and
# pydantic's metaclass calls ``__pydantic_init_subclass__``.
_SUBCLASS_HOOKS: Final = frozenset({"__init_subclass__", "__pydantic_init_subclass__"})

# The state cloudpickle sets on a class it sends by value: its dictionary and its slot state.
type _ClassState = tuple[dict[str, object], object]

# A state setter of cloudpickle's: it sets a class's state on the class.
type _SetState = typing.Callable[[type, _ClassState], object]

# The reduce value cloudpickle's pickler gives a class it sends by value (its private
# ``_dynamic_class_reduce``): ``(make, args, state, None, None, set_state)``, where ``make(*args)``
# builds the class and ``args`` ends with the class's tracker id and one more value.
type _ClassReduce = tuple[
    typing.Callable[..., type], tuple[object, ...], _ClassState, None, None, _SetState
]

# The state cloudpickle sets on a function it sends by value: its ``__dict__`` and its slot state,
# which holds, under ``__globals__``, the globals the function reads.
type _FunctionState = tuple[dict[str, object], dict[str, object]]

# The reduce value cloudpickle's pickler gives a function it sends by value (its private
# ``_dynamic_function_reduce``), as far as ``Pickler`` and ``_JobPickler`` read it:
# ``(_make_function, (code, base_globals, name, argdefs, closure), state, None, None,
# _function_setstate)``, where ``base_globals`` holds the module attributes cloudpickle puts in
# the function's new namespace.
type _FunctionReduce = tuple[
    object, tuple[object, dict[str, object], object, object, object], object, object, object, object
]

# The cloudpickle releases whose internals this module reads; ``packages/pivot/pyproject.toml``
# caps cloudpickle to the same range.
_SUPPORTED_CLOUDPICKLE: Final = "cloudpickle>=3.0,<3.2"

# cloudpickle's internals this module reads, each without a fallback, so a release without one is
# refused here, at import, with the range Pivot supports: its record of the classes it sends by
# value that this process holds, by tracker id (``_DYNAMIC_CLASS_TRACKER_BY_ID``), without which
# the worker would load registries of empty classes silently, the builder and the state setter
# its reduce of a function names (``_make_function``, ``_function_setstate``), which ``Pickler``
# checks for before it loads a function on its module's dictionary or into its module version's
# namespace, its reduce of a module (``_module_reduce``), which ``Pickler`` keeps for a module it
# sends by reference and ``_JobPickler``'s dispatch table for a module that has no module version
# (``_reduce_module``), and the names of the globals a code object reads
# (``_extract_code_globals``). ``_globals_sent`` keeps those names first and adds class-body and
# class-annotation reads, except the module attributes ``_BASE_GLOBAL_NAMES`` already carries in
# cloudpickle's ``base_globals``.
# ``_Bindings.add_module`` takes these reads for each function of a module sent whole before any
# attribute pickles, and ``_Bindings.add_class`` for each function a class sent by value carries
# before any entry of its dictionary pickles. ``Pickler.dump`` defers the first own-reduction
# failure that is not yet a direct read and continues the same, already-failed dump to find later
# reads. It never replays a pickle or a failed reducer to diagnose that failure.
try:
    _TRACKED_CLASSES: Final[Mapping[str, type]] = cloudpickle_module._DYNAMIC_CLASS_TRACKER_BY_ID  # pyright: ignore[reportPrivateUsage] - cloudpickle keeps no public class tracker
    _MAKE_FUNCTION: Final = cloudpickle_module._make_function  # pyright: ignore[reportPrivateUsage] - cloudpickle's reduce of a function names it
    _FUNCTION_SETSTATE: Final = cloudpickle_module._function_setstate  # pyright: ignore[reportPrivateUsage] - cloudpickle's reduce of a function names it
    _MODULE_REDUCE: Final = cloudpickle_module._module_reduce  # pyright: ignore[reportPrivateUsage] - cloudpickle's dispatch table names it for a module
    _CODE_GLOBALS: Final = cloudpickle_module._extract_code_globals  # pyright: ignore[reportPrivateUsage] - the globals cloudpickle sends with a function by value
except AttributeError as error:
    raise ImportError(
        f"Pivot supports {_SUPPORTED_CLOUDPICKLE}, and cloudpickle {cloudpickle.__version__} is "
        + f"installed: it has no {error.name}, which Pivot's executor reads. "
        + "Install a supported cloudpickle."
    ) from error


# cloudpickle's private ``Pickler._function_getnewargs`` puts these module attributes in
# ``base_globals``, so adding them again for a class body's prologue would change every pickle.
_BASE_GLOBAL_NAMES: Final = frozenset({"__package__", "__name__", "__path__", "__file__"})

# Each class-scope read of a code object, in code order (``_class_scope_reads``): its name, whether
# the class statement can leave it to the module, and its triggers, the names of the ``LOAD_NAME``
# instructions that leave it to the module only where the ``builtins`` module lacks their names.
# Such a load raises ``NameError`` and ends the class statement, after which the stage can force a
# lazy scope that escaped, against the namespace as the raise left it. As cloudpickle caches
# ``_extract_code_globals``, keep facts of the code only: never a function's changing values, nor
# the names the ``builtins`` module holds, which ``_globals_sent`` reads at each pickle.
type _ClassScopeReads = tuple[tuple[str, bool, frozenset[str]], ...]
# The same facts by name while they are collected, in the order of each name's first read.
type _ClassScopeNames = dict[str, tuple[bool, frozenset[str]]]
_CLASS_SCOPE_READS: Final = weakref.WeakKeyDictionary[_stdlib_types.CodeType, _ClassScopeReads]()
_CLASS_SCOPE_RETURNS: Final = frozenset({dis.opmap["RETURN_VALUE"], dis.opmap["RETURN_CONST"]})
_CLASS_SCOPE_TERMINALS: Final = _CLASS_SCOPE_RETURNS | {
    dis.opmap["RAISE_VARARGS"],
    dis.opmap["RERAISE"],
}
_CLASS_SCOPE_UNCONDITIONAL_JUMPS: Final = frozenset(
    dis.opmap[name] for name in ("JUMP_FORWARD", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT")
)
# These instructions cannot force a lazy class annotation to read its class dictionary: none calls
# a method of a value. ``BUILD_CONST_KEY_MAP`` hashes only the compiler's tuple of constant keys,
# and ``UNARY_NOT`` negates the bool that ``TO_BOOL`` made. ``BUILD_MAP``, ``BUILD_SET``,
# ``TO_BOOL``, ``CONTAINS_OP``, comparisons, ``FOR_ITER`` and ``FORMAT_*`` call one,
# ``LIST_EXTEND`` iterates its operand and ``STORE_SUBSCR`` compares its key with the keys of a
# dict (``_class_scope_quiet``).
_CLASS_SCOPE_QUIET_OPS: Final = frozenset(
    dis.opmap[name]
    for name in (
        "NOP",
        "RESUME",
        "EXTENDED_ARG",
        "LOAD_CONST",
        "RETURN_CONST",
        "RETURN_VALUE",
        "LOAD_FAST",
        "LOAD_FAST_CHECK",
        "LOAD_FAST_AND_CLEAR",
        "STORE_FAST",
        "LOAD_DEREF",
        "STORE_DEREF",
        "LOAD_CLOSURE",
        "MAKE_CELL",
        "COPY_FREE_VARS",
        "LOAD_LOCALS",
        "PUSH_NULL",
        "POP_TOP",
        "COPY",
        "SWAP",
        "MAKE_FUNCTION",
        "SET_FUNCTION_ATTRIBUTE",
        "BUILD_TUPLE",
        "JUMP_FORWARD",
        "JUMP_BACKWARD",
        "JUMP_BACKWARD_NO_INTERRUPT",
        "POP_JUMP_IF_TRUE",
        "POP_JUMP_IF_FALSE",
        "POP_JUMP_IF_NONE",
        "POP_JUMP_IF_NOT_NONE",
        "BUILD_LIST",
        "BUILD_CONST_KEY_MAP",
        "BUILD_STRING",
        "BUILD_SLICE",
        "LIST_APPEND",
        "IS_OP",
        "UNARY_NOT",
        "END_FOR",
        "STORE_FAST_LOAD_FAST",
        "LOAD_FAST_LOAD_FAST",
        "STORE_FAST_STORE_FAST",
    )
)
# The item operations of a class namespace. On the exact dict that ``type.__prepare__`` gives a
# class statement with no bases and no keywords they run no code, but CPython 3.13 calls the
# ``__getitem__``, ``__setitem__`` or ``__delitem__`` of a dict subclass or another mapping for
# each, and any other class statement can take such a namespace from a metaclass ``__prepare__``.
_CLASS_NAMESPACE_OPS: Final = frozenset(
    dis.opmap[name]
    for name in (
        "LOAD_NAME",
        "STORE_NAME",
        "DELETE_NAME",
        "SETUP_ANNOTATIONS",
        "LOAD_FROM_DICT_OR_DEREF",
    )
)
_CLASS_SCOPE_QUIET_INTRINSICS: Final = frozenset(
    {
        "INTRINSIC_TYPEVAR",
        "INTRINSIC_PARAMSPEC",
        "INTRINSIC_TYPEVARTUPLE",
        "INTRINSIC_TYPEALIAS",
        "INTRINSIC_TYPEVAR_WITH_BOUND",
        "INTRINSIC_TYPEVAR_WITH_CONSTRAINTS",
        "INTRINSIC_SET_TYPEPARAM_DEFAULT",
        "INTRINSIC_SET_FUNCTION_TYPE_PARAMS",
    }
)
# The rest of a bare generic class's build call after its one base is made: the compiler's
# ``.generic_base`` is stored and loaded by one ``STORE_FAST_LOAD_FAST``, or by ``STORE_FAST``
# and ``LOAD_FAST`` where the local's index is 16 or more, past that instruction's 4-bit fields.
_GENERIC_BASE_CALLS: Final = (
    (("STORE_FAST_LOAD_FAST", (".generic_base", ".generic_base")), ("CALL", 3)),
    (("STORE_FAST", ".generic_base"), ("LOAD_FAST", ".generic_base"), ("CALL", 3)),
)

# An edge's flag selects the state before its source instruction, for an exception handler.
type _ClassScopeSuccessors = list[list[tuple[int, bool]]]
type _ClassScopeStates = tuple[list[dis.Instruction], _ClassScopeSuccessors, list[frozenset[str]]]
# A point where other code can force a lazy annotation scope (``_class_annotation_points``): the
# names definitely bound there, and the name of a ``LOAD_NAME`` that is a point only where the
# ``builtins`` module lacks that name, or None for a point that always is one.
type _ClassScopePoint = tuple[frozenset[str], str | None]


def _globals_sent(func: _stdlib_types.FunctionType) -> dict[str, object]:
    """The globals sent with ``func`` by value: cloudpickle's first, then each class-scope read
    that the class statement can leave to the module, and each class-scope read of a name that the
    ``builtins`` module holds now, whatever the class binds, so a class binding that other code
    removes reads the module's value, never the builtin. A read also falls back where the
    ``builtins`` module lacks one of its triggers now: that ``LOAD_NAME`` can then raise and end
    the class statement while the read's name is unbound, whatever the function's globals hold
    now, since the stage's own code can delete such a global before the statement runs."""
    namespace = func.__globals__
    sent = {name: namespace[name] for name in _CODE_GLOBALS(func.__code__) if name in namespace}
    builtin = _MODULE_DICT(builtins)
    for name, falls_back, triggers in _class_scope_reads(func.__code__):
        if (
            (falls_back or name in builtin or any(trigger not in builtin for trigger in triggers))
            and name not in sent
            and name not in _BASE_GLOBAL_NAMES
            and name in namespace
        ):
            sent[name] = namespace[name]
    return sent


def _class_scope_reads(code: _stdlib_types.CodeType) -> _ClassScopeReads:
    """Ordered reads of nested class bodies and their annotation scopes, each with whether the
    class statement can leave it to the module and its triggers, from code only."""
    cached = _CLASS_SCOPE_READS.get(code)
    if cached is not None:
        return cached
    names = dict[str, tuple[bool, frozenset[str]]]()
    # A function's own code has no build call to read, so a class body as its code is not plain.
    _collect_class_scope_reads(code, (), names)
    result = tuple((name, falls_back, triggers) for name, (falls_back, triggers) in names.items())
    _CLASS_SCOPE_READS[code] = result
    return result


def _collect_class_scope_reads(
    code: _stdlib_types.CodeType, enclosing: Sequence[dis.Instruction], names: _ClassScopeNames
) -> None:
    """Keep class-scope reads in code order, walking ordinary nested code independently. A class
    body takes the shape of its class statement from ``enclosing``, the code that builds it. Only a
    class body and its annotation scopes read their class namespace, so CPython 3.13 emits the
    reads kept, ``LOAD_NAME`` and ``LOAD_FROM_DICT_OR_GLOBALS``, in no other code."""
    if not code.co_flags & inspect.CO_OPTIMIZED:
        _class_body_global_reads(code, _plain_class_statement(enclosing, code), names)
        return
    children = [child for child in code.co_consts if isinstance(child, _stdlib_types.CodeType)]
    # Only a class body reads the code that builds it, so most functions carried by a whole module
    # are never disassembled.
    instructions: Sequence[dis.Instruction] = ()
    if any(not child.co_flags & inspect.CO_OPTIMIZED for child in children):
        instructions = list(dis.get_instructions(code))
    for child in children:
        _collect_class_scope_reads(child, instructions, names)


def _keep_class_scope_read(
    names: _ClassScopeNames, name: str, falls_back: bool, triggers: frozenset[str]
) -> None:
    """Keep a read at its name's first place; a name any of whose reads can fall back does, and
    it keeps the triggers of all its reads."""
    kept_falls_back, kept_triggers = names.get(name, (False, frozenset[str]()))
    names[name] = (kept_falls_back or falls_back, kept_triggers | triggers)


def _plain_class_statement(
    enclosing: Sequence[dis.Instruction], body: _stdlib_types.CodeType
) -> bool:
    """Whether ``enclosing`` builds class body ``body`` only as ``__build_class__(body, name)``: a
    class statement with no bases, keywords, ``*`` or ``**`` arguments, whose namespace is the
    exact dict of ``type.__prepare__``. A bare generic class is such a statement too: its only base
    is the compiler's ``.generic_base``, a ``typing.Generic[...]`` whose metaclass is ``type``,
    while a generic class with another base or a keyword is not. Any other build call, or one not
    found, can take a metaclass's namespace. Reads code only, never the bases or the metaclass,
    which the statement computes when it runs."""
    sites = [
        index
        for index, instruction in enumerate(enclosing)
        if instruction.opname == "LOAD_CONST" and instruction.argval is body
    ]
    return bool(sites) and all(_plain_build_call(enclosing, index) for index in sites)


def _plain_build_call(instructions: Sequence[dis.Instruction], start: int) -> bool:
    """Whether CPython 3.13's build call of a class statement with no bases and no keywords follows
    the class body's code constant at ``start``: ``MAKE_FUNCTION``, a ``SET_FUNCTION_ATTRIBUTE``
    for each attribute such as its closure, the name's ``LOAD_CONST`` and ``CALL 2``. A bare
    generic class loads ``.type_params`` with ``LOAD_DEREF`` or ``LOAD_FAST``, or with
    ``LOAD_DEREF __classdict__`` then ``LOAD_FROM_DICT_OR_DEREF .type_params`` when its generic
    scope can see an enclosing class. Its build call subscripts ``typing.Generic`` with those
    parameters (``INTRINSIC_SUBSCRIPT_GENERIC``) and passes that ``.generic_base`` as its only base
    with ``CALL 3``: its metaclass is ``type``. A generic class with another base or a keyword
    passes more arguments, so it is not plain."""
    following = (
        instructions[index]
        for index in range(start + 1, len(instructions))
        if instructions[index].opname != "EXTENDED_ARG"
    )
    step = next(following, None)
    if step is None or step.opname != "MAKE_FUNCTION":
        return False
    step = next(following, None)
    while step is not None and step.opname == "SET_FUNCTION_ATTRIBUTE":
        step = next(following, None)
    if step is None or step.opname != "LOAD_CONST" or not isinstance(step.argval, str):
        return False
    step = next(following, None)
    if step is not None and step.opname == "CALL":
        return step.arg == 2
    # Dotted names are the compiler's own, so neither load form can match a user base or keyword:
    # LOAD_DEREF/LOAD_FAST of .type_params, or LOAD_DEREF __classdict__ then
    # LOAD_FROM_DICT_OR_DEREF of .type_params when the generic scope can see an enclosing class.
    if step is not None and step.opname == "LOAD_DEREF" and step.argval == "__classdict__":
        step = next(following, None)
        if step is None or step.opname != "LOAD_FROM_DICT_OR_DEREF":
            return False
    elif step is None or step.opname not in ("LOAD_DEREF", "LOAD_FAST"):
        return False
    if step.argval != ".type_params":
        return False
    step = next(following, None)
    if (
        step is None
        or step.opname != "CALL_INTRINSIC_1"
        or step.argrepr != "INTRINSIC_SUBSCRIPT_GENERIC"
    ):
        return False
    rest = tuple((each.opname, each.argval) for each in itertools.islice(following, 3))
    return any(rest[: len(tail)] == tail for tail in _GENERIC_BASE_CALLS)


def _class_body_states(code: _stdlib_types.CodeType) -> _ClassScopeStates:
    """The class body's control flow and definitely bound names before each instruction. An
    exception handler is entered with the names bound before each instruction of its protected
    range, so it keeps only what every instruction there that can raise has bound: neither an
    empty entry state nor the protected block's final state."""
    instructions = list(dis.get_instructions(code))
    offsets = {instruction.offset: index for index, instruction in enumerate(instructions)}
    successors = [list[tuple[int, bool]]() for _ in instructions]
    for index, instruction in enumerate(instructions):
        if (
            instruction.opcode not in _CLASS_SCOPE_TERMINALS
            and instruction.opcode not in _CLASS_SCOPE_UNCONDITIONAL_JUMPS
            and index + 1 < len(instructions)
        ):
            successors[index].append((index + 1, False))
        if instruction.opcode in dis.hasjump:
            successors[index].append((offsets[instruction.jump_target], False))
    entries = cast(
        "list[tuple[int, int, int, int, bool]]",
        dis.Bytecode(code).exception_entries,  # pyright: ignore[reportAttributeAccessIssue] - typeshed omits the parsed exception table
    )
    for start, end, target, _, _ in entries:
        handler = offsets[target]
        for index, instruction in enumerate(instructions):
            if start <= instruction.offset < end:
                # A failing STORE_NAME must not promise its new binding to the handler.
                successors[index].append((handler, True))
    incoming: list[frozenset[str] | None] = [None] * len(instructions)
    incoming[0] = frozenset()
    work = [0]
    while work:
        index = work.pop()
        before = cast("frozenset[str]", incoming[index])
        instruction = instructions[index]
        after = before
        if instruction.opname == "STORE_NAME":
            after = before | {cast("str", instruction.argval)}
        elif instruction.opname == "SETUP_ANNOTATIONS":
            # It leaves ``__annotations__`` bound in any namespace, so a later load of it, as each
            # annotated attribute's store makes, cannot raise and end the class statement.
            after = before | {"__annotations__"}
        elif instruction.opname == "DELETE_NAME":
            after = before - {cast("str", instruction.argval)}
        for target, takes_before in successors[index]:
            carried = before if takes_before else after
            previous = incoming[target]
            joined = carried if previous is None else previous & carried
            if joined != previous:
                incoming[target] = joined
                work.append(target)
    return (
        instructions,
        successors,
        [frozenset() if bound is None else bound for bound in incoming],
    )


def _class_scope_quiet(
    instructions: Sequence[dis.Instruction], index: int, plain: bool, compiler_annotations: bool
) -> bool:
    """Whether the instruction at ``index`` cannot run code that evaluates a lazy annotation scope:
    a namespace item operation runs none only in a class statement with no bases and no keywords
    (``plain``). ``LIST_EXTEND`` runs none only on the constant tuple with which the compiler
    builds a list display: it iterates any other operand, whose iterator can be user code. The
    ``STORE_SUBSCR`` that stores an annotated attribute into the class body's own
    ``__annotations__`` runs none only while no other code reaches that dict
    (``compiler_annotations``, ``_compiler_owned_annotations``): its constant string key then
    meets only the compiler's string keys, whose comparison runs no user code."""
    instruction = instructions[index]
    if instruction.opcode in _CLASS_NAMESPACE_OPS:
        return plain
    if instruction.opcode in _CLASS_SCOPE_QUIET_OPS:
        return True
    if instruction.opname == "LIST_EXTEND":
        # A jump to it, as from one branch of a conditional expression, brings another operand.
        previous = instructions[index - 1] if index else None
        return (
            previous is not None
            and not instruction.is_jump_target
            and previous.opname == "LOAD_CONST"
            and isinstance(previous.argval, tuple)
        )
    if instruction.opname == "STORE_SUBSCR":
        # As for ``LIST_EXTEND``, a jump to the store or to its key brings another dict or key.
        if not compiler_annotations or index < 2 or instruction.is_jump_target:
            return False
        owner, key = instructions[index - 2], instructions[index - 1]
        return (
            owner.opname == "LOAD_NAME"
            and owner.argval == "__annotations__"
            and key.opname == "LOAD_CONST"
            and isinstance(key.argval, str)
            and not key.is_jump_target
        )
    return (
        instruction.opname in ("CALL_INTRINSIC_1", "CALL_INTRINSIC_2")
        and instruction.argrepr in _CLASS_SCOPE_QUIET_INTRINSICS
    )


def _compiler_owned_annotations(
    code: _stdlib_types.CodeType, instructions: Sequence[dis.Instruction]
) -> bool:
    """Whether only the compiler's annotated-attribute stores reach the ``__annotations__`` dict
    that ``SETUP_ANNOTATIONS`` makes for class body ``code``, whose ``instructions`` these are.
    Three conditions make it so: the body never binds or deletes that name; it loads it only as
    ``LOAD_NAME`` followed by a constant string key and ``STORE_SUBSCR``, an annotated attribute's
    store; and no annotation scope of the body names it, nor does any scope of the body read
    ``__classdict__`` other than as the compiler does (``_compiler_owned_classdict``). Any other
    route to the dict, the class namespace that ``__classdict__`` holds included, can put a key
    there whose comparison runs user code when a later annotation store meets it, and that code
    can force a lazy scope."""
    if not any(instruction.opname == "SETUP_ANNOTATIONS" for instruction in instructions):
        return False
    for index, instruction in enumerate(instructions):
        if (
            instruction.opcode not in _CLASS_NAMESPACE_OPS
            or instruction.argval != "__annotations__"
        ):
            continue
        following = instructions[index + 1 : index + 3]
        if (
            instruction.opname != "LOAD_NAME"
            or [each.opname for each in following] != ["LOAD_CONST", "STORE_SUBSCR"]
            or not isinstance(following[0].argval, str)
        ):
            return False
    scopes = [child for child in code.co_consts if isinstance(child, _stdlib_types.CodeType)]
    while scopes:
        scope = scopes.pop()
        if not _class_annotation_scope(scope):
            continue
        if "__annotations__" in scope.co_names or "__annotations__" in scope.co_freevars:
            return False
        scopes.extend(
            child for child in scope.co_consts if isinstance(child, _stdlib_types.CodeType)
        )
    return _compiler_owned_classdict(code, instructions)


def _compiler_owned_classdict(
    code: _stdlib_types.CodeType, instructions: Sequence[dis.Instruction]
) -> bool:
    """Whether class body ``code``, whose ``instructions`` these are, and every scope under it at
    any depth (annotation scopes, functions, nested class bodies) use ``__classdict__`` only as the
    compiler does. ``LOAD_FAST`` or ``LOAD_CLOSURE`` of its cell builds a closure or stores
    ``__classdictcell__``; ``MAKE_CELL``, and ``LOAD_LOCALS`` then ``STORE_DEREF``, set a class
    body's cell up; ``LOAD_DEREF`` immediately followed by ``LOAD_FROM_DICT_OR_GLOBALS`` or
    ``LOAD_FROM_DICT_OR_DEREF`` is an annotation scope's lookup of one name in the class namespace,
    which hands no code the namespace unless that name is ``__classdict__`` or
    ``__annotations__``. Any other use, such as an alias ``type B = __classdict__``, a method that
    returns it or a nested class body that names it, hands user code the class namespace."""
    if not _compiler_classdict_scope(instructions):
        return False
    scopes = [child for child in code.co_consts if isinstance(child, _stdlib_types.CodeType)]
    while scopes:
        scope = scopes.pop()
        scopes.extend(
            child for child in scope.co_consts if isinstance(child, _stdlib_types.CodeType)
        )
        # An instruction that names ``__classdict__`` takes the name from one of these tuples.
        named = (*scope.co_names, *scope.co_varnames, *scope.co_cellvars, *scope.co_freevars)
        if "__classdict__" in named and not _compiler_classdict_scope(
            list(dis.get_instructions(scope))
        ):
            return False
    return True


def _compiler_classdict_scope(instructions: Sequence[dis.Instruction]) -> bool:
    """Whether each of one scope's ``instructions`` that names ``__classdict__`` is a use of the
    compiler's (``_compiler_owned_classdict``)."""
    steps = [each for each in instructions if each.opname != "EXTENDED_ARG"]
    for index, step in enumerate(steps):
        argval = cast("object", step.argval)
        # A superinstruction such as ``LOAD_FAST_LOAD_FAST`` names a tuple of locals.
        names = cast("tuple[object, ...]", argval) if isinstance(argval, tuple) else (argval,)
        if step.opcode in dis.hasconst or "__classdict__" not in names:
            continue
        if step.opname in ("LOAD_FAST", "LOAD_CLOSURE", "MAKE_CELL"):
            continue
        if step.opname == "STORE_DEREF" and index and steps[index - 1].opname == "LOAD_LOCALS":
            continue
        lookup = steps[index + 1] if index + 1 < len(steps) else None
        if (
            step.opname != "LOAD_DEREF"
            or lookup is None
            or lookup.opname not in ("LOAD_FROM_DICT_OR_GLOBALS", "LOAD_FROM_DICT_OR_DEREF")
            or lookup.argval in ("__classdict__", "__annotations__")
        ):
            return False
    return True


def _class_annotation_scope(code: _stdlib_types.CodeType) -> bool:
    """Whether ``code`` is an annotation scope that can read its enclosing class dictionary."""
    return bool(code.co_flags & inspect.CO_OPTIMIZED) and "__classdict__" in code.co_freevars


def _class_annotation_points(
    flow: _ClassScopeStates, starts: Sequence[int], plain: bool, compiler_annotations: bool
) -> list[_ClassScopePoint]:
    """Bound names before every reachable instruction that can run other code, each namespace
    item operation of a class statement that is not ``plain`` included, and at class completion.
    An instruction that raises ``NameError`` can end the class statement, after which the stage
    can force a lazy scope that escaped, against the namespace as the raise left it. Such a
    namespace item operation of a ``plain`` statement is a point too: a ``DELETE_NAME`` of a name
    not definitely bound, and a ``LOAD_NAME`` of one where the ``builtins`` module lacks that name
    when the stage is pickled, so that point carries the name for ``_globals_sent`` to judge."""
    instructions, successors, incoming = flow
    seen = set(starts)
    work = list(starts)
    points = list[_ClassScopePoint]()
    while work:
        index = work.pop()
        instruction = instructions[index]
        bound = incoming[index]
        if instruction.opcode in _CLASS_SCOPE_RETURNS or not _class_scope_quiet(
            instructions, index, plain, compiler_annotations
        ):
            points.append((bound, None))
        elif instruction.opname in ("DELETE_NAME", "LOAD_NAME") and instruction.argval not in bound:
            # The deletion always raises; the load raises only where no builtin has the name.
            trigger = cast("str", instruction.argval) if instruction.opname == "LOAD_NAME" else None
            points.append((bound, trigger))
        for target, _ in successors[index]:
            if target not in seen:
                seen.add(target)
                work.append(target)
    return points


def _class_body_global_reads(
    code: _stdlib_types.CodeType, plain: bool, names: _ClassScopeNames
) -> None:
    """Keep each class read, falling back to the module where the body has not definitely bound
    it, and judge annotation reads where their code may run. The body's own bindings are the
    proof also where a namespace that is not ``plain`` runs code: what that code does to the
    namespace is not followed. Whether only the compiler's annotation stores reach the body's
    ``__annotations__`` is a fact of the whole body, found once."""
    flow = _class_body_states(code)
    instructions, successors, incoming = flow
    compiler_annotations = plain and _compiler_owned_annotations(code, instructions)
    for index, instruction in enumerate(instructions):
        if instruction.opname == "LOAD_NAME":
            name = cast("str", instruction.argval)
            _keep_class_scope_read(names, name, name not in incoming[index], frozenset[str]())
    for index, instruction in enumerate(instructions):
        if instruction.opname != "LOAD_CONST" or not isinstance(
            instruction.argval, _stdlib_types.CodeType
        ):
            continue
        child = instruction.argval
        if not _class_annotation_scope(child):
            _collect_class_scope_reads(child, instructions, names)
            continue
        if not child.co_name.startswith("<generic parameters of "):
            points = _class_annotation_points(flow, [index], plain, compiler_annotations)
            _lazy_class_annotation_reads(child, points, names)
            continue
        # CPython calls a generic-parameter scope immediately after making its function.
        call = next(
            (
                following
                for following in range(index + 1, len(instructions))
                if instructions[following].opname == "CALL"
            ),
            None,
        )
        if call is None:
            points = _class_annotation_points(flow, [index], plain, compiler_annotations)
            _lazy_class_annotation_reads(child, points, names)
            continue
        later = _class_annotation_points(
            flow, [target for target, _ in successors[call]], plain, compiler_annotations
        )
        _eager_class_annotation_reads(child, incoming[call], later, plain, names)


def _judge_class_annotation_reads(
    code: _stdlib_types.CodeType, points: list[_ClassScopePoint], names: _ClassScopeNames
) -> None:
    """Keep each read of an annotation scope, falling back to the module unless every possible
    evaluation point binds the name; a point that is one only where the ``builtins`` module lacks
    its ``LOAD_NAME``'s name and does not bind the read's name gives the read that trigger."""
    # No evaluation point means the lazy scope cannot read the name.
    if not points:
        return
    for instruction in dis.get_instructions(code):
        if instruction.opname == "LOAD_FROM_DICT_OR_GLOBALS":
            name = cast("str", instruction.argval)
            falls_back = any(name not in bound for bound, trigger in points if trigger is None)
            triggers = frozenset(
                trigger for bound, trigger in points if trigger is not None and name not in bound
            )
            _keep_class_scope_read(names, name, falls_back, triggers)


def _eager_class_annotation_reads(
    scope: _stdlib_types.CodeType,
    here: frozenset[str],
    later: list[_ClassScopePoint],
    plain: bool,
    names: _ClassScopeNames,
) -> None:
    """Read generic parameters at their call, with lazy children also able to run later. The
    scope reads its class's namespace, so ``plain`` is the class statement's; it is no class body,
    so no store of it is an annotated attribute's."""
    _judge_class_annotation_reads(scope, [(here, None)], names)
    instructions = list(dis.get_instructions(scope))
    for index, instruction in enumerate(instructions):
        if instruction.opname != "LOAD_CONST" or not isinstance(
            instruction.argval, _stdlib_types.CodeType
        ):
            continue
        child = instruction.argval
        if not _class_annotation_scope(child):
            _collect_class_scope_reads(child, instructions, names)
            continue
        runs_code = any(
            not _class_scope_quiet(instructions, following, plain, False)
            for following in range(index + 1, len(instructions))
        )
        points = [*later, (here, None)] if runs_code else later
        _lazy_class_annotation_reads(child, points, names)


def _lazy_class_annotation_reads(
    scope: _stdlib_types.CodeType, points: list[_ClassScopePoint], names: _ClassScopeNames
) -> None:
    """Read lazy scopes against the class statement, not later changes to the resulting class."""
    _judge_class_annotation_reads(scope, points, names)
    for child in scope.co_consts:
        if not isinstance(child, _stdlib_types.CodeType):
            continue
        if _class_annotation_scope(child):
            _lazy_class_annotation_reads(child, points, names)
        else:
            # A lazy scope is an expression, which holds no class statement and so no build call.
            _collect_class_scope_reads(child, (), names)


class Pickler(cloudpickle.Pickler):
    """loky's pickler for each call and its result (``_get_executor`` names this module to
    ``loky.set_loky_pickler``): cloudpickle's, except for a function, a module and a class
    cloudpickle sends by value, and for what is none of these by its own type.

    A function and a module that cloudpickle sends by value load on one dictionary where the
    sender holds them on one: for each sender dictionary that one pickle reaches, as a function's
    globals or as a module's ``__dict__``, the load makes one module (``_MadeModuleRecord``), whose
    dictionary each such function's globals are (``_dynamic_function_reduce``) and as which each
    such module loads (``_module_object_reduce``), whichever of them the pickle reaches first. So
    in a worker a value that a stage sets on a module copy is the one that module's functions
    read, and a global that one of them sets is the one the module copy holds. Each pickle makes
    modules of its own, so what one job sets reaches no other job's load, and a function sent
    without its module still carries only the globals its code reads, as cloudpickle sends them.
    A function or a module cloudpickle sends by reference goes as cloudpickle sends it.

    The worker builds a class sent by value only where it does not hold it yet
    (``_make_class_once``), and sets its state in two steps where its dictionary reaches a
    subclass sent by value or through a registered metaclass reducer
    (``_class_state_in_two_steps``).

    It sorts what it pickles by its own type, never by the ``__class__`` it reports, as a
    ``wrapt`` wrapper reports the class of the function it wraps. It takes an exact module itself
    (``_module_object_reduce``) and a class through ``_cloudpickle_class_reduce``, which keeps
    the reads of the functions a class sent by value carries before its dictionary pickles, and
    sends every other object by ``_reduce_other_object``: a function and a module of a subclass of
    ``ModuleType`` as cloudpickle does, and any other object by reference where its module holds
    it under the qualified name it advertises as the same object, else with its own reduction:
    the dispatch table's entry, else ``__reduce_ex__``, else ``__reduce__`` where the former is
    absent. It runs every check the C pickler makes of that reduction, and every read of the
    object's or the constructor's metadata those checks make, once (``_prepared_reduction``),
    then hands the C pickler a form that loads as pickle loads the reduction and needs no such
    read again. ``exceptions.UnsendableValueError`` refuses an object that advertises such a
    name, or that code sent by value reads directly (``_refuses_unsendable_reads``), whose
    reduction or its checks fail, naming its binding (``_Bindings``). A failure not yet read
    directly is retained while that same, already-failed serialization continues with
    placeholders to find later direct reads. At dump exit that exact object's error is raised,
    contextual only if traversal completed and found a direct read; otherwise a ``RecursionError``
    keeps cloudpickle's ``PicklingError`` wrapper. No pickle is replayed for diagnosis.

    ``_queue_table`` is a joblib queue's sending table, set only where ``_JobPickler`` pickles for
    that send: its reducers then win over Pivot's and cloudpickle's, in the class-state probe too
    (``_SubclassProbe``), and before an object's importable-identity reference. It is None for
    every other pickle, so the coordinator and standard-library pools keep their precedence."""

    # Whether the refusal, ``exceptions.UnsendableValueError``, reaches a value that a function this
    # pickler sends by value reads directly, whatever its type (``_Bindings``): the stage's code,
    # which the coordinator sends. A module's trial pickle (``_ModuleTrialPickler``) and a stage's
    # pool (``_JobPickler``) keep pickle's own error for such a value.
    _refuses_unsendable_reads: ClassVar[bool] = True

    _made_modules: dict[int, _MadeModuleRecord]
    _bindings: _Bindings
    _queue_table: _DispatchTable | None = None

    def __init__(
        self,
        file: SupportsWrite[bytes],
        protocol: int | None = None,
        buffer_callback: typing.Callable[[pickle.PickleBuffer], object] | None = None,
    ) -> None:
        # Interpret once as C does, before cloudpickle's ``int`` can use an override instead.
        if protocol is not None:
            protocol = operator.index(protocol)
        super().__init__(file, protocol, buffer_callback)
        # cloudpickle retains negative aliases in ``proto`` after its C base selects the highest.
        if self.proto < 0:
            self.proto: int = pickle.HIGHEST_PROTOCOL
        # The module made at load for each sender dictionary this pickler has reached, by the
        # dictionary's id, beside the dictionary, which keeps that id from going to another
        # dictionary while the pickler lasts, as cloudpickle keys the namespace it makes for a
        # function's globals.
        self._made_modules = dict[int, _MadeModuleRecord]()
        self._bindings = _Bindings(self._refuses_unsendable_reads)

    @override
    def dump(self, obj: object) -> None:
        """Record one refusal, finishing an already-failed dump to discover later direct reads.

        Only a failure of an object's own reduction or of its checks can start continuation with
        placeholders. A failure while pickle saves what a reduction holds keeps its own error. If
        traversal cannot finish, retain the first error, with cloudpickle's ``PicklingError``
        wrapper for a ``RecursionError``. A stage task with no retained failure refuses excessive
        recursion without echoing its values. Never start another serialization.

        The supported loky range depends on ``_CallItem.fn`` retaining the submitted callable.
        """
        receiver: StageCall | None = None
        if type(obj) is loky.process_executor._CallItem and type(obj.fn) is StageCall:  # pyright: ignore[reportPrivateUsage] - loky's feeder keeps the submitted callable here
            receiver = cast("StageCall", obj.fn)
        try:
            completed = False
            try:
                if receiver is None:
                    super().dump(obj)
                else:
                    try:
                        with gc_guard.pause_gc():
                            super().dump(obj)
                    except exceptions.UnsendableValueError:
                        raise
                    except (RecursionError, pickle.PicklingError) as error:
                        if _of_type(error, RecursionError) or _of_type(
                            error.__cause__, RecursionError
                        ):
                            raise exceptions.UnsendableValueError(
                                "Pivot cannot send a value the stage carries to the worker: "
                                + "it is nested too deep to pickle"
                            ) from None
                        raise
                completed = True
            except Exception:  # noqa: BLE001 - a retained earlier failure keeps precedence
                if self._bindings.failure is None:
                    raise
            failure = self._bindings.failure
            if failure is not None:
                value, error = failure
                if completed and self._bindings.read_directly(value):
                    raise exceptions.UnsendableValueError(
                        _refusal_message(self._bindings.binding(value), value, None)
                    ) from error
                if _of_type(error, RecursionError):
                    raise pickle.PicklingError(
                        "Could not pickle object as excessively deep recursion required."
                    ) from error
                raise error
        except exceptions.UnsendableValueError as error:
            if receiver is not None and receiver.refusal is None:
                receiver.refusal = str(error)
            raise
        finally:
            receiver = None

    # Its actual-type probe: `pytest packages/pivot/tests/execution/test_worker_pickling.py::
    # test_pickler_preserves_actual_object_type`.
    @override
    def reducer_override(self, obj: object) -> object:
        # By its exact type, as cloudpickle's dispatch table takes a module: an instance of a
        # subclass of ``ModuleType`` goes as cloudpickle sends it. cloudpickle's own override
        # sees a class alone: it takes a function by ``isinstance``, which reads ``__class__``.
        if type(obj) is _stdlib_types.ModuleType:
            return self._module_object_reduce(obj)
        if _of_type(obj, type):
            reduced = _cloudpickle_class_reduce(self, self._bindings, obj)
            if not _is_class_reduce(reduced):
                return reduced
            make, args, state, _, _, set_state = reduced
            steps = _class_state_in_two_steps(
                obj, state, set_state, self.dispatch_table, self._queue_table, self._bindings
            )
            if steps is None:
                return _make_class_once, (make, args), state, None, None, set_state
            return _make_class_once, (make, args), steps, None, None, _keep_class
        return _reduce_other_object(self, self._bindings, obj, self._queue_table)

    @override
    def _dynamic_function_reduce(self, func: _stdlib_types.FunctionType) -> tuple[object, ...]:
        """cloudpickle's reduce of ``func``, which it sends by value
        (``_cloudpickle_function_reduce``), with the dictionary of the module made at load for
        ``func.__globals__`` (``_made_module``) in place of the new namespace cloudpickle gives
        it, so the functions of one sender dictionary and the module whose dictionary it is load
        on one dictionary. A module that this makes first starts with cloudpickle's own
        ``base_globals``, the module attributes it sends with a function (``__package__``,
        ``__name__``, ``__path__`` and ``__file__``, where the sender holds them)."""
        make, args, state, listitems, dictitems, set_state = _cloudpickle_function_reduce(
            self, self._bindings, func
        )
        code, base_globals, name, argdefs, closure = args
        made = self._made_module(func.__globals__, base_globals)
        return (
            make,
            (code, made.dictionary, name, argdefs, closure),
            state,
            listitems,
            dictitems,
            set_state,
        )

    def _module_object_reduce(self, module: _stdlib_types.ModuleType) -> tuple[object, ...]:
        """The reduce of ``module``, an exact ``ModuleType`` (``reducer_override``): where
        cloudpickle sends it by value (``_module_sent_by_value``), it loads as the module made at
        load for its dictionary (``_made_module``), which pickle memoizes before the module's
        contents (``_module_contents``), which go as its state (``_set_made_module_contents``),
        each named through the module, with what each function the module carries reads directly
        kept first (``_Bindings.add_module``). Else, and where its ``__name__`` is missing or not a
        ``str``, it goes as cloudpickle sends it (``_module_reduce``), whose rule reads that
        name."""
        namespace = _MODULE_DICT(module)
        name = _namespace_name(namespace)
        if name is None or not _module_sent_by_value(name):
            return _MODULE_REDUCE(module)
        made = self._made_module(namespace, {})
        contents = _module_contents(namespace)
        self._bindings.add_module(name, namespace, contents)
        return (
            _made_module_itself,
            (made.module,),
            contents,
            None,
            None,
            _set_made_module_contents,
        )

    def _made_module(
        self, namespace: dict[str, object], base: dict[str, object]
    ) -> _MadeModuleRecord:
        """The record of the module made at load for ``namespace``, a function's globals or a
        module's dictionary in the sender, made where this pickler holds none for it yet, to
        start with the attributes ``base`` holds."""
        record = self._made_modules.get(id(namespace))
        if record is None:
            module = _MadeModule(base)
            record = _MadeModuleRecord(namespace, module, _MadeModuleDict(module))
            self._made_modules[id(namespace)] = record
        return record


def _cloudpickle_function_reduce(
    pickler: cloudpickle.Pickler, bindings: _Bindings, func: _stdlib_types.FunctionType
) -> _FunctionReduce:
    """cloudpickle's own reduce of ``func``, which it sends by value, in the form
    ``_FunctionReduce`` (``_is_function_reduce``): a reduce of another form raises
    ``pickle.PicklingError`` naming the installed cloudpickle and ``_SUPPORTED_CLOUDPICKLE``,
    so nothing of the function reaches the loading process. ``_globals_sent`` replaces its
    ``__globals__`` state with cloudpickle's globals followed by class-scope reads. ``bindings``
    then keep those same globals and each other value the function's
    code reads from outside its body (``_Bindings.add_function``), before pickle reaches any of
    them. ``Pickler``, ``_JobPickler`` and ``_SubclassProbe`` reduce a function sent by value here."""
    reduced = cloudpickle.Pickler._dynamic_function_reduce(pickler, func)
    if not _is_function_reduce(reduced):
        raise pickle.PicklingError(
            f"cloudpickle {cloudpickle.__version__} reduces {func!r} in a form Pivot does not "
            + "read, so Pivot cannot load it into its module's namespace. Pivot supports "
            + f"{_SUPPORTED_CLOUDPICKLE}."
        )
    _, slot_state = cast("_FunctionState", reduced[2])
    sent = _globals_sent(func)
    slot_state["__globals__"] = sent
    bindings.add_function(func, sent)
    return reduced


def _cloudpickle_class_reduce(
    pickler: cloudpickle.Pickler, bindings: _Bindings, cls: type
) -> object:
    """cloudpickle's own reduce of ``cls``, a class by its own type, as its pickler's
    ``reducer_override`` gives it. Where that sends ``cls`` by value (``_is_class_reduce``),
    ``bindings`` then keep each entry of the class's dictionary, the one the reduce carries, and
    what each function of it that the pickle sends by value reads directly
    (``_Bindings.add_class``), before pickle reaches any entry. ``Pickler``, ``_JobPickler`` and
    ``_SubclassProbe`` reduce a class here."""
    reduced = cloudpickle.Pickler.reducer_override(pickler, cls)
    if _is_class_reduce(reduced):
        bindings.add_class(cls.__qualname__, reduced[2][0])
    return reduced


class _Binding(NamedTuple):
    """An object one pickle reached (``_Bindings``) and its binding: ``name``, in the module or
    the class whose name or qualified name ``owner`` is, or of a function's code where it is
    None."""

    value: object
    owner: str | None
    name: object

    def text(self) -> str:
        """The binding as the refusal names it: ``W``, ``company.local.W``, ``Holder.fn``."""
        return f"{self.name}" if self.owner is None else f"{self.owner}.{self.name}"


@final
class _Bindings:
    """The bindings through which one pickle reaches what it sends, kept as it reaches the places
    that bind them, for the refusal, ``exceptions.UnsendableValueError``
    (``_reduce_other_object``), to name what holds the object it refuses (``binding``): each global
    (``_globals_sent``: cloudpickle's extracted ``__globals__`` plus class-scope reads), positional
    default, keyword-only default and closure variable of a function
    sent by value, by its name (``add_function``), and each attribute of a
    module and each entry of the dictionary of a class sent by value, through the module's name or
    the class's qualified name (``add_namespace``, ``add_module``, ``add_class``). An object's
    first binding stays its own. Where ``reads`` is set, the values that a function's code reads
    directly are kept apart too (``read_directly``): the refusal reaches them whatever their type.
    ``_reduce_other_object`` retains the first failure of an object's own reduction or of its
    checks that is not yet read directly (``failure``) and continues that same, already-failed
    dump with placeholders, so later functions and their direct reads are reached, including
    through the shared subclass probe. Each object is kept by its id beside the object, so no
    lookup runs its ``__eq__`` or ``__hash__``."""

    def __init__(self, reads: bool) -> None:
        self._names = dict[int, _Binding]()
        self._reads = dict[int, object]() if reads else None
        self.reads = reads
        self.failure: tuple[object, Exception] | None = None

    def add_function(
        self, func: _stdlib_types.FunctionType, globals_read: dict[str, object]
    ) -> None:
        """Keep, as read directly by ``func``'s code, the globals it reads (``globals_read``),
        by name, its positional defaults, by the names its code gives the last parameters, its
        keyword-only defaults, by name, and the values of its closure, by its free variables'
        names; an empty cell is a variable not bound yet. Its defaults and closure are read with
        ``tuple``'s and ``dict``'s own iteration, as ``_function_parts`` reads them."""
        code = func.__code__
        for name, value in globals_read.items():
            self._add_read(name, value)
        defaults = func.__defaults__
        if defaults is not None:
            parameters = code.co_varnames[: code.co_argcount]
            values = tuple(_TUPLE_ITEMS(defaults))
            for name, value in zip(reversed(parameters), reversed(values), strict=False):
                self._add_read(name, value)
        keyword_defaults = func.__kwdefaults__
        if keyword_defaults is not None:
            for name, value in tuple(_DICT_ITEMS(keyword_defaults)):
                self._add_read(name, value)
        closure = func.__closure__
        if closure is not None:
            for name, cell in zip(code.co_freevars, _CLOSURE_CELLS(closure), strict=False):
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                self._add_read(name, value)

    def add_namespace(self, owner: str, namespace: dict[str, object]) -> None:
        """Keep each entry of ``namespace``, the dictionary of a module or a class sent by value,
        bound through ``owner``, the module's name or the class's qualified name. A snapshot,
        which ``tuple`` builds in C under the GIL: a thread can set an attribute meanwhile."""
        for name, value in tuple(_DICT_ITEMS(namespace)):
            key = id(value)
            if key not in self._names:
                self._names[key] = _Binding(value, owner, name)

    def add_module(
        self, owner: str, namespace: dict[str, object], attributes: dict[str, object]
    ) -> None:
        """Keep ``attributes``, those of a module sent by value whose dictionary is
        ``namespace``, bound through ``owner``, the module's name (``add_namespace``); then, where
        reads are kept, what each function the module carries reads directly
        (``_functions_carried``, ``_add_carried``), before pickle reaches any attribute. Pickle
        sends the attributes in the order the module defined them, so a value defined above a
        function that reads it would otherwise reach the pickle before the function."""
        self.add_namespace(owner, attributes)
        if self._reads is None:
            return
        for func in _functions_carried(owner, namespace, attributes):
            self._add_carried(func)

    def add_class(self, owner: str, namespace: dict[str, object]) -> None:
        """Keep each entry of ``namespace``, the dictionary that cloudpickle sends with a class it
        sends by value, bound through ``owner``, the class's qualified name (``add_namespace``);
        then, where reads are kept, what each function of the class that the pickle sends by
        value reads directly (``_functions_sent_with_class``, ``_add_carried``), before pickle
        reaches any entry. cloudpickle sends the entries in the order of their names (its
        ``_extract_class_dict`` sorts them), so a value whose name sorts before that of a function
        that captures it, as a default or a closure variable, would otherwise reach the pickle
        before the function. A function of the class that goes by reference, as a library's
        does, goes without what it captures, which stays unread."""
        self.add_namespace(owner, namespace)
        if self._reads is None:
            return
        for func in _functions_sent_with_class(namespace):
            self._add_carried(func)

    def read_directly(self, obj: object) -> bool:
        """Whether the code of a function this pickle sends by value reads ``obj`` directly."""
        return self._reads is not None and id(obj) in self._reads

    def binding(self, obj: object) -> str | None:
        """What the refusal names as holding ``obj``: its own binding, quoted, else the first
        kept that holds it one level down (``_binding_inside``); None where none does."""
        own = self._names.get(id(obj))
        if own is not None:
            return f"'{own.text()}'"
        for held in self._names.values():
            inside = _binding_inside(held.value, held.text(), obj)
            if inside is not None:
                return inside
        return None

    def _add_read(self, name: object, value: object) -> None:
        key = id(value)
        if key not in self._names:
            self._names[key] = _Binding(value, None, name)
        if self._reads is not None:
            self._reads[key] = value

    def _add_carried(self, func: _stdlib_types.FunctionType) -> None:
        """Keep what ``func``, a function the pickle sends by value, reads directly
        (``add_function``), with the globals ``_globals_sent`` gives it."""
        self.add_function(func, _globals_sent(func))


def _functions_carried(
    owner: str, namespace: dict[str, object], attributes: dict[str, object]
) -> list[_stdlib_types.FunctionType]:
    """The functions that a module sent by value carries, each of which the pickle sends by value:
    among ``attributes``, the module's, each that is a function by its own type whose globals are
    ``namespace``, the module's dictionary, and, one level down, each such function in the
    dictionary of a class among them whose own ``__module__`` is ``owner``, the module's name,
    plain, that of a ``staticmethod`` or a ``classmethod`` or an accessor of a ``property``
    (``_functions_of_member``), read through ``type``'s own descriptor (``_CLASS_DICT``)."""
    carried = list[_stdlib_types.FunctionType]()
    for value in tuple(_DICT_VALUES(attributes)):
        candidates: tuple[object, ...] = (value,)
        if _of_type(value, type):
            members = _CLASS_DICT(value)
            module_name = members.get("__module__")
            if not _of_type(module_name, str) or str.__str__(module_name) != owner:
                continue
            candidates = tuple(
                function
                for member in tuple(members.values())
                for function in _functions_of_member(member)
            )
        for candidate in candidates:
            if type(candidate) is _stdlib_types.FunctionType and candidate.__globals__ is namespace:
                carried.append(candidate)
    return carried


def _functions_sent_with_class(namespace: dict[str, object]) -> list[_stdlib_types.FunctionType]:
    """The functions that a class sent by value carries in ``namespace``, the dictionary
    cloudpickle sends with it, each that the pickle sends by value itself (``_sent_by_value``),
    as cloudpickle decides it where it reaches the function: each entry that is a function by its
    own type, the function of a ``staticmethod`` or a ``classmethod`` entry and each accessor of a
    ``property`` entry (``_functions_of_member``)."""
    carried = list[_stdlib_types.FunctionType]()
    for member in tuple(_DICT_VALUES(namespace)):
        for candidate in _functions_of_member(member):
            if type(candidate) is _stdlib_types.FunctionType and _sent_by_value(candidate):
                carried.append(candidate)
    return carried


def _functions_of_member(member: object) -> tuple[object, ...]:
    """The functions of ``member``, an entry of a class's dictionary, read through their own
    descriptors: that of a ``staticmethod`` or a ``classmethod`` (``_STATICMETHOD_FUNC``,
    ``_CLASSMETHOD_FUNC``), the getter, setter and deleter of a ``property``, each None where it
    has none (``_PROPERTY_FGET``, ``_PROPERTY_FSET``, ``_PROPERTY_FDEL``); else ``member``
    itself."""
    kind = type(member)
    if issubclass(kind, staticmethod):
        return (_STATICMETHOD_FUNC(member),)
    if issubclass(kind, classmethod):
        return (_CLASSMETHOD_FUNC(member),)
    if issubclass(kind, property):
        return (_PROPERTY_FGET(member), _PROPERTY_FSET(member), _PROPERTY_FDEL(member))
    return (member,)


def _binding_inside(container: object, name: str, obj: object) -> str | None:
    """How the refusal names ``obj`` where ``container``, bound as ``name``, holds it one level
    down, by their exact types, read with no method of a subclass: ``'name[0]'`` in a ``list`` or
    a ``tuple``, ``'name[key]'``, with the key's ``repr``, among a ``dict``'s values,
    ``an element of 'name'`` in a ``set`` or a ``frozenset``, and ``'name.func'``,
    ``'name.args[0]'`` or ``'name.keywords[key]'`` in a ``functools.partial``; else None."""
    kind = type(container)
    if kind is list or kind is tuple:
        for index, item in enumerate(cast("Sequence[object]", container)):
            if item is obj:
                return f"'{name}[{index}]'"
    elif kind is dict:
        for key, item in cast("dict[object, object]", container).items():
            if item is obj:
                return f"'{name}[{key!r}]'"
    elif kind is set or kind is frozenset:
        if any(item is obj for item in cast("Iterable[object]", container)):
            return f"an element of '{name}'"
    elif kind is functools.partial:
        if _PARTIAL_FUNC(container) is obj:
            return f"'{name}.func'"
        for index, item in enumerate(_PARTIAL_ARGS(container)):
            if item is obj:
                return f"'{name}.args[{index}]'"
        for key, item in _PARTIAL_KEYWORDS(container).items():
            if item is obj:
                return f"'{name}.keywords[{key!r}]'"
    return None


def _function_metadata(obj: object) -> tuple[str, str] | None:
    """The module and the qualified name ``obj`` advertises, as a function does, where its
    ``__qualname__`` and then its ``__module__`` are each a non-empty string, a ``str`` or an
    object of a subclass of it by its own type (``_of_type``), normalized to an exact ``str``
    through ``str``'s own ``__str__``, so no ``__hash__``, ``__eq__`` or ``split`` of a subclass
    runs where the name is checked and looked up; else None, also where a read raises, as a lazy
    proxy's does where its target fails to load."""
    try:
        advertised: object = getattr(obj, "__qualname__", None)
        if not _of_type(advertised, str):
            return None
        qualname = str.__str__(advertised)
        if not qualname:
            return None
        advertised = getattr(obj, "__module__", None)
    except Exception:  # noqa: BLE001 - a proxy's read can raise anything; it then advertises none
        return None
    if not _of_type(advertised, str):
        return None
    module_name = str.__str__(advertised)
    if not module_name:
        return None
    return module_name, qualname


def _sent_by_reference(obj: object, module_name: str, qualname: str) -> bool:
    """Whether ``obj``, which advertises ``module_name`` and ``qualname`` (``_function_metadata``),
    goes by reference (``_load_reference``): the module is no program's own (``_MAIN_MODULES``),
    which another process does not import by that name, ``qualname`` names no function's local,
    neither the module nor a package of it is registered by value
    (``loaded_source.pickled_by_value``), whose copy the worker would not import, and the module
    holds ``obj`` itself under ``qualname`` (``_module_holds``)."""
    return (
        module_name not in _MAIN_MODULES
        and "<locals>" not in qualname
        and not loaded_source.pickled_by_value(
            module_name, cloudpickle.list_registry_pickle_by_value()
        )
        and _module_holds(module_name, qualname, obj)
    )


def _load_reference(module_name: str, qualname: str) -> object:
    """What an object sent by reference loads as (``_reduce_other_object``): module
    ``module_name``, imported, then each dotted part of ``qualname`` read with ``getattr``."""
    found: object = importlib.import_module(module_name)
    for part in qualname.split("."):
        found = getattr(found, part)
    return found


# An attribute or an entry that is absent, told apart from a present None.
_ABSENT: Final = object()


def _own_reduction(pickler: cloudpickle.Pickler, obj: object) -> object:
    """Run pickle's own lookup once: dispatch table, __reduce_ex__, then absent-only __reduce__."""
    reducer = pickler.dispatch_table.get(type(obj), _ABSENT)
    if reducer is not _ABSENT:
        return cast("typing.Callable[[object], object]", reducer)(obj)
    method: object = getattr(obj, "__reduce_ex__", _ABSENT)
    if method is not _ABSENT:
        return cast("typing.Callable[[int], object]", method)(pickler.proto)
    method = getattr(obj, "__reduce__", _ABSENT)
    if method is not _ABSENT:
        return cast("typing.Callable[[], object]", method)()
    raise pickle.PicklingError(f"can't pickle '{_type_name(type(obj))}' object: {obj!r}")


def _check_reduction(reduced: object) -> str | tuple[object, ...]:
    """Refuse ``reduced``, an object's own reduce value, with the C pickler's message where the C
    pickler refuses its shape: neither a ``str`` nor a ``tuple``, a tuple of fewer than 2 or more
    than 6 items, a first item not callable, a second not a ``tuple``, a fourth or fifth neither
    None nor an iterator, or a sixth neither None nor callable. It runs no code of the object, of
    a ``tuple`` subclass (``_TUPLE_ITEMS``) or of an item's type, and advances neither items
    iterator. Return the string or native tuple for ``_prepared_reduction``'s metadata checks."""
    if _of_type(reduced, str):
        return reduced
    if not _of_type(reduced, tuple):
        # NotImplemented returned from reducer_override would run the object's reduce again.
        raise pickle.PicklingError("__reduce__ must return a string or tuple")
    items = tuple(_TUPLE_ITEMS(cast("tuple[object, ...]", reduced)))
    if not 2 <= len(items) <= 6:
        raise pickle.PicklingError("tuple returned by __reduce__ must contain 2 through 6 elements")
    if not callable(items[0]):
        raise pickle.PicklingError(
            "first item of the tuple returned by __reduce__ must be callable"
        )
    if not _of_type(items[1], tuple):
        raise pickle.PicklingError(
            "second item of the tuple returned by __reduce__ must be a tuple"
        )
    for index, position in ((3, "fourth"), (4, "fifth")):
        if len(items) <= index or items[index] is None:
            continue
        kind = type(items[index])
        # PyIter_Check reads tp_iternext, not __iter__, and accepts an inherited __next__ too.
        if not any("__next__" in _CLASS_DICT(base) for base in _CLASS_MRO(kind)):
            raise pickle.PicklingError(
                f"{position} element of the tuple returned by __reduce__ must be an iterator, "
                + f"not {_type_name(kind)}"
            )
    if len(items) == 6 and items[5] is not None and not callable(items[5]):
        raise pickle.PicklingError(
            "sixth element of the tuple returned by __reduce__ must be a function, "
            + f"not {_type_name(type(items[5]))}"
        )
    return items


def _prepared_reduction(protocol: int, obj: object, reduced: object) -> tuple[object, ...]:
    """``reduced``, ``obj``'s own reduce value at ``protocol``, checked as the C pickler checks it
    (``_check_reduction``), its header resolved as the C pickler resolves it, and given back in a
    form the C pickler then writes without reading any metadata of ``obj`` or of what ``reduced``
    names, so each read that code of either can answer runs once, here.

    The header is what the C pickler reads before it saves what ``reduced`` holds: the global a
    string names (``_prepared_global``), and for a tuple, at protocol 2 and later, its callable's
    ``__name__``, which makes ``copyreg.__newobj__`` (``_prepared_new``) and
    ``copyreg.__newobj_ex__`` (``_prepared_new_ex``) reductions pickle's own NEWOBJ and NEWOBJ_EX.
    Any other tuple goes as a call of its callable with its arguments (``_load_called``). Each form
    names only a loader of this module and passes the reduction's own parts, items iterators,
    state and state setter unchanged, so pickle saves them as it saves them from ``reduced``, in
    the same order. A failure raises the C pickler's error; the caller decides whether it refuses
    ``obj`` (``_reduce_other_object``)."""
    checked = _check_reduction(reduced)
    if _of_type(checked, str):
        return _prepared_global(protocol, obj, checked)
    items = checked
    func, arguments, rest = items[0], cast("tuple[object, ...]", items[1]), items[2:]
    kind = None
    if protocol >= 2:
        name: object = getattr(func, "__name__", None)
        kind = str.__str__(name) if _of_type(name, str) else None
    if kind == "__newobj_ex__":
        return (*_prepared_new_ex(protocol, arguments), *rest)
    if kind == "__newobj__":
        return (*_prepared_new(obj, arguments), *rest)
    return (_load_called, (func, arguments), *rest)


def _prepared_new(obj: object, arguments: tuple[object, ...]) -> tuple[object, ...]:
    """The C pickler's checks of a ``copyreg.__newobj__`` reduction of ``obj`` with
    ``arguments``, the class and then its own arguments: a class first, which is ``obj``'s
    ``__class__``, read once (its type where the read finds none); then the form that loads as
    pickle's NEWOBJ builds the object (``_load_new``)."""
    parts = tuple(_TUPLE_ITEMS(arguments))
    if not parts:
        raise pickle.PicklingError("__newobj__ arglist is empty")
    cls = parts[0]
    if not _of_type(cls, type):
        raise pickle.PicklingError("args[0] from __newobj__ args is not a type")
    reported: object = getattr(obj, "__class__", _ABSENT)
    if (type(obj) if reported is _ABSENT else reported) is not cls:
        raise pickle.PicklingError("args[0] from __newobj__ args has the wrong class")
    return _load_new, (cls, parts[1:])


def _prepared_new_ex(protocol: int, arguments: tuple[object, ...]) -> tuple[object, ...]:
    """The C pickler's checks of a ``copyreg.__newobj_ex__`` reduction with ``arguments``: a class,
    a ``tuple`` and a ``dict``; then, from protocol 4, the form that loads as pickle's NEWOBJ_EX
    builds the object (``_load_new_ex``), and before it, as the C pickler sends it there, a call of
    a ``functools.partial`` of the class's ``__new__``, read once, here."""
    parts = tuple(_TUPLE_ITEMS(arguments))
    if len(parts) != 3:
        raise pickle.PicklingError(
            f"length of the NEWOBJ_EX argument tuple must be exactly 3, not {len(parts)}"
        )
    cls, args, kwargs = parts
    if not _of_type(cls, type):
        raise pickle.PicklingError(
            "first item from NEWOBJ_EX argument tuple must be a class, "
            + f"not {_type_name(type(cls))}"
        )
    if not _of_type(args, tuple):
        raise pickle.PicklingError(
            "second item from NEWOBJ_EX argument tuple must be a tuple, "
            + f"not {_type_name(type(args))}"
        )
    if not _of_type(kwargs, dict):
        raise pickle.PicklingError(
            "third item from NEWOBJ_EX argument tuple must be a dict, "
            + f"not {_type_name(type(kwargs))}"
        )
    native_args = cast("tuple[object, ...]", args)
    keywords = cast("dict[str, object]", kwargs)
    if protocol >= 4:
        return _load_new_ex, (cls, native_args, keywords)
    made = functools.partial(cls.__new__, cls, *_TUPLE_ITEMS(native_args), **keywords)
    return _load_called, (made, ())


def _prepared_global(protocol: int, obj: object, name: str) -> tuple[object, ...]:
    """The C pickler's resolution of ``name``, the global ``obj`` reduces to, at ``protocol``, and
    the form that loads it as pickle loads the global the C pickler writes for it.

    The C pickler's ``save_global``: the dotted ``name`` with no ``<locals>`` part, the module
    ``obj``'s ``__module__`` names, read once, or else the first in ``sys.modules`` that holds
    ``obj`` there (``_module_named``), imported with ``__import__``, which holds ``obj`` itself at
    ``name``. From protocol 2, ``copyreg``'s extension code for the global, where it registers one
    (``_load_extension``). Else the module and the name, the last part only where the module
    itself holds ``obj`` (``_load_global``); before protocol 4, the first part and then the
    attributes, with protocol 2's names of Python 2 and the encoding each protocol takes, which
    fails for a name it cannot encode."""
    path = str.split(name, ".")
    if "<locals>" in path:
        raise AttributeError(f"Can't get local object {name!r}")
    module_name = _module_named(obj, path)
    # What ``__module__`` gives, whatever it is: an import of anything but a ``str`` fails.
    imported = cast("str", module_name)
    try:
        __import__(imported, globals(), globals(), ["__doc__"], 0)
        module: object = sys.modules[imported]
    except Exception:  # noqa: BLE001 - the C pickler reports any failed import alike
        module = _ABSENT
    if module is _ABSENT:
        raise pickle.PicklingError(f"Can't pickle {obj!r}: import of module {module_name!r} failed")
    try:
        found, parent = _attribute_at(module, path)
    except Exception:  # noqa: BLE001 - the C pickler reports any failed lookup alike
        found, parent = _ABSENT, None
    if found is _ABSENT:
        raise pickle.PicklingError(
            f"Can't pickle {obj!r}: attribute lookup {name!s} on {module_name!s} failed"
        )
    if found is not obj:
        raise pickle.PicklingError(
            f"Can't pickle {obj!r}: it's not the same object as {module_name!s}.{name!s}"
        )
    if protocol >= 2:
        code: object = _EXTENSION_REGISTRY.get((module_name, name), _ABSENT)
        if code is not _ABSENT:
            number = operator.index(cast("typing.SupportsIndex", code))
            if not 0 < number <= 0x7FFFFFFF:
                raise RuntimeError(f"extension code {number} is out of range")
            return _load_extension, (protocol, number)
    attributes: tuple[str, ...] = ()
    if parent is module:
        name = path[-1]
    elif protocol < 4:
        name, attributes = path[0], tuple(path[1:])
    if protocol >= 4:
        return _load_global, (protocol, module_name, name, attributes)
    return _load_global, (protocol, *_global_names(protocol, module_name, name), attributes)


def _module_named(obj: object, path: list[str]) -> object:
    """The module the C pickler takes ``obj``, a global at the dotted ``path``, from: its
    ``__module__``, read once, where that is not None; else the name of the first module in
    ``sys.modules`` but ``__main__`` that holds ``obj`` itself at ``path`` (``_attribute_at``);
    else ``__main__``. A read that raises other than ``AttributeError`` propagates."""
    named: object = getattr(obj, "__module__", None)
    if named is not None:
        return named
    for module_name, module in tuple(_DICT_ITEMS(sys.modules)):
        if module is None or (
            _of_type(module_name, str) and str.__str__(module_name) == "__main__"
        ):
            continue
        if _attribute_at(module, path)[0] is obj:
            return module_name
    return "__main__"


def _attribute_at(obj: object, path: Sequence[str]) -> tuple[object, object]:
    """What ``obj`` holds at the dotted ``path``, each part read with ``getattr``, and what holds
    it, as the C pickler reads a global: ``_ABSENT`` where a read raises ``AttributeError``; any
    other error propagates."""
    parent: object = None
    for part in path:
        parent = obj
        obj = getattr(parent, part, _ABSENT)
        if obj is _ABSENT:
            break
    return obj, parent


def _global_names(protocol: int, module_name: object, name: str) -> tuple[str, str]:
    """The module and the global name the C pickler writes before protocol 4: the names Python 2
    gave them where protocol 2 or earlier maps them (``_compat_pickle``), each in the encoding the
    protocol takes, UTF-8 at protocol 3 and ASCII before it, as an exact ``str``; a name it cannot
    encode fails as the C pickler fails it."""
    module_text = str.__str__(cast("str", module_name))
    if protocol < 3:
        mapped = _compat_pickle.REVERSE_NAME_MAPPING.get((module_text, name))
        if mapped is not None:
            module_text, name = mapped
        else:
            module_text = _compat_pickle.REVERSE_IMPORT_MAPPING.get(module_text, module_text)
    encoding = "utf-8" if protocol == 3 else "ascii"
    for text, what in ((module_text, "module"), (name, "global")):
        try:
            _ = str.encode(text, encoding)
        except UnicodeEncodeError:
            raise pickle.PicklingError(
                f"can't pickle {what} identifier '{text}' using pickle protocol {protocol}"
            ) from None
    return module_text, name


def _reduce_other_object(
    pickler: cloudpickle.Pickler,
    bindings: _Bindings,
    obj: object,
    queue_table: _DispatchTable | None,
) -> object:
    """The reduce of ``obj``, no class by its own type, in ``Pickler``, which takes an exact module
    before it, and in ``_SubclassProbe``, which keeps the sending pickler's ``bindings``: the
    actual-type policy both share. A function by its own type goes as cloudpickle sends it
    (``pickler._function_reduce``), by value through the pickler's own
    ``_dynamic_function_reduce``. A module by its own type goes as cloudpickle sends it
    (``NotImplemented``): in ``Pickler``, a module of a subclass of ``ModuleType``; in the probe,
    an exact module too, which the sending pickler's dispatch table takes. Of every other object,
    one that advertises a module and a qualified name (``_function_metadata``) under which its
    module holds it as the same object goes by reference (``_sent_by_reference``), whatever its
    type, unless the sending joblib ``queue_table`` supplies a reducer. That entry runs once,
    before the reference; otherwise its own reduce never runs, though it would raise, as a
    ``wrapt`` wrapper's does. Any other object, when reads are kept or it advertises function
    metadata, uses the C pickler's own reduction: ``_own_reduction`` calls its dispatch table's
    entry, else ``__reduce_ex__``, else ``__reduce__`` only where the former's lookup raises
    AttributeError.
    ``_prepared_reduction`` makes every check the C pickler makes of it, and every read of
    metadata those checks make, once, without pickling its parts or consuming its iterators, and
    gives the form the C pickler then writes without those reads. A failure of either refuses an
    object with metadata or already read directly. Otherwise it retains that first object and
    error in ``bindings.failure``, and continues the same, already-failed dump with placeholders
    to reach later direct reads. Once a failure is retained, later failures cannot replace it,
    and that object's reducer never runs again, including through the subclass probe's shared
    bindings. ``Pickler.dump`` raises the retained error at exit, contextual only if traversal
    completed and found it read directly, otherwise wrapping a ``RecursionError`` as cloudpickle
    does. A failure while pickle saves what the form holds is that part's own. A stage pool's and
    a module trial's bindings keep no reads, so every object without metadata keeps pickle's own
    reduction and error."""
    if type(obj) is _stdlib_types.FunctionType:
        return pickler._function_reduce(obj)
    if _of_type(obj, _stdlib_types.ModuleType):
        return NotImplemented
    if bindings.failure is not None and bindings.failure[0] is obj:
        return tuple, ()
    metadata = _function_metadata(obj)
    if metadata is not None:
        if _sent_by_reference(obj, *metadata):
            if queue_table is not None:
                reduced = _registered_reduce(obj, queue_table)
                if reduced is not NotImplemented:
                    return reduced
            return _load_reference, metadata
    elif not bindings.reads:
        return NotImplemented
    try:
        return _prepared_reduction(pickler.proto, obj, _own_reduction(pickler, obj))
    except Exception as error:  # noqa: BLE001 - retain or refuse any own-reduction failure
        if bindings.failure is not None:
            return tuple, ()
        if metadata is None and not bindings.read_directly(obj):
            bindings.failure = (obj, error)
            return tuple, ()
        raise exceptions.UnsendableValueError(
            _refusal_message(bindings.binding(obj), obj, metadata)
        ) from error


@final
class _TrustedLoad(pickle.Unpickler):
    """The C unpickler running ``program``, one of this module's fixed programs (``_PART``), over
    ``parts``, objects the enclosing load has made already, which ``persistent_load`` gives by
    index: so what a loader of ``_prepared_reduction``'s forms makes, pickle's own opcode makes,
    from those very objects, with no part pickled or read again."""

    def __init__(self, program: bytes, parts: tuple[object, ...]) -> None:
        super().__init__(io.BytesIO(program))
        self._parts = parts

    @override
    def persistent_load(self, pid: object) -> object:
        return self._parts[cast("int", pid)]


# The steps of the fixed programs ``_TrustedLoad`` runs, never built from what a pickle holds:
# push part 0, 1 or 2 (``_TrustedLoad.persistent_load``).
_PART: Final = tuple(pickle.BININT1 + bytes((index,)) + pickle.BINPERSID for index in range(3))
# A protocol's opening, which sets the protocol the C unpickler finds a global by, as the
# enclosing pickle's opening set it: none before protocol 2, as the C pickler writes none.
_OPENING: Final = tuple(
    pickle.PROTO + bytes((protocol,)) if protocol >= 2 else b""
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
)
_CALL_PROGRAM: Final = _PART[0] + _PART[1] + pickle.REDUCE + pickle.STOP
_NEW_PROGRAM: Final = _PART[0] + _PART[1] + pickle.NEWOBJ + pickle.STOP
_NEW_EX_PROGRAM: Final = _PART[0] + _PART[1] + _PART[2] + pickle.NEWOBJ_EX + pickle.STOP
_GLOBAL_PROGRAMS: Final = tuple(
    opening + _PART[0] + _PART[1] + pickle.STACK_GLOBAL + pickle.STOP for opening in _OPENING
)
_PROTOCOL_PROGRAMS: Final = tuple(opening + pickle.NONE + pickle.STOP for opening in _OPENING)
# ``copyreg``'s extension registry, its inverse and the cache of what each code loaded as, the
# dictionaries the C pickler and unpickler read (``_prepared_global``, ``_load_extension``).
_EXTENSION_REGISTRY: Final = cast(
    "dict[tuple[object, object], object]", vars(copyreg)["_extension_registry"]
)
_INVERTED_REGISTRY: Final = cast("dict[int, object]", vars(copyreg)["_inverted_registry"])
_EXTENSION_CACHE: Final = cast("dict[int, object]", vars(copyreg)["_extension_cache"])


def _load_called(func: object, arguments: object) -> object:
    """What ``_prepared_reduction`` sends as a call loads as: pickle's own REDUCE of ``func`` with
    ``arguments``, which passes a ``tuple`` subclass as it is, without iterating it."""
    return _TrustedLoad(_CALL_PROGRAM, (func, arguments)).load()


def _load_new(cls: object, arguments: object) -> object:
    """What ``_prepared_new`` sends loads as: pickle's own NEWOBJ of ``cls`` with ``arguments``,
    which calls the class's ``tp_new`` without reading its ``__new__`` through its metaclass."""
    return _TrustedLoad(_NEW_PROGRAM, (cls, arguments)).load()


def _load_new_ex(cls: object, arguments: object, keywords: object) -> object:
    """What ``_prepared_new_ex`` sends from protocol 4 loads as: pickle's own NEWOBJ_EX of
    ``cls`` with ``arguments`` and ``keywords``."""
    return _TrustedLoad(_NEW_EX_PROGRAM, (cls, arguments, keywords)).load()


def _load_global(
    protocol: int, module_name: object, name: object, attributes: tuple[str, ...]
) -> object:
    """What ``_prepared_global`` sends without an extension code loads as: the global pickle's own
    STACK_GLOBAL finds as ``name`` in ``module_name`` under ``protocol``'s rules, then each of
    ``attributes`` read from it in turn, as the C pickler sends a dotted name before protocol 4."""
    found: object = _TrustedLoad(_GLOBAL_PROGRAMS[protocol], (module_name, name)).load()
    for attribute in attributes:
        found = getattr(found, attribute)
    return found


def _load_extension(protocol: int, code: int) -> object:
    """What ``_prepared_global`` sends by an extension code loads as, as pickle loads the code:
    ``copyreg``'s cache of it, else the global its registry gives it, found as the C unpickler
    finds a global under ``protocol``'s rules and then cached; an unknown code fails as pickle's
    load fails it."""
    found = _EXTENSION_CACHE.get(code, _ABSENT)
    if found is not _ABSENT:
        return found
    pair = _INVERTED_REGISTRY.get(code, _ABSENT)
    if pair is _ABSENT:
        raise ValueError(f"unregistered extension code {code}")
    names = tuple(_TUPLE_ITEMS(cast("tuple[object, ...]", pair))) if _of_type(pair, tuple) else ()
    if len(names) != 2 or not all(_of_type(part, str) for part in names):
        raise ValueError(f"_inverted_registry[{code}] isn't a 2-tuple of strings")
    finder = _TrustedLoad(_PROTOCOL_PROGRAMS[protocol], ())
    _ = finder.load()
    found = finder.find_class(cast("str", names[0]), cast("str", names[1]))
    _EXTENSION_CACHE[code] = found
    return found


def _refusal_message(binding: str | None, obj: object, metadata: tuple[str, str] | None) -> str:
    kind = type(obj)
    name = str.__str__(_CLASS_QUALNAME(kind))
    try:
        module = _CLASS_MODULE(kind)
    except AttributeError:
        module = None
    if _of_type(module, str):
        module = str.__str__(module)
        if module != "builtins":
            name = f"{module}.{name}"
    if metadata is not None:
        name = f"{name} standing for {metadata[0]}.{metadata[1]}"
    why = (
        "which the worker cannot import as the same object and which its own type cannot pickle. "
        + "Make it inside the stage's code."
    )
    if binding is None:
        return f"Pivot cannot send a value the stage reads to the worker: it holds a {name}, {why}"
    return f"Pivot cannot send {binding} to the worker: it is a {name}, {why}"


class _MadeModuleRecord(NamedTuple):
    """The module ``Pickler`` makes at load for ``namespace``, one sender dictionary, a function's
    globals or a module's ``__dict__``, in one pickle: ``module`` loads as the module and
    ``dictionary`` as its dictionary. Each is one object, which pickle memoizes, so each place the
    pickle holds either loads as the one module or its one dictionary."""

    namespace: dict[str, object]
    module: _MadeModule
    dictionary: _MadeModuleDict


@final
class _MadeModule:
    """What ``Pickler`` sends for the module it makes at load for one sender dictionary
    (``_MadeModuleRecord``): it loads as a new module that holds the attributes of ``base``
    (``_load_made_module``)."""

    def __init__(self, base: dict[str, object]) -> None:
        self._base = base

    @override
    def __reduce__(self) -> tuple[object, ...]:
        return _load_made_module, (self._base,)


@final
class _MadeModuleDict:
    """What ``Pickler`` sends in place of the globals of a function it sends by value: it loads as
    the dictionary of the module ``module`` loads as (``_load_made_module_dict``)."""

    def __init__(self, module: _MadeModule) -> None:
        self._module = module

    @override
    def __reduce__(self) -> tuple[object, ...]:
        return _load_made_module_dict, (self._module,)


def _load_made_module(base: dict[str, object]) -> _stdlib_types.ModuleType:
    """The module ``_MadeModule`` loads as: a new module that holds only the attributes of
    ``base``, made with an empty name (``_empty_module``), so ``base`` may hold no ``__name__``,
    or one that is not a ``str``, as a function's globals can, where ``ModuleType`` takes only a
    ``str``."""
    module = _empty_module("")
    _MODULE_DICT(module).update(base)
    return module


def _load_made_module_dict(module: _stdlib_types.ModuleType) -> dict[str, object]:
    """The dictionary ``_MadeModuleDict`` loads as: that of ``module``, which ``_MadeModule``
    loaded."""
    return _MODULE_DICT(module)


def _made_module_itself(module: _stdlib_types.ModuleType) -> _stdlib_types.ModuleType:
    """What a module ``Pickler`` sends by value loads as: ``module``, which ``_MadeModule``
    loaded. pickle memoizes it as the sent module before it loads the module's contents, so a
    function among them, whose globals reach the module's dictionary (``_MadeModuleDict``), and
    any reference among them to the module itself load on that one module."""
    return module


def _set_made_module_contents(
    module: _stdlib_types.ModuleType, contents: dict[str, object]
) -> None:
    """The state setter of a module ``Pickler`` sends by value: set ``contents``, the sent
    module's (``_module_contents``), on ``module``, then ``__builtins__``, as cloudpickle's
    ``dynamic_subimport`` sets them."""
    namespace = _MODULE_DICT(module)
    namespace.update(contents)
    namespace["__builtins__"] = builtins.__dict__


def _is_class_reduce(reduced: object) -> typing.TypeGuard[_ClassReduce]:
    """Whether ``reduced`` has the form of ``_ClassReduce``."""
    parts = cast("tuple[object, ...]", reduced) if isinstance(reduced, tuple) else ()
    if len(parts) != 6 or parts[3] is not None or parts[4] is not None:
        return False
    make, args, state, _, _, set_state = parts
    arguments = cast("tuple[object, ...]", args) if isinstance(args, tuple) else ()
    halves = cast("tuple[object, ...]", state) if isinstance(state, tuple) else ()
    return (
        callable(make)
        and callable(set_state)
        and len(arguments) >= 2
        and isinstance(arguments[-2], str)
        and len(halves) == 2
        and isinstance(halves[0], dict)
    )


def _make_class_once(make: typing.Callable[..., type], args: tuple[object, ...]) -> type:
    """The class ``make(*args)`` gives (``_ClassReduce``), built only where this process does not
    hold it yet.

    ``make`` builds a new, empty class through its metaclass, and only then returns the class this
    process holds under the tracker id in ``args``, if it holds one. The bases' hooks
    (``_SUBCLASS_HOOKS``) run on the empty class: a registry, or a class variable a hook sets,
    kept it in place of the class the worker uses, and a hook that reads what a subclass's body or
    class statement sets failed the worker with ``BrokenProcessPool``. A warm worker unpickles each
    class again with each call, and pickle runs ``make`` a second time for a class that its own
    base's state reaches while that class is still being pickled. The first build of a class still
    runs its bases' hooks on the empty class, as cloudpickle does."""
    held = _TRACKED_CLASSES.get(cast("str", args[-2]))
    return make(*args) if held is None else held


def _class_state_in_two_steps(
    cls: type,
    state: _ClassState,
    set_state: _SetState,
    dispatch_table: _DispatchTable,
    queue_table: _DispatchTable | None,
    bindings: _Bindings,
) -> _ClassStateInTwoSteps | None:
    """``state``, cloudpickle's state of ``cls``, in two steps where its dictionary reaches a
    subclass sent by value or through a registered metaclass reducer: first every attribute that
    reaches none, then those that reach one, with ``cls``'s ``_SUBCLASS_HOOKS``; None otherwise.

    The worker builds a class sent by value as an empty class through its metaclass, and sets its
    whole dictionary only after it unpickles all of it. A subclass that its dictionary reaches
    (an ``__init_subclass__`` registry, a classmethod that names it, a class variable that holds it)
    can be rebuilt by value or by a registered metaclass reducer while the class is still empty.
    Pydantic's metaclass reads the bases of the class it builds: a middle class's validator for
    a field the base declares, or the base's own validator, which a subclass of a subclass inherits,
    fails the worker with ``BrokenProcessPool``. In two steps, the class lacks only attributes that
    reach its subclasses while the worker builds them, and its hooks come with those attributes,
    so they do not run on the subclasses it builds empty. The probe sends or refuses what it
    reaches with the sending pickler's ``dispatch_table``, ``queue_table`` and shared ``bindings``
    (``_SubclassProbe``).
    """
    subclasses = {id(subclass) for subclass in type.__subclasses__(cls)}
    if not subclasses:
        return None
    class_dict, slot_state = state
    probe = _SubclassProbe(cls, subclasses, dispatch_table, queue_table, bindings)
    reaching = {name for name, value in class_dict.items() if probe.reaches(value)}
    if not reaching:
        return None
    later = {
        name: value
        for name, value in class_dict.items()
        if name in reaching or name in _SUBCLASS_HOOKS
    }
    first = {name: value for name, value in class_dict.items() if name not in later}
    return _ClassStateInTwoSteps(set_state, cls, (first, slot_state), (later, {}))


class _SubclassReachedError(Exception):
    """``_SubclassProbe`` would pickle one of the subclasses it looks for."""


@final
class _SubclassProbe(cloudpickle.Pickler):
    """A pickler that writes nothing and tells whether pickling a value from ``cls``'s state would
    reach a direct subclass of ``cls`` (by ``id`` in ``subclasses``) sent by value
    (``_sent_by_value``) or handled by a registered reducer for its non-type metaclass in
    ``dispatch_table``. This includes importable subclasses that the C pickler sends through that
    table. A deeper reconstructed class can reach a direct one through its bases.
    It pickles with ``dispatch_table`` and ``queue_table`` (the probed pickler's dispatch table
    and queue policy) and does not pickle the classes of ``cls``'s MRO, which that pickler's
    stream holds before ``cls``'s state. It looks for such a subclass before it runs a
    reducer: one registered for the subclass's metaclass can give only its name and bases,
    which name ``cls``, not the subclass, so the attribute holding the subclass would go in the
    first step and the worker would build the subclass while ``cls`` still lacks the state that
    metaclass reads. Other objects still traverse the queue reducer's result, so the probe finds a
    subclass reached only through a reducer's arguments, or through the bases they name. It keeps
    its memo across the values it found reaching no such subclass, so within one class's state
    each object is pickled once; an object that several classes' states hold is pickled once per
    class (``executor/AGENTS.md`` gives the measured worst case).

    It sorts what it pickles by its own type: it reduces a class through
    ``_cloudpickle_class_reduce`` and sends or refuses every other object through
    ``_reduce_other_object``, with the sending pickler's ``bindings``, which keep the reads of
    each function and the dictionary of each class it sends by value, with what each function of
    such a class that goes by value reads. A known refusal leaves the probe and the dump that
    asked; an unsent object not yet read directly is retained in those bindings while the same,
    already-failed dump reaches later reads."""

    def __init__(
        self,
        cls: type,
        subclasses: set[int],
        dispatch_table: _DispatchTable,
        queue_table: _DispatchTable | None,
        bindings: _Bindings,
    ) -> None:
        # The C pickler reads its dispatch table as it is initialized, not later.
        self.dispatch_table = dispatch_table
        self._queue_table = queue_table
        super().__init__(_Discarded(), protocol=pickle.HIGHEST_PROTOCOL)
        self._in_stream = {id(base) for base in cls.__mro__}
        self._subclasses = subclasses
        self._bindings = bindings

    def reaches(self, value: object) -> bool:
        """Whether pickling ``value`` would pickle one of the subclasses."""
        try:
            self.dump(value)
        except _SubclassReachedError:
            # The memo may hold a container the raise left half pickled.
            self.clear_memo()
            return True
        return False

    @override
    def reducer_override(self, obj: object) -> object:
        if id(obj) in self._in_stream:
            return str, ()
        if _of_type(obj, type) and id(obj) in self._subclasses:
            if _sent_by_value(obj) or (type(obj) is not type and type(obj) in self.dispatch_table):
                raise _SubclassReachedError
            # This is a by-reference leaf; do not make C repeat the metaclass table lookup.
            return str, ()
        reduced = _queue_reducer_override(obj, self._queue_table)
        if reduced is not NotImplemented:
            return reduced
        if _of_type(obj, type):
            return _cloudpickle_class_reduce(self, self._bindings, obj)
        return _reduce_other_object(self, self._bindings, obj, self._queue_table)

    @override
    def _dynamic_function_reduce(self, func: _stdlib_types.FunctionType) -> tuple[object, ...]:
        """cloudpickle's reduce of ``func``, which it sends by value, whose reads the sending
        pickler's bindings keep (``_cloudpickle_function_reduce``)."""
        return _cloudpickle_function_reduce(self, self._bindings, func)


@final
class _ClassStateInTwoSteps:
    """The state of a class cloudpickle sends by value, which the worker sets in two steps:
    ``first`` as soon as it unpickles it, then ``then``, once it has unpickled ``then`` and so
    built the subclasses ``then`` reaches."""

    def __init__(
        self, set_state: _SetState, cls: type, first: _ClassState, then: _ClassState
    ) -> None:
        self._set_state = set_state
        self._cls = cls
        self._first = first
        self._then = then

    @override
    def __reduce__(self) -> tuple[object, ...]:
        return (
            _set_first_step,
            (self._set_state, self._cls, self._first),
            self._then,
            None,
            None,
            self._set_state,
        )


def _set_first_step(set_state: _SetState, cls: type, state: _ClassState) -> type:
    """Set the first step of ``cls``'s state in the worker; ``set_state`` then sets the second
    (``_ClassStateInTwoSteps``)."""
    set_state(cls, state)
    return cls


def _keep_class(cls: type, _steps: object) -> type:
    """The state setter of a class whose state ``_ClassStateInTwoSteps`` has set: pickle calls a
    state setter whenever a reduce value carries a state."""
    return cls


def _install_forking_override() -> None:
    """Install ``_forking_reducer_override`` as ``ForkingPickler``'s reducer override in this
    process. The C pickler looks ``reducer_override`` up on the pickler each time it dumps, so this
    class attribute reaches every ``ForkingPickler`` dump in the process from then on, and setting
    it again changes nothing. Joblib is bound separately by
    ``worker._execute_with_joblib_protection`` before a stage and by ``_load_by_value`` in a child
    before loading task code."""
    multiprocessing.reduction.ForkingPickler.reducer_override = _forking_reducer_override  # pyright: ignore[reportAttributeAccessIssue] - typeshed declares the bound form; pickle binds this class attribute to each pickler


# What ``_forking_reducer_override`` asks ``_sent_by_value`` about, by the object's type alone
# (``_of_type`` says why). A tuple, since ``type | FunctionType | TypeVar`` builds a new
# ``types.UnionType`` each time it runs, and the override runs for each object of each
# ``ForkingPickler`` dump in a worker that the C pickler does not pickle itself, as it does an
# exact ``int``, ``str``, ``list``, ``dict`` or ``tuple``.
_CLASS_FUNCTION_OR_TYPEVAR: Final = (type, _stdlib_types.FunctionType, typing.TypeVar)

# The types of cloudpickle 3.1's own dispatch table (``Pickler._dispatch_table``) that plain
# ``ForkingPickler`` refuses, whose objects ``_forking_reducer_override`` sends with
# ``_JobPickler``. ``ForkingPickler`` pickles the objects of the table's other types: a
# ``logging.Logger`` or ``RootLogger``, a bound method, a ``dataclasses`` field sentinel, a
# ``typing.TypeVar`` that its module holds by its name (the override sends any other by value)
# and, as this module imports ``multiprocessing.managers``, a ``dict`` view, as a list
# (``abc.abstractmethod``, a function, is the type of no object).
_TYPES_ONLY_CLOUDPICKLE_PICKLES: Final[frozenset[type]] = frozenset(
    {
        _stdlib_types.ModuleType,
        _stdlib_types.MappingProxyType,
        _stdlib_types.CodeType,
        _stdlib_types.CellType,
        _stdlib_types.GetSetDescriptorType,
        property,
        classmethod,
        staticmethod,
        abc.abstractclassmethod,  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
        abc.abstractstaticmethod,  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
        abc.abstractproperty,  # pyright: ignore[reportDeprecated] - cloudpickle's table still reduces it
        memoryview,
        io.TextIOWrapper,
        weakref.WeakSet,
        type(collections.OrderedDict[str, int]().keys()),
        type(collections.OrderedDict[str, int]().values()),
        type(collections.OrderedDict[str, int]().items()),
    }
)
# The ids of those types, which the override's selection looks ``type(obj)`` up by without a
# type hash. The dispatch table hashes a nonintercepted object's type once, as without the
# override; a metaclass's ``__hash__`` can answer once and fail the next time. Each listed type
# is held by ``_TYPES_ONLY_CLOUDPICKLE_PICKLES`` for the process's life, so its id names no other
# object.
_TYPE_IDS_ONLY_CLOUDPICKLE_PICKLES: Final = frozenset(map(id, _TYPES_ONLY_CLOUDPICKLE_PICKLES))


def _in_builtins(code: type | _stdlib_types.FunctionType | typing.TypeVar) -> bool:
    """Whether ``code``'s ``__module__`` is ``builtins``, compared as an exact ``str``
    (``str.__str__``), so no ``__eq__`` or ``__ne__`` of a ``str`` subclass that a stage set there
    runs; a ``__module__`` that is not a ``str`` is not ``builtins``. The read of ``__module__``
    itself is the one ``_sent_by_value`` makes, as cloudpickle does, and it makes it next unless
    this answers True."""
    module: object = code.__module__
    return _of_type(module, str) and str.__str__(module) == "builtins"


def _forking_reducer_override(pickler: pickle.Pickler, obj: object) -> object:
    """The reducer override for ``ForkingPickler`` and joblib's ``CustomizablePickler`` in a
    worker and in each process that loads what it sends (``_load_by_value``): a class, a
    function or a ``typing.TypeVar`` outside module ``builtins`` that cloudpickle sends by value
    (``_sent_by_value``), and an object whose exact type only cloudpickle pickles
    (``_TYPES_ONLY_CLOUDPICKLE_PICKLES``), such as a module, go as
    the bytes ``_dumps_by_value`` makes of them, which ``_load_by_value`` loads, and a failure to
    make them raises ``pickle.PicklingError`` naming the object, though a text file whose mode
    holds ``+``, other than a standard stream, raises ``TypeError``
    (``_refuse_file_open_for_update``). Anything else gets ``NotImplemented``, so
    ``ForkingPickler`` pickles it as it does without the override: a builtin type among them,
    though ``_sent_by_value`` accepts some (``NoneType``, which cloudpickle sends as
    ``type(None)``).

    Only a joblib ``CustomizablePickler`` send gives registered non-function reducers priority,
    from its actual ``dispatch_table`` at send time, including inside the by-value pickle.
    Exact functions and exact-type classes keep the C pickler's table-skipping behavior.

    The worker holds as copies what the coordinator sent it by value, among them the functions
    and classes of the root's modules whose dotted names map to their files
    (``discovery._track_root_modules``). No module holds a copy by its qualified name, and
    ``ForkingPickler``, with which a stage's ``concurrent.futures`` and ``multiprocessing`` pools
    pickle tasks, arguments and results, pickles a function, a class or a ``TypeVar`` only by
    reference. A function or a class that a module the worker imported by name (a ``src``
    layout's, one outside the root, one a stage body imports) holds by its qualified name still
    goes by name, and a pool's child imports it from its file. A class sent by value loads as the
    class the loading process holds, where it holds one (``_make_class_once``), so a class a pool's
    child sends back loads as the class the worker holds; a function sent by value that has a
    module version loads into the namespace of that version in the loading process
    (``_JobPickler._dynamic_function_reduce``), and a module sent by value that has one loads as
    the module of that version there (``_JobPickler._module_object_reduce``). Each object the
    dump sends by value goes in a pickle of its own (``_dumps_by_value``), so a function and its
    module that have no version, such as those of a module made at run time, load on one
    dictionary where one object reaches both, and on two where they go as two objects, such as a
    task and its argument. The C pickler sends a function to ``save_global`` before it reads any
    dispatch table, so a reducer override is the only hook.

    Under loky's start method, which a worker has until ``_init_worker`` sets ``spawn``, a stage's
    default-context ``Queue``, ``SimpleQueue`` and ``Process`` pickled with loky's
    cloudpickle-based pickler; under ``spawn`` they pickle with ``ForkingPickler``, so an object
    only cloudpickle pickles, such as a module passed to a process, goes with Pivot's pickler."""
    if issubclass(type(obj), _CLASS_FUNCTION_OR_TYPEVAR):
        # ``issubclass`` over a tuple narrows nothing for the type checker.
        code = cast("type | _stdlib_types.FunctionType | typing.TypeVar", obj)
        if _in_builtins(code) or not _sent_by_value(code):
            return NotImplemented
    elif id(type(obj)) not in _TYPE_IDS_ONLY_CLOUDPICKLE_PICKLES:
        return NotImplemented
    joblib_pool = sys.modules.get("joblib.pool")
    queue_first = joblib_pool is not None and isinstance(pickler, joblib_pool.CustomizablePickler)
    if queue_first and type(obj) is not type and type(obj) is not _stdlib_types.FunctionType:
        reduced = _registered_reduce(obj, pickler.dispatch_table)
        if reduced is not NotImplemented:
            return reduced
    if type(obj) is io.TextIOWrapper:
        _refuse_file_open_for_update(obj)
    try:
        data = _dumps_by_value(obj, pickler.dispatch_table, queue_first=queue_first)
    except Exception as error:
        # A ``concurrent.futures`` pool's feeder replaces ``__cause__`` with the formatted
        # traceback as text, so the message names the error to keep it readable as ``str(error)``
        # on every path.
        raise pickle.PicklingError(
            f"Can't send {obj!r} by value to another process: {error}"
        ) from error
    return _load_by_value, (data,)


# A dispatch table, as typeshed declares ``pickle.Pickler.dispatch_table``: ``Any`` for the object
# a reducer takes, whose type is its key, which no static type ties to the reducer.
type _DispatchTable = Mapping[type, typing.Callable[[Any], str | tuple[Any, ...]]]


def _registered_reduce(obj: object, table: _DispatchTable) -> object:
    """Use a sending queue's entry once, preserving invalid entries and lookup/reducer failures."""
    reducer = table.get(type(obj), _ABSENT)
    if reducer is _ABSENT:
        return NotImplemented
    reduced = cast("typing.Callable[[object], object]", reducer)(obj)
    if reduced is NotImplemented:
        # Returning this sentinel from reducer_override would silently try another serializer.
        raise pickle.PicklingError("__reduce__ must return a string or tuple")
    return reduced


def _queue_reducer_override(obj: object, table: _DispatchTable | None) -> object:
    """Give queue entries priority only where the inner override would bypass its table."""
    if table is None:
        return NotImplemented
    kind = type(obj)
    # C skips the table for exact functions and exact-type classes. Other nonintercepted
    # objects must reach C without an extra lookup, which can hash their type observably.
    if kind is _stdlib_types.ModuleType or (
        kind is not type and issubclass(kind, type) and _sent_by_value(cast("type", obj))
    ):
        return _registered_reduce(obj, table)
    return NotImplemented


@final
class _JobPickler(Pickler):
    """The pool's by-value pickler, keeping ``Pickler``'s class reconstruction and namespaces.

    The standard-library path keeps its sending table's descriptor reducers, except for the
    ``functools.partial`` reducer that drops attributes. Pivot/cloudpickle entries take priority.
    Only a joblib send sets ``queue_first``: that send's entries instead win over those defaults,
    including modules, explicitly reduced update-open files and importable-identity references.
    Its ``_queue_table`` belongs to this inner pickle and its subclass probe, holds no stage
    object and is not kept after the send. ``dump_checked_root`` skips the queue lookup of its
    root alone, which the outer override has made.

    A function or module with a module version loads into that version's namespace or module
    (``_dynamic_function_reduce``, ``_module_object_reduce``); one without a version keeps
    ``Pickler``'s shared dictionary within the pickle. The default ``ModuleType: _reduce_module``
    table entry lets ``_SubclassProbe`` follow the same versioned contents, unless the sending
    joblib table supplies its own module reducer. The probe also follows registered metaclass
    reducers. Exact functions and exact-type classes still bypass queue entries.

    It reduces a class and sends or refuses every other object as ``Pickler`` does
    (``_cloudpickle_class_reduce``, ``_reduce_other_object``), but keeps pickle's error for a
    value that a function it sends by value reads directly, also one that a function of a class
    it sends by value captures (``_refuses_unsendable_reads``). Without a joblib queue entry, a
    text file open for update keeps ``_refuse_file_open_for_update``'s ``TypeError``."""

    # A stage's pool sends what it does: a file open for update that a task reads keeps the
    # refusal that says to pass its path, and a lock keeps pickle's own, as the stage's code made
    # neither for the pool.
    _refuses_unsendable_reads: ClassVar[bool] = False

    # The id of the root ``dump_checked_root`` dumps, until ``reducer_override`` meets that root or
    # the dump ends: an id only, so the pickler holds no root object.
    _checked_root: int | None = None

    def __init__(
        self, file: io.BytesIO, forking_table: _DispatchTable, *, queue_first: bool
    ) -> None:
        defaults = {
            **Pickler.dispatch_table,
            **_JOB_REDUCERS,
            # For _SubclassProbe; the module override otherwise runs before this table.
            _stdlib_types.ModuleType: _reduce_module,
            io.TextIOWrapper: _reduce_text_file,
        }
        # C reads this table at initialization. Only joblib's actual sending entries win over
        # the defaults; updating preserves each mode's existing values and key order.
        if queue_first:
            self._queue_table = forking_table
            defaults.update(forking_table)
            self.dispatch_table = defaults
        else:
            forking_reducers = dict(forking_table)
            # ForkingPickler's reducer of a partial drops its __dict__; pickle's own keeps it.
            forking_reducers.pop(functools.partial, None)
            forking_reducers.update(defaults)
            self.dispatch_table = forking_reducers
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)

    @override
    def reducer_override(self, obj: object) -> object:
        if id(obj) == self._checked_root:
            # The outer override resolved this root's queue policy, and a second lookup could
            # hash its metaclass again. Every other object keeps the policy.
            self._checked_root = None
        else:
            reduced = _queue_reducer_override(obj, self._queue_table)
            if reduced is not NotImplemented:
                return reduced
        return super().reducer_override(obj)

    def dump_checked_root(self, obj: object) -> None:
        """Dump ``obj``, whose own queue policy the outer override has resolved
        (``_forking_reducer_override``), skipping that lookup for ``obj`` alone. It matches
        ``obj`` by its id, which it keeps only until ``reducer_override`` meets ``obj`` or this
        dump ends. The dump also ends unmatched where ``obj`` never reaches ``reducer_override``
        (an exact ``list``, ``dict`` or ``tuple``, or an object this pickler's memo holds) or
        where it raises, so no id outlives it into a later dump of this pickler."""
        self._checked_root = id(obj)
        try:
            self.dump(obj)
        finally:
            self._checked_root = None

    @override
    def _dynamic_function_reduce(self, func: _stdlib_types.FunctionType) -> tuple[object, ...]:
        """``Pickler``'s reduce of ``func``, which cloudpickle sends by value, except where
        ``func`` has a module version (``_module_version``): then ``func`` loads into the
        namespace of that version in the loading process (``_make_function_in_namespace``) and
        adds to it only the globals it lacks (``_set_function_state``), as the functions of an
        imported module share its dictionary. So a global that a pool's initializer sets is the
        one its tasks read, one that a task sets is the one the child's next task reads, and a
        function that a pool returns to a worker's job reads the values the job's own code set.
        Either way a reduce of another form than ``_FunctionReduce`` raises
        ``pickle.PicklingError`` (``_cloudpickle_function_reduce``)."""
        version = _module_version(func.__globals__)
        if version is None:
            return super()._dynamic_function_reduce(func)
        _, (code, base_globals, name, argdefs, closure), state, listitems, dictitems, _ = (
            _cloudpickle_function_reduce(self, self._bindings, func)
        )
        return (
            _make_function_in_namespace,
            (version, code, base_globals, name, argdefs, closure),
            state,
            listitems,
            dictitems,
            _set_function_state,
        )

    @override
    def _module_object_reduce(self, module: _stdlib_types.ModuleType) -> tuple[object, ...]:
        """The reduce ``_reduce_module`` gives ``module`` where it has a module version
        (``_module_version``), which loads it as the module of that version in the loading
        process, even where ``sys.modules`` holds another module of its name, each of its
        attributes named through the module (``_Bindings.add_namespace``; this pickler keeps no
        direct reads, ``_refuses_unsendable_reads``, so it takes no function's reads here); else
        ``Pickler``'s."""
        namespace = _MODULE_DICT(module)
        version = _module_version(namespace)
        if version is None:
            return super()._module_object_reduce(module)
        self._bindings.add_namespace(version[0], namespace)
        return _reduce_module_of_version(namespace, version)


# A module version: the module's name and the coordinator's record of its code
# (``loaded_source.coordinator_record``).
type _ModuleVersion = tuple[str, str]


class _Reached(TypedDict):
    """The namespace and the module of each module version that a job's own code holds, by
    version (``_code_reached``)."""

    namespaces: dict[_ModuleVersion, dict[str, object]]
    modules: dict[_ModuleVersion, _stdlib_types.ModuleType]


# The module this process keeps for each module version where it is not a worker
# (``_kept_module``), as in a pool's child: its dictionary is the namespace that the version's
# functions sent by value load into (``_make_function_in_namespace``), and the version's module
# sent by value loads as it (``_module_of_version``). Per process, as ``sys.modules`` is, rather
# than a context variable or a parameter: a pool's child loads its initializer and each of its
# tasks in a separate unpickle, and nothing but the process links them, as nothing but
# ``sys.modules`` links two imports of one module.
_MODULES: Final = dict[_ModuleVersion, _stdlib_types.ModuleType]()


@final
class _Job:
    """The namespace and the module of each module version during one job of a worker
    (``_job_scope``), whose sent stage info is ``stage_info``: the globals dict that the job's own
    code of the version runs in and the job's own copy of the version's module, found in what the
    coordinator sent the first time a load asks for either (``_code_reached``, which says what it
    does not find); else a module made for the job, whose dictionary is the version's namespace
    where the job's code holds no function of the version. So what a stage's pool returns reads
    the stage's current module values, and so does an instance the stage built once the methods
    of its class load back. The coordinator's ``Pickler`` loads the job's copy of a module and the
    functions of it that the job's code holds on one dictionary, so where both are found, the
    version's namespace is the dictionary of its module."""

    def __init__(self, stage_info: Mapping[str, object]) -> None:
        self._stage_info = stage_info
        self._made = dict[_ModuleVersion, _stdlib_types.ModuleType]()

    @functools.cached_property
    def _reached(self) -> _Reached:
        """The namespaces and modules of the job's own code (``_code_reached``), found once, as
        a load first asks: most jobs load nothing a pool sends back. Two threads loading at once
        may both find them, the same objects."""
        return _code_reached(self._stage_info)

    def namespace(self, version: _ModuleVersion) -> dict[str, object]:
        """The namespace of ``version`` during the job."""
        namespace = self._reached["namespaces"].get(version)
        return _MODULE_DICT(self._made_module(version)) if namespace is None else namespace

    def module(self, version: _ModuleVersion) -> _stdlib_types.ModuleType:
        """The module of ``version`` during the job."""
        module = self._reached["modules"].get(version)
        return self._made_module(version) if module is None else module

    def _made_module(self, version: _ModuleVersion) -> _stdlib_types.ModuleType:
        """The module made for the job for ``version``, made where the job has none yet."""
        made = self._made.get(version)
        if made is None:
            # Another thread of this process may have made one since the lookup.
            made = self._made.setdefault(version, _empty_module(version[0]))
        return made


# The job this process runs while ``_job_scope`` runs one, else None. Process state, as
# ``_MODULES`` is: a stage's pool loads what its children send back in a thread the pool starts,
# which no context variable of the stage reaches. Unless a stop reached the stage,
# ``worker._wait_for_stage_pools`` finishes supported pool work and joins unowned children
# before the job ends; unowned daemon children are terminated, then joined. Its four limits are
# documented in docs/architecture/execution.md. Within those limits, each such load belongs to
# the job that runs. A pool's ``fork`` child copies the job and never runs its end, so for its
# life what it loads goes into that job's namespaces and modules, which hold a module copy and
# its functions on one dictionary (``_Job``). A function of a module without a version, such as
# one made at run time, loads into none of them but into a namespace of its own at each load
# (docs/architecture/execution.md, "Module globals in a stage's pool").
_job: _Job | None = None


@contextlib.contextmanager
def _job_scope(stage_info: Mapping[str, object]) -> Generator[None]:
    """Run the block as a job whose sent stage info is ``stage_info`` (``_Job``); the block's end,
    however it ends, drops everything found or made for the job."""
    global _job
    _job = _Job(stage_info)
    try:
        yield
    finally:
        _job = None


def execute_stage_as_job(
    stage_name: str,
    stage_info: worker.WorkerStageInfo,
    cache_dir: pathlib.Path,
    output_queue: mp.Queue[OutputMessage],
) -> StageResult:
    """What a worker runs for each stage, which the engine submits as a ``StageCall`` that loads as
    this function there: ``worker.execute_stage``, run as a job of the worker whose sent stage info
    is ``stage_info`` (``_job_scope``)."""
    with _job_scope(stage_info):
        return worker.execute_stage(stage_name, stage_info, cache_dir, output_queue)


@final
class StageCall:
    """Keep one submission's sending refusal in the parent, never in the worker's pickle."""

    __slots__ = ("refusal",)

    def __init__(self) -> None:
        self.refusal: str | None = None

    def __call__(
        self,
        stage_name: str,
        stage_info: worker.WorkerStageInfo,
        cache_dir: pathlib.Path,
        output_queue: mp.Queue[OutputMessage],
    ) -> StageResult:
        return execute_stage_as_job(stage_name, stage_info, cache_dir, output_queue)

    @override
    def __reduce__(self) -> tuple[typing.Callable[..., object], tuple[str, str]]:
        return _load_reference, (__name__, execute_stage_as_job.__qualname__)

    def refusal_for(self, error: Exception) -> Exception:
        """Select this submission's refusal only for a sending pickle failure."""
        if isinstance(error, pickle.PicklingError) and self.refusal is not None:
            return exceptions.UnsendableValueError(self.refusal)
        return error


def _of_type[T](obj: object, kind: type[T]) -> typing.TypeIs[T]:
    """Whether ``obj``'s type is ``kind`` or a subclass of it, judged by its type alone, never by
    ``isinstance`` (a class pattern of ``match``): where the type does not match, ``isinstance``
    reads ``obj.__class__`` through the object's own ``__getattribute__``, which a lazy proxy (a
    ``lazy_object_proxy.Proxy``) answers by loading its target, so a target that fails to load
    fails the pickle or the load that asked."""
    return issubclass(type(obj), kind)


# A reader of a C member: the ``__get__`` of a ``member_descriptor``, which reads the member from
# an object of the type that owns it (its ``__objclass__``) or of any subclass of it, in C.
type _MemberRead = typing.Callable[[object], object]

# The C members that ``_code_reached`` reads, each through the descriptor of the base type that
# owns it: read through the object, an attribute would run a ``__getattribute__`` that a subclass
# defines, as ``importlib.util._LazyModule``'s, which loads its module there, or that a class's
# metaclass defines. This module reads the dictionary of each module it keeps, makes or sends
# through ``_MODULE_DICT``: a module this process keeps for a version (``_MODULES``) or makes for a
# job (``_Job``) loads back to a task or a stage, which can set its ``__class__`` to a ``ModuleType``
# subclass whose ``__dict__`` runs code.
_MODULE_DICT: Final = cast(
    "typing.Callable[[object], dict[str, object]]",
    vars(_stdlib_types.ModuleType)["__dict__"].__get__,
)
# A class's namespace, which ``type`` keeps as an exact ``dict``, and its bases, which a stage can
# give ``type`` or set as a subclass of ``tuple``.
_CLASS_DICT: Final = cast(
    "typing.Callable[[type], Mapping[str, object]]", vars(type)["__dict__"].__get__
)
_CLASS_BASES: Final = cast(
    "typing.Callable[[type], tuple[type, ...]]", vars(type)["__bases__"].__get__
)
_CLASS_MRO: Final = cast("typing.Callable[[type], tuple[type, ...]]", vars(type)["__mro__"].__get__)
# A missing native instance-dictionary descriptor proves absence only at a zero storage offset.
_CLASS_DICTOFFSET: Final = cast(
    "typing.Callable[[type], int]", vars(type)["__dictoffset__"].__get__
)
# A class's names, module and flags, read through ``type``'s own descriptors, which no metaclass's
# ``__getattribute__`` answers (``_type_name``, ``_refusal_message``).
_CLASS_NAME: Final = cast("typing.Callable[[type], str]", vars(type)["__name__"].__get__)
_CLASS_QUALNAME: Final = cast("typing.Callable[[type], str]", vars(type)["__qualname__"].__get__)
_CLASS_MODULE: Final = cast("typing.Callable[[type], object]", vars(type)["__module__"].__get__)
_CLASS_FLAGS: Final = cast("typing.Callable[[type], int]", vars(type)["__flags__"].__get__)
# ``Py_TPFLAGS_IMMUTABLETYPE`` and ``Py_TPFLAGS_HEAPTYPE``: of a class a class statement makes,
# only the latter, and its C ``tp_name`` is its ``__name__``.
_IMMUTABLE_TYPE: Final = 1 << 8
_HEAP_TYPE: Final = 1 << 9
_METHOD_FUNC: Final = cast("_MemberRead", vars(_stdlib_types.MethodType)["__func__"].__get__)
_METHOD_SELF: Final = cast("_MemberRead", vars(_stdlib_types.MethodType)["__self__"].__get__)
_STATICMETHOD_FUNC: Final = cast("_MemberRead", vars(staticmethod)["__func__"].__get__)
_CLASSMETHOD_FUNC: Final = cast("_MemberRead", vars(classmethod)["__func__"].__get__)
_PROPERTY_FGET: Final = cast("_MemberRead", vars(property)["fget"].__get__)
_PROPERTY_FSET: Final = cast("_MemberRead", vars(property)["fset"].__get__)
_PROPERTY_FDEL: Final = cast("_MemberRead", vars(property)["fdel"].__get__)
_PARTIAL_FUNC: Final = cast("_MemberRead", vars(functools.partial)["func"].__get__)
_PARTIAL_ARGS: Final = cast(
    "typing.Callable[[object], tuple[object, ...]]", vars(functools.partial)["args"].__get__
)
_PARTIAL_KEYWORDS: Final = cast(
    "typing.Callable[[object], dict[str, object]]", vars(functools.partial)["keywords"].__get__
)
# ``dict``'s own ``values``, ``items``, iteration, ``get`` and membership, and ``tuple``'s own
# iteration, typed for the receivers here: a dictionary that a stage hands over (a function's
# globals, keyword defaults or attributes, an instance's ``__dict__``) can be a subclass of
# ``dict``, and a function's closure or defaults a subclass of ``tuple``, whose own methods
# would run its code.
_DICT_VALUES: Final = cast("typing.Callable[[object], Iterable[object]]", dict.values)
_DICT_ITEMS: Final = cast("typing.Callable[[object], Iterable[tuple[object, object]]]", dict.items)
_DICT_KEYS: Final = cast("typing.Callable[[object], Iterable[object]]", dict.__iter__)
_DICT_GET: Final = cast("typing.Callable[[dict[str, object], str], object]", dict.get)
_DICT_CONTAINS: Final = cast("typing.Callable[[object, object], bool]", dict.__contains__)
_CLOSURE_CELLS: Final = cast(
    "typing.Callable[[tuple[_stdlib_types.CellType, ...]], Iterable[_stdlib_types.CellType]]",
    tuple.__iter__,
)
_TUPLE_ITEMS: Final = cast(
    "typing.Callable[[tuple[object, ...]], Iterable[object]]", tuple.__iter__
)


def _type_name(kind: type) -> str:
    """``kind``'s C ``tp_name``, by which the C pickler's messages name a type: the ``__name__`` of
    a class a class statement made, else its module and name unless the module is ``builtins``,
    each read through ``type``'s own descriptors."""
    name = _CLASS_NAME(kind)
    flags = _CLASS_FLAGS(kind)
    if flags & _HEAP_TYPE and not flags & _IMMUTABLE_TYPE:
        return name
    module = _CLASS_MODULE(kind)
    return name if module == "builtins" else f"{module}.{name}"


def _namespace_name(namespace: dict[str, object]) -> str | None:
    """The ``__name__`` that ``namespace``, a function's globals or a module's dictionary, holds,
    as an exact ``str``, or None where it holds no ``str`` there. It is read with ``dict``'s own
    ``get`` (``_DICT_GET``), so no ``get`` of a ``dict`` subclass that a stage built a function
    over runs, and copied with ``str.__str__``, so no ``__hash__`` or ``__eq__`` of a ``str``
    subclass runs where ``sys.modules`` and the coordinator's records look the name up.
    ``dict.get`` still compares ``"__name__"`` with a stored key of the same hash by that key's
    ``__eq__``, as every lookup of that name in the namespace does."""
    name = _DICT_GET(namespace, "__name__")
    return str.__str__(name) if _of_type(name, str) else None


def _imported_namespace(namespace: dict[str, object]) -> bool:
    """Whether ``namespace`` is the dictionary of the module ``sys.modules`` holds by its
    ``__name__`` (``_namespace_name``): one this process made at run time or imported from its
    file."""
    name = _namespace_name(namespace)
    imported = None if name is None else sys.modules.get(name)
    return _of_type(imported, _stdlib_types.ModuleType) and _MODULE_DICT(imported) is namespace


def _module_version(namespace: dict[str, object]) -> _ModuleVersion | None:
    """The module version of ``namespace``, a function's globals or a module's dictionary, where
    ``_JobPickler`` sends it: None where it is the dictionary of the module ``sys.modules`` holds by
    its ``__name__`` (``_imported_namespace``), which can be newer than the coordinator's record of
    it; else the version whose module in this process has ``namespace`` as its dictionary
    (``_MODULES``), so a pool's child sends on the version it got; else its module's name and this
    worker's coordinator record of that module, which a worker's job's own code and what it loads
    during a job have; else None."""
    name = _namespace_name(namespace)
    if name is None or _imported_namespace(namespace):
        return None
    # A snapshot, which ``tuple`` builds in C under the GIL: a pool's result thread in this process
    # can unpickle a function or a module of another version, and so add one, meanwhile.
    for version, module in tuple(_MODULES.items()):
        if _MODULE_DICT(module) is namespace:
            return version
    record = loaded_source.coordinator_record(name)
    return None if record is None else (name, record)


# The objects ``_code_reached`` passes over without recording them, as none holds another object:
# a long list of numbers in a stage's params costs it one step a number, not an entry each in its
# record of what it visited. By the ids of their types, as ``_code_reached`` records each class it
# meets by its id: a set or a dictionary that held the class would call its metaclass's
# ``__hash__``, which a stage can define.
_LEAVES: Final[frozenset[int]] = frozenset(
    map(id, (_stdlib_types.NoneType, bool, int, float, complex, str, bytes))
)

# Base readers bypass Python iteration methods on container subclasses.
_COLLECTION_READERS: Final = cast(
    "tuple[tuple[type, typing.Callable[[object], Iterable[object]]], ...]",
    (
        (list, list.__iter__),
        (tuple, tuple.__iter__),
        (set, set.__iter__),
        (frozenset, frozenset.__iter__),
        (collections.deque, collections.deque.__iter__),
    ),
)


def _code_reached(sent: object) -> _Reached:
    """Find the job-owned namespaces and module copies in sent stage info.

    Record the first namespace and module found for each version (``_module_version``).
    Follow each object's class, function state (``_function_parts``), module copies'
    dictionaries, method and property functions, and partials' functions, arguments and keywords.
    Follow by-value classes' attributes and bases, and their instances' state
    (``_class_sent_by_value``, ``_instance_parts``).

    Read dict keys and values and list, tuple, set, frozenset and deque elements through base
    implementations, including OrderedDict, defaultdict and other subclasses, among them a
    function's defaults, keyword defaults, attributes, globals and closure and a class's bases:
    no Python iteration override, reader or truth test of a container runs. A class's namespace
    and bases are read through ``type``'s own descriptors and each class is recorded by its id, so
    its metaclass's ``__getattribute__`` and ``__hash__`` do not run for them; the class rule
    (``_class_sent_by_value``, ``_sent_by_value``) still reads a class's ``__module__``,
    ``__qualname__`` and ``__class__`` through its metaclass, as cloudpickle reads them.
    Container subclasses sent by value keep instance-state traversal too. Elements of other
    container families, such as array or library containers outside these six families, are not
    followed. A module-level captured value of such a type requires unsafe fingerprinting.

    Objects of by-reference classes, such as SimpleNamespace and functools.cache wrappers,
    expose no instance state here. Nor does an instance whose classes keep no C descriptor for
    its __dict__, such as a class defining __dict__ without a base descriptor, or a subclass of
    asyncio.Future alone. Visit each object once. Enter neither imported modules nor their
    functions' globals (``_imported_namespace``), but still follow those functions' other state."""
    namespaces = dict[_ModuleVersion, dict[str, object]]()
    modules = dict[_ModuleVersion, _stdlib_types.ModuleType]()
    # By id, beside each object, which keeps that id from going to another object meanwhile.
    seen = dict[int, object]()
    # Each class by its id (``_LEAVES`` says why): ``verdicts`` holds only classes that ``pending``
    # and then ``seen`` hold, and ``descriptors`` keeps each class beside its entry
    # (``_instance_parts``).
    verdicts = dict[int, bool]()
    descriptors = dict[int, tuple[type, fingerprint.InstanceDescriptors]]()
    pending: list[object] = [sent]
    while pending:
        obj = pending.pop()
        cls = type(obj)
        if id(cls) in _LEAVES or id(obj) in seen:
            continue
        seen[id(obj)] = obj
        pending.append(cls)
        # Each object is sorted by its type alone: by ``_of_type`` where its branch reads it as
        # that type, else by ``cls``, where its branch reads it as an exact type or only through
        # C descriptors typed to take any object (``_METHOD_FUNC`` to ``_PARTIAL_KEYWORDS``,
        # ``_instance_parts``).
        if _of_type(obj, _stdlib_types.FunctionType):
            pending.extend(_function_parts(obj))
            version = _module_version(obj.__globals__)
            if version is not None:
                namespaces.setdefault(version, obj.__globals__)
            pending.extend(_entered(obj.__globals__, seen))
        elif _of_type(obj, _stdlib_types.ModuleType):
            namespace = _MODULE_DICT(obj)
            version = _module_version(namespace)
            if version is not None:
                modules.setdefault(version, obj)
            pending.extend(_entered(namespace, seen))
        elif _of_type(obj, type):
            if _class_sent_by_value(obj, verdicts):
                # A snapshot, as in ``_entered``. The bases go as the tuple they are, which the
                # ``tuple`` branch reads.
                pending.extend(tuple(_CLASS_DICT(obj).values()))
                pending.append(_CLASS_BASES(obj))
        elif issubclass(cls, _stdlib_types.MethodType):
            pending.extend((_METHOD_FUNC(obj), _METHOD_SELF(obj)))
        elif issubclass(cls, staticmethod):
            pending.append(_STATICMETHOD_FUNC(obj))
        elif issubclass(cls, classmethod):
            pending.append(_CLASSMETHOD_FUNC(obj))
        elif issubclass(cls, property):
            pending.extend((_PROPERTY_FGET(obj), _PROPERTY_FSET(obj), _PROPERTY_FDEL(obj)))
        elif issubclass(cls, functools.partial):
            pending.append(_PARTIAL_FUNC(obj))
            pending.extend(_PARTIAL_ARGS(obj))
            pending.extend(tuple(_DICT_VALUES(_PARTIAL_KEYWORDS(obj))))
        else:
            if issubclass(cls, dict):
                pending.extend(tuple(_DICT_KEYS(obj)))
                pending.extend(tuple(_DICT_VALUES(obj)))
            else:
                for base, read in _COLLECTION_READERS:
                    if issubclass(cls, base):
                        pending.extend(tuple(read(obj)))
                        break
            if _class_sent_by_value(cast("type", cls), verdicts):
                pending.extend(_instance_parts(obj, descriptors))
            # By-reference instances expose no state: reading their attributes can run
            # library code. Container elements above use only their base implementations.
    return _Reached(namespaces=namespaces, modules=modules)


def _class_sent_by_value(cls: type, verdicts: dict[int, bool]) -> bool:
    """Whether cloudpickle sends ``cls`` by value (``_sent_by_value``), never for a class of
    module ``builtins`` (``_in_builtins``), which ``_forking_reducer_override`` leaves to
    ``ForkingPickler`` too; ``verdicts`` keeps each answer, by the class's id, for the rest of one
    search (``_code_reached``)."""
    verdict = verdicts.get(id(cls))
    if verdict is None:
        verdict = verdicts[id(cls)] = not _in_builtins(cls) and _sent_by_value(cls)
    return verdict


def _instance_parts(
    obj: object, descriptors: dict[int, tuple[type, fingerprint.InstanceDescriptors]]
) -> list[object]:
    """What ``_code_reached`` follows from ``obj``, an instance of a class cloudpickle sends by
    value, besides its class: the values of its ``__dict__`` and of the slots its classes declare,
    read through the C descriptors its classes keep for them (``fingerprint.instance_descriptors``),
    so neither a ``__getattribute__`` or ``__getattr__`` of the class nor a ``__dict__`` property,
    which a lazy proxy can define, runs; ``descriptors`` keeps each class's descriptors for the
    rest of one search, by the class's id beside the class, which keeps that id from going to
    another class meanwhile, as ``seen`` does: a thread can set ``obj.__class__`` after
    ``_code_reached`` read it, so nothing else need hold the class read here."""
    cls = type(obj)
    entry = descriptors.get(id(cls))
    if entry is None:
        entry = descriptors[id(cls)] = (cls, fingerprint.instance_descriptors(cls))
    found = entry[1]
    parts = list[object]()
    if found.dict_descriptor is not None:
        held: object = found.dict_descriptor.__get__(obj, cls)
        if issubclass(type(held), dict):
            # A snapshot, as in ``_entered``.
            parts.extend(tuple(_DICT_VALUES(held)))
    for slot_descriptor in found.slot_descriptors:
        try:
            parts.append(slot_descriptor.__get__(obj, cls))
        except AttributeError:
            # An empty slot.
            continue
    return parts


def _entered(namespace: dict[str, object], seen: dict[int, object]) -> tuple[object, ...]:
    """The values of ``namespace``, a function's globals or a module copy's dictionary, for
    ``_code_reached`` to follow the first time it meets it (``seen``), unless it is the dictionary
    of a module ``sys.modules`` holds by its name (``_imported_namespace``); else none."""
    if id(namespace) in seen or _imported_namespace(namespace):
        return ()
    seen[id(namespace)] = namespace
    # A snapshot, which ``tuple`` builds in C under the GIL: the job's threads can set a global
    # meanwhile.
    return tuple(_DICT_VALUES(namespace))


def _function_parts(func: _stdlib_types.FunctionType) -> list[object]:
    """What ``_code_reached`` follows from ``func`` besides its globals: its defaults, its keyword
    defaults and its attributes, among them the ``__wrapped__`` that ``functools.wraps`` sets, each
    as the container it is, which ``_code_reached`` reads through its base type's own methods; and
    its closure's values, read with ``tuple.__iter__`` (``_CLOSURE_CELLS``). A stage can make each
    of these a subclass of ``tuple`` or ``dict``, whose own iteration, readers or truth test would
    run its code."""
    parts: list[object] = [func.__defaults__, func.__kwdefaults__, vars(func)]
    closure = func.__closure__
    if closure is not None:
        for cell in _CLOSURE_CELLS(closure):
            try:
                parts.append(cell.cell_contents)
            except ValueError:
                # An empty cell: a variable of the enclosing function not bound yet.
                continue
    return parts


def _empty_module(name: str) -> _stdlib_types.ModuleType:
    """A new module of ``name`` whose dictionary holds nothing yet."""
    module = _stdlib_types.ModuleType(name)
    # ``ModuleType`` also sets ``__doc__``, ``__package__``, ``__loader__`` and ``__spec__`` to
    # None, which would count as held and keep out the values a load carries for them.
    _MODULE_DICT(module).clear()
    return module


def _kept_module(version: _ModuleVersion) -> _stdlib_types.ModuleType:
    """The module this process keeps for ``version`` (``_MODULES``), made empty where it keeps
    none yet."""
    module = _MODULES.get(version)
    if module is None:
        # Another thread of this process may have made one since the lookup.
        module = _MODULES.setdefault(version, _empty_module(version[0]))
    return module


def _namespace_of_version(version: _ModuleVersion) -> dict[str, object]:
    """The namespace that a function of ``version`` sent by value loads into in this process:
    during a job, the job's (``_Job.namespace``); in a worker outside a job, a new one, which it
    keeps nowhere; in any other process, such as a pool's child, the dictionary of the module it
    keeps for the version (``_kept_module``). A worker is a process that holds the coordinator's
    records (``loaded_source.is_worker``), which a pool's ``spawn`` or ``forkserver`` child does
    not."""
    job = _job
    if job is not None:
        namespace = job.namespace(version)
    elif loaded_source.is_worker():
        namespace = dict[str, object]()
    else:
        namespace = _MODULE_DICT(_kept_module(version))
    return namespace


def _module_of_version(version: _ModuleVersion) -> _stdlib_types.ModuleType:
    """The module that a module of ``version`` sent by value loads as in this process: during a
    job, the job's (``_Job.module``); in a worker outside a job, a new one, which it keeps
    nowhere; in any other process, the one it keeps for the version (``_kept_module``), as
    ``_namespace_of_version`` says."""
    job = _job
    if job is not None:
        module = job.module(version)
    elif loaded_source.is_worker():
        module = _empty_module(version[0])
    else:
        module = _kept_module(version)
    return module


def _names_not_held(sent: dict[str, object], namespace: Container[str]) -> dict[str, object]:
    """The entries of ``sent``, what a load carries for its module version's namespace, whose names
    ``namespace``, the live namespace the load sets them in, lacks. A load sets only these, so a
    global that an earlier load added, or that a function has set since, as a pool's initializer
    sets one its tasks read, keeps its value, as in an imported module, rather than take the value
    the sender held."""
    return {name: value for name, value in sent.items() if name not in namespace}


def _is_function_reduce(reduced: tuple[object, ...]) -> typing.TypeGuard[_FunctionReduce]:
    """Whether ``reduced`` has the form of ``_FunctionReduce``, with cloudpickle's own builder and
    state setter, whose arguments ``_make_function_in_namespace`` reads and whose state
    ``_set_function_state`` reads."""
    if (
        len(reduced) != 6
        or reduced[0] is not _MAKE_FUNCTION
        or reduced[5] is not _FUNCTION_SETSTATE
    ):
        return False
    args = reduced[1]
    arguments = cast("tuple[object, ...]", args) if isinstance(args, tuple) else ()
    return len(arguments) == 5 and isinstance(arguments[1], dict)


def _make_function_in_namespace(
    version: _ModuleVersion,
    code: _stdlib_types.CodeType,
    base_globals: dict[str, object],
    name: str | None,
    argdefs: tuple[object, ...] | None,
    closure: tuple[_stdlib_types.CellType, ...] | None,
) -> _stdlib_types.FunctionType:
    """cloudpickle's ``_make_function`` with the namespace of ``version`` in this process
    (``_namespace_of_version``) in place of a new namespace, whoever sent the function, given the
    names of ``base_globals``, the module attributes cloudpickle sends with a function
    (``__package__``, ``__name__``, ``__path__``, ``__file__``), that it lacks
    (``_names_not_held``)."""
    namespace = _namespace_of_version(version)
    namespace.update(_names_not_held(base_globals, namespace))
    return _MAKE_FUNCTION(code, namespace, name, argdefs, closure)


def _set_function_state(func: _stdlib_types.FunctionType, state: _FunctionState) -> None:
    """cloudpickle's ``_function_setstate`` for a function loaded into its module version's
    namespace, given only the globals that namespace lacks (``_names_not_held``)."""
    func_dict, slot_state = state
    sent = cast("dict[str, object]", slot_state["__globals__"])
    missing = _names_not_held(sent, func.__globals__)
    _FUNCTION_SETSTATE(func, (func_dict, {**slot_state, "__globals__": missing}))


# ``tuple[Any, ...]``, as for ``_reduce_text_file``: typeshed declares no dispatch table's reduce
# value with a state setter.
def _reduce_module(module: _stdlib_types.ModuleType) -> tuple[Any, ...]:
    """The default module reducer in ``_JobPickler``'s table, used by ``_SubclassProbe`` too
    unless the sending joblib queue registers its own module reducer: cloudpickle's
    (``_module_reduce``), which sends a module by name or by value by the rule
    ``_module_sent_by_value`` restates and makes a new module at each load of one it sends by
    value, except where ``module`` has a module version (``_module_version``). Then it gives the
    form ``_JobPickler`` gives such a module (``_reduce_module_of_version``): it goes by value
    even where ``sys.modules`` holds
    another module of its name (one a stage body imported), and loads as the module of that
    version in the loading process (``_module_of_version``): in a pool's child, the one whose
    dictionary the version's functions load into, so an initializer and a task sent apart whose
    globals hold a project module read and set one module, as in an imported program; during a
    worker's job, the job's own copy of it. Its contents go in the state for
    ``_set_module_contents`` to set once they have unpickled, as pickle memoizes the module before
    its state, so a reference among them to the module loads as it."""
    namespace = _MODULE_DICT(module)
    version = _module_version(namespace)
    if version is None:
        return _MODULE_REDUCE(module)
    return _reduce_module_of_version(namespace, version)


def _reduce_module_of_version(
    namespace: dict[str, object], version: _ModuleVersion
) -> tuple[object, ...]:
    """The reduce of a module whose dictionary is ``namespace`` and that has the module version
    ``version`` (``_reduce_module``, ``_JobPickler._module_object_reduce``): it loads as the
    module of that version in the loading process (``_module_of_version``), and its contents
    (``_module_contents``) go in the state for ``_set_module_contents``."""
    return (
        _module_of_version,
        (version,),
        _module_contents(namespace),
        None,
        None,
        _set_module_contents,
    )


def _module_contents(namespace: dict[str, object]) -> dict[str, object]:
    """The contents with which a module whose dictionary is ``namespace`` goes by value, as
    cloudpickle's ``_module_reduce`` (3.1.2) makes them: ``state = obj.__dict__.copy();
    state.pop("__builtins__", None)``. Each state setter of such a module sets ``__builtins__``
    again."""
    contents = namespace.copy()
    contents.pop("__builtins__", None)
    return contents


def _set_module_contents(module: _stdlib_types.ModuleType, contents: dict[str, object]) -> None:
    """The state setter of a module ``_reduce_module_of_version`` loads as its version's module:
    set on ``module`` each name of ``contents``, the sent module's, that its dictionary lacks as
    they are set (``_names_not_held``), as ``_set_function_state`` does, and ``__builtins__`` as
    cloudpickle's ``dynamic_subimport`` sets it. A name the dictionary holds keeps its value: one
    that a pool's initializer set before the message, and one that a function of the version loaded
    earlier in the message added, which carries the module's value, as its sender holds the module
    and its functions on one dictionary."""
    namespace = _MODULE_DICT(module)
    namespace.update(_names_not_held(contents, namespace))
    namespace["__builtins__"] = builtins.__dict__


# ``tuple[Any, ...]``, a tuple of any length, fits each tuple form typeshed declares for a dispatch
# table's reduce value (``pickle.Pickler.dispatch_table``), the form cloudpickle's reduce takes.
def _reduce_text_file(file: io.TextIOWrapper) -> str | tuple[Any, ...]:
    """``_JobPickler``'s reduce of ``file``: the reduce of a copy of it made here, but for a mode
    holding ``+``, which raises ``TypeError`` (``_refuse_file_open_for_update``), since writes to
    the copy would be lost without an error, and for the files cloudpickle's reduce, from its
    ``Pickler.dispatch_table``, gets as they are. A file held in what this pickler sends by value
    (a function's global, a class attribute, a module's dictionary) reaches this table, never
    ``_forking_reducer_override``, whose ``PicklingError`` naming what it sent then holds that
    ``TypeError`` in its message, and as its cause where it is raised. The override refuses a file
    that ``ForkingPickler`` meets itself before it pickles it, so that ``TypeError`` comes alone.

    The copy, an ``io.StringIO`` with the file's ``name``, is the file's whole decoded text at the
    character the sender had read to, since a ``StringIO`` is sought by character and the file's
    ``tell()`` is an opaque number that need not count characters, and it splits lines as the file
    does (``_copy_splitting_as``): cloudpickle seeks its copy to that number, which can be too
    large for ``StringIO.seek``, and gives it the default ``newline``. The copy is made from the
    lines the file's own ``readline()`` gives from its start, where ``tell()`` is 0, and from
    where the sender had read to (``_lines_read``), and goes with its own reduce (``_file_copy``).
    A file with no ``name`` or no ``mode`` (over an in-memory buffer or a ``subprocess`` pipe), a
    closed file, a standard stream, a file not open for reading, a tty and a file with no
    ``tell()`` go to cloudpickle as they are: it sends ``sys.stdout`` and ``sys.stderr`` by
    reference and refuses the rest, so no copy comes of them, and seeking an open one would only
    flush its buffer, move a descriptor's offset that another process can share, or drop the input
    a tty has buffered."""
    _refuse_file_open_for_update(file)
    cloudpickle_reduce = Pickler.dispatch_table[io.TextIOWrapper]
    if (
        not hasattr(file, "name")
        or not hasattr(file, "mode")
        or file.closed
        or file in (sys.stdin, sys.stdout, sys.stderr)
        or not file.readable()
        or file.isatty()
    ):
        return cloudpickle_reduce(file)
    try:
        cookie = file.tell()
    except OSError:
        # A file that is not seekable (a pipe) or that ``next()`` is iterating has no ``tell()``;
        # cloudpickle refuses it.
        return cloudpickle_reduce(file)
    copy = _copy_splitting_as(*_lines_read(file, cookie))
    if copy is None:
        raise pickle.PicklingError(
            f"Pivot cannot copy {file!r}: no newline mode it knows splits the file's text into the "
            + "lines its readline() gives."
        )
    copy.name = file.name
    return _file_copy, (copy,)


def _file_copy(copy: io.StringIO) -> io.StringIO:
    """The copy of a text file that ``_reduce_text_file`` sends, which pickle loads with the
    copy's own reduce: pickle refuses a reduce of the file in that form, as it names the class of
    the object it makes, ``io.StringIO``, which is not the file's."""
    return copy


def _lines_read(file: io.TextIOWrapper, cookie: int) -> tuple[str, list[int], list[int]]:
    """The whole decoded text of ``file``, a text file open for reading at ``cookie`` (its
    ``tell()``), the lengths of the lines its ``readline()`` gives from its start and the lengths
    of those it gives from ``cookie``, where the file is left. Only the text and the lengths
    outlast the call: the file can be large. An ``OSError`` raises ``pickle.PicklingError`` naming
    the file, as cloudpickle refuses a file that cannot be read."""
    try:
        try:
            file.seek(0)
            lines = list(iter(file.readline, ""))
            file.seek(cookie)
            rest_lengths = [len(line) for line in iter(file.readline, "")]
        finally:
            file.seek(cookie)
    except OSError as error:
        raise pickle.PicklingError(
            f"Cannot pickle file {file.name} as it cannot be read"
        ) from error
    return "".join(lines), [len(line) for line in lines], rest_lengths


# The ``newline`` modes ``_copy_splitting_as`` tries, in order. A file opened with ``newline=None``
# translates each line ending to ``"\n"`` as it reads, so ``"\n"`` serves it.
_COPY_NEWLINES: Final = ("\n", "", "\r", "\r\n")


def _copy_splitting_as(
    text: str, line_lengths: list[int], rest_lengths: list[int]
) -> io.StringIO | None:
    """An ``io.StringIO`` of ``text``, a text file's whole decoded text, at the character where
    the file's rest starts, whose ``readline()`` gives lines of the lengths ``line_lengths`` from
    its start and of the lengths ``rest_lengths`` from there, as the file's own ``readline()`` gave
    them from its start and from where the sender had read to (``_lines_read``): with the first
    ``newline`` of ``_COPY_NEWLINES`` that splits ``text`` so both ways, since ``TextIOWrapper``
    keeps its own private. Lengths suffice while the file is unchanged: the lines ``readline()``
    gives join into the text it reads, so two splits of one text into lines of the same lengths
    are the same lines, and the file's rest, read from the ``tell()`` the sender had, is the end
    of its text. None where no mode splits it so."""
    # ``max`` keeps ``seek`` off a negative position. A file changed between the reads can still
    # pass the checks below, so its copy can start elsewhere than where the sender had read to.
    start = max(0, len(text) - sum(rest_lengths))
    for newline in _COPY_NEWLINES:
        if newline in {"\n", ""}:
            # Under these modes the constructor keeps ``text`` as it is, in one copy.
            copy = io.StringIO(text, newline=newline)
        else:
            copy = io.StringIO(newline=newline)
            # ``__setstate__``, with which pickle restores a ``StringIO``, keeps ``text`` as it is,
            # where the constructor turns its ``"\n"`` into ``"\r"`` or ``"\r\n"``, at the cost of
            # a second copy while it runs.
            copy.__setstate__((text, newline, 0, None))  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType] - typeshed declares no StringIO.__setstate__
        if all(len(copy.readline()) == length for length in line_lengths):
            copy.seek(start)
            if all(len(copy.readline()) == length for length in rest_lengths):
                copy.seek(start)
                return copy
        # Closing frees its buffer before the next mode's copy is made: the text can be large.
        copy.close()
    return None


def _refuse_file_open_for_update(file: io.TextIOWrapper) -> None:
    """Raise ``TypeError`` where ``file``'s mode holds ``+`` (``_reduce_text_file``), unless
    ``file`` is ``sys.stdin``, ``sys.stdout`` or ``sys.stderr``, which keep cloudpickle's handling:
    it sends the last two by name and refuses the first. A text file with no ``mode`` (over an
    in-memory buffer or a ``subprocess`` pipe) is left to cloudpickle, which refuses it."""
    if file in (sys.stdin, sys.stdout, sys.stderr):
        return
    mode = getattr(file, "mode", "")
    if "+" in mode:
        raise TypeError(
            f"Can't send the open file {file.name!r} (mode {mode!r}) to another process: that "
            + "process's writes would go to an in-memory copy. Pass its path instead."
        )


def _dumps_by_value(obj: object, forking_table: _DispatchTable, *, queue_first: bool) -> bytes:
    """Pickle ``obj`` by value with the sending pool's table and its reducer precedence. The outer
    override has resolved ``obj``'s own queue policy (``_JobPickler.dump_checked_root``); nested
    objects and subclass probes still follow it."""
    buffer = io.BytesIO()
    _JobPickler(buffer, forking_table, queue_first=queue_first).dump_checked_root(obj)
    return buffer.getvalue()


def _load_by_value(data: bytes) -> object:
    """Load what ``_dumps_by_value`` made after installing the pool overrides, so this process
    can send the code it loaded by value in turn, including through joblib's result queue."""
    _install_forking_override()
    joblib_pool = sys.modules.get("joblib.pool")
    if joblib_pool is not None:
        # The spawned child has rebuilt its queues; their send closures make a pickler per result.
        joblib_pool.CustomizablePickler.reducer_override = _forking_reducer_override
    return pickle.loads(data)


@final
class _WorkerPopen(loky.backend.popen_loky_posix.Popen):
    """loky's POSIX ``Popen`` for ``_WorkerProcess``, with a ``_launch`` that hands the worker its
    bootstrap through a file and blocks the stop signals only across the fork and exec.

    loky's ``_launch`` pickles the bootstrap (the preparation data, with ``sys.path``, and the
    process object, with ``_init_worker``'s arguments, which carry the user-code digests), starts
    the worker, then writes the bootstrap into a pipe that the worker reads only once its
    interpreter has started. A bootstrap larger than the pipe holds blocks that write, in
    whichever thread starts the worker (the engine submits on its event loop), for as long as the
    worker's start takes: a slow or stuck ``sitecustomize`` or ``.pth`` hook, an import from
    remote storage. Pivot cannot handle a stop meanwhile. This launch writes the bootstrap to an
    anonymous temporary file before it starts the worker and passes that file as the ``--pipe`` of
    loky's unchanged entry point, so nothing waits for the worker to read it. A failure to write
    the file fails the start; it never falls back to the pipe. The worker reads the file from
    offset 0 through the file description both processes share, and this process neither reads
    nor writes it after the fork.

    SIGTERM and SIGINT (``worker.STOP_SIGNALS``) are blocked across ``fork_exec`` alone, so the
    worker starts with both blocked (``_WorkerProcess``) and the starting thread's mask is its
    own before and after. The rest is loky's: the sentinel pipe, the fds the worker keeps (both
    resource trackers' and those that reducers add through ``duplicate_for_child`` while the
    bootstrap is pickled) and the sentinel's finalizer.

    It adapts loky's private launch: ``popen_loky_posix.Popen._launch`` and that module's child
    entry point, which reads the bootstrap from ``--pipe`` (``loky/backend/popen_loky_posix.py``),
    ``spawn.get_preparation_data``, ``reduction.dump``, ``reduction._mk_inheritable``,
    ``fork_exec.fork_exec`` and ``resource_tracker._resource_tracker.getfd``. Read them, and the
    internals ``_WorkerProcess`` and ``_WorkerContext`` name, in a new loky release before
    widening ``loky>=3.5.6,<3.8``.
    """

    @override
    def _launch(self, process_obj: loky.backend.process.LokyProcess) -> None:
        tracker_fd = loky.backend.resource_tracker._resource_tracker.getfd()  # pyright: ignore[reportPrivateUsage] - loky's launch passes this tracker's fd
        mk_inheritable = loky.backend.reduction._mk_inheritable  # pyright: ignore[reportPrivateUsage] - loky's launch marks the worker's fds with it
        with tempfile.TemporaryFile() as bootstrap:
            multiprocessing.context.set_spawning_popen(self)
            try:
                prep_data = loky.backend.spawn.get_preparation_data(
                    process_obj.name, getattr(process_obj, "init_main_module", True)
                )
                loky.backend.reduction.dump(prep_data, bootstrap)
                loky.backend.reduction.dump(process_obj, bootstrap)
            finally:
                multiprocessing.context.set_spawning_popen(None)
            bootstrap.flush()
            bootstrap.seek(0)
            parent_r, child_w = os.pipe()
            try:
                cmd_python = [
                    sys.executable,
                    "-m",
                    # loky names its own ``self.__module__``, which is this module for a subclass.
                    loky.backend.popen_loky_posix.__name__,
                    "--process-name",
                    str(process_obj.name),
                    "--pipe",
                    str(mk_inheritable(bootstrap.fileno())),
                ]
                mk_inheritable(child_w)
                mk_inheritable(tracker_fd)
                self._fds += [bootstrap.fileno(), child_w, tracker_fd]
                self.duplicate_for_child(prep_data["mp_tracker_fd"])
                # getfd() and get_preparation_data have started both resource trackers: on loky
                # 3.5.6 a tracker launch (``ResourceTracker._launch``, in
                # ``loky/backend/resource_tracker.py``) unblocks both signals in the launching
                # thread, so none may launch under this mask.
                previous = signal.pthread_sigmask(signal.SIG_BLOCK, worker.STOP_SIGNALS)
                try:
                    pid = loky.backend.fork_exec.fork_exec(
                        cmd_python, self._fds, env=process_obj.env
                    )
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, previous)
            except BaseException:
                os.close(parent_r)
                raise
            finally:
                os.close(child_w)
        multiprocessing.util.debug(f"launched python with pid {pid} and cmd:\n{cmd_python}")
        self.sentinel = parent_r
        self.pid = pid
        multiprocessing.util.Finalize(self, os.close, (parent_r,))


@final
class _WorkerProcess(loky.backend.process.LokyProcess):
    """A worker of Pivot's executor: loky's process, started with SIGTERM and SIGINT
    (``worker.STOP_SIGNALS``) blocked, which the worker unblocks once its stop handlers are
    installed (``worker.unwind_when_stopped``).

    loky lists a worker in its executor when it starts it, before the worker runs
    ``_init_worker``. A stop sent to the whole process group (systemd, GNU ``timeout``, Ctrl-C at
    a terminal) in between would otherwise kill the starting worker, at SIGTERM's default action
    or through Python's ``KeyboardInterrupt``, and loky would take the pool for broken and SIGKILL
    every worker it lists, cutting a running stage's cleanup off. A blocked signal stays pending,
    and the mask survives the fork and exec that start the worker, so the stop waits for those
    handlers.

    Its ``_Popen`` starts the worker through ``_WorkerPopen``, so whichever thread starts it (the
    submitting thread, loky's ``_resize``, or loky's manager thread when it replaces a worker that
    timed out) blocks both only across the fork and exec, and never waits for the worker to read
    its bootstrap. Module-level, as the worker unpickles this process object by its class's
    qualified name.
    """

    @staticmethod
    @override
    def _Popen(process_obj: BaseProcess) -> _WorkerPopen:
        # Overrides ``LokyProcess._Popen`` (``loky/backend/process.py``), which
        # ``BaseProcess.start`` calls with the process itself.
        return _WorkerPopen(cast("_WorkerProcess", process_obj))


@final
class _WorkerContext(loky.backend.context.LokyContext):
    """loky's context, with ``_WorkerProcess`` as its process class. Module-level, as is that
    class; ``_WORKER_CONTEXT`` is its one instance.

    It replaces ``LokyContext.Process`` (``loky/backend/context.py``). Every worker start goes
    through ``self._context.Process(...).start()`` in ``ProcessPoolExecutor._adjust_process_count``
    (``loky/process_executor.py``), so every worker of Pivot's executor is a ``_WorkerProcess``."""

    Process = _WorkerProcess


# The context of Pivot's executor. One instance, passed on every call, so loky's ``reuse="auto"``
# comparison of creation arguments, and ``is_executor_usable``'s, still match.
_WORKER_CONTEXT: Final = _WorkerContext()


def _requested_reusable_executor_kwargs(
    idle_timeout_s: float | None,
    user_code_root: pathlib.Path | None,
    watch: undeclared.Watch | None = None,
) -> dict[str, object]:
    """Return the constructor arguments loky compares to decide whether to reuse its executor.

    The initializer arguments carry the digests of the user code this process loaded
    (``loaded_source.digests()``): each worker gets them once, when it starts, and loky replaces
    a pool whose workers started with other digests. ``_JOB_REDUCERS`` pickles the bound methods
    of each call, and of each result (loky uses the job reducers for results when
    ``result_reducers`` is None), with ``_reduce_bound_method``. The context is the one
    ``_WORKER_CONTEXT``, so it compares equal on every call.
    """
    return {
        "context": _WORKER_CONTEXT,
        "timeout": idle_timeout_s,
        "job_reducers": _JOB_REDUCERS,
        "result_reducers": None,
        "initializer": _init_worker,
        "initargs": (
            os.getpid(),
            None if user_code_root is None else str(user_code_root),
            loaded_source.digests_for_workers(),
            watch,
        ),
        "env": None,
    }


def _reusable_worker_target(
    max_workers: int,
    *,
    kill_workers: bool,
    requested_kwargs: Mapping[str, object] | None = None,
) -> int:
    """Keep reuse from invoking loky's blocking ``_resize`` between runs.

    The live executor's own width is passed back only when loky will reuse it. When loky will
    replace it (missing, shut down, broken, argument mismatch or a call queue too small for
    ``max_workers``), the requested width is passed, so the new executor's queue fits it.
    """
    executor, current_kwargs = _current_reusable_executor()
    if kill_workers or not is_executor_usable(
        executor,
        max_workers,
        current_kwargs=current_kwargs,
        requested_kwargs=requested_kwargs,
    ):
        return max_workers
    assert executor is not None
    return executor._max_workers


def _get_executor(
    max_workers: int,
    *,
    idle_timeout_s: float | None,
    kill_workers: bool = False,
) -> loky.ProcessPoolExecutor:
    """Return Pivot's reusable executor without resizing warm workers between runs.

    Every worker starts with ``_init_worker``. While a discovery's import session lasts, it
    also imports user code as that discovery did (``discovery.install_user_code_loader``), so a
    worker never runs an edited module's previous code; loky replaces a live pool whose
    initializer arguments differ. loky pickles each call and result with ``Pickler``: its
    pickler is process-wide, and each call carries its name to the worker. Every worker is a
    ``_WorkerProcess`` of ``_WORKER_CONTEXT``: it starts with SIGTERM and SIGINT blocked and
    unblocks them once its stop handlers are installed, so a stop sent to the whole process group
    while it starts cannot break the pool. It reads its bootstrap from a temporary file
    (``_WorkerPopen``), so a starting worker that has not read it yet never blocks the thread
    that started it, nor Pivot's stop.
    """
    root = discovery.import_session_root()
    _ensure_deterministic_environment()
    # First: what is registered last runs first at exit, and the workers end before the
    # directory of their watch goes
    watch = undeclared.watch()
    _ensure_cleanup_registered()
    loky.set_loky_pickler(__name__)
    requested_kwargs = _requested_reusable_executor_kwargs(idle_timeout_s, root, watch)
    return loky.get_reusable_executor(
        max_workers=_reusable_worker_target(
            max_workers,
            kill_workers=kill_workers,
            requested_kwargs=requested_kwargs,
        ),
        timeout=idle_timeout_s,
        kill_workers=kill_workers,
        reuse=False if kill_workers else "auto",
        job_reducers=_JOB_REDUCERS,
        context=_WORKER_CONTEXT,
        initializer=_init_worker,
        initargs=typing.cast("tuple[object, ...]", requested_kwargs["initargs"]),
    )


# A ping round normally clears as soon as each idle worker has taken one ping; the timeout only
# bounds a round whose estimate of idle workers was off by a worker that exited meanwhile.
_KEEPALIVE_PING_TIMEOUT_S = 0.25


def keepalive_ping(barrier: threading.Barrier) -> None:
    """Restart one idle worker's idle clock; the barrier spreads a round over distinct workers."""
    with contextlib.suppress(threading.BrokenBarrierError):
        _ = barrier.wait(_KEEPALIVE_PING_TIMEOUT_S)


def submit[T](
    pool: loky.ProcessPoolExecutor,
    max_workers: int,
    fn: typing.Callable[..., T],
    /,
    *args: object,
    prestart_target: int = 0,
    **kwargs: object,
) -> concurrent.futures.Future[T]:
    """Submit work and set how many workers loky keeps: the larger of the pending stage work
    count and ``prestart_target``, at most ``max_workers``.

    A worker starts when every live worker already has work, or to reach ``prestart_target``.
    ``prestart_target`` is the run's resource width at its first submission. Later, it counts
    the direct consumers that the scheduler predicts will become resource-admissible when this
    stage completes. Pending stage work is every record loky still holds whose callable is not
    ``keepalive_ping``, compared by identity. A ping's record counts zero while loky holds it,
    whether or not the pool still holds the ping's future: a consumer release or a bulk stop
    drops that future, and loky can still hold the record in a later run.
    """
    # loky internals: ``_pending_work_items``, with each record's ``fn``, by which this leaves
    # ``keepalive_ping`` records out of the pending stage count, and ``_max_workers``. Check them
    # in a new loky release before widening ``loky>=3.5.6,<3.8``.
    records = worker._snapshot(pool._pending_work_items.values)  # pyright: ignore[reportPrivateUsage] - worker owns the retrying dictionary snapshot
    pending = sum(1 for record in records if record.fn is not keepalive_ping)
    target_workers = max(pending + 1, prestart_target)
    pool._max_workers = min(max_workers, target_workers)
    return pool.submit(fn, *args, **kwargs)


def submit_to_live_workers[T](
    pool: loky.ProcessPoolExecutor, fn: typing.Callable[..., T], /, *args: object
) -> concurrent.futures.Future[T]:
    """Submit work that only a worker already alive may take; it never starts a worker."""
    pool._max_workers = len(pool._processes)
    return pool.submit(fn, *args)


def idle_worker_count(pool: loky.ProcessPoolExecutor) -> int:
    """Return how many live workers have no submitted work."""
    return max(0, len(pool._processes) - len(pool._pending_work_items))


# These entry imports follow multiprocessing's manager and trackers, loky's worker entry,
# _init_manager and _init_worker. First-use imports follow worker's stage execution and loaders.
# Keep start-path imports separate: only managers and workers later take the coordinator's path.
# multiprocessing's spawn launcher and both trackers' launchers pass this interpreter's flags
# (`-O`, `-I`, ...); loky's worker launcher runs `sys.executable -m` with none. Those launchers
# let their child inherit the C environment (`util.spawnv_passfds`), while loky gives a worker a
# mapping it makes from `os.environ`.
CHILD_MODULES: Final[Mapping[str, admission.ChildModules]] = {
    "manager": admission.ChildModules(
        start=("multiprocessing.spawn",),
        other=("multiprocessing.managers", "pivot.executor.core"),
        environment=admission.ChildEnvironment.NATIVE,
        runs_main=True,
        launcher_flags=True,
    ),
    "worker": admission.ChildModules(
        start=("argparse", "loky.backend.popen_loky_posix"),
        other=(
            "loky.process_executor",
            "cloudpickle",
            "pivot.executor.core",
            "pivot.executor.worker",
        ),
        environment=admission.ChildEnvironment.PYTHON,
        optional=("numpy", "joblib"),
        loaders=True,
    ),
    "trackers": admission.ChildModules(
        start=("loky.backend.resource_tracker", "multiprocessing.resource_tracker"),
        other=(),
        environment=admission.ChildEnvironment.NATIVE,
        launcher_flags=True,
    ),
}
POOL_CHILDREN: Final = CHILD_MODULES
TRACKER_CHILDREN: Final = {"trackers": CHILD_MODULES["trackers"]}


def _init_worker(
    parent_pid: int,
    user_code_root: str | None,
    coordinator_sources: dict[str, str],
    watch: undeclared.Watch | None = None,
) -> None:
    """Loky worker initializer: set the worker's default start method to ``spawn``, have its
    ``ForkingPickler`` send with Pivot's pickler what cloudpickle sends by value and what only
    cloudpickle pickles (``_install_forking_override``), stop the worker when it is told to or
    ``parent_pid`` dies (``worker.unwind_when_stopped``), record the user modules each stage
    imports (``worker.install_import_hooks``), keep the digests of the user code the coordinator
    loaded (``loaded_source.set_coordinator``), which also makes the worker keep nothing for a
    module version outside a job (``_namespace_of_version``), record the user modules the worker
    imported before this ran, as ``sitecustomize`` or a ``.pth`` file does
    (``loaded_source.record_unseen_modules``), import user code through discovery's checked
    loader when a discovery's import session for ``user_code_root`` lasts, and watch what the
    stages use where ``watch`` is given (``undeclared.start_worker``).

    Why ``spawn``: a loky worker starts with ``"loky"`` as its default start method
    (``LokyProcess._start_method``), which each ``spawn`` or ``forkserver`` child of the worker is
    told to set without having imported loky, so it fails; ``spawn`` also keeps a default-context
    pool from forking the worker, whose parent-watch thread a fork would not carry. Why the
    override: the worker holds the project's functions and classes as the copies the coordinator
    sent by value, which no module holds by their qualified names, and ``ForkingPickler``, with
    which a stage's pools pickle, sends a function or a class only by reference, so it cannot send
    them. What the override sends by value, and how, is in ``_forking_reducer_override``.
    """
    mp.set_start_method("spawn", force=True)
    _install_forking_override()
    worker.unwind_when_stopped(parent_pid)
    worker.install_import_hooks()
    loaded_source.set_coordinator(coordinator_sources)
    loaded_source.record_unseen_modules()
    if user_code_root is not None:
        discovery.install_user_code_loader(user_code_root)
    undeclared.start_worker(user_code_root, watch)


def create_manager() -> managers.SyncManager:
    """Start a spawn-context manager that exits when this process dies."""
    manager = managers.SyncManager(ctx=mp.get_context("spawn"))
    manager.start(initializer=_init_manager, initargs=(os.getpid(),))
    return manager


def restart_workers(
    max_workers: int, *, warm_workers: int = 1, idle_timeout_s: float | None
) -> None:
    """Replace stale workers and start ``warm_workers`` fresh ones together for the next run.

    Every warm worker starts at once, and the call returns when one of them has run a no-op;
    the rest finish starting in parallel, so the next run waits at most one worker start-up.

    If the warm-up fails, the executor this call created is shut down, its workers killed,
    before the error propagates. Loky 3.7 keeps it in the calling thread's slot, which no
    ``WorkerPool`` holds, so nothing else would stop its workers.
    """
    pool = create_fresh_executor(max_workers, idle_timeout_s=idle_timeout_s)
    try:
        submit(pool, max_workers, _noop, prestart_target=warm_workers).result()
    except BaseException:
        pool.shutdown(wait=True, kill_workers=True)
        raise


def _cleanup_worker_pool() -> None:
    """Kill loky worker pool on process exit to prevent orphaned workers."""
    with contextlib.suppress(Exception):
        create_fresh_executor(1, idle_timeout_s=None)


@functools.cache  # Ensures single atexit registration across threads
def _ensure_cleanup_registered() -> None:
    atexit.register(_cleanup_worker_pool)


class ExecutionSummary(TypedDict):
    """Summary result for a single stage after execution (returned by executor.run)."""

    status: Literal[
        StageStatus.RAN,
        StageStatus.CACHED,
        StageStatus.BLOCKED,
        StageStatus.CANCELLED,
        StageStatus.FAILED,
        StageStatus.UNKNOWN,
    ]
    reason: str
    input_hash: str | None
    # The decision of a stage the run decided (``skip.decide``): its outcome and run key
    outcome: NotRequired[types.DecisionOutcome]
    run_key: NotRequired[str | None]


def completion_summary(completed: engine_types.StageCompleted) -> ExecutionSummary:
    """A stage's summary from its ``stage_completed`` event, with the outcome and run key of the
    stage's decision when the event carries them."""
    summary = ExecutionSummary(
        status=completed["status"],
        reason=completed["reason"],
        input_hash=completed["input_hash"],
    )
    if "outcome" in completed:
        summary["outcome"] = completed["outcome"]
    if "run_key" in completed:
        summary["run_key"] = completed["run_key"]
    return summary


def count_results(results: dict[str, ExecutionSummary]) -> tuple[int, int, int, int, int]:
    """Count results by category.

    Returns:
        Tuple of (ran, cached, blocked, cancelled, failed) counts.
    """
    ran = cached = blocked = cancelled = failed = 0
    for result in results.values():
        match result["status"]:
            case StageStatus.RAN:
                ran += 1
            case StageStatus.FAILED:
                failed += 1
            case StageStatus.BLOCKED:
                blocked += 1
            case StageStatus.CACHED:
                cached += 1
            case StageStatus.CANCELLED:
                cancelled += 1
            case _:
                pass
    return ran, cached, blocked, cancelled, failed


def run(
    stages: list[str] | None = None,
    single_stage: bool = False,
    cache_dir: pathlib.Path | None = None,
    parallel: bool = True,
    max_workers: int | None = None,
    resource_capacity: dict[str, int] | None = None,
    on_error: OnError | str = OnError.FAIL,
    allow_uncached_incremental: bool = False,
    force: bool = False,
    no_commit: bool = False,
    checkout_missing: bool = False,
    pipeline: registry.PipelineLike | None = None,
) -> dict[str, ExecutionSummary]:
    """Execute pipeline stages via Engine.

    This function creates an Engine with OneShotSource and ResultCollectorSink,
    runs the event loop until completion, and returns the collected results.
    All execution orchestration is handled by Engine's event-driven architecture.

    Args:
        stages: Target stages to run (and their dependencies). If None, runs all.
        single_stage: If True, run only the specified stages without dependencies.
        cache_dir: Directory for lock files. Defaults to .pivot/cache.
        parallel: If True, run independent stages in parallel (default: True).
        max_workers: Most workers, and the ``cpu`` resource capacity (default: ``core.max_workers``).
        resource_capacity: Per-run resource capacity overrides.
        on_error: Error handling mode - "fail" or "keep_going".
        allow_uncached_incremental: If True, skip the uncached incremental-output safety check.
        force: If True, bypass cache and force all stages to re-execute.
        no_commit: If True, skip writing lock files (faster iteration).
        checkout_missing: If True, restore missing tracked files from cache before running.

    Raises:
        PipelineConfigError: If cwd is outside the held project without a live explicit
            selection for that cwd or a supplied pipeline from an uninitialized cwd.
            Start a new Python process to run another project.

    Returns:
        Dict of stage_name -> {status: "ran"|"cached"|"blocked"|"cancelled"|"failed", reason: str}
    """
    return _run_inner(
        stages=stages,
        single_stage=single_stage,
        cache_dir=cache_dir,
        parallel=parallel,
        max_workers=max_workers,
        resource_capacity=resource_capacity,
        on_error=on_error,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
        no_commit=no_commit,
        checkout_missing=checkout_missing,
        pipeline=pipeline,
    )


def _run_inner(
    stages: list[str] | None,
    single_stage: bool,
    cache_dir: pathlib.Path | None,
    parallel: bool,
    max_workers: int | None,
    resource_capacity: dict[str, int] | None,
    on_error: OnError | str,
    allow_uncached_incremental: bool,
    force: bool,
    no_commit: bool,
    checkout_missing: bool,
    pipeline: registry.PipelineLike | None,
) -> dict[str, ExecutionSummary]:
    """Inner implementation of run(), called with lock already held if needed."""
    # Import here to avoid circular import (engine imports executor_core)
    import anyio

    from pivot.engine.engine import Engine
    from pivot.engine.sinks import ResultCollectorSink
    from pivot.engine.sources import OneShotSource

    if not isinstance(on_error, OnError):
        try:
            on_error = OnError(on_error)
        except ValueError:
            raise ValueError(
                f"Invalid on_error mode: {on_error}. Use 'fail' or 'keep_going'"
            ) from None

    project_root = project.get_project_root()
    cwd = pathlib.Path.cwd()
    cwd_conflicts = not (
        cwd.is_relative_to(project_root)
        or discovery.has_explicit_project_selection(project_root, cwd)
    )
    if cwd_conflicts and pipeline is not None:
        try:
            project.find_project_root()
        except exceptions.ProjectNotInitializedError:
            cwd_conflicts = False
    if cwd_conflicts:
        raise exceptions.PipelineConfigError(
            f"Cannot run from '{cwd}': this process holds project '{project_root}'. "
            + "Start a new Python process to run another project."
        )

    # Use provided pipeline or discover from project root
    if pipeline is None:
        pipeline = discovery.discover_pipeline()
        if pipeline is None:
            raise exceptions.PipelineNotFoundError(
                "No pipeline found. Create pipeline.py to define stages."
            )
    else:
        # Refuse what discovery refuses: a pipeline (or an included one) with a `root=` other
        # than the project root keeps its stages' locks outside the project's state directory,
        # where no `pivot gc` reads them. The engine refuses the rest at the start of its run
        # (`Engine._orchestrate_execution`): one loaded before `core.state_dir` moved, and one
        # whose workspace paths a cache in the project would hide (`discovery.refuse_cache_overlaps`).
        discovery.require_project_roots(pipeline, project_root)

    # Run async execution
    async def execute() -> dict[str, ExecutionSummary]:
        async with Engine(pipeline=pipeline) as eng:
            # Add ResultCollectorSink to collect results
            result_sink = ResultCollectorSink()
            eng.add_sink(cast("engine_types.EventSink", result_sink))

            # Create OneShotSource with all orchestration parameters
            source = OneShotSource(
                stages=stages,
                force=force,
                reason="cli",
                single_stage=single_stage,
                parallel=parallel,
                max_workers=max_workers,
                resource_capacity=resource_capacity,
                no_commit=no_commit,
                on_error=on_error,
                cache_dir=cache_dir,
                allow_uncached_incremental=allow_uncached_incremental,
                checkout_missing=checkout_missing,
            )
            eng.add_source(source)

            # Run event loop until all stages complete
            await eng.run(exit_on_completion=True)

            # Convert results from StageCompleted to ExecutionSummary
            raw_results = await result_sink.get_results()
            return {name: completion_summary(event) for name, event in raw_results.items()}

    try:
        return anyio.run(execute)
    except BaseExceptionGroup as eg:
        # Unwrap single-exception groups for cleaner error handling
        # anyio's task groups wrap exceptions in ExceptionGroup
        if len(eg.exceptions) == 1:
            raise eg.exceptions[0] from None
        raise


# =========================================================================
# Functions used by Engine for orchestration
# =========================================================================


@functools.cache
def _ensure_deterministic_environment() -> None:
    """Set environment variables for deterministic worker execution: the hash seed the children
    that model a worker share (`view_finder.WORKER_HASH_SEED`).

    Must be called before ANY loky executor creation, as workers inherit
    parent environment at spawn time. Using setdefault respects user overrides.
    """
    os.environ.setdefault("PYTHONHASHSEED", view_finder.WORKER_HASH_SEED)


def create_executor(
    max_workers: int, *, idle_timeout_s: float | None = None
) -> loky.ProcessPoolExecutor:
    """Get Pivot's reusable executor without growing it before work is submitted."""
    return _get_executor(max_workers, idle_timeout_s=idle_timeout_s)


def create_fresh_executor(
    max_workers: int, *, idle_timeout_s: float | None = None
) -> loky.ProcessPoolExecutor:
    """Force loky to replace its reusable executor without waiting for a worker to warm."""
    return _get_executor(max_workers, idle_timeout_s=idle_timeout_s, kill_workers=True)


# The longest ``shutdown_executor`` waits for loky's manager and feeder threads, both together.
_EXECUTOR_THREADS_JOIN_S: Final = 5.0


def shutdown_executor(executor: loky.ProcessPoolExecutor, *, kill_workers: bool) -> None:
    """Shut ``executor`` down, then wait for its manager thread and its call queue's feeder.

    The call queue holds three named semaphores; when the last reference to the queue goes, each
    is unlinked and then taken off loky's resource tracker, on the thread that dropped it. The
    feeder, a daemon thread that nothing waits for, holds the queue through its arguments and can
    drop it last: an exit then stops that thread between a semaphore's unlink and its write to the
    tracker, and the tracker reports the semaphore leaked. Holding the queue here until both
    threads have ended makes the last reference go on the calling thread, so the semaphores are
    cleaned up before this returns. The two waits share ``_EXECUTOR_THREADS_JOIN_S``; a thread
    still running then is left, and the queue is cleaned up at exit, as without the wait.
    """
    # loky internals: ``_call_queue`` and ``_executor_manager_thread``, which ``shutdown`` sets to
    # None, and the queue's feeder thread ``_thread``. ``join_executor_internals`` calls
    # ``call_queue.join_thread()``, but ``loky.backend.queues.Queue._start_thread`` only registers
    # ``_jointhread`` when ``created_by_this_process`` is false, so it joins no feeder here.
    # Check these in a new loky release before widening ``loky>=3.5.6,<3.8``.
    call_queue = executor._call_queue
    manager_thread = executor._executor_manager_thread
    executor.shutdown(wait=False, kill_workers=kill_workers)
    deadline = time.monotonic() + _EXECUTOR_THREADS_JOIN_S
    if manager_thread is not None and manager_thread.is_alive():
        manager_thread.join(max(0.0, deadline - time.monotonic()))
        # A manager thread still running may be starting the feeder, which cannot be joined yet.
        if manager_thread.is_alive():
            return
    # Read only now: the manager thread's first put to the queue starts the feeder.
    feeder_thread = None if call_queue is None else call_queue._thread
    if feeder_thread is not None and feeder_thread.is_alive():
        feeder_thread.join(max(0.0, deadline - time.monotonic()))


# Whether the coordinator sends each module cloudpickle pickles by value that a stage reads through
# its package, as its trial pickle with `_ModuleTrialPickler` decides (`_pickles_alone`), by module
# object, kept for one engine run: the engine makes one for each run
# (`Engine._orchestrate_execution`), so a module that many stages read, as a matrix's do, is tried
# once in a run, and a later run, whose module may hold other values, or be another object after a
# reload, tries again.
type PickleTrials = dict[_stdlib_types.ModuleType, bool]


def prepare_worker_info(
    stage_info: RegistryStageInfo,
    code: stage_code.StageCode,
    overrides: parameters.ParamsOverrides,
    run_id: str,
    force: bool,
    no_commit: bool,
    project_root: pathlib.Path,
    default_state_dir: pathlib.Path,
    store_spec: store_mod.StoreSpec,
) -> worker.WorkerStageInfo:
    """Prepare stage info for pickling to worker process, from the stage's registry entry and the
    code its decision compared (``stage_code.stage_code``), so the worker runs the stage the
    coordinator decided: what its fingerprint set, ``unsafe_fingerprint`` included, comes from
    that code, never from the registry entry, which a later fingerprint can rewrite.

    Uses stage's state_dir if set, otherwise falls back to default_state_dir. The worker receives
    this process's state resolution, so it reads every state file where the coordinator does.
    The submodules sent with the stage are added only when it goes to a worker
    (`add_sent_submodules`).
    """
    state_dir = registry.get_stage_state_dir(stage_info, default_state_dir)
    info = worker.WorkerStageInfo(
        func=stage_info["func"],
        fingerprint=code.manifest,
        deps=stage_info["deps"],
        outs=stage_info["outs"],
        store_spec=store_spec,
        incremental_inputs=stage_info["incremental_inputs"],
        signature=stage_info["signature"],
        params=stage_info["params"],
        variant=stage_info["variant"],
        overrides=overrides,
        run_id=run_id,
        force=force,
        no_commit=no_commit,
        params_arg_name=stage_info["params_arg_name"],
        project_root=project_root,
        state_dir=state_dir,
        state_dir_resolution=state_dir_mod.resolution_for(project_root),
        collection_params=stage_info["collection_params"],
        unsafe_fingerprint=code.unsafe_fingerprint,
        no_fingerprint=stage_info["no_fingerprint"],
        declared_code_files=code.declared_code_files,
        loaded_sources_token=code.sources_token,
    )
    # Carry the stage's projected records when their token differs from the initializer's token
    # (`loaded_source.stage_records`).
    if code.sources is not None:
        info["loaded_sources"] = code.sources
    if "instance_of" in stage_info:
        info["instance_of"] = stage_info["instance_of"]
    return info


def add_sent_submodules(
    info: worker.WorkerStageInfo,
    code: stage_code.StageCode,
    pickle_trials: PickleTrials,
) -> None:
    """Set `info["sent_submodules"]`, when there are any: the submodules the stage reads through
    their packages (`code.read_submodules`, which its fingerprint set), sent with the stage as
    `_sent_submodules` decides, for the worker to bind on its package before anything of the
    stage runs. Called only for a stage about to go to a worker, so a stage its settle caches
    pays no trial pickle. `pickle_trials` is the engine run's record of the modules it tried to
    pickle (`PickleTrials`)."""
    if code.read_submodules and (sent := _sent_submodules(code.read_submodules, pickle_trials)):
        info["sent_submodules"] = sent


class _Discarded:
    """A binary file that keeps nothing written to it."""

    def write(self, data: bytes) -> int:
        return len(data)


@final
class _ModuleTrialPickler(Pickler):
    """``Pickler`` for the trial pickle of a module (``_pickles_alone``), which keeps pickle's own
    error for a value that a function of the module reads directly
    (``_refuses_unsendable_reads``): only the refusal of an object that advertises a function's
    name counts the module as sent."""

    _refuses_unsendable_reads: ClassVar[bool] = False


def _sent_submodules(
    names: Sequence[str], pickle_trials: PickleTrials
) -> tuple[_stdlib_types.ModuleType | str, ...]:
    """The submodules of `names` (`stage_code.StageCode.read_submodules`, a package before
    its submodules) that the coordinator sends with the stage (`worker.WorkerStageInfo.
    sent_submodules`), in that order, each a module its package in this process holds bound
    (`fingerprint.bound_submodule`): `sys.modules` holds it under its name, so cloudpickle never
    pickles it as a module no process could import, and it is not one an import session took out of
    `sys.modules` since the walk. One that cloudpickle pickles by reference
    (`loaded_source.pickled_by_value`: neither it nor a package of it is registered by value) is
    sent by its name, with no trial pickle, for the worker to import before anything of the stage
    runs (`worker._sent_submodules_bound`), not as it unpickles the call, where an import that
    fails would break the pool. One that cloudpickle pickles by value is sent as the module, in
    the stage's pickle, where it pickles alone or its trial pickle refuses an object it holds that
    advertises a function's name (`_pickles_alone`), a refusal that the stage's own pickle then
    raises before the stage runs. A module whose trial pickle raises another error, as one holding
    a `threading.Lock` does, whether or not a function of it reads the lock, is not sent: the
    worker's call, which would carry it whole, could not be pickled. Why:
    `docs/architecture/fingerprinting.md`, "Imports a Stage Makes While It Runs"."""
    by_value = cloudpickle.list_registry_pickle_by_value()
    sent = list[_stdlib_types.ModuleType | str]()
    for name in names:
        package, _, attribute = name.rpartition(".")
        parent = sys.modules.get(package)
        if not _of_type(parent, _stdlib_types.ModuleType):
            continue
        module = fingerprint.bound_submodule(parent, attribute)
        if module is None:
            continue
        if not loaded_source.pickled_by_value(name, by_value):
            sent.append(name)
        elif _pickles_alone(module, pickle_trials):
            sent.append(module)
    return tuple(sent)


def _pickles_alone(module: _stdlib_types.ModuleType, pickle_trials: PickleTrials) -> bool:
    """Whether the coordinator sends `module`, which cloudpickle pickles by value, in the stage's
    pickle: where Pivot's own pickler pickles it alone, its whole namespace, written nowhere, in the
    coordinator's event loop, once per module object in an engine run (`pickle_trials`), or
    refuses there an object it holds that advertises a function's name
    (`exceptions.UnsendableValueError`), which the stage's own pickle then raises before the stage
    runs. The trial pickles with `_ModuleTrialPickler`, which keeps pickle's own error for a value
    that a function of the module reads directly, so a module that holds a value pickle cannot
    send, such as a lock, is left out whether or not its functions read it; the stage's own pickle
    still refuses such a value that a function it sends by value reads directly. A module left out
    reaches the worker only where code there imports it itself, as a helper the worker imports by
    name can, from the module's file; code there that reads it through its package alone then
    fails in the stage's body. No error leaves the trial, which runs outside the engine's path for
    a stage that fails."""
    if (known := pickle_trials.get(module)) is not None:
        return known
    try:
        _ModuleTrialPickler(_Discarded()).dump(module)
    except exceptions.UnsendableValueError:
        pickles = True
    except Exception:  # noqa: BLE001 - a module that does not pickle alone is not sent
        pickles = False
    else:
        pickles = True
    pickle_trials[module] = pickles
    return pickles


# =========================================================================
# Safety checks used before execution
# =========================================================================


def _refuse_control_restores(
    project_root: pathlib.Path, tracked_files: Mapping[str, track.PvtData], view: state_dir_mod.View
) -> None:
    """Refuse ``--checkout-missing`` before it restores anything when a tracked path overlaps a
    Git or Pivot control path (``ownership.control_path_refusal``), read through ``view``
    (``verify_tracked_files``'): the start checks it before the run writes anything."""
    refusal = ownership.control_path_refusal(
        project_root,
        (ownership.tracked_restore(pathlib.Path(path)) for path in tracked_files),
        view,
    )
    if refusal is not None:
        raise refusal


def verify_tracked_files(  # noqa: PLR0913 - the run's options for its pre-flight
    project_root: pathlib.Path,
    *,
    writes: bool,
    checkout_missing: bool = False,
    skip: track.PvtSkip | None = None,
    tolerate_missing: bool = False,
    outputs: Mapping[pathlib.Path, str] | None = None,
    tolerate_failed_restore: bool | None = None,
    warn: bool = True,
    links_refused: Mapping[str, str],
    published: cache.Published,
    view: state_dir_mod.View,
) -> MissingTrackedFiles:
    """The pre-flight of the tracked files, which a run (``writes``) and each prediction of it
    make as one pass (``engine.start``, step 4): only its writes depend on ``writes``.

    Shared: it finds the tracked files (``track.discover_pvt_files``), refuses with
    ``checkout_missing`` a restore over a control path, opens the state database to read, and
    hashes each present tracked path as `pivot status` does (``track.hash_tracked``). A path
    is missing unless a regular file or a directory stands there, symlinks followed
    (``track.present_kind``). With ``warn``, it warns where a present path's content or
    executable bit changed since it was tracked, and where it, or a member of it, cannot be
    read (``track.unreadable_tracked``); neither stops it: a stage that reads an unreadable
    path is ``cannot_run``. With ``checkout_missing`` it plans the restore of the missing ones,
    reading only (``_planned_restores``). Only with ``writes``: the discovery records its walk
    (``track.discover_pvt_files_and_update_memo``), and after the plan the project registers in
    the cache (``naming.register_use``), each path the plan brings back is restored
    (``tracked_restore.restore_tracked``) and the hashes read are saved
    (``state.save_file_hashes``). So a prediction fails where the run fails before its first
    write; a failure only a write meets is the run's alone.

    Args:
        project_root: Project root directory.
        writes: The run's pass, which writes; else a prediction's, which writes nothing.
        checkout_missing: Restore (``writes``) or plan the restore of the missing tracked files
            from the cache. Only a missing path is restored, never one that exists.
        skip: Leaves a .pvt out of the tracked files (``track.discover_pvt_files``): a stage's
            own member of its output (``member_skip.own_member_skip``).
        tolerate_missing: Keep going with the tracked files still missing after the restore,
            unless one of them overlaps a path of ``outputs``.
        outputs: The ``ownership.normalized`` path of each output of the loaded stages, with
            the stage that writes it (``ownership.stage_output_paths``); an empty mapping for
            none. Read only with ``tolerate_missing``, which requires it.
        tolerate_failed_restore: Whether a restore that fails leaves its path missing, with a
            warning, instead of stopping: a directory whose listing is unavailable
            (``exceptions.ListingUnavailableError``), an entry the restore does not replace in
            its place (a socket, a FIFO or a device, or a symlink to one), a path it cannot
            write as a read tells (the plan's, ``tracked_restore.check_tracked``), or a read or
            write that fails with ``OSError``. None: as ``tolerate_missing``. Leave-out mode
            tolerates both; a run given target stages tolerates a missing file and keeps the
            stopping restore (``Engine``).
        warn: Whether to warn; `pivot status`, which asks only whether the run starts, does not.
        links_refused: The caches whose links the restore's registration in the configured cache
            refuses this process (``engine.start``'s ``_Planning.tracked_links_refused``).
        published: The configured cache, which the restore links from, as the run's reads before
            the pass leave it (``engine.start``'s ``_Planning.tracked_published``): the run's is
            empty, its reads having stored what they store; a prediction's, where the start's
            cache is the configured one, is its start's one foresight
            (``lock.ForeseenStores.published``), which holds the listings an older pivot's lock
            holds inline that the run's reads of the stages' locks store before this pass; one
            given another cache (a library run's) reads the configured cache as it stands, which
            the run's reads leave alone. The restore's plan reads each missing directory's listing
            through it, and so do the hashes of the tracked paths and a prediction's discovery of
            them; the run's discovery, which records its walk, reads the cache as it stands.
        view: How a prediction's discovery of the tracked files, the control-path check of the
            restores and the hashes of every pass read the workspace: the start's view
            (``lock.view_of`` of its foresight), which holds nothing before this pass;
            ``disk.DISK`` in the run.

    Returns:
        The tracked files still missing (the absolute normalized paths discovery gives),
        sorted, with those whose restore failed, for the run's later checks of a mapped stage's
        instances (``expansion.InstanceChecks``) to name; none without ``tolerate_missing``.
        Also each path the restore brings back (``restorable``): the plan's, without
        ``writes``; with it, each one the restore did bring back.

    Raises:
        ValueError: ``tolerate_missing`` without ``outputs`` (a caller's error), before
            anything is read.
        TrackedFileMissingError: Without ``tolerate_missing``, for every tracked file still
            missing. With it, for each one that is, lies inside or contains a path of
            ``outputs`` (``ownership.tracked_output_refusal``), and for no other file; a file
            whose restore failed is named as one.
        CorruptListingError: A missing directory's listing is corrupt; with
            ``tolerate_failed_restore``, only when it is not unavailable
            (``ListingUnavailableError``).
        CacheError: Without ``tolerate_failed_restore``, a path its restore cannot write, as a
            read tells (``tracked_restore.check_tracked``); and what ``_planned_restores``
            raises.
        OSError: Without ``tolerate_failed_restore``, a read or write of a restore that fails.
    """
    from pivot import metrics

    if tolerate_missing and outputs is None:
        raise ValueError(
            "verify_tracked_files: tolerate_missing needs outputs, the outputs of the loaded "
            + "stages (an empty mapping for none)"
        )

    tracked_files = (
        track.discover_pvt_files_and_update_memo(project_root, skip=skip)
        if writes
        else track.discover_pvt_files(project_root, skip=skip, view=view, published=published)
    )
    if not tracked_files:
        return MissingTrackedFiles(
            missing=ownership.MissingTracked(paths=[], checkout_attempted=checkout_missing),
            restorable={},
            effects=workspace.Effects.none(),
        )
    if checkout_missing:
        _refuse_control_restores(project_root, tracked_files, view)

    _t = metrics.start()
    missing = list[str]()
    cache_root = config.locate_cache_dir()
    cache_dir = cache_root / "files"
    state_dir = config.locate_state_dir()

    pending = list[tuple[pathlib.Path, os.stat_result, str]]()
    with state_mod.open_readonly(state_dir, create=False) as state_db:
        for data_path, track_data in tracked_files.items():
            try:
                current = track.hash_tracked(
                    pathlib.Path(data_path),
                    state_db,
                    cache_dir=cache_dir,
                    pending=pending,
                    view=view,
                    published=published,
                )
            except FileNotFoundError:
                missing.append(data_path)
                continue
            except track.UNREADABLE_ERRORS as error:
                if warn:
                    logger.warning(track.unreadable_tracked(data_path, error))
                continue
            # A .pvt without the bit reads as not executable (``track.pvt_to_hash_info``)
            if warn and current != types.hash_and_bit(track.pvt_to_hash_info(track_data)):
                logger.warning(
                    f"Tracked file '{data_path}' has changed since tracking. "
                    + f"Run 'pivot track --force {track_data['path']}' to update."
                )

    found = MissingTrackedFiles(
        missing=ownership.MissingTracked(
            paths=sorted(missing), checkout_attempted=checkout_missing
        ),
        restorable={},
        effects=workspace.Effects.none(),
    )
    if checkout_missing and missing:
        tolerate = tolerate_missing if tolerate_failed_restore is None else tolerate_failed_restore
        found = _planned_restores(
            tracked_files,
            missing,
            project_root=project_root,
            state_dir=state_dir,
            tolerate_failed_restore=tolerate,
            links_refused=links_refused,
            published=published,
        )
        if writes:
            found = _restored(found, project_root, cache_root, state_dir, pending, tolerate)
    if writes:
        state_mod.save_file_hashes(state_dir, pending, create=True)

    metrics.end("core.verify_tracked_files", _t)
    # The run's check reads the disk once its restores ran; a prediction's, the workspace as the
    # plan's restores and the removals they make leave it
    if writes:
        left: state_dir_mod.View = disk.DISK
    else:
        left = workspace.Foreseen.empty()
        left.apply(found.effects)
    return found._replace(
        missing=_tolerated_missing(
            found.missing,
            project_root,
            tolerate_missing=tolerate_missing,
            outputs=outputs,
            view=left,
        )
    )


def _restored(  # noqa: PLR0913 - the restore's plan and where it writes
    plan: MissingTrackedFiles,
    project_root: pathlib.Path,
    cache_root: pathlib.Path,
    state_dir: pathlib.Path,
    pending: list[tuple[pathlib.Path, os.stat_result, str]],
    tolerate: bool,
) -> MissingTrackedFiles:
    """The run's restore of each path ``plan`` brings back (``tracked_restore.restore_tracked``),
    in its order: the tracked files still missing after it, with those whose restore failed,
    and the plan's entries of each path it brought back. The run's check of the missing inputs
    then reads the disk, as the predictions read the plan's view
    (``MissingTrackedFiles.effects``)."""
    missing = list(plan.missing.paths)
    failed = set(plan.missing.failed)
    back = set[str]()
    if plan.restorable:
        # A restore links an object of the configured cache into the workspace, so the
        # project registers in that cache first, once, before the first restore. The engine
        # registered in its own `cache_dir`, which a library caller can point at another.
        naming.register_use(cache_root, project_root, state_dir)
    for data_path, data in plan.restorable.items():
        outcome = tracked_restore.restore_tracked(
            pathlib.Path(data_path),
            data,
            cache_root / "files",
            project_root,
            state_dir,
            pending,
            tolerate_missing=tolerate,
        )
        if outcome is tracked_restore.Outcome.RESTORED:
            logger.info(f"Restored tracked file: {data_path}")
            back.add(data_path)
            continue
        logger.debug(f"Failed to restore tracked file from cache: {data_path}")
        missing.append(data_path)
        if outcome is tracked_restore.Outcome.FAILED:
            failed.add(data_path)
    return MissingTrackedFiles(
        missing=ownership.MissingTracked(
            paths=sorted(missing), failed=frozenset(failed), checkout_attempted=True
        ),
        restorable={path: found for path, found in plan.restorable.items() if path in back},
        effects=workspace.Effects.none(),
    )


def _tolerated_missing(
    missing: ownership.MissingTracked,
    project_root: pathlib.Path,
    *,
    tolerate_missing: bool,
    outputs: Mapping[pathlib.Path, str] | None,
    view: state_dir_mod.View,
) -> ownership.MissingTracked:
    """The tracked files ``missing`` that a run start keeps going with after its restore, or
    its refusal of them: the end of the pre-flight (``verify_tracked_files``). Without
    ``tolerate_missing`` every missing file stops the run; with it, one that is, lies inside or
    contains a path of ``outputs`` (``ownership.tracked_output_refusal``), whose write would
    delete its sidecar, each output's path read through ``view``: the workspace as the
    restores before the check leave it, a leftover they clear removed.

    Raises:
        TrackedFileMissingError: As ``verify_tracked_files`` says.
    """
    if not missing.paths:
        return ownership.MissingTracked(paths=[], checkout_attempted=missing.checkout_attempted)
    if not tolerate_missing:
        raise exceptions.TrackedFileMissingError(
            missing.paths, checkout_attempted=missing.checkout_attempted
        )
    assert outputs is not None, "a start that tolerates a missing file passes the outputs"
    refusal = ownership.tracked_output_refusal(missing, outputs, project_root, view=view)
    if refusal is not None:
        raise refusal
    return missing


class MissingTrackedFiles(NamedTuple):
    """The tracked files the pre-flight finds missing, split by whether its ``--checkout-missing``
    restore brings them back (``verify_tracked_files``)."""

    missing: ownership.MissingTracked
    """Each missing tracked path the restore does not bring back, with those whose restore
    fails (``tracked_restore.Outcome.FAILED``): what the pre-flight in leave-out mode returns.
    Without ``checkout_missing``, every missing one, none of them failed."""
    restorable: dict[str, track.PvtData]
    """Each missing tracked path that the restore brings back, as it comes back, in sorted order
    (``tracked_restore.check_tracked``): no entry the restore does not replace stands at the path
    (a socket, a FIFO or a device, or a symlink to one), the local cache holds every object its
    restore links and this user can read each one as the restore reads it, the restore can write
    the path and its lock (the nearest existing directory above each is one this user can write
    in and search), a tracked directory's listing is available (neither a committed listing that
    is stale, empty or unreadable with no cached copy, nor a cached copy this user cannot read),
    and, with no COPY among the checkout modes, the restore links no file to a cache object whose
    owner execute bit is not the one its record holds (where it would, ``verify_tracked_files``
    raises ``CacheModeCollisionError``). Empty without ``checkout_missing``; in the run's own
    result, each one its restore brought back."""
    effects: workspace.Effects
    """What the plan's restores of ``restorable`` leave, in the plan's one
    ``cache.ForeseenRestores.workspace``, as the run's restores leave the workspace for the reads
    after them: each entry they write; each entry they delete (a killed restore's leftover each
    clears first), whatever each restore meets after, but none of a path that does not come back,
    which the run does not restore; and each directory they make writable
    (``workspace.Foreseen.keep_write_bit``). A prediction's start and walk start from it. Empty in
    the run's own result."""


def _planned_restores(  # noqa: PLR0913 - the paths beside the cache and how their restores run
    tracked_files: Mapping[str, track.PvtData],
    found: list[str],
    *,
    project_root: pathlib.Path,
    state_dir: pathlib.Path,
    tolerate_failed_restore: bool,
    links_refused: Mapping[str, str],
    published: cache.Published,
) -> MissingTrackedFiles:
    """The plan of the ``--checkout-missing`` restore of each missing tracked path of ``found``,
    in sorted order, the order in which the run restores those it brings back (``_restored``),
    read from the configured cache as the run's reads before it leave it (``published``, a model
    of that cache; ``tracked_restore.check_tracked``), with the caches whose links the run's
    registration refuses (``links_refused``): the paths it brings back, and those it does not,
    with those whose restore fails, and the entries the restores write, the directories they
    make writable and the entries they delete, which each later one of them starts from (one
    ``cache.ForeseenRestores``, which only a path that comes back adds to: the run restores no
    other, so it clears no other's leftover, also one that path's foreseen restore cleared before
    it failed). It warns as the restore does for each path whose restore fails.

    Raises:
        CorruptListingError: A missing directory's listing is corrupt; with
            ``tolerate_failed_restore``, only when it is not unavailable.
        CacheError: Where the restore reaches a link from a cache that refuses links, with no
            COPY among the checkout modes; without ``tolerate_failed_restore``, a path the
            restore cannot write.
        CacheModeCollisionError: Where the restore would link a file to a cache object whose
            owner execute bit is not the one its record holds, with no COPY among the modes.
        OSError: Without ``tolerate_failed_restore``, a read of the restore that fails.
    """
    cache_root = config.locate_cache_dir()
    checkout_modes = config.get_checkout_mode_order()
    missing = list[str]()
    failed = set[str]()
    restorable = dict[str, track.PvtData]()
    kept = workspace.Effects.none()
    foreseen = cache.ForeseenRestores(links_refused, workspace.Foreseen.empty(), state_dir)
    for path in sorted(found):
        effects = workspace.Effects.none()
        with foreseen.workspace.recording(effects):
            check = tracked_restore.check_tracked(
                pathlib.Path(path),
                tracked_files[path],
                cache_root,
                checkout_modes,
                foreseen=foreseen,
                published=published,
                project_root=project_root,
                tolerate_failed=tolerate_failed_restore,
            )
        if check.restored is not None:
            restorable[path] = tracked_files[path]
            kept.extend(effects)
            continue
        missing.append(path)
        if check.outcome is tracked_restore.Outcome.FAILED:
            failed.add(path)
        if effects.writes:
            # The run restores only the paths the plan brings back (``_restored``), so the
            # leftovers this path's foreseen restore cleared before it failed stay
            view = workspace.Foreseen.with_bits(foreseen.workspace.bits())
            view.apply(kept)
            foreseen = foreseen._replace(workspace=view)
    kept.writable.update(foreseen.workspace.bits())
    return MissingTrackedFiles(
        missing=ownership.MissingTracked(
            paths=missing, failed=frozenset(failed), checkout_attempted=True
        ),
        restorable=restorable,
        effects=kept,
    )
