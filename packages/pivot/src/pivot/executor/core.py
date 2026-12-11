from __future__ import annotations

import abc
import atexit
import builtins
import collections
import contextlib
import functools
import io
import logging
import multiprocessing as mp
import multiprocessing.context
import multiprocessing.reduction
import multiprocessing.resource_tracker
import multiprocessing.util
import os
import pathlib
import pickle
import signal
import sys
import tempfile
import threading
import types as _stdlib_types
import typing
import weakref
from multiprocessing import managers
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, TypedDict, cast, final, override

import cloudpickle
import loky
import loky.backend.context
import loky.backend.fork_exec
import loky.backend.popen_loky_posix
import loky.backend.process
import loky.backend.reduction
import loky.backend.resource_tracker
import loky.backend.spawn
import loky.reusable_executor
from cloudpickle import cloudpickle as cloudpickle_module

from pivot import (
    config,
    discovery,
    exceptions,
    fingerprint,
    loaded_source,
    parameters,
    project,
    registry,
    types,
)
from pivot import state_dir as state_dir_mod
from pivot.executor import admission, tracked_restore, worker
from pivot.storage import naming, ownership, track
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import OnError, OutputMessage, StageResult, StageStatus

if TYPE_CHECKING:
    import concurrent.futures
    from collections.abc import Container, Generator, Iterable, Mapping, Sequence
    from multiprocessing.process import BaseProcess

    from _typeshed import SupportsWrite

    from pivot.engine import types as engine_types
    from pivot.registry import RegistryStageInfo
    from pivot.remote import run_cache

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
    return (
        executor is not None
        and not executor._flags.shutdown
        and executor._flags.broken is None
        and executor.queue_size >= max_workers
        and (requested_kwargs is None or current_kwargs == requested_kwargs)
    )


def _sent_by_value(obj: type | _stdlib_types.FunctionType | typing.TypeVar) -> bool:
    """Whether ``obj``, a class, a function or a ``typing.TypeVar``, is one cloudpickle would
    pickle by value (``_should_pickle_by_reference``, and ``_typevar_reduce`` for a ``TypeVar``),
    decided through public interfaces only: no module in ``sys.modules`` holds it by its name, a
    class's or a function's qualified name or a ``TypeVar``'s ``__name__`` (one defined in
    ``__main__``, a lambda, one defined in a function or built at run time by
    ``pydantic.create_model``, or a copy unpickled by value, whose module is not imported or holds
    another object by that name), or its module is registered by value (discovery registers the
    project's modules, ``discovery._track_root_modules``). Where ``obj.__module__`` is None, its
    module is the one ``_module_holding`` finds, as cloudpickle's ``_whichmodule`` finds it.
    This answers ``True`` for some builtin types that cloudpickle does not send by value, such as
    ``types.FunctionType`` and ``types.ModuleType``, which it sends by their names in ``types``,
    and ``NoneType``, which cloudpickle sends as ``type(None)``. For ``_reduce_bound_method``,
    nothing binds a method to ``None``, and a method bound to a function or a module loads from
    the form it gives; ``_forking_reducer_override`` leaves every builtin type to
    ``ForkingPickler`` without asking this."""
    name = obj.__name__ if isinstance(obj, typing.TypeVar) else obj.__qualname__
    # Typeshed declares ``str``, but a function made with globals that lack ``__name__`` has None.
    module_name = cast("str | None", obj.__module__)
    if module_name is None:
        # A module ``_module_holding`` names holds ``obj`` by its name.
        module_name = _module_holding(obj, name)
        if module_name is None:
            return True
    else:
        found: object = None if module_name == "__main__" else sys.modules.get(module_name)
        for part in name.split("."):
            found = getattr(found, part, None)
        if found is not obj:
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
    """The name of the first module in ``sys.modules``, other than ``__main__`` and
    ``__mp_main__``, that holds ``obj`` by the dotted name ``path``, or None: the module
    cloudpickle's ``_whichmodule`` gives an object whose ``__module__`` is None. A module whose
    attributes raise while it is searched is skipped, as cloudpickle skips it."""
    parts = path.split(".")
    # A copy, since a module's attribute can import. Typed ``dict[str, ModuleType]``, but a
    # program can put any object in ``sys.modules``.
    modules = cast("dict[str, object]", sys.modules.copy())
    for name, module in modules.items():
        if name in {"__main__", "__mp_main__"} or not isinstance(module, _stdlib_types.ModuleType):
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
    """Pickle a bound method as loky does, by its name on the object it is bound to, only when the
    worker can find it by that name before anything sent by value is rebuilt; otherwise as
    cloudpickle does, as the function and the object.

    loky's pickler replaces cloudpickle's reducer for bound methods with ``getattr(obj, name)``.
    The worker rebuilds each class cloudpickle sends by value (``_sent_by_value``) empty and sets
    its attributes only after its whole dictionary unpickles, and a base sent by value whose
    dictionary reaches its subclass (an ``__init_subclass__`` registry is one way) gets the
    attributes that reach the subclass only after the worker rebuilds it (``Pickler``). So a
    method bound to such a class keeps loky's form only when the first class of its MRO that
    defines the name is sent by reference, which the worker imports whole, and that class gives
    this method by the name: a validator a pydantic model's own dictionary binds under a name
    ``BaseModel`` also defines (``validate``) is not ``BaseModel.validate``. Every other bound
    method keeps loky's form: pickle finds a Cython function, such as the one behind
    ``pd.Timestamp.now``, only through its class.
    """
    owner = method.__self__
    owner_class: type = owner if isinstance(owner, type) else type(owner)
    name = method.__name__
    if _sent_by_value(owner_class):
        definer = next((cls for cls in owner_class.__mro__ if name in vars(cls)), None)
        bases = cast("object", super(owner_class, owner))
        if definer is None or _sent_by_value(definer) or getattr(bases, name, None) != method:
            return _stdlib_types.MethodType, (method.__func__, owner)
    return getattr, (owner, name)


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
# namespace, and its reduce of a module (``_module_reduce``), which ``Pickler`` keeps for a
# module it sends by reference and ``_JobPickler``'s dispatch table for a module that has no
# module version (``_reduce_module``).
try:
    _TRACKED_CLASSES: Final[Mapping[str, type]] = cloudpickle_module._DYNAMIC_CLASS_TRACKER_BY_ID  # pyright: ignore[reportPrivateUsage] - cloudpickle keeps no public class tracker
    _MAKE_FUNCTION: Final = cloudpickle_module._make_function  # pyright: ignore[reportPrivateUsage] - cloudpickle's reduce of a function names it
    _FUNCTION_SETSTATE: Final = cloudpickle_module._function_setstate  # pyright: ignore[reportPrivateUsage] - cloudpickle's reduce of a function names it
    _MODULE_REDUCE: Final = cloudpickle_module._module_reduce  # pyright: ignore[reportPrivateUsage] - cloudpickle's dispatch table names it for a module
except AttributeError as error:
    raise ImportError(
        f"Pivot supports {_SUPPORTED_CLOUDPICKLE}, and cloudpickle {cloudpickle.__version__} is "
        + f"installed: it has no {error.name}, which Pivot's executor reads. "
        + "Install a supported cloudpickle."
    ) from error


class Pickler(cloudpickle.Pickler):
    """loky's pickler for each call and its result (``_get_executor`` names this module to
    ``loky.set_loky_pickler``): cloudpickle's, except for a function, a module and a class
    cloudpickle sends by value.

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

    ``_queue_table`` is a joblib queue's sending table, set only where ``_JobPickler`` pickles for
    that send: its reducers then win over Pivot's and cloudpickle's, in the class-state probe too
    (``_SubclassProbe``). It is None for every other pickle, so the coordinator and
    standard-library pools keep their precedence."""

    _made_modules: dict[int, _MadeModuleRecord]
    _queue_table: _DispatchTable | None = None

    def __init__(
        self,
        file: SupportsWrite[bytes],
        protocol: int | None = None,
        buffer_callback: typing.Callable[[pickle.PickleBuffer], object] | None = None,
    ) -> None:
        super().__init__(file, protocol, buffer_callback)
        # The module made at load for each sender dictionary this pickler has reached, by the
        # dictionary's id, beside the dictionary, which keeps that id from going to another
        # dictionary while the pickler lasts, as cloudpickle keys the namespace it makes for a
        # function's globals.
        self._made_modules = dict[int, _MadeModuleRecord]()

    @override
    def reducer_override(self, obj: object) -> object:
        # By its exact type, as cloudpickle's dispatch table takes a module: an instance of a
        # subclass of ``ModuleType`` goes as cloudpickle sends it.
        if type(obj) is _stdlib_types.ModuleType:
            return self._module_object_reduce(obj)
        reduced = super().reducer_override(obj)
        if not isinstance(obj, type) or not _is_class_reduce(reduced):
            return reduced
        make, args, state, _, _, set_state = reduced
        steps = _class_state_in_two_steps(
            obj, state, set_state, self.dispatch_table, self._queue_table
        )
        if steps is None:
            return _make_class_once, (make, args), state, None, None, set_state
        return _make_class_once, (make, args), steps, None, None, _keep_class

    @override
    def _dynamic_function_reduce(self, func: _stdlib_types.FunctionType) -> tuple[object, ...]:
        """cloudpickle's reduce of ``func``, which it sends by value
        (``_cloudpickle_function_reduce``), with the dictionary of the module made at load for
        ``func.__globals__`` (``_made_module``) in place of the new namespace cloudpickle gives
        it, so the functions of one sender dictionary and the module whose dictionary it is load
        on one dictionary. A module that this makes first starts with cloudpickle's own
        ``base_globals``, the module attributes it sends with a function (``__package__``,
        ``__name__``, ``__path__`` and ``__file__``, where the sender holds them)."""
        make, args, state, listitems, dictitems, set_state = self._cloudpickle_function_reduce(func)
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
        contents (``_module_contents``), which go as its state (``_set_made_module_contents``).
        Else, and where its ``__name__`` is missing or not a ``str``, it goes as cloudpickle sends
        it (``_module_reduce``), whose rule reads that name."""
        namespace = _MODULE_DICT(module)
        name = _namespace_name(namespace)
        if name is None or not _module_sent_by_value(name):
            return _MODULE_REDUCE(module)
        made = self._made_module(namespace, {})
        return (
            _made_module_itself,
            (made.module,),
            _module_contents(namespace),
            None,
            None,
            _set_made_module_contents,
        )

    def _cloudpickle_function_reduce(self, func: _stdlib_types.FunctionType) -> _FunctionReduce:
        """cloudpickle's own reduce of ``func``, which it sends by value, in the form
        ``_FunctionReduce`` (``_is_function_reduce``): a reduce of another form raises
        ``pickle.PicklingError`` naming the installed cloudpickle and ``_SUPPORTED_CLOUDPICKLE``,
        so nothing of the function reaches the loading process."""
        reduced = cloudpickle.Pickler._dynamic_function_reduce(self, func)
        if not _is_function_reduce(reduced):
            raise pickle.PicklingError(
                f"cloudpickle {cloudpickle.__version__} reduces {func!r} in a form Pivot does not "
                + "read, so Pivot cannot load it into its module's namespace. Pivot supports "
                + f"{_SUPPORTED_CLOUDPICKLE}."
            )
        return reduced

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
    so they do not run on the subclasses it builds empty.
    """
    subclasses = {id(subclass) for subclass in type.__subclasses__(cls)}
    if not subclasses:
        return None
    class_dict, slot_state = state
    probe = _SubclassProbe(cls, subclasses, dispatch_table, queue_table)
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
    class (``executor/AGENTS.md`` gives the measured worst case)."""

    def __init__(
        self,
        cls: type,
        subclasses: set[int],
        dispatch_table: _DispatchTable,
        queue_table: _DispatchTable | None,
    ) -> None:
        # The C pickler reads its dispatch table as it is initialized, not later.
        self.dispatch_table = dispatch_table
        self._queue_table = queue_table
        super().__init__(_Discarded(), protocol=pickle.HIGHEST_PROTOCOL)
        self._in_stream = {id(base) for base in cls.__mro__}
        self._subclasses = subclasses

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
        if isinstance(obj, type) and id(obj) in self._subclasses:
            if _sent_by_value(obj) or (type(obj) is not type and type(obj) in self.dispatch_table):
                raise _SubclassReachedError
            # This is a by-reference leaf; do not make C repeat the metaclass table lookup.
            return str, ()
        reduced = _queue_reducer_override(obj, self._queue_table)
        if reduced is not NotImplemented:
            return reduced
        return super().reducer_override(obj)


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
    """Use a sending queue's entry once, preserving invalid entries and reducer failures."""
    try:
        reducer = table[type(obj)]
    except KeyError:
        return NotImplemented
    # Keep the call outside the lookup's except: a reducer can itself raise KeyError.
    reduced = reducer(obj)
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
    including modules and explicitly reduced update-open files. Its ``_queue_table`` belongs to
    this inner pickle and its subclass probe, holds no stage object and is not kept after the send.
    ``dump_checked_root`` skips the queue lookup of its root alone, which the outer override has
    made.

    A function or module with a module version loads into that version's namespace or module
    (``_dynamic_function_reduce``, ``_module_object_reduce``); one without a version keeps
    ``Pickler``'s shared dictionary within the pickle. The default ``ModuleType: _reduce_module``
    table entry lets ``_SubclassProbe`` follow the same versioned contents, unless the sending
    joblib table supplies its own module reducer. The probe also follows registered metaclass
    reducers. Exact functions and exact-type classes still bypass queue entries."""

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
            self._cloudpickle_function_reduce(func)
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
        process, even where ``sys.modules`` holds another module of its name; else
        ``Pickler``'s."""
        namespace = _MODULE_DICT(module)
        version = _module_version(namespace)
        if version is None:
            return super()._module_object_reduce(module)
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
    """What the engine submits to a worker for each stage: ``worker.execute_stage``, run as a job
    of the worker whose sent stage info is ``stage_info`` (``_job_scope``)."""
    with _job_scope(stage_info):
        return worker.execute_stage(stage_name, stage_info, cache_dir, output_queue)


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
# ``dict``'s own ``values``, iteration and ``get``, and ``tuple``'s own iteration, typed for the
# receivers here: a dictionary that a stage hands over (a function's globals, keyword defaults or
# attributes, an instance's ``__dict__``) can be a subclass of ``dict``, and a function's closure
# a subclass of ``tuple``, whose own methods would run its code.
_DICT_VALUES: Final = cast("typing.Callable[[object], Iterable[object]]", dict.values)
_DICT_KEYS: Final = cast("typing.Callable[[object], Iterable[object]]", dict.__iter__)
_DICT_GET: Final = cast("typing.Callable[[dict[str, object], str], object]", dict.get)
_CLOSURE_CELLS: Final = cast(
    "typing.Callable[[tuple[_stdlib_types.CellType, ...]], Iterable[_stdlib_types.CellType]]",
    tuple.__iter__,
)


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
                # 3.5.6 a tracker launch unblocks both signals in the launching thread, so none
                # may launch under this mask.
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
        # ``BaseProcess.start`` passes the process itself.
        return _WorkerPopen(cast("_WorkerProcess", process_obj))


@final
class _WorkerContext(loky.backend.context.LokyContext):
    """loky's context, with ``_WorkerProcess`` as its process class. Module-level, as is that
    class; ``_WORKER_CONTEXT`` is its one instance."""

    Process = _WorkerProcess


# The context of Pivot's executor. One instance, passed on every call, so loky's ``reuse="auto"``
# comparison of creation arguments, and ``is_executor_usable``'s, still match.
_WORKER_CONTEXT: Final = _WorkerContext()


def _requested_reusable_executor_kwargs(
    idle_timeout_s: float | None, user_code_root: pathlib.Path | None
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
    _ensure_cleanup_registered()
    loky.set_loky_pickler(__name__)
    requested_kwargs = _requested_reusable_executor_kwargs(idle_timeout_s, root)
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
    parent_pid: int, user_code_root: str | None, coordinator_sources: dict[str, str]
) -> None:
    """Loky worker initializer: set the worker's default start method to ``spawn``, have its
    ``ForkingPickler`` send with Pivot's pickler what cloudpickle sends by value and what only
    cloudpickle pickles (``_install_forking_override``), stop the worker when it is told to or
    ``parent_pid`` dies (``worker.unwind_when_stopped``), record the user modules each stage
    imports (``worker.install_import_hooks``), keep the digests of the user code the coordinator
    loaded (``loaded_source.set_coordinator``), which also makes the worker keep nothing for a
    module version outside a job (``_namespace_of_version``), record the user modules the worker
    imported before this ran, as ``sitecustomize`` or a ``.pth`` file does
    (``loaded_source.record_unseen_modules``), and import user code through discovery's checked
    loader when a discovery's import session for ``user_code_root`` lasts.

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
            return {
                name: ExecutionSummary(
                    status=event["status"],
                    reason=event["reason"],
                    input_hash=event["input_hash"],
                )
                for name, event in raw_results.items()
            }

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
    """Set environment variables for deterministic worker execution.

    Must be called before ANY loky executor creation, as workers inherit
    parent environment at spawn time. Using setdefault respects user overrides.
    """
    os.environ.setdefault("PYTHONHASHSEED", "0")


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


# The trial pickle's result for each module cloudpickle pickles by value that a stage reads
# through its package (`_pickles_alone`), by module object, kept for one engine run: the engine
# makes one for each run (`Engine._orchestrate_execution`), so a module that many stages read, as a
# matrix's do, is tried once in a run, and a later run, whose module may hold other values, or be
# another object after a reload, tries again.
type PickleTrials = dict[_stdlib_types.ModuleType, bool]


def prepare_worker_info(
    stage_info: RegistryStageInfo,
    pipeline: registry.PipelineLike,
    overrides: parameters.ParamsOverrides,
    run_id: str,
    force: bool,
    no_commit: bool,
    project_root: pathlib.Path,
    default_state_dir: pathlib.Path,
    store_spec: store_mod.StoreSpec,
    pickle_trials: PickleTrials,
    remote_run_cache: run_cache.RemoteRef | None = None,
) -> worker.WorkerStageInfo:
    """Prepare stage info for pickling to worker process.

    Uses stage's state_dir if set, otherwise falls back to default_state_dir. The worker receives
    this process's state resolution, so it reads every state file where the coordinator does.
    `pickle_trials` is the engine run's record of the modules it tried to pickle (`PickleTrials`).
    `remote_run_cache` is the remote whose run-cache rows the run reads (None: it reads none).
    """
    state_dir = registry.get_stage_state_dir(stage_info, default_state_dir)
    state_dir_mod.make_state_dir(state_dir)

    # The fingerprint is computed first: it sets `unsafe_fingerprint` and `read_submodules`.
    stage_fingerprint = pipeline.ensure_fingerprint(stage_info["name"])
    sources_token, sources = loaded_source.stage_records(
        stage_fingerprint,
        stage_info["source_evidence"].records if "source_evidence" in stage_info else None,
    )
    info = worker.WorkerStageInfo(
        func=stage_info["func"],
        fingerprint=stage_fingerprint,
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
        unsafe_fingerprint=stage_info["unsafe_fingerprint"],
        no_fingerprint=stage_info["no_fingerprint"],
        declared_code_files=(
            tuple(
                str(code_file.spelled.absolute())
                for code_file in registry.code_files(
                    stage_info["func"],
                    stage_info["code_deps"],
                    project_root,
                    stage_info["name"],
                )
            )
            if stage_info["no_fingerprint"]
            else ()
        ),
        loaded_sources_token=sources_token,
        remote_run_cache=remote_run_cache,
    )
    # Carry the stage's projected records when their token differs from the initializer's token
    # (`loaded_source.stage_records`).
    if sources is not None:
        info["loaded_sources"] = sources
    if "instance_of" in stage_info:
        info["instance_of"] = stage_info["instance_of"]
    # The submodules the stage reads through their packages (`read_submodules`), sent with the
    # stage as `_sent_submodules` decides, for the worker to bind on its package before anything
    # of the stage runs.
    if (names := stage_info.get("read_submodules")) and (
        sent := _sent_submodules(names, pickle_trials)
    ):
        info["sent_submodules"] = sent
    return info


class _Discarded:
    """A binary file that keeps nothing written to it."""

    def write(self, data: bytes) -> int:
        return len(data)


def _sent_submodules(
    names: Sequence[str], pickle_trials: PickleTrials
) -> tuple[_stdlib_types.ModuleType | str, ...]:
    """The submodules of `names` (`RegistryStageInfo.read_submodules`, a package before its
    submodules) that the coordinator sends with the stage (`worker.WorkerStageInfo.
    sent_submodules`), in that order, each a module its package in this process holds bound
    (`fingerprint.bound_submodule`): `sys.modules` holds it under its name, so cloudpickle never
    pickles it as a module no process could import, and it is not one an import session took out of
    `sys.modules` since the walk. One that cloudpickle pickles by reference
    (`loaded_source.pickled_by_value`: neither it nor a package of it is registered by value) is
    sent by its name, with no trial pickle, for the worker to import before anything of the stage
    runs (`worker._sent_submodules_bound`), not as it unpickles the call, where an import that
    fails would break the pool. One that cloudpickle pickles by value is sent as the module, in
    the stage's pickle, where it pickles alone (`_pickles_alone`). A module whose pickling raises,
    as one holding a `threading.Lock` does, is not sent: the worker's call, which would carry it
    whole, could not be pickled. Why: `docs/architecture/fingerprinting.md`, "Imports a Stage
    Makes While It Runs"."""
    by_value = cloudpickle.list_registry_pickle_by_value()
    sent = list[_stdlib_types.ModuleType | str]()
    for name in names:
        package, _, attribute = name.rpartition(".")
        parent = sys.modules.get(package)
        if not issubclass(type(parent), _stdlib_types.ModuleType):
            continue
        module = fingerprint.bound_submodule(cast("_stdlib_types.ModuleType", parent), attribute)
        if module is None:
            continue
        if not loaded_source.pickled_by_value(name, by_value):
            sent.append(name)
        elif _pickles_alone(module, pickle_trials):
            sent.append(module)
    return tuple(sent)


def _pickles_alone(module: _stdlib_types.ModuleType, pickle_trials: PickleTrials) -> bool:
    """Whether cloudpickle pickles `module`, which it pickles by value, alone: its whole namespace,
    written nowhere, in the coordinator's event loop, once per module object in an engine run
    (`pickle_trials`)."""
    if (known := pickle_trials.get(module)) is not None:
        return known
    try:
        cloudpickle.dump(module, _Discarded())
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
    project_root: pathlib.Path, tracked_files: Mapping[str, track.PvtData]
) -> None:
    """Refuse ``--checkout-missing`` before it restores anything when a tracked path overlaps a
    Git or Pivot control path (``ownership.control_path_refusal``)."""
    refusal = ownership.control_path_refusal(
        project_root, (ownership.tracked_restore(pathlib.Path(path)) for path in tracked_files)
    )
    if refusal is not None:
        raise refusal


def verify_tracked_files(
    project_root: pathlib.Path,
    checkout_missing: bool = False,
    *,
    skip: track.PvtSkip | None = None,
    tolerate_missing: bool = False,
    outputs: Mapping[pathlib.Path, str] | None = None,
    tolerate_failed_restore: bool | None = None,
) -> ownership.MissingTracked:
    """Verify all .pvt tracked files exist and warn on a mismatch of hash or executable bit. A
    tracked path is missing unless it holds a regular file or a directory, symlinks followed
    (``track.present_kind``).

    Args:
        project_root: Project root directory.
        checkout_missing: If True, restore missing tracked files from cache before validating.
            Only restores files that don't exist - never overwrites existing files.
        skip: Leaves a .pvt out of the tracked files (``track.discover_pvt_files``): a stage's
            own member of its output (``member_skip.own_member_skip``).
        tolerate_missing: If True, return the tracked files that are still missing after the
            restore, unless one of them overlaps a path of ``outputs``.
        outputs: The ``ownership.normalized`` path of each output of the loaded stages, with
            the stage that writes it (``ownership.stage_output_paths``); an empty mapping for
            none. Read only with ``tolerate_missing``, which requires it.
        tolerate_failed_restore: Whether a restore that fails leaves its path missing, with a
            warning (``tracked_restore.restore_tracked``), instead of stopping: a directory
            whose listing is unavailable (``exceptions.ListingUnavailableError``), an entry the
            restore does not replace in its place (a socket, a FIFO or a device, or a symlink
            to one), or a read or write that fails with ``OSError``. None: as
            ``tolerate_missing``. Leave-out mode tolerates both; a run given target stages
            tolerates a missing file and keeps the stopping restore (``Engine``).

    Returns:
        With ``tolerate_missing``, the tracked files still missing (the absolute normalized
        paths discovery gives), sorted, with those whose restore failed, for the run's later
        checks of a mapped stage's instances (``expansion.InstanceChecks``) to name. Else none.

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
        OSError: Without ``tolerate_failed_restore``, a restore that fails.
    """
    from pivot import metrics

    if tolerate_missing and outputs is None:
        raise ValueError(
            "verify_tracked_files: tolerate_missing needs outputs, the outputs of the loaded "
            + "stages (an empty mapping for none)"
        )

    tracked_files = track.discover_pvt_files_and_update_memo(project_root, skip=skip)
    none_missing = ownership.MissingTracked(paths=[], checkout_attempted=checkout_missing)
    if not tracked_files:
        return none_missing
    if checkout_missing:
        _refuse_control_restores(project_root, tracked_files)

    _t = metrics.start()
    missing = list[str]()
    failed = set[str]()
    cache_root = config.locate_cache_dir()
    cache_dir = cache_root / "files"
    state_dir = config.locate_state_dir()

    pending = list[tuple[pathlib.Path, os.stat_result, str]]()
    # A restore links an object of the configured cache into the workspace, so the project
    # registers in that cache first, once, before the first restore. The engine registered in
    # its own `cache_dir`, which a library caller can point at another cache.
    registered = False
    with state_mod.open_readonly(state_dir, create=False) as state_db:
        for data_path, track_data in tracked_files.items():
            path = pathlib.Path(data_path)

            # Try to hash the file - handles race conditions where file disappears. A path is
            # missing unless a regular file or a directory stands there (``track.present_kind``);
            # a present one is hashed as `pivot status` hashes it (``worker.hash_output``).
            try:
                if track.present_kind(path) is None:
                    raise FileNotFoundError(data_path)
                current = types.hash_and_bit(
                    worker.hash_output(path, state_db, cache_dir=cache_dir, pending=pending)[0]
                )
            except FileNotFoundError:
                if checkout_missing:
                    if not registered:
                        naming.register_use(cache_root, project_root, state_dir)
                        registered = True
                    outcome = tracked_restore.restore_tracked(
                        path,
                        track_data,
                        cache_dir,
                        project_root,
                        state_dir,
                        pending,
                        tolerate_missing=(
                            tolerate_missing
                            if tolerate_failed_restore is None
                            else tolerate_failed_restore
                        ),
                    )
                    if outcome is tracked_restore.Outcome.RESTORED:
                        logger.info(f"Restored tracked file: {data_path}")
                    else:
                        logger.debug(f"Failed to restore tracked file from cache: {data_path}")
                        missing.append(data_path)
                        if outcome is tracked_restore.Outcome.FAILED:
                            failed.add(data_path)
                else:
                    missing.append(data_path)
                continue

            # Check for a change (file exists but its content or executable bit changed; a .pvt
            # without the bit reads as not executable, ``track.pvt_to_hash_info``)
            if current != types.hash_and_bit(track.pvt_to_hash_info(track_data)):
                logger.warning(
                    f"Tracked file '{data_path}' has changed since tracking. "
                    + f"Run 'pivot track --force {track_data['path']}' to update."
                )

    state_mod.save_file_hashes(state_dir, pending, create=True)

    metrics.end("core.verify_tracked_files", _t)
    if not missing:
        return none_missing
    if not tolerate_missing:
        raise exceptions.TrackedFileMissingError(missing, checkout_attempted=checkout_missing)
    # Given with tolerate_missing, which the start refuses without it
    assert outputs is not None
    still_missing = ownership.MissingTracked(
        paths=sorted(missing), failed=frozenset(failed), checkout_attempted=checkout_missing
    )
    refusal = ownership.tracked_output_refusal(still_missing, outputs, project_root)
    if refusal is not None:
        raise refusal
    return still_missing


class MissingTrackedFiles(NamedTuple):
    """The tracked files the pre-flight finds missing, split by whether its ``--checkout-missing``
    restore brings them back (``find_missing_tracked_files``)."""

    missing: ownership.MissingTracked
    """Each missing tracked path the restore does not bring back, with those whose restore
    fails (``tracked_restore.Outcome.FAILED``): what the pre-flight in leave-out mode returns.
    Without ``checkout_missing``, every missing one, none of them failed."""
    restorable: dict[str, track.PvtData]
    """Each missing tracked path that the restore brings back, with its ``.pvt`` data, in sorted
    order (``tracked_restore.check_tracked``): no entry the restore does not replace stands at
    the path (a socket, a FIFO or a device, or a symlink to one), the local cache holds every
    object its restore links and this user can read each one as the restore reads it, the
    restore can write the path (the nearest existing directory above it is one this user can
    write in and search), a tracked directory's listing is available (neither a committed
    listing that is stale, empty or unreadable with no cached copy, nor a cached copy this user
    cannot read), and, with no COPY among the checkout modes, the restore links no file to a
    cache object whose owner execute bit is not the one its record holds (where it would,
    ``find_missing_tracked_files`` raises ``CacheModeCollisionError``). Empty without
    ``checkout_missing``."""
    restored: dict[str, set[tuple[str, ...]]]
    """Each path of ``restorable``, with every path its restore creates inside it, as the parts
    of that path relative to it (``tracked_restore.Check.created``): for a directory, each file
    and empty directory its listing holds and each directory on the way to them; for a file,
    none."""


def find_missing_tracked_files(
    project_root: pathlib.Path,
    *,
    skip: track.PvtSkip | None = None,
    checkout_missing: bool = False,
) -> MissingTrackedFiles:
    """The dry run's view of the pre-flight in leave-out mode (``verify_tracked_files`` with
    ``tolerate_missing``), reading only.

    Finds the tracked files the pre-flight finds missing, by the one rule for whether a tracked
    path is present (``track.present_kind``), and with ``checkout_missing`` splits off those its
    restore brings back, and those whose restore fails, as ``tracked_restore.check_tracked``
    predicts, warning as the restore would for each that fails. It discovers with
    ``track.discover_pvt_files``, which never writes the memo. It restores nothing, registers in
    no cache and writes no state database or workspace file; it predicts whether the run's
    registration refuses links into the cache (``naming.register_refuses_links``). With
    ``checkout_missing`` it raises where the pre-flight raises: the refusal of a control path;
    ``CorruptListingError`` for a missing directory whose listing is corrupt but not
    unavailable; and, with no COPY among the checkout modes, the refusal to link where the
    restore reaches a link from a cache that refuses links, and ``CacheModeCollisionError``
    where it would link a file to a cache object whose owner execute bit is not the one its
    record holds (``tracked_restore.check_tracked``).
    ``skip`` is as for ``verify_tracked_files``.
    """
    tracked_files = track.discover_pvt_files(project_root, skip=skip)
    if checkout_missing and tracked_files:
        _refuse_control_restores(project_root, tracked_files)
    found = sorted(path for path in tracked_files if track.present_kind(pathlib.Path(path)) is None)
    if not checkout_missing or not found:
        return MissingTrackedFiles(
            missing=ownership.MissingTracked(paths=found, checkout_attempted=checkout_missing),
            restorable={},
            restored={},
        )
    cache_root = config.locate_cache_dir()
    checkout_modes = config.get_checkout_mode_order()
    links_refused = naming.register_refuses_links(cache_root)
    missing = list[str]()
    failed = set[str]()
    restorable = dict[str, track.PvtData]()
    restored = dict[str, set[tuple[str, ...]]]()
    for path in found:
        check = tracked_restore.check_tracked(
            pathlib.Path(path),
            tracked_files[path],
            cache_root,
            checkout_modes,
            links_refused=links_refused,
        )
        if check.outcome is tracked_restore.Outcome.RESTORED:
            restorable[path] = tracked_files[path]
            restored[path] = check.created
            continue
        missing.append(path)
        if check.outcome is tracked_restore.Outcome.FAILED:
            failed.add(path)
    return MissingTrackedFiles(
        missing=ownership.MissingTracked(
            paths=missing, failed=frozenset(failed), checkout_attempted=True
        ),
        restorable=restorable,
        restored=restored,
    )
