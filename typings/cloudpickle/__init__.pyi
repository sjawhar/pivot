import pickle
from collections.abc import Callable
from types import FunctionType, ModuleType
from typing import ClassVar, override

from _typeshed import SupportsWrite

__version__: str
DEFAULT_PROTOCOL: int

class Pickler(pickle.Pickler):
    def __init__(
        self,
        file: SupportsWrite[bytes],
        protocol: int | None = None,
        buffer_callback: Callable[[pickle.PickleBuffer], object] | None = None,
    ) -> None: ...
    # The protocol it pickles with, which Pivot's executor hands an object's own ``__reduce_ex__``.
    proto: int
    # cloudpickle defines it as a method, where typeshed's ``pickle.Pickler`` has an attribute.
    @override
    def reducer_override(self, obj: object) -> object: ...  # pyright: ignore[reportIncompatibleMethodOverride] - see above
    # Private: Pivot's executor overrides it to read the reduce value it gives a function.
    def _dynamic_function_reduce(self, func: FunctionType) -> tuple[object, ...]: ...
    # Private: Pivot's executor sends a function, by its own type, through it.
    def _function_reduce(self, obj: FunctionType) -> object: ...
    # Private: Pivot's tests compare its keys (types, and the function ``abc.abstractmethod``) with
    # the types Pivot's executor sends with cloudpickle's pickler.
    _dispatch_table: ClassVar[dict[object, Callable[..., object]]]

def dump(obj: object, file: SupportsWrite[bytes], protocol: int | None = None) -> None: ...
def dumps(obj: object, protocol: int | None = None) -> bytes: ...
def list_registry_pickle_by_value() -> set[str]: ...
def register_pickle_by_value(module: ModuleType) -> None: ...
def unregister_pickle_by_value(module: ModuleType) -> None: ...
