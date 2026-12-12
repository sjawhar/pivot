"""Type stubs for loky's pickling helpers."""

import pickle
from collections.abc import Callable, Mapping
from typing import Any

from _typeshed import SupportsWrite

def dump(
    obj: object,
    file: SupportsWrite[bytes],
    reducers: Mapping[type, Callable[[Any], Any]] | None = None,
    protocol: int | None = None,
) -> None:
    """Pickle ``obj`` into ``file`` with loky's pickler (``loky.set_loky_pickler``)."""
    ...

# loky's configurable pickler adds these reducers after initializing the configured base.
def dumps(
    obj: object,
    reducers: Mapping[type, Callable[[Any], object]] | None = None,
    protocol: int | None = None,
) -> memoryview: ...
def get_loky_pickler() -> type[pickle.Pickler]: ...
def get_loky_pickler_name() -> str: ...
def set_loky_pickler(loky_pickler: str | None = None) -> None: ...

# Marks fd inheritable and returns it (POSIX).
def _mk_inheritable(fd: int) -> int: ...
