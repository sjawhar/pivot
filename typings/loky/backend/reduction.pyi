"""Type stubs for loky's pickling helpers."""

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

# Marks fd inheritable and returns it (POSIX).
def _mk_inheritable(fd: int) -> int: ...
