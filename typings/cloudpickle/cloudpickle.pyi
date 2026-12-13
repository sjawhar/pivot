"""cloudpickle's own module; Pivot reads only its class tracker, the builder and state setter of
its reduce of a function, its reduce of a module and the names of the globals a code object reads
(``executor.core``)."""

from collections.abc import Callable, Mapping
from types import CellType, CodeType, FunctionType, ModuleType

_DYNAMIC_CLASS_TRACKER_BY_ID: Mapping[str, type]

def _make_function(
    code: CodeType,
    globals: dict[str, object],
    name: str | None,
    argdefs: tuple[object, ...] | None,
    closure: tuple[CellType, ...] | None,
) -> FunctionType: ...
def _function_setstate(
    obj: FunctionType, state: tuple[dict[str, object], dict[str, object]]
) -> None: ...
def _module_reduce(obj: ModuleType) -> tuple[Callable[..., ModuleType], tuple[object, ...]]: ...
def _extract_code_globals(co: CodeType) -> dict[str, None]: ...
