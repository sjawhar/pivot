"""cloudpickle's own module; Pivot reads only its class tracker and the builder and state setter of
its reduce of a function (``executor.core``)."""

from collections.abc import Mapping
from types import CellType, CodeType, FunctionType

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
