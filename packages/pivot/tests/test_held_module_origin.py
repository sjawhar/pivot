"""Pivot reads where a module it holds comes from (`import_origin.of_module`, through
`view_finder.held_origin` and `fingerprint._held_module`) as the program reads that module: a
module whose `__getattr__` serves `__file__` by that file, and a module `LazyLoader` deferred
without running its body in Pivot's process."""

import importlib.machinery
import importlib.util
import pathlib
import types
from typing import TYPE_CHECKING, override

import pytest

from pivot import fingerprint, view_finder

if TYPE_CHECKING:
    from collections.abc import Callable


class _Forwarding(types.ModuleType):
    """A module that serves each attribute it lacks from `target`, as a lazy proxy module does."""

    def __init__(self, name: str, target: types.ModuleType) -> None:
        super().__init__(name)
        self.target: types.ModuleType = target

    @override
    def __getattr__(self, name: str) -> object:
        return getattr(self.target, name)


def _helper_loaded(name: str, file: pathlib.Path, *, lazy: bool) -> types.ModuleType:
    """Module `name` loaded from `file`, its body run, or deferred by `LazyLoader` to its first
    attribute read."""
    loader = importlib.machinery.SourceFileLoader(name, str(file))
    spec = importlib.util.spec_from_file_location(
        name, file, loader=importlib.util.LazyLoader(loader) if lazy else loader
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_READERS: "dict[str, Callable[[types.ModuleType], object]]" = {
    "held-origin": lambda module: view_finder.held_origin(module, None),
    "held-module": fingerprint._held_module,
}


@pytest.mark.parametrize("reader", list(_READERS))
@pytest.mark.parametrize("kind", ["forwarding", "deferred-by-lazyloader"])
def test_a_held_module_is_read_as_its_program_reads_it(
    tmp_path: pathlib.Path, reader: str, kind: str
) -> None:
    """`vr_hm`'s body marks each run. Pivot reads the module it holds as it reads the plain module
    of its file: a forwarding module, which holds no `__file__` but serves its target's, by that
    file; a module `LazyLoader` deferred without running its body."""
    file = tmp_path / "vr_hm.py"
    ran = tmp_path / "ran"
    file.write_text(f"with open({str(ran)!r}, 'a') as ran:\n    ran.write('+')\n")
    plain = _helper_loaded("vr_hm", file, lazy=False)
    if kind == "forwarding":
        module = _Forwarding("vr_hm", plain)
    else:
        module = _helper_loaded("vr_hm", file, lazy=True)
    read = _READERS[reader]

    expected = read(plain)
    answer = read(module)

    assert answer == expected
    assert ran.read_text() == "+"
