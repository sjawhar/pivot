"""Pivot reads where a module it holds comes from (`import_origin.of_module`, through
`view_finder.held_origin` and `fingerprint._held_module`) as the program reads that module: a
module whose `__getattr__` serves `__file__` by that file, a module subclass's or a module
level one (PEP 562), so the module keeps its distribution's `dist:` key; a module `LazyLoader`
deferred without running its body in Pivot's process; and a module whose attribute reads raise
another error than `AttributeError` by what it holds, without that error stopping the stage's
check."""

import importlib.machinery
import importlib.util
import pathlib
import sys
import types
from typing import TYPE_CHECKING, override

import pytest

from pivot import fingerprint, installed_distributions, loaded_source, view_finder
from tests import installed_dists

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


class _Raising(types.ModuleType):
    """A module whose every attribute read raises a `RuntimeError`."""

    @override
    def __getattribute__(self, name: str) -> object:
        raise RuntimeError(f"no read of {name}")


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


def _helper_held(
    kind: str, name: str, file: pathlib.Path
) -> tuple[types.ModuleType, types.ModuleType]:
    """The plain module `name` of `file`, its body run, and the module of `kind` a program holds
    for it."""
    plain = _helper_loaded(name, file, lazy=False)
    if kind == "forwarding":
        return plain, _Forwarding(name, plain)
    if kind == "module-level-getattr":
        module = types.ModuleType(name)

        def served(attribute: str) -> object:
            return getattr(plain, attribute)

        vars(module)["__getattr__"] = served
        return plain, module
    if kind == "raising":
        module = _Raising(name)
        object.__getattribute__(module, "__dict__").update(vars(plain))
        return plain, module
    return plain, _helper_loaded(name, file, lazy=True)


_KINDS = ["forwarding", "module-level-getattr", "deferred-by-lazyloader", "raising"]

_READERS: "dict[str, Callable[[types.ModuleType], object]]" = {
    "held-origin": lambda module: view_finder.held_origin(module, None),
    "held-module": fingerprint._held_module,
}


@pytest.mark.parametrize("reader", list(_READERS))
@pytest.mark.parametrize("kind", _KINDS)
def test_a_held_module_is_read_as_its_program_reads_it(
    tmp_path: pathlib.Path, reader: str, kind: str
) -> None:
    """`vr_hm`'s body marks each run. Pivot reads the module it holds as it reads the plain module
    of its file: a forwarding module, which holds no `__file__` but serves its target's, by that
    file; a module `LazyLoader` deferred without running its body; a module whose attribute reads
    raise by the attributes it holds."""
    file = tmp_path / "vr_hm.py"
    ran = tmp_path / "ran"
    file.write_text(f"with open({str(ran)!r}, 'a') as ran:\n    ran.write('+')\n")
    plain, module = _helper_held(kind, "vr_hm", file)
    read = _READERS[reader]

    expected = read(plain)
    answer = read(module)

    assert answer == expected
    assert ran.read_text() == "+"


def test_a_held_module_whose_attribute_reads_raise_is_checked_by_what_it_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program holds `vr_hr`, whose attribute reads raise, from the file a worker's
    `sys.path` finds: the stage's check of its workers' imports finds the two the same, and its
    error does not stop the check."""
    file = tmp_path / "vr_hr.py"
    file.write_text("VALUE = 1\n")
    _plain, module = _helper_held("raising", "vr_hr", file)
    monkeypatch.setitem(sys.modules, "vr_hr", module)
    monkeypatch.setattr(loaded_source, "_held", {"vr_hr": module})
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    monkeypatch.setattr(loaded_source, "_confirmed", type(loaded_source._confirmed)())
    monkeypatch.setattr(loaded_source, "_confirmed_held", type(loaded_source._confirmed_held)())

    with fingerprint.stage_fingerprint_scope("p/s", None):
        loaded_source.check_worker_imports({"module:vr_hr": ""}, ())


@pytest.mark.parametrize("kind", _KINDS)
def test_a_held_module_keeps_its_distributions_key(tmp_path: pathlib.Path, kind: str) -> None:
    """`fix-lib`, installed from its path, holds `fixlib`. The module the program holds for it
    gives the stage `fix-lib`'s `dist:` key, as the plain module of its file does."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    installed_dists.install(
        venv,
        str(
            installed_dists.write_library(
                tmp_path / "src", "Fix_Lib", "fixlib", installed_dists.FIXLIB_ALONE
            )
        ),
    )
    site = venv.site_packages
    plain, module = _helper_held(kind, "fixlib", site / "fixlib" / "__init__.py")
    pivot_dirs = (str(installed_dists.pivot_package_dir()),)

    reached = [fingerprint._held_module(held) for held in (plain, module)]
    assert None not in reached

    found = [
        installed_distributions.distribution_keys(
            {"fixlib": held}, [str(site)], pivot_dirs, foresee=None
        )
        for held in reached
        if held is not None
    ]

    assert list(found[0].keys) == ["dist:fix-lib"]
    assert found[1] == found[0]
