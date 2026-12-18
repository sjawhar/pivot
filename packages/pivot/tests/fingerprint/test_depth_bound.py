import importlib.machinery
import importlib.util
import os
import pathlib
import sys
import threading
import types
from collections.abc import Callable
from typing import Any

import pytest
import ruamel.yaml.composer
import ruamel.yaml.constructor
from tests import helpers

from pivot import depth_bound, fingerprint, gc_guard, import_origin, loaded_source, project
from pivot import state_dir as state_dir_mod
from pivot.config import io as config_io
from pivot.config import models as config_models
from pivot.storage import state

# Each case arranges one handler that catches more than `RecursionError` on the fingerprint path,
# with one call in its body made to reach a recursion bound (`_helper_bound_first_call`), and gives
# a call that runs the handler and the answer that call gives where no bound is reached.
type _Arranged = tuple[Callable[[], object], object]
type _Arrange = Callable[[pathlib.Path, pytest.MonkeyPatch, list[str]], _Arranged]


def _helper_bound_first_call(calls: list[str]) -> None:
    """Record the calling thread's name; the first call raises ``RecursionError``, as any call
    does where the stack below it has nearly reached the recursion limit."""
    calls.append(threading.current_thread().name)
    if len(calls) == 1:
        raise RecursionError("maximum recursion depth exceeded")


def _helper_bound_once(
    monkeypatch: pytest.MonkeyPatch, owner: object, name: str, calls: list[str]
) -> None:
    """Make ``owner.name`` reach a recursion bound on its first call, and run as before on every
    later call."""
    real = getattr(owner, name)

    def bounded(*args: Any, **kwargs: Any) -> Any:
        _helper_bound_first_call(calls)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, bounded)


class _HelperBoundFinder:
    """A ``sys.meta_path`` finder, as an editable install adds, that finds the module ``name`` at
    ``path`` and reaches a recursion bound the first time it is asked."""

    def __init__(self, name: str, path: pathlib.Path, calls: list[str]) -> None:
        self.name: str = name
        self.path: pathlib.Path = path
        self.calls: list[str] = calls

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.name:
            return None
        _helper_bound_first_call(self.calls)
        return importlib.util.spec_from_file_location(fullname, self.path)


class _HelperMarkedByProperty:
    """An object whose class reads the by-name mark through a property (set below), which
    reaches a recursion bound the first time it runs and gives the object itself after."""

    def __init__(self, calls: list[str]) -> None:
        self.calls: list[str] = calls


def _helper_read_mark(holder: _HelperMarkedByProperty) -> object:
    _helper_bound_first_call(holder.calls)
    return holder


setattr(_HelperMarkedByProperty, fingerprint._BY_NAME_MARK, property(_helper_read_mark))


def _helper_finder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], name: str
) -> pathlib.Path:
    """Put a `_HelperBoundFinder` of module ``name`` first on ``sys.meta_path``; the file it
    finds."""
    path = tmp_path / f"{name}.py"
    path.write_text("VALUE = 1\n")
    monkeypatch.setattr(sys, "meta_path", [_HelperBoundFinder(name, path, calls), *sys.meta_path])
    return path


def _arrange_worker_spec(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """`loaded_source.worker_spec`, whose result each later call of a session takes."""
    path = _helper_finder(tmp_path, monkeypatch, calls, "bound_worker_spec")
    monkeypatch.setattr(loaded_source, "_worker_specs", {})
    return lambda: loaded_source.worker_spec("bound_worker_spec").origin, (
        "file",
        os.path.realpath(path),
    )


def _arrange_held_suspects(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The held modules a worker would import from elsewhere (`loaded_source._held_suspects`): the
    program holds `bound_held` from one directory, and a worker's `sys.path` finds it in another."""
    held, elsewhere = tmp_path / "held" / "bound_held.py", tmp_path / "worker" / "bound_held.py"
    for path in (held, elsewhere):
        path.parent.mkdir()
        path.write_text("VALUE = 1\n")
    spec = importlib.util.spec_from_file_location("bound_held", held)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "bound_held", module)
    monkeypatch.syspath_prepend(str(elsewhere.parent))
    monkeypatch.setattr(loaded_source, "_worker_specs", {})
    _helper_bound_once(monkeypatch, import_origin, "of_module", calls)
    return lambda: loaded_source._held_suspects({"bound_held": module}, set()), {
        "bound_held": ("file", os.path.realpath(held))
    }


def _arrange_module_spec(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """`fingerprint._module_spec_without_import` of a name only a `sys.meta_path` finder finds."""
    path = _helper_finder(tmp_path, monkeypatch, calls, "bound_module_spec")

    def origin() -> object:
        spec = fingerprint._module_spec_without_import("bound_module_spec")
        return None if spec is None else spec.origin

    return origin, str(path)


def _helper_project(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for directory in (tmp_path / ".pivot", tmp_path / ".git"):
        directory.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)


def _helper_unsafe_config(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: list[str],
    owner: object,
    name: str,
) -> _Arranged:
    """`core.unsafe_fingerprinting`, set in the project's configuration, read with ``owner.name``,
    a call of that read, reaching a recursion bound on its first call."""
    _helper_project(tmp_path, monkeypatch)
    (tmp_path / ".pivot" / "config.yaml").write_text("core:\n  unsafe_fingerprinting: true\n")
    _helper_bound_once(monkeypatch, owner, name, calls)
    return fingerprint._is_unsafe_fingerprinting_enabled, True


def _arrange_unsafe_config(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The setting, where reading the merged configuration reaches the bound."""
    return _helper_unsafe_config(tmp_path, monkeypatch, calls, config_io, "get_merged_config")


def _arrange_config_composition(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The setting, where composing the project's config file reaches the bound, inside the
    handler of `config_files._ConfigComposer.compose_document`."""
    composer = ruamel.yaml.composer.Composer
    return _helper_unsafe_config(tmp_path, monkeypatch, calls, composer, "compose_document")


def _arrange_config_construction(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The setting, where building the project's config file reaches the bound, inside the
    handler of `config_files._ConfigConstructor.construct_object`."""
    constructor = ruamel.yaml.constructor.RoundTripConstructor
    return _helper_unsafe_config(tmp_path, monkeypatch, calls, constructor, "construct_object")


def _arrange_config_merge(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The setting, where merging the config files reaches the bound, inside
    `config_files.refusing_too_deep`, which names a file there."""
    return _helper_unsafe_config(tmp_path, monkeypatch, calls, config_io, "_merged")


def _arrange_config_checkout_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The setting, where validating a checkout mode of the merged configuration reaches the
    bound, inside the handler of `config.models._checkout_mode_item`."""
    guard = types.SimpleNamespace(pause_gc=gc_guard.pause_gc)
    monkeypatch.setattr(config_models, "gc_guard", guard)
    return _helper_unsafe_config(tmp_path, monkeypatch, calls, guard, "pause_gc")


def _arrange_by_name_mark(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """`fingerprint.fingerprinted_by_name` of an object whose class reads the mark through a
    property."""
    marked = _HelperMarkedByProperty(calls)
    return lambda: fingerprint.fingerprinted_by_name(marked), True


def _arrange_producing_state_dir(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The state directory a cache entry made now is filed under."""
    _helper_project(tmp_path, monkeypatch)
    _helper_bound_once(monkeypatch, state_dir_mod, "locate_state_dir", calls)
    return fingerprint._producing_state_dir, tmp_path / ".pivot"


def _arrange_state_db(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """The state database the fingerprint caches read, which a failed open leaves unread until
    the state directory changes."""
    _helper_bound_once(monkeypatch, state, "StateDB", calls)
    return lambda: fingerprint._get_state_db() is not None, True


def _arrange_manifest_row(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """A stage's manifest, read from the manifest cache, which a run flushed it to."""
    module = helpers.project_module(root, "def run() -> str:\n    return 'value'\n", "bound_row")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    manifest = fingerprint.get_stage_fingerprint_cached("s/run", module.run)
    fingerprint.flush_manifest_cache()
    _helper_bound_once(monkeypatch, state.StateDB, "get_raw", calls)
    return lambda: fingerprint._try_manifest_cache_hit("s/run", module.run), manifest


def _arrange_ast_row(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> _Arranged:
    """A function's code hash, read from the AST hash cache, which a run flushed it to."""
    module = helpers.project_module(root, "def run() -> str:\n    return 'value'\n", "bound_ast")
    expected = fingerprint.hash_function_ast(module.run)
    fingerprint.flush_ast_hash_cache()
    fingerprint._hash_function_ast_cache.clear()
    _helper_bound_once(monkeypatch, state.StateDB, "get_ast_hash", calls)
    return lambda: fingerprint.hash_function_ast(module.run), expected


def _helper_assert_met_again_at_a_fixed_depth(arranged: _Arranged, calls: list[str]) -> None:
    """The call, made at its caller's depth (`depth_bound.first_at_caller_depth`), ends where the
    handler caught the bound and is made again at a fixed depth, on another thread, which gives
    the answer: the handler's own fallback is not the answer."""
    call, expected = arranged
    caller = threading.current_thread().name

    assert depth_bound.first_at_caller_depth(call) == expected
    first, *later = calls
    assert first == caller and later and caller not in later, (
        f"the bound was not met again at a fixed depth: {calls}"
    )


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_arrange_worker_spec, id="worker_spec"),
        pytest.param(_arrange_held_suspects, id="held_suspects"),
        pytest.param(_arrange_module_spec, id="module_spec_without_import"),
        pytest.param(_arrange_unsafe_config, id="unsafe_fingerprinting_config"),
        pytest.param(_arrange_config_composition, id="config_compose_document"),
        pytest.param(_arrange_config_construction, id="config_construct_object"),
        pytest.param(_arrange_config_merge, id="config_refusing_too_deep"),
        pytest.param(_arrange_config_checkout_mode, id="config_checkout_mode_item"),
        pytest.param(_arrange_by_name_mark, id="fingerprinted_by_name"),
        pytest.param(_arrange_producing_state_dir, id="producing_state_dir"),
    ],
)
def test_a_bound_reached_in_a_handled_lookup_is_met_again_at_a_fixed_depth(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, arrange: _Arrange
) -> None:
    """A lookup of the fingerprint path whose handler catches every error, and leaves a fallback
    in place of one, gives each caller the same answer: a recursion bound reached in it at the
    caller's depth is met again at a fixed depth, as at every other bound site, so no deeper
    caller gets the fallback."""
    calls = list[str]()
    _helper_assert_met_again_at_a_fixed_depth(arrange(tmp_path, monkeypatch, calls), calls)


@pytest.mark.parametrize(
    "arrange",
    [
        pytest.param(_arrange_state_db, id="state_db"),
        pytest.param(_arrange_manifest_row, id="manifest_row"),
        pytest.param(_arrange_ast_row, id="ast_hash_row"),
    ],
)
def test_a_bound_reached_in_a_cache_read_is_met_again_at_a_fixed_depth(
    same_stat_project: pathlib.Path, monkeypatch: pytest.MonkeyPatch, arrange: _Arrange
) -> None:
    """A fingerprint cache read whose handler counts every error as a miss: a recursion bound
    reached in it at the caller's depth is met again at a fixed depth, which reads the cache."""
    calls = list[str]()
    _helper_assert_met_again_at_a_fixed_depth(arrange(same_stat_project, monkeypatch, calls), calls)
