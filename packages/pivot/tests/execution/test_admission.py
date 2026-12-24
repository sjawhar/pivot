"""`admission`: the check before a run starts its child processes, with real probe interpreters."""

import errno
import functools
import importlib
import importlib.machinery
import importlib.util
import json
import multiprocessing.process
import os
import pathlib
import py_compile
import shutil
import socket
import subprocess
import sys
import sysconfig
import threading
import time
import tomllib
import types
import uuid
import zipfile
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast, final

import pytest
from packaging import specifiers, version

from pivot import (
    config,
    discovery,
    exceptions,
    fingerprint,
    loaded_source,
    loaders,
    path_walk,
    restored_load,
    restored_records,
    view_finder,
)
from pivot import types as pivot_types
from pivot.cli import _run_common
from pivot.executor import admission
from pivot.executor import core as executor_core
from pivot.storage import cache, listing, lock, restore_record, workspace
from tests import conftest, editable_finders, helpers, installed_dists
from tests import test_import_origin as origins
from tests import test_import_origin_relay as relay_rows
from tests import test_import_origin_site as site_startup

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from pytest_mock import MockerFixture


pytestmark = pytest.mark.usefixtures("fact_check")


def _hidden_description(name: str) -> str:
    """Find expected library locations independently of Pivot's candidate and origin helpers."""
    spec = importlib.util.find_spec(name)
    assert spec is not None, name
    if spec.has_location:
        assert spec.origin is not None
        return os.path.realpath(spec.origin)
    assert spec.submodule_search_locations is not None, name
    return "a namespace package in " + ", ".join(
        sorted(os.path.realpath(entry) for entry in spec.submodule_search_locations)
    )


def _assert_hidden_details(message: str, items: Sequence[str], reason: str | None = None) -> None:
    assert message.count(" would replace module ") == len(items), message
    assert [message.count(item) for item in items] == [1] * len(items), message
    assert message.count("Rename each of these files or folders.") == 1, message
    assert "child process" in message.lower(), message
    assert "working directory" in message.lower(), message
    assert "project folder" in message.lower(), message
    if reason is None:
        assert "could not" not in message.lower(), message
    else:
        assert reason.strip(), reason
        assert message.count(reason) == 1, message
        assert "could not" in message.lower(), message
        assert "confirm" in message.lower(), message


def _hidden_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: Mapping[str, str],
    cwd: str = ".",
) -> pathlib.Path:
    root = tmp_path / "project"
    root.mkdir()
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / cwd).mkdir(exist_ok=True)
    monkeypatch.chdir(root / cwd)
    monkeypatch.syspath_prepend(root)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    return root


def _assert_hidden(root: pathlib.Path | None, modules: Sequence[str], items: Sequence[str]) -> None:
    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN, None)
    _assert_hidden_details(str(caught.value), items)


_HIDDEN_EXTENSION = f"copy{importlib.machinery.EXTENSION_SUFFIXES[0]}"


@pytest.mark.parametrize(
    ("files", "entries", "direction", "cwd"),
    [
        pytest.param({"yaml/__init__.py": ""}, [("yaml/", "yaml")], "text", ".", id="row-1"),
        pytest.param({"random.py": ""}, [("random.py", "random")], "text", ".", id="row-2"),
        pytest.param({"copy.py": ""}, [("copy.py", "copy")], "text", ".", id="row-3"),
        pytest.param(
            {"calendar.py": ""}, [("calendar.py", "calendar")], "yaml-save", ".", id="row-4"
        ),
        pytest.param(
            {"pandas/__init__.py": ""}, [("pandas/", "pandas")], "yaml-save", ".", id="row-7"
        ),
        pytest.param(
            {"yaml/__init__.py": "", "random.py": ""},
            [("random.py", "random"), ("yaml/", "yaml")],
            "text",
            ".",
            id="row-8",
        ),
        pytest.param(
            {"random.pyc": "bad bytecode"}, [("random.pyc", "random")], "text", ".", id="row-9-pyc"
        ),
        pytest.param(
            {_HIDDEN_EXTENSION: "bad extension"},
            [(_HIDDEN_EXTENSION, "copy")],
            "text",
            ".",
            id="row-9-extension",
        ),
        pytest.param({"pivot/__init__.py": ""}, [("pivot/", "pivot")], "text", ".", id="row-10"),
        pytest.param({"ruamel/__init__.py": ""}, [("ruamel/", "ruamel")], "text", ".", id="row-11"),
        pytest.param(
            {"sub/random.py": ""}, [("sub/random.py", "random")], "text", "sub", id="row-14"
        ),
        pytest.param({"random.py": ""}, [("random.py", "random")], "text", "sub", id="row-15"),
    ],
)
def test_hidden_child_dependency_names_the_entry_and_library(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    files: Mapping[str, str],
    entries: list[tuple[str, str]],
    direction: str,
    cwd: str,
) -> None:
    """Rows 1-4, 7-11, 14-15: root and cwd candidates name exactly the dependencies they hide."""
    items = [
        f"{shown} would replace module '{name}' ({_hidden_description(name)})"
        for shown, name in entries
    ]
    modules: frozenset[str] = (
        loaders.YAML.imports_on_save if direction == "yaml-save" else loaders.Text.imports_on_save
    )
    root = _hidden_project(tmp_path, monkeypatch, files, cwd)
    _assert_hidden(root, tuple(modules), items)


@pytest.mark.parametrize(
    ("files", "direction", "cwd", "probes"),
    [
        pytest.param({"calendar.py": ""}, "text", ".", True, id="row-5"),
        pytest.param({"calendar.py": ""}, "yaml-load", ".", True, id="row-6"),
        pytest.param({"sub/csv.py": ""}, "text", "sub", True, id="row-16"),
        pytest.param({"yaml/data.txt": "data"}, "text", ".", False, id="row-17"),
        pytest.param({"time.py": ""}, "text", ".", False, id="row-18"),
        pytest.param({"mylib/__init__.py": ""}, "text", ".", False, id="row-19"),
        pytest.param({"src/yaml/__init__.py": ""}, "text", ".", False, id="row-20"),
        pytest.param({"html/__init__.py": "", "colorsys.py": ""}, "text", ".", True, id="row-22"),
    ],
)
def test_a_candidate_that_hides_no_child_import_is_allowed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    files: Mapping[str, str],
    direction: str,
    cwd: str,
    probes: bool,
) -> None:
    """Rows 5-6, 16-20, 22: no false refusal; no suspects means no probe at all."""
    modules: frozenset[str] = (
        loaders.YAML.imports_on_load | loaders.Text.imports_on_save
        if direction == "yaml-load"
        else loaders.Text.imports_on_save
    )
    root = _hidden_project(tmp_path, monkeypatch, files, cwd)
    spy = mocker.spy(admission, "_probe_children")
    assert (
        admission.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN, None)
        is None
    )
    assert bool(spy.call_count) is probes


def test_the_managers_main_imports_are_checked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 12: replaying the coordinator's main script adds its click import to manager names."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    main = tmp_path / "main.py"
    main.write_text("import click\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    _assert_hidden(root, (), [item])


def _helper_main_from_path(main: pathlib.Path) -> dict[str, str]:
    return {"init_main_from_path": str(main)}


def _helper_main_from_name(main: pathlib.Path) -> dict[str, str]:
    return {"init_main_from_name": main.stem}


@pytest.mark.parametrize(
    "preparation",
    [
        pytest.param(_helper_main_from_path, id="from-path"),
        pytest.param(_helper_main_from_name, id="from-name"),
    ],
)
def test_an_edited_main_is_probed_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    preparation: Callable[[pathlib.Path], dict[str, str]],
) -> None:
    """Rows 12 and 34: the next manager replays the main source as it is then, so the next
    check's names follow that source's content, not only its name or path."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    mains = tmp_path / "mains"
    mains.mkdir()
    main = mains / f"pivot_edited_main_{uuid.uuid4().hex}.py"
    main.write_text("pass\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: preparation(main))
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(mains)
    monkeypatch.syspath_prepend(root)
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    main.write_text("import click\n")
    _assert_hidden(root, (), [item])


def test_an_edited_helper_of_main_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Rows 12 and 34: the manager replays a main that imports a helper from outside the project
    and every library. Each check probes every child again, so the check after only the helper's
    content changes refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    helper_dir = tmp_path / "driver"
    helper_dir.mkdir()
    helper = helper_dir / "driver_helper.py"
    helper.write_text("pass\n")
    main = tmp_path / "main.py"
    main.write_text("import driver_helper\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.setenv("PYTHONPATH", str(helper_dir))
    monkeypatch.syspath_prepend(helper_dir)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(admission, "_probe_children")
    for _ in range(2):
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        )
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    helper.write_text("import click\n")
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the helper's edit is measured by the next check's probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


# The manager's run of the coordinator's main. Each check probes every child again.

_HARMLESS_SUSPECTS = {"html/__init__.py": "", "colorsys.py": "", "click/__init__.py": ""}


def _probe_reason(spy: "MagicMock") -> str | None:
    """The failure reason the latest `_probe_children` call returned, None when it succeeded."""
    return cast("tuple[object, str | None]", spy.spy_return)[1]


@pytest.mark.parametrize(
    ("files", "loader_modules", "refused", "probe_failed"),
    [
        pytest.param(
            {
                "joblib.py": (
                    'raise ModuleNotFoundError("No module named \'joblib\'", name="joblib")\n'
                )
            },
            (),
            False,
            False,
            id="row-51-joblib-not-installed",
        ),
        pytest.param(
            {"numpy.py": 'raise ModuleNotFoundError("No module named \'numpy\'", name="numpy")\n'},
            (),
            False,
            False,
            id="row-51-numpy-not-installed",
        ),
        pytest.param(
            {"joblib.py": 'raise ImportError("this joblib cannot be imported")\n'},
            (),
            False,
            False,
            id="row-52-joblib-import-error",
        ),
        pytest.param(
            {"numpy.py": 'raise ImportError("this numpy cannot be imported")\n'},
            (),
            False,
            False,
            id="row-52-numpy-import-error",
        ),
        pytest.param(
            {"joblib.py": "import pivot_test_absent_dependency\n"},
            (),
            False,
            False,
            id="row-52-joblib-missing-dependency",
        ),
        pytest.param(
            {
                "joblib.py": (
                    'import calendar\nraise ImportError("joblib failed after importing calendar")\n'
                )
            },
            (),
            True,
            False,
            id="row-52-joblib-failed-import-keeps-dependency",
        ),
        pytest.param(
            {
                "joblib.py": (
                    "import calendar\n"
                    'VALUE = calendar.VALUE if hasattr(calendar, "VALUE") else None\n'
                )
            },
            (),
            True,
            False,
            id="row-53-joblib-import-measured",
        ),
        pytest.param(
            {
                "pivot_test_required.py": (
                    'raise ImportError("this loader module cannot be imported")\n'
                )
            },
            ("pivot_test_required",),
            True,
            True,
            id="row-54-required-import-error",
        ),
        pytest.param(
            {},
            ("pivot_test_not_installed",),
            True,
            True,
            id="row-54-required-not-installed",
        ),
        pytest.param(
            {"pivot_test_required.py": "import pivot_test_absent_dependency\n"},
            ("pivot_test_required",),
            True,
            True,
            id="row-54-required-missing-dependency",
        ),
        pytest.param(
            {"joblib.py": 'raise ImportError("this joblib cannot be imported")\n'},
            ("joblib",),
            True,
            True,
            id="row-54-required-also-optional",
        ),
        pytest.param(
            {"pivot_test_required.py": "import calendar\n"},
            ("pivot_test_required",),
            True,
            False,
            id="row-55-required-import-measured",
        ),
        pytest.param(
            {"joblib.py": 'raise RuntimeError("this joblib fails")\n'},
            (),
            True,
            True,
            id="row-56-optional-runtime-error",
        ),
        pytest.param(
            {"pivot_test_required.py": 'raise RuntimeError("this loader module fails")\n'},
            ("pivot_test_required",),
            True,
            True,
            id="row-56-required-runtime-error",
        ),
    ],
)
def test_child_admission_preserves_worker_import_policy(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    files: Mapping[str, str],
    loader_modules: tuple[str, ...],
    refused: bool,
    probe_failed: bool,
) -> None:
    """Rows 51-56: hold the probe to the worker's fallback without hiding required failures."""
    items = [f"calendar.py would replace module 'calendar' ({_hidden_description('calendar')})"]
    root = _hidden_project(tmp_path, monkeypatch, {"calendar.py": ""})
    outside = tmp_path / "outside"
    outside.mkdir()
    for name, text in files.items():
        (outside / name).write_text(text)
    monkeypatch.setenv("PYTHONPATH", str(outside))
    monkeypatch.syspath_prepend(str(outside))
    spy = mocker.spy(admission, "_probe_children")

    message: str | None = None
    try:
        assert (
            admission.refuse_hidden_dependencies(
                root, loader_modules, executor_core.POOL_CHILDREN, None
            )
            is None
        )
    except exceptions.HiddenDependencyError as error:
        message = str(error)

    assert spy.call_count == 1, "the calendar suspect must trigger the child probes"
    reason = _probe_reason(spy)
    if not loader_modules:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from pivot.executor import worker; "
                    "worker._set_deterministic_seeds(); "
                    'print(worker._execute_with_joblib_protection(lambda: "ran", {}))'
                ),
            ],
            cwd=root,
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert (proc.returncode == 0 and proc.stdout.strip().endswith("ran")) == (
            _probe_reason(spy) is None
        ), proc.stdout + proc.stderr

    assert (reason is not None) is probe_failed, reason
    assert (message is not None) is refused, message
    if message is not None:
        if reason is not None:
            assert reason.startswith("worker: "), reason
        _assert_hidden_details(message, items, reason)


# An outside numpy that fails under the worker's optional-import fallback.
_FAILING_NUMPY = 'raise ImportError("this numpy cannot be imported")\n'
# An outside numpy that asks for calendar's spec, which loads no module, and then fails.
_CALENDAR_QUERY_NUMPY = """\
import importlib.util
import sys

assert importlib.util.find_spec("calendar") is not None
assert "calendar" not in sys.modules
raise ImportError("this numpy cannot be imported after its query")
"""
# The folders of tmp_path the worker path starts with, in this order.
_ROOT_FIRST = ("project", "outside")


@pytest.mark.parametrize(
    ("files", "links", "outside_files", "worker_head", "refused"),
    [
        pytest.param(
            {"numpy.py": ""},
            (),
            {"numpy.py": _FAILING_NUMPY},
            _ROOT_FIRST,
            [("numpy.py", "numpy")],
            id="row-57-import-error",
        ),
        pytest.param(
            {"numpy.py": ""},
            (),
            {"numpy.py": 'raise ModuleNotFoundError("No module named \'numpy\'", name="numpy")\n'},
            _ROOT_FIRST,
            [("numpy.py", "numpy")],
            id="row-57-not-installed",
        ),
        pytest.param(
            {"numpy.py": ""},
            (),
            {"numpy.py": "import pivot_test_absent_dependency\n"},
            _ROOT_FIRST,
            [("numpy.py", "numpy")],
            id="row-57-missing-dependency",
        ),
        pytest.param(
            {"probe_optional_dependency.py": ""},
            (),
            {
                "numpy.py": "import probe_optional_dependency\n",
                "probe_optional_dependency.py": 'raise ImportError("this dependency fails")\n',
            },
            _ROOT_FIRST,
            [("probe_optional_dependency.py", "probe_optional_dependency")],
            id="row-57-nested-candidate",
        ),
        pytest.param(
            {"calendar.py": ""},
            (),
            {"numpy.py": _CALENDAR_QUERY_NUMPY},
            _ROOT_FIRST,
            [],
            id="row-57-spec-query-control",
        ),
        pytest.param(
            {},
            ("numpy.py",),
            {"numpy.py": _FAILING_NUMPY},
            _ROOT_FIRST,
            [],
            id="row-57-alias-control",
        ),
        pytest.param(
            {"numpy.py": ""},
            (),
            {"numpy.py": _FAILING_NUMPY},
            ("outside", "project"),
            [],
            id="row-57-earlier-library-control",
        ),
    ],
)
def test_an_optional_candidate_survives_a_failed_clean_load(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    files: Mapping[str, str],
    links: Sequence[str],
    outside_files: Mapping[str, str],
    worker_head: tuple[str, ...],
    refused: Sequence[tuple[str, str]],
) -> None:
    """Row 57: a non-alias candidate whose clean substitute starts to load stays the winner when
    that load fails under the optional fallback, also for a name the optional module imports. A
    spec query, an alias (`links`, to the outside file) and an earlier library record no winner.
    Each refusal names, as the clean module, the outside file of the refused entry's name."""
    root = _hidden_project(tmp_path, monkeypatch, files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "joblib.py").write_text('raise ImportError("this joblib cannot be imported")\n')
    for name, text in outside_files.items():
        (outside / name).write_text(text)
    for name in links:
        (root / name).symlink_to(outside / name)
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(worker_head):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    items = [
        f"{shown} would replace module '{name}' ({os.path.realpath(outside / shown)})"
        for shown, name in refused
    ]
    spy = mocker.spy(admission, "_probe_children")

    message: str | None = None
    try:
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        )
    except exceptions.HiddenDependencyError as error:
        message = str(error)

    assert spy.call_count == 1, "the suspect must trigger the child probes"
    assert _probe_reason(spy) is None, _probe_reason(spy)
    assert (message is not None) is bool(items), message
    if message is not None:
        _assert_hidden_details(message, items)


# Appended to a module that imports calendar while it loads: it uses calendar only when that
# import succeeds, so a failed clean calendar leaves the module working.
_CAUGHT_CALENDAR_IMPORT = """
try:
    import calendar
except ImportError:
    pass
else:
    calendar.day_abbr
"""

# The caught retry changes lookup order, not the candidate the child's first import would load.
_CAUGHT_REPEAT_TARGET_IMPORT = """\
import os
import sys

try:
    import repeat_target
except ImportError:
    sys.path.insert(0, os.getcwd())
    try:
        import repeat_target
    except ImportError:
        pass
"""

# A direct loader catches clean-target failure without retaining it in sys.modules.
_DIRECT_LOADER = """\
import importlib.util
import sys

spec = importlib.util.find_spec("probe_target")
module = importlib.util.module_from_spec(spec)
sys.modules["probe_target"] = module
try:
    spec.loader.exec_module(module)
except ImportError:
    sys.modules.pop("probe_target", None)
LOADED = sys.modules.get("probe_target")
"""

# A spec query alone must not record a candidate as having started to load.
_QUERY_ONLY_LOADER = """\
import importlib.util

assert importlib.util.find_spec("probe_target") is not None
LOADED = None
"""


@pytest.mark.parametrize(
    ("copied", "catcher", "loader_modules"),
    [
        pytest.param(("argparse",), "argparse.py", (), id="row-58-startup-catch"),
        pytest.param(
            (),
            "probe_required_catches.py",
            ("probe_required_catches",),
            id="row-59-required-loader-catch",
        ),
    ],
)
def test_a_candidate_survives_a_failed_clean_load_another_module_catches(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    copied: Sequence[str],
    catcher: str,
    loader_modules: tuple[str, ...],
) -> None:
    """Rows 58 and 59: the root's calendar.py stays calendar's winner when its clean substitute,
    the outside calendar.py, fails to load and the importing module catches the error: a copy of
    this interpreter's argparse, which a worker imports at its start, or a required loader's
    module, which imports and succeeds. The outside numpy and joblib fail without importing
    calendar, so a winner kept only for optional imports refuses nothing."""
    root = _hidden_project(tmp_path, monkeypatch, {"calendar.py": ""})
    outside = tmp_path / "outside"
    outside.mkdir()
    for name in copied:
        shutil.copyfile(_hidden_description(name), outside / f"{name}.py")
    with (outside / catcher).open("a") as module:
        module.write(_CAUGHT_CALENDAR_IMPORT)
    for name in ("calendar", "numpy", "joblib"):
        (outside / f"{name}.py").write_text(f'raise ImportError("{name} cannot be imported")\n')
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    location = os.path.realpath(outside / "calendar.py")
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(
            root, loader_modules, executor_core.POOL_CHILDREN, None
        )

    assert spy.call_count == 1, "the calendar suspect must trigger the child probes"
    assert _probe_reason(spy) is None, _probe_reason(spy)
    _assert_hidden_details(
        str(caught.value), [f"calendar.py would replace module 'calendar' ({location})"]
    )


@pytest.mark.parametrize(
    ("catcher", "loader_modules"),
    [
        pytest.param("numpy.py", (), id="row-60-optional-retry"),
        pytest.param(
            "probe_required_retries.py",
            ("probe_required_retries",),
            id="row-60-required-loader-retry",
        ),
    ],
)
def test_a_later_caught_load_keeps_the_first_candidate_winner(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    catcher: str,
    loader_modules: tuple[str, ...],
) -> None:
    """Row 60: a later caught load in an optional module or required loader keeps the root's first
    candidate winner even after the working directory moves ahead on sys.path. Only the root's
    repeat_target.py is refused, not the working directory's candidate."""
    root = _hidden_project(
        tmp_path, monkeypatch, {"repeat_target.py": "", "sub/repeat_target.py": ""}, cwd="sub"
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "repeat_target.py").write_text(
        'raise ImportError("this repeat_target cannot be imported")\n'
    )
    (outside / "joblib.py").write_text('raise ImportError("this joblib cannot be imported")\n')
    (outside / "numpy.py").write_text('raise ImportError("numpy cannot be imported")\n')
    (outside / catcher).write_text(_CAUGHT_REPEAT_TARGET_IMPORT)
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    location = os.path.realpath(outside / "repeat_target.py")
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(
            root, loader_modules, executor_core.POOL_CHILDREN, None
        )

    assert spy.call_count == 1, "the repeat_target suspect must trigger the child probes"
    assert _probe_reason(spy) is None, _probe_reason(spy)
    message = str(caught.value)
    _assert_hidden_details(
        message, [f"repeat_target.py would replace module 'repeat_target' ({location})"]
    )
    assert "sub/repeat_target.py" not in message, message


def _helper_assert_manual_loader_admission(
    root: pathlib.Path,
    spy: "MagicMock",
    items: Sequence[str],
    probes: int,
    probe_count_message: str,
    reason_names: Sequence[str] = (),
    children: Mapping[str, admission.ChildModules] = executor_core.POOL_CHILDREN,
) -> str | None:
    """Check manual-loader admission against the expected refusals and return its message.

    Admission checks `children`, every pool child by default. With `reason_names` the probe must
    fail with a reason that names each of them, and every suspect of `items` is refused with that
    reason. Without them the probe must succeed.
    """
    message: str | None = None
    try:
        assert (
            admission.refuse_hidden_dependencies(root, ("manual_loader",), children, None) is None
        )
    except exceptions.HiddenDependencyError as error:
        message = str(error)

    assert spy.call_count == probes, probe_count_message
    if reason_names:
        assert message is not None, "the observed entry must fail attribution"
        reason = _probe_reason(spy)
        assert reason is not None and reason.strip(), "the observed entry must fail attribution"
        for name in reason_names:
            assert name.lower() in reason.lower(), reason
        _assert_hidden_details(message, items, reason)
        return message
    assert spy.call_count == 0 or _probe_reason(spy) is None, _probe_reason(spy)
    assert (message is not None) is bool(items), message
    if message is not None:
        _assert_hidden_details(message, items)
    return message


@pytest.mark.parametrize(
    ("root_files", "loader", "probes", "ordinary_file", "refused"),
    [
        pytest.param(
            {"probe_target.py": ""},
            _DIRECT_LOADER,
            1,
            "project/probe_target.py",
            [("probe_target.py", "probe_target")],
            id="row-61-direct-load",
        ),
        pytest.param({}, _DIRECT_LOADER, 0, None, [], id="row-61-no-target"),
        pytest.param({"html.py": ""}, _DIRECT_LOADER, 1, None, [], id="row-61-unused-html"),
        pytest.param(
            {"probe_target.py": ""}, _QUERY_ONLY_LOADER, 1, None, [], id="row-61-query-only"
        ),
    ],
)
def test_a_direct_loader_keeps_a_candidate_after_caught_clean_load_failure(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    root_files: Mapping[str, str],
    loader: str,
    probes: int,
    ordinary_file: str | None,
    refused: Sequence[tuple[str, str]],
) -> None:
    """Row 61: a caught direct clean-load failure keeps its candidate, but a query does not."""
    root = _hidden_project(tmp_path, monkeypatch, root_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manual_loader.py").write_text(loader)
    (outside / "probe_target.py").write_text(
        'raise ImportError("this probe_target cannot be imported")\n'
    )
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    items = [
        f"{shown} would replace module '{name}' ({os.path.realpath(outside / shown)})"
        for shown, name in refused
    ]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import manual_loader; print(getattr(manual_loader.LOADED, '__file__', None))",
        ],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(str(tmp_path / folder) for folder in _ROOT_FIRST),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    expected = "None" if ordinary_file is None else os.path.realpath(tmp_path / ordinary_file)
    loaded = proc.stdout.strip()
    assert (loaded if loaded == "None" else os.path.realpath(loaded)) == expected, (
        proc.stdout + proc.stderr
    )
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, items, probes, "only a root suspect must trigger the child probes"
    )


# Extension creation can fail before the target gets a module object.
_EXTENSION_CREATE_LOADER = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
try:
    importlib.util.module_from_spec(spec)
except ImportError:
    pass
LOADED = None
"""

# An existing module can enter execution without passing through module_from_spec.
_EXISTING_MODULE_LOADER = """\
import importlib.util
import sys
import types

spec = importlib.util.find_spec("probe_target")
module = types.ModuleType("probe_target")
module.__spec__ = spec
sys.modules["probe_target"] = module
try:
    spec.loader.exec_module(module)
except ImportError:
    sys.modules.pop("probe_target", None)
"""

# A loader type check must make the same decision in the worker and its probe.
_TYPE_GATED_LOADER = """\
import importlib.machinery
import importlib.util
import sys

spec = importlib.util.find_spec("probe_target")
if type(spec.loader) is importlib.machinery.SourceFileLoader and isinstance(
    spec.loader, importlib.machinery.SourceFileLoader
):
    module = importlib.util.module_from_spec(spec)
    sys.modules["probe_target"] = module
    try:
        spec.loader.exec_module(module)
    except ImportError:
        sys.modules.pop("probe_target", None)
LOADED = sys.modules.get("probe_target")
"""


# The custom loader and its finder and path hook, as one template. A varying part is whole
# lines: `preamble` and `post_setup` are top-level statements before the loader class and after
# the hook, and the others are indented code of the loader class, which may be a metaclass. The
# finder makes each loader as `loader_factory(path)` and keeps one for each name, or with
# `fresh_loaders` makes a new one at each lookup. The hook serves the folders in
# `custom_entries`: `custom`, and any folder `post_setup` adds.
def _helper_custom_loader_setup(
    *,
    preamble: str = "",
    class_header: str = "class CustomLoader(importlib.abc.Loader):",
    signature: str = "self, module",
    binding: str = "",
    initializer: str = "",
    members: str = "",
    post_setup: str = "",
    fresh_loaders: bool = False,
    loader_factory: str = "CustomLoader",
) -> str:
    """Fill the custom loader template with the parts a test varies."""
    store = f"self.loaders[fullname] = {loader_factory}(path)\n"
    loader_lines = (
        f"        {store}"
        if fresh_loaders
        else f"        if fullname not in self.loaders:\n            {store}"
    )
    return f"""\
import importlib.abc
import importlib.util
import os
import sys
import types
{preamble}

{class_header}
    def __init__(self, path):
        self.path = path
{initializer}
    def get_filename(self, fullname):
        return self.path

    def create_module(self, spec):
        return None

    def exec_module({signature}):
{binding}        with open(self.path) as source:
            code = compile(source.read(), self.path, "exec")
        exec(code, module.__dict__)
{members}

class CustomFinder(importlib.abc.PathEntryFinder):
    def __init__(self, entry):
        self.entry = entry
        self.loaders = {{}}

    def find_spec(self, fullname, target=None):
        path = os.path.join(self.entry, fullname + ".custom")
        if not os.path.isfile(path):
            return None
{loader_lines}        return importlib.util.spec_from_loader(fullname, self.loaders[fullname])


custom = next(
    entry for entry in os.environ["PYTHONPATH"].split(os.pathsep)
    if os.path.basename(entry) == "custom"
)
custom_entries = {{custom}}


def custom_path_hook(entry):
    if entry not in custom_entries:
        raise ImportError(entry)
    return CustomFinder(entry)


sys.path_hooks.insert(0, custom_path_hook)
sys.path_importer_cache.pop(custom, None)
{post_setup}"""


# A cached custom loader bypasses the standard loader implementations.
_CUSTOM_LOADER_SETUP = _helper_custom_loader_setup()

# Invoking the custom override must retain a candidate after its caught failure.
_CUSTOM_DIRECT_LOADER = _CUSTOM_LOADER_SETUP + _DIRECT_LOADER

# Retrieving a custom loading method without calling it starts no load.
_CUSTOM_CALLABLE_QUERY_LOADER = (
    _CUSTOM_LOADER_SETUP
    + """\
spec = importlib.util.find_spec("probe_target")
getattr(spec.loader, "exec_module")
LOADED = None
"""
)

# A supported legacy entry still starts a load when its ImportError is caught.
_LEGACY_LOADER = """\
import importlib.util
import sys
import warnings

spec = importlib.util.find_spec("probe_target")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        spec.loader.load_module("probe_target")
    except ImportError:
        pass
sys.modules.pop("probe_target", None)
LOADED = None
"""

# Retrieving the legacy loading method without calling it starts no load.
_LEGACY_CALLABLE_QUERY_LOADER = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
getattr(spec.loader, "load_module")
LOADED = None
"""


@pytest.mark.parametrize(
    (
        "root_files",
        "outside_files",
        "custom_files",
        "loader",
        "probes",
        "ordinary_code",
        "ordinary_file",
        "refused",
    ),
    [
        pytest.param(
            {"probe_target.py": ""},
            {f"probe_target{importlib.machinery.EXTENSION_SUFFIXES[0]}": None},
            {},
            _EXTENSION_CREATE_LOADER,
            1,
            "import probe_target; print(probe_target.__file__)",
            "project/probe_target.py",
            [
                (
                    "probe_target.py",
                    "probe_target",
                    f"probe_target{importlib.machinery.EXTENSION_SUFFIXES[0]}",
                )
            ],
            id="row-62-extension-create-failure",
        ),
        pytest.param(
            {},
            {f"probe_target{importlib.machinery.EXTENSION_SUFFIXES[0]}": None},
            {},
            _EXTENSION_CREATE_LOADER,
            0,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-62-no-target",
        ),
        pytest.param(
            {"html.py": ""},
            {f"probe_target{importlib.machinery.EXTENSION_SUFFIXES[0]}": None},
            {},
            _EXTENSION_CREATE_LOADER,
            1,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-62-unused-html",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _EXISTING_MODULE_LOADER,
            1,
            "import probe_target; print(probe_target.__file__)",
            "project/probe_target.py",
            [("probe_target.py", "probe_target", "probe_target.py")],
            id="row-63-existing-module",
        ),
        pytest.param(
            {},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _EXISTING_MODULE_LOADER,
            0,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-63-no-target",
        ),
        pytest.param(
            {"html.py": ""},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _EXISTING_MODULE_LOADER,
            1,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-63-unused-html",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _TYPE_GATED_LOADER,
            1,
            "import manual_loader; print(getattr(manual_loader.LOADED, '__file__', None))",
            "project/probe_target.py",
            [("probe_target.py", "probe_target", "probe_target.py")],
            id="row-64-type-gated",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {},
            {"probe_target.custom": 'raise ImportError("custom clean fails")\n'},
            _CUSTOM_DIRECT_LOADER,
            1,
            "import manual_loader; print(manual_loader.LOADED.__file__)",
            "project/probe_target.py",
            [("probe_target.py", "probe_target", "../custom/probe_target.custom")],
            id="row-66-custom-override",
        ),
        pytest.param(
            {},
            {},
            {"probe_target.custom": 'raise ImportError("custom clean fails")\n'},
            _CUSTOM_DIRECT_LOADER,
            0,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-66-no-target",
        ),
        pytest.param(
            {"html.py": ""},
            {},
            {"probe_target.custom": 'raise ImportError("custom clean fails")\n'},
            _CUSTOM_DIRECT_LOADER,
            1,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-66-unused-html",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {},
            {"probe_target.custom": 'raise ImportError("custom clean fails")\n'},
            _CUSTOM_CALLABLE_QUERY_LOADER,
            1,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-66-callable-retrieval",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _LEGACY_LOADER,
            1,
            "import probe_target; print(probe_target.__file__)",
            "project/probe_target.py",
            [("probe_target.py", "probe_target", "probe_target.py")],
            id="row-68-legacy-load-module",
        ),
        pytest.param(
            {},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _LEGACY_LOADER,
            0,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-68-no-target",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {"probe_target.py": 'raise ImportError("this probe_target cannot be imported")\n'},
            {},
            _LEGACY_CALLABLE_QUERY_LOADER,
            1,
            "import manual_loader; print(None)",
            None,
            [],
            id="row-68-callable-retrieval",
        ),
    ],
)
def test_a_direct_loading_entry_keeps_its_selected_candidate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    root_files: Mapping[str, str],
    outside_files: Mapping[str, str | None],
    custom_files: Mapping[str, str],
    loader: str,
    probes: int,
    ordinary_code: str,
    ordinary_file: str | None,
    refused: Sequence[tuple[str, str, str]],
) -> None:
    """Rows 62-64, 66 and 68: direct loading entries retain only invoked selected candidates."""
    root = _hidden_project(tmp_path, monkeypatch, root_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    custom = tmp_path / "custom"
    custom.mkdir()
    (outside / "manual_loader.py").write_text(loader)
    for name, text in outside_files.items():
        match text:
            case None:
                extension = next(
                    path
                    for path in (
                        pathlib.Path(sysconfig.get_path("stdlib")) / "lib-dynload"
                    ).iterdir()
                    if path.is_file()
                    and path.name.endswith(importlib.machinery.EXTENSION_SUFFIXES[0])
                )
                shutil.copyfile(extension, outside / name)
            case str():
                (outside / name).write_text(text)
    for name, text in custom_files.items():
        (custom / name).write_text(text)
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(outside), str(custom))))
    monkeypatch.syspath_prepend(str(custom))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    items = [
        f"{shown} would replace module '{name}' ({os.path.realpath(outside / clean)})"
        for shown, name, clean in refused
    ]
    proc = subprocess.run(
        [sys.executable, "-c", ordinary_code],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(str(path) for path in (root, outside, custom)),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    expected = "None" if ordinary_file is None else os.path.realpath(tmp_path / ordinary_file)
    loaded = proc.stdout.strip()
    assert (loaded if loaded == "None" else os.path.realpath(loaded)) == expected, (
        proc.stdout + proc.stderr
    )
    # The parent needs the same hook for clean lookup; restore_import_machinery undoes it.
    setup = types.ModuleType("probe_custom_setup")
    exec(_CUSTOM_LOADER_SETUP, setup.__dict__)
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, items, probes, "only a root suspect must trigger the child probes"
    )


# Loading another ZIP member must not turn a candidate query into a load.
_ZIP_OTHER_MEMBER_LOADER = """\
import importlib.util
import sys

assert importlib.util.find_spec("probe_a") is not None
spec = importlib.util.find_spec("zip_ok")
module = importlib.util.module_from_spec(spec)
sys.modules["zip_ok"] = module
spec.loader.exec_module(module)
"""

# A shared ZIP loader must attribute only the candidate whose entry is invoked.
_ZIP_FIRST_CANDIDATE_LOADER = """\
import importlib.util
import sys

assert importlib.util.find_spec("probe_a") is not None
assert importlib.util.find_spec("probe_b") is not None
spec = importlib.util.find_spec("probe_a")
module = importlib.util.module_from_spec(spec)
sys.modules["probe_a"] = module
try:
    spec.loader.exec_module(module)
except ImportError:
    sys.modules.pop("probe_a", None)
"""

# A later library spec must supersede a stale candidate query on the same ZIP loader.
_ZIP_STALE_QUERY_LOADER = """\
import importlib
import importlib.util
import os
import sys

assert importlib.util.find_spec("probe_target") is not None
archive = next(
    entry for entry in os.environ["PYTHONPATH"].split(os.pathsep)
    if entry.endswith("members.zip")
)
sys.path.insert(0, archive)
importlib.invalidate_caches()
spec = importlib.util.find_spec("probe_target")
module = importlib.util.module_from_spec(spec)
sys.modules["probe_target"] = module
spec.loader.exec_module(module)
"""


@pytest.mark.parametrize(
    (
        "root_files",
        "archive_files",
        "loader",
        "ordinary_code",
        "ordinary_file",
        "refused",
        "not_refused",
    ),
    [
        pytest.param(
            {"probe_a.py": "", "probe_b.py": ""},
            {
                "probe_a.py": 'raise ImportError("clean probe_a fails")\n',
                "probe_b.py": 'raise ImportError("clean probe_b fails")\n',
                "zip_ok.py": "VALUE = 2\n",
            },
            _ZIP_OTHER_MEMBER_LOADER,
            "import manual_loader; import zip_ok; print(zip_ok.__file__)",
            "members.zip/zip_ok.py",
            [],
            ("probe_a.py", "probe_b.py"),
            id="row-65-other-member-loaded",
        ),
        pytest.param(
            {"probe_a.py": "", "probe_b.py": ""},
            {
                "probe_a.py": 'raise ImportError("clean probe_a fails")\n',
                "probe_b.py": 'raise ImportError("clean probe_b fails")\n',
                "zip_ok.py": "VALUE = 2\n",
            },
            _ZIP_FIRST_CANDIDATE_LOADER,
            "import manual_loader; import probe_a; print(probe_a.__file__)",
            "project/probe_a.py",
            [("probe_a.py", "probe_a", "probe_a.py")],
            ("probe_b.py",),
            id="row-65-first-of-two-loaded",
        ),
        pytest.param(
            {"probe_target.py": ""},
            {"probe_target.py": "VALUE = 3\n"},
            _ZIP_STALE_QUERY_LOADER,
            "import manual_loader; import probe_target; print(probe_target.__file__)",
            "members.zip/probe_target.py",
            [],
            ("probe_target.py",),
            id="row-70-stale-query-then-library",
        ),
    ],
)
def test_a_shared_zip_loader_attributes_by_name_and_selected_spec(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    root_files: Mapping[str, str],
    archive_files: Mapping[str, str],
    loader: str,
    ordinary_code: str,
    ordinary_file: str,
    refused: Sequence[tuple[str, str, str]],
    not_refused: Sequence[str],
) -> None:
    """Rows 65 and 70: sharing a ZIP loader does not share a candidate's selected-spec identity."""
    root = _hidden_project(tmp_path, monkeypatch, root_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manual_loader.py").write_text(loader)
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    archive = tmp_path / "members.zip"
    with zipfile.ZipFile(archive, "w") as members:
        for name, text in archive_files.items():
            members.writestr(name, text)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(outside), str(archive))))
    monkeypatch.syspath_prepend(str(archive))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    items = [
        f"{shown} would replace module '{name}' ({os.path.join(os.path.realpath(archive), clean)})"
        for shown, name, clean in refused
    ]
    proc = subprocess.run(
        [sys.executable, "-c", ordinary_code],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(str(path) for path in (root, outside, archive)),
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert os.path.realpath(proc.stdout.strip()) == os.path.realpath(tmp_path / ordinary_file), (
        proc.stdout + proc.stderr
    )
    spy = mocker.spy(admission, "_probe_children")

    message = _helper_assert_manual_loader_admission(
        root, spy, items, 1, "the root suspects must trigger the child probes"
    )
    for name in not_refused:
        assert name not in (message or ""), message


# Ordinary aliases and earlier libraries must observe the original SourceFileLoader object.
_ORDINARY_LOADER_CHECK = """\
import importlib.machinery
import sys

assert type(__loader__) is importlib.machinery.SourceFileLoader
assert __spec__.loader is __loader__
assert sys.modules[__name__].__loader__ is __loader__
"""

# A queried candidate must not alter an ordinary module served by the same loader class.
_ORDINARY_TARGET_LOADER = """\
import importlib.util

assert importlib.util.find_spec("probe_other") is not None
import probe_target
"""


@pytest.mark.parametrize(
    ("root_files", "links", "worker_head"),
    [
        pytest.param(
            {"probe_other.py": ""},
            ("probe_target.py",),
            _ROOT_FIRST,
            id="row-67-canonical-alias",
        ),
        pytest.param(
            {
                "probe_other.py": "",
                "probe_target.py": 'raise RuntimeError("root must not run")\n',
            },
            (),
            ("outside", "project"),
            id="row-67-earlier-library",
        ),
    ],
)
def test_an_alias_or_earlier_library_keeps_its_ordinary_loader(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    root_files: Mapping[str, str],
    links: Sequence[str],
    worker_head: tuple[str, ...],
) -> None:
    """Row 67: aliases and earlier libraries retain their ordinary loader object and type."""
    root = _hidden_project(tmp_path, monkeypatch, root_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manual_loader.py").write_text(_ORDINARY_TARGET_LOADER)
    (outside / "probe_target.py").write_text(_ORDINARY_LOADER_CHECK)
    (outside / "probe_other.py").write_text('raise ImportError("clean probe_other fails")\n')
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    for name in links:
        (root / name).symlink_to(outside / name)
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(worker_head):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    spy = mocker.spy(admission, "_probe_children")

    assert (
        admission.refuse_hidden_dependencies(
            root, ("manual_loader",), executor_core.POOL_CHILDREN, None
        )
        is None
    )

    assert spy.call_count == 1, "the root suspect must trigger the child probes"
    assert _probe_reason(spy) is None, _probe_reason(spy)


# An invoked entry with no selected module spec must fail attribution instead of guessing.
_UNATTRIBUTABLE_ENTRY_LOADER = """\
import importlib.util
import sys
import types

spec = importlib.util.find_spec("probe_target")
module = types.ModuleType("probe_target")
sys.modules["probe_target"] = module
try:
    spec.loader.exec_module(module)
except ImportError:
    sys.modules.pop("probe_target", None)
"""

# Retrieving that same entry needs no module provenance until the callable is invoked.
_EXEC_CALLABLE_QUERY_LOADER = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
getattr(spec.loader, "exec_module")
"""

# get_filename shares legacy wrapper code but is not itself a loading entry.
_UNRELATED_LOADER_ENTRY = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
spec.loader.get_filename("probe_target")
"""


@pytest.mark.parametrize(
    ("loader", "reason_names"),
    [
        pytest.param(
            _UNATTRIBUTABLE_ENTRY_LOADER,
            ("SourceFileLoader", "exec_module", "spec"),
            id="row-69-invoked-without-spec",
        ),
        pytest.param(
            _EXEC_CALLABLE_QUERY_LOADER,
            (),
            id="row-69-callable-retrieval",
        ),
        pytest.param(
            _UNRELATED_LOADER_ENTRY,
            (),
            id="row-69-unrelated-get-filename",
        ),
    ],
)
def test_an_invoked_selected_entry_without_a_spec_fails_with_a_named_reason(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    loader: str,
    reason_names: Sequence[str],
) -> None:
    """Row 69: unattributable loading fails, but retrieval and unrelated loader entries do not."""
    html_location = _hidden_description("html")
    root = _hidden_project(tmp_path, monkeypatch, {"probe_target.py": "", "html.py": ""})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manual_loader.py").write_text(loader)
    (outside / "probe_target.py").write_text(
        'raise ImportError("this probe_target cannot be imported")\n'
    )
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    items = [
        "probe_target.py would replace module 'probe_target' "
        + f"({os.path.realpath(outside / 'probe_target.py')})",
        f"html.py would replace module 'html' ({html_location})",
    ]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root,
        spy,
        items if reason_names else (),
        1,
        "the root suspects must trigger the child probes",
        reason_names=reason_names,
    )


def _helper_custom_loading_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    root_files: Mapping[str, str],
    setup: str,
    caller: str,
    startup: str | None = None,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Give the worker and parent's clean lookup the same custom path hook. The worker's
    `manual_loader` runs `setup` and then `caller`; with `startup`, `probe_startup`, a module a
    child can import at its start, runs `setup` and then `startup`, and `manual_loader` only
    `caller`."""
    root = _hidden_project(tmp_path, monkeypatch, root_files)
    outside = tmp_path / "outside"
    outside.mkdir()
    custom = tmp_path / "custom"
    custom.mkdir()
    if startup is None:
        (outside / "manual_loader.py").write_text(setup + caller)
    else:
        (outside / "probe_startup.py").write_text(setup + startup)
        (outside / "manual_loader.py").write_text(caller)
    (custom / "probe_target.custom").write_text('raise ImportError("custom clean fails")\n')
    for name in ("numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(outside), str(custom))))
    monkeypatch.syspath_prepend(str(custom))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    parent_setup = types.ModuleType("probe_custom_setup")
    exec(setup, parent_setup.__dict__)
    return root, outside, custom


# The origin of the module the required caller leaves in LOADED, or None.
_LOADED_ORIGIN = "getattr(getattr(manual_loader.LOADED, '__spec__', None), 'origin', None)"


def _helper_assert_ordinary_manual_load(
    root: pathlib.Path,
    outside: pathlib.Path,
    custom: pathlib.Path,
    ordinary_file: str | None,
    printed: str = _LOADED_ORIGIN,
) -> None:
    """Confirm what the required caller leaves in a fresh ordinary interpreter: `printed`, by
    default the origin of the module it loaded, is `ordinary_file` from the root, or None."""
    proc = subprocess.run(
        [sys.executable, "-c", f"import manual_loader; print({printed})"],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (root, outside, custom)))},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    expected = "None" if ordinary_file is None else os.path.realpath(root / ordinary_file)
    loaded = proc.stdout.strip()
    assert (loaded if loaded == "None" else os.path.realpath(loaded)) == expected, (
        proc.stdout + proc.stderr
    )


# Keyword-only and module-keyed kwargs entries execute an existing selected-spec module.
_KEYWORD_MODULE_LOADER = """\
import importlib.util
import sys
import types

spec = importlib.util.find_spec("probe_target")
module = types.ModuleType("probe_target")
module.__spec__ = spec
sys.modules["probe_target"] = module
try:
    spec.loader.exec_module(module=module)
except ImportError:
    sys.modules.pop("probe_target", None)
LOADED = sys.modules.get("probe_target")
"""


@pytest.mark.parametrize(
    ("setup", "root_files", "caller", "probes", "ordinary_file", "refused"),
    [
        pytest.param(
            _helper_custom_loader_setup(signature=signature, binding=binding),
            root_files,
            caller,
            probes,
            ordinary_file,
            refused,
            id=f"row-66a-{entry}-{case}",
        )
        for entry, signature, binding in (
            ("keyword-only", "self, *, module", ""),
            ("kwargs", "self, **kwargs", '        module = kwargs["module"]\n'),
        )
        for case, root_files, caller, probes, ordinary_file, refused in (
            (
                "invoked",
                {"probe_target.py": ""},
                _KEYWORD_MODULE_LOADER,
                1,
                "probe_target.py",
                ("probe_target.py",),
            ),
            ("no-target", {}, _KEYWORD_MODULE_LOADER, 0, None, ()),
            ("unused-html", {"html.py": ""}, _KEYWORD_MODULE_LOADER, 1, None, ()),
            (
                "callable-retrieval",
                {"probe_target.py": ""},
                _EXEC_CALLABLE_QUERY_LOADER + "LOADED = None\n",
                1,
                None,
                (),
            ),
        )
    ],
)
def test_a_python_loading_entry_recovers_keyword_targets(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    setup: str,
    root_files: Mapping[str, str],
    caller: str,
    probes: int,
    ordinary_file: str | None,
    refused: Sequence[str],
) -> None:
    """Row 66a: recover keyword targets, but do not count queries or unrelated suspects."""
    root, outside, custom = _helper_custom_loading_project(
        tmp_path, monkeypatch, root_files, setup, caller
    )
    _helper_assert_ordinary_manual_load(root, outside, custom, ordinary_file)
    items = [
        f"{shown} would replace module 'probe_target' "
        + f"({os.path.realpath(custom / 'probe_target.custom')})"
        for shown in refused
    ]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, items, probes, "only a root suspect must trigger the child probes"
    )


# A raising instance-dict property must never run during loading-entry registration.
_RAISING_LOADER_DICT = """
    dict_calls = 0

    @property
    def __dict__(self) -> dict[str, object]:
        type(self).dict_calls += 1
        raise RuntimeError("loader __dict__ property ran")
"""

# A stateful instance-dict property must remain untouched even when it would return a dict.
_STATEFUL_LOADER_DICT = """
    dict_calls = 0

    @property
    def __dict__(self) -> dict[str, object]:
        type(self).dict_calls += 1
        return {}
"""

# An override stored in the real inherited instance dict is the only invoked Python entry.
_INSTANCE_EXEC_OVERRIDE = """
def _override_exec_module(loader: CustomLoader, module: types.ModuleType) -> None:
    with open(loader.path) as source:
        code = compile(source.read(), loader.path, "exec")
    exec(code, module.__dict__)
"""

# A selected-spec query checks immediately that registration did not evaluate the property.
_DICT_CHECKED_QUERY_LOADER = """\
spec = importlib.util.find_spec("probe_target")
assert CustomLoader.dict_calls == 0, CustomLoader.dict_calls
"""

# An actual entry checks descriptor safety before invoking its existing selected-spec module.
_DICT_CHECKED_EXEC_LOADER = """\
import importlib.util
import sys
import types

spec = importlib.util.find_spec("probe_target")
assert CustomLoader.dict_calls == 0, CustomLoader.dict_calls
module = types.ModuleType("probe_target")
module.__spec__ = spec
sys.modules["probe_target"] = module
try:
    spec.loader.exec_module(module)
except ImportError:
    sys.modules.pop("probe_target", None)
"""

# Metaclass descriptors are armed only after class creation and permit ordinary loader lookup.
_METACLASS_LOADER_SETUP = _helper_custom_loader_setup(
    preamble="""
metaclass_trap_armed = False
metaclass_accesses = list[str]()


class GuardedLoaderMeta(type(importlib.abc.Loader)):
    @property
    def __dict__(cls) -> types.MappingProxyType[str, object]:
        if metaclass_trap_armed:
            metaclass_accesses.append("__dict__")
            raise RuntimeError("loader metaclass __dict__ descriptor ran")
        return type.__dict__["__dict__"].__get__(cls)

    @property
    def __mro__(cls) -> tuple[type, ...]:
        if metaclass_trap_armed:
            metaclass_accesses.append("__mro__")
            raise RuntimeError("loader metaclass __mro__ descriptor ran")
        return type.__dict__["__mro__"].__get__(cls)
""",
    class_header="class CustomLoader(importlib.abc.Loader, metaclass=GuardedLoaderMeta):",
    post_setup="\nmetaclass_trap_armed = True\n",
)

# A query must reach the custom loader without touching either armed metaclass descriptor.
_METACLASS_QUERY_LOADER = """\
spec = importlib.util.find_spec("probe_target")
assert spec is not None
assert not metaclass_accesses, metaclass_accesses
LOADED = None
"""


@pytest.mark.parametrize(
    ("setup", "root_files", "caller", "probes", "refused"),
    [
        pytest.param(
            _helper_custom_loader_setup(initializer=initializer, members=members)
            + _INSTANCE_EXEC_OVERRIDE,
            root_files,
            caller,
            probes,
            refused,
            id=f"row-67a-{property_kind}-{case}",
        )
        for property_kind, members in (
            ("raising", _RAISING_LOADER_DICT),
            ("stateful", _STATEFUL_LOADER_DICT),
        )
        for case, root_files, caller, initializer, probes, refused in (
            ("query-only", {"probe_target.py": ""}, _DICT_CHECKED_QUERY_LOADER, "", 1, ()),
            (
                "class-entry",
                {"probe_target.py": ""},
                _DICT_CHECKED_EXEC_LOADER,
                "",
                1,
                ("probe_target.py",),
            ),
            (
                "instance-override",
                {"probe_target.py": ""},
                _DICT_CHECKED_EXEC_LOADER,
                "        self.exec_module = types.MethodType(_override_exec_module, self)\n",
                1,
                ("probe_target.py",),
            ),
            ("no-target", {}, _DICT_CHECKED_EXEC_LOADER, "", 0, ()),
            ("unused-html", {"html.py": ""}, _DICT_CHECKED_EXEC_LOADER, "", 1, ()),
        )
    ],
)
def test_loader_registration_does_not_execute_dict_descriptors(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    setup: str,
    root_files: Mapping[str, str],
    caller: str,
    probes: int,
    refused: Sequence[str],
) -> None:
    """Row 67a: registration reads loader metadata without running Python descriptors."""
    root, _, custom = _helper_custom_loading_project(
        tmp_path, monkeypatch, root_files, setup, caller
    )
    items = [
        f"{shown} would replace module 'probe_target' "
        + f"({os.path.realpath(custom / 'probe_target.custom')})"
        for shown in refused
    ]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, items, probes, "only a root suspect must trigger the child probes"
    )


def test_loader_registration_does_not_execute_metaclass_descriptors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 67a: registration reads a class's metadata without running its metaclass descriptors."""
    root, outside, custom = _helper_custom_loading_project(
        tmp_path,
        monkeypatch,
        {"probe_target.py": ""},
        _METACLASS_LOADER_SETUP,
        _METACLASS_QUERY_LOADER,
    )
    # The armed metaclass permits an ordinary query of the clean loader before admission.
    proc = subprocess.run(
        [sys.executable, "-c", "import manual_loader; print(manual_loader.spec.origin)"],
        cwd=outside,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (outside, custom)))},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert os.path.realpath(proc.stdout.strip()) == os.path.realpath(
        custom / "probe_target.custom"
    ), proc.stdout + proc.stderr
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, (), 1, "only a root suspect must trigger the child probes"
    )


# A caller records what an ordinary interpreter loads once the entry has run.
_LOADED_AFTER_ENTRY = 'LOADED = sys.modules.get("probe_target")\n'

# An entry run on an existing module that holds the selected spec.
_EDGE_EXEC_LOADER = _EXISTING_MODULE_LOADER + _LOADED_AFTER_ENTRY

# A direct create_module call bypasses both module_from_spec and the import system's load start.
_EDGE_CREATE_LOADER = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
try:
    spec.loader.create_module(spec)
except ImportError:
    pass
LOADED = None
"""

# A module created from the selected spec, after a check that registration left __dict__ alone.
_DICT_CHECKED_CREATE_LOADER = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
assert CustomLoader.dict_calls == 0, CustomLoader.dict_calls
try:
    importlib.util.module_from_spec(spec)
except ImportError:
    pass
LOADED = None
"""

# A module created from a spec whose name changed after its selection.
_RENAMED_SPEC_CREATE_LOADER = """\
import importlib.util

spec = importlib.util.find_spec("probe_target")
spec.name = "probe_other"
try:
    importlib.util.module_from_spec(spec)
except ImportError:
    pass
LOADED = None
"""

# A query alone must leave the metaclass create_module property unevaluated.
_CREATE_PROPERTY_QUERY_LOADER = """\
import importlib.util

assert importlib.util.find_spec("probe_target") is not None
assert CustomLoader.create_property_calls == 0, CustomLoader.create_property_calls
LOADED = None
"""

# A loader with no inherited __dict__ descriptor and a raising __dict__ property holds its
# override on the instance; the class methods are decoys. No built-in descriptor reads that
# dict, so the override is outside observation and its direct execution runs as at main.
_DIRECT_DICT_EXEC_SETUP = (
    _helper_custom_loader_setup(
        class_header="class CustomLoader:",
        initializer="        self.exec_module = types.MethodType(_override_exec_module, self)\n",
        members=_RAISING_LOADER_DICT,
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# The same loader, whose create_module override fails as a clean load does. module_from_spec
# records the selected spec whatever entry the hidden dict holds.
_DIRECT_DICT_CREATE_SETUP = (
    _helper_custom_loader_setup(
        class_header="class CustomLoader:",
        initializer="""\
        self.create_module = types.MethodType(_override_create_module, self)
""",
        members=_RAISING_LOADER_DICT,
    )
    + """
def _override_create_module(loader: CustomLoader, spec: object) -> None:
    raise ImportError("instance create fails")
"""
)

# A slotted loader holds its override in a slot and has no instance __dict__.
_SLOTTED_EXEC_SETUP = (
    _helper_custom_loader_setup(
        class_header="class CustomLoader:",
        initializer="        self.exec_module = types.MethodType(_override_exec_module, self)\n",
        # A slot cannot share its name with a class attribute, so the template's method goes.
        members="""
    __slots__ = ("path", "exec_module")
    del exec_module
""",
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A helper whose bound exec_module a loader class stores as a class attribute, so every instance
# runs it: it reads the file from the module's spec.
_BOUND_EXEC_HELPER = """
class _BoundExecHelper:
    def exec_module(self, module):
        path = module.__spec__.origin
        with open(path) as source:
            exec(compile(source.read(), path, "exec"), module.__dict__)
"""
_BOUND_EXEC_MEMBER = """
    exec_module = _BoundExecHelper().exec_module
"""

# A bound method stored as a class attribute, which no instance dict holds.
_CLASS_BOUND_METHOD_SETUP = _helper_custom_loader_setup(
    preamble=_BOUND_EXEC_HELPER, members=_BOUND_EXEC_MEMBER
)

# A loader that is a class: the template class is its metaclass and holds its entries, and the
# finder's CustomLoader(path) builds the loader class that holds the path.
_CLASS_LOADER_EXEC_SETUP = _helper_custom_loader_setup(
    class_header="class CustomLoader(type):",
    members="""
    def __new__(mcls, path):
        return super().__new__(mcls, "PathLoader", (), {})
""",
)

# The same loader class, whose class-body create_module a metaclass property shadows.
_CLASS_LOADER_CREATE_SETUP = _helper_custom_loader_setup(
    preamble="""
def _decoy_create_module(spec):
    return None


def _raising_create(spec):
    raise ImportError("metaclass create fails")
""",
    class_header="class CustomLoader(type):",
    members="""
    create_property_calls = 0

    @property
    def create_module(cls):
        type(cls).create_property_calls += 1
        return _raising_create

    def __new__(mcls, path):
        return super().__new__(mcls, "PathLoader", (), {"create_module": _decoy_create_module})
""",
)

# A partial create_module has no Python code to observe, so module creation starts the load.
_PARTIAL_CREATE_SETUP = _helper_custom_loader_setup(
    preamble="""
import functools


def _raising_create(path, spec):
    raise ImportError("partial create fails")
""",
    initializer="""\
        self.create_module = functools.partial(_raising_create, self.path)
""",
)

# A dict subclass as the instance __dict__, whose lookup methods must never run.
_TRACKING_DICT = """
class TrackingDict(dict):
    def __contains__(self, key):
        raise RuntimeError("dict subclass __contains__ ran")

    def __getitem__(self, key):
        raise RuntimeError("dict subclass __getitem__ ran")
"""

_DICT_SUBCLASS_QUERY_SETUP = _helper_custom_loader_setup(
    preamble=_TRACKING_DICT,
    initializer='        self.__dict__ = TrackingDict({"path": path})\n',
)

# The same dict also holds the override.
_DICT_SUBCLASS_EXEC_SETUP = (
    _helper_custom_loader_setup(
        preamble=_TRACKING_DICT,
        initializer="""\
        override = types.MethodType(_override_exec_module, self)
        self.__dict__ = TrackingDict({"path": path, "exec_module": override})
""",
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A class attribute with __set__ and no __get__ stores the entry in the instance dict.
_SET_ONLY_SETUP = (
    _helper_custom_loader_setup(
        preamble="""
class SetOnly:
    def __set__(self, instance, value):
        dict.__setitem__(instance.__dict__, "exec_module", value)
""",
        initializer="        self.exec_module = types.MethodType(_override_exec_module, self)\n",
        members="""
    exec_module = SetOnly()
""",
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A str-subclass dict key whose __eq__ must never run during loading-entry registration.
_KEY_PREAMBLE = """
class Key(str):
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("key __eq__ ran")
"""

# A loader class whose namespace holds Key("exec_module") and no exact-str exec_module.
_CLASS_NAMESPACE_KEY_SETUP = _helper_custom_loader_setup(
    preamble=_KEY_PREAMBLE,
    members="""
    _key_exec_module = exec_module
    del exec_module
    vars()[Key("exec_module")] = _key_exec_module
    del _key_exec_module
""",
)

# A class loader whose own namespace holds Key("exec_module") and no exact-str exec_module.
_CLASS_LOADER_NAMESPACE_KEY_SETUP = _helper_custom_loader_setup(
    preamble=_KEY_PREAMBLE
    + """

def _key_exec_module(module: types.ModuleType) -> None:
    pass
""",
    class_header="class CustomLoader(type):",
    members="""
    def __new__(mcls, path):
        return super().__new__(
            mcls, "PathLoader", (), {Key("exec_module"): _key_exec_module}
        )
""",
)

# A descriptor class whose namespace holds Key("__get__") and no exact __get__; the trap is armed
# after class creation because type_ready looks up "__get__" when building the descriptor class.
_DESCRIPTOR_TYPE_KEY_SETUP = _helper_custom_loader_setup(
    preamble="""
key_trap_armed = False
key_eq_calls = list[object]()


class Key(str):
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        if key_trap_armed:
            key_eq_calls.append(other)
            raise RuntimeError("key __eq__ ran")
        return str.__eq__(self, other)


class _KeyDescriptor:
    def _get(self, instance: object, owner: object = None) -> object:
        raise RuntimeError("descriptor __get__ ran")

    vars()[Key("__get__")] = _get
    del _get
""",
    members="""
    exec_module = _KeyDescriptor()
""",
    post_setup="\nkey_trap_armed = True\n",
)

# A spec query that checks the armed key trap was never compared after class creation.
_KEY_CHECKED_QUERY_LOADER = """\
import importlib.util

assert importlib.util.find_spec("probe_target") is not None
assert not key_eq_calls, key_eq_calls
LOADED = None
"""

# An ordinary loader instance whose reachable __dict__ holds Key("exec_module").
_INSTANCE_DICT_KEY_SETUP = (
    _helper_custom_loader_setup(
        preamble=_KEY_PREAMBLE,
        initializer=(
            '        object.__setattr__(self, Key("exec_module"), '
            + "types.MethodType(_override_exec_module, self))\n"
        ),
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A class with an opaque non-data getter and an instance dict holding Key("exec_module").
_OPAQUE_GETTER_INSTANCE_KEY_SETUP = (
    _helper_custom_loader_setup(
        preamble=_KEY_PREAMBLE
        + """

class _OpaqueGetter:
    calls = 0

    def __get__(self, instance: object, owner: object = None) -> object:
        type(self).calls += 1
        return lambda module: None
""",
        initializer=(
            '        object.__setattr__(self, Key("exec_module"), '
            + "types.MethodType(_override_exec_module, self))\n"
        ),
        members="""
    exec_module = _OpaqueGetter()
""",
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A spec query that checks the opaque non-data getter did not run during registration.
_OPAQUE_GETTER_QUERY_LOADER = """\
import importlib.util

assert importlib.util.find_spec("probe_target") is not None
assert _OpaqueGetter.calls == 0, _OpaqueGetter.calls
LOADED = None
"""

# A loader with an uninitialized staticmethod as an unused load_module beside valid entries.
_UNINITIALIZED_STATICMETHOD_SETUP = _helper_custom_loader_setup(
    members="\n    load_module = staticmethod.__new__(staticmethod)\n"
)

# A loader with an uninitialized classmethod as an unused load_module beside valid entries.
_UNINITIALIZED_CLASSMETHOD_SETUP = _helper_custom_loader_setup(
    members="\n    load_module = classmethod.__new__(classmethod)\n"
)

# A modern create_module that raises ImportError as a failed clean load does.
_FAILING_CREATE_MEMBER = """
    def create_module(self, spec):
        raise ImportError("custom clean create fails")
"""

# The same uninitialized staticmethod beside a modern create_module that raises ImportError.
_UNINITIALIZED_STATICMETHOD_CREATE_SETUP = _helper_custom_loader_setup(
    members=_FAILING_CREATE_MEMBER + "\n    load_module = staticmethod.__new__(staticmethod)\n"
)

# The same uninitialized classmethod beside a modern create_module that raises ImportError.
_UNINITIALIZED_CLASSMETHOD_CREATE_SETUP = _helper_custom_loader_setup(
    members=_FAILING_CREATE_MEMBER + "\n    load_module = classmethod.__new__(classmethod)\n"
)

# A loader whose class exec_module is an uninitialized staticmethod shadowed by an instance
# override.
_UNINITIALIZED_WRAPPER_OVERRIDE_SETUP = (
    _helper_custom_loader_setup(
        initializer="        self.exec_module = types.MethodType(_override_exec_module, self)\n",
        members="\n    exec_module = staticmethod.__new__(staticmethod)\n",
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A direct-from-object loader whose __dict__ is a raising property and managed dict holds Key.
_HIDDEN_DICT_KEY_SETUP = (
    _helper_custom_loader_setup(
        preamble=_KEY_PREAMBLE,
        class_header="class CustomLoader:",
        initializer=(
            '        object.__setattr__(self, Key("exec_module"), '
            + "types.MethodType(_override_exec_module, self))\n"
        ),
        members=_RAISING_LOADER_DICT,
    )
    + _INSTANCE_EXEC_OVERRIDE
)

# A spec query that checks both spec presence and that the __dict__ property did not run.
_HIDDEN_DICT_KEY_QUERY_LOADER = (
    _DICT_CHECKED_QUERY_LOADER + "assert spec is not None\nLOADED = None\n"
)

# A slot holds the override on a direct-from-object class whose __dict__ property hides its
# managed dict, leaving no built-in __dict__ descriptor anywhere on the MRO.
_HIDDEN_DICT_SLOT_EXEC_SETUP = (
    _helper_custom_loader_setup(
        class_header="class CustomLoader:",
        initializer="        self.exec_module = types.MethodType(_override_exec_module, self)\n",
        members="""
    __slots__ = ("path", "exec_module", "__dict__")
    del exec_module
"""
        + _RAISING_LOADER_DICT,
    )
    + _INSTANCE_EXEC_OVERRIDE
)


@pytest.mark.parametrize(
    ("setup", "caller", "root_files", "ordinary_file", "refused"),
    [
        pytest.param(
            _DIRECT_DICT_EXEC_SETUP,
            _DICT_CHECKED_EXEC_LOADER + _LOADED_AFTER_ENTRY,
            {"probe_target.py": ""},
            "probe_target.py",
            (),
            id="r5-direct-object-dict-exec-override",
        ),
        pytest.param(
            _DIRECT_DICT_CREATE_SETUP,
            _DICT_CHECKED_CREATE_LOADER,
            {"probe_target.py": ""},
            None,
            ("probe_target.py",),
            id="r5-direct-object-dict-create-override",
        ),
        pytest.param(
            _SLOTTED_EXEC_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r5-slotted-exec-module",
        ),
        pytest.param(
            _CLASS_BOUND_METHOD_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r5-class-bound-method-attr",
        ),
        pytest.param(
            _CLASS_LOADER_EXEC_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r5-class-loader-metaclass-exec",
        ),
        pytest.param(
            _CLASS_LOADER_CREATE_SETUP,
            _EXTENSION_CREATE_LOADER,
            {"probe_target.py": ""},
            None,
            ("probe_target.py",),
            id="r5-class-loader-metaclass-create-shadow",
        ),
        pytest.param(
            _CLASS_LOADER_CREATE_SETUP,
            _CREATE_PROPERTY_QUERY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r5-class-loader-metaclass-create-query",
        ),
        pytest.param(
            _PARTIAL_CREATE_SETUP,
            _RENAMED_SPEC_CREATE_LOADER,
            {"probe_target.py": "", "probe_other.py": ""},
            None,
            ("probe_target.py",),
            id="r5-mutated-spec-name-load-start",
        ),
        pytest.param(
            _DICT_SUBCLASS_QUERY_SETUP,
            _QUERY_ONLY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r5-dict-subclass-query-only",
        ),
        pytest.param(
            _DICT_SUBCLASS_EXEC_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r5-dict-subclass-invoked",
        ),
        pytest.param(
            _SET_ONLY_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r5-set-only-descriptor-override",
        ),
        pytest.param(
            _CLASS_NAMESPACE_KEY_SETUP,
            _QUERY_ONLY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-class-namespace-key",
        ),
        pytest.param(
            _CLASS_LOADER_NAMESPACE_KEY_SETUP,
            _QUERY_ONLY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-class-loader-namespace-key",
        ),
        pytest.param(
            _DESCRIPTOR_TYPE_KEY_SETUP,
            _KEY_CHECKED_QUERY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-descriptor-type-key",
        ),
        pytest.param(
            _INSTANCE_DICT_KEY_SETUP,
            _QUERY_ONLY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-instance-dict-key",
        ),
        pytest.param(
            _OPAQUE_GETTER_INSTANCE_KEY_SETUP,
            _OPAQUE_GETTER_QUERY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-opaque-getter-instance-key",
        ),
        pytest.param(
            _UNINITIALIZED_STATICMETHOD_SETUP,
            _QUERY_ONLY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-uninitialized-staticmethod",
        ),
        pytest.param(
            _UNINITIALIZED_CLASSMETHOD_SETUP,
            _QUERY_ONLY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-uninitialized-classmethod",
        ),
        pytest.param(
            _UNINITIALIZED_STATICMETHOD_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r6-uninitialized-staticmethod-invoked-exec",
        ),
        pytest.param(
            _UNINITIALIZED_CLASSMETHOD_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r6-uninitialized-classmethod-invoked-exec",
        ),
        pytest.param(
            _UNINITIALIZED_STATICMETHOD_CREATE_SETUP,
            _EDGE_CREATE_LOADER,
            {"probe_target.py": ""},
            None,
            ("probe_target.py",),
            id="r6-uninitialized-staticmethod-invoked-create",
        ),
        pytest.param(
            _UNINITIALIZED_CLASSMETHOD_CREATE_SETUP,
            _EDGE_CREATE_LOADER,
            {"probe_target.py": ""},
            None,
            ("probe_target.py",),
            id="r6-uninitialized-classmethod-invoked-create",
        ),
        pytest.param(
            _UNINITIALIZED_WRAPPER_OVERRIDE_SETUP,
            _EDGE_EXEC_LOADER,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r6-uninitialized-wrapper-instance-override",
        ),
        pytest.param(
            _HIDDEN_DICT_KEY_SETUP,
            _HIDDEN_DICT_KEY_QUERY_LOADER,
            {"probe_target.py": ""},
            None,
            (),
            id="r6-hidden-dict-key",
        ),
        pytest.param(
            _HIDDEN_DICT_SLOT_EXEC_SETUP,
            _DICT_CHECKED_EXEC_LOADER + _LOADED_AFTER_ENTRY,
            {"probe_target.py": ""},
            "probe_target.py",
            ("probe_target.py",),
            id="r6-hidden-dict-transparent-data-slot",
        ),
    ],
)
def test_loader_entry_edge_shapes_are_observed_without_side_effects(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    setup: str,
    caller: str,
    root_files: Mapping[str, str],
    ordinary_file: str | None,
    refused: Sequence[str],
) -> None:
    """An entry held in an unusual place still starts its candidate, with no loader code run."""
    root, outside, custom = _helper_custom_loading_project(
        tmp_path, monkeypatch, root_files, setup, caller
    )
    # A clean probe_other makes a root probe_other.py a suspect too.
    (custom / "probe_other.custom").write_text('raise ImportError("custom clean fails")\n')
    _helper_assert_ordinary_manual_load(root, outside, custom, ordinary_file)
    items = [
        f"{shown} would replace module 'probe_target' "
        + f"({os.path.realpath(custom / 'probe_target.custom')})"
        for shown in refused
    ]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, items, 1, "only a root suspect must trigger the child probes"
    )


# An opaque keyword leaves the observed entry with no supported module target to recover.
_OPAQUE_KEYWORD_MODULE_LOADER = _EXISTING_MODULE_LOADER.replace(
    "exec_module(module)", "exec_module(target=module)"
).replace("except ImportError:", "except (ImportError, TypeError):")


@pytest.mark.parametrize(
    ("caller", "reason_names", "refused"),
    [
        pytest.param(
            _OPAQUE_KEYWORD_MODULE_LOADER,
            ("CustomLoader", "exec_module", "target"),
            (("probe_target.py", "probe_target"), ("html.py", "html")),
            id="row-69a-opaque-target",
        ),
        pytest.param(_QUERY_ONLY_LOADER, (), (), id="row-69a-query-only"),
        pytest.param(_EXEC_CALLABLE_QUERY_LOADER, (), (), id="row-69a-callable-retrieval"),
        pytest.param(_UNRELATED_LOADER_ENTRY, (), (), id="row-69a-unrelated-get-filename"),
    ],
)
def test_an_observed_entry_with_no_recoverable_target_fails(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    caller: str,
    reason_names: Sequence[str],
    refused: Sequence[tuple[str, str]],
) -> None:
    """Row 69a: an empty name-filtered served list cannot excuse an observed opaque target."""
    html_location = _hidden_description("html")
    setup = _helper_custom_loader_setup(
        signature="self, **kwargs", binding='        module = kwargs["target"]\n'
    )
    root, _, custom = _helper_custom_loading_project(
        tmp_path, monkeypatch, {"probe_target.py": "", "html.py": ""}, setup, caller
    )
    locations = {
        "probe_target": os.path.realpath(custom / "probe_target.custom"),
        "html": html_location,
    }
    items = [
        f"{shown} would replace module '{name}' ({locations[name]})" for shown, name in refused
    ]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root,
        spy,
        items,
        1,
        "the root suspects must trigger the child probes",
        reason_names=reason_names,
    )


# Another candidate's selected spec does not belong to an unselected call name.
_OTHER_SPEC_UNSELECTED_LOADER = """\
import importlib.util
import types

spec_t = importlib.util.find_spec("probe_target")
module = types.ModuleType("probe_unselected")
module.__spec__ = spec_t
try:
    spec_t.loader.exec_module(module)
except ImportError:
    pass
"""

# Starting the call name first must not conceal the other candidate's mismatched selected spec:
# the caller queries probe_target, attempts and catches `import probe_other`, and then runs
# probe_target's selected spec on a module named probe_other.
_OTHER_SPEC_STARTED_LOADER = """\
import importlib.util
import types

spec_t = importlib.util.find_spec("probe_target")
try:
    import probe_other
except ImportError:
    pass
module = types.ModuleType("probe_other")
module.__spec__ = spec_t
try:
    spec_t.loader.exec_module(module)
except ImportError:
    pass
"""


@pytest.mark.parametrize(
    ("loader", "reason_names", "refused"),
    [
        pytest.param(
            _OTHER_SPEC_UNSELECTED_LOADER,
            ("SourceFileLoader", "exec_module", "spec"),
            ("probe_target", "probe_other"),
            id="row-69b-unselected-call-name",
        ),
        pytest.param(
            _OTHER_SPEC_STARTED_LOADER,
            ("SourceFileLoader", "exec_module", "spec"),
            ("probe_target", "probe_other"),
            id="row-69b-started-call-name",
        ),
        pytest.param(_LEGACY_LOADER, (), ("probe_target",), id="row-69b-same-name-legacy-shim"),
    ],
)
def test_another_candidates_spec_is_not_hidden_by_first_winner(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    loader: str,
    reason_names: Sequence[str],
    refused: Sequence[str],
) -> None:
    """Row 69b: mismatched selected specs fail even with no selections of the call's name."""
    root = _hidden_project(tmp_path, monkeypatch, {"probe_target.py": "", "probe_other.py": ""})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manual_loader.py").write_text(loader)
    for name in ("probe_target", "probe_other", "numpy", "joblib"):
        (outside / f"{name}.py").write_text(
            f'raise ImportError("this {name} cannot be imported")\n'
        )
    monkeypatch.setenv("PYTHONPATH", str(outside))
    for folder in reversed(_ROOT_FIRST):
        monkeypatch.syspath_prepend(str(tmp_path / folder))
    items = [
        f"{name}.py would replace module '{name}' ({os.path.realpath(outside / f'{name}.py')})"
        for name in refused
    ]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root,
        spy,
        items,
        1,
        "the root suspects must trigger the child probes",
        reason_names=reason_names,
    )


# `earlier_lib`, a library folder beside `custom` that a caller puts first on sys.path, which the
# custom path hook also serves.
_EARLIER_LIBRARY_ENTRY = """
earlier_lib = os.path.join(os.path.dirname(custom), "earlier_lib")
custom_entries.add(earlier_lib)
"""

# The finder gives files in `earlier_lib` a loader of the class a caller sets as `library_loader`,
# a CustomLoader until the caller sets one.
_CALLER_LIBRARY_LOADER_ENTRY = """
library_loader = CustomLoader


def entry_loader(path):
    if os.path.dirname(path) == earlier_lib:
        return library_loader(path)
    return CustomLoader(path)
"""

# The finder's class for `earlier_lib`: a LibraryLoader, whose exec_module is CustomLoader's
# instance-method function held as a staticmethod, with no receiver.
_STATICMETHOD_LIBRARY_LOADER = """
class LibraryLoader(CustomLoader):
    exec_module = staticmethod(CustomLoader.exec_module)


library_loader = LibraryLoader
"""

# A LibraryLoader for `earlier_lib` whose own namespace stores the binding CustomLoader holds.
_BASE_STORED_LIBRARY_LOADER = """
class LibraryLoader(CustomLoader):
    exec_module = CustomLoader.exec_module


library_loader = LibraryLoader
"""

# The body of a legacy load_module that every instance of the loader class runs. It gets only a
# name, so it runs the first `<name>.custom` in a folder of sys.path that the hook serves, and
# keeps its module in sys.modules only when that file runs.
_SHARED_LOAD_MODULE_BODY = """\
        path = next(
            os.path.join(entry, fullname + ".custom")
            for entry in sys.path
            if entry in custom_entries
            and os.path.isfile(os.path.join(entry, fullname + ".custom"))
        )
        module = sys.modules[fullname] = types.ModuleType(fullname)
        module.__file__ = path
        try:
            with open(path) as source:
                exec(compile(source.read(), path, "exec"), module.__dict__)
        except BaseException:
            del sys.modules[fullname]
            raise
        return module
"""

# A required module queries the root candidate, which loads nothing, and then imports the same
# name from `earlier_lib`, which a new instance of the candidate's loader class loads.
_EARLIER_LIBRARY_LOADER = """\
import importlib
import importlib.util
import sys

assert importlib.util.find_spec("probe_target") is not None
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
import probe_target

LOADED = probe_target
"""

# The same import, then a reload of the module: Python finds the library's spec again, and
# importlib's _exec, not _load_unlocked or its legacy fallback, calls the loader's exec_module, or
# a legacy loader's load_module, with it.
# LOADED stays the imported module, which the reload gives the library spec again.
_EARLIER_LIBRARY_RELOAD_LOADER = _EARLIER_LIBRARY_LOADER + "importlib.reload(probe_target)\n"

# The same import, then a reload into the root's candidate, whose spec _exec holds.
_LEGACY_CANDIDATE_RELOAD_LOADER = (
    _EARLIER_LIBRARY_LOADER
    + """\
sys.path.remove(earlier_lib)
importlib.invalidate_caches()
try:
    importlib.reload(probe_target)
except KeyError:
    # The probe's clean load fails and removes the module, so _exec's final sys.modules.pop raises.
    pass
"""
)

# A legacy entry that the required module runs on the selected spec's loader while it is itself
# being imported, keeping the module the entry leaves in sys.modules.
_LEGACY_KEPT_LOADER = """\
import importlib.util
import sys
import warnings

spec = importlib.util.find_spec("probe_target")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        spec.loader.load_module("probe_target")
    except ImportError:
        pass
LOADED = sys.modules.get("probe_target")
"""

# A direct load_module must not borrow a spec its importer holds: only the legacy fallback has one.
_LEGACY_HELD_SPEC_LOADER = """\
import importlib
import importlib.util
import sys
import warnings

candidate = importlib.util.find_spec("probe_target")
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
spec = importlib.util.find_spec("probe_target")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        candidate.loader.load_module("probe_target")
    except ImportError:
        pass
LOADED = sys.modules.get("probe_target")
"""

# The root candidate's loader runs on a module that holds the earlier library's spec, which
# another instance of its class was selected for.
_MISMATCHED_SPEC_LOADER = """\
import importlib
import importlib.util
import sys
import types

spec1 = importlib.util.find_spec("probe_target")
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
spec2 = importlib.util.find_spec("probe_target")
module = types.ModuleType("probe_target")
module.__spec__ = spec2
try:
    spec1.loader.exec_module(module)
except ImportError:
    pass
"""


# A required module queries the root candidate and, before it imports the same name from
# `earlier_lib`, has the finder give that folder a subclass of CustomLoader whose class body is
# `body`: whole indented lines, ending in a newline, that store the candidate loader's exec_module
# in the class or in each instance. No selected loader changes. LOADED is the module the import
# leaves in sys.modules, or None.
def _helper_candidate_bound_library_loader(body: str) -> str:
    """Build the caller whose library loader class has `body` as its class body."""
    return f"""\
import importlib
import importlib.util
import sys

spec1 = importlib.util.find_spec("probe_target")


class CandidateBoundLoader(CustomLoader):
{body}

library_loader = CandidateBoundLoader
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
try:
    import probe_target
except ImportError:
    pass
LOADED = sys.modules.get("probe_target")
"""


# The library loader class stores the candidate loader's bound exec_module. In the probe that
# bound method runs the clean file, which fails.
_CANDIDATE_BOUND_LIBRARY_LOADER = _helper_candidate_bound_library_loader(
    "    exec_module = spec1.loader.exec_module\n"
)

# The same caller, but each library loader's __init__ stores the candidate loader's bound
# exec_module in the instance's own dict, and the library loader class defines no exec_module.
_INSTANCE_STORED_CANDIDATE_BOUND_LIBRARY_LOADER = _helper_candidate_bound_library_loader("""\
    def __init__(self, path):
        super().__init__(path)
        self.exec_module = spec1.loader.exec_module
""")

# Each case of a shape: its id, the required module's caller, what an ordinary interpreter prints
# once the caller has run and the file that names from the root, the modules admission refuses,
# and the words of the probe failure, when the probe fails.
_EARLIER_LIBRARY_CASE = (
    "library",
    _EARLIER_LIBRARY_LOADER,
    _LOADED_ORIGIN,
    "../earlier_lib/probe_target.custom",
    (),
    (),
)
# The root's own loader serves the root's file; an ordinary create_module of it loads nothing.
_CREATE_CANDIDATE_CASE = (
    "candidate",
    _EDGE_CREATE_LOADER,
    "manual_loader.spec.loader.path",
    "probe_target.py",
    ("probe_target",),
    (),
)
_EXEC_CANDIDATE_CASE = (
    "candidate",
    _EDGE_EXEC_LOADER,
    _LOADED_ORIGIN,
    "probe_target.py",
    ("probe_target",),
    (),
)
_LEGACY_CANDIDATE_CASE = (
    "candidate",
    _LEGACY_KEPT_LOADER,
    _LOADED_ORIGIN,
    "probe_target.py",
    ("probe_target",),
    (),
)
_LEGACY_HELD_SPEC_CASE = (
    "held-library-spec",
    _LEGACY_HELD_SPEC_LOADER,
    _LOADED_ORIGIN,
    "probe_target.py",
    ("probe_target",),
    (),
)
_LIBRARY_RELOAD_CASE = (
    "library-reload",
    _EARLIER_LIBRARY_RELOAD_LOADER,
    _LOADED_ORIGIN,
    "../earlier_lib/probe_target.custom",
    (),
    (),
)
# The control for the library-only exemption on the _exec route: the reload starts the candidate.
_LEGACY_CANDIDATE_RELOAD_CASE = (
    "candidate-reload",
    _LEGACY_CANDIDATE_RELOAD_LOADER,
    _LOADED_ORIGIN,
    "probe_target.py",
    ("probe_target",),
    (),
)
# An ordinary interpreter's root loader runs the root's file, so the module holds its marker.
_MISMATCHED_CASE = (
    "mismatched",
    _MISMATCHED_SPEC_LOADER,
    "manual_loader.spec1.loader.path"
    + " if manual_loader.module.__dict__.get('RAN') == 'root' else None",
    "probe_target.py",
    ("probe_target", "html"),
    ("CustomLoader", "exec_module", "another loader or module name"),
)

# Each loader shape, as `preamble` and `members` of the custom loader template, and its cases. A
# shared shape's loading entry is one function that every instance of the class runs, so it takes
# its file from the spec, module or name it is given; its other entries stay instance methods. A
# legacy shape's class has no exec_module, so the import system calls its load_module.
# `instance` keeps the template's instance methods: its exec_module runs the loader's own path.
_SHARED_ENTRY_SHAPES = (
    (
        "static-create",
        "",
        """
    @staticmethod
    def create_module(spec):
        return None
""",
        (_EARLIER_LIBRARY_CASE, _CREATE_CANDIDATE_CASE),
    ),
    (
        "classmethod-exec",
        "",
        """
    @classmethod
    def exec_module(cls, module):
        path = module.__spec__.origin
        with open(path) as source:
            exec(compile(source.read(), path, "exec"), module.__dict__)
""",
        (
            _EARLIER_LIBRARY_CASE,
            _LIBRARY_RELOAD_CASE,
            _EXEC_CANDIDATE_CASE,
            # A real child runs the root's file here, though the clean loader shares the binding.
            _MISMATCHED_CASE,
        ),
    ),
    (
        "bound-helper-exec",
        _BOUND_EXEC_HELPER,
        _BOUND_EXEC_MEMBER,
        (
            _EARLIER_LIBRARY_CASE,
            _LIBRARY_RELOAD_CASE,
            _EXEC_CANDIDATE_CASE,
            # A real child runs the root's file here, though the clean loader shares the helper.
            _MISMATCHED_CASE,
        ),
    ),
    (
        "static-legacy",
        "",
        """
    del exec_module

    @staticmethod
    def load_module(fullname):
"""
        + _SHARED_LOAD_MODULE_BODY,
        (
            _EARLIER_LIBRARY_CASE,
            _LIBRARY_RELOAD_CASE,
            _LEGACY_CANDIDATE_RELOAD_CASE,
            _LEGACY_CANDIDATE_CASE,
            _LEGACY_HELD_SPEC_CASE,
        ),
    ),
    (
        "classmethod-legacy",
        "",
        """
    del exec_module

    @classmethod
    def load_module(cls, fullname):
"""
        + _SHARED_LOAD_MODULE_BODY,
        (
            _EARLIER_LIBRARY_CASE,
            _LIBRARY_RELOAD_CASE,
            _LEGACY_CANDIDATE_RELOAD_CASE,
            _LEGACY_CANDIDATE_CASE,
            _LEGACY_HELD_SPEC_CASE,
        ),
    ),
    ("instance", "", "", (_EARLIER_LIBRARY_CASE, _MISMATCHED_CASE)),
)

# A module a child imports at its start: the root candidate wins its query, which loads nothing.
_STARTUP_QUERY = """\
spec = importlib.util.find_spec("probe_target")
assert spec is not None
"""

# Later, on the worker path, the required module imports the same name from `earlier_lib`.
_STARTUP_EARLIER_LIBRARY_LOADER = """\
import importlib
import sys

from probe_startup import earlier_lib

sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
import probe_target

LOADED = probe_target
"""

# Later, on the worker path, the required module runs the entry on the startup query's spec.
_STARTUP_SPEC_EXEC_LOADER = """\
import sys
import types

from probe_startup import spec

module = types.ModuleType("probe_target")
module.__spec__ = spec
sys.modules["probe_target"] = module
try:
    spec.loader.exec_module(module)
except ImportError:
    sys.modules.pop("probe_target", None)
LOADED = sys.modules.get("probe_target")
"""

# A worker child that imports `probe_startup` at its start. The probe starts it as `python -c`
# in the root with no `-P` or PYTHONSAFEPATH, so its start path begins with the working
# directory, the root, whose candidate wins the startup query.
_STARTUP_QUERY_CHILDREN = {
    "worker": admission.ChildModules(
        start=("probe_startup",),
        other=(),
        environment=admission.ChildEnvironment.PYTHON,
        loaders=True,
    )
}

# A shared exec_module as a classmethod and as a staticmethod: every instance of the loader class
# runs one function, which takes its file from the module's spec.
_CLASSMETHOD_EXEC_MEMBER = """
    @classmethod
    def exec_module(cls, module):
        path = module.__spec__.origin
        with open(path) as source:
            exec(compile(source.read(), path, "exec"), module.__dict__)
"""
_STATICMETHOD_EXEC_MEMBER = """
    @staticmethod
    def exec_module(module):
        path = module.__spec__.origin
        with open(path) as source:
            exec(compile(source.read(), path, "exec"), module.__dict__)
"""

# The same body as a module-level function with no receiver, which a loader's __init__ can store
# in its instance dict.
_EXEC_FROM_SPEC_FUNCTION = """
def _exec_from_spec(module):
    path = module.__spec__.origin
    with open(path) as source:
        exec(compile(source.read(), path, "exec"), module.__dict__)
"""


@pytest.mark.parametrize(
    (
        "setup",
        "startup",
        "caller",
        "children",
        "printed",
        "ordinary_file",
        "refused",
        "reason_names",
    ),
    [
        *(
            pytest.param(
                _helper_custom_loader_setup(
                    preamble=preamble,
                    members=members,
                    post_setup=_EARLIER_LIBRARY_ENTRY,
                    fresh_loaders=True,
                ),
                None,
                caller,
                executor_core.POOL_CHILDREN,
                printed,
                ordinary_file,
                refused,
                reason_names,
                id=f"{shape}-{case}",
            )
            for shape, preamble, members, cases in _SHARED_ENTRY_SHAPES
            for case, caller, printed, ordinary_file, refused, reason_names in cases
        ),
        # An instance-bound call keeps its checks when a library loader shares the function unbound.
        pytest.param(
            _helper_custom_loader_setup(
                post_setup=(
                    _EARLIER_LIBRARY_ENTRY
                    + _CALLER_LIBRARY_LOADER_ENTRY
                    + _STATICMETHOD_LIBRARY_LOADER
                ),
                fresh_loaders=True,
                loader_factory="entry_loader",
            ),
            None,
            _MISMATCHED_SPEC_LOADER,
            executor_core.POOL_CHILDREN,
            "None",
            None,
            ("probe_target", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="instance-mismatched-shared-by-library",
        ),
        # One loader's bound method keeps every check even when a library loader's class stores it.
        pytest.param(
            _helper_custom_loader_setup(
                post_setup=_EARLIER_LIBRARY_ENTRY + _CALLER_LIBRARY_LOADER_ENTRY,
                fresh_loaders=True,
                loader_factory="entry_loader",
            ),
            None,
            _CANDIDATE_BOUND_LIBRARY_LOADER,
            executor_core.POOL_CHILDREN,
            # An ordinary library import runs the root's file through the stored bound method.
            "manual_loader.CandidateBoundLoader.exec_module.__self__.path",
            "probe_target.py",
            ("probe_target", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="instance-library-holds-candidate-bound-method",
        ),
        # A candidate loader's own bound method keeps its refusal even when a library loader
        # instance holds it, where the binding-source comparison does not run.
        pytest.param(
            _helper_custom_loader_setup(
                post_setup=_EARLIER_LIBRARY_ENTRY + _CALLER_LIBRARY_LOADER_ENTRY,
                fresh_loaders=True,
                loader_factory="entry_loader",
            ),
            None,
            _INSTANCE_STORED_CANDIDATE_BOUND_LIBRARY_LOADER,
            executor_core.POOL_CHILDREN,
            "manual_loader.spec1.loader.path"
            + " if manual_loader.LOADED.__dict__.get('RAN') == 'root' else None",
            "probe_target.py",
            ("probe_target", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="instance-library-instance-holds-candidate-bound-method",
        ),
        # A library loader class that stores, in its own namespace, a shared entry read from the
        # candidate's loader runs the root's file in an ordinary run, which reads that entry from
        # the root's loader.
        *(
            pytest.param(
                _helper_custom_loader_setup(
                    preamble=preamble,
                    members=members,
                    post_setup=_EARLIER_LIBRARY_ENTRY + _CALLER_LIBRARY_LOADER_ENTRY,
                    fresh_loaders=True,
                    loader_factory="entry_loader",
                ),
                None,
                caller,
                executor_core.POOL_CHILDREN,
                "manual_loader.spec1.loader.path"
                + " if manual_loader.LOADED.__dict__.get('RAN') == 'root' else None",
                "probe_target.py",
                ("probe_target", "html"),
                ("CustomLoader", "exec_module", "another loader or module name"),
                id=f"instance-library-class-copies-candidate-{shape}",
            )
            for shape, preamble, members, caller in (
                ("classmethod", "", _CLASSMETHOD_EXEC_MEMBER, _CANDIDATE_BOUND_LIBRARY_LOADER),
                (
                    "bound-helper",
                    _BOUND_EXEC_HELPER,
                    _BOUND_EXEC_MEMBER,
                    _CANDIDATE_BOUND_LIBRARY_LOADER,
                ),
                (
                    "staticmethod",
                    "",
                    _STATICMETHOD_EXEC_MEMBER,
                    _helper_candidate_bound_library_loader(
                        "    exec_module = staticmethod(spec1.loader.exec_module)\n"
                    ),
                ),
            )
        ),
        # A library loader class that stores, in its own namespace, the binding its base class
        # holds. No code copies it from the candidate, and an ordinary run loads the library file.
        # The refusal is a limit of the design: inside the probe this is the same state as a copy
        # of the candidate loader's entry.
        *(
            pytest.param(
                _helper_custom_loader_setup(
                    preamble=preamble,
                    members=members,
                    post_setup=(
                        _EARLIER_LIBRARY_ENTRY
                        + _CALLER_LIBRARY_LOADER_ENTRY
                        + _BASE_STORED_LIBRARY_LOADER
                    ),
                    fresh_loaders=True,
                    loader_factory="entry_loader",
                ),
                None,
                _EARLIER_LIBRARY_LOADER,
                executor_core.POOL_CHILDREN,
                # The library's origin, only when the root's file did not run in the module.
                _LOADED_ORIGIN + " if 'RAN' not in manual_loader.LOADED.__dict__ else None",
                "../earlier_lib/probe_target.custom",
                ("probe_target", "html"),
                ("CustomLoader", "exec_module", "another loader or module name"),
                id=f"library-class-stores-base-{shape}",
            )
            for shape, preamble, members in (
                ("classmethod", "", _CLASSMETHOD_EXEC_MEMBER),
                ("bound-helper", _BOUND_EXEC_HELPER, _BOUND_EXEC_MEMBER),
            )
        ),
        # Each loader instance holds the same shared entry in its instance dict, which its
        # __init__ sets. An instance's own entry is not compared, so the library load stays
        # allowed.
        *(
            pytest.param(
                _helper_custom_loader_setup(
                    preamble=preamble,
                    initializer=initializer,
                    post_setup=_EARLIER_LIBRARY_ENTRY,
                    fresh_loaders=True,
                ),
                None,
                _EARLIER_LIBRARY_LOADER,
                executor_core.POOL_CHILDREN,
                _LOADED_ORIGIN + " if 'RAN' not in manual_loader.LOADED.__dict__ else None",
                "../earlier_lib/probe_target.custom",
                (),
                (),
                id=f"instance-held-{shape}-library",
            )
            for shape, preamble, initializer in (
                (
                    "function",
                    _EXEC_FROM_SPEC_FUNCTION,
                    "        self.exec_module = _exec_from_spec\n",
                ),
                (
                    "bound-helper",
                    _BOUND_EXEC_HELPER + "_SHARED_EXEC_HELPER = _BoundExecHelper()\n",
                    "        self.exec_module = _SHARED_EXEC_HELPER.exec_module\n",
                ),
            )
        ),
        *(
            pytest.param(
                _helper_custom_loader_setup(
                    preamble=_BOUND_EXEC_HELPER,
                    members=_BOUND_EXEC_MEMBER,
                    post_setup=_EARLIER_LIBRARY_ENTRY,
                    fresh_loaders=True,
                ),
                _STARTUP_QUERY,
                caller,
                _STARTUP_QUERY_CHILDREN,
                _LOADED_ORIGIN,
                ordinary_file,
                refused,
                (),
                id=f"bound-helper-exec-startup-{case}",
            )
            for case, caller, ordinary_file, refused in (
                (
                    "library",
                    _STARTUP_EARLIER_LIBRARY_LOADER,
                    "../earlier_lib/probe_target.custom",
                    (),
                ),
                ("candidate", _STARTUP_SPEC_EXEC_LOADER, "probe_target.py", ("probe_target",)),
            )
        ),
    ],
)
def test_a_shared_loading_function_keeps_distinct_loader_instances_separate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    setup: str,
    startup: str | None,
    caller: str,
    children: Mapping[str, admission.ChildModules],
    printed: str,
    ordinary_file: str | None,
    refused: Sequence[str],
    reason_names: Sequence[str],
) -> None:
    """A loading function that every instance of a loader class runs (a staticmethod, a
    classmethod or a helper's bound method stored on the class) starts the root's candidate only
    when it runs on that candidate's selected spec: an earlier library that a new instance of the
    class loads is allowed. The candidate's own loader run on another instance's spec still fails,
    through an instance method or a shared function. A library loader class that stores, in its
    own class namespace, a shared entry read from the candidate's loader, or the binding its base
    class holds, is refused. A shared entry the loader instance holds is not compared and stays
    allowed. In the startup rows only a module a worker imports at its start queries the
    candidate."""
    html_location = _hidden_description("html")
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    root, outside, custom = _helper_custom_loading_project(
        tmp_path,
        monkeypatch,
        # The root's file marks the module it runs, so an ordinary run can show that it ran.
        {"probe_target.py": 'RAN = "root"\n', "html.py": ""},
        setup,
        caller,
        startup,
    )
    earlier = tmp_path / "earlier_lib"
    earlier.mkdir()
    (earlier / "probe_target.custom").write_text("")
    _helper_assert_ordinary_manual_load(root, outside, custom, ordinary_file, printed)
    locations = {
        "probe_target": os.path.realpath(custom / "probe_target.custom"),
        "html": html_location,
    }
    items = [f"{name}.py would replace module '{name}' ({locations[name]})" for name in refused]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root,
        spy,
        items,
        1,
        "the root suspects must trigger the child probes",
        reason_names=reason_names,
        children=children,
    )


def _helper_directory_loader_setup(*, preamble: str = "", members: str = "") -> str:
    """Build a per-directory custom loader (like zipimporter) serving `custom` and `earlier_lib`."""
    return f"""\
import importlib.abc
import importlib.util
import os
import sys
import types
{preamble}

class CustomLoader(importlib.abc.Loader):
    def __init__(self, directory):
        self.directory = directory

    def get_filename(self, fullname):
        return os.path.join(self.directory, fullname + ".custom")

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        path = self.get_filename(module.__name__)
        with open(path) as source:
            code = compile(source.read(), path, "exec")
        exec(code, module.__dict__)
{members}

class CustomFinder(importlib.abc.PathEntryFinder):
    def __init__(self, entry):
        self.directory = entry
        self.loader = CustomLoader(entry)

    def find_spec(self, fullname, target=None):
        path = os.path.join(self.directory, fullname + ".custom")
        if not os.path.isfile(path):
            return None
        return importlib.util.spec_from_loader(fullname, self.loader)


custom = next(
    entry for entry in os.environ["PYTHONPATH"].split(os.pathsep)
    if os.path.basename(entry) == "custom"
)
earlier_lib = os.path.join(os.path.dirname(custom), "earlier_lib")
custom_entries = {{custom, earlier_lib}}


def custom_path_hook(entry):
    if entry not in custom_entries:
        raise ImportError(entry)
    return CustomFinder(entry)


sys.path_hooks.insert(0, custom_path_hook)
for _entry in custom_entries:
    sys.path_importer_cache.pop(_entry, None)
"""


# Queries two root candidates served by distinct directory loaders L1 (`custom`) and L2
# (`earlier_lib`), then runs L1.exec_module on a module carrying L2's earlier-library spec.
_TWO_OBSERVED_MISMATCHED_LOADER = """\
import importlib
import importlib.util
import sys
import types

spec1 = importlib.util.find_spec("probe_target")
spec_other = importlib.util.find_spec("probe_other")
assert spec1 is not None and spec_other is not None
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
spec2 = importlib.util.find_spec("probe_target")
assert spec2 is not None
module = types.ModuleType("probe_target")
module.__spec__ = spec2
try:
    spec1.loader.exec_module(module)
except ImportError:
    pass
"""

# Same two candidate queries, followed by an ordinary import-system load of the earlier library.
_TWO_OBSERVED_LIBRARY_LOADER = """\
import importlib
import importlib.util
import sys

assert importlib.util.find_spec("probe_target") is not None
assert importlib.util.find_spec("probe_other") is not None
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
import probe_target

LOADED = probe_target
"""


# The same library import through an observed L2 whose class stores `stored`, an expression that
# reads L1's exec_module.
def _helper_two_observed_bound_library_loader(stored: str) -> str:
    """Build the caller whose observed L2's class stores `stored` as its exec_module."""
    return f"""\
import importlib
import importlib.util
import sys

spec1 = importlib.util.find_spec("probe_target")


class LibraryDirectoryLoader(CustomLoader):
    exec_module = {stored}


finder = sys.path_importer_cache.get(earlier_lib)
if finder is None:
    finder = custom_path_hook(earlier_lib)
    sys.path_importer_cache[earlier_lib] = finder
finder.loader = LibraryDirectoryLoader(earlier_lib)
assert importlib.util.find_spec("probe_other") is not None
sys.path.insert(0, earlier_lib)
importlib.invalidate_caches()
try:
    import probe_target
except ImportError:
    pass
LOADED = sys.modules.get("probe_target")
"""


# The same library import through an observed L2 whose class stores L1's bound exec_module.
_TWO_OBSERVED_BOUND_LIBRARY_LOADER = _helper_two_observed_bound_library_loader(
    "spec1.loader.exec_module"
)

# A candidate L1 whose class stores the observed library loader L2's own bound exec_module.
_CANDIDATE_HOLDS_OBSERVED_LIBRARY_BOUND_SETUP = """\
library_finder = sys.path_importer_cache[earlier_lib] = custom_path_hook(earlier_lib)


class CandidateDirectoryLoader(CustomLoader):
    exec_module = library_finder.loader.exec_module


candidate_finder = sys.path_importer_cache[custom] = custom_path_hook(custom)
candidate_finder.loader = CandidateDirectoryLoader(custom)
"""

# The mismatched direct call through a candidate L1 whose class stores L2's own bound exec_module.
_CANDIDATE_HOLDS_OBSERVED_LIBRARY_BOUND_LOADER = (
    _CANDIDATE_HOLDS_OBSERVED_LIBRARY_BOUND_SETUP + _TWO_OBSERVED_MISMATCHED_LOADER
)


@pytest.mark.parametrize(
    ("preamble", "members", "caller", "printed", "ordinary_file", "refused", "reason_names"),
    [
        pytest.param(
            "",
            _CLASSMETHOD_EXEC_MEMBER,
            _TWO_OBSERVED_MISMATCHED_LOADER,
            "manual_loader.spec1.loader.path"
            + " if manual_loader.module.__dict__.get('RAN') == 'root' else None",
            "probe_target.py",
            ("probe_target", "probe_other", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="classmethod-exec-mismatched",
        ),
        pytest.param(
            _BOUND_EXEC_HELPER,
            _BOUND_EXEC_MEMBER,
            _TWO_OBSERVED_MISMATCHED_LOADER,
            "manual_loader.spec1.loader.path"
            + " if manual_loader.module.__dict__.get('RAN') == 'root' else None",
            "probe_target.py",
            ("probe_target", "probe_other", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="bound-helper-exec-mismatched",
        ),
        pytest.param(
            "",
            "",
            _TWO_OBSERVED_MISMATCHED_LOADER,
            "manual_loader.spec1.loader.path"
            + " if manual_loader.module.__dict__.get('RAN') == 'root' else None",
            "probe_target.py",
            ("probe_target", "probe_other", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="instance-mismatched",
        ),
        pytest.param(
            "",
            _CLASSMETHOD_EXEC_MEMBER,
            _TWO_OBSERVED_LIBRARY_LOADER,
            _LOADED_ORIGIN,
            "../earlier_lib/probe_target.custom",
            (),
            (),
            id="classmethod-exec-library",
        ),
        pytest.param(
            _BOUND_EXEC_HELPER,
            _BOUND_EXEC_MEMBER,
            _TWO_OBSERVED_LIBRARY_LOADER,
            _LOADED_ORIGIN,
            "../earlier_lib/probe_target.custom",
            (),
            (),
            id="bound-helper-exec-library",
        ),
        pytest.param(
            "",
            "",
            _TWO_OBSERVED_BOUND_LIBRARY_LOADER,
            "manual_loader.spec1.loader.path"
            + " if manual_loader.LOADED.__dict__.get('RAN') == 'root' else None",
            "probe_target.py",
            ("probe_target", "probe_other", "html"),
            ("CustomLoader", "exec_module", "another loader or module name"),
            id="observed-library-holds-candidate-bound-method",
        ),
        # L2's class stores, in its own namespace, a shared entry read from L1. An ordinary run
        # reads that entry from the root's loader, so the load through L2 runs the root's file.
        *(
            pytest.param(
                preamble,
                members,
                caller,
                "manual_loader.spec1.loader.path"
                + " if manual_loader.LOADED.__dict__.get('RAN') == 'root' else None",
                "probe_target.py",
                ("probe_target", "probe_other", "html"),
                ("CustomLoader", "exec_module", "another loader or module name"),
                id=f"observed-library-class-copies-candidate-{shape}",
            )
            for shape, preamble, members, caller in (
                ("classmethod", "", _CLASSMETHOD_EXEC_MEMBER, _TWO_OBSERVED_BOUND_LIBRARY_LOADER),
                (
                    "bound-helper",
                    _BOUND_EXEC_HELPER,
                    _BOUND_EXEC_MEMBER,
                    _TWO_OBSERVED_BOUND_LIBRARY_LOADER,
                ),
                (
                    "staticmethod",
                    "",
                    _STATICMETHOD_EXEC_MEMBER,
                    _helper_two_observed_bound_library_loader(
                        "staticmethod(spec1.loader.exec_module)"
                    ),
                ),
            )
        ),
        pytest.param(
            "",
            "",
            _CANDIDATE_HOLDS_OBSERVED_LIBRARY_BOUND_LOADER,
            "manual_loader.spec1.loader.path"
            + " if manual_loader.module.__dict__.get('RAN') == 'root' else None",
            "probe_target.py",
            ("probe_target", "probe_other", "html"),
            ("CandidateDirectoryLoader", "exec_module", "another loader or module name"),
            id="observed-library-bound-method-held-by-candidate-loader",
        ),
        pytest.param(
            "",
            "",
            _CANDIDATE_HOLDS_OBSERVED_LIBRARY_BOUND_SETUP + _TWO_OBSERVED_LIBRARY_LOADER,
            _LOADED_ORIGIN,
            "../earlier_lib/probe_target.custom",
            (),
            (),
            id="candidate-holds-observed-library-bound-method-import",
        ),
    ],
)
def test_a_shared_binding_does_not_bypass_caller_provenance_when_library_loader_is_observed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    preamble: str,
    members: str,
    caller: str,
    printed: str,
    ordinary_file: str | None,
    refused: Sequence[str],
    reason_names: Sequence[str],
) -> None:
    """When two observed loader instances share a classmethod or class-stored bound helper
    `exec_module`, a direct call on candidate loader L1 with a module carrying L2's library spec
    must not be treated as L2's own load outside the import system. In a real child L1 is the
    root's SourceFileLoader and executes the root file. When a loader's class stores the other
    observed loader's bound `exec_module`, both directions are refused: a load through L2 whose
    class stores L1's method runs the candidate loader's code and is refused even from the import
    system, and a direct call on L1 whose class stores L2's method is refused. A load through L2
    whose class stores, in its own class namespace, a shared entry read from L1 (a classmethod, a
    staticmethod or a helper's bound method) is refused the same way. An ordinary import-system
    load through L2 that runs L2's own code stays allowed: its shared classmethod or bound helper,
    or its own bound method even when L1's class stores it."""
    html_location = _hidden_description("html")
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    earlier = tmp_path / "earlier_lib"
    earlier.mkdir()
    (earlier / "probe_target.custom").write_text("")
    (earlier / "probe_other.custom").write_text('raise ImportError("clean other fails")\n')
    setup = _helper_directory_loader_setup(preamble=preamble, members=members)
    root, outside, custom = _helper_custom_loading_project(
        tmp_path,
        monkeypatch,
        {"probe_target.py": 'RAN = "root"\n', "probe_other.py": 'RAN = "other"\n', "html.py": ""},
        setup,
        caller,
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(outside), str(custom), str(earlier))))
    sys_path = list(sys.path)
    sys_path.insert(sys_path.index(str(custom)) + 1, str(earlier))
    monkeypatch.setattr(sys, "path", sys_path)
    monkeypatch.delitem(sys.path_importer_cache, str(earlier), raising=False)

    _helper_assert_ordinary_manual_load(root, outside, custom, ordinary_file, printed)
    locations = {
        "probe_target": os.path.realpath(custom / "probe_target.custom"),
        "probe_other": os.path.realpath(earlier / "probe_other.custom"),
        "html": html_location,
    }
    items = [f"{name}.py would replace module '{name}' ({locations[name]})" for name in refused]
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root,
        spy,
        items,
        1,
        "the root suspects must trigger the child probes",
        reason_names=reason_names,
    )


# A later library spec must supersede a stale candidate query on the same directory loader.
_DIRECTORY_STALE_QUERY_LOADER = """\
import importlib
import importlib.util
import sys

spec1 = importlib.util.find_spec("probe_target")
sys.path.insert(0, custom)
importlib.invalidate_caches()
spec = importlib.util.find_spec("probe_target")
module = importlib.util.module_from_spec(spec)
sys.modules["probe_target"] = module
spec.loader.exec_module(module)
"""

# An ordinary child's exec audit distinguishes the library file from the root candidate.
_ORDINARY_EXEC_AUDIT = """\
import json
import sys

executed = []

def record_exec(event, args):
    if event == "exec":
        executed.append(args[0].co_filename)

sys.addaudithook(record_exec)
import manual_loader
print(json.dumps({
    "executed": executed,
    "origin": manual_loader.module.__spec__.origin,
    "root_marker": manual_loader.module.__dict__.get("RAN"),
    "first_loader": type(manual_loader.spec1.loader).__name__,
    "second_loader": type(manual_loader.spec.loader).__name__,
}))
"""


@pytest.mark.parametrize(
    ("preamble", "members"),
    [
        pytest.param("", _CLASSMETHOD_EXEC_MEMBER, id="classmethod"),
        pytest.param(_BOUND_EXEC_HELPER, _BOUND_EXEC_MEMBER, id="bound-helper"),
        pytest.param("", "", id="instance"),
    ],
)
def test_one_directory_loader_runs_its_own_library_spec_after_a_candidate_query(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    preamble: str,
    members: str,
) -> None:
    """One per-directory loader serves the root candidate's clean copy, then the same name's
    library spec after the path changes. The required loader runs that library spec directly
    through the same loader. A real child runs only the library file, so admission must allow
    it whether exec_module is a class method, a helper's bound method stored on the class, or
    an instance method."""
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    setup = _helper_directory_loader_setup(preamble=preamble, members=members)
    root, outside, custom = _helper_custom_loading_project(
        tmp_path,
        monkeypatch,
        {"probe_target.py": 'RAN = "root"\n', "html.py": ""},
        setup,
        _DIRECTORY_STALE_QUERY_LOADER,
    )
    library_file = custom / "probe_target.custom"
    library_file.write_text("")
    proc = subprocess.run(
        [sys.executable, "-c", _ORDINARY_EXEC_AUDIT],
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (root, outside, custom)))},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    ordinary = json.loads(proc.stdout)
    library_path = os.path.realpath(library_file)
    root_path = os.path.realpath(root / "probe_target.py")
    assert library_path in ordinary["executed"], ordinary
    assert root_path not in ordinary["executed"], ordinary
    assert ordinary["origin"] == library_path, ordinary
    assert ordinary["root_marker"] is None, ordinary
    assert ordinary["first_loader"] == "SourceFileLoader", ordinary
    assert ordinary["second_loader"] == "CustomLoader", ordinary

    _helper_assert_manual_loader_admission(
        root,
        mocker.spy(admission, "_probe_children"),
        (),
        1,
        "the root suspects must trigger the child probes",
    )


# A direct partial entry has no Python function to observe and no import-system load start.
_PARTIAL_CUSTOM_LOADER_SETUP = (
    _helper_custom_loader_setup(
        initializer="        self.exec_module = functools.partial(_exec_custom_path, self.path)\n"
    )
    + """
import functools


def _exec_custom_path(path: str, module: types.ModuleType) -> None:
    with open(path) as source:
        code = compile(source.read(), path, "exec")
    exec(code, module.__dict__)
"""
)

# The partial caller records its caught clean failure and module removal outside the project.
_PARTIAL_EXISTING_MODULE_LOADER = """\
import os
import sys
import types

spec = importlib.util.find_spec("probe_target")
module = types.ModuleType("probe_target")
module.__spec__ = spec
sys.modules["probe_target"] = module
caught_clean_failure = False
try:
    spec.loader.exec_module(module)
except ImportError:
    caught_clean_failure = True
    sys.modules.pop("probe_target", None)
with open(os.path.join(os.path.dirname(__file__), "partial-entry.log"), "a") as marker:
    marker.write(f"{caught_clean_failure}:{'probe_target' not in sys.modules}\\n")
LOADED = sys.modules.get("probe_target")
"""


@pytest.mark.parametrize(
    ("caller", "ordinary_file", "ordinary_marker", "probe_marker"),
    [
        pytest.param(
            _PARTIAL_EXISTING_MODULE_LOADER,
            "probe_target.py",
            ["False:False"],
            ["True:True"],
            id="row-71-direct-partial",
        ),
        pytest.param(_QUERY_ONLY_LOADER, None, [], [], id="row-71-query-only"),
    ],
)
def test_a_direct_partial_entry_is_not_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    caller: str,
    ordinary_file: str | None,
    ordinary_marker: Sequence[str],
    probe_marker: Sequence[str],
) -> None:
    """Row 71, head only: direct partial execution is outside the Python-entry observer."""
    root, outside, custom = _helper_custom_loading_project(
        tmp_path, monkeypatch, {"probe_target.py": ""}, _PARTIAL_CUSTOM_LOADER_SETUP, caller
    )
    marker = outside / "partial-entry.log"
    marker.write_text("")
    _helper_assert_ordinary_manual_load(root, outside, custom, ordinary_file)
    assert marker.read_text().splitlines() == ordinary_marker
    marker.write_text("")
    spy = mocker.spy(admission, "_probe_children")

    _helper_assert_manual_loader_admission(
        root, spy, (), 1, "the root suspect must trigger the child probes"
    )
    assert marker.read_text().splitlines() == probe_marker


def test_a_namespace_that_gains_an_init_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P1: main imports `driver_helpers`, a namespace package outside the project and every
    library. Each check probes every child again; once that folder gains an `__init__.py`, whose
    own imports the manager then runs, with the same package directories, the check refuses
    `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    external = tmp_path / "external"
    (external / "driver_helpers").mkdir(parents=True)
    main = tmp_path / "main.py"
    main.write_text("import driver_helpers\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, _HARMLESS_SUSPECTS)
    monkeypatch.setenv("PYTHONPATH", str(external))
    monkeypatch.syspath_prepend(external)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(admission, "_probe_children")
    for _ in range(2):
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        )
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    (external / "driver_helpers" / "__init__.py").write_text("import click\nclick.echo\n")
    # A process that lives on reads the folder again once its listing changes; the test does not
    # wait for the folder's timestamp to move.
    importlib.invalidate_caches()
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the namespace's new __init__.py is measured by the next check"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


_RUNNER_FILES = {
    "runner.py": "import runner_util\n",
    "runner_util.py": 'import yaml\nVALUE = yaml.safe_load("1")\n',
    "calendar.py": "VALUE = 1\n",
}


def _runner_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, files: Mapping[str, str]
) -> pathlib.Path:
    """A project whose coordinator runs as `python -m runner` from the root: the root's
    `runner.py` imports the root helper `runner_util.py`, which imports PyYAML."""
    root = _hidden_project(tmp_path, monkeypatch, {**_RUNNER_FILES, **files})
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_name": "runner"})
    return root


def test_a_main_module_in_the_root_runs_from_the_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P2: the manager finds `runner` and its root helper where the coordinator found them,
    so no probe fails and the unused `calendar.py` of a Text-only pipeline is not refused."""
    root = _runner_project(tmp_path, monkeypatch, {})
    spy = mocker.spy(admission, "_probe_children")
    assert (
        admission.refuse_hidden_dependencies(
            root, loaders.Text.imports_on_save, executor_core.POOL_CHILDREN, None
        )
        is None
    )
    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_main_module_in_the_root_never_measures_a_project_suspect(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P3: with `yaml/` also in the root, the run of `runner` still imports PyYAML, so the
    one error names `yaml/` and PyYAML and no failed probe. The project's `yaml/` fails at
    import, so a run that imported it would fail the probe and change the error."""
    item = f"yaml/ would replace module 'yaml' ({_hidden_description('yaml')})"
    root = _runner_project(
        tmp_path,
        monkeypatch,
        {"yaml/__init__.py": 'raise RuntimeError("the project\'s yaml/ was imported")\n'},
    )
    _assert_hidden(root, tuple(loaders.Text.imports_on_save), [item])


_ARGV_MAIN = """\
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("command", choices=("repro", "run"))
if parser.parse_args().command == "run":
    import click
# A main may change its arguments; the probe keeps its own apart first.
sys.argv[1:] = []
"""


def test_the_manager_probe_runs_main_with_the_coordinators_arguments(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P4: main parses `sys.argv` at its top level. The manager's probe gets the
    coordinator's arguments at each check: a later check in the same process with other
    arguments measures their import, and one with the first arguments again allows `click/`
    again. Each check probes every child again."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    main = tmp_path / "driver.py"
    main.write_text(_ARGV_MAIN)
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, _HARMLESS_SUSPECTS)
    spy = mocker.spy(admission, "_probe_children")
    monkeypatch.setattr(sys, "argv", [str(main), "repro"])
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    assert _probe_reason(spy) is None, "the manager's run of main got the coordinator's arguments"
    monkeypatch.setattr(sys, "argv", [str(main), "run"])
    _assert_hidden(root, (), [item])
    assert spy.call_count == 2, "other arguments are measured by the next check's probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    monkeypatch.setattr(sys, "argv", [str(main), "repro"])
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    assert spy.call_count == 3, "the first arguments are measured again"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


def _helper_stale_helper_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, main_text: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """A project with a harmless root `click/`, run by `main.py` with `main_text` from outside
    it. Main's helper `driver/driver_helper.py`, outside every library and the project, has the
    source `import click` and bytecode of a source of the same size with the mtime put back,
    which CPython's own check accepts and runs instead. Returns the root and that bytecode
    file."""
    helper_dir = tmp_path / "driver"
    helper_dir.mkdir()
    helper = helper_dir / "driver_helper.py"
    source = "import click\n"
    # Bytecode of a source of the same size, with the mtime put back: CPython runs it.
    helper.write_text("pass".ljust(len(source) - 1) + "\n")
    py_compile.compile(str(helper), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    stale = helper.stat()
    helper.write_text(source)
    os.utime(helper, ns=(stale.st_atime_ns, stale.st_mtime_ns))
    bytecode = pathlib.Path(importlib.util.cache_from_source(str(helper)))
    assert bytecode.is_file()
    main = tmp_path / "main.py"
    main.write_text(main_text)
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.setenv("PYTHONPATH", str(helper_dir))
    monkeypatch.syspath_prepend(helper_dir)
    monkeypatch.syspath_prepend(root)
    return root, bytecode


def test_a_removed_bytecode_file_of_a_mains_helper_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The manager's run of main uses the helper's bytecode, which CPython's own check
    accepts though its source now imports click. Each check probes every child again: while
    that bytecode stays, the run imports no click; once it is removed, with the source
    unchanged, the source's import counts."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    root, bytecode = _helper_stale_helper_project(tmp_path, monkeypatch, "import driver_helper\n")
    spy = mocker.spy(admission, "_probe_children")
    for _ in range(2):
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        ), "the accepted bytecode imports no click"
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    bytecode.unlink()
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the removed bytecode is measured by the next check's probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


# Mains that change the helper's bytecode right after they import it, during the measured run.
_REMOVING_MAIN = """\
import pathlib
import driver_helper
pathlib.Path(driver_helper.__cached__).unlink(missing_ok=True)
"""
_REPLACING_MAIN = """\
import py_compile
import driver_helper
# Bytecode of the helper's own source, which imports click, for the next import.
py_compile.compile(driver_helper.__file__, cfile=driver_helper.__cached__, doraise=True)
"""


@pytest.mark.parametrize(
    "main_text",
    [
        pytest.param(_REMOVING_MAIN, id="removed"),
        pytest.param(_REPLACING_MAIN, id="replaced"),
    ],
)
def test_a_mains_helper_bytecode_changed_by_the_measured_run_is_probed_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    main_text: str,
) -> None:
    """The probe's run of main imports the helper's stale bytecode, which imports no
    click, then main removes or replaces that bytecode. The first check allows the root's
    `click/`: the measured run imported no click. Every later manager imports the helper's
    source, or bytecode of it, which imports click, so no names that run measured may stand
    for a later check: the second check probes every child again and refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    root, _ = _helper_stale_helper_project(tmp_path, monkeypatch, main_text)
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    assert _probe_reason(spy) is None, "the measured run imported the stale bytecode"
    _assert_hidden(root, (), [item])
    assert spy.call_count == 2, "main's change of the bytecode is measured by the next check"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


def _helper_compile_stale(path: pathlib.Path, source: str, *, optimize: int) -> pathlib.Path:
    """Leave `path` holding `source`, with bytecode of `pass` padded to the same size and the
    mtime put back, which CPython runs in place of the source: written where `py_compile` puts
    it now, for `optimize`. Returns that bytecode file."""
    path.write_text("pass".ljust(len(source) - 1) + "\n")
    compiled = py_compile.compile(
        str(path),
        optimize=optimize,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        doraise=True,
    )
    assert compiled is not None
    stale = path.stat()
    path.write_text(source)
    os.utime(path, ns=(stale.st_atime_ns, stale.st_mtime_ns))
    return pathlib.Path(compiled)


@pytest.mark.parametrize("late", ["optimize", "pycache-prefix"])
def test_a_main_module_runs_the_bytecode_where_its_manager_looks(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture", late: str
) -> None:
    """A main run by module name runs its bytecode from where the manager looks for
    it, which a variable set after this process started moves: `PYTHONOPTIMIZE=1` to its
    `opt-1` file, `PYTHONPYCACHEPREFIX` under that prefix. That bytecode, of a source of the
    same size with the mtime put back, imports no click, though main's source does. The first
    check allows the root's `click/`; once that bytecode is removed, with the source and the
    environment unchanged, the next check refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    mains = tmp_path / "mains"
    mains.mkdir()
    main = mains / f"pivot_bytecode_main_{uuid.uuid4().hex}.py"
    prefix = tmp_path / "pycache"
    with monkeypatch.context() as compiling:
        if late == "pycache-prefix":
            # Only while `py_compile` picks the file: this process keeps its own setting.
            compiling.setattr(sys, "pycache_prefix", str(prefix))
        bytecode = _helper_compile_stale(
            main, "import click\n", optimize=1 if late == "optimize" else 0
        )
    assert bytecode.is_file()
    if late == "optimize":
        monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    else:
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_name": main.stem})
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(mains)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(admission, "_probe_children")
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the manager runs the bytecode, which imports no click"
    assert _probe_reason(spy) is None, "no probe may fail"
    bytecode.unlink()
    _assert_hidden(root, (), [item])


def _helper_stale_main_helper(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """`_helper_stale_helper_project` with a path main that imports its helper: the root, the
    helper's source and its bytecode file."""
    root, bytecode = _helper_stale_helper_project(tmp_path, monkeypatch, "import driver_helper\n")
    return root, tmp_path / "driver" / "driver_helper.py", bytecode


def _helper_stale_main_module(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A project with a harmless root `click/`, run by a main module name from outside it.
    Main's source imports click; its bytecode, where `py_compile` puts it, is of `pass` padded
    to the same size with the mtime put back (`_helper_compile_stale`), which CPython's own
    check accepts and runs instead. Returns the root, main's source and that bytecode file."""
    mains = tmp_path / "mains"
    mains.mkdir()
    main = mains / f"pivot_touched_main_{uuid.uuid4().hex}.py"
    bytecode = _helper_compile_stale(main, "import click\n", optimize=0)
    assert bytecode.is_file()
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_name": main.stem})
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(mains)
    monkeypatch.syspath_prepend(root)
    return root, main, bytecode


@pytest.mark.parametrize(
    "stale",
    [
        pytest.param(_helper_stale_main_helper, id="helper-of-main"),
        pytest.param(_helper_stale_main_module, id="main-module"),
    ],
)
def test_a_source_of_mains_run_whose_mtime_alone_moved_is_probed_again(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    stale: Callable[
        [pathlib.Path, pytest.MonkeyPatch], tuple[pathlib.Path, pathlib.Path, pathlib.Path]
    ],
) -> None:
    """The manager's run of main runs bytecode that CPython's own check accepts for a source
    that imports click: a helper's, or that of main run by module name. That bytecode imports
    no click, so the first check allows the root's `click/`. Then only the source's mtime moves
    on by a second, with no byte of the source or of its bytecode file written: CPython's check
    now refuses that bytecode, so the next manager runs the source and imports click. The next
    check probes the manager again and refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    root, source, bytecode = stale(tmp_path, monkeypatch)
    spy = mocker.spy(admission, "_probe_children")
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the accepted bytecode imports no click"
    contents = (source.read_bytes(), bytecode.read_bytes())
    status = source.stat()
    os.utime(source, ns=(status.st_atime_ns, status.st_mtime_ns + 1_000_000_000))
    assert (source.read_bytes(), bytecode.read_bytes()) == contents, "only the mtime moved"
    _assert_hidden(root, (), [item])
    assert "manager" in spy.call_args.args[0], "the manager is probed again"


# Imports click only when the data file beside it holds 1.
_SWITCHED_MAIN = """\
import pathlib

if pathlib.Path(__file__).with_name("switch.txt").read_text() == "1":
    import click
"""


def test_a_data_file_main_reads_changed_between_checks_is_probed_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Main, a script outside the project, reads a data file beside it and imports click only
    when that file holds 1. The first check, while it holds 0, allows the root's `click/`.
    Then only that file changes, to 1: main's source, its arguments, the interpreter flags, the
    environment and the path stay as they were. The next manager's run of main imports click,
    so the next check probes the manager again and refuses `click/`."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    driver = tmp_path / "driver"
    driver.mkdir()
    switch = driver / "switch.txt"
    switch.write_text("0")
    main = driver / "main.py"
    main.write_text(_SWITCHED_MAIN)
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    spy = mocker.spy(admission, "_probe_children")
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "main read 0 and imported no click"
    switch.write_text("1")
    _assert_hidden(root, (), [item])
    assert "manager" in spy.call_args.args[0], "the manager is probed again"


def test_a_worker_import_of_user_code_is_measured_at_each_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A loader module of the pipeline, outside the project and every library, holds
    `_SWITCHED_MAIN`, with its bytecode already written, as a module imported before has it.
    The worker imports it, so the worker's names depend on user code, which can read any file,
    and are not kept. The first check, while the data file holds 0, allows the root's `click/`;
    once only that file holds 1, the next check probes the worker again and refuses `click/`.
    Each check probes every child again."""
    item = f"click/ would replace module 'click' ({_hidden_description('click')})"
    loader_dir = tmp_path / "loaders"
    loader_dir.mkdir()
    switch = loader_dir / "switch.txt"
    switch.write_text("0")
    module = f"pivot_switched_loader_{uuid.uuid4().hex}"
    source = loader_dir / f"{module}.py"
    source.write_text(_SWITCHED_MAIN)
    py_compile.compile(str(source), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    monkeypatch.setattr(admission, "_main_preparation", lambda: dict[str, str]())
    root = _hidden_project(tmp_path, monkeypatch, {"click/__init__.py": ""})
    monkeypatch.syspath_prepend(loader_dir)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(admission, "_probe_children")
    assert (
        admission.refuse_hidden_dependencies(root, (module,), executor_core.POOL_CHILDREN, None)
        is None
    ), "the worker read 0 and imported no click"
    switch.write_text("1")
    _assert_hidden(root, (module,), [item])
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


# Run by a venv's interpreter as the coordinator: two checks in one process, with an edit of an
# editable library's module between them. Pivot's imports stay under the guard, so the
# manager's run of this script imports only `pathlib` and `sys`.
_EDITED_LIBRARY_CHECK = """\
import pathlib
import sys

if __name__ == "__main__":
    from pivot import exceptions
    from pivot.executor import admission, core

    root = pathlib.Path(sys.argv[1])
    module = pathlib.Path(sys.argv[2])
    # As discovery puts the project on the coordinator's path.
    sys.path.insert(0, str(root))
    loaders = (module.stem,)
    admission.refuse_hidden_dependencies(root, loaders, core.POOL_CHILDREN, None)
    print("FIRST_CHECK_PASSED", flush=True)
    module.write_text("import colorsys\\n\\nVALUE = colorsys.rgb_to_hls(0, 0, 0)\\n")
    try:
        admission.refuse_hidden_dependencies(root, loaders, core.POOL_CHILDREN, None)
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print("SECOND_CHECK_PASSED")
"""


def test_an_editable_library_edited_between_two_checks_is_probed_again(
    tmp_path: pathlib.Path,
) -> None:
    """A library installed editable outside the project, as pip's `install -e git+...` puts its
    checkout in `<venv>/src` and names it in a `.pth` file of the venv's site-packages: under
    the interpreter's prefix, so its module is library code. That module is a loader module of
    the pipeline, which the worker imports. A coordinator that the venv's interpreter runs
    checks a project with a harmless root colorsys.py twice, and between the checks the module
    is edited to import colorsys. The second check probes every child again, the worker's
    import of the edited module imports colorsys, and the check refuses colorsys.py."""
    item = f"colorsys.py would replace module 'colorsys' ({_hidden_description('colorsys')})"
    venv = installed_dists.make_venv(tmp_path / "venv")
    module = f"pivot_editable_{uuid.uuid4().hex}"
    checkout = tmp_path / "venv" / "src" / module
    checkout.mkdir(parents=True)
    source = checkout / f"{module}.py"
    source.write_text("VALUE = 1\n")
    (venv.site_packages / f"{module}.pth").write_text(f"{checkout}\n")
    root = tmp_path / "project"
    root.mkdir()
    (root / "colorsys.py").write_text("VALUE = 1\n")
    script = tmp_path / "driver" / "check.py"
    script.parent.mkdir()
    script.write_text(_EDITED_LIBRARY_CHECK)
    proc = subprocess.run(
        [str(venv.python), str(script), str(root), str(source)],
        cwd=root,
        env=helpers.cli_env(tmp_path / "home", PYTHONPATH=None, PYTHONSAFEPATH=None),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert "FIRST_CHECK_PASSED" in proc.stdout, proc.stdout + proc.stderr
    assert proc.returncode == 1, proc.stdout + proc.stderr
    _assert_hidden_details(proc.stderr, [item])
    assert "SECOND_CHECK_PASSED" not in proc.stdout


def test_a_later_change_of_the_inherited_environment_is_probed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Main imports `html` only in safe-path mode. Two checks with no `PYTHONSAFEPATH` each
    probe every child. Once this process sets `PYTHONSAFEPATH=1`, its own `sys.flags`
    unchanged, the next manager inherits it and starts in safe-path mode: the next check, which
    probes every child again in that environment, refuses the root's html.py."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    main = tmp_path / "main.py"
    main.write_text("import sys\nif sys.flags.safe_path:\n    import html\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    spy = mocker.spy(admission, "_probe_children")
    for _ in range(2):
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        ), "a manager that starts without safe-path mode imports no html"
    assert spy.call_count == 2, "each check probes"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    _assert_hidden(root, (), [item])
    assert spy.call_count == 3, "the changed environment is measured by the next check"
    assert set(spy.call_args.args[0]) == set(executor_core.POOL_CHILDREN), "every child again"


def test_each_probe_child_reads_a_workers_flags_from_startup_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every child's `sitecustomize`, and `vr_fl`, a loader module a worker imports, each write
    to `mark` what they read of the interpreter's flags, and whether a Python child they start
    gets `-S`. Every interpreter starts with `PYTHONOPTIMIZE=1`. Each probe child, which starts
    with `-S`, reads the flags the child it models starts with, from startup on, in the run's
    check and a prediction's: `no_site` 0, `optimize` 1, and no `-S` for a child started
    through `subprocess` or `multiprocessing`."""
    mark = tmp_path / "mark"
    written = site_startup.FLAGS_WRITTEN.format(mark=str(mark))
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    startup, library = tmp_path / "startup", tmp_path / "library"
    for directory in (startup, library):
        directory.mkdir()
    (startup / "sitecustomize.py").write_text(written)
    (library / "vr_fl.py").write_text(written)
    monkeypatch.setenv("PYTHONPATH", str(startup))
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    monkeypatch.syspath_prepend(library)
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())

    predicted = admission.refuse_hidden_dependencies(
        root, ("vr_fl",), executor_core.POOL_CHILDREN, stores
    )
    ran = admission.refuse_hidden_dependencies(root, ("vr_fl",), executor_core.POOL_CHILDREN, None)

    assert (predicted, ran) == (None, None)
    worker = {"no_site": 0, "optimize": 1, "subprocess": False, "multiprocessing": False}
    lines = [json.loads(line) for line in mark.read_text().splitlines()]
    probes = 2 * len(executor_core.POOL_CHILDREN)
    assert (len(lines), [line for line in lines if line != worker]) == (probes + 2, []), lines


def test_the_managers_main_sees_the_arguments_its_manager_starts_with(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Main imports `html` unless `-S` is among the interpreter's arguments (`sys.orig_argv`),
    which no manager starts with. The manager's probe, started with `-S` to run site's startup
    itself, runs main without it there, so main imports `html` as the manager does, and the
    check refuses the root's html.py."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    main = tmp_path / "main.py"
    main.write_text('import sys\nif "-S" not in sys.orig_argv:\n    import html\n')
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    _assert_hidden(root, (), [item])


@pytest.mark.parametrize(
    "imported",
    [
        pytest.param(
            "if sys.flags.no_site:\n    import html\nelse:\n    import colorsys\n",
            id="main-branches-on-no-site",
        ),
        pytest.param("import colorsys\n", id="main-imports-the-modules-of-a-start-with-site"),
    ],
)
def test_the_managers_main_reads_the_flags_its_manager_starts_with(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, imported: str
) -> None:
    """Main imports `colorsys` where `sys.flags.no_site` reads 0, as in a manager, and `html`
    where it reads 1; or `colorsys` whatever the flags read (control). The manager's probe runs
    main with the manager's flags, so neither imports `html`, and the check allows the root's
    html.py, as for the control."""
    main = tmp_path / "main.py"
    main.write_text("import sys\n" + imported)
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None


@pytest.mark.parametrize(
    "imported",
    [
        pytest.param(
            "if sys.flags.no_site:\n    import colorsys\nelse:\n    import hidlib\n",
            id="startup-branches-on-no-site",
        ),
        pytest.param("import hidlib\n", id="startup-imports-the-modules-of-a-start-with-site"),
    ],
)
def test_startup_reads_the_flags_of_the_child_each_probe_models(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, imported: str
) -> None:
    """Every child's `sitecustomize` imports the library `hidlib` where `sys.flags.no_site`
    reads 0, as in a child the pool starts, or whatever the flags read (control). A worker's
    loader module `bridge` imports `hidlib`, which the root's hidlib.py would replace where
    startup had not imported the library's. Each probe child runs startup with the flags its
    child starts with, so startup imports the library's `hidlib`, and the check allows the
    root's hidlib.py, as for the control."""
    root = _hidden_project(tmp_path, monkeypatch, {"hidlib.py": "VALUE = 'project'\n"})
    startup, library = tmp_path / "startup", tmp_path / "library"
    for directory in (startup, library):
        directory.mkdir()
    (startup / "sitecustomize.py").write_text("import sys\n" + imported)
    (library / "hidlib.py").write_text("VALUE = 'library'\n")
    (library / "bridge.py").write_text("import hidlib\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(startup), str(library))))
    monkeypatch.setattr(sys, "path", [*sys.path, str(library)])
    assert (
        admission.refuse_hidden_dependencies(root, ("bridge",), executor_core.POOL_CHILDREN, None)
        is None
    )


@pytest.mark.parametrize(
    "no_site",
    [
        pytest.param(1, id="pivot-started-with-no-site-startup"),
        pytest.param(0, id="pivot-started-with-site-startup"),
    ],
)
def test_the_managers_main_reads_no_site_as_its_launcher_starts_the_manager(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, no_site: int
) -> None:
    """Main writes to `mark` what `sys.flags.no_site` reads. multiprocessing's launcher gives
    the manager this process's interpreter flags, `-S` among them where Pivot itself started
    with `-S` (`no_site` 1 here). The manager's probe, launched with those flags, then runs no
    site startup and its main reads `no_site` 1, as the manager's does; without it, startup runs
    with a worker's flags and main reads 0."""
    mark = tmp_path / "mark"
    main = tmp_path / "main.py"
    main.write_text(
        f"import sys\n\nwith open({str(mark)!r}, 'a') as marked:\n"
        + "    marked.write(f'{sys.flags.no_site}\\n')\n"
    )
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    monkeypatch.setattr(sys, "flags", sys.flags.__replace__(no_site=no_site))

    checked = admission.refuse_hidden_dependencies(
        root, (), {"manager": executor_core.CHILD_MODULES["manager"]}, None
    )

    assert (checked, mark.read_text().splitlines()) == (None, [str(no_site)])


def test_a_site_module_in_the_working_directory_replaces_no_startup_of_a_probe(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The working directory, each probe child's own search path entry under `-c`, holds a
    `site.py`, and frozen modules are off, so `site` is a file the import system looks up. A
    child the pool starts runs site's startup before that entry is on its path, and so does each
    probe child: the check allows the root's site.py, which no child imports."""
    root = _hidden_project(
        tmp_path,
        monkeypatch,
        {"site.py": "raise RuntimeError('replaced')\n", "colorsys.py": ""},
    )
    monkeypatch.setenv("PYTHON_FROZEN_MODULES", "off")
    try:
        checked: object = admission.refuse_hidden_dependencies(
            root, (), executor_core.POOL_CHILDREN, None
        )
    except Exception as error:  # noqa: BLE001 - a probe that failed is the outcome asserted
        checked = error

    assert checked is None


@pytest.mark.parametrize(
    ("restored", "frozen"),
    [
        pytest.param("site.py", "off", id="site-where-frozen-modules-are-off"),
        pytest.param("encodings/__init__.py", None, id="encodings-the-interpreters-start-imports"),
    ],
)
def test_a_module_a_restore_leaves_on_pythonpath_replaces_no_start_of_a_probe(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: str, frozen: str | None
) -> None:
    """The run's earlier writes restore a module that raises into `src`, which `PYTHONPATH`
    names: `site`, a file the import system looks up where frozen modules are off, or
    `encodings`, which the interpreter's own start imports. Each probe child starts without
    `PYTHONPATH`, loads its helpers and imports `os` and `site`, then puts the entries
    `PYTHONPATH` adds on its path and runs site's startup: the run's check, where the file
    stands, and a prediction's, where only the view holds it, both allow the root's colorsys.py,
    which no child imports."""
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    src = tmp_path / "src"
    module = src / restored
    module.parent.mkdir(parents=True)
    replaced = "raise RuntimeError('replaced')\n"
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    _restore_probe_source(stores, module, replaced, "0123456789abcdef")
    monkeypatch.setenv("PYTHONPATH", str(src))
    if frozen is not None:
        monkeypatch.setenv("PYTHON_FROZEN_MODULES", frozen)

    predicted = admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, stores)
    module.write_text(replaced)
    ran = admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)

    assert (predicted, ran) == (None, None)


# The startup directory a probe child's `PYTHONPATH` names, by case: the files the disk holds
# below the test's directory; the file the run's earlier writes restore, which puts the project's
# root first on the search path (`_PUTS_ROOT_FIRST`); and the modules the child imports on its
# start path, after startup.
_PUTS_ROOT_FIRST = "import sys\n\nsys.path.insert(0, ROOT)\n"
_SLOW_PROBE_CASES = {
    "sitecustomize": (dict[str, str](), "startup/sitecustomize.py", ("colorsys",)),
    "pth-line-module": (
        {
            "startup/sitecustomize.py": "import site\n\nsite.addsitedir(SITES)\n",
            "sites/vr.pth": "import vr_pth\n",
        },
        "sites/vr_pth.py",
        ("colorsys",),
    ),
    "caught-after-startup": (
        {"startup/vr_catch.py": "try:\n    import vr_late\nexcept OSError:\n    pass\n"},
        "startup/vr_late.py",
        ("vr_catch", "colorsys"),
    ),
    "stderr-on-dev-null": (
        {
            "startup/sitecustomize.py": relay_rows._SLOW_AFTER.format(
                "os.dup2(os.open(os.devnull, os.O_WRONLY), 2)"
            )
        },
        "startup/vr_slow.py",
        ("colorsys",),
    ),
    "stderr-closed": (
        {"startup/sitecustomize.py": relay_rows._SLOW_AFTER.format("os.close(2)")},
        "startup/vr_slow.py",
        ("colorsys",),
    ),
    "stderr-mid-line": (
        {
            "startup/sitecustomize.py": relay_rows._SLOW_AFTER.format(
                "os.write(2, b'a line not ended')"
            )
        },
        "startup/vr_slow.py",
        ("colorsys",),
    ),
    "daemon-thread": (
        {"startup/sitecustomize.py": relay_rows._DAEMON_ASK},
        "startup/vr_late.py",
        ("colorsys",),
    ),
}


@pytest.mark.parametrize(
    ("case", "wait_s", "slow"),
    [
        pytest.param("sitecustomize", 60.0, True, id="a-restored-sitecustomize-outlasting-it"),
        pytest.param("pth-line-module", 60.0, True, id="a-pth-lines-module-outlasting-it"),
        pytest.param(
            "caught-after-startup",
            60.0,
            True,
            id="a-module-code-catches-after-startup-outlasting-it",
        ),
        pytest.param("stderr-on-dev-null", 60.0, True, id="with-stderr-on-dev-null-outlasting-it"),
        pytest.param("stderr-closed", 60.0, True, id="with-stderr-closed-outlasting-it"),
        pytest.param("stderr-mid-line", 60.0, True, id="with-stderr-mid-line-outlasting-it"),
        pytest.param("daemon-thread", 60.0, True, id="a-daemon-threads-ask-outlasting-it"),
        pytest.param("sitecustomize", 0.5, False, id="a-restored-sitecustomize-within-it"),
        pytest.param("pth-line-module", 0.5, False, id="a-pth-lines-module-within-it"),
        pytest.param("stderr-closed", 0.5, False, id="with-stderr-closed-within-it"),
    ],
)
def test_a_probe_whose_own_read_outlasts_its_bound_gives_no_answer(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: str, wait_s: float, slow: bool
) -> None:
    """A prediction's earlier writes restore, from an object only the run's download publishes,
    a file that puts the project's root first on the search path, so the child the run starts
    then imports the root's colorsys.py, which the run refuses: the child's `sitecustomize`, the
    module a `.pth` line imports, a module that a module the child imports after startup
    imports, catching `OSError`, a module the `sitecustomize` imports, catching `OSError`, once
    it moved standard error to `/dev/null`, closed it or wrote part of a line there, or a module
    a daemon thread of startup imports, which the end of the program does not wait for. Pivot
    gives the probe child 12 s (20 s where the read ends in time), its report due 10 s before.
    Where Pivot's read of the object outlasts that time, the code that imported it goes on
    without the file and the child computes its answer so, but its report names the read: the
    check refuses every suspect, naming that read once, by the time the child's report was due,
    where it would allow colorsys.py. A read that ends within it refuses as the run does."""
    item = f"colorsys.py would replace module 'colorsys' ({_hidden_description('colorsys')})"
    files, restored_name, start = _SLOW_PROBE_CASES[case]
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""}, cwd="sub")
    reading = tmp_path / "reading"
    (tmp_path / "startup").mkdir()
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            text.replace("SITES", repr(str(tmp_path / "sites"))).replace(
                "READING", repr(str(reading))
            )
        )
    restored = tmp_path / restored_name
    data = _PUTS_ROOT_FIRST.replace("ROOT", repr(str(root))).encode()
    key = "0123456789abcdef"
    released = threading.Event()

    def read_slowly(_key: str) -> bytes:
        reading.touch()
        released.wait(wait_s)
        return data

    published = cache.Published(tmp_path / "cache", read_object=read_slowly)
    published.add_row([key], {})
    view = workspace.Foreseen.empty()
    view.restore(
        restored,
        restore_record.Restored(pivot_types.FileHash(hash=key, isexec=False), None, size=len(data)),
    )
    children = {
        "starting": admission.ChildModules(
            start=start, other=(), environment=admission.ChildEnvironment.PYTHON
        )
    }
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "startup"))
    # A read that outlasts the bound need hold the child only until its report is due,
    # `import_origin._REPORT_MARGIN_S` before Pivot would end it.
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 12 if slow else 20)
    started = time.monotonic()
    try:
        with pytest.raises(exceptions.HiddenDependencyError) as predicted:
            admission.refuse_hidden_dependencies(
                root, (), children, lock.ForeseenStores(published, view)
            )
    finally:
        released.set()
    elapsed = time.monotonic() - started
    reading.unlink(missing_ok=True)
    restored.write_bytes(data)
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, (), children, None)

    _assert_hidden_details(str(ran.value), [item])
    _assert_hidden_details(
        str(predicted.value),
        [item],
        f"starting: {restored_records.SLOW_READ.format(restored)}" if slow else None,
    )
    assert elapsed < view_finder.CHILD_TIMEOUT_S, elapsed


# A start module that meets a note of a loader Pivot cannot measure, the `sitecustomize`'s
# `OwnData` for `noted`, and catches the `SystemExit` it raises; and one that runs the selected
# loader of the root's `vr_target` itself, without the import system, so no spec attributes that
# load.
_AFTER_A_SLOW_READ = {
    "an-unmodelled-loader-note": "try:\n    import vr_noted\nexcept SystemExit:\n    pass\n",
    "an-unattributed-load": (
        "import importlib.util\nimport types\n\n"
        + "spec = importlib.util.find_spec('vr_target')\n"
        + "spec.loader.exec_module(types.ModuleType('vr_target'))\n"
    ),
}


@pytest.mark.parametrize("other", list(_AFTER_A_SLOW_READ))
def test_a_probe_names_its_slow_read_ahead_of_another_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture", other: str
) -> None:
    """A prediction's earlier writes restore `vr_slow`, from an object only the run's download
    publishes, which the probe child's `sitecustomize` imports, catching `OSError`, once it moved
    standard error to `/dev/null`; Pivot's read of it outlasts the time the child's report is
    due. After startup the child meets another failure too: a note of a loader Pivot cannot
    measure, which the module that met it catches, or a load of a selected candidate's loader
    that no spec attributes. The child's answer is unknown either way, and the slow read is what
    leaves it so: the check refuses every suspect naming that read, which only the report
    carries, not the other failure."""
    root = _hidden_project(
        tmp_path, monkeypatch, {"colorsys.py": "", "vr_target.py": "VALUE = 'project'\n"}
    )
    startup, noted, library = (tmp_path / name for name in ("startup", "noted", "library"))
    for directory in (startup, noted, library):
        directory.mkdir()
    (startup / "sitecustomize.py").write_text(
        origins._NOTED_HOOK.format(taken=str(noted))
        + f"sys.path.append({str(noted)!r})\nsys.path.insert(0, {str(root)!r})\n"
        + relay_rows._SLOW_AFTER.format("os.dup2(os.open(os.devnull, os.O_WRONLY), 2)")
    )
    (startup / "vr_after.py").write_text(_AFTER_A_SLOW_READ[other])
    (noted / "vr_noted.py").write_text("VALUE = 'noted'\n")
    (library / "vr_target.py").write_text("VALUE = 'library'\n")
    monkeypatch.syspath_prepend(str(library))
    restored = startup / "vr_slow.py"
    data = b"VALUE = 'slow'\n"
    key = "0123456789abcdef"
    released = threading.Event()

    def read_slowly(_key: str) -> bytes:
        released.wait(60)
        return data

    published = cache.Published(tmp_path / "cache", read_object=read_slowly)
    published.add_row([key], {})
    view = workspace.Foreseen.empty()
    view.restore(
        restored,
        restore_record.Restored(pivot_types.FileHash(hash=key, isexec=False), None, size=len(data)),
    )
    children = {
        "starting": admission.ChildModules(
            start=("vr_after",), other=(), environment=admission.ChildEnvironment.PYTHON
        )
    }
    monkeypatch.setenv("PYTHONPATH", str(startup))
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 12)
    spy = mocker.spy(admission, "_probe_children")
    try:
        with pytest.raises(exceptions.HiddenDependencyError):
            admission.refuse_hidden_dependencies(
                root, (), children, lock.ForeseenStores(published, view)
            )
    finally:
        released.set()

    assert _probe_reason(spy) == f"starting: {restored_records.SLOW_READ.format(restored)}"


@final
class _LateSafePathRun:
    """`subprocess.run`, run once this process has set `PYTHONSAFEPATH=1`: the live environment
    changes after the check read it and before each probe starts."""

    def __init__(self, patched: pytest.MonkeyPatch) -> None:
        self._patched = patched
        self._run = subprocess.run
        self.started = list[None]()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._patched.setenv("PYTHONSAFEPATH", "1")
        self.started.append(None)
        return self._run(*args, **kwargs)


def test_probes_start_in_the_environment_the_check_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The check reads the environment once, and its probes start in that one. Main
    imports `html` only in safe-path mode. This process sets `PYTHONSAFEPATH=1` only as each
    probe starts, after the check read the environment without it: the manager's probe still
    runs main outside safe-path mode, and the root's html.py is allowed, as it is again once
    the variable is gone."""
    main = tmp_path / "main.py"
    main.write_text("import sys\nif sys.flags.safe_path:\n    import html\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    spy = mocker.spy(admission, "_probe_children")
    with monkeypatch.context() as patched:
        late = _LateSafePathRun(patched)
        patched.setattr(subprocess, "run", late)
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        ), "the probes started in the environment the check read"
        assert late.started, "the probes started through subprocess.run"
    assert _probe_reason(spy) is None, "no probe may fail"
    assert os.environ.get("PYTHONSAFEPATH") is None, "the variable is gone again"
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None


def test_a_root_namespace_portion_joins_the_installed_namespace_in_mains_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Control for row 11: the root's `ruamel/`, with no `__init__.py`, is a portion of
    the installed `ruamel` namespace package, not a module that hides it. Main, outside the
    project, puts the root on `sys.path` and imports a helper from that portion. The manager's
    run of main finds the helper and the installed portions in one package, no probe fails, and
    the harmless calendar.py, which makes the probes run, is not refused."""
    spec = importlib.util.find_spec("ruamel")
    assert spec is not None and spec.submodule_search_locations is not None
    installed = {os.path.realpath(entry) for entry in spec.submodule_search_locations}
    assert installed, "ruamel is an installed namespace package"
    helper = f"pivot_local_{uuid.uuid4().hex}"
    observed = tmp_path / "observed"
    main = tmp_path / "main.py"
    main.write_text(
        f"""\
import sys

sys.path.insert(0, {str(tmp_path / "project")!r})
import ruamel.{helper}

with open({str(observed)!r}, "w") as observed:
    observed.write("\\n".join([ruamel.{helper}.VALUE, *ruamel.__path__]))

if __name__ == "__main__":
    raise SystemExit("the manager's run of main must not reach its guarded part")
"""
    )
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    root = _hidden_project(
        tmp_path,
        monkeypatch,
        {"calendar.py": "VALUE = 1\n", f"ruamel/{helper}.py": 'VALUE = "local"\n'},
    )
    assert root == tmp_path / "project"
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    assert _probe_reason(spy) is None, "no probe may fail"
    value, *portions = observed.read_text().splitlines()
    assert value == "local", "main's run imported the helper from the root's portion"
    joined = {os.path.realpath(portion) for portion in portions}
    assert os.path.realpath(root / "ruamel") in joined, joined
    assert installed <= joined, f"the installed portions {installed} joined {joined}"


# Prepended to the probe program: each probe interpreter reports at a loopback barrier, which
# opens only once every probe has arrived, before it measures anything.
_PROBE_BARRIER = """\
import socket as _pivot_barrier_socket
with _pivot_barrier_socket.create_connection(("127.0.0.1", {port}), timeout=60) as _barrier:
    if _barrier.recv(1) != b"1":
        raise SystemExit("the barrier closed before every probe arrived")
del _pivot_barrier_socket, _barrier
"""


def _helper_open_barrier(server: socket.socket, parties: int, arrived: list[int]) -> None:
    """Accept `parties` probe connections, then release them all. Probes that start one after
    another never let the second arrive: the accept times out and the first probe fails."""
    connections = list[socket.socket]()
    try:
        for _ in range(parties):
            connection, _ = server.accept()
            connections.append(connection)
        arrived.append(len(connections))
        for connection in connections:
            connection.sendall(b"1")
    except TimeoutError:
        arrived.append(len(connections))
    finally:
        for connection in connections:
            connection.close()
        server.close()


def test_the_child_probes_start_together(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Rows 22 and 34: one probe per kind of child, all started before any finishes. Each waits
    at a barrier that opens only when all three have arrived."""
    root = _hidden_project(tmp_path, monkeypatch, {"html/__init__.py": "", "colorsys.py": ""})
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(60)
    port = cast("tuple[str, int]", server.getsockname())[1]
    monkeypatch.setattr(
        admission,
        "_CHILD_PROBE_PROGRAM",
        _PROBE_BARRIER.format(port=port) + admission._CHILD_PROBE_PROGRAM,
    )
    parties = len(executor_core.POOL_CHILDREN)
    arrived = list[int]()
    barrier = threading.Thread(target=_helper_open_barrier, args=(server, parties, arrived))
    barrier.start()
    spy = mocker.spy(admission, "_probe_children")
    try:
        result = admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
    finally:
        barrier.join(120)
    assert not barrier.is_alive(), "the barrier never finished"
    assert arrived == [parties], f"probes at the barrier together: {arrived}"
    assert result is None
    assert _probe_reason(spy) is None, "every probe passed the barrier"


def test_a_venv_under_the_root_is_not_removed_from_the_library_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 13: yaml/ hides the PyYAML in the project's .venv, not a different installation."""
    spec = importlib.util.find_spec("yaml")
    assert spec is not None and spec.origin is not None
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": ""})
    site_packages = root / ".venv/lib/python3.13/site-packages"
    target = site_packages / "yaml"
    # A working copy, not a symlink: realpath must still name the project's venv.
    shutil.copytree(pathlib.Path(spec.origin).parent, target)
    monkeypatch.syspath_prepend(site_packages)
    monkeypatch.syspath_prepend(root)
    item = f"yaml/ would replace module 'yaml' ({os.path.realpath(target / '__init__.py')})"
    _assert_hidden(root, (), [item])


def test_names_held_by_sitecustomize_are_not_new_child_imports(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 21: the probe excludes wi_startup already held when sitecustomize finished."""
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text("import wi_startup\n")
    (startup / "wi_startup.py").write_text("VALUE = 1\n")
    root = _hidden_project(tmp_path, monkeypatch, {"wi_startup.py": "VALUE = 2\n"})
    monkeypatch.setenv("PYTHONPATH", str(startup))
    monkeypatch.syspath_prepend(startup)
    monkeypatch.syspath_prepend(root)
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    assert spy.call_count == 1


# Aliases: a top-level name of the project that is a link to the very module a child imports
# from a library. Each child's normal loaders choose its source or cached code and measure
# the dependencies imported through that link.


def _helper_pyyaml_package() -> pathlib.Path:
    """The folder of the installed PyYAML package."""
    return pathlib.Path(_hidden_description("yaml")).parent


def _helper_stdlib_copy() -> pathlib.Path:
    """The standard library's `copy.py`."""
    return pathlib.Path(_hidden_description("copy"))


def _helper_link(folder: pathlib.Path, name: str, target: pathlib.Path) -> pathlib.Path:
    """Make `folder / name` a symbolic link to `target`, and return it."""
    link = folder / name
    link.symlink_to(target, target_is_directory=target.is_dir())
    return link


def _helper_cache_path(
    source: pathlib.Path, monkeypatch: pytest.MonkeyPatch, prefix: pathlib.Path | None = None
) -> pathlib.Path:
    """The bytecode file a child reads for `source`: where this process's own settings, which
    the children inherit, put it, or under `prefix`, the `PYTHONPYCACHEPREFIX` the children
    start with."""
    with monkeypatch.context() as cached:
        if prefix is not None:
            cached.setattr(sys, "pycache_prefix", str(prefix))
        return pathlib.Path(importlib.util.cache_from_source(str(source)))


def _helper_compile_other_code(
    source: pathlib.Path, cfile: pathlib.Path, scratch: pathlib.Path
) -> None:
    """Write `cfile`, bytecode that CPython's own check accepts for `source` and that holds
    other code: compiled from `pass` padded to `source`'s size, in a file of `scratch` given
    `source`'s mtime, as `_helper_compile_stale` makes it without writing `source`, which links
    to a library's file."""
    status = source.stat()
    scratch.mkdir(exist_ok=True)
    other = scratch / source.name
    other.write_text("pass".ljust(status.st_size - 1) + "\n")
    os.utime(other, ns=(status.st_atime_ns, status.st_mtime_ns))
    py_compile.compile(
        str(other),
        cfile=str(cfile),
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        doraise=True,
    )


_CACHED_HTML_IMPORT = 'import html\nhtml.escape("<cached>")\n'


def _helper_compile_alias_code(
    source: pathlib.Path, cfile: pathlib.Path, scratch: pathlib.Path, appended_code: str
) -> None:
    """Give a test-owned alias timestamp-valid cached code with an explicit appended payload."""
    original = source.read_text()
    extra = "\n" + appended_code
    source.write_text(original + "\n#" + " " * (len(extra) - 3) + "\n")
    scratch.mkdir(exist_ok=True)
    other = scratch / source.name
    other.write_text(original + extra)
    status = source.stat()
    assert other.stat().st_size == status.st_size
    os.utime(other, ns=(status.st_atime_ns, status.st_mtime_ns))
    py_compile.compile(
        str(other),
        cfile=str(cfile),
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        doraise=True,
    )


def _helper_copy_module(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Copy stdlib copy.py into a test-owned path entry so its source may be changed safely."""
    site = tmp_path / "site"
    site.mkdir()
    module = site / "copy.py"
    shutil.copyfile(_helper_stdlib_copy(), module)
    monkeypatch.syspath_prepend(site)
    return module


def _helper_pyyaml_copy(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """A copy of the installed PyYAML package, without its bytecode, in a path entry of this
    test's own ahead of the installed one, as a `--target` install is: the PyYAML each child
    imports, which the test may change without changing the installation other tests share.
    Returns the copy's package folder."""
    site = tmp_path / "site"
    package = site / "yaml"
    shutil.copytree(_helper_pyyaml_package(), package, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.syspath_prepend(site)
    return package


@pytest.mark.parametrize(
    ("name", "target"),
    [
        pytest.param("yaml", _helper_pyyaml_package, id="row-P5-package"),
        pytest.param("copy.py", _helper_stdlib_copy, id="row-P6-module"),
    ],
)
def test_a_link_to_the_library_module_a_child_imports_is_allowed(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    name: str,
    target: Callable[[], pathlib.Path],
) -> None:
    """Rows P5 and P6: the root's `yaml/` is a link to the installed PyYAML package, or its
    `copy.py` a link to the standard library's `copy.py`. A child imports that name, so the
    check probes. The link is the same import target as the library, and its normal imports
    hide no other dependency, so nothing is refused."""
    linked = target()
    root = _hidden_project(tmp_path, monkeypatch, {})
    _helper_link(root, name, linked)
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    assert spy.call_count == 1, "the link is a suspect, so the check probes"


_FILE_CONTEXT_ALIAS = """\
import pathlib

if pathlib.Path(__file__).with_suffix(".flag").exists():
    import html

    html.escape("<alias>")
"""


_CACHED_FILE_ALIAS = """\
import pathlib

if pathlib.Path(__cached__).exists():
    import html

    html.escape("<cached>")
"""


def _helper_file_context_alias_project(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    """Link a library helper into a project whose html.py must stay unused unless imported."""
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_FILE_CONTEXT_ALIAS)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    _helper_link(root, "probe_dep.py", source)
    monkeypatch.syspath_prepend(library)
    monkeypatch.syspath_prepend(root)
    main = tmp_path / "driver.py"
    main.write_text("import probe_dep\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    return root


def test_an_alias_import_uses_the_alias_file_context(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Equal code can import another dependency only when run through its project alias."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    root = _helper_file_context_alias_project(tmp_path, monkeypatch)
    (root / "probe_dep.flag").touch()
    spy = mocker.spy(admission, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1, "the refusal comes from one set of child probes"
    assert _probe_reason(spy) is None, "the dependency is measured, not a failed-probe fallback"


def test_an_alias_without_the_context_that_imports_a_dependency_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The same alias is harmless when neither location has the flag that imports html."""
    root = _helper_file_context_alias_project(tmp_path, monkeypatch)
    spy = mocker.spy(admission, "_probe_children")

    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None

    assert spy.call_count == 1, "the alias is checked rather than ignored"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_an_alias_cache_file_created_by_import_selects_a_measured_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Normal imports create bytecode before module code checks whether its cache file exists."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_CACHED_FILE_ALIAS)
    imported = helpers.import_before_recorder(source, monkeypatch)
    assert pathlib.Path(imported.__cached__).is_file(), "the coordinator imports the library first"
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    link = _helper_link(root, "probe_dep.py", source)
    assert not _helper_cache_path(link, monkeypatch).exists(), "the alias has not been imported"
    # The worker launcher passes no interpreter flags, so even a pytest started with -B gives
    # this child normal bytecode writes once PYTHONDONTWRITEBYTECODE is removed.
    children = {"worker": executor_core.CHILD_MODULES["worker"]}
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, ("probe_dep",), children, None)

    _assert_hidden_details(str(caught.value), [item])
    assert spy.call_count == 1, "the dependency is measured in the worker's import phase"
    assert _probe_reason(spy) is None, "the refusal must not come from an import failure"


def test_a_root_alias_is_not_used_by_a_start_only_child_running_from_a_subfolder(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A startup import uses the library when the root alias is only on the later worker path."""
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_FILE_CONTEXT_ALIAS)
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(
        tmp_path, monkeypatch, {"probe_dep.flag": "", "sub/html.py": ""}, cwd="sub"
    )
    _helper_link(root, "probe_dep.py", source)
    monkeypatch.setenv("PYTHONPATH", str(library))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    child = admission.ChildModules(
        start=("probe_dep",),
        other=(),
        environment=admission.ChildEnvironment.NATIVE,
        launcher_flags=True,
    )
    spy = mocker.spy(admission, "_probe_children")

    assert admission.refuse_hidden_dependencies(root, (), {"trackers": child}, None) is None

    assert spy.call_count == 1, "the startup import is measured rather than skipped"
    assert _probe_reason(spy) is None, "no probe may fail"


@pytest.mark.parametrize("given", [None, "7"], ids=["unset", "set-by-the-user"])
def test_each_probe_child_starts_with_a_workers_hash_seed(
    monkeypatch: pytest.MonkeyPatch, given: str | None
) -> None:
    """A prediction makes no executor, so this process's environment holds no `PYTHONHASHSEED`
    where the user set none. Each kind of probe child, whether its launcher takes `os.environ`
    or the C environment, starts with the seed the executor gives its workers (`0`), or the
    user's."""
    if given is None:
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    else:
        monkeypatch.setenv("PYTHONHASHSEED", given)
    children = {
        kind.value: admission.ChildModules(start=(), other=(), environment=kind)
        for kind in admission.ChildEnvironment
    }

    environments, failure = admission._child_environments(children)

    assert failure is None
    seeds = {kind: environ.get("PYTHONHASHSEED") for kind, environ in environments.items()}
    assert seeds == dict.fromkeys(admission.ChildEnvironment, given or "0")


def test_a_workers_later_import_uses_a_root_alias_absent_from_its_startup_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Only the worker's later path reaches the alias whose local flag selects an html import."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    library = tmp_path / "site"
    library.mkdir()
    source = library / "probe_dep.py"
    source.write_text(_FILE_CONTEXT_ALIAS)
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(tmp_path, monkeypatch, {"probe_dep.flag": "", "html.py": ""}, cwd="sub")
    _helper_link(root, "probe_dep.py", source)
    monkeypatch.setenv("PYTHONPATH", str(library))
    child = admission.ChildModules(
        start=("argparse",),
        other=("probe_dep",),
        environment=admission.ChildEnvironment.PYTHON,
    )
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, (), {"worker": child}, None)

    _assert_hidden_details(str(caught.value), [item])
    assert spy.call_count == 1, "only the worker's imports are measured"
    assert _probe_reason(spy) is None, "the alias's import is measured, not a failed probe"


_TRACKER_START_IMPORT_CONTROL = """\
import sys

assert not sys.flags.safe_path
assert not sys.flags.ignore_environment
for name in sys.argv[2:]:
    __import__(name)
import random

assert random.__file__ == sys.argv[1], (sys.argv[1], random.__file__)
assert random.__spec__ is not None
assert random.__spec__.origin == sys.argv[1], random.__spec__
assert isinstance(random.Random(0), random.Random)
print("RANDOM_ORIGIN=" + random.__file__)
print("TRACKER_IMPORTS_PASSED")
"""


def _helper_assert_tracker_startup_winner(
    root: pathlib.Path,
    home: pathlib.Path,
    expected_origin: pathlib.Path,
    library: pathlib.Path,
    mocker: "MockerFixture",
) -> None:
    """Check the ordinary tracker's winning module before requiring admission to allow it."""
    child = executor_core.TRACKER_CHILDREN["trackers"]
    control = helpers.run_cli(
        root / "sub",
        home,
        sys.executable,
        "-c",
        _TRACKER_START_IMPORT_CONTROL,
        str(expected_origin),
        *child.start,
    )
    assert control.returncode == 0, (
        "fixture invalid: ordinary tracker-module imports must use the expected random module:\n"
        + control.stdout
        + control.stderr
    )
    assert f"RANDOM_ORIGIN={expected_origin}\n" in control.stdout, control.stdout
    assert "TRACKER_IMPORTS_PASSED" in control.stdout, control.stdout
    assert expected_origin.resolve() == library.resolve()
    assert not (sys.flags.safe_path or sys.flags.ignore_environment), (
        "fixture invalid: the tracker launcher must inherit ordinary coordinator path flags"
    )
    spy = mocker.spy(admission, "_probe_children")

    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.TRACKER_CHILDREN, None) is None
    )

    assert spy.call_count == 1, "the actual tracker child is probed"
    assert set(spy.call_args.args[0]) == set(executor_core.TRACKER_CHILDREN)
    assert _probe_reason(spy) is None, "the tracker probe imports successfully"


def test_a_tracker_startup_alias_precedes_a_conflicting_root_on_pythonpath(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A cwd alias selected before PYTHONPATH's root module leaves the tracker's imports working."""
    linked = pathlib.Path(_hidden_description("random"))
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""}, cwd="sub")
    alias = _helper_link(root / "sub", "random.py", linked)
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)

    _helper_assert_tracker_startup_winner(root, tmp_path / "home", alias, linked, mocker)


def test_a_tracker_startup_library_precedes_a_conflicting_root_on_pythonpath(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """An ordinary stdlib entry before the conflicting root keeps tracker imports working."""
    linked = pathlib.Path(_hidden_description("random"))
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""}, cwd="sub")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(linked.parent), str(root))))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)

    _helper_assert_tracker_startup_winner(root, tmp_path / "home", linked, linked, mocker)


_ROOT_RANDOM_IMPORT_CONTROL = """\
import sys
assert not sys.flags.safe_path
assert not sys.flags.ignore_environment
import random
assert random.__file__ == sys.argv[1], (sys.argv[1], random.__file__)
assert random.__spec__ is not None
assert random.__spec__.origin == sys.argv[1], random.__spec__
print('RANDOM_ORIGIN=' + random.__file__)
"""


def test_a_tracker_startup_root_winner_is_refused_without_a_cwd_alias(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Without an earlier cwd alias, PYTHONPATH's root random module really wins and is refused."""
    library = _hidden_description("random")
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""}, cwd="sub")
    candidate = root / "random.py"
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    control = helpers.run_cli(
        root / "sub",
        tmp_path / "home",
        sys.executable,
        "-c",
        _ROOT_RANDOM_IMPORT_CONTROL,
        str(candidate),
    )
    assert control.returncode == 0, (
        "fixture invalid: an ordinary interpreter must select the root random module:\n"
        + control.stdout
        + control.stderr
    )
    assert f"RANDOM_ORIGIN={candidate}\n" in control.stdout, control.stdout
    assert not (sys.flags.safe_path or sys.flags.ignore_environment), (
        "fixture invalid: the tracker launcher must inherit ordinary coordinator path flags"
    )
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, (), executor_core.TRACKER_CHILDREN, None)

    _assert_hidden_details(
        str(caught.value), [f"random.py would replace module 'random' ({library})"]
    )
    assert spy.call_count == 1, "the actual tracker child is probed"
    assert set(spy.call_args.args[0]) == set(executor_core.TRACKER_CHILDREN)
    assert _probe_reason(spy) is None, "the real winner is measured, not a failed-probe fallback"


# A worker's loader module outside the project that loads `probe_shared` from one file by its
# location, as a plugin loader does: no finder of `sys.meta_path` is asked for the name.
_EXPLICIT_LOADER = """\
import importlib.util
import sys

_spec = importlib.util.spec_from_file_location("probe_shared", {target!r})
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules["probe_shared"] = _module
_spec.loader.exec_module(_module)
"""
# Imports the loader module with the worker path's order (the root, then the library) and shows
# which file it loaded and that no finder was asked for `probe_shared`.
_EXPLICIT_LOAD_CONTROL = """\
import sys


class Asked:
    names = []

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        cls.names.append(name)
        return None


sys.path[:0] = sys.argv[1:3]
sys.meta_path.insert(0, Asked)
import probe_loader

module = sys.modules["probe_shared"]
assert "probe_shared" not in Asked.names, Asked.names
assert module.__file__ == sys.argv[3], (sys.argv[3], module.__file__)
assert module.__spec__.origin == sys.argv[3], module.__spec__
assert module.VALUE == sys.argv[4], module.VALUE
print("EXPLICIT_ORIGIN=" + module.__spec__.origin)
print("SEARCH_LOCATIONS=" + repr(module.__spec__.submodule_search_locations))
"""
# As six does for its own importer, a plain module file marks its loaded spec as a package's
# while it runs. Its file is still the module's own file.
_SIX_STYLE_SEARCH_LOCATIONS = "__spec__.submodule_search_locations = []\n"


def _helper_explicit_loader_project(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    selected_folder: str,
    project_tail: str = "",
    search_locations: str = "None",
) -> tuple[pathlib.Path, pathlib.Path]:
    """A root `probe_shared.py` and a library one, each holding its folder's name, and a library
    loader module that loads the one in `selected_folder` directly; the root module then runs
    `project_tail`. A plain interpreter shows the loaded file and its spec's search locations
    (`search_locations`, as `repr` gives them) before any check. Returns the root and the
    library folder."""
    library = tmp_path / "library"
    library.mkdir()
    (library / "probe_shared.py").write_text("VALUE = 'library'\n")
    monkeypatch.syspath_prepend(library)
    root = _hidden_project(
        tmp_path, monkeypatch, {"probe_shared.py": "VALUE = 'project'\n" + project_tail}
    )
    selected = tmp_path / selected_folder / "probe_shared.py"
    (library / "probe_loader.py").write_text(_EXPLICIT_LOADER.format(target=str(selected)))
    control = helpers.run_cli(
        root,
        tmp_path / "home",
        sys.executable,
        "-c",
        _EXPLICIT_LOAD_CONTROL,
        str(root),
        str(library),
        str(selected),
        selected_folder,
    )
    assert control.returncode == 0, (
        "fixture invalid: the loader module must load the selected file past every finder:\n"
        + control.stdout
        + control.stderr
    )
    assert f"EXPLICIT_ORIGIN={selected}\n" in control.stdout, control.stdout
    assert f"SEARCH_LOCATIONS={search_locations}\n" in control.stdout, control.stdout
    return root, library


@pytest.mark.parametrize(
    ("project_tail", "search_locations"),
    [
        pytest.param("", "None", id="plain-module"),
        pytest.param(_SIX_STYLE_SEARCH_LOCATIONS, "[]", id="marks-spec-as-package"),
    ],
)
def test_a_worker_loader_that_loads_the_root_module_by_its_file_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    project_tail: str,
    search_locations: str,
) -> None:
    """A worker's loader module loads the root's `probe_shared.py` by its file location, which
    no finder sees. The module keeps the spec its loader used, so the root file is refused, also
    when the module marks its spec as a package's (search locations `[]`, as six does): its file
    is still the root's module file."""
    root, library = _helper_explicit_loader_project(
        tmp_path, monkeypatch, "project", project_tail, search_locations
    )
    shown = os.path.realpath(library / "probe_shared.py")
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(
            root, ("probe_loader",), {"worker": executor_core.CHILD_MODULES["worker"]}, None
        )

    _assert_hidden_details(
        str(caught.value), [f"probe_shared.py would replace module 'probe_shared' ({shown})"]
    )
    assert spy.call_count == 1, "the worker is probed"
    assert _probe_reason(spy) is None, "the loaded file is measured, not a failed-probe fallback"


def test_a_worker_loader_that_loads_the_library_module_by_its_file_runs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """The same loader module loading the library's `probe_shared.py` leaves the root's file
    unused: a module no finder saw is not refused for its name alone."""
    root, _ = _helper_explicit_loader_project(tmp_path, monkeypatch, "library")
    spy = mocker.spy(admission, "_probe_children")

    assert (
        admission.refuse_hidden_dependencies(
            root, ("probe_loader",), {"worker": executor_core.CHILD_MODULES["worker"]}, None
        )
        is None
    )

    assert spy.call_count == 1, "the worker is probed"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_plain_module_alias_with_a_synthetic_dotted_module_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """six.moves comes from six's importer, not a package directory beside its module alias."""
    linked = pathlib.Path(_hidden_description("six"))
    root = _hidden_project(tmp_path, monkeypatch, {})
    _helper_link(root, "six.py", linked)
    main = tmp_path / "driver.py"
    main.write_text("import six.moves\n")
    monkeypatch.setattr(admission, "_main_preparation", lambda: {"init_main_from_path": str(main)})
    spy = mocker.spy(admission, "_probe_children")

    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None

    assert spy.call_count == 1, "the alias is checked rather than ignored"
    assert _probe_reason(spy) is None, "no probe may fail"


def _helper_link_pyyaml_init_as_a_module(root: pathlib.Path) -> None:
    _helper_link(root, "yaml.py", _helper_pyyaml_package() / "__init__.py")


def _helper_package_linking_pyyaml_init(root: pathlib.Path) -> None:
    (root / "yaml").mkdir()
    _helper_link(root / "yaml", "__init__.py", _helper_pyyaml_package() / "__init__.py")


def _helper_link_copy_as_an_extension(root: pathlib.Path) -> None:
    _helper_link(root, _HIDDEN_EXTENSION, _helper_stdlib_copy())


@pytest.mark.parametrize(
    ("entry", "module", "setup"),
    [
        pytest.param(
            "yaml.py", "yaml", _helper_link_pyyaml_init_as_a_module, id="row-P7-module-for-package"
        ),
        pytest.param(
            "yaml/", "yaml", _helper_package_linking_pyyaml_init, id="row-P8-another-folder"
        ),
        pytest.param(
            _HIDDEN_EXTENSION,
            "copy",
            _helper_link_copy_as_an_extension,
            id="row-P11-another-loader",
        ),
    ],
)
def test_a_link_to_another_import_target_is_refused(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    module: str,
    setup: Callable[[pathlib.Path], None],
) -> None:
    """Rows P7, P8 and P11: a link whose file resolves to the library's file but whose spec is
    another import target is refused, as any module that hides the library's is: `yaml.py`, a
    module, linked to PyYAML's `__init__.py`; a `yaml/` package whose `__init__.py` links there
    but whose folder is not PyYAML's, so its submodules are not PyYAML's; `copy` with an
    extension suffix, linked to the standard library's `copy.py`, which the extension loader
    would load."""
    item = f"{entry} would replace module '{module}' ({_hidden_description(module)})"
    root = _hidden_project(tmp_path, monkeypatch, {})
    setup(root)
    _assert_hidden(root, (), [item])


def test_a_link_runs_selected_bytecode_that_imports_a_hidden_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Accepted alias bytecode imports html while the library source does not."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    linked = _helper_copy_module(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    link = _helper_link(root, "copy.py", linked)
    _helper_compile_alias_code(
        link,
        _helper_cache_path(link, monkeypatch),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    spy = mocker.spy(admission, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "the selected cache's import is measured, not a failed probe"


def test_an_alias_with_api_compatible_but_different_bytecode_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Different accepted alias bytecode is allowed when its imports hide no dependency."""
    source = _helper_copy_module(tmp_path, monkeypatch)
    marker = "ALIAS_BYTECODE_MARKER = True\n"
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "copy.py", source)
    _helper_compile_alias_code(
        link, _helper_cache_path(link, monkeypatch), tmp_path / "scratch", marker
    )
    alias = helpers.import_before_recorder(link, monkeypatch)
    assert alias.ALIAS_BYTECODE_MARKER is True, "Python must accept the alias's different bytecode"
    value = [[1]]
    assert alias.copy(value)[0] is value[0]
    copied = alias.deepcopy(value)
    assert copied == value
    assert copied[0] is not value[0]
    spy = mocker.spy(admission, "_probe_children")

    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None

    assert spy.call_count == 1, "the alias's imports are checked"
    assert _probe_reason(spy) is None, "no probe may fail"


def test_a_link_beside_the_bytecode_its_child_wrote_is_allowed_at_the_next_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal alias imports create their cache, and the next check can use that cache."""
    linked = _helper_stdlib_copy()
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "copy.py", linked)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    assert not _helper_cache_path(link, monkeypatch).exists(), "the alias cache starts absent"
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the first run"
    assert _helper_cache_path(link, monkeypatch).is_file()
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the second run reads the bytecode its child wrote"


def test_selected_alias_bytecode_under_a_prefix_imports_a_hidden_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """An alias's initializer cache under a prefix can add an import absent from its source."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    prefix = tmp_path / "pycache"
    linked = _helper_pyyaml_copy(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    init = _helper_link(root, "yaml", linked) / "__init__.py"
    _helper_compile_alias_code(
        init,
        _helper_cache_path(init, monkeypatch, prefix),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    spy = mocker.spy(admission, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "the initializer's cached import is measured"


def test_selected_alias_submodule_bytecode_under_a_prefix_imports_a_hidden_dependency(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """An imported alias submodule's cache can add an import absent from its source."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    prefix = tmp_path / "pycache"
    linked = _helper_pyyaml_copy(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    submodule = _helper_link(root, "yaml", linked) / "loader.py"
    _helper_compile_alias_code(
        submodule,
        _helper_cache_path(submodule, monkeypatch, prefix),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    spy = mocker.spy(admission, "_probe_children")

    _assert_hidden(root, (), [item])

    assert spy.call_count == 1
    assert _probe_reason(spy) is None, "the used submodule's cached import is measured"


def test_a_link_under_a_prefix_is_allowed_at_the_next_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P13: P5's project under `PYTHONPYCACHEPREFIX`, checked twice. Between the checks,
    the first run's children import PyYAML through the link and write its bytecode under the
    prefix at the link's paths, from the same sources, as `py_compile` does here. The second
    check imports the link normally and allows it."""
    prefix = tmp_path / "pycache"
    linked = _helper_pyyaml_package()
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "yaml", linked)
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the first run"
    for source in sorted(link.glob("*.py")):
        py_compile.compile(
            str(source),
            cfile=str(_helper_cache_path(source, monkeypatch, prefix)),
            invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
            doraise=True,
        )
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the second run reads the bytecode its children wrote"


def test_other_code_at_the_cache_path_of_a_submodule_no_child_imports_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P14: P5's project under `PYTHONPYCACHEPREFIX`, linked to a copy of PyYAML that also
    holds `pivot_unused.py`, a submodule that no child imports. At the link's path for that
    submodule lies bytecode that CPython accepts for its file and that holds other code.
    No child imports that submodule, so the link is allowed."""
    prefix = tmp_path / "pycache"
    root = _hidden_project(tmp_path, monkeypatch, {})
    package = _helper_pyyaml_copy(tmp_path, monkeypatch)
    monkeypatch.syspath_prepend(root)
    (package / "pivot_unused.py").write_text("VALUE = 1\n")
    unused = _helper_link(root, "yaml", package) / "pivot_unused.py"
    _helper_compile_other_code(
        unused, _helper_cache_path(unused, monkeypatch, prefix), tmp_path / "scratch"
    )
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None


def test_a_link_to_a_library_compiled_without_debug_ranges_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P15: P5's project with no cache prefix, linked to a copy of PyYAML that
    `python -X no_debug_ranges -m compileall` compiled: the link and the library read the same
    bytecode files, so the link is allowed."""
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    root = _hidden_project(tmp_path, monkeypatch, {})
    package = _helper_pyyaml_copy(tmp_path, monkeypatch)
    monkeypatch.syspath_prepend(root)
    compiled = subprocess.run(
        [sys.executable, "-X", "no_debug_ranges", "-m", "compileall", "-q", str(package)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    _helper_link(root, "yaml", package)
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None


def test_a_link_checked_without_debug_ranges_and_then_with_them_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P16: P6's project, checked once with `PYTHONNODEBUGRANGES=1` and then without it.
    Between the checks, a child of the first run writes the bytecode file beside the link with
    no debug ranges, as `python -m py_compile` does here under that variable. Python can
    reuse that cache under the next check's flags, so the second check allows the link."""
    linked = _helper_stdlib_copy()
    root = _hidden_project(tmp_path, monkeypatch, {})
    link = _helper_link(root, "copy.py", linked)
    monkeypatch.setenv("PYTHONNODEBUGRANGES", "1")
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the first run"
    compiled = subprocess.run(
        [sys.executable, "-m", "py_compile", str(link)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    assert _helper_cache_path(link, monkeypatch).is_file()
    monkeypatch.delenv("PYTHONNODEBUGRANGES")
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the second run reads the bytecode its child wrote"


def test_a_link_to_pyyaml_with_its_extension_module_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row P17: P5's project, where the installed PyYAML holds its extension `yaml._yaml`,
    which `yaml/__init__.py` imports through `yaml.cyaml`. Normal extension loading through
    the package alias is allowed."""
    extension = importlib.util.find_spec("yaml._yaml")
    assert extension is not None, "the installed PyYAML holds its extension"
    assert isinstance(extension.loader, importlib.machinery.ExtensionFileLoader), extension
    assert getattr(importlib.import_module("yaml"), "__with_libyaml__", False), (
        "yaml.cyaml imports the extension"
    )
    linked = _helper_pyyaml_package()
    root = _hidden_project(tmp_path, monkeypatch, {})
    _helper_link(root, "yaml", linked)
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None


def test_a_link_added_between_two_checks_is_judged_with_every_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row P18: the first check of a project with a harmless root colorsys.py probes every
    child; then the root gains `yaml/`, a link to the installed PyYAML package, as between two
    runs of a watch session. The second check probes every child again and allows the link."""
    linked = _helper_pyyaml_package()
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    _helper_link(root, "yaml", linked)
    assert (
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    ), "the link is judged at the second check"
    assert [set(call.args[0]) for call in spy.call_args_list] == [
        set(executor_core.POOL_CHILDREN),
        set(executor_core.POOL_CHILDREN),
    ]


def test_alias_bytecode_added_after_a_check_imports_a_hidden_dependency_at_the_next_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A later check measures the new dependency imported by a newly selected alias cache."""
    item = f"html.py would replace module 'html' ({_hidden_description('html')})"
    linked = _helper_copy_module(tmp_path, monkeypatch)
    root = _hidden_project(tmp_path, monkeypatch, {"html.py": ""})
    link = _helper_link(root, "copy.py", linked)
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    _helper_compile_alias_code(
        link,
        _helper_cache_path(link, monkeypatch),
        tmp_path / "scratch",
        _CACHED_HTML_IMPORT,
    )
    _assert_hidden(root, (), [item])
    assert [set(call.args[0]) for call in spy.call_args_list] == [
        set(executor_core.POOL_CHILDREN),
        set(executor_core.POOL_CHILDREN),
    ]
    assert _probe_reason(spy) is None, "the later check measures the selected cache's import"


async def _hidden_engine(_ready: object) -> None:
    raise AssertionError("the engine must not run")


def test_tui_refuses_before_it_starts_resource_trackers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 28: a cwd random.py names the hidden dependency before resource trackers start."""
    item = f"random.py would replace module 'random' ({_hidden_description('random')})"
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""})
    monkeypatch.setattr(discovery, "import_session_root", lambda: root)
    trackers = mocker.patch.object(
        executor_core,
        "start_resource_trackers",
        autospec=True,
        side_effect=AssertionError("trackers started before refusal"),
    )
    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        _run_common.run_tui_with_engine(object(), _hidden_engine, root / "agent.sock")
    _assert_hidden_details(str(caught.value), [item])
    trackers.assert_not_called()


def test_tui_checks_only_tracker_imports_before_an_up_to_date_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 29: yaml/ passes the TUI's tracker-only check and reaches tracker startup."""
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": ""})
    monkeypatch.setattr(discovery, "import_session_root", lambda: root)
    trackers = mocker.patch.object(
        executor_core,
        "start_resource_trackers",
        autospec=True,
        side_effect=RuntimeError("tracker startup reached"),
    )
    with pytest.raises(RuntimeError, match="^tracker startup reached$"):
        _run_common.run_tui_with_engine(object(), _hidden_engine, root / "agent.sock")
    trackers.assert_called_once_with()


def test_without_an_import_session_the_cwd_is_checked_on_its_own_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 30: cwd random is refused; cwd yaml is allowed when cwd is absent from worker_path."""
    origin = _hidden_description("random")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(
        sys, "path", [entry for entry in sys.path if entry and os.path.realpath(entry) != str(cwd)]
    )
    candidate = cwd / "random.py"
    candidate.write_text("")
    _assert_hidden(None, (), [f"{candidate} would replace module 'random' ({origin})"])
    candidate.unlink()
    (cwd / "yaml").mkdir()
    (cwd / "yaml/__init__.py").write_text("")
    assert admission.refuse_hidden_dependencies(None, (), executor_core.POOL_CHILDREN, None) is None


@pytest.mark.parametrize(
    ("program", "reason_text"),
    [
        pytest.param(
            (
                "import sys; sys.stdin.read(); "
                "print('probe deliberate failure', file=sys.stderr); sys.exit(1)"
            ),
            "probe deliberate failure",
            id="exit",
        ),
        pytest.param("import sys, time; sys.stdin.read(); time.sleep(60)", None, id="timeout"),
        pytest.param(
            "import os, sys; sys.stdin.read(); os.write(int(sys.argv[1]), b'malformed report')",
            "report",
            id="unreadable",
        ),
    ],
)
def test_a_failed_child_probe_refuses_every_suspect(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    program: str,
    reason_text: str | None,
) -> None:
    """Row 31: exit, timeout and a malformed report refuse every suspect, not just child imports;
    a probe Pivot ended at its timeout is named by that, without the program it ran."""
    items = [
        f"{shown} would replace module '{name}' ({_hidden_description(name)})"
        for shown, name in (("html/", "html"), ("yaml/", "yaml"))
    ]
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": "", "html/__init__.py": ""})
    monkeypatch.setattr(admission, "_CHILD_PROBE_PROGRAM", program)
    monkeypatch.setattr(view_finder, "CHILD_TIMEOUT_S", 1)
    spy = mocker.spy(admission, "_probe_children")
    started = time.monotonic()
    for _ in range(2):
        with pytest.raises(exceptions.HiddenDependencyError) as caught:
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
        result = cast("tuple[dict[str, object], str | None]", spy.spy_return)
        assert result[0] == {}
        reason = result[1]
        assert reason is not None and reason.strip()
        if reason_text is not None:
            assert reason_text in reason, reason
        else:
            assert any(
                word in reason.lower()
                for word in ("timeout", "timed out", "deadline", "time limit")
            ), reason
            assert program not in reason, reason
        _assert_hidden_details(str(caught.value), items, reason)
    assert spy.call_count == 2, "a failed probe must not be cached"
    assert time.monotonic() - started < 15, "the one-second probe deadline was not enforced"


@final
class _ReusedPosix:
    """`importlib.util.module_from_spec`, except that a spec of the built-in `posix` module gets
    back the instance `sys.modules` already holds: no new instance starts, so nothing reads the
    C environment again."""

    def __init__(self) -> None:
        self._module_from_spec = importlib.util.module_from_spec

    def __call__(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        if spec.name == "posix":
            return sys.modules["posix"]
        return self._module_from_spec(spec)


def test_a_failed_read_of_the_c_environment_refuses_every_suspect(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 39: the manager's and the trackers' checks read the C environment through a new
    instance of the built-in `posix` module. Here that read fails: `module_from_spec` gives back
    the instance `sys.modules` holds, whose mapping is no new read. The check refuses every
    suspect, row 1's `yaml/` and the harmless colorsys.py alike, names the failed read, and
    shows no value of the environment."""
    items = [
        f"{shown} would replace module '{name}' ({_hidden_description(name)})"
        for shown, name in (("colorsys.py", "colorsys"), ("yaml/", "yaml"))
    ]
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": "", "colorsys.py": ""})
    sentinel = "native-environment-sentinel"
    monkeypatch.setenv("PIVOT_NATIVE_ENV_SENTINEL", sentinel)
    monkeypatch.setattr(importlib.util, "module_from_spec", _ReusedPosix())
    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
    message = str(caught.value)
    assert message.count(" would replace module ") == len(items), message
    assert [message.count(item) for item in items] == [1] * len(items), message
    assert message.count("Rename each of these files or folders.") == 1, message
    assert "child process" in message.lower(), message
    assert "could not" in message.lower(), message
    assert "environment" in message.lower(), "the error names the failed read of the environment"
    assert sentinel not in message, "the error shows no value of the environment"


_PIVOT_PYPROJECT = pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_the_c_environment_reader_is_pinned_to_the_python_pivot_supports() -> None:
    """Row 40: the reader of the C environment relies on CPython 3.13's built-in `posix` module.
    `requires-python` in Pivot's own `pyproject.toml` must admit Python 3.13 and no other
    Python, so the reader is ported before Pivot supports another version."""
    requirement = tomllib.loads(_PIVOT_PYPROJECT.read_text("utf-8"))["project"]["requires-python"]
    supported = specifiers.SpecifierSet(requirement)
    candidates = [
        version.Version(f"{major}.{minor}.{micro}{suffix}")
        for major in (2, 3, 4)
        for minor in range(40)
        for micro in (0, 1, 99)
        for suffix in ("", "a1", "rc1")
    ]
    # Pre-releases count: a requirement that admits 3.14's betas already admits another Python.
    admitted = [
        candidate for candidate in candidates if supported.contains(candidate, prereleases=True)
    ]
    assert any(candidate.release[:2] == (3, 13) for candidate in admitted), (
        f"requires-python {requirement!r} admits no Python 3.13"
    )
    others = sorted({str(candidate) for candidate in admitted if candidate.release[:2] != (3, 13)})
    assert others == [], f"requires-python {requirement!r} admits Pythons other than 3.13"


_UNGUARDED_PIVOT = """\
import os
import pathlib
import sys
import unittest.mock
from pivot import exceptions
from pivot.executor import admission, core

root = pathlib.Path(ROOT)
markers = pathlib.Path(MARKERS)
original = admission._probe_children

def record(*args, **kwargs):
    (markers / str(os.getpid())).write_text("probe")
    if len(list(markers.iterdir())) > 1:
        raise AssertionError("a second set of probes started while bootstrapping")
    result = original(*args, **kwargs)
    (root.parent / "probe-reason").write_text(result[1] or "")
    return result

with unittest.mock.patch.object(admission, "_probe_children", side_effect=record):
    try:
        admission.refuse_hidden_dependencies(root, (), core.POOL_CHILDREN, None)
    except RuntimeError as error:
        (root.parent / "bootstrapping").write_text(str(error))
        raise
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
"""


def test_an_unguarded_program_starts_only_one_set_of_probes(
    tmp_path: pathlib.Path,
) -> None:
    """Row 32: manager main replay fails at _inheriting before it starts a second probe set."""
    root = tmp_path / "project"
    (root / "yaml").mkdir(parents=True)
    (root / "yaml/__init__.py").write_text("")
    markers = tmp_path / "markers"
    markers.mkdir()
    script = tmp_path / "unguarded.py"
    script.write_text(f"ROOT = {str(root)!r}\nMARKERS = {str(markers)!r}\n" + _UNGUARDED_PIVOT)
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=root,
        env=helpers.cli_env(tmp_path / "home"),
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    item = f"yaml/ would replace module 'yaml' ({_hidden_description('yaml')})"
    reason = (tmp_path / "probe-reason").read_text()
    assert "exit 1" in reason, reason
    _assert_hidden_details(proc.stderr, [item], reason)
    assert len(list(markers.iterdir())) == 1, sorted(markers.iterdir())
    bootstrapping = (tmp_path / "bootstrapping").read_text()
    assert "bootstrapping" in bootstrapping
    assert "if __name__ == '__main__':" in bootstrapping


def test_a_bootstrapping_process_starts_no_tracker_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 32, for the TUI's tracker-only check: a process that is still bootstrapping, as a
    spawned child replaying its parent's main, refuses before it lists a folder or starts a
    probe. Pivot's own guard decides here: the trackers' probe asks `multiprocessing.spawn` for
    nothing, so no guard of `multiprocessing`'s can raise in its place."""
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        multiprocessing.process.current_process(), "_inheriting", True, raising=False
    )
    scandir = mocker.spy(os, "scandir")
    probe = mocker.spy(admission, "_probe_children")
    with pytest.raises(RuntimeError) as caught:
        admission.refuse_hidden_dependencies(root, (), executor_core.TRACKER_CHILDREN, None)
    assert "bootstrapping" in str(caught.value)
    assert "if __name__ == '__main__':" in str(caught.value)
    scandir.assert_not_called()
    probe.assert_not_called()


_TRACKER_CHECK = """\
import os
import pathlib
import sys
from pivot import exceptions
from pivot.executor import admission, core

root = pathlib.Path(sys.argv[1])
# As discovery puts the project on the coordinator's path; the trackers start without it.
sys.path.insert(0, str(root))
# Variables set here, after Pivot's imports, reach only the children this process starts.
for assignment in sys.argv[2:]:
    name, _, value = assignment.partition("=")
    os.environ[name] = value
try:
    admission.refuse_hidden_dependencies(root, (), core.TRACKER_CHILDREN, None)
except exceptions.HiddenDependencyError as error:
    print(str(error), file=sys.stderr)
    sys.exit(1)
core.start_resource_trackers()
print("TRACKERS_STARTED")
"""


def _helper_assert_tracker_check(proc: subprocess.CompletedProcess[str], refused: bool) -> None:
    """`_TRACKER_CHECK` refused the root's random.py by the trackers' measured imports, with no
    failed probe, or passed and the trackers started."""
    if refused:
        assert proc.returncode == 1, proc.stdout + proc.stderr
        item = f"random.py would replace module 'random' ({_hidden_description('random')})"
        _assert_hidden_details(proc.stderr, [item])
        assert "TRACKERS_STARTED" not in proc.stdout
    else:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "TRACKERS_STARTED" in proc.stdout, proc.stdout + proc.stderr
        assert "Traceback" not in proc.stderr, proc.stderr


@pytest.mark.parametrize(
    ("flags", "refused"),
    [
        pytest.param((), True, id="no-flag"),
        pytest.param(("-P",), False, id="safe-path"),
        pytest.param(("-I",), False, id="isolated"),
    ],
)
def test_the_trackers_start_path_follows_the_coordinators_path_flags(
    tmp_path: pathlib.Path, flags: tuple[str, ...], refused: bool
) -> None:
    """Multiprocessing's and loky's tracker launchers pass `-P` and `-I` on, so the
    trackers start without the working directory on their path and import no cwd random.py:
    they start. With neither flag the same check refuses random.py. The check is a script
    outside the project, so the coordinator itself imports no random.py with either."""
    proc = _helper_run_flagged_check(tmp_path, _TRACKER_CHECK, flags, "random.py")
    _helper_assert_tracker_check(proc, refused)


@pytest.mark.parametrize(
    ("flags", "assignment", "refused"),
    [
        pytest.param(("-P",), "PYTHONPATH=:", True, id="safe-path-empty-pythonpath-entries"),
        pytest.param(("-P",), "PYTHONPATH=", False, id="safe-path-empty-pythonpath"),
        pytest.param((), "PYTHONSAFEPATH=1", False, id="late-pythonsafepath"),
    ],
)
def test_the_trackers_start_path_follows_the_environment_they_inherit(
    tmp_path: pathlib.Path, flags: tuple[str, ...], assignment: str, refused: bool
) -> None:
    """The coordinator sets one variable after Pivot's imports, so only the trackers it
    starts read it at their start. Under `-P`, `PYTHONPATH=:` puts the working directory back
    on their start path, as CPython reads an empty entry, and the check refuses a cwd random.py
    by the trackers' measured imports; a wholly empty `PYTHONPATH` adds no folder, and they
    start. `PYTHONSAFEPATH=1` with no `-P` keeps the working directory off their start path,
    though the coordinator's own flags say nothing of it, and they start."""
    proc = _helper_run_flagged_check(
        tmp_path, _TRACKER_CHECK, flags, "random.py", args=(assignment,)
    )
    _helper_assert_tracker_check(proc, refused)


# Prepended to `_TRACKER_CHECK`: sets `PYTHONSAFEPATH=1` only in the process's C environment,
# which `os.environ` never shows but each child it starts inherits.
_C_SAFE_PATH = """\
import os

os.putenv("PYTHONSAFEPATH", "1")
"""


def test_the_trackers_start_path_follows_the_c_environment_they_inherit(
    tmp_path: pathlib.Path,
) -> None:
    """The coordinator starts outside safe-path mode, then sets `PYTHONSAFEPATH=1`
    with `os.putenv` alone. The trackers inherit it and start without the working directory on
    their path, so they import no cwd random.py: the check passes and they start."""
    proc = _helper_run_flagged_check(tmp_path, _C_SAFE_PATH + _TRACKER_CHECK, (), "random.py")
    _helper_assert_tracker_check(proc, False)


# Guarded: the manager's probe replays this script as its main.
_POOL_CHECK = """\
import pathlib
import sys
from pivot import exceptions
from pivot.executor import admission, core

if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    sys.path.insert(0, str(root))
    try:
        admission.refuse_hidden_dependencies(root, (), core.POOL_CHILDREN, None)
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print("POOL_CHECK_PASSED")
"""


def test_a_workers_start_path_keeps_the_working_directory_under_safe_path(
    tmp_path: pathlib.Path,
) -> None:
    """Loky's worker launcher passes no interpreter flags, so under a `-P`
    coordinator a worker still starts with the working directory first and imports a cwd
    argparse.py at its start. The pool's check refuses it, though the trackers' check passes a
    cwd random.py under the same flag."""
    proc = _helper_run_flagged_check(tmp_path, _POOL_CHECK, ("-P",), "argparse.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    item = f"argparse.py would replace module 'argparse' ({_hidden_description('argparse')})"
    _assert_hidden_details(proc.stderr, [item])
    assert "POOL_CHECK_PASSED" not in proc.stdout


# `_POOL_CHECK` for the worker alone, so no other child's imports decide the refusal.
_WORKER_CHECK = """\
import pathlib
import sys
from pivot import exceptions
from pivot.executor import admission, core

if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    sys.path.insert(0, str(root))
    try:
        admission.refuse_hidden_dependencies(
            root, (), {"worker": core.CHILD_MODULES["worker"]}, None
        )
    except exceptions.HiddenDependencyError as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
    print("POOL_CHECK_PASSED")
"""


def test_a_workers_start_path_ignores_the_c_environment(tmp_path: pathlib.Path) -> None:
    """Loky starts each worker with a mapping built from `os.environ`, not the
    process's C environment, so `PYTHONSAFEPATH=1` set with `os.putenv` alone does not reach a
    worker: it still starts with the working directory first and imports a cwd argparse.py at
    its start. The worker's own check refuses it, though the manager and the trackers inherit
    the C environment."""
    proc = _helper_run_flagged_check(tmp_path, _C_SAFE_PATH + _WORKER_CHECK, (), "argparse.py")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    item = f"argparse.py would replace module 'argparse' ({_hidden_description('argparse')})"
    _assert_hidden_details(proc.stderr, [item])
    assert "POOL_CHECK_PASSED" not in proc.stdout


# Prepended to `_POOL_CHECK`, at module level: the manager's run of the script runs it too.
_SAFE_PATH_MAIN = """\
import sys

if sys.flags.safe_path:
    import html

    html.escape
"""


def test_the_managers_run_of_main_sees_the_managers_own_flags(tmp_path: pathlib.Path) -> None:
    """With no coordinator flags, multiprocessing's launcher starts the manager without
    `-P`, so its run of this main skips the `html` import, and the root's html.py hides nothing
    a child imports: the pool's check passes. A probe that ran main in safe-path mode would
    measure the `html` import and refuse html.py."""
    proc = _helper_run_flagged_check(tmp_path, _SAFE_PATH_MAIN + _POOL_CHECK, (), "html.py")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "POOL_CHECK_PASSED" in proc.stdout, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr


def _helper_run_flagged_check(
    tmp_path: pathlib.Path,
    program: str,
    flags: tuple[str, ...],
    entry: str,
    args: Sequence[str] = (),
) -> subprocess.CompletedProcess[str]:
    """Run `program` with the coordinator's `flags`, as a script outside a project whose root,
    also the working directory, holds `entry`, given the root and then `args`. Outside it, the
    coordinator itself imports no project module whichever flags it has."""
    root = tmp_path / "project"
    root.mkdir()
    (root / entry).write_text("VALUE = 1\n")
    script = tmp_path / "driver" / "check.py"
    script.parent.mkdir()
    script.write_text(program)
    return subprocess.run(
        [sys.executable, *flags, str(script), str(root), *args],
        cwd=root,
        env=helpers.cli_env(tmp_path / "home", PYTHONPATH=None, PYTHONSAFEPATH=None),
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
    )


@pytest.mark.parametrize("kind", ["gone", "unreadable", "file"])
def test_an_unlistable_folder_gives_no_candidate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    kind: str,
) -> None:
    """Row 33: missing, permission-denied and non-directory roots give no candidate or probe."""
    root = tmp_path / "unlistable"
    match kind:
        case "gone":
            root.mkdir()
            root.rmdir()
        case "file":
            root.write_text("")
        case "unreadable":
            root.mkdir()
            (root / "random.py").write_text("")
            root.chmod(0)
            # Root can list mode-000 folders; force the same filesystem error on that account.
            mocker.patch.object(
                os, "scandir", autospec=True, side_effect=PermissionError(str(root))
            )
        case _:
            raise AssertionError(kind)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.syspath_prepend(root)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    spy = mocker.spy(admission, "_probe_children")
    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None
    spy.assert_not_called()


@pytest.mark.parametrize(
    ("entry_name", "target"),
    [
        pytest.param("copy.py", "copy.py", id="file-symlink-loop"),
        pytest.param("yaml", "yaml", id="dir-symlink-loop"),
        pytest.param("copy.py", "missing.py", id="dangling-file-symlink"),
    ],
)
def test_broken_symlink_entries_do_not_erase_valid_candidates(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_name: str,
    target: str,
) -> None:
    """Symlink loops and dangling links must not hide or abort refusal of a valid sibling."""
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""})
    (root / entry_name).symlink_to(target)
    _assert_hidden(
        root,
        tuple(loaders.Text.imports_on_save),
        [f"random.py would replace module 'random' ({_hidden_description('random')})"],
    )


def test_each_pool_start_probes_every_child(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 34: two checks of html and colorsys start one probe of each child for each check."""
    root = _hidden_project(tmp_path, monkeypatch, {"html/__init__.py": "", "colorsys.py": ""})
    spy = mocker.spy(admission, "_probe_children")
    for _ in range(2):
        assert (
            admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)
            is None
        )
    assert [set(call.args[0]) for call in spy.call_args_list] == [
        set(executor_core.POOL_CHILDREN),
        set(executor_core.POOL_CHILDREN),
    ]


def test_pool_cleanup_does_not_refuse_a_project_again(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """Row 35: cleanup still replaces the executor after a refusal without checking again."""
    item = f"yaml/ would replace module 'yaml' ({_hidden_description('yaml')})"
    root = _hidden_project(tmp_path, monkeypatch, {"yaml/__init__.py": ""})
    _assert_hidden(root, (), [item])
    refuse = mocker.spy(admission, "refuse_hidden_dependencies")
    fresh = mocker.patch.object(executor_core, "create_fresh_executor", autospec=True)
    executor_core._cleanup_worker_pool()
    fresh.assert_called_once_with(1, idle_timeout_s=None)
    refuse.assert_not_called()


def _restored_in_view(path: pathlib.Path) -> lock.ForeseenStores:
    """A prediction's stores, whose view holds a restore of the run that writes a file at
    ``path``, which the disk lacks."""
    view = workspace.Foreseen.empty()
    view.restore(
        path,
        restore_record.Restored(
            pivot_types.FileHash(hash="0123456789abcdef", isexec=False), None, size=1
        ),
    )
    return lock.ForeseenStores(cache.Published(None), view)


@pytest.mark.parametrize(
    ("restored", "cwd"),
    [
        pytest.param("random.py", ".", id="project-root"),
        pytest.param("sub/random.py", "sub", id="working-directory"),
    ],
)
def test_a_module_the_view_restores_is_refused_as_the_disk_would_be(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: str, cwd: str
) -> None:
    """A random.py that a restore the view records leaves in the project folder or the working
    directory, absent from the disk, hides random from each child that would find it there, as
    the same file on the disk does (rows 14 and 15); on the disk itself there is no file."""
    root = _hidden_project(tmp_path, monkeypatch, {}, cwd)
    modules = tuple(loaders.Text.imports_on_save)
    foresee = _restored_in_view(root.resolve() / restored)
    assert (
        admission.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN, None)
        is None
    )

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN, foresee)

    _assert_hidden_details(
        str(caught.value),
        [f"{restored} would replace module 'random' ({_hidden_description('random')})"],
    )
    assert not os.path.lexists(root / restored)


def test_a_module_the_view_restores_beyond_the_worker_path_is_allowed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A csv.py that a restore the view records leaves in the working directory is a suspect
    the probes measure, but only a worker imports csv, on a path without that directory, so it
    hides nothing there, as the same file on the disk does (row 16)."""
    root = _hidden_project(tmp_path, monkeypatch, {}, "sub")
    spy = mocker.spy(admission, "_probe_children")

    assert (
        admission.refuse_hidden_dependencies(
            root,
            tuple(loaders.Text.imports_on_save),
            executor_core.POOL_CHILDREN,
            _restored_in_view(root.resolve() / "sub" / "csv.py"),
        )
        is None
    )
    assert spy.call_count == 1, "the restored csv.py is a suspect"


def test_a_module_the_view_removes_is_neither_refused_nor_imported(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A random.py that a removal the view records deletes is no suspect, and no probe imports
    it from the disk, where it would end the interpreter: copy.py is refused alone, with no
    failed probe. On the disk both are refused."""
    root = _hidden_project(
        tmp_path, monkeypatch, {"random.py": "raise SystemExit(3)\n", "copy.py": ""}
    )
    modules = tuple(loaders.Text.imports_on_save)
    items = {
        name: f"{name}.py would replace module '{name}' ({_hidden_description(name)})"
        for name in ("copy", "random")
    }
    _assert_hidden(root, modules, [items["copy"], items["random"]])

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(
            root,
            modules,
            executor_core.POOL_CHILDREN,
            _removed_in_view(root.resolve() / "random.py"),
        )

    _assert_hidden_details(str(caught.value), [items["copy"]])


def _removed_in_view(path: pathlib.Path) -> lock.ForeseenStores:
    """A prediction's stores, whose view holds a removal of the run that deletes ``path``."""
    view = workspace.Foreseen.empty()
    view.remove([path])
    return lock.ForeseenStores(cache.Published(None), view)


def _directory_restored_in_view(path: pathlib.Path) -> lock.ForeseenStores:
    """A prediction's stores, whose view holds a restore of the run that writes a directory at
    ``path``, in place of the one standing there."""
    files = [
        pivot_types.DirManifestEntry(
            relpath="data.txt", hash="aaaaaaaaaaaaaaaa", size=1, isexec=False
        )
    ]
    view = workspace.Foreseen.empty()
    view.restore(
        path,
        restore_record.Restored(
            pivot_types.DirHash(hash="fedcba9876543210", size=1, nfiles=1),
            listing.DirListing(files=files, empty_dirs=[]),
        ),
    )
    return lock.ForeseenStores(cache.Published(None), view)


@pytest.mark.parametrize(
    "written",
    [
        pytest.param(_removed_in_view, id="removed"),
        pytest.param(_directory_restored_in_view, id="restored"),
    ],
)
def test_a_working_directory_the_view_deletes_fails_as_the_runs_getcwd_does(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    written: Callable[[pathlib.Path], lock.ForeseenStores],
) -> None:
    """Where the view removes the working directory, or restores a directory in its place, the
    run's writes delete the directory its process works in, so the run's check fails as
    `os.getcwd()` fails there; the check through the view fails the same way."""
    root = _hidden_project(tmp_path, monkeypatch, {}, "sub")
    with pytest.raises(FileNotFoundError) as foreseen:
        admission.refuse_hidden_dependencies(
            root, (), executor_core.POOL_CHILDREN, written(root.resolve() / "sub")
        )
    (root / "sub").rmdir()

    with pytest.raises(FileNotFoundError) as ran:
        admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None)

    assert (foreseen.value.errno, foreseen.value.strerror, foreseen.value.filename) == (
        ran.value.errno,
        ran.value.strerror,
        ran.value.filename,
    )


def test_a_search_path_entry_resolves_as_the_run_finds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A worker's search path entry leaves the probes' clean path only where it resolves to the
    project folder or the working directory as the run finds it: a link to the project folder
    that the view removes stays on it, as it does once the run removed the link."""
    root = _hidden_project(tmp_path, monkeypatch, {"random.py": ""})
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    monkeypatch.syspath_prepend(str(alias))
    probe = mocker.patch.object(admission, "_probe_children", return_value=({}, None))
    assert (
        admission.refuse_hidden_dependencies(
            root, (), executor_core.POOL_CHILDREN, _removed_in_view(alias)
        )
        is None
    )
    alias.unlink()

    assert admission.refuse_hidden_dependencies(root, (), executor_core.POOL_CHILDREN, None) is None

    foreseen, ran = (call.args[1] for call in probe.call_args_list)
    assert str(alias) in ran
    assert foreseen == ran


def test_an_extension_module_setuptools_maps_runs_from_a_private_copy(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """A worker's loader module imports ``_xxhash``, which setuptools' editable finder alone
    maps, in this process and in each probe interpreter, to a directory outside the project
    where a restore the view records leaves an extension module: a copy of xxhash's own, under
    its own name, which no entry of a worker's path holds. The probe loads it from a private
    copy outside the project and the cache, removed once the probes end, its module's file
    being the restored path, so copy.py is refused alone, with no failed probe. On the disk
    there is no file: the import fails, and so does the probe."""
    root = _hidden_project(tmp_path, monkeypatch, {"copy.py": ""})
    found = importlib.util.find_spec("xxhash._xxhash")
    assert found is not None and found.origin is not None
    extension = pathlib.Path(found.origin)
    restored = tmp_path / "mapped" / extension.name
    mapping = {"_xxhash": str(restored.parent / "_xxhash")}
    editable_finders.install_setuptools(monkeypatch, "ext", mapping)
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        editable_finders.setuptools_site(tmp_path / "site-packages", "ext", mapping)
    )
    monkeypatch.setenv("PYTHONPATH", str(startup))
    library = tmp_path / "library"
    library.mkdir()
    (library / "ext_user.py").write_text(
        f"import _xxhash\nif _xxhash.__file__ != {str(restored)!r}:\n    raise SystemExit(5)\n"
    )
    monkeypatch.syspath_prepend(str(library))
    files = tmp_path / "cache" / "files"
    key = "0123456789abcdef"
    held = cache.get_cache_path(files, key)
    held.parent.mkdir(parents=True)
    shutil.copyfile(extension, held)
    view = workspace.Foreseen.empty()
    view.restore(
        restored,
        restore_record.Restored(
            pivot_types.FileHash(hash=key, isexec=False), None, size=held.stat().st_size
        ),
    )
    modules = (*loaders.Text.imports_on_save, "ext_user")
    item = f"copy.py would replace module 'copy' ({_hidden_description('copy')})"
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(
            root,
            modules,
            executor_core.POOL_CHILDREN,
            lock.ForeseenStores(cache.Published(files), view),
        )

    assert _probe_reason(spy) is None, _probe_reason(spy)
    _assert_hidden_details(str(caught.value), [item])
    context = cast("admission._ProbeContext", spy.call_args.args[4])
    copy = restored_records.RecordsBackend(context.changes.records, path_walk).extension(
        str(restored)
    )
    assert copy is not None and not os.path.lexists(copy)
    if hasattr(os, "memfd_create"):
        assert copy.startswith("/proc/self/fd/")
    else:
        assert not pathlib.Path(copy).is_relative_to(tmp_path)

    with pytest.raises(exceptions.HiddenDependencyError) as on_disk:
        admission.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN, None)

    reason = _probe_reason(spy)
    assert reason is not None and "_xxhash" in reason, reason
    _assert_hidden_details(str(on_disk.value), [item], reason)
    assert not os.path.lexists(restored)


def test_an_extension_module_setuptools_maps_to_a_link_a_restore_makes_loads_from_its_object(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture"
) -> None:
    """As the private copy's case, with the restore checking the extension module out as a
    symlink to its object, which the cache holds: the probe loads it from that object, its
    module's file being the restored path, so copy.py is refused alone, with no failed probe, as
    the run refuses it once the restore wrote the link."""
    root = _hidden_project(tmp_path, monkeypatch, {"copy.py": ""})
    found = importlib.util.find_spec("xxhash._xxhash")
    assert found is not None and found.origin is not None
    extension = pathlib.Path(found.origin)
    restored = tmp_path / "mapped" / extension.name
    mapping = {"_xxhash": str(restored.parent / "_xxhash")}
    editable_finders.install_setuptools(monkeypatch, "ext", mapping)
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        editable_finders.setuptools_site(tmp_path / "site-packages", "ext", mapping)
    )
    monkeypatch.setenv("PYTHONPATH", str(startup))
    library = tmp_path / "library"
    library.mkdir()
    (library / "ext_user.py").write_text(
        f"import _xxhash\nif _xxhash.__file__ != {str(restored)!r}:\n    raise SystemExit(5)\n"
    )
    monkeypatch.syspath_prepend(str(library))
    files = tmp_path / "cache" / "files"
    key = "0123456789abcdef"
    held = cache.get_cache_path(files, key)
    held.parent.mkdir(parents=True)
    shutil.copyfile(extension, held)
    view = workspace.Foreseen.empty()
    view.restore(
        restored,
        restore_record.Restored(
            pivot_types.FileHash(hash=key, isexec=False),
            None,
            size=held.stat().st_size,
            checkouts={"": restore_record.Checkout(config.CheckoutMode.SYMLINK, held)},
        ),
    )
    modules = (*loaders.Text.imports_on_save, "ext_user")
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as predicted:
        admission.refuse_hidden_dependencies(
            root,
            modules,
            executor_core.POOL_CHILDREN,
            lock.ForeseenStores(cache.Published(files), view),
        )
    assert _probe_reason(spy) is None, _probe_reason(spy)
    restored.parent.mkdir()
    restored.symlink_to(held)
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, modules, executor_core.POOL_CHILDREN, None)

    assert _probe_reason(spy) is None, _probe_reason(spy)
    _assert_hidden_details(
        str(ran.value), [f"copy.py would replace module 'copy' ({_hidden_description('copy')})"]
    )
    assert str(predicted.value) == str(ran.value)


def _restore_probe_source(
    foresee: lock.ForeseenStores, path: pathlib.Path, source: str, key: str
) -> None:
    assert foresee.published.cache_dir is not None
    held = cache.get_cache_path(foresee.published.cache_dir, key)
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_text(source)
    foresee.view.restore(
        path,
        restore_record.Restored(
            pivot_types.FileHash(hash=key, isexec=False), None, size=held.stat().st_size
        ),
    )


_ONLY_LOADER_CHILD = {
    "worker": admission.ChildModules(
        start=(), other=(), environment=admission.ChildEnvironment.PYTHON, loaders=True
    )
}


@pytest.mark.parametrize("written", ["restored", "kept"])
def test_a_project_module_an_editables_finder_maps_to_itself_is_an_alias_once_restored(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    """`mod.py`, a top-level file of the project, is also the file the `editables` finder (a
    hatchling editable install) maps `mod` to, so a child's clean lookup finds that same file: an
    alias, which hides nothing, and a worker's loader module that imports `mod` is no refusal.
    Where a restore the view records writes `mod.py`, the run's worker loads it with the loader
    Python's finder gives the file once the restore wrote it, as it does where the file was on
    the disk already (`kept`), and the prediction allows the pool as the run does."""
    root = _hidden_project(tmp_path, monkeypatch, {})
    module = root / "mod.py"
    editable_finders.install_editables(monkeypatch, "mapped", {"mod": str(module)})
    library = tmp_path / "library"
    library.mkdir()
    (library / "mod_user.py").write_text("import mod\n")
    monkeypatch.syspath_prepend(str(library))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    if written == "restored":
        _restore_probe_source(stores, module, "VALUE = 1\n", "1234567890abcdef")
    else:
        module.write_text("VALUE = 1\n")

    predicted = admission.refuse_hidden_dependencies(
        root, ("mod_user",), _ONLY_LOADER_CHILD, stores
    )
    module.write_text("VALUE = 1\n")
    ran = admission.refuse_hidden_dependencies(root, ("mod_user",), _ONLY_LOADER_CHILD, None)

    assert (predicted, ran) == (None, None)


class _OwnSourceLoader(importlib.machinery.SourceFileLoader):
    """The `.py` loader of a path hook of a program's own, as `beartype.claw` installs one."""


@pytest.mark.parametrize("written", ["restored", "kept"])
def test_a_project_module_a_hook_of_its_own_loads_is_no_alias_of_the_one_editables_maps(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    """As the alias's case, with a path hook of the program's own first in `sys.path_hooks`, whose
    `.py` loader is a `SourceFileLoader` subclass: the project folder's `mod.py` loads under that
    loader and the `editables` finder's under Python's own, so the folder's module is no alias
    but a candidate, which the run's probe sees a worker's import load and refuses. Where a
    restore the view records writes `mod.py`, the prediction keeps the loader the hook makes for
    it and refuses as the run does."""
    root = _hidden_project(tmp_path, monkeypatch, {})
    module = root / "mod.py"
    editable_finders.install_editables(monkeypatch, "mapped", {"mod": str(module)})
    hook = importlib.machinery.FileFinder.path_hook((_OwnSourceLoader, [".py"]))
    monkeypatch.setattr(sys, "path_hooks", [hook, *sys.path_hooks])
    monkeypatch.setattr(sys, "path_importer_cache", {})
    library = tmp_path / "library"
    library.mkdir()
    (library / "mod_user.py").write_text("import mod\n")
    monkeypatch.syspath_prepend(str(library))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    if written == "restored":
        _restore_probe_source(stores, module, "VALUE = 1\n", "1234567890abcdef")
    else:
        module.write_text("VALUE = 1\n")

    with pytest.raises(exceptions.HiddenDependencyError) as predicted:
        admission.refuse_hidden_dependencies(root, ("mod_user",), _ONLY_LOADER_CHILD, stores)
    module.write_text("VALUE = 1\n")
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, ("mod_user",), _ONLY_LOADER_CHILD, None)

    assert "mod.py would replace module 'mod'" in str(ran.value), str(ran.value)
    assert str(predicted.value) == str(ran.value)


@pytest.mark.parametrize(
    ("restored", "refused"),
    [
        pytest.param("startmod.py", False, id="the-restore-changes-startups-import"),
        pytest.param("other.py", True, id="the-restore-touches-no-startup-import"),
    ],
)
def test_a_probe_childs_startup_imports_what_the_runs_earlier_writes_leave(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, restored: str, refused: bool
) -> None:
    """A `.pth` line imports `startmod` at the start of every interpreter: from `data/out`,
    first on `PYTHONPATH`, where it stands, else from the site directory `sites`. The run's
    earlier writes restore `data/out/<restored>`. `data/out/startmod.py` imports `hidlib`, as
    the library `bridge` a worker's loader module imports does, and the project root holds a
    `hidlib.py`. Where the restore writes `startmod.py`, each probe child's startup imports the
    library's `hidlib`, which the root's file then hides from no import: the prediction allows
    the pool, as the run does. Where it writes only `other.py`, `bridge`'s import finds the
    root's `hidlib.py`, and the two refuse alike."""
    root = _hidden_project(tmp_path, monkeypatch, {"hidlib.py": "VALUE = 'project'\n"})
    out = root / "data" / "out"
    startup, sites, library = (tmp_path / name for name in ("startup", "sites", "library"))
    for directory in (out, startup, sites, library):
        directory.mkdir(parents=True)
    (sites / "startmod.py").write_text("VALUE = 'site'\n")
    (sites / "zz_startmod.pth").write_text("import startmod\n")
    (startup / "sitecustomize.py").write_text(f"import site\n\nsite.addsitedir({str(sites)!r})\n")
    (library / "hidlib.py").write_text("VALUE = 'library'\n")
    (library / "bridge.py").write_text("import hidlib\n")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join(str(entry) for entry in (out, startup, library))
    )
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "path", [*sys.path, str(library)])
    text = "import hidlib\n" if restored == "startmod.py" else "VALUE = 1\n"
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    _restore_probe_source(stores, out / restored, text, "1234567890abcdef")

    def refusal(foresee: lock.ForeseenStores | None) -> str | None:
        try:
            admission.refuse_hidden_dependencies(root, ("bridge",), _ONLY_LOADER_CHILD, foresee)
        except exceptions.HiddenDependencyError as error:
            return str(error)
        return None

    predicted = refusal(stores)
    (out / restored).write_text(text)
    ran = refusal(None)

    assert predicted == ran
    if refused:
        assert ran is not None
        shown = os.path.realpath(library / "hidlib.py")
        _assert_hidden_details(ran, [f"hidlib.py would replace module 'hidlib' ({shown})"])
    else:
        assert ran is None


@pytest.mark.parametrize("written", ["restored", "kept"])
def test_a_namespace_portion_replaces_a_removed_module_in_the_probe(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    written: str,
) -> None:
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    library = tmp_path / "library"
    library.mkdir()
    (library / "portion_user.py").write_text("import gen.values\n")
    monkeypatch.syspath_prepend(str(library))
    view = workspace.Foreseen.empty()
    foresee = lock.ForeseenStores(cache.Published(tmp_path / "cache"), view)
    source = "import colorsys\n"
    generated = root / "gen" / "values.py"
    if written == "restored":
        (root / "gen.py").write_text("VALUE = 'before the restore'\n")
        view.remove([root / "gen.py"])
        _restore_probe_source(foresee, generated, source, "1234567890abcdef")
    else:
        generated.parent.mkdir()
        generated.write_text(source)

    with pytest.raises(exceptions.HiddenDependencyError) as predicted:
        admission.refuse_hidden_dependencies(root, ("portion_user",), _ONLY_LOADER_CHILD, foresee)

    if written == "restored":
        (root / "gen.py").unlink()
        generated.parent.mkdir()
        generated.write_text(source)
    with pytest.raises(exceptions.HiddenDependencyError) as ran:
        admission.refuse_hidden_dependencies(root, ("portion_user",), _ONLY_LOADER_CHILD, None)
    item = f"colorsys.py would replace module 'colorsys' ({_hidden_description('colorsys')})"
    _assert_hidden_details(str(ran.value), [item])
    assert str(predicted.value) == str(ran.value)


def _helper_listdir(
    original: Callable[[view_finder.ViewBackend, str], list[str]],
    blocked: pathlib.Path,
    refuse: bool,
    listed: list[str],
    backend: view_finder.ViewBackend,
    path: str,
) -> list[str]:
    """`ViewBackend.listdir`, each listing of ``blocked`` recorded in ``listed`` and, with
    ``refuse``, failing as the listing of a directory this user cannot read does."""
    if pathlib.Path(path) == blocked:
        listed.append(path)
        if refuse:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
    return original(backend, path)


@pytest.mark.parametrize(
    "refuse", [pytest.param(True, id="unreadable"), pytest.param(False, id="readable")]
)
def test_an_unreadable_search_path_directory_does_not_cancel_the_probe(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture", refuse: bool
) -> None:
    """``blocked``, first on the worker's search path, is listed by every lookup of the check.
    Where its listing fails with `PermissionError`, it holds no names, as for Python's own
    finder: the lookups go on past it, colorsys is still found in the standard library, and the
    probe refuses colorsys.py, through the prediction's view and on the disk alike, as where the
    directory can be read."""
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    blocked = (tmp_path / "blocked").resolve()
    blocked.mkdir()
    library = tmp_path / "library"
    library.mkdir()
    (library / "package_user.py").write_text("import colorsys\n")
    monkeypatch.syspath_prepend(str(library))
    monkeypatch.syspath_prepend(str(blocked))
    listed = list[str]()
    mocker.patch.object(
        view_finder.ViewBackend,
        "listdir",
        autospec=True,
        side_effect=functools.partial(
            _helper_listdir, view_finder.ViewBackend.listdir, blocked, refuse, listed
        ),
    )
    messages = list[str]()
    for foresee in (lock.ForeseenStores(cache.Published(None), workspace.Foreseen.empty()), None):
        with pytest.raises(exceptions.HiddenDependencyError) as caught:
            admission.refuse_hidden_dependencies(
                root, ("package_user",), _ONLY_LOADER_CHILD, foresee
            )
        messages.append(str(caught.value))

    assert listed, "no lookup listed the blocked directory"
    item = f"colorsys.py would replace module 'colorsys' ({_hidden_description('colorsys')})"
    _assert_hidden_details(messages[1], [item])
    assert messages[0] == messages[1]


def _helper_entry(
    original: Callable[[view_finder.ViewBackend, str], tuple[int | None, bool, bool]],
    secret: pathlib.Path,
    refuse: bool,
    asked: list[str],
    backend: view_finder.ViewBackend,
    path: str,
) -> tuple[int | None, bool, bool]:
    """`ViewBackend.entry`, each path inside ``secret`` recorded in ``asked`` and, with
    ``refuse``, failing as a path inside a directory this user cannot search does."""
    if pathlib.Path(path).is_relative_to(secret) and pathlib.Path(path) != secret:
        asked.append(path)
        if refuse:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
    return original(backend, path)


@pytest.mark.parametrize(
    "refuse", [pytest.param(True, id="unreadable"), pytest.param(False, id="readable")]
)
def test_an_unreadable_editable_name_does_not_cancel_the_other_suspects(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mocker: "MockerFixture", refuse: bool
) -> None:
    """setuptools' editable finder maps ``mapped_name``, also a top-level file of the project,
    to a path inside ``secret``, so the check's lookup of that name asks whether each file the
    finder would try there stands. Where ``secret`` cannot be searched, that lookup fails for
    that name alone: it is no suspect, and colorsys.py is still refused, through the
    prediction's view and on the disk alike, as where nothing stands there."""
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": "", "mapped_name.py": ""})
    secret = (tmp_path / "secret").resolve()
    secret.mkdir()
    editable_finders.install_setuptools(
        monkeypatch, "unreadable", {"mapped_name": str(secret / "mapped_name")}
    )
    asked = list[str]()
    mocker.patch.object(
        view_finder.ViewBackend,
        "entry",
        autospec=True,
        side_effect=functools.partial(
            _helper_entry, view_finder.ViewBackend.entry, secret, refuse, asked
        ),
    )
    messages = list[str]()
    for foresee in (lock.ForeseenStores(cache.Published(None), workspace.Foreseen.empty()), None):
        with pytest.raises(exceptions.HiddenDependencyError) as caught:
            admission.refuse_hidden_dependencies(root, ("colorsys",), _ONLY_LOADER_CHILD, foresee)
        messages.append(str(caught.value))

    assert asked, "no lookup asked for a file inside the secret directory"
    item = f"colorsys.py would replace module 'colorsys' ({_hidden_description('colorsys')})"
    _assert_hidden_details(messages[1], [item])
    assert messages[0] == messages[1]


class _MonitoringCase(NamedTuple):
    parts: frozenset[str]
    held: int
    alias: bool
    imports: bool


# MON5C: five ids held with a candidate the attribution must watch; MON6A: six held with only an
# alias, which needs no attribution; MON6C: six held with a candidate, which the run and the
# prediction both refuse. Each `0` row is its control, whose generated module imports nothing
# hidden.
_MONITORING_CASES = {
    "MON5C": _MonitoringCase(frozenset({"five", "candidate", "imported"}), 5, False, True),
    "MON5C0": _MonitoringCase(frozenset({"five", "candidate", "unused"}), 5, False, False),
    "MON6A": _MonitoringCase(frozenset({"six", "alias", "imported"}), 6, True, True),
    "MON6A0": _MonitoringCase(frozenset({"six", "alias", "unused"}), 6, True, False),
    "MON6C": _MonitoringCase(frozenset({"six", "candidate", "unused"}), 6, False, False),
}


def test_monitoring_rows_cover_each_resource_boundary_and_its_control() -> None:
    parts = {part for row in _MONITORING_CASES.values() for part in row.parts}
    assert parts == {"five", "six", "candidate", "alias", "unused", "imported"}
    assert {(row.held, row.alias) for row in _MONITORING_CASES.values()} == {
        (5, False),
        (6, True),
        (6, False),
    }
    assert {(row.held, row.alias) for row in _MONITORING_CASES.values() if not row.imports} >= {
        (row.held, row.alias) for row in _MONITORING_CASES.values() if row.imports
    }


@pytest.mark.parametrize("case", _MONITORING_CASES.values(), ids=_MONITORING_CASES)
def test_the_prediction_uses_no_more_monitoring_tools_than_the_runs_probe(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, case: _MonitoringCase
) -> None:
    root = _hidden_project(tmp_path, monkeypatch, {"colorsys.py": ""})
    if case.alias:
        candidate = root / "colorsys.py"
        candidate.unlink()
        candidate.symlink_to(_hidden_description("colorsys"))
    library = tmp_path / "library"
    library.mkdir()
    (library / "monitoring_user.py").write_text("import generated_monitoring\n")
    monkeypatch.syspath_prepend(str(library))
    monkeypatch.setattr(
        admission,
        "_CHILD_PROBE_PROGRAM",
        "import sys\n"
        + f"for held_id in range({case.held}):\n"
        + "    sys.monitoring.use_tool_id(held_id, 'already held')\n"
        + admission._CHILD_PROBE_PROGRAM,
    )
    source = "import colorsys\n" if case.imports else "VALUE = 1\n"
    generated = root / "generated_monitoring.py"
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    _restore_probe_source(stores, generated, source, "1234567890abcdef")
    messages = list[str | None]()
    for foresee in (stores, None):
        if foresee is None:
            generated.write_text(source)
        try:
            admission.refuse_hidden_dependencies(
                root, ("monitoring_user",), _ONLY_LOADER_CHILD, foresee
            )
        except exceptions.HiddenDependencyError as error:
            messages.append(str(error))
        else:
            messages.append(None)

    assert messages[0] == messages[1]
    if case.held == 6 and not case.alias:
        assert messages[0] is not None
        assert "could not confirm" in messages[0], messages[0]
        assert "sys.monitoring" in messages[0], messages[0]
    elif case.imports and not case.alias:
        assert messages[0] is not None and "could not confirm" not in messages[0]
    else:
        assert messages == [None, None]


# MON6R: with six ids held the confirmation still answers on both sides, since the overlay takes no
# monitoring tool, and reads the restored module through the prediction's view; MON6R0 is its
# control with the file kept on disk.
@pytest.mark.parametrize("written", ["restored", "kept"], ids=["MON6R", "MON6R0"])
def test_a_confirmation_with_every_monitoring_tool_held_reads_the_same_workspace_view(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    written: str,
) -> None:
    library = tmp_path / "library"
    library.mkdir()
    held_path = tmp_path / "program" / "monitoring_confirm.py"
    held_path.parent.mkdir()
    held_path.write_text("VALUE = 1\n")
    spec = importlib.util.spec_from_file_location("monitoring_confirm", held_path)
    assert spec is not None and spec.loader is not None
    held = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(held)
    monkeypatch.setitem(sys.modules, "monitoring_confirm", held)
    monkeypatch.setattr(loaded_source, "_held", {"monitoring_confirm": held})
    monkeypatch.setattr(loaded_source, "_confirmed", {})
    monkeypatch.setattr(loaded_source, "_confirmed_held", set[tuple[tuple[str, ...], str]]())
    monkeypatch.setattr(loaded_source, "worker_path", lambda: [str(library)])
    monkeypatch.setattr(
        loaded_source,
        "_CONFIRM_PROGRAM",
        "import sys\n"
        + "for held_id in range(6):\n"
        + "    sys.monitoring.use_tool_id(held_id, 'already held')\n"
        + loaded_source._CONFIRM_PROGRAM,
    )
    target = library / "monitoring_confirm.py"
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    if written == "restored":
        _restore_probe_source(stores, target, "VALUE = 2\n", "1234567890abcdef")
    else:
        target.write_text("VALUE = 2\n")
    confirm = mocker.spy(loaded_source, "_confirm")
    messages = list[str]()
    for foresee in (stores, None):
        if foresee is None and written == "restored":
            target.write_text("VALUE = 2\n")
        with (
            pytest.raises(exceptions.StageDefinitionError) as caught,
            fingerprint.stage_fingerprint_scope("p/s", foresee),
        ):
            loaded_source.check_worker_imports({"byname:monitoring_confirm": ""}, ())
        messages.append(str(caught.value))
        assert confirm.spy_return is not None
        assert confirm.spy_return[1] is None
        assert confirm.spy_return[0]["monitoring_confirm"][0] == ("file", str(target.resolve()))

    assert confirm.call_count == 2
    assert messages[0] == messages[1]
    assert str(target) in messages[0]


# A platform in a child interpreter that loads extension module `name` only from its file
# `workspace` and refuses an executable mapping of any other copy of it, as a kernel that forbids
# executable memory files, or a `noexec` temporary file system, refuses the copy a prediction's
# child loads; the module it loads from the workspace holds nothing.
_PLATFORM_LIMIT_SITE = """\
import _imp
import types

_create = _imp.create_dynamic


def _create_dynamic(spec, *args):
    if spec.name != {name!r}:
        return _create(spec, *args)
    if spec.origin != {workspace!r}:
        raise ImportError(spec.origin + ": failed to map segment from shared object")
    return types.ModuleType(spec.name)


_imp.create_dynamic = _create_dynamic
"""


def _helper_platform_limit(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, name: str, workspace: pathlib.Path
) -> None:
    """Every child interpreter this process starts runs on `_PLATFORM_LIMIT_SITE`'s platform."""
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        _PLATFORM_LIMIT_SITE.format(name=name, workspace=str(workspace))
    )
    monkeypatch.setenv("PYTHONPATH", str(startup))


def _helper_held_module(
    monkeypatch: pytest.MonkeyPatch, name: str, file: pathlib.Path
) -> types.ModuleType:
    """Module ``name`` loaded from ``file`` into `sys.modules`, as the program that runs Pivot
    loaded it."""
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("written", "named"),
    [
        pytest.param("restored", True, id="CL1-restored-extension"),
        pytest.param("kept", False, id="CL0-extension-on-the-disk"),
    ],
)
def test_a_platform_limit_of_the_confirming_interpreter_is_named_and_refuses_the_stage(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, written: str, named: bool
) -> None:
    """The program holds `cl_pkg.sub` from a library directory. The project's
    `cl_pkg/__init__.py` imports its extension module `_native`, and its `cl_pkg/sub.py` is the
    `cl_pkg.sub` a worker imports, so the run, which loads `_native` from the workspace, refuses
    the stage. Where a restore the view records writes `_native`, the confirming interpreter
    loads it from a scratch copy, which the platform refuses although that interpreter exits
    cleanly: the prediction names that platform limit and refuses the stage on the lookup this
    process makes. Where `_native` is on the disk already, the interpreter loads it from the
    workspace and confirms the refusal, naming no limit."""
    root = tmp_path / "project"
    native = root / "cl_pkg" / f"_native{importlib.machinery.EXTENSION_SUFFIXES[0]}"
    native.parent.mkdir(parents=True)
    (root / "cl_pkg" / "__init__.py").write_text("from . import _native\n")
    (root / "cl_pkg" / "sub.py").write_text("VALUE = 2\n")
    library = tmp_path / "library" / "cl_pkg"
    library.mkdir(parents=True)
    (library / "__init__.py").write_text("")
    (library / "sub.py").write_text("VALUE = 1\n")
    held = {
        "cl_pkg": _helper_held_module(monkeypatch, "cl_pkg", library / "__init__.py"),
        "cl_pkg.sub": _helper_held_module(monkeypatch, "cl_pkg.sub", library / "sub.py"),
    }
    monkeypatch.setattr(loaded_source, "_held", held)
    monkeypatch.setattr(loaded_source, "_confirmed", {})
    monkeypatch.setattr(loaded_source, "_confirmed_held", set[tuple[tuple[str, ...], str]]())
    monkeypatch.syspath_prepend(str(root))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    if written == "restored":
        _restore_probe_source(stores, native, "native\n", "1234567890abcdef")
    else:
        native.write_text("native\n")
    _helper_platform_limit(tmp_path, monkeypatch, "cl_pkg._native", native)

    with (
        pytest.raises(exceptions.StageDefinitionError) as caught,
        fingerprint.stage_fingerprint_scope("p/s", stores),
    ):
        loaded_source.check_worker_imports({"byname:cl_pkg.sub": ""}, ())

    message = str(caught.value)
    assert f"a worker would import {(root / 'cl_pkg' / 'sub.py').resolve()}" in message, message
    assert (restored_load.PLATFORM_LIMIT_PREFIX in message) == named, message


@pytest.mark.parametrize(
    ("written", "named"),
    [
        pytest.param("restored", True, id="restored-extension"),
        pytest.param("kept", False, id="extension-on-the-disk"),
    ],
)
def test_a_platform_limit_of_a_probe_that_exits_cleanly_is_named(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: "MockerFixture",
    written: str,
    named: bool,
) -> None:
    """A worker's loader module imports `probe_native`, an extension module beside it, where
    that import can fail, then `copy`, which the project's copy.py hides. Where a restore the
    view records writes `probe_native`, the probe loads it from a scratch copy, which the
    platform refuses, and the probe exits cleanly: the prediction names that platform limit
    and refuses every suspect with it. Where it is on the disk already, the probe loads it from
    the workspace, and copy.py is refused with no failure named."""
    root = _hidden_project(tmp_path, monkeypatch, {"copy.py": ""})
    library = tmp_path / "library"
    library.mkdir()
    native = library / f"probe_native{importlib.machinery.EXTENSION_SUFFIXES[0]}"
    (library / "native_user.py").write_text(
        "try:\n    import probe_native\nexcept ImportError:\n    pass\nimport copy\n"
    )
    monkeypatch.syspath_prepend(str(library))
    stores = lock.ForeseenStores(cache.Published(tmp_path / "cache"), workspace.Foreseen.empty())
    if written == "restored":
        _restore_probe_source(stores, native, "native\n", "1234567890abcdef")
    else:
        native.write_text("native\n")
    _helper_platform_limit(tmp_path, monkeypatch, "probe_native", native)
    spy = mocker.spy(admission, "_probe_children")

    with pytest.raises(exceptions.HiddenDependencyError) as caught:
        admission.refuse_hidden_dependencies(root, ("native_user",), _ONLY_LOADER_CHILD, stores)

    reason = _probe_reason(spy)
    assert (reason is not None and restored_load.PLATFORM_LIMIT_PREFIX in reason) == named, reason
    item = f"copy.py would replace module 'copy' ({_hidden_description('copy')})"
    _assert_hidden_details(str(caught.value), [item], reason)


_SETTLED = (
    "import json\n\nfrom pivot import Pipeline, stage\n\n\n"
    + "@stage\ndef use() -> str:\n    return json.dumps(1)\n\n\n"
    + 'with Pipeline("p") as pipeline:\n    use()\n'
)


def test_a_settle_after_a_note_that_changed_nothing_takes_worker_lookups_by_their_facts(
    settled_around_a_note: Callable[[str], None], fact_check: conftest.FactCheck
) -> None:
    """A stage reads a library module by name, which a hidden dependency would replace, so its
    check asks where a worker imports it. A run's settle after a note that changed nothing takes
    that lookup by its facts, which this file's check mode compares with the lookup made in
    full: the admission check itself takes no lookup so."""
    settled_around_a_note(_SETTLED)

    assert fact_check.compared >= 1, "check mode compared no lookup taken by its facts"
