"""`pivot repro` and `pivot run` refuse a project whose import root holds a top-level module file
or regular package named like a module Pivot's workers import, before they start a worker
(`discovery.refuse_hidden_dependencies`): a worker starts with the project root first on its
import path, so it would import the project's file or folder in place of that module.

Each test runs the installed `pivot` (beside `sys.executable`) in a new git project, and each
`pivot repro` or `pivot run` that passes starts workers. A module's file the error names comes
from this process, whose environment is the installed `pivot`'s.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import pathlib
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_STAGE = "p/use"

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def use() -> str:
    return "ran"


with Pipeline("p") as pipeline:
    use()
"""

# Discovery imports pipeline.py with the project root first on the import path, so this one does
# not import pandas: the stage gets its table from Pivot's CSV loader and returns it to Pivot's
# DataFrame loader, which import pandas in the worker at their first use.
_TABLE_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, loaders, stage


@stage
def table(rows: object) -> Annotated[object, loaders.DataFrameJSONL()]:
    return rows


with Pipeline("p") as pipeline:
    table(pipeline.input("rows.csv"))
"""

_MYLIB_PIPELINE = """\
import mylib

from pivot import Pipeline, stage


@stage
def use() -> str:
    return mylib.NAME


with Pipeline("p") as pipeline:
    use()
"""

_PLAIN = "def plain() -> str:\n    return __file__\n"

_SITECUSTOMIZE = (
    "import wi_startup  # noqa: F401 - in every interpreter of this environment\n"
    + 'print("sitecustomize: wi_startup imported")  # startup output on stdout\n'
)

_STARTUP_PIPELINE = """\
import wi_startup

from pivot import Pipeline, stage


@stage
def use() -> str:
    return wi_startup.plain()


with Pipeline("p") as pipeline:
    use()
"""

# The stage writes, from its worker, the top-level name of each module the worker holds from a
# library directory (the standard library's or a site-packages directory), built-in, frozen and
# main modules left out: the modules a root file of that name would replace.
_HELD_PIPELINE = """\
import importlib.machinery
import pathlib
import site
import sys
import sysconfig

from pivot import Pipeline, stage


@stage
def held() -> str:
    paths = sysconfig.get_paths()
    libraries = [
        pathlib.Path(name).resolve()
        for name in (
            paths["stdlib"],
            paths["platstdlib"],
            *site.getsitepackages(),
            site.getusersitepackages(),
        )
    ]
    skipped = (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter)
    names = []
    for name, module in list(sys.modules.items()):
        if "." in name or name in ("__main__", "__mp_main__"):
            continue
        if getattr(getattr(module, "__spec__", None), "loader", None) in skipped:
            continue
        file = getattr(module, "__file__", None)
        if isinstance(file, str):
            places = [pathlib.Path(file).parent]
        else:
            places = [pathlib.Path(entry) for entry in getattr(module, "__path__", None) or ()]
        resolved = [place.resolve() for place in places]
        if any(place.is_relative_to(library) for place in resolved for library in libraries):
            names.append(name)
    return "\\n".join(sorted(names))


with Pipeline("p") as pipeline:
    held()
"""


def _origin(name: str) -> str:
    """The file of module ``name`` in this process's environment."""
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.origin is not None, name
    return spec.origin


_EXTENSION = f"copy{importlib.machinery.EXTENSION_SUFFIXES[0]}"


def _pivot(
    root: pathlib.Path, *args: str, env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return helpers.run_pivot(root, root.parent / "home", *args, extra_env=env)


def _project(tmp_path: pathlib.Path, files: Mapping[str, str]) -> pathlib.Path:
    """A git project at ``tmp_path / "project"`` where `pivot init` ran, holding ``files``."""
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    init = _pivot(root, "init")
    assert init.returncode == 0, init.stdout + init.stderr
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _flat(text: str) -> str:
    return " ".join(text.split())


def _assert_refused(
    root: pathlib.Path,
    stage: str,
    refused: Sequence[tuple[str, str, str]],
    output: pathlib.Path,
) -> None:
    """`pivot repro` and `pivot run <stage>` each exit 1 with one error that names every
    (entry, module, module's file) of ``refused``, and run no stage."""
    replaced = "; ".join(
        f"{entry} would replace module '{module}' ({path})" for entry, module, path in refused
    )
    for args in (("repro",), ("run", stage)):
        proc = _pivot(root, *args)
        errors = _flat(proc.stderr)
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert errors.count(replaced) == 1, errors
        assert errors.count(" would replace module ") == len(refused), errors
        assert f"The project at {root.resolve()} " in errors, errors
        assert "Rename each of these files or folders." in errors, errors
        assert stage not in proc.stdout, proc.stdout
        assert not output.exists(), f"{args}: a stage ran"


def _outputs_of_both_commands(
    root: pathlib.Path,
    stage: str,
    output: pathlib.Path,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Run `pivot repro`, then `pivot run <stage> --force`, each with ``output`` removed first;
    each exits 0. Return the text each one wrote to ``output``."""
    texts = list[str]()
    for args in (("repro",), ("run", stage, "--force")):
        output.unlink(missing_ok=True)
        proc = _pivot(root, *args, env=env)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        texts.append(output.read_text())
    return texts


@pytest.mark.parametrize(
    ("files", "refused"),
    [
        pytest.param(
            {"yaml/__init__.py": "VALUE = 1\n"},
            [("yaml/", "yaml", _origin("yaml"))],
            id="yaml-package",
        ),
        pytest.param(
            {"random.py": "VALUE = 1\n"},
            [("random.py", "random", _origin("random"))],
            id="random",
        ),
        pytest.param({"copy.py": "VALUE = 1\n"}, [("copy.py", "copy", _origin("copy"))], id="copy"),
        pytest.param(
            {"yaml/__init__.py": "VALUE = 1\n", "random.py": "VALUE = 1\n"},
            [("random.py", "random", _origin("random")), ("yaml/", "yaml", _origin("yaml"))],
            id="yaml-and-random-in-one-error",
        ),
        pytest.param(
            {_EXTENSION: "any bytes\n"},
            [(_EXTENSION, "copy", _origin("copy"))],
            id="copy-extension-module",
        ),
        pytest.param(
            {"pivot/__init__.py": "VALUE = 1\n"},
            [("pivot/", "pivot", _origin("pivot"))],
            id="pivot-package",
        ),
    ],
)
def test_a_root_module_named_like_one_the_workers_import_is_refused(
    tmp_path: pathlib.Path, files: Mapping[str, str], refused: list[tuple[str, str, str]]
) -> None:
    """A root module file or regular package named like a module the workers import (PyYAML,
    the standard library's, the running pivot) is refused, every one in one error."""
    root = _project(tmp_path, {**files, "pipeline.py": _PIPELINE})

    _assert_refused(root, _STAGE, refused, root / "data" / "p" / "use.txt")


def test_a_root_pandas_package_is_refused_for_a_stage_that_writes_a_table(
    tmp_path: pathlib.Path,
) -> None:
    """A root `pandas/` is refused for a stage with a DataFrame output, though nothing imported
    pandas when Pivot starts its workers: they import it at first use."""
    root = _project(
        tmp_path,
        {
            "pandas/__init__.py": "VALUE = 1\n",
            "data/raw/rows.csv": "a\n1\n",
            "pipeline.py": _TABLE_PIPELINE,
        },
    )

    _assert_refused(
        root,
        "p/table",
        [("pandas/", "pandas", _origin("pandas"))],
        root / "data" / "p" / "table.jsonl",
    )


@pytest.mark.parametrize(
    "files",
    [
        pytest.param({"yaml/settings.txt": "a: 1\n"}, id="yaml-folder-of-data-files"),
        pytest.param({"time.py": "VALUE = 1\n"}, id="built-in-time"),
        pytest.param({"src/yaml/__init__.py": "VALUE = 1\n"}, id="yaml-below-the-top-level"),
    ],
)
def test_a_root_entry_that_replaces_no_module_runs(
    tmp_path: pathlib.Path, files: Mapping[str, str]
) -> None:
    """A folder without `__init__.py` (a namespace portion Python passes over), a root file
    named like a built-in module and a package below the top level replace no module: the stage
    runs."""
    root = _project(tmp_path, {**files, "pipeline.py": _PIPELINE})

    texts = _outputs_of_both_commands(root, _STAGE, root / "data" / "p" / "use.txt")

    assert texts == ["ran", "ran"], texts


def test_the_projects_own_package_runs(tmp_path: pathlib.Path) -> None:
    """A root package named like no module the workers import is the project's own: the stage
    imports it and runs."""
    root = _project(
        tmp_path, {"mylib/__init__.py": 'NAME = "from mylib"\n', "pipeline.py": _MYLIB_PIPELINE}
    )

    texts = _outputs_of_both_commands(root, _STAGE, root / "data" / "p" / "use.txt")

    assert texts == ["from mylib", "from mylib"], texts


def test_a_root_file_named_like_a_startup_module_outside_the_libraries_runs(
    tmp_path: pathlib.Path,
) -> None:
    """With a `sitecustomize` outside the root, on `PYTHONPATH`, that imports its own
    `wi_startup` in every interpreter, the root's `wi_startup.py` replaces no library module:
    the stage runs and uses the outside module."""
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    (startup / "wi_startup.py").write_text(_PLAIN)
    root = _project(tmp_path, {"wi_startup.py": _PLAIN, "pipeline.py": _STARTUP_PIPELINE})
    env = {"PYTHONPATH": os.pathsep.join([str(startup), os.environ.get("PYTHONPATH", "")])}

    texts = _outputs_of_both_commands(root, _STAGE, root / "data" / "p" / "use.txt", env=env)

    used = [pathlib.Path(text).resolve() for text in texts]
    assert used == [(startup / "wi_startup.py").resolve()] * 2, texts


def test_a_root_file_named_like_any_library_module_a_worker_holds_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """The stage lists, in its worker, every library module the worker holds. With a root
    `<name>.py` for each, `pivot repro --force` and `pivot run --force` each exit 1 with one
    error that names every one of them."""
    root = _project(tmp_path, {"pipeline.py": _HELD_PIPELINE})
    ran = _pivot(root, "repro")
    assert ran.returncode == 0, ran.stdout + ran.stderr
    names = (root / "data" / "p" / "held.txt").read_text().split()
    assert {"yaml", "random", "copy", "numpy", "ruamel"} <= set(names), names
    for name in names:
        (root / f"{name}.py").write_text("")

    for args in (("repro", "--force"), ("run", "p/held", "--force")):
        proc = _pivot(root, *args)

        errors = _flat(proc.stderr)
        assert proc.returncode == 1, proc.stdout + proc.stderr
        assert errors.count(" would replace module ") == len(names), errors
        missing = [
            name for name in names if f"{name}.py would replace module '{name}' (" not in errors
        ]
        assert missing == [], errors


def test_renaming_the_folder_the_error_names_lets_the_project_run(tmp_path: pathlib.Path) -> None:
    """After the root's `yaml/` is renamed `yaml_tools/`, as the error advises, the stage runs."""
    root = _project(tmp_path, {"yaml/__init__.py": "VALUE = 1\n", "pipeline.py": _PIPELINE})
    output = root / "data" / "p" / "use.txt"
    _assert_refused(root, _STAGE, [("yaml/", "yaml", _origin("yaml"))], output)

    (root / "yaml").rename(root / "yaml_tools")

    assert _outputs_of_both_commands(root, _STAGE, output) == ["ran", "ran"]


def test_pivot_list_starts_no_worker_and_lists_a_refused_project(tmp_path: pathlib.Path) -> None:
    """`pivot list` starts no worker, so a root `yaml/` does not stop it; `pivot repro` and
    `pivot run` are still refused."""
    root = _project(tmp_path, {"yaml/__init__.py": "VALUE = 1\n", "pipeline.py": _PIPELINE})

    listed = _pivot(root, "list")

    assert listed.returncode == 0, listed.stdout + listed.stderr
    assert _STAGE in listed.stdout, listed.stdout
    assert "would replace module" not in listed.stdout + listed.stderr
    _assert_refused(
        root, _STAGE, [("yaml/", "yaml", _origin("yaml"))], root / "data" / "p" / "use.txt"
    )
