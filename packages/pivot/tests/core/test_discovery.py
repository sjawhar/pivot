"""Discovery tests for compositional ``pipeline.py`` definitions.

YAML configuration and path-based parent/dependency pipeline discovery were
removed in #452. Cross-pipeline edges now arise from handles and ``include()``.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.machinery
import logging
import pathlib
import random
import site
import types
from typing import TYPE_CHECKING

import pytest
import ruamel
import yaml

import pivot
from pivot import discovery, exceptions
from pivot.config import io as config_io

if TYPE_CHECKING:
    from collections.abc import Mapping


def _helper_write_pipeline(
    directory: pathlib.Path,
    pipeline_name: str = "test",
    stage_name: str = "build",
    *,
    input_name: str | None = None,
) -> pathlib.Path:
    """Write a module-level compositional pipeline and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    input_expr = f'pipeline.input("{input_name}", t=str)' if input_name is not None else ""
    parameter = "data: str" if input_name is not None else ""
    body = "return data" if input_name is not None else 'return {"value": 1}'
    pipeline_path = directory / "pipeline.py"
    pipeline_path.write_text(
        f'''\
from pivot.compose import Pipeline, stage


@stage
def {stage_name}({parameter}) -> {"str" if input_name is not None else "dict[str, int]"}:
    {body}


with Pipeline("{pipeline_name}") as pipeline:
    {stage_name}({input_expr})
'''
    )
    return pipeline_path


@pytest.fixture(autouse=True)
def _project_root_is_tmp_path(set_project_root: pathlib.Path) -> pathlib.Path:
    """Every pipeline here belongs to the project at tmp_path."""
    return set_project_root


def _helper_with_cwd(monkeypatch: pytest.MonkeyPatch, cwd: pathlib.Path) -> None:
    monkeypatch.setattr(pathlib.Path, "cwd", lambda: cwd)


# =============================================================================
# discover_pipeline
# =============================================================================


def test_discover_pipeline_returns_none_when_no_files(tmp_path: pathlib.Path) -> None:
    """Returns None when no pipeline.py exists."""
    assert discovery.discover_pipeline(project_root=tmp_path) is None


def test_discover_pipeline_ignores_directories_with_config_names(tmp_path: pathlib.Path) -> None:
    """A directory named pipeline.py is not a pipeline definition."""
    (tmp_path / "pipeline.py").mkdir()
    assert discovery.discover_pipeline(project_root=tmp_path) is None


def test_discover_pipeline_from_pipeline_py(tmp_path: pathlib.Path) -> None:
    """Loads a compositional Pipeline from pipeline.py."""
    _helper_write_pipeline(tmp_path, "test", "build")

    pipeline = discovery.discover_pipeline(project_root=tmp_path)

    assert pipeline is not None
    assert pipeline.name == "test"
    assert pipeline.list_stages() == ["test/build"]


def test_discover_pipeline_prefers_cwd_over_project_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pipeline.py in the cwd inside the project wins over the root pipeline."""
    _helper_write_pipeline(tmp_path, "root", "root_stage")
    cwd = tmp_path / "subdir"
    _helper_write_pipeline(cwd, "child", "child_stage")
    _helper_with_cwd(monkeypatch, cwd)

    pipeline = discovery.discover_pipeline(project_root=tmp_path)

    assert pipeline is not None
    assert pipeline.name == "child"
    assert pipeline.list_stages() == ["child/child_stage"]


def test_discover_pipeline_cwd_invalid_config_raises_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid cwd pipeline.py is an error rather than falling back to root."""
    _helper_write_pipeline(tmp_path, "root", "root_stage")
    cwd = tmp_path / "subdir"
    cwd.mkdir()
    (cwd / "pipeline.py").write_text("pipeline = object()\n")
    _helper_with_cwd(monkeypatch, cwd)

    with pytest.raises(discovery.DiscoveryError, match="missing required methods"):
        discovery.discover_pipeline(project_root=tmp_path)


def test_discover_pipeline_cwd_equals_root_checks_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When cwd is root, discovery loads the root definition once."""
    _helper_write_pipeline(tmp_path, "root", "stage")
    _helper_with_cwd(monkeypatch, tmp_path)

    pipeline = discovery.discover_pipeline(project_root=tmp_path)

    assert pipeline is not None
    assert pipeline.name == "root"


def test_discover_pipeline_cwd_outside_project_uses_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cwd outside the project cannot override the root pipeline."""
    _helper_write_pipeline(tmp_path, "root", "stage")
    outside = tmp_path.parent / "outside"
    _helper_write_pipeline(outside, "outside", "stage")
    _helper_with_cwd(monkeypatch, outside)

    pipeline = discovery.discover_pipeline(project_root=tmp_path)

    assert pipeline is not None
    assert pipeline.name == "root"


def test_discover_pipeline_py_no_pipeline_variable(tmp_path: pathlib.Path) -> None:
    """A pipeline.py without a Pipeline object returns None."""
    (tmp_path / "pipeline.py").write_text("x = 1\n")

    assert discovery.discover_pipeline(project_root=tmp_path) is None


def test_discover_pipeline_missing_pipeline_variable(tmp_path: pathlib.Path) -> None:
    """A Pipeline assigned to the wrong module variable produces a useful error."""
    (tmp_path / "pipeline.py").write_text(
        "import pathlib\nfrom pivot.compose import Pipeline\n"
        + "wrong_name = Pipeline('wrong', root=pathlib.Path('.'))\n"
    )

    with pytest.raises(
        discovery.DiscoveryError, match="Found Pipeline instance named 'wrong_name'"
    ):
        discovery.discover_pipeline(project_root=tmp_path)


def test_discover_pipeline_wrong_type(tmp_path: pathlib.Path) -> None:
    """A non-Pipeline `pipeline` variable produces a useful error."""
    (tmp_path / "pipeline.py").write_text("pipeline = object()\n")

    with pytest.raises(discovery.DiscoveryError, match="missing required methods"):
        discovery.discover_pipeline(project_root=tmp_path)


def test_discover_pipeline_sys_exit_raises(tmp_path: pathlib.Path) -> None:
    """SystemExit from pipeline.py is wrapped as a DiscoveryError."""
    (tmp_path / "pipeline.py").write_text("raise SystemExit(42)\n")

    with pytest.raises(discovery.DiscoveryError, match=r"called sys.exit\(42\)"):
        discovery.discover_pipeline(project_root=tmp_path)


def test_discover_pipeline_runtime_error_raises(tmp_path: pathlib.Path) -> None:
    """Runtime errors in pipeline.py are wrapped as a DiscoveryError."""
    (tmp_path / "pipeline.py").write_text("raise RuntimeError('boom')\n")

    with pytest.raises(discovery.DiscoveryError, match="Failed to load"):
        discovery.discover_pipeline(project_root=tmp_path)


def test_discover_pipeline_reraises_discovery_error(tmp_path: pathlib.Path) -> None:
    """Existing DiscoveryError messages are preserved rather than double wrapped."""
    (tmp_path / "pipeline.py").write_text(
        "from pivot.discovery import DiscoveryError\nraise DiscoveryError('specific error')\n"
    )

    with pytest.raises(discovery.DiscoveryError, match="specific error"):
        discovery.discover_pipeline(project_root=tmp_path)


def test_discover_pipeline_raises_on_path_resolution_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path resolution errors are converted to DiscoveryError."""
    _helper_write_pipeline(tmp_path)

    def fail_resolve(self: pathlib.Path) -> pathlib.Path:
        raise OSError("resolution failed")

    monkeypatch.setattr(pathlib.Path, "resolve", fail_resolve)

    with pytest.raises(discovery.DiscoveryError, match="Failed to resolve paths"):
        discovery.discover_pipeline(project_root=tmp_path)


# =============================================================================
# load_pipeline_from_path
# =============================================================================


def test_load_pipeline_from_path_loads_pipeline_py(tmp_path: pathlib.Path) -> None:
    """Loads a valid compositional pipeline.py."""
    pipeline_path = _helper_write_pipeline(tmp_path, "loaded", "stage")

    pipeline = discovery.load_pipeline_from_path(pipeline_path)

    assert pipeline is not None
    assert pipeline.name == "loaded"
    assert pipeline.list_stages() == ["loaded/stage"]


def test_load_pipeline_from_path_returns_none_for_no_pipeline(tmp_path: pathlib.Path) -> None:
    """Returns None for a pipeline.py that defines no pipeline variable."""
    path = tmp_path / "pipeline.py"
    path.write_text("x = 1\n")

    assert discovery.load_pipeline_from_path(path) is None


def test_load_pipeline_from_path_returns_none_for_discovery_error(tmp_path: pathlib.Path) -> None:
    """Returns None rather than raising on an invalid pipeline.py."""
    path = tmp_path / "pipeline.py"
    path.write_text("pipeline = object()\n")

    assert discovery.load_pipeline_from_path(path) is None


def test_load_pipeline_from_path_logs_errors(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Logs a warning when a pipeline definition has a discovery issue."""
    path = tmp_path / "pipeline.py"
    path.write_text("pipeline = object()\n")

    with caplog.at_level(logging.WARNING):
        assert discovery.load_pipeline_from_path(path) is None

    assert "Pipeline discovery issue" in caplog.text


def test_load_pipeline_from_path_skips_runtime_error(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Runtime errors are debug-logged and skipped by best-effort path loading."""
    path = tmp_path / "pipeline.py"
    path.write_text("raise RuntimeError('boom')\n")

    with caplog.at_level(logging.DEBUG):
        assert discovery.load_pipeline_from_path(path) is None

    assert "Failed to load pipeline from" in caplog.text


def test_load_pipeline_from_path_unknown_file_type(tmp_path: pathlib.Path) -> None:
    """Returns None for a non-pipeline.py file."""
    path = tmp_path / "other.py"
    path.write_text("x = 1\n")

    assert discovery.load_pipeline_from_path(path) is None


# =============================================================================
# glob_all_pipelines
# =============================================================================


def test_glob_all_pipelines_finds_pipeline_py(tmp_path: pathlib.Path) -> None:
    """Finds pipeline.py recursively."""
    expected = _helper_write_pipeline(tmp_path / "sub")

    assert discovery.glob_all_pipelines(tmp_path) == [expected]


@pytest.mark.parametrize(
    "excluded",
    [
        ".pivot",
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "site-packages",
        "dist-packages",
        ".eggs",
    ],
)
def test_glob_all_pipelines_skips_excluded_dirs(tmp_path: pathlib.Path, excluded: str) -> None:
    """Does not scan generated, VCS, dependency or pivot state directories."""
    _helper_write_pipeline(tmp_path / excluded / "nested")
    expected = _helper_write_pipeline(tmp_path / "included")

    assert discovery.glob_all_pipelines(tmp_path) == [expected]


def test_glob_all_pipelines_finds_multiple_pipelines(tmp_path: pathlib.Path) -> None:
    """Finds and orders multiple pipeline.py definitions."""
    alpha = _helper_write_pipeline(tmp_path / "alpha", "alpha", "stage")
    beta = _helper_write_pipeline(tmp_path / "beta", "beta", "stage")

    assert discovery.glob_all_pipelines(tmp_path) == [alpha, beta]


def test_glob_all_pipelines_project_root_named_venv_is_not_excluded(tmp_path: pathlib.Path) -> None:
    """Exclusions are relative to project root, not its absolute parents."""
    root = tmp_path / "venv"
    pipeline_path = _helper_write_pipeline(root, "inside", "stage")

    assert discovery.glob_all_pipelines(root) == [pipeline_path]


# =============================================================================
# --all combining
# =============================================================================


def test_discover_all_pipelines_combines_stages(tmp_path: pathlib.Path) -> None:
    """--all combines every discovered pipeline's stages."""
    _helper_write_pipeline(tmp_path / "alpha", "alpha", "stage_a")
    _helper_write_pipeline(tmp_path / "beta", "beta", "stage_b")

    combined = discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True)

    assert combined is not None
    assert combined.name == "all"
    assert set(combined.list_stages()) == {"alpha/stage_a", "beta/stage_b"}


def test_discover_all_pipelines_keeps_every_stage_in_the_configured_state_dir(
    tmp_path: pathlib.Path,
) -> None:
    """Every discovered stage shares the project's configured state directory."""
    (tmp_path / ".pivot").mkdir(exist_ok=True)
    (tmp_path / ".pivot" / "config.yaml").write_text("core:\n  state_dir: alternate-state\n")
    config_io.clear_config_cache()
    _helper_write_pipeline(tmp_path / "alpha", "alpha", "stage")
    _helper_write_pipeline(tmp_path / "beta", "beta", "stage")

    combined = discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True)

    assert combined is not None
    assert combined.get_stage("alpha/stage")["state_dir"] == tmp_path.resolve() / "alternate-state"
    assert combined.get_stage("beta/stage")["state_dir"] == tmp_path.resolve() / "alternate-state"


def test_glob_all_pipelines_ignores_the_configured_state_dir(tmp_path: pathlib.Path) -> None:
    """State files never become nested pipelines during an all-pipelines scan."""
    (tmp_path / ".pivot").mkdir(exist_ok=True)
    (tmp_path / ".pivot" / "config.yaml").write_text("core:\n  state_dir: alternate-state\n")
    config_io.clear_config_cache()
    _helper_write_pipeline(tmp_path / "alternate-state", "state", "write")

    assert discovery.glob_all_pipelines(tmp_path) == []


@pytest.mark.parametrize(
    ("configured_state_dir", "symlink"),
    [
        pytest.param("nested/../actual-state", False, id="parent-segment"),
        pytest.param("state-link", True, id="in-project-symlink"),
    ],
)
def test_glob_all_pipelines_ignores_normalized_configured_state_dir(
    tmp_path: pathlib.Path, configured_state_dir: str, symlink: bool
) -> None:
    """--all excludes the resolved state tree rather than its lexical spelling."""
    (tmp_path / ".pivot").mkdir(exist_ok=True)
    actual_state_dir = tmp_path / "actual-state"
    if symlink:
        (tmp_path / "state-link").symlink_to(actual_state_dir, target_is_directory=True)
    (tmp_path / ".pivot" / "config.yaml").write_text(
        f"core:\n  state_dir: {configured_state_dir}\n"
    )
    config_io.clear_config_cache()
    _helper_write_pipeline(actual_state_dir, "state", "write")

    assert discovery.glob_all_pipelines(tmp_path) == []


def test_discover_all_pipelines_returns_none_when_empty(tmp_path: pathlib.Path) -> None:
    """--all returns None when no pipeline files exist."""
    assert discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True) is None


def test_discover_all_pipelines_skips_non_pivot_files(tmp_path: pathlib.Path) -> None:
    """--all retains valid stages when another file defines no Pivot pipeline."""
    _helper_write_pipeline(tmp_path / "valid", "valid", "stage")
    other = tmp_path / "other"
    other.mkdir()
    (other / "pipeline.py").write_text("pipeline = object()\n")

    combined = discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True)

    assert combined is not None
    assert combined.list_stages() == ["valid/stage"]


def test_discover_all_pipelines_debugs_unresolved_identity_deps(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """--all logs unresolved identity dependencies at debug level."""
    _helper_write_pipeline(tmp_path / "alpha", "alpha", "consume", input_name="missing.txt")

    with caplog.at_level(logging.DEBUG):
        combined = discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True)

    assert combined is not None
    assert combined.list_stages() == ["alpha/consume"]
    assert "dependency path(s) not produced" in caplog.text


def test_discover_all_logs_per_pipeline_details(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """--all logs a pipeline name, path and stage count for each loaded pipeline."""
    alpha = _helper_write_pipeline(tmp_path / "alpha", "alpha", "stage_a")
    beta = _helper_write_pipeline(tmp_path / "beta", "beta", "stage_b")

    with caplog.at_level(logging.INFO):
        combined = discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True)

    assert combined is not None
    assert f"alpha: {alpha} (1 stages)" in caplog.text
    assert f"beta: {beta} (1 stages)" in caplog.text


def test_discover_all_pipelines_returns_none_when_all_fail(tmp_path: pathlib.Path) -> None:
    """--all returns None when every candidate fails discovery."""
    alpha = tmp_path / "alpha"
    alpha.mkdir()
    (alpha / "pipeline.py").write_text("pipeline = object()\n")

    assert discovery.discover_pipeline(project_root=tmp_path, all_pipelines=True) is None


# =============================================================================
# refuse_hidden_dependencies
# =============================================================================


@dataclasses.dataclass(frozen=True)
class _Link:
    """A symbolic link to ``target``, relative to the link's own folder."""

    target: str


def _helper_make_tree(root: pathlib.Path, tree: Mapping[str, str | _Link]) -> None:
    """Make ``root`` holding each file (by its text) or symbolic link of ``tree``."""
    root.mkdir()
    for relative, content in tree.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        match content:
            case _Link(target=target):
                path.symlink_to(target)
            case str():
                path.write_text(content)


def _helper_refusal_message(root: pathlib.Path) -> str:
    """The message ``refuse_hidden_dependencies`` refuses ``root`` with, or "" when it passes."""
    try:
        discovery.refuse_hidden_dependencies(root)
    except exceptions.HiddenDependencyError as error:
        return str(error)
    return ""


def _helper_site_file(name: str) -> str:
    """The file of module ``name`` that a site-packages directory holds."""
    spec = importlib.machinery.PathFinder.find_spec(name, site.getsitepackages())
    assert spec is not None and spec.origin is not None, name
    return spec.origin


_EXTENSION = f"copy{importlib.machinery.EXTENSION_SUFFIXES[0]}"
_RUAMEL_DIRECTORY = next(iter(ruamel.__path__))


@pytest.mark.parametrize(
    ("tree", "refused"),
    [
        pytest.param(
            {"yaml/__init__.py": "VALUE = 1\n"},
            [("yaml/", "yaml", yaml.__file__)],
            id="yaml-package",
        ),
        pytest.param({"random.py": ""}, [("random.py", "random", random.__file__)], id="random"),
        pytest.param({"copy.py": ""}, [("copy.py", "copy", copy.__file__)], id="copy"),
        pytest.param(
            {"pandas/__init__.py": ""},
            [("pandas/", "pandas", _helper_site_file("pandas"))],
            id="pandas-package",
        ),
        pytest.param(
            {"yaml/__init__.py": "VALUE = 1\n", "random.py": ""},
            [("random.py", "random", random.__file__), ("yaml/", "yaml", yaml.__file__)],
            id="yaml-and-random-in-one-error",
        ),
        pytest.param(
            {_EXTENSION: "any bytes\n"},
            [(_EXTENSION, "copy", copy.__file__)],
            id="copy-extension-module",
        ),
        pytest.param(
            {"pivot/__init__.py": ""}, [("pivot/", "pivot", pivot.__file__)], id="pivot-package"
        ),
        pytest.param({"yaml/data.txt": "data\n"}, [], id="yaml-folder-without-init"),
        pytest.param({"time.py": ""}, [], id="built-in-time"),
        pytest.param({"mylib/__init__.py": ""}, [], id="own-package"),
        pytest.param({"src/yaml/__init__.py": ""}, [], id="yaml-below-the-top-level"),
        pytest.param(
            {"ruamel/__init__.py": ""},
            [("ruamel/", "ruamel", _RUAMEL_DIRECTORY)],
            id="ruamel-namespace-package",
        ),
        pytest.param(
            {"random.pyc": "not bytecode\n"},
            [("random.pyc", "random", random.__file__)],
            id="random-bytecode",
        ),
        pytest.param(
            {"yaml/__init__.pyc": "not bytecode\n"},
            [("yaml/", "yaml", yaml.__file__)],
            id="yaml-package-bytecode",
        ),
        pytest.param(
            {"lib/source.py": "", "random.py": _Link("lib/source.py")},
            [("random.py", "random", random.__file__)],
            id="random-symlink",
        ),
        pytest.param({"random.py": _Link("missing.py")}, [], id="random-broken-symlink"),
        pytest.param(
            {"numpy.py": ""},
            [("numpy.py", "numpy", _helper_site_file("numpy"))],
            id="numpy-first-use",
        ),
    ],
)
def test_refuse_hidden_dependencies(
    tmp_path: pathlib.Path, tree: Mapping[str, str | _Link], refused: list[tuple[str, str, str]]
) -> None:
    """A project's top-level module file or regular package named like a module Pivot's workers
    import is refused, every one in one error that names the entry, the module and the module's
    file; anything else passes."""
    root = tmp_path / "project"
    _helper_make_tree(root, tree)
    replaced = "; ".join(
        f"{entry} would replace module '{module}' ({path})" for entry, module, path in refused
    )

    message = _helper_refusal_message(root)

    assert message.count(" would replace module ") == len(refused), message
    assert replaced in message, message
    assert (f"The project at {root} " in message) == bool(refused), message
    assert message.endswith("Rename each of these files or folders.") == bool(refused), message


def test_a_module_held_from_a_project_venv_is_a_library_module(tmp_path: pathlib.Path) -> None:
    """A module the process holds from the project's own `.venv` is a library's, though it lies
    under the root: the root's `yaml/` would replace it in a worker."""
    root = tmp_path / "project"
    site_packages = root / ".venv" / "lib" / "python3.13" / "site-packages"
    held_file = site_packages / "yaml" / "__init__.py"
    _helper_make_tree(root, {"yaml/__init__.py": "", str(held_file.relative_to(root)): ""})
    held = types.ModuleType("yaml")
    held.__file__ = str(held_file)
    held.__spec__ = importlib.machinery.ModuleSpec(
        "yaml", importlib.machinery.SourceFileLoader("yaml", str(held_file)), origin=str(held_file)
    )

    hidden = discovery._hidden_dependencies(
        root, {"yaml": held}, [site_packages.resolve()], [str(site_packages)]
    )

    assert hidden == [discovery._HiddenDependency("yaml/", "yaml", str(held_file))]


# Existing pipeline discovery no longer reads YAML or walks parent/sibling
# definitions to resolve path-based deps. Those tests were deleted: compositional
# cross-pipeline dependencies use ArtifactHandles and Pipeline.include().
