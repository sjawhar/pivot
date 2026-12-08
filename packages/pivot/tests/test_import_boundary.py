"""Tests enforcing the import boundary between core pivot and pivot-tui.

After the TUI package extraction, core pivot must not depend on textual
or pivot.tui. These tests catch accidental re-introduction of those imports.
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import types

# =============================================================================
# Import boundary enforcement
# =============================================================================

_TEXTUAL_IMPORT_RE = re.compile(r"\bfrom\s+textual\b|\bimport\s+textual\b")
_PIVOT_TUI_IMPORT_RE = re.compile(r"\bfrom\s+pivot\.tui\b|\bimport\s+pivot\.tui\b")
_PIVOT_TUI_PKG_IMPORT_RE = re.compile(r"\bfrom\s+pivot_tui\b|\bimport\s+pivot_tui\b")

# Anchored to this file, not the working directory: CI starts pytest at the repository root,
# where a relative `src/pivot` names nothing and a scan of it passes.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_CORE = _REPO_ROOT / "packages" / "pivot" / "src" / "pivot"
_PIVOT_TUI_PACKAGE = _REPO_ROOT / "packages" / "pivot-tui"


def _helper_files_matching(
    root: pathlib.Path, pattern: re.Pattern[str], skip: pathlib.Path | None = None
) -> list[str]:
    """The Python files under `root`, outside `skip`, whose text matches `pattern`. A scan that
    reads no file fails, since it would find no violation whatever the tree holds."""
    files = [p for p in root.rglob("*.py") if skip is None or not p.is_relative_to(skip)]
    assert files, f"read no Python file under {root}"
    return [str(p) for p in files if pattern.search(p.read_text("utf-8"))]


def test_no_textual_imports_in_core() -> None:
    """Core pivot must not import Textual anywhere."""
    violations = _helper_files_matching(_CORE, _TEXTUAL_IMPORT_RE)
    assert not violations, f"Textual imports found in core: {violations}"


def test_no_pivot_tui_imports_in_core() -> None:
    """Core pivot must not import from pivot.tui (old package location)."""
    violations = _helper_files_matching(_CORE, _PIVOT_TUI_IMPORT_RE)
    assert not violations, f"pivot.tui imports found in core: {violations}"


def test_no_pivot_tui_imports_in_pivot_tui_package() -> None:
    """pivot-tui package must not import from pivot.tui (old package location)."""
    violations = _helper_files_matching(_PIVOT_TUI_PACKAGE, _PIVOT_TUI_IMPORT_RE)
    assert not violations, f"pivot.tui imports found in pivot-tui package: {violations}"


def test_pivot_tui_requires_a_released_pivot() -> None:
    """pivot-tui imports pivot modules beyond ``pivot.types``, so the pivot-tui a release
    publishes must require the pivot released beside it.

    The release writes that bound into the wheels: ``[tool.semantic_release] build_command``
    runs ``scripts/set_tui_pivot_bound.py``, so a published pivot-tui vX requires pivot>=vX
    (``test_release_workflow.py``). The release commits neither the version nor the bound, so
    the tree keeps the last values a commit wrote, and this test keeps the bound from naming a
    pivot newer than the tree's version — which is what a hand-written ``pivot>=0.5.12`` in a
    0.5.11 tree did. ``[tool.uv.sources] pivot = { workspace = true }`` makes such a bound inert
    in the workspace, so ``uv lock --check`` and every CI job stay green while a wheel of that
    tree is unresolvable.
    """
    pivot_version = tomllib.loads(
        (_REPO_ROOT / "packages" / "pivot" / "pyproject.toml").read_text("utf-8")
    )["project"]["version"]
    dependencies = tomllib.loads(
        (_REPO_ROOT / "packages" / "pivot-tui" / "pyproject.toml").read_text("utf-8")
    )["project"]["dependencies"]
    requirement = next(r for r in dependencies if re.match(r"^pivot(?![\w.\-])", r))

    bound = re.fullmatch(r"pivot>=(\d+\.\d+\.\d+)", requirement)
    assert bound, f"{requirement!r} must be pivot>=<version>, the form the release writes"
    assert _as_numbers(bound[1]) <= _as_numbers(pivot_version), (
        f"{requirement!r} names a pivot newer than this tree's {pivot_version}, which no release "
        "has published; the release writes this bound, so no pull request should raise it"
    )


def _as_numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


# =============================================================================
# Core import smoke tests
# =============================================================================


def test_core_cli_modules_importable() -> None:
    """All core CLI modules must be importable without pivot-tui."""
    modules = [
        "pivot.cli",
        "pivot.cli.console",
        "pivot.cli.data",
        "pivot.cli.decorators",
        "pivot.cli.helpers",
        "pivot.cli.repro",
        "pivot.cli.run",
        "pivot.cli.status",
        "pivot.cli._run_common",
    ]
    failures = list[str]()
    for mod in modules:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            failures.append(f"{mod}: {e}")
    assert not failures, "Core CLI modules failed to import:\n" + "\n".join(failures)


def test_core_engine_modules_importable() -> None:
    """Core engine modules must be importable without pivot-tui."""
    modules = [
        "pivot.engine",
        "pivot.engine.engine",
        "pivot.engine.sinks",
        "pivot.engine.types",
    ]
    failures = list[str]()
    for mod in modules:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            failures.append(f"{mod}: {e}")
    assert not failures, "Core engine modules failed to import:\n" + "\n".join(failures)


# =============================================================================
# Lazy import verification
# =============================================================================


def _helper_cli_modules() -> list[str]:
    """Every module of `pivot.cli`, read from the package beside this file, so a module added
    later is covered the day it is added."""
    modules = sorted(
        ".".join(("pivot", *path.relative_to(_CORE).parts[:-1], path.stem)).removesuffix(
            ".__init__"
        )
        for path in (_CORE / "cli").rglob("*.py")
    )
    assert modules, f"read no CLI module under {_CORE / 'cli'}"
    return modules


def test_core_cli_imports_are_lazy() -> None:
    """Importing a core CLI module must NOT load pivot_tui or textual. Every module of the
    package, in a fresh interpreter: a module another test already imported keeps its own
    top-level imports out of `sys.modules` here, so reloading a few of them saw nothing."""
    modules = _helper_cli_modules()
    probe = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    importlib.import_module(name)\n"
        "print(sorted(m for m in sys.modules if m.startswith(('pivot_tui', 'textual'))))"
    )

    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)

    assert result.returncode == 0, f"a CLI module did not import:\n{result.stderr}"
    assert result.stdout.strip() == "[]", (
        f"importing {len(modules)} CLI modules loaded the TUI: {result.stdout}"
    )


@pytest.mark.parametrize(
    "module",
    [
        pytest.param("pivot.display", id="display"),
        pytest.param("pivot.path_policy", id="path-policy"),
    ],
)
def test_importing_display_or_path_policy_does_not_import_rich(module: str) -> None:
    """Workers import `pivot.path_policy` through `pivot.storage.lock` and `pivot.display`
    through `pivot.config.models`; `display` loads Rich through `rich_patterns` only when
    `escape_markup` or `rich_text` is called. Rich belongs to the console and the TUI: its 28
    modules cost about 14 ms in each worker and 22 ms on `pivot --help`, which the benchmark
    reads as a 1-2% regression on every scenario that executes a stage (run 40468802728)."""
    probe = f"import sys, {module}; print(sorted({{m.split('.')[0] for m in sys.modules}} & {{'rich'}}))"
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]", f"{module} pulled in rich: {result.stdout}"


def test_importing_the_worker_entry_point_does_not_import_rich() -> None:
    """The end of the same chain: `pivot.executor.worker` is what a loky worker imports, and
    neither it nor anything it pulls in may load Rich."""
    probe = (
        "import sys, pivot.executor.worker; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'rich', 'textual'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]", f"pivot.executor.worker pulled in: {result.stdout}"


# =============================================================================
# Allowlist enforcement
# =============================================================================


def test_pivot_tui_imports_only_from_cli() -> None:
    """pivot_tui may only be imported from src/pivot/cli/."""
    violations = _helper_files_matching(_CORE, _PIVOT_TUI_PKG_IMPORT_RE, skip=_CORE / "cli")
    assert not violations, (
        f"pivot_tui imported outside src/pivot/cli/: {violations}. "
        "Only CLI modules may import pivot_tui."
    )


# =============================================================================
# The scans above read the package wherever pytest starts
# =============================================================================

# A plant per scan test: a file it must catch, relative to the repository root, and the import.
_PLANTS = {
    "test_no_textual_imports_in_core": ("packages/pivot/src/pivot/planted.py", "import textual"),
    "test_no_pivot_tui_imports_in_core": (
        "packages/pivot/src/pivot/planted.py",
        "from pivot.tui import app",
    ),
    "test_no_pivot_tui_imports_in_pivot_tui_package": (
        "packages/pivot-tui/src/pivot_tui/planted.py",
        "import pivot.tui",
    ),
    "test_pivot_tui_imports_only_from_cli": (
        "packages/pivot/src/pivot/engine/planted.py",
        "import pivot_tui",
    ),
}


def _helper_copied_boundary_tests(root: pathlib.Path) -> types.ModuleType:
    """Load a copy of this file placed in a repository at `root` that has only the packages'
    `__init__.py` files, so a scan reads that tree and no plant touches the real one."""
    copy = root / "packages" / "pivot" / "tests" / pathlib.Path(__file__).name
    copy.parent.mkdir(parents=True)
    shutil.copyfile(__file__, copy)
    for package in ("pivot/src/pivot", "pivot/src/pivot/cli", "pivot-tui/src/pivot_tui"):
        (root / "packages" / package).mkdir(parents=True, exist_ok=True)
        (root / "packages" / package / "__init__.py").write_text('"""Clean."""\n')
    spec = importlib.util.spec_from_file_location("copied_import_boundary", copy)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("start", [".", "packages/pivot"], ids=["repository-root", "package"])
@pytest.mark.parametrize("scan", sorted(_PLANTS))
def test_boundary_scan_catches_a_planted_import_wherever_pytest_starts(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, scan: str, start: str
) -> None:
    copied = _helper_copied_boundary_tests(tmp_path)
    monkeypatch.chdir(tmp_path / start)
    getattr(copied, scan)()  # the clean tree passes

    planted, line = _PLANTS[scan]
    (tmp_path / planted).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / planted).write_text(f"{line}\n")

    with pytest.raises(AssertionError, match=re.escape(str(tmp_path / planted))):
        getattr(copied, scan)()


@pytest.mark.parametrize("scan", sorted(_PLANTS))
def test_boundary_scan_fails_when_it_reads_no_file(tmp_path: pathlib.Path, scan: str) -> None:
    copied = _helper_copied_boundary_tests(tmp_path)
    for init in (tmp_path / "packages").rglob("__init__.py"):
        init.unlink()

    with pytest.raises(AssertionError, match="read no Python file"):
        getattr(copied, scan)()
