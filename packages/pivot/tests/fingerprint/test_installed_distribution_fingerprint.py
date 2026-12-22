"""The `dist:` key of an installed distribution, checked through the `pivot` CLI: eight cases.

Each test makes its own venv with uv over this test environment (`tests.installed_dists`) and its
own pivot project. In the first seven, the project's one stage `p/make` calls an installed library,
and the project is set up the same way each time: `git init -q`, `pivot init`, the library
installed, `pivot repro` runs the stage and `pivot status --json` reports it `cached`. Then the
library changes, and the test reads what pivot reports, in this order: "stale" means `pivot status
--json` reports the stage `stale` and `pivot status --explain --json` names exactly one code
change, the named key; "marks nothing" means `cached` and no code change. The stage's lock is read
after those reports.

A library installed from a local path or from git, and the library it depends on, each get a key
that hashes its installed files; a package-index install, an editable install and pivot itself
get none. In the eighth, a stage writes a local install into a site directory under the project
root, and a later stage of the same `pivot repro` imports it: the run's lock holds its key, the
key `pivot status` reads from the disk in a new process.
"""

import importlib.metadata
import os
import pathlib
import shutil

import pytest
from tests import installed_dists

_IDXLIB = 'def value():\n    return "idx-{version}"\n'

# The project of test 7: its stage reads one module of pivot's by name and no other library.
_PIVOT_PIPELINE = """\
from pivot import Pipeline, names, stage


@stage
def make() -> str:
    return names.display_stage_name("p/make", "p")


with Pipeline("p") as pipeline:
    make()
"""

# Pivot builds with uv_build, which the suite cannot fetch offline: setuptools builds the copy.
_PIVOT_PYPROJECT = """\
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "pivot"
version = "{version}"

[tool.setuptools.packages.find]
include = ["pivot", "pivot.*"]

[tool.setuptools.package-data]
"*" = ["*"]
"""

# The project of test 8. `p/vendor` writes the local install `vendlib` 0.1 into the site directory
# of its directory output, `data/p/vendor.dat`, and `p/use` imports `vendlib` in its body. The
# library modules `p/vendor` reads by name (`json`, `pathlib`, `tempfile`) make the run read the
# worker path for their distributions before `p/vendor` runs, while that site directory is missing.
_VENDOR_PIPELINE = """\
import pathlib
import tempfile
from typing import Annotated

from pivot import Pipeline, loaders, stage


@stage
def vendor() -> Annotated[pathlib.Path, loaders.PathOnly()]:
    import json

    out = pathlib.Path(tempfile.mkdtemp()) / "vendor"
    metadata = out / "site-packages" / "vendlib-0.1.dist-info"
    metadata.mkdir(parents=True)
    (out / "site-packages" / "vendlib.py").write_text("VALUE = 1\\n")
    (metadata / "METADATA").write_text("Metadata-Version: 2.4\\nName: vendlib\\nVersion: 0.1\\n")
    url = {"url": "file:///src/vendlib", "dir_info": {}}
    (metadata / "direct_url.json").write_text(json.dumps(url))
    (metadata / "RECORD").write_text(
        "vendlib.py,,\\n"
        "vendlib-0.1.dist-info/METADATA,,\\n"
        "vendlib-0.1.dist-info/direct_url.json,,\\n"
        "vendlib-0.1.dist-info/RECORD,,\\n"
    )
    return out


@stage
def use(vendored: Annotated[pathlib.Path, loaders.PathOnly()]) -> str:
    import vendlib

    return str(vendlib.VALUE)


with Pipeline("p") as pipeline:
    use(vendor())
"""


def test_a_changed_byte_in_a_function_the_stage_calls_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """`Fix_Lib` and `fixdep` installed from their paths; one byte of the literal `value()`
    returns changes in the source and `Fix_Lib` is reinstalled from its path. The stage is stale
    on `dist:fix-lib`, reruns and writes the new value, and its lock records a new value."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    fixlib, fixdep = installed_dists.write_fixlib_and_fixdep(tmp_path / "src", console_script=True)
    project = installed_dists.make_project_in(tmp_path, venv, installed_dists.pipeline("fixlib"))
    installed_dists.install_directory(venv, fixdep)
    installed_dists.install_directory(venv, fixlib)
    installed_dists.assert_ran_then_cached(project, "value-1:base-1")
    before = installed_dists.lock_manifest(project, installed_dists.STAGE).get("dist:fix-lib")

    installed_dists.replace_once(fixlib / "fixlib" / "__init__.py", '"value-1:"', '"value-2:"')
    installed_dists.install_directory(venv, fixlib, reinstall=True)

    installed_dists.assert_stale_on(project, installed_dists.STAGE, "dist:fix-lib")
    installed_dists.assert_runs_and_writes(project, "value-2:base-1", "the second `pivot repro`")
    status, shown = installed_dists.stage_status(project, installed_dists.STAGE)
    assert status == "cached", (
        f"`pivot status` must report {installed_dists.STAGE} cached after the rerun:\n{shown}"
    )
    after = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert before is not None and "dist:fix-lib" in after, (
        f"the lock must hold dist:fix-lib before and after the change: before {before!r}, "
        + f"after {after}"
    )
    assert after["dist:fix-lib"] != before, f"dist:fix-lib must change from {before!r}: {after}"


def test_a_reinstall_with_the_same_files_marks_nothing(tmp_path: pathlib.Path) -> None:
    """`Fix_Lib` and `fixdep` installed from their paths; `Fix_Lib` is reinstalled from the same
    tree. Nothing is marked, and the lock holds `dist:fix-lib` with the value it held before."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    fixlib, fixdep = installed_dists.write_fixlib_and_fixdep(tmp_path / "src", console_script=True)
    project = installed_dists.make_project_in(tmp_path, venv, installed_dists.pipeline("fixlib"))
    installed_dists.install_directory(venv, fixdep)
    installed_dists.install_directory(venv, fixlib)
    installed_dists.assert_ran_then_cached(project, "value-1:base-1")
    before = installed_dists.lock_manifest(project, installed_dists.STAGE).get("dist:fix-lib")

    installed_dists.install_directory(venv, fixlib, reinstall=True)

    installed_dists.assert_marks_nothing(project, installed_dists.STAGE)
    after = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert "dist:fix-lib" in after, f"the lock must hold dist:fix-lib: {after}"
    assert after["dist:fix-lib"] == before, f"dist:fix-lib must stay {before!r}: {after}"


def test_a_git_reinstall_at_another_commit_with_the_same_files_marks_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """`Fix_Lib` installed from commit C1 of a git repository, then from C2, which changes only
    a file its wheel does not hold; `fixdep` from its path. Nothing is marked, and the lock holds
    `dist:fix-lib` with the value it held before."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    fixlib, fixdep = installed_dists.write_fixlib_and_fixdep(tmp_path / "src", console_script=True)
    project = installed_dists.make_project_in(tmp_path, venv, installed_dists.pipeline("fixlib"))
    notes = fixlib / "NOTES.txt"
    notes.write_text("C1\n")
    installed_dists.git(fixlib, project.home, "init", "-q")
    commit_1 = installed_dists.commit_all(fixlib, project.home, "C1")
    notes.write_text("C2\n")
    commit_2 = installed_dists.commit_all(fixlib, project.home, "C2")
    installed_dists.install_directory(venv, fixdep)
    installed_dists.install(venv, installed_dists.git_requirement("Fix_Lib", fixlib, commit_1))
    installed_dists.assert_ran_then_cached(project, "value-1:base-1")
    before = installed_dists.lock_manifest(project, installed_dists.STAGE).get("dist:fix-lib")

    installed_dists.reinstall_from_commit(venv, "Fix_Lib", fixlib, commit_2, "C2")

    installed_dists.assert_marks_nothing(project, installed_dists.STAGE)
    after = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert "dist:fix-lib" in after, f"the lock must hold dist:fix-lib: {after}"
    assert after["dist:fix-lib"] == before, f"dist:fix-lib must stay {before!r}: {after}"


def test_a_changed_byte_in_a_dependency_of_the_called_library_reruns_the_stage(
    tmp_path: pathlib.Path,
) -> None:
    """`Fix_Lib` and `fixdep` installed from their paths; one byte of the literal `fixdep.base()`
    returns changes in the source and `fixdep` is reinstalled. The stage, which names nothing of
    `fixdep`, is stale on `dist:fixdep` alone, reruns and writes the new value."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    fixlib, fixdep = installed_dists.write_fixlib_and_fixdep(tmp_path / "src", console_script=True)
    project = installed_dists.make_project_in(tmp_path, venv, installed_dists.pipeline("fixlib"))
    installed_dists.install_directory(venv, fixdep)
    installed_dists.install_directory(venv, fixlib)
    installed_dists.assert_ran_then_cached(project, "value-1:base-1")
    before = installed_dists.lock_manifest(project, installed_dists.STAGE).get("dist:fixdep")

    installed_dists.replace_once(fixdep / "fixdep" / "__init__.py", '"base-1"', '"base-2"')
    installed_dists.install_directory(venv, fixdep, reinstall=True)

    installed_dists.assert_stale_on(project, installed_dists.STAGE, "dist:fixdep")
    installed_dists.assert_runs_and_writes(project, "value-1:base-2", "the second `pivot repro`")
    after = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert before is not None and "dist:fixdep" in after, (
        f"the lock must hold dist:fixdep before and after the change: before {before!r}, "
        + f"after {after}"
    )
    assert after["dist:fixdep"] != before, f"dist:fixdep must change from {before!r}: {after}"


def test_a_package_index_bump_behaves_as_before(tmp_path: pathlib.Path) -> None:
    """`idxlib` 1.0 installed from a wheel directory as from a package index, then 1.1, which
    changes the bytes of the function the stage calls. Nothing is marked, as before this key
    existed, and the lock holds no `dist:` key."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    wheels = tmp_path / "wheels"
    for version in ("1.0", "1.1"):
        source = installed_dists.write_setuptools_project(
            tmp_path / "src" / f"idxlib-{version}",
            "idxlib",
            version,
            packages=["idxlib"],
            files={"idxlib/__init__.py": _IDXLIB.format(version=version)},
        )
        installed_dists.build_wheel(venv, source, wheels)
    project = installed_dists.make_project_in(tmp_path, venv, installed_dists.pipeline("idxlib"))
    installed_dists.install_from_wheels(venv, wheels, "idxlib==1.0")
    installed_dists.assert_ran_then_cached(project, "idx-1.0")

    installed_dists.install_from_wheels(venv, wheels, "idxlib==1.1")

    version = installed_dists.installed(venv, "idxlib").version
    assert version == "1.1", f"idxlib 1.1 must now be installed, not {version}"
    url = installed_dists.direct_url(venv, "idxlib")
    assert url is None, f"an index install writes no direct_url.json; this one holds {url!r}"
    installed_dists.assert_marks_nothing(project, installed_dists.STAGE)
    manifest = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert installed_dists.dist_keys(manifest) == [], f"the lock must hold no dist: key: {manifest}"


def test_an_editable_install_adds_no_key(tmp_path: pathlib.Path) -> None:
    """`Fix_Lib` installed editable, `fixdep` from a wheel directory as from a package index.
    `fixlib` is user code: one byte edited in `value()` in the source makes the stage stale on
    `func:fixlib.value` alone, and the lock holds no `dist:` key."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    fixlib, fixdep = installed_dists.write_fixlib_and_fixdep(tmp_path / "src", console_script=True)
    wheels = tmp_path / "wheels"
    project = installed_dists.make_project_in(tmp_path, venv, installed_dists.pipeline("fixlib"))
    installed_dists.build_wheel(venv, fixdep, wheels)
    installed_dists.install_from_wheels(venv, wheels, "fixdep")
    installed_dists.install_directory(venv, fixlib, editable=True)
    installed_dists.assert_ran_then_cached(project, "value-1:base-1")

    installed_dists.replace_once(fixlib / "fixlib" / "__init__.py", '"value-1:"', '"value-2:"')

    installed_dists.assert_stale_on(project, installed_dists.STAGE, "func:fixlib.value")
    manifest = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert installed_dists.dist_keys(manifest) == [], f"the lock must hold no dist: key: {manifest}"


def test_a_reinstall_of_pivot_itself_from_another_commit_changes_no_stage(
    tmp_path: pathlib.Path,
) -> None:
    """A copy of the running pivot's package, installed from commit A of a git repository ahead
    of this environment's pivot, then from commit B, which adds one byte, a comment, to the pivot
    module the stage reads by name. Pivot's own distribution gets no key: nothing is marked, and
    the lock holds no `dist:` key."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    project = installed_dists.make_project_in(tmp_path, venv, _PIVOT_PIPELINE)
    repo = tmp_path / "src" / "pivot"
    shutil.copytree(
        installed_dists.pivot_package_dir(),
        repo / "pivot",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (repo / "pyproject.toml").write_text(
        _PIVOT_PYPROJECT.format(version=importlib.metadata.version("pivot"))
    )
    installed_dists.git(repo, project.home, "init", "-q")
    commit_a = installed_dists.commit_all(repo, project.home, "A")
    names = repo / "pivot" / "names.py"
    names.write_text(names.read_text() + "#")
    commit_b = installed_dists.commit_all(repo, project.home, "B")
    installed_dists.install(venv, installed_dists.git_requirement("pivot", repo, commit_a))
    imported = installed_dists.module_file(project, "pivot")
    expected = (venv.site_packages / "pivot" / "__init__.py").resolve()
    assert imported == expected, (
        f"the venv must import the pivot it installed, {expected}, not {imported}"
    )
    installed_dists.assert_ran_then_cached(project, "make")

    installed_dists.reinstall_from_commit(venv, "pivot", repo, commit_b, "B")

    installed_dists.assert_marks_nothing(project, installed_dists.STAGE)
    manifest = installed_dists.lock_manifest(project, installed_dists.STAGE)
    assert installed_dists.dist_keys(manifest) == [], f"the lock must hold no dist: key: {manifest}"


def test_a_local_install_written_by_a_stage_under_the_root_keys_a_later_stage_of_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`p/vendor` writes `vendlib` (`_VENDOR_PIPELINE`) into `data/p/vendor.dat/site-packages`,
    an entry of every pivot's `PYTHONPATH` that is missing when `pivot repro` starts, and `p/use`
    imports it. The run reads that entry, missing, before `p/vendor` runs; its note of the
    worker's write of `p/vendor`'s output reaches that read, so `p/use`'s lock holds
    `dist:vendlib`, and `pivot status`, reading the disk in a new process, marks nothing."""
    venv = installed_dists.make_venv(tmp_path / "venv")
    project = installed_dists.make_project_in(tmp_path, venv, _VENDOR_PIPELINE)
    site = project.root.resolve() / "data" / "p" / "vendor.dat" / "site-packages"
    monkeypatch.setenv("PYTHONPATH", str(site), prepend=os.pathsep)
    # CPython would write vendlib's bytecode into p/vendor's output, which p/use reads.
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")

    statuses, shown = installed_dists.repro_statuses(project)
    assert statuses == {"p/vendor": "ran", "p/use": "ran"}, f"both stages must run:\n{shown}"
    assert (project.root / "data" / "p" / "use.txt").read_text() == "1", shown

    installed_dists.assert_marks_nothing(project, "p/use")
    manifest = installed_dists.lock_manifest(project, "p/use")
    assert installed_dists.dist_keys(manifest) == ["dist:vendlib"], (
        f"the lock must hold dist:vendlib alone: {manifest}"
    )
