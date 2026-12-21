"""Each prediction of a run refuses where that run's worker pool refuses to start. Once the settle
of the first stage the run sends to a worker ran, the pool checks that no file of the project
folder or the working directory hides a module its child processes import; so each prediction
makes that check on the workspace as the run's writes up to then leave it, not on the disk
before them.

A random.py the start restores (``--checkout-missing``) hides random, at the project root
(``restored-at-the-root``) or in the working directory, where only a child's start looks
(``restored-in-the-cwd``); a csv.py restored there hides nothing, since only a worker imports
csv, on a path without that directory (``restored-in-the-cwd-imported-by-workers``). A link
random.py at the root into the output of an old instance, which the start removes, stops hiding
random then (``removed-with-an-old-instance``). A link random.py at the root into the output of
a cached stage, which that stage's restore brings back before the first stage that runs, hides
random from then on (``restored-by-a-cached-stage``). Each control keeps the file on the disk
throughout. Where the run's writes before its pool starts delete the working directory, the
pool's check fails as the run's `os.getcwd()` fails there, which fails a stage and refuses no
run, so no prediction refuses
(``test_a_working_directory_the_run_deletes_refuses_no_prediction``).

Where setuptools' editable finder maps a module a worker's library imports, each prediction's
probe runs what the run's probe runs: the file a restore leaves, a bytecode file included, or no
module where a removal leaves none
(``test_each_prediction_answers_a_module_setuptools_maps_as_its_run_does``, and from a remote
row ``test_each_prediction_reads_a_mapped_module_a_remote_row_restores``); a root module that
wins that import as the run restores or keeps it, a restored package's submodules, and a mapped
file whose bytes a restore changes at the same path
(``test_each_prediction_probes_what_its_run_probes_beside_a_mapped_module``).

Where a worker's library imports a module reached through a link to a generated file a cached
stage restores, each prediction's probe runs the restored bytes, as the run's probe does
(``test_each_prediction_probes_generated_modules_on_the_workers_search_path``): the link in a
regular package at the root, in a package setuptools' finder maps, in a namespace package at the
root or in the working directory, or in a search path entry that ``PYTHONPATH`` or a static
``.pth`` file adds; each restored, beside a control that keeps it. A failure to prepare the
private copy of a restored extension module, a copy the run never makes, is raised from the
prediction's check rather than passing it
(``test_an_extension_preparation_error_is_not_a_successful_prediction``). Where a path hook's
table loads src's `.py` files with a loader whose class takes `get_data` from elsewhere than
Python's own file loaders (even through `super()`), the run's probe and each prediction's end at
the module and refuse every suspect, naming it; a loader whose `source_to_code` calls `super()`,
and Python's bytecode and extension loaders, refuse nothing more
(``test_each_prediction_refuses_through_a_loader_of_src_as_its_run_does``). A module the
`editables` finder maps to a restored file that imports a library module the root shadows is
probed as the run probes it (``test_each_prediction_probes_a_module_editables_maps_as_its_run_does``).

The normal test job runs each case on a part of the predictions (``_PARTS``): between them the
parts hold each prediction that makes the check. The c-tests rows (``_C_TEST_ROWS``) read each
listed prediction instead. ``PIVOT_DIFFERENTIAL_SEEDS=N`` runs cases 0 to N-1 of the full grid
(``_FULL``, each case on every prediction), and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` cases A to B-1;
a range that is empty or reaches past the grid fails
``test_hidden_dependency_prediction_parts_cover_every_surface``.
"""

from __future__ import annotations

import errno
import functools
import importlib.util
import json
import os
import pathlib
import py_compile
import re
import shutil
import stat
import tempfile
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest

from pivot import compose, status
from pivot import types as pivot_types
from pivot.cli import helpers as cli_helpers
from pivot.storage import cache, lock, restore_record, workspace
from tests import buckets, conftest, editable_finders, helpers
from tests import test_restored_load as restored_rows
from tests.cli import test_shared_run_cache as shared
from tests.cli import test_skip_decision_agreement as agreement

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable

    from pytest_mock import MockerFixture

pytestmark = pytest.mark.usefixtures("fact_check")

# p/use reads data/raw/seed.txt
_USE = """\
from pivot import Pipeline, stage


@stage
def use(raw: str) -> str:
    return raw.upper()


with Pipeline("p") as pipeline:
    use(pipeline.input("seed.txt"))
"""

# p/a writes the directory data/p/a, holding random.py; p/b reads it
_CACHED = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def a(raw: str) -> Annotated[dict[str, str], directory]:
    return {"random.py": raw}


@stage
def b(files: dict[str, str]) -> str:
    return "".join(sorted(files))


with Pipeline("p") as pipeline:
    b(a(pipeline.input("seed.txt")))
"""

_PLAN = """\
from typing import Annotated

from pivot import Pipeline, directory, loaders, plot, stage


@stage
def plan(
    entries: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in entries.items()}


"""


def _mapped(file: str, text: str) -> str:
    """q/T mapped over plan's files: q/T@x writes the directory data/q/T@x, holding ``file``
    with ``text``."""
    return (
        _PLAN
        + "@stage\n"
        + "def T(entry: dict[str, int]) -> Annotated[dict[str, str], directory]:\n"
        + f"    return {{{file!r}: {text!r}}}\n\n\n"
        + 'with Pipeline("q") as pipeline:\n'
        + '    T(pipeline.map(plan(pipeline.input("plan.yaml", t=dict[str, int]))))\n'
    )


# q/T no longer mapped (a plot), so a run's start removes q/T@x; q/n reads data/raw/seed.txt
_UNMAPPED = (
    _PLAN
    + "@stage\n"
    + "def T(\n"
    + "    entries: dict[str, int],\n"
    + ") -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def n(raw: str) -> str:\n"
    + "    return raw.upper()\n\n\n"
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + '    n(pipeline.input("seed.txt"))\n'
)

# q/T no longer mapped, beside q/use, whose writer's first save imports gen_ext
_UNMAPPED_WRITER = (
    "import dataclasses\n"
    + "import pathlib\n"
    + "from typing import ClassVar\n\n"
    + _PLAN
    + "@dataclasses.dataclass(frozen=True)\n"
    + "class Noted(loaders.Writer[str]):\n"
    + '    imports_on_save: ClassVar[frozenset[str]] = frozenset({"gen_ext"})\n\n'
    + "    def save(self, data: str, path: pathlib.Path) -> None:\n"
    + "        path.write_text(data)\n\n\n"
    + "@stage\n"
    + "def T(\n"
    + "    entries: dict[str, int],\n"
    + ") -> Annotated[dict[str, int], plot, loaders.YAML[dict[str, int]]()]:\n"
    + '    return {"t": len(entries)}\n\n\n'
    + "@stage\n"
    + "def use(raw: str) -> Annotated[str, Noted()]:\n"
    + "    return raw.upper()\n\n\n"
    + 'with Pipeline("q") as pipeline:\n'
    + '    T(pipeline.input("plan.yaml", t=dict[str, int]))\n'
    + '    use(pipeline.input("seed.txt"))\n'
)


def _seed_file(root: pathlib.Path) -> None:
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    (raw / "seed.txt").write_text("seed\n")


def _tracked(path: str, directory: pathlib.Path) -> None:
    """p/use, and the empty file ``path``, tracked."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(_USE)
    tracked = root / path
    tracked.parent.mkdir(parents=True, exist_ok=True)
    tracked.write_text("")
    helpers.ok(agreement._cli(root, "track", path))


def _cached(directory: pathlib.Path) -> None:
    """p/a and p/b, p/a run alone, and the link random.py at the root to the random.py of p/a's
    output."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(_CACHED)
    agreement._seed(root, "p/a")
    (root / "random.py").symlink_to("data/p/a/random.py")
    assert (root / "random.py").is_file()


def _old_instance(target: str, directory: pathlib.Path) -> None:
    """q/T mapped over key x and run, then no longer mapped, beside q/n, which never ran; the link
    random.py at the root to ``target``, beside the user's lib/random.py."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "data" / "raw" / "plan.yaml").write_text("x: 1\n")
    (root / "pipeline.py").write_text(_mapped("random.py", "\n"))
    agreement._seed(root)
    (root / "pipeline.py").write_text(_UNMAPPED)
    (root / "lib").mkdir()
    (root / "lib" / "random.py").write_text("")
    (root / "random.py").symlink_to(target)
    assert (root / "random.py").is_file()


def _mapped_tracked(file: str, directory: pathlib.Path) -> None:
    """p/use, whose writer's first save imports gen_ext, and ``file`` in src, tracked: the source
    file gen_mod.py, or the bytecode gen_mod.pyc compiled from it with no source beside it, which
    setuptools' editable finder finds for ``gen_mod`` where a command starts in src."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(agreement._FINDER_WRITER)
    source = root / "src" / "gen_mod.py"
    source.parent.mkdir()
    source.write_text(agreement._FINDER_BODY)
    tracked = source.with_name(file)
    if tracked != source:
        py_compile.compile(str(source), cfile=str(tracked), doraise=True)
        source.unlink()
    helpers.ok(agreement._cli(root, "track", f"src/{file}"))


def _mapped_old_instance(target: str, directory: pathlib.Path) -> None:
    """q/T mapped over key x and run, writing gen_mod.py in data/q/T@x, then no longer mapped,
    beside q/use, whose writer's first save imports gen_ext and which never ran; the link
    src/gen_mod.py to ``target``, beside the user's lib/gen_mod.py, and the user's random.py at
    the root."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "data" / "raw" / "plan.yaml").write_text("x: 1\n")
    (root / "pipeline.py").write_text(_mapped("gen_mod.py", agreement._FINDER_BODY))
    agreement._seed(root)
    (root / "pipeline.py").write_text(_UNMAPPED_WRITER)
    (root / "lib").mkdir()
    (root / "lib" / "gen_mod.py").write_text(agreement._FINDER_BODY)
    (root / "src").mkdir()
    (root / "src" / "gen_mod.py").symlink_to(target)
    (root / "random.py").write_text("")
    assert (root / "src" / "gen_mod.py").is_file()


# A stand-in for gen_mod whose import fails, so a probe that runs it fails
_STAND_IN = 'raise ImportError("not the gen_mod a worker imports")\n'


def _mapped_beside_root(directory: pathlib.Path) -> None:
    """p/use, whose writer's first save imports gen_ext; the root's gen_mod.py, which defines
    VALUE, and src/gen_mod.py, a stand-in whose import fails, both tracked."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(agreement._FINDER_WRITER)
    (root / "gen_mod.py").write_text(agreement._FINDER_BODY)
    (root / "src").mkdir()
    (root / "src" / "gen_mod.py").write_text(_STAND_IN)
    helpers.ok(agreement._cli(root, "track", "gen_mod.py"))
    helpers.ok(agreement._cli(root, "track", "src/gen_mod.py"))


def _mapped_package(directory: pathlib.Path) -> None:
    """p/use, whose writer's first save imports gen_ext; the package src/gen_mod, whose
    submodule sub defines VALUE, tracked as one directory, and the user's random.py at the
    root."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(agreement._FINDER_WRITER)
    package = root / "src" / "gen_mod"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "sub.py").write_text(agreement._FINDER_BODY)
    (root / "random.py").write_text("")
    helpers.ok(agreement._cli(root, "track", "src/gen_mod"))


def _mapped_output(edited: bool, directory: pathlib.Path) -> None:
    """p/gen run alone, its output data/p/gen holding gen_mod.py, which defines VALUE, beside
    p/use, which reads it and writes with a writer whose first save imports gen_ext; the user's
    random.py at the root. Where ``edited``, a stand-in whose import fails takes the place of
    the output's gen_mod.py, so the run restores the cached one at that path."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(_GENERATED)
    agreement._seed(root, "p/gen")
    (root / "random.py").write_text("")
    if edited:
        _replace(root / _GENERATED_MODULE, _STAND_IN)


class _Case(NamedTuple):
    """A project (``build``, built once under ``key``) with each path of ``gone`` deleted; the
    options of its run, the stage its run forms (`pivot run`) target, the directory each command
    starts in, inside the project, each entry the pool of its run refuses, with the module it
    hides, sorted, and why that refusal refuses every suspect: the probe's failure, or None; or,
    with ``failure_names``, the words that failure holds."""

    key: str
    build: Callable[[pathlib.Path], None]
    options: tuple[str, ...]
    stage: str
    cwd: str = "."
    gone: tuple[str, ...] = ()
    refused: tuple[tuple[str, str], ...] = ()
    failure: str | None = None
    failure_names: str | None = None


_RESTORES = ("--checkout-missing",)
_AT_THE_ROOT = (("random.py", "random"),)
_IN_THE_CWD = (("sub/random.py", "random"),)

_CASES = {
    "restored-at-the-root": _Case(
        "tracked-random",
        functools.partial(_tracked, "random.py"),
        _RESTORES,
        "p/use",
        gone=("random.py",),
        refused=_AT_THE_ROOT,
    ),
    "kept-at-the-root": _Case(
        "tracked-random",
        functools.partial(_tracked, "random.py"),
        _RESTORES,
        "p/use",
        refused=_AT_THE_ROOT,
    ),
    "restored-in-the-cwd": _Case(
        "tracked-sub-random",
        functools.partial(_tracked, "sub/random.py"),
        _RESTORES,
        "p/use",
        cwd="sub",
        gone=("sub/random.py",),
        refused=_IN_THE_CWD,
    ),
    "kept-in-the-cwd": _Case(
        "tracked-sub-random",
        functools.partial(_tracked, "sub/random.py"),
        _RESTORES,
        "p/use",
        cwd="sub",
        refused=_IN_THE_CWD,
    ),
    "restored-in-the-cwd-imported-by-workers": _Case(
        "tracked-sub-csv",
        functools.partial(_tracked, "sub/csv.py"),
        _RESTORES,
        "p/use",
        cwd="sub",
        gone=("sub/csv.py",),
    ),
    "removed-with-an-old-instance": _Case(
        "instance-link",
        functools.partial(_old_instance, "data/q/T@x/random.py"),
        (),
        "q/n",
    ),
    "kept-outside-every-output": _Case(
        "user-link",
        functools.partial(_old_instance, "lib/random.py"),
        (),
        "q/n",
        refused=_AT_THE_ROOT,
    ),
    "restored-by-a-cached-stage": _Case(
        "cached-link", _cached, (), "p/b", gone=("data/p/a",), refused=_AT_THE_ROOT
    ),
    "kept-by-a-cached-stage": _Case("cached-link", _cached, (), "p/b", refused=_AT_THE_ROOT),
}

# The file setuptools' editable finder maps ``gen_mod`` to, relative to the directory each
# command starts in, and the library a writer's first save imports, which reads a name from it,
# so a stand-in that runs none of gen_mod's code fails that import
_MAPPED_MODULE = "gen_mod.py"
_MAPPED_IMPORTER = "from gen_mod import VALUE\n"
# Why the run's pool refuses every suspect where the run removes the file setuptools maps
_MAPPED_GONE = "worker: exit 1: ModuleNotFoundError: No module named 'gen_mod'"

_FINDER_CASES = {
    "mapped-restored": _Case(
        "mapped-tracked",
        functools.partial(_mapped_tracked, "gen_mod.py"),
        _RESTORES,
        "p/use",
        cwd="src",
        gone=("src/gen_mod.py",),
    ),
    "mapped-kept": _Case(
        "mapped-tracked",
        functools.partial(_mapped_tracked, "gen_mod.py"),
        _RESTORES,
        "p/use",
        cwd="src",
    ),
    "mapped-bytecode-restored": _Case(
        "mapped-tracked-bytecode",
        functools.partial(_mapped_tracked, "gen_mod.pyc"),
        _RESTORES,
        "p/use",
        cwd="src",
        gone=("src/gen_mod.pyc",),
    ),
    "mapped-bytecode-kept": _Case(
        "mapped-tracked-bytecode",
        functools.partial(_mapped_tracked, "gen_mod.pyc"),
        _RESTORES,
        "p/use",
        cwd="src",
    ),
    "mapped-removed-with-an-old-instance": _Case(
        "mapped-instance-link",
        functools.partial(_mapped_old_instance, "../data/q/T@x/gen_mod.py"),
        (),
        "q/use",
        cwd="src",
        refused=_AT_THE_ROOT,
        failure=_MAPPED_GONE,
    ),
    "mapped-kept-outside-every-output": _Case(
        "mapped-user-link",
        functools.partial(_mapped_old_instance, "../lib/gen_mod.py"),
        (),
        "q/use",
        cwd="src",
        refused=_AT_THE_ROOT,
    ),
}

# p/gen writes the directory data/p/gen, holding gen_mod.py; p/use reads it and writes with a
# writer whose first save imports gen_ext
_GENERATED = """\
import dataclasses
import pathlib
from typing import Annotated, ClassVar

from pivot import Pipeline, directory, loaders, stage


@dataclasses.dataclass(frozen=True)
class Noted(loaders.Writer[str]):
    imports_on_save: ClassVar[frozenset[str]] = frozenset({"gen_ext"})

    def save(self, data: str, path: pathlib.Path) -> None:
        path.write_text(data)


@stage
def gen(raw: str) -> Annotated[dict[str, str], directory]:
    return {"gen_mod.py": "VALUE = 1\\n"}


@stage
def use(made: dict[str, str]) -> Annotated[str, Noted()]:
    return "".join(sorted(made))


with Pipeline("p") as pipeline:
    use(gen(pipeline.input("seed.txt")))
"""
_GENERATED_MODULE = "data/p/gen/gen_mod.py"

# The root's gen_mod.py, which wins a worker's lookup of gen_mod
_ROOT_GEN_MOD = (("gen_mod.py", "gen_mod"),)

# The cases of the probe's own lookups beside setuptools' editable finder, each with the file
# that finder maps ``gen_mod`` to, relative to the directory each command starts in, and the
# text of the library gen_ext a writer's first save imports
_PROBE_CASES: dict[str, tuple[str, str, _Case]] = {
    "kept-root-module-beside-a-restored-mapped-file": (
        "src/gen_mod.py",
        _MAPPED_IMPORTER,
        _Case(
            "root-and-mapped",
            _mapped_beside_root,
            _RESTORES,
            "p/use",
            gone=("src/gen_mod.py",),
            refused=_ROOT_GEN_MOD,
        ),
    ),
    "restored-root-module-beside-a-kept-mapped-file": (
        "src/gen_mod.py",
        _MAPPED_IMPORTER,
        _Case(
            "root-and-mapped",
            _mapped_beside_root,
            _RESTORES,
            "p/use",
            gone=("gen_mod.py",),
            refused=_ROOT_GEN_MOD,
        ),
    ),
    "kept-root-module-beside-a-kept-mapped-file": (
        "src/gen_mod.py",
        _MAPPED_IMPORTER,
        _Case("root-and-mapped", _mapped_beside_root, _RESTORES, "p/use", refused=_ROOT_GEN_MOD),
    ),
    "restored-mapped-package": (
        "src/gen_mod/__init__.py",
        "from gen_mod.sub import VALUE\n",
        _Case(
            "mapped-package",
            _mapped_package,
            _RESTORES,
            "p/use",
            gone=("src/gen_mod",),
            refused=_AT_THE_ROOT,
        ),
    ),
    "kept-mapped-package": (
        "src/gen_mod/__init__.py",
        "from gen_mod.sub import VALUE\n",
        _Case("mapped-package", _mapped_package, _RESTORES, "p/use", refused=_AT_THE_ROOT),
    ),
    "restored-mapped-output": (
        _GENERATED_MODULE,
        _MAPPED_IMPORTER,
        _Case(
            "edited-output",
            functools.partial(_mapped_output, True),
            (),
            "p/use",
            refused=_AT_THE_ROOT,
        ),
    ),
    "kept-mapped-output": (
        _GENERATED_MODULE,
        _MAPPED_IMPORTER,
        _Case(
            "cached-output",
            functools.partial(_mapped_output, False),
            (),
            "p/use",
            refused=_AT_THE_ROOT,
        ),
    ),
}

# The remote forms, by the commands clone B runs before the predictions: none, or its restore of
# p/gen's output from the remote's row
_REMOTE_FORMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "mapped-restored-from-the-remote": (),
    "mapped-kept-from-the-remote": (("repro", "p/gen", "--jsonl"),),
}

# The predictions of the remote forms: each `pivot repro` form; `pivot run p/use` reads no
# output of p/gen that the run restores
_REMOTE_SURFACES = ("dry_run", "dry_run_text", "explain", "leave_out")

# Each prediction that makes the pool's check: `repro --dry-run --json`, `repro --dry-run`,
# `repro --explain`, the leave-out dry run, `run --dry-run --json` and `run --explain`
_SURFACES = ("dry_run", "dry_run_text", "explain", "leave_out", "run_dry_run", "run_explain")

# The run each prediction predicts
_PREDICTS = {
    "dry_run": "repro",
    "dry_run_text": "repro",
    "explain": "repro",
    "leave_out": "leave_out",
    "run_dry_run": "run",
    "run_explain": "run",
}

_TEST = "test_each_prediction_refuses_where_its_run_refuses"
_FINDER_TEST = "test_each_prediction_answers_a_module_setuptools_maps_as_its_run_does"
_REMOTE_TEST = "test_each_prediction_reads_a_mapped_module_a_remote_row_restores"
_PROBE_TEST = "test_each_prediction_probes_what_its_run_probes_beside_a_mapped_module"
_SEARCH_TEST = "test_each_prediction_probes_generated_modules_on_the_workers_search_path"
_LOADER_TEST = "test_each_prediction_refuses_through_a_loader_of_src_as_its_run_does"
_EDITABLES_TEST = "test_each_prediction_probes_a_module_editables_maps_as_its_run_does"

# The rows that read each of ``_LISTED`` in the normal test job, not a part: setuptools' finder
# rows whose probe the run's writes change, the restore and the removal, each beside its control
_C_TEST_ROWS = frozenset(
    {
        f"{_FINDER_TEST}[mapped-restored]",
        f"{_FINDER_TEST}[mapped-kept]",
        f"{_FINDER_TEST}[mapped-removed-with-an-old-instance]",
        f"{_FINDER_TEST}[mapped-kept-outside-every-output]",
    }
)

# What a c-tests row reads: the dry run's JSON and text and `repro --explain`, each against
# `repro --json`, and the leave-out dry run against the leave-out run
_LISTED = ("dry_run", "dry_run_text", "explain", "leave_out")

# The predictions each other case reads in the normal test job, by the test's node name
_PARTS: dict[str, tuple[str, ...]] = {
    f"{_TEST}[restored-at-the-root]": ("dry_run", "run_explain"),
    f"{_TEST}[kept-at-the-root]": ("explain",),
    f"{_TEST}[restored-in-the-cwd]": ("dry_run_text", "run_dry_run"),
    f"{_TEST}[kept-in-the-cwd]": ("leave_out",),
    f"{_TEST}[restored-in-the-cwd-imported-by-workers]": ("explain",),
    f"{_TEST}[removed-with-an-old-instance]": ("leave_out", "explain"),
    f"{_TEST}[kept-outside-every-output]": ("dry_run",),
    f"{_TEST}[restored-by-a-cached-stage]": ("dry_run", "explain"),
    f"{_TEST}[kept-by-a-cached-stage]": ("dry_run_text",),
    f"{_FINDER_TEST}[mapped-bytecode-restored]": ("explain", "run_dry_run"),
    f"{_FINDER_TEST}[mapped-bytecode-kept]": ("dry_run",),
    f"{_REMOTE_TEST}[mapped-restored-from-the-remote]": ("dry_run", "leave_out"),
    f"{_REMOTE_TEST}[mapped-kept-from-the-remote]": ("explain",),
    f"{_PROBE_TEST}[kept-root-module-beside-a-restored-mapped-file]": ("dry_run", "run_explain"),
    f"{_PROBE_TEST}[restored-root-module-beside-a-kept-mapped-file]": ("explain", "leave_out"),
    f"{_PROBE_TEST}[kept-root-module-beside-a-kept-mapped-file]": ("dry_run_text",),
    f"{_PROBE_TEST}[restored-mapped-package]": ("dry_run_text", "run_dry_run"),
    f"{_PROBE_TEST}[kept-mapped-package]": ("explain",),
    f"{_PROBE_TEST}[restored-mapped-output]": ("dry_run", "leave_out"),
    f"{_PROBE_TEST}[kept-mapped-output]": ("run_explain",),
    f"{_SEARCH_TEST}[regular-link-restored]": ("dry_run",),
    f"{_SEARCH_TEST}[regular-link-kept]": ("explain",),
    f"{_SEARCH_TEST}[mapped-link-restored]": ("leave_out",),
    f"{_SEARCH_TEST}[mapped-link-kept]": ("dry_run_text",),
    f"{_SEARCH_TEST}[namespace-root-restored]": ("dry_run", "run_explain"),
    f"{_SEARCH_TEST}[namespace-root-kept]": ("explain",),
    f"{_SEARCH_TEST}[namespace-cwd-restored]": ("dry_run_text",),
    f"{_SEARCH_TEST}[namespace-cwd-kept]": ("leave_out",),
    f"{_SEARCH_TEST}[pythonpath-restored]": ("explain",),
    f"{_SEARCH_TEST}[pythonpath-kept]": ("dry_run",),
    f"{_SEARCH_TEST}[static-pth-restored]": ("leave_out", "run_dry_run"),
    f"{_SEARCH_TEST}[static-pth-kept]": ("dry_run_text",),
    f"{_LOADER_TEST}[a-source-loader-reading-its-file]": ("dry_run", "run_explain"),
    f"{_LOADER_TEST}[own-get-data]": ("explain", "leave_out"),
    f"{_LOADER_TEST}[get-data-calling-super]": ("dry_run_text", "run_dry_run"),
    f"{_LOADER_TEST}[source-to-code-calling-super]": ("explain",),
    f"{_LOADER_TEST}[a-bytecode-only-module]": ("dry_run",),
    f"{_LOADER_TEST}[an-extension-module]": ("leave_out",),
    f"{_LOADER_TEST}[own-get-code]": ("run_dry_run", "explain"),
    f"{_LOADER_TEST}[beartype-claws-form]": ("dry_run_text",),
    f"{_EDITABLES_TEST}[editables-mapped-restored]": ("dry_run", "explain"),
    f"{_EDITABLES_TEST}[editables-mapped-kept]": ("dry_run_text",),
}

# The full grid: each case, on every prediction
_FULL = [*_PARTS, *sorted(_C_TEST_ROWS)]

# The cases of the range PIVOT_DIFFERENTIAL_SEEDS names, which read every prediction
_SEEDED = helpers.seeded_cases(_FULL, [])


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> helpers.SharedProjects:
    return helpers.SharedProjects(tmp_path_factory, "hidden-dependency-projects")


def _surfaces(
    request: pytest.FixtureRequest, every: tuple[str, ...] = _SURFACES
) -> tuple[str, ...]:
    """The predictions the test of ``request`` reads: each of ``every``, its test's, where the
    range ``PIVOT_DIFFERENTIAL_SEEDS`` names takes its case, else each of ``_LISTED`` for a
    c-tests row (``_C_TEST_ROWS``), else its part (``_PARTS``)."""
    case = request.node.name
    if case in _SEEDED:
        return every
    return _LISTED if case in _C_TEST_ROWS else _PARTS[case]


def _command(case: _Case, surface: str) -> tuple[str, ...]:
    """The `pivot` command of prediction ``surface`` of ``case``'s run."""
    return {
        "dry_run": ("repro", *case.options, "--dry-run", "--json"),
        "dry_run_text": ("repro", *case.options, "--dry-run"),
        "explain": ("repro", *case.options, "--explain"),
        "leave_out": ("repro", "--all", "--keep-going", *case.options, "--dry-run", "--json"),
        "run_dry_run": ("run", case.stage, *case.options, "--dry-run", "--json"),
        "run_explain": ("run", case.stage, *case.options, "--explain"),
    }[surface]


def _run_command(case: _Case, run: str) -> tuple[str, ...]:
    """The `pivot` command of run ``run`` (of ``_PREDICTS``) of ``case``."""
    return {
        "repro": ("repro", *case.options, "--json"),
        "leave_out": ("repro", "--all", "--keep-going", *case.options, "--json"),
        "run": ("run", case.stage, *case.options, "--json"),
    }[run]


def _delete(path: pathlib.Path) -> None:
    """Delete the file, link or directory ``path``, a read-only one and its members included."""
    mode = stat.S_IMODE(path.parent.stat().st_mode)
    path.parent.chmod(mode | stat.S_IWUSR)
    try:
        if path.is_dir() and not path.is_symlink():
            for top, _dirs, _files in os.walk(path):
                os.chmod(top, stat.S_IRWXU)
            shutil.rmtree(path)
        else:
            path.unlink()
    finally:
        path.parent.chmod(mode)


def _replace(path: pathlib.Path, text: str) -> None:
    """Put a new file holding ``text`` in place of the file or link ``path`` in a directory that
    may be read-only, leaving the cache object it may link to as it is."""
    mode = stat.S_IMODE(path.parent.stat().st_mode)
    path.parent.chmod(mode | stat.S_IWUSR)
    try:
        path.unlink()
        path.write_text(text)
    finally:
        path.parent.chmod(mode)


def _copy(projects: helpers.SharedProjects, case: _Case, directory: pathlib.Path) -> pathlib.Path:
    """A copy in ``directory`` of ``case``'s project, each path of its ``gone`` deleted."""
    root, _ = projects.git_project(case.key, case.build, directory)
    for path in case.gone:
        _delete(root / path)
    return root


def _pivot(root: pathlib.Path, case: _Case, *args: str) -> subprocess.CompletedProcess[str]:
    """`pivot` with ``args`` in project ``root``, started in ``case``'s directory."""
    return helpers.run_pivot(root / case.cwd, agreement._home(root), *args)


def _error(proc: subprocess.CompletedProcess[str], root: pathlib.Path | None = None) -> str | None:
    """The error ``proc`` ended with, its words joined by single spaces: from the last line of
    its stderr that starts with ``Error: `` to its end; None where there is none. Where
    ``root``, the copy of the project ``proc`` ran in, is given, each path in it is named from
    ``<project>``, so the errors of two copies compare: a module a project file hides can be
    another file of the project, named by its absolute path."""
    lines = proc.stderr.splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("Error: ")]
    if not starts:
        return None
    error = " ".join(" ".join(lines[starts[-1] :]).split())
    if root is not None:
        for form in sorted({str(root), os.path.realpath(root)}, key=len, reverse=True):
            error = error.replace(form, "<project>")
    return error


def _refused(proc: subprocess.CompletedProcess[str]) -> list[tuple[str, str]]:
    """Each entry the error of ``proc`` names as hiding a module, with that module, sorted."""
    return sorted(re.findall(r"(\S+) would replace module '([^']+)'", _error(proc) or ""))


def _probe_failure(proc: subprocess.CompletedProcess[str]) -> str | None:
    """Why the error of ``proc`` refuses every suspect, as it names the probe's failure; None
    where it names none. The failure can hold parentheses of its own (a loader's reason does)."""
    named = re.search(
        r"a child process (?:imports|inherits) \((.*)\), so it refuses each one", _error(proc) or ""
    )
    return None if named is None else named[1]


def _decisions(surface: str, proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    """What prediction ``surface`` (``proc``) shows of each stage: its outcome and run key, and
    on the `--dry-run` text the words of its outcome."""
    if surface == "dry_run_text":
        words = "|".join(helpers.DRY_RUN_WORDS.values())
        return dict(re.findall(rf"^  ([^:\n]+): ({words}) \(", proc.stdout, re.MULTILINE))
    if surface in ("explain", "run_explain"):
        rows = agreement._text_rows(proc.stderr)
        return {name: (seen.outcome, seen.run_key) for name, seen in rows.items()}
    stages = cast("dict[str, dict[str, Any]]", json.loads(proc.stdout)["stages"])
    return {name: (row["outcome"], row["run_key"]) for name, row in stages.items()}


def _shown(surface: str, seen: agreement.Seen) -> Any:
    """What prediction ``surface`` shows of a stage its run decides as ``seen``."""
    if surface == "dry_run_text":
        return helpers.DRY_RUN_WORDS[seen.outcome]
    return (seen.outcome, seen.run_key)


def _assert_predicts(
    surface: str,
    predicted: subprocess.CompletedProcess[str],
    ran: subprocess.CompletedProcess[str],
    roots: tuple[pathlib.Path, pathlib.Path],
) -> None:
    """Prediction ``surface`` (``predicted``) ends as its run ``ran`` does, each in its own copy
    of the project (``roots``): where that run refuses, it refuses with the run's error; else it
    shows each stage that run decides with the run's outcome and run key. A run that fails a
    stage exits 1 with no error of its own, which a prediction shows as that stage's outcome."""
    refusal = _error(ran, roots[1])
    assert (predicted.returncode, _error(predicted, roots[0])) == (
        int(refusal is not None),
        refusal,
    ), (
        surface,
        predicted.stdout + predicted.stderr,
        ran.stderr,
    )
    if refusal is not None:
        assert ran.returncode == 1, ran.stdout + ran.stderr
        return
    decided = agreement._Ran(ran)
    shown = _decisions(surface, predicted)
    assert {name: shown.get(name) for name in decided} == {
        name: _shown(surface, seen) for name, seen in decided.items()
    }, (surface, predicted.stdout + predicted.stderr, ran.stdout)


def _agreed(roots: dict[str, pathlib.Path], case: _Case, surfaces: tuple[str, ...]) -> None:
    """Each prediction of ``surfaces``, made in ``roots["repro"]`` before any run, ends as the run
    it predicts, each run in its own copy of the project (``roots``, by run): refused in that
    run's words where its pool refuses to start, else with that run's outcome and run key for
    each stage. The `pivot repro` run refuses exactly ``case``'s entries, for its reason, and
    runs where it names none."""
    predicted = {
        surface: _pivot(roots["repro"], case, *_command(case, surface)) for surface in surfaces
    }
    assert [os.path.lexists(roots["repro"] / path) for path in case.gone] == [False] * len(
        case.gone
    ), "a prediction wrote in the project"

    ran = {run: _pivot(root, case, *_run_command(case, run)) for run, root in roots.items()}

    failure = _probe_failure(ran["repro"])
    assert (ran["repro"].returncode, _refused(ran["repro"])) == (
        int(bool(case.refused)),
        list(case.refused),
    ), ran["repro"].stdout + ran["repro"].stderr
    if case.failure_names is None:
        assert failure == case.failure, ran["repro"].stderr
    else:
        assert failure is not None and case.failure_names in failure, ran["repro"].stderr
    for surface, proc in predicted.items():
        run = _PREDICTS[surface]
        _assert_predicts(surface, proc, ran[run], (roots["repro"], roots[run]))


def _copies(
    projects: helpers.SharedProjects,
    case: _Case,
    directory: pathlib.Path,
    surfaces: tuple[str, ...],
) -> dict[str, pathlib.Path]:
    """A copy of ``case``'s project for each run ``surfaces`` predict, the `pivot repro` run's
    among them, by run."""
    return {
        run: _copy(projects, case, directory / run)
        for run in sorted({"repro", *(_PREDICTS[surface] for surface in surfaces)})
    }


@pytest.mark.parametrize("name", list(_CASES))
def test_each_prediction_refuses_where_its_run_refuses(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """The case's predictions end as the runs they predict (``_agreed``)."""
    case = _CASES[name]
    surfaces = _surfaces(request)
    _agreed(_copies(projects, case, tmp_path, surfaces), case, surfaces)


def _made_in_the_test(directory: pathlib.Path) -> None:
    """The build of a case whose test makes its project itself: none."""
    del directory


def _install_mapped_finder(
    monkeypatch: pytest.MonkeyPatch,
    directory: pathlib.Path,
    module: str,
    importer: str = _MAPPED_IMPORTER,
) -> None:
    """setuptools' editable finder, rendered by the installed setuptools, mapping ``gen_mod`` to
    ``module`` in the directory each command starts in, installed in every interpreter a command
    starts (``agreement._helper_setuptools_finder``), beside the library gen_ext, whose text is
    ``importer``."""
    agreement._helper_setuptools_finder(monkeypatch, directory, module)
    (directory / "startup" / "site-packages" / "gen_ext.py").write_text(importer)


@pytest.mark.parametrize("name", list(_FINDER_CASES))
def test_each_prediction_answers_a_module_setuptools_maps_as_its_run_does(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """setuptools' editable finder maps ``gen_mod`` to src/gen_mod where each command starts in
    src, and a writer's first save imports gen_ext, which reads VALUE from ``gen_mod``: a worker
    finds no entry of its path holding ``gen_mod`` and asks that finder. Where the start of
    `pivot repro --checkout-missing` restores the tracked src/gen_mod.py, a file of the working
    directory named like the module, or a tracked src/gen_mod.pyc with no source beside it, the
    run's probe of a worker runs it and the run goes on; each prediction's probe runs the file
    from its bytes, a bytecode file's header checked, in place of the finder's answer on the
    disk, which has none, and a stand-in that ran none of its code would fail that read. Where
    the start removes the file, an old instance's output that src/gen_mod.py links into, the
    run's probe fails on that import and its pool refuses every suspect; the root's random.py is
    one, as no probe runs without a suspect, so the removal would leave nothing to compare. Each
    prediction's probe fails the import as the run's does. Each control keeps the mapped file on
    the disk throughout. The restore and the removal, with their controls, are c-tests rows
    (``_C_TEST_ROWS``)."""
    _install_mapped_finder(monkeypatch, tmp_path, _MAPPED_MODULE)
    case = _FINDER_CASES[name]
    surfaces = _surfaces(request)
    _agreed(_copies(projects, case, tmp_path, surfaces), case, surfaces)


@pytest.mark.parametrize("name", list(_PROBE_CASES))
def test_each_prediction_probes_what_its_run_probes_beside_a_mapped_module(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """Each command starts at the project root, where a writer's first save imports gen_ext, and
    setuptools' editable finder maps ``gen_mod``; each prediction's probe loads what the run's
    probe loads.

    The root's gen_mod.py hides the module that finder maps to src/gen_mod.py, a stand-in whose
    import fails, so the pool refuses gen_mod.py. A probe loads no clean module in its place, as
    no entry of a worker's path holds one: the import goes on to the root's own file. Where the
    start of `pivot repro --checkout-missing` restores src/gen_mod.py, the run's probe still
    runs the root's file, not the restored stand-in; where it restores the root's gen_mod.py,
    the run's probe runs that restored file, not the stand-in the finder maps on the disk.

    That finder maps ``gen_mod`` to the package src/gen_mod, whose submodule sub gen_ext reads;
    where the start restores the package, the run's probe imports sub from the restored
    directory. Or it maps ``gen_mod`` to data/p/gen/gen_mod.py, the output of p/gen; where a
    stand-in took that file's place, the run restores the cached file at that path before p/use
    goes to a worker, and its probe runs the cached bytes. In those rows the root's random.py is
    a suspect, as no probe runs without one, and each run refuses it. Each control keeps the
    files on the disk as the run leaves them."""
    module, importer, case = _PROBE_CASES[name]
    _install_mapped_finder(monkeypatch, tmp_path, module, importer)
    surfaces = _surfaces(request)
    _agreed(_copies(projects, case, tmp_path, surfaces), case, surfaces)


class _RemoteMapped(NamedTuple):
    """A bucket holding the run-cache row of p/gen that clone A of the generated-module project
    ran and pushed with setuptools' editable finder of ``finder`` installed in each interpreter;
    and clone B, holding a root random.py, in which no command ran."""

    remote: buckets.Remote
    finder: pathlib.Path
    b: pathlib.Path


@pytest.fixture(scope="module")
def remote_mapped(
    tmp_path_factory: pytest.TempPathFactory, moto_services: dict[str, str]
) -> _RemoteMapped:
    """`_RemoteMapped`, made once for the module: no case writes to the bucket, whose rows a run
    only reads, nor to clone B, which a case copies; each case's commands run with the same
    finder, so p/gen's run key there is the one clone A pushed."""
    remote = buckets.s3_bucket(moto_services["s3"]).remote
    base = tmp_path_factory.mktemp("remote-mapped")
    with pytest.MonkeyPatch.context() as patch:
        for variable, value in remote.env.items():
            patch.setenv(variable, value)
        _install_mapped_finder(patch, base, _GENERATED_MODULE)
        clones = base / "clones"
        clones.mkdir()
        made = shared._clones(clones, remote, _GENERATED, {"data/raw/seed.txt": "seed\n"})
        helpers.ok(helpers.run_pivot(made.a, made.home, "repro", "p/gen", "--jsonl"))
        helpers.ok(helpers.run_pivot(made.a, made.home, "push", "--remote-run-cache"))
    agreement._configure(made.b, {"remote.run_cache": True})
    (made.b / "random.py").write_text("")
    return _RemoteMapped(remote, base, made.b)


@pytest.mark.parametrize("name", list(_REMOTE_FORMS))
def test_each_prediction_reads_a_mapped_module_a_remote_row_restores(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    remote_mapped: _RemoteMapped,
    name: str,
) -> None:
    """setuptools' editable finder maps ``gen_mod`` to data/p/gen/gen_mod.py, an output of p/gen,
    which clone A ran and pushed with its run-cache row (``remote_mapped``); p/use, which reads
    it, writes with a writer whose first save imports gen_ext, which imports ``gen_mod``. In a
    copy of clone B, with the remote run cache on, the run restores p/gen's output from the
    remote's row before p/use goes to a worker, so the run's probe of a worker runs gen_mod.py,
    whose object only the remote holds; each prediction's probe gets its bytes read from the
    remote. The root's random.py is a suspect, so a probe runs, and each run refuses it. The
    control's copy restored p/gen's output before the predictions."""
    for variable, value in remote_mapped.remote.env.items():
        monkeypatch.setenv(variable, value)
    _install_mapped_finder(monkeypatch, remote_mapped.finder, _GENERATED_MODULE)
    project = tmp_path / "clone" / "project"
    project.parent.mkdir()
    helpers.copy_tree(remote_mapped.b, project)
    for args in _REMOTE_FORMS[name]:
        helpers.ok(helpers.run_pivot(project, agreement._home(project), *args))
    case = _Case("", _made_in_the_test, (), "p/use", refused=_AT_THE_ROOT)
    surfaces = _surfaces(request, _REMOTE_SURFACES)
    roots = dict[str, pathlib.Path]()
    for run in sorted({"repro", *(_PREDICTS[surface] for surface in surfaces)}):
        roots[run] = tmp_path / run / "project"
        shutil.copytree(project, roots[run], symlinks=True)
    assert os.path.lexists(roots["repro"] / _GENERATED_MODULE) == bool(_REMOTE_FORMS[name])
    _agreed(roots, case, surfaces)


_SEARCH_CASES = {
    f"{kind}-{state}": (kind, state == "restored")
    for kind in (
        "regular-link",
        "mapped-link",
        "namespace-root",
        "namespace-cwd",
        "pythonpath",
        "static-pth",
    )
    for state in ("restored", "kept")
}


def _search_project(kind: str, edited: bool, directory: pathlib.Path) -> None:
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    source = _GENERATED.replace('"VALUE = 1\\n"', '"import colorsys\\nVALUE = 1\\n"')
    (root / "pipeline.py").write_text(source)
    agreement._seed(root, "p/gen")
    generated = root / _GENERATED_MODULE
    if kind in ("regular-link", "mapped-link"):
        package = root / ("pkgc" if kind == "regular-link" else "src/gen_mod")
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "values.py").symlink_to(os.path.relpath(generated, package))
    elif kind in ("namespace-root", "namespace-cwd"):
        package = root / ("gen" if kind == "namespace-root" else "sub/gen")
        package.mkdir(parents=True)
        (package / "values.py").symlink_to(os.path.relpath(generated, package))
    else:
        (root / "src").mkdir()
        (root / "src" / "srcmod.py").symlink_to(os.path.relpath(generated, root / "src"))
        if kind == "static-pth":
            (root / "install").mkdir()
            (root / "install" / "project.pth").write_text("../src\n")
    (root / "colorsys.py").write_text("")
    if edited:
        _replace(generated, "VALUE = 1\n")


def _search_startup(monkeypatch: pytest.MonkeyPatch, directory: pathlib.Path, kind: str) -> None:
    importer = {
        "regular-link": "import pkgc.values\n",
        "mapped-link": "import gen_mod.values\n",
        "namespace-root": "import gen.values\n",
        "namespace-cwd": "import gen.values\n",
        "pythonpath": "import srcmod\n",
        "static-pth": "import srcmod\n",
    }[kind]
    if kind == "mapped-link":
        _install_mapped_finder(monkeypatch, directory, "src/gen_mod/__init__.py", importer)
        return
    library = directory / "library"
    library.mkdir()
    (library / "gen_ext.py").write_text(importer)
    text = "import os\nimport sys\n" + f"sys.path.append({str(library)!r})\n"
    if kind == "pythonpath":
        held = os.environ.get("PYTHONPATH")
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([held, "src"]) if held else "src")
    elif kind == "static-pth":
        text += 'import site\nsite.addsitedir(os.path.join(os.getcwd(), "install"))\n'
    elif kind == "namespace-cwd":
        text += "sys.path.append(os.getcwd())\n"
    agreement._finder_startup(monkeypatch, directory, text)


@pytest.mark.parametrize("name", list(_SEARCH_CASES))
def test_each_prediction_probes_generated_modules_on_the_workers_search_path(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """The generated module, which a cached stage restores, is reached through a link in one of
    six search path entry kinds: a regular package at the root (``regular-link``), a package
    setuptools' finder maps (``mapped-link``), a namespace package at the root
    (``namespace-root``) or in the working directory (``namespace-cwd``), a ``PYTHONPATH`` entry
    (``pythonpath``), and a directory a static ``.pth`` file adds (``static-pth``). Only the
    generated module imports colorsys, so the refusal depends on the bytes the cached stage
    restores, not on the probe's ordinary startup imports."""
    kind, edited = _SEARCH_CASES[name]
    _search_startup(monkeypatch, tmp_path, kind)
    case = _Case(
        name,
        functools.partial(_search_project, kind, edited),
        (),
        "p/use",
        cwd="sub" if kind == "namespace-cwd" else ".",
        refused=(("colorsys.py", "colorsys"),),
    )
    surfaces = _surfaces(request)
    _agreed(_copies(projects, case, tmp_path, surfaces), case, surfaces)


# The loader rows of the pool's check: the loader of src's `.py` files, what else src holds,
# which gen_ext imports beside srcmod, and the read of its own each probe names, if any
_LOADER_CASES: dict[str, tuple[str, str, str | None]] = {
    "a-source-loader-reading-its-file": ("Opening", "", "get_data"),
    "own-get-data": ("OwnData", "", "get_data"),
    "get-data-calling-super": ("SuperData", "", "get_data"),
    "own-get-code": ("OwnCode", "", "get_code"),
    "beartype-claws-form": ("Beartype", "", None),
    "source-to-code-calling-super": ("Transforming", "", None),
    "a-bytecode-only-module": ("SourceFileLoader", "bytecode", None),
    "an-extension-module": ("SourceFileLoader", "extension", None),
}


def _loader_project(extra: str, directory: pathlib.Path) -> None:
    """`_search_project`'s ``pythonpath`` kind, the generated module edited so the run restores
    it, beside src's bytecode-only module vr_bc (``bytecode``) or a copy of xxhash's extension
    module `_xxhash` (``extension``)."""
    _search_project("pythonpath", True, directory)
    src = directory / "project" / "src"
    if extra == "bytecode":
        source = directory / "vr_bc.py"
        source.write_text("VALUE = 1\n")
        py_compile.compile(str(source), cfile=str(src / "vr_bc.pyc"), doraise=True)
        source.unlink()
    elif extra == "extension":
        found = importlib.util.find_spec("xxhash._xxhash")
        assert found is not None and found.origin is not None
        shutil.copyfile(found.origin, src / pathlib.Path(found.origin).name)


def _loader_startup(
    monkeypatch: pytest.MonkeyPatch, directory: pathlib.Path, loader: str, extra: str
) -> None:
    """`_search_startup`'s ``pythonpath`` kind, with gen_ext also importing src's ``extra``
    module, and `tests.test_restored_load._LOADER_HOOK` taking src: the relative ``PYTHONPATH``
    entry, resolved as it is against the directory each interpreter starts in, the root of that
    command's copy of the project, so Pivot's own source is never taken."""
    importer = (
        "import srcmod\n"
        + {
            "": "",
            "bytecode": "import vr_bc\n",
            "extension": "import _xxhash\n",
        }[extra]
    )
    library = directory / "library"
    library.mkdir()
    (library / "gen_ext.py").write_text(importer)
    held = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([held, "src"]) if held else "src")
    startup = directory / "startup"
    startup.mkdir()
    (startup / "vr_loaders.py").write_text(restored_rows._LOADERS)
    text = f"import sys\nsys.path.append({str(library)!r})\n"
    agreement._finder_startup(
        monkeypatch,
        directory,
        text + restored_rows._LOADER_HOOK.format(taken=("src",), loader=loader),
    )


@pytest.mark.parametrize("name", list(_LOADER_CASES))
def test_each_prediction_refuses_through_a_loader_of_src_as_its_run_does(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """Every interpreter loads src's `.py` files with a loader of a path hook's table, and a
    worker imports srcmod there, a link to the generated module, which a cached stage restores
    with bytes that import colorsys, which the root's colorsys.py hides. Where the loader's class
    takes `get_data` from elsewhere than Python's own file loaders, even through `super()`, the
    probe of the run and of each prediction ends at the module, naming it, the loader and why,
    and the pool refuses colorsys.py with that reason. Under a loader whose `source_to_code`
    calls `super()`, and beside a bytecode-only module or an extension module that Python's own
    loaders of that table load, each prediction's probe runs the restored bytes as the run's
    does, and each run refuses colorsys.py alone."""
    loader, extra, bypassed = _LOADER_CASES[name]
    _loader_startup(monkeypatch, tmp_path, loader, extra)
    case = _Case(
        f"loader-{extra or 'plain'}",
        functools.partial(_loader_project, extra),
        (),
        "p/use",
        refused=(("colorsys.py", "colorsys"),),
        failure_names=None
        if bypassed is None
        else restored_rows._helper_unmodelled("srcmod", loader, bypassed).removeprefix(
            "module 'srcmod' "
        ),
    )
    surfaces = _surfaces(request)
    _agreed(_copies(projects, case, tmp_path, surfaces), case, surfaces)


def _editables_tracked(directory: pathlib.Path) -> None:
    """`_mapped_tracked`'s project, its tracked src/gen_mod.py importing colorsys, which the
    root's colorsys.py hides."""
    root, _ = helpers.git_project(directory)
    _seed_file(root)
    (root / "pipeline.py").write_text(agreement._FINDER_WRITER)
    source = root / "src" / "gen_mod.py"
    source.parent.mkdir()
    source.write_text("import colorsys\n" + agreement._FINDER_BODY)
    helpers.ok(agreement._cli(root, "track", "src/gen_mod.py"))
    (root / "colorsys.py").write_text("")


_EDITABLES_CASES = {
    "editables-mapped-restored": _Case(
        "editables-tracked",
        _editables_tracked,
        _RESTORES,
        "p/use",
        cwd="src",
        gone=("src/gen_mod.py",),
        refused=(("colorsys.py", "colorsys"),),
    ),
    "editables-mapped-kept": _Case(
        "editables-tracked",
        _editables_tracked,
        _RESTORES,
        "p/use",
        cwd="src",
        refused=(("colorsys.py", "colorsys"),),
    ),
}


@pytest.mark.parametrize("name", list(_EDITABLES_CASES))
def test_each_prediction_probes_a_module_editables_maps_as_its_run_does(
    tmp_path: pathlib.Path,
    projects: helpers.SharedProjects,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    name: str,
) -> None:
    """The `editables` package's finder (a hatchling editable install) maps ``gen_mod`` to
    src/gen_mod.py where each command starts in src, and a writer's first save imports gen_ext,
    which reads VALUE from ``gen_mod``, whose file imports colorsys, which the root's colorsys.py
    hides. Where the start of `pivot repro --checkout-missing` restores src/gen_mod.py, the
    run's probe runs it and its pool refuses colorsys.py; each prediction's probe runs the
    restored bytes through the loader that finder makes, asked as it is, and refuses as the run
    does. The control keeps the file on the disk."""
    agreement._helper_editables_finder(monkeypatch, tmp_path, _MAPPED_MODULE)
    (tmp_path / "startup" / "site-packages" / "gen_ext.py").write_text(_MAPPED_IMPORTER)
    case = _EDITABLES_CASES[name]
    surfaces = _surfaces(request)
    _agreed(_copies(projects, case, tmp_path, surfaces), case, surfaces)


def test_hidden_dependency_prediction_parts_cover_every_surface() -> None:
    """Each part (``_PARTS``) names a case of a test of this module and is a part of that test's
    predictions, and between them the parts hold each prediction. Each other case is a c-tests
    row (``_C_TEST_ROWS``), which reads each of ``_LISTED``, its test's. A set
    ``PIVOT_DIFFERENTIAL_SEEDS`` names cases of the full grid."""
    tests = {
        test_each_prediction_refuses_where_its_run_refuses.__name__: (_CASES, _SURFACES),
        test_each_prediction_answers_a_module_setuptools_maps_as_its_run_does.__name__: (
            _FINDER_CASES,
            _SURFACES,
        ),
        test_each_prediction_reads_a_mapped_module_a_remote_row_restores.__name__: (
            _REMOTE_FORMS,
            _REMOTE_SURFACES,
        ),
        test_each_prediction_probes_what_its_run_probes_beside_a_mapped_module.__name__: (
            _PROBE_CASES,
            _SURFACES,
        ),
        test_each_prediction_probes_generated_modules_on_the_workers_search_path.__name__: (
            _SEARCH_CASES,
            _SURFACES,
        ),
        test_each_prediction_refuses_through_a_loader_of_src_as_its_run_does.__name__: (
            _LOADER_CASES,
            _SURFACES,
        ),
        test_each_prediction_probes_a_module_editables_maps_as_its_run_does.__name__: (
            _EDITABLES_CASES,
            _SURFACES,
        ),
    }
    outside = helpers.seeded_range_outside(_FULL)
    held = set[str]()

    for case, part in _PARTS.items():
        test, _, _ = case.partition("[")
        assert part and set(part) <= set(tests[test][1]), case
        held |= set(part)
    for case in _C_TEST_ROWS:
        test, _, _ = case.partition("[")
        assert set(_LISTED) <= set(tests[test][1]), case

    assert set(_PARTS).isdisjoint(_C_TEST_ROWS)
    assert set(_PARTS) | _C_TEST_ROWS == {
        f"{test}[{name}]" for test, (cases, _every) in tests.items() for name in cases
    }
    assert sorted(_FULL) == sorted(set(_PARTS) | _C_TEST_ROWS)
    assert held == set(_SURFACES)
    assert outside is None, outside


def test_a_working_directory_the_run_deletes_refuses_no_prediction(
    set_project_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The walk's view at the run's pool start removes the working directory: the run's pool
    start fails as `os.getcwd()` fails in a deleted directory, and the run fails the stage that
    met it and refuses nothing, so the prediction's check returns, refusing nothing."""
    sub = set_project_root / "sub"
    sub.mkdir()
    monkeypatch.chdir(sub)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    view = workspace.Foreseen.empty()
    view.remove([sub])

    assert (
        cli_helpers.refuse_as_the_pool_start(
            compose.Pipeline("p"), status.no_walk()._replace(pool_start=view)
        )
        is None
    )


@pytest.mark.parametrize("number", [errno.EACCES, errno.ENOSPC])
def test_an_extension_preparation_error_is_not_a_successful_prediction(
    set_project_root: pathlib.Path,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    number: int,
) -> None:
    """The run makes no private copy; a failure to prepare one must not erase its pool check."""
    root = set_project_root
    monkeypatch.chdir(root)
    monkeypatch.syspath_prepend(str(root))
    (root / "random.py").write_text("")
    mapped = tmp_path / "mapped" / "_xxhash.so"
    editable_finders.install_setuptools(
        monkeypatch, "preparation", {"_xxhash": str(mapped.with_suffix(""))}
    )
    published = cache.Published(tmp_path / "cache")
    assert published.cache_dir is not None
    key = "1234567890abcdef"
    held = cache.get_cache_path(published.cache_dir, key)
    held.parent.mkdir(parents=True)
    held.write_bytes(b"extension bytes are not loaded before preparation")
    view = workspace.Foreseen.empty()
    view.restore(
        mapped,
        restore_record.Restored(
            pivot_types.FileHash(hash=key, isexec=False), None, size=held.stat().st_size
        ),
    )
    error = OSError(number, os.strerror(number))
    mocker.patch.object(tempfile, "TemporaryDirectory", autospec=True, side_effect=error)
    if hasattr(os, "memfd_create"):
        mocker.patch.object(os, "memfd_create", autospec=True, side_effect=error)
    walked = status.no_walk()._replace(pool_start=view, stores=lock.ForeseenStores(published, view))

    with pytest.raises(OSError) as caught:
        cli_helpers.refuse_as_the_pool_start(compose.Pipeline("p"), walked)

    assert caught.value is error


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
    full: the hidden-dependency check itself takes no lookup so."""
    settled_around_a_note(_SETTLED)

    assert fact_check.compared >= 1, "check mode compared no lookup taken by its facts"
