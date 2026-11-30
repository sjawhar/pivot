# pyright: reportImplicitStringConcatenation=false

"""Runtime-import contracts exercised through the installed ``pivot`` CLI and shipped docs."""

import pathlib
import subprocess

import pytest
import yaml
from tests import helpers

from pivot.storage import cache

_REPO = pathlib.Path(__file__).resolve().parents[4]
_UNCOVERED = "imported user modules its fingerprint does not cover"
_LIB = {"helpers/__init__.py": "", "helpers/lib.py": "VALUE = 1\n"}


def _flat(result: subprocess.CompletedProcess[str]) -> str:
    return " ".join((result.stdout + result.stderr).split())


def _project(tmp_path: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    home = tmp_path / "home"
    project = tmp_path / "project"
    for rel, text in {**files, "data/raw/lines.txt": "a\nb\nc\n"}.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    init = helpers.run_pivot(project, home, "init")
    assert init.returncode == 0, init.stdout + init.stderr
    return project


def _output(project: pathlib.Path) -> str:
    return next((project / "data" / "t").iterdir()).read_text()


def _edit_lib(project: pathlib.Path) -> None:
    (project / "helpers" / "lib.py").write_text("VALUE = 100\n")


# D1 -------------------------------------------------------------------------------------------

_NO_FINGERPRINT = """\
{module_import}from pivot import Pipeline, no_fingerprint, stage


@stage
@no_fingerprint(code_deps=["helpers/lib.py"])
def count(text: str) -> dict:
    from helpers.lib import VALUE
    return {{"v": VALUE + len(text.splitlines())}}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


@pytest.mark.parametrize(
    "module_import",
    [
        pytest.param("", id="not-loaded-at-discovery"),
        pytest.param("import helpers.lib\n", id="loaded"),
    ],
)
def test_d1_no_fingerprint_stage_with_body_import_is_reused(
    tmp_path: pathlib.Path, module_import: str
) -> None:
    """A `@no_fingerprint(code_deps=[...])` stage tracks its declared files, not its imports.
    It reuses unchanged outputs and reruns after a declared file changes."""
    home = tmp_path / "home"
    project = _project(
        tmp_path, {**_LIB, "pipeline.py": _NO_FINGERPRINT.format(module_import=module_import)}
    )

    first = helpers.run_pivot(project, home, "repro")
    assert first.returncode == 0, first.stdout + first.stderr
    assert _UNCOVERED not in _flat(first)
    again = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "cached"' in again.stdout, again.stdout
    verify = helpers.run_pivot(project, home, "verify")
    assert verify.returncode == 0, verify.stdout + verify.stderr
    _edit_lib(project)

    edited = helpers.run_pivot(project, home, "repro", "--json")

    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


# D2 -------------------------------------------------------------------------------------------

_READER = """\
import dataclasses
import pathlib

from pivot import loaders


@dataclasses.dataclass(frozen=True)
class Scaled(loaders.Reader[int]):
    def load(self, path: pathlib.Path) -> int:
        from helpers import lib
        return len(path.read_text().splitlines()) * lib.VALUE
"""

_READER_PIPELINE = """\
import helpers.lib
from helpers.myloader import Scaled
from pivot import Pipeline, stage


@stage
def count(n: int) -> dict:
    return {"v": n}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=int, format=Scaled()))
"""

_WRITER = """\
import dataclasses
import pathlib

from pivot import loaders


@dataclasses.dataclass(frozen=True)
class Scaled(loaders.Writer[int]):
    def save(self, data: int, path: pathlib.Path) -> None:
        from helpers import lib
        path.write_text(f"{data * lib.VALUE}\\n")
"""

_WRITER_PIPELINE = """\
from typing import Annotated

import helpers.lib
from helpers.myloader import Scaled
from pivot import Pipeline, stage


@stage
def count(text: str) -> Annotated[int, Scaled()]:
    return len(text.splitlines())


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


@pytest.mark.parametrize(
    ("loader", "pipeline", "after_edit"),
    [
        pytest.param(_READER, _READER_PIPELINE, "v: 300\n", id="reader-load"),
        pytest.param(_WRITER, _WRITER_PIPELINE, "300\n", id="writer-save"),
    ],
)
def test_d2_user_loader_body_import_of_loaded_module_is_covered(
    tmp_path: pathlib.Path, loader: str, pipeline: str, after_edit: str
) -> None:
    """A user loader's loaded body import is covered by the loader manifest, so it emits no
    uncovered-import warning, reuses unchanged output, and reruns when its module changes."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "helpers/myloader.py": loader, "pipeline.py": pipeline})

    first = helpers.run_pivot(project, home, "repro")
    assert first.returncode == 0, first.stdout + first.stderr
    assert _UNCOVERED not in _flat(first)
    again = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "cached"' in again.stdout, again.stdout
    verify = helpers.run_pivot(project, home, "verify")
    assert verify.returncode == 0, verify.stdout + verify.stderr
    _edit_lib(project)

    edited = helpers.run_pivot(project, home, "repro", "--json")

    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert _output(project) == after_edit


# D3 -------------------------------------------------------------------------------------------

_RUNTIME_IMPORT = """\
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    scope = {}
    exec("import helpers.lib as loaded", scope)
    return {"v": scope["loaded"].VALUE + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def test_d3_commit_after_a_flagged_committing_repro_is_described(tmp_path: pathlib.Path) -> None:
    """A `pivot commit` after a flagged `repro` preserves the mark, so an edit to the dynamically
    imported module reruns the stage instead of restoring a stale result."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    committed = helpers.run_pivot(project, home, "commit")
    assert committed.returncode == 0, committed.stdout + committed.stderr
    _edit_lib(project)

    edited = helpers.run_pivot(project, home, "repro", "--json")

    if '"stage": "t/count", "status": "ran"' in edited.stdout:
        assert yaml.safe_load(_output(project))["v"] == 103
        return
    for doc in ("concepts", "architecture"):
        text = " ".join((_REPO / "docs" / doc / "fingerprinting.md").read_text().split())
        assert "`pivot repro` without `--no-commit`" not in text, (
            f"{doc}: that remedy does not help"
        )


# The stage's code edited so its static fingerprint changes; the output is then 14.
_RUNTIME_IMPORT_EDITED = _RUNTIME_IMPORT.replace(
    "len(text.splitlines())", "len(text.splitlines()) + 10"
)


def _lock_path(project: pathlib.Path) -> pathlib.Path:
    return project / ".pivot" / "stages" / "t" / "count.lock"


def _place_output_by_hand(project: pathlib.Path, text: str) -> None:
    output = project / "data" / "t" / "count.yaml"
    output.unlink()  # a committed output links to a read-only cache object
    output.write_text(text)


def test_d3_hand_commit_after_a_code_edit_over_a_flagged_lock_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """Outputs placed by hand, committed after an edit to the stage's code over a flagged lock: the
    fingerprint never sees the runtime import, and the lock's mark was set for other code, so a
    commit has no mark to record, and the bare fingerprint would let an edit to the imported module
    serve the hand-placed output as cached. `pivot commit`, named or bare, refuses the stage,
    naming it, and leaves its lock as it was; `pivot repro`, as the refusal says, runs it."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    lock_before = _lock_path(project).read_bytes()
    (project / "pipeline.py").write_text(_RUNTIME_IMPORT_EDITED)
    _place_output_by_hand(project, "v: 14\n")

    named = helpers.run_pivot(project, home, "commit", "t/count")
    bare = helpers.run_pivot(project, home, "commit")

    for result in (named, bare):
        assert result.returncode == 1, result.stdout + result.stderr
        message = _flat(result)
        assert "Stage 't/count': its code changed since the run its lock" in message, message
        assert "would drop that mark; run it again — skipping" in message, message
    assert _lock_path(project).read_bytes() == lock_before
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 14


def test_d3_bare_commit_of_a_runs_own_outputs_after_a_code_edit_over_a_flagged_lock_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """A flagged committing `repro`, an edit to the stage's code, then a bare `pivot commit` with
    the outputs as that run wrote them: the commit would record them against the code on disk now,
    the "trust me" path, with no source for the mark. It refuses the stage, naming it, and leaves
    the lock as it was; `pivot repro` then runs the stage, and an edit to the imported module
    reruns it again instead of serving the old value as cached."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    lock_before = _lock_path(project).read_bytes()
    (project / "pipeline.py").write_text(_RUNTIME_IMPORT_EDITED)

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its lock" in message, message
    assert _lock_path(project).read_bytes() == lock_before
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 14
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 113


def _assert_committed_the_output_on_disk(
    result: subprocess.CompletedProcess[str], project: pathlib.Path
) -> None:
    """`pivot commit` recorded `t/count`: it says so, and its lock records the output on disk."""
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Committed 1 stage(s): t/count" in _flat(result), _flat(result)
    file_hash, _ = cache.hash_file(project / "data" / "t" / "count.yaml", None)
    outs = yaml.safe_load(_lock_path(project).read_text())["outs"]
    assert [out["hash"] for out in outs] == [file_hash], outs


def test_d3_hand_commit_over_a_flagged_lock_of_the_same_code_keeps_the_mark(
    tmp_path: pathlib.Path,
) -> None:
    """With the stage's code unchanged since the flagged run, outputs placed by hand commit, the
    lock keeps that run's mark, and an edit to the imported module reruns the stage."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    _place_output_by_hand(project, "v: 0\n")

    committed = helpers.run_pivot(project, home, "commit")

    _assert_committed_the_output_on_disk(committed, project)
    assert "uncovered-import:helpers" in _lock_path(project).read_text()
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


def test_d3_hand_commit_after_a_flagged_no_commit_run_keeps_its_mark(
    tmp_path: pathlib.Path,
) -> None:
    """A flagged `repro --no-commit` writes no lock; its record holds the mark. Outputs edited by
    hand since are not that run's, but the run's code is the code on disk now, so the commit keeps
    the record's mark, and an edit to the imported module reruns the stage."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    assert not _lock_path(project).exists()
    _place_output_by_hand(project, "v: 0\n")

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 0, committed.stdout + committed.stderr
    assert "uncovered-import:helpers" in _lock_path(project).read_text()
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


def test_d3_hand_commit_after_a_code_edit_over_a_flagged_no_commit_run_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """The record of a flagged `repro --no-commit` holds the only mark, set for code since edited:
    the commit of outputs placed by hand has no mark to record, so it refuses the stage, naming it,
    and writes no lock; `pivot repro` then runs it."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    (project / "pipeline.py").write_text(_RUNTIME_IMPORT_EDITED)
    _place_output_by_hand(project, "v: 14\n")

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its --no-commit record" in message
    assert "would drop that mark; run it again — skipping" in message, message
    assert not _lock_path(project).exists()
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 14


# The same stage reading the module through a static import, which the walk covers.
_STATIC_IMPORT = """\
import helpers.lib
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    return {"v": helpers.lib.VALUE + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def test_d3_hand_commit_over_a_lock_of_the_code_now_ignores_a_stale_record_of_other_code(
    tmp_path: pathlib.Path,
) -> None:
    """A run of the static import writes an unmarked lock. A flagged `repro --no-commit` of the
    runtime import leaves a marked record; back on the static import, `pivot repro` skips the stage
    from its lock and leaves that record. The lock is of the code on disk now and decides its
    marks, so outputs placed by hand commit without the stale record's mark, and an edit to the
    module, which the walk covers, still reruns the stage."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _STATIC_IMPORT})
    first = helpers.run_pivot(project, home, "repro")
    assert first.returncode == 0, first.stdout + first.stderr
    assert _UNCOVERED not in _flat(first)
    (project / "pipeline.py").write_text(_RUNTIME_IMPORT)
    flagged = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    (project / "pipeline.py").write_text(_STATIC_IMPORT)
    skipped = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "cached"' in skipped.stdout, skipped.stdout
    _place_output_by_hand(project, "v: 0\n")

    committed = helpers.run_pivot(project, home, "commit")

    _assert_committed_the_output_on_disk(committed, project)
    assert "uncovered-import:" not in _lock_path(project).read_text()
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


def test_d3_hand_commit_over_a_flagged_lock_beside_a_record_of_the_code_now_commits(
    tmp_path: pathlib.Path,
) -> None:
    """The warning's fix applied (the module imported statically and read by name), then a
    `repro --no-commit` of that code: its record speaks for a run of the code on disk now, which
    imported nothing the fingerprint misses. Outputs placed by hand commit without the old lock's
    mark, and an edit to the module, which the walk now covers, reruns the stage."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    (project / "pipeline.py").write_text(_STATIC_IMPORT)
    fixed = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    assert _UNCOVERED not in _flat(fixed)
    _place_output_by_hand(project, "v: 0\n")

    committed = helpers.run_pivot(project, home, "commit")

    _assert_committed_the_output_on_disk(committed, project)
    assert "uncovered-import:" not in _lock_path(project).read_text()
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


def test_d3_hand_commit_over_a_flagged_lock_beside_a_flagged_record_of_the_code_now_keeps_it(
    tmp_path: pathlib.Path,
) -> None:
    """An edit that keeps the runtime import, then a flagged `repro --no-commit` of it: the record
    speaks for a run of the code on disk now and holds its mark. Outputs placed by hand commit with
    that mark, and an edit to the imported module reruns the stage."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    (project / "pipeline.py").write_text(_RUNTIME_IMPORT_EDITED)
    again = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert _UNCOVERED in _flat(again), again.stdout + again.stderr
    _place_output_by_hand(project, "v: 99\n")

    committed = helpers.run_pivot(project, home, "commit")

    _assert_committed_the_output_on_disk(committed, project)
    assert "uncovered-import:helpers" in _lock_path(project).read_text()
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 113


# The stage imports the module at run time only for an input that starts with `use`.
_IMPORT_FOR_USE = """\
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    value = 0
    if text.startswith("use"):
        scope = {}
        exec("import helpers.lib as loaded", scope)
        value = scope["loaded"].VALUE
    return {"v": value + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def test_d3_hand_commit_beside_a_record_of_the_code_now_on_other_inputs_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """Which modules a run imports can depend on its inputs. A run on `use…` marks the lock; after
    an edit to the stage's code, a `repro --no-commit` on other inputs imports nothing and leaves an
    unmarked record of the code now. Back on `use…`, that record does not speak for the inputs now,
    so the commit of outputs placed by hand is refused and the lock keeps its mark; `pivot repro`
    then runs the stage, and an edit to the module reruns it again."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _IMPORT_FOR_USE})
    lines = project / "data" / "raw" / "lines.txt"
    lines.write_text("use\nb\nc\n")
    flagged = helpers.run_pivot(project, home, "repro")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    lock_before = _lock_path(project).read_bytes()
    (project / "pipeline.py").write_text(
        _IMPORT_FOR_USE.replace("len(text.splitlines())}", "len(text.splitlines()) + 10}")
    )
    lines.write_text("a\nb\nc\n")
    other = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert other.returncode == 0, other.stdout + other.stderr
    assert _UNCOVERED not in _flat(other)
    lines.write_text("use\nb\nc\n")
    _place_output_by_hand(project, "v: 14\n")

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its lock" in message, message
    assert _lock_path(project).read_bytes() == lock_before
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 14
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 113


def test_d3_hand_commit_over_a_lock_of_the_code_now_on_other_inputs_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """A lock of the code now speaks only for the inputs it ran on. A run on `a…` imports nothing
    and writes an unmarked lock; after an edit, a `repro --no-commit` on `use…` imports the module
    and leaves a marked record of that code. Back on the first code but still on `use…`, neither
    the lock nor the record speaks for the code and the inputs now, so outputs placed by hand are
    refused, and `pivot repro` then runs the stage and takes the import."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _IMPORT_FOR_USE})
    first = helpers.run_pivot(project, home, "repro")
    assert first.returncode == 0, first.stdout + first.stderr
    assert _UNCOVERED not in _flat(first)
    (project / "pipeline.py").write_text(
        _IMPORT_FOR_USE.replace("len(text.splitlines())}", "len(text.splitlines()) + 10}")
    )
    (project / "data" / "raw" / "lines.txt").write_text("use\nb\nc\n")
    other = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert _UNCOVERED in _flat(other), other.stdout + other.stderr
    (project / "pipeline.py").write_text(_IMPORT_FOR_USE)
    _place_output_by_hand(project, "v: 4\n")

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its --no-commit record" in message
    _edit_lib(project)
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


def test_d3_hand_commit_over_a_flagged_lock_of_the_code_now_on_other_inputs_keeps_its_mark(
    tmp_path: pathlib.Path,
) -> None:
    """A flagged lock of the code now, then only an input changed, and outputs placed by hand: the
    lock does not speak for the inputs now, but the commit carries its mark, so the stage reruns
    anyway. The commit goes through with the mark, and an edit to the module reruns the stage."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _RUNTIME_IMPORT})
    flagged = helpers.run_pivot(project, home, "repro")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    (project / "data" / "raw" / "lines.txt").write_text("a\nb\nc\nd\n")
    _place_output_by_hand(project, "v: 5\n")

    committed = helpers.run_pivot(project, home, "commit")

    _assert_committed_the_output_on_disk(committed, project)
    assert "uncovered-import:helpers" in _lock_path(project).read_text()
    _edit_lib(project)
    edited = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    assert yaml.safe_load(_output(project))["v"] == 104


# The stage imports the module at run time only when its `load` param is set (by params.yaml).
_IMPORT_FOR_FLAG = """\
from pivot import Pipeline, StageParams, stage


class CountParams(StageParams):
    load: bool = False


@stage
def count(text: str, params: CountParams) -> dict:
    value = 0
    if params.load:
        scope = {}
        exec("import helpers.lib as loaded", scope)
        value = scope["loaded"].VALUE
    return {"v": value + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str), params=CountParams())
"""
_IMPORT_FOR_FLAG_EDITED = _IMPORT_FOR_FLAG.replace(
    "len(text.splitlines())}", "len(text.splitlines()) + 10}"
)


def _set_load(project: pathlib.Path, load: bool) -> None:
    (project / "params.yaml").write_text(f"t/count:\n  load: {str(load).lower()}\n")


def test_d3_hand_commit_over_a_lock_of_the_code_now_with_other_params_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """A lock of the code now speaks only for the params it ran with. A run with `load` off
    imports nothing and writes an unmarked lock; after an edit, a `repro --no-commit` with `load`
    on imports the module and leaves a marked record of that code. Back on the first code with
    `load` still on, neither the lock nor the record speaks for the code and the params now, so
    outputs placed by hand are refused, and `pivot repro` then runs the stage and takes the
    import."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _IMPORT_FOR_FLAG})
    _set_load(project, False)
    first = helpers.run_pivot(project, home, "repro")
    assert first.returncode == 0, first.stdout + first.stderr
    assert _UNCOVERED not in _flat(first)
    (project / "pipeline.py").write_text(_IMPORT_FOR_FLAG_EDITED)
    _set_load(project, True)
    other = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert _UNCOVERED in _flat(other), other.stdout + other.stderr
    (project / "pipeline.py").write_text(_IMPORT_FOR_FLAG)
    _place_output_by_hand(project, "v: 4\n")

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its --no-commit record" in message
    _edit_lib(project)
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


def test_d3_hand_commit_beside_a_record_of_the_code_now_with_other_params_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """A `--no-commit` record of the code now speaks only for the params it ran with. A run with
    `load` on marks the lock; after an edit, a `repro --no-commit` with `load` off imports nothing
    and leaves an unmarked record of the code now. With `load` on again, neither the lock nor the
    record speaks for the code and the params now, so outputs placed by hand are refused and the
    lock keeps its mark; `pivot repro` then runs the stage and takes the import."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _IMPORT_FOR_FLAG_EDITED})
    _set_load(project, True)
    flagged = helpers.run_pivot(project, home, "repro")
    assert _UNCOVERED in _flat(flagged), flagged.stdout + flagged.stderr
    lock_before = _lock_path(project).read_bytes()
    (project / "pipeline.py").write_text(_IMPORT_FOR_FLAG)
    _set_load(project, False)
    other = helpers.run_pivot(project, home, "repro", "--no-commit")
    assert other.returncode == 0, other.stdout + other.stderr
    assert _UNCOVERED not in _flat(other)
    _set_load(project, True)
    _place_output_by_hand(project, "v: 4\n")

    committed = helpers.run_pivot(project, home, "commit")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its lock" in message, message
    assert _lock_path(project).read_bytes() == lock_before
    _edit_lib(project)
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(_output(project))["v"] == 103


# Two independent stages: `count` reads the module at run time, `plain` reads nothing.
_TWO_STAGES = """\
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    scope = {}
    exec("import helpers.lib as loaded", scope)
    return {"v": scope["loaded"].VALUE + len(text.splitlines())}


@stage
def plain(text: str) -> dict:
    return {"p": len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
    plain(pipeline.input("lines.txt", t=str))
"""


def test_d3_hand_commit_refusing_one_stage_still_commits_the_stages_after_it(
    tmp_path: pathlib.Path,
) -> None:
    """Both stages' code edited, outputs placed by hand, `pivot commit t/count t/plain`: the
    refusal of `t/count` (its flagged lock is of other code) is that stage's failure alone.
    `t/plain`, named after it, commits its hand-placed output; the command exits 1 naming
    `t/count`, whose lock is left as it was; the next run reruns `t/count` only."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _TWO_STAGES})
    flagged = helpers.run_pivot(project, home, "repro")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    count_lock = _lock_path(project).read_bytes()
    (project / "pipeline.py").write_text(
        _TWO_STAGES.replace("len(text.splitlines())}", "len(text.splitlines()) + 10}")
    )
    _place_output_by_hand(project, "v: 14\n")
    plain_output = project / "data" / "t" / "plain.yaml"
    plain_output.unlink()  # a committed output links to a read-only cache object
    plain_output.write_text("p: 13\n")

    committed = helpers.run_pivot(project, home, "commit", "t/count", "t/plain")

    assert committed.returncode == 1, committed.stdout + committed.stderr
    message = _flat(committed)
    assert "Stage 't/count': its code changed since the run its lock" in message, message
    assert "Committed 1 stage(s): t/plain Failed 1 stage(s): t/count" in message, message
    assert _lock_path(project).read_bytes() == count_lock
    rerun = helpers.run_pivot(project, home, "repro", "--json")
    assert '"stage": "t/plain", "status": "cached"' in rerun.stdout, rerun.stdout
    assert '"stage": "t/count", "status": "ran"' in rerun.stdout, rerun.stdout
    assert yaml.safe_load(plain_output.read_text())["p"] == 13
    assert yaml.safe_load((project / "data" / "t" / "count.yaml").read_text())["v"] == 14


# D4 -------------------------------------------------------------------------------------------

_ALREADY_IMPORTED = """\
import importlib

import helpers.lib
from pivot import Pipeline, stage


@stage
def count(text: str) -> dict:
    load = importlib.__dict__["import_module"]
    return {"v": load("helpers.lib").VALUE + len(text.splitlines())}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def test_d4_uncovered_import_warning_names_a_fix_that_applies(tmp_path: pathlib.Path) -> None:
    """The warning's static-import remedy requires reading the module by name in the stage's own
    code, or moving the value into `StageParams`; a `pipeline.py` import alone does not cover it."""
    home = tmp_path / "home"
    project = _project(tmp_path, {**_LIB, "pipeline.py": _ALREADY_IMPORTED})

    first = helpers.run_pivot(project, home, "repro")

    assert first.returncode == 0, first.stdout + first.stderr
    message = _flat(first)
    if _UNCOVERED not in message:
        return
    warning = message[message.index(_UNCOVERED) :]
    warning = warning[: warning.find("Summary:")] if "Summary:" in warning else warning
    # stdout carries the warning and stderr the "Discovered <path>/pipeline.py" line, which
    # `_flat` joins after it; the check is on the warning alone.
    warning = warning.split(" Discovered ", 1)[0]
    assert "module level" not in warning, warning
    assert "pipeline.py" not in warning, warning


# D5 -------------------------------------------------------------------------------------------


def test_d5_concepts_doc_names_a_command_that_exists(tmp_path: pathlib.Path) -> None:
    """The concepts documentation names only commands that can explain a marked stage."""
    home = tmp_path / "home"
    explain = helpers.run_pivot(tmp_path, home, "explain", "--help")
    if explain.returncode == 0:
        return
    concepts = (_REPO / "docs" / "concepts" / "fingerprinting.md").read_text()
    assert "pivot explain" not in " ".join(concepts.split())


# D6 -------------------------------------------------------------------------------------------

_FIELD_NAMED_MODULE = """\
from typing import TypedDict

from pivot import Pipeline, stage


class Counted(TypedDict):
    module: dict


@stage
def count(text: str) -> Counted:
    scope = {}
    exec("import tag as loaded", scope)
    return {"module": {"v": scope["loaded"].VALUE + len(text.splitlines())}}


with Pipeline("t") as pipeline:
    count(pipeline.input("lines.txt", t=str))
"""


def test_d6_an_output_named_module_does_not_cover_a_module_its_tag_names(
    tmp_path: pathlib.Path,
) -> None:
    """Output field `module` records `out:t/count:module:tag`, its tag: not an entry of a loader
    that covers user module `tag`. The stage imports `tag` at run time, so it is flagged, and an
    edit to `tag.py` reruns it."""
    home = tmp_path / "home"
    project = _project(tmp_path, {"tag.py": "VALUE = 1\n", "pipeline.py": _FIELD_NAMED_MODULE})
    flagged = helpers.run_pivot(project, home, "repro")
    assert flagged.returncode == 0, flagged.stdout + flagged.stderr
    assert _UNCOVERED in _flat(flagged)
    (project / "tag.py").write_text("VALUE = 100\n")

    edited = helpers.run_pivot(project, home, "repro", "--json")

    assert '"stage": "t/count", "status": "ran"' in edited.stdout, edited.stdout
    output = project / "data" / "t" / "count" / "module.yaml"
    assert yaml.safe_load(output.read_text())["v"] == 103
