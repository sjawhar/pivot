"""A stage's run-cache key holds no absolute path, so a copy of the project at another path
hits its run cache, the remote's too, and a code file outside the project root is refused when
it is declared."""

from __future__ import annotations

import pathlib
import sys
from typing import TYPE_CHECKING

import pytest
import xxhash
import yaml
from tests import helpers
from tests.cli import test_shared_run_cache as shared

from pivot import discovery

if TYPE_CHECKING:
    from collections.abc import Generator

_OUTSIDE_LIBRARY = """\
def g(x):
    return x + 1
"""

_PIPELINE = '''\
import functools
import pathlib

import outside
from pivot import Pipeline, no_fingerprint, stage

ROOT = pathlib.Path(__file__).parent


def helper(x, fn):
    return fn(x)


def inside_g(x):
    return x + 1


PART_OUTSIDE = functools.partial(helper, fn=outside.g)
PART_INSIDE = functools.partial(helper, fn=inside_g)


@stage
def plain(text: str) -> str:
    """The control: no path of its own."""
    return text.upper()


@stage
def held_outside(text: str) -> str:
    """Holds a function of a module beside the project, through a partial."""
    return str(PART_OUTSIDE(len(text)))


@stage
def held_inside(text: str) -> str:
    """The control for held_outside: the same partial over a function of this file."""
    return str(PART_INSIDE(len(text)))


@stage
def abs_input(text: str) -> str:
    """Reads an input declared with an absolute path inside the project."""
    return text


@no_fingerprint(code_deps=["linked/helper.py"])
@stage
def linked_dep(text: str) -> str:
    """Declares a code file through a link inside the project to a file outside it."""
    return text


@no_fingerprint(code_deps=[str(ROOT / "inside.py")])
@stage
def abs_dep(text: str) -> str:
    """The control for linked_dep: an absolute code file inside the project."""
    return text


with Pipeline("q") as pipeline:
    text = pipeline.input("in.txt")
    plain(text)
    held_outside(text)
    held_inside(text)
    linked_dep(text)
    abs_dep(text)
    abs_input(pipeline.input("abs.txt", path=str(ROOT / "data/raw/abs.txt")))
'''

_OUTSIDE_DEP_PIPELINE = """\
from pivot import Pipeline, no_fingerprint, stage


@no_fingerprint(code_deps=["../shared/helper.py"])
@stage
def outside_dep(text: str) -> str:
    return text


with Pipeline("q") as pipeline:
    outside_dep(pipeline.input("in.txt"))
"""

_OUTSIDE_STAGE_MODULE = """\
from pivot import no_fingerprint, stage


@no_fingerprint()
@stage
def outside_file(text: str) -> str:
    return text
"""

_OUTSIDE_STAGE_PIPELINE = """\
from pivot import Pipeline
from stages import outside_file

with Pipeline("q") as pipeline:
    outside_file(pipeline.input("in.txt"))
"""


@pytest.fixture
def outside_library(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """A directory beside the project on ``sys.path``, holding ``stages.py``; the module it
    defines leaves ``sys.modules`` when the test ends."""
    library = tmp_path / "lib"
    library.mkdir()
    (library / "stages.py").write_text(_OUTSIDE_STAGE_MODULE)
    monkeypatch.syspath_prepend(str(library))
    sys.modules.pop("stages", None)
    yield
    sys.modules.pop("stages", None)


def _place(root: pathlib.Path, home: pathlib.Path) -> pathlib.Path:
    """One copy of the project at ``root/proj``, with the library module and the shared file it
    reaches through a link beside it, initialized and ready to run."""
    (root / "lib").mkdir(parents=True)
    (root / "lib" / "outside.py").write_text(_OUTSIDE_LIBRARY)
    (root / "shared").mkdir(parents=True)
    (root / "shared" / "helper.py").write_text("# shared helper\n")
    project = root / "proj"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "inside.py").write_text("# inside helper\n")
    (project / "linked").symlink_to(pathlib.Path("..") / "shared")
    (project / "pipeline.py").write_text(_PIPELINE)
    (project / "data" / "raw" / "in.txt").write_text("alpha\n")
    (project / "data" / "raw" / "abs.txt").write_text("alpha\n")
    helpers.ok(helpers.run_cli(project, home, "git", "init", "-q"))
    helpers.ok(helpers.run_pivot(project, home, "init"))
    return project


def _manifests(project: pathlib.Path) -> dict[str, dict[str, str]]:
    """Each stage's ``code_manifest``, by the stage its lock names."""
    locks = sorted((project / ".pivot" / "stages").rglob("*.lock"))
    assert locks, f"no stage lock under {project}"
    return {lock.stem: yaml.safe_load(lock.read_text())["code_manifest"] for lock in locks}


def _absolute_entries(manifests: dict[str, dict[str, str]], scratch: pathlib.Path) -> list[str]:
    """Every manifest entry whose key or value holds an absolute path: one that starts with
    ``/`` after the key's kind, and one naming ``scratch``, where this project was built."""
    return [
        f"{stage}: {key} = {value}"
        for stage, manifest in manifests.items()
        for key, value in manifest.items()
        if key.split(":", 1)[-1].startswith("/")
        or value.startswith("/")
        or str(scratch) in key
        or str(scratch) in value
    ]


def test_the_project_at_two_paths_keeps_one_code_manifest(tmp_path: pathlib.Path) -> None:
    """One project built at two absolute paths, the second reached through a symlinked parent,
    records the same run-cache key for every stage, with no absolute path in it. Without that a
    shared run cache cannot restore a stage run on another machine."""
    home = tmp_path / "home"
    first = _place(tmp_path / "first", home)
    second = _place(tmp_path / "second", home)
    (tmp_path / "link-to-second").symlink_to(tmp_path / "second")

    ran_first = helpers.run_pivot(
        first, home, "repro", extra_env={"PYTHONPATH": str(tmp_path / "first" / "lib")}
    )
    ran_second = helpers.run_pivot(
        tmp_path / "link-to-second" / "proj",
        home,
        "repro",
        extra_env={"PYTHONPATH": str(tmp_path / "second" / "lib")},
    )

    helpers.ok(ran_first)
    helpers.ok(ran_second)
    manifests = _manifests(first)
    absolute = _absolute_entries(manifests, tmp_path)
    assert manifests == _manifests(second), "the key must not change with the project's path"
    assert not absolute, f"a run-cache key holds an absolute path: {absolute}"


_REMOTE_PIPELINE = '''\
import pathlib

from pivot import Pipeline, no_fingerprint, stage

ROOT = pathlib.Path(__file__).parent
LOG = {log!r}


@no_fingerprint(code_deps=[str(ROOT / "inside.py")])
@stage
def portable(text: str) -> str:
    """Reads an input bound by an absolute path and declares a code file by one, both inside the
    project. Each run adds the stage's name to LOG, a file outside every copy."""
    with open(LOG, "a") as log:
        log.write("q/portable\\n")
    return text.upper()


with Pipeline("q") as pipeline:
    portable(pipeline.input("abs.txt", path=str(ROOT / "data/raw/abs.txt")))
'''


def _place_with_remote(
    root: pathlib.Path, home: pathlib.Path, pipeline: str, remote_url: str
) -> pathlib.Path:
    """One copy of the project of ``pipeline`` at ``root/proj``, initialized, with ``remote_url``
    as its one remote, ``origin``, the default, and no lock, cache or state."""
    project = root / "proj"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "inside.py").write_text("# inside helper\n")
    (project / "pipeline.py").write_text(pipeline)
    (project / "data" / "raw" / "abs.txt").write_text("alpha\n")
    helpers.ok(helpers.run_cli(project, home, "git", "init", "-q"))
    helpers.ok(helpers.run_pivot(project, home, "init"))
    helpers.ok(helpers.run_pivot(project, home, "config", "set", "remotes.origin", remote_url))
    helpers.ok(helpers.run_pivot(project, home, "config", "set", "default_remote", "origin"))
    return project


def test_a_row_pushed_from_one_path_restores_the_stage_at_another(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Copy 1 of a project runs q/portable, whose input is bound by an absolute path and whose
    ``code_deps`` entry is one, both inside the project, and pushes its row (`pivot repro
    --push`). Copy 2, at another absolute path and depth, with no lock, cache or state, restores
    the stage from that row (`pivot repro --remote-run-cache`) with no run, and holds copy 1's
    output. Were either path, or the project root, in the run key, copy 2 would look the row up
    at another key and run the stage."""
    bucket = shared._s3_bucket(moto_services["s3"])
    home = tmp_path / "home"
    log = tmp_path / "stage-runs.log"
    pipeline = _REMOTE_PIPELINE.format(log=str(log))
    first = _place_with_remote(tmp_path / "first", home, pipeline, bucket.remote.url)
    second = _place_with_remote(
        tmp_path / "second" / "elsewhere", home, pipeline, bucket.remote.url
    )
    helpers.ok(helpers.run_pivot(first, home, "repro", "--push", extra_env=bucket.remote.env))
    assert shared._ran(log) == ["q/portable"], "copy 1 ran the stage"
    (row,) = shared._bucket_keys(bucket, f"{shared._PREFIX}ac/")
    assert row.startswith(f"{shared._PREFIX}ac/q/portable/"), "copy 1 pushed the stage's row"

    restored = helpers.run_pivot(
        second, home, "repro", "--jsonl", "--remote-run-cache", extra_env=bucket.remote.env
    )

    helpers.ok(restored)
    assert shared._outcomes(restored.stdout) == {"q/portable": shared._REMOTE_HIT}, restored.stderr
    assert shared._ran(log) == ["q/portable"], "copy 2 ran no stage"
    output = pathlib.Path("data", "q", "portable.txt")
    assert (second / output).read_bytes() == (first / output).read_bytes()


def test_a_code_deps_entry_outside_the_project_root_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pivot hashes a ``code_deps`` file by content, but its key must not name a place outside
    the project, so the declaration is refused where it is made."""
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "helper.py").write_text("# shared helper\n")

    with pytest.raises(discovery.DiscoveryError) as refused:
        helpers.discover_project(tmp_path, monkeypatch, {}, _OUTSIDE_DEP_PIPELINE)

    message = str(refused.value)
    assert "../shared/helper.py" in message, message
    assert f"is outside the project root '{tmp_path / 'project'}'" in message, message
    assert (
        "Move the file into the project. For an installed library, remove @no_fingerprint;"
        ' what Pivot then records for it is in "What Triggers a Re-Run" in'
        " docs/concepts/fingerprinting.md."
    ) in " ".join(message.split()), message


@pytest.mark.usefixtures("outside_library")
def test_a_no_fingerprint_stage_defined_outside_the_project_root_is_refused(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``@no_fingerprint`` hashes the file that defines the stage, so that file must be in the
    project too."""
    with pytest.raises(discovery.DiscoveryError) as refused:
        helpers.discover_project(tmp_path, monkeypatch, {}, _OUTSIDE_STAGE_PIPELINE)

    message = str(refused.value)
    assert str(tmp_path / "lib" / "stages.py") in message, message
    assert f"is outside the project root '{tmp_path / 'project'}'" in message, message


def test_pivot_list_refuses_a_code_deps_entry_outside_the_project_root(
    tmp_path: pathlib.Path,
) -> None:
    """Every command that composes the pipeline refuses it, not only a run."""
    home = tmp_path / "home"
    project = tmp_path / "proj"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "pipeline.py").write_text(_OUTSIDE_DEP_PIPELINE)
    (project / "data" / "raw" / "in.txt").write_text("alpha\n")
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "helper.py").write_text("# shared helper\n")
    helpers.ok(helpers.run_cli(project, home, "git", "init", "-q"))
    helpers.ok(helpers.run_pivot(project, home, "init"))

    listed = helpers.run_pivot(project, home, "list")

    output = " ".join((listed.stdout + listed.stderr).split())
    assert listed.returncode != 0, output
    assert "../shared/helper.py" in output, output
    assert f"is outside the project root '{project.resolve()}'" in output, output


_INSIDE_DOTDOT_PIPELINE = """\
import os

from pivot import Pipeline, no_fingerprint, stage


@no_fingerprint(code_deps=["sub/../inside.py"])
@stage
def rel_dotdot(text: str) -> str:
    return text


@no_fingerprint(code_deps=[os.path.join(os.path.dirname(__file__), "sub", "..", "inside.py")])
@stage
def abs_dotdot(text: str) -> str:
    return text


with Pipeline("q") as pipeline:
    text = pipeline.input("in.txt")
    rel_dotdot(text)
    abs_dotdot(text)
"""


def test_a_code_deps_entry_inside_the_project_root_spelled_with_dotdot_is_kept(
    tmp_path: pathlib.Path,
) -> None:
    """``sub/../inside.py``, relative or joined to ``__file__``'s directory, names a file inside
    the project (``sub`` is a real directory), so it is not outside the project root: every
    command loads the pipeline, and the lock records ``file:inside.py``, with no absolute path."""
    home = tmp_path / "home"
    project = tmp_path / "proj"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "sub").mkdir()
    (project / "inside.py").write_text("# inside helper\n")
    (project / "pipeline.py").write_text(_INSIDE_DOTDOT_PIPELINE)
    (project / "data" / "raw" / "in.txt").write_text("alpha\n")
    helpers.ok(helpers.run_cli(project, home, "git", "init", "-q"))
    helpers.ok(helpers.run_pivot(project, home, "init"))

    helpers.ok(helpers.run_pivot(project, home, "list"))
    helpers.ok(helpers.run_pivot(project, home, "repro"))

    manifests = _manifests(project)
    for stage_name in ("rel_dotdot", "abs_dotdot"):
        files = sorted(key for key in manifests[stage_name] if key.startswith("file:"))
        assert files == ["file:inside.py", "file:pipeline.py"], (stage_name, files)


_LINK_DOTDOT_PIPELINE = """\
from pivot import Pipeline, no_fingerprint, stage


@no_fingerprint(code_deps=["linked/../helper.py"])
@stage
def link_dotdot(text: str) -> str:
    return text


with Pipeline("q") as pipeline:
    link_dotdot(pipeline.input("in.txt"))
"""


def test_a_code_deps_entry_with_dotdot_after_a_link_is_placed_where_the_kernel_resolves_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``linked/../helper.py``, where ``linked`` is a link to a directory outside the project,
    reads the ``helper.py`` beside that directory, though ``normpath`` makes it the project's own
    ``helper.py``: it is outside, so no key names the project's file while the other is hashed."""
    (tmp_path / "shared" / "deep").mkdir(parents=True)
    (tmp_path / "shared" / "helper.py").write_text("# shared helper\n")
    root = tmp_path / "project"
    root.mkdir()
    (root / "helper.py").write_text("# inside helper\n")
    (root / "linked").symlink_to(tmp_path / "shared" / "deep")

    with pytest.raises(discovery.DiscoveryError) as refused:
        helpers.discover_project(tmp_path, monkeypatch, {}, _LINK_DOTDOT_PIPELINE)

    message = str(refused.value)
    assert "'linked/../helper.py' is outside the project root" in message, message


_DOTDOT_BEFORE_A_LINK_PIPELINE = """\
import os

from pivot import Pipeline, no_fingerprint, stage


@no_fingerprint(code_deps=["sub/../linked/helper.py"])
@stage
def rel_before_link(text: str) -> str:
    return text


@no_fingerprint(
    code_deps=[os.path.join(os.path.dirname(__file__), "sub", "..", "linked", "helper.py")]
)
@stage
def abs_before_link(text: str) -> str:
    return text


@no_fingerprint(code_deps=["sub/../inlink/x.py"])
@stage
def rel_before_inlink(text: str) -> str:
    return text


with Pipeline("q") as pipeline:
    text = pipeline.input("in.txt")
    rel_before_link(text)
    abs_before_link(text)
    rel_before_inlink(text)
"""


def test_a_dotdot_before_a_link_keeps_the_link_as_it_is_spelled(tmp_path: pathlib.Path) -> None:
    """``sub/../linked/helper.py`` is ``linked/helper.py`` once its ``..`` is placed where the
    kernel places it (``sub`` is a real directory). The link after the ``..`` is inside the
    project by its spelling, as ``linked/helper.py`` is, so the entry is accepted and recorded as
    ``file:linked/helper.py``, whether it is spelled relative or joined to ``__file__``'s
    directory; and ``sub/../inlink/x.py`` is recorded as ``file:inlink/x.py``, the key that
    ``inlink/x.py`` gets. One file, one key, whatever ``..`` its entry holds before the link."""
    home = tmp_path / "home"
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "helper.py").write_text("# shared helper\n")
    project = tmp_path / "proj"
    (project / "data" / "raw").mkdir(parents=True)
    (project / "sub").mkdir()
    (project / "realdir").mkdir()
    (project / "realdir" / "x.py").write_text("# x\n")
    (project / "inlink").symlink_to("realdir")
    (project / "linked").symlink_to(pathlib.Path("..") / "shared")
    (project / "pipeline.py").write_text(_DOTDOT_BEFORE_A_LINK_PIPELINE)
    (project / "data" / "raw" / "in.txt").write_text("alpha\n")
    helpers.ok(helpers.run_cli(project, home, "git", "init", "-q"))
    helpers.ok(helpers.run_pivot(project, home, "init"))

    helpers.ok(helpers.run_pivot(project, home, "list"))
    helpers.ok(helpers.run_pivot(project, home, "repro"))

    manifests = _manifests(project)
    expected = {
        "rel_before_link": "file:linked/helper.py",
        "abs_before_link": "file:linked/helper.py",
        "rel_before_inlink": "file:inlink/x.py",
    }
    for stage_name, key in expected.items():
        files = sorted(entry for entry in manifests[stage_name] if entry.startswith("file:"))
        assert files == sorted([key, "file:pipeline.py"]), (stage_name, files)


_INLINK_SUB_DOTDOT_PIPELINE = """\
from pivot import Pipeline, no_fingerprint, stage


@no_fingerprint(code_deps=["inlink/sub/../x.py"])
@stage
def through_inlink(text: str) -> str:
    return text


with Pipeline("q") as pipeline:
    through_inlink(pipeline.input("in.txt"))
"""


def test_a_dotdot_after_a_directory_reached_through_a_link_keeps_the_link(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``inlink/sub/../x.py``, where ``sub`` is a real directory, steps back over ``sub`` only,
    so it is ``inlink/x.py`` and gets that key; resolving it would key ``realdir/x.py``, a second
    key for the one file."""
    root = tmp_path / "project"
    (root / "realdir" / "sub").mkdir(parents=True)
    (root / "realdir" / "x.py").write_text("# x\n")
    (root / "inlink").symlink_to("realdir")
    pipeline = helpers.discover_project(tmp_path, monkeypatch, {}, _INLINK_SUB_DOTDOT_PIPELINE)

    manifest = pipeline.ensure_fingerprint("q/through_inlink")

    files = sorted(key for key in manifest if key.startswith("file:"))
    assert files == ["file:inlink/x.py", "file:pipeline.py"], files


_EVERY_OUTSIDE_ENTRY_PIPELINE = """\
from pivot import Pipeline, no_fingerprint, stage


@no_fingerprint(code_deps=["../one.py", "inside.py", "../two.py"])
@stage
def first(text: str) -> str:
    return text


@no_fingerprint(code_deps=["../three.py"])
@stage
def second(text: str) -> str:
    return text


with Pipeline("q") as pipeline:
    text = pipeline.input("in.txt")
    first(text)
    second(text)
"""


def test_every_code_file_outside_the_project_root_is_reported_at_once(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One load names every outside entry, of every stage, so fixing them takes one pass."""
    with pytest.raises(discovery.DiscoveryError) as refused:
        helpers.discover_project(
            tmp_path, monkeypatch, {"inside.py": ""}, _EVERY_OUTSIDE_ENTRY_PIPELINE
        )

    message = str(refused.value)
    for entry in ("../one.py", "../two.py", "../three.py"):
        assert f"the code_deps entry '{entry}' is outside the project root" in message, message
    assert "'inside.py'" not in message, message


_RETARGET_STAGES = """\
from pivot import no_fingerprint, stage


@no_fingerprint()
@stage
def s() -> str:
    return "{value}"
"""

_RETARGET_PIPELINE = """\
{other_import}from pivot import Pipeline
from retarget_stages import s

with Pipeline("q") as pipeline:
    s()
"""

_RETARGET_MODULES = ("retarget_stages", "retarget_v2", "retarget_v2.retarget_stages")


@pytest.fixture
def retarget_stages_unloaded() -> Generator[None]:
    """The modules the retarget test loads are not in ``sys.modules`` before or after it."""
    for name in _RETARGET_MODULES:
        sys.modules.pop(name, None)
    yield
    for name in _RETARGET_MODULES:
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "other_import",
    [
        pytest.param("", id="new-target-not-loaded"),
        # The link's new target was loaded too, as another module: its real path then names
        # recorded code, which is not the code the stage's module was loaded from.
        pytest.param(
            "import retarget_v2.retarget_stages\n", id="new-target-loaded-as-another-module"
        ),
    ],
)
@pytest.mark.usefixtures("retarget_stages_unloaded")
def test_a_no_fingerprint_stage_is_hashed_as_it_was_loaded_through_a_link_retargeted_since(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, other_import: str
) -> None:
    """A worker runs the code this process loaded. When the link the stage's module was imported
    through now leads to another version, the fingerprint must still hash the loaded one: a hash
    of the new file would record the new code over the old code's output, and later runs would
    serve that output as current. The module is found by the name it was loaded under before its
    real path, which may now name another loaded module."""
    root = tmp_path / "project"
    loaded = _RETARGET_STAGES.format(value="one")
    versions = (("retarget_v1", loaded), ("retarget_v2", _RETARGET_STAGES.format(value="two")))
    for version, text in versions:
        (root / version).mkdir(parents=True)
        (root / version / "retarget_stages.py").write_text(text)
    (root / "current").symlink_to("retarget_v1")
    monkeypatch.syspath_prepend(str(root / "current"))
    pipeline = helpers.discover_project(
        tmp_path, monkeypatch, {}, _RETARGET_PIPELINE.format(other_import=other_import)
    )
    (root / "current").unlink()
    (root / "current").symlink_to("retarget_v2")

    manifest = pipeline.ensure_fingerprint("q/s")

    loaded_digest = xxhash.xxh64(loaded.encode()).hexdigest()
    assert manifest["file:current/retarget_stages.py"] == loaded_digest, manifest
