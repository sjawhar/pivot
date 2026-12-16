"""A pipeline keeps the outcome its load decided for a path that could not be a directory.

`core.state_dir: s1`, where `s1` cannot become a directory when the pipeline loads (a regular
file, or a link to a path under a regular file), so its stages record `.pivot`. A library caller
then leaves the file and runs the pipeline it loaded: the run refuses before any stage with the
line `pivot repro` prints there, and writes no lock and no cache object. Or the caller removes
the file, or re-points the link at a usable directory, and then runs it: the configuration now
names `s1`, where `pivot gc` reads, so the run refuses, naming both directories, and writes no
lock. Or the caller loads `pa` while `s1` is a file, removes the file, then loads `pb` and
includes `pa`, after `pb`'s `with` block or inside it: `pa` keeps its state in `.pivot` and `pb`
in `s1`, so the include is refused, naming both directories, and nothing runs.
"""

from __future__ import annotations

import os
import subprocess
import sys
import typing

import pytest

from tests import helpers

if typing.TYPE_CHECKING:
    import pathlib

_TWO_STAGES = """\
from pivot import Pipeline, stage


@stage
def a(value: str) -> str:
    return value.upper()


@stage
def b(value: str) -> str:
    return value + "b"


with Pipeline("test") as pipeline:
    b(a(pipeline.input("input.txt", t=str)))
"""

_PA = """\
from pivot import Pipeline, stage


@stage
def a(value: str) -> str:
    return value.upper()


with Pipeline("pa") as pipeline:
    a(pipeline.input("input.txt", t=str))
"""

_PB = """\
from pivot import Pipeline, stage


@stage
def b(value: str) -> str:
    return value + "b"


with Pipeline("pb") as pipeline:
    b(pipeline.input("input.txt", t=str))
"""

# `pb` includes `pa` inside its construction block, so the refusal comes from pb's load.
_PB_INCLUDING_PA = """\
from pivot import Pipeline, stage

import pa


@stage
def b(value: str) -> str:
    return value + "b"


with Pipeline("pb") as pipeline:
    pipeline.include(pa.pipeline)
    b(pipeline.input("input.txt", t=str))
"""

_SINGLE_SHAPES = ("file-removed", "link-re-pointed", "file-kept")

_CALLER = """\
import importlib
import os
import pathlib
import sys

_INCLUDE_SHAPES = ("after-block", "inside-block")


def main() -> None:
    root = pathlib.Path(sys.argv[1])
    os.chdir(root)
    sys.path.insert(0, str(root))
    shape = sys.argv[2]

    from pivot import discovery, exceptions, executor

    if shape not in _INCLUDE_SHAPES:
        pipeline = discovery.discover_pipeline()
    else:
        pa = importlib.import_module("pa").pipeline
    if shape == "link-re-pointed":
        (root / "s1").unlink()
        (root / "real").mkdir()
        (root / "s1").symlink_to("real")
    elif shape != "file-kept":
        (root / "s1").unlink()
    if shape in _INCLUDE_SHAPES:
        try:
            pipeline = importlib.import_module("pb").pipeline
            if shape == "after-block":
                pipeline.include(pa)
        except exceptions.PipelineConfigError as e:
            print("REFUSED " + str(e))
            return
    try:
        results = executor.run(pipeline=pipeline)
    except exceptions.PivotError as e:
        print("REFUSED " + str(e))
        return
    print("RAN " + " ".join(sorted(f"{k}={v['status']}" for k, v in results.items())))


if __name__ == "__main__":
    main()
"""


def _run(tmp_path: pathlib.Path, shape: str) -> tuple[pathlib.Path, str]:
    home = tmp_path / "home"
    root = tmp_path / "project"
    root.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: s1\n")
    if shape == "link-re-pointed":
        # The link names a path under a regular file, so it cannot become a directory.
        (root / "afile").write_text("a regular file\n")
        (root / "s1").symlink_to("afile/x")
    else:
        (root / "s1").write_text("a regular file where the state directory goes\n")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("first\n")
    if shape in _SINGLE_SHAPES:
        (root / "pipeline.py").write_text(_TWO_STAGES)
    else:
        (root / "pa.py").write_text(_PA)
        (root / "pb.py").write_text(_PB_INCLUDING_PA if shape == "inside-block" else _PB)
    caller = tmp_path / "caller.py"
    caller.write_text(_CALLER)
    ran = subprocess.run(
        [sys.executable, str(caller), str(root), shape],
        cwd=root,
        env=helpers.cli_env(home, PYTHONPATH=str(root)),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
        check=False,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    return root, ran.stdout + ran.stderr


def test_a_pipeline_loaded_while_its_path_could_not_be_used_refuses_as_pivot_repro_does(
    tmp_path: pathlib.Path,
) -> None:
    """`s1` is still a file, so the library run refuses before any stage with the one line
    `pivot repro` prints, and writes no lock and no cache object. The caller is told that line
    once, at the load, and never that `.pivot` is used; `pivot status` refuses with the same one
    line, and no warning."""
    root, output = _run(tmp_path, "file-kept")
    ran = helpers.run_pivot(root, tmp_path / "home", "repro")

    assert ran.returncode == 1, ran.stdout + ran.stderr
    (refusal,) = [line for line in ran.stderr.splitlines() if line.startswith("Error: ")]
    assert f"REFUSED {refusal.removeprefix('Error: ')}" in output.splitlines(), (output, refusal)
    assert "core.state_dir" in refusal, refusal
    assert (root / "s1").is_file(), output
    assert not list(root.rglob("*.lock")), output
    objects = [path for path in root.rglob("files/*/*") if path.is_file()]
    assert objects == [], output

    assert output.splitlines().count(refusal.removeprefix("Error: ")) == 1, output
    assert "Pivot uses the default .pivot." not in output, output
    status = helpers.run_pivot(root, tmp_path / "home", "status")
    assert status.returncode == 1, status.stdout + status.stderr
    assert "Pivot uses the default .pivot." not in status.stderr, status.stderr
    errors = [line for line in status.stderr.splitlines() if line.startswith("Error: ")]
    assert errors == [refusal], status.stderr


@pytest.mark.parametrize("shape", ["file-removed", "link-re-pointed"])
def test_a_pipeline_loaded_while_its_path_could_not_be_used_refuses_to_run_once_it_can(
    tmp_path: pathlib.Path, shape: str
) -> None:
    """Its stages record `.pivot`, and the configuration now names `s1`, where `pivot gc`
    reads: a run would record its stages where no collection reads them, so it refuses."""
    root, output = _run(tmp_path, shape)

    real_root = os.path.realpath(root)
    now = f"{real_root}/real" if shape == "link-re-pointed" else f"{real_root}/s1"
    flat = " ".join(output.split())
    assert "REFUSED" in flat and "RAN" not in flat, output
    assert f"kept its state in {real_root}/.pivot" in flat and f"names {now}" in flat, output
    assert "Load the pipeline again" in flat, output
    assert not list(root.rglob("*.lock")), output
    target = root / ("real" if shape == "link-re-pointed" else "s1")
    assert not target.exists() or not list(target.iterdir()), output


@pytest.mark.parametrize("shape", ["after-block", "inside-block"])
def test_include_refuses_a_pipeline_loaded_while_its_path_was_a_file(
    tmp_path: pathlib.Path, shape: str
) -> None:
    root, output = _run(tmp_path, shape)

    real_root = os.path.realpath(root)
    assert (
        f"Pipeline 'pb' cannot include 'pa': 'pb' keeps the state of the project at {real_root} "
        + f"in {real_root}/s1, and 'pa' in {real_root}/.pivot. core.state_dir, or the path it "
        + "names, changed between their loads; load both pipelines after the change."
    ) in output, output
    assert "RAN" not in output, output
    assert not (root / "s1").exists(), output
    assert not list((root / ".pivot" / "stages").rglob("*.lock")), output
