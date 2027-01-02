#!/usr/bin/env python3
"""Build ``incremental-python``, which decides whether a stage's result still holds, from
``packages/incremental-python``, and ask PyPI what it holds of it.

The version is the one ``packages/pivot/pyproject.toml`` requires, which has to be the crate's
(``packages/incremental-python/Cargo.toml``). The sources are the folder as the checked-out commit
has it: the build takes them with ``git archive`` of the folder's git tree, so an edit that is not
committed, or a file that git does not track, never gets into a file for PyPI. That tree's 40 hex
digits name the build, and its module says them (``incremental_python.revision()["commit"]``). One
tree is the same sources at each commit that has it, a squash merge and a shallow checkout
included. A version names one tree for ever: PyPI keeps each file it took, so a change to the
folder under the same version would install a wheel that the tests did not run with (``guard``).

The Release workflow asks ``published`` first. Where PyPI lacks the pinned version, a job on each
kind of machine builds its wheel (``wheel``), one builds the source package (``sdist``), and the
upload job uploads what PyPI does not have yet (``unpublished``), the source package last. So PyPI
has the source package of a version only once it has all its wheels.

## Usage

    python3 scripts/build_recorder_wheel.py published
    uvx --from maturin==1.9.6 python3 scripts/build_recorder_wheel.py wheel OUT
    uvx --from maturin==1.9.6 python3 scripts/build_recorder_wheel.py sdist OUT
    python3 scripts/build_recorder_wheel.py unpublished DIRECTORY
    python3 scripts/build_recorder_wheel.py guard
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from typing import NamedTuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PACKAGE = "incremental-python"
_FOLDER = "packages/incremental-python"
_PYPI = "https://pypi.org"
# Loads the module and the package of a wheel unpacked at argv[1], checks that they are of one
# build, and says the git tree of that build.
_LOADS = """
import sys
sys.path.insert(0, sys.argv[1])
import incremental_python, incremental_watch
for one in (incremental_python, incremental_watch):  # and not one that is installed here
    assert one.__file__.startswith(sys.argv[1]), one.__file__
said = incremental_python.revision()
assert said["watch"] == incremental_watch.revision(), said
print(said["commit"])
"""


class Source(NamedTuple):
    project: pathlib.Path
    tree: str
    version: str


def pinned(project: pathlib.Path) -> Source:
    """The package that ``project`` holds: its version, checked against the crate's and against
    ``uv.lock``, and the git tree of its folder at ``HEAD``."""
    required = tomllib.loads((project / "packages/pivot/pyproject.toml").read_text("utf-8"))
    versions = [
        found[1]
        for line in required["project"]["dependencies"]
        if (found := re.fullmatch(rf"{_PACKAGE}\s*==\s*([^\s;,]+)", line)) is not None
    ]
    if len(versions) != 1:
        raise SystemExit(f"packages/pivot/pyproject.toml requires no one version of {_PACKAGE}")
    version = versions[0]
    source = tomllib.loads((project / "pyproject.toml").read_text("utf-8"))
    if source["tool"]["uv"]["sources"].get(_PACKAGE) != {"workspace": True, "editable": False}:
        raise SystemExit(f"pyproject.toml does not take {_PACKAGE} from the workspace, built")
    crate = tomllib.loads((project / _FOLDER / "Cargo.toml").read_text("utf-8"))
    if crate["package"]["version"] != version:
        raise SystemExit(
            f"packages/pivot/pyproject.toml requires {_PACKAGE} {version}, and "
            + f"{_FOLDER}/Cargo.toml gives it version {crate['package']['version']}"
        )
    lock = tomllib.loads((project / "uv.lock").read_text("utf-8"))
    locked = [package for package in lock["package"] if package["name"] == _PACKAGE]
    # uv writes no version for a member whose version is dynamic; where it writes one, it is ours.
    if [(package["source"], package.get("version", version)) for package in locked] != [
        ({"directory": _FOLDER}, version)
    ]:
        raise SystemExit(f"uv.lock does not hold {_PACKAGE} from {_FOLDER}: run `uv lock`")
    tree = subprocess.run(
        ["git", "rev-parse", f"HEAD:{_FOLDER}"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    if tree.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", tree.stdout.strip()):
        raise SystemExit(f"HEAD has no {_FOLDER} in git: {tree.stderr.strip()}")
    return Source(project, tree.stdout.strip(), version)


def _sdist_name(version: str) -> str:
    return f"incremental_python-{version}.tar.gz"


def published_files(version: str, index: str = _PYPI) -> dict[str, dict[str, str]]:
    """Each file of ``version`` that the index holds, by name: its address and its digests."""
    try:
        with urllib.request.urlopen(f"{index}/pypi/{_PACKAGE}/{version}/json") as answer:
            release = json.load(answer)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {}
        raise
    except urllib.error.URLError as error:  # an index on disk, which the tests use
        if isinstance(error.reason, FileNotFoundError):
            return {}
        raise
    return {file["filename"]: {"url": file["url"], **file["digests"]} for file in release["urls"]}


def _exported(source: Source, into: pathlib.Path) -> pathlib.Path:
    """The files of the folder's tree, as git has them, in ``into``."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", source.tree],
        cwd=source.project,
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as held:
        held.extractall(into, filter="data")
    return into


def _python() -> str:
    """The Python 3.13 or newer that the build takes, and that loads what it built."""
    return os.environ.get("PYO3_PYTHON") or sys.executable


def _only(built: pathlib.Path, pattern: str) -> pathlib.Path:
    found = sorted(built.glob(pattern))
    names = sorted(path.name for path in built.iterdir())
    if len(found) != 1 or len(names) != 1:
        raise SystemExit(f"the build made {names}, not one file {pattern}")
    return found[0]


def _tree_of(wheel: pathlib.Path | io.BytesIO, name: str) -> str:
    """The git tree of the wheel's build, once its module loads here with the package of that
    build."""
    with tempfile.TemporaryDirectory() as into:
        with zipfile.ZipFile(wheel) as held:
            held.extractall(into)
        said = subprocess.run(
            [_python(), "-I", "-c", _LOADS, into], capture_output=True, text=True, check=False
        )
    if said.returncode != 0:
        raise SystemExit(f"{name} does not load with its own package:\n{said.stderr}")
    return said.stdout.strip()


def _check_wheel(wheel: pathlib.Path, tree: str) -> None:
    found = _tree_of(wheel, wheel.name)
    if found != tree:
        raise SystemExit(f"{wheel.name} is of the tree {found!r}, not {tree!r}")


def _maturin_wheel(package: pathlib.Path, out: pathlib.Path, tree: str, *more: str) -> None:
    build = ["maturin", "build", "--release", "--locked", "--out", out, "--interpreter", _python()]
    subprocess.run(
        [*build, *more],
        cwd=package,
        env={**os.environ, "INCREMENTAL_COMMIT": tree},
        check=True,
    )


def build_wheel(source: Source, out: pathlib.Path) -> pathlib.Path:
    """The wheel of ``source`` for this machine, in ``out``. On Linux the package's own
    ``wheel.sh`` builds it for glibc 2.28 and checks it; it refuses a Mac, where maturin builds
    it."""
    with tempfile.TemporaryDirectory() as directory:
        package = _exported(source, pathlib.Path(directory) / "source")
        built = pathlib.Path(directory) / "built"
        if sys.platform == "linux":
            subprocess.run(
                ["bash", package / "wheel.sh", "--plain", built],
                env={**os.environ, "INCREMENTAL_COMMIT": source.tree},
                check=True,
            )
        else:
            _maturin_wheel(package, built, source.tree)
        wheel = _only(built, f"incremental_python-{source.version}-cp313-abi3-*.whl")
        _check_wheel(wheel, source.tree)
        out.mkdir(parents=True, exist_ok=True)
        return pathlib.Path(shutil.copy2(wheel, out))


def build_sdist(source: Source, out: pathlib.Path) -> pathlib.Path:
    """The source package of ``source``, in ``out``, once a wheel built from it loads here as a
    user's build does, without a tree."""
    with tempfile.TemporaryDirectory() as directory:
        package = _exported(source, pathlib.Path(directory) / "source")
        built = pathlib.Path(directory) / "built"
        subprocess.run(["maturin", "sdist", "--out", built], cwd=package, check=True)
        sdist = _only(built, _sdist_name(source.version))
        unpacked = pathlib.Path(directory) / "unpacked"
        with tarfile.open(sdist) as held:
            held.extractall(unpacked, filter="data")
        wheels = pathlib.Path(directory) / "wheels"
        # For this machine's own C library, as pip builds it, and not for the one of a wheel on PyPI
        package = unpacked / sdist.name.removesuffix(".tar.gz")
        _maturin_wheel(package, wheels, "", "--compatibility", "linux")
        _check_wheel(_only(wheels, "*.whl"), "")
        out.mkdir(parents=True, exist_ok=True)
        return pathlib.Path(shutil.copy2(sdist, out))


def unpublished(directory: pathlib.Path, version: str, index: str = _PYPI) -> list[str]:
    """Remove from ``directory`` each file whose name the index holds: that file stays as it is
    there, and a build of a re-run differs from it. The names that are left, the source package
    last. Refuses a file of another name: the code that was built fills ``directory``, and PyPI lets
    the job that uploads it publish Pivot too."""
    own = f"incremental_python-{version}"
    for name in sorted(path.name for path in directory.iterdir()):
        if name != f"{own}.tar.gz" and not (name.startswith(f"{own}-") and name.endswith(".whl")):
            raise SystemExit(f"{name} is no file of incremental-python {version}")
    for name in published_files(version, index):
        (directory / name).unlink(missing_ok=True)
    left = sorted(path.name for path in directory.iterdir())
    return sorted(left, key=lambda name: name.endswith(".tar.gz"))


def published_tree(source: Source, index: str = _PYPI) -> str | None:
    """The git tree of the index's wheel of the pinned version for this machine, Linux on x86-64,
    or None where the index has none."""
    files = published_files(source.version, index)
    wheels = [name for name in files if name.endswith("manylinux_2_28_x86_64.whl")]
    if not wheels:
        return None
    (name,) = wheels
    with urllib.request.urlopen(files[name]["url"]) as answer:
        content = answer.read()
    if hashlib.sha256(content).hexdigest() != files[name]["sha256"]:
        raise SystemExit(f"{name} is not the file the index names")
    return _tree_of(io.BytesIO(content), name)


def _output(**values: str) -> None:
    """Say ``values``, and give them to the GitHub job as outputs."""
    lines = "".join(f"{key}={value}\n" for key, value in values.items())
    print(lines, end="")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as outputs:
            outputs.write(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--project", type=pathlib.Path, default=_REPO_ROOT)
    parser.add_argument("--index", default=_PYPI, help="the index's address, PyPI's by default")
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("published", help="the pinned version, and whether the index has it all")
    for kind in ("wheel", "sdist"):
        made = command.add_parser(kind, help=f"build the {kind} into OUT")
        made.add_argument("out", type=pathlib.Path)
    left = command.add_parser("unpublished", help="remove from DIRECTORY what the index has")
    left.add_argument("directory", type=pathlib.Path)
    command.add_parser("guard", help="the index's wheel of the pinned version is of its tree")
    args = parser.parse_args()

    source = pinned(args.project)
    match args.command:
        case "published":
            has = _sdist_name(source.version) in published_files(source.version, args.index)
            _output(version=source.version, tree=source.tree, published=str(has).lower())
        case "wheel":
            print(build_wheel(source, args.out))
        case "sdist":
            print(build_sdist(source, args.out))
        case "unpublished":
            print("\n".join(unpublished(args.directory, source.version, args.index)))
        case "guard":
            found = published_tree(source, args.index)
            if found not in (None, source.tree):
                raise SystemExit(
                    f"the index's {_PACKAGE} {source.version} is of the tree {found}, and "
                    + f"{_FOLDER} is the tree {source.tree}: a version names one tree, so raise "
                    + f"the version in {_FOLDER}/Cargo.toml and packages/pivot/pyproject.toml"
                )
            where = "not on the index" if found is None else f"of the tree {found}"
            print(f"{_PACKAGE} {source.version}: {where}")
        case _:
            parser.error(f"no command {args.command}")


if __name__ == "__main__":
    main()
