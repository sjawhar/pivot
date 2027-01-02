#!/usr/bin/env python3
"""Ask PyPI what it holds of ``incremental-python``, which decides whether a stage's result still
holds, in the version that Pivot pins.

https://github.com/sjawhar/incremental builds and publishes it. The version is the one
``packages/pivot/pyproject.toml`` requires. Pivot's own tests run with the source that
``[tool.uv.sources]`` names in ``pyproject.toml``, checked against the hash in ``uv.lock``. A version
names one commit for ever: PyPI keeps each file it took, so a pin that moves to another commit under
the same version would install a wheel that the tests did not run with (``guard``).

The source package of a version goes up last. So PyPI has it only once it has all the wheels
(``published``), and the Release workflow releases no Pivot before (``--require``).

## Usage

    python3 scripts/engine_on_pypi.py published [--require]
    python3 scripts/engine_on_pypi.py guard
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from typing import NamedTuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PACKAGE = "incremental-python"
_PYPI = "https://pypi.org"
# Loads the module and the package of a wheel unpacked at argv[1], checks that they are of one
# build, and says the commit of that build.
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
    commit: str
    version: str


def pinned(project: pathlib.Path) -> Source:
    """The package that ``project``'s pyproject files and ``uv.lock`` pin."""
    required = tomllib.loads((project / "packages/pivot/pyproject.toml").read_text("utf-8"))
    versions = [
        found[1]
        for line in required["project"]["dependencies"]
        if (found := re.fullmatch(rf"{_PACKAGE}\s*==\s*([^\s;,]+)", line)) is not None
    ]
    if len(versions) != 1:
        raise SystemExit(f"packages/pivot/pyproject.toml requires no one version of {_PACKAGE}")
    source = tomllib.loads((project / "pyproject.toml").read_text("utf-8"))
    named = source["tool"]["uv"]["sources"][_PACKAGE]
    url, subdirectory = named["url"], named["subdirectory"]
    lock = tomllib.loads((project / "uv.lock").read_text("utf-8"))
    locked = [package for package in lock["package"] if package["name"] == _PACKAGE]
    if [(package["source"], package["version"]) for package in locked] != [
        ({"url": url, "subdirectory": subdirectory}, versions[0])
    ]:
        raise SystemExit(
            f"uv.lock does not hold {_PACKAGE} {versions[0]} from {subdirectory} of {url}: "
            + "run `uv lock`"
        )
    commit = re.search(r"/([0-9a-f]{40})\.tar\.gz$", url)
    if commit is None:
        raise SystemExit(f"{url} names no commit")
    return Source(commit[1], versions[0])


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


def _commit_of(wheel: io.BytesIO, name: str) -> str:
    """The commit of the wheel's build, once its module loads here with the package of that
    build."""
    with tempfile.TemporaryDirectory() as into:
        with zipfile.ZipFile(wheel) as held:
            held.extractall(into)
        said = subprocess.run(
            [sys.executable, "-I", "-c", _LOADS, into], capture_output=True, text=True, check=False
        )
    if said.returncode != 0:
        raise SystemExit(f"{name} does not load with its own package:\n{said.stderr}")
    return said.stdout.strip()


def published_commit(source: Source, index: str = _PYPI) -> str | None:
    """The commit of the index's wheel of the pinned version for this machine, Linux on x86-64,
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
    return _commit_of(io.BytesIO(content), name)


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
    asked = command.add_parser("published", help="the pinned version, and whether the index has it")
    asked.add_argument("--require", action="store_true", help="fail where the index lacks it")
    command.add_parser("guard", help="the index's wheel of the pinned version is of its commit")
    args = parser.parse_args()

    source = pinned(args.project)
    match args.command:
        case "published":
            has = _sdist_name(source.version) in published_files(source.version, args.index)
            _output(version=source.version, commit=source.commit, published=str(has).lower())
            if args.require and not has:
                raise SystemExit(
                    f"the index lacks {_PACKAGE} {source.version}, and no Pivot is released before "
                    + "it is there: publish it from sjawhar/incremental, then run this again"
                )
        case "guard":
            found = published_commit(source, args.index)
            if found not in (None, source.commit):
                raise SystemExit(
                    f"the index's {_PACKAGE} {source.version} is of commit {found}, and Pivot "
                    + f"pins {source.commit}: a version names one commit, so pin another version"
                )
            where = "not on the index" if found is None else f"of {found}"
            print(f"{_PACKAGE} {source.version}: {where}")
        case _:
            parser.error(f"no command {args.command}")


if __name__ == "__main__":
    main()
