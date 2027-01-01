#!/usr/bin/env python3
"""Build the wheel of ``incremental-python``, which ``core.watch_undeclared`` needs.

The source is the archive ``[tool.uv.sources]`` names in ``pyproject.toml``, checked against the
hash ``uv.lock`` holds for it, so the wheel is of the commit Pivot's tests ran with. Its own
``wheel.sh`` builds the wheel for the machine it runs on and checks it.

The Release workflow runs this after a release and attaches the wheel to it. The wheel never goes
to ``dist/``: that job publishes every file there to PyPI, which refuses this wheel's version
(``0.1.0+g<commit>``).

## Usage

    uvx --from maturin==1.9.6 python3 scripts/build_recorder_wheel.py OUT
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import pathlib
import re
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
from typing import NamedTuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_PACKAGE = "incremental-python"


class Source(NamedTuple):
    url: str
    sha256: str
    commit: str
    subdirectory: str


def pinned(project: pathlib.Path) -> Source:
    """The source of the package that ``project``'s ``pyproject.toml`` and ``uv.lock`` pin."""
    source = tomllib.loads((project / "pyproject.toml").read_text("utf-8"))
    named = source["tool"]["uv"]["sources"][_PACKAGE]
    url, subdirectory = named["url"], named["subdirectory"]
    lock = tomllib.loads((project / "uv.lock").read_text("utf-8"))
    locked = [package for package in lock["package"] if package["name"] == _PACKAGE]
    if [package["source"] for package in locked] != [{"url": url, "subdirectory": subdirectory}]:
        raise SystemExit(
            f"uv.lock does not hold {_PACKAGE} from {subdirectory} of {url}: run `uv lock`"
        )
    commit = re.search(r"/([0-9a-f]{40})\.tar\.gz$", url)
    if commit is None:
        raise SystemExit(f"{url} names no commit")
    sha256 = locked[0]["sdist"]["hash"].removeprefix("sha256:")
    return Source(url, sha256, commit[1], subdirectory)


def build(source: Source, out: pathlib.Path) -> None:
    """Build the wheel of ``source`` into ``out``."""
    with urllib.request.urlopen(source.url) as answer:
        archive = answer.read()
    found = hashlib.sha256(archive).hexdigest()
    if found != source.sha256:
        raise SystemExit(f"{source.url} has the hash {found}, and uv.lock says {source.sha256}")
    with tempfile.TemporaryDirectory() as directory:
        with tarfile.open(fileobj=io.BytesIO(archive)) as held:
            held.extractall(directory, filter="data")
        (top,) = pathlib.Path(directory).iterdir()
        subprocess.run(
            ["bash", top / source.subdirectory / "wheel.sh", out.resolve()],
            env={**os.environ, "INCREMENTAL_COMMIT": source.commit},
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("out", type=pathlib.Path, help="the directory for the wheel")
    parser.add_argument("--project", type=pathlib.Path, default=_REPO_ROOT)
    args = parser.parse_args()
    build(pinned(args.project), args.out)


if __name__ == "__main__":
    main()
