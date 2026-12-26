from __future__ import annotations

import json
import os
import stat
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import types
from pivot.storage import cache, listing
from tests import helpers
from tests.cli import map_removal_project

if TYPE_CHECKING:
    import pathlib
    import subprocess

_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def plan(entries: dict[str, int]) -> Annotated[dict[str, str], directory]:
    files = {f"{name}.txt": str(value) for name, value in entries.items()}
    return {**files, "own.pvt": "path: a.txt\\nhash: 0123456789abcdef\\nsize: 1\\n"}


@stage
def pack(files: dict[str, str]) -> dict[str, int]:
    return {"n": len(files)}


with Pipeline("p") as pipeline:
    pack(plan(pipeline.input("plan.yaml", t=dict[str, int])))
"""
"""`p/plan` writes a directory holding its own `*.pvt` member, and `p/pack` reads that whole
directory."""

_REMOTE_CONFIG = """\
remotes:
  origin: s3://unused-bucket/cache
default_remote: origin
remote:
  retries: 0
  connect_timeout: 1
"""
"""A default remote, which `--allow-missing` needs, at an endpoint nothing answers
(``_UNREACHABLE_S3``): every object verify asks for is in the cache, so it reads no remote."""

_UNREACHABLE_S3 = {
    "AWS_ENDPOINT_URL": "http://127.0.0.1:9",
    "AWS_ACCESS_KEY_ID": "x",
    "AWS_SECRET_ACCESS_KEY": "x",
    "AWS_DEFAULT_REGION": "us-east-1",
}


def _helper_as_an_older_pivot_wrote_it(stages_dir: pathlib.Path) -> bytes:
    """Rewrite p/plan's lock as an older pivot writes it: schema 2, its entries at the top level,
    its directory output listing its files inline under that pivot's own hash (any valid one),
    and no listing file beside it. Return the listing's bytes, which this pivot derives from the
    inline list again."""
    lock_path = stages_dir / "p" / "plan.lock"
    listing_path = listing.output_listing_path(stages_dir, types.ArtifactIdentity("p/plan", None))
    data = yaml.safe_load(lock_path.read_text())
    data.update(data.pop("records", {}))
    data["schema_version"] = 2
    listed = listing_path.read_bytes()
    members = listing.decode(listed)
    (out,) = data["outs"]
    del out["listing"], out["nfiles"], out["size"]
    out["hash"] = "0123456789abcdef"
    out["manifest"] = [dict(file) for file in members["files"]]
    out["empty_dirs"] = members["empty_dirs"]
    lock_path.write_text(yaml.safe_dump(data, sort_keys=False))
    listing_path.unlink()
    return listed


def _helper_cache_entries(
    cache_root: pathlib.Path,
) -> dict[str, tuple[str, int, bytes | str | None]]:
    """Each entry under ``cache_root``, symlinks not followed, by relpath: its type and mode
    (``stat.filemode``), its mtime, and the bytes of a regular file or the text of a symlink."""
    entries = dict[str, tuple[str, int, bytes | str | None]]()
    for path in sorted(cache_root.rglob("*")):
        found = os.lstat(path)
        content: bytes | str | None = None
        if stat.S_ISREG(found.st_mode):
            content = path.read_bytes()
        elif stat.S_ISLNK(found.st_mode):
            content = os.readlink(path)
        entries[str(path.relative_to(cache_root))] = (
            stat.filemode(found.st_mode),
            found.st_mtime_ns,
            content,
        )
    return entries


def _helper_verdict(proc: subprocess.CompletedProcess[str]) -> object:
    """Whether `pivot verify --json` passed, with each stage's status and reason; its stdout
    when that holds no JSON document (the command failed before it printed one)."""
    try:
        document = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return proc.stdout
    return {
        "passed": document["passed"],
        "stages": {
            stage["name"]: (stage["status"], stage["reason"]) for stage in document["stages"]
        },
    }


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("verify", "--json"), id="verify"),
        pytest.param(("verify", "--allow-missing", "--json"), id="allow-missing"),
    ],
)
def test_verify_of_an_older_pivots_lock_writes_nothing_in_the_cache(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """p/plan's lock is an older pivot's: its directory output is listed inline, no listing file
    stands beside it, and the cache lacks the listing object. Besides its walk, `pivot verify`
    reads that lock for p/plan's outputs, for p/pack's dependency on p/plan's directory and for
    p/plan's `own.pvt`, which it leaves out of the tracked files, and with `--allow-missing` once
    more for p/plan's reads. It only checks: every entry of the cache stays as it was (type, mode,
    mtime and bytes). Its verdict is the one it gave when those reads stored the listing in the
    cache: both stages pass, the listing object counted as present, as the run's read of the lock
    leaves it."""
    root, home = map_removal_project.project(tmp_path, _PIPELINE, plan={"a": 1, "b": 2})
    (root / ".pivot" / "config.yaml").write_text(_REMOTE_CONFIG)
    listed = _helper_as_an_older_pivot_wrote_it(root / ".pivot" / "stages")
    cache_root = root / ".pivot" / "cache"
    cache.get_cache_path(cache_root / "files", listing.digest(listed)).unlink()
    before = _helper_cache_entries(cache_root)

    proc = helpers.run_pivot(root, home, *args, extra_env=_UNREACHABLE_S3)

    assert {
        "exit": proc.returncode,
        "verdict": _helper_verdict(proc),
        "cache": _helper_cache_entries(cache_root),
    } == {
        "exit": 0,
        "verdict": {
            "passed": True,
            "stages": {"p/plan": ("passed", ""), "p/pack": ("passed", "")},
        },
        "cache": before,
    }, proc.stdout + proc.stderr
