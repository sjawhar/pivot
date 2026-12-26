"""The `.gitignore` files Pivot writes for the `.pivot` marker, the state directory and the cache:
when, with which bytes, and with which mode."""

from __future__ import annotations

import os
import pathlib
import shutil
import stat
import subprocess
import sys
from typing import TYPE_CHECKING

import boto3
import pytest
import xxhash
import yaml

from conftest import isolated_pivot_dir
from pivot import cli
from pivot import state_dir as state_dir_mod
from pivot.storage import listing
from tests import helpers

if TYPE_CHECKING:
    import click.testing

# In the default layout, only `init` writes `.pivot/.gitignore`, as on 0.5.2.
#
# A state directory gets its ignore file only when Pivot creates it, and `.pivot` already exists.
# So `list`, `dag` and `status` leave a deleted `.pivot/.gitignore` deleted, and run in a `.pivot`
# the user cannot write (mode 0555), with or without the file.

_DEFAULT_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""


def _project(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "input.txt").write_text("input\n")
    (root / "pipeline.py").write_text(_DEFAULT_PIPELINE)
    assert helpers.run_pivot(root, home, "repro").returncode == 0
    return home, root


@pytest.mark.parametrize("args", [("list",), ("dag",), ("status",)], ids=lambda a: "-".join(a))
def test_read_commands_do_not_recreate_a_deleted_ignore_file(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    """Like 0.5.2, a command other than `init` leaves a deleted `.pivot/.gitignore` deleted."""
    home, root = _project(tmp_path)
    (root / ".pivot" / ".gitignore").unlink()

    result = helpers.run_pivot(root, home, *args)

    assert result.returncode == 0, result.stdout + result.stderr
    assert not (root / ".pivot" / ".gitignore").exists()


@pytest.mark.parametrize("layout", ["absent", "present"])
@pytest.mark.parametrize("args", [("list",), ("dag",), ("status",)], ids=lambda a: "-".join(a))
def test_read_commands_run_in_a_read_only_pivot_directory(
    tmp_path: pathlib.Path, layout: str, args: tuple[str, ...]
) -> None:
    """Like 0.5.2, these exit 0 when `.pivot` is mode 0555, with or without the ignore file."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permission bits")
    home, root = _project(tmp_path)
    if layout == "absent":
        (root / ".pivot" / ".gitignore").unlink()
    (root / ".pivot").chmod(0o555)
    try:
        result = helpers.run_pivot(root, home, *args)
    finally:
        (root / ".pivot").chmod(0o755)

    output = result.stdout + result.stderr
    assert "Traceback" not in output, output
    assert result.returncode == 0, output


# `.gitignore` creation, bytes and mode, and config locking, for each state layout.
#
# Under umask 0002 and 0022, every command exits 0, as on 0.5.2. The one intended difference from
# 0.5.2: a configured state directory that Pivot creates gets the default template (0.5.2 wrote
# none there, because it kept its state in `.pivot`).

_DRIVER_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""


_UMASKS = [0o002, 0o022]


class _Project:
    umask: int
    home: pathlib.Path
    root: pathlib.Path

    def __init__(self, base: pathlib.Path, umask: int) -> None:
        self.umask = umask
        self.home = base / "home"
        self.root = base / "proj"
        self.home.mkdir(parents=True)
        self.root.mkdir()
        for args in (
            ("init", "-q", "-b", "main"),
            ("config", "user.email", "t@e.com"),
            ("config", "user.name", "t"),
        ):
            assert self.run("git", *args).returncode == 0
        (self.root / "data" / "raw").mkdir(parents=True)
        (self.root / "data" / "raw" / "input.txt").write_text("input\n")
        (self.root / "pipeline.py").write_text(_DRIVER_PIPELINE)
        assert self.pivot("init").returncode == 0

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = helpers.cli_env(self.home)
        umask = self.umask
        return subprocess.run(
            args,
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
            env=env,
            preexec_fn=lambda: os.umask(umask),  # noqa: PLW0108
        )

    def pivot(self, *args: str) -> subprocess.CompletedProcess[str]:
        result = self.run(helpers.PIVOT, *args)
        assert result.returncode == 0, (args, result.stdout + result.stderr)
        return result

    def file_mode(self) -> int:
        return 0o666 & ~self.umask


def _mode(path: pathlib.Path) -> int | None:
    return stat.S_IMODE(path.stat().st_mode) if os.path.lexists(path) else None


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_a_default_init_writes_the_template(tmp_path: pathlib.Path, umask: int) -> None:
    proj = _Project(tmp_path, umask)

    gitignore = proj.root / ".pivot" / ".gitignore"
    assert gitignore.read_text() == state_dir_mod.STATE_GITIGNORE_CONTENT
    assert _mode(gitignore) == proj.file_mode()


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_b_repro_creates_a_configured_state_dir_with_the_template(
    tmp_path: pathlib.Path, umask: int
) -> None:
    proj = _Project(tmp_path, umask)
    (proj.root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: altstate\n")

    proj.pivot("repro")

    gitignore = proj.root / "altstate" / ".gitignore"
    assert gitignore.read_text() == state_dir_mod.STATE_GITIGNORE_CONTENT
    assert _mode(gitignore) == proj.file_mode()


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_c_config_set_creates_the_state_dir_with_only_the_template(
    tmp_path: pathlib.Path, umask: int
) -> None:
    proj = _Project(tmp_path, umask)

    proj.pivot("config", "set", "core.state_dir", "st2")

    assert sorted(os.listdir(proj.root / "st2")) == [".gitignore"]
    assert (proj.root / "st2" / ".gitignore").read_text() == state_dir_mod.STATE_GITIGNORE_CONTENT
    assert _mode(proj.root / "st2" / ".gitignore") == proj.file_mode()
    assert sorted(os.listdir(proj.root / ".pivot")) == [
        ".gitignore",
        "config.yaml",
        "config.yaml.lock",
        "stages",
    ]


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_d_a_pre_existing_state_dir_gets_a_template_only_from_init_force(
    tmp_path: pathlib.Path, umask: int
) -> None:
    proj = _Project(tmp_path, umask)
    (proj.root / "pre").mkdir()
    (proj.root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: pre\n")
    gitignore = proj.root / "pre" / ".gitignore"

    for command in ("list", "status", "repro", "commit"):
        proj.pivot(command)
        assert not os.path.lexists(gitignore), command

    result = proj.pivot("init", "--force")

    assert gitignore.read_text() == state_dir_mod.STATE_GITIGNORE_CONTENT
    assert _mode(gitignore) == proj.file_mode()
    assert "  pre/.gitignore" in result.stdout.splitlines(), result.stdout


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_e_a_custom_state_dir_gitignore_is_never_replaced(
    tmp_path: pathlib.Path, umask: int
) -> None:
    proj = _Project(tmp_path, umask)
    (proj.root / "cus").mkdir()
    gitignore = proj.root / "cus" / ".gitignore"
    gitignore.write_text("user-rule\n")
    (proj.root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: cus\n")

    for command in (("repro",), ("init", "--force"), ("status",)):
        proj.pivot(*command)
        assert gitignore.read_text() == "user-rule\n", command


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_f_a_deleted_default_gitignore_returns_only_with_init_force(
    tmp_path: pathlib.Path, umask: int
) -> None:
    proj = _Project(tmp_path, umask)
    gitignore = proj.root / ".pivot" / ".gitignore"
    gitignore.unlink()

    for command in ("list", "status", "repro", "commit"):
        proj.pivot(command)
        assert not os.path.lexists(gitignore), command

    proj.pivot("init", "--force")

    assert gitignore.read_text() == state_dir_mod.STATE_GITIGNORE_CONTENT
    assert _mode(gitignore) == proj.file_mode()


@pytest.mark.parametrize("umask", _UMASKS, ids=["umask0002", "umask0022"])
def test_g_config_writes_hold_a_lock_and_keep_the_config_private(
    tmp_path: pathlib.Path, umask: int
) -> None:
    proj = _Project(tmp_path, umask)
    pivot_dir = proj.root / ".pivot"
    assert sorted(os.listdir(pivot_dir)) == [".gitignore", "stages"]

    proj.pivot("config", "set", "core.max_workers", "3")

    assert sorted(os.listdir(pivot_dir)) == [
        ".gitignore",
        "config.yaml",
        "config.yaml.lock",
        "stages",
    ]
    assert _mode(pivot_dir / "config.yaml") == 0o600
    assert _mode(pivot_dir / "config.yaml.lock") == proj.file_mode()

    proj.pivot("config", "set", "--global", "core.max_workers", "4")

    global_dir = proj.home / ".config" / "pivot"
    assert sorted(os.listdir(global_dir)) == ["config.yaml", "config.yaml.lock"]
    assert _mode(global_dir / "config.yaml") == 0o600

    proj.pivot("config", "unset", "core.max_workers")

    assert sorted(os.listdir(pivot_dir)) == [
        ".gitignore",
        "config.yaml",
        "config.yaml.lock",
        "stages",
    ]
    assert (pivot_dir / "config.yaml").read_text() == "{}\n"


# A custom cache below core.state_dir retains its state ignore template.


def test_track_ignores_a_custom_cache_inside_a_new_state_directory(tmp_path: pathlib.Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    for args in (
        ("init", "-q"),
        ("config", "user.email", "t@example.com"),
        ("config", "user.name", "t"),
    ):
        assert helpers.run_cli(root, home, "git", *args).returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "data").mkdir()
    (root / "data" / "item.txt").write_text("item\n")
    assert helpers.run_cli(root, home, "git", "add", "-A").returncode == 0
    assert helpers.run_cli(root, home, "git", "commit", "-qm", "base").returncode == 0
    (root / ".pivot" / "config.yaml").write_text(
        "core:\n  state_dir: fresh\ncache:\n  dir: fresh/custom-cache\n"
    )

    tracked = helpers.run_pivot(root, home, "track", "data/item.txt")

    assert tracked.returncode == 0, tracked.stdout + tracked.stderr
    assert (root / "fresh" / ".gitignore").read_text() == state_dir_mod.STATE_GITIGNORE_CONTENT
    status = helpers.run_cli(root, home, "git", "status", "--porcelain", "-uall")
    assert status.returncode == 0, status.stderr
    assert not any(
        line.endswith("custom-cache") or "custom-cache/" in line
        for line in status.stdout.splitlines()
    )


# A command that only locates the cache (`config.locate_cache_dir`) can still create it: the
# run's read of a lock an older pivot wrote, and that of a command that decides no stage, stores
# each directory listing the lock holds inline, and `get` takes the naming lock in the cache it
# restores from. When either creates a custom cache below core.state_dir, the creation gives the
# cache its ignore file, as it does for any writer, so git status lists none of its files.
# `checkout`, a writer, creates the cache the same way. `status`, a prediction, stores nothing.

_OLDER_LOCK_PIPELINE = """\
import pathlib
import shutil
import tempfile
from typing import TypedDict

from pivot import Pipeline, stage


class Copied(TypedDict):
    tree: pathlib.Path


@stage
def copy(corpus: pathlib.Path) -> Copied:
    out = pathlib.Path(tempfile.mkdtemp()) / "tree"
    shutil.copytree(corpus, out)
    return {"tree": out}


with Pipeline("t") as pipeline:
    copy(pipeline.input("corpus", t=pathlib.Path))
"""

_CACHE_GITIGNORE = b"# Pivot cache; never commit it\n*\n"


def _helper_rewrite_as_older_lock(lock_path: pathlib.Path) -> None:
    """Rewrite a lock as pivot 0.5.9 wrote it: schema 2, each directory listing its files inline
    (its old hash any valid one), and remove the listing files, which no older pivot wrote."""
    stages_dir = lock_path.parent.parent
    listings = {listing.digest(p.read_bytes()): p for p in stages_dir.rglob("*.listing")}
    data = yaml.safe_load(lock_path.read_text())
    data.update(data.pop("records", {}))
    data["schema_version"] = 2
    for entry in data["deps"] + data["outs"]:
        if "listing" not in entry:
            continue
        members = listing.decode(listings[entry.pop("listing")].read_bytes())
        del entry["nfiles"], entry["size"]
        entry["hash"] = "0123456789abcdef"
        entry["manifest"] = [dict(file) for file in members["files"]]
        entry["empty_dirs"] = members["empty_dirs"]
    lock_path.write_text(yaml.safe_dump(data, sort_keys=False))
    for path in listings.values():
        path.unlink()


def _helper_cache_project(
    tmp_path: pathlib.Path, config_text: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """A `helpers.git_project` with `config_text` as its config and the one-stage pipeline
    above; nothing has run yet. Its home and its root."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text(config_text)
    (root / "pipeline.py").write_text(_OLDER_LOCK_PIPELINE)
    corpus = root / "data" / "raw" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "a.txt").write_text("a")
    return home, root


def _helper_custom_cache_project(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A git project with `core.state_dir: state` and `cache.dir: state/objects`, after a
    `repro`: its home, its root and its cache."""
    home, root = _helper_cache_project(
        tmp_path, "core:\n  state_dir: state\ncache:\n  dir: state/objects\n"
    )
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    cache = root / "state" / "objects"
    assert (cache / ".gitignore").is_file(), "precondition: a writer gives the cache its ignore"
    return home, root, cache


def _helper_untracked(root: pathlib.Path, home: pathlib.Path, cache: pathlib.Path) -> list[str]:
    """The files under ``cache`` that `git status` lists as untracked."""
    status = helpers.run_cli(
        root, home, "git", "status", "--porcelain", "--untracked-files=all", "--", str(cache)
    )
    assert status.returncode == 0, status.stderr
    return status.stdout.splitlines()


def _helper_objects_on_disk(cache: pathlib.Path) -> list[pathlib.Path]:
    """Every file under ``cache`` but its own ignore file."""
    return [path for path in cache.rglob("*") if path.is_file() and path != cache / ".gitignore"]


def _helper_assert_has_its_file_and_is_clean(
    root: pathlib.Path, home: pathlib.Path, cache: pathlib.Path
) -> None:
    """The cache holds its own ignore file and git lists none of its objects. The control removes
    that file: git then lists the objects, so nothing else hid them."""
    assert _helper_objects_on_disk(cache), f"precondition: objects on disk under {cache}"
    assert (cache / ".gitignore").read_bytes() == _CACHE_GITIGNORE
    assert _helper_untracked(root, home, cache) == []
    (cache / ".gitignore").unlink()
    assert _helper_untracked(root, home, cache), "control: without its file, git lists the objects"


def test_an_older_lock_read_gives_the_custom_cache_it_creates_its_ignore_file(
    tmp_path: pathlib.Path,
) -> None:
    home, root, cache = _helper_custom_cache_project(tmp_path)
    _helper_rewrite_as_older_lock(root / "state" / "stages" / "t" / "copy.lock")
    shutil.rmtree(cache)

    result = helpers.run_pivot(root, home, "checkout")

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "written by an older pivot" in output, output
    assert (cache / "files").is_dir(), "precondition: the read stored the inline listings"
    _helper_assert_has_its_file_and_is_clean(root, home, cache)


def test_a_get_that_creates_the_custom_cache_gives_it_its_ignore_file(
    tmp_path: pathlib.Path,
) -> None:
    """`get` of a directory output, in a checkout with no cache and no remote, creates the cache
    to restore from before it finds the objects missing."""
    home, root, cache = _helper_custom_cache_project(tmp_path)
    assert helpers.run_cli(root, home, "git", "add", "-A").returncode == 0
    assert helpers.run_cli(root, home, "git", "commit", "-qm", "base").returncode == 0
    shutil.rmtree(cache)
    shutil.rmtree(root / "data" / "t" / "copy" / "tree.dat")

    result = helpers.run_pivot(root, home, "get", "--rev", "HEAD", "t/copy")

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "No remotes configured" in output, output  # precondition: nothing to download
    assert cache.is_dir(), "precondition: get created the cache"
    _helper_assert_has_its_file_and_is_clean(root, home, cache)


_NO_FILE_WARNING = "has no .gitignore"
_REFUSED = "holds paths Pivot reads or writes in the workspace"


def _helper_no_file_warnings(output: str, cache: pathlib.Path) -> list[str]:
    """The lines of ``output`` that warn ``cache`` has no ignore file."""
    return [line for line in output.splitlines() if _NO_FILE_WARNING in line and str(cache) in line]


def test_a_get_from_a_cache_without_its_file_warns_and_writes_nothing(
    tmp_path: pathlib.Path,
) -> None:
    """`get` restoring from the cache writes the naming lock and the register there, so it warns
    like any writer about a cache in the project that has no ignore file."""
    home, root = _helper_cache_project(tmp_path, "cache:\n  dir: objects\n")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    cache = root / "objects"
    (cache / ".gitignore").unlink()
    shutil.rmtree(root / "data" / "t" / "copy" / "tree.dat")

    output = helpers.ok(helpers.run_pivot(root, home, "get", "--rev", "HEAD", "t/copy"))

    assert "from cache" in output, "precondition: restored from the cache, nothing downloaded"
    assert not os.path.lexists(cache / ".gitignore")
    assert len(_helper_no_file_warnings(output, cache)) == 1, output


_SPLIT_PIPELINE = """\
from typing import TypedDict

from pivot import Pipeline, stage


class Parts(TypedDict):
    head: str
    tail: str


@stage
def split() -> Parts:
    return {"head": "the head", "tail": "the tail"}


with Pipeline("s") as pipeline:
    split()
"""


@pytest.mark.usefixtures("moto_services")
def test_a_get_whose_download_fails_warns_before_it_writes(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """A file target missing from the cache goes straight to the remote, whose download writes
    into the cache before the restore's own warning. With the remote holding the other of the
    stage's two objects, the download fails, and the warning was given before it."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: objects\n")
    (root / "pipeline.py").write_text(_SPLIT_PIPELINE)
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    helpers.ok(helpers.run_cli(root, home, "git", "add", "pipeline.py", ".pivot"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    tail = (root / "data" / "s" / "split" / "tail.txt").read_bytes()
    s3 = boto3.client(
        "s3",
        endpoint_url=moto_services["s3"],
        region_name="us-east-1",
        aws_access_key_id="x",
        aws_secret_access_key="x",
    )
    bucket = f"partial-get-{tmp_path.name[-8:].lower().replace('_', '-')}"
    s3.create_bucket(Bucket=bucket)  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
    held = xxhash.xxh64(tail).hexdigest()
    s3.put_object(  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
        Bucket=bucket, Key=f"cache/files/{held[:2]}/{held[2:]}", Body=tail
    )
    (root / ".pivot" / "config.yaml").write_text(
        f"cache:\n  dir: objects\nremotes:\n  origin: s3://{bucket}/cache\ndefault_remote: origin\n"
    )
    cache = root / "objects"
    shutil.rmtree(cache / "files")
    (cache / ".gitignore").unlink()
    (root / "data" / "s" / "split" / "head.txt").unlink()
    env = {
        "AWS_ENDPOINT_URL": moto_services["s3"],
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }

    # `tail.txt` is present, so `get` keeps it and restores `head.txt` alone.
    result = helpers.run_pivot(root, home, "get", "--rev", "HEAD", "s/split", extra_env=env)

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "failed to download from remote" in output, output
    assert not os.path.lexists(cache / ".gitignore")
    assert len(_helper_no_file_warnings(output, cache)) == 1, output


# Pivot writes the cache's file only into a cache root it creates. A cache that exists without
# it (one an older Pivot filled, or one made with `mkdir`) gets no file, which could hide the
# user's own files there; each writer command warns once, naming the directory and the line to
# add. A cache outside the project gets no file, and a writer runs on when it cannot write one.


@pytest.mark.parametrize(
    "cache_value",
    [
        pytest.param(".pivot/objects", id="inside-the-default-state-dir"),
        pytest.param("objects", id="outside-any-state-dir"),
    ],
)
def test_repro_gives_a_new_cache_in_the_project_its_ignore_file(
    tmp_path: pathlib.Path, cache_value: str
) -> None:
    home, root = _helper_cache_project(tmp_path, f"cache:\n  dir: {cache_value}\n")

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    _helper_assert_has_its_file_and_is_clean(root, home, root / cache_value)


@pytest.mark.parametrize("cache_value", [".pivot/objects", "objects"])
def test_each_writer_warns_about_a_cache_without_its_file_and_writes_nothing(
    tmp_path: pathlib.Path, cache_value: str
) -> None:
    """A cache an older pivot filled without the file, imitated by deleting it."""
    home, root = _helper_cache_project(tmp_path, f"cache:\n  dir: {cache_value}\n")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    cache = root / cache_value
    (cache / ".gitignore").unlink()

    first = helpers.ok(helpers.run_pivot(root, home, "repro"))
    second = helpers.ok(helpers.run_pivot(root, home, "repro", "--force"))

    assert not os.path.lexists(cache / ".gitignore")
    assert _helper_untracked(root, home, cache), "the objects stay visible, as the warning says"
    for output in (first, second):
        warnings = _helper_no_file_warnings(output, cache)
        assert len(warnings) == 1, output
        assert f"echo '*' > {cache / '.gitignore'}" in warnings[0], warnings[0]


def test_repro_warns_about_a_cache_made_by_hand_and_writes_nothing(tmp_path: pathlib.Path) -> None:
    home, root = _helper_cache_project(
        tmp_path, "core:\n  state_dir: state\ncache:\n  dir: state/objects\n"
    )
    cache = root / "state" / "objects"
    cache.mkdir(parents=True)

    output = helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert _helper_objects_on_disk(cache), "precondition: repro stored objects in the cache"
    assert not os.path.lexists(cache / ".gitignore")
    assert len(_helper_no_file_warnings(output, cache)) == 1, output


def test_repro_keeps_a_cache_ignore_file_the_user_wrote(tmp_path: pathlib.Path) -> None:
    home, root = _helper_cache_project(tmp_path, "cache:\n  dir: objects\n")
    (root / "objects").mkdir()
    (root / "objects" / ".gitignore").write_bytes(b"files/\n")

    output = helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert (root / "objects" / ".gitignore").read_bytes() == b"files/\n"
    assert _helper_no_file_warnings(output, root / "objects") == []


@pytest.mark.parametrize(
    ("cache_value", "user_file"),
    [
        pytest.param("work", "work/projects/plan.md", id="a-directory-named-like-the-register"),
        pytest.param("data", "data/files/x.csv", id="a-directory-named-like-the-object-store"),
    ],
)
def test_a_writer_never_hides_a_users_file_in_the_cache_directory(
    tmp_path: pathlib.Path, cache_value: str, user_file: str
) -> None:
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text(f"cache:\n  dir: {cache_value}\n")
    (root / user_file).parent.mkdir(parents=True)
    (root / user_file).write_text("the user's own file\n")
    (root / "inputs").mkdir()
    (root / "inputs" / "a.csv").write_text("a\n")

    output = helpers.ok(helpers.run_pivot(root, home, "track", "inputs/a.csv"))

    cache = root / cache_value
    assert (cache / "files").is_dir(), "precondition: track stored the object in the cache"
    assert not os.path.lexists(cache / ".gitignore")
    assert _helper_untracked(root, home, root / user_file) == [f"?? {user_file}"]
    assert len(_helper_no_file_warnings(output, cache)) == 1, output


# A cache directory in the project is kept out of git as a whole, so it must not hold a path
# Pivot reads or writes in the workspace: the pipeline, `track`, `import --out` and `get -o` each
# refuse such a path before anything is written, naming the cache and the path.


def _helper_assert_refused(
    result: subprocess.CompletedProcess[str], cache: pathlib.Path, inside: str
) -> None:
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert _REFUSED in output, output
    assert str(cache) in output and inside in output, output
    assert "Traceback" not in output, output


@pytest.mark.parametrize(
    ("cache_value", "inside"),
    [
        pytest.param("data/t", "data/t/copy/tree.dat", id="a-stage-output"),
        pytest.param("data/raw", "data/raw/corpus", id="a-pipeline-input"),
    ],
)
def test_repro_refuses_a_cache_that_holds_a_path_of_the_pipeline(
    tmp_path: pathlib.Path, cache_value: str, inside: str
) -> None:
    home, root = _helper_cache_project(tmp_path, f"cache:\n  dir: {cache_value}\n")

    result = helpers.run_pivot(root, home, "repro")

    _helper_assert_refused(result, root / cache_value, inside)
    assert not os.path.lexists(root / ".pivot" / "stages" / "t" / "copy.lock")
    assert not os.path.lexists(root / cache_value / ".gitignore")
    assert not os.path.lexists(root / cache_value / "files")


# Instance p/cut@<key> of a mapped stage writes data/p/cut@<key>.txt (a file), data/p/cut@<key>/
# head.txt and tail.txt (keyed outputs), or data/p/cut@<key>/ (a directory).
_MAPPED_HEAD = """\
from typing import Annotated, TypedDict

from pivot import Pipeline, directory, metric, stage


@stage
def plan() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "a", "b.txt": "b"}


class Parts(TypedDict):
    head: str
    tail: str


"""
_MAPPED_KEYED = """\
@stage
def cut(entry: str) -> Parts:
    return {"head": entry[:1], "tail": entry[1:]}
"""
_MAPPED_METRIC = """\
@stage
def cut(entry: str) -> Annotated[dict[str, float], metric]:
    return {"length": float(len(entry))}
"""
_MAPPED_DIRECTORY = """\
@stage
def cut(entry: str) -> Annotated[dict[str, str], directory]:
    return {"x.txt": entry}
"""
_MAPPED_TAIL = """

with Pipeline("p") as pipeline:
    cut(pipeline.map(plan()))
"""


@pytest.mark.parametrize(
    ("cut", "named"),
    [
        pytest.param(
            _MAPPED_KEYED,
            ["data/p/cut@<key>/head.txt", "data/p/cut@<key>/tail.txt"],
            id="keyed-outputs",
        ),
        pytest.param(_MAPPED_DIRECTORY, ["data/p/cut@<key>"], id="a-directory-output"),
    ],
)
def test_repro_refuses_a_cache_named_as_a_mapped_stage_instance_output(
    tmp_path: pathlib.Path, cut: str, named: list[str]
) -> None:
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: data/p/cut@a\n")
    (root / "pipeline.py").write_text(_MAPPED_HEAD + cut + _MAPPED_TAIL)

    result = helpers.run_pivot(root, home, "repro")

    _helper_assert_refused(result, root / "data" / "p" / "cut@a", "data/p/cut@<key>")
    refusals = [
        line.removeprefix("  - the outputs of the instances of mapped stage 'p/cut' ").strip()
        for line in (result.stdout + result.stderr).splitlines()
        if "mapped stage 'p/cut'" in line
    ]
    assert refusals == named, result.stdout + result.stderr
    assert not os.path.lexists(root / "data" / "p" / "cut@a")


def test_repro_refuses_a_cache_an_instance_directory_links_to(tmp_path: pathlib.Path) -> None:
    """`metrics/p` a link (dangling until the cache exists) to the cache `store`: every instance
    output `metrics/p/cut@<key>.yaml` would land in the cache."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: store\n")
    (root / "pipeline.py").write_text(_MAPPED_HEAD + _MAPPED_METRIC + _MAPPED_TAIL)
    (root / "metrics").mkdir()
    (root / "metrics" / "p").symlink_to("../store", target_is_directory=True)

    result = helpers.run_pivot(root, home, "repro")

    _helper_assert_refused(result, root / "store", "metrics/p/cut@<key>.yaml")
    assert not os.path.lexists(root / "store")


@pytest.mark.parametrize(
    "cache_value",
    [
        pytest.param("data/q", id="outside-the-instance-directory"),
        pytest.param("data/p/objects", id="beside-the-instance-outputs"),
    ],
)
def test_repro_runs_a_mapped_stage_beside_a_cache_its_instances_never_write(
    tmp_path: pathlib.Path, cache_value: str
) -> None:
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text(f"cache:\n  dir: {cache_value}\n")
    (root / "pipeline.py").write_text(helpers.MAPPED_FILE_PIPELINE)

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    for output in ("data/p/cut@a.txt", "data/p/cut@b.txt"):
        assert _helper_untracked(root, home, root / output) == [f"?? {output}"]
    _helper_assert_has_its_file_and_is_clean(root, home, root / cache_value)


def test_track_refuses_a_target_inside_the_cache(tmp_path: pathlib.Path) -> None:
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: assets\n")
    (root / "assets").mkdir()
    (root / "assets" / "model.bin").write_bytes(b"weights")

    result = helpers.run_pivot(root, home, "track", "assets/model.bin")

    _helper_assert_refused(result, root / "assets", "assets/model.bin")
    assert sorted(os.listdir(root / "assets")) == ["model.bin"], "nothing was written"


def test_import_refuses_a_target_inside_the_cache(tmp_path: pathlib.Path) -> None:
    """Refused before the remote is read: the `.pvt` the user must commit would be hidden."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: data\n")

    result = helpers.run_pivot(
        root, home, "import", "https://github.com/example/repo", "x.csv", "--out", "data/raw/x.csv"
    )

    _helper_assert_refused(result, root / "data", "data/raw/x.csv")
    assert not os.path.lexists(root / "data")


def test_get_refuses_an_output_path_inside_the_cache(tmp_path: pathlib.Path) -> None:
    home, root = _helper_cache_project(tmp_path, "{}\n")
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: shared\n")

    result = helpers.run_pivot(
        root, home, "get", "--rev", "HEAD", "pipeline.py", "-o", "shared/out/pipeline.py"
    )

    _helper_assert_refused(result, root / "shared", "shared/out/pipeline.py")
    assert not os.path.lexists(root / "shared")


def test_get_refuses_a_restore_destination_inside_the_cache(tmp_path: pathlib.Path) -> None:
    """Without `-o` a target is restored to its own path, which is refused the same way."""
    home, root = _helper_cache_project(tmp_path, "{}\n")
    (root / "shared").mkdir()
    (root / "shared" / "notes.txt").write_text("the user's notes\n")
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: shared\n")
    (root / "shared" / "notes.txt").unlink()

    result = helpers.run_pivot(root, home, "get", "--rev", "HEAD", "shared/notes.txt")

    _helper_assert_refused(result, root / "shared", "shared/notes.txt")
    assert os.listdir(root / "shared") == [], "nothing was restored or written"


def test_get_of_a_file_runs_when_the_pipeline_is_refused(tmp_path: pathlib.Path) -> None:
    """`get` restores a file it needs no stage for when the pipeline cannot load, as for any other
    refusal of the pipeline."""
    home, root = _helper_cache_project(tmp_path, "{}\n")
    helpers.ok(helpers.run_cli(root, home, "git", "add", "-A"))
    helpers.ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: data/t\n")
    _helper_assert_refused(helpers.run_pivot(root, home, "repro"), root / "data" / "t", "data/t")

    helpers.ok(
        helpers.run_pivot(root, home, "get", "--rev", "HEAD", "pipeline.py", "-o", "restored.py")
    )

    assert (root / "restored.py").read_text() == _OLDER_LOCK_PIPELINE


def test_a_symlink_checkout_leaves_later_commands_running(tmp_path: pathlib.Path) -> None:
    """A stage output a symlink checkout made a link into the cache stands where it was declared,
    outside the cache, so the pipeline is not refused once it has run; an output declared inside
    the cache still is."""
    home, root = _helper_cache_project(
        tmp_path, "cache:\n  dir: objects\n  checkout_mode: symlink\n"
    )
    helpers.ok(helpers.run_pivot(root, home, "repro"))
    output = root / "data" / "t" / "copy" / "tree.dat"
    links = [path for path in (output, *output.rglob("*")) if path.is_symlink()]
    assert links, "precondition: the checkout linked the output into the cache"
    assert pathlib.Path(os.path.realpath(links[0])).is_relative_to(root / "objects")

    for command in (["status"], ["repro"], ["list"], ["checkout", "--checkout-mode", "copy"]):
        helpers.ok(helpers.run_pivot(root, home, *command))

    (root / ".pivot" / "config.yaml").write_text(
        "cache:\n  dir: data/t\n  checkout_mode: symlink\n"
    )
    result = helpers.run_pivot(root, home, "repro")
    _helper_assert_refused(result, root / "data" / "t", "data/t/copy/tree.dat")


_LIBRARY_RUN = """\
import importlib.util

from pivot.executor import core

spec = importlib.util.spec_from_file_location("project_pipeline", "pipeline.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
core.run(pipeline=module.pipeline)
"""


def test_a_library_run_refuses_a_pipeline_output_inside_the_cache(tmp_path: pathlib.Path) -> None:
    """A pipeline handed to the library skips discovery; the run refuses it when it starts."""
    home, root = _helper_cache_project(tmp_path, "cache:\n  dir: data/t\n")
    (root / "run_library.py").write_text(_LIBRARY_RUN)

    result = helpers.run_cli(root, home, sys.executable, "run_library.py")

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert _REFUSED in output and "data/t/copy/tree.dat" in output, output
    assert not os.path.lexists(root / ".pivot" / "stages" / "t" / "copy.lock")
    assert not os.path.lexists(root / "data" / "t" / ".gitignore")


# Both sides of each comparison are resolved, so a symbolic link in the state directory changes
# no answer.


def test_a_linked_state_directory_keeps_the_cache_out_of_its_stage_locks(
    tmp_path: pathlib.Path,
) -> None:
    """`.pivot` a link to `pivot-state`: `cache.dir: .pivot/stages/demo` overlaps the stage locks,
    so Pivot warns and uses `<state dir>/cache`, writing nothing among the locks."""
    root, home = helpers.git_project(tmp_path)
    (root / ".pivot").rename(root / "pivot-state")
    (root / ".pivot").symlink_to("pivot-state", target_is_directory=True)
    (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: .pivot/stages/demo\n")
    (root / "inputs").mkdir()
    (root / "inputs" / "a.csv").write_text("a\n")

    output = helpers.ok(helpers.run_pivot(root, home, "track", "inputs/a.csv"))

    assert "overlaps the stage-lock directory" in output, output
    assert not os.path.lexists(root / "pivot-state" / "stages" / "demo" / ".gitignore")
    assert (root / "pivot-state" / "cache" / "files").is_dir(), "the state cache took the object"


def test_a_linked_state_cache_in_the_project_gets_its_own_file(tmp_path: pathlib.Path) -> None:
    """`.pivot/cache` a link to `store` in the project: the state template's `/cache/` does not
    cover `store`, so Pivot gives it its own file when it creates it."""
    home, root = _helper_cache_project(tmp_path, "{}\n")
    (root / ".pivot" / "cache").symlink_to("../store", target_is_directory=True)

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    _helper_assert_has_its_file_and_is_clean(root, home, root / "store")


def test_no_command_writes_an_ignore_file_into_a_cache_outside_the_project(
    tmp_path: pathlib.Path,
) -> None:
    """`repro` fills it, `get` takes the naming lock in it, and `checkout` stores an older lock's
    inline listing in it: each creates the cache, and none writes a `.gitignore` there. `status`
    reads that lock and stores nothing, so it creates no cache."""
    outside = tmp_path / "outside-cache"
    home, root = _helper_cache_project(tmp_path, f"cache:\n  dir: {outside}\n")

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    assert _helper_objects_on_disk(outside), "precondition: repro filled the cache"
    assert not os.path.lexists(outside / ".gitignore"), "repro"

    assert helpers.run_cli(root, home, "git", "add", "-A").returncode == 0
    assert helpers.run_cli(root, home, "git", "commit", "-qm", "base").returncode == 0
    shutil.rmtree(outside)
    shutil.rmtree(root / "data" / "t" / "copy" / "tree.dat")

    get = helpers.run_pivot(root, home, "get", "--rev", "HEAD", "t/copy")

    assert get.returncode == 1, get.stdout + get.stderr
    assert "No remotes configured" in get.stdout + get.stderr, "precondition: nothing to download"
    assert outside.is_dir(), "precondition: get created the cache"
    assert not os.path.lexists(outside / ".gitignore"), "get"

    _helper_rewrite_as_older_lock(root / ".pivot" / "stages" / "t" / "copy.lock")
    shutil.rmtree(outside)

    status = helpers.run_pivot(root, home, "status")

    assert "written by an older pivot" in status.stdout + status.stderr, status.stderr
    assert not os.path.lexists(outside), "status stored nothing"

    checkout = helpers.run_pivot(root, home, "checkout")

    assert checkout.returncode == 1, checkout.stdout + checkout.stderr
    assert (outside / "files").is_dir(), "precondition: checkout stored the inline listing"
    assert not os.path.lexists(outside / ".gitignore"), "checkout"


@pytest.mark.parametrize(
    ("config_text", "state_value"),
    [
        pytest.param("{}\n", ".pivot", id="default-layout"),
        pytest.param("core:\n  state_dir: state\n", "state", id="configured-state-dir"),
    ],
)
def test_the_state_directory_template_covers_the_default_cache(
    tmp_path: pathlib.Path, config_text: str, state_value: str
) -> None:
    home, root = _helper_cache_project(tmp_path, config_text)

    helpers.ok(helpers.run_pivot(root, home, "repro"))

    cache = root / state_value / "cache"
    assert _helper_objects_on_disk(cache), f"precondition: objects on disk under {cache}"
    assert not os.path.lexists(cache / ".gitignore")
    assert _helper_untracked(root, home, cache) == []
    (root / state_value / ".gitignore").unlink()
    assert _helper_untracked(root, home, cache), "control: without the template, git lists them"


def test_a_writer_runs_when_it_cannot_write_the_cache_ignore_file(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`track`, in this process, creates the missing cache root `objects/`; writing its ignore
    file fails (`PermissionError`, as on a cache directory another user's process or a mount
    leaves read-only). The ignore file is best effort: the command tracks the file all the same,
    and nothing else changes."""
    real_create = state_dir_mod.create_gitignore_if_absent
    refused = list[pathlib.Path]()

    def create_or_refuse(
        path: pathlib.Path, content: str = state_dir_mod.STATE_GITIGNORE_CONTENT
    ) -> bool:
        if path.parent.name == "objects":
            refused.append(path)
            raise PermissionError(13, "Permission denied", str(path))
        return real_create(path, content)

    monkeypatch.setattr(state_dir_mod, "create_gitignore_if_absent", create_or_refuse)
    with isolated_pivot_dir(runner, tmp_path) as root:
        (root / ".pivot" / "config.yaml").write_text("cache:\n  dir: objects\n")
        (root / "inputs").mkdir()
        (root / "inputs" / "a.csv").write_text("a\n")

        result = runner.invoke(cli.cli, ["track", "inputs/a.csv"])

        assert result.exit_code == 0, result.output
        assert refused == [root / "objects" / ".gitignore"], "precondition: the write was tried"
        assert (root / "inputs" / "a.csv.pvt").is_file()
        digest = xxhash.xxh64(b"a\n").hexdigest()
        assert (root / "objects" / "files" / digest[:2] / digest[2:]).is_file()
        assert not os.path.lexists(root / "objects" / ".gitignore")


# `track` keeps what it writes under a new configured state directory out of git.
#
# `core.state_dir: fresh` is set in `.pivot/config.yaml` while `fresh/` does not exist yet (a hand
# edit, or a state directory the user deleted). `pivot track` writes its cache under `fresh/cache/`,
# and Pivot creates `fresh/` with its `.gitignore` before writing there, with or without a pipeline.

_TRACK_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("one.txt", t=str))
"""


def _exposed_state_files(root: pathlib.Path, home: pathlib.Path) -> list[str]:
    """Untracked, non-ignored files Pivot writes: anything under `fresh/` or `.pivot/` except
    the ignore file, the lock files meant to be committed, and the config the user edited."""
    status = helpers.run_cli(root, home, "git", "status", "--porcelain", "-uall")
    assert status.returncode == 0, status.stderr
    paths = [line[3:] for line in status.stdout.splitlines() if line.startswith("?? ")]
    return [
        path
        for path in paths
        if path.startswith(("fresh/", ".pivot/"))
        and path not in {"fresh/.gitignore", ".pivot/config.yaml"}
        and not path.startswith("fresh/stages/")
    ]


@pytest.mark.parametrize("with_pipeline", [True, False], ids=["pipeline", "no-pipeline"])
def test_track_keeps_what_it_writes_out_of_git(tmp_path: pathlib.Path, with_pipeline: bool) -> None:
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    for git_args in (
        ("init", "-q"),
        ("config", "user.email", "test@example.com"),
        ("config", "user.name", "test"),
    ):
        assert helpers.run_cli(root, home, "git", *git_args).returncode == 0
    assert helpers.run_pivot(root, home, "init").returncode == 0
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "raw" / "one.txt").write_text("one\n")
    if with_pipeline:
        (root / "pipeline.py").write_text(_TRACK_PIPELINE)
    assert helpers.run_cli(root, home, "git", "add", "-A").returncode == 0
    assert helpers.run_cli(root, home, "git", "commit", "-qm", "base").returncode == 0
    (root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: fresh\n")
    (root / "data" / "two.txt").write_text("two\n")

    result = helpers.run_pivot(root, home, "track", "data/two.txt")

    assert result.returncode == 0, result.stdout + result.stderr
    if (root / "fresh").exists():
        assert (root / "fresh" / ".gitignore").is_file(), sorted(
            str(p.relative_to(root)) for p in (root / "fresh").rglob("*")
        )
    assert _exposed_state_files(root, home) == []

    # A later state command keeps the runtime files ignored too.
    assert helpers.run_pivot(root, home, "status").returncode in {0, 1}
    assert _exposed_state_files(root, home) == []
