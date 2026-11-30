"""`pivot pull` and `pivot fetch` with no targets, against a remote that also holds superseded
objects.

Each test drives the installed `pivot` binary in a real git project, as a user does. The source
project tracks `store/notes.txt` and runs one stage, `p/shout`, then changes both and pushes
again: its moto S3 remote then holds the objects of the first version, which nothing references
any more, beside those of the second, which the committed `.pvt` file and stage lock reference.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import boto3
import pytest
import xxhash

from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def shout(words: str) -> str:
    return words.upper()


with Pipeline("p") as pipeline:
    shout(pipeline.input("words.txt", t=str))
"""

_NOTES = "store/notes.txt"
_OUTPUT = "data/p/shout.txt"


class _MotoS3Client(Protocol):
    """The boto3 S3 calls these tests make; boto3 ships no stubs."""

    def create_bucket(self, **kwargs: object) -> object: ...

    def delete_object(self, **kwargs: object) -> object: ...

    def list_objects_v2(self, **kwargs: object) -> dict[str, object]: ...


def _ok(proc: subprocess.CompletedProcess[str]) -> str:
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    return out


def _helper_hash(path: pathlib.Path) -> str:
    """The cache object name of the file at ``path``: its content hash."""
    return xxhash.xxh64(path.read_bytes()).hexdigest()


def _helper_cache_objects(root: pathlib.Path) -> set[str]:
    """The content hash of every object in the project's cache."""
    files = root / ".pivot" / "cache" / "files"
    if not files.is_dir():
        return set()
    return {
        path.parent.name + path.name
        for path in files.glob("*/*")
        if path.is_file() and not path.name.startswith(".")
    }


def _helper_remote_objects(s3: _MotoS3Client, bucket: str) -> set[str]:
    """The content hash of every object the remote holds under its ``cache/files/`` prefix."""
    listed = s3.list_objects_v2(Bucket=bucket, Prefix="cache/files/")
    contents = cast("list[dict[str, str]]", listed.get("Contents", []))
    return {"".join(item["Key"].split("/")[-2:]) for item in contents}


def _helper_write_version(root: pathlib.Path, version: str) -> None:
    (root / "data" / "raw" / "words.txt").write_text(f"words {version}\n")
    (root / _NOTES).write_text(f"notes {version}\n")


class _Source(TypedDict):
    """The pushed, committed source project's HOME, remote and the objects of each version."""

    home: pathlib.Path
    env: dict[str, str]
    s3: _MotoS3Client
    bucket: str
    superseded: set[str]
    referenced: set[str]
    notes: str  # the object of the tracked file's current version, one of ``referenced``


def _helper_source(tmp_path: pathlib.Path, endpoint: str) -> tuple[pathlib.Path, _Source]:
    """A source project pushed at two versions and committed at the second, and a fresh clone
    of it pointed at the same remote, its cache empty."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "source"
    root.mkdir()
    env = {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    bucket = f"untargeted-{uuid.uuid4().hex[:8]}"
    s3 = cast(
        "_MotoS3Client",
        boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    s3.create_bucket(Bucket=bucket)
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        _ok(helpers.run_cli(root, home, *args))
    _ok(helpers.run_pivot(root, home, "init"))
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "data" / "raw").mkdir(parents=True)
    (root / "store").mkdir()
    (root / ".gitignore").write_text("/data/p/\n/store/notes.txt\n")
    _ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", f"s3://{bucket}/cache"))
    _ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))

    _helper_write_version(root, "v1")
    _ok(helpers.run_pivot(root, home, "track", _NOTES))
    _ok(helpers.run_pivot(root, home, "repro", extra_env=env))
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    superseded = {_helper_hash(root / _NOTES), _helper_hash(root / _OUTPUT)}

    _helper_write_version(root, "v2")
    _ok(helpers.run_pivot(root, home, "track", "--force", _NOTES))
    _ok(helpers.run_pivot(root, home, "repro", extra_env=env))
    _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    notes = _helper_hash(root / _NOTES)
    referenced = {notes, _helper_hash(root / _OUTPUT)}

    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "v2"))
    clone = tmp_path / "clone"
    _ok(helpers.run_cli(tmp_path, home, "git", "clone", "-q", str(root), str(clone)))
    source = _Source(
        home=home,
        env=env,
        s3=s3,
        bucket=bucket,
        superseded=superseded,
        referenced=referenced,
        notes=notes,
    )
    assert len(superseded | referenced) == 4, "each version should give two distinct objects"
    assert _helper_remote_objects(s3, bucket) == superseded | referenced, (
        "the remote should hold both versions' objects"
    )
    assert _helper_cache_objects(clone) == set(), "a fresh clone should hold no cache object"
    return clone, source


@pytest.mark.parametrize("command", ["pull", "fetch"])
def test_untargeted_transfer_downloads_only_the_objects_the_checkout_references(
    tmp_path: pathlib.Path, moto_services: dict[str, str], command: str
) -> None:
    """With no targets, pull and fetch download what the clone's `.pvt` files and stage locks
    reference, as `pivot checkout` with no targets restores it, not every object on the
    remote."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])

    out = _ok(helpers.run_pivot(clone, source["home"], command, extra_env=source["env"]))

    assert _helper_cache_objects(clone) == source["referenced"], out
    assert "2 transferred, 0 skipped, 0 failed" in out, out


def test_untargeted_pull_goes_on_in_a_repository_whose_format_it_cannot_read(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """git reads a repository that declares `extensions.partialClone`; the reader pivot uses
    for git history does not. A pull with no targets says so, fetches what the `.pvt` files
    and the locks on disk reference, and restores them; only what git HEAD's locks record is
    left out."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])
    _ok(
        helpers.run_cli(clone, source["home"], "git", "config", "extensions.partialClone", "origin")
    )
    _ok(
        helpers.run_cli(clone, source["home"], "git", "config", "core.repositoryformatversion", "1")
    )

    proc = helpers.run_pivot(clone, source["home"], "pull", extra_env=source["env"])
    out = proc.stdout + proc.stderr

    assert proc.returncode == 0, out
    assert "partialClone" in out, out
    assert _helper_cache_objects(clone) == source["referenced"], out
    assert (clone / _NOTES).read_text() == "notes v2\n", out


def test_untargeted_pull_ignores_an_entry_named_like_a_lock_that_is_not_one(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """A directory named `deps.lock` (what pivot writes for a pipeline of that name), a copy
    named `p copy.lock` and an editor's `.#shout.lock` sit in the stages directory. None names
    a stage, so the pull passes over them and fetches what the real locks reference."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])
    stages = clone / ".pivot" / "stages"
    (stages / "deps.lock").mkdir()
    (stages / "deps.lock" / "build.lock").write_text("schema_version: 2\n")
    (stages / "p" / "shout copy.lock").write_text((stages / "p" / "shout.lock").read_text())
    (stages / "p" / ".#shout.lock").symlink_to("nowhere:1234")

    proc = helpers.run_pivot(clone, source["home"], "pull", extra_env=source["env"])
    out = proc.stdout + proc.stderr

    assert proc.returncode == 0, out
    assert _helper_cache_objects(clone) == source["referenced"], out
    assert "2 transferred, 0 skipped, 0 failed" in out, out


def test_status_with_its_remote_count_warns_once_about_an_unreadable_pvt(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """`pivot status --remote` reads the `.pvt` files for its tracked files and again for the
    pull count it shows; the two reads share the warnings the command printed, so a `junk.pvt`
    that does not parse is reported once."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])
    (clone / "junk.pvt").write_text("not a pvt\n")

    proc = helpers.run_pivot(clone, source["home"], "status", "--remote", extra_env=source["env"])
    out = proc.stdout + proc.stderr

    skipped = [line for line in out.splitlines() if "Skipping" in line and "junk.pvt" in line]
    assert len(skipped) == 1, out
    # only the remote count says this: the clone lacks the two objects the checkout references
    assert "to download 2 files" in out, out


def test_untargeted_fetch_says_why_it_skips_a_lock_a_newer_pivot_wrote(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """p/shout's lock records a schema this pivot cannot read. A fetch with no targets reads it
    as missing, so it fetches the tracked file alone; it says once that the lock was written by
    a newer pivot and that no pull fetches what it records."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])
    shout_lock = clone / ".pivot" / "stages" / "p" / "shout.lock"
    text = shout_lock.read_text()
    assert "schema_version:" in text, text
    shout_lock.write_text(
        "\n".join(
            "schema_version: 999" if line.startswith("schema_version:") else line
            for line in text.splitlines()
        )
        + "\n"
    )

    out = _ok(helpers.run_pivot(clone, source["home"], "fetch", extra_env=source["env"]))

    assert out.count("was written by a newer pivot") == 1, out
    assert "no pull fetches what it records" in out, out
    assert _helper_cache_objects(clone) == {source["notes"]}, out


@pytest.mark.parametrize("command", ["pull", "fetch"])
def test_untargeted_dry_run_counts_only_the_referenced_objects(
    tmp_path: pathlib.Path, moto_services: dict[str, str], command: str
) -> None:
    clone, source = _helper_source(tmp_path, moto_services["s3"])

    out = _ok(
        helpers.run_pivot(clone, source["home"], command, "--dry-run", extra_env=source["env"])
    )

    assert f"Would {command} 2 file(s) from 'origin'" in out, out
    assert _helper_cache_objects(clone) == set(), "the dry run wrote into the cache"


def _helper_pull_count(clone: pathlib.Path, source: _Source) -> int:
    proc = helpers.run_pivot(
        clone, source["home"], "status", "--remote-only", "--json", extra_env=source["env"]
    )
    _ok(proc)
    return json.loads(proc.stdout)["remote"]["pull_count"]


def test_untargeted_pull_restores_the_referenced_version_and_status_counts_it(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """An untargeted pull restores the version the `.pvt` file and stage lock reference, and
    `pivot status --remote` counts the objects it downloads: none once the pull ran, however many
    superseded objects the remote still holds."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])

    before = _helper_pull_count(clone, source)
    out = _ok(helpers.run_pivot(clone, source["home"], "pull", extra_env=source["env"]))
    after = _helper_pull_count(clone, source)

    assert (before, after) == (2, 0)
    assert (clone / _NOTES).read_text() == "notes v2\n", out
    assert _helper_hash(clone / _OUTPUT) in source["referenced"], out


def test_targeted_pull_downloads_only_its_targets_objects(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Control: a pull of one stage downloads that stage's output alone, as before."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])

    out = _ok(helpers.run_pivot(clone, source["home"], "pull", "p/shout", extra_env=source["env"]))

    assert _helper_cache_objects(clone) == {_helper_hash(clone / _OUTPUT)}, out
    assert _helper_hash(clone / _OUTPUT) in source["referenced"], out
    assert "1 transferred, 0 skipped, 0 failed" in out, out


def test_untargeted_pull_leaves_a_referenced_object_the_remote_lacks_to_checkout(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """An untargeted pull asks only for the referenced objects the remote lists, as it asked for
    every listed object before: one the remote lacks is no transfer failure. The pull restores
    the rest, and checkout names the file it could not restore and exits 1."""
    clone, source = _helper_source(tmp_path, moto_services["s3"])
    notes = source["notes"]
    source["s3"].delete_object(Bucket=source["bucket"], Key=f"cache/files/{notes[:2]}/{notes[2:]}")

    dry_run = _ok(
        helpers.run_pivot(clone, source["home"], "pull", "--dry-run", extra_env=source["env"])
    )
    proc = helpers.run_pivot(clone, source["home"], "pull", extra_env=source["env"])
    out = proc.stdout + proc.stderr

    assert "Would pull 1 file(s) from 'origin'" in dry_run, dry_run
    assert proc.returncode == 1, out
    assert "1 transferred, 0 skipped, 0 failed" in out, out
    assert "Missing 1 file(s) from:" in out and "notes.txt" in out, out
    assert _helper_hash(clone / _OUTPUT) in source["referenced"], out
    assert not (clone / _NOTES).exists(), out


@pytest.mark.parametrize("status_args", [(), ("--all",)], ids=["plain", "all"])
def test_status_without_a_pipeline_suggests_a_pull_that_downloads_what_it_counts(
    tmp_path: pathlib.Path, moto_services: dict[str, str], status_args: tuple[str, ...]
) -> None:
    """A project that only tracks files has no `pipeline.py`. Its remote holds two versions of
    `store/notes.txt`, the second committed. In a fresh clone `pivot status --remote` counts the
    files a pull downloads and suggests the command that downloads them; that command, run as
    suggested, succeeds rather than refusing for want of a pipeline, and transfers the number
    of files status counted."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "source"
    (root / "store").mkdir(parents=True)
    env = {
        "AWS_ENDPOINT_URL": moto_services["s3"],
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    bucket = f"untargeted-{uuid.uuid4().hex[:8]}"
    s3 = cast(
        "_MotoS3Client",
        boto3.client(
            "s3",
            endpoint_url=moto_services["s3"],
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    s3.create_bucket(Bucket=bucket)
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        _ok(helpers.run_cli(root, home, *args))
    _ok(helpers.run_pivot(root, home, "init"))
    (root / ".gitignore").write_text("/store/notes.txt\n")
    _ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", f"s3://{bucket}/cache"))
    _ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))
    for version, force in (("v1", ()), ("v2", ("--force",))):
        (root / _NOTES).write_text(f"notes {version}\n")
        _ok(helpers.run_pivot(root, home, "track", *force, _NOTES))
        _ok(helpers.run_pivot(root, home, "push", extra_env=env))
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "v2"))
    clone = tmp_path / "clone"
    _ok(helpers.run_cli(tmp_path, home, "git", "clone", "-q", str(root), str(clone)))

    proc = helpers.run_pivot(
        clone, home, "status", "--remote-only", "--json", *status_args, extra_env=env
    )
    _ok(proc)
    status = json.loads(proc.stdout)
    suggested = [s for s in status["suggestions"] if "`pivot pull" in s]
    assert status["remote"]["pull_count"] == 1, status
    assert len(suggested) == 1, status
    command = suggested[0].split("`")[1].split()
    assert command[:2] == ["pivot", "pull"], suggested
    pulled = helpers.run_pivot(clone, home, *command[1:], extra_env=env)
    out = pulled.stdout + pulled.stderr

    assert pulled.returncode == 0, f"{suggested[0]!r} refused: {out}"
    assert "1 transferred, 0 skipped, 0 failed" in out, out
    assert (clone / _NOTES).read_text() == "notes v2\n", out


_SUB_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def shout(words: str) -> str:
    return words.upper()


with Pipeline("sub") as pipeline:
    shout(pipeline.input("words.txt", t=str))
"""


@pytest.mark.parametrize("status_args", [(), ("--all",)], ids=["plain", "all"])
def test_status_without_a_root_pipeline_counts_what_its_suggested_pull_downloads(
    tmp_path: pathlib.Path, moto_services: dict[str, str], status_args: tuple[str, ...]
) -> None:
    """The project root holds no `pipeline.py`; its one pipeline lives in `sub/`, the layout of
    the multi-pipeline guide. Its stage ran and was pushed, and a fresh clone runs from the
    root. `pivot status --remote` there counts the files a pull of every pipeline downloads,
    as `pivot pull --all --dry-run` counts them, and suggests a pull that runs and transfers
    that many."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "source"
    (root / "sub").mkdir(parents=True)
    (root / "data" / "raw").mkdir(parents=True)
    env = {
        "AWS_ENDPOINT_URL": moto_services["s3"],
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    bucket = f"untargeted-{uuid.uuid4().hex[:8]}"
    s3 = cast(
        "_MotoS3Client",
        boto3.client(
            "s3",
            endpoint_url=moto_services["s3"],
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    )
    s3.create_bucket(Bucket=bucket)
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        _ok(helpers.run_cli(root, home, *args))
    _ok(helpers.run_pivot(root, home, "init"))
    (root / "sub" / "pipeline.py").write_text(_SUB_PIPELINE)
    (root / "data" / "raw" / "words.txt").write_text("words\n")
    (root / ".gitignore").write_text("/data/sub/\n")
    _ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", f"s3://{bucket}/cache"))
    _ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))
    _ok(helpers.run_pivot(root, home, "repro", "--all", extra_env=env))
    _ok(helpers.run_pivot(root, home, "push", "--all", extra_env=env))
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    clone = tmp_path / "clone"
    _ok(helpers.run_cli(tmp_path, home, "git", "clone", "-q", str(root), str(clone)))

    dry_run = _ok(helpers.run_pivot(clone, home, "pull", "--all", "--dry-run", extra_env=env))
    proc = helpers.run_pivot(
        clone, home, "status", "--remote-only", "--json", *status_args, extra_env=env
    )
    _ok(proc)
    status = json.loads(proc.stdout)
    suggestions = list[str](status["suggestions"]) if "suggestions" in status else list[str]()
    suggested = [s for s in suggestions if "`pivot pull" in s]

    assert "Would pull 1 file(s) from 'origin'" in dry_run, dry_run
    assert status["remote"]["pull_count"] == 1, status
    assert len(suggested) == 1, status
    command = suggested[0].split("`")[1].split()
    assert command[:2] == ["pivot", "pull"], suggested
    pulled = helpers.run_pivot(clone, home, *command[1:], extra_env=env)
    out = pulled.stdout + pulled.stderr
    assert pulled.returncode == 0, f"{suggested[0]!r} refused: {out}"
    assert "1 transferred, 0 skipped, 0 failed" in out, out
    assert (clone / "data" / "sub" / "shout.txt").read_text() == "WORDS\n", out


def test_untargeted_fetch_gets_the_outputs_of_a_pipeline_that_cannot_be_imported(
    tmp_path: pathlib.Path, moto_services: dict[str, str]
) -> None:
    """Pipelines `one` and `two` ran and were pushed. In a fresh clone `two/pipeline.py` imports
    a module that is not installed, so `--all` discovery skips it. `pivot fetch --all` reads the
    committed locks, not the pipelines, so it still fetches `two`'s output beside `one`'s."""
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "source"
    (root / "data" / "raw").mkdir(parents=True)
    env = {
        "AWS_ENDPOINT_URL": moto_services["s3"],
        "AWS_ACCESS_KEY_ID": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    bucket = f"untargeted-{uuid.uuid4().hex[:8]}"
    cast(
        "_MotoS3Client",
        boto3.client(
            "s3",
            endpoint_url=moto_services["s3"],
            region_name="us-east-1",
            aws_access_key_id="x",
            aws_secret_access_key="x",
        ),
    ).create_bucket(Bucket=bucket)
    for args in (
        ("git", "init", "-q"),
        ("git", "config", "user.email", "t@example.com"),
        ("git", "config", "user.name", "t"),
    ):
        _ok(helpers.run_cli(root, home, *args))
    _ok(helpers.run_pivot(root, home, "init"))
    for name, raw in (("one", "words"), ("two", "other")):
        (root / name).mkdir()
        (root / name / "pipeline.py").write_text(
            _SUB_PIPELINE.replace('Pipeline("sub")', f'Pipeline("{name}")').replace(
                "words.txt", f"{raw}.txt"
            )
        )
        (root / "data" / "raw" / f"{raw}.txt").write_text(f"{raw}\n")
    (root / ".gitignore").write_text("/data/one/\n/data/two/\n")
    _ok(helpers.run_pivot(root, home, "config", "set", "remotes.origin", f"s3://{bucket}/cache"))
    _ok(helpers.run_pivot(root, home, "config", "set", "default_remote", "origin"))
    _ok(helpers.run_pivot(root, home, "repro", "--all", extra_env=env))
    _ok(helpers.run_pivot(root, home, "push", "--all", extra_env=env))
    outputs = {_helper_hash(root / "data" / name / "shout.txt") for name in ("one", "two")}
    _ok(helpers.run_cli(root, home, "git", "add", "-A"))
    _ok(helpers.run_cli(root, home, "git", "commit", "-qm", "base"))
    clone = tmp_path / "clone"
    _ok(helpers.run_cli(tmp_path, home, "git", "clone", "-q", str(root), str(clone)))
    two = clone / "two" / "pipeline.py"
    two.write_text("import a_module_that_is_not_installed  # noqa: F401\n" + two.read_text())

    out = _ok(helpers.run_pivot(clone, home, "fetch", "--all", extra_env=env))

    assert len(outputs) == 2, "the two outputs should differ"
    assert _helper_cache_objects(clone) == outputs, out
    assert "2 transferred, 0 skipped, 0 failed" in out, out
