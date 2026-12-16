"""`pivot import` and `pivot update` against a real local git source repo and a moto S3 remote.

The source repo holds only what a Pivot project commits (``.pivot/config.yaml``, stage lock
files, and the listing of each directory output beside its lock); the remote holds the
content-addressed files those locks and listings point at. Every command runs through the CLI
in a separate consumer project.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import uuid
from typing import TYPE_CHECKING

import boto3
import pytest
import xxhash
import yaml

import conftest
from pivot import cli, project, types
from pivot.remote import keys
from pivot.storage import listing, lock, state, track
from tests import deep_input_support, helpers

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping, Sequence

    import click.testing


class _Bucket:
    """A moto S3 bucket laid out as a Pivot remote under the ``cache/`` prefix."""

    url: str
    _name: str

    def __init__(self) -> None:
        self._name = f"pivot-import-{uuid.uuid4().hex[:8]}"
        self._client().create_bucket(Bucket=self._name)  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
        self.url = f"s3://{self._name}/cache"

    @staticmethod
    def _client() -> object:
        return boto3.Session(region_name="us-east-1").client("s3")

    def put(self, content: bytes, *, as_hash: str | None = None) -> str:
        """Store content under its own hash (or under ``as_hash``) and return that hash."""
        file_hash = as_hash or xxhash.xxh64(content).hexdigest()
        self._client().put_object(  # pyright: ignore[reportAttributeAccessIssue] - boto3 ships no stubs
            Bucket=self._name, Key=keys.hash_to_key("cache/", file_hash), Body=content
        )
        return file_hash


class _Source:
    """A git repo holding a Pivot project's committed state: remote config and stage locks."""

    root: pathlib.Path

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        root.mkdir()
        conftest.init_git_repo(root)
        # `git archive --remote` by commit SHA requires this for local repos
        self._git("config", "uploadArchive.allowUnreachable", "true")
        self._git("checkout", "-b", "main")

    def _git(self, *args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        )
        return result.stdout.strip()

    def write(self, rel_path: str, content: str) -> None:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def write_config(self, remote_url: str) -> None:
        self.write(".pivot/config.yaml", yaml.safe_dump({"remotes": {"origin": remote_url}}))

    def write_lock(
        self,
        stage_name: str,
        outputs: Mapping[str | None, types.HashInfo],
        *,
        directories: Sequence[listing.HashedDirectory] = (),
    ) -> None:
        """Write the lock file Pivot records for a stage with these outputs, and beside it the
        listing of each directory output, taken from ``directories``."""
        lock.StageLock(stage_name, lock.get_stages_dir(self.root / ".pivot")).write(
            types.LockData(
                code_manifest={"self:stage": "0123456789abcdef"},
                params={},
                dep_hashes={},
                output_hashes={
                    types.ArtifactIdentity(stage_name, key): hash_info
                    for key, hash_info in outputs.items()
                },
            ),
            hashed_dirs={directory["record"]["hash"]: directory for directory in directories},
        )

    def commit(self, message: str) -> str:
        self._git("add", ".")
        self._git("commit", "--allow-empty", "-m", message)
        return self._git("rev-parse", "HEAD")


@pytest.fixture
def bucket(moto_patch_session: None) -> _Bucket:
    return _Bucket()


@pytest.fixture
def source(tmp_path: pathlib.Path) -> _Source:
    return _Source(tmp_path.resolve() / "source")


@pytest.fixture
def consumer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    root = tmp_path.resolve() / "consumer"
    (root / ".pivot").mkdir(parents=True)
    (root / ".git").mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", root)
    return root


def _helper_publish(
    source: _Source, bucket: _Bucket, stage_name: str, content: bytes, message: str
) -> str:
    """Upload content, point the stage's lock at it, commit, and return the new HEAD."""
    source.write_config(bucket.url)
    source.write_lock(stage_name, {None: types.FileHash(hash=bucket.put(content), isexec=False)})
    return source.commit(message)


def _helper_import(
    runner: click.testing.CliRunner, source: _Source, artifact: str, out: str
) -> pathlib.Path:
    result = runner.invoke(cli.cli, ["import", str(source.root), artifact, "--out", out])
    assert result.exit_code == 0, result.output
    assert "Imported" in result.output
    return project.get_project_root() / out


def _helper_rev_lock(data_path: pathlib.Path) -> str:
    pvt_data = track.read_pvt_file(track.get_pvt_path(data_path))
    assert pvt_data is not None and "source" in pvt_data, "an import .pvt should exist"
    return pvt_data["source"]["rev_lock"]


def _helper_directory(bucket: _Bucket, files: Mapping[str, bytes]) -> listing.HashedDirectory:
    """Upload these files and return the directory that holds them: its lock record and listing."""
    members = listing.DirListing(
        files=[
            types.DirManifestEntry(
                relpath=relpath, hash=bucket.put(content), size=len(content), isexec=False
            )
            for relpath, content in sorted(files.items())
        ],
        empty_dirs=[],
    )
    data = listing.encode(members)
    return listing.HashedDirectory(
        record=listing.record_of(members, data), listing=members, data=data
    )


def _helper_publish_directory(source: _Source, bucket: _Bucket, files: dict[str, bytes]) -> str:
    """Point smoke/images, a return value tagged directory, at these files; commit; return HEAD."""
    source.write_config(bucket.url)
    hashed = _helper_directory(bucket, files)
    source.write_lock("smoke/images", {None: hashed["record"]}, directories=[hashed])
    return source.commit("directory output")


def _helper_twelve_files() -> dict[str, bytes]:
    """Twelve files, so `part/z.csv` sorts past the ten names "not found" lists."""
    files = {f"part/f{index:02d}.csv": f"{index}\n".encode() for index in range(11)}
    files["part/z.csv"] = b"z\n"
    return files


_OLD_NAME_HINT = (
    "'smoke/images/part/z.csv' is the old name of file 'part/z.csv' of directory output "
    + "'smoke/images'; it is now 'smoke/images:part/z.csv'"
)


# =============================================================================
# import
# =============================================================================


def test_import_downloads_artifact_and_records_its_source(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    head = _helper_publish(source, bucket, "smoke/total", b"sum: 6\n", "v1")

    data_path = _helper_import(runner, source, "smoke/total", "data/total.yaml")

    assert data_path.read_bytes() == b"sum: 6\n"
    pvt_data = track.read_pvt_file(track.get_pvt_path(data_path))
    assert pvt_data is not None
    assert pvt_data["hash"] == xxhash.xxh64(b"sum: 6\n").hexdigest()
    assert pvt_data["size"] == len(b"sum: 6\n")
    assert "source" in pvt_data
    assert pvt_data["source"]["rev_lock"] == head
    assert pvt_data["source"]["remote"] == bucket.url


@pytest.mark.parametrize(
    ("key", "artifact", "hint"),
    [
        pytest.param(None, "smoke/images:part/a.csv", "smoke/images:{filename}", id="return-value"),
        pytest.param(
            "images", "smoke/build:images/part/a.csv", "smoke/build:images/{filename}", id="field"
        ),
    ],
)
def test_import_file_inside_directory_output(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    key: str | None,
    artifact: str,
    hint: str,
) -> None:
    """A directory output is imported one file at a time, by the name `pivot list` gives it;
    the file is found in the listing the source commits beside the stage's lock."""
    content = b"a,b\n1,2\n"
    stage_name = artifact.partition(":")[0]
    hashed = _helper_directory(bucket, {"part/a.csv": content})
    source.write_config(bucket.url)
    source.write_lock(stage_name, {key: hashed["record"]}, directories=[hashed])
    source.commit("directory output")
    directory = types.identity_key(types.ArtifactIdentity(stage_name, key))

    whole = runner.invoke(cli.cli, ["import", str(source.root), directory])
    assert whole.exit_code != 0
    assert f"Cannot import directory output '{directory}'" in whole.output
    assert hint in whole.output

    data_path = _helper_import(runner, source, artifact, "a.csv")
    assert data_path.read_bytes() == content


@pytest.mark.parametrize(
    ("lock_key", "member", "artifact", "default_out"),
    [
        pytest.param(
            None, "part/a.csv", "smoke/images:part/a.csv", "smoke/images/part/a.csv", id="file"
        ),
        pytest.param(
            "images",
            "part/a.csv",
            "smoke/build:images/part/a.csv",
            "smoke/build/images/part/a.csv",
            id="field-file",
        ),
        pytest.param("model", None, "smoke/train:model", "smoke/train/model", id="keyed-output"),
    ],
)
def test_import_without_out_writes_a_path_without_a_colon(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    lock_key: str | None,
    member: str | None,
    artifact: str,
    default_out: str,
) -> None:
    """The default path is the artifact's name with `/` for `:`."""
    content = b"a,b\n1,2\n"
    stage_name = artifact.partition(":")[0]
    source.write_config(bucket.url)
    if member is None:
        source.write_lock(
            stage_name, {lock_key: types.FileHash(hash=bucket.put(content), isexec=False)}
        )
    else:
        hashed = _helper_directory(bucket, {member: content})
        source.write_lock(stage_name, {lock_key: hashed["record"]}, directories=[hashed])
    source.commit("output")

    result = runner.invoke(cli.cli, ["import", str(source.root), artifact])

    assert result.exit_code == 0, result.output
    assert (consumer / default_out).read_bytes() == content
    assert track.get_pvt_path(consumer / default_out).is_file()
    assert not [path for path in consumer.rglob("*") if ":" in path.name]


def test_import_under_the_old_name_of_a_directory_file_names_the_new_one(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """`pivot import` named one file of a return value tagged directory `stage/path`."""
    _helper_publish_directory(source, bucket, _helper_twelve_files())

    result = runner.invoke(
        cli.cli, ["import", str(source.root), "smoke/images/part/z.csv", "--out", "z.csv"]
    )

    assert result.exit_code != 0
    assert _OLD_NAME_HINT in result.output, result.output
    assert not (consumer / "z.csv").exists()


@pytest.mark.parametrize(
    ("config_text", "message"),
    [
        pytest.param(None, "missing .pivot/config.yaml", id="no-config"),
        pytest.param("remotes: [unclosed\n", "Invalid YAML in remote config", id="bad-yaml"),
        pytest.param("- just\n- a list\n", "Remote config is not a mapping", id="not-mapping"),
        pytest.param("remotes: {}\n", "Remote config has no remotes", id="no-remotes"),
        pytest.param(
            "remotes:\n  a: s3://bucket-a/c\n  b: s3://bucket-b/c\n",
            "multiple remotes but no default_remote",
            id="ambiguous-remote",
        ),
        pytest.param(
            "remotes:\n  a: s3://bucket-a/c\ndefault_remote: b\n",
            "Default remote 'b' not found",
            id="unknown-default",
        ),
        pytest.param(
            "remotes:\n  a: https://example.com/c\n",
            "Invalid remote URL: https://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="unsupported-scheme",
        ),
    ],
)
def test_import_rejects_source_without_usable_remote(
    runner: click.testing.CliRunner,
    source: _Source,
    consumer: pathlib.Path,
    config_text: str | None,
    message: str,
) -> None:
    if config_text is not None:
        source.write(".pivot/config.yaml", config_text)
    source.write_lock("smoke/total", {None: types.FileHash(hash="0123456789abcdef", isexec=False)})
    source.commit("broken remote config")

    result = runner.invoke(cli.cli, ["import", str(source.root), "smoke/total"])

    assert result.exit_code != 0
    assert message in result.output
    assert not (consumer / "smoke").exists(), "a failed import writes nothing"


def test_import_warns_on_non_string_default_remote(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """``default_remote: 7`` is a config mistake: warn (key, value's kind, repo), then use the sole
    remote."""
    source.write(
        ".pivot/config.yaml",
        yaml.safe_dump({"remotes": {"origin": bucket.url}, "default_remote": 7}),
    )
    source.write_lock(
        "smoke/total", {None: types.FileHash(hash=bucket.put(b"only remote"), isexec=False)}
    )
    source.commit("non-string default")

    result = runner.invoke(
        cli.cli, ["import", str(source.root), "smoke/total", "--out", "total.txt"]
    )

    assert result.exit_code == 0, result.output
    warning = next((line for line in result.output.splitlines() if "default_remote" in line), None)
    assert warning is not None, f"the warning must name the bad config key:\n{result.output}"
    assert "got an integer" in warning, "the warning must name the bad value's kind"
    assert str(source.root) in warning, "the warning must name the source repo"
    assert (consumer / "total.txt").read_bytes() == b"only remote", "falls back to the sole remote"
    pvt_data = track.read_pvt_file(consumer / "total.txt.pvt")
    assert pvt_data is not None and "source" in pvt_data
    assert pvt_data["source"]["remote"] == bucket.url


# A source default remote that YAML reads as text, written in a form whose round-trip value is a
# subclass of str (an anchor, an alias of one, a block scalar that strips its final newline). The
# source project's own reads take each one (`pivot remote list` lists it).
_SOURCE_REMOTE_AS_YAML_TEXT = pytest.mark.parametrize(
    "config_text",
    [
        pytest.param("remotes:\n  origin: &url {url}\n", id="anchored"),
        pytest.param("url: &url {url}\nremotes:\n  origin: *url\n", id="alias"),
        pytest.param("remotes:\n  origin: |-\n    {url}\n", id="literal-block"),
        pytest.param("remotes:\n  origin: >-\n    {url}\n", id="folded-block"),
    ],
)


@_SOURCE_REMOTE_AS_YAML_TEXT
def test_import_reads_a_source_default_remote_written_in_any_yaml_text_form(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    config_text: str,
) -> None:
    """The import downloads from such a remote and records it in the .pvt as its text."""
    source.write(".pivot/config.yaml", config_text.format(url=bucket.url))
    source.write_lock(
        "smoke/total", {None: types.FileHash(hash=bucket.put(b"text remote"), isexec=False)}
    )
    head = source.commit("default remote as YAML text")

    data_path = _helper_import(runner, source, "smoke/total", "total.txt")

    assert data_path.read_bytes() == b"text remote"
    pvt_data = track.read_pvt_file(track.get_pvt_path(data_path))
    assert pvt_data is not None and "source" in pvt_data
    assert pvt_data["source"]["remote"] == bucket.url
    assert pvt_data["source"]["rev_lock"] == head


@pytest.mark.parametrize(
    ("default_remote", "kind"),
    [
        pytest.param('["s3://u:SEC RET@bucket/x"]', "a list", id="list"),
        pytest.param("7", "an integer", id="integer"),
    ],
)
def test_import_names_a_default_remote_that_is_not_text_by_its_kind(
    runner: click.testing.CliRunner,
    source: _Source,
    consumer: pathlib.Path,
    default_remote: str,
    kind: str,
) -> None:
    """A source `default_remote` that is not text is ignored with a warning that names its kind,
    not its items, and with two remotes there is then no default to import from."""
    source.write(
        ".pivot/config.yaml",
        "remotes:\n  origin: s3://b/p\n  backup: s3://c/p\n"
        + f"default_remote: {default_remote}\n",
    )
    source.commit("default_remote that is not a name")

    result = runner.invoke(cli.cli, ["import", str(source.root), "x", "--rev", "HEAD"])

    warning = (
        f"Remote config default_remote in {source.root} must be a remote name, "
        + f"got {kind}; ignoring it"
    )
    lines = result.output.splitlines()
    assert result.exit_code == 1, result.output
    assert "Error: Remote config has multiple remotes but no default_remote" in lines, result.output
    assert warning in lines, result.output
    assert [part for part in ("SEC", "RET") if part in result.output] == [], result.output
    assert not (consumer / "x").exists(), "a failed import writes nothing"


@pytest.mark.parametrize(
    ("stage_files", "message"),
    [
        pytest.param({}, "Remote repo has no .pivot/stages directory", id="no-stages-dir"),
        pytest.param(
            {".pivot/stages/README.txt": "notes\n"},
            "Remote repo has no lock files",
            id="no-lock-files",
        ),
        pytest.param(
            {
                ".pivot/stages/smoke/broken.lock": "outs: [unclosed\n",
                ".pivot/stages/smoke/partial.lock": "code_manifest: {}\n",
            },
            "Available outputs: (none)",
            id="unreadable-locks",
        ),
    ],
)
def test_import_reports_source_without_importable_outputs(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    stage_files: dict[str, str],
    message: str,
) -> None:
    source.write_config(bucket.url)
    for rel_path, content in stage_files.items():
        source.write(rel_path, content)
    source.commit("nothing importable")

    result = runner.invoke(cli.cli, ["import", str(source.root), "smoke/total"])

    assert result.exit_code != 0
    assert message in result.output


def test_import_unknown_artifact_lists_some_available_and_counts_the_rest(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """A long list is cut short; the identities shown come first in order and the rest are
    counted, so shown + counted accounts for every available identity."""
    total = 30
    names = [f"smoke/s{index:02d}" for index in range(total)]
    source.write_config(bucket.url)
    for name in names:
        source.write_lock(name, {None: types.FileHash(hash="0123456789abcdef", isexec=False)})
    source.commit("many stages")

    result = runner.invoke(cli.cli, ["import", str(source.root), "smoke/missing"])

    assert result.exit_code != 0
    shown = [name for name in names if name in result.output]
    more = re.search(r"\(and (\d+) more\)", result.output)
    assert more is not None, "a cut-short list must say how many identities it left out"
    assert 0 < len(shown) < total
    assert shown == names[: len(shown)], "the identities shown must be the first in order"
    assert len(shown) + int(more.group(1)) == total


def test_import_refuses_name_of_two_outputs(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """A lock with field ``images/a.csv`` beside directory field ``images`` names one file twice."""
    source.write_config(bucket.url)
    images = _helper_directory(bucket, {"a.csv": b"1"})
    source.write_lock(
        "smoke/build",
        {
            "images": images["record"],
            "images/a.csv": types.FileHash(hash="2222222222222222", isexec=False),
        },
        directories=[images],
    )
    source.commit("colliding identities")

    result = runner.invoke(cli.cli, ["import", str(source.root), "smoke/build:images/a.csv"])

    assert result.exit_code != 0
    assert "'smoke/build:images/a.csv' names more than one output" in result.output


def test_import_never_writes_outside_project_or_over_existing_files(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"remote", "v1")
    repo = str(source.root)

    escape = runner.invoke(cli.cli, ["import", repo, "smoke/total", "--out", "../escape.txt"])
    assert escape.exit_code != 0
    assert "must be within project root" in escape.output
    assert not (consumer.parent / "escape.txt").exists()

    existing = consumer / "total.txt"
    existing.write_text("local edit")
    over_data = runner.invoke(cli.cli, ["import", repo, "smoke/total", "--out", "total.txt"])
    assert over_data.exit_code != 0
    assert "already exists. Use --force" in over_data.output
    assert existing.read_text() == "local edit"

    existing.unlink()
    track.get_pvt_path(existing).write_text("path: total.txt\n")
    over_pvt = runner.invoke(cli.cli, ["import", repo, "smoke/total", "--out", "total.txt"])
    assert over_pvt.exit_code != 0
    assert "total.txt.pvt' already exists" in over_pvt.output
    assert not existing.exists()

    directory = consumer / "folder"
    (directory / "keep.txt").parent.mkdir()
    (directory / "keep.txt").write_text("kept")
    over_dir = runner.invoke(cli.cli, ["import", repo, "smoke/total", "--out", "folder", "--force"])
    assert over_dir.exit_code != 0
    assert "Cannot overwrite directory with import" in over_dir.output
    assert (directory / "keep.txt").read_text() == "kept"

    forced = runner.invoke(
        cli.cli, ["import", repo, "smoke/total", "--out", "total.txt", "--force"]
    )
    assert forced.exit_code == 0, forced.output
    assert existing.read_bytes() == b"remote"


def test_import_rejects_remote_content_that_does_not_match_its_hash(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    claimed = xxhash.xxh64(b"what the lock promises").hexdigest()
    bucket.put(b"tampered bytes", as_hash=claimed)
    source.write_config(bucket.url)
    source.write_lock("smoke/total", {None: types.FileHash(hash=claimed, isexec=False)})
    source.commit("corrupt remote")

    result = runner.invoke(cli.cli, ["import", str(source.root), "smoke/total", "--out", "t.txt"])

    assert result.exit_code != 0
    assert "Hash mismatch" in result.output
    assert not (consumer / "t.txt").exists(), "corrupt content must not stay in the workspace"
    assert not (consumer / "t.txt.pvt").exists()


_DIRECTORY_OUTPUT_PIPELINE = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree() -> Annotated[dict[str, str], directory]:
    return {"g.txt": "g"}


with Pipeline("p") as pipeline:
    tree()
"""


def _helper_import_into_declared_output(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """Import smoke/total to data/p/tree/imported.txt, then declare stage p/tree's output around it.

    `pivot import` refuses a destination inside any declared output, so pipeline.py, whose stage
    p/tree declares data/p/tree/ as a directory output, is written after the import.
    """
    _helper_publish(source, bucket, "smoke/total", b"sum: 6\n", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "data/p/tree/imported.txt")
    assert data_path.read_bytes() == b"sum: 6\n"
    (consumer / "pipeline.py").write_text(_DIRECTORY_OUTPUT_PIPELINE)


def test_import_into_a_declared_directory_output_stays_listed_as_tracked(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """Audit D1, `pivot import --out` into a declared output: the tracked view lists it.

    An import made before a pipeline declares the output around it leaves its sidecar inside that
    stage's directory output; `pivot status --tracked-only` must still list it.
    """
    _helper_import_into_declared_output(runner, source, bucket, consumer)

    tracked = runner.invoke(cli.cli, ["status", "--tracked-only", "--json"])

    assert tracked.exit_code == 0, tracked.output
    assert {
        entry["path"]: entry["status"] for entry in json.loads(tracked.stdout)["tracked_files"]
    } == {"data/p/tree/imported.txt": types.TrackedFileStatus.CLEAN}, (
        "status --tracked-only must list the import inside the declared output"
    )


def test_import_into_a_declared_directory_output_stays_listed_as_an_import(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """Audit D1, `pivot import --out` into a declared output: `status --check-imports` lists it."""
    _helper_import_into_declared_output(runner, source, bucket, consumer)

    imports = runner.invoke(cli.cli, ["status", "--check-imports"])

    assert imports.exit_code == 0, imports.output
    assert "\u2713 data/p/tree/imported.txt: up to date" in imports.output, imports.output


_STATE_NAMED_IMPORT_PATHS = pytest.mark.parametrize(
    "out",
    [
        pytest.param(".pivot/imported.txt", id="pivot-dir"),
        pytest.param("sub/.git/imported.txt", id="nested-git"),
    ],
)


def _helper_metadata_only_import(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, out: str
) -> pathlib.Path:
    """Create a metadata-only import of smoke/total at ``out`` and return its .pvt path."""
    _helper_publish(source, bucket, "smoke/total", b"sum: 6\n", "v1")
    result = runner.invoke(
        cli.cli, ["import", str(source.root), "smoke/total", "--no-download", "--out", out]
    )
    assert result.exit_code == 0, result.output
    assert "(metadata only)" in result.output, result.output
    pvt_path = track.get_pvt_path(project.get_project_root() / out)
    assert pvt_path.is_file()
    return pvt_path


@_STATE_NAMED_IMPORT_PATHS
def test_metadata_only_import_under_a_state_named_dir_stays_listed_as_tracked(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    out: str,
) -> None:
    """Audit D2, hidden imports: `status --tracked-only` lists the not-yet-downloaded import."""
    _helper_metadata_only_import(runner, source, bucket, out)

    tracked = runner.invoke(cli.cli, ["status", "--tracked-only", "--json"])

    assert tracked.exit_code == 0, tracked.output
    assert {
        entry["path"]: entry["status"] for entry in json.loads(tracked.stdout)["tracked_files"]
    } == {out: types.TrackedFileStatus.MISSING}, f"status --tracked-only must list {out}"


@_STATE_NAMED_IMPORT_PATHS
def test_metadata_only_import_under_a_state_named_dir_stays_listed_as_an_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    out: str,
) -> None:
    """Audit D2, hidden imports: `status --check-imports` lists the import as up to date."""
    _helper_metadata_only_import(runner, source, bucket, out)

    imports = runner.invoke(cli.cli, ["status", "--check-imports"])

    assert imports.exit_code == 0, imports.output
    assert f"\u2713 {out}: up to date" in imports.output, imports.output


@_STATE_NAMED_IMPORT_PATHS
def test_metadata_only_import_under_a_state_named_dir_is_checked_by_update_dry_run(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    out: str,
) -> None:
    """Audit D2, hidden imports: `update --dry-run` with no target still finds the import."""
    pvt_path = _helper_metadata_only_import(runner, source, bucket, out)

    check = runner.invoke(cli.cli, ["update", "--dry-run"])

    assert check.exit_code == 0, check.output
    assert f"Up to date: {pvt_path}" in check.output, check.output


# =============================================================================
# update
# =============================================================================


def _helper_missing_update_target(root: pathlib.Path) -> pathlib.Path:
    return root / "missing.csv.pvt"


def _helper_malformed_update_target(root: pathlib.Path) -> pathlib.Path:
    path = root / "malformed.csv.pvt"
    path.write_text("path: [unclosed\n")
    return path


def _helper_permission_unreadable_update_target(root: pathlib.Path) -> pathlib.Path:
    path = _helper_non_import_update_target(root)
    path.chmod(0)
    with pytest.raises(PermissionError):
        path.read_bytes()
    return path


def _helper_non_import_update_target(root: pathlib.Path) -> pathlib.Path:
    data_path = root / "local.csv"
    data_path.write_bytes(b"local content")
    path = track.get_pvt_path(data_path)
    track.write_pvt_file(
        path,
        track.PvtData(
            path=data_path.name, hash=xxhash.xxh64(b"local content").hexdigest(), size=13
        ),
    )
    return path


def _helper_unsearchable_update_target(root: pathlib.Path) -> pathlib.Path:
    parent = root / "unsearchable"
    parent.mkdir()
    path = _helper_non_import_update_target(parent)
    parent.chmod(0)
    with pytest.raises(PermissionError):
        path.is_file()
    return path


def _helper_directory_update_target(root: pathlib.Path) -> pathlib.Path:
    path = root / "directory.csv.pvt"
    path.mkdir()
    return path


def _helper_component_file_update_target(root: pathlib.Path) -> pathlib.Path:
    parent = root / "not-a-directory"
    parent.write_bytes(b"keep this file")
    return parent / "data.csv.pvt"


def _helper_symlink_loop_update_target(root: pathlib.Path) -> pathlib.Path:
    path = root / "loop.csv.pvt"
    path.symlink_to(path.name)
    return path


def _helper_release_fifo_reader(
    path: pathlib.Path, stop: threading.Event, reader_opened: threading.Event
) -> None:
    while not stop.is_set():
        try:
            writer = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
        else:
            reader_opened.set()
            os.close(writer)
        stop.wait(0.01)


def _helper_update_while_releasing_fifo(
    runner: click.testing.CliRunner, pvt_path: pathlib.Path, arguments: list[str]
) -> tuple[click.testing.Result, bool]:
    """Let an unfixed FIFO reader reach EOF, and record that it opened the sidecar."""
    stop = threading.Event()
    reader_opened = threading.Event()
    writer = threading.Thread(
        target=_helper_release_fifo_reader, args=(pvt_path, stop, reader_opened)
    )
    writer.start()
    try:
        result = runner.invoke(cli.cli, ["update", *arguments])
    finally:
        stop.set()
        writer.join()
    return result, reader_opened.is_set()


_FIFO_UPDATE_TARGET = pytest.mark.parametrize(
    "kind",
    [pytest.param("fifo", id="fifo"), pytest.param("symlink_to_fifo", id="symlink-to-fifo")],
)


_INVALID_UPDATE_TARGET = pytest.mark.parametrize(
    ("prepare", "reason"),
    [
        pytest.param(_helper_missing_update_target, "Cannot read .pvt", id="missing"),
        pytest.param(_helper_malformed_update_target, "Cannot read .pvt", id="malformed"),
        pytest.param(
            _helper_permission_unreadable_update_target, "Cannot read .pvt", id="permission"
        ),
        pytest.param(
            _helper_unsearchable_update_target, "Cannot read .pvt", id="unsearchable-parent"
        ),
        pytest.param(_helper_non_import_update_target, "Not an import", id="non-import"),
        pytest.param(_helper_directory_update_target, "Cannot read .pvt", id="EISDIR"),
        pytest.param(_helper_component_file_update_target, "Cannot read .pvt", id="ENOTDIR"),
        pytest.param(_helper_symlink_loop_update_target, "Cannot read .pvt", id="ELOOP"),
    ],
)


@_INVALID_UPDATE_TARGET
@pytest.mark.parametrize(
    "target_suffix", [pytest.param("", id="data-name"), pytest.param(".pvt", id="sidecar")]
)
def test_update_rejects_invalid_explicit_target(
    runner: click.testing.CliRunner,
    consumer: pathlib.Path,
    prepare: Callable[[pathlib.Path], pathlib.Path],
    reason: str,
    target_suffix: str,
) -> None:
    pvt_path = prepare(consumer)
    target = str(pvt_path.relative_to(consumer).with_suffix(target_suffix))

    result = runner.invoke(cli.cli, ["update", target])

    assert result.exit_code == 1, result.output
    assert str(pvt_path) in result.stderr
    assert reason in result.stderr
    assert result.stdout == "", "invalid explicit targets are not a successful empty discovery"


@_INVALID_UPDATE_TARGET
def test_update_invalid_target_does_not_stop_valid_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    prepare: Callable[[pathlib.Path], pathlib.Path],
    reason: str,
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    new_head = _helper_publish(source, bucket, "smoke/total", b"version two", "v2")
    pvt_path = prepare(consumer)

    result = runner.invoke(cli.cli, ["update", str(pvt_path), "total.txt"])

    assert data_path.read_bytes() == b"version two", result.output
    assert _helper_rev_lock(data_path) == new_head
    assert result.exit_code == 1, result.output
    assert str(pvt_path) in result.stderr
    assert reason in result.stderr
    assert f"Updated: {data_path}" in result.stdout
    assert "No imports found to update." not in result.stdout


@_INVALID_UPDATE_TARGET
def test_update_dry_run_invalid_target_still_checks_valid_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    prepare: Callable[[pathlib.Path], pathlib.Path],
    reason: str,
) -> None:
    old_head = _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    import_pvt = track.get_pvt_path(data_path)
    before = import_pvt.read_bytes()
    new_head = _helper_publish(source, bucket, "smoke/total", b"version two", "v2")
    pvt_path = prepare(consumer)

    result = runner.invoke(cli.cli, ["update", "--dry-run", str(pvt_path), "total.txt"])

    assert f"Update available: {import_pvt}" in result.stdout, result.output
    assert f"({old_head[:8]} → {new_head[:8]})" in result.stdout
    assert result.exit_code == 1, result.output
    assert str(pvt_path) in result.stderr
    assert reason in result.stderr
    assert data_path.read_bytes() == b"v1"
    assert import_pvt.read_bytes() == before


@_FIFO_UPDATE_TARGET
def test_update_refuses_fifo_before_opening_and_updates_valid_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    kind: str,
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    new_head = _helper_publish(source, bucket, "smoke/total", b"version two", "v2")
    pvt_path = consumer / "pipe.csv.pvt"
    helpers.occupy(pvt_path, kind)

    result, reader_opened = _helper_update_while_releasing_fifo(
        runner, pvt_path, [str(pvt_path), "total.txt"]
    )

    assert not reader_opened, "update must refuse a FIFO sidecar before opening it"
    assert data_path.read_bytes() == b"version two", result.output
    assert _helper_rev_lock(data_path) == new_head
    assert result.exit_code == 1, result.output
    assert str(pvt_path) in result.stderr
    assert "Cannot read .pvt" in result.stderr
    assert f"Updated: {data_path}" in result.stdout


@_FIFO_UPDATE_TARGET
def test_update_dry_run_refuses_fifo_before_opening_and_checks_valid_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    kind: str,
) -> None:
    old_head = _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    import_pvt = track.get_pvt_path(data_path)
    before = import_pvt.read_bytes()
    new_head = _helper_publish(source, bucket, "smoke/total", b"version two", "v2")
    pvt_path = consumer / "pipe.csv.pvt"
    helpers.occupy(pvt_path, kind)

    result, reader_opened = _helper_update_while_releasing_fifo(
        runner, pvt_path, ["--dry-run", str(pvt_path), "total.txt"]
    )

    assert not reader_opened, "update must refuse a FIFO sidecar before opening it"
    assert f"Update available: {import_pvt}" in result.stdout, result.output
    assert f"({old_head[:8]} → {new_head[:8]})" in result.stdout
    assert result.exit_code == 1, result.output
    assert str(pvt_path) in result.stderr
    assert "Cannot read .pvt" in result.stderr
    assert data_path.read_bytes() == b"v1"
    assert import_pvt.read_bytes() == before


def test_update_implicit_discovery_updates_imports_only(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    local = _helper_non_import_update_target(consumer)
    before = local.read_bytes()
    new_head = _helper_publish(source, bucket, "smoke/total", b"version two", "v2")

    result = runner.invoke(cli.cli, ["update"])

    assert result.exit_code == 0, result.output
    assert f"Updated: {data_path}" in result.stdout
    assert data_path.read_bytes() == b"version two"
    assert _helper_rev_lock(data_path) == new_head
    assert (consumer / "local.csv").read_bytes() == b"local content"
    assert local.read_bytes() == before


def test_update_leaves_current_import_untouched(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    head = _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "data/total.txt")
    pvt_path = track.get_pvt_path(data_path)
    pvt_before = pvt_path.read_text()

    check = runner.invoke(cli.cli, ["update", "--dry-run"])
    assert check.exit_code == 0, check.output
    assert f"Up to date: {pvt_path}" in check.output

    by_pvt = runner.invoke(cli.cli, ["update", "data/total.txt.pvt"])
    assert by_pvt.exit_code == 0, by_pvt.output
    assert f"Up to date: {data_path}" in by_pvt.output
    assert pvt_path.read_text() == pvt_before
    assert _helper_rev_lock(data_path) == head


def test_update_records_new_revision_without_download_when_content_is_unchanged(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    old_head = _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    source.write("README.md", "unrelated change\n")
    new_head = source.commit("docs only")

    check = runner.invoke(cli.cli, ["update", "--dry-run"])
    assert f"({old_head[:8]} → {new_head[:8]})" in check.output
    result = runner.invoke(cli.cli, ["update", "total.txt"])

    assert result.exit_code == 0, result.output
    assert f"Metadata updated: {data_path} ({old_head[:8]} → {new_head[:8]})" in result.output
    assert data_path.read_bytes() == b"v1"
    assert _helper_rev_lock(data_path) == new_head


@_SOURCE_REMOTE_AS_YAML_TEXT
def test_update_reads_a_source_default_remote_written_in_any_yaml_text_form(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    config_text: str,
) -> None:
    """An update of an import whose source now writes its default remote in such a form
    downloads the new content and records the remote as its text."""
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    source.write(".pivot/config.yaml", config_text.format(url=bucket.url))
    source.write_lock(
        "smoke/total", {None: types.FileHash(hash=bucket.put(b"version two"), isexec=False)}
    )
    new_head = source.commit("v2, default remote as YAML text")

    result = runner.invoke(cli.cli, ["update", "total.txt"])

    assert result.exit_code == 0, result.output
    assert f"Updated: {data_path}" in result.output
    assert data_path.read_bytes() == b"version two"
    pvt_data = track.read_pvt_file(track.get_pvt_path(data_path))
    assert pvt_data is not None and "source" in pvt_data
    assert pvt_data["source"]["remote"] == bucket.url
    assert pvt_data["source"]["rev_lock"] == new_head


def test_update_downloads_changed_content_and_restores_a_deleted_file(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    new_head = _helper_publish(source, bucket, "smoke/total", b"version two", "v2")

    changed = runner.invoke(cli.cli, ["update"])
    assert changed.exit_code == 0, changed.output
    assert f"Updated: {data_path}" in changed.output
    assert data_path.read_bytes() == b"version two"
    pvt_data = track.read_pvt_file(track.get_pvt_path(data_path))
    assert pvt_data is not None
    assert pvt_data["hash"] == xxhash.xxh64(b"version two").hexdigest()
    assert pvt_data["size"] == len(b"version two")

    data_path.unlink()
    restored = runner.invoke(cli.cli, ["update"])
    assert restored.exit_code == 0, restored.output
    assert f"Updated: {data_path} ({new_head[:8]} → {new_head[:8]})" in restored.output
    assert data_path.read_bytes() == b"version two"


@pytest.mark.parametrize("target", ["old.pvt", "old.pvt.pvt"], ids=["data", "sidecar"])
def test_update_refreshes_pvt_named_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    target: str,
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"path: [unclosed\n", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "old.pvt")
    new_head = _helper_publish(source, bucket, "smoke/total", b"path: [version two\n", "v2")

    result = runner.invoke(cli.cli, ["update", target])

    assert result.exit_code == 0, result.output
    assert data_path.read_bytes() == b"path: [version two\n"
    assert _helper_rev_lock(data_path) == new_head
    assert not (consumer / "old").exists()


@pytest.mark.parametrize(
    "dry_run", [pytest.param(True, id="dry-run"), pytest.param(False, id="update")]
)
def test_update_with_unreachable_source_fails_naming_the_import(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    dry_run: bool,
) -> None:
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    shutil.rmtree(source.root)

    result = runner.invoke(cli.cli, ["update", *(["--dry-run"] if dry_run else [])])

    assert result.exit_code == 1
    assert f"Error updating {track.get_pvt_path(data_path)}: " in result.output
    assert "resolve ref 'main'" in result.output
    assert data_path.read_bytes() == b"v1"


def test_update_failure_of_one_import_does_not_stop_the_others(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    source.write_config(bucket.url)
    source.write_lock("smoke/a", {None: types.FileHash(hash=bucket.put(b"a1"), isexec=False)})
    source.write_lock("smoke/b", {None: types.FileHash(hash=bucket.put(b"b1"), isexec=False)})
    source.commit("v1")
    a_path = _helper_import(runner, source, "smoke/a", "a.txt")
    b_path = _helper_import(runner, source, "smoke/b", "b.txt")
    source.write_lock("smoke/a", {None: types.FileHash(hash=bucket.put(b"a2"), isexec=False)})
    source.write_lock("smoke/b", {None: types.FileHash(hash=bucket.put(b"b2"), isexec=False)})
    source.commit("v2")
    a_path.unlink()
    a_path.mkdir()  # a directory now sits where a's file is restored

    result = runner.invoke(cli.cli, ["update"])

    assert result.exit_code == 1
    # The OS's words and the path, without the exception class or a traceback (--verbose logs it)
    assert f"Error updating {track.get_pvt_path(a_path)}: Is a directory: " in result.output
    assert "IsADirectoryError" not in result.output
    assert "Traceback" not in result.output
    assert f"Updated: {b_path}" in result.output
    assert b_path.read_bytes() == b"b2"


def test_update_reports_every_invalid_explicit_target(
    runner: click.testing.CliRunner, consumer: pathlib.Path
) -> None:
    malformed = _helper_malformed_update_target(consumer)
    local = _helper_non_import_update_target(consumer)
    missing = _helper_missing_update_target(consumer)
    before = local.read_bytes()

    result = runner.invoke(cli.cli, ["update", "malformed.csv", str(local), "missing.csv"])

    assert result.exit_code == 1, result.output
    assert str(malformed) in result.stderr
    assert str(local) in result.stderr
    assert result.stderr.count(str(missing)) == 1, "each invalid target is reported once"
    assert result.stdout == ""
    assert (consumer / "local.csv").read_bytes() == b"local content"
    assert local.read_bytes() == before
    assert malformed.read_text() == "path: [unclosed\n"
    assert not missing.exists()


def test_update_with_corrupt_remote_keeps_last_good_file(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """A failed update returns to the last known good state (AGENTS.md, Error Handling)."""
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    claimed = xxhash.xxh64(b"v2").hexdigest()
    bucket.put(b"tampered", as_hash=claimed)
    source.write_lock("smoke/total", {None: types.FileHash(hash=claimed, isexec=False)})
    source.commit("v2 with corrupt remote copy")

    result = runner.invoke(cli.cli, ["update"])

    assert result.exit_code == 1
    assert "Hash mismatch" in result.output
    assert data_path.exists() and data_path.read_bytes() == b"v1", (
        "the previously imported file must survive a failed update"
    )


@pytest.mark.parametrize(
    "source_moved", [pytest.param(False, id="source-unchanged"), pytest.param(True, id="moved")]
)
def test_update_of_an_import_under_the_old_name_of_a_directory_file_names_the_fix(
    runner: click.testing.CliRunner,
    source: _Source,
    bucket: _Bucket,
    consumer: pathlib.Path,
    source_moved: bool,
) -> None:
    """An import whose .pvt names one file `stage/path` is broken in status, dry run and update.

    Each names the new name `stage:path` and the command that re-imports it, whatever the
    directory's size; that command makes the import update again.
    """
    files = _helper_twelve_files()
    head = _helper_publish_directory(source, bucket, files)
    data_path = consumer / "data" / "raw" / "z.csv"
    data_path.parent.mkdir(parents=True)
    data_path.write_bytes(b"z\n")
    track.write_pvt_file(
        track.get_pvt_path(data_path),
        track.PvtData(
            path="z.csv",
            hash=xxhash.xxh64(b"z\n").hexdigest(),
            size=2,
            source=track.ImportSource(
                repo=str(source.root),
                rev="main",
                rev_lock=head,
                stage="smoke/images",
                path="smoke/images/part/z.csv",
                remote=bucket.url,
            ),
        ),
    )
    if source_moved:
        files["part/z.csv"] = b"z2\n"
        _helper_publish_directory(source, bucket, files)
    fix = (
        f"pivot import {source.root} smoke/images:part/z.csv --rev main --out data/raw/z.csv "
        + "--force"
    )

    status = runner.invoke(cli.cli, ["status", "--check-imports"])
    dry_run = runner.invoke(cli.cli, ["update", "--dry-run"])
    update = runner.invoke(cli.cli, ["update"])

    assert "\u2717 data/raw/z.csv: check failed" in status.output, status.output
    for result in (status, dry_run, update):
        assert _OLD_NAME_HINT in result.output, result.output
        assert fix in result.output, result.output
    assert dry_run.exit_code == 1, dry_run.output
    assert update.exit_code == 1, update.output
    assert data_path.read_bytes() == b"z\n"

    reimport = runner.invoke(cli.cli, shlex.split(fix)[1:])
    assert reimport.exit_code == 0, reimport.output
    assert data_path.read_bytes() == (b"z2\n" if source_moved else b"z\n")
    after = runner.invoke(cli.cli, ["update"])
    assert after.exit_code == 0, after.output
    assert f"Up to date: {data_path}" in after.output


# =============================================================================
# status
# =============================================================================


def test_status_check_imports_json_reports_the_update_in_one_document(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """`status --check-imports --json` writes one JSON document that holds the import's check."""
    v1 = _helper_publish(source, bucket, "smoke/total", b"v1", "v1")
    _helper_import(runner, source, "smoke/total", "total.txt")
    v2 = _helper_publish(source, bucket, "smoke/total", b"v2", "v2")

    result = runner.invoke(cli.cli, ["status", "--check-imports", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["imports"] == [
        {
            "path": "total.txt",
            "status": "update_available",
            "current_rev": v1[:8],
            "latest_rev": v2[:8],
            "error": None,
        }
    ], result.stdout


# =============================================================================
# file-hash entries: import and update record what they write
# =============================================================================


def _helper_recorded_hash(root: pathlib.Path, data_path: pathlib.Path) -> str | None:
    """The hash the project's StateDB holds for ``data_path`` at its current stat, if any."""
    with state.StateDB(root / ".pivot", readonly=True) as state_db:
        return state_db.get(data_path, data_path.stat())


def test_import_and_update_record_the_hash_of_the_file_they_write(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    """The downloaded file's hash is recorded, so the next status reads none of it."""
    _helper_publish(source, bucket, "smoke/total", b"v1", "v1")

    data_path = _helper_import(runner, source, "smoke/total", "total.txt")
    assert _helper_recorded_hash(consumer, data_path) == xxhash.xxh64(b"v1").hexdigest()

    _helper_publish(source, bucket, "smoke/total", b"version two", "v2")
    result = runner.invoke(cli.cli, ["update"])
    assert result.exit_code == 0, result.output

    assert _helper_recorded_hash(consumer, data_path) == xxhash.xxh64(b"version two").hexdigest()


def test_cli_import_deep_remote_lock_warns_and_skips_without_unexpected(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    source.write_config(bucket.url)
    raw = "[" * 490 + "1" + "]" * 490
    source.write(".pivot/stages/bad.lock", raw)
    source.commit("deep lock")

    result = runner.invoke(
        cli.cli, ["import", str(source.root), "bad", "--no-download", "--out", "bad.yaml"]
    )

    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr == (
        f"Using source remote: {bucket.url}\n"
        "Failed to parse lock file '.pivot/stages/bad.lock' for stage 'bad': "
        "YAML is nested too deep\n"
        "Error: Artifact 'bad' not found in remote outputs. Available outputs: (none)\n"
    )
    deep_input_support.assert_no_generic_report(result.output)
    assert not (consumer / "bad.yaml").exists()
    assert not (consumer / "bad.yaml.pvt").exists()
    assert (source.root / ".pivot/stages/bad.lock").read_text() == raw


def test_cli_import_mixed_deep_lock_warns_and_imports_valid_artifact(
    runner: click.testing.CliRunner, source: _Source, bucket: _Bucket, consumer: pathlib.Path
) -> None:
    content = b"valid requested artifact\n"
    _helper_publish(source, bucket, "good", content, "valid lock")
    raw = "[" * 490 + "1" + "]" * 490
    source.write(".pivot/stages/bad.lock", raw)
    source.commit("deep sibling lock")

    result = runner.invoke(cli.cli, ["import", str(source.root), "good", "--out", "good.txt"])

    assert result.exit_code == 0, result.output
    assert result.stderr == (
        f"Using source remote: {bucket.url}\n"
        "Failed to parse lock file '.pivot/stages/bad.lock' for stage 'bad': "
        "YAML is nested too deep\n"
        "Lock entry 'good' has no size information\n"
    )
    deep_input_support.assert_no_generic_report(result.output)
    assert (consumer / "good.txt").read_bytes() == content
    pvt = track.read_pvt_file(consumer / "good.txt.pvt")
    assert pvt is not None and "source" in pvt
    assert pvt["hash"] == xxhash.xxh64(content).hexdigest()
    assert pvt["source"]["stage"] == "good"
    assert not (consumer / "bad.yaml").exists()
    assert not (consumer / "bad.yaml.pvt").exists()
    assert (source.root / ".pivot/stages/bad.lock").read_text() == raw
