from __future__ import annotations

import json
import os
import pathlib
import shutil
from typing import TYPE_CHECKING, Any, Protocol, cast

import boto3
import pytest
import yaml

from pivot import cli
from pivot.remote import keys
from pivot.storage import cache, state, track
from tests.cli import gc_project

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing


_PAYLOAD = "path: [unclosed\n"
_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def alive() -> str:
    return "stage output"


with Pipeline("demo") as pipeline:
    alive()
"""


class _S3Client(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...


def _helper_ok(runner: click.testing.CliRunner, *args: str) -> click.testing.Result:
    result = runner.invoke(cli.cli, list(args))
    assert result.exit_code == 0, result.output
    return result


def _helper_tracked_payload(runner: click.testing.CliRunner, root: pathlib.Path) -> pathlib.Path:
    data = root / "old.pvt"
    data.write_text(_PAYLOAD)
    _helper_ok(runner, "track", "old.pvt")
    return data


def _helper_committed_stage(runner: click.testing.CliRunner, root: pathlib.Path) -> pathlib.Path:
    (root / "pipeline.py").write_text(_PIPELINE)
    output = root / "data" / "demo" / "alive.txt"
    output.parent.mkdir(parents=True)
    output.write_text("stage output")
    _helper_ok(runner, "commit", "demo/alive")
    return output


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param(["old.pvt"], id="data"),
        pytest.param(["old.pvt.pvt"], id="sidecar"),
    ],
)
def test_checkout_restores_pvt_named_data(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, targets: list[str]
) -> None:
    data = _helper_tracked_payload(runner, pipeline_dir)
    sidecar = pipeline_dir / "old.pvt.pvt"
    recorded = sidecar.read_bytes()
    data.unlink()

    _helper_ok(runner, "checkout", *targets)

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded
    assert not (pipeline_dir / "old").exists()


def test_first_track_warns_once_then_treats_pvt_payload_as_data(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    data = pipeline_dir / "old.pvt"
    data.write_text(_PAYLOAD)

    first = _helper_ok(runner, "track", "old.pvt")

    warnings = [line for line in first.output.splitlines() if "Skipping " in line]
    assert len(warnings) == 1, first.output
    assert str(data) in warnings[0]
    assert (pipeline_dir / "old.pvt.pvt").is_file()

    tracked = _helper_ok(runner, "track", "--force", "old.pvt")
    result = _helper_ok(runner, "status", "--tracked-only", "--json")
    rows = json.loads(result.stdout)["tracked_files"]
    restored = _helper_ok(runner, "checkout", "--all", "--force")
    assert [row["path"] for row in rows] == ["old.pvt"]
    assert data.read_text() == _PAYLOAD
    assert "Skipping " not in tracked.output + result.output + restored.output


@pytest.mark.parametrize("target", ["d.pvt", "d.pvt.pvt"], ids=["data", "sidecar"])
def test_checkout_restores_pvt_named_directory(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, target: str
) -> None:
    directory = pipeline_dir / "d.pvt"
    (directory / "nested").mkdir(parents=True)
    (directory / "empty").mkdir()
    (directory / "notes.pvt").write_text(_PAYLOAD)
    (directory / "nested" / "file.txt").write_text("member")
    _helper_ok(runner, "track", "d.pvt")
    shutil.rmtree(directory)

    _helper_ok(runner, "checkout", target)

    assert sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*")) == [
        "empty",
        "nested",
        "nested/file.txt",
        "notes.pvt",
    ]
    assert (directory / "notes.pvt").read_text() == _PAYLOAD
    assert (directory / "nested" / "file.txt").read_text() == "member"
    assert not (pipeline_dir / "d").exists()


def test_gc_reads_only_the_true_sidecar_with_pvt_payload_present(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data = _helper_tracked_payload(runner, root)
    data.unlink()
    data.write_text(_PAYLOAD)
    recorded = track.read_pvt_file(root / "old.pvt.pvt")
    assert recorded is not None
    live = recorded["hash"]
    garbage = gc_project.publish(workspace, "garbage")
    before = gc_project.keys(workspace)

    _helper_ok(runner, "gc", "--dry-run", "--grace-hours", "0")

    assert gc_project.keys(workspace) == before == {live, garbage}
    _helper_ok(runner, "gc", "--yes", "--grace-hours", "0")
    assert gc_project.keys(workspace) == {live}
    assert data.read_text() == _PAYLOAD
    data.unlink()
    _helper_ok(runner, "checkout", "old.pvt")
    assert data.read_text() == _PAYLOAD


@pytest.mark.parametrize(
    "command",
    [["checkout", "--all", "--force"], ["verify"], ["gc", "--dry-run"]],
    ids=["checkout", "verify", "gc"],
)
def test_corrupt_own_sidecar_never_parses_pvt_payload(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    command: list[str],
) -> None:
    _helper_committed_stage(runner, pipeline_dir)
    data = _helper_tracked_payload(runner, pipeline_dir)
    sidecar = pipeline_dir / "old.pvt.pvt"
    sidecar.write_text("path: [broken-sidecar\n")

    result = runner.invoke(cli.cli, command)

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert f"Skipping {data}:" not in result.output
    assert data.read_text() == _PAYLOAD
    assert sidecar.read_text() == "path: [broken-sidecar\n"


def test_dangling_own_sidecar_skips_payload_and_keeps_all_gc_objects(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data = root / "old.pvt"
    data.write_text(_PAYLOAD)
    sidecar = root / "old.pvt.pvt"
    sidecar.symlink_to("missing-record")
    first = gc_project.publish(workspace, "first")
    second = gc_project.publish(workspace, "second")

    result = _helper_ok(runner, "status", "--tracked-only", "--json")

    assert json.loads(result.stdout)["tracked_files"] == []
    assert "Skipping " not in result.output
    collected = _helper_ok(runner, "gc", "--yes", "--grace-hours", "0")
    assert "Skipping " not in collected.output
    assert gc_project.keys(workspace) == {first, second}
    assert data.read_text() == _PAYLOAD
    assert sidecar.is_symlink() and not sidecar.exists()


@pytest.mark.parametrize("name", ["junk.pvt", "x.pvt"], ids=["junk", "true-sidecar"])
def test_corrupt_sidecar_without_own_sidecar_still_warns_and_refuses(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    name: str,
) -> None:
    sidecar = pipeline_dir / name
    sidecar.write_text(_PAYLOAD)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    result = runner.invoke(cli.cli, ["checkout", "--all", "--force"])

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert f"Skipping {sidecar}:" in status.output
    assert sidecar.read_text() == _PAYLOAD
    assert not sidecar.with_suffix("").exists()


def test_unreadable_true_sidecar_still_warns_and_refuses(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    data = pipeline_dir / "x"
    data.write_text("ordinary payload")
    _helper_ok(runner, "track", "x")
    sidecar = pipeline_dir / "x.pvt"
    recorded = sidecar.read_bytes()
    sidecar.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            sidecar.read_bytes()

        status = _helper_ok(runner, "status", "--tracked-only", "--json")
        result = runner.invoke(cli.cli, ["checkout", "--all", "--force"])
    finally:
        sidecar.chmod(0o600)

    assert json.loads(status.stdout)["tracked_files"] == []
    assert f"Skipping {sidecar}:" in status.output
    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert sidecar.read_bytes() == recorded
    assert data.read_text() == "ordinary payload"


@pytest.mark.parametrize(
    "command",
    [["checkout", "--all", "--force"], ["verify"], ["gc", "--dry-run"]],
    ids=["checkout", "verify", "gc"],
)
def test_unreadable_own_sidecar_never_parses_pvt_payload(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    command: list[str],
) -> None:
    _helper_committed_stage(runner, pipeline_dir)
    data = _helper_tracked_payload(runner, pipeline_dir)
    sidecar = pipeline_dir / "old.pvt.pvt"
    recorded = sidecar.read_bytes()
    sidecar.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            sidecar.read_bytes()

        result = runner.invoke(cli.cli, command)
    finally:
        sidecar.chmod(0o600)

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert f"Skipping {data}:" not in result.output
    assert sidecar.read_bytes() == recorded
    assert data.read_text() == _PAYLOAD


@pytest.mark.parametrize(
    "make_sidecar",
    [pytest.param(pathlib.Path.mkdir, id="directory"), pytest.param(os.mkfifo, id="fifo")],
)
def test_own_sidecar_entry_kind_does_not_make_payload_metadata(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    make_sidecar: Callable[[pathlib.Path], object],
) -> None:
    data = pipeline_dir / "old.pvt"
    data.write_text(_PAYLOAD)
    make_sidecar(pipeline_dir / "old.pvt.pvt")

    result = _helper_ok(runner, "status", "--tracked-only", "--json")

    assert json.loads(result.stdout)["tracked_files"] == []
    assert "Skipping " not in result.output
    assert data.read_text() == _PAYLOAD


def test_missing_pvt_target_keeps_unknown_target_failure(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    result = runner.invoke(cli.cli, ["checkout", "old.pvt"])

    assert result.exit_code == 1, result.output
    assert "'old'" in result.output
    assert not (pipeline_dir / "old").exists()
    assert not (pipeline_dir / "old.pvt").exists()
    assert not (pipeline_dir / "old.pvt.pvt").exists()


@pytest.mark.parametrize("target", ["old.pvt", "old.pvt.pvt"], ids=["data", "sidecar"])
def test_remote_commands_select_pvt_named_data(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    moto_s3_bucket: str,
    target: str,
) -> None:
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    data = _helper_tracked_payload(runner, pipeline_dir)
    recorded = track.read_pvt_file(pipeline_dir / "old.pvt.pvt")
    assert recorded is not None
    object_path = cache.get_cache_path(
        pipeline_dir / ".pivot" / "cache" / "files", recorded["hash"]
    )

    pushed = _helper_ok(runner, "push", target)
    data.unlink()
    object_path.unlink()
    fetched = _helper_ok(runner, "fetch", target)
    assert object_path.read_text() == _PAYLOAD
    assert not data.exists()
    object_path.unlink()
    pulled = _helper_ok(runner, "pull", target)

    assert data.read_text() == _PAYLOAD
    assert not (pipeline_dir / "old").exists()
    assert "Skipping " not in pushed.output + fetched.output + pulled.output


@pytest.mark.parametrize(
    "target", ["data/demo/alive.txt.pvt", "data/demo/alive.txt.pvt.pvt"], ids=["data", "sidecar"]
)
def test_pvt_named_tracked_target_does_not_push_another_stages_row(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    moto_s3_bucket: str,
    target: str,
) -> None:
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    output = _helper_committed_stage(runner, pipeline_dir)
    with state.StateDB(pipeline_dir / ".pivot", readonly=True) as db:
        assert len(db.list_run_cache_rows()) == 1
    data = pipeline_dir / "data" / "demo" / "alive.txt.pvt"
    data.write_text(_PAYLOAD)
    _helper_ok(runner, "track", "data/demo/alive.txt.pvt")
    recorded = track.read_pvt_file(pipeline_dir / "data" / "demo" / "alive.txt.pvt.pvt")
    assert recorded is not None

    _helper_ok(runner, "push", "--remote-run-cache", target)

    client = cast("_S3Client", boto3.Session(region_name="us-east-1").client("s3"))
    objects = client.list_objects_v2(Bucket=moto_s3_bucket, Prefix="cache/")
    assert {entry["Key"] for entry in objects.get("Contents", [])} == {
        keys.hash_to_key("cache/", recorded["hash"])
    }
    assert output.read_text() == "stage output"
    assert data.read_text() == _PAYLOAD
