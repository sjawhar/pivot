from __future__ import annotations

import json
import os
import pathlib
import shlex
import shutil
import subprocess
from typing import TYPE_CHECKING, Any, Protocol, cast

import boto3
import pytest
import xxhash
import yaml

from pivot import cli, discovery, project
from pivot.remote import keys, sync
from pivot.storage import cache, state, track
from tests import helpers
from tests.cli import gc_project

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing


_PAYLOAD = "path: [unclosed\n"
_DOT_NAMES = (
    pytest.param(".pvt", id="dot1"),
    pytest.param("..pvt", id="dot2"),
    pytest.param("...pvt", id="dot3"),
)
_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def alive() -> str:
    return "stage output"


with Pipeline("demo") as pipeline:
    alive()
"""
_DIRECTORY_PIPELINE = """\
import pathlib
import tempfile

from pivot import Pipeline, stage


@stage
def bundle() -> pathlib.Path:
    output = pathlib.Path(tempfile.mkdtemp())
    (output / {name!r}).write_text("directory member")
    (output / "other.txt").write_text("recorded sibling")
    return output


with Pipeline("demo") as pipeline:
    bundle()
"""


class _S3Client(Protocol):
    def list_objects_v2(self, **kwargs: object) -> dict[str, Any]: ...

    def put_object(self, **kwargs: object) -> dict[str, Any]: ...

    def get_object(self, **kwargs: object) -> dict[str, Any]: ...


def _helper_ok(runner: click.testing.CliRunner, *args: str) -> click.testing.Result:
    result = runner.invoke(cli.cli, list(args))
    assert result.exit_code == 0, result.output
    return result


def _helper_tracked_payload(
    runner: click.testing.CliRunner, root: pathlib.Path, name: str = "old.pvt"
) -> pathlib.Path:
    data = root / name
    data.write_text(_PAYLOAD)
    _helper_ok(runner, "track", name)
    return data


def _helper_exact_pvt_record(
    runner: click.testing.CliRunner, root: pathlib.Path, name: str = ".pvt"
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    data = root / "x"
    data.write_bytes(b"ordinary payload")
    _helper_ok(runner, "track", "x")
    sidecar = root / "x.pvt"
    recorded = track.read_pvt_file(sidecar)
    assert recorded is not None
    assert recorded["path"] == "x"
    record_bytes = sidecar.read_bytes()
    object_path = cache.get_cache_path(root / ".pivot" / "cache" / "files", recorded["hash"])
    assert object_path.read_bytes() == b"ordinary payload"
    sidecar = sidecar.rename(root / name)
    assert sidecar.read_bytes() == record_bytes
    return data, sidecar, object_path


def _helper_committed_stage(runner: click.testing.CliRunner, root: pathlib.Path) -> pathlib.Path:
    (root / "pipeline.py").write_text(_PIPELINE)
    output = root / "data" / "demo" / "alive.txt"
    output.parent.mkdir(parents=True)
    output.write_text("stage output")
    _helper_ok(runner, "commit", "demo/alive")
    return output


@pytest.fixture
def import_workspace(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    git_repo: tuple[pathlib.Path, Callable[[str], str]],
    moto_s3_bucket: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> gc_project.Workspace:
    source, commit = git_repo
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    _helper_committed_stage(runner, source)
    _helper_ok(runner, "push", "demo/alive")
    commit("source output")
    subprocess.run(
        ["git", "config", "uploadArchive.allowUnreachable", "true"],
        cwd=source,
        check=True,
        capture_output=True,
    )
    return gc_project.internal_workspace(tmp_path_factory.mktemp("import-update"), monkeypatch)


def _helper_tracked_directory_member(
    runner: click.testing.CliRunner, root: pathlib.Path, name: str
) -> tuple[pathlib.Path, pathlib.Path]:
    directory = root / "tracked"
    directory.mkdir()
    member = directory / name
    member.write_text("directory member")
    sibling = directory / "other.txt"
    sibling.write_text("recorded sibling")
    _helper_ok(runner, "track", "tracked")
    return member, sibling


def _helper_stage_directory_member(
    _runner: click.testing.CliRunner, root: pathlib.Path, name: str
) -> tuple[pathlib.Path, pathlib.Path]:
    (root / "pipeline.py").write_text(_DIRECTORY_PIPELINE.format(name=name))
    helpers.ok(helpers.run_pivot(root, pathlib.Path.home(), "repro"))
    directory = root / "data" / "demo" / "bundle.dat"
    member = directory / name
    sibling = directory / "other.txt"
    assert member.read_text() == "directory member"
    assert sibling.read_text() == "recorded sibling"
    return member, sibling


def _helper_root_pvt_target(
    runner: click.testing.CliRunner, root: pathlib.Path, name: str
) -> tuple[pathlib.Path, pathlib.Path]:
    data, sidecar, _ = _helper_exact_pvt_record(runner, root, name)
    return sidecar, data


def _helper_workspace_bytes(root: pathlib.Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_relative_to(root / ".git")
        and (
            not path.is_relative_to(root / ".pivot")
            or path.is_relative_to(root / ".pivot" / "cache" / "files")
            or path.is_relative_to(root / ".pivot" / "cache" / "trees")
            or path.is_relative_to(root / ".pivot" / "stages")
        )
    }


def _helper_assert_no_directory_repair_target(
    output: str, root: pathlib.Path, sidecar: pathlib.Path
) -> None:
    forbidden = {sidecar.parent.resolve(), root.resolve(), root.parent.resolve()}
    for hint in output.split("`pivot track --force ")[1:]:
        (target,) = shlex.split(hint.split("`", 1)[0])
        assert target.rstrip("/").rsplit("/", 1)[-1] not in ("", ".", ".."), output
        assert (root / target).resolve() not in forbidden, output


def _helper_name_boundary_file(
    runner: click.testing.CliRunner, root: pathlib.Path, shortfall: int, suffix: str
) -> pathlib.Path:
    name_max = os.pathconf(root, "PC_NAME_MAX")
    name = "L" * (name_max - shortfall - len(os.fsencode(suffix))) + suffix
    assert len(os.fsencode(name)) == name_max - shortfall
    data = root / name
    data.write_text(_PAYLOAD)
    _helper_ok(runner, "track", name)
    return data


def _helper_path_boundary_file(root: pathlib.Path, probe_delta: int) -> pathlib.Path:
    name_max = os.pathconf(root, "PC_NAME_MAX")
    path_max = os.pathconf(root, "PC_PATH_MAX")
    # `getconf PATH_MAX .` counts the terminating NUL, unlike the encoded path length.
    probe_suffix_bytes = len(os.fsencode(".pvt.pvt"))
    name = "L" * (name_max - probe_suffix_bytes)
    parent = root
    remaining = path_max + probe_delta - len(os.fsencode(root / name)) - probe_suffix_bytes
    assert remaining > 1
    while remaining > name_max + 1:
        length = min(name_max, remaining - 3)
        parent /= "d" * length
        parent.mkdir()
        remaining -= length + 1
    parent /= "d" * (remaining - 1)
    parent.mkdir()
    data = parent / name
    assert len(os.fsencode(str(data) + ".pvt.pvt")) == path_max + probe_delta
    assert len(os.fsencode(str(data) + ".pvt")) < path_max
    return data


@pytest.mark.parametrize("name", [pytest.param("old.pvt", id="ordinary"), *_DOT_NAMES])
@pytest.mark.parametrize("target_suffix", ["", ".pvt"], ids=["data", "sidecar"])
def test_checkout_restores_pvt_named_data(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    name: str,
    target_suffix: str,
) -> None:
    data = _helper_tracked_payload(runner, pipeline_dir, name)
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()
    data.unlink()

    _helper_ok(runner, "checkout", name + target_suffix)

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded
    assert not (pipeline_dir / "old").exists()


@pytest.mark.parametrize("name", [pytest.param("old.pvt", id="ordinary"), *_DOT_NAMES])
def test_first_track_warns_once_then_treats_pvt_payload_as_data(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    data = pipeline_dir / name
    data.write_text(_PAYLOAD)

    first = _helper_ok(runner, "track", name)

    warnings = [line for line in first.output.splitlines() if "Skipping " in line]
    assert len(warnings) == 1, first.output
    assert str(data) in warnings[0]
    sidecar = track.get_pvt_path(data)
    assert sidecar.is_file()

    tracked = _helper_ok(runner, "track", "--force", name)
    result = _helper_ok(runner, "status", "--tracked-only", "--json")
    rows = json.loads(result.stdout)["tracked_files"]
    restored = _helper_ok(runner, "checkout", "--all", "--force")
    assert [row["path"] for row in rows] == [name]
    assert data.read_text() == _PAYLOAD
    assert "Skipping " not in tracked.output + result.output + restored.output
    before = _helper_workspace_bytes(pipeline_dir)
    updated = _helper_ok(runner, "update")
    assert "No imports found" in updated.output
    assert "Skipping " not in updated.output
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", [pytest.param("notes.pvt", id="ordinary"), *_DOT_NAMES])
@pytest.mark.parametrize("target", ["d.pvt", "d.pvt.pvt"], ids=["data", "sidecar"])
def test_checkout_restores_pvt_named_directory(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, target: str, name: str
) -> None:
    directory = pipeline_dir / "d.pvt"
    (directory / "nested").mkdir(parents=True)
    (directory / "empty").mkdir()
    (directory / name).write_text(_PAYLOAD)
    (directory / "nested" / "file.txt").write_text("member")
    _helper_ok(runner, "track", "d.pvt")
    before = _helper_workspace_bytes(pipeline_dir)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == ["d.pvt"]
    collected = runner.invoke(cli.cli, ["gc", "--yes", "--grace-hours", "0"])
    assert collected.exit_code == 1, collected.output
    assert str(directory / name) in collected.stderr
    assert _helper_workspace_bytes(pipeline_dir) == before
    shutil.rmtree(directory)

    _helper_ok(runner, "checkout", target)

    assert sorted(
        path.relative_to(directory).as_posix() for path in directory.rglob("*")
    ) == sorted([name, "empty", "nested", "nested/file.txt"])
    assert (directory / name).read_text() == _PAYLOAD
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


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_invalid_derived_name_stray_preserves_unrelated_tracked_data(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data = _helper_tracked_payload(runner, root, "x")
    stray = root / "sub" / name
    stray.parent.mkdir()
    stray.write_text(_PAYLOAD)
    gc_project.publish(workspace, "garbage")
    before = _helper_workspace_bytes(root)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")

    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == ["x"]
    assert f"Skipping {stray}:" in status.stderr
    assert _helper_workspace_bytes(root) == before
    data.unlink()
    _helper_ok(runner, "checkout", "x")
    assert data.read_text() == _PAYLOAD
    assert _helper_workspace_bytes(root) == before

    collected = runner.invoke(cli.cli, ["gc", "--yes", "--grace-hours", "0"])

    assert collected.exit_code == 1, collected.output
    assert str(stray) in collected.stderr
    assert _helper_workspace_bytes(root) == before


@pytest.mark.parametrize("name", [pytest.param("junk.pvt", id="ordinary"), *_DOT_NAMES])
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(["checkout"], id="checkout"),
        pytest.param(["checkout", "--all", "--force"], id="checkout-all-force"),
        pytest.param(["verify"], id="verify"),
    ],
)
def test_invalid_derived_name_stray_refuses_without_directory_repair_or_mutation(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    name: str,
    command: list[str],
) -> None:
    data = _helper_tracked_payload(runner, pipeline_dir, "x")
    output = _helper_committed_stage(runner, pipeline_dir)
    stray = pipeline_dir / "sub" / name
    stray.parent.mkdir()
    stray.write_text(_PAYLOAD)
    sibling = stray.parent / "other.txt"
    sibling.write_bytes(b"unrelated local edit")
    data.unlink()
    before = _helper_workspace_bytes(pipeline_dir)

    result = runner.invoke(cli.cli, command)

    assert result.exit_code == 1, result.output
    assert f"Cannot read .pvt file {stray}:" in result.output, result.output
    assert "restore the sidecar from version control" in result.output, result.output
    assert "Unexpected" not in result.output
    _helper_assert_no_directory_repair_target(result.output, pipeline_dir, stray)
    assert not data.exists()
    assert output.read_bytes() == b"stage output"
    assert sibling.read_bytes() == b"unrelated local edit"
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_invalid_derived_name_update_refuses_literal_target_without_mutation(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    stray = pipeline_dir / name
    stray.write_text(_PAYLOAD)
    before = _helper_workspace_bytes(pipeline_dir)

    untargeted = _helper_ok(runner, "update")
    targeted = runner.invoke(cli.cli, ["update", name])

    assert "No imports found" in untargeted.stdout
    assert f"Skipping {stray}:" in untargeted.stderr
    assert targeted.exit_code == 1, targeted.output
    assert any(line.endswith(str(stray)) for line in targeted.stderr.splitlines()), targeted.output
    assert "Traceback" not in targeted.output + untargeted.output
    assert "Unexpected ValueError" not in targeted.output + untargeted.output
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_invalid_derived_name_update_refuses_missing_literal_target_without_mutation(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    _helper_tracked_payload(runner, pipeline_dir, "x")
    recorded = track.read_pvt_file(pipeline_dir / "x.pvt")
    assert recorded is not None
    object_path = cache.get_cache_path(
        pipeline_dir / ".pivot" / "cache" / "files", recorded["hash"]
    )
    assert object_path.read_bytes() == _PAYLOAD.encode()
    missing = pipeline_dir / name
    assert not missing.exists()
    before = _helper_workspace_bytes(pipeline_dir)

    result = runner.invoke(cli.cli, ["update", name])

    assert result.exit_code == 1, result.output
    assert any(line.endswith(str(missing)) for line in result.stderr.splitlines()), result.output
    assert "Traceback" not in result.output
    assert "Unexpected " not in result.output
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_invalid_derived_name_update_refuses_non_import_literal_record_without_mutation(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    _, sidecar, _ = _helper_exact_pvt_record(runner, pipeline_dir, name)
    before = _helper_workspace_bytes(pipeline_dir)

    result = runner.invoke(cli.cli, ["update", name])

    assert result.exit_code == 1, result.output
    assert any(
        line.startswith("Not an import: ") and line.endswith(str(sidecar))
        for line in result.stderr.splitlines()
    ), result.output
    assert "Traceback" not in result.output
    assert "Unexpected " not in result.output
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", _DOT_NAMES)
@pytest.mark.parametrize(
    "targets",
    [pytest.param(("{name}",), id="named"), pytest.param((), id="discovered")],
)
@pytest.mark.parametrize(
    "options",
    [pytest.param((), id="update"), pytest.param(("--dry-run",), id="dry-run")],
)
def test_invalid_derived_name_update_refuses_literal_import_without_mutation(
    runner: click.testing.CliRunner,
    import_workspace: gc_project.Workspace,
    git_repo: tuple[pathlib.Path, Callable[[str], str]],
    name: str,
    targets: tuple[str, ...],
    options: tuple[str, ...],
) -> None:
    source, _ = git_repo
    root = import_workspace["root"]
    _helper_ok(runner, "import", str(source), "demo/alive", "--rev", "HEAD", "--out", "imported")
    sidecar = (root / "imported.pvt").rename(root / name)
    assert (root / "imported").read_text() == "stage output"
    assert not track.get_pvt_path(sidecar).exists()
    _helper_tracked_payload(runner, root, "control")
    before = _helper_workspace_bytes(root)

    result = runner.invoke(
        cli.cli, ["update", *options, *(target.format(name=name) for target in targets)]
    )

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.stderr
    assert f"{sidecar}.pvt" not in result.stderr
    assert "beside its data" in result.stderr
    assert "name plus '.pvt'" in result.stderr
    assert result.stdout == ""
    assert "Traceback" not in result.output
    assert "Unexpected " not in result.output
    assert _helper_workspace_bytes(root) == before


@pytest.mark.parametrize(
    "targets",
    [pytest.param(("..pvt", "other"), id="named"), pytest.param((), id="discovered")],
)
def test_invalid_derived_name_import_refusal_keeps_other_import_updating(
    runner: click.testing.CliRunner,
    import_workspace: gc_project.Workspace,
    git_repo: tuple[pathlib.Path, Callable[[str], str]],
    monkeypatch: pytest.MonkeyPatch,
    targets: tuple[str, ...],
) -> None:
    source, commit = git_repo
    root = import_workspace["root"]
    for out in ("blocked", "other"):
        _helper_ok(runner, "import", str(source), "demo/alive", "--rev", "HEAD", "--out", out)
    sidecar = (root / "blocked.pvt").rename(root / "..pvt")
    _helper_tracked_payload(runner, root, "control")
    with project.bound_root(source), monkeypatch.context() as source_patch:
        source_patch.chdir(source)
        output = source / "data" / "demo" / "alive.txt"
        output.unlink()
        output.write_text("changed stage output")
        _helper_ok(runner, "commit", "demo/alive")
        _helper_ok(runner, "push", "demo/alive")
        new_head = commit("changed source output")
    before = _helper_workspace_bytes(root)

    result = runner.invoke(cli.cli, ["update", *targets])

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.stderr
    assert f"{sidecar}.pvt" not in result.stderr
    assert "beside its data" in result.stderr
    assert "name plus '.pvt'" in result.stderr
    assert f"Updated: {root / 'other'}" in result.stdout
    assert (root / "other").read_text() == "changed stage output"
    updated = track.read_pvt_file(root / "other.pvt")
    assert updated is not None and "source" in updated
    assert updated["source"]["rev_lock"] == new_head
    assert "Traceback" not in result.output
    assert "Unexpected " not in result.output
    permitted = {"other", "other.pvt"}
    assert {
        path: content
        for path, content in _helper_workspace_bytes(root).items()
        if path not in permitted
    } == {path: content for path, content in before.items() if path not in permitted}


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_exact_pvt_record_status_lists_recorded_path_with_warning(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    data, sidecar, object_path = _helper_exact_pvt_record(runner, pipeline_dir, name)
    recorded = sidecar.read_bytes()

    status = _helper_ok(runner, "status", "--tracked-only", "--json")

    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == ["x"]
    assert sidecar.name in status.stderr
    assert repr(data.name) in status.stderr
    assert "has no data filename before '.pvt'" in status.stderr, status.output
    assert "use the file named" not in status.stderr
    assert "Set path: to that name" not in status.stderr
    assert "Unexpected" not in status.output
    assert data.read_bytes() == b"ordinary payload"
    assert sidecar.read_bytes() == recorded
    assert object_path.read_bytes() == b"ordinary payload"
    assert not (pipeline_dir / "x.pvt").exists()


@pytest.mark.parametrize(
    "name, warning_fragment",
    [
        pytest.param("ordinary.pvt", "Run `pivot track --force ordinary`", id="ordinary"),
        pytest.param(".pvt", "has no data filename before '.pvt'", id="dot1"),
        pytest.param("..pvt", "has no data filename before '.pvt'", id="dot2"),
        pytest.param("...pvt", "has no data filename before '.pvt'", id="dot3"),
    ],
)
def test_old_format_directory_record_status_warns_without_directory_repair_or_mutation(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    name: str,
    warning_fragment: str,
) -> None:
    member, sibling = _helper_tracked_directory_member(runner, pipeline_dir, "a.txt")
    original = pipeline_dir / "tracked.pvt"
    current = yaml.safe_load(original.read_text())
    manifest: list[dict[str, object]] = [
        {
            "relpath": path.relative_to(member.parent).as_posix(),
            "hash": cache.hash_file(path)[0],
            "size": path.stat().st_size,
            "isexec": False,
        }
        for path in (member, sibling)
    ]
    inline: dict[str, object] = {"manifest": manifest, "empty_dirs": list[str]()}
    old_hash = xxhash.xxh64(
        json.dumps(inline, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    legacy = {
        "path": "tracked",
        "hash": old_hash,
        "size": 32,
        "num_files": 2,
        **inline,
    }
    sidecar = pipeline_dir / name
    sidecar.write_text(yaml.safe_dump(legacy, sort_keys=False))
    original.unlink()
    (pipeline_dir / "tracked.pvt.listing").unlink()
    cache.get_cache_path(pipeline_dir / ".pivot" / "cache" / "files", current["hash"]).unlink()
    before = _helper_workspace_bytes(pipeline_dir)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")

    assert [(row["path"], row["status"]) for row in json.loads(status.stdout)["tracked_files"]] == [
        ("tracked", "clean")
    ]
    assert f"{name} was written by an older pivot" in status.stderr, status.output
    assert status.stderr.count("written by an older pivot") == 1, status.output
    assert warning_fragment in status.stderr, status.output
    assert "Unexpected" not in status.output
    _helper_assert_no_directory_repair_target(status.output, pipeline_dir, sidecar)
    assert member.read_bytes() == b"directory member"
    assert sibling.read_bytes() == b"recorded sibling"
    assert not (pipeline_dir / f"{name}.listing").exists()
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_exact_pvt_record_checkout_without_target_restores_recorded_path(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    data, sidecar, object_path = _helper_exact_pvt_record(runner, pipeline_dir, name)
    recorded = sidecar.read_bytes()
    data.unlink()

    _helper_ok(runner, "checkout")

    assert data.read_bytes() == b"ordinary payload"
    assert sidecar.read_bytes() == recorded
    assert object_path.read_bytes() == b"ordinary payload"
    assert not (pipeline_dir / "x.pvt").exists()


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_exact_pvt_record_gc_keeps_live_object_and_collects_garbage(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data, sidecar, object_path = _helper_exact_pvt_record(runner, root, name)
    recorded = sidecar.read_bytes()
    record = track.read_pvt_file(sidecar)
    assert record is not None
    live = record["hash"]
    data.unlink()
    garbage = gc_project.publish(workspace, "garbage")
    assert gc_project.keys(workspace) == {live, garbage}

    _helper_ok(runner, "gc", "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == {live}
    assert object_path.read_bytes() == b"ordinary payload"
    assert sidecar.read_bytes() == recorded
    assert not data.exists()
    _helper_ok(runner, "checkout")
    assert data.read_bytes() == b"ordinary payload"
    assert sidecar.read_bytes() == recorded


@pytest.mark.parametrize("name", _DOT_NAMES)
@pytest.mark.parametrize("target_suffix", ["", ".pvt"], ids=["data", "sidecar"])
def test_exact_pvt_payload_with_own_sidecar_remains_data(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    target_suffix: str,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data = root / name
    data.write_text(_PAYLOAD)
    _helper_ok(runner, "track", name)
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()
    record = track.read_pvt_file(sidecar)
    assert record is not None
    live = record["hash"]
    garbage = gc_project.publish(workspace, "garbage")

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    collected = _helper_ok(runner, "gc", "--yes", "--grace-hours", "0")

    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == [name]
    assert "Skipping " not in status.output + collected.output
    assert gc_project.keys(workspace) == {live}
    assert garbage not in gc_project.keys(workspace)
    assert data.read_text() == _PAYLOAD
    data.unlink()
    target = name + target_suffix
    _helper_ok(runner, "checkout", target)
    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded
    before = _helper_workspace_bytes(root)
    updated = runner.invoke(cli.cli, ["update", target])
    assert updated.exit_code == 1, updated.output
    assert f"Not an import: {sidecar}" in updated.stderr
    assert "Skipping " not in updated.output
    assert _helper_workspace_bytes(root) == before


@pytest.mark.parametrize("name", _DOT_NAMES)
@pytest.mark.parametrize(
    "command, refusal, remedy",
    [
        pytest.param(
            ["checkout", "--all", "--force"],
            "Cannot read .pvt file {sidecar}:",
            "restore the sidecar from version control",
            id="checkout",
        ),
        pytest.param(
            ["verify"],
            "Cannot read .pvt file {sidecar}:",
            "restore the sidecar from version control",
            id="verify",
        ),
        pytest.param(
            ["gc", "--yes", "--grace-hours", "0"],
            "Refusing to collect {cache_dir}:",
            "Nothing was removed.",
            id="gc",
        ),
    ],
)
def test_corrupt_exact_pvt_record_warns_and_refuses_without_mutation(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    refusal: str,
    remedy: str,
    name: str,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    output = _helper_committed_stage(runner, root)
    data, sidecar, object_path = _helper_exact_pvt_record(runner, root, name)
    gc_project.publish(workspace, "garbage")
    before = {
        key: cache.get_cache_path(workspace["object_root"], key).read_bytes()
        for key in gc_project.keys(workspace)
    }
    sidecar.write_text(_PAYLOAD)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    result = runner.invoke(cli.cli, command)

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert refusal.format(sidecar=sidecar, cache_dir=workspace["cache_dir"]) in result.output, (
        result.output
    )
    assert remedy in result.output, result.output
    assert "Unexpected" not in status.output + result.output
    _helper_assert_no_directory_repair_target(result.output, root, sidecar)
    assert json.loads(status.stdout)["tracked_files"] == []
    assert str(sidecar) in status.stderr
    assert sidecar.read_bytes() == _PAYLOAD.encode()
    assert data.read_bytes() == b"ordinary payload"
    assert object_path.read_bytes() == b"ordinary payload"
    assert output.read_bytes() == b"stage output"
    assert {
        key: cache.get_cache_path(workspace["object_root"], key).read_bytes()
        for key in gc_project.keys(workspace)
    } == before
    assert not (root / "x.pvt").exists()


@pytest.mark.parametrize("name", _DOT_NAMES)
@pytest.mark.parametrize(
    "command, refusal, remedy",
    [
        pytest.param(
            ["checkout", "--all", "--force"],
            "Cannot read .pvt file {sidecar}:",
            "restore the sidecar from version control",
            id="checkout",
        ),
        pytest.param(
            ["verify"],
            "Cannot read .pvt file {sidecar}:",
            "restore the sidecar from version control",
            id="verify",
        ),
        pytest.param(
            ["gc", "--yes", "--grace-hours", "0"],
            "Refusing to collect {cache_dir}:",
            "Nothing was removed.",
            id="gc",
        ),
    ],
)
def test_unreadable_exact_pvt_record_warns_and_refuses_without_mutation(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    refusal: str,
    remedy: str,
    name: str,
) -> None:
    assert os.geteuid() != 0, "Permission-boundary coverage requires a non-root process"
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    output = _helper_committed_stage(runner, root)
    data, sidecar, object_path = _helper_exact_pvt_record(runner, root, name)
    recorded = sidecar.read_bytes()
    permissions = sidecar.stat().st_mode & 0o777
    gc_project.publish(workspace, "garbage")
    before = {
        key: cache.get_cache_path(workspace["object_root"], key).read_bytes()
        for key in gc_project.keys(workspace)
    }
    sidecar.chmod(0o000)
    try:
        with pytest.raises(PermissionError):
            sidecar.read_bytes()

        status = _helper_ok(runner, "status", "--tracked-only", "--json")
        result = runner.invoke(cli.cli, command)

        with pytest.raises(PermissionError):
            sidecar.read_bytes()
    finally:
        sidecar.chmod(permissions)

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert refusal.format(sidecar=sidecar, cache_dir=workspace["cache_dir"]) in result.output, (
        result.output
    )
    assert remedy in result.output, result.output
    assert "Unexpected" not in status.output + result.output
    _helper_assert_no_directory_repair_target(result.output, root, sidecar)
    assert json.loads(status.stdout)["tracked_files"] == []
    assert str(sidecar) in status.stderr
    assert sidecar.read_bytes() == recorded
    assert data.read_bytes() == b"ordinary payload"
    assert object_path.read_bytes() == b"ordinary payload"
    assert output.read_bytes() == b"stage output"
    assert {
        key: cache.get_cache_path(workspace["object_root"], key).read_bytes()
        for key in gc_project.keys(workspace)
    } == before
    assert not (root / "x.pvt").exists()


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


def test_junk_sidecar_without_own_sidecar_still_warns_and_refuses(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    sidecar = pipeline_dir / "junk.pvt"
    sidecar.write_text(_PAYLOAD)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    result = runner.invoke(cli.cli, ["checkout", "--all", "--force"])

    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert f"Skipping {sidecar}:" in status.output
    assert sidecar.read_text() == _PAYLOAD
    assert not sidecar.with_suffix("").exists()


def test_corrupt_sidecar_without_own_sidecar_still_warns_and_refuses(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    data = pipeline_dir / "x"
    data.write_text("ordinary payload")
    _helper_ok(runner, "track", "x")
    sidecar = pipeline_dir / "x.pvt"
    recorded = track.read_pvt_file(sidecar)
    assert recorded is not None
    object_path = cache.get_cache_path(
        pipeline_dir / ".pivot" / "cache" / "files", recorded["hash"]
    )
    assert object_path.read_bytes() == b"ordinary payload"
    sidecar.write_text(_PAYLOAD)

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    result = runner.invoke(cli.cli, ["checkout", "--all", "--force"])

    assert json.loads(status.stdout)["tracked_files"] == []
    assert f"Skipping {sidecar}:" in status.output
    assert result.exit_code == 1, result.output
    assert str(sidecar) in result.output
    assert sidecar.read_text() == _PAYLOAD
    assert data.read_bytes() == b"ordinary payload"
    assert object_path.read_bytes() == b"ordinary payload"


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


@pytest.mark.parametrize("name", _DOT_NAMES)
@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(_helper_tracked_directory_member, id="tracked-directory"),
        pytest.param(_helper_stage_directory_member, id="stage-directory"),
        pytest.param(_helper_root_pvt_target, id="project-root"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(["checkout", "--force"], id="checkout"),
        pytest.param(["push", "--remote-run-cache"], id="push"),
        pytest.param(["fetch"], id="fetch"),
        pytest.param(["pull", "--force", "--remote-run-cache"], id="pull"),
    ],
)
def test_literal_pvt_target_refuses_without_broadening(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    moto_s3_bucket: str,
    setup: Callable[
        [click.testing.CliRunner, pathlib.Path, str], tuple[pathlib.Path, pathlib.Path]
    ],
    command: list[str],
    name: str,
) -> None:
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "cache": {"checkout_mode": ["copy"]},
                "remotes": {"origin": f"s3://{moto_s3_bucket}/cache"},
            }
        )
    )
    member, sibling = setup(runner, pipeline_dir, name)
    target = member.relative_to(pipeline_dir).as_posix()
    assert not track.get_pvt_path(member).exists()
    sibling.unlink()
    sibling.write_bytes(b"unrelated local edit")
    before = _helper_workspace_bytes(pipeline_dir)
    client = cast("_S3Client", boto3.Session(region_name="us-east-1").client("s3"))
    client.put_object(Bucket=moto_s3_bucket, Key="cache/unrelated", Body=b"remote sentinel")
    remote_before = client.list_objects_v2(Bucket=moto_s3_bucket, Prefix="cache/")
    keys_before = {entry["Key"] for entry in remote_before.get("Contents", [])}
    assert keys_before == {"cache/unrelated"}

    result = runner.invoke(cli.cli, [*command, target])

    assert result.exit_code == 1, result.output
    assert any(
        line.startswith("Error: ") and f"'{target}'" in line for line in result.stderr.splitlines()
    ), result.output
    assert sibling.read_bytes() == b"unrelated local edit"
    assert _helper_workspace_bytes(pipeline_dir) == before
    remote_after = client.list_objects_v2(Bucket=moto_s3_bucket, Prefix="cache/")
    assert {entry["Key"] for entry in remote_after.get("Contents", [])} == keys_before
    sentinel = client.get_object(Bucket=moto_s3_bucket, Key="cache/unrelated")
    assert sentinel["Body"].read() == b"remote sentinel"


@pytest.mark.parametrize("name", _DOT_NAMES)
def test_literal_pvt_member_does_not_select_stage_run_cache_row(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, name: str
) -> None:
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"cache": {"checkout_mode": ["copy"]}})
    )
    member, sibling = _helper_stage_directory_member(runner, pipeline_dir, name)
    pipeline = discovery.discover_pipeline(pipeline_dir)
    assert pipeline is not None
    stages = {stage: pipeline.get_stage(stage) for stage in pipeline.list_stages()}
    with state.StateDB(pipeline_dir / ".pivot", readonly=True) as db:
        assert len(db.list_run_cache_rows()) == 1
    before = _helper_workspace_bytes(pipeline_dir)

    assert sync.target_row_stages([member.relative_to(pipeline_dir).as_posix()], stages) == [None]

    assert sibling.read_text() == "recorded sibling"
    assert _helper_workspace_bytes(pipeline_dir) == before


@pytest.mark.parametrize("name", [pytest.param("old.pvt", id="ordinary"), *_DOT_NAMES])
@pytest.mark.parametrize("target_suffix", ["", ".pvt"], ids=["data", "sidecar"])
def test_remote_commands_select_pvt_named_data(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    moto_s3_bucket: str,
    name: str,
    target_suffix: str,
) -> None:
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    data = _helper_tracked_payload(runner, pipeline_dir, name)
    sidecar = track.get_pvt_path(data)
    sidecar_bytes = sidecar.read_bytes()
    recorded = track.read_pvt_file(sidecar)
    assert recorded is not None
    object_path = cache.get_cache_path(
        pipeline_dir / ".pivot" / "cache" / "files", recorded["hash"]
    )
    target = name + target_suffix

    pushed = _helper_ok(runner, "push", target)
    data.unlink()
    object_path.unlink()
    fetched = _helper_ok(runner, "fetch", target)
    assert object_path.read_text() == _PAYLOAD
    assert not data.exists()
    object_path.unlink()
    pulled = _helper_ok(runner, "pull", target)

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == sidecar_bytes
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


@pytest.mark.parametrize(
    "shortfall",
    [pytest.param(9, id="probe-name-max-minus-one"), pytest.param(8, id="probe-name-max")],
)
def test_name_boundary_missing_own_probe_preserves_discovery_and_checkout(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, shortfall: int
) -> None:
    data = _helper_name_boundary_file(runner, pipeline_dir, shortfall, "")
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()
    data.unlink()

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == [data.name]
    _helper_ok(runner, "checkout")

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded


@pytest.mark.parametrize(
    "shortfall",
    [pytest.param(7, id="name-max-minus-seven"), pytest.param(4, id="name-max-minus-four")],
)
@pytest.mark.parametrize("suffix", ["", ".pvt"], ids=["ordinary", "pvt-named"])
@pytest.mark.parametrize("target_suffix", ["", ".pvt"], ids=["data-target", "sidecar-target"])
def test_name_boundary_overlong_own_probe_preserves_discovery_and_checkout(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    shortfall: int,
    suffix: str,
    target_suffix: str,
) -> None:
    data = _helper_name_boundary_file(runner, pipeline_dir, shortfall, suffix)
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()
    data.unlink()

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == [data.name]
    _helper_ok(runner, "checkout", data.name + target_suffix)

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded


def test_long_data_name_whose_own_sidecar_name_is_too_long_stays_discoverable(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    name = "L" * 250
    data = pipeline_dir / name
    data.write_text("long name data")
    _helper_ok(runner, "track", name)
    data.unlink()
    _helper_ok(runner, "status", "--tracked-only", "--json")
    _helper_ok(runner, "checkout")
    assert data.read_text() == "long name data"


@pytest.mark.parametrize(
    ("shortfall", "suffix"),
    [pytest.param(7, "", id="ordinary"), pytest.param(4, ".pvt", id="pvt-named")],
)
def test_name_boundary_gc_keeps_live_object_and_restorable_payload(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shortfall: int,
    suffix: str,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data = _helper_name_boundary_file(runner, root, shortfall, suffix)
    recorded = track.read_pvt_file(track.get_pvt_path(data))
    assert recorded is not None
    live = recorded["hash"]
    object_path = cache.get_cache_path(workspace["object_root"], live)
    data.unlink()
    garbage = gc_project.publish(workspace, "garbage")

    _helper_ok(runner, "gc", "--dry-run", "--grace-hours", "0")
    assert gc_project.keys(workspace) == {live, garbage}
    _helper_ok(runner, "gc", "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == {live}
    assert object_path.read_text() == _PAYLOAD
    _helper_ok(runner, "checkout", data.name)
    assert data.read_text() == _PAYLOAD


@pytest.mark.parametrize("target_suffix", ["", ".pvt"], ids=["data-target", "sidecar-target"])
def test_name_boundary_remote_commands_transfer_selected_object(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    moto_s3_bucket: str,
    target_suffix: str,
) -> None:
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    data = _helper_name_boundary_file(runner, pipeline_dir, 4, ".pvt")
    recorded = track.read_pvt_file(track.get_pvt_path(data))
    assert recorded is not None
    object_path = cache.get_cache_path(
        pipeline_dir / ".pivot" / "cache" / "files", recorded["hash"]
    )
    target = data.name + target_suffix

    _helper_ok(runner, "push", target)
    data.unlink()
    object_path.unlink()
    _helper_ok(runner, "fetch", target)
    assert object_path.read_text() == _PAYLOAD
    assert not data.exists()
    object_path.unlink()
    _helper_ok(runner, "pull", target)

    assert data.read_text() == _PAYLOAD


def test_name_boundary_remote_object_selector_accepts_true_sidecar(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    data = _helper_name_boundary_file(runner, pipeline_dir, 4, ".pvt")
    sidecar = track.get_pvt_path(data)
    recorded = track.read_pvt_file(sidecar)
    assert recorded is not None

    selected = sync.get_target_hashes([str(sidecar)], pipeline_dir / ".pivot")

    assert selected == {recorded["hash"]}
    assert data.read_text() == _PAYLOAD


def test_name_boundary_remote_row_selector_selects_the_producing_stage(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    key = "S" * (os.pathconf(pipeline_dir, "PC_NAME_MAX") - len(os.fsencode(".txt.pvt")))
    (pipeline_dir / "pipeline.py").write_text(
        f"""\
from typing import TypedDict

from pivot import Pipeline, stage


class Outputs(TypedDict):
    {key}: str


@stage
def alive() -> Outputs:
    return {{"{key}": "stage output"}}


with Pipeline("demo") as pipeline:
    alive()
"""
    )
    output = pipeline_dir / "data" / "demo" / "alive" / f"{key}.txt"
    output.parent.mkdir(parents=True)
    output.write_text("stage output")
    _helper_ok(runner, "commit", "demo/alive")
    pipeline = discovery.discover_pipeline(pipeline_dir)
    assert pipeline is not None
    stages = {stage: pipeline.get_stage(stage) for stage in pipeline.list_stages()}
    with state.StateDB(pipeline_dir / ".pivot", readonly=True) as db:
        assert len(db.list_run_cache_rows()) == 1

    assert sync.target_row_stages([str(output) + ".pvt"], stages) == ["demo/alive"]
    assert output.read_text() == "stage output"


def test_name_boundary_update_without_imports_preserves_tracked_data(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    data = _helper_name_boundary_file(runner, pipeline_dir, 4, ".pvt")
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()

    _helper_ok(runner, "update")

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded


def test_name_boundary_update_refuses_non_import_true_sidecar(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    data = _helper_name_boundary_file(runner, pipeline_dir, 4, ".pvt")
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()

    result = runner.invoke(cli.cli, ["update", sidecar.name])

    assert result.exit_code == 1, result.output
    assert "Not an import" in result.stderr
    assert str(sidecar) in result.stderr
    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded


@pytest.mark.parametrize(
    "probe_delta",
    [
        pytest.param(-1, id="probe-path-max-minus-one"),
        pytest.param(0, id="probe-path-max"),
        pytest.param(1, id="probe-path-max-plus-one"),
    ],
)
def test_path_boundary_preserves_discovery_and_checkout(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, probe_delta: int
) -> None:
    data = _helper_path_boundary_file(pipeline_dir, probe_delta)
    data.write_text(_PAYLOAD)
    relative = str(data.relative_to(pipeline_dir))
    _helper_ok(runner, "track", relative)
    sidecar = track.get_pvt_path(data)
    recorded = sidecar.read_bytes()
    data.unlink()

    status = _helper_ok(runner, "status", "--tracked-only", "--json")
    assert [row["path"] for row in json.loads(status.stdout)["tracked_files"]] == [relative]
    _helper_ok(runner, "checkout", relative + ".pvt")

    assert data.read_text() == _PAYLOAD
    assert sidecar.read_bytes() == recorded


@pytest.mark.parametrize(
    "probe_delta",
    [
        pytest.param(-1, id="probe-path-max-minus-one"),
        pytest.param(0, id="probe-path-max"),
        pytest.param(1, id="probe-path-max-plus-one"),
    ],
)
def test_path_boundary_gc_keeps_live_object_and_restorable_payload(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_delta: int,
) -> None:
    workspace = gc_project.internal_workspace(tmp_path, monkeypatch)
    root = workspace["root"]
    data = _helper_path_boundary_file(root, probe_delta)
    data.write_text(_PAYLOAD)
    relative = str(data.relative_to(root))
    _helper_ok(runner, "track", relative)
    recorded = track.read_pvt_file(track.get_pvt_path(data))
    assert recorded is not None
    live = recorded["hash"]
    object_path = cache.get_cache_path(workspace["object_root"], live)
    data.unlink()
    garbage = gc_project.publish(workspace, "garbage")

    _helper_ok(runner, "gc", "--dry-run", "--grace-hours", "0")
    assert gc_project.keys(workspace) == {live, garbage}
    _helper_ok(runner, "gc", "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == {live}
    assert object_path.read_text() == _PAYLOAD
    _helper_ok(runner, "checkout", relative + ".pvt")
    assert data.read_text() == _PAYLOAD


def test_own_probe_permission_error_is_not_treated_as_missing(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path, moto_s3_bucket: str
) -> None:
    assert os.geteuid() != 0, "Permission-boundary coverage requires a non-root process"
    locked = pipeline_dir / "locked"
    locked.mkdir()
    data = _helper_tracked_payload(runner, pipeline_dir, "locked/data.pvt")
    sidecar = track.get_pvt_path(data)
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    before = _helper_workspace_bytes(pipeline_dir)
    locked.chmod(0o600)
    try:
        result = runner.invoke(cli.cli, ["push", "locked/data.pvt"])
    finally:
        locked.chmod(0o700)

    assert result.exit_code == 1, result.output
    assert any(
        line.startswith("Error: Permission denied: ") and str(sidecar) in line
        for line in result.stderr.splitlines()
    ), result.output
    assert "Traceback" not in result.output
    assert _helper_workspace_bytes(pipeline_dir) == before


def test_name_boundary_update_selects_valid_import_true_sidecar(
    runner: click.testing.CliRunner,
    pipeline_dir: pathlib.Path,
    git_repo: tuple[pathlib.Path, Callable[[str], str]],
    moto_s3_bucket: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    source, commit = git_repo
    (pipeline_dir / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": f"s3://{moto_s3_bucket}/cache"}})
    )
    _helper_committed_stage(runner, source)
    _helper_ok(runner, "push", "demo/alive")
    commit("source output")
    subprocess.run(
        ["git", "config", "uploadArchive.allowUnreachable", "true"],
        cwd=source,
        check=True,
        capture_output=True,
    )
    workspace = gc_project.internal_workspace(tmp_path_factory.mktemp("long-import"), monkeypatch)
    root = workspace["root"]
    name_max = os.pathconf(root, "PC_NAME_MAX")
    name = "I" * (name_max - len(os.fsencode(".pvt.pvt"))) + ".pvt"
    data = root / name
    # Import's temporary payload name is longer than its destination.
    _helper_ok(runner, "import", str(source), "demo/alive", "--rev", "HEAD", "--out", "imported")
    imported = root / "imported"
    imported_sidecar = track.get_pvt_path(imported)
    import_record = track.read_pvt_file(imported_sidecar)
    assert import_record is not None
    imported.rename(data)
    import_record["path"] = name
    sidecar = track.get_pvt_path(data)
    sidecar.write_text(yaml.safe_dump(import_record))
    imported_sidecar.unlink()
    recorded = sidecar.read_bytes()
    assert data.read_text() == "stage output"

    updated = _helper_ok(runner, "update", "--dry-run", sidecar.name)

    assert "Up to date" in updated.stdout
    assert str(sidecar) in updated.stdout
    assert data.read_text() == "stage output"
    assert sidecar.read_bytes() == recorded


def test_own_probe_below_regular_file_keeps_unknown_target_failure(
    runner: click.testing.CliRunner, pipeline_dir: pathlib.Path
) -> None:
    blocker = pipeline_dir / "blocker"
    blocker.write_text("not a directory")

    result = runner.invoke(cli.cli, ["checkout", "blocker/data.pvt"])

    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    assert "'blocker/data'" in result.output
    assert blocker.read_text() == "not a directory"
