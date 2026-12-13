from __future__ import annotations

import functools
import json
import logging
import os
import pwd
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Never, cast

import boto3
import click.testing
import pytest
import xxhash
import yaml
from moto import server as moto_server

from pivot import cli, config, discovery, exceptions, project, status, types
from pivot.config import io as config_io
from pivot.executor import core as executor_core
from pivot.storage import cache, lock, state, track
from tests import conftest

if TYPE_CHECKING:
    import contextlib
    import pathlib
    from collections.abc import Iterator

_PIPELINE = """\
import pathlib
from pivot import Pipeline, stage

@stage
def tree() -> pathlib.Path:
    return pathlib.Path("unused")

@stage
def use(raw: str) -> str:
    return raw.upper()

with Pipeline("p") as pipeline:
    tree()
    use(pipeline.input("input.txt", path="INPUT_PATH", t=str))
"""
_PATHS = ["sub/.pivot/input.txt", "child/.git/input.txt", "data/p/tree.dat/input.txt"]
_REAL_TIME_NS = time.time_ns


@pytest.fixture
def root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    (tmp_path / ".pivot").mkdir()
    (tmp_path / ".git").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    config_io.clear_config_cache()
    yield tmp_path
    config_io.clear_config_cache()


@pytest.fixture
def runner() -> click.testing.CliRunner:
    return click.testing.CliRunner()


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[object, str]]:
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = moto_server.ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://{host}:{port}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    client = boto3.client("s3")
    client.create_bucket(Bucket="discovery-contract")  # pyright: ignore[reportAttributeAccessIssue] - boto3's dynamic client
    try:
        yield client, "s3://discovery-contract/cache"
    finally:
        server.stop()


def _helper_ok(runner: click.testing.CliRunner, *args: str) -> str:
    result = runner.invoke(cli.cli, list(args))
    assert result.exit_code == 0, result.output
    return result.stdout


def _helper_write(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _helper_pipeline(root: pathlib.Path, relpath: str, *, consumes: bool = False) -> None:
    source = _PIPELINE
    if consumes:
        source = source.replace("    tree()\n", "")
    else:
        source = source.replace(
            '    use(pipeline.input("input.txt", path="INPUT_PATH", t=str))\n', ""
        )
    (root / "pipeline.py").write_text(source.replace("INPUT_PATH", relpath))


def _helper_track(
    root: pathlib.Path, relpath: str, runner: click.testing.CliRunner
) -> pathlib.Path:
    data = root / relpath
    _helper_write(data, "original")
    _helper_ok(runner, "track", relpath)
    return data


def _helper_lock(root: pathlib.Path, relpath: str) -> tuple[str, str]:
    pipeline = discovery.discover_pipeline()
    assert pipeline is not None
    data_hash, _ = cache.hash_file(root / relpath)
    output = root / "data/p/use.txt"
    _helper_write(output, "ORIGINAL")
    output_hash = cache.save_to_cache(
        output, config.get_cache_dir() / "files", checkout_mode=config.CheckoutMode.COPY
    )
    lock.StageLock("p/use", lock.get_stages_dir(config.get_state_dir())).write(
        types.LockData(
            code_manifest=pipeline.ensure_fingerprint("p/use"),
            params={},
            dep_hashes={types.ArtifactIdentity("input.txt", None): types.FileHash(hash=data_hash)},
            output_hashes={types.ArtifactIdentity("p/use", None): output_hash},
        )
    )
    return data_hash, output_hash["hash"]


@pytest.mark.parametrize("relpath", _PATHS)
@pytest.mark.parametrize("prior_pipeline", [None, "other", "p"])
def test_accepted_sidecar_stays_visible_and_restorable(
    root: pathlib.Path,
    runner: click.testing.CliRunner,
    relpath: str,
    prior_pipeline: str | None,
) -> None:
    if prior_pipeline is not None:
        (root / "pipeline.py").write_text(
            f'from pivot import Pipeline\npipeline = Pipeline("{prior_pipeline}")\n'
        )
    data = _helper_track(root, relpath, runner)
    _helper_pipeline(root, relpath)
    data.unlink()

    for flags in ([], ["--all"]):
        result = json.loads(_helper_ok(runner, "status", "--json", *flags))
        assert result["tracked_files"] == [{"path": relpath, "status": "missing", "size": 8}]
    progress = list[tuple[int, int]]()
    tracked = status.get_tracked_files_status(
        root, lambda done, total: progress.append((done, total))
    )
    assert tracked[0]["path"] == relpath
    assert progress == [(1, 1)]
    with pytest.raises(exceptions.TrackedFileMissingError):
        executor_core.verify_tracked_files(root)
    executor_core.restore_missing_tracked_files(root)
    assert data.read_text() == "original"
    data.unlink()
    executor_core.verify_tracked_files(root, True)
    assert data.read_text() == "original"
    data.unlink()
    _helper_ok(runner, "checkout", "--all")
    assert data.read_text() == "original"
    data.unlink()
    shutil.rmtree(config.get_cache_dir())
    executor_core.restore_missing_tracked_files(root)
    assert not data.exists()
    with pytest.raises(exceptions.TrackedFileMissingError):
        executor_core.verify_tracked_files(root, True)


@pytest.mark.parametrize("relpath", _PATHS[:2])
def test_repeated_track_keeps_the_original_sidecar_without_force(
    root: pathlib.Path, runner: click.testing.CliRunner, relpath: str
) -> None:
    _helper_pipeline(root, relpath)
    data = _helper_track(root, relpath, runner)
    sidecar = track.get_pvt_path(data)
    before = sidecar.read_bytes()
    data.write_text("changed data")

    again = runner.invoke(cli.cli, ["track", relpath])

    assert again.exit_code == 1, again.output
    assert "already tracked" in again.output
    assert sidecar.read_bytes() == before


@pytest.mark.parametrize("relpath", _PATHS)
def test_fetch_selects_a_tracked_dependency_and_pull_all_restores_it(
    root: pathlib.Path,
    runner: click.testing.CliRunner,
    bucket: tuple[object, str],
    relpath: str,
) -> None:
    client, url = bucket
    data = _helper_track(root, relpath, runner)
    _helper_pipeline(root, relpath, consumes=True)
    (root / ".pivot/config.yaml").write_text(yaml.safe_dump({"remotes": {"origin": url}}))
    config_io.clear_config_cache()
    input_hash, output_hash = _helper_lock(root, relpath)
    for file_hash, content in ((input_hash, b"original"), (output_hash, b"ORIGINAL")):
        client.put_object(  # pyright: ignore[reportAttributeAccessIssue] - boto3's dynamic client
            Bucket="discovery-contract",
            Key=f"cache/files/{file_hash[:2]}/{file_hash[2:]}",
            Body=content,
        )
    shutil.rmtree(config.get_cache_dir())
    data.unlink()
    (root / "data/p/use.txt").unlink()

    fetched = _helper_ok(runner, "fetch", "p/use")
    assert "2 transferred" in fetched
    assert not data.exists(), "fetch must not restore workspace files"
    _helper_ok(runner, "pull", "--all")
    assert data.read_text() == "original"
    assert (root / "data/p/use.txt").read_text() == "ORIGINAL"


@pytest.mark.parametrize("relpath", _PATHS)
def test_verify_rejects_a_changed_sidecar_for_a_missing_dependency(
    root: pathlib.Path,
    runner: click.testing.CliRunner,
    bucket: tuple[object, str],
    relpath: str,
) -> None:
    _, url = bucket
    data = _helper_track(root, relpath, runner)
    _helper_pipeline(root, relpath, consumes=True)
    (root / ".pivot/config.yaml").write_text(yaml.safe_dump({"remotes": {"origin": url}}))
    config_io.clear_config_cache()
    _helper_lock(root, relpath)
    initial = runner.invoke(cli.cli, ["verify", "p/use", "--allow-missing", "--json"])
    assert initial.exit_code == 0, initial.output
    assert json.loads(initial.stdout)["passed"] is True
    sidecar = track.get_pvt_path(data)
    record = track.read_pvt_file(sidecar)
    assert record is not None
    record["hash"] = "1111111111111111"
    track.write_pvt_file(sidecar, record)
    data.unlink()

    result = runner.invoke(cli.cli, ["verify", "p/use", "--allow-missing", "--json"])

    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    assert report["passed"] is False
    assert report["stages"][0]["status"] == "failed"
    assert "Input dependencies changed" in report["stages"][0]["reason"]


@pytest.mark.parametrize("relpath", _PATHS)
def test_import_check_and_untargeted_update_find_accepted_sidecars(
    root: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
    runner: click.testing.CliRunner,
    bucket: tuple[object, str],
    relpath: str,
) -> None:
    client, url = bucket
    source = tmp_path_factory.mktemp("source")
    conftest.init_git_repo(source)
    subprocess.run(["git", "checkout", "-b", "main"], cwd=source, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "uploadArchive.allowUnreachable", "true"],
        cwd=source,
        check=True,
        capture_output=True,
    )
    _helper_write(source / ".pivot/config.yaml", yaml.safe_dump({"remotes": {"origin": url}}))
    _helper_pipeline(root, relpath)
    for content in (b"first", b"second"):
        file_hash = xxhash.xxh64(content).hexdigest()
        client.put_object(  # pyright: ignore[reportAttributeAccessIssue] - boto3's dynamic client
            Bucket="discovery-contract",
            Key=f"cache/files/{file_hash[:2]}/{file_hash[2:]}",
            Body=content,
        )
        lock.StageLock("source/produce", lock.get_stages_dir(source / ".pivot")).write(
            types.LockData(
                code_manifest={},
                params={},
                dep_hashes={},
                output_hashes={
                    types.ArtifactIdentity("source/produce", None): types.FileHash(hash=file_hash)
                },
            )
        )
        subprocess.run(["git", "add", "."], cwd=source, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", content.decode()], cwd=source, check=True, capture_output=True
        )
        if content == b"first":
            _helper_ok(runner, "import", str(source), "source/produce", "--out", relpath)
            assert (root / relpath).read_bytes() == b"first"
    assert str(root / relpath) in track.discover_import_pvt_files(root)
    imports = status.get_import_status(root)
    assert len(imports) == 1
    assert imports[0].path == relpath
    checked = _helper_ok(runner, "status", "--check-imports")
    assert relpath in checked and "update available" in checked

    updated = _helper_ok(runner, "update")

    assert relpath in updated
    assert (root / relpath).read_bytes() == b"second"


@pytest.fixture
def memo_root(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    device = root.stat().st_dev
    mounts = root.parent / f"{root.name}-mountinfo"
    mounts.write_text(f"91 1 {os.major(device)}:{os.minor(device)} / / rw - ext4 /dev/sdz1 rw\n")
    monkeypatch.setattr(track, "_MOUNTINFO", mounts)
    monkeypatch.setattr(time, "time_ns", lambda: _REAL_TIME_NS() + 10_000_000_000)
    with state.StateDB(config.get_state_dir()):
        pass
    return root


def test_memoized_absence_does_not_hide_a_new_or_renamed_sidecar(
    memo_root: pathlib.Path, runner: click.testing.CliRunner
) -> None:
    executor_core.verify_tracked_files(memo_root)
    assert track.discover_pvt_files(memo_root) == {}
    data = _helper_track(memo_root, "sub/.pivot/input.txt", runner)
    executor_core.verify_tracked_files(memo_root)
    assert str(data) in track.discover_pvt_files(memo_root)
    renamed = data.with_name("renamed.txt")
    data.rename(renamed)
    track.get_pvt_path(data).unlink()
    track.write_pvt_file(
        track.get_pvt_path(renamed), track.PvtData(path="renamed.txt", hash="a" * 16, size=8)
    )
    found = status.get_tracked_files_status(memo_root)
    assert [(item["path"], item["status"]) for item in found] == [
        ("sub/.pivot/renamed.txt", types.TrackedFileStatus.MODIFIED)
    ]
    track.get_pvt_path(renamed).unlink()
    assert status.get_tracked_files_status(memo_root) == []


def test_warm_memo_rereads_sidecar_contents_and_rejects_missing_data(
    memo_root: pathlib.Path, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _helper_track(memo_root, "sub/.pivot/input.txt", runner)
    executor_core.verify_tracked_files(memo_root)
    executor_core.verify_tracked_files(memo_root)
    memo = config.get_state_dir() / "state.lmdb" / f"pvt-memo-{os.geteuid()}"
    assert memo.is_file()
    assert memo.stat().st_mode & 0o077 == 0
    real_scandir = os.scandir
    listed = list[str]()

    def _scandir(path: str) -> contextlib.AbstractContextManager[Iterator[os.DirEntry[str]]]:
        listed.append(os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _scandir)
    assert status.get_tracked_files_status(memo_root)[0]["status"] == types.TrackedFileStatus.CLEAN
    assert listed == [], "settled unchanged directories should use the merged memo"
    sidecar = track.get_pvt_path(data)
    before = sidecar.parent.stat().st_mtime_ns
    with sidecar.open("r+") as output:
        text = output.read()
        record = track.read_pvt_file(sidecar)
        assert record is not None
        output.seek(0)
        output.write(text.replace(record["hash"], "b" * 16))
        output.truncate()
    assert sidecar.parent.stat().st_mtime_ns == before
    assert (
        status.get_tracked_files_status(memo_root)[0]["status"] == types.TrackedFileStatus.MODIFIED
    )
    data.unlink()
    with pytest.raises(exceptions.TrackedFileMissingError):
        executor_core.verify_tracked_files(memo_root)


@pytest.mark.parametrize("damage", ["partial", "symlink", "loose"])
def test_untrusted_memo_cannot_hide_a_new_sidecar(
    memo_root: pathlib.Path, runner: click.testing.CliRunner, damage: str
) -> None:
    data = _helper_track(memo_root, "child/.git/input.txt", runner)
    executor_core.verify_tracked_files(memo_root)
    memo = config.get_state_dir() / "state.lmdb" / f"pvt-memo-{os.geteuid()}"
    recorded = track._unpack_memo(memo.read_bytes())
    assert recorded is not None
    directory = data.parent.stat()
    stamp = track._STAMP.pack(
        directory.st_dev, directory.st_ino, directory.st_mtime_ns, directory.st_ctime_ns
    )
    recorded["dirs"]["child/.git"] = track._pack_listing(stamp, [], [])
    original = track._pack_memo(recorded["root"], recorded["dirs"])
    memo.write_bytes(original)
    assert status.get_tracked_files_status(memo_root) == []
    if damage == "partial":
        memo.write_bytes(original[:-1])
    elif damage == "symlink":
        target = memo.with_name("other")
        target.write_bytes(original)
        target.chmod(0o600)
        memo.unlink()
        memo.symlink_to(target)
    else:
        memo.chmod(0o644)
    assert [
        (item["path"], item["status"]) for item in status.get_tracked_files_status(memo_root)
    ] == [("child/.git/input.txt", types.TrackedFileStatus.CLEAN)]
    data.unlink()
    with pytest.raises(exceptions.TrackedFileMissingError):
        executor_core.verify_tracked_files(memo_root)


def test_missing_root_and_nested_directory_symlink_do_not_produce_records(
    root: pathlib.Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside")
    track.write_pvt_file(
        outside / "input.txt.pvt", track.PvtData(path="input.txt", hash="a" * 16, size=1)
    )
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "bad.pvt").write_text("not: [valid")
    (root / "directory.pvt").mkdir()

    assert track.discover_pvt_files(root / "missing") == {}
    assert track.discover_pvt_files(root) == {}
    assert status.get_tracked_files_status(root) == []
    assert track.discover_pvt_files(outside) == {
        str(outside / "input.txt"): track.PvtData(path="input.txt", hash="a" * 16, size=1)
    }


_CONFIG_SIDECARS = ("input.txt", "nested/.pivot/input.txt")
_NONMAPPING_CONFIGS = [
    pytest.param("5\n", id="integer"),
    pytest.param("true\n", id="boolean"),
    pytest.param("- 1\n", id="sequence"),
]


def _helper_write_config_sidecars(root: pathlib.Path) -> None:
    for relpath in _CONFIG_SIDECARS:
        data = root / relpath
        _helper_write(data, "original")
        track.write_pvt_file(
            track.get_pvt_path(data), track.PvtData(path="input.txt", hash="a" * 16, size=8)
        )


@pytest.fixture
def config_root(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    monkeypatch.setenv("HOME", str(root / "home"))
    _helper_write_config_sidecars(root)
    return root


def _helper_check_config_independent_consumers(
    root: pathlib.Path, runner: click.testing.CliRunner
) -> None:
    expected = {
        str(root / relpath): track.PvtData(path="input.txt", hash="a" * 16, size=8)
        for relpath in _CONFIG_SIDECARS
    }
    before = {
        path: path.read_bytes()
        for relpath in _CONFIG_SIDECARS
        for path in (root / relpath, track.get_pvt_path(root / relpath))
    }

    assert track.discover_pvt_files(root) == expected
    assert track.discover_pvt_files_and_update_memo(root) == expected
    assert track.discover_import_pvt_files(root) == {}
    assert status.get_import_status(root) == []
    result = runner.invoke(cli.cli, ["update", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("scope", [config.ConfigScope.LOCAL, config.ConfigScope.GLOBAL])
@pytest.mark.parametrize("content", _NONMAPPING_CONFIGS)
def test_discovery_ignores_nonmapping_config(
    config_root: pathlib.Path,
    runner: click.testing.CliRunner,
    scope: config.ConfigScope,
    content: str,
) -> None:
    _helper_write(config.get_config_path(scope), content)

    _helper_check_config_independent_consumers(config_root, runner)


@pytest.mark.parametrize("content", _NONMAPPING_CONFIGS)
def test_discovery_uses_explicit_root_with_invalid_cwd_config(
    config_root: pathlib.Path,
    tmp_path_factory: pytest.TempPathFactory,
    runner: click.testing.CliRunner,
    content: str,
) -> None:
    _helper_write(config_root / ".pivot/config.yaml", content)
    explicit_root = tmp_path_factory.mktemp("explicit-root")
    _helper_write_config_sidecars(explicit_root)

    _helper_check_config_independent_consumers(explicit_root, runner)


@pytest.fixture(
    params=[
        pytest.param((None, 0o600), id="absent-config"),
        pytest.param(("", 0o600), id="empty-config"),
        pytest.param(("{}", 0o600), id="mapping-config"),
        pytest.param(("core:\n  state_dir: custom-state\n", 0o600), id="custom-state"),
        pytest.param(("core: [unclosed\n", 0o600), id="invalid-yaml"),
        pytest.param(("core:\n  state_dir: [not-a-string]\n", 0o600), id="invalid-state-type"),
        pytest.param(('core:\n  state_dir: "state\\0dir"\n', 0o600), id="nul-state-path"),
        pytest.param(("{}", 0o000), id="unreadable-config"),
    ]
)
def configured_root(
    config_root: pathlib.Path, request: pytest.FixtureRequest
) -> Iterator[pathlib.Path]:
    content, mode = cast("tuple[str | None, int]", request.param)
    path = config_root / ".pivot/config.yaml"
    if content is not None:
        path.write_text(content)
        path.chmod(mode)
    try:
        yield config_root
    finally:
        if path.exists():
            path.chmod(0o600)


def test_discovery_config_fallback_controls(
    configured_root: pathlib.Path, runner: click.testing.CliRunner
) -> None:
    _helper_check_config_independent_consumers(configured_root, runner)


@pytest.mark.parametrize("content", _NONMAPPING_CONFIGS)
def test_required_config_error_is_not_suppressed(
    config_root: pathlib.Path, runner: click.testing.CliRunner, content: str
) -> None:
    path = config_root / ".pivot/config.yaml"
    path.write_text(content)
    _helper_check_config_independent_consumers(config_root, runner)
    before = {
        file: file.read_bytes()
        for relpath in _CONFIG_SIDECARS
        for file in (config_root / relpath, track.get_pvt_path(config_root / relpath))
    }

    result = runner.invoke(cli.cli, ["config", "list", "--json"])

    assert result.exit_code == 1, result.output
    assert path.read_text() == content
    assert {file: file.read_bytes() for file in before} == before


def _helper_missing_passwd(_uid: int) -> Never:
    raise KeyError


def test_discovery_survives_missing_home(
    config_root: pathlib.Path,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as patch:
        patch.delenv("HOME", raising=False)
        patch.setattr(pwd, "getpwuid", _helper_missing_passwd)

        _helper_check_config_independent_consumers(config_root, runner)


def _helper_lookup_control_flow(control: type[BaseException], _uid: int) -> Never:
    raise control


@pytest.mark.parametrize(
    "control",
    [
        pytest.param(KeyboardInterrupt, id="keyboard-interrupt"),
        pytest.param(SystemExit, id="system-exit"),
    ],
)
def test_memo_lookup_preserves_control_flow(
    config_root: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    control: type[BaseException],
) -> None:
    with monkeypatch.context() as patch:
        patch.delenv("HOME", raising=False)
        patch.setattr(pwd, "getpwuid", functools.partial(_helper_lookup_control_flow, control))

        for discover in (track.discover_pvt_files, track.discover_pvt_files_and_update_memo):
            with pytest.raises(control):
                discover(config_root)
