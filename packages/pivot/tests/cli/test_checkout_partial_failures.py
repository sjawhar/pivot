from __future__ import annotations

import asyncio
import errno
import functools
import pathlib
import shlex
import shutil
from typing import TYPE_CHECKING, Any, cast

import pytest

from conftest import isolated_pivot_dir
from pivot import cli, types
from pivot.cli import _checkout_restore
from pivot.cli import update as update_mod
from pivot.storage import cache, disk, ownership, track
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable

    import click.testing


_VARIANTS = """\
from pivot import Pipeline, StageParams, stage


class EmitParams(StageParams):
    value: int = 0


@stage
def emit(params: EmitParams) -> str:
    return str(params.value)


with Pipeline("p") as pipeline:
    for value in range(40):
        with pipeline.variant(f"v{value}"):
            emit(params=EmitParams(value=value))
"""

_MAPPED = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def bad() -> Annotated[dict[str, str], directory]:
    return {"a.txt": "bad source"}


@stage
def healthy() -> Annotated[dict[str, str], directory]:
    return {"b.txt": "healthy source"}


@stage
def cut(value: str) -> str:
    return value


@stage
def later(value: str) -> str:
    return value


@stage
def plain() -> str:
    return "plain output"


with Pipeline("p") as pipeline:
    cut(pipeline.map(bad()))
    later(pipeline.map(healthy()))
    plain()
"""

_MEMBER = """\
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def own() -> Annotated[dict[str, str], directory]:
    return {"member.pvt": "path: payload.txt\\nhash: deadbeef12345678\\nsize: 1\\n"}


@stage
def plain() -> str:
    return "plain output"


with Pipeline("p") as pipeline:
    own()
    plain()
"""


def _helper_ok(runner: click.testing.CliRunner, *args: str) -> click.testing.Result:
    result = runner.invoke(cli.cli, list(args))
    assert result.exit_code == 0, result.output
    return result


def _helper_track(runner: click.testing.CliRunner, path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    _helper_ok(runner, "track", "--", str(path))


def _helper_directory(runner: click.testing.CliRunner, *, member: bool = False) -> pathlib.Path:
    directory = pathlib.Path("data/d")
    directory.mkdir(parents=True)
    (directory / "a.txt").write_text("directory bytes")
    if member:
        (directory / "member.pvt").write_text("scalar stage payload\n")
    _helper_ok(runner, "track", str(directory))
    return directory


def _helper_listing_fault(
    monkeypatch: pytest.MonkeyPatch, record: types.HashInfo, error: Exception | None = None
) -> None:
    original = cache.resolve_cache_object_path
    problem = (
        error
        if error is not None
        else PermissionError(errno.EACCES, "Permission denied", "listing-source")
    )

    def lookup(
        cache_dir: pathlib.Path,
        content_hash: str,
        *,
        notice: bool = True,
        any_bytes: bool = False,
    ) -> pathlib.Path | None:
        if content_hash == record["hash"]:
            raise problem
        return original(cache_dir, content_hash, notice=notice, any_bytes=any_bytes)

    monkeypatch.setattr(cache, "resolve_cache_object_path", lookup)


def _helper_record(path: pathlib.Path) -> types.HashInfo:
    data = track.read_pvt_file(track.get_pvt_path(path))
    assert data is not None
    return track.pvt_to_hash_info(data)


def _helper_plain_missing(runner: click.testing.CliRunner) -> pathlib.Path:
    path = pathlib.Path("other.txt")
    _helper_track(runner, path, "independent tracked bytes")
    path.unlink()
    return path


def _helper_assert_other_restored(other: pathlib.Path, result: click.testing.Result) -> None:
    assert other.is_file(), (result.output, result.exception)
    assert other.read_text() == "independent tracked bytes", result.output


_PULL_HINT = "Run 'pivot pull' to fetch from remote storage."


def _helper_import_report(name: str, sidecar: pathlib.Path) -> str:
    return (
        f"Missing 1 imported file(s) from:\n  {name}\n\n"
        + "Run 'pivot update' on each import's .pvt file. It downloads the version the "
        + "import's recorded ref names now, which may differ from the recorded bytes:\n"
        + f"  pivot update -- {shlex.quote(str(sidecar))}\n"
    )


def _helper_assert_lookup_failure(result: click.testing.Result, target: str) -> None:
    assert result.exit_code == 1, result.output
    assert f"Cannot restore '{target}': Permission denied: listing-source" in result.output
    assert "Missing " not in result.output, result.output
    assert _PULL_HINT not in result.output, result.output


def _helper_mapped_project(
    runner: click.testing.CliRunner, *, include_later: bool = True
) -> dict[pathlib.Path, bytes]:
    pipeline = _MAPPED
    files = {
        pathlib.Path("data/p/bad/a.txt"): b"bad source",
        pathlib.Path("data/p/healthy/b.txt"): b"healthy source",
        pathlib.Path("data/p/plain.txt"): b"plain output",
        pathlib.Path("data/p/cut@a.txt"): b"bad instance",
        pathlib.Path("data/p/later@b.txt"): b"healthy instance",
    }
    producers = ["p/bad", "p/healthy", "p/plain"]
    instances = ["p/cut", "p/later"]
    if not include_later:
        pipeline = pipeline.replace("    later(pipeline.map(healthy()))\n", "")
        del files[pathlib.Path("data/p/healthy/b.txt")]
        del files[pathlib.Path("data/p/later@b.txt")]
        producers.remove("p/healthy")
        instances.remove("p/later")
    pathlib.Path("pipeline.py").write_text(pipeline)
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    _helper_ok(runner, "commit", *producers)
    _helper_ok(runner, "commit", *instances)
    return files


def _helper_member_project(runner: click.testing.CliRunner) -> pathlib.Path:
    pathlib.Path("pipeline.py").write_text(_MEMBER)
    directory = pathlib.Path("data/p/own")
    directory.mkdir(parents=True)
    (directory / "member.pvt").write_text("path: payload.txt\nhash: deadbeef12345678\nsize: 1\n")
    pathlib.Path("data/p/plain.txt").write_text("plain output")
    # A stage owns a sidecar only when a run recorded it. Build that record with the real
    # writer rather than asking commit to claim a user's pre-existing sidecar.
    ownership.record_members(
        pathlib.Path.cwd(),
        pathlib.Path(".pivot"),
        "p/own",
        {directory / "member.pvt": cache.hash_file(directory / "member.pvt")[0]},
    )
    _helper_ok(runner, "commit")
    return directory


def test_stage_member_listing_failure_reports_undecided_sidecar(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C15: membership lookup failure fails the output and its undecided sidecar."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_member_project(runner)
        other = _helper_plain_missing(runner)
        pathlib.Path("data/p/plain.txt").unlink()
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout"])

        _helper_assert_other_restored(other, result)
        assert pathlib.Path("data/p/plain.txt").read_text() == "plain output"
        _helper_assert_lookup_failure(result, "data/p/own")
        assert "Cannot restore 'data/p/own/member.pvt':" in result.output
        assert not (directory / "payload.txt").exists()


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(("status",), id="status"),
        pytest.param(("verify",), id="verify"),
        # Runs `pivot repro`: an external Job runs these ids, never the issue pod
        pytest.param(("repro", "--dry-run"), id="repro"),
    ],
)
@pytest.mark.parametrize("scenario", ["stage-member", "damaged-member", "mapped", "mapped-later"])
def test_other_readers_keep_listing_failure_contract(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
    scenario: str,
) -> None:
    """C20: the checkout-only continuation must not change the shared readers' failures. Where
    the reader predicts `pivot repro`, the run under the same fault is its oracle."""
    with isolated_pivot_dir(runner, tmp_path):
        record = _helper_reader_project(runner, scenario)
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, list(argv))

        expected_code, expected_output = _helper_reader_baseline(runner, scenario, argv[0])
        assert result.exit_code == expected_code, result.output
        assert result.output == expected_output


def _helper_reader_project(runner: click.testing.CliRunner, scenario: str) -> types.HashInfo:
    match scenario:
        case "stage-member":
            return cache.hash_directory(
                _helper_member_project(runner), view=disk.DISK, published=None
            )["record"]
        case "damaged-member":
            directory = _helper_directory(runner)
            damaged = directory / "damaged.pvt"
            damaged.write_text("path: payload.txt\nhash: 123\nsize: 1\n")
            _helper_ok(runner, "track", "--force", str(directory))
            return _helper_record(directory)
        case "mapped" | "mapped-later":
            _helper_mapped_project(runner, include_later=scenario == "mapped-later")
            return cache.hash_directory(pathlib.Path("data/p/bad"), view=disk.DISK, published=None)[
                "record"
            ]
        case _:
            raise AssertionError(scenario)


def _helper_run_failure(runner: click.testing.CliRunner) -> str:
    """The reason `pivot repro`, run under the fault, fails p/cut with: it cannot look up the
    listing p/cut is mapped over."""
    ran = runner.invoke(cli.cli, ["repro", "--jsonl"])
    assert ran.exit_code == 1, ran.output
    failed = helpers.completed_stages(ran.stdout)["p/cut"]
    assert failed["status"] == "failed", failed
    reason = failed["reason"]
    assert isinstance(reason, str), failed
    return reason


def _helper_reader_baseline(
    runner: click.testing.CliRunner, scenario: str, command: str
) -> tuple[int, str]:
    """The exit code and output of reader ``command`` in ``scenario``, after it ran. Status and
    the dry run predict `pivot repro`: each shows a mapped stage the run fails with that run's
    reason, and the dry run refuses a project with no pipeline as the run refuses it."""
    discovered = f"Discovered {pathlib.Path.cwd() / 'pipeline.py'}\n"
    if scenario == "stage-member" or (scenario != "damaged-member" and command == "verify"):
        return 1, discovered + "Error: Permission denied: listing-source\n"
    if scenario != "damaged-member":
        reason = _helper_run_failure(runner)
        skipped = (
            ["p/bad", "p/plain"]
            if scenario == "mapped"
            else ["p/bad", "p/healthy", "p/plain", "p/later@b"]
        )
        if command == "status":
            return 0, (
                discovered
                + f"Pipeline Status\n  {len(skipped)} stages: {len(skipped)} cached, 0 stale\n"
                + "  1 mapped stage not yet expanded\n\n"
                + f"  \u2026 {'p/cut':<20} {reason}\n\n"
                + "Tracked Files\n  No tracked files\n"
            )
        return 0, (
            discovered
            + "Would run:\n"
            + "".join(f"  {stage}: would skip (unchanged)\n" for stage in skipped)
            + f"  p/cut: would fail ({reason})\n"
        )
    if command == "status":
        # `track` named the damaged .pvt in this process (``_helper_reader_project``), and a
        # warning about a .pvt is given once while it is unchanged on disk
        return 0, (
            "Pipeline Status\n  No stages registered\n\nTracked Files\n"
            + "  1 files: 1 clean, 0 modified\n\n"
        )
    if command == "repro":
        ran = runner.invoke(cli.cli, ["repro"])
        return ran.exit_code, ran.output
    return 1, (
        "Error: No pipeline definition found.\n\n"
        + "This command requires a pipeline to be defined in one of:\n  - pipeline.py\n"
    )


def _helper_import(
    runner: click.testing.CliRunner,
    *,
    cached: bool,
    mismatch: bool = False,
    target: str = "imports/model's weights.txt",
) -> pathlib.Path:
    path = pathlib.Path(target)
    _helper_track(runner, path, "imported bytes")
    sidecar = track.get_pvt_path(path)
    data = track.read_pvt_file(sidecar)
    assert data is not None
    data["source"] = track.ImportSource(
        repo="https://example.com/model.git",
        rev="main",
        rev_lock="a" * 40,
        stage="p/train",
        path="data/p/model.txt",
        remote="s3://model-artifacts/cache",
    )
    track.write_pvt_file(sidecar, data)
    if mismatch:
        data["path"] = "different.txt"
        track.write_pvt_file(sidecar, data)
    if not cached:
        found = cache.resolve_cache_object_path(pathlib.Path(".pivot/cache/files"), data["hash"])
        assert found is not None
        found.unlink()
    path.unlink()
    return sidecar


@pytest.mark.parametrize("target", ["-model's weights.txt", "regular model's weights.txt"])
def test_missing_import_hint_is_accepted_by_update_parser(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, target: str
) -> None:
    """C4/C18: the emitted command treats even a leading-dash sidecar as a path."""
    with isolated_pivot_dir(runner, tmp_path):
        sidecar = _helper_import(runner, cached=False, target=target)

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        commands = [
            shlex.split(line.strip())
            for line in result.output.splitlines()
            if line.startswith("  pivot update ")
        ]
        assert len(commands) == 1, result.output
        command = commands[0]
        with update_mod.update.make_context("update", command[2:]) as context:
            assert context.params["targets"] == (str(sidecar),)


def _helper_tracked_control_directory(
    runner: click.testing.CliRunner, target: pathlib.Path
) -> types.HashInfo:
    """Track a payload directory with the real writer, then move its sidecar and listing so
    they record the directory ``target``: the project's ``.git`` or ``.pivot``, or one inside it."""
    payload = pathlib.Path("payload")
    payload.mkdir()
    (payload / "file.txt").write_text("cached replacement\n")
    _helper_ok(runner, "track", str(payload))
    sidecar = track.get_pvt_path(payload)
    data = track.read_pvt_file(sidecar)
    assert data is not None
    data["path"] = target.name
    track.write_pvt_file(track.get_pvt_path(target), data)
    pathlib.Path(f"{sidecar}.listing").rename(f"{target}.pvt.listing")
    sidecar.unlink()
    shutil.rmtree(payload)
    return track.pvt_to_hash_info(data)


@pytest.mark.parametrize("control", [".git", ".pivot"])
@pytest.mark.parametrize(
    ("flags", "mapped", "inside"),
    [
        pytest.param((), False, "", id="plain"),
        # The workspace lacks <control>/tree, so selecting a mapped checkout's restorable tracked
        # files looks its listing up before any preflight
        pytest.param((), True, "tree", id="plain-mapped-selection"),
        pytest.param(("--force",), False, "", id="force"),
        pytest.param(("--force",), False, "tree", id="force-inside"),
        pytest.param(("--only-missing",), False, "", id="only-missing"),
    ],
)
def test_control_path_refusal_covers_a_target_whose_listing_lookup_failed(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    control: str,
    flags: tuple[str, ...],
    mapped: bool,
    inside: str,
) -> None:
    """A control-path refusal stops the whole command before any restore, also when the refused
    target's listing lookup failed: a lookup failure never takes a target out of that check."""
    with isolated_pivot_dir(runner, tmp_path):
        if mapped:
            _helper_mapped_project(runner, include_later=False)
        marker = pathlib.Path(control, "keep.txt")
        marker.write_text("metadata must survive\n")
        target = pathlib.Path(control, inside)
        record = _helper_tracked_control_directory(runner, target)
        other = _helper_plain_missing(runner)
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags])

        assert result.exit_code == 1, result.output
        assert f"'{target}' overlaps control path '{control}'" in result.output, result.output
        assert "Refusing" in result.output, result.output
        assert "Restored" not in result.output, result.output
        assert not other.exists(), result.output
        assert marker.read_text() == "metadata must survive\n", result.output
        assert not (target / "file.txt").exists(), result.output


def test_differing_tracked_directory_finishes_both_groups(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C1: stage restores start only once the differing tracked group has finished."""
    with isolated_pivot_dir(runner, tmp_path):
        outputs = _helper_variant_outputs(runner)
        directory = _helper_directory(runner)
        other = _helper_plain_missing(runner)
        (directory / "a.txt").unlink()
        (directory / "a.txt").write_text("local changes")
        for path in outputs:
            path.unlink()
        original = _checkout_restore._checkout_files_async
        finished = asyncio.Event()

        @functools.wraps(original)
        async def ordered(*args: Any, **kwargs: Any) -> list[_checkout_restore.RestoreOutcome]:  # noqa: ANN401 - forwards the wrapped call's arguments unchanged
            files = args[0]
            assert isinstance(files, dict)
            # Only the stage-output group waits, so a misidentified group cannot deadlock.
            if any("emit@" in key for key in cast("dict[str, object]", files)):
                await finished.wait()
                return await original(*args, **kwargs)
            try:
                return await original(*args, **kwargs)
            finally:
                finished.set()

        monkeypatch.setattr(_checkout_restore, "_checkout_files_async", ordered)
        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        _helper_assert_other_restored(other, result)
        assert {path: path.read_text() for path in outputs} == outputs
        assert "Restored 41 file(s)" in result.output
        assert "'d' already exists with different content" in result.output
        assert (directory / "a.txt").read_text() == "local changes"


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
@pytest.mark.parametrize("present", [False, True], ids=["absent", "present-member"])
def test_listing_lookup_failure_does_not_stop_other_targets(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    present: bool,
) -> None:
    """C8-C10: restore, selection and force ownership all attribute lookup errors."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_directory(runner, member=True)
        other = _helper_plain_missing(runner)
        record = _helper_record(directory)
        if present:
            (directory / "a.txt").unlink()
        else:
            shutil.rmtree(directory)
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags])

        _helper_assert_other_restored(other, result)
        _helper_assert_lookup_failure(result, "data/d")
        assert not (directory / "a.txt").exists(), result.output


@pytest.mark.parametrize(
    ("mismatch", "restored_name"),
    [
        pytest.param(False, "model's weights.txt", id="own-name"),
        pytest.param(True, "different.txt", id="different-path"),
    ],
)
def test_missing_import_names_sidecar_and_current_ref(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, mismatch: bool, restored_name: str
) -> None:
    """C4/C17/C18: update resolves the recorded ref again, not the recorded bytes, and reads
    the sidecar whatever target its path: names."""
    with isolated_pivot_dir(runner, tmp_path):
        sidecar = _helper_import(runner, cached=False, mismatch=mismatch)

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        assert result.output.endswith(_helper_import_report(restored_name, sidecar)), result.output
        assert _PULL_HINT not in result.output
        assert not pathlib.Path("imports", restored_name).exists()


def test_mixed_missing_import_and_plain_have_separate_hints(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """C6: imports never appear in the pull-only list."""
    with isolated_pivot_dir(runner, tmp_path):
        sidecar = _helper_import(runner, cached=False)
        _helper_track(runner, pathlib.Path("plain.txt"), "plain")
        plain = _helper_record(pathlib.Path("plain.txt"))
        found = cache.resolve_cache_object_path(pathlib.Path(".pivot/cache/files"), plain["hash"])
        assert found is not None
        found.unlink()
        pathlib.Path("plain.txt").unlink()

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        assert result.output == (
            f"Missing 1 file(s) from:\n  plain.txt\n\n{_PULL_HINT}\n\n"
            + _helper_import_report("model's weights.txt", sidecar)
        )


def test_cached_import_restores_without_missing_hint(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """C7: import provenance does not turn a successful restore into a missing import."""
    with isolated_pivot_dir(runner, tmp_path):
        sidecar = _helper_import(runner, cached=True)

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, result.output
        assert track.get_data_path(sidecar).read_text() == "imported bytes"
        assert result.output == "Restored 1 file(s)\n"


def test_listing_failure_during_restorable_selection_keeps_stage_outputs(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C14: computing mapped producers' restorable inputs must not abandon checkout."""
    with isolated_pivot_dir(runner, tmp_path):
        files = _helper_mapped_project(runner)
        directory = _helper_directory(runner)
        other = _helper_plain_missing(runner)
        record = _helper_record(directory)
        shutil.rmtree(directory)
        for path in files:
            if path.is_file() and path.parent.name not in {"bad", "healthy"}:
                path.unlink()
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout"])

        _helper_assert_other_restored(other, result)
        assert {path: path.read_bytes() for path in files} == files
        _helper_assert_lookup_failure(result, "data/d")


def test_unreadable_member_listing_fails_directory_and_sidecar_only(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C16: damaged sidecars with undecided tracked membership are failures, not user data."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_directory(runner)
        damaged = directory / "damaged.pvt"
        damaged.write_text("path: payload.txt\nhash: 123\nsize: 1\n")
        _helper_ok(runner, "track", "--force", str(directory))
        other = _helper_plain_missing(runner)
        _helper_listing_fault(monkeypatch, _helper_record(directory))

        result = runner.invoke(cli.cli, ["checkout"])

        _helper_assert_other_restored(other, result)
        _helper_assert_lookup_failure(result, "data/d")
        assert "Cannot restore 'data/d/damaged.pvt':" in result.output
        assert damaged.read_text() == "path: payload.txt\nhash: 123\nsize: 1\n"


@pytest.mark.parametrize(
    ("remove_producer", "template_report"),
    [
        pytest.param(
            False,
            "Stage 'p/cut' not restored: the listing of 'p/bad' cannot be looked up: "
            + "Permission denied: listing-source",
            id="present",
        ),
        pytest.param(
            True,
            "Failed to get explanation for p/bad: Permission denied: listing-source",
            id="absent",
        ),
    ],
)
def test_failed_mapped_source_keeps_later_healthy_instances(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    remove_producer: bool,
    template_report: str,
) -> None:
    """C19/C19b/C19c: a failed source cannot stop later mapped templates."""
    with isolated_pivot_dir(runner, tmp_path):
        files = _helper_mapped_project(runner)
        other = _helper_plain_missing(runner)
        record = cache.hash_directory(pathlib.Path("data/p/bad"), view=disk.DISK, published=None)[
            "record"
        ]
        if remove_producer:
            shutil.rmtree("data/p/bad")
        for path in ("data/p/cut@a.txt", "data/p/later@b.txt", "data/p/plain.txt"):
            pathlib.Path(path).unlink()
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout"])

        _helper_assert_other_restored(other, result)
        later = pathlib.Path("data/p/later@b.txt")
        assert later.read_bytes() == files[later], result.output
        assert pathlib.Path("data/p/plain.txt").read_bytes() == b"plain output"
        _helper_assert_lookup_failure(result, "data/p/bad")
        assert template_report in result.output
        assert not pathlib.Path("data/p/cut@a.txt").exists()


def test_unexpected_restore_type_error_is_not_a_missing_target(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C12: only listing OSErrors become expected per-target failures."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_directory(runner)
        record = _helper_record(directory)
        shutil.rmtree(directory)
        _helper_listing_fault(monkeypatch, record, TypeError("broken listing lookup"))

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        assert "Unexpected TypeError: broken listing lookup" in result.output
        assert "Missing " not in result.output
        assert _PULL_HINT not in result.output


def _helper_variant_outputs(runner: click.testing.CliRunner) -> dict[pathlib.Path, str]:
    pathlib.Path("pipeline.py").write_text(_VARIANTS)
    outputs = {pathlib.Path(f"data/p/emit@v{value}.txt"): str(value) for value in range(40)}
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    _helper_ok(runner, "commit")
    return outputs


def test_differing_stage_output_finishes_the_rest(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """C2: a differing stage output keeps its refusal; every other target still restores."""
    with isolated_pivot_dir(runner, tmp_path):
        outputs = _helper_variant_outputs(runner)
        other = _helper_plain_missing(runner)
        differing = pathlib.Path("data/p/emit@v0.txt")
        differing.unlink()  # commit leaves a read-only link to the cache object
        differing.write_text("local edit")
        for path in outputs:
            if path != differing:
                path.unlink()

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        _helper_assert_other_restored(other, result)
        assert {path: path.read_text() for path in outputs if path != differing} == {
            path: content for path, content in outputs.items() if path != differing
        }
        assert differing.read_text() == "local edit"
        assert result.output == (
            f"Discovered {pathlib.Path.cwd() / 'pipeline.py'}\n"
            + "Restored 40 file(s)\n"
            + "Error: 'emit@v0.txt' already exists with different content. "
            + "Use --force to overwrite or --only-missing to skip existing files.\n"
        )


def test_all_restorable_targets_restore_exactly(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """C3: with every object cached, checkout restores the recorded bytes and exits 0."""
    with isolated_pivot_dir(runner, tmp_path):
        outputs = _helper_variant_outputs(runner)
        directory = _helper_directory(runner)
        other = _helper_plain_missing(runner)
        shutil.rmtree(directory)
        for path in outputs:
            path.unlink()

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, result.output
        assert result.output == (
            f"Discovered {pathlib.Path.cwd() / 'pipeline.py'}\nRestored 42 file(s)\n"
        )
        assert {path: path.read_text() for path in outputs} == outputs
        assert (directory / "a.txt").read_text() == "directory bytes"
        assert other.read_text() == "independent tracked bytes"


def _helper_drop_listing(directory: pathlib.Path) -> None:
    record = _helper_record(directory)
    found = cache.resolve_cache_object_path(pathlib.Path(".pivot/cache/files"), record["hash"])
    assert found is not None
    found.unlink()
    pathlib.Path(f"{directory}.pvt.listing").unlink()


def _helper_corrupt_listing(directory: pathlib.Path) -> None:
    sidecar = track.get_pvt_path(directory)
    sidecar.write_text(sidecar.read_text().replace("nfiles: 1", "nfiles: 2"))


@pytest.mark.parametrize(
    ("damage", "warned", "missing"),
    [
        pytest.param(_helper_drop_listing, False, 1, id="missing"),
        pytest.param(_helper_corrupt_listing, True, 2, id="corrupt"),
    ],
)
def test_missing_or_corrupt_listing_stays_a_missing_target(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    damage: Callable[[pathlib.Path], None],
    warned: bool,
    missing: int,
) -> None:
    """C11: only a lookup OSError is a failure; an unavailable listing stays missing data."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_directory(runner)
        other = _helper_plain_missing(runner)
        shutil.rmtree(directory)
        damage(directory)

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 1, result.output
        _helper_assert_other_restored(other, result)
        assert ("Cannot restore " in result.output) is warned, result.output
        assert result.output.endswith(
            f"Restored 1 file(s)\n\nMissing {missing} file(s) from:\n  d\n\n{_PULL_HINT}\n"
        ), result.output
        assert "Error:" not in result.output


def test_zero_targets_keeps_empty_success(
    runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """C13: nothing to restore prints only discovery and exits 0."""
    with isolated_pivot_dir(runner, tmp_path):
        pathlib.Path("pipeline.py").write_text(
            "from pivot.compose import Pipeline\n\nwith Pipeline('test') as pipeline:\n    pass\n"
        )

        result = runner.invoke(cli.cli, ["checkout"])

        assert result.exit_code == 0, result.output
        assert result.output == f"Discovered {pathlib.Path.cwd() / 'pipeline.py'}\n"


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
def test_selected_mapped_listing_failure_finishes_healthy_selected_targets(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    """A failed selected mapped source cannot prevent the other selected restores."""
    with isolated_pivot_dir(runner, tmp_path):
        files = _helper_mapped_project(runner)
        other = _helper_plain_missing(runner)
        directory = pathlib.Path("data/p/bad")
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        cut = pathlib.Path("data/p/cut@a.txt")
        later = pathlib.Path("data/p/later@b.txt")
        plain = pathlib.Path("data/p/plain.txt")
        for path in (cut, later, plain):
            path.unlink()
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(
            cli.cli, ["checkout", *flags, "p/cut", "p/later", "p/plain", str(other)]
        )

        _helper_assert_other_restored(other, result)
        assert later.read_bytes() == files[later], result.output
        assert plain.read_bytes() == files[plain], result.output
        assert (directory / "a.txt").read_bytes() == files[directory / "a.txt"]
        assert not cut.exists(), result.output
        _helper_assert_lookup_failure(result, "data/p/bad")
        assert "p/cut" in result.output
        assert (
            "Stage 'p/cut' not restored: the listing of 'p/bad' cannot be looked up: "
            + "Permission denied: listing-source"
        ) in result.output.splitlines(), result.output
        assert "Restored 3 file(s)" in result.output


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
def test_unselected_member_listing_failure_does_not_fail_selected_restore(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    """An unrelated output's listing failure is not a failed selected target."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_member_project(runner)
        member = directory / "member.pvt"
        member_bytes = member.read_bytes()
        other = _helper_plain_missing(runner)
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags, str(other)])

        _helper_assert_other_restored(other, result)
        assert result.exit_code == 0, result.output
        assert member.read_bytes() == member_bytes
        assert not (directory / "payload.txt").exists()
        assert "Restored 1 file(s)" in result.output


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
def test_only_failed_mapped_target_does_not_restore_unselected_targets(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    """C21b: an empty healthy selection must not become an untargeted restore."""
    with isolated_pivot_dir(runner, tmp_path):
        files = _helper_mapped_project(runner)
        other = _helper_plain_missing(runner)
        directory = pathlib.Path("data/p/bad")
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        cut = pathlib.Path("data/p/cut@a.txt")
        later = pathlib.Path("data/p/later@b.txt")
        plain = pathlib.Path("data/p/plain.txt")
        for path in (cut, later, plain):
            path.unlink()
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags, "p/cut"])

        _helper_assert_lookup_failure(result, "data/p/bad")
        assert "Stage 'p/cut' not restored:" in result.output, result.output
        for path in (cut, later, plain, other):
            assert not path.exists(), (path, result.output)
        for path in (directory / "a.txt", pathlib.Path("data/p/healthy/b.txt")):
            assert path.read_bytes() == files[path], result.output


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
def test_unselected_mapped_listing_failure_does_not_fail_selected_restores(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    """C22: an unselected mapped source failure must not fail healthy selected restores."""
    with isolated_pivot_dir(runner, tmp_path):
        files = _helper_mapped_project(runner)
        other = _helper_plain_missing(runner)
        directory = pathlib.Path("data/p/bad")
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        cut = pathlib.Path("data/p/cut@a.txt")
        later = pathlib.Path("data/p/later@b.txt")
        plain = pathlib.Path("data/p/plain.txt")
        for path in (cut, later, plain):
            path.unlink()
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags, "p/later", "p/plain", str(other)])

        _helper_assert_other_restored(other, result)
        assert later.read_bytes() == files[later], result.output
        assert plain.read_bytes() == files[plain], result.output
        assert result.exit_code == 0, result.output
        assert "Cannot restore" not in result.output, result.output
        assert "not restored" not in result.output, result.output
        assert not cut.exists(), result.output
        assert (directory / "a.txt").read_bytes() == files[directory / "a.txt"]
        assert "Restored 3 file(s)" in result.output, result.output


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
def test_selected_undecided_sidecar_listing_failure_finishes_healthy_target(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    """C23: a selected undecided sidecar fails without refusing a healthy selected file."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_member_project(runner)
        member = directory / "member.pvt"
        member_bytes = member.read_bytes()
        other = _helper_plain_missing(runner)
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags, str(member), str(other)])

        _helper_assert_other_restored(other, result)
        _helper_assert_lookup_failure(result, str(member))
        assert "is not a tracked file or stage output" not in result.output, result.output
        assert "Restored 1 file(s)" in result.output, result.output
        assert member.read_bytes() == member_bytes
        assert not (directory / "payload.txt").exists()


@pytest.mark.parametrize("flags", [(), ("--force",), ("--only-missing",)])
def test_unselected_member_listing_failure_keeps_selected_stage_restore_quiet(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    """C22: an unrelated member lookup failure must not report failed selected restores."""
    with isolated_pivot_dir(runner, tmp_path):
        directory = _helper_member_project(runner)
        member = directory / "member.pvt"
        member_bytes = member.read_bytes()
        other = _helper_plain_missing(runner)
        plain = pathlib.Path("data/p/plain.txt")
        plain.unlink()
        record = cache.hash_directory(directory, view=disk.DISK, published=None)["record"]
        _helper_listing_fault(monkeypatch, record)

        result = runner.invoke(cli.cli, ["checkout", *flags, "p/plain", str(other)])

        _helper_assert_other_restored(other, result)
        assert plain.read_bytes() == b"plain output", result.output
        assert result.exit_code == 0, result.output
        assert "Cannot restore" not in result.output, result.output
        assert "not restored" not in result.output, result.output
        assert "Restored 2 file(s)" in result.output, result.output
        assert member.read_bytes() == member_bytes
        assert not (directory / "payload.txt").exists()
