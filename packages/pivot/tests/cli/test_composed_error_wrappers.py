from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING, Annotated

import click
import pytest

from pivot import cli, compose, discovery, display, exceptions, expansion
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.cli import remote as remote_cli
from pivot.cli import targets as cli_targets
from pivot.engine import engine as engine_mod
from pivot.engine import types as engine_types
from pivot.executor import commit
from pivot.storage import cache, ownership, restore, store, track
from pivot.types import OnError
from tests.cli import terminal_cases as cases

if TYPE_CHECKING:
    import pathlib

    from pivot.remote.protocol import RemoteStorage


def _helper_shown_error(error: click.ClickException) -> str:
    output = io.StringIO()
    cli._shown(error).show(file=output)
    return output.getvalue()


def _helper_unused_remote() -> RemoteStorage:
    raise AssertionError("an ownership refusal must not open a remote")


def _helper_restore_refusal(root: pathlib.Path, destination: pathlib.Path) -> restore.RestoreResult:
    source = root / "source.txt"
    source.write_text("cached replacement")
    cache_dir = root / ".pivot" / "cache"
    output_hash = cache.save_to_cache(
        source, cache_dir / "files", checkout_mode=cache.CheckoutMode.COPY
    )
    result = restore.restore_file(
        rel_path="source.txt",
        output_hash=output_hash,
        rev="HEAD",
        dest_path=destination,
        cache_dir=cache_dir,
        checkout_modes=[cache.CheckoutMode.COPY],
        force=True,
        target=ownership.ForcedRestore(
            replacement=ownership.destination(destination), restored=output_hash, claims=None
        ),
        remote_factory=_helper_unused_remote,
        state_dir=root / ".pivot",
    )
    assert source.read_text() == "cached replacement"
    assert cache.get_cache_path(cache_dir / "files", output_hash["hash"]).read_text() == (
        "cached replacement"
    )
    return result


@pytest.mark.usefixtures("set_project_root")
def test_pipeline_file_target_keeps_validation_layout_and_original_cause(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pipeline_file = tmp_path / cases.FRAGMENT / "pipeline.py"
    pipeline_file.parent.mkdir()
    source = (
        "from pivot import Pipeline, stage\n\n"
        "@stage\n"
        "def consume(value: str) -> str:\n"
        "    return value\n\n"
        'with Pipeline("p") as pipeline:\n'
        "    consume()\n"
    )
    pipeline_file.write_text(source)

    with pytest.raises(cli_targets.TargetValidationError) as caught:
        cli_targets.resolve_pipeline_file_targets([str(pipeline_file)])

    validation = (
        'Pipeline "p" has 1 validation error(s):\n\n'
        "  consume: missing a required argument: 'value'\n"
    )
    raw = f"Pipeline file '{pipeline_file}' failed to load: Failed to load {pipeline_file}: "
    shown_path = f"{tmp_path}/{cases.VISIBLE_FRAGMENT}/pipeline.py"
    shown = f"Pipeline file '{shown_path}' failed to load: Failed to load {shown_path}: "
    error = caught.value
    cause = error.__cause__
    assert isinstance(cause, discovery.DiscoveryError)
    assert cause is error.__context__
    assert error.__suppress_context__
    original = cause.__cause__
    assert isinstance(original, exceptions.StageDefinitionError)
    assert original is cause.__context__
    assert str(original) == validation
    assert str(cause) == f"Failed to load {pipeline_file}: {validation}"
    assert error.message == raw + validation
    assert _helper_shown_error(error) == "Error: " + shown + validation + "\n"
    assert error.message == raw + validation
    assert pipeline_file.read_text() == source


@pytest.mark.usefixtures("set_project_root")
def test_restore_file_keeps_ownership_refusal_layout_and_user_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / cases.FRAGMENT
    destination.mkdir()
    saved = destination / "saved.txt"
    saved.write_text("user input")
    sidecar = track.get_pvt_path(saved)
    track.write_pvt_file(sidecar, track.PvtData(path="saved.txt", hash="0123456789abcdef", size=10))
    sidecar_bytes = sidecar.read_bytes()

    result = _helper_restore_refusal(tmp_path, destination)

    layout = (
        "Refusing to replace a path that holds user-owned files:\n"
        "  - tracked path '{field}/saved.txt' (sidecar '{field}/saved.txt.pvt') is inside "
        "destination '{field}'\n"
        "Choose another --output path, or move each tracked path and its sidecar first."
    )
    raw = f"Error: {destination} - " + layout.format(field=cases.FRAGMENT)
    shown = f"Error: {tmp_path}/{cases.VISIBLE_FRAGMENT} - " + layout.format(
        field=cases.VISIBLE_FRAGMENT
    )
    assert result == restore.RestoreResult(
        status=restore.RestoreStatus.ERROR, path=str(destination), message=raw
    )
    assert display.terminal_message(result["message"]) == shown
    assert result["message"] == raw
    assert saved.read_text() == "user input"
    assert sidecar.read_bytes() == sidecar_bytes
    assert sorted(path.name for path in destination.iterdir()) == ["saved.txt", "saved.txt.pvt"]


@pytest.mark.usefixtures("set_project_root")
def test_restore_file_keeps_control_path_refusal_layout_and_metadata(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    destination = tmp_path / cases.FRAGMENT
    control = destination / ".git"
    control.mkdir(parents=True)
    sentinel = control / "config"
    sentinel.write_text("keep metadata")

    result = _helper_restore_refusal(tmp_path, destination)

    layout = (
        "Refusing to restore Git or Pivot control paths, even with --force:\n"
        "  - '{field}' overlaps control path '{field}/.git'\n"
        "Choose a data path outside metadata; correct its .pvt sidecar or stage output declaration."
    )
    raw = f"Error: {destination} - " + layout.format(field=cases.FRAGMENT)
    shown = f"Error: {tmp_path}/{cases.VISIBLE_FRAGMENT} - " + layout.format(
        field=cases.VISIBLE_FRAGMENT
    )
    assert result == restore.RestoreResult(
        status=restore.RestoreStatus.ERROR, path=str(destination), message=raw
    )
    assert display.terminal_message(result["message"]) == shown
    assert result["message"] == raw
    assert sentinel.read_text() == "keep metadata"
    assert list(destination.iterdir()) == [control]


@pytest.mark.usefixtures("set_project_root")
async def test_watch_reload_keeps_target_suggestions_layout_and_fallback_order(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    missing = "p/producer_dat\n\x1b"
    pipeline_file = tmp_path / "pipeline.py"
    pipeline_file.write_text(
        f"""from pivot import Pipeline, stage

@stage
def producer_data() -> str:
    raise AssertionError('a refused reload must not execute stages')

@stage
def consume(value: str) -> str:
    raise AssertionError('a refused reload must not execute stages')

with Pipeline("p") as pipeline:
    producer_data()
    value = pipeline.input({missing!r}, t=str, path='missing.txt')
    consume(value)
    consume(value)
"""
    )
    pipeline = discovery.load_pipeline_from_path(pipeline_file, strict=True)
    assert pipeline is not None
    removed = "gone/" + cases.FRAGMENT
    caplog.set_level(logging.INFO, logger="pivot.engine.engine")

    async with engine_mod.Engine(
        pipeline=pipeline,
        all_pipelines=True,
        targets=["p/consume@1", removed, "p/consume"],
        parallel=False,
        on_error=OnError.KEEP_GOING,
    ) as engine:
        started = await engine._reload_and_rerun(
            engine_types.CodeOrConfigChanged(
                type="code_or_config_changed", paths=[str(pipeline_file)], data_paths=[]
            )
        )

    assert not started
    records = [
        record
        for record in caplog.records
        if record.name == "pivot.engine.engine"
        and record.getMessage().startswith("No target of this watch session is left")
    ]
    assert len(records) == 1
    layout = (
        "No target of this watch session is left after the reload ("
        "p/consume@1: Stage 'p/consume@1' depends on input '{missing}' (path missing.txt), "
        "which does not exist\n  Did you mean: 'p/producer_data'?; "
        "{removed}: no longer in the pipeline; "
        "p/consume: Stage 'p/consume' depends on input '{missing}' (path missing.txt), "
        "which does not exist\n  Did you mean: 'p/producer_data'?)"
    )
    raw = layout.format(missing=missing, removed=removed)
    shown = layout.format(
        missing=r"p/producer_dat\x0a\x1b", removed="gone/" + cases.VISIBLE_FRAGMENT
    )
    record = records[0]
    assert record.getMessage() == raw
    assert cli._SafeFormatter("%(message)s").format(record) == shown
    assert record.getMessage() == raw
    assert not (tmp_path / "missing.txt").exists()
    assert not (tmp_path / "data").exists()


def _helper_plan() -> Annotated[dict[str, str], compose.directory]:
    return {"a.txt": "a"}


def _helper_cut(value: str) -> str:
    return value


def _helper_other(value: str) -> str:
    return value


def _helper_ready(value: str) -> str:
    return value


def _helper_mapped_pipeline(root: pathlib.Path) -> compose.Pipeline:
    with compose.Pipeline("p", root=root) as pipeline:
        planned = compose.stage(_helper_plan)()
        compose.stage(_helper_cut)(pipeline.map(planned))
        compose.stage(_helper_other)(pipeline.map(planned))
        compose.stage(_helper_ready)(pipeline.map(planned))
    return pipeline


def _helper_refused_expansion(pipeline: compose.Pipeline) -> expansion.Expansion:
    result = expansion.empty_expansion()
    for template, field in (
        ("p/_helper_cut", cases.FRAGMENT),
        ("p/_helper_other", "other-" + cases.FRAGMENT),
    ):
        source = pipeline.get_template(template)["source"]
        error = exceptions.TrackedFileMissingError([field])
        result["not_expanded"][template] = expansion.refusal_reason(source, error)
        result["refused"].add(template)
    result["expanded"]["p/_helper_ready"] = ["p/_helper_ready@a"]
    result["listed"]["p/_helper_ready"] = ["p/_helper_ready@a"]
    return result


def _helper_expected_expansion_refusal(template: str, field: str) -> str:
    return (
        f"'{template}' is not yet expanded: cannot expand over the files of 'p/_helper_plan': "
        "The following tracked files are missing:\n"
        f"  - {field}\n\n"
        "These files are tracked by Pivot but don't exist on disk."
    )


@pytest.mark.usefixtures("set_project_root")
def test_require_expanded_targets_keeps_nested_refusals_in_target_order(
    tmp_path: pathlib.Path,
) -> None:
    pipeline = _helper_mapped_pipeline(tmp_path)
    result = _helper_refused_expansion(pipeline)
    targets = ("_helper_other", "_helper_cut@a", "_helper_other", "plain")

    with click.Context(cli.cli, obj={}):
        cli_decorators.store_pipeline_in_context(pipeline)
        with pytest.raises(click.ClickException) as caught:
            cli_helpers.require_expanded_targets(targets, result)

    raw = "; ".join(
        (
            _helper_expected_expansion_refusal("p/_helper_other", "other-" + cases.FRAGMENT),
            _helper_expected_expansion_refusal("p/_helper_cut", cases.FRAGMENT),
        )
    )
    shown = "; ".join(
        (
            _helper_expected_expansion_refusal(
                "p/_helper_other", "other-" + cases.VISIBLE_FRAGMENT
            ),
            _helper_expected_expansion_refusal("p/_helper_cut", cases.VISIBLE_FRAGMENT),
        )
    )
    assert caught.value.message == raw
    assert _helper_shown_error(caught.value) == "Error: " + shown + "\n"
    assert caught.value.message == raw


@pytest.mark.usefixtures("set_project_root")
def test_require_expanded_targets_keeps_accepted_targets_and_instance_order(
    tmp_path: pathlib.Path,
) -> None:
    pipeline = _helper_mapped_pipeline(tmp_path)
    result = _helper_refused_expansion(pipeline)
    result["expanded"]["p/_helper_ready"] = ["p/_helper_ready@b", "p/_helper_ready@a"]
    result["listed"]["p/_helper_ready"] = ["p/_helper_ready@b", "p/_helper_ready@a"]
    targets = (cases.FRAGMENT, "_helper_ready", "_helper_ready@b", "plain")

    with click.Context(cli.cli, obj={}):
        cli_decorators.store_pipeline_in_context(pipeline)
        accepted = cli_helpers.require_expanded_targets(targets, result)

    assert accepted == (
        cases.FRAGMENT,
        "p/_helper_ready@b",
        "p/_helper_ready@a",
        "_helper_ready@b",
        "plain",
    )
    assert targets == (cases.FRAGMENT, "_helper_ready", "_helper_ready@b", "plain")


@pytest.mark.usefixtures("set_project_root")
def test_remote_mapped_targets_keep_nested_layout_raw_deduplication_and_missing_instances(
    tmp_path: pathlib.Path,
) -> None:
    pipeline = _helper_mapped_pipeline(tmp_path)
    result = _helper_refused_expansion(pipeline)
    target = "missing/" + cases.FRAGMENT
    instance = "p/_helper_ready@" + cases.FRAGMENT
    literal_target = "missing/" + cases.VISIBLE_FRAGMENT
    literal_instance = "p/_helper_ready@" + cases.VISIBLE_FRAGMENT
    mapped: dict[str, tuple[str, str | None]] = {
        "_helper_other": ("p/_helper_other", None),
        target: ("p/_helper_ready", instance),
        "_helper_cut@a": ("p/_helper_cut", "p/_helper_cut@a"),
        "p/_helper_other@a": ("p/_helper_other", "p/_helper_other@a"),
        literal_target: ("p/_helper_ready", literal_instance),
        "p/_helper_cut": ("p/_helper_cut", None),
        "_helper_ready@a": ("p/_helper_ready", "p/_helper_ready@a"),
    }

    with pytest.raises(click.ClickException) as caught:
        remote_cli._refuse_mapped_targets(mapped, result)

    missing = f"'{target}': mapped stage 'p/_helper_ready' has no instance '{instance}'"
    literal_missing = (
        f"'{literal_target}': mapped stage 'p/_helper_ready' has no instance '{literal_instance}'"
    )
    raw = "; ".join(
        (
            _helper_expected_expansion_refusal("p/_helper_other", "other-" + cases.FRAGMENT),
            missing,
            _helper_expected_expansion_refusal("p/_helper_cut", cases.FRAGMENT),
            literal_missing,
        )
    )
    shown = "; ".join(
        (
            _helper_expected_expansion_refusal(
                "p/_helper_other", "other-" + cases.VISIBLE_FRAGMENT
            ),
            literal_missing,
            _helper_expected_expansion_refusal("p/_helper_cut", cases.VISIBLE_FRAGMENT),
            literal_missing,
        )
    )
    assert missing != literal_missing
    assert display.terminal_message(missing) == literal_missing
    assert caught.value.message == raw
    assert _helper_shown_error(caught.value) == "Error: " + shown + "\n"
    assert caught.value.message == raw
    remote_cli._refuse_mapped_targets(
        {"_helper_ready@a": ("p/_helper_ready", "p/_helper_ready@a")}, result
    )


@pytest.mark.usefixtures("set_project_root")
def test_commit_keeps_ownership_refusal_layout_in_its_log_line(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.chdir(tmp_path)
    with compose.Pipeline("p", root=tmp_path) as pipeline:
        compose.stage(_helper_plan)()
    output = store.WorkspaceStore(tmp_path, "p", {}).resolve_display_path(
        pipeline.get_stage("p/_helper_plan")["outs"][0]
    )
    rel = output.relative_to(tmp_path).as_posix()
    output.mkdir(parents=True)
    (output / "a.txt").write_text("a")
    saved = output / (cases.FRAGMENT + ".txt")
    saved.write_text("user input")
    sidecar = track.get_pvt_path(saved)
    track.write_pvt_file(sidecar, track.PvtData(path=saved.name, hash="0123456789abcdef", size=10))
    sidecar_bytes = sidecar.read_bytes()
    caplog.set_level(logging.ERROR, logger="pivot.executor.commit")

    result = commit.commit_stages(pipeline, ["p/_helper_plan"])

    records = [record for record in caplog.records if record.name == "pivot.executor.commit"]
    assert len(records) == 1
    layout = (
        "Stage 'p/_helper_plan': Refusing to replace a stage output that holds user-owned files:\n"
        "  - tracked path '{rel}/{name}' (sidecar '{rel}/{name}.pvt') is inside output '{rel}' "
        "of stage 'p/_helper_plan'\n"
        "Move each tracked path and its sidecar outside every stage output (for example under "
        "data/raw/), then rerun."
    )
    raw = layout.format(rel=rel, name=cases.FRAGMENT + ".txt")
    shown = layout.format(rel=rel, name=cases.VISIBLE_FRAGMENT + ".txt")
    record = records[0]
    assert result == (list[str](), ["p/_helper_plan"])
    assert record.getMessage() == raw
    assert cli._SafeFormatter("%(message)s").format(record) == shown
    assert record.getMessage() == raw
    assert saved.read_text() == "user input"
    assert sidecar.read_bytes() == sidecar_bytes
