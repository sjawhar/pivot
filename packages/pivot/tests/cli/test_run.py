"""Tests for pivot run CLI command (single-stage executor)."""

from __future__ import annotations

import contextlib
import functools
import json
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import api, cli, compose, executor, hooks
from tests import helpers

if TYPE_CHECKING:
    import pathlib

    import click.testing

# =============================================================================
# Module-level stage functions (required for pickling)
# =============================================================================


@compose.stage
def stage_a() -> str:
    return "a"


@compose.stage
def stage_b(dep: str) -> str:
    return "b"


@compose.stage
def process(input_file: str) -> str:
    return "done"


@compose.stage
def failing() -> str:
    raise RuntimeError("Intentional failure")


@compose.stage
def printer() -> str:
    sys.stdout.write("Processing data...\n")
    sys.stdout.flush()
    return "done"


@compose.stage
def warner() -> str:
    sys.stderr.write("Warning: something happened\n")
    sys.stderr.flush()
    return "done"


@compose.stage
def quiet() -> str:
    sys.stdout.write("This should not appear\n")
    sys.stdout.flush()
    return "done"


@compose.stage
def restored(text: str) -> str:
    return text.upper()


@compose.stage
def revisited(text: str) -> str:
    return text.upper()


@compose.stage
def changed(text: str) -> str:
    return text.upper()


@compose.stage
def downstream(text: str) -> str:
    return f"downstream:{text}"


def _output(pipeline: compose.Pipeline, stage_name: str) -> pathlib.Path:
    return pipeline.root / "data" / "test" / f"{stage_name}.txt"


def _register_a(pipeline: compose.Pipeline) -> None:
    with pipeline:
        stage_a()


def _register_a_b(pipeline: compose.Pipeline) -> None:
    with pipeline:
        stage_b(stage_a())


def _register_process(pipeline: compose.Pipeline) -> None:
    raw_dir = pipeline.root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "input.txt").write_text("data")
    with pipeline:
        process(pipeline.input("input.txt", t=str))


# `pivot run` of these, in this order, decides each stage of `_register_one_stage_per_outcome`
_DECIDED_TARGETS = [
    "test/stage_a",
    "test/restored",
    "test/revisited",
    "test/changed",
    "test/downstream",
]


def _register_one_stage_per_outcome(pipeline: compose.Pipeline) -> None:
    """Register and run five stages, then leave each in the state that decides one outcome when
    `pivot run` names them in `_DECIDED_TARGETS` order: stage_a unchanged (skip), restored's
    output edited by hand (restore), revisited's input back to bytes an earlier run read
    (run_cache), changed's input edited (run), and downstream, which reads changed's output
    (waits on changed)."""
    raw_dir = pipeline.root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ("restored", "revisited", "changed"):
        (raw_dir / f"{name}.txt").write_text(name)
    with pipeline:
        stage_a()
        restored(pipeline.input("restored.txt", t=str))
        revisited(pipeline.input("revisited.txt", t=str))
        downstream(changed(pipeline.input("changed.txt", t=str)))
    assert {r["status"] for r in executor.run(pipeline=pipeline).values()} == {"ran"}
    (raw_dir / "revisited.txt").write_text("revisited again")
    again = executor.run(stages=["test/revisited"], single_stage=True, pipeline=pipeline)
    assert again["test/revisited"]["status"] == "ran", again
    (raw_dir / "revisited.txt").write_text("revisited")
    edited = _output(pipeline, "restored")
    edited.unlink()  # the output links to a read-only cache object
    edited.write_text("EDITED")
    (raw_dir / "changed.txt").write_text("changed again")


def _run_as_predicted(
    runner: click.testing.CliRunner,
    pipeline: compose.Pipeline,
    predicted: dict[str, tuple[str, str | None]],
) -> None:
    """Check that the prediction ran nothing, then run `_DECIDED_TARGETS` with `pivot run
    --json`, and check that each stage whose ``predicted`` outcome is not `waits` completes with
    that outcome and run key, and that the same `pivot run` again skips it with that key."""
    assert _output(pipeline, "restored").read_text() == "EDITED", "the prediction restored"
    assert _output(pipeline, "changed").read_text() == "CHANGED", "the prediction ran a stage"
    ran = runner.invoke(cli.cli, ["run", "--json", *_DECIDED_TARGETS])
    assert ran.exit_code == 0, ran.output
    decided = {name: seen for name, seen in predicted.items() if seen[0] != "waits"}
    assert sorted(decided) == sorted(_DECIDED_TARGETS[:-1]), predicted
    completed = helpers.completed_stages(ran.stdout)
    assert {
        name: (completed[name]["outcome"], completed[name]["run_key"]) for name in decided
    } == decided
    again = runner.invoke(cli.cli, ["run", "--json", *_DECIDED_TARGETS])
    assert again.exit_code == 0, again.output
    repeated = helpers.completed_stages(again.stdout)
    assert {name: (repeated[name]["outcome"], repeated[name]["run_key"]) for name in decided} == {
        name: ("skip", key) for name, (_, key) in decided.items()
    }


_EXPLAINED_OUTCOMES = {
    "SKIP": "skip",
    "RESTORE": "restore",
    "RESTORE (local run cache)": "run_cache",
    "WILL RUN": "run",
    "WAITS": "waits",
}


def _explained(text: str) -> dict[str, tuple[str, str | None]]:
    """Each stage `--explain` shows: the word of its `Status:` line, and the key of its
    `Run key:` line (None when it shows none)."""
    shown = dict[str, tuple[str, str | None]]()
    stage = ""
    for line in text.splitlines():
        label, _, value = line.strip().partition(": ")
        match label:
            case "Stage":
                stage = value
                shown[stage] = ("", None)
            case "Status":
                shown[stage] = (value, None)
            case "Run key":
                shown[stage] = (shown[stage][0], value)
            case _:
                pass
    return shown


def _plan_as_asked(seen: list[hooks.RunRequest], request: hooks.RunRequest) -> hooks.RunPlan:
    """A ``before_run`` hook that notes each request and runs what it asks."""
    seen.append(request)
    return hooks.RunPlan(targets=request["targets"], refused={})


# =============================================================================
# Basic Command Tests
# =============================================================================


def test_run_requires_stage_argument(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run without arguments errors with usage message."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run"])

    assert result.exit_code != 0
    assert "STAGES" in result.output


def test_run_executes_single_stage(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run STAGE executes only that stage."""
    _register_a_b(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "test/stage_a"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").read_text() == "a"
    # stage_b should NOT run (no dependency resolution)
    assert not _output(mock_discovery, "stage_b").exists()


def test_run_bare_stage_name_resolves(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run accepts a bare stage name in a single-pipeline project (names.py design)."""
    _register_a_b(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "stage_a"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").read_text() == "a"


def test_run_executes_multiple_stages_in_order(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run STAGE1 STAGE2 executes stages in specified order."""
    _register_a_b(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "test/stage_a", "test/stage_b"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").exists()
    assert _output(mock_discovery, "stage_b").exists()


def test_run_does_not_resolve_dependencies(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run STAGE does not automatically run dependencies."""
    _register_a_b(mock_discovery)
    # Create the dependency file manually
    a_out = _output(mock_discovery, "stage_a")
    a_out.parent.mkdir(parents=True, exist_ok=True)
    a_out.write_text("manual")

    # Run only stage_b - should NOT run stage_a
    result = runner.invoke(cli.cli, ["run", "test/stage_b"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    # stage_a should not have been re-run (file still has "manual" content)
    assert a_out.read_text() == "manual"
    assert _output(mock_discovery, "stage_b").exists()


# =============================================================================
# Error Handling Tests
# =============================================================================


def test_run_unknown_stage_errors(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run with unknown stage name errors with helpful message."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "nonexistent_stage"])

    assert result.exit_code != 0
    assert "nonexistent_stage" in result.output


def test_run_default_fails_fast(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run defaults to fail-fast mode - stops on first failure."""
    with mock_discovery:
        failing()
        stage_a()

    # Run failing then stage_a - default fail-fast should stop
    result = runner.invoke(cli.cli, ["run", "test/failing", "test/stage_a"])

    # Exit 1 on failure: #452 commit 378abd0 made run return non-zero on stage failure
    assert result.exit_code == 1, result.output
    assert "test/failing" in result.output and "FAILED" in result.output


def test_run_fail_fast_option_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run --fail-fast option is accepted and affects execution mode."""
    _register_a(mock_discovery)

    # Verify --fail-fast is accepted without error
    result = runner.invoke(cli.cli, ["run", "--fail-fast", "test/stage_a"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert _output(mock_discovery, "stage_a").exists()


# =============================================================================
# Force Mode Tests
# =============================================================================


def test_run_force_reruns_cached_stages(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run --force re-runs stages even if cached."""
    _register_a(mock_discovery)

    # First run
    result = runner.invoke(cli.cli, ["run", "test/stage_a"])
    assert result.exit_code == 0, result.output

    # Second run with force - should re-run (not skip)
    result = runner.invoke(cli.cli, ["run", "--force", "--json", "test/stage_a"])
    assert result.exit_code == 0, result.output
    events = [json.loads(line) for line in result.output.strip().split("\n") if line]
    completes = [e for e in events if e["type"] == "stage_complete"]
    assert [e["status"] for e in completes] == ["ran"], "--force must re-run, not skip"


# =============================================================================
# Option Validation Tests
# =============================================================================


def test_run_tui_log_cannot_use_with_json(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run --tui-log cannot be used with --json."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--tui-log", "test.log", "--json", "test/stage_a"])

    assert result.exit_code != 0
    assert "--tui-log" in result.output
    assert "--jsonl" in result.output


def test_run_tui_and_json_mutually_exclusive(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--tui and --json are mutually exclusive."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--tui", "--json", "test/stage_a"])

    assert result.exit_code != 0
    assert "mutually exclusive" in result.output.lower()


def test_run_tui_log_requires_tui(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--tui-log requires --tui flag."""
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--tui-log", "log.jsonl", "test/process"])

    assert result.exit_code != 0
    assert "--tui-log requires --tui" in result.output


@pytest.mark.parametrize(
    ("args", "error"),
    [
        pytest.param([], "Missing argument 'STAGES...'", id="no-stage"),
        pytest.param(
            ["--fail-fast", "--keep-going", "test/process"],
            "--fail-fast and --keep-going are mutually exclusive",
            id="fail-fast-and-keep-going",
        ),
    ],
)
def test_run_usage_error_comes_before_the_state_directory_refusal(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    args: list[str],
    error: str,
) -> None:
    """A usage error (exit 2) comes before each refusal of the run, the refusal of an unusable
    `core.state_dir` (a regular file, exit 1) included."""
    _register_process(mock_discovery)
    (mock_discovery.root / "afile").write_text("a regular file\n")
    (mock_discovery.root / ".pivot" / "config.yaml").write_text("core:\n  state_dir: afile\n")

    result = runner.invoke(cli.cli, ["run", *args])

    assert result.exit_code == 2, result.output
    assert error in result.output, result.output
    assert "core.state_dir" not in result.output, result.output


def test_run_help_includes_tui_flag(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    """--tui flag appears in help text."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli.cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--tui" in result.output
    # Help text is case-sensitive for "TUI"
    assert "TUI display" in result.output


# =============================================================================
# JSON Output Tests
# =============================================================================


def test_run_json_output_streams_jsonl(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run --json streams JSONL output."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--json", "test/stage_a"])

    assert result.exit_code == 0, result.output
    # Check that output is valid JSONL (multiple JSON lines)
    lines = [ln for ln in result.output.strip().split("\n") if ln]
    assert len(lines) > 0
    for line in lines:
        json.loads(line)  # Should not raise


def test_run_json_flag_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--json flag should work without --tui (plain is now default)."""
    _register_process(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--json", "test/process"])

    assert result.exit_code == 0, result.output
    # JSONL output should start with schema version
    assert '"type": "schema_version"' in result.output


def test_run_jsonl_flag_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--jsonl flag works and streams JSONL output."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--jsonl", "test/stage_a"])

    assert result.exit_code == 0, result.output
    lines = [ln for ln in result.output.strip().split("\n") if ln]
    assert len(lines) > 0
    for line in lines:
        json.loads(line)  # Should not raise


def test_run_help_shows_jsonl(
    runner: click.testing.CliRunner,
    tmp_path: pathlib.Path,
) -> None:
    """run help shows --jsonl flag with JSONL description."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(cli.cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--jsonl" in result.output
    assert "JSONL" in result.output


def test_run_uses_plain_mode_by_default(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """Plain text output is the default (no --tui flag needed)."""
    _register_process(mock_discovery)

    # Run without any display flags
    result = runner.invoke(cli.cli, ["run", "test/process"])

    assert result.exit_code == 0, result.output
    # Plain mode shows stage status in simple text format
    # (not JSONL format which has "type":)
    assert '"type":' not in result.output
    # Should contain stage name in output
    assert "test/process" in result.output


# =============================================================================
# Cache Options Tests
# =============================================================================


def test_run_no_commit_option_accepted(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """run --no-commit option is accepted."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--no-commit", "test/stage_a"])

    assert result.exit_code == 0, result.output
    assert _output(mock_discovery, "stage_a").exists()


# =============================================================================
# Removed Options Tests (should not exist on run)
# =============================================================================


@pytest.mark.parametrize(
    "option",
    [
        pytest.param("--single-stage", id="single_stage"),
        pytest.param("--watch", id="watch"),
        pytest.param("--allow-missing", id="allow_missing"),
    ],
)
def test_run_does_not_have_repro_only_option(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    option: str,
) -> None:
    """run does not have repro-only options (run is always single-stage)."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", option, "test/stage_a"])

    assert result.exit_code != 0
    assert "no such option" in result.output.lower()


# =============================================================================
# --dry-run and --explain: the decision of each stage, from the bytes in the workspace
# =============================================================================


def test_run_dry_run_json_names_each_stage_outcome(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """`pivot run --dry-run --json` prints one JSON document that gives each target its
    outcome and run key beside its reason, decided from the bytes in the workspace as the run
    decides it: skip, restore, run_cache and run with the key the run then records, and waits
    on an earlier target that runs, with no key. It runs nothing."""
    _register_one_stage_per_outcome(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--dry-run", "--json", *_DECIDED_TARGETS])

    assert result.exit_code == 0, result.output
    stages = json.loads(result.stdout)["stages"]
    assert {name: set(row) for name, row in stages.items()} == dict.fromkeys(
        _DECIDED_TARGETS, {"would_run", "reason", "outcome", "run_key"}
    )
    assert {
        name: (row["outcome"], row["would_run"], row["reason"]) for name, row in stages.items()
    } == {
        "test/stage_a": ("skip", False, "unchanged"),
        "test/restored": ("restore", False, "restore outputs from cache"),
        "test/revisited": ("run_cache", False, "local run cache"),
        "test/changed": ("run", True, "Input dependencies changed"),
        "test/downstream": ("waits", True, "Upstream stale (test/changed)"),
    }
    _run_as_predicted(
        runner,
        mock_discovery,
        {name: (row["outcome"], row["run_key"]) for name, row in stages.items()},
    )


def test_run_explain_names_each_stage_outcome(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """`pivot run --explain` shows each target's outcome on its `Status:` line, and its run key
    on a `Run key:` line after it when it has one, decided from the bytes in the workspace as
    the run decides it. It runs nothing."""
    _register_one_stage_per_outcome(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "--explain", *_DECIDED_TARGETS])

    assert result.exit_code == 0, result.output
    shown = _explained(result.stderr)
    assert {name: word for name, (word, _) in shown.items()} == {
        "test/stage_a": "SKIP",
        "test/restored": "RESTORE",
        "test/revisited": "RESTORE (local run cache)",
        "test/changed": "WILL RUN",
        "test/downstream": "WAITS",
    }, result.output
    _run_as_predicted(
        runner,
        mock_discovery,
        {name: (_EXPLAINED_OUTCOMES[word], key) for name, (word, key) in shown.items()},
    )


def _register_chain(pipeline: compose.Pipeline) -> None:
    """Register test/changed and test/downstream, which reads its output."""
    with pipeline:
        downstream(changed(pipeline.input("changed.txt", t=str)))


def _register_chain_then(pipeline: compose.Pipeline, change: str) -> None:
    """Register (``_register_chain``) and run test/changed and test/downstream, then edit
    test/changed's ``input``, or its ``output`` by hand."""
    raw_dir = pipeline.root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "changed.txt").write_text("changed")
    _register_chain(pipeline)
    assert {r["status"] for r in executor.run(pipeline=pipeline).values()} == {"ran"}
    if change == "input":
        (raw_dir / "changed.txt").write_text("changed again")
    else:
        edited = _output(pipeline, "changed")
        edited.unlink()  # the output links to a read-only cache object
        edited.write_text("EDITED")


def _decided_once_run(
    root: pathlib.Path, producers: list[str], targets: list[str]
) -> dict[str, tuple[str, str | None]]:
    """Each stage's outcome and run key in `stage_decisions(targets, single_stage=True)` of the
    chain's project copied at ``root``, once ``producers`` have run there."""
    with contextlib.chdir(root), api.project_scope(root):
        pipeline = compose.Pipeline("test", root=root)
        _register_chain(pipeline)
        ran = executor.run(stages=producers, single_stage=True, pipeline=pipeline)
        assert {result["status"] for result in ran.values()} == {"ran"}, ran
        rows = api.stage_decisions(pipeline, targets, single_stage=True)
    return {row["stage"]: (row["outcome"], row["run_key"]) for row in rows}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(
            "input",
            {"test/changed": ("run", list[str]()), "test/downstream": ("waits", ["test/changed"])},
            id="producer-runs",
        ),
        pytest.param(
            "output",
            {"test/changed": ("restore", list[str]()), "test/downstream": ("skip", list[str]())},
            id="producer-restores",
        ),
    ],
)
def test_run_predictions_decide_targets_given_downstream_first_in_the_runs_order(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
    change: str,
    expected: dict[str, tuple[str, list[str]]],
) -> None:
    """Given test/downstream before test/changed, whose output it reads, `pivot run` starts
    test/changed first, and `run --dry-run --json`, `run --explain` and
    `stage_decisions(single_stage=True)` decide them in that order: test/downstream waits on a
    test/changed that runs, and the run decides it as `stage_decisions` does once test/changed
    has run; it skips with the key the run gives it when test/changed restores."""
    targets = ["test/downstream", "test/changed"]
    _register_chain_then(mock_discovery, change)

    decided = api.stage_decisions(mock_discovery, targets, single_stage=True)
    dry = runner.invoke(cli.cli, ["run", "--dry-run", "--json", *targets])
    explain = runner.invoke(cli.cli, ["run", "--explain", *targets])

    assert [row["stage"] for row in decided] == ["test/changed", "test/downstream"]
    assert {row["stage"]: (row["outcome"], row["waits_on"]) for row in decided} == expected
    keys = {row["stage"]: row["run_key"] for row in decided}
    assert keys["test/changed"] is not None
    assert (keys["test/downstream"] is None) == (change == "input"), keys
    predicted = {name: (outcome, keys[name]) for name, (outcome, _) in expected.items()}
    assert dry.exit_code == 0, dry.output
    assert {
        name: (row["outcome"], row["run_key"])
        for name, row in json.loads(dry.stdout)["stages"].items()
    } == predicted
    assert explain.exit_code == 0, explain.output
    assert {
        name: (_EXPLAINED_OUTCOMES[word], key)
        for name, (word, key) in _explained(explain.stderr).items()
    } == predicted
    before = tmp_path_factory.mktemp("before-the-run") / "project"
    shutil.copytree(mock_discovery.root, before, symlinks=True)

    ran = runner.invoke(cli.cli, ["run", "--json", *targets])

    assert ran.exit_code == 0, ran.output
    completed = {
        name: (event["outcome"], event["run_key"])
        for name, event in helpers.completed_stages(ran.stdout).items()
    }
    assert {name: outcome for name, (outcome, _) in completed.items()} == {
        "test/changed": expected["test/changed"][0],
        "test/downstream": "run" if change == "input" else "skip",
    }
    settled = {name: seen for name, seen in predicted.items() if seen[0] != "waits"}
    assert {name: completed[name] for name in settled} == settled
    for row in decided:
        if row["outcome"] == "waits":
            after = _decided_once_run(before, row["waits_on"], targets)
            assert completed[row["stage"]] == after[row["stage"]], (completed, after)


@pytest.mark.parametrize(
    "option",
    [pytest.param("--dry-run", id="dry_run"), pytest.param("--explain", id="explain")],
)
def test_run_dry_run_runs_no_before_run_hook(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
    option: str,
) -> None:
    """A prediction runs nothing, so `pivot run --dry-run` and `--explain` call no `before_run`
    hook, as `pivot repro --dry-run` does; `pivot run` of the same stage calls it once."""
    _register_a(mock_discovery)
    seen = list[hooks.RunRequest]()

    with hooks.installed(hooks.Hooks(before_run=functools.partial(_plan_as_asked, seen))):
        predicted = runner.invoke(cli.cli, ["run", option, "test/stage_a"])
        assert predicted.exit_code == 0, predicted.output
        assert seen == [], "a prediction called the before_run hook"
        assert not _output(mock_discovery, "stage_a").exists(), "a prediction ran the stage"
        ran = runner.invoke(cli.cli, ["run", "test/stage_a"])

    assert ran.exit_code == 0, ran.output
    assert seen == [hooks.RunRequest(targets=["test/stage_a"], force=False, single_stage=True)]


def test_run_tui_with_tui_log_validation_passes(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--tui --tui-log passes validation (log path is writable)."""
    _register_process(mock_discovery)

    log_path = mock_discovery.root / "tui.jsonl"

    # This will attempt to run TUI which fails in non-TTY test environment,
    # but it should NOT fail on validation errors about --tui-log
    result = runner.invoke(cli.cli, ["run", "--tui", "--tui-log", str(log_path), "test/process"])

    # Should NOT have validation errors
    assert "--tui-log requires --tui" not in result.output
    assert "Cannot write to" not in result.output
    # The log file should have been created during validation (touch())
    assert log_path.exists()
    # The TUI event poller thread must not outlive the command.
    import threading

    live_pollers = [t for t in threading.enumerate() if "poller" in t.name and t.is_alive()]
    assert live_pollers == []


# =============================================================================
# --show-output Tests
# =============================================================================


def test_run_show_output_mutually_exclusive_with_tui(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output and --tui are mutually exclusive."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "test/stage_a", "--show-output", "--tui"])

    assert result.exit_code != 0
    assert "--show-output and --tui are mutually exclusive" in result.output


def test_run_show_output_mutually_exclusive_with_json(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output and --json are mutually exclusive."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["run", "test/stage_a", "--show-output", "--json"])

    assert result.exit_code != 0
    assert "--show-output and --jsonl/--json are mutually exclusive" in result.output


def test_run_show_output_mutually_exclusive_with_quiet(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output and --quiet are mutually exclusive."""
    _register_a(mock_discovery)

    result = runner.invoke(cli.cli, ["--quiet", "run", "test/stage_a", "--show-output"])

    assert result.exit_code != 0
    assert "--show-output and --quiet are mutually exclusive" in result.output


def test_run_show_output_streams_stage_logs(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output streams stage stdout to terminal."""
    with mock_discovery:
        printer()

    result = runner.invoke(cli.cli, ["run", "test/printer", "--show-output"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "printer" in result.output
    assert "Processing data..." in result.output


def test_run_show_output_streams_stderr(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """--show-output streams stderr with red formatting."""
    with mock_discovery:
        warner()

    result = runner.invoke(cli.cli, ["run", "test/warner", "--show-output"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "warner" in result.output
    assert "Warning: something happened" in result.output


def test_run_without_show_output_hides_logs(
    mock_discovery: compose.Pipeline,
    runner: click.testing.CliRunner,
) -> None:
    """Default behavior (no --show-output) doesn't show stage logs."""
    with mock_discovery:
        quiet()

    result = runner.invoke(cli.cli, ["run", "test/quiet"])

    assert result.exit_code == 0, f"Failed: {result.output}"
    assert "This should not appear" not in result.output
    assert "quiet" in result.output
