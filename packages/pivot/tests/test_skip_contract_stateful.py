"""Model-based test of the skip contract: repro output always equals a from-scratch run.

A small three-stage pipeline (raw input -> scale -> offset -> total, total also reading scale)
runs in a temporary project through ``executor.run``. Rules edit the raw input, edit/revert a
param that changes scale's output, edit a param that does not, hand-edit or delete a stage's
output file, and repro. The model computes every expected output itself.

Invariants after each repro:
- every output file holds the value a from-scratch run on the current input and params produces;
- every stage repro reports as ``ran`` was predicted stale by ``status`` just before (status may
  also mark stages that repro then restores from the run cache, explain.py:128-130);
- a stage whose inputs hold the same bytes as at the previous repro stays ``cached``;
- the outcome and run key ``pivot.api.stage_decisions`` gives each stage are the ones the run
  then makes (``repro_decisions_match_explain`` for ``pivot repro``, ``run_one`` for
  ``pivot run``), a stage that waits naming no key and waiting only on stages that run or wait,
  and, once the stages it waits on have run, decided as the run decided it.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
import typing

import hypothesis
import yaml
from hypothesis import stateful
from hypothesis import strategies as st

from pivot import api, compose, executor, project, stage_def, status
from pivot.config import io as config_io
from pivot.storage import store as store_mod
from pivot.types import PipelineStatus


class ScaleParams(stage_def.StageParams):
    factor: int = 2
    label: str = "a"


@compose.stage
def scale(numbers: str, params: ScaleParams) -> str:
    return str(int(numbers) * params.factor)


@compose.stage
def offset(scaled: str) -> str:
    return str(int(scaled) + 1)


@compose.stage
def total(scaled: str, offsetted: str) -> str:
    return str(int(scaled) + int(offsetted))


_STAGES = ("test/scale", "test/offset", "test/total")
_DEPS = {
    "test/scale": (),
    "test/offset": ("test/scale",),
    "test/total": ("test/scale", "test/offset"),
}


def _helper_pipeline(root: pathlib.Path) -> compose.Pipeline:
    with compose.Pipeline("test", root=root) as pipeline:
        scaled = scale(pipeline.input("numbers.txt", t=str), params=ScaleParams())
        offsetted = offset(scaled)
        total(scaled, offsetted)
    return pipeline


def _expected(n: int, factor: int) -> dict[str, str]:
    scaled = n * factor
    return {
        "test/scale": str(scaled),
        "test/offset": str(scaled + 1),
        "test/total": str(scaled + scaled + 1),
    }


def _helper_made(summary: executor.ExecutionSummary) -> tuple[str, str | None]:
    """The outcome and run key the run reports for a stage."""
    assert "outcome" in summary, summary
    assert "run_key" in summary, summary
    return summary["outcome"], summary["run_key"]


def _helper_assert_predicted(
    decisions: list[api.StageDecision], results: dict[str, executor.ExecutionSummary]
) -> None:
    """Each stage the run decided made the outcome and run key ``decisions`` predicted. A stage
    predicted to wait is decided only once the stages it waits on have finished, so it names no
    run key, and it waits on exactly its producers predicted to run or to wait, at least one."""
    predicted = {row["stage"]: row for row in decisions}
    assert sorted(predicted) == sorted(results), (decisions, dict(results))
    made = {name: _helper_made(summary) for name, summary in results.items()}
    decided = {
        name: (row["outcome"], row["run_key"])
        for name, row in predicted.items()
        if row["outcome"] != "waits"
    }
    assert decided == {name: made[name] for name in decided}, (
        f"predicted {decisions}, the run made {made}"
    )
    waiting = {
        name: (row["run_key"], sorted(row["waits_on"]))
        for name, row in predicted.items()
        if row["outcome"] == "waits"
    }
    assert waiting == {
        name: (
            None,
            sorted(
                producer
                for producer in _DEPS[name]
                if predicted[producer]["outcome"] in ("run", "waits")
            ),
        )
        for name in waiting
    }, decisions
    assert all(waits_on for _, waits_on in waiting.values()), decisions


def _helper_assert_waiting_decided(
    before: pathlib.Path,
    decisions: list[api.StageDecision],
    results: dict[str, executor.ExecutionSummary],
) -> None:
    """Replay the run on ``before``, a copy of the project as the run found it: once the stages
    that a stage predicted to wait waits on have run, ``stage_decisions`` names it the outcome
    and run key the run made of it."""
    saved_cwd, saved_root = os.getcwd(), project._project_root_cache
    os.chdir(before)
    project._project_root_cache = before
    config_io.clear_config_cache()
    try:
        pipeline = _helper_pipeline(before)
        for row in decisions:
            if row["outcome"] != "waits":
                continue
            executor.run(stages=row["waits_on"], pipeline=pipeline)
            (after,) = [
                decided
                for decided in api.stage_decisions(pipeline, [row["stage"]])
                if decided["stage"] == row["stage"]
            ]
            assert (after["outcome"], after["run_key"]) == _helper_made(results[row["stage"]]), (
                f"once {row['waits_on']} ran, stage_decisions gave {after}; the run made "
                + f"{dict(results)}"
            )
    finally:
        os.chdir(saved_cwd)
        project._project_root_cache = saved_root
        config_io.clear_config_cache()


class SkipContractMachine(stateful.RuleBasedStateMachine):
    _tmp: tempfile.TemporaryDirectory[str]
    root: pathlib.Path
    _saved_cwd: str
    _saved_root: pathlib.Path | None
    pipeline: compose.Pipeline
    output_paths: dict[str, pathlib.Path]
    n: int
    factor: int
    label: str
    factor_history: list[int]
    reproduced: bool
    last_values: dict[str, str]
    # Each stage's outcome as the latest `stage_decisions` predicted it, and as the run made it
    decided: dict[str, tuple[str, str]]

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name).resolve()
        (self.root / ".pivot").mkdir()
        (self.root / ".git").mkdir()
        (self.root / "data" / "raw").mkdir(parents=True)
        self._saved_cwd = os.getcwd()
        self._saved_root = project._project_root_cache
        os.chdir(self.root)
        project._project_root_cache = self.root
        config_io.clear_config_cache()

        self.pipeline = _helper_pipeline(self.root)
        workspace = store_mod.WorkspaceStore(
            project_root=self.root,
            pipeline_name=self.pipeline.name,
            input_bindings=self.pipeline.input_bindings,
        )
        self.output_paths = {
            name: workspace.resolve_display_path(self.pipeline.get_stage(name)["outs"][0])
            for name in _STAGES
        }

        self.n = 1
        self.factor = 2
        self.label = "a"
        self.factor_history = list[int]()
        self.reproduced = False
        self.last_values = dict[str, str]()
        self.decided = dict[str, tuple[str, str]]()
        self._write_input()
        self._write_params()

    def _write_input(self) -> None:
        (self.root / "data" / "raw" / "numbers.txt").write_text(str(self.n))

    def _write_params(self) -> None:
        overrides = {"test/scale": {"factor": self.factor, "label": self.label}}
        (self.root / "params.yaml").write_text(yaml.safe_dump(overrides))

    @stateful.rule(n=st.integers(min_value=0, max_value=3))
    def edit_raw_input(self, n: int) -> None:
        self.n = n
        self._write_input()

    @stateful.rule(factor=st.integers(min_value=1, max_value=3))
    def edit_param(self, factor: int) -> None:
        self.factor_history.append(self.factor)
        self.factor = factor
        self._write_params()

    @stateful.precondition(lambda self: bool(self.factor_history))
    @stateful.rule()
    def revert_param(self) -> None:
        self.factor = self.factor_history.pop()
        self._write_params()

    @stateful.rule(label=st.sampled_from(["a", "b"]))
    def edit_output_neutral_param(self, label: str) -> None:
        self.label = label
        self._write_params()

    @stateful.precondition(lambda self: self.reproduced)
    @stateful.rule(stage=st.sampled_from(_STAGES))
    def hand_edit_output(self, stage: str) -> None:
        path = self.output_paths[stage]
        if path.exists():
            path.unlink()  # outputs may be links into the cache; never write through them
        path.write_text("999999")

    @stateful.precondition(lambda self: self.reproduced)
    @stateful.rule(stage=st.sampled_from(_STAGES))
    def delete_output(self, stage: str) -> None:
        self.output_paths[stage].unlink(missing_ok=True)

    @stateful.rule()
    def repro(self) -> None:
        _, walked = status.walk_decisions(
            self.pipeline, None, None, None, single_stage=False, force=False
        )
        predicted = status.explanations_to_status(
            status.explanations_shown(self.pipeline, walked, None, None),
            failed=walked.errors.keys(),
        )
        stale = {info["name"] for info in predicted if info["status"] == PipelineStatus.STALE}

        results = executor.run(pipeline=self.pipeline)

        expected = _expected(self.n, self.factor)
        for name in _STAGES:
            assert results[name]["status"] in ("ran", "cached"), (name, results[name])
            actual = self.output_paths[name].read_text()
            assert actual == expected[name], (
                f"{name} holds {actual!r}, a from-scratch run gives {expected[name]!r} "
                + f"(results: {dict(results)})"
            )
            if results[name]["status"] == "ran":
                assert name in stale, f"{name} ran but status predicted only {sorted(stale)}"
            if (
                self.reproduced
                and _DEPS[name]
                and all(expected[dep] == self.last_values[dep] for dep in _DEPS[name])
            ):
                assert results[name]["status"] == "cached", (
                    f"{name} reran although its inputs kept their bytes: {dict(results)}"
                )
        self.last_values = expected
        self.reproduced = True

    @stateful.rule()
    def repro_decisions_match_explain(self) -> None:
        """`pivot repro`: the outcome and run key ``stage_decisions`` predicts for each stage are
        the ones the run makes, and every output then holds its from-scratch value."""
        decisions = api.stage_decisions(self.pipeline)

        with tempfile.TemporaryDirectory() as scratch:
            before = pathlib.Path(scratch).resolve() / "project"
            shutil.copytree(self.root, before, symlinks=True)
            results = executor.run(pipeline=self.pipeline)

            _helper_assert_predicted(decisions, results)
            self._decided(decisions, results)
            _helper_assert_waiting_decided(before, decisions, results)
        expected = _expected(self.n, self.factor)
        actual = {name: self.output_paths[name].read_text() for name in _STAGES}
        assert actual == expected, dict(results)
        self.last_values = expected
        self.reproduced = True

    @stateful.rule(stage=st.sampled_from(_STAGES))
    def run_one(self, stage: str) -> None:
        """`pivot run <stage>`: the outcome and run key ``stage_decisions`` predicts with
        ``single_stage`` are the ones the run of that stage alone makes. The other stages'
        outputs are no longer what a repro last left, so no repro invariant reads them."""
        decisions = api.stage_decisions(self.pipeline, [stage], single_stage=True)

        results = executor.run(stages=[stage], single_stage=True, pipeline=self.pipeline)

        _helper_assert_predicted(decisions, results)
        self._decided(decisions, results)
        self.reproduced = False

    def _decided(
        self, decisions: list[api.StageDecision], results: dict[str, executor.ExecutionSummary]
    ) -> None:
        self.decided = {
            row["stage"]: (row["outcome"], _helper_made(results[row["stage"]])[0])
            for row in decisions
        }

    @typing.override
    def teardown(self) -> None:
        os.chdir(self._saved_cwd)
        project._project_root_cache = self._saved_root
        config_io.clear_config_cache()
        self._tmp.cleanup()


_MACHINE_SETTINGS = hypothesis.settings(
    max_examples=6,
    stateful_step_count=10,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[hypothesis.HealthCheck.too_slow],
)


def test_repro_matches_from_scratch_run_under_random_edits() -> None:
    stateful.run_state_machine_as_test(SkipContractMachine, settings=_MACHINE_SETTINGS)


def _replay(steps: list[tuple[str, dict[str, object]]]) -> None:
    machine = SkipContractMachine()
    try:
        for rule, kwargs in steps:
            getattr(machine, rule)(**kwargs)
    finally:
        machine.teardown()


def test_raw_input_revisited_after_change_restores_downstream_values() -> None:
    """A -> B -> A on the raw input: the run-cache restore of scale must reach its consumers."""
    _replay(
        [
            ("edit_raw_input", {"n": 1}),
            ("repro", {}),
            ("edit_raw_input", {"n": 2}),
            ("repro", {}),
            ("edit_raw_input", {"n": 1}),
            ("repro", {}),
        ]
    )


def test_output_neutral_param_revisited_keeps_consumers_cached() -> None:
    """A -> B -> A on a param scale ignores: offset and total never rerun."""
    _replay(
        [
            ("repro", {}),
            ("edit_output_neutral_param", {"label": "b"}),
            ("repro", {}),
            ("edit_output_neutral_param", {"label": "a"}),
            ("repro", {}),
        ]
    )


def test_explain_predicts_a_run_cache_hit_as_a_run_cache_hit() -> None:
    """factor 2, then 3, then 2 again: the prediction names the run-cache restore the run makes
    of each stage, with its run key, where a lock comparison alone says the stages run. At 3,
    scale runs for its params and the stages below it wait on it, then run on its new bytes."""
    machine = SkipContractMachine()
    try:
        machine.repro()
        machine.edit_param(factor=3)
        machine.repro_decisions_match_explain()
        changed = machine.decided
        machine.revert_param()
        machine.repro_decisions_match_explain()
        back = machine.decided
    finally:
        machine.teardown()

    assert changed == {
        "test/scale": ("run", "run"),
        "test/offset": ("waits", "run"),
        "test/total": ("waits", "run"),
    }
    assert back == dict.fromkeys(_STAGES, ("run_cache", "run_cache"))


def test_explain_in_run_mode_predicts_a_hand_edited_input() -> None:
    """`pivot run test/offset` after scale's output is edited by hand: the prediction of the
    single-stage run decides offset from the bytes in the workspace, as the run does, and runs
    it on them."""
    machine = SkipContractMachine()
    try:
        machine.repro()
        machine.hand_edit_output(stage="test/scale")
        machine.run_one(stage="test/offset")
        decided = machine.decided
    finally:
        machine.teardown()

    assert decided == {"test/offset": ("run", "run")}


def test_no_op_run_cache_restore_keeps_consumer_cached() -> None:
    """A row restore of a producer's unchanged bytes leaves its consumer cached."""
    machine = SkipContractMachine()
    try:
        machine.repro()
        machine.edit_output_neutral_param(label="b")
        machine.repro()
        machine.edit_raw_input(n=2)
        machine.repro()
        machine.edit_raw_input(n=1)
        machine.repro()
        machine.edit_output_neutral_param(label="a")
        results = executor.run(pipeline=machine.pipeline)
    finally:
        machine.teardown()

    assert results["test/scale"]["reason"] == "local run cache"
    assert results["test/offset"]["status"] == "cached"
    assert results["test/offset"]["reason"] == "unchanged", dict(results)
