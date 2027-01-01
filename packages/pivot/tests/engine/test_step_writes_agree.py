"""The steps of a run after its start, compared fault by fault with each prediction's: the
per-stage step's one sequence (``settle._Settle``), which the run's settle takes with each write
made and the prediction walk with each foreseen (``settle.StepWrites``), the step ``pivot
commit`` opens as they do (``settle.open_step``), the expansion steps both take for a mapped
stage (``expansion.plan_reached``, ``expansion.add_instances``), and status's silent start
(``start.decision_plan``).

Each mode runs on a copy of its own of one project (``_helper_project``, made once for the module
with the modes' fault-free run, ``baseline``): every stage committed, a mapped stage expanded
over a producer's directory output and its instances committed, a stage reading that output
whole, one reading a tracked directory and an untracked one, one whose lock is another input's
while a local run-cache row holds its current input's outputs, and one whose only record is a
row on the project's remote, whose objects the local cache lacks. Every mode but commit reads
that remote's rows (``remote.run_cache``). The modes:

- the run (``_helper_run_mode``): ``start.plan`` with its writes, then each stage of its order
  settled as the engine settles it (``settle.settle_stage``) and completed as the engine
  completes it, each mapped stage expanded as the engine expands it once its producer is cached;
- the dry run (``_helper_dry_mode``): ``start.plan`` without writes and the walk of its plan
  (``status.walk_plan``), with the orphan check ``pivot repro --dry-run`` makes;
- status (``_helper_status_mode``): ``status.stage_decisions``, the walk of ``start.decision_plan``;
- commit (``_helper_commit_mode``): ``commit.commit_stages``, each stage's step read where it
  returns (``commit._check``, ``commit._refused``).

``start_faults._Recorder`` records each path a mode touches once its steps begin (the start's
own reads are ``test_start_writes_agree``'s), and ``start_faults._FAULTS`` makes each fault a read
shows on each path the run reads outside its write regions, or a prediction reads, and a
read-only mount at each directory one touches. The write regions are where the run reads only to
decide its writes (``_REGIONS``): the making of a stage's state directory and its check, the
artifact locks, the hand-on of file hashes, the apply of a decision (restore, row restore,
membership) and the completion's writes, and the removal of a mapped stage's orphans. Their
faults are compared by outcome, as every other.

For each fault, each stage the run settles and each mapped stage it reaches ends alike in the dry
run and in status: the same outcome, whole reason and run key, the same instances or the same
refusal; an error that ends the run ends the dry run alike; and the dry run writes nothing. A
stage of commit's that reads no stage's output is refused with the run's reason exactly where the
run's settle finds it ``cannot_run``, but for an error of the settle's own artifact locks or
apply, which commit does not take. Only a failure of a write that the attempt alone tells
(``ENOSPC``, ``EIO``) is the run's own
(``test_a_fault_only_the_write_tells_is_the_runs_own_in_its_steps``).

Status takes no refusal of the run's start. At each read of its silent start, a fault that
refuses the run's start makes status refuse with the same error, or name that error as the
``cannot_run`` reason of a stage; a fault the run starts under ends each stage alike, or ends
status with the error that ends the run's steps
(``test_status_starts_silently_as_the_run_starts_under_each_read_fault``).

The normal test job runs each fault of ``_FULL`` (``start_faults._FAULTS``) at its paths of one
covering set of the faults the steps' reads show (``start_faults._helper_covering``): a fault at
each path, each fault at least once, and each fault of ``_ROW_RESTORE_FAULTS`` at
test/_helper_remote's output and at that output's directory (``_helper_row_restore_cases``);
the write-only faults and status's silent start likewise each make a covering set of theirs. At
each path of a read fault the run is held to one of the dry run, status and commit, taken in
turn (``_helper_modes``), and the dry run is held to the run at every other write-only fault
(``_helper_dry_at``). ``PIVOT_DIFFERENTIAL_SEEDS=N`` makes the faults 0 to N-1 of ``_FULL`` at
each path with every mode, and ``PIVOT_DIFFERENTIAL_SEEDS=A:B`` faults A to B-1, each other fault
still at its paths of the covering set; under either value the write-only faults, with the dry
run, and status's silent start are each made at each path. A range that is empty or reaches past
``_FULL`` fails ``test_step_writes_fixed_cases_cover_every_path_and_fault``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import functools
import os
import shutil
import threading
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple, override

import click.testing
import pytest
import yaml

from pivot import (
    cli,
    compose,
    config,
    decision_inputs,
    expansion,
    loaders,
    registry,
    stage_code,
    undeclared,
)
from pivot import state_dir as state_dir_mod
from pivot import status as status_mod
from pivot.cli import helpers as cli_helpers
from pivot.engine import engine as engine_mod
from pivot.engine import start
from pivot.executor import commit, settle
from pivot.remote import protocol
from pivot.remote import sync as transfer
from pivot.storage import cache, lock, naming
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import DeferredWrites, OnError, StageStatus
from tests import buckets, helpers, owner_access
from tests.engine import test_start_writes_agree as start_faults

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Generator, Iterable

    from pivot import skip
    from pivot.remote import run_cache

_INPUT = "data/raw/input.txt"
_IMAGES = "data/raw/images"
_FRAMES = "data/raw/frames"
_PLAN = "data/raw/plan.yaml"
_ROW = "data/raw/row.txt"
_CACHE = ".pivot/cache"
_PRODUCER = "test/_helper_plan"
_MAPPED = "test/_helper_cut"
_WHOLE = "test/_helper_whole"
_ROW_STAGE = "test/_helper_row"
_REMOTE_STAGE = "test/_helper_remote"


@compose.stage
def _helper_read(raw: str) -> str:
    return raw.upper()


@compose.stage
def _helper_tree(images: str, frames: str) -> str:
    return images + frames


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


@compose.stage
def _helper_whole(entries: dict[str, dict[str, int]]) -> str:
    return ",".join(sorted(entries))


@compose.stage
def _helper_row(raw: str) -> str:
    return raw.upper()


@compose.stage
def _helper_remote(raw: str) -> str:
    return raw.upper()


def _helper_pipeline(root: pathlib.Path) -> compose.Pipeline:
    """The project's pipeline: test/_helper_read and test/_helper_remote read the tracked file
    ``_INPUT``, test/_helper_tree the tracked directory ``_IMAGES`` and the untracked one
    ``_FRAMES``, test/_helper_plan writes one file for each entry of ``_PLAN`` into its
    directory output, which test/_helper_cut is mapped over and test/_helper_whole reads whole,
    and test/_helper_row reads ``_ROW``."""
    with compose.Pipeline("test", root=root) as pipeline:
        raw = pipeline.input(_INPUT, path=_INPUT, t=str)
        _helper_read(raw)
        _helper_tree(
            pipeline.input(_IMAGES, path=_IMAGES, t=str),
            pipeline.input(_FRAMES, path=_FRAMES, t=str),
        )
        planned = _helper_plan(pipeline.input(_PLAN, path=_PLAN, t=dict[str, int]))
        _helper_cut(pipeline.map(planned))
        _helper_whole(planned)
        _helper_row(pipeline.input(_ROW, path=_ROW, t=str))
        _helper_remote(raw)
    return pipeline


def _helper_write_outputs(
    root: pathlib.Path, pipeline: compose.Pipeline, names: Iterable[str], text: str
) -> None:
    """Write each output of the stages ``names`` as their run would leave it, with ``text`` in
    each file; test/_helper_plan's directory gets a file for each of the keys a and b."""
    workspace = store_mod.WorkspaceStore(
        project_root=root, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
    )
    for name in names:
        for out in pipeline.get_stage(name)["outs"]:
            path = workspace.resolve_display_path(out)
            if name == _PRODUCER:
                path.mkdir(parents=True, exist_ok=True)
                for key, value in (("a", 1), ("b", 2)):
                    (path / f"{key}.yaml").write_text(f"value: {value}\n")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            # A committed output can be a read-only link of its cache object: replace it
            path.unlink(missing_ok=True)
            path.write_text(f"{name} {text}")


def _helper_project(root: pathlib.Path, url: str) -> pathlib.Path:
    """The project the faults are made in: ``_INPUT`` and ``_IMAGES`` tracked with the real
    ``pivot track``, every stage's outputs written and committed (``commit.commit_stages``),
    test/_helper_cut expanded over the keys a and b and its instances committed, then
    test/_helper_row committed again on another input and its first input put back, so its lock
    is the second input's and the local run-cache row of the first restores it, and
    test/_helper_remote kept only on the remote at ``url`` (``_helper_only_on_the_remote``). Each
    stage is fingerprinted here, so every mode starts the fingerprint step equally warm
    (``start_faults._helper_project``)."""
    root.mkdir()
    (root / ".pivot").mkdir()
    (root / ".git").mkdir()
    (root / _IMAGES / "sub").mkdir(parents=True)
    (root / _FRAMES).mkdir(parents=True)
    (root / _INPUT).write_text("input")
    (root / _IMAGES / "a.png").write_text("a")
    (root / _IMAGES / "sub" / "b.png").write_text("b")
    (root / _FRAMES / "one.png").write_text("one")
    (root / _FRAMES / "two.png").write_text("two")
    (root / _PLAN).write_text("a: 1\nb: 2\n")
    (root / _ROW).write_text("first")
    root = root.resolve()
    with start_faults._helper_in(root):
        tracked = click.testing.CliRunner().invoke(cli.cli, ["track", _INPUT, _IMAGES])
        assert tracked.exit_code == 0, tracked.output
        pipeline = _helper_pipeline(root)
        for name in pipeline.list_stages():
            pipeline.ensure_fingerprint(name)
        _helper_write_outputs(root, pipeline, pipeline.list_stages(), "first")
        committed, failed = commit.commit_stages(pipeline, None)
        assert failed == [], committed
        _, walked = status_mod.walk_decisions(
            pipeline, None, None, None, single_stage=False, force=False
        )
        instances = walked.mapped["expanded"][_MAPPED]
        assert len(instances) == 2, walked.mapped
        _helper_write_outputs(root, pipeline, instances, "first")
        committed, failed = commit.commit_stages(pipeline, instances, stale_only=True)
        assert (sorted(committed), failed) == (sorted(instances), []), committed
        (root / _ROW).write_text("second")
        _helper_write_outputs(root, pipeline, [_ROW_STAGE], "second")
        committed, failed = commit.commit_stages(pipeline, [_ROW_STAGE])
        assert (committed, failed) == ([_ROW_STAGE], []), committed
        (root / _ROW).write_text("first")
        _helper_only_on_the_remote(root, pipeline, url)
    return root


def _helper_only_on_the_remote(root: pathlib.Path, pipeline: compose.Pipeline, url: str) -> None:
    """Push test/_helper_remote's objects and run-cache row to the remote at ``url``
    (``transfer.push``, as `pivot push --remote-run-cache` pushes them), then remove its lock,
    its local row, its output's cache object and its output: only the remote's row restores it,
    and the run downloads that row's objects first. The project's config names that remote as
    the one whose rows every command reads (``remote.run_cache``)."""
    cache_dir = config.get_cache_dir()
    stage_lock = lock.StageLock(_REMOTE_STAGE, lock.get_stages_dir(root / ".pivot"))
    locked = stage_lock.read(cache_dir=cache_dir / "files", foresee=None)
    assert locked is not None, f"{_REMOTE_STAGE} is committed"
    with state_mod.StateDB(config.get_state_dir()) as db:
        pushed = transfer.push(
            cache_dir,
            config.get_state_dir(),
            protocol.open_remote(url),
            db,
            "origin",
            [_REMOTE_STAGE],
            all_stages={name: pipeline.get_stage(name) for name in pipeline.list_stages()},
            templates={name: pipeline.get_template(name) for name in pipeline.list_templates()},
            run_cache=True,
        )
        assert "rows" in pushed, pushed
        assert pushed["rows"][_REMOTE_STAGE].outcome == "created", pushed
        keys = [key for key, _ in db.list_run_cache_rows() if key.startswith(f"{_REMOTE_STAGE}:")]
        db.apply_deferred_writes(
            _REMOTE_STAGE,
            DeferredWrites(run_cache_delete_input_hashes=[key.rpartition(":")[2] for key in keys]),
        )
    (output,) = locked["output_hashes"].values()
    cache.get_cache_path(cache_dir / "files", output["hash"]).unlink()
    stage_lock.path.unlink()
    workspace = store_mod.WorkspaceStore(
        project_root=root, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
    )
    workspace.resolve_display_path(pipeline.get_stage(_REMOTE_STAGE)["outs"][0]).unlink()
    (root / ".pivot" / "config.yaml").write_text(
        yaml.safe_dump({"remotes": {"origin": url}, "remote": {"run_cache": True, "retries": 0}})
    )


# =============================================================================
# Recording the steps
# =============================================================================


@dataclasses.dataclass
class _StepRecorder(start_faults._Recorder):
    """``start_faults._Recorder``, which also keeps what its mode does once its steps begin
    (``stepping``): each path it reads outside the write regions (``step_reads``), each path it
    reads (``step_checked``), each path it reads or writes (``step_touched``) and each path it
    writes (``step_writes``); the error each stage's step failed with (``failures``), each error
    that left a write region (``region_errors``), and each error the start's state-database step
    and its registration in the cache refused with (``database_refusals``,
    ``registration_refusals``)."""

    stepping: bool = False
    step_reads: set[str] = dataclasses.field(default_factory=set[str])
    step_checked: set[str] = dataclasses.field(default_factory=set[str])
    step_touched: set[str] = dataclasses.field(default_factory=set[str])
    step_writes: set[str] = dataclasses.field(default_factory=set[str])
    failures: dict[str, BaseException] = dataclasses.field(default_factory=dict[str, BaseException])
    region_errors: list[BaseException] = dataclasses.field(default_factory=list[BaseException])
    database_refusals: list[BaseException] = dataclasses.field(default_factory=list[BaseException])
    registration_refusals: list[BaseException] = dataclasses.field(
        default_factory=list[BaseException]
    )

    @override
    def region(self, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return super().region(function, *args, **kwargs)
        except BaseException as error:
            self.region_errors.append(error)
            raise

    def in_region(self, error: BaseException) -> bool:
        """Whether ``error`` left a write region (``region``)."""
        return any(error is left for left in self.region_errors)

    @override
    def read(
        self, op: str, path: start_faults._PathArgument, dir_fd: int | None = None
    ) -> str | None:
        absolute = super().read(op, path, dir_fd)
        if absolute is not None and self.stepping:
            relative = self.relative(absolute)
            self.step_checked.add(relative)
            self.step_touched.add(relative)
            if not self.suspended:
                self.step_reads.add(relative)
        return absolute

    @override
    def write(
        self, op: str, path: start_faults._PathArgument, dir_fd: int | None = None
    ) -> str | None:
        absolute = self.where(path, dir_fd)
        if absolute is not None and self.stepping:
            self.step_touched.add(self.relative(absolute))
        return super().write(op, path, dir_fd)

    @override
    def wrote(self, op: str, absolute: str | None) -> None:
        super().wrote(op, absolute)
        if absolute is not None and self.stepping:
            self.step_writes.add(self.relative(absolute))

    def by_write(self, error: BaseException) -> bool:
        """Whether ``error`` was caused by one a real write met that only the attempt tells."""
        cause: BaseException | None = error
        while cause is not None:
            if any(
                cause is met and met.errno in start_faults._WRITE_ONLY for met in self.write_errors
            ):
                return True
            cause = cause.__cause__ or cause.__context__
        return False


@dataclasses.dataclass(frozen=True)
class _RegionMethod:
    """A method that runs as a region of ``recorder`` (``start_faults._Recorder.region``)."""

    recorder: start_faults._Recorder
    method: Callable[..., Any]

    def __get__(self, instance: object, owner: type | None = None) -> Callable[..., Any]:
        return functools.partial(self.recorder.region, self.method, instance)


# The steps at which the run reads only to decide its writes, and the predictions read only to
# check them: their reads are compared by the outcome of each fault
_REGIONS = (
    (state_dir_mod, "make_state_dir"),
    (state_dir_mod, "make_problem"),
    (engine_mod, "_remove_orphans"),
)
_METHOD_REGIONS = (
    (settle.StepWrites, "lock"),
    (settle._Settle, "_kept"),
    (settle._Settle, "_apply"),
)


def _helper_failed(
    recorder: _StepRecorder,
    failed: Callable[[str, Exception, skip.Decision | None], skip.Decision],
    stage_name: str,
    error: Exception,
    after: skip.Decision | None,
) -> skip.Decision:
    """``decision_inputs.failed_decision``, keeping ``error`` as ``stage_name``'s."""
    recorder.failures[stage_name] = error
    return failed(stage_name, error, after)


def _helper_refusing_step(
    refusals: list[BaseException], step: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """A start step (``state.open_state_database``, ``naming.register_use``), keeping in
    ``refusals`` each error it refuses with."""
    try:
        return step(*args, **kwargs)
    except BaseException as error:
        refusals.append(error)
        raise


@contextlib.contextmanager
def _helper_recording(recorder: _StepRecorder) -> Generator[None]:
    """``start_faults._recording``, with ``_REGIONS`` and ``_METHOD_REGIONS`` regions of
    ``recorder``, each failed step's error kept (``_helper_failed``) and each refusal of the
    start's state-database step and of its registration in the cache (``_helper_refusing_step``)."""
    with start_faults._recording(recorder), pytest.MonkeyPatch.context() as patch:
        for module, name in _REGIONS:
            patch.setattr(module, name, functools.partial(recorder.region, getattr(module, name)))
        for owner, name in _METHOD_REGIONS:
            patch.setattr(owner, name, _RegionMethod(recorder, getattr(owner, name)))
        patch.setattr(
            decision_inputs,
            "failed_decision",
            functools.partial(_helper_failed, recorder, decision_inputs.failed_decision),
        )
        patch.setattr(
            state_mod,
            "open_state_database",
            functools.partial(
                _helper_refusing_step, recorder.database_refusals, state_mod.open_state_database
            ),
        )
        patch.setattr(
            naming,
            "register_use",
            functools.partial(
                _helper_refusing_step, recorder.registration_refusals, naming.register_use
            ),
        )
        yield


# =============================================================================
# The modes
# =============================================================================


class _Ended(NamedTuple):
    """How one mode ended on its copy: its start (``start_faults._Outcome``: "started",
    "raised", "blocks", or "decided" for a mode with no start of the run's); each stage and
    mapped stage it decided after its start, by name; and the error that ended it there, by
    class and whole message, if one did. ``error`` is the error its start raised."""

    start: start_faults._Outcome
    stages: dict[str, tuple[object, ...]]
    raised: tuple[str, str] | None
    error: Exception | None = None


def _helper_text(text: str, recorder: _StepRecorder) -> str:
    """``text`` with the copy's root and its register entries named as in every copy."""
    return start_faults._helper_unkeyed(text.replace(recorder.root, "<root>"), recorder.entries)


def _helper_error(error: BaseException, recorder: _StepRecorder) -> tuple[str, str]:
    """``error`` by class and whole message, or the path a FIFO's open would wait at."""
    if isinstance(error, start_faults._Blocked):
        return ("blocks", recorder.relative(str(error)))
    return (type(error).__name__, _helper_text(str(error), recorder))


def _helper_raised(error: BaseException, recorder: _StepRecorder) -> start_faults._Outcome:
    """A start that ``error`` ended (``start_faults._Outcome``)."""
    if isinstance(error, start_faults._Blocked):
        return start_faults._Outcome("blocks", (recorder.relative(str(error)),))
    return start_faults._Outcome("raised", _helper_error(error, recorder))


def _helper_decided(
    outcome: object,
    reason: str,
    run_key: object,
    waits_on: Iterable[str],
    recorder: _StepRecorder,
) -> tuple[object, ...]:
    return ("decided", outcome, _helper_text(reason, recorder), run_key, tuple(waits_on))


def _helper_begin(
    root: pathlib.Path, pipeline: compose.Pipeline, recorder: _StepRecorder, *, writes: bool
) -> tuple[start_faults._Outcome, start.Start | None, Exception | None]:
    """``start.plan`` of every stage with ``writes``, as ``pivot repro`` starts, its reads the
    start's own (a region), then the steps begin: how it ended, and the plan or the error."""
    try:
        started = recorder.region(
            start.plan,
            pipeline,
            None,
            single_stage=False,
            force=False,
            on_error=OnError.FAIL,
            all_pipelines=False,
            allow_uncached_incremental=False,
            checkout_missing=False,
            resource_capacity={},
            cpu_capacity=2,
            cache_dir=root / _CACHE,
            writes=writes,
        )
    except Exception as error:  # noqa: BLE001 - each mode's error is compared whole
        return _helper_raised(error, recorder), None, error
    recorder.stepping = True
    detail = (started.execution_order, sorted(started.left_out), started.targets)
    return start_faults._Outcome("started", detail), started, None


def _helper_producers(info: registry.RegistryStageInfo, stages: Iterable[str]) -> set[str]:
    """The stages of ``stages`` whose outputs the stage ``info`` reads."""
    names = set(stages)
    return {ref.identity.producer for ref in info["deps"].values()} & names


def _helper_complete(
    name: str,
    settled: settle.Settled,
    state_dir: pathlib.Path,
    state_dbs: decision_inputs.StateDBs,
) -> None:
    """Complete a stage its settle cached as the engine completes it
    (``Engine._complete_stage``): its database writes, its file hashes and its written lock."""
    result = settled.result
    assert result is not None, "a cached stage has its result"
    writes, entries = engine_mod._deferred_writes_to_apply(result, no_commit=False)
    if writes is not None:
        state_dbs.write(state_dir).apply_deferred_writes(name, writes)
    entries = [*settled.file_hash_entries, *entries]
    if entries:
        state_mod.save_file_hashes(state_dir, entries, create=False)
    if "lock_written" in result and result["lock_written"]:
        lock.record_lock_written(name, state_dir)


def _helper_expand(
    name: str,
    pipeline: compose.Pipeline,
    map_run: engine_mod._MapRun,
    decided: decision_inputs.Producers,
    recorder: _StepRecorder,
) -> tuple[tuple[object, ...], list[str]]:
    """Expand mapped stage ``name`` as the engine does once its producer is cached
    (``Engine._expand_template``): the expansion step over the producer's decided result
    (``engine._read_map_keys``), the instances added (``expansion.add_instances``), then its
    orphans removed. How it ended, and the instances it added."""
    template = pipeline.get_template(name)
    source = template["source"]
    reached = expansion.plan_reached(
        template,
        functools.partial(engine_mod._read_map_keys, source, map_run, decided),
        keys_by_source=map_run.keys,
        checks=map_run.checks,
        foresee=None,
    )
    added = expansion.add_instances(pipeline, name, reached.planned)
    if isinstance(added, str):
        return ("refused", _helper_text(added, recorder)), []
    engine_mod._remove_orphans(template, map_run.keys[source], map_run)
    map_run.all_stages.update({stage: pipeline.get_stage(stage) for stage in added})
    map_run.stage_order.extend(added)
    return ("expanded", tuple(sorted(added))), added


def _helper_settle_all(
    root: pathlib.Path,
    pipeline: compose.Pipeline,
    started: start.Start,
    recorder: _StepRecorder,
    remote: run_cache.RemoteRef | None,
) -> tuple[dict[str, tuple[object, ...]], tuple[str, str] | None]:
    """The run's steps after its start, as the engine takes them
    (``Engine._orchestrate_execution``): each stage of the plan's order settled in the
    coordinator (``settle.settle_stage``) with the run's shared databases and producers, reading
    ``remote``'s rows, and completed as the engine completes it (``_helper_complete``), a region;
    each mapped stage expanded once its producer is cached (``_helper_expand``), its instances
    settled after it. The settle of a stage that must run sends it to no worker here, so no stage
    that reads its outputs is reached, nor one that reads a failed stage's: each stage settles
    that ``--keep-going`` would settle. Each stage and mapped stage reached, by name, and the
    error that ended the run, if one did."""
    default_state_dir = config.locate_state_dir()
    cache_dir = root / _CACHE
    spec = store_mod.StoreSpec(
        cache_dir=str(cache_dir / "files"),
        project_root=str(root),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
        checkout_modes=config.get_checkout_mode_order(),
    )
    templates = set(started.run_templates)
    map_run = engine_mod._MapRun(
        templates=templates,
        keys={},
        checks=started.checks,
        stage_order=list(started.stage_order),
        all_stages={name: info for name, info in started.stages.items() if name not in templates},
        committed_before={},
        capacities=started.capacities,
        store=started.store,
        cache_dir=cache_dir,
        default_state_dir=default_state_dir,
        project_root=root,
        no_commit=False,
        fail_fast=False,
    )
    producers = decision_inputs.Producers(store_mod.store_from_spec(spec).cache_dir)
    fingerprinting = threading.Lock()
    stop = threading.Event()
    ended = dict[str, tuple[object, ...]]()
    cached = set[str]()
    order = list(started.execution_order)
    state_dbs = decision_inputs.StateDBs()
    asker = undeclared.asker(root, store_mod.store_from_spec(spec), pipeline)
    try:
        for position, name in enumerate(order):
            if name in templates:
                if pipeline.get_template(name)["source"].producer not in cached:
                    continue
                ended[name], added = _helper_expand(name, pipeline, map_run, producers, recorder)
                order[position + 1 : position + 1] = added
                continue
            info = map_run.all_stages[name]
            if _helper_producers(info, map_run.all_stages) - cached:
                continue
            state_dir = registry.get_stage_state_dir(info, default_state_dir)
            request = settle.SettleRequest(
                prepare=functools.partial(
                    stage_code.prepare_held,
                    fingerprinting,
                    pipeline,
                    info,
                    overrides=started.overrides,
                    project_root=root,
                    foresee=None,
                    stop=stop,
                ),
                run_id="the-run",
                force=False,
                no_commit=False,
                project_root=root,
                state_dir=state_dir,
                store_spec=spec,
            )
            try:
                settled = settle.settle_stage(
                    name,
                    request,
                    cache_dir,
                    remote=remote,
                    remote_unreachable=threading.Event(),
                    producers=producers,
                    read_dbs=state_dbs,
                    asker=asker,
                )
            except Exception as error:  # noqa: BLE001 - the engine fails the stage with it
                recorder.failures[name] = error
                ended[name] = ("failed", *_helper_error(error, recorder))
                continue
            if settled.held is not None:
                settled.held.release()
            decision = settled.decision
            ended[name] = _helper_decided(
                decision.outcome, decision.reason, decision.run_key, decision.waits_on, recorder
            )
            if settled.result is None or settled.result["status"] != StageStatus.CACHED:
                continue
            if settled.produced is not None:
                producers.record(name, settled.produced, lock.get_stages_dir(state_dir))
            try:
                recorder.region(_helper_complete, name, settled, state_dir, state_dbs)
            except Exception as error:  # noqa: BLE001 - the engine fails the stage with it
                recorder.failures[name] = error
                ended[name] = ("failed", *_helper_error(error, recorder))
                continue
            cached.add(name)
    except Exception as error:  # noqa: BLE001 - an error that ends the run is compared whole
        recorder.failures[""] = error
        return ended, _helper_error(error, recorder)
    finally:
        state_dbs.close()
    return ended, None


def _helper_run_mode(
    root: pathlib.Path,
    recorder: _StepRecorder,
    *,
    pipeline_at: Callable[[pathlib.Path], compose.Pipeline] = _helper_pipeline,
) -> _Ended:
    """The run of the pipeline ``pipeline_at`` gives at ``root``: its start with its writes,
    then its steps (``_helper_settle_all``), reading the rows of the remote the project's config
    names (``cli_helpers.remote_run_cache_ref``), where it names one."""
    pipeline = pipeline_at(root)
    remote = cli_helpers.remote_run_cache_ref(None)
    with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
        outcome, started, error = _helper_begin(root, pipeline, recorder, writes=True)
        if started is None:
            return _Ended(outcome, {}, None, error)
        stages, raised = _helper_settle_all(root, pipeline, started, recorder, remote)
    return _Ended(outcome, stages, raised)


def _helper_walked(
    walked: status_mod.WalkResult, recorder: _StepRecorder
) -> dict[str, tuple[object, ...]]:
    """Each stage and mapped stage a walk decided, as ``_helper_settle_all`` names them."""
    stages = {
        name: _helper_decided(
            explanation["outcome"] if "outcome" in explanation else None,
            explanation["reason"],
            explanation["run_key"] if "run_key" in explanation else None,
            explanation["waits_on"] if "waits_on" in explanation else (),
            recorder,
        )
        for name, explanation in walked.explanations.items()
    }
    mapped = walked.mapped
    for name, instances in mapped["expanded"].items():
        stages[name] = ("expanded", tuple(sorted(instances)))
    for name in mapped["refused"]:
        stages[name] = ("refused", _helper_text(mapped["not_expanded"][name], recorder))
    return stages


def _helper_dry_mode(
    root: pathlib.Path,
    recorder: _StepRecorder,
    *,
    pipeline_at: Callable[[pathlib.Path], compose.Pipeline] = _helper_pipeline,
) -> _Ended:
    """``pivot repro --dry-run`` of the pipeline ``pipeline_at`` gives at ``root``: the start
    without writes, the walk of its plan, which writes nothing (``status.walk_plan``), reading
    the rows of the remote the run reads, and the removals of the instances no plan holds that the
    run makes (``status.removed_instances``, as ``cli.status.explained`` asks it)."""
    pipeline = pipeline_at(root)
    remote = cli_helpers.remote_run_cache_ref(None)
    with state_dir_mod.entry_invocation(pipeline.resolved_state_dirs):
        outcome, started, error = _helper_begin(root, pipeline, recorder, writes=False)
        if started is None:
            return _Ended(outcome, {}, None, error)
        try:
            walked = status_mod.walk_plan(pipeline, started, remote, force=False, writes=False)
            stages = _helper_walked(walked, recorder)
            status_mod.removed_instances(pipeline, walked)
        except Exception as raised:  # noqa: BLE001 - an error that ends it is compared whole
            return _Ended(outcome, {}, _helper_error(raised, recorder))
    return _Ended(outcome, stages, None)


def _helper_status_mode(
    root: pathlib.Path,
    recorder: _StepRecorder,
    *,
    pipeline_at: Callable[[pathlib.Path], compose.Pipeline] = _helper_pipeline,
) -> _Ended:
    """``pivot.api.stage_decisions`` of the pipeline ``pipeline_at`` gives at ``root``: the walk
    of status's silent start (``status.stage_decisions``), reading the rows of the remote the
    project's config names, each row by name as ``_helper_settle_all`` names it, a mapped stage
    it expanded by its instances' rows."""
    pipeline = pipeline_at(root)
    templates = pipeline.list_templates()
    recorder.stepping = True
    try:
        rows = status_mod.stage_decisions(
            pipeline, None, single_stage=False, force=False, remote_run_cache=None
        )
    except Exception as error:  # noqa: BLE001 - its refusal is compared whole
        return _Ended(_helper_raised(error, recorder), {}, None, error)
    stages = dict[str, tuple[object, ...]]()
    for row in rows:
        if row["stage"] in templates:
            kind = "refused" if row["outcome"] == "cannot_run" else "waits"
            stages[row["stage"]] = (kind, _helper_text(row["reason"], recorder))
        else:
            stages[row["stage"]] = _helper_decided(
                row["outcome"], row["reason"], row["run_key"], row["waits_on"], recorder
            )
    for name in templates:
        if name not in stages:
            prefix = f"{name}@"
            stages[name] = ("expanded", tuple(sorted(s for s in stages if s.startswith(prefix))))
    return _Ended(start_faults._Outcome("decided", ()), stages, None)


def _helper_checked(
    seen: dict[str, tuple[object, ...]],
    recorder: _StepRecorder,
    check: Callable[..., object],
    step: decision_inputs.Step,
    *args: Any,
    **kwargs: Any,
) -> object:
    """``commit._check``, keeping what it returns for ``step``'s stage: refused with a
    reason, left as it is, or recorded."""
    checked = check(step, *args, **kwargs)
    seen[step.name] = (
        ("refused", _helper_text(checked, recorder))
        if isinstance(checked, str)
        else ("left",)
        if checked is None
        else ("recorded",)
    )
    return checked


def _helper_refused(
    seen: dict[str, tuple[object, ...]],
    recorder: _StepRecorder,
    refused: Callable[[skip.Decision, Exception], str],
    decision: skip.Decision,
    error: Exception,
) -> str:
    """``commit._refused``, keeping the reason of the stage whose step failed."""
    reason = refused(decision, error)
    seen[decision.explanation["stage_name"]] = ("refused", _helper_text(reason, recorder))
    return reason


def _helper_commit_mode(root: pathlib.Path, recorder: _StepRecorder) -> _Ended:
    """``pivot commit`` of every stale stage (``commit.commit_stages``), each stage's step as it
    returns (``commit._check``, or ``commit._refused`` for a step that failed)."""
    pipeline = _helper_pipeline(root)
    seen = dict[str, tuple[object, ...]]()
    recorder.stepping = True
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            commit, "_check", functools.partial(_helper_checked, seen, recorder, commit._check)
        )
        patch.setattr(
            commit, "_refused", functools.partial(_helper_refused, seen, recorder, commit._refused)
        )
        try:
            commit.commit_stages(pipeline, None)
        except Exception as error:  # noqa: BLE001 - an error that ends it is compared whole
            return _Ended(
                start_faults._Outcome("decided", ()), seen, _helper_error(error, recorder)
            )
    return _Ended(start_faults._Outcome("decided", ()), seen, None)


# =============================================================================
# Comparing the modes
# =============================================================================


class _Ran(NamedTuple):
    ended: _Ended
    recorder: _StepRecorder


def _helper_mode(
    project: pathlib.Path,
    where: pathlib.Path,
    mode: Callable[[pathlib.Path, _StepRecorder], _Ended],
    *,
    fault: Callable[[pathlib.Path], tuple[str, ...]] | None = None,
    write_faults: dict[str, int] | None = None,
) -> _Ran:
    """``mode`` on a fresh copy of ``project`` at ``where``, with ``fault`` made there first (it
    returns the directories it mounts read-only) and ``write_faults`` (by path relative to the
    root) at its writes. An error entering the project or loading its pipeline, which every
    command meets before its start, ends the mode as a start that raised it."""
    shutil.copytree(project, where, symlinks=True, copy_function=shutil.copy)
    entries = start_faults._helper_entries(where)
    read_only = fault(where) if fault is not None else ()
    recorder = _StepRecorder(
        str(where),
        entries,
        read_only=tuple(str(where / path) for path in read_only),
        write_faults={
            str(where / start_faults._helper_keyed(path, entries)): number
            for path, number in (write_faults or {}).items()
        },
    )
    with _helper_recording(recorder):
        try:
            with start_faults._helper_in(where):
                ended = mode(where, recorder)
        except Exception as error:  # noqa: BLE001 - each mode's error is compared whole
            ended = _Ended(_helper_raised(error, recorder), {}, None, error)
    return _Ran(ended, recorder)


def _helper_sources(pipeline: compose.Pipeline) -> set[str]:
    """The stages that read no stage's output: ``pivot commit`` hashes the same disk for them
    that the run's settle reads, where a stage that reads a producer's outputs takes its
    producer's decided result in the run and the disk in a commit. But test/_helper_remote,
    whose outputs the run restores from the remote's row, which a commit never reads."""
    stages = pipeline.list_stages()
    return {
        name
        for name in stages
        if name != _REMOTE_STAGE and not _helper_producers(pipeline.get_stage(name), stages)
    }


def _helper_as_committed(decided: tuple[object, ...]) -> tuple[object, ...]:
    """What ``pivot commit``'s step gives a stage the run's settle decided as ``decided``."""
    match decided:
        case ("decided", "cannot_run", reason, _, _):
            return ("refused", reason)
        case ("decided", "skip" | "restore", _, _, _):
            return ("left",)
        case _:
            return ("recorded",)


class _Compared(NamedTuple):
    """Each way a prediction departs from the run, with each mode's end (None for a mode not
    taken)."""

    departures: list[str]
    run: _Ran
    dry: _Ran | None
    status: _Ran | None
    commit: _Ran | None


# The modes held to the run, by name
_PREDICTED_MODES = ("dry", "status", "commit")


def _helper_compare(
    project: pathlib.Path,
    scratch: pathlib.Path,
    fault: Callable[[pathlib.Path], tuple[str, ...]] | None = None,
    modes: tuple[str, ...] = _PREDICTED_MODES,
) -> _Compared:
    """The run's steps and each prediction's of ``modes`` (of ``_PREDICTED_MODES``) on copies of
    ``project`` under ``fault`` (``_helper_departures``)."""
    run = _helper_mode(project, scratch / "run", _helper_run_mode, fault=fault)
    taken = {
        name: _helper_mode(project, scratch / name, mode, fault=fault)
        for name, mode in (
            ("dry", _helper_dry_mode),
            ("status", _helper_status_mode),
            ("commit", _helper_commit_mode),
        )
        if name in modes
    }
    start_faults._helper_discard(scratch / "run", *(scratch / name for name in taken))
    sources = _helper_sources(_helper_pipeline(project))
    dry, status, committed = (taken.get(name) for name in _PREDICTED_MODES)
    departures = _helper_departures(run, dry, status, committed, sources)
    return _Compared(departures, run, dry, status, committed)


def _helper_run_end(raised: tuple[str, str]) -> start_faults._Outcome:
    """How a prediction ends that meets ``raised``, the error that ended the run's steps
    (``_Ended.raised``), as a start ends (``_helper_raised``): it waits at the same FIFO, or
    raises the same error."""
    if raised[0] == "blocks":
        return start_faults._Outcome("blocks", raised[1:])
    return start_faults._Outcome("raised", raised)


def _helper_departures(
    run: _Ran, dry: _Ran | None, status: _Ran | None, committed: _Ran | None, sources: set[str]
) -> list[str]:
    """How each prediction taken (not None) departs from the run under one fault: each stage and
    mapped stage the run reaches ends alike in the dry run and in status; a stage of commit's
    that reads no stage's output (``sources``) as the run's settle gives it
    (``_helper_as_committed``), but where the run's error came from a write region of its own (an
    artifact lock, an apply), which commit does not have; an error that ends the run ends the
    dry run alike, and status too where status meets it; and the dry run writes nothing (the
    module docstring). Where the run's start refuses, only the dry run's start is compared
    (``test_start_writes_agree`` makes those faults); a failure only a write tells is the run's
    own."""
    departures = list[str]()
    if dry is not None and dry.recorder.writes:
        departures.append(f"the dry run wrote {dry.recorder.writes}")
    if dry is not None and dry.ended.start != run.ended.start:
        if run.ended.error is None or not run.recorder.by_write(run.ended.error):
            departures.append(f"start: run {run.ended.start}, dry run {dry.ended.start}")
        return departures
    if run.ended.start.kind != "started":
        return departures
    failures = run.recorder.failures
    own = {name for name, error in failures.items() if run.recorder.by_write(error)}
    regions = {name for name, error in failures.items() if run.recorder.in_region(error)}
    raised = run.ended.raised
    if raised is not None:
        if dry is not None and "" not in own and dry.ended.raised != raised:
            departures.append(f"the end: run {raised}, dry run {dry.ended.raised}")
        ended = _helper_run_end(raised)
        if (
            status is not None
            and status.ended.start.kind != "decided"
            and status.ended.start != ended
        ):
            departures.append(f"the end: run {raised}, status {status.ended.start}")
        return departures
    if dry is not None and dry.ended.raised is not None:
        departures.append(f"the end: run None, dry run {dry.ended.raised}")
    if status is not None and status.ended.start.kind != "decided":
        departures.append(f"status refused {status.ended.start}, the run started")
    for name, ran in run.ended.stages.items():
        if name in own:
            continue
        for label, other in (("dry run", dry), ("status", status)):
            if other is None:
                continue
            found = other.ended.stages.get(name)
            if found != ran:
                departures.append(f"{name}: run {ran}, {label} {found}")
        if (
            committed is not None
            and name in sources
            and name not in regions
            and ran[0] == "decided"
        ):
            found = committed.ended.stages.get(name)
            if found != _helper_as_committed(ran):
                departures.append(f"{name}: run {ran}, commit {found}")
    return departures


def _helper_cases(project: pathlib.Path, fault_free: _Compared) -> list[tuple[str, str]]:
    """Each (fault of ``start_faults._FAULTS``, path relative to the root) to make, each path
    judged as the modes start from it: a read-only mount at each directory a mode touches in its
    steps; any other fault at each path the run reads outside the write regions, or a prediction
    or commit reads, in its steps. A path only the run's writes and its reads to decide them
    touch meets only what the write tells
    (``test_a_fault_only_the_write_tells_is_the_runs_own_in_its_steps``)."""
    run, dry, status, commit = fault_free.run, fault_free.dry, fault_free.status, fault_free.commit
    assert dry is not None and status is not None and commit is not None, "every mode ran"
    recorders = [run.recorder, dry.recorder, status.recorder, commit.recorder]
    read = set[str]().union(
        run.recorder.step_reads,
        commit.recorder.step_reads,
        dry.recorder.step_checked,
        status.recorder.step_checked,
    )
    touched = set[str]().union(*(recorder.step_touched for recorder in recorders)) - {"."}
    return sorted(
        (name, relative)
        for relative in touched
        for name, made in start_faults._FAULTS.items()
        if start_faults._helper_kind(project / relative) in made.on
        and (relative in read or name == "read_only_mount")
    )


def _helper_fault_free(project: pathlib.Path, scratch: pathlib.Path) -> _Compared:
    """The modes without a fault: they agree, every stage the run reaches is cached, the mapped
    stage expands over the keys a and b, test/_helper_row is restored from its local row and
    test/_helper_remote from the remote's row."""
    compared = _helper_compare(project, scratch)
    assert compared.departures == [], "\n".join(compared.departures)
    stages = compared.run.ended.stages
    assert stages[_MAPPED] == ("expanded", (f"{_MAPPED}@a", f"{_MAPPED}@b")), stages
    outcomes = {name: ended[1] for name, ended in stages.items() if ended[0] == "decided"}
    assert (outcomes.pop(_ROW_STAGE), outcomes.pop(_REMOTE_STAGE)) == ("run_cache",) * 2, stages
    assert set(outcomes.values()) == {"skip"}, stages
    assert {_WHOLE, f"{_MAPPED}@a", f"{_MAPPED}@b"} <= outcomes.keys(), stages
    return compared


class _Baseline(NamedTuple):
    """The project the faults are made in, the modes without a fault on copies of it, and the
    remote that holds test/_helper_remote's row."""

    project: pathlib.Path
    fault_free: _Compared
    remote: buckets.Remote


@pytest.fixture(scope="module")
def baseline_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[tuple[pathlib.Path, list[_Baseline]]]:
    """The module's directory for ``baseline``, and the one baseline made there once made."""
    root = tmp_path_factory.mktemp("step-writes")
    yield root, list[_Baseline]()
    owner_access.restore_owner_access(root)


@pytest.fixture
def baseline(
    baseline_store: tuple[pathlib.Path, list[_Baseline]],
    moto_services: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> _Baseline:
    """``_helper_project`` and the modes without a fault (``_helper_fault_free``), made once for
    the module, by the first test that asks for them, with its remote a fresh bucket on the
    in-process moto server, which this process's environment reaches for the test; each test
    makes its faults on copies of the project in a directory of its own. A test's own fixtures
    make it, not a module-scoped one: conftest records this module's rewritten source for each
    test (``_record_assertion_rewritten_test_source``), and before that record pivot trusts none
    of the stages defined here, so it would reuse none."""
    root, made = baseline_store
    remote = made[0].remote if made else buckets.s3_bucket(moto_services["s3"]).remote
    for name, value in remote.env.items():
        monkeypatch.setenv(name, value)
    if not made:
        project = _helper_project(root / "project", remote.url)
        made.append(_Baseline(project, _helper_fault_free(project, root), remote))
    return made[0]


# =============================================================================
# The faults a read shows
# =============================================================================

# The faults made at test/_helper_remote's restore target, its output or that output's
# directory, where the run fails the stage's step after its ``run_cache`` decision
_ROW_RESTORE_FAULTS = frozenset(
    {"read_only_mount", "file_for_directory", "gone_below_unwritable", "symlink_loop"}
)


def _helper_row_failed(run: _Ran) -> bool:
    """Whether ``run`` decided test/_helper_remote ``run_cache`` and its step then failed."""
    ended = run.ended.stages.get(_REMOTE_STAGE)
    decided = ended is not None and ended[:2] == ("decided", "run_cache")
    return decided and _REMOTE_STAGE in run.recorder.failures


def _helper_row_restore_cases(
    project: pathlib.Path, cases: Iterable[tuple[str, str]]
) -> list[tuple[str, str]]:
    """The cases of ``cases`` that make a fault of ``_ROW_RESTORE_FAULTS`` at test/_helper_remote's
    output in the project at ``project``, or at that output's directory."""
    pipeline = _helper_pipeline(project)
    workspace = store_mod.WorkspaceStore(
        project_root=project, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
    )
    output = workspace.resolve_display_path(pipeline.get_stage(_REMOTE_STAGE)["outs"][0])
    at = {str(path.relative_to(project)) for path in (output, output.parent)}
    return [case for case in cases if case[0] in _ROW_RESTORE_FAULTS and case[1] in at]


_FULL = list(start_faults._FAULTS)

# Each fault runs in the normal test job too, at its paths of the covering set
_CASES = helpers.seeded_cases(_FULL, _FULL)

# The faults of the range PIVOT_DIFFERENTIAL_SEEDS names, which are made at each path
_SEEDED = helpers.seeded_cases(_FULL, [])


def _helper_modes(fault: str, index: int) -> tuple[str, ...]:
    """The modes held to the run at the ``index``-th path ``fault`` is made at: each of
    ``_PREDICTED_MODES`` for a fault of the range ``PIVOT_DIFFERENTIAL_SEEDS`` names, else one,
    taken in turn from the place of ``fault`` in ``_FULL``, so each mode meets each fault made
    at as many paths as there are modes."""
    if fault in _SEEDED:
        return _PREDICTED_MODES
    return (_PREDICTED_MODES[(_FULL.index(fault) + index) % len(_PREDICTED_MODES)],)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize("fault", _CASES)
def test_each_step_ends_as_the_runs_under_each_read_fault(
    tmp_path: pathlib.Path, baseline: _Baseline, fault: str
) -> None:
    """Under ``fault``, made at each path a mode reads (or, for a read-only mount, touches) in its
    steps (``start_faults._helper_to_make``: unless ``fault`` is of the range
    ``PIVOT_DIFFERENTIAL_SEEDS`` names, its paths of one covering set), each stage and mapped
    stage the run reaches ends alike in each mode the path takes (``_helper_modes``): the dry
    run, status and, for a stage that reads no stage's output, ``pivot commit``'s step (the
    module docstring). Each fault of ``_ROW_RESTORE_FAULTS``, each one a fault of
    ``start_faults._FAULTS``, fails test/_helper_remote's step after its decision from the
    remote's row at one path at least."""
    unknown = _ROW_RESTORE_FAULTS - set(start_faults._FAULTS)
    assert unknown == set(), f"{sorted(unknown)} are no faults of start_faults._FAULTS"
    project = baseline.project
    every = _helper_cases(project, baseline.fault_free)
    kept = _helper_row_restore_cases(project, every)
    made = start_faults._helper_to_make(every, kept, whole=fault in _SEEDED)
    cases = [relative for name, relative in made if name == fault]
    departures = list[str]()
    row_failed = list[str]()
    for index, relative in enumerate(cases):
        made = functools.partial(start_faults._helper_at, start_faults._FAULTS[fault], relative)
        compared = _helper_compare(project, tmp_path, made, _helper_modes(fault, index))
        departures.extend(
            f"{fault} at {relative}: {departure}" for departure in compared.departures
        )
        if _helper_row_failed(compared.run):
            row_failed.append(relative)
    assert cases != [], f"{fault} was made"
    reached = fault not in _ROW_RESTORE_FAULTS or row_failed != []
    assert reached, f"no case of {fault} fails {_REMOTE_STAGE} after its run_cache decision"
    assert departures == [], "\n".join(departures)


# =============================================================================
# The faults only the attempted write tells
# =============================================================================


# A write of the restore from test/_helper_row's local row: its failure fails that stage's step
# after its `run_cache` decision, whichever paths the covering set takes
_PINNED_WRITE = ("ENOSPC", "data/test/_helper_row.txt")


def _helper_dry_at(index: int, *, whole: bool) -> bool:
    """Whether the ``index``-th write-only case takes the dry run: each one where ``whole``,
    else every other one, from the first."""
    return whole or index % 2 == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
def test_a_fault_only_the_write_tells_is_the_runs_own_in_its_steps(
    tmp_path: pathlib.Path, baseline: _Baseline
) -> None:
    """``ENOSPC`` and ``EIO`` at each path the run writes in its steps (an artifact lock, a
    restore's output, the lock a row restore writes, the completion's database): each is the
    run's own failure, recorded in ``own``, and the dry run, which makes no such write, ends as
    it ends without it, where it is taken: at every case under ``PIVOT_DIFFERENTIAL_SEEDS``, else
    at every other case (``_helper_dry_at``). ``_PINNED_WRITE`` is made in every run: the run
    fails test/_helper_row with it, keeping its outcome and run key, and ends each other stage
    as without it."""
    project, fault_free = baseline.project, baseline.fault_free
    fault_free_dry = fault_free.dry
    assert fault_free_dry is not None, "the fault-free dry run ran"
    own = dict[tuple[str, str], _Ended]()
    written = fault_free.run.recorder.step_writes
    whole = helpers.seeded_range() is not None
    for index, (name, relative) in enumerate(
        start_faults._helper_to_make(
            start_faults._helper_write_cases(written), [_PINNED_WRITE], whole=whole
        )
    ):
        faults = {relative: start_faults._WRITE_ONLY_BY_NAME[name]}
        run = _helper_mode(project, tmp_path / "run", _helper_run_mode, write_faults=faults)
        start_faults._helper_discard(tmp_path / "run")
        if run.recorder.faulted:
            own[name, relative] = run.ended
        if not _helper_dry_at(index, whole=whole):
            continue
        dry = _helper_mode(project, tmp_path / "dry", _helper_dry_mode, write_faults=faults)
        start_faults._helper_discard(tmp_path / "dry")
        assert dry.ended == fault_free_dry.ended, (relative, name)
        assert dry.recorder.faulted == []
    _, outcome, _, run_key, waits_on = fault_free.run.ended.stages[_ROW_STAGE]
    reason = f"{os.strerror(errno.ENOSPC)}: <root>/{_PINNED_WRITE[1]}"
    assert _PINNED_WRITE in own, own
    ended = own[_PINNED_WRITE]
    assert (ended.start, ended.stages, ended.raised) == (
        fault_free.run.ended.start,
        {
            **fault_free.run.ended.stages,
            _ROW_STAGE: ("decided", outcome, reason, run_key, waits_on),
        },
        None,
    ), ended


# =============================================================================
# A producer whose apply fails after its decision
# =============================================================================

_MAKE = "test/_helper_make"
_USE = "test/_helper_use"


@compose.stage
def _helper_make(raw: str) -> str:
    return raw.upper()


@compose.stage
def _helper_use(made: str) -> str:
    return made + "!"


def _helper_make_use_pipeline(root: pathlib.Path) -> compose.Pipeline:
    """test/_helper_make reads ``_ROW`` and writes the one file test/_helper_use reads."""
    with compose.Pipeline("test", root=root) as pipeline:
        _helper_use(_helper_make(pipeline.input(_ROW, path=_ROW, t=str)))
    return pipeline


def _helper_made(root: pathlib.Path) -> pathlib.Path:
    """test/_helper_make's output in the project at ``root``."""
    pipeline = _helper_make_use_pipeline(root)
    workspace = store_mod.WorkspaceStore(
        project_root=root, pipeline_name=pipeline.name, input_bindings=pipeline.input_bindings
    )
    return workspace.resolve_display_path(pipeline.get_stage(_MAKE)["outs"][0])


def _helper_make_use_project(root: pathlib.Path) -> pathlib.Path:
    """Both stages of ``_helper_make_use_pipeline`` committed (``commit.commit_stages``) over the
    outputs their run writes, then test/_helper_make's output edited by hand: its lock matches,
    so the run restores that output from the cache, and test/_helper_use's lock matches its
    producer's lock."""
    (root / _ROW).parent.mkdir(parents=True)
    (root / ".pivot").mkdir()
    (root / ".git").mkdir()
    (root / _ROW).write_text("first")
    root = root.resolve()
    with start_faults._helper_in(root):
        pipeline = _helper_make_use_pipeline(root)
        for name in pipeline.list_stages():
            pipeline.ensure_fingerprint(name)
        _helper_write_outputs(root, pipeline, pipeline.list_stages(), "first")
        committed, failed = commit.commit_stages(pipeline, None)
        assert (sorted(committed), failed) == ([_MAKE, _USE], []), committed
        made = _helper_made(root)
        made.unlink()
        made.write_text("edited by hand")
    return root


def _helper_unreadable_made(where: pathlib.Path) -> tuple[str, ...]:
    """Take this user's read of the cache object of test/_helper_make's locked output in the copy
    at ``where``, which every checkout mode opens to restore it; nothing is mounted read-only."""
    cache_dir = where / _CACHE / "files"
    lock_data = lock.StageLock(_MAKE, lock.get_stages_dir(where / ".pivot")).read(
        cache_dir=cache_dir, foresee=None
    )
    assert lock_data is not None, "test/_helper_make is committed"
    (locked,) = lock_data["output_hashes"].values()
    cache.get_cache_path(cache_dir, locked["hash"]).chmod(0)
    return ()


def _helper_mounted_made(where: pathlib.Path) -> tuple[str, ...]:
    """The directory of test/_helper_make's output in the copy at ``where``, mounted read-only."""
    return (str(_helper_made(where).parent.relative_to(where)),)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
@pytest.mark.parametrize(
    ("fault", "number"),
    [
        pytest.param(_helper_unreadable_made, errno.EACCES, id="unreadable-object"),
        pytest.param(_helper_mounted_made, errno.EROFS, id="read-only-mount"),
    ],
)
def test_a_producer_whose_restore_fails_after_its_decision_ends_alike_with_its_consumer(
    tmp_path: pathlib.Path, fault: Callable[[pathlib.Path], tuple[str, ...]], number: int
) -> None:
    """test/_helper_make is decided ``restore``, its output edited by hand, and its restore then
    fails with ``number``: this user cannot read the cache object of its locked version, or its
    output's directory is a read-only mount. The run's settle fails it with that error, keeping
    its outcome and run key, and settles no stage that reads its output: test/_helper_use is
    blocked. The dry run, which writes nothing, and status end test/_helper_make alike, with the
    same error, and name test/_helper_use waiting on it, with no run key."""
    project = _helper_make_use_project(tmp_path / "project")
    made = _helper_make_use_pipeline

    run = _helper_mode(
        project,
        tmp_path / "run",
        functools.partial(_helper_run_mode, pipeline_at=made),
        fault=fault,
    )
    dry = _helper_mode(
        project,
        tmp_path / "dry",
        functools.partial(_helper_dry_mode, pipeline_at=made),
        fault=fault,
    )
    status = _helper_mode(
        project,
        tmp_path / "status",
        functools.partial(_helper_status_mode, pipeline_at=made),
        fault=fault,
    )

    ran = run.ended.stages
    assert run.ended.raised is None, run.ended
    assert list(ran) == [_MAKE], ran
    kind, outcome, _, run_key, waits_on = ran[_MAKE]
    assert (kind, outcome, waits_on) == ("decided", "restore", ()), ran
    assert isinstance(run_key, str), ran
    (failed,) = run.recorder.failures.items()
    assert failed[0] == _MAKE, run.recorder.failures
    assert isinstance(failed[1], OSError) and failed[1].errno == number, failed
    assert not dry.recorder.writes, dry.recorder.writes
    assert (dry.ended.start, dry.ended.raised) == (run.ended.start, None), dry.ended
    assert status.ended.start == start_faults._Outcome("decided", ()), status.ended
    for predicted in (dry, status):
        stages = predicted.ended.stages
        assert stages[_MAKE] == ran[_MAKE], stages
        assert (stages[_USE][1], stages[_USE][3], stages[_USE][4]) == ("waits", None, (_MAKE,))


# =============================================================================
# Status's silent start
# =============================================================================


def _helper_silent_reads(project: pathlib.Path, where: pathlib.Path) -> _StepRecorder:
    """The reads of status's silent start alone (``start.decision_plan``) on a copy of
    ``project`` at ``where``."""
    shutil.copytree(project, where, symlinks=True, copy_function=shutil.copy)
    recorder = _StepRecorder(str(where), start_faults._helper_entries(where))
    with _helper_recording(recorder), start_faults._helper_in(where):
        pipeline = _helper_pipeline(where)
        recorder.stepping = True
        start.decision_plan(pipeline, None, single_stage=False, force=False)
    start_faults._helper_discard(where)
    return recorder


def _helper_silent_cases(project: pathlib.Path, silent: _StepRecorder) -> list[tuple[str, str]]:
    """Each (fault of ``start_faults._FAULTS``, path relative to the root) to make at the reads
    of status's silent start (``_helper_silent_reads``): each fault a read shows at each path it
    reads, and a read-only mount at each directory it touches."""
    return sorted(
        (name, relative)
        for relative in silent.step_touched - {"."}
        for name, fault in start_faults._FAULTS.items()
        if start_faults._helper_kind(project / relative) in fault.on
        and (relative in silent.step_checked or name == "read_only_mount")
    )


def _helper_silent_departures(run: _Ran, status: _Ran) -> list[str]:
    """How status departs from the run under one fault of its silent start: where the run's
    start refuses, status refuses with the same error or names it the ``cannot_run`` reason of a
    stage; where the run starts, status ends with the error that ends the run's steps, if one
    does (``_helper_run_end``), or decides each stage the run reaches alike."""
    if run.ended.start.kind == "started":
        raised = run.ended.raised
        if status.ended.start.kind != "decided":
            if raised is not None and status.ended.start == _helper_run_end(raised):
                return []
            ended = "" if raised is None else f" and its steps ended {raised}"
            return [f"status refused {status.ended.start}, the run started{ended}"]
        return [
            f"{name}: run {ran}, status {status.ended.stages.get(name)}"
            for name, ran in run.ended.stages.items()
            if status.ended.stages.get(name) != ran
        ]
    if status.ended.start == run.ended.start:
        return []
    error = run.ended.error
    if error is not None:
        reason = _helper_text(decision_inputs.failed_reason(error), run.recorder)
        named = ("decided", "cannot_run", reason, None, ())
        if named in status.ended.stages.values():
            return []
    return [f"run {run.ended.start}, status {status.ended.start} {status.ended.stages}"]


# A fault of status's silent start that refuses the run's start and status's with one error,
# whichever paths the covering set takes
_PINNED_REFUSAL = ("directory_for_file", "params.yaml")

# A fault of status's silent start that the run starts under, whichever paths the covering set
# takes: the run's expansion of test/_helper_cut and status's walk wait at one FIFO, the one the
# listing of test/_helper_plan's output leads to
_PINNED_END = ("symlink_to_fifo", ".pivot/stages/test/_helper_plan=.listing")
_PINNED_SILENT = [_PINNED_REFUSAL, _PINNED_END]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads and writes whatever the modes")
def test_status_starts_silently_as_the_run_starts_under_each_read_fault(
    tmp_path: pathlib.Path, baseline: _Baseline
) -> None:
    """Under each fault a read shows, made at each path status's silent start
    (``start.decision_plan``) reads, and a read-only mount at each directory it touches
    (``start_faults._helper_to_make``: in the normal test job, a covering set of them), status
    ends as the run's start refuses it, or as an error that ends the run's steps ends them, or
    each stage the run reaches ends alike (``_helper_silent_departures``). ``_PINNED_SILENT`` is
    made in every run: at ``_PINNED_REFUSAL`` both refuse with the error of reading a directory
    as params.yaml, and at ``_PINNED_END`` the run starts and both wait at that FIFO."""
    project = baseline.project
    silent = _helper_silent_reads(project, tmp_path / "silent")
    cases = start_faults._helper_to_make(
        _helper_silent_cases(project, silent),
        _PINNED_SILENT,
        whole=helpers.seeded_range() is not None,
    )
    departures = list[str]()
    starts = dict[tuple[str, str], tuple[start_faults._Outcome, start_faults._Outcome]]()
    run_ends = dict[tuple[str, str], tuple[str, str] | None]()
    for name, relative in cases:
        made = functools.partial(start_faults._helper_at, start_faults._FAULTS[name], relative)
        run = _helper_mode(project, tmp_path / "run", _helper_run_mode, fault=made)
        status = _helper_mode(project, tmp_path / "status", _helper_status_mode, fault=made)
        start_faults._helper_discard(tmp_path / "run", tmp_path / "status")
        starts[name, relative] = (run.ended.start, status.ended.start)
        run_ends[name, relative] = run.ended.raised
        error = run.ended.error
        if error is not None and any(
            error is refusal
            for refusal in (*run.recorder.database_refusals, *run.recorder.registration_refusals)
        ):
            # Status and stage_decisions take none of the start's refusals, and its
            # state-database step's (an existing database this user cannot write or read) and
            # its registration in the cache (a cache this user cannot register in) are two:
            # there they name each stage as `decide` does. A state directory or database that
            # cannot be made fails at the state-directory check every surface makes first, which
            # stays compared
            continue
        departures.extend(
            f"{name} at {relative}: {departure}"
            for departure in _helper_silent_departures(run, status)
        )
    unread = f"[Errno {errno.EISDIR}] {os.strerror(errno.EISDIR)}: '<root>/params.yaml'"
    refusal = start_faults._Outcome(
        "raised", ("ParamsError", f"Failed to read <root>/params.yaml: {unread}")
    )
    assert starts.get(_PINNED_REFUSAL) == (refusal, refusal), starts
    wait = _PINNED_END[1]
    pinned_start, pinned_status = starts[_PINNED_END]
    assert (pinned_start.kind, run_ends[_PINNED_END], pinned_status) == (
        "started",
        ("blocks", wait),
        start_faults._Outcome("blocks", (wait,)),
    ), (starts[_PINNED_END], run_ends[_PINNED_END])
    assert departures == [], "\n".join(departures)


# =============================================================================
# The fixed cases
# =============================================================================


def test_step_writes_fixed_cases_cover_every_path_and_fault(
    tmp_path: pathlib.Path, baseline: _Baseline
) -> None:
    """A set ``PIVOT_DIFFERENTIAL_SEEDS`` names faults of ``_FULL``. The covering sets the normal
    test job makes hold, of the faults the steps' reads show, each fault of
    ``start_faults._FAULTS`` and one at each path, each fault of ``_ROW_RESTORE_FAULTS`` at
    test/_helper_remote's output or its directory among them, and between them each mode held to
    the run (``_helper_modes``); of the write-only faults, each and one at each path the run
    writes in its steps, ``_PINNED_WRITE`` among them, each fault with the dry run at one path at
    least (``_helper_dry_at``); and of status's silent start, each fault and one at each path,
    ``_PINNED_SILENT`` among them."""
    outside = helpers.seeded_range_outside(_FULL)
    assert outside is None, outside
    project, fault_free = baseline.project, baseline.fault_free
    every = _helper_cases(project, fault_free)
    kept = _helper_row_restore_cases(project, every)
    made = start_faults._helper_covering(every, kept)
    written = fault_free.run.recorder.step_writes
    writes = start_faults._helper_write_cases(written)
    made_writes = start_faults._helper_covering(writes, [_PINNED_WRITE])
    silent = _helper_silent_cases(project, _helper_silent_reads(project, tmp_path / "silent"))
    made_silent = start_faults._helper_covering(silent, _PINNED_SILENT)

    assert {name for name, _ in made} == set(start_faults._FAULTS)
    assert {relative for _, relative in made} == {relative for _, relative in every}
    assert {name for name, _ in kept} == _ROW_RESTORE_FAULTS
    assert _PINNED_WRITE in writes
    assert {name for name, _ in made_writes} == set(start_faults._WRITE_ONLY_BY_NAME)
    assert {relative for _, relative in made_writes} == written
    assert set(_PINNED_SILENT) <= set(silent), silent
    assert {name for name, _ in made_silent} == {name for name, _ in silent}
    assert {relative for _, relative in made_silent} == {relative for _, relative in silent}
    paths = {fault: [relative for name, relative in made if name == fault] for fault in _FULL}
    assert {
        mode
        for fault, relatives in paths.items()
        for index in range(len(relatives))
        for mode in _helper_modes(fault, index)
    } == set(_PREDICTED_MODES)
    dried = {
        name for index, (name, _) in enumerate(made_writes) if _helper_dry_at(index, whole=False)
    }
    assert dried == set(start_faults._WRITE_ONLY_BY_NAME), made_writes
