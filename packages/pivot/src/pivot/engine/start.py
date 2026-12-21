from __future__ import annotations

import contextlib
import dataclasses
import logging
from typing import TYPE_CHECKING, NamedTuple

from pivot import (
    config,
    discovery,
    display,
    exceptions,
    expansion,
    fingerprint,
    incremental_checks,
    orphans,
    parameters,
    project,
    registry,
    resources,
)
from pivot import state_dir as state_dir_mod
from pivot.engine import graph as engine_graph
from pivot.executor import core as executor_core
from pivot.storage import cache, lock, member_skip, naming, ownership, track, workspace
from pivot.storage import state as state_mod
from pivot.storage import store as store_mod
from pivot.types import OnError

if TYPE_CHECKING:
    import pathlib
    import threading
    from collections.abc import Callable, Mapping

    from networkx import DiGraph

    from pivot.registry import PipelineLike, RegistryStageInfo

_logger = logging.getLogger(__name__)

RELOAD_THE_SESSION = (
    "Save .pivot/config.yaml or pipeline.py to reload the pipeline, or start the session again"
)
"""The remedy a watch or serve session gives for a pipeline its state no longer matches."""


class Start(NamedTuple):
    """The plan a run starts with (``plan``). An empty ``execution_order`` runs nothing."""

    found: executor_core.MissingTrackedFiles
    """The missing tracked files the run keeps going with, and those the ``--checkout-missing``
    restore brings back, with what it makes inside each: a prediction decides them as present,
    and the run has restored them."""
    stages: dict[str, RegistryStageInfo]
    """The stages and mapped stages (templates) of the run's graph that it keeps."""
    leave_out: bool
    """The run is in leave-out mode (``engine.graph.is_leave_out_mode``): it leaves out each
    stage with a missing input."""
    left_out: dict[str, exceptions.DependencyNotFoundError]
    """Each stage and template the run leaves out for a missing input (leave-out mode)."""
    targets: list[str]
    """The targets as given, those the run keeps in leave-out mode: its history records them."""
    left_out_targets: dict[str, exceptions.DependencyNotFoundError]
    """Each target the run leaves out, as given, with its cause (leave-out mode)."""
    store: store_mod.WorkspaceStore
    graph: DiGraph[str]
    """The bipartite graph of the stages and templates the run keeps."""
    stage_dag: DiGraph[str]
    execution_order: list[str]
    """The stages and templates the run reaches, in its order; none when it runs nothing."""
    run_templates: list[str]
    """The templates of ``execution_order``, which the run expands."""
    stage_order: list[str]
    """The stages of ``execution_order``."""
    stage_resources: dict[str, dict[str, int]]
    capacities: dict[str, int]
    overrides: parameters.ParamsOverrides
    checks: expansion.InstanceChecks
    """What the run checks each template's instances against when it expands it."""
    old_instances: dict[str, str]
    """Each instance a stage of ``stage_order`` keeps from when it was mapped, with that stage
    (``orphans.old_instances``): the run removes each before any stage, and ``pivot run
    --dry-run`` names each; none where the run removes nothing (``removes``), nor where the plan
    refuses (``refusal``)."""
    no_commit: bool
    """The run commits nothing (``--no-commit``): its expansion reads a producer's keys from the
    workspace (``expansion.workspace_keys``)."""
    removes: bool
    """The run removes the instances no plan holds: those its stages keep from when they were
    mapped (``old_instances``), before any stage, and at each expansion those whose key left its
    source's listing (``orphans.orphans_to_remove``). Not where it commits nothing, nor in the
    walk of ``pivot commit``, which removes nothing (``PredictedRunOptions.committing``)."""
    tracked: dict[str, track.PvtData] | None
    """Under a prediction's ``--allow-missing``, every ``.pvt``'s data, each a stage's own member
    of its output aside (``member_skip.own_member_skip``): a missing dependency takes its
    tracked file's hash. None otherwise."""
    foresight: lock.ForeseenStores | None
    """A prediction's one foresight of the start (``_Planning.foreseen``) as its steps leave it:
    its model of the cache, which the listings the run's reads of locks store join (step 9's
    among them), and its view of the workspace, which step 4's restores' entries, write bits and
    removals join; None for the run, whose steps read the disk, and for a prediction whose steps
    made none. The walk starts its own from it (``status._walk``), so it reads the cache and the
    workspace as the run's start leaves them, and reads each tracked directory of ``tracked``
    through its view (``explain.TrackedFiles.start``), as the start finds it, not as the run's
    removals before a stage leave it."""
    refusal: exceptions.PivotError | OSError | None
    """A decision plan's refusal of the run's start before any stage: the state-directory
    check's (step 1), or the tracked files' restore's (step 4). The walk gives it every stage of
    the order before it reads anything. None in a run's plan, which raises it."""
    links_refused: dict[str, str]
    """The caches whose links the run's registration refuses this process
    (``cache.unregistered_roots``, step 2): the run's restores keep to them, and a prediction's
    restores foresee them (``cache.ForeseenRestores``); empty for none."""


class StartInvalid(Exception):  # noqa: N818 - a watch session's signal, not an error it shows
    """In a watch or serve session (``watching``), a start check the session answers by
    invalidating its pipeline, not by raising: ``message`` is what it shows, and a missing
    input carries the missing dependencies, which the session waits for (``dep_errors``)."""

    def __init__(
        self, message: str, *, dep_errors: list[exceptions.DependencyNotFoundError] | None = None
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.dep_errors: list[exceptions.DependencyNotFoundError] | None = dep_errors


def plan(  # noqa: PLR0913 - the run's options
    pipeline: PipelineLike,
    stages: list[str] | None,
    *,
    single_stage: bool,
    force: bool,
    on_error: OnError,
    all_pipelines: bool,
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    resource_capacity: Mapping[str, int],
    cpu_capacity: int,
    cache_dir: pathlib.Path,
    writes: bool,
    watching: bool = False,
    awaiting_inputs: bool = False,
    on_inputs_met: Callable[[], None] | None = None,
    allow_missing: bool = False,
    no_commit: bool = False,
    warn: bool = True,
    fingerprinting: threading.Lock | None = None,
) -> Start:
    """The checks a run of ``stages`` (resolved names, an instance's included; None for every
    stage) makes before its first stage, in its order, and the plan it starts with: the one
    function ``Engine._orchestrate_execution`` and each prediction of the run call (``pivot repro
    --dry-run`` and ``--explain``, ``pivot run --dry-run`` and ``--explain``, and the dry run and
    ``--explain`` of ``pivot repro --all --keep-going``). Each check refuses with the run's own
    error, so each prediction refuses or fails exactly when, and as, its run does, and walks the
    execution order this returns (``status.walk_plan``). ``pivot status`` and
    ``pivot.api.stage_decisions`` take none of these refusals (``decision_plan``, the same steps
    with their refusals off).

    The run passes ``writes``: it registers the project in the cache (``naming.register_use``),
    creates its state directory and that directory's database, which its settles read, and
    restores the missing tracked files that ``--checkout-missing`` brings back. A prediction
    passes the read-only check of the registration (``naming.check_use``), which foresees each
    of its writes from reads, and the same tracked-file pass with its writes off
    (``executor.core.verify_tracked_files``). A failure only a write meets (a full disk, an I/O
    error, a change between a read and the write) is the run's alone.

    In order, each step one function of ``STEPS``:
    0. With ``watching`` alone, the snapshot a watch or serve session makes of its stages before
       its first run (``snapshot_errors``): every error it finds refuses, all together as the
       session shows them, with its pipeline invalid. ``fingerprinting``, where given, is held
       around each stage's fingerprint (``engine.Engine.fingerprinting``).
    1. The pipeline's state directories are the ones it loaded with (``discovery``). Then the
       state directory: the run refuses where it has no state database and cannot make one, as
       reads tell (``state_dir.start_refusal``), the one check every command that predicts or
       decides it makes too. Then the pipeline's source files are the ones it loaded with, and
       no cache in the project hides one of its workspace paths (``discovery``).
    2. The registration in ``cache_dir`` (``writes``: ``naming.register_use``; else
       ``naming.check_use``), which gives the caches whose links it refuses this process
       (``Start.links_refused``); a plan without refusals reads only those.
    3. The mapped targets: an instance target stands for its template, which adds that instance
       alone (``expansion.mapped_targets``). Then the state database, which the run's settles
       read and its results write (``state.open_state_database``): in both modes, a database
       there that this user cannot write, or a filesystem that refuses the ``flock()`` every
       write takes, a database there or not (``state.database_refusal``), refuses (a watch or
       serve session waits for an edit);
       with ``writes``, the open, which makes the state directory and the database, and a cache
       in the project that has no ignore file is named (``config.get_cache_dir``); without, the
       same open read-only.
    4. The tracked files (``executor.core.verify_tracked_files``, which restores with
       ``checkout_missing`` and ``writes``), a missing one tolerated in leave-out mode and in a
       run given targets, whose restore keeps stopping on a failure. A tracked path that cannot
       be read is warned about and refuses nothing here: a stage that reads it is
       ``cannot_run``. Then the graph of the stages and templates, which refuses a cycle
       (``engine.graph.build_graph``).
    5. A warning for each tracked file saved inside a stage output before ``track`` refused that
       (``ownership.saved_input_warnings``).
    6. The missing inputs (``engine.graph.get_runnable_stages``), on the workspace as step 4's
       restores leave it (``MissingTrackedFiles.effects``): a run given targets stops on a
       missing tracked file a stage reads; a run in leave-out mode leaves out each stage with a
       missing input, with a ``Skipping:`` warning each, and every target whose stage it leaves
       out (``expansion.keep_targets``); any other run stops on the one missing input, or on
       every one. ``allow_missing``, which only a prediction takes, skips 4 and 6 and reads
       every ``.pvt`` instead (``Start.tracked``).
    7. An unknown target stage, and, for a run of named stages only (``single_stage``), a
       target that is a template (``expansion.single_stage_refusal``).
    8. The execution order; with none, the run runs nothing and the start ends here.
    9. The incremental outputs of its stages (``incremental_checks.incremental_refusal``).
    10. Each stage's and template's resource request against ``resource_capacity``
        (``--resources``) over the configured capacities, ``cpu`` being ``cpu_capacity``
        (``resources.resolve``), plain stages first.
    11. ``params.yaml`` (``parameters.load_params_yaml``; a value a params class rejects is
        that stage's ``cannot_run``, not an error here).

    Outside a watch or serve session no step fingerprints a stage: a stage whose fingerprint
    cannot be computed is that stage's own fault, its ``cannot_run`` in the per-stage step
    (``decision_inputs.Step``), which the run fails alone.

    A run that passes every check gets the instances its stages keep from when they were
    mapped (``Start.old_instances``), the one list it removes and its dry run names, none where
    it commits nothing. ``no_commit`` is the run's ``--no-commit``, which its expansion reads keys
    by.

    ``watching``: a watch or serve session, which reloads where 1 refuses and waits for a
    missing input or an edit where 0, 3's state database, 6, 10 or 11 refuse (``StartInvalid``).
    ``awaiting_inputs``: the session replays a run that missing inputs stopped, so a target
    still missing one stays out, and ``on_inputs_met`` is called once 6 passes. Without
    ``warn`` (``pivot status``, which asks only whether the run starts) none of 4, 5 and 6
    warns.

    Raises:
        StartInvalid: With ``watching``, where the session invalidates its pipeline.
        PivotError: The refusal of the check that refuses, as the run gives it.
        OSError: With ``writes``, a write that fails.
    """
    planning = _Planning(
        pipeline=pipeline,
        stages=stages,
        project_root=project.get_project_root(),
        state_dir=None,
        cache_dir=cache_dir,
        refuses=True,
        single_stage=single_stage,
        force=force,
        on_error=on_error,
        all_pipelines=all_pipelines,
        allow_uncached_incremental=allow_uncached_incremental,
        checkout_missing=checkout_missing,
        resource_capacity=resource_capacity,
        cpu_capacity=cpu_capacity,
        writes=writes,
        watching=watching,
        session_run=watching,
        awaiting_inputs=awaiting_inputs,
        on_inputs_met=on_inputs_met,
        allow_missing=allow_missing,
        no_commit=no_commit,
        removes=not no_commit,
        checks_outputs=True,
        warn=warn,
        fingerprinting=fingerprinting,
    )
    _take_steps(planning)
    return _with_old_instances(planning)


class PredictedRunOptions(NamedTuple):
    """The options of the run a decision plan and its walk predict beside its targets, ``--force``
    and a run of named stages alone (``decision_plan``, ``status.walk_decisions``): ``pivot
    status`` takes none of them (``STATUS_OPTIONS``), the RPC ``explain`` takes each from the
    run it predicts (``engine.stage_queries``), and ``pivot commit`` its own (``committing``)."""

    no_commit: bool = False
    """The run commits nothing (``--no-commit``)."""
    leave_out: bool = False
    """The run is in leave-out mode (``engine.graph.is_leave_out_mode``), as a one-shot run
    across every pipeline that keeps going is; a watch or serve session's run never is."""
    checkout_missing: bool = False
    """The run's start restores the missing tracked files it can (``--checkout-missing``); a
    watch or serve session's restores none."""
    allow_uncached_incremental: bool = False
    """The run keeps going over an incremental output the cache does not hold
    (``--allow-uncached-incremental``), which otherwise fails the mapped stage whose instance
    holds it when it expands (``expansion.InstanceChecks``)."""
    refuses_unknown: bool = True
    """An instance target whose key no file of its mapped stage's source has is refused as an
    unknown name, as ``pivot status`` refuses it; else the walk fails that mapped stage with the
    run's reason, as the run of those targets fails it (``status.walk_decisions``)."""
    session_run: bool = False
    """The run is a watch or serve session's, which is never a run given targets, whatever it
    targets (``_Planning.scoped``): its start stops on any missing tracked file, so a mapped
    stage's expansion finds none missing. The plan takes none of the session's own steps
    (``plan``'s ``watching``)."""
    committing: bool = False
    """The walk of ``pivot commit``, which runs no stage and removes nothing: it decides without
    removing the instances no plan holds (``Start.removes``), and a mapped stage's expansion makes
    none of the run's checks of its instances' outputs (``expansion.InstanceChecks``'
    ``checks_outputs``), so commit records the outputs on disk."""


STATUS_OPTIONS = PredictedRunOptions()
"""The options ``pivot status`` predicts a run with: none of ``PredictedRunOptions``'."""


def decision_plan(
    pipeline: PipelineLike,
    stages: list[str] | None,
    *,
    single_stage: bool,
    force: bool,
    allow_missing: bool = False,
    options: PredictedRunOptions = STATUS_OPTIONS,
) -> Start:
    """The plan ``pivot status``, ``pivot.api.stage_decisions``, the RPC ``explain``, ``pivot
    verify`` and the walk of ``pivot commit`` decide with: the steps of ``plan`` (``STEPS``) with
    their refusals off (``_Planning.refuses``), with the ``options`` of the run it predicts:
    ``--no-commit``, ``--checkout-missing``, ``--allow-uncached-incremental``, leave-out mode and
    a watch or serve session's run, each where they say so. Of those steps it takes the
    state-directory check (step 1); the mapped targets (step 3, ``expansion.mapped_targets``);
    under ``allow_missing``, every ``.pvt``'s data (step 4, ``Start.tracked``); else, where the
    run restores the missing tracked files (``--checkout-missing``) or keeps going with one, in
    leave-out mode, and in a run given targets where a mapped stage's expansion checks its
    instances' outputs against them, the pass that finds the missing tracked files and plans
    their restore, as the run's does, keeping going with every missing file (step 4); the graph
    of the stages and templates (step 4); in leave-out mode, the stages and targets the run
    leaves out for a missing input (step 6); the execution order (step 8, which raises
    ``StageNotFoundError`` for a target the graph lacks), going on where it is empty; and
    ``params.yaml`` (step 11). Where the state-directory check refuses, or that pass does, the
    run refuses before any stage: the plan keeps that refusal (``Start.refusal``), which the walk
    gives every stage of the order, and reads no ``params.yaml``, nor, after the state-directory
    check's, any ``.pvt``. A template takes the checks the run's expansion makes of its instances
    (``Start.checks``), each a step of that template, not of the start: it adds the instances
    the targets name and fails on a key no file has, on an instance output over a tracked file
    that pass finds missing, and on an instance's incremental output the cache does not hold or
    an older pivot restarted, as the run fails it; the walk of ``pivot commit``
    (``options.committing``) makes only the first two. No plain stage's incremental output and no
    resource is checked, nothing is written, and nothing is warned about but a tracked path the
    restore cannot bring back, as the restore warns. It gets the instances its stages keep from
    when they were mapped, as ``plan`` does, which the run removes before any stage, none under
    ``--no-commit``, in the walk of ``pivot commit``, or where it keeps a refusal."""
    planning = _Planning(
        pipeline=pipeline,
        stages=stages,
        project_root=project.get_project_root(),
        state_dir=None,
        cache_dir=None,
        refuses=False,
        single_stage=single_stage,
        force=force,
        on_error=OnError.KEEP_GOING if options.leave_out else OnError.FAIL,
        all_pipelines=options.leave_out,
        allow_uncached_incremental=options.allow_uncached_incremental,
        checkout_missing=options.checkout_missing,
        resource_capacity={},
        cpu_capacity=1,
        writes=False,
        watching=False,
        session_run=options.session_run,
        awaiting_inputs=False,
        on_inputs_met=None,
        allow_missing=allow_missing,
        no_commit=options.no_commit,
        removes=not options.committing and not options.no_commit,
        checks_outputs=not options.committing,
        warn=False,
    )
    _take_steps(planning)
    return _with_old_instances(planning)


def _with_old_instances(planning: _Planning) -> Start:
    """The plan ``planning``'s steps made, with the instances its stages keep from when they
    were mapped (``Start.old_instances``): none where a step ended the start, the plan refuses
    or the run removes nothing (``Start.removes``). The scan reads with the start's foresight,
    so the stores it keeps reach the walks through the plan (``Start.foresight``)."""
    if planning.ended or planning.refusal is not None or not planning.removes:
        return planning.planned()
    state_dir, cache = planning.located()
    old_instances = orphans.old_instances(
        {name: planning.all_stages[name] for name in planning.stage_order},
        {*planning.pipeline.list_stages(), *planning.templates},
        default_state_dir=state_dir,
        cache_dir=cache / "files",
        foresee=planning.foreseen(),
    )
    return planning.planned()._replace(old_instances=old_instances)


@dataclasses.dataclass(slots=True)
class _Planning:
    """A start that ``STEPS`` plan: each step reads what the steps before it found, and sets
    what it finds; ``planned`` gives the plan they made."""

    pipeline: PipelineLike
    stages: list[str] | None
    """The targets, resolved: step 3 takes an instance's template for it, and step 6 keeps
    those a run in leave-out mode, or one awaiting its inputs, keeps."""
    project_root: pathlib.Path
    state_dir: pathlib.Path | None
    """Step 2's; in a decision plan, located where a step first needs it (``located``)."""
    cache_dir: pathlib.Path | None
    """``plan``'s; in a decision plan, located where a step first needs it (``located``)."""
    refuses: bool
    """``plan``'s steps. Off (``decision_plan``), no check refuses, writes or warns: a step that
    only refuses does nothing, the options only such a step reads go unread, the refusal a read
    the plan needs meets before any stage is kept (``refusal``: step 1's, step 4's restore's),
    and step 11's ``params.yaml`` error is raised as the run's."""
    single_stage: bool
    force: bool
    on_error: OnError
    all_pipelines: bool
    allow_uncached_incremental: bool
    checkout_missing: bool
    resource_capacity: Mapping[str, int]
    cpu_capacity: int
    writes: bool
    watching: bool
    """``plan``'s: a watch or serve session's run, which takes step 0 and answers its refusals
    with ``StartInvalid``. Off in every decision plan."""
    session_run: bool
    """The run is a watch or serve session's (``plan``'s ``watching``,
    ``PredictedRunOptions.session_run``), so never ``scoped``."""
    awaiting_inputs: bool
    on_inputs_met: Callable[[], None] | None
    allow_missing: bool
    no_commit: bool
    removes: bool
    """``Start.removes``: not under ``no_commit``, nor in the walk of ``pivot commit``
    (``PredictedRunOptions.committing``)."""
    checks_outputs: bool
    """``expansion.InstanceChecks.checks_outputs``: off in the walk of ``pivot commit`` alone
    (``PredictedRunOptions.committing``)."""
    warn: bool
    fingerprinting: threading.Lock | None = None
    """Held around each stage's fingerprint in step 0, where given (``Engine.fingerprinting``)."""
    all_stages: dict[str, RegistryStageInfo] = dataclasses.field(init=False)
    templates: dict[str, registry.MapTemplate] = dataclasses.field(init=False)
    targets: list[str] = dataclasses.field(init=False)
    wanted: dict[str, dict[str, set[str]]] = dataclasses.field(init=False)
    leave_out: bool = dataclasses.field(init=False)
    scoped: bool = dataclasses.field(init=False)
    """A run given targets, outside leave-out mode and a watch or serve session
    (``session_run``)."""
    outputs: dict[pathlib.Path, str] | None = dataclasses.field(init=False, default=None)
    found: executor_core.MissingTrackedFiles = dataclasses.field(init=False)
    tracked: dict[str, track.PvtData] | None = dataclasses.field(init=False, default=None)
    graph_stages: dict[str, RegistryStageInfo] = dataclasses.field(init=False)
    graph: DiGraph[str] = dataclasses.field(init=False)
    stage_dag: DiGraph[str] = dataclasses.field(init=False)
    store: store_mod.WorkspaceStore = dataclasses.field(init=False)
    runnable: dict[str, RegistryStageInfo] = dataclasses.field(init=False)
    left_out: dict[str, exceptions.DependencyNotFoundError] = dataclasses.field(
        init=False, default_factory=dict
    )
    left_out_targets: dict[str, exceptions.DependencyNotFoundError] = dataclasses.field(
        init=False, default_factory=dict
    )
    execution_order: list[str] = dataclasses.field(init=False, default_factory=list)
    run_templates: list[str] = dataclasses.field(init=False, default_factory=list)
    stage_order: list[str] = dataclasses.field(init=False, default_factory=list)
    stage_resources: dict[str, dict[str, int]] = dataclasses.field(init=False, default_factory=dict)
    capacities: dict[str, int] = dataclasses.field(init=False, default_factory=dict)
    overrides: parameters.ParamsOverrides = dataclasses.field(init=False, default_factory=dict)
    refusal: exceptions.PivotError | OSError | None = dataclasses.field(init=False, default=None)
    """A decision plan's refusal of the run's start before any stage (``Start.refusal``)."""
    links_refused: dict[str, str] = dataclasses.field(init=False, default_factory=dict)
    """The caches whose links the run's registration refuses this process (step 2)."""
    ended: bool = dataclasses.field(init=False, default=False)
    """A step ended the start: the run runs nothing."""
    foresight: lock.ForeseenStores | None = dataclasses.field(init=False, default=None)
    """A prediction's one foresight of the start (``foreseen``), made at its first need."""

    @property
    def tolerate_missing(self) -> bool:
        """A missing tracked file is tolerated: in leave-out mode, and in a run given targets."""
        return self.leave_out or self.scoped

    def located(self) -> tuple[pathlib.Path, pathlib.Path]:
        """The state directory and the cache, a decision plan's located here at first need."""
        if self.state_dir is None:
            self.state_dir = config.locate_state_dir()
        if self.cache_dir is None:
            self.cache_dir = config.locate_cache_dir()
        return self.state_dir, self.cache_dir

    def foreseen(self) -> lock.ForeseenStores | None:
        """What a prediction's reads outside its walk keep in place of the stores the run's reads
        make in the cache, starting from the stores before any write
        (``lock.ForeseenStores.empty``) of the start's own cache (``located``), so the run and
        each prediction read the same cache, and the workspace they
        read through: one for every step, which step 4's ``--checkout-missing`` restores' write
        bits and removals join (``_tracked_files``), as the run's steps after it find the disk
        once those restores ran. None in the run, whose steps read the disk itself, and in a
        decision plan that keeps a refusal (``refusal``), which gives every stage ``cannot_run``:
        the steps after read the disk, and none locates the state directory or the cache, which
        the refusal can be about."""
        if self.writes or self.refusal is not None:
            return None
        if self.foresight is None:
            _, cache_dir = self.located()
            self.foresight = lock.ForeseenStores.empty(cache_dir / "files")
        return self.foresight

    def tracked_links_refused(self) -> dict[str, str]:
        """The caches whose links the tracked files' restore refuses this process: it registers
        in and links from the configured cache, so the start's own (``links_refused``) where the
        start's cache is that one, else the configured cache's, read as a plan without refusals
        reads them (``naming.register_refuses_links``): a library caller can point the start's
        cache elsewhere."""
        _, cache_dir = self.located()
        configured = config.locate_cache_dir()
        if cache_dir == configured:
            return self.links_refused
        return naming.register_refuses_links(
            lambda: (config.locate_state_dir(), configured),
            self.project_root,
            config.get_checkout_mode_order(),
        )

    def tracked_published(self) -> cache.Published:
        """The configured cache, which the tracked files' restore links from, as the run's reads
        before that restore leave it: the start's foresight's model of it (``foreseen``) in a
        prediction whose start's cache is that one; else that cache as it stands, where the
        run's reads have stored what they store, or, given another cache (a library caller's, as
        ``tracked_links_refused`` says), store nothing."""
        _, cache_dir = self.located()
        configured = config.locate_cache_dir()
        foresee = self.foreseen()
        if cache_dir != configured or foresee is None:
            return cache.Published(configured / "files")
        return foresee.published

    def planned(self) -> Start:
        """The plan the steps taken so far made."""
        return Start(
            found=self.found,
            stages=self.runnable,
            leave_out=self.leave_out,
            left_out=self.left_out,
            targets=self.targets,
            left_out_targets=self.left_out_targets,
            store=self.store,
            graph=self.graph,
            stage_dag=self.stage_dag,
            execution_order=self.execution_order,
            run_templates=self.run_templates,
            stage_order=self.stage_order,
            stage_resources=self.stage_resources,
            capacities=self.capacities,
            overrides=self.overrides,
            checks=expansion.InstanceChecks(
                wanted=self.wanted,
                missing_tracked=self.found.missing,
                allow_uncached_incremental=self.allow_uncached_incremental,
                force=self.force,
                checks_outputs=self.checks_outputs,
            ),
            old_instances={},
            no_commit=self.no_commit,
            removes=self.removes,
            tracked=self.tracked,
            foresight=self.foresight,
            refusal=self.refusal,
            links_refused=self.links_refused,
        )


def _take_steps(planning: _Planning) -> None:
    """Take each step of ``STEPS``, in order, until one ends the start (``_Planning.ended``)."""
    for step in STEPS:
        step(planning)
        if planning.ended:
            return


def _loaded_state(planning: _Planning) -> None:
    """Step 1 of ``plan``; without refusals, the state-directory check alone, its refusal kept."""
    if not planning.refuses:
        planning.refusal = state_dir_mod.start_refusal(planning.project_root)
        return
    pipeline = planning.pipeline
    remedy = {"remedy": RELOAD_THE_SESSION} if planning.watching else {}
    try:
        discovery.require_current_state_dirs(pipeline, **remedy)
        refusal = state_dir_mod.start_refusal(planning.project_root)
        if refusal is not None and not planning.watching:
            raise refusal
        if refusal is not None:
            raise StartInvalid(exceptions.describe_error(refusal)) from refusal
        # A prediction's view before its stores exist: making them here would locate the state
        # directory, a config read the run's step 1 does not make
        view = workspace.DISK if planning.writes else workspace.Foreseen.empty()
        discovery.require_current_source_files(pipeline, view, **remedy)
        discovery.refuse_cache_overlaps(pipeline, planning.project_root)
    except exceptions.PipelineConfigError as exc:
        if not planning.watching:
            raise
        raise StartInvalid(display.text_of(exc)) from exc


def _registration(planning: _Planning) -> None:
    """Step 2 of ``plan``; without refusals, only the read of the caches whose links the run's
    registration refuses (``naming.register_refuses_links``)."""
    if not planning.refuses:
        if planning.refusal is None:
            planning.links_refused = naming.register_refuses_links(
                planning.located, planning.project_root, config.get_checkout_mode_order()
            )
        return
    planning.state_dir = state_dir_mod.locate_state_dir(planning.project_root)
    state_dir, cache_dir = planning.located()
    if planning.writes:
        # Register the project before any stage runs or restores. A stage that executes takes
        # its first naming unit at its commit, possibly hours later; a stage skipped with its
        # outputs in place takes none; and a peer's `pivot gc` reads only registered projects.
        planning.links_refused = naming.register_use(cache_dir, planning.project_root, state_dir)
    else:
        planning.links_refused = naming.check_use(cache_dir, planning.project_root, state_dir)


def _mapped_targets(planning: _Planning) -> None:
    """Step 3 of ``plan``; without refusals, the mapped targets alone."""
    pipeline = planning.pipeline
    pipeline.reset_expansions()
    planning.all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
    planning.templates = {name: pipeline.get_template(name) for name in pipeline.list_templates()}
    planning.targets = list(planning.stages) if planning.stages else list[str]()
    planning.wanted = dict[str, dict[str, set[str]]]()
    if planning.stages:
        planning.stages, planning.wanted = expansion.mapped_targets(
            planning.stages, planning.templates
        )
    planning.leave_out = engine_graph.is_leave_out_mode(
        all_pipelines=planning.all_pipelines,
        on_error=planning.on_error,
        watching=planning.watching,
    )
    planning.scoped = bool(planning.stages) and not planning.leave_out and not planning.session_run
    if not planning.refuses:
        return
    if planning.tolerate_missing:
        planning.outputs = ownership.stage_output_paths(planning.project_root, planning.all_stages)
    state_dir, _ = planning.located()
    problem = state_mod.database_refusal(state_dir) if planning.watching else None
    if problem is not None:
        raise StartInvalid(exceptions.describe_error(problem)) from problem
    state_mod.open_state_database(state_dir, writes=planning.writes, checked=planning.watching)
    if planning.writes:
        config.get_cache_dir()


def _tracked_files(planning: _Planning) -> None:
    """Step 4 of ``plan``; without refusals, ``allow_missing``'s read of every ``.pvt``, else,
    with ``checkout_missing``, in leave-out mode, and in a run given targets
    (``_Planning.scoped``) where a mapped stage's expansion checks its instances' outputs
    (``_Planning.checks_outputs``), the pass alone, keeping going with every missing file and
    keeping the refusal of its restore (``_Planning.refusal``); then the graph."""
    project_root = planning.project_root
    refuses = planning.refuses
    planning.found = executor_core.MissingTrackedFiles(
        missing=ownership.MissingTracked(paths=[], checkout_attempted=planning.checkout_missing),
        restorable={},
        effects=workspace.Effects.none(),
    )
    # Without refusals only the walk of the restore, step 6 in leave-out mode and a mapped
    # stage's expansion where the run keeps going with a missing file
    # (``expansion.InstanceChecks.missing_tracked``) read what the pass finds, so no other plan
    # pays for its hashing
    expands = planning.scoped and bool(planning.templates) and planning.checks_outputs
    reads = planning.allow_missing or planning.checkout_missing or planning.leave_out or expands
    if refuses or (reads and planning.refusal is None):
        state_dir, cache_dir = planning.located()
        foresee = planning.foreseen()
        view = lock.view_of(foresee)
        if planning.allow_missing:
            skip = member_skip.own_member_skip(
                project_root, planning.all_stages, state_dir, cache_dir / "files", foresee=foresee
            )
            planning.tracked = track.discover_pvt_files(
                project_root,
                skip=skip,
                view=view,
                published=None if foresee is None else foresee.published,
            )
        else:
            try:
                planning.found = executor_core.verify_tracked_files(
                    project_root,
                    writes=planning.writes,
                    checkout_missing=planning.checkout_missing,
                    skip=member_skip.own_member_skip(
                        project_root,
                        planning.all_stages,
                        state_dir,
                        cache_dir / "files",
                        foresee=foresee,
                    ),
                    # Without refusals a missing file stops nothing, one over an output included:
                    # step 6 and the walk decide each stage that reads it
                    tolerate_missing=planning.tolerate_missing or not refuses,
                    # A targeted run keeps the restore that stops on a failure and replaces a
                    # socket or FIFO in a tracked file's place, as outside leave-out mode
                    tolerate_failed_restore=planning.leave_out,
                    outputs=planning.outputs if refuses else {},
                    warn=planning.warn,
                    links_refused=planning.tracked_links_refused(),
                    published=planning.tracked_published(),
                    view=view,
                )
            except (exceptions.PivotError, OSError) as refusal:
                if refuses:
                    raise
                planning.refusal = refusal
        if foresee is not None:
            foresee.view.apply(planning.found.effects)

    # The bipartite graph: a template is a node of it, reading its source directory, until the
    # run expands it
    planning.graph_stages = {
        **planning.all_stages,
        **{name: template["info"] for name, template in planning.templates.items()},
    }
    planning.graph = engine_graph.build_graph(planning.graph_stages)
    planning.stage_dag = engine_graph.get_stage_dag(planning.graph)
    planning.store = store_mod.WorkspaceStore(
        project_root=project_root,
        pipeline_name=planning.pipeline.name,
        input_bindings=planning.pipeline.input_bindings,
    )


def _saved_input_warnings(planning: _Planning) -> None:
    """Step 5 of ``plan``, with ``warn``; in a decision plan without ``warn`` (where step 4's
    tracked-file pass did not run), still reads each stage's lock whose output holds a ``*.pvt``
    into the start's foresight, as step 4's ``own_member_skip`` reads it in the run."""
    if planning.refusal is not None or (not planning.warn and not planning.checks_outputs):
        return
    state_dir, cache_dir = planning.located()
    # Warn once per run about a tracked file saved inside one of these outputs before track
    # refused that; the store fails the stage before it would remove the file
    warnings = ownership.saved_input_warnings(
        planning.project_root,
        planning.all_stages,
        planning.store,
        state_dir,
        cache_dir / "files",
        planning.foreseen(),
    )
    if planning.warn:
        for warning in warnings:
            _logger.warning(warning)


def _missing_inputs(planning: _Planning) -> None:
    """Step 6 of ``plan``; without refusals, every stage and template stays, but in leave-out
    mode, where the stages and targets the run leaves out for a missing input leave the plan
    too, with no warning."""
    found = planning.found
    view = lock.view_of(planning.foreseen())
    runnable: dict[str, RegistryStageInfo] | None = planning.graph_stages
    dep_errors = list[exceptions.DependencyNotFoundError]()
    if (planning.refuses or planning.leave_out) and not planning.allow_missing:
        runnable, dep_errors, planning.left_out, _ = engine_graph.get_runnable_stages(
            planning.graph_stages,
            planning.store,
            view=view,
            all_pipelines=planning.all_pipelines,
            on_error=planning.on_error,
            missing_tracked=found.missing.paths,
        )
    if planning.refuses:
        if planning.scoped and found.missing.paths:
            read = engine_graph.read_tracked_files(dep_errors, found.missing.paths, view)
            if read:
                raise exceptions.TrackedFileMissingError(
                    read,
                    checkout_attempted=found.missing.checkout_attempted,
                    restore_failed=found.missing.failed,
                )
            _logger.debug(
                "Tracked files missing that no loaded stage reads: %s",
                ", ".join(found.missing.paths),
            )
        if runnable is not None and planning.warn:
            for error in dep_errors:
                _logger.warning("Skipping: %s", error.format_user_message())
        if runnable is None or (dep_errors and not runnable):
            missing = (
                dep_errors[0]
                if runnable is None and len(dep_errors) == 1
                else exceptions.MultipleDependencyError(dep_errors)
            )
            if not planning.watching:
                raise missing
            raise StartInvalid(missing.format_user_message(), dep_errors=dep_errors) from missing
    assert runnable is not None, "only a run that refuses stops on a missing input"
    planning.runnable = runnable
    if planning.on_inputs_met is not None:
        planning.on_inputs_met()

    if planning.awaiting_inputs and planning.stages and dep_errors:
        # Across all pipelines with keep-going, a stage still missing an input stays out
        planning.stages = [stage for stage in planning.stages if stage in runnable]
        planning.targets = [
            target
            for target in planning.targets
            if registry.run_target(target, planning.templates) in runnable
        ]
        if not planning.stages:
            planning.ended = True
            return
    _keep_targets(planning, runnable, dep_errors)


def _keep_targets(
    planning: _Planning,
    runnable: dict[str, RegistryStageInfo],
    dep_errors: list[exceptions.DependencyNotFoundError],
) -> None:
    """The end of step 6 over the ``runnable`` stages the run keeps: in leave-out mode, the
    targets it keeps (``expansion.keep_targets``), the start ending where it keeps none; and,
    where a missing input left a stage out (``dep_errors``), the graph of those it keeps."""
    if planning.leave_out and planning.targets:
        # A target left out for a missing input, its stage's or one upstream of it, is no
        # unknown stage: the run runs the other targets, and the command then fails naming it
        kept = expansion.keep_targets(planning.targets, planning.templates, planning.left_out)
        planning.left_out_targets = kept.left_out_targets
        if not kept.targets:
            planning.ended = True
            return
        planning.targets, planning.stages, planning.wanted = kept.targets, kept.stages, kept.wanted
    if dep_errors:
        planning.graph = engine_graph.build_graph(runnable)
        planning.stage_dag = engine_graph.get_stage_dag(planning.graph)


def _target_stages(planning: _Planning) -> None:
    """Step 7 of ``plan``; without refusals, nothing."""
    if not (planning.refuses and planning.stages):
        return
    registered = set(planning.stage_dag.nodes())
    unknown = [stage for stage in planning.stages if stage not in registered]
    if unknown:
        raise exceptions.StageNotFoundError(unknown, available_stages=list(registered))
    if planning.single_stage:
        for name in planning.stages:
            if name in planning.templates:
                raise expansion.single_stage_refusal(name, planning.templates[name])


def _execution_order(planning: _Planning) -> None:
    """Step 8 of ``plan``; without refusals, an empty order ends nothing."""
    planning.execution_order = engine_graph.get_execution_order(
        planning.stage_dag, planning.stages, single_stage=planning.single_stage
    )
    if planning.refuses and not planning.execution_order:
        planning.ended = True
        return
    templates = planning.templates
    planning.run_templates = [name for name in planning.execution_order if name in templates]
    planning.stage_order = [name for name in planning.execution_order if name not in templates]


def _incremental_outputs(planning: _Planning) -> None:
    """Step 9 of ``plan``; without refusals, foresees only the inline-listing stores of the
    incremental stages' locks, raising no refusal."""
    if planning.refusal is not None or not planning.checks_outputs:
        return
    if not planning.refuses and not any(
        lock.keeps_incremental_output(planning.all_stages[name]["outs"])
        for name in planning.stage_order
    ):
        return
    # The run checks before it removes any old instance: on the disk as its step 4 leaves it, a
    # prediction through the start's one foresight
    refusal = incremental_checks.incremental_refusal(
        planning.stage_order,
        planning.all_stages,
        allow_uncached_incremental=planning.allow_uncached_incremental,
        force=planning.force,
        foresee=planning.foreseen(),
    )
    if planning.refuses and refusal is not None:
        raise refusal


def _resources(planning: _Planning) -> None:
    """Step 10 of ``plan``; without refusals, no stage holds a resource."""
    if not planning.refuses:
        return
    try:
        stage_resources, capacities = resources.resolve(
            [planning.all_stages[name] for name in planning.stage_order],
            planning.cpu_capacity,
            planning.resource_capacity,
            templates=[planning.templates[name]["info"] for name in planning.run_templates],
        )
    except exceptions.ValidationError as exc:
        if not planning.watching:
            raise
        raise StartInvalid(display.text_of(exc)) from exc
    # A template holds no resource: it runs nothing, its instances do
    stage_resources.update({name: {} for name in planning.run_templates})
    planning.stage_resources, planning.capacities = stage_resources, capacities


def _snapshot(planning: _Planning) -> None:
    """Step 0 of ``plan``: with ``watching`` alone, the session's snapshot of its stages
    (``snapshot_errors``), whose errors leave it waiting with its pipeline invalid, refusing with
    every one, as the session shows them."""
    if not planning.watching:
        return
    # Before any write the run reads the disk and a prediction an empty foresight of its start's
    # own cache, which ``plan`` is given: making it costs no config read the run's step 0 skips
    assert planning.cache_dir is not None, "the one start that watches is given its cache"
    foresee = None if planning.writes else lock.ForeseenStores.empty(planning.cache_dir / "files")
    errors = snapshot_errors(planning.pipeline, planning.fingerprinting, foresee=foresee)
    if not errors:
        return
    shown = (
        errors[0]
        if len(errors) == 1
        else exceptions.PivotError(display.join("\n", [display.text_of(e) for e in errors]))
    )
    raise StartInvalid(display.text_of(shown)) from shown


def _params(planning: _Planning) -> None:
    """Step 11 of ``plan``, whose refusal a decision plan takes too, but where it keeps a
    refusal before any stage (steps 1 and 4)."""
    if planning.refusal is not None:
        return
    try:
        planning.overrides = parameters.load_params_yaml(
            planning.pipeline, validate_values=False, foresee=planning.foreseen()
        )
    except _PARAMS_ERRORS as exc:
        if not planning.watching:
            raise
        raise StartInvalid(display.text_of(exc)) from exc


_PARAMS_ERRORS = (exceptions.ParamsError, exceptions.PipelineConfigError)
"""What ``params.yaml`` refuses with before any stage (``parameters.load_params_yaml``); a value
a stage's params class rejects is no such error, but that stage's ``cannot_run``."""


def snapshot_error(
    pipeline: PipelineLike, stage_name: str, fingerprinting: threading.Lock | None
) -> exceptions.PivotError | None:
    """The error of ``stage_name``'s fingerprint, holding ``fingerprinting`` where given, or None
    where it computes: the check a watch or serve session's snapshot makes of each stage
    (``snapshot_errors``)."""
    try:
        with fingerprinting or contextlib.nullcontext():
            pipeline.ensure_fingerprint(stage_name)
    except exceptions.PivotError as error:
        return error
    return None


def params_error(
    pipeline: PipelineLike, *, foresee: lock.ForeseenStores | None
) -> exceptions.PivotError | None:
    """The error ``params.yaml`` refuses with before any stage, or None (``_PARAMS_ERRORS``),
    read through ``foresee`` (``parameters.load_params_yaml``): a prediction's empty foresight
    at step 0 of ``plan``, or the disk (None) in the run and a session's own snapshot."""
    try:
        parameters.load_params_yaml(pipeline, validate_values=False, foresee=foresee)
    except _PARAMS_ERRORS as error:
        return error
    return None


def snapshot_errors(
    pipeline: PipelineLike,
    fingerprinting: threading.Lock | None,
    *,
    foresee: lock.ForeseenStores | None,
) -> list[exceptions.PivotError]:
    """What a watch or serve session's snapshot of ``pipeline`` finds, which leaves it waiting
    with the pipeline invalid until an edit: the error of each stage whose fingerprint cannot be
    computed (``snapshot_error``), in the pipeline's order, then ``params.yaml``'s, read through
    ``foresee`` (``params_error``). The session takes it at its start and after each reload, and
    step 0 of ``plan`` under ``watching``, so a session's prediction refuses with what the
    session shows. A value one stage's params class rejects is that stage's ``cannot_run``, not
    an error here."""
    with fingerprint.fingerprint_pass():
        errors = [
            error
            for name in pipeline.list_stages()
            if (error := snapshot_error(pipeline, name, fingerprinting)) is not None
        ]
    params = params_error(pipeline, foresee=foresee)
    return errors if params is None else [*errors, params]


STEPS: tuple[Callable[[_Planning], None], ...] = (
    _snapshot,
    _loaded_state,
    _registration,
    _mapped_targets,
    _tracked_files,
    _saved_input_warnings,
    _missing_inputs,
    _target_stages,
    _execution_order,
    _incremental_outputs,
    _resources,
    _params,
)
"""The steps of ``plan``, in its order, one for each step its docstring numbers: the one list
``plan`` and ``decision_plan`` take."""
