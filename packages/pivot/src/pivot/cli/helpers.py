from __future__ import annotations

import collections
import enum
import functools
import importlib
import pathlib
import sys
from typing import TYPE_CHECKING, Any, cast, override

import click
from tqdm.asyncio import tqdm as async_tqdm

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    from networkx import DiGraph

    from pivot.cli import CliContext
    from pivot.config import CheckoutMode
    from pivot.engine.start import Start
    from pivot.expansion import Expansion
    from pivot.registry import PipelineLike, RegistryStageInfo
    from pivot.remote.run_cache import RemoteRef, RowPush
    from pivot.state_dir import View
    from pivot.status import RemoteReads, WalkResult
    from pivot.storage import cache, listing, lock, track
    from pivot.storage.store import WorkspaceStore
    from pivot.storage.workspace import Effects
    from pivot.types import ArtifactIdentity, OnError

from pivot import display, exceptions, names, project
from pivot.cli import decorators as cli_decorators


class NoPipelineError(exceptions.PivotError):
    """Raised when no Pipeline is available in context."""

    @override
    def format_user_message(self) -> str:
        return display.compose(
            "No pipeline definition found.\n"
            + "\n"
            + "This command requires a pipeline to be defined in one of:\n"
            + "  - pipeline.py"
        )


def get_pipeline() -> PipelineLike:
    """Get Pipeline from context, raising NoPipelineError if not found."""
    pipeline = cli_decorators.get_pipeline_from_context()
    if pipeline is None:
        raise NoPipelineError()
    return pipeline


def list_stages() -> list[str]:
    """List stage names from Pipeline in context."""
    return get_pipeline().list_stages()


def get_stage(name: str) -> RegistryStageInfo:
    """Get stage info from Pipeline in context."""
    return get_pipeline().get_stage(name)


def get_all_stages() -> dict[str, RegistryStageInfo]:
    """Get all stages as a dict from Pipeline in context."""
    pipeline = get_pipeline()
    return {name: pipeline.get_stage(name) for name in pipeline.list_stages()}


def build_dag() -> DiGraph[str]:
    """Build DAG from Pipeline in context."""
    return get_pipeline().build_dag()


def get_graph_stages(expanded: Collection[str] = ()) -> dict[str, RegistryStageInfo]:
    """Every stage, and every template (``Pipeline.map``) not in ``expanded``, as a run's graph
    holds them: such a template stands for its instances and reads its whole source directory."""
    pipeline = get_pipeline()
    return {
        **get_all_stages(),
        **{
            name: pipeline.get_template(name)["info"]
            for name in pipeline.list_templates()
            if name not in expanded
        },
    }


def expand_mapped_stages(  # noqa: PLR0913 - status.expand_current's options
    remote: RemoteRef | None = None,
    *,
    force: bool = False,
    fetched: Mapping[str, listing.DirListing] | None = None,
    known: WalkResult | None = None,
    jobs: int | None = None,
    pullable: bool = False,
    restorable: Effects | None = None,
    listing_errors: dict[ArtifactIdentity, OSError] | None = None,
    writes: bool = True,
) -> tuple[Expansion, WalkResult]:
    """Expand each mapped stage of the Pipeline in context whose producer is current, for a
    command that lists or moves stages (``status.expand_current``, its options as it takes
    them; ``jobs``, `pivot pull`'s limit on ``remote``'s requests at once, None for the
    backends' default; ``restorable``, the missing tracked paths a restore brings back first),
    so the stages it lists hold the instances. Returns the expansion with the walk, which a
    command with ``remote`` passes on as ``known`` once settled."""
    # The CLI keeps pivot.remote out of import time, so the default is read here
    from pivot import status as status_mod
    from pivot.remote import batch

    return status_mod.expand_current(
        get_pipeline(),
        remote,
        force=force,
        fetched=fetched,
        known=known,
        jobs=batch.DEFAULT_CONCURRENCY if jobs is None else jobs,
        pullable=pullable,
        restorable=restorable,
        listing_errors=listing_errors,
        writes=writes,
    )


def templates_and_upstream(templates: Iterable[str], pipeline: PipelineLike) -> list[str]:
    """``templates`` (``Pipeline.map``) and every template each one is mapped over,
    transitively, each once, in the order a depth-first walk from them meets it."""
    walked = list[str]()
    pending = list(templates)
    while pending:
        current = pending.pop()
        if current in walked:
            continue
        walked.append(current)
        mapped_deps = pipeline.get_template(current)["mapped_deps"].values()
        pending.extend(dep for dep in mapped_deps if dep is not None)
    return walked


def resolve_run_targets(targets: list[str]) -> list[str]:
    """``targets`` for a run that expands mapped stages (``Pipeline.map``) as it goes,
    ``pivot repro``: a name of a stage, a template or one of its instances becomes the name
    ``names.resolve_target`` gives, and the run reaches an instance through its template, which
    adds that instance alone with its chain (``engine.start.plan``'s mapping). An instance is
    checked as ``pivot status`` checks it: when its template expands now, the expansion must add
    it. That expansion saves nothing (``writes``): the run, or its prediction, decides each
    stage afterwards. Any other target is left for the caller to resolve as an output path.

    Raises:
        StageNotFoundError: Naming every instance whose template expands now without it, as
            ``pivot status`` names it.
    """
    from pivot import registry

    pipeline = get_pipeline()
    registered = dict.fromkeys(pipeline.list_stages())
    templates = pipeline.list_templates()
    named = list[str]()
    instances = dict[str, str]()
    for target in targets:
        name = names.resolve_target(target, registered, templates)
        named.append(target if name is None else name)
        if name is not None and registry.template_of(name, templates) is not None:
            instances[target] = name
    if not instances:
        return named
    result, _ = expand_mapped_stages(writes=False)
    available = [*pipeline.list_stages(), *templates]
    pipeline.reset_expansions()
    unknown = [
        target
        for target, name in instances.items()
        if (template := registry.template_of(name, templates)) in result["expanded"]
        and name not in result["expanded"][template]
    ]
    if unknown:
        raise exceptions.StageNotFoundError(unknown, available_stages=available)
    return named


def refuse_template_output_targets(targets: list[str]) -> None:
    """Refuse a target that is an output path a mapped stage (``Pipeline.map``) declares. No
    stage writes it, since each instance writes its own, so it names no stage, whether or not
    the mapped stage has expanded.

    Raises:
        click.ClickException: Naming each such target, its mapped stage and the path each of
            its instances writes instead.
    """
    from pivot import registry
    from pivot.storage import store as store_mod

    pipeline = get_pipeline()
    templates = pipeline.list_templates()
    if not templates:
        return
    store = require_workspace_store()
    declared = store.output_identities_by_path(
        out for name in templates for out in pipeline.get_template(name)["info"]["outs"]
    )
    proj_root = project.get_project_root()
    refusals = list[str]()
    for target in targets:
        path = project.to_relative_path(project.normalize_path(target), proj_root)
        if path not in declared:
            continue
        name = declared[path].producer
        instance = registry.instantiate(pipeline.get_template(name), "<key>", "<key>")
        written = ", ".join(str(store_mod.relative_output_path(out)) for out in instance["outs"])
        refusals.append(
            f"'{target}' is the output path of mapped stage '{name}', which no stage writes: "
            + f"each instance writes its own ({written})"
        )
    if refusals:
        raise click.ClickException(display.join("\n", refusals))


def mapped_target_names(targets: list[str], result: Expansion) -> list[str]:
    """``targets`` with each name of a template (``Pipeline.map``) replaced after an expansion
    (``expand_mapped_stages``), names resolved by ``names.resolve_target``: an expanded template
    by its instances, a template not expanded, or an instance named for one, by the template.
    Any other target, an instance of an expanded template among them, is left for the caller to
    resolve as a stage or a path."""
    from pivot import registry

    pipeline = get_pipeline()
    registered = dict.fromkeys(pipeline.list_stages())
    templates = pipeline.list_templates()
    named = list[str]()
    for target in targets:
        name = names.resolve_target(target, registered, templates)
        if name is None or name in registered:
            named.append(target)
            continue
        template = registry.run_target(name, templates)
        if template not in result["expanded"]:
            named.append(template)
        elif name == template:
            named.extend(result["expanded"][template])
        else:
            named.append(target)
    return named


def not_expanded_target_message(name: str, result: Expansion) -> str:
    """The refusal of a target naming mapped stage ``name``, which ``result`` did not expand,
    saying what it waits for."""
    return display.compose(
        "'{name}' is not yet expanded: {reason}", name=name, reason=result["not_expanded"][name]
    )


def require_expanded_targets(targets: tuple[str, ...], result: Expansion) -> tuple[str, ...]:
    """``mapped_target_names`` for a command that transfers or restores outputs, which a mapped
    stage not yet expanded has none of.

    Raises:
        click.ClickException: A target names such a mapped stage, saying what it waits for.
    """
    named = mapped_target_names(list(targets), result)
    waiting = dict.fromkeys(name for name in named if name in result["not_expanded"])
    if waiting:
        raise click.ClickException(
            display.join("; ", (not_expanded_target_message(name, result) for name in waiting))
        )
    return tuple(named)


def not_expanded_note(waiting: Mapping[str, str]) -> str:
    """The note that names each mapped stage not yet expanded in ``waiting`` (its name to what it
    waits for) under a header that counts them, as `pivot list` and `pivot params` print it, with
    no trailing newline: each reason with its control characters escaped and its URL user-info
    hidden."""
    lines = [f"Mapped stages, not yet expanded ({len(waiting)}):"]
    for name, why in waiting.items():
        shown = display.safe_line(why)
        lines.extend((f"  {name}", f"    {shown}"))
    return "\n".join(lines)


def predicted_start(  # noqa: PLR0913 - the run's options, each as the run takes it
    stages: list[str] | None,
    *,
    single_stage: bool,
    force: bool,
    on_error: OnError,
    all_pipelines: bool,
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    resource_capacity: Mapping[str, int],
    watching: bool,
    allow_missing: bool = False,
    no_commit: bool = False,
    warn: bool = True,
    pipeline: PipelineLike | None = None,
) -> Start:
    """The start of the run a prediction shows (``engine.start.plan``), read-only: each of its
    refusals before any stage, raised as the run raises it, and the plan it starts with, for
    ``pipeline`` (None: the command's). ``pivot repro`` and ``pivot run`` run in parallel, so the
    ``cpu`` capacity is the configured worker count; the cache is the one the configuration
    names, read without creating anything. ``watching`` is the run's ``--watch``: a watch
    session's first run starts in its own mode, and where its start waits for an input or an
    edit (``start.StartInvalid``), the prediction refuses with the error the session shows.
    ``allow_missing`` is the prediction's own ``--allow-missing``; ``no_commit`` is the run's
    ``--no-commit``; without ``warn`` the start warns about nothing.

    Raises:
        PivotError: The run's refusal before any stage.
        OSError: The state-directory check's refusal (``state_dir.start_refusal``).
    """
    from pivot import config
    from pivot.engine import start
    from pivot.executor import core as executor_core

    try:
        return start.plan(
            get_pipeline() if pipeline is None else pipeline,
            stages,
            single_stage=single_stage,
            force=force,
            on_error=on_error,
            all_pipelines=all_pipelines,
            allow_uncached_incremental=allow_uncached_incremental,
            checkout_missing=checkout_missing,
            resource_capacity=resource_capacity,
            cpu_capacity=executor_core.configured_worker_count(),
            cache_dir=config.locate_cache_dir(),
            writes=False,
            watching=watching,
            allow_missing=allow_missing,
            no_commit=no_commit,
            warn=warn,
        )
    except start.StartInvalid as invalid:
        shown = invalid.__cause__
        assert isinstance(shown, exceptions.PivotError | OSError), (
            "a session's start check chains its error"
        )
        raise shown from None


def refuse_as_the_tui_starts(*, tui: bool) -> None:
    """Refuse as a ``--tui`` run refuses before its start, whatever its stages' outcomes: it
    checks that no project file hides a module its resource trackers' children import
    (``executor.admission.refuse_hidden_dependencies`` over ``executor.core.TRACKER_CHILDREN``)
    and raises that check's refusal. The ``--tui`` run (``_run_common.run_tui_with_engine``) and
    each prediction of one, before its start (``predicted_start``), make this one check; without
    ``tui`` there is none. A run's pool makes its own check later (``refuse_as_the_pool_start``)."""
    if not tui:
        return
    from pivot import discovery
    from pivot.executor import admission
    from pivot.executor import core as executor_core

    admission.refuse_hidden_dependencies(
        discovery.import_session_root(), (), executor_core.TRACKER_CHILDREN
    )


def refuse_as_the_pool_start(pipeline: PipelineLike, walked: WalkResult) -> None:
    """Refuse a prediction of a one-shot run as that run refuses where it would start its
    workers: once the settle of the first stage its walk sends to a worker
    (``skip.runs_in_a_worker``) ran, the run's pool checks what its workers would import before
    it starts them, and the run raises that check's refusal
    (``engine.worker_pool.refuse_hidden_dependencies``). The prediction's check reads through
    the walk's view at that point (``WalkResult.pool_start``): the start's writes, each removal
    before any stage, and the writes of each settle ahead of that stage and its own; and a
    restored file's bytes from the walk's model of the cache (``WalkResult.stores``). A run
    whose every stage is cached starts no worker and makes no such check. A watch session's run
    fails each such stage with that refusal instead, which a prediction does not show. A
    working directory the run's writes delete refuses nothing: the run fails each stage it
    sends to a worker when `os.getcwd()` fails, and a prediction shows that stage's decision."""
    if walked.pool_start is None:
        return
    from pivot import registry
    from pivot.engine import worker_pool
    from pivot.executor import admission
    from pivot.storage import lock

    try:
        worker_pool.refuse_hidden_dependencies(
            registry.loader_modules(pipeline),
            lock.ForeseenStores(walked.stores.published, walked.pool_start),
        )
    except admission.DeletedWorkingDirectoryError:
        return


def run_removed_instances(
    targets: list[str] | None, remote: RemoteRef | None, remote_reads: RemoteReads | None
) -> tuple[dict[str, str], View, cache.Published | None]:
    """The instances no plan holds that a ``pivot repro`` of ``targets``, names as ``pivot
    status`` takes them, removes (``status.removed_instances``), each with its mapped stage or
    stage, by the plan that run starts with (``predicted_start``) and that plan's walk
    (``status.walk_plan``), both made silently on a copy of the pipeline, so the instances the
    command's own walk added stay; none where that run refuses before any stage. Beside them,
    that walk's view of the workspace as the run's writes leave it (``WalkResult.workspace``),
    which every removal it foresees, kept or failed partway, deletes from, and its model of the
    cache (``WalkResult.stores.published``), through which a lock its restores leave is read;
    the disk (``workspace.DISK``) and the cache's own objects (None) where that run refuses
    before any stage. The walk reads the command's
    run-cache remote ``remote``, as the run reads its rows, so a producer the run restores from a
    remote row expands its mapped stage here too, through the command's own walk's reads of it
    (``remote_reads``): it reads no row, size or bytes that walk read, and no row of a remote that
    walk found unreachable. A file that cannot be read (``OSError``) counts as
    such a refusal where the start raises it. The walk's expansion of a mapped stage fails that
    stage with such an error, as the run's does (``expansion.plan_reached``), so the stage loses
    no orphan. An instance whose lock cannot be read raises nothing there: the run adds it, fails
    it alone and still removes the orphans. ``pivot status`` asks only this, so it promises
    exactly the removals the run makes, and it names each stage's outcome whatever the run
    refuses."""
    from pivot import status as status_mod
    from pivot.storage import workspace
    from pivot.types import OnError

    pipeline = get_pipeline()
    named = (
        None
        if targets is None
        else names.resolve_targets(
            targets, dict.fromkeys(pipeline.list_stages()), pipeline.list_templates()
        )
    )
    copy = pipeline.expansion_copy()
    try:
        started = predicted_start(
            named,
            single_stage=False,
            force=False,
            on_error=OnError.FAIL,
            all_pipelines=cli_decorators.get_all_pipelines_from_context(),
            allow_uncached_incremental=False,
            checkout_missing=False,
            resource_capacity={},
            watching=False,
            warn=False,
            pipeline=copy,
        )
    except (exceptions.PivotError, OSError):
        return {}, workspace.DISK, None
    walked = status_mod.walk_plan(
        copy, started, remote, force=False, writes=False, remote_reads=remote_reads
    )
    return status_mod.removed_instances(copy, walked), walked.workspace, walked.stores.published


def get_workspace_store() -> WorkspaceStore | None:
    """Get a WorkspaceStore for display/path resolution, or None if no pipeline."""
    store_mod = importlib.import_module("pivot.storage.store")

    pipeline = cli_decorators.get_pipeline_from_context()
    if pipeline is None:
        return None
    return store_mod.WorkspaceStore(
        project_root=project.get_project_root(),
        pipeline_name=pipeline.name,
        input_bindings=pipeline.input_bindings,
    )


def require_workspace_store() -> WorkspaceStore:
    """Get the WorkspaceStore for the Pipeline in context, raising NoPipelineError if none."""
    store = get_workspace_store()
    if store is None:
        raise NoPipelineError()
    return store


def own_member_skip(
    cache_dir: pathlib.Path,
    *,
    attribute_listing_errors: bool = False,
    refuse_unreadable_lock: bool = False,
    foresee: lock.ForeseenStores | None,
) -> track.PvtSkip:
    """The skip that leaves a stage's own ``*.pvt`` member out of what this command discovers
    (``member_skip.own_member_skip``): the loaded pipeline's stages (none without a pipeline)
    decide their outputs, and every other stage's recorded lock or ``--no-commit`` record
    decides its own. ``cache_dir`` is the cache object root. ``attribute_listing_errors``
    (checkout's) raises ``ownership.ListingLookupError`` for an output whose listing lookup
    fails (``ownership.members_reader``). Each ``*.pvt`` in an output of a loaded stage whose
    lock raises ``OSError`` is that stage's, as the run and ``pivot status`` take it;
    ``refuse_unreadable_lock`` (checkout's and verify's, which act on the files) raises that
    error instead. ``foresee`` is how each loaded stage's lock is read
    (``ownership.locked_output``): ``pivot status``'s writes nothing."""
    from pivot import config
    from pivot.storage import member_skip

    pipeline = cli_decorators.get_pipeline_from_context()
    return member_skip.own_member_skip(
        project.get_project_root(),
        get_all_stages() if pipeline is not None else {},
        config.locate_state_dir(),
        cache_dir,
        attribute_listing_errors=attribute_listing_errors,
        refuse_unreadable_lock=refuse_unreadable_lock,
        foresee=foresee,
    )


def restorable_tracked_files(
    cache_dir: pathlib.Path,
    tracked: Mapping[str, track.PvtData],
    *,
    checkout_modes: list[CheckoutMode],
    force: bool = False,
    listing_errors: dict[pathlib.Path, OSError] | None = None,
) -> Effects:
    """What the restores of the paths of ``tracked`` (the checkout's discovered ``.pvt`` files)
    the workspace lacks leave, whose objects the cache at ``cache_dir`` (the cache object root)
    holds: a file's object, or a directory's listing and every file object it names, read on the
    disk as checkout finds it. A checkout with no targets restores them before any stage reads
    them, so its expansion of the mapped stages (``expand_mapped_stages``'s ``restorable``)
    starts from what they leave: each entry they write (``restore_record.Restored``, a symlink with
    the real path it names included), each entry they delete and each directory they make
    writable. Checkout starts their restores in the order of ``tracked`` (one task per path,
    ``_checkout_restore``), so each is foreseen after the ones before it, through one
    ``cache.ForeseenRestores`` (``executor.tracked_restore.foresee_restore``), as the run's plan
    foresees its restores in its own order; restores that run at once are foreseen as if each
    ended before the next began. With ``force`` (`pivot checkout --force`), which replaces each
    tracked path the workspace holds too, that replacement is foreseen in its turn, with the
    entry in place, for the bits it sets and what it writes.

    This is not the run's rule (``executor.core.verify_tracked_files``): the run stops
    before any stage when one tracked path cannot be restored, while checkout restores and
    reports each path itself, so one corrupt or missing listing leaves that path out here and
    every other path is still restored. ``listing_errors``, which only checkout passes,
    receives each directory whose listing lookup raised an ``OSError``, left out here too;
    without it that ``OSError`` propagates."""
    from pivot import config, types
    from pivot.executor import tracked_restore
    from pivot.storage import cache as cache_mod
    from pivot.storage import naming, workspace
    from pivot.storage import track as track_mod

    project_root = project.get_project_root()
    state_dir = functools.cache(config.locate_state_dir)
    links_refused = naming.register_refuses_links(
        lambda: (state_dir(), cache_dir.parent),
        project_root,
        checkout_modes,
    )
    published = cache_mod.Published(cache_dir)
    foreseen: cache_mod.ForeseenRestores | None = None
    effects = workspace.Effects.none()
    for path, data in tracked.items():
        present = pathlib.Path(path).exists()
        if present and not force:
            continue
        record = track_mod.pvt_to_hash_info(data)
        members: listing.DirListing | None = None
        if types.is_dir_hash(record):
            try:
                members = track_mod.tracked_members(
                    pathlib.Path(path),
                    data,
                    cache_dir,
                    published=published,
                    view=workspace.DISK,
                )
            except (exceptions.ListingMissingError, exceptions.CorruptListingError):
                continue
            except OSError as error:
                if listing_errors is None:
                    raise
                listing_errors[pathlib.Path(path)] = error
                continue
        if not all(
            cache_mod.resolve_cache_object_path(cache_dir, content_hash) is not None
            for content_hash in cache_mod.restore_objects(record, members)
        ):
            continue
        if foreseen is None:
            foreseen = cache_mod.ForeseenRestores(
                links_refused, workspace.Foreseen.empty(), state_dir()
            )
        with foreseen.workspace.recording(effects):
            tracked_restore.foresee_restore(
                pathlib.Path(path),
                record,
                members,
                cache_dir,
                checkout_modes,
                foreseen=foreseen,
                published=published,
                project_root=project_root,
            )
    if foreseen is not None:
        effects.writable.update(foreseen.workspace.bits())
    return effects


def _json_default(obj: Any) -> Any:  # noqa: ANN401 - json.dumps default requires Any
    """Handle non-standard JSON types in JSONL output."""
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, set):
        # Convert to sorted list for JSON serialization (deterministic output)
        # Cast needed because isinstance(obj, set) doesn't narrow the element type
        return sorted(cast("set[Any]", obj), key=str)
    # Let json.dumps raise TypeError for truly unserializable types
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def emit_jsonl(event: object) -> None:
    """Emit a single JSONL event to stdout with flush for streaming.

    Handles StrEnum values automatically. Sets are converted to sorted lists. A non-finite
    float is written as a string (``display.to_json``). Other non-serializable types will
    raise TypeError.
    """
    print(display.to_json(event, default=_json_default), flush=True)


def get_cli_context(ctx: click.Context) -> CliContext:
    """Get CLI context with defaults if not set."""
    if ctx.obj:
        return ctx.obj
    # Return dict matching CliContext structure to avoid circular import
    return {"verbose": False, "quiet": False}


def stages_to_list(stages: tuple[str, ...]) -> list[str] | None:
    """Convert Click's stage tuple to list or None if empty."""
    return list(stages) if stages else None


def resolve_stage_names(stages: list[str] | None) -> list[str] | None:
    """The registered stages ``stages`` name (``names.resolve_targets``, no mapped stage among
    the names it takes).

    Raises StageNotFoundError naming every target that names no registered stage, or several.
    """
    if not stages:
        return stages
    return names.resolve_targets(stages, dict.fromkeys(list_stages()), ())


def remote_run_cache_ref(flag: bool | None, *, remote_name: str | None = None) -> RemoteRef | None:
    """The remote whose run-cache rows the command reads (`pivot repro`, `status`, `pull`) or
    sends (`pivot push`): the remote ``remote_name`` (`push -r NAME`; None: the default remote)
    when ``--remote-run-cache`` is given (``flag`` True), or when neither it nor
    ``--no-remote-run-cache`` is (``flag`` None) and ``remote.run_cache`` is true; None
    otherwise. A remote it cannot open is refused (``_remote_ref``)."""
    from pivot import config

    return _remote_ref(
        flag, "--remote-run-cache", "remote.run_cache", config.get_remote_run_cache, remote_name
    )


def push_ref(flag: bool | None) -> RemoteRef | None:
    """The remote `pivot repro` pushes each stage it finishes to: the default remote when
    ``--push`` is given (``flag`` True), or when neither it nor ``--no-push`` is (``flag`` None)
    and ``remote.push_on_repro`` is true; None otherwise. Refused as ``remote_run_cache_ref``
    refuses."""
    from pivot import config

    return _remote_ref(
        flag, "--push", "remote.push_on_repro", config.get_remote_push_on_repro, None
    )


def _remote_ref(
    flag: bool | None,
    option: str,
    key: str,
    configured: Callable[[], bool],
    remote_name: str | None,
) -> RemoteRef | None:
    """The remote ``remote_name`` (None: the default remote) when ``flag`` asks for it
    (``option`` given: True; its ``--no-`` form: False), or when there is no flag (None) and the
    config ``key`` is true (``configured``, read only then); None otherwise. The remote is opened
    once (``sync.create_remote_from_name``); one it cannot open (no remote configured, several
    and no ``default_remote``, no remote of that name, the backend's library not installed) is
    refused, exit 1, naming what asked for it (and, for ``key``, how to turn it off), then the
    cause, which names the setting to fix."""
    from pivot.remote import run_cache

    try:
        return run_cache.configured_remote(
            flag, remote_name=remote_name, option=option, key=key, configured=configured
        )
    except exceptions.RemoteError as error:
        raise click.ClickException(error.format_user_message()) from error


# A --watch, --serve or --tui session takes neither remote option: the refusal of either one
# there, and the note for a config key that would turn one on
_REMOTE_OPTIONS_IN_A_SESSION = (
    "--push and --remote-run-cache do not work with --watch, --serve or --tui: "
    + "use a one-shot repro command."
)
_REMOTE_KEYS_IN_A_SESSION = (
    "remote.run_cache and remote.push_on_repro do not apply with --watch, --serve or --tui: this "
    + "session reads and pushes no run-cache row."
)


class _RemoteMode(enum.Enum):
    """How a mode of `pivot repro` takes the remote options (``_remote_mode``); a prediction's
    value is its option, as its messages name it."""

    SESSION = "session"
    """A --watch, --serve or --tui session, with --dry-run or --explain too: neither remote."""
    DRY_RUN = "--dry-run"
    """--dry-run outside a session: it reads the remote's rows and pushes nothing."""
    EXPLAIN = "--explain"
    """--explain outside a session, with --dry-run too: as ``DRY_RUN``."""
    RUN = "run"
    """A one-shot run: it reads the remote's rows and pushes each stage it finishes."""


def _remote_mode(
    *, watch: bool, serve: bool, tui: bool, dry_run: bool, explain: bool
) -> _RemoteMode:
    """The mode of `pivot repro`'s flags, as the remote options read it."""
    if watch or serve or tui:
        return _RemoteMode.SESSION
    if explain:
        return _RemoteMode.EXPLAIN
    if dry_run:
        return _RemoteMode.DRY_RUN
    return _RemoteMode.RUN


def refuse_remote_options(  # noqa: PLR0913 - one flag per mode that decides
    remote_run_cache: bool | None,
    push: bool | None,
    *,
    watch: bool,
    serve: bool,
    tui: bool,
    dry_run: bool,
    explain: bool,
) -> None:
    """Refuse (exit 2) a remote option of `pivot repro` that its mode does not take: a --watch,
    --serve or --tui session takes neither ``--remote-run-cache`` nor ``--push``, with --dry-run
    or --explain too; else --dry-run and --explain finish no stage, so they take no ``--push``.
    """
    mode = _remote_mode(watch=watch, serve=serve, tui=tui, dry_run=dry_run, explain=explain)
    if mode is _RemoteMode.SESSION and (remote_run_cache or push):
        raise click.UsageError(_REMOTE_OPTIONS_IN_A_SESSION)
    if mode in (_RemoteMode.DRY_RUN, _RemoteMode.EXPLAIN) and push:
        why = (
            "it finishes no stage" if mode is _RemoteMode.EXPLAIN else "a dry run finishes no stage"
        )
        raise click.UsageError(f"--push cannot be used with {mode.value}: {why}")


def repro_remote_refs(  # noqa: PLR0913 - one flag per mode that decides
    remote_run_cache: bool | None,
    push: bool | None,
    *,
    watch: bool,
    serve: bool,
    tui: bool,
    dry_run: bool,
    explain: bool,
) -> tuple[RemoteRef | None, RemoteRef | None]:
    """The remotes a `pivot repro` run reads run-cache rows from (``remote_run_cache_ref``) and
    pushes each stage it finishes to (``push_ref``), from ``--remote-run-cache`` and ``--push``
    (None: neither form given) and their config keys, each resolved once, before any stage. The
    options are those ``refuse_remote_options`` takes, which refuses the others first.

    A --watch, --serve or --tui session, with --dry-run or --explain too, gets neither remote: a
    config key that would turn one on there is named once on stderr. Else --dry-run and --explain
    resolve both remotes as the run does, so they refuse a remote the run cannot open,
    ``remote.push_on_repro``'s included; that key, when it gives a remote, is then named once on
    stderr, and nothing is pushed. They read the remote's rows through the walk of the run's plan
    (``status.walk_plan``). Only a one-shot run, and --dry-run and --explain outside those
    sessions, get the remote they read rows from."""
    from pivot import config

    mode = _remote_mode(watch=watch, serve=serve, tui=tui, dry_run=dry_run, explain=explain)
    match mode:
        case _RemoteMode.SESSION:
            if (remote_run_cache is None and config.get_remote_run_cache()) or (
                push is None and config.get_remote_push_on_repro()
            ):
                click.echo(_REMOTE_KEYS_IN_A_SESSION, err=True)
            return None, None
        case _RemoteMode.DRY_RUN | _RemoteMode.EXPLAIN:
            run_cache_remote = remote_run_cache_ref(remote_run_cache)
            if push_ref(push) is not None:
                click.echo(
                    f"remote.push_on_repro does not apply to {mode.value}: it pushes nothing",
                    err=True,
                )
            return run_cache_remote, None
        case _RemoteMode.RUN:
            return remote_run_cache_ref(remote_run_cache), push_ref(push)


def row_pushes_line(head: str, pushes: Iterable[RowPush], *, not_committed: bool) -> str:
    """``head``, then how many of ``pushes`` had each outcome, in the order of
    ``RowPush.outcome``; ``not committed`` only where a run counts it (`pivot repro --push`)."""
    counts = collections.Counter(pushed.outcome for pushed in pushes)
    parts = [
        f"{counts['created']} created",
        f"{counts['already']} already on the remote",
        f"{counts['repaired']} repaired",
        f"{counts['replaced']} replaced",
        f"{counts['unreadable']} unreadable",
        f"{counts['no_row']} without a row",
        *([f"{counts['not_committed']} not committed"] if not_committed else []),
        f"{counts['failed']} failed",
    ]
    return f"{head}: {', '.join(parts)}"


class TransferProgress:
    """Context manager for transfer progress bars."""

    _action: str
    _bar: async_tqdm[Any] | None
    _show: bool

    def __init__(self, action: str, *, quiet: bool = False) -> None:
        self._action = action
        self._bar = None
        self._show = sys.stderr.isatty() and not quiet

    def __enter__(self) -> TransferProgress:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        if self._bar is not None:
            self._bar.close()

    def callback(self, completed: int, total: int, filename: str) -> None:
        if not self._show:
            return
        if self._bar is None:
            self._bar = async_tqdm(
                total=total,
                file=sys.stderr,
                dynamic_ncols=True,
                leave=False,
                unit="file",
            )
        self._bar.desc = f"{self._action} {display.escape_control(filename)}"
        self._bar.update(completed - self._bar.n)


def print_transfer_errors(errors: list[str], max_shown: int = 5) -> None:
    """Print transfer errors with truncation for long lists."""
    if not errors:
        return
    for err in errors[:max_shown]:
        shown = display.safe_line(err)
        click.echo(f"  Error: {shown}", err=True)
    if len(errors) > max_shown:
        click.echo(f"  ... and {len(errors) - max_shown} more errors", err=True)
