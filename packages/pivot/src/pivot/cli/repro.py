"""DAG-aware pipeline execution with full dependency resolution.

The `pivot repro` command runs stages with their dependencies, supporting
watch mode for continuous re-execution on file changes.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import datetime
import logging
import pathlib
import signal
import socket
import threading
import time
import uuid
from collections.abc import (  # noqa: TC003 - used in signatures
    Awaitable,
    Callable,
    Collection,
    Mapping,
)
from typing import TYPE_CHECKING

import anyio
import click

from pivot import config, display, exceptions, expansion, project, registry
from pivot import state_dir as state_dir_mod
from pivot.cli import _run_common, completion, is_standalone_invocation, leave_out_dry_run
from pivot.cli import decorators as cli_decorators
from pivot.cli import helpers as cli_helpers
from pivot.cli import targets as cli_targets
from pivot.engine import engine, sinks
from pivot.engine import graph as engine_graph
from pivot.engine import sources as engine_sources
from pivot.engine import watch as engine_watch
from pivot.types import (
    DisplayCategory,
    ExecutionResultEvent,
    OnError,
    RunEventType,
    SchemaVersionEvent,
    StageExplanation,
    categorize_stage_result,
)

if TYPE_CHECKING:
    from types import FrameType

    import networkx as nx

    from pivot.cli import console as tui_console
    from pivot.cli.status import Explained
    from pivot.executor import ExecutionSummary
    from pivot.remote.run_cache import RemoteRef, RowPush
    from pivot.status import WalkResult


_logger = logging.getLogger(__name__)


def _configure_watch_sources(
    eng: engine.Engine,
    watch_source: engine_sources.FilesystemSource,
    *,
    force: bool,
    stages: list[str] | None,
) -> None:
    """Configure sources for watch mode: one startup run, then filesystem changes.

    The startup run takes the session's run options, which ``eng`` holds, as every later run
    does. Its request leaves the error mode to the session, and the engine gives it the
    session's mode when it takes the request, so a ``set_on_error`` accepted during the startup
    snapshot reaches it. It uses normal skip detection, so only stale stages execute unless
    ``force`` is set.
    """
    eng.add_source(watch_source)
    eng.add_source(
        engine_sources.OneShotSource.from_request(
            eng.session_request(
                stages, force=force, reason="watch:initial:forced" if force else "watch:initial"
            )
        )
    )


def _watch_paths_from_registry(
    all_stages: dict[str, registry.RegistryStageInfo],
) -> list[pathlib.Path]:
    store = cli_helpers.get_workspace_store()
    if store is None:
        return []
    artifact_paths = engine_watch.build_artifact_paths(all_stages, store)
    return engine_watch.get_watch_paths(project.get_project_root(), artifact_paths)


def _configure_oneshot_source(
    eng: engine.Engine,
    stages: list[str] | None,
    *,
    force: bool,
    resource_capacity: dict[str, int],
    no_commit: bool,
    on_error: OnError,
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    remote_run_cache: RemoteRef | None,
    push: RemoteRef | None,
) -> None:
    """Configure OneShotSource for non-watch mode."""
    eng.add_source(
        engine_sources.OneShotSource(
            stages=stages,
            force=force,
            reason="cli",
            single_stage=False,  # Always resolve deps for repro
            resource_capacity=resource_capacity,
            no_commit=no_commit,
            on_error=on_error,
            allow_uncached_incremental=allow_uncached_incremental,
            checkout_missing=checkout_missing,
            remote_run_cache=remote_run_cache,
            push=push,
        )
    )


def _expansion_wanted(
    targets: list[str] | None, templates: Mapping[str, registry.MapTemplate]
) -> dict[str, dict[str, set[str]]]:
    """The keys each mapped stage adds when the dry run expands it: those the run's targets name
    (``expansion.mapped_targets``), and, for a mapped stage over the instances of one of those,
    which the run does not reach, the keys of that one, since it expands over them. The dry run
    expands every mapped stage, outside the run's execution order too, and over those keys each
    instance reads only instances the expansion adds."""
    if not targets:
        return {}
    wanted = expansion.mapped_targets(targets, templates)[1]
    added = True
    while added:
        added = False
        for name, template in templates.items():
            restricted = [wanted[dep] for dep in template["mapped_deps"].values() if dep in wanted]
            if name not in wanted and restricted:
                wanted[name] = {key: set[str]() for keys in restricted for key in keys}
                added = True
    return wanted


def _get_explanations(  # noqa: PLR0913 - the run's options, each shown as the run takes it
    stages_list: list[str] | None,
    force: bool = False,
    allow_missing: bool = False,
    no_commit: bool = False,
    allow_uncached_incremental: bool = False,
    *,
    resource_capacity: Mapping[str, int],
    leave_out: bool = False,
    checkout_missing: bool = False,
    remote: RemoteRef | None = None,
) -> Explained:
    """Resolve dependencies, build graph, and return stage explanations, with a row for each
    mapped stage that does not expand (``status_cli.explain_rows``), and each orphaned instance
    the run would remove, mapped to its stage or mapped stage (``status.orphaned_instances``): of
    each stage the run holds and each mapped stage it expands without refusing
    (``cli_helpers.removing_stages``), unless it commits nothing. The targets resolve as
    `pivot status` resolves them (``cli_helpers.resolve_mapped_targets``: a mapped stage not
    expanded stands for its producer), and a missing dependency stops it unless
    ``allow_missing``. With ``remote`` (``--remote-run-cache``), the run-cache walk on it decides
    each stage, the mapped stages' producers included (``status.walk_run_cache``).

    The refusals of the run before any stage starts are raised, before anything is shown,
    exactly when and in the order the run raises them: its registration in the cache, which
    refuses an object store that is a mount of its own (``naming.require_shared_store``), its
    check of the tracked files (``cli_helpers.run_start_tracked_files``, none with
    ``allow_missing``, which only a prediction takes), its check of the dependencies after its
    ``checkout_missing`` restore (``cli_helpers.run_dependency_refusal``), its check of the
    incremental outputs and its check of each stage's resource request against
    ``resource_capacity`` (``--resources``) and the configured capacities
    (``cli_helpers.run_start_refusal``), all before the expansion reads params.yaml. Each
    stage, the mapped stages' producers included, is decided as if each missing tracked file
    that the ``checkout_missing`` restore brings back were present, however the stage reads it
    (``status.walk_run_cache``).
    Each mapped stage adds the instances ``expansion.plan_instances`` plans over the run's checks
    (the keys its targets name, the tracked files a run given targets leaves missing, and its two
    flags), or fails with the run's reason.

    In leave-out mode (``repro --all --keep-going``, which refuses ``allow_missing``) it shows
    what that run would do instead, with ``checkout_missing``
    (``leave_out_dry_run.explanations``).

    Shared by --explain and --dry-run modes.
    """
    if leave_out:
        return leave_out_dry_run.explanations(
            stages_list,
            force=force,
            no_commit=no_commit,
            allow_uncached_incremental=allow_uncached_incremental,
            resource_capacity=resource_capacity,
            checkout_missing=checkout_missing,
            remote=remote,
        )
    from pivot import status as status_mod
    from pivot.cli import status as status_cli
    from pivot.executor import core as executor_core
    from pivot.storage import naming, ownership

    if allow_missing:
        # The check of the tracked files is left out, not the run's registration in the cache
        naming.require_shared_store(config.locate_cache_dir())
        found = executor_core.MissingTrackedFiles(
            missing=ownership.MissingTracked(paths=[], checkout_attempted=checkout_missing),
            restorable={},
            restored={},
        )
    else:
        # A run given targets tolerates a missing tracked file no loaded stage's output holds
        found = cli_helpers.run_start_tracked_files(
            tolerated=bool(stages_list), checkout_missing=checkout_missing
        )
        missing = cli_helpers.run_dependency_refusal(found, scoped=bool(stages_list))
        if missing is not None:
            raise missing
    order = cli_helpers.run_order(stages_list)
    # Before the expansion, which reads params.yaml: the run checks these before it loads it
    refusal = cli_helpers.run_start_refusal(
        order,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
        resource_capacity=resource_capacity,
    )
    if refusal is not None:
        raise refusal
    pipeline = cli_helpers.get_pipeline()
    templates = {name: pipeline.get_template(name) for name in pipeline.list_templates()}
    checks = expansion.InstanceChecks(
        wanted=_expansion_wanted(stages_list, templates),
        missing_tracked=found.missing,
        allow_uncached_incremental=allow_uncached_incremental,
        force=force,
    )
    known: dict[str, StageExplanation] | None = None
    walked: WalkResult | None = None
    if remote is None:
        result, known = cli_helpers.expand_mapped_stages(
            force=force,
            allow_missing=allow_missing,
            restorable=found.restorable,
            linked=found.linked,
            checks=checks,
        )
    else:
        result, walked = cli_helpers.expand_mapped_stages_walked(
            remote,
            force=force,
            allow_missing=allow_missing,
            restorable=found.restorable,
            linked=found.linked,
            checks=checks,
        )
    removing = (
        []
        if no_commit
        else cli_helpers.removing_stages(
            result,
            order,
            force=force,
            allow_uncached_incremental=allow_uncached_incremental,
            resource_capacity=resource_capacity,
        )
    )
    orphans = status_mod.orphaned_instances(pipeline, result, removing)
    stages_list, shown_templates = cli_helpers.resolve_mapped_targets(stages_list, result)
    all_stages = cli_helpers.get_all_stages()

    graph = engine_graph.build_graph(all_stages)

    explanations = status_mod.get_pipeline_explanations(
        stages_list,
        single_stage=False,
        all_stages=all_stages,
        pipeline=pipeline,
        force=force,
        allow_missing=allow_missing,
        graph=graph,
        known=known,
        restorable=found.restorable,
        linked=found.linked,
        remote=remote,
        walked=walked,
    )
    return status_cli.Explained(
        explanations=explanations,
        rows=status_cli.explain_rows(result, shown_templates, pipeline),
        orphans=orphans,
        left_out_targets={},
    )


def _output_explain(  # noqa: PLR0913 - the run's options, each shown as the run takes it
    stages_list: list[str] | None,
    force: bool = False,
    allow_missing: bool = False,
    no_commit: bool = False,
    allow_uncached_incremental: bool = False,
    *,
    resource_capacity: Mapping[str, int],
    leave_out: bool = False,
    checkout_missing: bool = False,
    remote: RemoteRef | None = None,
) -> None:
    """Output detailed stage explanations using status logic, through the run-cache walk on
    ``remote`` when given (``_get_explanations``).

    Raises:
        TargetsLeftOutError: In leave-out mode, after the output, naming each target the run
            would leave out, as the run does.
    """
    from pivot import status as status_mod
    from pivot.cli import console as tui_console_mod
    from pivot.cli import status as status_cli

    explained = _get_explanations(
        stages_list,
        force,
        allow_missing,
        no_commit,
        allow_uncached_incremental,
        resource_capacity=resource_capacity,
        leave_out=leave_out,
        checkout_missing=checkout_missing,
        remote=remote,
    )
    pipeline = cli_helpers.get_pipeline()
    status_cli.output_explain_text(
        explained.explanations,
        rows=[
            *explained.rows,
            *(
                tui_console_mod.ExplainRow(status_cli.ORPHANED_ROW, row["name"], row["reason"])
                for row in status_mod.orphaned_status(pipeline, explained.orphans)
            ),
        ],
    )
    if explained.left_out_targets:
        raise exceptions.TargetsLeftOutError(explained.left_out_targets)


def _dry_run(  # noqa: PLR0913 - the run's options, each shown as the run takes it
    stages_list: list[str] | None,
    force: bool,
    as_json: bool,
    allow_missing: bool,
    quiet: bool,
    no_commit: bool,
    allow_uncached_incremental: bool,
    *,
    resource_capacity: Mapping[str, int],
    leave_out: bool = False,
    checkout_missing: bool = False,
    remote: RemoteRef | None = None,
) -> None:
    """Show what would run without executing. A mapped stage not yet expanded would run: the
    run expands it once its producer is current, then runs its instances. A mapped stage the run
    refuses to expand would not run: the run fails it, and blocks each mapped stage behind it
    (``status_cli.DRY_RUN_SHOWN`` says how each such row is listed). An instance whose key left
    its producer's listing, or that a stage keeps from when it was mapped, would be removed
    (``status.orphaned_instances``); nothing is. With ``remote`` (``--remote-run-cache``), the
    run-cache walk decides each stage, and the JSON of a stage it resolves says where from
    (``source``).

    Raises:
        TargetsLeftOutError: In leave-out mode, after the output, naming each target the run
            would leave out, as the run does; under ``--quiet`` too, which prints nothing.
    """

    explained = _get_explanations(
        stages_list,
        force,
        allow_missing,
        no_commit,
        allow_uncached_incremental,
        resource_capacity=resource_capacity,
        leave_out=leave_out,
        checkout_missing=checkout_missing,
        remote=remote,
    )
    pipeline = cli_helpers.get_pipeline()
    removals = {
        instance: expansion.orphan_reason(pipeline, stage)
        for instance, stage in explained.orphans.items()
    }

    if not quiet or as_json:
        _run_common.output_dry_run(
            explained.explanations, explained.rows, removals, as_json=as_json
        )
    if explained.left_out_targets:
        raise exceptions.TargetsLeftOutError(explained.left_out_targets)


def _refused_dependencies(targets: list[str], refused: Collection[str]) -> list[str]:
    """Each of ``refused`` that a run of ``targets`` would still run, as a dependency, reached
    as the run reaches it (``expansion.mapped_targets``): an instance of a mapped stage runs
    when its mapped stage is reached for every key (no entry in the keys the expansion wants)
    or for the instance's own key."""
    pipeline = cli_helpers.get_pipeline()
    templates = {name: pipeline.get_template(name) for name in pipeline.list_templates()}
    graph_targets, wanted = expansion.mapped_targets(targets, templates)
    reached = set(
        engine_graph.get_execution_order(cli_helpers.build_dag(), graph_targets, single_stage=False)
    )
    names = list[str]()
    for name in refused:
        template = registry.template_of(name, templates)
        if template is None:
            if name in reached:
                names.append(name)
        elif template in reached and (
            template not in wanted or name.removeprefix(f"{template}@") in wanted[template]
        ):
            names.append(name)
    return sorted(names)


def _run_pipeline(
    stages_list: list[str] | None,
    *,
    watch: bool,
    force: bool,
    quiet: bool,
    tui: bool,
    as_json: bool,
    show_output: bool,
    debounce: int,
    tui_log: pathlib.Path | None,
    no_commit: bool,
    on_error: OnError,
    pipeline_files: list[pathlib.Path],
    serve: bool,
    resource_capacity: dict[str, int],
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    remote_run_cache: RemoteRef | None,
    push: RemoteRef | None,
    refused: Mapping[str, str],
    hook_planned: bool,
) -> dict[str, ExecutionSummary] | None:
    """Run pipeline with unified watch/non-watch execution.

    Returns execution results for non-watch mode, None for watch mode.
    """
    from pivot.cli import console as tui_console_mod
    from pivot.engine import graph as engine_graph

    # Emit schema version early for JSONL mode (even if no stages to run)
    if as_json:
        cli_helpers.emit_jsonl(
            SchemaVersionEvent(
                type=RunEventType.SCHEMA_VERSION, version=_run_common.JSONL_SCHEMA_VERSION
            )
        )
        _run_common.emit_refused(refused)

    # Build DAG and get execution order for TUI display. The DAG holds a mapped stage
    # (Pipeline.map), not its instances: an instance is reached through its mapped stage.
    graph = cli_helpers.build_dag()
    templates = cli_helpers.get_pipeline().list_templates()
    graph_targets = (
        None
        if stages_list is None
        else list(dict.fromkeys(registry.template_of(s, templates) or s for s in stages_list))
    )
    nothing_planned = hook_planned and stages_list == []
    execution_order = (
        []
        if nothing_planned
        else engine_graph.get_execution_order(graph, graph_targets, single_stage=False)
    )

    if nothing_planned or (not execution_order and not watch):
        # Emit execution result for JSONL mode
        if as_json:
            cli_helpers.emit_jsonl(
                ExecutionResultEvent(
                    type=RunEventType.EXECUTION_RESULT,
                    ran=0,
                    skipped=0,
                    failed=len(refused),
                    failed_stages=sorted(refused),
                    total_duration_ms=0.0,
                    timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                )
            )
        elif refused and not quiet and not tui:
            console = tui_console_mod.Console()
            console.summary(0, 0, 0, 0, len(refused), 0.0)
            console.failed_stages(sorted(refused))
        return _run_common.refused_results(refused)

    # Set up run_id if using TUI
    run_id: str | None = None
    if tui:
        run_id = str(uuid.uuid4())[:8]

    # Set up console for plain text output
    console: tui_console_mod.Console | None = None
    if not quiet and not as_json and not tui:
        console = tui_console_mod.Console()

    # Set up JSONL callback (schema version already emitted above)
    jsonl_callback: Callable[[dict[str, object]], None] | None = None
    if as_json:
        jsonl_callback = cli_helpers.emit_jsonl

    if watch:
        return _run_watch_mode(
            stages_list=stages_list,
            execution_order=execution_order,
            graph=graph,
            quiet=quiet,
            tui=tui,
            as_json=as_json,
            show_output=show_output,
            debounce=debounce,
            tui_log=tui_log,
            on_error=on_error,
            serve=serve,
            force=force,
            run_id=run_id,
            console=console,
            jsonl_callback=jsonl_callback,
            no_commit=no_commit,
            resource_capacity=resource_capacity,
            pipeline_files=pipeline_files,
        )

    return _run_oneshot_mode(
        stages_list=stages_list,
        execution_order=execution_order,
        graph=graph,
        quiet=quiet,
        tui=tui,
        as_json=as_json,
        show_output=show_output,
        tui_log=tui_log,
        force=force,
        no_commit=no_commit,
        on_error=on_error,
        resource_capacity=resource_capacity,
        allow_uncached_incremental=allow_uncached_incremental,
        checkout_missing=checkout_missing,
        run_id=run_id,
        console=console,
        jsonl_callback=jsonl_callback,
        remote_run_cache=remote_run_cache,
        push=push,
        refused=refused,
    )


def _run_watch_mode(  # noqa: PLR0913 - many params needed for different modes
    stages_list: list[str] | None,
    execution_order: list[str],
    graph: nx.DiGraph[str],
    *,
    quiet: bool,
    tui: bool,
    as_json: bool,
    show_output: bool,
    debounce: int,
    tui_log: pathlib.Path | None,
    on_error: OnError,
    serve: bool,
    force: bool,
    run_id: str | None,
    console: tui_console.Console | None,
    jsonl_callback: Callable[[dict[str, object]], None] | None,
    no_commit: bool,
    resource_capacity: dict[str, int],
    pipeline_files: list[pathlib.Path],
) -> None:
    """Run watch mode with unified event-driven execution."""

    from pivot.engine import graph as engine_graph

    # Use async serve mode for headless daemon
    if serve and not tui:
        return _run_serve_mode(
            stages_list,
            force=force,
            quiet=quiet,
            as_json=as_json,
            show_output=show_output,
            jsonl_callback=jsonl_callback,
            debounce=debounce,
            on_error=on_error,
            no_commit=no_commit,
            pipeline_files=pipeline_files,
            resource_capacity=resource_capacity,
        )

    # Build bipartite graph for watch paths: a mapped stage's inputs are watched as a stage's
    all_stages = cli_helpers.get_graph_stages()
    engine_graph.build_graph(all_stages)  # Cycle check only (graph result unused)
    watch_paths = _watch_paths_from_registry(all_stages)

    # Sort for display: group matrix variants together while preserving DAG structure
    display_order = _run_common.sort_for_display(execution_order, graph) if execution_order else []

    pipeline = cli_decorators.get_pipeline_from_context()
    use_all_pipelines = cli_decorators.get_all_pipelines_from_context()

    if tui and run_id:
        # TUI mode with async Engine via RPC
        try:
            import pivot_tui.run as tui_run
        except ImportError as err:
            raise click.UsageError(
                "The TUI requires the 'pivot-tui' package. Install it with: pip install 'pivot[tui]' or: uv pip install pivot-tui"
            ) from err

        from pivot import project
        from pivot.engine import agent_rpc

        state_dir = state_dir_mod.ensure_state_dir(project.get_project_root())
        socket_path = state_dir / "agent.sock"
        # Claims the socket's path before any worker or the TUI starts: refuses while another
        # server holds it or answers on the socket. The source adopts the claim and holds it
        # until its listener closes, also after this block ends while the engine thread serves.
        with agent_rpc.claim_socket(socket_path) as claim:
            app = tui_run.PivotApp(
                stage_names=display_order,
                tui_log=tui_log,
                watch_mode=True,
                no_commit=no_commit,
                serve=serve,
                socket_path=socket_path,
            )
            # Construct on the CLI thread before the engine starts so quit owns watcher shutdown
            # even during startup fingerprinting before FilesystemSource.run().
            watch_source = engine_sources.FilesystemSource(
                watch_paths=watch_paths, debounce_ms=debounce
            )
            watch_engine: engine.Engine | None = None

            def conditions() -> dict[str, object]:
                error = watch_engine.pipeline_error if watch_engine is not None else None
                return {engine.PIPELINE_ERROR_CONDITION: error}

            async def watch_engine_fn(socket_ready: threading.Event) -> None:
                nonlocal watch_engine
                async with engine.Engine(
                    pipeline=pipeline,
                    all_pipelines=use_all_pipelines,
                    pipeline_files=pipeline_files,
                    targets=stages_list,
                    resource_capacity=resource_capacity,
                    no_commit=no_commit,
                    on_error=on_error,
                ) as eng:
                    watch_engine = eng
                    _run_common.configure_result_collector(eng)
                    _run_common.configure_output_sink(
                        eng,
                        quiet=quiet,
                        as_json=as_json,
                        use_console=False,
                        jsonl_callback=jsonl_callback,
                    )

                    eng.add_sink(eng._event_buffer)  # pyright: ignore[reportPrivateUsage]
                    rpc_handler = agent_rpc.AgentRpcHandler(
                        engine=eng,
                        event_buffer=eng._event_buffer,  # pyright: ignore[reportPrivateUsage]
                    )
                    eng.add_source(
                        agent_rpc.AgentRpcSource(
                            socket_path=socket_path,
                            handler=rpc_handler,
                            ready=socket_ready,
                            claim=claim,
                        )
                    )

                    _configure_watch_sources(
                        eng,
                        watch_source,
                        force=force,
                        stages=stages_list,
                    )

                    await eng.run(exit_on_completion=False)

            _run_common.run_tui_with_engine(
                app,
                watch_engine_fn,
                socket_path,
                conditions=conditions,
                oneshot=False,
                suppress_keyboard_interrupt=True,
                watch_source=watch_source,
            )
    else:
        # Non-TUI async mode
        async def watch_main() -> None:
            async with engine.Engine(
                pipeline=pipeline,
                all_pipelines=use_all_pipelines,
                pipeline_files=pipeline_files,
                targets=stages_list,
                resource_capacity=resource_capacity,
                no_commit=no_commit,
                on_error=on_error,
            ) as eng:
                # Configure sinks
                _run_common.configure_result_collector(eng)
                _run_common.configure_output_sink(
                    eng,
                    quiet=quiet,
                    as_json=as_json,
                    use_console=console is not None,
                    jsonl_callback=jsonl_callback,
                    show_output=show_output,
                )

                # Configure sources
                _configure_watch_sources(
                    eng,
                    engine_sources.FilesystemSource(watch_paths=watch_paths, debounce_ms=debounce),
                    force=force,
                    stages=stages_list,
                )

                await eng.run(exit_on_completion=False)

        _run_until_stopped(watch_main)


def _run_serve_mode(
    stages_list: list[str] | None,
    *,
    force: bool,
    quiet: bool,
    as_json: bool,
    show_output: bool,
    jsonl_callback: Callable[[dict[str, object]], None] | None,
    debounce: int,
    on_error: OnError,
    no_commit: bool,
    resource_capacity: dict[str, int],
    pipeline_files: list[pathlib.Path],
) -> None:
    """Run serve mode with Engine and agent RPC.

    This is the headless daemon mode that accepts agent connections
    via Unix socket while watching for file changes.
    """
    from pivot import project
    from pivot.engine import agent_rpc
    from pivot.engine import graph as engine_graph

    # Get project paths
    state_dir = state_dir_mod.ensure_state_dir(project.get_project_root())
    socket_path = state_dir / "agent.sock"
    # Claims the socket's path before any worker starts: refuses while another server holds it or
    # answers on the socket. The source adopts the claim and holds it until its listener closes.
    with agent_rpc.claim_socket(socket_path) as claim:
        # Get pipeline for Engine
        pipeline = cli_decorators.get_pipeline_from_context()
        use_all_pipelines = cli_decorators.get_all_pipelines_from_context()

        async def _serve() -> None:
            # Build watch paths: a mapped stage's inputs are watched as a stage's
            all_stages = cli_helpers.get_graph_stages()
            engine_graph.build_graph(all_stages)  # Cycle check only (graph result unused)
            watch_paths = _watch_paths_from_registry(all_stages)

            async with engine.Engine(
                pipeline=pipeline,
                all_pipelines=use_all_pipelines,
                pipeline_files=pipeline_files,
                targets=stages_list,
                resource_capacity=resource_capacity,
                no_commit=no_commit,
                on_error=on_error,
            ) as eng:
                _configure_watch_sources(
                    eng,
                    engine_sources.FilesystemSource(watch_paths=watch_paths, debounce_ms=debounce),
                    force=force,
                    stages=stages_list,
                )

                # Add event buffer as sink so it captures events
                eng.add_sink(eng._event_buffer)  # pyright: ignore[reportPrivateUsage]

                # Add agent RPC source with handler for status/stages queries
                rpc_handler = agent_rpc.AgentRpcHandler(engine=eng, event_buffer=eng._event_buffer)  # pyright: ignore[reportPrivateUsage]
                eng.add_source(
                    agent_rpc.AgentRpcSource(
                        socket_path=socket_path, handler=rpc_handler, claim=claim
                    )
                )

                # Add sinks
                _run_common.configure_output_sink(
                    eng,
                    quiet=quiet,
                    as_json=as_json,
                    use_console=True,
                    jsonl_callback=jsonl_callback,
                    show_output=show_output,
                )
                eng.add_sink(sinks.ResultCollectorSink())

                # Run until interrupted (watch mode never exits on its own)
                await eng.run(exit_on_completion=False)

        _run_until_stopped(_serve)


def _run_until_stopped(main: Callable[[], Awaitable[None]]) -> None:
    """Run ``main``, a watch or serve session, until it returns or a stop signal ends it.

    Under the `pivot` command, on the main thread, the session takes each of SIGTERM and SIGINT
    still at its default and reads it from a wakeup fd of its own: the first stop cancels
    ``main``, so the engine unwinds, the taken signals stay ignored through shutdown, and the call
    returns. With no signal to take, it runs ``main`` with KeyboardInterrupt suppressed.
    Pivot adds no stop-signal handling in that case. On the main thread, asyncio's runner
    temporarily handles default SIGINT and restores it afterward.
    """
    stop_signals = list[signal.Signals]()
    if is_standalone_invocation() and threading.current_thread() is threading.main_thread():
        # The session takes a stop signal only at its default, as Python sets it at start when
        # nothing else did. Any other disposition was set by whatever launched pivot, which owns
        # that signal: SIG_IGN (`env --ignore-signal`, `trap ''`, a background job of a
        # non-interactive shell), a C handler installed before Python started (getsignal() is
        # None), or a Python handler.
        for signum, default in (
            (signal.SIGTERM, signal.SIG_DFL),
            (signal.SIGINT, signal.default_int_handler),
        ):
            if signal.getsignal(signum) is default:
                stop_signals.append(signum)
    if not stop_signals:
        # Only the `pivot` command owns its process, and only on the main thread may Python
        # install handlers. Called in-process (`pivot.cli.main()` or the Click group), off the
        # main thread, or with both stop signals owned by its launcher, Pivot adds no stop-signal
        # handling and the caller owns shutdown. On the main thread, asyncio's runner temporarily
        # handles default SIGINT and restores it afterward.
        with contextlib.suppress(KeyboardInterrupt):
            anyio.run(main)
        return

    # A service manager stops a long-running process with SIGTERM, often more than once (GNU
    # timeout signals the process and then its group). Watch and serve install their own handler
    # for each stop signal and their own signal wakeup fd: whichever thread the kernel picks runs
    # Python's C-level handler, which writes the signal's number to that fd, and the event loop
    # reads it there. The first stop cancels the session's task group, so the engine unwinds,
    # shuts down the worker pool and, in serve, removes the socket; later ones are no-ops. No
    # stop signal is reset to its default action, which would let one kill the process
    # mid-shutdown.
    stop_numbers = {int(signum) for signum in stop_signals}
    wakeup_reader, wakeup_writer = socket.socketpair()
    wakeup_reader.setblocking(False)
    wakeup_writer.setblocking(False)

    async def session_main() -> None:
        async with anyio.create_task_group() as tg:

            async def _cancel_on_stop() -> None:
                while True:
                    await anyio.wait_readable(wakeup_reader)
                    with contextlib.suppress(BlockingIOError):
                        if stop_numbers.intersection(wakeup_reader.recv(4096)):
                            tg.cancel_scope.cancel()
                            return

            tg.start_soon(_cancel_on_stop)
            await main()
            tg.cancel_scope.cancel()

    with wakeup_reader, wakeup_writer:
        # After the first stop nothing drains the pair, so a full buffer is expected.
        signal.set_wakeup_fd(wakeup_writer.fileno(), warn_on_full_buffer=False)
        for signum in stop_signals:
            signal.signal(signum, _leave_stop_to_the_loop)
            # As asyncio's own signal handling does: interrupted system calls restart.
            signal.siginterrupt(signum, False)
        try:
            anyio.run(session_main)
        finally:
            # Stop signals stay ignored through the rest of the process's shutdown.
            for signum in stop_signals:
                signal.signal(signum, signal.SIG_IGN)
            # No signal may write to the pair's descriptor once it is closed and reused.
            signal.set_wakeup_fd(-1)


def _leave_stop_to_the_loop(_signum: int, _frame: FrameType | None) -> None:
    """Do nothing: the event loop of watch or serve reads the stop signal from its wakeup fd."""


def _run_oneshot_mode(
    stages_list: list[str] | None,
    execution_order: list[str],
    graph: nx.DiGraph[str],
    *,
    quiet: bool,
    tui: bool,
    as_json: bool,
    show_output: bool,
    tui_log: pathlib.Path | None,
    force: bool,
    no_commit: bool,
    on_error: OnError,
    resource_capacity: dict[str, int],
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    run_id: str | None,
    console: tui_console.Console | None,
    jsonl_callback: Callable[[dict[str, object]], None] | None,
    remote_run_cache: RemoteRef | None,
    push: RemoteRef | None,
    refused: Mapping[str, str],
) -> dict[str, ExecutionSummary]:
    """Run non-watch (one-shot) mode with unified event-driven execution. With ``push``, after
    the summary, the push line (text mode) and a line on stderr for each failed push (every
    mode) are printed.

    Raises:
        TargetsLeftOutError: The run left out named targets for a missing input
            (``Engine.left_out_targets``), after it ran the others and reported its results.
        SystemExit: Exit 1 when a push failed (a ``failed`` outcome of ``Engine.push_outcomes``),
            after the summary.
    """
    from pivot.executor import core as executor_core

    # Sort for display
    display_order = _run_common.sort_for_display(execution_order, graph) if execution_order else []

    pipeline = cli_decorators.get_pipeline_from_context()
    use_all_pipelines = cli_decorators.get_all_pipelines_from_context()
    # The targets the engine left out, copied from it once its run returns
    left_out = dict[str, exceptions.DependencyNotFoundError]()
    # What each stage's push did, copied from the engine once its run returns
    pushed: dict[str, RowPush] = {}

    # TUI mode for oneshot via RPC
    if tui and run_id:
        try:
            import pivot_tui.run as tui_run
        except ImportError as err:
            raise click.UsageError(
                "The TUI requires the 'pivot-tui' package. Install it with: pip install 'pivot[tui]' or: uv pip install pivot-tui"
            ) from err

        from pivot.engine import agent_rpc

        state_dir = config.get_state_dir()
        socket_path = state_dir / "agent.sock"
        # Claims the socket's path before any worker or the TUI starts: refuses while another
        # server holds it or answers on the socket. The source adopts the claim and holds it
        # until its listener closes.
        with agent_rpc.claim_socket(socket_path) as claim:
            app = tui_run.PivotApp(
                stage_names=display_order,
                tui_log=tui_log,
                socket_path=socket_path,
            )

            result_future: concurrent.futures.Future[dict[str, executor_core.ExecutionSummary]] = (
                concurrent.futures.Future()
            )

            async def oneshot_engine_fn(
                socket_ready: threading.Event,
            ) -> dict[str, executor_core.ExecutionSummary]:
                async with engine.Engine(
                    pipeline=pipeline,
                    all_pipelines=use_all_pipelines,
                    resource_capacity=resource_capacity,
                    no_commit=no_commit,
                    on_error=on_error,
                ) as eng:
                    result_sink = _run_common.configure_result_collector(eng)
                    _run_common.configure_output_sink(
                        eng,
                        quiet=quiet,
                        as_json=as_json,
                        use_console=False,
                        jsonl_callback=jsonl_callback,
                    )

                    eng.add_sink(eng._event_buffer)  # pyright: ignore[reportPrivateUsage]
                    rpc_handler = agent_rpc.AgentRpcHandler(
                        engine=eng,
                        event_buffer=eng._event_buffer,  # pyright: ignore[reportPrivateUsage]
                    )
                    eng.add_source(
                        agent_rpc.AgentRpcSource(
                            socket_path=socket_path,
                            handler=rpc_handler,
                            ready=socket_ready,
                            claim=claim,
                        )
                    )

                    _configure_oneshot_source(
                        eng,
                        stages_list,
                        force=force,
                        resource_capacity=resource_capacity,
                        no_commit=no_commit,
                        on_error=on_error,
                        allow_uncached_incremental=allow_uncached_incremental,
                        checkout_missing=checkout_missing,
                        # A --tui run takes neither option (`cli_helpers.repro_remote_refs`)
                        remote_run_cache=None,
                        push=None,
                    )
                    await eng.run(exit_on_completion=True)
                    left_out.update(eng.left_out_targets)
                    stage_results = await result_sink.get_results()
                    return _run_common.convert_results(stage_results)

            _run_common.run_tui_with_engine(
                app,
                oneshot_engine_fn,
                socket_path,
                result_future=result_future,
            )

            # Done once run_tui_with_engine returns: the run's results, or the engine's error. A
            # stopped run (the person's quit, Ctrl+C) raised instead.
            results = result_future.result() | _run_common.refused_results(refused)
            if left_out:
                raise exceptions.TargetsLeftOutError(left_out)
            return results

    # Non-TUI async mode
    start_time = time.perf_counter()

    async def oneshot_main() -> dict[str, executor_core.ExecutionSummary]:
        async with engine.Engine(pipeline=pipeline, all_pipelines=use_all_pipelines) as eng:
            result_sink = _run_common.configure_result_collector(eng)
            _run_common.configure_output_sink(
                eng,
                quiet=quiet,
                as_json=as_json,
                use_console=console is not None,
                jsonl_callback=jsonl_callback,
                show_output=show_output,
            )
            _configure_oneshot_source(
                eng,
                stages_list,
                force=force,
                resource_capacity=resource_capacity,
                no_commit=no_commit,
                on_error=on_error,
                allow_uncached_incremental=allow_uncached_incremental,
                checkout_missing=checkout_missing,
                remote_run_cache=remote_run_cache,
                push=push,
            )
            await eng.run(exit_on_completion=True)
            left_out.update(eng.left_out_targets)
            pushed.update(eng.push_outcomes)
            stage_results = await result_sink.get_results()
            return _run_common.convert_results(stage_results)

    results = anyio.run(oneshot_main) | _run_common.refused_results(refused)

    # Emit JSONL final result
    if as_json:
        total_duration_ms = (time.perf_counter() - start_time) * 1000
        ran, cached, blocked, cancelled, failed = executor_core.count_results(results)
        skipped = cached + blocked + cancelled

        # Compute failed stage names for JSONL output
        failed_stage_names = sorted(
            name
            for name, r in results.items()
            if categorize_stage_result(r["status"]) == DisplayCategory.FAILED
        )

        cli_helpers.emit_jsonl(
            ExecutionResultEvent(
                type=RunEventType.EXECUTION_RESULT,
                ran=ran,
                skipped=skipped,
                failed=failed,
                failed_stages=failed_stage_names,
                total_duration_ms=total_duration_ms,
                timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
            )
        )

    # Print summary for plain mode
    if console and results:
        ran, cached, blocked, cancelled, failed = executor_core.count_results(results)
        total_duration = time.perf_counter() - start_time
        console.summary(ran, cached, blocked, cancelled, failed, total_duration)
        # Print failed stage names after summary
        failed_stage_names = sorted(
            name
            for name, r in results.items()
            if categorize_stage_result(r["status"]) == DisplayCategory.FAILED
        )
        console.failed_stages(failed_stage_names)

    # The push line, after the summary, in text mode
    if push is not None and console and results:
        click.echo(
            cli_helpers.row_pushes_line(
                f"Run-cache rows pushed to '{display.escape_control(push.name)}'",
                pushed.values(),
                not_committed=True,
            )
        )
    # Each failed push, named after the summary in every output mode
    push_failures = sorted(stage for stage, row in pushed.items() if row.outcome == "failed")
    for stage in push_failures:
        click.echo(
            display.terminal_message(
                display.compose(
                    "Run-cache push failed for {stage}: {detail}",
                    stage=stage,
                    detail=pushed[stage].detail,
                )
            ),
            err=True,
        )

    if left_out:
        raise exceptions.TargetsLeftOutError(left_out)
    if push_failures:
        raise SystemExit(1)
    return results


@cli_decorators.pivot_command(allow_all=True, fail_on_partial_discovery=True)
@click.argument("stages", nargs=-1, shell_complete=completion.complete_stages)
@click.option("--dry-run", "-n", is_flag=True, help="Show what would run without executing")
@click.option(
    "--explain", "-e", is_flag=True, help="Show detailed breakdown of why stages would run"
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Force re-run of stages, ignoring cache (in --watch mode, first run only)",
)
@click.option(
    "--watch",
    "-w",
    is_flag=True,
    help="Watch for file changes and re-run affected stages",
)
@click.option(
    "--debounce",
    type=click.IntRange(min=0),
    default=None,
    help="Debounce delay in milliseconds (requires --watch)",
)
@click.option(
    "--tui",
    "tui_flag",
    is_flag=True,
    help="Use interactive TUI display (default: plain text)",
)
@click.option(
    "--jsonl",
    "--json",
    "as_json",
    is_flag=True,
    help="Stream results as JSONL (one JSON object per line).",
)
@click.option(
    "--show-output",
    is_flag=True,
    help="Stream stage output (stdout/stderr) to terminal",
)
@click.option(
    "--tui-log",
    type=click.Path(path_type=pathlib.Path),
    help="Write TUI messages to JSONL file for monitoring",
)
@cli_decorators.resources_option
@click.option(
    "--no-commit",
    is_flag=True,
    help="Skip writing lock files and committing outputs; file hashes are still saved. "
    + "Run 'pivot commit' to finalize.",
)
@click.option(
    "--fail-fast",
    is_flag=True,
    help="Stop on first failure (default).",
)
@click.option(
    "--keep-going",
    "-k",
    is_flag=True,
    help="Continue running stages after failures, and skip only downstream dependents. With "
    + "--all, also exclude each stage that reads a missing input file, and its downstream "
    + "dependents. Without --watch, this includes a missing tracked file that overlaps no stage "
    + "output, and an excluded target fails the command after the other targets run.",
)
@click.option(
    "--serve",
    is_flag=True,
    help="Start RPC server for agent control (requires --watch). Creates a Unix socket in the state directory",
)
@click.option(
    "--allow-uncached-incremental",
    is_flag=True,
    help="Allow running stages with incremental output files that exist but aren't in cache.",
)
@click.option(
    "--checkout-missing",
    is_flag=True,
    help="Restore tracked files that don't exist on disk from cache before running. --dry-run "
    + "and --explain restore nothing and decide each stage as if each such file were present "
    + "when the cache holds every object its restore needs, unless the restore could not write "
    + "it or read its cache objects, a socket, a FIFO or a device, or a symlink to one, stands "
    + "in its place, or it lies in a tracked directory whose committed listing is stale, empty "
    + "or unreadable with no cached copy; with --all --keep-going, and neither --watch nor "
    + "--fail-fast, the run warns for each such file and leaves out the stages that read it.",
)
@click.option(
    "--allow-missing",
    is_flag=True,
    help="Allow missing dep files if tracked (.pvt exists). Only affects --dry-run and "
    + "--explain. Refused with --all --keep-going unless --watch is given, or --explain is "
    + "given with --fail-fast.",
)
@click.option(
    "--remote-run-cache/--no-remote-run-cache",
    "remote_run_cache",
    default=None,
    help="Restore a stage that no lock matches and the local run cache has no row for from the "
    + "default remote's run-cache row, with no run; a row that cannot restore it is named and the "
    + "stage runs. --dry-run and --explain show a stage such a row would restore as skipped "
    + "(remote run cache), restoring nothing and putting nothing from the remote into the cache "
    + "(a directory listing the cache lacks is read from the remote into a temporary directory); "
    + "refused with --watch, --serve and --tui, with --dry-run or --explain too. Default: the "
    + "remote.run_cache config key.",
)
@click.option(
    "--push/--no-push",
    "push",
    default=None,
    help="Push each stage's objects and run-cache row to the default remote as soon as the stage "
    + "finishes, so that `pivot repro --remote-run-cache` in another clone restores it with no "
    + "run; a push that fails is named after the summary and the command exits 1. Refused with "
    + "--dry-run, --explain, --watch, --serve and --tui. Default: the remote.push_on_repro "
    + "config key.",
)
@click.pass_context
def repro(
    ctx: click.Context,
    stages: tuple[str, ...],
    dry_run: bool,
    explain: bool,
    force: bool,
    watch: bool,
    debounce: int | None,
    tui_flag: bool,
    as_json: bool,
    show_output: bool,
    tui_log: pathlib.Path | None,
    no_commit: bool,
    fail_fast: bool,
    keep_going: bool,
    serve: bool,
    resource_capacity: dict[str, int],
    allow_uncached_incremental: bool,
    checkout_missing: bool,
    allow_missing: bool,
    remote_run_cache: bool | None,
    push: bool | None,
) -> None:
    """Reproduce pipeline stages with full dependency resolution.

    If STAGES are provided, runs those stages and all their dependencies.
    STAGES can be stage names or output file paths — file paths are resolved
    to the stage that produces them. Without arguments, runs the entire pipeline.

    Auto-discovers pipeline.py if no stages are registered.
    """
    cli_ctx = cli_helpers.get_cli_context(ctx)
    quiet = cli_ctx["quiet"]
    show_human_output = not as_json and not quiet

    # Validate --debounce was explicitly provided (for error message)
    debounce_from_cli = debounce is not None
    # Use provided debounce value or fall back to config default
    debounce_ms = debounce if debounce is not None else config.get_watch_debounce()

    stages_list = cli_helpers.stages_to_list(stages)
    pipeline_files = list[pathlib.Path]()
    if stages_list is not None:
        # Try pipeline-file resolution first (e.g., "pivot repro path/to/pipeline.py")
        pipeline_resolved, stages_list, loaded_pipelines, pipeline_files = (
            cli_targets.resolve_pipeline_file_targets(stages_list)
        )

        if loaded_pipelines:
            context_pipeline = cli_decorators.get_pipeline_from_context()
            if context_pipeline is not None:
                for pipeline in loaded_pipelines:
                    if pipeline is not context_pipeline:
                        context_pipeline.include(pipeline)
            else:
                from pivot.compose import Pipeline

                combined = Pipeline("cli", root=loaded_pipelines[0].root)
                for pipeline in loaded_pipelines:
                    combined.include(pipeline)
                cli_decorators.store_pipeline_in_context(combined)

        # Fast-path: if all targets are registered stage names, skip graph construction. A
        # mapped stage (Pipeline.map) is a target too, and so is one of its instances, checked as
        # `pivot status` checks it: the run reaches the instance through its mapped stage and
        # runs that instance's chain alone.
        registered = set(cli_helpers.list_stages())
        templates = cli_helpers.get_pipeline().list_templates()
        stages_list = cli_helpers.resolve_run_targets(stages_list)
        mapped = {
            stage
            for stage in stages_list
            if stage in templates or registry.template_of(stage, templates) is not None
        }
        others = [stage for stage in stages_list if stage not in mapped]

        resolved = set(mapped)
        unresolved = list[str]()
        not_expanded = list[str]()

        if not all(s in registered for s in others):
            # A mapped stage's declared output path names no stage: each instance writes its own
            cli_helpers.refuse_template_output_targets(others)
            # Resolve file paths to producer stages through the expansion, as `pivot dag` does:
            # an instance's output path names the instance, whose chain the run reaches alone
            result, _ = cli_helpers.expand_mapped_stages(pullable=True)
            graph_stages = cli_helpers.get_graph_stages(result["expanded"])
            bipartite_graph = engine_graph.build_graph(graph_stages)
            found, unresolved = cli_targets.resolve_targets_to_stages(
                others, bipartite_graph, stages=graph_stages
            )
            # The run expands its templates afresh
            cli_helpers.get_pipeline().reset_expansions()
            resolved |= found
            not_expanded = list(result["not_expanded"])
        else:
            # All remaining targets are registered stages - no resolution needed
            resolved |= set(others)

        # Merge pipeline-file resolved stages
        resolved |= pipeline_resolved
        if unresolved:
            from difflib import get_close_matches

            registered = sorted(cli_helpers.list_stages())
            unresolved_str = ", ".join(f"'{t}'" for t in unresolved)
            msg = display.compose(
                "Unknown target(s): {targets}\n"
                + "  Targets can be stage names or output file paths.\n",
                targets=unresolved_str,
            )
            # Add fuzzy suggestions for unresolved targets that are reasonably long
            suggestions: list[str] = []
            for target in unresolved[:3]:
                if len(target) >= 3:
                    matches = get_close_matches(target, registered, n=1, cutoff=0.6)
                    if matches:
                        suggestions.append(f"'{target}' -> '{matches[0]}'")
            if suggestions:
                msg = display.compose(
                    "{msg}  Did you mean: {suggestions}?\n",
                    msg=msg,
                    suggestions=", ".join(suggestions),
                )
            available = ", ".join(registered[:5])
            msg = display.compose(
                "{msg}  Available stages: {available}", msg=msg, available=available
            )
            if len(registered) > 5:
                msg = display.compose(
                    "{msg} (and {count} more)", msg=msg, count=len(registered) - 5
                )
            if not_expanded:
                msg = display.compose(
                    "{msg}\n  Mapped stages not yet expanded: {names} (an instance's"
                    + " output path names it once its producer is current)",
                    msg=msg,
                    names=", ".join(not_expanded),
                )
            msg = display.compose("{msg}\n  Run 'pivot list' to see all stages.", msg=msg)
            raise click.ClickException(msg)
        stages_list = sorted(resolved)

    # Validate mutual exclusions
    _run_common.validate_display_mode(tui_flag, as_json)
    _run_common.validate_show_output(show_output, tui_flag, as_json, quiet)
    tui_log = _run_common.validate_tui_log(tui_log, as_json, tui_flag, dry_run=dry_run)

    # Validate flag prerequisites
    if serve and not watch:
        raise click.ClickException("--serve requires --watch mode")
    if debounce_from_cli and not watch:
        raise click.ClickException("--debounce requires --watch mode")
    # The run's leave-out mode, decided as the engine decides it: the dry run and --explain show
    # what that run would do. --explain takes --fail-fast with --keep-going, which is not that
    # mode.
    leave_out = engine_graph.is_leave_out_mode(
        all_pipelines=cli_decorators.get_all_pipelines_from_context(),
        on_error=OnError.KEEP_GOING if keep_going and not fail_fast else OnError.FAIL,
        watching=watch,
    )
    if allow_missing and leave_out:
        # Leave-out mode leaves out each stage with a missing input; --allow-missing would show
        # such a stage as one that runs
        raise click.UsageError(
            "--allow-missing cannot be used with --all --keep-going, which leaves out each stage "
            + "with a missing input"
        )
    if allow_missing and not dry_run and not explain:
        raise click.ClickException("--allow-missing can only be used with --dry-run or --explain")

    # Check that a pipeline was discovered
    pipeline = cli_decorators.get_pipeline_from_context()
    has_stages = pipeline is not None and bool(pipeline.list_stages())
    if not has_stages and not dry_run and not as_json:
        raise click.ClickException("No pipeline found (pipeline.py)")

    # The remotes the run reads rows from and pushes to, resolved once, before any stage: a
    # one-shot run takes both, --dry-run and --explain the one they walk, and a --watch, --serve
    # or --tui session neither, with --dry-run or --explain too (`repro_remote_refs`)
    run_cache_remote, push_remote = cli_helpers.repro_remote_refs(
        remote_run_cache,
        push,
        watch=watch,
        serve=serve,
        tui=tui_flag,
        dry_run=dry_run,
        explain=explain,
    )

    # Handle explain mode
    if explain:
        _output_explain(
            stages_list,
            force,
            allow_missing=allow_missing,
            no_commit=no_commit,
            allow_uncached_incremental=allow_uncached_incremental,
            resource_capacity=resource_capacity,
            leave_out=leave_out,
            checkout_missing=checkout_missing,
            remote=run_cache_remote,
        )
        return

    on_error = _run_common.resolve_on_error(fail_fast, keep_going)

    # Handle dry-run mode
    if dry_run:
        _dry_run(
            stages_list,
            force,
            as_json,
            allow_missing,
            quiet,
            no_commit,
            allow_uncached_incremental,
            resource_capacity=resource_capacity,
            leave_out=leave_out,
            checkout_missing=checkout_missing,
            remote=run_cache_remote,
        )
        return

    plan = _run_common.planned_run(
        stages_list, force=force, single_stage=False, refused_dependencies=_refused_dependencies
    )
    stages_list, refused = plan.targets, plan.refused
    try:
        results = _run_pipeline(
            stages_list,
            watch=watch,
            force=force,
            quiet=quiet,
            tui=tui_flag,
            as_json=as_json,
            show_output=show_output,
            debounce=debounce_ms,
            tui_log=tui_log,
            no_commit=no_commit,
            on_error=on_error,
            serve=serve,
            pipeline_files=pipeline_files,
            resource_capacity=resource_capacity,
            allow_uncached_incremental=allow_uncached_incremental,
            checkout_missing=checkout_missing,
            remote_run_cache=run_cache_remote,
            push=push_remote,
            refused=refused,
            hook_planned=plan.hook_planned,
        )
    except KeyboardInterrupt:
        if show_human_output:
            click.echo("\nWatch mode stopped." if watch else "\nCancelled.")
        return

    if results is None:
        # Watch mode completed
        if show_human_output:
            click.echo("\nWatch mode stopped.")
        return

    if not results and show_human_output and not tui_flag:
        click.echo("No stages to run")
        return

    if results:
        from pivot.executor import core as executor_core

        _, _, _, _, failed = executor_core.count_results(results)
        if failed > 0:
            raise SystemExit(1)
