"""The checks a run makes of its incremental outputs before it starts stages.

A run checks its stages before it starts (``engine.start.plan``, which each prediction of the
run calls too) and each mapped stage's instances before it adds them
(``expansion.plan_instances``). Its importers, ``engine/start.py`` and ``expansion.py``, import
it at their top; it imports neither of them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from pivot import config, display, exceptions, project, registry, skip, types
from pivot.storage import cache, lock
from pivot.storage import store as store_mod

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Sequence

    from pivot import state_dir
    from pivot.registry import RegistryStageInfo
    from pivot.types import LockData


def _exists(view: state_dir.View, path: pathlib.Path) -> bool:
    """``pathlib.Path.exists`` of ``path`` read through ``view``: False where its ``stat``
    meets no file (``cache.NO_FILE_ERRNO``) or the path cannot be encoded, and any other error
    raised, as that method gives them."""
    try:
        view.stat(path)
    except OSError as error:
        if error.errno not in cache.NO_FILE_ERRNO:
            raise
        return False
    except ValueError:
        return False
    return True


def check_uncached_incremental_outputs(
    execution_order: list[str],
    all_stages: dict[str, RegistryStageInfo],
    view: state_dir.View,
    foresee: lock.ForeseenStores | None,
) -> list[tuple[str, str]]:
    """Check for incremental artifacts that exist, as ``view`` reads the workspace, without a
    recorded cache hash in their stage's lock, read through ``view`` too, with ``foresee``
    (``lock.StageLock.read``). A stage whose lock raises ``OSError`` is left out
    (``incremental_refusal``)."""
    uncached = list[tuple[str, str]]()
    default_state_dir = config.locate_state_dir()
    workspace = store_mod.WorkspaceStore(project.get_project_root(), "", {})
    cache_dir = config.locate_cache_dir() / "files"

    for stage_name in execution_order:
        stage_info = all_stages[stage_name]
        incremental = [
            out for out in stage_info["outs"] if out.tag is types.ArtifactTag.INCREMENTAL
        ]
        if not incremental:
            continue
        stage_state_dir = registry.get_stage_state_dir(stage_info, default_state_dir)
        stage_lock = lock.StageLock(stage_name, lock.get_stages_dir(stage_state_dir))
        try:
            lock_data = stage_lock.read(view=view, cache_dir=cache_dir, foresee=foresee)
        except OSError:
            continue
        output_hashes = lock_data["output_hashes"] if lock_data else {}

        for out in incremental:
            out_path = workspace.resolve_display_path(out)
            if _exists(view, out_path) and out.identity not in output_hashes:
                uncached.append((stage_name, str(out_path)))

    return uncached


@final
class _StagesDirProofs:
    """The restart proofs beside a stage's current lock, which its configured stages directory
    or the project's other one holds, read through a view (``lock.current_lock_restart_reason``)."""

    def __init__(self, stages_dir: pathlib.Path, view: state_dir.View) -> None:
        self._stages_dir = stages_dir
        self._view = view

    def restart_refusal(
        self, name: str, outs: Sequence[types.ArtifactRef], lock_data: LockData
    ) -> str | None:
        return lock.current_lock_restart_reason(self._stages_dir, name, outs, lock_data, self._view)


def check_restarted_incremental_outputs(
    execution_order: list[str],
    all_stages: dict[str, RegistryStageInfo],
    *,
    force: bool,
    view: state_dir.View,
    foresee: lock.ForeseenStores | None,
) -> list[str]:
    """Why each stage in ``execution_order`` is refused by the rule ``skip.decide`` gives
    ``cannot_run`` by (``skip.restart_refusal``): unless ``force``, a stage whose current lock an
    older pivot rewrote over this pivot's, with this pivot's restart proofs still beside it, the
    lock and the proofs read through ``view``, the lock with ``foresee``
    (``lock.StageLock.read``). A stage whose lock raises ``OSError`` is left out
    (``incremental_refusal``)."""
    refused = list[str]()
    default_state_dir = config.locate_state_dir()
    cache_dir = config.locate_cache_dir() / "files"
    for stage_name in execution_order:
        stage_info = all_stages[stage_name]
        if not lock.keeps_incremental_output(stage_info["outs"]):
            # Only such a stage's lock can hold restart proofs, so no other lock is read.
            continue
        stage_state_dir = registry.get_stage_state_dir(stage_info, default_state_dir)
        stages_dir = lock.get_stages_dir(stage_state_dir)
        try:
            lock_data = lock.StageLock(stage_name, stages_dir).read(
                view=view, cache_dir=cache_dir, foresee=foresee
            )
        except OSError:
            continue
        reason = skip.restart_refusal(
            stage_name,
            stage_info["outs"],
            lock_data,
            _StagesDirProofs(stages_dir, view),
            force=force,
        )
        if reason is not None:
            refused.append(f"{stage_name}: {reason}")
    return refused


def incremental_refusal(
    stage_order: list[str],
    stages: dict[str, RegistryStageInfo],
    *,
    allow_uncached_incremental: bool,
    force: bool,
    view: state_dir.View,
    foresee: lock.ForeseenStores | None,
) -> exceptions.PivotError | None:
    """Why a run must not start ``stage_order``, or None: an incremental output on disk that
    the cache does not hold, which running would delete (unless ``allow_uncached_incremental``),
    or an incremental stage whose lock an older pivot rewrote over this pivot's, as that pivot may
    have restarted the output from empty (unless ``force``, which accepts its lock on purpose).
    A run checks its stages before it starts and each mapped stage's instances before it adds
    them; each prediction of the run checks the same. ``view`` reads the workspace: the disk at
    the run's start, and, at an expansion, as the run's removals so far leave it
    (``expansion.plan_instances``). A lock an older pivot wrote stores the listings it holds
    inline in the cache as it is read; a prediction's read (``foresee``) writes nothing and keeps
    them in its model of the cache (``lock.StageLock.read``).

    A stage whose lock raises ``OSError`` gives neither refusal: its own decision reads that lock
    and gives it ``cannot_run``, so the run fails it alone, runs nothing of it (its incremental
    output stays), and goes on with every other stage, as for any lock it cannot read."""
    if not allow_uncached_incremental:
        uncached = check_uncached_incremental_outputs(stage_order, stages, view, foresee)
        if uncached:
            files_list = display.join("\n", [f"  - {stage}: {path}" for stage, path in uncached])
            return exceptions.UncachedIncrementalOutputError(
                display.compose(
                    "The following incremental output files exist but are not in cache:\n"
                    + "{files}\n\n"
                    + "Running the pipeline will DELETE these files and they cannot be restored.\n"
                    + "To proceed anyway, use --allow-uncached-incremental or back up these "
                    + "files first.",
                    files=files_list,
                )
            )
    restarted = check_restarted_incremental_outputs(
        stage_order, stages, force=force, view=view, foresee=foresee
    )
    if restarted:
        return exceptions.RestartedIncrementalOutputError(
            display.compose(
                "Pivot will not run these stages:\n{reasons}",
                reasons=display.join("\n", [f"  - {reason}" for reason in restarted]),
            )
        )
    return None
