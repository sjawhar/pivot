"""Watch-mode coordinator: owns policy and planning for watch-triggered actions.

The WatchCoordinator decides *what* should happen in response to file changes.
Engine performs the actual *execution* (state mutations, event emission, run lifecycle).

Responsibilities owned by WatchCoordinator:
- Affected-stage computation (which stages to run after a file change), leaving out a change
  inside an input directory that `.pivotignore` names, since the input's hash leaves it out
- Path filtering (should events for this path be deferred/ignored?)
- Worker restart policy (should workers restart after code reload?)

Responsibilities retained by Engine:
- Pipeline reload mechanics (sys.modules, discovery, fingerprint caches)
- Run state machine (cancel/coalesce, run_id generation, task groups)
- Event emission (OutputEvents to sinks)
- Deferred event storage/processing (tied to execution lifecycle)
"""

from __future__ import annotations

import os
import pathlib
import stat
from typing import TYPE_CHECKING, TypedDict

from pivot import ignore, project
from pivot import types as pivot_types
from pivot.engine import graph as engine_graph
from pivot.engine.types import StageExecutionState

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx

    from pivot.registry import RegistryStageInfo
    from pivot.storage.store import WorkspaceStore

__all__ = ["WatchCoordinator", "WatchImpact", "build_artifact_paths", "get_watch_paths"]


class WatchImpact(TypedDict):
    """Affected stages and the count of distinct normalized paths with consumers."""

    stages: list[str]
    affecting_path_count: int


def build_artifact_paths(
    stages: dict[str, RegistryStageInfo],
    store: WorkspaceStore,
) -> dict[pathlib.Path, pivot_types.ArtifactIdentity]:
    """Resolve every pipeline artifact identity to its workspace path."""
    paths = dict[pathlib.Path, pivot_types.ArtifactIdentity]()
    output_identities = set[pivot_types.ArtifactIdentity]()

    for info in stages.values():
        for out in info["outs"]:
            path = project.normalize_path(store.resolve_display_path(out))
            paths[path] = out.identity
            output_identities.add(out.identity)

    for info in stages.values():
        for dep in info["deps"].values():
            if pivot_types.source_identity(dep) in output_identities:
                continue
            path = project.normalize_path(store.checkout(dep))
            paths[path] = dep.identity

    return paths


def get_watch_paths(
    project_root: pathlib.Path,
    artifact_paths: dict[pathlib.Path, pivot_types.ArtifactIdentity],
) -> list[pathlib.Path]:
    """Watch project sources plus existing artifact paths outside the project."""
    root = project.normalize_path(project_root)
    paths = {root}
    for path in artifact_paths:
        if path.is_relative_to(root) or not path.exists():
            continue
        paths.add(path if path.is_dir() else path.parent)
    return sorted(paths)


class WatchCoordinator:
    """Policy and planning coordinator for watch-mode file change handling.

    Stateless with respect to execution — all execution state is accessed
    via callbacks (get_stage_state) rather than owned directly. This enables
    unit testing with synthetic graphs and state maps.
    """

    _graph: nx.DiGraph[str]
    _artifact_paths: dict[pathlib.Path, pivot_types.ArtifactIdentity]
    _identity_paths: dict[pivot_types.ArtifactIdentity, pathlib.Path]
    _store: WorkspaceStore | None
    _resolved_output_paths: dict[tuple[pathlib.Path, str], list[pivot_types.ArtifactIdentity]]
    _resolved_input_paths: dict[pathlib.Path, list[pivot_types.ArtifactIdentity]]

    def __init__(
        self,
        graph: nx.DiGraph[str],
        artifact_paths: dict[pathlib.Path, pivot_types.ArtifactIdentity],
        store: WorkspaceStore | None = None,
    ) -> None:
        """``store`` decides which files of an input directory ``.pivotignore`` leaves out of
        the input's hash (``WorkspaceStore.input_member_filter``); a change to one affects no
        stage. None leaves out nothing."""
        self._graph = graph
        self._artifact_paths = artifact_paths
        self._identity_paths = {identity: path for path, identity in artifact_paths.items()}
        self._store = store
        self._rebuild_resolved_path_indexes()

    def _rebuild_resolved_path_indexes(self) -> None:
        """Rebuild the input and output aliases used for physical watch paths."""
        self._resolved_input_paths = dict[pathlib.Path, list[pivot_types.ArtifactIdentity]]()
        self._resolved_output_paths = dict[
            tuple[pathlib.Path, str], list[pivot_types.ArtifactIdentity]
        ]()
        for artifact_path, identity in self._artifact_paths.items():
            if engine_graph.get_producer(self._graph, identity) is None:
                self._resolved_input_paths.setdefault(
                    artifact_path.resolve(), list[pivot_types.ArtifactIdentity]()
                ).append(identity)
                continue
            key = (artifact_path.parent.resolve(), artifact_path.name)
            self._resolved_output_paths.setdefault(
                key, list[pivot_types.ArtifactIdentity]()
            ).append(identity)

    def _refresh_resolved_path_indexes_for(self, path: pathlib.Path) -> None:
        """Refresh aliases after a symlink or watched directory changes."""
        if path.is_symlink() or path.is_dir():
            self._rebuild_resolved_path_indexes()

    @property
    def graph(self) -> nx.DiGraph[str]:
        return self._graph

    @property
    def artifact_paths(self) -> dict[pathlib.Path, pivot_types.ArtifactIdentity]:
        """Filesystem paths resolved for the graph's artifact identities."""
        return self._artifact_paths

    def resolve_identity(self, path: pathlib.Path) -> pivot_types.ArtifactIdentity | None:
        """Resolve a filesystem event path to the matching artifact identity."""
        self._refresh_resolved_path_indexes_for(path)
        outputs = self._matching_resolved_output_identities(path)
        if outputs:
            return outputs[0]
        current = project.normalize_path(path)
        while True:
            identity = self._artifact_paths.get(current)
            if identity is not None:
                return identity
            parent = current.parent
            if parent == current:
                return None
            current = parent

    def _matching_identities(self, path: pathlib.Path) -> list[pivot_types.ArtifactIdentity]:
        """Return identities whose resolved paths contain a filesystem event path."""
        current = project.normalize_path(path)
        identities = list[pivot_types.ArtifactIdentity]()
        while True:
            identity = self._artifact_paths.get(current)
            if identity is not None:
                identities.append(identity)
            parent = current.parent
            if parent == current:
                return identities
            current = parent

    def _matching_resolved_input_identities(
        self, path: pathlib.Path
    ) -> list[pivot_types.ArtifactIdentity]:
        resolved_path = path.resolve()
        identities = list[pivot_types.ArtifactIdentity]()
        current = resolved_path
        while True:
            identities.extend(self._resolved_input_paths.get(current, []))
            parent = current.parent
            if parent == current:
                return identities
            current = parent

    def _matching_resolved_output_identities(
        self, path: pathlib.Path
    ) -> list[pivot_types.ArtifactIdentity]:
        """Return output identities by resolved parent directory and logical leaf name."""
        return self._resolved_output_paths.get((path.parent.resolve(), path.name), [])

    def should_filter_path(
        self,
        path: pathlib.Path,
        *,
        get_stage_state: Callable[[str], StageExecutionState],
    ) -> bool:
        """Check if a path change should be filtered (produced by an executing stage)."""
        identity = self.resolve_identity(path)
        if identity is None:
            return False
        producer = engine_graph.get_producer(self._graph, identity)
        if producer is None:
            return False
        state = get_stage_state(producer)
        return StageExecutionState.PREPARING <= state < StageExecutionState.COMPLETED

    def get_affected_stages(self, paths: list[pathlib.Path]) -> list[str]:
        """Get all stages affected by the changed paths, including downstream."""
        return self.get_change_impact(paths)["stages"]

    def get_change_impact(self, paths: list[pathlib.Path]) -> WatchImpact:
        """Calculate affected stages and distinct affecting-path count in one pass."""
        direct_consumers = set[str]()
        affecting_paths = set[pathlib.Path]()
        for path in paths:
            self._refresh_resolved_path_indexes_for(path)
            output_identities = set(self._matching_resolved_output_identities(path))
            if output_identities:
                identities = output_identities
            else:
                logical_identities = set(self._matching_identities(path))
                identities = logical_identities.copy()
                if all(
                    engine_graph.get_producer(self._graph, identity) is None
                    for identity in logical_identities
                ):
                    identities.update(self._matching_resolved_input_identities(path))
            path_affects_stage = False
            for identity in identities:
                if self._is_ignored_input_change(identity, path):
                    continue
                consumers = engine_graph.get_consumers(self._graph, identity)
                if consumers:
                    path_affects_stage = True
                    direct_consumers.update(consumers)
            if path_affects_stage:
                affecting_paths.add(project.normalize_path(path))

        affected = direct_consumers.copy()
        for stage in direct_consumers:
            affected.update(engine_graph.get_downstream_stages(self._graph, stage))
        return WatchImpact(stages=sorted(affected), affecting_path_count=len(affecting_paths))

    def _is_ignored_input_change(
        self, identity: pivot_types.ArtifactIdentity, path: pathlib.Path
    ) -> bool:
        """Whether ``path`` lies inside input directory ``identity`` at a file or directory
        ``.pivotignore`` names: the input's hash leaves it out, so no consumer can be stale."""
        if self._store is None or engine_graph.get_producer(self._graph, identity) is not None:
            return False
        root = self._identity_paths.get(identity)
        if root is None:
            return False
        relpath = _member_relpath(root, path)
        if relpath is None:
            return False
        ignored = self._store.input_member_filter(identity)
        if ignored is None:
            return False
        # The hash's walk tests a symlink as a file, so test the change's own entry, unfollowed
        try:
            is_dir = stat.S_ISDIR(os.lstat(path).st_mode)
        except OSError:
            is_dir = False
        return ignore.member_ignored(ignored, relpath, is_dir=is_dir)

    def get_producer(self, path: pathlib.Path) -> str | None:
        """Get the stage that produces a given artifact path."""
        identity = self.resolve_identity(path)
        if identity is None:
            return None
        return engine_graph.get_producer(self._graph, identity)

    def should_restart_workers(self, *, parallel: bool) -> bool:
        """Decide whether a parallel reload replaces its workers before its re-run."""
        return parallel


def _member_relpath(root: pathlib.Path, path: pathlib.Path) -> str | None:
    """``path``'s relpath inside directory ``root``, or None when it is not strictly inside.

    By the logical path first; for a change reported through a directory linked in from
    elsewhere, by the real paths of both.
    """
    logical = project.normalize_path(path)
    if logical != root and logical.is_relative_to(root):
        return logical.relative_to(root).as_posix()
    real, real_root = path.resolve(), root.resolve()
    if real != real_root and real.is_relative_to(real_root):
        return real.relative_to(real_root).as_posix()
    return None
