from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import tabulate
import yaml

from pivot import display, exceptions, gc_guard, git, project, read_warnings, types, yaml_config
from pivot import state_dir as state_dir_mod
from pivot.storage import lock
from pivot.types import ChangeType, OutputFormat, StorageLockData

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pivot.storage.store import WorkspaceStore

logger = logging.getLogger(__name__)


def _parse_lock_contents(
    stage_names: Sequence[str],
    lock_contents: dict[str, bytes],
    stages_dir: str,
    commit: str | None,
) -> dict[str, lock.LocatedLock | None]:
    """Parse committed lock file contents read at git HEAD's commit ``commit`` (None, with no
    contents, when HEAD names none), and keep the ``stages_dir`` each was read from. A lock too
    deep to parse is warned about once per process for that commit, which never changes
    (``read_warnings.warn_once_at_commit``)."""
    result = dict[str, lock.LocatedLock | None]()
    for stage_name in stage_names:
        lock_path = f"{stages_dir}/{stage_name}.lock"
        content = lock_contents.get(lock_path)
        if content is None:
            result[stage_name] = None
            continue

        try:
            with gc_guard.pause_gc():
                data: object = yaml.load(content, Loader=yaml_config.Loader)
        except yaml.YAMLError as e:
            logger.debug(f"Failed to parse lock file for {stage_name}: {e}")
            result[stage_name] = None
            continue
        except RecursionError:
            assert commit is not None, "contents read at HEAD come from a commit"
            read_warnings.warn_once_at_commit(
                logger,
                lock_path,
                commit,
                f"Failed to parse lock file {lock_path} at HEAD: YAML is nested too deep",
            )
            result[stage_name] = None
            continue
        parsed = lock.parse_committed(data)
        if isinstance(parsed, lock.UnsafeLockPath):
            raise exceptions.SecurityValidationError(f"Refusing lock file {lock_path}: {parsed}")
        result[stage_name] = None if parsed is None else lock.LocatedLock(parsed, stages_dir)

    return result


def read_lock_files_from_head(
    stage_names: Sequence[str],
) -> dict[str, lock.LocatedLock | None]:
    """Read HEAD locks from the configured layout, then the legacy one, with the
    repository-relative stages directory each lock was read from, both at the one commit HEAD
    names when the read starts."""
    if not stage_names:
        return {}
    root = project.get_project_root()
    state_dir = state_dir_mod.state_dir_or_default(root)
    try:
        stages_dir = lock.stages_rel_path(state_dir, root)
    except ValueError:
        stages_dir = None

    result = dict[str, lock.LocatedLock | None]((name, None) for name in stage_names)
    commit: str | None = None
    if stages_dir is not None:
        lock_paths = [f"{stages_dir}/{name}.lock" for name in stage_names]
        contents, commit = git.read_files_at_commit(lock_paths, "HEAD")
        result = _parse_lock_contents(stage_names, contents, stages_dir, commit)

    legacy_stages_dir = ".pivot/stages"
    missing = [name for name, data in result.items() if data is None]
    if missing and stages_dir != legacy_stages_dir:
        legacy_paths = [f"{legacy_stages_dir}/{name}.lock" for name in missing]
        contents, commit = git.read_files_at_commit(
            legacy_paths, "HEAD" if commit is None else commit
        )
        legacy = _parse_lock_contents(missing, contents, legacy_stages_dir, commit)
        if any(data is not None for data in legacy.values()):
            state_dir_mod.report_legacy_state_dir(state_dir)
        result.update({name: data for name, data in legacy.items() if data is not None})
    if stages_dir is None and not any(data is not None for data in result.values()):
        raise exceptions.ConfigError(
            "core.state_dir is outside the project, so lock files are not in git"
        )
    return result


def extract_output_hashes_from_lock(
    lock_data: StorageLockData,
    stage_name: str,
) -> dict[str, str]:
    """Map each output recorded in a stage's lock data to its hash, keyed by identity key."""
    return {
        types.identity_key(types.ArtifactIdentity(stage_name, out["key"])): out["hash"]
        for out in lock_data["outs"]
    }


def output_hashes_from_head(
    outs_by_stage: Mapping[str, Sequence[types.ArtifactRef]],
    store: WorkspaceStore,
) -> dict[str, str | None]:
    """Map each output's workspace path (relative to the project root) to its hash at git HEAD.

    An output maps to None when its stage has no lock file at HEAD or the lock does not record it.
    """
    proj_root = project.get_project_root()
    lock_data_map = read_lock_files_from_head(list(outs_by_stage))
    result = dict[str, str | None]()
    for stage_name, outs in outs_by_stage.items():
        at_head = lock_data_map[stage_name]
        hashes = (
            {}
            if at_head is None
            else extract_output_hashes_from_lock(at_head.committed.data, stage_name)
        )
        for out in outs:
            rel_path = project.to_relative_path(store.resolve_display_path(out), proj_root)
            result[rel_path] = hashes.get(types.identity_key(out.identity))
    return result


def format_table(
    rows: list[list[str]],
    headers: list[str],
    output_format: OutputFormat | None,
    empty_message: str,
) -> str:
    """Format rows as plain/markdown table.

    Each cell is escaped: a table shows values read from metric files, lock files and
    ``params.yaml``, and a control character in one of them must not reach the terminal.
    """
    if not rows:
        return empty_message

    escaped = [[display.escape_control(cell) for cell in row] for row in rows]
    tablefmt = "github" if output_format == OutputFormat.MD else "plain"
    return tabulate.tabulate(escaped, headers=headers, tablefmt=tablefmt, disable_numparse=True)


def format_json(data: Mapping[str, Any] | list[Any], *, source: str | None = None) -> str:
    """Format data as indented JSON string."""
    return display.to_json(data, indent=2, source=source)


def build_two_level_diff[V](
    old: Mapping[str, Mapping[str, V]],
    new: Mapping[str, Mapping[str, V]],
) -> list[tuple[str, str, V | None, V | None, ChangeType]]:
    """Build diff list for two-level nested mappings (e.g., {path: {key: value}})."""
    diffs = list[tuple[str, str, V | None, V | None, ChangeType]]()
    all_keys1 = set(old.keys()) | set(new.keys())

    for key1 in sorted(all_keys1):
        old_inner = old.get(key1, {})
        new_inner = new.get(key1, {})
        all_keys2 = set(old_inner.keys()) | set(new_inner.keys())

        for key2 in sorted(all_keys2):
            old_val = old_inner.get(key2)
            new_val = new_inner.get(key2)

            if key2 not in old_inner:
                diffs.append((key1, key2, None, new_val, ChangeType.ADDED))
            elif key2 not in new_inner:
                diffs.append((key1, key2, old_val, None, ChangeType.REMOVED))
            elif old_val != new_val:
                diffs.append((key1, key2, old_val, new_val, ChangeType.MODIFIED))

    return diffs
