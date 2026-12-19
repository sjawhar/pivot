"""What ``pivot status`` reports for a stage mapped over a directory output (``Pipeline.map``).

In a fresh process no template is expanded, so the lock, listing and restart-proof files of its
instances belong to no registered stage. They are not orphaned lock files: a run expands the
template again, and removes an instance whose key left the plan at expansion; ``pivot status``
lists such an instance as orphaned (``tests/cli/test_map_removal.py``). A lock that names no
mapped stage (one a pivot before ``instance_of`` wrote) or that cannot be read proves nothing
about its files while no plan is known for them, so status reports neither; only a lock that
names another stage is a removed stage's, whatever its name.
"""

import os
import pathlib
from typing import Annotated

import pytest

from pivot import compose, expansion, loaders, status
from pivot.storage import lock, workspace
from pivot.types import ArtifactIdentity, LockData


@compose.stage
def _helper_plan(
    raw: dict[str, int],
) -> Annotated[dict[str, dict[str, int]], compose.directory, loaders.YAML[dict[str, int]]()]:
    return {f"{name}.yaml": {"value": value} for name, value in raw.items()}


@compose.stage
def _helper_cut(entry: dict[str, int]) -> dict[str, int]:
    return entry


def test_an_unexpanded_instances_files_are_not_orphans(set_project_root: pathlib.Path) -> None:
    root = set_project_root
    with compose.Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
    stages_dir = root / ".pivot" / "stages"
    identity = ArtifactIdentity("p/_helper_cut@a", None)
    lock.StageLock("p/_helper_cut@a", stages_dir).write(
        LockData(
            code_manifest={"self:_helper_cut": "0123456789abcdef"},
            params={},
            dep_hashes={},
            output_hashes={identity: {"hash": "fedcba9876543210", "isexec": False}},
            output_paths={identity: "data/p/_helper_cut@a.yaml"},
            instance_of="p/_helper_cut",
        )
    )
    for name in ("_helper_cut@a=.listing", "_helper_cut@a.incremental", "_helper_cut@b.lock"):
        (stages_dir / "p" / name).write_text("")
    (stages_dir / "p" / "gone.lock").write_text("")
    other = ArtifactIdentity("p/_helper_cut@c", None)
    lock.StageLock("p/_helper_cut@c", stages_dir).write(
        LockData(
            code_manifest={"self:_helper_cut": "0123456789abcdef"},
            params={},
            dep_hashes={},
            output_hashes={other: {"hash": "fedcba9876543210", "isexec": False}},
            output_paths={other: "data/p/_helper_cut@c.yaml"},
            instance_of="p/_helper_other",
        )
    )
    all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}

    orphaned = status.find_orphaned_lock_files(
        all_stages, pipeline, {}, expansion.empty_expansion(), workspace.DISK
    )

    assert orphaned == ["p/_helper_cut@c", "p/gone"], orphaned


def test_an_unexpanded_instances_unreadable_lock_is_no_orphan(
    set_project_root: pathlib.Path,
) -> None:
    """A lock that cannot be read proves no membership, so while its template is not expanded
    its files are not reported as a removed stage's, even when what it would say names another
    stage."""
    root = set_project_root
    with compose.Pipeline("p", root=root) as pipeline:
        plan = _helper_plan(pipeline.input("plan.yaml", t=dict[str, int]))
        _helper_cut(pipeline.map(plan))
    stages_dir = root / ".pivot" / "stages"
    identity = ArtifactIdentity("p/_helper_cut@d", None)
    stage_lock = lock.StageLock("p/_helper_cut@d", stages_dir)
    stage_lock.write(
        LockData(
            code_manifest={"self:_helper_cut": "0123456789abcdef"},
            params={},
            dep_hashes={},
            output_hashes={identity: {"hash": "fedcba9876543210", "isexec": False}},
            output_paths={identity: "data/p/_helper_cut@d.yaml"},
            instance_of="p/_helper_other",
        )
    )
    stage_lock.path.chmod(0)
    if os.access(stage_lock.path, os.R_OK):
        pytest.skip("this user reads a file whose mode allows no read (root)")
    all_stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}

    try:
        orphaned = status.find_orphaned_lock_files(
            all_stages, pipeline, {}, expansion.empty_expansion(), workspace.DISK
        )
    finally:
        stage_lock.path.chmod(0o644)

    assert orphaned == [], orphaned
