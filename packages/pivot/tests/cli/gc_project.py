"""The projects, caches and records the `pivot gc` tests build, and the collections they run.

A test publishes objects and whole-directory trees as a stage does (``publish``,
``publish_tree``), links an output to a tree as a whole-directory symlink checkout does
(``link_tree``), writes the records that name them (``write_lock``, ``write_run_cache_row``)
and the runs a history prune counts (``record_runs``), runs `pivot gc` through the CLI
(``run``, ``run_json``) and reads what the cache still holds (``keys``, ``objects``, ``trees``).
A listing that hashes to its directory but decodes as none is ``undecodable_bytes_of``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypedDict

from pivot import cli, project, run_history, types
from pivot.storage import cache, gc, listing, lock, naming, state
from tests import xxh64_forge

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Mapping

    import click.testing
    import pytest

# The stage whose lock a test writes
STAGE = "demo/train"


class Workspace(TypedDict):
    """A project, its cache and the directories a test writes records into."""

    root: pathlib.Path
    cache_dir: pathlib.Path
    object_root: pathlib.Path
    state_dir: pathlib.Path
    stages_dir: pathlib.Path
    scratch: pathlib.Path


def workspace(root: pathlib.Path, cache_dir: pathlib.Path) -> Workspace:
    """Create a project at ``root`` that caches into ``cache_dir``."""
    state_dir = root / ".pivot"
    stages_dir = state_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    object_root = cache_dir / naming.OBJECTS_DIR
    object_root.mkdir(parents=True, exist_ok=True)
    scratch = root.parent / f"scratch-{root.name}"
    scratch.mkdir(exist_ok=True)
    return Workspace(
        root=root,
        cache_dir=cache_dir,
        object_root=object_root,
        state_dir=state_dir,
        stages_dir=stages_dir,
        scratch=scratch,
    )


def internal_workspace(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    """A project at ``tmp_path / "project"`` whose cache lives inside it, so no register is
    needed, made the project the CLI runs in."""
    root = tmp_path / "project"
    root.mkdir()
    space = workspace(root, root / ".pivot" / "cache")
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", None)
    return space


def publish(space: Workspace, content: str) -> str:
    """Publish one file object the way a stage does, and return its cache key."""
    source = space["scratch"] / f"source-{content}"
    source.write_text(content)
    key, _ = cache.hash_file(source)
    cache.copy_to_cache(source, cache.get_cache_path(space["object_root"], key))
    source.unlink()
    return key


def publish_tree(
    space: Workspace, name: str, files: Mapping[str, str] | None = None
) -> listing.HashedDirectory:
    """Publish one directory object — its listing, its member blobs and its whole-directory
    tree — naming nothing. Its files are ``files``, each relpath with its text; by default
    ``a.txt`` and ``b.txt``, whose texts hold ``name``."""
    if files is None:
        files = {"a.txt": f"{name}-a", "b.txt": f"{name}-b"}
    source = space["scratch"] / name
    source.mkdir()
    for relpath, text in files.items():
        member = source / relpath
        member.parent.mkdir(parents=True, exist_ok=True)
        member.write_text(text)
    hashed_dirs = dict[str, listing.HashedDirectory]()
    output_hash = cache.save_to_cache(
        source,
        space["object_root"],
        checkout_mode=cache.CheckoutMode.SYMLINK,
        hashed_dirs=hashed_dirs,
    )
    assert types.is_dir_hash(output_hash), "a directory hashes to a listing"
    cache.remove_output(source)
    return hashed_dirs[output_hash["hash"]]


def link_tree(space: Workspace, hashed: listing.HashedDirectory) -> pathlib.Path:
    """Link the output ``data/demo/out`` to the tree of ``hashed``, as a whole-directory symlink
    checkout does, and return the link."""
    out = space["root"] / "data" / "demo" / "out"
    out.parent.mkdir(parents=True)
    out.symlink_to(cache.tree_path(space["object_root"], hashed["record"]["hash"]).resolve())
    return out


def write_lock(
    space: Workspace,
    stage_name: str = STAGE,
    outs: dict[str | None, types.HashInfo] | None = None,
    deps: dict[str, types.HashInfo] | None = None,
    hashed_dirs: dict[str, listing.HashedDirectory] | None = None,
) -> list[pathlib.Path]:
    """Write the lock file a stage writes after it runs, with the listing of each directory it
    records (from ``hashed_dirs``, else the cache's object)."""
    return lock.StageLock(stage_name, space["stages_dir"]).write(
        types.LockData(
            code_manifest={"self:test": "abc123"},
            params={},
            dep_hashes={
                types.ArtifactIdentity(producer, None): hash_info
                for producer, hash_info in (deps or {}).items()
            },
            output_hashes={
                types.ArtifactIdentity(stage_name, key): hash_info
                for key, hash_info in (outs or {}).items()
            },
        ),
        hashed_dirs=hashed_dirs,
        cache_dir=space["object_root"],
    )


def write_run_cache_row(
    space: Workspace, hash_info: types.HashInfo, run_id: str | None = None
) -> None:
    """Write a run-cache row as `pivot commit` files one: under a run ID that no recorded run
    has, ``run_id`` or else a new one (``run_history.generate_run_id``)."""
    with state.StateDB(space["state_dir"]) as db:
        db.apply_deferred_writes(
            STAGE,
            [],
            types.DeferredWrites(
                run_cache_input_hash="0123456789abcdef",
                run_cache_entry=run_history.RunCacheEntry(
                    run_id=run_id or run_history.generate_run_id(),
                    output_hashes=[
                        run_history.output_hash_to_entry("data/demo/train.txt", hash_info)
                    ],
                ),
            ),
        )


# Three runs to record, two seconds apart and in order, as `generate_run_id` names them; a
# retention below 3 prunes the oldest and keeps the newest `retention` of them.
AGED_RUNS = ("20260101_000001_00000001", "20260101_000003_00000003", "20260101_000005_00000005")


def record_runs(space: Workspace, run_ids: tuple[str, ...]) -> None:
    """Record one empty run (``run_history.RunManifest``) under each of ``run_ids``."""
    with state.StateDB(space["state_dir"]) as db:
        for run_id in run_ids:
            db.write_run(
                run_history.RunManifest(
                    run_id=run_id,
                    started_at="2026-01-01T00:00:00Z",
                    ended_at="2026-01-01T00:00:01Z",
                    targeted_stages=[],
                    execution_order=[],
                    stages={},
                )
            )


def run(runner: click.testing.CliRunner, *args: str) -> click.testing.Result:
    """Run `pivot gc` with ``args``."""
    return runner.invoke(cli.cli, ["gc", *args])


def run_json(runner: click.testing.CliRunner, *args: str) -> gc.GcResult:
    """Run a collection with ``--json``, which must exit 0, and parse the one document it
    writes to stdout."""
    result = run(runner, "--json", *args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output[result.output.index("{") :])


def _store_keys(store: pathlib.Path) -> set[str]:
    """Every valid cache key under a store directory (``files/`` or ``trees/``)."""
    found = set[str]()
    if not store.is_dir():
        return found
    for prefix in store.iterdir():
        if len(prefix.name) != 2:
            continue
        found.update(
            prefix.name + entry.name
            for entry in prefix.iterdir()
            if cache.is_valid_hash(prefix.name + entry.name)
        )
    return found


def keys(space: Workspace) -> set[str]:
    """Every cache key still in the object store."""
    return _store_keys(space["object_root"])


def objects(space: Workspace) -> dict[str, bytes]:
    """Every cache object's key and bytes, excluding runtime locks and temporary entries."""
    return {
        key: cache.get_cache_path(space["object_root"], key).read_bytes() for key in keys(space)
    }


def trees(space: Workspace) -> set[str]:
    """Every whole-directory tree still in the cache."""
    return _store_keys(space["cache_dir"] / gc.TREES_DIR)


def members(hashed: listing.HashedDirectory) -> set[str]:
    """The key of each member object ``hashed``'s listing names."""
    return {entry["hash"] for entry in hashed["listing"]["files"]}


def _not_a_listing(value: str) -> bytes:
    """Bytes no listing decodes from: one line of four words, the last ``value``."""
    return f"not a listing {value}\n".encode()


def undecodable_bytes_of(hashed: listing.HashedDirectory) -> bytes:
    """``_not_a_listing`` bytes that hash to ``hashed``'s directory (``xxh64_forge``)."""
    return _not_a_listing(xxh64_forge.forge_value(_not_a_listing, hashed["record"]["hash"]))
