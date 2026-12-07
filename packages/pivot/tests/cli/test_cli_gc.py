"""`pivot gc` removes every cache object no record names, and only those."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import shutil
import stat
import subprocess
import threading
import time
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest
import yaml

import conftest
from pivot import cli, exceptions, project, run_history, types
from pivot.cli import gc as gc_cli
from pivot.storage import cache, gc, listing, lock, naming, state, track
from tests import xxh64_forge
from tests.cli import gc_project

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Iterator

    import click.testing


@pytest.fixture
def workspace(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> gc_project.Workspace:
    """A project whose cache lives inside it, so no register is needed."""
    return gc_project.internal_workspace(tmp_path, monkeypatch)


@pytest.fixture
def shared(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> gc_project.Workspace:
    """A project whose cache lives outside it, so the register decides."""
    root = tmp_path / "first"
    root.mkdir()
    space = gc_project.workspace(root, tmp_path / "shared-cache")
    monkeypatch.setenv("PIVOT_CACHE_DIR", str(space["cache_dir"]))
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", None)
    return space


def _helper_write_run_cache_row(
    space: gc_project.Workspace, hash_info: types.HashInfo, run_id: str | None = None
) -> None:
    """Write a run-cache row as `pivot commit` files one: under a run ID that no recorded run
    has, ``run_id`` or else a new one (``run_history.generate_run_id``)."""
    with state.StateDB(space["state_dir"]) as db:
        db.apply_deferred_writes(
            gc_project.STAGE,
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
_AGED_RUNS = ("20260101_000001_00000001", "20260101_000003_00000003", "20260101_000005_00000005")


def _helper_record_runs(space: gc_project.Workspace, run_ids: tuple[str, ...]) -> None:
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


# =============================================================================
# Every class of record keeps the objects it names
# =============================================================================


def test_gc_keeps_an_object_a_lock_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """An object a stage lock's outs name survives; an object nothing names does not."""
    named = gc_project.publish(workspace, "named")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {named}, result.output


def test_gc_keeps_an_object_only_a_lock_dep_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A consumer's lock outlives the producer that made its input, so deps are roots."""
    dep = gc_project.publish(workspace, "dependency")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(workspace, deps={"upstream/clean": types.FileHash(hash=dep)})

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {dep}, result.output


def test_gc_keeps_an_object_only_a_pvt_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """`pivot track` writes a .pvt and no lock; its object is live."""
    tracked = gc_project.publish(workspace, "tracked")
    gc_project.publish(workspace, "unnamed")
    track.write_pvt_file(
        workspace["root"] / "data.txt.pvt",
        track.PvtData(path="data.txt", hash=tracked, size=len("tracked")),
    )

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {tracked}, result.output


def test_gc_keeps_an_object_only_a_run_cache_row_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A run-cache row restores outputs the current lock no longer names."""
    cached = gc_project.publish(workspace, "cached")
    gc_project.publish(workspace, "unnamed")
    _helper_write_run_cache_row(workspace, types.FileHash(hash=cached))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {cached}, result.output


def test_gc_keeps_an_object_only_a_workspace_symlink_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """`pivot repro --no-commit` and a deleted stage leave outputs with no lock."""
    linked = gc_project.publish(workspace, "linked")
    gc_project.publish(workspace, "unnamed")
    out = workspace["root"] / "data" / "demo" / "out.txt"
    out.parent.mkdir(parents=True)
    out.symlink_to(cache.get_cache_path(workspace["object_root"], linked))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {linked}, result.output
    assert out.resolve().exists(), "the checked-out output must not dangle"


def test_gc_keeps_a_tree_only_a_workspace_symlink_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A whole-directory symlink checkout links the output to the tree, and `pivot get --rev`
    leaves one whose record is in git history alone. The link names that tree."""
    tree = gc_project.publish_tree(workspace, "linked-tree")
    dead = gc_project.publish_tree(workspace, "dead-tree")
    out = gc_project.link_tree(workspace, tree)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, result.output
    assert out.resolve().is_dir(), "the checked-out directory must not dangle"
    assert dead["record"]["hash"] not in gc_project.keys(workspace), "nothing names the dead tree"


def test_gc_keeps_the_members_a_run_cache_rows_directory_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A row records a directory by its listing's hash, size and file count; the members it
    restores are named only inside that listing."""
    tree = gc_project.publish_tree(workspace, "row-tree")
    gc_project.publish(workspace, "unnamed")
    _helper_write_run_cache_row(workspace, tree["record"])

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {tree["record"]["hash"], *gc_project.members(tree)}, (
        result.output
    )


def test_gc_keeps_what_a_killed_runs_backup_still_links(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """#538 renames an output aside (`.pivot_backup_<token>.old`) and checks it before removing
    it. A run killed there leaves the backup beside the output, holding the old output's links,
    until a later restore of that path checks and removes it. Those links name their objects."""
    linked = gc_project.publish(workspace, "backed-up member")
    tree = gc_project.publish_tree(workspace, "backed-up-tree")
    gc_project.publish(workspace, "unnamed")
    outputs = workspace["root"] / "data" / "demo"
    outputs.mkdir(parents=True)
    backup = outputs / ".pivot_backup_0123abcd.old"
    backup.mkdir()
    (backup / "member.txt").symlink_to(cache.get_cache_path(workspace["object_root"], linked))
    tree_backup = outputs / ".pivot_backup_4567cdef.old"
    tree_backup.symlink_to(
        cache.tree_path(workspace["object_root"], tree["record"]["hash"]).resolve()
    )

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {
        linked,
        tree["record"]["hash"],
        *gc_project.members(tree),
    }, result.output
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, result.output
    assert (backup / "member.txt").resolve().exists(), "the backup's link dangles"


def test_gc_keeps_what_an_older_pivots_lock_lists_inline(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A lock an older pivot wrote (schema 2) lists a directory's files inline and records the
    directory by that pivot's own hash, the name of its whole-directory tree object. Every
    member, that hash and the listing this pivot derives from it are live."""
    first = gc_project.publish(workspace, "older member one")
    second = gc_project.publish(workspace, "older member two")
    legacy_tree = "fedcba9876543210"
    gc_project.publish(workspace, "unnamed")
    lock_path = workspace["stages_dir"] / f"{gc_project.STAGE}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = [
        {"relpath": "a.txt", "hash": first, "size": 16, "isexec": False},
        {"relpath": "b.txt", "hash": second, "size": 16, "isexec": False},
    ]
    lock_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "code_manifest": {"self:test": "abc123"},
                "params": {},
                "deps": [],
                "outs": [{"key": None, "hash": legacy_tree, "manifest": manifest}],
            }
        )
    )
    legacy = workspace["object_root"] / legacy_tree[:2] / legacy_tree[2:]
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.mkdir()
    os.utime(legacy, (0, 0))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert {first, second, legacy_tree} <= gc_project.keys(workspace), result.output


@pytest.mark.parametrize("where", ["top level", "entry"])
def test_gc_refuses_a_lock_with_a_key_it_does_not_know(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner, where: str
) -> None:
    """A newer pivot may add a key to a stage lock that lists objects, at the top level or in an
    entry. A collection that skipped it would remove what it names, so it refuses, naming the
    lock, and removes nothing."""
    named = gc_project.publish(workspace, "named by outs")
    read = gc_project.publish(workspace, "named only by an unknown key")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{gc_project.STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    if where == "top level":
        document["writes"] = [read]
    else:
        document["outs"][0]["writes"] = [read]
    lock_path.write_text(yaml.safe_dump(document))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert str(lock_path) in result.output and "writes" in result.output, result.output
    assert gc_project.keys(workspace) == {named, read}, "a refused collection removed an object"


def test_gc_keeps_every_object_a_locks_reads_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """#544: a lock lists the objects its run read by hash under a top-level `reads`. Each is
    live: the input that names it reruns the stage, and the lock is what keeps it."""
    named = gc_project.publish(workspace, "named by outs")
    first = gc_project.publish(workspace, "read by hash, first")
    second = gc_project.publish(workspace, "read by hash, second")
    dead = gc_project.publish(workspace, "named by nothing")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{gc_project.STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document["reads"] = sorted([first, second])
    lock_path.write_text(yaml.safe_dump(document))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {named, first, second}, result.output
    assert dead not in gc_project.keys(workspace)


def test_gc_refuses_a_lock_whose_reads_are_not_hashes(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A `reads` this pivot cannot read as content hashes names objects it cannot see."""
    named = gc_project.publish(workspace, "named by outs")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{gc_project.STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document["reads"] = ["not-a-key"]
    lock_path.write_text(yaml.safe_dump(document))
    before = gc_project.keys(workspace)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(lock_path) in flat and "a field reads it cannot read" in flat, result.output
    assert gc_project.keys(workspace) == before, "a refused collection removed an object"


def test_gc_keeps_what_a_run_cache_rows_and_a_no_commit_records_reads_name(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A run-cache row restores a stage and writes its `reads` into the lock; a `nocommit:`
    record's `reads` goes into the lock `pivot commit` writes. Both are live until then."""
    output = gc_project.publish(workspace, "a row's output")
    row_read = gc_project.publish(workspace, "read by the row's run")
    pending_read = gc_project.publish(workspace, "read by an uncommitted run")
    dead = gc_project.publish(workspace, "named by nothing")
    _helper_write_run_cache_row(workspace, types.FileHash(hash=output))
    with state.StateDB(workspace["state_dir"]) as db:
        ((name, data),) = db.list_run_cache_rows()
        row = json.loads(data)
        row["reads"] = [row_read]
        with db._write_transaction() as txn:  # a row as a run that read by hash files it
            txn.put(state._RUNCACHE_PREFIX + name.encode(), json.dumps(row).encode())
            txn.put(
                state._NOCOMMIT_PREFIX + b"demo/uncommitted",
                json.dumps(
                    {"code_manifest": {}, "output_hashes": {}, "reads": [pending_read]}
                ).encode(),
            )

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert {output, row_read, pending_read} <= gc_project.keys(workspace), result.output
    assert dead not in gc_project.keys(workspace), result.output


def test_gc_refuses_a_lock_from_a_newer_schema(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A lock whose schema is newer than this pivot's may record objects in a form this pivot
    cannot read, so a collection refuses it rather than read the parts it knows."""
    named = gc_project.publish(workspace, "named by a newer lock")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{gc_project.STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document["schema_version"] = lock.SCHEMA_VERSION + 1
    lock_path.write_text(yaml.safe_dump(document))
    before = gc_project.keys(workspace)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert str(lock_path) in result.output and "newer" in result.output, result.output
    assert gc_project.keys(workspace) == before, "a refused collection removed an object"


def _helper_rewrite_lock(
    space: gc_project.Workspace, key: str, value: object, *, remove: bool = False
) -> pathlib.Path:
    """Set (or, with ``remove``, delete) ``key`` in the stage lock's YAML and write it back."""
    lock_path = space["stages_dir"] / f"{gc_project.STAGE}.lock"
    document = cast("dict[str, object]", yaml.safe_load(lock_path.read_text()))
    if remove:
        del document[key]
    else:
        document[key] = value
    lock_path.write_text(yaml.safe_dump(document))
    return lock_path


@pytest.mark.parametrize(
    ("key", "value", "remove", "reason"),
    [
        pytest.param(
            "schema_version",
            "4",
            False,
            "schema_version '4', which is not a whole number",
            id="schema version a string",
        ),
        pytest.param(
            "schema_version",
            3.5,
            False,
            "schema_version 3.5, which is not a whole number",
            id="schema version a float",
        ),
        pytest.param(
            "deps", None, True, "no deps key, which every lock holds", id="lock key missing"
        ),
        pytest.param(
            "outs", "not a list", False, "a field outs it cannot read", id="field of the wrong type"
        ),
    ],
)
def test_gc_refuses_a_lock_it_cannot_fully_interpret(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    key: str,
    value: object,
    remove: bool,
    reason: str,
) -> None:
    """A lock with a schema version that is not a whole number, a lock key missing, or a field
    of the wrong type may hold objects in a form this pivot cannot read (a newer pivot's), so a
    collection refuses, naming the lock and the reason, rather than read the text's keys."""
    named = gc_project.publish(workspace, "named by the lock")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = _helper_rewrite_lock(workspace, key, value, remove=remove)
    before = gc_project.keys(workspace)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(lock_path) in flat and reason in flat, result.output
    assert "Fix or resolve that record" in flat, "a lock refusal names the wrong remedy"
    assert "register entry" not in flat, "a lock refusal tells the user to delete an entry"
    assert gc_project.keys(workspace) == before, "a refused collection removed an object"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param(
            "<<<<<<< HEAD\npath: data\nhash: 0123456789abcdef\n=======\n>>>>>>> other\n",
            "does not parse as YAML",
            id="conflict markers",
        ),
        pytest.param(
            "path: data\nhash: 0123456789abcdef\nsize: 3\nreads: [fedcba9876543210]\n",
            "no .pvt this pivot reads",
            id="unknown key",
        ),
        pytest.param(
            "path: data\nhash: not-a-cache-key\nsize: 3\n", "is not a cache key", id="bad hash"
        ),
    ],
)
def test_gc_refuses_a_pvt_it_cannot_fully_interpret(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner, text: str, reason: str
) -> None:
    """A tracked directory's `.pvt` names its files only through its listing, so the text of
    one pivot cannot read says nothing of which objects it keeps (P20). A collection refuses,
    naming the `.pvt`, and removes nothing."""
    dead = gc_project.publish(workspace, "named by nothing")
    pvt = workspace["root"] / "data.pvt"
    pvt.write_text(text)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(pvt) in flat and reason in flat, result.output
    assert "Fix or resolve that record" in flat, "a .pvt refusal names the wrong remedy"
    assert "register entry" not in flat, "a .pvt refusal tells the user to delete an entry"
    assert "keeping every cache object" not in result.output, result.output
    assert dead in gc_project.keys(workspace), "a refused collection removed an object"


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        pytest.param(b"{not json", "does not parse as JSON", id="not json"),
        pytest.param(
            b'{"run_id": "__committed__", "output_hashes": [], "writes": []}',
            "its keys are output_hashes, run_id, writes",
            id="unknown row key",
        ),
        pytest.param(
            b'{"run_id": "__committed__", "output_hashes": [{"hash": "0123456789abcdef", "reads": 1}]}',
            "holds the key reads",
            id="unknown output key",
        ),
        pytest.param(
            b'{"run_id": 7, "output_hashes": []}', "its run_id is not a string", id="wrong type"
        ),
        pytest.param(
            b'{"run_id": "__committed__", "output_hashes": [{"path": "o", "hash": "not-a-key"}]}',
            "its output hash 'not-a-key' is not a cache key",
            id="bad hash",
        ),
    ],
)
def test_gc_refuses_a_run_cache_row_it_cannot_fully_interpret(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner, row: bytes, reason: str
) -> None:
    """A run-cache row restores outputs without a lock; one this pivot cannot read may name any
    object, so a collection refuses, naming the row."""
    dead = gc_project.publish(workspace, "named by nothing")
    _helper_write_run_cache_row(workspace, types.FileHash(hash=dead))
    with state.StateDB(workspace["state_dir"]) as db:
        ((name, _),) = db.list_run_cache_rows()
        with db._write_transaction() as txn:  # a damaged row, as no pivot writes one
            txn.put(state._RUNCACHE_PREFIX + name.encode(), row)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert name in flat and reason in flat, result.output
    assert "Fix or resolve that record" in flat, "a row refusal names the wrong remedy"
    assert "register entry" not in flat, "a row refusal tells the user to delete an entry"
    assert dead in gc_project.keys(workspace), "a refused collection removed an object"


def test_gc_keeps_a_trees_members_while_the_tree_lives(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A lock that names a directory keeps its tree, its listing and each member object the
    listing names."""
    tree = gc_project.publish_tree(workspace, "kept-tree")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(
        workspace, outs={None: tree["record"]}, hashed_dirs={tree["record"]["hash"]: tree}
    )

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {tree["record"]["hash"], *gc_project.members(tree)}, (
        result.output
    )
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, "the tree a lock names went"


# =============================================================================
# A refusal over a directory's listing: the remedy for its kind of record and cause
# =============================================================================

# The remedies for a cache copy whose bytes hash to another value than the directory hash: the
# only ones that tell the user to remove a listing
_OTHER_BYTES_REMEDIES = tuple(
    gc._listing_remedy(kind, gc._ListingCause.OTHER_BYTES) for kind in ("lock", "row", "pvt")
)
# Every remedy `gc._listing_remedy` can return, once each
_LISTING_REMEDIES = (
    gc.REMEDY_LOCK_LISTING,
    gc.REMEDY_ROW_LISTING,
    gc.REMEDY_PVT_LISTING,
    *_OTHER_BYTES_REMEDIES,
    gc.REMEDY_LOCK_MISMATCH,
    gc.REMEDY_ROW_MISMATCH,
    gc.REMEDY_PVT_MISMATCH,
    gc.REMEDY_PVT_COLLISION,
    gc.REMEDY_TREE_LINK,
    gc.REMEDY_TREE_LINK_MISMATCH,
)


def _helper_assert_listing_remedy(flat: str, remedy: str) -> None:
    """Assert that the listing refusal in ``flat`` (whitespace-collapsed output) names
    ``remedy`` and no other listing remedy; that it tells the user to remove the cache's copy
    exactly when ``remedy`` is one for a cache copy that holds other bytes, and to keep the
    listing exactly when it is a lock's or a run-cache row's remedy for a listing that does not
    fit its record; and that its instructions, from ``remedy``'s first words to the end, name
    no state database: the reason line above them may name a state database's path."""
    named = [r for r in _LISTING_REMEDIES if " ".join(r.split()) in flat]
    assert named == [remedy], "a listing refusal names the wrong remedy"
    assert ("remove that copy" in flat) == (remedy in _OTHER_BYTES_REMEDIES), (
        "a refusal tells the user to remove a copy that can be the directory's listing"
    )
    assert ("keep the listing" in flat) == (
        remedy in (gc.REMEDY_LOCK_MISMATCH, gc.REMEDY_ROW_MISMATCH)
    ), "a refusal says to keep a listing it does not hold to be the directory's"
    start = flat.index(" ".join(remedy.split()))
    assert "state.lmdb" not in flat[start:], "a refusal says to remove a database"


def _helper_keep_the_state_dir(space: gc_project.Workspace) -> None:
    """Leave the project's state in `.pivot`, the default layout."""


def _helper_move_the_state_dir(space: gc_project.Workspace) -> None:
    """Move `core.state_dir` to `state`, with the cache kept in `.pivot/cache`: `.pivot` then
    holds the old layout, which a collection still reads."""
    (space["state_dir"] / "config.yaml").write_text(
        "core:\n  state_dir: state\ncache:\n  dir: .pivot/cache\n"
    )
    (space["root"] / "state" / "stages").mkdir(parents=True)


def _helper_move_the_state_dir_past_an_older_lock(space: gc_project.Workspace) -> None:
    """Move `core.state_dir` as ``_helper_move_the_state_dir`` does, and write the stage's lock
    in `state/stages` too, naming a file: with no run recorded, that lock is the stage's current
    one, and a lock of the stage in `.pivot/stages` an older one."""
    _helper_move_the_state_dir(space)
    newer = space.copy()
    newer["stages_dir"] = space["root"] / "state" / "stages"
    gc_project.write_lock(
        newer, outs={None: types.FileHash(hash=gc_project.publish(space, "newer-lock"))}
    )


# The layouts a case runs in, by the name its test's id gives
_LAYOUTS: dict[str, Callable[[gc_project.Workspace], None]] = {
    "default": _helper_keep_the_state_dir,
    "moved": _helper_move_the_state_dir,
    "moved-older-lock": _helper_move_the_state_dir_past_an_older_lock,
}


class _Record(NamedTuple):
    """A record a test wrote that names a directory, as a listing refusal names it."""

    name: str
    """The record: a stage lock's or a `.pvt`'s path, a run-cache row's database and key, or a
    workspace link's path."""
    committed: pathlib.Path
    """Where the project commits the directory's listing for the record, whether or not it is
    there: beside the `.pvt`, else beside the stage's lock, where a collection reads it by its
    hash."""
    files: tuple[pathlib.Path, ...]
    """The record's own files in the workspace."""


# Writes a record that names ``tree``'s directory
type _WriteRecord = Callable[[gc_project.Workspace, listing.HashedDirectory], _Record]


def _helper_stage_listing(space: gc_project.Workspace) -> pathlib.Path:
    """Where a lock of the test's stage in `.pivot/stages` commits its directory's listing."""
    return listing.output_listing_path(
        space["stages_dir"], types.ArtifactIdentity(gc_project.STAGE, None)
    )


def _helper_write_lock(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Write a stage lock in `.pivot/stages` whose output is ``tree``'s directory, with its
    listing committed beside it."""
    gc_project.write_lock(
        space, outs={None: tree["record"]}, hashed_dirs={tree["record"]["hash"]: tree}
    )
    path = space["stages_dir"] / f"{gc_project.STAGE}.lock"
    return _Record(name=str(path), committed=_helper_stage_listing(space), files=(path,))


def _helper_write_row(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Write a run-cache row in `.pivot/state.lmdb` whose output is ``tree``'s directory."""
    _helper_write_run_cache_row(space, tree["record"])
    with state.StateDB(space["state_dir"], readonly=True) as db:
        ((key, _),) = db.list_run_cache_rows()
    return _Record(
        name=f"{space['state_dir'] / 'state.lmdb'} {key}",
        committed=_helper_stage_listing(space),
        files=(),
    )


def _helper_write_pvt(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Write `data.pvt`, which records ``tree``'s directory as the tracked directory `data`,
    with its listing committed beside it; the directory is not in the workspace."""
    record = tree["record"]
    path = space["root"] / "data.pvt"
    track.write_pvt_file(
        path,
        track.PvtData(
            path="data", hash=record["hash"], size=record["size"], nfiles=record["nfiles"]
        ),
    )
    committed = listing.tracked_listing_path(path)
    committed.write_bytes(tree["data"])
    return _Record(name=str(path), committed=committed, files=(path,))


def _helper_write_pvt_beside_its_directory(
    space: gc_project.Workspace, tree: listing.HashedDirectory
) -> _Record:
    """``_helper_write_pvt``, with the tracked directory `data` in the workspace, each of its
    files a copy of its cache object."""
    for entry in tree["listing"]["files"]:
        member = space["root"] / "data" / entry["relpath"]
        member.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache.get_cache_path(space["object_root"], entry["hash"]), member)
    return _helper_write_pvt(space, tree)


def _helper_write_link(space: gc_project.Workspace, tree: listing.HashedDirectory) -> _Record:
    """Link `data/demo/out` to ``tree``'s tree, as a whole-directory symlink checkout does."""
    path = gc_project.link_tree(space, tree)
    return _Record(name=str(path), committed=_helper_stage_listing(space), files=(path,))


# The bytes a test puts in a listing's place: no listing, and of another hash than any
# directory's
_OTHER_BYTES = b"other bytes\n"


def _helper_not_a_listing(value: str) -> bytes:
    """Bytes no listing decodes from: one line of four words, the last ``value``."""
    return f"not a listing {value}\n".encode()


def _helper_undecodable_bytes_of(tree: listing.HashedDirectory) -> bytes:
    """``_helper_not_a_listing`` bytes that hash to ``tree``'s directory (``xxh64_forge``)."""
    return _helper_not_a_listing(
        xxh64_forge.forge_value(_helper_not_a_listing, tree["record"]["hash"])
    )


def _helper_cache_copy(space: gc_project.Workspace, tree: listing.HashedDirectory) -> pathlib.Path:
    """The cache's listing object of ``tree``'s directory."""
    return cache.get_cache_path(space["object_root"], tree["record"]["hash"])


@contextlib.contextmanager
def _helper_writable_parent(path: pathlib.Path) -> Iterator[None]:
    """Make ``path``'s directory writable while the context lasts, then put its mode back: a
    cache prefix directory may be read-only."""
    mode = stat.S_IMODE(path.parent.stat().st_mode)
    path.parent.chmod(mode | stat.S_IWUSR)
    try:
        yield
    finally:
        path.parent.chmod(mode)


def _helper_put_in_the_cache(
    space: gc_project.Workspace, tree: listing.HashedDirectory, data: bytes
) -> None:
    """Replace the cache's listing object of ``tree``'s directory with ``data``, by a new file
    renamed over it, so no hard link to the object carries the change."""
    listing_object = _helper_cache_copy(space, tree)
    with _helper_writable_parent(listing_object):
        other = listing_object.with_name(f"{listing_object.name}.other")
        other.write_bytes(data)
        os.replace(other, listing_object)


def _helper_take_out_of_the_cache(
    space: gc_project.Workspace, tree: listing.HashedDirectory
) -> None:
    """Remove the cache's listing object of ``tree``'s directory."""
    listing_object = _helper_cache_copy(space, tree)
    with _helper_writable_parent(listing_object):
        listing_object.unlink()


def _helper_git(space: gc_project.Workspace, *args: str) -> None:
    """Run git in the project root, which waits for it."""
    subprocess.run(["git", *args], cwd=space["root"], check=True, capture_output=True)


def _helper_commit(space: gc_project.Workspace, *paths: pathlib.Path) -> None:
    """Commit ``paths`` to a git repository made at the project root."""
    conftest.init_git_repo(space["root"])
    _helper_git(space, "add", "--", *(str(path) for path in paths))
    _helper_git(space, "commit", "-q", "-m", "records")


def _helper_overcounted(tree: listing.HashedDirectory) -> listing.HashedDirectory:
    """``tree`` with one file more in its record than its listing holds."""
    return {**tree, "record": {**tree["record"], "nfiles": tree["record"]["nfiles"] + 1}}


# Writes a record with a ``_WriteRecord`` and breaks its directory's listing
type _BreakListing = Callable[
    [gc_project.Workspace, listing.HashedDirectory, _WriteRecord], _Record
]


def _helper_lock_out_the_cache_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then make the cache's listing object unreadable (mode 0o000)."""
    written = write(space, tree)
    _helper_cache_copy(space, tree).chmod(0o000)
    return written


def _helper_lock_out_the_committed_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record and commit the listing where the project commits it for the record,
    then take the cache's copy out and make the committed one unreadable (mode 0o000)."""
    written = write(space, tree)
    listing.write(written.committed, tree["data"])
    _helper_take_out_of_the_cache(space, tree)
    written.committed.chmod(0o000)
    return written


def _helper_keep_a_copy_in_git(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record and commit the listing in git where the project commits it for the
    record, then remove it from the workspace and from the cache: only a git revision holds
    it."""
    written = write(space, tree)
    listing.write(written.committed, tree["data"])
    _helper_commit(space, written.committed)
    written.committed.unlink()
    _helper_take_out_of_the_cache(space, tree)
    return written


def _helper_lose_every_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then remove each copy of the listing: no copy is left anywhere."""
    written = write(space, tree)
    written.committed.unlink(missing_ok=True)
    _helper_take_out_of_the_cache(space, tree)
    return written


def _helper_replace_the_cache_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then put other bytes in the cache's listing object. The record comes
    first: a stage lock's write refuses a cache listing object that holds other bytes."""
    written = write(space, tree)
    _helper_put_in_the_cache(space, tree, _OTHER_BYTES)
    return written


def _helper_replace_the_only_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """``_helper_replace_the_cache_copy``, with no committed copy left: the cache's copy is the
    only one."""
    written = _helper_replace_the_cache_copy(space, tree, write)
    written.committed.unlink(missing_ok=True)
    return written


def _helper_replace_the_committed_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then put other bytes in its committed listing and take the cache's
    copy out: the one copy left does not hash to the directory."""
    written = write(space, tree)
    written.committed.write_bytes(_OTHER_BYTES)
    _helper_take_out_of_the_cache(space, tree)
    return written


def _helper_forge_the_committed_copy(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then put bytes that hash to the directory, and decode as no listing,
    in its committed listing: it and the cache's copy both hash to the directory and differ."""
    written = write(space, tree)
    written.committed.write_bytes(_helper_undecodable_bytes_of(tree))
    return written


def _helper_forge_the_listing(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record, then leave one copy of the listing, in the cache, holding bytes that
    hash to the directory and decode as no listing."""
    written = write(space, tree)
    written.committed.unlink(missing_ok=True)
    _helper_put_in_the_cache(space, tree, _helper_undecodable_bytes_of(tree))
    return written


def _helper_overcount(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record with one file more than the listing holds: the listing's bytes still
    hash to the directory, but its file count is not the record's."""
    return write(space, _helper_overcounted(tree))


def _helper_overcount_after_a_revision(
    space: gc_project.Workspace, tree: listing.HashedDirectory, write: _WriteRecord
) -> _Record:
    """Write the record and commit its files in git, then write it again with one file more
    than the listing holds: a git revision holds the record that fits its listing."""
    written = write(space, tree)
    _helper_commit(space, *written.files)
    return write(space, _helper_overcounted(tree))


# The first step of a remedy that runs in process, taken on the record a case wrote
type _Step = Callable[
    [gc_project.Workspace, listing.HashedDirectory, _Record, click.testing.CliRunner], None
]


def _helper_give_access_back_to_the_cache_copy(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Give read access back to the cache's listing object."""
    _helper_cache_copy(space, tree).chmod(0o444)


def _helper_give_access_back_to_the_committed_copy(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Give read access back to the committed listing, which the refusal names."""
    written.committed.chmod(0o444)


def _helper_check_out_the_listing(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """`git checkout <revision> -- <file>` of the committed listing."""
    _helper_git(space, "checkout", "HEAD", "--", str(written.committed))


def _helper_check_out_the_record(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """`git checkout <revision> -- <file>` of the record, from the revision that fits."""
    _helper_git(space, "checkout", "HEAD", "--", *(str(path) for path in written.files))


def _helper_restore_the_listing_from_a_backup(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Put the listing back in the cache from a backup."""
    listing.store_object(space["object_root"], tree["record"]["hash"], tree["data"])


def _helper_remove_the_cache_copy(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Remove the cache's copy of the listing, which the refusal names."""
    _helper_take_out_of_the_cache(space, tree)


def _helper_move_the_committed_copy_aside(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Rename the committed listing to an unused name in the same directory."""
    written.committed.rename(written.committed.with_name(f"{written.committed.name}.aside"))


def _helper_track_again(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """`pivot track --force data`, which writes the `.pvt` and its listing again."""
    result = runner.invoke(cli.cli, ["track", "--force", "data"])
    assert result.exit_code == 0, result.output


def _helper_move_the_committed_copy_aside_and_track_again(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """Rename what is at the committed listing's path aside, then track the directory again."""
    _helper_move_the_committed_copy_aside(space, tree, written, runner)
    _helper_track_again(space, tree, written, runner)


def _helper_remove_the_record(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """The last way out for a lock, and the first step for a workspace link: remove it."""
    for path in written.files:
        path.unlink()


def _helper_remove_the_pvt_and_its_listing(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """The last way out for a `.pvt`: remove it and the `.pvt.listing` beside it."""
    _helper_remove_the_record(space, tree, written, runner)
    written.committed.unlink(missing_ok=True)


def _helper_take_no_step(
    space: gc_project.Workspace,
    tree: listing.HashedDirectory,
    written: _Record,
    runner: click.testing.CliRunner,
) -> None:
    """No step of the row runs in process: each needs a newer pivot, or a pipeline run that
    replaces or drops the record."""


_U = gc._ListingCause.UNAVAILABLE
_OB = gc._ListingCause.OTHER_BYTES
_C = gc._ListingCause.COLLISION
_M = gc._ListingCause.MISMATCH

# The reasons a refusal gives, with the fields ``_RefusalCase.reason`` names
_UNREADABLE = (
    "{record} records the directory {hash}, whose listing cannot be read: {denied}: {cache}"
)
_MISSING = (
    "{record} records the directory {hash}, and no readable listing of it is in the cache "
    + "({cache}) or committed in this project; its files are unknown"
)
_COMMITTED_UNREADABLE = (
    f"{_MISSING}; these committed listing files of this project cannot be read: {{committed}}"
)
_OTHER_HASH = (
    "{record} records the directory {hash}: {cache}: its bytes hash to {other}, not to the "
    + "directory hash {hash}"
)
_UNUSABLE = (
    "{record} records the directory {hash}: the listing's bytes hash to that directory, but this "
    + "pivot cannot use it: "
)
_OVERCOUNT = (
    _UNUSABLE + "{cache}: lists 2 files of 18 bytes, but the record holds 3 files of 18 bytes"
)
_PVT_MISSING = (
    "{record} records the directory {hash}: No listing for directory {hash}: neither {committed} "
    + "nor the cache object {hash} exists"
)
_PVT_OVERCOUNT = (
    _UNUSABLE
    + "{committed}: lists 2 files of 18 bytes, but its lock or .pvt records 3 files of 18 bytes"
)


class _RefusalCase(NamedTuple):
    """A record whose directory's listing breaks one way, and the row of the decision table of
    listing refusals it is in each layout it runs in."""

    kind: gc._RecordKind
    name: str
    """How the listing breaks, as the test's id names it."""
    write: _WriteRecord
    break_listing: _BreakListing
    cause: gc._ListingCause
    """The cause the refusal gives, which chooses its remedy with ``kind``."""
    reason: str
    """What the refusal's reason says: ``{record}`` is ``_Record.name``, ``{hash}`` the
    directory's hash, ``{cache}`` the cache's listing object, ``{committed}``
    ``_Record.committed``, ``{denied}`` the text of EACCES and ``{other}`` the hash of
    ``_OTHER_BYTES``."""
    step: _Step
    after: gc._ListingCause | None
    """The cause of the refusal after ``step``, or None when the collection then exits 0."""
    rows: dict[str, str]
    """The row of the table in each layout the case runs in."""


_REFUSAL_CASES = (
    _RefusalCase(
        kind="lock",
        name="unreadable",
        write=_helper_write_lock,
        break_listing=_helper_lock_out_the_cache_copy,
        cause=_U,
        reason=_UNREADABLE,
        step=_helper_give_access_back_to_the_cache_copy,
        after=None,
        rows={"default": "L1", "moved": "L1"},
    ),
    _RefusalCase(
        kind="lock",
        name="committed-unreadable",
        write=_helper_write_lock,
        break_listing=_helper_lock_out_the_committed_copy,
        cause=_U,
        reason=_COMMITTED_UNREADABLE,
        step=_helper_give_access_back_to_the_committed_copy,
        after=None,
        rows={"default": "L1b", "moved": "L1b"},
    ),
    _RefusalCase(
        kind="lock",
        name="in-git",
        write=_helper_write_lock,
        break_listing=_helper_keep_a_copy_in_git,
        cause=_U,
        reason=_MISSING,
        step=_helper_check_out_the_listing,
        after=None,
        rows={"default": "L3", "moved": "L3"},
    ),
    _RefusalCase(
        kind="lock",
        name="missing",
        write=_helper_write_lock,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason=_MISSING,
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "L5", "moved": "L5", "moved-older-lock": "L6b"},
    ),
    _RefusalCase(
        kind="lock",
        name="other-bytes",
        write=_helper_write_lock,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason=_OTHER_HASH,
        step=_helper_remove_the_cache_copy,
        after=None,
        rows={"default": "L9", "moved": "L9"},
    ),
    _RefusalCase(
        kind="lock",
        name="other-bytes-only-copy",
        write=_helper_write_lock,
        break_listing=_helper_replace_the_only_copy,
        cause=_OB,
        reason=_OTHER_HASH,
        step=_helper_remove_the_cache_copy,
        after=_U,
        rows={"default": "L10", "moved": "L10"},
    ),
    _RefusalCase(
        kind="lock",
        name="count",
        write=_helper_write_lock,
        break_listing=_helper_overcount_after_a_revision,
        cause=_M,
        reason=_OVERCOUNT,
        step=_helper_check_out_the_record,
        after=None,
        rows={"default": "L11", "moved": "L11c", "moved-older-lock": "L11b"},
    ),
    _RefusalCase(
        kind="lock",
        name="undecodable",
        write=_helper_write_lock,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason=_UNUSABLE + "{cache}: line 1: bad hash 'not'",
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "L12", "moved": "L12"},
    ),
    _RefusalCase(
        kind="row",
        name="unreadable",
        write=_helper_write_row,
        break_listing=_helper_lock_out_the_cache_copy,
        cause=_U,
        reason=_UNREADABLE,
        step=_helper_give_access_back_to_the_cache_copy,
        after=None,
        rows={"default": "R1", "moved": "R1"},
    ),
    _RefusalCase(
        kind="row",
        name="committed-unreadable",
        write=_helper_write_row,
        break_listing=_helper_lock_out_the_committed_copy,
        cause=_U,
        reason=_COMMITTED_UNREADABLE,
        step=_helper_give_access_back_to_the_committed_copy,
        after=None,
        rows={"default": "R1", "moved": "R1"},
    ),
    _RefusalCase(
        kind="row",
        name="in-git",
        write=_helper_write_row,
        break_listing=_helper_keep_a_copy_in_git,
        cause=_U,
        reason=_MISSING,
        step=_helper_check_out_the_listing,
        after=None,
        rows={"default": "R2", "moved": "R3"},
    ),
    _RefusalCase(
        kind="row",
        name="missing",
        write=_helper_write_row,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason=_MISSING,
        step=_helper_restore_the_listing_from_a_backup,
        after=None,
        rows={"default": "R2", "moved": "R3"},
    ),
    _RefusalCase(
        kind="row",
        name="other-bytes",
        write=_helper_write_row,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason=_OTHER_HASH,
        step=_helper_remove_the_cache_copy,
        after=_U,
        rows={"default": "R4", "moved": "R4"},
    ),
    _RefusalCase(
        kind="row",
        name="count",
        write=_helper_write_row,
        break_listing=_helper_overcount,
        cause=_M,
        reason=_OVERCOUNT,
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "R5", "moved": "R6"},
    ),
    _RefusalCase(
        kind="row",
        name="undecodable",
        write=_helper_write_row,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason=_UNUSABLE + "{cache}: line 1: bad hash 'not'",
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "R5", "moved": "R6"},
    ),
    _RefusalCase(
        kind="pvt",
        name="unreadable",
        write=_helper_write_pvt,
        break_listing=_helper_lock_out_the_cache_copy,
        cause=_U,
        reason="{record} records the directory {hash}: {cache}: cannot be read (",
        step=_helper_give_access_back_to_the_cache_copy,
        after=None,
        rows={"default": "P1", "moved": "P1"},
    ),
    _RefusalCase(
        kind="pvt",
        name="committed-unreadable",
        write=_helper_write_pvt,
        break_listing=_helper_lock_out_the_committed_copy,
        cause=_U,
        reason="{record} records the directory {hash}: {committed}: cannot be read ({denied})",
        step=_helper_give_access_back_to_the_committed_copy,
        after=None,
        rows={"default": "P1", "moved": "P1"},
    ),
    _RefusalCase(
        kind="pvt",
        name="in-git",
        write=_helper_write_pvt,
        break_listing=_helper_keep_a_copy_in_git,
        cause=_U,
        reason=_PVT_MISSING,
        step=_helper_check_out_the_listing,
        after=None,
        rows={"default": "P3", "moved": "P3"},
    ),
    _RefusalCase(
        kind="pvt",
        name="other-committed-bytes-beside-its-directory",
        write=_helper_write_pvt_beside_its_directory,
        break_listing=_helper_replace_the_committed_copy,
        cause=_U,
        reason="{record} records the directory {hash}: {committed}: its bytes hash to {other}, "
        + "not to the directory hash {hash} its lock or .pvt records",
        step=_helper_move_the_committed_copy_aside_and_track_again,
        after=None,
        rows={"default": "P4", "moved": "P4"},
    ),
    _RefusalCase(
        kind="pvt",
        name="missing",
        write=_helper_write_pvt,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason=_PVT_MISSING,
        step=_helper_remove_the_pvt_and_its_listing,
        after=None,
        rows={"default": "P5", "moved": "P5"},
    ),
    _RefusalCase(
        kind="pvt",
        name="other-bytes",
        write=_helper_write_pvt,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason=_OTHER_HASH + " its lock or .pvt records",
        step=_helper_remove_the_cache_copy,
        after=None,
        rows={"default": "P6", "moved": "P6"},
    ),
    _RefusalCase(
        kind="pvt",
        name="collision",
        write=_helper_write_pvt,
        break_listing=_helper_forge_the_committed_copy,
        cause=_C,
        reason="{record} records the directory {hash}: {committed}: its bytes differ from the "
        + "canonical cache listing {cache}, though both hash to directory {hash}; refuse an "
        + "XXH64 collision",
        step=_helper_move_the_committed_copy_aside,
        after=None,
        rows={"default": "P7", "moved": "P7"},
    ),
    _RefusalCase(
        kind="pvt",
        name="count-beside-its-directory",
        write=_helper_write_pvt_beside_its_directory,
        break_listing=_helper_overcount,
        cause=_M,
        reason=_PVT_OVERCOUNT,
        step=_helper_track_again,
        after=None,
        rows={"default": "P8", "moved": "P8"},
    ),
    _RefusalCase(
        kind="pvt",
        name="count",
        write=_helper_write_pvt,
        break_listing=_helper_overcount_after_a_revision,
        cause=_M,
        reason=_PVT_OVERCOUNT,
        step=_helper_check_out_the_record,
        after=None,
        rows={"default": "P9", "moved": "P9"},
    ),
    _RefusalCase(
        kind="pvt",
        name="undecodable",
        write=_helper_write_pvt,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason=_UNUSABLE + "cache object {hash}: line 1: bad hash 'not'",
        step=_helper_take_no_step,
        after=_M,
        rows={"default": "P9", "moved": "P9"},
    ),
    _RefusalCase(
        kind="link",
        name="missing",
        write=_helper_write_link,
        break_listing=_helper_lose_every_copy,
        cause=_U,
        reason="the workspace link {record} names the directory tree {hash}, and no readable "
        + "listing of it is in the cache ({cache}) or committed in this project; its files are "
        + "unknown",
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "T1", "moved": "T1"},
    ),
    _RefusalCase(
        kind="link",
        name="other-bytes",
        write=_helper_write_link,
        break_listing=_helper_replace_the_cache_copy,
        cause=_OB,
        reason="{cache}: its bytes hash to {other}, not to the directory hash {hash} of the tree "
        + "the workspace link {record} names",
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "T1", "moved": "T1"},
    ),
    _RefusalCase(
        kind="link",
        name="undecodable",
        write=_helper_write_link,
        break_listing=_helper_forge_the_listing,
        cause=_M,
        reason="{cache}, the listing of the tree the workspace link {record} names: line 1: bad "
        + "hash 'not'",
        step=_helper_remove_the_record,
        after=None,
        rows={"default": "T2", "moved": "T2"},
    ),
)

# The steps of each remedy a refusal must keep, by its kind of record and cause
_LOCK_STEPS_PINNED = (
    "When `pivot status` reads such a stage",
    "or the directory `.pivot/stages` when every lock there is older",
    "A lock in `.pivot/stages` can also be the current one",
    "only the last way out below removes it",
    "If no copy is left and no pipeline declares the lock's stage",
    "A run-cache row of the same stage can still name that directory",
)
_ROW_STEPS_PINNED = (
    "No command removes one run-cache row yet",
    "It drops rows only in the state directory the run uses",
)
_PVT_STEPS_PINNED = (
    "`pivot pull --all` fetches the listing of every tracked directory",
    "with the directory present, `pivot track --force <path>` writes its current listing again",
    "If the directory is gone and no copy is left",
)
_TREE_LINK_PINNED = ("Remove the workspace link named above",)
_REMEDY_PINS: dict[tuple[str, gc._ListingCause], tuple[str, ...]] = {
    ("lock", _U): _LOCK_STEPS_PINNED,
    ("lock", _OB): _LOCK_STEPS_PINNED,
    ("lock", _M): (
        "Otherwise the lock is wrong: keep the listing",
        "names an older lock in `.pivot/stages`",
    ),
    ("row", _U): _ROW_STEPS_PINNED,
    ("row", _OB): _ROW_STEPS_PINNED,
    ("row", _M): ("Otherwise the row is wrong: keep the listing", *_ROW_STEPS_PINNED),
    ("pvt", _U): _PVT_STEPS_PINNED,
    ("pvt", _OB): _PVT_STEPS_PINNED,
    ("pvt", _C): (
        "an XXH64 collision, or a forged file",
        "Keep both until you know which one lists the directory's files",
    ),
    ("pvt", _M): (
        "Otherwise the `.pvt` is wrong",
        "`pivot track --force <path>` writes the `.pvt` and its listing again",
    ),
    ("link", _U): _TREE_LINK_PINNED,
    ("link", _OB): _TREE_LINK_PINNED,
    ("link", _M): (
        "this pivot cannot decode it",
        "Otherwise remove the workspace link named above",
    ),
}

_ROOT_READS_ANY_MODE = pytest.mark.skipif(
    os.geteuid() == 0, reason="root reads a file at mode 0o000"
)
_LOCKED_OUT = (_helper_lock_out_the_cache_copy, _helper_lock_out_the_committed_copy)
_REFUSAL_PARAMS = [
    pytest.param(
        case,
        _LAYOUTS[layout],
        id=f"{row}-{case.kind}-{case.name}-{layout}",
        marks=[_ROOT_READS_ANY_MODE] if case.break_listing in _LOCKED_OUT else [],
    )
    for case in _REFUSAL_CASES
    for layout, row in case.rows.items()
]


def _helper_outcome(result: click.testing.Result) -> tuple[int, list[str]]:
    """A collection's exit code and each listing remedy its output names."""
    flat = " ".join(result.output.split())
    return result.exit_code, [r for r in _LISTING_REMEDIES if " ".join(r.split()) in flat]


def _helper_expected_outcome(
    kind: gc._RecordKind, after: gc._ListingCause | None
) -> tuple[int, list[str]]:
    """What ``_helper_outcome`` reads after a case's step: exit 0 and no remedy, or exit 1 and
    the remedy of a refusal of ``after``."""
    if after is None:
        return 0, []
    return 1, [gc._listing_remedy(kind, after)]


@pytest.mark.parametrize(("case", "layout"), _REFUSAL_PARAMS)
def test_gc_listing_refusal_by_kind_and_cause(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    case: _RefusalCase,
    layout: Callable[[gc_project.Workspace], None],
) -> None:
    """Each row of the decision table of listing refusals that runs in process: a stage lock, a
    run-cache row, a `.pvt` or a workspace link names a directory whose listing a collection
    cannot use, in the default layout and after `core.state_dir` moved. The run refuses,
    removes nothing, names the record and says why, and gives the remedy
    ``gc._listing_remedy`` chooses for that kind of record and that cause. The first of its
    steps that runs in process then lets the next collection go on, or gives the refusal the
    row says it gives."""
    layout(workspace)
    tree = gc_project.publish_tree(workspace, "listing")
    gc_project.publish(workspace, "unnamed")
    written = case.break_listing(workspace, tree, case.write)
    before = (gc_project.keys(workspace), gc_project.trees(workspace))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    reason = case.reason.format(
        record=written.name,
        hash=tree["record"]["hash"],
        cache=_helper_cache_copy(workspace, tree),
        committed=written.committed,
        denied=os.strerror(errno.EACCES),
        other=listing.digest(_OTHER_BYTES),
    )
    assert reason in flat, result.output
    remedy = gc._listing_remedy(case.kind, case.cause)
    assert flat.endswith(f"{' '.join(remedy.split())} Nothing was removed."), result.output
    _helper_assert_listing_remedy(flat, remedy)
    for phrase in _REMEDY_PINS[(case.kind, case.cause)]:
        assert phrase in flat, result.output
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"

    case.step(workspace, tree, written, runner)
    again = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert _helper_outcome(again) == _helper_expected_outcome(case.kind, case.after), again.output


def test_gc_refuses_a_row_of_the_old_state_database_with_the_row_remedy(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """After `core.state_dir` moved, a run-cache row of the old `.pivot/state.lmdb` whose
    directory's listing is gone must not tell the user to remove that database: a pipeline
    run's prune does not reach it, and the row's remedy names no removal of a state database."""
    _helper_move_the_state_dir(workspace)
    tree = gc_project.publish_tree(workspace, "old-database-row")
    _helper_write_run_cache_row(workspace, tree["record"])
    cache.get_cache_path(workspace["object_root"], tree["record"]["hash"]).unlink()
    before = (gc_project.keys(workspace), gc_project.trees(workspace))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    assert str(workspace["root"] / ".pivot" / "state.lmdb") in flat, result.output
    _helper_assert_listing_remedy(flat, gc.REMEDY_ROW_LISTING)
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file at mode 0o000")
def test_gc_refuses_a_row_whose_listing_is_lost_after_the_prune_with_the_row_remedy(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A confirmed run re-reads the run-cache rows after its history prune
    (``gc.reread_run_cache``). A row the prune keeps, whose directory's listing became
    unreadable after the records were read, refuses there with the run-cache row's remedy, and
    nothing is removed."""
    tree = gc_project.publish_tree(workspace, "row-surviving-prune")
    gc_project.publish(workspace, "unnamed")
    (workspace["state_dir"] / "config.yaml").write_text("core:\n  run_history_retention: 1\n")
    _helper_record_runs(workspace, _AGED_RUNS)
    _helper_write_run_cache_row(workspace, tree["record"], "20260101_000006_0000000c")
    listing_path = cache.get_cache_path(workspace["object_root"], tree["record"]["hash"])
    mode = stat.S_IMODE(listing_path.stat().st_mode)
    before = (gc_project.keys(workspace), gc_project.trees(workspace))
    real_apply_prune = gc_cli._apply_prune
    pruned = list[int]()

    def prune_then_lose_the_listing(state_dir: pathlib.Path, retention: int) -> int:
        pruned.append(real_apply_prune(state_dir, retention))
        listing_path.chmod(0o000)
        return pruned[-1]

    monkeypatch.setattr(gc_cli, "_apply_prune", prune_then_lose_the_listing)
    try:
        result = gc_project.run(runner, "--yes", "--grace-hours", "0")
    finally:
        listing_path.chmod(mode)

    assert pruned == [2], "the real prune did not drop two runs before the listing was lost"
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    assert f"{os.strerror(errno.EACCES)}: {listing_path}" in flat, result.output
    _helper_assert_listing_remedy(flat, gc.REMEDY_ROW_LISTING)
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files and directories at mode 0o000")
@pytest.mark.parametrize(
    "blocked_part",
    [
        pytest.param("prefix", id="prefix-directory"),
        pytest.param("object", id="listing-object"),
    ],
)
def test_gc_refuses_a_pvt_whose_directory_listing_cannot_be_looked_up_or_read(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    blocked_part: str,
) -> None:
    """An unreadable cached listing refuses even with a committed copy, naming its .pvt."""
    tree = gc_project.publish_tree(workspace, "unreadable-tracked-listing")
    pvt = _helper_write_pvt(workspace, tree)
    gc_project.publish(workspace, "unnamed")
    listing_object = _helper_cache_copy(workspace, tree)
    unreadable = {"prefix": listing_object.parent, "object": listing_object}[blocked_part]
    mode = stat.S_IMODE(unreadable.stat().st_mode)
    before = (gc_project.keys(workspace), gc_project.trees(workspace))
    unreadable.chmod(0o000)
    try:
        result = gc_project.run(runner, "--yes", "--grace-hours", "0")
    finally:
        unreadable.chmod(mode)

    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    assert f"{pvt.name} records the directory {tree['record']['hash']}" in flat, result.output
    assert os.strerror(errno.EACCES) in flat, result.output
    assert str(listing_object) in flat, result.output
    _helper_assert_listing_remedy(flat, gc.REMEDY_PVT_LISTING)
    assert "pivot track --force <path>" in flat, result.output
    assert "pivot pull --all" in flat, result.output
    assert "If the directory is gone and no copy is left" in flat, result.output
    assert "with the directory present" in flat, result.output
    assert "to an unused name in the same directory" in flat, result.output
    assert " ".join(gc.REMEDY_ACCESS.split()) not in flat, "a readable project's remedy is named"
    assert " ".join(gc.REMEDY_TREE_LINK.split()) not in flat, "a .pvt is not a workspace tree link"
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


def test_gc_removes_a_tree_with_its_marker_and_leaves_its_lock_file(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree no record names goes with its `.verified` marker; lock files never go."""
    tree = gc_project.publish_tree(workspace, "dead-tree")
    tree_path = cache.tree_path(workspace["object_root"], tree["record"]["hash"])
    marker = tree_path.with_name(tree_path.name + cache.TREE_MARKER_SUFFIXES[0])
    tree_lock = tree_path.with_name(tree_path.name + ".lock")
    tree_lock.touch()
    assert marker.exists(), "a published tree is marked"

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert not tree_path.exists(), result.output
    assert not marker.exists(), "the marker outlived its tree"
    assert tree_lock.exists(), "a lock file was deleted"


def test_gc_keeps_an_object_published_inside_the_grace(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """An object published while a stage runs has no record yet, and is kept."""
    fresh = gc_project.publish(workspace, "fresh")

    result = gc_project.run(runner, "--yes")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {fresh}, result.output
    assert "1 by the 24.0h grace" in result.output, result.output


def test_gc_keeps_an_object_published_from_an_old_source_file(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A cached file carries its source's mtime, so an object's age is its ctime."""
    source = workspace["scratch"] / "old-source"
    source.write_text("published from an old file")
    a_month_ago = time.time() - 30 * 24 * 3600
    os.utime(source, (a_month_ago, a_month_ago))
    key, _ = cache.hash_file(source)
    cache.copy_to_cache(source, cache.get_cache_path(workspace["object_root"], key))
    cached = cache.get_cache_path(workspace["object_root"], key)
    assert cached.stat().st_mtime < time.time() - 3600, "the copy carried the source's mtime"

    result = gc_project.run(runner, "--yes")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {key}, result.output
    assert "1 by the 24.0h grace" in result.output, result.output


def test_gc_keeps_an_object_hardlinked_outside_the_cache(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """Some directory entry outside the cache holds that inode: a fact, not a guess."""
    held = gc_project.publish(workspace, "held")
    os.link(cache.get_cache_path(workspace["object_root"], held), workspace["scratch"] / "held")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {held}, result.output
    assert "1 still hardlinked elsewhere" in result.output, result.output


def test_gc_leaves_the_prefix_lock_and_temporary_entries(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A collection lists by "this name is a key", so it never takes a publisher's entry."""
    gc_project.publish(workspace, "dead")
    prefix = next(p for p in workspace["object_root"].iterdir() if len(p.name) == 2)
    temp = prefix / ".pivot_tmp_someone"
    temp.write_text("a publisher's staged file")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == set(), result.output
    assert temp.exists(), "a temporary entry a publisher owns was removed"
    assert (prefix / cache.PREFIX_LOCK).exists(), "the prefix lock was removed"


# =============================================================================
# A shared cache
# =============================================================================


def test_gc_refuses_an_external_cache_that_records_no_project(
    shared: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """Another project's locks may name these objects, and nothing says who they are."""
    dead = gc_project.publish(shared, "dead")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert f"Refusing to collect {shared['cache_dir']}: it is outside this project" in (
        result.output
    ), result.output
    assert "the cache records no project that uses it" in result.output, result.output
    assert "pivot gc --projects /path/to/other-project --projects /path/to/another" in (
        result.output
    ), result.output
    assert "If this project is the only user, run: pivot gc --projects ." in result.output
    assert "Nothing was removed." in result.output
    assert gc_project.keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_after_projects_needs_no_flag_next_time(
    shared: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """--projects registers what it names, so the refusal is a one-time cost per cache."""
    named = gc_project.publish(shared, "named")
    gc_project.publish(shared, "dead")
    gc_project.write_lock(shared, outs={None: types.FileHash(hash=named)})

    first = gc_project.run(runner, "--yes", "--grace-hours", "0", "--projects", ".")
    assert first.exit_code == 0, first.output
    assert gc_project.keys(shared) == {named}, first.output

    gc_project.publish(shared, "dead again")
    second = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert second.exit_code == 0, second.output
    assert gc_project.keys(shared) == {named}, second.output


def test_gc_keeps_what_a_second_projects_locks_name(
    shared: gc_project.Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """One worktree cannot read another's locks; the register is what says they exist."""
    mine = gc_project.publish(shared, "mine")
    theirs = gc_project.publish(shared, "theirs")
    gc_project.publish(shared, "dead")
    gc_project.write_lock(shared, outs={None: types.FileHash(hash=mine)})

    other_root = tmp_path / "second"
    other_root.mkdir()
    other = gc_project.workspace(other_root, shared["cache_dir"])
    gc_project.write_lock(other, stage_name="other/build", outs={None: types.FileHash(hash=theirs)})

    result = gc_project.run(runner, "--yes", "--grace-hours", "0", "--projects", str(other_root))

    assert result.exit_code == 0, result.output
    assert gc_project.keys(shared) == {mine, theirs}, result.output
    assert "in 2 projects" in result.output, result.output


def test_gc_refuses_while_a_registered_projects_root_is_absent(
    shared: gc_project.Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An absent root proves nothing (the disk may not be mounted), so the collection refuses,
    names the register entry, and removes nothing. Once the user deletes that entry for a
    project that is gone for good, the collection runs."""
    dead = gc_project.publish(shared, "dead")
    retired = tmp_path / "retired"
    (retired / ".pivot").mkdir(parents=True)
    naming.register_project(shared["cache_dir"], retired, retired / ".pivot")
    entry = naming.project_register_path(shared["cache_dir"], retired, retired / ".pivot")
    assert entry is not None
    shutil.rmtree(retired)

    refused = gc_project.run(runner, "--yes", "--grace-hours", "0", "--projects", ".")

    assert refused.exit_code != 0, refused.output
    assert str(retired) in refused.output, refused.output
    assert str(entry) in refused.output, refused.output
    assert entry.exists(), "a refused collection dropped the entry"
    assert dead in gc_project.keys(shared), "a refused collection removed an object"

    entry.unlink()
    collected = gc_project.run(runner, "--yes", "--grace-hours", "0", "--projects", ".")

    assert collected.exit_code == 0, collected.output
    assert dead not in gc_project.keys(shared), "the collection did not run once the entry was gone"


def test_gc_refuses_when_a_registered_project_cannot_be_read(
    shared: gc_project.Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A project whose records cannot be read may hold outputs this run would remove. The project
    is there, so the remedy is to restore access, never to delete its register entry."""
    dead = gc_project.publish(shared, "dead")
    other_root = tmp_path / "second"
    other_root.mkdir()
    other = gc_project.workspace(other_root, shared["cache_dir"])
    naming.register_project(shared["cache_dir"], other_root, other["state_dir"])
    naming.register_project(shared["cache_dir"], shared["root"], shared["state_dir"])
    # A lock file no reader can open: the collection learns nothing about what it names.
    (other["stages_dir"] / "other" / "build.lock").mkdir(parents=True)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert f"Refusing to collect {shared['cache_dir']}: it records 2 projects and 1 cannot " in (
        result.output
    ), result.output
    assert f"  {other_root} (host " in result.output, result.output
    lock_path = other["stages_dir"] / "other" / "build.lock"
    assert f"Is a directory: {lock_path}" in " ".join(result.output.split()), result.output
    assert "That project may hold outputs this run would remove." in result.output
    assert "Restore access to it, then collect again." in result.output, result.output
    assert "register entry" not in result.output, "an unreadable record is not a gone project"
    assert gc_project.keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_names_a_registered_peers_unreadable_config_as_what_to_fix(
    shared: gc_project.Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A registered peer whose configuration does not parse is there; the refusal says to fix
    its configuration, not that its root may be gone."""
    dead = gc_project.publish(shared, "dead")
    other_root = tmp_path / "second"
    other_root.mkdir()
    other = gc_project.workspace(other_root, shared["cache_dir"])
    naming.register_project(shared["cache_dir"], other_root, other["state_dir"])
    naming.register_project(shared["cache_dir"], shared["root"], shared["state_dir"])
    (other_root / ".pivot" / "config.yaml").write_text("cache: [unclosed\n")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert "its configuration cannot be read" in flat, result.output
    assert "Fix that project's configuration" in flat, result.output
    assert "not visible here" not in flat, "a peer that is there was called not visible"
    assert gc_project.keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_refuses_when_a_register_entry_cannot_be_read(
    shared: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A register entry pivot cannot parse hides a project that may own these objects."""
    dead = gc_project.publish(shared, "dead")
    entry = shared["cache_dir"] / naming.REGISTER_DIR / "unreadable.json"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("{not json")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert "it records 1 projects and 1 cannot be read:" in result.output, result.output
    assert str(entry) in result.output, result.output
    assert gc_project.keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_needs_no_register_when_the_cache_is_inside_the_project(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A cache under the project root has one user by construction."""
    gc_project.publish(workspace, "dead")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == set(), result.output


# =============================================================================
# Dry run, confirmation, disclosure and output
# =============================================================================


def test_gc_dry_run_removes_nothing_and_counts_what_a_real_run_removes(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """The plan a user reads is the collection they then get."""
    named = gc_project.publish(workspace, "named")
    dead = gc_project.publish(workspace, "dead")
    other_dead = gc_project.publish(workspace, "other dead")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})

    planned = gc_project.run_json(runner, "--dry-run", "--grace-hours", "0")
    assert gc_project.keys(workspace) == {named, dead, other_dead}, "a dry run removes nothing"

    done = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert planned["dry_run"] is True
    assert done["dry_run"] is False
    assert planned["removed"] == done["removed"], (planned, done)
    assert planned["kept"] == done["kept"], (planned, done)
    assert planned["scanned"] == done["scanned"], (planned, done)
    assert gc_project.keys(workspace) == {named}


def test_gc_dry_run_exits_zero_and_says_nothing_was_removed(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    dead = gc_project.publish(workspace, "dead")

    result = gc_project.run(runner, "--dry-run", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "Would remove 1 objects" in result.output, result.output
    assert "Nothing was removed (--dry-run)." in result.output, result.output
    assert gc_project.keys(workspace) == {dead}


def test_gc_remove_linked_discloses_the_objects_it_takes(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """Before removing an object another directory entry holds, the plan says how many."""
    held = gc_project.publish(workspace, "held")
    os.link(cache.get_cache_path(workspace["object_root"], held), workspace["scratch"] / "held")

    plan = gc_project.run(runner, "--dry-run", "--grace-hours", "0", "--remove-linked")
    assert plan.exit_code == 0, plan.output
    assert "--remove-linked: 1 of the 1 objects to remove" in plan.output, plan.output
    assert "are still hardlinked outside this cache" in plan.output, plan.output
    assert gc_project.keys(workspace) == {held}

    done = gc_project.run(runner, "--yes", "--grace-hours", "0", "--remove-linked")

    assert done.exit_code == 0, done.output
    assert "--remove-linked: 1 of the 1 objects to remove" in done.output, done.output
    assert gc_project.keys(workspace) == set()


def test_gc_refuses_to_remove_without_a_terminal_and_without_yes(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """Cron and CI cannot delete by accident."""
    dead = gc_project.publish(workspace, "dead")

    result = gc_project.run(runner, "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert "stdin is not a terminal" in result.output, result.output
    assert gc_project.keys(workspace) == {dead}


def test_gc_json_document_has_the_documented_shape(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    named = gc_project.publish(workspace, "named")
    gc_project.publish(workspace, "dead")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert set(document) == {"cache", "scanned", "kept", "removed", "projects", "dry_run"}
    assert document["cache"] == str(workspace["cache_dir"])
    assert document["projects"] == [str(workspace["root"])]
    assert document["scanned"]["objects"] == 2
    assert document["removed"]["objects"] == 1
    assert document["kept"]["objects"] == 1
    assert set(document["kept"]["by"]) == {
        "unfollowed",
        "locks",
        "run_cache",
        "links",
        "grace",
        "hardlinked",
    }, document
    assert document["kept"]["by"]["locks"] == 1


def test_gc_summary_counts_every_class_of_record(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """The summary says what kept each object."""
    named = gc_project.publish(workspace, "named")
    cached = gc_project.publish(workspace, "cached")
    linked = gc_project.publish(workspace, "linked")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    _helper_write_run_cache_row(workspace, types.FileHash(hash=cached))
    out = workspace["root"] / "out.txt"
    out.symlink_to(cache.get_cache_path(workspace["object_root"], linked))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "Scanned 3 objects" in result.output, result.output
    assert "2 named by 1 locks and 1 run-cache entries in 1 projects" in result.output
    assert "1 by 1 workspace links" in result.output, result.output
    assert "Removed 0 objects" in result.output, result.output
    assert "may hide records" not in result.output, result.output


# =============================================================================
# Concurrency
# =============================================================================


def test_gc_refuses_while_another_collection_holds_the_cache(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """One collection at a time, so two never plan against each other's deletions."""
    dead = gc_project.publish(workspace, "dead")
    fd = cache.open_cache_lock(workspace["cache_dir"] / naming.GC_LOCK)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        result = gc_project.run(runner, "--yes", "--grace-hours", "0")
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert result.exit_code != 0, result.output
    assert "another pivot gc holds" in result.output, result.output
    assert gc_project.keys(workspace) == {dead}


def _helper_refuse_flock(_fd: int, _operation: int) -> None:
    """What flock() does on Lustre without `flock` and on NFS with no lock manager."""
    raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))


def test_gc_refuses_where_the_filesystem_refuses_flock(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where flock is refused, gc refuses outright — even with a grace period — because the
    naming lock cannot protect writers from a concurrent collection."""
    dead = gc_project.publish(workspace, "dead")
    monkeypatch.setattr(fcntl, "flock", _helper_refuse_flock)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert "this filesystem refuses flock()" in result.output, result.output
    assert "Nothing was removed." in result.output, result.output
    assert gc_project.keys(workspace) == {dead}, "a refusal removes nothing"


def test_gc_refuses_flock_even_with_a_grace_period(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grace period does not rescue a collection where flock is refused: the naming lock is
    what makes deletion safe, and the grace is only extra protection."""
    dead = gc_project.publish(workspace, "dead")
    monkeypatch.setattr(fcntl, "flock", _helper_refuse_flock)

    result = gc_project.run(runner, "--yes", "--grace-hours", "24")

    assert result.exit_code != 0, result.output
    assert "this filesystem refuses flock()" in result.output, result.output
    assert gc_project.keys(workspace) == {dead}, "a refusal removes nothing"


def test_gc_waits_for_a_prefix_a_publisher_holds(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """The prefix lock a staging publisher holds keeps the collection out of that prefix."""
    dead = gc_project.publish(workspace, "dead")
    dead_path = cache.get_cache_path(workspace["object_root"], dead)
    fd = cache.open_cache_lock(dead_path.parent / cache.PREFIX_LOCK)
    fcntl.flock(fd, fcntl.LOCK_EX)
    outcome = list[int]()

    def _collect() -> None:
        outcome.append(gc_project.run(runner, "--yes", "--grace-hours", "0").exit_code)

    collector = threading.Thread(target=_collect)
    collector.start()
    try:
        time.sleep(1.0)
        assert dead_path.exists(), "the collection deleted inside a prefix a publisher holds"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        collector.join(timeout=60)

    assert not collector.is_alive(), "the collection never finished"
    assert outcome == [0], outcome
    assert not dead_path.exists(), "the collection did not resume once the lock was free"


# =============================================================================
# Run history
# =============================================================================


def test_gc_prunes_run_history_to_the_retention(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """The state-database warning sends users here, so `gc` applies the retention policy."""
    (workspace["state_dir"] / "config.yaml").write_text("core:\n  run_history_retention: 1\n")
    with state.StateDB(workspace["state_dir"]) as db:
        for index in range(3):
            db.write_run(
                run_history.RunManifest(
                    run_id=f"20260101T00000{index}-{index}",
                    started_at="2026-01-01T00:00:00Z",
                    ended_at="2026-01-01T00:00:01Z",
                    targeted_stages=[],
                    execution_order=[],
                    stages={},
                )
            )

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "Pruned 2 runs beyond the retention of 1" in result.output, result.output
    with state.StateDB(workspace["state_dir"]) as db:
        assert len(db.list_runs()) == 1, result.output


@pytest.mark.parametrize(
    ("runs", "row_run_id", "kept"),
    [
        pytest.param(_AGED_RUNS[1:], "20260101_000002_0000000c", True, id="history-not-full"),
        pytest.param(_AGED_RUNS, "20260101_000004_0000000c", True, id="newer-than-the-oldest-kept"),
        pytest.param(_AGED_RUNS, "20260101_000003_0000000c", True, id="as-old-as-the-oldest-kept"),
        pytest.param(
            _AGED_RUNS, "20260101_000002_0000000c", False, id="older-than-the-oldest-kept"
        ),
        pytest.param(_AGED_RUNS, "__remote__", True, id="filed-by-no-run"),
    ],
)
def test_gc_dry_run_drops_the_committed_rows_the_prune_drops(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    runs: tuple[str, ...],
    row_run_id: str,
    kept: bool,
) -> None:
    """A row `pivot commit` filed, under a run ID no recorded run has, names an object nothing
    else names. With `core.run_history_retention` at 2, the prune keeps that row while it keeps
    the rows of runs of its age, and prunes nothing while the history is not full; `--dry-run`
    counts the object as the confirmed run that follows it keeps or removes it, and that run's
    prune keeps or drops the row with it."""
    (workspace["state_dir"] / "config.yaml").write_text("core:\n  run_history_retention: 2\n")
    row_only = gc_project.publish(workspace, "named only by a committed row")
    _helper_record_runs(workspace, runs)
    _helper_write_run_cache_row(workspace, types.FileHash(hash=row_only), row_run_id)

    planned = gc_project.run_json(runner, "--dry-run", "--grace-hours", "0")
    done = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert (planned["kept"], planned["removed"]) == (done["kept"], done["removed"])
    assert (row_only in gc_project.keys(workspace)) is kept
    with state.StateDB(workspace["state_dir"], readonly=True) as db:
        assert (len(db.list_run_cache_rows()) == 1) is kept, "the prune and the plan disagree"


# =============================================================================
# The naming-lock protocol: gc holds naming.lock exclusive while it deletes,
# so no writer can name a cache object during the deletion pass.
# The re-read guard (round 2) is withdrawn; the naming lock replaces it.
# =============================================================================


def test_gc_creates_naming_lock_files(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A collection creates naming.lock and naming.turnstile in the cache."""
    gc_project.publish(workspace, "dead")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert (workspace["cache_dir"] / naming.NAMING_LOCK).exists(), "naming.lock not created"
    assert (workspace["cache_dir"] / naming.NAMING_TURNSTILE).exists(), "turnstile not created"


def test_gc_keeps_a_republished_object_hardlinked_after_the_plan(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hardlink-mode control that already passed: a hardlink checkout made between the plan
    and the delete shares the object's inode, so the per-object re-check keeps it by nlink even
    with no record and no grace. A mutant that drops the execute-time re-check fails here."""
    key = gc_project.publish(workspace, "hardlinked after the plan")
    path = cache.get_cache_path(workspace["object_root"], key)
    time.sleep(1.1)
    real_execute = gc.execute_plan

    def hardlink_then_execute(plan: gc.Plan, **kwargs: object) -> gc.ObjectCount:
        os.link(path, workspace["root"] / "data_hardlink")
        return real_execute(plan, **kwargs)  # pyright: ignore[reportArgumentType] - the same call

    monkeypatch.setattr(gc, "execute_plan", hardlink_then_execute)

    result = gc_project.run(runner, "--yes", "--grace-hours", str(1.0 / 3600.0))

    assert result.exit_code == 0, result.output
    assert key in gc_project.keys(workspace), "a hardlinked object was removed"


# =============================================================================
# A symlinked directory inside the project must be walked
# =============================================================================


def test_gc_keeps_an_object_a_pvt_under_a_symlinked_directory_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A project whose data directory is a symlink to another directory inside the project: the
    .pvt beneath it is read (the walk reaches the target directly and follows the link without
    looping), and the object it names is kept."""
    tracked = gc_project.publish(workspace, "under-symlink")
    real_dir = workspace["root"] / "data_real"
    real_dir.mkdir()
    track.write_pvt_file(
        real_dir / "tracked.txt.pvt",
        track.PvtData(path="tracked.txt", hash=tracked, size=len("under-symlink")),
    )
    link_dir = workspace["root"] / "data"
    link_dir.symlink_to(real_dir)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert tracked in gc_project.keys(workspace), (
        "an object named by a .pvt under a symlinked directory was removed"
    )


def test_gc_keeps_every_object_when_a_symlinked_directory_leaves_the_project(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """`data -> /mnt/big`, with the project's only record of an object beneath it. The collection
    does not follow a link out of the project, so it cannot read that record, and it keeps every
    object and removes nothing, naming the link. A mutant that stops detecting the outward link
    collects the object the hidden record names. The confirmed run calls ``keep_everything``
    again after it re-reads under the naming lock (``cli/gc.py``), so only a dry run, which
    reports the plan ``build_plan`` returns, shows that ``build_plan`` itself keeps everything."""
    tracked = gc_project.publish(workspace, "behind an outward link")
    dead = gc_project.publish(workspace, "named by nothing")
    outside = tmp_path_factory.mktemp("outside-the-project")
    track.write_pvt_file(
        outside / "tracked.txt.pvt",
        track.PvtData(path="tracked.txt", hash=tracked, size=len("behind an outward link")),
    )
    (workspace["root"] / "data").symlink_to(outside)

    dry = gc_project.run(runner, "--dry-run", "--grace-hours", "0")
    dry_document = gc_project.run_json(runner, "--dry-run", "--grace-hours", "0")
    result = gc_project.run(runner, "--yes", "--grace-hours", "0")
    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert dry.exit_code == 0, dry.output
    assert "Would remove 0 objects" in dry.output, dry.output
    assert dry_document["removed"] == {"objects": 0, "bytes": 0}, dry_document
    assert dry_document["kept"]["by"]["unfollowed"] == dry_document["scanned"]["objects"], (
        dry_document
    )
    assert result.exit_code == 0, result.output
    assert "symlinked directories that leave the project" in result.output, result.output
    assert str(workspace["root"] / "data") in result.output, result.output
    assert gc_project.keys(workspace) >= {tracked, dead}, "a collection removed an object"
    assert document["kept"]["by"]["unfollowed"] == document["scanned"]["objects"], document
    assert document["kept"]["by"]["locks"] == 0, document
    assert (
        "every object was kept because a symlink this run could not follow may hide records"
    ) in result.output, result.output
    assert "named by" not in result.output, result.output
    assert "workspace links" not in result.output, result.output
    assert "still hardlinked elsewhere" not in result.output, result.output


def test_gc_keeps_every_object_when_only_the_locked_walk_finds_an_unfollowed_link(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A link found after confirmation keeps every scanned object and explains why."""
    dead = gc_project.publish(workspace, "named by nothing")
    named = gc_project.publish(workspace, "named by a lock")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=named)})
    outside = tmp_path_factory.mktemp("outside-the-project")
    link = workspace["root"] / "data"
    naming_exclusive = gc.naming_exclusive

    @contextlib.contextmanager
    def link_under_lock(snapshot: gc.StoreSnapshot) -> Iterator[None]:
        with naming_exclusive(snapshot):
            link.symlink_to(outside)
            try:
                yield
            finally:
                link.unlink()

    monkeypatch.setattr(gc, "naming_exclusive", link_under_lock)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")
    json_result = gc_project.run(runner, "--json", "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert json_result.exit_code == 0, json_result.output
    assert gc_project.keys(workspace) == {dead, named}, "a collection removed an object"
    assert "symlinked directories that leave the project" in result.stderr, result.output
    assert str(link) in result.stderr, result.output
    assert "symlinked directories that leave the project" in json_result.stderr, json_result.output
    assert "every object was kept because" in result.stdout, result.output
    assert "may hide records" in result.stdout, result.output
    assert "named by" not in result.stdout, result.output
    assert "Removed 0 objects" in result.stdout, result.output
    document = json.loads(json_result.stdout)
    assert document["kept"]["by"] == {
        "unfollowed": document["scanned"]["objects"],
        "locks": 0,
        "run_cache": 0,
        "links": 0,
        "grace": 0,
        "hardlinked": 0,
    }, document
    assert document["kept"]["objects"] == document["scanned"]["objects"], document
    assert document["kept"]["bytes"] == document["scanned"]["bytes"], document
    assert document["removed"] == {"objects": 0, "bytes": 0}, document


def test_gc_keeps_every_object_when_a_symlink_cannot_be_classified(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#519 can leave a checkout link unclassified; that cannot license a delete."""
    tracked = gc_project.publish(workspace, "behind an unreadable checkout link")
    dead = gc_project.publish(workspace, "named by nothing")
    link = workspace["root"] / "possibly-cache-link"
    link.symlink_to(cache.get_cache_path(workspace["object_root"], tracked))

    def unreadable(_path: pathlib.Path, _root: pathlib.Path) -> str | None:
        raise exceptions.UnreadableLinkError(str(link), "Input/output error")

    monkeypatch.setattr(cache, "get_symlink_cache_key", unreadable)
    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "classify a symlink as a cache object" in result.output, result.output
    assert gc_project.keys(workspace) >= {tracked, dead}, "a collection removed an unknown link"


# =============================================================================
# BLK-3: a registered peer of an internal cache must be read
# =============================================================================


def test_gc_keeps_an_object_a_registered_peer_of_an_internal_cache_names(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A cache inside the project root can have a registered peer (another project pointing its
    PIVOT_CACHE_DIR at this one's internal cache). The collection must read the register and keep
    every object the peer's locks name."""
    mine = gc_project.publish(workspace, "mine")
    theirs = gc_project.publish(workspace, "theirs")
    gc_project.write_lock(workspace, outs={None: types.FileHash(hash=mine)})
    peer = tmp_path / "peer"
    peer_stages = peer / ".pivot" / "stages"
    peer_stages.mkdir(parents=True)
    lock.StageLock("peer/stage", peer_stages).write(
        types.LockData(
            code_manifest={"self:peer": "abc123"},
            params={},
            dep_hashes={},
            output_hashes={types.ArtifactIdentity("peer/stage", None): types.FileHash(hash=theirs)},
        )
    )
    naming.register_project(workspace["cache_dir"], peer, peer / ".pivot")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert theirs in gc_project.keys(workspace), (
        "an object named by a registered peer of an internal cache was removed"
    )


# =============================================================================
# --projects with a project that keeps its state outside .pivot (core.state_dir)
# =============================================================================


def test_gc_reads_a_named_project_from_its_configured_state_dir(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A project named by `--projects` that sets `core.state_dir` keeps its locks there, not in
    `.pivot`. The collection reads them from there, keeps what they name, and records the
    project with that state directory."""
    base = tmp_path_factory.mktemp("custom-state")
    other = base / "other"
    (other / ".pivot").mkdir(parents=True)
    (other / ".pivot" / "config.yaml").write_text("core:\n  state_dir: ../other-state\n")
    state_dir = base / "other-state"
    (state_dir / "stages").mkdir(parents=True)
    named = gc_project.publish(workspace, "named only by a lock in a custom state directory")
    lock.StageLock("other/stage", state_dir / "stages").write(
        types.LockData(
            code_manifest={"self:test": "abc123"},
            params={},
            dep_hashes={},
            output_hashes={types.ArtifactIdentity("other/stage", None): types.FileHash(hash=named)},
        )
    )

    result = gc_project.run(runner, "--yes", "--grace-hours", "0", "--projects", str(other))

    assert result.exit_code == 0, result.output
    assert named in gc_project.keys(workspace), (
        "an object the named project's lock names was removed"
    )
    entry_path = naming.project_register_path(workspace["cache_dir"], other.resolve(), state_dir)
    assert entry_path is not None
    entry = json.loads(entry_path.read_text())
    recorded = type(state_dir)(entry["state_dir"]).resolve()
    assert recorded == state_dir.resolve(), entry


def test_gc_refuses_a_named_project_whose_configured_state_dir_is_missing(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A named project whose configured state directory cannot be read names records pivot
    cannot see, so the collection refuses and removes nothing."""
    base = tmp_path_factory.mktemp("missing-state")
    other = base / "other"
    (other / ".pivot").mkdir(parents=True)
    (other / ".pivot" / "config.yaml").write_text("core:\n  state_dir: ../not-there\n")
    dead = gc_project.publish(workspace, "would be removed if the refusal were skipped")

    result = gc_project.run(runner, "--yes", "--grace-hours", "0", "--projects", str(other))

    assert result.exit_code != 0, result.output
    assert "state directory" in result.output, result.output
    assert dead in gc_project.keys(workspace), "a refused collection removed an object"


def test_gc_dry_run_refuses_a_named_project_whose_configured_state_dir_is_missing(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A dry run reports what the real run does. The real run refuses a named project whose
    state directory is missing, so the dry run refuses too instead of printing a removal plan."""
    base = tmp_path_factory.mktemp("missing-state-dry")
    other = base / "other"
    (other / ".pivot").mkdir(parents=True)
    (other / ".pivot" / "config.yaml").write_text("core:\n  state_dir: ../not-there\n")
    gc_project.publish(workspace, "a dry run must not plan to remove this")

    result = gc_project.run(runner, "--dry-run", "--projects", str(other))

    assert result.exit_code != 0, result.output
    assert "state directory" in result.output, result.output
    assert "Would remove" not in result.output, result.output


# =============================================================================
# A runtime that follows a link to a directory under O_DIRECTORY | O_NOFOLLOW
# =============================================================================


@pytest.mark.parametrize("replaced", ["after-listing", "while-opened"])
def test_gc_removes_nothing_through_a_prefix_link_the_runtime_follows_under_nofollow(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    replaced: str,
) -> None:
    """gVisor opens a link to a directory under ``O_DIRECTORY | O_NOFOLLOW`` and follows it, where
    Linux fails with ENOTDIR. A prefix directory replaced by a link to another store's prefix after
    the plan listed the store must not be followed: the plan would list the other store's
    objects and record that directory's identity, and the removal, following the same link,
    would find that identity and delete them. ``after-listing`` leaves the link there;
    ``while-opened`` puts it there only while each open runs, so an ``lstat`` before the open
    sees the real directory and only the identity of the opened descriptor tells them apart."""
    prefix = workspace["object_root"] / "ab"
    prefix.mkdir()
    foreign = workspace["scratch"] / "other-store" / prefix.name
    foreign.mkdir(parents=True)
    foreign_object = foreign / "0123456789abcd"
    foreign_object.write_text("another store's object")
    aside = prefix.with_name("aside")
    real_open = os.open
    real_prefix_names = gc._prefix_names

    def link_after_listing(store_fd: int) -> list[str]:
        names = real_prefix_names(store_fd)
        if not prefix.is_symlink():
            prefix.rmdir()
            prefix.symlink_to(foreign, target_is_directory=True)
        return names

    def gvisor_open(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if not (flags & os.O_DIRECTORY and flags & os.O_NOFOLLOW):
            return real_open(path, flags, mode, dir_fd=dir_fd)
        flags &= ~os.O_NOFOLLOW  # the runtime follows a link to a directory all the same
        if replaced != "while-opened" or os.fspath(path) != prefix.name:
            return real_open(path, flags, mode, dir_fd=dir_fd)
        prefix.rename(aside)
        prefix.symlink_to(foreign, target_is_directory=True)
        try:
            return real_open(path, flags, mode, dir_fd=dir_fd)
        finally:
            prefix.unlink()
            aside.rename(prefix)

    if replaced == "after-listing":
        monkeypatch.setattr(gc, "_prefix_names", link_after_listing)
    monkeypatch.setattr(os, "open", gvisor_open)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert foreign_object.exists(), "gc removed another store's object through a prefix link"
    assert result.exit_code == 0, result.output
    assert "Removed 0 objects" in result.output, result.output


def test_gc_removes_nothing_through_a_tree_directory_replaced_by_a_link_during_removal(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whole-directory tree's directories are read-only, so its removal makes each one
    writable as it reaches it. Every directory it removes from must stay the one it opened: a
    subdirectory replaced by a link to another store's directory while the removal is inside it
    must not send an unlink there. Retrying a refused unlink by its path from the prefix
    directory follows that link."""
    tree = workspace["cache_dir"] / gc.TREES_DIR / "cd" / "0123456789abcd"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "member").write_text("the tree's own copy")
    (tree / "sub").chmod(0o555)
    tree.chmod(0o555)
    foreign = workspace["scratch"] / "other-store"
    foreign.mkdir()
    foreign_member = foreign / "member"
    foreign_member.write_text("another store's object")
    hook_fired = False
    real_unlink = os.unlink

    def link_the_directory_then_unlink(
        path: str | os.PathLike[str], *, dir_fd: int | None = None
    ) -> None:
        nonlocal hook_fired
        if os.fspath(path) == "member" and not (tree / "sub").is_symlink():
            tree.chmod(0o755)
            (tree / "sub").rename(tree / "aside")
            (tree / "sub").symlink_to(foreign, target_is_directory=True)
            hook_fired = True
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", link_the_directory_then_unlink)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert hook_fired, "the test never replaced the tree directory"
    assert foreign_member.exists(), "gc removed another store's file through a tree link"
    assert result.exit_code == 0, result.output


def test_gc_keeps_a_plain_tree_directory_replaced_after_its_parent_is_scanned(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tree child captured as a directory cannot be replaced with another directory before it
    opens. The original and the replacement both stay: nothing after the parent scan decides
    that the replacement belongs to the doomed tree."""
    parent = tmp_path / "prefix"
    tree = parent / "tree"
    original = tree / "sub"
    original_member = original / "original"
    replacement = tree / "sub"
    planted_member = replacement / "planted"
    aside = tree / "aside"
    original_member.parent.mkdir(parents=True)
    original_member.write_text("the tree's original member")
    tree_identity = tree.stat()
    real_scandir = os.scandir
    hook_fired = False

    @contextlib.contextmanager
    def scan_then_replace(
        path: int | str | os.PathLike[str],
    ) -> Iterator[Iterator[os.DirEntry[str]]]:
        nonlocal hook_fired
        with real_scandir(path) as entries:
            yield entries
        if (
            not hook_fired
            and isinstance(path, int)
            and os.path.samestat(os.fstat(path), tree_identity)
        ):
            original.rename(aside)
            replacement.mkdir()
            planted_member.write_text("a directory planted after the scan")
            hook_fired = True

    monkeypatch.setattr(os, "scandir", scan_then_replace)
    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError):
            gc._remove_at(parent_fd, tree.name, is_dir=True)
    finally:
        os.close(parent_fd)

    assert hook_fired, "the test never replaced the scanned child"
    assert (aside / "original").exists(), "gc removed the directory it renamed aside"
    assert planted_member.exists(), "gc removed the directory planted after the scan"


def test_gc_refuses_a_tree_link_when_gvisor_follows_nofollow(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nested tree directory replaced only while gVisor-style open follows a link is refused
    before it can unlink the foreign directory's member."""
    parent = tmp_path / "prefix"
    tree = parent / "tree"
    original = tree / "sub"
    original_member = original / "original"
    foreign = tmp_path / "foreign"
    foreign_member = foreign / "member"
    aside = tree / "aside"
    original_member.parent.mkdir(parents=True)
    original_member.write_text("the tree's original member")
    foreign.mkdir()
    foreign_member.write_text("another store's member")
    real_open = os.open
    hook_fired = False

    def gvisor_open(
        path: str | os.PathLike[str], flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        nonlocal hook_fired
        if not (flags & os.O_DIRECTORY and flags & os.O_NOFOLLOW):
            return real_open(path, flags, mode, dir_fd=dir_fd)
        flags &= ~os.O_NOFOLLOW
        if os.fspath(path) != original.name or hook_fired:
            return real_open(path, flags, mode, dir_fd=dir_fd)
        original.rename(aside)
        original.symlink_to(foreign, target_is_directory=True)
        hook_fired = True
        try:
            return real_open(path, flags, mode, dir_fd=dir_fd)
        finally:
            original.unlink()
            aside.rename(original)

    monkeypatch.setattr(os, "open", gvisor_open)
    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError):
            gc._remove_at(parent_fd, tree.name, is_dir=True)
    finally:
        os.close(parent_fd)

    assert hook_fired, "the test never replaced the nested tree directory during open"
    assert foreign_member.exists(), "gc removed a foreign member through a gVisor-followed link"


def test_gc_keeps_a_tree_recreated_with_a_reused_inode(tmp_path: pathlib.Path) -> None:
    """A tree removed after gc records it can reuse its inode. Its change time distinguishes the
    replacement, so gc leaves the newly created tree and what it holds."""
    prefix = tmp_path / "prefix"
    tree = prefix / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub" / "old").write_text("the doomed tree member")
    old = tree.lstat()
    expected = old.st_dev, old.st_ino, old.st_ctime_ns
    (tree / "sub" / "old").unlink()
    (tree / "sub").rmdir()
    tree.rmdir()
    reused = False
    for attempt in range(1, 4001):
        candidate = prefix / f"made-{attempt}"
        candidate.mkdir()
        candidate_stat = candidate.lstat()
        if candidate_stat.st_ino == old.st_ino:
            candidate.rename(tree)
            reused = True
            break
    if not reused:
        pytest.skip("this filesystem did not reuse the removed tree inode")
    if tree.lstat().st_ctime_ns == old.st_ctime_ns:
        pytest.skip("this filesystem did not distinguish the reused inode by change time")
    planted = tree / "planted"
    planted.write_text("a tree made after the plan")
    prefix_fd = os.open(prefix, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(OSError):
            gc._remove_at(prefix_fd, tree.name, is_dir=True, expected=expected)
    finally:
        os.close(prefix_fd)

    assert planted.exists(), "gc removed a tree recreated with the doomed tree's inode"
