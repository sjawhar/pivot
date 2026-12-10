"""`pivot gc` removes every cache object no record names, and only those."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import shutil
import threading
import time
from typing import TYPE_CHECKING, TypedDict, cast

import pytest
import yaml

from pivot import cli, exceptions, project, run_history, types
from pivot.storage import cache, gc, listing, lock, naming, state, track

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Iterator

    import click.testing

_STAGE = "demo/train"


class Workspace(TypedDict):
    """A project, its cache and the directories a test writes records into."""

    root: pathlib.Path
    cache_dir: pathlib.Path
    object_root: pathlib.Path
    state_dir: pathlib.Path
    stages_dir: pathlib.Path
    scratch: pathlib.Path


def _helper_workspace(root: pathlib.Path, cache_dir: pathlib.Path) -> Workspace:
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


@pytest.fixture
def workspace(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    """A project whose cache lives inside it, so no register is needed."""
    root = tmp_path / "project"
    root.mkdir()
    space = _helper_workspace(root, root / ".pivot" / "cache")
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", None)
    return space


@pytest.fixture
def shared(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    """A project whose cache lives outside it, so the register decides."""
    root = tmp_path / "first"
    root.mkdir()
    space = _helper_workspace(root, tmp_path / "shared-cache")
    monkeypatch.setenv("PIVOT_CACHE_DIR", str(space["cache_dir"]))
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", None)
    return space


def _helper_publish(space: Workspace, content: str) -> str:
    """Publish one file object the way a stage does, and return its cache key."""
    source = space["scratch"] / f"source-{content}"
    source.write_text(content)
    key, _ = cache.hash_file(source)
    cache.copy_to_cache(source, cache.get_cache_path(space["object_root"], key))
    source.unlink()
    return key


def _helper_publish_tree(space: Workspace, name: str) -> listing.HashedDirectory:
    """Publish one directory object — its listing, its member blobs and its whole-directory
    tree — naming nothing."""
    source = space["scratch"] / name
    source.mkdir()
    (source / "a.txt").write_text(f"{name}-a")
    (source / "b.txt").write_text(f"{name}-b")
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


def _helper_write_lock(
    space: Workspace,
    stage_name: str = _STAGE,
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


def _helper_write_run_cache_row(
    space: Workspace, hash_info: types.HashInfo, run_id: str | None = None
) -> None:
    """Write a run-cache row as `pivot commit` files one: under a run ID that no recorded run
    has, ``run_id`` or else a new one (``run_history.generate_run_id``)."""
    with state.StateDB(space["state_dir"]) as db:
        db.apply_deferred_writes(
            _STAGE,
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


def _helper_run(runner: click.testing.CliRunner, *args: str) -> click.testing.Result:
    return runner.invoke(cli.cli, ["gc", *args])


def _helper_json(runner: click.testing.CliRunner, *args: str) -> gc.GcResult:
    """Run a collection and parse the one document it writes to stdout."""
    result = _helper_run(runner, "--json", *args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output[result.output.index("{") :])


def _helper_keys(space: Workspace) -> set[str]:
    """Every cache key still in the object store."""
    keys = set[str]()
    for prefix in space["object_root"].iterdir():
        if len(prefix.name) != 2:
            continue
        keys.update(
            prefix.name + entry.name
            for entry in prefix.iterdir()
            if cache.is_valid_hash(prefix.name + entry.name)
        )
    return keys


def _helper_trees(space: Workspace) -> set[str]:
    """Every whole-directory tree still in the cache."""
    keys = set[str]()
    trees = space["cache_dir"] / gc.TREES_DIR
    if not trees.is_dir():
        return keys
    for prefix in trees.iterdir():
        if len(prefix.name) != 2:
            continue
        keys.update(
            prefix.name + entry.name
            for entry in prefix.iterdir()
            if cache.is_valid_hash(prefix.name + entry.name)
        )
    return keys


# =============================================================================
# Every class of record keeps the objects it names
# =============================================================================


def test_gc_keeps_an_object_a_lock_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """An object a stage lock's outs name survives; an object nothing names does not."""
    named = _helper_publish(workspace, "named")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {named}, result.output


def test_gc_keeps_an_object_only_a_lock_dep_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A consumer's lock outlives the producer that made its input, so deps are roots."""
    dep = _helper_publish(workspace, "dependency")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(workspace, deps={"upstream/clean": types.FileHash(hash=dep)})

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {dep}, result.output


def test_gc_keeps_an_object_only_a_pvt_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """`pivot track` writes a .pvt and no lock; its object is live."""
    tracked = _helper_publish(workspace, "tracked")
    _helper_publish(workspace, "unnamed")
    track.write_pvt_file(
        workspace["root"] / "data.txt.pvt",
        track.PvtData(path="data.txt", hash=tracked, size=len("tracked")),
    )

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {tracked}, result.output


def test_gc_keeps_an_object_only_a_run_cache_row_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A run-cache row restores outputs the current lock no longer names."""
    cached = _helper_publish(workspace, "cached")
    _helper_publish(workspace, "unnamed")
    _helper_write_run_cache_row(workspace, types.FileHash(hash=cached))

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {cached}, result.output


def test_gc_keeps_an_object_only_a_workspace_symlink_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """`pivot repro --no-commit` and a deleted stage leave outputs with no lock."""
    linked = _helper_publish(workspace, "linked")
    _helper_publish(workspace, "unnamed")
    out = workspace["root"] / "data" / "demo" / "out.txt"
    out.parent.mkdir(parents=True)
    out.symlink_to(cache.get_cache_path(workspace["object_root"], linked))

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {linked}, result.output
    assert out.resolve().exists(), "the checked-out output must not dangle"


def test_gc_keeps_a_tree_only_a_workspace_symlink_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A whole-directory symlink checkout links the output to the tree, and `pivot get --rev`
    leaves one whose record is in git history alone. The link names that tree."""
    tree = _helper_publish_tree(workspace, "linked-tree")
    dead = _helper_publish_tree(workspace, "dead-tree")
    out = workspace["root"] / "data" / "demo" / "out"
    out.parent.mkdir(parents=True)
    out.symlink_to(cache.tree_path(workspace["object_root"], tree["record"]["hash"]).resolve())

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_trees(workspace) == {tree["record"]["hash"]}, result.output
    assert out.resolve().is_dir(), "the checked-out directory must not dangle"
    assert dead["record"]["hash"] not in _helper_keys(workspace), "nothing names the dead tree"


def test_gc_keeps_the_members_a_run_cache_rows_directory_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A row records a directory by its listing's hash, size and file count; the members it
    restores are named only inside that listing."""
    tree = _helper_publish_tree(workspace, "row-tree")
    _helper_publish(workspace, "unnamed")
    _helper_write_run_cache_row(workspace, tree["record"])

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    members = {entry["hash"] for entry in tree["listing"]["files"]}
    assert _helper_keys(workspace) == {tree["record"]["hash"], *members}, result.output


def test_gc_keeps_what_a_killed_runs_backup_still_links(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """#538 renames an output aside (`.pivot_backup_<token>.old`) and checks it before removing
    it. A run killed there leaves the backup beside the output, holding the old output's links,
    until a later restore of that path checks and removes it. Those links name their objects."""
    linked = _helper_publish(workspace, "backed-up member")
    tree = _helper_publish_tree(workspace, "backed-up-tree")
    _helper_publish(workspace, "unnamed")
    outputs = workspace["root"] / "data" / "demo"
    outputs.mkdir(parents=True)
    backup = outputs / ".pivot_backup_0123abcd.old"
    backup.mkdir()
    (backup / "member.txt").symlink_to(cache.get_cache_path(workspace["object_root"], linked))
    tree_backup = outputs / ".pivot_backup_4567cdef.old"
    tree_backup.symlink_to(
        cache.tree_path(workspace["object_root"], tree["record"]["hash"]).resolve()
    )

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {linked, tree["record"]["hash"]}, result.output
    assert _helper_trees(workspace) == {tree["record"]["hash"]}, result.output
    assert (backup / "member.txt").resolve().exists(), "the backup's link dangles"


def test_gc_keeps_what_an_older_pivots_lock_lists_inline(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A lock an older pivot wrote (schema 2) lists a directory's files inline and records the
    directory by that pivot's own hash, the name of its whole-directory tree object. Every
    member, that hash and the listing this pivot derives from it are live."""
    first = _helper_publish(workspace, "older member one")
    second = _helper_publish(workspace, "older member two")
    legacy_tree = "fedcba9876543210"
    _helper_publish(workspace, "unnamed")
    lock_path = workspace["stages_dir"] / f"{_STAGE}.lock"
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

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert {first, second, legacy_tree} <= _helper_keys(workspace), result.output


@pytest.mark.parametrize("where", ["top level", "entry"])
def test_gc_refuses_a_lock_with_a_key_it_does_not_know(
    workspace: Workspace, runner: click.testing.CliRunner, where: str
) -> None:
    """A newer pivot may add a key to a stage lock that lists objects, at the top level or in an
    entry. A collection that skipped it would remove what it names, so it refuses, naming the
    lock, and removes nothing."""
    named = _helper_publish(workspace, "named by outs")
    read = _helper_publish(workspace, "named only by an unknown key")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{_STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    if where == "top level":
        document["writes"] = [read]
    else:
        document["outs"][0]["writes"] = [read]
    lock_path.write_text(yaml.safe_dump(document))

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert str(lock_path) in result.output and "writes" in result.output, result.output
    assert _helper_keys(workspace) == {named, read}, "a refused collection removed an object"


@pytest.mark.parametrize("entries", ["deps", "outs"])
@pytest.mark.parametrize("isexec", ["true", 1, None], ids=["string", "number", "null"])
def test_gc_refuses_a_lock_with_a_non_boolean_isexec(
    workspace: Workspace, runner: click.testing.CliRunner, entries: str, isexec: object
) -> None:
    """A file entry's executable bit is a boolean. A lock whose bit is anything else is one this
    pivot cannot fully interpret, so a collection refuses it, naming the lock and the key, and
    removes nothing."""
    dep = _helper_publish(workspace, "named by deps")
    out = _helper_publish(workspace, "named by outs")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(
        workspace,
        outs={None: types.FileHash(hash=out, isexec=False)},
        deps={"upstream/clean": types.FileHash(hash=dep, isexec=False)},
    )
    lock_path = workspace["stages_dir"] / f"{_STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document[entries][0]["isexec"] = isexec
    lock_path.write_text(yaml.safe_dump(document))
    before = _helper_keys(workspace)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(lock_path) in flat and "isexec" in flat, result.output
    assert _helper_keys(workspace) == before, "a refused collection removed an object"


def test_gc_keeps_the_objects_of_records_that_hold_bits(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A stage lock and a run-cache row, as a run writes them, and a `.pvt`, as `pivot track`
    writes it, record each single file with its executable bit. A collection reads each of them
    and keeps every object they name."""
    dep = _helper_publish(workspace, "a dependency")
    out = _helper_publish(workspace, "an executable output")
    tracked = _helper_publish(workspace, "an executable tracked file")
    row_output = _helper_publish(workspace, "a row's executable output")
    _helper_publish(workspace, "named by nothing")
    _helper_write_lock(
        workspace,
        outs={None: types.FileHash(hash=out, isexec=True)},
        deps={"upstream/clean": types.FileHash(hash=dep, isexec=False)},
    )
    track.write_pvt_file(
        workspace["root"] / "tool.sh.pvt",
        track.PvtData(
            path="tool.sh", hash=tracked, size=len("an executable tracked file"), isexec=True
        ),
    )
    _helper_write_run_cache_row(workspace, types.FileHash(hash=row_output, isexec=True))
    document = yaml.safe_load((workspace["stages_dir"] / f"{_STAGE}.lock").read_text())
    with state.StateDB(workspace["state_dir"], readonly=True) as db:
        ((_, row),) = db.list_run_cache_rows()
    assert (document["deps"], document["outs"]) == (
        [{"producer": "upstream/clean", "key": None, "hash": dep, "isexec": False}],
        [{"key": None, "hash": out, "isexec": True}],
    ), "the lock holds the bits"
    assert json.loads(row)["output_hashes"] == [
        {"path": "data/demo/train.txt", "hash": row_output, "isexec": True}
    ], "the row holds the bit"

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {dep, out, tracked, row_output}, result.output


def test_gc_keeps_every_object_a_locks_reads_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """#544: a lock lists the objects its run read by hash under a top-level `reads`. Each is
    live: the input that names it reruns the stage, and the lock is what keeps it."""
    named = _helper_publish(workspace, "named by outs")
    first = _helper_publish(workspace, "read by hash, first")
    second = _helper_publish(workspace, "read by hash, second")
    dead = _helper_publish(workspace, "named by nothing")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{_STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document["reads"] = sorted([first, second])
    lock_path.write_text(yaml.safe_dump(document))

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {named, first, second}, result.output
    assert dead not in _helper_keys(workspace)


def test_gc_refuses_a_lock_whose_reads_are_not_hashes(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A `reads` this pivot cannot read as content hashes names objects it cannot see."""
    named = _helper_publish(workspace, "named by outs")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{_STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document["reads"] = ["not-a-key"]
    lock_path.write_text(yaml.safe_dump(document))
    before = _helper_keys(workspace)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(lock_path) in flat and "a field reads it cannot read" in flat, result.output
    assert _helper_keys(workspace) == before, "a refused collection removed an object"


def test_gc_keeps_what_a_run_cache_rows_and_a_no_commit_records_reads_name(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A run-cache row restores a stage and writes its `reads` into the lock; a `nocommit:`
    record's `reads` goes into the lock `pivot commit` writes. Both are live until then."""
    output = _helper_publish(workspace, "a row's output")
    row_read = _helper_publish(workspace, "read by the row's run")
    pending_read = _helper_publish(workspace, "read by an uncommitted run")
    dead = _helper_publish(workspace, "named by nothing")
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

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert {output, row_read, pending_read} <= _helper_keys(workspace), result.output
    assert dead not in _helper_keys(workspace), result.output


def test_gc_refuses_a_lock_from_a_newer_schema(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A lock whose schema is newer than this pivot's may record objects in a form this pivot
    cannot read, so a collection refuses it rather than read the parts it knows."""
    named = _helper_publish(workspace, "named by a newer lock")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = workspace["stages_dir"] / f"{_STAGE}.lock"
    document = yaml.safe_load(lock_path.read_text())
    document["schema_version"] = lock.SCHEMA_VERSION + 1
    lock_path.write_text(yaml.safe_dump(document))
    before = _helper_keys(workspace)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert str(lock_path) in result.output and "newer" in result.output, result.output
    assert _helper_keys(workspace) == before, "a refused collection removed an object"


def _helper_rewrite_lock(
    space: Workspace, key: str, value: object, *, remove: bool = False
) -> pathlib.Path:
    """Set (or, with ``remove``, delete) ``key`` in the stage lock's YAML and write it back."""
    lock_path = space["stages_dir"] / f"{_STAGE}.lock"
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
    workspace: Workspace,
    runner: click.testing.CliRunner,
    key: str,
    value: object,
    remove: bool,
    reason: str,
) -> None:
    """A lock with a schema version that is not a whole number, a lock key missing, or a field
    of the wrong type may hold objects in a form this pivot cannot read (a newer pivot's), so a
    collection refuses, naming the lock and the reason, rather than read the text's keys."""
    named = _helper_publish(workspace, "named by the lock")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})
    lock_path = _helper_rewrite_lock(workspace, key, value, remove=remove)
    before = _helper_keys(workspace)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(lock_path) in flat and reason in flat, result.output
    assert "Fix or resolve that record" in flat, "a lock refusal names the wrong remedy"
    assert "register entry" not in flat, "a lock refusal tells the user to delete an entry"
    assert _helper_keys(workspace) == before, "a refused collection removed an object"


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
    workspace: Workspace, runner: click.testing.CliRunner, text: str, reason: str
) -> None:
    """A tracked directory's `.pvt` names its files only through its listing, so the text of
    one pivot cannot read says nothing of which objects it keeps (P20). A collection refuses,
    naming the `.pvt`, and removes nothing."""
    dead = _helper_publish(workspace, "named by nothing")
    pvt = workspace["root"] / "data.pvt"
    pvt.write_text(text)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(pvt) in flat and reason in flat, result.output
    assert "Fix or resolve that record" in flat, "a .pvt refusal names the wrong remedy"
    assert "register entry" not in flat, "a .pvt refusal tells the user to delete an entry"
    assert "keeping every cache object" not in result.output, result.output
    assert dead in _helper_keys(workspace), "a refused collection removed an object"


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
    workspace: Workspace, runner: click.testing.CliRunner, row: bytes, reason: str
) -> None:
    """A run-cache row restores outputs without a lock; one this pivot cannot read may name any
    object, so a collection refuses, naming the row."""
    dead = _helper_publish(workspace, "named by nothing")
    _helper_write_run_cache_row(workspace, types.FileHash(hash=dead))
    with state.StateDB(workspace["state_dir"]) as db:
        ((name, _),) = db.list_run_cache_rows()
        with db._write_transaction() as txn:  # a damaged row, as no pivot writes one
            txn.put(state._RUNCACHE_PREFIX + name.encode(), row)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert name in flat and reason in flat, result.output
    assert "Fix or resolve that record" in flat, "a row refusal names the wrong remedy"
    assert "register entry" not in flat, "a row refusal tells the user to delete an entry"
    assert dead in _helper_keys(workspace), "a refused collection removed an object"


def test_gc_keeps_a_trees_members_while_the_tree_lives(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree holds copies, so its members must be kept beside it or a repair fails."""
    tree = _helper_publish_tree(workspace, "kept-tree")
    _helper_publish(workspace, "unnamed")
    _helper_write_lock(
        workspace, outs={None: tree["record"]}, hashed_dirs={tree["record"]["hash"]: tree}
    )

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    members = {entry["hash"] for entry in tree["listing"]["files"]}
    assert _helper_keys(workspace) == {tree["record"]["hash"], *members}, result.output
    assert _helper_trees(workspace) == {tree["record"]["hash"]}, "the tree a lock names went"


def test_gc_removes_a_tree_with_its_marker_and_leaves_its_lock_file(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree no record names goes with its `.verified` marker; lock files never go."""
    tree = _helper_publish_tree(workspace, "dead-tree")
    tree_path = cache.tree_path(workspace["object_root"], tree["record"]["hash"])
    marker = tree_path.with_name(tree_path.name + cache.TREE_MARKER_SUFFIXES[0])
    tree_lock = tree_path.with_name(tree_path.name + ".lock")
    tree_lock.touch()
    assert marker.exists(), "a published tree is marked"

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert not tree_path.exists(), result.output
    assert not marker.exists(), "the marker outlived its tree"
    assert tree_lock.exists(), "a lock file was deleted"


def test_gc_keeps_an_object_published_inside_the_grace(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """An object published while a stage runs has no record yet, and is kept."""
    fresh = _helper_publish(workspace, "fresh")

    result = _helper_run(runner, "--yes")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {fresh}, result.output
    assert "1 published in the last 24.0h" in result.output, result.output


def test_gc_keeps_an_object_published_from_an_old_source_file(
    workspace: Workspace, runner: click.testing.CliRunner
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

    result = _helper_run(runner, "--yes")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {key}, result.output
    assert "1 published in the last 24.0h" in result.output, result.output


def test_gc_keeps_an_object_hardlinked_outside_the_cache(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """Some directory entry outside the cache holds that inode: a fact, not a guess."""
    held = _helper_publish(workspace, "held")
    os.link(cache.get_cache_path(workspace["object_root"], held), workspace["scratch"] / "held")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == {held}, result.output
    assert "1 still hardlinked elsewhere" in result.output, result.output


def test_gc_leaves_the_prefix_lock_and_temporary_entries(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A collection lists by "this name is a key", so it never takes a publisher's entry."""
    _helper_publish(workspace, "dead")
    prefix = next(p for p in workspace["object_root"].iterdir() if len(p.name) == 2)
    temp = prefix / ".pivot_tmp_someone"
    temp.write_text("a publisher's staged file")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == set(), result.output
    assert temp.exists(), "a temporary entry a publisher owns was removed"
    assert (prefix / cache.PREFIX_LOCK).exists(), "the prefix lock was removed"


# =============================================================================
# A shared cache
# =============================================================================


def test_gc_refuses_an_external_cache_that_records_no_project(
    shared: Workspace, runner: click.testing.CliRunner
) -> None:
    """Another project's locks may name these objects, and nothing says who they are."""
    dead = _helper_publish(shared, "dead")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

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
    assert _helper_keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_after_projects_needs_no_flag_next_time(
    shared: Workspace, runner: click.testing.CliRunner
) -> None:
    """--projects registers what it names, so the refusal is a one-time cost per cache."""
    named = _helper_publish(shared, "named")
    _helper_publish(shared, "dead")
    _helper_write_lock(shared, outs={None: types.FileHash(hash=named)})

    first = _helper_run(runner, "--yes", "--grace-hours", "0", "--projects", ".")
    assert first.exit_code == 0, first.output
    assert _helper_keys(shared) == {named}, first.output

    _helper_publish(shared, "dead again")
    second = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert second.exit_code == 0, second.output
    assert _helper_keys(shared) == {named}, second.output


def test_gc_keeps_what_a_second_projects_locks_name(
    shared: Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """One worktree cannot read another's locks; the register is what says they exist."""
    mine = _helper_publish(shared, "mine")
    theirs = _helper_publish(shared, "theirs")
    _helper_publish(shared, "dead")
    _helper_write_lock(shared, outs={None: types.FileHash(hash=mine)})

    other_root = tmp_path / "second"
    other_root.mkdir()
    other = _helper_workspace(other_root, shared["cache_dir"])
    _helper_write_lock(other, stage_name="other/build", outs={None: types.FileHash(hash=theirs)})

    result = _helper_run(runner, "--yes", "--grace-hours", "0", "--projects", str(other_root))

    assert result.exit_code == 0, result.output
    assert _helper_keys(shared) == {mine, theirs}, result.output
    assert "in 2 projects" in result.output, result.output


def test_gc_refuses_while_a_registered_projects_root_is_absent(
    shared: Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """An absent root proves nothing (the disk may not be mounted), so the collection refuses,
    names the register entry, and removes nothing. Once the user deletes that entry for a
    project that is gone for good, the collection runs."""
    dead = _helper_publish(shared, "dead")
    retired = tmp_path / "retired"
    (retired / ".pivot").mkdir(parents=True)
    naming.register_project(shared["cache_dir"], retired, retired / ".pivot")
    entry = naming.project_register_path(shared["cache_dir"], retired, retired / ".pivot")
    assert entry is not None
    shutil.rmtree(retired)

    refused = _helper_run(runner, "--yes", "--grace-hours", "0", "--projects", ".")

    assert refused.exit_code != 0, refused.output
    assert str(retired) in refused.output, refused.output
    assert str(entry) in refused.output, refused.output
    assert entry.exists(), "a refused collection dropped the entry"
    assert dead in _helper_keys(shared), "a refused collection removed an object"

    entry.unlink()
    collected = _helper_run(runner, "--yes", "--grace-hours", "0", "--projects", ".")

    assert collected.exit_code == 0, collected.output
    assert dead not in _helper_keys(shared), "the collection did not run once the entry was gone"


def test_gc_refuses_when_a_registered_project_cannot_be_read(
    shared: Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A project whose records cannot be read may hold outputs this run would remove. The project
    is there, so the remedy is to restore access, never to delete its register entry."""
    dead = _helper_publish(shared, "dead")
    other_root = tmp_path / "second"
    other_root.mkdir()
    other = _helper_workspace(other_root, shared["cache_dir"])
    naming.register_project(shared["cache_dir"], other_root, other["state_dir"])
    naming.register_project(shared["cache_dir"], shared["root"], shared["state_dir"])
    # A lock file no reader can open: the collection learns nothing about what it names.
    (other["stages_dir"] / "other" / "build.lock").mkdir(parents=True)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert f"Refusing to collect {shared['cache_dir']}: it records 2 projects and 1 cannot " in (
        result.output
    ), result.output
    assert f"  {other_root} (host " in result.output, result.output
    assert "Is a directory" in result.output, result.output
    assert "That project may hold outputs this run would remove." in result.output
    assert "Restore access to it, then collect again." in result.output, result.output
    assert "register entry" not in result.output, "an unreadable record is not a gone project"
    assert _helper_keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_names_a_registered_peers_unreadable_config_as_what_to_fix(
    shared: Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A registered peer whose configuration does not parse is there; the refusal says to fix
    its configuration, not that its root may be gone."""
    dead = _helper_publish(shared, "dead")
    other_root = tmp_path / "second"
    other_root.mkdir()
    other = _helper_workspace(other_root, shared["cache_dir"])
    naming.register_project(shared["cache_dir"], other_root, other["state_dir"])
    naming.register_project(shared["cache_dir"], shared["root"], shared["state_dir"])
    (other_root / ".pivot" / "config.yaml").write_text("cache: [unclosed\n")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert "its configuration cannot be read" in flat, result.output
    assert "Fix that project's configuration" in flat, result.output
    assert "not visible here" not in flat, "a peer that is there was called not visible"
    assert _helper_keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_refuses_when_a_register_entry_cannot_be_read(
    shared: Workspace, runner: click.testing.CliRunner
) -> None:
    """A register entry pivot cannot parse hides a project that may own these objects."""
    dead = _helper_publish(shared, "dead")
    entry = shared["cache_dir"] / naming.REGISTER_DIR / "unreadable.json"
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("{not json")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert "it records 1 projects and 1 cannot be read:" in result.output, result.output
    assert str(entry) in result.output, result.output
    assert _helper_keys(shared) == {dead}, "a refusal removes nothing"


def test_gc_needs_no_register_when_the_cache_is_inside_the_project(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A cache under the project root has one user by construction."""
    _helper_publish(workspace, "dead")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert _helper_keys(workspace) == set(), result.output


# =============================================================================
# Dry run, confirmation, disclosure and output
# =============================================================================


def test_gc_dry_run_removes_nothing_and_counts_what_a_real_run_removes(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """The plan a user reads is the collection they then get."""
    named = _helper_publish(workspace, "named")
    dead = _helper_publish(workspace, "dead")
    other_dead = _helper_publish(workspace, "other dead")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})

    planned = _helper_json(runner, "--dry-run", "--grace-hours", "0")
    assert _helper_keys(workspace) == {named, dead, other_dead}, "a dry run removes nothing"

    done = _helper_json(runner, "--yes", "--grace-hours", "0")

    assert planned["dry_run"] is True
    assert done["dry_run"] is False
    assert planned["removed"] == done["removed"], (planned, done)
    assert planned["kept"] == done["kept"], (planned, done)
    assert planned["scanned"] == done["scanned"], (planned, done)
    assert _helper_keys(workspace) == {named}


def test_gc_dry_run_exits_zero_and_says_nothing_was_removed(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    dead = _helper_publish(workspace, "dead")

    result = _helper_run(runner, "--dry-run", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "Would remove 1 objects" in result.output, result.output
    assert "Nothing was removed (--dry-run)." in result.output, result.output
    assert _helper_keys(workspace) == {dead}


def test_gc_remove_linked_discloses_the_objects_it_takes(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """Before removing an object another directory entry holds, the plan says how many."""
    held = _helper_publish(workspace, "held")
    os.link(cache.get_cache_path(workspace["object_root"], held), workspace["scratch"] / "held")

    plan = _helper_run(runner, "--dry-run", "--grace-hours", "0", "--remove-linked")
    assert plan.exit_code == 0, plan.output
    assert "--remove-linked: 1 of the 1 objects to remove" in plan.output, plan.output
    assert "are still hardlinked outside this cache" in plan.output, plan.output
    assert _helper_keys(workspace) == {held}

    done = _helper_run(runner, "--yes", "--grace-hours", "0", "--remove-linked")

    assert done.exit_code == 0, done.output
    assert "--remove-linked: 1 of the 1 objects to remove" in done.output, done.output
    assert _helper_keys(workspace) == set()


def test_gc_refuses_to_remove_without_a_terminal_and_without_yes(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """Cron and CI cannot delete by accident."""
    dead = _helper_publish(workspace, "dead")

    result = _helper_run(runner, "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert "stdin is not a terminal" in result.output, result.output
    assert _helper_keys(workspace) == {dead}


def test_gc_json_document_has_the_documented_shape(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    named = _helper_publish(workspace, "named")
    _helper_publish(workspace, "dead")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})

    document = _helper_json(runner, "--yes", "--grace-hours", "0")

    assert set(document) == {"cache", "scanned", "kept", "removed", "projects", "dry_run"}
    assert document["cache"] == str(workspace["cache_dir"])
    assert document["projects"] == [str(workspace["root"])]
    assert document["scanned"]["objects"] == 2
    assert document["removed"]["objects"] == 1
    assert document["kept"]["objects"] == 1
    assert set(document["kept"]["by"]) == {
        "locks",
        "run_cache",
        "links",
        "grace",
        "hardlinked",
    }, document
    assert document["kept"]["by"]["locks"] == 1


def test_gc_summary_counts_every_class_of_record(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """The summary says what kept each object."""
    named = _helper_publish(workspace, "named")
    cached = _helper_publish(workspace, "cached")
    linked = _helper_publish(workspace, "linked")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=named)})
    _helper_write_run_cache_row(workspace, types.FileHash(hash=cached))
    out = workspace["root"] / "out.txt"
    out.symlink_to(cache.get_cache_path(workspace["object_root"], linked))

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "Scanned 3 objects" in result.output, result.output
    assert "2 named by 1 locks and 1 run-cache entries in 1 projects" in result.output
    assert "1 by 1 workspace links" in result.output, result.output
    assert "Removed 0 objects" in result.output, result.output


# =============================================================================
# Concurrency
# =============================================================================


def test_gc_refuses_while_another_collection_holds_the_cache(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """One collection at a time, so two never plan against each other's deletions."""
    dead = _helper_publish(workspace, "dead")
    fd = cache.open_cache_lock(workspace["cache_dir"] / naming.GC_LOCK)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        result = _helper_run(runner, "--yes", "--grace-hours", "0")
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert result.exit_code != 0, result.output
    assert "another pivot gc holds" in result.output, result.output
    assert _helper_keys(workspace) == {dead}


def _helper_refuse_flock(_fd: int, _operation: int) -> None:
    """What flock() does on Lustre without `flock` and on NFS with no lock manager."""
    raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))


def test_gc_refuses_where_the_filesystem_refuses_flock(
    workspace: Workspace, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where flock is refused, gc refuses outright — even with a grace period — because the
    naming lock cannot protect writers from a concurrent collection."""
    dead = _helper_publish(workspace, "dead")
    monkeypatch.setattr(fcntl, "flock", _helper_refuse_flock)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    assert "this filesystem refuses flock()" in result.output, result.output
    assert "Nothing was removed." in result.output, result.output
    assert _helper_keys(workspace) == {dead}, "a refusal removes nothing"


def test_gc_refuses_flock_even_with_a_grace_period(
    workspace: Workspace, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A grace period does not rescue a collection where flock is refused: the naming lock is
    what makes deletion safe, and the grace is only extra protection."""
    dead = _helper_publish(workspace, "dead")
    monkeypatch.setattr(fcntl, "flock", _helper_refuse_flock)

    result = _helper_run(runner, "--yes", "--grace-hours", "24")

    assert result.exit_code != 0, result.output
    assert "this filesystem refuses flock()" in result.output, result.output
    assert _helper_keys(workspace) == {dead}, "a refusal removes nothing"


def test_gc_waits_for_a_prefix_a_publisher_holds(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """The prefix lock a staging publisher holds keeps the collection out of that prefix."""
    dead = _helper_publish(workspace, "dead")
    dead_path = cache.get_cache_path(workspace["object_root"], dead)
    fd = cache.open_cache_lock(dead_path.parent / cache.PREFIX_LOCK)
    fcntl.flock(fd, fcntl.LOCK_EX)
    outcome = list[int]()

    def _collect() -> None:
        outcome.append(_helper_run(runner, "--yes", "--grace-hours", "0").exit_code)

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
    workspace: Workspace, runner: click.testing.CliRunner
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

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "Pruned 2 runs beyond the retention of 1" in result.output, result.output
    with state.StateDB(workspace["state_dir"]) as db:
        assert len(db.list_runs()) == 1, result.output


# Three runs two seconds apart, as `generate_run_id` names them; a prune to 2 drops the first
_AGED_RUNS = ("20260101_000001_00000001", "20260101_000003_00000003", "20260101_000005_00000005")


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
    workspace: Workspace,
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
    row_only = _helper_publish(workspace, "named only by a committed row")
    with state.StateDB(workspace["state_dir"]) as db:
        for run_id in runs:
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
    _helper_write_run_cache_row(workspace, types.FileHash(hash=row_only), row_run_id)

    planned = _helper_json(runner, "--dry-run", "--grace-hours", "0")
    done = _helper_json(runner, "--yes", "--grace-hours", "0")

    assert (planned["kept"], planned["removed"]) == (done["kept"], done["removed"])
    assert (row_only in _helper_keys(workspace)) is kept
    with state.StateDB(workspace["state_dir"], readonly=True) as db:
        assert (len(db.list_run_cache_rows()) == 1) is kept, "the prune and the plan disagree"


# =============================================================================
# The naming-lock protocol: gc holds naming.lock exclusive while it deletes,
# so no writer can name a cache object during the deletion pass.
# The re-read guard (round 2) is withdrawn; the naming lock replaces it.
# =============================================================================


def test_gc_creates_naming_lock_files(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A collection creates naming.lock and naming.turnstile in the cache."""
    _helper_publish(workspace, "dead")

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert (workspace["cache_dir"] / naming.NAMING_LOCK).exists(), "naming.lock not created"
    assert (workspace["cache_dir"] / naming.NAMING_TURNSTILE).exists(), "turnstile not created"


def test_gc_keeps_a_republished_object_hardlinked_after_the_plan(
    workspace: Workspace, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hardlink-mode control that already passed: a hardlink checkout made between the plan
    and the delete shares the object's inode, so the per-object re-check keeps it by nlink even
    with no record and no grace. A mutant that drops the execute-time re-check fails here."""
    key = _helper_publish(workspace, "hardlinked after the plan")
    path = cache.get_cache_path(workspace["object_root"], key)
    time.sleep(1.1)
    real_execute = gc.execute_plan

    def hardlink_then_execute(plan: gc.Plan, **kwargs: object) -> gc.ObjectCount:
        os.link(path, workspace["root"] / "data_hardlink")
        return real_execute(plan, **kwargs)  # pyright: ignore[reportArgumentType] - the same call

    monkeypatch.setattr(gc, "execute_plan", hardlink_then_execute)

    result = _helper_run(runner, "--yes", "--grace-hours", str(1.0 / 3600.0))

    assert result.exit_code == 0, result.output
    assert key in _helper_keys(workspace), "a hardlinked object was removed"


# =============================================================================
# BLK-2: a symlinked directory inside the project must be walked
# =============================================================================


def test_gc_keeps_an_object_a_pvt_under_a_symlinked_directory_names(
    workspace: Workspace, runner: click.testing.CliRunner
) -> None:
    """A project whose data directory is a symlink to another directory inside the project: the
    .pvt beneath it is read (the walk reaches the target directly and follows the link without
    looping), and the object it names is kept."""
    tracked = _helper_publish(workspace, "under-symlink")
    real_dir = workspace["root"] / "data_real"
    real_dir.mkdir()
    track.write_pvt_file(
        real_dir / "tracked.txt.pvt",
        track.PvtData(path="tracked.txt", hash=tracked, size=len("under-symlink")),
    )
    link_dir = workspace["root"] / "data"
    link_dir.symlink_to(real_dir)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert tracked in _helper_keys(workspace), (
        "an object named by a .pvt under a symlinked directory was removed"
    )


def test_gc_keeps_every_object_when_a_symlinked_directory_leaves_the_project(
    workspace: Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """The review's BLK-2 repro: `data -> /mnt/big`, with the project's only record of an object
    beneath it. The collection does not follow a link out of the project, so it cannot read that
    record, and it keeps every object and removes nothing, naming the link. A mutant that stops
    detecting the outward link collects the object the hidden record names."""
    tracked = _helper_publish(workspace, "behind an outward link")
    dead = _helper_publish(workspace, "named by nothing")
    outside = tmp_path_factory.mktemp("outside-the-project")
    track.write_pvt_file(
        outside / "tracked.txt.pvt",
        track.PvtData(path="tracked.txt", hash=tracked, size=len("behind an outward link")),
    )
    (workspace["root"] / "data").symlink_to(outside)

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "symlinked directories that leave the project" in result.output, result.output
    assert str(workspace["root"] / "data") in result.output, result.output
    assert _helper_keys(workspace) >= {tracked, dead}, "a collection removed an object"


def test_gc_keeps_every_object_when_a_symlink_cannot_be_classified(
    workspace: Workspace, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#519 can leave a checkout link unclassified; that cannot license a delete."""
    tracked = _helper_publish(workspace, "behind an unreadable checkout link")
    dead = _helper_publish(workspace, "named by nothing")
    link = workspace["root"] / "possibly-cache-link"
    link.symlink_to(cache.get_cache_path(workspace["object_root"], tracked))

    def unreadable(_path: pathlib.Path, _root: pathlib.Path) -> str | None:
        raise exceptions.UnreadableLinkError(str(link), "Input/output error")

    monkeypatch.setattr(cache, "get_symlink_cache_key", unreadable)
    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert "classify a symlink as a cache object" in result.output, result.output
    assert _helper_keys(workspace) >= {tracked, dead}, "a collection removed an unknown link"


# =============================================================================
# BLK-3: a registered peer of an internal cache must be read
# =============================================================================


def test_gc_keeps_an_object_a_registered_peer_of_an_internal_cache_names(
    workspace: Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """A cache inside the project root can have a registered peer (another project pointing its
    PIVOT_CACHE_DIR at this one's internal cache). The collection must read the register and keep
    every object the peer's locks name."""
    mine = _helper_publish(workspace, "mine")
    theirs = _helper_publish(workspace, "theirs")
    _helper_write_lock(workspace, outs={None: types.FileHash(hash=mine)})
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

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert theirs in _helper_keys(workspace), (
        "an object named by a registered peer of an internal cache was removed"
    )


# =============================================================================
# --projects with a project that keeps its state outside .pivot (core.state_dir)
# =============================================================================


def test_gc_reads_a_named_project_from_its_configured_state_dir(
    workspace: Workspace,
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
    named = _helper_publish(workspace, "named only by a lock in a custom state directory")
    lock.StageLock("other/stage", state_dir / "stages").write(
        types.LockData(
            code_manifest={"self:test": "abc123"},
            params={},
            dep_hashes={},
            output_hashes={types.ArtifactIdentity("other/stage", None): types.FileHash(hash=named)},
        )
    )

    result = _helper_run(runner, "--yes", "--grace-hours", "0", "--projects", str(other))

    assert result.exit_code == 0, result.output
    assert named in _helper_keys(workspace), "an object the named project's lock names was removed"
    entry_path = naming.project_register_path(workspace["cache_dir"], other.resolve(), state_dir)
    assert entry_path is not None
    entry = json.loads(entry_path.read_text())
    recorded = type(state_dir)(entry["state_dir"]).resolve()
    assert recorded == state_dir.resolve(), entry


def test_gc_refuses_a_named_project_whose_configured_state_dir_is_missing(
    workspace: Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A named project whose configured state directory cannot be read names records pivot
    cannot see, so the collection refuses and removes nothing."""
    base = tmp_path_factory.mktemp("missing-state")
    other = base / "other"
    (other / ".pivot").mkdir(parents=True)
    (other / ".pivot" / "config.yaml").write_text("core:\n  state_dir: ../not-there\n")
    dead = _helper_publish(workspace, "would be removed if the refusal were skipped")

    result = _helper_run(runner, "--yes", "--grace-hours", "0", "--projects", str(other))

    assert result.exit_code != 0, result.output
    assert "state directory" in result.output, result.output
    assert dead in _helper_keys(workspace), "a refused collection removed an object"


def test_gc_dry_run_refuses_a_named_project_whose_configured_state_dir_is_missing(
    workspace: Workspace,
    runner: click.testing.CliRunner,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A dry run reports what the real run does. The real run refuses a named project whose
    state directory is missing, so the dry run refuses too instead of printing a removal plan."""
    base = tmp_path_factory.mktemp("missing-state-dry")
    other = base / "other"
    (other / ".pivot").mkdir(parents=True)
    (other / ".pivot" / "config.yaml").write_text("core:\n  state_dir: ../not-there\n")
    _helper_publish(workspace, "a dry run must not plan to remove this")

    result = _helper_run(runner, "--dry-run", "--projects", str(other))

    assert result.exit_code != 0, result.output
    assert "state directory" in result.output, result.output
    assert "Would remove" not in result.output, result.output


# =============================================================================
# A runtime that follows a link to a directory under O_DIRECTORY | O_NOFOLLOW
# =============================================================================


@pytest.mark.parametrize("replaced", ["after-listing", "while-opened"])
def test_gc_removes_nothing_through_a_prefix_link_the_runtime_follows_under_nofollow(
    workspace: Workspace,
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

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

    assert foreign_object.exists(), "gc removed another store's object through a prefix link"
    assert result.exit_code == 0, result.output
    assert "Removed 0 objects" in result.output, result.output


def test_gc_removes_nothing_through_a_tree_directory_replaced_by_a_link_during_removal(
    workspace: Workspace, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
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

    result = _helper_run(runner, "--yes", "--grace-hours", "0")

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
