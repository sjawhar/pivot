"""`pivot gc` over whole-directory cache trees published symlink first, each member a hard link
of its cache object or a private copy (pivot 0.12.8's form, and the fallback).

These tests require that a link held by a tree the collection would remove keeps no object (a
tree it keeps counts as outside); that each inode's bytes count once; that an object whose
change time or link count moved between the plan and the removal stays; and that a workspace
symlink to a tree keeps the tree, its listing and each member object the listing names, or
refuses the collection when it cannot read that listing.

Every cache is built as production builds it (``gc_project.publish_tree`` saves a directory
symlink first, ``gc_project.publish`` copies one file object in), and every collection runs
`pivot gc` through the CLI. A test that acts between the plan and the removal wraps
``gc.execute_plan`` and runs with no grace, since a link restarts an object's grace. An expected
byte count is read with ``os.lstat`` from the distinct inodes under ``files/`` and ``trees/``.
"""

from __future__ import annotations

import errno
import os
import pathlib
import stat
import time
from typing import TYPE_CHECKING

import pytest

from pivot import project, types
from pivot.storage import cache, gc, listing, naming
from tests import helpers, xxh64_forge
from tests.cli import gc_project

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    import click.testing

# Two directory outputs that share one file, so two trees hold one object as a member
_FIRST = {"shared.txt": "in both trees", "one.txt": "in the first tree only"}
_SECOND = {"shared.txt": "in both trees", "two.txt": "in the second tree only"}

_NO_REASON = gc.KeptBy(unfollowed=0, locks=0, run_cache=0, links=0, grace=0, hardlinked=0)

# The grace of the g9 runs, two seconds, and a wait longer than it
_GRACE_HOURS = str(2 / 3600)
_PAST_GRACE_SECONDS = 2.5


@pytest.fixture
def workspace(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> gc_project.Workspace:
    """A project whose cache lives inside it, so no register is needed."""
    return gc_project.internal_workspace(tmp_path, monkeypatch)


def _helper_add_inode(sizes: dict[tuple[int, int], int], path: pathlib.Path) -> None:
    """Record the size of ``path``'s inode, read with ``os.lstat``, when it is a regular file."""
    found = os.lstat(path)
    if stat.S_ISREG(found.st_mode):
        sizes[(found.st_dev, found.st_ino)] = found.st_size


def _helper_inode_bytes(space: gc_project.Workspace) -> int:
    """The bytes of each distinct inode a collection of ``space``'s cache lists, each counted
    once: every object under ``files/`` and every file of every tree under ``trees/``."""
    sizes = dict[tuple[int, int], int]()
    for key in gc_project.keys(space):
        _helper_add_inode(sizes, cache.get_cache_path(space["object_root"], key))
    for key in gc_project.trees(space):
        for directory, _dirs, files in os.walk(cache.tree_path(space["object_root"], key)):
            for name in files:
                _helper_add_inode(sizes, pathlib.Path(directory, name))
    return sum(sizes.values())


def _helper_rewrite(path: pathlib.Path, data: bytes) -> None:
    """Put ``data`` in the read-only cache object ``path`` in place, and give it its mode back."""
    mode = stat.S_IMODE(os.lstat(path).st_mode)
    path.chmod(mode | stat.S_IWUSR)
    path.write_bytes(data)
    path.chmod(mode)


# =============================================================================
# A link held by a tree the collection would remove keeps no object
# =============================================================================


def test_g1_one_run_removes_a_dead_symlink_outputs_objects_listing_and_tree(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A directory output no record names, published symlink first, its grace passed: the one
    link of each member object outside ``files/`` is its tree member, so the summary counts none
    as still hardlinked elsewhere, and one run removes the member objects, the listing and the
    tree, counting each inode's bytes once."""
    gc_project.publish_tree(workspace, "dead-output")
    total = _helper_inode_bytes(workspace)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == set(), result.output
    assert gc_project.trees(workspace) == set(), result.output
    assert "0 still hardlinked elsewhere" in result.output, result.output
    assert f"Scanned 4 objects ({gc.format_bytes(total)})" in result.output, result.output
    assert f"Removed 4 objects ({gc.format_bytes(total)})" in result.output, result.output


def test_g2_a_member_object_a_workspace_file_hardlinks_is_kept_unless_remove_linked(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A dead tree's member object that a workspace file also hard-links has a link outside the
    cache besides its tree member: a run keeps it, and only it, as still hardlinked elsewhere;
    ``--remove-linked`` removes it, and its disclosure counts that object alone."""
    tree = gc_project.publish_tree(workspace, "dead-output")
    held = tree["listing"]["files"][0]["hash"]
    os.link(cache.get_cache_path(workspace["object_root"], held), workspace["root"] / "held.txt")

    planned = gc_project.run(runner, "--dry-run", "--grace-hours", "0", "--remove-linked")

    assert planned.exit_code == 0, planned.output
    assert "--remove-linked: 1 of the 4 objects to remove" in planned.output, planned.output

    kept = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert kept.exit_code == 0, kept.output
    assert "1 still hardlinked elsewhere" in kept.output, kept.output
    assert gc_project.keys(workspace) == {held}, kept.output
    assert gc_project.trees(workspace) == set(), kept.output

    removed = gc_project.run(runner, "--yes", "--grace-hours", "0", "--remove-linked")

    assert removed.exit_code == 0, removed.output
    assert "--remove-linked: 1 of the 1 objects to remove" in removed.output, removed.output
    assert gc_project.keys(workspace) == set(), removed.output


def test_g3_a_named_tree_keeps_its_member_objects(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree a lock names stays, with its listing and its member objects, each kept by the
    lock."""
    tree = gc_project.publish_tree(workspace, "named-output")
    gc_project.publish(workspace, "unnamed")
    gc_project.write_lock(
        workspace, outs={None: tree["record"]}, hashed_dirs={tree["record"]["hash"]: tree}
    )

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == {tree["record"]["hash"], *gc_project.members(tree)}, (
        document
    )
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, document
    assert document["kept"]["by"] == {**_NO_REASON, "locks": 4}, document
    assert document["removed"]["objects"] == 1, document


def _helper_link_from_the_workspace(
    space: gc_project.Workspace, cache_object: pathlib.Path, member: pathlib.Path
) -> None:
    """A workspace file made a hard link of ``cache_object``."""
    os.link(cache_object, space["root"] / "linked-after-the-plan")


def _helper_remove_the_tree_member(
    space: gc_project.Workspace, cache_object: pathlib.Path, member: pathlib.Path
) -> None:
    """The dead tree's member ``member``, the link of ``cache_object`` it holds, removed."""
    with helpers.writable_directory(member.parent):
        member.unlink()


@pytest.mark.parametrize(
    "flags",
    [pytest.param((), id="default"), pytest.param(("--remove-linked",), id="remove_linked")],
)
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_helper_link_from_the_workspace, id="added"),
        pytest.param(_helper_remove_the_tree_member, id="removed"),
    ],
)
def test_g4_a_link_added_or_removed_after_the_plan_keeps_the_object(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[gc_project.Workspace, pathlib.Path, pathlib.Path], None],
    flags: tuple[str, ...],
) -> None:
    """A link to a dead tree's member object added (a workspace hard link) or removed (the tree
    member that links it) between the plan and the removal changes the object's change time and
    link count: the cache is no longer the one the plan read, so the object stays, with
    ``--remove-linked`` too. The grace is 0, so no grace keeps it."""
    tree = gc_project.publish_tree(workspace, "dead-output")
    entry = tree["listing"]["files"][0]
    cache_object = cache.get_cache_path(workspace["object_root"], entry["hash"])
    member = cache.tree_path(workspace["object_root"], tree["record"]["hash"]) / entry["relpath"]
    real_execute = gc.execute_plan

    def change_then_execute(plan: gc.Plan, **kwargs: object) -> gc.ObjectCount:
        change(workspace, cache_object, member)
        return real_execute(plan, **kwargs)  # pyright: ignore[reportArgumentType] - the same call

    monkeypatch.setattr(gc, "execute_plan", change_then_execute)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0", *flags)

    assert result.exit_code == 0, result.output
    assert entry["hash"] in gc_project.keys(workspace), "an object whose links changed went"


# =============================================================================
# Each inode's bytes count once
# =============================================================================


def test_g5_scanned_bytes_count_each_inode_once(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A cache holding a tree published symlink first, a tree of private copies and their
    listings: the bytes a collection scans are those of each distinct inode under ``files/`` and
    ``trees/``, so a member that is a link of its object counts once."""
    gc_project.publish_tree(workspace, "linked-output")
    copied = gc_project.publish_tree(workspace, "copied-output")
    helpers.copy_tree_members(
        cache.tree_path(workspace["object_root"], copied["record"]["hash"]), copied
    )
    total = _helper_inode_bytes(workspace)

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert document["scanned"] == gc.ObjectCount(objects=8, bytes=total), document


def test_g6_a_copied_tree_is_counted_and_collected_as_before(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A dead tree of private copies (pivot 0.12.8's form): its members' bytes count with the
    tree, beside its member objects' own, and one run removes the tree, its member objects and
    its listing."""
    copied = gc_project.publish_tree(workspace, "copied-output")
    helpers.copy_tree_members(
        cache.tree_path(workspace["object_root"], copied["record"]["hash"]), copied
    )
    total = _helper_inode_bytes(workspace)

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == set(), document
    assert gc_project.trees(workspace) == set(), document
    assert document["scanned"] == gc.ObjectCount(objects=4, bytes=total), document
    assert document["removed"] == document["scanned"], document


def test_pg7_one_run_removes_objects_before_trees_whatever_their_paths(
    tmp_path: pathlib.Path, runner: click.testing.CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache's ``files/`` is a link into a store under another root, and a dead tree is
    under the configured root's own ``trees/``, whose path sorts before the store's ``files/``.
    A tree removed before its member objects would change them under the removal; one run
    removes the objects, then the tree."""
    root = tmp_path / "project"
    cache_dir = root / ".pivot" / "cache"
    cache_dir.mkdir(parents=True)
    store = tmp_path / "store" / naming.OBJECTS_DIR
    store.mkdir(parents=True)
    (cache_dir / naming.OBJECTS_DIR).symlink_to(store, target_is_directory=True)
    space = gc_project.workspace(root, cache_dir)
    monkeypatch.chdir(root)
    monkeypatch.setattr(project, "_project_root_cache", None)
    tree = gc_project.publish_tree(space, "own-root-output")
    assert gc_project.trees(space) == {tree["record"]["hash"]}, "the tree is under the own root"
    assert os.path.realpath(
        cache.tree_path(space["object_root"], tree["record"]["hash"])
    ) < os.path.realpath(store)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(space) == set(), result.output
    assert gc_project.trees(space) == set(), result.output


def test_pg8_an_object_two_dead_trees_link_goes_in_one_run_and_counts_once(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """One object two dead trees hold as a member: their links keep nothing, so one run removes
    it and both trees, and its size counts once in what the run scans and in what it removes."""
    gc_project.publish_tree(workspace, "first", _FIRST)
    gc_project.publish_tree(workspace, "second", _SECOND)
    total = _helper_inode_bytes(workspace)

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == set(), document
    assert gc_project.trees(workspace) == set(), document
    assert document["scanned"] == gc.ObjectCount(objects=7, bytes=total), document
    assert document["removed"] == document["scanned"], document


def test_pg9_a_member_whose_object_is_gone_counts_once(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """Two dead trees share a member whose object was then removed by hand, so only the two
    trees hold its inode: its size counts once in what the run scans and in what it removes."""
    first = gc_project.publish_tree(workspace, "first", _FIRST)
    gc_project.publish_tree(workspace, "second", _SECOND)
    shared = {entry["relpath"]: entry["hash"] for entry in first["listing"]["files"]}["shared.txt"]
    cache.get_cache_path(workspace["object_root"], shared).unlink()
    total = _helper_inode_bytes(workspace)

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == set(), document
    assert gc_project.trees(workspace) == set(), document
    assert document["scanned"] == gc.ObjectCount(objects=6, bytes=total), document
    assert document["removed"] == document["scanned"], document


# =============================================================================
# The decision of an object a tree links
# =============================================================================


def test_pg10_a_link_into_a_tree_restarts_the_objects_grace(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """An object published, then 5.5 seconds later linked as the member of a new tree, is kept
    by a 5-second grace: the link restarted its change time, which is otherwise past the
    grace."""
    content = "published first, linked into a tree later"
    key = gc_project.publish(workspace, content)
    time.sleep(5.5)
    gc_project.publish_tree(workspace, "late-output", {"member.txt": content})

    result = gc_project.run(runner, "--yes", "--grace-hours", str(5 / 3600))

    assert result.exit_code == 0, result.output
    assert key in gc_project.keys(workspace), result.output
    assert "3 by the " in result.output, result.output


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a directory at mode 0o000")
def test_pg11_a_tree_the_walk_cannot_read_keeps_its_members_objects(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A dead tree with a subdirectory the walk cannot read (mode 0o000): the link of the member
    there counts as one outside the cache, so its object stays as still hardlinked elsewhere,
    while the plan dooms the tree, its listing and the member object the walk read."""
    tree = gc_project.publish_tree(
        workspace,
        "unreadable-output",
        {"top.txt": "read by the walk", "sub/inner.txt": "under a directory the walk cannot read"},
    )
    by_relpath = {entry["relpath"]: entry["hash"] for entry in tree["listing"]["files"]}
    (cache.tree_path(workspace["object_root"], tree["record"]["hash"]) / "sub").chmod(0o000)

    planned = gc_project.run_json(runner, "--dry-run", "--grace-hours", "0")
    collected = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert planned["kept"]["by"] == {**_NO_REASON, "hardlinked": 1}, planned
    assert planned["removed"]["objects"] == 3, planned
    assert collected.exit_code == 0, collected.output
    assert gc_project.keys(workspace) == {by_relpath["sub/inner.txt"]}, collected.output


def test_pg12_a_tree_under_another_root_keeps_its_objects(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner, tmp_path: pathlib.Path
) -> None:
    """Another cache root whose ``files/`` links this cache's object store published a tree
    under its own ``trees/``, which this collection does not walk: that tree's links count as
    links outside the cache, so each member object stays as still hardlinked elsewhere."""
    other_cache = tmp_path / "other-root"
    other_cache.mkdir()
    (other_cache / naming.OBJECTS_DIR).symlink_to(
        workspace["object_root"], target_is_directory=True
    )
    other = gc_project.workspace(tmp_path / "other-project", other_cache)
    tree = gc_project.publish_tree(other, "other-roots-output")
    assert gc_project.trees(workspace) == set(), "the tree is under the other root"
    assert gc_project.trees(other) == {tree["record"]["hash"]}, "the tree is under the other root"

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == gc_project.members(tree), result.output
    assert "2 still hardlinked elsewhere" in result.output, result.output
    assert gc_project.trees(other) == {tree["record"]["hash"]}, result.output


def test_pg15_a_link_made_between_an_objects_stat_and_the_tree_pass_keeps_the_object(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead tree gains a second member linking a doomed object after the plan read the
    object's link count and before it walks the tree, so the tree links counted reach that link
    count (no link left outside, which counts as one): the plan dooms the object, the removal
    keeps it because its link count changed, its size counts once in what the run scans, and a
    second run removes it."""
    tree = gc_project.publish_tree(workspace, "dead-output")
    entry = tree["listing"]["files"][0]
    cache_object = cache.get_cache_path(workspace["object_root"], entry["hash"])
    tree_dir = cache.tree_path(workspace["object_root"], tree["record"]["hash"])
    total = _helper_inode_bytes(workspace)
    walk = gc._walk_tree
    linked = list[pathlib.Path]()

    def link_then_walk(prefix_fd: int, name: str) -> Generator[os.stat_result]:
        if not linked:
            with helpers.writable_directory(tree_dir):
                os.link(cache_object, tree_dir / "late.txt")
            linked.append(tree_dir / "late.txt")
        return walk(prefix_fd, name)

    monkeypatch.setattr(gc, "_walk_tree", link_then_walk)

    first = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert linked, "the test never linked the object into the tree"
    assert first["kept"]["by"] == _NO_REASON, first
    assert entry["hash"] in gc_project.keys(workspace), first
    assert first["scanned"] == gc.ObjectCount(objects=4, bytes=total), first

    second = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == set(), second
    assert gc_project.trees(workspace) == set(), second


def test_pg20_a_tree_member_removed_while_the_plan_walks_its_tree_keeps_an_object_linked_outside(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead tree's member object that a workspace file also hard-links loses that member
    right after the plan's walk of the tree counted it. The object was stat'd before any tree
    was walked, so a member removed during the walk only lowers the links the plan subtracts
    from a link count that still holds it: the workspace file's link is left, and the object
    stays as still hardlinked elsewhere. A plan that walked trees before it stat'd objects would
    subtract a link the object no longer has and remove an object a workspace file holds."""
    tree = gc_project.publish_tree(workspace, "dead-output")
    entry = tree["listing"]["files"][0]
    cache_object = cache.get_cache_path(workspace["object_root"], entry["hash"])
    held = workspace["root"] / "held.txt"
    os.link(cache_object, held)
    tree_dir = cache.tree_path(workspace["object_root"], tree["record"]["hash"])
    member = tree_dir / entry["relpath"]
    walk = gc._walk_tree
    removed = list[pathlib.Path]()

    def walk_then_remove(prefix_fd: int, name: str) -> Generator[os.stat_result]:
        yield from walk(prefix_fd, name)
        if name == tree_dir.name:
            with helpers.writable_directory(member.parent):
                member.unlink()
            removed.append(member)

    monkeypatch.setattr(gc, "_walk_tree", walk_then_remove)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert removed == [member], "the test never removed the tree member"
    assert result.exit_code == 0, result.output
    assert entry["hash"] in gc_project.keys(workspace), result.output
    assert os.path.samestat(os.lstat(held), os.lstat(cache_object)), "the object was replaced"
    assert "1 still hardlinked elsewhere" in result.output, result.output


def _helper_tree_kept_by_grace(space: gc_project.Workspace) -> listing.HashedDirectory:
    """Publish a dead tree, wait until it, its listing and its member objects are past
    ``_GRACE_HOURS``, then chmod the tree's root to its own mode, and return what the publish
    returned. The chmod changes nothing but the root's change time, as a repair, which writes in
    the root, does: the grace keeps the tree while its member objects' change times are past it."""
    tree = gc_project.publish_tree(space, "dead-output")
    tree_dir = cache.tree_path(space["object_root"], tree["record"]["hash"])
    time.sleep(_PAST_GRACE_SECONDS)
    os.chmod(tree_dir, stat.S_IMODE(os.lstat(tree_dir).st_mode))
    return tree


def test_g9a_a_tree_the_grace_keeps_keeps_its_member_objects(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A dead tree whose root changed within the grace while its member objects' change times
    passed it, as a repair, which writes in the root, leaves it: the grace keeps the tree, so
    its members' links count as links outside the cache, and each member object stays, still
    the inode of its member. Removing them would leave the kept tree the only holder of each
    member's inode."""
    tree = _helper_tree_kept_by_grace(workspace)
    tree_dir = cache.tree_path(workspace["object_root"], tree["record"]["hash"])

    result = gc_project.run(runner, "--yes", "--grace-hours", _GRACE_HOURS)

    assert result.exit_code == 0, result.output
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, result.output
    assert "1 by the " in result.output, result.output
    assert "2 still hardlinked elsewhere" in result.output, result.output
    assert gc_project.keys(workspace) == gc_project.members(tree), result.output
    for entry in tree["listing"]["files"]:
        cache_object = cache.get_cache_path(workspace["object_root"], entry["hash"])
        member = tree_dir / entry["relpath"]
        assert os.path.samestat(os.lstat(cache_object), os.lstat(member)), member


def test_g9b_remove_linked_removes_the_member_objects_of_a_tree_the_grace_keeps(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A dead tree whose root changed within the grace while its member objects' change times
    passed it: ``--remove-linked`` removes each member object, disclosing them as linked in a
    tree this run keeps, and the grace keeps the tree."""
    tree = _helper_tree_kept_by_grace(workspace)

    result = gc_project.run(runner, "--yes", "--grace-hours", _GRACE_HOURS, "--remove-linked")

    assert result.exit_code == 0, result.output
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, result.output
    assert gc_project.keys(workspace) == set(), result.output
    assert "--remove-linked: 2 of the 3 objects to remove" in result.output, result.output
    assert "in a tree this run keeps" in result.output, result.output


def test_g9c_a_run_after_the_trees_grace_removes_the_tree_and_its_member_objects(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A dead tree whose root changed within the grace while its member objects' change times
    passed it: a first run keeps the tree and each member object, still hardlinked elsewhere,
    and removes the tree's listing, whose grace passed too; a run once the tree's root is past
    the same grace removes the tree and each member object."""
    tree = _helper_tree_kept_by_grace(workspace)

    first = gc_project.run(runner, "--yes", "--grace-hours", _GRACE_HOURS)

    assert first.exit_code == 0, first.output
    assert "2 still hardlinked elsewhere" in first.output, first.output
    assert gc_project.keys(workspace) == gc_project.members(tree), first.output

    time.sleep(_PAST_GRACE_SECONDS)
    second = gc_project.run(runner, "--yes", "--grace-hours", _GRACE_HOURS)

    assert second.exit_code == 0, second.output
    assert gc_project.keys(workspace) == set(), second.output
    assert gc_project.trees(workspace) == set(), second.output


# =============================================================================
# A workspace symlink to a tree keeps the tree, its listing and its member objects
# =============================================================================


def _helper_as_published(tree: pathlib.Path, hashed: listing.HashedDirectory) -> None:
    """Leave ``tree`` as its commit published it."""


@pytest.mark.parametrize(
    "form",
    [
        pytest.param(_helper_as_published, id="linked"),
        pytest.param(helpers.copy_tree_members, id="copied"),
    ],
)
def test_g7_a_tree_only_a_workspace_symlink_names_keeps_its_member_objects(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    form: Callable[[pathlib.Path, listing.HashedDirectory], None],
) -> None:
    """A tree that only a workspace symlink names (a killed run's backup, an output `pivot get
    --rev` left), as published or made of private copies, its grace passed, whose member
    objects nothing else names: the tree, its listing and each member object the listing names
    stay, kept by the link."""
    tree = gc_project.publish_tree(workspace, "linked-output")
    form(cache.tree_path(workspace["object_root"], tree["record"]["hash"]), tree)
    gc_project.publish(workspace, "unnamed")
    out = gc_project.link_tree(workspace, tree)

    document = gc_project.run_json(runner, "--yes", "--grace-hours", "0")

    assert gc_project.keys(workspace) == {tree["record"]["hash"], *gc_project.members(tree)}, (
        document
    )
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, document
    assert document["kept"]["by"] == {**_NO_REASON, "links": 4}, document
    assert out.resolve().is_dir(), "the checked-out directory must not dangle"


def test_g8_a_linked_tree_whose_listing_is_gone_refuses_the_collection(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree that only a workspace symlink names, whose listing is neither in the cache nor
    committed beside a record: its members are unknown, so the run refuses, naming the link and
    saying to remove it or restore the listing, and removes nothing."""
    tree = gc_project.publish_tree(workspace, "linked-output")
    gc_project.publish(workspace, "unnamed")
    out = gc_project.link_tree(workspace, tree)
    cache.get_cache_path(workspace["object_root"], tree["record"]["hash"]).unlink()
    before = (gc_project.keys(workspace), gc_project.trees(workspace))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(out) in flat, result.output
    assert " ".join(gc.REMEDY_TREE_LINK.split()) in flat, result.output
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file at mode 0o000")
def test_pg16_a_linked_tree_whose_listing_cannot_be_read_refuses_the_collection(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree that only a workspace symlink names, whose listing object cannot be read (mode
    0o000): the run refuses, naming the project, the link, the listing object and the error and
    saying to remove the link or make the listing readable (give access back to the path named,
    or restore the listing), and removes nothing."""
    tree = gc_project.publish_tree(workspace, "linked-output")
    gc_project.publish(workspace, "unnamed")
    out = gc_project.link_tree(workspace, tree)
    unreadable = cache.get_cache_path(workspace["object_root"], tree["record"]["hash"])
    unreadable.chmod(0o000)
    before = (gc_project.keys(workspace), gc_project.trees(workspace))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert f"{workspace['root']} (host " in flat, result.output
    assert os.strerror(errno.EACCES) in flat, result.output
    assert str(out) in flat, result.output
    assert str(unreadable) in flat, result.output
    assert " ".join(gc.REMEDY_TREE_LINK.split()) in flat, result.output
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


def _helper_another_listing(hashed: listing.HashedDirectory) -> bytes:
    """The bytes of a listing of ``hashed``'s first member alone: a listing, of another key."""
    return listing.encode(listing.DirListing(files=hashed["listing"]["files"][:1], empty_dirs=[]))


def _helper_not_a_listing(value: str) -> bytes:
    """Bytes no listing decodes from: one line of four words, the last ``value``."""
    return f"not a listing {value}\n".encode()


def _helper_forged_bytes_of_its_key(hashed: listing.HashedDirectory) -> bytes:
    """``_helper_not_a_listing`` bytes that hash to ``hashed``'s key (``xxh64_forge``)."""
    return _helper_not_a_listing(
        xxh64_forge.forge_value(_helper_not_a_listing, hashed["record"]["hash"])
    )


@pytest.mark.parametrize(
    ("corrupt", "remedy"),
    [
        pytest.param(_helper_another_listing, gc.REMEDY_TREE_LINK, id="wrong_hash"),
        pytest.param(
            _helper_forged_bytes_of_its_key, gc.REMEDY_TREE_LINK_MISMATCH, id="undecodable"
        ),
    ],
)
def test_pg17_a_linked_tree_whose_listing_is_corrupt_refuses_the_collection(
    workspace: gc_project.Workspace,
    runner: click.testing.CliRunner,
    corrupt: Callable[[listing.HashedDirectory], bytes],
    remedy: str,
) -> None:
    """A tree that only a workspace symlink names, whose listing object holds bytes that do not
    hash to its key, or that hash to it and decode as no listing: the run refuses, naming the
    link, and removes nothing. For bytes of another key it says to remove the link or restore
    the listing; for bytes of the tree's key, which can be a newer pivot's listing, it says to
    collect with that pivot or remove the link, and never to remove the listing."""
    tree = gc_project.publish_tree(workspace, "linked-output")
    gc_project.publish(workspace, "unnamed")
    out = gc_project.link_tree(workspace, tree)
    _helper_rewrite(
        cache.get_cache_path(workspace["object_root"], tree["record"]["hash"]), corrupt(tree)
    )
    before = (gc_project.keys(workspace), gc_project.trees(workspace))

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code != 0, result.output
    flat = " ".join(result.output.split())
    assert str(out) in flat, result.output
    assert flat.endswith(f"{' '.join(remedy.split())} Nothing was removed."), result.output
    assert (gc_project.keys(workspace), gc_project.trees(workspace)) == before, "a refusal removed"


def test_pg18_an_empty_linked_tree_keeps_its_listing(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """The tree of an empty output, which only a workspace symlink names: the tree and its
    listing stay, with no member to keep."""
    tree = gc_project.publish_tree(workspace, "empty-output", {})
    gc_project.publish(workspace, "unnamed")
    gc_project.link_tree(workspace, tree)

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == {tree["record"]["hash"]}, result.output
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, result.output


def test_pg19_a_linked_tree_reads_a_committed_listing_when_the_cache_lost_it(
    workspace: gc_project.Workspace, runner: click.testing.CliRunner
) -> None:
    """A tree that only a workspace symlink names, whose listing object the cache lost, and
    whose listing is committed in the project's stages directory where a stage's lock writes
    it: the collection reads the members from that file and keeps each member object."""
    tree = gc_project.publish_tree(workspace, "linked-output")
    gc_project.publish(workspace, "unnamed")
    gc_project.link_tree(workspace, tree)
    listing.write(
        listing.output_listing_path(
            workspace["stages_dir"], types.ArtifactIdentity(gc_project.STAGE, None)
        ),
        tree["data"],
    )
    cache.get_cache_path(workspace["object_root"], tree["record"]["hash"]).unlink()

    result = gc_project.run(runner, "--yes", "--grace-hours", "0")

    assert result.exit_code == 0, result.output
    assert gc_project.keys(workspace) == gc_project.members(tree), result.output
    assert gc_project.trees(workspace) == {tree["record"]["hash"]}, result.output
