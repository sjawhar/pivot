from __future__ import annotations

import os
from typing import TYPE_CHECKING, Annotated

import pytest

from pivot import compose, exceptions
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, listing, lock, ownership, removal, restore_record, workspace
from pivot.storage import store as store_mod
from pivot.types import DirHash, DirManifestEntry, FileHash, is_dir_hash

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_pvt_in_a_removed_directory(output: pathlib.Path) -> pathlib.Path:
    """A ``*.pvt`` that is no member of the output, in a directory under it the removal deletes."""
    removed = output / "sub@x"
    removed.mkdir()
    (removed / "meta.pvt").write_text("value: 1\n")
    return removed


def _helper_removed_pvt(output: pathlib.Path) -> pathlib.Path:
    """A ``*.pvt`` that is no member of the output, which the removal deletes."""
    removed = output / "meta.pvt"
    removed.write_text("value: 1\n")
    return removed


def _helper_removed_sidecar(output: pathlib.Path) -> pathlib.Path:
    """The sidecar beside the output, which the removal deletes."""
    removed = output.with_name(f"{output.name}.pvt")
    removed.write_text("value: 1\n")
    return removed


def _helper_removed_output(output: pathlib.Path) -> pathlib.Path:
    """The output itself, holding a ``*.pvt`` that is no member of it, which the removal deletes."""
    (output / "meta.pvt").write_text("value: 1\n")
    return output


def _helper_unreadable_in_a_removed_directory(output: pathlib.Path) -> pathlib.Path:
    """A directory this user cannot read, in a directory under the output the removal deletes."""
    removed = output / "sub@x"
    (removed / "locked").mkdir(parents=True)
    (removed / "locked").chmod(0)
    return removed


def _helper_target(
    root: pathlib.Path, output: pathlib.Path, view: state_dir_mod.View
) -> ownership.ForcedRestore:
    """The restore of stage demo/n's ``output``, with no members, reading the workspace through
    ``view``."""
    return ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "demo/n"),
        restored=None,
        claims=None,
        published=cache.Published(root / ".pivot" / "cache" / "files"),
        view=view,
    )


def _helper_replacement_check(
    root: pathlib.Path, output: pathlib.Path, view: state_dir_mod.View
) -> exceptions.OutputOwnershipError | None:
    """The check a stage's write or restore makes before it removes anything
    (``ownership.refuse_output_replacements``)."""
    try:
        ownership.refuse_output_replacements(
            root,
            [ownership.stage_output(output, "demo/n")],
            lambda _path: {},
            published=cache.Published(root / ".pivot" / "cache" / "files"),
            view=view,
        )
    except exceptions.OutputOwnershipError as refusal:
        return refusal
    return None


def _helper_restore_check(
    root: pathlib.Path, output: pathlib.Path, view: state_dir_mod.View
) -> exceptions.OutputOwnershipError | None:
    """The check a restore makes before it writes anything (``ownership.forced_restore_refusal``)."""
    return ownership.forced_restore_refusal(root, [_helper_target(root, output, view)])


def _helper_swap_check(
    root: pathlib.Path, output: pathlib.Path, view: state_dir_mod.View
) -> exceptions.OutputOwnershipError | None:
    """The check of the entry a restore's swap removes (``ownership.swap_refusal``)."""
    return ownership.swap_refusal(root, _helper_target(root, output, view), output)


_UNREADABLE = pytest.mark.skipif(
    os.geteuid() == 0, reason="root reads a directory whatever its mode"
)


@pytest.mark.parametrize(
    "check",
    [
        pytest.param(_helper_replacement_check, id="replacement"),
        pytest.param(_helper_restore_check, id="restore"),
        pytest.param(_helper_swap_check, id="swap"),
    ],
)
@pytest.mark.parametrize(
    "left",
    [
        pytest.param(_helper_pvt_in_a_removed_directory, id="pvt-in-a-removed-directory"),
        pytest.param(_helper_removed_pvt, id="removed-pvt"),
        pytest.param(_helper_removed_sidecar, id="removed-sidecar"),
        pytest.param(_helper_removed_output, id="removed-output"),
        pytest.param(
            _helper_unreadable_in_a_removed_directory,
            id="unreadable-in-a-removed-directory",
            marks=_UNREADABLE,
        ),
    ],
)
@pytest.mark.usefixtures("set_project_root")
def test_a_prediction_checks_an_output_as_the_removals_before_it_leave_it(
    tmp_path: pathlib.Path,
    check: Callable[
        [pathlib.Path, pathlib.Path, state_dir_mod.View],
        exceptions.OutputOwnershipError | None,
    ],
    left: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """The run's removals of instances no plan holds delete a path before a stage's restore
    checks the output data/n: a ``*.pvt`` in it or a directory holding one, its sidecar, the
    output itself, or a directory holding one this user cannot read. Through a view that records
    that path (``workspace.Foreseen``), each check a prediction makes passes, as the run's passes
    once the path is gone, where a check of the disk before the removal refuses."""
    output = tmp_path / "data" / "n"
    output.mkdir(parents=True)
    (output / "f.yaml").write_text("value: 1\n")
    gone = left(output)
    removed = workspace.Foreseen.empty()
    removed.remove([gone])

    before = check(tmp_path, output, workspace.DISK)
    foreseen = check(tmp_path, output, removed)
    # Moved out of every path the checks read, as the removal deletes it
    gone.rename(tmp_path / "removed")
    ran = check(tmp_path, output, workspace.DISK)

    assert before is not None, "the check refuses what the removal deletes"
    assert foreseen is None, foreseen
    assert ran is None, ran


def test_a_pvt_link_to_a_removed_directory_is_a_sidecar_the_replacement_counts(
    tmp_path: pathlib.Path,
) -> None:
    """The user's ``data/S/x.pvt`` links to ``data/N/sub@x``, a directory the run removes before
    it replaces output ``data/S``. On the disk the link names a directory, which the ownership
    walk passes over; once the run removed it, the link dangles, the walk lists it as a file, and
    the replacement counts it as a sidecar it cannot read. The prediction, whose view records the
    removal, counts it so too."""
    output = tmp_path / "data" / "S"
    output.mkdir(parents=True)
    (output / "a.csv").write_text("a\n")
    gone = tmp_path / "data" / "N" / "sub@x"
    gone.mkdir(parents=True)
    (output / "x.pvt").symlink_to("../N/sub@x")
    view = workspace.Foreseen.empty()
    view.remove([gone])

    before = _helper_overlap_paths(tmp_path, output, workspace.DISK)
    foreseen = _helper_overlap_paths(tmp_path, output, view)
    gone.rmdir()
    ran = _helper_overlap_paths(tmp_path, output, workspace.DISK)

    assert before == []
    assert foreseen == ran == [ownership.normalized(output) / "x.pvt"]


def _helper_restore_y_again(view: workspace.Foreseen, out: pathlib.Path, y: FileHash) -> None:
    """A later restore of the run writes out/x/y.pvt again, below the removal of out/x."""
    view.restore(out / "x" / "y.pvt", restore_record.Restored(y, None, size=len("value: 1\n")))


def _helper_no_restore_again(view: workspace.Foreseen, out: pathlib.Path, y: FileHash) -> None:
    """No later restore writes below the removal of out/x."""
    del view, out, y


def _helper_write_y_again(out: pathlib.Path) -> None:
    """What the run's later restore of out/x/y.pvt leaves on the disk."""
    (out / "x").mkdir()
    (out / "x" / "y.pvt").write_text("value: 1\n")


def _helper_write_nothing_again(out: pathlib.Path) -> None:
    """The run writes nothing more below out/x."""
    del out


@pytest.mark.parametrize(
    ("again", "written", "refused"),
    [
        pytest.param(_helper_restore_y_again, _helper_write_y_again, True, id="restored-again"),
        pytest.param(_helper_no_restore_again, _helper_write_nothing_again, False, id="removed"),
    ],
)
@pytest.mark.usefixtures("set_project_root")
def test_a_pvt_restored_again_below_a_removal_inside_a_restored_output_is_refused(
    tmp_path: pathlib.Path,
    again: Callable[[workspace.Foreseen, pathlib.Path, FileHash], None],
    written: Callable[[pathlib.Path], None],
    refused: bool,
) -> None:
    """A restore of the run writes output out, holding x/y.pvt and z.txt; a removal deletes out/x;
    a later restore writes out/x/y.pvt again (``again``). A replacement of out then finds that
    ``.pvt``, no member of out, and refuses (``OutputOwnershipError``): the run's check of the disk
    and the prediction's, through a view that records those writes, refuse alike. Where nothing
    is restored again (the control) both pass."""
    source = tmp_path / "source"
    (source / "x").mkdir(parents=True)
    (source / "x" / "y.pvt").write_text("value: 1\n")
    (source / "z.txt").write_text("z\n")
    cache_dir = tmp_path / ".pivot" / "cache" / "files"
    record = cache.save_to_cache(source, cache_dir, checkout_mode=cache.CheckoutMode.COPY)
    assert is_dir_hash(record)
    members = listing.read(None, record, cache_dir, view=workspace.DISK, published=None)
    (y,) = (entry for entry in members["files"] if entry["relpath"] == "x/y.pvt")
    out = tmp_path / "out"
    view = workspace.Foreseen.empty()
    view.restore(out, restore_record.Restored(record, members))
    view.remove([out / "x"])
    again(view, out, FileHash(hash=y["hash"], isexec=False))

    foreseen = _helper_replacement_check(tmp_path, out, view)
    (out / "x").mkdir(parents=True)
    (out / "x" / "y.pvt").write_text("value: 1\n")
    (out / "z.txt").write_text("z\n")
    removal.clear_path(out / "x")
    written(out)
    ran = _helper_replacement_check(tmp_path, out, workspace.DISK)

    assert str(foreseen) == str(ran)
    assert (ran is not None) is refused


def _helper_overlap_paths(
    root: pathlib.Path, output: pathlib.Path, view: state_dir_mod.View
) -> list[pathlib.Path]:
    """Each path that blocks replacing stage p/s's ``output``, read through ``view``."""
    overlaps = ownership.find_output_overlaps(
        root,
        [ownership.stage_output(output, "p/s")],
        lambda _path: {},
        published=cache.Published(root / ".pivot" / "cache" / "files"),
        view=view,
    )
    return [ownership.overlap_path(overlap) for overlap in overlaps]


def test_a_missing_tracked_path_through_a_removed_link_overlaps_no_output(
    tmp_path: pathlib.Path,
) -> None:
    """A missing tracked path ``data/T@x/sub/f.csv`` reaches output ``out/sub`` through the link
    ``data/T@x``, which the run removes before it checks a mapped stage's planned instances. On
    the disk the path resolves inside the output and refuses the instance; once the run removed
    the link, it resolves nowhere and overlaps no output. The prediction, whose view records the
    removal, refuses nothing either."""
    (tmp_path / "out" / "sub").mkdir(parents=True)
    link = tmp_path / "data" / "T@x"
    link.parent.mkdir()
    link.symlink_to(tmp_path / "out", target_is_directory=True)
    missing = ownership.MissingTracked(
        paths=[str(link / "sub" / "f.csv")], failed=frozenset(), checkout_attempted=False
    )
    outputs = {ownership.normalized(tmp_path / "out" / "sub"): "p/s"}
    view = workspace.Foreseen.empty()
    view.remove([link])

    before = ownership.tracked_output_refusal(missing, outputs, tmp_path, view=workspace.DISK)
    foreseen = ownership.tracked_output_refusal(missing, outputs, tmp_path, view=view)
    link.unlink()
    ran = ownership.tracked_output_refusal(missing, outputs, tmp_path, view=workspace.DISK)

    assert isinstance(before, exceptions.TrackedFileMissingError)
    assert (foreseen, ran) == (None, None)


# The refusal of the restore of tracked directory data/T, whose meta.pvt is no member of it
_TRACKED_REFUSED = (
    "Refusing to restore a path over other user-owned files beneath it:\n"
    + "  - sidecar 'data/T/meta.pvt', which this version of Pivot cannot read, is inside "
    + "restored path 'data/T'\n"
    + "Move each tracked path and its sidecar out of the restored path, then rerun."
)


def _helper_sidecar_through_a_removed_link(root: pathlib.Path, text: str) -> pathlib.Path:
    """data/T@x, an old instance's output the run removes, is a symlink to keep, which holds the
    ``.pvt`` ``text`` that data/T.pvt reaches through it."""
    (root / "keep").mkdir()
    (root / "keep" / "T.pvt").write_text(text)
    link = root / "data" / "T@x"
    link.symlink_to("../keep", target_is_directory=True)
    return link


def _helper_sidecar_in_a_removed_directory(root: pathlib.Path, text: str) -> pathlib.Path:
    """data/T@x, an old instance's output the run removes, is a directory holding the ``.pvt``
    ``text`` that data/T.pvt, a link that stands, names."""
    instance = root / "data" / "T@x"
    instance.mkdir()
    (instance / "T.pvt").write_text(text)
    return instance


def _helper_saved(root: pathlib.Path, name: str, files: dict[str, str]) -> DirHash:
    """The record of a directory holding ``files``, saved in the cache under ``root``."""
    source = root / name
    source.mkdir()
    for relpath, text in files.items():
        (source / relpath).write_text(text)
    record = cache.save_to_cache(
        source, root / ".pivot" / "cache" / "files", checkout_mode=cache.CheckoutMode.COPY
    )
    assert is_dir_hash(record)
    return record


def _helper_tracked_restore_check(
    root: pathlib.Path, restored: DirHash, view: state_dir_mod.View
) -> exceptions.OutputOwnershipError | None:
    """The check the restore of tracked directory data/T to ``restored`` makes before it writes
    anything (``ownership.forced_restore_refusal``), reading the workspace through ``view``."""
    cache_dir = root / ".pivot" / "cache" / "files"
    return ownership.forced_restore_refusal(
        root,
        [
            ownership.ForcedRestore(
                replacement=ownership.tracked_restore(root / "data" / "T"),
                restored=restored,
                restored_members=listing.read(
                    None, restored, cache_dir, view=workspace.DISK, published=None
                ),
                claims=None,
                published=cache.Published(cache_dir),
                view=view,
            )
        ],
    )


@pytest.mark.parametrize(
    "sidecar",
    [
        pytest.param(_helper_sidecar_through_a_removed_link, id="through-a-removed-link"),
        pytest.param(_helper_sidecar_in_a_removed_directory, id="in-a-removed-directory"),
    ],
)
@pytest.mark.usefixtures("set_project_root")
def test_a_tracked_restore_reads_its_sidecar_as_the_removals_before_it_leave_it(
    tmp_path: pathlib.Path, sidecar: Callable[[pathlib.Path, str], pathlib.Path]
) -> None:
    """The restore of tracked directory data/T writes a content whose listing holds no
    ``*.pvt``. Its sidecar data/T.pvt names the content data/T holds now, whose listing holds
    meta.pvt, so that file is data/T's own. The sidecar is a symlink whose resolution goes
    through data/T@x, which the run removes before the restore (``sidecar``). Once the removal
    ran, the sidecar dangles, meta.pvt is a user's file and the restore refuses: through a view
    that records the removal, the check a prediction makes refuses alike, in the run's words,
    where a check of the disk before the removal passes."""
    restored = _helper_saved(tmp_path, "restored", {"a.csv": "a\n"})
    current = _helper_saved(tmp_path, "current", {"meta.pvt": "value: 1\n"})
    output = tmp_path / "data" / "T"
    output.mkdir(parents=True)
    (output / "meta.pvt").write_text("value: 1\n")
    gone = sidecar(
        tmp_path,
        f"path: T\nhash: {current['hash']}\nsize: {current['size']}\n"
        + f"nfiles: {current['nfiles']}\n",
    )
    (tmp_path / "data" / "T.pvt").symlink_to("T@x/T.pvt")
    view = workspace.Foreseen.empty()
    view.remove([gone])

    before = _helper_tracked_restore_check(tmp_path, restored, workspace.DISK)
    foreseen = _helper_tracked_restore_check(tmp_path, restored, view)
    # Moved out of every path the check reads, as the removal deletes it
    gone.rename(tmp_path / "removed")
    ran = _helper_tracked_restore_check(tmp_path, restored, workspace.DISK)

    assert before is None, before
    assert [str(foreseen), str(ran)] == [_TRACKED_REFUSED, _TRACKED_REFUSED]


@compose.stage
def _helper_tree() -> Annotated[dict[str, str], compose.directory]:
    return {"meta.pvt": "value: 1\n"}


@pytest.mark.usefixtures("set_project_root")
def test_a_start_warns_of_members_as_the_restores_before_it_leave_them(
    tmp_path: pathlib.Path,
) -> None:
    """Stage p/_helper_tree's ``--no-commit`` run wrote meta.pvt in its output, and its
    ``nocommit:`` record lists that content; the stage has no lock. meta.pvt is now a symlink to a
    file of that content, data/raw/.pivot_backup_t.old, which the ``--checkout-missing`` restore
    of the start's step 4 removes, as it removes a killed restore's leftover. On the disk meta.pvt
    holds the recorded content, so it is the stage's and draws no warning; once the restore ran,
    it dangles and step 5 warns of it as a sidecar Pivot cannot read. The prediction's step 5,
    whose foresight records that removal, warns the same, in the run's words."""
    with compose.Pipeline("p", root=tmp_path) as pipeline:
        _helper_tree()
    stages = {name: pipeline.get_stage(name) for name in pipeline.list_stages()}
    store = store_mod.WorkspaceStore(
        project_root=tmp_path, pipeline_name="p", input_bindings=pipeline.input_bindings
    )
    ((name, info),) = stages.items()
    (out,) = info["outs"]
    output = store.resolve_display_path(out)
    output.mkdir(parents=True)
    leftover = tmp_path / "data" / "raw" / ".pivot_backup_t.old"
    leftover.parent.mkdir(parents=True)
    leftover.write_text("value: 1\n")
    member = output / "meta.pvt"
    member.symlink_to(os.path.relpath(leftover, output))
    state_dir = tmp_path / ".pivot"
    cache_dir = state_dir / "cache" / "files"
    ownership.record_members(tmp_path, state_dir, name, {member: cache.hash_file(leftover)[0]})
    view = workspace.Foreseen.empty()
    view.remove([leftover])

    before = ownership.saved_input_warnings(
        tmp_path, stages, store, state_dir, cache_dir, lock.ForeseenStores.empty(cache_dir)
    )
    foreseen = ownership.saved_input_warnings(
        tmp_path,
        stages,
        store,
        state_dir,
        cache_dir,
        lock.ForeseenStores(cache.Published(cache_dir), view),
    )
    # Moved out of every path the check reads, as the restore deletes it
    leftover.rename(tmp_path / "removed")
    ran = ownership.saved_input_warnings(tmp_path, stages, store, state_dir, cache_dir, None)

    shown = os.path.relpath(output, tmp_path)
    warned = (
        f"Warning: sidecar '{shown}/meta.pvt', which this version of Pivot cannot read, is "
        + f"inside output '{shown}' of stage '{name}'. Move it outside every stage output (for "
        + "example under data/raw/); until then Pivot refuses to replace that output."
    )
    assert (before, foreseen, ran) == ([], [warned], [warned])


# The refusal of a replacement of data/T@x, which the state directory's resolution walks through
_WAY_REFUSED = (
    "Refusing to restore Git or Pivot control paths, even with --force:\n"
    + "  - 'data/T@x' overlaps the way to control path '.pivot'\n"
    + "Choose a data path outside metadata; correct its .pvt sidecar or stage output declaration."
)


def _helper_the_link_on_the_way(root: pathlib.Path) -> None:
    """data/T@x is a symlink to keep, and .pivot names data/T@x/state."""
    (root / "data" / "T@x").symlink_to("../keep", target_is_directory=True)
    (root / ".pivot").symlink_to("data/T@x/state", target_is_directory=True)


def _helper_a_directory_holding_the_link(root: pathlib.Path) -> None:
    """data/T@x is a directory holding hop, a symlink to keep/state, which .pivot names."""
    (root / "data" / "T@x").mkdir()
    (root / "data" / "T@x" / "hop").symlink_to("../../keep/state", target_is_directory=True)
    (root / ".pivot").symlink_to("data/T@x/hop", target_is_directory=True)


def _helper_a_directory_left_by_dot_dot(root: pathlib.Path) -> None:
    """data/T@x is a directory, and .pivot names data/T@x/../../keep/state, whose resolution
    enters it and leaves it again."""
    (root / "data" / "T@x").mkdir()
    (root / ".pivot").symlink_to("data/T@x/../../keep/state", target_is_directory=True)


@pytest.mark.parametrize(
    ("way", "replaced", "refused"),
    [
        pytest.param(_helper_the_link_on_the_way, "data/T@x", _WAY_REFUSED, id="the-link"),
        pytest.param(
            _helper_a_directory_holding_the_link,
            "data/T@x",
            _WAY_REFUSED,
            id="a-directory-holding-the-link",
        ),
        pytest.param(
            _helper_a_directory_left_by_dot_dot,
            "data/T@x",
            _WAY_REFUSED,
            id="a-directory-left-by-dot-dot",
        ),
        pytest.param(_helper_the_link_on_the_way, "data/T@x/other", None, id="below-the-link"),
        pytest.param(
            _helper_a_directory_left_by_dot_dot,
            "data/T@x/other",
            None,
            id="below-the-directory-left-by-dot-dot",
        ),
    ],
)
def test_a_replacement_on_the_way_to_the_state_directory_is_refused(
    tmp_path: pathlib.Path, way: Callable[[pathlib.Path], None], replaced: str, refused: str | None
) -> None:
    """The state directory .pivot is a symlink whose resolution walks through data/T@x
    (``way``), to keep/state. Replacing data/T@x cuts .pivot off as replacing .pivot does: the
    refusal names it as overlapping the way to .pivot. A path below data/T@x that the way does
    not pass is no control path's, and replacing it is not refused."""
    (tmp_path / "keep" / "state").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    way(tmp_path)
    assert (tmp_path / ".pivot").resolve() == (tmp_path / "keep" / "state").resolve()

    refusal = ownership.control_path_refusal(
        tmp_path, [ownership.stage_output(tmp_path / replaced, "p/T@x")], workspace.DISK
    )

    assert (None if refusal is None else str(refusal)) == refused


# The refusal of a tracked restore of data, which holds the directory data/inner/.git
_CONTROL_REFUSED = (
    "Refusing to restore Git or Pivot control paths, even with --force:\n"
    + "  - 'data' overlaps control path 'data/inner/.git'\n"
    + "Choose a data path outside metadata; correct its .pvt sidecar or stage output declaration."
)


def _helper_git_restored_inside(root: pathlib.Path) -> workspace.Foreseen:
    """An earlier restore of the run writes data/inner from a listing holding .git/x."""
    view = workspace.Foreseen.empty()
    view.restore(
        root / "data" / "inner",
        restore_record.Restored(
            DirHash(hash="0123456789abcdef", size=1, nfiles=1),
            listing.DirListing(
                files=[
                    DirManifestEntry(
                        relpath=".git/x", hash="fedcba9876543210", size=1, isexec=False
                    )
                ],
                empty_dirs=[],
            ),
        ),
    )
    return view


def _helper_git_restored_then_overwritten(root: pathlib.Path) -> state_dir_mod.View:
    """An earlier restore writes data/inner from a listing holding .git/x, and a later one
    writes the file data/inner/.git over that directory."""
    view = _helper_git_restored_inside(root)
    view.restore(
        root / "data" / "inner" / ".git",
        restore_record.Restored(FileHash(hash="0011223344556677", isexec=False), None, size=1),
    )
    return view


def _helper_git_removed(root: pathlib.Path) -> state_dir_mod.View:
    """data/inner/.git stands on the disk, and an earlier removal of the run deletes it."""
    (root / "data" / "inner" / ".git").mkdir(parents=True)
    view = workspace.Foreseen.empty()
    view.remove([root / "data" / "inner" / ".git"])
    return view


def _helper_git_on_the_disk(root: pathlib.Path) -> state_dir_mod.View:
    """data/inner/.git stands on the disk, which the run reads."""
    (root / "data" / "inner" / ".git").mkdir(parents=True)
    return workspace.DISK


@pytest.mark.parametrize(
    ("view_of", "refused"),
    [
        pytest.param(_helper_git_restored_inside, _CONTROL_REFUSED, id="restored-inside"),
        pytest.param(_helper_git_removed, None, id="removed-first"),
        pytest.param(_helper_git_restored_then_overwritten, None, id="overwritten-by-a-file"),
        pytest.param(_helper_git_on_the_disk, _CONTROL_REFUSED, id="on-the-disk"),
    ],
)
def test_a_tracked_restore_over_a_control_directory_is_refused_where_the_run_finds_one(
    tmp_path: pathlib.Path,
    view_of: Callable[[pathlib.Path], state_dir_mod.View],
    refused: str | None,
) -> None:
    """A tracked restore of data is refused where data holds a .git directory as the run's
    earlier writes leave it: one an earlier restore writes there, read from its listing, and one
    on the disk, but not one an earlier removal deletes."""
    (tmp_path / "data").mkdir()
    view = view_of(tmp_path)

    refusal = ownership.control_path_refusal(
        tmp_path, [ownership.tracked_restore(tmp_path / "data")], view
    )

    assert (None if refusal is None else str(refusal)) == refused


def _helper_link_to_a_restored_directory(root: pathlib.Path) -> state_dir_mod.View:
    """data/d is missing, and an earlier restore of the run writes it as a directory."""
    view = workspace.Foreseen.empty()
    view.restore(
        root / "data" / "d",
        restore_record.Restored(
            DirHash(hash="0123456789abcdef", size=1, nfiles=1),
            listing.DirListing(
                files=[
                    DirManifestEntry(relpath="a.txt", hash="fedcba9876543210", size=1, isexec=False)
                ],
                empty_dirs=[],
            ),
        ),
    )
    return view


def _helper_link_to_a_directory_on_the_disk(root: pathlib.Path) -> state_dir_mod.View:
    """data/d is a directory on the disk, which the run reads."""
    (root / "data" / "d").mkdir()
    return workspace.DISK


def _helper_link_to_nothing(root: pathlib.Path) -> state_dir_mod.View:
    """data/d is missing on the disk, which the run reads."""
    del root
    return workspace.DISK


@pytest.mark.parametrize(
    ("view_of", "overlapping"),
    [
        pytest.param(_helper_link_to_a_restored_directory, [], id="restored-directory"),
        pytest.param(_helper_link_to_a_directory_on_the_disk, [], id="directory-on-the-disk"),
        pytest.param(_helper_link_to_nothing, ["out/x.pvt"], id="dangling"),
    ],
)
def test_a_pvt_named_link_to_a_directory_is_no_sidecar_as_the_run_walks_it(
    tmp_path: pathlib.Path,
    view_of: Callable[[pathlib.Path], state_dir_mod.View],
    overlapping: list[str],
) -> None:
    """out/x.pvt is a link to data/d. The run's walk of out, as its earlier writes leave data/d,
    lists the link as a directory where data/d is one, a restored one included, and enters
    none, so it is no sidecar the replacement of out removes; where data/d is missing the link
    is a file name, a sidecar that does not parse."""
    (tmp_path / "data").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "x.pvt").symlink_to("../data/d", target_is_directory=True)
    view = view_of(tmp_path)

    overlaps = ownership.find_output_overlaps(
        tmp_path,
        [ownership.stage_output(tmp_path / "out", "p/S")],
        published=cache.Published(tmp_path / "cache"),
        view=view,
    )

    assert [
        ownership.overlap_path(overlap).relative_to(tmp_path).as_posix() for overlap in overlaps
    ] == overlapping


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory it lacks the bit of")
@pytest.mark.parametrize("foreseen", [False, True], ids=["disk", "foreseen"])
def test_a_tracked_path_in_an_unsearchable_directory_meets_the_runs_permission_error(
    tmp_path: pathlib.Path, foreseen: bool
) -> None:
    """A tracked restore of locked/data, where this user cannot search locked, meets the
    PermissionError the run's ``Path.is_dir`` raises asking whether the path is a directory to
    search for control paths, through the disk and through a prediction's view alike."""
    (tmp_path / "locked" / "data").mkdir(parents=True)
    (tmp_path / "locked").chmod(0o600)
    view = workspace.Foreseen.empty() if foreseen else workspace.DISK

    with pytest.raises(PermissionError):
        ownership.control_path_refusal(
            tmp_path, [ownership.tracked_restore(tmp_path / "locked" / "data")], view
        )
