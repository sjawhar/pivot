from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, ownership, workspace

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
