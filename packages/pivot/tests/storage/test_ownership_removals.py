from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions, explain
from pivot.storage import cache, ownership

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
    root: pathlib.Path, output: pathlib.Path, removed: explain.RemovedPaths | None
) -> ownership.ForcedRestore:
    """The restore of stage demo/n's ``output``, with no members, before the removals of
    ``removed`` where given (a prediction's)."""
    target = ownership.ForcedRestore(
        replacement=ownership.stage_output(output, "demo/n"),
        restored=None,
        claims=None,
        published=cache.Published(root / ".pivot" / "cache" / "files"),
    )
    if removed is not None:
        target["removed"] = removed
    return target


def _helper_replacement_check(
    root: pathlib.Path, output: pathlib.Path, removed: explain.RemovedPaths | None
) -> exceptions.OutputOwnershipError | None:
    """The check a stage's write or restore makes before it removes anything
    (``ownership.refuse_output_replacements``)."""
    try:
        ownership.refuse_output_replacements(
            root,
            [ownership.stage_output(output, "demo/n")],
            lambda _path: {},
            published=cache.Published(root / ".pivot" / "cache" / "files"),
            removed=removed,
        )
    except exceptions.OutputOwnershipError as refusal:
        return refusal
    return None


def _helper_restore_check(
    root: pathlib.Path, output: pathlib.Path, removed: explain.RemovedPaths | None
) -> exceptions.OutputOwnershipError | None:
    """The check a restore makes before it writes anything (``ownership.forced_restore_refusal``)."""
    return ownership.forced_restore_refusal(root, [_helper_target(root, output, removed)])


def _helper_swap_check(
    root: pathlib.Path, output: pathlib.Path, removed: explain.RemovedPaths | None
) -> exceptions.OutputOwnershipError | None:
    """The check of the entry a restore's swap removes (``ownership.swap_refusal``)."""
    return ownership.swap_refusal(root, _helper_target(root, output, removed), output)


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
        [pathlib.Path, pathlib.Path, explain.RemovedPaths | None],
        exceptions.OutputOwnershipError | None,
    ],
    left: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """The run's removals of instances no plan holds delete a path before a stage's restore
    checks the output data/n: a ``*.pvt`` in it or a directory holding one, its sidecar, the
    output itself, or a directory holding one this user cannot read. Given that path
    (``explain.RemovedPaths``), each check a prediction makes passes, as the run's passes once the
    path is gone, where a check of the workspace before the removal refuses."""
    output = tmp_path / "data" / "n"
    output.mkdir(parents=True)
    (output / "f.yaml").write_text("value: 1\n")
    gone = left(output)
    removed = explain.RemovedPaths.empty()
    removed.add([gone])

    before = check(tmp_path, output, None)
    foreseen = check(tmp_path, output, removed)
    # Moved out of every path the checks read, as the removal deletes it
    gone.rename(tmp_path / "removed")
    ran = check(tmp_path, output, None)

    assert before is not None, "the check refuses what the removal deletes"
    assert foreseen is None, foreseen
    assert ran is None, ran
