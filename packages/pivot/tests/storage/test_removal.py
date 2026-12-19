from __future__ import annotations

import errno
import os
import pathlib

import pytest

from pivot.storage import removal, workspace
from tests import helpers

_ROOT_SEARCHES = pytest.mark.skipif(
    os.geteuid() == 0, reason="root searches a directory whatever its modes"
)


def _helper_tree(top: pathlib.Path) -> set[pathlib.Path]:
    """Each entry of the tree at ``top``, ``top`` included, as listings name them: a listing
    needs the read permission alone, which a directory left without its search bit keeps."""
    tree = set[pathlib.Path]()
    for root, dirs, files in os.walk(top):
        tree.add(pathlib.Path(root))
        tree.update(pathlib.Path(root, name) for name in [*dirs, *files])
    return tree


def _helper_cleared(top: pathlib.Path) -> OSError | None:
    """The error ``removal.clear_path(top)`` raises, or None where it removes the tree."""
    try:
        removal.clear_path(top)
    except OSError as error:
        return error
    return None


def _helper_said(error: OSError | None, top: pathlib.Path) -> tuple[str, int | None, str] | None:
    """What a removal's error says: its class, its number and the path it names, relative to
    ``top``; None for no error."""
    if error is None:
        return None
    return type(error).__name__, error.errno, os.path.relpath(error.filename, top)


@pytest.mark.parametrize(
    ("modes", "faked", "said", "left"),
    [
        pytest.param(
            {".": 0o744, "sub": 0o700},
            ".",
            None,
            [],
            id="search-of-the-directory-holding-a-walked-directory",
        ),
        pytest.param({".": 0o711, "sub": 0o700}, ".", None, [], id="read-before-the-open"),
        pytest.param(
            {".": 0o744, "sub": 0o600},
            ".",
            ("OSError", errno.ENOTEMPTY, "sub"),
            [".", "sub", "sub/left.txt"],
            id="handler-search-before-the-listing-retry",
            marks=_ROOT_SEARCHES,
        ),
        pytest.param(
            {".": 0o700, "sub": 0o600},
            "sub",
            ("OSError", errno.ENOTEMPTY, "sub"),
            [".", "sub", "sub/left.txt"],
            id="read-of-the-listing-retry",
            marks=_ROOT_SEARCHES,
        ),
    ],
)
def test_removal_reads_read_and_search_as_the_kernel_grants_them_not_the_mode_bits(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    modes: dict[str, int],
    faked: str,
    said: tuple[str, int, str] | None,
    left: list[str],
) -> None:
    """The tree ``top`` holds a file and ``sub``, which holds a file. The directory ``faked``
    grants this user a read or a search as ``os.access`` reads it (as an access control list
    entry would grant it), while its mode bits refuse it: they name another owner, and neither
    the group's bits nor the others' give it. That is the search of the directory holding a
    walked directory, the read of a directory before its open, the rmtree handler's search of the
    directory holding a directory whose listing it retries, or that retry's read. Where ``sub``
    lacks its search bit, its file cannot be unlinked, so the walk gives up on ``sub`` once its
    listing's retry passes, and its rmdir fails (ENOTEMPTY). The model (``removal.clear_problem``)
    names what ``removal.clear_path`` meets, the same error or none, and the same entries go.
    Without root no test makes another user own an entry, so only the owner the model reads is
    another user's; the removal under the real owner stays real."""
    top = tmp_path / "top"
    (top / "sub").mkdir(parents=True)
    (top / "left.txt").write_text("left")
    (top / "sub" / "left.txt").write_text("left")
    before = _helper_tree(top)
    for name, mode in modes.items():
        (top / name).chmod(mode)
    removed = list[pathlib.Path]()

    with monkeypatch.context() as other_owner:
        helpers.stat_names_another_owner(other_owner, top / faked)
        problem = removal.clear_problem(top, workspace.Foreseen.empty(), removed)
    met = _helper_cleared(top)

    assert _helper_said(problem, top) == _helper_said(met, top) == said
    assert str(problem) == str(met)
    after = _helper_tree(top)
    assert after == {top / name for name in left}
    assert set(removed) == before - after
