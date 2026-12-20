from __future__ import annotations

import errno
import functools
import os
import pathlib
from typing import TYPE_CHECKING

import pytest

from pivot.storage import cache, restore_record, workspace
from tests import helpers
from tests.storage import test_cache as cache_tests

if TYPE_CHECKING:
    from collections.abc import Callable


def _helper_rename_refused_over(
    self: pathlib.Path,
    refused: pathlib.Path,
    rename: Callable[[pathlib.Path, pathlib.Path], pathlib.Path],
    target: pathlib.Path,
) -> pathlib.Path:
    """``Path.replace``, but a rename over ``refused`` meets the kernel's EPERM, with both names,
    as a sticky directory gives it where neither this user nor the directory's owner owns the
    entry there."""
    if pathlib.Path(target) == refused:
        raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), str(self), None, str(target))
    return rename(self, target)


@pytest.mark.skipif(os.geteuid() == 0, reason="root renames any entry of a sticky directory")
def test_a_swap_refused_in_a_sticky_directory_falls_back_to_the_next_checkout_mode(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is already a symlink to its object, in a sticky directory where a rename over
    it is refused. A HARDLINK-then-SYMLINK restore stages its hard link, meets that refusal
    (EPERM) at the swap, and falls back to SYMLINK, which finds the symlink in place and leaves
    it as it is. The prediction of the restore falls back at the swap's refusal alike, so it
    foresees nothing and no write bit. Without root no test makes another user own an entry, so
    the prediction reads another user as the owner of the directory and of the output
    (``os.stat``, ``os.lstat``), and the run's rename meets EPERM."""
    path, record, cache_dir = cache_tests._helper_stored_file(tmp_path)
    path.parent.mkdir(parents=True)
    target = cache.get_cache_path(cache_dir, record["hash"])
    path.symlink_to(target)
    linked = os.lstat(path)
    path.parent.chmod(0o1777)
    modes = [cache.CheckoutMode.HARDLINK, cache.CheckoutMode.SYMLINK]
    state_dir = tmp_path / ".pivot"
    foreseen = cache.ForeseenRestores({}, workspace.Foreseen.empty(), state_dir)

    with monkeypatch.context() as other_user:
        helpers.stat_names_another_owner(other_user, path.parent, path)
        predicted = cache.restore_problem(
            path,
            record,
            cache_dir,
            foreseen,
            published=cache.Published(cache_dir),
            checkout_modes=modes,
        )
    monkeypatch.setattr(
        pathlib.Path,
        "replace",
        functools.partialmethod(_helper_rename_refused_over, path, pathlib.Path.replace),
    )
    restored = cache.restore_from_cache(
        path, record, cache_dir, checkout_modes=modes, state_dir=state_dir
    )

    assert isinstance(predicted, restore_record.Restored), predicted
    assert (restored, foreseen.workspace.bits()) == (True, frozenset())
    assert (os.readlink(path), os.lstat(path).st_ino) == (str(target), linked.st_ino)
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]
