from __future__ import annotations

import os
import shutil
import stat
import sys
from typing import TYPE_CHECKING

import pytest

from pivot import discovery
from tests import conftest, owner_access

if TYPE_CHECKING:
    import pathlib


def test_restore_owner_access_makes_locked_directories_deletable_and_changes_nothing_else(
    tmp_path: pathlib.Path,
) -> None:
    """A read-only cache tree that holds only a subdirectory, and a directory a test made
    unreadable, can be deleted afterwards; a read-only directory a symlink reaches outside the
    root and a file hardlinked from outside keep their modes."""
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    locked = outside / "locked"
    locked.mkdir(parents=True)
    locked.chmod(0o555)
    shared = outside / "object"
    shared.write_text("cached\n")
    shared.chmod(0o444)
    tree = root / "cache" / "ab" / "tree"
    (tree / "sub").mkdir(parents=True)
    os.link(shared, tree / "sub" / "object")
    tree.chmod(0o555)
    unreadable = root / "unreadable"
    (unreadable / "deep").mkdir(parents=True)
    unreadable.chmod(0)
    (root / "link").symlink_to(outside, target_is_directory=True)

    owner_access.restore_owner_access(root)

    shutil.rmtree(root)
    assert stat.S_IMODE(locked.stat().st_mode) == 0o555, "Should not follow a symlink out"
    assert stat.S_IMODE(shared.stat().st_mode) == 0o444, "Should not chmod a file"


def test_restored_import_machinery_drops_a_root_an_ended_session_puts_back(
    tmp_path: pathlib.Path,
) -> None:
    """A discovery's import session records a root that a ``MonkeyPatch`` context prepended; the
    context ends first, and closing the session afterwards inserts that root again. The block's
    end leaves ``sys.path`` as the block found it, so no later test imports from that root."""
    root = str(tmp_path.resolve())
    before = list(sys.path)

    # The MonkeyPatch context ends inside the block, before the block closes the session
    with conftest.restored_import_machinery(), pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(root)
        discovery._start_import_session(tmp_path)

    assert sys.path == before
