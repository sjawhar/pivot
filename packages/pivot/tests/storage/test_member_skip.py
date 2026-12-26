from __future__ import annotations

import errno
import os
from typing import TYPE_CHECKING

import pytest

from pivot.storage import cache, lock, member_skip, state, track

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_run(cache_dir: pathlib.Path) -> None:
    del cache_dir


@pytest.mark.skipif(os.geteuid() == 0, reason="root searches a directory whatever its mode")
@pytest.mark.parametrize(
    "make_stores",
    [
        pytest.param(_helper_run, id="run"),
        pytest.param(lock.ForeseenStores.empty, id="prediction"),
    ],
)
def test_no_commit_member_raises_when_its_sidecar_directory_cannot_be_searched(
    set_project_root: pathlib.Path,
    make_stores: Callable[[pathlib.Path], lock.ForeseenStores | None],
) -> None:
    """A stage with no lock claims its sidecar only through its no-commit record. Losing search
    permission must fail the member check, not treat that sidecar as an unrelated tracked file.
    """
    root = set_project_root
    state_dir = root / ".pivot"
    files_dir = state_dir / "cache" / "files"
    directory = root / "output"
    directory.mkdir()
    sidecar = directory / "member.csv.pvt"
    data = track.PvtData(path="member.csv", hash="0123456789abcdef", size=1)
    track.write_pvt_file(sidecar, data)
    content_hash, _ = cache.hash_file(sidecar)
    with state.StateDB(state_dir) as state_db:
        state_db.add_no_commit_pvt_members("p/removed", {"output/member.csv.pvt": content_hash})
    skip = member_skip.own_member_skip(
        root, {}, state_dir, files_dir, foresee=make_stores(files_dir)
    )
    assert skip(sidecar, data), "the no-commit record claims the readable sidecar"

    directory.chmod(0)
    try:
        with pytest.raises(PermissionError) as raised:
            skip(sidecar, data)
    finally:
        directory.chmod(0o755)

    assert raised.value.errno == errno.EACCES
    assert raised.value.filename == str(sidecar)
    assert skip(sidecar, data), "restoring search permission makes the member readable again"
