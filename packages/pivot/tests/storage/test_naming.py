from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from pivot.storage import naming

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


def _helper_two_levels_below_a_read_only_directory(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "ro").mkdir()
    (tmp_path / "ro").chmod(0o555)
    return tmp_path / "ro" / "a" / "b"


def _helper_below_a_symlink_to_nothing(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    return tmp_path / "dangling" / "x"


def _helper_below_a_file(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "file").write_text("a file\n")
    return tmp_path / "file" / "x"


_MAKE_FAULTS: dict[str, Callable[[pathlib.Path], pathlib.Path]] = {
    "two levels below a directory of mode 0555": _helper_two_levels_below_a_read_only_directory,
    "below a symlink to nothing": _helper_below_a_symlink_to_nothing,
    "below a file": _helper_below_a_file,
}


def _helper_make(writes: naming._RegistrationWrites, method: str, directory: pathlib.Path) -> None:
    if method == "make_cache_dir":
        writes.make_cache_dir(directory)
    else:
        writes.make_dir(directory, parents=True)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a directory of mode 0555")
@pytest.mark.parametrize("method", ["make_cache_dir", "make_dir"])
@pytest.mark.parametrize("fault", list(_MAKE_FAULTS))
def test_a_foreseen_make_of_missing_levels_meets_the_error_the_make_meets(
    tmp_path: pathlib.Path, method: str, fault: str
) -> None:
    """A registration makes the cache directory, and a nonce file's directory with the levels
    above it (``mkdir(parents=True, exist_ok=True)``): a prediction of the registration
    (``check_use``) foresees each make with the error the make meets, naming the same entry, for
    two missing levels below a directory this user cannot write, a symlink to nothing on the
    way, and a file on the way."""
    directory = _MAKE_FAULTS[fault](tmp_path)

    with pytest.raises(OSError) as foreseen:
        _helper_make(naming._RegistrationWrites(foresee=True), method, directory)
    with pytest.raises(OSError) as met:
        _helper_make(naming._RegistrationWrites(), method, directory)

    assert (type(foreseen.value), foreseen.value.errno, str(foreseen.value.filename)) == (
        type(met.value),
        met.value.errno,
        str(met.value.filename),
    )
