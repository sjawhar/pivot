from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from pivot import exceptions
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


def _helper_registered(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """A project root, its ``.pivot`` state directory and a cache directory the project is
    registered in once (``register_use``)."""
    root = tmp_path / "project"
    (root / ".pivot").mkdir(parents=True)
    root = root.resolve()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    naming.register_use(cache_dir, root, root / ".pivot")
    return root, root / ".pivot", cache_dir


def _helper_turnstile_closed(cache_dir: pathlib.Path, *_project: pathlib.Path) -> None:
    naming.naming_lock_paths(cache_dir)[0].chmod(0)


def _helper_naming_lock_closed(cache_dir: pathlib.Path, *_project: pathlib.Path) -> None:
    naming.naming_lock_paths(cache_dir)[1].chmod(0)


def _helper_entry_nonce_read_only(
    cache_dir: pathlib.Path, root: pathlib.Path, state_dir: pathlib.Path
) -> None:
    """The entry's nonce file replaced by one this user can read and not write, as another
    user's is."""
    entry = naming.project_register_path(cache_dir, root, state_dir)
    assert entry is not None, "the registration gave the project an id"
    nonce = naming.entry_nonce_path(entry)
    nonce.unlink()
    nonce.write_text("another user's nonce\n")
    nonce.chmod(0o444)


_CLOSED: dict[str, Callable[[pathlib.Path, pathlib.Path, pathlib.Path], None]] = {
    "naming turnstile of mode 0": _helper_turnstile_closed,
    "naming lock of mode 0": _helper_naming_lock_closed,
    "read-only entry nonce": _helper_entry_nonce_read_only,
}


@pytest.mark.skipif(os.geteuid() == 0, reason="root opens a file whatever its mode")
@pytest.mark.parametrize("closed", list(_CLOSED))
def test_a_foreseen_registration_refuses_a_file_it_cannot_open_as_the_registration_does(
    tmp_path: pathlib.Path, closed: str
) -> None:
    """A project registered in its cache, on a writable filesystem, then one file a later
    registration opens made one this user cannot open as that registration does: a naming lock
    file, which it opens to read, of mode 0, or the entry's nonce file, which it opens to read
    and write, read-only. The prediction of the registration (``check_use``) refuses with the
    error the registration (``register_use``) refuses with."""
    root, state_dir, cache_dir = _helper_registered(tmp_path)
    _CLOSED[closed](cache_dir, root, state_dir)

    with pytest.raises(exceptions.CacheError) as foreseen:
        naming.check_use(cache_dir, root, state_dir)
    with pytest.raises(exceptions.CacheError) as met:
        naming.register_use(cache_dir, root, state_dir)

    assert str(foreseen.value) == str(met.value)
