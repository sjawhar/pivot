"""Leaves the tests, and each program that they start, a short list of variables. Some of these write
their variables to files, and pytest prints both sides of a comparison that fails."""

import os
import pathlib
import shlex
import subprocess
import sys

import pytest

PASSED_ON = {
    *("PATH", "HOME", "LANG", "TMPDIR", "XDG_CACHE_HOME", "CARGO_TARGET_DIR"),
    *("GOCACHE", "GOMODCACHE", "GOPATH", "GOTOOLCHAIN", "INCREMENTAL_PYTHON_LIB"),
    *("LEAVE_OUT_USES", "WATCH_LIBRARY", "WATCH_STANDALONE_PYTHON"),
    *("PYTEST_VERSION", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"),
}

for name in os.environ.keys() - PASSED_ON:
    del os.environ[name]


@pytest.fixture(scope="session", autouse=True)
def _module_as_installed(tmp_path_factory: pytest.TempPathFactory) -> None:
    """The wheel has the module beside the package. A build has it under another name, so it gets
    that name here, for each program too."""
    given = os.environ.get("INCREMENTAL_PYTHON_LIB")
    if given is None:
        return
    place = tmp_path_factory.mktemp("installed")
    (place / "incremental_python.abi3.so").symlink_to(os.path.abspath(given))
    sys.path.append(str(place))
    before = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = os.pathsep.join([*([before] if before else []), str(place)])


@pytest.fixture(scope="session")
def library(tmp_path_factory: pytest.TempPathFactory) -> str:
    """`WATCH_LIBRARY` names another build of it to test."""
    import incremental_watch as watch

    crate = pathlib.Path(__file__).resolve().parent.parent
    given = os.environ.get("WATCH_LIBRARY")
    made = pathlib.Path(given or tmp_path_factory.mktemp("library") / "watch.so")
    if not given:
        flags = shlex.split((crate / "watch/cflags").read_text())
        subprocess.run(["cc", *flags, "-o", made, crate / "watch/watch.c"], check=True)
    return watch.write_library(made.read_bytes(), str(tmp_path_factory.mktemp("cache")))
