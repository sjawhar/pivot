"""``scripts/engine_on_pypi.py`` asks an index what it holds of ``incremental-python`` as Pivot pins
it: the version from ``packages/pivot/pyproject.toml``, the source from ``pyproject.toml`` and
``uv.lock``. Here the index is a directory. Only the last test asks PyPI."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import zipfile

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = _REPO_ROOT / "scripts" / "engine_on_pypi.py"
_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_OTHER = "f" * 40
_WHEEL = "incremental_python-0.2.1-cp313-abi3-manylinux_2_28_x86_64.whl"
_SDIST = "incremental_python-0.2.1.tar.gz"


def _wheel_bytes(commit: str) -> bytes:
    """A wheel of plain Python whose module and package are of one build of ``commit``."""
    written = io.BytesIO()
    with zipfile.ZipFile(written, "w") as wheel:
        wheel.writestr(
            "incremental_python.py",
            f"def revision():\n    return {{'watch': 'w', 'commit': {commit!r}}}\n",
        )
        wheel.writestr("incremental_watch/__init__.py", "def revision():\n    return 'w'\n")
    return written.getvalue()


def _project(
    tmp_path: pathlib.Path,
    *,
    locked: str = _COMMIT,
    locked_directory: str = "python",
    locked_version: str = "0.2.1",
) -> None:
    """Write a project that pins version 0.2.1 of ``_COMMIT``."""
    address = "https://example.org/incremental/archive/{}.tar.gz"
    (tmp_path / "packages" / "pivot").mkdir(parents=True)
    (tmp_path / "packages" / "pivot" / "pyproject.toml").write_text(
        '[project]\ndependencies = ["flatten-dict>=0.4.0", "incremental-python==0.2.1"]\n'
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.uv.sources]\n"
        + f'incremental-python = {{ url = "{address.format(_COMMIT)}", subdirectory = "python" }}\n'
    )
    (tmp_path / "uv.lock").write_text(
        f'[[package]]\nname = "incremental-python"\nversion = "{locked_version}"\n'
        + f'source = {{ url = "{address.format(locked)}", subdirectory = "{locked_directory}" }}\n'
    )


def _index(tmp_path: pathlib.Path, files: dict[str, bytes]) -> str:
    """An index on disk that holds ``files`` as version 0.2.1. Its address."""
    index = tmp_path / "index"
    release = index / "pypi" / "incremental-python" / "0.2.1"
    release.mkdir(parents=True)
    listed = []
    for name, content in files.items():
        path = index / "files" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        listed.append({"filename": name, "url": path.as_uri(), "digests": {"sha256": digest}})
    (release / "json").write_text(json.dumps({"urls": listed}))
    return index.as_uri()


def _script(
    tmp_path: pathlib.Path, *args: str, index: str, outputs: pathlib.Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "GITHUB_OUTPUT"}
    if outputs is not None:
        env["GITHUB_OUTPUT"] = str(outputs)
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "--project", str(tmp_path), "--index", index, *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize(
    "other",
    [{"locked": _OTHER}, {"locked_directory": "other"}, {"locked_version": "0.2.0"}],
    ids=["another-commit", "another-folder", "another-version"],
)
def test_a_lock_of_another_source_is_refused(tmp_path: pathlib.Path, other: dict[str, str]) -> None:
    _project(tmp_path, **other)

    result = _script(tmp_path, "published", index=_index(tmp_path, {}))

    assert result.returncode != 0 and not result.stdout, result
    assert "run `uv lock`" in result.stderr, result.stderr


@pytest.mark.parametrize(
    ("files", "published"),
    [
        pytest.param(None, False, id="no-such-version"),
        pytest.param({_WHEEL: b"w"}, False, id="wheels-without-the-source-package"),
        pytest.param({_WHEEL: b"w", _SDIST: b"s"}, True, id="all-of-it"),
    ],
)
def test_the_version_is_published_once_the_index_has_its_source_package(
    tmp_path: pathlib.Path, files: dict[str, bytes] | None, published: bool
) -> None:
    """A release requires it: it fails, and says where the version has to come from."""
    _project(tmp_path)
    index = _index(tmp_path, files) if files is not None else (tmp_path / "none").as_uri()
    asked, required = tmp_path / "asked", tmp_path / "required"

    told = _script(tmp_path, "published", index=index, outputs=asked)
    release = _script(tmp_path, "published", "--require", index=index, outputs=required)

    said = f"version=0.2.1\ncommit={_COMMIT}\npublished={str(published).lower()}\n"
    assert [told.stdout, release.stdout, asked.read_text(), required.read_text()] == [said] * 4
    assert (told.returncode, told.stderr) == (0, "")
    assert (release.returncode == 0) is published, release.stderr
    assert ("publish it from sjawhar/incremental" in release.stderr) is not published


@pytest.mark.parametrize(
    ("files", "refused"),
    [
        pytest.param({}, False, id="nothing-published"),
        pytest.param({_WHEEL: _wheel_bytes(_COMMIT)}, False, id="the-pinned-commit"),
        pytest.param({_WHEEL: _wheel_bytes(_OTHER)}, True, id="another-commit"),
    ],
)
def test_the_guard_refuses_a_version_that_the_index_holds_of_another_commit(
    tmp_path: pathlib.Path, files: dict[str, bytes], refused: bool
) -> None:
    _project(tmp_path)

    result = _script(tmp_path, "guard", index=_index(tmp_path, files))

    assert (result.returncode != 0) is refused, result.stdout + result.stderr
    assert (f"is of commit {_OTHER}, and Pivot pins {_COMMIT}" in result.stderr) is refused


@pytest.mark.skipif(not os.environ.get("CI"), reason="asks PyPI; runs in CI")
def test_pypi_holds_the_pinned_version_only_of_the_pinned_commit() -> None:
    """A version names one commit for ever: a pin that moves to another commit under a version that
    PyPI has would install a wheel that the tests did not run with."""
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "guard"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr
