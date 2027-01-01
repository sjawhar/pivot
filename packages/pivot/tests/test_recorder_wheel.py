"""The Release workflow builds the wheel of ``incremental-python`` from the source Pivot pins.

``scripts/build_recorder_wheel.py`` takes the address from ``pyproject.toml`` and the hash from
``uv.lock``, and runs the source's own ``wheel.sh``. Here the source is an archive on disk whose
``wheel.sh`` writes down what it was given: no test builds the real wheel, which takes minutes."""

from __future__ import annotations

import hashlib
import io
import pathlib
import subprocess
import sys
import tarfile
import tomllib

import pytest

from pivot import undeclared

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = _REPO_ROOT / "scripts" / "build_recorder_wheel.py"
_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_WHEEL_SH = b'mkdir -p "$1" && echo "$INCREMENTAL_COMMIT" > "$1/built"\n'


def _project(
    tmp_path: pathlib.Path,
    *,
    sha256: str | None = None,
    locked: str = _COMMIT,
    locked_directory: str = "tools/python",
) -> str:
    """Write a project that pins an archive on disk, and the archive. Return the archive's hash."""
    archive = tmp_path / f"{_COMMIT}.tar.gz"
    with tarfile.open(archive, "w:gz") as held:
        member = tarfile.TarInfo(f"legion-{_COMMIT}/tools/python/wheel.sh")
        member.size = len(_WHEEL_SH)
        held.addfile(member, io.BytesIO(_WHEEL_SH))
    found = hashlib.sha256(archive.read_bytes()).hexdigest()
    url = archive.as_uri()
    (tmp_path / "pyproject.toml").write_text(
        "[tool.uv.sources]\n"
        + f'incremental-python = {{ url = "{url}", subdirectory = "tools/python" }}\n'
    )
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname = "incremental-python"\n'
        + f'source = {{ url = "{url.replace(_COMMIT, locked)}", '
        + f'subdirectory = "{locked_directory}" }}\n'
        + f'sdist = {{ hash = "sha256:{sha256 or found}" }}\n'
    )
    return found


def _build(tmp_path: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(tmp_path / "out"), "--project", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_wheel_is_built_from_the_pinned_source(tmp_path: pathlib.Path) -> None:
    _project(tmp_path)

    result = _build(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "out" / "built").read_text().strip() == _COMMIT


def test_a_source_with_another_hash_is_not_run(tmp_path: pathlib.Path) -> None:
    found = _project(tmp_path, sha256="0" * 64)

    result = _build(tmp_path)

    assert result.returncode != 0
    assert found in result.stderr and "0" * 64 in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("other", [{"locked": "f" * 40}, {"locked_directory": "tools/other"}])
def test_a_lock_of_another_source_is_refused(tmp_path: pathlib.Path, other: dict[str, str]) -> None:
    _project(tmp_path, **other)

    result = _build(tmp_path)

    assert result.returncode != 0
    assert "run `uv lock`" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("place", ["error", "docs"])
def test_each_place_names_the_pinned_source(place: str) -> None:
    """The release's wheel, the error without the package and the docs are of one commit."""
    source = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["uv"][
        "sources"
    ]["incremental-python"]
    text = {
        "error": undeclared._SOURCE,
        "docs": (_REPO_ROOT / "docs" / "concepts" / "caching.md").read_text("utf-8"),
    }[place]
    assert f"{source['url']}#subdirectory={source['subdirectory']}" in text
