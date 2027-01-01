"""``scripts/build_recorder_wheel.py`` builds ``incremental-python`` as Pivot pins it, and asks an
index what it holds of it.

The script takes the version from ``packages/pivot/pyproject.toml``, the address from
``pyproject.toml`` and the hash from ``uv.lock``, and runs the source's own ``wheel.sh``. Here the
source is an archive on disk whose ``wheel.sh`` writes a wheel of plain Python, and the index is a
directory: no test builds the real wheel, which takes minutes. Only the last test asks PyPI."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import zipfile

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = _REPO_ROOT / "scripts" / "build_recorder_wheel.py"
_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_OTHER = "f" * 40
_WHEEL = "incremental_python-0.2.1-cp313-abi3-manylinux_2_28_x86_64.whl"
_SDIST = "incremental_python-0.2.1.tar.gz"
# As the package's own does with --plain: the wheel of the version it is given, of the commit in
# INCREMENTAL_COMMIT, with a module and a package that give one revision.
_WHEEL_SH = """\
[ "$1" = --plain ] || {{ echo "wheel.sh: no --plain" >&2; exit 64; }}
mkdir -p "$2"
"{python}" - "$2" "${{MADE_COMMIT:-$INCREMENTAL_COMMIT}}" <<'EOF'
import sys, zipfile
out, commit = sys.argv[1:]
with zipfile.ZipFile(f"{{out}}/incremental_python-{version}-cp313-abi3-manylinux_2_28_x86_64.whl", "w") as wheel:
    wheel.writestr("incremental_python.py", f"def revision():\\n    return {{{{'watch': 'w', 'commit': {{commit!r}}}}}}\\n")
    wheel.writestr("incremental_watch/__init__.py", "def revision():\\n    return 'w'\\n")
EOF
"""


def _wheel_bytes(commit: str) -> bytes:
    """A wheel that the fake ``wheel.sh`` would make of ``commit``."""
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
    sha256: str | None = None,
    locked: str = _COMMIT,
    locked_directory: str = "tools/python",
    locked_version: str = "0.2.1",
    built_version: str = "0.2.1",
) -> str:
    """Write a project that pins version 0.2.1 from an archive on disk, and the archive. Return the
    archive's hash."""
    archive = tmp_path / f"{_COMMIT}.tar.gz"
    wheel_sh = _WHEEL_SH.format(python=sys.executable, version=built_version).encode()
    with tarfile.open(archive, "w:gz") as held:
        member = tarfile.TarInfo(f"legion-{_COMMIT}/tools/python/wheel.sh")
        member.size = len(wheel_sh)
        held.addfile(member, io.BytesIO(wheel_sh))
    found = hashlib.sha256(archive.read_bytes()).hexdigest()
    url = archive.as_uri()
    (tmp_path / "packages" / "pivot").mkdir(parents=True)
    (tmp_path / "packages" / "pivot" / "pyproject.toml").write_text(
        '[project]\ndependencies = ["flatten-dict>=0.4.0", "incremental-python==0.2.1"]\n'
    )
    (tmp_path / "pyproject.toml").write_text(
        "[tool.uv.sources]\n"
        + f'incremental-python = {{ url = "{url}", subdirectory = "tools/python" }}\n'
    )
    (tmp_path / "uv.lock").write_text(
        f'[[package]]\nname = "incremental-python"\nversion = "{locked_version}"\n'
        + f'source = {{ url = "{url.replace(_COMMIT, locked)}", '
        + f'subdirectory = "{locked_directory}" }}\n'
        + f'sdist = {{ hash = "sha256:{sha256 or found}" }}\n'
    )
    return found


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
    tmp_path: pathlib.Path, *args: str, index: str | None = None, made_commit: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "GITHUB_OUTPUT"}
    if made_commit is not None:
        env["MADE_COMMIT"] = made_commit
    return subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--project",
            str(tmp_path),
            *(["--index", index] if index is not None else []),
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


# ------------------------------------------------------------------------------------------------
# The build
# ------------------------------------------------------------------------------------------------


def test_the_wheel_is_built_from_the_pinned_source(tmp_path: pathlib.Path) -> None:
    _project(tmp_path)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode == 0, result.stdout + result.stderr
    assert [path.name for path in (tmp_path / "out").iterdir()] == [_WHEEL]


def test_a_wheel_of_another_commit_is_refused(tmp_path: pathlib.Path) -> None:
    _project(tmp_path)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"), made_commit=_OTHER)

    assert result.returncode != 0
    assert f"is of commit '{_OTHER}', not '{_COMMIT}'" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


def test_a_wheel_of_another_version_is_refused(tmp_path: pathlib.Path) -> None:
    _project(tmp_path, built_version="0.2.2")

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode != 0
    assert "incremental_python-0.2.2-" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


def test_a_source_with_another_hash_is_not_run(tmp_path: pathlib.Path) -> None:
    found = _project(tmp_path, sha256="0" * 64)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode != 0
    assert found in result.stderr and "0" * 64 in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "other",
    [{"locked": _OTHER}, {"locked_directory": "tools/other"}, {"locked_version": "0.2.0"}],
    ids=["another-commit", "another-folder", "another-version"],
)
def test_a_lock_of_another_source_is_refused(tmp_path: pathlib.Path, other: dict[str, str]) -> None:
    _project(tmp_path, **other)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode != 0
    assert "run `uv lock`" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------------------------------------
# What the index holds
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "published"),
    [
        pytest.param(None, "false", id="no-such-version"),
        pytest.param({_WHEEL: b"w"}, "false", id="wheels-without-the-source-package"),
        pytest.param({_WHEEL: b"w", _SDIST: b"s"}, "true", id="all-of-it"),
    ],
)
def test_the_version_is_published_once_the_index_has_its_source_package(
    tmp_path: pathlib.Path, files: dict[str, bytes] | None, published: str
) -> None:
    _project(tmp_path)
    index = _index(tmp_path, files) if files is not None else (tmp_path / "none").as_uri()
    outputs = tmp_path / "outputs"

    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "--project", str(tmp_path), "--index", index, "published"],
        capture_output=True,
        text=True,
        env={**os.environ, "GITHUB_OUTPUT": str(outputs)},
        check=False,
    )

    assert result.returncode == 0, result.stderr
    said = f"version=0.2.1\ncommit={_COMMIT}\npublished={published}\n"
    assert (result.stdout, outputs.read_text()) == (said, said)


def test_only_what_the_index_lacks_is_left_to_upload_the_source_package_last(
    tmp_path: pathlib.Path,
) -> None:
    _project(tmp_path)
    index = _index(tmp_path, {_WHEEL: b"uploaded before"})
    dist = tmp_path / "dist"
    dist.mkdir()
    others = ["incremental_python-0.2.1-cp313-abi3-macosx_11_0_arm64.whl", _SDIST]
    for name in [_WHEEL, *others]:
        (dist / name).write_bytes(b"built again")

    result = _script(tmp_path, "unpublished", str(dist), index=index)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == others
    assert sorted(path.name for path in dist.iterdir()) == others


@pytest.mark.parametrize(
    "name", ["pivot-99.0.0-py3-none-any.whl", _SDIST.replace("0.2.1", "0.2.2")]
)
def test_a_file_that_is_not_of_the_pinned_version_is_never_named_for_the_upload(
    tmp_path: pathlib.Path, name: str
) -> None:
    _project(tmp_path)
    dist = tmp_path / "dist"
    dist.mkdir()
    for one in (_WHEEL, name):
        (dist / one).write_bytes(b"built")

    result = _script(tmp_path, "unpublished", str(dist), index=_index(tmp_path, {}))

    assert result.returncode == 1 and not result.stdout, result
    assert f"{name} is no file of incremental-python 0.2.1" in result.stderr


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
