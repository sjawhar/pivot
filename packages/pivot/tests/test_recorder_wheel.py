"""``scripts/build_recorder_wheel.py`` builds ``incremental-python`` from
``packages/incremental-python`` as the checked-out commit has it, and asks an index what it holds
of it.

The script takes the version from ``packages/pivot/pyproject.toml`` and checks it against the
crate's and ``uv.lock``, takes the folder's files from its git tree and runs the folder's own
``wheel.sh``. Here the project is a git repository whose ``wheel.sh`` writes a wheel of plain
Python, and the index is a directory: no test builds the real wheel, which takes minutes. Only the
last test asks PyPI."""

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
_SCRIPT = _REPO_ROOT / "scripts" / "build_recorder_wheel.py"
_FOLDER = "packages/incremental-python"
_OTHER = "f" * 40
_WHEEL = "incremental_python-0.2.1-cp313-abi3-manylinux_2_28_x86_64.whl"
_SDIST = "incremental_python-0.2.1.tar.gz"
# As the package's own does with --plain: the wheel of the version it is given, of the tree in
# INCREMENTAL_COMMIT, with a module and a package that give one revision.
_WHEEL_SH = """\
[ "$1" = --plain ] || {{ echo "wheel.sh: no --plain" >&2; exit 64; }}
mkdir -p "$2"
"{python}" - "$2" "${{MADE_TREE:-$INCREMENTAL_COMMIT}}" <<'EOF'
import sys, zipfile
out, tree = sys.argv[1:]
with zipfile.ZipFile(f"{{out}}/incremental_python-{version}-cp313-abi3-manylinux_2_28_x86_64.whl", "w") as wheel:
    wheel.writestr("incremental_python.py", f"def revision():\\n    return {{{{'watch': 'w', 'commit': {{tree!r}}}}}}\\n")
    wheel.writestr("incremental_watch/__init__.py", "def revision():\\n    return 'w'\\n")
EOF
"""


def _wheel_bytes(tree: str) -> bytes:
    """A wheel that the fake ``wheel.sh`` would make of ``tree``."""
    written = io.BytesIO()
    with zipfile.ZipFile(written, "w") as wheel:
        wheel.writestr(
            "incremental_python.py",
            f"def revision():\n    return {{'watch': 'w', 'commit': {tree!r}}}\n",
        )
        wheel.writestr("incremental_watch/__init__.py", "def revision():\n    return 'w'\n")
    return written.getvalue()


def _git(project: pathlib.Path, *args: str) -> str:
    ran = subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=project,
        capture_output=True,
        text=True,
        check=True,
    )
    return ran.stdout.strip()


def _project(
    tmp_path: pathlib.Path,
    *,
    source: str = "{ workspace = true, editable = false }",
    locked_source: str = f'{{ directory = "{_FOLDER}" }}',
    locked_version: str | None = None,
    crate_version: str = "0.2.1",
    built_version: str = "0.2.1",
) -> str:
    """Write and commit a project that requires version 0.2.1 of the package in its folder. Return
    the folder's git tree."""
    package = tmp_path / _FOLDER
    package.mkdir(parents=True)
    (package / "wheel.sh").write_text(
        _WHEEL_SH.format(python=sys.executable, version=built_version)
    )
    (package / "Cargo.toml").write_text(
        f'[package]\nname = "incremental-python"\nversion = "{crate_version}"\n'
    )
    (tmp_path / "packages" / "pivot").mkdir(parents=True)
    (tmp_path / "packages" / "pivot" / "pyproject.toml").write_text(
        '[project]\ndependencies = ["flatten-dict>=0.4.0", "incremental-python==0.2.1"]\n'
    )
    (tmp_path / "pyproject.toml").write_text(f"[tool.uv.sources]\nincremental-python = {source}\n")
    version = "" if locked_version is None else f'version = "{locked_version}"\n'
    (tmp_path / "uv.lock").write_text(
        f'[[package]]\nname = "incremental-python"\n{version}source = {locked_source}\n'
    )
    _git(tmp_path, "init", "--quiet")
    _git(tmp_path, "add", "--all")
    _git(tmp_path, "commit", "--quiet", "-m", "the project")
    return _git(tmp_path, "rev-parse", f"HEAD:{_FOLDER}")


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
    tmp_path: pathlib.Path, *args: str, index: str | None = None, made_tree: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "GITHUB_OUTPUT"}
    if made_tree is not None:
        env["MADE_TREE"] = made_tree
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


def test_the_wheel_is_built_from_the_folder(tmp_path: pathlib.Path) -> None:
    _project(tmp_path)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode == 0, result.stdout + result.stderr
    assert [path.name for path in (tmp_path / "out").iterdir()] == [_WHEEL]


def test_the_wheel_is_of_the_committed_folder_alone(tmp_path: pathlib.Path) -> None:
    """An edit that is not committed, and a file that git does not track, stay out of the build:
    here either would make ``wheel.sh`` fail."""
    tree = _project(tmp_path)
    (tmp_path / _FOLDER / "wheel.sh").write_text("exit 3\n")
    (tmp_path / _FOLDER / "untracked.sh").write_text("exit 4\n")

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode == 0, result.stdout + result.stderr
    with zipfile.ZipFile(tmp_path / "out" / _WHEEL) as wheel:
        assert repr(tree) in wheel.read("incremental_python.py").decode()


def test_a_wheel_of_another_tree_is_refused(tmp_path: pathlib.Path) -> None:
    tree = _project(tmp_path)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"), made_tree=_OTHER)

    assert result.returncode != 0
    assert f"is of the tree '{_OTHER}', not '{tree}'" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


def test_a_wheel_of_another_version_is_refused(tmp_path: pathlib.Path) -> None:
    _project(tmp_path, built_version="0.2.2")

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert result.returncode != 0
    assert "incremental_python-0.2.2-" in result.stderr, result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("other", "said"),
    [
        pytest.param({}, None, id="the-control"),
        pytest.param({"locked_version": "0.2.1"}, None, id="a-lock-that-names-the-version"),
        pytest.param(
            {"source": '{ url = "https://example.invalid/a.tar.gz" }'},
            "does not take incremental-python from the workspace",
            id="another-source",
        ),
        pytest.param(
            {"source": "{ workspace = true }"},
            "does not take incremental-python from the workspace",
            id="an-editable-member",
        ),
        pytest.param(
            {"crate_version": "0.2.2"}, "gives it version 0.2.2", id="another-crate-version"
        ),
        pytest.param(
            {"locked_source": '{ url = "https://example.invalid/a.tar.gz" }'},
            "run `uv lock`",
            id="a-lock-of-another-source",
        ),
        pytest.param(
            {"locked_source": f'{{ editable = "{_FOLDER}" }}'},
            "run `uv lock`",
            id="a-lock-of-the-editable-member",
        ),
        pytest.param({"locked_version": "0.2.0"}, "run `uv lock`", id="a-lock-of-another-version"),
    ],
)
def test_a_project_that_does_not_build_the_folder_it_requires_is_refused(
    tmp_path: pathlib.Path, other: dict[str, str], said: str | None
) -> None:
    _project(tmp_path, **other)

    result = _script(tmp_path, "wheel", str(tmp_path / "out"))

    assert (result.returncode != 0) is (said is not None), result.stdout + result.stderr
    if said is not None:
        assert said in result.stderr, result.stderr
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
    tree = _project(tmp_path)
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
    said = f"version=0.2.1\ntree={tree}\npublished={published}\n"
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
    ("published", "refused"),
    [
        pytest.param(None, False, id="nothing-published"),
        pytest.param("tree", False, id="the-folders-tree"),
        pytest.param("other", True, id="another-tree"),
    ],
)
def test_the_guard_refuses_a_version_that_the_index_holds_of_another_tree(
    tmp_path: pathlib.Path, published: str | None, refused: bool
) -> None:
    tree = _project(tmp_path)
    files = (
        {} if published is None else {_WHEEL: _wheel_bytes(tree if published == "tree" else _OTHER)}
    )

    result = _script(tmp_path, "guard", index=_index(tmp_path, files))

    assert (result.returncode != 0) is refused, result.stdout + result.stderr
    assert (
        f"is of the tree {_OTHER}, and {_FOLDER} is the tree {tree}" in result.stderr
    ) is refused


@pytest.mark.skipif(not os.environ.get("CI"), reason="asks PyPI; runs in CI")
def test_pypi_holds_the_pinned_version_only_of_the_folders_tree() -> None:
    """A version names one tree for ever: a change to the folder under a version that PyPI has
    would install a wheel that the tests did not run with."""
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), "guard"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr
