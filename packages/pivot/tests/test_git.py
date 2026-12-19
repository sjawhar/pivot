from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from conftest import init_git_repo
from pivot import exceptions, git, project
from tests import deep_input_support, recursion_gc_cases, recursion_gc_support

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch

    from conftest import GitRepo


# =============================================================================
# read_file_from_head Tests
# =============================================================================


def test_read_file_from_head_no_git_repo(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Returns None when not in a git repo."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    result = git.read_file_from_head("somefile.txt")

    assert result is None


def test_read_file_from_head_file_not_in_head(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Returns None when file doesn't exist in HEAD."""
    repo_path, commit = git_repo
    (repo_path / "other.txt").write_text("content")
    commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result = git.read_file_from_head("nonexistent.txt")

    assert result is None


def test_read_file_from_head_returns_content(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Returns file content from HEAD."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("committed content")
    commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result = git.read_file_from_head("file.txt")

    assert result == b"committed content"


def test_read_file_from_head_uncommitted_changes_not_visible(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """Returns committed content, not uncommitted changes."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("original content")
    commit("initial")

    # Modify file but don't commit
    (repo_path / "file.txt").write_text("modified content")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result = git.read_file_from_head("file.txt")

    assert result == b"original content"


def test_read_file_from_head_subdirectory(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Can read files in subdirectories."""
    repo_path, commit = git_repo
    (repo_path / "subdir").mkdir()
    (repo_path / "subdir" / "nested.txt").write_text("nested content")
    commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result = git.read_file_from_head("subdir/nested.txt")

    assert result == b"nested content"


def test_read_file_from_head_empty_repo(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Returns None for empty repo (no commits)."""
    init_git_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    result = git.read_file_from_head("file.txt")

    assert result is None


# =============================================================================
# read_files_from_head Tests
# =============================================================================


def test_read_files_from_head_empty_list(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Returns empty dict for empty path list."""
    init_git_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    result = git.read_files_from_head([])

    assert result == {}


def test_read_files_from_head_multiple_files(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Returns content for multiple files."""
    repo_path, commit = git_repo
    (repo_path / "file1.txt").write_text("content1")
    (repo_path / "file2.txt").write_text("content2")
    commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result = git.read_files_from_head(["file1.txt", "file2.txt", "missing.txt"])

    assert result == {"file1.txt": b"content1", "file2.txt": b"content2"}


def test_read_files_from_head_no_git_repo(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Returns empty dict when not in a git repo."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    result = git.read_files_from_head(["file.txt"])

    assert result == {}


# =============================================================================
# resolve_revision Tests
# =============================================================================


def test_resolve_revision_no_git_repo(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Returns None when not in a git repo."""
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    result = git.resolve_revision("HEAD")

    assert result is None


def test_resolve_revision_with_branch(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Resolves branch name to commit SHA."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("content")
    expected_sha = commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    sha = git.resolve_revision("master")
    # master might be main on some systems, try both
    if sha is None:
        sha = git.resolve_revision("main")

    assert sha is not None
    assert sha == expected_sha


def test_resolve_revision_with_short_sha(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Resolves short SHA prefix to full commit SHA."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("content")
    full_sha = commit("initial")
    short_sha = full_sha[:7]

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    sha = git.resolve_revision(short_sha)

    assert sha is not None
    assert sha == full_sha


def test_resolve_revision_invalid(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Returns None for invalid revision."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("content")
    commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result = git.resolve_revision("nonexistent-branch")

    assert result is None


# =============================================================================
# read_file_from_revision Tests
# =============================================================================


def test_read_file_from_revision_returns_content(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """Returns file content from specified revision."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("original content")
    first_sha = commit("first")[:7]

    # Make second commit with modified content
    (repo_path / "file.txt").write_text("modified content")
    commit("second")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    # Read from first commit
    content = git.read_file_from_revision("file.txt", first_sha)

    assert content == b"original content"


def test_read_file_from_revision_file_not_found(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """Returns None when file doesn't exist at revision."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("content")
    sha = commit("initial")[:7]

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    content = git.read_file_from_revision("nonexistent.txt", sha)

    assert content is None


def _blobless_clone(git_repo: GitRepo, tmp_path: Path) -> tuple[Path, str]:
    """A blobless clone (``--filter=blob:none``) of a repository whose ``file.txt`` changed in
    its second commit, and the first commit's SHA: the clone holds only the blobs it checked
    out, so ``file.txt`` at the first commit is an object it lacks."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("original content")
    first_sha = commit("first")
    (repo_path / "file.txt").write_text("modified content")
    commit("second")
    subprocess.run(["git", "config", "uploadpack.allowFilter", "true"], cwd=repo_path, check=True)
    clone = tmp_path / "blobless"
    subprocess.run(
        ["git", "clone", "-q", "--filter=blob:none", f"file://{repo_path}", str(clone)],
        check=True,
    )
    missing = subprocess.run(
        ["git", "rev-list", "--objects", "--missing=print", "--all"],
        cwd=clone,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert any(line.startswith("?") for line in missing.splitlines()), "no object is missing"
    return clone, first_sha


def test_read_file_from_revision_is_none_for_a_blob_a_blobless_clone_lacks(
    git_repo: GitRepo, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """In a blobless clone the first commit's ``file.txt`` is an object the clone lacks: it
    reads as not found, as a path the commit lacks does, and HEAD's copy still reads."""
    clone, first_sha = _blobless_clone(git_repo, tmp_path)
    monkeypatch.setattr(project, "_project_root_cache", clone)

    assert git.read_file_from_revision("file.txt", first_sha) is None
    assert git.read_file_from_head("file.txt") == b"modified content"


def test_read_file_from_head_is_none_for_a_submodule_path(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """A submodule's entry names a commit of another repository, which this one does not
    hold: it is no file, so it reads as not found, beside a file that reads."""
    repo_path, _commit = git_repo
    (repo_path / "file.txt").write_text("content")
    for args in (
        ["git", "add", "file.txt"],
        ["git", "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},sub"],
        # not the fixture's commit: its `git add .` stages the removal of `sub`, absent on disk
        ["git", "commit", "-qm", "with a submodule"],
    ):
        subprocess.run(args, cwd=repo_path, check=True, capture_output=True)
    tree = subprocess.run(
        ["git", "ls-tree", "HEAD"], cwd=repo_path, check=True, capture_output=True, text=True
    ).stdout
    assert "160000 commit" in tree, tree
    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    assert git.read_file_from_head("sub") is None
    assert git.read_files_from_head(["sub", "file.txt"]) == {"file.txt": b"content"}


def test_read_file_from_revision_invalid_rev(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    """Returns None for invalid revision."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("content")
    commit("initial")

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    content = git.read_file_from_revision("file.txt", "invalid-rev")

    assert content is None


def test_read_file_at_commit_names_the_commit_its_revision_resolved_to(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """The file's contents at a revision come with the commit that revision named when it was
    read: HEAD's commit, a short SHA's and a whole SHA's commit, the commit for a file it does not
    hold, and nothing for a revision that names no commit. The batch read answers the same."""
    repo_path, commit = git_repo
    (repo_path / "file.txt").write_text("original content")
    first = commit("first")
    (repo_path / "file.txt").write_text("modified content")
    second = commit("second")
    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    assert git.read_file_at_commit("file.txt", "HEAD") == (b"modified content", second)
    assert git.read_file_at_commit("file.txt", first[:7]) == (b"original content", first)
    assert git.read_file_at_commit("file.txt", first) == (b"original content", first)
    assert git.read_file_at_commit("absent.txt", "HEAD") == (None, second)
    assert git.read_file_at_commit("file.txt", "invalid-rev") == (None, None)
    assert git.read_files_at_commit(["file.txt", "absent.txt"], first) == (
        {"file.txt": b"original content"},
        first,
    )
    assert git.read_files_at_commit(["file.txt"], "0" * 40) == ({}, None)


# =============================================================================
# read_files_from_revision Tests
# =============================================================================


def test_read_files_from_revision_multiple_files(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    """Returns content for multiple files from revision."""
    repo_path, commit = git_repo
    (repo_path / "file1.txt").write_text("content1")
    (repo_path / "file2.txt").write_text("content2")
    sha = commit("initial")[:7]

    monkeypatch.setattr(project, "_project_root_cache", repo_path)

    result_files = git.read_files_from_revision(["file1.txt", "file2.txt", "missing.txt"], sha)

    assert result_files == {"file1.txt": b"content1", "file2.txt": b"content2"}


def test_read_files_from_revision_empty_list(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Returns empty dict for empty path list."""
    init_git_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)

    result = git.read_files_from_revision([], "HEAD")

    assert result == {}


def test_read_blobs_deep_tree_refuses_by_name(git_repo: GitRepo, monkeypatch: MonkeyPatch) -> None:
    root, _ = git_repo
    monkeypatch.setattr(project, "_project_root_cache", root)
    path = recursion_gc_cases._helper_storage_git_tree(root, 1200)
    before = recursion_gc_cases._helper_storage_snapshot(root)
    with pytest.raises(exceptions.PivotError) as error:
        git.read_file_from_revision(path, "HEAD")
    assert str(error.value) == f"Git path '{path}' is nested too deep to read"
    deep_input_support.assert_no_generic_report(str(error.value))
    assert recursion_gc_cases._helper_storage_snapshot(root) == before


def test_read_blobs_stack_allowed_tree_keeps_blob(
    git_repo: GitRepo, monkeypatch: MonkeyPatch
) -> None:
    root, _ = git_repo
    monkeypatch.setattr(project, "_project_root_cache", root)
    depth = sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 60
    path = recursion_gc_cases._helper_storage_git_tree(root, depth)
    assert git.read_file_from_revision(path, "HEAD") == b"keep"
