from __future__ import annotations

import fnmatch
import logging
import os
import stat
import subprocess
from typing import TYPE_CHECKING, NamedTuple, cast

import dulwich.errors
import dulwich.object_store
import dulwich.objects
import dulwich.refs
import dulwich.repo

from pivot import exceptions, project

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

logger = logging.getLogger(__name__)


class _RepoContext(NamedTuple):
    """Internal context for git operations."""

    repo: dulwich.repo.Repo
    commit: dulwich.objects.Commit
    proj_prefix: Path | None


def _find_git_root(start: Path) -> Path | None:
    """Walk up to find .git directory."""
    for parent in [start, *start.parents]:
        if (parent / ".git").exists():
            return parent
    return None


def _open_repo() -> tuple[dulwich.repo.Repo, Path, Path] | None:
    """Open git repo and return (repo, git_root, proj_root) or None.

    Raises:
        ConfigError: The repository declares a format this reader cannot read: an
            ``extensions.*`` key it does not know (``partialClone``, ``relativeWorktrees``,
            ``preciousObjects``), or a ``core.repositoryformatversion`` above 1. Git itself
            reads such a repository, so the error says that pivot cannot, rather than the
            reader's own exception. A bare pull or fetch and ``pivot status --remote`` warn and
            go on without git HEAD's locks; a command that needs git's copy of a file stops
            with this message.
    """
    proj_root = project.get_project_root()
    git_root = _find_git_root(proj_root)

    if git_root is None:
        logger.debug("No git repository found")
        return None

    try:
        repo = dulwich.repo.Repo(str(git_root))
    except dulwich.errors.NotGitRepository:
        logger.debug(f"Not a git repository: {git_root}")
        return None
    except (dulwich.repo.UnsupportedExtension, dulwich.repo.UnsupportedVersion) as e:
        raise exceptions.ConfigError(
            f"Cannot read the git history of {git_root}: {e}. Pivot reads git without running "
            + "it, and does not know that repository format."
        ) from None

    return repo, git_root, proj_root


def _get_proj_prefix(git_root: Path, proj_root: Path) -> Path | None:
    """Calculate project prefix relative to git root."""
    if proj_root == git_root:
        return None
    try:
        return proj_root.relative_to(git_root)
    except ValueError:
        return None


def _resolve_path(proj_prefix: Path | None, rel_path: str) -> str:
    """Resolve relative path accounting for project prefix."""
    return str(proj_prefix / rel_path) if proj_prefix else rel_path


def _read_blob(
    repo: dulwich.repo.Repo,
    commit: dulwich.objects.Commit,
    proj_prefix: Path | None,
    rel_path: str,
) -> bytes | None:
    """Read a single blob from commit."""
    return _read_blobs(repo, commit, proj_prefix, [rel_path]).get(rel_path)


def _read_blobs(
    repo: dulwich.repo.Repo,
    commit: dulwich.objects.Commit,
    proj_prefix: Path | None,
    rel_paths: Sequence[str],
) -> dict[str, bytes]:
    """The blob of each of ``rel_paths`` the commit holds, by that path.

    Each directory of the commit is read and parsed once, however many of ``rel_paths`` lie in
    it. The lock files of one stages directory differ only in their last component, and a
    lookup from the commit root reads every directory of the path again, the one holding them
    included: with one entry of that directory read at a time, parsing it costs as much as
    every other lookup in it put together.

    A path is left out when the commit has no such file, when its entry is no file (a
    directory, or a submodule's commit), and when the repository lacks an object on the way to
    it: a blobless or treeless clone holds only the objects of what it checked out, and this
    reader cannot fetch the rest as git does. Empty components (``d//x.txt``) are skipped."""

    def _object(sha: dulwich.objects.ObjectID) -> dulwich.objects.ShaFile | None:
        try:
            return repo[sha]
        except KeyError:
            logger.debug(f"Object not in the repository: {sha.decode()}")
            return None

    root = _object(commit.tree)
    trees: dict[str, dulwich.objects.Tree | None] = {
        "": root if isinstance(root, dulwich.objects.Tree) else None
    }

    def _tree(directory: str) -> dulwich.objects.Tree | None:
        """The tree of ``directory`` (relative to the commit root, ``/`` separated, no empty
        component); None when the commit or the repository holds no such directory."""
        if directory in trees:
            return trees[directory]
        parent, _, name = directory.rpartition("/")
        parent_tree = _tree(parent)
        found: dulwich.objects.Tree | None = None
        if parent_tree is not None:
            try:
                mode, sha = parent_tree[name.encode()]
            except KeyError:
                mode, sha = 0, None
            if sha is not None and stat.S_ISDIR(mode):
                entry = _object(sha)
                found = entry if isinstance(entry, dulwich.objects.Tree) else None
        trees[directory] = found
        return found

    result = dict[str, bytes]()
    for rel_path in rel_paths:
        full_path = _resolve_path(proj_prefix, rel_path)
        parts = [part for part in full_path.replace(os.sep, "/").split("/") if part]
        tree = _tree("/".join(parts[:-1])) if parts else None
        if tree is None:
            logger.debug(f"File not found: {full_path}")
            continue
        try:
            mode, sha = tree[parts[-1].encode()]
        except KeyError:
            logger.debug(f"File not found: {full_path}")
            continue
        if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
            logger.debug(f"Not a file: {full_path}")
            continue
        blob = _object(sha)
        if isinstance(blob, dulwich.objects.Blob):
            result[rel_path] = blob.data
    return result


def _get_head_context() -> _RepoContext | None:
    """Get repo context for HEAD commit."""
    result = _open_repo()
    if result is None:
        return None

    repo, git_root, proj_root = result

    try:
        head_sha = repo.head()
    except KeyError:
        logger.debug("No HEAD commit (empty repository?)")
        return None

    commit = repo[head_sha]
    if not isinstance(commit, dulwich.objects.Commit):
        logger.debug(f"HEAD is not a commit: {type(commit)}")
        return None

    proj_prefix = _get_proj_prefix(git_root, proj_root)
    return _RepoContext(repo=repo, commit=commit, proj_prefix=proj_prefix)


def is_git_repo_with_head() -> bool:
    """Check if we're in a git repo with a valid HEAD commit."""
    return _get_head_context() is not None


def _get_revision_context(rev: str) -> _RepoContext | None:
    """Get repo context for a specific revision."""
    result = _open_repo()
    if result is None:
        return None

    repo, git_root, proj_root = result

    commit_sha_str = _resolve_revision_with_repo(repo, rev)
    if commit_sha_str is None:
        return None

    commit_sha = commit_sha_str.encode()
    commit = repo[commit_sha]
    if not isinstance(commit, dulwich.objects.Commit):
        return None

    proj_prefix = _get_proj_prefix(git_root, proj_root)
    return _RepoContext(repo=repo, commit=commit, proj_prefix=proj_prefix)


def _dereference_to_commit(
    repo: dulwich.repo.Repo, obj: dulwich.objects.ShaFile, sha_hex: str
) -> str | None:
    """Dereference tags to get commit SHA. Returns 40-char hex string or None."""
    while isinstance(obj, dulwich.objects.Tag):
        # Tag.object[1] is 20 raw bytes, need to convert to hex for return value
        # But repo[] accepts both raw bytes and hex bytes, so use raw for lookup
        target_sha_raw = obj.object[1]
        sha_hex = target_sha_raw.hex()
        obj = repo[target_sha_raw]

    if isinstance(obj, dulwich.objects.Commit):
        return sha_hex
    return None


def _resolve_revision_with_repo(repo: dulwich.repo.Repo, rev: str) -> str | None:
    """Resolve revision using an already-open repo."""
    rev_bytes = rev.encode()

    # Try refs first (branches and tags) - this is the common case
    refs_to_try = [
        rev_bytes,
        b"refs/heads/" + rev_bytes,
        b"refs/tags/" + rev_bytes,
        b"refs/remotes/origin/" + rev_bytes,
    ]

    for ref in refs_to_try:
        try:
            # dulwich refs return 40-char hex string as bytes
            sha_bytes = repo.refs[cast("dulwich.refs.Ref", ref)]
            sha_hex = sha_bytes.decode()
            obj = repo[sha_bytes]
            result = _dereference_to_commit(repo, obj, sha_hex)
            if result is not None:
                return result
        except KeyError:
            continue

    # Try as hex SHA (full or short)
    if len(rev) >= 4 and all(c in "0123456789abcdefABCDEF" for c in rev):
        rev_lower = rev.lower()
        try:
            # object_store iteration yields 40-char hex string as bytes
            for sha_bytes in repo.object_store:
                sha_hex = sha_bytes.decode()
                if sha_hex.lower().startswith(rev_lower):
                    obj = repo[sha_bytes]
                    result = _dereference_to_commit(repo, obj, sha_hex)
                    if result is not None:
                        return result
        except (KeyError, ValueError):
            pass

    logger.debug(f"Could not resolve revision: {rev}")
    return None


def read_file_from_head(rel_path: str) -> bytes | None:
    """Read file contents from HEAD commit."""
    ctx = _get_head_context()
    if ctx is None:
        return None
    return _read_blob(ctx.repo, ctx.commit, ctx.proj_prefix, rel_path)


def read_files_from_head(rel_paths: Sequence[str]) -> dict[str, bytes]:
    """Read multiple files from HEAD commit, each directory of the commit read once."""
    if not rel_paths:
        return {}

    ctx = _get_head_context()
    if ctx is None:
        return {}

    return _read_blobs(ctx.repo, ctx.commit, ctx.proj_prefix, rel_paths)


def resolve_revision(rev: str) -> str | None:
    """Resolve git revision (SHA, branch, tag) to commit SHA.

    Returns commit SHA as 40-char hex string, or None if invalid/not found.
    """
    result = _open_repo()
    if result is None:
        return None

    repo, _git_root, _proj_root = result
    return _resolve_revision_with_repo(repo, rev)


def read_file_from_revision(rel_path: str, rev: str) -> bytes | None:
    """Read file contents from a specific git revision."""
    ctx = _get_revision_context(rev)
    if ctx is None:
        return None
    return _read_blob(ctx.repo, ctx.commit, ctx.proj_prefix, rel_path)


def read_files_from_revision(rel_paths: Sequence[str], rev: str) -> dict[str, bytes]:
    """Read multiple files from a git revision, each directory of that commit read once."""
    if not rel_paths:
        return {}

    ctx = _get_revision_context(rev)
    if ctx is None:
        return {}

    return _read_blobs(ctx.repo, ctx.commit, ctx.proj_prefix, rel_paths)


def _list_tree_files(
    repo: dulwich.repo.Repo,
    tree_sha: bytes,
    prefix: str,
    pattern: str,
) -> list[str]:
    """Recursively list files in a tree matching a glob pattern."""
    result = list[str]()
    tree = repo[tree_sha]
    if not isinstance(tree, dulwich.objects.Tree):
        return result

    for entry in tree.items():
        try:
            name = entry.path.decode()
        except UnicodeDecodeError:
            logger.debug(f"Skipping non-UTF8 filename: {entry.path!r}")
            continue

        full_path = f"{prefix}/{name}" if prefix else name

        if entry.mode & 0o40000:
            result.extend(_list_tree_files(repo, entry.sha, full_path, pattern))
        elif fnmatch.fnmatch(name, pattern):
            result.append(full_path)

    return result


def list_files_at_revision(directory: str, rev: str, pattern: str = "*") -> list[str]:
    """List files matching pattern in a directory at a git revision; empty list on error."""
    ctx = _get_revision_context(rev)
    if ctx is None:
        return []

    full_dir = _resolve_path(ctx.proj_prefix, directory)

    try:
        _mode, dir_sha = dulwich.object_store.tree_lookup_path(
            ctx.repo.__getitem__, ctx.commit.tree, full_dir.encode()
        )
    except KeyError:
        logger.debug(f"Directory not found at revision {rev}: {directory}")
        return []

    files = _list_tree_files(ctx.repo, dir_sha, "", pattern)
    return [f"{directory}/{f}" for f in files]


def in_repository(root: Path) -> bool:
    """Whether git can find a repository from ``root``: through a ``.git`` at or above it, or
    through ``GIT_DIR``. Elsewhere ``ignored_paths`` names nothing."""
    return "GIT_DIR" in os.environ or _find_git_root(root) is not None


def ignored_paths(root: Path, paths: Sequence[Path]) -> list[Path]:
    """The ``paths`` git would ignore, as ``git check-ignore`` decides from ``root``.

    A path git already tracks is not ignored. Empty when git is not installed or ``root`` is
    not in a repository: then nothing can be ignored.
    """
    if not paths:
        return []
    names = [os.fsencode(os.path.relpath(path, root)) for path in paths]
    request = b"".join(name + b"\0" for name in names)
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "--stdin", "-z"],
            cwd=root,
            input=request,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.debug("git check-ignore did not run: %s", e)
        return []
    if proc.returncode not in (0, 1):  # 128: not a repository
        return []
    ignored = {name for name in proc.stdout.split(b"\0") if name}
    return [path for path, name in zip(paths, names, strict=True) if name in ignored]
