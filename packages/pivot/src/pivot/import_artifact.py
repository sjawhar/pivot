from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import pathlib
import shlex
import stat
import tempfile
from typing import TYPE_CHECKING, TypedDict, cast

import yaml

from pivot import config, discovery, display, exceptions, gc_guard, project, read_warnings, types
from pivot.config import io as config_io
from pivot.remote import config as remote_config
from pivot.remote import git_archive, github, protocol
from pivot.storage import cache, listing, ownership, regular_file, state, track
from pivot.storage import lock as storage_lock

# aiohttp loads only for a request: pivot.status imports this module, and a project module that
# shadows one of aiohttp's own imports (calendar, email) must fail only a command that fetches
if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import aiohttp

    from pivot.types import OutEntry

logger = logging.getLogger(__name__)


class ResolvedImport(TypedDict):
    stage: str
    path: str
    hash: str
    size: int
    isexec: bool  # the source file's owner execute bit
    remote_url: str
    rev_lock: str


class ImportResult(TypedDict):
    pvt_path: str
    data_path: str
    downloaded: bool


async def _download_verified(
    remote_url: str, file_hash: str, data_path: pathlib.Path, *, executable: bool
) -> int:
    """Download ``file_hash`` to ``data_path`` only if its content matches; return its size.

    The file is downloaded to a temp file in the destination directory and moved over
    ``data_path`` with the owner execute bit ``executable`` after its hash is checked, so a
    corrupt remote copy leaves any existing file (the last good import) untouched. Its hash is
    recorded in the StateDB at the stat the move gave it (``cache.stat_in_place``), so a write
    after the move is not recorded as it.
    """
    with _temp_file_beside(data_path) as tmp_path:
        await protocol.open_remote(remote_url).download_file(file_hash, tmp_path)
        cache.predate(tmp_path)
        actual_hash, tmp_stat = cache.hash_file(tmp_path)
        if actual_hash != file_hash:
            raise exceptions.RemoteError(f"Hash mismatch: expected {file_hash}, got {actual_hash}")
        _place_with_bit(tmp_path, tmp_stat.st_mode, data_path, executable)
        placed = cache.stat_in_place(data_path, tmp_stat)
    state.save_file_hashes(config.locate_state_dir(), [(data_path, placed, file_hash)], create=True)
    return tmp_stat.st_size


@contextlib.contextmanager
def _temp_file_beside(data_path: pathlib.Path) -> Iterator[pathlib.Path]:
    """An empty temp file in ``data_path``'s directory, removed on exit unless it was moved."""
    fd, tmp_name = tempfile.mkstemp(
        dir=data_path.parent, prefix=f".{data_path.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        yield tmp_path
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()


def _mode_with_bit(mode: int, executable: bool) -> int:
    """The permission bits of ``mode`` with the owner execute bit set to ``executable``."""
    kept = stat.S_IMODE(mode)
    return kept | stat.S_IXUSR if executable else kept & ~stat.S_IXUSR


def _place_with_bit(
    tmp_path: pathlib.Path, mode: int, data_path: pathlib.Path, executable: bool
) -> None:
    """Move the complete file ``tmp_path``, whose mode is ``mode``, over ``data_path``, with its
    owner execute bit set to ``executable`` and its other bits kept."""
    os.chmod(tmp_path, _mode_with_bit(mode, executable))
    os.replace(tmp_path, data_path)


def _give_bit(data_path: pathlib.Path, data_stat: os.stat_result, executable: bool) -> None:
    """Give the imported file at ``data_path``, whose stat is ``data_stat``, the owner execute
    bit ``executable``, its other bits kept. A regular file with one link is chmodded in place;
    a symlink, or a file with more links (a hardlink to a cache object, whose mode never
    changes), is replaced with a copy of its bytes."""
    link_stat = data_path.lstat()
    if stat.S_ISREG(link_stat.st_mode) and link_stat.st_nlink == 1:
        os.chmod(data_path, _mode_with_bit(data_stat.st_mode, executable))
        return
    with _temp_file_beside(data_path) as tmp_path:
        # The copy takes data_path's mode (shutil.copystat), the mode data_stat holds
        regular_file.copy_regular_file(data_path, tmp_path)
        _place_with_bit(tmp_path, data_stat.st_mode, data_path, executable)


def _maybe_token(repo_url: str, token: str | None) -> str | None:
    if token is not None:
        return token
    if github.is_github_url(repo_url):
        return github.get_token()
    return None


async def _run_blocking[T](func: Callable[..., T], *args: object) -> T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args))


async def _read_remote_file(
    repo_url: str,
    path: str,
    rev: str,
    token: str | None,
    *,
    session: aiohttp.ClientSession | None = None,
) -> bytes | None:
    if github.is_github_url(repo_url):
        owner, repo = github.parse_github_url(repo_url)
        return await github.read_file(
            owner, repo, path, rev, _maybe_token(repo_url, token), session=session
        )
    return await _run_blocking(git_archive.read_file_from_remote_repo, repo_url, path, rev)


async def _resolve_ref(
    repo_url: str,
    ref: str,
    token: str | None,
    *,
    session: aiohttp.ClientSession | None = None,
) -> str | None:
    if github.is_github_url(repo_url):
        owner, repo = github.parse_github_url(repo_url)
        return await github.resolve_ref(
            owner, repo, ref, _maybe_token(repo_url, token), session=session
        )
    return await _run_blocking(git_archive.resolve_ref_from_remote_repo, repo_url, ref)


# The source repository's config file, which names its remotes and its state directory.
_SOURCE_CONFIG = ".pivot/config.yaml"


def _source_file(repo_url: str, path: str) -> str:
    """The file at ``path`` of the source ``repo_url``, as its warnings name it, keyed on the
    commit an import read it at (``read_warnings.warn_once_at_commit``): a file at a commit
    never changes, so each warning is given once per process, however many imports of the
    source at that commit read it, as `pivot update` makes of every .pvt."""
    return f"{path} of {repo_url}"


def _warn_source_file(repo_url: str, rev: str, path: str, message: str) -> None:
    read_warnings.warn_once_at_commit(logger, _source_file(repo_url, path), rev, message)


async def read_remote_config(
    repo_url: str,
    rev: str,
    token: str | None,
    *,
    session: aiohttp.ClientSession | None = None,
) -> tuple[str, dict[str, object]]:
    raw = await _read_remote_file(repo_url, _SOURCE_CONFIG, rev, token, session=session)
    if raw is None:
        raise exceptions.RemoteError("Remote repo is missing .pivot/config.yaml")

    try:
        data = config_io.parse_config_yaml(
            raw, "remote config", path=_source_file(repo_url, _SOURCE_CONFIG), commit=rev
        )
    except exceptions.ConfigError as e:
        raise exceptions.RemoteError(str(e)) from e

    if not isinstance(data, dict):
        raise exceptions.RemoteError("Remote config is not a mapping")

    config_data = cast("dict[str, object]", data)
    return _default_remote_url(repo_url, rev, config_data), config_data


def _default_remote_url(repo_url: str, rev: str, config_data: dict[str, object]) -> str:
    """Read and validate only the source's chosen remote, refusing non-text values."""
    remotes_raw = config_data.get("remotes")
    if not isinstance(remotes_raw, dict) or not remotes_raw:
        raise exceptions.RemoteError("Remote config has no remotes")

    remotes_data = cast("dict[object, object]", remotes_raw)

    default_remote = config_data.get("default_remote")
    if default_remote is not None and not isinstance(default_remote, str):
        # Warn-first: the source config is a saved input outside this repo.
        _warn_source_file(
            repo_url,
            rev,
            _SOURCE_CONFIG,
            f"Remote config default_remote in {repo_url} must be a remote name, got "
            + f"{display.remote_value_kind(default_remote)}; ignoring it",
        )
        default_remote = None
    if not default_remote:
        if len(remotes_data) != 1:
            raise exceptions.RemoteError("Remote config has multiple remotes but no default_remote")
        value = next(iter(remotes_data.values()))
    else:
        if default_remote not in remotes_data:
            raise exceptions.RemoteError(
                f"Default remote '{display.redact_remote_name(default_remote)}' not found in config"
            )
        value = remotes_data[default_remote]

    _ = remote_config.validate_remote_value(value)
    # Round-trip YAML scalar subclasses are not supported by the safe .pvt sidecar dumper.
    url = str.__str__(cast("str", value))
    logger.info("Using source remote: %s", url)
    return url


def _warn_source_state_dir_ignored(repo_url: str, rev: str, problem: str) -> None:
    """Report a source core.state_dir that cannot be used; the import reads .pivot."""
    _warn_source_file(
        repo_url,
        rev,
        _SOURCE_CONFIG,
        f"Ignoring core.state_dir in .pivot/config.yaml of {repo_url}: {problem}; "
        + "reading its locks from the default .pivot",
    )


def _normalized_source_state_dir(state_dir: object) -> str | None:
    """Return state_dir as a normalized path inside the source repo, or None when invalid."""
    if (
        not isinstance(state_dir, str)
        or not state_dir
        or pathlib.PurePosixPath(state_dir).is_absolute()
    ):
        return None
    normalized_parts = list[str]()
    for part in pathlib.PurePosixPath(state_dir).parts:
        if part in {"", "."}:
            continue
        if part == "..":
            if not normalized_parts:
                return None
            normalized_parts.pop()
        else:
            normalized_parts.append(part)
    return pathlib.PurePosixPath(*normalized_parts).as_posix()


def _remote_state_dir(repo_url: str, rev: str, config_data: dict[str, object]) -> str:
    """Return the source's normalized state path, with invalid values falling back to .pivot;
    ``config_data`` is the source config at commit ``rev``."""
    core = config_data.get("core")
    if not isinstance(core, dict):
        return ".pivot"
    state_dir = cast("dict[str, object]", core).get("state_dir")
    if state_dir is None:
        return ".pivot"
    normalized = _normalized_source_state_dir(state_dir)
    if normalized is None:
        shown = (
            f"{state_dir!r}" if isinstance(state_dir, str) else display.remote_value_kind(state_dir)
        )
        _warn_source_state_dir_ignored(repo_url, rev, f"{shown} is not a path inside the repo")
        return ".pivot"
    return normalized


async def _source_state_dir(repo_url: str, rev: str, config_data: dict[str, object]) -> str:
    """Return the source state dir, rejecting a local source's symlinked directory."""
    source_state_dir = _remote_state_dir(repo_url, rev, config_data)
    if source_state_dir in {".", ".pivot"} or github.is_github_url(repo_url):
        return source_state_dir
    if await _run_blocking(
        git_archive.path_is_symlink_from_remote_repo, repo_url, source_state_dir, rev
    ):
        _warn_source_state_dir_ignored(repo_url, rev, f"{source_state_dir!r} is a symlink")
        return ".pivot"
    return source_state_dir


async def _list_github_lock_paths(
    owner: str,
    repo: str,
    directory: str,
    rev: str,
    token: str | None,
    session: aiohttp.ClientSession | None,
) -> list[str] | None:
    """List lock files under directory, relative to it, descending into pipeline dirs.

    The contents API lists a single level, and pipeline-prefixed stage names
    (``smoke/total``) keep their lock files in subdirectories.
    """
    entries = await github.list_directory(owner, repo, directory, rev, token, session=session)
    if entries is None:
        return None
    lock_paths = [
        entry["name"]
        for entry in entries
        if entry["type"] == "file" and entry["name"].endswith(".lock")
    ]
    subdirs = [entry["name"] for entry in entries if entry["type"] == "dir"]
    nested = await asyncio.gather(
        *[
            _list_github_lock_paths(owner, repo, f"{directory}/{d}", rev, token, session)
            for d in subdirs
        ]
    )
    for subdir, sub_paths in zip(subdirs, nested, strict=True):
        if sub_paths is not None:
            lock_paths.extend(f"{subdir}/{p}" for p in sub_paths)
    return lock_paths


async def _try_list_remote_lock_files(
    repo_url: str,
    rev: str,
    token: str | None,
    stages_dir: str,
    *,
    session: aiohttp.ClientSession | None = None,
) -> list[str] | None:
    if github.is_github_url(repo_url):
        owner, repo = github.parse_github_url(repo_url)
        entries = await _list_github_lock_paths(
            owner, repo, stages_dir, rev, _maybe_token(repo_url, token), session
        )
    else:
        entries = await _run_blocking(
            git_archive.list_directory_from_remote_repo,
            repo_url,
            stages_dir,
            rev,
        )

    if entries is None:
        return None

    stage_names = [entry.removesuffix(".lock") for entry in entries if entry.endswith(".lock")]
    if not stage_names:
        raise exceptions.RemoteError("Remote repo has no lock files")
    return stage_names


async def list_remote_lock_files(
    repo_url: str,
    rev: str,
    token: str | None,
    stages_dir: str,
    *,
    session: aiohttp.ClientSession | None = None,
) -> list[str]:
    """List source lock files, reporting a missing stages directory."""
    stage_names = await _try_list_remote_lock_files(
        repo_url, rev, token, stages_dir, session=session
    )
    if stage_names is None:
        raise exceptions.RemoteError(f"Remote repo has no {stages_dir} directory")
    return stage_names


async def read_remote_lock_file(
    repo_url: str,
    stage_name: str,
    rev: str,
    token: str | None,
    stages_dir: str,
    *,
    session: aiohttp.ClientSession | None = None,
) -> storage_lock.CommittedLock | None:
    """Read a remote stage lock, retaining its listing-bearing historical representation. A lock
    that cannot be used is warned about once per process (``_warn_source_file``)."""
    path = f"{stages_dir}/{stage_name}.lock"
    raw = await _read_remote_file(repo_url, path, rev, token, session=session)
    if raw is None:
        return None
    # Parsed here, not in a helper function: a frame between this coroutine and the walk would
    # lower the deepest YAML the base accepts.
    try:
        with gc_guard.pause_gc():
            data = cast("object", yaml.safe_load(raw))
    except yaml.YAMLError:
        _warn_source_file(
            repo_url, rev, path, f"Failed to parse lock file for stage '{stage_name}'"
        )
        return None
    except RecursionError:
        _warn_source_file(
            repo_url,
            rev,
            path,
            f"Failed to parse lock file '{path}' for stage '{stage_name}': YAML is nested too deep",
        )
        return None
    parsed = storage_lock.parse_committed(data)
    if not isinstance(parsed, storage_lock.CommittedLock):
        _warn_source_file(
            repo_url, rev, path, f"Invalid lock file structure for stage '{stage_name}'"
        )
        return None
    return parsed


def _entry_size(entry: OutEntry, identity: str, repo_url: str, rev: str, lock_path: str) -> int:
    """The size ``entry`` of the lock at ``lock_path`` of the source ``repo_url`` at commit
    ``rev`` records, 0 for an entry that records none, warned about once per process
    (``_warn_source_file``)."""
    if "size" in entry:
        return int(entry["size"])
    _warn_source_file(repo_url, rev, lock_path, f"Lock entry '{identity}' has no size information")
    return 0


def _directory_file_relpath(identity: types.ArtifactIdentity, path: str) -> str | None:
    """The path of the file ``path`` names inside directory output ``identity``, or None."""
    prefix = (
        f"{identity.producer}:" if identity.key is None else f"{identity.producer}:{identity.key}/"
    )
    return path.removeprefix(prefix) if path.startswith(prefix) and path != prefix else None


async def _read_remote_listing(
    repo_url: str,
    identity: types.ArtifactIdentity,
    record: types.DirHash,
    rev: str,
    token: str | None,
    stages_dir: str,
    *,
    session: aiohttp.ClientSession | None = None,
) -> listing.DirListing | None:
    """A remote directory output's committed listing file, checked against its lock's
    ``record``; None when the repository has no such file."""
    rel_path = listing.output_listing_path(pathlib.Path(stages_dir), identity).as_posix()
    raw = await _read_remote_file(repo_url, rel_path, rev, token, session=session)
    if raw is None:
        return None
    source = f"{rel_path} at {rev}"
    return listing.parse(listing.check(raw, record, source), record, source)


def _renamed_message(old_name: str, directory: str, relpath: str, new_name: str) -> str:
    return (
        f"'{old_name}' is the old name of file '{relpath}' of directory output "
        + f"'{directory}'; it is now '{new_name}'"
    )


def _refuse_old_directory_file_name(
    pvt_path: pathlib.Path, source: track.ImportSource, rev: str
) -> None:
    """Refuse an import recorded as ``stage/path``, the name of a file of a directory output
    before it became ``stage:path``; the error gives the command that re-imports it."""
    prefix = f"{source['stage']}/"
    if not source["path"].startswith(prefix):
        return
    relpath = source["path"].removeprefix(prefix)
    new_name = types.identity_key(
        types.directory_file_identity(types.ArtifactIdentity(source["stage"], None), relpath)
    )
    out = project.to_relative_path(track.get_data_path(pvt_path))
    command = shlex.join(
        ["pivot", "import", source["repo"], new_name, "--rev", rev, "--out", out, "--force"]
    )
    raise exceptions.PivotError(
        _renamed_message(source["path"], source["stage"], relpath, new_name)
        + f". Re-import it: {command}"
    )


async def resolve_remote_path(
    repo_url: str,
    path: str,
    rev: str,
    token: str | None,
) -> ResolvedImport:
    import aiohttp

    async with aiohttp.ClientSession() as session:
        return await _resolve_remote_path_with_session(repo_url, path, rev, token, session)


async def _resolve_remote_path_with_session(
    repo_url: str,
    path: str,
    rev: str,
    token: str | None,
    session: aiohttp.ClientSession,
) -> ResolvedImport:
    gh_session = session if github.is_github_url(repo_url) else None
    rev_lock = await _resolve_ref(repo_url, rev, token, session=gh_session)
    if rev_lock is None:
        raise exceptions.RemoteError(f"Unable to resolve ref '{rev}'")

    remote_url, config_data = await read_remote_config(
        repo_url, rev_lock, token, session=gh_session
    )
    source_state_dir = await _source_state_dir(repo_url, rev_lock, config_data)
    stages_dir = "stages" if source_state_dir == "." else f"{source_state_dir}/stages"

    # Older source revisions keep locks in .pivot even after core.state_dir changed.
    stage_names = await _try_list_remote_lock_files(
        repo_url, rev_lock, token, stages_dir, session=gh_session
    )
    if stage_names is None and stages_dir != ".pivot/stages":
        _warn_source_state_dir_ignored(
            repo_url, rev_lock, f"{stages_dir!r} cannot be read at revision {rev_lock}"
        )
        stages_dir = ".pivot/stages"
        stage_names = await list_remote_lock_files(
            repo_url, rev_lock, token, stages_dir, session=gh_session
        )
    elif stage_names is None:
        raise exceptions.RemoteError(f"Remote repo has no {stages_dir} directory")
    lock_datas = await asyncio.gather(
        *[
            read_remote_lock_file(repo_url, stage, rev_lock, token, stages_dir, session=gh_session)
            for stage in stage_names
        ]
    )

    matches = list[ResolvedImport]()
    available = set[str]()
    renamed: str | None = None

    for stage, committed in zip(stage_names, lock_datas, strict=True):
        if committed is None:
            continue
        for entry in committed.data["outs"]:
            entry_identity = types.ArtifactIdentity(stage, entry["key"])
            identity = types.identity_key(entry_identity)
            hash_info = storage_lock.entry_hash_info(entry)
            available.add(identity)

            if identity == path:
                if "nfiles" in hash_info:
                    file_example = types.identity_key(
                        types.directory_file_identity(entry_identity, "{filename}")
                    )
                    message = (
                        "Cannot import directory output "
                        + f"'{path}'. Import individual files instead, "
                        + f"e.g., '{file_example}'"
                    )
                    raise exceptions.PivotError(message)
                matches.append(
                    ResolvedImport(
                        stage=stage,
                        path=path,
                        hash=entry["hash"],
                        size=_entry_size(
                            entry, identity, repo_url, rev_lock, f"{stages_dir}/{stage}.lock"
                        ),
                        # A source lock written before Pivot recorded the bit imports a file
                        # that is not executable
                        isexec=bool(hash_info["isexec"]),
                        remote_url=remote_url,
                        rev_lock=rev_lock,
                    )
                )
                continue
            if not types.is_dir_hash(hash_info):
                continue

            # One file of a directory output, read from the directory's committed listing; a
            # path of the old form `stage/relpath` is named in a rename message.
            relpath = _directory_file_relpath(entry_identity, path)
            old_relpath = (
                path.removeprefix(f"{identity}/") if path.startswith(f"{identity}/") else None
            )
            if relpath is None and old_relpath is None:
                continue
            members = committed.listings.get(entry["key"]) or await _read_remote_listing(
                repo_url,
                entry_identity,
                hash_info,
                rev_lock,
                token,
                stages_dir,
                session=gh_session,
            )
            if members is None:
                raise exceptions.ListingMissingError(
                    f"Cannot import {path!r}: remote directory output {identity!r} has no "
                    + "committed listing file"
                )
            for member in members["files"]:
                full_path = types.identity_key(
                    types.directory_file_identity(entry_identity, member["relpath"])
                )
                available.add(full_path)
                if member["relpath"] == relpath:
                    matches.append(
                        ResolvedImport(
                            stage=stage,
                            path=path,
                            hash=member["hash"],
                            size=int(member["size"]),
                            isexec=member["isexec"],
                            remote_url=remote_url,
                            rev_lock=rev_lock,
                        )
                    )
                elif member["relpath"] == old_relpath:
                    renamed = _renamed_message(path, identity, member["relpath"], full_path)

    if not matches and renamed is not None:
        raise exceptions.PivotError(renamed)

    if not matches:
        max_shown = 10
        sorted_available = sorted(available)
        if len(sorted_available) > max_shown:
            shown = ", ".join(sorted_available[:max_shown])
            available_list = f"{shown} (and {len(sorted_available) - max_shown} more)"
        elif sorted_available:
            available_list = ", ".join(sorted_available)
        else:
            available_list = "(none)"
        raise exceptions.PivotError(
            f"Artifact '{path}' not found in remote outputs. Available outputs: {available_list}"
        )

    if len(matches) > 1:
        stages = ", ".join(sorted({match["stage"] for match in matches}))
        raise exceptions.PivotError(
            f"'{path}' names more than one output (of stage {stages}); "
            + "the source pipeline must rename one"
        )

    return matches[0]


async def import_artifact(
    repo_url: str,
    path: str,
    *,
    rev: str = "main",
    out: str | None = None,
    force: bool = False,
    no_download: bool = False,
    project_root: pathlib.Path | None = None,
) -> ImportResult:
    if project_root is None:
        project_root = project.get_project_root()

    dest = out if out is not None else path.replace(":", "/")
    data_path = project.normalize_path(dest, base=project_root)
    # Before anything is fetched or written: the target and its .pvt would sit in a cache kept
    # out of git as a whole.
    config.refuse_workspace_paths_in_cache([("the pivot import target", data_path)], project_root)
    resolved = await resolve_remote_path(repo_url, path, rev, None)
    if not data_path.is_relative_to(project_root.absolute()):
        raise exceptions.PivotError(
            f"Import destination must be within project root. Got: {data_path}"
        )
    pvt_path = track.get_pvt_path(data_path)

    if data_path.exists() and not force:
        raise exceptions.PivotError(f"'{data_path}' already exists. Use --force to overwrite.")
    if pvt_path.exists() and not force:
        raise exceptions.PivotError(f"'{pvt_path}' already exists. Use --force to overwrite.")

    # Any pipeline's output, loaded or not: running it would remove the import and its sidecar
    overlap = ownership.find_declared_overlap(
        data_path, discovery.declared_outputs(project_root).outputs, project_root
    )
    shown = project.relative_within(data_path, project_root) or data_path
    if overlap is not None:
        if not pvt_path.exists():
            raise exceptions.OutputOwnershipError(
                f"Cannot import to '{shown}': {overlap}, and that stage replaces its output "
                + "when it runs. Import to a path outside every stage output (for example under "
                + "data/raw/)."
            )
        # An import made there before this check existed: update it, and warn, as status does
        logger.warning(
            "'%s' was imported inside a stage output: %s. Move it and its .pvt sidecar outside "
            + "every stage output (for example under data/raw/); until then Pivot refuses to "
            + "replace that output.",
            shown,
            overlap,
        )

    if force and data_path.exists() and data_path.is_dir():
        raise exceptions.PivotError("Cannot overwrite directory with import")

    config.make_dirs(pvt_path.parent)
    config.make_dirs(data_path.parent)

    downloaded = False
    file_size = resolved["size"]
    if not no_download:
        file_size = await _download_verified(
            resolved["remote_url"], resolved["hash"], data_path, executable=resolved["isexec"]
        )
        downloaded = True

    source = track.ImportSource(
        repo=repo_url,
        rev=rev,
        rev_lock=resolved["rev_lock"],
        stage=resolved["stage"],
        path=resolved["path"],
        remote=resolved["remote_url"],
    )
    pvt_data = track.PvtData(
        path=data_path.name,
        hash=resolved["hash"],
        size=file_size,
        isexec=resolved["isexec"],
        source=source,
    )

    track.write_pvt_file(pvt_path, pvt_data)

    return ImportResult(
        pvt_path=str(pvt_path),
        data_path=str(data_path),
        downloaded=downloaded,
    )


class UpdateCheck(TypedDict):
    available: bool
    current_rev: str
    latest_rev: str


class UpdateResult(TypedDict):
    downloaded: bool
    metadata_updated: bool
    updated: bool
    old_rev: str
    new_rev: str
    path: str


async def check_for_update(pvt_path: pathlib.Path, pvt_data: track.PvtData) -> UpdateCheck:
    """Check if import has updates. Resolves current ref, compares to rev_lock."""
    if "source" not in pvt_data:
        raise exceptions.PivotError("Not an import")
    source = pvt_data["source"]
    _refuse_old_directory_file_name(pvt_path, source, source["rev"])
    rev_lock = await _resolve_ref(source["repo"], source["rev"], None)
    if rev_lock is None:
        raise exceptions.RemoteError(f"Cannot resolve ref '{source['rev']}' from {source['repo']}")
    return UpdateCheck(
        available=rev_lock != source["rev_lock"],
        current_rev=source["rev_lock"],
        latest_rev=rev_lock,
    )


async def update_import(pvt_path: pathlib.Path, *, new_rev: str | None = None) -> UpdateResult:
    """Update an imported artifact. Re-resolves ref, re-downloads if hash changed, and gives the
    file the source's executable bit when only that bit changed."""
    pvt_data = track.read_pvt_file(pvt_path)
    if pvt_data is None:
        raise exceptions.PivotError(f"Invalid .pvt file: {pvt_path}")
    if "source" not in pvt_data:
        raise exceptions.PivotError(f"Not an import: {pvt_path}")

    source = pvt_data["source"]
    rev = new_rev if new_rev is not None else source["rev"]
    old_rev = source["rev_lock"]
    _refuse_old_directory_file_name(pvt_path, source, rev)

    # Re-resolve at new/current rev
    resolved = await resolve_remote_path(source["repo"], source["path"], rev, None)

    downloaded = False
    data_path = track.get_data_path(pvt_path)
    # A .pvt written before Pivot recorded the bit reads as not executable (pvt_to_hash_info)
    record_changed = track.pvt_to_hash_info(pvt_data) != types.FileHash(
        hash=resolved["hash"], isexec=resolved["isexec"]
    )
    need_download = resolved["hash"] != pvt_data["hash"] or not data_path.exists()

    file_size = resolved["size"]
    if need_download:
        file_size = await _download_verified(
            resolved["remote_url"], resolved["hash"], data_path, executable=resolved["isexec"]
        )
        downloaded = True
    elif data_path.exists():
        data_stat = data_path.stat()
        file_size = data_stat.st_size
        # Only the source's bit changed: the file keeps its bytes and takes that bit
        if record_changed and bool(data_stat.st_mode & stat.S_IXUSR) != resolved["isexec"]:
            _give_bit(data_path, data_stat, resolved["isexec"])

    metadata_changed = resolved["rev_lock"] != old_rev or record_changed or rev != source["rev"]
    if metadata_changed:
        new_source = track.ImportSource(
            repo=source["repo"],
            rev=rev,
            rev_lock=resolved["rev_lock"],
            stage=resolved["stage"],
            path=resolved["path"],
            remote=resolved["remote_url"],
        )
        new_pvt = track.PvtData(
            path=pvt_data["path"],
            hash=resolved["hash"],
            size=file_size,
            isexec=resolved["isexec"],
            source=new_source,
        )
        track.write_pvt_file(pvt_path, new_pvt)

    return UpdateResult(
        downloaded=downloaded,
        metadata_updated=metadata_changed,
        updated=downloaded,
        old_rev=old_rev,
        new_rev=resolved["rev_lock"],
        path=str(data_path),
    )
