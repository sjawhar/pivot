"""The code files of a ``@no_fingerprint`` stage, which its fingerprint hashes in place of its
code: the file that defines it, then each entry of its ``code_deps`` (``code_files``). A
fingerprint reads them as ``file_entries`` does, through a view (``state_dir.View``): the disk for
the fingerprint the registry caches (``registry.compute_fingerprint``) and for the run's settle,
the workspace as the run's earlier writes leave it for a prediction's walk (``current``)."""

from __future__ import annotations

import errno
import inspect
import os
import pathlib
from typing import TYPE_CHECKING, Any, NamedTuple

from pivot import display, exceptions, fingerprint, loaded_source, project, skip
from pivot import state_dir as state_dir_mod
from pivot.storage import cache, workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from pivot.registry import RegistryStageInfo


class CodeFile(NamedTuple):
    """One file a ``@no_fingerprint`` stage's fingerprint hashes (``code_files``)."""

    # What the manifest records for it: its path relative to the project root (``file:<key>``).
    key: str
    # The file as it is spelled, absolute: the stage's ``co_filename``, or the root joined with
    # a ``code_deps`` entry. A module this process loaded from it is found by this name first.
    spelled: pathlib.Path
    # The entry as the stage declared it, for an error that names what its author wrote.
    declared: str


class Hashed(NamedTuple):
    """A disk file whose bytes a fingerprint hashed, with the stat that hash read."""

    path: str
    stat: os.stat_result


class Cached(NamedTuple):
    """A stage's cached fingerprint (``registry.StageRegistry.ensure_fingerprint``)."""

    manifest: Mapping[str, str]
    hashed: Mapping[str, Hashed]


class FileEntries(NamedTuple):
    """A ``@no_fingerprint`` stage's code files as a fingerprint reads them (``file_entries``)."""

    # Each code file's ``file:<key>`` entry, with the unreadable-source marks of the modules
    # recorded from them (``skip.mark_unreadable_source``)
    entries: dict[str, str]
    hashed: dict[str, Hashed]


def code_files(
    func: Callable[..., Any],
    code_deps: Iterable[str],
    root: pathlib.Path,
    stage_name: str,
    view: state_dir_mod.View,
) -> list[CodeFile]:
    """The files a ``@no_fingerprint`` stage hashes: the file that defines ``func``, then each
    entry of ``code_deps``, each recorded by its path relative to ``root``. Raises
    ``StageDefinitionError`` naming every file outside ``root`` (``code_file_errors``).

    Decorators are unwrapped (``fingerprint.unwrap``, ``inspect.unwrap``'s reading), so the
    stage's own source file is found through a stack of them.

    A file outside ``root`` is refused: its key would hold an absolute path, which differs for
    the same project at another path, so a shared run cache would never serve the stage there.
    Containment is by the entry's spelling (``project.relative_within``): a link inside the
    project is recorded as it is spelled. A ``..`` is placed where the kernel places it as
    ``view`` reads the workspace (``_place_dotdot``): ``sub/../inside.py`` is ``inside.py``, and
    ``linked/../x`` lies beside the directory ``linked`` leads to, not where ``normpath`` puts it.
    """
    files, errors = _placed_code_files(func, code_deps, root, stage_name, view)
    if errors:
        raise exceptions.StageDefinitionError(display.join("\n", errors))
    return files


def code_file_errors(
    func: Callable[..., Any], code_deps: Iterable[str], root: pathlib.Path, stage_name: str
) -> list[str]:
    """Why each file of ``code_files`` that lies outside ``root`` is refused, one message each.
    Compose collects them where the stage is declared, so one load names them all."""
    return _placed_code_files(func, code_deps, root, stage_name, workspace.DISK)[1]


def declared_files(info: RegistryStageInfo, root: pathlib.Path) -> tuple[str, ...]:
    """Each code file of the stage ``info`` registers as spelled, absolute (``CodeFile.spelled``);
    none for a stage that is not ``@no_fingerprint``."""
    if not info["no_fingerprint"]:
        return ()
    return tuple(
        str(spelled.absolute())
        for spelled, _, _ in _spellings(info["func"], info["code_deps"], root, info["name"])
    )


def _spellings(
    func: Callable[..., Any], code_deps: Iterable[str], root: pathlib.Path, stage_name: str
) -> list[tuple[pathlib.Path, str, str]]:
    """Each code file of a stage as spelled (``CodeFile.spelled``), as declared
    (``CodeFile.declared``), and as a refusal names it."""
    source = pathlib.Path(inspect.getfile(fingerprint.unwrap(func)))
    return [
        (
            source,
            str(source),
            f"Stage '{stage_name}': the file that defines it, '{source}', which "
            + "@no_fingerprint hashes,",
        ),
        *(
            (root / dep, dep, f"Stage '{stage_name}': the code_deps entry '{dep}'")
            for dep in code_deps
        ),
    ]


def _placed_code_files(
    func: Callable[..., Any],
    code_deps: Iterable[str],
    root: pathlib.Path,
    stage_name: str,
    view: state_dir_mod.View,
) -> tuple[list[CodeFile], list[str]]:
    """The ``CodeFile`` of each file inside ``root``, and a refusal for each file outside it,
    each ``..`` placed as ``view`` reads the workspace (``_place_dotdot``)."""
    files = list[CodeFile]()
    errors = list[str]()
    for spelled, declared, subject in _spellings(func, code_deps, root, stage_name):
        placed = _place_dotdot(spelled, view) if ".." in spelled.parts else spelled
        relative = project.relative_within(placed, root)
        if relative is None:
            errors.append(
                f"{subject} is outside the project root '{root}'. A stage's fingerprint records "
                + "each of its code files by the path it has in the project, so one outside the "
                + "project would tie the stage's run cache to this machine. Move the file into "
                + "the project. For an installed library, remove @no_fingerprint; what Pivot then "
                + 'records for it is in "What Triggers a Re-Run" in docs/concepts/fingerprinting.md.'
            )
        else:
            files.append(CodeFile(key=str(relative), spelled=spelled, declared=declared))
    return files, errors


def _place_dotdot(path: pathlib.Path, view: state_dir_mod.View) -> pathlib.Path:
    """``path`` with each ``..`` taken as the kernel takes it where ``view`` reads the workspace,
    and every other part as spelled.

    A ``..`` after a directory steps back over its name; after a link it leads to the parent of
    where the link leads, which is resolved. A link that no ``..`` follows stays as spelled, so
    ``sub/../linked/x.py`` is ``linked/x.py``, as ``linked/x.py`` is.
    """
    placed = pathlib.Path(path.parts[0])
    for part in path.parts[1:]:
        if part != "..":
            placed /= part
        elif state_dir_mod.is_symlink(view, placed):
            placed = view.resolve(placed).parent
        else:
            placed = placed.parent
    return placed


def file_entries(  # noqa: PLR0913 - the stage's code files beside how they are read
    func: Callable[..., Any],
    code_deps: Iterable[str],
    root: pathlib.Path,
    stage_name: str,
    view: state_dir_mod.View,
    cached: Cached | None,
) -> FileEntries:
    """The ``file:`` entries of a ``@no_fingerprint`` stage's code files (``code_files``, each
    ``..`` placed through ``view``), the file-hash fingerprint that stands for its code (no AST
    analysis), each file read where ``view`` reads the workspace.

    A file this process loaded a module from is hashed as it was loaded, the code a worker
    receives, not as it is on disk now. It is looked up by the name it was loaded under first,
    since a link on the way may lead elsewhere by now, then by its absolute path, then by its
    resolution through ``view``. Its entry is empty, with the native unreadable-source mark, when
    its record holds no readable bytes or Pivot cannot show that each module object recorded from
    it ran exactly once, including a persistent repeat fact after retirement
    (``loaded_source.modules_without_one_run``). Else a file an earlier restore of the run writes
    takes the digest its view records (``View.restored``), until a later removal deletes it.
    Otherwise the file at that resolution is hashed from disk, unless ``cached`` hashed that
    same resolution under its key. No value the stage captures is read.

    Raises:
        FileNotFoundError: Of a file no record or restore gives, nothing stands at its
            resolution through ``view``.
        StageDefinitionError: A file lies outside ``root``.
    """
    entries = dict[str, str]()
    hashed = dict[str, Hashed]()
    resolve = resolver(view)
    for code_file in code_files(func, code_deps, root, stage_name, view):
        key = f"file:{code_file.key}"
        paths = {str(code_file.spelled)}
        if unproven := loaded_source.modules_without_one_run(paths, resolve=resolve):
            skip.mark_unreadable_source(entries, unproven)
            entries[key] = ""
            continue
        digest = _recorded(code_file)
        if digest is None:
            resolved = view.resolve(code_file.spelled)
            digest = fingerprint.source_file_record(str(resolved))
            if digest is None and (restored := view.restored(code_file.spelled)) is not None:
                record = restored.file()
                if record is not None:
                    digest = record["hash"]
                elif restored.holds():
                    raise IsADirectoryError(
                        errno.EISDIR, os.strerror(errno.EISDIR), os.fspath(resolved)
                    )
                else:
                    raise FileNotFoundError(f"code file not found: {code_file.declared}")
            if digest is None:
                digest, hashed[key] = _hashed(code_file, key, resolved, view, cached)
        if not digest:
            skip.mark_unreadable_source(
                entries, loaded_source.modules_from_files(paths, resolve=resolve)
            )
        entries[key] = digest
    return FileEntries(entries, hashed)


def resolver(view: state_dir_mod.View) -> Callable[[str], str]:
    """The resolution of a path, spelled as a string, where ``view`` reads the workspace
    (``View.resolve``), for a lookup of the module loaded from it
    (``loaded_source.modules_without_one_run``, ``loaded_source.modules_from_files``)."""
    return lambda path: str(view.resolve(pathlib.Path(path)))


def _recorded(code_file: CodeFile) -> str | None:
    """The digest of the record of a module this process loaded from ``code_file``
    (``fingerprint.source_file_record``), by the name it was loaded under, then by its absolute
    path; None for none."""
    spelled = str(code_file.spelled)
    digest = fingerprint.source_file_record(spelled)
    absolute = str(code_file.spelled.absolute())
    if digest is None and absolute != spelled:
        digest = fingerprint.source_file_record(absolute)
    return digest


def _hashed(
    code_file: CodeFile,
    key: str,
    resolved: pathlib.Path,
    view: state_dir_mod.View,
    cached: Cached | None,
) -> tuple[str, Hashed]:
    """The hash of the file at ``resolved``, ``code_file``'s resolution through ``view``, and
    its disk identity. A cached digest stands only while the same path names the same stat:
    a session's own earlier restore can replace the file after the fingerprint was cached.

    Raises:
        FileNotFoundError: Nothing stands at ``resolved`` as ``view`` reads it.
    """
    try:
        current = view.stat(resolved)
    except OSError as error:
        if error.errno not in state_dir_mod.NO_FILE_ERRNO:
            raise
        raise FileNotFoundError(f"code file not found: {code_file.declared}") from None
    previous = None if cached is None else cached.hashed.get(key)
    if (
        previous is not None
        and previous.path == str(resolved)
        and previous.stat.st_dev == current.st_dev
        and previous.stat.st_ino == current.st_ino
        and previous.stat.st_mtime_ns == current.st_mtime_ns
        and previous.stat.st_size == current.st_size
        and cached is not None
        and key in cached.manifest
    ):
        return cached.manifest[key], previous
    digest, current = cache.hash_file(resolved)
    return digest, Hashed(str(resolved), current)


def current(
    info: RegistryStageInfo,
    root: pathlib.Path,
    view: state_dir_mod.View,
    cached: Cached,
) -> bool:
    """Whether ``cached``, the cached fingerprint of the stage ``info`` registers, holds each
    ``file:`` entry and unreadable-source mark that a fingerprint computed now gives its code
    files where ``view`` reads the workspace (``file_entries``); true for a stage that is not
    ``@no_fingerprint``.

    A cached fingerprint read the disk when it was computed, which a watch or serve session's
    start and a prediction's walk each do before the run's writes; the run's settle (``view`` the
    disk) and the walk (its own view) ask this once they have it. Where it does not hold them,
    the stage's fingerprint is the one computed at its turn in the run
    (``registry.fingerprint_through``). Raises the error that fingerprint fails with
    (``fingerprint.fingerprinting_failed``) where a code file lies outside ``root``, is missing
    or cannot be read.
    """
    if not info["no_fingerprint"]:
        return True
    try:
        now = file_entries(info["func"], info["code_deps"], root, info["name"], view, cached)
    except Exception as exc:
        raise fingerprint.fingerprinting_failed(info["name"], exc) from exc
    return _files(now.entries) == _files(cached.manifest) and skip.unreadable_source_modules(
        now.entries
    ) <= skip.unreadable_source_modules(cached.manifest)


def _files(manifest: Mapping[str, str]) -> dict[str, str]:
    """The ``file:`` entries of ``manifest``."""
    return {key: value for key, value in manifest.items() if key.startswith("file:")}
