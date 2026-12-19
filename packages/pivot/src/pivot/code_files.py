"""The code files of a ``@no_fingerprint`` stage, which its fingerprint hashes in place of its
code: the file that defines it, then each entry of its ``code_deps`` (``code_files``). A
fingerprint reads them as ``file_entries`` does, through a view (``state_dir.View``): the disk for
the fingerprint the registry caches (``registry.compute_fingerprint``) and for the run's settle,
the workspace as the run's earlier writes leave it for a prediction's walk (``current``)."""

from __future__ import annotations

import inspect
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


type RestoredDigest = Callable[[pathlib.Path], str | None]
"""The digest the run's start's restore (``--checkout-missing``) gives the file it writes at a
path, resolved; None where it writes none there."""


class Cached(NamedTuple):
    """A stage's cached fingerprint (``registry.StageRegistry.ensure_fingerprint``)."""

    manifest: Mapping[str, str]
    # Each ``file:`` key of ``manifest`` whose digest the disk gave, with the path it hashed,
    # resolved (``FileEntries.hashed``, ``registry.RegistryStageInfo.hashed_code_files``)
    hashed: Mapping[str, str]


class FileEntries(NamedTuple):
    """A ``@no_fingerprint`` stage's code files as a fingerprint reads them (``file_entries``)."""

    # Each code file's ``file:<key>`` entry, with the unreadable-source marks of the modules
    # recorded from them (``skip.mark_unreadable_source``)
    entries: dict[str, str]
    # Each ``file:<key>`` whose digest the disk gave, with the path it hashed, resolved
    hashed: dict[str, str]


def code_files(
    func: Callable[..., Any], code_deps: Iterable[str], root: pathlib.Path, stage_name: str
) -> list[CodeFile]:
    """The files a ``@no_fingerprint`` stage hashes: the file that defines ``func``, then each
    entry of ``code_deps``, each recorded by its path relative to ``root``. Raises
    ``StageDefinitionError`` naming every file outside ``root`` (``code_file_errors``).

    Decorators are unwrapped (``fingerprint.unwrap``, ``inspect.unwrap``'s reading), so the
    stage's own source file is found through a stack of them.

    A file outside ``root`` is refused: its key would hold an absolute path, which differs for
    the same project at another path, so a shared run cache would never serve the stage there.
    Containment is by the entry's spelling (``project.relative_within``): a link inside the
    project is recorded as it is spelled. A ``..`` is placed where the kernel places it on the
    disk (``_place_dotdot``): ``sub/../inside.py`` is ``inside.py``, and ``linked/../x`` lies
    beside the directory ``linked`` leads to, not where ``normpath`` puts it.
    """
    return _placed(func, code_deps, root, stage_name, workspace.DISK)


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


def _placed(
    func: Callable[..., Any],
    code_deps: Iterable[str],
    root: pathlib.Path,
    stage_name: str,
    view: state_dir_mod.View,
) -> list[CodeFile]:
    """``code_files``, each ``..`` placed as ``view`` reads the workspace."""
    files, errors = _placed_code_files(func, code_deps, root, stage_name, view)
    if errors:
        raise exceptions.StageDefinitionError(display.join("\n", errors))
    return files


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
    restored: RestoredDigest | None,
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
    (``loaded_source.modules_without_one_run``). Else a file the run's start restores takes the
    digest ``restored`` gives it, whatever stands there now, which the restore replaces. Else the
    file at that resolution is hashed from the disk, unless ``cached`` hashed that same
    resolution under its key, whose digest stands: a fingerprint cached before the run's earlier
    writes reads a file again only where those writes lead it elsewhere. No value the stage
    captures is read.

    Raises:
        FileNotFoundError: Of a file no record or restore gives, nothing stands at its
            resolution through ``view``.
        StageDefinitionError: A file lies outside ``root``.
    """
    entries = dict[str, str]()
    hashed = dict[str, str]()
    for code_file in _placed(func, code_deps, root, stage_name, view):
        key = f"file:{code_file.key}"
        paths = {str(code_file.spelled)}
        if unproven := loaded_source.modules_without_one_run(paths):
            skip.mark_unreadable_source(entries, unproven)
            entries[key] = ""
            continue
        digest = _recorded(code_file)
        if digest is None:
            resolved = view.resolve(code_file.spelled)
            digest = fingerprint.source_file_record(str(resolved))
            if digest is None and restored is not None:
                digest = restored(resolved)
            if digest is None:
                digest = _hashed(code_file, key, resolved, view, cached)
                hashed[key] = str(resolved)
        if not digest:
            skip.mark_unreadable_source(entries, loaded_source.modules_from_files(paths))
        entries[key] = digest
    return FileEntries(entries, hashed)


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
) -> str:
    """The hash of the file at ``resolved``, ``code_file``'s resolution through ``view``:
    ``cached``'s digest where it hashed that same resolution under ``key``, else read now.

    Raises:
        FileNotFoundError: Nothing stands at ``resolved`` as ``view`` reads it.
    """
    if not state_dir_mod.exists(view, resolved):
        raise FileNotFoundError(f"code file not found: {code_file.declared}")
    if cached is not None and cached.hashed.get(key) == str(resolved) and key in cached.manifest:
        return cached.manifest[key]
    return cache.hash_file(resolved)[0]


def fingerprinting_failed(stage_name: str, error: Exception) -> exceptions.PivotError:
    """The error stage ``stage_name``'s fingerprint fails with for ``error``: it names the stage
    once, first, so a refusal that starts with the stage's name is given without it
    (``fingerprint.without_stage_prefix``)."""
    message = fingerprint.without_stage_prefix(display.text_of(error), stage_name)
    return exceptions.PivotError(
        display.compose(
            "Stage '{stage}': fingerprinting failed: {message}", stage=stage_name, message=message
        )
    )


def current(
    info: RegistryStageInfo,
    root: pathlib.Path,
    view: state_dir_mod.View,
    cached: Cached,
    restored: RestoredDigest | None,
) -> bool:
    """Whether ``cached``, the cached fingerprint of the stage ``info`` registers, holds each
    ``file:`` entry and unreadable-source mark that a fingerprint computed now gives its code
    files where ``view`` reads the workspace and ``restored``, where given, gives the files the
    run's start restores (``file_entries``); true for a stage that is not ``@no_fingerprint``.

    A cached fingerprint read the disk when it was computed, which a watch or serve session's
    start and a prediction's walk each do before the run's writes; the run's settle (``view`` the
    disk) and the walk (its own view) ask this once they have it. Where it does not hold them,
    the stage's fingerprint is the one computed at its turn in the run
    (``registry.fingerprint_through``). Raises the error that fingerprint fails with
    (``fingerprinting_failed``) where a code file lies outside ``root``, is missing or cannot be
    read.
    """
    if not info["no_fingerprint"]:
        return True
    try:
        now = file_entries(
            info["func"], info["code_deps"], root, info["name"], view, restored, cached
        )
    except Exception as exc:
        raise fingerprinting_failed(info["name"], exc) from exc
    return _files(now.entries) == _files(cached.manifest) and skip.unreadable_source_modules(
        now.entries
    ) <= skip.unreadable_source_modules(cached.manifest)


def _files(manifest: Mapping[str, str]) -> dict[str, str]:
    """The ``file:`` entries of ``manifest``."""
    return {key: value for key, value in manifest.items() if key.startswith("file:")}
