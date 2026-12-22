"""The project's ``.pivotignore``, read and matched as git reads and matches a root
``.gitignore``: a port of git's own code (``dir.c``'s file reading here, its
``match_basename`` and ``match_pathname`` with ``wildmatch.c`` in ``wildmatch``, git 2.52).

- The file is bytes, a UTF-8 byte order mark at its start dropped. Lines split on ``\\n``; a
  ``\\r`` before it is dropped, and a line ends at a NUL, as a C string does. An empty line or
  one starting with ``#`` is skipped, and trailing spaces are dropped unless a backslash
  escapes them. A leading ``!`` negates the pattern; a trailing ``/`` makes it match
  directories only.
- A pattern with no other ``/`` matches an entry's own name at any depth. Any other pattern
  matches the whole path from the project root, a leading ``/`` dropped: its literal prefix (up
  to the first of ``*?[\\``) byte for byte, and wildmatch with ``WM_PATHNAME`` the rest, from
  the prefix's last byte. ``*``, ``?`` and ``[...]`` never match ``/``; ``**`` matches any
  number of directories only as a whole path component (``**/``, ``/**/``, a trailing
  ``/**``), and is a ``*`` anywhere else: ``foo**/bar`` ignores ``foo/bar`` and ``foox/bar``,
  not ``foobar`` or ``foo/x/bar``. A backslash makes the next byte literal.
- The last pattern that matches a path decides it. A path is ignored when that pattern is not
  a negation, or when a directory above it is ignored: git never looks inside an ignored
  directory, so no later negation can bring a file back from one.

Matching is on bytes and case-sensitive, as git's is with ``core.ignorecase`` false. On macOS,
where git precomposes the names it reads (``core.precomposeunicode``, true by default there), a
path is first put in Unicode NFC; a pattern never is. Wildmatch is ``dowild`` itself, not a
regular expression, so it gives up where git gives up and no pattern backtracks further than in
git (each step is Python's, not C's); consecutive whole ``**/`` components are first merged into
one, which matches the same paths. Only the project's own file is read: a ``.pivotignore`` in a
subdirectory is data like any other file.

Pivot departs from git in three places. ``pipeline.py`` and ``.pivot/`` at the project root are
never ignored (``PROTECTED_PATHS``). The project root itself is never ignored either, though
``git check-ignore .`` matches it, as an empty name, against a pattern such as ``*``; git's own
walk never tests it. And a line with more than ``wildmatch.MAX_STAR_RUNS`` runs of ``*`` that
make ``dowild`` recurse (``wildmatch.recursing_runs``: not one at the end of the line, nor one
that is not a whole ``**`` right before a ``/``; after that merge) is not matched as git would,
with a warning. Each such line errs toward hashing more. For a *member* (a file or directory
inside an input, and every path ``check-ignore`` tests) a negation is taken to match it and any
other line not to, so every file git might keep is kept. For an *input directory* (an input's own
directory, or one above it, as ``IgnoreFilter.member_filter`` decides) it is the other way
round: a negation matches none and any other line every one, so where git might ignore the
input it is hashed whole.
"""

from __future__ import annotations

import contextlib
import logging
import os
import pathlib
import stat
import sys
import threading
import unicodedata
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, override

from pivot import read_warnings, wildmatch
from pivot.storage import disk, workspace

if TYPE_CHECKING:
    from pivot import state_dir
    from pivot.storage import cache

logger = logging.getLogger(__name__)


def _unwarned(message: str) -> None:
    """The warner of a ``.pivotignore`` a restore of the run writes, as a prediction reads it:
    the run warns when it reads that file, and a prediction warns of nothing it foresees."""
    del message


# Paths that can never be ignored regardless of patterns
PROTECTED_PATHS = frozenset({"pipeline.py", ".pivot/"})

# Default patterns for starter .pivotignore file
_DEFAULT_PATTERNS = [
    "# Python bytecode",
    "*.pyc",
    "*.pyo",
    "__pycache__/",
    "",
    "# Virtual environments",
    ".venv/",
    "venv/",
    "",
    "# Version control",
    ".git/",
    ".hg/",
    "",
    "# IDE/editors",
    ".idea/",
    ".vscode/",
    "*.swp",
    "*.swo",
    "*~",
    ".#*",
    "",
    "# Build outputs",
    "*.egg-info/",
    "dist/",
    "build/",
    "node_modules/",
    "",
    "# Pivot internals",
    ".pivot/",
]

# git precomposes the names it reads on macOS (core.precomposeunicode defaults to true there).
_PRECOMPOSE = sys.platform == "darwin"


def get_default_patterns() -> list[str]:
    """Return default patterns for starter .pivotignore file."""
    return list(_DEFAULT_PATTERNS)


# Whether .pivotignore names one entry of a directory dependency, given its relpath under that
# directory and whether it is a directory. It tests that entry alone; ``member_ignored`` adds
# the directories above it.
type MemberFilter = Callable[[str, bool], bool]


def member_ignored(ignored: MemberFilter, relpath: str, *, is_dir: bool) -> bool:
    """Whether ``ignored`` names ``relpath`` or a directory above it.

    A walk that never enters an ignored directory (``cache.walk_artifact_members``) decides the
    same for every entry it meets; this decides it for a path met without that walk: a watched
    change, an entry of a recorded manifest.
    """
    end = relpath.find("/")
    while end != -1:
        if ignored(relpath[:end], True):
            return True
        end = relpath.find("/", end + 1)
    return ignored(relpath, is_dir)


class CheckIgnoreResult(NamedTuple):
    """Result of checking if a path is ignored."""

    path: str
    ignored: bool
    pattern: str | None
    source: str | None  # e.g., ".pivotignore:5"


class _Pattern(NamedTuple):
    """One ``.pivotignore`` line, parsed as git's ``parse_path_pattern`` parses it."""

    text: str  # the line as written, a byte that is not UTF-8 shown as a \x escape
    source: str  # e.g. ".pivotignore:5"
    negated: bool
    dir_only: bool  # a trailing "/": it matches a directory only
    basename: bool  # no "/" in it: it matches an entry's own name, at any depth
    match: Callable[[bytes], bool]  # tests the entry's name (basename) or its whole path
    # ``match`` for deciding whether an input directory, or a directory above one, is ignored
    # (``_for_input_directories``). It differs only above ``wildmatch.MAX_STAR_RUNS`` (``_parse``),
    # so that both decisions err toward hashing more: such a negation matches every member and
    # no input directory, and any other such line no member and every input directory.
    input_match: Callable[[bytes], bool]


def _encode(path: str) -> bytes:
    """A path's bytes as git compares them (precomposed on macOS, as git reads names there)."""
    return os.fsencode(unicodedata.normalize("NFC", path) if _PRECOMPOSE else path)


def _deciding(patterns: tuple[_Pattern, ...], path: bytes, is_dir: bool) -> _Pattern | None:
    """The last pattern that matches ``path`` alone (git's ``last_matching_pattern_from_list``),
    if any."""
    name = path[path.rfind(b"/") + 1 :]
    for pattern in reversed(patterns):
        if pattern.dir_only and not is_dir:
            continue
        if pattern.match(name if pattern.basename else path):
            return pattern
    return None


def _excluding(patterns: tuple[_Pattern, ...], path: bytes, is_dir: bool) -> _Pattern | None:
    """The pattern that excludes ``path`` itself, or None when no pattern does."""
    deciding = _deciding(patterns, path, is_dir)
    return None if deciding is None or deciding.negated else deciding


def _ignored_at(patterns: tuple[_Pattern, ...], path_str: str, is_dir: bool) -> _Pattern | None:
    """The pattern that ignores ``path_str``: the one that ignores the first directory above it
    that is ignored, else the one that ignores it, else None (git's parent rule). The project
    root, ``.``, is never ignored: git's walk never tests it (the module docstring names how
    ``git check-ignore .`` differs)."""
    if path_str == ".":
        return None
    path = _encode(path_str)
    end = path.find(b"/", 1)
    while end != -1:
        if (excluding := _excluding(patterns, path[:end], True)) is not None:
            return excluding
        end = path.find(b"/", end + 1)
    return _excluding(patterns, path, is_dir)


def _for_input_directories(patterns: tuple[_Pattern, ...]) -> tuple[_Pattern, ...]:
    """``patterns`` as they decide whether an input directory, or a directory above one, is
    ignored: each matches by its ``input_match``."""
    return tuple(pattern._replace(match=pattern.input_match) for pattern in patterns)


class IgnoreFilter:
    """Thread-safe filter over the project's ``.pivotignore``, reloaded when its mtime changes.

    Matching is git's, as the module docstring says. This one rule decides ``pivot
    check-ignore``, the files a directory input's hash leaves out (``member_filter``) and the
    input changes watch mode skips. Hashing differs from ``check-ignore`` for an input
    directory that the file itself ignores, or that lies inside a directory it ignores:
    ``check-ignore`` reports its files ignored, as git does, but ``member_filter`` returns None
    and the input is hashed whole, since leaving out every file would hide every change to it.
    ``check-ignore`` also takes a relative path from the project root, not the working
    directory; the module docstring names where matching itself departs from git. No
    user-level file is read: an ignore rule changes dependency hashes, and lock files carry
    those to every machine.
    """

    _lock: threading.Lock
    _project_root: pathlib.Path | None
    _patterns: tuple[_Pattern, ...] | None
    _project_mtime_ns: int | None

    def __init__(self, project_root: pathlib.Path | None = None) -> None:
        self._lock = threading.Lock()
        self._project_root = project_root

        # Cached state
        self._patterns = None
        self._project_mtime_ns = None

    @override
    def __reduce__(self) -> tuple[type[IgnoreFilter], tuple[pathlib.Path | None]]:
        """A copy (a store pickled for another process) is a filter for the same project that
        reads the file again; the lock and the loaded patterns stay with this process."""
        return IgnoreFilter, (self._project_root,)

    def is_ignored(self, path: str | pathlib.Path, *, is_dir: bool | None = None) -> bool:
        """Check if path should be ignored.

        Args:
            path: Path to check (relative to the project root, or absolute)
            is_dir: Override directory detection. If None, auto-detects.

        Returns:
            True if path, or a directory above it, is ignored and path is not protected.
        """
        path_str = self._normalize_path(path)
        if self._is_protected(path_str):
            return False
        if is_dir is None:
            is_dir = self._detect_is_dir(path)
        return _ignored_at(self._snapshot(disk.DISK, None), path_str, is_dir) is not None

    def check_ignore(self, path: str | pathlib.Path) -> CheckIgnoreResult:
        """Check if path is ignored and return detailed match info.

        Args:
            path: Path to check

        Returns:
            CheckIgnoreResult with path, ignored status, matching pattern, and source. When a
            directory above path is what is ignored, the pattern is the one that ignores it.
        """
        path_str = self._normalize_path(path)
        if self._is_protected(path_str):
            return CheckIgnoreResult(path=path_str, ignored=False, pattern=None, source=None)
        patterns = self._snapshot(disk.DISK, None)
        excluding = _ignored_at(patterns, path_str, self._detect_is_dir(path))
        if excluding is None:
            return CheckIgnoreResult(path=path_str, ignored=False, pattern=None, source=None)
        return CheckIgnoreResult(
            path=path_str, ignored=True, pattern=excluding.text, source=excluding.source
        )

    def member_filter(self, directory: str | pathlib.Path) -> MemberFilter | None:
        """The rule for the members of the directory dependency at ``directory``.

        ``directory`` is relative to the project root, or absolute under it. The filter takes a
        member's relpath under ``directory`` and whether it is a directory, and tests that entry
        alone (``member_ignored`` adds the directories above it). Patterns match the member's
        path inside the project, ``directory/relpath``, never a symlink target, so a directory
        linked in from outside the project gets the answer a local one gets. The patterns are
        read once here: the filter does not reload them.

        None when no member can be left out: ``.pivotignore`` holds no pattern, or it ignores
        ``directory`` itself or a directory above it. Such a directory is hashed whole, with a
        warning, since leaving out every file in it would hide every change to it.
        """
        return self._member_filter(directory, self._snapshot(disk.DISK, None))

    def member_filter_through(
        self,
        directory: str | pathlib.Path,
        view: state_dir.View,
        published: cache.Published | None,
    ) -> MemberFilter | None:
        """``member_filter``, with ``.pivotignore`` read as the run reads it once its earlier
        writes ran, through ``view`` (a prediction's; the disk for the run): where a restore of
        those writes puts it in place (``state_dir.View.restored``), the patterns of the bytes it
        writes, from the cache as the run's downloads leave it (``published``); where they remove
        what its path reaches, a link into a removed entry included, none; else the disk's."""
        return self._member_filter(directory, self._patterns_through(view, published))

    def _patterns_through(
        self, view: state_dir.View, published: cache.Published | None
    ) -> tuple[_Pattern, ...]:
        """The patterns of ``.pivotignore`` as ``member_filter_through`` reads it."""
        if self._project_root is None:
            return self._snapshot(view, published)
        path = self._project_root / ".pivotignore"
        restored = view.restored(path)
        if restored is not None:
            record = restored.file()
            if record is None:
                return ()
            assert published is not None, "a read through a view that restores passes the cache"
            try:
                data = published.file_bytes(record["hash"])
            except OSError:
                return ()
            return _parse(data, ".pivotignore", _unwarned)
        if view.removed(path):
            return ()
        return self._snapshot(view, published)

    def _member_filter(
        self, directory: str | pathlib.Path, patterns: tuple[_Pattern, ...]
    ) -> MemberFilter | None:
        """``member_filter`` with ``patterns``."""
        directory_str = self._normalize_path(directory)
        if not patterns or self._is_protected(directory_str):
            self._directory_kept(directory_str)
            return None
        at_root = directory_str == "."
        # A line over the star-run limit is matched here by its ``input_match``, which errs
        # toward "ignored": an over-limit negation never decides that this input (or a directory
        # above it) is not ignored, and an over-limit positive line matches every input
        # directory, so an input is hashed whole unless a later line unignores it and every
        # directory above it. Filtering instead might leave out a file git keeps; a rerun too
        # many is safe.
        excluding = (
            None if at_root else _ignored_at(_for_input_directories(patterns), directory_str, True)
        )
        if excluding is not None:
            self._warn_ignored_directory(directory_str, excluding)
            return None
        self._directory_kept(directory_str)

        text_prefix = "" if at_root else directory_str + "/"
        prefix = b"" if at_root else _encode(directory_str) + b"/"
        is_protected = self._is_protected

        def ignored(relpath: str, is_dir: bool) -> bool:
            if is_protected(text_prefix + relpath):
                return False
            return _excluding(patterns, prefix + _encode(relpath), is_dir) is not None

        return ignored

    def _directory_kept(self, directory: str) -> None:
        """A check found ``directory`` not ignored: forget the warning given before that
        .pivotignore ignored it (``_warn_ignored_directory``), so a pattern that ignores it again
        is named again."""
        if self._project_root is not None:
            read_warnings.forget(logger, self._project_root / directory)

    def invalidate(self) -> None:
        """Force reload of patterns on next access."""
        with self._lock:
            self._patterns = None
            self._project_mtime_ns = None

    def _warn_ignored_directory(self, directory: str, excluding: _Pattern) -> None:
        """Warn that .pivotignore ignores the input directory ``directory``, so its hash keeps
        every file, once per process while .pivotignore is unchanged on disk, and again after a
        check found the directory kept (``_directory_kept``). The warning is keyed on the
        directory, with .pivotignore's state, apart from the warnings a read of .pivotignore
        gives, which a read that gives none forgets (``_load_ignore_file``)."""
        if self._project_root is None:
            return
        with self._lock:
            mtime_ns = self._project_mtime_ns
        if excluding.input_match is _matches_everything:
            message = (
                f"Input directory {directory} is taken to be ignored by .pivotignore (pattern "
                + f"{excluding.text!r} at {excluding.source}): the line has more runs of '*' than "
                + "Pivot matches, so Pivot takes it to match every input directory and hashes "
                + "every file in this one. Shorten the pattern."
            )
        else:
            message = (
                f"Input directory {directory} is ignored by .pivotignore (pattern "
                + f"{excluding.text!r} at {excluding.source}), so Pivot hashes every file in it: "
                + ".pivotignore leaves files out only inside a directory it does not ignore. "
                + "Narrow the pattern to name only files inside it."
            )
        read_warnings.warn_once(
            logger, self._project_root / directory, -1 if mtime_ns is None else mtime_ns, message
        )

    def _snapshot(
        self, view: state_dir.View, published: cache.Published | None
    ) -> tuple[_Pattern, ...]:
        """The parsed patterns, reloaded first if stale, the file read through ``view`` with
        ``published`` (``_patterns_through`` reads a file a restore of ``view`` writes there
        itself, so the patterns kept here are the disk's)."""
        with self._lock:
            if self._is_stale(view):
                self._reload(view, published)
            assert self._patterns is not None
            return self._patterns

    def _is_stale(self, view: state_dir.View) -> bool:
        """Check if cached patterns are outdated, by the file's mtime through ``view``."""
        if self._patterns is None:
            return True

        if self._project_root is not None:
            project_path = self._project_root / ".pivotignore"
            try:
                current_mtime_ns = view.stat(project_path).st_mtime_ns
                if current_mtime_ns != self._project_mtime_ns:
                    return True
            except OSError:
                # File deleted, permissions changed, or other access error - reload to handle gracefully
                if self._project_mtime_ns is not None:
                    return True

        return False

    def _reload(self, view: state_dir.View, published: cache.Published | None) -> None:
        """Reload patterns from the project .pivotignore, read through ``view`` with
        ``published``."""
        if self._project_root is None:
            self._patterns, self._project_mtime_ns = (), None
            return
        self._patterns, self._project_mtime_ns = _load_ignore_file(
            self._project_root / ".pivotignore", ".pivotignore", view, published
        )

    def _normalize_path(self, path: str | pathlib.Path) -> str:
        """The path relative to the project root, as given otherwise (a backslash stays in a
        name; no Unicode normalization: git compares bytes)."""
        path_obj = path if isinstance(path, pathlib.Path) else pathlib.Path(path)

        # Convert absolute paths to relative (for watch mode which receives absolute paths)
        if self._project_root is not None and path_obj.is_absolute():
            with contextlib.suppress(ValueError):  # Path not under project root, use as-is
                path_obj = path_obj.relative_to(self._project_root)

        return str(path_obj)

    def _is_protected(self, path_str: str) -> bool:
        """Check if path is protected (should never be ignored)."""
        # Check exact match
        if path_str in PROTECTED_PATHS:
            return True

        # Check if path starts with protected directory
        for protected in PROTECTED_PATHS:
            if protected.endswith("/") and (
                path_str.startswith(protected) or path_str == protected.rstrip("/")
            ):
                return True

        return False

    def _detect_is_dir(self, path: str | pathlib.Path) -> bool:
        """Whether ``path`` is a directory, as git and the hash walk see it: by ``lstat``, so a
        symlink to a directory is not one. A relative path is taken from the project root, as
        matching takes it. A path that does not exist is a directory when written with a
        trailing ``/``."""
        path_obj = path if isinstance(path, pathlib.Path) else pathlib.Path(path)
        if self._project_root is not None and not path_obj.is_absolute():
            path_obj = self._project_root / path_obj
        try:
            return stat.S_ISDIR(path_obj.lstat().st_mode)
        except OSError:
            pass
        # Check original path for trailing slash (pathlib strips it during normalization)
        original = path if isinstance(path, str) else str(path)
        return original.endswith("/")


# The check of whether an ignore file can be read, keying its read failure apart from the
# warnings about its lines (``read_warnings.warn_once``).
_READ_CHECK = "read"


def _load_ignore_file(
    path: pathlib.Path, source_name: str, view: state_dir.View, published: cache.Published | None
) -> tuple[tuple[_Pattern, ...], int | None]:
    """The patterns of the ignore file at ``path`` and its ``st_mtime_ns``, both read through
    ``view`` with ``published``: the time first (``View.stat``), then the bytes
    (``workspace.read_bytes``), so bytes written between the two reads come with an older time,
    and the next check finds the file changed and reads it again. Each warning about the file
    is given once per process while it is unchanged on disk (``read_warnings.warn_once``),
    however many filters read it; a read that finds the file readable, absent, or with no
    pattern to name, shows the problem named before gone, so it is named again if it comes back.

    The file is read as bytes, as git reads it, so no content can make it fail: a byte that is
    not UTF-8 matches the same byte in a name.
    """
    try:
        mtime_ns = view.stat(path).st_mtime_ns
        data = workspace.read_bytes(view, path, published)
    except FileNotFoundError:
        read_warnings.forget(logger, path, _READ_CHECK)
        read_warnings.forget(logger, path)
        return (), None
    except OSError as e:
        read_warnings.warn_once(
            logger,
            path,
            read_warnings.mtime_ns(path),
            f"Failed to read {source_name}: {e}",
            check=_READ_CHECK,
        )
        return (), None
    read_warnings.forget(logger, path, _READ_CHECK)
    warned = False

    def warn(message: str) -> None:
        nonlocal warned
        warned = True
        read_warnings.warn_once(logger, path, mtime_ns, message)

    patterns = _parse(data, source_name, warn)
    if not warned:
        read_warnings.forget(logger, path)
    return patterns, mtime_ns


def _parse(data: bytes, source_name: str, warn: Callable[[str], None]) -> tuple[_Pattern, ...]:
    """Parse an ignore file's bytes as git's ``add_patterns_from_buffer`` and
    ``parse_path_pattern`` do, giving each warning about a line to ``warn``."""
    data = data.removeprefix(b"\xef\xbb\xbf")
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    patterns = list[_Pattern]()
    for line_number, raw in enumerate(lines, start=1):
        # git ends a line at the CR before its LF, then reads it as a C string: up to a NUL
        line = _trim_trailing_spaces(raw.removesuffix(b"\r").partition(b"\0")[0])
        if not line or line.startswith(b"#"):
            continue
        text = line.decode("utf-8", "backslashreplace")
        negated = line.startswith(b"!")
        body = line[1:] if negated else line
        dir_only = body.endswith(b"/")
        if dir_only:
            body = body[:-1]
        basename = b"/" not in body
        if not basename:
            body = _merge_starstar_components(body.removeprefix(b"/"))
        compiled = wildmatch.compile_pattern(body)
        if compiled is None:
            warn(
                f"Invalid pattern on line {line_number} of {source_name}: '{text}' - git never "
                + "matches it (a lone trailing backslash, or an unclosed or unknown [...] class)"
            )
            continue
        classes, star_runs = compiled
        start = 0 if basename else wildmatch.wildmatch_start(wildmatch.literal_length(body))
        recursing = wildmatch.recursing_runs(body, star_runs, start, not basename)
        if recursing <= wildmatch.MAX_STAR_RUNS:
            match = (
                wildmatch.name_matcher(body, classes)
                if basename
                else wildmatch.path_matcher(body, classes)
            )
            input_match = match
        elif negated:
            # It matches every member, so it can only keep a file git would leave out (a rerun
            # too many), never leave out a file git keeps (a stage that should rerun). It matches
            # no input directory: there matching would decide the input is not ignored, turn a
            # whole input into a filtered one, and let an earlier ``build/`` leave out a file.
            warn(
                f"Negation on line {line_number} of {source_name} ('{text}') has {recursing} "
                + "runs of '*' that try more than one place; Pivot matches at most "
                + f"{wildmatch.MAX_STAR_RUNS}, so it takes it to match every member and no input "
                + "directory. Shorten it."
            )
            match, input_match = _matches_everything, _matches_nothing
        else:
            # It matches no member, which can only keep a file git leaves out. It matches every
            # input directory: where git ignores the input, filtering it instead could leave out
            # a file git counts (``IgnoreFilter.member_filter`` hashes an ignored input whole).
            warn(
                f"Pattern on line {line_number} of {source_name} ('{text}') has {recursing} "
                + "runs of '*' that try more than one place; Pivot matches at most "
                + f"{wildmatch.MAX_STAR_RUNS}, so it takes it to match no member and every input "
                + "directory, so an input is hashed whole unless a later line unignores it and "
                + "every directory above it. Shorten it."
            )
            match, input_match = _matches_nothing, _matches_everything
        patterns.append(
            _Pattern(
                text=text,
                source=f"{source_name}:{line_number}",
                negated=negated,
                dir_only=dir_only,
                basename=basename,
                match=match,
                input_match=input_match,
            )
        )
    return tuple(patterns)


def _matches_everything(_path: bytes) -> bool:
    """A match of a line too long to match as git does (``wildmatch.MAX_STAR_RUNS``)."""
    return True


def _matches_nothing(_path: bytes) -> bool:
    """A match of a line too long to match as git does (``wildmatch.MAX_STAR_RUNS``)."""
    return False


def _merge_starstar_components(body: bytes) -> bytes:
    """``body``, a pattern holding a ``/``, with each run of consecutive whole ``**/``
    components cut to one.

    A whole ``**/`` (one starting the pattern or a component, and followed by ``/``) matches
    any number of directories, none included, so ``**/**/`` matches what ``**/`` matches. Each
    one more costs ``dowild`` another level of trying every split of the path: 256 of them took
    minutes on one deep path. A run of ``*`` inside a class, after a backslash, or not filling
    its component is left as it is.
    """
    out = bytearray()
    size = len(body)
    index = 0
    component_start = True  # the next byte starts the pattern or a component
    after_starstar = False  # ``out`` ends with a whole "**" component and its "/"
    while index < size:
        byte = body[index]
        if byte == 0x2A:  # "*"
            end = index
            while end < size and body[end] == 0x2A:
                end += 1
            if end - index >= 2 and component_start and end < size and body[end] == 0x2F:
                if not after_starstar:
                    out += body[index : end + 1]
                after_starstar = True
                index = end + 1
                continue
            out += body[index:end]
            index = end
        elif byte == 0x5C:  # "\": it and the byte it escapes
            out += body[index : index + 2]
            index += 2
        elif (
            byte == 0x5B  # "["
            and (compiled := wildmatch.compile_class(body, index)) is not None
        ):
            out += body[index : compiled.end + 1]
            index = compiled.end + 1
        else:
            out.append(byte)
            index += 1
            component_start = byte == 0x2F
            after_starstar = False
            continue
        component_start = False
        after_starstar = False
    return bytes(out)


def _trim_trailing_spaces(line: bytes) -> bytes:
    """git's ``trim_trailing_spaces``: drop trailing spaces a backslash does not escape."""
    last_space: int | None = None
    index = 0
    while index < len(line):
        byte = line[index]
        if byte == 0x20:
            if last_space is None:
                last_space = index
        elif byte == 0x5C:
            index += 1
            if index >= len(line):
                return line
            last_space = None
        else:
            last_space = None
        index += 1
    return line if last_space is None else line[:last_space]
