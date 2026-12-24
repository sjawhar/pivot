import os
import pathlib
import pickle
from collections.abc import Collection
from difflib import get_close_matches
from typing import ClassVar, override

from pivot import display

# Fuzzy matching constants
_FUZZY_CUTOFF = 0.6
_FUZZY_MIN_LENGTH = 3


def _fuzzy_suggest(query: str, candidates: list[str]) -> str | None:
    """Return best fuzzy match if found, else None."""
    if not candidates or len(query) < _FUZZY_MIN_LENGTH:
        return None
    matches = get_close_matches(query, candidates, n=1, cutoff=_FUZZY_CUTOFF)
    return matches[0] if matches else None


class PivotError(Exception):
    """Base exception for Pivot errors."""

    def format_user_message(self) -> str:
        """Format a user-friendly error message: its text, a composed message kept as such
        (``display.text_of``)."""
        return display.text_of(self)

    def get_suggestion(self) -> str | None:
        """Return actionable suggestion for resolving the error."""
        return None


class ValidationError(PivotError):
    """Raised when stage validation fails."""


class StageDefinitionError(ValidationError):
    """Raised when a stage function has invalid annotations (return type, deps, etc)."""


class SecurityValidationError(PivotError):
    """Raised for security-sensitive validation failures (path traversal, injection attacks).

    Inherits from PivotError (not ValidationError) to ensure security errors
    are never accidentally caught by broad ValidationError handlers.
    """


class InvalidPathError(ValidationError):
    """Raised when a path is invalid (e.g., resolves outside project root)."""


class OutputPathConflictError(ValidationError):
    """Raised when two outputs resolve to the same workspace path, or one lies inside another."""

    @override
    def get_suggestion(self) -> str:
        return "Rename a stage, pipeline or output so each output has its own path"


class OutputOwnershipError(ValidationError):
    """Raised when replacing an output would delete a user-owned path."""


class MemberRecordError(PivotError):
    """Raised when Pivot cannot record a stage's `*.pvt` member before writing it, so it does
    not write the member."""


class DAGError(PivotError):
    """Base class for DAG-related errors."""


class CyclicGraphError(DAGError):
    """Raised when DAG contains cycles."""

    @override
    def get_suggestion(self) -> str:
        return "Check stage dependencies for circular references"


class DependencyNotFoundError(DAGError):
    """Raised when a dependency doesn't exist.

    With ``directory``, the dependency is an existing directory that holds the missing tracked
    file ``input_path``."""

    _stage: str
    _dep: str
    _available: list[str]
    _input_path: pathlib.Path | None
    _input_path_display: str | None
    _directory: pathlib.Path | None
    _directory_display: str | None

    def __init__(
        self,
        stage: str,
        dep: str,
        available_outputs: list[str] | None = None,
        input_path: pathlib.Path | None = None,
        input_path_display: str | None = None,
        directory: pathlib.Path | None = None,
        directory_display: str | None = None,
    ) -> None:
        self._stage = stage
        self._dep = dep
        self._available = available_outputs or []
        self._input_path = input_path
        self._input_path_display = input_path_display
        self._directory = directory
        self._directory_display = directory_display
        if input_path is None:
            message = (
                f"Stage '{stage}' depends on '{dep}' which is not produced by any stage "
                + "and does not exist on disk"
            )
        else:
            display_path = input_path_display or str(input_path)
            if directory is None:
                message = (
                    f"Stage '{stage}' depends on input '{dep}' (path {display_path}), "
                    + "which does not exist"
                )
            else:
                message = (
                    f"Stage '{stage}' depends on directory '{dep}' "
                    + f"(path {directory_display or directory}), which holds tracked file "
                    + f"'{display_path}' that does not exist"
                )
        super().__init__(message)

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def input_path(self) -> pathlib.Path | None:
        """The missing input's filesystem path; None for a missing stage output. For a
        dependency on a directory that holds a missing tracked file, that file's path."""
        return self._input_path

    @property
    def directory(self) -> pathlib.Path | None:
        """The path of the directory dependency that holds the missing tracked file
        ``input_path``; None for a dependency that is missing itself."""
        return self._directory

    @override
    def format_user_message(self) -> str:
        msg = display.text_of(self)
        if match := _fuzzy_suggest(self._dep, self._available):
            msg = display.compose("{msg}\n  Did you mean: '{match}'?", msg=msg, match=match)
        return msg

    @override
    def get_suggestion(self) -> str:
        return "Ensure the file exists or is produced by another stage"

    @override
    def __reduce__(
        self,
    ) -> tuple[
        type,
        tuple[
            str,
            str,
            list[str],
            pathlib.Path | None,
            str | None,
            pathlib.Path | None,
            str | None,
        ],
    ]:
        return (
            self.__class__,
            (
                self._stage,
                self._dep,
                self._available,
                self._input_path,
                self._input_path_display,
                self._directory,
                self._directory_display,
            ),
        )


class MultipleDependencyError(DAGError):
    """Raised when multiple dependencies are missing."""

    _errors: list[DependencyNotFoundError]

    def __init__(self, errors: list[DependencyNotFoundError]) -> None:
        self._errors = errors
        super().__init__(f"{len(errors)} missing dependency error(s)")

    @property
    def errors(self) -> list[DependencyNotFoundError]:
        return self._errors

    @override
    def format_user_message(self) -> str:
        header = f"{len(self._errors)} missing dependency error(s):"
        lines = [
            display.compose("  - {message}", message=err.format_user_message())
            for err in self._errors
        ]
        return display.join("\n", [header, *lines])

    @override
    def get_suggestion(self) -> str:
        return "Ensure all dependency files exist or are produced by other stages"

    @override
    def __reduce__(self) -> tuple[type, tuple[list[DependencyNotFoundError]]]:
        return (self.__class__, (self._errors,))


class StageNotFoundError(DAGError):
    """Raised when a requested stage doesn't exist."""

    _unknown: list[str]
    _available: list[str]

    def __init__(
        self,
        unknown_stages: list[str],
        available_stages: list[str] | None = None,
    ) -> None:
        self._unknown = unknown_stages
        self._available = available_stages or []
        super().__init__(f"Unknown stage(s): {', '.join(unknown_stages)}")

    @override
    def format_user_message(self) -> str:
        msg = display.text_of(self)
        if self._available:
            # Limit to 3 suggestions to avoid overwhelming output
            suggestions = [
                f"'{u}' -> '{m}'"
                for u in self._unknown[:3]
                if (m := _fuzzy_suggest(u, self._available))
            ]
            if suggestions:
                msg = display.compose(
                    "{msg}\n  Did you mean: {suggestions}?",
                    msg=msg,
                    suggestions=", ".join(suggestions),
                )
                if len(self._unknown) > 3:
                    msg = display.compose(
                        "{msg}\n  (showing first 3 of {count} unknown stages)",
                        msg=msg,
                        count=len(self._unknown),
                    )
        return msg

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot list' to see available stages"

    @override
    def __reduce__(self) -> tuple[type, tuple[list[str], list[str]]]:
        return (self.__class__, (self._unknown, self._available))


class TargetsLeftOutError(DAGError):
    """Raised after a run across all pipelines that keeps going past failures
    (``repro --all --keep-going``) left out named targets: each one's stage, or a stage upstream
    of it, has a missing input. ``causes`` maps each target, as given, to that input's error. The
    run ran every other target first."""

    _causes: dict[str, DependencyNotFoundError]

    def __init__(self, causes: dict[str, DependencyNotFoundError]) -> None:
        self._causes = causes
        noun = "target" if len(causes) == 1 else "targets"
        lines = [f"The run left out {len(causes)} {noun} for a missing input:"]
        lines.extend(f"  - {target}: {cause}" for target, cause in causes.items())
        super().__init__(display.join("\n", lines))

    @override
    def get_suggestion(self) -> str:
        return "Ensure each missing file exists or is produced by another stage, then run again"

    @override
    def __reduce__(self) -> tuple[type, tuple[dict[str, DependencyNotFoundError]]]:
        return (self.__class__, (self._causes,))


class PivotDBWriteTimeoutError(PivotError):
    """Raised when a StateDB write lock cannot be acquired in time."""

    @override
    def get_suggestion(self) -> str:
        return "Another pivot process may be holding the write lock. Check for zombie processes."


class ExecutionError(PivotError):
    """Raised when pipeline execution fails."""


class RunStopped(BaseException):  # noqa: N818 - names the event, as KeyboardInterrupt does
    """A stopped run ended one of its waits: a stage's settle waiting for the engine's
    fingerprinting lock, for an artifact lock, for the cache's naming lock or turnstile (its
    registration or a row restore), for an output's restore lock, or for the read of the stage's
    remote run-cache row; a template's expansion waiting for an artifact lock on its producer's
    directory; or the removal of instances no plan holds, an expansion's or the run start's,
    waiting for an artifact lock. It is no ``Exception``, so a stage's error rule passes it as it
    passes cancellation: a settle's stage ends cancelled, with no decision, as an expansion's
    template does, and a removal removes no more instances."""

    # The lines of the libraries' warnings a stopped settle's row read logged before the stop,
    # which its stage shows where it had started (``settle.settle_stage``)
    remote_logs: tuple[str, ...] = ()


class UnsendableValueError(PivotError, pickle.PicklingError):
    """Raised while the coordinator pickles a stage for its worker, before the stage runs, for an
    object the stage reads from outside its own body that the worker cannot import as the same
    object and whose own type cannot pickle it whole (``executor.core.Pickler``). Its message is
    one line: the binding that holds the object, the object's own type and the fix, to make it
    inside the stage's code. The error the pickler raises has as its ``__cause__`` the pickle error
    that refused the object. loky's feeder replaces that error with its own, so for the engine's
    output ``executor.core.StageCall.refusal_for`` builds a new one from the recorded message
    alone, with no cause and no traceback. The pickler of a stage's own process pools raises it
    too (``executor.core._JobPickler``), for an object that advertises a function's name and that
    the pool can neither send by reference nor pickle with its own type's reduce; there it reaches
    the stage as the ``__cause__`` of the ``pickle.PicklingError`` that
    ``executor.core._forking_reducer_override`` raises."""


class CacheError(PivotError):
    """Base class for cache-related errors."""


class OutputMissingError(CacheError):
    """Raised when a stage did not produce a declared output."""


class CacheRestoreError(CacheError):
    """Raised when restoring outputs from cache fails."""


class UnreadableLinkError(CacheError):
    """A symlink inside a directory artifact that Pivot cannot classify: reading it, or stating
    what it points to, failed with an error other than "no such file" (EIO, ESTALE, EACCES).

    Pivot cannot tell a symlink checkout's link from a user symlink without reading it, so the
    command refuses: leaving the link out would record the directory without one of its files,
    and restoring the directory over it would remove a link that may be the user's. It is not an
    OSError, so no handler that reads an OSError as "missing" or "changed" catches it.
    """

    path: str
    reason: str

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        display_path = f"'{path}'" if path.isprintable() else repr(path)
        super().__init__(
            f"Cannot read symlink {display_path}: {reason}. Make the link and what it points to "
            + "readable, or remove the link."
        )

    @override
    def __reduce__(self) -> tuple[type, tuple[str, str]]:
        return (self.__class__, (self.path, self.reason))


class NotAFileError(OSError):
    """A path Pivot reads as a file holds something else, symlinks followed: a FIFO, a socket or
    a device, which Pivot never reads (the rule ``storage.regular_file.open_regular_file``
    states). ``kind`` names what is there ("a FIFO", ``storage.regular_file.entry_kind``). A
    directory raises ``IsADirectoryError`` instead, as ``open`` does.

    It is an OSError, so every caller that handles a file it cannot read handles this one: a
    dependency is unreadable, an output differs from its lock. It carries no error number, and
    its text is ``Is <kind>, not a regular file: <path>``.
    """

    kind: str

    def __init__(self, path: str, kind: str) -> None:
        self.kind = kind
        super().__init__(None, f"Is {kind}, not a regular file", path)

    @override
    def __str__(self) -> str:
        return f"{self.strerror}: {_path_text(self.filename)}"

    @override
    def __reduce__(self) -> tuple[type, tuple[str, str]]:
        return (self.__class__, (self.filename, self.kind))


class UncachedIncrementalOutputError(CacheError):
    """Raised when an incremental output exists without a cache entry."""


class CacheCollectionRefusedError(CacheError):
    """Raised when `pivot gc` will not collect a cache, having removed nothing.

    The message is the whole explanation: which cache, why it was refused, and what the user
    can run instead.
    """


class RestartedIncrementalOutputError(CacheError):
    """Raised when an older pivot rewrote the lock this pivot wrote for a stage with an
    incremental output (``lock.restart_proofs``): that pivot may have restarted the output
    from empty."""


class CacheModeCollisionError(CacheError):
    """A HARDLINK/SYMLINK checkout shares the cache object's own permissions and found it
    already recorded with the wrong executable bit, with no COPY fallback available.

    This happens when two files with identical content disagree on their executable bit (the
    cache key is content-only) or when a cache object was populated by a path that does not
    know a file's intended executable bit (e.g. `pivot pull`, which downloads by hash alone).
    Pivot never changes a published cache object, so only a private copy, or the object deleted
    and published again from bytes that carry the right bit, can give the file its bit.
    """

    @override
    def get_suggestion(self) -> str:
        return (
            "Add CheckoutMode.COPY to checkout_modes (cache: checkout_mode: [..., copy] in "
            ".pivot/config.yaml) so checkout can fall back to a private, correctly-permissioned "
            "copy instead of sharing the cache object's own permissions; or delete the cache "
            "object the error names, then re-run what produced the file (`pivot repro --force "
            "<stage>`, `pivot track --force <path>`) to publish it with the right bit; until it "
            "is published again, any workspace file symlinked to it is broken"
        )


class CorruptListingError(CacheError):
    """A directory listing is malformed or cannot be read, or its bytes do not hash to the
    directory hash its lock or ``.pvt`` records. The message names the file.

    Each subclass names one kind of refusal. Every handler of this class catches them all, and
    the plain CLI names no class: only ``repro --tui``'s shutdown text, which names the error's
    class (``cli._run_common.run_tui_with_engine``), shows a subclass's name.

    One rule decides whether a remedy follows the error, and every printer that appends a remedy
    uses it (``with_remedy`` for a line, ``get_suggestion`` for a tip): an error whose
    ``__cause__`` is an ``OSError`` prints alone (``remedy`` is empty). Its message names the
    entry and the operating system's reason, which is what to put right: a cache object that
    cannot be read, which the remedy's ``pivot track --force`` would fail to read again until
    access is given back, or a directory, or a link to one, in the way of a listing file that
    ``listing.write`` cannot remove, whose message says what to move aside. For any other error,
    ``remedy`` is its class's ``REMEDY``. ``listing._warn_stale``, which warns of a committed
    file passed over rather than of an error, prints this class's ``REMEDY`` without the rule:
    the refusal it warns of never has an ``OSError`` cause."""

    REMEDY: ClassVar[str] = (
        "`git checkout <the revision its lock or .pvt came from> -- <file>` restores the one "
        + "committed with it. If no copy is left, `pivot repro --force <stage>` rewrites a "
        + "stage's listing; for a tracked directory, rename whatever is at its committed listing "
        + "path, the `.pvt.listing` beside its `.pvt`, to an unused name in the same directory, "
        + "then, with the directory present, `pivot track --force <path>` writes its listing again"
    )
    """What puts the file right, on one line, as it prints after the error and ``". "``. The
    listing may be stale in git's index as well (a lock put back without it, a merge), so
    ``git checkout -- <file>`` alone can change nothing. ``pivot track --force`` replaces nothing
    at a listing path but a listing pivot wrote for that directory (``cli.track``), so the
    tracked-directory step renames whatever is there first."""

    @property
    def remedy(self) -> str:
        """The remedy that follows this error by the class's rule; ``""`` for none."""
        return "" if isinstance(self.__cause__, OSError) else self.REMEDY

    def with_remedy(self) -> str:
        """The message, followed by ``". "`` and the ``remedy`` when there is one."""
        remedy = self.remedy
        return f"{self}. {remedy}" if remedy else str(self)

    @override
    def get_suggestion(self) -> str:
        remedy = self.remedy
        if not remedy:
            return ""
        return f"`pivot pull` fetches the cache's copy of a listing a remote holds. {remedy}"


class ListingUnavailableError(CorruptListingError):
    """A directory's listing is unavailable, though a cache was read for it: the committed
    listing file is refused (stale, empty or unreadable, or a directory or a symlink to one in
    its place) and the cache holds no copy of it to fall back on (the listing is lost, as in a
    fresh clone), when the message is that refusal's and ``__cause__`` the refusal; or the
    cache's listing object cannot be read, when the message names the object with the operating
    system's reason and ``__cause__`` is the ``OSError``. ``storage.listing`` raises it at those
    two sites alone. A read with no cache raises the committed file's own refusal, and a prefix
    directory of the cache that cannot be searched raises its ``OSError`` as it is. A restore in
    leave-out mode leaves such a directory missing (``executor.tracked_restore``); every other
    reader takes it as any ``CorruptListingError``."""


class ListingCollisionError(CorruptListingError):
    """Two listings at one directory hash hold different bytes: a committed listing file, or the
    bytes being stored (``listing.store_object``), beside the cache's listing object. Pivot
    cannot tell which one is the directory's listing."""

    REMEDY: ClassVar[str] = (
        "Keep both until you know which one lists the directory's files, then move the other "
        + "one aside: the committed file to an unused name in the same directory, or the "
        + "cache's copy out of the cache"
    )
    """Neither copy is known to be the directory's listing, and ``listing.store_object`` refuses
    other bytes at the hash of the cache's copy, so the class remedy's steps can meet the same
    collision again."""


class CachedListingHashError(CorruptListingError):
    """The cache's listing object holds bytes that do not hash to the directory hash it is
    stored under (``storage.listing``)."""

    REMEDY: ClassVar[str] = (
        "Remove the cache's copy the error names, whose bytes hash to another value than the "
        + "directory hash; then "
        + CorruptListingError.REMEDY
    )
    """``listing.store_object`` refuses to store a listing over that copy, so the class remedy's
    ``pivot track --force`` of the directory it lists meets it again until it is removed."""


class ListingRecordMismatchError(CorruptListingError):
    """The listing's bytes hash to the directory hash its record names, but they do not decode,
    or they list another file count or size than the record holds: the listing is that
    directory's, and the record (or this pivot) is what does not fit."""

    REMEDY: ClassVar[str] = (
        "The listing is the directory's, but this pivot cannot decode it, or it does not fit the "
        + "record that names it. If a newer pivot wrote the listing, use that pivot. Otherwise the "
        + "record is wrong: `git checkout <the revision the lock or .pvt came from> -- "
        + "<the lock or .pvt>` restores the one committed with the listing, then "
        + "`pivot checkout <path>` restores a tracked directory. If no copy is left, "
        + "`pivot repro --force <stage>` rewrites a stage's lock without its run-cache row, "
        + "and, with a tracked directory present, `pivot track --force <path>` rewrites its `.pvt`"
    )


class ListingMissingError(CacheError):
    """Neither the committed listing file nor the cache holds a directory's listing."""

    @override
    def get_suggestion(self) -> str:
        return "Commit the listing file beside its lock or .pvt, or run 'pivot pull'"


class ObjectReadError(CacheError):
    """``pivot.read_by_hash`` cannot hand its stage the object a content hash names: the value is
    not a content hash, neither the cache nor the remote holds the object, or the bytes found do
    not hash to it. The message names the hash and why. ``pivot.output_hash`` raises it when
    called inside a stage run, whose inputs do not include the lock it reads."""


class ParamsError(PivotError):
    """Raised when parameter validation or loading fails."""


class LoaderError(PivotError):
    """Raised when a loader cannot read or write a stage's file, naming the file and why."""


class PlotsError(PivotError):
    """Raised when plot processing fails."""


class TrackedFileMissingError(CacheError):
    """Raised when .pvt tracked files are missing (user should run pivot checkout).

    ``overlaps`` maps a missing file to how it overlaps a stage output
    (``ownership.tracked_output_refusal``). Such a file stops a run even when the run tolerates
    missing files (``executor.core.verify_tracked_files``'s ``tolerate_missing``).
    ``restore_failed`` holds missing files whose ``--checkout-missing`` restore failed, with a
    ``Cannot restore`` warning naming why (``executor.tracked_restore``); the error keeps those
    it lists and says so for each, not that the local cache lacks it."""

    _missing: list[str]
    _checkout_attempted: bool
    _overlaps: dict[str, str]
    _restore_failed: list[str]
    _every_restore_failed: bool

    def __init__(
        self,
        missing_files: list[str],
        checkout_attempted: bool = False,
        overlaps: dict[str, str] | None = None,
        restore_failed: Collection[str] | None = None,
    ) -> None:
        self._missing = missing_files
        self._checkout_attempted = checkout_attempted
        # None: no listed file overlaps a stage output
        self._overlaps = {} if overlaps is None else overlaps
        # None: no file's restore failed
        failed = frozenset[str]() if restore_failed is None else frozenset(restore_failed)
        self._restore_failed = [path for path in missing_files if path in failed]
        # Each listed file's restore failed: none is one the local cache lacks
        self._every_restore_failed = 0 < len(self._restore_failed) == len(missing_files)
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        failed = set(self._restore_failed)
        lines = list[str]()
        for path in self._missing:
            notes = [self._overlaps[path]] if path in self._overlaps else []
            if path in failed:
                notes.append("its restore failed")
            lines.append(f"  - {path}: {'; '.join(notes)}" if notes else f"  - {path}")
        if not self._checkout_attempted:
            reason = "These files are tracked by Pivot but don't exist on disk."
        elif not failed:
            reason = "These files are not in local cache."
        elif self._every_restore_failed:
            reason = "Their restore failed: a 'Cannot restore' warning above names each cause."
        else:
            reason = (
                "A 'Cannot restore' warning above names the cause of each restore that failed. "
                + "The other files are not in local cache."
            )
        message = display.compose(
            "The following tracked files are missing:\n{missing}\n\n{reason}",
            missing=display.join("\n", lines),
            reason=reason,
        )
        if self._overlaps:
            message = display.compose(
                "{message}\nPivot does not run a stage whose output overlaps a file above. "
                + "That stage replaces its output when it runs.",
                message=message,
            )
        return message

    @override
    def get_suggestion(self) -> str:
        if self._checkout_attempted:
            if self._every_restore_failed:
                return "Fix what each 'Cannot restore' warning above names, then run again"
            return "Run 'pivot pull' to fetch from remote storage"
        if len(self._missing) == 1:
            return f"Run 'pivot checkout {self._missing[0]}' to restore, or 'pivot checkout --only-missing' to restore all missing files"
        return "Run 'pivot checkout --only-missing' to restore missing files, or 'pivot run --checkout-missing' to restore and run"

    @override
    def __reduce__(self) -> tuple[type, tuple[list[str], bool, dict[str, str], list[str]]]:
        return (
            self.__class__,
            (self._missing, self._checkout_attempted, self._overlaps, self._restore_failed),
        )


class GetError(PivotError):
    """Base class for get command errors."""


class RevisionNotFoundError(GetError):
    """Raised when git revision cannot be resolved."""


class TargetNotFoundError(GetError):
    """Raised when target is not found at specified revision."""


class CacheMissError(GetError):
    """Raised when file cannot be retrieved from cache, git, or remote."""

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot pull' to fetch from remote, or re-run the stage to regenerate"


class RemoteError(PivotError):
    """Base class for remote storage errors."""


class RemoteNotFoundError(RemoteError):
    """Raised when a named remote doesn't exist in configuration."""

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot remote list' to see available remotes"


class RemoteConnectionError(RemoteError):
    """Raised when connection to remote storage fails."""

    @override
    def get_suggestion(self) -> str:
        return "Check network connection and remote credentials"


class RemoteUnreachableError(RemoteConnectionError):
    """Raised when a connection to the remote cannot be made after the retries: a DNS failure, a
    refused connection, a connect timeout, a TLS failure or a proxy that cannot be connected to.
    A run-cache row read also raises it when a read times out or an OS error such as a reset
    breaks the connection before the answer begins. The backend decides which reads it retries.
    A connection the remote closed with no answer, and an answer that broke off, are that read's
    own ``RemoteConnectionError``. Every object of the remote fails the same way,
    unlike a failure of one object on a remote that answered."""


class RemoteAccessDeniedError(RemoteConnectionError):
    """Raised when the remote answered and refused the request (HTTP 403): the credentials
    work and lack the permission the message names. A caller that catches
    ``RemoteConnectionError`` catches it too."""


class RemoteRowTooLargeError(RemoteError):
    """Raised when a run-cache row exceeds ``remote.keys.MAX_ROW_BYTES``: the backend refuses
    it without reading the body if the reported length exceeds the cap. Otherwise,
    ``remote.keys.read_row_body`` refuses it as soon as it reads one byte past the cap.
    Callers treat the row as unreadable."""


class InvalidRemoteURLError(RemoteError):
    """Raised when remote URL is malformed or uses unsupported scheme."""

    @override
    def get_suggestion(self) -> str:
        return "Use format: s3://bucket/prefix or gs://bucket/prefix"


class RemoteTransferError(RemoteError):
    """Raised when file transfer to/from remote fails."""

    @override
    def get_suggestion(self) -> str:
        return "Check network connection and remote permissions"


class RemoteNotConfiguredError(RemoteError):
    """Raised when no remote is configured."""

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot config set remotes.<name> <url>' to configure a remote"


class UnknownTargetError(RemoteError):
    """Raised when a push, fetch or pull target is neither a stage, a stage output nor a
    tracked path."""

    targets: list[str]

    def __init__(self, targets: list[str]) -> None:
        self.targets = targets
        quoted = ", ".join(f"'{target}'" for target in targets)
        noun = "Target" if len(targets) == 1 else "Targets"
        verb = "is" if len(targets) == 1 else "are"
        super().__init__(f"{noun} {quoted} {verb} not a stage, stage output or tracked path")

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot list' to see stages, or 'pivot track' to track a file"

    @override
    def __reduce__(self) -> tuple[type, tuple[list[str]]]:
        return (self.__class__, (self.targets,))


class ConfigError(PivotError):
    """Base class for configuration errors."""


class ConfigReadError(ConfigError):
    """A config file that exists cannot be opened or read. Where it is the project's own, the
    run fails on it before any stage, so the state-directory check every surface of the run
    makes first takes it (``state_dir.start_refusal``)."""


class EmptyStateDirError(ConfigError):
    """Raised when a project config's ``core.state_dir`` is the empty string."""


class StateDirTargetError(ConfigError):
    """``core.state_dir`` names a path that cannot become a directory this process writes.

    A state-directory record keeps it as the root's resolution, with the outcome decided once
    with the value: the stages keep their state in ``.pivot``, and ``fallback`` says what a
    command that needs the configured directory gets. True: ``.pivot`` as well, so every reader
    uses ``.pivot``; it is true only where Pivot 0.5.2 ran such a command. False: ``path``,
    where the command fails as 0.5.2 failed. ``path`` is the directory the value names.
    """

    path: pathlib.Path
    fallback: bool

    def __init__(self, message: str, path: pathlib.Path, fallback: bool) -> None:
        super().__init__(message)
        self.path = path
        self.fallback = fallback

    @override
    def __reduce__(self) -> tuple[type, tuple[str, pathlib.Path, bool]]:
        return (self.__class__, (display.text_of(self), self.path, self.fallback))


class ConfigValidationError(ConfigError):
    """Raised when config value fails validation."""


class ConfigKeyError(ConfigError):
    """Raised when config key is unknown or invalid."""

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot config list' to see available config keys"


class InitError(PivotError):
    """Base class for initialization errors."""


class AlreadyInitializedError(InitError):
    """Raised when project is already initialized."""

    @override
    def get_suggestion(self) -> str:
        return "Use --force to reinitialize"


class ProjectNotInitializedError(InitError):
    """Raised when no .pivot directory exists above the current directory."""

    @override
    def get_suggestion(self) -> str:
        return "Run 'pivot init' in your project root to initialize Pivot"


class PipelineConfigError(PivotError):
    """Raised when pipeline configuration is invalid."""


class PipelineNotFoundError(PivotError):
    """Raised when no pipeline is found (no pipeline.py)."""

    @override
    def get_suggestion(self) -> str:
        return "Create pipeline.py to define your pipeline"


class HiddenDependencyError(PivotError):
    """A project module would hide a module imported by Pivot's child processes
    (``executor.admission.refuse_hidden_dependencies``)."""


def describe_error(error: BaseException) -> str:
    """The text a user reads for ``error``, never a Python repr.

    A PivotError keeps its own message, a composed one kept as such (``display.text_of``). An
    OSError is the operating system's message and the path or paths it names, with no exception
    class: ``<strerror>: <path>``, ``<strerror>: <path> -> <path2>``, or ``<strerror>`` when it
    names no path; one raised with its own message and no error number keeps that message. Any
    other exception is one pivot did not expect, named by its type: ``Unexpected <type>:
    <message>``.
    """
    message = display.text_of(error)
    if isinstance(error, PivotError):
        return message or type(error).__name__
    if isinstance(error, OSError):
        if error.strerror:
            names = (error.filename, error.filename2)
            paths = [_path_text(name) for name in names if name is not None]
            return f"{error.strerror}: {' -> '.join(paths)}" if paths else error.strerror
        if message:
            return message
    kind = type(error).__name__
    if not message:
        return f"Unexpected {kind}"
    return display.compose("Unexpected {kind}: {message}", kind=kind, message=message)


def _path_text(name: object) -> str:
    """A path an OSError names, as text; one that is empty or would not print on one line is
    quoted with its escapes, as the exception's own text quotes it."""
    text = os.fsdecode(name) if isinstance(name, bytes) else str(name)
    return text if text and text.isprintable() else repr(text)
