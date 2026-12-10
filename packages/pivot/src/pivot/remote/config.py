from __future__ import annotations

import enum
import logging
import re
from typing import TYPE_CHECKING

from pivot import config_files, display, exceptions
from pivot.config import io as config_io
from pivot.config import models as config_models

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


class RemoteScheme(enum.StrEnum):
    """URL scheme of a remote cache backend."""

    S3 = "s3"
    GS = "gs"


REMOTE_URL_FORMATS = "s3://bucket/prefix or gs://bucket/prefix"

_REMOTE_URL_PATTERN = re.compile(
    rf"({'|'.join(re.escape(scheme) for scheme in RemoteScheme)})://([^/]+)(/.*)?"
)

# Cloud Storage's bucket naming rules, checked for gs:// only: gcloud-aio-storage puts the bucket
# into the request path unquoted, so ``?``, ``#``, ``%``, whitespace or a newline would bend it.
# s3:// buckets are not checked here; botocore validates and quotes them itself, and S3 also takes
# names these rules exclude (legacy uppercase names, access point and Outposts ARNs).
_GCS_BUCKET_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?")
_GCS_BUCKET_RULE = (
    "lowercase letters, digits, '.', '-' and '_', starting and ending with a letter or digit"
)

# S3 accepts the colon resource separator in these access point ARN shapes. Keep this check
# structural: botocore owns the remaining ARN validation.
# https://docs.aws.amazon.com/IAM/latest/UserGuide/reference-arns.html#arns-syntax
_S3_ACCESS_POINT_ARN = re.compile(
    r"arn:aws(?:-[a-z]+)*:s3(?:-object-lambda|-outposts)?:[a-z0-9-]*:[0-9]{12}:"
    + r"(?:outpost:[a-z0-9-]+:)?accesspoint:[a-z0-9.-]+"
)


def _unparsable_remote_url(shown: str) -> exceptions.InvalidRemoteURLError:
    """The refusal of a remote URL Pivot cannot parse, the URL shown as ``shown``."""
    return exceptions.InvalidRemoteURLError(
        f"Invalid remote URL: {shown}. Expected format: {REMOTE_URL_FORMATS}"
    )


def validate_remote_url(url: str) -> tuple[RemoteScheme, str, str]:
    """Validate and parse an s3:// or gs:// remote URL. Returns (scheme, bucket, prefix).

    Refuse first a URL holding a character of ``display.CONTROL_CHARACTER`` anywhere, then a URL
    the grammar does not match whole, each as a URL Pivot cannot parse. Then refuse a raw bucket
    part holding ``@``, or ``:`` unless it is an S3 access point ARN for ``s3://``. A gs://
    bucket must also follow Cloud Storage's naming rules. An s3:// URL is otherwise accepted on
    the grammar alone, leaving the bucket to botocore. Every refusal shows the URL as
    ``display.redact_remote_url`` gives it, with no text past its scheme, including for library
    callers.
    """
    if display.CONTROL_CHARACTER.search(url):
        raise _unparsable_remote_url(display.redact_remote_url(url))
    match = _REMOTE_URL_PATTERN.fullmatch(url)
    if not match:
        raise _unparsable_remote_url(display.redact_remote_url(url))
    scheme = RemoteScheme(match.group(1))
    bucket = match.group(2)
    is_s3_access_point = (
        scheme is RemoteScheme.S3 and _S3_ACCESS_POINT_ARN.fullmatch(bucket) is not None
    )
    if "@" in bucket or (":" in bucket and not is_s3_access_point):
        raise exceptions.InvalidRemoteURLError(
            f"Invalid remote URL: {display.redact_remote_url(url)!r}. A remote URL takes no "
            + "user-info: its bucket part holds an '@', or a ':' and is not an S3 access point "
            + f"ARN. Expected format: {REMOTE_URL_FORMATS}"
        )
    if scheme is RemoteScheme.GS and not _GCS_BUCKET_PATTERN.fullmatch(bucket):
        raise exceptions.InvalidRemoteURLError(
            f"Invalid remote URL: {display.redact_remote_url(url)!r}. The bucket name may "
            + f"contain only {_GCS_BUCKET_RULE}. Expected format: {REMOTE_URL_FORMATS}"
        )
    prefix = (match.group(3) or "").lstrip("/")
    return scheme, bucket, prefix


def validate_remote_value(value: object) -> tuple[RemoteScheme, str, str]:
    """Validate and parse a remote value, refusing non-text values by their kind."""
    if not isinstance(value, str):
        raise _unparsable_remote_url(display.remote_value_kind(value))
    return validate_remote_url(value)


def _load_remotes() -> tuple[Mapping[str, str], str | None]:
    """The remotes and the default remote of the merged configuration (defaults < global <
    project), as `pivot config list` shows it: the cached config's own remotes, and None for no
    default.

    The model's default ``default_remote`` is empty, and an empty default means no default.
    """
    merged = config_io.get_merged_config()
    return merged.remotes, merged.default_remote or None


def add_remote(name: str, url: str) -> None:
    """Add or update a remote in the project config.

    The name is checked as `pivot config set remotes.<name>` checks it, before anything is
    written.
    """
    validate_remote_url(url)
    key = f"remotes.{name}"
    config_io.set_config_value(key, config_models.validate_config_value(key, url))
    logger.info(f"Added remote '{display.redact_remote_name(name)}': {url}")


def remove_remote(name: str) -> None:
    """Remove a remote from the project config, and the project's default remote when it
    names that remote, in one locked edit of the project file: one unset removes both, so
    neither removal gives back the other's key, and an edit the file's merge keys would undo is
    refused with the read-back check's ``ConfigError``, the file left as it is. Removing an own
    entry reveals what a merge key (``<<``) gives, as ``config unset`` does; when that is the
    remote again, or a default that names it, the remote is not gone, so the removal is refused
    with a ``ConfigError`` and the file is left as it is. A name the project file does not hold
    is refused, and the file is left as it is; when the global file holds it, the error names
    that file and the command that removes the remote there. A global file a config read
    refuses is refused with that read's ``ConfigError``, which names the file. Each message
    shows the name as ``display.redact_remote_name`` gives it."""
    shown = display.redact_remote_name(name)
    with config_io.edit_config() as data:
        cleared = data.get("default_remote") == name
        # Through the unset, as `config unset default_remote` removes it, so a default the file
        # merges takes the removed override's place
        default = [["default_remote"]] if cleared else []
        if not config_io.unset_nested(data, ["remotes", name], *default):
            _, source = config_io.get_path_value(("remotes", name))
            if source is config_models.ConfigSource.GLOBAL:
                global_path = config_files.get_global_config_path()
                raise exceptions.RemoteNotFoundError(
                    f"Remote '{shown}' is set in the global config {global_path}, not in the "
                    + "project config; remove it with 'pivot config unset --global "
                    + f"remotes.{shown}'"
                )
            raise exceptions.RemoteNotFoundError(f"Remote '{shown}' not found")
        # `get_nested` reads with `in`, so it sees the entries a reader gets: ruamel's `get` also
        # answers from a merge source, finding a key the unset excluded, which the read-back check
        # refuses on its own
        if (
            config_files.get_nested(data, ("remotes", name)) is not config_files.NOT_FOUND
            or config_files.get_nested(data, ("default_remote",)) == name
        ):
            raise exceptions.ConfigError(
                f"Cannot remove remote '{shown}' from {config_io.get_local_config_path()}: a merge "
                + "key (<<) gives it back; the file is unchanged"
            )

    if cleared:
        logger.info(f"Cleared default remote (was '{shown}')")
    logger.info(f"Removed remote '{shown}'")


def list_remotes() -> dict[str, str]:
    """Return all configured remotes {name: url}."""
    return dict(_load_remotes()[0])


def get_remote_url(name: str | None = None) -> str:
    """Get URL for named remote or default remote; a name no remote has is refused, shown as
    ``display.redact_remote_name`` gives it."""
    remotes, default = _load_remotes()

    if not remotes:
        raise exceptions.RemoteNotFoundError(
            "No remotes configured. Use 'pivot config set remotes.<name> <url>' to add one."
        )

    if name is None:
        name = default
        if name is None:
            if len(remotes) == 1:
                name = next(iter(remotes.keys()))
            else:
                raise exceptions.RemoteNotFoundError(
                    "No default remote set and multiple remotes configured. Pass --remote <name> "
                    + "to push, pull, fetch or get, or run 'pivot config set default_remote <name>' "
                    + "to set a default."
                )

    if name not in remotes:
        raise exceptions.RemoteNotFoundError(
            f"Remote '{display.redact_remote_name(name)}' not found"
        )

    return remotes[name]


def set_default_remote(name: str) -> None:
    """Set the default remote in the project config; a name no remote has is refused before
    anything is written. Each message shows the name as ``display.redact_remote_name`` gives
    it, and the file holds it as written."""
    shown = display.redact_remote_name(name)
    if name not in list_remotes():
        raise exceptions.RemoteNotFoundError(f"Remote '{shown}' not found")

    config_io.set_config_value("default_remote", name)
    logger.info(f"Set default remote to '{shown}'")


def get_default_remote() -> str | None:
    """Get the name of the default remote, or None if not set."""
    return _load_remotes()[1]
