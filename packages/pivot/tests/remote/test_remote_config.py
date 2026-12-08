from __future__ import annotations

import functools
import logging
import os
import re
import stat
from typing import TYPE_CHECKING

import hypothesis
import pytest
import yaml
from hypothesis import strategies as st

from pivot import config_files, display, exceptions, project
from pivot.remote import config as remote_config
from tests import helpers

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# -----------------------------------------------------------------------------
# URL Validation Tests
# -----------------------------------------------------------------------------


_BOTH_SCHEMES = r"Expected format: s3://bucket/prefix or gs://bucket/prefix"


def test_validate_s3_url_basic() -> None:
    scheme, bucket, prefix = remote_config.validate_remote_url("s3://my-bucket/my-prefix")
    assert scheme is remote_config.RemoteScheme.S3
    assert bucket == "my-bucket"
    assert prefix == "my-prefix"


def test_validate_s3_url_no_prefix() -> None:
    _, bucket, prefix = remote_config.validate_remote_url("s3://my-bucket")
    assert bucket == "my-bucket"
    assert prefix == ""


def test_validate_s3_url_trailing_slash() -> None:
    _, bucket, prefix = remote_config.validate_remote_url("s3://my-bucket/prefix/")
    assert bucket == "my-bucket"
    assert prefix == "prefix/"


def test_validate_s3_url_nested_prefix() -> None:
    _, bucket, prefix = remote_config.validate_remote_url("s3://bucket/path/to/cache")
    assert bucket == "bucket"
    assert prefix == "path/to/cache"


@pytest.mark.parametrize(
    ("url", "bucket", "prefix"),
    [
        pytest.param("gs://my-bucket/my-prefix", "my-bucket", "my-prefix", id="prefix"),
        pytest.param("gs://my-bucket", "my-bucket", "", id="no-prefix"),
        pytest.param("gs://bucket/path/to/cache/", "bucket", "path/to/cache/", id="nested"),
    ],
)
def test_validate_gs_url(url: str, bucket: str, prefix: str) -> None:
    assert remote_config.validate_remote_url(url) == (remote_config.RemoteScheme.GS, bucket, prefix)


def test_validate_s3_url_invalid_scheme() -> None:
    with pytest.raises(
        exceptions.InvalidRemoteURLError, match=f"Invalid remote URL.*{_BOTH_SCHEMES}"
    ):
        remote_config.validate_remote_url("http://bucket/prefix")


def test_validate_s3_url_missing_bucket() -> None:
    with pytest.raises(
        exceptions.InvalidRemoteURLError, match=f"Invalid remote URL.*{_BOTH_SCHEMES}"
    ):
        remote_config.validate_remote_url("s3://")


def test_validate_s3_url_not_url() -> None:
    with pytest.raises(
        exceptions.InvalidRemoteURLError, match=f"Invalid remote URL.*{_BOTH_SCHEMES}"
    ):
        remote_config.validate_remote_url("just-a-string")


@pytest.mark.parametrize("url", ["gcs://bucket/prefix", "gs://", "gs:/bucket"])
def test_validate_gs_url_rejects(url: str) -> None:
    with pytest.raises(exceptions.InvalidRemoteURLError, match=_BOTH_SCHEMES):
        remote_config.validate_remote_url(url)


@pytest.mark.parametrize("scheme", list(remote_config.RemoteScheme))
def test_validate_remote_url_accepts_every_scheme(scheme: remote_config.RemoteScheme) -> None:
    """The URL grammar accepts exactly the schemes RemoteScheme names."""
    assert remote_config.validate_remote_url(f"{scheme}://bucket/p") == (scheme, "bucket", "p")


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("gs://My-Bucket/p", id="uppercase"),
        pytest.param("gs://bucket?alt=json/p", id="query"),
        pytest.param("gs://bucket#frag/p", id="fragment"),
        pytest.param("gs://-bucket/p", id="leading-hyphen"),
        pytest.param("gs://bucket./p", id="trailing-dot"),
        pytest.param("gs://buck%2Fet/p", id="percent"),
        pytest.param("gs://my bucket/p", id="space"),
    ],
)
def test_validate_remote_url_rejects_gs_bucket_names_outside_gcs_rules(url: str) -> None:
    """A gs:// bucket outside Cloud Storage's naming rules is refused before any request is built,
    and the refusal shows no text of the URL past its scheme."""
    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        remote_config.validate_remote_url(url)
    assert str(raised.value) == (
        "Invalid remote URL: 'gs://***'. The bucket name may contain only lowercase letters, "
        + "digits, '.', '-' and '_', starting and ending with a letter or digit. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    ), "The refusal must name the rule and hide the bucket"


def test_validate_remote_url_accepts_gs_underscore_dot_hyphen() -> None:
    _, bucket, _ = remote_config.validate_remote_url("gs://my_bucket.v2-a/p")
    assert bucket == "my_bucket.v2-a"


# remote/config.py's S3 URL grammar before gs:// remotes (29351c4), and how it split a URL.
_BASE_S3_URL = re.compile(r"^s3://([^/]+)(/.*)?$")


def _base_parse(url: str) -> tuple[str, str]:
    match = _BASE_S3_URL.match(url)
    assert match is not None, f"the old grammar refused {url!r}"
    return match.group(1), (match.group(2) or "").lstrip("/")


@pytest.mark.parametrize(
    "url",
    [
        pytest.param(
            "s3://arn:aws:s3:us-west-2:123456789012:accesspoint:my-ap/cache", id="access-point-arn"
        ),
        pytest.param(
            "s3://arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-01ac5d28a6a232904"
            + ":accesspoint:my-ap/cache",
            id="outposts-arn",
        ),
        pytest.param(
            "s3://arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:my-ap/cache",
            id="object-lambda-arn",
        ),
        pytest.param(
            "s3://arn:aws:s3::123456789012:accesspoint:my-ap.mrap/cache", id="multi-region-arn"
        ),
        pytest.param(
            "s3://arn:aws-cn:s3:cn-north-1:123456789012:accesspoint:my-ap/cache",
            id="china-partition-arn",
        ),
        pytest.param(
            "s3://arn:aws-us-gov:s3:us-gov-west-1:123456789012:accesspoint:my-ap/cache",
            id="govcloud-partition-arn",
        ),
        pytest.param("s3://My_Legacy_Bucket/p", id="legacy-upper-underscore"),
        pytest.param("s3://" + "a" * 256 + "/p", id="256-characters"),
        pytest.param("s3://bucket./p", id="trailing-dot"),
        pytest.param("s3://bucket?x=1/p", id="query"),
        pytest.param("s3://bucket#frag/p", id="fragment"),
        pytest.param("s3://buck%2Fet/p", id="percent"),
        pytest.param("s3://my bucket/p", id="space"),
    ],
)
def test_validate_remote_url_parses_s3_as_before(url: str) -> None:
    """s3:// acceptance is unchanged for a bucket part with no user-info: what the old grammar
    accepted parses to the same parts."""
    assert remote_config.validate_remote_url(url) == (
        remote_config.RemoteScheme.S3,
        *_base_parse(url),
    )


# The old grammar's URLs whose bucket part holds no user-info: no `@`, and no `:` (the access
# point ARNs that hold one are the literal cases above)
_BASE_S3_URL_WITHOUT_USER_INFO = re.compile(r"^s3://([^/@:]+)(/.*)?$")


@hypothesis.settings(deadline=None)
@hypothesis.given(
    url=st.from_regex(_BASE_S3_URL_WITHOUT_USER_INFO, fullmatch=True).filter(
        lambda url: display.CONTROL_CHARACTER.search(url) is None
    )
)
def test_every_s3_url_the_old_grammar_accepted_parses_the_same(url: str) -> None:
    """What the old grammar accepted, with no user-info in the bucket part and no control
    character, parses to the same parts. A URL holding a control character is refused
    (`test_validate_remote_url_refuses_every_c0_del_and_c1_character`)."""
    assert remote_config.validate_remote_url(url) == (
        remote_config.RemoteScheme.S3,
        *_base_parse(url),
    ), url


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        pytest.param("s3://u:not-a-secret@b/x", "s3://***", id="user-and-password"),
        pytest.param("s3://u:not-a-secret@@c/x", "s3://***", id="two-at-signs"),
        pytest.param("gs://u:not-a-secret@b/x", "gs://***", id="gs"),
        pytest.param("s3://u:SEC RET@bucket/x", "s3://***", id="space"),
        pytest.param("s3://key:SEC/RET@bucket/x", "s3://***", id="slash-in-password"),
        pytest.param("gs://key:SEC/RET@bucket/x", "gs://***", id="gs-slash-in-password"),
        pytest.param("s3://***@bucket/x", "s3://***", id="already-masked"),
        pytest.param("s3://u:not-a-secret@SEC/RET@bucket/x", "s3://***", id="mixed-at-slash"),
        pytest.param("s3://arn:SEC/RET@bucket/x", "s3://***", id="malformed-s3-arn"),
        pytest.param("gs://arn:SEC/RET@bucket/x", "gs://***", id="malformed-gs-arn"),
        pytest.param(
            "gs://arn:aws:s3:us-west-2:123456789012:accesspoint:my-ap/cache",
            "gs://***",
            id="s3-arn-on-gs",
        ),
        pytest.param(
            "s3://arn:aws:s3:us-west-2:123:accesspoint:my-ap/cache",
            "s3://***",
            id="arn-short-account",
        ),
        pytest.param(
            "s3://arn:aws:s3:us-west-2:123456789012:bucket:my-ap/cache",
            "s3://***",
            id="arn-not-accesspoint",
        ),
        pytest.param(
            "s3://arn:aws:s3:us-west-2:123456789012:accesspoint:not-a-secret@bucket/cache",
            "s3://***",
            id="arn-with-user-info",
        ),
    ],
)
def test_a_remote_url_with_user_info_is_refused_showing_only_its_scheme(
    url: str, shown: str
) -> None:
    """The raw bucket decides refusal, even when masking would not change the input."""
    with pytest.raises(exceptions.InvalidRemoteURLError) as exc_info:
        remote_config.validate_remote_url(url)
    message = str(exc_info.value)
    assert message == (
        f"Invalid remote URL: {shown!r}. A remote URL takes no user-info: its bucket part "
        + "holds an '@', or a ':' and is not an S3 access point ARN. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    ), message
    assert "SEC" not in message and "RET" not in message and "not-a-secret" not in message, message


@pytest.mark.parametrize(
    ("url", "refusal"),
    [
        pytest.param(
            " s3://u:SEC RET@bucket/x",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="leading-space",
        ),
        pytest.param(
            "\ts3://u:SEC RET@bucket/x",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="leading-tab",
        ),
        pytest.param(
            "u:SEC RET@bucket/x",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="no-scheme-separator",
        ),
        pytest.param(
            "s3:/u:SEC RET@bucket/x",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="one-slash-after-scheme",
        ),
        pytest.param(
            "u:not-a-secret@bucket/s3://x",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="at-before-separator",
        ),
        pytest.param(
            "s3:///u:SEC RET@bucket/x",
            "Invalid remote URL: s3://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="empty-bucket",
        ),
        pytest.param(
            "ftp://u:SEC RET@host/x",
            "Invalid remote URL: ftp://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="unsupported-scheme-password-space",
        ),
        pytest.param(
            "https://bucket/prefix",
            "Invalid remote URL: https://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="unsupported-scheme",
        ),
        pytest.param(
            "",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="empty",
        ),
    ],
)
def test_validate_remote_url_masks_a_malformed_url(url: str, refusal: str) -> None:
    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        remote_config.validate_remote_url(url)
    assert str(raised.value) == refusal, "The library refusal must not expose a URL suffix"


def test_invalid_remote_url_suggests_only_supported_schemes() -> None:
    with pytest.raises(exceptions.InvalidRemoteURLError) as exc_info:
        remote_config.validate_remote_url("/local/path")
    assert exc_info.value.get_suggestion() == "Use format: s3://bucket/prefix or gs://bucket/prefix"


# Unicode category Cc: the C0 controls, DEL and the C1 controls
_C0_DEL_C1 = [*range(0x20), *range(0x7F, 0xA0)]

# An otherwise good URL holding one such character in its bucket, or apart in its prefix, for each
# scheme; then a final newline after the bucket
_URLS_HOLDING_A_C0_DEL_OR_C1_CHARACTER = [
    *(
        pytest.param(
            shape.format(scheme=scheme, character=chr(code)),
            scheme,
            id=f"{scheme}-{place}-{code:02x}",
        )
        for scheme in ("s3", "gs")
        for place, shape in (
            ("bucket", "{scheme}://bu{character}ck/x"),
            ("prefix", "{scheme}://b/pre{character}fix"),
        )
        for code in _C0_DEL_C1
    ),
    pytest.param("s3://bucket\n", "s3", id="s3-bucket-final-newline"),
    pytest.param("gs://bucket\n", "gs", id="gs-bucket-final-newline"),
]


@pytest.mark.parametrize(("url", "scheme"), _URLS_HOLDING_A_C0_DEL_OR_C1_CHARACTER)
def test_validate_remote_url_refuses_every_c0_del_and_c1_character(url: str, scheme: str) -> None:
    """A URL holding a C0, DEL or C1 character anywhere is refused as a URL Pivot cannot parse,
    for s3:// and gs:// alike, shown by its scheme alone."""
    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        remote_config.validate_remote_url(url)
    assert str(raised.value) == (
        f"Invalid remote URL: {scheme}://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param("{scheme}://bu{character}ck/x", id="bucket"),
        pytest.param("{scheme}://b/pre{character}", id="prefix"),
    ],
)
@pytest.mark.parametrize("scheme", ["s3", "gs"])
@pytest.mark.parametrize("character", helpers.LAYOUT_CONTROLS)
def test_validate_remote_url_refuses_each_layout_control(
    shape: str, scheme: str, character: str
) -> None:
    """A URL holding a character that reorders or breaks a line is refused as one holding a C0
    or C1 control is."""
    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        remote_config.validate_remote_url(shape.format(scheme=scheme, character=character))
    assert str(raised.value) == (
        f"Invalid remote URL: {scheme}://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    )


# -----------------------------------------------------------------------------
# Remote Configuration CRUD Tests
# -----------------------------------------------------------------------------


@pytest.fixture
def config_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pivot_dir = tmp_path / ".pivot"
    pivot_dir.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    return tmp_path


def test_add_remote(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")

    config_path = config_project / ".pivot" / "config.yaml"
    assert config_path.exists()

    with config_path.open() as f:
        data = yaml.safe_load(f)

    assert data["remotes"]["origin"] == "s3://bucket/prefix"


def test_add_remote_validates_url(config_project: Path) -> None:
    with pytest.raises(exceptions.InvalidRemoteURLError):
        remote_config.add_remote("bad", "not-an-s3-url")


def test_add_remote_accepts_gs_url(config_project: Path) -> None:
    remote_config.add_remote("gcs", "gs://bucket/prefix")

    assert remote_config.list_remotes() == {"gcs": "gs://bucket/prefix"}


def test_add_multiple_remotes(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket1/prefix")
    remote_config.add_remote("backup", "s3://bucket2/other")

    remotes = remote_config.list_remotes()
    assert remotes == {"origin": "s3://bucket1/prefix", "backup": "s3://bucket2/other"}


def test_add_remote_overwrites_existing(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://old-bucket/prefix")
    remote_config.add_remote("origin", "s3://new-bucket/prefix")

    remotes = remote_config.list_remotes()
    assert remotes["origin"] == "s3://new-bucket/prefix"


def test_remove_remote(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")
    remote_config.remove_remote("origin")

    remotes = remote_config.list_remotes()
    assert "origin" not in remotes


def test_remove_remote_not_found(config_project: Path) -> None:
    with pytest.raises(exceptions.RemoteNotFoundError, match="not found"):
        remote_config.remove_remote("nonexistent")


def test_remove_remote_clears_default(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")
    remote_config.set_default_remote("origin")
    # Fills the merged-config cache with the default in effect, so a removal that leaves the
    # cache stale fails the check below.
    assert remote_config.get_default_remote() == "origin"
    remote_config.remove_remote("origin")

    assert remote_config.get_default_remote() is None


def test_list_remotes_empty(config_project: Path) -> None:
    remotes = remote_config.list_remotes()
    assert remotes == {}


def test_list_remotes(config_project: Path) -> None:
    remote_config.add_remote("a", "s3://bucket-a/prefix")
    remote_config.add_remote("b", "s3://bucket-b/prefix")

    remotes = remote_config.list_remotes()
    assert len(remotes) == 2
    assert "a" in remotes
    assert "b" in remotes


def test_list_remotes_returns_a_copy_the_caller_may_change(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://b/p")

    remotes = remote_config.list_remotes()
    remotes["other"] = "s3://o/p"

    # The merged config is cached per process: a handed-out cached dict would keep the change.
    assert remote_config.list_remotes() == {"origin": "s3://b/p"}


# -----------------------------------------------------------------------------
# Default Remote Tests
# -----------------------------------------------------------------------------


def test_set_default_remote(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")
    remote_config.set_default_remote("origin")

    assert remote_config.get_default_remote() == "origin"


def test_set_default_remote_not_found(config_project: Path) -> None:
    with pytest.raises(exceptions.RemoteNotFoundError, match="not found"):
        remote_config.set_default_remote("nonexistent")


def test_get_default_remote_none(config_project: Path) -> None:
    assert remote_config.get_default_remote() is None


# -----------------------------------------------------------------------------
# Get Remote URL Tests
# -----------------------------------------------------------------------------


def test_get_remote_url_by_name(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")

    url = remote_config.get_remote_url("origin")
    assert url == "s3://bucket/prefix"


def test_get_remote_url_default(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")
    remote_config.set_default_remote("origin")

    url = remote_config.get_remote_url()
    assert url == "s3://bucket/prefix"


def test_get_remote_url_single_remote_auto_default(config_project: Path) -> None:
    remote_config.add_remote("only", "s3://bucket/prefix")

    url = remote_config.get_remote_url()
    assert url == "s3://bucket/prefix"


def test_get_remote_url_multiple_no_default_error(config_project: Path) -> None:
    remote_config.add_remote("a", "s3://bucket-a/prefix")
    remote_config.add_remote("b", "s3://bucket-b/prefix")

    with pytest.raises(exceptions.RemoteNotFoundError, match="No default remote"):
        remote_config.get_remote_url()


def test_get_remote_url_not_found(config_project: Path) -> None:
    remote_config.add_remote("origin", "s3://bucket/prefix")

    with pytest.raises(exceptions.RemoteNotFoundError, match="not found"):
        remote_config.get_remote_url("nonexistent")


def test_get_remote_url_no_remotes(config_project: Path) -> None:
    with pytest.raises(exceptions.RemoteNotFoundError, match="No remotes configured"):
        remote_config.get_remote_url()


# -----------------------------------------------------------------------------
# Edits Keep the Rest of the File
# -----------------------------------------------------------------------------

_COMMENTED_CONFIG = "# keep this comment\ncore:\n  max_workers: 4\n"
_COMMENTED_CONFIG_WITH_ORIGIN = (
    "# keep this comment\ncore:\n  max_workers: 4\nremotes:\n  origin: s3://b/p\n"
)


@pytest.mark.parametrize(
    ("before", "edit", "after"),
    [
        pytest.param(
            _COMMENTED_CONFIG,
            functools.partial(remote_config.add_remote, "origin", "s3://b/p"),
            _COMMENTED_CONFIG_WITH_ORIGIN,
            id="add-remote",
        ),
        pytest.param(
            _COMMENTED_CONFIG_WITH_ORIGIN + "default_remote: origin\n",
            functools.partial(remote_config.remove_remote, "origin"),
            _COMMENTED_CONFIG,
            id="remove-remote",
        ),
    ],
)
def test_remote_edit_keeps_comments_and_other_keys(
    config_project: Path, before: str, edit: Callable[[], None], after: str
) -> None:
    """Adding or removing a remote rewrites only the remote entries, as `config set` and
    `config unset` do: the comment and the other keys stay."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(before)

    edit()

    assert config_path.read_text() == after


def test_set_default_remote_to_a_missing_remote_creates_no_file(config_project: Path) -> None:
    config_path = config_project / ".pivot" / "config.yaml"

    with pytest.raises(exceptions.RemoteNotFoundError, match=r"^Remote 'x' not found$"):
        remote_config.set_default_remote("x")

    assert not config_path.exists()


def test_add_remote_refuses_a_dotted_name_and_leaves_the_file_unchanged(
    config_project: Path,
) -> None:
    """Adding a remote with a dotted name is refused without rewriting the config."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(_COMMENTED_CONFIG)

    with pytest.raises(exceptions.ConfigValidationError):
        remote_config.add_remote("a.b", "s3://b/p")

    assert config_path.read_bytes() == _COMMENTED_CONFIG.encode()


def test_add_remote_refuses_a_config_that_is_not_a_mapping(config_project: Path) -> None:
    """A file whose top level is a list holds no remotes to add to; it is left as it is."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text("- ab\n")

    with pytest.raises(
        exceptions.ConfigError,
        match=rf"^Invalid config in {re.escape(str(config_path))}: .*not a mapping",
    ):
        remote_config.add_remote("origin", "s3://b/p")

    assert config_path.read_text() == "- ab\n"


@pytest.mark.parametrize(
    "before",
    [
        pytest.param("# keep me\n", id="final-newline"),
        pytest.param("# keep me", id="no-final-newline"),
        pytest.param("%YAML 1.2\n---\n# keep me\n...\n", id="directive-and-markers"),
        pytest.param("~\n# keep me\n", id="bare-null"),
    ],
)
def test_add_remote_keeps_a_file_of_only_comments(config_project: Path, before: str) -> None:
    """A project file that parses to no document keeps its comment lines and loses its other
    lines (a directive, document markers, a bare null); the new remote follows them."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(before)

    remote_config.add_remote("origin", "s3://b/p")

    assert config_path.read_text() == "# keep me\nremotes:\n  origin: s3://b/p\n"


@pytest.mark.parametrize(
    "before",
    [
        pytest.param("\ufeff# keep me\n", id="one-comment"),
        pytest.param("\ufeff# keep me\n# and me\n", id="two-comments"),
    ],
)
def test_add_remote_keeps_the_comments_of_a_file_that_starts_with_a_byte_order_mark(
    config_project: Path, before: str
) -> None:
    """A file of only comments that an editor saved with a UTF-8 byte order mark keeps every
    comment, its first line included; the mark itself need not stay."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(before, encoding="utf-8")

    remote_config.add_remote("origin", "s3://b/p")

    expected = before.removeprefix("\ufeff") + "remotes:\n  origin: s3://b/p\n"
    assert config_path.read_text(encoding="utf-8-sig") == expected


@pytest.mark.parametrize(
    "before",
    [
        pytest.param("  # keep me\n", id="no-mark"),
        pytest.param("\ufeff  # keep me\n", id="byte-order-mark"),
    ],
)
def test_add_remote_keeps_the_indent_of_the_first_comment(
    config_project: Path, before: str
) -> None:
    """Only a byte order mark is taken off the first line of a file of only comments: the first
    comment keeps its indent."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(before, encoding="utf-8")

    remote_config.add_remote("origin", "s3://b/p")

    assert (
        config_path.read_text(encoding="utf-8-sig") == "  # keep me\nremotes:\n  origin: s3://b/p\n"
    )


# A project's own default overrides the default its top-level merge key gives
_MERGED_DEFAULT_CONFIG = (
    "base: &b {default_remote: backup}\n<<: *b\n"
    + "remotes: {origin: s3://good/x, backup: s3://good/y}\ndefault_remote: origin\n"
)
_ORIGIN_PROJECT_CONFIG = "remotes:\n  origin: s3://b/p\n"


@pytest.mark.parametrize(
    ("global_text", "project_text", "name"),
    [
        pytest.param("remotes:\n  g: s3://g/p\n", _ORIGIN_PROJECT_CONFIG, "g", id="plain-name"),
        pytest.param(
            "remotes:\n  'my.remote': s3://g/p\n",
            _ORIGIN_PROJECT_CONFIG,
            "my.remote",
            id="name-with-a-period",
        ),
        pytest.param(
            _MERGED_DEFAULT_CONFIG, "", "origin", id="merging-global-file-and-empty-project-file"
        ),
        pytest.param(
            "remotes:\n  origin: s3://g/p\n",
            "default_remote: origin\n",
            "origin",
            id="project-default-naming-the-global-remote",
        ),
    ],
)
def test_remove_remote_held_by_the_global_file_names_it_and_changes_no_file(
    config_project: Path, global_text: str, project_text: str, name: str
) -> None:
    """A remote only the global file holds is not in the project file: the error names the
    global file and the command that removes the remote there, and neither file changes. The
    removal edits the project file alone: a global file that merges, beside an empty project
    file, and a project default that names the global remote change nothing either. The global
    file is asked for the remote by its whole name, never split at a period."""
    global_path = config_files.get_global_config_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text(global_text)
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text(project_text)

    with pytest.raises(exceptions.RemoteNotFoundError) as exc_info:
        remote_config.remove_remote(name)

    assert str(exc_info.value) == (
        f"Remote '{name}' is set in the global config {global_path}, not in the project config; "
        + f"remove it with 'pivot config unset --global remotes.{name}'"
    )
    assert global_path.read_bytes() == global_text.encode()
    assert project_path.read_bytes() == project_text.encode()


@pytest.mark.parametrize(
    ("global_bytes", "error"),
    [
        pytest.param(b"- g\n", "Invalid config in {}: its top level is not a mapping", id="list"),
        pytest.param(b"remotes:\n  g: s3://\xff/p\n", "{} is not valid UTF-8", id="not-utf-8"),
    ],
)
def test_remove_remote_refuses_a_global_file_it_cannot_read(
    config_project: Path, global_bytes: bytes, error: str
) -> None:
    """Asked whether the global file holds a remote the project file lacks, a global file that
    is not a mapping or not UTF-8 is refused in one line naming it, as every config read refuses
    it, and neither file changes."""
    global_path = config_files.get_global_config_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_bytes(global_bytes)
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text("remotes:\n  origin: s3://b/p\n")

    with pytest.raises(exceptions.ConfigError) as exc_info:
        remote_config.remove_remote("g")

    assert str(exc_info.value) == error.format(global_path)
    assert global_path.read_bytes() == global_bytes
    assert project_path.read_bytes() == b"remotes:\n  origin: s3://b/p\n"


def test_remove_remote_names_the_global_file_while_another_project_value_is_invalid(
    config_project: Path,
) -> None:
    """The global file itself is asked whether it holds the remote: an invalid value elsewhere in
    the project file, which fails the merged config, does not hide that answer."""
    global_path = config_files.get_global_config_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text("remotes:\n  g: s3://g/p\n")
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text("core:\n  max_workers: abc\n")

    with pytest.raises(exceptions.RemoteNotFoundError) as exc_info:
        remote_config.remove_remote("g")

    message = str(exc_info.value)
    assert str(global_path) in message, message
    assert "pivot config unset --global remotes.g" in message, message
    assert project_path.read_bytes() == b"core:\n  max_workers: abc\n"


def test_remove_remote_named_by_the_own_default_reveals_the_merged_default(
    config_project: Path,
) -> None:
    """Removing the remote the project file's own `default_remote` names removes that override,
    as `config unset default_remote` does, so the default its merge key gives is in effect."""
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text(_MERGED_DEFAULT_CONFIG)

    remote_config.remove_remote("origin")

    assert project_path.read_text() == (
        "base: &b {default_remote: backup}\n<<: *b\nremotes: {backup: s3://good/y}\n"
    )
    assert remote_config.get_default_remote() == "backup"


@pytest.mark.parametrize(
    "before",
    [
        pytest.param(
            "base: &b {origin: s3://good/x, backup: s3://good/y}\nremotes: {<<: *b}\n"
            + "default_remote: origin\n",
            id="inherited-remote-beside-another-and-own-default",
        ),
        pytest.param(
            "base: &b {default_remote: origin}\n<<: *b\n"
            + "remotes: {origin: s3://good/x, backup: s3://good/y}\n",
            id="own-remote-and-inherited-default",
        ),
        pytest.param(
            "shared: &r {origin: s3://good/x, backup: s3://good/y}\n"
            + "base: &b {default_remote: origin}\n<<: *b\nremotes: {<<: *r}\n",
            id="inherited-remote-beside-another-and-inherited-default",
        ),
    ],
)
def test_remove_remote_refuses_a_removal_the_merge_would_undo(
    config_project: Path, before: str
) -> None:
    """The remote and the default that names it are removed in one edit, so neither removal
    gives back the other's key. When the file's merge key would still give back either one, as
    a key only inherited beside another entry of its mapping, the edit is refused with the
    read-back check's error and the file stays byte for byte as it was."""
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text(before)

    with pytest.raises(exceptions.ConfigError) as exc_info:
        remote_config.remove_remote("origin")

    assert str(exc_info.value) == (
        f"Cannot write {project_path} without changing what it means; the file is unchanged"
    )
    assert project_path.read_bytes() == before.encode()


@pytest.mark.parametrize(
    "before",
    [
        pytest.param(
            "base: &b {default_remote: origin}\n<<: *b\n"
            + "remotes: {origin: s3://good/x, backup: s3://good/y}\ndefault_remote: origin\n",
            id="own-default-over-an-inherited-one-naming-the-remote",
        ),
        pytest.param(
            "b: &b {origin: s3://good/inherited}\nremotes: {<<: *b, origin: s3://good/own}\n",
            id="own-remote-over-an-inherited-one-of-the-same-name",
        ),
    ],
)
def test_remove_remote_refuses_when_a_merge_key_gives_the_remote_back(
    config_project: Path, before: str
) -> None:
    """Removing an own remote or default reveals what a merge key gives, as `config unset`
    does. When that is the removed remote again, or a default that names it, the remote is not
    gone: the removal is refused, and the file stays byte for byte as it was."""
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text(before)

    with pytest.raises(exceptions.ConfigError) as exc_info:
        remote_config.remove_remote("origin")

    assert str(exc_info.value) == (
        f"Cannot remove remote 'origin' from {project_path}: a merge key (<<) gives it back; "
        + "the file is unchanged"
    )
    assert project_path.read_bytes() == before.encode()


def test_remove_remote_removes_the_remotes_mapping_its_only_inherited_remote_leaves_empty(
    config_project: Path,
) -> None:
    """Removing the only remote a `remotes` mapping inherits, with the project's own default
    that names it, removes the emptied mapping, its merge key with it, and the default; the merge
    source keeps its entry, and the other keys stay."""
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text(
        "base: &b {origin: s3://good/x}\ncore: {max_workers: 4}\nremotes: {<<: *b}\n"
        + "default_remote: origin\n"
    )

    remote_config.remove_remote("origin")

    assert project_path.read_text() == "base: {origin: s3://good/x}\ncore: {max_workers: 4}\n"
    assert remote_config.list_remotes() == {}
    assert remote_config.get_default_remote() is None


# -----------------------------------------------------------------------------
# Remote Names Shown Masked
# -----------------------------------------------------------------------------

_ORIGIN_CONFIG = "remotes:\n  origin: s3://good/x\n"
_PASSWORD_SPACE = "s3://u:SEC RET@bucket/x"


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(remote_config.remove_remote, id="remove_remote"),
        pytest.param(remote_config.set_default_remote, id="set_default_remote"),
    ],
)
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(_PASSWORD_SPACE, id="password-space"),
        pytest.param("s3://AKID:wJalr/K7MDENG@bucket/x", id="password-slash"),
    ],
)
def test_an_unknown_url_remote_name_is_refused_as_masked(
    config_project: Path, call: Callable[[str], None], name: str
) -> None:
    """`remove_remote` and `set_default_remote` refuse a URL no remote has, showing it as ***."""
    (config_project / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

    with pytest.raises(exceptions.RemoteNotFoundError) as exc_info:
        call(name)

    assert str(exc_info.value) == "Remote '***' not found"


def test_remove_remote_logs_a_url_remote_name_as_masked(
    config_project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Removing a remote named by a URL, which is also the default, removes both keys and logs
    the name as ***."""
    project_path = config_project / ".pivot" / "config.yaml"
    project_path.write_text(
        f'remotes:\n  "{_PASSWORD_SPACE}": s3://good/y\ndefault_remote: "{_PASSWORD_SPACE}"\n'
    )

    with caplog.at_level(logging.INFO, logger="pivot.remote.config"):
        remote_config.remove_remote(_PASSWORD_SPACE)

    assert project_path.read_text() == "{}\n", "Both the remote and the default are removed"
    assert [r.getMessage() for r in caplog.records if r.name == "pivot.remote.config"] == [
        "Cleared default remote (was '***')",
        "Removed remote '***'",
    ]


def test_remove_remote_held_by_the_global_file_masks_its_name_in_the_error_and_the_hint(
    config_project: Path,
) -> None:
    """A remote named `a:b` that only the global file holds shows as *** in the error and in the
    hint that names the command to remove it."""
    global_path = config_files.get_global_config_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text('remotes:\n  "a:b": s3://good/y\n')
    (config_project / ".pivot" / "config.yaml").write_text(_ORIGIN_CONFIG)

    with pytest.raises(exceptions.RemoteNotFoundError) as exc_info:
        remote_config.remove_remote("a:b")

    assert str(exc_info.value) == (
        f"Remote '***' is set in the global config {global_path}, not in the project config; "
        + "remove it with 'pivot config unset --global remotes.***'"
    )


def test_add_remote_refuses_a_name_with_a_final_newline(
    config_project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    r"""`add_remote` refuses the name `origin\n` as it refuses `origin!`, shown as ***, before it
    writes or logs anything."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(_COMMENTED_CONFIG)

    with (
        caplog.at_level(logging.INFO, logger="pivot.remote.config"),
        pytest.raises(exceptions.ConfigValidationError) as raised,
    ):
        remote_config.add_remote("origin\n", "s3://good/x")

    assert str(raised.value) == (
        "Invalid remote name '***': must be alphanumeric, hyphens, or underscores"
    )
    assert config_path.read_bytes() == _COMMENTED_CONFIG.encode(), "A refused name wrote the file"
    assert [r.getMessage() for r in caplog.records if r.name == "pivot.remote.config"] == []


def test_add_remote_refuses_a_url_holding_a_control_character(
    config_project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    r"""`add_remote` refuses the URL `s3://bucket\n` as a URL Pivot cannot parse, shown by its
    scheme alone, before it writes or logs anything."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(_COMMENTED_CONFIG)

    with (
        caplog.at_level(logging.INFO, logger="pivot.remote.config"),
        pytest.raises(exceptions.InvalidRemoteURLError) as raised,
    ):
        remote_config.add_remote("origin", "s3://bucket\n")

    assert str(raised.value) == (
        "Invalid remote URL: s3://***. Expected format: s3://bucket/prefix or gs://bucket/prefix"
    )
    assert config_path.read_bytes() == _COMMENTED_CONFIG.encode(), "A refused URL wrote the file"
    assert [r.getMessage() for r in caplog.records if r.name == "pivot.remote.config"] == []


def test_set_default_remote_refuses_a_config_whose_remote_name_has_a_final_newline(
    config_project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    r"""A project config whose remote is named `origin\n` is refused when `set_default_remote`
    reads it, the name shown as ***, and the file is left as it is."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text('remotes:\n  "origin\\n": s3://good/x\n')
    before = config_path.read_bytes()

    with (
        caplog.at_level(logging.INFO, logger="pivot.remote.config"),
        pytest.raises(exceptions.ConfigValidationError) as raised,
    ):
        remote_config.set_default_remote("origin\n")

    assert str(raised.value) == (
        f"Invalid config remotes.*** in {config_path}: 's3://***'; "
        + "Invalid remote name '***': must be alphanumeric, hyphens, or underscores"
    )
    assert config_path.read_bytes() == before, "A refused config was rewritten"
    assert [r.getMessage() for r in caplog.records if r.name == "pivot.remote.config"] == []


# -----------------------------------------------------------------------------
# Edits Keep the File's Mode and Link
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", [pytest.param(0o644, id="mode-644"), pytest.param(0o664, id="mode-664")]
)
def test_add_remote_keeps_the_mode_of_the_project_file(config_project: Path, mode: int) -> None:
    """An edited project file keeps its own mode, not the umask's (0o664 under umask 0o022)."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text("core:\n  max_workers: 4\n")
    config_path.chmod(mode)

    with helpers.umask(0o022):
        remote_config.add_remote("origin", "s3://b/p")

    assert stat.S_IMODE(config_path.stat().st_mode) == mode


@pytest.mark.parametrize(
    "umask",
    [
        pytest.param(0o002, id="umask-002"),
        pytest.param(0o022, id="umask-022"),
        pytest.param(0o077, id="umask-077"),
        pytest.param(0o277, id="umask-277-takes-the-owner-write-bit"),
    ],
)
def test_add_remote_creates_the_project_file_private(config_project: Path, umask: int) -> None:
    """A project file the edit creates is readable by its owner alone (0o600), whatever the
    umask: a remote URL can hold credentials."""
    config_path = config_project / ".pivot" / "config.yaml"

    with helpers.umask(umask):
        remote_config.add_remote("origin", "s3://b/p")

    assert stat.S_IMODE(config_path.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param(None, id="absolute"),
        pytest.param("../elsewhere/config.yaml", id="relative"),
    ],
)
def test_add_remote_writes_through_a_link_to_a_missing_project_file(
    config_project: Path, relative: str | None
) -> None:
    """A project file that is a link to a file not yet made stays that link; the edit makes the
    file it names, readable by its owner alone (0o600)."""
    target = config_project / "elsewhere" / "config.yaml"
    target.parent.mkdir()
    config_path = config_project / ".pivot" / "config.yaml"
    link = relative or str(target)
    config_path.symlink_to(link)

    with helpers.umask(0o022):
        remote_config.add_remote("origin", "s3://b/p")

    assert config_path.is_symlink(), "the project file is no longer a link"
    assert os.readlink(config_path) == link
    assert target.read_text() == "remotes:\n  origin: s3://b/p\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
