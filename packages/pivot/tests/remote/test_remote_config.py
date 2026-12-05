from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import hypothesis
import pytest
import yaml
from hypothesis import strategies as st

from pivot import exceptions, project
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
        pytest.param("gs://bucket\n", id="trailing-newline"),
    ],
)
def test_validate_remote_url_rejects_gs_bucket_names_outside_gcs_rules(url: str) -> None:
    """A gs:// bucket outside Cloud Storage's naming rules is refused before any request is built."""
    with pytest.raises(exceptions.InvalidRemoteURLError, match=f"Bucket name .*{_BOTH_SCHEMES}"):
        remote_config.validate_remote_url(url)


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
        pytest.param("s3://My_Legacy_Bucket/p", id="legacy-upper-underscore"),
        pytest.param("s3://" + "a" * 256 + "/p", id="256-characters"),
        pytest.param("s3://bucket./p", id="trailing-dot"),
        pytest.param("s3://bucket?x=1/p", id="query"),
        pytest.param("s3://bucket#frag/p", id="fragment"),
        pytest.param("s3://buck%2Fet/p", id="percent"),
        pytest.param("s3://my bucket/p", id="space"),
        pytest.param("s3://bucket\n", id="trailing-newline"),
    ],
)
def test_validate_remote_url_parses_s3_as_before(url: str) -> None:
    """s3:// acceptance is unchanged: what the old grammar accepted parses to the same parts."""
    assert remote_config.validate_remote_url(url) == (
        remote_config.RemoteScheme.S3,
        *_base_parse(url),
    )


@hypothesis.settings(deadline=None)
@hypothesis.given(url=st.from_regex(_BASE_S3_URL, fullmatch=True))
def test_every_s3_url_the_old_grammar_accepted_parses_the_same(url: str) -> None:
    assert remote_config.validate_remote_url(url) == (
        remote_config.RemoteScheme.S3,
        *_base_parse(url),
    )


def test_invalid_remote_url_suggests_only_supported_schemes() -> None:
    with pytest.raises(exceptions.InvalidRemoteURLError) as exc_info:
        remote_config.validate_remote_url("/local/path")
    assert exc_info.value.get_suggestion() == "Use format: s3://bucket/prefix or gs://bucket/prefix"


# -----------------------------------------------------------------------------
# Remote Configuration CRUD Tests
# -----------------------------------------------------------------------------


@pytest.fixture
def config_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pivot_dir = tmp_path / ".pivot"
    pivot_dir.mkdir()
    monkeypatch.setattr(project, "_project_root_cache", tmp_path)
    # The tests never read the developer's global config.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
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
    """A dotted name is the key `config set remotes.a.b` refuses, with the same error."""
    config_path = config_project / ".pivot" / "config.yaml"
    config_path.write_text(_COMMENTED_CONFIG)

    with pytest.raises(
        exceptions.ConfigValidationError, match=r"^Unknown config key: 'remotes\.a\.b'$"
    ):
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
    "args",
    [
        pytest.param(("set", "remotes.origin", "s3://b/p"), id="set"),
        pytest.param(("unset", "remotes.origin"), id="unset"),
    ],
)
def test_config_edit_refuses_a_config_that_is_not_a_mapping(
    tmp_path: Path, args: tuple[str, ...]
) -> None:
    """`config set` and `config unset` on a file whose top level is a list fail with one error
    that names the file, and leave the file as it is."""
    home = tmp_path / "home"
    root = tmp_path / "project"
    home.mkdir()
    root.mkdir()
    assert helpers.run_cli(root, home, "git", "init", "-q").returncode == 0
    initialized = helpers.run_pivot(root, home, "init")
    assert initialized.returncode == 0, initialized.stdout + initialized.stderr
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_text("- ab\n")

    result = helpers.run_pivot(root, home, "config", *args)

    assert result.returncode == 1, result.stdout + result.stderr
    errors = [line for line in result.stderr.splitlines() if line.startswith("Error:")]
    assert len(errors) == 1, result.stderr
    assert str(config_path) in errors[0], result.stderr
    assert "not a mapping" in errors[0], result.stderr
    assert config_path.read_text() == "- ab\n"
