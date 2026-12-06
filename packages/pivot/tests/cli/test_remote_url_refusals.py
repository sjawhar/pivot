from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import config, display, exceptions, project
from pivot.remote import config as remote_config
from tests import helpers

if TYPE_CHECKING:
    import pathlib
    import subprocess

_PIPELINE = """\
from pivot import Pipeline, stage


@stage
def process(value: str) -> str:
    return value.upper()


with Pipeline("test") as pipeline:
    process(pipeline.input("input.txt", t=str))
"""

_S3_REFUSAL = (
    "Invalid remote URL: 's3://***'. A remote URL takes no user-info: its bucket part "
    + "holds an '@', or a ':' and is not an S3 access point ARN. "
    + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
)
_GS_REFUSAL = (
    "Invalid remote URL: 'gs://***'. A remote URL takes no user-info: its bucket part "
    + "holds an '@', or a ':' and is not an S3 access point ARN. "
    + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
)
_LEADING_SPACE_REFUSAL = (
    "Invalid remote URL:  s3://***. Expected format: s3://bucket/prefix or gs://bucket/prefix"
)

_REFUSED_URLS = [
    pytest.param("s3://***@bucket/x", "'s3://***'", _S3_REFUSAL, id="already-masked"),
    pytest.param(
        "s3://u:not-a-secret@SEC/RET@bucket/x", "'s3://***'", _S3_REFUSAL, id="mixed-at-slash"
    ),
    pytest.param("s3://arn:SEC/RET@bucket/x", "'s3://***'", _S3_REFUSAL, id="malformed-s3-arn"),
    pytest.param("gs://arn:SEC/RET@bucket/x", "'gs://***'", _GS_REFUSAL, id="malformed-gs-arn"),
    pytest.param(
        " s3://u:SEC RET@bucket/x",
        "' s3://***'",
        _LEADING_SPACE_REFUSAL,
        id="leading-whitespace",
    ),
]

_ACCESS_POINT_URLS = [
    pytest.param(
        "s3://arn:aws:s3:us-west-2:123456789012:accesspoint:myap/prefix", id="accesspoint"
    ),
    pytest.param(
        "s3://arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:myap/prefix",
        id="object-lambda",
    ),
    pytest.param("s3://arn:aws:s3::123456789012:accesspoint:myap.mrap/prefix", id="multi-region"),
    pytest.param(
        "s3://arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-01ac5d28a6a232904"
        + ":accesspoint:myap/prefix",
        id="outposts",
    ),
]


def _helper_project(
    tmp_path: pathlib.Path, value: object
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "input.txt").write_text("input\n")
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_text(yaml.safe_dump({"remotes": {"origin": value}}), encoding="utf-8")
    return root, home, config_path


def _helper_refused(proc: subprocess.CompletedProcess[str], line: str) -> None:
    """`proc` exited 1, `line` is its one stderr line starting `Error`, and no output holds a
    password fragment, the refused URL's suffix or pydantic's text."""
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    errors = [found for found in proc.stderr.splitlines() if found.startswith("Error")]
    assert errors == [line], output
    assert "not-a-secret" not in output, output
    assert "SEC" not in output, output
    assert "RET" not in output, output
    assert "bucket/x" not in output, output
    assert "Traceback" not in output, output
    assert "Unexpected" not in output, output
    assert "Value error," not in output, output
    assert "errors.pydantic.dev" not in output, output


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("status",), id="status"),
        pytest.param(("doctor",), id="doctor"),
        pytest.param(("config", "list"), id="config-list"),
        pytest.param(("remote", "list"), id="remote-list"),
    ],
)
@pytest.mark.parametrize(("url", "shown", "refusal"), _REFUSED_URLS)
def test_refused_remote_markers_never_show_a_url_suffix(
    tmp_path: pathlib.Path, args: tuple[str, ...], url: str, shown: str, refusal: str
) -> None:
    root, home, config_path = _helper_project(tmp_path, url)
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    _helper_refused(
        proc,
        f"Error: Invalid config remotes.origin in {config_path}: {shown}; "
        + f"Remote 'origin': {refusal}",
    )
    assert config_path.read_bytes() == before, "Reading refused config must not rewrite it"


@pytest.mark.parametrize(("url", "shown", "refusal"), _REFUSED_URLS)
def test_config_set_refuses_raw_remote_markers_without_changing_the_file(
    tmp_path: pathlib.Path, url: str, shown: str, refusal: str
) -> None:
    root, home, config_path = _helper_project(tmp_path, "s3://good/prefix")
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, "config", "set", "remotes.origin", url)

    _helper_refused(proc, f"Error: 'remotes.origin': {refusal}")
    assert config_path.read_bytes() == before, "Refused config set must leave the bytes unchanged"


@pytest.mark.parametrize(
    "args", [pytest.param(("status",), id="status"), pytest.param(("doctor",), id="doctor")]
)
def test_binary_remote_url_hides_a_raw_space_password(
    tmp_path: pathlib.Path, args: tuple[str, ...]
) -> None:
    root, home, config_path = _helper_project(tmp_path, b"s3://u:SEC RET@bucket/x")
    before = config_path.read_bytes()
    assert b"!!binary" in before, "The fixture must exercise YAML binary, not a string"

    proc = helpers.run_pivot(root, home, *args)

    _helper_refused(
        proc,
        f"Error: Invalid config remotes.origin in {config_path}: b's3://***'; "
        + f"Remote 'origin': {_S3_REFUSAL}",
    )
    assert config_path.read_bytes() == before, "Reading a binary URL must not rewrite the file"


@pytest.mark.parametrize(
    ("value", "shown", "refusal"),
    [
        pytest.param(
            " s3://u:SEC RET@bucket/x",
            "' s3://***'",
            _LEADING_SPACE_REFUSAL,
            id="leading-whitespace",
        ),
        pytest.param(b"s3://u:SEC RET@bucket/x", "b's3://***'", _S3_REFUSAL, id="yaml-binary"),
    ],
)
def test_merged_remote_refusal_is_safe_without_the_cli(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str | bytes,
    shown: str,
    refusal: str,
) -> None:
    root, home, config_path = _helper_project(tmp_path, value)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(project, "_project_root_cache", root)

    with pytest.raises(exceptions.ConfigValidationError) as raised:
        config.get_merged_config()

    message = str(raised.value)
    assert message == (
        f"Invalid config remotes.origin in {config_path}: {shown}; Remote 'origin': {refusal}"
    ), message
    assert "SEC" not in message and "RET" not in message, message
    assert raised.value.__cause__ is None, "The refusal must not retain a raw pydantic cause"
    assert raised.value.__context__ is None, "The refusal must not retain raw pydantic context"


@pytest.mark.parametrize(
    ("url", "shown", "refusal"),
    [
        pytest.param(
            " s3://u:SEC RET@bucket/x", " s3://***", _LEADING_SPACE_REFUSAL, id="leading-space"
        ),
        pytest.param(
            "\ts3://u:SEC RET@bucket/x",
            "\ts3://***",
            "Invalid remote URL: \ts3://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="leading-tab",
        ),
        pytest.param(
            "u:SEC RET@bucket/x",
            "***",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="no-scheme-separator",
        ),
        pytest.param(
            "s3:/u:SEC RET@bucket/x",
            "***",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="one-slash-after-scheme",
        ),
        pytest.param(
            "u:SEC@bucket/s3://x",
            "***",
            "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="at-before-separator",
        ),
    ],
)
def test_malformed_remote_url_masks_everything_after_the_separator(
    url: str, shown: str, refusal: str
) -> None:
    assert display.redact_remote_url(url) == shown, "Malformed input must not use message redaction"
    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        remote_config.validate_remote_url(url)
    assert str(raised.value) == refusal, "The library refusal must not expose a URL suffix"


@pytest.mark.parametrize("url", _ACCESS_POINT_URLS)
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("config", "list"), id="config-list"),
        pytest.param(("remote", "list"), id="remote-list"),
    ],
)
def test_s3_access_point_arn_shapes_are_listed_whole(
    tmp_path: pathlib.Path, url: str, args: tuple[str, ...]
) -> None:
    root, home, config_path = _helper_project(tmp_path, url)
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert url in proc.stdout, "A genuine S3 access point ARN must not be masked"
    assert config_path.read_bytes() == before, "Listing must preserve the configured ARN"


@pytest.mark.parametrize("url", _ACCESS_POINT_URLS)
def test_status_accepts_s3_access_point_arn_shapes(tmp_path: pathlib.Path, url: str) -> None:
    root, home, config_path = _helper_project(tmp_path, url)
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, "status")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Invalid remote URL" not in proc.stdout + proc.stderr, "Status must accept the ARN"
    assert config_path.read_bytes() == before, "Status must preserve the configured ARN"


@pytest.mark.parametrize("url", _ACCESS_POINT_URLS)
def test_config_set_accepts_s3_access_point_arn_shapes(tmp_path: pathlib.Path, url: str) -> None:
    root, home, config_path = _helper_project(tmp_path, "s3://good/prefix")

    proc = helpers.run_pivot(root, home, "config", "set", "remotes.origin", url)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert url in proc.stdout, "Config set must show the whole accepted ARN"
    stored = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert stored == {"remotes": {"origin": url}}, "Config set must store the whole accepted ARN"


@pytest.mark.parametrize(
    ("value", "clause"),
    [
        pytest.param(
            "",
            "''; Remote 'origin': Invalid remote URL: . "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="empty-url",
        ),
        pytest.param(None, "None; expected Input should be a valid string", id="missing-url"),
        pytest.param(5, "5; expected Input should be a valid string", id="numeric-url"),
        pytest.param(
            "not-a-remote",
            "'not-a-remote'; Remote 'origin': Invalid remote URL: not-a-remote. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="no-scheme",
        ),
        pytest.param(
            "https://bucket/prefix",
            "'https://bucket/prefix'; Remote 'origin': Invalid remote URL: https://bucket/prefix. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            id="unsupported-scheme",
        ),
        pytest.param(
            b"\xff",
            "b'\\xff'; expected Input should be a valid string, "
            + "unable to parse raw data as a unicode string",
            id="binary-invalid-utf8",
        ),
        pytest.param(
            b"s3://u:SEC RET@bucket/x\xff",
            "b's3://***'; expected Input should be a valid string, "
            + "unable to parse raw data as a unicode string",
            id="binary-invalid-utf8-with-credentials",
        ),
    ],
)
@pytest.mark.parametrize(
    "args", [pytest.param(("status",), id="status"), pytest.param(("doctor",), id="doctor")]
)
def test_remote_url_boundary_errors_keep_their_established_rule(
    tmp_path: pathlib.Path, value: object, clause: str, args: tuple[str, ...]
) -> None:
    root, home, config_path = _helper_project(tmp_path, value)
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    _helper_refused(proc, f"Error: Invalid config remotes.origin in {config_path}: {clause}")
    assert config_path.read_bytes() == before, "A boundary error must not rewrite the config"


def test_config_commands_can_repair_a_refused_remote_url(tmp_path: pathlib.Path) -> None:
    root, home, config_path = _helper_project(tmp_path, "s3://u:not-a-secret@SEC/RET@bucket/x")

    replacement = helpers.run_pivot(
        root, home, "config", "set", "remotes.origin", "s3://good/prefix"
    )
    listing = helpers.run_pivot(root, home, "remote", "list")
    removal = helpers.run_pivot(root, home, "config", "unset", "remotes.origin")

    assert replacement.returncode == 0, replacement.stdout + replacement.stderr
    assert listing.returncode == 0, listing.stdout + listing.stderr
    assert "origin: s3://good/prefix" in listing.stdout, "The replacement must be usable"
    assert removal.returncode == 0, removal.stdout + removal.stderr
    stored = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert stored == {}, "Unsetting the repaired remote must remove the entry"
