from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import yaml

from pivot import config, exceptions, project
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

# A remote whose URL the model refuses and holds user-info, and its clause for `{file}`.
_CREDENTIALED_REMOTE = b"remotes:\n  origin: 'ftp://user:not-a-secret@host/x'\n"
_CREDENTIALED_CLAUSE = (
    "Invalid config remotes.origin in {file}: 'ftp://***'; "
    + "Remote 'origin': Invalid remote URL: ftp://***. "
    + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
)


def _bucket_user_info_refusal(scheme: str) -> str:
    """The shared refusal of a remote URL whose raw bucket part holds user-info."""
    return (
        f"Invalid remote URL: '{scheme}://***'. A remote URL takes no user-info: its bucket part "
        + "holds an '@', or a ':' and is not an S3 access point ARN. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
    )


# Remote URLs whose bucket part holds user-info, and their clauses for `{file}`.
_CREDENTIALED_GS_REMOTE = b"remotes:\n  origin: 'gs://user:not-a-secret@Bad_B/x'\n"
_CREDENTIALED_GS_CLAUSE = "Invalid config remotes.origin in {file}: 'gs://***'; " + (
    "Remote 'origin': " + _bucket_user_info_refusal("gs")
)
_CREDENTIALED_S3_REMOTE = b"remotes:\n  origin: 's3://user:not-a-secret@bucket/x'\n"
_CREDENTIALED_S3_CLAUSE = "Invalid config remotes.origin in {file}: 's3://***'; " + (
    "Remote 'origin': " + _bucket_user_info_refusal("s3")
)
# A password holding a raw "/", so the bucket part ends at it and holds a ":" and no "@".
_SLASH_PASSWORD_REMOTE = (
    b"remotes:\n  origin: 's3://AKIAEXAMPLE:wJalrXUtnFEMI/K7MDENG@bucket/prefix'\n"
)
# The refusal of a remote URL whose text before its first "://" is not a scheme
_NO_SCHEME_REFUSAL = (
    "Invalid remote URL: ***. Expected format: s3://bucket/prefix or gs://bucket/prefix"
)
# A remote URL Pivot's grammar does not parse: its bucket part is empty, so its user-info follows
# the first "/"
_EMPTY_BUCKET_REMOTE = b"remotes:\n  origin: 's3:///u:SEC RET@bucket/x'\n"
_EMPTY_BUCKET_CLAUSE = (
    "Invalid config remotes.origin in {file}: 's3://***'; "
    + "Remote 'origin': Invalid remote URL: s3://***. "
    + "Expected format: s3://bucket/prefix or gs://bucket/prefix"
)

# Remote values that are neither text nor bytes, each holding a URL with user-info, the clause
# for `{file}` that names the value's kind alone, and the text no output holds. YAML reads an
# unknown tag on a sequence or a mapping as a list or a mapping, and on a scalar as a tagged value.
_NOT_TEXT_HIDDEN = ("SEC", "RET", "bucket/x", "!url")
_NOT_TEXT_REMOTES = [
    pytest.param(
        b"remotes:\n  origin: ['s3://u:SEC RET@bucket/x']\n",
        "Invalid config remotes.origin in {file}: a list; "
        + "expected Input should be a valid string",
        _NOT_TEXT_HIDDEN,
        id="list-entry",
    ),
    pytest.param(
        b"remotes:\n  origin: {u: 's3://u:SEC RET@bucket/x'}\n",
        "Invalid config remotes.origin in {file}: a mapping; "
        + "expected Input should be a valid string",
        _NOT_TEXT_HIDDEN,
        id="mapping-entry",
    ),
    pytest.param(
        b"remotes: ['s3://u:SEC RET@bucket/x']\n",
        "Invalid config remotes in {file}: a list; expected Input should be a valid dictionary",
        _NOT_TEXT_HIDDEN,
        id="remotes-list",
    ),
    pytest.param(
        b"remotes:\n  origin: !url 's3://u:SEC RET@bucket/x'\n",
        "Invalid config remotes.origin in {file}: a tagged value; "
        + "expected Input should be a valid string",
        _NOT_TEXT_HIDDEN,
        id="tagged-scalar",
    ),
    pytest.param(
        b"remotes:\n  origin: !url ['s3://u:SEC RET@bucket/x']\n",
        "Invalid config remotes.origin in {file}: a list; "
        + "expected Input should be a valid string",
        _NOT_TEXT_HIDDEN,
        id="tagged-sequence",
    ),
    pytest.param(
        b"remotes:\n  origin: !url {u: 's3://u:SEC RET@bucket/x'}\n",
        "Invalid config remotes.origin in {file}: a mapping; "
        + "expected Input should be a valid string",
        _NOT_TEXT_HIDDEN,
        id="tagged-mapping",
    ),
    pytest.param(
        b"remotes:\n  origin: !!set {'s3://u:SEC RET@bucket/x': null}\n",
        "Invalid config remotes.origin in {file}: a set; "
        + "expected Input should be a valid string",
        _NOT_TEXT_HIDDEN,
        id="set-entry",
    ),
    pytest.param(
        b"remotes: !!set {'s3://u:SEC RET@bucket/x': null}\n",
        "Invalid config remotes in {file}: a set; expected Input should be a valid dictionary",
        _NOT_TEXT_HIDDEN,
        id="remotes-set",
    ),
]

_UNSAFE_REMOTE_NAME_CLAUSE = (
    "Invalid config remotes.*** in {file}: 's3://***'; "
    + "Invalid remote name '***': must be alphanumeric, hyphens, or underscores"
)
_REFUSED_REMOTE_NAMES = [
    pytest.param(
        b"remotes:\n  's3://u:SEC RET@bucket/x': s3://good/x\n",
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET", "bucket/x"),
        id="name-url-password-space",
    ),
    pytest.param(
        b"remotes:\n  's3://u:SEC RET@bucket.example/x': s3://good/x\n",
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET", "bucket.example/x"),
        id="name-url-periods",
    ),
    pytest.param(
        b"remotes:\n  'SEC@RET': s3://good/x\n",
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-at",
    ),
    pytest.param(
        b"remotes:\n  'SEC:RET': s3://good/x\n",
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-colon",
    ),
    pytest.param(
        b"remotes:\n  'SEC/RET': s3://good/x\n",
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-slash",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\tRET": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-c0-tab",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\nRET": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-c0-newline",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\x7fRET": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-del",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\x9bRET": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-c1",
    ),
    pytest.param(
        b'remotes:\n  "origin\\n": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("origin",),
        id="name-final-newline",
    ),
    pytest.param(
        b'remotes:\n  "origin\\r": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("origin",),
        id="name-final-carriage-return",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\u202eRET": s3://good/x\n',
        _UNSAFE_REMOTE_NAME_CLAUSE,
        ("SEC", "RET"),
        id="name-layout-control",
    ),
    pytest.param(
        b"remotes:\n  'my.remote!': s3://good/x\n",
        "Invalid config remotes.my.remote! in {file}: 's3://***'; "
        + "Invalid remote name 'my.remote!': must be alphanumeric, hyphens, or underscores",
        (),
        id="name-harmless-period",
    ),
    pytest.param(
        b"remotes:\n  'bad name': s3://good/x\n",
        "Invalid config remotes.bad name in {file}: 's3://***'; "
        + "Invalid remote name 'bad name': must be alphanumeric, hyphens, or underscores",
        (),
        id="name-harmless-space",
    ),
    pytest.param(
        b"remotes:\n  '[key]': s3://good/x\n",
        "Invalid config remotes.[key] in {file}: 's3://***'; "
        + "Invalid remote name '[key]': must be alphanumeric, hyphens, or underscores",
        (),
        id="name-harmless-brackets",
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


_REFUSED_REMOTE_NAME_ARGUMENTS = [
    pytest.param(
        "s3://u:SEC RET@bucket/x",
        "***",
        ("SEC", "RET", "bucket/x"),
        id="url-password-space",
    ),
    pytest.param(
        "s3://u:SEC RET@bucket.example/x",
        "***",
        ("SEC", "RET", "bucket.example/x"),
        id="url-periods",
    ),
    pytest.param("SEC@RET", "***", ("SEC", "RET"), id="at"),
    pytest.param("SEC:RET", "***", ("SEC", "RET"), id="colon"),
    pytest.param("SEC/RET", "***", ("SEC", "RET"), id="slash"),
    pytest.param("SEC\tRET", "***", ("SEC", "RET"), id="c0-tab"),
    pytest.param("SEC\nRET", "***", ("SEC", "RET"), id="c0-newline"),
    pytest.param("SEC\x7fRET", "***", ("SEC", "RET"), id="del"),
    pytest.param("SEC\x9bRET", "***", ("SEC", "RET"), id="c1"),
    pytest.param("origin\n", "***", ("origin",), id="c0-final-newline"),
    pytest.param("SEC\u202eRET", "***", ("SEC", "RET"), id="layout-control"),
    pytest.param("", "", (), id="empty"),
    pytest.param("bad name", "bad name", (), id="harmless-space"),
    pytest.param("[key]", "[key]", (), id="harmless-brackets"),
]


# Remote URLs holding a control character that a command line can carry, each with its scheme and
# what no output may hold: the character, unless a line break, and its escaped form.
_CONTROL_CHARACTER_URL_ARGUMENTS = [
    pytest.param("s3://bucket\n", "s3", ("\\x0a",), id="bucket-final-newline"),
    pytest.param("s3://buc\nket/x", "s3", ("\\x0a",), id="bucket-newline"),
    pytest.param("s3://bucket\t/x", "s3", ("\t", "\\x09"), id="bucket-tab"),
    pytest.param("s3://bu\x85ck/x", "s3", ("\x85", "\\x85"), id="bucket-c1"),
    pytest.param("s3://bucket\x7f/x", "s3", ("\x7f", "\\x7f"), id="bucket-del"),
    pytest.param("s3://bucket\x1b/x", "s3", ("\x1b", "\\x1b"), id="bucket-esc"),
    pytest.param("s3://b/pre\n", "s3", ("\\x0a",), id="prefix-final-newline"),
    pytest.param("s3://b/pre\nfix", "s3", ("\\x0a",), id="prefix-newline"),
    pytest.param("gs://bucket\n", "gs", ("\\x0a",), id="gs-bucket-final-newline"),
    pytest.param("gs://b/pre\n", "gs", ("\\x0a",), id="gs-prefix-final-newline"),
    pytest.param("gs://good/pre\x9bfix", "gs", ("\x9b", "\\x9b"), id="gs-prefix-c1"),
    pytest.param("s3://bu\u202eck/x", "s3", ("\u202e", "\\u202e"), id="bucket-layout-control"),
]
# No command line can hold a NUL byte (execve refuses it); a config file can
_CONTROL_CHARACTER_URLS = [
    *_CONTROL_CHARACTER_URL_ARGUMENTS,
    pytest.param("s3://b/pre\x00", "s3", ("\x00", "\\x00"), id="prefix-nul"),
]


def _helper_project(
    tmp_path: pathlib.Path, project_config: bytes
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    root, home = helpers.git_project(tmp_path)
    (root / "pipeline.py").write_text(_PIPELINE)
    (root / "input.txt").write_text("input\n")
    config_path = root / ".pivot" / "config.yaml"
    config_path.write_bytes(project_config)
    return root, home, config_path


def _helper_refused(
    proc: subprocess.CompletedProcess[str], line: str, hidden: tuple[str, ...]
) -> None:
    """`proc` exited 1, `line` is its one stderr line starting `Error`, and no output holds a
    hidden URL fragment or pydantic's text."""
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    errors = [found for found in proc.stderr.splitlines() if found.startswith("Error")]
    assert errors == [line], output
    assert [part for part in hidden if part in output] == [], output
    assert "Traceback" not in output, output
    assert "Unexpected" not in output, output
    assert "Value error," not in output, output
    assert "errors.pydantic.dev" not in output, output
    assert "validation error for" not in output, output
    assert "[type=" not in output, output


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("status",), id="status"),
        pytest.param(("doctor",), id="doctor"),
        pytest.param(("doctor", "--remote"), id="doctor-remote"),
        pytest.param(("push",), id="push"),
        pytest.param(("config", "list"), id="config-list"),
        pytest.param(("remote", "list"), id="remote-list"),
    ],
)
@pytest.mark.parametrize(
    ("project_config", "clause", "hidden"),
    [
        pytest.param(
            _CREDENTIALED_REMOTE,
            _CREDENTIALED_CLAUSE,
            ("not-a-secret", "host/x"),
            id="url",
        ),
        pytest.param(
            _CREDENTIALED_GS_REMOTE,
            _CREDENTIALED_GS_CLAUSE,
            ("not-a-secret", "Bad_B/x"),
            id="gs-bucket-part",
        ),
        pytest.param(
            _CREDENTIALED_S3_REMOTE,
            _CREDENTIALED_S3_CLAUSE,
            ("not-a-secret", "bucket/x"),
            id="s3-bucket-part",
        ),
        pytest.param(
            b"remotes:\n  origin: 's3://user:not-a-secret?x@bucket/x'\n",
            _CREDENTIALED_S3_CLAUSE,
            ("not-a-secret", "?x", "bucket/x"),
            id="password-question-mark",
        ),
        pytest.param(
            b"remotes:\n  origin: 's3://user:not-a-secret#x@bucket/x'\n",
            _CREDENTIALED_S3_CLAUSE,
            ("not-a-secret", "#x", "bucket/x"),
            id="password-hash",
        ),
        pytest.param(
            b"remotes:\n  origin: 's3://u:SEC RET@bucket/x'\n",
            _CREDENTIALED_S3_CLAUSE,
            ("SEC", "RET", "bucket/x"),
            id="password-space",
        ),
        pytest.param(
            _SLASH_PASSWORD_REMOTE,
            _CREDENTIALED_S3_CLAUSE,
            ("wJalr", "K7MDENG"),
            id="password-slash",
        ),
        pytest.param(
            b"remotes:\n  origin: 's3://***@bucket/x'\n",
            _CREDENTIALED_S3_CLAUSE,
            ("***@", "bucket/x"),
            id="already-masked",
        ),
        pytest.param(
            b"remotes:\n  origin: 's3://u:not-a-secret@SEC/RET@bucket/x'\n",
            _CREDENTIALED_S3_CLAUSE,
            ("not-a-secret", "SEC", "RET", "bucket/x"),
            id="mixed-at-slash",
        ),
        pytest.param(
            b"remotes:\n  origin: 's3://arn:SEC/RET@bucket/x'\n",
            _CREDENTIALED_S3_CLAUSE,
            ("SEC", "RET", "bucket/x"),
            id="malformed-s3-arn",
        ),
        pytest.param(
            b"remotes:\n  origin: 'gs://arn:SEC/RET@bucket/x'\n",
            _CREDENTIALED_GS_CLAUSE,
            ("SEC", "RET", "bucket/x"),
            id="malformed-gs-arn",
        ),
        pytest.param(
            b"remotes:\n  origin: ' s3://u:SEC RET@bucket/x'\n",
            "Invalid config remotes.origin in {file}: '***'; "
            + "Remote 'origin': "
            + _NO_SCHEME_REFUSAL,
            ("SEC", "RET", "bucket/x"),
            id="leading-whitespace",
        ),
        pytest.param(
            b"remotes:\n  origin: !!binary czM6Ly91OlNFQyBSRVRAYnVja2V0L3g=\n",
            "Invalid config remotes.origin in {file}: b's3://***'; "
            + "Remote 'origin': "
            + _bucket_user_info_refusal("s3"),
            ("SEC", "RET", "bucket/x"),
            id="yaml-binary",
        ),
        pytest.param(
            _EMPTY_BUCKET_REMOTE,
            _EMPTY_BUCKET_CLAUSE,
            ("SEC", "RET", "bucket/x"),
            id="empty-bucket",
        ),
        pytest.param(
            b"remotes:\n  origin: 'ftp://u:SEC RET@host/x'\n",
            _CREDENTIALED_CLAUSE,
            ("SEC", "RET", "host/x"),
            id="unsupported-scheme-password-space",
        ),
        *_NOT_TEXT_REMOTES,
        *_REFUSED_REMOTE_NAMES,
    ],
)
def test_a_refused_remote_value_is_named_without_its_credentials(
    tmp_path: pathlib.Path,
    args: tuple[str, ...],
    project_config: bytes,
    clause: str,
    hidden: tuple[str, ...],
) -> None:
    """A refused remote value hides its contents, and an unsafe refused name shows as `***`,
    with the key, file and rule and no bucket or password fragment."""
    root, home, config_path = _helper_project(tmp_path, project_config)
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    _helper_refused(proc, "Error: " + clause.format(file=config_path), hidden)
    assert config_path.read_bytes() == before, "Reading refused config must not rewrite it"


@pytest.mark.parametrize(
    ("url", "refusal", "hidden"),
    [
        pytest.param(
            "ftp://user:not-a-secret@host/x",
            "Invalid remote URL: ftp://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            ("not-a-secret", "host/x"),
            id="unsupported-scheme",
        ),
        pytest.param(
            "gs://user:not-a-secret@Bad_B/x",
            _bucket_user_info_refusal("gs"),
            ("not-a-secret", "Bad_B/x"),
            id="gs",
        ),
        pytest.param(
            "s3://user:not-a-secret@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("not-a-secret", "bucket/x"),
            id="s3",
        ),
        pytest.param(
            "s3://user:not-a-secret?x@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("not-a-secret", "?x", "bucket/x"),
            id="password-question-mark",
        ),
        pytest.param(
            "s3://user:not-a-secret#x@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("not-a-secret", "#x", "bucket/x"),
            id="password-hash",
        ),
        pytest.param(
            "s3://u:SEC RET@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("SEC", "RET", "bucket/x"),
            id="s3-password-space",
        ),
        pytest.param(
            "s3://AKIAEXAMPLE:wJalrXUtnFEMI/K7MDENG@bucket/prefix",
            _bucket_user_info_refusal("s3"),
            ("wJalr", "K7MDENG"),
            id="s3-password-slash",
        ),
        pytest.param(
            "s3://***@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("***@", "bucket/x"),
            id="already-masked",
        ),
        pytest.param(
            "s3://u:not-a-secret@SEC/RET@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("not-a-secret", "SEC", "RET", "bucket/x"),
            id="mixed-at-slash",
        ),
        pytest.param(
            "s3://arn:SEC/RET@bucket/x",
            _bucket_user_info_refusal("s3"),
            ("SEC", "RET", "bucket/x"),
            id="malformed-s3-arn",
        ),
        pytest.param(
            "gs://arn:SEC/RET@bucket/x",
            _bucket_user_info_refusal("gs"),
            ("SEC", "RET", "bucket/x"),
            id="malformed-gs-arn",
        ),
        pytest.param(
            " s3://u:SEC RET@bucket/x",
            _NO_SCHEME_REFUSAL,
            ("SEC", "RET", "bucket/x"),
            id="leading-whitespace",
        ),
        pytest.param(
            "s3:///u:SEC RET@bucket/x",
            "Invalid remote URL: s3://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            ("SEC", "RET", "bucket/x"),
            id="empty-bucket",
        ),
        pytest.param(
            "ftp://u:SEC RET@host/x",
            "Invalid remote URL: ftp://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            ("SEC", "RET", "host/x"),
            id="unsupported-scheme-password-space",
        ),
    ],
)
def test_config_set_refuses_a_remote_url_whose_bucket_part_holds_user_info(
    tmp_path: pathlib.Path, url: str, refusal: str, hidden: tuple[str, ...]
) -> None:
    """`config set` hides the whole refused URL after its scheme and leaves the file unchanged."""
    config_bytes = b"core:\n  max_workers: 2\n"
    root, home, config_path = _helper_project(tmp_path, config_bytes)

    proc = helpers.run_pivot(root, home, "config", "set", "remotes.origin", url)

    _helper_refused(proc, "Error: 'remotes.origin': " + refusal, hidden)
    assert config_path.read_bytes() == config_bytes, "config set wrote the file"


@pytest.mark.parametrize(
    ("name", "shown", "hidden"),
    _REFUSED_REMOTE_NAME_ARGUMENTS,
)
def test_config_set_masks_unsafe_remote_names(
    tmp_path: pathlib.Path, name: str, shown: str, hidden: tuple[str, ...]
) -> None:
    """A refused name stays private even when periods would route it as an unknown key."""
    config_bytes = b"core:\n  max_workers: 2\n"
    root, home, config_path = _helper_project(tmp_path, config_bytes)

    proc = helpers.run_pivot(root, home, "config", "set", f"remotes.{name}", "s3://good/x")

    _helper_refused(
        proc,
        f"Error: Invalid remote name '{shown}': must be alphanumeric, hyphens, or underscores",
        hidden,
    )
    assert config_path.read_bytes() == config_bytes, "A refused name must not rewrite the file"


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("config", "get"), id="get-text-effective"),
        pytest.param(("config", "get", "--local"), id="get-text-local"),
        pytest.param(("config", "get", "--global"), id="get-text-global"),
        pytest.param(("config", "get", "--json"), id="get-json-effective"),
        pytest.param(("config", "get", "--local", "--json"), id="get-json-local"),
        pytest.param(("config", "get", "--global", "--json"), id="get-json-global"),
        pytest.param(("config", "unset"), id="unset-local"),
        pytest.param(("config", "unset", "--global"), id="unset-global"),
    ],
)
@pytest.mark.parametrize(
    ("name", "shown", "hidden"),
    [
        *_REFUSED_REMOTE_NAME_ARGUMENTS,
        pytest.param("my.remote!", "my.remote!", (), id="harmless-period"),
    ],
)
def test_unknown_remote_keys_hide_unsafe_names(
    tmp_path: pathlib.Path,
    args: tuple[str, ...],
    name: str,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """An unknown remote key is refused without showing an unsafe name or changing either file."""
    config_bytes = b"core:\n  max_workers: 2\n"
    global_bytes = b"core:\n  max_workers: 3\n"
    root, home, config_path = _helper_project(tmp_path, config_bytes)
    global_path = home / ".config" / "pivot" / "config.yaml"
    global_path.parent.mkdir(parents=True, exist_ok=True)
    global_path.write_bytes(global_bytes)

    proc = helpers.run_pivot(root, home, *args, f"remotes.{name}")

    _helper_refused(proc, f"Error: Unknown config key: 'remotes.{shown}'", hidden)
    assert config_path.read_bytes() == config_bytes, "A refused key rewrote the project config"
    assert global_path.read_bytes() == global_bytes, "A refused key rewrote the global config"


@pytest.mark.parametrize(
    ("project_config", "clause", "hidden"),
    [
        pytest.param(
            _CREDENTIALED_REMOTE,
            _CREDENTIALED_CLAUSE,
            ("not-a-secret", "host/x"),
            id="unsupported-scheme",
        ),
        pytest.param(
            b"remotes:\n  origin: ' s3://u:SEC RET@bucket/x'\n",
            "Invalid config remotes.origin in {file}: '***'; "
            + "Remote 'origin': "
            + _NO_SCHEME_REFUSAL,
            ("SEC", "RET", "bucket/x"),
            id="leading-whitespace",
        ),
        pytest.param(
            b"remotes:\n  origin: !!binary czM6Ly91OlNFQyBSRVRAYnVja2V0L3g=\n",
            "Invalid config remotes.origin in {file}: b's3://***'; "
            + "Remote 'origin': "
            + _bucket_user_info_refusal("s3"),
            ("SEC", "RET", "bucket/x"),
            id="yaml-binary",
        ),
        pytest.param(
            _EMPTY_BUCKET_REMOTE,
            _EMPTY_BUCKET_CLAUSE,
            ("SEC", "RET", "bucket/x"),
            id="empty-bucket",
        ),
        *_NOT_TEXT_REMOTES,
    ],
)
def test_the_merged_config_read_raises_the_error_without_credentials(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    project_config: bytes,
    clause: str,
    hidden: tuple[str, ...],
) -> None:
    """The merged config error hides credentials in its text and carries no pydantic error,
    neither as its cause nor as its context."""
    root, home, config_path = _helper_project(tmp_path, project_config)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(project, "_project_root_cache", root)

    with pytest.raises(exceptions.ConfigValidationError) as raised:
        config.get_merged_config()

    message = str(raised.value)
    assert message == clause.format(file=config_path), message
    assert [part for part in hidden if part in message] == [], message
    assert raised.value.__cause__ is None, repr(raised.value.__cause__)
    assert raised.value.__context__ is None, repr(raised.value.__context__)


def test_each_refused_remote_has_its_own_clause_in_mapping_order(
    tmp_path: pathlib.Path,
) -> None:
    """Each refused remote has a clause naming its key and file, in the mapping's order, and
    showing its URL by the scheme alone."""
    root, home, config_path = _helper_project(
        tmp_path, b"remotes:\n  a: ftp://h/x\n  b: ftp://h/y\n"
    )

    proc = helpers.run_pivot(root, home, "status")

    _helper_refused(
        proc,
        f"Error: Invalid config remotes.a in {config_path}: 'ftp://***'; "
        + "Remote 'a': Invalid remote URL: ftp://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix. "
        + f"Invalid config remotes.b in {config_path}: 'ftp://***'; "
        + "Remote 'b': Invalid remote URL: ftp://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
        ("h/x", "h/y"),
    )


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
    root, home, config_path = _helper_project(tmp_path, f"remotes:\n  origin: '{url}'\n".encode())
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert url in proc.stdout, "A genuine S3 access point ARN must not be masked"
    assert config_path.read_bytes() == before, "Listing must preserve the configured ARN"


@pytest.mark.parametrize("url", _ACCESS_POINT_URLS)
def test_status_accepts_s3_access_point_arn_shapes(tmp_path: pathlib.Path, url: str) -> None:
    root, home, config_path = _helper_project(tmp_path, f"remotes:\n  origin: '{url}'\n".encode())
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, "status")

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Invalid remote URL" not in proc.stdout + proc.stderr, "Status must accept the ARN"
    assert config_path.read_bytes() == before, "Status must preserve the configured ARN"


@pytest.mark.parametrize("url", _ACCESS_POINT_URLS)
def test_config_set_accepts_s3_access_point_arn_shapes(tmp_path: pathlib.Path, url: str) -> None:
    root, home, config_path = _helper_project(tmp_path, b"remotes:\n  origin: s3://good/prefix\n")

    proc = helpers.run_pivot(root, home, "config", "set", "remotes.origin", url)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert url in proc.stdout, "Config set must show the whole accepted ARN"
    stored = config.load_config_file(config_path)
    assert stored == {"remotes": {"origin": url}}, "Config set must store the whole accepted ARN"


@pytest.mark.parametrize(
    ("value", "clause", "hidden"),
    [
        pytest.param(
            "",
            "'***'; Remote 'origin': " + _NO_SCHEME_REFUSAL,
            (),
            id="empty-url",
        ),
        pytest.param(None, "null; expected Input should be a valid string", (), id="missing-url"),
        pytest.param(
            5, "an integer; expected Input should be a valid string", (), id="numeric-url"
        ),
        pytest.param(
            "not-a-remote",
            "'***'; Remote 'origin': " + _NO_SCHEME_REFUSAL,
            ("not-a-remote",),
            id="no-scheme",
        ),
        pytest.param(
            "https://host-not-shown/path-not-shown",
            "'https://***'; Remote 'origin': Invalid remote URL: https://***. "
            + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
            ("host-not-shown", "path-not-shown"),
            id="unsupported-scheme",
        ),
        pytest.param(
            b"\xff",
            "b'***'; expected Input should be a valid string, "
            + "unable to parse raw data as a unicode string",
            (),
            id="binary-invalid-utf8",
        ),
        pytest.param(
            b"s3://u:SEC RET@bucket/x\xff",
            "b's3://***'; expected Input should be a valid string, "
            + "unable to parse raw data as a unicode string",
            ("SEC", "RET", "bucket/x"),
            id="binary-invalid-utf8-with-credentials",
        ),
    ],
)
@pytest.mark.parametrize(
    "args", [pytest.param(("status",), id="status"), pytest.param(("doctor",), id="doctor")]
)
def test_remote_url_boundary_errors_keep_their_established_rule(
    tmp_path: pathlib.Path,
    value: object,
    clause: str,
    hidden: tuple[str, ...],
    args: tuple[str, ...],
) -> None:
    raw_config = yaml.safe_dump({"remotes": {"origin": value}}).encode()
    root, home, config_path = _helper_project(tmp_path, raw_config)
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    _helper_refused(
        proc, f"Error: Invalid config remotes.origin in {config_path}: {clause}", hidden
    )
    assert config_path.read_bytes() == before, "A boundary error must not rewrite the config"


def test_config_commands_can_repair_a_refused_remote_url(tmp_path: pathlib.Path) -> None:
    root, home, config_path = _helper_project(
        tmp_path, b"remotes:\n  origin: 's3://u:not-a-secret@SEC/RET@bucket/x'\n"
    )

    replacement = helpers.run_pivot(
        root, home, "config", "set", "remotes.origin", "s3://good/prefix"
    )
    listing = helpers.run_pivot(root, home, "remote", "list")
    removal = helpers.run_pivot(root, home, "config", "unset", "remotes.origin")

    assert replacement.returncode == 0, replacement.stdout + replacement.stderr
    assert listing.returncode == 0, listing.stdout + listing.stderr
    assert "origin: s3://good/prefix" in listing.stdout, "The replacement must be usable"
    assert removal.returncode == 0, removal.stdout + removal.stderr
    stored = config.load_config_file(config_path)
    assert stored == {}, "Unsetting the repaired remote must remove the entry"


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(("status",), id="status"),
        pytest.param(("remote", "list"), id="remote-list"),
        pytest.param(("config", "list"), id="config-list"),
    ],
)
@pytest.mark.parametrize(("url", "scheme", "hidden"), _CONTROL_CHARACTER_URLS)
def test_a_remote_url_holding_a_control_character_is_refused(
    tmp_path: pathlib.Path, args: tuple[str, ...], url: str, scheme: str, hidden: tuple[str, ...]
) -> None:
    """A remote URL in the project config that holds a control character anywhere, a final
    newline included, is refused as a URL Pivot cannot parse, shown by its scheme alone."""
    # A JSON string is a YAML double-quoted scalar, so every character is written as an escape
    root, home, config_path = _helper_project(
        tmp_path, b"remotes:\n  origin: " + json.dumps(url).encode() + b"\n"
    )
    before = config_path.read_bytes()

    proc = helpers.run_pivot(root, home, *args)

    _helper_refused(
        proc,
        f"Error: Invalid config remotes.origin in {config_path}: '{scheme}://***'; "
        + f"Remote 'origin': Invalid remote URL: {scheme}://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
        hidden,
    )
    assert config_path.read_bytes() == before, "Reading refused config must not rewrite it"


@pytest.mark.parametrize(("url", "scheme", "hidden"), _CONTROL_CHARACTER_URL_ARGUMENTS)
def test_config_set_refuses_a_remote_url_holding_a_control_character(
    tmp_path: pathlib.Path, url: str, scheme: str, hidden: tuple[str, ...]
) -> None:
    """`config set` refuses a remote URL that holds a control character anywhere, shown by its
    scheme alone, and leaves the file unchanged."""
    config_bytes = b"core:\n  max_workers: 2\n"
    root, home, config_path = _helper_project(tmp_path, config_bytes)

    proc = helpers.run_pivot(root, home, "config", "set", "remotes.origin", url)

    _helper_refused(
        proc,
        f"Error: 'remotes.origin': Invalid remote URL: {scheme}://***. "
        + "Expected format: s3://bucket/prefix or gs://bucket/prefix",
        hidden,
    )
    assert config_path.read_bytes() == config_bytes, "config set wrote the file"
