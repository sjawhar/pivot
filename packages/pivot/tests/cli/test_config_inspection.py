from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests import helpers

if TYPE_CHECKING:
    import pathlib

_RAW_READ_SCOPES = [
    pytest.param("local", (), "local", id="local-effective"),
    pytest.param("local", ("--local",), "local", id="local-explicit"),
    pytest.param("global", (), "global", id="global-effective"),
    pytest.param("global", ("--global",), "global", id="global-explicit"),
]

_RAW_REMOTE_VALUES = [
    pytest.param(
        b"remotes:\n  origin: 's3://u:SEC RET@bucket/x'\n",
        "origin",
        "s3://***",
        ("SEC", "RET", "bucket/x"),
        id="password-space",
    ),
    pytest.param(
        b"remotes:\n  origin: 'gs://u:SEC RET@bucket/x'\n",
        "origin",
        "gs://***",
        ("SEC", "RET", "bucket/x"),
        id="gs-password-space",
    ),
    pytest.param(
        b"remotes:\n  origin: 's3://AKID:wJalr/K7MDENG@bucket/x'\n",
        "origin",
        "s3://***",
        ("AKID", "wJalr", "K7MDENG", "bucket/x"),
        id="password-slash",
    ),
    pytest.param(
        b"remotes:\n  origin: 's3:///u:SEC@bucket/x'\n",
        "origin",
        "s3://***",
        ("SEC", "bucket/x"),
        id="empty-bucket",
    ),
    pytest.param(
        b"remotes:\n  origin: 'ftp://u:SEC RET@host/x'\n",
        "origin",
        "ftp://***",
        ("SEC", "RET", "host/x"),
        id="unsupported-scheme",
    ),
    pytest.param(
        b"remotes:\n  origin: ' s3://u:SEC RET@bucket/x'\n",
        "origin",
        "***",
        ("SEC", "RET", "bucket/x"),
        id="leading-whitespace",
    ),
    pytest.param(
        b"remotes:\n  origin: s3://good/x\n",
        "origin",
        "s3://good/x",
        (),
        id="valid-s3",
    ),
    pytest.param(
        b"remotes:\n  origin: gs://good/x\n",
        "origin",
        "gs://good/x",
        (),
        id="valid-gs",
    ),
    pytest.param(
        b"remotes:\n  origin: s3://arn:aws:s3:us-west-2:123456789012:accesspoint:myap/prefix\n",
        "origin",
        "s3://arn:aws:s3:us-west-2:123456789012:accesspoint:myap/prefix",
        (),
        id="valid-accesspoint",
    ),
    pytest.param(
        b"remotes:\n  origin: "
        + b"s3://arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:myap/prefix\n",
        "origin",
        "s3://arn:aws:s3-object-lambda:us-west-2:123456789012:accesspoint:myap/prefix",
        (),
        id="valid-object-lambda",
    ),
    pytest.param(
        b"remotes:\n  origin: s3://arn:aws:s3::123456789012:accesspoint:myap.mrap/prefix\n",
        "origin",
        "s3://arn:aws:s3::123456789012:accesspoint:myap.mrap/prefix",
        (),
        id="valid-multi-region",
    ),
    pytest.param(
        b"remotes:\n  origin: "
        + b"s3://arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-01ac5d28a6a232904"
        + b":accesspoint:myap/prefix\n",
        "origin",
        "s3://arn:aws:s3-outposts:us-west-2:123456789012:outpost:op-01ac5d28a6a232904"
        + ":accesspoint:myap/prefix",
        (),
        id="valid-outposts",
    ),
    pytest.param(
        b"remotes:\n  origin: !!binary czM6Ly91OlNFQyBSRVRAYnVja2V0L3g=\n",
        "origin",
        "b's3://***'",
        ("SEC", "RET", "bucket/x"),
        id="binary-credentials",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom 's3://u:SEC RET@bucket/x'\n",
        "origin",
        "s3://***",
        ("SEC", "RET", "bucket/x"),
        id="tagged-scalar-credentials",
    ),
    pytest.param(
        b"remotes:\n  origin: !!binary czM6Ly9nb29kL3g=\n",
        "origin",
        "b's3://good/x'",
        (),
        id="valid-binary",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom s3://good/x\n",
        "origin",
        "s3://good/x",
        (),
        id="valid-tagged-scalar",
    ),
    pytest.param(
        b"remotes:\n  origin: ['s3://u:SEC RET@bucket/x']\n",
        "origin",
        "a list",
        ("SEC", "RET", "bucket/x"),
        id="entry-list",
    ),
    pytest.param(
        b"remotes:\n  origin: {u: 's3://u:SEC RET@bucket/x'}\n",
        "origin",
        "a mapping",
        ("SEC", "RET", "bucket/x"),
        id="entry-mapping",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom ['s3://u:SEC RET@bucket/x']\n",
        "origin",
        "a list",
        ("SEC", "RET", "bucket/x"),
        id="entry-tagged-list",
    ),
    pytest.param(
        b"remotes:\n  origin: !custom {u: 's3://u:SEC RET@bucket/x'}\n",
        "origin",
        "a mapping",
        ("SEC", "RET", "bucket/x"),
        id="entry-tagged-mapping",
    ),
    pytest.param(
        b"remotes:\n  origin: !!set {'s3://u:SEC RET@bucket/x': null}\n",
        "origin",
        "a set",
        ("SEC", "RET", "bucket/x"),
        id="entry-set",
    ),
]

_RAW_REMOTE_NAMES = [
    pytest.param(
        b"remotes:\n  's3://u:SEC RET@bucket/x': s3://good/x\n",
        "***:1",
        "s3://good/x",
        ("SEC", "RET", "bucket/x"),
        id="name-url-password-space",
    ),
    pytest.param(
        b"remotes:\n  'SEC@RET': s3://good/x\n",
        "***:1",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-at",
    ),
    pytest.param(
        b"remotes:\n  'SEC:RET': s3://good/x\n",
        "***:1",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-colon",
    ),
    pytest.param(
        b"remotes:\n  'SEC/RET': s3://good/x\n",
        "***:1",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-slash",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\tRET": s3://good/x\n',
        "***:1",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-c0-tab",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\x7fRET": s3://good/x\n',
        "***:1",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-del",
    ),
    pytest.param(
        b'remotes:\n  "SEC\\x9bRET": s3://good/x\n',
        "***:1",
        "s3://good/x",
        ("SEC", "RET"),
        id="name-c1",
    ),
    pytest.param(
        b"remotes:\n  's3://u:SEC RET@bucket.example/x': s3://good/x\n",
        "***:1",
        "s3://good/x",
        ("SEC", "RET", "bucket.example/x"),
        id="name-url-periods",
    ),
    pytest.param(
        b"remotes:\n  'my.remote!': s3://good/x\n",
        "my.remote!",
        "s3://good/x",
        (),
        id="name-harmless-period",
    ),
]


def _helper_raw_config_project(
    tmp_path: pathlib.Path, raw_config: bytes, scope: str
) -> tuple[pathlib.Path, pathlib.Path, dict[pathlib.Path, bytes]]:
    root, home = helpers.git_project(tmp_path)
    paths = {
        "local": root / ".pivot" / "config.yaml",
        "global": home / ".config" / "pivot" / "config.yaml",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}\n")
    paths[scope].write_bytes(raw_config)
    before = {path: path.read_bytes() for path in paths.values()}
    return root, home, before


@pytest.mark.parametrize(("scope", "options", "source"), _RAW_READ_SCOPES)
@pytest.mark.parametrize(("raw_config", "name", "shown", "hidden"), _RAW_REMOTE_VALUES)
def test_raw_config_get_masks_refused_remote_urls(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
    name: str,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """Raw inspection masks URLs and containers and writes scalar text identically as JSON."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)
    key = f"remotes.{name}"

    text = helpers.run_pivot(root, home, "config", "get", *options, key)
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", key)

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"{key} = {shown} ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": key,
        "value": shown,
        "source": source,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in hidden if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", ("--local",), "local", id="local"),
        pytest.param("global", ("--global",), "global", id="global"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "name", "shown", "hidden"), [*_RAW_REMOTE_VALUES, *_RAW_REMOTE_NAMES]
)
def test_raw_config_list_masks_remote_names_and_urls(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
    name: str,
    shown: str,
    hidden: tuple[str, ...],
) -> None:
    """Raw listings share name and URL masking without refusing readable files."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout.startswith(f"remotes.{name} = {shown} ("), text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {"remotes": {name: shown}}, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in hidden if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", ("--local",), "local", id="local"),
        pytest.param("global", ("--global",), "global", id="global"),
    ],
)
def test_raw_config_list_numbers_masked_remote_names_by_file_position(
    tmp_path: pathlib.Path, scope: str, options: tuple[str, ...], source: str
) -> None:
    """Masked names use positions among all entries, so text and JSON keep every remote."""
    root, home, before = _helper_raw_config_project(
        tmp_path,
        b"remotes:\n"
        + b"  origin: s3://good/x\n"
        + b"  's3://u:SEC RET@h/x': s3://first/x\n"
        + b"  'gs://u:START RET@h/x': gs://second/x\n"
        + b"  '***': s3://third/x\n"
        + b"  '***:2': s3://fourth/x\n",
        scope,
    )

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == (
        f"remotes.origin = s3://good/x ({source})\n"
        + f"remotes.***:2 = s3://first/x ({source})\n"
        + f"remotes.***:3 = gs://second/x ({source})\n"
        + f"remotes.*** = s3://third/x ({source})\n"
        + f"remotes.***:5 = s3://fourth/x ({source})\n"
    ), text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "remotes": {
            "origin": "s3://good/x",
            "***:2": "s3://first/x",
            "***:3": "gs://second/x",
            "***": "s3://third/x",
            "***:5": "s3://fourth/x",
        }
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in ("SEC", "START", "RET") if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", ("--local",), "local", id="local"),
        pytest.param("global", ("--global",), "global", id="global"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "kind"),
    [
        pytest.param(b"remotes: ['s3://u:SEC RET@bucket/x']\n", "a list", id="list"),
        pytest.param(b"remotes: !!set {'s3://u:SEC RET@bucket/x': null}\n", "a set", id="set"),
    ],
)
def test_raw_config_list_shows_a_whole_remotes_container_by_its_kind(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
    kind: str,
) -> None:
    """A whole remotes list or set shows by kind without reading URLs from its items."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"remotes = {kind} ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {"remotes": kind}, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in ("SEC", "RET", "bucket/x") if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(("scope", "options", "source"), _RAW_READ_SCOPES)
@pytest.mark.parametrize(
    ("raw_config", "kind"),
    [
        pytest.param(b"default_remote: ['s3://u:SEC RET@bucket/x']\n", "a list", id="list"),
        pytest.param(
            b"default_remote: {'s3://u:SEC RET@bucket/x': "
            + b"'s3://AKID:wJalr/K7MDENG@bucket/x'}\n",
            "a mapping",
            id="mapping",
        ),
    ],
)
def test_raw_config_inspection_shows_a_default_remote_that_is_not_text_by_its_kind(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
    kind: str,
) -> None:
    """A `default_remote` list or mapping shows as one `default_remote` value naming its kind in
    `config get` and `config list`, text and JSON: no item shows, and no key of a mapping becomes
    part of a shown key."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "get", *options, "default_remote")
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", "default_remote")
    listed = helpers.run_pivot(root, home, "config", "list", f"--{scope}")
    listed_json = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"default_remote = {kind} ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "default_remote",
        "value": kind,
        "source": source,
    }, as_json.stdout
    assert listed.returncode == 0, listed.stdout + listed.stderr
    assert listed.stdout == f"default_remote = {kind} ({scope})\n", listed.stdout
    assert listed_json.returncode == 0, listed_json.stdout + listed_json.stderr
    assert json.loads(listed_json.stdout) == {"default_remote": kind}, listed_json.stdout
    output = (
        text.stdout
        + text.stderr
        + as_json.stdout
        + as_json.stderr
        + listed.stdout
        + listed.stderr
        + listed_json.stdout
        + listed_json.stderr
    )
    assert [part for part in ("SEC", "RET", "wJalr", "K7MDENG") if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_raw_config_list_masks_a_default_remote_under_a_tagged_key(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A raw file's YAML-tagged `default_remote` key (`!!str`) shows as `default_remote` without
    being equal to it; `config list` masks its value as it masks an untagged key's."""
    root, home, before = _helper_raw_config_project(
        tmp_path, b"!!str default_remote: 's3://u:SEC RET@bucket/x'\n", scope
    )

    listed = helpers.run_pivot(root, home, "config", "list", f"--{scope}")

    assert listed.returncode == 0, listed.stdout + listed.stderr
    masked = [row for row in listed.stdout.splitlines() if row.startswith("default_remote = *** (")]
    assert len(masked) == 1, listed.stdout
    output = listed.stdout + listed.stderr
    assert [part for part in ("SEC", "RET") if part in output] == [], output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options"),
    [
        pytest.param("local", ("--local",), id="local"),
        pytest.param("global", ("--global",), id="global"),
    ],
)
@pytest.mark.parametrize(
    ("raw_config", "listed", "rows"),
    [
        pytest.param(
            b"remotes:\n  7: s3://good/x\n",
            {"remotes": {"7": "s3://good/x"}},
            ["remotes.7 = s3://good/x ("],
            id="integer-name",
        ),
        pytest.param(
            b"remotes:\n  1.5: s3://good/x\n",
            {"remotes": {"1.5": "s3://good/x"}},
            ["remotes.1.5 = s3://good/x ("],
            id="float-name",
        ),
        pytest.param(
            b"remotes:\n  .inf: s3://good/x\n",
            {"remotes": {"Infinity": "s3://good/x"}},
            ["remotes.inf = s3://good/x ("],
            id="inf-name",
        ),
        pytest.param(
            b"remotes:\n  true: s3://good/x\n",
            {"remotes": {"true": "s3://good/x"}},
            ["remotes.True = s3://good/x ("],
            id="boolean-name",
        ),
        pytest.param(
            b"remotes:\n  null: s3://good/x\n",
            {"remotes": {"null": "s3://good/x"}},
            ["remotes.None = s3://good/x ("],
            id="null-name",
        ),
        pytest.param(
            b"remotes:\n  2020-01-01: s3://good/x\n",
            {"remotes": {"2020-01-01": "s3://good/x"}},
            ["remotes.2020-01-01 = s3://good/x ("],
            id="date-name",
        ),
        pytest.param(
            b"remotes:\n  2020-01-01 10:00:00: s3://good/x\n",
            {"remotes": {"***:1": "s3://good/x"}},
            ["remotes.***:1 = s3://good/x ("],
            id="datetime-name",
        ),
        pytest.param(
            b"remotes:\n  ? [a, b]\n  : s3://good/x\n",
            {"remotes": {"('a', 'b')": "s3://good/x"}},
            ["remotes.('a', 'b') = s3://good/x ("],
            id="complex-name",
        ),
        pytest.param(
            b"remotes:\n  2020-01-01: s3://a/x\n  '2020-01-01': s3://b/x\n",
            {"remotes": {"2020-01-01": "s3://a/x", "***:2": "s3://b/x"}},
            ["remotes.2020-01-01 = s3://a/x (", "remotes.2020-01-01 = s3://b/x ("],
            id="date-and-string",
        ),
        pytest.param(
            b"remotes:\n  7: s3://a/x\n  '7': s3://b/x\n",
            {"remotes": {"7": "s3://a/x", "***:2": "s3://b/x"}},
            ["remotes.7 = s3://a/x (", "remotes.7 = s3://b/x ("],
            id="integer-and-string",
        ),
        pytest.param(
            b"remotes:\n  true: s3://a/x\n  'true': s3://b/x\n",
            {"remotes": {"true": "s3://a/x", "***:2": "s3://b/x"}},
            ["remotes.True = s3://a/x (", "remotes.true = s3://b/x ("],
            id="boolean-and-string",
        ),
    ],
)
def test_raw_config_list_shows_non_string_remote_names(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    raw_config: bytes,
    listed: dict[str, dict[str, str]],
    rows: list[str],
) -> None:
    """Raw listings show integer, float, boolean, null, date, datetime and complex YAML remote
    names. The text form renders each name with `str()`, as other rows render their key segments
    (`true` shows `True`, `null` `None`, `.inf` `inf`). JSON writes a number, boolean or null name
    as JSON writes it, gives any other name the text form's text, and shows a later name whose
    text an earlier entry holds as `***:<n>`."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "list", *options)
    as_json = helpers.run_pivot(root, home, "config", "list", *options, "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert len(text.stdout.splitlines()) == len(rows), text.stdout
    missing = [row for row in rows if row not in text.stdout]
    assert missing == [], text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == listed, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(
    ("scope", "options", "source"),
    [
        pytest.param("local", (), "unknown", id="local-effective"),
        pytest.param("local", ("--local",), "local", id="local-explicit"),
        pytest.param("global", (), "unknown", id="global-effective"),
        pytest.param("global", ("--global",), "global", id="global-explicit"),
    ],
)
@pytest.mark.parametrize(
    "raw_config",
    [
        pytest.param(b"remotes:\n  's3://u:SEC RET@bucket/x': s3://good/x\n", id="unsafe-name"),
        pytest.param(b"remotes: ['s3://u:SEC RET@bucket/x']\n", id="remotes-list"),
        pytest.param(b"remotes: !!set {'s3://u:SEC RET@bucket/x': null}\n", id="remotes-set"),
    ],
)
def test_raw_config_get_keeps_an_absent_remote_absent(
    tmp_path: pathlib.Path,
    scope: str,
    options: tuple[str, ...],
    source: str,
    raw_config: bytes,
) -> None:
    """An unsafe name or a whole remotes container keeps an absent origin value absent."""
    root, home, before = _helper_raw_config_project(tmp_path, raw_config, scope)

    text = helpers.run_pivot(root, home, "config", "get", *options, "remotes.origin")
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", "remotes.origin")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"remotes.origin = (not set) ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "remotes.origin",
        "value": None,
        "source": source,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert [part for part in ("SEC", "RET") if part in output] == [], output
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize("scope", ["local", "global"])
def test_raw_config_get_keeps_an_absent_default_remote_absent(
    tmp_path: pathlib.Path, scope: str
) -> None:
    """A scoped read of a file that holds no `default_remote` shows it as not set, and JSON as
    null."""
    root, home, before = _helper_raw_config_project(tmp_path, b"{}\n", scope)

    text = helpers.run_pivot(root, home, "config", "get", f"--{scope}", "default_remote")
    as_json = helpers.run_pivot(
        root, home, "config", "get", f"--{scope}", "--json", "default_remote"
    )

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"default_remote = (not set) ({scope})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "default_remote",
        "value": None,
        "source": scope,
    }, as_json.stdout
    output = text.stdout + text.stderr + as_json.stdout + as_json.stderr
    assert "Unexpected" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"


@pytest.mark.parametrize(("scope", "options", "source"), _RAW_READ_SCOPES)
def test_raw_config_inspection_preserves_other_stored_values(
    tmp_path: pathlib.Path, scope: str, options: tuple[str, ...], source: str
) -> None:
    """Only remote entries and `default_remote` show through the remote masks; other fields,
    here `cache.dir`, keep free-text URL redaction."""
    root, home, before = _helper_raw_config_project(
        tmp_path, b"cache:\n  dir: 'https://someuser@host/x'\n", scope
    )

    text = helpers.run_pivot(root, home, "config", "get", *options, "cache.dir")
    as_json = helpers.run_pivot(root, home, "config", "get", *options, "--json", "cache.dir")
    listed = helpers.run_pivot(root, home, "config", "list", f"--{scope}")
    listed_json = helpers.run_pivot(root, home, "config", "list", f"--{scope}", "--json")

    assert text.returncode == 0, text.stdout + text.stderr
    assert text.stdout == f"cache.dir = https://***@host/x ({source})\n", text.stdout
    assert as_json.returncode == 0, as_json.stdout + as_json.stderr
    assert json.loads(as_json.stdout) == {
        "key": "cache.dir",
        "value": "https://***@host/x",
        "source": source,
    }, as_json.stdout
    assert listed.returncode == 0, listed.stdout + listed.stderr
    assert listed.stdout == f"cache.dir = https://***@host/x ({scope})\n", listed.stdout
    assert listed_json.returncode == 0, listed_json.stdout + listed_json.stderr
    assert json.loads(listed_json.stdout) == {"cache": {"dir": "https://***@host/x"}}, (
        listed_json.stdout
    )
    output = (
        text.stdout
        + text.stderr
        + as_json.stdout
        + as_json.stderr
        + listed.stdout
        + listed.stderr
        + listed_json.stdout
        + listed_json.stderr
    )
    assert "someuser" not in output, output
    assert {path: path.read_bytes() for path in before} == before, "Inspection rewrote config"
