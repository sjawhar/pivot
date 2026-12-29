# pyright: reportMissingImports=false
from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import stat
import sys
from typing import TYPE_CHECKING, cast

import pytest
import xxhash
import yaml

from pivot import config, exceptions, import_artifact, project
from pivot.remote import config as remote_config
from pivot.remote import keys, protocol
from pivot.remote import storage as remote_mod
from pivot.storage import cache, state, track
from tests import deep_input_support, helpers, recursion_gc_support

if TYPE_CHECKING:
    import os
    from collections.abc import Callable

    from pytest_mock import MockerFixture
    from types_aiobotocore_s3 import S3Client


def _lock_bytes(*, outs: list[dict[str, object]]) -> bytes:
    """Build a schema-v3 remote lock with identity-addressed outputs, its entries under
    ``records`` when one records a directory, as pivot writes it."""
    data: dict[str, object] = {
        "schema_version": 3,
        "code_manifest": {"stage": "hash"},
        "params": {},
        "deps": [],
        "outs": outs,
    }
    if any("listing" in out for out in outs):
        data.update({"outs": [], "records": {"deps": [], "outs": outs}})
    return yaml.safe_dump(data).encode()


def _config_bytes(remote_url: str) -> bytes:
    data = {
        "remotes": {"origin": remote_url},
        "default_remote": "origin",
    }
    return yaml.safe_dump(data).encode()


def _github_files(*names: str) -> list[dict[str, str]]:
    return [{"name": name, "type": "file"} for name in names]


# The commit an import locked, which each read of the source after resolving its ref is given.
_LOCKED_COMMIT = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def test_resolve_remote_path_exact_file(mocker: MockerFixture) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = "s3://bucket/prefix"
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": None,
                "tag": "data",
                "hash": "abc1230000000000",
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files("train.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path == ".pivot/stages/train.lock":
            return lock_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    resolved = asyncio.run(import_artifact.resolve_remote_path(repo_url, "train", "main", None))

    assert resolved["stage"] == "train"
    assert resolved["path"] == "train"
    assert resolved["hash"] == "abc1230000000000"
    assert resolved["size"] == 0
    assert resolved["remote_url"] == remote_url
    assert resolved["rev_lock"] == "deadbeef"


def test_resolve_remote_path_identity_disambiguates_stages(mocker: MockerFixture) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = "s3://bucket/prefix"
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": None,
                "tag": "data",
                "hash": "abc1230000000000",
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files("train.lock", "eval.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path in {".pivot/stages/train.lock", ".pivot/stages/eval.lock"}:
            return lock_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    # Artifact identities include their producer stage, so same-key outputs are unambiguous.
    resolved = asyncio.run(import_artifact.resolve_remote_path(repo_url, "train", "main", None))

    assert resolved["stage"] == "train"
    assert resolved["path"] == "train"
    assert resolved["hash"] == "abc1230000000000"


def test_resolve_remote_path_not_found(mocker: MockerFixture) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = "s3://bucket/prefix"
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": None,
                "tag": "data",
                "hash": "abc1230000000000",
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files("train.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path == ".pivot/stages/train.lock":
            return lock_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    with pytest.raises(exceptions.PivotError, match="Available outputs"):
        asyncio.run(import_artifact.resolve_remote_path(repo_url, "missing", "main", None))


def test_read_remote_config_success(mocker: MockerFixture) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = "s3://bucket/prefix"

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.return_value = _config_bytes(remote_url)

    remote_url_result, config_data = asyncio.run(
        import_artifact.read_remote_config(repo_url, _LOCKED_COMMIT, None)
    )

    assert remote_url_result == remote_url
    assert config_data["remotes"] == {"origin": remote_url}


@pytest.mark.parametrize(
    ("raw", "remotes", "expected_core"),
    [
        pytest.param(
            b"remotes:\n  origin: s3://b/p\n", {"origin": "s3://b/p"}, {}, id="one-remote"
        ),
        pytest.param(
            b"remotes:\n  no: s3://b/p\n  other: s3://o/p\ndefault_remote: no\n",
            {"no": "s3://b/p", "other": "s3://o/p"},
            {},
            id="yaml-1-1-default",
        ),
        pytest.param(
            b"core:\n  state_dir: on\nremotes:\n  origin: s3://b/p\n",
            {"origin": "s3://b/p"},
            {"state_dir": "on"},
            id="yaml-1-1-state-dir",
        ),
    ],
)
def test_read_remote_config_reads_the_source_config_as_yaml_1_2(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    raw: bytes,
    remotes: dict[str, str],
    expected_core: dict[str, str],
) -> None:
    """The source's remotes, default and state directory read as `config set` writes them
    (YAML 1.2): `no` and `on` are names, not booleans, and nothing is ignored with a warning."""
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)

    with caplog.at_level(logging.WARNING, logger="pivot.import_artifact"):
        url, source_config = asyncio.run(
            import_artifact.read_remote_config("https://github.com/org/repo", _LOCKED_COMMIT, None)
        )

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == []
    assert url == "s3://b/p"
    assert source_config["remotes"] == remotes
    assert source_config.get("core", {}) == expected_core


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        pytest.param(
            b"remotes:\n  origin: s3://b/p\n  origin: s3://c/p\n",
            r"^Invalid YAML in remote config: ",
            id="duplicate-key",
        ),
        pytest.param(
            b"core:\n  max_workers: 2\n", r"^Remote config has no remotes$", id="no-remotes"
        ),
        pytest.param(b"- just\n- a list\n", r"^Remote config is not a mapping$", id="list"),
        pytest.param(
            b"- ab\n", r"^Remote config is not a mapping$", id="list-of-two-character-strings"
        ),
        pytest.param(None, r"^Remote repo is missing \.pivot/config\.yaml$", id="missing-file"),
        pytest.param(b"", r"^Remote config is not a mapping$", id="empty-file"),
        pytest.param(b"~\n", r"^Remote config is not a mapping$", id="null-document"),
        pytest.param(b"5\n", r"^Remote config is not a mapping$", id="scalar-document"),
        pytest.param(b"remotes: {}\n", r"^Remote config has no remotes$", id="empty-remotes"),
        pytest.param(b"remotes: [a]\n", r"^Remote config has no remotes$", id="remotes-list"),
        pytest.param(
            b"remotes:\n  a: s3://a/x\n  b: s3://b/x\n",
            r"^Remote config has multiple remotes but no default_remote$",
            id="multiple-remotes-no-default",
        ),
    ],
)
def test_read_remote_config_refuses_a_source_config_it_cannot_use(
    mocker: MockerFixture, raw: bytes | None, message: str
) -> None:
    """A source with no config file, or a config with a duplicate key, a top level that is not a
    mapping, no remotes, or several remotes and no default, is refused; a list of two-character
    strings does not read as a mapping of their characters."""
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)

    with pytest.raises(exceptions.RemoteError, match=message):
        asyncio.run(
            import_artifact.read_remote_config("https://github.com/org/repo", _LOCKED_COMMIT, None)
        )


def test_read_remote_config_refuses_a_url_default_remote_as_masked(mocker: MockerFixture) -> None:
    """A source `default_remote` that names no remote, a URL, shows as *** in the refusal."""
    raw = (
        b"remotes:\n  origin: s3://b/p\n  backup: s3://c/p\n"
        + b'default_remote: "s3://u:SEC RET@bucket/x"\n'
    )
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)

    with pytest.raises(exceptions.RemoteError) as exc_info:
        asyncio.run(
            import_artifact.read_remote_config("https://github.com/org/repo", _LOCKED_COMMIT, None)
        )

    assert str(exc_info.value) == "Default remote '***' not found in config"


def test_read_remote_config_names_a_default_remote_that_is_not_text_by_its_kind(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """A source `default_remote` list is ignored with a warning that names its kind, not its
    items, and the sole remote is used."""
    raw = b'remotes:\n  origin: s3://b/p\ndefault_remote: ["s3://u:SEC RET@bucket/x"]\n'
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)

    with caplog.at_level(logging.WARNING, logger="pivot.import_artifact"):
        url, _ = asyncio.run(
            import_artifact.read_remote_config("https://github.com/org/repo", _LOCKED_COMMIT, None)
        )

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == [
        "Remote config default_remote in https://github.com/org/repo must be a remote name, "
        + "got a list; ignoring it"
    ]
    assert url == "s3://b/p"


_REPO = "https://github.com/org/repo"
_FORMAT = "Expected format: s3://bucket/prefix or gs://bucket/prefix"
# A URL whose password holds a "/": no refusal may show any of it
_CREDENTIAL_URL = "s3://u:wJalr/K7MDENG@bucket/x"


def _helper_read_outcome(mocker: MockerFixture, raw: bytes) -> tuple[str, str]:
    """What `read_remote_config` does with the source config ``raw``, which the test double of
    `github.read_file` gives: ``("url", <the URL it reads>)``, or the name and the text of the
    `RemoteError` it raises."""
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)
    try:
        url, _ = asyncio.run(import_artifact.read_remote_config(_REPO, _LOCKED_COMMIT, None))
    except exceptions.RemoteError as e:
        return (type(e).__name__, str(e))
    return ("url", url)


def _helper_project_outcome(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> tuple[str, str]:
    """What `remote.config.get_remote_url()` gives in a project at ``root`` whose config is
    ``raw``: ``("url", <the URL>)``, or the name and the text of the `RemoteError` it raises."""
    (root / ".pivot").mkdir()
    (root / ".pivot" / "config.yaml").write_bytes(raw)
    monkeypatch.setattr(project, "_project_root_cache", root)
    try:
        return ("url", remote_config.get_remote_url())
    except exceptions.RemoteError as e:
        return (type(e).__name__, str(e))


def _helper_trap_mapping(calls: list[str]) -> helpers.TrapMapping:
    """A mapping holding a URL with a password, that fails the test as text."""
    return helpers.TrapMapping(calls, {_CREDENTIAL_URL: 1})


def _helper_trap_list(calls: list[str]) -> helpers.TrapList:
    """A list holding a URL with a password, that fails the test as text."""
    return helpers.TrapList(calls, [_CREDENTIAL_URL])


def _helper_trap_key_only_remote(calls: list[str]) -> dict[str, object]:
    """A parsed source config with no `default_remote` and one remote, whose key is a sequence
    that fails the test as text."""
    return {"remotes": {helpers.TrapKey(calls, ["k" * 256]): "s3://good/x"}}


def _helper_trap_key_beside_the_default(calls: list[str]) -> dict[str, object]:
    """A parsed source config whose default remote is `origin`, beside a remote whose key is a
    sequence that fails the test as text."""
    return {
        "remotes": {"origin": "s3://good/x", helpers.TrapKey(calls, ["k" * 256]): "s3://o/x"},
        "default_remote": "origin",
    }


def _helper_read_url() -> str:
    """The URL `read_remote_config` reads from the source config the test double gives."""
    url, _ = asyncio.run(import_artifact.read_remote_config(_REPO, _LOCKED_COMMIT, None))
    return url


def _helper_nothing_to_release() -> None:
    """A read of a parsed source config waits on nothing another thread holds: one still running
    at the timeout of ``helpers.call_without_waiting`` is turning a value into text."""


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        pytest.param(f'{{"{_CREDENTIAL_URL}": 1}}', "a mapping", id="mapping"),
        pytest.param("null", "null", id="null"),
        pytest.param("5", "an integer", id="integer"),
        pytest.param("1.5", "a float", id="float"),
        pytest.param("true", "a boolean", id="boolean"),
        pytest.param("[a]", "a list", id="list"),
        pytest.param("!!set {a}", "a set", id="set"),
        pytest.param("!!binary czM6Ly9nb29kL3g=", "a value of type bytes", id="bytes"),
        pytest.param("!!str s3://good/x", "a tagged value", id="tagged"),
    ],
)
def test_read_remote_config_refuses_a_default_remote_that_is_not_text_by_its_kind(
    mocker: MockerFixture, value: str, kind: str
) -> None:
    """A source default remote whose value is not text is refused as a URL Pivot cannot parse,
    shown by its kind and no text of the value."""
    raw = f"remotes:\n  origin: {value}\ndefault_remote: origin\n".encode()

    outcome = _helper_read_outcome(mocker, raw)

    assert outcome == ("InvalidRemoteURLError", f"Invalid remote URL: {kind}. {_FORMAT}")
    assert [part for part in ("wJalr", "K7MDENG") if part in outcome[1]] == [], outcome


@pytest.mark.parametrize(
    ("trap", "kind"),
    [
        pytest.param(_helper_trap_mapping, "a mapping", id="mapping"),
        pytest.param(_helper_trap_list, "a list", id="list"),
    ],
)
def test_the_default_remote_read_turns_no_value_into_text(
    trap: Callable[[list[str]], object], kind: str
) -> None:
    """A default remote's value that is not text is refused by its kind with no `str()`,
    `repr()` or `format()` of it."""
    calls = list[str]()
    config_data: dict[str, object] = {
        "remotes": {"origin": trap(calls)},
        "default_remote": "origin",
    }

    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        import_artifact._default_remote_url(_REPO, _LOCKED_COMMIT, config_data)

    assert str(raised.value) == f"Invalid remote URL: {kind}. {_FORMAT}"
    assert calls == []


# A source config's top-level `chain`, whose `*l21` is a list of 2**22 copies of _CREDENTIAL_URL
_CHAIN_OF_22_LEVELS = helpers.doubling_alias_chain(22, _CREDENTIAL_URL)


def test_read_remote_config_reads_no_remote_but_the_default(mocker: MockerFixture) -> None:
    """A default remote that is a 22-level doubling alias chain is refused by its kind, and the
    same chain under a remote that is not the default is not read. Each read runs in a thread
    joined with a timeout, so a read that turns the chain into text fails the test rather than
    holding it."""
    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
        return_value=f"{_CHAIN_OF_22_LEVELS}remotes:\n  origin: *l21\n".encode(),
    )

    with pytest.raises(exceptions.InvalidRemoteURLError) as raised:
        helpers.call_without_waiting(_helper_read_url, _helper_nothing_to_release, timeout=60)
    assert str(raised.value) == f"Invalid remote URL: a list. {_FORMAT}"

    read_file.return_value = (
        f"{_CHAIN_OF_22_LEVELS}remotes:\n  origin: s3://good/x\n  other: *l21\n"
        + "default_remote: origin\n"
    ).encode()
    url = helpers.call_without_waiting(_helper_read_url, _helper_nothing_to_release, timeout=60)
    assert url == "s3://good/x"


@pytest.mark.parametrize(
    "trap",
    [
        pytest.param(_helper_trap_list, id="list"),
        pytest.param(_helper_trap_mapping, id="mapping"),
    ],
)
def test_the_default_remote_read_reads_no_other_remote(
    trap: Callable[[list[str]], object],
) -> None:
    """A remote that is not the default is not turned into text."""
    calls = list[str]()
    config_data: dict[str, object] = {
        "remotes": {"origin": "s3://good/x", "other": trap(calls)},
        "default_remote": "origin",
    }

    url = import_artifact._default_remote_url(_REPO, _LOCKED_COMMIT, config_data)

    assert url == "s3://good/x"
    assert calls == []


# A scalar of 256 characters, and a flow sequence of 256 aliases of it, which YAML reads as a
# remote's key: a `str()` of that key writes 66,560 characters
_KEY_SCALAR = "name: &k " + "k" * 256 + "\n"
_SEQUENCE_KEY = "[" + ", ".join(["*k"] * 256) + "]"


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            f"{_KEY_SCALAR}remotes:\n  ? {_SEQUENCE_KEY}\n  : s3://good/x\n".encode(),
            id="only-remote",
        ),
        pytest.param(
            (
                f"{_KEY_SCALAR}remotes:\n  origin: s3://good/x\n  ? {_SEQUENCE_KEY}\n"
                + "  : s3://o/x\ndefault_remote: origin\n"
            ).encode(),
            id="beside-the-default",
        ),
    ],
)
def test_read_remote_config_finds_the_default_remote_whatever_its_key(
    mocker: MockerFixture, raw: bytes
) -> None:
    """With no `default_remote`, the only remote is used whatever its key; with one, the remote
    it names is used whatever the other keys are."""
    assert _helper_read_outcome(mocker, raw) == ("url", "s3://good/x")


@pytest.mark.parametrize(
    "config_data",
    [
        pytest.param(_helper_trap_key_only_remote, id="only-remote"),
        pytest.param(_helper_trap_key_beside_the_default, id="beside-the-default"),
    ],
)
def test_the_default_remote_read_turns_no_key_into_text(
    config_data: Callable[[list[str]], dict[str, object]],
) -> None:
    """No remote's key is turned into text: the only remote is taken whatever its key, and the
    default remote is found by the text of `default_remote`."""
    calls = list[str]()

    url = import_artifact._default_remote_url(_REPO, _LOCKED_COMMIT, config_data(calls))

    assert url == "s3://good/x"
    assert calls == []


@pytest.mark.parametrize(
    ("raw", "outcome"),
    [
        pytest.param(
            b"remotes:\n  1: s3://good/x\n", ("url", "s3://good/x"), id="integer-key-only-remote"
        ),
        pytest.param(
            b"remotes:\n  1: s3://good/x\n  o: s3://o/x\ndefault_remote: '1'\n",
            ("RemoteError", "Default remote '1' not found in config"),
            id="text-default-integer-key",
        ),
    ],
)
def test_read_remote_config_reads_keys_as_the_file_holds_them(
    mocker: MockerFixture, raw: bytes, outcome: tuple[str, str]
) -> None:
    """The only remote is used whatever its key, and a text `default_remote` names no remote whose
    key YAML reads as an integer, as the project's own model takes no such key."""
    assert _helper_read_outcome(mocker, raw) == outcome


@pytest.mark.parametrize(
    ("url", "refusal"),
    [
        pytest.param(
            "s3://bucket\n", f"Invalid remote URL: s3://***. {_FORMAT}", id="bucket-final-newline"
        ),
        pytest.param(
            "s3://bu\u202eck/x",
            f"Invalid remote URL: s3://***. {_FORMAT}",
            id="bucket-layout-control",
        ),
        pytest.param("", f"Invalid remote URL: ***. {_FORMAT}", id="empty"),
        pytest.param("not-a-url", f"Invalid remote URL: ***. {_FORMAT}", id="no-scheme"),
        pytest.param(
            "s3://u:p@b/x",
            "Invalid remote URL: 's3://***'. A remote URL takes no user-info: its bucket part "
            + "holds an '@', or a ':' and is not an S3 access point ARN. "
            + _FORMAT,
            id="user-info",
        ),
        pytest.param(
            "gs://Bad_B/x",
            "Invalid remote URL: 'gs://***'. The bucket name may contain only lowercase letters, "
            + "digits, '.', '-' and '_', starting and ending with a letter or digit. "
            + _FORMAT,
            id="gs-naming-rule",
        ),
    ],
)
def test_read_remote_config_refuses_a_default_remote_url_the_url_rules_refuse(
    mocker: MockerFixture, url: str, refusal: str
) -> None:
    """A source default remote that is text is checked by the URL rules of a project's own
    remote, and refused as they refuse it."""
    # A JSON string is a YAML double-quoted scalar, so every character is written as an escape
    raw = f"remotes:\n  origin: {json.dumps(url)}\ndefault_remote: origin\n".encode()

    assert _helper_read_outcome(mocker, raw) == ("InvalidRemoteURLError", refusal)


@pytest.mark.parametrize(
    ("raw", "source_outcome", "project_outcome"),
    [
        pytest.param(
            b"remotes:\n  origin: s3://good/x\ndefault_remote: ''\n",
            ("url", "s3://good/x"),
            ("url", "s3://good/x"),
            id="one-remote",
        ),
        pytest.param(
            b"remotes:\n  origin: s3://good/x\n  other: s3://o/x\ndefault_remote: ''\n",
            ("RemoteError", "Remote config has multiple remotes but no default_remote"),
            (
                "RemoteNotFoundError",
                "No default remote set and multiple remotes configured. Pass --remote <name> to "
                + "push, pull, fetch or get, or run 'pivot config set default_remote <name>' to "
                + "set a default.",
            ),
            id="two-remotes",
        ),
    ],
)
def test_read_remote_config_reads_an_empty_default_remote_as_none(
    mocker: MockerFixture,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: bytes,
    source_outcome: tuple[str, str],
    project_outcome: tuple[str, str],
) -> None:
    """An empty source `default_remote` names no default, as the project's own read of the same
    file (`remote.config.get_remote_url`) takes it: one remote is used, and two are refused for
    want of a default."""
    assert _helper_read_outcome(mocker, raw) == source_outcome
    assert _helper_project_outcome(tmp_path, monkeypatch, raw) == project_outcome


@pytest.mark.parametrize(
    ("raw", "outcome"),
    [
        pytest.param(
            b"remotes:\n  origin: s3://good/x\ndefault_remote: null\n",
            ("url", "s3://good/x"),
            id="null-one-remote",
        ),
        pytest.param(
            b"remotes:\n  origin: s3://good/x\n  other: s3://o/x\ndefault_remote: null\n",
            ("RemoteError", "Remote config has multiple remotes but no default_remote"),
            id="null-two-remotes",
        ),
        pytest.param(
            b"remotes:\n  origin: s3://good/x\n", ("url", "s3://good/x"), id="absent-one-remote"
        ),
        pytest.param(
            b"remotes:\n  origin: s3://good/x\n  other: s3://o/x\n",
            ("RemoteError", "Remote config has multiple remotes but no default_remote"),
            id="absent-two-remotes",
        ),
    ],
)
def test_read_remote_config_reads_a_null_default_remote_as_none(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    raw: bytes,
    outcome: tuple[str, str],
) -> None:
    """A null source `default_remote` names no default, as one the file leaves out does, and
    gets no warning: one remote is used, and two are refused for want of a default."""
    with caplog.at_level(logging.WARNING, logger="pivot.import_artifact"):
        found = _helper_read_outcome(mocker, raw)

    assert found == outcome
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_read_remote_config_passes_on_a_fetch_error(mocker: MockerFixture) -> None:
    """An error of the fetch of the source config reaches the caller as it is."""
    error = exceptions.RemoteError(
        "GitHub API rate limited. Set GH_TOKEN environment variable for higher limits."
    )
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, side_effect=error)

    with pytest.raises(exceptions.RemoteError) as raised:
        asyncio.run(import_artifact.read_remote_config(_REPO, _LOCKED_COMMIT, None))

    assert raised.value is error


async def test_import_artifact_creates_pvt(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    moto_s3_bucket: str,
    aioboto3_s3_client: S3Client,
) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = f"s3://{moto_s3_bucket}/test-prefix/"
    content = b"hello"
    file_hash = xxhash.xxh64(content).hexdigest()
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": None,
                "tag": "data",
                "hash": file_hash,
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files("train.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path == ".pivot/stages/train.lock":
            return lock_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    key = keys.hash_to_key("test-prefix/", file_hash)
    await aioboto3_s3_client.put_object(Bucket=moto_s3_bucket, Key=key, Body=content)

    mocker.patch(
        "pivot.remote.storage.S3Remote",
        autospec=True,
        return_value=remote_mod.S3Remote(remote_url),
    )

    result = await import_artifact.import_artifact(
        repo_url,
        "train",
        rev="main",
        project_root=tmp_path,
    )

    data_path = tmp_path / "train"
    pvt_path = track.get_pvt_path(data_path)
    assert pathlib.Path(result["data_path"]) == data_path
    assert pathlib.Path(result["pvt_path"]) == pvt_path
    assert result["downloaded"] is True
    assert data_path.read_bytes() == content
    pvt_data = track.read_pvt_file(pvt_path)
    assert pvt_data is not None
    assert pvt_data["hash"] == file_hash
    assert "source" in pvt_data
    assert pvt_data["source"]["stage"] == "train"
    assert pvt_data["source"]["path"] == "train"
    assert pvt_data["source"]["remote"] == remote_url
    assert pvt_data["size"] == len(content), "Size should come from downloaded file"


def test_import_artifact_no_download(tmp_path: pathlib.Path, mocker: MockerFixture) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = "s3://bucket/prefix"
    content = b"hello"
    file_hash = xxhash.xxh64(content).hexdigest()
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": None,
                "tag": "data",
                "hash": file_hash,
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files("train.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path == ".pivot/stages/train.lock":
            return lock_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    mocker.patch(
        "pivot.remote.storage.S3Remote",
        autospec=True,
        side_effect=AssertionError("S3Remote should not be instantiated"),
    )

    result = asyncio.run(
        import_artifact.import_artifact(
            repo_url,
            "train",
            rev="main",
            project_root=tmp_path,
            no_download=True,
        )
    )

    data_path = tmp_path / "train"
    pvt_path = track.get_pvt_path(data_path)
    assert pathlib.Path(result["data_path"]) == data_path
    assert pathlib.Path(result["pvt_path"]) == pvt_path
    assert result["downloaded"] is False
    assert not data_path.exists()
    pvt_data = track.read_pvt_file(pvt_path)
    assert pvt_data is not None
    assert "source" in pvt_data
    assert pvt_data["source"]["path"] == "train"


_OTHER_TREE_PIPELINE = """\
import pathlib
from typing import Annotated

from pivot import Pipeline, directory, stage


@stage
def tree() -> Annotated[dict[str, str], directory]:
    return {"generated.txt": "generated"}


with Pipeline("b", root=pathlib.Path(__file__).parent.parent) as pipeline:
    tree()
"""


def _helper_mock_resolved_import(mocker: MockerFixture) -> None:
    resolved = import_artifact.ResolvedImport(
        stage="source/build",
        path="source/build",
        hash="abc1230000000000",
        size=7,
        isexec=False,
        remote_url="s3://bucket/prefix",
        rev_lock="deadbeef",
    )
    mocker.patch("pivot.import_artifact.resolve_remote_path", autospec=True, return_value=resolved)


@pytest.mark.parametrize("no_download", [False, True])
async def test_import_artifact_refuses_destination_inside_any_pipeline_output(
    tmp_path: pathlib.Path, mocker: MockerFixture, no_download: bool
) -> None:
    """An import cannot create data or metadata inside another pipeline's directory output."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "pipeline.py").write_text(_OTHER_TREE_PIPELINE)
    _helper_mock_resolved_import(mocker)

    with pytest.raises(exceptions.PivotError, match="stage output"):
        await import_artifact.import_artifact(
            "https://github.com/org/source",
            "source/build",
            out="data/b/tree/imported.txt",
            no_download=no_download,
            project_root=tmp_path,
        )

    assert not (tmp_path / "data" / "b" / "tree" / "imported.txt").exists()
    assert not (tmp_path / "data" / "b" / "tree" / "imported.txt.pvt").exists()


@pytest.mark.parametrize("no_download", [False, True])
async def test_import_artifact_refuses_when_a_pipeline_fails_to_load(
    tmp_path: pathlib.Path, mocker: MockerFixture, no_download: bool
) -> None:
    """A pipeline.py that fails to load may declare the destination as an output, so the import
    refuses, naming that file, and writes nothing."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "pipeline.py").write_text('raise RuntimeError("broken pipeline")\n')
    _helper_mock_resolved_import(mocker)

    with pytest.raises(exceptions.PivotError, match=r"Failed to load pipeline .*other"):
        await import_artifact.import_artifact(
            "https://github.com/org/source",
            "source/build",
            out="data/raw/imported.txt",
            no_download=no_download,
            project_root=tmp_path,
        )

    assert not (tmp_path / "data" / "raw" / "imported.txt").exists()
    assert not (tmp_path / "data" / "raw" / "imported.txt.pvt").exists()


@pytest.mark.parametrize("no_download", [False, True])
async def test_import_artifact_force_updates_an_import_saved_inside_an_output(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    no_download: bool,
) -> None:
    """An import made inside an output before the check is saved input: --force updates it in
    place and warns, naming the output. The downloading and metadata-only forms both work."""
    (tmp_path / ".pivot").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "pipeline.py").write_text(_OTHER_TREE_PIPELINE)
    _helper_mock_resolved_import(mocker)
    pvt_path = tmp_path / "data" / "b" / "tree" / "imported.txt.pvt"
    pvt_path.parent.mkdir(parents=True)
    track.write_pvt_file(pvt_path, track.PvtData(path="imported.txt", hash="0" * 16, size=1))

    async def _download(_url: str, _hash: str, data_path: pathlib.Path, *, executable: bool) -> int:
        del executable
        data_path.write_bytes(b"downloaded")
        return 10

    mocker.patch("pivot.import_artifact._download_verified", autospec=True, side_effect=_download)

    result = await import_artifact.import_artifact(
        "https://github.com/org/source",
        "source/build",
        out="data/b/tree/imported.txt",
        force=True,
        no_download=no_download,
        project_root=tmp_path,
    )

    assert pathlib.Path(result["pvt_path"]) == pvt_path
    pvt_data = track.read_pvt_file(pvt_path)
    assert pvt_data is not None
    assert pvt_data["hash"] == "abc1230000000000"
    assert (
        "'data/b/tree/imported.txt' was imported inside a stage output: it is inside output "
        + "'data/b/tree' of stage 'b/tree'"
    ) in caplog.text
    if no_download:
        assert not (tmp_path / "data" / "b" / "tree" / "imported.txt").exists()
    else:
        assert (tmp_path / "data" / "b" / "tree" / "imported.txt").read_bytes() == b"downloaded"


async def test_import_artifact_force_overwrites(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    moto_s3_bucket: str,
    aioboto3_s3_client: S3Client,
) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = f"s3://{moto_s3_bucket}/test-prefix/"
    content = b"new"
    file_hash = xxhash.xxh64(content).hexdigest()
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": None,
                "tag": "data",
                "hash": file_hash,
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files("train.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path == ".pivot/stages/train.lock":
            return lock_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    key = keys.hash_to_key("test-prefix/", file_hash)
    await aioboto3_s3_client.put_object(Bucket=moto_s3_bucket, Key=key, Body=content)

    mocker.patch(
        "pivot.remote.storage.S3Remote",
        autospec=True,
        return_value=remote_mod.S3Remote(remote_url),
    )

    data_path = tmp_path / "train"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text("old")
    track.write_pvt_file(
        track.get_pvt_path(data_path),
        track.PvtData(path="train", hash="old", size=3),
    )

    result = await import_artifact.import_artifact(
        repo_url,
        "train",
        rev="main",
        project_root=tmp_path,
        force=True,
    )

    assert pathlib.Path(result["data_path"]) == data_path
    assert data_path.read_bytes() == content
    pvt_path = track.get_pvt_path(data_path)
    pvt_data = track.read_pvt_file(pvt_path)
    assert pvt_data is not None
    assert pvt_data["hash"] == file_hash
    assert pvt_data["size"] == len(content), "Size should come from downloaded file"


@pytest.mark.parametrize(
    ("stage", "key", "directory", "listing_path", "artifact", "hint", "data_rel"),
    [
        pytest.param(
            "images",
            None,
            "images",
            ".pivot/stages/images=.listing",
            "images:part/a.csv",
            "images:{filename}",
            "images/part/a.csv",
            id="return-value",
        ),
        pytest.param(
            "build",
            "images",
            "build:images",
            ".pivot/stages/build=images.listing",
            "build:images/part/a.csv",
            "build:images/{filename}",
            "build/images/part/a.csv",
            id="typed-dict-field",
        ),
    ],
)
async def test_import_artifact_imports_one_file_from_remote_directory_listing(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    moto_s3_bucket: str,
    aioboto3_s3_client: S3Client,
    stage: str,
    key: str | None,
    directory: str,
    listing_path: str,
    artifact: str,
    hint: str,
    data_rel: str,
) -> None:
    repo_url = "https://github.com/org/repo"
    remote_url = f"s3://{moto_s3_bucket}/test-prefix/"
    selected = b"a,b\n1,2\n"
    other = b"b\n"
    selected_hash = xxhash.xxh64(selected).hexdigest()
    other_hash = xxhash.xxh64(other).hexdigest()
    listing_bytes = (
        f"{selected_hash} {len(selected)} - part/a.csv\n"
        + f"{other_hash} {len(other)} - part/b.csv\n"
    ).encode()
    lock_bytes = _lock_bytes(
        outs=[
            {
                "key": key,
                "tag": "directory",
                "listing": xxhash.xxh64(listing_bytes).hexdigest(),
                "size": len(selected) + len(other),
                "nfiles": 2,
            }
        ]
    )

    list_directory = mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
    )
    list_directory.return_value = _github_files(f"{stage}.lock")
    resolve_ref = mocker.patch(
        "pivot.import_artifact.github.resolve_ref",
        autospec=True,
    )
    resolve_ref.return_value = "deadbeef"

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path == ".pivot/config.yaml":
            return _config_bytes(remote_url)
        if path == f".pivot/stages/{stage}.lock":
            return lock_bytes
        if path == listing_path:
            return listing_bytes
        raise AssertionError(f"Unexpected path: {path}")

    read_file = mocker.patch(
        "pivot.import_artifact.github.read_file",
        autospec=True,
    )
    read_file.side_effect = _read_file

    with pytest.raises(exceptions.PivotError) as refused:
        await import_artifact.import_artifact(
            repo_url,
            directory,
            rev="main",
            project_root=tmp_path,
            no_download=True,
        )
    assert f"Cannot import directory output '{directory}'" in str(refused.value)
    assert hint in str(refused.value), "Directory refusal should name the per-file artifact form"

    key_path = keys.hash_to_key("test-prefix/", selected_hash)
    await aioboto3_s3_client.put_object(Bucket=moto_s3_bucket, Key=key_path, Body=selected)
    mocker.patch(
        "pivot.remote.storage.S3Remote",
        autospec=True,
        return_value=remote_mod.S3Remote(remote_url),
    )

    result = await import_artifact.import_artifact(
        repo_url,
        artifact,
        rev="main",
        project_root=tmp_path,
    )

    data_path = tmp_path / data_rel
    assert pathlib.Path(result["data_path"]) == data_path
    assert data_path.read_bytes() == selected
    pvt_data = track.read_pvt_file(track.get_pvt_path(data_path))
    assert pvt_data is not None
    assert pvt_data["hash"] == selected_hash, "Import should use the listing member hash"
    assert pvt_data["size"] == len(selected), "Import should use the selected member size"
    assert "source" in pvt_data
    assert pvt_data["source"]["stage"] == stage
    assert pvt_data["source"]["path"] == artifact


_RUN_SH = b"#!/bin/sh\necho imported\n"
_RUN_SH_HASH = xxhash.xxh64(_RUN_SH).hexdigest()
# Stage `train`'s lock, whose single-file output is the executable run.sh, as this pivot writes it
_EXEC_FILE_SOURCE = {
    ".pivot/stages/train.lock": _lock_bytes(
        outs=[{"key": None, "hash": _RUN_SH_HASH, "isexec": True}]
    )
}
# Stage `images`'s lock, whose directory output holds only the executable part/run.sh, and the
# listing file committed beside it
_RUN_SH_LISTING = f"{_RUN_SH_HASH} {len(_RUN_SH)} x part/run.sh\n".encode()
_EXEC_MEMBER_SOURCE = {
    ".pivot/stages/images.lock": _lock_bytes(
        outs=[
            {
                "key": None,
                "listing": xxhash.xxh64(_RUN_SH_LISTING).hexdigest(),
                "size": len(_RUN_SH),
                "nfiles": 1,
            }
        ]
    ),
    ".pivot/stages/images=.listing": _RUN_SH_LISTING,
}


def _helper_serve_source(mocker: MockerFixture, remote_url: str, files: dict[str, bytes]) -> None:
    """Serve, as the GitHub API does, the source repository at commit ``deadbeef``: its config
    names the remote ``remote_url``, and ``files`` maps each path under it to its bytes (each
    stage's lock, and the listing files committed beside them)."""
    served = {".pivot/config.yaml": _config_bytes(remote_url), **files}
    locks = [path.rsplit("/", 1)[1] for path in files if path.endswith(".lock")]
    mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
        return_value=_github_files(*locks),
    )
    mocker.patch("pivot.import_artifact.github.resolve_ref", autospec=True, return_value="deadbeef")

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        if path in served:
            return served[path]
        raise AssertionError(f"Unexpected path: {path}")

    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, side_effect=_read_file)


async def _helper_remote_holding(
    mocker: MockerFixture, client: S3Client, bucket: str, content: bytes
) -> str:
    """Put ``content`` on the moto remote at its cache key, make each S3 remote the import opens
    that remote, and return its URL."""
    remote_url = f"s3://{bucket}/test-prefix/"
    key = keys.hash_to_key("test-prefix/", xxhash.xxh64(content).hexdigest())
    await client.put_object(Bucket=bucket, Key=key, Body=content)
    mocker.patch(
        "pivot.remote.storage.S3Remote",
        autospec=True,
        return_value=remote_mod.S3Remote(remote_url),
    )
    return remote_url


def _helper_file_and_bit(path: pathlib.Path) -> tuple[bytes, bool] | None:
    """The bytes of the file at ``path`` and whether its owner may execute it; None when no file
    is there."""
    if not path.exists():
        return None
    return path.read_bytes(), bool(path.stat().st_mode & stat.S_IXUSR)


@pytest.mark.parametrize(
    ("served", "artifact", "stage", "data_rel", "no_download", "size", "imported"),
    [
        pytest.param(
            _EXEC_FILE_SOURCE,
            "train",
            "train",
            "train",
            False,
            len(_RUN_SH),
            (_RUN_SH, True),
            id="stage-output",
        ),
        pytest.param(
            _EXEC_FILE_SOURCE,
            "train",
            "train",
            "train",
            True,
            0,
            None,
            id="stage-output-no-download",
        ),
        pytest.param(
            _EXEC_MEMBER_SOURCE,
            "images:part/run.sh",
            "images",
            "images/part/run.sh",
            False,
            len(_RUN_SH),
            (_RUN_SH, True),
            id="directory-member",
        ),
        pytest.param(
            _EXEC_MEMBER_SOURCE,
            "images:part/run.sh",
            "images",
            "images/part/run.sh",
            True,
            len(_RUN_SH),
            None,
            id="directory-member-no-download",
        ),
    ],
)
async def test_import_records_and_applies_the_source_files_bit(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    moto_s3_bucket: str,
    aioboto3_s3_client: S3Client,
    served: dict[str, bytes],
    artifact: str,
    stage: str,
    data_rel: str,
    no_download: bool,
    size: int,
    imported: tuple[bytes, bool] | None,
) -> None:
    """The import of an executable file, a stage's single-file output or one file of a
    directory output, records the source's executable bit in its .pvt and, when it downloads the
    file, gives the file that bit. With --no-download it records the bit and writes no file."""
    remote_url = await _helper_remote_holding(mocker, aioboto3_s3_client, moto_s3_bucket, _RUN_SH)
    _helper_serve_source(mocker, remote_url, served)

    await import_artifact.import_artifact(
        _REPO, artifact, rev="main", project_root=tmp_path, no_download=no_download
    )

    data_path = tmp_path / data_rel
    assert track.read_pvt_file(track.get_pvt_path(data_path)) == {
        "path": data_path.name,
        "hash": _RUN_SH_HASH,
        "size": size,
        "isexec": True,
        "source": {
            "repo": _REPO,
            "rev": "main",
            "rev_lock": "deadbeef",
            "stage": stage,
            "path": artifact,
            "remote": remote_url,
        },
    }
    assert _helper_file_and_bit(data_path) == imported


async def test_an_imported_file_written_at_once_is_read_again(
    set_project_root: pathlib.Path, mocker: MockerFixture
) -> None:
    """A program's write of the same size right after the file is in place can fall in the clock
    step of the download: it still gives the file another modification time than the recorded one."""

    def download(_url: str, path: pathlib.Path) -> None:
        path.write_bytes(b"old!")

    remote = mocker.create_autospec(remote_mod.S3Remote, instance=True)
    remote.download_file.side_effect = download
    mocker.patch.object(protocol, "open_remote", autospec=True, return_value=remote)
    save = state.save_file_hashes

    def write_then_save(
        state_dir: pathlib.Path, hashes: list[tuple[pathlib.Path, os.stat_result, str]], **how: bool
    ) -> None:
        hashes[0][0].write_bytes(b"new!")
        save(state_dir, hashes, **how)

    mocker.patch.object(state, "save_file_hashes", autospec=True, side_effect=write_then_save)
    predated = mocker.spy(cache, "predate")
    old_hash = xxhash.xxh64(b"old!").hexdigest()
    stale = 0
    for number in range(50):
        path = set_project_root / f"{number}.csv"
        await import_artifact._download_verified("s3://b/p", old_hash, path, executable=False)
        with state.StateDB(config.locate_state_dir(), readonly=True) as state_db:
            stale += state_db.get(path, path.stat()) == old_hash
    assert stale == 0, f"{stale} of 50 rewritten files kept the hash of the imported bytes"
    assert predated.call_count == 50, "a write is not always as quick as the ones above"


async def test_import_of_a_source_lock_without_bits_records_false(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
    moto_s3_bucket: str,
    aioboto3_s3_client: S3Client,
) -> None:
    """A source lock a pivot wrote before it recorded executable bits holds none for its file:
    the import records ``isexec: false`` and writes a file its owner may not execute."""
    remote_url = await _helper_remote_holding(mocker, aioboto3_s3_client, moto_s3_bucket, _RUN_SH)
    _helper_serve_source(
        mocker,
        remote_url,
        {".pivot/stages/train.lock": _lock_bytes(outs=[{"key": None, "hash": _RUN_SH_HASH}])},
    )

    await import_artifact.import_artifact(_REPO, "train", rev="main", project_root=tmp_path)

    data_path = tmp_path / "train"
    assert track.read_pvt_file(track.get_pvt_path(data_path)) == {
        "path": "train",
        "hash": _RUN_SH_HASH,
        "size": len(_RUN_SH),
        "isexec": False,
        "source": {
            "repo": _REPO,
            "rev": "main",
            "rev_lock": "deadbeef",
            "stage": "train",
            "path": "train",
            "remote": remote_url,
        },
    }
    assert _helper_file_and_bit(data_path) == (_RUN_SH, False)


async def test_read_remote_lock_file_deep_yaml_warns_naming_file_and_skips(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    raw = b"[" * 490 + b"1" + b"]" * 490
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)

    parsed = await import_artifact.read_remote_lock_file(
        "https://github.com/org/repo", "bad", _LOCKED_COMMIT, None, ".pivot/stages"
    )

    assert parsed is None
    assert caplog.messages == [
        "Failed to parse lock file '.pivot/stages/bad.lock' for stage 'bad': YAML is nested too deep"
    ]
    deep_input_support.assert_no_generic_report(caplog.text)


async def test_read_remote_lock_file_stack_safe_yaml_keeps_lock(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    depth = (sys.getrecursionlimit() - recursion_gc_support._helper_stack_depth() - 40) // 2
    raw = _lock_bytes(outs=[]).replace(
        b"params: {}", b"params: {x: " + b"[" * depth + b"1" + b"]" * depth + b"}"
    )
    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, return_value=raw)

    parsed = await import_artifact.read_remote_lock_file(
        "https://github.com/org/repo", "safe", _LOCKED_COMMIT, None, ".pivot/stages"
    )

    assert parsed is not None
    value: object = parsed.data["params"]["x"]
    for _ in range(depth):
        assert isinstance(value, list)
        items = cast("list[object]", value)
        assert len(items) == 1
        value = items[0]
    assert value == 1
    assert caplog.messages == []


_WARNING_REPO = "https://github.com/org/warned-about"
# A source config that gives one anchor twice, names its default remote by a number and sets a
# core.state_dir outside the repository, each read with a warning; and beside two locks an
# import can use, the first of them with an entry that records no size, one that does not parse
# and one that holds no lock.
_WARNING_SOURCE = {
    ".pivot/config.yaml": (
        b"remotes:\n  origin: s3://bucket/prefix\ndefault_remote: 5\n"
        + b"core:\n  state_dir: ../elsewhere\nx: &twice 1\ny: &twice 2\n"
    ),
    ".pivot/stages/train.lock": _lock_bytes(
        outs=[{"key": None, "tag": "data", "hash": "abc1230000000000"}]
    ),
    ".pivot/stages/eval.lock": _lock_bytes(
        outs=[{"key": None, "tag": "data", "hash": "def4560000000000", "size": 4}]
    ),
    ".pivot/stages/broken.lock": b"{",
    ".pivot/stages/odd.lock": b"[]\n",
}
# A part of each warning an import of ``train`` from ``_WARNING_SOURCE`` gives.
_WARNED_ABOUT = (
    "found duplicate anchor 'twice'",
    f"default_remote in {_WARNING_REPO} must be a remote name, got an integer",
    f"Ignoring core.state_dir in .pivot/config.yaml of {_WARNING_REPO}",
    "Failed to parse lock file for stage 'broken'",
    "Invalid lock file structure for stage 'odd'",
    "Lock entry 'train' has no size information",
)


def _helper_serve_warning_source(mocker: MockerFixture, commit: list[str]) -> None:
    """Serve ``_WARNING_SOURCE``, as the GitHub API does, at the commit ``commit[0]`` names."""
    locks = [path.rsplit("/", 1)[1] for path in _WARNING_SOURCE if path.endswith(".lock")]
    mocker.patch(
        "pivot.import_artifact.github.list_directory",
        autospec=True,
        return_value=_github_files(*locks),
    )

    async def _resolve_ref(*_args: object, **_kwargs: object) -> str:
        return commit[0]

    mocker.patch(
        "pivot.import_artifact.github.resolve_ref", autospec=True, side_effect=_resolve_ref
    )

    async def _read_file(
        _owner: str, _repo: str, path: str, _ref: str, _token: str | None = None, **_kw: object
    ) -> bytes:
        return _WARNING_SOURCE[path]

    mocker.patch("pivot.import_artifact.github.read_file", autospec=True, side_effect=_read_file)


def _helper_import(path: str) -> import_artifact.ResolvedImport:
    return asyncio.run(import_artifact.resolve_remote_path(_WARNING_REPO, path, "main", None))


def test_imports_from_one_repository_and_commit_warn_once_about_each_file(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """Imports from one repository at one commit (as `pivot update` makes of its .pvt files,
    two of them importing ``train``) warn once about each file there that they read past: the
    anchor its config gives twice, the default remote it names by a number, the core.state_dir
    outside the repository, the lock that does not parse, the lock that holds no lock and the
    lock entry that records no size. A file at a commit never changes; an import at another
    commit reads other files, and warns about them again."""
    commit = ["deadbeef"]
    _helper_serve_warning_source(mocker, commit)
    caplog.set_level(logging.WARNING)

    resolved = [_helper_import(path) for path in ("train", "eval", "train")]
    once = [record.getMessage() for record in caplog.records]
    commit[0] = "cafef00d"
    resolved.append(_helper_import("train"))

    assert [(item["hash"], item["size"], item["rev_lock"]) for item in resolved] == [
        ("abc1230000000000", 0, "deadbeef"),
        ("def4560000000000", 4, "deadbeef"),
        ("abc1230000000000", 0, "deadbeef"),
        ("abc1230000000000", 0, "cafef00d"),
    ]
    assert len(once) == len(_WARNED_ABOUT), once
    assert [part for part in _WARNED_ABOUT if not any(part in line for line in once)] == []
    assert [record.getMessage() for record in caplog.records] == once * 2
